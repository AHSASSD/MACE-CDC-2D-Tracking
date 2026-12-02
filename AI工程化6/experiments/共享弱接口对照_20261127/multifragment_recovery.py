"""Observable-only implementation of the replicated multi-fragment acceptance gate."""
from dataclasses import replace
import json

import numpy as np
from scipy.special import expit
import torch
from torch_geometric.data import Data

from common import sha
from validated_recovery import ROOT
from validate_stereo_guided_joins import FIT_BUDGET, base, nominations


def load_gate():
    source = ROOT/'stereo_guided_joins_20261214'
    gate_file = source/'candidate_gate'/'selection.json'
    replication = ROOT/'stereo_join_replication_20261215'
    spec = json.loads((replication/'contract.json').read_text(encoding='utf8'))
    gate = json.loads(gate_file.read_text(encoding='utf8'))
    if (sha(gate_file) != spec['gate'] or sha(source/'contract.json') != spec['source']
            or gate['features'] != ['bridge','rms','deviation','stereo','layers','hits']):
        raise ValueError('Multi-fragment gate or its validation contract changed')
    return gate, spec['gate']


def supplement(tracks, pairs, p, q, geo, drift, cells, gate, *, focus_axial=None):
    locked = [t for t in tracks if t['coarse_3d']['seed_ready']]
    provisional = [t for t in tracks if not t['coarse_3d']['seed_ready']]
    stereo = np.linalg.norm(geo[:,2:4],axis=1)>1e-9
    free = np.ones(len(cells), bool)
    for t in locked:
        free[t['indices']] = False
    stats = dict(attempts=0, added_count=0, superseded_provisional_count=0)
    if (free&~stereo).sum()<5 or (free&stereo).sum()<2:
        return tracks, stats
    graph = dict(p=p,pairs=pairs,stereo=stereo,cells=cells)
    matrices = []
    for score in (p,q):
        m = np.zeros((len(cells),len(cells)),np.float32)
        m[tuple(pairs)] = score
        m[tuple(pairs[::-1])] = score
        matrices.append(m)
    proposals = nominations(graph,geo,*matrices,free)
    if focus_axial is not None:
        proposals = {ids:value for ids,value in proposals.items() if not focus_axial.isdisjoint(ids)}
    if not proposals:
        return tracks, stats
    order = sorted(proposals,key=lambda ids:(-proposals[ids][0],-len(ids),ids))[:FIT_BUDGET]
    stats['attempts'] = len(order)
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(drift),edge_index=torch.as_tensor(pairs),num_nodes=len(cells))
    free_p = np.where(free[pairs].all(0),.75*p+.25*q,0.)
    probe = base.probe
    cfg = replace(probe.CONFIG, rms_limit=1.5)
    center, scale, weights = (np.asarray(gate[k]) for k in ('center','scale','weights'))
    ranked = []
    for ids in order:
        candidate = probe.fit_path(data,ids,p,cfg)
        if not candidate or not candidate['accepted_geometry']:
            continue
        joint,_ = probe.attach_stereo([candidate],geo,drift,cells,pairs,free_p,probe.DEFAULT_CONFIG)
        hypotheses = probe.coarse.propose(joint,geo,drift,cells,pairs,free_p,refine=False)
        final,_ = probe.coarse.select(joint,hypotheses,geo,cells,'guarded_loose')
        t = final[0]
        if not t['coarse_3d']['seed_ready'] or not free[t['indices']].all():
            continue
        h = t['coarse_3d']['hypotheses'][0]
        ss = t['confirmed_stereo_indices']
        error = probe.coarse._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[ss])-drift[ss]
        x = np.asarray([proposals[ids][1],candidate['rms'],np.median(np.abs(error)),
                        len(ss),h['independent_layers'],len(t['indices'])])
        score = float(expit(((x-center)/scale)@weights+gate['intercept']))
        if score>=gate['cut']:
            ranked.append((score,t))
    new = []
    for _,t in sorted(ranked,key=lambda item:-item[0]):
        if free[t['indices']].all():
            free[t['indices']] = False
            new.append(t)
    kept = [t for t in provisional if free[t['indices']].all()]
    stats.update(added_count=len(new),superseded_provisional_count=len(provisional)-len(kept))
    return locked+new+kept, stats
