"""Apply the independently replicated fixed-geometry circle-growth pass."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from validated_recovery import ROOT
import validate_circle_guided_growth as growth


def load_profile():
    source = ROOT/'circle_guided_axial_growth_20261220'
    check = ROOT/'joint_growth_candidate_gate_20261222'
    probe = growth.base.probe
    def read(path):
        return json.loads(path.read_text(encoding='utf8'))

    contract = read(source/'contract.json')
    replicated = read(check/'contract.json')
    evidence = read(check/'summary.json')
    profile = read(source/'summary.json')['routes']['grown']['cut']
    if (replicated['train']!=probe.sha(source/'contract.json')
            or contract['code']!=probe.sha(Path(growth.evaluate.__code__.co_filename))
            or evidence['events']!=450 or profile!=[1.25,.08,3]):
        raise ValueError('Circle-growth profile does not match the independent validation')
    return profile,probe.sha(check/'summary.json')


def supplement(tracks,pairs,p,q,geo,drift,cells,profile):
    locked = [t for t in tracks if t['coarse_3d']['seed_ready']]
    provisional = [t for t in tracks if not t['coarse_3d']['seed_ready']]
    stereo = np.linalg.norm(geo[:,2:4],axis=1)>1e-9
    free = np.ones(len(cells),bool)
    for t in locked:
        free[t['indices']] = False
    axial = np.flatnonzero(free&~stereo)
    activity = dict(attempts=0, growth_attempts=0, added_count=0, superseded_provisional_count=0)
    if len(axial)<6 or (free&stereo).sum()<2:
        return tracks,activity
    matrices = []
    for scores in (p,q):
        m = np.zeros((len(cells),len(cells)),np.float32)
        m[tuple(pairs)] = scores
        m[tuple(pairs[::-1])] = scores
        matrices.append(m)
    graph = dict(p=p,pairs=pairs,stereo=stereo,cells=cells)
    proposals = growth.nominations(graph,geo,*matrices,free)
    if not proposals:
        return tracks,activity
    order = sorted(proposals,key=lambda ids:(-proposals[ids][0],-len(ids),ids))[:growth.FIT_BUDGET]
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(drift),edge_index=torch.as_tensor(pairs),num_nodes=len(cells))
    p_free = np.where(free[pairs].all(0),.75*p+.25*q,0.)
    matrix = .75*matrices[0]+.25*matrices[1]
    probe = growth.base.probe
    coarse = probe.coarse
    config = replace(probe.CONFIG,rms_limit=1.25)
    rms_max,median_max,min_stereo = profile
    candidates, seen = [], set()
    for ids in order:
        activity['attempts'] += 1
        seed = probe.fit_path(data,ids,p,config)
        if not seed or not seed['accepted_geometry']:
            continue
        more = growth.grow(seed,geo,drift,cells,axial,matrix)
        if not more:
            continue
        enlarged = tuple(sorted([*ids,*more]))
        if enlarged in seen:
            continue
        seen.add(enlarged)
        activity['growth_attempts'] += 1
        fitted = probe.fit_path(data,enlarged,p,config)
        if (not fitted or not fitted['accepted_geometry'] or
                fitted['rms']>min(rms_max,max(seed['rms']+.15,.38))):
            continue
        joint,_ = probe.attach_stereo([fitted],geo,drift,cells,pairs,p_free,probe.DEFAULT_CONFIG)
        hypotheses = coarse.propose(joint,geo,drift,cells,pairs,p_free,refine=False)
        final,_ = coarse.select(joint,hypotheses,geo,cells,'guarded_loose')
        t = final[0]
        ss = t['confirmed_stereo_indices']
        if not t['coarse_3d']['seed_ready'] or len(ss)<min_stereo or not free[t['indices']].all():
            continue
        h = t['coarse_3d']['hypotheses'][0]
        r = coarse._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[ss])-drift[ss]
        median = float(np.median(np.abs(r)))
        if median<=median_max:
            candidates.append(((-len(ss),median,t['rms'],tuple(t['indices'])),t))
    accepted = []
    for _,t in sorted(candidates,key=lambda item:item[0]):
        if free[t['indices']].all():
            free[t['indices']] = False
            accepted.append(t)
    kept = [t for t in provisional if free[t['indices']].all()]
    activity.update(added_count=len(accepted),superseded_provisional_count=len(provisional)-len(kept))
    return locked+accepted+kept,activity
