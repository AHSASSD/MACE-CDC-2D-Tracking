"""Attribute residual misses after the validated recovery on its 400-event test."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch_geometric.data import Data

from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct
from validate_rescue_route_fusion import select


RECOVERY = (.20, 2., 0)


def oracle_fit(aa, ss, fitting_data, geo, d, cells, p):
    probe = base.probe
    fit = probe.fit_path(fitting_data, aa.tolist(), p, replace(probe.CONFIG, rms_limit=1.5))
    if not fit or not fit['accepted_geometry']:
        return 'axial_fit_failed'
    support = np.stack([np.repeat(aa, len(ss)), np.tile(ss, len(aa))])
    # Deliberately give the single oracle candidate the true free S measurements.
    # Their fitted residuals and finite-wire checks still run on observed data.
    row = dict(fit, indices=fit['indices']+ss.tolist(), stereo_indices=ss.tolist())
    ones = np.ones(support.shape[1], np.float32)
    props = probe.coarse.propose([row], geo, d, cells, support, ones, refine=False)
    final, _ = probe.coarse.select([row], props, geo, cells, 'guarded_loose')
    return 'geometry_supported' if final[0]['coarse_3d']['seed_ready'] else 'longitudinal_fit_failed'


def audit(packet, record):
    f, geo, d, truth = packet
    cells, p, pairs, stereo = (f[k] for k in ('cells','p','pairs','stereo'))
    stable = [t for t in reconstruct(f,geo,d,p) if t['coarse_3d']['seed_ready']]
    assert sorted(matched_ids(stable,truth,stereo,cells)) == record['found']
    extras = select(record,*RECOVERY)
    found = set(record['found']) | {t['match'] for t in extras if t['match'] is not None}
    known = {t['match'] for t in record['regular']+record['fused'] if t['match'] is not None}
    owned, fake_owned = np.zeros(len(d), bool), np.zeros(len(d), bool)
    for t in stable:
        owned[t['indices']] = True
        if not matched_ids([t],truth,stereo,cells):
            fake_owned[t['indices']] = True
    for t in extras:
        assert not owned[t['indices']].any()
        owned[t['indices']] = True
        if t['match'] is None:
            fake_owned[t['indices']] = True
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=len(d))
    result = {}
    for tid in np.unique(truth[truth>=0]):
        if tid in found:
            continue
        aa = (truth==tid)&~stereo
        ss = (truth==tid)&stereo
        n = int(aa.sum())
        if n < 5 or len(np.unique(cells[ss])) < 2:
            continue
        need = max(5,(n+1)//2)
        free_aa = np.flatnonzero(aa&~owned)
        free_ss = np.flatnonzero(ss&~owned)
        status = 'blocked'
        largest = None
        if len(free_aa)>=need and len(np.unique(cells[free_ss]))>=2:
            aa_free = aa & ~owned
            use = aa_free[pairs].all(0) & (p>=.575)
            graph = coo_matrix((np.ones(int(use.sum())),pairs[:,use]),shape=(len(d),len(d)))
            _,labels = connected_components(graph,directed=False)
            largest = int(np.unique(labels[free_aa],return_counts=True)[1].max())
            status = oracle_fit(free_aa,free_ss,data,geo,d,cells,p)
        permitted = ~(owned&~fake_owned)
        result[int(tid)] = dict(stage=status,proposed=tid in known,largest_true_component=largest,need=need,
                                free_axial=len(free_aa),free_stereo=len(np.unique(cells[free_ss])),
                                measurements_if_fake_unlocked=int((aa&permitted).sum())>=need and
                                    len(np.unique(cells[ss&permitted]))>=2)
    assert len(result) == record['baseline']['truth_tracks']-len(found)
    return result


def main():
    probe = base.probe
    base.budget.make_worker()
    source = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128/rescue_route_fusion_20261211'
    out = source/'remaining_miss_audit'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    prior = load(source/'contract.json')
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(probe.WITH_D)==prior['weights'][0] and probe.sha(geometry_path)==prior['geometry']
    spec = dict(reference=probe.sha(source/'contract.json'), code=probe.sha(Path(__file__)), mode=RECOVERY)
    spec['mode'] = list(RECOVERY)
    manifest = out/'contract.json'
    if manifest.exists():
        assert load(manifest)==spec
    else:
        probe.save_json(manifest,spec)
    geo = np.load(geometry_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending = {}
    completed = 0

    def drain():
        nonlocal completed
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for task in done:
            eid = pending.pop(task)
            probe.save_json(out/f'event_{eid:05d}.json',task.result())
            completed += 1
            if completed%50==0:
                print('audited',completed,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        for name,ids in prior['plan']['test'].items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            completed += len(ids)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(raw)
                packet = base.prepare(frame,frame.d.to_numpy(),geo,model,device)
                pending[pool.submit(audit,packet,load(source/f'event_{eid:05d}.json'))] = eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
    totals = Counter()
    for eid in sum(prior['plan']['test'].values(),[]):
        for row in load(out/f'event_{eid:05d}.json').values():
            totals.update(missed=1,proposed=row['proposed'])
            stage = row['stage']
            totals[stage] += 1
            if stage=='blocked':
                totals['unblocked_if_fake_unlocked'] += row['measurements_if_fake_unlocked']
            if stage=='geometry_supported':
                totals['supported_unproposed'] += not row['proposed']
                totals['supported_fragmented_graph'] += row['largest_true_component']<row['need']
    probe.save_json(out/'summary.json',dict(events=completed,counts=totals))
    print(totals,flush=True)


if __name__=='__main__':
    main()
