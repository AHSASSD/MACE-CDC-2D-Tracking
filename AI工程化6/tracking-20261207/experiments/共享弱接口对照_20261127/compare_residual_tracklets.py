"""Bounded residual tracklet joining with independent stereo confirmation."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch_geometric.data import Data

from evaluate_g_deadtime import OUT as REFERENCE, base, observed, read_events


FIT_LIMIT = 20
MAX_GAP = 150.


def find_tracklets(f, used):
    p,pairs = f['p'],f['pairs']
    free = ~f['stereo'] & ~used
    a,b = pairs[:,free[pairs].all(0)&(p>=.70)]
    _,labels = connected_components(coo_matrix((np.ones(len(a)),(a,b)),
                                        shape=(len(free),len(free))),directed=False)
    _,count = np.unique(labels[free],return_counts=True)
    groups = np.unique(labels[free])[(count>=2)&(count<=8)]
    return [np.flatnonzero(free&(labels==i)) for i in groups]


def join_candidates(tracklets,f,geo):
    xy = geo[:,:2]
    axes = []
    for ids in tracklets:
        u = xy[ids]-xy[ids].mean(0)
        axes.append(np.linalg.svd(u,full_matrices=False)[2][0])
    matrix = np.zeros((len(xy),len(xy)),dtype=np.float32)
    matrix[tuple(f['pairs'])] = f['p']
    matrix[tuple(f['pairs'][::-1])] = f['p']
    candidates = []
    for (u,a),(v,b) in combinations(enumerate(tracklets),2):
        if len(a)+len(b)<5:
            continue
        distance = cdist(xy[a],xy[b])
        i,j = np.unravel_index(distance.argmin(),distance.shape)
        gap = distance[i,j]
        if gap<1. or gap>MAX_GAP:
            continue
        vector = (xy[b[j]]-xy[a[i]])/gap
        tangent = min(abs(axes[u]@vector),abs(axes[v]@vector))
        if tangent<.35:
            continue
        cross = float(matrix[np.ix_(a,b)].max())
        score = cross + .55*tangent - .35*gap/MAX_GAP
        candidates.append((score,tuple(sorted(np.r_[a,b].tolist()))))
    return sorted(candidates,key=lambda item:(-item[0],item[1]))[:FIT_LIMIT]


def evaluate(packet):
    probe = base.probe
    f,geo,d,truth = packet
    p,pairs,stereo,cells = (f[k] for k in ('p','pairs','stereo','cells'))
    axial,_ = probe.axial_two_pass(geo,d,pairs,p)
    joint,_ = probe.attach_stereo(axial,geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
    mature,_ = probe.coarse.select(joint,probe.coarse.propose(joint,geo,d,cells,pairs,p,refine=False),
                                   geo,cells,'guarded_loose')
    baseline = probe.seeds(mature,truth,stereo,cells)
    used = np.zeros(len(truth),bool)
    for t in mature:
        used[t['indices']] = True
    tracklets = find_tracklets(f,used)
    candidates = join_candidates(tracklets,f,geo)
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=len(d))
    fits = []
    for rank,indices in candidates:
        c = probe.fit_path(data,indices,p,replace(probe.CONFIG,rms_limit=1.5))
        if c and c['accepted_geometry']:
            fits.append(dict(c,join_score=rank))
    # Stereo measurements already assigned by the baseline are unavailable
    # for new candidates, even if the baseline track has no final seed.
    p_free = np.where(used[pairs].any(0),0,p)
    proposed_3d = []
    for fit in fits:
        # Alternative joins may share an axial fragment. Keep them independent
        # through geometry and apply ownership only after both are scored.
        stereo_tracks,_ = probe.attach_stereo([fit],geo,d,cells,pairs,p_free,probe.DEFAULT_CONFIG)
        props = probe.coarse.propose(stereo_tracks,geo,d,cells,pairs,p_free,refine=False)
        fitted,_ = probe.coarse.select(stereo_tracks,props,geo,cells,'guarded_loose')
        if fitted[0]['coarse_3d']['seed_ready']:
            proposed_3d.append(fitted[0])
    ordered = sorted(proposed_3d,key=lambda t:(-len(t['confirmed_stereo_indices']),t['rms'],-t['join_score']))
    selected = []
    for t in ordered:
        if used[t['indices']].any():
            continue
        selected.append(t)
        used[t['indices']] = True
    experiment = probe.seeds(mature+selected,truth,stereo,cells)
    assert experiment['matched_tracks']>=baseline['matched_tracks']
    return dict(baseline=baseline,experiment=experiment,tracklets=len(tracklets),fit_attempts=len(candidates),
                accepted_fits=len(fits),confirmed_3d=len(proposed_3d),added=len(selected))


def main():
    probe = base.probe
    base.budget.make_worker()
    out = probe.DATA_ROOT.parent/'joint_training/tracklet_join_20261129/independent'
    out.mkdir(parents=True,exist_ok=True)
    source = base.OUT/'contract.json'
    spec = json.loads(source.read_text(encoding='utf-8'))
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert spec['weight']==probe.sha(probe.WITH_D) and spec['geometry']==probe.sha(geo_path)
    previous = json.loads((probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128/g_local_shared/contract.json')
                          .read_text(encoding='utf-8'))
    plan = {name:sorted(set(ids)-set(previous['plans'][name])) for name,ids in spec['plans'].items()}
    contract = dict(weight=spec['weight'],geometry=spec['geometry'],code=probe.sha(Path(__file__)),
                    samples=plan,max_fits=FIT_LIMIT,max_gap_mm=MAX_GAP)
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geometry = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending = {}
    count = 0

    def drain():
        nonlocal count
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for f in done:
            eid = pending.pop(f)
            row = f.result()
            reference = json.loads((REFERENCE/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            assert row['baseline']==reference['methods']['smeared']['seeds']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**row))
            count += 1
            if count%10==0:
                print(f'{count}/100',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in plan.items():
            todo = [i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            count += len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packet = base.prepare(frame,frame.d.to_numpy(),geometry,model,device)
                pending[pool.submit(evaluate,packet)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf-8'))
            for ids in plan.values() for i in ids]
    assert len(rows)==100
    stats = {name:Counter() for name in ('baseline','experiment')}
    for row in rows:
        for name in stats:
            stats[name].update(row[name])
    activity = {k:sum(r[k] for r in rows) for k in
                ('tracklets','fit_attempts','accepted_fits','confirmed_3d','added')}
    probe.save_json(out/'summary.json',dict(events=len(rows),seeds=stats,activity=activity))


if __name__=='__main__':
    main()
