"""Compare strict residual joining with deferred ownership for unconfirmed tracks."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from compare_residual_tracklets import FIT_LIMIT, MAX_GAP, find_tracklets, join_candidates
from evaluate_g_deadtime import OUT as REFERENCE, base, observed, read_events


def recover(tracklets, locked, f, geo, d, data, provisional):
    probe = base.probe
    p,pairs,cells = (f[k] for k in ('p','pairs','cells'))
    locked = locked.copy()
    nominations = join_candidates(tracklets,f,geo)
    cfg = replace(probe.CONFIG,rms_limit=1.5)
    unowned_p = np.where(locked[pairs].any(0),0,p)
    supported = []
    stats = Counter(tracklets=len(tracklets),fit_attempts=len(nominations))
    for score,ids in nominations:
        stats['tested_using_provisional'] += bool(provisional[list(ids)].any())
        fit = probe.fit_path(data,ids,p,cfg)
        if not fit or not fit['accepted_geometry']:
            continue
        stats['accepted_fits'] += 1
        stereo,_ = probe.attach_stereo([fit],geo,d,cells,pairs,unowned_p,probe.DEFAULT_CONFIG)
        props = probe.coarse.propose(stereo,geo,d,cells,pairs,unowned_p,refine=False)
        final,_ = probe.coarse.select(stereo,props,geo,cells,'guarded_loose')
        t = final[0]
        if t['coarse_3d']['seed_ready']:
            supported.append(dict(t,join_score=score))
    stats['confirmed_3d'] = len(supported)
    selected = []
    for t in sorted(supported,key=lambda r:(-len(r['confirmed_stereo_indices']),r['rms'],-r['join_score'])):
        ids = t['indices']
        if locked[ids].any():
            stats['conflicts'] += 1
            continue
        assert len(np.unique(ids))==len(ids)
        locked[ids] = True
        selected.append(t)
        stats['selected_using_provisional'] += bool(provisional[ids].any())
    stats['added'] = len(selected)
    return selected,dict(stats)


def evaluate(packet):
    probe = base.probe
    f,geo,d,truth = packet
    pairs,p,cells,stereo = (f[k] for k in ('pairs','p','cells','stereo'))
    axial,_ = probe.axial_two_pass(geo,d,pairs,p)
    joint,_ = probe.attach_stereo(axial,geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
    mature,_ = probe.coarse.select(joint,probe.coarse.propose(joint,geo,d,cells,pairs,p,refine=False),
                                   geo,cells,'guarded_loose')
    n = len(truth)
    used,locked,provisional = [np.zeros(n,bool) for _ in range(3)]
    fragments = []
    weak_tracks = []
    for t in mature:
        ids = np.asarray(t['indices'],dtype=int)
        used[ids] = True
        if t['coarse_3d']['seed_ready']:
            locked[ids] = True
        else:
            aa = ids[~stereo[ids]]
            if len(aa)>=2:
                fragments.append(aa)
            provisional[aa] = True
            weak_tracks.append(t)
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=n)
    residual = find_tracklets(f,used)
    assert not locked[provisional].any()
    available = np.concatenate(residual+fragments) if residual or fragments else np.empty(0,int)
    assert len(available)==len(np.unique(available)) and not locked[available].any()
    ordinary,control = recover(residual,used,f,geo,d,data,provisional)
    delayed,experimental = recover(residual+fragments,locked,f,geo,d,data,provisional)
    # Preserve the baseline's unconfirmed axial output where a complete new
    # seed has not taken it; only confirmed proposals may replace it.
    committed = {i for t in delayed for i in t['indices']}
    fallback = [t for t in weak_tracks if committed.isdisjoint(t['indices'])]
    active = [t for t in mature if t['coarse_3d']['seed_ready']]+fallback+delayed
    result = dict(baseline=probe.seeds(mature,truth,stereo,cells),
                  residual=probe.seeds(mature+ordinary,truth,stereo,cells),
                  deferred=probe.seeds(active,truth,stereo,cells))
    assert len({s['truth_tracks'] for s in result.values()})==1
    assert result['deferred']['matched_tracks']>=result['baseline']['matched_tracks']
    assert len({i for t in active for i in t['indices']})==sum(len(t['indices']) for t in active)
    experimental['provisional_tracks']=len(weak_tracks)
    experimental['replaced_provisional_tracks']=len(weak_tracks)-len(fallback)
    for name,tracks in (('baseline',mature),('residual',mature+ordinary),('deferred',active)):
        counts,_ = probe.score_tracks(tracks,truth,stereo,probe.DEFAULT_CONFIG)
        result[name]['axial_matched'] = counts.get('matched_tracks',0)
    return dict(methods=result,activity=dict(residual=control,deferred=experimental))


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training'
    out = root/'tracklet_join_20261129/deferred'
    out.mkdir(parents=True,exist_ok=True)
    old = root/'tracklet_join_20261129/independent'
    plan_path = base.OUT/'contract.json'
    spec = json.loads(plan_path.read_text(encoding='utf-8'))
    old_plan = json.loads((old/'contract.json').read_text(encoding='utf-8'))['samples']
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert spec['geometry']==probe.sha(geometry_path) and spec['weight']==probe.sha(probe.WITH_D)
    plan = spec['plans']
    contract = dict(plan=plan,weight=spec['weight'],geometry=spec['geometry'],fit_limit=FIT_LIMIT,
                    gap_mm=MAX_GAP,code=probe.sha(Path(__file__)),control=probe.sha(old/'contract.json'))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geo = np.load(geometry_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending = {}
    finished = 0

    def drain():
        nonlocal finished
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in ready:
            eid,known = pending.pop(future)
            row = future.result()
            record = json.loads((REFERENCE/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            scores = lambda s: {k:v for k,v in s.items() if k!='axial_matched'}
            assert scores(row['methods']['baseline'])==record['methods']['smeared']['seeds']
            if known:
                previous = json.loads((old/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
                assert scores(row['methods']['residual'])==previous['experiment']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,previously_used=known,**row))
            finished += 1
            if finished%20==0:
                print(f'{finished}/200',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in plan.items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            finished += len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packet = base.prepare(frame,frame.d.to_numpy(),geo,model,device)
                pending[pool.submit(evaluate,packet)] = eid,eid in old_plan[name]
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in plan.values() for eid in ids]
    assert len(rows)==200

    def summarize(sample):
        values = dict(events=len(sample),methods={},activity={})
        draws = np.random.default_rng(20261129).integers(0,len(sample),(10000,len(sample)))
        for name in ('baseline','residual','deferred'):
            counts = Counter()
            for row in sample:
                counts.update(row['methods'][name])
            values['methods'][name] = counts
        for name in ('residual','deferred'):
            activity = Counter()
            for row in sample:
                activity.update(row['activity'][name])
            values['activity'][name] = activity
        a = np.array([[r['methods']['deferred']['matched_tracks']-r['methods']['residual']['matched_tracks'],
                      r['methods']['baseline']['truth_tracks']] for r in sample])
        b = a[draws].sum(1)
        values['deferred_minus_residual_seed_ci_pp'] = np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist()
        return values

    total = summarize(rows)
    total['additional_100'] = summarize([r for r in rows if not r['previously_used']])
    probe.save_json(out/'summary.json',total)


if __name__=='__main__':
    main()
