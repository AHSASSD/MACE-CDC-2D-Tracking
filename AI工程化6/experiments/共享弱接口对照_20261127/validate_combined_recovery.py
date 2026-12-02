"""Calibrate and validate additive recovery against the frozen two-stage finder."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from compare_blended_edge_graphs import base, reconstruct, recheck, matched_ids, observed, read_events
from compare_deferred_tracklets import recover
from compare_residual_tracklets import find_tracklets


FAMILIES = ('stereo','joined','auxiliary')
PROFILES = {
    'baseline': (0, ()),
    **{f'{family}_{n}': (n,(family,)) for family in FAMILIES for n in (2,3,4)},
    **{f'combined_{n}': (n,FAMILIES) for n in (2,3,4,5)},
}
FAKE_MARGIN = .001
SEED = 20261202


def n_axial(t,stereo):
    return int((~stereo[t['indices']]).sum())


def choose(pool,protected,minimum,families):
    occupied = set(i for row in protected for i in row['indices'])
    selected = []
    for t in pool:
        if (t['family'] not in families or len(t['confirmed_stereo_indices'])<minimum or
                not occupied.isdisjoint(t['indices'])):
            continue
        selected.append(t)
        occupied.update(t['indices'])
    return protected+selected


def candidate_pool(original,shared,baseline=None):
    probe = base.probe
    f,geo,d,_ = original
    pairs,p,cells,stereo = (f[k] for k in ('pairs','p','cells','stereo'))
    assert np.array_equal(pairs,shared[0]['pairs'])
    q = shared[0]['p']
    if baseline is None:
        baseline = reconstruct(f,geo,d,p)
    stable = [t for t in baseline if t['coarse_3d']['seed_ready']]
    locked,used,provisional = [np.zeros(len(cells),bool) for _ in range(3)]
    fragments = []
    for t in stable:
        locked[t['indices']] = True
    for t in baseline:
        used[t['indices']] = True
        if not t['coarse_3d']['seed_ready']:
            aa = np.asarray(t['indices'],int)
            aa = aa[~stereo[aa]]
            fragments.append(aa)
            provisional[aa] = True
    pool = []
    if fragments:
        local,_ = recheck(f,geo,d,p,q,baseline,.5)
        pool.extend(dict(t,family='stereo') for t in local[len(stable):])
    residual = find_tracklets(f,used)
    if len(residual)+len(fragments)>=2:
        data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                    drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=len(cells))
        joined,_ = recover(residual+fragments,locked,f,geo,d,data,provisional)
        pool.extend(dict(t,family='joined') for t in joined)
    # Only after confirmed baseline hit ownership, let the second graph
    # propose an independent axial candidate using the remaining measurements.
    if (~locked&~stereo).sum()>=5:
        free = ~locked[pairs].any(0)
        mix = np.where(free,.5*(p+q),0.)
        candidates,_ = probe.axial_two_pass(geo,d,pairs,mix)
        existing = {tuple(sorted(i for i in t['indices'] if not stereo[i])) for t in pool}
        for t in candidates:
            if tuple(sorted(t['indices'])) in existing:
                continue
            joint,_ = probe.attach_stereo([t],geo,d,cells,pairs,mix,probe.DEFAULT_CONFIG)
            hypotheses = probe.coarse.propose(joint,geo,d,cells,pairs,mix,refine=False)
            tracks,_ = probe.coarse.select(joint,hypotheses,geo,cells,'guarded_loose')
            if tracks[0]['coarse_3d']['seed_ready']:
                pool.append(dict(tracks[0],family='auxiliary'))
    def rank(t):
        h = t['coarse_3d']['hypotheses'][0]
        return (-len(t['confirmed_stereo_indices']),-h['independent_layers'],
                -n_axial(t,stereo),-h['quality'],tuple(t['indices']))
    pool.sort(key=rank)
    return stable,pool


def evaluate(original,shared):
    probe = base.probe
    f,_,_,truth = original
    cells,stereo = f['cells'],f['stereo']
    stable,pool = candidate_pool(original,shared)
    scores, found = {},{}
    for name,(minimum,families) in PROFILES.items():
        tracks = choose(pool,stable,minimum,families)
        scores[name] = probe.seeds(tracks,truth,stereo,cells)
        found[name] = sorted(matched_ids(tracks,truth,stereo,cells))
        assert len(found[name])==scores[name]['matched_tracks']
        assert set(found['baseline'])<=set(found[name])
    return dict(scores=scores,found=found,pool=Counter(t['family'] for t in pool))


def summarize(rows):
    totals = {p:Counter() for p in PROFILES}
    for r in rows:
        for p in totals:
            totals[p].update(r['scores'][p])
    return totals


def fake(rate):
    return rate['fake_candidates']/max(1,rate['output_candidates'])


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    out = root/'combined_recovery_20261202'
    out.mkdir(exist_ok=True)
    with (root/'graph_blending/contract.json').open(encoding='utf-8') as f:
        previous = json.load(f)
    with (base.OUT/'contract.json').open(encoding='utf-8') as f:
        initial = json.load(f)
    cal = previous['plan']
    rng = np.random.default_rng(SEED)
    plan = {}
    for j,(name,ids) in enumerate(initial['plans'].items()):
        population = np.setdiff1d(np.arange(1000*j,1000*(j+1)),ids)
        plan[name] = sorted(rng.choice(population,30,replace=False).tolist())
    assert not set(sum(plan.values(),[]))&set(sum(cal.values(),[]))
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    assert [probe.sha(w) for w in weights]==previous['weights']
    assert probe.sha(geometry_path)==initial['geometry']
    contract = dict(cal=cal,test=plan,weights=previous['weights'],geometry=initial['geometry'],
                    fake_margin=FAKE_MARGIN,code=probe.sha(Path(__file__)))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geometry = np.load(geometry_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in weights]
    pending = {}
    count = 0

    def drain():
        nonlocal count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for f in ready:
            eid = pending.pop(f)
            result = f.result()
            prior = root/'graph_blending'/f'event_{eid:05d}.json'
            if prior.exists():
                assert result['scores']['baseline']==json.loads(prior.read_text(encoding='utf-8'))['seeds']['baseline']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**result))
            count += 1
            if count%20==0:
                print(f'{count}/400',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in plan.items():
            todo = [eid for eid in sorted(ids+cal[name]) if not (out/f'event_{eid:05d}.json').exists()]
            count += len(ids)+len(cal[name])-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(raw)
                packets = [base.prepare(frame,frame.d.to_numpy(),geometry,m,device) for m in models]
                pending[pool.submit(evaluate,*packets)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()

    def load(sample):
        return [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
                for ids in sample.values() for eid in ids]

    val = summarize(load(cal))
    cap = fake(val['baseline'])+FAKE_MARGIN
    viable = [k for k,v in val.items() if fake(v)<=cap and
              v.get('clone_candidates',0)<=val['baseline'].get('clone_candidates',0)]
    selected = max(viable,key=lambda k:(val[k]['matched_tracks'],-val[k]['fake_candidates']))
    rows = load(plan)
    test = summarize(rows)
    a = np.array([[r['scores'][selected]['matched_tracks']-r['scores']['baseline']['matched_tracks'],
                    r['scores']['baseline']['truth_tracks']] for r in rows])
    indices = np.random.default_rng(SEED+1).integers(0,len(rows),(10000,len(rows)))
    totals = a[indices].sum(1)
    ci = np.quantile(100*totals[:,0]/totals[:,1],[.025,.975]).tolist()
    probe.save_json(out/'summary.json',dict(selected=selected,calibration_events=100,test_events=300,
                    calibration=val,test=test,fake_rate_limit=cap,paired_seed_efficiency_ci_pp=ci,
                    profiles=PROFILES))


if __name__=='__main__':
    main()
