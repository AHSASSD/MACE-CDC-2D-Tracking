"""Compare candidate-level fusion against separately reconstructed rescue routes."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from calibrate_recovery_candidates import features, fake, candidate_pool
from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct
from replicate_weak_edge_boost import integer_ids


SEED = 2026121117
FAKE_MARGIN = .001


def propose(original, shared, head):
    f, geo, drift, truth = original
    p, pairs, cells, stereo = (f[k] for k in ('p','pairs','cells','stereo'))
    q = shared[0]['p']
    stable, regular = candidate_pool(original, shared)
    counts = base.probe.seeds(stable, truth, stereo, cells)
    baseline = matched_ids(stable, truth, stereo, cells)
    assert len(baseline) == counts['matched_tracks']
    occupied = np.zeros(len(cells), bool)
    for row in stable:
        occupied[row['indices']] = True
    matrix = np.zeros((len(cells),len(cells)),np.float32)
    matrix[tuple(pairs)] = p
    matrix[tuple(pairs[::-1])] = p
    mean, scale, beta = (np.asarray(head[k]) for k in ('mean','scale','coefficients'))

    def packet(t):
        aa = [i for i in t['indices'] if not stereo[i]]
        ss = t['confirmed_stereo_indices']
        assert not occupied[t['indices']].any()
        return dict(indices=t['indices'], axial=aa, stereo=ss,
            match=next(iter(matched_ids([t],truth,stereo,cells)),None))

    usual = []
    for t in regular:
        x = features(t,stable,f,geo,drift,matrix)
        score = float(expit(((x-mean)/scale)@beta + head['intercept']))
        usual.append(dict(packet(t), margin=score-head['cuts'][t['family']], score=score, family=t['family']))
    usual.sort(key=lambda t: -t['score'])
    fused = []
    if (~occupied & ~stereo).sum() >= 5 and (~occupied & stereo).sum() >= 2:
        blend = np.where((p < .70) & (q >= .65) & (q > p),p + .25*(q-p),p)
        blend[occupied[pairs].any(0)] = 0.
        for t in reconstruct(f,geo,drift,blend):
            if t['coarse_3d']['seed_ready'] and not occupied[t['indices']].any():
                fused.append(packet(t))
    for row in fused:
        aa, ss = set(row['axial']), set(row['stereo'])
        relations = []
        for t in usual:
            a2, s2 = set(t['axial']), set(t['stereo'])
            if len(aa&a2) < 4:
                continue
            relations.append(dict(aa=len(aa&a2)/len(aa|a2), ss=len(ss&s2),
                                  margin=t['margin'], family=t['family']))
        row['agreement'] = relations
    return dict(baseline=counts,found=sorted(baseline),regular=usual,fused=fused)


def select(row, offset, agreement, support):
    used = set()
    ranked = [t for t in row['regular'] if t['margin'] >= offset]
    for t in row['fused']:
        if agreement == 0. or any(r['aa'] >= agreement and r['ss'] >= support and r['margin'] >= -.15
                                  for r in t['agreement']):
            ranked.append(t)
    accepted = []
    for t in ranked:
        if used.isdisjoint(t['indices']):
            used.update(t['indices'])
            accepted.append(t)
    return accepted


def result(row, setting):
    found = set(row['found'])
    stats = Counter(row['baseline'])
    for t in select(row,*setting):
        stats['output_candidates'] += 1
        tid = t['match']
        if tid is None:
            stats['fake_candidates'] += 1
        elif tid in found:
            stats['clone_candidates'] += 1
        else:
            found.add(tid)
            stats['matched_tracks'] += 1
    return stats, found-set(row['found'])


def aggregate(rows, setting):
    total = Counter()
    for r in rows:
        total.update(result(r,setting)[0])
    return total


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    out = root/'rescue_route_fusion_20261211'
    out.mkdir(exist_ok=True)

    def load(p):
        return json.loads(p.read_text(encoding='utf8'))

    old = root/'weak_boost_replication_20261209'
    head_path = root/'candidate_acceptance_20261204'/'model.json'
    head = load(head_path)
    reference = load(old/'contract.json')
    seen = set()
    for p in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if p.parent != out:
            seen.update(integer_ids(load(p)))
    rng = np.random.default_rng(SEED)
    plan = dict(calibration=reference['plan'],test={})
    for j, name in enumerate(reference['plan']):
        population = np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan['test'][name] = sorted(rng.choice(population,40,replace=False).tolist())
    assert len(set(sum(plan['test'].values(),[]))) == 400
    assert not seen.intersection(sum(plan['test'].values(),[]))
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert [probe.sha(w) for w in weights] == reference['weights'] and probe.sha(geo_path) == reference['geometry']
    spec = dict(plan=plan,head=probe.sha(head_path),code=probe.sha(Path(__file__)),
                weights=reference['weights'],geometry=reference['geometry'],fake_margin=FAKE_MARGIN)
    contract = out/'contract.json'
    if contract.exists():
        assert load(contract) == spec
    else:
        probe.save_json(contract,spec)

    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), w, device) for w in weights]
    baseline, regular, boost, both = (2.,2.,0), (.20,2.,0), (2.,0.,0), (.20,0.,0)

    def run(pool, split):
        pending = {}
        count = 0

        def drain():
            nonlocal count
            done, _ = wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                eid = pending.pop(future)
                row = future.result()
                if split == 'calibration':
                    prior = load(old/f'event_{eid:05d}.json')['score']
                    assert result(row,baseline)[0] == Counter(prior['baseline'])
                    assert result(row,boost)[0] == Counter(prior['residual_boost'])
                probe.save_json(out/f'event_{eid:05d}.json',row)
                count += 1
                if count%50 == 0:
                    print(split,count,flush=True)

        for name, ids in plan[split].items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            count += len(ids)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(raw)
                packets = [base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(propose,*packets,head)] = eid
                if len(pending) >= 10:
                    drain()
        while pending:
            drain()
        return [load(out/f'event_{eid:05d}.json') for eid in sum(plan[split].values(),[])]

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        cal = run(pool,'calibration')
        ref = aggregate(cal,baseline)
        profiles = [baseline,regular,*product((.10,.20,.30,2.),(.50,.65,.80),(1,2))]
        viable = []
        for config in profiles:
            counts = aggregate(cal,config)
            if fake(counts) <= fake(ref)+FAKE_MARGIN and counts['clone_candidates'] <= ref['clone_candidates']:
                viable.append((config,counts))
        chosen, cal_result = max(viable,key=lambda item:(item[1]['matched_tracks'],-item[1]['fake_candidates'],*item[0]))
        probe.save_json(out/'selection.json',dict(settings=chosen,result=cal_result,baseline=ref,
                      regular=aggregate(cal,regular),boost=aggregate(cal,boost),both=aggregate(cal,both)))
        print('selection',chosen,cal_result,flush=True)
        test = run(pool,'test')

    draw = rng.integers(0,len(test),(10000,len(test)))
    stats = {}
    overlap = Counter()
    for row in test:
        a,b = (result(row,c)[1] for c in (regular,boost))
        overlap.update(regular_only=len(a-b),boost_only=len(b-a),both=len(a&b))
    for name,config in (('baseline',baseline),('regular',regular),('boost',boost),('union',both),('chosen',chosen)):
        counts = aggregate(test,config)
        d = np.array([[len(result(r,config)[1]),r['baseline']['truth_tracks']] for r in test])
        sampled = d[draw].sum(1)
        stats[name] = dict(counts,efficiency=counts['matched_tracks']/counts['truth_tracks'],fake_rate=fake(counts),
                           delta_ci_pp=np.quantile(100*sampled[:,0]/sampled[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(calibration_events=len(cal),test_events=len(test),selected=chosen,
                                           overlap=overlap,results=stats))


if __name__ == '__main__':
    main()
