"""Gate weak-edge rescue seeds using frozen candidate quality and fit proximity."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from calibrate_recovery_candidates import NAMES, fake, features
from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct
from replicate_weak_edge_boost import integer_ids


SEED = 2026121013
FAKE_MARGIN = .0005


def collect(first, second):
    f, geo, d, truth = first
    pairs, p, stereo, cells = (f[k] for k in ('pairs', 'p', 'stereo', 'cells'))
    q = second[0]['p']
    assert all(np.array_equal(f[k], second[0][k]) for k in ('pairs', 'cells', 'stereo'))
    probe = base.probe
    stable = [t for t in reconstruct(f, geo, d, p) if t['coarse_3d']['seed_ready']]
    counts = probe.seeds(stable, truth, stereo, cells)
    found = sorted(matched_ids(stable, truth, stereo, cells))
    assert len(found) == counts['matched_tracks']
    occupied = np.zeros(len(cells), bool)
    for t in stable:
        occupied[t['indices']] = True
    result = dict(baseline=counts, found=found, candidates=[])
    if (~occupied & ~stereo).sum() < 5 or (~occupied & stereo).sum() < 2:
        return result

    boost = np.where((p < .70) & (q >= .65) & (q > p), p + .25 * (q-p), p)
    boost[occupied[pairs].any(0)] = 0.
    residual = reconstruct(f, geo, d, boost)
    matrix = np.zeros((len(cells),len(cells)), np.float32)
    matrix[tuple(pairs)] = p
    matrix[tuple(pairs[::-1])] = p
    for t in residual:
        if not t['coarse_3d']['seed_ready'] or occupied[t['indices']].any():
            continue
        x = features(dict(t, family='auxiliary'), stable, f, geo, d, matrix)[:11]
        assert np.isfinite(x).all()
        match = next(iter(matched_ids([t], truth, stereo, cells)), None)
        result['candidates'].append(dict(x=x, match=match))
    return result


def prepare_scores(rows, head):
    mean, scale, coefs = (np.asarray(head[key]) for key in ('mean','scale','coefficients'))
    for row in rows:
        for c in row['candidates']:
            c['score'] = float(expit(((c['x']-mean)/scale)@coefs + head['intercept']))


def outcome(row, cut):
    score_cut, proximity_cap = cut
    counts = Counter(row['baseline'])
    found = set(row['found'])
    for c in row['candidates']:
        if c['score'] < score_cut or c['x'][10] > proximity_cap:
            continue
        counts['output_candidates'] += 1
        match = c['match']
        if match is None:
            counts['fake_candidates'] += 1
        elif match in found:
            counts['clone_candidates'] += 1
        else:
            found.add(match)
            counts['matched_tracks'] += 1
    return counts


def summarize(rows, cut):
    total = Counter()
    for row in rows:
        total.update(outcome(row, cut))
    return total


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    prior = root/'weak_boost_replication_20261209'
    out = root/'weak_boost_gate_20261210'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))

    ref = load(prior/'contract.json')
    head_path = root/'local_recompetition_20261208'/'model.json'
    head = load(head_path)
    assert head['features'] == list(NAMES[:11])
    seen = set()
    for path in [*root.glob('*/contract.json'), base.OUT/'contract.json']:
        if path.parent != out:
            seen.update(integer_ids(load(path)))
    weights = (probe.WITH_D, root/'best_interaction_network_joint_no_time.pth')
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert [probe.sha(w) for w in weights] == ref['weights'] and probe.sha(geo_path) == ref['geometry']
    rng = np.random.default_rng(SEED)
    plan = {'calibration':ref['plan'], 'test':{}}
    for j, name in enumerate(ref['plan']):
        remaining = np.setdiff1d(np.arange(j*1000,(j+1)*1000), list(seen))
        plan['test'][name] = sorted(rng.choice(remaining, 45, replace=False).tolist())
    assert len(set(sum(plan['test'].values(), []))) == 450
    spec = dict(plan=plan, reference=probe.sha(prior/'contract.json'), head=probe.sha(head_path),
                code=probe.sha(Path(__file__)), geometry=ref['geometry'], weights=ref['weights'], fake_margin=FAKE_MARGIN)
    contract = out/'contract.json'
    if contract.exists():
        assert spec == load(contract)
    else:
        probe.save_json(contract, spec)

    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), w, device) for w in weights]
    pending = {}
    off, loose = (2.,1.), (0.,1.)

    def run_split(pool, split):
        processed = 0
        def drain():
            nonlocal processed
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                eid = pending.pop(future)
                row = future.result()
                probe.save_json(out/f'event_{eid:05d}.json', row)
                processed += 1
                if processed % 50 == 0:
                    print(split, processed, flush=True)
        for filename, ids in plan[split].items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            processed += len(ids)-len(todo)
            if not todo:
                continue
            for eid, raw in sorted(read_events(base.ROOT/'smeared'/filename,todo).items()):
                frame, _, _ = observed(raw)
                packets = [base.prepare(frame, frame.d.to_numpy(), geo, m, device) for m in models]
                pending[pool.submit(collect, *packets)] = eid
                if len(pending) >= 10:
                    drain()
        while pending:
            drain()
        ids = sum(plan[split].values(), [])
        rows = [load(out/f'event_{eid:05d}.json') for eid in ids]
        prepare_scores(rows,head)
        if split == 'calibration':
            for eid, row in zip(ids,rows):
                expected = load(prior/f'event_{eid:05d}.json')['score']
                assert outcome(row,off) == Counter(expected['baseline'])
                assert outcome(row,loose) == Counter(expected['residual_boost'])
        return rows

    with ProcessPoolExecutor(max_workers=7, initializer=base.budget.make_worker) as pool:
        calibration = run_split(pool,'calibration')
        incumbent = summarize(calibration,off)
        grid = [off,*product((0.,.25,.40,.50,.60,.70,.80,.90,.95),(.50,.67,.80,1.))]
        considered = [(cut,summarize(calibration,cut)) for cut in grid]
        viable = [(cut,c) for cut,c in considered
                  if fake(c) <= fake(incumbent)+FAKE_MARGIN and c['clone_candidates'] <= incumbent['clone_candidates']]
        cut, selected = max(viable,key=lambda item:(item[1]['matched_tracks'], -item[1]['fake_candidates'], *item[0]))
        probe.save_json(out/'selection.json',dict(cut=cut,baseline=incumbent,selected=selected,
                                                 all_candidates=summarize(calibration,loose)))
        print('selected',cut,selected,flush=True)
        test = run_split(pool,'test')
    a = np.array([[outcome(row,cut)['matched_tracks']-row['baseline']['matched_tracks'],
                   row['baseline']['truth_tracks']] for row in test])
    x = a[rng.integers(0,len(test),(10000,len(test)))].sum(1)
    probe.save_json(out/'summary.json',dict(cut=cut,calibration_events=len(calibration),test_events=len(test),
        test={name:summarize(test,c) for name,c in (('baseline',off),('selected',cut),('all_candidates',loose))},
        selected_efficiency_delta_ci_pp=np.quantile(100*x[:,0]/x[:,1],[.025,.975]).tolist()))


if __name__ == '__main__':
    main()
