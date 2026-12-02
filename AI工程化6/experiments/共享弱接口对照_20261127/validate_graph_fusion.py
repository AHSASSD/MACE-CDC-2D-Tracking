"""Calibrate frozen graph fusion, then verify it on held-out G: events."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct, recheck


def evaluate(original, shared):
    f, geo, d, truth = original
    p, q = f['p'], shared[0]['p']
    assert np.array_equal(f['pairs'], shared[0]['pairs'])
    assert np.array_equal(f['cells'], shared[0]['cells'])
    assert np.array_equal(f['stereo'], shared[0]['stereo'])

    stable = reconstruct(f, geo, d, p)
    tracks = {'baseline': stable, 'shared_only': reconstruct(f, geo, d, q)}
    for weight in (.25, .50):
        mix = p + weight * (q - p)
        tracks[f'global_{weight:g}'] = reconstruct(f, geo, d, mix)
        # Keep strong baseline edges intact and boost only weak edges with auxiliary support.
        boosted = np.where((p < .70) & (q >= .65) & (q > p), mix, p)
        tracks[f'boost_{weight:g}'] = reconstruct(f, geo, d, boosted)
    for weight in (0., .25, .50, .75):
        tracks[f'local_{weight:g}'], _ = recheck(f, geo, d, p, q, stable, weight)

    score, found = {}, {}
    for name, candidates in tracks.items():
        score[name] = base.probe.seeds(candidates, truth, f['stereo'], f['cells'])
        found[name] = sorted(matched_ids(candidates, truth, f['stereo'], f['cells']))
        assert len(found[name]) == score[name]['matched_tracks']
        if name.startswith('local'):
            assert set(found['baseline']) <= set(found[name])
    return dict(score=score, found=found)


def metrics(rows):
    results = {}
    for name in rows[0]['score']:
        counts = Counter()
        for row in rows:
            counts.update(row['score'][name])
            ids = set(row['found'][name])
            baseline = set(row['found']['baseline'])
            shared = set(row['found']['shared_only'])
            counts.update(new=len(ids - baseline), lost=len(baseline - ids),
                          auxiliary_only_recovered=len(ids & (shared - baseline)))
        results[name] = dict(counts, efficiency=counts['matched_tracks'] / counts['truth_tracks'],
                             fake_rate=counts['fake_candidates'] / counts['output_candidates'],
                             clone_rate=counts['clone_candidates'] / counts['output_candidates'])
    return results


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    out = root/'graph_fusion_validation_20261208'
    out.mkdir(exist_ok=True)
    source = root/'local_recompetition_20261208'/'contract.json'
    reference = json.loads(source.read_text(encoding='utf-8'))
    plan = {split: reference['plan'][split] for split in ('calibration', 'test')}
    assert len(set(sum(plan['calibration'].values(), [])) & set(sum(plan['test'].values(), []))) == 0
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    weights = (probe.WITH_D, root/'best_interaction_network_joint_no_time.pth')
    assert [probe.sha(w) for w in weights] == reference['weights']
    assert probe.sha(geometry_path) == reference['geometry']
    meta = dict(plan=plan, code=probe.sha(Path(__file__)), reference=probe.sha(source),
                weights=reference['weights'], geometry=reference['geometry'])
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8')) == meta
    else:
        probe.save_json(manifest, meta)

    geometry = np.load(geometry_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), w, device) for w in weights]
    pending = {}
    completed = 0

    def drain():
        nonlocal completed
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            eid = pending.pop(future)
            result = future.result()
            prior = source.parent/f'event_{eid:05d}.json'
            if prior.exists():
                assert result['score']['baseline'] == json.loads(prior.read_text(encoding='utf-8'))['baseline']
            probe.save_json(out/f'event_{eid:05d}.json', dict(event=eid, **result))
            completed += 1
            if completed % 20 == 0:
                print(f'{completed}/400', flush=True)

    def run_split(pool, group):
        nonlocal completed
        for name, ids in group.items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            completed += len(ids) - len(todo)
            if not todo:
                continue
            for eid, raw in sorted(read_events(base.ROOT/'smeared'/name, todo).items()):
                frame, _, _ = observed(raw)
                clean, shared = [base.prepare(frame, frame.d.to_numpy(), geometry, m, device) for m in models]
                pending[pool.submit(evaluate, clean, shared)] = eid
                if len(pending) >= 6:
                    drain()
        while pending:
            drain()
        return [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
                for eid in sum(group.values(), [])]

    with ProcessPoolExecutor(max_workers=3, initializer=base.budget.make_worker) as pool:
        calibration = run_split(pool, plan['calibration'])
        cal = metrics(calibration)
        cap = cal['baseline']['fake_rate'] + .001
        viable = [k for k,v in cal.items() if v['fake_rate'] <= cap and
                  v.get('clone_candidates', 0) <= cal['baseline'].get('clone_candidates', 0)]
        best = max(viable, key=lambda k: (cal[k]['matched_tracks'], -cal[k]['fake_rate'], -cal[k]['lost']))
        probe.save_json(out/'selection.json', dict(chosen=best, fake_rate_cap=cap, calibration=cal))
        test = run_split(pool, plan['test'])

    rng = np.random.default_rng(20261208)
    draws = rng.integers(0, len(test), (10000,len(test)))
    intervals = {}
    for control in ('baseline', 'local_0'):
        delta = np.array([[row['score'][best]['matched_tracks'] - row['score'][control]['matched_tracks'],
                           row['score'][control]['truth_tracks']] for row in test])
        totals = delta[draws].sum(1)
        intervals[control] = np.quantile(100*totals[:,0]/totals[:,1], [.025,.975]).tolist()
    probe.save_json(out/'summary.json', dict(chosen=best, calibration_events=len(calibration),
                    test_events=len(test), fake_rate_cap=cap, calibration=cal, test=metrics(test),
                    efficiency_difference_ci_pp=intervals))


if __name__ == '__main__':
    main()
