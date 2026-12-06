"""Replicate weak-edge fusion and test recovery with baseline hit ownership."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct


def evaluate(original, shared, audit):
    f, geo, drift, truth = original
    pairs, p, stereo, cells = (f[k] for k in ('pairs', 'p', 'stereo', 'cells'))
    q = shared[0]['p']
    assert all(np.array_equal(f[k], shared[0][k]) for k in ('pairs', 'cells', 'stereo'))
    boost = np.where((p < .70) & (q >= .65) & (q > p), p + .25 * (q - p), p)
    probe = base.probe
    baseline = reconstruct(f, geo, drift, p)
    if audit:
        axial, _ = probe.axial_two_pass(geo, drift, pairs, boost)
        joint, _ = probe.attach_stereo(axial, geo, drift, cells, pairs, boost, probe.DEFAULT_CONFIG)
        proposals = probe.coarse.propose(joint, geo, drift, cells, pairs, boost, refine=False)
        fused, _ = probe.coarse.select(joint, proposals, geo, cells, 'guarded_loose')
    else:
        fused = reconstruct(f, geo, drift, boost)

    locked = [track for track in baseline if track['coarse_3d']['seed_ready']]
    occupied = np.zeros(len(truth), bool)
    for track in locked:
        occupied[track['indices']] = True
    free_edges = ~occupied[pairs].any(0)
    arms = dict(baseline=baseline, boost=fused)
    for name, scores in (('residual_baseline', p), ('residual_boost', boost)):
        extra = []
        if (~stereo & ~occupied).sum() >= 5 and (stereo & ~occupied).sum() >= 2:
            tracks = reconstruct(f, geo, drift, np.where(free_edges, scores, 0.))
            extra = [t for t in tracks if t['coarse_3d']['seed_ready'] and not occupied[t['indices']].any()]
        arms[name] = locked + extra
        if name == 'residual_boost':
            arms['residual_boost_3'] = locked + [t for t in extra if len(t['confirmed_stereo_indices']) >= 3]

    counts = {k: probe.seeds(v, truth, stereo, cells) for k, v in arms.items()}
    ids = {k: sorted(matched_ids(v, truth, stereo, cells)) for k, v in arms.items()}
    assert all(len(ids[k]) == counts[k]['matched_tracks'] for k in arms)
    assert all(set(ids['baseline']) <= set(v) for k, v in ids.items() if k.startswith('residual'))
    diagnosis = {}
    if audit:
        for tid in sorted(set(ids['baseline']) - set(ids['boost'])):
            n_truth = int(((truth == tid) & ~stereo).sum())
            options = []
            for j, row in enumerate(axial):
                aa = np.asarray(row['indices'], int)
                good = int((truth[aa] == tid).sum())
                if good / len(aa) < .8 or good / n_truth < .5:
                    continue
                single, _ = probe.coarse.select([joint[j]], [proposals[j]], geo, cells, 'guarded_loose')
                options.append(dict(axial_good=good, axial_total=len(aa),
                    prior_stereo=int((truth[joint[j]['stereo_indices']] == tid).sum()),
                    pool_stereo=int((truth[proposals[j]['pool']] == tid).sum()),
                    hypotheses=len(proposals[j]['hypotheses']),
                    selected_stereo=int((truth[fused[j]['confirmed_stereo_indices']] == tid).sum()),
                    passes_alone=tid in matched_ids(single, truth, stereo, cells)))
            stage = 'axial'
            if options:
                stage = 'stereo_competition' if any(o['passes_alone'] for o in options) else 'stereo_support_or_fit'
            diagnosis[tid] = dict(stage=stage, eligible_axial_candidates=options)
    return dict(score=counts, found=ids, diagnosis=diagnosis)


def integer_ids(tree):
    if isinstance(tree, dict):
        return set().union(*(integer_ids(v) for v in tree.values()))
    if isinstance(tree, list) and all(type(v) is int for v in tree):
        return set(tree)
    return set()


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    prior = root/'graph_fusion_validation_20261208'
    out = root/'weak_boost_replication_20261209'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))

    reference = load(prior/'contract.json')
    historical = {eid for eid in sum(reference['plan']['test'].values(), []) if
                  set(load(prior/f'event_{eid:05d}.json')['found']['baseline']) -
                  set(load(prior/f'event_{eid:05d}.json')['found']['boost_0.25'])}
    assert len(historical) <= 5 and historical
    seen = set()
    for path in [*root.glob('*/contract.json'), base.OUT/'contract.json']:
        if path.parent != out:
            seen.update(integer_ids(load(path)))
    weights = (probe.WITH_D, root/'best_interaction_network_joint_no_time.pth')
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert [probe.sha(w) for w in weights] == reference['weights'] and probe.sha(geo_path) == reference['geometry']
    rng = np.random.default_rng(2026120917)
    plan = {}
    for j, name in enumerate(reference['plan']['test']):
        choices = np.setdiff1d(np.arange(j*1000, (j+1)*1000), list(seen))
        plan[name] = sorted(rng.choice(choices, 35, replace=False).tolist())
    ids = sum(plan.values(), [])
    assert len(set(ids)) == 350 and not (set(ids) & seen)
    meta = dict(plan=plan, history=sorted(historical), code=probe.sha(Path(__file__)),
                source=probe.sha(prior/'contract.json'), weights=reference['weights'], geometry=reference['geometry'])
    contract = out/'contract.json'
    if contract.exists():
        assert load(contract) == meta
    else:
        probe.save_json(contract, meta)
    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), w, device) for w in weights]
    pending = {}
    number = 0

    def drain():
        nonlocal number
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            eid = pending.pop(job)
            data = job.result()
            if eid in historical:
                old = load(prior/f'event_{eid:05d}.json')
                for current, then in (('baseline', 'baseline'), ('boost', 'boost_0.25')):
                    assert data['found'][current] == old['found'][then]
                print('audit', eid, data['diagnosis'], flush=True)
            probe.save_json(out/f'event_{eid:05d}.json', dict(event=eid, **data))
            number += 1
            if number % 25 == 0:
                print(number, '/', len(ids) + len(historical), flush=True)

    with ProcessPoolExecutor(max_workers=7, initializer=base.budget.make_worker) as pool:
        for name, sample in plan.items():
            audit_ids = historical.intersection(reference['plan']['test'][name])
            group = [i for i in sorted([*sample, *audit_ids]) if not (out/f'event_{i:05d}.json').exists()]
            number += len(sample) + len(audit_ids) - len(group)
            if not group:
                continue
            for eid, raw in sorted(read_events(base.ROOT/'smeared'/name, group).items()):
                frame, _, _ = observed(raw)
                packets = [base.prepare(frame, frame.d.to_numpy(), geo, m, device) for m in models]
                pending[pool.submit(evaluate, *packets, eid in historical)] = eid
                if len(pending) >= 10:
                    drain()
        while pending:
            drain()

    rows = [load(out/f'event_{i:05d}.json') for i in ids]
    draws = rng.integers(0, len(rows), (10000, len(rows)))
    results = {}
    for name in rows[0]['score']:
        total = Counter()
        counts = []
        for row in rows:
            total.update(row['score'][name])
            original, new = map(set, (row['found']['baseline'], row['found'][name]))
            total.update(gained=len(new-original), lost=len(original-new))
            counts.append((len(new)-len(original), row['score'][name]['truth_tracks']))
        x = np.asarray(counts)[draws].sum(1)
        results[name] = dict(total, efficiency=total['matched_tracks']/total['truth_tracks'],
            fake_rate=total['fake_candidates']/total['output_candidates'],
            clone_rate=total['clone_candidates']/total['output_candidates'],
            delta_ci_pp=np.quantile(100*x[:,0]/x[:,1], [.025, .975]).tolist())
    probe.save_json(out/'summary.json', dict(events=len(rows), results=results,
                   diagnosis={eid: load(out/f'event_{eid:05d}.json')['diagnosis'] for eid in sorted(historical)}))


if __name__ == '__main__':
    main()
