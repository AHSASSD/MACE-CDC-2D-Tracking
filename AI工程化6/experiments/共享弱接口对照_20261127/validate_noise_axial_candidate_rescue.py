"""Use the noise-trained edge head to propose additional coarse-3D seeds."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch

import validate_noise_augmented_edge_head as tuned
import validate_noise_seed_consensus as consensus


HISTORY = ('learned_current_noise_suppression', 'additive_noisy_candidates', 'noise_seed_consensus',
           'paired_noise_edge_calibration', 'paired_local_stereo_recovery', 'noise_augmented_edge_head',
           'noise_typed_edge_ablation', 'current_noisy_tracking_validation', 'noise_fake_veto_validation',
           'noise_fake_veto_replication')
CUTS = np.r_[np.arange(.30, .96, .05), 1.01]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def event_ids(spec):
    if isinstance(spec, list):
        return set(spec)
    return set().union(*(event_ids(v) for v in spec.values()))


def collect(packet, ordinary, adapted, auxiliary, reliability, rescue, multi, circle):
    graph = packet[0]
    aa = ~graph['stereo'][graph['pairs']].any(0)
    shift = .5 * (adapted - ordinary)
    scores = ((ordinary, auxiliary), (ordinary + shift * aa, auxiliary), (ordinary + shift, auxiliary))
    return consensus.collect_routes(packet, scores, reliability, rescue, multi, circle)


def flow(rows, cut):
    return [consensus.accept(row, .5, cut) for row in rows]


def metrics(items):
    total = Counter()
    for stats, _, _ in items:
        total.update(stats)
    return dict(counts=total, gained=sum(g for _,g,_ in items), lost=sum(l for _,_,l in items),
                efficiency=total['matched_tracks']/total['truth_tracks'],
                fake_rate=total['fake_candidates']/total['output_candidates'])


def main():
    current, learned = tuned.current, tuned.learned
    stress = current.noise
    base, probe = stress.base, stress.base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent / 'joint_training'
    out = root / 'noise_axial_candidate_rescue'
    out.mkdir(exist_ok=True)
    source = root / 'noise_augmented_edge_head'
    noise_dir = root / 'learned_current_noise_suppression'
    validation = read(root / 'noise_fake_veto_validation' / 'contract.json')['plan']
    history = set().union(*(event_ids(read(root / run / 'contract.json')['plan']) for run in HISTORY))
    legacy = root / 'noise_stress_20261129'
    legacy_gate = read(legacy / 'learned_gate' / 'contract.json')
    history.update(event_ids(read(legacy / 'contract.json')['plans']) | event_ids(legacy_gate['plan']) | event_ids(legacy_gate['test']))
    rng = np.random.default_rng(2026120342)
    plan = {}
    for shard, ids in validation.items():
        development = rng.permutation(ids).tolist()
        start = int(shard.split('_evt')[1].split('_')[0])
        untouched = sorted(set(range(start, start + 1000)) - history)
        plan[shard] = dict(train=sorted(development[:8]), calibration=sorted(development[8:]),
                           test=sorted(rng.choice(untouched, 15, replace=False).tolist()))
    geometry = probe.DATA_ROOT / 'wire_geometry.npy'
    auxiliary, rescue, _ = current.load_settings(probe.WITH_D, geometry)
    multi, multi_hash = current.load_gate()
    circle, circle_hash = current.load_profile()
    edge_head, hit_head = source / 'head.pth', noise_dir / 'head.pth'
    edge_digest = probe.sha(edge_head)
    assert edge_digest == read(source / 'summary.json')['head_sha256']
    cfg = dict(plan=plan, code=probe.sha(Path(__file__)), collector=probe.sha(Path(consensus.__file__)),
               weights=[probe.sha(p) for p in (probe.WITH_D, auxiliary, hit_head)], edge_head=edge_digest,
               multi=multi_hash, circle=circle_hash)
    contract = out / 'contract.json'
    if contract.exists():
        assert read(contract) == cfg
    else:
        probe.save_json(contract, cfg)
    geo = np.load(geometry)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    primary, secondary = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), path, device)
                          for path in (probe.WITH_D, auxiliary)]
    edge = deepcopy(primary.edge_classifier).eval()
    edge.load_state_dict(torch.load(edge_head, map_location=device, weights_only=True))
    detector = learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(hit_head, map_location=device, weights_only=True))
    thresholds = np.asarray(read(noise_dir / 'head_calibration.json')['selected']['thresholds'])
    pending = {}
    completed = 0

    def drain():
        nonlocal completed
        jobs, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in jobs:
            eid = pending.pop(job)
            probe.save_json(out / f'event_{eid:05d}.json', job.result())
            completed += 1
            if completed % 20 == 0:
                print('evaluated', completed, flush=True)

    with ProcessPoolExecutor(max_workers=6, initializer=base.budget.make_worker) as pool:
        for shard, folds in plan.items():
            todo = sorted(eid for eid in event_ids(folds) if not (out / f'event_{eid:05d}.json').exists())
            if not todo:
                continue
            for eid, raw in sorted(stress.read_events(stress.ROOT / shard, todo).items()):
                _, frame, _ = stress.observed_pair(raw)
                graph, drift = learned.build(frame, geo)
                x = learned.observable_features(graph)
                cut = thresholds[x[:, 2].astype(int)]
                confidence = learned.predict(detector, x, device)
                rel = (1 - learned.STRENGTH * np.clip((confidence - cut) / np.maximum(1 - cut, 1e-8), 0, 1)).astype(np.float32)
                pairs = graph.edge_index[:, :graph.num_edges // 2].numpy()
                assert np.array_equal(pairs, graph.edge_index[:, graph.num_edges // 2:].flip(0).numpy())
                cells, stereo, truth = (a.numpy() for a in (graph.cell_id, graph.stereo, graph.truth))
                packet = dict(pairs=pairs, cells=cells, stereo=stereo), geo[cells], drift, truth
                graph = graph.to(device)
                p, q = tuned.score_heads(primary, edge, graph)
                other = learned.score(secondary, graph, device)
                pending[pool.submit(collect, packet, p, q, other, rel, rescue, multi, circle)] = eid
                if len(pending) >= 9:
                    drain()
        while pending:
            drain()

    def rows(fold):
        return [read(out / f'event_{eid:05d}.json') for splits in plan.values() for eid in splits[fold]]

    train = [t for row in rows('train') for t in row['pool'] if not t['routes'][0]]
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=8, min_samples_leaf=12, l2_regularization=4)
    with threadpool_limits(limits=3):
        model.fit([t['x'] for t in train], [t['match'] is not None for t in train])
        cal, test = rows('calibration'), rows('test')
        for row in cal + test:
            pool = row['pool']
            if not pool:
                continue
            values = model.predict_proba([t['x'] for t in pool])[:, 1]
            for t, score in zip(pool, values):
                t['p'] = 1. if t['routes'][0] else float(score)
            assert consensus.accept(row, .5, 1.01)[0] == Counter(row['baseline'])
    baseline_cal = metrics(flow(cal, 1.01))
    scan = [(float(cut), metrics(flow(cal, cut))) for cut in CUTS]
    admissible = [(cut, m) for cut, m in scan if
                  m['counts']['fake_candidates'] <= baseline_cal['counts']['fake_candidates'] and
                  m['counts']['clone_candidates'] <= baseline_cal['counts']['clone_candidates'] and not m['lost']]
    cut, _ = max(admissible, key=lambda item: (item[1]['gained'], item[0]))
    control, rescue = flow(test, 1.01), flow(test, cut)
    draw = rng.integers(0, len(test), (10000, len(test)))
    keys = ('matched_tracks', 'truth_tracks', 'fake_candidates', 'output_candidates')
    estimates = []
    for group in (control, rescue):
        b = np.asarray([[stat.get(k, 0) for k in keys] for stat, _, _ in group])[draw].sum(1)
        estimates.append(b[:, [0, 2]] / b[:, [1, 3]])
    ci = np.quantile(100 * (estimates[1] - estimates[0]), [.025, .975], axis=0).T.tolist()
    probe.save_json(out / 'summary.json', dict(train_candidates=len(train), test_events=len(test),
                   threshold=cut, calibration=scan, baseline=metrics(control), rescued=metrics(rescue),
                   test_unfiltered=metrics(flow(test, 0.)), delta_ci_pp=ci))


if __name__ == '__main__':
    main()
