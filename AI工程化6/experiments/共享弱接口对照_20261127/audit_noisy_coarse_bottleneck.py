"""Attribute coarse 3D seed losses in paired clean and noisy events."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from compare_blended_edge_graphs import matched_ids
from validate_learned_current_noise import current, learned


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audit(packet, ordinary, auxiliary, rescue, gate, circle):
    probe = current.noise.base.probe
    graph, geo, drift, truth = packet
    pairs, cells, stereo = (graph[key] for key in ('pairs', 'cells', 'stereo'))
    axial, _ = probe.axial_two_pass(geo, drift, pairs, ordinary)
    joint, _ = probe.attach_stereo(axial, geo, drift, cells, pairs, ordinary, probe.DEFAULT_CONFIG)
    proposals = probe.coarse.propose(joint, geo, drift, cells, pairs, ordinary, refine=False)
    original, _ = probe.coarse.select(joint, proposals, geo, cells, 'guarded_loose')
    final, _ = current.recover(pairs, ordinary, auxiliary, geo, drift, cells, rescue, .20)
    final, _ = current.supplement(final, pairs, ordinary, auxiliary, geo, drift, cells, gate)
    final, _ = current.grow(final, pairs, ordinary, auxiliary, geo, drift, cells, circle)

    sizes = Counter(map(int, truth[~stereo & (truth >= 0)]))
    eligible = {t for t, n in sizes.items() if n >= 5 and len(np.unique(cells[stereo & (truth == t)])) >= 2}
    initial_3d = matched_ids(original, truth, stereo, cells)
    final_3d = matched_ids(final, truth, stereo, cells)
    _, initial_2d = probe.score_tracks(axial, truth, stereo, probe.DEFAULT_CONFIG)
    _, final_2d = probe.score_tracks(final, truth, stereo, probe.DEFAULT_CONFIG)
    outcomes = dict.fromkeys(eligible, 0)
    for track, proposal in zip(axial, proposals):
        members = np.asarray(track['indices'], dtype=int)
        tids, counts = np.unique(truth[members], return_counts=True)
        index = counts.argmax()
        tid, count = int(tids[index]), int(counts[index])
        if tid not in eligible or count < .8 * len(members) or count < .5 * sizes[tid]:
            continue
        pool = np.asarray(proposal['pool'], dtype=int)
        correct = truth[pool] == tid
        if len(np.unique(cells[pool[correct]])) < 2:
            stage = 1
        elif not proposal['hypotheses']:
            stage = 2
        else:
            residuals = np.asarray([np.abs(h['residual']) for h in proposal['hypotheses']])
            cut = probe.coarse.PROFILES['guarded_loose']['residual_mm']
            geometric_inliers = (residuals <= cut).mean(axis=0) >= .5
            stage = 4 if len(np.unique(cells[pool[correct & geometric_inliers]])) >= 2 else 3
        outcomes[tid] = max(outcomes[tid], stage)
    names = ('axial', 'stereo_pool', 'no_hypothesis', 'hypothesis_support', 'stereo_selection')
    causes = Counter(names[outcomes[tid]] for tid in eligible - initial_3d)
    unresolved = Counter(names[outcomes[tid]] for tid in eligible - final_3d)
    assert set(initial_2d) & eligible == {tid for tid, stage in outcomes.items() if stage}
    return dict(eligible=sorted(eligible), initial_2d=sorted(set(initial_2d) & eligible),
                final_2d=sorted(set(final_2d) & eligible), initial_3d=sorted(initial_3d),
                final_3d=sorted(final_3d), initial_losses=causes, remaining_losses=unresolved,
                original=probe.seeds(original, truth, stereo, cells), final=probe.seeds(final, truth, stereo, cells))


def audit_pair(clean, noisy, rescue, gate, circle):
    clean_result = audit(*clean, rescue, gate, circle)
    noisy_result = audit(*noisy, rescue, gate, circle)
    assert clean_result['eligible'] == noisy_result['eligible']
    return dict(clean=clean_result, noisy=noisy_result)


def main():
    stress = current.noise
    base, probe = stress.base, stress.base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent / 'joint_training'
    out = root / 'noisy_coarse_bottleneck'
    out.mkdir(exist_ok=True)
    source = root / 'current_noisy_tracking_validation' / 'contract.json'
    plan = {shard: ids[:6] for shard, ids in read(source)['plan']['calibration'].items()}
    geom_path = probe.DATA_ROOT / 'wire_geometry.npy'
    auxiliary, rescue, _ = current.load_settings(probe.WITH_D, geom_path)
    gate, gate_digest = current.load_gate()
    circle, circle_digest = current.load_profile()
    cfg = dict(plan=plan, source=probe.sha(source), code=probe.sha(Path(__file__)),
               gate=gate_digest, circle=circle_digest)
    manifest = out / 'contract.json'
    if manifest.exists():
        assert read(manifest) == cfg
    else:
        probe.save_json(manifest, cfg)
    geo = np.load(geom_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), weight, device)
              for weight in (probe.WITH_D, auxiliary)]
    pending = {}

    def drain():
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for task in finished:
            eid = pending.pop(task)
            probe.save_json(out / f'event_{eid:05d}.json', task.result())

    with ProcessPoolExecutor(max_workers=4, initializer=base.budget.make_worker) as workers:
        for name, ids in plan.items():
            todo = [eid for eid in ids if not (out / f'event_{eid:05d}.json').exists()]
            if not todo:
                continue
            for eid, raw in sorted(stress.read_events(stress.ROOT / name, todo).items()):
                inputs = []
                for frame in stress.observed_pair(raw)[:2]:
                    graph, drift = learned.build(frame, geo)
                    pairs = graph.edge_index[:, :graph.num_edges // 2].numpy()
                    assert np.array_equal(pairs, graph.edge_index[:, graph.num_edges // 2:].flip(0).numpy())
                    cells, stereo, truth = (v.numpy() for v in (graph.cell_id, graph.stereo, graph.truth))
                    packet = dict(pairs=pairs, cells=cells, stereo=stereo), geo[cells], drift, truth
                    graph = graph.to(device)
                    inputs.append((packet, *(learned.score(model, graph, device) for model in models)))
                pending[workers.submit(audit_pair, *inputs, rescue, gate, circle)] = eid
                if len(pending) >= 6:
                    drain()
            print('submitted', name, len(todo), flush=True)
        while pending:
            drain()

    rows = [read(out / f'event_{eid:05d}.json') for ids in plan.values() for eid in ids]
    keys = ('eligible', 'initial_2d', 'final_2d', 'initial_3d', 'final_3d')
    report = {}
    for label in ('clean', 'noisy'):
        stage = {key: sum(len(row[label][key]) for row in rows) for key in keys}
        for key in ('initial_losses', 'remaining_losses', 'original', 'final'):
            totals = Counter()
            for row in rows:
                totals.update(row[label][key])
            stage[key] = totals
        report[label] = stage
    probe.save_json(out / 'summary.json', dict(events=len(rows), results=report))


if __name__ == '__main__':
    main()
