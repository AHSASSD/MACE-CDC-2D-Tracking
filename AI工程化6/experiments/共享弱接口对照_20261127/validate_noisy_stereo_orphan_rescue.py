"""Evaluate the stereo-only completion pass on the paired attribution events."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from audit_noisy_coarse_bottleneck import current, learned, matched_ids, read
from stereo_orphan_rescue import rescue as complete_stereo


def compare(packet, p, q, rescue, multi, circle):
    probe = current.noise.base.probe
    pairs, geo, drift, cells, stereo, truth = packet
    before, _ = current.recover(pairs, p, q, geo, drift, cells, rescue, .20)
    before, _ = current.supplement(before, pairs, p, q, geo, drift, cells, multi)
    before, _ = current.grow(before, pairs, p, q, geo, drift, cells, circle)
    after = complete_stereo(before, geo, drift, cells, pairs, p)
    old, new = [matched_ids(tracks, truth, stereo, cells) for tracks in (before, after)]
    assert old <= new
    return dict(baseline=probe.seeds(before, truth, stereo, cells),
                rescue=probe.seeds(after, truth, stereo, cells),
                gained=len(new - old), promoted=sum(a is not b for a, b in zip(before, after)))


def main():
    stress = current.noise
    base, probe = stress.base, stress.base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent / 'joint_training'
    pilot = root / 'noisy_coarse_bottleneck'
    out = root / 'noisy_stereo_orphan_rescue'
    out.mkdir(exist_ok=True)
    plan = read(pilot / 'contract.json')['plan']
    geometry = probe.DATA_ROOT / 'wire_geometry.npy'
    aux, rescue, _ = current.load_settings(probe.WITH_D, geometry)
    multi, multi_digest = current.load_gate()
    circle, circle_digest = current.load_profile()
    source = Path(__file__).with_name('stereo_orphan_rescue.py')
    contract = dict(plan=plan, code=probe.sha(Path(__file__)), completion=probe.sha(source),
                    multi=multi_digest, circle=circle_digest)
    if (out / 'contract.json').exists():
        assert read(out / 'contract.json') == contract
    else:
        probe.save_json(out / 'contract.json', contract)
    geo = np.load(geometry)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), path, device)
              for path in (probe.WITH_D, aux)]
    pending = {}

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            eid = pending.pop(job)
            row = job.result()
            assert row['baseline'] == read(pilot / f'event_{eid:05d}.json')['noisy']['final']
            probe.save_json(out / f'event_{eid:05d}.json', row)

    with ProcessPoolExecutor(max_workers=4, initializer=base.budget.make_worker) as pool:
        for shard, ids in plan.items():
            todo = [eid for eid in ids if not (out / f'event_{eid:05d}.json').exists()]
            if not todo:
                continue
            for eid, raw in sorted(stress.read_events(stress.ROOT / shard, todo).items()):
                _, frame, _ = stress.observed_pair(raw)
                graph, drift = learned.build(frame, geo)
                pairs = graph.edge_index[:, :graph.num_edges // 2].numpy()
                assert np.array_equal(pairs, graph.edge_index[:, graph.num_edges // 2:].flip(0).numpy())
                cells, stereo, truth = (v.numpy() for v in (graph.cell_id, graph.stereo, graph.truth))
                graph = graph.to(device)
                p, q = [learned.score(model, graph, device) for model in models]
                packet = pairs, geo[cells], drift, cells, stereo, truth
                pending[pool.submit(compare, packet, p, q, rescue, multi, circle)] = eid
                if len(pending) >= 6:
                    drain()
            print('submitted', shard, len(todo), flush=True)
        while pending:
            drain()

    rows = [read(out / f'event_{eid:05d}.json') for ids in plan.values() for eid in ids]
    results = {}
    for key in ('baseline', 'rescue'):
        counts = Counter()
        for row in rows:
            counts.update(row[key])
        results[key] = dict(counts=counts, efficiency=counts['matched_tracks'] / counts['truth_tracks'],
                            fake_rate=counts['fake_candidates'] / counts['output_candidates'])
    probe.save_json(out / 'summary.json', dict(events=len(rows), results=results,
                   gained=sum(row['gained'] for row in rows), promoted=sum(row['promoted'] for row in rows)))


if __name__ == '__main__':
    main()
