"""Evaluate each checkpoint's own graph and two-pass axial candidates."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from evaluate_connectivity import (
    DATA_ROOT, DEFAULT_CONFIG, RELAXED, JointEventDataset, axial_two_pass,
    components, forward_edge_logits, largest, load_model, order, save_json,
    score_tracks, sha, undirected_predictions,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without-d', type=Path, required=True)
    parser.add_argument('--with-d', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--events', type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = JointEventDataset(DATA_ROOT, 'validation')
    if not 1 <= args.events <= len(dataset):
        parser.error('Invalid event count')
    geometry = np.load(DATA_ROOT/'wire_geometry.npy')
    names = ('without_d', 'with_d')
    checkpoints = (args.without_d, args.with_d)
    models = [load_model(path, device, True) for path in checkpoints]
    if [model[2] for model in models] != [True, False]:
        raise ValueError('Checkpoint drift-feature contracts do not match the requested roles')

    rows = []
    totals = {name: Counter() for name in names}
    indices = np.sort(np.random.default_rng(20261125).choice(len(dataset), args.events, replace=False))
    for index in indices:
        g = dataset[int(index)]
        eid = int(g.event_id)
        truth, stereo, cells, edges = g.truth.numpy(), g.stereo.numpy(), g.cell_id.numpy(), g.edge_index.numpy()
        geo = geometry[cells]
        with np.load(DATA_ROOT/'events'/f'event_{eid:05d}.npz') as data:
            drift = data['d']
        gpu = g.to(device)
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            predictions = [undirected_predictions(edges, forward_edge_logits(model, gpu, mask).float().sigmoid().cpu().numpy())
                           for model, _, mask in models]
        pairs = predictions[0][0]
        a, b = pairs
        aa = np.flatnonzero(~(stereo[a] | stereo[b]))
        # Same retained AA edge count within the event, without consulting truth.
        budget = min(int((p[aa] >= RELAXED).sum()) for _, p in predictions)
        same = (truth[a] >= 0) & (truth[a] == truth[b])
        axial = np.flatnonzero(~stereo & (truth >= 0))
        tids = truth[axial]
        near = (cdist(geo[axial, :2], geo[axial, :2]) <= 10) & (tids[:, None] != tids)
        overlap = set(axial[near.any(1)])
        tracks = {int(t): axial[tids == t] for t in np.unique(tids) if (tids == t).sum() >= 5}
        high_overlap = {t for t, hits in tracks.items() if 2*len(overlap.intersection(hits)) >= len(hits)}
        row = dict(event_id=eid, aa_budget=budget, high_overlap_tracks=sorted(high_overlap), methods={})
        for name, (_, p) in zip(names, predictions):
            retained = order(aa, p)[:budget]
            keep = np.zeros(len(p), dtype=bool)
            keep[retained] = True
            labels = components(len(truth), pairs, keep & same)
            connected = [t for t, hits in tracks.items() if largest(labels, hits) >= max(5, (len(hits)+1)//2)]
            extracted, _ = axial_two_pass(geo, drift, pairs, p)
            counts, found = score_tracks(extracted, truth, stereo, DEFAULT_CONFIG)
            stats = {k: counts.get(k, 0) for k in ('truth_tracks', 'matched_tracks', 'output_candidates',
                                                     'fake_candidates', 'clone_candidates')}
            stats.update(aa_retained=budget, aa_false=int((~same[retained]).sum()),
                         graph_connected=len(connected), graph_high_overlap_connected=len(high_overlap.intersection(connected)),
                         high_overlap_truth=len(high_overlap))
            row['methods'][name] = dict(stats, connected=connected, found=found)
            totals[name].update(stats)
        rows.append(row)
        if len(rows) % 8 == 0:
            print(f'{len(rows)}/{args.events}', flush=True)
    summary = {}
    for name, t in totals.items():
        summary[name] = dict(t, efficiency=t['matched_tracks']/max(1, t['truth_tracks']),
                             fake_rate=t['fake_candidates']/max(1, t['output_candidates']),
                             clone_rate=t['clone_candidates']/max(1, t['output_candidates']))
    result = dict(epochs=dict(zip(names, [m[1] for m in models])),
                  sha256=dict(zip(names, map(sha, checkpoints))),
                  partition='validation', summary=summary, events=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(result['epochs'], summary)


if __name__ == '__main__':
    main()
