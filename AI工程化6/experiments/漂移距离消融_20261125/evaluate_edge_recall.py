"""Measure undirected AA/AS/SS edge recall at fixed precision before extraction."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_connectivity import (
    DATA_ROOT, JointEventDataset, forward_edge_logits, load_model, sha,
    undirected_predictions,
)

BINS = 4096
TYPES = ('AA', 'AS', 'SS')


def metrics(hist):
    fp, tp = np.cumsum(hist[:, ::-1], axis=1)
    truth = tp[-1]
    recall = tp / max(1, truth)
    precision = tp / np.maximum(1, tp + fp)
    fixed = {}
    for target in (.85, .90, .95):
        good = np.flatnonzero(precision >= target)
        i = int(good[np.argmax(recall[good])]) if len(good) else None
        fixed[str(target)] = dict(recall=float(recall[i]), precision=float(precision[i]),
                                  threshold=(BINS-1-i)/BINS) if i is not None else None
    half = BINS//2-1
    return dict(candidate_truth=int(truth), ap=float(np.diff(np.r_[0, recall]) @ precision),
                at_point5=dict(precision=float(precision[half]), recall=float(recall[half])),
                at_precision=fixed)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=int, default=128)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = JointEventDataset(DATA_ROOT, 'validation')
    if not 1 <= args.events <= len(dataset):
        p.error('Invalid number of events')
    models = [load_model(path, device, True) for path in args.checkpoints]
    if not all(mask for _, _, mask in models):
        raise ValueError('Expected geometry-only checkpoints')
    hist = np.zeros((len(models), 3, 2, BINS), dtype=np.int64)
    indices = np.sort(np.random.default_rng(20261126).choice(len(dataset), args.events, replace=False))
    ids = []
    possible = np.zeros(3, dtype=np.int64)
    for index in indices:
        graph = dataset[int(index)]
        ids.append(int(graph.event_id))
        truth, stereo = graph.truth.numpy(), graph.stereo.numpy()
        valid = truth >= 0
        _, inv = np.unique(truth[valid], return_inverse=True)
        a = np.bincount(inv[~stereo[valid]])
        s = np.bincount(inv[stereo[valid]], minlength=len(a))
        a = np.pad(a, (0, len(s)-len(a)))
        possible += [(a*(a-1)//2).sum(), (a*s).sum(), (s*(s-1)//2).sum()]
        edges = graph.edge_index.numpy()
        a, b = edges[:, :edges.shape[1]//2]
        kind = stereo[a].astype(int) + stereo[b]
        same = valid[a] & (truth[a] == truth[b])
        gpu = graph.to(device)
        for i, (model, _, mask) in enumerate(models):
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                directed = forward_edge_logits(model, gpu, mask).float().sigmoid().cpu().numpy()
            if len(directed) != edges.shape[1] or not np.isfinite(directed).all():
                raise ValueError(f'Incomplete or nonfinite edge scores for event {ids[-1]}')
            _, score = undirected_predictions(edges, directed)
            bins = np.minimum((score*BINS).astype(int), BINS-1)
            key = bins + BINS*(2*kind + same)
            hist[i] += np.bincount(key, minlength=6*BINS).reshape(3, 2, BINS)
        if len(ids) % 32 == 0:
            print(f'{len(ids)}/{args.events}', flush=True)
    rows = []
    for i, (_, epoch, _) in enumerate(models):
        by_type = {name: metrics(hist[i, j]) for j, name in enumerate(TYPES)}
        for j, name in enumerate(TYPES):
            by_type[name]['all_observed_same_track_pairs'] = int(possible[j])
            by_type[name]['candidate_pair_coverage'] = by_type[name]['candidate_truth']/max(1, int(possible[j]))
        rows.append(dict(epoch=epoch, sha256=sha(args.checkpoints[i]), types=by_type))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(split='validation', event_ids=ids, bins=BINS, models=rows),
                                      indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
