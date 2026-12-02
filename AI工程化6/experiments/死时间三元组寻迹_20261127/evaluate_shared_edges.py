"""Compare full edge scores on one dead-time graph with shared supervision."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import DATA_ROOT, JointEventDataset, JointInteractionNetwork, forward_edge_logits, save_json, sha
from deadtime_graph import DeadtimeGraphDataset

HERE = Path(__file__).resolve().parent
BINS = 4096
MASK = {'node': ['d/10'], 'edge': ['delta_d/10']}


def summarize(hist):
    fp, normal, shared = np.cumsum(hist[:, ::-1], axis=1)
    truth = normal[-1] + shared[-1]
    tp = normal + shared
    precision = tp / np.maximum(1, tp + fp)

    def point(i):
        return dict(threshold=(BINS - 1 - i) / BINS, precision=float(precision[i]),
                    ordinary_tp=int(normal[i]), shared_tp=int(shared[i]), false_edges=int(fp[i]),
                    recall=float(tp[i] / max(1, truth)),
                    ordinary_recall=float(normal[i] / max(1, normal[-1])),
                    shared_recall=float(shared[i] / max(1, shared[-1])))

    fixed = {}
    for target in (.85, .90, .95):
        valid = np.flatnonzero(precision >= target)
        fixed[str(target)] = point(int(valid[-1])) if len(valid) else None
    return dict(ordinary_truth=int(normal[-1]), shared_truth=int(shared[-1]), candidates=int(hist.sum()),
                at_point5=point(BINS//2 - 1), at_precision=fixed)


def load(state, device):
    net = JointInteractionNetwork(chunk_size=32768).to(device).eval()
    net.load_state_dict(state)
    return net


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--events', type=int, default=384)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights = HERE/'weights'
    overlay = ROOT/'deadtime_overlay_100ns_20261126.json'
    meta = json.loads((weights/'model_metadata_joint_no_time.json').read_text(encoding='utf-8'))
    selected = json.loads((weights/'best_model_selection.json').read_text(encoding='utf-8'))
    old_path = weights/'before_shared_epoch97_state.pth'
    new_path = weights/'best_interaction_network_joint_no_time.pth'
    old = torch.load(old_path, map_location='cpu', weights_only=False)
    if meta['masked_features'] != MASK or old['config']['masked_features'] != MASK:
        raise ValueError('Expected both models to mask d and delta-d')
    if meta['initial_weights_sha256'] != sha(old_path) or meta['deadtime_overlay_sha256'] != sha(overlay):
        raise ValueError('Baseline checkpoint or dead-time contract mismatch')
    models = [load(old['model'], device), load(torch.load(new_path, map_location='cpu', weights_only=True), device)]
    ds = DeadtimeGraphDataset(JointEventDataset(DATA_ROOT, 'validation'), overlay, DATA_ROOT)
    if not 1 <= args.events <= len(ds):
        p.error('Invalid validation size')
    indices = np.sort(np.random.default_rng(20261127).choice(len(ds), args.events, replace=False))
    hists = np.zeros((2, 3, 3, BINS), np.int64)
    ids = []
    for i, index in enumerate(indices, 1):
        g = ds[int(index)]
        ids.append(int(g.event_id))
        half = g.num_edges//2
        if not torch.equal(g.edge_index[:, :half], g.edge_index.flip(0)[:, half:]):
            raise ValueError('Expected mirrored directed candidates')
        category = g.y[:half].numpy().astype(int) + g.shared_only[:half].numpy()
        kinds = g.edge_kind[:half].numpy()
        graph = g.to(device)
        for hist, model in zip(hists, models):
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                directed = forward_edge_logits(model, graph, without_d=True).float().sigmoid().cpu().numpy()
            if len(directed) != 2*half or not np.isfinite(directed).all():
                raise ValueError(f'Missing or nonfinite scores for event {ids[-1]}')
            scores = (directed[:half] + directed[half:])/2
            bucket = np.minimum((scores*BINS).astype(int), BINS-1)
            key = BINS*(3*kinds + category) + bucket
            hist += np.bincount(key, minlength=9*BINS).reshape(hist.shape)
        if i % 64 == 0 or i == len(indices):
            print(f'{i}/{len(indices)} validation events', flush=True)
    results = {}
    for name, epoch, hist, path in zip(
            ('before_shared','shared_trained'), (old['epoch'],selected['epoch']), hists, (old_path,new_path)):
        results[name] = dict(epoch=epoch, sha256=sha(path), all=summarize(hist.sum(0)),
                             types={kind:summarize(hist[i]) for i, kind in enumerate(('AA','AS','SS'))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, dict(event_ids=ids, split='validation', overlay_sha256=sha(overlay),
              direction='mean of bidirectional probabilities', bins=BINS, results=results))
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
