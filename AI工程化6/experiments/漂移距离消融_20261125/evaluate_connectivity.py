"""Compare equal-budget AA bridge proposals on top of a fixed joint backbone."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA_ROOT, MODEL_ROOT, JointEventDataset, JointInteractionNetwork, forward_edge_logits, save_json, sha
from STEP5_两级寻迹 import DEFAULT_CONFIG, axial_two_pass, score_tracks, undirected_predictions

RELAXED = DEFAULT_CONFIG['relaxed_threshold']


def components(n, pairs, keep):
    return connected_components(coo_matrix((np.ones(int(keep.sum())), pairs[:, keep]),
                                           shape=(n, n)), directed=False)[1]


def order(pool, scores):
    return pool[np.lexsort((pool, -scores[pool]))]


def proposals(pool, with_d, without_d, budget):
    left, right = order(pool, with_d), order(pool, without_d)
    # Alternate ranks, keeping overlaps once and refilling up to the same cap.
    dual = np.fromiter(dict.fromkeys(np.column_stack([left, right]).ravel()),
                       dtype=np.int64, count=len(pool))
    return {'with_d': left[:budget], 'without_d': right[:budget], 'dual': dual[:budget]}


def connectivity(pairs, probs, aa, same, n):
    return components(n, pairs, aa & same & (probs >= RELAXED))


def largest(labels, nodes):
    return int(np.unique(labels[nodes], return_counts=True)[1].max())


def summarize(rows):
    result = {}
    for name in rows[0]['methods']:
        total = Counter()
        for row in rows:
            m = row['methods'][name]
            total.update({k: len(v) if isinstance(v, list) else v for k, v in m.items()})
        result[name] = dict(total,
            efficiency=total['matched_tracks']/max(1, total['truth_tracks']),
            fake_rate=total['fake_candidates']/max(1, total['output_candidates']),
            clone_rate=total['clone_candidates']/max(1, total['output_candidates']))
    return result


def load_model(path, device, checkpoint):
    packet = torch.load(path, map_location='cpu', weights_only=not checkpoint)
    model = JointInteractionNetwork(chunk_size=65536).to(device).eval()
    model.load_state_dict(packet['model'] if checkpoint else packet)
    return model, packet.get('epoch') if checkpoint else 126, (
        bool(packet['config'].get('masked_features')) if checkpoint else False)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--with-d', type=Path, required=True)
    p.add_argument('--without-d', type=Path, required=True)
    p.add_argument('--anchor', type=Path, default=MODEL_ROOT/'local_evaluation_epoch126_20261107/best_interaction_network_joint_no_time.pth')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=int, default=32)
    p.add_argument('--budget', type=int, default=128)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = JointEventDataset(DATA_ROOT, 'validation')
    if not 1 <= args.events <= len(dataset) or args.budget < 1:
        p.error('Invalid number of events or budget')
    models = [load_model(path, device, checkpoint) for path, checkpoint in
              [(args.anchor, False), (args.with_d, True), (args.without_d, True)]]
    assert [m[2] for m in models] == [False, False, True]
    geometry = np.load(DATA_ROOT/'wire_geometry.npy')
    indices = np.sort(np.random.default_rng(20261125).choice(len(dataset), args.events, replace=False))
    rows = []
    for index in indices:
        g = dataset[int(index)]
        eid = int(g.event_id)
        truth, stereo, cells, edges = g.truth.numpy(), g.stereo.numpy(), g.cell_id.numpy(), g.edge_index.numpy()
        with np.load(DATA_ROOT/'events'/f'event_{eid:05d}.npz') as data:
            drift = data['d']
        gpu = g.to(device)
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            scores = [undirected_predictions(edges, forward_edge_logits(model, gpu, mask).float().sigmoid().cpu().numpy())
                      for model, _, mask in models]
        (pairs, anchor), (_, with_d), (_, without_d) = scores
        a, b = pairs
        aa = ~(stereo[a] | stereo[b])
        n = len(truth)
        strict = components(n, pairs, aa & (anchor >= DEFAULT_CONFIG['strict_threshold']))
        pool = np.flatnonzero(aa & (strict[a] != strict[b]) & (anchor < RELAXED))
        arms = {'baseline': np.empty(0, dtype=np.int64), **proposals(pool, with_d, without_d, args.budget)}
        # Truth is used only below, to measure the observable proposal policies.
        same = (truth[a] >= 0) & (truth[a] == truth[b])
        geo = geometry[cells]
        axial = np.flatnonzero(~stereo)
        near = (cdist(geo[axial, :2], geo[axial, :2]) <= 10) & (truth[axial, None] != truth[axial])
        overlapping = set(axial[near.any(1)])
        fragments = {}
        before = connectivity(pairs, anchor, aa, same, n)
        for tid in np.unique(truth[axial]):
            hits = axial[truth[axial] == tid]
            need = max(5, (len(hits)+1)//2)
            if tid >= 0 and len(hits) >= 5 and largest(before, hits) < need:
                fragments[int(tid)] = (hits, need, 2*len(overlapping.intersection(hits)) >= len(hits))
        packet = {'event_id': eid, 'fragmented': list(fragments), 'high_overlap_fragmented': [
            tid for tid, (_, _, overlap) in fragments.items() if overlap], 'methods': {}}
        eligible_found = {}
        for name, selected in arms.items():
            probs = anchor.copy()
            probs[selected] = np.nextafter(np.float32(RELAXED), np.float32(1))
            after = connectivity(pairs, probs, aa, same, n)
            tracks, _ = axial_two_pass(geo, drift, pairs, probs)
            counts, found = score_tracks(tracks, truth, stereo, DEFAULT_CONFIG)
            eligible_found[name] = set(found)
            restored = [tid for tid, (hits, need, _) in fragments.items() if largest(after, hits) >= need]
            packet['methods'][name] = dict(counts, selected_edges=len(selected),
                false_edges=int((~same[selected]).sum()), restored_graph_tracks=restored,
                restored_overlap_graph_tracks=[tid for tid in restored if fragments[tid][2]],
                found=found, recovered=sorted(set(found)-eligible_found['baseline']),
                lost=sorted(eligible_found['baseline']-set(found)))
        rows.append(packet)
        if len(rows) % 8 == 0:
            print(f'{len(rows)}/{args.events}', flush=True)
    output = dict(epochs=[m[1] for m in models], sha256=[sha(f) for f in (args.anchor,args.with_d,args.without_d)],
        partition='validation', budget=args.budget, equal_training_epochs=models[1][1] == models[2][1],
        fragmented=sum(len(row['fragmented']) for row in rows), high_overlap_fragmented=sum(
            len(row['high_overlap_fragmented']) for row in rows), summary=summarize(rows), events=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, output)
    print(json.dumps({k: v for k, v in output.items() if k != 'events'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
