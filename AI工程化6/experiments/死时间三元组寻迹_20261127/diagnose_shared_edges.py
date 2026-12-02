"""Diagnose geometry, supervision balance and recoverable shared branches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_shared_edges import DATA_ROOT, HERE, ROOT, DeadtimeGraphDataset, JointEventDataset, forward_edge_logits, load, save_json, sha
from common import EDGE_FEATURES


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full = json.loads((HERE/'edge_recall_validation_full.json').read_text(encoding='utf-8'))
    source = json.loads((HERE/'edge_recall_validation_384.json').read_text(encoding='utf-8'))
    new = full['results']['shared_trained']
    cut = new['all']['at_precision']['0.9']['threshold']
    weights = HERE/'weights/best_interaction_network_joint_no_time.pth'
    overlay = ROOT/'deadtime_overlay_100ns_20261126.json'
    if sha(weights) != new['sha256'] or sha(overlay) != full['overlay_sha256']:
        raise ValueError('Diagnostic inputs differ from full validation')
    net = load(torch.load(weights,map_location='cpu',weights_only=True),device)
    ds = DeadtimeGraphDataset(JointEventDataset(DATA_ROOT,'validation'),overlay,DATA_ROOT)
    lookup = {int(eid): i for i,eid in enumerate(ds.base.ids)}
    bounds = [0, 10, 30, 60, 90, 121]
    # Counts are undirected; categories are false, ordinary true, shared-only true.
    total = np.zeros((3,len(bounds)-1,3), dtype=np.int64)
    kept = np.zeros_like(total)
    gradient = np.zeros(3)
    sides = np.zeros((4,4),dtype=np.int64)
    for i, eid in enumerate(source['event_ids'],1):
        g = ds[lookup[eid]]
        half = g.num_edges//2
        a,b = g.edge_index[:,:half].numpy()
        if not torch.equal(g.edge_index[:, :half],g.edge_index.flip(0)[:, half:]):
            raise ValueError('Expected mirrored edge ordering')
        owner, hit = g.truth.numpy(),g.hit_id.numpy()
        cat = g.y[:half].numpy().astype(int) + g.shared_only[:half].numpy()
        kind = g.edge_kind[:half].numpy()
        dist = 800*g.edge_attr[:half,EDGE_FEATURES.index('finite_common_z_min_xy/800')].numpy()
        distance_group = np.searchsorted(bounds[1:-1],dist,side='right')
        key = (kind*(len(bounds)-1)+distance_group)*3+cat
        with torch.autocast(device.type, enabled=device.type=='cuda'):
            directed = forward_edge_logits(net,g.to(device),without_d=True).float().sigmoid().cpu().numpy()
        score = (directed[:half]+directed[half:])/2
        pred = score >= cut
        total += np.bincount(key,minlength=total.size).reshape(total.shape)
        kept += np.bincount(key[pred],minlength=kept.size).reshape(kept.shape)
        # Magnitude of each score's focal-loss derivative, weighted as in training.
        category = np.tile(cat,2)
        pt = np.where(category==0,1-directed,directed).clip(1e-8,1.)
        weight = 1+3*(category==2)
        magnitude = .5*(1-pt)**2*((1-pt)-2*pt*np.log(pt))*weight/weight.sum()
        gradient += np.bincount(category,weights=magnitude,minlength=3)
        node = {int(h): k for k,h in enumerate(hit)}
        for winner, tid in ds.events[str(eid)][1]:
            k = node[winner]
            target = ((a==k)&(owner[b]==tid)) | ((b==k)&(owner[a]==tid))
            sides[min(3,int(target.sum())),min(3,int((target&pred).sum()))] += 1
        if i % 64 == 0:
            print(f'{i}/{len(source["event_ids"])} events',flush=True)
    result = dict(
        epoch=new['epoch'],event_ids=source['event_ids'],threshold=cut, types=['AA','AS','SS'],
        categories=['false','ordinary_true','shared_true'],distance_bounds_mm=bounds,
        counts=total.tolist(),predicted_positive=kept.tolist(),
        validation_focal_score_gradient_fraction=(gradient/max(gradient.sum(),1e-12)).tolist(),
        validation_focal_positive_score_gradient_shared_fraction=float(gradient[2]/max(gradient[1:].sum(),1e-12)),
        shared_node_to_suppressed_track_edge_counts=sides.tolist(),
        shared_node_count_bins=['0','1','2','3_or_more'])
    save_json(args.output,result)
    print('distance totals',total.sum(0).tolist(),flush=True)
    print('distance kept',kept.sum(0).tolist(),flush=True)
    for k in ('validation_focal_score_gradient_fraction','validation_focal_positive_score_gradient_shared_fraction',
              'shared_node_to_suppressed_track_edge_counts'):
        print(k,result[k],flush=True)


if __name__ == '__main__':
    main()
