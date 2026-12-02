"""Separate drift-feature loss from stereo-message effects on AA scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_shared_edges import (
    BINS, DATA_ROOT, HERE, MASK, ROOT, DeadtimeGraphDataset, JointEventDataset,
    forward_edge_logits, load, save_json, sha, summarize,
)


def observe(hist, graph, net, mask_d, device, axial_only=False):
    half = graph.num_edges//2
    if not torch.equal(graph.edge_index[:, :half],graph.edge_index.flip(0)[:, half:]):
        raise ValueError('Expected mirrored edges')
    kinds = graph.edge_kind[:half].numpy()
    category = graph.y[:half].numpy().astype(np.int64)
    if hasattr(graph, 'shared_only'):
        category += graph.shared_only[:half].numpy()
    keep = (kinds == 0) if axial_only else np.ones(half, dtype=bool)
    with torch.autocast(device.type, enabled=device.type=='cuda'):
        output = forward_edge_logits(net,graph.clone().to(device),without_d=mask_d)
    scores = output.float().sigmoid().cpu().numpy()
    if len(scores)!=2*half or not np.isfinite(scores).all():
        raise ValueError('Incomplete or nonfinite scores')
    score = (scores[:half] + scores[half:])/2
    bucket = np.minimum((score[keep]*BINS).astype(np.int64), BINS-1)
    key = (3*kinds[keep]+category[keep])*BINS+bucket
    hist += np.bincount(key,minlength=hist.size).reshape(hist.shape)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events',type=int,default=256)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old = ROOT/'experiments/漂移距离消融_20261125/snapshot_20261125'
    wd = old/'with_d_epoch25_state.pth'
    nd = old/'without_d_state.pth'
    one = torch.load(wd,map_location='cpu',weights_only=False)
    two = torch.load(nd,map_location='cpu',weights_only=False)
    if not (one['epoch']==two['epoch']==25 and one['config'].get('masked_features') is None
            and two['config'].get('masked_features')==MASK):
        raise ValueError('Expected the paired 25-epoch checkpoints')
    drift_model = load(one['model'],device)
    no_d_model = load(two['model'],device)
    latest = HERE/'weights/best_interaction_network_joint_no_time.pth'
    shared = load(torch.load(latest,map_location='cpu',weights_only=True),device)
    overlay = ROOT/'deadtime_overlay_100ns_20261126.json'
    base = JointEventDataset(DATA_ROOT,'validation')
    replay = DeadtimeGraphDataset(base,overlay,DATA_ROOT)
    if not 1 <= args.events <= len(base):
        parser.error('Invalid event count')
    indices = np.sort(np.random.default_rng(20261127).choice(len(base),args.events,replace=False))
    names = ('with_d','without_d','full_messages_aa','axial_only_messages_aa')
    hist = {name:np.zeros((3,3,BINS),dtype=np.int64) for name in names}
    for count, index in enumerate(indices,1):
        graph = base[int(index)]
        observe(hist['with_d'],graph,drift_model,False,device)
        observe(hist['without_d'],graph,no_d_model,True,device)
        full = replay[int(index)]
        axial = full.edge_subgraph(full.edge_kind==0)
        observe(hist['full_messages_aa'],full,shared,True,device,axial_only=True)
        observe(hist['axial_only_messages_aa'],axial,shared,True,device,axial_only=True)
        if count % 64==0 or count==len(indices):
            print(f'{count}/{len(indices)}',flush=True)
    if not np.array_equal(hist['full_messages_aa'].sum(2),hist['axial_only_messages_aa'].sum(2)):
        raise ValueError('AA comparison does not have identical support')
    results = {key:{kind:summarize(h[i]) for i,kind in enumerate(('AA','AS','SS')) if h[i].sum()}
               for key,h in hist.items()}
    save_json(args.output,dict(results=results,event_ids=[int(base.ids[i]) for i in indices],
        source_sha256={p.name:sha(p) for p in (wd,nd,latest,overlay)},
        comparison={'with_without_d':'original validation graphs; both from epoch 25',
                    'stereo_messages':'identical AA edges after 100ns dead time; frozen shared weights epoch 18'}))
    for key,types in results.items():
        for kind,data in types.items():
            print(key,kind,json.dumps(data['at_precision']['0.9']),flush=True)


if __name__=='__main__':
    main()
