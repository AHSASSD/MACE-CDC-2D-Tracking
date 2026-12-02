"""Compare checkpoints in the same two-stage reconstruction on the triplet holdout."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import torch

from evaluate_g_deadtime import base, score
from common import JointEventDataset
from deadtime_graph import DeadtimeGraphDataset


@torch.inference_mode()
def main():
    probe = base.probe
    base.budget.make_worker()
    data = probe.DATA_ROOT
    run = data.parent/'joint_training/shared_with_d_20261128'
    weight = run/'best_interaction_network_joint_no_time.pth'
    overlay = data.parent/'deadtime_overlay_100ns_20261126.json'
    meta = json.loads((run/'model_metadata_joint_no_time.json').read_text(encoding='utf-8'))
    triplet = json.loads((run/'triplets/evaluation.json').read_text(encoding='utf-8'))
    assert triplet['final_split']=='test'
    assert probe.sha(probe.WITH_D)==meta['initial_weights_sha256']
    assert probe.sha(overlay)==meta['deadtime_overlay_sha256']
    ids = [x['event_id'] for x in triplet['evaluation']['events']]
    ds = DeadtimeGraphDataset(JointEventDataset(data,'test'),overlay,data)
    indices = {int(eid):i for i,eid in enumerate(ds.base.ids)}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device)
              for w in (probe.WITH_D,weight)]
    pending = []
    rows = []
    arm_keys = base.ARMS[:2]
    names = ('epoch126','shared_epoch18')

    def drain():
        eid, future = pending.pop(0)
        methods = dict(zip(names,(future.result()[k] for k in arm_keys)))
        rows.append(dict(event=eid,methods=methods))
        if len(rows)%16==0:
            print(f'{len(rows)}/{len(ids)}',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for eid in ids:
            g = ds[indices[eid]]
            cells, hits, truth = (x.numpy() for x in (g.cell_id,g.hit_id,g.truth))
            shared = ds.events[str(eid)][1]
            with np.load(data/'events'/f'event_{eid:05d}.npz') as raw:
                keep = ~np.isin(raw['hit_id'],ds.events[str(eid)][0])
                assert np.array_equal(raw['hit_id'][keep],hits)
                drift = raw['d'][keep]
            geo = ds.base.geometry[cells]
            half = g.edge_index.shape[1]//2
            pairs, stereo = g.edge_index[:,:half].numpy(),g.stereo.numpy()
            assert np.array_equal(pairs,g.edge_index[:,half:].flip(0).numpy())
            g = g.to(device)
            inputs = []
            for model in models:
                with torch.autocast(device.type,enabled=device.type=='cuda'):
                    p = probe.forward_edge_logits(model,g).float().sigmoid().cpu().numpy()
                f = dict(pairs=pairs,p=(p[:half]+p[half:])/2,cells=cells,stereo=stereo)
                inputs.append((f,geo,drift,truth))
            pending.append((eid,pool.submit(score,inputs,[(hits,shared)]*2)))
            if len(pending)>=8:
                drain()
        while pending:
            drain()
    base.ARMS = names
    stats = base.summarize(rows)
    for name in names:
        stats[name]['compatible_at_05'] = {
            key:dict(zip(('tp','fp','fn','shared_kept','shared_total'),
                         map(int,np.sum([r['methods'][name]['compatible'][key] for r in rows],axis=0))))
            for key in ('AA','AS','SS')}
    probe.save_json(run/'two_stage_holdout.json',dict(events=len(rows),methods=stats,details=rows,
                                                    weight=probe.sha(weight),overlay=probe.sha(overlay)))


if __name__=='__main__':
    main()
