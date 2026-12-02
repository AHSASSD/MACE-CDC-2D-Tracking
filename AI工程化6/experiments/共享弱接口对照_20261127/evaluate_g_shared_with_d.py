"""Retest the shared-with-d checkpoint on the frozen G-drive sample."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_g_deadtime import DEAD_NS, OUT as BASELINE, base, observed, read_events, score
from shared_geometry_v2 import BINS, operating_points
from deadtime_graph import compatible_labels


def evaluate(inputs, memberships):
    result = score(inputs, memberships)
    for arm, (f, _, _, truth), (hits, shared) in zip(base.ARMS, inputs, memberships):
        positive, extra = compatible_labels(f['pairs'],truth,hits,shared)
        bins = np.minimum((f['p']*BINS).astype(np.int64),BINS-1)
        hist = np.bincount(BINS*(positive.astype(np.int64)+extra)+bins,minlength=3*BINS)
        result[arm]['edge_histogram'] = hist.reshape(3,BINS)
    return result


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent
    run = root/'joint_training/shared_with_d_20261128'
    weight = run/'best_interaction_network_joint_no_time.pth'
    out = run/'g_drive_test'
    out.mkdir(exist_ok=True)
    parent = base.OUT/'contract.json'
    plans = json.loads(parent.read_text(encoding='utf-8'))
    earlier = json.loads((BASELINE/'contract.json').read_text(encoding='utf-8'))
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(parent)==earlier['parent'] and DEAD_NS==earlier['dead_ns']
    assert probe.sha(geometry_path)==plans['geometry'] and probe.sha(probe.WITH_D)==plans['weight']
    geometry = np.load(geometry_path)
    contract = dict(source_plan=probe.sha(parent),reference=probe.sha(BASELINE/'summary.json'),
                    geometry=probe.sha(geometry_path),baseline_weight=probe.sha(probe.WITH_D),
                    weight=probe.sha(weight),dead_ns=DEAD_NS,code=probe.sha(Path(__file__)))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),weight,device)
    arms = base.ARMS[:2]
    pending = {}
    count = 0

    def drain():
        nonlocal count
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            eid = pending.pop(future)
            result = future.result()
            for data in result.values():
                data['edge_histogram'] = data['edge_histogram'].tolist()
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,methods=result))
            count += 1
            if count%20==0:
                print(f'{count}/200',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in plans['plans'].items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            count += len(ids)-len(todo)
            if not todo:
                continue
            files = [read_events(base.ROOT/arm/name,todo) for arm in arms]
            for eid in todo:
                prior = json.loads((BASELINE/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
                inputs, memberships = [], []
                for arm,file in zip(arms,files):
                    frame,removed,shared = observed(file[eid])
                    assert prior['replay'][arm]==dict(removed=len(removed),shared=len(shared))
                    memberships.append((frame.HitID.to_numpy(np.int64),shared))
                    data = base.prepare(frame,frame.d.to_numpy(),geometry,model,device)
                    assert len(data[3])==prior['methods'][arm]['hits']
                    inputs.append(data)
                pending[pool.submit(evaluate,inputs,memberships)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in plans['plans'].values() for eid in ids]
    assert len(rows)==200
    base.ARMS = arms
    stats = base.summarize(rows)
    for arm in arms:
        hist = np.sum([r['methods'][arm]['edge_histogram'] for r in rows],axis=0)
        stats[arm]['compatible'] = operating_points(hist)
        stats[arm]['compatible_at_05'] = {
            kind:dict(zip(('tp','fp','fn','shared_kept','shared_total'),
                          map(int,np.sum([r['methods'][arm]['compatible'][kind] for r in rows],axis=0))))
            for kind in ('AA','AS','SS')}
    probe.save_json(out/'summary.json',dict(events=len(rows),methods=stats,contract=contract))


if __name__=='__main__':
    main()
