"""Replay a stricter isolated-hit cut on the same frozen 128-event sample."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED,ProcessPoolExecutor,wait
import json
from pathlib import Path

import numpy as np
import torch

import compare_yu_residual_ca as yu

budget=yu.budget
probe=yu.probe
OUT=yu.OUT/'strict_cut'


def evaluate(task,old):
    plan,f,geo,d,truth,base=task
    remove=yu.orphan_masks(f)['joint_0.575']
    assert old['plan']==plan
    if not remove.any():
        return dict(plan=plan,arm=old['methods']['joint_baseline'])
    filtered=dict(f,p=f['p'].copy())
    filtered['p'][remove[f['pairs']].any(0)]=0.
    selected,_=probe.axial_two_pass(geo,d,f['pairs'],filtered['p'])
    assert all(not remove[row['indices']].any() for row in selected)
    arm=budget.evaluate_tracks({'strict':selected},filtered,geo,d,truth)['strict']
    ids,n=np.unique(truth[(truth>=0)&~f['stereo']],return_counts=True)
    short={int(i) for i,count in zip(ids,n) if yu.MIN_HITS<=count<=yu.MAX_HITS}
    arm['short_found']=sorted(short&set(arm['found']))
    return dict(plan=plan,arm=arm)


def main():
    budget.make_worker()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    parent=yu.OUT/'contract.json'
    plan=json.loads(parent.read_text(encoding='utf-8'))['plan']
    OUT.mkdir(exist_ok=True)
    contract=dict(parent=probe.sha(parent),code=probe.sha(Path(__file__)),cut=.575,model=probe.sha(probe.WITH_D))
    c=OUT/'contract.json'
    if c.exists():
        assert json.loads(c.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(c,contract)
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    paths=[OUT/f"event_{r['event']:05d}.json" for r in plan]
    pending={}
    completed=sum(path.exists() for path in paths)
    with ProcessPoolExecutor(max_workers=4,initializer=budget.make_worker) as pool:
        def drain():
            nonlocal completed
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                probe.save_json(pending.pop(future),future.result())
                completed+=1
                if completed%16==0 or completed==len(plan):
                    print(f'strict-cut {completed}/{len(plan)}',flush=True)
        for row,path in zip(plan,paths):
            if path.exists():
                continue
            old=json.loads((yu.OUT/path.name).read_text(encoding='utf-8'))
            task=yu.prepare(row,dataset,source.geometry,model,device)
            pending[pool.submit(evaluate,task,old)]=path
            if len(pending)>=8:
                drain()
        while pending:
            drain()
    tracks,seeds=Counter(),Counter()
    lost_hits=gain=loss=short=0
    changes=Counter()
    groups={str(i):Counter() for i in range(4)}
    for path in paths:
        value=json.loads(path.read_text(encoding='utf-8'))
        arm=value['arm']
        base=json.loads((yu.OUT/path.name).read_text(encoding='utf-8'))['methods']['joint_baseline']
        tracks.update(arm['counts'])
        seeds.update(arm['seeds'])
        lost_hits+=len(set(base['correct_axial'])-set(arm['correct_axial']))
        gain+=len(set(arm['found'])-set(base['found']))
        loss+=len(set(base['found'])-set(arm['found']))
        short+=len(arm['short_found'])
        delta=arm['seeds']['matched_tracks']-base['seeds']['matched_tracks']
        changes[delta]+=1
        groups[str(value['plan']['group'])].update(correct_seed_delta=delta,
            fake_seed_delta=arm['seeds'].get('fake_candidates',0)-base['seeds'].get('fake_candidates',0))
    probe.save_json(OUT/'summary.json',dict(events=len(plan),tracks=probe.summarize([tracks]),seeds=dict(seeds),
                   correct_axial_lost=lost_hits,gained=gain,lost=loss,short=short,
                   paired_seed_deltas=dict(changes),strata={k:dict(v) for k,v in groups.items()}))


if __name__=='__main__':
    main()
