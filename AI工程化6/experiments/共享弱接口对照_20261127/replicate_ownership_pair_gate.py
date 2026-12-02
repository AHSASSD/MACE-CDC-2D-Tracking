"""Replicate frozen local replacement and ablate its expensive candidate routes."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch

from train_ownership_pair_gate import pair_features
import validate_ownership_repair as repair


SEED = 2026121719
OFF = (1.,2.,2.)


def score(row, gate, only_multi):
    center,scale,coef=(np.asarray(gate[k]) for k in ('mean','scale','coefs'))
    ranked=[]
    for c in row['competition']:
        old=row['incumbents'][c['index']]
        entries=[]
        for candidate in c['candidates']:
            if only_multi and 'multifragment' not in candidate['sources']:
                continue
            t=dict(candidate,sources=['multifragment']) if only_multi else dict(candidate)
            x=pair_features(old,c,t)
            t['probability']=float(expit(((x-center)/scale)@coef+gate['intercept']))
            entries.append(t)
        if entries:
            ranked.append(dict(c,old_probability=0.,candidates=entries))
    return dict(row,competition=ranked)


def collect(first,second,head,multi,quality):
    original=repair.supplement
    time_multi=0.
    def timed(*args,**kwargs):
        nonlocal time_multi
        started=perf_counter()
        value=original(*args,**kwargs)
        if 'focus_axial' in kwargs:
            time_multi+=perf_counter()-started
        return value
    repair.supplement=timed
    try:
        row=repair.collect(first,second,head,multi,quality)
    finally:
        repair.supplement=original
    row['multi_seconds']=time_multi
    return row


def main():
    probe=repair.base.probe
    repair.base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    previous=root/'ownership_repair_20261216'
    out=root/'ownership_repair_replication_20261217'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    ref=load(previous/'contract.json')
    gate_path=previous/'paired_gate'/'selection.json'
    quality_path=root/'local_recompetition_20261208'/'model.json'
    gate,quality=load(gate_path),load(quality_path)
    assert probe.sha(quality_path)==ref['quality'] and probe.sha(previous/'contract.json')==gate['source']
    assert probe.sha(Path(repair.collect.__code__.co_filename))==ref['code']
    full_setting=tuple(gate['setting'])
    cal_ids=sum(ref['plan']['test'].values(),[])
    cal=[load(previous/f'event_{i:05d}.json') for i in cal_ids]
    base_cal,_=repair.aggregate(cal,OFF)
    full_cal,_=repair.aggregate([score(r,gate,False) for r in cal],full_setting)
    assert full_cal==load(previous/'paired_gate'/'summary.json')['selected']
    fast_cal=[score(r,gate,True) for r in cal]
    eligible=[]
    for cut in (OFF,*[(1.,float(t),0.) for t in np.linspace(.60,.975,16)]):
        count,activity=repair.aggregate(fast_cal,cut)
        if (count['fake_candidates']<=base_cal['fake_candidates'] and
            count['clone_candidates']<=base_cal['clone_candidates'] and not activity['lost']):
            eligible.append((cut,count,activity))
    fast_cut,fast_counts,fast_activity=max(eligible,key=lambda x:(x[1]['matched_tracks'],-x[1]['fake_candidates'],x[0]))
    seen=set()
    for path in [*root.glob('*/contract.json'),repair.base.OUT/'contract.json']:
        if path.parent!=out:
            seen.update(repair.integer_ids(load(path)))
    rng=np.random.default_rng(SEED)
    plan={}
    for j,name in enumerate(ref['plan']['test']):
        avail=np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan[name]=sorted(rng.choice(avail,50,replace=False).tolist())
    ids=sum(plan.values(),[])
    assert len(set(ids))==500 and not set(ids)&seen
    geom=probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,_=repair.load_settings(probe.WITH_D,geom)
    multi,multi_hash=repair.load_gate()
    assert multi_hash==ref['gate']
    settings=dict(plan=plan,code=probe.sha(Path(__file__)),freeze=probe.sha(gate_path),
        quality=ref['quality'],baseline=ref['head'],multi=multi_hash,full=list(full_setting),
        fast=list(fast_cut),calibration=dict(baseline=base_cal,full=full_cal,fast=fast_counts,activity=fast_activity))
    manifest=out/'contract.json'
    if manifest.exists():
        assert load(manifest)==settings
    else:
        probe.save_json(manifest,settings)
    print('fast calibration',fast_cut,fast_activity,flush=True)

    geo=np.load(geom)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    pending={}
    n=0

    def drain():
        nonlocal n
        ready,_=wait(pending,return_when=FIRST_COMPLETED)
        for task in ready:
            eid=pending.pop(task)
            probe.save_json(out/f'event_{eid:05d}.json',task.result())
            n+=1
            if n%50==0:
                print('replication',n,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=repair.base.budget.make_worker) as pool:
        for name,events in plan.items():
            todo=[eid for eid in events if not (out/f'event_{eid:05d}.json').exists()]
            n+=len(events)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(repair.read_events(repair.base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=repair.observed(raw)
                packets=[repair.base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(collect,*packets,head,multi,quality)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
    raw=[load(out/f'event_{eid:05d}.json') for eid in ids]
    baseline,_=repair.aggregate(raw,OFF)
    choices={}
    draws=rng.integers(0,len(raw),(10000,len(raw)))
    for name,cut,ablation in (('full',full_setting,False),('multi_only',fast_cut,True)):
        rows=[score(r,gate,ablation) for r in raw]
        counts,activity=repair.aggregate(rows,cut)
        changes=np.asarray([[repair.outcome(r,*cut)[0]['matched_tracks']-r['baseline']['matched_tracks'],
                             r['baseline']['truth_tracks']] for r in rows])
        sampled=changes[draws].sum(1)
        choices[name]=dict(counts=counts,activity=activity,fake_rate=repair.fake(counts),
                           efficiency=counts['matched_tracks']/counts['truth_tracks'],
                           ci_pp=np.quantile(100*sampled[:,0]/sampled[:,1],[.025,.975]).tolist())
    wall=np.array([r['seconds'] for r in raw])
    core=np.array([r['multi_seconds'] for r in raw])
    assert np.all(wall>=core)
    probe.save_json(out/'summary.json',dict(events=len(raw),baseline=baseline,choices=choices,
        coverage=repair.coverage(raw),timing=dict(full_median=float(np.median(wall)),multi_fit_median=float(np.median(core)),
        full_sum=float(wall.sum()),multi_fit_sum=float(core.sum()))))


if __name__=='__main__':
    main()
