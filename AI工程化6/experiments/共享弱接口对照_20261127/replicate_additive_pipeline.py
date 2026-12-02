"""Replay all additive recovery stages, in order, on fresh G: events."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import validate_circle_guided_growth as growth


SEED = 2026122116


def evaluate(first,second,head,gate):
    f,_,_,truth = first
    probe = growth.base.probe
    before_recover,before_multi = growth.recover,growth.supplement
    stages = {}
    durations = {}
    snapshots = {}

    def recover(*args,**kwargs):
        begin = perf_counter()
        tracks,activity = before_recover(*args,**kwargs)
        durations['first_recovery_plus_baseline'] = perf_counter()-begin
        snapshots['original'] = tracks[:activity['protected_count']]
        snapshots['first_recovery'] = tracks
        return tracks,activity

    def supplement(*args,**kwargs):
        begin = perf_counter()
        tracks,activity = before_multi(*args,**kwargs)
        durations['multifragment'] = perf_counter()-begin
        return tracks,activity

    growth.recover, growth.supplement = recover, supplement
    begin = perf_counter()
    try:
        result = growth.evaluate(first,second,head,gate)
    finally:
        growth.recover, growth.supplement = before_recover, before_multi
    durations['circle_candidate_study'] = max(0.,perf_counter()-begin-sum(durations.values()))
    for name,tracks in snapshots.items():
        stages[name] = probe.seeds(tracks,truth,f['stereo'],f['cells'])
    initial,first_found = [growth.matched_ids(snapshots[k],truth,f['stereo'],f['cells'])
                           for k in ('original','first_recovery')]
    assert initial<=first_found<=set(result['found'])
    return dict(result,stages=stages,durations=durations)


def main():
    base=growth.base
    probe=base.probe
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    prior=root/'circle_guided_axial_growth_20261220'
    out=root/'additive_pipeline_replication_20261221'
    out.mkdir(exist_ok=True)

    def load(p):
        return json.loads(p.read_text(encoding='utf8'))

    ref=load(prior/'contract.json')
    assert probe.sha(Path(growth.evaluate.__code__.co_filename))==ref['code']
    previous=load(prior/'summary.json')
    cuts={name:previous['routes'][name]['cut'] for name in ('control','grown')}
    seen=set()
    for path in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if path.parent!=out:
            seen.update(growth.integer_ids(load(path)))
    rng=np.random.default_rng(SEED)
    plan={}
    for j,name in enumerate(ref['plan']['test']):
        avail=np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan[name]=sorted(rng.choice(avail,50,replace=False).tolist())
    ids=sum(plan.values(),[])
    assert len(set(ids))==500 and not set(ids)&seen
    geometry_path=probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,settings=growth.load_settings(probe.WITH_D,geometry_path)
    gate,gate_hash=growth.load_gate()
    assert settings['confidence_sha256']==ref['head'] and gate_hash==ref['gate']
    contract=dict(plan=plan,code=probe.sha(Path(__file__)),source=probe.sha(prior/'contract.json'),
        cuts=cuts,gate=gate_hash,geometry=probe.sha(geometry_path))
    manifest=out/'contract.json'
    if manifest.exists():
        assert load(manifest)==contract
    else:
        probe.save_json(manifest,contract)
    geo=np.load(geometry_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    pending={}
    completed=0

    def drain():
        nonlocal completed
        ready,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in ready:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',job.result())
            completed+=1
            if completed%50==0:
                print('replication',completed,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        for name,events in plan.items():
            todo=[eid for eid in events if not (out/f'event_{eid:05d}.json').exists()]
            completed+=len(events)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(growth.read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=growth.observed(raw)
                packets=[base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,*packets,head,gate)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
    sample=[load(out/f'event_{eid:05d}.json') for eid in ids]
    draws=rng.integers(0,len(sample),(10000,len(sample)))
    modes=('original','first_recovery','multifragment','control_same_cut','control','grown')
    by_mode={name:[] for name in modes}
    coverage=Counter()
    for row in sample:
        stats=dict(row['stages'],multifragment=row['baseline'])
        stats.update({n:growth.select(row,cuts[n],n) for n in ('control','grown')})
        stats['control_same_cut']=growth.select(row,cuts['grown'],'control')
        for name in modes:
            by_mode[name].append(stats[name])
        pool=[{t['match'] for t in row[r] if t['match'] is not None}-set(row['found']) for r in ('control','grown')]
        coverage.update(control=len(pool[0]),grown=len(pool[1]),growth_only=len(pool[1]-pool[0]))
    report={}
    for name,records in by_mode.items():
        t=Counter()
        for row in records:
            t.update(row)
        pair={}
        for label in ('original','multifragment','control_same_cut'):
            data=np.array([[a['matched_tracks']-b['matched_tracks'],a['truth_tracks']]
                            for a,b in zip(records,by_mode[label])])
            z=data[draws].sum(1)
            pair[label]=np.quantile(100*z[:,0]/z[:,1],[.025,.975]).tolist()
        report[name]=dict(counts=t,efficiency=t['matched_tracks']/t['truth_tracks'],fake_rate=growth.fake(t),ci_pp=pair)
    probe.save_json(out/'summary.json',dict(events=len(sample),results=report,coverage=coverage,
         fit_attempts=sum(r['fits'] for r in sample),growth_fits=sum(r['growth_fits'] for r in sample),
         phase_seconds_median={name:float(np.median([r['durations'][name] for r in sample]))
                               for name in sample[0]['durations']}))


if __name__=='__main__':
    main()
