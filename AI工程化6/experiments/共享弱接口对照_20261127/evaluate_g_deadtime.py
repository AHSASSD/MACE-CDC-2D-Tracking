"""Reuse the frozen G-drive sample with per-wire 100 ns detector replay."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import evaluate_g_drive as base
from deadtime_graph import compatible_labels
from prepare_deadtime_overlay import replay

probe=base.probe
OUT=base.OUT.parent/'g_drive_deadtime'
DEAD_NS=100.


def read_events(path,ids):
    parts=defaultdict(list)
    for batch in pd.read_csv(path,usecols=base.FIELDS+['t'],chunksize=100_000):
        for eid,rows in batch.loc[batch.EvtID.isin(ids)].groupby('EvtID',sort=False):
            parts[int(eid)].append(rows)
    assert set(parts)==set(ids)
    return {i:pd.concat(p) for i,p in parts.items()}


def observed(frame):
    assert frame.HitID.is_unique and np.isfinite(frame.t).all()
    ordered=frame.assign(selected=frame.Good.eq(True)&frame.CreatProc.eq('ExtendedDecayWithSpin'))
    ordered=ordered.sort_values(['CellID','t','HitID'],kind='stable')
    removed,shared=replay(ordered[['CellID','t','HitID','TrkID','selected']].itertuples(index=False,name=None),DEAD_NS)
    kept=ordered.loc[ordered.selected&~ordered.HitID.isin(removed)].sort_values('HitID',kind='stable')
    assert len(kept)+len(removed)==int(ordered.selected.sum())
    return kept,removed,shared


def score(inputs,details):
    results=base.evaluate(inputs)
    for arm,(f,_,_,truth),(hits,shared) in zip(base.ARMS,inputs,details):
        u,v=f['pairs']
        positive,extra=compatible_labels(f['pairs'],truth,hits,shared)
        types=f['stereo'][u].astype(int)+f['stereo'][v].astype(int)
        cut=f['p']>=.5
        results[arm]['compatible']={}
        for kind,key in enumerate(('AA','AS','SS')):
            use=types==kind
            results[arm]['compatible'][key]=[int((use&m).sum()) for m in
                (positive&cut,~positive&cut,positive&~cut,extra&cut,extra)]
    return results


def main():
    assert replay([(1,0.,1,10,True),(1,70.,2,20,True),(1,100.,3,30,True)],DEAD_NS)==([2],[(1,20)])
    assert replay([(1,0.,1,10,False),(1,70.,2,20,True)],DEAD_NS)==([2],[])
    base.budget.make_worker()
    parent=base.OUT/'contract.json'
    before=json.loads(parent.read_text(encoding='utf-8'))
    plans=before['plans']
    geometry_path=probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(geometry_path)==before['geometry'] and probe.sha(probe.WITH_D)==before['weight']
    geometry=np.load(geometry_path)
    OUT.mkdir(exist_ok=True)
    spec=dict(parent=probe.sha(parent),dead_ns=DEAD_NS,clock='CSV t',code=probe.sha(Path(__file__)),
              replay=probe.sha(probe.DATA_ROOT.parent/'prepare_deadtime_overlay.py'))
    manifest=OUT/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==spec
    else:
        probe.save_json(manifest,spec)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending={}
    progress=0
    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        def drain():
            nonlocal progress
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                eid,details=pending.pop(future)
                probe.save_json(OUT/f'event_{eid:05d}.json',dict(event=eid,replay=details,methods=future.result()))
                progress+=1
                if progress%10==0:
                    print(f'{progress}/200',flush=True)
        for name,ids in plans.items():
            todo=[i for i in ids if not (OUT/f'event_{i:05d}.json').exists()]
            progress+=len(ids)-len(todo)
            if not todo:
                continue
            first,second=(read_events(base.ROOT/arm/name,todo) for arm in base.ARMS[:2])
            print(name,'replaying',flush=True)
            for i in todo:
                a,ra,sa=observed(first[i])
                b,rb,sb=observed(second[i])
                assert a.PoolEvtID.nunique()==b.PoolEvtID.nunique()==1 and a.PoolEvtID.iloc[0]==b.PoolEvtID.iloc[0]
                packet=[base.prepare(frame,d,geometry,model,device) for frame,d in
                        ((a,a.d.to_numpy()),(b,b.d.to_numpy()),(a,a.d_true.to_numpy()))]
                details=[(x.HitID.to_numpy(np.int64),s) for x,s in ((a,sa),(b,sb),(a,sa))]
                summary={k:dict(removed=len(r),shared=len(s)) for k,r,s in
                         zip(base.ARMS,(ra,rb,ra),(sa,sb,sa))}
                pending[pool.submit(score,packet,details)]=(i,summary)
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows=[json.loads((OUT/f'event_{i:05d}.json').read_text(encoding='utf-8')) for ids in plans.values() for i in ids]
    summary=base.summarize(rows)
    assert len(rows)==200
    for arm in base.ARMS:
        summary[arm]['replay']=dict(Counter({
            'removed':sum(r['replay'][arm]['removed'] for r in rows),
            'shared':sum(r['replay'][arm]['shared'] for r in rows),
            'shared_events':sum(r['replay'][arm]['shared']>0 for r in rows)}))
        summary[arm]['compatible_at_05']={}
        for key in ('AA','AS','SS'):
            tp,fp,fn,sp,st=map(int,np.sum([r['methods'][arm]['compatible'][key] for r in rows],axis=0))
            summary[arm]['compatible_at_05'][key]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/max(1,2*tp+fp+fn),
                                                      shared_kept=sp,shared_total=st)
    probe.save_json(OUT/'summary.json',dict(events=len(rows),methods=summary))


if __name__=='__main__':
    main()
