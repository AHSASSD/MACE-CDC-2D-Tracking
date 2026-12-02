"""Evaluate the frozen joint model while streaming selected events from G:."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import compare_yu_residual_ca as yu
from common import build_graph

probe=yu.probe
budget=yu.budget
OUT=budget.HERE/'g_drive_evaluation'
ROOT=Path('G:/')
ARMS=('smeared','unsmeared','same_hits_clean_d')
FIELDS=['EvtID','PoolEvtID','Good','CreatProc','CellID','HitID','TrkID','d','d_true','WireType']


def read_events(path,ids):
    parts=defaultdict(list)
    for batch in pd.read_csv(path,usecols=FIELDS,chunksize=100_000):
        keep=batch['EvtID'].isin(ids)&batch['Good'].eq(True)&batch['CreatProc'].eq('ExtendedDecayWithSpin')
        for eid,rows in batch.loc[keep].groupby('EvtID',sort=False):
            parts[int(eid)].append(rows)
    assert set(parts)==set(ids),(path,len(parts))
    return {i:pd.concat(p).sort_values('HitID',kind='stable') for i,p in parts.items()}


@torch.no_grad()
def prepare(rows,drift,geometry,model,device):
    cell=rows.CellID.to_numpy(np.int64)
    hit=rows.HitID.to_numpy(np.int64)
    truth=rows.TrkID.to_numpy(np.int64)
    g=build_graph(cell,drift,hit,geometry,truth,int(rows.EvtID.iloc[0]))
    stereo=g.stereo.numpy()
    assert np.array_equal(stereo,rows.WireType.eq('Stereo').to_numpy())
    g=g.to(device)
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        p=probe.forward_edge_logits(model,g).sigmoid().float().cpu().numpy()
    half=len(p)//2
    pairs=g.edge_index[:,:half].cpu().numpy()
    assert np.array_equal(pairs,g.edge_index[:,half:].flip(0).cpu().numpy())
    return dict(pairs=pairs,p=(p[:half]+p[half:])/2,cells=cell,stereo=stereo),geometry[cell],drift,truth


def evaluate(inputs):
    results={}
    for arm,(f,geo,d,truth) in zip(ARMS,inputs):
        tracks,_=probe.axial_two_pass(geo,d,f['pairs'],f['p'])
        scored=budget.evaluate_tracks({arm:tracks},f,geo,d,truth)[arm]
        u,v=f['pairs']
        masks=f['stereo'][u].astype(int)+f['stereo'][v].astype(int)
        positive=(truth[u]==truth[v])&(truth[u]>=0)
        scores=f['p']>=.5
        edges={}
        for kind,k in enumerate(('AA','AS','SS')):
            use=masks==kind
            edges[k]=[int((use & x).sum()) for x in (positive&scores,~positive&scores,positive&~scores)]
        n=np.unique(truth[~f['stereo']&(truth>=0)],return_counts=True)[1]
        results[arm]=dict(edges=edges,counts=scored['counts'],seeds=scored['seeds'],
                          hits=len(truth),short=int(((n>=5)&(n<=8)).sum()))
    return results


def summarize(records):
    result={}
    for arm in ARMS:
        rows=[r['methods'][arm] for r in records]
        seeds=Counter()
        for r in rows:
            seeds.update(r['seeds'])
        edges={}
        for k in ('AA','AS','SS'):
            tp,fp,fn=map(int,np.sum([r['edges'][k] for r in rows],axis=0))
            edges[k]=dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                          f1=2*tp/max(1,2*tp+fp+fn))
        result[arm]=dict(hits=sum(r['hits'] for r in rows),tracks=probe.summarize([r['counts'] for r in rows]),
                         seeds=dict(seeds),edges_at_05=edges)
    return result


def main():
    budget.make_worker()
    source=probe.DATA_ROOT/'wire_geometry.npy'
    geometry=np.load(source)
    files=sorted((ROOT/'smeared').glob('CDCSimHit_*_evt*.csv'))
    assert len(files)==10
    rng=np.random.default_rng(20261128)
    plans={}
    for p in files:
        m=re.search(r'_evt(\d+)_(\d+)\.csv$',p.name)
        assert m and (ROOT/'unsmeared'/p.name).is_file()
        lo,hi=map(int,m.groups())
        plans[p.name]=sorted(rng.choice(np.arange(lo,hi+1),20,replace=False).tolist())
    OUT.mkdir(exist_ok=True)
    contract=dict(sources=[str(ROOT/k) for k in ARMS[:2]],plans=plans,weight=probe.sha(probe.WITH_D),
                  geometry=probe.sha(source),code=probe.sha(Path(__file__)),deadtime_replay=False)
    path=OUT/'contract.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(path,contract)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending={}
    done_count=0
    with ProcessPoolExecutor(max_workers=4,initializer=budget.make_worker) as pool:
        def drain():
            nonlocal done_count
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                event,info=pending.pop(future)
                probe.save_json(OUT/f'event_{event:05d}.json',dict(info,methods=future.result()))
                done_count+=1
                if done_count%10==0:
                    print(f'{done_count}/200',flush=True)
        for name,ids in plans.items():
            remaining=[i for i in ids if not (OUT/f'event_{i:05d}.json').exists()]
            if not remaining:
                done_count+=len(ids)
                continue
            a=read_events(ROOT/'smeared'/name,remaining)
            b=read_events(ROOT/'unsmeared'/name,remaining)
            print(name,'sample loaded',flush=True)
            for i in remaining:
                x,y=a[i],b[i]
                assert x.PoolEvtID.nunique()==y.PoolEvtID.nunique()==1 and x.PoolEvtID.iloc[0]==y.PoolEvtID.iloc[0]
                keys=['HitID','CellID','TrkID']
                ax,bx=(set(frame[keys].itertuples(index=False,name=None)) for frame in (x,y))
                assert np.allclose(y.d,y.d_true,atol=1e-8,rtol=0)
                sources=((x,x.d.to_numpy()),(y,y.d.to_numpy()),(x,x.d_true.to_numpy()))
                packet=[prepare(frame,d,geometry,model,device) for frame,d in sources]
                error=x.d.to_numpy()-x.d_true.to_numpy()
                info=dict(event=i,pool_event=int(x.PoolEvtID.iloc[0]),unique_smeared=len(ax-bx),unique_unsmeared=len(bx-ax),
                          error_square_sum=float(np.dot(error,error)),error_count=len(error))
                pending[pool.submit(evaluate,packet)]=(i,info)
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows=[json.loads((OUT/f'event_{i:05d}.json').read_text(encoding='utf-8')) for ids in plans.values() for i in ids]
    assert len(rows)==200
    probe.save_json(OUT/'summary.json',dict(events=len(rows),methods=summarize(rows),
                    paired_hit_changes=sum(bool(r['unique_smeared'] or r['unique_unsmeared']) for r in rows),
                    unique_smeared=sum(r['unique_smeared'] for r in rows),unique_unsmeared=sum(r['unique_unsmeared'] for r in rows),
                    observed_d_rmse_mm=float(np.sqrt(sum(r['error_square_sum'] for r in rows)/sum(r['error_count'] for r in rows)))))


if __name__=='__main__':
    main()
