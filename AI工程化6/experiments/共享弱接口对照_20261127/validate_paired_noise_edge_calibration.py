"""Distill clean edge scores into a calibration model using noisy observations."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
from threadpoolctl import threadpool_limits

import validate_learned_current_noise as learned_current
from attribute_noise_losses import counterfactuals

current=learned_current.current
learned=learned_current.learned
MIXES=(0.,.25,.5,.75,1.)
SEED=2026120325


def prepare(frame,geo,models,detector,device):
    graph,d=learned.build(frame,geo)
    half=graph.num_edges//2
    pairs=graph.edge_index[:,:half].numpy()
    assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).numpy())
    cells,stereo,truth=(v.numpy() for v in (graph.cell_id,graph.stereo,graph.truth))
    nx=learned.observable_features(graph)
    prob=learned.predict(detector,nx,device)
    a,b=prob[pairs]
    features=np.column_stack((np.minimum(a,b),np.maximum(a,b),
        np.abs(graph.edge_attr[:half,:9].numpy()),stereo[pairs].sum(0)))
    graph=graph.to(device)
    p,q=(learned.score(m,graph,device) for m in models)
    return (dict(pairs=pairs,cells=cells,stereo=stereo,p=p),geo[cells],d,truth),q,np.column_stack((p,q,features))


def evaluate(packet,q,corrected,rescue,multi,circle):
    f,geo,d,truth=packet
    pairs,p,cells,ss=(f[k] for k in ('pairs','p','cells','stereo'))
    results={}
    for mix in MIXES:
        score=(p+mix*(corrected-p)).astype(np.float32)
        tracks,_=current.recover(pairs,score,q,geo,d,cells,rescue,.20)
        tracks,_=current.supplement(tracks,pairs,score,q,geo,d,cells,multi)
        tracks,_=current.grow(tracks,pairs,score,q,geo,d,cells,circle)
        results[str(mix)]=current.noise.base.probe.seeds(tracks,truth,ss,cells)
    return results


def main():
    stress=current.noise
    base=stress.base
    probe=base.probe
    base.budget.make_worker()
    parent=probe.DATA_ROOT.parent/'joint_training'
    earlier=parent/'learned_current_noise_suppression'
    prior=json.loads((earlier/'contract.json').read_text(encoding='utf8'))
    out=parent/'paired_noise_edge_calibration'
    out.mkdir(exist_ok=True)
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    rng=np.random.default_rng(SEED)
    plan={}
    for j,(name,folds) in enumerate(prior['plan'].items()):
        excluded=set()
        for folder in ('learned_current_noise_suppression','additive_noisy_candidates','noise_seed_consensus'):
            spec=load(parent/folder/'contract.json')['plan']
            excluded.update(sum(spec[name].values(),[]))
        for folder in ('current_noisy_tracking_validation',):
            spec=load(parent/folder/'contract.json')['plan']
            for group in spec.values():
                excluded.update(group[name])
        ids=rng.choice(sorted(set(range(1000*j,1000*(j+1)))-excluded),16,replace=False)
        plan[name]=dict(train=folds['train'][:8],calibration=sorted(map(int,ids[:6])),test=sorted(map(int,ids[6:])))
    geom=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geom)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    head=earlier/'head.pth'
    manifest=dict(plan=plan,code=probe.sha(Path(__file__)),geometry=probe.sha(geom),
        weights=[probe.sha(w) for w in (probe.WITH_D,aux)],detector=probe.sha(head),
        multi=multi_hash,circle=circle_hash,mixes=MIXES)
    manifest=json.loads(json.dumps(manifest))
    contract=out/'contract.json'
    if contract.exists():
        assert load(contract)==manifest
    else:
        probe.save_json(contract,manifest)
    geo=np.load(geom)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector=learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(head,map_location=device,weights_only=True))
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    x,y=[],[]
    for name,folds in plan.items():
        for frame in stress.read_events(stress.ROOT/name,folds['train']).values():
            clean,noisy,_=stress.observed_pair(frame)
            packet,_,features=prepare(noisy,geo,models,detector,device)
            teacher=base.prepare(clean,clean.d.to_numpy(),geo,models[0],device)
            _,_,_,restore=counterfactuals(teacher,packet)
            f,_,_,truth=packet
            signal=(truth[f['pairs']]>=0).all(0)
            target=np.where(signal,restore[0]['p'],0.)
            pick=rng.choice(len(target),min(4500,len(target)),replace=False)
            x.append(features[pick])
            y.append(target[pick])
        print('paired teacher',name,flush=True)
    x,y=np.concatenate(x),np.concatenate(y)
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=16,min_samples_leaf=80,
                                      l2_regularization=.2,random_state=SEED,early_stopping=False)
    with threadpool_limits(limits=3):
        model.fit(x,y)
    print('calibration model fitted',len(y),flush=True)
    pending={}
    n=0
    def drain():
        nonlocal n
        ready,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in ready:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',dict(results=job.result()))
            n+=1
            if n%20==0:
                print('evaluated',n,flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for name,folds in plan.items():
            ids=folds['calibration']+folds['test']
            todo=[i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            n+=len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,noisy,_=stress.observed_pair(frame)
                packet,q,x=prepare(noisy,geo,models,detector,device)
                with threadpool_limits(limits=3):
                    corrected=np.clip(model.predict(x),0,1).astype(np.float32)
                pending[pool.submit(evaluate,packet,q,corrected,rescue,multi,circle)]=eid
                if len(pending)>=9:
                    drain()
        while pending:
            drain()
    def rows(k):
        return [load(out/f'event_{eid:05d}.json') for folds in plan.values() for eid in folds[k]]
    cal=current.metrics(rows('calibration'))
    ref=cal['0.0']
    allowed=[k for k,v in cal.items() if v['fake_rate']<=ref['fake_rate']
             and v['counts'].get('clone_candidates',0)<=ref['counts'].get('clone_candidates',0)]
    chosen=max(allowed,key=lambda k:(cal[k]['efficiency'],-cal[k]['fake_rate']))
    test=rows('test')
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    idx=rng.integers(0,len(test),(10000,len(test)))
    def rates(k):
        b=np.asarray([[r['results'][k].get(v,0) for v in fields] for r in test])[idx].sum(1)
        return b[:,[0,2]]/b[:,[1,3]]
    ci={k:np.quantile(100*(rates(k)-rates('0.0')),[.025,.975],axis=0).tolist() for k in cal}
    probe.save_json(out/'summary.json',dict(chosen=chosen,calibration=cal,test=current.metrics(test),
        test_events=len(test),training_edges=len(y),paired_ci_pp=ci))


if __name__=='__main__':
    main()
