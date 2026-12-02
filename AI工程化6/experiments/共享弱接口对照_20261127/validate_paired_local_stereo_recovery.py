"""Test paired correction only for geometrically compatible unresolved stereo seeds."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torch

import validate_paired_noise_edge_calibration as global_fit
from compare_blended_edge_graphs import matched_ids,recheck


current=global_fit.current
learned=global_fit.learned
SEED=2026120326


def evaluate(packet,q,correction,rescue,multi,circle):
    f,geo,d,truth=packet
    pairs,p,cells,ss=(f[k] for k in ('pairs','p','cells','stereo'))
    probe=current.noise.base.probe
    tracks,_=current.recover(pairs,p,q,geo,d,cells,rescue,.20)
    tracks,_=current.supplement(tracks,pairs,p,q,geo,d,cells,multi)
    tracks,_=current.grow(tracks,pairs,p,q,geo,d,cells,circle)
    protected=[t for t in tracks if t['coarse_3d']['seed_ready']]
    found=matched_ids(protected,truth,ss,cells)
    result={'baseline':probe.seeds(protected,truth,ss,cells)}
    assert len(found)==result['baseline']['matched_tracks']
    pools={}
    for w in (0.,.5,1.):
        rebuilt,work=recheck(f,geo,d,p,correction,tracks,w)
        pool=rebuilt[len(protected):]
        pools[str(w)]=work
        accepted=[]
        for t in pool:
            h=t['coarse_3d']['hypotheses'][0]
            indices=t['confirmed_stereo_indices']
            error=probe.coarse._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[indices])-d[indices]
            if len(np.unique(cells[indices]))>=3 and np.median(np.abs(error))<=.30:
                accepted.append(t)
        for name,items in ((f'{w}_all',pool),(f'{w}_guarded',accepted)):
            seeded=protected+items
            count=probe.seeds(seeded,truth,ss,cells)
            match=matched_ids(seeded,truth,ss,cells)
            assert found<=match and len(match)==count['matched_tracks']
            result[name]=count
    return dict(results=result,activity=pools)


def main():
    base=current.noise.base
    probe=base.probe
    stress=current.noise
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training'
    out=root/'paired_local_stereo_recovery'
    out.mkdir(exist_ok=True)
    prev=root/'paired_noise_edge_calibration'
    old_head=root/'learned_current_noise_suppression'
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    old=load(prev/'contract.json')
    rng=np.random.default_rng(SEED)
    plan={}
    for j,(name,fold) in enumerate(old['plan'].items()):
        excluded=set()
        for label in ('learned_current_noise_suppression','additive_noisy_candidates','noise_seed_consensus','paired_noise_edge_calibration'):
            excluded.update(sum(load(root/label/'contract.json')['plan'][name].values(),[]))
        for split in load(root/'current_noisy_tracking_validation'/'contract.json')['plan'].values():
            excluded.update(split[name])
        ids=sorted(map(int,rng.choice(sorted(set(range(j*1000,(j+1)*1000))-excluded),12,replace=False)))
        plan[name]=dict(train=fold['train'],calibration=fold['calibration'],test=ids)
    geometry=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geometry)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    weights=old_head/'head.pth'
    assert probe.sha(weights)==old['detector'] and probe.sha(geometry)==old['geometry']
    assert [probe.sha(x) for x in (probe.WITH_D,aux)]==old['weights']
    spec=dict(plan=plan,prior=probe.sha(prev/'contract.json'),code=probe.sha(Path(__file__)),
              detector=old['detector'],multi=multi_hash,circle=circle_hash)
    contract=out/'contract.json'
    if contract.exists():
        assert load(contract)==spec
    else:
        probe.save_json(contract,spec)
    geo=np.load(geometry)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector=learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    tx,ty=[],[]
    fit_rng=np.random.default_rng(global_fit.SEED)
    for name,fold in plan.items():
        # Mirror the earlier sampler's draw before each fold, then keep the same teacher edge sampling.
        excluded=set()
        for label in ('learned_current_noise_suppression','additive_noisy_candidates','noise_seed_consensus'):
            excluded.update(sum(load(root/label/'contract.json')['plan'][name].values(),[]))
        for split in load(root/'current_noisy_tracking_validation'/'contract.json')['plan'].values():
            excluded.update(split[name])
        j=int(name.split('_evt')[1].split('_')[0])//1000
        fit_rng.choice(sorted(set(range(j*1000,(j+1)*1000))-excluded),16,replace=False)
    for name,fold in plan.items():
        for raw in stress.read_events(stress.ROOT/name,fold['train']).values():
            clean,noisy,_=stress.observed_pair(raw)
            packet,_,x=global_fit.prepare(noisy,geo,models,detector,device)
            teacher=base.prepare(clean,clean.d.to_numpy(),geo,models[0],device)
            _,_,_,restored=global_fit.counterfactuals(teacher,packet)
            f,_,_,truth=packet
            target=np.where((truth[f['pairs']]>=0).all(0),restored[0]['p'],0.)
            ids=fit_rng.choice(len(target),min(4500,len(target)),replace=False)
            tx.append(x[ids])
            ty.append(target[ids])
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=16,min_samples_leaf=80,
                                      l2_regularization=.2,random_state=global_fit.SEED,early_stopping=False)
    with threadpool_limits(limits=3):
        model.fit(np.concatenate(tx),np.concatenate(ty))
    print('paired fit ready',flush=True)
    pending={}
    completed=0
    def drain():
        nonlocal completed
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid,cal=pending.pop(job)
            row=job.result()
            if cal:
                assert row['results']['baseline']==load(prev/f'event_{eid:05d}.json')['results']['0.0']
            probe.save_json(out/f'event_{eid:05d}.json',row)
            completed+=1
            if completed%20==0: print('events evaluated',completed,flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for name,fold in plan.items():
            ids=fold['calibration']+fold['test']
            todo=[i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            completed+=len(ids)-len(todo)
            if not todo: continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,noisy,_=stress.observed_pair(raw)
                packet,q,x=global_fit.prepare(noisy,geo,models,detector,device)
                with threadpool_limits(limits=3):
                    corrected=np.clip(model.predict(x),0,1).astype(np.float32)
                p=packet[0]['p']
                # High-confidence edges and likely noise endpoints cannot receive a boost.
                corrected=np.where((p<.8)&(x[:,3]<.85)&(corrected>p),corrected,p)
                pending[pool.submit(evaluate,packet,q,corrected,rescue,multi,circle)]=eid,eid in fold['calibration']
                if len(pending)>=9: drain()
        while pending: drain()
    def rows(split):
        return [load(out/f'event_{i:05d}.json') for f in plan.values() for i in f[split]]
    cal=current.metrics(rows('calibration'))
    incumbent=cal['baseline']
    eligible=[k for k,v in cal.items() if v['fake_rate']<=incumbent['fake_rate']+.0005
             and v['counts'].get('clone_candidates',0)<=incumbent['counts'].get('clone_candidates',0)]
    selected=max(eligible,key=lambda k:(cal[k]['efficiency'],-cal[k]['fake_rate']))
    test=rows('test')
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    draws=rng.integers(0,len(test),(10000,len(test)))
    def rates(k):
        b=np.asarray([[r['results'][k].get(v,0) for v in fields] for r in test])[draws].sum(1)
        return b[:,[0,2]]/b[:,[1,3]]
    ci={k:np.quantile(100*(rates(k)-rates('baseline')),[.025,.975],axis=0).tolist() for k in cal}
    probe.save_json(out/'summary.json',dict(chosen=selected,calibration=cal,test=current.metrics(test),
        cal_events=60,test_events=len(test),paired_ci_pp=ci))


if __name__=='__main__':
    main()
