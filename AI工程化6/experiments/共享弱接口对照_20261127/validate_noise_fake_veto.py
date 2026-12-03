"""Replicate a conservative fake veto and the frozen additive candidate gate."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED,ProcessPoolExecutor,wait
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch

import validate_noise_seed_consensus as consensus


source=consensus.source
current,learned=source.current,source.learned
SEED=2026120329
VETO=.85
ARMS={'baseline':(False,False),'additive':(False,True),'veto':(True,False),'both':(True,True)}


def evaluate(packet,ordinary,early,rel,rescue,multi,circle):
    return consensus.collect(packet,ordinary,early,rel,rescue,multi,circle)


def score_rows(rows,model,head):
    mean,scale,coefs=(np.asarray(head[k]) for k in ('mean','scale','coefs'))
    for r in rows:
        pool=r['pool']
        if not pool:
            continue
        x=np.asarray([t['x'] for t in pool])
        extra=expit(((x-mean)/scale)@coefs+head['intercept'])
        false=model.predict_proba(x)[:,1]
        for t,a,b in zip(pool,extra,false):
            t['p_extra'],t['p_fake']=float(a),float(b)


def chosen_tracks(row,drop,add,addition_cut):
    pool=[]
    for t in row['pool']:
        if t['routes'][0]:
            p=0. if drop and t['p_fake']>=VETO else 1.
        else:
            p=t['p_extra'] if add else 0.
        pool.append(dict(t,p=p))
    return consensus.accept(dict(row,pool=pool),.5,addition_cut if add else 2.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicate', action='store_true', help='Use 300 further events, excluding the original 140-event validation.')
    args=parser.parse_args()
    base=current.noise.base
    stress=current.noise
    probe=base.probe
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training'
    ref=root/'noise_seed_consensus'
    learner=root/'learned_current_noise_suppression'
    initial_validation=root/'noise_fake_veto_validation'
    out=root/'noise_fake_veto_replication' if args.replicate else initial_validation
    out.mkdir(exist_ok=True)
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    prev=load(ref/'contract.json')
    head=load(ref/'summary.json')
    assert head['selection'][0]==0. and head['features']==list(consensus.NAMES)
    add_cut=head['selection'][1]
    fitted=[t for fold in prev['plan'].values() for eid in fold['train']
            for t in load(ref/f'event_{eid:05d}.json')['pool'] if t['routes'][0]]
    model=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=10,min_samples_leaf=10,l2_regularization=3)
    with threadpool_limits(limits=3):
        model.fit([t['x'] for t in fitted],[t['match'] is None for t in fitted])
    rng=np.random.default_rng(SEED+1 if args.replicate else SEED)
    labels=('learned_current_noise_suppression','additive_noisy_candidates','noise_seed_consensus',
            'paired_noise_edge_calibration','paired_local_stereo_recovery','noise_augmented_edge_head','noise_typed_edge_ablation')
    historical=[load(root/k/'contract.json')['plan'] for k in labels]
    first=load(root/'current_noisy_tracking_validation'/'contract.json')['plan']
    initial=load(initial_validation/'contract.json')['plan'] if args.replicate else {}
    plan={}
    sample_size=30 if args.replicate else 14
    for j,name in enumerate(prev['plan']):
        seen={i for spec in historical for ids in spec[name].values() for i in ids}
        for group in first.values():
            seen.update(group[name])
        seen.update(initial.get(name, ()))
        plan[name]=sorted(map(int,rng.choice(sorted(set(range(j*1000,(j+1)*1000))-seen),sample_size,replace=False)))
    geom=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geom)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    noise_weights=learner/'head.pth'
    cfg=dict(plan=plan,code=probe.sha(Path(__file__)),source=probe.sha(ref/'contract.json'),
             source_summary=probe.sha(ref/'summary.json'),detector=probe.sha(noise_weights),
             multi=multi_hash,circle=circle_hash,veto=VETO,add_cut=add_cut)
    contract=out/'contract.json'
    if contract.exists():
        saved=load(contract)
        if not args.replicate and saved == dict(cfg,code=saved['code']) and saved['code'] != cfg['code']:
            # Preserve the original validation output as immutable evidence.
            if (out/'summary.json').exists():
                print(out/'summary.json', flush=True)
                return
        assert saved==cfg
    else:
        probe.save_json(contract,cfg)
    geo=np.load(geom)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector=learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(noise_weights,map_location=device,weights_only=True))
    cuts=np.asarray(load(learner/'head_calibration.json')['selected']['thresholds'])
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    pending={}
    completed=0
    def drain():
        nonlocal completed
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',job.result())
            completed+=1
            if completed%20==0: print('evaluated',completed,flush=True)
    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        for name,ids in plan.items():
            todo=[i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            completed+=len(ids)-len(todo)
            if not todo: continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,frame,_=stress.observed_pair(raw)
                graph,d=learned.build(frame,geo)
                x=learned.observable_features(graph)
                prob=learned.predict(detector,x,device)
                cut=cuts[x[:,2].astype(int)]
                rel=(1-learned.STRENGTH*np.clip((prob-cut)/np.maximum(1-cut,1e-8),0,1)).astype(np.float32)
                half=graph.num_edges//2
                pairs=graph.edge_index[:,:half].numpy()
                assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).numpy())
                cells,ss,truth=(v.numpy() for v in (graph.cell_id,graph.stereo,graph.truth))
                packet=(dict(pairs=pairs,cells=cells,stereo=ss),geo[cells],d,truth)
                graph=graph.to(device)
                ordinary=tuple(learned.score(m,graph,device) for m in models)
                early=tuple(learned.score(m,graph,device,torch.as_tensor(rel,device=device)) for m in models)
                pending[pool.submit(evaluate,packet,ordinary,early,rel,rescue,multi,circle)]=eid
                if len(pending)>=10: drain()
        while pending: drain()
    rows=[load(out/f'event_{i:05d}.json') for ids in plan.values() for i in ids]
    with threadpool_limits(limits=3):
        score_rows(rows,model,head)
    assert all(chosen_tracks(r,False,False,add_cut)[0]==Counter(r['baseline']) for r in rows)
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    draw=rng.integers(0,len(rows),(10000,len(rows)))
    results={}
    ranges={}
    for key,(drop,add) in ARMS.items():
        data=[chosen_tracks(r,drop,add,add_cut) for r in rows]
        count=Counter()
        for stat,_,_ in data:
            count.update(stat)
        g,l=(sum(v[j] for v in data) for j in (1,2))
        results[key]=dict(counts=count,gained=g,lost=l,efficiency=count['matched_tracks']/count['truth_tracks'],
                          fake_rate=count['fake_candidates']/count['output_candidates'])
        b=np.asarray([[r.get(f,0) for f in fields] for r,_,_ in data])[draw].sum(1)
        ranges[key]=b[:,[0,2]]/b[:,[1,3]]
    ci={name:np.quantile(100*(r-ranges['baseline']),[.025,.975],axis=0).tolist() for name,r in ranges.items()}
    probe.save_json(out/'summary.json',dict(events=len(rows),training_candidates=len(fitted),veto_cut=VETO,
                                          add_cut=add_cut,results=results,paired_ci_pp=ci))


if __name__=='__main__':
    main()
