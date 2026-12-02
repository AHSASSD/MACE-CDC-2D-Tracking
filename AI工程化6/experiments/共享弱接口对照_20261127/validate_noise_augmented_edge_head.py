"""Noise-aware fine tuning of the frozen joint model's edge classification heads."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import validate_learned_current_noise as study


current=study.current
learned=study.learned
SEED=2026120327
ALPHAS=(0.,.25,.50,1.)


@torch.no_grad()
def latent(model,graph,indices=None):
    x=graph.x
    with torch.autocast(x.device.type,enabled=x.device.type=='cuda'):
        for _ in range(model.n_passes-1):
            x=model._message(x,graph.edge_index,graph.edge_attr)
        a,b=graph.edge_index if indices is None else graph.edge_index[:,indices]
        e=graph.edge_attr if indices is None else graph.edge_attr[indices]
        return torch.cat([model.relational_model(torch.cat((x[a[i:i+model.chunk_size]],x[b[i:i+model.chunk_size]],
                         e[i:i+model.chunk_size]),dim=1))
                         for i in range(0,len(a),model.chunk_size)])


@torch.no_grad()
def score_heads(model,tuned,graph):
    # Keep the message trunk identical and stream the final relation features.
    x=graph.x
    with torch.autocast(x.device.type,enabled=x.device.type=='cuda'):
        for _ in range(model.n_passes-1):
            x=model._message(x,graph.edge_index,graph.edge_attr)
        a,b=graph.edge_index
        p,q=[],[]
        for i in range(0,len(a),model.chunk_size):
            sl=slice(i,i+model.chunk_size)
            effect=model.relational_model(torch.cat((x[a[sl]],x[b[sl]],graph.edge_attr[sl]),dim=1))
            kind=graph.edge_kind[sl,None]
            p.append(model.edge_classifier(effect).gather(1,kind).squeeze(1).sigmoid().float())
            q.append(tuned(effect).gather(1,kind).squeeze(1).sigmoid().float())
        half=len(a)//2
        def symmetrize(chunks):
            prob=torch.cat(chunks)
            return ((prob[:half]+prob[half:])*.5).cpu().numpy()
        return symmetrize(p),symmetrize(q)


def evaluate(packet,baseline,new,aux,rescue,multi,circle):
    f,geo,d,truth=packet
    pairs,cells,ss=(f[k] for k in ('pairs','cells','stereo'))
    out={}
    for alpha in ALPHAS:
        p=(baseline+alpha*(new-baseline)).astype(np.float32)
        tracks,_=current.recover(pairs,p,aux,geo,d,cells,rescue,.20)
        tracks,_=current.supplement(tracks,pairs,p,aux,geo,d,cells,multi)
        tracks,_=current.grow(tracks,pairs,p,aux,geo,d,cells,circle)
        out[str(alpha)]=current.noise.base.probe.seeds(tracks,truth,ss,cells)
    return out


def main():
    base=current.noise.base
    probe=base.probe
    stress=current.noise
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training'
    out=root/'noise_augmented_edge_head'
    out.mkdir(exist_ok=True)
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    prior=load(root/'learned_current_noise_suppression'/'contract.json')
    rng=np.random.default_rng(SEED)
    plan={}
    for j,(name,fold) in enumerate(prior['plan'].items()):
        exclude=set()
        for label in ('learned_current_noise_suppression','additive_noisy_candidates','noise_seed_consensus',
                      'paired_noise_edge_calibration','paired_local_stereo_recovery'):
            exclude.update(sum(load(root/label/'contract.json')['plan'][name].values(),[]))
        for split in load(root/'current_noisy_tracking_validation'/'contract.json')['plan'].values():
            exclude.update(split[name])
        new=rng.choice(sorted(set(range(1000*j,1000*(j+1)))-exclude),17,replace=False)
        plan[name]=dict(train=fold['train'][:10],calibration=sorted(map(int,new[:5])),test=sorted(map(int,new[5:])))
    geom=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geom)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    spec=dict(plan=plan,code=probe.sha(Path(__file__)),geometry=probe.sha(geom),multi=multi_hash,circle=circle_hash,
              weights=[probe.sha(w) for w in (probe.WITH_D,aux)])
    contract=out/'contract.json'
    if contract.exists():
        assert load(contract)==spec
    else:
        probe.save_json(contract,spec)
    geo=np.load(geom)
    torch.manual_seed(SEED)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,auxiliary=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    head=deepcopy(model.edge_classifier)
    ckpt=out/'head.pth'
    if ckpt.exists():
        head.load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
    else:
        data=[]
        for name,fold in plan.items():
            for raw in stress.read_events(stress.ROOT/name,fold['train']).values():
                _,frame,_=stress.observed_pair(raw)
                graph,_=learned.build(frame,geo)
                a,b=graph.edge_index.numpy()
                truth=graph.truth.numpy()
                noise=(truth[a]<0)|(truth[b]<0)
                positive=(truth[a]==truth[b])&~noise
                ids=rng.choice(len(a),min(len(a),5000),replace=False)
                labels=positive[ids].astype(np.float32)
                assert not labels[noise[ids]].any()
                graph=graph.to(device)
                ids=torch.as_tensor(ids,device=device)
                data.append((latent(model,graph,ids).cpu().half(),graph.edge_kind[ids].cpu(),torch.from_numpy(labels)))
            print('cached latent samples',name,flush=True)
        features,kinds,labels=[torch.cat(items) for items in zip(*data)]
        del data
        optimizer=torch.optim.AdamW(head.parameters(),lr=0.0002,weight_decay=.0001)
        head.train()
        for epoch in range(6):
            mean=0.
            for ix in torch.randperm(len(labels)).split(2048):
                x=features[ix].to(device,dtype=torch.float32)
                k=kinds[ix,None].to(device)
                y=labels[ix].to(device)
                logits=head(x).gather(1,k).squeeze(1)
                loss=F.binary_cross_entropy_with_logits(logits,y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                mean+=float(loss.detach())*len(ix)
            print('epoch',epoch+1,'loss',mean/len(labels),flush=True)
        temp=ckpt.with_suffix('.tmp')
        torch.save(head.state_dict(),temp)
        temp.replace(ckpt)
    head.eval()
    pending={}
    n=0
    def drain():
        nonlocal n
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',dict(results=job.result()))
            n+=1
            if n%20==0: print('evaluated',n,flush=True)
    parity=False
    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for name,folds in plan.items():
            ids=folds['calibration']+folds['test']
            todo=[i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            n+=len(ids)-len(todo)
            if not todo: continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,frame,_=stress.observed_pair(raw)
                g,d=learned.build(frame,geo)
                half=g.num_edges//2
                pairs=g.edge_index[:,:half].numpy()
                assert np.array_equal(pairs,g.edge_index[:,half:].flip(0).numpy())
                cells,ss,truth=(v.numpy() for v in (g.cell_id,g.stereo,g.truth))
                packet=(dict(pairs=pairs,cells=cells,stereo=ss),geo[cells],d,truth)
                g=g.to(device)
                p,p2=score_heads(model,head,g)
                if not parity:
                    assert np.allclose(p,learned.score(model,g,device),atol=.001,rtol=0)
                    parity=True
                q=learned.score(auxiliary,g,device)
                pending[pool.submit(evaluate,packet,p,p2,q,rescue,multi,circle)]=eid
                if len(pending)>=9: drain()
        while pending: drain()
    def rows(k):
        return [load(out/f'event_{i:05d}.json') for folds in plan.values() for i in folds[k]]
    cal=current.metrics(rows('calibration'))
    incumbent=cal['0.0']
    feasible=[k for k,v in cal.items() if v['fake_rate']<=incumbent['fake_rate']
              and v['counts'].get('clone_candidates',0)<=incumbent['counts'].get('clone_candidates',0)]
    choice=max(feasible,key=lambda k:(cal[k]['efficiency'],-cal[k]['fake_rate']))
    test=rows('test')
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    draw=rng.integers(0,len(test),(10000,len(test)))
    def scores(k):
        b=np.asarray([[r['results'][k].get(f,0) for f in fields] for r in test])[draw].sum(1)
        return b[:,[0,2]]/b[:,[1,3]]
    ci={k:np.quantile(100*(scores(k)-scores('0.0')),[.025,.975],axis=0).tolist() for k in cal}
    probe.save_json(out/'summary.json',dict(selected=choice,calibration=cal,test=current.metrics(test),
        train_events=100,test_events=len(test),head_sha256=probe.sha(ckpt),paired_ci_pp=ci))


if __name__=='__main__':
    main()
