"""Learn noise-aware seed acceptance for ordinary and denoised candidates."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from pathlib import Path
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import validate_additive_noisy_candidates as source


NAMES=('axial_hits','stereo_hits','distinct_stereo_cells','axial_rms','stereo_median',
       'stereo_p90','axial_support','stereo_support','axial_noise_weight',
       'stereo_noise_weight','cross_route_overlap','ordinary','early','early_post')


def collect(packet, ordinary, early, reliability, head, multi, circle):
    weight=reliability[packet[0]['pairs']].prod(0)
    routes=(ordinary,early,tuple(p*weight for p in early))
    return collect_routes(packet,routes,reliability,head,multi,circle)


def collect_routes(packet, route_scores, reliability, head, multi, circle, keep_tracks=False):
    current=source.current
    f,geo,d,truth=packet
    pairs,stereo,cells=(f[k] for k in ('pairs','stereo','cells'))
    probe=current.noise.base.probe
    st=probe.coarse
    def reconstruct(p,q):
        tracks,_=current.recover(pairs,p,q,geo,d,cells,head,.20)
        tracks,_=current.supplement(tracks,pairs,p,q,geo,d,cells,multi)
        tracks,_=current.grow(tracks,pairs,p,q,geo,d,cells,circle)
        return tracks
    full_routes=tuple(reconstruct(*scores) for scores in route_scores)
    routes=tuple([t for t in group if t['coarse_3d']['seed_ready']] for group in full_routes)
    baseline=probe.seeds(routes[0],truth,stereo,cells) if truth is not None else None
    matrix=np.zeros((len(cells),len(cells)),np.float32)
    matrix[tuple(pairs)]=route_scores[0][0]
    matrix[tuple(pairs[::-1])]=route_scores[0][0]
    by_key={}
    hit_sets=[[(t,set(t['indices'])) for t in group] for group in routes]
    for i,group in enumerate(hit_sets):
        for t,hitset in group:
            key=tuple(sorted(hitset))
            if key in by_key:
                by_key[key]['routes'][i]=1.
                continue
            aa=np.asarray([k for k in t['indices'] if not stereo[k]],int)
            ss=np.asarray(t['confirmed_stereo_indices'],int)
            h=t['coarse_3d']['hypotheses'][0]
            errors=np.abs(st._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[ss])-d[ss])
            a_support=matrix[np.ix_(aa,aa)].max(1).mean()
            s_support=np.sort(matrix[np.ix_(ss,aa)],axis=1)[:,-2:].mean()
            overlap=max((len(hitset&v)/len(hitset|v) for j,g in enumerate(hit_sets) if j!=i
                         for _,v in g),default=0.)
            x=[len(aa),len(ss),len(np.unique(cells[ss])),t['rms'],np.median(errors),
               np.quantile(errors,.90),a_support,s_support,1-reliability[aa].mean(),
               1-reliability[ss].mean(),overlap]
            routes_seen=[0.]*len(routes)
            routes_seen[i]=1.
            item=dict(indices=list(key),x=list(map(float,x)),routes=routes_seen)
            if truth is not None:
                item['match']=next(iter(source.matched_ids([t],truth,stereo,cells)),None)
            if keep_tracks:
                item['track']=t
            by_key[key]=item
    pool=list(by_key.values())
    for r in pool:
        r['x'].extend(r['routes'])
    result=dict(baseline=baseline,pool=pool)
    if keep_tracks:
        result['provisional']=[t for t in full_routes[0] if not t['coarse_3d']['seed_ready']]
    return result


def select_candidates(pool,cut,add):
    choices=[t for t in pool if t['routes'][0] and t['p']>=cut]
    extras=[t for t in pool if not t['routes'][0] and t['p']>=add]
    used=set()
    selected=[]
    for t in choices+sorted(extras,key=lambda t:-t['p']):
        if not used.isdisjoint(t['indices']):
            continue
        used.update(t['indices'])
        selected.append(t)
    return selected


def accept(row,cut,add):
    known=set()
    stats=Counter(truth_tracks=row['baseline']['truth_tracks'])
    for t in select_candidates(row['pool'],cut,add):
        stats['output_candidates']+=1
        tid=t['match']
        if tid is None:
            stats['fake_candidates']+=1
        elif tid in known:
            stats['clone_candidates']+=1
        else:
            known.add(tid)
            stats['matched_tracks']+=1
    prior={t['match'] for t in row['pool'] if t['routes'][0] and t['match'] is not None}
    return stats,len(known-prior),len(prior-known)


def metrics(rows,cut,add):
    stats=Counter()
    gained=lost=0
    for row in rows:
        count,g,l=accept(row,cut,add)
        stats.update(count)
        gained+=g
        lost+=l
    return dict(counts=stats,efficiency=stats['matched_tracks']/stats['truth_tracks'],
                fake_rate=stats['fake_candidates']/stats['output_candidates'],gained=gained,lost=lost)


def main():
    current,learned=source.current,source.learned
    stress=current.noise
    base=stress.base
    probe=base.probe
    base.budget.make_worker()
    parent=probe.DATA_ROOT.parent/'joint_training'
    previous=parent/'additive_noisy_candidates'
    learned_out=parent/'learned_current_noise_suppression'
    base_out=parent/'current_noisy_tracking_validation'
    out=parent/'noise_seed_consensus'
    out.mkdir(exist_ok=True)
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    old=load(previous/'contract.json')
    first=load(base_out/'contract.json')
    fit_plan=load(learned_out/'contract.json')['plan']
    rng=np.random.default_rng(2026120324)
    plan={}
    for j,(name,splits) in enumerate(old['plan'].items()):
        excluded=set(sum(splits.values(),[]) + sum(fit_plan[name].values(),[]) +
                     first['plan']['test'][name]+first['plan']['calibration'][name])
        ids=rng.choice(sorted(set(range(1000*j,1000*(j+1)))-excluded),16,replace=False)
        plan[name]=dict(train=splits['calibration'],calibration=sorted(map(int,ids[:6])),test=sorted(map(int,ids[6:])))
    geometry=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geometry)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    weights=learned_out/'head.pth'
    headcal=learned_out/'head_calibration.json'
    assert probe.sha(weights)==old['head'] and probe.sha(headcal)==old['thresholds']
    manifest=dict(plan=plan,code=probe.sha(Path(__file__)),source=probe.sha(previous/'contract.json'),
                  multi=multi_hash,circle=circle_hash)
    contract=out/'contract.json'
    if contract.exists():
        assert load(contract)==manifest
    else:
        probe.save_json(contract,manifest)
    geo=np.load(geometry)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector=learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    cuts=np.asarray(load(headcal)['selected']['thresholds'])
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    pending={}
    completed=0
    def drain():
        nonlocal completed
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid,train=pending.pop(job)
            row=job.result()
            if train:
                assert row['baseline']==load(previous/f'event_{eid:05d}.json')['baseline']
            probe.save_json(out/f'event_{eid:05d}.json',row)
            completed+=1
            if completed%20==0:
                print('evaluated',completed,flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for name,splits in plan.items():
            todo=[i for i in sum(splits.values(),[]) if not (out/f'event_{i:05d}.json').exists()]
            completed+=sum(map(len,splits.values()))-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,frame,_=stress.observed_pair(raw)
                graph,d=learned.build(frame,geo)
                x=learned.observable_features(graph)
                prob=learned.predict(detector,x,device)
                cut=cuts[x[:,2].astype(int)]
                r=(1-learned.STRENGTH*np.clip((prob-cut)/np.maximum(1.-cut,1e-8),0.,1.)).astype(np.float32)
                half=graph.num_edges//2
                pairs=graph.edge_index[:,:half].numpy()
                assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).numpy())
                cells,stereo,truth=(v.numpy() for v in (graph.cell_id,graph.stereo,graph.truth))
                packet=(dict(pairs=pairs,cells=cells,stereo=stereo),geo[cells],d,truth)
                graph=graph.to(device)
                ordinary=tuple(learned.score(m,graph,device) for m in models)
                early=tuple(learned.score(m,graph,device,torch.as_tensor(r,device=device)) for m in models)
                pending[pool.submit(collect,packet,ordinary,early,r,rescue,multi,circle)]=eid,eid in splits['train']
                if len(pending)>=9:
                    drain()
        while pending:
            drain()
    def read(key):
        return [load(out/f'event_{i:05d}.json') for s in plan.values() for i in s[key]]
    train=[t for r in read('train') for t in r['pool']]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.15,class_weight='balanced',random_state=2026120324))
    model.fit([t['x'] for t in train],[t['match'] is not None for t in train])
    def score(rows):
        for row in rows:
            pool=row['pool']
            if pool:
                for t,p in zip(pool,model.predict_proba([c['x'] for c in pool])[:,1]):
                    t['p']=float(p)
            assert accept(row,0.,2.)[0]==Counter(row['baseline'])
        return rows
    cal=score(read('calibration'))
    baseline=metrics(cal,0.,2.)
    viable=[]
    for cut,add in product((0.,.05,.10,.15,.20,.25,.30,.40),(.65,.70,.75,.80,.85,.90,.95,2.)):
        m=metrics(cal,cut,add)
        if m['fake_rate']<=baseline['fake_rate'] and m['counts'].get('clone_candidates',0)<=baseline['counts'].get('clone_candidates',0):
            viable.append(((cut,add),m))
    selected,calstat=max(viable,key=lambda v:(v[1]['efficiency'],-v[1]['fake_rate'],-v[1]['lost']))
    test=score(read('test'))
    best=metrics(test,*selected)
    direct=metrics(test,0.,2.)
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    idx=rng.integers(0,len(test),(10000,len(test)))
    arr=[np.asarray([[accept(r,*c)[0].get(k,0) for k in fields] for r in test])[idx].sum(1)
         for c in (selected,(0.,2.))]
    delta=[a[:,[0,2]]/a[:,[1,3]] for a in arr]
    transformer,lr=(obj for _,obj in model.steps)
    probe.save_json(out/'summary.json',dict(training_candidates=len(train),selection=selected,
        features=NAMES,mean=transformer.mean_.tolist(),scale=transformer.scale_.tolist(),
        coefs=lr.coef_[0].tolist(),intercept=lr.intercept_[0],
        calibration=dict(baseline=baseline,selected=calstat),test=dict(events=len(test),baseline=direct,selected=best),
        paired_ci_pp=np.quantile(100*(delta[0]-delta[1]),[.025,.975],axis=0).tolist()))


if __name__=='__main__':
    main()
