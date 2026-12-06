"""Nominate residual tracks around directed three-hit segments."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from validate_arc_rescue import arc_features
from validate_geometry_rescue import base, evaluate, fake, observed, outcome, read_events


SEED = 20261207
LIMIT = 12


def nominate(xy,d,ids,cells,ordinary,pairs,aux_scores):
    if len(ids)<5:
        return []
    points = xy[ids]
    a = ordinary[np.ix_(ids,ids)]
    aux = np.zeros_like(ordinary)
    aux[tuple(pairs)] = aux_scores
    aux[tuple(pairs[::-1])] = aux_scores
    b = aux[np.ix_(ids,ids)]
    delta = points[None,:,:]-points[:,None,:]
    dist = np.linalg.norm(delta,axis=2)
    link = (dist>=2)&(dist<=55)&(cells[ids,None]!=cells[ids])&((a>=.52)|((a>=.32)&(b>=.62)))
    triples = []
    weights = .6*a+.4*b
    for center,row in enumerate(link):
        options = np.flatnonzero(row)
        options = options[np.argsort(-weights[center,options],kind='stable')[:6]]
        for u,v in combinations(options,2):
            cosine = -(delta[center,u]@delta[center,v])/(dist[center,u]*dist[center,v])
            if cosine>=.60 and cells[ids[u]]!=cells[ids[v]]:
                triples.append((u,center,v))
    if not triples:
        return []
    seeds = np.asarray(triples)
    x,y,z = points[seeds].transpose(1,0,2)
    u,v = y-x,z-x
    determinant = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    good = np.abs(determinant)>4
    seeds,u,v,x,determinant = [array[good] for array in (seeds,u,v,x,determinant)]
    u2,v2 = (u*u).sum(1),(v*v).sum(1)
    center = x+np.column_stack((u2*v[:,1]-v2*u[:,1],u[:,0]*v2-v[:,0]*u2))/(2*determinant[:,None])
    radius = np.linalg.norm(center-x,axis=1)
    good = (radius>=15)&(radius<=15000)
    seeds,center,radius = seeds[good],center[good],radius[good]
    displacement = points[None,:,:]-center[:,None,:]
    error = np.abs(np.abs(np.linalg.norm(displacement,axis=2)-radius[:,None])-d[ids])
    near = error<=3.
    vote = (np.exp(-.5*(error/1.75)**2)*near).sum(1)
    proposals = {}
    for j in np.argsort(-vote,kind='stable')[:192]:
        near_ids = np.flatnonzero(near[j])
        if len(near_ids)<5 or not np.isin(seeds[j],near_ids).all():
            continue
        phase = np.arctan2(displacement[j,near_ids,1],displacement[j,near_ids,0])
        order = np.argsort(phase,kind='stable')
        phase = phase[order]
        gaps = np.diff(np.r_[phase,phase[0]+2*np.pi])
        rotate = int(gaps.argmax())+1
        road = np.roll(near_ids[order],-rotate)
        length = radius[j]*np.roll(gaps,-rotate)[:-1]
        i,k = road[:-1],road[1:]
        genuine = (a[i,k]>=.42)|(b[i,k]>=.56)
        breaks = (length>115)|((length>27)&~genuine)
        groups = np.split(road,np.flatnonzero(breaks)+1)
        for g in groups:
            hits = ids[g]
            if len(np.unique(cells[hits]))<5 or not np.isin(seeds[j],g).all():
                continue
            consecutive = weights[g[:-1],g[1:]]
            if consecutive.mean()<.34:
                continue
            key = tuple(sorted(map(int,hits)))
            quality = float(len(g)+2*consecutive.mean()-.3*np.mean(error[j,g]))
            proposals[key] = max(quality,proposals.get(key,-np.inf))
    selected = []
    for key in sorted(proposals,key=lambda s:(-proposals[s],s)):
        h = set(key)
        if any(len(h&seen)/len(h|seen)>.8 for seen in selected):
            continue
        selected.append(h)
        if len(selected)==LIMIT:
            break
    return [sorted(s) for s in selected]


def describe(candidate,geo,d,cells,ordinary,auxiliary):
    _,values = arc_features(candidate,geo,d,cells,ordinary,auxiliary)
    return [],values


def totals(rows,offset,cut,layers):
    output = Counter()
    for r in rows:
        passed = [p for p in r['geometric'] if p['score']>=cut and p['layers']>=layers]
        output.update(outcome(dict(r,geometric=passed),offset,0,2.))
    return output


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    prior = root/'arc_rescue_20261206'
    previous = root/'candidate_acceptance_20261204'
    out = root/'tracklet_roads_20261207'
    out.mkdir(exist_ok=True)
    model_path,arc_path = previous/'model.json',prior/'arc_model.json'
    model = json.loads(model_path.read_text(encoding='utf-8'))
    arc = json.loads(arc_path.read_text(encoding='utf-8'))
    old_plan = json.loads((prior/'contract.json').read_text(encoding='utf-8'))['plan']
    acceptance_plan = json.loads((previous/'contract.json').read_text(encoding='utf-8'))['plan']
    data = json.loads((base.OUT/'contract.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(SEED)
    calibration,test = {},{}
    for j,(name,earlier) in enumerate(data['plans'].items()):
        excluded = set(earlier).union(*(p[name] for p in (*old_plan.values(),*acceptance_plan.values())))
        population = np.setdiff1d(np.arange(1000*j,1000*(j+1)),list(excluded))
        calibration[name] = sorted(rng.choice(old_plan['test'][name],20,replace=False).tolist())
        test[name] = sorted(rng.choice(population,25,replace=False).tolist())
    assert not set(sum(calibration.values(),[]))&set(sum(test.values(),[]))
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    assert probe.sha(geometry_path)==data['geometry'] and probe.sha(weights[0])==data['weight']
    spec = dict(calibration=calibration,test=test,weights=[probe.sha(w) for w in weights],
                geometry=data['geometry'],acceptance=probe.sha(model_path),arc=probe.sha(arc_path),
                code=probe.sha(Path(__file__)),generator=probe.sha(Path(evaluate.__code__.co_filename)))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==spec
    else:
        probe.save_json(manifest,spec)
    geo = np.load(geometry_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in weights]
    pending = {}
    count = 0
    mean,scale,coef = map(np.asarray,(arc['mean'],arc['scale'],arc['coefficients']))

    def drain():
        nonlocal count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in ready:
            eid = pending.pop(future)
            row = future.result()
            ref = prior/f'event_{eid:05d}.json'
            if ref.exists():
                old = json.loads(ref.read_text(encoding='utf-8'))
                assert row['baseline']==old['baseline'] and row['old']==old['old']
            for t in row['geometric']:
                t['score'] = float(expit(((np.asarray(t['x'])-mean)/scale)@coef+arc['intercept']))
            row['geometric'].sort(key=lambda t:-t['score'])
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**row))
            count += 1
            if count%25==0:
                print(f'{count}/450',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name in calibration:
            batch = calibration[name]+test[name]
            todo = [i for i in batch if not (out/f'event_{i:05d}.json').exists()]
            count += len(batch)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packets = [base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,eid,*packets,model,describe,nominate)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()

    def load(split):
        return [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
                for eid in sum(split.values(),[])]

    valid,rows = load(calibration),load(test)
    empty,previous_only = (2.,2.,0),(.20,2.,0)
    reference = totals(valid,*empty)
    eligible = []
    for configuration in product((.10,.20,.30,.45,2.),(.40,.55,.70,.80,.90,.95,2.),(2,3,4,5)):
        v = totals(valid,*configuration)
        if fake(v)<=fake(reference)+.001 and v['clone_candidates']<=reference['clone_candidates']:
            eligible.append(((v['matched_tracks'],-v['fake_candidates'],-v['clone_candidates']),configuration,v))
    _,setting,chosen = max(eligible)
    result = dict(baseline=totals(rows,*empty),previous=totals(rows,*previous_only),
                  selected=totals(rows,*setting),road_unfiltered=totals(rows,2.,0.,0))
    coverage = Counter()
    for r in rows:
        found = set(r['found'])
        old = {t['match'] for t in r['old'] if t['match'] is not None}-found
        new = {t['match'] for t in r['geometric'] if t['match'] is not None}-found
        coverage.update(missed=r['baseline']['truth_tracks']-len(found),road=len(new),road_only=len(new-old),
                        all_routes=len(old|new),fit_attempts=r['fit_attempts'],ready=len(r['geometric']))
    delta = np.array([[totals([r],*setting)['matched_tracks']-r['baseline']['matched_tracks'],
                       r['baseline']['truth_tracks']] for r in rows])
    sampled = delta[rng.integers(0,len(rows),(10000,len(rows)))].sum(1)
    probe.save_json(out/'summary.json',dict(calibration=dict(baseline=reference,selected=chosen),
        test=result,coverage=coverage,setting=setting,
        paired_seed_efficiency_ci_pp=np.quantile(100*sampled[:,0]/sampled[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
