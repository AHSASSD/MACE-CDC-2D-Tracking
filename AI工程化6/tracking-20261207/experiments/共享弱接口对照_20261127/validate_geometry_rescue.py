"""Nominate residual circles without requiring axial graph connectivity."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from itertools import combinations, product
from math import comb
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch_geometric.data import Data

from calibrate_recovery_candidates import FAMILIES, FAKE_MARGIN, base, candidate_pool, features, fake, matched_ids, observed, read_events


SEED = 20261205
FIT_LIMIT = 12
TRIPLE_LIMIT = 8192


def nominate(xy,d,ids,cells,eid):
    """Vote with drift-distance consistency, then keep diverse hit sets."""
    n = len(ids)
    if n<5 or len(np.unique(cells[ids]))<5:
        return []
    if comb(n,3)<=TRIPLE_LIMIT:
        tri = np.asarray(list(combinations(range(n),3)))
    else:
        rng = np.random.default_rng(SEED+eid)
        tri = np.unique(np.sort(rng.integers(n,size=(TRIPLE_LIMIT*2,3)),axis=1),axis=0)
        tri = tri[(tri[:,0]<tri[:,1])&(tri[:,1]<tri[:,2])]
        tri = tri[rng.permutation(len(tri))[:TRIPLE_LIMIT]]
    a,b,c = xy[ids[tri]].transpose(1,0,2)
    u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    valid = abs(det)>4.
    u,v,a,det = (z[valid] for z in (u,v,a,det))
    u2,v2 = (u*u).sum(1),(v*v).sum(1)
    center = a+np.column_stack(((u2*v[:,1]-v2*u[:,1]),(u[:,0]*v2-v[:,0]*u2)))/(2*det[:,None])
    radii = np.linalg.norm(center-a,axis=1)
    good = (radii>=15)&(radii<=15000)
    center,radii = center[good],radii[good]
    if not len(center):
        return []
    distance = np.linalg.norm(center[:,None,:]-xy[ids][None,:,:],axis=2)
    err = np.abs(np.abs(distance-radii[:,None])-d[ids])
    close = err<=3.
    votes = (np.exp(-.5*(err/1.75)**2)*close).sum(1)
    order = np.argsort(-votes,kind='stable')
    selected = []
    for i in order:
        use = ids[close[i]]
        if len(use)<5 or len(np.unique(cells[use]))<5:
            continue
        hits = frozenset(map(int,use))
        if any(len(hits&z)/len(hits|z)>.8 for z in selected):
            continue
        selected.append(hits)
        if len(selected)==FIT_LIMIT:
            break
    return [sorted(s) for s in selected]


def record(track,f,truth):
    return dict(indices=track['indices'],
                match=next(iter(matched_ids([track],truth,f['stereo'],f['cells'])),None))


def evaluate(eid,original,shared,model,arc_filter=None,nominator=None):
    probe = base.probe
    f,geo,d,truth = original
    pairs,p,cells,stereo = (f[k] for k in ('pairs','p','cells','stereo'))
    stable,old_pool = candidate_pool(original,shared)
    stable_ids = matched_ids(stable,truth,stereo,cells)
    baseline = probe.seeds(stable,truth,stereo,cells)
    assert len(stable_ids)==baseline['matched_tracks']
    matrix = np.zeros((len(d),len(d)),np.float32)
    matrix[tuple(pairs)] = p
    matrix[tuple(pairs[::-1])] = p
    old = []
    mean,scale,beta = map(np.asarray,(model['mean'],model['scale'],model['coefficients']))
    for t in old_pool:
        x = np.asarray(features(t,stable,f,geo,d,matrix))
        prob = float(expit(((x-mean)/scale)@beta+model['intercept']))
        old.append(dict(record(t,f,truth),prob=prob,cut=model['cuts'][t['family']]))
    old.sort(key=lambda t:-t['prob'])
    taken = np.zeros(len(d),bool)
    for t in stable:
        taken[t['indices']] = True
    free = np.flatnonzero(~taken & ~stereo)
    proposals = (nominate(geo[:,:2],d,free,cells,eid) if nominator is None else
                 nominator(geo[:,:2],d,free,cells,matrix,pairs,shared[0]['p']))
    results = []
    if proposals:
        mix = np.where(taken[pairs].any(0),0.,.5*(p+shared[0]['p']))
        data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                    drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=len(d))
        cfg = replace(probe.CONFIG,rms_limit=1.25)
        matrix_aux = None
        if arc_filter is not None:
            matrix_aux = np.zeros_like(matrix)
            matrix_aux[tuple(pairs)] = shared[0]['p']
            matrix_aux[tuple(pairs[::-1])] = shared[0]['p']
        queue = [(ids,False) for ids in proposals]
        seen = {tuple(ids) for ids in proposals}
        for ids,trimmed in queue:
            candidate = probe.fit_path(data,ids,mix,cfg)
            if not candidate or not candidate['accepted_geometry']:
                continue
            arc_features = None
            if arc_filter is not None:
                alternative,arc_features = arc_filter(candidate,geo,d,cells,matrix,matrix_aux)
                if not trimmed and alternative and tuple(alternative) not in seen:
                    queue.append((alternative,True))
                    seen.add(tuple(alternative))
            stereo_tracks,_ = probe.attach_stereo([candidate],geo,d,cells,pairs,mix,probe.DEFAULT_CONFIG)
            evidence = probe.coarse.propose(stereo_tracks,geo,d,cells,pairs,mix,refine=False)
            output,_ = probe.coarse.select(stereo_tracks,evidence,geo,cells,'guarded_loose')
            track = output[0]
            if track['coarse_3d']['seed_ready']:
                best = track['coarse_3d']['hypotheses'][0]
                result = dict(record(track,f,truth),
                    layers=best['independent_layers'],confirmed=len(track['confirmed_stereo_indices']),
                    quality=best['quality'],rms=candidate['rms'])
                if arc_filter is not None:
                    ss = np.asarray(track['confirmed_stereo_indices'],int)
                    fit_err = probe.coarse._geometry.distances(track['fit'],[best['z0'],best['pitch']],best['arc'],geo[ss])-d[ss]
                    result['x'] = arc_features+[result['layers'],result['confirmed'],float(np.median(np.abs(fit_err))),
                        result['rms'],best['quality']/max(1,best['distinct_support'])]
                    result['trimmed'] = trimmed
                results.append(result)
    results.sort(key=lambda r:(-r['layers'],-r['confirmed'],-r['quality'],r['rms']))
    return dict(baseline=baseline,found=sorted(stable_ids),old=old,geometric=results,fit_attempts=len(queue) if proposals else 0)


def outcome(row,offset,layers,rms):
    seen = set(row['found'])
    used = set()
    total = Counter(row['baseline'])
    for t in [t for t in row['old'] if t['prob']>=t['cut']+offset]+[
              t for t in row['geometric'] if t['layers']>=layers and t['rms']<=rms]:
        if not used.isdisjoint(t['indices']):
            continue
        used.update(t['indices'])
        total['output_candidates'] += 1
        tid = t['match']
        if tid is None:
            total['fake_candidates'] += 1
        elif tid in seen:
            total['clone_candidates'] += 1
        else:
            seen.add(tid)
            total['matched_tracks'] += 1
    return total


def aggregate(rows,settings):
    total = Counter()
    for r in rows:
        total.update(outcome(r,*settings))
    return total


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    previous = root/'candidate_acceptance_20261204'
    out = root/'geometry_rescue_20261205'
    out.mkdir(exist_ok=True)
    previous_plan = json.loads((previous/'contract.json').read_text(encoding='utf-8'))['plan']
    model_json = previous/'model.json'
    model = json.loads(model_json.read_text(encoding='utf-8'))
    initial = json.loads((base.OUT/'contract.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(SEED)
    cal,test = {},{}
    for j,(name,old) in enumerate(initial['plans'].items()):
        excluded = sorted(set(old).union(*(p[name] for p in previous_plan.values())))
        candidates = np.setdiff1d(np.arange(1000*j,1000*(j+1)),excluded)
        cal[name] = sorted(rng.choice(previous_plan['test'][name],20,replace=False).tolist())
        test[name] = sorted(rng.choice(candidates,25,replace=False).tolist())
    assert not set(sum(cal.values(),[]))&set(sum(test.values(),[]))
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert initial['geometry']==probe.sha(geo_path) and initial['weight']==probe.sha(weights[0])
    contract = dict(calibration=cal,test=test,weights=[probe.sha(w) for w in weights],
                    previous_model=probe.sha(model_json),geometry=initial['geometry'],code=probe.sha(Path(__file__)))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geometry = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    nn_models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in weights]
    pending = {}
    count = 0

    def drain():
        nonlocal count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in ready:
            eid = pending.pop(future)
            result = future.result()
            old = previous/f'event_{eid:05d}.json'
            if old.exists():
                reference = json.loads(old.read_text(encoding='utf-8'))
                assert reference['baseline']==result['baseline']
                assert reference['found']==result['found'] and len(reference['pool'])==len(result['old'])
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**result))
            count += 1
            if count%25==0:
                print(f'{count}/450',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name in cal:
            batch = sorted(cal[name]+test[name])
            todo = [i for i in batch if not (out/f'event_{i:05d}.json').exists()]
            count += len(batch)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packets = [base.prepare(frame,frame.d.to_numpy(),geometry,m,device) for m in nn_models]
                pending[pool.submit(evaluate,eid,*packets,model)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()

    def load(plan):
        return [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf-8')) for i in sum(plan.values(),[])]

    old_only,off = (0.,99,0.),(2.,99,0.)
    calibration = load(cal)
    incumbent = aggregate(calibration,off)
    feasible = []
    for config in product((0.,.10,.20,2.),(2,3,4,5,99),(.50,.80,1.25)):
        result = aggregate(calibration,config)
        if fake(result)<=fake(incumbent)+FAKE_MARGIN and result['clone_candidates']<=incumbent['clone_candidates']:
            feasible.append(((result['matched_tracks'],-result['fake_candidates'],-result['clone_candidates']),config,result))
    _,settings,selected = max(feasible)
    rows = load(test)
    a = np.array([[outcome(r,*settings)['matched_tracks']-r['baseline']['matched_tracks'],
                    r['baseline']['truth_tracks']] for r in rows])
    b = a[rng.integers(0,len(rows),(10000,len(rows)))].sum(1)
    coverage = Counter()
    for r in rows:
        found = set(r['found'])
        old = {t['match'] for t in r['old'] if t['match'] is not None}-found
        new = {t['match'] for t in r['geometric'] if t['match'] is not None}-found
        coverage.update(dict(missed=r['baseline']['truth_tracks']-len(found),old=len(old),geometric=len(new),
                             geometric_only=len(new-old),union=len(new|old),fit_attempts=r['fit_attempts'],
                             ready_candidates=len(r['geometric'])))
    probe.save_json(out/'summary.json',dict(settings=settings,coverage=coverage,
        calibration=dict(events=len(calibration),baseline=incumbent,selected=selected),
        test=dict(events=len(rows),baseline=aggregate(rows,off),previous=aggregate(rows,old_only),
                  selected=aggregate(rows,settings),all_geometry=aggregate(rows,(2.,2,1.25))),
        paired_seed_efficiency_ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
