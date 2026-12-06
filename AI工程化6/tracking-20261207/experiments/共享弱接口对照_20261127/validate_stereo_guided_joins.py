"""Rank two- and three-fragment joins with common stereo support."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch_geometric.data import Data

from calibrate_recovery_candidates import fake
from compare_blended_edge_graphs import base, matched_ids, observed, read_events
from replicate_weak_edge_boost import integer_ids
from validated_recovery import load_settings, recover
from validate_rescue_route_fusion import result as reference_result


SEED = 2026121418
FIT_BUDGET = 12
DISABLED = (0.,0.,2.,0)
FIXED = (.38,.35,0.,2)


def nominations(f, geo, ordinary, auxiliary, free):
    axial = free & ~f['stereo']
    stereo = np.flatnonzero(free & f['stereo'])
    cells = f['cells']
    pairs = f['pairs']
    keep = axial[pairs].all(0) & (f['p']>=.70)
    _, labels = connected_components(coo_matrix((np.ones(int(keep.sum())),pairs[:,keep]),
                                                shape=(len(free),len(free))), directed=False)
    unique, sizes = np.unique(labels[axial],return_counts=True)
    parts = [np.flatnonzero(axial & (labels==g)) for g in unique[sizes<=12]]
    if len(parts)<2:
        return {}
    xy = geo[:,:2]
    centers = [xy[t].mean(0) for t in parts]
    axes = [np.linalg.svd(xy[t]-c,full_matrices=False)[2][0] if len(t)>1 else None
            for t,c in zip(parts,centers)]
    mix = .75*ordinary+.25*auxiliary
    support = [mix[np.ix_(stereo,t)].max(1) for t in parts]
    wires, wire_index = np.unique(cells[stereo],return_inverse=True)
    neighbors = [[] for _ in parts]
    edges = {}
    for i,j in combinations(range(len(parts)),2):
        a,b = parts[i],parts[j]
        displacement = xy[b][None,:,:]-xy[a][:,None,:]
        distance = np.linalg.norm(displacement,axis=2)
        u,v = np.unravel_index(distance.argmin(),distance.shape)
        gap = distance[u,v]
        if not 1. <= gap <= 150.:
            continue
        direction = displacement[u,v]/gap
        tangent = min(abs(t@direction) if t is not None else .60 for t in (axes[i],axes[j]))
        if tangent < .35:
            continue
        bracket = np.ix_(a,b)
        link = max(float(ordinary[bracket].max()),.75*float(auxiliary[bracket].max()))
        common = np.minimum(support[i],support[j])
        values = np.zeros(len(wires))
        np.maximum.at(values,wire_index,common)
        bridge = np.partition(values,-2)[-2:].mean() if len(values)>=2 else 0.
        priority = link+.55*tangent-.35*gap/150.
        edges[i,j] = (priority,bridge)
        neighbors[i].append((j,priority,bridge))
        neighbors[j].append((i,priority,bridge))
    proposals = {}

    def add(indices, priority, bridge):
        hits = np.concatenate([parts[i] for i in indices])
        if len(hits)>=5 and len(np.unique(cells[hits]))>=5:
            key = tuple(sorted(map(int,hits)))
            old = proposals.get(key,(-np.inf,0.))
            proposals[key] = max(old,(priority,bridge))

    for key,(priority,bridge) in edges.items():
        add(key,priority,bridge)
    for center,adjacent in enumerate(neighbors):
        top = sorted(adjacent,key=lambda r:(-r[1],r[0]))[:5]
        guided = sorted(adjacent,key=lambda r:(-r[1]-.8*r[2],r[0]))[:5]
        options = {r[0]:r[1:] for r in top+guided}
        for a,b in combinations(sorted(options),2):
            u,v = centers[a]-centers[center], centers[b]-centers[center]
            cos = (u@v)/max(1e-9,np.linalg.norm(u)*np.linalg.norm(v))
            if cos>-.35:
                continue
            x,y = options[a],options[b]
            add((a,center,b),(x[0]+y[0])/2-.05,min(x[1],y[1]))
    return proposals


def evaluate(original, shared, head):
    f, geo, d, truth = original
    p,pairs,stereo,cells = (f[k] for k in ('p','pairs','stereo','cells'))
    q = shared[0]['p']
    assert np.array_equal(pairs,shared[0]['pairs'])
    probe = base.probe
    tracks,_ = recover(pairs,p,q,geo,d,cells,head,.20)
    locked = [t for t in tracks if t['coarse_3d']['seed_ready']]
    counts = probe.seeds(locked,truth,stereo,cells)
    found = matched_ids(locked,truth,stereo,cells)
    assert len(found)==counts['matched_tracks']
    row = dict(baseline=counts,found=sorted(found),routes={'axial':[],'stereo':[]},work={})
    free = np.ones(len(d),bool)
    for t in locked:
        free[t['indices']] = False
    if (free&~stereo).sum()<5 or (free&stereo).sum()<2:
        return row
    mats=[]
    for score in (p,q):
        matrix = np.zeros((len(d),len(d)),np.float32)
        matrix[tuple(pairs)] = score
        matrix[tuple(pairs[::-1])] = score
        mats.append(matrix)
    proposals = nominations(f,geo,*mats,free)
    if not proposals:
        return row
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=len(d))
    free_p = np.where(free[pairs].all(0),.75*p+.25*q,0.)
    cfg = replace(probe.CONFIG,rms_limit=1.5)
    proposals_verified = {}

    def fit(ids,bridge):
        candidate = probe.fit_path(data,ids,p,cfg)
        if not candidate or not candidate['accepted_geometry']:
            return None
        joint,_ = probe.attach_stereo([candidate],geo,d,cells,pairs,free_p,probe.DEFAULT_CONFIG)
        hypotheses = probe.coarse.propose(joint,geo,d,cells,pairs,free_p,refine=False)
        final,_ = probe.coarse.select(joint,hypotheses,geo,cells,'guarded_loose')
        track = final[0]
        if not track['coarse_3d']['seed_ready'] or not free[track['indices']].all():
            return None
        h = track['coarse_3d']['hypotheses'][0]
        ss = track['confirmed_stereo_indices']
        deviation = probe.coarse._geometry.distances(track['fit'],[h['z0'],h['pitch']],h['arc'],geo[ss])-d[ss]
        return dict(indices=track['indices'], match=next(iter(matched_ids([track],truth,stereo,cells)),None),
                    bridge=bridge,rms=candidate['rms'],stereo=len(ss),layers=h['independent_layers'],
                    deviation=float(np.median(np.abs(deviation))))

    for name,gain in (('axial',0.),('stereo',.8)):
        order = sorted(proposals,key=lambda k:(-proposals[k][0]-gain*proposals[k][1],-len(k),k))[:FIT_BUDGET]
        row['work'][name] = len(order)
        for ids in order:
            if ids not in proposals_verified:
                proposals_verified[ids] = fit(ids,proposals[ids][1])
            t = proposals_verified[ids]
            if t is not None:
                row['routes'][name].append(t)
    return row


def outcome(row, route, cut):
    axial_max,stereo_max,bridge_min,min_layers = cut
    seen = set(row['found'])
    used = set()
    stats = Counter(row['baseline'])
    for t in sorted(row['routes'][route],key=lambda t:(-t['layers'],-t['stereo'],t['deviation'],t['rms'])):
        if (t['rms']>axial_max or t['deviation']>stereo_max or t['bridge']<bridge_min
                or t['layers']<min_layers or not used.isdisjoint(t['indices'])):
            continue
        used.update(t['indices'])
        stats['output_candidates'] += 1
        if t['match'] is None:
            stats['fake_candidates'] += 1
        elif t['match'] in seen:
            stats['clone_candidates'] += 1
        else:
            seen.add(t['match'])
            stats['matched_tracks'] += 1
    return stats,seen-set(row['found'])


def aggregate(rows,route,cut):
    total = Counter()
    for row in rows:
        total.update(outcome(row,route,cut)[0])
    return total


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    prior = root/'rescue_route_fusion_20261211'
    out = root/'stereo_guided_joins_20261214'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    ref = load(prior/'contract.json')
    seen = set()
    for path in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if path.parent!=out:
            seen.update(integer_ids(load(path)))
    rng = np.random.default_rng(SEED)
    plan = dict(calibration=ref['plan']['test'],test={})
    for j,name in enumerate(plan['calibration']):
        available = np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan['test'][name] = sorted(rng.choice(available,40,replace=False).tolist())
    assert len(set(sum(plan['test'].values(),[])))==400
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    auxiliary,head,settings = load_settings(probe.WITH_D,geo_path)
    spec = dict(plan=plan,source=probe.sha(prior/'contract.json'),code=probe.sha(Path(__file__)),
                head=settings['confidence_sha256'], fit_budget=FIT_BUDGET)
    contract = out/'contract.json'
    if contract.exists():
        assert spec==load(contract)
    else:
        probe.save_json(contract,spec)
    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,auxiliary)]

    def run(pool,split):
        pending={}
        done_count=0

        def drain():
            nonlocal done_count
            ready,_ = wait(pending,return_when=FIRST_COMPLETED)
            for f in ready:
                eid = pending.pop(f)
                row = f.result()
                if split=='calibration':
                    old = load(prior/f'event_{eid:05d}.json')
                    counts,found = reference_result(old,(.20,2.,0))
                    assert Counter(row['baseline'])==counts and set(row['found'])==set(old['found'])|found
                probe.save_json(out/f'event_{eid:05d}.json',row)
                done_count+=1
                if done_count%50==0:
                    print(split,done_count,flush=True)

        for name,ids in plan[split].items():
            todo=[eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            done_count+=len(ids)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=observed(raw)
                packets=[base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,*packets,head)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
        return [load(out/f'event_{eid:05d}.json') for eid in sum(plan[split].values(),[])]

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        cal=run(pool,'calibration')
        baseline=aggregate(cal,'axial',DISABLED)
        cuts={}
        for route in ('axial','stereo'):
            feasible=[]
            grid=product((.38,.75,1.50),(.20,.35,1.50),(0.,.25,.40),(2,3))
            for cut in (DISABLED,*grid):
                stat=aggregate(cal,route,cut)
                if fake(stat)<=fake(baseline)+.0005 and stat['clone_candidates']<=baseline['clone_candidates']:
                    feasible.append((cut,stat))
            chosen,stat=max(feasible,key=lambda x:(x[1]['matched_tracks'],-x[1]['fake_candidates'],x[0]))
            cuts[route]=dict(cut=chosen,counts=stat)
        probe.save_json(out/'selection.json',dict(baseline=baseline,routes=cuts))
        print('selection',cuts,flush=True)
        test=run(pool,'test')
    report={}
    draw=rng.integers(0,len(test),(10000,len(test)))
    profiles={'baseline':('axial',DISABLED)}
    for route in ('axial','stereo'):
        profiles[route+'_all']=(route,(10.,10.,0.,0))
        profiles[route+'_fixed']=(route,FIXED)
        profiles[route+'_selected']=(route,cuts[route]['cut'])
    coverage=Counter()
    for row in test:
        a,b=({t['match'] for t in row['routes'][r] if t['match'] is not None}-set(row['found'])
             for r in ('axial','stereo'))
        coverage.update(axial=len(a),stereo=len(b),stereo_only=len(b-a),axial_only=len(a-b))
    for name,(route,cut) in profiles.items():
        stat=aggregate(test,route,cut)
        delta=np.asarray([[len(outcome(row,route,cut)[1]),row['baseline']['truth_tracks']] for row in test])
        s=delta[draw].sum(1)
        report[name]=dict(stat,efficiency=stat['matched_tracks']/stat['truth_tracks'],fake_rate=fake(stat),
                          ci_pp=np.quantile(100*s[:,0]/s[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(events=len(test),cuts=cuts,results=report,coverage=coverage,
        fits={r:sum(row['work'].get(r,0) for row in test) for r in ('axial','stereo')}))


if __name__=='__main__':
    main()
