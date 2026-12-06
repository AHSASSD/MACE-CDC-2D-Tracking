"""Test circle-guided axial hit growth on the residual graph."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from validate_stereo_guided_joins import (FIT_BUDGET, base, fake, integer_ids, load_settings,
                                         matched_ids, nominations, observed, read_events, recover)
from multifragment_recovery import load_gate, supplement


SEED = 2026122019
OFF = (0.,0.,100)


def grow(fit, geo, drift, cells, free_axial, scores):
    owned = np.asarray(fit['indices'],int)
    others = free_axial[~np.isin(free_axial,owned)]
    x,y,r = fit['fit']
    xy = geo[:,:2]
    error = np.abs(np.abs(np.linalg.norm(xy[others]-[x,y],axis=1)-r)-drift[others])
    distance = np.linalg.norm(xy[others,None]-xy[owned][None],axis=2)
    support = np.max(np.where(distance<=95.,scores[np.ix_(others,owned)],0.),axis=1)
    candidates = np.flatnonzero((error<=.85)&(distance.min(axis=1)<=95.)&
                                ((support>=.40)|((support>=.23)&(error<=.35))))
    rank = candidates[np.argsort(-support[candidates]+.35*error[candidates],kind='stable')]
    accepted = []
    used = set(cells[owned])
    for j in rank:
        slot = others[j]
        if cells[slot] in used:
            continue
        used.add(cells[slot])
        accepted.append(int(slot))
        if len(accepted)==3:
            break
    return accepted


def evaluate(first, second, head, gate):
    f,geo,d,truth = first
    pairs,p,ss,cells = (f[k] for k in ('pairs','p','stereo','cells'))
    q = second[0]['p']
    assert np.array_equal(pairs,second[0]['pairs'])
    probe = base.probe
    previous,_ = recover(pairs,p,q,geo,d,cells,head,.20)
    previous,_ = supplement(previous,pairs,p,q,geo,d,cells,gate)
    locked = [t for t in previous if t['coarse_3d']['seed_ready']]
    counts = probe.seeds(locked,truth,ss,cells)
    found = matched_ids(locked,truth,ss,cells)
    assert len(found)==counts['matched_tracks']
    row = dict(baseline=counts,found=sorted(found),control=[],grown=[],fits=0,growth_fits=0)
    free = np.ones(len(cells),bool)
    for t in locked:
        free[t['indices']] = False
    axial = np.flatnonzero(free&~ss)
    if len(axial)<6 or (free&ss).sum()<2:
        return row
    matrices=[]
    for pvec in (p,q):
        a = np.zeros((len(cells),len(cells)),np.float32)
        a[tuple(pairs)] = pvec
        a[tuple(pairs[::-1])] = pvec
        matrices.append(a)
    proposals = nominations(f,geo,*matrices,free)
    if not proposals:
        return row
    order = sorted(proposals,key=lambda ids:(-proposals[ids][0],-len(ids),ids))[:FIT_BUDGET]
    coarse = probe.coarse
    cfg = replace(probe.CONFIG,rms_limit=1.25)
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(pairs),num_nodes=len(cells))
    mixed = .75*p+.25*q
    p_free = np.where(free[pairs].all(0),mixed,0.)
    matrix = .75*matrices[0]+.25*matrices[1]

    def verify(t, destination):
        fitted,_ = probe.attach_stereo([t],geo,d,cells,pairs,p_free,probe.DEFAULT_CONFIG)
        detail = coarse.propose(fitted,geo,d,cells,pairs,p_free,refine=False)
        tracks,_ = coarse.select(fitted,detail,geo,cells,'guarded_loose')
        t = tracks[0]
        if t['coarse_3d']['seed_ready'] and free[t['indices']].all():
            h = t['coarse_3d']['hypotheses'][0]
            members = t['confirmed_stereo_indices']
            r = coarse._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[members])-d[members]
            row[destination].append(dict(indices=t['indices'],rms=t['rms'],stereo=len(members),
                median=float(np.median(np.abs(r))),match=next(iter(matched_ids([t],truth,ss,cells)),None)))

    seen = set()
    for ids in order:
        row['fits'] += 1
        t = probe.fit_path(data,ids,p,cfg)
        if not t or not t['accepted_geometry']:
            continue
        verify(t,'control')
        nearby = grow(t,geo,d,cells,axial,matrix)
        if not nearby:
            continue
        new = tuple(sorted([*ids,*nearby]))
        if new in seen:
            continue
        seen.add(new)
        row['growth_fits'] += 1
        fitted = probe.fit_path(data,new,p,cfg)
        if fitted and fitted['accepted_geometry'] and fitted['rms']<=max(t['rms']+.15,.38):
            verify(fitted,'grown')
    return row


def select(row, cut, route):
    amax,smax,n = cut
    counts = Counter(row['baseline'])
    found = set(row['found'])
    used = set()
    for t in sorted(row[route],key=lambda r:(-r['stereo'],r['median'],r['rms'],tuple(r['indices']))):
        if t['rms']>amax or t['median']>smax or t['stereo']<n or not used.isdisjoint(t['indices']):
            continue
        used.update(t['indices'])
        counts['output_candidates'] += 1
        tid=t['match']
        if tid is None:
            counts['fake_candidates'] += 1
        elif tid in found:
            counts['clone_candidates'] += 1
        else:
            found.add(tid)
            counts['matched_tracks'] += 1
    return counts


def aggregate(rows,cut,route):
    out=Counter()
    for row in rows:
        out.update(select(row,cut,route))
    return out


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    source = root/'stereo_join_replication_20261215'
    out = root/'circle_guided_axial_growth_20261220'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    prior = load(source/'contract.json')
    seen = set()
    for path in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if path.parent != out:
            seen.update(integer_ids(load(path)))
    rng = np.random.default_rng(SEED)
    plan = dict(calibration={},test={})
    for j,(name,ids) in enumerate(prior['plan'].items()):
        plan['calibration'][name]=sorted(rng.choice(ids,30,replace=False).tolist())
        candidates = np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan['test'][name]=sorted(rng.choice(candidates,35,replace=False).tolist())
    assert len(set(sum(plan['test'].values(),[])))==350
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,settings = load_settings(probe.WITH_D,geometry_path)
    gate,gate_hash = load_gate()
    assert gate_hash == prior['gate'] and probe.sha(geometry_path)==prior['geometry']
    contract = dict(plan=plan,code=probe.sha(Path(__file__)),replication=probe.sha(source/'contract.json'),
                    geometry=prior['geometry'],head=settings['confidence_sha256'],gate=gate_hash)
    manifest = out/'contract.json'
    if manifest.exists():
        assert load(manifest)==contract
    else:
        probe.save_json(manifest,contract)
    geo = np.load(geometry_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]

    def run(pool,split):
        pending={}
        completed=0
        def drain():
            nonlocal completed
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for job in done:
                eid=pending.pop(job)
                probe.save_json(out/f'event_{eid:05d}.json',job.result())
                completed+=1
                if completed%50==0:
                    print(split,completed,flush=True)
        for name,ids in plan[split].items():
            todo=[eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            completed+=len(ids)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=observed(raw)
                packets=[base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,*packets,head,gate)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
        return [load(out/f'event_{i:05d}.json') for i in sum(plan[split].values(),[])]

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        cal = run(pool,'calibration')
        before = aggregate(cal,OFF,'grown')
        options = [OFF,*[(a,s,n) for a in (.25,.38,.6,1.25) for s in (.08,.15,.25,.40)
                           for n in (3,4,5,6)]]
        profiles={}
        for route in ('control','grown'):
            viable=[]
            for cut in options:
                counts=aggregate(cal,cut,route)
                if fake(counts)<=fake(before)+.0005 and counts['clone_candidates']<=before['clone_candidates']:
                    viable.append((cut,counts))
            profiles[route]=max(viable,key=lambda item:(item[1]['matched_tracks'],-item[1]['fake_candidates'],item[0]))
        probe.save_json(out/'selection.json',dict(baseline=before,profiles=profiles))
        print('selection',profiles,flush=True)
        test=run(pool,'test')
    reference=aggregate(test,OFF,'grown')
    draws=rng.integers(0,len(test),(10000,len(test)))
    result={}
    coverage=Counter()
    for r in test:
        c,g=({t['match'] for t in r[route] if t['match'] is not None}-set(r['found'])
             for route in ('control','grown'))
        coverage.update(control=len(c),grown=len(g),grown_only=len(g-c),control_only=len(c-g),
                        fits=r['fits'],growth_fits=r['growth_fits'])
    for name,(cut,_) in profiles.items():
        before=np.array([[select(r,cut,name)['matched_tracks']-r['baseline']['matched_tracks'],
                          r['baseline']['truth_tracks']] for r in test])
        b=before[draws].sum(1)
        result[name]=dict(cut=cut,counts=aggregate(test,cut,name),all=aggregate(test,(10.,10.,0),name),
                          delta_ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(calibration_events=len(cal),test_events=len(test),
        baseline=reference,routes=result,coverage=coverage))


if __name__=='__main__':
    main()
