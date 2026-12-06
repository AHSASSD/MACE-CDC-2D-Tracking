"""Add arc-supported proposals and a calibrated continuity score."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from validate_geometry_rescue import base, evaluate, fake, observed, outcome, read_events


SEED = 20261206
FEATURES = ('n_axial','radial_layers','largest_gap','soft_chain','ordinary_pair_mean','aux_pair_mean',
            'aux_pair_low','tangent_agreement','stereo_layers','stereo_confirmed','stereo_residual',
            'axial_rms','stereo_quality')


def arc_features(candidate,geo,d,cells,ordinary,auxiliary):
    ids = np.asarray(candidate['indices'],int)
    x,y,r = candidate['fit']
    xy = geo[ids,:2]-[x,y]
    phi = np.mod(np.arctan2(xy[:,1],xy[:,0]),2*np.pi)
    order = np.argsort(phi,kind='stable')
    gaps = np.diff(np.r_[phi[order],phi[order[0]]+2*np.pi])
    order = np.roll(order,-1-int(gaps.argmax()))
    ids,xy = ids[order],xy[order]
    a,b = ids[:-1],ids[1:]
    gap = r*np.mod(np.diff(phi[order]),2*np.pi)
    p,q = ordinary[a,b],auxiliary[a,b]
    steps = xy[1:]-xy[:-1]
    tangent = np.column_stack((-xy[:-1,1],xy[:-1,0]))
    agree = np.abs((steps*tangent).sum(1))/np.maximum(1e-9,np.linalg.norm(steps,axis=1)*np.linalg.norm(tangent,axis=1))
    breaks = (gap>100)|((gap>24)&(p<.35)&(q<.50))
    chains = np.split(ids,np.flatnonzero(breaks)+1)
    best = max(chains,key=len)
    radii = np.linalg.norm(geo[ids,:2],axis=1)
    subset = sorted(best.tolist()) if len(best)<len(ids) and len(np.unique(cells[best]))>=5 else []
    values = [len(ids),len(np.unique(np.round(radii,3))),min(250.,float(gap.max())),len(best)/len(ids),
              float(p.mean()),float(q.mean()),float(np.quantile(q,.25)),float(agree.mean())]
    return subset,values


def aggregate(rows,offset,cut):
    total = Counter()
    for r in rows:
        chosen = [t for t in r['geometric'] if t.get('score',0.)>=cut]
        total.update(outcome(dict(r,geometric=chosen),offset,0,2.))
    return total


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    old = root/'geometry_rescue_20261205'
    acceptance = root/'candidate_acceptance_20261204'
    out = root/'arc_rescue_20261206'
    out.mkdir(exist_ok=True)
    initial = json.loads((base.OUT/'contract.json').read_text(encoding='utf-8'))
    prior = json.loads((old/'contract.json').read_text(encoding='utf-8'))
    prior_fit = json.loads((acceptance/'contract.json').read_text(encoding='utf-8'))['plan']
    model_path = acceptance/'model.json'
    model = json.loads(model_path.read_text(encoding='utf-8'))
    rng = np.random.default_rng(SEED)
    plan = {name:{} for name in ('train','calibration','test')}
    for j,(name,ids) in enumerate(initial['plans'].items()):
        train = sorted(prior['calibration'][name]+prior['test'][name])
        excluded = sorted(set(ids+train).union(*(p[name] for p in prior_fit.values())))
        available = np.setdiff1d(np.arange(1000*j,1000*(j+1)),excluded)
        new = rng.choice(available,40,replace=False)
        plan['train'][name] = train
        plan['calibration'][name] = sorted(new[:15].tolist())
        plan['test'][name] = sorted(new[15:].tolist())
    all_ids = [i for split in plan.values() for group in split.values() for i in group]
    assert len(all_ids)==len(set(all_ids))==850
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert [probe.sha(w) for w in weights]==prior['weights'] and probe.sha(geo_path)==prior['geometry']
    spec = dict(code=probe.sha(Path(__file__)),generator=probe.sha(Path(evaluate.__code__.co_filename)),
                weights=prior['weights'],geometry=prior['geometry'],plan=plan,old_model=probe.sha(model_path))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==spec
    else:
        probe.save_json(manifest,spec)
    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    nn_models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in weights]
    count = 0
    pending = {}

    def drain():
        nonlocal count
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for f in done:
            eid = pending.pop(f)
            r = f.result()
            before = old/f'event_{eid:05d}.json'
            if before.exists():
                old_row = json.loads(before.read_text(encoding='utf-8'))
                assert r['baseline']==old_row['baseline'] and r['old']==old_row['old']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**r))
            count += 1
            if count%50==0:
                print(f'{count}/850',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name in initial['plans']:
            batch = sum([p[name] for p in plan.values()],[])
            todo = [eid for eid in batch if not (out/f'event_{eid:05d}.json').exists()]
            count += len(batch)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packets = [base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in nn_models]
                pending[pool.submit(evaluate,eid,*packets,model,arc_features)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()

    def load(split):
        return [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf-8'))
                for i in sum(plan[split].values(),[])]

    train,cal,test = [load(split) for split in plan]
    labelled = [(t['x'],t['match'] is not None and t['match'] not in r['found'])
                for r in train for t in r['geometric']]
    x,y = zip(*labelled)
    assert np.isfinite(x).all() and len(x[0])==len(FEATURES)
    head = make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',random_state=SEED))
    head.fit(x,y)
    for row in cal+test:
        if not row['geometric']:
            continue
        for t,p in zip(row['geometric'],head.predict_proba([t['x'] for t in row['geometric']])[:,1]):
            t['score'] = float(p)
        row['geometric'].sort(key=lambda t:-t['score'])
    reference = aggregate(cal,2.,2.)
    c = []
    for offset,cut in product((.10,.20,.30,.45,2.),(.50,.60,.70,.80,.85,.90,.95,.975,2.)):
        r = aggregate(cal,offset,cut)
        if r['clone_candidates']<=reference['clone_candidates'] and fake(r)<=fake(reference)+.001:
            c.append(((r['matched_tracks'],-r['fake_candidates'],-r['clone_candidates']),offset,cut,r))
    _,offset,cut,selected = max(c)
    baseline = aggregate(test,2.,2.)
    accepted = aggregate(test,offset,cut)
    previous = aggregate(test,.20,2.)
    counts = Counter()
    for r in test:
        found = set(r['found'])
        normal = {t['match'] for t in r['geometric'] if not t['trimmed'] and t['match'] is not None}-found
        trimmed = {t['match'] for t in r['geometric'] if t['trimmed'] and t['match'] is not None}-found
        old_ids = {t['match'] for t in r['old'] if t['match'] is not None}-found
        counts.update(normal=len(normal),trimmed=len(trimmed),trimmed_only=len(trimmed-normal-old_ids),
                      geometry_only=len((normal|trimmed)-old_ids),found_union=len(normal|trimmed|old_ids),
                      fit_attempts=r['fit_attempts'],geometry_candidates=len(r['geometric']))
    delta = np.array([[aggregate([r],offset,cut)['matched_tracks']-r['baseline']['matched_tracks'],
                       r['baseline']['truth_tracks']] for r in test])
    sampled = delta[rng.integers(0,len(test),(10000,len(test)))].sum(1)
    scale,model = head.steps[0][1],head.steps[1][1]
    probe.save_json(out/'arc_model.json',dict(features=FEATURES,mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
        coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),offset=offset,cut=cut))
    probe.save_json(out/'summary.json',dict(train_candidates=len(y),train_true=sum(y),offset=offset,arc_cut=cut,
        calibration=dict(baseline=reference,selected=selected),test=dict(baseline=baseline,previous=previous,selected=accepted),
        coverage=counts,paired_seed_efficiency_ci_pp=np.quantile(100*sampled[:,0]/sampled[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
