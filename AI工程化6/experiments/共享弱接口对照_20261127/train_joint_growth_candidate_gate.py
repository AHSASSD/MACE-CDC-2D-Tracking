"""Choose between unextended and circle-grown residual candidates."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

import validate_circle_guided_growth as growth


SEED = 2026122218
FAKE_MARGIN = .0005
ROUTES = ('control','grown')
NAMES = ('axial_rms','stereo_median','stereo_count','hit_count',
         'grown','alternate_jaccard','alternate_stereo_count','alternate_median')
MISSING = (2.,2.)


def records(row):
    out = []
    by_route = {k:[(t,set(t['indices'])) for t in row[k]] for k in ROUTES}
    for route,other in (('control','grown'),('grown','control')):
        for candidate,ids in by_route[route]:
            best,best_other = 0.,None
            for alt,index in by_route[other]:
                overlap = len(ids&index)/len(ids|index)
                if overlap>best:
                    best,best_other = overlap,alt
            if best<.40:
                best_other = None
            x = [candidate['rms'],candidate['median'],candidate['stereo'],len(ids),float(route=='grown'),
                 best,best_other['stereo'] if best_other else 0,
                 best_other['median'] if best_other else 2.]
            out.append(dict(candidate, x=x, route=route))
    return out


def attach(rows,head):
    for row in rows:
        scored = records(row)
        if scored:
            for r,p in zip(scored,head.predict_proba([t['x'] for t in scored])[:,1]):
                r['probability'] = float(p)
        row['joint'] = sorted(scored,key=lambda t:(-t['probability'],t['route'],tuple(t['indices'])))


def select(row,cuts):
    taken = set()
    found = set(row['found'])
    stats = Counter(row['baseline'])
    for candidate in row['joint']:
        if candidate['probability']<cuts[ROUTES.index(candidate['route'])] or not taken.isdisjoint(candidate['indices']):
            continue
        taken.update(candidate['indices'])
        stats['output_candidates'] += 1
        tid = candidate['match']
        if tid is None:
            stats['fake_candidates'] += 1
        elif tid in found:
            stats['clone_candidates'] += 1
        else:
            found.add(tid)
            stats['matched_tracks'] += 1
    return stats


def totals(rows,thresholds):
    t = Counter()
    for r in rows:
        t.update(select(r,thresholds))
    return t


def main():
    base = growth.base
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    training = root/'circle_guided_axial_growth_20261220'
    calibration = root/'additive_pipeline_replication_20261221'
    out = root/'joint_growth_candidate_gate_20261222'
    out.mkdir(exist_ok=True)

    def load(p):
        return json.loads(p.read_text(encoding='utf8'))

    prior = load(training/'contract.json')
    before = load(calibration/'contract.json')
    assert before['source'] == probe.sha(training/'contract.json')
    assert probe.sha(Path(growth.evaluate.__code__.co_filename))==prior['code']
    train_ids = [k for phase in prior['plan'].values() for ids in phase.values() for k in ids]
    cal_ids = sum(before['plan'].values(),[])
    assert len(set(train_ids+cal_ids))==1150
    train = [load(training/f'event_{i:05d}.json') for i in train_ids]
    cal = [load(calibration/f'event_{i:05d}.json') for i in cal_ids]
    x,y = [],[]
    for event in train:
        seen = set(event['found'])
        for t in records(event):
            x.append(t['x'])
            y.append(t['match'] is not None and t['match'] not in seen)
    head = make_pipeline(StandardScaler(),LogisticRegression(C=.25,class_weight='balanced',random_state=SEED))
    head.fit(x,y)
    attach(cal,head)
    incumbent = totals(cal,MISSING)
    grid = [.50,.60,.65,.70,.75,.80,.85,.875,.90,.925,.95,.975,2.]
    profiles={}
    for profile in ('control','grown','joint'):
        viable=[]
        for first in (grid if profile!='grown' else [2.]):
            for second in (grid if profile!='control' else [2.]):
                cuts=(first,second)
                count=totals(cal,cuts)
                if growth.fake(count)<=growth.fake(incumbent)+FAKE_MARGIN and count['clone_candidates']<=incumbent['clone_candidates']:
                    viable.append((cuts,count))
        profiles[profile]=max(viable,key=lambda v:(v[1]['matched_tracks'],-v[1]['fake_candidates'],*v[0]))
    standard,coef=(step for _,step in head.steps)
    selection=dict(training_events=len(train), training_candidates=len(y), training_true=sum(y),
        calibration_events=len(cal),calibration_baseline=incumbent,calibration_profiles=profiles,
        feature_names=NAMES,mean=standard.mean_.tolist(),scale=standard.scale_.tolist(),
        coefs=coef.coef_[0].tolist(),intercept=coef.intercept_[0])
    print('selection',profiles,flush=True)

    prior_ids=set()
    for path in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if path.parent!=out:
            prior_ids.update(growth.integer_ids(load(path)))
    rng=np.random.default_rng(SEED)
    plan={}
    for j,name in enumerate(before['plan']):
        avail=np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(prior_ids))
        plan[name]=sorted(rng.choice(avail,45,replace=False).tolist())
    ids=sum(plan.values(),[])
    assert len(set(ids))==450 and not set(ids)&prior_ids
    geo_path=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,settings=growth.load_settings(probe.WITH_D,geo_path)
    gate,gate_hash=growth.load_gate()
    assert settings['confidence_sha256']==prior['head'] and gate_hash==prior['gate']
    contract=dict(plan=plan,code=probe.sha(Path(__file__)),train=probe.sha(training/'contract.json'),
        calibration=probe.sha(calibration/'contract.json'),selection=json.loads(json.dumps(selection)))
    manifest=out/'contract.json'
    if manifest.exists():
        assert load(manifest)==contract
    else:
        probe.save_json(manifest,contract)
    geo=np.load(geo_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    pending={}
    n=0
    def drain():
        nonlocal n
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',job.result())
            n+=1
            if n%50==0:
                print('test',n,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        for name,events in plan.items():
            todo=[eid for eid in events if not (out/f'event_{eid:05d}.json').exists()]
            n+=len(events)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(growth.read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=growth.observed(raw)
                packets=[base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(growth.evaluate,*packets,rescue,gate)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
    test=[load(out/f'event_{eid:05d}.json') for eid in ids]
    attach(test,head)
    draws=rng.integers(0,len(test),(10000,len(test)))
    results={}
    for name in ('baseline',*profiles,'fixed_geometry'):
        if name=='fixed_geometry':
            by_event=[growth.select(r,before['cuts']['grown'],'grown') for r in test]
        else:
            cut=profiles[name][0] if name in profiles else MISSING
            by_event=[select(r,cut) for r in test]
        counts=Counter()
        for r in by_event:
            counts.update(r)
        d=np.asarray([[b['matched_tracks']-r['baseline']['matched_tracks'],r['baseline']['truth_tracks']]
                      for b,r in zip(by_event,test)])
        b=d[draws].sum(1)
        results[name]=dict(counts=counts,efficiency=counts['matched_tracks']/counts['truth_tracks'],
                           fake_rate=growth.fake(counts),ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(events=len(test),selection=selection,results=results))


if __name__=='__main__':
    main()
