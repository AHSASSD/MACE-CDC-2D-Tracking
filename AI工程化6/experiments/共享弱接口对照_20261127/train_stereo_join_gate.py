"""Train a small acceptance model for the new multi-fragment candidates."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from validate_stereo_guided_joins import base, fake


FEATURES = ('bridge','rms','deviation','stereo','layers','hits')
SEED = 2026121419


def features(c):
    return [c[k] for k in FEATURES[:-1]]+[len(c['indices'])]


def outcome(event, cut):
    stats = Counter(event['baseline'])
    hits, seen = set(), set(event['found'])
    for t in sorted(event['routes']['stereo'], key=lambda t: -t['score']):
        if t['score'] < cut or not hits.isdisjoint(t['indices']):
            continue
        hits.update(t['indices'])
        stats['output_candidates'] += 1
        tid = t['match']
        if tid is None:
            stats['fake_candidates'] += 1
        elif tid in seen:
            stats['clone_candidates'] += 1
        else:
            seen.add(tid)
            stats['matched_tracks'] += 1
    return stats


def total(rows,cut):
    counts=Counter()
    for row in rows:
        counts.update(outcome(row,cut))
    return counts


def score(rows, model):
    for r in rows:
        pool = r['routes']['stereo']
        if pool:
            for c,p in zip(pool,model.predict_proba([features(t) for t in pool])[:,1]):
                c['score']=float(p)


def main():
    probe=base.probe
    source=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128/stereo_guided_joins_20261214'
    out=source/'candidate_gate'
    out.mkdir(exist_ok=True)

    def load(p):
        return json.loads(p.read_text(encoding='utf8'))

    plan=load(source/'contract.json')['plan']
    rng=np.random.default_rng(SEED)
    training,calibration=[],[]
    for ids in plan['calibration'].values():
        chosen=rng.permutation(ids)
        training.extend(map(int,chosen[:25]))
        calibration.extend(map(int,chosen[25:]))
    assert len(set(training+calibration))==400

    def rows(ids):
        return [load(source/f'event_{eid:05d}.json') for eid in ids]

    x,y=[],[]
    for row in rows(training):
        seen=set(row['found'])
        for t in row['routes']['stereo']:
            x.append(features(t))
            y.append(t['match'] is not None and t['match'] not in seen)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.15,class_weight='balanced',random_state=SEED))
    model.fit(x,y)
    cal=rows(calibration)
    score(cal,model)
    baseline=total(cal,2.)
    cut_points=[2.,*np.arange(.50,.991,.025).tolist()]
    viable=[]
    for cut in cut_points:
        stat=total(cal,cut)
        if fake(stat)<=fake(baseline)+.0005 and stat['clone_candidates']<=baseline['clone_candidates']:
            viable.append((cut,stat))
    cut,selected=max(viable,key=lambda v:(v[1]['matched_tracks'],-v[1]['fake_candidates'],v[0]))
    scale,estim=(step for _,step in model.steps)
    selection=dict(code=probe.sha(Path(__file__)), source=probe.sha(source/'contract.json'),
        training_events=len(training), calibration_events=len(calibration), training_candidates=len(y),
        training_valid=sum(y), cut=cut, baseline=baseline, selected=selected, features=FEATURES,
        weights=estim.coef_[0].tolist(), intercept=estim.intercept_[0],
        center=scale.mean_.tolist(), scale=scale.scale_.tolist())
    if (out/'selection.json').exists():
        assert load(out/'selection.json')==json.loads(json.dumps(selection))
    else:
        probe.save_json(out/'selection.json',selection)
    print('trained',len(y),'calibration cut',cut,selected,flush=True)
    if not (source/'summary.json').exists():
        return
    test=rows(sum(plan['test'].values(),[]))
    score(test,model)
    a=np.asarray([[outcome(r,cut)['matched_tracks']-r['baseline']['matched_tracks'],r['baseline']['truth_tracks']] for r in test])
    draws=rng.integers(0,len(a),(10000,len(a)))
    b=a[draws].sum(1)
    probe.save_json(out/'summary.json',dict(test_events=len(test),selection=selection,baseline=total(test,2.),
        selected=total(test,cut),delta_ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
