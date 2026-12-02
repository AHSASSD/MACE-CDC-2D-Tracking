"""Learn a paired release-and-replace acceptance score on calibration events."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from validate_ownership_repair import aggregate, base, fake, outcome


SEED = 2026121619
OFF = (1.,2.,2.)


def pair_features(old, contest, alt):
    x,y=old['features'],alt['features']
    shared=len(set(old['indices'])&set(alt['indices']))
    return [contest['old_probability'],alt['probability'],len(alt['sources']),
            float('multifragment' in alt['sources']),shared/max(1,len(old['indices'])),
            shared/max(1,len(alt['indices'])),y[3]-x[3],y[1]-x[1],y[4]-x[4],
            y[5]-x[5],y[8]-x[8],y[9]-x[9],y[10]-x[10]]


def pairs(row):
    for contest in row['competition']:
        old=row['incumbents'][contest['index']]
        for alt in contest['candidates']:
            yield old,contest,alt


def predict(rows,model):
    for event in rows:
        options=list(pairs(event))
        if not options:
            continue
        for (_,_,alt),value in zip(options,model.predict_proba([pair_features(*p) for p in options])[:,1]):
            alt['probability']=float(value)
        for contest in event['competition']:
            contest['old_probability']=0.


def main():
    probe=base.probe
    source=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128/ownership_repair_20261216'
    out=source/'paired_gate'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    plan=load(source/'contract.json')['plan']
    rng=np.random.default_rng(SEED)
    train,cal=[],[]
    for ids in plan['calibration'].values():
        order=rng.permutation(ids)
        train.extend(map(int,order[:20]))
        cal.extend(map(int,order[20:]))
    assert len(set(train+cal))==300

    def rows(ids):
        return [load(source/f'event_{eid:05d}.json') for eid in ids]

    x,y=[],[]
    for row in rows(train):
        seen={t['match'] for t in row['incumbents'] if t['match'] is not None}
        for old,contest,alt in pairs(row):
            x.append(pair_features(old,contest,alt))
            y.append(old['match'] is None and alt['match'] is not None and alt['match'] not in seen)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.08,class_weight='balanced',random_state=SEED))
    model.fit(x,y)
    calibration=rows(cal)
    predict(calibration,model)
    baseline,_=aggregate(calibration,OFF)
    viable=[]
    for setting in (OFF,*[(1.,float(c),0.) for c in np.linspace(.50,.95,19)]):
        stat,changes=aggregate(calibration,setting)
        if fake(stat)<=fake(baseline) and stat['clone_candidates']<=baseline['clone_candidates'] and not changes['lost']:
            viable.append((setting,stat,changes))
    config,stat,changes=max(viable,key=lambda item:(item[1]['matched_tracks'],-item[1]['fake_candidates'],-item[2]['replacements'],item[0]))
    transform,layer=(step for _,step in model.steps)
    selection=dict(events_train=len(train),events_calibration=len(cal),training_pairs=len(y),training_success=sum(y),
        code=probe.sha(Path(__file__)),source=probe.sha(source/'contract.json'),setting=config,calibration_base=baseline,
        calibration_selected=stat,calibration_changes=changes,mean=transform.mean_.tolist(),
        scale=transform.scale_.tolist(),coefs=layer.coef_[0].tolist(),intercept=layer.intercept_[0])
    if (out/'selection.json').exists():
        assert load(out/'selection.json')==json.loads(json.dumps(selection))
    else:
        probe.save_json(out/'selection.json',selection)
    print('gate',config,'calibration',changes,flush=True)
    if not (source/'summary.json').exists():
        return
    test=rows(sum(plan['test'].values(),[]))
    predict(test,model)
    base_counts,_=aggregate(test,OFF)
    counts,actions=aggregate(test,config)
    deltas=np.asarray([[outcome(row,*config)[0]['matched_tracks']-row['baseline']['matched_tracks'],
                        row['baseline']['truth_tracks']] for row in test])
    samples=deltas[rng.integers(0,len(test),(10000,len(test)))].sum(1)
    probe.save_json(out/'summary.json',dict(test_events=len(test),setting=config,baseline=base_counts,selected=counts,
        changes=actions,delta_ci_pp=np.quantile(100*samples[:,0]/samples[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
