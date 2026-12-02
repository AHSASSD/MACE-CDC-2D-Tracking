"""Release occupied measurements only when an independent replacement wins."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from calibrate_recovery_candidates import NAMES, fake, features
from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct


SEED = 20261208
MAX_RELEASE = 3


def evidence(t,other,f,geo,d,matrix):
    return features(dict(t,family='stereo'),other,f,geo,d,matrix)[:11]


def track_record(t,others,f,geo,d,truth,matrix):
    x = evidence(t,others,f,geo,d,matrix)
    assert np.isfinite(x).all()
    return dict(features=x,indices=t['indices'],
                match=next(iter(matched_ids([t],truth,f['stereo'],f['cells'])),None))


def infer_score(record,head):
    v = (np.asarray(record['features'])-head['mean'])/head['scale']
    return float(expit(v@head['coefficients']+head['intercept']))


def evaluate(first,second=None,head=None):
    probe = base.probe
    f,geo,d,truth = first
    pairs,p,stereo,cells = (f[k] for k in ('pairs','p','stereo','cells'))
    seed_tracks = [t for t in reconstruct(f,geo,d,p) if t['coarse_3d']['seed_ready']]
    baseline = probe.seeds(seed_tracks,truth,stereo,cells)
    matrix = np.zeros((len(d),len(d)),np.float32)
    matrix[tuple(pairs)] = p
    matrix[tuple(pairs[::-1])] = p
    records = [track_record(t,seed_tracks[:i]+seed_tracks[i+1:],f,geo,d,truth,matrix)
               for i,t in enumerate(seed_tracks)]
    row = dict(baseline=baseline,incumbents=records,competition=[])
    assert summarize_records(records,baseline['truth_tracks'])==Counter(baseline)
    if head is None:
        return row
    assert np.array_equal(pairs,second[0]['pairs'])
    q = second[0]['p']
    scores = np.asarray([infer_score(r,head) for r in records])
    for i in np.argsort(scores,kind='stable')[:MAX_RELEASE]:
        if scores[i]>.75:
            continue
        old = seed_tracks[i]
        others = seed_tracks[:i]+seed_tracks[i+1:]
        owned = set(old['indices'])
        locked = np.zeros(len(d),bool)
        for t in others:
            locked[t['indices']]=True
        free_edges = ~locked[pairs].any(0)
        mixed = np.where(free_edges,.55*p+.45*q,0.)
        alt,_ = probe.axial_two_pass(geo,d,pairs,mixed)
        aa = [j for j in old['indices'] if not stereo[j]]
        alternatives = [dict(old,indices=aa,stereo_indices=[])]+[
            t for t in alt if len(owned.intersection(t['indices']))>=2]
        evaluated = set()
        candidates = []
        for t in alternatives:
            signature = tuple(sorted(t['indices']))
            if signature in evaluated or locked[t['indices']].any():
                continue
            evaluated.add(signature)
            joint,_ = probe.attach_stereo([t],geo,d,cells,pairs,mixed,probe.DEFAULT_CONFIG)
            proposals = probe.coarse.propose(joint,geo,d,cells,pairs,mixed,refine=False)
            ready,_ = probe.coarse.select(joint,proposals,geo,cells,'guarded_loose')
            candidate = ready[0]
            selected = set(candidate['indices'])
            if not candidate['coarse_3d']['seed_ready'] or selected==owned or len(selected&owned)<2:
                continue
            assert not locked[candidate['indices']].any()
            item = track_record(candidate,others,f,geo,d,truth,matrix)
            item['probability'] = infer_score(item,head)
            candidates.append(item)
        if candidates:
            row['competition'].append(dict(index=int(i),old_probability=float(scores[i]),candidates=candidates))
    return row


def summarize_records(records,truth_tracks):
    found = set()
    total = Counter(truth_tracks=truth_tracks,output_candidates=len(records))
    for r in records:
        match = r['match']
        if match is None:
            total['fake_candidates'] += 1
        elif match in found:
            total['clone_candidates'] += 1
        else:
            found.add(match)
    total['matched_tracks'] = len(found)
    return total


def outcome(row,incumbent_max,alternative_min,margin):
    records = row['incumbents'].copy()
    ranked = []
    for c in row['competition']:
        if c['old_probability']>incumbent_max:
            continue
        for a in c['candidates']:
            diff = a['probability']-c['old_probability']
            if a['probability']>=alternative_min and diff>=margin:
                ranked.append((diff,c['index'],a))
    replaced = set()
    for _,index,a in sorted(ranked,key=lambda x:(-x[0],x[1],tuple(x[2]['indices']))):
        if index in replaced:
            continue
        used = {h for i,t in enumerate(records) if i!=index for h in t['indices']}
        if not used.isdisjoint(a['indices']):
            continue
        records[index]=a
        replaced.add(index)
    result = summarize_records(records,row['baseline']['truth_tracks'])
    old = {t['match'] for t in row['incumbents'] if t['match'] is not None}
    new = {t['match'] for t in records if t['match'] is not None}
    metrics = Counter(replacements=len(replaced),gained=len(new-old),lost=len(old-new),
        fakes_removed=sum(row['incumbents'][i]['match'] is None for i in replaced),
        fakes_added=sum(records[i]['match'] is None for i in replaced))
    return result,metrics


def aggregate(rows,setting):
    result,metrics = Counter(),Counter()
    for r in rows:
        a,b = outcome(r,*setting)
        result.update(a)
        metrics.update(b)
    return result,metrics


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    previous = root/'tracklet_roads_20261207'
    out = root/'local_recompetition_20261208'
    out.mkdir(exist_ok=True)
    old = json.loads((previous/'contract.json').read_text(encoding='utf-8'))
    original = json.loads((base.OUT/'contract.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(SEED)
    plan = {s:{} for s in ('train','calibration','test')}
    excluded_plans = [old['test'],old['calibration']]
    for path_name in ('candidate_acceptance_20261204','arc_rescue_20261206'):
        p = json.loads((root/path_name/'contract.json').read_text(encoding='utf-8'))
        excluded_plans.extend(p['plan'].values())
    for j,(name,earliest) in enumerate(original['plans'].items()):
        excluded = set(earliest).union(*(p[name] for p in excluded_plans))
        source = np.setdiff1d(np.arange(1000*j,1000*(j+1)),list(excluded))
        new = rng.choice(source,40,replace=False)
        plan['train'][name] = old['test'][name]
        plan['calibration'][name] = sorted(new[:15].tolist())
        plan['test'][name] = sorted(new[15:].tolist())
    ids = [i for s in plan.values() for i in sum(s.values(),[])]
    assert len(ids)==len(set(ids))==650
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    assert [probe.sha(w) for w in weights]==old['weights'] and probe.sha(geo_path)==old['geometry']
    spec = dict(code=probe.sha(Path(__file__)),plan=plan,weights=old['weights'],geometry=old['geometry'],
                features=list(NAMES[:11]))
    contract = out/'contract.json'
    if contract.exists():
        assert json.loads(contract.read_text(encoding='utf-8'))==spec
    else:
        probe.save_json(contract,spec)
    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in weights]

    def process(split,head=None):
        group = plan[split]
        progress = 0
        pending = {}
        def drain():
            nonlocal progress
            done,_ = wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                eid = pending.pop(future)
                result = future.result()
                ref = previous/f'event_{eid:05d}.json'
                if ref.exists():
                    assert result['baseline']==json.loads(ref.read_text(encoding='utf-8'))['baseline']
                probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**result))
                progress += 1
                if progress%25==0:
                    print(split,progress,flush=True)
        with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
            for name,ids in group.items():
                todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
                progress += len(ids)-len(todo)
                if not todo:
                    continue
                for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                    frame,_,_ = observed(raw)
                    packets = [base.prepare(frame,frame.d.to_numpy(),geo,m,device)
                               for m in (models[:1] if head is None else models)]
                    pending[pool.submit(evaluate,packets[0],packets[-1],head)] = eid
                    if len(pending)>=8:
                        drain()
            while pending:
                drain()
        return [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8')) for eid in sum(group.values(),[])]

    train = process('train')
    records = [t for row in train for t in row['incumbents']]
    x = [t['features'] for t in records]
    y = [t['match'] is not None for t in records]
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.2,class_weight='balanced',random_state=SEED))
    model.fit(x,y)
    scaler,layer = model.steps[0][1],model.steps[1][1]
    head = dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coefficients=layer.coef_[0].tolist(),
                intercept=float(layer.intercept_[0]),features=list(NAMES[:11]))
    probe.save_json(out/'model.json',head)
    cal = process('calibration',head)
    disabled=(-1.,2.,2.)
    incumbent,_ = aggregate(cal,disabled)
    feasible = [((incumbent['matched_tracks'],-incumbent['fake_candidates'],0),disabled,incumbent,Counter())]
    for cut in product((.25,.40,.55,.65,.75),(.50,.60,.70,.80),(.10,.20,.35)):
        result,detail = aggregate(cal,cut)
        if fake(result)<=fake(incumbent) and result['clone_candidates']<=incumbent['clone_candidates']:
            feasible.append(((result['matched_tracks'],-result['fake_candidates'],-detail['lost']),cut,result,detail))
    _,setting,selected,counts = max(feasible)
    probe.save_json(out/'selection.json',dict(setting=setting,baseline=incumbent,selected=selected,changes=counts))
    test = process('test',head)
    baseline,_ = aggregate(test,disabled)
    result,activity = aggregate(test,setting)
    found_eligible = sum(len(r['competition']) for r in test)
    delta = np.array([[outcome(r,*setting)[0]['matched_tracks']-r['baseline']['matched_tracks'],
                       r['baseline']['truth_tracks']] for r in test])
    b = delta[rng.integers(0,len(test),(10000,len(test)))].sum(1)
    probe.save_json(out/'summary.json',dict(training_seeds=len(y),training_fakes=len(y)-sum(y),
        settings=setting,calibration=dict(baseline=incumbent,selected=selected,changes=counts),
        test=dict(baseline=baseline,selected=result,changes=activity,incumbents_with_alternatives=found_eligible),
        paired_seed_efficiency_ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
