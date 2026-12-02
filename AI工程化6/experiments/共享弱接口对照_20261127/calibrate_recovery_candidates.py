"""Learn candidate acceptance on frozen proposal families and test it out of sample."""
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

from validate_combined_recovery import FAMILIES, FAKE_MARGIN, base, candidate_pool, matched_ids, observed, read_events


NAMES = ('stereo_count','stereo_layers','stereo_span','axial_count','axial_rms','stereo_residual',
         'stereo_support_quality','longitudinal_ambiguity','axial_edge_support','stereo_edge_support',
         'near_locked_circle','family_stereo','family_joined','family_auxiliary')
SEED = 20261204


def features(t,stable,f,geo,d,matrix):
    stereo = f['stereo']
    aa = np.asarray([i for i in t['indices'] if not stereo[i]],int)
    ss = np.asarray(t['confirmed_stereo_indices'],int)
    hypotheses = t['coarse_3d']['hypotheses']
    h = hypotheses[0]
    dist = base.probe.coarse._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[ss])
    residual = np.median(np.abs(dist-d[ss]))
    x,y,r = t['fit']
    axial_res = np.abs(np.abs(np.linalg.norm(geo[aa,:2]-[x,y],axis=1)-r)-d[aa])
    axial_edges = matrix[np.ix_(aa,aa)]
    stereo_edges = matrix[np.ix_(ss,aa)]
    near = 0.
    for row in stable:
        x,y,r = row['fit']
        error = np.abs(np.abs(np.linalg.norm(geo[aa,:2]-[x,y],axis=1)-r)-d[aa])
        near = max(near,float(np.mean(error<=1.5)))
    return list(map(float,(len(ss),h['independent_layers'],h['stereo_phase_span_rad'],
        len(aa),np.sqrt(np.mean(axial_res**2)),residual,h['quality']/max(1,h['distinct_support']),
        t['coarse_3d']['status']=='ambiguous',np.max(axial_edges,axis=1).mean(),
        np.sort(stereo_edges,axis=1)[:,-2:].mean(),near,*(t['family']==name for name in FAMILIES))))


def evaluate(first,second):
    f,geo,d,truth = first
    stable,pool = candidate_pool(first,second)
    base_found = matched_ids(stable,truth,f['stereo'],f['cells'])
    baseline = base.probe.seeds(stable,truth,f['stereo'],f['cells'])
    assert len(base_found)==baseline['matched_tracks']
    matrix = np.zeros((len(truth),len(truth)),np.float32)
    matrix[tuple(f['pairs'])] = f['p']
    matrix[tuple(f['pairs'][::-1])] = f['p']
    rows = []
    for t in pool:
        match = matched_ids([t],truth,f['stereo'],f['cells'])
        x = features(t,stable,f,geo,d,matrix)
        assert np.isfinite(x).all() and len(x)==len(NAMES)
        rows.append(dict(x=x,family=t['family'],indices=t['indices'],
                         match=next(iter(match),None)))
    return dict(baseline=baseline,found=sorted(base_found),pool=rows)


def score_rows(rows,head):
    for row in rows:
        pool = row['pool']
        if not pool:
            continue
        scores = head.predict_proba([t['x'] for t in pool])[:,1]
        for t,p in zip(pool,scores):
            t['p'] = float(p)
        pool.sort(key=lambda t:-t['p'])


def outcome(row,cuts):
    seen = set(row['found'])
    used = set()
    result = Counter(row['baseline'])
    for t in row['pool']:
        if t['p']<cuts[FAMILIES.index(t['family'])] or not used.isdisjoint(t['indices']):
            continue
        used.update(t['indices'])
        result['output_candidates'] += 1
        tid = t['match']
        if tid is None:
            result['fake_candidates'] += 1
        elif tid in seen:
            result['clone_candidates'] += 1
        else:
            result['matched_tracks'] += 1
            seen.add(tid)
    return result


def aggregate(rows,cuts):
    total = Counter()
    for r in rows:
        total.update(outcome(r,cuts))
    return total


def fake(row):
    return row['fake_candidates']/max(1,row['output_candidates'])


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    out = root/'candidate_acceptance_20261204'
    out.mkdir(exist_ok=True)
    prior_path = root/'combined_recovery_20261202/contract.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    initial = json.loads((base.OUT/'contract.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(SEED)
    plan = {k:{} for k in ('train','calibration','test')}
    for j,(name,old_ids) in enumerate(initial['plans'].items()):
        train = sorted(prior['cal'][name]+prior['test'][name])
        excluded = sorted(set(train)|set(old_ids))
        candidates = np.setdiff1d(np.arange(1000*j,1000*(j+1)),excluded)
        new = rng.choice(candidates,50,replace=False)
        plan['train'][name] = train
        plan['calibration'][name] = sorted(new[:20].tolist())
        plan['test'][name] = sorted(new[20:].tolist())
    ids = [i for split in plan.values() for group in split.values() for i in group]
    assert len(ids)==len(set(ids))==900
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert [probe.sha(w) for w in weights]==prior['weights'] and probe.sha(geo_path)==prior['geometry']
    manifest = out/'contract.json'
    contract = dict(code=probe.sha(Path(__file__)),input=probe.sha(prior_path),plan=plan,features=NAMES)
    contract['features']=list(NAMES)
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geo = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in weights]
    pending = {}
    count = 0

    def drain():
        nonlocal count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for task in ready:
            eid = pending.pop(task)
            row = task.result()
            ref = root/'combined_recovery_20261202'/f'event_{eid:05d}.json'
            if ref.exists():
                assert row['baseline']==json.loads(ref.read_text(encoding='utf-8'))['scores']['baseline']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**row))
            count += 1
            if count%50==0:
                print(f'{count}/900',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name in initial['plans']:
            batch = sum([s[name] for s in plan.values()],[])
            todo = [eid for eid in batch if not (out/f'event_{eid:05d}.json').exists()]
            count += len(batch)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packets = [base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,*packets)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()

    def load(split):
        return [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf-8'))
                for group in plan[split].values() for i in group]

    train = load('train')
    xs,ys = [],[]
    for r in train:
        duplicates = set(r['found'])
        for t in r['pool']:
            xs.append(t['x'])
            ys.append(t['match'] is not None and t['match'] not in duplicates)
    assert len(set(ys))==2
    head = make_pipeline(StandardScaler(),LogisticRegression(C=.2,random_state=SEED))
    head.fit(xs,ys)
    calibration = load('calibration')
    score_rows(calibration,head)
    off = (2.,)*len(FAMILIES)
    incumbent = aggregate(calibration,off)
    budget = fake(incumbent)+FAKE_MARGIN
    grid = (.15,.25,.35,.45,.55,.65,.75,.85,2.)
    feasible = []
    for cuts in product(grid,repeat=len(FAMILIES)):
        summary = aggregate(calibration,cuts)
        if fake(summary)<=budget and summary['clone_candidates']<=incumbent['clone_candidates']:
            quality = (summary['matched_tracks'],-summary['fake_candidates'],sum(cuts))
            feasible.append((quality,cuts,summary))
    _,cuts,selection = max(feasible)
    standard,classifier = head.steps[0][1],head.steps[1][1]
    probe.save_json(out/'model.json',dict(features=NAMES,mean=standard.mean_.tolist(),scale=standard.scale_.tolist(),
        coefficients=classifier.coef_[0].tolist(),intercept=float(classifier.intercept_[0]),cuts=dict(zip(FAMILIES,cuts))))
    test = load('test')
    score_rows(test,head)
    baseline = aggregate(test,off)
    qualified = aggregate(test,cuts)
    all_routes = aggregate(test,(0.,)*len(FAMILIES))
    deltas = np.array([[outcome(r,cuts)['matched_tracks']-r['baseline']['matched_tracks'],
                        r['baseline']['truth_tracks']] for r in test])
    idx = rng.integers(0,len(test),(10000,len(test)))
    counts = deltas[idx].sum(1)
    probe.save_json(out/'summary.json',dict(training_candidates=len(xs),training_true=sum(ys),cuts=dict(zip(FAMILIES,cuts)),
        calibration=dict(baseline=incumbent,accepted=selection),test=dict(baseline=baseline,accepted=qualified,all_routes=all_routes),
        seed_efficiency_ci_pp=np.quantile(100*counts[:,0]/counts[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
