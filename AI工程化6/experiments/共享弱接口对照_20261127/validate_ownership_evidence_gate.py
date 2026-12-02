"""Validate two frozen fail-closed stereo-geometry gates for ownership repair."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from validate_ownership_geometry_guard import OFF, evaluate, holdout_support, repair


SEED = 2026121917
OLD_P75 = 2.0
NEW_P75 = .75


def collect(first, second, head, multi, quality, gate, score_cut):
    f, geo, d, _ = first
    data = evaluate(first,second,head,multi,quality,gate,score_cut)
    for c in data['competition']:
        h = c.get('independent')
        if not h or h['p75'] <= OLD_P75:
            continue
        for t in c['candidates']:
            t['independent'] = holdout_support(t['indices'],geo,d,f['cells'],f['stereo'])
    return data


def restrict(row, confirm_new):
    selected = []
    for c in row['competition']:
        old = c.get('independent')
        if not old or old['p75'] <= OLD_P75:
            continue
        pool = c['candidates']
        if confirm_new:
            pool = [t for t in pool if t.get('independent') and t['independent']['p75'] <= NEW_P75]
        if pool:
            selected.append(dict(c,candidates=pool))
    return dict(row,competition=selected)


def main():
    probe = repair.base.probe
    repair.base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    before = root/'ownership_repair_replication_20261217'
    previous = root/'ownership_geometry_guard_20261218'
    out = root/'ownership_evidence_gate_20261219'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    spec = load(before/'contract.json')
    ref = load(previous/'contract.json')
    gate_path = root/'ownership_repair_20261216'/'paired_gate'/'selection.json'
    quality_path = root/'local_recompetition_20261208'/'model.json'
    gate = load(gate_path)
    quality = load(quality_path)
    assert probe.sha(gate_path) == spec['freeze'] and probe.sha(quality_path) == spec['quality']
    assert ref['source'] == probe.sha(before/'contract.json') and ref['cut'] == spec['fast']
    seen = set()
    for path in [*root.glob('*/contract.json'),repair.base.OUT/'contract.json']:
        if path.parent!=out:
            seen.update(repair.integer_ids(load(path)))
    rng = np.random.default_rng(SEED)
    plan = {}
    for j,name in enumerate(ref['plan']):
        available = np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan[name] = sorted(rng.choice(available,50,replace=False).tolist())
    ids = sum(plan.values(),[])
    assert len(set(ids)) == 500 and not set(ids)&seen
    geom = probe.DATA_ROOT/'wire_geometry.npy'
    auxiliary,head,_ = repair.load_settings(probe.WITH_D,geom)
    multi,multi_hash = repair.load_gate()
    assert multi_hash == spec['multi']
    cut = spec['fast']
    contract = dict(plan=plan,code=probe.sha(Path(__file__)),source=probe.sha(previous/'contract.json'),
                    quality=spec['quality'],gate=spec['freeze'],multi=multi_hash,cut=cut,
                    old_p75_mm=OLD_P75,new_p75_mm=NEW_P75)
    manifest = out/'contract.json'
    if manifest.exists():
        assert contract==load(manifest)
    else:
        probe.save_json(manifest,contract)
    geo = np.load(geom)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device)
              for w in (probe.WITH_D,auxiliary)]
    pending = {}
    count = 0

    def drain():
        nonlocal count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for job in ready:
            eid = pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',job.result())
            count += 1
            if count%50==0:
                print('verified',count,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=repair.base.budget.make_worker) as pool:
        for name,events in plan.items():
            todo = [eid for eid in events if not (out/f'event_{eid:05d}.json').exists()]
            count += len(events)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(repair.read_events(repair.base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = repair.observed(raw)
                packets = [repair.base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(collect,*packets,head,multi,quality,gate,cut[1])] = eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()

    rows = [load(out/f'event_{eid:05d}.json') for eid in ids]
    draws = rng.integers(0,len(rows),(10000,len(rows)))
    baseline,_ = repair.aggregate(rows,OFF)
    result = {}
    samples = (('standard',rows),('old_inconsistent',[restrict(r,False) for r in rows]),
               ('both_evidence',[restrict(r,True) for r in rows]))
    for name,sample in samples:
        counts,actions = repair.aggregate(sample,cut)
        delta = np.asarray([[repair.outcome(r,*cut)[0]['matched_tracks']-r['baseline']['matched_tracks'],
                             r['baseline']['truth_tracks']] for r in sample])
        b = delta[draws].sum(1)
        result[name] = dict(counts=counts,changes=actions,efficiency=counts['matched_tracks']/counts['truth_tracks'],
            fake_rate=repair.fake(counts),ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(events=len(rows),baseline=baseline,policies=result,
        candidates_with_old_fail=sum(bool(c.get('independent') and c['independent']['p75']>OLD_P75)
            for r in rows for c in r['competition'])))


if __name__=='__main__':
    main()
