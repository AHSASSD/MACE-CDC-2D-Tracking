"""Replicate the frozen stereo-join gate on a fresh G: sample."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch

from train_stereo_join_gate import features, outcome, total
from validate_stereo_guided_joins import (base, evaluate, fake, integer_ids, load_settings,
                                        observed, read_events)


SEED = 2026121518


def evaluate_frozen(ordinary,auxiliary,head,gate):
    start = perf_counter()
    row = evaluate(ordinary,auxiliary,head)
    center,scale,weights = (np.asarray(gate[k]) for k in ('center','scale','weights'))
    for route in row['routes'].values():
        for t in route:
            t['score'] = float(expit(((features(t)-center)/scale)@weights + gate['intercept']))
    row['wall_seconds'] = perf_counter()-start
    return row


def main():
    probe=base.probe
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    source=root/'stereo_guided_joins_20261214'
    gate_path=source/'candidate_gate'/'selection.json'
    out=root/'stereo_join_replication_20261215'
    out.mkdir(exist_ok=True)

    def load(p):
        return json.loads(p.read_text(encoding='utf8'))

    gate=load(gate_path)
    prior=load(source/'contract.json')
    assert gate['source']==probe.sha(source/'contract.json')
    assert prior['code']==probe.sha(Path(evaluate.__code__.co_filename))
    assert gate['cut']<1 and gate['training_events']==250
    covered=set()
    for path in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if path.parent!=out:
            covered.update(integer_ids(load(path)))
    rng=np.random.default_rng(SEED)
    plan={}
    for j,name in enumerate(prior['plan']['test']):
        available=np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(covered))
        plan[name]=sorted(rng.choice(available,60,replace=False).tolist())
    ids=sum(plan.values(),[])
    assert len(set(ids))==600 and not set(ids)&covered
    geometry_path=probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,settings=load_settings(probe.WITH_D,geometry_path)
    spec=dict(plan=plan,code=probe.sha(Path(__file__)),gate=probe.sha(gate_path),source=probe.sha(source/'contract.json'),
              geometry=probe.sha(geometry_path),weights=[settings[k] for k in ('weight_sha256','auxiliary_weight_sha256')])
    manifest=out/'contract.json'
    if manifest.exists():
        assert load(manifest)==spec
    else:
        probe.save_json(manifest,spec)
    geo=np.load(geometry_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    pending={}
    n=0

    def drain():
        nonlocal n
        ready,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in ready:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',job.result())
            n+=1
            if n%75==0:
                print('replication',n,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        for name,events in plan.items():
            todo=[eid for eid in events if not (out/f'event_{eid:05d}.json').exists()]
            n+=len(events)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=observed(raw)
                packets=[base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate_frozen,*packets,head,gate)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
    rows=[load(out/f'event_{eid:05d}.json') for eid in ids]
    draws=rng.integers(0,len(rows),(10000,len(rows)))
    baseline=total(rows,2.)
    routes={}
    for route in ('axial','stereo'):
        same=[dict(r,routes={'stereo':r['routes'][route]}) for r in rows]
        stats=total(same,gate['cut'])
        diffs=np.asarray([[outcome(r,gate['cut'])['matched_tracks']-r['baseline']['matched_tracks'],
                          r['baseline']['truth_tracks']] for r in same])
        sampled=diffs[draws].sum(1)
        routes[route]=dict(stats,efficiency=stats['matched_tracks']/stats['truth_tracks'],fake_rate=fake(stats),
            delta_ci_pp=np.quantile(100*sampled[:,0]/sampled[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(events=len(rows),threshold=gate['cut'], baseline=baseline,
        baseline_fake_rate=fake(baseline), routes=routes,
        fits={r:sum(row['work'].get(r,0) for row in rows) for r in routes},
        seconds_both_routes_and_baseline=sum(row['wall_seconds'] for row in rows)))


if __name__=='__main__':
    main()
