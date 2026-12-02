"""Test local seed replacement after the validated multi-fragment pipeline."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from calibrate_recovery_candidates import fake
from compare_blended_edge_graphs import base, observed, read_events, reconstruct
from multifragment_recovery import load_gate, supplement
from replicate_weak_edge_boost import integer_ids
from train_stereo_join_gate import outcome as replication_outcome
from validate_local_recompetition import infer_score, outcome, summarize_records, track_record
from validated_recovery import load_settings, recover


SEED = 2026121618
DISABLED = (-1.,2.,2.)


def collect(original, shared, rescue_head, multi_gate, quality_head):
    f, geo, d, truth = original
    pairs,p,stereo,cells = (f[k] for k in ('pairs','p','stereo','cells'))
    q = shared[0]['p']
    assert np.array_equal(pairs,shared[0]['pairs'])
    probe=base.probe
    current,_=recover(pairs,p,q,geo,d,cells,rescue_head,.20)
    current,_=supplement(current,pairs,p,q,geo,d,cells,multi_gate)
    stable=[t for t in current if t['coarse_3d']['seed_ready']]
    baseline=probe.seeds(stable,truth,stereo,cells)
    matrix=np.zeros((len(cells),len(cells)),np.float32)
    matrix[tuple(pairs)]=p
    matrix[tuple(pairs[::-1])]=p
    rec=[track_record(t,stable[:i]+stable[i+1:],f,geo,d,truth,matrix) for i,t in enumerate(stable)]
    assert summarize_records(rec,baseline['truth_tracks'])==Counter(baseline)
    scores=np.asarray([infer_score(t,quality_head) for t in rec])
    row=dict(baseline=baseline,incumbents=rec,competition=[],tried=0,seconds=0.)
    started=perf_counter()
    for index in np.argsort(scores,kind='stable')[:2]:
        old_score=float(scores[index])
        if old_score>.75:
            break
        row['tried']+=1
        old=stable[index]
        others=stable[:index]+stable[index+1:]
        released=set(old['indices'])
        aa=set(i for i in released if not stereo[i])
        taken=np.zeros(len(cells),bool)
        for t in others:
            taken[t['indices']]=True
        mix=np.where(taken[pairs].any(0),0.,.55*p+.45*q)
        axial_row=dict(old,indices=sorted(aa),stereo_indices=[])
        joint,_=probe.attach_stereo([axial_row],geo,d,cells,pairs,mix,probe.DEFAULT_CONFIG)
        proposals=probe.coarse.propose(joint,geo,d,cells,pairs,mix,refine=False)
        repaired,_=probe.coarse.select(joint,proposals,geo,cells,'guarded_loose')
        grown=reconstruct(f,geo,d,mix)
        multi,_=supplement(others,pairs,p,q,geo,d,cells,dict(multi_gate,cut=0.),focus_axial=aa)
        options={}
        for source, tracks in (('refit_stereo',repaired),('edge_regrouping',grown),('multifragment',multi[len(others):])):
            for t in tracks:
                ids=frozenset(t['indices'])
                if (not t['coarse_3d']['seed_ready'] or ids==released or
                    len(ids&released)<2 or taken[t['indices']].any()):
                    continue
                id_key=tuple(sorted(ids))
                if id_key in options:
                    options[id_key]['sources'].append(source)
                    continue
                item=track_record(t,others,f,geo,d,truth,matrix)
                item['probability']=infer_score(item,quality_head)
                item['sources']=[source]
                options[id_key]=item
        if options:
            row['competition'].append(dict(index=int(index),old_probability=old_score,candidates=list(options.values())))
    row['seconds']=perf_counter()-started
    return row


def aggregate(rows,cut):
    scores,activity=Counter(),Counter()
    for row in rows:
        r,a=outcome(row,*cut)
        scores.update(r)
        activity.update(a)
    return scores,activity


def coverage(rows):
    totals=Counter()
    for row in rows:
        matched={t['match'] for t in row['incumbents'] if t['match'] is not None}
        found=Counter()
        for c in row['competition']:
            owner=row['incumbents'][c['index']]['match']
            for q in c['candidates']:
                tid=q['match']
                if tid is not None and tid not in matched:
                    found[tid] |= (1 if owner is None else 2)
        totals.update(new_possible=len(found), replacing_fake=sum(bool(v&1) for v in found.values()),
                     releases_tried=row['tried'])
    return totals


def main():
    probe=base.probe
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    previous=root/'stereo_join_replication_20261215'
    output=root/'ownership_repair_20261216'
    output.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf8'))

    ref=load(previous/'contract.json')
    model_path=root/'local_recompetition_20261208'/'model.json'
    quality=load(model_path)
    gate,gate_hash=load_gate()
    seen=set()
    for path in [*root.glob('*/contract.json'),base.OUT/'contract.json']:
        if path.parent!=output:
            seen.update(integer_ids(load(path)))
    rng=np.random.default_rng(SEED)
    plan={'calibration':{},'test':{}}
    for j,(name, eids) in enumerate(ref['plan'].items()):
        plan['calibration'][name]=sorted(rng.choice(eids,30,replace=False).tolist())
        remaining=np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan['test'][name]=sorted(rng.choice(remaining,35,replace=False).tolist())
    assert len(set(sum(plan['test'].values(),[])))==350 and not set(sum(plan['test'].values(),[]))&seen
    geometry=probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,base_settings=load_settings(probe.WITH_D,geometry)
    spec=dict(plan=plan,code=probe.sha(Path(__file__)),replicated=probe.sha(previous/'contract.json'),
              quality=probe.sha(model_path),gate=gate_hash,head=base_settings['confidence_sha256'])
    manifest=output/'contract.json'
    if manifest.exists():
        assert load(manifest)==spec
    else:
        probe.save_json(manifest,spec)
    geo=np.load(geometry)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]

    def run(pool,split):
        pending={}
        done=0

        def drain():
            nonlocal done
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for task in ready:
                eid=pending.pop(task)
                row=task.result()
                if split=='calibration':
                    before=load(previous/f'event_{eid:05d}.json')
                    expected=replication_outcome(dict(before,routes={'stereo':before['routes']['axial']}),gate['cut'])
                    assert Counter(row['baseline'])==expected
                probe.save_json(output/f'event_{eid:05d}.json',row)
                done+=1
                if done%50==0:
                    print(split,done,flush=True)

        for name,eids in plan[split].items():
            todo=[eid for eid in eids if not (output/f'event_{eid:05d}.json').exists()]
            done+=len(eids)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=observed(raw)
                packets=[base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(collect,*packets,head,gate,quality)]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
        return [load(output/f'event_{eid:05d}.json') for eid in sum(plan[split].values(),[])]

    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        cal=run(pool,'calibration')
        before,_=aggregate(cal,DISABLED)
        viable=[]
        for cut in (DISABLED,*product((.25,.40,.55,.75),(.45,.55,.65,.75),(.15,.25,.35))):
            stat,change=aggregate(cal,cut)
            if fake(stat)<=fake(before) and stat['clone_candidates']<=before['clone_candidates'] and not change['lost']:
                viable.append((cut,stat,change))
        cut,stat,change=max(viable,key=lambda x:(x[1]['matched_tracks'],-x[1]['fake_candidates'],-x[2]['replacements'],x[0]))
        probe.save_json(output/'selection.json',dict(cut=cut,baseline=before,selected=stat,changes=change,coverage=coverage(cal)))
        print('chosen',cut,change,coverage(cal),flush=True)
        test=run(pool,'test')
    base_counts,_=aggregate(test,DISABLED)
    counts,changes=aggregate(test,cut)
    delta=np.asarray([[outcome(row,*cut)[0]['matched_tracks']-row['baseline']['matched_tracks'],
                       row['baseline']['truth_tracks']] for row in test])
    samples=delta[rng.integers(0,len(test),(10000,len(test)))].sum(1)
    probe.save_json(output/'summary.json',dict(events=len(test),cut=cut, baseline=base_counts,selected=counts,
        changes=changes,coverage=coverage(test),added_time_median=float(np.median([r['seconds'] for r in test])),
        delta_ci_pp=np.quantile(100*samples[:,0]/samples[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
