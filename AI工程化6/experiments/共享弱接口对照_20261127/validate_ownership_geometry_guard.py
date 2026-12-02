"""Veto local replacement when held-out stereo measurements support its incumbent."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from replicate_ownership_pair_gate import OFF, score
import validate_ownership_repair as repair


SEED = 2026121817


def holdout_support(indices, geo, drift, cells, stereo):
    aa = np.asarray([i for i in indices if not stereo[i]],int)
    ss = np.asarray([i for i in indices if stereo[i]],int)
    if len(aa)<5 or len(ss)<6:
        return None
    radial = np.linalg.norm(geo[ss,:2],axis=1)
    ordered = ss[np.argsort(radial,kind='stable')]
    _, first = np.unique(cells[ordered],return_index=True)
    ordered = ordered[np.sort(first)]
    if len(ordered)<6:
        return None
    from torch_geometric.data import Data
    probe = repair.base.probe
    # The fit sees axial measurements only. Stereo folds are ranked on
    # training measurements alone before looking at withheld residuals.
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(drift),edge_index=torch.empty((2,0),dtype=torch.long),num_nodes=len(cells))
    circle = probe.fit_path(data,aa.tolist(),np.empty(0),probe.CONFIG)
    if not circle:
        return None
    circle = circle['fit']
    arc = probe.coarse.axial_arc(circle,geo[aa,:2])
    errors=[]
    for parity in (0,1):
        training=ordered[parity::2]
        validation=ordered[1-parity::2]
        hypotheses,_ = probe.coarse.longitudinal_hypotheses(circle,arc,geo[training],drift[training],
                            cells[training],np.ones(len(training)),refine=False,axial_geo=geo[aa])
        if not hypotheses:
            return None
        h = hypotheses[0]
        residual=probe.coarse._geometry.distances(circle,[h['z0'],h['pitch']],arc,geo[validation])-drift[validation]
        errors.extend(np.abs(residual).tolist())
    return dict(wires=len(ordered),median=float(np.median(errors)),p75=float(np.quantile(errors,.75)),
                agreement=float((np.asarray(errors)<=.75).mean()))


def annotate(row, geo, drift, cells, stereo, gate, cut):
    row=score(row,gate,True)
    for contest in row['competition']:
        contest['candidates']=[t for t in contest['candidates'] if t['probability']>=cut]
        if not contest['candidates']:
            continue
        old_class=row['incumbents'][contest['index']]
        contest['independent']=holdout_support(old_class['indices'],geo,drift,cells,stereo)
    return row


def restrict(row, threshold):
    max_p75, min_wires = threshold
    def protected(c):
        h=c.get('independent')
        return h and h['p75']<=max_p75 and h['wires']>=min_wires
    return dict(row,competition=[c for c in row['competition'] if not protected(c)])


def calibrate(rows, cut):
    before,_=repair.aggregate(rows,OFF)
    options=[(-1.,0),*[(r,n) for r in (.30,.50,.75,1.00,1.50,2.50) for n in (6,8)]]
    feasible=[]
    for protection in options:
        counts,activity=repair.aggregate([restrict(row,protection) for row in rows],cut)
        if (counts['fake_candidates']<=before['fake_candidates'] and
            counts['clone_candidates']<=before['clone_candidates'] and not activity['lost']):
            feasible.append((protection,counts,activity))
    if not feasible:
        return None,before,Counter()
    return max(feasible,key=lambda v:(v[1]['matched_tracks'],-v[1]['fake_candidates'],v[0]))


def evaluate(first,second,head,multi,quality,gate,score_cut):
    f,geo,d,_=first
    row=repair.collect(first,second,head,multi,quality)
    return annotate(row,geo,d,f['cells'],f['stereo'],gate,score_cut)


def main():
    probe=repair.base.probe
    repair.base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    before=root/'ownership_repair_replication_20261217'
    earlier=root/'ownership_repair_20261216'
    out=root/'ownership_geometry_guard_20261218'
    out.mkdir(exist_ok=True)

    def load(p):
        return json.loads(p.read_text(encoding='utf8'))

    old=load(before/'contract.json')
    gate_path=earlier/'paired_gate'/'selection.json'
    quality_path=root/'local_recompetition_20261208'/'model.json'
    gate,quality=load(gate_path),load(quality_path)
    assert probe.sha(gate_path)==old['freeze'] and probe.sha(quality_path)==old['quality']
    cut=old['fast']
    seen=set()
    for p in [*root.glob('*/contract.json'),repair.base.OUT/'contract.json']:
        if p.parent!=out:
            seen.update(repair.integer_ids(load(p)))
    rng=np.random.default_rng(SEED)
    plan={}
    for j,name in enumerate(old['plan']):
        avail=np.setdiff1d(np.arange(j*1000,(j+1)*1000),list(seen))
        plan[name]=sorted(rng.choice(avail,40,replace=False).tolist())
    assert len(set(sum(plan.values(),[])))==400
    geom=probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,_=repair.load_settings(probe.WITH_D,geom)
    multi,multi_hash=repair.load_gate()
    assert multi_hash==old['multi']
    spec=dict(plan=plan,source=probe.sha(before/'contract.json'),gate=old['freeze'],
              code=probe.sha(Path(__file__)),cut=cut)
    manifest=out/'contract.json'
    if manifest.exists():
        assert load(manifest)==spec
    else:
        probe.save_json(manifest,spec)
    geo=np.load(geom)
    stereo=np.linalg.norm(geo[:,2:4],axis=1)>1e-9
    cal=[]
    for name,ids in old['plan'].items():
        candidates=[]
        for eid in ids:
            row=load(before/f'event_{eid:05d}.json')
            if any(t['probability']>=cut[1] for c in score(row,gate,True)['competition'] for t in c['candidates']):
                candidates.append(eid)
            else:
                cal.append(dict(row,competition=[]))
        if not candidates:
            continue
        for eid,raw in repair.read_events(repair.base.ROOT/'smeared'/name,candidates).items():
            frame,_,_=repair.observed(raw)
            cells=frame.CellID.to_numpy()
            row=annotate(load(before/f'event_{eid:05d}.json'),geo[cells],frame.d.to_numpy(),cells,stereo[cells],gate,cut[1])
            probe.save_json(out/f'development_{eid:05d}.json',row)
            cal.append(row)
    assert len(cal)==500
    prior=load(before/'summary.json')['choices']['multi_only']['counts']
    assert repair.aggregate(cal,cut)[0]==prior
    guard,counts,activity=calibrate(cal,cut)
    selection=dict(guard=guard,calibration=counts,changes=activity)
    probe.save_json(out/'selection.json',selection)
    print('geometry protection',selection,flush=True)

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    pending={}
    done_count=0

    def drain():
        nonlocal done_count
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',job.result())
            done_count+=1
            if done_count%50==0:
                print('held-out',done_count,flush=True)

    with ProcessPoolExecutor(max_workers=7,initializer=repair.base.budget.make_worker) as pool:
        for name,events in plan.items():
            todo=[eid for eid in events if not (out/f'event_{eid:05d}.json').exists()]
            done_count+=len(events)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(repair.read_events(repair.base.ROOT/'smeared'/name,todo).items()):
                frame,_,_=repair.observed(raw)
                packets=[repair.base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,*packets,head,multi,quality,gate,cut[1])]=eid
                if len(pending)>=10:
                    drain()
        while pending:
            drain()
    test=[load(out/f'event_{eid:05d}.json') for eid in sum(plan.values(),[])]
    baseline,_=repair.aggregate(test,OFF)
    plain,plain_change=repair.aggregate(test,cut)
    use=[restrict(row,guard) for row in test] if guard else test
    chosen,chosen_change=repair.aggregate(use,cut if guard else OFF)
    delta=np.asarray([[repair.outcome(r,*(cut if guard else OFF))[0]['matched_tracks']-r['baseline']['matched_tracks'],
                       r['baseline']['truth_tracks']] for r in use])
    draws=rng.integers(0,len(test),(10000,len(test)))
    b=delta[draws].sum(1)
    probe.save_json(out/'summary.json',dict(events=len(test),selection=selection,baseline=baseline,
        standard=plain,standard_changes=plain_change,protected=chosen,protected_changes=chosen_change,
        ci_pp=np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist()))


if __name__=='__main__':
    main()
