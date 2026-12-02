"""Try learned noise suppression only as an additive candidate source."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from pathlib import Path
import json

import numpy as np
import torch

import validate_learned_current_noise as previous
from compare_blended_edge_graphs import matched_ids


current=previous.current
learned=previous.learned
BASE=(0,0.,0.)


def collect(packet, ordinary, early, reliability, rescue, multi, circle):
    f,geo,d,truth=packet
    pairs,stereo,cells=(f[k] for k in ('pairs','stereo','cells'))
    probe=current.noise.base.probe
    p,q=ordinary
    def tracking(p,q):
        tracks,_=current.recover(pairs,p,q,geo,d,cells,rescue,.20)
        tracks,_=current.supplement(tracks,pairs,p,q,geo,d,cells,multi)
        tracks,_=current.grow(tracks,pairs,p,q,geo,d,cells,circle)
        return [t for t in tracks if t['coarse_3d']['seed_ready']]
    baseline=tracking(p,q)
    counts=probe.seeds(baseline,truth,stereo,cells)
    found=matched_ids(baseline,truth,stereo,cells)
    assert len(found)==counts['matched_tracks']
    row=dict(baseline=counts,found=sorted(found),pool=[])
    free=np.ones(len(cells),bool)
    for t in baseline:
        free[t['indices']]=False
    if (free&~stereo).sum()<5 or (free&stereo).sum()<2:
        return row
    weight=reliability[pairs].prod(0)
    open_edge=free[pairs].all(0)
    seen=set()
    for source,(a,b) in enumerate((early,ordinary)):
        for t in tracking(np.where(open_edge,a*weight,0.),np.where(open_edge,b*weight,0.)):
            idx=t['indices']
            signature=tuple(sorted(idx))
            if signature in seen or not free[idx].all():
                continue
            seen.add(signature)
            ss=t['confirmed_stereo_indices']
            h=t['coarse_3d']['hypotheses'][0]
            r=probe.coarse._geometry.distances(t['fit'],[h['z0'],h['pitch']],h['arc'],geo[ss])-d[ss]
            row['pool'].append(dict(indices=idx,source=source,stereo=int(len(np.unique(cells[ss]))),
                stereo_res=float(np.median(np.abs(r))),axial_res=t['rms'],
                match=next(iter(matched_ids([t],truth,stereo,cells)),None)))
    return row


def outcome(row,config):
    layers,sres,ares=config
    counts=Counter(row['baseline'])
    found=set(row['found'])
    used=set()
    for c in sorted(row['pool'],key=lambda t:(-t['stereo'],t['stereo_res'],t['axial_res'],t['source'])):
        if c['stereo']<layers or c['stereo_res']>sres or c['axial_res']>ares or not used.isdisjoint(c['indices']):
            continue
        used.update(c['indices'])
        counts['output_candidates']+=1
        tid=c['match']
        if tid is None:
            counts['fake_candidates']+=1
        elif tid in found:
            counts['clone_candidates']+=1
        else:
            found.add(tid)
            counts['matched_tracks']+=1
    return counts


def metrics(rows,config):
    total=Counter()
    for r in rows:
        total.update(outcome(r,config))
    return dict(counts=total,efficiency=total['matched_tracks']/total['truth_tracks'],
                fake_rate=total['fake_candidates']/total['output_candidates'])


def main():
    stress=current.noise
    base=stress.base
    probe=base.probe
    base.budget.make_worker()
    parent=probe.DATA_ROOT.parent/'joint_training'
    first=parent/'current_noisy_tracking_validation'
    old=parent/'learned_current_noise_suppression'
    out=parent/'additive_noisy_candidates'
    out.mkdir(exist_ok=True)
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    prior=load(old/'contract.json')
    intro=load(first/'contract.json')
    rng=np.random.default_rng(2026120323)
    plan={}
    for j,(name,splits) in enumerate(prior['plan'].items()):
        excluded=set(sum(splits.values(),[]))|set(intro['plan']['test'][name]+intro['plan']['calibration'][name])
        ids=rng.choice(sorted(set(range(1000*j,1000*(j+1)))-excluded),12,replace=False)
        plan[name]=dict(calibration=splits['test'],test=sorted(map(int,ids)))
    geometry=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geometry)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    frozen=old/'head.pth'
    calibration=old/'head_calibration.json'
    manifest=dict(plan=plan,source=probe.sha(old/'contract.json'),code=probe.sha(Path(__file__)),
                  multi=multi_hash,circle=circle_hash,head=probe.sha(frozen),thresholds=probe.sha(calibration))
    contract=out/'contract.json'
    if contract.exists():
        assert load(contract)==manifest
    else:
        probe.save_json(contract,manifest)
    geo=np.load(geometry)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector=learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(frozen,map_location=device,weights_only=True))
    cuts=np.asarray(load(calibration)['selected']['thresholds'])
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    pending={}
    completed=0
    def drain():
        nonlocal completed
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid,cal=pending.pop(job)
            row=job.result()
            if cal:
                assert row['baseline']==load(old/f'event_{eid:05d}.json')['results']['baseline']
            probe.save_json(out/f'event_{eid:05d}.json',row)
            completed+=1
            if completed%20==0:
                print('evaluated',completed,flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for name,splits in plan.items():
            todo=[i for i in splits['calibration']+splits['test'] if not (out/f'event_{i:05d}.json').exists()]
            completed+=len(splits['calibration'])+len(splits['test'])-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,frame,_=stress.observed_pair(raw)
                graph,d=learned.build(frame,geo)
                x=learned.observable_features(graph)
                prob=learned.predict(detector,x,device)
                cut=cuts[x[:,2].astype(int)]
                r=(1-learned.STRENGTH*np.clip((prob-cut)/np.maximum(1.-cut,1e-8),0.,1.)).astype(np.float32)
                half=graph.num_edges//2
                pairs=graph.edge_index[:,:half].numpy()
                assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).numpy())
                cells,stereo,truth=(v.numpy() for v in (graph.cell_id,graph.stereo,graph.truth))
                packet=(dict(pairs=pairs,cells=cells,stereo=stereo),geo[cells],d,truth)
                graph=graph.to(device)
                ordinary=tuple(learned.score(m,graph,device) for m in models)
                early=tuple(learned.score(m,graph,device,torch.as_tensor(r,device=device)) for m in models)
                pending[pool.submit(collect,packet,ordinary,early,r,rescue,multi,circle)]=eid,eid in splits['calibration']
                if len(pending)>=9:
                    drain()
        while pending:
            drain()
    def read(key):
        return [load(out/f'event_{i:05d}.json') for s in plan.values() for i in s[key]]
    cal=read('calibration')
    baseline=metrics(cal,BASE)
    feasible=[]
    for config in (BASE,*product((2,3,4,5),(.08,.15,.3,.6,1.5),(.25,.5,1.5))):
        stat=metrics(cal,config)
        if stat['fake_rate']<=baseline['fake_rate']+.0005 and stat['counts'].get('clone_candidates',0)<=baseline['counts'].get('clone_candidates',0):
            feasible.append((config,stat))
    chosen,stat=max(feasible,key=lambda v:(v[1]['efficiency'],-v[1]['fake_rate']))
    test=read('test')
    all_config=(0,100.,100.)
    pool=Counter()
    for row in test:
        pool['fake_candidates']+=sum(t['match'] is None for t in row['pool'])
        pool['new_truth']+=len({t['match'] for t in row['pool'] if t['match'] is not None}-set(row['found']))
    probe.save_json(out/'summary.json',dict(chosen=chosen,
        calibration=dict(events=len(cal),baseline=baseline,selected=stat),
        test=dict(events=len(test),baseline=metrics(test,BASE),selected=metrics(test,chosen),
                  unconstrained=metrics(test,all_config),pool=pool)))


if __name__=='__main__':
    main()
