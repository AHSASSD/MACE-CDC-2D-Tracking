"""Evaluate learned hit reliability against current full noisy tracking."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import json

import numpy as np
import torch

import evaluate_learned_noise_gate as learned
import validate_current_noisy_tracking as current


def decode(packet, ordinary, early, reliability, rescue, multi, circle):
    graph, geo, drift, truth = packet
    pairs, cells, stereo = (graph[k] for k in ('pairs','cells','stereo'))
    edge_weight = reliability[pairs].prod(0)
    result = {}
    for name,(p,q) in zip(('baseline','post','pre','pre_and_post'),
                 (ordinary,tuple(x*edge_weight for x in ordinary),early,tuple(x*edge_weight for x in early))):
        tracks,_=current.recover(pairs,p,q,geo,drift,cells,rescue,.20)
        tracks,_=current.supplement(tracks,pairs,p,q,geo,drift,cells,multi)
        tracks,_=current.grow(tracks,pairs,p,q,geo,drift,cells,circle)
        result[name]=current.noise.base.probe.seeds(tracks,truth,stereo,cells)
    return result


def main():
    stress=current.noise
    base=stress.base
    probe=base.probe
    base.budget.make_worker()
    parent=probe.DATA_ROOT.parent/'joint_training'
    old=parent/'current_noisy_tracking_validation'
    source=json.loads((old/'contract.json').read_text(encoding='utf8'))
    out=parent/'learned_current_noise_suppression'
    out.mkdir(exist_ok=True)
    rng=np.random.default_rng(2026120322)
    plan={}
    for j,(name,prior) in enumerate(source['plan']['test'].items()):
        excluded=set(prior)|set(source['plan']['calibration'][name])
        ids=rng.choice(sorted(set(range(1000*j,1000*(j+1)))-excluded),29,replace=False)
        plan[name]={key:sorted(map(int,ids[s])) for key,s in
                    [('train',slice(0,15)),('calibration',slice(15,21)),('test',slice(21,29))]}
    geom=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geom)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    manifest=dict(plan=plan,source=probe.sha(old/'contract.json'),code=probe.sha(Path(__file__)),
                  multi=multi_hash,circle=circle_hash,geometry=probe.sha(geom))
    contract=out/'contract.json'
    if contract.exists():
        assert json.loads(contract.read_text(encoding='utf8'))==manifest
    else:
        probe.save_json(contract,manifest)
    geo=np.load(geom)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head_file=out/'head.pth'
    cal_file=out/'head_calibration.json'
    if head_file.exists() and cal_file.exists():
        detector=learned.classifier().to(device).eval()
        detector.load_state_dict(torch.load(head_file,map_location=device,weights_only=True))
        fit_report=json.loads(cal_file.read_text(encoding='utf8'))
    else:
        items={key:[] for key in ('train','calibration')}
        for name,splits in plan.items():
            file=stress.ROOT/name
            rows=stress.read_events(file,splits['train']+splits['calibration'])
            for key in items:
                for eid in splits[key]:
                    _,frame,_=stress.observed_pair(rows[eid])
                    g,_=learned.build(frame,geo)
                    items[key].append((learned.observable_features(g),g.truth.numpy()<0))
            print('features',name,flush=True)
        arrays=[tuple(np.concatenate(v) for v in zip(*rows)) for rows in items.values()]
        detector,fit_report=learned.fit(*arrays,device)
        torch.save(detector.state_dict(),head_file)
        probe.save_json(cal_file,fit_report)
    cuts=np.asarray(fit_report['selected']['thresholds'])
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    pending={}
    finished=0

    def drain():
        nonlocal finished
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid,flags=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',dict(results=job.result(),flags=flags))
            finished+=1
            if finished%10==0:
                print('tracking eval',finished,flush=True)

    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for name,splits in plan.items():
            todo=[i for i in splits['calibration']+splits['test'] if not (out/f'event_{i:05d}.json').exists()]
            finished+=len(splits['calibration'])+len(splits['test'])-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,frame,_=stress.observed_pair(raw)
                graph,d=learned.build(frame,geo)
                x=learned.observable_features(graph)
                prob=learned.predict(detector,x,device)
                cut=cuts[x[:,2].astype(int)]
                severity=np.clip((prob-cut)/np.maximum(1.-cut,1e-8),0.,1.)
                rel=(1-learned.STRENGTH*severity).astype(np.float32)
                half=graph.num_edges//2
                pairs=graph.edge_index[:,:half].numpy()
                assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).numpy())
                cells,stereo,truth=(v.numpy() for v in (graph.cell_id,graph.stereo,graph.truth))
                flags=dict(signal=int((truth>=0).sum()),noise=int((truth<0).sum()),
                           suppressed_signal=int(((severity>0)&(truth>=0)).sum()),
                           suppressed_noise=int(((severity>0)&(truth<0)).sum()))
                packet=(dict(pairs=pairs,cells=cells,stereo=stereo),geo[cells],d,truth)
                graph=graph.to(device)
                ordinary=tuple(learned.score(m,graph,device) for m in models)
                early=tuple(learned.score(m,graph,device,torch.as_tensor(rel,device=device)) for m in models)
                pending[pool.submit(decode,packet,ordinary,early,rel,rescue,multi,circle)]=eid,flags
                if len(pending)>=9:
                    drain()
        while pending:
            drain()
    def read(key):
        return [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf8')) for s in plan.values() for i in s[key]]
    cal=current.metrics(read('calibration'))
    baseline=cal['baseline']
    options=[k for k,v in cal.items() if v['fake_rate']<=baseline['fake_rate']
             and v['counts'].get('clone_candidates',0)<=baseline['counts'].get('clone_candidates',0)]
    chosen=max(options,key=lambda n:(cal[n]['efficiency'],-cal[n]['fake_rate']))
    test=read('test')
    flags=Counter()
    for row in test:
        flags.update(row['flags'])
    draws=rng.integers(0,len(test),(10000,len(test)))
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    a,b=(np.asarray([[r['results'][n].get(k,0) for k in fields] for r in test])[draws].sum(1)
         for n in (chosen,'baseline'))
    delta=a[:,[0,2]]/a[:,[1,3]]-b[:,[0,2]]/b[:,[1,3]]
    probe.save_json(out/'summary.json',dict(chosen=chosen,calibration=cal,test=current.metrics(test),
        test_events=len(test),hit_flags=flags,chosen_ci_pp=np.quantile(100*delta,[.025,.975],axis=0).tolist()))


if __name__=='__main__':
    main()
