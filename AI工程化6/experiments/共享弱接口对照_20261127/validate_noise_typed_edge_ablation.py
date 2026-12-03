"""Isolate how noise-trained edge scores affect axial and stereo reconstruction."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import torch

import validate_noise_augmented_edge_head as trained
from compare_blended_edge_graphs import matched_ids


current=trained.current
learned=trained.learned
SEED=2026120328


def evaluate(packet,p,tuned,q,early,aux_early,rel,rescue,multi,circle):
    f,geo,d,truth=packet
    pairs,cells,stereo=(f[k] for k in ('pairs','cells','stereo'))
    ss=stereo[pairs].any(0)
    shift=.5*(tuned-p)
    reliable=(rel[pairs]>.98).all(0)
    # The small primary boost affects only weak stereo edges with no strong noise flag.
    boost=np.where(ss&reliable&(p<.8)&(shift>0),shift,0.)
    profiles={
        'baseline':(p,q),
        'all_mix':(p+shift,q),
        'axial_mix':(p+np.where(ss,0.,shift),q),
        'stereo_mix':(p+np.where(ss,shift,0.),q),
        'early':(early,aux_early),
        'early_stereo_boost':(np.clip(early+boost,0.,1.),aux_early),
    }
    probe=current.noise.base.probe
    output={}
    original=None
    for name,(ordinary,auxiliary) in profiles.items():
        tracks,_=current.recover(pairs,ordinary,auxiliary,geo,d,cells,rescue,.20)
        tracks,_=current.supplement(tracks,pairs,ordinary,auxiliary,geo,d,cells,multi)
        tracks,_=current.grow(tracks,pairs,ordinary,auxiliary,geo,d,cells,circle)
        count=probe.seeds(tracks,truth,stereo,cells)
        found=matched_ids(tracks,truth,stereo,cells)
        assert len(found)==count['matched_tracks']
        if original is None:
            original=found
        output[name]=dict(counts=count,gained=len(found-original),lost=len(original-found))
    return output


def metrics(rows):
    adapted=[dict(results={k:v['counts'] for k,v in r['profiles'].items()}) for r in rows]
    report=current.metrics(adapted)
    for k,val in report.items():
        val.update({x:sum(r['profiles'][k][x] for r in rows) for x in ('gained','lost')})
    return report


def main():
    stress=current.noise
    base=stress.base
    probe=base.probe
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training'
    source=root/'noise_augmented_edge_head'
    previous=root/'learned_current_noise_suppression'
    out=root/'noise_typed_edge_ablation'
    out.mkdir(exist_ok=True)
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    manifest=load(source/'contract.json')
    ref=load(source/'summary.json')
    model_path=source/'head.pth'
    noise_path=previous/'head.pth'
    assert probe.sha(model_path)==ref['head_sha256']
    rng=np.random.default_rng(SEED)
    all_prior=['learned_current_noise_suppression','additive_noisy_candidates','noise_seed_consensus',
               'paired_noise_edge_calibration','paired_local_stereo_recovery','noise_augmented_edge_head']
    seen={label:load(root/label/'contract.json')['plan'] for label in all_prior}
    base_plan=load(root/'current_noisy_tracking_validation'/'contract.json')['plan']
    plan={}
    for j,(name,fold) in enumerate(manifest['plan'].items()):
        excluded={i for spec in seen.values() for ids in spec[name].values() for i in ids}
        for groups in base_plan.values():
            excluded.update(groups[name])
        ids=sorted(map(int,rng.choice(sorted(set(range(1000*j,1000*(j+1)))-excluded),11,replace=False)))
        plan[name]=dict(calibration=fold['calibration'],test=ids)
    geo_path=probe.DATA_ROOT/'wire_geometry.npy'
    aux,rescue,_=current.load_settings(probe.WITH_D,geo_path)
    multi,multi_hash=current.load_gate()
    circle,circle_hash=current.load_profile()
    assert manifest['weights']==[probe.sha(p) for p in (probe.WITH_D,aux)] and manifest['geometry']==probe.sha(geo_path)
    contract=dict(plan=plan,code=probe.sha(Path(__file__)),previous=probe.sha(source/'contract.json'),
                  tuned=probe.sha(model_path),noise_detector=probe.sha(noise_path),multi=multi_hash,circle=circle_hash)
    path=out/'contract.json'
    if path.exists():
        assert load(path)==contract
    else:
        probe.save_json(path,contract)
    geo=np.load(geo_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    primary,secondary=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in (probe.WITH_D,aux)]
    head=deepcopy(primary.edge_classifier).eval()
    head.load_state_dict(torch.load(model_path,map_location=device,weights_only=True))
    noise_head=learned.classifier().to(device).eval()
    noise_head.load_state_dict(torch.load(noise_path,map_location=device,weights_only=True))
    cuts=np.asarray(load(previous/'head_calibration.json')['selected']['thresholds'])
    pending={}
    done_count=0
    def drain():
        nonlocal done_count
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in done:
            eid,is_cal=pending.pop(job)
            result=job.result()
            if is_cal:
                expected=load(source/f'event_{eid:05d}.json')['results']
                assert result['baseline']['counts']==expected['0.0']
                assert result['all_mix']['counts']==expected['0.5']
            probe.save_json(out/f'event_{eid:05d}.json',dict(profiles=result))
            done_count+=1
            if done_count%20==0: print('evaluated',done_count,flush=True)
    with ProcessPoolExecutor(max_workers=7,initializer=base.budget.make_worker) as pool:
        for name,fold in plan.items():
            ids=fold['calibration']+fold['test']
            todo=[i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            done_count+=len(ids)-len(todo)
            if not todo: continue
            for eid,raw in sorted(stress.read_events(stress.ROOT/name,todo).items()):
                _,frame,_=stress.observed_pair(raw)
                graph,d=learned.build(frame,geo)
                x=learned.observable_features(graph)
                pnoise=learned.predict(noise_head,x,device)
                cut=cuts[x[:,2].astype(int)]
                rel=(1-learned.STRENGTH*np.clip((pnoise-cut)/np.maximum(1.-cut,1e-8),0.,1.)).astype(np.float32)
                half=graph.num_edges//2
                pairs=graph.edge_index[:,:half].numpy()
                assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).numpy())
                cells,ss,truth=(v.numpy() for v in (graph.cell_id,graph.stereo,graph.truth))
                packet=(dict(pairs=pairs,cells=cells,stereo=ss),geo[cells],d,truth)
                graph=graph.to(device)
                p,tuned=trained.score_heads(primary,head,graph)
                q=learned.score(secondary,graph,device)
                r=torch.as_tensor(rel,device=device)
                early=learned.score(primary,graph,device,r)
                aux_early=learned.score(secondary,graph,device,r)
                pending[pool.submit(evaluate,packet,p,tuned,q,early,aux_early,rel,rescue,multi,circle)]=eid,eid in fold['calibration']
                if len(pending)>=10: drain()
        while pending: drain()
    def read(k):
        return [load(out/f'event_{i:05d}.json') for fold in plan.values() for i in fold[k]]
    cal=metrics(read('calibration'))
    base=cal['baseline']
    viable=[k for k,v in cal.items() if v['fake_rate']<=base['fake_rate'] and
            v['counts'].get('clone_candidates',0)<=base['counts'].get('clone_candidates',0)]
    selected=max(viable,key=lambda k:(cal[k]['efficiency'],-cal[k]['fake_rate'],-cal[k]['lost']))
    test=read('test')
    draw=rng.integers(0,len(test),(10000,len(test)))
    fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
    def rates(k):
        b=np.asarray([[r['profiles'][k]['counts'].get(f,0) for f in fields] for r in test])[draw].sum(1)
        return b[:,[0,2]]/b[:,[1,3]]
    ci={k:np.quantile(100*(rates(k)-rates('baseline')),[.025,.975],axis=0).tolist() for k in cal}
    probe.save_json(out/'summary.json',dict(selected=selected,calibration=cal,test=metrics(test),
                  test_events=len(test),paired_ci_pp=ci))


if __name__=='__main__':
    main()
