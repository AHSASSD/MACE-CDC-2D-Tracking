"""Measure current additive tracking and calibrate observable noise suppression."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import json

import numpy as np
import torch

import evaluate_noise_stress as noise
from compare_blended_edge_graphs import reconstruct
from multifragment_recovery import load_gate, supplement
from circle_growth_recovery import load_profile, supplement as grow
from validated_recovery import load_settings, recover

BASE = "noisy_multifragment"
GATES = {"gate_mild": (.65,.70), "gate_strict": (.75,.50)}


def suppress(packet, other, cut, strength):
    f = packet[0]
    pairs,p = f['pairs'],f['p']
    q = other[0]['p']
    supported = np.maximum(p,q)>=cut
    edges = pairs[:,supported]
    src = edges.ravel()
    dest = np.r_[f['cells'][edges[1]],f['cells'][edges[0]]]
    unique = np.unique(np.column_stack((src,dest)),axis=0)
    degree = np.bincount(unique[:,0],minlength=len(f['cells']))
    weak = (degree[pairs]<2).any(0)
    factor = np.where(weak & (np.maximum(p,q)<.90),strength,1.).astype(p.dtype)
    return p*factor,q*factor


def evaluate(ordinary, auxiliary, clean, head, gate, cuts):
    f,geo,d,truth = ordinary
    pairs,p,cells,stereo = (f[k] for k in ('pairs','p','cells','stereo'))
    q=auxiliary[0]['p']
    assert np.array_equal(pairs,auxiliary[0]['pairs'])
    probe=noise.base.probe
    result={}
    def score(name,tracks):
        result[name]=probe.seeds(tracks,truth,stereo,cells)
    cf,cg,cd,ct=clean
    result['clean_original']=probe.seeds(reconstruct(cf,cg,cd,cf['p']),ct,cf['stereo'],cf['cells'])
    score('noisy_original',reconstruct(f,geo,d,p))
    tracks,_=recover(pairs,p,q,geo,d,cells,head,.20)
    score('noisy_first',tracks)
    tracks,_=supplement(tracks,pairs,p,q,geo,d,cells,gate)
    score(BASE,tracks)
    full,_=grow(tracks,pairs,p,q,geo,d,cells,cuts)
    score('noisy_circle',full)
    for name,(cut,strength) in GATES.items():
        gp,gq=suppress(ordinary,auxiliary,cut,strength)
        t,_=recover(pairs,gp,gq,geo,d,cells,head,.20)
        t,_=supplement(t,pairs,gp,gq,geo,d,cells,gate)
        score(name,t)
    assert len({v['truth_tracks'] for v in result.values()})==1
    return result


def metrics(rows):
    report={}
    for name in rows[0]['results']:
        c=Counter()
        for r in rows:
            c.update(r['results'][name])
        report[name]=dict(counts=c,efficiency=c['matched_tracks']/max(1,c['truth_tracks']),
                          fake_rate=c['fake_candidates']/max(1,c['output_candidates']))
    return report


def main():
    base=noise.base
    probe=base.probe
    base.budget.make_worker()
    root=probe.DATA_ROOT.parent/'joint_training'
    out=root/'current_noisy_tracking_validation'
    out.mkdir(exist_ok=True)
    files=sorted(noise.ROOT.glob('CDCSimHit_randomhits_*.csv'))
    assert len(files)==10
    rng=np.random.default_rng(2026120321)
    old_ids=set()
    old=root/'noise_stress_20261129'/'contract.json'
    if old.exists():
        old_ids.update(sum(json.loads(old.read_text(encoding='utf8'))['plans'].values(),[]))
    plan={k:{} for k in ('calibration','test')}
    for j,file in enumerate(files):
        ids=rng.choice(sorted(set(range(j*1000,(j+1)*1000))-old_ids),23,replace=False)
        plan['calibration'][file.name]=sorted(map(int,ids[:8]))
        plan['test'][file.name]=sorted(map(int,ids[8:]))
    geo_path=probe.DATA_ROOT/'wire_geometry.npy'
    aux,head,spec=load_settings(probe.WITH_D,geo_path)
    gate,gate_hash=load_gate()
    cuts,growth_hash=load_profile()
    contract=dict(plan=plan,files={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in files},
                  code=probe.sha(Path(__file__)), weights=[probe.sha(probe.WITH_D),probe.sha(aux)],
                  gate=gate_hash,circle_growth=growth_hash,geometry=probe.sha(geo_path),
                  noise_mode='post-replay synthetic hits with no timestamps')
    manifest=out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf8'))==contract
    else:
        probe.save_json(manifest,contract)
    geo=np.load(geo_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=[probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in (probe.WITH_D,aux)]
    pending={}
    done_count=0
    def drain():
        nonlocal done_count
        ready,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in ready:
            eid,counts=pending.pop(job)
            probe.save_json(out/f'event_{eid:05d}.json',dict(counts,results=job.result()))
            done_count+=1
            if done_count%20==0:
                print('evaluated',done_count,flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=base.budget.make_worker) as pool:
        for file in files:
            ids=plan['calibration'][file.name]+plan['test'][file.name]
            todo=[i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            done_count+=len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(noise.read_events(file,todo).items()):
                clean,noisy,removed=noise.observed_pair(frame)
                injected=noisy[noisy.IsNoiseInjected]
                counts=dict(signal=len(clean),noise=len(injected),deadtime_removed=removed,
                    noise_overlapping_cells=int(injected.CellID.isin(clean.CellID).sum()),
                    duplicate_noise_cells=int(injected.CellID.duplicated().sum()),
                    negative_noise_d=int((injected.d<0).sum()))
                packets=[base.prepare(rows,rows.d.to_numpy(),geo,m,device)
                         for rows,m in ((noisy,models[0]),(noisy,models[1]),(clean,models[0]))]
                pending[pool.submit(evaluate,*packets,head,gate,cuts)]=eid,counts
                if len(pending)>=9:
                    drain()
        while pending:
            drain()
    def rows(split):
        return [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf8'))
                for ids in plan[split].values() for i in ids]
    cal=metrics(rows('calibration'))
    incumbent=cal[BASE]
    candidates=[BASE,*GATES]
    allowed=[k for k in candidates if cal[k]['fake_rate']<=incumbent['fake_rate']
             and cal[k]['counts'].get('clone_candidates',0)<=incumbent['counts'].get('clone_candidates',0)]
    chosen=max(allowed,key=lambda k:(cal[k]['efficiency'],-cal[k]['fake_rate']))
    test=rows('test')
    result=metrics(test)
    names=('signal','noise','deadtime_removed','noise_overlapping_cells','duplicate_noise_cells','negative_noise_d')
    draws=rng.integers(0,len(test),(10000,len(test)))
    def bootstrap(method,control):
        fields=('matched_tracks','truth_tracks','fake_candidates','output_candidates')
        a,b=(np.asarray([[r['results'][n].get(k,0) for k in fields] for r in test])[draws].sum(1)
             for n in (method,control))
        delta=a[:,[0,2]]/a[:,[1,3]]-b[:,[0,2]]/b[:,[1,3]]
        return np.quantile(100*delta,[.025,.975],axis=0).tolist()
    probe.save_json(out/'summary.json',dict(calibration_events=80,test_events=len(test),
        chosen=chosen,calibration=cal,test=result,noise_audit={k:sum(r[k] for r in test) for k in names},
        chosen_vs_current_ci_pp=bootstrap(chosen,BASE),
        circle_vs_current_ci_pp=bootstrap('noisy_circle',BASE),
        order=['efficiency','fake_rate']))


if __name__=='__main__':
    main()
