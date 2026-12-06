"""Paired noise stress test using identical physical hits in each event."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch

from evaluate_g_deadtime import DEAD_NS, base, observed


ROOT = Path('G:/exports')
NAMES = ('baseline_clean','baseline_noisy','shared_noisy')
FIELDS = ['EvtID','Good','CreatProc','CellID','HitID','TrkID','d','t','WireType','IsNoiseInjected']


def read_events(path, ids):
    parts = defaultdict(list)
    for frame in pd.read_csv(path,usecols=FIELDS,chunksize=100_000):
        for eid,rows in frame.loc[frame.EvtID.isin(ids)].groupby('EvtID',sort=False):
            parts[int(eid)].append(rows)
    assert set(parts)==set(ids)
    return {eid:pd.concat(frames) for eid,frames in parts.items()}


def observed_pair(frame):
    mask = frame.IsNoiseInjected
    assert mask.dtype==bool and frame.HitID.is_unique
    noise = frame.loc[mask].copy()
    assert noise.CreatProc.eq('SyntheticRandomHit').all()
    assert noise.TrkID.isna().all() and noise.t.isna().all()
    clean,removed,_ = observed(frame.loc[~mask])
    noise['TrkID'] = -1
    noisy = pd.concat([clean,noise]).sort_values('HitID',kind='stable')
    return clean,noisy,len(removed)


def evaluate(inputs):
    probe = base.probe
    result = {}
    for name,(f,geo,d,truth) in zip(NAMES,inputs):
        pairs,p,stereo,cells = (f[k] for k in ('pairs','p','stereo','cells'))
        noise = truth<0
        a,b = pairs
        noisy_edge = noise[a]|noise[b]
        true_edge = (truth[a]==truth[b]) & ~noisy_edge
        edges = {}
        for cut in (.4,.5,.575):
            use = p>=cut
            degree = np.bincount(pairs[:,use].ravel(),minlength=len(truth))
            edges[str(cut)] = dict(tp=int((use&true_edge).sum()),true=int(true_edge.sum()),
                fp=int((use&~true_edge).sum()),fp_with_noise=int((use&noisy_edge).sum()),
                isolated_noise=int((noise&(degree==0)).sum()),isolated_signal=int((~noise&(degree==0)).sum()))
        axial,_ = probe.axial_two_pass(geo,d,pairs,p)
        joint,_ = probe.attach_stereo(axial,geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
        tracks,_ = probe.score_tracks(joint,truth,stereo,probe.DEFAULT_CONFIG)
        coarse,_ = probe.coarse.select(joint,probe.coarse.propose(joint,geo,d,cells,pairs,p,refine=False),
                                      geo,cells,'guarded_loose')
        contamination = Counter()
        for track in coarse:
            indices = np.asarray(track['indices'],dtype=int)
            contamination['seeds_with_noise'] += bool(noise[indices].any())
            contamination['attached_noise_hits'] += int(noise[indices].sum())
            contamination['attached_noise_axial'] += int((noise[indices]&~stereo[indices]).sum())
        result[name] = dict(tracks=tracks,seeds=probe.seeds(coarse,truth,stereo,cells),edges=edges,
                            contamination=contamination)
    return result


def summarize(rows):
    out = {}
    for name in NAMES:
        variants = [r['methods'][name] for r in rows]
        seeds,contamination = Counter(),Counter()
        cuts = {cut:Counter() for cut in variants[0]['edges']}
        for v in variants:
            seeds.update(v['seeds'])
            contamination.update(v['contamination'])
            for cut in cuts:
                cuts[cut].update(v['edges'][cut])
        out[name] = dict(seeds=seeds,tracks=base.probe.summarize([v['tracks'] for v in variants]),
                         contamination=contamination,edges=cuts)
    return out


def paired_ci(rows):
    rng = np.random.default_rng(20261129)
    draws = rng.integers(0,len(rows),(10000,len(rows)))
    rates = []
    for name in NAMES:
        a = np.asarray([[r['methods'][name]['seeds'].get(k,0) for k in
            ('matched_tracks','truth_tracks','fake_candidates','output_candidates')] for r in rows])
        b = a[draws].sum(1)
        rates.append(b[:,[0,2]]/np.maximum(1,b[:,[1,3]]))
    return dict(noisy_minus_clean_pp=(100*np.quantile(rates[1]-rates[0],[.025,.975],axis=0)).tolist(),
                shared_minus_baseline_noisy_pp=(100*np.quantile(rates[2]-rates[1],[.025,.975],axis=0)).tolist(),
                metrics=['seed_efficiency','seed_fake_rate'])


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent
    out = root/'joint_training/noise_stress_20261129'
    out.mkdir(exist_ok=True)
    files = sorted(ROOT.glob('CDCSimHit_randomhits_*.csv'))
    assert len(files)==10
    rng = np.random.default_rng(20261129)
    plans = {}
    for f in files:
        lo,hi = map(int,re.search(r'_evt(\d+)_(\d+)\.csv$',f.name).groups())
        plans[f.name] = sorted(rng.choice(np.arange(lo,hi+1),10,replace=False).tolist())
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    paths = (probe.WITH_D,root/'joint_training/shared_with_d_20261128/best_interaction_network_joint_no_time.pth')
    contract = dict(plans=plans,geometry=probe.sha(geo_path),weights=[probe.sha(p) for p in paths],
                    files={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in files},
                    replay_ns=DEAD_NS,noise_treatment='already-observed after physical dead-time replay',
                    code=probe.sha(Path(__file__)))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geometry = np.load(geo_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    stable,shared = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in paths]
    pending = {}
    finished = 0

    def drain():
        nonlocal finished
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            eid,signal,noise,removed = pending.pop(future)
            methods = future.result()
            assert len({m['seeds']['truth_tracks'] for m in methods.values()})==1
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,signal=signal,noise=noise,
                           removed=removed,methods=methods))
            finished += 1
            if finished%10==0:
                print(f'{finished}/100 events',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for file in files:
            ids = plans[file.name]
            todo = [i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            finished += len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(file,todo).items()):
                clean,noisy,removed = observed_pair(frame)
                inputs = [base.prepare(f,f.d.to_numpy(),geometry,m,device)
                          for f,m in ((clean,stable),(noisy,stable),(noisy,shared))]
                pending[pool.submit(evaluate,inputs)] = (eid,len(clean),len(noisy)-len(clean),removed)
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{i:05d}.json').read_text(encoding='utf-8'))
            for ids in plans.values() for i in ids]
    assert len(rows)==100
    # Stress varies with both the number of injected hits and physical occupancy.
    order = sorted(rows,key=lambda r:(r['noise']/max(1,r['signal']),r['event']))
    strata = [list(g) for g in np.array_split(order,3)]
    probe.save_json(out/'summary.json',dict(events=len(rows),signal=sum(r['signal'] for r in rows),
        injected=sum(r['noise'] for r in rows),removed=sum(r['removed'] for r in rows),methods=summarize(rows),
        strata=[dict(events=len(g),range=[r['noise']/r['signal'] for r in (g[0],g[-1])],
                     methods=summarize(g)) for g in strata],paired_95_ci=paired_ci(rows),contract=contract))


if __name__=='__main__':
    main()
