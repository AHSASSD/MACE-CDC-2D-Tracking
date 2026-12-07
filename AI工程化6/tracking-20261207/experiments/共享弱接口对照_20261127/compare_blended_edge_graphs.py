"""Compare global and provisional-stereo blends of two frozen edge graphs."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_g_deadtime import OUT as BASELINE, base, observed, read_events


NAMES = ('baseline','shared_only','global_blend','local_baseline','local_blend')
GLOBAL_WEIGHT = .25
LOCAL_WEIGHT = .50


def reconstruct(f,geo,d,p,*,axial_thresholds=(.70,.575)):
    probe = base.probe
    pairs,cells = f['pairs'],f['cells']
    axial,_ = probe.axial_two_pass(geo,d,pairs,p,thresholds=axial_thresholds)
    joint,_ = probe.attach_stereo(axial,geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
    proposals = probe.coarse.propose(joint,geo,d,cells,pairs,p,refine=False)
    final,_ = probe.coarse.select(joint,proposals,geo,cells,'guarded_loose')
    return final


def recheck(f,geo,d,stable,auxiliary,baseline,weight):
    probe = base.probe
    pairs,cells,stereo = (f[k] for k in ('pairs','cells','stereo'))
    a,b = pairs
    protected = [t for t in baseline if t['coarse_3d']['seed_ready']]
    taken = np.zeros(len(cells),bool)
    for t in protected:
        taken[t['indices']] = True
    free_edges = ~taken[pairs].any(0)
    ordinary = np.where(free_edges,stable,0.)
    blended = np.where(free_edges,(1-weight)*stable+weight*auxiliary,0.)
    proposals = []
    tried = 0
    for row in baseline:
        if row['coarse_3d']['seed_ready']:
            continue
        aa = np.asarray([i for i in row['indices'] if not stereo[i]],int)
        tried += 1
        axial = np.zeros(len(cells),bool)
        axial[aa] = True
        compatible = (stereo&~taken&
            (probe.coarse.circle_wire_lower_bound(row['fit'],geo)<=d+probe.DEFAULT_CONFIG['geometry_tolerance_mm']))
        allow = (axial[a]&compatible[b])|(axial[b]&compatible[a])|(compatible[a]&compatible[b])
        p = np.where(allow,blended,ordinary)
        joint,_ = probe.attach_stereo([dict(row,indices=aa.tolist(),stereo_indices=[])],
                                      geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
        hypotheses = probe.coarse.propose(joint,geo,d,cells,pairs,p,refine=False)
        final,_ = probe.coarse.select(joint,hypotheses,geo,cells,'guarded_loose')
        if final[0]['coarse_3d']['seed_ready']:
            proposals.append(final[0])
    def priority(track):
        h = track['coarse_3d']['hypotheses'][0]
        return -len(track['confirmed_stereo_indices']),-h['independent_layers'],-h['quality']
    admitted = []
    for t in sorted(proposals,key=priority):
        if taken[t['indices']].any():
            continue
        taken[t['indices']]=True
        admitted.append(t)
    return protected+admitted,dict(tried=tried,proposed=len(proposals),admitted=len(admitted))


def matched_ids(tracks,truth,stereo,cells):
    sizes = Counter(map(int,truth[(truth>=0)&~stereo]))
    eligible = {t for t,n in sizes.items() if n>=5 and len(np.unique(cells[(truth==t)&stereo]))>=2}
    found = set()
    for t in tracks:
        if not t['coarse_3d']['seed_ready']:
            continue
        aa = np.array([i for i in t['indices'] if not stereo[i]],int)
        ss = np.asarray(t['confirmed_stereo_indices'],int)
        ids,counts = np.unique(truth[aa],return_counts=True)
        i = int(counts.argmax())
        owner,n = int(ids[i]),int(counts[i])
        good = ss[truth[ss]==owner]
        if (owner in eligible and n/len(aa)>=.8 and n/sizes[owner]>=.5 and
                len(np.unique(cells[good]))>=2 and len(good)/max(1,len(ss))>=.8):
            found.add(owner)
    return found


def evaluate(clean,shared):
    f,geo,d,truth = clean
    assert np.array_equal(f['pairs'],shared[0]['pairs'])
    ordinary,auxiliary = f['p'],shared[0]['p']
    baseline = reconstruct(f,geo,d,ordinary)
    all_new = reconstruct(f,geo,d,auxiliary)
    mixed = reconstruct(f,geo,d,(1-GLOBAL_WEIGHT)*ordinary+GLOBAL_WEIGHT*auxiliary)
    local_base,control = recheck(f,geo,d,ordinary,auxiliary,baseline,0.)
    local_mix,experimental = recheck(f,geo,d,ordinary,auxiliary,baseline,LOCAL_WEIGHT)
    found,seeds = {},{}
    for name,tracks in zip(NAMES,(baseline,all_new,mixed,local_base,local_mix)):
        seeds[name] = base.probe.seeds(tracks,truth,f['stereo'],f['cells'])
        found[name] = sorted(matched_ids(tracks,truth,f['stereo'],f['cells']))
        assert len(found[name])==seeds[name]['matched_tracks']
    assert set(found['baseline'])<=set(found['local_baseline'])
    assert set(found['baseline'])<=set(found['local_blend'])
    return dict(seeds=seeds,found=found,activity=dict(local_baseline=control,local_blend=experimental))


def summarize(rows):
    totals = {n:Counter() for n in NAMES}
    overlap = {n:Counter() for n in NAMES}
    activity = {n:Counter() for n in ('local_baseline','local_blend')}
    only_a,only_b = 0,0
    for row in rows:
        f = {n:set(x) for n,x in row['found'].items()}
        only_a += len(f['baseline']-f['shared_only'])
        only_b += len(f['shared_only']-f['baseline'])
        for n in NAMES:
            totals[n].update(row['seeds'][n])
            overlap[n].update(dict(new_vs_baseline=len(f[n]-f['baseline']), lost_vs_baseline=len(f['baseline']-f[n]),
                                   recovered_auxiliary_only=len((f['shared_only']-f['baseline'])&f[n])))
        for n in activity:
            activity[n].update(row['activity'][n])
    draws = np.random.default_rng(20261129).integers(0,len(rows),(10000,len(rows)))
    delta = np.asarray([[r['seeds']['local_blend']['matched_tracks']-r['seeds']['local_baseline']['matched_tracks'],
                        r['seeds']['baseline']['truth_tracks']] for r in rows])
    b = delta[draws].sum(1)
    ci = np.quantile(100*b[:,0]/b[:,1],[.025,.975]).tolist()
    return dict(events=len(rows),seeds=totals,overlap=overlap,activity=activity,
                only_baseline=only_a,only_shared=only_b,local_blend_minus_local_baseline_ci_pp=ci)


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    out = root/'graph_blending'
    out.mkdir(exist_ok=True)
    source = base.OUT/'contract.json'
    meta = json.loads(source.read_text(encoding='utf-8'))
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    weights = (probe.WITH_D,root/'best_interaction_network_joint_no_time.pth')
    assert probe.sha(geo_path)==meta['geometry'] and probe.sha(weights[0])==meta['weight']
    prior_new = json.loads((root/'g_drive_test/summary.json').read_text(encoding='utf-8'))
    assert prior_new['contract']['weight']==probe.sha(weights[1])
    rng = np.random.default_rng(2026112918)
    plan = {k:sorted(rng.choice(v,10,replace=False).tolist()) for k,v in meta['plans'].items()}
    contract = dict(source=probe.sha(source),geometry=meta['geometry'],weights=[probe.sha(w) for w in weights],
                    plan=plan,global_weight=GLOBAL_WEIGHT,local_weight=LOCAL_WEIGHT,code=probe.sha(Path(__file__)))
    manifest = out/'contract.json'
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
        complete,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in complete:
            eid = pending.pop(future)
            result = future.result()
            old = json.loads((BASELINE/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            new = json.loads((root/'g_drive_test'/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            assert result['seeds']['baseline']==old['methods']['smeared']['seeds']
            assert result['seeds']['shared_only']==new['methods']['smeared']['seeds']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**result))
            count += 1
            if count%10==0:
                print(f'{count}/100',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in plan.items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            count += len(ids)-len(todo)
            if not todo:
                continue
            for eid,raw in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(raw)
                packets = [base.prepare(frame,frame.d.to_numpy(),geo,m,device) for m in models]
                pending[pool.submit(evaluate,*packets)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in plan.values() for eid in ids]
    assert len(rows)==100
    probe.save_json(out/'summary.json',summarize(rows))


if __name__=='__main__':
    main()
