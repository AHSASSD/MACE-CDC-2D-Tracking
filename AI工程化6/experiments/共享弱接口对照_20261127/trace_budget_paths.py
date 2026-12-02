"""Locate the first failed path stage across the frozen 192-event budget test."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import compare_edge_budget as budget
import audit_paths_and_selection as audit

probe = budget.probe
OUT = budget.HERE/'weak_edge_path_trace'
STATE_LIMIT = 40000


def transitions(t, accept, q, xy):
    result = defaultdict(list)
    for index in np.flatnonzero(accept):
        a,c,b = map(int,t[index,:3])
        p = float(q[index])
        result[a,c].append((b,p,float(np.linalg.norm(xy[b]-xy[c]))))
        result[b,c].append((a,p,float(np.linalg.norm(xy[a]-xy[c]))))
    return result


def budget_states(graph, f, focus):
    """Replay the production exit ranking and seed selection before beam expansion."""
    truncated = {}
    for key,values in graph.items():
        shortest=min(v[2] for v in values)
        ranked=sorted(values,key=lambda v:-(np.log(max(v[1],1.e-6))-.25*np.log1p(v[2]/max(shortest,1))))
        truncated[key]=ranked[:probe.CONFIG.out_degree]
    incident=np.zeros(len(f['stereo']),np.float32)
    np.maximum.at(incident,f['pairs'][0],f['p'])
    np.maximum.at(incident,f['pairs'][1],f['p'])
    ranked=sorted((s for s in truncated if tuple(sorted(s)) in focus),
                  key=lambda s:-(max(v[1] for v in truncated[s])+.15*float(incident[s[0]])))
    used=set()
    seeds=[]
    for key in ranked:
        if key[0] not in used:
            used.add(key[0])
            seeds.append(key)
        if len(seeds)==probe.CONFIG.seed_limit:
            break
    return truncated,seeds


def exists(graph, seeds, supported, exclusive, need):
    """Test same-track paths seeded at weak edges, subject to the matching limits."""
    # Two-ended growth preserves directional states on both ends. Keep the
    # point cap, minimum size, and exclusive fraction from the actual match.
    exclusive_mask=sum(1<<int(i) for i in np.flatnonzero(exclusive))
    stack=[(a,b,a,b,(1<<a)|(1<<b)) for a,b in reversed(seeds)
           if supported[a] and supported[b]]
    seen=set()
    while stack:
        left,after,before,right,mask=stack.pop()
        key=(left,after,before,right,mask)
        if key in seen:
            continue
        seen.add(key)
        length=mask.bit_count()
        count=(mask&exclusive_mask).bit_count()
        if count>=need and 5*count>=4*length:
            return True
        if len(seen)>=STATE_LIMIT:
            return None
        if length==probe.CONFIG.max_hits:
            continue
        for node,_,_ in reversed(graph.get((after,left),())):
            if supported[node] and not mask&(1<<node):
                stack.append((node,left,before,right,mask|(1<<node)))
        for node,_,_ in reversed(graph.get((before,right),())):
            if supported[node] and not mask&(1<<node):
                stack.append((left,after,right,node,mask|(1<<node)))
    return False


def initial_stage(row, found):
    if found:
        return 'matched_axial'
    if row['fit']:
        return 'arbitration'
    if row['path']:
        return 'coarse_fit'
    if row['required']>probe.CONFIG.max_hits:
        return 'path_hit_limit'
    if row['proposed_size']<row['required']:
        return 'candidate_graph'
    return None


def track_trace(f,geo,t,q,short,missing,members,truth):
    if not missing:
        return {}
    xy=geo[:,:2]
    weak={tuple(map(int,e)) for e in f['pairs'][:,short].T}
    starts=sorted(weak|{(b,a) for a,b in weak})
    geo_ok=audit.geometry_gate(t,geo)
    above=q>=probe.CONFIG.q_min
    uncut=transitions(t,np.ones(len(t),bool),q,xy)
    geometric=transitions(t,geo_ok,q,xy)
    scored=transitions(t,geo_ok&above,q,xy)
    by_degree, seeds=budget_states(scored,f,weak)
    tests=[('triplet_pool',uncut,starts),('turn_or_step_cut',geometric,starts),
           ('triplet_threshold',scored,starts),('exit_rank_limit',by_degree,starts),
           ('seed_rank_limit',by_degree,seeds)]
    result={}
    for tid,need in missing.items():
        supported=(members==int(tid)).any(1)
        exclusive=(truth==int(tid))&~f['stereo']
        checks={}
        # Evaluate strongest restrictions first. A witnessed path proves
        # reachability under every preceding, looser stage.
        for key,graph,choices in reversed(tests):
            checks[key]=exists(graph,choices,supported,exclusive,need)
            if checks[key] is True:
                break
        first=next((key for key,_,_ in tests if key in checks and checks[key] is not True),None)
        if first is None:
            stage='beam_or_fit_limit'
        elif checks[first] is None:
            stage='state_limit'
        else:
            stage=first
        result[tid]=dict(stage=stage,oracle=checks)
    return result


def seed_ids(f,geo,d,truth,baseline,short,t,q,targets,old):
    focus={tuple(map(int,e)) for e in f['pairs'][:,short].T}
    paths,_=probe.path_hypotheses(f,t,q,geo,probe.CONFIG,seed_edges=focus)
    data=audit.drift_data(f,geo,d)
    fitted=[]
    for row in paths:
        model=probe.fit_path(data,row['path'],f['p'],probe.CONFIG)
        if model and model['accepted_geometry']:
            fitted.append(dict(model,origin='weak_junction'))
    chosen=probe.arbitrate(baseline,fitted,f,geo,d,False)
    joint,_=probe.attach_stereo(chosen,geo,d,f['cells'],f['pairs'],f['p'],probe.DEFAULT_CONFIG)
    final,_=probe.coarse.select(joint,probe.coarse.propose(joint,geo,d,f['cells'],f['pairs'],f['p'],refine=False),
                               geo,f['cells'],'guarded_loose')
    assert probe.seeds(final,truth,f['stereo'],f['cells'])==old['seeds']
    confirmed=set()
    for row in final:
        if not row['coarse_3d']['seed_ready']:
            continue
        axial=np.asarray([i for i in row['indices'] if not f['stereo'][i]],dtype=int)
        ids,n=np.unique(truth[axial],return_counts=True)
        tid=int(ids[n.argmax()])
        if tid in targets and probe.seeds([row],truth,f['stereo'],f['cells'])['matched_tracks']:
            confirmed.add(tid)
    return confirmed


def pretrace(old):
    methods={}
    replay=False
    for name in budget.METHODS:
        found=set(old['methods'][name]['found'])
        values={}
        for tid,a in old['audit'][name]['missed'].items():
            stage=initial_stage(a,int(tid) in found)
            replay |= stage is None or stage=='matched_axial'
            values[tid]=dict(stage=stage,required=a['required'],core=a['core_size'],
                             pool=a['proposed_size'],made_path=a['path'],passed_fit=a['fit'])
        methods[name]=values
    return dict(plan=old['plan'],methods=methods),replay


def run_one(task, old, trace):
    plan,f,geo,d,truth,members,shared,baseline,core,eligible,pools,fragment,reserved,t_scores=task
    for name,short,(t,q) in zip(budget.METHODS,pools,t_scores):
        rows=trace['methods'][name]
        missing={tid:a['required'] for tid,a in rows.items() if a['stage'] is None}
        for tid,a in track_trace(f,geo,t,q,short,missing,members,truth).items():
            rows[tid].update(a)
        found={int(tid) for tid,a in rows.items() if a['stage']=='matched_axial'}
        if found:
            confirmed=seed_ids(f,geo,d,truth,baseline,short,t,q,found,old['methods'][name])
            for tid in found:
                rows[str(tid)]['stage']='matched_seed' if tid in confirmed else 'stereo_confirmation'
    return trace


def summarize(rows):
    counts={name:Counter(a['stage'] for row in rows for a in row['methods'][name].values())
            for name in budget.METHODS}
    comparisons=Counter()
    changes={}
    for row in rows:
        a,b=(row['methods'][k] for k in budget.METHODS)
        assert a.keys()==b.keys()
        for tid,left in a.items():
            right=b[tid]
            comparisons[left['stage'],right['stage']]+=1
            has_left=left['pool']>=left['required']
            has_right=right['pool']>=right['required']
            if has_left!=has_right:
                changes[f"{row['plan']['event']}/{tid}"]=dict(group=row['plan']['group'],
                    gain='fragment_quota' if has_right else 'global_top96',
                    **{k:row['methods'][k][tid] for k in budget.METHODS})
    return dict(events=len(rows),tracks=sum(counts[budget.METHODS[0]].values()),
                stages={k:dict(v) for k,v in counts.items()},
                transitions=[dict(global_stage=a,quota_stage=b,count=n)
                             for (a,b),n in sorted(comparisons.items())],
                connectivity_changes=changes)


def self_test():
    t=np.array([[0,1,2,0,1],[1,2,3,1,2],[2,3,4,2,3]])
    q=np.full(3,.9)
    xy=np.c_[np.arange(5)*5,np.zeros(5)]
    all_rows=np.ones(3,bool)
    graph=transitions(t,all_rows,q,xy)
    assert exists(graph,[(2,3)],np.ones(5,bool),np.ones(5,bool),5) is True
    assert exists(graph,[(2,3)],np.ones(5,bool),np.ones(5,bool),6) is False
    split=transitions(t,np.array([True,False,True]),q,xy)
    assert exists(split,[(2,3)],np.ones(5,bool),np.ones(5,bool),5) is False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    self_test()
    if args.self_test:
        print('two-ended weak-edge search checks passed')
        return
    budget.make_worker()
    parent=budget.OUT/'contract.json'
    prev=json.loads(parent.read_text(encoding='utf-8'))
    plan=prev['plan']
    OUT.mkdir(exist_ok=True)
    manifest=dict(parent_sha256=probe.sha(parent),code=probe.sha(Path(__file__)),state_limit=STATE_LIMIT,
                  source_hashes=prev['hashes'],weights={'edge':prev['model'],'triplet':prev['teacher']})
    cpath=OUT/'contract.json'
    if cpath.exists():
        assert manifest==json.loads(cpath.read_text(encoding='utf-8'))
    else:
        probe.save_json(cpath,manifest)
    assert prev['model']==probe.sha(probe.WITH_D) and prev['teacher']==probe.sha(probe.T25)
    assert prev['hashes'][Path(budget.__file__).name]==probe.sha(Path(budget.__file__))
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    teacher=probe.init_model(probe.THead(),probe.T25,device)
    pending={}
    out_paths=[OUT/f"event_{row['event']:05d}.json" for row in plan]
    done_count=sum(p.exists() for p in out_paths)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=budget.make_worker) as pool:
        def save(path,value):
            nonlocal done_count
            assert all(a['stage'] is not None for rows in value['methods'].values() for a in rows.values())
            probe.save_json(path,value)
            done_count+=1
            if done_count%16==0 or done_count==len(plan):
                print(f'{done_count}/{len(plan)} elapsed_s={perf_counter()-start:.1f}',flush=True)

        def drain():
            complete,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in complete:
                save(pending.pop(future),future.result())

        for row,path in zip(plan,out_paths):
            if path.exists():
                continue
            original=json.loads((budget.OUT/path.name).read_text(encoding='utf-8'))
            trace,replay=pretrace(original)
            if not replay:
                save(path,trace)
                continue
            task=budget.prepare(row,dataset,source.geometry,model,teacher,device)
            pending[pool.submit(run_one,task,original,trace)]=path
            if len(pending)>=2*args.workers:
                drain()
        while pending:
            drain()
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in out_paths]
    result=summarize(rows)
    result['strata']={str(i):summarize([r for r in rows if r['plan']['group']==i]) for i in range(4)}
    probe.save_json(OUT/'summary.json',result)


if __name__=='__main__':
    main()
