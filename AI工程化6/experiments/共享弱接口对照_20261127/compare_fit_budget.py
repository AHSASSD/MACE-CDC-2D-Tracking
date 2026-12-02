"""Matched 20-fit trial of search-score order versus distinct weak interfaces."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import compare_edge_budget as budget

probe=budget.probe
OUT=budget.HERE/'fit_slot_budget'
METHODS=('score_order','interface_cover')
SEARCH_LIST=200
PROTECTED=8
PER_GROUP=48
SEED=20261129


def interface_keys(path, weak, fragment):
    keys=set()
    for x,y in zip(path,path[1:]):
        a,b=sorted((x,y))
        if (a,b) not in weak:
            continue
        left,right=sorted((int(fragment[a]),int(fragment[b])))
        keys.add((0,left,right) if left!=right else (1,a,b))
    return keys


def choose_paths(paths, weak, fragment, n_fit, protected):
    if len(paths)<=n_fit:
        return list(range(len(paths)))
    nodes=[set(row['path']) for row in paths]
    keys=[interface_keys(row['path'],weak,fragment) for row in paths]
    assert all(keys),'each search path must include a weak edge'
    quality=[float(np.log(np.maximum(row['triplet_probabilities'],1.e-6)).mean())
             + .025*min(len(row['path']),12) for row in paths]
    ranked=sorted(range(protected,len(paths)),key=lambda i:(-quality[i],i))
    selected=list(range(protected))
    picked=set(selected)
    represented=set().union(*(keys[i] for i in selected))
    for i in ranked:
        if len(selected)==n_fit:
            break
        if not keys[i]-represented:
            continue
        if any(len(nodes[i]&nodes[j])/len(nodes[i]|nodes[j])>=.8 for j in selected):
            continue
        selected.append(i)
        picked.add(i)
        represented.update(keys[i])
    selected.extend(i for i in range(len(paths)) if i not in picked)
    return sorted(selected[:n_fit])


def sample(source,dataset,parent):
    excluded=set(parent['excluded'])|{p['event'] for p in parent['plan']}
    hits=[]
    for index,eid in enumerate(source.ids):
        if eid not in excluded:
            with np.load(probe.DATA_ROOT/'events'/f'event_{eid:05d}.npz') as row:
                count=len(row['hit_id'])-len(dataset.events[str(eid)][0])
            hits.append((count,eid,index))
    pool=np.array_split(np.asarray(sorted(hits)),4)
    rng=np.random.default_rng(SEED)
    plan=[]
    for k,block in enumerate(pool):
        for h,e,i in block[rng.choice(len(block),PER_GROUP,replace=False)]:
            plan.append(dict(group=k,hits=int(h),event=int(e),index=int(i)))
    assert len({p['event'] for p in plan})==4*PER_GROUP
    return sorted(plan,key=lambda p:p['event']),sorted(excluded)


def row_matches(indices, truth, tid, need):
    count=int((truth[indices]==tid).sum())
    return count>=need and 5*count>=4*len(indices)


def event(task):
    plan,f,geo,d,truth,members,shared,baseline,core,eligible,pools,fragment,reserved,t_scores=task
    short=pools[0]
    t,q=t_scores[0]
    weak={tuple(map(int,e)) for e in f['pairs'][:,short].T}
    started=perf_counter()
    old,_=probe.path_hypotheses(f,t,q,geo,probe.CONFIG,seed_edges=weak)
    control_seconds=perf_counter()-started
    started=perf_counter()
    full,_=probe.path_hypotheses(f,t,q,geo,replace(probe.CONFIG,fit_limit=SEARCH_LIST),seed_edges=weak)
    assert old==full[:probe.CONFIG.fit_limit]
    selection=choose_paths(full,weak,fragment,probe.CONFIG.fit_limit,PROTECTED)
    treatment_seconds=perf_counter()-started
    base=probe.score_tracks(baseline,truth,f['stereo'],probe.DEFAULT_CONFIG)[1]
    tids,sizes=np.unique(truth[~f['stereo']],return_counts=True)
    missed={int(tid):max(5,(int(n)+1)//2) for tid,n in zip(tids,sizes) if tid>=0 and n>=5 and tid not in base}
    data=budget.Data(wire_x=torch.tensor(geo[:,0]),wire_y=torch.tensor(geo[:,1]),drift_d=torch.tensor(d),
                     edge_index=torch.tensor(f['pairs']),num_nodes=len(geo))
    fits={}
    fit_seconds={}
    arms={}
    stages={}
    for name,indices,search_seconds in zip(METHODS, (list(range(len(old))),selection),
                                           (control_seconds,treatment_seconds)):
        fitted=[]
        for i in indices:
            if i not in fits:
                started=perf_counter()
                c=probe.fit_path(data,full[i]['path'],f['p'],probe.CONFIG)
                fits[i]=dict(c,origin='weak_junction') if c and c['accepted_geometry'] else None
                fit_seconds[i]=perf_counter()-started
            if fits[i] is not None:
                fitted.append(fits[i])
        chosen=probe.arbitrate(baseline,fitted,f,geo,d,False)
        arms[name]=chosen
        paths=[full[i]['path'] for i in indices]
        interfaces=set().union(*(interface_keys(path,weak,fragment) for path in paths))
        stages[name]=dict(offered=len(indices),fitted=len(fitted),interface_families=len(interfaces),
                          path_truth=[tid for tid,need in missed.items()
                                      if any(row_matches(path,truth,tid,need) for path in paths)],
                          fit_truth=[tid for tid,need in missed.items()
                                     if any(row_matches(c['indices'],truth,tid,need) for c in fitted)],
                          selected_truth=[tid for tid,need in missed.items()
                                          if any(row_matches(c['indices'],truth,tid,need) for c in chosen)],
                          search_seconds=search_seconds,fit_seconds=sum(fit_seconds[i] for i in indices))
    assert stages[METHODS[0]]['offered']==stages[METHODS[1]]['offered']<=probe.CONFIG.fit_limit
    methods=budget.evaluate_tracks(arms,f,geo,d,truth)
    return dict(plan=plan,missed=len(missed),pool_size=len(full),changed_slots=sum(i>=len(old) for i in selection),
                methods=methods,stages=stages)


def summarize(rows):
    output={}
    for name in METHODS:
        values=[r['methods'][name] for r in rows]
        counts,seeds,steps=Counter(),Counter(),Counter()
        for row,arm in zip(rows,values):
            counts.update(arm['counts'])
            seeds.update(arm['seeds'])
            diag=row['stages'][name]
            steps.update({k:len(v) if isinstance(v,list) else v for k,v in diag.items()})
        output[name]=dict(tracks=probe.summarize([counts]),seeds=dict(seeds),steps=dict(steps))
    won=lost=hit_won=hit_lost=fit_won=fit_lost=0
    for row in rows:
        a,b=(row['methods'][k] for k in METHODS)
        won+=len(set(b['found'])-set(a['found']))
        lost+=len(set(a['found'])-set(b['found']))
        hit_won+=len(set(b['correct_axial'])-set(a['correct_axial']))
        hit_lost+=len(set(a['correct_axial'])-set(b['correct_axial']))
        first,second=(set(row['stages'][k]['fit_truth']) for k in METHODS)
        fit_won+=len(second-first)
        fit_lost+=len(first-second)
    return dict(events=len(rows),missed=sum(r['missed'] for r in rows),methods=output,
                matched_gained=won,matched_lost=lost,correct_hits_gained=hit_won,correct_hits_lost=hit_lost,
                fitted_gained=fit_won,fitted_lost=fit_lost,
                changed_events=sum(r['changed_slots']>0 for r in rows),
                changed_slots=sum(r['changed_slots'] for r in rows))


def self_test():
    paths=[dict(path=p,triplet_probabilities=[.8]*3) for p in
           [[0,1,2,3,4],[0,1,2,3,5],[6,7,8,9,10],[9,10,11,12,13]]]
    weak={(0,1),(6,7),(9,10)}
    labels=np.arange(14)
    assert choose_paths(paths,weak,labels,2,1)==[0,2]
    assert choose_paths(paths,weak,labels,4,2)==list(range(4))
    assert choose_paths([],weak,labels,2,1)==[]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    self_test()
    if args.self_test:
        print('fit count, protected prefix and weak-interface diversity checks passed')
        return
    budget.make_worker()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    parent=budget.OUT/'contract.json'
    plan,excluded=sample(source,dataset,json.loads(parent.read_text(encoding='utf-8')))
    OUT.mkdir(exist_ok=True)
    manifest=dict(plan=plan,excluded=excluded,seed=SEED,protected=PROTECTED,search_list=SEARCH_LIST,
                  fit_config=asdict(probe.CONFIG),parent=probe.sha(parent),model=probe.sha(probe.WITH_D),
                  teacher=probe.sha(probe.T25),source_hashes={p.name:probe.sha(p) for p in (
                      Path(__file__),Path(budget.__file__),probe.OVERLAY,
                      Path(probe.path_hypotheses.__code__.co_filename))})
    contract=OUT/'contract.json'
    if contract.exists():
        assert manifest==json.loads(contract.read_text(encoding='utf-8'))
    else:
        probe.save_json(contract,manifest)
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    teacher=probe.init_model(probe.THead(),probe.T25,device)
    paths=[OUT/f"event_{r['event']:05d}.json" for r in plan]
    completed=sum(p.exists() for p in paths)
    pending={}
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=budget.make_worker) as pool:
        def drain():
            nonlocal completed
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                probe.save_json(pending.pop(future),future.result())
                completed+=1
                if completed%8==0 or completed==len(plan):
                    print(f'{completed}/{len(plan)} elapsed_s={perf_counter()-started:.1f}',flush=True)
        for row,path in zip(plan,paths):
            if path.exists():
                continue
            task=budget.prepare(row,dataset,source.geometry,model,teacher,device)
            pending[pool.submit(event,task)]=path
            if len(pending)>=2*args.workers:
                drain()
        while pending:
            drain()
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
    result=summarize(rows)
    result['occupancy']={str(i):summarize([r for r in rows if r['plan']['group']==i]) for i in range(4)}
    # Reuse the event-paired stratified interval calculation, keeping its arm order.
    result['paired_95_ci_pp']=budget.paired_intervals([
        dict(plan=r['plan'],methods=dict(zip(budget.METHODS,(r['methods'][k] for k in METHODS)))) for r in rows])
    probe.save_json(OUT/'summary.json',result)


if __name__=='__main__':
    main()
