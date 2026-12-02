"""Separate geometry gates and the fit-list cutoff without retuning the decoder."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

import trace_budget_paths as trace

budget=trace.budget
probe=trace.probe
WIDE_FIT_LIMIT=200


def deepen(task, original):
    plan,f,geo,d,truth,members,shared,baseline,core,eligible,pools,fragment,reserved,t_scores=task
    result={}
    for name,short,(t,q) in zip(budget.METHODS,pools,t_scores):
        rows=original['methods'][name]
        gate={tid:a['required'] for tid,a in rows.items() if a['stage']=='turn_or_step_cut'}
        beam={tid:a['required'] for tid,a in rows.items() if a['stage']=='beam_or_fit_limit'}
        weak={tuple(map(int,e)) for e in f['pairs'][:,short].T}
        method={}
        if gate:
            a,c,b=t[:,:3].T
            xy=geo[:,:2]
            left,right=xy[c]-xy[a],xy[b]-xy[c]
            lengths=np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1)
            cosine=(left*right).sum(1)/np.maximum(lengths,1e-9)
            step=(np.linalg.norm(left,axis=1)>1)&(np.linalg.norm(right,axis=1)>1)
            tests={
                'without_turn':step,
                'without_step':cosine>=0,
                'turn_cos_ge_minus_025':step&(cosine>=-.25),
                'turn_cos_ge_minus_050':step&(cosine>=-.50),
                'without_turn_with_t25_cut':step&(q>=probe.CONFIG.q_min),
            }
            graphs={k:trace.transitions(t,mask,q,xy) for k,mask in tests.items()}
            starts=sorted(weak|{(b,a) for a,b in weak})
            method['geometry']={tid:{k:trace.exists(g,starts,(members==int(tid)).any(1),
                                      (truth==int(tid))&~f['stereo'],need) for k,g in graphs.items()}
                                for tid,need in gate.items()}
        if beam:
            wide=replace(probe.CONFIG,fit_limit=WIDE_FIT_LIMIT)
            paths,_=probe.path_hypotheses(f,t,q,geo,wide,seed_edges=weak)
            data=trace.audit.drift_data(f,geo,d)
            cache={}
            method['fit_list']={}
            for tid,need in beam.items():
                relevant=[row['path'] for row in paths if trace.audit.matches(row['path'],truth,int(tid),need)]
                fitted=False
                for path in relevant:
                    key=tuple(path)
                    if key not in cache:
                        fit=probe.fit_path(data,path,f['p'],wide)
                        cache[key]=bool(fit and fit['accepted_geometry'])
                    fitted |= cache[key]
                method['fit_list'][tid]=dict(path=bool(relevant),fit=fitted)
        result[name]=method
    return result


def main():
    budget.make_worker()
    master=json.loads((budget.OUT/'contract.json').read_text(encoding='utf-8'))
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    teacher=probe.init_model(probe.THead(),probe.T25,device)
    output={}
    pending={}
    with ProcessPoolExecutor(max_workers=4,initializer=budget.make_worker) as pool:
        def drain():
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                event=pending.pop(future)
                output[str(event)]=future.result()
                if len(output)%16==0:
                    print(f'deeper checks {len(output)} events',flush=True)
        for row in master['plan']:
            event=row['event']
            old=json.loads((trace.OUT/f'event_{event:05d}.json').read_text(encoding='utf-8'))
            if not any(a['stage'] in ('turn_or_step_cut','beam_or_fit_limit')
                       for arm in old['methods'].values() for a in arm.values()):
                continue
            task=budget.prepare(row,dataset,source.geometry,model,teacher,device)
            pending[pool.submit(deepen,task,old)]=event
            if len(pending)>=8:
                drain()
        while pending:
            drain()
    summary={}
    for arm in budget.METHODS:
        g=[x for row in output.values() for x in row[arm].get('geometry',{}).values()]
        w=[x for row in output.values() for x in row[arm].get('fit_list',{}).values()]
        summary[arm]=dict(geometry_cases=len(g),geometry={k:dict(Counter(str(a[k]) for a in g)) for k in g[0]},
                         fit_list_cases=len(w),found_with_wide_list=sum(a['path'] for a in w),
                         fitted_with_wide_list=sum(a['fit'] for a in w))
    probe.save_json(trace.OUT/'detail_checks.json',dict(events=len(output),wide_fit_limit=WIDE_FIT_LIMIT,
                   code=probe.sha(Path(__file__)),summary=summary,per_event=output))
    print(summary,flush=True)


if __name__=='__main__':
    main()
