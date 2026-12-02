"""Test candidate-local stereo evidence before assigning conflicting axial hits."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import audit_paths_and_selection as audit
import train_local_head as local

probe = audit.probe
OUT = audit.OUT/'longitudinal'


def swap_evidence(candidate, conflicts, consensus):
    distinct,quality,status = consensus[id(candidate)]
    others = [consensus[id(old)] for old in conflicts]
    return (bool(others) and status=='supported' and distinct>=6
            and sum(state=='supported' for _,_,state in others)<=1
            and distinct>=max(n for n,_,_ in others)+2
            and quality>=1.1*max(q for _,q,_ in others))


def select(chosen, candidates, f, geo, d, teacher, device):
    candidates = [c for c in candidates if c not in chosen]
    if not candidates:
        return chosen,[],{},{}
    chains = audit.coherence(f,geo,chosen,candidates,teacher,device)
    pending = [c for c in candidates if chains[id(c)]>=5 and chains[id(c)]>=.8*len(c['indices'])]
    existing = [c for c in chosen if any(set(c['indices']).intersection(new['indices']) for new in pending)]
    pool = existing+pending
    if not existing:
        return chosen,[],chains,{}
    proposals = probe.coarse.propose(pool,geo,d,f['cells'],f['pairs'],f['p'],refine=False)
    consensus = {}
    for c,p in zip(pool,proposals):
        best = next(iter(p['hypotheses']),None)
        consensus[id(c)] = ((best['distinct_support'],best['quality'],p['status']) if best
                            else (0,0.,p['status']))
    chosen=list(chosen)
    swaps=[]
    for c in sorted(pending,key=lambda c:consensus[id(c)][:2],reverse=True):
        conflicts=[old for old in chosen if set(c['indices']).intersection(old['indices'])]
        if not swap_evidence(c,conflicts,consensus):
            continue
        removed={id(old) for old in conflicts}
        chosen=[old for old in chosen if id(old) not in removed]+[c]
        swaps.append((c,conflicts))
    assert sum(len(c['indices']) for c in chosen)==len({i for c in chosen for i in c['indices']})
    return chosen,swaps,chains,consensus


def test_event(pack, t, scores, shortlist, teacher, device):
    f,geo,d,baseline,core,_,_,_,_,truth,*_ = pack
    focus={tuple(map(int,e)) for e in f['pairs'][:,shortlist].T}
    paths,_=probe.path_hypotheses(f,t,scores,geo,probe.CONFIG,seed_edges=focus)
    data=audit.drift_data(f,geo,d)
    fits=[probe.fit_path(data,row['path'],f['p'],probe.CONFIG) for row in paths]
    fitted=[dict(row,origin='weak_junction') for row in fits if row and row['accepted_geometry']]
    old=probe.arbitrate(baseline,fitted,f,geo,d,False)
    started=perf_counter()
    new,swaps,chains,consensus=select(old,fitted,f,geo,d,teacher,device)
    seconds=perf_counter()-started
    count=audit.compare_selection(old,new,swaps,chains,f,geo,d,truth)

    def evidence(row):
        n,quality,status=consensus[id(row)]
        return dict(distinct=n,quality=quality,status=status)

    for record,(c,conflicts) in zip(count['swaps'],swaps):
        record['added']['stereo']=evidence(c)
        for removed,old in zip(record['removed'],conflicts):
            removed['stereo']=evidence(old)
    count['selection_seconds']=seconds
    count['evaluated_stereo']=len(consensus)
    return count


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    guard=threadpool_limits(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sources={s:probe.JointEventDataset(probe.DATA_ROOT,s) for s in ('train','validation','test')}
    datasets={s:probe.DeadtimeGraphDataset(ds,probe.OVERLAY,probe.DATA_ROOT) for s,ds in sources.items()}
    geometry=sources['test'].geometry
    refs={eid:(s,i) for s,ds in sources.items() for i,eid in enumerate(ds.ids)}
    original=json.loads((local.OUT/'contract.json').read_text(encoding='utf-8'))
    previous=json.loads((audit.HERE/'confirmation'/'contract.json').read_text(encoding='utf-8'))
    exclude=set(original['ids']['test']+previous['ids']+probe.REPRESENTATIVE)
    ids=sorted(np.random.default_rng(audit.SEED).choice([i for i in sources['test'].ids if i not in exclude],
                                                       audit.TEST_EVENTS,replace=False).tolist())
    OUT.mkdir(parents=True,exist_ok=True)
    contract=dict(regression=1504, test_ids=ids, code=probe.sha(Path(__file__)),
                  audit=probe.sha(Path(audit.__file__)), overlay=probe.sha(probe.OVERLAY))
    weights=(probe.WITH_D,probe.NO_D,probe.T25,local.OUT/'local_head.pth')
    contract['weights']={k:probe.sha(p) for k,p in zip(('with_d','no_d','T25','local_head'),weights)}
    cpath=OUT/'contract.json'
    if cpath.exists():
        assert contract==json.loads(cpath.read_text(encoding='utf-8'))
    else:
        probe.save_json(cpath,contract)
    models=[probe.init_model(m,w,device) for m,w in zip(
        (probe.JointInteractionNetwork(chunk_size=65536),probe.JointInteractionNetwork(chunk_size=65536),
         probe.THead()),weights[:3])]
    saved=torch.load(weights[3],map_location='cpu',weights_only=True)
    head=local.model_head(saved['width'])
    head.load_state_dict(saved['state'])
    head.eval()
    norm=saved['center'],saved['std']
    rows=[]
    for j,eid in enumerate([1504]+ids):
        path=OUT/('regression.json' if j==0 else f'event_{eid:05d}.json')
        if path.exists():
            row=json.loads(path.read_text(encoding='utf-8'))
        else:
            split,index=refs[eid]
            dataset=datasets[split]
            features,pack=local.prepare(dataset,index,geometry,models,device)
            f,geo,d,baseline,core,shortlist,t,q,mask,*_=pack
            if j==0:
                g=dataset[index].to(device)
                with torch.autocast(device.type,enabled=device.type=='cuda'):
                    p=probe.forward_edge_logits(models[1],g,without_d=True).sigmoid().float().cpu().numpy()
                half=len(p)//2
                _,_,shortlist=probe.candidates(f,geo,baseline,(p[:half]+p[half:])/2)
                t,scores=probe.score_t(f,np.r_[np.flatnonzero(core),shortlist],len(geo),models[2],device,axial_only=True)
            else:
                scores=q.astype(np.float64,copy=True)
                scores[mask]=local.map_scores(local.predict_head(head,norm,features),saved['threshold'])
            row=test_event(pack,t,scores,shortlist,models[2],device)
            probe.save_json(path,row)
        if j:
            rows.append(dict(audit={},selection=row))
        print(f'longitudinal {j}/{len(ids)} event={eid} swaps={len(row["swaps"])}',flush=True)
    summary=audit.summarize(rows)
    summary['stereo_evaluated_events']=sum(r['selection']['evaluated_stereo']>0 for r in rows)
    summary['mean_extra_seconds']=float(np.mean([r['selection']['selection_seconds'] for r in rows]))
    probe.save_json(OUT/'summary.json',summary)


if __name__=='__main__':
    main()
