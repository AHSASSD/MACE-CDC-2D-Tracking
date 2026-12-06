"""Paired, occupancy-stratified test of equal-budget weak edge selection."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import torch
from torch_geometric.data import Data

import run_probe as probe

HERE = Path(__file__).resolve().parent
OUT = HERE/'weak_edge_budget'
SEED = 281196
PER_GROUP = 48
RESERVE = 48
METHODS = ('global_top96','fragment_quota')
LIMITS = None


def fragment_labels(f, geo, aa):
    # Strict AA components are observable proxies for track fragments.
    edges = f['pairs'][:,aa & (f['p']>=.7)]
    return connected_components(coo_matrix((np.ones(edges.shape[1]),edges),
                                            shape=(len(geo),len(geo))),directed=False)[1]


def quota_rank(order, pairs, fragment, budget, reserve):
    size = np.bincount(fragment)
    used_fragment = set()
    used_bridge = set()
    picked = []
    for i in order:
        if len(picked)>=reserve:
            break
        a,b = sorted(map(int,fragment[pairs[:,i]]))
        if a==b or (a,b) in used_bridge:
            continue
        # Single observations still compete in the global fill.
        supported = [g for g in (a,b) if size[g]>=2]
        if not any(g not in used_fragment for g in supported):
            continue
        picked.append(int(i))
        used_fragment.update(supported)
        used_bridge.add((a,b))
    quota_count = len(picked)
    reserved = set(picked)
    picked.extend(int(i) for i in order if i not in reserved)
    selected = np.asarray(picked[:budget],dtype=np.int64)
    # Downstream triplet ordering remains the native score ordering.
    return order[np.isin(order,selected)],quota_count


def candidate_pools(f,geo,baseline):
    u,v = f['pairs']
    p = f['p']
    n = len(geo)
    aa = ~f['stereo'][u]&~f['stereo'][v]
    core = aa&(p>=probe.AA_CUT)
    degree = np.bincount(f['pairs'][:,core].ravel(),minlength=n)
    owner = np.arange(n)
    for index,row in enumerate(baseline,n):
        owner[row['indices']]=index
    eligible = (aa&(p<probe.AA_CUT)&(p>=.15)&(owner[u]!=owner[v])
                &((degree[u]>=1)|(degree[v]>=1))
                &(np.linalg.norm(geo[u,:2]-geo[v,:2],axis=1)<=80.))
    order,_ = probe.rank_edges(p,p,eligible)
    # Check the exact same global rule against the legacy B arm on every event.
    reference,legacy,_ = probe.candidates(f,geo,baseline,p)
    assert np.array_equal(core,reference) and np.array_equal(order,legacy)
    ids = np.flatnonzero(eligible)
    ordered = ids[np.argsort(-p[ids],kind='stable')]
    fragment = fragment_labels(f,geo,aa)
    quota,reserved = quota_rank(ordered,f['pairs'],fragment,probe.BUDGET,RESERVE)
    assert len(order)==len(quota)==min(probe.BUDGET,int(eligible.sum()))
    return core,eligible,(order,quota),fragment,reserved


def frozen_sample(source,dataset):
    before = (
        ('confirmation/contract.json','ids'),
        ('local_head/contract.json','ids'),
        ('path_and_selection/longitudinal/contract.json','test_ids'),
    )
    exclude = set(probe.REPRESENTATIVE)
    for name,key in before:
        ids = json.loads((HERE/name).read_text(encoding='utf-8'))[key]
        exclude.update(ids['test'] if isinstance(ids,dict) else ids)
    sizes = []
    for index,eid in enumerate(source.ids):
        if eid not in exclude:
            with np.load(probe.DATA_ROOT/'events'/f'event_{eid:05d}.npz') as row:
                hits = len(row['hit_id'])-len(dataset.events[str(eid)][0])
            sizes.append((hits,eid,index))
    rng = np.random.default_rng(SEED)
    blocks = np.array_split(np.asarray(sorted(sizes)),4)
    plan = []
    populations = []
    for group,block in enumerate(blocks):
        sample = rng.choice(len(block),PER_GROUP,replace=False)
        plan.extend(dict(group=group,hits=int(h),event=int(e),index=int(i)) for h,e,i in block[sample])
        populations.append(dict(group=group,events=len(block),min_hits=int(block[0,0]),max_hits=int(block[-1,0])))
    # Interleave occupancy quartiles so early progress covers the full sample design.
    return sorted(plan,key=lambda r:r['event']),populations,sorted(exclude)


@torch.no_grad()
def prepare(plan,dataset,geometry,model,teacher,device):
    graph = dataset[plan['index']]
    truth = graph.truth.numpy()
    geo = geometry[graph.cell_id.numpy()]
    d = graph.x[:,3].numpy()*10
    hits = graph.hit_id.numpy()
    assert len(hits)==plan['hits'] and int(graph.event_id)==plan['event']
    members = probe.track_memberships(hits,truth,dataset.events[str(plan['event'])][1])
    shared = graph.shared_only.numpy()[:graph.num_edges//2]
    f = probe.encode(model,graph,device,threshold=0.)
    baseline,_ = probe.axial_two_pass(geo,d,f['pairs'],f['p'])
    core,eligible,pools,fragment,reserved = candidate_pools(f,geo,baseline)
    t_scores = [probe.score_t(f,np.r_[np.flatnonzero(core),s],len(geo),teacher,device,axial_only=True) for s in pools]
    f = {k:f[k] for k in ('pairs','p','cells','stereo')}
    return plan,f,geo,d,truth,members,shared,baseline,core,eligible,pools,fragment,reserved,t_scores


def make_worker():
    global LIMITS
    torch.set_num_threads(1)
    LIMITS = threadpool_limits(1)


def joint_signature(track):
    return tuple(track['indices']),tuple(track['fit'])


def evaluate_tracks(sets,f,geo,d,truth):
    """Share geometrically identical stereo hypotheses between the arms."""
    pairs,p,cells = f['pairs'],f['p'],f['cells']
    event_joints={}
    unique={}
    for key,tracks in sets.items():
        signature=tuple(joint_signature(row) for row in tracks)
        if signature not in event_joints:
            joint,_ = probe.attach_stereo(tracks,geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
            event_joints[signature]=joint
            for row in joint:
                unique.setdefault(joint_signature(row),row)
    proposals=probe.coarse.propose(list(unique.values()),geo,d,cells,pairs,p,refine=False)
    cache=dict(zip(unique,proposals))
    result={}
    evaluated={}
    for key,tracks in sets.items():
        signature=tuple(joint_signature(row) for row in tracks)
        if signature in evaluated:
            result[key]=evaluated[signature]
            continue
        joint=event_joints[signature]
        counts,found=probe.score_tracks(joint,truth,f['stereo'],probe.DEFAULT_CONFIG)
        final,_=probe.coarse.select(joint,[cache[joint_signature(row)] for row in joint],
                                    geo,cells,'guarded_loose')
        correct=set()
        for row in final:
            axial=np.asarray([i for i in row['indices'] if not f['stereo'][i]],dtype=int)
            ids,ns=np.unique(truth[axial],return_counts=True)
            if len(ids):
                tid=ids[ns.argmax()]
                if tid>=0 and ns.max()>=.8*len(axial) and ns.max()>=.5*((truth==tid)&~f['stereo']).sum():
                    correct.update(map(int,axial[truth[axial]==tid]))
        result[key]=evaluated[signature]=dict(counts=counts,found=sorted(map(int,found)),
                                              seeds=probe.seeds(final,truth,f['stereo'],cells),
                                              correct_axial=sorted(correct))
    return result


def evaluate_task(task):
    plan,f,geo,d,truth,members,shared,baseline,core,eligible,pools,fragment,reserved,t_scores = task
    u,v=f['pairs']
    compatible=((members[u,:,None]==members[v,None,:])&(members[u,:,None]>=0)).any((1,2))
    base_found=probe.score_tracks(baseline,truth,f['stereo'],probe.DEFAULT_CONFIG)[1]
    tids,sizes=np.unique(truth[~f['stereo']],return_counts=True)
    missed=sorted({int(t) for t,s in zip(tids,sizes) if t>=0 and s>=5}-set(base_found))
    data=Data(wire_x=torch.tensor(geo[:,0]),wire_y=torch.tensor(geo[:,1]),drift_d=torch.tensor(d),
              edge_index=torch.tensor(f['pairs']),num_nodes=len(geo))
    outputs={}
    audits={}
    components=np.bincount(fragment)
    path_cache={}
    for name,short,(t,q) in zip(METHODS,pools,t_scores):
        budget_key=tuple(short)
        if budget_key not in path_cache:
            focus={tuple(map(int,e)) for e in f['pairs'][:,short].T}
            paths,_=probe.path_hypotheses(f,t,q,geo,probe.CONFIG,seed_edges=focus)
            fitted=[]
            for row in paths:
                model=probe.fit_path(data,row['path'],f['p'],probe.CONFIG)
                if model and model['accepted_geometry']:
                    fitted.append(dict(model,origin='weak_junction'))
            selected=probe.arbitrate(baseline,fitted,f,geo,d,False)
            path_cache[budget_key]=(paths,fitted,selected)
        paths,fitted,selected=path_cache[budget_key]
        outputs[name]=selected
        diag=probe.audit(f,truth,members,compatible,shared,core,short,t,q,paths,fitted,selected,missed)
        cross=fragment[u[short]]!=fragment[v[short]]
        contacted=np.unique(fragment[f['pairs'][:,short[cross]]])
        diag['stats']['fragments_touched']=int((components[contacted]>=2).sum())
        audits[name]=diag
    values=evaluate_tracks(outputs,f,geo,d,truth)
    return dict(plan=plan,missed=missed,eligible=int(eligible.sum()),eligible_shared=int((eligible&shared).sum()),
                reserved=reserved,shortlist_overlap=int(len(np.intersect1d(*pools))),methods=values,audit=audits)


def summary(rows):
    result=dict(events=len(rows),baseline_missed=sum(len(r['missed']) for r in rows),methods={})
    for method in METHODS:
        v=[r['methods'][method] for r in rows]
        seed=Counter()
        metrics=Counter()
        for row,i in zip(rows,v):
            seed.update(i['seeds'])
            metrics.update(row['audit'][method]['stats'])
        cases=[a for row in rows for a in row['audit'][method]['missed'].values()]
        result['methods'][method]=dict(tracks=probe.summarize([r['counts'] for r in v]),seeds=dict(seed),
                                        candidates=dict(metrics),
                                        bridged=sum(a['core_size']<a['required']<=a['proposed_size'] for a in cases),
                                        path=sum(a['path'] for a in cases),fit=sum(a['fit'] for a in cases))
    match_gain=match_loss=hit_gain=hit_loss=0
    for row in rows:
        a,b=(row['methods'][k] for k in METHODS)
        match_gain+=len(set(b['found'])-set(a['found']))
        match_loss+=len(set(a['found'])-set(b['found']))
        hit_gain+=len(set(b['correct_axial'])-set(a['correct_axial']))
        hit_loss+=len(set(a['correct_axial'])-set(b['correct_axial']))
    result.update(matched_gained=match_gain,matched_lost=match_loss,axial_gained=hit_gain,axial_lost=hit_loss,
                  changed_events=sum(r['shortlist_overlap']!=r['audit'][METHODS[0]]['stats']['edges'] for r in rows),
                  reserve_mean=float(np.mean([r['reserved'] for r in rows])),
                  eligible_shared=sum(r['eligible_shared'] for r in rows))
    return result


def paired_intervals(rows):
    rng=np.random.default_rng(SEED+1)
    sampled=[]
    for g in range(4):
        group=np.array([i for i,r in enumerate(rows) if r['plan']['group']==g])
        sampled.append(rng.choice(group,(5000,len(group)),replace=True))
    draws=np.concatenate(sampled,axis=1)
    def rate_diff(field,numerator,denominator):
        rates=[]
        for key in METHODS:
            values=np.asarray([[r['methods'][key][field].get(c,0) for c in (numerator,denominator)] for r in rows])
            totals=values[draws].sum(axis=1)
            rates.append(totals[:,0]/np.maximum(totals[:,1],1))
        return (np.quantile(rates[1]-rates[0],[.025,.975])*100).tolist()
    return dict(axial_efficiency_pp=rate_diff('counts','matched_tracks','truth_tracks'),
                axial_fake_pp=rate_diff('counts','fake_candidates','output_candidates'),
                seed_efficiency_pp=rate_diff('seeds','matched_tracks','truth_tracks'),
                seed_fake_pp=rate_diff('seeds','fake_candidates','output_candidates'))


def self_test():
    # Three repeated high scores touch the same two fragments; reserve reaches the third.
    pairs=np.array([[0,1,0,2,4],[2,2,3,4,5]])
    labels=np.array([0,0,1,1,2,2])
    order=np.arange(5)
    selected,n=quota_rank(order,pairs,labels,3,2)
    assert n==2 and selected.tolist()==[0,1,3]
    empty,n=quota_rank(order[:0],pairs,labels,3,2)
    assert not len(empty) and n==0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    self_test()
    if args.self_test:
        print('budget, stable order and fragment coverage checks passed')
        return
    make_worker()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    plan,populations,excluded=frozen_sample(source,dataset)
    assert len({r['event'] for r in plan})==4*PER_GROUP
    OUT.mkdir(exist_ok=True)
    manifest=dict(plan=plan,strata=populations,excluded=excluded,seed=SEED,budget=probe.BUDGET,reserve=RESERVE,
                  config=asdict(probe.CONFIG),hashes={p.name:probe.sha(p) for p in (
                      Path(__file__),HERE/'run_probe.py',Path(probe.path_hypotheses.__code__.co_filename),
                      probe.OVERLAY,probe.DATA_ROOT/'dataset_metadata_joint_no_time.json')},
                  model=probe.sha(probe.WITH_D),teacher=probe.sha(probe.T25))
    cpath=OUT/'contract.json'
    if cpath.exists():
        assert manifest==json.loads(cpath.read_text(encoding='utf-8'))
    else:
        probe.save_json(cpath,manifest)
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    teacher=probe.init_model(probe.THead(),probe.T25,device)
    paths={r['event']:OUT/f"event_{r['event']:05d}.json" for r in plan}
    finished=sum(p.exists() for p in paths.values())
    pending={}
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=make_worker) as pool:
        def drain():
            nonlocal finished
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                eid=pending.pop(future)
                value=future.result()
                assert value['plan']['event']==eid
                probe.save_json(paths[eid],value)
                finished+=1
                if finished%8==0 or finished==len(plan):
                    print(f'{finished}/{len(plan)} event={eid} wall_s={perf_counter()-start:.1f}',flush=True)
        for row in plan:
            if paths[row['event']].exists():
                continue
            task=prepare(row,dataset,source.geometry,model,teacher,device)
            pending[pool.submit(evaluate_task,task)]=row['event']
            if len(pending)>=2*args.workers:
                drain()
        while pending:
            drain()
    rows=[json.loads(paths[r['event']].read_text(encoding='utf-8')) for r in plan]
    result=summary(rows)
    result['occupancy']={str(i):summary([r for r in rows if r['plan']['group']==i]) for i in range(4)}
    result['paired_95_ci_pp']=paired_intervals(rows)
    probe.save_json(OUT/'summary.json',result)


if __name__=='__main__':
    main()
