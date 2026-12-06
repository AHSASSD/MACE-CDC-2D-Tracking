"""Test joint-graph orphan filtering and Yu tangent CA on unused axial hits."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import FIRST_COMPLETED,ProcessPoolExecutor,wait
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import compare_edge_budget as budget
import audit_paths_and_selection as audit

probe=budget.probe
OUT=budget.HERE/'yu_residual_ca'
YU_SOURCE=budget.HERE.parents[2]/'AI工程化4 - 副本'/'Z.L. YU元胞自动机'/'positron_momentum_analysis_multitrack_2dbranch_plotstats.py'
SEED=381245
PER_GROUP=32
ORPHAN_CUT=.4
MIN_HITS,MAX_HITS=5,8
METHODS=('joint_baseline','pruned','ca','ca_stereo')
YU=None


def load_yu():
    import matplotlib
    matplotlib.use('Agg')
    spec=importlib.util.spec_from_file_location('yu_tangent_ca',YU_SOURCE)
    module=importlib.util.module_from_spec(spec)
    original=matplotlib.use
    # The historical file requests a GUI during import.
    matplotlib.use=lambda name,*a,**k: None if name=='TkAgg' else original(name,*a,**k)
    try:
        spec.loader.exec_module(module)
    finally:
        matplotlib.use=original
    return module


def init_worker():
    global YU
    budget.make_worker()
    YU=load_yu()


def degrees(pairs,mask,n):
    return np.bincount(pairs[:,mask].ravel(),minlength=n)


def orphan_masks(f):
    n=len(f['stereo'])
    a,b=f['pairs']
    masks={f'joint_{cut:.3f}':degrees(f['pairs'],f['p']>=cut,n)==0 for cut in (.15,.4,.575,.7)}
    aa=~f['stereo'][a]&~f['stereo'][b]
    masks['axial_only_0.575']=(degrees(f['pairs'],aa&(f['p']>=.575),n)==0)&~f['stereo']
    return masks


def signal_stats(f,truth,mask,baseline):
    axial=~f['stereo']
    matches=truth>=0
    baseline_used=np.zeros(len(mask),bool)
    for c in baseline:
        baseline_used[c['indices']]=True
    trackset={int(t):int(n) for t,n in zip(*np.unique(truth[axial&matches],return_counts=True))}
    harmed=Counter(map(int,truth[mask&axial&matches]))
    eligible_short=[t for t in harmed if MIN_HITS<=trackset[t]<=MAX_HITS]
    return dict(axial=int((mask&axial).sum()),stereo=int((mask&~axial).sum()),
                axial_signal=int((mask&axial&matches).sum()),stereo_signal=int((mask&~axial&matches).sum()),
                noise=int((mask&~matches).sum()),short_tracks=len(eligible_short),
                short_lose_minimum=sum(trackset[t]-harmed[t]<MIN_HITS for t in eligible_short),
                baseline_axial=int((mask&baseline_used).sum()))


def local_edges(f,geo,free):
    a,b=f['pairs']
    dist=np.linalg.norm(geo[a,:2]-geo[b,:2],axis=1)
    ids=np.flatnonzero(free[a]&free[b]&(f['p']>=ORPHAN_CUT)&(dist<=80.)&(dist>1.))
    ranks=np.zeros(len(geo),int)
    chosen=[]
    for i in ids[np.argsort(-f['p'][ids],kind='stable')]:
        x,y=a[i],b[i]
        if ranks[x]<6 or ranks[y]<6:
            chosen.append(i)
        ranks[x]+=1
        ranks[y]+=1
    return np.asarray(chosen,dtype=int)


def evolve_local(f,geo,d,free):
    """Use Yu drift-circle tangents, neighbor test and state evolution on graph edges."""
    edges=local_edges(f,geo,free)
    nodes=np.unique(f['pairs'][:,edges])
    wires={int(i):YU.DriftWire(int(i),float(geo[i,0]),float(geo[i,1]),0.,float(d[i]),*map(float,geo[i,2:6]))
           for i in nodes}
    tracker=YU.CATracker(search_dist=80.,gap_tol=1.5,angle_cut=.97)
    radius=np.linalg.norm(geo[:,:2],axis=1)
    p={}
    for i in edges:
        a,b=sorted(map(int,f['pairs'][:,i]),key=lambda n:(radius[n],n))
        p[a,b]=float(f['p'][i])
        x,y=wires[a],wires[b]
        for u,v,branch in YU.get_tangents_all(x,y):
            tracker.cells.append(YU.TangentCell(x,y,u,v,branch))
    tracker.connect_neighbors()
    tracker.evolve()
    starts=defaultdict(list)
    for c in tracker.cells:
        if c.state>=MIN_HITS-1:
            starts[c.w1.id].append(c)

    def merit(cells):
        return np.mean([p[c.w1.id,c.w2.id] for c in cells])+.025*len(cells)

    pool={}
    for cells in starts.values():
        active=[(c,) for c in sorted(cells,key=lambda c:(-c.state,-p[c.w1.id,c.w2.id]))[:4]]
        for depth in range(1,MAX_HITS):
            if depth>=MIN_HITS-1:
                for path in active:
                    points=(path[0].w1.id,)+tuple(c.w2.id for c in path)
                    if len(points)>MAX_HITS:
                        continue
                    value=float(merit(path))
                    pool[points]=max(value,pool.get(points,0.))
            if depth==MAX_HITS-1:
                break
            expanded={}
            for path in active:
                for side in path[-1].neighbors:
                    if side.state>=path[-1].state or len(path)+side.state<MIN_HITS-1:
                        continue
                    candidate=path+(side,)
                    key=(tuple(c.w2.id for c in candidate),side.label)
                    value=float(merit(candidate))
                    if key not in expanded or value>expanded[key][0]:
                        expanded[key]=(value,candidate)
            active=[candidate for _,candidate in sorted(expanded.values(),key=lambda item:-item[0])[:4]]
            if not active:
                break
    paths=sorted(pool,key=lambda row:(-pool[row],row))[:20]
    return paths,dict(edges=len(edges),cells=len(tracker.cells),start_hits=len(starts),offered=len(paths))


def added_tracks(f,geo,d,baseline,remove):
    free=(~f['stereo'])&~remove
    for row in baseline:
        free[row['indices']]=False
    paths,diag=evolve_local(f,geo,d,free)
    data=audit.drift_data(f,geo,d)
    fitted=[]
    for path in paths:
        model=probe.fit_path(data,path,f['p'],probe.CONFIG)
        if model and model['accepted_geometry']:
            fitted.append(model)
    diag['fitted']=len(fitted)
    diag['unused_axial']=int(free.sum())
    chosen=[]
    used=set()
    for c in sorted(fitted,key=probe.score,reverse=True):
        if not used.intersection(c['indices']):
            used.update(c['indices'])
            chosen.append(c)
    assert all(free[list(c['indices'])].all() for c in chosen)
    diag['ca_candidates']=len(chosen)
    proposals=probe.coarse.propose(chosen,geo,d,f['cells'],f['pairs'],f['p'],refine=False) if chosen else []
    guarded=[c for c,h in zip(chosen,proposals) if h['status']=='supported'
             and h['hypotheses'][0]['distinct_support']>=3]
    diag['guarded_candidates']=len(guarded)
    return chosen,guarded,diag


def combine_fits(f,d,geo,truth,base,filtered,stable,ca,guarded):
    # After the graph is scored, low-degree removal uses the induced edges.
    original=budget.evaluate_tracks({'joint_baseline':base},f,geo,d,truth)
    processed=budget.evaluate_tracks({'pruned':stable,'ca':stable+ca,'ca_stereo':stable+guarded},filtered,geo,d,truth)
    return dict(original,**processed)


def evaluate(task):
    plan,f,geo,d,truth,baseline=task
    masks=orphan_masks(f)
    remove=masks['joint_0.400']
    # Keep index identities for scoring. Edges incident on removed hits are
    # masked out of both axial finding and stereo association.
    dropped_edge=remove[f['pairs']].any(0)
    filtered=dict(f,p=f['p'].copy())
    filtered['p'][dropped_edge]=0.
    if not remove.any():
        pruned=baseline
    else:
        pruned,_=probe.axial_two_pass(geo,d,filtered['pairs'],filtered['p'])
    assert all(not remove[row['indices']].any() for row in pruned)
    start=perf_counter()
    ca,guarded,diag=added_tracks(filtered,geo,d,pruned,remove)
    diag['seconds']=perf_counter()-start
    if not remove.any():
        arms=budget.evaluate_tracks(dict(joint_baseline=baseline,pruned=pruned,ca=pruned+ca,ca_stereo=pruned+guarded),
                                    f,geo,d,truth)
    else:
        arms=combine_fits(f,d,geo,truth,baseline,filtered,pruned,ca,guarded)
    ids,n=np.unique(truth[(truth>=0)&~f['stereo']],return_counts=True)
    short={int(i) for i,count in zip(ids,n) if MIN_HITS<=count<=MAX_HITS}
    for arm in arms.values():
        arm['short_found']=sorted(short&set(arm['found']))
    return dict(plan=plan,observations=dict(axial=int((~f['stereo']).sum()),stereo=int(f['stereo'].sum()),
                       noise=int((truth<0).sum()),true_short=len(short),three_to_four=int(((n>=3)&(n<5)).sum())),
                isolated={k:signal_stats(f,truth,v,baseline) for k,v in masks.items()},
                diag=diag,methods=arms)


@torch.no_grad()
def prepare(row,dataset,geometry,model,device):
    graph=dataset[row['index']]
    truth=graph.truth.numpy()
    geo=geometry[graph.cell_id.numpy()]
    d=graph.x[:,3].numpy()*10
    assert len(truth)==row['hits'] and int(graph.event_id)==row['event']
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        p=probe.forward_edge_logits(model,graph.to(device)).sigmoid().float().cpu().numpy()
    half=len(p)//2
    pairs=graph.edge_index[:,:half].cpu().numpy()
    assert np.array_equal(pairs,graph.edge_index[:,half:].flip(0).cpu().numpy())
    f=dict(pairs=pairs,p=(p[:half]+p[half:])/2,cells=graph.cell_id.cpu().numpy(),stereo=graph.stereo.cpu().numpy())
    baseline,_=probe.axial_two_pass(geo,d,pairs,f['p'])
    return row,f,geo,d,truth,baseline


def sample(source,dataset):
    names=['weak_edge_budget','fit_slot_budget']
    excluded=set()
    for name in names:
        c=json.loads((budget.HERE/name/'contract.json').read_text(encoding='utf-8'))
        excluded.update(c['excluded'])
        excluded.update(r['event'] for r in c['plan'])
    sizes=[]
    for i,eid in enumerate(source.ids):
        if eid not in excluded:
            with np.load(probe.DATA_ROOT/'events'/f'event_{eid:05d}.npz') as row:
                n=len(row['hit_id'])-len(dataset.events[str(eid)][0])
            sizes.append((n,eid,i))
    rng=np.random.default_rng(SEED)
    plan=[]
    for g,rows in enumerate(np.array_split(np.asarray(sorted(sizes)),4)):
        plan.extend(dict(group=g,hits=int(n),event=int(e),index=int(i))
                    for n,e,i in rows[rng.choice(len(rows),PER_GROUP,replace=False)])
    return sorted(plan,key=lambda row:row['event']),sorted(excluded)


def summarize(rows):
    observations=Counter()
    ca=Counter()
    isolated=defaultdict(Counter)
    for row in rows:
        observations.update(row['observations'])
        ca.update(row['diag'])
        for name,c in row['isolated'].items():
            isolated[name].update(c)
    arms={}
    for key in METHODS:
        counts,seeds=Counter(),Counter()
        gain=lost=hit_lost=short_gain=short_lost=0
        for row in rows:
            base,m=(row['methods'][name] for name in ('joint_baseline',key))
            counts.update(m['counts'])
            seeds.update(m['seeds'])
            gain+=len(set(m['found'])-set(base['found']))
            lost+=len(set(base['found'])-set(m['found']))
            hit_lost+=len(set(base['correct_axial'])-set(m['correct_axial']))
            short_gain+=len(set(m['short_found'])-set(base['short_found']))
            short_lost+=len(set(base['short_found'])-set(m['short_found']))
        arms[key]=dict(tracks=probe.summarize([counts]),seeds=dict(seeds),gained=gain,lost=lost,
                       correct_axial_lost=hit_lost,short_gained=short_gain,short_lost=short_lost,
                       short_found=sum(len(row['methods'][key]['short_found']) for row in rows))
    return dict(events=len(rows),observations=dict(observations),isolated={k:dict(c) for k,c in isolated.items()},
                ca=dict(ca),methods=arms)


def self_test():
    pairs=np.array([[0,1,2,3,4],[1,2,3,4,5]])
    f=dict(pairs=pairs,p=np.ones(5),stereo=np.zeros(7,bool))
    geo=np.zeros((7,6))
    geo[:,0]=150.+5*np.arange(7)
    geo[:,4]=1.
    geo[:,5]=1200.
    remove=orphan_masks(f)['joint_0.400']
    assert remove.tolist()==[False]*6+[True]
    paths,_=evolve_local(f,geo,np.full(7,.5),~remove)
    assert any(len(path)==6 and 6 not in path for path in paths)
    f['stereo'][1]=True
    assert orphan_masks(f)['axial_only_0.575'][0] and not orphan_masks(f)['joint_0.575'][0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        init_worker()
        self_test()
        print('joint-degree and six-hit Yu path checks passed')
        return
    budget.make_worker()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    plan,excluded=sample(source,dataset)
    assert len({row['event'] for row in plan})==4*PER_GROUP
    OUT.mkdir(exist_ok=True)
    contract=dict(plan=plan,excluded=excluded,seed=SEED,cut=ORPHAN_CUT,short_hits=[MIN_HITS,MAX_HITS],
                  hashes={p.name:probe.sha(p) for p in (Path(__file__),YU_SOURCE,Path(budget.__file__),
                                                        Path(audit.__file__),probe.WITH_D,probe.OVERLAY)})
    cp=OUT/'contract.json'
    if cp.exists():
        assert json.loads(cp.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(cp,contract)
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    paths=[OUT/f"event_{r['event']:05d}.json" for r in plan]
    n=sum(p.exists() for p in paths)
    pending={}
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
        def drain():
            nonlocal n
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in ready:
                probe.save_json(pending.pop(future),future.result())
                n+=1
                if n%8==0 or n==len(plan):
                    print(f'{n}/{len(plan)} elapsed_s={perf_counter()-started:.1f}',flush=True)
        for row,path in zip(plan,paths):
            if path.exists():
                continue
            task=prepare(row,dataset,source.geometry,model,device)
            pending[pool.submit(evaluate,task)]=path
            if len(pending)>=2*args.workers:
                drain()
        while pending:
            drain()
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
    result=summarize(rows)
    result['strata']={str(i):summarize([r for r in rows if r['plan']['group']==i]) for i in range(4)}
    probe.save_json(OUT/'summary.json',result)


if __name__=='__main__':
    main()
