"""Fixed-budget local shared-bridge ablation on paired G-drive events."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from compare_edge_budget import evaluate_tracks, make_worker, probe
from evaluate_g_deadtime import OUT as G_BASELINE, base, observed, read_events
from deadtime_graph import compatible_labels
from shared_triplets import top_incident


NAMES = ('mature','global','local_shared','virtual_shared')
RESERVE = 48
SHARED_CUT = .55
CONNECTOR_MM = 12.


def local_shortlist(f, geo, tracks, ordinary, shared_score):
    """Reserve whole two-leg continuations at different, already-owned centers."""
    u,v = f['pairs']
    p = f['p']
    n = len(geo)
    owner = np.full(n,-1)
    for j,track in enumerate(tracks):
        owner[track['indices']] = j
    xy = geo[:,:2]
    aa = ~f['stereo'][u]&~f['stereo'][v]
    weak = (aa&(p>=.15)&(p<probe.AA_CUT)&(owner[u]!=owner[v])
            &(shared_score>=SHARED_CUT)&(np.linalg.norm(xy[u]-xy[v],axis=1)<=80.))
    ids = np.flatnonzero(weak)
    shortlist = ids[np.unique(top_incident(f['pairs'][:,ids],shared_score[ids],4))] if len(ids) else ids
    t = probe.triplets(f['pairs'][:,shortlist],n,shared_score[shortlist])
    a,c,b,i,j = t.T
    i,j = shortlist[i],shortlist[j]
    first,second = xy[c]-xy[a],xy[b]-xy[c]
    l1,l2 = np.linalg.norm(first,axis=1),np.linalg.norm(second,axis=1)
    cosine = (first*second).sum(1)/np.maximum(l1*l2,1e-9)
    keep = (owner[c]>=0)&(owner[c]!=owner[a])&(owner[c]!=owner[b])&(cosine>=.25)&(l1>1)&(l2>1)
    rank = np.minimum(shared_score[i],shared_score[j])+.10*cosine
    selected,bridges = set(),set()
    centers = set()
    cap = min(RESERVE,len(ordinary))
    for k in np.argsort(-np.where(keep,rank,-np.inf),kind='stable'):
        if not keep[k] or len(selected)+2>cap:
            break
        if c[k] in centers:
            continue
        centers.add(c[k])
        bridges.add((min(a[k],b[k]),c[k],max(a[k],b[k])))
        selected.update((i[k],j[k]))
    ranked = sorted(selected,key=lambda k:(-shared_score[k],int(k)))
    ranked.extend(k for k in ordinary if k not in selected)
    result = np.asarray(ranked[:len(ordinary)],dtype=np.int64)
    assert len(result)==len(ordinary) and len(np.unique(result))==len(result)
    return result,owner,bridges


def virtual_center(path, owner, bridges):
    # Require two path hits on each side and enough real measurements for the fit.
    if not bridges or len(path)<6:
        return None
    for k in range(2,len(path)-2):
        a,c,b = path[k-1:k+2]
        if (min(a,b),c,max(a,b)) in bridges and sum(owner[j]==owner[c] for j in path)==1:
            return c
    return None


def reconstruct(packet):
    f,geo,d,truth,hits,membership,baseline,core,ordinary,local,owner,bridges,transition = packet
    valid,shared = compatible_labels(f['pairs'],truth,hits,membership)
    members = probe.track_memberships(hits,truth,membership)
    data = Data(wire_x=torch.as_tensor(geo[:,0]),wire_y=torch.as_tensor(geo[:,1]),
                drift_d=torch.as_tensor(d),edge_index=torch.as_tensor(f['pairs']),num_nodes=len(d))
    tracks = {'mature':baseline}
    audits = {}
    for name,ids,(t,q) in zip(NAMES[1:3],(ordinary,local),transition):
        focus = {tuple(map(int,e)) for e in f['pairs'][:,ids].T}
        paths,_ = probe.path_hypotheses(f,t,q,geo,probe.CONFIG,seed_edges=focus)
        standard,virtual = [],[]
        virtual_tried = virtual_passed = virtual_true = 0
        for proposal in paths:
            path = proposal['path']
            fit = probe.fit_path(data,path,f['p'],probe.CONFIG)
            if fit and fit['accepted_geometry']:
                standard.append(dict(fit,origin='weak_junction'))
            if name!='local_shared':
                continue
            c = virtual_center(path,owner,bridges)
            candidate = fit
            is_virtual = False
            if c is not None:
                retained = [i for i in path if i!=c]
                candidate = probe.fit_path(data,retained,f['p'],probe.CONFIG)
                virtual_tried += 1
                if candidate and candidate['accepted_geometry']:
                    x,y,r = candidate['fit']
                    is_virtual = abs(np.linalg.norm(geo[c,:2]-[x,y])-r)<=CONNECTOR_MM
                if not is_virtual:
                    candidate = None
                else:
                    virtual_passed += 1
                    # Truth access is solely for auditing the proposed virtual membership.
                    tids,counts = np.unique(truth[retained],return_counts=True)
                    tid = tids[counts.argmax()]
                    virtual_true += bool(tid>=0 and tid!=truth[c] and tid in members[c]
                                         and counts.max()>=.8*len(retained))
            if candidate and candidate['accepted_geometry']:
                virtual.append(dict(candidate,origin='weak_junction',virtual_center=c if is_virtual else None))
        tracks[name] = probe.arbitrate(baseline,standard,f,geo,d,False)
        audit = probe.audit(f,truth,members,valid,shared,core,ids,t,q,[],[],[],[])['stats']
        audits[name] = dict(audit,fit_attempts=len(paths),fit_passed=len(standard))
        if name=='local_shared':
            chosen = probe.arbitrate(baseline,virtual,f,geo,d,False)
            tracks['virtual_shared'] = chosen
            audits['virtual_shared'] = dict(fit_attempts=len(paths),fit_passed=len(virtual),
                virtual_tried=virtual_tried,virtual_passed=virtual_passed,virtual_truth_compatible=virtual_true,
                virtual_selected=sum(row.get('virtual_center') is not None for row in chosen))
    values = evaluate_tracks(tracks,f,geo,d,truth)
    return dict(methods=values,audits=audits,bridge_centers=len(bridges),
                replaced_shortlist_edges=len(ordinary)-len(np.intersect1d(ordinary,local)))


@torch.inference_mode()
def prepare(frame, memberships, geometry, model, auxiliary, teacher, device):
    cells = frame.CellID.to_numpy(np.int64)
    hits = frame.HitID.to_numpy(np.int64)
    d = frame.d.to_numpy()
    truth = frame.TrkID.to_numpy(np.int64)
    geo = geometry[cells]
    graph = base.build_graph(cells,d,hits,geometry,truth,int(frame.EvtID.iloc[0]))
    f = probe.encode(model,graph,device,threshold=0.)
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        scores = probe.forward_edge_logits(auxiliary,graph).sigmoid().float().cpu().numpy()
    n = len(scores)//2
    shared_score = (scores[:n]+scores[n:])/2
    baseline,_ = probe.axial_two_pass(geo,d,f['pairs'],f['p'])
    core,ordinary,_ = probe.candidates(f,geo,baseline,f['p'])
    local,owner,bridges = local_shortlist(f,geo,baseline,ordinary,shared_score)
    transition = [probe.score_t(f,np.r_[np.flatnonzero(core),ids],len(geo),teacher,device,axial_only=True)
                  for ids in (ordinary,local)]
    f = {k:f[k] for k in ('pairs','p','cells','stereo')}
    return f,geo,d,truth,hits,memberships,baseline,core,ordinary,local,owner,bridges,transition


def summarize(rows):
    result = {}
    for arm in base.ARMS[:2]:
        subset = [r['methods'][arm] for r in rows]
        result[arm] = dict(bridge_centers=sum(r['bridge_centers'] for r in subset),
                           replaced_shortlist_edges=sum(r['replaced_shortlist_edges'] for r in subset))
        draws = np.random.default_rng(20261128).integers(0,len(rows),(5000,len(rows)))
        for name in NAMES:
            values = [r['methods'][name] for r in subset]
            seeds,audit = Counter(),Counter()
            for r,v in zip(subset,values):
                seeds.update(v['seeds'])
                audit.update(r['audits'].get(name,{}))
            paired = {}
            for reference in ('mature','global'):
                delta = np.array([v['seeds'].get('matched_tracks',0)
                                - r['methods'][reference]['seeds'].get('matched_tracks',0)
                                for r,v in zip(subset,values)])
                denom = np.array([v['seeds']['truth_tracks'] for v in values])
                paired[reference] = np.quantile(100*delta[draws].sum(1)/denom[draws].sum(1),[.025,.975]).tolist()
            result[arm][name] = dict(seeds=dict(seeds),audit=dict(audit),paired_seed_efficiency_ci_pp=paired,
                                    tracks=probe.summarize([v['counts'] for v in values]))
    return result


def self_test():
    f = dict(pairs=np.array([[0,1,1],[1,2,5]]),p=np.array([.3,.3,.5]),stereo=np.zeros(6,bool))
    geo = np.column_stack((np.arange(6)*10,np.zeros(6)))
    actual,owner,bridges = local_shortlist(f,geo,[dict(indices=[1,5])],np.array([2,0]),np.array([.8,.8,.1]))
    assert set(actual)=={0,1} and bridges=={(0,1,2)}
    owner = np.r_[owner,-1,-1]
    assert virtual_center([6,0,1,2,3,7],owner,bridges)==1
    assert virtual_center([6,0,1,2,5,7],owner,bridges) is None


def main():
    self_test()
    make_worker()
    root = probe.DATA_ROOT.parent
    run = root/'joint_training/shared_with_d_20261128'
    out = run/'g_local_shared'
    out.mkdir(exist_ok=True)
    source = base.OUT/'contract.json'
    manifest = json.loads(source.read_text(encoding='utf-8'))
    rng = np.random.default_rng(2026112804)
    plans = {name:sorted(rng.choice(ids,10,replace=False).tolist()) for name,ids in manifest['plans'].items()}
    paths = (probe.WITH_D,run/'best_interaction_network_joint_no_time.pth',probe.T25)
    geom = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(geom)==manifest['geometry'] and probe.sha(paths[0])==manifest['weight']
    contract = dict(plans=plans, source=probe.sha(source),geometry=probe.sha(geom),
                    weights=[probe.sha(path) for path in paths],runner=probe.sha(Path(__file__)),
                    shortlist=probe.BUDGET,reserve=RESERVE,fit_limit=probe.CONFIG.fit_limit)
    contract_path = out/'contract.json'
    if contract_path.exists():
        assert json.loads(contract_path.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(contract_path,contract)
    geo = np.load(geom)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,auxiliary = [probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),p,device) for p in paths[:2]]
    teacher = probe.init_model(probe.THead(),paths[2],device)
    arms = base.ARMS[:2]
    pending,partial = {},{}
    finished = 0

    def drain():
        nonlocal finished
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            eid,arm = pending.pop(future)
            methods = partial.setdefault(eid,{})
            methods[arm] = future.result()
            if len(methods)==len(arms):
                probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,methods=partial.pop(eid)))
                finished += 1
                if finished%10==0:
                    print(f'{finished}/100 paired events',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=make_worker) as pool:
        for name,ids in plans.items():
            todo = [i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            finished += len(ids)-len(todo)
            if not todo:
                continue
            frames = [read_events(base.ROOT/arm/name,todo) for arm in arms]
            for eid in todo:
                prior = json.loads((G_BASELINE/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
                for arm,source in zip(arms,frames):
                    frame,removed,shared = observed(source[eid])
                    assert prior['replay'][arm]==dict(removed=len(removed),shared=len(shared))
                    packet = prepare(frame,shared,geo,model,auxiliary,teacher,device)
                    pending[pool.submit(reconstruct,packet)] = (eid,arm)
                    if len(pending)>=8:
                        drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in plans.values() for eid in ids]
    assert len(rows)==100
    probe.save_json(out/'summary.json',dict(events=len(rows),methods=summarize(rows),contract=contract))


if __name__=='__main__':
    main()
