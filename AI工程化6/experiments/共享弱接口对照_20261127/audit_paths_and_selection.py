"""Locate lost directional paths and test continuity-based conflict resolution."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch_geometric.data import Data

import run_probe as probe
import train_local_head as local

HERE = Path(__file__).resolve().parent
OUT = HERE/'path_and_selection'
SEED = 32231748
TEST_EVENTS = 32
PATH_VISITS = 25000


def geometry_gate(t, geo):
    a,c,b = t[:,:3].T
    left = geo[c,:2]-geo[a,:2]
    right = geo[b,:2]-geo[c,:2]
    return ((left*right).sum(1) >= 0) & (np.linalg.norm(left,axis=1)>1) & (np.linalg.norm(right,axis=1)>1)


def chain_exists(t, keep, exclusive, weak, need):
    """Find a simple path including a weak edge, using true members for the audit."""
    transitions = defaultdict(list)
    for a,c,b,i,j in t[keep]:
        transitions[int(a),int(c)].append((int(b),bool(weak[j])))
        transitions[int(b),int(c)].append((int(a),bool(weak[i])))
    visited = set()
    # Keep the weak-edge state associated with an endpoint pair when seeding.
    starts = {(int(a),int(c),bool(weak[i])) for a,c,b,i,j in t[keep]}
    starts |= {(int(b),int(c),bool(weak[j])) for a,c,b,i,j in t[keep]}
    starts |= {(c,a,w) for a,c,w in starts}
    # ponytail: cap exact-state exploration; report unknown if the cap is reached.
    stack = [(a,c,(1<<a)|(1<<c),w,int(exclusive[a])+int(exclusive[c]),2)
             for a,c,w in sorted(starts)]
    while stack:
        a,c,seen,used,count,length = stack.pop()
        state = (a,c,seen,used)
        if state in visited:
            continue
        visited.add(state)
        if used and count>=need:
            return True
        if len(visited)>=PATH_VISITS:
            return None
        if length<probe.CONFIG.max_hits:
            for b,is_weak in transitions[a,c]:
                if not seen & (1<<b):
                    stack.append((c,b,seen|(1<<b),used or is_weak,count+int(exclusive[b]),length+1))
    return False


def drift_data(f, geo, d):
    return Data(wire_x=torch.tensor(geo[:,0]),wire_y=torch.tensor(geo[:,1]),
                drift_d=torch.tensor(d),edge_index=torch.tensor(f['pairs']),num_nodes=len(geo))


def matches(indices, truth, tid, need):
    return int((truth[np.asarray(indices)]==tid).sum()) >= max(need,.8*len(indices))


def path_audit(pack, scores, paths, fits, old):
    f,geo,d,baseline,core,shortlist,t,q,mask,truth,members,compatible,shared = pack
    weak = np.zeros(len(f['p']),bool)
    weak[shortlist]=True
    geo_ok = geometry_gate(t,geo)
    data = drift_data(f,geo,d)
    audit = {}
    for sid, description in old.items():
        tid,need = int(sid),description['required']
        exclusive = (truth==tid) & ~f['stereo']
        support = (members==tid).any(1)
        proposed = description['proposed_size']>=need
        compatible_t = support[t[:,:3]].all(1)
        true_chain = chain_exists(t,compatible_t,exclusive,weak,need) if proposed else False
        geo_chain = chain_exists(t,compatible_t&geo_ok,exclusive,weak,need) if true_chain is not False else False
        scored_chain = chain_exists(t,compatible_t&geo_ok&(scores>=probe.CONFIG.q_min),exclusive,weak,need) if geo_chain is not False else False
        reached = [(p,g) for p,g in zip(paths,fits) if matches(p['path'],truth,tid,need)]
        if reached:
            stage = 'fit_survives' if any(g and g['accepted_geometry'] for _,g in reached) else 'coarse_fit'
        elif not proposed:
            stage = 'candidate_graph'
        elif true_chain is False:
            stage = 'directed_chain_without_cuts'
        elif geo_chain is False:
            stage = 'turn_or_step_cut'
        elif scored_chain is False:
            stage = 'triplet_threshold'
        elif scored_chain is True:
            stage = 'bounded_search'
        else:
            stage = 'state_limit'
        trials = []
        for path, fit in reached:
            indices = path['path']
            trims = []
            if fit and not fit['accepted_geometry'] and len(indices)>5:
                for drop in indices:
                    kept = [i for i in indices if i!=drop]
                    trial = probe.fit_path(data,kept,f['p'],probe.CONFIG)
                    trims.append(dict(removed_hit_id=int(f['hit_id'][drop]),removed_truth=int(truth[drop]),
                                      rms=float(trial['rms']),match=matches(kept,truth,tid,need),
                                      accepted=trial['accepted_geometry']))
            trials.append(dict(hits=[int(f['hit_id'][i]) for i in indices],owners=truth[indices].tolist(),
                               rms=float(fit['rms']) if fit else None,one_hit_trim=trims))
        audit[sid] = dict(stage=stage,candidate_graph=proposed,directed=true_chain,turn=geo_chain,
                          threshold=scored_chain,trial_fits=trials)
    return audit


def arc_order(indices, fit, geo):
    phase = np.mod(np.arctan2(geo[indices,1]-fit[1],geo[indices,0]-fit[0]),2*np.pi)
    order = np.argsort(phase,kind='stable')
    angles = phase[order]
    start = (int(np.diff(np.r_[angles,angles[0]+2*np.pi]).argmax())+1)%len(order)
    return np.asarray(indices)[np.roll(order,-start)]


def longest_arc_chain(candidate, transitions, geo):
    order = arc_order(candidate['indices'],candidate['fit'],geo)
    rank = {int(node):j for j,node in enumerate(order)}
    lengths = {}
    for center in order:
        for a,b in transitions[int(center)]:
            if a not in rank or b not in rank:
                continue
            if rank[a]>rank[b]:
                a,b=b,a
            if rank[a]<rank[center]<rank[b]:
                key=(int(center),b)
                lengths[key]=max(lengths.get(key,0),lengths.get((a,int(center)),2)+1)
    return max(lengths.values(),default=0)


def coherence(f, geo, baseline, fitted, teacher, device):
    all_candidates = baseline+fitted
    if not all_candidates:
        return {}
    selected = np.zeros(len(f['p']),bool)
    u,v = f['pairs']
    for row in all_candidates:
        member = np.zeros(len(geo),bool)
        member[row['indices']]=True
        selected |= member[u]&member[v]
    # Require the same lower score floor as the existing weak candidate pool.
    t,q = probe.score_t(f,np.flatnonzero(selected&(f['p']>=.15)),len(geo),teacher,device,axial_only=True)
    transitions = defaultdict(list)
    for a,c,b in t[(q>=probe.CONFIG.q_min)&geometry_gate(t,geo),:3]:
        transitions[int(c)].append((int(a),int(b)))
    return {id(row):longest_arc_chain(row,transitions,geo) for row in all_candidates}


def reselect(chosen, fitted, chain_lengths):
    """Compare continuous support inside spatially competing candidates."""
    chosen = list(chosen)
    pending = [c for c in fitted if all(c is not old for old in chosen)]
    ratio = lambda c: chain_lengths[id(c)]/len(c['indices'])
    swaps = []
    for c in sorted(pending,key=lambda c:(ratio(c),chain_lengths[id(c)],-c['rms']),reverse=True):
        if chain_lengths[id(c)]<5 or ratio(c)<.8:
            continue
        members = set(c['indices'])
        conflicts = [old for old in chosen if members.intersection(old['indices'])]
        if not conflicts or any(ratio(c)-ratio(old)<.25 for old in conflicts):
            continue
        # Preserve the amount of continuous evidence in the conflicting set.
        if chain_lengths[id(c)] < max(chain_lengths[id(old)] for old in conflicts):
            continue
        conflict_ids = {id(old) for old in conflicts}
        chosen = [old for old in chosen if id(old) not in conflict_ids]+[c]
        swaps.append((c,conflicts))
    assert sum(len(c['indices']) for c in chosen)==len({i for c in chosen for i in c['indices']})
    return chosen,swaps


def decode(f,geo,d,baseline,shortlist,t,scores,teacher,device):
    focus = {tuple(map(int,e)) for e in f['pairs'][:,shortlist].T}
    paths,_ = probe.path_hypotheses(f,t,scores,geo,probe.CONFIG,seed_edges=focus)
    data = drift_data(f,geo,d)
    fits = [probe.fit_path(data,path['path'],f['p'],probe.CONFIG) for path in paths]
    fitted = [dict(c,origin='weak_junction') for c in fits if c and c['accepted_geometry']]
    chosen = probe.arbitrate(baseline,fitted,f,geo,d,False)
    selected_ids = {id(c) for c in chosen}
    if not any(id(c) not in selected_ids for c in fitted):
        return paths,fits,chosen,chosen,[],{}
    evidence = coherence(f,geo,baseline,fitted,teacher,device)
    selected,swaps = reselect(chosen,fitted,evidence)
    return paths,fits,chosen,selected,swaps,evidence


def comparison(old,new):
    return dict(gained=sorted(set(new['found'])-set(old['found'])),
                lost=sorted(set(old['found'])-set(new['found'])),
                axial_lost=len(set(old['correct_axial'])-set(new['correct_axial'])))


def describe(row,evidence,truth):
    ids,counts = np.unique(truth[row['indices']],return_counts=True)
    return dict(hits=len(row['indices']),chain=evidence[id(row)],rms=row['rms'],
                composition={int(i):int(n) for i,n in zip(ids,counts)})


def compare_selection(chosen,selected,swaps,evidence,f,geo,d,truth):
    a = probe.finish(chosen,f,geo,d,truth)
    b = probe.finish(selected,f,geo,d,truth) if swaps else a
    return dict(old={k:a[k] for k in ('counts','seeds')},new={k:b[k] for k in ('counts','seeds')},
                **comparison(a,b),swaps=[dict(added=describe(c,evidence,truth),
                removed=[describe(old,evidence,truth) for old in conflicts]) for c,conflicts in swaps])


def regression(dataset,index,geometry,models,device):
    graph=dataset[index]
    truth=graph.truth.numpy()
    d=graph.x[:,3].numpy()*10
    geo=geometry[graph.cell_id.numpy()]
    f=probe.encode(models[0],graph,device,threshold=0.)
    with torch.no_grad(),torch.autocast(device.type,enabled=device.type=='cuda'):
        p=probe.forward_edge_logits(models[1],graph,without_d=True).sigmoid().float().cpu().numpy()
    half=len(p)//2
    baseline,_=probe.axial_two_pass(geo,d,f['pairs'],f['p'])
    core,_,c=probe.candidates(f,geo,baseline,(p[:half]+p[half:])/2)
    t,q=probe.score_t(f,np.r_[np.flatnonzero(core),c],len(geo),models[2],device,axial_only=True)
    paths,fits,old,new,swaps,evidence=decode(f,geo,d,baseline,c,t,q,models[2],device)
    target=[dict(g,indices=g['indices']) for g in fits if g and g['accepted_geometry'] and matches(g['indices'],truth,3223,7)]
    # Log the strongest fitted target and its actual incumbents even when the guard rejects it.
    row=compare_selection(old,new,swaps,evidence,f,geo,d,truth)
    row['target_fit']=[dict(indices=c['indices'],rms=c['rms']) for c in target]
    if target:
        rec=max(target,key=probe.score)
        owners=[c for c in old if set(c['indices'])&set(rec['indices'])]
        extra=coherence(f,geo,owners,[rec],models[2],device)
        row['target_evidence']=describe(rec,extra,truth)
        row['incumbent_evidence']=[describe(c,extra,truth) for c in owners]
    return row


def summarize(rows):
    stages={k:Counter(a['stage'] for r in rows for a in r['audit'].get(k,{}).values())
            for k in ('T25','local_head')}
    output={}
    for key in ('old','new'):
        a,b=Counter(),Counter()
        for r in rows:
            a.update(r['selection'][key]['counts'])
            b.update(r['selection'][key]['seeds'])
        output[key]=dict(tracks=probe.summarize([a]),seeds=dict(b))
    return dict(events=len(rows),stages={k:dict(v) for k,v in stages.items()},methods=output,
                swap_events=sum(bool(r['selection']['swaps']) for r in rows),
                gained=sum(len(r['selection']['gained']) for r in rows),
                lost=sum(len(r['selection']['lost']) for r in rows),
                axial_lost=sum(r['selection']['axial_lost'] for r in rows))


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('regression','audit','holdout'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    guard=threadpool_limits(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sources={s:probe.JointEventDataset(probe.DATA_ROOT,s) for s in ('train','validation','test')}
    datasets={s:probe.DeadtimeGraphDataset(ds,probe.OVERLAY,probe.DATA_ROOT) for s,ds in sources.items()}
    lookup={eid:(key,i) for key,ds in sources.items() for i,eid in enumerate(ds.ids)}
    original=json.loads((local.OUT/'contract.json').read_text(encoding='utf-8'))
    previous=json.loads((HERE/'confirmation'/'contract.json').read_text(encoding='utf-8'))
    ids=original['ids']['test']
    if args.stage=='holdout':
        exclude=set(ids+previous['ids']+probe.REPRESENTATIVE)
        ids=sorted(np.random.default_rng(SEED).choice([i for i in sources['test'].ids if i not in exclude],
                                                       TEST_EVENTS,replace=False).tolist())
    out=OUT/args.stage
    out.mkdir(parents=True,exist_ok=True)
    model_files=[probe.WITH_D,probe.NO_D,probe.T25]
    models=[probe.init_model(m,w,device) for m,w in zip(
        [probe.JointInteractionNetwork(chunk_size=65536),probe.JointInteractionNetwork(chunk_size=65536),probe.THead()],model_files)]
    saved=torch.load(local.OUT/'local_head.pth',map_location='cpu',weights_only=True)
    head=local.model_head(saved['width'])
    head.load_state_dict(saved['state'])
    head.eval()
    norma=saved['center'],saved['std']
    manifest=dict(ids=[1504] if args.stage=='regression' else ids, config=asdict(probe.CONFIG),
                  weights={k:probe.sha(w) for k,w in zip(('with_d','no_d','T25','local_head'),
                                                        model_files+[local.OUT/'local_head.pth'])},
                  code=probe.sha(Path(__file__)), overlay=probe.sha(probe.OVERLAY))
    contract=out/'contract.json'
    if contract.exists():
        assert manifest==json.loads(contract.read_text(encoding='utf-8')),'Run contract changed'
    else:
        probe.save_json(contract,manifest)
    geometry=sources['test'].geometry
    if args.stage=='regression':
        split,index=lookup[1504]
        row=regression(datasets[split],index,geometry,models,device)
        probe.save_json(out/'result.json',row)
        print(row,flush=True)
        return
    rows=[]
    for j,eid in enumerate(ids,1):
        path=out/f'event_{eid:05d}.json'
        if path.exists():
            row=json.loads(path.read_text(encoding='utf-8'))
        else:
            split,index=lookup[eid]
            features,pack=local.prepare(datasets[split],index,geometry,models,device)
            f,geo,d,baseline,core,shortlist,t,q,mask,truth,members,compatible,shared=pack
            scores=q.astype(np.float64,copy=True)
            scores[mask]=local.map_scores(local.predict_head(head,norma,features),saved['threshold'])
            paths,fits,chosen,selected,swaps,evidence=decode(f,geo,d,baseline,shortlist,t,scores,models[2],device)
            row=dict(audit={},selection=compare_selection(chosen,selected,swaps,evidence,f,geo,d,truth))
            if args.stage=='audit':
                old=json.loads((local.OUT/'test'/path.name).read_text(encoding='utf-8'))
                focus={tuple(map(int,e)) for e in f['pairs'][:,shortlist].T}
                t_paths,_=probe.path_hypotheses(f,t,q,geo,probe.CONFIG,seed_edges=focus)
                data=drift_data(f,geo,d)
                t_fits=[probe.fit_path(data,p['path'],f['p'],probe.CONFIG) for p in t_paths]
                for k,values,pp,ff in [('T25',q,t_paths,t_fits),('local_head',scores,paths,fits)]:
                    row['audit'][k]=path_audit(pack,values,pp,ff,old['interface'][k]['missed'])
                assert row['selection']['old']['seeds']==old['methods']['local_head']['seeds']
            probe.save_json(path,row)
        rows.append(row)
        print(f'{args.stage} {j}/{len(ids)} event={eid}',flush=True)
    probe.save_json(out/'summary.json',summarize(rows))


if __name__=='__main__':
    main()
