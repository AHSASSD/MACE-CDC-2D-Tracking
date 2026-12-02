"""Train a small classifier only for triplets touching the fixed weak-edge shortlist."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from compare_local_shared_with_d import base, local_shortlist, make_worker, observed, probe, read_events, reconstruct
from deadtime_graph import compatible_labels
from shared_triplets import labels


SEED = 20261129
TRAIN_EVENTS = 256
CALIBRATION_EVENTS = 64
EPOCHS = 20
NAMES = ('mature','global','local_shared','virtual_shared')
CLASSES = ('other_negative','ordinary_true','switch','shared_true')


def weak_features(f, xy, owner, shortlist, shared_scores, t, q):
    a,c,b,i,j = t.T
    local = np.isin(i,shortlist) | np.isin(j,shortlist)
    v,w = xy[c]-xy[a],xy[b]-xy[c]
    l1,l2 = np.linalg.norm(v,axis=1),np.linalg.norm(w,axis=1)
    cosine = (v*w).sum(1)/np.maximum(l1*l2,1e-9)
    use = local & (l1>1) & (l2>1) & (cosine>=probe.CONFIG.cosine_min)
    a,c,b,i,j = t[use].T
    p,s = f['p'],shared_scores
    d = f['raw'][:,3]
    features = np.column_stack((
        q[use],cosine[use],np.minimum(l1,l2)[use]/80,np.maximum(l1,l2)[use]/80,
        np.minimum(p[i],p[j]),np.maximum(p[i],p[j]),
        np.minimum(s[i],s[j]),np.maximum(s[i],s[j]),
        np.minimum(s[i]-p[i],s[j]-p[j]),np.maximum(s[i]-p[i],s[j]-p[j]),
        np.abs(d[a]-d[b]),np.abs(d[c]-(d[a]+d[b])/2),
        (owner[a]==owner[b])&(owner[a]>=0),
        (owner[c]>=0), ((owner[a]==owner[c])&(owner[a]>=0)).astype(int)+((owner[b]==owner[c])&(owner[b]>=0)),
        np.linalg.norm(xy[a]-xy[b],axis=1)/160,
    )).astype(np.float32)
    return use,features


@torch.inference_mode()
def extract(g, geometry, drift, shared_memberships, model, auxiliary, teacher, device):
    cells, hits, truth = (x.cpu().numpy() for x in (g.cell_id,g.hit_id,g.truth))
    geo = geometry[cells]
    f = probe.encode(model,g,device,threshold=0.)
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        score = probe.forward_edge_logits(auxiliary,g).sigmoid().float().cpu().numpy()
    n = len(score)//2
    shared_score = (score[:n]+score[n:])/2
    baseline,_ = probe.axial_two_pass(geo,drift,f['pairs'],f['p'])
    core,ordinary,_ = probe.candidates(f,geo,baseline,f['p'])
    local,owner,bridges = local_shortlist(f,geo,baseline,ordinary,shared_score)
    t,q = probe.score_t(f,np.r_[np.flatnonzero(core),local],len(geo),teacher,device,axial_only=True)
    use,features = weak_features(f,geo[:,:2],owner,local,shared_score,t,q)
    compatible,shared_edges = compatible_labels(f['pairs'],truth,hits,shared_memberships)
    membership = probe.track_memberships(hits,truth,shared_memberships)
    eligible = t[use]
    valid,_,switch = labels(dict(t=eligible),membership,truth,compatible)
    i,j = eligible[:,3:5].T
    shared_true = valid & (shared_edges[i] | shared_edges[j])
    groups = valid.astype(np.int64)+2*switch+2*shared_true
    f = {key:f[key] for key in ('pairs','p','cells','stereo')}
    # Identical shortlist for both paths. "global" denotes the old triplet scorer
    # when this packet is processed by the earlier reconstruction routine.
    packet = f,geo,drift,truth,hits,shared_memberships,baseline,core,local,local,owner,bridges
    return dict(x=features,group=groups,old=q[use]),packet,t,q,use


def model_head():
    return nn.Sequential(nn.Linear(16,32),nn.LayerNorm(32),nn.SiLU(),
                         nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))


def counts(group, accepted):
    return dict(zip(CLASSES,map(int,np.bincount(group[accepted],minlength=len(CLASSES)))))


def calibrate(group, old, prediction):
    """Maximize shared recall without exceeding the previous switch count."""
    baseline = counts(group,old>=probe.CONFIG.q_min)
    order = np.argsort(-prediction,kind='stable')
    scores = prediction[order]
    boundary = np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    switches = np.cumsum(group[order]==2)[boundary]
    shared = np.cumsum(group[order]==3)[boundary]
    eligible = np.flatnonzero(switches<=baseline['switch'])
    if not len(eligible):
        return 1.
    # Break ties with the largest accepted set at the permitted switch budget.
    index = eligible[np.flatnonzero(shared[eligible]==shared[eligible].max())[-1]]
    return float(scores[boundary[index]])


@torch.inference_mode()
def predict(head,x,device):
    return head(torch.as_tensor(x,device=device)).squeeze(1).sigmoid().cpu().numpy()


def train_head(train, val, device):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    x,g = train['x'],train['group']
    indices = [np.flatnonzero(g==i) for i in range(len(CLASSES))]
    assert min(map(len,indices))>0
    k = min(4096,len(indices[2]),len(indices[3]))
    head = model_head().to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.001)
    best,best_state,history = None,None,[]
    for epoch in range(1,EPOCHS+1):
        sample = rng.permutation(np.concatenate([rng.choice(i,k,replace=False) for i in indices]))
        head.train()
        for batch in np.array_split(sample,max(len(sample)//256,1)):
            sample_x = torch.as_tensor(x[batch],device=device)
            target = torch.as_tensor((g[batch]%2).astype(np.float32),device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(head(sample_x).squeeze(1),target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        q = predict(head,val['x'],device)
        cut = calibrate(val['group'],val['old'],q)
        accepted = counts(val['group'],q>=cut)
        quality = accepted['shared_true'],accepted['ordinary_true'],-accepted['other_negative'],-accepted['switch']
        history.append(dict(epoch=epoch,cut=cut,accepted=accepted))
        if best is None or quality>best:
            best = quality
            best_state = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
            selected = history[-1]
        if epoch%5==0:
            print('calibration',history[-1],flush=True)
    head.load_state_dict(best_state)
    return head.eval(),selected,history


def source_features(split,n,models,device,rng):
    src = probe.JointEventDataset(probe.DATA_ROOT,split)
    ds = probe.DeadtimeGraphDataset(src,probe.OVERLAY,probe.DATA_ROOT)
    ids = sorted(rng.choice(len(ds),n,replace=False))
    batches = []
    for k,i in enumerate(ids,1):
        g = ds[i]
        eid = int(g.event_id)
        with np.load(probe.DATA_ROOT/'events'/f'event_{eid:05d}.npz') as f:
            kept = ~np.isin(f['hit_id'],ds.events[str(eid)][0])
            assert np.array_equal(f['hit_id'][kept],g.hit_id.numpy())
            drift = f['d'][kept]
        data,*_ = extract(g,src.geometry,drift,ds.events[str(eid)][1],*models,device)
        batches.append(data)
        if k%32==0 or k==n:
            print(f'{split} {k}/{n}',flush=True)
    return {key:np.concatenate([b[key] for b in batches]) for key in batches[0]},[int(src.ids[i]) for i in ids]


def evaluate_g(out, plans, geo, models, head, cut, device):
    pending,partial = {},{}
    count = 0

    def drain():
        nonlocal count
        done,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            eid,arm,quality = pending.pop(future)
            methods = partial.setdefault(eid,{})
            methods[arm] = dict(result=future.result(),transition=quality)
            if len(methods)==2:
                probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,methods=partial.pop(eid)))
                count += 1
                if count%10==0:
                    print(f'G test {count}/100',flush=True)

    arms = base.ARMS[:2]
    with ProcessPoolExecutor(max_workers=4,initializer=make_worker) as pool:
        for name,ids in plans.items():
            todo = [i for i in ids if not (out/f'event_{i:05d}.json').exists()]
            count += len(ids)-len(todo)
            if not todo:
                continue
            frames = [read_events(base.ROOT/arm/name,todo) for arm in arms]
            for eid in todo:
                for arm,source in zip(arms,frames):
                    frame,_,shared = observed(source[eid])
                    d = frame.d.to_numpy()
                    graph = base.build_graph(frame.CellID.to_numpy(),d,frame.HitID.to_numpy(),geo,
                                             frame.TrkID.to_numpy(),eid)
                    data,packet,t,q,use = extract(graph,geo,d,shared,*models,device)
                    score = predict(head,data['x'],device)
                    accept = score>=cut
                    replacement = q.copy()
                    replacement[use] = np.where(accept,np.maximum(data['old'],probe.CONFIG.q_min),0.)
                    quality = dict(total=counts(data['group'],np.ones(len(score),bool)),
                                   old=counts(data['group'],data['old']>=probe.CONFIG.q_min),
                                   new=counts(data['group'],accept))
                    future = pool.submit(reconstruct,(*packet,[(t,q),(t,replacement)]))
                    pending[future] = eid,arm,quality
                    if len(pending)>=8:
                        drain()
        while pending:
            drain()

    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in plans.values() for eid in ids]
    rng = np.random.default_rng(SEED+1)
    draws = rng.integers(0,len(rows),(5000,len(rows)))
    stats = {}
    for arm in arms:
        pairs = [row['methods'][arm] for row in rows]
        buckets = {key:Counter() for key in ('total','old','new')}
        methods = {key:Counter() for key in NAMES}
        for row in pairs:
            for name in buckets:
                buckets[name].update(row['transition'][name])
            for name in methods:
                methods[name].update(row['result']['methods'][name]['seeds'])
            audits = row['result']['audits']
            assert audits['local_shared']['edges']==audits['global']['edges']<=probe.BUDGET
            assert all(a['fit_attempts']<=probe.CONFIG.fit_limit for a in audits.values())
        seeds = [[r['result']['methods'][i]['seeds'] for i in NAMES[1:3]] for r in pairs]
        delta = np.array([n.get('matched_tracks',0)-b.get('matched_tracks',0) for b,n in seeds])
        denom = np.array([b['truth_tracks'] for b,_ in seeds])
        stats[arm] = dict(transition=buckets,seeds=methods,
            fit_attempts={name:sum(row['result']['audits'][name]['fit_attempts'] for row in pairs) for name in NAMES[1:]},
            virtual=Counter({key:sum(row['result']['audits']['virtual_shared'][key] for row in pairs)
                             for key in ('virtual_tried','virtual_passed','virtual_truth_compatible','virtual_selected')}),
            new_minus_old_seed_ci_pp=np.quantile(100*delta[draws].sum(1)/denom[draws].sum(1),[.025,.975]).tolist())
    return stats


def main():
    make_worker()
    group = np.array([3,2,3,2]); old = np.array([.9,.1,.9,.9])
    assert calibrate(group,old,np.array([.9,.8,.7,.6]))==.7
    root = probe.DATA_ROOT.parent
    run = root/'joint_training/shared_with_d_20261128'
    frozen = (probe.WITH_D,run/'best_interaction_network_joint_no_time.pth',probe.T25)
    out = run/'local_triplet_head'
    out.mkdir(exist_ok=True)
    previous = json.loads((run/'g_local_shared/contract.json').read_text(encoding='utf-8'))
    source_path = base.OUT/'contract.json'
    source = json.loads(source_path.read_text(encoding='utf-8'))
    plans = {name:sorted(set(ids)-set(previous['plans'][name])) for name,ids in source['plans'].items()}
    assert sum(map(len,plans.values()))==100
    geom = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(geom)==source['geometry'] and probe.sha(frozen[0])==source['weight']
    manifest = dict(plans=plans,geometry=probe.sha(geom),train_events=TRAIN_EVENTS,calibration_events=CALIBRATION_EVENTS,
        epochs=EPOCHS,weights=[probe.sha(w) for w in frozen],overlay=probe.sha(probe.OVERLAY),
        code=probe.sha(Path(__file__)),source=probe.sha(source_path))
    contract = out/'contract.json'
    if contract.exists():
        assert json.loads(contract.read_text(encoding='utf-8'))==manifest
    else:
        probe.save_json(contract,manifest)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = tuple(probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device) for w in frozen[:2])
    models += (probe.init_model(probe.THead(),frozen[2],device),)
    weights = out/'local_triplet_head.pth'
    calibration = out/'calibration.json'
    if weights.exists() and calibration.exists():
        state = torch.load(weights,map_location='cpu',weights_only=True)
        head = model_head().to(device).eval()
        head.load_state_dict(state)
        fit = json.loads(calibration.read_text(encoding='utf-8'))
    else:
        rng = np.random.default_rng(SEED)
        train,train_ids = source_features('train',TRAIN_EVENTS,models,device,rng)
        val,val_ids = source_features('validation',CALIBRATION_EVENTS,models,device,rng)
        head,best,history = train_head(train,val,device)
        fit = dict(train_ids=train_ids,validation_ids=val_ids,selected=best,history=history,
                   train_total=counts(train['group'],np.ones(len(train['group']),bool)),
                   validation_total=counts(val['group'],np.ones(len(val['group']),bool)),
                   validation_old=counts(val['group'],val['old']>=probe.CONFIG.q_min))
        torch.save(head.state_dict(),weights)
        probe.save_json(calibration,fit)
    result = evaluate_g(out,plans,np.load(geom),models,head,fit['selected']['cut'],device)
    probe.save_json(out/'summary.json',dict(events=100,checkpoint=fit['selected'],results=result,
        arms={'mature':'stable two-stage','global':'old head on local shortlist',
              'local_shared':'new head on the same shortlist','virtual_shared':'new head with virtual connector'}))


if __name__=='__main__':
    main()
