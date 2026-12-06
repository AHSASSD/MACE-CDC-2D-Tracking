"""Train a small weak-interface head and compare on identical candidate pools."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data

import run_probe as probe

OUT = Path(__file__).parent / 'local_head'
SEED = 20261128
CUT = probe.CONFIG.q_min
EPOCHS = 20
N_TRAIN, N_VALID, N_TEST = 64, 16, 20


def geometry_features(f, t, q, geo, core, no_d):
    a, center, b, i, j = t.T
    xy = geo[:, :2]
    ends = np.stack((a,b), axis=1)
    edges = np.stack((i,j), axis=1)
    side = xy[ends] - xy[center, None]
    lengths = np.linalg.norm(side, axis=2)
    radius = np.linalg.norm(xy, axis=1)
    cosine = -(side[:,0]*side[:,1]).sum(1) / np.maximum(lengths.prod(1), 1.e-8)
    span = np.linalg.norm(xy[a]-xy[b], axis=1)
    bend = 100*np.abs(side[:,0,0]*side[:,1,1] - side[:,0,1]*side[:,1,0]) / np.maximum(lengths.prod(1)*span, 1.e-6)
    degree = np.bincount(f['pairs'][:,core].ravel(), minlength=len(xy))
    observed = np.zeros((len(xy),len(xy),2), np.float32)
    u,v = f['pairs']
    observed[u,v,0] = observed[v,u,0] = f['p']
    observed[u,v,1] = observed[v,u,1] = no_d
    stereo = f['stereo']
    s = observed[:,stereo,0]
    best_s = s.max(1, initial=0.)
    shared_s = (np.minimum(s[a],s[b])).max(1, initial=0.)
    legs = [np.sort(v, axis=1) for v in (
        lengths/80, np.abs(radius[ends]-radius[center,None])/80, f['p'][edges],
        no_d[edges], np.log1p(degree[ends]), best_s[ends])]
    # Symmetric in the endpoints. A wire's measured drift distance does not
    # constrain the suppressed particle directly; frozen scores retain context.
    return np.column_stack((logit(np.clip(q, 1.e-4, 1.-1.e-4)),
                            radius[center]/400, cosine, np.minimum(bend, 4), span/160,
                            np.log1p(degree[center]), best_s[center], shared_s,
                            observed[a,b], *legs)).astype(np.float32)


def labels(t, members, compatible, shared):
    a,c,b,i,j = t.T
    positive = np.zeros(len(t), bool)
    for tid in members[c].T:
        positive |= (tid >= 0) & (members[a] == tid[:,None]).any(1) & (members[b] == tid[:,None]).any(1)
    shared_positive = positive & (shared[i] | shared[j])
    switch = ~positive & compatible[i] & compatible[j]
    return np.where(shared_positive, 2, np.where(positive, 1, np.where(switch, 3, 0))).astype(np.int8)


def sample_event(row, rng):
    target = row['labels']
    sampled = []
    for kind, cap in enumerate((384, 256, 384, 384)):
        ix = np.flatnonzero(target == kind)
        if len(ix) > cap:
            if kind == 0:
                hard = ix[np.argsort(-row['teacher'][ix], kind='stable')[:cap//2]]
                ix = np.r_[hard, rng.choice(np.setdiff1d(ix,hard), cap-len(hard), replace=False)]
            else:
                ix = rng.choice(ix, cap, replace=False)
        sampled.append(ix)
    ix = np.concatenate(sampled)
    center = row['center'][ix]
    y = target[ix]
    scores = row['teacher'][ix]
    pairs = []
    for c in np.unique(center[np.isin(y,[1,2])]):
        plus = np.flatnonzero((center == c) & (y == 2))
        if not len(plus):
            plus = np.flatnonzero((center == c) & (y == 1))
        minus = np.flatnonzero((center == c) & (y == 3))
        if not len(minus):
            minus = np.flatnonzero((center == c) & (y == 0))
        if not len(minus):
            continue
        minus = minus[np.argsort(-scores[minus], kind='stable')[:4]]
        plus = rng.choice(plus, min(8,len(plus)), replace=False)
        pairs.extend(zip(np.repeat(plus,len(minus)),np.tile(minus,len(plus))))
    return row['x'][ix], y, np.asarray(pairs, dtype=np.int64).reshape(-1,2)


def model_head(width):
    return nn.Sequential(nn.Linear(width,48), nn.LayerNorm(48), nn.SiLU(),
                         nn.Linear(48,48), nn.SiLU(), nn.Linear(48,1), nn.Flatten(0,1))


def pool_metrics(y, q):
    return {str(k): [int(((y == k) & (q >= CUT)).sum()), int((y == k).sum())] for k in range(4)}


def calibrate(raw, y, teacher):
    """Pick the train-validation cut within both T25 false-acceptance counts."""
    levels, inverse = np.unique(raw, return_inverse=True)
    counts = np.array([np.bincount(inverse[y == k], minlength=len(levels)) for k in range(4)])
    kept = np.cumsum(counts[:,::-1],axis=1)[:,::-1]
    feasible = np.flatnonzero((kept[0] <= ((y == 0) & (teacher >= CUT)).sum())
                              & (kept[3] <= ((y == 3) & (teacher >= CUT)).sum()))
    cut = float(levels[feasible[0]]) if len(feasible) else float(np.nextafter(levels[-1], np.float32(np.inf)))
    return cut, pool_metrics(y, map_scores(raw,cut))


def map_scores(raw, threshold):
    # Use the calibrated acceptance mask explicitly at floating-point boundaries.
    q = expit(raw.astype(np.float64)-threshold+logit(CUT))
    return np.where(raw >= threshold, np.maximum(q,CUT), np.minimum(q,np.nextafter(CUT,0.)))


def choose_events(sources, datasets):
    rng = np.random.default_rng(SEED)
    old_confirmation = json.loads((probe.HERE/'confirmation'/'contract.json').read_text(encoding='utf-8'))['ids']
    exclude = set(probe.REPRESENTATIVE + old_confirmation)
    result = {}
    for split, n in [('train',N_TRAIN), ('validation',N_VALID), ('test',N_TEST)]:
        available = [i for i,eid in enumerate(sources[split].ids) if eid not in exclude]
        if split == 'test':
            pick = rng.choice(available,n,replace=False)
        else:
            # Enrich only development samples; test events retain original occupancy mix.
            shared = [i for i in available if len(datasets[split].events[str(sources[split].ids[i])][1]) >= 2]
            focus = rng.choice(shared, n*3//4, replace=False)
            pick = np.r_[focus,rng.choice(np.setdiff1d(available,focus),n-len(focus),replace=False)]
        result[split] = sorted((int(sources[split].ids[i]), int(i)) for i in pick)
    assert len({eid for entries in result.values() for eid,_ in entries}) == N_TRAIN+N_VALID+N_TEST
    return result


@torch.no_grad()
def prepare(dataset, index, geometry, models, device):
    graph = dataset[index]
    truth = graph.truth.numpy()
    d = graph.x[:,3].numpy()*10
    geo = geometry[graph.cell_id.numpy()]
    members = probe.track_memberships(graph.hit_id.numpy(),truth,dataset.events[str(int(graph.event_id))][1])
    half = graph.num_edges//2
    shared = graph.shared_only.numpy()[:half]
    with_d, without_d, teacher = models
    f = probe.encode(with_d,graph,device,threshold=0.)
    with torch.autocast(device.type, enabled=device.type=='cuda'):
        p = probe.forward_edge_logits(without_d,graph,without_d=True).sigmoid().float().cpu().numpy()
    no_d = (p[:half]+p[half:])/2
    assert f['pairs'].shape[1] == len(no_d)
    baseline, _ = probe.axial_two_pass(geo,d,f['pairs'],f['p'])
    core, shortlist, _ = probe.candidates(f,geo,baseline,no_d)
    t,q = probe.score_t(f,np.r_[np.flatnonzero(core),shortlist],len(geo),teacher,device,axial_only=True)
    weak = np.zeros(half,bool)
    weak[shortlist] = True
    local = weak[t[:,3]] | weak[t[:,4]]
    u,v = f['pairs']
    compatible = ((members[u,:,None] == members[v,None,:]) & (members[u,:,None]>=0)).any((1,2))
    t_local = t[local]
    row = dict(x=geometry_features(f,t_local,q[local],geo,core,no_d), labels=labels(t_local,members,compatible,shared),
               teacher=q[local], center=t_local[:,1])
    pack = f,geo,d,baseline,core,shortlist,t,q,local,truth,members,compatible,shared
    return row,pack


@torch.no_grad()
def predict_head(model, norma, row):
    return model((torch.from_numpy(row['x'])-norma[0])/norma[1]).numpy()


def train(train_rows, valid_rows):
    rng = np.random.default_rng(SEED)
    samples = [sample_event(row,rng) for row in train_rows]
    x = torch.from_numpy(np.concatenate([s[0] for s in samples]))
    center,std = x.mean(0), x.std(0).clamp_min(.01)
    norma = (center,std)
    kind = torch.from_numpy(np.concatenate([s[1] for s in samples]).astype(np.int64))
    target = ((kind == 1) | (kind == 2)).float()
    offsets = np.cumsum([0]+[len(s[0]) for s in samples[:-1]])
    pairs = torch.from_numpy(np.concatenate([s[2]+i for s,i in zip(samples,offsets)]))
    assert len(pairs) and bool((target[pairs[:,0]] > target[pairs[:,1]]).all())
    weight = torch.tensor([.32,.32,.22,.14])/torch.bincount(kind,minlength=4).clamp_min(1)*len(kind)
    x = (x-center)/std
    model = model_head(x.shape[1])
    optim = torch.optim.AdamW(model.parameters(),lr=.001)
    history = []
    y_val = np.concatenate([r['labels'] for r in valid_rows])
    q_val = np.concatenate([r['teacher'] for r in valid_rows])
    teacher_metrics = pool_metrics(y_val,q_val)
    valid = dict(x=np.concatenate([r['x'] for r in valid_rows]))
    best = None
    for epoch in range(1,EPOCHS+1):
        model.train()
        losses = []
        for ix in torch.randperm(len(x)).split(512):
            ranking = pairs[torch.randint(len(pairs),(256,))]
            logits = model(x[ix])
            paired = model(x[ranking.flatten()]).reshape(-1,2)
            bce = F.binary_cross_entropy_with_logits(logits,target[ix],weight=weight[kind[ix]])
            loss = bce + .25*F.softplus(paired[:,1]-paired[:,0]).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        raw = predict_head(model.eval(),norma,valid)
        threshold, counts = calibrate(raw,y_val,q_val)
        # Shared and ordinary groups carry equal weight in checkpoint selection.
        utility = sum(counts[str(k)][0]/max(1,counts[str(k)][1]) for k in (1,2))
        record = dict(epoch=epoch, loss=float(np.mean(losses)), threshold=threshold, calibration=counts, objective=utility)
        history.append(record)
        if best is None or utility > best['objective']:
            best = dict(record)
            torch.save(dict(state=model.state_dict(), center=center, std=std,
                            threshold=threshold,width=x.shape[1], epoch=epoch), OUT/'local_head.pth')
        print(f'epoch {epoch}/{EPOCHS} loss={record["loss"]:.4f} validation={counts}', flush=True)
    probe.save_json(OUT/'training.json',dict(history=history,best=best,teacher_validation=teacher_metrics,
                   label_groups=['ordinary_negative','ordinary_positive','shared_positive','false_switch'],
                   train_sample_count=torch.bincount(kind,minlength=4).tolist(), pairs=len(pairs),
                   parameters=sum(p.numel() for p in model.parameters())))


def track_signature(tracks):
    return tuple((tuple(row['indices']),tuple(row['fit']),row.get('origin')) for row in tracks)


def decode(pack,row,q_local):
    f,geo,d,baseline,core,shortlist,t,q,local,truth,members,compatible,shared = pack
    focus = {tuple(map(int,e)) for e in f['pairs'][:,shortlist].T}
    data = Data(wire_x=torch.tensor(geo[:,0]),wire_y=torch.tensor(geo[:,1]),drift_d=torch.tensor(d),
                edge_index=torch.tensor(f['pairs']),num_nodes=len(geo))
    base = probe.finish(baseline,f,geo,d,truth)
    eligible = {int(tid) for tid,n in zip(*np.unique(truth[~f['stereo']],return_counts=True)) if tid>=0 and n>=5}
    missed = sorted(eligible-set(base['found']))
    methods = {'A':base}
    interface = {}
    outputs = {track_signature(baseline):base}
    for name, value in [('T25',q[local]),('local_head',q_local)]:
        started = perf_counter()
        scores = q.astype(np.float64,copy=True)
        scores[local] = value
        paths,diag = probe.path_hypotheses(f,t,scores,geo,probe.CONFIG,seed_edges=focus)
        fitted = []
        for path in paths:
            candidate = probe.fit_path(data,path['path'],f['p'],probe.CONFIG)
            if candidate and candidate['accepted_geometry']:
                fitted.append(dict(candidate,origin='weak_junction'))
        selected = probe.arbitrate(baseline,fitted,f,geo,d,False)
        key = track_signature(selected)
        if key not in outputs:
            outputs[key] = probe.finish(selected,f,geo,d,truth)
        methods[name] = dict(outputs[key],decode_seconds=perf_counter()-started)
        interface[name] = probe.audit(f,truth,members,compatible,shared,core,shortlist,t,scores,paths,fitted,selected,missed)
        interface[name]['search'] = diag
    methods['A']['decode_seconds'] = 0.
    return dict(methods=methods,interface=interface,baseline_missed=missed,
                shared_pairs=int(shared.sum()),pool={name:pool_metrics(row['labels'], scores) for name,scores in
                [('T25',row['teacher']),('local_head',q_local)]})


def summarize(rows):
    result = {'events':len(rows),'baseline_missed':sum(len(r['baseline_missed']) for r in rows),'methods':{}}
    for name in ('A','T25','local_head'):
        seed = Counter()
        methods = [r['methods'][name] for r in rows]
        for item in methods:
            seed.update(item['seeds'])
        entry = dict(tracks=probe.summarize([i['counts'] for i in methods]),seeds=dict(seed),
                     correct_axial_lost=sum(len(set(r['methods']['A']['correct_axial'])-set(m['correct_axial'])) for r,m in zip(rows,methods)),
                     gained=sum(len(set(m['found'])-set(r['methods']['A']['found'])) for r,m in zip(rows,methods)),
                     lost=sum(len(set(r['methods']['A']['found'])-set(m['found'])) for r,m in zip(rows,methods)))
        if name != 'A':
            audit = [a for r in rows for a in r['interface'][name]['missed'].values()]
            entry.update(pool=np.sum([[r['pool'][name][str(k)] for k in range(4)] for r in rows],axis=0).tolist(),
                         missed_with_path=sum(a['path'] for a in audit), missed_with_fit=sum(a['fit'] for a in audit),
                         missed_with_selected=sum(a['selected'] for a in audit))
        result['methods'][name] = entry
    return result


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    guard = threadpool_limits(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(exist_ok=True)
    sources = {s:probe.JointEventDataset(probe.DATA_ROOT,s) for s in ('train','validation','test')}
    datasets = {s:probe.DeadtimeGraphDataset(ds,probe.OVERLAY,probe.DATA_ROOT) for s,ds in sources.items()}
    plan = choose_events(sources,datasets)
    manifest = dict(ids={key:[eid for eid,_ in entries] for key,entries in plan.items()}, seed=SEED,
                    epochs=EPOCHS, device=str(device), hashes={p.name:probe.sha(p) for p in (
                        Path(__file__),probe.HERE/'run_probe.py',probe.OVERLAY,
                        Path(probe.path_hypotheses.__code__.co_filename))},
                    models={k:probe.sha(p) for k,p in [('with_d',probe.WITH_D),('no_d',probe.NO_D),('T25',probe.T25)]})
    contract = OUT/'contract.json'
    if contract.exists():
        assert json.loads(contract.read_text(encoding='utf-8')) == manifest, 'Run contract changed'
    else:
        probe.save_json(contract,manifest)
    models = [probe.init_model(m,w,device) for m,w in (
        (probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D),
        (probe.JointInteractionNetwork(chunk_size=65536),probe.NO_D),(probe.THead(),probe.T25))]
    geometry = sources['test'].geometry
    if not (OUT/'training.json').exists():
        development = {}
        for key in ('train','validation'):
            directory = OUT/key
            directory.mkdir(exist_ok=True)
            rows = []
            for j,(eid,index) in enumerate(plan[key],1):
                fpath = directory/f'{eid:05d}.npz'
                if fpath.exists():
                    with np.load(fpath) as cached:
                        row = {k:cached[k] for k in cached.files}
                else:
                    row,_ = prepare(datasets[key],index,geometry,models,device)
                    tmp = fpath.with_suffix('.tmp')
                    with tmp.open('wb') as stream:
                        np.savez_compressed(stream,**row)
                    tmp.replace(fpath)
                rows.append(row)
                if j % 8 == 0:
                    print(f'{key} features {j}/{len(plan[key])}',flush=True)
            development[key] = rows
        train(development['train'],development['validation'])
    saved = torch.load(OUT/'local_head.pth',map_location='cpu',weights_only=True)
    model = model_head(saved['width'])
    model.load_state_dict(saved['state'])
    model.eval()
    norma = saved['center'],saved['std']
    lookup = {int(eid):(key,i) for key,ds in sources.items() for i,eid in enumerate(ds.ids)}
    for key,ids in [('replay',probe.REPRESENTATIVE),('test',manifest['ids']['test'])]:
        directory = OUT/key
        directory.mkdir(exist_ok=True)
        rows = []
        for j,eid in enumerate(ids,1):
            fpath = directory/f'event_{eid:05d}.json'
            if fpath.exists():
                result = json.loads(fpath.read_text(encoding='utf-8'))
            else:
                split,index = lookup[eid]
                row,pack = prepare(datasets[split],index,geometry,models,device)
                result = decode(pack,row,map_scores(predict_head(model,norma,row),saved['threshold']))
                probe.save_json(fpath,result)
            rows.append(result)
            print(f'{key} {j}/{len(ids)} event={eid}',flush=True)
        probe.save_json(directory/'summary.json',summarize(rows))


if __name__ == '__main__':
    main()
