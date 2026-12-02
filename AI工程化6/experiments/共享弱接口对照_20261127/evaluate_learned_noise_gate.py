"""Compare the same learned noise weights before messaging and before extraction."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import evaluate_noise_stress as stress


SEED = 20261130
METHODS = ('baseline','post','pre','pre_and_post')
STRENGTH = .75


def observable_features(g):
    x,edge = g.x.numpy(),g.edge_attr.numpy()
    a,b = g.edge_index.numpy()
    r = x[:,2]
    d = x[:,3]
    stereo = x[:,10].astype(bool)
    xy = edge[:,1]*800
    finite = edge[:,4]*800
    dr = edge[:,0]*800
    # Count the evidence for neighbours on both radial sides. Distances at
    # finite common z supply complementary evidence for the stereo wires.
    columns = [r,d,stereo,np.abs(x[:,11])]
    for dist in (xy,finite):
        for cut in (12.,24.,42.):
            near = (dist>0.001)&(dist<=cut)
            for use in (near,near&(dr>2),near&(dr<-2),near&(stereo[a]!=stereo[b]),
                        near&(np.abs(edge[:,7])<=.15)):
                count = np.bincount(a[use],minlength=len(x))
                columns.append(np.log1p(count))
    return np.column_stack(columns).astype(np.float32)


def build(frame,geometry):
    cells = frame.CellID.to_numpy(np.int64)
    truth = frame.TrkID.to_numpy(np.int64)
    d = frame.d.to_numpy()
    return stress.base.build_graph(cells,d,frame.HitID.to_numpy(np.int64),geometry,truth,
                                   int(frame.EvtID.iloc[0])),d


def classifier():
    return nn.Sequential(nn.Linear(34,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))


@torch.inference_mode()
def predict(head,x,device):
    return head(torch.as_tensor(x,device=device)).flatten().sigmoid().cpu().numpy()


def fit(train,val,device):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    head = classifier().to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.0001)
    x,y = train
    by_class = [np.flatnonzero(y==c) for c in (False,True)]
    val_x,val_y = val
    history,best,best_state = [],None,None
    for epoch in range(1,21):
        head.train()
        n = min(map(len,by_class))
        sample = rng.permutation(np.concatenate([rng.choice(ix,n,replace=False) for ix in by_class]))
        for batch in np.array_split(sample,max(1,len(sample)//768)):
            z = torch.as_tensor(x[batch],device=device)
            target = torch.as_tensor(y[batch].astype(np.float32),device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(head(z).flatten(),target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        p = predict(head,val_x,device)
        cut = [float(np.quantile(p[(val_x[:,2]==k)&~val_y],.99,method='higher')) for k in (0,1)]
        flagged = p>np.asarray(cut)[val_x[:,2].astype(int)]
        row = dict(epoch=epoch,thresholds=cut,noise_flagged=int((flagged&val_y).sum()),
                   physical_flagged=int((flagged&~val_y).sum()))
        history.append(row)
        key = row['noise_flagged'],-row['physical_flagged']
        if best is None or key>best:
            best = key
            best_state = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
            selected = row
        if epoch%5==0:
            print('calibration',row,flush=True)
    head.load_state_dict(best_state)
    return head.eval(),dict(selected=selected,history=history,
                           signal_hits=int((~val_y).sum()),noise_hits=int(val_y.sum()))


@torch.inference_mode()
def score(model,g,device,source_weight=None):
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        if source_weight is None:
            p = model(g.x,g.edge_index,g.edge_attr).sigmoid().float()
        else:
            h = g.x
            a,b = g.edge_index
            for _ in range(model.n_passes-1):
                messages = h.new_zeros((len(h),model.hidden),dtype=torch.float32)
                for lo in range(0,len(a),model.chunk_size):
                    part = slice(lo,lo+model.chunk_size)
                    src,dst = a[part],b[part]
                    effect = model.relational_model(torch.cat((h[src],h[dst],g.edge_attr[part]),1))
                    messages.index_add_(0,dst,effect.float()*source_weight[src,None])
                h = h+model.object_model(torch.cat((h,messages),1))
            p = torch.cat([model._classify(h,g.edge_index[:,lo:lo+model.chunk_size],
                    g.edge_attr[lo:lo+model.chunk_size]) for lo in range(0,len(a),model.chunk_size)]).sigmoid().float()
    half = len(p)//2
    return ((p[:half]+p[half:])*.5).cpu().numpy()


def decode(packets):
    return {name:stress.evaluate((item,))['baseline_clean'] for name,item in zip(METHODS,packets)}


def main():
    base = stress.base
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/noise_stress_20261129'
    src = json.loads((root/'contract.json').read_text(encoding='utf-8'))
    out = root/'learned_gate'
    out.mkdir(exist_ok=True)
    geometry_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(geometry_path)==src['geometry'] and probe.sha(probe.WITH_D)==src['weights'][0]
    geo = np.load(geometry_path)
    paths = {f:stress.ROOT/f for f in src['plans']}
    rng = np.random.default_rng(SEED)
    plan = {}
    test = src['plans']
    for i,(name,path) in enumerate(paths.items()):
        stats = path.stat()
        assert [stats.st_size,stats.st_mtime_ns]==src['files'][name]
        all_ids = np.arange(i*1000,(i+1)*1000)
        picked = rng.choice(np.setdiff1d(all_ids,test[name]),36,replace=False)
        plan[name] = dict(train=sorted(picked[:30].tolist()),validation=sorted(picked[30:].tolist()))
    contract = dict(code=probe.sha(Path(__file__)),stress=probe.sha(root/'contract.json'),
                    plan=plan,test=test,strength=STRENGTH)
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights,calibration = out/'head.pth',out/'calibration.json'
    if weights.exists() and calibration.exists():
        head = classifier().to(device).eval()
        head.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
        cal = json.loads(calibration.read_text(encoding='utf-8'))
    else:
        arrays = {k:[] for k in ('train','validation')}
        for name,path in paths.items():
            spec = plan[name]
            events = stress.read_events(path,spec['train']+spec['validation'])
            for split,ids in spec.items():
                for eid in ids:
                    _,frame,_ = stress.observed_pair(events[eid])
                    g,_ = build(frame,geo)
                    arrays[split].append((observable_features(g),g.truth.numpy()<0))
            print('prepared',name,flush=True)
        (train,val) = [tuple(np.concatenate(col) for col in zip(*arrays[k])) for k in arrays]
        head,cal = fit(train,val,device)
        torch.save(head.state_dict(),weights)
        probe.save_json(calibration,cal)
    cuts = np.asarray(cal['selected']['thresholds'])
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending = {}
    done_count = 0
    checked_parity = False

    def drain():
        nonlocal done_count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for f in ready:
            eid,gate = pending.pop(f)
            result = f.result()
            prior = json.loads((root/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            assert prior['methods']['baseline_noisy']['seeds']==result['baseline']['seeds']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,gate=gate,methods=result))
            done_count += 1
            if done_count%10==0:
                print(f'test {done_count}/100',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,path in paths.items():
            ids = [eid for eid in test[name] if not (out/f'event_{eid:05d}.json').exists()]
            done_count += len(test[name])-len(ids)
            if not ids:
                continue
            for eid,frame in sorted(stress.read_events(path,ids).items()):
                _,frame,_ = stress.observed_pair(frame)
                g,d = build(frame,geo)
                features = observable_features(g)
                pnoise = predict(head,features,device)
                cut = cuts[features[:,2].astype(int)]
                strength = np.clip((pnoise-cut)/np.maximum(1-cut,1e-8),0,1)
                reliability = (1-STRENGTH*strength).astype(np.float32)
                noise = g.truth.numpy()<0
                gate = dict(signal=int((~noise).sum()),noise=int(noise.sum()),
                            flagged_signal=int(((strength>0)&~noise).sum()),flagged_noise=int(((strength>0)&noise).sum()))
                pairs = g.edge_index[:,:g.num_edges//2].numpy()
                assert np.array_equal(pairs,g.edge_index[:,g.num_edges//2:].flip(0).numpy())
                cells,stereo,truth = (x.numpy() for x in (g.cell_id,g.stereo,g.truth))
                f = dict(pairs=pairs,cells=cells,stereo=stereo)
                a,b = pairs
                edge_weight = reliability[a]*reliability[b]
                g = g.to(device)
                ordinary = score(model,g,device)
                if not checked_parity:
                    unit = torch.ones(len(reliability),device=device)
                    assert np.allclose(ordinary,score(model,g,device,unit),atol=.001,rtol=0)
                    checked_parity = True
                early = score(model,g,device,torch.as_tensor(reliability,device=device))
                scores = (ordinary,ordinary*edge_weight,early,early*edge_weight)
                packets = [(dict(f,p=p),geo[cells],d,truth) for p in scores]
                pending[pool.submit(decode,packets)] = eid,gate
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in test.values() for eid in ids]
    assert len(rows)==100
    methods = {}
    draws = np.random.default_rng(SEED).integers(0,len(rows),(10000,len(rows)))
    for method in METHODS:
        # Reuse the unchanged stress-test aggregation, which expects three keys.
        renamed = [dict(methods={k:r['methods'][method] for k in stress.NAMES}) for r in rows]
        methods[method] = stress.summarize(renamed)['baseline_clean']
        counts = np.array([[r['methods'][method]['seeds']['matched_tracks']-
                            r['methods']['baseline']['seeds']['matched_tracks'],
                            r['methods']['baseline']['seeds']['truth_tracks']] for r in rows])
        pooled = counts[draws].sum(1)
        methods[method]['paired_seed_efficiency_ci_pp'] = np.quantile(100*pooled[:,0]/pooled[:,1],[.025,.975]).tolist()
    gate_totals = {k:sum(r['gate'][k] for r in rows) for k in rows[0]['gate']}
    probe.save_json(out/'summary.json',dict(events=len(rows),methods=methods,gate=gate_totals,calibration=cal['selected']))


if __name__=='__main__':
    main()
