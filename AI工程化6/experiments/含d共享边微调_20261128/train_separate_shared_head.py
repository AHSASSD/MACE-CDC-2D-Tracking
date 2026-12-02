"""Train only shared compatibility on frozen epoch-126 edge features."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import JointInteractionNetwork, save_json, sha
from deadtime_graph import DeadtimeGraphDataset
from server_runtime import dataset

SEED = 20261129
BUDGET = 32


def classifier():
    return nn.Sequential(nn.Linear(130,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1))


@torch.inference_mode()
def encode(model,g,device):
    g = g.to(device)
    half = g.num_edges//2
    pair = g.edge_index[:,:half]
    if not torch.equal(pair,g.edge_index[:,half:].flip(0)):
        raise ValueError('Expected mirrored edges')
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        h = g.x
        for _ in range(model.n_passes-1):
            h = model._message(h,g.edge_index,g.edge_attr)
        packs = []
        for lo in range(0,half,model.chunk_size):
            idx = torch.arange(lo,min(lo+model.chunk_size,half),device=device)
            parts, scores = [],[]
            for ids in (idx,idx+half):
                a,b = g.edge_index[:,ids]
                edge = g.edge_attr[ids]
                e = model.relational_model(torch.cat((h[a],h[b],edge),1))
                z = model.edge_classifier[:2](e)
                kind = (edge[:,9]+edge[:,10]).long()
                p = model.edge_classifier[-1](z).gather(1,kind[:,None]).flatten().sigmoid()
                parts.append(z)
                scores.append(p)
            p = (scores[0].float()+scores[1].float())*.5
            distance = g.edge_attr[idx,4]*800
            # Same frozen scores define the existing core and weak candidate pool.
            keep = (p>=.15)&(p<.575)&(distance<=80)
            y = g.y[idx].long()+g.shared_only[idx].long()
            x = torch.cat(((parts[0]+parts[1])*.5,p[:,None],distance[:,None]/80),1)
            packs.append((x[keep].half().cpu().numpy(),y[keep].byte().cpu().numpy()))
    return np.concatenate([p[0] for p in packs]),np.concatenate([p[1] for p in packs])


def cache_split(root,overlay,split,n,model,device,rng,out):
    path = out/(split+'_features.npz')
    if path.exists():
        with np.load(path) as f:
            return f['x'],f['y'],f['offset']
    source = DeadtimeGraphDataset(dataset(root,split),overlay,root)
    indices = sorted(rng.choice(len(source),n,replace=False))
    xs,ys,offset,events = [],[],[0],[]
    for count,index in enumerate(indices,1):
        g = source[int(index)]
        events.append(int(g.event_id))
        x,y = encode(model,g,device)
        if split=='train':
            # Store all rare positives and bounded samples from both negative classes.
            group = [np.flatnonzero(y==j) for j in (0,1,2)]
            keep = np.concatenate([rng.choice(ids,min(len(ids),cap),replace=False)
                                   for ids,cap in zip(group,(160,96,128))])
            x,y = x[keep],y[keep]
        xs.append(x)
        ys.append(y)
        offset.append(offset[-1]+len(y))
        if count%64==0 or count==n:
            print(f'{split} features {count}/{n}',flush=True)
    x,y,offset = np.concatenate(xs),np.concatenate(ys),np.asarray(offset)
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,x=x,y=y,offset=offset,events=events)
    path.with_suffix('.tmp').replace(path)
    return x,y,offset


def ranking(y,offset,score):
    total = np.zeros(3,dtype=np.int64)
    for lo,hi in zip(offset[:-1],offset[1:]):
        ids = np.argsort(-score[lo:hi],kind='stable')[:BUDGET]
        total += np.bincount(y[lo:hi][ids],minlength=3)
    return dict(zip(('false','ordinary','shared'),map(int,total)))


@torch.inference_mode()
def evaluate(head,data,device):
    x,y,offset = data
    # Reuse all held-out scores in one pass, then keep the same budget per event.
    pred = np.concatenate([head(torch.as_tensor(b,device=device,dtype=torch.float32)).flatten().cpu().numpy()
                          for b in np.array_split(x,max(1,len(x)//32768))])
    return ranking(y,offset,pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('dataset','overlay','initial','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    sizes = (16,8,8) if args.smoke else (1600,192,192)
    contract = dict(weights=sha(args.initial),overlay=sha(args.overlay),code=sha(Path(__file__)),
                    sizes=list(sizes),budget=BUDGET,epochs=args.epochs,
                    final_layer='frozen ordinary head plus independently trained shared head')
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        save_json(manifest,contract)
    model = JointInteractionNetwork(chunk_size=32768)
    model.load_state_dict(torch.load(args.initial,map_location='cpu',weights_only=True))
    model.to(device).eval().requires_grad_(False)
    train,val,test = (cache_split(args.dataset,args.overlay,s,n,model,device,np.random.default_rng(SEED+j),out)
                      for j,(s,n) in enumerate(zip(('train','validation','test'),sizes)))
    del model
    head = classifier().to(device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    baseline = ranking(val[1],val[2],val[0][:,128])
    x,y,_ = train
    groups = [np.flatnonzero(y==i) for i in range(3)]
    steps = max(8,min(300,int(np.ceil(len(groups[2])/256))))
    if not all(len(g) for g in groups):
        raise ValueError('Training candidates must include all three edge classes')
    state_path = out/'training_state.pth'
    history, best, start = [],None,1
    if state_path.exists():
        state = torch.load(state_path,map_location=device,weights_only=True)
        history,best,start = state['history'],state['best'],state['epoch']+1
        head.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
    for epoch in range(start,args.epochs+1):
        rng = np.random.default_rng(SEED+epoch)
        head.train()
        losses = []
        for _ in range(steps):
            ix = rng.permutation(np.concatenate([rng.choice(g,256,replace=len(g)<256) for g in groups]))
            samples = torch.as_tensor(x[ix],device=device,dtype=torch.float32)
            target = torch.as_tensor(y[ix]==2,device=device,dtype=torch.float32)
            loss = nn.functional.binary_cross_entropy_with_logits(head(samples).flatten(),target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        val_score = evaluate(head,val,device)
        quality = (val_score['false']<=baseline['false'],val_score['shared'],-val_score['false'])
        row = dict(epoch=epoch,loss=float(np.mean(losses)),validation=val_score)
        history.append(row)
        if best is None or quality>tuple(best['quality']):
            best = dict(row,quality=list(quality))
            torch.save(head.state_dict(),out/'best_shared_head.tmp')
            (out/'best_shared_head.tmp').replace(out/'best_shared_head.pth')
        torch.save(dict(epoch=epoch,model=head.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best),
                   state_path.with_suffix('.tmp'))
        state_path.with_suffix('.tmp').replace(state_path)
        save_json(out/'history.json',dict(baseline=baseline,best=best,epochs=history))
        print(json.dumps(row),flush=True)
    head.load_state_dict(torch.load(out/'best_shared_head.pth',map_location=device,weights_only=True))
    head.eval()
    save_json(out/'evaluation.json',dict(best=best,validation_baseline=baseline,
              test_baseline=ranking(test[1],test[2],test[0][:,128]),test_shared_head=evaluate(head,test,device),
              test_candidates=dict(zip(('false','ordinary','shared'),map(int,np.bincount(test[1],minlength=3))))))


if __name__=='__main__':
    main()
