"""Train/evaluate a small shared-triplet head, or track an observed event."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from shared_triplets import ROOT, THead, encode, labels, paths, probabilities, tend, track_memberships
from common import DATA_ROOT, JointEventDataset, JointInteractionNetwork, build_graph, save_json, sha
from deadtime_graph import DeadtimeGraphDataset

HERE = Path(__file__).resolve().parent
OVERLAY = ROOT/'deadtime_overlay_100ns_20261126.json'
WEIGHTS = HERE/'weights'


def choose(indices, limit, rng):
    return rng.choice(indices, limit, replace=False) if len(indices) > limit else indices


def sample(f, y, shared, switch, rng):
    ordinary = choose(np.flatnonzero(y & ~shared), 896, rng)
    shared_pos = choose(np.flatnonzero(shared), 640, rng)
    crossed = choose(np.flatnonzero(switch), 640, rng)
    neg = np.flatnonzero(~y & ~switch)
    i, j = f['t'][neg, 3:5].T
    edge_min = np.minimum(f['p'][i], f['p'][j])
    top = neg[np.argsort(-edge_min, kind='stable')[:2048]]
    return np.unique(np.r_[ordinary, shared_pos, crossed, choose(neg,512,rng), choose(top,512,rng)])


def make_data(dataset, ids, backbone, device, name, *, without_d=True):
    rows = []
    for n, index in enumerate(ids, 1):
        g = dataset[int(index)]
        f, keep = encode(backbone, g, device, without_d=without_d)
        owner = g.truth.numpy()
        eid = int(g.event_id)
        members = track_memberships(g.hit_id.numpy(), owner, dataset.events[str(eid)][1])
        compat = g.y.numpy().astype(bool)
        y, shared, switch = labels(f, members, owner, compat[keep])
        shared_edges = g.shared_only.numpy()[:len(compat)//2]
        rows.append(dict(f=f,y=y,shared=shared,switch=switch,members=members,eid=eid,
                         hits=g.hit_id.numpy(), candidate_shared=int(shared_edges[keep].sum()),
                         full_shared=int(shared_edges.sum()), stereo=g.stereo.numpy(),
                         owner=owner))
        if n % 16 == 0 or n == len(ids):
            print(f'{name} features {n}/{len(ids)}', flush=True)
    return rows


def train_head(train, n_epochs, device, rng):
    head = THead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, n_epochs+1):
        head.train()
        losses = []
        for i in rng.permutation(len(train)):
            row = train[i]
            f, y = row['f'], row['y']
            index = sample(f, y, row['shared'], row['switch'], rng)
            if not len(index):
                continue
            batch = tend(dict(f, t=f['t'][index]), device)
            a, b = head(batch)
            target = torch.as_tensor(y[index], device=device, dtype=torch.float32)
            loss = (binary_cross_entropy_with_logits(a,target) + binary_cross_entropy_with_logits(b,target))/2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print(f'T epoch {epoch}/{n_epochs} loss {np.mean(losses):.5f}', flush=True)
    return head.eval()


def pair_components(f, n, cut=.5):
    edges = f['pairs'][:, f['p'] >= cut]
    cc = connected_components(coo_matrix((np.ones(edges.shape[1]),edges),shape=(n,n)),directed=False)[1]
    order = np.argsort(cc, kind='stable')
    return [group for group in np.split(order, np.flatnonzero(np.diff(cc[order]))+1) if len(group) >= 5]


def score_tracks(candidates, members, stereo, owners):
    support = {int(t): set(np.flatnonzero((members == t).any(1))) for t in np.unique(members) if t >= 0}
    exclusive = Counter(int(t) for t in owners if t >= 0)
    eligible = {t for t in support if exclusive[t] >= 5}
    shared = {t for t in eligible if len(support[t]) > exclusive[t]}
    found = set()
    stat = Counter(truth_tracks=len(eligible), candidates=len(candidates),
                   shared_truth_tracks=len(shared), fake=0, clone=0)
    for candidate in candidates:
        nodes = set(candidate)
        ids = {int(t) for t in members[list(nodes)].ravel() if t in eligible}
        matches = []
        for t in ids:
            common = nodes & support[t]
            if len(common) >= .8*len(nodes) and len(common) >= .5*len(support[t]):
                matches.append((len(common), -len(support[t]), -t))
        if not matches:
            stat['fake'] += 1
        else:
            t = -max(matches)[2]
            if t in found:
                stat['clone'] += 1
            found.add(t)
    stat['matched'] = len(found)
    stat['matched_shared'] = len(found & shared)
    return stat, sorted(found)


def track_rates(stat):
    return dict(stat, efficiency=stat['matched']/max(1,stat['truth_tracks']),
                shared_track_efficiency=stat['matched_shared']/max(1,stat['shared_truth_tracks']),
                fake_rate=stat['fake']/max(1,stat['candidates']), clone_rate=stat['clone']/max(1,stat['candidates']),
                f1=2*stat['matched']/max(1,stat['truth_tracks']+stat['candidates']))


def evaluate(rows, cut, include_pair=False, include_details=False, pair_cut=.5):
    tr = Counter()
    pair = Counter()
    totals = Counter()
    detail = []
    for row in rows:
        f = row['f']
        q = row['q']
        y, shared, switch = row['y'],row['shared'],row['switch']
        support = row['members']
        n = len(support)
        track = paths(f['t'],q,n,cut=cut)
        stat, found = score_tracks(track,support,row['stereo'],row['owner'])
        tr.update(stat)
        selected = q >= cut
        totals.update(selected=int(selected.sum()), candidates=len(q), true=int(y.sum()),
                      tp=int((selected & y).sum()), shared_true=int(shared.sum()),
                      shared_tp=int((selected & shared).sum()), switch_neg=int(switch.sum()),
                      switch_kept=int((selected & switch).sum()), candidate_shared=row['candidate_shared'],
                      full_shared=row['full_shared'])
        entry = dict(event_id=row['eid'],tracks=stat,found=found)
        if include_pair:
            base, base_found = score_tracks(pair_components(f,n,cut=pair_cut),support,row['stereo'],row['owner'])
            pair.update(base)
            entry.update(pair=base,pair_found=base_found)
        if include_details:
            entry['paths_hit_id'] = [row['hits'][list(chain)].tolist() for chain in track]
        detail.append(entry)
    return dict(cut=cut, triplet=track_rates(tr),
                pair_cc=dict(cut=pair_cut, **track_rates(pair)) if include_pair else None,
                transition=dict(totals, precision=totals['tp']/max(1,totals['selected']),
                                recall=totals['tp']/max(1,totals['true']),
                                shared_recall=totals['shared_tp']/max(1,totals['shared_true']),
                                switch_pass_rate=totals['switch_kept']/max(1,totals['switch_neg']),
                                shared_edge_candidate_coverage=totals['candidate_shared']/max(1,totals['full_shared'])),
                events=detail)


def train(args, backbone, device):
    if args.output.exists():
        raise FileExistsError(args.output)
    meta = json.loads((args.backbone.parent/'model_metadata_joint_no_time.json').read_text(encoding='utf-8'))
    if meta['deadtime_overlay_sha256'] != sha(args.overlay):
        raise ValueError('Training overlay differs from the frozen backbone')
    if bool(meta.get('masked_features')) == args.with_d:
        raise ValueError('Triplet inputs use a different drift feature mask from the backbone')
    final_split = 'test' if args.holdout_test else 'validation'
    datasets = {s: DeadtimeGraphDataset(JointEventDataset(args.dataset_root,s),args.overlay,args.dataset_root)
                for s in {'train','validation',final_split}}
    rng = np.random.default_rng(20261127)
    torch.manual_seed(20261127)
    train_ids = rng.choice(len(datasets['train']),args.train_events,replace=False)
    k = args.calibration_events
    validation = rng.choice(len(datasets['validation']),k+(0 if args.holdout_test else args.validation_events),
                            replace=False)
    train_rows = make_data(datasets['train'],train_ids,backbone,device,'train',without_d=not args.with_d)
    head = train_head(train_rows,args.epochs,device,rng)
    del train_rows
    rows = make_data(datasets['validation'],validation,backbone,device,'validation',without_d=not args.with_d)
    if args.holdout_test:
        test = rng.choice(len(datasets['test']),args.validation_events,replace=False)
        rows += make_data(datasets['test'],test,backbone,device,'test',without_d=not args.with_d)
    for row in rows:
        row['q'] = probabilities(head,row['f'],device)
    outcomes = [evaluate(rows[:k],cut) for cut in (.55,.70,.80,.90,.95)]
    choice = max(outcomes,key=lambda r:(r['triplet']['f1'], r['cut']))
    pair_calibration = []
    if args.holdout_test:
        for cut in (.4,.5,.6,.7,.8,.9):
            stat = Counter()
            for row in rows[:k]:
                candidates = pair_components(row['f'],len(row['members']),cut=cut)
                stat.update(score_tracks(candidates,row['members'],row['stereo'],row['owner'])[0])
            pair_calibration.append(dict(cut=cut, **track_rates(stat)))
    pair_cut = max(pair_calibration,key=lambda r:(r['f1'],r['cut']))['cut'] if pair_calibration else .5
    final = evaluate(rows[k:],choice['cut'],include_pair=True,include_details=True,pair_cut=pair_cut)
    args.output.mkdir()
    torch.save(dict(model=head.state_dict(),cut=choice['cut'],backbone_sha256=sha(args.backbone),
                    overlay_sha256=sha(args.overlay),without_d=not args.with_d),args.output/'triplet_head.pth')
    save_json(args.output/'evaluation.json',dict(
        train_events=[int(datasets['train'].base.ids[int(i)]) for i in train_ids],calibration_event_ids=[r['eid'] for r in rows[:k]],
        epochs=args.epochs, final_split=final_split, with_d=args.with_d, pair_calibration=pair_calibration,
        calibration=[{k:v for k,v in r.items() if k!='events'} for r in outcomes],
        evaluation=final))
    print(json.dumps({k:v for k,v in final.items() if k!='events'},ensure_ascii=False),flush=True)


def infer(args, backbone, device):
    if args.output.exists():
        raise FileExistsError(args.output)
    packet = torch.load(args.head,map_location='cpu',weights_only=True)
    if packet['backbone_sha256'] != sha(args.backbone):
        raise ValueError('Triplet head and backbone are incompatible')
    head = THead().to(device).eval()
    head.load_state_dict(packet['model'])
    with np.load(args.event) as source:
        cell, hits = source['cell_id'],source['hit_id']
        without_d = packet.get('without_d', True)
        drift = np.zeros(len(cell)) if without_d else source['d']
    g = build_graph(cell,drift,hits,np.load(args.geometry))
    f, _ = encode(backbone,g,device,without_d=without_d)
    q = probabilities(head,f,device)
    result = paths(f['t'],q,len(hits),cut=packet['cut'])
    save_json(args.output,dict(paths=[dict(hit_ids=hits[list(p)].tolist(),cell_ids=cell[list(p)].tolist())
                                     for p in result], threshold=packet['cut'],
                               candidate_edges=f['pairs'].shape[1], candidate_triplets=len(q)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',type=Path,default=WEIGHTS/'best_interaction_network_joint_no_time.pth')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    sub = p.add_subparsers(dest='mode',required=True)
    fit = sub.add_parser('train')
    fit.add_argument('--dataset-root',type=Path,default=DATA_ROOT)
    fit.add_argument('--overlay',type=Path,default=OVERLAY)
    fit.add_argument('--with-d',action='store_true')
    fit.add_argument('--holdout-test',action='store_true')
    for option, default in [('train-events',160),('calibration-events',12),('validation-events',24),('epochs',12)]:
        fit.add_argument('--'+option,type=int,default=default)
    fit.add_argument('--output',type=Path,required=True)
    run = sub.add_parser('infer')
    run.add_argument('--head',type=Path,required=True)
    run.add_argument('--event',type=Path,required=True,
                     help='NPZ of observed cell_id, hit_id and (for drift-aware models) d arrays')
    run.add_argument('--geometry',type=Path,default=DATA_ROOT/'wire_geometry.npy')
    run.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    backbone = JointInteractionNetwork(chunk_size=32768).to(device).eval()
    backbone.load_state_dict(torch.load(args.backbone,map_location=device,weights_only=True))
    (train if args.mode=='train' else infer)(args,backbone,device)


if __name__ == '__main__':
    main()
