"""Compare frozen local junction proposals on the same dead-time replay."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import torch
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
AI6 = HERE.parent.parent
T_ROUTE = HERE.parent / '双路线寻迹_20261122'
SHARED = HERE.parent / '死时间三元组寻迹_20261127'
sys.path[:0] = [str(p) for p in (AI6, T_ROUTE, HERE.parent / '三元组路径状态_20261122', SHARED)]

from common import DATA_ROOT, JointEventDataset, JointInteractionNetwork, forward_edge_logits, save_json, sha
from deadtime_graph import DeadtimeGraphDataset
from STEP5_两级寻迹 import DEFAULT_CONFIG, attach_stereo, axial_two_pass, score_tracks, summarize
import coarse_3d_membership as coarse
from et_data import encode, triplets
from et_decode import T_groups, geometry_extract, seeds
from et_models import THead, predict
from path_decode import Config, fit_path, path_hypotheses
from shared_triplets import track_memberships
from two_stage_core import score

REPRESENTATIVE = [1500, 1501, 1503, 1504]
OVERLAY = AI6 / 'deadtime_overlay_100ns_20261126.json'
WITH_D = AI6.parent / ('AI工程化6_稳定基线备份/AI6_稳定基线_20261107_230240/AI工程化6/'
                      'joint_training/local_evaluation_epoch126_20261107/best_interaction_network_joint_no_time.pth')
NO_D = SHARED / 'weights/best_interaction_network_joint_no_time.pth'
T25 = T_ROUTE / 'evaluation_download/full/T_best_members.pth'
AA_CUT = .575
BUDGET = 96
CONFIG = replace(Config(), seed_limit=64, fit_limit=20)


def rank_edges(p, no_d, eligible):
    ids = np.flatnonzero(eligible)
    d_order = np.argsort(-p[ids], kind='stable')
    no_d_order = np.argsort(-no_d[ids], kind='stable')
    fused = np.argsort(d_order).astype(float) + np.argsort(no_d_order)
    return ids[d_order[:BUDGET]], ids[np.argsort(fused, kind='stable')[:BUDGET]]


def candidates(f, geometry, baseline, no_d):
    u, v = f['pairs']
    p = f['p']
    aa = ~f['stereo'][u] & ~f['stereo'][v]
    core = aa & (p >= AA_CUT)
    n = len(geometry)
    degree = np.bincount(f['pairs'][:, core].ravel(), minlength=n)
    owner = np.arange(n)
    for idx, candidate in enumerate(baseline, n):
        owner[candidate['indices']] = idx
    eligible = (aa & (p < AA_CUT) & (p >= .15) & (owner[u] != owner[v])
                & ((degree[u] >= 1) | (degree[v] >= 1))
                & (np.linalg.norm(geometry[u, :2] - geometry[v, :2], axis=1) <= 80.))
    b, c = rank_edges(p, no_d, eligible)
    assert len(b) == len(c) and np.all(eligible[b]) and np.all(eligible[c])
    return core, b, c


def score_t(f, selected, n, teacher, device, axial_only=False):
    local_pairs = f['pairs'][:, selected]
    t = triplets(local_pairs, n, f['p'][selected])
    if axial_only:
        assert not f['stereo'][t[:, :3]].any()
    tensors = {k: torch.as_tensor(f[k], device=device) for k in ('raw', 'h')}
    tensors.update(t=torch.as_tensor(t, device=device), p=torch.as_tensor(f['p'][selected], device=device),
                   latent=torch.as_tensor(f['latent'][selected], device=device))
    with torch.autocast(device.type, enabled=device.type == 'cuda'):
        q = predict(teacher, tensors, 'T')
    t[:, 3:5] = selected[t[:, 3:5]]
    return t, q


def search(f, geo, d, core, shortlist, teacher, device):
    t, q = score_t(f, np.r_[np.flatnonzero(core), shortlist], len(geo), teacher, device, axial_only=True)
    focus = {tuple(map(int, e)) for e in f['pairs'][:, shortlist].T}
    paths, diag = path_hypotheses(f, t, q, geo, CONFIG, seed_edges=focus)
    data = Data(wire_x=torch.tensor(geo[:, 0]), wire_y=torch.tensor(geo[:, 1]),
                drift_d=torch.tensor(d), edge_index=torch.tensor(f['pairs']), num_nodes=len(geo))
    fitted = []
    geometry_rejected = 0
    for row in paths:
        path = row['path']
        assert any(tuple(sorted(e)) in focus for e in zip(path, path[1:]))
        candidate = fit_path(data, path, f['p'], CONFIG)
        if candidate and candidate['accepted_geometry']:
            fitted.append(dict(candidate, path=path, origin='weak_junction'))
        else:
            geometry_rejected += 1
    diag['geometry_rejected'] = geometry_rejected
    return t, q, paths, fitted, diag


def arbitrate(baseline, fitted, f, geo, d, use_stereo):
    all_candidates = baseline + fitted
    utility = [score(row) for row in all_candidates]
    if use_stereo and fitted:
        evidence = coarse.propose(all_candidates, geo, d, f['cells'], f['pairs'], f['p'], refine=False)
        for i, row in enumerate(evidence):
            if row['status'] == 'supported':
                distinct = max(h['distinct_support'] for h in row['hypotheses'])
                utility[i] += .6 * min(distinct / 6., 1.)
    chosen = list(range(len(baseline)))
    memberships = [set(row['indices']) for row in all_candidates]
    for i in sorted(range(len(baseline), len(all_candidates)), key=utility.__getitem__, reverse=True):
        conflict = [j for j in chosen if memberships[i] & memberships[j]]
        if conflict and utility[i] <= sum(utility[j] for j in conflict) + .25:
            continue
        chosen = [j for j in chosen if j not in conflict] + [i]
    return [all_candidates[i] for i in chosen]


def finish(tracks, f, geo, d, truth):
    joint, _ = attach_stereo(tracks, geo, d, f['cells'], f['pairs'], f['p'], DEFAULT_CONFIG)
    counts, found = score_tracks(joint, truth, f['stereo'], DEFAULT_CONFIG)
    final, _ = coarse.select(joint, coarse.propose(joint, geo, d, f['cells'], f['pairs'], f['p'], refine=False),
                             geo, f['cells'], 'guarded_loose')
    singlets = []
    for row in final:
        axial = np.asarray([i for i in row['indices'] if not f['stereo'][i]])
        ids, ns = np.unique(truth[axial], return_counts=True)
        if not len(ids):
            continue
        tid = ids[ns.argmax()]
        if tid >= 0 and ns.max() >= .8*len(axial) and ns.max() >= .5*((truth == tid) & ~f['stereo']).sum():
            singlets.extend(int(i) for i in axial[truth[axial] == tid])
    return dict(counts=counts, found=sorted(map(int, found)), seeds=seeds(final, truth, f['stereo'], f['cells']),
                correct_axial=sorted(set(singlets)), selected_local=sum(row.get('origin') == 'weak_junction' for row in tracks))


def audit(f, truth, members, compatible, shared, core, shortlist, t, q, paths, fitted, selected, missed):
    shortlist_set = np.zeros(len(compatible), bool)
    shortlist_set[shortlist] = True
    ta, tc, tb, i, j = t.T
    added = shortlist_set[i] | shortlist_set[j]
    center = members[tc]
    common = ((center[:, :, None] == members[ta, None, :]).any(2)
              & (center[:, :, None] == members[tb, None, :]).any(2) & (center >= 0))
    valid = common.any(1)
    switch = compatible[i] & compatible[j] & ~valid
    shared_t = valid & (shared[i] | shared[j])
    survived = q >= CONFIG.q_min
    stats = dict(edges=len(shortlist), true_edges=int(compatible[shortlist].sum()),
                 shared_edges=int(shared[shortlist].sum()), triplets=int(added.sum()),
                 true_triplets=int((added & valid).sum()), kept_true_triplets=int((added & valid & survived).sum()),
                 shared_triplets=int((added & shared_t).sum()),
                 kept_shared_triplets=int((added & shared_t & survived).sum()),
                 switch_triplets=int((added & switch).sum()),
                 kept_switch_triplets=int((added & switch & survived).sum()))
    nodes = {}
    for tid in missed:
        exclusive = np.flatnonzero((truth == tid) & ~f['stereo'])
        support = (members == tid).any(1)
        edge_ok = support[f['pairs']].all(0)
        need = max(5, (len(exclusive)+1)//2)

        def max_component(mask):
            edges = f['pairs'][:, mask & edge_ok]
            sizes = connected_components(coo_matrix((np.ones(edges.shape[1]), edges),
                                                      shape=(len(truth), len(truth))), directed=False)[1]
            return int(np.unique(sizes[exclusive], return_counts=True)[1].max())

        def has_candidate(rows, field):
            return any(sum(truth[k] == tid for k in row[field]) >= max(need, .8*len(row[field])) for row in rows)

        own_t = added & ((center == tid) & common).any(1)
        nodes[str(tid)] = dict(required=need, core_size=max_component(core), proposed_size=max_component(core | shortlist_set),
                               true_triplets=int(own_t.sum()), kept_true_triplets=int((own_t & survived).sum()),
                               path=has_candidate(paths, 'path'), fit=has_candidate(fitted, 'indices'),
                               selected=has_candidate(selected, 'indices'))
    return dict(stats=stats, missed=nodes)


def init_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def evaluate(graph, extra, geometry, d_model, no_d_model, teacher, device):
    started = perf_counter()
    truth = graph.truth.numpy()
    d = graph.x[:, 3].numpy() * 10
    geo = geometry[graph.cell_id.numpy()]
    members = track_memberships(graph.hit_id.numpy(), truth, extra)
    num_pairs = graph.num_edges // 2
    # Original files can contain negative truth IDs; use the membership intersection.
    u, v = graph.edge_index.numpy()[:, :num_pairs]
    compatible = (((members[u, :, None] == members[v, None, :]) & (members[u, :, None] >= 0)).any((1, 2)))
    shared = graph.shared_only.numpy()[:num_pairs]
    f = encode(d_model, graph, device, threshold=0.)
    with torch.autocast(device.type, enabled=device.type == 'cuda'):
        directed = forward_edge_logits(no_d_model, graph, without_d=True).sigmoid().float().cpu().numpy()
    no_d = (directed[:num_pairs] + directed[num_pairs:])/2
    assert len(f['p']) == len(no_d) and np.array_equal(f['pairs'], np.stack((u, v)))
    features_seconds = perf_counter() - started
    baseline, _ = axial_two_pass(geo, d, f['pairs'], f['p'])
    base_time = perf_counter() - started - features_seconds
    variants = {'A': finish(baseline, f, geo, d, truth)}
    variants['A']['decode_seconds'] = perf_counter() - started - features_seconds
    started = perf_counter()
    t, q = score_t(f, np.flatnonzero(f['p'] >= .4), len(geo), teacher, device)
    groups, weights = T_groups(f, t, q)
    old_t = geometry_extract(groups, weights, f, geo, d, baseline)
    variants['T25'] = finish(old_t, f, geo, d, truth)
    variants['T25']['decode_seconds'] = base_time + perf_counter() - started
    eligible = {int(tid) for tid, count in zip(*np.unique(truth[~f['stereo']], return_counts=True)) if tid >= 0 and count >= 5}
    missed = sorted(eligible - set(variants['A']['found']))
    core, b, c = candidates(f, geo, baseline, no_d)
    diagnostics = {}
    for key, shortlist in (('B', b), ('C', c)):
        started = perf_counter()
        t, q, paths, fitted, search_diag = search(f, geo, d, core, shortlist, teacher, device)
        search_seconds = perf_counter() - started
        for variant in [key, 'D'] if key == 'C' else [key]:
            started = perf_counter()
            selected = arbitrate(baseline, fitted, f, geo, d, variant == 'D')
            variants[variant] = finish(selected, f, geo, d, truth)
            variants[variant]['decode_seconds'] = base_time + search_seconds + perf_counter() - started
            diagnostics[variant] = audit(f, truth, members, compatible, shared, core, shortlist, t, q,
                                         paths, fitted, selected, missed)
            diagnostics[variant]['search'] = search_diag
    bins = {}
    for key, probability in [('with_d', f['p']), ('no_d', no_d)]:
        index = np.minimum((probability * 1000).astype(int), 999)
        bins[key] = {name: np.bincount(index[mask], minlength=1000).tolist() for name, mask in (
            ('all', np.ones(len(index), bool)), ('true', compatible), ('shared', shared))}
    return dict(methods=variants, interface=diagnostics, shortlist_overlap=int(len(np.intersect1d(b,c))),
                shared_pairs=int(shared.sum()), baseline_missed=missed, features_seconds=features_seconds, bins=bins)


def aggregate(rows):
    results = {}
    for label in rows[0]['methods']:
        samples = [r['methods'][label] for r in rows]
        seed = Counter()
        for sample in samples:
            seed.update(sample['seeds'])
        result = dict(tracks=summarize([s['counts'] for s in samples]), seeds=dict(seed),
                      seed_efficiency=seed['matched_tracks']/max(1, seed['truth_tracks']),
                      seed_fake=seed['fake_candidates']/max(1, seed['output_candidates']),
                      seed_clone=seed['clone_candidates']/max(1, seed['output_candidates']),
                      mean_decode_seconds=float(np.mean([s['decode_seconds'] for s in samples])),
                      selected_local=sum(s['selected_local'] for s in samples),
                      gained=sum(len(set(r['methods'][label]['found']) - set(r['methods']['A']['found'])) for r in rows),
                      lost=sum(len(set(r['methods']['A']['found']) - set(r['methods'][label]['found'])) for r in rows),
                      correct_axial_lost=sum(len(set(r['methods']['A']['correct_axial']) - set(r['methods'][label]['correct_axial'])) for r in rows))
        if label in rows[0]['interface']:
            interfaces = [r['interface'][label] for r in rows]
            stats = Counter()
            for interface in interfaces:
                stats.update(interface['stats'])
            tracks = [values for interface in interfaces for values in interface['missed'].values()]
            result.update(interface=dict(stats), bridged=sum(t['core_size'] < t['required'] <= t['proposed_size'] for t in tracks),
                          missed_with_true_triplet=sum(t['true_triplets'] > 0 for t in tracks),
                          missed_with_accepted_true_triplet=sum(t['kept_true_triplets'] > 0 for t in tracks),
                          missed_with_path=sum(t['path'] for t in tracks), missed_with_fit=sum(t['fit'] for t in tracks),
                          missed_with_selected=sum(t['selected'] for t in tracks))
        results[label] = result
    pooled = {}
    for label in rows[0]['bins']:
        hist = {key: np.sum([r['bins'][label][key] for r in rows], axis=0) for key in ('all','true','shared')}
        total, true, shared = (np.cumsum(hist[key][::-1])[::-1] for key in ('all','true','shared'))
        viable = np.flatnonzero((true >= .90*total) & (total > 0))
        pooled[label] = dict(positives=int(true[0]), shared_positives=int(shared[0]))
        if len(viable):
            i = viable[np.argmax(true[viable])]
            pooled[label].update(threshold=i/1000, precision=float(true[i]/total[i]),
                                 recall=float(true[i]/max(1,true[0])), shared_recall=float(shared[i]/max(1,shared[0])))
    return dict(events=len(rows), baseline_missed=sum(len(r['baseline_missed']) for r in rows),
                shared_pairs=sum(r['shared_pairs'] for r in rows), methods=results, edge_precision_90=pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay', 'confirmation'))
    parser.add_argument('--size', type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    limit = threadpool_limits(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sources = {s: JointEventDataset(DATA_ROOT, s) for s in ('train','validation','test')}
    lookup = {eid: (s, i) for s, ds in sources.items() for i, eid in enumerate(ds.ids)}
    datasets = {s: DeadtimeGraphDataset(ds, OVERLAY, DATA_ROOT) for s, ds in sources.items()}
    geometry = sources['test'].geometry
    if args.stage == 'replay':
        ids = REPRESENTATIVE
    else:
        ids = sorted(np.random.default_rng(20261127).choice(sources['test'].ids, size=args.size, replace=False).tolist())
        assert not set(ids) & set(REPRESENTATIVE)
    out = HERE / args.stage
    out.mkdir(exist_ok=True)
    contract = dict(ids=ids, weights={n: sha(p) for n,p in [('with_d',WITH_D),('no_d',NO_D),('T25',T25)]},
                    overlay=sha(OVERLAY), runner=sha(Path(__file__)),
                    path_search=sha(HERE.parent/'三元组路径状态_20261122/path_decode.py'))
    contract_path = out/'contract.json'
    if contract_path.exists():
        assert contract == json.loads(contract_path.read_text(encoding='utf-8'))
    else:
        save_json(contract_path, contract)
    d_model = init_model(JointInteractionNetwork(chunk_size=65536), WITH_D, device)
    no_d_model = init_model(JointInteractionNetwork(chunk_size=65536), NO_D, device)
    teacher = init_model(THead(), T25, device)
    rows = []
    for j, eid in enumerate(ids, 1):
        p = out / f'event_{eid:05d}.json'
        if p.exists():
            row = json.loads(p.read_text(encoding='utf-8'))
        else:
            s, i = lookup[eid]
            ds = datasets[s]
            row = evaluate(ds[i], ds.events[str(eid)][1], geometry, d_model, no_d_model, teacher, device)
            save_json(p, row)
        rows.append(row)
        print(f'{args.stage} {j}/{len(ids)} event={eid}', flush=True)
    save_json(out/'summary.json', aggregate(rows))


if __name__ == '__main__':
    main()
