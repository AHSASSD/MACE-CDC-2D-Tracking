"""Replay the frozen comparison and test two-piece segment joins offline."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import combinations

import numpy as np
import torch

from compare_blended_edge_graphs import matched_ids
from plot_parameter_pipeline_six_panels import (
    JointEventDataset, JointInteractionNetwork, RUNS, base, memberships, read, score, sha,
)
from two_stage_core import fit_2d_circle


def radial_rms(circle, xy, drift):
    residual = np.abs(np.linalg.norm(xy - circle[:2], axis=1) - circle[2]) - drift
    return float(np.sqrt(np.mean(residual**2)))


def phase_order(circle, points):
    phase = np.mod(np.arctan2(*(points - circle[:2]).T[::-1]), 2 * np.pi)
    order = phase.argsort()
    gaps = np.diff(np.r_[phase[order], phase[order[0]] + 2 * np.pi])
    return np.roll(order, -int(gaps.argmax()) - 1), float(2 * np.pi - gaps.max())


def endpoint(arm, geo, reverse):
    ids, fit = arm['aa'], arm['fit']
    index = ids[-1 if reverse else 0]
    xy = geo[index, :2]
    radial = xy - fit[:2]
    radial /= np.linalg.norm(radial)
    sign = 1 if reverse else -1
    tangent = sign * np.array([-radial[1], radial[0]])
    point = np.asarray(fit[:2]) + fit[2] * radial
    return index, point, tangent


def extrapolate(arm, point):
    h = arm['hypothesis']
    delta = point - arm['fit'][:2]
    phase = np.mod(np.arctan2(delta[1], delta[0]) - h['arc'][0], 2 * np.pi)
    if phase > h['arc'][1] and 2 * np.pi - phase < phase - h['arc'][1]:
        phase -= 2 * np.pi
    return h['z0'] + h['pitch'] * phase


def proposals_for_arms(arms, geo, drift, matrix, keep_kinks):
    proposals = []
    for (i, a), (j, b) in combinations(enumerate(arms), 2):
        if len(a['aa']) + len(b['aa']) < 10:
            continue
        if max(len(a['aa']), len(b['aa'])) > 15:
            continue
        if set(a['track']['indices']) & set(b['track']['indices']):
            continue
        best = None
        for end_a in (False, True):
            ia, pa, ta = endpoint(a, geo, end_a)
            for end_b in (False, True):
                ib, pb, tb = endpoint(b, geo, end_b)
                delta = pb - pa
                gap = float(np.linalg.norm(delta))
                if gap > 95 or gap < 1e-6:
                    continue
                chord = delta / gap
                alignment = min(ta @ chord, -tb @ chord)
                if alignment < 0.10:
                    continue
                angle = float(np.degrees(np.arccos(np.clip(-ta @ tb, -1., 1.))))
                if angle > 75:
                    continue
                midpoint = (pa + pb) / 2
                dz = float(abs(extrapolate(a, midpoint) - extrapolate(b, midpoint)))
                if dz > 55:
                    continue
                cross = float(matrix[ia, ib])
                support = float(matrix[np.ix_(a['aa'], b['ss'])].max(initial=0))
                support = max(support, float(matrix[np.ix_(b['aa'], a['ss'])].max(initial=0)))
                if max(cross, support) < .45:
                    continue
                value = 0.9 * cross + 0.7 * support + alignment - gap / 125 - dz / 80
                if best is None or value > best[0]:
                    best = value, end_a, end_b, gap, dz, angle
        if best is None:
            continue
        value, end_a, end_b, gap, dz, angle = best
        aa = np.r_[a['aa'] if end_a else a['aa'][::-1], b['aa'][::-1] if end_b else b['aa']]
        circle = fit_2d_circle(*geo[aa, :2].T, drift[aa])
        rms = radial_rms(circle, geo[aa, :2], drift[aa])
        local = max(a['rms'], b['rms'])
        smooth = rms <= 1.1
        kink = (rms >= max(1.25, local + .55) and angle >= 24 and dz <= 35 and gap <= 65)
        if not (smooth or (keep_kinks and kink)):
            continue
        ss = np.union1d(a['ss'], b['ss']).tolist()
        output = dict(indices=aa.tolist() + ss, confirmed_stereo_indices=ss,
                      coarse_3d=dict(seed_ready=True), pieces=[a['fit'], b['fit']],
                      join='smooth' if smooth else 'kink', gap=gap, dz=dz,
                      angle=angle, merged_rms=rms)
        proposals.append((float(value), i, j, output))
    return sorted(proposals, key=lambda row: (-row[0], row[1], row[2]))


def admit(proposals, arms, initial, cutoff, margin):
    active = [row for row in proposals if row[0] >= cutoff]
    taken = {hit for track in initial for hit in track['indices']}
    discarded, added = set(), []
    for k, (score, i, j, output) in enumerate(active):
        replace = {arms[index]['replace'] for index in (i, j)} - {None}
        if replace & discarded:
            continue
        free = {hit for index in replace for hit in initial[index]['indices']}
        if taken.intersection(output['indices']) - free:
            continue
        if any(abs(score - other[0]) < margin and {i, j}.intersection(other[1:3]) for other in active[k+1:]):
            continue
        taken.difference_update(free)
        taken.update(output['indices'])
        discarded.update(replace)
        added.append(output)
    return [t for j, t in enumerate(initial) if j not in discarded] + added, added


def topology(aa, geo, drift):
    if len(aa) < 10:
        return 'short'
    xy, d = geo[aa, :2], drift[aa]
    circle = fit_2d_circle(*xy.T, d)
    order, span = phase_order(circle, xy)
    error = radial_rms(circle, xy, d)
    if span >= 3.25 and error <= 1.2:
        return 'large_arc_proxy'
    if error <= 1.25:
        return 'smooth_control'
    for i in range(5, len(order)-4):
        parts = (order[:i], order[i:])
        if all(radial_rms(fit_2d_circle(*xy[p].T, d[p]), xy[p], d[p]) <= .9 for p in parts):
            return 'piecewise_proxy'
    return 'irregular_unresolved'


def evaluate(event, geo, drift, cells, stereo, truth, pairs, p, row, parameter, packet, expected):
    probe = base.probe
    coarse = probe.coarse
    axial, _ = probe.axial_two_pass(geo, drift, pairs, p)
    joint, _ = probe.attach_stereo(axial, geo, drift, cells, pairs, p, probe.DEFAULT_CONFIG)
    prop = coarse.propose(joint, geo, drift, cells, pairs, p, refine=False)
    original, _ = coarse.select(joint, prop, geo, cells, 'guarded_loose')
    stages, metrics = memberships(row, parameter, packet, original, truth, stereo, cells, expected)
    ready = {tuple(t['indices']): t for t in original if t['coarse_3d']['seed_ready']}
    initial = [ready.get(tuple(t['indices'])) or dict(t, confirmed_stereo_indices=
               [i for i in t['indices'] if stereo[i]], coarse_3d=dict(seed_ready=True)) for t in stages[-1]]
    locked = {i for t in initial for i in t['indices']}
    seeds = [(i, t) for i, t in enumerate(initial)]
    seeds.extend((None, t) for t in original if not locked.intersection(t['indices']))
    arms = []
    for i, t in seeds:
        members = np.asarray(t['indices'], dtype=int)
        aa = members[~stereo[members]]
        if not 5 <= len(aa) <= 15:
            continue
        fit = t.get('fit')
        if fit is None:
            fit = fit_2d_circle(*geo[aa, :2].T, drift[aa])
        order, span = phase_order(fit, geo[aa, :2])
        rms = radial_rms(fit, geo[aa, :2], drift[aa])
        if span > 2.8 or rms > 1.0:
            continue
        arms.append(dict(replace=i, aa=aa[order], fit=fit, rms=rms, track=t))

    before = {t['owner'] for t in stages[-1] if t['status'] == 'matched'}
    eligible = {int(t) for t, count in Counter(truth[~stereo & (truth >= 0)]).items()
                if count >= 5 and len(np.unique(cells[stereo & (truth == t)])) >= 2}
    misses = []
    for tid in sorted(eligible - before):
        aa = np.flatnonzero(~stereo & (truth == tid))
        clean = [a['aa'] for a in arms if np.all(truth[a['aa']] == tid)]
        best = max((len(set(x) | set(y)) for x, y in combinations(clean, 2)), default=0)
        misses.append(dict(tid=tid, axial=len(aa), two_pure_arm_hits=best,
                           topology=topology(aa, geo, drift)))

    checked = []
    for a in arms:
        t = a['track']
        if not t.get('coarse_3d', {}).get('hypotheses'):
            allow = np.ones(len(cells), bool)
            allow[list(locked - set(t['indices']))] = False
            masked = np.where(allow[pairs].all(0), p, 0.)
            start, _ = probe.attach_stereo([dict(t, indices=a['aa'].tolist(), fit=a['fit'])],
                                           geo, drift, cells, pairs, masked, probe.DEFAULT_CONFIG)
            hypotheses = coarse.propose(start, geo, drift, cells, pairs, masked, refine=False)
            t = coarse.select(start, hypotheses, geo, cells, 'guarded_loose')[0][0]
        ss = np.asarray(t['confirmed_stereo_indices'], dtype=int)
        if len(np.unique(cells[ss])) >= 2 and t['coarse_3d']['status'] == 'supported':
            a.update(ss=ss, hypothesis=t['coarse_3d']['hypotheses'][0], track=t)
            checked.append(a)
    matrix = np.zeros((len(cells), len(cells)), np.float32)
    matrix[pairs[0], pairs[1]] = matrix[pairs[1], pairs[0]] = p
    mixed = proposals_for_arms(checked, geo, drift, matrix, keep_kinks=True)
    scenarios = {}
    frozen_owners = {id(t): card['owner'] for t, card in zip(initial, stages[-1])}
    for name, pool in [('smooth', [v for v in mixed if v[3]['join'] == 'smooth']), ('smooth_and_kink', mixed)]:
        for cutoff in (.35, .65, .95):
            tracks, added = admit(pool, checked, initial, cutoff, margin=.20)
            owners = [frozen_owners[id(t)] if id(t) in frozen_owners else
                      next(iter(matched_ids([t], truth, stereo, cells)), -1) for t in tracks]
            if not added:
                assert set(owners) - {-1} == before
                assert owners.count(-1) == metrics[-1]['fake_candidates']
            found = set(owners) - {-1}
            edits = [dict(join=t['join'], match=next(iter(matched_ids([t], truth, stereo, cells)), -1),
                          aa=Counter(map(int, truth[[i for i in t['indices'] if not stereo[i]]])),
                          hit_ids=t['indices'], gap=t['gap'], dz=t['dz'], angle=t['angle']) for t in added]
            scenarios[f'{name}_{cutoff}'] = dict(gain=sorted(found - before), loss=sorted(before - found),
                fakes=owners.count(-1), clones=len(owners) - owners.count(-1) - len(found), edits=edits)
    return dict(event=event, baseline=metrics[-1], misses=misses,
                proposals=Counter(v[3]['join'] for v in mixed), scenarios=scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / 'joint_training'
    output = training / 'piecewise_track_probe_20261207'
    output.mkdir(exist_ok=True)
    weight = training / RUNS['shared_after'] / 'best_interaction_network_joint_no_time.pth'
    selector = training / 'weak_bridge_seed_selector_20261205' / 'whole_seed_acceptance.npz'
    w_hash, selector_hash = sha(weight), sha(selector)
    with np.load(selector) as raw:
        packet = dict(raw)
    events = {}
    for a, b in [('residual_parameter_pair_integrated','weak_bridge_single_fragment_fresh_20261206'),
                 ('residual_parameter_pair_replication','weak_bridge_single_fragment_20261205')]:
        info = read(training / a / 'summary.json')
        assert info['weights'][0] == w_hash and info['selector'] == selector_hash
        for event in info['events']['test']:
            assert event not in events
            events[event] = a, b, info['changes'][str(event)]['network']
    order = np.random.default_rng(20261207).permutation(sorted(events)).tolist()
    plan = list(dict.fromkeys([1046, 1108, 1234] + order))[:args.limit]
    contract = dict(code=sha(__file__), weights=w_hash, selector=selector_hash)
    marker = output / 'contract.json'
    if marker.exists() and read(marker) != contract:
        raise ValueError('Cached replay uses different code or model weights')
    base.probe.save_json(marker, contract)
    ds = JointEventDataset(root / 'joint_event_dataset_noise_20261203', 'test')
    index = {e: i for i, e in enumerate(ds.ids)}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = base.probe.init_model(JointInteractionNetwork(chunk_size=65536), weight, device)
    pending = {}

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            event = pending.pop(future)
            base.probe.save_json(output / f'event_{event}.json', future.result())
            if len(list(output.glob('event_*.json'))) % 20 == 0:
                print('Completed', len(list(output.glob('event_*.json'))), flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=base.budget.make_worker) as pool:
        for event in plan:
            if (output / f'event_{event}.json').exists():
                continue
            a, b, expected = events[event]
            graph = ds[index[event]]
            cells, stereo, truth = [v.numpy() for v in (graph.cell_id, graph.stereo, graph.truth)]
            with np.load(ds.root / 'events' / f'event_{event:05d}.npz') as raw:
                drift = raw['d']
            pairs = graph.edge_index[:, :graph.num_edges//2].numpy()
            assert np.array_equal(pairs, graph.edge_index[:, graph.num_edges//2:].flip(0).numpy())
            p = score(model, graph.to(device), device)
            future = pool.submit(evaluate, event, ds.geometry[cells], drift, cells, stereo, truth, pairs, p,
                                 read(training / b / f'test_event_{event}.json'),
                                 read(training / a / f'test_{event}.json'), packet, expected)
            pending[future] = event
            if len(pending) >= args.workers * 2:
                drain()
        while pending:
            drain()
    rows = [read(output / f'event_{event}.json') for event in plan]
    baseline, coverage, candidates = Counter(), {}, Counter()
    totals = {name: Counter() for name in rows[0]['scenarios']}
    for row in rows:
        baseline.update(row['baseline'])
        candidates.update(row['proposals'])
        labels = {m['tid']: m['topology'] for m in row['misses']}
        for m in row['misses']:
            c = coverage.setdefault(m['topology'], Counter())
            c['missed'] += 1
            c['has_two_pure_arms'] += m['two_pure_arm_hits'] > 0
            c['reaches_50pct_A'] += m['two_pure_arm_hits'] * 2 >= m['axial']
        for name, data in row['scenarios'].items():
            totals[name].update(dict(gain=len(data['gain']), loss=len(data['loss']), fakes=data['fakes'],
                                     clones=data['clones'], joins=len(data['edits'])))
            totals[name].update('gain_' + labels[tid] for tid in data['gain'])
            totals[name].update('join_' + edit['join'] for edit in data['edits'])
    summary = dict(events=len(rows), baseline=baseline, coverage=coverage, proposals=candidates, results=totals)
    base.probe.save_json(output / ('summary.json' if args.limit is None else f'summary_{len(rows)}.json'), summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
