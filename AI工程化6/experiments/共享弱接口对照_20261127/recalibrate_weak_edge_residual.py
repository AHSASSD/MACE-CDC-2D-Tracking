"""Calibrate an acceptance cut on serialized weak-edge rescue candidates."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from validate_weak_edge_gate import base, prepare_scores, fake, FAKE_MARGIN


def accept(candidate, cut):
    score, max_residual = cut
    return candidate['score'] >= score and candidate['x'][5] <= max_residual


def event_counts(row, cut):
    total = Counter(row['baseline'])
    known = set(row['found'])
    for candidate in row['candidates']:
        if not accept(candidate, cut):
            continue
        total['output_candidates'] += 1
        tid = candidate['match']
        if tid is None:
            total['fake_candidates'] += 1
        elif tid in known:
            total['clone_candidates'] += 1
        else:
            known.add(tid)
            total['matched_tracks'] += 1
    return total


def totals(rows, cut):
    total = Counter()
    for row in rows:
        total.update(event_counts(row, cut))
    return total


def main():
    probe = base.probe
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128'
    source = root/'weak_boost_gate_20261210'
    out = source/'residual_recalibration'
    out.mkdir(exist_ok=True)

    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))

    plan = load(source/'contract.json')['plan']
    head_path = root/'local_recompetition_20261208'/'model.json'
    head = load(head_path)

    def rows(split):
        events = [load(source/f'event_{eid:05d}.json') for eid in sum(plan[split].values(), [])]
        prepare_scores(events, head)
        return events

    off, all_candidates = (2., 10.), (0., 100.)
    calibration = rows('calibration')
    score_values = [c['score'] for row in calibration for c in row['candidates']]
    score_grid = [0.,*np.quantile(score_values,[.25,.50,.65,.75,.85,.90]).tolist()]
    residual_grid = [.08,.10,.15,.20,.30,100.]
    baseline = totals(calibration, off)

    def choose(settings):
        allowed = []
        for cut in settings:
            stat = totals(calibration, cut)
            if fake(stat) <= fake(baseline)+FAKE_MARGIN and stat['clone_candidates'] <= baseline['clone_candidates']:
                allowed.append((cut,stat))
        return max(allowed,key=lambda item:(item[1]['matched_tracks'], -item[1]['fake_candidates'], *item[0]))

    geometry, geometry_cal = choose([off,*product([0.],residual_grid)])
    joint, joint_cal = choose([off,*product(score_grid,residual_grid)])
    selection = dict(geometry_only=geometry, joint=joint, calibration=joint_cal,
                     geometry_calibration=geometry_cal, baseline=baseline, fake_margin=FAKE_MARGIN,
                     source=probe.sha(source/'contract.json'), code=probe.sha(Path(__file__)))
    if (out/'selection.json').exists():
        assert load(out/'selection.json') == json.loads(json.dumps(selection))
    else:
        probe.save_json(out/'selection.json', selection)
    if not (source/'summary.json').exists():
        print('calibrated; event generation ongoing',selection,flush=True)
        return

    test = rows('test')
    draw = np.random.default_rng(2026121017).integers(len(test),size=(10000,len(test)))
    report = {}
    for name,cut in (('baseline',off),('all_candidates',all_candidates),('geometry_only',geometry),('joint',joint)):
        n = totals(test,cut)
        a = np.asarray([[event_counts(r,cut)['matched_tracks']-r['baseline']['matched_tracks'],
                         r['baseline']['truth_tracks']] for r in test])
        x = a[draw].sum(1)
        report[name] = dict(n, efficiency=n['matched_tracks']/n['truth_tracks'],fake_rate=fake(n),
                            delta_ci_pp=np.quantile(100*x[:,0]/x[:,1],[.025,.975]).tolist())
    probe.save_json(out/'summary.json',dict(calibration_events=len(calibration),test_events=len(test),
                                           selection=selection,results=report))


if __name__ == '__main__':
    main()
