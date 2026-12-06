"""Propose longitudinal fits from local groups of mutually supported stereo wires."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import combinations
import json

import numpy as np
import torch

from validate_bridge_arc_consensus import (
    RUNS,
    JointEventDataset,
    JointInteractionNetwork,
    base,
    event_features,
    matrix,
    matched_ids,
    protected,
    propose_arcs,
    refill_hits,
    save_json,
    score,
    sha,
    spread_anchors,
    stage,
    summarize,
)
from validate_fragment_gap_ca import passes_strict_confirmation, recover
from validate_gap_false_control import fake_cause
from validate_shared_axial_bridges import additive


def neighborhoods(probe, track, geo, d, cells, p, q):
    """Find a few stereo groups with two measured AS anchors and strong SS support."""
    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    aa = np.array([i for i in track["indices"] if not stereo[i]])
    ss = np.flatnonzero(stereo)
    lower = probe.coarse.circle_wire_lower_bound(track["fit"], geo[ss])
    ss = ss[lower <= d[ss] + 1.8]
    if len(ss) < 4:
        return []
    support = np.maximum(p[np.ix_(ss, aa)], 0.94 * q[np.ix_(ss, aa)])
    order = np.sort(support, axis=1)
    direct = order[:, -2:].mean(1)
    good = np.flatnonzero((direct >= 0.55) & (order[:, -2] >= 0.46))
    good = good[np.argsort(-direct[good], kind="stable")[:14]]
    if len(good) < 2:
        return []
    mutual = np.maximum(p[np.ix_(ss, ss)], 0.94 * q[np.ix_(ss, ss)])
    layer = np.round(np.linalg.norm(geo[ss, :2], axis=1), 2)
    result = {}
    for i, j in combinations(good, 2):
        if cells[ss[i]] == cells[ss[j]] or layer[i] == layer[j] or mutual[i, j] < 0.72:
            continue
        both = np.minimum(mutual[i], mutual[j])
        # A prospective member needs two independent stereo anchors plus a
        # modest direct link to this axial road.
        neighbors = np.flatnonzero((both >= 0.68) & (order[:, -1] >= 0.46))
        score = 0.55 * both + 0.45 * direct
        neighbors = neighbors[np.argsort(-score[neighbors], kind="stable")[:10]]
        ids = sorted({int(ss[i]), int(ss[j]), *map(int, ss[neighbors])})
        if len(np.unique(cells[ids])) < 4:
            continue
        key = tuple(ids)
        quality = float(score[neighbors].sum() + direct[i] + direct[j])
        if key not in result or quality > result[key][0]:
            result[key] = quality, {int(ss[i]), int(ss[j])}
    ranked = []
    sets = []
    for members, (value, anchors) in sorted(
        result.items(), key=lambda x: (-x[1][0], x[0])
    ):
        current = set(members)
        if any(len(current & prior) / len(current | prior) > 0.80 for prior in sets):
            continue
        ranked.append((members, anchors, value))
        sets.append(current)
        if len(ranked) == 3:
            break
    return ranked


def solve(probe, joint, geo, d, cells, pairs, masked, secondary, *, use_votes):
    reference = probe.coarse.propose(joint, geo, d, cells, pairs, masked, refine=False)
    selected, _ = probe.coarse.select(joint, reference, geo, cells, "guarded_loose")
    track = joint[0]
    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    aa = [i for i in track["indices"] if not stereo[i]]
    original = set(track["stereo_indices"])
    p = matrix(masked, pairs, len(geo))
    ss = np.maximum(p, 0.94 * secondary) if use_votes else None
    groups = neighborhoods(probe, track, geo, d, cells, p, secondary)
    trials = []
    layers = np.round(np.linalg.norm(geo[:, :2], axis=1), 2)
    for group, anchors, support in groups:
        # Restrict the longitudinal proposal generator to the same group,
        # while preserving the original AS scores used by its fitter.
        keep = np.zeros(len(geo), bool)
        keep[aa] = True
        keep[list(group)] = True
        allowed = keep[pairs].all(0)
        restricted = np.where(allowed, masked, 0.0)
        expanded = [dict(track, indices=aa + list(group), stereo_indices=list(group))]
        proposals = probe.coarse.propose(
            expanded, geo, d, cells, pairs, restricted, refine=False
        )
        proposal = proposals[0]
        pool = np.asarray(proposal["pool"], dtype=int)
        hypotheses = proposal["hypotheses"]
        if not hypotheses:
            continue
        if not use_votes:
            trial, _ = probe.coarse.select(
                joint, proposals, geo, cells, "guarded_loose"
            )
            confirmed = np.asarray(trial[0]["confirmed_stereo_indices"], dtype=int)
            if (
                len(np.unique(cells[confirmed])) >= 4
                and len(np.unique(layers[confirmed])) >= 3
            ):
                trials.append(
                    (sum(proposal["as_mean"]) + 0.45 * len(confirmed), proposals, trial)
                )
            continue
        anchors = sorted(anchors)
        is_anchor = np.isin(pool, anchors)
        member = np.isin(pool, group)
        anchor_links = (ss[np.ix_(pool, anchors)] >= 0.68).all(1)
        for h in hypotheses:
            residual = np.abs(h["residual"])
            anchored = is_anchor & (residual <= 1.05)
            if len(np.unique(cells[pool[anchored]])) < 2:
                continue
            chosen = member & (residual <= 1.18) & (anchor_links | is_anchor)
            good = pool[chosen]
            if len(np.unique(cells[good])) < 4 or len(np.unique(layers[good])) < 3:
                continue
            seed = [
                dict(track, indices=aa + good.tolist(), stereo_indices=good.tolist())
            ]
            single = [dict(proposal, hypotheses=[h], status="supported")]
            trial, _ = probe.coarse.select(seed, single, geo, cells, "guarded_loose")
            confirmations = trial[0]["confirmed_stereo_indices"]
            if len(set(cells[confirmations])) < 4:
                continue
            quality = float(
                np.sum(np.exp(-0.5 * residual[chosen] ** 2)) + 0.18 * support
            )
            trials.append((quality, single, trial))
    trials.sort(key=lambda item: -item[0])
    if not trials:
        return reference, selected
    top = trials[0]
    hits = set(top[2][0]["confirmed_stereo_indices"])
    for value, _, alternative in trials[1:]:
        if value < 0.85 * top[0]:
            break
        competitor = set(alternative[0]["confirmed_stereo_indices"])
        if len(hits & competitor) < 0.65 * min(len(hits), len(competitor)):
            return reference, selected
    if len(hits) <= len(selected[0]["confirmed_stereo_indices"]):
        return reference, selected
    choice = [dict(top[2][0], community_confirmed=True)]
    return top[1], choice


def evaluate(f, geo, d, truth, p, q, known_low, coherence=False):
    probe = base.probe
    pairs, stereo, cells = (f[k] for k in ("pairs", "stereo", "cells"))
    baseline, free = protected(f, geo, d, p)
    old = matched_ids(baseline, truth, stereo, cells)
    _, found2d = probe.score_tracks(baseline, truth, stereo, probe.DEFAULT_CONFIG)
    low = (
        {
            int(t)
            for t, n in zip(
                *np.unique(truth[(truth >= 0) & ~stereo], return_counts=True)
            )
            if n >= 5
            and t not in old
            and len(np.unique(cells[(truth == t) & stereo])) >= 2
            and stage(int(t), f, truth, p, found2d) == "scoring_break"
        }
        if known_low is None
        else set(known_low)
    )
    ii, x, h = event_features(f, geo, d, p, q, free)
    first = ii[np.argsort(-h, kind="stable")[:18]]
    anchors = spread_anchors(f, p, q, free, ii, x, h, first)
    roads, states = propose_arcs(f, geo, d, p, q, free, anchors)
    common = matrix(np.maximum(p, 0.90 * q), pairs, len(geo))
    second = matrix(np.where(free[pairs].all(0), q, 0.0), pairs, len(geo))

    def grow(indices, fit, rms, free):
        return refill_hits(indices, fit, rms, free, geo[:, :2], d, cells, common)

    def only_pool(probe, joint, geo, d, cells, pairs, masked):
        return solve(
            probe, joint, geo, d, cells, pairs, masked, second, use_votes=False
        )

    def use_votes(probe, joint, geo, d, cells, pairs, masked):
        return solve(probe, joint, geo, d, cells, pairs, masked, second, use_votes=True)

    arms = {"standard": baseline}
    stats = {}
    for name, solver in (
        ("arc_reference", None),
        ("community_pool", only_pool),
        ("community_confirm", use_votes),
    ):
        added, diag, _ = recover(
            f,
            geo,
            d,
            p,
            q,
            baseline,
            proposer=lambda *_: (roads, states),
            grow=grow,
            stereo_solver=solver,
        )
        arms[name] = additive(
            baseline,
            [
                t
                for t in added
                if passes_strict_confirmation(t)
                and sum(not stereo[j] for j in t["indices"]) >= 7
            ],
        )
        if coherence and name == "community_confirm":
            original = [
                t
                for t in added
                if passes_strict_confirmation(t)
                and sum(not stereo[j] for j in t["indices"]) >= 7
            ]
            guard, trim = [], []
            for t in original:
                if not t.get("community_confirmed"):
                    guard.append(t)
                    trim.append(t)
                    continue
                aa = np.asarray([j for j in t["indices"] if not stereo[j]], dtype=int)
                ss = np.asarray(t["confirmed_stereo_indices"], dtype=int)
                scores = np.sort(common[np.ix_(aa, ss)], axis=1)[:, -2:].mean(1)
                backed = scores >= 0.43
                if backed.mean() >= 0.80:
                    guard.append(t)
                if backed.all():
                    trim.append(t)
                    continue
                kept = tuple(sorted(map(int, aa[backed])))
                if len(kept) < 7 or len(aa) - len(kept) > 2:
                    if backed.mean() >= 0.80:
                        trim.append(t)
                    continue
                revised, _, _ = recover(
                    f,
                    geo,
                    d,
                    p,
                    q,
                    baseline,
                    proposer=lambda *_: ({kept: (1.0, None)}, 1),
                    stereo_solver=use_votes,
                )
                valid = [
                    u
                    for u in revised
                    if passes_strict_confirmation(u)
                    and len(set(u["confirmed_stereo_indices"]) & set(ss)) >= 3
                ]
                if valid:
                    trim.extend(valid)
                elif backed.mean() >= 0.80:
                    trim.append(t)
            arms["community_axial_guard"] = additive(baseline, guard)
            arms["community_refit"] = additive(baseline, trim)
        stats[name] = diag
    output = {}
    stable = sum(t["coarse_3d"]["seed_ready"] for t in baseline)
    for name, tracks in arms.items():
        ids = matched_ids(tracks, truth, stereo, cells)
        output[name] = dict(
            ids=sorted(ids),
            counts=probe.seeds(tracks, truth, stereo, cells),
            bridges=0,
            low_found=sorted(low & ids),
            causes=(
                Counter(fake_cause(t, truth, stereo, cells) for t in tracks[stable:])
                if name != "standard"
                else {}
            ),
        )
    return dict(outcomes=output, targets=sorted(low), stats=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coherence", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    prior = training / "stereo_hypothesis_acceptance_20261205"
    cases = json.loads((prior / "stereo_gate_audit.json").read_text())["events"]
    diagnostic = {int(e): sorted(map(int, ids)) for e, ids in cases.items()}
    data = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    used = set()
    for name in (
        "bridge_arc_consensus_20261205",
        "bridge_arc_consensus_fresh_20261205",
        "bridge_arc_anchor_coverage_20261205",
        "stereo_guided_arc_membership_20261205",
        "bottleneck_aa_anchor_gate_20261205",
        "dual_model_arc_agreement_20261205",
        "joint_refit_axial_fragments_v2_20261205",
        "short_track_bridge_budget_20261205",
        "stereo_path_witnesses_20261205",
        "residual_bridge_ranking_20261205",
        "stereo_hypothesis_acceptance_20261205",
    ):
        r = json.loads((training / name / "contract.json").read_text())
        ids = r.get("fresh", r.get("events", []))
        used.update(ids["test"] if isinstance(ids, dict) else ids)
    rng = np.random.default_rng(20261205475)
    fresh = sorted(
        int(e)
        for shard in range(10)
        for e in rng.choice(
            sorted(e for e in data.ids if e not in used and e // 1000 == shard),
            10,
            replace=False,
        )
    )
    out = training / "stereo_community_rescue_20261205"
    if args.coherence:
        fresh = json.loads((out / "contract.json").read_text())["fresh"]
        out = training / "stereo_community_axial_coherence_20261205"
    out.mkdir(exist_ok=True)
    weights = [
        training / RUNS[k] / "best_interaction_network_joint_no_time.pth"
        for k in ("shared_after", "ordinary_after")
    ]
    contract = dict(
        fresh=fresh,
        diagnostic=sorted(diagnostic),
        weights=[sha(w) for w in weights],
        code=sha(__file__),
    )
    record = out / "contract.json"
    if (
        record.exists()
        and json.loads(record.read_text()) != contract
        and any(out.glob("event_*.json"))
    ):
        raise ValueError("Different stereo community contract")
    save_json(record, contract)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), w, device)
        for w in weights
    ]
    index = {e: i for i, e in enumerate(data.ids)}
    pending, rows = {}, {}

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            eid = pending.pop(job)
            rows[eid] = job.result()
            save_json(out / f"event_{eid}.json", rows[eid])
            if len(rows) % 20 == 0:
                print("evaluated", len(rows), flush=True)

    with ProcessPoolExecutor(
        max_workers=6, initializer=base.budget.make_worker
    ) as pool:
        for e in [*sorted(diagnostic), *fresh]:
            cached = out / f"event_{e}.json"
            if cached.exists():
                rows[e] = json.loads(cached.read_text())
                continue
            g = data[index[e]]
            c, s, t = (v.numpy() for v in (g.cell_id, g.stereo, g.truth))
            with np.load(data.root / "events" / f"event_{e:05d}.npz") as raw:
                d = raw["d"]
            pairs = g.edge_index[:, : g.num_edges // 2].numpy()
            if not np.array_equal(
                pairs, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
            ):
                raise ValueError("Different edge order")
            g = g.to(device)
            p, q = [score(m, g, device) for m in models]
            pending[
                pool.submit(
                    evaluate,
                    dict(pairs=pairs, stereo=s, cells=c),
                    data.geometry[c],
                    d,
                    t,
                    p,
                    q,
                    diagnostic.get(e),
                    args.coherence,
                )
            ] = e
            if len(pending) >= 10:
                drain()
        while pending:
            drain()
    summary = {}
    for split, events in (("fresh", fresh), ("diagnostic", sorted(diagnostic))):
        group = {e: rows[e] for e in events}
        results = summarize({e: r["outcomes"] for e, r in group.items()})
        for name, report in results.items():
            report["recovered_low"] = sum(
                len(r["outcomes"][name]["low_found"]) for r in group.values()
            )
            causes = Counter()
            for row in group.values():
                causes.update(row["outcomes"][name]["causes"])
            report["causes"] = causes
        summary[split] = dict(
            events=len(events),
            targets=sum(len(r["targets"]) for r in group.values()),
            results=results,
        )
    save_json(out / "summary.json", dict(**contract, summary=summary))
    print("completed", len(rows), flush=True)


if __name__ == "__main__":
    main()
