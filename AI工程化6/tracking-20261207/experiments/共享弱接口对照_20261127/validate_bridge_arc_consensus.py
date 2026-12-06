"""Extract axial circles from a weak bridge without consuming its component."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from train_critical_aa_bridges import (
    RUNS,
    JointEventDataset,
    JointInteractionNetwork,
    base,
    components,
    event_features,
    matched_ids,
    protected,
    save_json,
    score,
    sha,
    summarize,
)
from train_fragment_pair_head import matrix, refill_hits
from validate_fragment_gap_ca import passes_strict_confirmation, recover, stage
from validate_shared_axial_bridges import additive


def tangent_circles(points, drift):
    """Circles tangent to three drift circles, including both drift sides."""
    origin = points[0]
    delta = points[1:] - origin
    a = 2.0 * delta
    if abs(np.linalg.det(a)) < 5.0:
        return []
    fixed = np.linalg.solve(a, (delta**2).sum(1) - drift[1:] ** 2 + drift[0] ** 2)
    circles = []
    for sign in product((-1, 1), repeat=3):
        signed = drift * sign
        slope = np.linalg.solve(a, -2.0 * (signed[1:] - signed[0]))
        x = float(slope @ slope - 1.0)
        y = float(2.0 * (fixed @ slope - signed[0]))
        z = float(fixed @ fixed - drift[0] ** 2)
        if abs(x) < 1e-9:
            roots = [-z / y] if abs(y) > 1e-9 else []
        else:
            discriminant = y * y - 4 * x * z
            if discriminant < 0.0:
                continue
            term = -0.5 * (y + np.copysign(np.sqrt(discriminant), y))
            roots = [term / x, z / term] if abs(term) > 1e-12 else [-y / (2 * x)]
        for radius in roots:
            if 18.0 <= radius <= 30000.0 and np.all(radius + signed > 0.0):
                circles.append((origin + fixed + radius * slope, radius))
    return circles


def tangent_lines_as_arcs(xy, d):
    dx = xy[1] - xy[0]
    distance = np.linalg.norm(dx)
    if distance <= 0:
        return []
    along = dx / distance
    perpendicular = np.array([-along[1], along[0]])
    radius = 100000.0
    hypotheses = []
    for sides in product((-1, 1), repeat=2):
        signed = d * sides
        projection = (signed[1] - signed[0]) / distance
        if abs(projection) >= 1:
            continue
        normal = projection * along + np.sqrt(1 - projection**2) * perpendicular
        on_line = xy[0] - signed[0] * normal
        hypotheses.append((on_line + radius * normal, radius))
    return hypotheses


def spread_anchors(f, p, q, free, ii, features, heuristic, original):
    pairs, stereo = (f[k] for k in ("pairs", "stereo"))
    usable = (free & ~stereo)[pairs].all(0) & (p >= 0.575)
    label = components(len(free), pairs[:, usable])
    endpoint_use = Counter()
    component_use = Counter()
    chosen = set(map(int, original))
    # Retain the reference anchors, then add edges from different local
    # neighborhoods, including edges inside a mixed connected component.
    merit = heuristic + 0.12 * features[:, 7] + 0.08 * np.minimum(1.0, features[:, 12])
    merit += 0.13 * np.maximum(q[ii] - p[ii], 0.0)
    result = list(map(int, original))
    for rank in np.argsort(-merit, kind="stable"):
        ix = int(ii[rank])
        if ix in chosen:
            continue
        a, b = map(int, pairs[:, ix])
        if features[rank, 7] < 0.18 and q[ix] < 0.52:
            continue
        group = tuple(sorted((int(label[a]), int(label[b]))))
        if max(endpoint_use[a], endpoint_use[b]) >= 2 or component_use[group] >= 2:
            continue
        result.append(ix)
        chosen.add(ix)
        endpoint_use.update((a, b))
        component_use[group] += 1
        if len(result) == len(original) + 18:
            break
    return np.asarray(result, dtype=int)


def anchored_paths(ids, residual, gap_endpoints, strength, selected, xy):
    """Rank ordered paths that may traverse more than one selected weak edge."""
    size = len(ids)
    if size < 5 or size > 32:
        return []
    pair_quality = strength[np.ix_(ids, ids)]
    edges = selected[np.ix_(ids, ids)] | (pair_quality >= 0.575)
    distance = np.linalg.norm(xy[ids, None, :] - xy[ids][None, :, :], axis=2)
    edges &= (distance >= 3.0) & (distance <= 130.0)
    first, last = gap_endpoints
    flags = (ids == first).astype(np.int8) + 2 * (ids == last).astype(np.int8)
    node = np.exp(-0.5 * residual**2) + 0.42
    states = []
    for end in range(size):
        flag = int(flags[end])
        candidate = {flag: [(float(node[end]), (end,))]}
        for previous in np.flatnonzero(edges[:end, end]):
            cost = float(
                0.42 * pair_quality[previous, end] - 0.002 * distance[previous, end]
            )
            for covered, options in states[previous].items():
                new = candidate.setdefault(covered | flag, [])
                new.extend(
                    (weight + cost + float(node[end]), path + (end,))
                    for weight, path in options
                )
        states.append(
            {
                mask: sorted(options, key=lambda r: (-r[0], r[1]))[:2]
                for mask, options in candidate.items()
            }
        )
    options = [r for end in states for r in end.get(3, ()) if len(r[1]) >= 5]
    return [
        (ids[list(path)], quality)
        for quality, path in sorted(options, key=lambda r: (-r[0], r[1]))[:4]
    ]


def propose_arcs(f, geo, d, p, q, free, anchors, *, include_lines=False, chain=False):
    xy = geo[:, :2]
    pairs, cells, stereo = (f[k] for k in ("pairs", "cells", "stereo"))
    aa = np.flatnonzero(free & ~stereo)
    if len(aa) < 5:
        return {}, 0
    strength = matrix(np.maximum(p, 0.90 * q), pairs, len(xy))
    ordinary = matrix(p, pairs, len(xy))
    selected = (
        matrix(np.ones(len(anchors), np.float32), pairs[:, anchors], len(xy)).astype(
            bool
        )
        if chain
        else None
    )
    roads = {}
    seen_roads = set()
    hypotheses = 0
    for ix in anchors:
        u, v = pairs[:, ix]
        vec = xy[v] - xy[u]
        span = np.linalg.norm(vec)
        if not 4.0 <= span <= 140.0:
            continue
        allies = []
        for tip, sign, rival in ((u, -1, v), (v, 1, u)):
            delta = xy[aa] - xy[tip]
            distance = np.linalg.norm(delta, axis=1)
            align = sign * (delta @ vec) / np.maximum(1.0, distance * span)
            link = strength[tip, aa]
            allowed = (distance >= 4.0) & (distance <= 100.0) & (align >= 0.35)
            allowed &= (
                (link >= 0.52) & (cells[aa] != cells[tip]) & (cells[aa] != cells[rival])
            )
            candidates = np.flatnonzero(allowed)
            priority = link + 0.23 * align - 0.001 * distance
            allies.extend(
                aa[candidates[np.argsort(-priority[candidates], kind="stable")[:3]]]
            )
        if not allies:
            continue
        for w in set(allies):
            triple = np.array([u, v, w])
            seeds = tangent_circles(xy[triple], d[triple])
            if include_lines:
                seeds.extend(tangent_lines_as_arcs(xy[triple[:2]], d[triple[:2]]))
            for center, radius in seeds:
                hypotheses += 1
                delta = xy[aa] - center
                residual = np.abs(
                    np.abs(np.linalg.norm(delta, axis=1) - radius) - d[aa]
                )
                near = np.flatnonzero(residual <= 2.15)
                if len(near) < 5:
                    continue
                phase = np.arctan2(delta[near, 1], delta[near, 0])
                order = np.argsort(phase, kind="stable")
                phase = phase[order]
                gaps = np.diff(np.r_[phase, phase[0] + 2 * np.pi]) * radius
                start = int(gaps.argmax()) + 1
                road = np.roll(near[order], -start)
                arc = np.roll(gaps, -start)[:-1]
                nxt = strength[aa[road[:-1]], aa[road[1:]]]
                # A geometric road can cross a gap even when there is no
                # strong edge, but very long unsupported intervals split it.
                split = (arc > 130) | ((arc > 65) & (nxt < 0.35))
                if chain:
                    split &= ~selected[aa[road[:-1]], aa[road[1:]]] | (arc > 130)
                for group in np.split(road, np.flatnonzero(split) + 1):
                    ids = aa[group]
                    if len(ids) < 5 or not np.isin(triple, ids).all():
                        continue
                    scores = strength[np.ix_(ids, ids)]
                    linked = (scores >= 0.50).sum(1)
                    keep = (linked >= 1) | np.isin(ids, triple)
                    if chain:
                        keep |= selected[np.ix_(ids, ids)].any(1)
                    ids, error = ids[keep], residual[group[keep]]
                    order2 = np.argsort(error, kind="stable")
                    _, first = np.unique(cells[ids[order2]], return_index=True)
                    keep2 = np.sort(order2[first]) if chain else order2[first]
                    ids, error = ids[keep2], error[keep2]
                    if len(ids) < 5 or not np.isin(triple, ids).all():
                        continue
                    if chain:
                        road_key = (int(ix), tuple(ids))
                        if road_key in seen_roads:
                            continue
                        seen_roads.add(road_key)
                        for path, quality in anchored_paths(
                            ids, error, (u, v), strength, selected, xy
                        ):
                            key = tuple(sorted(map(int, path)))
                            value = quality + 0.25 * (p[ix] + q[ix])
                            if key not in roads or value > roads[key][0]:
                                roads[key] = float(value), int(ix)
                        continue
                    edge_matrix = ordinary[np.ix_(ids, ids)]
                    supported = (edge_matrix >= 0.575).sum(1)
                    quality = (
                        np.exp(-0.5 * error**2).sum()
                        + 0.25 * np.minimum(2, supported).sum()
                        + 0.25 * (p[ix] + q[ix])
                    )
                    key = tuple(sorted(map(int, ids)))
                    if key not in roads or quality > roads[key][0]:
                        roads[key] = float(quality), int(ix)
    # Limit near-duplicates before the actual axial and stereo fitting budget.
    unique, kept = {}, []
    for key in sorted(roads, key=lambda key: (-roads[key][0], key)):
        mask = set(key)
        if any(len(mask & member) / len(mask | member) > 0.90 for member in kept):
            continue
        unique[key] = roads[key]
        kept.append(mask)
        if len(kept) == 64:
            break
    return unique, hypotheses


def two_sided(track, geo, stereo, cells, p):
    """Require separate stereo evidence from the two ends of the weak bridge."""
    aa = np.array([j for j in track["indices"] if not stereo[j]], dtype=int)
    ss = np.array(track["confirmed_stereo_indices"], dtype=int)
    if not passes_strict_confirmation(track) or len(aa) < 6:
        return False
    delta = geo[:, :2] - track["fit"][:2]
    phase = np.arctan2(delta[:, 1], delta[:, 0])
    ordered = np.sort(phase[aa])
    gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
    start = ordered[(gaps.argmax() + 1) % len(ordered)]
    progress = (phase - start) % (2 * np.pi)
    boundary = float(progress[track["bridge"]].mean())
    left, right = aa[progress[aa] <= boundary], aa[progress[aa] > boundary]
    if min(len(left), len(right)) < 2:
        return False
    sa = set(cells[ss[np.max(p[np.ix_(left, ss)], axis=0) >= 0.65]])
    sb = set(cells[ss[np.max(p[np.ix_(right, ss)], axis=0) >= 0.65]])
    return bool(sa and sb and len(sa | sb) >= 2)


def evaluate(f, geo, d, truth, p, q, low, reference, coverage=False, chain=False):
    probe = base.probe
    pairs, cells, stereo = (f[k] for k in ("pairs", "cells", "stereo"))
    baseline, free = protected(f, geo, d, p)
    if reference is None:
        found = matched_ids(baseline, truth, stereo, cells)
        _, found_2d = probe.score_tracks(baseline, truth, stereo, probe.DEFAULT_CONFIG)
        low = {
            int(t)
            for t, n in zip(
                *np.unique(truth[(truth >= 0) & ~stereo], return_counts=True)
            )
            if n >= 5
            and t not in found
            and len(np.unique(cells[(truth == t) & stereo])) >= 2
            and stage(int(t), f, truth, p, found_2d) == "scoring_break"
        }
    ii, features, heuristic = event_features(f, geo, d, p, q, free)
    anchors = ii[np.argsort(-heuristic, kind="stable")[:18]]
    working = matrix(np.maximum(p, 0.90 * q), pairs, len(free))

    def nominate(_f, _geo, p, q, free):
        return propose_arcs(f, geo, d, p, q, free, anchors)

    def grow(indices, fit, rms, free):
        return refill_hits(indices, fit, rms, free, geo[:, :2], d, cells, working)

    added, diag, (_, stages) = recover(
        f, geo, d, p, q, baseline, proposer=nominate, grow=grow
    )

    def nominated(paths):
        return {
            tid
            for tid in low
            if any(
                (truth[list(h)] == tid).sum()
                >= max(5, 0.8 * len(h), 0.5 * ((truth == tid) & ~stereo).sum())
                for h in paths
            )
        }

    def bridge_coverage(edges):
        answer = set()
        for tid in low:
            own = (truth == tid) & ~stereo
            select = own[pairs].all(0) & (p >= 0.575)
            labels = components(len(geo), pairs[:, select])
            ends = pairs[:, edges]
            if (own[ends].all(0) & (labels[ends[0]] != labels[ends[1]])).any():
                answer.add(tid)
        return answer

    supported = nominated(stages["nominated"])
    coverage_rows = {}
    outcomes = {}
    modes = [
        ("standard", baseline),
        (
            "arc",
            additive(
                baseline,
                [
                    t
                    for t in added
                    if t["rms"] <= 1.15 and len(t["confirmed_stereo_indices"]) >= 3
                ],
            ),
        ),
        (
            "arc_strict",
            additive(baseline, [t for t in added if passes_strict_confirmation(t)]),
        ),
    ]
    if reference is None:
        ordinary = matrix(p, pairs, len(free))
        modes.extend(
            [
                (
                    "arc_two_sided",
                    additive(
                        baseline,
                        [
                            t
                            for t in added
                            if two_sided(t, geo, stereo, cells, ordinary)
                        ],
                    ),
                ),
                (
                    "arc_long",
                    additive(
                        baseline,
                        [
                            t
                            for t in added
                            if passes_strict_confirmation(t)
                            and sum(not stereo[j] for j in t["indices"]) >= 7
                        ],
                    ),
                ),
            ]
        )
    if coverage:
        wide = spread_anchors(f, p, q, free, ii, features, heuristic, anchors)
        coverage_rows.update(
            anchor_original=sorted(bridge_coverage(anchors)),
            anchor_available=sorted(bridge_coverage(ii)),
            anchor_spread=sorted(bridge_coverage(wide)),
        )
        variants = (
            (("arc_chained", False),)
            if chain
            else (("arc_spread", False), ("arc_spread_lines", True))
        )
        for label, lines in variants:

            def broad(_f, _geo, p, q, free):
                return propose_arcs(
                    f, geo, d, p, q, free, wide, include_lines=lines, chain=chain
                )

            choices, extra_diag, (_, extra_stages) = recover(
                f, geo, d, p, q, baseline, proposer=broad, grow=grow
            )
            coverage_rows[label + "_nominated"] = sorted(
                nominated(extra_stages["nominated"])
            )
            coverage_rows[label + "_hypotheses"] = extra_diag["states"]
            modes.append(
                (
                    label,
                    additive(
                        baseline,
                        [
                            t
                            for t in choices
                            if passes_strict_confirmation(t)
                            and sum(not stereo[j] for j in t["indices"]) >= 7
                        ],
                    ),
                )
            )
    for label, tracks in modes:
        ids = sorted(matched_ids(tracks, truth, stereo, cells))
        outcomes[label] = dict(
            counts=probe.seeds(tracks, truth, stereo, cells),
            ids=ids,
            bridges=0,
            low_found=sorted(low & set(ids)),
        )
    if reference is not None:
        assert outcomes["standard"]["ids"] == reference["standard"]["ids"]
        outcomes["boost_reference"] = reference["heuristic"]
    return dict(
        outcomes=outcomes,
        diag=diag,
        low_targets=sorted(low),
        arc_nominated=sorted(supported),
        coverage=coverage_rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--chain", action="store_true")
    args = parser.parse_args()
    if args.chain:
        args.coverage = True
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    records = [
        training / "critical_aa_bridges_20261205",
        training / "critical_aa_focused_paths_20261205",
    ]
    audit = json.loads(
        (training / "resume20_miss_audit_20261204" / "summary.json").read_text()
    )["tracks"]["shared_after"]
    priority = json.loads((records[0] / "reconnected_still_missed.json").read_text())[
        "events"
    ]
    dataset = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    indices = {e: i for i, e in enumerate(dataset.ids)}
    membership = {}
    for split, path in zip(("first120", "other80"), records):
        membership.update(
            {
                eid: (split, path)
                for eid in json.loads((path / "summary.json").read_text())["events"]
            }
        )
    out = training / "bridge_arc_consensus_20261205"
    if args.fresh or args.coverage:
        eligible = set(dataset.ids) - set(membership)
        if args.coverage:
            previous = (
                training / "bridge_arc_consensus_fresh_20261205" / "contract.json"
            )
            eligible -= set(json.loads(previous.read_text())["events"])
        rng = np.random.default_rng(2026120596 if args.coverage else 2026120554)
        events = [
            int(e)
            for shard in range(10)
            for e in rng.choice(
                sorted(i for i in eligible if i // 1000 == shard),
                12 if args.coverage else 10,
                replace=False,
            )
        ]
        membership = {e: ("fresh", None) for e in events}
        out = training / "bridge_arc_consensus_fresh_20261205"
        if args.coverage:
            out = training / "bridge_arc_anchor_coverage_20261205"
        if args.chain:
            events = json.loads((out / "contract.json").read_text())["events"]
            membership = {e: ("fresh", None) for e in events}
            out = training / "bridge_arc_multi_edge_paths_20261205"
    out.mkdir(exist_ok=True)
    order = ("shared_after", "ordinary_after")
    paths = [
        training / RUNS[k] / "best_interaction_network_joint_no_time.pth" for k in order
    ]
    meta = dict(
        events=sorted(membership),
        weights=[sha(x) for x in paths],
        code=sha(Path(__file__)),
    )
    contract = out / "contract.json"
    if (
        contract.exists()
        and json.loads(contract.read_text()) != meta
        and any(out.glob("event_*.json"))
    ):
        raise ValueError("Different arc-consensus contract")
    save_json(contract, meta)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), p, device)
        for p in paths
    ]
    pending = {}
    total = sum((out / f"event_{eid}.json").exists() for eid in membership)

    def drain():
        nonlocal total
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            save_json(out / f"event_{pending.pop(job)}.json", job.result())
            total += 1
            if total % 20 == 0:
                print("evaluated", total, flush=True)

    with ProcessPoolExecutor(
        max_workers=6, initializer=base.budget.make_worker
    ) as pool:
        for eid in sorted(membership, key=lambda e: (str(e) not in priority, e)):
            if (out / f"event_{eid}.json").exists():
                continue
            g = dataset[indices[eid]]
            c, s, t = (v.numpy() for v in (g.cell_id, g.stereo, g.truth))
            with np.load(dataset.root / "events" / f"event_{eid:05d}.npz") as raw:
                d = raw["d"]
            pairs = g.edge_index[:, : g.num_edges // 2].numpy()
            if not np.array_equal(
                pairs, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
            ):
                raise ValueError("Misaligned candidate graph")
            g = g.to(device)
            p, q = [score(model, g, device) for model in models]
            old = (
                None
                if args.fresh or args.coverage
                else json.loads((membership[eid][1] / f"event_{eid}.json").read_text())
            )
            low = {
                int(key.split("/")[1])
                for key, row in audit.items()
                if key.startswith(f"{eid}/") and row["reason"] == "axial_low_scores"
            }
            pending[
                pool.submit(
                    evaluate,
                    dict(pairs=pairs, cells=c, stereo=s),
                    dataset.geometry[c],
                    d,
                    t,
                    p,
                    q,
                    low,
                    old,
                    args.coverage,
                    args.chain,
                )
            ] = eid
            if len(pending) >= 10:
                drain()
        while pending:
            drain()
    rows = {
        eid: json.loads((out / f"event_{eid}.json").read_text()) for eid in membership
    }
    summary = {}
    for part in (
        ("fresh",) if args.fresh or args.coverage else ("first120", "other80", "all")
    ):
        selected = {
            eid: r
            for eid, r in rows.items()
            if part == "all" or membership[eid][0] == part
        }
        results = summarize({eid: r["outcomes"] for eid, r in selected.items()})
        for k, report in results.items():
            report["recovered_low"] = sum(
                len(r["outcomes"][k]["low_found"]) for r in selected.values()
            )
            report["rescued_previously_reconnected"] = sum(
                len(
                    set(r["outcomes"][k]["ids"])
                    & {int(t) for t in priority.get(str(eid), {})}
                )
                for eid, r in selected.items()
            )
        summary[part] = dict(
            events=len(selected),
            targets=sum(len(r["low_targets"]) for r in selected.values()),
            nominated=sum(len(r["arc_nominated"]) for r in selected.values()),
            results=results,
        )
        if args.coverage:
            totals = Counter()
            for row in selected.values():
                totals.update(
                    {
                        k: len(v) if isinstance(v, list) else v
                        for k, v in row["coverage"].items()
                    }
                )
            summary[part]["coverage"] = totals
    save_json(out / "summary.json", dict(**meta, summary=summary))
    print("completed", len(rows), flush=True)


if __name__ == "__main__":
    main()
