"""Recover one weak AA gap between locally coherent edge chains."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_shared_noise_misses import largest
from two_stage_core import fit_2d_circle
from validate_shared_axial_bridges import additive, base, matched_ids, reconstruct
from validate_shared_axial_only import main as run_comparison


def nominate(points, cells, pairs, p, q, free, *, relaxed=False, focus=None):
    a, b = pairs
    distance = np.linalg.norm(points[b] - points[a], axis=1)
    usable = free[a] & free[b] & (cells[a] != cells[b]) & (distance >= 5)
    strong = usable & (p >= (0.575 if relaxed else 0.70)) & (distance <= 120)
    weak = usable & (p < 0.575) & (distance <= (150 if relaxed else 95))
    weak &= ((p >= 0.05) | (q >= 0.45)) if relaxed else (p >= 0.10)
    if focus is not None:
        weak &= focus
    min_alignment = 0.40 if relaxed else 0.68
    adjacent = defaultdict(list)
    for i in np.flatnonzero(strong):
        adjacent[a[i]].append((b[i], float(p[i])))
        adjacent[b[i]].append((a[i], float(p[i])))
    for node, row in adjacent.items():
        adjacent[node] = sorted(row, key=lambda v: (-v[1], v[0]))[:5]

    def alignment(x, y, z):
        u, v = points[y] - points[x], points[z] - points[y]
        return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))

    def extend(path, left):
        keep = [(path, 0.0)]
        frontier = keep
        for _ in range(6):
            next_frontier = []
            for route, rank in frontier:
                tip, prev = (route[0], route[1]) if left else (route[-1], route[-2])
                seen = set(cells[list(route)])
                for other, conf in adjacent.get(tip, ()):
                    if cells[other] in seen:
                        continue
                    angle = alignment(prev, tip, other)
                    if angle < min_alignment:
                        continue
                    new = (other,) + route if left else route + (other,)
                    next_frontier.append((new, rank + conf + angle - 1.0))
            frontier = sorted(next_frontier, key=lambda x: (-x[1], x[0]))[:2]
            keep.extend(frontier)
            if not frontier:
                break
        return sorted(keep, key=lambda x: (-x[1], x[0]))[:3] + keep[:1]

    states = []
    for i in np.flatnonzero(weak):
        x, y = a[i], b[i]
        for u, pu in adjacent.get(x, ()):
            for v, pv in adjacent.get(y, ()):
                route = (u, x, y, v)
                if len(set(cells[list(route)])) != 4:
                    continue
                left, right = alignment(u, x, y), alignment(x, y, v)
                if min(left, right) < min_alignment:
                    continue
                rank = left + right + 0.25 * (pu + pv) + 0.30 * p[i] + 0.25 * q[i]
                states.append((rank, route, int(i)))
    states.sort(key=lambda x: (-x[0], x[1]))
    proposals = {}
    for rank, route, edge in states[:80]:
        for head, gain_left in extend(route, True):
            for path, gain_right in extend(head, False):
                if len(path) < 5:
                    continue
                key = tuple(sorted(path))
                value = rank + 0.55 * (gain_left + gain_right)
                if key not in proposals or value > proposals[key][0]:
                    proposals[key] = (value, edge)
    return proposals, len(states)


def recover(
    f,
    geo,
    d,
    p,
    q,
    baseline,
    *,
    proposer=None,
    grow=None,
    trace=None,
    fit_budget=16,
    suppress_overlap=True,
    stereo_solver=None,
):
    probe = base.probe
    pairs, cells, stereo = (f[k] for k in ("pairs", "cells", "stereo"))
    free = np.ones(len(cells), bool)
    for t in baseline:
        if t["coarse_3d"]["seed_ready"]:
            free[t["indices"]] = False
    xy = geo[:, :2]
    if proposer is None:
        proposals, states = nominate(
            xy, cells, pairs, p, q, free & ~stereo, relaxed=True
        )
    else:
        proposals, states = proposer(f, geo, p, q, free)
    stages = dict(nominated=list(proposals), fitted=[], verified=[])
    masked = np.where(free[pairs].all(0), p, 0.0)
    fitted = []
    admitted = []
    fit_calls = 0
    for hits, (_, edge) in sorted(proposals.items(), key=lambda t: (-t[1][0], t[0])):
        hit_set = set(hits)
        entry = {"nominated": hits}
        if trace is not None:
            trace.append(entry)
        if suppress_overlap and any(
            len(hit_set & other) >= 0.80 * len(hit_set) for other in fitted
        ):
            entry["stage"] = "overlap"
            continue
        if fit_calls >= fit_budget:
            if trace is None:
                break
            entry["stage"] = "budget"
            continue
        fit_calls += 1
        entry["stage"] = "axial_fit"
        indices = list(hits)
        fit = fit_2d_circle(*xy[indices].T, d[indices])
        if fit is None or not np.all(np.isfinite(fit)) or fit[2] <= 0.0:
            continue
        residual = (
            np.abs(np.linalg.norm(xy[indices] - fit[:2], axis=1) - fit[2]) - d[indices]
        )
        rms = float(np.sqrt(np.mean(residual**2)))
        if rms > 1.4 or np.abs(residual).max() > 3.0:
            continue
        if grow is not None:
            indices, fit, rms = grow(indices, fit, rms, free & ~stereo)
            hit_set = set(indices)
        entry["fitted"] = indices
        stages["fitted"].append(hits)
        axial = dict(
            indices=indices,
            fit=list(fit),
            rms=rms,
            stage="gap_ca",
            bridge=pairs[:, edge].tolist() if edge is not None else None,
        )
        if grow is not None:
            axial["original_axial_indices"] = list(hits)
        joint, _ = probe.attach_stereo(
            [axial], geo, d, cells, pairs, masked, probe.DEFAULT_CONFIG
        )
        if stereo_solver is None:
            hypotheses = probe.coarse.propose(
                joint, geo, d, cells, pairs, masked, refine=False
            )
            output, _ = probe.coarse.select(
                joint, hypotheses, geo, cells, "guarded_loose"
            )
        else:
            hypotheses, output = stereo_solver(
                probe, joint, geo, d, cells, pairs, masked
            )
        if trace is not None:
            entry["stage"] = (
                "stereo_geometry"
                if not hypotheses[0]["hypotheses"]
                else "stereo_selection"
            )
            entry["confirmed"] = output[0]["confirmed_stereo_indices"]
            entry["rms"] = rms
        if output[0]["coarse_3d"]["seed_ready"]:
            entry["stage"] = "verified"
            fitted.append(hit_set)
            admitted.append(output[0])
            stages["verified"].append(hits)
    return (
        admitted,
        dict(
            states=states,
            proposals=len(proposals),
            fits=fit_calls,
            verified=len(admitted),
        ),
        (free, stages),
    )


def stage(tid, f, truth, p, found_2d):
    own = (truth == tid) & ~f["stereo"]
    true = own[f["pairs"]].all(0)
    need = max(5, (int(own.sum()) + 1) // 2)
    if tid in found_2d:
        return "stereo_stage"
    if largest(own, f["pairs"], true) < need:
        return "candidate_graph"
    if largest(own, f["pairs"], true & (p >= 0.575)) < need:
        return "scoring_break"
    return "extraction_competition"


def passes_strict_confirmation(track):
    return track["rms"] <= 0.90 and len(track["confirmed_stereo_indices"]) >= 4


def evaluate(f, geo, d, truth, p, q, *, proposer=None):
    probe = base.probe
    stereo, cells = f["stereo"], f["cells"]
    baseline = reconstruct(f, geo, d, p)
    rescue, diag, audit = recover(f, geo, d, p, q, baseline, proposer=proposer)
    _, found_2d = probe.score_tracks(baseline, truth, stereo, probe.DEFAULT_CONFIG)
    old = matched_ids(baseline, truth, stereo, cells)
    misses = {}
    free, stages = audit
    eligible = {
        int(tid): int(n)
        for tid, n in zip(*np.unique(truth[(truth >= 0) & ~stereo], return_counts=True))
        if n >= 5 and len(np.unique(cells[(truth == tid) & stereo])) >= 2
    }
    for tid in eligible.keys() - old:
        if stage(tid, f, truth, p, found_2d) != "scoring_break":
            continue
        target = max(5, (eligible[tid] + 1) // 2)
        available = int(((truth == tid) & free & ~stereo).sum())
        reason = (
            "insufficient_free_axial"
            if available < target
            else "no_matching_nomination"
        )
        for key, options in stages.items():
            for path in options:
                count = int((truth[list(path)] == tid).sum())
                if count >= target and count / len(path) >= 0.8:
                    reason = key
                    break
        misses[tid] = reason
    strict = [t for t in rescue if passes_strict_confirmation(t)]
    modes = dict(
        standard=baseline,
        gap_ca=additive(baseline, rescue),
        gap_ca_strict=additive(baseline, strict),
    )
    result = {}
    for name, tracks in modes.items():
        found = matched_ids(tracks, truth, stereo, cells)
        joined = [t for t in tracks if t.get("stage") == "gap_ca"]
        bridge_types = Counter(
            (
                "same_truth"
                if truth[a] >= 0 and truth[a] == truth[b]
                else "different_truth"
            )
            for a, b in (t["bridge"] for t in joined)
        )
        result[name] = dict(
            counts=probe.seeds(tracks, truth, stereo, cells),
            ids=sorted(found),
            bridges=len(joined),
            bridge_types=bridge_types,
            gained_causes={
                tid: stage(tid, f, truth, p, found_2d) for tid in found - old
            },
            diagnostics=diag if name == "gap_ca" else {},
            baseline_scoring_breaks=misses if name == "standard" else {},
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    root = base.probe.DATA_ROOT.parent / "joint_training"
    name = "fragment_gap_ca_relaxed_20261204"
    exclusions = [
        root / x / "contract.json"
        for x in (
            "shared_axial_only_20261204",
            "shared_conflict_split_20261204",
            "shared_hit_release_20261204/pilot",
        )
    ]
    if args.replicate:
        exclusions.append(root / name / "contract.json")
    run_comparison(
        evaluate,
        name + ("_replication" if args.replicate else ""),
        24 if args.replicate else 8,
        2026120487 if args.replicate else 2026120482,
        exclusions,
    )
