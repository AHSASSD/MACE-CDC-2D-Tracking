"""Train and evaluate a small fragment-pair scorer with frozen edge networks."""

from collections import Counter
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from evaluate_resume20 import RUNS
from validate_fragment_gap_ca import passes_strict_confirmation, recover
from two_stage_core import fit_2d_circle
from validate_tracklet_roads import nominate as nominate_roads
from validate_shared_axial_bridges import (
    JointEventDataset,
    JointInteractionNetwork,
    additive,
    base,
    matched_ids,
    reconstruct,
    save_json,
    score,
    sha,
    summarize,
)


def matrix(values, pairs, n):
    output = np.zeros((n, n), np.float32)
    output[tuple(pairs)] = output[tuple(pairs[::-1])] = values
    return output


def generate(
    f, geo, d, p, q, free, limit=900, *, wide=False, details=None, allow_four=False
):
    """Build short paths even inside a large or mixed connected component."""
    pairs, stereo, cells = (f[k] for k in ("pairs", "stereo", "cells"))
    aa = np.flatnonzero(free & ~stereo)
    if len(aa) < 5:
        return [], np.empty((0, 19), np.float32), np.empty(0)
    pm, qm = (matrix(v, pairs, len(free)) for v in (p, q))
    points = geo[aa, :2]
    diff = points[None] - points[:, None]
    distance = np.linalg.norm(diff, axis=2)
    strength = np.maximum(pm[np.ix_(aa, aa)], 0.9 * qm[np.ix_(aa, aa)])
    valid = (distance >= 4) & (distance <= 105) & (cells[aa, None] != cells[aa])
    priority = np.where(
        valid & (strength >= (0.40 if wide else 0.54)), strength - 0.002 * distance, -1
    )
    neighbors = []
    for i, row in enumerate(priority):
        best = [int(j) for j in np.argsort(-row, kind="stable")[:3] if row[j] >= 0]
        if wide:
            # Keep nearby alternatives and both ends of a long fragment.
            local = np.flatnonzero((row >= 0) & (distance[i] <= 35))
            nearest = local[np.argsort(distance[i, local], kind="stable")[:3]]
            best = list(dict.fromkeys([*best, *map(int, nearest)]))
        neighbors.append(best)
    paths = set()
    for i, adjoining in enumerate(neighbors):
        for j in adjoining:
            paths.add(tuple(sorted((i, j))))
            for k in neighbors[j]:
                if k == i or cells[aa[k]] == cells[aa[i]]:
                    continue
                u, v = diff[i, j], diff[j, k]
                if (u @ v) < (0.20 if wide else 0.45) * distance[i, j] * distance[j, k]:
                    continue
                paths.add(tuple(sorted((i, j, k))))
                for m in neighbors[k]:
                    if cells[aa[m]] in cells[aa[[i, j, k]]]:
                        continue
                    if (v @ diff[k, m]) >= (0.40 if wide else 0.60) * distance[
                        j, k
                    ] * distance[k, m]:
                        paths.add(tuple(sorted((i, j, k, m))))
                        if wide:
                            for end in neighbors[m][:3]:
                                if cells[aa[end]] in cells[aa[[i, j, k, m]]]:
                                    continue
                                if (diff[k, m] @ diff[m, end]) >= 0.50 * distance[
                                    k, m
                                ] * distance[m, end]:
                                    paths.add(tuple(sorted((i, j, k, m, end))))
    if len(paths) < 2:
        return [], np.empty((0, 19), np.float32), np.empty(0)

    # Preserve local diversity while keeping the fragment-pair set bounded.
    def path_priority(path):
        hits = np.asarray(path)
        a, b = np.triu_indices(len(hits), k=1)
        return float(strength[hits[a], hits[b]].max()) + 0.06 * len(hits)

    ranked_paths = sorted(paths, key=lambda x: (-path_priority(x), x))
    if wide:
        # Reserve slots by fragment length, so high-scoring long paths do
        # not crowd out the short fragment at an actual break.
        groups = [[x for x in ranked_paths if len(x) == n][:240] for n in range(2, 6)]
        ranked_paths = [x for group in groups for x in group]
    frags = [aa[list(x)] for x in ranked_paths[: 960 if wide else 550]]
    if details is not None:
        details["fragments"] = frags
    centers = np.array([geo[h, :2].mean(0) for h in frags])
    directions, spans, curvature, sigmas = [], [], [], []
    for ids, center in zip(frags, centers):
        xy = geo[ids, :2] - center
        _, _, vectors = np.linalg.svd(xy, full_matrices=False)
        axis = vectors[0]
        t, n = xy @ axis, xy @ vectors[1]
        span = np.ptp(t)
        qcol = t**2 - np.mean(t**2)
        directions.append(axis)
        spans.append(span)
        curvature.append(abs(2 * (qcol @ n) / (qcol @ qcol + 2000.0)))
        sigmas.append((1.0 + d[ids].mean()) / max(span, 5.0))
    directions, spans, curvature, sigmas = map(
        np.asarray, (directions, spans, curvature, sigmas)
    )
    i, j = np.triu_indices(len(frags), 1)
    gap_vec = centers[j] - centers[i]
    gap = np.linalg.norm(gap_vec, axis=1)
    axis = gap_vec / np.maximum(gap[:, None], 1.0)
    alignment = np.minimum(
        np.abs((directions[i] * axis).sum(1)), np.abs((directions[j] * axis).sum(1))
    )
    angle = np.abs((directions[i] * directions[j]).sum(1))
    possible = (gap >= 6) & (gap <= (200 if wide else 165))
    possible &= (alignment >= (0.15 if wide else 0.25)) & (
        angle >= (0.22 if wide else 0.35)
    )
    ranks = 1.2 * alignment + 0.7 * angle - gap / 175 + 0.007 * (spans[i] + spans[j])
    order = np.argsort(-np.where(possible, ranks, -np.inf), kind="stable")
    ss = np.flatnonzero(free & stereo)
    stereo_support = [pm[np.ix_(h, ss)].max(0) for h in frags]
    features, hitsets, geometry = [], [], []
    seen = set()
    for k in order:
        if not possible[k] or len(features) == limit:
            break
        a, b = frags[i[k]], frags[j[k]]
        ids = tuple(sorted(set(a) | set(b)))
        if (
            len(ids) != len(a) + len(b)
            or len(ids) < (4 if allow_four else 5)
            or ids in seen
        ):
            continue
        if len(np.unique(cells[list(ids)])) != len(ids):
            continue
        seen.add(ids)
        nearest = np.linalg.norm(geo[a, :2][:, None] - geo[b, :2], axis=2).min()
        cross_p, cross_q = (v[np.ix_(a, b)] for v in (pm, qm))
        sa, sb = stereo_support[i[k]], stereo_support[j[k]]
        along = axis[k]
        normal = np.array([-along[1], along[0]])
        pull = abs(
            float(
                (centers[j[k]] - centers[i[k]])
                @ np.array([-directions[i[k], 1], directions[i[k], 0]])
            )
        ) + abs(
            float(
                (centers[i[k]] - centers[j[k]])
                @ np.array([-directions[j[k], 1], directions[j[k], 0]])
            )
        )
        # Keep score features paired to permit model-role augmentation.
        features.append(
            (
                min(len(a), len(b)),
                max(len(a), len(b)),
                gap[k],
                nearest,
                alignment[k],
                angle[k],
                min(spans[i[k]], spans[j[k]]),
                max(spans[i[k]], spans[j[k]]),
                abs(curvature[i[k]] - curvature[j[k]]),
                sigmas[i[k]] + sigmas[j[k]],
                pull,
                cross_p.max(),
                cross_p.mean(),
                cross_q.max(),
                cross_q.mean(),
                min((sa >= 0.55).sum(), (sb >= 0.55).sum()),
                (np.minimum(sa, sb) >= 0.45).sum(),
                d[list(ids)].mean(),
                np.ptp(geo[list(ids), :2] @ normal),
            )
        )
        geometry.append(ranks[k] + 0.30 * cross_q.max() + 0.35 * cross_p.max())
        hitsets.append((ids, a.tolist(), b.tolist()))
    return (
        hitsets,
        np.asarray(features, np.float32).reshape(-1, 19),
        np.asarray(geometry),
    )


def labels(hitsets, truth, stereo):
    counts = Counter(int(t) for t in truth[~stereo] if t >= 0)
    owner = np.full(len(hitsets), -1, dtype=np.int64)
    for j, (ids, a, b) in enumerate(hitsets):
        first, n = Counter(int(t) for t in truth[a]).most_common(1)[0]
        if first < 0 or n < 0.8 * len(a) or (truth[b] == first).sum() < 0.8 * len(b):
            continue
        if (truth[list(ids)] == first).sum() < max(5, (counts[first] + 1) // 2):
            continue
        owner[j] = first
    return owner


def model():
    return nn.Sequential(
        nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
    )


def fit_head(train, validation, out):
    torch.manual_seed(20261204)
    x, y = (np.concatenate([row[k] for row in train]) for k in ("features", "labels"))
    need = int(y.sum())
    if need < 20:
        raise ValueError(f"Only {need} positive training pairs")
    swap = x.copy()
    swap[:, 11:15] = x[:, [13, 14, 11, 12]]
    x, y = np.concatenate((x, swap)), np.tile(y, 2)
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1e-3)
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.from_numpy(y.astype(np.float32))
    head = model()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(min(30.0, (len(y) - 2 * need) / (2 * need)))
    )
    rng = np.random.default_rng(20261205)
    best = (-1.0, None, None)
    history = []
    for epoch in range(1, 21):
        head.train()
        for idx in np.array_split(rng.permutation(len(x)), max(1, len(x) // 1024)):
            optimizer.zero_grad()
            loss = loss_fn(head(xt[idx]).flatten(), yt[idx])
            loss.backward()
            optimizer.step()
        head.eval()
        score = 0.0
        with torch.inference_mode():
            for v in validation:
                if v["labels"].any():
                    ranks = (
                        head(torch.from_numpy((v["features"] - mean) / std))
                        .flatten()
                        .numpy()
                    )
                    order = np.argsort(-ranks, kind="stable")[:16]
                    score += len(set(v["owners"][order]) - {-1})
        history.append(dict(epoch=epoch, validation_truth_tracks_top16=int(score)))
        if score > best[0]:
            best = (
                score,
                epoch,
                {k: v.detach().clone() for k, v in head.state_dict().items()},
            )
    head.load_state_dict(best[2])
    with torch.inference_mode():
        scores = np.concatenate(
            [
                head(torch.from_numpy((v["features"] - mean) / std))
                .flatten()
                .sigmoid()
                .numpy()
                for v in validation
            ]
        )
    truth = np.concatenate([v["labels"] for v in validation])
    cut = 1.01
    for candidate in np.arange(0.60, 1.001, 0.025):
        keep = scores >= candidate
        if keep.sum() >= 10 and truth[keep].mean() >= 0.85:
            cut = float(candidate)
            break
    packet = dict(mean=mean, std=std, weights=best[2], epoch=best[1], cut=cut)
    torch.save(packet, out / "fragment_pair_head.pth")
    save_json(
        out / "training.json",
        dict(
            positive_pairs=need,
            pair_count=len(y) // 2,
            validation_events=len(validation),
            best_epoch=best[1],
            cut=cut,
            history=history,
        ),
    )
    print("trained", need, "positive pairs, selected epoch", best[1], flush=True)
    return packet


def preparation(f, geo, d, truth, p, q, residual):
    free = np.ones(len(truth), bool)
    if residual:
        for track in reconstruct(f, geo, d, p):
            if track["coarse_3d"]["seed_ready"]:
                free[track["indices"]] = False
    hs, x, rank = generate(f, geo, d, p, q, free)
    own = labels(hs, truth, f["stereo"])
    return dict(features=x, labels=own >= 0, owners=own, geometry=rank)


def refill_hits(indices, fit, rms, free, xy, drift, cells, support):
    radial = xy - fit[:2]
    angle = np.arctan2(radial[:, 1], radial[:, 0])
    phase = np.sort(angle[indices])
    gaps = np.diff(np.r_[phase, phase[0] + 2 * np.pi])
    start = phase[(gaps.argmax() + 1) % len(phase)]
    along = (angle - start) % (2 * np.pi)
    pad = min(12.0 / fit[2], 0.2)
    residual = np.abs(np.abs(np.linalg.norm(radial, axis=1) - fit[2]) - drift)
    votes = (support[:, indices] >= 0.53).sum(1)
    eligible = free & ~np.isin(cells, cells[indices]) & (residual <= 1.4) & (votes >= 2)
    eligible &= (along <= 2 * np.pi - gaps.max() + pad) | (along >= 2 * np.pi - pad)
    order = np.flatnonzero(eligible)
    order = order[np.argsort(residual[order] - 0.15 * votes[order], kind="stable")]
    used = set()
    extra = []
    for i in order:
        if cells[i] not in used:
            extra.append(int(i))
            used.add(cells[i])
        if len(extra) == 3:
            break
    if extra:
        grown = sorted([*indices, *extra])
        proposal = fit_2d_circle(*xy[grown].T, drift[grown])
        if proposal is not None and np.all(np.isfinite(proposal)) and proposal[2] > 0:
            error = (
                np.abs(np.linalg.norm(xy[grown] - proposal[:2], axis=1) - proposal[2])
                - drift[grown]
            )
            new_rms = float(np.sqrt(np.mean(error**2)))
            if new_rms <= 1.4 and np.abs(error).max() <= 3:
                return grown, proposal, new_rms
    return indices, fit, rms


def grow_third(indices, fit, rms, free, xy, d, cells, support):
    radial = xy - fit[:2]
    phase = np.arctan2(radial[:, 1], radial[:, 0])
    ordered = np.sort(phase[indices])
    gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
    anchor = ordered[(gaps.argmax() + 1) % len(ordered)]
    along = ((phase - anchor) % (2 * np.pi)) * fit[2]
    end = (2 * np.pi - gaps.max()) * fit[2]
    residual = np.abs(np.abs(np.linalg.norm(radial, axis=1) - fit[2]) - d)
    remaining = np.flatnonzero(
        free
        & ~np.isin(cells, cells[indices])
        & (residual <= 1.7)
        & ((along <= end + 45) | (along >= 2 * np.pi * fit[2] - 45))
    )
    if len(remaining) < 2:
        return indices, fit, rms
    a, b = np.triu_indices(len(remaining), 1)
    x, y = remaining[a], remaining[b]
    separation = np.linalg.norm(xy[x] - xy[y], axis=1)
    strength = support[x, y]
    bridge = support[np.ix_(remaining, indices)].max(1)
    valid = (
        (cells[x] != cells[y])
        & (strength >= 0.63)
        & (separation >= 4)
        & (separation <= 65)
    )
    valid &= np.maximum(bridge[a], bridge[b]) >= 0.40
    if not valid.any():
        return indices, fit, rms
    quality = (
        strength
        + 0.5 * np.maximum(bridge[a], bridge[b])
        - 0.3 * (residual[x] + residual[y])
    )
    best = int(np.argmax(np.where(valid, quality, -np.inf)))
    grown = sorted([*indices, int(x[best]), int(y[best])])
    proposal = fit_2d_circle(*xy[grown].T, d[grown])
    if proposal is None or not np.all(np.isfinite(proposal)) or proposal[2] <= 0:
        return indices, fit, rms
    error = (
        np.abs(np.linalg.norm(xy[grown] - proposal[:2], axis=1) - proposal[2])
        - d[grown]
    )
    new_rms = float(np.sqrt(np.mean(error**2)))
    if new_rms > 1.4 or np.abs(error).max() > 3:
        return indices, fit, rms
    return grown, proposal, new_rms


def evaluate(
    f,
    geo,
    d,
    truth,
    predictions,
    artifact,
    audit,
    refill=False,
    study=False,
    three=False,
):
    probe = base.probe
    stereo, cells = f["stereo"], f["cells"]
    head = model()
    head.load_state_dict(artifact["weights"])
    head.eval()
    result = {}
    for name, p, q in (("42", *predictions), ("41", *predictions[::-1])):
        start = perf_counter()
        baseline = reconstruct(f, geo, d, p)
        free = np.ones(len(truth), bool)
        for track in baseline:
            if track["coarse_3d"]["seed_ready"]:
                free[track["indices"]] = False
        detail = {}
        hits, features, geometry = generate(f, geo, d, p, q, free, details=detail)
        owners = labels(hits, truth, stereo)
        low = {
            int(t) for t, reason in audit[name].items() if reason == "axial_low_scores"
        }
        with torch.inference_mode():
            probabilities = (
                head(torch.from_numpy((features - artifact["mean"]) / artifact["std"]))
                .flatten()
                .sigmoid()
                .numpy()
            )
        times = {"standard": perf_counter() - start}
        sets = {"standard": baseline}
        coverage = {
            "pairs": len(hits),
            "targets": len(low),
            "oracle": len(low & set(owners)),
        }
        if study:
            for tid in low - set(owners):
                own = (truth == tid) & ~stereo
                need = max(5, (int(own.sum()) + 1) // 2)
                fragments = [
                    set(indices)
                    for indices in detail.get("fragments", ())
                    if own[indices].sum() >= 0.8 * len(indices)
                ]
                if (own & free).sum() < need:
                    reason = "occupied_hits"
                elif not any(
                    a.isdisjoint(b)
                    for j, a in enumerate(fragments)
                    for b in fragments[j + 1 :]
                ):
                    reason = "missing_fragments"
                elif not any(
                    a.isdisjoint(b) and sum(own[list(a | b)]) >= need
                    for j, a in enumerate(fragments)
                    for b in fragments[j + 1 :]
                ):
                    reason = "fragment_pair_too_short"
                else:
                    reason = "pair_not_proposed"
                coverage[reason] = coverage.get(reason, 0) + 1
        arms = (
            (("network_refill", probabilities),)
            if refill
            else (("geo", geometry), ("network", probabilities))
        )
        for mode, values in arms:
            start = perf_counter()
            order = np.argsort(-values, kind="stable")
            coverage[mode + "_top16"] = len(low & set(owners[order[:16]]))
            variants = {hits[j][0]: (float(values[j]), None) for j in order[:48]}
            grow = None
            if refill:
                support = matrix(np.maximum(p, 0.90 * q), f["pairs"], len(truth))
                grow = lambda indices, fit, rms, free: refill_hits(
                    indices, fit, rms, free, geo[:, :2], d, cells, support
                )
            rr, _, _ = recover(
                f,
                geo,
                d,
                p,
                q,
                baseline,
                proposer=lambda *_: (variants, len(variants)),
                grow=grow,
            )
            strict = [t for t in rr if passes_strict_confirmation(t)]
            sets[mode] = additive(baseline, strict)
            times[mode] = perf_counter() - start
            if mode.startswith("network"):
                guarded = [
                    t
                    for t in strict
                    if variants[
                        tuple(
                            t.get(
                                "original_axial_indices",
                                sorted(j for j in t["indices"] if not stereo[j]),
                            )
                        )
                    ][0]
                    >= artifact["cut"]
                ]
                sets[mode + "_guarded"] = additive(baseline, guarded)
                times[mode + "_guarded"] = perf_counter() - start
        if study:
            start = perf_counter()
            wide_h, wide_x, wide_geo = generate(
                f, geo, d, p, q, free, wide=True, limit=1400
            )
            wide_owners = labels(wide_h, truth, stereo)
            coverage["wider_pairs"] = len(wide_h)
            coverage["wider_oracle"] = len(low & (set(owners) | set(wide_owners)))
            with torch.inference_mode():
                wide_p = (
                    head(
                        torch.from_numpy((wide_x - artifact["mean"]) / artifact["std"])
                    )
                    .flatten()
                    .sigmoid()
                    .numpy()
                )
            road = nominate_roads(
                geo[:, :2],
                d,
                np.flatnonzero(free & ~stereo),
                cells,
                matrix(p, f["pairs"], len(free)),
                f["pairs"],
                q,
            )
            road_covered = set()
            for tid in low:
                own = (truth == tid) & ~stereo
                need = max(5, (int(own.sum()) + 1) // 2)
                if any(own[h].sum() >= max(need, 0.8 * len(h)) for h in road):
                    road_covered.add(tid)
            coverage["road_oracle"] = len(road_covered)
            coverage["union_oracle"] = len(
                low & (set(owners) | set(wide_owners) | road_covered)
            )
            support = matrix(np.maximum(p, 0.90 * q), f["pairs"], len(truth))

            def expand(indices, fit, rms, free_axial):
                return refill_hits(
                    indices, fit, rms, free_axial, geo[:, :2], d, cells, support
                )

            for name_w, ranks1, ranks2 in (
                ("old_network_refill", probabilities, ()),
                ("wide_geo", geometry, wide_geo),
                ("wide_network", probabilities, wide_p),
            ):
                ranked = {}
                for candidate, value in [*zip(hits, ranks1), *zip(wide_h, ranks2)]:
                    key = candidate[0]
                    ranked[key] = max(ranked.get(key, -np.inf), float(value))
                ranked = dict(
                    sorted(ranked.items(), key=lambda kv: (-kv[1], kv[0]))[:48]
                )
                choices = {key: (rank, None) for key, rank in ranked.items()}
                rr, _, _ = recover(
                    f,
                    geo,
                    d,
                    p,
                    q,
                    baseline,
                    proposer=lambda *_: (choices, len(choices)),
                    grow=expand,
                )
                sets[name_w] = additive(
                    baseline, [t for t in rr if passes_strict_confirmation(t)]
                )
                times[name_w] = perf_counter() - start
                start = perf_counter()
            road_choices = {tuple(h): (float(-j), None) for j, h in enumerate(road)}
            rr, _, _ = recover(
                f,
                geo,
                d,
                p,
                q,
                baseline,
                proposer=lambda *_: (road_choices, len(road_choices)),
                grow=expand,
            )
            sets["road"] = additive(
                baseline, [t for t in rr if passes_strict_confirmation(t)]
            )
            times["road"] = perf_counter() - start
        if three:
            start = perf_counter()
            triples, feature_4, geom_4 = generate(
                f, geo, d, p, q, free, wide=True, allow_four=True, limit=2200
            )
            with torch.inference_mode():
                prob_4 = (
                    head(
                        torch.from_numpy(
                            (feature_4 - artifact["mean"]) / artifact["std"]
                        )
                    )
                    .flatten()
                    .sigmoid()
                    .numpy()
                )
            support = matrix(np.maximum(p, 0.90 * q), f["pairs"], len(truth))

            def third(indices, fit, rms, free_axial):
                return grow_third(
                    indices, fit, rms, free_axial, geo[:, :2], d, cells, support
                )

            long = [
                j for j in np.argsort(-prob_4, kind="stable") if len(triples[j][0]) >= 5
            ][:16]
            short = [
                j for j in np.argsort(-geom_4, kind="stable") if len(triples[j][0]) == 4
            ][:8]
            choices = {
                triples[j][0]: (float(-rank), None)
                for rank, j in enumerate([*long[:8], *short, *long[8:]])
            }
            rr, _, _ = recover(
                f,
                geo,
                d,
                p,
                q,
                baseline,
                proposer=lambda *_: (choices, len(choices)),
                grow=third,
            )
            sets["third_fragment"] = additive(
                baseline, [t for t in rr if passes_strict_confirmation(t)]
            )
            times["third_fragment"] = perf_counter() - start
            coverage["third_candidates"] = len(choices)
            coverage["third_grown_verified"] = sum(
                sum(not stereo[i] for i in t["indices"])
                > len(t["original_axial_indices"])
                for t in rr
            )
        result[name] = dict(coverage=coverage, modes={})
        for mode, tracks in sets.items():
            found = matched_ids(tracks, truth, stereo, cells)
            result[name]["modes"][mode] = dict(
                counts=probe.seeds(tracks, truth, stereo, cells),
                ids=sorted(found),
                bridges=0,
                seconds=times[mode],
                recovered_low=len(found & low),
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refill", action="store_true")
    parser.add_argument("--coverage-study", action="store_true")
    parser.add_argument("--coverage-three", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    dataset = root / "joint_event_dataset_noise_20261203"
    training = root / "joint_training"
    original = training / "fragment_pair_head_20261204"
    out = training / "fragment_pair_head_refill_20261204" if args.refill else original
    if args.coverage_study:
        out = training / "fragment_pair_coverage_study_20261204"
    if args.coverage_three:
        out = training / "fragment_pair_coverage_third_20261204"
    out.mkdir(exist_ok=True)
    prior = json.loads(
        (training / "resume20_paired_evaluation_20261204" / "summary.json").read_text()
    )
    audit = json.loads(
        (training / "resume20_miss_audit_20261204" / "summary.json").read_text()
    )["tracks"]
    rng = np.random.default_rng(2026120498)
    datasets = {
        fold: JointEventDataset(dataset, fold)
        for fold in ("train", "validation", "test")
    }
    selection = {
        "train": sorted(
            map(int, rng.choice(datasets["train"].ids, 100, replace=False))
        ),
        "validation": sorted(
            map(int, rng.choice(datasets["validation"].ids, 40, replace=False))
        ),
        "test": sorted(
            int(e)
            for shard in range(10)
            for e in rng.choice(
                [i for i in prior["events"] if i // 1000 == shard], 8, replace=False
            )
        ),
    }
    if args.refill or args.coverage_study or args.coverage_three:
        frozen = json.loads((original / "contract.json").read_text())
        selection = {"test": frozen["events"]["test"]}
        if args.coverage_study or args.coverage_three:
            remaining = set(prior["events"]) - set(selection["test"])
            selection = {
                "test": sorted(
                    int(e)
                    for shard in range(10)
                    for e in rng.choice(
                        sorted(i for i in remaining if i // 1000 == shard),
                        8,
                        replace=False,
                    )
                )
            }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = [
        training / RUNS[k] / "best_interaction_network_joint_no_time.pth"
        for k in ("ordinary_after", "shared_after")
    ]
    manifest = dict(
        events=selection, weights=[sha(w) for w in paths], code=sha(Path(__file__))
    )
    contract = out / "contract.json"
    if contract.exists() and json.loads(contract.read_text()) != manifest:
        raise ValueError("Experiment contract changed")
    save_json(contract, manifest)
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), w, device)
        for w in paths
    ]
    join = {"42": "ordinary_after", "41": "shared_after"}
    artifact = (
        torch.load(
            original / "fragment_pair_head.pth", map_location="cpu", weights_only=False
        )
        if args.refill or args.coverage_study or args.coverage_three
        else None
    )
    prep = {}
    for fold, eids in selection.items():
        data = datasets[fold]
        inverse = {eid: i for i, eid in enumerate(data.ids)}
        pending = {}
        records = {}
        is_test = fold == "test"

        def drain():
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for work in done:
                eid = pending.pop(work)
                value = work.result()
                records[eid] = value
                if is_test:
                    save_json(out / f"event_{eid:05d}.json", value)
                else:
                    np.savez_compressed(out / f"{fold}_{eid:05d}.npz", **value)
                if len(records) % 10 == 0:
                    print(fold, len(records), flush=True)

        with ProcessPoolExecutor(
            max_workers=6, initializer=base.budget.make_worker
        ) as pool:
            for eid in eids:
                cached = out / (
                    f"event_{eid:05d}.json" if is_test else f"{fold}_{eid:05d}.npz"
                )
                if cached.exists():
                    if is_test:
                        records[eid] = json.loads(cached.read_text())
                    else:
                        with np.load(cached) as source:
                            records[eid] = dict(source)
                    continue
                g = data[inverse[eid]]
                c, s, t = (v.numpy() for v in (g.cell_id, g.stereo, g.truth))
                with np.load(data.root / "events" / f"event_{eid:05d}.npz") as raw:
                    d = raw["d"]
                edge = g.edge_index[:, : g.num_edges // 2].numpy()
                if not np.array_equal(
                    edge, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
                ):
                    raise ValueError("Expected mirrored graph")
                g = g.to(device)
                ps = [score(m, g, device) for m in models]
                params = (dict(pairs=edge, cells=c, stereo=s), data.geometry[c], d, t)
                if is_test:
                    causes = {
                        k: {
                            int(tid.split("/")[1]): r["reason"]
                            for tid, r in audit[v].items()
                            if tid.startswith(f"{eid}/")
                        }
                        for k, v in join.items()
                    }
                    job = pool.submit(
                        evaluate,
                        *params,
                        ps,
                        artifact,
                        causes,
                        args.refill,
                        args.coverage_study,
                        args.coverage_three,
                    )
                else:
                    job = pool.submit(preparation, *params, *ps, fold == "validation")
                pending[job] = eid
                if len(pending) >= 10:
                    drain()
            while pending:
                drain()
        if fold == "validation":
            coverage = sum(len(set(v["owners"]) - {-1}) for v in records.values())
            print("validation residual oracle tracks", coverage, flush=True)
            artifact = fit_head(
                list(prep["train"].values()), list(records.values()), out
            )
        prep[fold] = records
    report = {}
    for name in join:
        coverage = Counter()
        rows = {}
        for eid, event in prep["test"].items():
            old = json.loads(
                (
                    training / "resume20_paired_evaluation_20261204" / f"{eid}.json"
                ).read_text()
            )
            assert event[name]["modes"]["standard"]["ids"] == old[join[name]]["ids"]
            coverage.update(event[name]["coverage"])
            rows[eid] = event[name]["modes"]
        metrics = summarize(rows)
        for method in metrics:
            metrics[method]["recovered_low"] = sum(
                r[method]["recovered_low"] for r in rows.values()
            )
            metrics[method]["mean_seconds"] = float(
                np.mean([r[method]["seconds"] for r in rows.values()])
            )
        report[name] = dict(coverage=coverage, metrics=metrics)
    save_json(out / "summary.json", report)
    print("completed", flush=True)


if __name__ == "__main__":
    main()
