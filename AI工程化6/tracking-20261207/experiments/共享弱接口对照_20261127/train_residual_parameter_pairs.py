"""Train on residual axial fragments and evaluate geometry and learned rankings."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits, softplus

from audit_axial_superlayer_gaps import geometry_blocks
from train_fragment_pair_head import (
    generate,
    grow_third,
    labels,
    matrix,
    model as legacy_model,
)
from two_stage_core import fit_2d_circle
from validate_stereo_community_rescue import (
    RUNS,
    JointEventDataset,
    JointInteractionNetwork,
    base,
    matched_ids,
    protected,
    recover,
    save_json,
    score,
    sha,
    solve,
    stage,
    summarize,
)
from validate_shared_axial_bridges import additive
from train_weak_bridge_seed_selector import choose, extract_features, posterior
from validate_gap_false_control import fake_cause


def synthesize_gaps(f, truth, baseline, free, p, q):
    """Expose measured tracks while suppressing only their true cross-block AA edges."""
    a, b = f["pairs"]
    stereo = f["stereo"]
    blocks = f["blocks"]
    rng = np.random.default_rng(f["event"])
    eligible = []
    for i, t in enumerate(baseline):
        if not t["coarse_3d"]["seed_ready"]:
            continue
        axial = [j for j in t["indices"] if not stereo[j]]
        if not axial:
            continue
        owner, n = Counter(map(int, truth[axial])).most_common(1)[0]
        own = (truth == owner) & ~stereo
        sizes = sorted(Counter(blocks[own]).values(), reverse=True)
        if (
            owner < 0
            or n < 0.8 * len(axial)
            or len(sizes) < 2
            or sizes[1] < 2
            or not 6 <= sum(sizes) <= 18
        ):
            continue
        need = max(5, (sum(sizes) + 1) // 2)
        crossing = own[a] & own[b] & (blocks[a] != blocks[b])
        if sizes[0] >= need or not np.any(crossing & (p >= 0.575)):
            continue
        eligible.append((i, owner, crossing))
    if not eligible:
        return baseline, free, p, q, 0
    selected = {}
    p = p.copy()
    q = q.copy()
    for j in rng.permutation(len(eligible)):
        i, owner, crossing = eligible[j]
        if owner in selected:
            continue
        value = rng.uniform(0.21, 0.52, int(crossing.sum()))
        p[crossing] = np.minimum(p[crossing], value)
        q[crossing] = np.minimum(q[crossing], value)
        selected[owner] = i
        if len(selected) == 2:
            break
    retained = [t for i, t in enumerate(baseline) if i not in selected.values()]
    available = np.ones_like(free)
    for t in retained:
        if t["coarse_3d"]["seed_ready"]:
            available[t["indices"]] = False
    return retained, available, p, q, len(selected)


def sample_event(f, geo, d, truth, p, q, training, artifact=None, prior_row=None):
    baseline, free = protected(f, geo, d, p)
    augmented = (
        training and artifact is not None and artifact.get("augment_gaps", False)
    )
    if augmented:
        baseline, free, p, q, inj = synthesize_gaps(f, truth, baseline, free, p, q)
        if not inj:
            return np.empty((0, 22), np.float32), np.empty((0, 2), np.float32), 0
    pairs, stereo, cells, blocks = (
        f[k] for k in ("pairs", "stereo", "cells", "blocks")
    )
    candidates, x, geometry = generate(
        f, geo, d, p, q, free, limit=1400, wide=True, allow_four=True
    )
    adjacency = matrix(np.maximum(p, 0.90 * q), pairs, len(free))
    ss = np.flatnonzero(free & stereo)
    extra = []
    for _, a, b in candidates:
        inner, outer = sorted((int(np.median(blocks[a])), int(np.median(blocks[b]))))
        middle = ss[(blocks[ss] > inner) & (blocks[ss] < outer)]
        votes = np.minimum(
            adjacency[np.ix_(a, middle)].max(0), adjacency[np.ix_(b, middle)].max(0)
        )
        extra.append(
            (outer - inner, float(votes.max(initial=0)), int((votes >= 0.48).sum()))
        )
    x = np.column_stack((x, np.asarray(extra, np.float32).reshape(-1, 3)))
    complete = labels(candidates, truth, stereo)

    def grow(indices, fit, rms, mask):
        return grow_third(indices, fit, rms, mask, geo[:, :2], d, cells, adjacency)

    supervise_3d = (
        training and artifact is not None and artifact.get("supervise_3d", False)
    )
    if training and not supervise_3d:
        rng = np.random.default_rng(f["event"])
        owners = defaultdict(list)
        neg = []
        for j, (_, a, b) in enumerate(candidates):
            owner, n = Counter(map(int, truth[a])).most_common(1)[0]
            if (
                owner >= 0
                and n >= 0.8 * len(a)
                and (truth[b] == owner).sum() >= 0.8 * len(b)
            ):
                owners[owner].append(j)
            else:
                neg.append(j)
        picks, targets = [], []
        for t, indices in owners.items():
            need = max(5, (int(((truth == t) & ~stereo).sum()) + 1) // 2)
            indices = rng.permutation(indices)[:5]
            for j in indices:
                ids = list(candidates[j][0])
                ok = complete[j] >= 0
                if not ok:
                    fit = fit_2d_circle(*geo[ids, :2].T, d[ids])
                    if fit is not None and np.all(np.isfinite(fit)) and fit[2] > 0:
                        err = (
                            np.abs(
                                np.linalg.norm(geo[ids, :2] - fit[:2], axis=1) - fit[2]
                            )
                            - d[ids]
                        )
                        rms = float(np.sqrt(np.mean(err**2)))
                        if rms <= 1.4 and np.max(np.abs(err)) <= 3.0:
                            grown, _, _ = grow(ids, fit, rms, free & ~stereo)
                            ok = (truth[grown] == t).sum() >= max(
                                need, 0.8 * len(grown)
                            )
                picks.append(j)
                targets.append((True, bool(ok)))
        neg = np.asarray(neg, dtype=int)
        hard = neg[np.argsort(-geometry[neg], kind="stable")[:20]]
        choices = np.unique(
            np.r_[hard, rng.permutation(neg)[: max(24, 3 * len(picks))]]
        )
        picks.extend(choices.tolist())
        targets.extend([(False, False)] * len(choices))
        return (
            x[picks],
            np.asarray(targets, dtype=np.float32).reshape(-1, 2),
            len(owners),
        )

    head = network()
    head.load_state_dict(artifact["weights"])
    head.eval()
    legacy = legacy_model()
    legacy.load_state_dict(artifact["legacy"]["weights"])
    legacy.eval()
    with torch.inference_mode():
        same, finish = (
            head(torch.from_numpy((x - artifact["mean"]) / artifact["std"]))
            .sigmoid()
            .numpy()
            .T
        )
        old_rank = (
            legacy(
                torch.from_numpy(
                    (x[:, :19] - artifact["legacy"]["mean"]) / artifact["legacy"]["std"]
                )
            )
            .flatten()
            .numpy()
        )
    old = matched_ids(baseline, truth, stereo, cells)
    _, found2d = base.probe.score_tracks(
        baseline, truth, stereo, base.probe.DEFAULT_CONFIG
    )
    low = {
        int(t)
        for t in np.unique(truth[~stereo])
        if t >= 0
        and t not in old
        and len(np.unique(cells[(truth == t) & stereo])) >= 2
        and stage(t, f, truth, p, found2d) == "scoring_break"
    }
    report = {}
    second = matrix(np.where(free[pairs].all(0), q, 0), pairs, len(free))

    def confirm(probe, joint, geo, d, cells, pairs, masked):
        return solve(probe, joint, geo, d, cells, pairs, masked, second, use_votes=True)

    if supervise_3d:
        learned_rank = same * (0.35 + 0.65 * finish)
        order = list(
            dict.fromkeys(
                [
                    *np.argsort(-learned_rank, kind="stable")[:12],
                    *np.argsort(-old_rank, kind="stable")[:10],
                    *np.argsort(-geometry, kind="stable")[:10],
                ]
            )
        )
        roads = {candidates[j][0]: (float(-i), None) for i, j in enumerate(order)}
        tracks, _, _ = recover(
            f,
            geo,
            d,
            p,
            q,
            baseline,
            proposer=lambda *_: (roads, len(roads)),
            fit_budget=len(roads),
            grow=grow,
            stereo_solver=confirm,
            suppress_overlap=False,
        )
        confirmed = {}
        for t in tracks:
            if (
                len(t["confirmed_stereo_indices"]) < 3
                or t["rms"] > 0.95
                or sum(not stereo[i] for i in t["indices"]) < 5
            ):
                continue
            owners = matched_ids([t], truth, stereo, cells) - old
            if owners:
                confirmed[tuple(sorted(t["original_axial_indices"]))] = next(
                    iter(owners)
                )
        y = np.zeros((len(order), 2), np.float32)
        selected = []
        repetitions = Counter()
        actual_owners = set()
        for i, j in enumerate(order):
            hit, a, b = candidates[j]
            most, n = Counter(map(int, truth[a])).most_common(1)[0]
            y[i, 1] = (
                most >= 0
                and n >= 0.8 * len(a)
                and np.count_nonzero(truth[b] == most) >= 0.8 * len(b)
            )
            if hit in confirmed:
                owner = confirmed[hit]
                if augmented and repetitions[owner] >= 3:
                    continue
                repetitions[owner] += 1
                y[i, 0] = 1
                actual_owners.add(owner)
            selected.append(i)
        return (
            x[np.asarray(order, dtype=int)[selected]],
            y[selected],
            len(actual_owners),
        )

    ranking = (
        ("geometry", geometry),
        ("legacy", old_rank),
        (
            "network",
            same if artifact.get("event_ranked") else same * (0.35 + 0.65 * finish),
        ),
    )
    if prior_row is not None:
        ranking = ranking[1:]
    cards = {}
    trace_report = {}
    if "event_ranker" in artifact:
        alternate_head = network()
        alternate = artifact["event_ranker"]
        alternate_head.load_state_dict(alternate["weights"])
        alternate_head.eval()
        with torch.inference_mode():
            rank = alternate_head(
                torch.from_numpy((x - alternate["mean"]) / alternate["std"])
            )[:, 0].numpy()
        original_rank = same * (0.35 + 0.65 * finish)
        first = np.argsort(-original_rank, kind="stable")
        second_order = np.argsort(-rank, kind="stable")
        hybrid = list(dict.fromkeys([*first[:16], *second_order[:8], *first[16:]]))[:24]
        hybrid_rank = np.full(len(x), -np.inf)
        hybrid_rank[hybrid] = np.arange(len(hybrid), 0, -1)
        ranking = (
            ("network", original_rank),
            ("event_ranked", rank),
            ("hybrid", hybrid_rank),
        )
    if "unweighted_head" in artifact:
        previous = artifact["unweighted_head"]
        comparison = network()
        comparison.load_state_dict(previous["weights"])
        comparison.eval()
        with torch.inference_mode():
            previous_scores = comparison(
                torch.from_numpy((x - previous["mean"]) / previous["std"])
            )[:, 0].numpy()
        ranking = (ranking[-1], ("unweighted", previous_scores))
    for name, ranks in ranking:
        order = np.argsort(-ranks, kind="stable")[:24]
        roads = {candidates[j][0]: (float(ranks[j]), None) for j in order}
        trace = [] if "event_ranker" in artifact else None
        # Include four-hit hypotheses before refill through the existing grow function.
        tracks, _, _ = recover(
            f,
            geo,
            d,
            p,
            q,
            baseline,
            proposer=lambda *_: (roads, len(roads)),
            fit_budget=24,
            grow=grow,
            stereo_solver=confirm,
            suppress_overlap=False,
            trace=trace,
        )
        tracks = [
            t
            for t in tracks
            if len(t["confirmed_stereo_indices"]) >= 3
            and len(t["original_axial_indices"]) >= 4
            and sum(not stereo[i] for i in t["indices"]) >= 5
            and t["rms"] <= 0.95
        ]
        if trace is not None:
            verified_ids = matched_ids(tracks, truth, stereo, cells)
            trace_report[name] = {}
            for owner in sorted(low):

                def pure(indices):
                    return len(indices) >= 4 and np.count_nonzero(
                        truth[list(indices)] == owner
                    ) >= 0.8 * len(indices)

                fitting = [
                    r
                    for r in trace
                    if pure(r["nominated"]) or pure(r.get("fitted", []))
                ]
                trace_report[name][owner] = dict(
                    raw=int(sum(pure(h[0]) for h in candidates)),
                    top24=sum(pure(h) for h in roads),
                    fitted=sum(pure(r.get("fitted", [])) for r in fitting),
                    stages=Counter(r["stage"] for r in fitting),
                    verified=owner in verified_ids,
                )
        if prior_row is not None:
            observed = matrix(p, pairs, len(free))
            alternate = matrix(q, pairs, len(free))
            seen = {tuple(t["indices"]) for t in prior_row["candidates"]}
            cards[name] = []
            for t in tracks:
                hits = tuple(sorted(map(int, t["indices"])))
                if hits in seen:
                    continue
                seen.add(hits)
                owners = matched_ids([t], truth, stereo, cells)
                cards[name].append(
                    dict(
                        indices=hits,
                        owner=next(iter(owners), -1),
                        cause=fake_cause(t, truth, stereo, cells),
                        feature=extract_features(
                            t, geo, d, free, stereo, observed, alternate
                        ),
                    )
                )
            continue
        out = additive(baseline, tracks)
        report[name] = result(out, truth, stereo, cells, low)
        report[name]["top24"] = len(set(complete[order]) & low)
    if prior_row is not None:
        if set(prior_row["old"]) != old or set(prior_row["low"]) != low:
            raise ValueError("Previous tracking reference drifted")
        if trace_report:
            cards["_trace"] = trace_report
        return cards
    report = dict(standard=result(baseline, truth, stereo, cells, low), **report)
    return dict(
        modes=report, targets=len(low), coverage=len(low & set(complete)), pairs=len(x)
    )


def result(tracks, truth, stereo, cells, low):
    ids = matched_ids(tracks, truth, stereo, cells)
    return dict(
        counts=base.probe.seeds(tracks, truth, stereo, cells),
        ids=sorted(ids),
        bridges=0,
        recovered_low=len(ids & low),
    )


def network():
    return nn.Sequential(
        nn.Linear(22, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2)
    )


def train_head(folds, seed_supervised=False, sample_weights=None):
    tx, ty = (
        np.concatenate(z)
        for z in zip(*(value[:2] for value in folds["train"].values()))
    )
    vx, vy = (
        np.concatenate(z)
        for z in zip(*(value[:2] for value in folds["validation"].values()))
    )
    if sample_weights is None:
        sample_weights = np.ones(len(tx), np.float32)
    mean = np.average(tx, axis=0, weights=sample_weights)
    std = np.maximum(
        np.sqrt(np.average((tx - mean) ** 2, axis=0, weights=sample_weights)), 1e-3
    )
    x, y, xx, yy = map(torch.from_numpy, ((tx - mean) / std, ty, (vx - mean) / std, vy))
    torch.manual_seed(20261206)
    head = network()
    opt = torch.optim.AdamW(head.parameters(), lr=0.002)
    w = torch.from_numpy(sample_weights)
    rate = (y * w[:, None]).sum(0) / w.sum()
    weight = torch.clamp((1 - rate) / rate.clamp(min=0.001), 1, 20)
    history = []
    seed_history = []
    best = None
    for epoch in range(25):
        for ix in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss = binary_cross_entropy_with_logits(
                head(x[ix]), y[ix], pos_weight=weight, reduction="none"
            ).mean(1)
            loss = (loss * w[ix]).sum() / w[ix].sum()
            loss.backward()
            opt.step()
        with torch.inference_mode():
            val = float(
                binary_cross_entropy_with_logits(head(xx), yy, pos_weight=weight)
            )
        history.append(val)
        qualifying_events = 0
        if seed_supervised:
            with torch.inference_mode():
                for features, target, _ in folds["validation"].values():
                    scores = head(torch.from_numpy((features - mean) / std))[
                        :, 0
                    ].numpy()
                    top = np.argsort(-scores, kind="stable")[:6]
                    qualifying_events += int(target[top, 0].any())
            seed_history.append(qualifying_events)
        criterion = (-qualifying_events, val)
        if best is None or criterion < best[0]:
            best = (
                criterion,
                epoch + 1,
                {k: v.detach().clone() for k, v in head.state_dict().items()},
            )
    return dict(
        weights=best[2],
        mean=mean,
        std=std,
        epoch=best[1],
        validation_loss=history,
        validation_seed_events_top6=seed_history,
    )


def fit_gap_matched(natural, augmented):
    folds = {}
    for split in ("train", "validation"):
        rows = {}
        for path in sorted(natural.glob(f"{split}_*.npz")):
            with np.load(path) as f:
                rows[path.name] = f["x"], f["y"], int(f["tracks"])
        folds[split] = rows
    boundaries = [45, 65, 85, 105, 130]
    gap_bin = lambda x: np.digitize(x[:, 2], boundaries)
    x = np.concatenate([f for f, _, _ in folds["train"].values()])
    y = np.concatenate([f for _, f, _ in folds["train"].values()])
    extra = []
    for name in folds["train"]:
        with np.load(augmented / name) as f:
            extra.append((f["x"], f["y"], int(f["tracks"])))
    additional = np.concatenate([f for f, _, _ in extra])
    labels = np.concatenate([f for _, f, _ in extra])
    weights = np.ones(len(additional), np.float32)
    distribution = {}
    a, b = gap_bin(x), gap_bin(additional)
    for kind in (0, 1):
        nat = y[:, 0] == kind
        synth = labels[:, 0] == kind
        wanted = np.bincount(a[nat], minlength=6)
        present = np.bincount(b[synth], minlength=6)
        if np.any((wanted > 0) & (present == 0)):
            raise ValueError(
                "Gap distribution cannot be matched for a missing class bin"
            )
        adjusted = np.divide(wanted, wanted.sum()) * present.sum()
        weights[synth] = adjusted[b[synth]] / present[b[synth]]
        distribution[kind] = dict(
            natural=wanted.tolist(),
            original=present.tolist(),
            weighted=adjusted.tolist(),
        )
    folds["train"] = dict(
        natural=(x, y, sum(r[2] for r in folds["train"].values())),
        augmented=(additional, labels, sum(r[2] for r in extra)),
    )
    artifact = train_head(
        folds,
        seed_supervised=True,
        sample_weights=np.r_[np.ones(len(x), np.float32), weights],
    )
    artifact["event_ranked"] = True
    return artifact, dict(
        bins_mm=boundaries,
        distribution=distribution,
        weight_min=float(weights.min()),
        weight_max=float(weights.max()),
    )


def fit_event_ranker(dataset):
    train = []
    validation = []
    for fold, output in (("train", train), ("validation", validation)):
        for path in sorted(dataset.glob(f"{fold}_*.npz")):
            with np.load(path) as z:
                output.append((z["x"], z["y"]))
    x = np.concatenate([f for f, _ in train])
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1e-3)
    torch.manual_seed(20261207)
    head = network()
    opt = torch.optim.AdamW(head.parameters(), lr=0.0015, weight_decay=0.01)
    examples = []
    geometry_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 19, 20, 21]
    for x, y in train:
        pos = np.flatnonzero(y[:, 0])
        neg = np.flatnonzero(y[:, 0] == 0)
        if not len(pos) or not len(neg):
            continue
        z = (x - mean) / std
        delta = (
            z[pos][:, geometry_cols][:, None, :] - z[neg][:, geometry_cols][None, :, :]
        )
        nearest = np.argsort(np.mean(delta**2, axis=2), axis=1, kind="stable")[:, :6]
        i = np.repeat(pos, nearest.shape[1])
        j = neg[nearest.flatten()]
        cross_weak = (x[i, 19] > 0) & (x[i, 11] < 0.575)
        weights = (1.0 + y[i, 1]) * (1.0 + cross_weak)
        eligible = np.flatnonzero((y[:, 0] > 0) & (y[:, 1] == 0))
        complete = np.flatnonzero(y[:, 1] > 0)
        if len(eligible) and len(complete):
            i = np.r_[i, np.repeat(complete, len(eligible))]
            j = np.r_[j, np.tile(eligible, len(complete))]
            weights = np.r_[weights, np.full(len(eligible) * len(complete), 0.75)]
        examples.append(
            (
                torch.from_numpy(z),
                torch.from_numpy(y),
                i,
                j,
                torch.from_numpy(weights.astype(np.float32)),
            )
        )
    if not examples:
        raise ValueError("No within-event ranking examples")
    history = []
    best = None
    for epoch in range(25):
        head.train()
        batches = torch.randperm(len(examples)).split(8)
        for batch in batches:
            loss = []
            for item in batch:
                z, y, i, j, w = examples[item]
                z = z.clone()
                z[torch.rand(len(z)) < 0.35, 11:15] = 0
                logits = head(z)
                rank = softplus(logits[j, 0] - logits[i, 0])
                aux = binary_cross_entropy_with_logits(
                    logits[:, 1], y[:, 1], pos_weight=torch.tensor(4.0)
                )
                loss.append((rank * w).sum() / w.sum() + 0.25 * aux)
            opt.zero_grad()
            torch.stack(loss).mean().backward()
            opt.step()
        head.eval()
        hits = Counter()
        with torch.inference_mode():
            for x, y in validation:
                score = head(torch.from_numpy((x - mean) / std))[:, 0].numpy()
                top = np.argsort(-score, kind="stable")[:6]
                weak = (x[top, 19] > 0) & (x[top, 11] < 0.575) & (y[top, 0] > 0)
                hits.update(
                    complete_events=int(y[top, 1].any()),
                    weak_cross_events=int(weak.any()),
                    complete=int(y[top, 1].sum()),
                )
        history.append(dict(epoch=epoch + 1, **hits))
        utility = (
            hits["complete_events"] + hits["weak_cross_events"],
            hits["complete_events"],
            hits["complete"],
        )
        if best is None or utility > best[0]:
            best = (
                utility,
                epoch + 1,
                {k: v.detach().clone() for k, v in head.state_dict().items()},
            )
    return dict(
        weights=best[2],
        mean=mean,
        std=std,
        epoch=best[1],
        event_ranked=True,
        history=history,
        training_events=len(examples),
    )


def integrated_report(rows, source, packet, original_events, source_cut=None):
    verdict = {}
    changes = {}
    for e, cards in rows.items():
        reference = json.loads((source / f"test_event_{e}.json").read_text())
        old_n = len(reference["candidates"])
        result = {}
        modes = [
            ("standard", []),
            *((name, value) for name, value in cards.items() if name != "_trace"),
        ]
        if source_cut is not None:
            modes.append(("network_strict", cards["network"]))
        for mode, additions in modes:
            row = dict(reference, candidates=reference["candidates"] + additions)
            scores = posterior(row, packet)
            order = sorted(
                range(len(scores)),
                key=lambda i: (
                    0 if i < row["old_n"] else 1 if i < old_n else 2,
                    -scores[i],
                ),
            )
            allowed = scores >= packet["guarded"]
            if mode == "network_strict":
                allowed[old_n:] &= scores[old_n:] >= source_cut
            result[mode] = choose(row, order, allowed)
        verdict[e] = result
        changes[e] = {
            mode: dict(
                gained=sorted(set(report["ids"]) - set(result["standard"]["ids"])),
                low=sorted(
                    set(report["low_found"]) - set(result["standard"]["low_found"])
                ),
                fake_delta=report["counts"]["fake_candidates"]
                - result["standard"]["counts"]["fake_candidates"],
            )
            for mode, report in result.items()
            if mode != "standard"
        }
        if any(
            not set(result["standard"]["ids"]) <= set(r["ids"]) for r in result.values()
        ):
            raise ValueError("Supplement displaced existing matched tracks")
    reports = {}
    for subset, selection in [
        ("all", verdict),
        ("existing_test", {e: r for e, r in verdict.items() if e in original_events}),
        (
            "new_to_pair_model",
            {e: r for e, r in verdict.items() if e not in original_events},
        ),
    ]:
        if not selection:
            continue
        reports[subset] = summarize(selection)
        for mode, report in reports[subset].items():
            report["recovered_low"] = sum(
                len(r[mode]["low_found"]) for r in selection.values()
            )
    traces = {e: r["_trace"] for e, r in rows.items() if "_trace" in r}
    return dict(results=reports, changes=changes, traces=traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--integrate", action="store_true")
    mode.add_argument("--replicate-integration", action="store_true")
    mode.add_argument("--ranked-integration", action="store_true")
    mode.add_argument("--hybrid-integration", action="store_true")
    mode.add_argument("--seed-supervised", action="store_true")
    mode.add_argument("--augment-seeds", action="store_true")
    mode.add_argument("--gap-matched", action="store_true")
    args = parser.parse_args()
    seed_supervised = args.seed_supervised or args.augment_seeds
    replicate = (
        args.replicate_integration
        or args.ranked_integration
        or args.hybrid_integration
        or seed_supervised
    )
    integrate = args.integrate or replicate or args.gap_matched
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    original = training / "residual_parameter_pair_20261206"
    source = training / (
        "weak_bridge_single_fragment_20261205"
        if replicate
        else "weak_bridge_single_fragment_fresh_20261206"
    )
    reference = source / (
        "candidate_priority_comparison.json" if replicate else "summary.json"
    )
    out = training / (
        "residual_parameter_hybrid_trace"
        if args.hybrid_integration
        else (
            "residual_parameter_event_ranked"
            if args.ranked_integration
            else (
                "residual_parameter_pair_replication"
                if replicate
                else (
                    "residual_parameter_pair_integrated"
                    if args.integrate
                    else (
                        "residual_parameter_pair_smoke"
                        if args.smoke
                        else "residual_parameter_pair_20261206"
                    )
                )
            )
        )
    )
    if args.seed_supervised:
        out = training / "residual_parameter_seed_supervised"
    if args.augment_seeds:
        out = training / "residual_parameter_augmented_seeds"
        natural = training / "residual_parameter_seed_supervised"
    if args.gap_matched:
        out = training / "residual_parameter_gap_matched"
        natural = training / "residual_parameter_seed_supervised"
        augmented = training / "residual_parameter_augmented_seeds"
    out.mkdir(exist_ok=True)
    ds = {
        k: JointEventDataset(root / "joint_event_dataset_noise_20261203", k)
        for k in ("train", "validation", "test")
    }
    rng = np.random.default_rng(20261206)
    unused = json.loads((source / "contract.json").read_text())["events"]
    events = (
        {"test": unused}
        if integrate
        else {
            k: sorted(map(int, rng.choice(values, n, replace=False)))
            for k, values, n in (
                ("train", ds["train"].ids, 30 if args.smoke else 320),
                ("validation", ds["validation"].ids, 15 if args.smoke else 100),
                ("test", unused, 15 if args.smoke else 160),
            )
        }
    )
    if not integrate and any(
        set(events[a]) & set(events[b])
        for a, b in (("train", "test"), ("validation", "test"), ("train", "validation"))
    ):
        raise ValueError("Event splits overlap")
    weights = [
        training / RUNS[k] / "best_interaction_network_joint_no_time.pth"
        for k in ("shared_after", "ordinary_after")
    ]
    legacy_path = training / "fragment_pair_head_20261204" / "fragment_pair_head.pth"
    artifact = None
    if integrate:
        trained = json.loads((original / "contract.json").read_text())
        base_contract = json.loads((source / "contract.json").read_text())
        whole = (
            training
            / "weak_bridge_seed_selector_20261205"
            / "whole_seed_acceptance.npz"
        )
        if (
            trained["weights"] != [sha(w) for w in weights]
            or trained["legacy"] != sha(legacy_path)
            or base_contract["weights"] != trained["weights"]
            or base_contract["selector"] != sha(whole)
        ):
            raise ValueError("Integrated comparison requires frozen model artifacts")
        events = {"test": unused}
        if seed_supervised:
            events = dict(
                train=sorted(
                    map(int, rng.choice(trained["events"]["train"], 180, replace=False))
                ),
                validation=sorted(
                    map(
                        int,
                        rng.choice(trained["events"]["validation"], 65, replace=False),
                    )
                ),
                test=unused,
            )
        else:
            ds = {"test": ds["test"]}
        if replicate:
            prior_events = json.loads(
                (
                    training / "residual_parameter_pair_integrated" / "contract.json"
                ).read_text()
            )["events"]["test"]
            if set(unused) & set(prior_events):
                raise ValueError("Replication and prior integration overlap")
        if set(unused) & (
            set(trained["events"]["train"]) | set(trained["events"]["validation"])
        ):
            raise ValueError("Pair head training and evaluation overlap")
        head_path = original / "pair_head.pth"
        if args.gap_matched:
            aug_contract = json.loads((augmented / "contract.json").read_text())
            nat_contract = json.loads((natural / "contract.json").read_text())
            if (
                set(unused) & set(aug_contract["events"]["test"])
                or aug_contract["events"] != nat_contract["events"]
            ):
                raise ValueError(
                    "Gap-matched comparison requires separate test events and the original training folds"
                )
            head_path = out / "gap_matched_head.pth"
            if not head_path.exists():
                matched, data = fit_gap_matched(natural, augmented)
                torch.save(matched, head_path)
                save_json(
                    out / "training.json",
                    dict(
                        **data,
                        epoch=matched["epoch"],
                        validation_seed_events_top6=matched[
                            "validation_seed_events_top6"
                        ],
                    ),
                )
                print("trained gap-matched head", matched["epoch"], flush=True)
        if args.ranked_integration:
            head_path = out / "event_ranked_head.pth"
            if not head_path.exists():
                ranked = fit_event_ranker(original)
                torch.save(ranked, head_path)
                save_json(
                    out / "training.json",
                    dict(
                        epoch=ranked["epoch"],
                        history=ranked["history"],
                        training_events=ranked["training_events"],
                    ),
                )
                print("event ranker trained", ranked["epoch"], flush=True)
        artifact = torch.load(head_path, map_location="cpu", weights_only=False)
        if args.gap_matched:
            unweighted_path = augmented / "pair_head.pth"
            artifact["unweighted_head"] = torch.load(
                unweighted_path, map_location="cpu", weights_only=False
            )
        if seed_supervised:
            artifact["supervise_3d"] = True
        if args.augment_seeds:
            artifact["augment_gaps"] = True
        if args.hybrid_integration:
            ranker_path = (
                training / "residual_parameter_event_ranked" / "event_ranked_head.pth"
            )
            artifact["event_ranker"] = torch.load(
                ranker_path, map_location="cpu", weights_only=False
            )
        artifact["legacy"] = torch.load(
            legacy_path, map_location="cpu", weights_only=False
        )
    contract = dict(
        events=events,
        weights=[sha(w) for w in weights],
        legacy=sha(legacy_path),
        code=sha(Path(__file__)),
    )
    if integrate:
        contract.update(
            head=sha(head_path),
            selector=sha(whole),
            prior=sha(reference),
        )
        if args.hybrid_integration:
            contract["event_ranker"] = sha(ranker_path)
        if args.gap_matched:
            contract["unweighted_head"] = sha(unweighted_path)
            contract["training_data"] = sha(out / "training.json")
        if args.replicate_integration:
            contract.update(
                source_cut=0.25,
                source_cut_pilot=sha(
                    training / "residual_parameter_pair_integrated" / "summary.json"
                ),
            )
        if args.augment_seeds:
            natural_contract = json.loads((natural / "contract.json").read_text())
            if (
                natural_contract["events"] != events
                or natural_contract["weights"] != contract["weights"]
            ):
                raise ValueError(
                    "Natural and augmented data require the same partitions and edge weights"
                )
            contract["natural"] = sha(natural / "contract.json")
    path = out / "contract.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Different experiment contract")
    save_json(path, contract)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), w, device)
        for w in weights
    ]
    _, block = geometry_blocks(ds["test"].geometry)
    folds = {}
    for fold, data in ds.items():
        index = {e: i for i, e in enumerate(data.ids)}
        rows = {}
        pending = {}
        test = fold == "test"

        def drain():
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in done:
                e = pending.pop(job)
                value = job.result()
                rows[e] = value
                if test:
                    save_json(out / f"test_{e}.json", value)
                else:
                    np.savez_compressed(
                        out / f"{fold}_{e}.npz", x=value[0], y=value[1], tracks=value[2]
                    )
                if len(rows) % 20 == 0:
                    print(fold, len(rows), flush=True)

        with ProcessPoolExecutor(
            max_workers=6, initializer=base.budget.make_worker
        ) as pool:
            for e in events[fold]:
                cache = out / (f"test_{e}.json" if test else f"{fold}_{e}.npz")
                if args.augment_seeds and fold == "validation":
                    cache = natural / f"validation_{e}.npz"
                if cache.exists():
                    if test:
                        rows[e] = json.loads(cache.read_text())
                    else:
                        with np.load(cache) as z:
                            rows[e] = (z["x"], z["y"], int(z["tracks"]))
                    continue
                g = data[index[e]]
                c, s, t = (v.numpy() for v in (g.cell_id, g.stereo, g.truth))
                pairs = g.edge_index[:, : g.num_edges // 2].numpy()
                if not np.array_equal(
                    pairs, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
                ):
                    raise ValueError("Unexpected candidate ordering")
                with np.load(data.root / "events" / f"event_{e:05d}.npz") as raw:
                    d = raw["d"]
                g = g.to(device)
                p, q = [score(m, g, device) for m in models]
                prior_row = (
                    json.loads((source / f"test_event_{e}.json").read_text())
                    if integrate and test
                    else None
                )
                pending[
                    pool.submit(
                        sample_event,
                        dict(pairs=pairs, stereo=s, cells=c, blocks=block[c], event=e),
                        data.geometry[c],
                        d,
                        t,
                        p,
                        q,
                        not test,
                        artifact,
                        prior_row,
                    )
                ] = e
                if len(pending) >= 10:
                    drain()
            while pending:
                drain()
        folds[fold] = {e: rows[e] for e in events[fold]}
        if fold == "validation":
            if args.augment_seeds:
                augmented_counts = dict(
                    events=sum(bool(len(y)) for _, y, _ in folds["train"].values()),
                    candidates=sum(len(y) for _, y, _ in folds["train"].values()),
                    positives=sum(
                        int(y[:, 0].sum()) for _, y, _ in folds["train"].values()
                    ),
                    tracks=sum(n for _, _, n in folds["train"].values()),
                )
                for e, (x, y, n) in folds["train"].items():
                    with np.load(natural / f"train_{e}.npz") as z:
                        folds["train"][e] = (
                            np.concatenate((z["x"], x)),
                            np.concatenate((z["y"], y)),
                            int(z["tracks"]) + n,
                        )
            artifact = train_head(folds, seed_supervised)
            if seed_supervised:
                artifact["event_ranked"] = True
                if any(
                    sum(int(y[:, 0].sum()) for _, y, _ in folds[k].values()) == 0
                    for k in ("train", "validation")
                ):
                    raise ValueError("No confirmed 3D positives in one split")
            torch.save(artifact, out / "pair_head.pth")
            artifact["legacy"] = torch.load(
                legacy_path, map_location="cpu", weights_only=False
            )
            print("trained", artifact["epoch"], flush=True)
    test = folds["test"]
    if integrate:
        with np.load(whole) as w:
            report = integrated_report(
                test,
                source,
                dict(w),
                set(trained["events"]["test"]),
                contract.get("source_cut"),
            )
        baseline = report["results"]["all"]["standard"]["counts"]
        expected = json.loads(reference.read_text())["results"][
            "old_first_guarded" if replicate else "preserved_guarded"
        ]["counts"]
        counted = (
            "truth_tracks",
            "output_candidates",
            "matched_tracks",
            "fake_candidates",
            "clone_candidates",
        )
        if any(baseline.get(k, 0) != expected.get(k, 0) for k in counted):
            raise ValueError("Integrated reference does not match previous pipeline")
        if seed_supervised:
            report["training"] = {
                k: dict(
                    events=len(folds[k]),
                    candidates=sum(len(y) for _, y, _ in folds[k].values()),
                    confirmed_positive=sum(
                        int(y[:, 0].sum()) for _, y, _ in folds[k].values()
                    ),
                    confirmed_tracks=sum(
                        len_tracks for _, _, len_tracks in folds[k].values()
                    ),
                )
                for k in ("train", "validation")
            }
            report["selected_epoch"] = artifact["epoch"]
            report["validation_seed_events_top6"] = artifact[
                "validation_seed_events_top6"
            ]
            report["supervised_head"] = sha(out / "pair_head.pth")
        if args.augment_seeds:
            report["augmentation"] = augmented_counts
        save_json(out / "summary.json", dict(**contract, **report))
        print("completed", len(test), flush=True)
        return
    results = summarize({e: r["modes"] for e, r in test.items()})
    for mode, r in results.items():
        r["recovered_low"] = sum(
            e["modes"][mode]["recovered_low"] for e in test.values()
        )
        r["top24"] = sum(e["modes"][mode].get("top24", 0) for e in test.values())
    counts = {
        k: dict(
            pairs=sum(len(v[0]) for v in folds[k].values()),
            tracks=sum(v[2] for v in folds[k].values()),
            positives=np.concatenate([v[1] for v in folds[k].values()])
            .sum(0)
            .astype(int)
            .tolist(),
        )
        for k in ("train", "validation")
    }
    save_json(
        out / "summary.json",
        dict(
            **contract,
            counts=counts,
            epoch=artifact["epoch"],
            validation_loss=artifact["validation_loss"],
            targets=sum(v["targets"] for v in test.values()),
            strict_pair_coverage=sum(v["coverage"] for v in test.values()),
            results=results,
        ),
    )
    print("completed", len(test), flush=True)


if __name__ == "__main__":
    main()
