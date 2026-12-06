"""Supervise whole-seed acceptance for weak-AA-bridge rescue candidates."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from validate_stereo_community_rescue import (
    RUNS,
    JointEventDataset,
    JointInteractionNetwork,
    base,
    event_features,
    matrix,
    matched_ids,
    protected,
    propose_arcs,
    recover,
    refill_hits,
    save_json,
    score,
    sha,
    solve,
    spread_anchors,
    stage,
    summarize,
)
from validate_fragment_gap_ca import passes_strict_confirmation
from validate_gap_false_control import fake_cause
from stereo_seeded_axial_votes import bank_roads
from axial_fragment_pair_votes import fragment_pair_roads


def extract_features(track, geo, d, free, stereo, observed, other):
    a = np.array([i for i in track["indices"] if not stereo[i]], dtype=int)
    s = np.array(track["confirmed_stereo_indices"], dtype=int)
    fit = track["fit"]
    center = np.asarray(fit[:2])
    radial = geo[:, :2] - center
    phase = np.mod(np.arctan2(radial[:, 1], radial[:, 0]), 2 * np.pi)
    order = a[np.argsort(phase[a], kind="stable")]
    gap = np.diff(np.r_[phase[order], phase[order[0]] + 2 * np.pi])
    start = int(gap.argmax()) + 1
    order = np.roll(order, -start)
    step = np.roll(gap, -start)[:-1] * fit[2]
    tube = np.abs(np.abs(np.linalg.norm(radial, axis=1) - fit[2]) - d) <= 1.8
    rest = free & ~stereo & tube & ~np.isin(np.arange(len(free)), a)
    if rest.any():
        close = np.sort(observed[np.ix_(rest, s)], axis=1)[:, -2:].mean(1)
        cross = observed[np.ix_(rest, a)].max(1)
        unexplained = int(((close >= 0.48) | (cross >= 0.62)).sum())
    else:
        unexplained = 0
    edges = observed[order[:-1], order[1:]]
    alternate_edges = other[order[:-1], order[1:]]
    a_s = np.sort(observed[np.ix_(a, s)], axis=1)[:, -2:].mean(1)
    s_a = np.sort(observed[np.ix_(s, a)], axis=1)[:, -2:].mean(1)
    s_q = np.sort(other[np.ix_(s, a)], axis=1)[:, -2:].mean(1)
    r, c = np.triu_indices(len(s), 1)
    ss = observed[s[r], s[c]]
    hypothesis = track["coarse_3d"]["hypotheses"][0]
    window = (2 * np.pi - gap.max()) * fit[2]
    return [
        len(a),
        len(s),
        len(np.unique(np.round(np.linalg.norm(geo[a, :2], axis=1), 2))),
        len(np.unique(np.round(np.linalg.norm(geo[s, :2], axis=1), 2))),
        float(track["rms"]),
        float(np.log1p(fit[2])),
        float(window),
        float(step.max(initial=0)),
        float(step.mean()),
        float(abs(hypothesis["pitch"]) / max(1, fit[2])),
        float(edges.mean()),
        float(np.quantile(edges, 0.25)),
        float(alternate_edges.mean()),
        float(a_s.mean()),
        float(np.quantile(a_s, 0.25)),
        float(s_a.mean()),
        float(s_q.mean()),
        float(ss.mean()),
        float(np.mean(ss >= 0.72)),
        float(unexplained),
        float(unexplained / max(1, len(a))),
        float(bool(track.get("community_confirmed"))),
    ]


def prepare(
    f,
    geo,
    d,
    truth,
    p,
    q,
    annotate_low,
    wide_search=False,
    use_bank=False,
    use_pairs=False,
):
    probe = base.probe
    pairs, stereo, cells = (f[k] for k in ("pairs", "stereo", "cells"))
    baseline, free = protected(f, geo, d, p)
    old = matched_ids(baseline, truth, stereo, cells)
    low = set()
    if annotate_low:
        _, found2d = probe.score_tracks(baseline, truth, stereo, probe.DEFAULT_CONFIG)
        low = {
            int(t)
            for t, n in zip(
                *np.unique(truth[(truth >= 0) & ~stereo], return_counts=True)
            )
            if n >= 5
            and t not in old
            and len(np.unique(cells[(truth == t) & stereo])) >= 2
            and stage(int(t), f, truth, p, found2d) == "scoring_break"
        }
    ii, x, h = event_features(f, geo, d, p, q, free)
    first = ii[np.argsort(-h, kind="stable")[:18]]
    wide = spread_anchors(f, p, q, free, ii, x, h, first)
    roads, states = propose_arcs(f, geo, d, p, q, free, wide)
    main = matrix(p, pairs, len(free))
    auxiliary = matrix(q, pairs, len(free))
    strength = np.maximum(main, 0.90 * auxiliary)
    second = matrix(np.where(free[pairs].all(0), q, 0.0), pairs, len(free))

    def proposal(_f, _geo, p, q, free):
        return roads, states

    def grow(indices, fit, rms, free):
        return refill_hits(indices, fit, rms, free, geo[:, :2], d, cells, strength)

    def community(probe, joint, geo, d, cells, pairs, masked):
        return solve(probe, joint, geo, d, cells, pairs, masked, second, use_votes=True)

    options = dict(fit_budget=28, suppress_overlap=False) if wide_search else {}
    coarse, _, _ = recover(
        f, geo, d, p, q, baseline, proposer=proposal, grow=grow, **options
    )
    alternative, _, _ = recover(
        f,
        geo,
        d,
        p,
        q,
        baseline,
        proposer=proposal,
        grow=grow,
        stereo_solver=community,
        **options,
    )
    if wide_search:
        idx, features, rank = event_features(f, geo, d, q, p, free)
        start = idx[np.argsort(-rank, kind="stable")[:18]]
        anchor = spread_anchors(f, q, p, free, idx, features, rank, start)
        other, n = propose_arcs(f, geo, d, q, p, free, anchor)
        alternate, _, _ = recover(
            f,
            geo,
            d,
            q,
            p,
            baseline,
            proposer=lambda *_: (other, n),
            grow=grow,
            fit_budget=20,
            suppress_overlap=False,
        )
        coarse += alternate
    sources = [("plain", coarse), ("community", alternative)]
    if use_bank:
        bank, votes = bank_roads(f, geo, d, p, q, free)
        new, _, _ = recover(
            f,
            geo,
            d,
            p,
            q,
            baseline,
            proposer=lambda *_: (bank, votes),
            grow=grow,
            stereo_solver=community,
            fit_budget=20,
        )
        sources.append(("bank", new))
    raw_pair_coverage = []
    if use_pairs:
        proposed, votes = fragment_pair_roads(f, geo, d, p, q, free)
        for t in sorted(low):
            own = (truth == t) & ~stereo
            if any(
                own[list(h)].sum() >= max(0.8 * len(h), 0.5 * own.sum())
                for h in proposed
            ):
                raw_pair_coverage.append(t)
        new, _, _ = recover(
            f,
            geo,
            d,
            p,
            q,
            baseline,
            proposer=lambda *_: (proposed, votes),
            grow=grow,
            stereo_solver=community,
            fit_budget=24,
            suppress_overlap=False,
        )
        sources.append(("axial_pair", new))
    cards = {}
    for origin, tracks in sources:
        for track in tracks:
            if len(track["confirmed_stereo_indices"]) < 3:
                continue
            ids = tuple(sorted(map(int, track["indices"])))
            strict = (
                passes_strict_confirmation(track)
                and sum(not stereo[i] for i in ids) >= 7
            )
            if ids in cards:
                cards[ids][origin] |= strict
                cards[ids]["reference"] |= origin in ("plain", "community")
                cards[ids]["before_pairs"] |= origin != "axial_pair"
                continue
            matched = matched_ids([track], truth, stereo, cells)
            owner = next(iter(matched)) if len(matched) == 1 else -1
            card = dict(
                indices=ids,
                owner=owner,
                feature=extract_features(track, geo, d, free, stereo, main, auxiliary),
                rms=track["rms"],
                stereo=len(track["confirmed_stereo_indices"]),
                cause=fake_cause(track, truth, stereo, cells),
                plain=False,
                community=False,
                bank=False,
                axial_pair=False,
                reference=origin in ("plain", "community"),
                before_pairs=origin != "axial_pair",
            )
            card[origin] = strict
            cards[ids] = card
    occupied = sorted(
        {int(i) for t in baseline if t["coarse_3d"]["seed_ready"] for i in t["indices"]}
    )
    return dict(
        old=sorted(old),
        counts=probe.seeds(baseline, truth, stereo, cells),
        occupied=occupied,
        candidates=list(cards.values()),
        low=sorted(low),
        raw_pair_coverage=raw_pair_coverage,
    )


def choose(row, priority, allow):
    occupied, matched = set(row["occupied"]), set(row["old"])
    stats = Counter(row["counts"])
    causes = Counter()
    for i in priority:
        if not allow[i]:
            continue
        t = row["candidates"][i]
        hits = t["indices"]
        if not occupied.isdisjoint(hits):
            continue
        occupied.update(hits)
        stats["output_candidates"] += 1
        owner = t["owner"]
        causes[t["cause"]] += 1
        if owner < 0:
            stats["fake_candidates"] += 1
        elif owner in matched:
            stats["clone_candidates"] += 1
        else:
            matched.add(owner)
            stats["matched_tracks"] += 1
    return dict(
        counts=stats,
        ids=sorted(matched),
        bridges=0,
        causes=causes,
        low_found=sorted(matched & set(row["low"])),
    )


def normal_order(row):
    return sorted(
        range(len(row["candidates"])),
        key=lambda i: (-row["candidates"][i]["stereo"], row["candidates"][i]["rms"]),
    )


def train_head(rows, validation, out):
    cards = [(row["old"], c) for row in rows for c in row["candidates"]]
    if not cards:
        raise ValueError("No supplemental seed candidates found")
    x = np.array([c["feature"] for _, c in cards], dtype=np.float32)
    y = np.array(
        [c["owner"] >= 0 and c["owner"] not in prior for prior, c in cards],
        dtype=np.float32,
    )
    if y.sum() < 20:
        raise ValueError(f"Only {int(y.sum())} confirmed true supplemental seeds")
    mean, scale = x.mean(0), np.maximum(x.std(0), 0.001)
    torch.manual_seed(2026120567)
    model = nn.Linear(x.shape[1], 1)
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=100, line_search_fn="strong_wolfe"
    )
    xt, yt = torch.from_numpy((x - mean) / scale), torch.from_numpy(y)

    def closure():
        optimizer.zero_grad()
        value = (
            F.binary_cross_entropy_with_logits(model(xt).flatten(), yt)
            + 0.018 * model.weight.square().sum()
        )
        value.backward()
        return value

    optimizer.step(closure)
    packet = dict(
        mean=mean,
        scale=scale,
        weight=model.weight.detach().flatten().numpy(),
        intercept=float(model.bias.detach()),
    )
    scores = [posterior(row, packet) for row in validation]
    options = []
    for cut in np.r_[np.arange(0.10, 0.951, 0.025), 1.01]:
        gain, fake, low, clone = 0, 0, 0, 0
        for r, s in zip(validation, scores):
            scored = choose(r, np.argsort(-s, kind="stable"), s >= cut)
            before, after = r["counts"], scored["counts"]
            gain += after.get("matched_tracks", 0) - before.get("matched_tracks", 0)
            fake += after.get("fake_candidates", 0) - before.get("fake_candidates", 0)
            clone += after.get("clone_candidates", 0) - before.get(
                "clone_candidates", 0
            )
            low += len(scored["low_found"])
        options.append(
            dict(
                cut=float(cut),
                new_true=gain,
                new_false=fake,
                new_clone=clone,
                recovered_low=low,
            )
        )
    for mode, ratio in (("guarded", 1.0), ("balanced", 2.0)):
        selected = max(
            (r for r in options if r["new_false"] <= ratio * r["new_true"]),
            key=lambda r: (
                r["recovered_low"],
                r["new_true"],
                -r["new_false"],
                r["cut"],
            ),
        )
        packet[mode] = selected["cut"]
    meta = dict(
        candidates=len(y),
        true=int(y.sum()),
        training_events=len(rows),
        validation_events=len(validation),
        guarded=packet["guarded"],
        balanced=packet["balanced"],
        operating_points=options,
    )
    save_json(out / "training.json", meta)
    np.savez(out / "whole_seed_acceptance.npz", **packet)
    print(
        "trained seed acceptance",
        len(y),
        int(y.sum()),
        packet["guarded"],
        packet["balanced"],
        flush=True,
    )
    return packet


def posterior(row, packet):
    if not row["candidates"]:
        return np.empty(0)
    x = np.array([t["feature"] for t in row["candidates"]], dtype=np.float32)
    score = ((x - packet["mean"]) / packet["scale"]) @ packet["weight"] + packet[
        "intercept"
    ]
    return 1.0 / (1.0 + np.exp(-np.clip(score, -40, 40)))


def evaluate(row, model, use_bank=False, use_pairs=False):
    candidates = row["candidates"]
    order = normal_order(row)
    verdict = dict(
        standard=choose(row, [], np.zeros(len(candidates), dtype=bool)),
        plain=choose(row, order, [c["plain"] for c in candidates]),
        community=choose(row, order, [c["community"] for c in candidates]),
        union=choose(row, order, [c["plain"] or c["community"] for c in candidates]),
    )
    s = posterior(row, model)
    priority = np.argsort(-s, kind="stable")
    for mode in ("guarded", "balanced"):
        accept = s >= model[mode]
        if use_bank:
            reference = np.asarray([c["reference"] for c in candidates], dtype=bool)
            verdict["learned_" + mode] = choose(row, priority, accept & reference)
            bank = np.asarray(
                [c.get("before_pairs", True) for c in candidates], dtype=bool
            )
            verdict["bank_" + mode] = choose(row, priority, accept & bank)
            if use_pairs:
                verdict["axial_pair_" + mode] = choose(row, priority, accept)
        else:
            verdict["learned_" + mode] = choose(row, priority, accept)
    for output in verdict.values():
        output["low_found"] = sorted(set(output.pop("low_found")) - set(row["old"]))
    return verdict


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wide", action="store_true")
    mode.add_argument("--bank", action="store_true")
    mode.add_argument("--axial-pair", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    dataset = root / "joint_event_dataset_noise_20261203"
    sets = {k: JointEventDataset(dataset, k) for k in ("train", "validation", "test")}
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
        "stereo_community_rescue_20261205",
    ):
        r = json.loads((training / name / "contract.json").read_text())
        ids = r.get("fresh", r.get("events", []))
        used.update(ids["test"] if isinstance(ids, dict) else ids)
    prior = training / "weak_bridge_seed_selector_20261205"
    if args.bank:
        used.update(json.loads((prior / "contract.json").read_text())["events"]["test"])
    rng = np.random.default_rng(20261205957)
    ids = {
        "train": sorted(map(int, rng.choice(sets["train"].ids, 420, replace=False))),
        "validation": sorted(
            map(int, rng.choice(sets["validation"].ids, 130, replace=False))
        ),
        "test": sorted(
            int(e)
            for shard in range(10)
            for e in rng.choice(
                sorted(
                    e for e in sets["test"].ids if e not in used and e // 1000 == shard
                ),
                12,
                replace=False,
            )
        ),
    }
    out = prior
    if args.wide:
        ids = {
            "test": json.loads((prior / "contract.json").read_text())["events"]["test"]
        }
        out = training / "weak_bridge_seed_selector_wide_20261205"
    if args.bank:
        ids = {"test": ids["test"][:]}
        out = training / "weak_bridge_stereo_seeded_bank_20261205"
    if args.axial_pair:
        bank_prior = training / "weak_bridge_stereo_seeded_bank_20261205"
        ids = json.loads((bank_prior / "contract.json").read_text())["events"]
        out = training / "weak_bridge_axial_fragment_pairs_20261205"
    out.mkdir(exist_ok=True)
    weights = [
        training / RUNS[k] / "best_interaction_network_joint_no_time.pth"
        for k in ("shared_after", "ordinary_after")
    ]
    contract = dict(
        events=ids, weights=[sha(w) for w in weights], code=sha(Path(__file__))
    )
    if args.bank or args.axial_pair:
        contract["proposer"] = sha(
            Path(__file__).with_name("stereo_seeded_axial_votes.py")
        )
        contract["selector"] = sha(prior / "whole_seed_acceptance.npz")
    if args.axial_pair:
        contract["axial_proposer"] = sha(
            Path(__file__).with_name("axial_fragment_pair_votes.py")
        )
        if (
            contract["weights"]
            != json.loads((bank_prior / "contract.json").read_text())["weights"]
        ):
            raise ValueError("Paired experiment requires identical checkpoints")
    path = out / "contract.json"
    if (
        path.exists()
        and json.loads(path.read_text()) != contract
        and any(out.glob("*_event_*.json"))
    ):
        raise ValueError("Different seed-selection contract")
    save_json(path, contract)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), w, device)
        for w in weights
    ]
    collected = {}
    model = None
    if args.wide or args.bank or args.axial_pair:
        with np.load(prior / "whole_seed_acceptance.npz") as packet:
            model = dict(packet)
    for fold, events in ids.items():
        ds = sets[fold]
        index = {e: i for i, e in enumerate(ds.ids)}
        rows, pending = {}, {}

        def drain():
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in done:
                e = pending.pop(job)
                rows[e] = job.result()
                save_json(out / f"{fold}_event_{e}.json", rows[e])
                if len(rows) % 20 == 0:
                    print(fold, len(rows), flush=True)

        with ProcessPoolExecutor(
            max_workers=6, initializer=base.budget.make_worker
        ) as pool:
            for e in events:
                cached = out / f"{fold}_event_{e}.json"
                if cached.exists():
                    rows[e] = json.loads(cached.read_text())
                    continue
                g = ds[index[e]]
                c, s, t = (x.numpy() for x in (g.cell_id, g.stereo, g.truth))
                with np.load(ds.root / "events" / f"event_{e:05d}.npz") as raw:
                    d = raw["d"]
                pairs = g.edge_index[:, : g.num_edges // 2].numpy()
                if not np.array_equal(
                    pairs, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
                ):
                    raise ValueError("Unexpected candidate ordering")
                g = g.to(device)
                p, q = [score(m, g, device) for m in models]
                pending[
                    pool.submit(
                        prepare,
                        dict(pairs=pairs, cells=c, stereo=s),
                        ds.geometry[c],
                        d,
                        t,
                        p,
                        q,
                        fold != "train",
                        args.wide,
                        args.bank or args.axial_pair,
                        args.axial_pair,
                    )
                ] = e
                if len(pending) >= 10:
                    drain()
            while pending:
                drain()
        collected[fold] = rows
        if fold == "validation":
            model = train_head(
                list(collected["train"].values()), list(rows.values()), out
            )
    verdict = {
        e: evaluate(row, model, args.bank or args.axial_pair, args.axial_pair)
        for e, row in collected["test"].items()
    }
    results = summarize(verdict)
    for mode, r in results.items():
        r["recovered_low"] = sum(
            len(row[mode]["low_found"]) for row in verdict.values()
        )
        causes = Counter()
        for row in verdict.values():
            causes.update(row[mode]["causes"])
        r["causes"] = causes
    tracks_with_candidate = sum(
        len(set(r["low"]) & {c["owner"] for c in r["candidates"]})
        for r in collected["test"].values()
    )
    ref_coverage = sum(
        len(
            set(r["low"])
            & {c["owner"] for c in r["candidates"] if c.get("reference", True)}
        )
        for r in collected["test"].values()
    )
    comparison = {}
    if args.axial_pair:
        comparison["bank_coverage"] = sum(
            len(
                set(r["low"])
                & {c["owner"] for c in r["candidates"] if c["before_pairs"]}
            )
            for r in collected["test"].values()
        )
        comparison["raw_pair_coverage"] = sum(
            len(r["raw_pair_coverage"]) for r in collected["test"].values()
        )
    save_json(
        out / "summary.json",
        dict(
            **contract,
            **comparison,
            targets=sum(len(r["low"]) for r in collected["test"].values()),
            targets_with_candidate=tracks_with_candidate,
            reference_coverage=ref_coverage,
            results=results,
        ),
    )
    print("completed", len(verdict), flush=True)


if __name__ == "__main__":
    main()
