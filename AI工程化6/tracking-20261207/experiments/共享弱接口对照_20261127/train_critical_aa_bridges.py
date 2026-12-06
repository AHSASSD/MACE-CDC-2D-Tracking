"""Learn to rank low-score bridges that reconnect broken true AA graphs."""

from collections import Counter
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch import nn

from evaluate_resume20 import RUNS
from train_fragment_pair_head import matrix, refill_hits
from validate_fragment_gap_ca import nominate, passes_strict_confirmation, recover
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


THRESHOLD = 0.575
WIDTH = 18


def components(n, pairs):
    graph = coo_matrix((np.ones(pairs.shape[1]), pairs), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def event_features(f, geo, d, p, q, free):
    stereo, pairs = f["stereo"], f["pairs"]
    a, b = pairs
    xy = geo[:, :2]
    ax = np.flatnonzero(free & ~stereo)
    ss = np.flatnonzero(free & stereo)
    direction = xy[b] - xy[a]
    length = np.linalg.norm(direction, axis=1)
    keep = (
        (free & ~stereo)[pairs].all(0)
        & (p < THRESHOLD)
        & (length >= 4)
        & (length <= 140)
    )
    ii = np.flatnonzero(keep)
    if not len(ii):
        return ii, np.empty((0, WIDTH), dtype=np.float32), np.empty(0)
    if len(ii) > 14000:
        cheap = 0.50 * p[ii] + 0.50 * q[ii] - 0.001 * length[ii]
        ii = ii[np.argsort(-cheap, kind="stable")[:14000]]
    u, v = a[ii], b[ii]
    unit = direction[ii] / length[ii, None]
    pm, qm = (matrix(values, pairs, len(free)) for values in (p, q))
    local = np.maximum(pm[:, ax], 0.88 * qm[:, ax])
    best = np.argsort(-local, axis=1, kind="stable")[:, :6]
    degree = (pm[:, ax] >= THRESHOLD).sum(1)

    def side(nodes, opposite, orient):
        neighbors = ax[best[nodes]]
        delta = xy[nodes, None] - xy[neighbors]
        sep = np.linalg.norm(delta, axis=2)
        cos = (delta * orient[:, None]).sum(2) / np.maximum(1.0, sep)
        conf = np.take_along_axis(local[nodes], best[nodes], axis=1)
        valid = (neighbors != opposite[:, None]) & (sep >= 4)
        forward = np.where(valid, np.maximum(cos, 0.0) * conf, 0.0)
        return np.max(forward, axis=1), (forward >= 0.35).sum(1)

    ca, na = side(u, v, unit)
    cb, nb = side(v, u, -unit)
    if len(ss):
        sa, sb = pm[np.ix_(u, ss)], pm[np.ix_(v, ss)]
        common = (np.minimum(sa, sb) >= 0.52).sum(1)
        strongest = np.minimum(sa, sb).max(1)
        sta, stb = (sa >= 0.60).sum(1), (sb >= 0.60).sum(1)
    else:
        common = strongest = sta = stb = np.zeros(len(ii))
    support = 0.35 * p[ii] + 0.35 * q[ii] + 0.30 * np.minimum(ca, cb)
    ranked = np.argsort(-support, kind="stable")[:6500]
    strongest_axial = pm[:, ax].max(1)
    x = np.column_stack(
        (
            p[ii],
            q[ii],
            length[ii],
            np.abs(d[u] - d[v]),
            d[u] + d[v],
            np.minimum(degree[u], degree[v]),
            np.maximum(degree[u], degree[v]),
            np.minimum(ca, cb),
            np.maximum(ca, cb),
            np.minimum(na, nb),
            np.maximum(na, nb),
            common,
            strongest,
            np.minimum(sta, stb),
            np.maximum(sta, stb),
            np.abs(np.linalg.norm(xy[u], axis=1) - np.linalg.norm(xy[v], axis=1)),
            np.minimum(strongest_axial[u], strongest_axial[v]),
            p[ii] - q[ii],
        )
    ).astype(np.float32)
    return ii[ranked], x[ranked], support[ranked]


def truth_graph(aa, pairs, values, cut):
    owned = aa[pairs].all(0)
    labels = components(len(aa), pairs[:, owned & (values >= cut)])
    return labels, int(np.unique(labels[aa], return_counts=True)[1].max(initial=0))


def targets(f, truth, p, ii, free):
    pairs, stereo = f["pairs"], f["stereo"]
    end = truth[pairs[:, ii]]
    same = (end[0] >= 0) & (end[0] == end[1])
    positive = np.zeros(len(ii), bool)
    learned_tracks = []
    for tid in np.unique(end[0, same]):
        own = (truth == tid) & ~stereo
        n = int(own.sum())
        need = max(5, (n + 1) // 2)
        visible = own & free
        if visible.sum() < need:
            continue
        groups, scored = truth_graph(visible, pairs, p, THRESHOLD)
        if scored >= need or truth_graph(visible, pairs, p, 0.0)[1] < need:
            continue
        edge = pairs[:, ii]
        use = visible[edge].all(0) & (groups[edge[0]] != groups[edge[1]])
        positive |= use
        if use.any():
            learned_tracks.append(int(tid))
    return positive, ~same, learned_tracks


def protected(f, geo, d, p):
    baseline = reconstruct(f, geo, d, p)
    free = np.ones(len(geo), bool)
    for track in baseline:
        if track["coarse_3d"]["seed_ready"]:
            free[track["indices"]] = False
    return baseline, free


def prepare(f, geo, d, truth, p, q, residual):
    free = protected(f, geo, d, p)[1] if residual else np.ones(len(geo), bool)
    ii, x, heuristic = event_features(f, geo, d, p, q, free)
    y, negative, tracks = targets(f, truth, p, ii, free)
    keep = y | negative
    if not residual:
        # Preserve the difficult different-track edges near the scoring cut.
        ranked = np.flatnonzero(negative)
        ranked = ranked[
            np.argsort(-heuristic[ranked], kind="stable")[: max(320, 15 * int(y.sum()))]
        ]
        keep = y.copy()
        keep[ranked] = True
    return dict(x=x[keep], y=y[keep], tracks=len(tracks))


def head():
    return nn.Sequential(
        nn.Linear(WIDTH, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
    )


def train(train_rows, val_rows, out):
    torch.manual_seed(120505)
    x = np.concatenate([r["x"] for r in train_rows])
    y = np.concatenate([r["y"] for r in train_rows])
    if int(y.sum()) < 20:
        raise ValueError("Insufficient critical bridge labels")
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-4)
    z = torch.from_numpy((x - center) / scale)
    label = torch.from_numpy(y.astype(np.float32))
    vx = np.concatenate([r["x"] for r in val_rows])
    vy = np.concatenate([r["y"] for r in val_rows])
    val = torch.from_numpy((vx - center) / scale)
    model = head()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(min(30.0, (len(y) - y.sum()) / y.sum()))
    )
    rng = np.random.default_rng(120506)
    best = (-1.0, None, None)
    history = []
    for epoch in range(1, 21):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // 512)):
            optimizer.zero_grad()
            loss = loss_fn(model(z[idx]).flatten(), label[idx])
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            probabilities = model(val).flatten().sigmoid().numpy()
        ranked = np.argsort(-probabilities, kind="stable")
        tp = np.cumsum(vy[ranked])
        ap = float(
            ((tp / (np.arange(len(tp)) + 1)) * vy[ranked]).sum() / max(1, vy.sum())
        )
        history.append(dict(epoch=epoch, val_average_precision=ap))
        if ap > best[0]:
            best = (
                ap,
                epoch,
                {k: v.detach().clone() for k, v in model.state_dict().items()},
            )
    model.load_state_dict(best[2])
    with torch.inference_mode():
        probabilities = model(val).flatten().sigmoid().numpy()
    grid = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]
    points = []
    for cut in grid:
        keep = probabilities >= cut
        n, tp = int(keep.sum()), int(vy[keep].sum())
        points.append(dict(cut=cut, selected=n, critical=tp, precision=tp / max(1, n)))
    selected = next(
        (r["cut"] for r in points if r["critical"] >= 10 and r["precision"] >= 0.55),
        1.01,
    )
    packet = dict(center=center, scale=scale, state=best[2], cut=selected)
    torch.save(packet, out / "bridge_head.pth")
    save_json(
        out / "history.json",
        dict(
            training_pairs=len(y),
            training_critical=int(y.sum()),
            validation_pairs=len(vy),
            validation_critical=int(vy.sum()),
            epoch=best[1],
            average_precision=best[0],
            select_cut=selected,
            points=points,
            history=history,
        ),
    )
    print(
        "trained",
        int(y.sum()),
        "critical edges, validation AP",
        round(best[0], 4),
        "cut",
        selected,
        flush=True,
    )
    return packet


def evaluate(f, geo, d, truth, p, q, packet, low, paths_only=False):
    probe = base.probe
    pairs, stereo, cells = (f[k] for k in ("pairs", "stereo", "cells"))
    baseline, free = protected(f, geo, d, p)
    ii, x, heuristic = event_features(f, geo, d, p, q, free)
    y, negative, _ = targets(f, truth, p, ii, free)
    model = head()
    model.load_state_dict(packet["state"])
    with torch.inference_mode():
        values = (
            model(torch.from_numpy((x - packet["center"]) / packet["scale"]))
            .flatten()
            .sigmoid()
            .numpy()
        )
    usable = free[pairs].all(0)
    low = {int(t) for t in low}
    modes = {}
    decisions = [
        ("standard", np.empty(0, dtype=int)),
        ("heuristic", np.argsort(-heuristic, kind="stable")[:12]),
        ("learned_top12", np.argsort(-values, kind="stable")[:12]),
        ("learned_guarded", np.argsort(-values, kind="stable")[:12]),
    ]
    if paths_only:
        heuristic_order = np.argsort(-heuristic, kind="stable")
        decisions = decisions[:2] + [
            ("focused_path", heuristic_order[:12]),
            ("focused_path_refill", heuristic_order[:12]),
        ]
    for name, ranks in decisions:
        if name == "learned_guarded":
            ranks = ranks[values[ranks] >= packet["cut"]]
        if len(ranks) and name.startswith("focused_path"):
            focus = np.zeros(len(p), bool)
            focus[ii[ranks]] = True
            if name.endswith("refill"):
                support = matrix(np.maximum(p, 0.90 * q), pairs, len(free))

                def growth(indices, fit, rms, allowed):
                    return refill_hits(
                        indices, fit, rms, allowed, geo[:, :2], d, cells, support
                    )

            else:
                growth = None

            def proposals(_f, _geo, p, q, free):
                return nominate(
                    geo[:, :2],
                    cells,
                    pairs,
                    p,
                    q,
                    free & ~stereo,
                    relaxed=True,
                    focus=focus,
                )

            added, _, _ = recover(
                f, geo, d, p, q, baseline, proposer=proposals, grow=growth
            )
            final = additive(
                baseline, [t for t in added if passes_strict_confirmation(t)]
            )
            rescored = np.where(usable, p, 0.0)
            rescored[ii[ranks]] = 0.60
        elif len(ranks):
            rescored = np.where(usable, p, 0.0)
            rescored[ii[ranks]] = 0.60
            added = reconstruct(f, geo, d, rescored)
            # The new graph must actually use a promoted edge inside its
            # axial membership, independent of the geometry confirmation.
            active = pairs[:, ii[ranks]]
            candidates = []
            for t in added:
                if (
                    not t["coarse_3d"]["seed_ready"]
                    or len(t["confirmed_stereo_indices"]) < 3
                ):
                    continue
                membership = np.isin(active, t["indices"]).all(0)
                if membership.any():
                    candidates.append(t)
            final = additive(baseline, candidates)
        else:
            final = baseline
            rescored = p
        found = matched_ids(final, truth, stereo, cells)
        reconnected = []
        for tid in low:
            own = (truth == tid) & ~stereo
            need = max(5, (int(own.sum()) + 1) // 2)
            if truth_graph(own, pairs, rescored, THRESHOLD)[1] >= need:
                reconnected.append(tid)
        modes[name] = dict(
            counts=probe.seeds(final, truth, stereo, cells),
            ids=sorted(found),
            bridges=len(ranks),
            critical=int(y[ranks].sum()),
            wrong=int(negative[ranks].sum()),
            low_found=sorted(low & found),
            low_reconnected=sorted(reconnected),
        )
    return modes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--focused-paths", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    data = root / "joint_event_dataset_noise_20261203"
    original = training / "critical_aa_bridges_20261205"
    out = (
        training / "critical_aa_focused_paths_20261205"
        if args.focused_paths
        else original
    )
    out.mkdir(exist_ok=True)
    baseline_test = training / "resume20_paired_evaluation_20261204"
    old = json.loads((baseline_test / "summary.json").read_text())
    ledger = json.loads(
        (training / "resume20_miss_audit_20261204" / "summary.json").read_text()
    )["tracks"]["shared_after"]
    ranked = json.loads(
        (
            training / "fragment_pair_coverage_study_20261204" / "contract.json"
        ).read_text()
    )["events"]["test"]
    rng = np.random.default_rng(2026120514)
    datasets = {
        fold: JointEventDataset(data, fold) for fold in ("train", "validation", "test")
    }
    split = {
        "train": sorted(
            map(int, rng.choice(datasets["train"].ids, 110, replace=False))
        ),
        "validation": sorted(
            map(int, rng.choice(datasets["validation"].ids, 50, replace=False))
        ),
        "test": sorted(set(old["events"]) - set(ranked)),
    }
    if args.focused_paths:
        split = {"test": sorted(ranked)}
    order = ("shared_after", "ordinary_after")
    paths = [
        training / RUNS[k] / "best_interaction_network_joint_no_time.pth" for k in order
    ]
    assert [sha(path) for path in paths] == [old["weights"][k] for k in order]
    contract = dict(
        events=split, weights=[sha(x) for x in paths], code=sha(Path(__file__))
    )
    manifest = out / "contract.json"
    if manifest.exists() and json.loads(manifest.read_text()) != contract:
        raise ValueError("Different bridge experiment contract")
    save_json(manifest, contract)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), w, device)
        for w in paths
    ]
    packet = (
        torch.load(original / "bridge_head.pth", map_location="cpu", weights_only=False)
        if args.focused_paths
        else None
    )
    samples = {}
    for fold, events in split.items():
        dataset = datasets[fold]
        inverse = {eid: i for i, eid in enumerate(dataset.ids)}
        completed, pending = {}, {}
        test = fold == "test"

        def drain():
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                eid = pending.pop(future)
                row = future.result()
                completed[eid] = row
                if test:
                    save_json(out / f"event_{eid}.json", row)
                else:
                    np.savez_compressed(out / f"{fold}_{eid}.npz", **row)
                if len(completed) % 10 == 0:
                    print(fold, len(completed), flush=True)

        with ProcessPoolExecutor(
            max_workers=6, initializer=base.budget.make_worker
        ) as pool:
            for eid in events:
                cached = out / (f"event_{eid}.json" if test else f"{fold}_{eid}.npz")
                if cached.exists():
                    if test:
                        completed[eid] = json.loads(cached.read_text())
                    else:
                        with np.load(cached) as item:
                            completed[eid] = dict(item)
                    continue
                graph = dataset[inverse[eid]]
                c, s, t = (
                    v.numpy() for v in (graph.cell_id, graph.stereo, graph.truth)
                )
                with np.load(data / "events" / f"event_{eid:05d}.npz") as item:
                    d = item["d"]
                pairs = graph.edge_index[:, : graph.num_edges // 2].numpy()
                if not np.array_equal(
                    pairs, graph.edge_index[:, graph.num_edges // 2 :].flip(0).numpy()
                ):
                    raise ValueError("Unexpected candidate edge order")
                graph = graph.to(device)
                p, q = [score(m, graph, device) for m in ensemble]
                params = (
                    dict(cells=c, stereo=s, pairs=pairs),
                    dataset.geometry[c],
                    d,
                    t,
                    p,
                    q,
                )
                if test:
                    low = [
                        int(k.split("/")[1])
                        for k, v in ledger.items()
                        if k.startswith(f"{eid}/") and v["reason"] == "axial_low_scores"
                    ]
                    future = pool.submit(
                        evaluate, *params, packet, low, args.focused_paths
                    )
                else:
                    future = pool.submit(prepare, *params, fold == "validation")
                pending[future] = eid
                if len(pending) >= 10:
                    drain()
            while pending:
                drain()
        if fold == "validation":
            packet = train(
                list(samples["train"].values()), list(completed.values()), out
            )
        samples[fold] = completed
    for eid, row in samples["test"].items():
        saved = json.loads((baseline_test / f"{eid}.json").read_text())["shared_after"][
            "ids"
        ]
        assert row["standard"]["ids"] == saved
    results = summarize(samples["test"])
    for k, report in results.items():
        report["edge_results"] = dict(
            critical=sum(row[k]["critical"] for row in samples["test"].values()),
            different_truth=sum(row[k]["wrong"] for row in samples["test"].values()),
            reconnected_low=sum(
                len(row[k]["low_reconnected"]) for row in samples["test"].values()
            ),
            recovered_low=sum(
                len(row[k]["low_found"]) for row in samples["test"].values()
            ),
        )
    save_json(out / "summary.json", dict(events=split["test"], results=results))
    print("completed", len(samples["test"]), flush=True)


if __name__ == "__main__":
    main()
