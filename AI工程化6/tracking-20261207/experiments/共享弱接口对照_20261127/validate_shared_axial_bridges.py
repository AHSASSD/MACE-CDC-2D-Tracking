"""Test local axial links proposed by the shared-compatible model."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

from compare_blended_edge_graphs import base, matched_ids, reconstruct
from common import JointEventDataset, JointInteractionNetwork, save_json, sha
from evaluate_learned_noise_gate import score


SETTINGS = {
    "conservative": (0.35, 0.70, 0.16, 0.82),
    "moderate": (0.25, 0.60, 0.12, 0.75),
}


def make_bridges(f, geo, p, q, config):
    """Promote only axials that join separate, geometrically aligned segments."""
    min_p, min_q, advantage, alignment = config
    pairs = f["pairs"]
    a, b = pairs
    axial = ~f["stereo"][pairs].any(0)
    edges = axial & (p >= 0.575)
    graph = coo_matrix(
        (np.ones(edges.sum()), pairs[:, edges]), shape=(len(geo), len(geo))
    ).tocsr()
    graph = graph + graph.T
    _, component = connected_components(graph, directed=False)
    size = np.bincount(component)
    xy = geo[:, :2]
    delta = xy[b] - xy[a]
    distance = np.linalg.norm(delta, axis=1)
    eligible = axial & (p >= min_p) & (p < 0.575) & (q >= min_q) & (q - p >= advantage)
    eligible &= (
        (component[a] != component[b])
        & (size[component[a]] >= 2)
        & (size[component[b]] >= 2)
    )
    eligible &= (distance >= 3.0) & (distance <= 100.0)
    chosen = []
    used = set()
    for k in sorted(np.flatnonzero(eligible), key=lambda k: (-q[k], -p[k], k)):
        i, j = a[k], b[k]
        if i in used or j in used:
            continue
        forward = delta[k] / distance[k]
        left = xy[i] - xy[graph.indices[graph.indptr[i] : graph.indptr[i + 1]]]
        right = xy[graph.indices[graph.indptr[j] : graph.indptr[j + 1]]] - xy[j]

        def support(vectors):
            norm = np.linalg.norm(vectors, axis=1)
            return ((vectors @ forward >= alignment * norm) & (norm >= 3.0)).any()

        if support(left) and support(right):
            chosen.append(k)
            used.update((i, j))
    result = p.copy()
    result[chosen] = 0.61
    return result, len(chosen)


def additive(original, alternative):
    """Promote a disjoint alternative only after the standard 3D checks."""
    stable = [t for t in original if t["coarse_3d"]["seed_ready"]]
    occupied = {i for t in stable for i in t["indices"]}
    options = [t for t in alternative if t["coarse_3d"]["seed_ready"]]
    for t in sorted(
        options, key=lambda t: (-len(t["confirmed_stereo_indices"]), t["rms"])
    ):
        if occupied.isdisjoint(t["indices"]):
            stable.append(t)
            occupied.update(t["indices"])
    return stable


def strong_stereo_candidate(track, stereo):
    """Require measured support on both the axial and stereo sides."""
    return (
        sum(not stereo[i] for i in track["indices"]) >= 7
        and len(track["confirmed_stereo_indices"]) >= 4
        and track["rms"] <= 0.90
    )


def evaluate(f, geo, drift, truth, ordinary, shared):
    t0 = reconstruct(f, geo, drift, ordinary)
    t1 = reconstruct(f, geo, drift, shared)
    options = {
        "standard": (t0, 0),
        "shared_only": (t1, 0),
        "shared_additive": (additive(t0, t1), 0),
        "shared_guarded": (
            additive(t0, [t for t in t1 if strong_stereo_candidate(t, f["stereo"])]),
            0,
        ),
    }
    for name, settings in SETTINGS.items():
        boost, changed = make_bridges(f, geo, ordinary, shared, settings)
        modified = reconstruct(f, geo, drift, boost) if changed else t0
        options[name] = modified, changed
        options[name + "_additive"] = additive(t0, modified), changed
        if name == "moderate":
            options["moderate_guarded_shared"] = (
                additive(
                    modified, [t for t in t1 if strong_stereo_candidate(t, f["stereo"])]
                ),
                changed,
            )
    probe = base.probe
    return {
        name: dict(
            counts=probe.seeds(tracks, truth, f["stereo"], f["cells"]),
            ids=sorted(matched_ids(tracks, truth, f["stereo"], f["cells"])),
            bridges=bridges,
        )
        for name, (tracks, bridges) in options.items()
    }


def summarize(rows):
    names = next(iter(rows.values()))
    rng = np.random.default_rng(20261204)
    draws = rng.integers(0, len(rows), (10000, len(rows)))
    fields = ("matched_tracks", "truth_tracks", "fake_candidates", "output_candidates")
    report = {}
    for name in names:
        totals = Counter()
        values = []
        for row in rows.values():
            totals.update(row[name]["counts"])
            old, new = set(row["standard"]["ids"]), set(row[name]["ids"])
            totals.update(
                gained=len(new - old), lost=len(old - new), bridges=row[name]["bridges"]
            )
            values.append([row[name]["counts"].get(key, 0) for key in fields])
        boot = np.asarray(values)[draws].sum(1)
        rates = boot[:, [0, 2]] / boot[:, [1, 3]]
        if name == "standard":
            reference = rates
        report[name] = dict(
            counts=totals,
            efficiency=totals["matched_tracks"] / totals["truth_tracks"],
            fake_rate=totals["fake_candidates"] / totals["output_candidates"],
            ci_pp=np.quantile(
                100 * (rates - reference), [0.025, 0.975], axis=0
            ).T.tolist(),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    root = base.probe.DATA_ROOT.parent
    torch.set_num_threads(2)
    data = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    work = root / "joint_training"
    stable = work / "joint_with_d_noise_20261203"
    shared = work / "shared_noise_labels_final_20261204"
    paths = [p / "best_interaction_network_joint_no_time.pth" for p in (stable, shared)]
    out = work / "local_shared_axial_bridges_20261204"
    out.mkdir(exist_ok=True)
    name = "replication" if args.replicate else "pilot"
    cache = out / name
    cache.mkdir(exist_ok=True)
    excluded = set()
    for source in (stable, shared):
        for path in source.glob("paired_tracking_test_*.json"):
            excluded.update(json.loads(path.read_text(encoding="utf8"))["event_ids"])
    if args.replicate:
        previous = json.loads((out / "pilot.json").read_text(encoding="utf8"))
        excluded.update(previous["events"])
    rng = np.random.default_rng(2026120441 + int(args.replicate))
    indices = sorted(
        int(i)
        for shard in range(10)
        for i in rng.choice(
            [
                i
                for i, e in enumerate(data.ids)
                if e // 1000 == shard and e not in excluded
            ],
            24 if args.replicate else 12,
            replace=False,
        )
    )
    contract = dict(
        weights=[sha(p) for p in paths],
        code=sha(Path(__file__)),
        events=[data.ids[i] for i in indices],
    )
    contract_path = cache / "contract.json"
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == contract
    else:
        save_json(contract_path, contract)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), p, device)
        for p in paths
    ]
    pending = {}
    completed = 0

    def drain():
        nonlocal completed
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            save_json(cache / f"{pending.pop(job)}.json", job.result())
            completed += 1
            if completed % 20 == 0:
                print("evaluated", completed, flush=True)

    with ProcessPoolExecutor(
        max_workers=6, initializer=base.budget.make_worker
    ) as pool:
        for i in indices:
            eid = data.ids[i]
            if (cache / f"{eid}.json").exists():
                completed += 1
                continue
            g = data[i]
            cells, stereo, truth = (x.numpy() for x in (g.cell_id, g.stereo, g.truth))
            with np.load(data.root / "events" / f"event_{eid:05d}.npz") as event:
                drift = event["d"]
            pairs = g.edge_index[:, : g.num_edges // 2].numpy()
            assert np.array_equal(
                pairs, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
            )
            g = g.to(device)
            probs = [score(model, g, device) for model in models]
            f = dict(pairs=pairs, cells=cells, stereo=stereo)
            pending[
                pool.submit(evaluate, f, data.geometry[cells], drift, truth, *probs)
            ] = eid
            if len(pending) >= 10:
                drain()
        while pending:
            drain()
    rows = {
        eid: json.loads((cache / f"{eid}.json").read_text())
        for eid in contract["events"]
    }
    report = summarize(rows)
    save_json(out / f"{name}.json", dict(**contract, metrics=report))
    print(report, flush=True)


if __name__ == "__main__":
    main()
