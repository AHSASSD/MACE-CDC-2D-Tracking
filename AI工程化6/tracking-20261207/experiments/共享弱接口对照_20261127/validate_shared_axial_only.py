"""Isolate axial recovery while freezing stereo scores at the standard model."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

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
    strong_stereo_candidate,
    summarize,
)
from audit_shared_noise_misses import largest


def evaluate(f, geo, d, truth, p, q):
    probe = base.probe
    a, b = f["pairs"]
    axial = ~f["stereo"]
    aa = axial[a] & axial[b]
    baseline = reconstruct(f, geo, d, p)
    _, found_2d = probe.score_tracks(baseline, truth, f["stereo"], probe.DEFAULT_CONFIG)
    old = matched_ids(baseline, truth, f["stereo"], f["cells"])
    strong = aa & (p >= 0.575)
    degree = np.bincount(f["pairs"][:, strong].ravel(), minlength=len(geo))
    active = (
        aa & (p < 0.575) & (p >= 0.20) & (q >= 0.60) & (degree[a] > 0) & (degree[b] > 0)
    )
    active &= np.linalg.norm(geo[a, :2] - geo[b, :2], axis=1) <= 100.0
    mixed = np.where(active, q, p)
    options = {"standard": baseline}
    for name, probs in [("axial_shared", np.where(aa, q, p)), ("axial_weak", mixed)]:
        trial = reconstruct(f, geo, d, probs)
        options[name] = additive(baseline, trial)
        options[name + "_guarded"] = additive(
            baseline, [t for t in trial if strong_stereo_candidate(t, f["stereo"])]
        )
    rows = {}
    for name, tracks in options.items():
        found = matched_ids(tracks, truth, f["stereo"], f["cells"])
        reasons = {}
        for tid in found - old:
            own = (truth == tid) & axial
            true = own[f["pairs"]].all(0)
            need = max(5, (int(own.sum()) + 1) // 2)
            reasons[tid] = (
                "stereo_stage"
                if tid in found_2d
                else (
                    "candidate_graph"
                    if largest(own, f["pairs"], true) < need
                    else (
                        "scoring_break"
                        if largest(own, f["pairs"], true & (p >= 0.575)) < need
                        else "extraction_competition"
                    )
                )
            )
        rows[name] = dict(
            counts=probe.seeds(tracks, truth, f["stereo"], f["cells"]),
            ids=sorted(found),
            bridges=int(active.sum()) if "weak" in name else 0,
            gained_causes=reasons,
        )
    return rows


def main(
    evaluator=evaluate,
    experiment="shared_axial_only_20261204",
    sample=15,
    seed=2026120471,
    extra_exclusions=(),
):
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    root_model = root / "joint_training"
    prior = root_model / "local_shared_axial_bridges_20261204"
    baseline = root_model / "joint_with_d_noise_20261203"
    shared = root_model / "shared_noise_labels_final_20261204"
    data = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    excluded = set()
    for name in ("pilot", "replication"):
        excluded.update(json.loads((prior / f"{name}.json").read_text())["events"])
    for path in list(baseline.glob("paired_tracking_test_*.json")) + list(
        shared.glob("paired_tracking_test_*.json")
    ):
        excluded.update(json.loads(path.read_text())["event_ids"])
    for path in extra_exclusions:
        if path.exists():
            excluded.update(json.loads(path.read_text())["events"])
    rng = np.random.default_rng(seed)
    buckets = [
        [i for i, e in enumerate(data.ids) if e // 1000 == k and e not in excluded]
        for k in range(10)
    ]
    indices = {
        int(i)
        for bucket in buckets
        for i in rng.choice(bucket, min(sample, len(bucket)), replace=False)
    }
    remaining = sorted(set().union(*buckets) - indices)
    shortage = min(10 * sample - len(indices), len(remaining))
    indices.update(map(int, rng.choice(remaining, shortage, replace=False)))
    indices = sorted(indices)
    paths = [
        x / "best_interaction_network_joint_no_time.pth" for x in (baseline, shared)
    ]
    out = root_model / experiment
    out.mkdir(exist_ok=True)
    meta = dict(
        events=[data.ids[i] for i in indices],
        weights=[sha(p) for p in paths],
        code=sha(Path(__file__)),
        evaluator=sha(Path(__import__(evaluator.__module__).__file__)),
    )
    contract = out / "contract.json"
    if contract.exists():
        saved = json.loads(contract.read_text())
        if saved != meta:
            report = out / "summary.json"
            if (
                evaluator is evaluate
                and "evaluator" not in saved
                and all(saved[k] == meta[k] for k in ("events", "weights"))
                and report.exists()
            ):
                print("Existing legacy report:", report, flush=True)
                return
            raise ValueError(f"Experiment inputs or source changed: {contract}")
    else:
        save_json(contract, meta)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), p, device)
        for p in paths
    ]
    pending = {}
    completed = sum((out / f"{eid}.json").exists() for eid in meta["events"])

    def drain():
        nonlocal completed
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            save_json(out / f"{pending.pop(job)}.json", job.result())
            completed += 1
            if completed % 20 == 0:
                print("evaluated", completed, flush=True)

    with ProcessPoolExecutor(
        max_workers=6, initializer=base.budget.make_worker
    ) as pool:
        for i in indices:
            eid = data.ids[i]
            if (out / f"{eid}.json").exists():
                continue
            g = data[i]
            c, s, t = (v.numpy() for v in (g.cell_id, g.stereo, g.truth))
            with np.load(data.root / "events" / f"event_{eid:05d}.npz") as source:
                d = source["d"]
            pairs = g.edge_index[:, : g.num_edges // 2].numpy()
            assert np.array_equal(
                pairs, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
            )
            g = g.to(device)
            p, q = [score(m, g, device) for m in models]
            pending[
                pool.submit(
                    evaluator,
                    dict(pairs=pairs, cells=c, stereo=s),
                    data.geometry[c],
                    d,
                    t,
                    p,
                    q,
                )
            ] = eid
            if len(pending) >= 10:
                drain()
        while pending:
            drain()
    rows = {
        eid: json.loads((out / f"{eid}.json").read_text()) for eid in meta["events"]
    }
    save_json(out / "summary.json", dict(**meta, metrics=summarize(rows)))
    print("completed", len(rows), flush=True)


if __name__ == "__main__":
    main()
