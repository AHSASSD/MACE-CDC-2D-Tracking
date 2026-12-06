"""Paired evaluation of the two noise-training continuations and their controls."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from validate_shared_axial_bridges import (
    JointEventDataset,
    JointInteractionNetwork,
    base,
    matched_ids,
    reconstruct,
    save_json,
    score,
    sha,
    summarize,
)
from deadtime_graph import DeadtimeGraphDataset
from shared_geometry_v2 import BINS, operating_points


RUNS = {
    "standard": "joint_with_d_noise_20261203",
    "original_e126": "local_evaluation_epoch126_20261107",
    "shared_before": "shared_noise_labels_final_20261204",
    "ordinary_after": "ordinary_resume20_20261204",
    "shared_after": "shared_resume20_20261204",
}


def evaluate(f, geo, d, truth, predictions):
    probe = base.probe
    stereo, cells = f["stereo"], f["cells"]
    result = {}
    for name, p in predictions.items():
        tracks = reconstruct(f, geo, d, p)
        result[name] = dict(
            counts=probe.seeds(tracks, truth, stereo, cells),
            counts_2d=probe.score_tracks(tracks, truth, stereo, probe.DEFAULT_CONFIG)[
                0
            ],
            ids=sorted(matched_ids(tracks, truth, stereo, cells)),
            bridges=0,
        )
    return result


def main():
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    training = root / "joint_training"
    dataset = root / "joint_event_dataset_noise_20261203"
    data = JointEventDataset(dataset, "test")
    overlay = root / "noise_shared_overlay_100ns_20261203.json"
    shared = DeadtimeGraphDataset(data, overlay, dataset)
    rng = np.random.default_rng(20261204835)
    indices = sorted(
        int(i)
        for j in range(10)
        for i in rng.choice(
            [i for i, eid in enumerate(data.ids) if eid // 1000 == j], 20, replace=False
        )
    )
    out = training / "resume20_paired_evaluation_20261204"
    out.mkdir(exist_ok=True)
    weights = {
        name: training / tag / "best_interaction_network_joint_no_time.pth"
        for name, tag in RUNS.items()
    }
    meta = dict(
        events=[data.ids[i] for i in indices],
        weights={k: sha(v) for k, v in weights.items()},
        overlay=sha(overlay),
        code=sha(Path(__file__)),
    )
    contract = out / "contract.json"
    if contract.exists():
        if json.loads(contract.read_text()) != meta:
            raise ValueError("Evaluation contract changed")
    else:
        save_json(contract, meta)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        k: base.probe.init_model(JointInteractionNetwork(chunk_size=65536), v, device)
        for k, v in weights.items()
    }
    pending = {}
    completed = 0
    histograms = {name: np.zeros((3, 3, BINS), dtype=np.int64) for name in RUNS}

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
            g = shared[i]
            ids, stereo, truth = (x.numpy() for x in (g.cell_id, g.stereo, g.truth))
            with np.load(dataset / "events" / f"event_{eid:05d}.npz") as source:
                if not np.array_equal(source["hit_id"], g.hit_id.numpy()):
                    raise ValueError(
                        "Dead time replay unexpectedly changed observed hits"
                    )
                d = source["d"]
            n = g.num_edges // 2
            pairs = g.edge_index[:, :n].numpy()
            if not np.array_equal(pairs, g.edge_index[:, n:].flip(0).numpy()):
                raise ValueError("Expected mirrored edge order")
            labels = g.y[:n].numpy().astype(np.int64) + g.shared_only[:n].numpy()
            groups = 3 * g.edge_kind[:n].numpy() + labels
            g = g.to(device)
            predictions = {k: score(m, g, device) for k, m in models.items()}
            for name, p in predictions.items():
                bins = np.minimum((p * BINS).astype(np.int64), BINS - 1)
                h = histograms[name]
                h += np.bincount(BINS * groups + bins, minlength=h.size).reshape(
                    h.shape
                )
            if not (out / f"{eid}.json").exists():
                future = pool.submit(
                    evaluate,
                    dict(pairs=pairs, cells=ids, stereo=stereo),
                    data.geometry[ids],
                    d,
                    truth,
                    predictions,
                )
                pending[future] = eid
                if len(pending) >= 10:
                    drain()
        while pending:
            drain()
    reports = {
        str(eid): json.loads((out / f"{eid}.json").read_text())
        for eid in meta["events"]
    }
    pairs = {}
    for key in RUNS:
        pairs[key] = Counter()
        for row in reports.values():
            pairs[key].update(row[key]["counts_2d"])
    save_json(
        out / "summary.json",
        dict(
            **meta,
            tracking=summarize(reports),
            axial=pairs,
            edges={
                key: dict(
                    all=operating_points(h.sum(axis=0)),
                    types={
                        typ: operating_points(kind)
                        for typ, kind in zip(("AA", "AS", "SS"), h)
                    },
                )
                for key, h in histograms.items()
            },
        ),
    )
    print("completed", len(reports), flush=True)


if __name__ == "__main__":
    main()
