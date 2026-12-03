import argparse, json, sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import numpy as np
import torch

root = Path.cwd()
sys.path.insert(0, str(root))
sys.path.insert(
    0, str(next((root / "experiments").glob("*/compare_blended_edge_graphs.py")).parent)
)
from compare_blended_edge_graphs import reconstruct, matched_ids, base
from common import (
    JointEventDataset,
    JointInteractionNetwork,
    build_graph,
    save_json,
    sha,
)
from evaluate_learned_noise_gate import score
from evaluate_g_deadtime import observed, read_events


def compare(f, geo, d, truth, prob):
    p = base.probe
    out = []
    for probs in prob:
        tracks = reconstruct(f, geo, d, probs)
        aa, ids = p.score_tracks(tracks, truth, f["stereo"], p.DEFAULT_CONFIG)
        out.append(
            (
                aa,
                p.seeds(tracks, truth, f["stereo"], f["cells"]),
                set(ids),
                matched_ids(tracks, truth, f["stereo"], f["cells"]),
            )
        )
    return [
        out[0][:2],
        out[1][:2],
        [(len(out[1][k] - out[0][k]), len(out[0][k] - out[1][k])) for k in (2, 3)],
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Compare the baseline and noisy fine-tune with a fixed decoder"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--without-synthetic",
        action="store_true",
        help="Remove only synthetic hits after physical dead-time replay",
    )
    modes.add_argument("--g-export", choices=["smeared", "unsmeared"])
    parser.add_argument(
        "--verify-smeared",
        action="store_true",
        help="Check parity against G:/smeared and skip inference",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = JointEventDataset(
        next(root.glob("joint_event_dataset_noise_20261203")), "test"
    )
    out = root / "joint_training" / "joint_with_d_noise_20261203"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = [
        root
        / "joint_training"
        / "local_evaluation_epoch126_20261107"
        / "best_interaction_network_joint_no_time.pth",
        out / "best_interaction_network_joint_no_time.pth",
    ]
    models = [
        base.probe.init_model(JointInteractionNetwork(chunk_size=65536), path, device)
        for path in paths
    ]
    rng = np.random.default_rng(20261203)
    ids = sorted(rng.choice(len(data), 150, replace=False))
    external = {}
    if args.g_export or args.verify_smeared:
        export = Path("G:/") / (args.g_export or "smeared")
        sample = {data.ids[i] for i in ids}
        for file in sorted(export.glob("CDCSimHit_*.csv")):
            left, right = map(int, file.stem.split("_evt")[1].split("_"))
            chosen = sample.intersection(range(left, right + 1))
            if not chosen:
                continue
            for eid, raw in read_events(file, chosen).items():
                frame, _, _ = observed(raw)
                external[eid] = (
                    frame.CellID.to_numpy(np.int64),
                    frame.d.to_numpy(float),
                    frame.HitID.to_numpy(np.int64),
                    frame.TrkID.to_numpy(np.int64),
                )
        assert set(external) == sample
    if args.verify_smeared:
        for eid, arrays in external.items():
            with np.load(data.root / "events" / f"event_{eid:05d}.npz") as inp:
                keep = inp["truth"] >= 0
                for key, array in zip(("cell_id", "d", "hit_id", "truth"), arrays):
                    assert np.array_equal(inp[key][keep], array), (eid, key)
        print("G:/smeared exact parity", len(external), flush=True)
        return
    rows = {}
    pending = {}

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for task in done:
            rows[pending.pop(task)] = task.result()
        if len(rows) % 25 == 0:
            print("evaluated", len(rows), flush=True)

    with ProcessPoolExecutor(
        max_workers=6, initializer=base.budget.make_worker
    ) as workers:
        for idx in ids:
            eid = data.ids[int(idx)]
            if external:
                cells, drift, hits, truth = external[eid]
            else:
                with np.load(data.root / "events" / f"event_{eid:05d}.npz") as inp:
                    keep = inp["truth"] >= 0 if args.without_synthetic else slice(None)
                    cells, drift, hits, truth = (
                        inp[k][keep] for k in ("cell_id", "d", "hit_id", "truth")
                    )
            g = build_graph(cells, drift, hits, data.geometry, truth, eid)
            half = g.num_edges // 2
            pairs = g.edge_index[:, :half].numpy()
            assert np.array_equal(pairs, g.edge_index[:, half:].flip(0).numpy())
            cells, stereo, truth = g.cell_id.numpy(), g.stereo.numpy(), g.truth.numpy()
            g = g.to(device)
            prob = [score(model, g, device) for model in models]
            f = dict(pairs=pairs, cells=cells, stereo=stereo)
            pending[
                workers.submit(compare, f, data.geometry[cells], drift, truth, prob)
            ] = int(g.event_id)
            if len(pending) >= 10:
                drain()
        while pending:
            drain()
    metrics = {}
    draw = rng.integers(0, len(rows), (10000, len(rows)))
    for k, name in enumerate(("axial", "coarse_3d")):
        control, tuned = [Counter() for _ in range(2)]
        for row in rows.values():
            control.update(row[0][k])
            tuned.update(row[1][k])
        fields = (
            "matched_tracks",
            "truth_tracks",
            "fake_candidates",
            "output_candidates",
        )
        arrays = np.array(
            [
                [[r[arm][k].get(f, 0) for f in fields] for arm in (0, 1)]
                for r in rows.values()
            ]
        )
        boot = arrays[draw].sum(1)
        rates = boot[:, :, [0, 2]] / boot[:, :, [1, 3]]
        metrics[name] = dict(
            baseline=control,
            finetuned=tuned,
            gained_lost=np.array([r[2][k] for r in rows.values()]).sum(0).tolist(),
            ci_pp=np.quantile(
                100 * (rates[:, 1] - rates[:, 0]), [0.025, 0.975], axis=0
            ).T.tolist(),
        )
    report = dict(
        event_ids=sorted(rows),
        epoch=json.loads(
            (out / "best_model_selection.json").read_text(encoding="utf8")
        )["epoch"],
        weights=[sha(p) for p in paths],
        metrics=metrics,
    )
    suffix = (
        f"_g_{args.g_export}"
        if args.g_export
        else "_without_synthetic" if args.without_synthetic else ""
    )
    name = f"paired_tracking_test_150{suffix}.json"
    save_json(out / name, report)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
