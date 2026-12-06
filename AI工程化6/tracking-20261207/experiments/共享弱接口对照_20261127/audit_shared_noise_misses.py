"""Attribute missed tracks with observed-hit and pre-dead-time oracle checks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

from compare_blended_edge_graphs import base, matched_ids, observed, reconstruct
from common import (
    JointEventDataset,
    JointInteractionNetwork,
    build_graph,
    save_json,
    sha,
)
from evaluate_learned_noise_gate import score
import evaluate_noise_stress as stress
from two_stage_core import fit_2d_circle


def oracle(aa, ss, geo, drift, cells):
    if len(aa) < 5 or len(np.unique(cells[ss])) < 2:
        return "insufficient_hits"
    circle = fit_2d_circle(*geo[aa, :2].T, drift[aa])
    if circle is None:
        return "axial_fit_failed"
    residual = (
        np.abs(np.linalg.norm(geo[aa, :2] - circle[:2], axis=1) - circle[2]) - drift[aa]
    )
    if np.sqrt(np.mean(residual**2)) > 1.5:
        return "axial_fit_failed"
    support = np.stack([np.repeat(aa, len(ss)), np.tile(ss, len(aa))])
    candidate = dict(fit=circle, indices=aa.tolist() + ss.tolist())
    coarse = base.probe.coarse
    proposals = coarse.propose(
        [candidate], geo, drift, cells, support, np.ones(support.shape[1]), refine=False
    )
    tracks, _ = coarse.select([candidate], proposals, geo, cells, "guarded_loose")
    hits = np.asarray(tracks[0]["confirmed_stereo_indices"], dtype=int)
    if len(np.unique(cells[hits])) >= 2:
        return "supported"
    return (
        proposals[0]["status"]
        if not proposals[0]["hypotheses"]
        else "stereo_oracle_confirmation_failed"
    )


def largest(aa, pairs, use):
    graph = coo_matrix((np.ones(use.sum()), pairs[:, use]), shape=(len(aa), len(aa)))
    _, labels = connected_components(graph, directed=False)
    return int(np.unique(labels[aa], return_counts=True)[1].max(initial=0))


def audit(pre, visible, shared, geom, pairs, probabilities):
    probe = base.probe
    cells, hits, drift, truth = visible
    raw_cells, raw_drift, raw_truth = pre
    geo = geom[cells]
    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    raw_geo = geom[raw_cells]
    raw_stereo = np.linalg.norm(raw_geo[:, 2:4], axis=1) > 1e-9
    f = dict(cells=cells, stereo=stereo, pairs=pairs)
    p = probabilities[-1]
    tracks = reconstruct(f, geo, drift, p)
    found = matched_ids(tracks, truth, stereo, cells)
    stable = (
        found
        if len(probabilities) == 1
        else matched_ids(
            reconstruct(f, geo, drift, probabilities[0]), truth, stereo, cells
        )
    )
    _, found_2d = probe.score_tracks(tracks, truth, stereo, probe.DEFAULT_CONFIG)
    reconstructed_owner = {i: j for j, tr in enumerate(tracks) for i in tr["indices"]}
    shared_by_track = defaultdict(list)
    lookup = {int(h): i for i, h in enumerate(hits)}
    for h, t in shared:
        shared_by_track[int(t)].append(lookup[int(h)])
    raw_track_cells = {
        int(t): set(raw_cells[raw_truth == t]) for t in np.unique(raw_truth) if t >= 0
    }
    misses = {}
    eligibility = Counter()
    for tid, footprint in raw_track_cells.items():
        original = raw_truth == tid
        before_a = np.flatnonzero(original & ~raw_stereo)
        before_s = np.flatnonzero(original & raw_stereo)
        if len(before_a) < 5 or len(np.unique(raw_cells[before_s])) < 2:
            continue
        eligibility["before"] += 1
        physical = truth == tid
        aa, ss = physical & ~stereo, physical & stereo
        n, m = int(aa.sum()), len(np.unique(cells[ss]))
        if n >= 5 and m >= 2:
            eligibility["after"] += 1
        if tid in found:
            continue
        alternative = np.asarray(shared_by_track[tid], dtype=int)
        borrowed = np.flatnonzero(physical).tolist() + alternative.tolist()
        extra_a = int((~stereo[alternative]).sum())
        extra_s = len(np.unique(cells[borrowed][stereo[borrowed]]))
        raw_axial_cells = set(raw_cells[before_a])
        rival, overlap = max(
            (
                (other, len(raw_axial_cells & other_cells))
                for other, other_cells in raw_track_cells.items()
                if other != tid
            ),
            default=(None, 0),
            key=lambda item: item[1],
        )
        status = oracle(np.flatnonzero(aa), np.flatnonzero(ss), geo, drift, cells)
        pre_fit = None
        need = max(5, (n + 1) // 2)
        true_pairs = aa[pairs].all(0)
        all_component = largest(aa, pairs, true_pairs)
        scored_component = largest(aa, pairs, true_pairs & (p >= 0.575))
        if status != "supported":
            pre_fit = oracle(before_a, before_s, raw_geo, raw_drift, raw_cells)
            if status == "insufficient_hits":
                reason = (
                    "deadtime_below_current_minimum_even_with_shared_slots"
                    if n + extra_a < 5 or extra_s < 2
                    else "deadtime_below_minimum_shared_slots_remain"
                )
            elif pre_fit == "supported":
                reason = "geometry_fails_after_deadtime"
            else:
                reason = "geometry_oracle_unresolved"
        elif tid in found_2d:
            reason = "stereo_attachment_or_selection"
        elif all_component < need:
            reason = "axial_candidate_graph_fragmented"
        elif scored_component < need:
            reason = "axial_edge_scores_fragmented"
        else:
            reason = "axial_extraction_or_hit_competition"
        misses[tid] = dict(
            reason=reason,
            observed_oracle=status,
            pre_deadtime_oracle=pre_fit,
            before_hits=[len(before_a), len(np.unique(raw_cells[before_s]))],
            after_hits=[n, m],
            shared_slots=[extra_a, extra_s],
            old_model_found=tid in stable,
            rival_track=rival,
            common_axial_cells=overlap,
            axial_cells=len(raw_axial_cells),
            largest_true_aa=all_component,
            largest_scored_aa=scored_component,
            axial_hits_assigned_elsewhere=sum(
                i in reconstructed_owner for i in np.flatnonzero(aa)
            ),
        )
    return dict(
        eligible=eligibility,
        matched=len(found),
        baseline_matched=len(stable),
        missed=misses,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-synthetic", action="store_true")
    parser.add_argument(
        "--stable",
        action="store_true",
        help="Audit epoch 24 with the standard two-stage decoder",
    )
    args = parser.parse_args()
    probe = base.probe
    torch.set_num_threads(2)
    root = probe.DATA_ROOT.parent
    out = root / "joint_training/shared_noise_audit_20261204"
    data = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    paths = [
        root
        / "joint_training/joint_with_d_noise_20261203/best_interaction_network_joint_no_time.pth",
        out / "best_interaction_network_joint_no_time.pth",
    ]
    if args.stable:
        paths = paths[:1]
    rng = np.random.default_rng(2026120407)
    plan = []
    for shard in range(10):
        ids = sorted(eid for eid in data.ids if eid // 1000 == shard)
        plan.append(set(map(int, rng.choice(ids, 20, replace=False))))
    files = sorted(stress.ROOT.glob("CDCSimHit_randomhits_*.csv"))
    assert len(files) == len(plan)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        probe.init_model(JointInteractionNetwork(chunk_size=65536), path, device)
        for path in paths
    ]
    results, pending = {}, {}

    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for job in done:
            results[pending.pop(job)] = job.result()
        if len(results) % 20 < len(done):
            print("audited", len(results), flush=True)

    with ProcessPoolExecutor(
        max_workers=6, initializer=base.budget.make_worker
    ) as pool:
        for file, ids in zip(files, plan):
            for eid, raw in sorted(stress.read_events(file, ids).items()):
                signal = raw.loc[~raw.IsNoiseInjected]
                _, _, shared = observed(signal)
                raw = signal.loc[
                    signal.Good & signal.CreatProc.eq("ExtendedDecayWithSpin")
                ]
                pre = tuple(
                    raw[key].to_numpy(typ)
                    for key, typ in zip(("CellID", "d", "TrkID"), (int, float, int))
                )
                with np.load(data.root / "events" / f"event_{eid:05d}.npz") as item:
                    keep = item["truth"] >= 0 if args.without_synthetic else slice(None)
                    visible = tuple(
                        item[k][keep] for k in ("cell_id", "hit_id", "d", "truth")
                    )
                g = build_graph(
                    *[visible[i] for i in (0, 2, 1)], data.geometry, visible[3], eid
                )
                pairs = g.edge_index[:, : g.num_edges // 2].numpy()
                g = g.to(device)
                probability = [score(model, g, device) for model in models]
                pending[
                    pool.submit(
                        audit, pre, visible, shared, data.geometry, pairs, probability
                    )
                ] = eid
                if len(pending) >= 10:
                    drain()
        while pending:
            drain()
    counts, eligible = Counter(), Counter()
    for record in results.values():
        eligible.update(record["eligible"])
        counts.update(m["reason"] for m in record["missed"].values())
    assert len(results) == 200
    assert sum(counts.values()) == eligible["before"] - sum(
        v["matched"] for v in results.values()
    )
    meta = json.loads(
        paths[-1].with_name("best_model_selection.json").read_text(encoding="utf8")
    )
    prefix = "epoch24_standard_" if args.stable else ""
    suffix = "_without_synthetic" if args.without_synthetic else ""
    save_json(
        out / f"{prefix}miss_attribution{suffix}.json",
        dict(
            epoch=meta["epoch"],
            weights=[sha(p) for p in paths],
            events=results,
            eligible=eligible,
            counts=counts,
        ),
    )
    print(counts, eligible, flush=True)


if __name__ == "__main__":
    main()
