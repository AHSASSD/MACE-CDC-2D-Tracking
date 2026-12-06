"""Measure whether low-score AA breaks concentrate across stereo superlayers."""

from collections import Counter, defaultdict
import json

import numpy as np
import torch

from validate_stereo_community_rescue import (
    RUNS,
    JointEventDataset,
    JointInteractionNetwork,
    base,
    save_json,
    score,
    sha,
)


def largest_axial(axial, pairs):
    parent = list(range(len(axial)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs.T:
        parent[root(a)] = root(b)
    return max(Counter(root(i) for i in np.flatnonzero(axial)).values(), default=0)


def geometry_blocks(geo):
    radius = np.linalg.norm(geo[:, :2], axis=1).round(2)
    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    layers = sorted(set(zip(radius.tolist(), stereo.tolist())))
    blocks = []
    by_radius = {}
    for r, kind in layers:
        if not blocks or blocks[-1]["stereo"] != kind:
            blocks.append(dict(stereo=kind, radii=[]))
        blocks[-1]["radii"].append(r)
        by_radius[r] = len(blocks) - 1
    return blocks, np.array([by_radius[r] for r in radius])


def main():
    torch.set_num_threads(2)
    root = base.probe.DATA_ROOT.parent
    train = root / "joint_training"
    source = train / "weak_bridge_single_fragment_fresh_20261206"
    manifest = json.loads((source / "contract.json").read_text())
    ds = JointEventDataset(root / "joint_event_dataset_noise_20261203", "test")
    index = {e: i for i, e in enumerate(ds.ids)}
    weight = train / RUNS["shared_after"] / "best_interaction_network_joint_no_time.pth"
    if sha(weight) != manifest["weights"][0]:
        raise ValueError("Superlayer audit requires the original scoring checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = base.probe.init_model(
        JointInteractionNetwork(chunk_size=65536), weight, device
    )
    blocks, block_by_cell = geometry_blocks(ds.geometry)
    counts, distance_bins, targets = defaultdict(Counter), defaultdict(Counter), []
    cut = 0.575
    for n, e in enumerate(manifest["events"], 1):
        row = json.loads((source / f"test_event_{e}.json").read_text())
        g = ds[index[e]]
        cells, stereo, owner = (x.numpy() for x in (g.cell_id, g.stereo, g.truth))
        pair = g.edge_index[:, : g.num_edges // 2].numpy()
        if not np.array_equal(
            pair, g.edge_index[:, g.num_edges // 2 :].flip(0).numpy()
        ):
            raise ValueError("Unexpected candidate ordering")
        p = score(model, g.to(device), device)
        a, b = pair
        true = (owner[a] >= 0) & (owner[a] == owner[b])
        aa = ~stereo[a] & ~stereo[b]
        cross = block_by_cell[cells[a]] != block_by_cell[cells[b]]
        dist = np.linalg.norm(
            ds.geometry[cells[a], :2] - ds.geometry[cells[b], :2], axis=1
        )
        high = p >= cut
        for name, mask in (("cross", cross), ("within", ~cross)):
            used = true & aa & mask
            counts[name].update(
                n=int(used.sum()),
                retained=int((used & high).sum()),
                distance_sum=float(dist[used].sum()),
            )
            for low, upper in zip(range(0, 200, 10), range(10, 210, 10)):
                in_bin = used & (dist >= low) & (dist < upper)
                distance_bins[low][name + "_n"] += int(in_bin.sum())
                distance_bins[low][name + "_retained"] += int((in_bin & high).sum())
        for t in row["low"]:
            hits = np.flatnonzero(owner == t)
            local = np.searchsorted(hits, pair[:, true & (owner[a] == t)])
            mask = true & (owner[a] == t)
            own_a = ~stereo[hits]
            ax, inter, pass_cut = aa[mask], cross[mask], high[mask]
            need = max(5, (int(own_a.sum()) + 1) // 2)
            sizes = {
                name: largest_axial(own_a, local[:, edge])
                for name, edge in (
                    ("threshold", ax & pass_cut),
                    ("restore_cross", ax & (pass_cut | inter)),
                    ("restore_within", ax & (pass_cut | ~inter)),
                    ("raw_AA", ax),
                    ("include_stereo", pass_cut),
                )
            }
            if not sizes["threshold"] < need <= sizes["raw_AA"]:
                raise ValueError(
                    f"Track {e}/{t} no longer reproduces scoring-break definition"
                )
            targets.append(
                dict(
                    event=e,
                    track=t,
                    axial=int(own_a.sum()),
                    need=need,
                    sizes=sizes,
                    axial_blocks=len(np.unique(block_by_cell[cells[hits[own_a]]])),
                )
            )
        if n % 50 == 0:
            print(n, len(targets), flush=True)
    outcome = Counter()
    for t in targets:
        a, b, s = (
            t["sizes"][k] >= t["need"]
            for k in ("restore_cross", "restore_within", "include_stereo")
        )
        outcome[
            (
                ("both_sufficient" if b else "cross_only")
                if a
                else ("within_only" if b else "needs_both")
            )
        ] += 1
        outcome["stereo_path_sufficient"] += int(s)
        outcome["single_axial_block"] += int(t["axial_blocks"] == 1)
    save_json(
        source / "axial_superlayer_gap_audit.json",
        dict(
            events=manifest["events"],
            weight=sha(weight),
            cut=cut,
            blocks=blocks,
            edge_counts=counts,
            distance_bins=distance_bins,
            outcomes=outcome,
            targets=targets,
        ),
    )
    print(counts, outcome, flush=True)


if __name__ == "__main__":
    main()
