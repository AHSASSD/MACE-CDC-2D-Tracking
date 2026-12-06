"""Evaluate independent stereo evidence for each side of an axial gap."""

import argparse
from itertools import combinations

import numpy as np
from scipy.sparse.csgraph import connected_components

from validate_axial_fragment_joins import nominate_fragments
from validate_fragment_gap_ca import passes_strict_confirmation, recover
from validate_shared_axial_bridges import additive, base, matched_ids, reconstruct
from validate_shared_axial_only import main as run_comparison


def independent_confirmation(
    track, f, geo, d, ordinary, *, demand, as_cut, residual_cut
):
    stereo = f["stereo"]
    cells = f["cells"]
    aa = np.asarray([i for i in track["indices"] if not stereo[i]])
    ss = np.asarray(track["confirmed_stereo_indices"])
    _, labels = connected_components(ordinary[np.ix_(aa, aa)] >= 0.575, directed=False)
    groups = [aa[labels == label] for label in np.unique(labels)]
    if len(groups) < 2:
        return False
    # Each fragment needs separate stereo wire measurements and AS evidence
    # from all its axial hits, including a fragment consisting of one hit.
    supports = []
    for group in groups:
        votes = ordinary[np.ix_(group, ss)] >= as_cut
        if not votes.any(axis=1).all():
            return False
        supports.append(votes.any(axis=0))
    for h in track["coarse_3d"]["hypotheses"]:
        residual = (
            base.probe.coarse._geometry.distances(
                track["fit"], [h["z0"], h["pitch"]], h["arc"], geo[ss]
            )
            - d[ss]
        )
        inliers = np.abs(residual) <= residual_cut
        wires = [set(cells[ss[support & inliers]]) for support in supports]
        # Hall's condition with each group requiring multiple distinct wires.
        if all(
            len(set.union(*subset)) >= n * demand
            for n in range(1, len(wires) + 1)
            for subset in combinations(wires, n)
        ):
            return True
    return False


def fake_cause(track, truth, stereo, cells):
    aa = np.asarray([i for i in track["indices"] if not stereo[i]])
    ss = np.asarray(track["confirmed_stereo_indices"])
    owners, counts = np.unique(truth[aa], return_counts=True)
    lead = int(counts.argmax())
    owner, n = owners[lead], counts[lead]
    own = truth == owner
    if owner < 0:
        return "noise_dominant"
    if n / len(aa) < 0.8:
        return "mixed_axial"
    if (own & ~stereo).sum() < 5 or len(np.unique(cells[own & stereo])) < 2:
        return "ineligible_truth"
    if n / (own & ~stereo).sum() < 0.5:
        return "incomplete_axial"
    good = ss[truth[ss] == owner]
    if len(np.unique(cells[good])) < 2 or len(good) / len(ss) < 0.8:
        return "mixed_stereo"
    return "matched"


def evaluate(f, geo, d, truth, p, q):
    stereo, cells = f["stereo"], f["cells"]
    baseline = reconstruct(f, geo, d, p)
    candidates, _, _ = recover(f, geo, d, p, q, baseline, proposer=nominate_fragments)
    strict = [t for t in candidates if passes_strict_confirmation(t)]
    matrix = np.zeros((len(cells), len(cells)), dtype=np.float32)
    pairs = f["pairs"]
    matrix[tuple(pairs)] = matrix[tuple(pairs[::-1])] = p
    modes = dict(standard=baseline, gap_strict=additive(baseline, strict))
    for name, demand, as_cut, residual_cut in (
        ("independent", 2, 0.60, 1.5),
        ("independent_tight", 2, 0.72, 1.0),
    ):
        accepted = [
            t
            for t in strict
            if independent_confirmation(
                t,
                f,
                geo,
                d,
                matrix,
                demand=demand,
                as_cut=as_cut,
                residual_cut=residual_cut,
            )
        ]
        modes[name] = additive(baseline, accepted)
    result = {}
    for name, tracks in modes.items():
        joined = [t for t in tracks if t.get("stage") == "gap_ca"]
        result[name] = dict(
            counts=base.probe.seeds(tracks, truth, stereo, cells),
            ids=sorted(matched_ids(tracks, truth, stereo, cells)),
            bridges=len(joined),
            addition_causes=[fake_cause(t, truth, stereo, cells) for t in joined],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    root = base.probe.DATA_ROOT.parent / "joint_training"
    name = "fragment_gap_false_control_20261204"
    exclusions = [
        root / path / "contract.json"
        for path in (
            "shared_axial_only_20261204",
            "shared_conflict_split_20261204",
            "shared_hit_release_20261204/pilot",
        )
    ]
    if args.replicate:
        exclusions.extend(
            root / path / "contract.json"
            for path in (
                name,
                "axial_fragment_joins_20261204_replication",
                "fragment_gap_ca_relaxed_20261204_replication",
            )
        )
    run_comparison(
        evaluate,
        name + ("_replication" if args.replicate else ""),
        16 if args.replicate else 8,
        2026120494 if args.replicate else 2026120482,
        exclusions,
    )
