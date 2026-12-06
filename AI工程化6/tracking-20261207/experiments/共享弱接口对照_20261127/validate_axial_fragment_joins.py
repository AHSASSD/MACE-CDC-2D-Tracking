"""Compare stereo-guided whole-fragment proposals under the AA gap audit."""

import argparse

import numpy as np
from scipy.sparse.csgraph import connected_components

from validate_fragment_gap_ca import evaluate as evaluate_gap
from validate_shared_axial_bridges import base
from validate_shared_axial_only import main as run_comparison
from validate_stereo_guided_joins import nominations


def nominate_fragments(f, geo, p, q, free):
    pairs = f["pairs"]
    n = len(free)
    matrices = [np.zeros((n, n), dtype=np.float32) for _ in range(2)]
    for m, scores in zip(matrices, (p, q)):
        m[tuple(pairs)] = m[tuple(pairs[::-1])] = scores
    if (free & ~f["stereo"]).sum() < 5 or (free & f["stereo"]).sum() < 2:
        return {}, 0
    proposed = nominations(dict(f, p=p), geo, *matrices, free)
    edges = np.full((n, n), -1, dtype=np.int32)
    edges[tuple(pairs)] = edges[tuple(pairs[::-1])] = np.arange(len(p))
    accepted = {}
    for hits, (priority, stereo_support) in proposed.items():
        bracket = np.ix_(hits, hits)
        ordinary, shared = (m[bracket] for m in matrices)
        present = edges[bracket] >= 0
        strong = ordinary >= 0.575
        components, labels = connected_components(strong, directed=False)
        if components <= 1:
            continue
        crossing = (
            present
            & (labels[:, None] != labels)
            & ((ordinary >= 0.05) | (shared >= 0.45))
        )
        if (
            connected_components(strong | crossing, directed=False, return_labels=False)
            != 1
        ):
            continue
        # Keep one representative bridge for the offline truth audit. The
        # hypothesis can use more than one weak connection during nomination.
        support = 0.65 * ordinary + 0.35 * shared
        row, col = np.unravel_index(
            np.argmax(np.where(crossing, support, -1.0)), support.shape
        )
        edge = int(edges[hits[row], hits[col]])
        accepted[hits] = (priority + 0.55 * stereo_support + 0.07 * len(hits), edge)
    return accepted, len(proposed)


def evaluate(f, geo, d, truth, p, q):
    return evaluate_gap(f, geo, d, truth, p, q, proposer=nominate_fragments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    root = base.probe.DATA_ROOT.parent / "joint_training"
    exclusions = [
        root / x / "contract.json"
        for x in (
            "shared_axial_only_20261204",
            "shared_conflict_split_20261204",
            "shared_hit_release_20261204/pilot",
        )
    ]
    name = "axial_fragment_joins_20261204"
    if args.replicate:
        exclusions.append(root / name / "contract.json")
    run_comparison(
        evaluate,
        name + ("_replication" if args.replicate else ""),
        16 if args.replicate else 8,
        2026120487 if args.replicate else 2026120482,
        exclusions,
    )
