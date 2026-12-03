"""Two-pass axial tracking and stereo hit attachment."""

import numpy as np
import torch
from types import SimpleNamespace as Data
from .axial import run_two_pass

DEFAULT_CONFIG = dict(
    strict_threshold=0.70,
    relaxed_threshold=0.575,
    strict_rms=1.0,
    relaxed_rms=1.5,
    as_threshold=0.70,
    assignment_margin=0.10,
    ss_threshold=0.70,
    weak_as_threshold=0.45,
    assisted_threshold=0.65,
    geometry_tolerance_mm=2.0,
    min_axial_hits=5,
    scoring_purity=0.80,
    scoring_completeness=0.50,
    min_stereo_truth_hits=3,
    stereo_scoring_purity=0.80,
    stereo_scoring_completeness=0.50,
)


def undirected_predictions(edge_index, probabilities):
    edges = np.asarray(edge_index)
    n = edges.shape[1] // 2
    if edges.shape[1] != 2 * n or not np.array_equal(edges[:, :n], edges[::-1, n:]):
        raise ValueError("Unexpected bidirectional graph ordering")
    return edges[:, :n].copy(), (probabilities[:n] + probabilities[n:]) / 2


def axial_two_pass(geometry, drift, pairs, p):
    axial = np.flatnonzero(np.linalg.norm(geometry[:, 2:4], axis=1) <= 1e-9)
    mapping = np.full(len(geometry), -1, dtype=np.int64)
    mapping[axial] = np.arange(len(axial))
    keep = (mapping[pairs[0]] >= 0) & (mapping[pairs[1]] >= 0)
    data = Data(
        wire_x=torch.tensor(geometry[axial, 0], dtype=torch.float64),
        wire_y=torch.tensor(geometry[axial, 1], dtype=torch.float64),
        drift_d=torch.tensor(drift[axial], dtype=torch.float64),
        edge_index=torch.tensor(mapping[pairs[:, keep]], dtype=torch.long),
        num_nodes=len(axial),
    )
    tracks, diagnostics = run_two_pass(
        data, None, None, None, 0.70, 0.575, probabilities=p[keep]
    )
    for track in tracks:
        track["indices"] = axial[track["indices"]].tolist()
    return tracks, diagnostics


def circle_wire_lower_bound(circle, geometry):
    """Necessary XY compatibility over the complete finite wire, not a 3D fit."""
    center = np.asarray(circle[:2])
    radius = circle[2]
    half = geometry[:, 2:4] * geometry[:, 5:6] / 2
    start = geometry[:, :2] - half
    delta = 2 * half
    fraction = np.clip(
        ((center - start) * delta).sum(1) / np.maximum((delta * delta).sum(1), 1e-20),
        0,
        1,
    )
    rmin = np.linalg.norm(start + fraction[:, None] * delta - center, axis=1)
    rmax = np.maximum(
        np.linalg.norm(start - center, axis=1),
        np.linalg.norm(start + delta - center, axis=1),
    )
    return np.maximum(np.maximum(rmin - radius, radius - rmax), 0)


def unique_support(values, cell_ids, threshold):
    return np.array([len(np.unique(cell_ids[row >= threshold])) for row in values])


def assign_unique(scores, threshold, margin):
    if not scores.shape[1]:
        return np.full(len(scores), -1, dtype=int)
    best = np.argmax(scores, axis=1)
    top = scores[np.arange(len(scores)), best]
    second = (
        np.partition(scores, -2, axis=1)[:, -2]
        if scores.shape[1] > 1
        else np.zeros(len(scores))
    )
    return np.where((top >= threshold) & (top - second >= margin), best, -1)


def attach_stereo(tracks, geometry, drift, cells, pairs, p, config):
    result = [dict(t, indices=list(t["indices"])) for t in tracks]
    stereo = np.flatnonzero(np.linalg.norm(geometry[:, 2:4], axis=1) > 1e-9)
    if not len(stereo) or not result:
        return result, dict(
            direct_assignments=0,
            ss_assisted_assignments=0,
            unassigned_stereo=len(stereo),
        )
    matrix = np.zeros((len(geometry), len(geometry)), dtype=np.float32)
    matrix[pairs[0], pairs[1]] = p
    matrix[pairs[1], pairs[0]] = p
    direct = np.zeros((len(stereo), len(result)), dtype=np.float32)
    weak = np.zeros_like(direct, dtype=bool)
    compatible = np.zeros_like(direct, dtype=bool)
    as_mean = np.zeros_like(direct)
    for t, track in enumerate(result):
        aa = np.asarray(track["indices"])
        values = matrix[np.ix_(stereo, aa)]
        mean = np.sort(values, axis=1)[:, -2:].mean(1)
        compatible[:, t] = (
            circle_wire_lower_bound(track["fit"], geometry[stereo])
            <= drift[stereo] + config["geometry_tolerance_mm"]
        )
        strong = unique_support(values, cells[aa], config["as_threshold"]) >= 2
        weak[:, t] = unique_support(values, cells[aa], config["weak_as_threshold"]) >= 1
        direct[:, t] = np.where(strong & compatible[:, t], mean, 0)
        as_mean[:, t] = mean
    owner = assign_unique(direct, config["as_threshold"], config["assignment_margin"])
    seeds = owner.copy()  # One bounded pass; no iterative SS flooding.
    assisted = np.zeros_like(direct)
    for t in range(len(result)):
        seeds_t = stereo[seeds == t]
        if len(seeds_t) < 2:
            continue
        values = matrix[np.ix_(stereo, seeds_t)]
        ss_mean = np.sort(values, axis=1)[:, -2:].mean(1)
        supported = unique_support(values, cells[seeds_t], config["ss_threshold"]) >= 2
        assisted[:, t] = np.where(
            supported & weak[:, t] & compatible[:, t],
            0.75 * as_mean[:, t] + 0.25 * ss_mean,
            0,
        )
    secondary = assign_unique(
        assisted, config["assisted_threshold"], config["assignment_margin"]
    )
    fill = (owner < 0) & (secondary >= 0)
    owner[fill] = secondary[fill]
    for t, track in enumerate(result):
        track["stereo_indices"] = stereo[owner == t].tolist()
        track["indices"].extend(track["stereo_indices"])
    return result, dict(
        direct_assignments=int((seeds >= 0).sum()),
        ss_assisted_assignments=int(fill.sum()),
        unassigned_stereo=int((owner < 0).sum()),
    )
