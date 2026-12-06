"""Nominate transverse roads from two independently supported axial segments."""

import numpy as np

from validate_bridge_arc_consensus import matrix, tangent_circles, tangent_lines_as_arcs


def fragment_pair_roads(f, geo, drift, p, q, free):
    pairs, cells, stereo = (f[k] for k in ("pairs", "cells", "stereo"))
    ids = np.flatnonzero(free & ~stereo)
    if len(ids) < 5:
        return {}, 0
    xy = geo[ids, :2]
    d = drift[ids]
    strength = matrix(np.maximum(p, 0.90 * q), pairs, len(geo))[np.ix_(ids, ids)]
    a, b = np.triu_indices(len(ids), 1)
    chords = xy[b] - xy[a]
    lengths = np.linalg.norm(chords, axis=1)
    keep = (strength[a, b] >= 0.65) & (lengths >= 6) & (lengths <= 79)
    keep &= cells[ids[a]] != cells[ids[b]]
    a, b, chords, lengths = a[keep], b[keep], chords[keep], lengths[keep]
    if len(a) < 2:
        return {}, 0
    mid = (xy[a] + xy[b]) / 2
    unit = chords / lengths[:, None]
    edge_score = strength[a, b]
    pairings = []
    for j in range(len(a)):
        delta = mid - mid[j]
        span = np.linalg.norm(delta, axis=1)
        valid = (span >= 24) & (span <= 160)
        valid &= ~np.isin(a, [a[j], b[j]]) & ~np.isin(b, [a[j], b[j]])
        along = delta / np.maximum(span, 1)[:, None]
        first = along @ unit[j]
        second = np.einsum("ij,ij->i", along, unit)
        # Curved segments can point away from each other. For one circular arc,
        # their tangents still have similar absolute angular offsets to the chord.
        mismatch = np.abs(np.abs(first) - np.abs(second))
        candidates = np.flatnonzero(
            valid
            & (mismatch <= 0.42)
            & (np.abs(first) >= 0.33)
            & (np.abs(second) >= 0.33)
        )
        merit = (
            0.45 * (edge_score[j] + edge_score[candidates])
            - mismatch[candidates]
            - 0.002 * span[candidates]
        )
        for k in np.argsort(-merit, kind="stable")[:4]:
            h = int(candidates[k])
            pairings.append((float(merit[k]), min(j, h), max(j, h)))

    roads, states, used = {}, 0, set()
    endpoint_uses = np.zeros(len(ids), dtype=int)
    has_local_edge = strength.max(1) >= 0.53
    for _, i, j in sorted(pairings, key=lambda x: (-x[0], x[1], x[2])):
        ends = np.array([a[i], b[i], a[j], b[j]])
        if (i, j) in used or np.max(endpoint_uses[ends]) >= 5:
            continue
        used.add((i, j))
        endpoint_uses[ends] += 1
        trials = []
        for omitted in range(4):
            k = np.delete(ends, omitted)
            trials.extend(tangent_circles(xy[k], d[k]))
        trials.extend(tangent_lines_as_arcs(xy[ends[:2]], d[ends[:2]]))
        for center, radius in trials:
            states += 1
            delta = xy - center
            error = np.abs(np.abs(np.linalg.norm(delta, axis=1) - radius) - d)
            if np.max(error[ends]) > 1.6:
                continue
            good = np.flatnonzero((error <= 1.6) & has_local_edge)
            if len(good) < 5:
                continue
            phase = np.arctan2(delta[good, 1], delta[good, 0])
            order = np.argsort(phase, kind="stable")
            phase = phase[order]
            gaps = np.diff(np.r_[phase, phase[0] + 2 * np.pi]) * radius
            pivot = int(np.argmax(gaps)) + 1
            path = np.roll(good[order], -pivot)
            gaps = np.roll(gaps, -pivot)[:-1]
            for segment in np.split(path, np.flatnonzero(gaps > 135) + 1):
                if len(segment) < 5 or not np.isin(ends, segment).all():
                    continue
                order = np.lexsort((error[segment], ~np.isin(segment, ends)))
                ordered = segment[order]
                _, unique = np.unique(cells[ids[ordered]], return_index=True)
                hits = ordered[unique]
                if len(hits) < 5 or not np.isin(ends, hits).all():
                    continue
                key = tuple(sorted(map(int, ids[hits])))
                score = min(10, len(hits)) + 2.4 * float(
                    np.exp(-0.5 * error[hits] ** 2).mean()
                )
                score += 0.40 * (edge_score[i] + edge_score[j])
                if key not in roads or score > roads[key][0]:
                    roads[key] = float(score), None
        if len(used) >= 70:
            break
    retained = {}
    for hits in sorted(roads, key=lambda h: (-roads[h][0], h)):
        if any(
            len(set(hits).intersection(prior)) >= 0.9 * max(len(hits), len(prior))
            for prior in retained
        ):
            continue
        retained[hits] = roads[hits]
        if len(retained) == 48:
            break
    return retained, states
