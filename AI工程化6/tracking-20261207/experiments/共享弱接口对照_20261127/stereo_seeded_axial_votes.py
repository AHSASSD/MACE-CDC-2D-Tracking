"""Propose transverse circles without requiring a low-score AA bridge."""

import numpy as np

from validate_bridge_arc_consensus import matrix, tangent_circles, tangent_lines_as_arcs


def stereo_groups(strength, aa, ss, cells, geo):
    if len(ss) < 2 or len(aa) < 5:
        return []
    direct = strength[np.ix_(ss, aa)]
    eligible = (direct >= 0.46).sum(1) >= 2
    i, j = np.triu_indices(len(ss), 1)
    radial = np.linalg.norm(geo[ss, :2], axis=1)
    link = strength[ss[i], ss[j]]
    good = eligible[i] & eligible[j] & (link >= 0.73) & (cells[ss[i]] != cells[ss[j]])
    good &= np.abs(radial[i] - radial[j]) >= 1.0
    combos = []
    for k in np.flatnonzero(good):
        first, second = int(i[k]), int(j[k])
        pair = direct[[first, second]]
        close = pair.max(0) >= 0.50
        if close.sum() < 5:
            continue
        # Prefer pairs that independently cover more than one axial region.
        overlap = int((pair.min(0) >= 0.48).sum())
        quality = float(link[k] + 0.04 * min(10, close.sum()) + 0.05 * min(5, overlap))
        combos.append((quality, first, second))
    result = []
    seen = []
    for weight, i, j in sorted(combos, key=lambda item: (-item[0], item[1], item[2])):
        both = np.minimum(strength[ss[i], ss], strength[ss[j], ss])
        neighbors = np.flatnonzero(eligible & (both >= 0.69))
        neighbors = neighbors[np.argsort(-both[neighbors], kind="stable")[:3]]
        members = {int(ss[i]), int(ss[j]), *map(int, ss[neighbors])}
        if any(len(members & used) / len(members | used) > 0.75 for used in seen):
            continue
        result.append((np.asarray(sorted(members), dtype=int), weight))
        seen.append(members)
        if len(result) == 18:
            break
    return result


def bank_roads(f, geo, d, p, q, free):
    """Build arc votes across disjoint axial fragments backed by a stereo group."""
    pairs, stereo, cells = (f[k] for k in ("pairs", "stereo", "cells"))
    aa, ss = np.flatnonzero(free & ~stereo), np.flatnonzero(free & stereo)
    strength = matrix(np.maximum(p, 0.90 * q), pairs, len(geo))
    groups = stereo_groups(strength, aa, ss, cells, geo)
    if not groups:
        return {}, 0
    xy = geo[:, :2]
    quality = {}
    support_count = {}
    tried = 0
    seen = set()
    for stereo_group, group_weight in groups:
        backing = strength[np.ix_(aa, stereo_group)].max(1)
        seeds = aa[backing >= 0.48]
        if len(seeds) < 5:
            continue
        near_strength = strength[np.ix_(seeds, seeds)]
        i, j = np.triu_indices(len(seeds), 1)
        a, b = seeds[i], seeds[j]
        chord = xy[b] - xy[a]
        peak = np.linalg.norm(chord, axis=1)
        local = (near_strength[i, j] >= 0.67) & (peak >= 4.0) & (peak <= 80.0)
        local &= cells[a] != cells[b]
        rank = near_strength[i, j] - 0.002 * peak
        chosen = np.flatnonzero(local)
        chosen = chosen[np.argsort(-rank[chosen], kind="stable")[:9]]
        for k in chosen:
            u, v = int(a[k]), int(b[k])
            axis = chord[k] / peak[k]
            mid = (xy[u] + xy[v]) / 2
            dx = xy[seeds] - mid
            span = np.linalg.norm(dx, axis=1)
            facing = np.abs(dx @ axis) / np.maximum(1.0, span)
            far = (
                (span >= 21.0)
                & (span <= 165.0)
                & (facing >= 0.32)
                & ~np.isin(cells[seeds], cells[[u, v]])
            )
            options = seeds[far]
            value = (
                facing[far]
                + 0.25 * np.maximum(strength[u, options], strength[v, options])
                + 0.002 * span[far]
            )
            for w in options[np.argsort(-value, kind="stable")[:4]]:
                triplet = tuple(sorted((u, v, int(w))))
                group_key = (tuple(stereo_group), triplet)
                if group_key in seen:
                    continue
                seen.add(group_key)
                fit_seeds = tangent_circles(xy[list(triplet)], d[list(triplet)])
                if not fit_seeds:
                    fit_seeds = tangent_lines_as_arcs(xy[[u, v]], d[[u, v]])
                for center, radius in fit_seeds:
                    tried += 1
                    delta = xy[aa] - center
                    residual = np.abs(
                        np.abs(np.linalg.norm(delta, axis=1) - radius) - d[aa]
                    )
                    axial_support = strength[np.ix_(aa, list(triplet))].max(1)
                    good = (residual <= 1.85) & (
                        (backing >= 0.42) | (axial_support >= 0.65)
                    )
                    pool = np.flatnonzero(good)
                    if len(pool) < 5:
                        continue
                    phase = np.arctan2(delta[pool, 1], delta[pool, 0])
                    perm = np.argsort(phase, kind="stable")
                    phase = phase[perm]
                    gaps = np.diff(np.r_[phase, phase[0] + 2 * np.pi]) * radius
                    pivot = int(gaps.argmax()) + 1
                    path = np.roll(pool[perm], -pivot)
                    jump = np.roll(gaps, -pivot)[:-1]
                    links = strength[aa[path[:-1]], aa[path[1:]]]
                    cross = np.minimum(backing[path[:-1]], backing[path[1:]])
                    split = (jump > 145) | (
                        (jump > 72) & (links < 0.40) & (cross < 0.52)
                    )
                    for segment in np.split(path, np.flatnonzero(split) + 1):
                        hits = aa[segment]
                        if len(hits) < 5 or not np.isin(triplet, hits).all():
                            continue
                        priority = residual[segment] - 0.25 * backing[segment]
                        sort = np.argsort(priority, kind="stable")
                        _, first = np.unique(cells[hits[sort]], return_index=True)
                        hits = hits[sort[first]]
                        if len(hits) < 5 or not np.isin(triplet, hits).all():
                            continue
                        key = tuple(sorted(map(int, hits)))
                        candidates = aa[segment]
                        use = np.isin(candidates, hits)
                        merit = (
                            np.exp(-0.5 * residual[segment][use] ** 2).sum()
                            + 0.60 * backing[segment][use].sum()
                            + 0.3 * group_weight
                        )
                        quality[key] = max(quality.get(key, -np.inf), float(merit))
                        support_count.setdefault(key, set()).add(triplet)
    ranked = sorted(
        quality, key=lambda h: (-(quality[h] + 0.20 * min(3, len(support_count[h]))), h)
    )
    unique = {}
    kept = []
    for h in ranked:
        current = set(h)
        if any(len(current & old) / len(current | old) > 0.90 for old in kept):
            continue
        kept.append(current)
        unique[h] = quality[h], None
        if len(kept) == 48:
            break
    return unique, tried
