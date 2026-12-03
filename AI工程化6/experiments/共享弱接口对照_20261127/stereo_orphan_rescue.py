"""Confirm unassigned stereo hits around an existing axial seed."""

import numpy as np

import coarse_3d_membership as coarse


def rescue(tracks, geo, drift, cells, pairs, probability):
    """Try independent stereo evidence while preserving existing axial cores."""
    unresolved = [i for i, track in enumerate(tracks) if not track['coarse_3d']['seed_ready']]
    if not unresolved:
        return tracks
    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    previous = [set(track['indices']) for track in tracks]
    occupied = set().union(*previous)
    available = np.asarray([j for j in np.flatnonzero(stereo) if j not in occupied], dtype=int)
    result = list(tracks)
    for index in unresolved:
        track = tracks[index]
        axial = np.asarray([j for j in track['indices'] if not stereo[j]], dtype=int)
        own_stereo = np.asarray([j for j in track['indices'] if stereo[j]], dtype=int)
        free = np.asarray([j for j in available if j not in occupied], dtype=int)
        if len(free) + len(own_stereo) < 3:
            continue
        subset = np.sort(np.r_[axial, own_stereo, free])
        index_map = np.full(len(cells), -1, dtype=int)
        index_map[subset] = np.arange(len(subset))
        mapped_edges = index_map[pairs]
        keep = (mapped_edges >= 0).all(0)
        sub_pairs, sub_p = mapped_edges[:, keep], probability[keep]
        indices = index_map[np.asarray(track['indices'], dtype=int)].tolist()
        local = dict(track, indices=indices)
        g, d, c = geo[subset], drift[subset], cells[subset]
        proposal, = coarse.propose([local], g, d, c, sub_pairs, sub_p, refine=False)
        if not proposal['hypotheses']:
            continue
        decoded, _ = coarse.select([local], [proposal], g, c, 'balanced')
        candidate = decoded[0]
        hits = np.asarray(candidate['confirmed_stereo_indices'], dtype=int)
        if len(np.unique(c[hits])) < 3:
            continue
        matrix = np.zeros((len(subset), len(subset)), dtype=np.float32)
        matrix[tuple(sub_pairs)] = sub_p
        matrix[tuple(sub_pairs[::-1])] = sub_p
        aa = index_map[axial]
        values = matrix[np.ix_(hits, aa)]
        strong = [h for h, row in zip(hits, values) if len(np.unique(c[aa[row >= .70]])) >= 2]
        if len(np.unique(c[strong])) < 3 or len(np.unique(np.round(np.linalg.norm(g[strong, :2], axis=1), 3))) < 2:
            continue
        for field in ('indices', 'stereo_indices', 'confirmed_stereo_indices',
                      'pending_stereo_indices', 'rejected_stereo_indices'):
            candidate[field] = subset[np.asarray(candidate[field], dtype=int)].tolist()
        occupied.difference_update(previous[index])
        assert occupied.isdisjoint(candidate['indices'])
        occupied.update(candidate['indices'])
        assert [j for j in candidate['indices'] if not stereo[j]] == axial.tolist()
        result[index] = candidate
    return result
