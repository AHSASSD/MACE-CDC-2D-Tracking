"""Run AI6 coarse tracking and report hit membership from observed measurements."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from common import DATA_ROOT, MODEL_ROOT, ROOT, JointInteractionNetwork, build_graph, save_json


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', default='local_evaluation_epoch126_20261107')
    parser.add_argument('--event', type=int, required=True)
    parser.add_argument('--input-npz', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--validated-recovery', dest='profile', action='store_const', const='validated')
    modes.add_argument('--multifragment-recovery', dest='profile', action='store_const', const='multifragment')
    modes.add_argument('--circle-growth-recovery', dest='profile', action='store_const', const='circle_growth')
    modes.add_argument('--noise-aware', dest='profile', action='store_const', const='noise_aware')
    parser.set_defaults(profile='multifragment')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    experiment_dir = str(ROOT / 'experiments' / '共享弱接口对照_20261127')
    sys.path.insert(0, experiment_dir)
    try:
        import validated_recovery as recovery
        if args.profile != 'validated':
            import multifragment_recovery as multi
        if args.profile in ('circle_growth', 'noise_aware'):
            import circle_growth_recovery as growth
        if args.profile == 'noise_aware':
            import noise_candidate_policy as noise
    finally:
        sys.path.remove(experiment_dir)

    geometry_path = DATA_ROOT / 'wire_geometry.npy'
    geometry = np.load(geometry_path)
    with np.load(args.input_npz) as inputs:
        cells = inputs['cell_id'].astype(np.int64)
        drift = inputs['d'].astype(float)
        ids = inputs['hit_id'].astype(np.int64)
    if cells.ndim != 1 or cells.shape != drift.shape or cells.shape != ids.shape:
        raise ValueError('Expected three equally sized one-dimensional input arrays')
    if not len(cells) or cells.min() < 0 or cells.max() >= len(geometry):
        raise ValueError('Invalid CellID')
    if not np.isfinite(drift).all() or len(np.unique(ids)) != len(ids):
        raise ValueError('Expected finite drift distances and unique HitIDs')

    weight = MODEL_ROOT / args.snapshot / 'best_interaction_network_joint_no_time.pth'
    auxiliary, head, plan = recovery.load_settings(weight, geometry_path)
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    geo = geometry[cells]
    graph = build_graph(cells, drift, ids, geometry, truth=None, event_id=args.event)
    if args.profile == 'noise_aware':
        gate, gate_hash = multi.load_gate()
        cuts, validation_hash = growth.load_profile()
        tracks, origins, stats = noise.reconstruct(graph, geo, drift, (weight, auxiliary), head,
                                                  gate, cuts, (gate_hash, validation_hash), device)
    else:
        graph = graph.to(device)
        pairs, p = recovery.predict_auxiliary(graph, JointInteractionNetwork, weight, device)
        aux_pairs, q = recovery.predict_auxiliary(graph, JointInteractionNetwork, auxiliary, device)
        if not np.array_equal(pairs, aux_pairs):
            raise ValueError('Candidate graph alignment mismatch')

        tracks, stats = recovery.recover(pairs, p, q, geo, drift, cells, head, plan['offset'])
        origins = ['baseline_confirmed'] * stats['protected_count'] + ['recovered'] * stats['added_count']
        if args.profile != 'validated':
            gate, gate_hash = multi.load_gate()
            tracks, activity = multi.supplement(tracks, pairs, p, q, geo, drift, cells, gate)
            origins.extend(['multifragment_recovered'] * activity['added_count'])
            stats['multifragment'] = dict(activity, gate_sha256=gate_hash)
        if args.profile == 'circle_growth':
            cuts, validation_hash = growth.load_profile()
            tracks, activity = growth.supplement(tracks, pairs, p, q, geo, drift, cells, cuts)
            origins.extend(['circle_growth_recovered'] * activity['added_count'])
            stats['circle_growth'] = dict(activity, validation_sha256=validation_hash)

    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    assigned = set()
    candidates = []
    for i, track in enumerate(tracks):
        slots = track['indices']
        if len(set(slots)) != len(slots) or not assigned.isdisjoint(slots):
            raise RuntimeError('Each hit must have at most one candidate owner')
        assigned.update(slots)
        candidates.append(dict(
            origin=origins[i] if i < len(origins) else 'baseline_provisional',
            seed_ready=track['coarse_3d']['seed_ready'],
            axial_hit_ids=ids[[j for j in slots if not stereo[j]]].tolist(),
            confirmed_stereo_hit_ids=ids[track['confirmed_stereo_indices']].tolist(),
            pending_stereo_hit_ids=ids[track['pending_stereo_indices']].tolist(),
        ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, dict(schema='ai6-track-membership-v1', event_id=args.event,
                                profile=args.profile, recovery=stats, candidates=candidates))


if __name__ == '__main__':
    main()
