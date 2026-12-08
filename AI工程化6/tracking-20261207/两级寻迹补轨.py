"""Run AI6 coarse tracking and report hit membership from observed measurements."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from common import DATA_ROOT, MODEL_ROOT, ROOT, JointInteractionNetwork, build_graph, save_json, sha


FUSION_WEIGHTS = (
    ('ordinary_resume20_20261204', '69a7c0099fc615a308ec38e77692df21fcb3b5079a633aec691d904a7ed83b95'),
    ('shared_resume20_20261204', 'aece7bbe86325bfe598feba9020d3b1fd733c99bd949f28b12a663b8dd430d95'),
)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot')
    parser.add_argument('--event', type=int, required=True)
    parser.add_argument('--input-npz', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--validated-recovery', dest='profile', action='store_const', const='validated')
    modes.add_argument('--multifragment-recovery', dest='profile', action='store_const', const='multifragment')
    modes.add_argument('--resume20-fusion', dest='profile', action='store_const', const='resume20_fusion',
                       help='Use ordinary e42 for the initial tracks and max(e42, e41) for recovery')
    modes.add_argument('--circle-growth-recovery', dest='profile', action='store_const', const='circle_growth')
    modes.add_argument('--noise-aware', dest='profile', action='store_const', const='noise_aware')
    modes.add_argument('--shared-guarded', dest='profile', action='store_const', const='shared_guarded',
                       help='Run the standard decoder and add nonconflicting, geometrically supported shared-model seeds')
    modes.add_argument('--axial-fragment-gap', dest='profile', action='store_const', const='axial_fragment_gap',
                       help='Experimentally join interrupted axial fragments and validate them in 3D')
    parser.set_defaults(profile=None)
    parser.add_argument('--aa-thresholds', nargs=2, type=float, metavar=('STRICT', 'RELAXED'),
                        help='Override AA thresholds for initial track finding in the fusion profile')
    args = parser.parse_args()
    if args.profile is None:
        args.profile = 'resume20_fusion' if args.snapshot is None else 'multifragment'
    fusion = args.profile == 'resume20_fusion'
    if fusion and args.snapshot:
        parser.error('--resume20-fusion uses two pinned checkpoints')
    if args.aa_thresholds is not None and not fusion:
        parser.error('--aa-thresholds requires --resume20-fusion')
    default_thresholds = (.675, .55) if fusion else (.70, .575)
    thresholds = tuple(args.aa_thresholds or default_thresholds)
    if not 0 <= thresholds[1] < thresholds[0] <= 1:
        parser.error('expected 0 <= RELAXED < STRICT <= 1')
    if args.output.exists():
        raise FileExistsError(args.output)

    experiment_dir = str(ROOT / 'experiments' / '共享弱接口对照_20261127')
    uses_frozen_pair = args.profile in ('shared_guarded', 'axial_fragment_gap')
    sys.path.insert(0, experiment_dir)
    try:
        import validated_recovery as recovery
        if args.profile != 'validated' and not uses_frozen_pair:
            import multifragment_recovery as multi
        if args.profile in ('circle_growth', 'noise_aware'):
            import circle_growth_recovery as growth
        if args.profile == 'noise_aware':
            import noise_candidate_policy as noise
        if uses_frozen_pair:
            import validate_shared_axial_bridges as shared
        if args.profile == 'axial_fragment_gap':
            from validate_axial_fragment_joins import nominate_fragments
            from validate_fragment_gap_ca import passes_strict_confirmation, recover as recover_gap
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

    model_file = 'best_interaction_network_joint_no_time.pth'
    snapshot = args.snapshot or ('joint_with_d_noise_20261203' if uses_frozen_pair
                                else 'local_evaluation_epoch126_20261107')
    weight = MODEL_ROOT / snapshot / model_file
    if not uses_frozen_pair:
        auxiliary, head, plan = recovery.load_settings(weight, geometry_path)
    if fusion:
        weights = [MODEL_ROOT / folder / model_file for folder, _ in FUSION_WEIGHTS]
        if any(sha(path) != expected for path, (_, expected) in zip(weights, FUSION_WEIGHTS)):
            raise ValueError('Fusion checkpoint hashes do not match the validated pair')
        weight, auxiliary = weights
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    geo = geometry[cells]
    graph = build_graph(cells, drift, ids, geometry, truth=None, event_id=args.event)
    if uses_frozen_pair:
        pairs = graph.edge_index[:, :graph.num_edges//2].numpy()
        stereo = graph.stereo.numpy()
        graph = graph.to(device)
        auxiliary = MODEL_ROOT / 'shared_noise_labels_final_20261204' / model_file
        scores = []
        for path in (weight, auxiliary):
            model = shared.base.probe.init_model(JointInteractionNetwork(chunk_size=65536), path, device)
            scores.append(shared.score(model, graph, device))
        f = dict(pairs=pairs, cells=cells, stereo=stereo)
        ordinary, compatible = scores
        standard = shared.reconstruct(f, geo, drift, ordinary)
        diagnostics = {}
        if args.profile == 'axial_fragment_gap':
            added, diagnostics, _ = recover_gap(
                f, geo, drift, ordinary, compatible, standard, proposer=nominate_fragments,
            )
            added = [t for t in added if passes_strict_confirmation(t)]
            origin = 'fragment_gap_recovered'
        else:
            added = shared.reconstruct(f, geo, drift, compatible)
            added = [t for t in added if shared.strong_stereo_candidate(t, stereo)]
            origin = 'shared_recovered'
        tracks = shared.additive(standard, added)
        n = sum(t['coarse_3d']['seed_ready'] for t in standard)
        origins = ['baseline_confirmed'] * n + [origin] * (len(tracks)-n)
        stats = dict(diagnostics, protected_count=n, added_count=len(tracks)-n)
        used = {i for t in tracks for i in t['indices']}
        tracks.extend(t for t in standard if not t['coarse_3d']['seed_ready'] and used.isdisjoint(t['indices']))
    elif args.profile == 'noise_aware':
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

        if fusion:
            q = np.maximum(p, q)
        tracks, stats = recovery.recover(pairs, p, q, geo, drift, cells, head, plan['offset'],
                                         axial_thresholds=thresholds)
        if fusion:
            stats['fusion'] = dict(policy='e42_main_recovery_max_e42_e41', initial_aa_thresholds=thresholds,
                                   model_sha256=[v for _, v in FUSION_WEIGHTS],
                                   candidate_calibrator_sha256=plan['confidence_sha256'])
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
