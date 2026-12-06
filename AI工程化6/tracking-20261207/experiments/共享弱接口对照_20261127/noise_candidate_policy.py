"""Run the frozen noise-aware candidate policy on measured hits."""

import json

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
import torch

from common import MODEL_ROOT, JointInteractionNetwork, sha
import evaluate_learned_noise_gate as learned
import validate_noise_fake_veto as veto
import validate_noise_seed_consensus as consensus


@torch.inference_mode()
def reconstruct(graph, geo, drift, weights, rescue, multi, circle, digests, device):
    folder = MODEL_ROOT / 'noise_candidate_policy'
    profile_path = folder / 'profile.json'
    stats = dict(profile_sha256=sha(profile_path), vetoed=0, recovered=0)
    if not graph.num_edges:
        return [], [], stats
    profile = json.loads(profile_path.read_text(encoding='utf8'))
    detector_path = MODEL_ROOT / 'learned_current_noise_suppression' / 'head.pth'
    veto_path = folder / 'fake_veto.joblib'
    if (profile['features'] != list(consensus.NAMES) or
            (profile['multi_sha256'], profile['circle_sha256']) != digests or
            profile['hit_head_sha256'] != sha(detector_path) or
            profile['veto_model_sha256'] != sha(veto_path) or
            profile['scikit_learn_version'] != sklearn.__version__):
        raise ValueError('Noise-aware profile artifacts do not match the validated configuration')
    detector = learned.classifier().to(device).eval()
    detector.load_state_dict(torch.load(detector_path, map_location=device, weights_only=True))
    x = learned.observable_features(graph)
    cut = np.asarray(profile['hit_thresholds'])[x[:, 2].astype(int)]
    p = learned.predict(detector, x, device)
    reliability = (1 - learned.STRENGTH * np.clip((p - cut) / np.maximum(1 - cut, 1.e-8), 0, 1)).astype(np.float32)
    pairs = graph.edge_index[:, :graph.num_edges // 2].numpy()
    if not np.array_equal(pairs, graph.edge_index[:, graph.num_edges // 2:].flip(0).numpy()):
        raise ValueError('Candidate graph has inconsistent reverse edges')
    cells, stereo = graph.cell_id.numpy(), graph.stereo.numpy()
    graph = graph.to(device)
    models = [JointInteractionNetwork(chunk_size=65536).to(device).eval() for _ in weights]
    for model, file in zip(models, weights):
        model.load_state_dict(torch.load(file, map_location=device, weights_only=True))
    ordinary = tuple(learned.score(model, graph, device) for model in models)
    rel = torch.as_tensor(reliability, device=device)
    early = tuple(learned.score(model, graph, device, rel) for model in models)
    edge_weight = reliability[pairs].prod(0)
    routes = (ordinary, early, tuple(p * edge_weight for p in early))
    packet = dict(pairs=pairs, cells=cells, stereo=stereo), geo, drift, None
    row = consensus.collect_routes(packet, routes, reliability, rescue, multi, circle, keep_tracks=True)
    with threadpool_limits(limits=3):
        veto.score_rows([row], joblib.load(veto_path), profile['additive'])
    for rec in row['pool']:
        rec['p'] = float(rec['p_fake'] < profile['veto_cut']) if rec['routes'][0] else rec['p_extra']
    selected = consensus.select_candidates(row['pool'], .5, profile['add_cut'])
    tracks = [rec['track'] for rec in selected]
    origins = ['noise_confirmed' if rec['routes'][0] else 'noise_recovered' for rec in selected]
    used = {hit for rec in selected for hit in rec['indices']}
    for provisional in row['provisional']:
        if used.isdisjoint(provisional['indices']):
            tracks.append(provisional)
            origins.append('baseline_provisional')
            used.update(provisional['indices'])
    stats['vetoed'] = sum(rec['routes'][0] and rec['p'] < .5 for rec in row['pool'])
    stats['recovered'] = origins.count('noise_recovered')
    return tracks, origins, stats
