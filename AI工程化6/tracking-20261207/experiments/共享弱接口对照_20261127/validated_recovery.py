"""Observable-only recovery using the externally validated candidate acceptance cuts."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from calibrate_recovery_candidates import NAMES, candidate_pool, features
from common import DATA_ROOT, MODEL_ROOT, forward_edge_logits, sha
from compare_blended_edge_graphs import reconstruct
from STEP5_两级寻迹 import undirected_predictions


PROFILE = 'guarded_loose_with_validated_rescue'
ROOT = MODEL_ROOT / 'shared_with_d_20261128'


def load_settings(weight, geometry_path):
    reference = ROOT / 'rescue_route_fusion_20261211'
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    contract = read(reference / 'contract.json')
    validation = read(reference / 'summary.json')
    auxiliary = ROOT / 'best_interaction_network_joint_no_time.pth'
    calibrator = ROOT / 'candidate_acceptance_20261204' / 'model.json'
    weights = [sha(weight), sha(auxiliary)]
    head = read(calibrator)
    chosen = validation['selected']
    if (weights != contract['weights'] or sha(geometry_path) != contract['geometry']
            or sha(calibrator) != contract['head'] or head['features'] != list(NAMES)
            or chosen != [.20, 2., 0] or validation['test_events'] != 400):
        raise ValueError('Recovery weights, geometry, calibrator or validation profile do not match')
    return auxiliary, head, dict(weight_sha256=weights[0], auxiliary_weight_sha256=weights[1],
                                 confidence_sha256=contract['head'], offset=chosen[0],
                                 validation_sha256=sha(reference / 'summary.json'))


def predict_auxiliary(graph, model_type, weight, device):
    model = model_type(chunk_size=65536).to(device)
    model.load_state_dict(torch.load(weight, map_location=device, weights_only=True))
    model.eval()
    with torch.autocast(device.type, enabled=device.type == 'cuda'):
        scores = forward_edge_logits(model, graph).sigmoid().float().cpu().numpy()
    return undirected_predictions(graph.edge_index.cpu().numpy(), scores)


def recover(pairs, ordinary, auxiliary, geo, drift, cells, head, offset, *, axial_thresholds=(.70,.575)):
    stereo = np.linalg.norm(geo[:, 2:4], axis=1) > 1e-9
    graph = dict(pairs=pairs, p=ordinary, cells=cells, stereo=stereo)
    baseline = reconstruct(graph, geo, drift, ordinary, axial_thresholds=axial_thresholds)
    stable, pool = candidate_pool((graph, geo, drift, None),
                                  (dict(graph, p=auxiliary),), baseline=baseline)
    matrix = np.zeros((len(cells), len(cells)), np.float32)
    matrix[tuple(pairs)] = ordinary
    matrix[tuple(pairs[::-1])] = ordinary
    mean, scale, coefs = (np.asarray(head[k]) for k in ('mean', 'scale', 'coefficients'))
    ranked = []
    for t in pool:
        score = float(expit(((features(t, stable, graph, geo, drift, matrix)-mean)/scale)@coefs + head['intercept']))
        if score-head['cuts'][t['family']] >= offset:
            ranked.append((score, t))

    occupied = {i for t in stable for i in t['indices']}
    accepted = []
    for _, t in sorted(ranked, key=lambda item: -item[0]):
        if occupied.isdisjoint(t['indices']):
            occupied.update(t['indices'])
            accepted.append(t)
    provisional = [t for t in baseline if not t['coarse_3d']['seed_ready']]
    kept = [t for t in provisional if occupied.isdisjoint(t['indices'])]
    return stable + accepted + kept, dict(protected_count=len(stable), added_count=len(accepted),
        superseded_provisional_count=len(provisional)-len(kept))
