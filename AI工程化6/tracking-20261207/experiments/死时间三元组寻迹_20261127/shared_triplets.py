"""Frozen edge features and ordered triplet paths with shared hits."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/双路线寻迹_20261122'))
sys.path.insert(0, str(ROOT))
from common import EDGE_FEATURES, NODE_FEATURES
from et_models import THead


def top_incident(pairs, values, count):
    """Retain each endpoint's best edges with deterministic ties."""
    ids = np.tile(np.arange(pairs.shape[1]), 2)
    owners = pairs.ravel()
    order = np.lexsort((ids, -values[ids], owners))
    owners = owners[order]
    starts = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]]) if len(owners) else []
    ranks = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]).astype(int))
    return ids[order[ranks < count]]


def make_triplets(pairs, n):
    incident = [[] for _ in range(n)]
    for i, (a, b) in enumerate(pairs.T):
        incident[a].append(i)
        incident[b].append(i)
    templates, pieces = {}, []
    for center, edges in enumerate(incident):
        degree = len(edges)
        if degree < 2:
            continue
        if degree not in templates:
            templates[degree] = np.triu_indices(degree, 1)
        u, v = np.asarray(edges)[np.array(templates[degree])]
        a = np.where(pairs[0, u] == center, pairs[1, u], pairs[0, u])
        b = np.where(pairs[0, v] == center, pairs[1, v], pairs[0, v])
        pieces.append(np.column_stack([a, np.full(len(u), center), b, u, v]).astype(np.int32))
    return np.concatenate(pieces) if pieces else np.empty((0, 5), dtype=np.int32)


@torch.inference_mode()
def encode(model, graph, device, top=12, near=4, *, without_d=True):
    raw, edge = graph.x.to(device).clone(), graph.edge_attr.to(device).clone()
    if without_d:
        raw[:, NODE_FEATURES.index('d/10')] = 0
        edge[:, EDGE_FEATURES.index('delta_d/10')] = 0
    edge_index = graph.edge_index.to(device)
    all_pairs = graph.edge_index.numpy()
    half = all_pairs.shape[1]//2
    if not np.array_equal(all_pairs[:, :half], all_pairs[::-1, half:]):
        raise ValueError('Expected mirrored directed edges')
    with torch.autocast(device.type, enabled=device.type=='cuda'):
        h = raw
        for _ in range(model.n_passes-1):
            h = model._message(h, edge_index, edge)
        logits = []
        for lo in range(0, edge_index.shape[1], model.chunk_size):
            hi = lo+model.chunk_size
            logits.append(model._classify(h, edge_index[:, lo:hi], edge[lo:hi]).float().sigmoid().cpu().numpy())
        directed = np.concatenate(logits) if logits else np.empty(0, np.float32)
        p = (directed[:half] + directed[half:])/2
        pairs = all_pairs[:, :half]
        distance = graph.edge_attr[:half, EDGE_FEATURES.index('finite_common_z_min_xy/800')].numpy()
        keep = np.union1d(top_incident(pairs, p, top), top_incident(pairs, -distance, near))
        latent = []
        for lo in range(0, len(keep), model.chunk_size):
            ids = torch.as_tensor(keep[lo:lo+model.chunk_size], device=device)
            one, two = edge_index[:, ids], edge_index[:, ids+half]
            f = model.relational_model(torch.cat([h[one[0]], h[one[1]], edge[ids]], -1))
            r = model.relational_model(torch.cat([h[two[0]], h[two[1]], edge[ids+half]], -1))
            latent.append(((f.float()+r.float())/2).half().cpu().numpy())
    pairs = pairs[:, keep]
    return dict(raw=raw.cpu().numpy(), h=h.float().cpu().numpy(), p=p[keep],
                latent=np.concatenate(latent) if latent else np.empty((0, 256), np.float16),
                pairs=pairs, t=make_triplets(pairs, graph.num_nodes)), keep


def track_memberships(hits, truth, shared):
    nodes = {int(hit): i for i, hit in enumerate(hits)}
    tracks = [{int(owner)} if owner >= 0 else set() for owner in truth]
    for hit, track in shared:
        if track >= 0:
            tracks[nodes[hit]].add(int(track))
    members = np.full((len(hits), max((len(s) for s in tracks), default=1) or 1), -1, np.int64)
    for i, support in enumerate(tracks):
        members[i, :len(support)] = sorted(support)
    return members


def labels(f, members, owners, compatible):
    a, c, b, i, j = f['t'].T
    true = np.zeros(len(a), dtype=bool)
    for tid in members[c].T:
        true |= (tid >= 0) & (members[a] == tid[:, None]).any(1) & (members[b] == tid[:, None]).any(1)
    ordinary = (owners[a] >= 0) & (owners[a] == owners[c]) & (owners[c] == owners[b])
    return true, true & ~ordinary, ~true & compatible[i] & compatible[j]


def tend(f, device):
    return {k: torch.as_tensor(f[k], device=device) for k in ('raw','h','p','latent','t')}


@torch.inference_mode()
def probabilities(model, f, device):
    batch = tend(f, device)
    context = model.context(batch)
    pieces = []
    for part in batch['t'].split(8192):
        a, b = model.ordered(batch, part, context)
        pieces.append(((a.sigmoid()+b.sigmoid())/2).cpu().numpy())
    return np.concatenate(pieces)


def paths(t, q, node_count, cut=.75, min_hits=5, max_hits=44, seed_budget=256):
    """A state is a directed hit pair. Search keeps entry and exit together."""
    transitions = defaultdict(list)
    seeds = defaultdict(list)
    accepted = np.flatnonzero(q >= cut)
    for index in accepted[np.argsort(-q[accepted], kind='stable')]:
        a, c, b = map(int, t[index, :3])
        value = math.log(max(float(q[index]), 1e-8)) + .35
        for x, y, z in ((a,c,b),(b,c,a)):
            if len(transitions[x,y]) < 3:
                transitions[x,y].append((z,value))
        if len(seeds[c]) < 2:
            seeds[c].append((value,(a,c,b)))
    ranked = sorted((item for choices in seeds.values() for item in choices[:1]), reverse=True)
    ranked += sorted((item for choices in seeds.values() for item in choices[1:]), reverse=True)
    saved = {}
    for value, seed in ranked[:seed_budget]:
        beam = [(value,seed)]
        for _ in range(max_hits-2):
            branches = {}
            for score, chain in beam:
                key = min(chain,chain[::-1])
                if len(chain) >= min_hits:
                    saved[key] = max(saved.get(key, -math.inf), score)
                for front, state in ((False,chain[-2:]), (True,(chain[1],chain[0]))):
                    for following, gain in transitions.get(state, ()):
                        if following not in chain:
                            nxt = ((following,)+chain) if front else (chain+(following,))
                            key = min(nxt,nxt[::-1])
                            branches[key] = max(branches.get(key,-math.inf),score+gain)
            if not branches:
                break
            beam = sorted(((s,c) for c,s in branches.items()), reverse=True)[:3]
    result, accepted_hits = [], []
    reuse = np.zeros(node_count, dtype=np.int16)
    for chain, _ in sorted(saved.items(), key=lambda item:(-item[1],item[0])):
        hits = set(chain)
        if len(hits) - int((reuse[list(hits)] > 0).sum()) < 2:
            continue
        if any(len(hits & previous)/len(hits | previous) >= .65 for previous in accepted_hits):
            continue
        accepted_hits.append(hits)
        reuse[list(hits)] += 1
        result.append(chain)
    return result
