"""Induce the observed graph and mark shared trajectory supervision."""
import json
from pathlib import Path

import numpy as np
import torch

from common import sha


def compatible_labels(edges, truth, hit_id, shared):
    a, b = edges
    ordinary = (truth[a] >= 0) & (truth[a] == truth[b])
    labels = ordinary.copy()
    membership = {}
    node = {int(h): i for i, h in enumerate(hit_id)}
    for hit, track in shared:
        if track >= 0:
            membership.setdefault(int(track), set()).add(node[hit])
    for track, extra in membership.items():
        supports = truth == track
        supports[list(extra)] = True
        labels |= supports[a] & supports[b]
    return labels, labels & ~ordinary


class DeadtimeGraphDataset(torch.utils.data.Dataset):
    def __init__(self, base, overlay, dataset_root, include_shared_nodes=False):
        self.base = base
        packet = json.loads(Path(overlay).read_text(encoding='utf-8'))
        if packet['profile'] != 'nonextending-deadtime-v1' or packet['dataset_sha256'] != sha(
                Path(dataset_root)/'dataset_metadata_joint_no_time.json'):
            raise ValueError('Dead-time overlay and graph dataset do not match')
        self.events = packet['events']
        self.include_shared_nodes = include_shared_nodes

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        graph = self.base[index]
        removed, shared = self.events[str(int(graph.event_id))]
        if removed:
            hit_id = graph.hit_id.numpy()
            keep = ~np.isin(hit_id, removed)
            if int((~keep).sum()) != len(removed):
                raise ValueError(f'Dead-time hit IDs do not match event {graph.event_id}')
            graph = graph.subgraph(torch.from_numpy(keep))
        if shared:
            labels, extra = compatible_labels(graph.edge_index.numpy(), graph.truth.numpy(), graph.hit_id.numpy(), shared)
            graph.y = torch.from_numpy(labels.astype(np.float32))
            graph.shared_only = torch.from_numpy(extra)
        else:
            graph.shared_only = torch.zeros_like(graph.y, dtype=torch.bool)
        if self.include_shared_nodes:
            graph.shared_node = torch.from_numpy(np.isin(graph.hit_id.numpy(), [hit for hit, _ in shared]))
        return graph
