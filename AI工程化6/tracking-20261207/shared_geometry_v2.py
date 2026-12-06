"""Geometry-only edge scoring and separately normalized shared supervision."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import JointInteractionNetwork, forward_edge_logits

PROFILE = 'shared_geometry_v2'
SHARED_AUX = .10
HARD_NEGATIVE_AUX = .10
TOTAL_RECALL_FLOOR = .6721  # One percentage point below the previous 90% precision result.
BINS = 4096


class SharedGeometryNetwork(JointInteractionNetwork):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.near_context = nn.Linear(4, 12, bias=False)

    def forward(self, x, edge_index, edge_attr):
        a, b = edge_index
        near = edge_attr[:, 4] <= 15/800
        wide = edge_attr[:, 4] <= 30/800
        to_stereo = edge_attr[:, 10].bool()
        count = torch.stack((near & ~to_stereo, near & to_stereo,
                             wide & ~to_stereo, wide & to_stereo), dim=1).float()
        count = x.new_zeros((len(x), 4)).index_add_(0, a, count)
        # Use the masked delta-d slot for an observable wire geometry quantity.
        edge_attr = edge_attr.clone()
        edge_attr[:, 7] = close_z_fraction(x, edge_index, edge_attr[:, 6]*800)
        return super().forward(x + self.near_context(count.log1p()/4), edge_index, edge_attr)


def close_z_fraction(x, edge_index, halfz, close_mm=20.):
    """Fraction of the common finite z interval with separation <= close_mm."""
    a, b = edge_index
    delta = (x[b, :2] - x[a, :2])*800
    slope = x[:, 6:8]/x[:, 8:9]
    relative = slope[b] - slope[a]
    speed2 = relative.square().sum(1)
    projection = (delta*relative).sum(1)
    denom = speed2.clamp_min(1e-12)
    center = -projection/denom
    minimum = (delta.square().sum(1) - projection.square()/denom).clamp_min(0)
    span = ((close_mm**2-minimum).clamp_min(0)/denom).sqrt()
    length = (torch.minimum(center+span, halfz) - torch.maximum(center-span, -halfz)).clamp_min(0)
    length = (length/(2*halfz).clamp_min(1e-8)).clamp(0, 1)
    parallel = (delta.square().sum(1) <= close_mm**2).to(length.dtype)
    return torch.where(speed2 > 1e-12, length, parallel)


def balanced_loss(logits, data):
    bce = F.binary_cross_entropy_with_logits(logits.float(), data.y, reduction='none')
    values = .5*(1-torch.exp(-bce)).square()*bce
    group = data.batch[data.edge_index[0]]
    ordinary_batch = values.new_zeros(data.num_graphs).index_add_(0, group, values)
    count = torch.bincount(group, minlength=data.num_graphs).clamp_min(1)
    a, b = data.edge_index
    hard = ~data.y.bool() & (data.shared_node[a] | data.shared_node[b]) & (data.edge_attr[:,4] <= 30/800)
    shared = data.shared_only
    # Shared positives and nearby wrong continuations each have their own denominator.
    shared_loss = (values*shared).sum()/shared.sum().clamp_min(1)
    hard_loss = (values*hard).sum()/hard.sum().clamp_min(1)
    return (ordinary_batch/count).mean() + SHARED_AUX*shared_loss + HARD_NEGATIVE_AUX*hard_loss


def operating_points(hist):
    fp, ordinary, shared = np.cumsum(hist[:, ::-1], axis=1)
    tp = ordinary+shared
    precision = tp/np.maximum(1, tp+fp)

    def point(i):
        return dict(threshold=(BINS-1-i)/BINS, precision=float(precision[i]),
                    total_recall=float(tp[i]/max(1,tp[-1])),
                    shared_recall=float(shared[i]/max(1,shared[-1])),
                    ordinary_recall=float(ordinary[i]/max(1,ordinary[-1])))

    eligible = np.flatnonzero(precision>=.90)
    return dict(candidates=int(hist.sum()), true_edges=int(tp[-1]), shared_true_edges=int(shared[-1]),
                at_point5=point(BINS//2-1), at_precision90=point(int(eligible[-1])) if len(eligible) else None)


@torch.no_grad()
def evaluate_geometry(model, loader, device, amp, loss_fn=balanced_loss, *, without_d=True):
    model.eval()
    hist = np.zeros((3, 3, BINS), dtype=np.int64)
    loss_sum = events = 0
    for data in loader:
        data = data.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = forward_edge_logits(model,data,without_d=without_d)
        loss_sum += float(loss_fn(logits,data))*data.num_graphs
        events += data.num_graphs
        score = logits.float().sigmoid().cpu().numpy()
        a, b = data.edge_index.cpu().numpy()
        f = a < b
        if not np.array_equal(a[f], b[~f]) or not np.array_equal(b[f], a[~f]):
            raise ValueError('Expected mirrored candidate edges')
        p = (score[f]+score[~f])/2
        bins = np.minimum((p*BINS).astype(np.int64),BINS-1)
        label = data.y.cpu().numpy()[f].astype(np.int64)+data.shared_only.cpu().numpy()[f]
        kind = data.edge_kind.cpu().numpy()[f]
        hist += np.bincount(BINS*(3*kind+label)+bins, minlength=hist.size).reshape(hist.shape)
    return dict(loss=loss_sum/max(1,events), all=operating_points(hist.sum(axis=0)),
                types={name:operating_points(hist[k]) for k,name in enumerate(('AA','AS','SS'))})


def quality(validation, total_recall_floor=TOTAL_RECALL_FLOOR):
    point = validation['all']['at_precision90']
    if point is None:
        return 0.
    overall = point['total_recall']
    if overall < total_recall_floor:
        return overall
    return 1+point['shared_recall']+.01*overall
