"""Check that neither drift channel influences the geometry-only path."""
import torch
from torch_geometric.data import Data
from common import EDGE_FEATURES, NODE_FEATURES, forward_edge_logits

torch.manual_seed(23)
data = Data(x=torch.randn(2, 12), edge_attr=torch.randn(2, 12),
            edge_index=torch.tensor([[0, 1], [1, 0]]))
changed = data.clone()
changed.x[:, NODE_FEATURES.index('d/10')] += 2
changed.edge_attr[:, EDGE_FEATURES.index('delta_d/10')] -= 3


def probe(x, edge_index, edge_attr):
    return x[edge_index[0]].sum(1) + edge_attr.sum(1)


assert torch.equal(forward_edge_logits(probe, data, True),
                   forward_edge_logits(probe, changed, True))
assert not torch.allclose(forward_edge_logits(probe, data),
                          forward_edge_logits(probe, changed))
print('PASS: both drift channels removed only in the geometry branch')
