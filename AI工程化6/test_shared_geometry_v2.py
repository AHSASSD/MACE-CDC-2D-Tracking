import numpy as np
import torch
from torch_geometric.data import Batch

from common import build_graph, forward_edge_logits
from shared_geometry_v2 import BINS, SharedGeometryNetwork, balanced_loss, close_z_fraction, operating_points


def main():
    geometry = np.array([[100,0,0,0,1,400], [110,0,0,0,1,400],
                         [125,0,0,0,1,400], [130,0,.6,0,.8,500]], dtype=float)
    g = build_graph(np.arange(4), [.5,1.,2.,3.], np.arange(4), geometry, [0,0,1,1])
    index = {(int(a),int(b)): k for k,(a,b) in enumerate(g.edge_index.T)}
    fraction = close_z_fraction(g.x,g.edge_index,g.edge_attr[:,6]*800)
    torch.testing.assert_close(fraction[index[0,1]], torch.tensor(1.))
    torch.testing.assert_close(fraction[index[0,2]], torch.tensor(0.))
    torch.testing.assert_close(fraction[index[0,3]], torch.tensor(40/.75/400), atol=1e-6, rtol=1e-5)
    assert torch.allclose(fraction[:len(fraction)//2],fraction[len(fraction)//2:])
    g.shared_node = torch.tensor([True,False,False,False])
    g.shared_only = torch.zeros_like(g.y,dtype=torch.bool)
    for a,b in ((0,2),(2,0)):
        g.shared_only[index[a,b]] = True
        g.y[index[a,b]] = 1
    batch = Batch.from_data_list([g,g])
    model = SharedGeometryNetwork(n_passes=2,chunk_size=7).eval()
    logits = forward_edge_logits(model,batch,without_d=True)
    loss = balanced_loss(logits,batch)
    loss.backward()
    assert len(logits)==batch.num_edges and torch.isfinite(loss)
    assert model.near_context.weight.grad.abs().sum()>0
    changed = batch.clone()
    changed.x[:,3] += 50
    changed.edge_attr[:,7] -= 50
    torch.testing.assert_close(logits,forward_edge_logits(model,changed,without_d=True))
    hist = np.zeros((3,BINS),dtype=np.int64)
    hist[:,BINS*3//4] = [1,8,2]
    hist[2,BINS//4] = 2
    hist[0,BINS//4] = 2
    r = operating_points(hist)
    assert r['at_precision90']['total_recall']==10/12 and r['at_precision90']['shared_recall']==.5
    print('PASS finite-wire extent, no drift leakage, balanced gradients and full/shared recall')


if __name__ == '__main__':
    main()
