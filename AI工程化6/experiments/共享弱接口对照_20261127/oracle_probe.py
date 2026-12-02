"""Offline ceiling: keep replay candidates fixed and replace T25 scores with truth."""
import numpy as np
import torch
from torch_geometric.data import Data
from threadpoolctl import threadpool_limits

import run_probe as probe


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    guard = threadpool_limits(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d_model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), probe.WITH_D, device)
    no_d_model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536), probe.NO_D, device)
    sources = {s: probe.JointEventDataset(probe.DATA_ROOT, s) for s in ('train','validation','test')}
    lookup = {eid: (s, i) for s, ds in sources.items() for i, eid in enumerate(ds.ids)}
    datasets = {s: probe.DeadtimeGraphDataset(ds, probe.OVERLAY, probe.DATA_ROOT) for s,ds in sources.items()}
    result = {}
    for eid in probe.REPRESENTATIVE:
        split, index = lookup[eid]
        dataset = datasets[split]
        graph = dataset[index]
        truth = graph.truth.numpy()
        members = probe.track_memberships(graph.hit_id.numpy(), truth, dataset.events[str(eid)][1])
        d = graph.x[:, 3].numpy() * 10
        geo = sources[split].geometry[graph.cell_id.numpy()]
        n = len(geo)
        f = probe.encode(d_model, graph, device, threshold=0.)
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            scores = probe.forward_edge_logits(no_d_model, graph, without_d=True).sigmoid().float().cpu().numpy()
        half = len(scores)//2
        no_d = (scores[:half] + scores[half:])/2
        baseline, _ = probe.axial_two_pass(geo, d, f['pairs'], f['p'])
        core, b, c = probe.candidates(f, geo, baseline, no_d)
        replay = probe.json.loads((probe.HERE/'replay'/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
        missed = replay['baseline_missed']
        data = Data(wire_x=torch.tensor(geo[:,0]), wire_y=torch.tensor(geo[:,1]),
                    drift_d=torch.tensor(d), edge_index=torch.tensor(f['pairs']), num_nodes=n)
        output = {}
        for name, shortlist in (('B', b), ('C', c)):
            selected = np.r_[np.flatnonzero(core), shortlist]
            t = probe.triplets(f['pairs'][:, selected], n, f['p'][selected])
            a, center, z = t[:, :3].T
            labels = np.zeros(len(t), dtype=bool)
            for tid in members[center].T:
                labels |= ((tid >= 0) & (members[a] == tid[:,None]).any(1)
                           & (members[z] == tid[:,None]).any(1))
            focus = {tuple(map(int, e)) for e in f['pairs'][:, shortlist].T}
            paths, diag = probe.path_hypotheses(f, t, labels.astype(np.float32), geo, probe.CONFIG, seed_edges=focus)
            fitted = [probe.fit_path(data, row['path'], f['p'], probe.CONFIG) for row in paths]
            fitted = [row for row in fitted if row and row['accepted_geometry']]

            def recovered(rows, field):
                match = []
                for tid in missed:
                    required = replay['interface'][name]['missed'][str(tid)]['required']
                    if any(sum(truth[k] == tid for k in row[field]) >= max(required,.8*len(row[field])) for row in rows):
                        match.append(tid)
                return match

            output[name] = dict(path=recovered(paths,'path'), fit=recovered(fitted,'indices'), search=diag)
        result[str(eid)] = output
        print(eid, {k: (v['path'], v['fit']) for k,v in output.items()}, flush=True)
    probe.save_json(probe.HERE/'replay'/'oracle_triplet_scores.json', result)


if __name__ == '__main__':
    main()
