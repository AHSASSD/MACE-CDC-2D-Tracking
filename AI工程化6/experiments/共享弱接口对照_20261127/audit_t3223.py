"""Replay the fitted T3223 hypothesis and measure the cost of keeping it."""
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import run_probe as probe


@torch.no_grad()
def main():
    eid, tid = 1504, 3223
    torch.set_num_threads(1)
    guard = threadpool_limits(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base = next(ds for ds in (probe.JointEventDataset(probe.DATA_ROOT,s)
                              for s in ('train','validation','test')) if eid in ds.ids)
    dataset = probe.DeadtimeGraphDataset(base,probe.OVERLAY,probe.DATA_ROOT)
    graph = dataset[base.ids.index(eid)]
    truth = graph.truth.numpy()
    d = graph.x[:,3].numpy()*10
    geo = base.geometry[graph.cell_id.numpy()]
    graph_model, no_d_model = (probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),w,device)
                                for w in (probe.WITH_D,probe.NO_D))
    teacher = probe.init_model(probe.THead(),probe.T25,device)
    f = probe.encode(graph_model,graph,device,threshold=0.)
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        scores = probe.forward_edge_logits(no_d_model,graph,without_d=True).sigmoid().float().cpu().numpy()
    half = len(scores)//2
    baseline,_ = probe.axial_two_pass(geo,d,f['pairs'],f['p'])
    core,_,shortlist = probe.candidates(f,geo,baseline,(scores[:half]+scores[half:])/2)
    _,_,_,fitted,_ = probe.search(f,geo,d,core,shortlist,teacher,device)
    chosen = probe.arbitrate(baseline,fitted,f,geo,d,False)
    candidates = [c for c in fitted if (truth[c['indices']]==tid).sum()
                  >= max(5,.8*len(c['indices']),.5*((truth==tid)&~f['stereo']).sum())]
    target = max(candidates,key=probe.score)
    nodes = set(target['indices'])
    assert target not in chosen
    conflict = [c for c in chosen if nodes.intersection(c['indices'])]
    replaced = [c for c in chosen if c not in conflict] + [target]
    before = probe.finish(chosen,f,geo,d,truth)
    after = probe.finish(replaced,f,geo,d,truth)

    def details(row):
        ids, counts = np.unique(truth[row['indices']],return_counts=True)
        return dict(hits=len(row['indices']), composition={int(i):int(n) for i,n in zip(ids,counts)},
                    rms=row['rms'], utility=float(probe.score(row)),
                    overlap_hit_ids=[int(f['hit_id'][i]) for i in sorted(nodes.intersection(row['indices']))])

    report = dict(event=eid,truth_track=tid,target=details(target),conflicting_output=[details(c) for c in conflict],
                  acceptance_margin=.25,gained=sorted(set(after['found'])-set(before['found'])),
                  lost=sorted(set(before['found'])-set(after['found'])),
                  before={k:before[k] for k in ('counts','seeds')},after={k:after[k] for k in ('counts','seeds')})
    out = Path(__file__).parent/'local_head'/'t3223_counterfactual.json'
    probe.save_json(out,report)
    print(report,flush=True)


if __name__ == '__main__':
    main()
