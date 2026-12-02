"""Isolate the candidate filters responsible for the ten graph-level losses."""
from collections import Counter
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
import torch

import audit_paths_and_selection as audit
import train_local_head as local

probe=audit.probe


def component_size(n, pairs, exclusive, mask):
    edges=pairs[:,mask]
    ids=connected_components(coo_matrix((np.ones(edges.shape[1]),edges),shape=(n,n)),directed=False)[1]
    return int(np.unique(ids[exclusive],return_counts=True)[1].max())


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    guard=threadpool_limits(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src=probe.JointEventDataset(probe.DATA_ROOT,'test')
    ds=probe.DeadtimeGraphDataset(src,probe.OVERLAY,probe.DATA_ROOT)
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    out={}
    stages={k:Counter() for k in ('T25','local_head')}
    for path in sorted((audit.OUT/'audit').glob('event_*.json')):
        eid=int(path.stem.split('_')[1])
        old=json.loads((local.OUT/'test'/path.name).read_text(encoding='utf-8'))['interface']
        diag=json.loads(path.read_text(encoding='utf-8'))['audit']
        for k,rows in diag.items():
            for tid,row in rows.items():
                required=old[k]['missed'][tid]['required']
                if row['stage']=='state_limit' and required>probe.CONFIG.max_hits:
                    stages[k]['path_hit_limit']+=1
                else:
                    stages[k][row['stage']]+=1
        missing=[tid for tid,r in diag['local_head'].items() if r['stage']=='candidate_graph']
        if not missing:
            continue
        graph=ds[src.ids.index(eid)]
        truth=graph.truth.numpy()
        geo=src.geometry[graph.cell_id.numpy()]
        drift=graph.x[:,3].numpy()*10
        members=probe.track_memberships(graph.hit_id.numpy(),truth,ds.events[str(eid)][1])
        f=probe.encode(model,graph,device,threshold=0.)
        pairs,p=f['pairs'],f['p']
        u,v=pairs
        baseline,_=probe.axial_two_pass(geo,drift,pairs,p)
        core,short,_=probe.candidates(f,geo,baseline,p)
        aa=~f['stereo'][u]&~f['stereo'][v]
        n=len(geo)
        degree=np.bincount(pairs[:,core].ravel(),minlength=n)
        owner=np.arange(n)
        for i,c in enumerate(baseline,n):
            owner[c['indices']]=i
        floor=aa&(p>=.15)
        eligible=core|(floor&(owner[u]!=owner[v])&((degree[u]>=1)|(degree[v]>=1))
                       &(np.linalg.norm(geo[u,:2]-geo[v,:2],axis=1)<=80))
        selected=core.copy()
        selected[short]=True
        assert not (selected&~eligible).any()
        for tid in missing:
            target=int(tid)
            support=(members==target).any(1)
            exclusive=(truth==target)&~f['stereo']
            true=support[u]&support[v]
            sizes={name:component_size(n,pairs,exclusive,mask&true) for name,mask in
                   [('raw_graph',aa),('score_floor',floor),('local_geometry_and_anchor',eligible),('top96',selected)]}
            need=old['local_head']['missed'][tid]['required']
            assert sizes['top96']==old['local_head']['missed'][tid]['proposed_size']<need
            failure=next(k for k,val in sizes.items() if val<need)
            out[f'{eid}/{tid}']=dict(required=need,first_failure=failure,**sizes)
        print(eid,len(missing),flush=True)
    counts=Counter(r['first_failure'] for r in out.values())
    probe.save_json(audit.OUT/'candidate_gaps.json',dict(tracks=out,counts=dict(counts),
                                                       corrected_stages={k:dict(v) for k,v in stages.items()}))
    print(dict(counts),flush=True)


if __name__=='__main__':
    main()
