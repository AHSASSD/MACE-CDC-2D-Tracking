"""Targeted controls for paths blocked by search budgets or one large residual."""
from dataclasses import replace
import json

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import audit_paths_and_selection as audit
import train_local_head as local

probe = audit.probe


def trim_outlier(path, fit, f, geo, d, data, endpoints=False):
    if fit['accepted_geometry'] or len(path)<6:
        return None
    xy=geo[path,:2]
    residual=np.abs(np.abs(np.linalg.norm(xy-np.asarray(fit['fit'][:2]),axis=1)-fit['fit'][2])-d[path])
    drops=(0,len(path)-1) if endpoints else (int(np.argmax(residual)),)
    options=[]
    for drop in drops:
        if not endpoints and residual[drop]<2.:
            continue
        trial=probe.fit_path(data,path[:drop]+path[drop+1:],f['p'],probe.CONFIG)
        if trial['accepted_geometry'] and trial['rms']<=.75*fit['rms']:
            options.append((trial,path[drop]))
    return min(options,key=lambda x:x[0]['rms']) if options else None


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    guard=threadpool_limits(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    src=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(src,probe.OVERLAY,probe.DATA_ROOT)
    models=[probe.init_model(m,p,device) for m,p in (
        (probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D),
        (probe.JointInteractionNetwork(chunk_size=65536),probe.NO_D),
        (probe.THead(),probe.T25))]
    saved=torch.load(local.OUT/'local_head.pth',map_location='cpu',weights_only=True)
    head=local.model_head(saved['width'])
    head.load_state_dict(saved['state'])
    head.eval()
    norm=saved['center'],saved['std']
    config=probe.CONFIG
    wide=replace(config,out_degree=6,seed_limit=128,beam_width=8,fit_limit=40)
    output={}
    source=audit.OUT/'audit'
    for p in sorted(source.glob('event_*.json')):
        eid=int(p.stem.split('_')[1])
        row=json.loads(p.read_text(encoding='utf-8'))['audit']['local_head']
        bounded=[int(tid) for tid,r in row.items() if r['stage']=='bounded_search']
        if not bounded and eid!=4711:
            continue
        old=json.loads((local.OUT/'test'/p.name).read_text(encoding='utf-8'))['interface']['local_head']['missed']
        features,pack=local.prepare(dataset,src.ids.index(eid),src.geometry,models,device)
        f,geo,d,base,_,shortlist,t,q,mask,truth,*_=pack
        scores=q.astype(np.float64,copy=True)
        scores[mask]=local.map_scores(local.predict_head(head,norm,features),saved['threshold'])
        focus={tuple(map(int,e)) for e in f['pairs'][:,shortlist].T}
        data=audit.drift_data(f,geo,d)
        if bounded:
            paths,_=probe.path_hypotheses(f,t,scores,geo,wide,seed_edges=focus)
            fits=[probe.fit_path(data,r['path'],f['p'],wide) for r in paths]
            result={}
            for tid in bounded:
                need=old[str(tid)]['required']
                result[str(tid)]=dict(path=any(audit.matches(r['path'],truth,tid,need) for r in paths),
                                     fitted=any(g and g['accepted_geometry'] and
                                                audit.matches(g['indices'],truth,tid,need) for g in fits))
            output.setdefault(str(eid),{})['wide_search']=result
        if eid==4711:
            paths,_=probe.path_hypotheses(f,t,scores,geo,config,seed_edges=focus)
            fits=[(row['path'],probe.fit_path(data,row['path'],f['p'],config)) for row in paths]
            ref=json.loads((local.OUT/'test'/p.name).read_text(encoding='utf-8'))['methods']['local_head']
            for name,endpoints in [('worst_residual',False),('endpoints',True)]:
                fitted=[]
                trims=[]
                for path,fit in fits:
                    if fit['accepted_geometry']:
                        fitted.append(dict(fit,origin='weak_junction'))
                        continue
                    rescued=trim_outlier(path,fit,f,geo,d,data,endpoints=endpoints)
                    if rescued:
                        candidate,drop=rescued
                        trims.append(dict(before=fit['rms'],after=candidate['rms'],hit_removed=int(f['hit_id'][drop]),
                                          removed_owner=int(truth[drop]),owners=truth[candidate['indices']].tolist()))
                        fitted.append(dict(candidate,origin='weak_junction'))
                selected=probe.arbitrate(base,fitted,f,geo,d,False)
                final=probe.finish(selected,f,geo,d,truth)
                output.setdefault(str(eid),{})[name]=dict(candidates=trims,old_seeds=ref['seeds'],
                                                         new_seeds=final['seeds'],**audit.comparison(ref,final))
        print(eid,output[str(eid)],flush=True)
    probe.save_json(audit.OUT/'search_and_trim.json',output)


if __name__=='__main__':
    main()
