"""Replay and draw six-panel diagnostics for the frozen Yu short-track trial."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import torch

import compare_yu_residual_ca as yu

probe=yu.probe
OUT=yu.OUT/'six_panel'
CASES=[(6972,1830,'短轨找回'),(2702,4177,'真轨与假种子同时增加'),(2345,None,'CA 新增假种子')]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def reconstruct(tracks,f,geo,d,truth,expected):
    joint,_=probe.attach_stereo(tracks,geo,d,f['cells'],f['pairs'],f['p'],probe.DEFAULT_CONFIG)
    final,_=probe.coarse.select(joint,probe.coarse.propose(joint,geo,d,f['cells'],f['pairs'],f['p'],refine=False),
                               geo,f['cells'],'guarded_loose')
    assert probe.seeds(final,truth,f['stereo'],f['cells'])==expected['seeds']
    assert probe.score_tracks(joint,truth,f['stereo'],probe.DEFAULT_CONFIG)[1]==expected['found']
    rows=[]
    for src,t in zip(tracks,final):
        found=probe.score_tracks([t],truth,f['stereo'],probe.DEFAULT_CONFIG)[1]
        c=probe.seeds([t],truth,f['stereo'],f['cells'])
        rows.append(dict(nodes=np.asarray(src['indices']),fit=t['fit'],stereo=t['confirmed_stereo_indices'],
                         match=found[0] if found else None,seed=bool(c['matched_tracks']),
                         fake_seed=bool(c.get('fake_candidates',0))))
    return rows


def arc(fit,xy):
    center=np.asarray(fit[:2])
    phase=np.sort(np.mod(np.arctan2(xy[:,1]-center[1],xy[:,0]-center[0]),2*np.pi))
    gaps=np.diff(np.r_[phase,phase[0]+2*np.pi])
    i=int(gaps.argmax())
    theta=np.linspace(phase[(i+1)%len(phase)],phase[(i+1)%len(phase)]+2*np.pi-gaps[i],160)
    return center+fit[2]*np.column_stack((np.cos(theta),np.sin(theta)))


def draw(plan,title,target,geo,truth,f,old,new,added,removed):
    xy=geo[:,:2]
    axial=~f['stereo']
    is_strict=removed.any()
    fake_rows=[r for r in added if r['fake_seed']]
    false_nodes=set(int(i) for r in fake_rows for i in r['nodes'])
    if target is None:
        chosen=fake_rows[0]
        focus=set(map(int,chosen['nodes']))
        owners=np.unique(truth[chosen['nodes']])
    else:
        focus=set(map(int,np.flatnonzero((truth==target)&axial)))
        owners=[target]
        if title=='真轨与假种子同时增加':
            focus.update(false_nodes)
            owners=np.unique(truth[list(focus)])
    target_stereo=set()
    for row in old+new:
        if row['match']==target and target is not None:
            target_stereo.update(row['stereo'])
    relevant_removed=np.flatnonzero(removed & np.isin(truth,owners))
    zone=sorted(focus|target_stereo)
    if is_strict:
        zone=sorted(set(zone)|set(relevant_removed))
    lo=xy[zone].min(0)
    hi=xy[zone].max(0)
    pad=max(12.,.10*float(max(hi-lo)))
    fig,axes=plt.subplots(2,3,figsize=(16,10.8))
    colors={int(t):plt.get_cmap('tab10')(i%10) for i,t in enumerate(owners)}
    headings=('真值命中','成熟两级','0.575 删孤点后' if is_strict else '成熟两级 + Yu CA + 斜丝确认')

    def render_tracks(ax,rows,additions,zoom):
        for row in rows:
            idx=row['nodes']
            extra=id(row) in additions
            relevant=bool(set(idx)&focus) or (target is not None and row['match']==target)
            c=('#cd3732' if row['fake_seed'] or row['match'] is None else '#17815f') if extra else ('#566393' if relevant else '#acbac7')
            alpha=1. if relevant or extra else .42
            line=arc(row['fit'],xy[idx])
            ax.plot(*line.T,color=c,lw=1.8 if relevant or extra else .65,alpha=alpha,zorder=3)
            ax.scatter(*xy[idx].T,c=c,s=16 if relevant or extra else 7,alpha=alpha,zorder=4)
            if zoom and (relevant or extra) and row['stereo']:
                ax.scatter(*xy[row['stereo']].T,marker='^',s=32,facecolors='none',edgecolors=c,zorder=5)

    for row in range(2):
        for col in range(3):
            ax=axes[row,col]
            zoom=row==1
            ax.scatter(*xy[axial].T,marker='.',s=12,c='#c1cbd5',alpha=.63,zorder=1)
            if col==0:
                if zoom and not is_strict:
                    u,v=f['pairs']
                    edges=(axial[u]&axial[v]&(f['p']>=.4)&np.isin(u,list(focus))&np.isin(v,list(focus)))
                    ax.add_collection(LineCollection(xy[f['pairs'][:,edges].T],colors='#90a2b3',linewidths=.8,alpha=.55))
                for tid,c in colors.items():
                    own=(truth==tid)&axial
                    ax.scatter(*xy[own].T,marker='x',s=36,color=c,label=f'T{tid}',zorder=5)
                ax.legend(loc='best',fontsize=8,ncol=2)
            elif col==1:
                render_tracks(ax,old,set(),zoom)
            else:
                render_tracks(ax,new,{id(r) for r in added},zoom)
            if is_strict:
                sel=relevant_removed if zoom else np.flatnonzero(removed)
                ax.scatter(*xy[sel].T,marker='x',c='#c13c88',s=28 if zoom else 12,alpha=.8,zorder=6)
            elif col!=0:
                ax.scatter(*xy[list(focus)].T,s=38,facecolors='none',edgecolors='#814cb0',lw=.85,zorder=5)
            if zoom and col and target is not None:
                matched=[r for r in (old if col==1 else new) if r['match']==target]
                if matched:
                    state='粗三维已确认' if any(r['seed'] for r in matched) else '直丝已匹配，粗三维未通过'
                    n=max(int((truth[r['nodes']]==target).sum()) for r in matched)
                    label=f'T{target}  ·  {state}\n保留 {n}/{int(((truth==target)&axial).sum())} 个直丝点'
                else:
                    label=f'T{target}  ·  直丝漏轨'
                ax.text(.025,.975,label,transform=ax.transAxes,va='top',fontsize=9,zorder=9,
                        bbox=dict(facecolor='white',edgecolor='#c8d0da',alpha=.92,pad=3))
            ax.set_title(('局部  ' if zoom else '全事例  ')+headings[col],fontsize=12)
            xlim=(lo[0]-pad,hi[0]+pad) if zoom else (xy[:,0].min()-12,xy[:,0].max()+12)
            ylim=(lo[1]-pad,hi[1]+pad) if zoom else (xy[:,1].min()-12,xy[:,1].max()+12)
            ax.set(xlim=xlim,ylim=ylim,xlabel='x / mm',ylabel='y / mm',aspect='equal')
            ax.grid(alpha=.18)
    def counts(rows):
        return len({r['match'] for r in rows if r['seed']}),sum(r['fake_seed'] for r in rows)
    before,after=counts(old),counts(new)
    target_label=f'  |  T{target}' if target is not None else ''
    fig.suptitle(f'事件 {plan["event"]}  |  {title}{target_label}  |  正确粗三维种子 {before[0]} → {after[0]}  |  假种子 {before[1]} → {after[1]}',fontsize=16,y=.981)
    text=('紫红 × = 0.575 联合零度点（局部为目标真轨）' if is_strict
          else '空心紫圈 = 诊断命中   绿色 = 新增匹配候选   红色 = 新增直丝假轨或粗三维假种子   空心三角 = 确认斜丝')
    fig.text(.5,.026,text+'   |   所有点为丝中心的 XY 投影',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.055,1,.956))
    path=OUT/f'event_{plan["event"]:05d}.png'
    fig.savefig(path,dpi=156)
    plt.close(fig)
    return path


def main():
    yu.init_worker()
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    contract=read(yu.OUT/'contract.json')
    plans={p['event']:p for p in contract['plan']}
    assert contract['hashes'][yu.YU_SOURCE.name]==probe.sha(yu.YU_SOURCE)
    delta=read(yu.OUT/'strict_cut'/'summary.json')['paired_seed_deltas']
    assert sum(v for k,v in delta.items() if int(k)<0)
    strict_eid=next(p['event'] for p in contract['plan'] if
        read(yu.OUT/'strict_cut'/f"event_{p['event']:05d}.json")['arm']['seeds']['matched_tracks'] <
        read(yu.OUT/f"event_{p['event']:05d}.json")['methods']['joint_baseline']['seeds']['matched_tracks'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=probe.JointEventDataset(probe.DATA_ROOT,'test')
    dataset=probe.DeadtimeGraphDataset(source,probe.OVERLAY,probe.DATA_ROOT)
    model=probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    OUT.mkdir(exist_ok=True)
    entries=[]
    for eid,target,title in CASES+[(strict_eid,None,'高阈值删点导致种子损失')]:
        plan,f,geo,d,truth,base=yu.prepare(plans[eid],dataset,source.geometry,model,device)
        actual=read(yu.OUT/f'event_{eid:05d}.json')['methods']
        before=reconstruct(base,f,geo,d,truth,actual['joint_baseline'])
        is_strict=eid==strict_eid and title.startswith('高阈值')
        mask=yu.orphan_masks(f)['joint_0.575' if is_strict else 'joint_0.400']
        filtered=dict(f,p=f['p'].copy())
        filtered['p'][mask[f['pairs']].any(0)]=0.
        stable,_=probe.axial_two_pass(geo,d,f['pairs'],filtered['p']) if mask.any() else (base,None)
        if is_strict:
            expected=read(yu.OUT/'strict_cut'/f'event_{eid:05d}.json')['arm']
            after=reconstruct(stable,filtered,geo,d,truth,expected)
            target=min({r['match'] for r in before if r['seed']}-{r['match'] for r in after if r['seed']})
            added=[]
        else:
            _,guarded,_=yu.added_tracks(filtered,geo,d,stable,mask)
            expected=actual['ca_stereo']
            after=reconstruct(stable+guarded,filtered,geo,d,truth,expected)
            added=after[len(stable):]
        path=draw(plan,title,target,geo,truth,f,before,after,added,mask if is_strict else np.zeros(len(geo),bool))
        entries.append(dict(event=eid,title=title,target=target,image=path.name,
                            seeds_before=actual['joint_baseline']['seeds'],seeds_after=expected['seeds']))
        print(eid,title,path.name,flush=True)
    probe.save_json(OUT/'cases.json',entries)
    report=['# Yu CA 与孤点诊断 · 六联图','',
            '上排是全事例，下排是局部放大。每行从左到右是按真值标注的命中、成熟两级结果、实验分支结果。紫圈圈出目标或新增假候选用到的命中。各图均为丝中心的 XY 投影。','']
    for r in entries:
        a,b=r['seeds_before'],r['seeds_after']
        target=f'，T{r["target"]}' if r['target'] is not None else ''
        report.extend([f'## {r["event"]} · {r["title"]}', '',
                       f'正确粗三维种子 {a["matched_tracks"]} → {b["matched_tracks"]}，假种子 {a.get("fake_candidates",0)} → {b.get("fake_candidates",0)}{target}。','',
                       f'![事件 {r["event"]} 六联图](</{(OUT/r["image"]).as_posix()}>)',''])
    (OUT/'图册.md').write_text('\n'.join(report),encoding='utf-8')


if __name__=='__main__':
    main()
