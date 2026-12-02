"""Offline oracle audit of measurement availability after locking baseline seeds."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
import torch

from compare_blended_edge_graphs import base, matched_ids, observed, read_events, reconstruct


def audit(packet):
    f,geo,d,truth = packet
    ss,cells = f['stereo'],f['cells']
    tracks = [t for t in reconstruct(f,geo,d,f['p']) if t['coarse_3d']['seed_ready']]
    found = matched_ids(tracks,truth,ss,cells)
    taken = np.zeros(len(d),bool)
    fake_taken = np.zeros(len(d),bool)
    for t in tracks:
        taken[t['indices']] = True
        if not matched_ids([t],truth,ss,cells):
            fake_taken[t['indices']] = True
    repair = taken & ~fake_taken
    audit = {}
    for tid in np.unique(truth[truth>=0]):
        aa = (truth==tid)&~ss
        stereo = (truth==tid)&ss
        n = int(aa.sum())
        if n<5 or len(np.unique(cells[stereo]))<2 or tid in found:
            continue
        need = max(5,(n+1)//2)
        free_aa = int((aa&~taken).sum())
        free_ss = len(np.unique(cells[stereo&~taken]))
        can_if_fakes_unlocked = int((aa&~repair).sum())>=need and len(np.unique(cells[stereo&~repair]))>=2
        audit[int(tid)] = dict(need=need,total_axial=n,free_axial=free_aa,free_stereo=int(free_ss),
            axial_blocked=free_aa<need,stereo_blocked=free_ss<2,available_if_fake_unlocked=can_if_fakes_unlocked)
    return dict(audit=audit,found=sorted(found))


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/shared_with_d_20261128/tracklet_roads_20261207'
    out = root/'ownership_audit'
    out.mkdir(exist_ok=True)
    spec_path = root/'contract.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    geo_path = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(probe.WITH_D)==spec['weights'][0] and probe.sha(geo_path)==spec['geometry']
    geo = np.load(geo_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending = {}
    count = 0

    def drain():
        nonlocal count
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for f in done:
            eid = pending.pop(f)
            row = f.result()
            before = json.loads((root/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            assert row['found']==before['found']
            assert len(row['audit'])==before['baseline']['truth_tracks']-len(row['found'])
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,**row))
            count += 1
            if count%50==0:
                print(f'ownership {count}/250',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in spec['test'].items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            count += len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(base.ROOT/'smeared'/name,todo).items()):
                frame,_,_ = observed(frame)
                packet = base.prepare(frame,frame.d.to_numpy(),geo,model,device)
                pending[pool.submit(audit,packet)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    totals = Counter()
    for eid in sum(spec['test'].values(),[]):
        r = json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
        before = json.loads((root/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
        proposed = {t['match'] for t in before['old']+before['geometric']}
        for tid,x in r['audit'].items():
            blocked = x['axial_blocked'] or x['stereo_blocked']
            totals.update(missed=1,measurement_available=not blocked,locked_axial=x['axial_blocked'],
                locked_stereo=x['stereo_blocked'],both=x['axial_blocked'] and x['stereo_blocked'],
                enough_after_releasing_fakes=blocked and x['available_if_fake_unlocked'],
                proposed=int(tid) in proposed)
    probe.save_json(out/'summary.json',dict(events=count,source=probe.sha(spec_path),measurements=totals))


if __name__=='__main__':
    main()
