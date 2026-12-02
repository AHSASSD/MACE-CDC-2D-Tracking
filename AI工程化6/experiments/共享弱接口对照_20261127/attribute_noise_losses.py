"""Attribute paired noise losses at frozen scores and with oracle late removal."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch

from evaluate_noise_stress import ROOT, base, observed_pair, read_events


ARMS = ('clean','noisy','late_drop','restore_signal_scores')


def counterfactuals(clean,noisy):
    f,geo,d,truth = clean
    nf,ngeo,nd,ntruth = noisy
    signal = np.flatnonzero(ntruth>=0)
    assert np.array_equal(ntruth[signal],truth) and np.array_equal(nf['cells'][signal],f['cells'])
    assert np.array_equal(nd[signal],d)
    inverse = np.full(len(nd),-1,int)
    inverse[signal] = np.arange(len(signal))
    mapped = inverse[nf['pairs']]
    keep = (mapped>=0).all(0)
    key = lambda pairs: pairs[0]*len(truth)+pairs[1]
    x,y = np.argsort(key(f['pairs'])),np.argsort(key(mapped[:,keep]))
    assert np.array_equal(f['pairs'][:,x],mapped[:,keep][:,y])
    ids = np.flatnonzero(keep)[y]
    late = f['p'].copy()
    late[x] = nf['p'][ids]
    restored = nf['p'].copy()
    restored[ids] = f['p'][x]
    return (clean,noisy,(dict(f,p=late),geo,d,truth),(dict(nf,p=restored),ngeo,nd,ntruth))


def phases(packet):
    probe = base.probe
    f,geo,d,truth = packet
    p,pairs,stereo,cells = (f[k] for k in ('p','pairs','stereo','cells'))
    aa = ~stereo
    ids,sizes = np.unique(truth[aa & (truth>=0)],return_counts=True)
    eligible = {int(i):int(n) for i,n in zip(ids,sizes) if n>=5 and
                len(np.unique(cells[(truth==i)&stereo]))>=2}
    a,b = pairs
    own = aa[a]&aa[b]&(truth[a]==truth[b])&(truth[a]>=0)
    component = {}
    for tag,use in (('graph',own),('strict',own&(p>=.7)),('loose',own&(p>=.575))):
        e = pairs[:,use]
        _,labels = connected_components(coo_matrix((np.ones(e.shape[1]),e),
                                    shape=(len(truth),len(truth))),directed=False)
        component[tag] = {t:int(np.unique(labels[aa&(truth==t)],return_counts=True)[1].max()) for t in eligible}

    axial,_ = probe.axial_two_pass(geo,d,pairs,p)
    joint,_ = probe.attach_stereo(axial,geo,d,cells,pairs,p,probe.DEFAULT_CONFIG)
    proposals = probe.coarse.propose(joint,geo,d,cells,pairs,p,refine=False)
    final,_ = probe.coarse.select(joint,proposals,geo,cells,'guarded_loose')
    details = {t:dict(graph=component['graph'][t],strict=component['strict'][t],loose=component['loose'][t],
                      need=max(5,(n+1)//2),axial=False,joint_stereo=False,pool=False,hypothesis=False,seed=False)
               for t,n in eligible.items()}
    for raw,proposal,track in zip(joint,proposals,final):
        ix = np.asarray([i for i in raw['indices'] if aa[i]],int)
        tids,counts = np.unique(truth[ix],return_counts=True)
        i = int(counts.argmax())
        tid,n = int(tids[i]),int(counts[i])
        if tid not in eligible or n/len(ix)<.8 or n/eligible[tid]<.5:
            continue
        q = details[tid]
        q['axial'] = True
        candidates = np.asarray(proposal['pool'],int)
        previous = np.asarray([i for i in raw['indices'] if stereo[i]],int)
        q['joint_stereo'] |= len(np.unique(cells[previous[truth[previous]==tid]]))>=2
        q['pool'] |= len(np.unique(cells[candidates[truth[candidates]==tid]]))>=2
        q['hypothesis'] |= bool(proposal['hypotheses'])
        ss = np.asarray(track['confirmed_stereo_indices'],int)
        correct = ss[truth[ss]==tid]
        q['seed'] |= (track['coarse_3d']['seed_ready'] and len(np.unique(cells[correct]))>=2 and
                      len(correct)/max(1,len(ss))>=.8)
    seeds = probe.seeds(final,truth,stereo,cells)
    assert sum(d['seed'] for d in details.values())==seeds.get('matched_tracks',0)
    assert len(details)==seeds['truth_tracks']
    return dict(seeds=seeds,details=details)


def evaluate(clean,noisy):
    return dict(zip(ARMS,map(phases,counterfactuals(clean,noisy))))


def summarize(rows):
    totals = {name:Counter() for name in ARMS}
    cause,late_recovered,restored_recovered = Counter(),Counter(),Counter()
    both_recovered = 0
    gains = 0
    for r in rows:
        m = r['methods']
        for name in ARMS:
            totals[name].update(m[name]['seeds'])
        for t,c in m['clean']['details'].items():
            n = m['noisy']['details'][t]
            assert c['graph']==n['graph']
            gains += n['seed'] and not c['seed']
            if not c['seed'] or n['seed']:
                continue
            # Use the first observed failure; component cuts are diagnostics,
            # not a hard requirement for the relaxed downstream extractor.
            if not n['axial']:
                stage = 'low_score_fragmentation' if c['loose']>=c['need']>n['loose'] else 'axial_extraction'
            elif not n['pool']:
                stage = 'stereo_candidate_pool'
            elif not n['hypothesis']:
                stage = 'longitudinal_hypothesis'
            else:
                stage = 'final_stereo_membership'
            cause[stage] += 1
            late = m['late_drop']['details'][t]['seed']
            restored = m['restore_signal_scores']['details'][t]['seed']
            late_recovered[stage] += late
            restored_recovered[stage] += restored
            both_recovered += late and restored
    return dict(seeds=totals,clean_only_by_first_failure=cause,noisy_only=gains,
                clean_only_recovered_by_late_drop=late_recovered,
                clean_only_recovered_by_restoring_signal_scores=restored_recovered,
                recovered_in_both_counterfactuals=both_recovered)


def main():
    probe = base.probe
    base.budget.make_worker()
    root = probe.DATA_ROOT.parent/'joint_training/noise_stress_20261129'
    prior = json.loads((root/'contract.json').read_text(encoding='utf-8'))
    out = root/'attribution'
    out.mkdir(exist_ok=True)
    geo = probe.DATA_ROOT/'wire_geometry.npy'
    assert probe.sha(geo)==prior['geometry'] and probe.sha(probe.WITH_D)==prior['weights'][0]
    for name,(size,mt) in prior['files'].items():
        stat = (ROOT/name).stat()
        assert (stat.st_size,stat.st_mtime_ns)==(size,mt)
    contract = dict(stress=probe.sha(root/'contract.json'),code=probe.sha(Path(__file__)))
    manifest = out/'contract.json'
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding='utf-8'))==contract
    else:
        probe.save_json(manifest,contract)
    geometry = np.load(geo)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = probe.init_model(probe.JointInteractionNetwork(chunk_size=65536),probe.WITH_D,device)
    pending = {}
    done_count = 0

    def drain():
        nonlocal done_count
        ready,_ = wait(pending,return_when=FIRST_COMPLETED)
        for future in ready:
            eid = pending.pop(future)
            result = future.result()
            reference = json.loads((root/f'event_{eid:05d}.json').read_text(encoding='utf-8'))['methods']
            for name in ('clean','noisy'):
                assert result[name]['seeds']==reference['baseline_'+name]['seeds']
            probe.save_json(out/f'event_{eid:05d}.json',dict(event=eid,methods=result))
            done_count += 1
            if done_count%10==0:
                print(f'{done_count}/100',flush=True)

    with ProcessPoolExecutor(max_workers=4,initializer=base.budget.make_worker) as pool:
        for name,ids in prior['plans'].items():
            todo = [eid for eid in ids if not (out/f'event_{eid:05d}.json').exists()]
            done_count += len(ids)-len(todo)
            if not todo:
                continue
            for eid,frame in sorted(read_events(ROOT/name,todo).items()):
                clean,noisy,_ = observed_pair(frame)
                first,second = [base.prepare(f,f.d.to_numpy(),geometry,model,device) for f in (clean,noisy)]
                pending[pool.submit(evaluate,first,second)] = eid
                if len(pending)>=8:
                    drain()
        while pending:
            drain()
    rows = [json.loads((out/f'event_{eid:05d}.json').read_text(encoding='utf-8'))
            for ids in prior['plans'].values() for eid in ids]
    assert len(rows)==100
    probe.save_json(out/'summary.json',dict(events=len(rows),**summarize(rows)))


if __name__=='__main__':
    main()
