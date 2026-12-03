"""Build compact joint A/S events from the noisy G: export."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from common import DATA_ROOT, EDGE_FEATURES, NODE_FEATURES, save_json, sha
from prepare_deadtime_overlay import replay


DEAD_NS = 100.
FIELDS = ['EvtID', 'TrkID', 'HitID', 'CellID', 'd', 't', 'WireType', 'Good', 'CreatProc', 'IsNoiseInjected']


def observed(frame):
    noise = frame.IsNoiseInjected
    if noise.dtype != bool or not frame.HitID.is_unique:
        raise ValueError('Invalid noise flags or repeated HitID')
    signal = frame.loc[~noise].sort_values(['CellID', 't', 'HitID'], kind='stable')
    synthetic = frame.loc[noise].copy()
    if not (synthetic.CreatProc.eq('SyntheticRandomHit').all() and synthetic.TrkID.isna().all()
            and synthetic.t.isna().all() and np.isfinite(signal.t).all()):
        raise ValueError('Noise export disagrees with the validated post-replay format')
    signal['selected'] = signal.Good.eq(True) & signal.CreatProc.eq('ExtendedDecayWithSpin')
    removed, _ = replay(signal[['CellID', 't', 'HitID', 'TrkID', 'selected']].itertuples(index=False, name=None), DEAD_NS)
    kept = signal.loc[signal.selected & ~signal.HitID.isin(removed)]
    synthetic['TrkID'] = -1
    return pd.concat([kept, synthetic]).sort_values('HitID', kind='stable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('G:/exports'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reserve', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'events').mkdir()
    baseline = json.loads((DATA_ROOT / 'dataset_metadata_joint_no_time.json').read_text(encoding='utf8'))
    original = baseline['event_ids']
    reserve = set()
    for path in args.reserve:
        plan = json.loads(path.read_text(encoding='utf8'))['plan']
        for shard in plan.values():
            reserve.update(shard['test'] if isinstance(shard, dict) else shard)
    split = {name: [eid for eid in ids if eid not in reserve or name == 'test'] for name, ids in original.items()}
    split['test'] = sorted(set(split['test']) | reserve)
    all_ids = sum(split.values(), [])
    if len(set(all_ids)) != len(all_ids) or not all(split.values()):
        raise ValueError('Invalid event split')
    expected, seen = set(all_ids), set()
    geo_path = out / 'wire_geometry.npy'
    shutil.copyfile(DATA_ROOT / geo_path.name, geo_path)
    geo = np.load(geo_path)
    inventory, sources = [], {}
    for file in sorted(args.source.glob('CDCSimHit_randomhits_*.csv')):
        sources[file.name] = sha(file)
        frame = pd.read_csv(file, usecols=FIELDS)
        for eid, event in frame.groupby('EvtID', sort=True):
            eid = int(eid)
            if eid not in expected or eid in seen:
                raise ValueError(f'Unexpected or repeated event {eid}')
            event = observed(event)
            cells, drift = event.CellID.to_numpy(np.int64), event.d.to_numpy(float)
            truth, hits = event.TrkID.to_numpy(np.int64), event.HitID.to_numpy(np.int64)
            stereo = np.linalg.norm(geo[cells, 2:4], axis=1) > 1.e-9
            if (not len(cells) or not np.isfinite(drift).all() or not np.array_equal(stereo, event.WireType.eq('Stereo'))
                    or not np.array_equal(truth < 0, event.IsNoiseInjected) or not (truth < 0).any()):
                raise ValueError(f'Invalid observed event {eid}')
            np.savez_compressed(out / 'events' / f'event_{eid:05d}.npz', cell_id=cells, d=drift, hit_id=hits, truth=truth)
            inventory.append(dict(event_id=eid, hits=len(hits), stereo_hits=int(stereo.sum()), noise_hits=int((truth < 0).sum())))
            seen.add(eid)
        print(file.name, len(seen), flush=True)
    if seen != expected:
        raise ValueError(f'Missing {len(expected - seen)} expected events')
    save_json(out / 'event_inventory.json', inventory)
    save_json(out / 'dataset_metadata_joint_no_time.json', dict(
        status='complete', profile='AI6-joint-with-d-noisy-v1', event_ids=split, node_features=NODE_FEATURES,
        edge_features=EDGE_FEATURES, sources=sources, geometry_sha256=sha(geo_path), synthetic_noise=True,
        dead_time_ns=DEAD_NS, noise_timing='post-replay synthetic hits without timestamps',
        noise_edge_labels='negative for all edges touching synthetic hits', time_used=False, truth_is_input=False))
    print('COMPLETE', {k: len(v) for k, v in split.items()}, flush=True)


if __name__ == '__main__':
    main()
