"""Replay per-cell nonextending dead time on existing simulated event windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def replay(rows, dead_ns):
    """Rows are ordered by cell, signal time and hit ID."""
    removed, shared = [], set()
    previous_cell = None
    for cell, signal, hit, track, selected in rows:
        if cell != previous_cell or signal - winner_time >= dead_ns:
            previous_cell = cell
            winner_time, winner_hit, winner_track, winner_selected = signal, hit, track, selected
        elif selected:
            removed.append(int(hit))
            if winner_selected and track != winner_track:
                shared.add((int(winner_hit), int(track)))
    return removed, sorted(shared)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--ns', type=float, default=100.)
    args = p.parse_args()
    if args.output.exists() or not np.isfinite(args.ns) or args.ns <= 0:
        p.error('Require a new output file and a positive dead time')
    meta = (args.dataset/'dataset_metadata_joint_no_time.json').read_bytes()
    contract = json.loads(meta)
    events = {}
    summary = {}
    expected = {int(eid): split for split, ids in contract['event_ids'].items() for eid in ids}
    sources = contract['sources']
    for path in sorted(args.source.glob('CDCSimHit_*.csv')):
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != sources[path.name]:
            raise ValueError(f'Source hash mismatch: {path.name}')
        frame = pd.read_csv(path, usecols=['EvtID','CellID','t','HitID','TrkID','Good','CreatProc'])
        if not np.isfinite(frame.t).all():
            raise ValueError(f'Nonfinite signal time: {path.name}')
        frame['selected'] = frame.Good.eq(True) & frame.CreatProc.eq('ExtendedDecayWithSpin')
        frame = frame.sort_values(['EvtID','CellID','t','HitID'], kind='stable')
        for eid, event in frame.groupby('EvtID', sort=False):
            if int(eid) in events or not event.HitID.is_unique:
                raise ValueError(f'Duplicate event or hit identity: {eid}')
            removed, shared = replay(event[['CellID','t','HitID','TrkID','selected']].itertuples(index=False,name=None), args.ns)
            stats = summary.setdefault(expected[int(eid)], dict(events=0, removed=0, shared_memberships=0, shared_events=0))
            stats['events'] += 1
            stats['removed'] += len(removed)
            stats['shared_memberships'] += len(shared)
            stats['shared_events'] += bool(shared)
            events[int(eid)] = [removed, shared]
        print(path.name, len(events), flush=True)
    if set(events) != set(expected):
        raise ValueError('Source event coverage mismatch')
    packet = dict(profile='nonextending-deadtime-v1', ns=args.ns, clock='CSV t',
                  dataset_sha256=hashlib.sha256(meta).hexdigest(), summary=summary, events=events)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(packet,separators=(',',':')), encoding='utf-8')
    temporary.replace(args.output)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
