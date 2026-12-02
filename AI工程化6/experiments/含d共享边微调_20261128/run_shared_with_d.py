"""Guard the drift-aware fine-tune, then train its matching triplet head."""
import argparse
import fcntl
from pathlib import Path
import signal
import subprocess
import sys
import time

from supervise_loss_comparison import watch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('initial', type=Path)
    parser.add_argument('deadline', type=int)
    parser.add_argument('epochs', type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    name = 'shared_with_d'
    run_dir = Path('joint_training') / name
    overlay = 'deadtime_overlay_100ns_20261126.json'
    state = run_dir / 'training_state_joint_no_time.pth'

    def launch():
        argv = [sys.executable, '-u', 'STEP2_训练模型.py', '--run-tag', name,
                '--epochs', str(args.epochs), '--chunk-size', '131072',
                '--dataset-root', str(args.dataset), '--shared-with-d',
                '--deadtime-overlay', overlay, '--initialize-from', str(args.initial)]
        if state.is_file():
            argv.extend(('--resume', str(state)))
        elif run_dir.exists():
            run_dir.rename(run_dir.with_name(f'{name}.uninitialized.{time.time_ns()}'))
        return subprocess.Popen(argv, start_new_session=True)

    with Path('shared_with_d.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not watch(run_dir, name, args.epochs, launch, args.deadline):
            return 1
        output = run_dir / 'triplets'
        if (output / 'evaluation.json').exists():
            return 0
        if output.exists():
            output.rename(output.with_name(f'triplets.incomplete.{time.time_ns()}'))
        return subprocess.run([
            sys.executable, '-u', 'experiments/死时间三元组寻迹_20261127/run_shared_triplets.py',
            '--backbone', str(run_dir / 'best_interaction_network_joint_no_time.pth'), 'train',
            '--dataset-root', str(args.dataset), '--overlay', overlay, '--with-d', '--holdout-test',
            '--train-events', '160', '--calibration-events', '32', '--validation-events', '128',
            '--epochs', '16', '--output', str(output),
        ], timeout=max(1, args.deadline-time.time())).returncode


if __name__ == '__main__':
    sys.exit(main())
