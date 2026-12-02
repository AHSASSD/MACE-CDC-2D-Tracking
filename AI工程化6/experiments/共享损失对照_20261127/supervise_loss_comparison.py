"""Supervise the two standalone training arms inside one Slurm allocation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read(path, default):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def completed(directory):
    if not (directory/'training_state_joint_no_time.pth').is_file():
        return 0
    rows = read(directory/'training_history.json', [])
    progress = read(directory/'training_progress.json', {})
    saved = int(rows[-1]['epoch']) if rows else 0
    return max(saved, int(progress['epoch'])) if progress.get('status')=='complete' else saved


def stop(child, grace=15):
    # The child owns a dedicated session. Leave Slurm and other jobs alone.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    # An exited trainer can still leave workers in its process group.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def watch(directory, arm, target, launch, deadline, stall=1200, poll=15):
    failures = 0
    directory.parent.mkdir(parents=True, exist_ok=True)

    def record(status, **details):
        packet = dict(arm=arm,status=status,job=os.getenv('SLURM_JOB_ID'),unix=time.time(),**details)
        with (directory.parent/'supervisor_events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(packet)+'\n')
        print('WATCHDOG',json.dumps(packet),flush=True)

    while completed(directory) < target:
        if time.time() >= deadline:
            record('deadline',completed_epoch=completed(directory))
            return False
        before = completed(directory)
        progress_path = directory/'training_progress.json'
        last = read(progress_path,{})
        seen = time.monotonic()
        child = launch()
        record('started',completed_epoch=before,pid=child.pid,previous_failures=failures)
        failure = None
        try:
            while child.poll() is None:
                if time.time() >= deadline:
                    record('deadline',completed_epoch=completed(directory))
                    return False
                now = read(progress_path,{})
                if now != last:
                    last,seen = now,time.monotonic()
                if time.monotonic()-seen >= stall:
                    failure = 'progress_timeout'
                    break
                time.sleep(min(poll,max(.01,deadline-time.time())))
        finally:
            if child.poll() is None:
                stop(child)
            elif child.returncode != 0:
                # The trainer can die before its DataLoader workers are reaped.
                stop(child)
        after = completed(directory)
        if after >= target:
            break
        failures = 0 if after > before else failures+1
        record('retry' if failures < 3 else 'gave_up', reason=failure or 'process_exited',
               exit_code=child.returncode,completed_epoch=after,consecutive_no_progress=failures)
        if failures >= 3:
            return False
    record('complete',completed_epoch=completed(directory))
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', required=True)
    p.add_argument('--deadline',type=int,required=True)
    args = p.parse_args()
    root = Path.cwd()
    def interrupt(_sig,_frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,interrupt)
    with (root/'shared_loss_guard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in ('control','balanced'):
            run = 'shared_loss_'+arm
            folder = root/'joint_training'/run
            state = folder/'training_state_joint_no_time.pth'

            def launch():
                argv = [sys.executable,'-u','STEP2_训练模型.py','--run-tag',run,'--epochs','6',
                        '--chunk-size','131072','--dataset-root',args.dataset_root,'--without-d',
                        '--deadtime-overlay','deadtime_overlay_100ns_20261126.json',
                        '--initialize-from','initial_epoch18_state.pth','--shared-loss-comparison',arm]
                if state.is_file():
                    argv.extend(('--resume',str(state)))
                elif folder.exists():
                    folder.rename(folder.with_name(run+'.uninitialized.'+str(time.time_ns())))
                return subprocess.Popen(argv,start_new_session=True)

            if not watch(folder,arm,6,launch,args.deadline):
                return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
