#!/bin/bash
#SBATCH --job-name=ai6-separate-shared
#SBATCH --partition=gpu_v100
#SBATCH --qos=ogsp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --time=06:00:00
set -euo pipefail
export XDG_RUNTIME_DIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MACE_GRAPH_CACHE="${MACE_GRAPH_CACHE:-${HOME}/ai6_graph_cache_v1}"
data="$HOME/network_datasets/ai6/joint_event_dataset"
initial="$HOME/network_datasets/ai6/joint_training/evaluation_snapshot_epoch126_1794052868/best_interaction_network_joint_no_time.pth"
printf '%s  %s\n' '5f3f02409399cd62efce5f254be02fa004237fb61a5b4717681cad1ad90cdcac' "$initial" | sha256sum -c -
exec srun --ntasks=1 --container-image="$HOME/pytorch-24.08-ssh.sqsh" \
    --container-mounts=/seu_share:/seu_share,/seu_share2:/seu_share2,/seu_nvme:/seu_nvme \
    --container-workdir="$PWD" --container-writable --no-container-remap-root \
    python -u train_separate_shared_head.py "$data" deadtime_overlay_100ns_20261126.json \
    "$initial" joint_training/separate_shared_head_20261129 --epochs 40
