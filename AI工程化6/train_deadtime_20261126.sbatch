#!/bin/bash
#SBATCH --job-name=ai6-deadtime-shared
#SBATCH --partition=gpu_v100
#SBATCH --qos=ogsp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --time=06:00:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_RUNTIME_DIR=/tmp
export MACE_BATCH_SIZE=4 MACE_VAL_BATCH_SIZE=8 MACE_WORKERS=2
export MACE_PIN_MEMORY=1 MACE_ASYNC_TRANSFER=1 MACE_RECOMPUTE=adaptive
export MACE_GRAPH_CACHE="${MACE_GRAPH_CACHE:-${HOME}/ai6_graph_cache_v1}"
data="$HOME/network_datasets/ai6/joint_event_dataset"
initial="$(dirname "$PWD")/snapshots/before_deadtime_switch_20261126/training_state_joint_no_time.pth"
state="$PWD/joint_training/shared_without_d/training_state_joint_no_time.pth"
resume=()
if [[ -s "$state" ]]; then resume=(--resume "$state"); fi
exec srun --ntasks=1 --container-image="$HOME/pytorch-24.08-ssh.sqsh" \
    --container-mounts=/seu_share:/seu_share,/seu_share2:/seu_share2,/seu_nvme:/seu_nvme \
    --container-workdir="$PWD" --container-writable --no-container-remap-root \
    python -u STEP2_训练模型.py --run-tag shared_without_d --epochs 25 --chunk-size 131072 \
    --dataset-root "$data" --without-d --deadtime-overlay deadtime_overlay_100ns_20261126.json \
    --initialize-from "$initial" "${resume[@]}"
