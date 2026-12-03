#!/bin/bash
#SBATCH --job-name=ai6-noise-with-d
#SBATCH --partition=gpu_v100
#SBATCH --qos=ogsp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --time=06:00:00
#SBATCH --output=slurm-noise-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export XDG_RUNTIME_DIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MACE_BATCH_SIZE=4 MACE_VAL_BATCH_SIZE=4 MACE_WORKERS=2
export MACE_PIN_MEMORY=1 MACE_ASYNC_TRANSFER=1 MACE_RECOMPUTE=adaptive
if [[ -s "$PWD/graph_cache/manifest.json" ]]; then
    export MACE_GRAPH_CACHE="$PWD/graph_cache"
fi
weights="$HOME/network_datasets/ai6/joint_training/evaluation_snapshot_epoch126_1794052868/best_interaction_network_joint_no_time.pth"
printf '%s  %s\n' '5f3f02409399cd62efce5f254be02fa004237fb61a5b4717681cad1ad90cdcac' "$weights" | sha256sum -c -
state="$PWD/joint_training/joint_with_d_noise_20261203/training_state_joint_no_time.pth"
for attempt in 1 2 3; do
    resume=()
    if [[ -s "$state" ]]; then resume=(--resume "$state"); fi
    if python -u STEP2_训练模型.py --dataset-root "$PWD/dataset" \
          --run-tag joint_with_d_noise_20261203 --epochs 25 --chunk-size 131072 \
          --initial-with-d-weights "$weights" --learning-rate 0.0003 "${resume[@]}"; then
        exit 0
    fi
    echo "Training attempt $attempt failed" >&2
    if [[ ! -s "$state" ]]; then exit 1; fi
done
exit 1
