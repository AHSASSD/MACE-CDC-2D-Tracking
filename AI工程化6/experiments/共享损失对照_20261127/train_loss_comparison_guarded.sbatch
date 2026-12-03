#!/bin/bash
#SBATCH --job-name=ai6-shared-loss-test
#SBATCH --partition=gpu_v100
#SBATCH --qos=ogsp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --time=04:00:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_RUNTIME_DIR=/tmp
export MACE_BATCH_SIZE=4 MACE_VAL_BATCH_SIZE=8 MACE_WORKERS=2
export MACE_PIN_MEMORY=1 MACE_ASYNC_TRANSFER=1 MACE_RECOMPUTE=adaptive
export MACE_GRAPH_CACHE="${MACE_GRAPH_CACHE:-${HOME}/ai6_graph_cache_v1}"

end=$(scontrol show job "$SLURM_JOB_ID" -o | sed -n 's/.* EndTime=\([^ ]*\).*/\1/p')
deadline=$(( $(date -d "${end:?Slurm did not report EndTime}" +%s) - 180 ))
data="$HOME/network_datasets/ai6/joint_event_dataset"
exec srun --ntasks=1 --container-image="$HOME/pytorch-24.08-ssh.sqsh" \
    --container-mounts=/seu_share:/seu_share,/seu_share2:/seu_share2,/seu_nvme:/seu_nvme \
    --container-workdir="$PWD" --container-writable --no-container-remap-root \
    python -u supervise_loss_comparison.py --dataset-root "$data" --deadline "$deadline"
