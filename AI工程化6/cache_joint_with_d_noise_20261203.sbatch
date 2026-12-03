#!/bin/bash
#SBATCH --job-name=ai6-noise-cache
#SBATCH --partition=6240-36C-192G
#SBATCH --qos=ogsp
#SBATCH --cpus-per-task=2
#SBATCH --time=01:30:00
#SBATCH --output=slurm-cache-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec bash run_ai6_native_python.sh -u graph_cache.py --output "$PWD/graph_cache" --dataset-root "$PWD/dataset"
