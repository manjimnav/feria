#!/bin/bash
#SBATCH --job-name=experiment_sagra
#SBATCH --nodes=1
#SBATCH -o logs/experiment_sagra.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=250:00:00
#SBATCH --gpus=1

set -eo pipefail

SAGRA_PROJECT_DIR="${SAGRA_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}}"
cd -- "$SAGRA_PROJECT_DIR"
source ./slurm_environment.sh

exec srun --ntasks=1 --gpus-per-task=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    "$SAGRA_PYTHON" -u slurm_run.py run_reviewer_suite.py \
    --iterations 25 --skip-local --skip-seeds --skip-explainability "$@"
