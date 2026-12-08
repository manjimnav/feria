#!/bin/bash
#SBATCH --job-name=explain_sagra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=250:00:00
#SBATCH --gpus=1
#SBATCH --output=logs/explain_sagra.%j.out

set -eo pipefail

SAGRA_PROJECT_DIR="${SAGRA_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}}"
cd -- "$SAGRA_PROJECT_DIR"
SAGRA_VENV="${ANALYSIS_VENV:-${SAGRA_VENV:-venv}}"
source ./slurm_environment.sh

exec srun --ntasks=1 --gpus-per-task=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    "$SAGRA_PYTHON" -u slurm_run.py run_explainability.py "$@"
