#!/bin/bash
#SBATCH --job-name=classical_repetitions
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/classical_repetitions.%j.out

set -eo pipefail

SAGRA_PROJECT_DIR="${SAGRA_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}}"
cd -- "$SAGRA_PROJECT_DIR"
source ./slurm_environment.sh
# The common experiment engine imports TF, but these fits run on CPU only.
export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=2

exec srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    "$SAGRA_PYTHON" -u run_classical_repetitions.py "$@"
