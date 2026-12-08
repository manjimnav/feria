#!/bin/bash
# Shared initialization, sourced from the project root by both Slurm launchers.

# EasyBuild's CPU detection uses /usr/bin/python3 and its archspec installation.
# Do not let an inherited Conda/venv interpreter or shared libraries replace it.
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/usr/local/sbin
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD
export PYTHONNOUSERSITE=1
hash -r
source /etc/profile
module purge
module load "${TENSORFLOW_MODULE:-TensorFlow/2.11.0-foss-2022a-CUDA-11.8.0}"

# Invoke the venv interpreter directly; activation could restore an inherited PATH.
SAGRA_PYTHON="${SAGRA_VENV:-venv}/bin/python"
if [[ ! -x "$SAGRA_PYTHON" ]]; then
    printf 'No se puede ejecutar %s. Revisa el entorno y su Python base en este nodo.\n' \
        "$SAGRA_PYTHON" >&2
    exit 1
fi
export SAGRA_PYTHON

# Keep BLAS single threaded inside TensorFlow/joblib worker threads.
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export LOKY_MAX_CPU_COUNT="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"
export TF_NUM_INTEROP_THREADS=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONFAULTHANDLER=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.matplotlib}"
mkdir -p -- "$MPLCONFIGDIR"

hostname
printf 'Python: %s | CPU: %s | BLAS: %s | CUDA_VISIBLE_DEVICES: %s\n' \
    "$SAGRA_PYTHON" "$SLURM_CPUS_PER_TASK" "$OPENBLAS_NUM_THREADS" \
    "${CUDA_VISIBLE_DEVICES:-asignado por Slurm en srun}"
