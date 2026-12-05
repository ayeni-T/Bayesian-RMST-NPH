#!/bin/bash
#SBATCH --job-name=QTEG521
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=logs/main_%A_%a.out
#SBATCH --error=logs/main_%A_%a.err
# One array task = one manifest task (up to 1,000 replicates, checkpointed every 100).
# Task id = OFFSET + SLURM_ARRAY_TASK_ID.  --time is overridden by the control script from the pilot.
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$WORKDIR"; mkdir -p logs results
module load miniconda3/25.5.1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"
unset PYTHONPATH; export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
TID=$(( ${OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
echo "task ${TID} on $(hostname) at $(date)"
"$CONDA_PREFIX/bin/python" run_task52.py "${TID}" --out results
echo "task ${TID} finished at $(date)"
