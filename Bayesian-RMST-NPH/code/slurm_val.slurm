#!/bin/bash
#SBATCH --job-name=QTEG521val
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/val_%A_%a.out
#SBATCH --error=logs/val_%A_%a.err
# Tail-probability validation, step 2: array task K refits the datasets with id % NCHUNK == K (restartable).
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$WORKDIR"; mkdir -p logs validation
module load miniconda3/25.5.1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"
unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$CONDA_PREFIX/bin/python" validate52.py run "${SLURM_ARRAY_TASK_ID}" "${NCHUNK:-150}" results
