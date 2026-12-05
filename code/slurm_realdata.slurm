#!/bin/bash
#SBATCH --job-name=QTEG521real
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/realdata_%A_%a.out
#SBATCH --error=logs/realdata_%A_%a.err
# One array task per trial endpoint: 0 gastric, 1 ncog, 2 colon, 3 colon_rfs.
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$WORKDIR"; mkdir -p logs realdata
module load miniconda3/25.5.1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"
unset PYTHONPATH; export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
TRIALS=(gastric ncog colon colon_rfs)
"$CONDA_PREFIX/bin/python" realdata52.py --trial "${TRIALS[$SLURM_ARRAY_TASK_ID]}" --out realdata
