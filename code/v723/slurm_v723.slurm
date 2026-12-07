#!/bin/bash
#SBATCH --job-name=QTEG723
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
# Paper A v7.23 post hoc computations. STEP is passed by v723_run.sh; array steps use SLURM_ARRAY_TASK_ID.
# Run from the v723 folder inside the project directory.
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$WORKDIR"; mkdir -p logs
module load miniconda3/25.5.1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"
unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$CONDA_PREFIX/bin/python"
case "$STEP" in
  setup|waldsum|u14sum) "$PY" v723.py "$STEP" ;;
  wald) "$PY" v723.py wald "${SLURM_ARRAY_TASK_ID}" ;;
  u14)  "$PY" v723.py u14 "${SLURM_ARRAY_TASK_ID}" ;;
  *) echo "unknown STEP=$STEP"; exit 1 ;;
esac
