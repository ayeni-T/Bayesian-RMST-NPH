#!/bin/bash
#SBATCH --job-name=QTEG716
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Paper A v7.16 post hoc computations. STEP (and NCHUNK for the tail step) are passed by v716_run.sh;
# array steps use SLURM_ARRAY_TASK_ID. Run from the v716 folder inside the project directory.
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$WORKDIR"; mkdir -p logs
module load miniconda3/25.5.1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"
unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$CONDA_PREFIX/bin/python"
case "$STEP" in
  plan|tailsum|thresh|mlesum|ptsum) "$PY" v716.py "$STEP" ;;
  tail) "$PY" v716.py tail "${SLURM_ARRAY_TASK_ID}" "${NCHUNK}" ;;
  mle)  "$PY" v716.py mle "${SLURM_ARRAY_TASK_ID}" ;;
  pt)   "$PY" v716.py pt "${SLURM_ARRAY_TASK_ID}" "${PT_N:-100000}" ;;
  *) echo "unknown STEP=$STEP"; exit 1 ;;
esac
