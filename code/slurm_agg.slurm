#!/bin/bash
#SBATCH --job-name=QTEG521agg
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/agg_%j.out
#SBATCH --error=logs/agg_%j.err
# Comparative aggregation (locked until primary_scale.json exists), then the simulation figures and tables.
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$WORKDIR"; mkdir -p logs agg figures_sim
module load miniconda3/25.5.1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"
unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$CONDA_PREFIX/bin/python" agg52.py results agg && "$CONDA_PREFIX/bin/python" figs52_sim.py agg figures_sim
