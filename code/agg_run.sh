#!/bin/bash
# ============================================================================
# agg_run.sh -- simulation aggregation, figures and tables (after the main run and the validation)
#   bash agg_run.sh submit     SLURM job: agg52.py (results -> agg/) then figs52_sim.py (agg/ -> figures_sim/)
#   bash agg_run.sh status     job state and output files
#   bash agg_run.sh figures    re-make figures and tables only, from agg/ and validation/ (minutes, login node)
#   bash agg_run.sh exec       SLURM job: execution diagnostics -> exec_diagnostics.csv + logs/exec_*.out (~10 min)
# Locked: agg52.py refuses to run until primary_scale.json has been written by the validation step.
# Download agg/ (small CSV/JSON) and figures_sim/ (PNG + tables/) when finished.
# ============================================================================
WORK_DIR="${WORK_DIR:-$HOME/QTEG_NPH_v521}"; CONDA_ENV="${QTEG_ENV:-$HOME/qteg_nph_env}"
_activate() {
    module load miniconda3/25.5.1 2>/dev/null || true; eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "${CONDA_ENV}" 2>/dev/null || true; unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
    cd "${WORK_DIR}" || { echo "ERROR: ${WORK_DIR} not found"; exit 1; }
}
case "${1:-help}" in
submit)
    _activate
    [ -f primary_scale.json ] || { echo "LOCKED: primary_scale.json not found (run the tail-probability validation first)."; exit 1; }
    D=$(ls results/*/DONE 2>/dev/null | wc -l); echo "completed tasks: ${D}/3204"
    [ "$D" -lt 3204 ] && { echo "Not all tasks are complete; finish or resubmit them first."; exit 1; }
    mkdir -p logs; sbatch slurm_agg.slurm ;;
status)
    _activate; squeue -u "$USER" --format="%.18i %.12j %.8T %.10M %R" | grep -i agg
    ls -lh agg 2>/dev/null; ls figures_sim 2>/dev/null ;;
figures)
    _activate; "$CONDA_PREFIX/bin/python" figs52_sim.py agg figures_sim validation exec_diagnostics.csv ;;
exec)
    _activate; mkdir -p logs
    sbatch --job-name=QTEGexec --account=YOUR_ACCOUNT --partition=YOUR_PARTITION --time=02:00:00 --mem=16G \
           --output=logs/exec_%j.out --wrap="bash -lc 'module load miniconda3/25.5.1; eval \"\$(conda shell.bash hook)\"; conda activate ${CONDA_ENV}; unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1; cd ${WORK_DIR}; python agg52.py --exec results'" ;;
*) sed -n '2,10p' "$0" ;;
esac
