#!/bin/bash
# ============================================================================
# realdata_run.sh -- four trial analyses (GTSG, NCOG, NCCTG OS, NCCTG RFS) and their figures
#   bash realdata_run.sh check     quick 5-minute test of one trial on the login node
#   bash realdata_run.sh submit    4 SLURM jobs, one per trial (run alongside the simulation)
#   bash realdata_run.sh status    which trials have finished
#   bash realdata_run.sh figures   figures (PNG) and LaTeX tables from the results
#   bash realdata_run.sh pack      zip results, figures, tables and logs for upload
# ============================================================================
WORK_DIR="${WORK_DIR:-$HOME/QTEG_NPH_v521}"; CONDA_ENV="${QTEG_ENV:-$HOME/qteg_nph_env}"
_activate() {
    module load miniconda3/25.5.1 2>/dev/null || true; eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "${CONDA_ENV}" 2>/dev/null || true; unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
    cd "${WORK_DIR}" || { echo "ERROR: ${WORK_DIR} not found"; exit 1; }
    [ -f master_entropy.json ] || { echo "master_entropy.json missing (run registration first)"; exit 1; }
}
_py() { "$CONDA_PREFIX/bin/python" "$@"; }
case "${1:-help}" in
check)
    _activate; mkdir -p logs; _py realdata52.py --trial gastric --quick --out realdata_check && echo "check OK (quick results in realdata_check/, not used)" ;;
submit)
    _activate; mkdir -p logs realdata; sbatch --array=0-3 slurm_realdata.slurm ;;
status)
    _activate; squeue -u "$USER" --format="%.18i %.14j %.8T %.10M %R" | grep -i real
    for t in gastric ncog colon colon_rfs; do [ -f "realdata/results_${t}.json" ] && echo "done:    $t" || echo "pending: $t"; done ;;
figures)
    _activate; _py -c "import matplotlib" 2>/dev/null || { echo "matplotlib not installed: run 'pack' and upload; figures can be made from the zip"; exit 1; }
    _py figures52_real.py realdata figures_real ;;
pack)
    _activate; zip -qr realdata_outputs.zip realdata figures_real logs/realdata_* 2>/dev/null; ls -lh realdata_outputs.zip
    echo "Upload realdata_outputs.zip." ;;
*) sed -n '2,9p' "$0" ;;
esac
