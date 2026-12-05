#!/bin/bash
# ============================================================================
# val_run.sh -- tail-probability validation and primary probability scale (protocol steps 7-8)
#   bash val_run.sh plan        SLURM job: thresholds + select ~1,500 datasets -> validation/plan.json
#   bash val_run.sh submit      SLURM array (150 tasks) refitting the datasets
#   bash val_run.sh status      queue + datasets finished
#   bash val_run.sh resubmit    resubmit only the array tasks that still have datasets missing
#   bash val_run.sh summarise   tables + report (validation/validation_report.txt); records nothing
#   bash val_run.sh record      summarise and write primary_scale.json (once; unlocks agg_run.sh)
# ============================================================================
WORK_DIR="${WORK_DIR:-$HOME/QTEG_NPH_v521}"; CONDA_ENV="${QTEG_ENV:-$HOME/qteg_nph_env}"; NCHUNK=150
_activate() {
    module load miniconda3/25.5.1 2>/dev/null || true; eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "${CONDA_ENV}" 2>/dev/null || true; unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
    cd "${WORK_DIR}" || { echo "ERROR: ${WORK_DIR} not found"; exit 1; }
}
_py() { "$CONDA_PREFIX/bin/python" "$@"; }
case "${1:-help}" in
plan)
    _activate; mkdir -p logs; sbatch slurm_valplan.slurm ;;
submit)
    _activate; [ -f validation/plan.json ] || { echo "Run 'bash val_run.sh plan' first."; exit 1; }
    mkdir -p logs; sbatch --array=0-$((NCHUNK-1))%200 --export=ALL,NCHUNK=${NCHUNK} slurm_val.slurm ;;
status)
    _activate; squeue -u "$USER" -h -o "%j %T" | grep -i val | sort | uniq -c
    P=$(_py -c "import json;print(len(json.load(open('validation/plan.json'))['datasets']))" 2>/dev/null || echo "?")
    echo "datasets finished: $(ls validation/results/ds_*.json 2>/dev/null | wc -l) / ${P}" ;;
resubmit)
    _activate
    IDS=$(_py - "$NCHUNK" <<'PYEOF'
import json, os, sys
K = int(sys.argv[1]); P = json.load(open("validation/plan.json"))["datasets"]
miss = sorted({d["id"] % K for d in P if not os.path.exists(f"validation/results/ds_{d['id']:05d}.json")})
print(",".join(map(str, miss)))
PYEOF
)
    [ -z "$IDS" ] && { echo "Nothing to resubmit."; exit 0; }
    sbatch --array=${IDS} --export=ALL,NCHUNK=${NCHUNK} slurm_val.slurm ;;
summarise)
    _activate; _py validate52.py summarise ;;
record)
    _activate; _py validate52.py summarise --record ;;
*) sed -n '2,10p' "$0" ;;
esac
