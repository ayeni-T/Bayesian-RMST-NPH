#!/bin/bash
# ============================================================================
# qteg_v521_run.sh -- Paper A protocol v5.2.1: ARCTIC control script
# Order (readiness gates):
#   bash qteg_v521_run.sh pilot-setup    pilot entropy, pilot manifest, 23 pilot cells   (login node, ~1 min)
#   bash qteg_v521_run.sh tests          implementation tests as a SLURM job             (~15 min)
#   bash qteg_v521_run.sh pilot          timing pilot: 23 cells x 50 replicates          (~10 min each)
#   bash qteg_v521_run.sh pilot-summary  runtime/memory/failure table + projected CPU-hours
#   bash qteg_v521_run.sh pack-pilot     zip test log + pilot summary to upload
#   --- after the pilot is reviewed and the protocol PDF is placed here ---
#   bash qteg_v521_run.sh register       master entropy, final manifest, REGISTRATION.json
#   bash qteg_v521_run.sh submit [HOURS] submit all 3,204 tasks (main + sensitivity), max 200 at a time
#   bash qteg_v521_run.sh status         queue + completed tasks
#   bash qteg_v521_run.sh resubmit       resubmit tasks without a DONE file (checkpoints are reused)
#   bash qteg_v521_run.sh exec-check     execution diagnostics only (no performance results)
# ============================================================================
WORK_DIR="${WORK_DIR:-$HOME/QTEG_NPH_v521}"
CONDA_ENV="${QTEG_ENV:-$HOME/qteg_nph_env}"
MAX_CONCURRENT=200
CHUNK=1000
_activate() {
    module load miniconda3/25.5.1 2>/dev/null || true
    eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "${CONDA_ENV}" 2>/dev/null || true
    unset PYTHONPATH; export PYTHONNOUSERSITE=1; export OMP_NUM_THREADS=1
    cd "${WORK_DIR}" || { echo "ERROR: ${WORK_DIR} not found"; exit 1; }
}
_py() { "$CONDA_PREFIX/bin/python" "$@"; }
_ntasks() { _py -c "import json;print(len(json.load(open('manifest.json'))['tasks']))"; }
_missing() {   # prints "OFFSET ids" lines for tasks without DONE
_py - "$CHUNK" <<'PYEOF'
import json, os, sys
B = int(sys.argv[1]); T = json.load(open("manifest.json"))["tasks"]
miss = [t["task"] for t in T if not os.path.exists(f"results/task_{t['task']:05d}/DONE")]
blocks = {}
for i in miss:
    blocks.setdefault(i // B * B, []).append(i - i // B * B)
for off, ids in sorted(blocks.items()):
    print(off, ",".join(map(str, ids)))
PYEOF
}
case "${1:-help}" in
pilot-setup)
    _activate; mkdir -p logs; _py -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
    _py pilot52.py --setup ;;
tests)
    _activate; mkdir -p logs
    sbatch --job-name=QTEG521test --account=YOUR_ACCOUNT --partition=YOUR_PARTITION --time=02:00:00 --mem=4G \
           --output=logs/tests_%j.out --wrap="module load miniconda3/25.5.1; eval \"\$(conda shell.bash hook)\"; conda activate ${CONDA_ENV}; unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1; cd ${WORK_DIR}; \$CONDA_PREFIX/bin/python tests52.py"
    echo "Tests submitted; read logs/tests_*.out (last line must be 'N/N checks passed')." ;;
pilot)
    _activate; mkdir -p logs pilot
    N=$(_py -c "import json;print(len(json.load(open('pilot_cells.json'))))")
    sbatch --array=0-$((N-1)) slurm_pilot.slurm; echo "Pilot: ${N} cells submitted." ;;
pilot-summary)
    _activate; _py pilot52.py --summary | tee pilot/pilot_summary.txt ;;
pack-pilot)
    _activate; zip -qr pilot_outputs.zip pilot/pilot_summary.txt pilot/pilot_summary.json pilot/*.json logs/tests_*.out
    ls -lh pilot_outputs.zip; echo "Upload pilot_outputs.zip." ;;
register)
    _activate
    [ -f manifest.json ] && { echo "manifest.json exists: registration already done."; exit 1; }
    _py register52.py ;;
submit)
    _activate; mkdir -p logs results
    [ -f REGISTRATION.json ] || { echo "Run 'register' first."; exit 1; }
    HOURS="${2:-4}"; N=$(_ntasks); PREV=""
    for (( off=0; off<N; off+=CHUNK )); do
        last=$(( (off+CHUNK-1) < (N-1) ? CHUNK-1 : N-1-off ))
        DEP=""; [ -n "$PREV" ] && DEP="--dependency=afterany:${PREV}"
        PREV=$(sbatch --parsable ${DEP} --time=${HOURS}:00:00 --export=ALL,OFFSET=${off} --array=0-${last}%${MAX_CONCURRENT} slurm_task.slurm)
        echo "tasks ${off}-$((off+last)) submitted as job ${PREV}"
    done ;;
status)
    _activate; squeue -u "$USER" --format="%.18i %.12j %.8T %.10M %R" | head -15
    N=$(_ntasks); D=$(ls results/*/DONE 2>/dev/null | wc -l); echo ""; echo "Completed tasks: ${D}/${N}" ;;
resubmit)
    _activate; mkdir -p logs results; HOURS="${2:-4}"
    _missing | while read off ids; do
        [ -z "$ids" ] && continue
        J=$(sbatch --parsable --time=${HOURS}:00:00 --export=ALL,OFFSET=${off} --array=${ids}%${MAX_CONCURRENT} slurm_task.slurm)
        echo "resubmitted $(echo $ids | tr ',' '\n' | wc -l) tasks (offset ${off}) as job ${J}"
    done ;;
exec-check)
    _activate; _py exec_check52.py results ;;
*) sed -n '2,19p' "$0" ;;
esac
