#!/bin/bash
# ============================================================================
# v716_run.sh -- Paper A v7.16 targeted computations (post hoc; stored results are only read)
# Run from the v716 folder inside the code folder (the folder that holds manifest.json).
#
#   bash v716_run.sh check       quick check that the project, manifest and results are found
#   bash v716_run.sh start       submit the independent jobs: plan, thresh, mle (36 tasks), pt (40 tasks)
#   bash v716_run.sh tail        after 'plan' has finished: submit the refit array (size set from the plan)
#   bash v716_run.sh status      queue and progress
#   bash v716_run.sh resubmit    resubmit unfinished tail / mle / pt tasks (restart-safe)
#   bash v716_run.sh summarise   submit tailsum, mlesum and ptsum (after everything has finished)
#   bash v716_run.sh pack        list the small output files to download
# ============================================================================
cd "$(dirname "$0")" || exit 1
CONDA_ENV="${QTEG_ENV:-$HOME/qteg_nph_env}"
_activate() {
    module load miniconda3/25.5.1 2>/dev/null || true; eval "$(conda shell.bash hook)" 2>/dev/null || true
    conda activate "${CONDA_ENV}" 2>/dev/null || true; unset PYTHONPATH; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
}
_py() { "$CONDA_PREFIX/bin/python" "$@"; }
SB="sbatch --parsable"
case "${1:-help}" in
check)
    _activate
    [ -f ../manifest.json ] && echo "manifest: OK" || echo "ERROR: ../manifest.json not found (run from code/v716)"
    [ -f ../master_entropy.json ] && echo "entropy: OK" || echo "ERROR: ../master_entropy.json not found"
    echo "result task folders: $(ls -d ../results/task_* 2>/dev/null | wc -l) (expected 3060 main + 144 sensitivity)"
    _py -c "import sys; sys.argv=['x']; import v716; print('import OK; MLE cells:', len(v716.mle_cells()))" ;;
start)
    _activate; mkdir -p logs
    J1=$($SB --export=ALL,STEP=plan   --mem=16G --time=06:00:00 -o logs/plan_%j.out   slurm_v716.slurm); echo "plan   job $J1"
    J2=$($SB --export=ALL,STEP=thresh --mem=32G --time=24:00:00 -o logs/thresh_%j.out slurm_v716.slurm); echo "thresh job $J2"
    J3=$($SB --export=ALL,STEP=mle --array=0-35%36 --mem=8G --time=12:00:00 -o logs/mle_%A_%a.out slurm_v716.slurm); echo "mle    array $J3"
    J4=$($SB --export=ALL,STEP=pt  --array=0-39%40 --mem=24G --time=24:00:00 -o logs/pt_%A_%a.out  slurm_v716.slurm); echo "pt     array $J4"
    echo "When the plan job has finished (bash v716_run.sh status), run: bash v716_run.sh tail" ;;
tail)
    _activate; mkdir -p logs
    [ -f out/tail/plan.json ] || { echo "plan not finished yet (out/tail/plan.json missing)"; exit 1; }
    NF=$(_py -c "import json;print(len(json.load(open('out/tail/plan.json'))['entries']))")
    NCHUNK=$(( (NF + 999) / 1000 )); [ $NCHUNK -lt 1 ] && NCHUNK=1; [ $NCHUNK -gt 400 ] && NCHUNK=400
    echo "$NF fits -> $NCHUNK array tasks"; echo $NCHUNK > out/tail/nchunk.txt
    $SB --export=ALL,STEP=tail,NCHUNK=$NCHUNK --array=0-$((NCHUNK-1))%200 --mem=8G --time=24:00:00 \
        -o logs/tail_%A_%a.out slurm_v716.slurm ;;
status)
    _activate; squeue -u "$USER" -h -o "%j %T" | grep -i QTEG716 | sort | uniq -c
    [ -f out/tail/plan.json ] && echo "plan: done" || echo "plan: not finished"
    if [ -d out/tail/chunks ]; then
        D=$(cat out/tail/chunks/*.jsonl 2>/dev/null | wc -l)
        NF=$(_py -c "import json;print(len(json.load(open('out/tail/plan.json'))['entries']))"); echo "tail refits: $D / $NF"
    fi
    [ -f out/thresh_uncertainty.csv ] && echo "thresh: done" || echo "thresh: not finished"
    echo "mle cells: $(ls out/mle/*.npz 2>/dev/null | wc -l) / 36"
    echo "pt runs:   $(ls out/pt/*.json 2>/dev/null | wc -l) / 40"
    grep -il "error\|traceback" logs/*.out 2>/dev/null | head -5 ;;
resubmit)
    _activate; mkdir -p logs
    if [ -f out/tail/nchunk.txt ]; then
        NCHUNK=$(cat out/tail/nchunk.txt)
        IDS=$(_py - "$NCHUNK" <<'PYEOF'
import json, os, sys
from collections import defaultdict
n = int(sys.argv[1]); P = json.load(open("out/tail/plan.json"))
need = defaultdict(int); did = {tuple(k): i for i, k in enumerate(P["datasets"])}
for ci, rep, m, a, p in P["entries"]:
    need[did[(ci, rep)] % n] += 1
have = defaultdict(int)
for k in range(n):
    f = f"out/tail/chunks/chunk_{k:04d}.jsonl"
    if os.path.exists(f):
        have[k] = sum(1 for _ in open(f))
print(",".join(str(k) for k in range(n) if have[k] < need[k]))
PYEOF
)
        [ -n "$IDS" ] && $SB --export=ALL,STEP=tail,NCHUNK=$NCHUNK --array=$IDS --mem=8G --time=24:00:00 -o logs/tail_%A_%a.out slurm_v716.slurm && echo "tail resubmitted: $IDS"
    fi
    IDS=$(_py -c "
import sys,os; sys.argv=['x']; import v716
print(','.join(str(k) for k,(i,c) in enumerate(v716.mle_cells()) if not os.path.exists(f'out/mle/mle_{i:05d}.npz')))")
    [ -n "$IDS" ] && $SB --export=ALL,STEP=mle --array=$IDS --mem=8G --time=12:00:00 -o logs/mle_%A_%a.out slurm_v716.slurm && echo "mle resubmitted: $IDS"
    IDS=$(_py -c "
import sys,os; sys.argv=['x']; import v716
S=v716.PT_SCEN; print(','.join(str(k) for k in range(40) if not os.path.exists(f'out/pt/pt_seed{k//len(S)+1}_{S[k%len(S)]}.json')))")
    [ -n "$IDS" ] && $SB --export=ALL,STEP=pt --array=$IDS --mem=24G --time=24:00:00 -o logs/pt_%A_%a.out slurm_v716.slurm && echo "pt resubmitted: $IDS" ;;
summarise)
    _activate; mkdir -p logs
    for s in tailsum mlesum ptsum; do
        J=$($SB --export=ALL,STEP=$s --mem=32G --time=08:00:00 -o logs/${s}_%j.out slurm_v716.slurm); echo "$s job $J"
    done ;;
pack)
    ls -la out/*.csv out/*.txt 2>/dev/null
    echo "Download these files (they are small); the folders out/tail/chunks, out/mle and out/pt can stay on the cluster." ;;
*)
    sed -n 2,13p "$0" ;;
esac
