#!/bin/bash
# v723_run.sh -- Paper A v7.23 post hoc computations on a SLURM cluster (run from code/v723)
#   bash v723_run.sh check        environment, inputs and a 2-replicate timing test of each step
#   bash v723_run.sh start        setup, then submit the Wald array (700 tasks) and the U14 array (400 tasks)
#   bash v723_run.sh status       queue state and completed outputs
#   bash v723_run.sh resubmit     resubmit only the array tasks whose output file is missing
#   bash v723_run.sh summarise    SLURM job: waldsum and u14sum -> out/*.csv and out/*_report.txt
#   bash v723_run.sh pack         collect the small summary files into v723_results.zip for download
# Inputs read (never modified): ../manifest.json, ../master_entropy.json, ../results/, ../agg/thresholds.csv,
# ../v716/out/tail_thresholds.csv
set -e
cd "$(dirname "$0")"
_activate() { module load miniconda3/25.5.1 >/dev/null 2>&1; eval "$(conda shell.bash hook)"; conda activate "${QTEG_ENV:-$HOME/qteg_nph_env}"; }
_missing() {
  "$CONDA_PREFIX/bin/python" - "$1" <<'EOF'
import os, sys
import v723 as V
step = sys.argv[1]
if step == "wald":
    paths = [os.path.join(V.OUT, "wald", f"wald_{ci:05d}_{r0:05d}.npz") for ci, c, r0 in V.wald_jobs()]
else:
    paths = [os.path.join(V.OUT, "u14", f"u14_{ci:02d}_{r0:05d}.npz") for ci, c, r0 in V.u14_jobs()]
print(",".join(str(k) for k, p in enumerate(paths) if not os.path.exists(p)))
EOF
}
case "$1" in
  check)
    _activate; mkdir -p logs
    for f in ../manifest.json ../master_entropy.json ../agg/thresholds.csv ../v716/out/tail_thresholds.csv; do
      [ -f "$f" ] && echo "found   $f" || echo "MISSING $f"
    done
    echo "stored result tasks: $(ls -d ../results/task_* 2>/dev/null | wc -l) (expected 3204)"
    export V723_OUT=/tmp/v723_check_$USER V723_WALD_CHUNK=2 V723_U14_CHUNK=2 V723_U14_REPS=2
    rm -rf "$V723_OUT"
    "$CONDA_PREFIX/bin/python" v723.py setup | head -3
    K=$("$CONDA_PREFIX/bin/python" -c "
import v723
print(next(k for k,(i,c,r0) in enumerate(v723.wald_jobs()) if c['scen']=='N3' and c['nA']==200 and c['setting']==20))")
    time "$CONDA_PREFIX/bin/python" v723.py wald "$K"
    time "$CONDA_PREFIX/bin/python" v723.py u14 4
    "$CONDA_PREFIX/bin/python" v723.py waldsum | tail -3
    rm -rf "$V723_OUT"; echo "check finished" ;;
  start)
    _activate; mkdir -p logs out
    "$CONDA_PREFIX/bin/python" v723.py setup
    NW=$("$CONDA_PREFIX/bin/python" v723.py nwald); NU=$("$CONDA_PREFIX/bin/python" v723.py nu14)
    sbatch --export=ALL,STEP=wald --array=0-$((NW-1))%200 --time=03:00:00 --output=logs/wald_%A_%a.out slurm_v723.slurm
    sbatch --export=ALL,STEP=u14 --array=0-$((NU-1))%200 --time=24:00:00 --output=logs/u14_%A_%a.out slurm_v723.slurm ;;
  status)
    _activate
    squeue -u "$USER" --format="%.18i %.12j %.8T %.10M %R" | grep -c QTEG723 | xargs echo "jobs in queue:"
    echo "wald outputs: $(ls out/wald/*.npz 2>/dev/null | wc -l) / $("$CONDA_PREFIX/bin/python" v723.py nwald)"
    echo "u14 outputs:  $(ls out/u14/*.npz 2>/dev/null | wc -l) / $("$CONDA_PREFIX/bin/python" v723.py nu14)"
    echo "failed logs:  $(grep -l -i 'error\|traceback' logs/*.out 2>/dev/null | wc -l)" ;;
  resubmit)
    _activate
    MW=$(_missing wald)
    MU=$(_missing u14)
    [ -n "$MW" ] && sbatch --export=ALL,STEP=wald --array="$MW"%200 --time=06:00:00 --output=logs/wald_%A_%a.out slurm_v723.slurm || echo "wald complete"
    [ -n "$MU" ] && sbatch --export=ALL,STEP=u14 --array="$MU"%200 --time=48:00:00 --output=logs/u14_%A_%a.out slurm_v723.slurm || echo "u14 complete" ;;
  summarise)
    mkdir -p logs
    sbatch --export=ALL,STEP=waldsum --time=06:00:00 --mem=16G --output=logs/waldsum_%j.out slurm_v723.slurm
    sbatch --export=ALL,STEP=u14sum --time=06:00:00 --mem=16G --output=logs/u14sum_%j.out slurm_v723.slurm ;;
  pack)
    rm -f v723_results.zip
    zip -j v723_results.zip out/u14_setup.json out/wald_summary.csv out/wald_report.txt out/u14_rejection.csv out/u14_report.txt
    ls -l v723_results.zip ;;
  *) sed -n 2,10p "$0" ;;
esac
