"""Execution diagnostics only (steps 6-7): completion, crashes, fit failures, fallbacks, restarts, ESS and
achieved censoring by cell and method.  Reads no estimate and no true value: comparative performance
aggregation stays locked until the primary probability scale is recorded.

    python exec_check52.py [results_dir]   -> exec_diagnostics.csv and a printed summary
"""
import json, os, sys
import numpy as np
import run_task52 as RT

HERE = os.path.dirname(os.path.abspath(__file__))
res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
man = json.load(open(os.environ.get("QTEG_MANIFEST", os.path.join(HERE, "manifest.json"))))
SUFFIX = ("_fail", "_restart", "_route_fb", "_hessfloor", "_ess_d18", "_reject")
rows = []; n_done = n_crash = 0
for t in man["tasks"]:
    d = os.path.join(res, f"task_{t['task']:05d}")
    if not os.path.exists(os.path.join(d, "DONE")):
        continue
    n_done += 1
    cell = (man["cells_main"] if t["group"] == "main" else man["cells_sens"])[t["cell"]]
    blks = [RT.load_block(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith("block_")]
    B = {k: np.concatenate([b.get(k, np.full(len(b["rep"]), np.nan)) for b in blks]) for k in set().union(*blks)}
    n_crash += int(np.nansum(B.get("crash", 0)))
    r = dict(task=t["task"], group=t["group"], sub=cell["sub"], scen=cell["scen"], nA=cell["nA"], nB=cell["nB"],
             setting=cell["setting"], prior=cell.get("prior", "main"), n=len(B["rep"]),
             cens_A=float(np.nanmean(B["cens_A"])), cens_B=float(np.nanmean(B["cens_B"])))
    for k, v in B.items():
        if k.endswith(SUFFIX):
            r[k] = float(np.nanmin(v)) if k.endswith(("_ess_d18",)) else float(np.nanmean(v))
    rows.append(r)
keys = sorted(set().union(*rows)) if rows else []
with open("exec_diagnostics.csv", "w") as f:
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
print(f"completed tasks {n_done}/{len(man['tasks'])}; crashed replicates {n_crash}")
if rows:
    for suf in ("_fail", "_route_fb", "_restart"):
        cols = [k for k in keys if k.endswith(suf)]
        worst = sorted(((max(r.get(c, 0) or 0 for r in rows), c) for c in cols), reverse=True)[:5]
        print(f"highest {suf[1:]} rates: " + ", ".join(f"{c[:-len(suf)]} {v:.3f}" for v, c in worst))
    dev = max(abs((r["cens_A"] + r["cens_B"]) / 2 - (0.2 if r["setting"] == 20 else 0.4 if r["setting"] == 40 else np.nan))
              for r in rows if r["setting"] in (20, 40) and r["nA"] == r["nB"])
    print(f"largest deviation of achieved pooled censoring from target (1:1 cells): {dev:.3f}")
