"""ARCTIC timing pilot (protocol v5.2.1, readiness gate).  Runtime, memory, failures and diagnostics only:
no comparative performance is computed, and nothing is tuned on it.  Uses a separate pilot entropy, so
no pilot dataset coincides with a main-study dataset.

    python pilot52.py --setup            # pilot entropy + manifest_pilot.json + list of pilot cells
    python pilot52.py --cell K           # run 50 replicates of pilot cell K (one SLURM array task)
    python pilot52.py --summary          # timing table and projected CPU-hours for the full design
"""
import argparse, json, os, resource, secrets, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT_ENTROPY = os.path.join(HERE, "pilot_entropy.json")
os.environ["QTEG_ENTROPY_FILE"] = PILOT_ENTROPY
import cfg52 as C  # noqa: E402
import manifest52  # noqa: E402
import run52  # noqa: E402
import run_task52  # noqa: E402

PILOT_DIR = os.path.join(HERE, "pilot")
N_REP = 50
KEEP = ("_fail", "_restart", "_route_fb", "_hessfloor", "_acc", "_acc_ind", "_acc_rw", "_ess_d18", "_esst_d18",
        "_ess_d6", "_ess_lhr60", "_pk_nvalid", "_reject", "_nconv")


def pilot_cells():
    man = json.load(open(os.path.join(HERE, "manifest_pilot.json")))
    M, Sx = man["cells_main"], man["cells_sens"]
    pick = lambda L, **kw: next(c for c in L if all(c.get(k) == v for k, v in kw.items()))
    cells = []
    for n in C.SIZES:
        cells.append(pick(M, sub="main", scen="U2", nA=n, target=0.4))           # targeted: 12 Bayesian models
        cells.append(pick(M, sub="null_eval", scen="N3", nA=n, target=0.4))      # crossing null, 8 models
    cells += [pick(M, sub="null_eval", scen="N4", nA=200, target=0.2),
              pick(M, sub="main", scen="A9", nA=200, target=0.2),                # long follow-up (extended)
              pick(M, sub="pilot", scen="U10", nA=200),                          # 156-month follow-up
              pick(M, sub="pilot", scen="U6", nA=200),
              pick(M, sub="main", scen="U11", nA=200, target=0.4),               # targeted + peaks
              pick(M, sub="extrap", scen="U2", nA=200, t_end=24.0),
              pick(M, sub="extrap", scen="U2", nA=200, t_end=36.0),
              pick(M, sub="extrap", scen="A3", nA=100, t_end=24.0),
              pick(M, sub="alloc_null_eval", scen="N4", nA=100),
              pick(Sx, prior="tight", scen="U2", nA=100), pick(Sx, prior="v3", scen="U2", nA=100),
              pick(Sx, prior="geom", scen="U2", nA=100), pick(Sx, prior="v3", scen="N3", nA=30)]
    return cells


def setup():
    if not os.path.exists(PILOT_ENTROPY):
        json.dump({"entropy": secrets.randbits(128), "purpose": "timing pilot only"}, open(PILOT_ENTROPY, "w"))
    manifest52.MANIFEST = os.path.join(HERE, "manifest_pilot.json"); manifest52.build()
    cells = pilot_cells()
    json.dump(cells, open(os.path.join(HERE, "pilot_cells.json"), "w"), indent=1)
    print(f"{len(cells)} pilot cells x {N_REP} replicates; submit with: sbatch --array=0-{len(cells) - 1} slurm_pilot.slurm (or: bash qteg_v521_run.sh pilot)")


def run_cell(k):
    cells = json.load(open(os.path.join(HERE, "pilot_cells.json"))); cell = cells[k]
    os.makedirs(PILOT_DIR, exist_ok=True); rows = []; full = []
    for rep in range(N_REP):
        t0 = time.perf_counter()
        try:
            r = run52.analyse(cell, rep, timing=True)
        except Exception as e:
            r = dict(rep=rep, crash=1, err=str(e)[:200])
        r["wall"] = time.perf_counter() - t0
        full.append({k_: v for k_, v in r.items() if not k_.startswith("sec_") and k_ != "wall"})
        rows.append({k_: v for k_, v in r.items() if k_ in ("rep", "wall", "crash", "sec_total", "t_max")
                     or k_.startswith("sec_") or k_.endswith(KEEP)})
    path = os.path.join(PILOT_DIR, f"pilot_{k:02d}.npz")
    run_task52.save_block(rows, path)
    tmp = os.path.join(PILOT_DIR, f"size_{k:02d}.npz"); run_task52.save_block(full, tmp)
    size = os.path.getsize(tmp) / N_REP; os.remove(tmp)           # output size only; estimates discarded
    info = dict(cell={x: cell[x] for x in ("kind", "sub", "scen", "nA", "nB", "t_end", "extrap") if x in cell},
                prior=cell.get("prior", "main"), maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                bytes_per_trial=size)
    json.dump(info, open(os.path.join(PILOT_DIR, f"pilot_{k:02d}.json"), "w"), indent=1)
    print(json.dumps(info))


def summary():
    cells = json.load(open(os.path.join(HERE, "pilot_cells.json")))
    tab = []
    for k, cell in enumerate(cells):
        p = os.path.join(PILOT_DIR, f"pilot_{k:02d}.npz")
        if not os.path.exists(p):
            print(f"pilot cell {k} missing"); continue
        b = run_task52.load_block(p); info = json.load(open(p.replace(".npz", ".json")))
        w = b["wall"]
        fails = {c[:-5]: float(np.nanmean(b[c])) for c in b if c.endswith("_fail") and np.nanmean(b[c]) > 0}
        fb = {c[:-9]: float(np.nanmean(b[c])) for c in b if c.endswith("_route_fb") and np.nanmean(b[c]) > 0}
        rs = {c[:-8]: float(np.nanmean(b[c])) for c in b if c.endswith("_restart") and np.nanmean(b[c]) > 0}
        ess = min(float(np.nanmin(b[c])) for c in b if c.endswith("_ess_d18"))
        tab.append(dict(k=k, kind=cell["kind"], prior=cell.get("prior", "main"), scen=cell["scen"], n=cell["nA"],
                        extrap=cell.get("extrap", False), med=float(np.median(w)), p95=float(np.quantile(w, 0.95)),
                        max=float(np.max(w)), crash=int(np.nansum(b.get("crash", np.zeros(1)))), fail=fails, fallback=fb,
                        restart=rs, min_ess_d18=ess, maxrss_mb=info["maxrss_mb"], bytes_per_trial=info["bytes_per_trial"]))
    print(f"{'cell':>4} {'kind':5} {'prior':5} {'scen':4} {'n':>4} {'ext':3} {'median':>7} {'p95':>7} {'max':>7} {'RSS MB':>7}  failures / fallbacks / restarts")
    for r in tab:
        print(f"{r['k']:4d} {r['kind']:5} {r['prior']:5} {r['scen']:4} {r['n']:4d} {str(r['extrap'])[0]:3} {r['med']:7.2f} {r['p95']:7.2f} "
              f"{r['max']:7.2f} {r['maxrss_mb']:7.0f}  {r['fail'] or '-'} / {r['fallback'] or '-'} / {r['restart'] or '-'}  minESS {r['min_ess_d18']:.0f}")
    # projection: each manifest cell is mapped to the pilot cell with the same kind/extrap/targeted status and nearest n
    man = json.load(open(os.path.join(HERE, "manifest_pilot.json")))
    def est(c, kind):
        tg = c["scen"] in C.TARGETED and kind == "main"
        cand = [r for r in tab if r["kind"] == kind and r["extrap"] == c.get("extrap", False)
                and (kind == "sens" or (r["scen"] in C.TARGETED) == tg)] or tab
        n = (c["nA"] + c["nB"]) / 2
        return min(cand, key=lambda r: abs(np.log(r["n"] / n)))["med"]
    cpu = sum(est(c, "main") * c["reps"] for c in man["cells_main"]) / 3600
    cpu_s = sum(est(c, "sens") * c["reps"] for c in man["cells_sens"]) / 3600
    by = sum(r["bytes_per_trial"] for r in tab) / max(len(tab), 1)
    print(f"\nProjected CPU-hours: main {cpu:,.0f}, sensitivity {cpu_s:,.0f}, total {cpu + cpu_s:,.0f} "
          f"(ideal wall time at 200 CPUs: {(cpu + cpu_s) / 200:.1f} h)")
    print(f"Projected output: {by * 3_060_000 / 1e9:.1f} GB (compressed blocks)")
    longest = max(r["p95"] for r in tab) * C.REPS_PER_TASK / 3600
    print(f"Suggested --time per task: {max(1.0, 1.5 * longest):.1f} h (1.5 x the slowest p95 x 1,000 replicates)")
    json.dump(tab, open(os.path.join(PILOT_DIR, "pilot_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true"); ap.add_argument("--cell", type=int); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.setup:
        setup()
    if a.cell is not None:
        run_cell(a.cell)
    if a.summary:
        summary()
