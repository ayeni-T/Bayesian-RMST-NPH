"""Paper A v7.23: two post hoc computations requested in the 6 December 2026 reviews.

Runs inside the existing project (protocol v5.2.1) from the subfolder v723/. It reads the stored manifest,
result blocks and thresholds and never modifies them.

1. Maximum-likelihood Wald comparator (no new data). Every dataset of the 70 equal-allocation evaluation
   null cells (N1, N2, N3, N4, U0, U5, U13; 15-200 patients per arm; 20% and 40% censoring; 10,000 each) is
   regenerated from its registered stream and fitted by maximum likelihood under six parametric models.
   The one-sided Wald test rejects when Delta_hat / SE > 1.959964, the same nominal level as the
   conventional Bayesian rule Pr(Delta_18 > 0 | D) > 0.975.

2. Opposite-crossing null U14 (new data). Weibull control as in N3; treatment hazard ratio 0.625 = 1/1.6
   before 6 months and a constant late hazard ratio chosen so that Delta_18 = 0 (benefit, then harm: the
   mirror image of N3). It lies outside the calibration family. Every registered method is fitted with the
   registered analysis code; benefit decisions use the conventional rule, the stored calibrated thresholds
   and, at 200 patients per arm, the high-precision thresholds of the v7.16 recomputation.

    python v723.py setup                  U14 constant, true estimands, censoring and cell lists -> out/
    python v723.py nwald | nu14            number of array tasks for each step
    python v723.py wald K                 maximum-likelihood Wald fits, array task K -> out/wald/
    python v723.py waldsum                rejection and coverage against the stored Bayesian fits -> out/wald_*.csv
    python v723.py u14 K                  full registered analysis of U14, array task K -> out/u14/
    python v723.py u14sum                 conventional and calibrated rejection in U14 and U13 -> out/u14_*.csv

Random streams: data for U14 use new scenario and substudy IDs (SCENARIO_ID 24, SUBSTUDY_ID 15), so no
registered stream is reused; accurate tail probabilities use purpose ID 98.
"""
import csv, json, os, sys, time
from collections import defaultdict
import numpy as np
from scipy.optimize import brentq, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)
import cfg52 as C            # noqa: E402
import seeds52 as R          # noqa: E402
import truth52 as T          # noqa: E402
import models52 as M         # noqa: E402

RES = os.environ.get("QTEG_RESULTS", os.path.join(PROJ, "results"))
MAN = os.environ.get("QTEG_MANIFEST", os.path.join(PROJ, "manifest.json"))
OUT = os.environ.get("V723_OUT", os.path.join(HERE, "out"))
THR_FILE = os.environ.get("V723_THRESHOLDS", os.path.join(PROJ, "agg", "thresholds.csv"))
TAIL_FILE = os.environ.get("V723_TAIL", os.path.join(PROJ, "v716", "out", "tail_thresholds.csv"))
WALD_CHUNK = int(os.environ.get("V723_WALD_CHUNK", 1000))
U14_CHUNK = int(os.environ.get("V723_U14_CHUNK", 250))
U14_REPS = int(os.environ.get("V723_U14_REPS", 10000))
WALD_MODELS = ("qteg", "gam", "ggfree", "weib", "lnorm", "llogis")
WALD_SCEN = ("N1", "N2", "N3", "N4", "U0", "U5", "U13")
Z975 = 1.959963984540054
NAN = float("nan")

U14_RE, U14_C = 0.625, 6.0
C.SCENARIO_ID.setdefault("U14", 24)
C.SUBSTUDY_ID.setdefault("u14", 15)
C.PURPOSE_ID.setdefault("v723_tail", 98)
_orig_scenario = T.scenario
_U14_RL = None


def u14_rl():
    global _U14_RL
    if _U14_RL is None:
        p = os.path.join(OUT, "u14_setup.json")
        if os.path.exists(p):
            _U14_RL = json.load(open(p))["rL"]
        else:
            W = T.weibull()
            f = lambda rl: T.rmst(T.HRArm(W, "abrupt", U14_RE, rl, c=U14_C).S, C.TAU) - T.rmst(W.S, C.TAU)
            _U14_RL = brentq(f, 1.0001, 50.0, xtol=1e-14, rtol=1e-14)
    return _U14_RL


def scenario(name):
    if name == "U14":
        W = T.weibull()
        return W, T.HRArm(W, "abrupt", U14_RE, u14_rl(), c=U14_C)
    return _orig_scenario(name)


T.scenario = scenario                       # truth52.gen_data and calibrate_censoring look the name up at call time
import run52                 # noqa: E402
run52.T.scenario = scenario
import run_task52 as RT      # noqa: E402


# ===================================================================== helpers
def manifest():
    return json.load(open(MAN))


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def wilson(k, n):
    if n == 0:
        return NAN, NAN
    p = k / n; z = 1.96; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def load_stored(ci):
    """Stored replicates of main-design cell ci (registered Bayesian and Kaplan-Meier fits), sorted by replicate."""
    man = manifest(); parts = []
    for t in man["tasks"]:
        if t["group"] != "main" or t["cell"] != ci:
            continue
        d = os.path.join(RES, f"task_{t['task']:05d}")
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.startswith("block_") and f.endswith(".npz") and ".tmp" not in f:
                    parts.append(RT.load_block(os.path.join(d, f)))
    return merge(parts)


def merge(parts):
    if not parts:
        return None
    keys = list(dict.fromkeys(k for p in parts for k in p))
    D = {k: np.concatenate([p.get(k, np.full(len(p["rep"]), np.nan)) for p in parts]) for k in keys}
    o = np.argsort(D["rep"], kind="stable")
    return {k: v[o] for k, v in D.items()}


def read_thresholds():
    th = {}
    if os.path.exists(THR_FILE):
        for r in csv.DictReader(open(THR_FILE)):
            if r["nA"] != r["nB"]:
                continue
            key = (int(r["nA"]), int(r["setting"]))
            g = r.get("gamma_wald") if r["method"] in ("km", "rp") else r.get("gamma_draw")
            if g not in (None, ""):
                th[(r["method"],) + key] = float(g)
    else:
        print(f"warning: {THR_FILE} not found; calibrated decisions skipped")
    tail = {}
    if os.path.exists(TAIL_FILE):
        for r in csv.DictReader(open(TAIL_FILE)):
            tail[(r["method"], int(r["nA"]), int(r["setting"]))] = float(r["gamma_new"])
    else:
        print(f"warning: {TAIL_FILE} not found; high-precision decisions skipped")
    return th, tail


# ===================================================================== 1. maximum-likelihood Wald comparator
def wald_cells():
    return [(i, c) for i, c in enumerate(manifest()["cells_main"])
            if c["sub"] in ("null_eval", "u13") and c["scen"] in WALD_SCEN and c["nA"] == c["nB"]]


def wald_jobs():
    return [(i, c, r0) for i, c in wald_cells() for r0 in range(0, c["reps"], WALD_CHUNK)]


def ml_fit(model, data):
    prep = model.prepare(data); nobs = len(data["A"][0]) + len(data["B"][0])
    ll = lambda th: model.loglik(th, data, prep)
    nll = lambda th: (lambda v: -v / nobs if np.isfinite(v) else 1e10)(ll(th))
    best = None
    for s in (model.data_start(data), model.prior_centre()):
        try:
            r = minimize(nll, s, method="BFGS", options=dict(gtol=1e-7, maxiter=2000))
            r = minimize(nll, r.x, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=8000))
        except Exception:                                   # noqa: BLE001
            continue
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    if best is None or best.fun >= 1e9:
        return None
    th = best.x; k = len(th); h = 1e-4
    Hm = np.empty((k, k))
    f0 = ll(th)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = h; ej[j] = h
            v = (ll(th + ei + ej) - ll(th + ei - ej) - ll(th - ei + ej) + ll(th - ei - ej)) / (4 * h * h)
            Hm[i, j] = Hm[j, i] = v
    if not (np.isfinite(f0) and np.all(np.isfinite(Hm))):
        return None
    info = -Hm
    try:
        w = np.linalg.eigvalsh(info)
        if w.min() <= 0:
            return None
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return None
    dfun = lambda x: float(M.rmst(model.fam, C.TAU, model.native(x)["B"]) - M.rmst(model.fam, C.TAU, model.native(x)["A"]))
    d = dfun(th)
    g = np.array([(dfun(th + e) - dfun(th - e)) / 2e-6 for e in np.eye(k) * 1e-6])
    se = float(np.sqrt(g @ cov @ g)) if np.all(np.isfinite(g)) else NAN
    if not (np.isfinite(d) and np.isfinite(se) and se > 0):
        return None
    out = dict(d=d, se=se)
    if model.dim > 4:
        out["p"] = float(np.exp(th[4]))
    return out


def wald(k):
    jobs = wald_jobs(); ci, cell, r0 = jobs[k]; r1 = min(r0 + WALD_CHUNK, cell["reps"])
    od = os.path.join(OUT, "wald"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"wald_{ci:05d}_{r0:05d}.npz")
    if os.path.exists(path):
        print("exists", path); return
    n = r1 - r0; res = {f"{m}_{q}": np.full(n, np.nan) for m in WALD_MODELS for q in ("d", "se", "p")}
    ev = np.zeros((n, 2), int); t0 = time.time()
    for j, rep in enumerate(range(r0, r1)):
        data = run52.gen(cell, rep); ev[j] = data["A"][1].sum(), data["B"][1].sum()
        for m in WALD_MODELS:
            try:
                f = ml_fit(M.ParamModel(m), data)
            except Exception:                               # noqa: BLE001
                f = None
            if f is not None:
                res[f"{m}_d"][j], res[f"{m}_se"][j] = f["d"], f["se"]; res[f"{m}_p"][j] = f.get("p", NAN)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, rep=np.arange(r0, r1), ev_A=ev[:, 0], ev_B=ev[:, 1], **res)
    os.replace(tmp, path)
    print(f"cell {ci} {cell['scen']} n={cell['nA']} c{cell['setting']} reps {r0}-{r1 - 1}: {time.time() - t0:.0f}s")


def waldsum():
    od = os.path.join(OUT, "wald"); rows = []; mism = 0
    for ci, c in wald_cells():
        parts = [dict(np.load(os.path.join(od, f))) for f in sorted(os.listdir(od)) if f.startswith(f"wald_{ci:05d}_")]
        W = merge(parts)
        if W is None:
            continue
        D = load_stored(ci)
        r = dict(scen=c["scen"], nA=c["nA"], setting=c["setting"], reps=len(W["rep"]))
        stored = None
        if D is not None:
            pos = {int(x): k for k, x in enumerate(D["rep"])}
            idx = np.array([pos.get(int(x), -1) for x in W["rep"]]); keep = idx >= 0
            mism += int(np.sum((D["ev_A"][idx[keep]] != W["ev_A"][keep]) | (D["ev_B"][idx[keep]] != W["ev_B"][keep])))
            stored = (idx, keep)
        for m in WALD_MODELS:
            d, se = W[f"{m}_d"], W[f"{m}_se"]; ok = np.isfinite(d) & np.isfinite(se)
            z = np.where(ok, d / np.where(ok, se, 1), np.nan); n = len(d)
            kk = int(np.sum(z > Z975)); r[f"ml_{m}_fail"] = float(1 - ok.mean())
            r[f"ml_{m}_rej"] = kk / n; r[f"ml_{m}_rej_lo"], r[f"ml_{m}_rej_hi"] = wilson(kk, n)
            r[f"ml_{m}_rej_ok"] = float(np.mean(z[ok] > Z975)) if ok.any() else NAN
            r[f"ml_{m}_bias"] = float(np.nanmean(d)); r[f"ml_{m}_cov"] = float(np.mean(np.abs(z[ok]) < Z975)) if ok.any() else NAN
            r[f"ml_{m}_mean_se"] = float(np.nanmean(se)); r[f"ml_{m}_emp_sd"] = float(np.nanstd(d, ddof=1)) if ok.sum() > 1 else NAN
            if m == "ggfree":
                p = W["ggfree_p"][ok]; r["ml_ggfree_p_boundary"] = float(np.mean((p < 0.05) | (p > 5))) if len(p) else NAN
            if stored is not None:
                idx, keep = stored; pb = D.get(f"{m}_pben"); fl = D.get(f"{m}_fail")
                if pb is not None:
                    pbm = np.where((fl == 0) if fl is not None else True, pb, np.nan)[idx[keep]]
                    kb = int(np.sum(np.nan_to_num(pbm, nan=-1) > 0.975)); nb = int(keep.sum())
                    r[f"bayes_{m}_rej"] = kb / nb; r[f"bayes_{m}_rej_lo"], r[f"bayes_{m}_rej_hi"] = wilson(kb, nb)
                    lo, hi = D.get(f"{m}_d18_lo"), D.get(f"{m}_d18_hi")
                    if lo is not None and hi is not None:
                        lo, hi = lo[idx[keep]], hi[idx[keep]]; f = np.isfinite(lo) & np.isfinite(hi)
                        r[f"bayes_{m}_cov"] = float(np.mean((lo[f] <= 0) & (hi[f] >= 0))) if f.any() else NAN
                    dm = D.get(f"{m}_d18")
                    if dm is not None:
                        r[f"bayes_{m}_bias"] = float(np.nanmean(np.where((fl == 0) if fl is not None else True, dm, np.nan)[idx[keep]]))
        if stored is not None:
            idx, keep = stored; zk = D.get("km_z18")
            if zk is not None:
                zk = zk[idx[keep]]; kk = int(np.sum(np.nan_to_num(zk, nan=-1) > Z975)); nb = int(keep.sum())
                r["km_rej"] = kk / nb; r["km_rej_lo"], r["km_rej_hi"] = wilson(kk, nb)
        rows.append(r)
    write_csv(os.path.join(OUT, "wald_summary.csv"), rows)
    with open(os.path.join(OUT, "wald_report.txt"), "w") as f:
        f.write(f"cells {len(rows)}; event-count mismatches with stored datasets {mism}\n")
        f.write("Type I error (one-sided 0.025): ML Wald vs conventional Bayesian rule, 20% censoring\n")
        for r in rows:
            if r["setting"] != 20 or r["scen"] not in ("N3", "N4", "U13", "N1"):
                continue
            s = " ".join(f"{m}: ML {r[f'ml_{m}_rej']:.3f} / Bayes {r.get(f'bayes_{m}_rej', NAN):.3f}"
                         for m in ("qteg", "gam", "lnorm"))
            f.write(f"{r['scen']} n={r['nA']:3d}  {s}  KM {r.get('km_rej', NAN):.3f}\n")
    print(open(os.path.join(OUT, "wald_report.txt")).read())


# ===================================================================== 2. opposite-crossing null U14
def setup():
    os.makedirs(OUT, exist_ok=True)
    rl = u14_rl(); tr = T.true_estimands("U14")
    cells = []
    for tgt in C.CENS:
        cal = T.calibrate_censoring("U14", tgt, rng=np.random.default_rng([20261206, int(round(100 * tgt))]))
        for n in (15, 30, 50, 100, 200):
            cells.append(dict(kind="main", sub="u14", scen="U14", nA=n, nB=n, target=tgt, ratio=[1, 1], reps=U14_REPS,
                              extrap=False, rate=cal["rate"], t_end=cal["t_end"], cens_pooled=cal["pooled"],
                              cens_A=cal["arm_A"], cens_B=cal["arm_B"], setting=int(round(100 * tgt))))
    json.dump(dict(rE=U14_RE, c=U14_C, rL=rl, truth=tr, cells=cells), open(os.path.join(OUT, "u14_setup.json"), "w"), indent=1)
    print(f"U14: HR {U14_RE} before {U14_C:g} months, {rl:.6f} after; Delta_6 = {tr['Delta_6']:+.4f}, "
          f"Delta_18 = {tr['Delta_18']:+.2e}, Delta_60 = {tr['Delta_60']:+.4f}")
    for c in cells:
        print(f"  n={c['nA']:3d} c{c['setting']}: t_end {c['t_end']:g}, drop-out rate {c['rate']:.5f}, "
              f"censoring A/B {c['cens_A']:.3f}/{c['cens_B']:.3f}")
    print(f"wald array tasks: {len(wald_jobs())}; u14 array tasks: {len(u14_jobs())}")


def u14_cells():
    return json.load(open(os.path.join(OUT, "u14_setup.json")))["cells"]


def u14_jobs():
    p = os.path.join(OUT, "u14_setup.json")
    if not os.path.exists(p):
        return []
    return [(ci, c, r0) for ci, c in enumerate(u14_cells()) for r0 in range(0, c["reps"], U14_CHUNK)]


def tail_streams(cell, rep, m, n):
    key = (C.SUBSTUDY_ID[cell["sub"]], C.SCENARIO_ID[cell["scen"]], int(cell["nA"]), int(cell["nB"]),
           int(cell["setting"]), int(rep), C.PURPOSE_ID["v723_tail"], C.METHOD_ID[m], C.PRIOR_ID["main"])
    ss = np.random.SeedSequence(entropy=R.master_entropy(), spawn_key=key)
    return [np.random.Generator(np.random.PCG64(s)) for s in ss.spawn(n)]


def accurate_p(cell, rep, m, data):
    import validate52 as V
    tg = V.ParamTarget(m, "main", data); rngs = tail_streams(cell, rep, m, 5)
    try:
        ref = V.reference(tg, rngs[4])
    except Exception:                                       # noqa: BLE001
        ref = dict(ok_mode=0)
    kh = ref.get("khat", NAN)
    if ref.get("ok_mode", 0) == 1 and ref.get("ben_precise", 0) == 1 and np.isfinite(kh) and kh <= V.KHAT_MAX:
        return 1 - ref["ben_p"], 1.0
    try:
        lc, _, _ = V.long_chains(tg, rngs[:4])
        if lc.get("lc_ok", 0) == 1:
            return 1 - lc["ben_lc_p"], 2.0
    except Exception:                                       # noqa: BLE001
        pass
    return NAN, 0.0


def u14(k):
    jobs = u14_jobs(); ci, cell, r0 = jobs[k]; r1 = min(r0 + U14_CHUNK, cell["reps"])
    od = os.path.join(OUT, "u14"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"u14_{ci:02d}_{r0:05d}.npz")
    if os.path.exists(path):
        print("exists", path); return
    _, tail = read_thresholds()
    tail_m = [m for (m, n, st) in tail if n == cell["nA"] and st == cell["setting"]]
    rows = []; t0 = time.time()
    for rep in range(r0, r1):
        out = run52.analyse(cell, rep)
        if tail_m:
            data = None
            for m in tail_m:
                p = out.get(f"{m}_pben", NAN)
                if out.get(f"{m}_fail", 1) == 0 and np.isfinite(p) and p >= 0.95:
                    data = data if data is not None else run52.gen(cell, rep)
                    out[f"{m}_pben_acc"], out[f"{m}_acc_src"] = accurate_p(cell, rep, m, data)
        rows.append(out)
    RT.save_block(rows, path)
    print(f"U14 n={cell['nA']} c{cell['setting']} reps {r0}-{r1 - 1}: {time.time() - t0:.0f}s")


def u14sum():
    S = json.load(open(os.path.join(OUT, "u14_setup.json"))); th, tail = read_thresholds()
    od = os.path.join(OUT, "u14"); rows = []
    man_cells = list(enumerate(manifest()["cells_main"]))
    methods = list(C.PRIMARY_PARAM) + ["pe_fix", "pe_q", "rp", "km"]
    for ci, c in enumerate(S["cells"]):
        parts = [RT.load_block(os.path.join(od, f)) for f in sorted(os.listdir(od)) if f.startswith(f"u14_{ci:02d}_")]
        sets = [("U14", merge(parts))]
        u13 = [i for i, x in man_cells if x["sub"] == "u13" and x["nA"] == c["nA"] and x["nB"] == c["nB"] and x["setting"] == c["setting"]]
        if u13:
            sets.append(("U13", load_stored(u13[0])))
        for scen, D in sets:
            if D is None:
                continue
            n = len(D["rep"])
            for m in methods:
                fl = D.get(f"{m}_fail"); ok = np.ones(n, bool) if fl is None else (fl == 0)
                if m in ("km", "rp"):
                    s = D.get(f"{m}_z18"); conv = Z975
                else:
                    s = D.get(f"{m}_pben"); conv = 0.975
                if s is None:
                    continue
                s = np.where(ok, s, np.nan); sv = np.nan_to_num(s, nan=-np.inf)
                r = dict(scen=scen, nA=c["nA"], setting=c["setting"], method=m, n=n, fail=float(1 - ok.mean()))
                for nm, g in (("conv", conv), ("cal", th.get((m, c["nA"], c["setting"]), NAN))):
                    if np.isfinite(g):
                        kk = int(np.sum(sv > g)); r[nm] = kk / n; r[nm + "_lo"], r[nm + "_hi"] = wilson(kk, n)
                r["gamma_cal"] = th.get((m, c["nA"], c["setting"]), NAN)
                g1 = tail.get((m, c["nA"], c["setting"]))
                if g1 is not None and scen == "U14":
                    pa = D.get(f"{m}_pben_acc", np.full(n, np.nan)); p1 = np.where(np.isfinite(pa), pa, s)
                    kk = int(np.sum(np.nan_to_num(p1, nan=-np.inf) > g1)); r["cal_hp"] = kk / n
                    r["cal_hp_lo"], r["cal_hp_hi"] = wilson(kk, n); r["gamma_hp"] = g1
                    r["hp_refits"] = int(np.isfinite(pa).sum())
                d = D.get(f"{m}_d18")
                if d is not None:
                    dv = np.where(ok, d, np.nan); r["bias"] = float(np.nanmean(dv)); r["emp_sd"] = float(np.nanstd(dv, ddof=1))
                    lo, hi = D.get(f"{m}_d18_lo"), D.get(f"{m}_d18_hi")
                    if lo is not None and hi is not None:
                        f = ok & np.isfinite(lo) & np.isfinite(hi)
                        r["coverage"] = float(np.mean((lo[f] <= 0) & (hi[f] >= 0))) if f.any() else NAN
                rows.append(r)
    write_csv(os.path.join(OUT, "u14_rejection.csv"), rows)
    with open(os.path.join(OUT, "u14_report.txt"), "w") as f:
        tr = S["truth"]
        f.write(f"U14: HR {S['rE']} before {S['c']:g} months, {S['rL']:.6f} after; Delta_6 {tr['Delta_6']:+.4f}, "
                f"Delta_18 {tr['Delta_18']:+.2e}\n")
        f.write("rejection: conventional / calibrated / high-precision calibrated (U14) and U13 for reference\n")
        for r in rows:
            if r["method"] in ("qteg", "gam", "ggfree", "lnorm", "km"):
                f.write(f"{r['scen']} n={r['nA']:3d} c{r['setting']} {r['method']:7s} conv {r.get('conv', NAN):.4f} "
                        f"cal {r.get('cal', NAN):.4f} hp {r.get('cal_hp', NAN):.4f} bias {r.get('bias', NAN):+.3f} "
                        f"cov {r.get('coverage', NAN):.3f}\n")
    print(open(os.path.join(OUT, "u14_report.txt")).read())


# ===================================================================== entry point
if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "help"
    if cmd == "setup":
        setup()
    elif cmd == "nwald":
        print(len(wald_jobs()))
    elif cmd == "nu14":
        print(len(u14_jobs()))
    elif cmd == "wald":
        wald(int(a[1]))
    elif cmd == "waldsum":
        waldsum()
    elif cmd == "u14":
        u14(int(a[1]))
    elif cmd == "u14sum":
        u14sum()
    else:
        print(__doc__)
