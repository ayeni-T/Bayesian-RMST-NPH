"""Comparative aggregation of the main simulation (frozen protocol, steps 9-10).

    python agg52.py [results_dir] [out_dir]
    python agg52.py --exec [results_dir]       execution diagnostics only (no lock; reads no estimate or truth):
                                               writes exec_diagnostics.csv (same content as exec_check52.py, fast loader)

LOCKED: runs only after the primary probability scale has been recorded in primary_scale.json
(written by the tail-probability validation, step 8).  Every run is appended to AGG_RUNS.log.

Outputs (small; download these, not the raw results):
  out/thresholds.csv        calibrated thresholds (draw, smooth, Wald) and early-harm thresholds
  out/rejection.csv         conventional and calibrated rejection / flag rates, every cell and method
  out/performance.csv       bias, empirical SE, RMSE, coverage, width (+ MCSE) for every cell/method/estimand
  out/decomposition.csv     the three prespecified contrasts with paired bootstrap intervals
  out/diagnostic.csv        g(d) and R(d) by deciles of D_Q (QTEG vs common free-power GG)
  out/sensitivity.csv       prior sensitivity (tight, rate-scale, geometry-matched) on the same replicates
  out/peaks.csv             peak identification, false-peak rates and peak-height-ratio performance
  out/decisions.json        C1, C2, C3a-c, S1, S2 with bootstrap intervals and permitted interpretation
"""
import csv, json, os, sys, time
from collections import defaultdict
import numpy as np
from scipy.stats import norm
import cfg52 as C
import truth52 as T
import run_task52 as RT

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "agg")
B_BOOT = int(os.environ.get("QTEG_BOOT", 2000))
PARAM_ALL = list(C.PRIMARY_PARAM) + list(C.TARGETED_PARAM)
BAYES = PARAM_ALL + ["pe_fix", "pe_q"]
WALD = ["km", "rp"]
ALL_METHODS = BAYES + WALD
M_SET = list(C.COMPARATORS_M)
M_PLUS = M_SET + list(C.TARGETED_PARAM)
FIXED = ["gg025", "gg075", "gam"]
ESTIMANDS = ["d18", "d6", "w2", "w3", "dS12", "lhr3", "lhr12", "lhr36", "lhr60", "d60", "d60in", "d60out", "dS48"]


# ============================================================ lock and run log
def check_lock():
    p = os.path.join(HERE, "primary_scale.json")
    if not os.path.exists(p):
        sys.exit("LOCKED: primary_scale.json not found.  Run the tail-probability validation (step 7) and record the "
                 "primary probability scale (step 8) before comparative aggregation.")
    ps = json.load(open(p))
    assert ps.get("scale") in ("draw", "smooth"), "primary_scale.json must contain scale = draw or smooth"
    with open(os.path.join(HERE, "AGG_RUNS.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  agg52.py run; primary scale = {ps['scale']} "
                f"(recorded {ps.get('recorded', '?')})\n")
    return ps["scale"]


# ============================================================ loading
MAN = None


def manifest():
    global MAN
    if MAN is None:
        MAN = json.load(open(os.environ.get("QTEG_MANIFEST", os.path.join(HERE, "manifest.json"))))
    return MAN


_IDX = None


def cell_index():
    """{(group, cell_id): [task ids]}"""
    global _IDX
    if _IDX is not None:
        return _IDX
    idx = defaultdict(list)
    for t in manifest()["tasks"]:
        idx[(t["group"], t["cell"])].append(t["task"])
    _IDX = idx
    return idx


_CACHE = {}


def _read_block(path):
    z = np.load(path, allow_pickle=False)
    keys = [str(k) for k in z["k64"]] + [str(k) for k in z["k32"]]
    return keys, np.hstack([z["X64"], z["X32"].astype(np.float64)])


def _load_raw(group, ci):
    parts = []
    for tid in cell_index()[(group, ci)]:
        d = os.path.join(RES, f"task_{tid:05d}")
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.startswith("block_") and f.endswith(".npz") and ".tmp" not in f:
                parts.append(_read_block(os.path.join(d, f)))
    if not parts:
        return None
    allk = list(dict.fromkeys(k for keys, _ in parts for k in keys)); pos = {k: i for i, k in enumerate(allk)}
    n = sum(X.shape[0] for _, X in parts); M = np.full((n, len(allk)), np.nan); r0 = 0
    for keys, X in parts:
        M[r0:r0 + X.shape[0], [pos[k] for k in keys]] = X; r0 += X.shape[0]
    order = np.argsort(M[:, pos["rep"]], kind="stable"); M = M[order]
    return {k: M[:, i] for k, i in pos.items()}


def load_cell(group, ci, cache=True):
    key = (group, ci)
    if key in _CACHE:
        return _CACHE[key]
    D = _load_raw(group, ci)
    if cache:
        if len(_CACHE) > 60:
            _CACHE.clear()
        _CACHE[key] = D
    return D


def cells_where(group="main", **kw):
    cl = manifest()["cells_main" if group == "main" else "cells_sens"]
    out = []
    for i, c in enumerate(cl):
        if all((c.get(k) == v) if not isinstance(v, (tuple, list)) else (c.get(k) in v) for k, v in kw.items()):
            out.append((i, c))
    return out


_TRUTH = {}


def truth(scen):
    if scen not in _TRUTH:
        _TRUTH[scen] = T.true_estimands(scen)
    return _TRUTH[scen]


def true_value(scen, est, cell):
    tr = truth(scen); L = cell.get("t_end") if cell.get("extrap") else None
    return {"d18": tr["Delta_18"], "d6": tr["Delta_6"], "w2": tr["Delta_12"] - tr["Delta_6"], "w3": tr["win_12_18"],
            "dS12": tr["dS12"], "lhr3": tr["logHR_3"], "lhr12": tr["logHR_12"], "lhr36": tr["logHR_36"],
            "lhr60": tr["logHR_60"], "d60": tr["Delta_60"], "dS48": tr["dS48"],
            "d60in": tr[f"Delta_{L:g}"] if L else np.nan,
            "d60out": tr["Delta_60"] - tr[f"Delta_{L:g}"] if L else np.nan}[est]


def ok_mask(D, m):
    f = D.get(f"{m}_fail")
    return np.zeros(len(D["rep"]), bool) if f is None else (f == 0)


def cell_label(c):
    s = f"{c['sub']}:{c['scen']}:n{c['nA']}/{c['nB']}"
    return s + (f":L{c['t_end']:g}" if c.get("extrap") else f":c{int(round(100 * c.get('target', 0)))}")


# ============================================================ calibration
def calibrate():
    """Thresholds per (method, nA, nB, setting) from the calibration replicates of the composite null."""
    rows, TH = [], {}
    rng = np.random.default_rng(20261127)
    for sub, alloc in (("null_cal", False), ("alloc_null_cal", True)):
        keys = sorted({(c["nA"], c["nB"], c["setting"]) for _, c in cells_where(sub=sub)})
        for nA, nB, st in keys:
            nulls = [(i, c) for i, c in cells_where(sub=sub, nA=nA, nB=nB, setting=st)]
            data = [load_cell("main", i, cache=False) for i, _ in nulls]
            harm = [load_cell("main", i, cache=False) for i, c in cells_where(sub="harm_cal", nA=nA, nB=nB, setting=st)] if not alloc else []
            harm_idn = [d for (i, c), d in zip(nulls, data) if c["scen"] in ("N1", "N2", "U0", "U5")]
            for m in ALL_METHODS:
                r = dict(method=m, nA=nA, nB=nB, setting=st)
                if m in WALD:
                    vals = [d[f"{m}_z18"] for d in data if d is not None and f"{m}_z18" in d]
                    r["gamma_wald"], r["gamma_wald_se"] = _maxq(vals, 0.975, rng)
                    hv = [d[f"{m}_zh"] for d in harm + harm_idn if d is not None and f"{m}_zh" in d]
                    r["gamma_h_wald"], _ = _maxq(hv, 0.90, rng)
                else:
                    vals = [d[f"{m}_pben"] for d in data if d is not None and f"{m}_pben" in d]
                    r["gamma_draw"], r["gamma_draw_se"] = _maxq(vals, 0.975, rng)
                    r["saturated"] = int(np.isfinite(r["gamma_draw"]) and r["gamma_draw"] >= 1.0 - 1e-12)
                    lc = [d[f"{m}_lcben_s"] for d in data if d is not None and f"{m}_lcben_s" in d]
                    q, se = _minq(lc, 0.025, rng); r["lc_gamma_smooth"], r["lc_gamma_smooth_se"] = q, se
                    r["gamma_smooth"] = float(-np.expm1(q)) if np.isfinite(q) else np.nan
                    hv = [d[f"{m}_pharm000"] for d in harm + harm_idn if d is not None and f"{m}_pharm000" in d]
                    r["gamma_h_draw"], _ = _maxq(hv, 0.90, rng)
                    hv = [d[f"{m}_pharm000_s"] for d in harm + harm_idn if d is not None and f"{m}_pharm000_s" in d]
                    r["gamma_h_smooth"], _ = _maxq(hv, 0.90, rng)
                rows.append(r); TH[(m, nA, nB, st)] = r
    return rows, TH


def _boot_q(v, q, rng, B):
    idx = rng.integers(0, len(v), size=(B, len(v)))
    return np.quantile(v[idx], q, axis=1)


def _maxq(vals, q, rng, B=200):
    vals = [v[np.isfinite(v)] for v in vals if v is not None and np.isfinite(v).sum() > 20]
    if not vals:
        return np.nan, np.nan
    est = max(np.quantile(v, q) for v in vals)
    bs = np.max([_boot_q(v, q, rng, B) for v in vals], axis=0)
    return float(est), float(np.std(bs, ddof=1))


def _minq(vals, q, rng, B=200):
    vals = [v[np.isfinite(v)] for v in vals if v is not None and np.isfinite(v).sum() > 20]
    if not vals:
        return np.nan, np.nan
    est = min(np.quantile(v, q) for v in vals)
    bs = np.min([_boot_q(v, q, rng, B) for v in vals], axis=0)
    return float(est), float(np.std(bs, ddof=1))


def decisions(D, m, th, scale):
    """Benefit declarations (bool array) under conventional and calibrated rules; failed fits = no declaration."""
    n = len(D["rep"]); none = np.zeros(n, bool)
    if m in WALD:
        z = D.get(f"{m}_z18")
        if z is None:
            return none, none, none, none
        conv = z > norm.ppf(0.975); cal = z > th.get("gamma_wald", np.inf)
        zh = D.get(f"{m}_zh"); hconv = zh > norm.ppf(0.90) if zh is not None else none
        hcal = zh > th.get("gamma_h_wald", np.inf) if zh is not None else none
        return conv & ok_mask(D, m), cal & ok_mask(D, m), hconv, hcal
    p, lc = D.get(f"{m}_pben"), D.get(f"{m}_lcben_s")
    if p is None:
        return none, none, none, none
    use_smooth = scale == "smooth" or th.get("saturated", 0) == 1
    if use_smooth:
        conv = lc < np.log(0.025); cal = lc < th.get("lc_gamma_smooth", -np.inf)
        ph = D.get(f"{m}_pharm000_s"); hcal = ph > th.get("gamma_h_smooth", np.inf)
    else:
        conv = p > 0.975; cal = p > th.get("gamma_draw", np.inf)
        ph = D.get(f"{m}_pharm000"); hcal = ph > th.get("gamma_h_draw", np.inf)
    hconv = ph > 0.90
    ok = ok_mask(D, m)
    return conv & ok, cal & ok, hconv & ok, hcal & ok


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    p = k / n; z = 1.96; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def rej_cell(c, D, TH, scale):
    rows = []
    if True:
        n = len(D["rep"])
        for m in ALL_METHODS + ["tests_lr", "tests_mc"]:
            r = dict(cell=cell_label(c), sub=c["sub"], scen=c["scen"], nA=c["nA"], nB=c["nB"], setting=c["setting"], method=m, n=n)
            if m.startswith("tests_"):
                p = D.get("tests_p_lr" if m == "tests_lr" else "tests_p_mc")
                if p is None:
                    continue
                k = int(np.nansum(p <= C.ALPHA)); r.update(rej_conv=k / n, rej_conv_lo=wilson(k, n)[0], rej_conv_hi=wilson(k, n)[1])
                rows.append(r); continue
            th = TH.get((m, c["nA"], c["nB"], c["setting"]), {})
            if f"{m}_fail" not in D and m not in WALD:
                continue
            conv, cal, hconv, hcal = decisions(D, m, th, scale)
            for nm, v in (("rej_conv", conv), ("rej_cal", cal), ("harm_conv", hconv), ("harm_cal", hcal)):
                k = int(np.sum(v)); r[nm] = k / n; r[nm + "_lo"], r[nm + "_hi"] = wilson(k, n)
            r["fail_rate"] = float(1 - ok_mask(D, m).mean()) if f"{m}_fail" in D else np.nan
            r["saturated_threshold"] = th.get("saturated", 0)
            rows.append(r)
    return rows


# ============================================================ performance
def perf_cell(c, D):
    rows = []
    if True:
        for e in ESTIMANDS:
            if e.startswith("d60") or e == "dS48":
                if not c.get("extrap"):
                    continue
            tv = true_value(c["scen"], e, c)
            if not np.isfinite(tv):
                continue
            for m in ALL_METHODS:
                col = f"{m}_{e}"
                if col not in D:
                    continue
                ok = ok_mask(D, m) & np.isfinite(D[col])
                if ok.sum() < 20:
                    continue
                est = D[col][ok]; err = est - tv; n = ok.sum()
                lo, hi = D.get(col + "_lo"), D.get(col + "_hi")
                r = dict(cell=cell_label(c), sub=c["sub"], scen=c["scen"], nA=c["nA"], nB=c["nB"], setting=c["setting"],
                         extrap=int(bool(c.get("extrap"))), method=m, estimand=e, truth=tv, n_ok=int(n), n=len(D["rep"]),
                         bias=float(err.mean()), bias_mcse=float(err.std(ddof=1) / np.sqrt(n)),
                         relbias=float(err.mean() / tv) if abs(tv) > 0.05 else np.nan,
                         empse=float(est.std(ddof=1)), rmse=float(np.sqrt(np.mean(err ** 2))))
                r["rmse_mcse"] = float(np.std(err ** 2, ddof=1) / np.sqrt(n) / (2 * max(r["rmse"], 1e-12)))
                if lo is not None and hi is not None:
                    cov = (lo[ok] <= tv) & (tv <= hi[ok]); r["coverage"] = float(cov.mean())
                    r["coverage_mcse"] = float(np.sqrt(r["coverage"] * (1 - r["coverage"]) / n)); r["width"] = float(np.mean(hi[ok] - lo[ok]))
                rows.append(r)
    return rows


# ============================================================ paired bootstrap machinery
def sq_errors(D, methods, est, tv):
    """Common-success replicate matrix of squared errors (n, K) and coverage indicators."""
    ok = np.ones(len(D["rep"]), bool)
    for m in methods:
        ok &= ok_mask(D, m) & np.isfinite(D.get(f"{m}_{est}", np.full(len(D["rep"]), np.nan)))
    E = np.column_stack([(D[f"{m}_{est}"][ok] - tv) ** 2 for m in methods])
    return E, ok


def boot_weights(n, B, rng):
    return rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)


def ratio_best(cells, est, focal, comps, rng, B=B_BOOT, best=True):
    """Per-cell R_j = RMSE(focal)/min over comps (best=True) or /RMSE(comps[0]); bootstrap of the mean over cells
    with the best comparator re-selected in every resample."""
    Rj, Rb, info = [], [], []
    for c, D in cells:
        tv = true_value(c["scen"], est, c)
        meths = [focal] + [m for m in comps if f"{m}_{est}" in D]
        E, ok = sq_errors(D, meths, est, tv)
        n = len(E)
        mse = E.mean(0); rm = np.sqrt(mse)
        j_best = int(np.argmin(rm[1:])) + 1
        Rj.append(rm[0] / (rm[1:].min() if best else rm[1]))
        W = boot_weights(n, B, rng); MSEb = (W @ E) / n; RMb = np.sqrt(MSEb)
        Rb.append(RMb[:, 0] / (RMb[:, 1:].min(1) if best else RMb[:, 1]))
        pair = {}
        for k, m in enumerate(meths[1:], start=1):
            rr = RMb[:, 0] / RMb[:, k]; pair[m] = [float(rm[0] / rm[k]), float(np.quantile(rr, 0.025)), float(np.quantile(rr, 0.975))]
        info.append(dict(cell=cell_label(c), n_common=int(n), R=float(Rj[-1]), R_lo=float(np.quantile(Rb[-1], 0.025)),
                         R_hi=float(np.quantile(Rb[-1], 0.975)), best_comparator=meths[j_best], pairwise=pair,
                         rmse_focal=float(rm[0])))
    Rb = np.array(Rb)                    # (cells, B)
    mean_b = Rb.mean(0)
    return dict(cells=info, mean_R=float(np.mean(Rj)), mean_R_lo=float(np.quantile(mean_b, 0.025)),
                mean_R_hi=float(np.quantile(mean_b, 0.975)), max_R=float(np.max(Rj)))


def coverage_of(D, m, est, tv):
    ok = ok_mask(D, m)
    lo, hi = D[f"{m}_{est}_lo"][ok], D[f"{m}_{est}_hi"][ok]
    return float(np.mean((lo <= tv) & (tv <= hi)))


def interpret(meanR, lo, hi, maxR, cov_ok):
    if lo <= 0.95 and hi >= 1.05:
        return "Insufficient evidence of an efficiency advantage"
    lower = meanR <= 0.95 and hi < 1.0; higher = meanR > 1.05
    if lower:
        if not cov_ok:
            return "Point-estimation efficiency with inadequate calibration"
        return ("Efficient and reliable under the investigated conditions" if maxR <= 1.05
                else "Average efficiency with scenario-dependent deterioration")
    if higher:
        return "Reliable but less efficient than the best comparator" if cov_ok else "Inferior to the best comparator under the investigated conditions"
    return "Competitive with the best comparator" if cov_ok else "Comparable point estimation with inadequate calibration"


def get_cells(sub, scens, sizes, setting=20, extrap=False, t_end=None):
    out = []
    for i, c in enumerate(manifest()["cells_main"]):
        if c["sub"] != sub or c["scen"] not in scens or c["nA"] not in sizes or bool(c.get("extrap")) != extrap:
            continue
        if extrap and t_end is not None and c["t_end"] != t_end:
            continue
        if not extrap and c["setting"] != setting:
            continue
        D = load_cell("main", i)
        if D is not None:
            out.append((c, D))
    return out


def criteria():
    rng = np.random.default_rng(5); out = {}
    # ---- C1
    cells = get_cells("main", ("U2", "U4"), (15, 30, 50))
    r = ratio_best(cells, "d18", "qteg", M_SET, rng)
    covs = [coverage_of(D, "qteg", "d18", true_value(c["scen"], "d18", c)) for c, D in cells]
    r["coverage_qteg"] = covs; cov_ok = min(covs) >= 0.93
    r["met"] = bool(r["mean_R"] <= 0.95 and r["mean_R_hi"] < 1.0 and r["max_R"] <= 1.05 and cov_ok)
    r["interpretation"] = interpret(r["mean_R"], r["mean_R_lo"], r["mean_R_hi"], r["max_R"], cov_ok)
    r["sensitivity_M_plus"] = ratio_best(cells, "d18", "qteg", M_PLUS, rng, B=500)["mean_R"]
    out["C1"] = r
    # ---- C2
    cells = get_cells("extrap", ("U2", "U4"), (200,), extrap=True)
    comps = [m for m in M_SET if m != "km"]
    r = ratio_best(cells, "d60", "qteg", comps, rng)
    det = []
    for (c, D), ci in zip(cells, r["cells"]):
        tv = true_value(c["scen"], "d60", c); ok = ok_mask(D, "qteg")
        bias = float(np.mean(D["qteg_d60"][ok] - tv)); cov = coverage_of(D, "qteg", "d60", tv)
        det.append(dict(cell=ci["cell"], R=ci["R"], R_hi=ci["R_hi"], coverage=cov, bias=bias, relbias=bias / tv,
                        lowest=ci["R"] < 1.0,
                        bias_in=float(np.mean(D["qteg_d60in"][ok] - true_value(c["scen"], "d60in", c))),
                        bias_out=float(np.mean(D["qteg_d60out"][ok] - true_value(c["scen"], "d60out", c)))))
    r["cell_detail"] = det
    r["met"] = bool(all(d["R"] <= 1.05 for d in det) and any(d["lowest"] for d in det)
                    and all(d["coverage"] >= 0.93 for d in det) and all(abs(d["bias"]) <= 0.5 for d in det))
    r["noninferior"] = bool(all(d["R_hi"] <= 1.05 for d in det))
    out["C2"] = r
    # ---- C3
    c3a = get_cells("main", ("A8", "U11"), (15, 30, 50)); r = ratio_best(c3a, "d18", "qteg", FIXED, rng)
    cov = [coverage_of(D, "qteg", "d18", true_value(c["scen"], "d18", c)) for c, D in c3a]
    r.update(met=bool(r["mean_R"] <= 0.95 and r["mean_R_hi"] < 1.0), coverage_qteg=cov, unqualified=bool(min(cov) >= 0.93))
    out["C3a"] = r
    c3b = get_cells("main", ("U2", "U4"), (15, 30, 50)); r = ratio_best(c3b, "d18", "qteg", FIXED, rng)
    r["met"] = bool(all(ci["R_hi"] <= 1.10 for ci in r["cells"]))
    cov = [coverage_of(D, "qteg", "d18", true_value(c["scen"], "d18", c)) for c, D in c3b]
    r.update(coverage_qteg=cov, unqualified=bool(min(cov) >= 0.93)); out["C3b"] = r
    c3c = get_cells("main", ("A8", "U11", "U2", "U4"), (15, 30, 50)); r = ratio_best(c3c, "d18", "qteg", ["ggfree"], rng, best=False)
    cov = [coverage_of(D, "qteg", "d18", true_value(c["scen"], "d18", c)) for c, D in c3c]
    r.update(met=bool(r["mean_R"] <= 0.95 and r["mean_R_hi"] < 1.0), coverage_qteg=cov, unqualified=bool(min(cov) >= 0.93))
    out["C3c"] = r
    # ---- S1
    s1 = {}
    for c, D in get_cells("main", ("U2", "U4"), (200,)):
        for e in ("lhr12", "lhr36", "lhr60"):
            tv = true_value(c["scen"], e, c); rm = {}
            for m in PARAM_ALL + ["pe_fix", "pe_q", "rp"]:
                if f"{m}_{e}" in D:
                    ok = ok_mask(D, m) & np.isfinite(D[f"{m}_{e}"])
                    if ok.sum() > 20:
                        rm[m] = float(np.sqrt(np.mean((D[f"{m}_{e}"][ok] - tv) ** 2)))
            best = min(v for k, v in rm.items() if k != "qteg")
            s1[f"{c['scen']}_{e}"] = dict(coverage=coverage_of(D, "qteg", e, tv), rmse_ratio=rm["qteg"] / best)
    out["S1"] = dict(detail=s1, met=bool(all(v["coverage"] >= 0.90 and v["rmse_ratio"] <= 1.10 for v in s1.values())))
    # ---- S2
    out["S2"] = s2_peaks()
    return out


def s2_peaks():
    res = {}
    def peak_perf(c, D, m):
        tr = truth(c["scen"]); tv = np.log(tr["peak_RH"]) if tr.get("peak_RH") else np.nan
        ok = ok_mask(D, m); rep = (D.get(f"{m}_pk_report", np.zeros(len(D["rep"]))) == 1) & ok
        est, lo, hi = D[f"{m}_lrh"], D[f"{m}_lrh_lo"], D[f"{m}_lrh_hi"]
        both = np.mean(D[f"{m}_pkAB"][ok] > 0.5)
        if rep.sum() < 20 or not np.isfinite(tv):
            return dict(identified=float(both), n_report=int(rep.sum()))
        cov_c = float(np.mean((lo[rep] <= tv) & (tv <= hi[rep])))
        cov_u = float(np.sum((lo[rep] <= tv) & (tv <= hi[rep])) / ok.sum())
        return dict(identified=float(both), n_report=int(rep.sum()), coverage_cond=cov_c, coverage_uncond=cov_u,
                    rmse=float(np.sqrt(np.mean((est[rep] - tv) ** 2))), width=float(np.mean(hi[rep] - lo[rep])))
    for grp, pairs in (("S2a", (("U1", "lnorm"), ("U2", "lnorm"), ("U4", "llogis"))),
                       ("S2b", (("U8", "lnorm"), ("U9", "llogis")))):
        det = {}
        for scen, ref in pairs:
            sub = "pilot" if scen in C.PILOT else "main"
            cl = get_cells(sub, (scen,), (200,))
            if not cl:
                continue
            c, D = cl[0]; q, r_ = peak_perf(c, D, "qteg"), peak_perf(c, D, ref)
            ok = all(k in q for k in ("coverage_cond", "rmse")) and all(k in r_ for k in ("rmse", "width"))
            det[scen] = dict(qteg=q, reference=ref, ref_perf=r_,
                             pass_=bool(ok and q["coverage_cond"] >= 0.90 and q["rmse"] <= 1.10 * r_["rmse"]
                                        and q["width"] <= 1.25 * r_["width"] and q["identified"] >= 0.80))
        res[grp] = det
    u11 = get_cells("main", ("U11",), (200,))
    if u11:
        res["U11_absolute"] = peak_perf(u11[0][0], u11[0][1], "qteg")
    spec = {}
    for scen, sub in (("A1", "main"), ("N1", "null_eval"), ("U10", "pilot")):
        cl = get_cells(sub, (scen,), (200,))
        if cl:
            c, D = cl[0]
            spec[scen] = {m: float(np.mean(((D[f"{m}_pkA"] > 0.5) | (D[f"{m}_pkB"] > 0.5))[ok_mask(D, m)]))
                          for m in PARAM_ALL if f"{m}_pkA" in D}
    res["false_peak"] = spec
    res["specificity_met"] = bool(spec and all(v.get("qteg", 1) <= 0.10 for v in spec.values()))
    for g in ("S2a", "S2b"):
        res[f"{g}_met"] = bool(res.get(g) and all(v["pass_"] for v in res[g].values()) and res["specificity_met"])
    return res


# ============================================================ decomposition, peaks, diagnostic, sensitivity
def decomp_cell(c, D, rng):
    rows = []
    param_in_M = [m for m in M_SET if m in PARAM_ALL] + ["qteg"]
    if True:
        tv = true_value(c["scen"], "d18", c)
        for name, focal_set, ref in (("best_parametric_vs_KM", param_in_M, ["km"]),
                                     ("best_fixed_power_vs_free", ["qteg"] + FIXED, ["ggfree"]),
                                     ("QTEG_vs_other_fixed", ["qteg"], FIXED)):
            meths = focal_set + ref; E, ok = sq_errors(D, meths, "d18", tv)
            if len(E) < 50:
                continue
            k = len(focal_set); W = boot_weights(len(E), 500, rng); RM = np.sqrt((W @ E) / len(E)); rm = np.sqrt(E.mean(0))
            num = rm[:k].min(); den = rm[k:].min(); rb = RM[:, :k].min(1) / RM[:, k:].min(1)
            rows.append(dict(cell=cell_label(c), scen=c["scen"], nA=c["nA"], setting=c["setting"], contrast=name,
                             ratio=float(num / den), lo=float(np.quantile(rb, 0.025)), hi=float(np.quantile(rb, 0.975)),
                             n_common=int(len(E))))
    return rows


def peak_cell(c, D):
    rows = []
    if True:
        tr = truth(c["scen"]); tv = np.log(tr["peak_RH"]) if tr.get("peak_RH") else np.nan
        for m in PARAM_ALL:
            if f"{m}_pkA" not in D:
                continue
            ok = ok_mask(D, m); r = dict(cell=cell_label(c), scen=c["scen"], nA=c["nA"], setting=c["setting"], method=m,
                                         true_peaks=f"{tr['n_max_A']}/{tr['n_max_B']}",
                                         identified_both=float(np.mean(D[f"{m}_pkAB"][ok] > 0.5)),
                                         any_peak=float(np.mean(((D[f"{m}_pkA"] > 0.5) | (D[f"{m}_pkB"] > 0.5))[ok])),
                                         reportable=float(np.mean(D[f"{m}_pk_report"][ok] == 1)))
            rep = ok & (D[f"{m}_pk_report"] == 1)
            if np.isfinite(tv) and rep.sum() >= 20:
                lo, hi, est = D[f"{m}_lrh_lo"][rep], D[f"{m}_lrh_hi"][rep], D[f"{m}_lrh"][rep]
                r.update(lrh_rmse=float(np.sqrt(np.mean((est - tv) ** 2))), lrh_cov_cond=float(np.mean((lo <= tv) & (tv <= hi))),
                         lrh_cov_uncond=float(np.sum((lo <= tv) & (tv <= hi)) / ok.sum()), lrh_width=float(np.mean(hi - lo)))
            rows.append(r)
    return rows


def diag_cell(c, D):
    rows = []
    if "ggfree_DQ" in D:
        tv = true_value(c["scen"], "d18", c)
        ok = ok_mask(D, "qteg") & ok_mask(D, "ggfree") & np.isfinite(D["ggfree_DQ"])
        if ok.sum() < 100:
            return rows
        eq, eg, dq = D["qteg_d18"][ok] - tv, D["ggfree_d18"][ok] - tv, D["ggfree_DQ"][ok]
        L = eq ** 2 - eg ** 2
        edges = np.unique(np.quantile(dq, np.linspace(0, 1, 11)))
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (dq >= lo) & (dq <= hi)
            if s.sum() < 10:
                continue
            rows.append(dict(scen=c["scen"], nA=c["nA"], setting=c["setting"], dq_lo=float(lo), dq_hi=float(hi),
                             dq_mid=float(np.mean(dq[s])), n=int(s.sum()), g=float(L[s].mean()),
                             g_se=float(L[s].std(ddof=1) / np.sqrt(s.sum())),
                             R=float(np.sqrt(np.mean(eq[s] ** 2) / np.mean(eg[s] ** 2)))))
        for side, s in (("DQ>0.5", dq > 0.5), ("DQ<=0.5", dq <= 0.5)):
            if s.sum() >= 20:
                rows.append(dict(scen=c["scen"], nA=c["nA"], setting=c["setting"], dq_lo=side, dq_hi="", dq_mid=float(np.mean(dq[s])),
                                 n=int(s.sum()), g=float(L[s].mean()), g_se=float(L[s].std(ddof=1) / np.sqrt(s.sum())),
                                 R=float(np.sqrt(np.mean(eq[s] ** 2) / np.mean(eg[s] ** 2)))))
    return rows


def sensitivity_rows():
    rows = []
    for si, c in enumerate(manifest()["cells_sens"]):
        D = load_cell("sens", si)
        if D is None:
            continue
        base = cells_where(sub=c["data_sub"], scen=c["scen"], nA=c["nA"], setting=c["setting"])
        Dm = load_cell("main", base[0][0]) if base else None
        tv = true_value(c["scen"], "d18", c); suffix = {"v3": "v3", "tight": "tight", "geom": "geom"}[c["prior"]]
        for m in PARAM_ALL:
            col = f"{m}_{suffix}_d18"
            if col not in D:
                continue
            pre = f"{m}_{suffix}"; ok = (D[f"{pre}_fail"] == 0) & np.isfinite(D[col])
            r = dict(prior={"v3": "rate_scale"}.get(c["prior"], c["prior"]), scen=c["scen"], nA=c["nA"], method=m, n=len(D["rep"]),
                     fail_rate=float(1 - ok.mean()), rmse=float(np.sqrt(np.mean((D[col][ok] - tv) ** 2))),
                     coverage=float(np.mean((D[col + "_lo"][ok] <= tv) & (tv <= D[col + "_hi"][ok]))),
                     rej_conv=float(np.mean((D[f"{pre}_pben"] > 0.975) & (D[f"{pre}_fail"] == 0))))
            if Dm is not None and f"{m}_d18" in Dm:
                reps = D["rep"].astype(int); okm = ok_mask(Dm, m)
                sel = np.isin(Dm["rep"].astype(int), reps) & okm
                r["rmse_main_same_reps"] = float(np.sqrt(np.mean((Dm[f"{m}_d18"][sel] - tv) ** 2)))
                r["rej_conv_main_same_reps"] = float(np.mean((Dm[f"{m}_pben"][np.isin(Dm["rep"].astype(int), reps)] > 0.975)
                                                             & okm[np.isin(Dm["rep"].astype(int), reps)]))
            rows.append(r)
    return rows


def write_csv(rows, name):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"  {name}: {len(rows)} rows", flush=True)


def one_pass(TH, scale):
    """Every non-calibration cell is read once; all per-cell summaries are computed from that read."""
    rej, perf, dec, diag, pk = [], [], [], [], []
    rng = np.random.default_rng(11); cl = manifest()["cells_main"]
    for ci, c in enumerate(cl):
        if c["sub"] in ("null_cal", "alloc_null_cal", "harm_cal"):
            continue
        D = load_cell("main", ci, cache=False)
        if D is None:
            continue
        if not c.get("extrap"):
            rej += rej_cell(c, D, TH, scale)
        perf += perf_cell(c, D)
        if c["sub"] in ("main", "pilot") and not c.get("extrap"):
            dec += decomp_cell(c, D, rng); diag += diag_cell(c, D)
        if c["scen"] in C.PEAK_SCEN and not c.get("extrap") and c["sub"] not in ("alloc_null_eval",):
            pk += peak_cell(c, D)
        if ci % 25 == 0:
            print(f"    cell {ci}/{len(cl)}", flush=True)
    return rej, perf, dec, diag, pk


def exec_diagnostics(res):
    """Per-task completion, crashes, failure/fallback/restart rates, minimum ESS of Delta_18 and achieved censoring."""
    global RES
    RES = res; suf = ("_fail", "_restart", "_route_fb", "_hessfloor", "_ess_d18", "_reject")
    rows, n_done, n_crash = [], 0, 0
    for t in manifest()["tasks"]:
        d = os.path.join(res, f"task_{t['task']:05d}")
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        n_done += 1
        parts = [_read_block(os.path.join(d, f)) for f in sorted(os.listdir(d))
                 if f.startswith("block_") and f.endswith(".npz") and ".tmp" not in f]
        cell = (manifest()["cells_main"] if t["group"] == "main" else manifest()["cells_sens"])[t["cell"]]
        cols = defaultdict(list)
        for keys, X in parts:
            for i, k in enumerate(keys):
                cols[k].append(X[:, i])
            for k in set(cols) - set(keys):
                cols[k].append(np.full(X.shape[0], np.nan))
        B = {k: np.concatenate(v) for k, v in cols.items()}
        n_crash += int(np.nansum(B.get("crash", 0)))
        r = dict(task=t["task"], group=t["group"], sub=cell["sub"], scen=cell["scen"], nA=cell["nA"], nB=cell["nB"],
                 setting=cell["setting"], prior=cell.get("prior", "main"), n=len(B["rep"]),
                 crashes=int(np.nansum(B.get("crash", 0))),
                 cens_A=float(np.nanmean(B["cens_A"])), cens_B=float(np.nanmean(B["cens_B"])))
        for k, v in B.items():
            if k.endswith(suf):
                r[k] = float(np.nanmin(v)) if k.endswith("_ess_d18") else float(np.nanmean(v))
        rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(HERE, "exec_diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"completed tasks {n_done}/{len(manifest()['tasks'])}; crashed replicates {n_crash}")
    for s_ in ("_fail", "_route_fb", "_restart"):
        cs = [k for k in keys if k.endswith(s_)]
        worst = sorted(((max(r.get(c, 0) or 0 for r in rows), c) for c in cs), reverse=True)[:5]
        print(f"highest {s_[1:]} rates: " + ", ".join(f"{c[:-len(s_)]} {v:.4f}" for v, c in worst))
        tot = [np.mean([r[c] for r in rows if c in r and np.isfinite(r[c])]) for c in cs]
        print(f"   mean {s_[1:]} rate over all methods and tasks: {np.nanmean(tot):.5f}")
    dev = max(abs((r["cens_A"] + r["cens_B"]) / 2 - (0.2 if r["setting"] == 20 else 0.4))
              for r in rows if r["setting"] in (20, 40) and r["nA"] == r["nB"])
    print(f"largest deviation of achieved pooled censoring from target (1:1 cells): {dev:.4f}")
    print("written: exec_diagnostics.csv")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--exec":
    exec_diagnostics(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results")); sys.exit(0)

if __name__ == "__main__":
    scale = check_lock(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    print(f"primary probability scale: {scale}", flush=True)
    th_rows, TH = calibrate(); write_csv(th_rows, "thresholds.csv")
    print(f"  calibration done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    rej, perf, dec_rows, diag, pk = one_pass(TH, scale)
    write_csv(rej, "rejection.csv"); write_csv(perf, "performance.csv"); write_csv(dec_rows, "decomposition.csv")
    write_csv(diag, "diagnostic.csv"); write_csv(pk, "peaks.csv")
    dec = criteria(); dec["primary_scale"] = scale; dec["protocol"] = C.PROTOCOL_VERSION
    json.dump(dec, open(os.path.join(OUT, "decisions.json"), "w"), indent=1, default=float)
    print("  decisions.json", flush=True)
    write_csv(sensitivity_rows(), "sensitivity.csv")
    print(f"aggregation finished in {(time.time() - t0) / 60:.1f} min; outputs in {OUT}", flush=True)
