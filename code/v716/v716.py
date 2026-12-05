"""Paper A v7.16: targeted post hoc computations requested in the December 2026 reviews.

Runs inside the existing project (protocol v5.2.1) from the subfolder v716/, reading the stored manifest and
the per-replicate result blocks; it never modifies them.  Every dataset is regenerated from its registered
random-number stream, so no new data are simulated except in the pseudo-true and MLE analyses.

    python v716.py plan                       choose high-threshold cells; list datasets to refit -> out/tail/plan.json
    python v716.py tail K NCHUNK              accurate Pr(Delta_18 > 0 | D) for datasets with id % NCHUNK == K
    python v716.py tailsum                    recalibrate and re-evaluate -> out/tail_*.csv
    python v716.py thresh                     bootstrap uncertainty of calibrated thresholds -> out/thresh_uncertainty.csv
    python v716.py mle K                      maximum-likelihood QTEG and free-power fits, main cell K -> out/mle/
    python v716.py mlesum                     summary against the stored Bayesian and Kaplan-Meier fits -> out/mle_summary.csv
    python v716.py pt K [N]                   pseudo-true analysis, job K = seed * 8 + scenario -> out/pt/
    python v716.py ptsum                      seed-to-seed variability -> out/pt_summary.csv

Accurate posterior probability (tail): self-normalised importance sampling from the validation module
(validate52.reference: relative MCSE <= 10% or absolute MCSE <= 1e-5, Pareto k-hat <= 0.7); datasets the
importance sampler cannot resolve fall back to four chains of 25,000 draws (validate52.long_chains).
Random streams use purpose ID 99, which the registered analyses never use.
"""
import csv, json, os, sys, time
from collections import defaultdict
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)
import cfg52 as C            # noqa: E402
import seeds52 as R          # noqa: E402
import run52                 # noqa: E402
import run_task52 as RT      # noqa: E402
import truth52 as T          # noqa: E402
import models52 as M         # noqa: E402

RES = os.environ.get("QTEG_RESULTS", os.path.join(PROJ, "results"))
MAN = os.environ.get("QTEG_MANIFEST", os.path.join(PROJ, "manifest.json"))
OUT = os.environ.get("V716_OUT", os.path.join(HERE, "out"))
THR = float(os.environ.get("V716_THR", 0.999))          # cells whose calibrated threshold is at least this
CUT = float(os.environ.get("V716_CUT", 0.95))           # refit every dataset with stored Pr(benefit) >= CUT
MINN = int(os.environ.get("V716_MINN", 21))           # minimum finite values for a quantile
AUDIT_LO, AUDIT_FRAC = 0.90, 0.02                       # plus a 2% audit sample from [0.90, CUT)
PURPOSE_V716 = 99
NAN = float("nan")
_MAN = None


# ===================================================================== stored results
def manifest():
    global _MAN
    if _MAN is None:
        _MAN = json.load(open(MAN))
        idx = defaultdict(list)
        for t in _MAN["tasks"]:
            idx[(t["group"], t["cell"])].append(t["task"])
        _MAN["_idx"] = idx
    return _MAN


def cells_where(**kw):
    out = []
    for i, c in enumerate(manifest()["cells_main"]):
        if all(c.get(k) == v if not isinstance(v, (tuple, list)) else c.get(k) in v for k, v in kw.items()):
            out.append((i, c))
    return out


def load_cell(ci):
    """All stored replicates of main-design cell ci as a dict of arrays sorted by replicate (None if absent)."""
    parts = []
    for tid in manifest()["_idx"][("main", ci)]:
        d = os.path.join(RES, f"task_{tid:05d}")
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.startswith("block_") and f.endswith(".npz") and ".tmp" not in f:
                parts.append(RT.load_block(os.path.join(d, f)))
    if not parts:
        return None
    keys = list(dict.fromkeys(k for p in parts for k in p))
    D = {k: np.concatenate([p.get(k, np.full(len(p["rep"]), np.nan)) for p in parts]) for k in keys}
    o = np.argsort(D["rep"], kind="stable")
    return {k: v[o] for k, v in D.items()}


def ok_of(D, m):
    f = D.get(f"{m}_fail")
    return np.zeros(len(D["rep"]), bool) if f is None else (f == 0)


def score(D, m, scale):
    """Decision statistic on the scale used by the registered aggregation (reject when score > threshold)."""
    if m in ("km", "rp"):
        s = D.get(f"{m}_z18")
    elif scale == "smooth":
        lc = D.get(f"{m}_lcben_s"); s = None if lc is None else -lc
    else:
        s = D.get(f"{m}_pben")
    if s is None:
        return None
    s = np.where(ok_of(D, m), s, np.nan)
    return s


def wilson(k, n):
    if n == 0:
        return NAN, NAN
    p = k / n; z = 1.96; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def maxq(arrs, q=0.975):
    arrs = [a[np.isfinite(a)] for a in arrs if a is not None and np.isfinite(a).sum() >= MINN]
    return max(float(np.quantile(a, q)) for a in arrs) if arrs else NAN


def boot_maxq(arrs, rng, B, q=0.975):
    arrs = [a[np.isfinite(a)] for a in arrs if a is not None and np.isfinite(a).sum() >= MINN]
    out = np.full(B, -np.inf)
    for a in arrs:
        for b0 in range(0, B, 50):
            nb = min(50, B - b0)
            idx = rng.integers(0, len(a), size=(nb, len(a)))
            out[b0:b0 + nb] = np.maximum(out[b0:b0 + nb], np.quantile(a[idx], q, axis=1))
    return out


def eval_cells(nA, st):
    ev = [(i, c) for i, c in cells_where(sub="null_eval", nA=nA, nB=nA, setting=st)]
    ev += [(i, c) for i, c in cells_where(sub="u13", nA=nA, nB=nA, setting=st)]
    ev += [(i, c) for i, c in cells_where(sub="main", nA=nA, nB=nA, setting=st)]
    return ev


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


# ===================================================================== 1. tail accuracy: plan
def plan():
    rng = np.random.default_rng(20261201)
    targets, entries = [], []
    groups = sorted({(c["nA"], c["setting"]) for _, c in cells_where(sub="null_cal") if c["nA"] == c["nB"]})
    for nA, st in groups:
        cal = cells_where(sub="null_cal", nA=nA, nB=nA, setting=st)
        Dcal = [(i, c, load_cell(i)) for i, c in cal]
        if any(D is None for _, _, D in Dcal):
            print(f"  n={nA} c{st}: calibration results missing, skipped"); continue
        for m in C.PRIMARY_PARAM:
            g = maxq([score(D, m, "draw") for _, _, D in Dcal])
            if not (np.isfinite(g) and g >= THR):
                continue
            targets.append(dict(method=m, nA=nA, setting=st, gamma_draw=g))
            for i, c, D in Dcal + [(i, c, load_cell(i)) for i, c in eval_cells(nA, st)]:
                if D is None:
                    continue
                p = score(D, m, "draw"); fin = np.isfinite(p)
                sel = np.where(fin & (p >= CUT))[0]
                aud = np.where(fin & (p >= AUDIT_LO) & (p < CUT))[0]
                aud = aud[rng.random(len(aud)) < AUDIT_FRAC]
                entries += [[int(i), int(D["rep"][k]), m, 0, float(p[k])] for k in sel]
                entries += [[int(i), int(D["rep"][k]), m, 1, float(p[k])] for k in aud]
            print(f"  target {m} n={nA} c{st}: gamma={g:.5f}; {len(entries)} entries so far", flush=True)
    keys = sorted({(e[0], e[1]) for e in entries})
    os.makedirs(os.path.join(OUT, "tail"), exist_ok=True)
    json.dump(dict(THR=THR, CUT=CUT, targets=targets, entries=entries, datasets=[list(k) for k in keys]),
              open(os.path.join(OUT, "tail", "plan.json"), "w"))
    print(f"plan: {len(targets)} target cells, {len(entries)} model fits on {len(keys)} datasets")


# ===================================================================== 1. tail accuracy: refits
def streams(cell, rep, m, n):
    key = (C.SUBSTUDY_ID[cell["sub"]], C.SCENARIO_ID[cell["scen"]], int(cell["nA"]), int(cell["nB"]),
           int(cell["setting"]), int(rep), PURPOSE_V716, C.METHOD_ID[m], C.PRIOR_ID["main"])
    ss = np.random.SeedSequence(entropy=R.master_entropy(), spawn_key=key)
    return [np.random.Generator(np.random.PCG64(s)) for s in ss.spawn(n)]


def tail(k, nchunk):
    import validate52 as V
    P = json.load(open(os.path.join(OUT, "tail", "plan.json")))
    by_ds = defaultdict(list)
    for ci, rep, m, audit, p in P["entries"]:
        by_ds[(ci, rep)].append((m, audit, p))
    od = os.path.join(OUT, "tail", "chunks"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"chunk_{k:04d}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line); done.add((r["ci"], r["rep"], r["m"]))
            except Exception:
                pass
    cl = manifest()["cells_main"]; n_new = 0; t_start = time.time()
    with open(path, "a") as f:
        for did, (ci, rep) in enumerate(P["datasets"]):
            if did % nchunk != k:
                continue
            todo = [(m, a, p) for m, a, p in by_ds[(ci, rep)] if (ci, rep, m) not in done]
            if not todo:
                continue
            cell = cl[ci]; data = run52.gen(cell, rep)
            for m, audit, p_stored in todo:
                t0 = time.time()
                tg = V.ParamTarget(m, "main", data); rngs = streams(cell, rep, m, 5)
                r = dict(ci=ci, rep=rep, m=m, audit=audit, p_stored=p_stored,
                         ev_A=int(data["A"][1].sum()), ev_B=int(data["B"][1].sum()))
                try:
                    ref = V.reference(tg, rngs[4])
                except Exception as e:                      # noqa: BLE001
                    ref = dict(ok_mode=0, err=repr(e)[:200])
                kh = ref.get("khat", NAN)
                resolved = int(ref.get("ok_mode", 0) == 1 and ref.get("ben_precise", 0) == 1
                               and np.isfinite(kh) and kh <= V.KHAT_MAX)
                r.update(is_p=1 - ref.get("ben_p", NAN), is_se=ref.get("ben_se", NAN), khat=kh,
                         n_is=ref.get("n_is", 0), is_resolved=resolved)
                if resolved:
                    r.update(p_acc=r["is_p"], se_acc=r["is_se"], src="is")
                else:
                    try:
                        lc, _, _ = V.long_chains(tg, rngs[:4])
                    except Exception:                       # noqa: BLE001
                        lc = dict(lc_ok=0)
                    if lc.get("lc_ok", 0) == 1:
                        p = 1 - lc["ben_lc_p"]; ess = max(lc.get("ben_lc_ess", 1.0), 1.0)
                        r.update(p_acc=p, se_acc=float(np.sqrt(max(p * (1 - p), 1e-12) / ess)), src="lc",
                                 lc_rhat=lc.get("lc_rhat_d18", NAN))
                    else:
                        r.update(p_acc=NAN, se_acc=NAN, src="fail")
                r["sec"] = time.time() - t0
                f.write(json.dumps({kk: (float(v) if isinstance(v, (np.floating,)) else v) for kk, v in r.items()}) + "\n")
                f.flush(); n_new += 1
    print(f"chunk {k}: {n_new} fits in {time.time() - t_start:.0f}s")


# ===================================================================== 1. tail accuracy: summary
def tailsum():
    P = json.load(open(os.path.join(OUT, "tail", "plan.json")))
    acc = {}
    od = os.path.join(OUT, "tail", "chunks")
    for fn in sorted(os.listdir(od)):
        for line in open(os.path.join(od, fn)):
            r = json.loads(line); acc[(r["ci"], r["rep"], r["m"])] = r
    n_plan = len(P["entries"]); n_done = sum((e[0], e[1], e[2]) in acc for e in P["entries"])
    print(f"refits available: {n_done} / {n_plan}")
    rng = np.random.default_rng(20261202); B = 1000
    th_rows, rej_rows, audit_rows, mism = [], [], [], 0
    for tgt in P["targets"]:
        m, nA, st = tgt["method"], tgt["nA"], tgt["setting"]
        def both(i, D):
            p0 = score(D, m, "draw"); p1 = p0.copy(); src = np.full(len(p0), "", dtype=object)
            for k, rep in enumerate(D["rep"].astype(int)):
                r = acc.get((i, rep, m))
                if r is None:
                    continue
                if not (r["ev_A"] == D["ev_A"][k] and r["ev_B"] == D["ev_B"][k]):
                    nonlocal_m[0] += 1
                if r["src"] != "fail" and np.isfinite(r["p_acc"]):
                    p1[k] = r["p_acc"]; src[k] = r["src"]
            return p0, p1, src
        nonlocal_m = [0]
        cal = [(i, c, load_cell(i)) for i, c in cells_where(sub="null_cal", nA=nA, nB=nA, setting=st)]
        cal = [(i, c, D) + both(i, D) for i, c, D in cal]
        g0 = maxq([x[3] for x in cal]); g1 = maxq([x[4] for x in cal])
        g1b = boot_maxq([x[4] for x in cal], rng, B)
        worst0 = max(cal, key=lambda x: np.nanquantile(x[3], 0.975))[1]["scen"]
        worst1 = max(cal, key=lambda x: np.nanquantile(x[4], 0.975))[1]["scen"]
        n_ref = sum(int((x[5] != "").sum()) for x in cal)
        th_rows.append(dict(method=m, nA=nA, setting=st, gamma_orig=g0, gamma_new=g1, gamma_new_se=float(np.std(g1b, ddof=1)),
                            gamma_new_q025=float(np.quantile(g1b, 0.025)), gamma_new_q975=float(np.quantile(g1b, 0.975)),
                            worst_null_orig=worst0, worst_null_new=worst1, cal_refits=n_ref))
        for i, c in eval_cells(nA, st):
            D = load_cell(i)
            if D is None:
                continue
            p0, p1, src = both(i, D); n = len(p0)
            dec = {"orig": np.nan_to_num(p0, nan=-1) > g0, "accP_origG": np.nan_to_num(p1, nan=-1) > g0,
                   "accP_newG": np.nan_to_num(p1, nan=-1) > g1, "conv_orig": np.nan_to_num(p0, nan=-1) > 0.975,
                   "conv_acc": np.nan_to_num(p1, nan=-1) > 0.975}
            r = dict(method=m, nA=nA, setting=st, sub=c["sub"], scen=c["scen"], n=n,
                     truth_d18=float(T.true_estimands(c["scen"])["Delta_18"]), refits=int((src != "").sum()),
                     refits_lc=int((src == "lc").sum()))
            for nm, v in dec.items():
                kk = int(v.sum()); lo, hi = wilson(kk, n); r[nm] = kk / n; r[nm + "_lo"], r[nm + "_hi"] = lo, hi
            r["flips_at_origG"] = int((dec["orig"] != dec["accP_origG"]).sum())
            Rb = np.array([(np.nan_to_num(p1, nan=-1) > g).mean() for g in g1b])
            r["accP_newG_bootq025"], r["accP_newG_bootq975"] = float(np.quantile(Rb, 0.025)), float(np.quantile(Rb, 0.975))
            rej_rows.append(r)
        mism += nonlocal_m[0]
    for (ci, rep, m), r in acc.items():
        if r.get("audit") == 1:
            g = next((t["gamma_draw"] for t in P["targets"] if t["method"] == m), NAN)
            audit_rows.append(dict(ci=ci, rep=rep, method=m, p_stored=r["p_stored"], p_acc=r["p_acc"], src=r["src"],
                                   exceeds_orig_threshold=int(np.isfinite(r["p_acc"]) and r["p_acc"] > g)))
    src_counts = defaultdict(int)
    for r in acc.values():
        src_counts[r["src"]] += 1
    write_csv(os.path.join(OUT, "tail_thresholds.csv"), th_rows)
    write_csv(os.path.join(OUT, "tail_rejection.csv"), rej_rows)
    if audit_rows:
        write_csv(os.path.join(OUT, "tail_audit.csv"), audit_rows)
    with open(os.path.join(OUT, "tail_report.txt"), "w") as f:
        f.write(f"refits {n_done}/{n_plan}; sources {dict(src_counts)}; event-count mismatches {mism}\n")
        f.write(f"audit fits {len(audit_rows)}; exceeding the original threshold {sum(a['exceeds_orig_threshold'] for a in audit_rows)}\n")
        for t in th_rows:
            f.write(f"{t['method']} n={t['nA']} c{t['setting']}: gamma {t['gamma_orig']:.5f} -> {t['gamma_new']:.5f} "
                    f"(SE {t['gamma_new_se']:.5f}); worst null {t['worst_null_orig']} -> {t['worst_null_new']}\n")
    print(open(os.path.join(OUT, "tail_report.txt")).read())


# ===================================================================== 2. threshold uncertainty (stored results only)
def thresh():
    B = int(os.environ.get("V716_BOOT", 1000)); rng = np.random.default_rng(20261203)
    methods = list(C.PRIMARY_PARAM) + ["pe_fix", "pe_q", "km", "rp"]
    rows = []
    groups = sorted({(c["nA"], c["setting"]) for _, c in cells_where(sub="null_cal") if c["nA"] == c["nB"]})
    for nA, st in groups:
        cal = [load_cell(i) for i, _ in cells_where(sub="null_cal", nA=nA, nB=nA, setting=st)]
        if any(D is None for D in cal):
            print(f"  n={nA} c{st}: calibration results missing, skipped"); continue
        ev = [(c, load_cell(i)) for i, c in eval_cells(nA, st)]
        for m in methods:
            if m in ("km", "rp"):
                scale = "wald"
            else:
                g_draw = maxq([score(D, m, "draw") for D in cal])
                scale = "smooth" if (np.isfinite(g_draw) and g_draw >= 1 - 1e-12) else "draw"
            S = [score(D, m, scale) for D in cal]
            if all(s is None for s in S):
                continue
            g = maxq(S); gb = boot_maxq(S, rng, B)
            null_max, null_r0 = [], []
            for c, D in ev:
                if D is None:
                    continue
                s = score(D, m, scale)
                if s is None:
                    continue
                n = len(s); srt = np.sort(s[np.isfinite(s)])
                rej = lambda gg: (len(srt) - np.searchsorted(srt, gg, side="right")) / n
                r0 = rej(g); Rb = np.array([rej(x) for x in gb])
                rows.append(dict(method=m, scale=scale, nA=nA, setting=st, sub=c["sub"], scen=c["scen"], n=n,
                                 gamma=g, gamma_sd=float(np.std(gb, ddof=1)), gamma_q025=float(np.quantile(gb, 0.025)),
                                 gamma_q975=float(np.quantile(gb, 0.975)), rej=r0, rej_boot_mean=float(Rb.mean()),
                                 rej_boot_sd=float(Rb.std(ddof=1)), rej_boot_q025=float(np.quantile(Rb, 0.025)),
                                 rej_boot_q975=float(np.quantile(Rb, 0.975))))
                if c["sub"] == "null_eval":
                    null_max.append(Rb); null_r0.append(r0)
            if null_max:
                mx = np.max(np.vstack(null_max), axis=0)
                rows.append(dict(method=m, scale=scale, nA=nA, setting=st, sub="null_eval", scen="MAX_OVER_NULLS",
                                 gamma=g, rej=float(max(null_r0)), rej_boot_mean=float(mx.mean()), rej_boot_q025=float(np.quantile(mx, 0.025)),
                                 rej_boot_q975=float(np.quantile(mx, 0.975)),
                                 prob_max_above_0025=float(np.mean(mx > 0.025))))
        print(f"  n={nA} c{st} done", flush=True)
    write_csv(os.path.join(OUT, "thresh_uncertainty.csv"), rows)


# ===================================================================== 3. maximum-likelihood comparator
MLE_MODELS = ("qteg", "ggfree")


def mle_cells():
    return [(i, c) for i, c in cells_where(sub="main", setting=20) if c["nA"] == c["nB"] and c["nA"] in (15, 30)]


def mle_fit(model, data):
    prep = model.prepare(data); nobs = len(data["A"][0]) + len(data["B"][0])
    nll = lambda th: (lambda v: -v / nobs if np.isfinite(v) else 1e10)(model.loglik(th, data, prep))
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
        return None, NAN
    nat = model.native(best.x)
    d = float(M.rmst(model.fam, C.TAU, nat["B"]) - M.rmst(model.fam, C.TAU, nat["A"]))
    lp = float(best.x[4]) if model.dim > 4 else NAN
    return (d if np.isfinite(d) else None), lp


def mle(k):
    reps = int(os.environ.get("V716_MLE_REPS", 5000))
    cl = mle_cells(); ci, cell = cl[k]
    od = os.path.join(OUT, "mle"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"mle_{ci:05d}.npz")
    if os.path.exists(path):
        print("exists", path); return
    est = {m: np.full(reps, np.nan) for m in MLE_MODELS}; lp = np.full(reps, np.nan); t0 = time.time()
    for rep in range(reps):
        data = run52.gen(cell, rep)
        for m in MLE_MODELS:
            d, l = mle_fit(M.ParamModel(m), data)
            if d is not None:
                est[m][rep] = d
            if m == "ggfree":
                lp[rep] = l
    np.savez_compressed(path, rep=np.arange(reps), lp_ggfree=lp, **{f"mle_{m}": v for m, v in est.items()})
    print(f"cell {ci} ({cell['scen']} n={cell['nA']}): {reps} reps in {time.time() - t0:.0f}s")


def rmse_of(e, tv):
    e = e[np.isfinite(e)]
    return (float(np.sqrt(np.mean((e - tv) ** 2))), float(np.mean(e - tv)), len(e)) if len(e) >= MINN else (NAN, NAN, len(e))


def mlesum():
    rows = []
    for ci, c in mle_cells():
        path = os.path.join(OUT, "mle", f"mle_{ci:05d}.npz")
        if not os.path.exists(path):
            continue
        Z = np.load(path); reps = Z["rep"].astype(int); D = load_cell(ci)
        if D is None:
            continue
        pos = {int(r): k for k, r in enumerate(D["rep"])}; idx = np.array([pos.get(r, -1) for r in reps])
        keep = idx >= 0; idx = idx[keep]
        tv = float(T.true_estimands(c["scen"])["Delta_18"])
        cols = {"mle_qteg": Z["mle_qteg"][keep], "mle_ggfree": Z["mle_ggfree"][keep]}
        for m in ("qteg", "ggfree", "km", "rp"):
            v = D.get(f"{m}_d18"); v = np.full(len(D["rep"]), np.nan) if v is None else v
            cols[f"bayes_{m}" if m in ("qteg", "ggfree") else m] = np.where(ok_of(D, m), v, np.nan)[idx]
        common = np.all(np.vstack([np.isfinite(v) for v in cols.values()]), axis=0)
        r = dict(scen=c["scen"], nA=c["nA"], setting=c["setting"], truth=tv, reps=int(keep.sum()), n_common=int(common.sum()),
                 ggfree_mle_p_lt_0p05=float(np.mean(np.exp(Z["lp_ggfree"][keep]) < 0.05)),
                 ggfree_mle_p_gt_5=float(np.mean(np.exp(Z["lp_ggfree"][keep]) > 5)))
        for nm, v in cols.items():
            r[f"{nm}_fail"] = float(np.mean(~np.isfinite(v)))
            r[f"{nm}_rmse_own"], r[f"{nm}_bias_own"], _ = rmse_of(v, tv)
            r[f"{nm}_rmse_common"], r[f"{nm}_bias_common"], _ = rmse_of(v[common], tv)
        for nm in cols:
            if nm != "km":
                r[f"{nm}_ratio_km_common"] = r[f"{nm}_rmse_common"] / r["km_rmse_common"]
                r[f"{nm}_ratio_km_own"] = r[f"{nm}_rmse_own"] / r["km_rmse_own"]
        rows.append(r)
    write_csv(os.path.join(OUT, "mle_summary.csv"), rows)
    for n in (15, 30):
        sel = [r for r in rows if r["nA"] == n]
        if sel:
            print(f"n={n}: median RMSE ratio to KM (common replicates) " + ", ".join(
                f"{nm}={np.nanmedian([r[f'{nm}_ratio_km_common'] for r in sel]):.3f}"
                for nm in ("mle_qteg", "mle_ggfree", "bayes_qteg", "bayes_ggfree", "rp")))


# ===================================================================== 4. pseudo-true values with independent seeds
PT_MODELS = ["qteg", "gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis"]
PT_SCEN = ["N3", "N4", "U13", "N1", "A1", "U2", "A8", "U11"]


def _per_obs(model, th, t, d, z):
    nat = model.native(np.asarray(th, float)); out = np.empty_like(t)
    for arm, zz in (("A", 0), ("B", 1)):
        mm = z == zz; lf, ls = model.logpdf_logsf(t[mm], nat[arm]); out[mm] = np.where(d[mm] == 1, lf, ls)
    return out


def _delta(model, th):
    nat = model.native(np.asarray(th, float))
    return float(M.rmst(model.fam, C.TAU, nat["B"]) - M.rmst(model.fam, C.TAU, nat["A"]))


def _num_grad(f, x, h):
    g = []
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h; g.append((f(x + e) - f(x - e)) / (2 * h))
    return np.array(g)


def pt(k, N=100_000):
    seed, si = divmod(k, len(PT_SCEN)); sc = PT_SCEN[si]
    od = os.path.join(OUT, "pt"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"pt_seed{seed + 1}_{sc}.json")
    if os.path.exists(path):
        print("exists", path); return
    rng = np.random.default_rng([20261201, seed + 1, si])        # independent of the original seed 20261129
    cal = T.calibrate_censoring(sc, 0.20, rng=np.random.default_rng(7))
    data = T.gen_data(sc, N, N, cal["t_end"], cal["rate"], rng, rng)
    t = np.r_[data["A"][0], data["B"][0]]; d = np.r_[data["A"][1], data["B"][1]]; z = np.r_[np.zeros(N, int), np.ones(N, int)]
    res = dict(scen=sc, seed=seed + 1, N=N, true_delta18=float(T.true_estimands(sc)["Delta_18"]), models={})
    for mn in PT_MODELS:
        model = M.ParamModel(mn); prep = model.prepare(data)
        nll = lambda th: (lambda v: -v / len(t) if np.isfinite(v) else 1e10)(model.loglik(th, data, prep))
        best = None
        for s in (model.data_start(data), model.prior_centre()):
            r = minimize(nll, s, method="BFGS", options=dict(gtol=1e-9, maxiter=5000))
            r = minimize(nll, r.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=20000))
            if best is None or r.fun < best.fun:
                best = r
        th = best.x
        Sc = _num_grad(lambda x: _per_obs(model, x, t, d, z), th, 1e-5).T; K = Sc.T @ Sc / len(t)
        J = -_num_grad(lambda x: _num_grad(lambda y: _per_obs(model, y, t, d, z).mean(), x, 1e-4), th, 1e-4); J = 0.5 * (J + J.T)
        g = _num_grad(lambda x: _delta(model, x), th, 1e-6)
        Ji = np.linalg.inv(J); v_mod = float(g @ Ji @ g); v_san = float(g @ Ji @ K @ Ji @ g); ds = _delta(model, th)
        e = dict(delta_star=ds, v_model=v_mod, v_sandwich=v_san, sd_ratio=float(np.sqrt(v_mod / v_san)),
                 p_hat=float(np.exp(th[4])) if model.dim > 4 else NAN)
        for n in (15, 50, 200):
            sm, ss = np.sqrt(v_mod / (2 * n)), np.sqrt(v_san / (2 * n))
            e[f"pred_reject_{n}"] = float(1 - norm.cdf((1.959964 * sm - ds) / ss))
        if mn == "ggfree" and sc in ("A8", "U11"):
            keep = [0, 1, 2, 3]; A_, b_, c_ = J[np.ix_(keep, keep)], J[keep, 4], J[4, 4]; u_, v_ = g[keep], g[4]
            Ai = np.linalg.inv(A_); v_fixed = float(u_ @ Ai @ u_)
            e.update(v_fixed=v_fixed, var_reduction=1 - v_fixed / v_mod, v_eff=float(v_ - b_ @ Ai @ u_))
        res["models"][mn] = e
        print(sc, seed + 1, mn, f"D*={ds:+.3f}", flush=True)
    json.dump(res, open(path, "w"), indent=1)


def ptsum():
    od = os.path.join(OUT, "pt"); rows = []; by = defaultdict(list)
    for fn in sorted(os.listdir(od)):
        r = json.load(open(os.path.join(od, fn)))
        for mn, e in r["models"].items():
            row = dict(scen=r["scen"], seed=r["seed"], model=mn, truth=r["true_delta18"], **e); rows.append(row)
            by[(r["scen"], mn)].append(row)
    summ = []
    for (sc, mn), rr in sorted(by.items()):
        s = dict(scen=sc, model=mn, seeds=len(rr))
        for kk in ("delta_star", "sd_ratio", "pred_reject_15", "pred_reject_50", "pred_reject_200", "var_reduction", "p_hat"):
            v = np.array([x.get(kk, NAN) for x in rr], float)
            if np.isfinite(v).any():
                s[f"{kk}_mean"], s[f"{kk}_sd"] = float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else NAN
                s[f"{kk}_min"], s[f"{kk}_max"] = float(np.nanmin(v)), float(np.nanmax(v))
        summ.append(s)
    write_csv(os.path.join(OUT, "pt_by_seed.csv"), rows); write_csv(os.path.join(OUT, "pt_summary.csv"), summ)


# ===================================================================== entry point
if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "help"
    if cmd == "plan":
        plan()
    elif cmd == "tail":
        tail(int(a[1]), int(a[2]))
    elif cmd == "tailsum":
        tailsum()
    elif cmd == "thresh":
        thresh()
    elif cmd == "mle":
        mle(int(a[1]))
    elif cmd == "mlesum":
        mlesum()
    elif cmd == "pt":
        pt(int(a[1]), int(a[2]) if len(a) > 2 else 100_000)
    elif cmd == "ptsum":
        ptsum()
    elif cmd == "ncells":
        print(len(mle_cells()))
    else:
        print(__doc__)
