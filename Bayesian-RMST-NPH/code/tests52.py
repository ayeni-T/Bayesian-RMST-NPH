"""Implementation verification for protocol v5.2.1 (reviewer's checklist, items 1-18).

    python tests52.py            # all tests (about 5-10 minutes)
    python tests52.py quick      # skip the slow Monte Carlo checks

Each test prints PASS/FAIL with the quantity checked; the script exits non-zero if any test fails.
"""
import json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(HERE, "manifest.json")):       # before registration: use the pilot manifest
    os.environ["QTEG_MANIFEST"] = os.path.join(HERE, "manifest_pilot.json")
    os.environ["QTEG_ENTROPY_FILE"] = os.path.join(HERE, "pilot_entropy.json")
MANIFEST_PATH = os.environ.get("QTEG_MANIFEST", os.path.join(HERE, "manifest.json"))
import numpy as np
from scipy import integrate, optimize
import cfg52 as C
import models52 as M
import truth52 as T
import analysis52 as A
import sampler52 as S

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
RES = []
HERE = os.path.dirname(os.path.abspath(__file__))


def check(name, ok, detail=""):
    RES.append((name, bool(ok))); print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def one(par):
    return {k: np.atleast_1d(np.asarray(v, float)) for k, v in par.items()}


def model_pars():
    """A spread of native parameter sets for every parametric model (both arms)."""
    rng = np.random.default_rng(11); out = []
    for name in C.PARAM_METHODS:
        for prior in ("main", "v3"):
            m = M.ParamModel(name, prior)
            for _ in range(3):
                th = m.prior_centre() + rng.normal(0, 0.3, m.dim)
                nat = m.native(th)
                out.append((name, prior, m.fam, one(nat["A"]), th, m))
    return out


PARS = model_pars()


def f_S_h(fam, par):
    S_ = lambda t: float(M.surv(fam, t, par)[0])
    h = lambda t: float(np.exp(M.logh(fam, t, par))[0])
    return S_, h


# 1-5. density, survival, hazard, cumulative hazard, quantiles
def test_family_functions():
    bad = {"dens": 0, "surv": 0, "haz": 0, "cumhaz": 0, "quant": 0}
    for name, prior, fam, par, th, m in PARS:
        S_, h = f_S_h(fam, par)
        f = lambda t: h(t) * S_(t)
        tot = integrate.quad(f, 0, np.inf, limit=500)[0]
        bad["dens"] += abs(tot - 1) > 1e-6
        ts = np.geomspace(1e-3, 500, 60); sv = np.array([S_(t) for t in ts])
        bad["surv"] += not (abs(S_(1e-40) - 1) < 1e-6 and np.all(np.diff(sv) <= 1e-12))
        hv = np.array([h(t) for t in ts]); bad["haz"] += not np.all(hv >= 0)
        for t in (2.0, 12.0, 40.0):
            Hn = integrate.quad(h, 0, t, limit=500)[0]
            bad["cumhaz"] += abs(Hn + np.log(S_(t))) > 1e-6 * max(1, Hn)
        for u in (0.1, 0.5, 0.9):
            q = M.quantile(fam, u, par)[0]
            bad["quant"] += abs(S_(q) - (1 - u)) > 1e-8
    for k, v in bad.items():
        check(f"family functions: {k}", v == 0, f"({v} failures over {len(PARS)} parameter sets)")


# 6. median parameterization
def test_median():
    bad = 0
    for name, prior, fam, par, th, m in PARS:
        if prior != "main":
            continue
        nat = m.native(th)
        for arm, z in (("A", 0), ("B", 1)):
            med = M.quantile(fam, 0.5, one(nat[arm]))[0]
            bad += abs(np.log(med) - (th[0] + th[1] * z)) > 1e-8
    check("median parameterization reproduces exp(c0 + c1 Z)", bad == 0, f"({bad} failures)")


# 7. closed-form RMST
def test_rmst():
    bad = 0
    for name, prior, fam, par, th, m in PARS:
        S_, _ = f_S_h(fam, par)
        for tau in (6.0, 18.0, 60.0):
            q = integrate.quad(S_, 0, tau, limit=500, epsabs=1e-12)[0]
            bad += abs(q - M.rmst(fam, tau, par)[0]) > 1e-7
    check("closed-form RMST = numerical integration", bad == 0, f"({bad} failures)")


# 8. hazard-ratio limits
def test_hr_limits():
    rows = []
    for p, a in ((0.5, 3.0), (1.0, 2.0), (0.25, 5.0), (0.75, 2.0)):
        bA = T.beta_for_median(a, p); bB = 0.7 * bA
        hA = lambda t: np.exp(M.logh("gg", t, one(dict(a=a, p=p, b=bA))))[0]
        hB = lambda t: np.exp(M.logh("gg", t, one(dict(a=a, p=p, b=bB))))[0]
        TR = (bA / bB) ** (1 / p); tb = (1e7 / bA) ** (1 / p)      # beta t^p = 1e7: deep in the tail
        rows.append((p, hB(tb) / hA(tb), TR ** (-p)))
    ok = all(abs(r[1] - r[2]) < 2e-3 for r in rows)
    check("HR(inf) = beta_B/beta_A = TR^(-p) (common shape)", ok, str([(r[0], round(r[1], 4), round(r[2], 4)) for r in rows]))
    hA = lambda t: np.exp(M.logh("gg", t, one(dict(a=2.0, p=1.0, b=1.0))))[0]
    hB = lambda t: np.exp(M.logh("gg", t, one(dict(a=4.0, p=1.0, b=0.6))))[0]
    check("gamma HR(inf) = beta_B/beta_A with unequal shapes", abs(hB(1e5) / hA(1e5) - 0.6) < 1e-3, f"{hB(1e5) / hA(1e5):.4f}")


# 9. peak times vs numerical optimisation
def test_peaks():
    tr = {s: T.true_estimands(s) for s in ("U1", "U2", "U4", "U8", "U9", "U11", "A8", "U7")}
    bad = []
    for s, r in tr.items():
        A_, B_ = T.scenario(s)
        for arm, X in (("A", A_), ("B", B_)):
            t0 = r[f"peak_t_{arm}"]
            res = optimize.minimize_scalar(lambda t: -float(X.h(t)), bounds=(0.5 * t0, 2 * t0), method="bounded",
                                           options=dict(xatol=1e-8))
            if abs(res.x - t0) / t0 > 2e-3:
                bad.append((s, arm, t0, res.x))
    check("true peak times agree with numerical optimisation (0.2%)", not bad, str(bad))


# 10. equal-RMST nulls
def test_nulls():
    vals = {s: T.true_estimands(s) for s in ("N3", "N4", "U13", "N5")}
    d = {s: (v["Delta_6"] if s == "N5" else v["Delta_18"]) for s, v in vals.items()}
    check("equal-RMST nulls |Delta| < 1e-8", all(abs(x) < 1e-8 for x in d.values()), str({k: f"{v:.1e}" for k, v in d.items()}))
    ind = json.load(open(os.path.join(HERE, "truth_v52_independent.json")))
    mx = max(abs(T.true_estimands(s)[f"Delta_{k}"] - ind[s][f"Delta_{k}"]) for s in T.ALL_SCENARIOS for k in ("6", "18", "60"))
    check("truth agrees with independent v5.2 truth check", mx < 1e-8, f"max |diff| {mx:.1e}")


# 11. censoring achieved
def test_censoring():
    man = json.load(open(MANIFEST_PATH))
    bad = []
    rng = np.random.default_rng(2026)
    picks = [c for c in man["cells_main"] if not c.get("extrap") and c["nA"] == 200 and c["sub"] in ("main", "null_eval")][:12]
    for c in picks:
        n = 100_000
        dA = T.gen_data(c["scen"], n, n, c["t_end"], c["rate"], rng, rng)
        pooled = 1 - (dA["A"][1].sum() + dA["B"][1].sum()) / (2 * n)
        if abs(pooled - c["target"]) > C.CENS_TOL + 0.005:
            bad.append((c["scen"], c["target"], round(pooled, 4)))
    check("achieved censoring within tolerance (independent re-simulation)", not bad, str(bad) if bad else f"{len(picks)} cells")


# 12. likelihood contributions
def test_likelihood():
    rng = np.random.default_rng(3); data = T.gen_data("U2", 40, 40, 36.0, 0.02, rng, rng); bad = 0
    for name, prior, fam, par, th, m in PARS:
        nat = m.native(th); v = 0.0
        for arm in "AB":
            t, d = data[arm]; lf, ls = m.logpdf_logsf(t, nat[arm])
            v += np.sum(np.where(d == 1, lf, ls))
            # direct: events log f = log h + log S ; censored log S
            Sx = M.surv(fam, t, one(nat[arm]))[0]; hx = np.exp(M.logh(fam, t, one(nat[arm]))[0])
            v_direct = np.sum(np.where(d == 1, np.log(hx * Sx), np.log(Sx)))
            bad += abs(np.sum(np.where(d == 1, lf, ls)) - v_direct) > 1e-6 * abs(v_direct)
        bad += abs(v - m.loglik(th, data)) > 1e-8
    check("likelihood: event and censored contributions", bad == 0, f"({bad} failures)")


# 13. posterior sampler vs high-accuracy reference
def test_sampler():
    rng = np.random.default_rng(5); data = T.gen_data("U2", 30, 30, 48.0, 0.004, rng, rng)
    bad = []
    for name in ("qteg", "ggfree", "lnorm"):
        m = M.ParamModel(name); prep = m.prepare(data); lp = lambda th: m.log_post(th, data, prep)
        dr, info = S.sample(lp, [m.prior_centre(), m.data_start(data)], np.random.default_rng(1))
        d18 = M.rmst(m.fam, 18.0, m.native(dr)["B"]) - M.rmst(m.fam, 18.0, m.native(dr)["A"])
        # reference: self-normalised importance sampling from the Laplace t (200,000 draws)
        mode, _ = S.find_mode(lp, [m.data_start(data)]); cov, _ = S.laplace_cov(lp, mode)
        r2 = np.random.default_rng(2); nu = 5; L = np.linalg.cholesky(cov * 1.69)
        z = r2.standard_normal((200_000, m.dim)); g = r2.chisquare(nu, 200_000) / nu
        X = mode + (z @ L.T) / np.sqrt(g)[:, None]
        Linv = np.linalg.inv(L); logdet = np.sum(np.log(np.diag(L)))
        NI = 100_000
        lq = np.array([S.mvt_logpdf(x, mode, Linv, logdet, nu) for x in X[:NI]])
        lpv = np.array([lp(x) for x in X[:NI]])
        lw = np.where(np.isfinite(lpv), lpv - lq, -np.inf)
        w = np.exp(lw - np.max(lw)); w /= w.sum()
        with np.errstate(all="ignore"):
            nat = m.native(X[:NI]); dref = M.rmst(m.fam, 18.0, nat["B"]) - M.rmst(m.fam, 18.0, nat["A"])
        dref = np.where(w > 0, dref, 0.0)
        mref = np.sum(w * dref); pref = np.sum(w * (dref > 0))
        print(f"      IS ESS {1 / np.sum(w ** 2):.0f}")
        se = np.std(d18) / np.sqrt(S.ess_bulk(d18))
        ok = abs(np.mean(d18) - mref) < 4 * se + 0.01 and abs(np.mean(d18 > 0) - pref) < 0.03
        if not ok:
            bad.append((name, np.mean(d18), mref, np.mean(d18 > 0), pref))
        print(f"      {name}: mean {np.mean(d18):.4f} vs ref {mref:.4f}; P>0 {np.mean(d18 > 0):.4f} vs {pref:.4f}; acc {info['acc']:.2f}")
    check("posterior sampler agrees with importance-sampling reference", not bad, str(bad))


# 15. random-number streams
def test_streams():
    import run52
    man = json.load(open(MANIFEST_PATH))
    cell = next(c for c in man["cells_main"] if c["scen"] == "U2" and c["nA"] == 15 and c["sub"] == "main" and c["target"] == 0.2)
    a = run52.gen(cell, 7); b = run52.gen(cell, 7); c2 = run52.gen(cell, 8)
    same = all(np.array_equal(a[k][0], b[k][0]) for k in "AB"); diff = not np.array_equal(a["A"][0], c2["A"][0])
    check("data streams reproducible and replicate-specific", same and diff)
    c_cal = next(c for c in man["cells_main"] if c["scen"] == "N1" and c["nA"] == 15 and c["sub"] == "null_cal" and c["target"] == 0.2)
    c_ev = next(c for c in man["cells_main"] if c["scen"] == "N1" and c["nA"] == 15 and c["sub"] == "null_eval" and c["target"] == 0.2)
    check("calibration and evaluation datasets are independent", not np.array_equal(run52.gen(c_cal, 0)["A"][0], run52.gen(c_ev, 0)["A"][0]))
    r1 = run52.analyse(cell, 3); r2 = run52.analyse(cell, 3)
    eq = all((np.isnan(r1[k]) and np.isnan(r2[k])) or r1[k] == r2[k] for k in r1 if k != "sec_total" and isinstance(r1[k], (int, float)))
    check("full analysis reproducible (bitwise)", eq)
    # method independence: QTEG result unchanged when targeted models are removed from the run
    cell2 = dict(cell); cell2["scen"] = "U2"
    import cfg52
    saved = cfg52.TARGETED; cfg52.TARGETED = ()
    try:
        r3 = run52.analyse(cell, 3)
    finally:
        cfg52.TARGETED = saved
    check("streams method-independent (QTEG unchanged without targeted models)", r3["qteg_d18"] == r1["qteg_d18"] and "ggarm_d18" not in r3)


# 16. checkpointing
def test_checkpoint():
    tmp = tempfile.mkdtemp()
    try:
        man = json.load(open(MANIFEST_PATH))
        tid = next(t["task"] for t in man["tasks"] if t["group"] == "sens")
        env = dict(os.environ, QTEG_TEST_REPS="4", QTEG_TEST_BLOCK="2")
        run = lambda extra: subprocess.run([sys.executable, os.path.join(HERE, "run_task52.py"), str(tid), "--out", tmp] + extra,
                                           env=env, capture_output=True, text=True)
        run(["--max-blocks", "1"])
        d = os.path.join(tmp, f"task_{tid:05d}"); first = sorted(os.listdir(d))
        run([]); done = json.load(open(os.path.join(d, "DONE")))
        tmp2 = tempfile.mkdtemp(); run2 = subprocess.run([sys.executable, os.path.join(HERE, "run_task52.py"), str(tid), "--out", tmp2],
                                                          env=env, capture_output=True, text=True)
        done2 = json.load(open(os.path.join(tmp2, f"task_{tid:05d}", "DONE")))
        shutil.rmtree(tmp2)
        check("checkpoint restart reproduces identical blocks", done == done2 and "block_00.npz" in first, f"{len(done)} blocks")
    finally:
        shutil.rmtree(tmp)


# 19. generator vs truth (Monte Carlo, 400,000 per arm)
def test_generator_mc():
    rng = np.random.default_rng(99); bad = []
    for s in T.ALL_SCENARIOS:
        A_, B_ = T.scenario(s); tr = T.true_estimands(s)
        for arm, X in (("A", A_), ("B", B_)):
            x = X.sample(400_000, rng); v = np.minimum(x, 18.0)
            m, se = v.mean(), v.std() / np.sqrt(len(v))
            if abs(m - tr[f"rmst{arm}_18"]) > 4.5 * se:
                bad.append((s, arm, round(m, 4), round(tr[f"rmst{arm}_18"], 4), round(se, 4)))
    check("generators reproduce true RMST(18) (400,000 per arm)", not bad, str(bad) if bad else "31 scenarios x 2 arms")


# 20-22. RP validity, PE and KM RMST
def test_rp_pe_km():
    rng = np.random.default_rng(4)
    knots = np.array([0.0, 1.2, 2.3, 3.6]); bad = 0
    for _ in range(300):
        g = rng.normal([1.0, 0.05, -0.1], [0.6, 0.15, 0.3]); th1 = rng.normal(0, 0.6)
        x = np.linspace(knots[0], knots[-1], 20001); _, dB = A._ns_basis(x, knots)
        brute = bool(np.all(dB @ g + th1 > 0))
        exact = bool(A._seg_ok(g[None, :], np.array([th1]), knots)[0])
        bad += brute != exact
    check("Royston-Parmar exact hazard-validity check = brute force", bad == 0, f"({bad}/300 disagreements)")
    lam = rng.gamma(2, 0.05, (5, 6)); cuts = np.array(C.PE_CUTS_FIXED, float)
    g_ = np.linspace(0, 18, 180001)
    Sg = np.array([[A._pe_S(lam[i:i + 1], cuts, t)[0] for t in g_[::100]] for i in range(5)])
    num = A._trapz(Sg, g_[::100], axis=1)
    check("piecewise-exponential closed-form RMST", np.allclose(num, A._pe_rmst(lam, cuts, 18.0), atol=1e-4))
    t = np.array([1, 2, 3, 5, 8, 13, 21.0]); d = np.array([1, 0, 1, 1, 0, 1, 0])
    area, _ = A._km_rmst(t, d, 18.0)
    # hand calculation: S = 1 to 1, 6/7 to 3, (6/7)(4/5) to 5, (6/7)(4/5)(3/4) to 13, then x (1/2) to 18
    s1 = 6 / 7; s2 = s1 * 4 / 5; s3 = s2 * 3 / 4; s4 = s3 * 1 / 2
    hand = 1 * 1 + s1 * 2 + s2 * 2 + s3 * 8 + s4 * 5
    check("Kaplan-Meier RMST hand calculation", abs(area - hand) < 1e-12, f"{area:.6f} vs {hand:.6f}")


if __name__ == "__main__":
    test_family_functions(); test_median(); test_rmst(); test_hr_limits(); test_peaks(); test_nulls()
    test_likelihood(); test_rp_pe_km(); test_streams(); test_checkpoint()
    if not QUICK:
        test_censoring(); test_generator_mc(); test_sampler()
    n_fail = sum(not ok for _, ok in RES)
    print(f"\n{len(RES) - n_fail}/{len(RES)} checks passed")
    sys.exit(1 if n_fail else 0)
