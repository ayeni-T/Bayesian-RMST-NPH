"""Real-data analyses of the four trial endpoints under the frozen protocol (Paper A).

    python realdata52.py --trial gastric|ncog|colon|colon_rfs|all [--quick] [--out realdata]

Uses the registered simulation modules unchanged (models52, sampler52, analysis52) and adds only
trial-level analyses.  Outputs per trial: <out>/results_<trial>.json and <out>/curves_<trial>.npz.
Data files (subfolder data/): gastric_gtsg.csv, ncog_headneck.csv, colon_lev5fu.csv, colon_rfs_lev5fu.csv.
"""
import argparse, csv, json, os, sys, time
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.special import logsumexp, gammaincc
from scipy.optimize import minimize
import cfg52 as C
import models52 as M
import sampler52 as S
import analysis52 as A

HERE = os.path.dirname(os.path.abspath(__file__))
_trapz = A._trapz
MODELS = list(C.PRIMARY_PARAM) + list(C.TARGETED_PARAM)            # 12 parametric models
LABEL = dict(qteg="QTEG", gg025="GG (p = 0.25)", gg075="GG (p = 0.75)", gam="Gamma", ggfree="GG (free p)",
             ggarm="GG (arm-specific p)", ggc010="GG centred (0.10)", ggc025="GG centred (0.25)",
             ggc050="GG centred (0.50)", weib="Weibull", lnorm="Log-normal", llogis="Log-logistic",
             pe_q="PE (quartile cuts)", pe_fix="PE (fixed cuts)", rp="Royston-Parmar", km="Kaplan-Meier")
TRIALS = {
    "gastric": dict(id=1, file="gastric_gtsg.csv", name="GTSG gastric cancer, overall survival",
                    arms={"A": "Chemotherapy", "B": "Chemotherapy + radiotherapy"}, tau=24.0,
                    taus=[6, 12, 24, 36, 60], hr_times=[3, 6, 12, 24, 36], tmax=96.0, trunc=24.0, horizon=60.0,
                    risk_times=[0, 12, 24, 36, 48, 60, 72, 84]),
    "ncog": dict(id=2, file="ncog_headneck.csv", name="NCOG head and neck cancer, overall survival",
                 arms={"A": "Radiotherapy", "B": "Radiotherapy + chemotherapy"}, tau=24.0,
                 taus=[6, 12, 24, 36], hr_times=[3, 6, 12, 24], tmax=60.0, trunc=18.0, horizon=36.0,
                 risk_times=[0, 12, 24, 36, 48, 60]),
    "colon": dict(id=3, file="colon_lev5fu.csv", name="NCCTG colon cancer, overall survival",
                  arms={"A": "Observation", "B": "Levamisole + fluorouracil"}, tau=60.0,
                  taus=[6, 12, 24, 36, 60, 96], hr_times=[3, 6, 12, 24, 48], tmax=108.0, trunc=36.0, horizon=96.0,
                  risk_times=[0, 12, 24, 36, 48, 60, 72, 84, 96], covariates=True),
    "colon_rfs": dict(id=4, file="colon_rfs_lev5fu.csv", name="NCCTG colon cancer, recurrence-free survival",
                      arms={"A": "Observation", "B": "Levamisole + fluorouracil"}, tau=60.0,
                      taus=[6, 12, 24, 36, 60, 96], hr_times=[3, 6, 12, 24, 48], tmax=108.0, trunc=24.0, horizon=60.0,
                      risk_times=[0, 12, 24, 36, 48, 60, 72, 84, 96], covariates=True),
}
PRIOR_PI_Q = float(norm.cdf(np.log(0.6)) - norm.cdf(np.log(0.4)))      # computed, not hard-coded


def qs(x):
    x = np.ravel(np.asarray(x, float)); x = x[np.isfinite(x)]
    if len(x) < 10:
        return dict(mean=np.nan, median=np.nan, lo=np.nan, hi=np.nan)
    lo, hi = np.quantile(x, [0.025, 0.975])
    return dict(mean=float(np.mean(x)), median=float(np.median(x)), lo=float(lo), hi=float(hi))


def rng_for(trial, purpose, method=0, chain=0):
    import seeds52
    ss = np.random.SeedSequence(entropy=seeds52.master_entropy(),
                                spawn_key=(90, TRIALS[trial]["id"], purpose, C.METHOD_ID.get(method, 0) if isinstance(method, str) else method, chain))
    return np.random.Generator(np.random.PCG64(ss))


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    num = lambda v: np.array([float(x) if x not in ("", "NA", "nan") else np.nan for x in v])
    return {k: (np.array(v) if k == "arm" else num(v)) for k, v in cols.items()}


def load(trial):
    cfg = TRIALS[trial]
    path = os.path.join(HERE, "data", cfg["file"])                  # data files live in the data/ subfolder
    if not os.path.exists(path):
        path = os.path.join(HERE, cfg["file"])
    df = read_csv(path)
    data = {a: (df["time_months"][df["arm"] == a].astype(float), df["status"][df["arm"] == a].astype(int)) for a in "AB"}
    return cfg, df, data


def truncate(data, tcut):
    return {a: (np.minimum(t, tcut), np.where(t > tcut, 0, d)) for a, (t, d) in data.items()}


# ============================================================ standard analyses
def cox(t, d, X, max_iter=50):
    """Breslow partial likelihood, Newton-Raphson; X (n, q).  Returns beta, covariance."""
    order = np.argsort(t); t, d, X = t[order], d[order], X[order]
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ b; w = np.exp(eta - eta.max())
        U = np.zeros_like(b); I = np.zeros((len(b), len(b)))
        for u in np.unique(t[d == 1]):
            at = t >= u; ev = (t == u) & (d == 1); m = ev.sum()
            s0 = w[at].sum(); s1 = (w[at, None] * X[at]).sum(0); s2 = (w[at, None, None] * X[at, :, None] * X[at, None, :]).sum(0)
            U += X[ev].sum(0) - m * s1 / s0; I += m * (s2 / s0 - np.outer(s1, s1) / s0 ** 2)
        step = np.linalg.solve(I, U); b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b, np.linalg.inv(I)


def ph_test(t, d, z):
    """Wald test of the treatment x log(time) interaction (time-varying Cox coefficient)."""
    order = np.argsort(t); t, d, z = t[order], d[order], z[order]
    b = np.zeros(2)
    for _ in range(50):
        U = np.zeros(2); I = np.zeros((2, 2))
        for u in np.unique(t[d == 1]):
            at = t >= u; ev = (t == u) & (d == 1); m = ev.sum()
            x = np.column_stack([z[at], z[at] * np.log(u)]); w = np.exp(x @ b)
            s0 = w.sum(); s1 = (w[:, None] * x).sum(0); s2 = (w[:, None, None] * x[:, :, None] * x[:, None, :]).sum(0)
            xe = np.column_stack([z[ev], z[ev] * np.log(u)])
            U += xe.sum(0) - m * s1 / s0; I += m * (s2 / s0 - np.outer(s1, s1) / s0 ** 2)
        step = np.linalg.solve(I, U); b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    V = np.linalg.inv(I)
    return float(2 * norm.sf(abs(b[1] / np.sqrt(V[1, 1])))), float(b[1])


def standard(data, cfg):
    (tA, dA), (tB, dB) = data["A"], data["B"]
    t = np.r_[tA, tB]; d = np.r_[dA, dB]; g = np.r_[np.zeros(len(tA)), np.ones(len(tB))]
    Z, R = A.fh_z_batch(t, d, g[None, :]); Z = Z[0]; R = (R + R.T) / 2 + 1e-8 * np.eye(4)
    zmax = np.max(np.abs(Z))
    p_mc = 1 - multivariate_normal(mean=np.zeros(4), cov=R, allow_singular=True, maxpts=200000, abseps=1e-7).cdf(
        np.full(4, zmax), lower_limit=np.full(4, -zmax))
    b, V = cox(t, d, g[:, None]); se = np.sqrt(V[0, 0])
    out = dict(logrank_p=float(2 * norm.sf(abs(Z[0]))), logrank_z=float(Z[0]), maxcombo_p=float(p_mc),
               cox_hr=[float(np.exp(b[0])), float(np.exp(b[0] - 1.96 * se)), float(np.exp(b[0] + 1.96 * se))])
    out["ph_test_p"], out["ph_logt_coef"] = ph_test(t, d, g)
    for arm, (tt, dd) in data.items():
        kt, kS, _ = A._km(tt, dd); below = np.where(kS <= 0.5)[0]
        out[f"km_median_{arm}"] = float(kt[below[0]]) if len(below) else None
        out[f"n_{arm}"] = int(len(tt)); out[f"events_{arm}"] = int(dd.sum()); out[f"maxfu_{arm}"] = float(tt.max())
    for tau in cfg["taus"]:
        aA, vA = A._km_rmst(tA, dA, tau); aB, vB = A._km_rmst(tB, dB, tau); se = np.sqrt(vA + vB)
        out[f"km_drmst_{tau:g}"] = [aB - aA, aB - aA - 1.96 * se, aB - aA + 1.96 * se]
    out["numbers_at_risk"] = {a: [int(np.sum(tt >= r)) for r in cfg["risk_times"]] for a, (tt, dd) in data.items()}
    out["risk_times"] = cfg["risk_times"]
    return out


# ============================================================ Bayesian fitting (4 chains)
def fit_model(name, data, trial, prior="main", nch=4, ndraw=5000, nburn=500, purpose=1):
    model = M.ParamModel(name, prior); prep = model.prepare(data)
    lp = lambda th: model.log_post(th, data, prep)
    chains, infos = [], []
    for c in range(nch):
        rng = rng_for(trial, purpose, name, c + 10 * C.PRIOR_ID[prior])
        starts = [model.data_start(data) + rng.normal(0, 0.3, model.dim), model.prior_centre(), model.data_start(data)]
        dr, info = S.sample(lp, starts, rng, n_keep=ndraw, n_burn=nburn, prior_centre=model.prior_centre())
        if dr is None:
            return model, None, dict(ok=False)
        chains.append(dr); infos.append(info)
    ch = np.array(chains)
    return model, ch, dict(ok=True, acc=float(np.mean([i["acc"] for i in infos])),
                           fallback=int(sum(i["route"] == "fallback" for i in infos)))


def rhat_ess(ch):
    """Rank-normalised split R-hat and bulk/tail ESS (sum over chains) per parameter."""
    out = []
    for j in range(ch.shape[2]):
        x = ch[:, :, j]; m, n = x.shape; h = n // 2
        sp = np.vstack([x[:, :h], x[:, h:2 * h]])
        from scipy.stats import rankdata
        z = norm.ppf((rankdata(sp).reshape(sp.shape) - 0.375) / (sp.size + 0.25))
        W = z.var(axis=1, ddof=1).mean(); B = h * z.mean(axis=1).var(ddof=1)
        rhat = float(np.sqrt(((h - 1) / h * W + B / h) / W))
        out.append(dict(rhat=rhat, ess_bulk=float(sum(S.ess_bulk(x[c]) for c in range(m))),
                        ess_tail=float(sum(S.ess_tail(x[c]) for c in range(m)))))
    return out


def model_summary(model, th, cfg, data):
    nat = model.native(th); fam = model.fam; tau = cfg["tau"]; out = {}
    R = {(a, t): M.rmst(fam, float(t), nat[a]) for a in "AB" for t in sorted(set(cfg["taus"] + [6, 12, tau]))}
    for t in cfg["taus"]:
        out[f"drmst_{t:g}"] = qs(R[("B", t)] - R[("A", t)])
    d6 = R[("B", 6)] - R[("A", 6)]; dt = R[("B", tau)] - R[("A", tau)]
    out["window"] = {"0-6": qs(d6), "6-12": qs(R[("B", 12)] - R[("A", 12)] - d6),
                     f"12-{tau:g}": qs(dt - (R[("B", 12)] - R[("A", 12)]))}
    out["p_benefit_tau"] = float(np.mean(dt > 0))
    m, s = np.mean(dt), np.std(dt, ddof=1); out["p_benefit_tau_smooth"] = float(norm.cdf(m / s))
    for eps in (0.0, 0.25, 0.5):
        out[f"p_harm6_{eps:g}"] = float(np.mean(d6 < -eps))
    for t in cfg["hr_times"]:
        out[f"hr_{t:g}"] = qs(np.exp(M.logh(fam, float(t), nat["B"]) - M.logh(fam, float(t), nat["A"])))
    t_late = 10 * cfg["tmax"]
    out["hr_late"] = qs(np.exp(M.logh(fam, t_late, nat["B"]) - M.logh(fam, t_late, nat["A"])))
    out["hr_late_time"] = t_late
    if fam == "gg":
        pA, pB = model.powers(th)
        if np.allclose(pA, pB):
            out["hr_limit"] = qs(nat["B"]["b"] / nat["A"]["b"])            # common power: beta_B / beta_A
    for u in (0.25, 0.5, 0.75):
        out[f"qratio_{u:g}"] = qs(M.quantile(fam, u, nat["B"]) / M.quantile(fam, u, nat["A"]))
    out["shape_A"] = qs(np.exp(th[:, 2])); out["shape_B"] = qs(np.exp(th[:, 2] + th[:, 3]))
    out["median_ratio"] = qs(np.exp(th[:, 1]))
    if model.ptype in ("free", "centred", "arm"):
        p = np.exp(th[:, 4]); out["p"] = qs(p)
        DQ = float(np.mean((p > 0.4) & (p < 0.6))); out["D_Q"] = DQ
        out["B_Q"] = float((DQ / (1 - DQ)) / (PRIOR_PI_Q / (1 - PRIOR_PI_Q))) if 0 < DQ < 1 else None
    # peak quantities inside the follow-up window
    t = np.r_[data["A"][0], data["B"][0]]; t_max, t_info = A.ctx_windows(data)
    pk = {}; A.peak_summary(fam, nat, len(th), "m", pk, dict(t_max=t_max, t_info=t_info))
    out["peaks"] = {k[2:]: v for k, v in pk.items()}
    return out, nat


def pointwise_ll(model, th, data):
    nat = model.native(th); cols = []
    for arm in "AB":
        t, d = data[arm]
        par = {k: np.asarray(v)[:, None] for k, v in nat[arm].items()}
        lf, ls = model.logpdf_logsf(t[None, :], par)
        cols.append(np.where(d[None, :] == 1, lf, ls))
    return np.concatenate(cols, axis=1)


def psis_loo(ll):
    """Pareto-smoothed importance-sampling LOO (Vehtari, Gelman and Gabry 2017).  ll: (S, n).
    Returns pointwise elpd and Pareto k-hat."""
    Sd, n = ll.shape; elpd = np.empty(n); khat = np.empty(n)
    Mt = int(np.ceil(min(0.2 * Sd, 3 * np.sqrt(Sd))))
    for i in range(n):
        lw = -ll[:, i]; lw = lw - lw.max()
        order = np.argsort(lw); tail = order[-Mt:]; cutoff = lw[order[-Mt - 1]]
        x = np.exp(lw[tail]) - np.exp(cutoff)                       # ascending
        k, sigma = _gpd_fit(x)
        khat[i] = k
        if np.isfinite(k):
            p = (np.arange(1, Mt + 1) - 0.5) / Mt
            lw[tail] = np.log(np.exp(cutoff) + _gpd_inv(p, k, sigma))
            lw = np.minimum(lw, 0.0)                                # truncate at the largest raw weight
        lw = lw - logsumexp(lw)
        elpd[i] = logsumexp(lw + ll[:, i])
    return elpd, khat


def _gpd_fit(x):
    """Generalized Pareto fit of Zhang and Stephens (2009) with the weakly informative prior on k used in
    PSIS (as in ArviZ/loo).  x ascending, positive."""
    n = len(x)
    if n < 5 or x[-1] <= 0:
        return np.nan, np.nan
    prior_bs, prior_k = 3, 10; m = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b = b / (prior_bs * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    k = np.log1p(-b[:, None] * x[None, :]).mean(axis=1)
    L = n * (np.log(-(b / k)) - k - 1)
    w = 1 / np.exp(L[None, :] - L[:, None]).sum(axis=1)
    ok = w >= 10 * np.finfo(float).eps; w = w[ok] / w[ok].sum()
    bp = np.sum(b[ok] * w); kp = np.log1p(-bp * x).mean(); sigma = -kp / bp
    kp = (n * kp + prior_k * 0.5) / (n + prior_k)
    return float(kp), float(sigma)


def _gpd_inv(p, k, sigma):
    return sigma * np.expm1(-k * np.log1p(-p)) / k if abs(k) > 1e-12 else -sigma * np.log1p(-p)


def exact_loo_refit(name, data, i_global, trial, prior="main"):
    """Exact leave-one-out log predictive density for observation i_global (index into A then B)."""
    nA = len(data["A"][0]); arm, j = ("A", i_global) if i_global < nA else ("B", i_global - nA)
    keep = np.ones(len(data[arm][0]), bool); keep[j] = False
    tr = dict(data); tr[arm] = (data[arm][0][keep], data[arm][1][keep])
    model, ch, info = fit_model(name, tr, trial, prior, nch=1, ndraw=3000, nburn=300, purpose=7)
    if ch is None:
        return np.nan
    ll = pointwise_ll(model, ch[0], data)
    return float(logsumexp(ll[:, i_global]) - np.log(ll.shape[0]))


def stacking_weights(L):
    K = L.shape[1]; w = np.full(K, 1 / K)
    for _ in range(20000):
        m = L.max(1, keepdims=True); E = np.exp(L - m); dens = E @ w
        grad = (E / dens[:, None]).mean(0); w_new = w * np.exp(0.02 * (grad - grad.max())); w_new /= w_new.sum()
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new; break
        w = w_new
    return w


def kfold(name, data, trial, K=10, ndraw=2000):
    rng = rng_for(trial, 8, name); folds = {}
    for arm in "AB":
        n = len(data[arm][0]); f = np.arange(n) % K; rng.shuffle(f); folds[arm] = f
    out = {a: np.zeros(len(data[a][0])) for a in "AB"}
    for k in range(K):
        tr = {a: (data[a][0][folds[a] != k], data[a][1][folds[a] != k]) for a in "AB"}
        model, ch, info = fit_model(name, tr, trial, nch=1, ndraw=ndraw, nburn=300, purpose=20 + k)
        if ch is None:
            return None
        ll = pointwise_ll(model, ch[0], data)
        nA = len(data["A"][0])
        for arm, off in (("A", 0), ("B", nA)):
            te = np.where(folds[arm] == k)[0]
            out[arm][te] = logsumexp(ll[:, off + te], axis=0) - np.log(ll.shape[0])
    return np.r_[out["A"], out["B"]]


# ============================================================ PE, RP, KM for trials
def pe_trial(data, cfg, rng, cuts, ndraw=20000):
    a0, b0 = C.PE_PRIOR; cuts = np.asarray(cuts, float); lam = {}
    for arm in "AB":
        t, d = data[arm]
        ev = np.array([np.sum((t > lo) & (t <= hi) & (d == 1)) for lo, hi in zip(cuts[:-1], cuts[1:])])
        ex = np.array([np.sum(np.clip(t, lo, hi) - lo) for lo, hi in zip(cuts[:-1], cuts[1:])])
        lam[arm] = rng.gamma(a0 + ev, 1 / (b0 + ex), size=(ndraw, len(ev)))
    out = {f"drmst_{t:g}": qs(A._pe_rmst(lam["B"], cuts, t) - A._pe_rmst(lam["A"], cuts, t)) for t in cfg["taus"]}
    for t in cfg["hr_times"]:
        j = np.searchsorted(cuts, t, side="right") - 1; out[f"hr_{t:g}"] = qs(lam["B"][:, j] / lam["A"][:, j])
    return out, lam, cuts


def rp_trial(data, cfg, rng, horizon=None, ndraw=4000):
    """Royston-Parmar (3 df) by maximum likelihood with draws checked for hazard validity over the whole line."""
    t = np.r_[data["A"][0], data["B"][0]]; d = np.r_[data["A"][1], data["B"][1]]
    z = np.r_[np.zeros(len(data["A"][0])), np.ones(len(data["B"][0]))]
    lt = np.log(t); le = lt[d == 1]
    knots = np.quantile(le, np.linspace(0, 1, C.RP_DF + 1)); knots[0], knots[-1] = le.min(), le.max()
    X, dX = A._ns_basis(lt, knots); pg = X.shape[1]
    sc = np.r_[1.0, np.maximum(X.std(axis=0), 1e-8), 1.0, 1.0]

    def nll_raw(par):
        g0, g, d0, d1 = par[0], par[1:1 + pg], par[1 + pg], par[2 + pg]
        eta = g0 + X @ g + z * (d0 + d1 * lt); deta = dX @ g + z * d1
        if np.any(deta[d == 1] <= 0) or np.any(eta > 50):
            return 1e10
        return -(np.sum(d * (np.log(deta) - lt + eta)) - np.sum(np.exp(eta)))
    nll = lambda ps: nll_raw(ps / sc)
    x0 = np.zeros(pg + 3); x0[1] = 1.0; x0[0] = -np.mean(lt)
    with np.errstate(all="ignore"):
        r = minimize(nll, x0 * sc, method="BFGS", options=dict(maxiter=3000, gtol=1e-8))
        Hm = S.num_hessian(nll, r.x, h=1e-5)
    cov = np.linalg.inv((Hm + Hm.T) / 2) / np.outer(sc, sc); par = r.x / sc
    keep = []; n_bad = n_tot = 0
    while sum(len(k) for k in keep) < ndraw and n_tot < 20 * ndraw:
        dr = rng.multivariate_normal(par, (cov + cov.T) / 2, size=ndraw); n_tot += ndraw
        ok = A._seg_ok(dr[:, 1:1 + pg], np.zeros(len(dr)), knots) & A._seg_ok(dr[:, 1:1 + pg], dr[:, 2 + pg], knots)
        _, dBr = A._ns_basis(np.array([knots[-1] + 1.0]), knots); br = (dr[:, 1:1 + pg] @ dBr.T)[:, 0]
        ok &= (dr[:, 1] > 0) & (dr[:, 1] + dr[:, 2 + pg] > 0) & (br > 0) & (br + dr[:, 2 + pg] > 0)
        n_bad += int((~ok).sum()); keep.append(dr[ok])
    dr = np.vstack(keep)[:ndraw]

    def curves(P, grid):
        lg = np.log(np.maximum(grid, 1e-8)); Xg, _ = A._ns_basis(lg, knots)
        eA = P[:, :1] + P[:, 1:1 + pg] @ Xg.T; eB = eA + P[:, 1 + pg:2 + pg] + P[:, 2 + pg:3 + pg] * lg[None, :]
        SA, SB = np.exp(-np.exp(eA)), np.exp(-np.exp(eB)); SA[:, 0] = SB[:, 0] = 1.0
        return SA, SB
    H = horizon or max(cfg["taus"])
    grid = np.linspace(0, H, int(H * 20) + 1); SA, SB = curves(dr, grid); SA0, SB0 = curves(par[None, :], grid)
    out = dict(reject_rate=n_bad / max(n_tot, 1))
    for tau in (cfg["taus"] if horizon is None else [horizon]):
        k = grid <= tau + 1e-9
        v = _trapz(SB[:, k] - SA[:, k], grid[k], axis=1); e = float(_trapz(SB0[0, k] - SA0[0, k], grid[k]))
        se = float(np.std(v, ddof=1)); out[f"drmst_{tau:g}"] = dict(mean=e, median=e, lo=e - 1.96 * se, hi=e + 1.96 * se)
    return out, (grid, SA, SB), (par, knots, pg)


# ============================================================ posterior predictive checks
def ppc(model, th, data, rng, grid, nrep=500, early=6.0):
    """Replicated Kaplan-Meier curves: event times from the posterior predictive, censoring from the
    reverse Kaplan-Meier of each arm.  Also the number of events in the first `early` months."""
    nat = model.native(th); fam = model.fam; bands, early_stat = {}, {}
    for arm in "AB":
        t, d = data[arm]; n = len(t)
        ct, cS, _ = A._km(t, 1 - d); reps = np.empty((nrep, len(grid))); ev = np.empty(nrep)
        for r in range(nrep):
            j = rng.integers(len(th)); par = {k: np.asarray(v)[[j]] for k, v in nat[arm].items()}
            T = M.quantile(fam, rng.uniform(size=n), {k: np.repeat(v, n) for k, v in par.items()})
            uc = rng.uniform(size=n); idx = np.searchsorted(-cS, -uc)
            Cc = np.minimum(np.where(idx < len(ct), ct[np.minimum(idx, len(ct) - 1)], t.max()), t.max())
            tt = np.minimum(T, Cc); dd = (T <= Cc).astype(int)
            kt, kS, _ = A._km(tt, dd); reps[r] = np.r_[1.0, kS][np.searchsorted(kt, grid, side="right")]
            ev[r] = np.sum((tt <= early) & (dd == 1))
        bands[arm] = np.quantile(reps, [0.025, 0.5, 0.975], axis=0)
        obs = int(np.sum((t <= early) & (d == 1)))
        early_stat[arm] = dict(observed=obs, pred=qs(ev), ppp=float(np.mean(ev >= obs)))
        kt, kS, _ = A._km(t, d); obs_curve = np.r_[1.0, kS][np.searchsorted(kt, grid, side="right")]
        inside = (obs_curve >= bands[arm][0] - 1e-12) & (obs_curve <= bands[arm][2] + 1e-12)
        early_stat[arm]["frac_inside"] = float(np.mean(inside)); early_stat[arm]["frac_inside_early"] = float(np.mean(inside[grid <= 12]))
    return bands, early_stat


# ============================================================ agreement with full follow-up
def map_prediction(name, data, horizon):
    model = M.ParamModel(name); prep = model.prepare(data)
    lp = lambda th: model.log_post(th, data, prep)
    mode, _ = S.find_mode(lp, [model.data_start(data), model.prior_centre()])
    if mode is None:
        return np.nan
    nat = model.native(mode[None, :])
    return float(M.rmst(model.fam, horizon, nat["B"])[0] - M.rmst(model.fam, horizon, nat["A"])[0])


def agreement(data, cfg, trial, quick):
    tr = truncate(data, cfg["trunc"]); H = cfg["horizon"]; out = {}
    (tA, dA), (tB, dB) = data["A"], data["B"]
    aA, vA = A._km_rmst(tA, dA, H); aB, vB = A._km_rmst(tB, dB, H); se = np.sqrt(vA + vB)
    out["km_full"] = dict(mean=aB - aA, lo=aB - aA - 1.96 * se, hi=aB - aA + 1.96 * se)
    out["numbers_at_risk_horizon"] = {a: int(np.sum(t >= H)) for a, (t, d) in data.items()}
    for name in MODELS:
        model, ch, info = fit_model(name, tr, trial, nch=2, ndraw=1000 if quick else 3000, nburn=300, purpose=30)
        if ch is None:
            continue
        nat = model.native(ch.reshape(-1, ch.shape[2]))
        out[name] = qs(M.rmst(model.fam, H, nat["B"]) - M.rmst(model.fam, H, nat["A"]))
    rng = rng_for(trial, 31)
    pe, lam, cuts = pe_trial(tr, dict(cfg, taus=[H]), rng, A.pe_cuts_quartile(tr)); out["pe_q"] = pe[f"drmst_{H:g}"]
    try:
        rp, _, _ = rp_trial(tr, cfg, rng, horizon=H); out["rp"] = rp[f"drmst_{H:g}"]
    except Exception as e:
        out["rp_error"] = str(e)[:100]
    # paired patient bootstrap of (truncated-data prediction - full-follow-up Kaplan-Meier), posterior-mode plug-in
    B = 30 if quick else 200; brng = rng_for(trial, 32); diffs = {m: [] for m in ("qteg", "ggfree", "gam", "lnorm", "llogis", "weib")}
    for _ in range(B):
        bs = {a: (lambda idx: (data[a][0][idx], data[a][1][idx]))(brng.integers(0, len(data[a][0]), len(data[a][0]))) for a in "AB"}
        kA, _ = A._km_rmst(*bs["A"], H); kB, _ = A._km_rmst(*bs["B"], H)
        if not (np.isfinite(kA) and np.isfinite(kB)):
            continue
        btr = truncate(bs, cfg["trunc"])
        for m in diffs:
            diffs[m].append(map_prediction(m, btr, H) - (kB - kA))
    out["bootstrap_pred_minus_km"] = {m: qs(v) for m, v in diffs.items()}
    out["bootstrap_B"] = B
    return out


# ============================================================ covariate-adjusted QTEG (colon)
def design(df):
    keep = np.isfinite(df["differ"]) & np.isfinite(df["nodes"])
    age = df["age"][keep]
    X = np.column_stack([(age - age.mean()) / 10, df["female"][keep], df["obstruct"][keep], df["perfor"][keep],
                         df["adhere"][keep], df["node4"][keep], (df["extent"][keep] == 4).astype(float),
                         (df["differ"][keep] == 3).astype(float), df["surg"][keep]])
    names = ["age10", "female", "obstruct", "perfor", "adhere", "node4", "extent4", "differ3", "surg"]
    return keep, X, names


def adjusted(df, cfg, trial, quick):
    """QTEG with log median_i = c0 + c1 Z_i + x_i' gamma, log alpha_i = a0 + a1 Z_i (gamma ~ N(0, 1));
    standardized (marginal) survival S_j(t) = mean_i S(t | Z = j, x_i).  Complete cases."""
    keep, X, names = design(df)
    t = df["time_months"][keep]; d = df["status"][keep].astype(int); Z = (df["arm"][keep] == "B").astype(float)
    base = M.ParamModel("qteg"); q = X.shape[1]
    from scipy.special import gammaincinv

    def lp(th):
        if np.any(np.abs(th) > 30):
            return -np.inf
        a = np.exp(th[2] + th[3] * Z); logM = th[0] + th[1] * Z + X @ th[4:]
        b = gammaincinv(a, 0.5) / np.exp(0.5 * logM)
        with np.errstate(all="ignore"):
            x = b * np.sqrt(t)
            lf = np.log(0.5) + a * np.log(b) - M.gammaln(a) + (0.5 * a - 1) * np.log(t) - x
            ls = M.log_gammaincc(a, x)
            v = np.sum(np.where(d == 1, lf, ls)) + base.log_prior(th[:4]) - 0.5 * np.sum(th[4:] ** 2)
        return v if np.isfinite(v) else -np.inf
    chains = []
    for c in range(2 if quick else 4):
        rng = rng_for(trial, 40, "qteg", c)
        st = np.r_[np.log(np.median(t)), 0, np.log(2), 0, np.zeros(q)]
        dr, info = S.sample(lp, [st + rng.normal(0, 0.1, 4 + q), st], rng, n_keep=1000 if quick else 5000, n_burn=500)
        chains.append(dr)
    ch = np.array(chains); th = ch.reshape(-1, ch.shape[2]); th = th[np.linspace(0, len(th) - 1, 800).astype(int)]
    out = dict(n_complete=int(keep.sum()), gamma={n: qs(np.exp(th[:, 4 + j])) for j, n in enumerate(names)},
               median_ratio=qs(np.exp(th[:, 1])), diag=rhat_ess(ch[:, :, :4]))
    grid = np.linspace(0, cfg["tmax"], int(cfg["tmax"]) + 1); curves = {}
    from scipy.special import gammaincinv as gi
    for z, arm in ((0.0, "A"), (1.0, "B")):
        Sarm = np.empty((len(th), len(grid)))
        for c0 in range(0, len(th), 50):                          # chunks of draws (memory)
            T = th[c0:c0 + 50]
            a = np.exp(T[:, 2] + T[:, 3] * z)[:, None, None]
            logM = T[:, 0:1] + T[:, 1:2] * z + T[:, 4:] @ X.T
            b = (gi(a[:, :, 0], 0.5) / np.exp(0.5 * logM))[:, :, None]
            Sarm[c0:c0 + 50] = np.mean(gammaincc(a, b * np.sqrt(grid)[None, None, :]), axis=1)
        curves[arm] = Sarm
    for tau in cfg["taus"]:
        k = grid <= tau + 1e-9
        out[f"drmst_{tau:g}"] = qs(_trapz(curves["B"][:, k] - curves["A"][:, k], grid[k], axis=1))
    bcox, V = cox(t, d, np.column_stack([Z, X])); se = np.sqrt(V[0, 0])
    out["cox_adj_hr"] = [float(np.exp(bcox[0])), float(np.exp(bcox[0] - 1.96 * se)), float(np.exp(bcox[0] + 1.96 * se))]
    q3 = lambda Y: np.quantile(Y, [0.025, 0.5, 0.975], axis=0)
    return out, dict(grid=grid, SA=q3(curves["A"]), SB=q3(curves["B"]))


# ============================================================ main
def run(trial, quick=False, outdir="realdata"):
    t0 = time.time(); cfg, df, data = load(trial)
    nch, ndraw, nburn = (2, 1000, 300) if quick else (4, 5000, 500)
    print(f"== {cfg['name']}", flush=True)
    R = dict(trial=trial, name=cfg["name"], arms=cfg["arms"], tau=cfg["tau"], protocol=C.PROTOCOL_VERSION,
             quick=quick, standard=standard(data, cfg), models={}, pi_Q=PRIOR_PI_Q)
    grid = np.linspace(0, cfg["tmax"], int(cfg["tmax"] * 4) + 1); gridp = np.linspace(0, cfg["tmax"], 241)
    curves, lls, fits = {}, {}, {}
    q3 = lambda Y: np.quantile(Y, [0.025, 0.5, 0.975], axis=0)
    for name in MODELS:
        model, ch, info = fit_model(name, data, trial, nch=nch, ndraw=ndraw, nburn=nburn)
        if ch is None:
            R["models"][name] = dict(failed=True); print(f"   {name}: FAILED", flush=True); continue
        th = ch.reshape(-1, ch.shape[2]); fits[name] = (model, ch, th)
        summ, nat = model_summary(model, th, cfg, data)
        summ.update(info); summ["diag"] = rhat_ess(ch); R["models"][name] = summ
        sub = th[np.linspace(0, len(th) - 1, 2000).astype(int)]; natc = model.native(sub)
        SA = M.surv(model.fam, grid, natc["A"]); SB = M.surv(model.fam, grid, natc["B"])
        with np.errstate(all="ignore"):
            HR = np.exp(M.logh(model.fam, np.maximum(grid, 0.05), natc["B"]) - M.logh(model.fam, np.maximum(grid, 0.05), natc["A"]))
        dR = np.cumsum(np.c_[np.zeros(len(SA)), 0.5 * ((SB - SA)[:, 1:] + (SB - SA)[:, :-1]) * np.diff(grid)[None, :]], axis=1)
        with np.errstate(all="ignore"):
            hA = np.exp(M.logh(model.fam, np.maximum(grid, 0.05), natc["A"])); hB = np.exp(M.logh(model.fam, np.maximum(grid, 0.05), natc["B"]))
        curves[name] = dict(SA=q3(SA), SB=q3(SB), HR=q3(HR), dRMST=q3(dR), hA=q3(hA), hB=q3(hB))
        lls[name] = pointwise_ll(model, th[np.linspace(0, len(th) - 1, min(len(th), 8000)).astype(int)], data)
        mx = max(v["rhat"] for v in summ["diag"])
        dkey = "drmst_%g" % cfg["tau"]
        print(f"   {name:7s} acc {info['acc']:.2f} max R-hat {mx:.3f}  dRMST({cfg['tau']:g}) {summ[dkey]['mean']:.2f}", flush=True)
    # PE, RP, KM
    rng = rng_for(trial, 2)
    for nm, cuts in (("pe_q", A.pe_cuts_quartile(data)), ("pe_fix", C.PE_CUTS_FIXED)):
        pe, lam, cc = pe_trial(data, cfg, rng, cuts); pe["cuts"] = [float(x) for x in cc if np.isfinite(x)]; R["models"][nm] = pe
    try:
        rp, (rg, rSA, rSB), _ = rp_trial(data, cfg, rng); R["models"]["rp"] = rp
        curves["rp"] = dict(grid=rg, SA=q3(rSA), SB=q3(rSB))
    except Exception as e:
        R["models"]["rp"] = dict(failed=True, error=str(e)[:200])
    R["models"]["km"] = {f"drmst_{t:g}": dict(zip(("mean", "lo", "hi"), R["standard"][f"km_drmst_{t:g}"])) for t in cfg["taus"]}
    # model comparison: PSIS-LOO with exact refits, stacking, pairwise, 10-fold CV
    comp = {}; names = list(lls)
    for name in names:
        elpd_i, khat = psis_loo(lls[name]); bad = np.where(khat > 0.7)[0]
        for i in (bad[:3] if quick else bad):
            elpd_i[i] = exact_loo_refit(name, data, int(i), trial)
        comp[name] = dict(elpd=float(np.sum(elpd_i)), se=float(np.sqrt(len(elpd_i)) * np.std(elpd_i, ddof=1)),
                          k_gt07=int(len(bad)), k_max=float(np.nanmax(khat)), elpd_i=elpd_i)
    Lmat = np.column_stack([comp[n]["elpd_i"] for n in names]); w = stacking_weights(Lmat)
    for n, wi in zip(names, w):
        comp[n]["stacking"] = float(wi)
    if "qteg" in comp:
        for n in names:
            dd = comp["qteg"]["elpd_i"] - comp[n]["elpd_i"]
            comp[n]["qteg_minus"] = dict(d=float(dd.sum()), se=float(np.sqrt(len(dd)) * np.std(dd, ddof=1)))
    if not quick:
        cv = {n: kfold(n, data, trial) for n in names}
        for n in names:
            if cv[n] is not None:
                comp[n]["cv10"] = float(cv[n].sum())
                if cv.get("qteg") is not None:
                    dd = cv["qteg"] - cv[n]; comp[n]["cv10_qteg_minus"] = dict(d=float(dd.sum()), se=float(np.sqrt(len(dd)) * np.std(dd, ddof=1)))
    for n in names:
        comp[n].pop("elpd_i")
    R["model_comparison"] = comp
    print("   model comparison done", flush=True)
    # quadratic-restriction diagnostic (common free-power GG)
    if "ggfree" in R["models"]:
        g = R["models"]["ggfree"]; R["quadratic_diagnostic"] = dict(p=g.get("p"), D_Q=g.get("D_Q"), B_Q=g.get("B_Q"), pi_Q=PRIOR_PI_Q)
    # posterior predictive checks (QTEG, free-power GG, log-normal, log-logistic)
    R["ppc"] = {}; ppc_bands = {}
    for name in ("qteg", "ggfree", "lnorm", "llogis"):
        if name in fits:
            model, ch, th = fits[name]
            bands, es = ppc(model, th, data, rng_for(trial, 3, name), gridp, nrep=100 if quick else 500)
            R["ppc"][name] = es; ppc_bands[name] = bands
    # prior sensitivity (all parametric models: tight, rate-scale; geometry-matched for GG models)
    R["prior_sensitivity"] = {}
    for prior in ("tight", "v3", "geom"):
        for name in MODELS:
            if prior == "geom" and C.PARAM_METHODS[name][0] != "gg":
                continue
            model, ch, info = fit_model(name, data, trial, prior=prior, nch=2, ndraw=1000 if quick else 3000, nburn=300, purpose=50)
            if ch is None:
                continue
            th = ch.reshape(-1, ch.shape[2]); nat = model.native(th); tau = cfg["tau"]
            dt = M.rmst(model.fam, tau, nat["B"]) - M.rmst(model.fam, tau, nat["A"])
            R["prior_sensitivity"].setdefault({"v3": "rate_scale"}.get(prior, prior), {})[name] = dict(
                drmst_tau=qs(dt), p_benefit_tau=float(np.mean(dt > 0)),
                hr_late=qs(np.exp(M.logh(model.fam, 10 * cfg["tmax"], nat["B"]) - M.logh(model.fam, 10 * cfg["tmax"], nat["A"]))))
    print("   prior sensitivity done", flush=True)
    R["agreement_full_followup"] = agreement(data, cfg, trial, quick)
    print("   agreement with full follow-up done", flush=True)
    adj_curves = None
    if cfg.get("covariates"):
        R["adjusted"], adj_curves = adjusted(df, cfg, trial, quick)
        print("   covariate-adjusted QTEG done", flush=True)
    km = {}
    for arm, (tt, dd) in data.items():
        kt, kS, _ = A._km(tt, dd); km[arm] = (np.r_[0, kt], np.r_[1, kS])
    os.makedirs(outdir, exist_ok=True)
    arrs = dict(grid=grid, gridp=gridp, **{f"km_t_{a}": km[a][0] for a in "AB"}, **{f"km_S_{a}": km[a][1] for a in "AB"})
    for n, c in curves.items():
        for k, v in c.items():
            arrs[f"{n}__{k}"] = v
    for n, b in ppc_bands.items():
        for a in "AB":
            arrs[f"ppc_{n}_{a}"] = b[a]
    if adj_curves:
        for k, v in adj_curves.items():
            arrs[f"adj__{k}"] = v
    np.savez_compressed(os.path.join(outdir, f"curves_{trial}.npz"), **arrs)
    R["seconds"] = time.time() - t0
    json.dump(R, open(os.path.join(outdir, f"results_{trial}.json"), "w"), indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    print(f"   written {outdir}/results_{trial}.json ({R['seconds'] / 60:.1f} min)", flush=True)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", default="all"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "realdata"))
    a = ap.parse_args()
    for tr in (list(TRIALS) if a.trial == "all" else [a.trial]):
        run(tr, a.quick, a.out)
