"""Per-replicate analysis for protocol v5.2.1: Bayesian parametric models, piecewise exponential models,
Royston-Parmar, Kaplan-Meier and the log-rank / MaxCombo tests.  Every method writes prefixed columns into
one flat dict; failures are recorded, never dropped."""
import numpy as np
from scipy.stats import norm, multivariate_normal, skew
from scipy.optimize import minimize
import cfg52 as C
import models52 as M
import sampler52 as S

_trapz = getattr(np, "trapezoid", None) or np.trapz
FH_W = ((0, 0), (0, 1), (1, 1), (1, 0))      # (rho, gamma): log-rank first
HR_GRID_OBS = np.linspace(1.0, 18.0, 35)
HR_GRID_EXT = np.linspace(18.0, 60.0, 43)
NAN = float("nan")


# ===================================================================== shared summaries
def _ci(out, key, v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 20:
        out[key] = out[key + "_lo"] = out[key + "_hi"] = NAN; return
    out[key] = float(np.mean(v)); out[key + "_lo"], out[key + "_hi"] = map(float, np.quantile(v, [0.025, 0.975]))


def _probs(out, pre, d18, d6):
    m, s = np.mean(d18), np.std(d18, ddof=1)
    out[f"{pre}_pben"] = float(np.mean(d18 > 0))
    out[f"{pre}_pben_s"] = float(norm.cdf(m / s)) if s > 0 else float(m > 0)
    out[f"{pre}_lcben_s"] = float(norm.logcdf(-m / s)) if s > 0 else NAN      # log(1 - smooth prob): tail precision
    out[f"{pre}_skew18"] = float(skew(d18))
    m6, s6 = np.mean(d6), np.std(d6, ddof=1)
    for eps in C.HARM_MARGINS:
        tag = f"{int(round(eps * 100)):03d}"
        out[f"{pre}_pharm{tag}"] = float(np.mean(d6 < -eps))
        out[f"{pre}_pharm{tag}_s"] = float(norm.cdf((-eps - m6) / s6)) if s6 > 0 else float(m6 < -eps)


def ctx_windows(data):
    t = np.r_[data["A"][0], data["B"][0]]
    t_max = float(np.max(t))
    t_info = t_max
    for arm in "AB":
        ta = np.sort(data[arm][0]); n = len(ta)
        k = int(np.ceil(0.10 * n))                           # at risk >= 10%: t <= ta[n - k]
        t_info = min(t_info, float(ta[n - k]) if k >= 1 else t_max)
    return t_max, t_info


# ===================================================================== Bayesian parametric
def _derived(model, th, ctx):
    nat = model.native(th); fam = model.fam
    taus = [6.0, 12.0, 18.0] + ([ctx["L"], 60.0] if ctx["extrap"] else [])
    R = {(arm, tau): M.rmst(fam, tau, nat[arm]) for arm in "AB" for tau in taus}
    return nat, R


def fit_param(name, data, ctx, rngs, prior="main"):
    """Returns a dict of prefixed results for one parametric model."""
    model = M.ParamModel(name, prior)
    pre = name if prior == "main" else f"{name}_{prior}"
    out = {f"{pre}_fail": 1}
    prep = model.prepare(data)
    lpost = lambda th: model.log_post(th, data, prep)
    starts = [model.prior_centre(), model.data_start(data)]
    starts.append(starts[1] + rngs["sampler"].normal(0, 0.3, model.dim))
    restarted = 0
    dr, info = S.sample(lpost, starts, rngs["sampler"], prior_centre=model.prior_centre())
    ok = info["ok"] and dr is not None
    if ok:
        nat, R = _derived(model, dr, ctx); d18 = R[("B", 18.0)] - R[("A", 18.0)]
        ok = np.all(np.isfinite(d18)) and info["acc"] >= C.MIN_ACC and (S.ess_bulk(d18) or 0) >= C.MIN_ESS_D18
    if not ok:                                           # one restart, longer and more random-walk
        restarted = 1
        dr, info = S.sample(lpost, starts, rngs["restart"], n_keep=C.N_RESTART, p_rw=C.P_RW_RESTART,
                            prior_centre=model.prior_centre())
        ok = info["ok"] and dr is not None
        if ok:
            nat, R = _derived(model, dr, ctx); d18 = R[("B", 18.0)] - R[("A", 18.0)]
            ok = np.all(np.isfinite(d18)) and info["acc"] >= C.MIN_ACC and (S.ess_bulk(d18) or 0) >= C.MIN_ESS_D18
    out.update({f"{pre}_restart": restarted, f"{pre}_route_fb": int(info.get("route") == "fallback"),
                f"{pre}_nconv": info.get("n_conv", 0), f"{pre}_hessfloor": info.get("hess_floor", 0),
                f"{pre}_acc": info.get("acc", NAN), f"{pre}_acc_ind": info.get("acc_ind", NAN),
                f"{pre}_acc_rw": info.get("acc_rw", NAN)})
    if not ok:
        return out
    out[f"{pre}_fail"] = 0; out[f"{pre}_ndraws"] = len(dr)
    fam = model.fam
    d6 = R[("B", 6.0)] - R[("A", 6.0)]; d12 = R[("B", 12.0)] - R[("A", 12.0)]
    _ci(out, f"{pre}_d18", d18); _ci(out, f"{pre}_d6", d6)
    _ci(out, f"{pre}_w2", d12 - d6); _ci(out, f"{pre}_w3", d18 - d12)
    _ci(out, f"{pre}_dS12", M.surv(fam, 12.0, nat["B"]) - M.surv(fam, 12.0, nat["A"]))
    _probs(out, pre, d18, d6)
    for t in C.HR_TIMES:
        _ci(out, f"{pre}_lhr{int(t)}", M.logh(fam, t, nat["B"]) - M.logh(fam, t, nat["A"]))
    for u in (0.25, 0.5, 0.75):
        _ci(out, f"{pre}_lq{int(u * 100)}", np.log(M.quantile(fam, u, nat["B"]) / M.quantile(fam, u, nat["A"])))
    # integrated log-HR error (posterior-mean curve vs truth)
    if ctx.get("loghr_obs") is not None:
        k = np.linspace(0, len(dr) - 1, 1000).astype(int); sub = {a: {q: v[k] for q, v in nat[a].items()} for a in "AB"}
        lh = np.mean(M.logh(fam, HR_GRID_OBS, sub["B"]) - M.logh(fam, HR_GRID_OBS, sub["A"]), axis=0)
        out[f"{pre}_ihr_obs"] = float(_trapz((lh - ctx["loghr_obs"]) ** 2, HR_GRID_OBS) / (HR_GRID_OBS[-1] - HR_GRID_OBS[0]))
        if ctx["extrap"]:
            lh = np.mean(M.logh(fam, HR_GRID_EXT, sub["B"]) - M.logh(fam, HR_GRID_EXT, sub["A"]), axis=0)
            out[f"{pre}_ihr_ext"] = float(_trapz((lh - ctx["loghr_ext"]) ** 2, HR_GRID_EXT) / 42.0)
    if ctx["extrap"]:
        L = ctx["L"]; d60 = R[("B", 60.0)] - R[("A", 60.0)]; dL = R[("B", L)] - R[("A", L)]
        _ci(out, f"{pre}_d60", d60); _ci(out, f"{pre}_d60in", dL); _ci(out, f"{pre}_d60out", d60 - dL)
        _ci(out, f"{pre}_dS48", M.surv(fam, 48.0, nat["B"]) - M.surv(fam, 48.0, nat["A"]))
    # power and quadratic-restriction diagnostic
    if model.ptype in ("free", "centred", "arm"):
        lp = dr[:, 4]; p = np.exp(lp)
        out[f"{pre}_p"] = float(np.median(p)); out[f"{pre}_p_lo"], out[f"{pre}_p_hi"] = map(float, np.quantile(p, [0.025, 0.975]))
        out[f"{pre}_DQ"] = float(np.mean((p > 0.4) & (p < 0.6)))
        out[f"{pre}_ess_lp"] = S.ess_bulk(lp); out[f"{pre}_esst_lp"] = S.ess_tail(lp)
        if model.ptype == "arm":
            out[f"{pre}_dlogp"] = float(np.median(dr[:, 5]))
    # estimand-specific diagnostics
    for nm, v in (("d18", d18), ("d6", d6), ("rA18", R[("A", 18.0)]), ("rB18", R[("B", 18.0)]),
                  ("rA6", R[("A", 6.0)]), ("rB6", R[("B", 6.0)])):
        out[f"{pre}_ess_{nm}"] = S.ess_bulk(v); out[f"{pre}_esst_{nm}"] = S.ess_tail(v)
    lhr60 = M.logh(fam, 60.0, nat["B"]) - M.logh(fam, 60.0, nat["A"])
    out[f"{pre}_ess_lhr60"] = S.ess_bulk(lhr60); out[f"{pre}_esst_lhr60"] = S.ess_tail(lhr60)
    out[f"{pre}_ess_iben"] = S.ess_indicator(d18 > 0); out[f"{pre}_ess_iharm"] = S.ess_indicator(d6 < 0)
    if ctx["extrap"]:
        d60 = R[("B", 60.0)] - R[("A", 60.0)]
        out[f"{pre}_ess_d60"] = S.ess_bulk(d60); out[f"{pre}_esst_d60"] = S.ess_tail(d60)
    if ctx.get("peaks"):
        peak_summary(fam, nat, len(dr), pre, out, ctx)
    return out


def peak_summary(fam, nat, n, pre, out, ctx, full=False):
    k = np.arange(n) if full else np.linspace(0, n - 1, C.PEAK_DRAWS).astype(int)
    sub = {a: {q: v[k] for q, v in nat[a].items()} for a in "AB"}
    for wname, tw in (("", ctx["t_max"]), ("_info", ctx["t_info"])):
        g = np.geomspace(0.01, max(tw, 0.02), C.PEAK_GRID_N)
        res = {}
        for arm in "AB":
            with np.errstate(all="ignore"):
                lh = M.logh(fam, g, sub[arm])
            lh = np.where(np.isfinite(lh), lh, -np.inf)
            j = np.argmax(lh, axis=1); inter = (j > 0) & (j < len(g) - 1)
            res[arm] = (g[j], lh[np.arange(len(j)), j], inter)
        both = res["A"][2] & res["B"][2]
        out[f"{pre}_pkA{wname}"] = float(np.mean(res["A"][2])); out[f"{pre}_pkB{wname}"] = float(np.mean(res["B"][2]))
        out[f"{pre}_pkAB{wname}"] = float(np.mean(both))
        out[f"{pre}_pkAorB{wname}"] = float(np.mean(res["A"][2] | res["B"][2]))
        if wname == "":
            nv = int(both.sum()); out[f"{pre}_pk_nvalid"] = nv
            lrh = (res["B"][1] - res["A"][1])[both]; lrt = np.log(res["B"][0][both] / res["A"][0][both])
            essv = S.ess_bulk(lrh) if nv >= 20 else NAN
            out[f"{pre}_pk_ess"] = essv
            reportable = nv >= C.PEAK_MIN_VALID and np.isfinite(essv) and essv >= C.PEAK_MIN_ESS
            out[f"{pre}_pk_report"] = int(reportable)
            for nm, v in (("lrh", lrh), ("lrt", lrt)):
                if reportable:
                    _ci(out, f"{pre}_{nm}", v)
                else:
                    out[f"{pre}_{nm}"] = out[f"{pre}_{nm}_lo"] = out[f"{pre}_{nm}_hi"] = NAN


# ===================================================================== piecewise exponential
def _pe_rmst(lam, cuts, tau):
    """Closed-form RMST for piecewise-constant hazards lam (D, J) with cut points cuts."""
    D = lam.shape[0]; H = np.zeros(D); r = np.zeros(D)
    for j in range(lam.shape[1]):
        lo, hi = cuts[j], min(cuts[j + 1], tau)
        if hi <= lo:
            break
        l = lam[:, j]; w = hi - lo
        with np.errstate(divide="ignore", invalid="ignore"):
            seg = np.where(l > 1e-12, np.exp(-H) * (-np.expm1(-l * w)) / l, np.exp(-H) * w)
        r += seg; H += l * w
    return r


def _pe_S(lam, cuts, t):
    H = np.zeros(lam.shape[0])
    for j in range(lam.shape[1]):
        lo, hi = cuts[j], min(cuts[j + 1], t)
        if hi <= lo:
            break
        H += lam[:, j] * (hi - lo)
    return np.exp(-H)


def pe_cuts_quartile(data):
    t = np.r_[data["A"][0], data["B"][0]]; d = np.r_[data["A"][1], data["B"][1]]
    ev = np.sort(t[d == 1])
    if len(ev) < C.PE_N_INT:
        return [0.0, np.inf]
    q = np.unique(np.quantile(ev, np.linspace(0, 1, C.PE_N_INT + 1)[1:-1]))
    return [0.0] + [float(x) for x in q] + [np.inf]


def fit_pe(data, ctx, rng, cuts, pre):
    a0, b0 = C.PE_PRIOR; cuts = np.asarray(cuts, float); lam = {}
    for arm in "AB":
        t, d = data[arm]
        ev = np.array([np.sum((t > lo) & (t <= hi) & (d == 1)) for lo, hi in zip(cuts[:-1], cuts[1:])])
        ex = np.array([np.sum(np.clip(t, lo, hi) - lo) for lo, hi in zip(cuts[:-1], cuts[1:])])
        lam[arm] = rng.gamma(a0 + ev, 1 / (b0 + ex), size=(C.N_DRAWS, len(ev)))
    out = {f"{pre}_fail": 0}
    R = {(a, tau): _pe_rmst(lam[a], cuts, tau) for a in "AB"
         for tau in [6.0, 12.0, 18.0] + ([ctx["L"], 60.0] if ctx["extrap"] else [])}
    d18 = R[("B", 18.0)] - R[("A", 18.0)]; d6 = R[("B", 6.0)] - R[("A", 6.0)]; d12 = R[("B", 12.0)] - R[("A", 12.0)]
    _ci(out, f"{pre}_d18", d18); _ci(out, f"{pre}_d6", d6); _ci(out, f"{pre}_w2", d12 - d6); _ci(out, f"{pre}_w3", d18 - d12)
    _ci(out, f"{pre}_dS12", _pe_S(lam["B"], cuts, 12.0) - _pe_S(lam["A"], cuts, 12.0))
    _probs(out, pre, d18, d6)
    for t in C.HR_TIMES:
        j = np.searchsorted(cuts, t, side="right") - 1
        _ci(out, f"{pre}_lhr{int(t)}", np.log(lam["B"][:, j] / lam["A"][:, j]))
    if ctx["extrap"]:
        L = ctx["L"]; d60 = R[("B", 60.0)] - R[("A", 60.0)]; dL = R[("B", L)] - R[("A", L)]
        _ci(out, f"{pre}_d60", d60); _ci(out, f"{pre}_d60in", dL); _ci(out, f"{pre}_d60out", d60 - dL)
        _ci(out, f"{pre}_dS48", _pe_S(lam["B"], cuts, 48.0) - _pe_S(lam["A"], cuts, 48.0))
    out[f"{pre}_ncuts"] = len(cuts) - 1
    return out


# ===================================================================== Royston-Parmar
def _ns_basis(x, knots):
    kmin, kmax = knots[0], knots[-1]; B = [x]; dB = [np.ones_like(x)]
    for k in knots[1:-1]:
        lam = (kmax - k) / (kmax - kmin)
        c3 = lambda z: np.maximum(z, 0) ** 3; d3 = lambda z: 3 * np.maximum(z, 0) ** 2
        B.append(c3(x - k) - lam * c3(x - kmin) - (1 - lam) * c3(x - kmax))
        dB.append(d3(x - k) - lam * d3(x - kmin) - (1 - lam) * d3(x - kmax))
    return np.column_stack(B), np.column_stack(dB)


def _seg_ok(g, theta1, knots):
    """Exact check that s'(x) + theta1 > 0 on [k_min, k_max]: s' is quadratic on each knot interval, so its
    minimum is at an endpoint or at the vertex.  (The tails are linear in log t and checked separately.)"""
    ok = np.ones(g.shape[0], bool)
    for lo, hi in zip(knots[:-1], knots[1:]):
        xs = np.array([lo, 0.5 * (lo + hi), hi]); _, dB = _ns_basis(xs, knots)
        vals = g @ dB.T + theta1[:, None]
        c2 = (vals[:, 0] - 2 * vals[:, 1] + vals[:, 2]) / (2 * ((hi - lo) / 2) ** 2)
        c1 = (vals[:, 2] - vals[:, 0]) / (hi - lo)
        with np.errstate(divide="ignore", invalid="ignore"):
            xv = 0.5 * (lo + hi) - c1 / (2 * c2)
        xv = np.where((c2 > 0) & (xv > lo) & (xv < hi), xv, 0.5 * (lo + hi))
        _, dBv = _ns_basis(xv, knots)
        ok &= (np.sum(g * dBv, axis=1) + theta1 > 0) & (vals.min(axis=1) > 0)
    return ok


def fit_rp(data, ctx, rng, pre="rp"):
    out = {f"{pre}_fail": 1}
    t = np.r_[data["A"][0], data["B"][0]]; d = np.r_[data["A"][1], data["B"][1]]
    z = np.r_[np.zeros(len(data["A"][0])), np.ones(len(data["B"][0]))]
    lt = np.log(t); le = lt[d == 1]
    if len(le) < 6:
        return out
    knots = np.quantile(le, np.linspace(0, 1, C.RP_DF + 1)); knots[0], knots[-1] = le.min(), le.max()
    X, dX = _ns_basis(lt, knots); pg = X.shape[1]
    sc = np.r_[1.0, np.maximum(X.std(axis=0), 1e-8), 1.0, 1.0]     # column scaling for conditioning
    unscale = lambda ps: ps / sc

    def nll_raw(par):
        g0, g, d0, d1 = par[0], par[1:1 + pg], par[1 + pg], par[2 + pg]
        eta = g0 + X @ g + z * (d0 + d1 * lt); deta = dX @ g + z * d1
        if np.any(deta[d == 1] <= 0) or np.any(eta > 50):
            return 1e10
        return -(np.sum(d * (np.log(deta) - lt + eta)) - np.sum(np.exp(eta)))
    def nll(ps):
        with np.errstate(all="ignore"):
            return nll_raw(unscale(ps))

    x0 = np.zeros(pg + 3); x0[1] = 1.0; x0[0] = -np.mean(lt); x0 = x0 * sc
    try:
        r = minimize(nll, x0, method="BFGS", options=dict(maxiter=2000, gtol=1e-7))
        ps = r.x
        if not np.isfinite(r.fun) or r.fun >= 1e9:
            return out
        for _ in range(20):                                          # Newton polish
            Hm = S.num_hessian(nll, ps, h=1e-5)
            gr = np.array([(nll(ps + e) - nll(ps - e)) / 2e-6 for e in np.eye(len(ps)) * 1e-6])
            try:
                step = np.linalg.solve(Hm, gr)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)) or nll(ps - step) > nll(ps):
                break
            ps = ps - step
            if np.max(np.abs(step)) < 1e-9:
                break
        Hm = S.num_hessian(nll, ps, h=1e-5)
        cov_s = np.linalg.inv((Hm + Hm.T) / 2); cov_s = (cov_s + cov_s.T) / 2
        if np.any(np.linalg.eigvalsh(cov_s) <= 0) or not np.all(np.isfinite(cov_s)):
            return out
        par = unscale(ps); cov = cov_s / np.outer(sc, sc)
    except Exception:
        return out
    # draws with exact validity check; invalid draws replaced (at most 3 rounds)
    keep = []; n_bad = 0; n_tot = 0
    for _ in range(4):
        need = C.N_DRAWS - sum(len(k) for k in keep)
        if need <= 0:
            break
        dr = rng.multivariate_normal(par, cov, size=int(need * 1.2) + 10); n_tot += len(dr)
        ok = _seg_ok(dr[:, 1:1 + pg], np.zeros(len(dr)), knots) & _seg_ok(dr[:, 1:1 + pg], dr[:, 2 + pg], knots)
        ok &= (dr[:, 1] > 0) & (dr[:, 1] + dr[:, 2 + pg] > 0)                       # left-tail slopes
        _, dBr = _ns_basis(np.array([knots[-1] + 1.0]), knots)
        b_right = (dr[:, 1:1 + pg] @ dBr.T)[:, 0]
        ok &= (b_right > 0) & (b_right + dr[:, 2 + pg] > 0)                        # right-tail slopes
        n_bad += int((~ok).sum()); keep.append(dr[ok][:need])
    dr = np.vstack(keep)
    out[f"{pre}_reject"] = n_bad / max(n_tot, 1)
    if len(dr) < C.N_DRAWS // 2:
        return out
    gmax = 60.0 if ctx["extrap"] else 18.0
    grid = np.linspace(0.0, gmax, int(gmax / 0.05) + 1); lg = np.log(np.maximum(grid, 1e-8))
    Xg, _ = _ns_basis(lg, knots)

    def curves(P):
        eA = P[:, :1] + P[:, 1:1 + pg] @ Xg.T
        eB = eA + P[:, 1 + pg:2 + pg] + P[:, 2 + pg:3 + pg] * lg[None, :]
        SA, SB = np.exp(-np.exp(eA)), np.exp(-np.exp(eB)); SA[:, 0] = SB[:, 0] = 1.0
        return SA, SB

    def rm(Sx, tau):
        i = int(round(tau / 0.05)); return _trapz(Sx[:, : i + 1], grid[: i + 1], axis=1)
    SA, SB = curves(dr); SA0, SB0 = curves(par[None, :])
    for nm, tau in (("d18", 18.0), ("d6", 6.0)):
        draws = rm(SB, tau) - rm(SA, tau); est = float((rm(SB0, tau) - rm(SA0, tau))[0]); se = float(np.std(draws, ddof=1))
        out[f"{pre}_{nm}"] = est; out[f"{pre}_{nm}_se"] = se
        out[f"{pre}_{nm}_lo"], out[f"{pre}_{nm}_hi"] = est - 1.96 * se, est + 1.96 * se
    out[f"{pre}_z18"] = out[f"{pre}_d18"] / out[f"{pre}_d18_se"]
    out[f"{pre}_zh"] = -out[f"{pre}_d6"] / out[f"{pre}_d6_se"]
    i12 = int(round(12 / 0.05))
    v = SB[:, i12] - SA[:, i12]; e = float(SB0[0, i12] - SA0[0, i12]); se = float(np.std(v, ddof=1))
    out[f"{pre}_dS12"], out[f"{pre}_dS12_lo"], out[f"{pre}_dS12_hi"] = e, e - 1.96 * se, e + 1.96 * se
    ht = np.log(np.array(C.HR_TIMES)); Xh, dXh = _ns_basis(ht, knots)
    for P, tag in ((dr, "d"), (par[None, :], "m")):
        dA = P[:, 1:1 + pg] @ dXh.T; dB = dA + P[:, 2 + pg:3 + pg]
        lHR = np.log(dB / dA) + P[:, 1 + pg:2 + pg] + P[:, 2 + pg:3 + pg] * ht[None, :]
        if tag == "d":
            lHRd = lHR
        else:
            lHRm = lHR[0]
    for j, t in enumerate(C.HR_TIMES):
        se = float(np.std(lHRd[:, j], ddof=1))
        out[f"{pre}_lhr{int(t)}"] = float(lHRm[j]); out[f"{pre}_lhr{int(t)}_lo"] = float(lHRm[j] - 1.96 * se)
        out[f"{pre}_lhr{int(t)}_hi"] = float(lHRm[j] + 1.96 * se)
    if ctx["extrap"]:
        L = ctx["L"]
        for nm, f in (("d60", lambda A, B: rm(B, 60.0) - rm(A, 60.0)), ("d60in", lambda A, B: rm(B, L) - rm(A, L)),
                      ("d60out", lambda A, B: (rm(B, 60.0) - rm(A, 60.0)) - (rm(B, L) - rm(A, L))),
                      ("dS48", lambda A, B: B[:, int(round(48 / 0.05))] - A[:, int(round(48 / 0.05))])):
            v = f(SA, SB); e = float(f(SA0, SB0)[0]); se = float(np.std(v, ddof=1))
            out[f"{pre}_{nm}"], out[f"{pre}_{nm}_lo"], out[f"{pre}_{nm}_hi"] = e, e - 1.96 * se, e + 1.96 * se
    out[f"{pre}_fail"] = 0
    return out


# ===================================================================== Kaplan-Meier
def _km(t, d):
    ut = np.unique(t[d == 1]); S_ = 1.0; tt, Ss, dn = [], [], []
    for u in ut:
        n_ = np.sum(t >= u); dd = np.sum((t == u) & (d == 1))
        S_ *= 1 - dd / n_; tt.append(u); Ss.append(S_); dn.append((dd, n_))
    return np.array(tt), np.array(Ss), dn


def _km_rmst(t, d, tau):
    if np.max(t) < tau:
        return NAN, NAN
    tt, S_, dn = _km(t, d); keep = tt <= tau; tt, S_ = tt[keep], S_[keep]; dn = [x for x, k in zip(dn, keep) if k]
    knots = np.r_[0, tt, tau]; Sv = np.r_[1.0, S_]; w = np.diff(knots)
    area = float(np.sum(Sv * w))
    tail = np.array([np.sum(Sv[i + 1:] * w[i + 1:]) for i in range(len(tt))])
    var = float(np.sum([tail[i] ** 2 * dd / (nn * (nn - dd)) for i, (dd, nn) in enumerate(dn) if nn > dd]))
    return area, var


def _km_S(t, d, x):
    tt, S_, dn = _km(t, d); k = tt <= x
    s = float(S_[k][-1]) if k.any() else 1.0
    gw = np.sum([dd / (nn * (nn - dd)) for (dd, nn), u in zip(dn, tt) if u <= x and nn > dd])
    return s, s ** 2 * gw


def fit_km(data, ctx, pre="km"):
    (tA, dA), (tB, dB) = data["A"], data["B"]; out = {f"{pre}_fail": 0}
    for nm, tau in (("d18", C.TAU), ("d6", C.TAU_E)):
        aA, vA = _km_rmst(tA, dA, tau); aB, vB = _km_rmst(tB, dB, tau)
        diff, se = aB - aA, np.sqrt(vA + vB)
        out[f"{pre}_{nm}"] = diff; out[f"{pre}_{nm}_se"] = se
        out[f"{pre}_{nm}_lo"], out[f"{pre}_{nm}_hi"] = diff - 1.96 * se, diff + 1.96 * se
    out[f"{pre}_z18"] = out[f"{pre}_d18"] / out[f"{pre}_d18_se"] if out[f"{pre}_d18_se"] > 0 else NAN
    out[f"{pre}_zh"] = -out[f"{pre}_d6"] / out[f"{pre}_d6_se"] if out[f"{pre}_d6_se"] > 0 else NAN
    if not np.isfinite(out[f"{pre}_d18"]):
        out[f"{pre}_fail"] = 1
    sA, vA = _km_S(tA, dA, C.LANDMARK); sB, vB = _km_S(tB, dB, C.LANDMARK); se = np.sqrt(vA + vB)
    out[f"{pre}_dS12"] = sB - sA; out[f"{pre}_dS12_lo"] = sB - sA - 1.96 * se; out[f"{pre}_dS12_hi"] = sB - sA + 1.96 * se
    return out


# ===================================================================== log-rank and MaxCombo
def fh_z_batch(t, d, G):
    """Fleming-Harrington Z statistics for group matrices G (B, N); returns Z (B, 4) and correlation of the
    first row (for the asymptotic MaxCombo p-value)."""
    u = np.unique(t[d == 1])
    R = (t[None, :] >= u[:, None]).astype(float); E = ((t[None, :] == u[:, None]) & (d[None, :] == 1)).astype(float)
    n = R.sum(1); dd = E.sum(1)
    S_ = np.cumprod(1 - dd / n); Sm = np.r_[1.0, S_[:-1]]
    W = np.array([Sm ** r * (1 - Sm) ** q for r, q in FH_W])                  # (4, J)
    n1 = G @ R.T; d1 = G @ E.T                                                 # (B, J)
    e1 = dd * n1 / n; v = dd * (n1 / n) * (1 - n1 / n) * (n - dd) / np.maximum(n - 1, 1)
    U = (d1 - e1) @ W.T                                                        # (B, 4)
    V = np.einsum("bj,wj,vj->bwv", v, W, W)
    sd = np.sqrt(np.clip(np.einsum("bww->bw", V), 1e-300, None))
    return U / sd, V[0] / np.outer(sd[0], sd[0])


def fit_tests(data, rng):
    tA, dA = data["A"]; tB, dB = data["B"]
    t = np.r_[tA, tB]; d = np.r_[dA, dB]; g = np.r_[np.zeros(len(tA)), np.ones(len(tB))]
    Z, Rc = fh_z_batch(t, d, g[None, :]); Z = Z[0]; zmin = np.min(Z)
    out = {"tests_z_lr": float(Z[0]), "tests_p_lr": float(norm.cdf(Z[0]))}
    Rc = (Rc + Rc.T) / 2 + 1e-8 * np.eye(4)
    out["tests_p_mc"] = float(1 - multivariate_normal(mean=np.zeros(4), cov=Rc, allow_singular=True, maxpts=50000, abseps=1e-6, releps=1e-4).cdf(-np.full(4, zmin)))
    out["tests_perm"] = 0
    if min(len(tA), len(tB)) <= C.PERM_N:
        Gp = np.array([rng.permutation(g) for _ in range(C.PERM_B)])
        Zp, _ = fh_z_batch(t, d, Gp)
        out["tests_p_lr"] = (np.sum(Zp[:, 0] <= Z[0]) + 1) / (C.PERM_B + 1)
        out["tests_p_mc"] = (np.sum(Zp.min(axis=1) <= zmin) + 1) / (C.PERM_B + 1)
        out["tests_perm"] = 1
    return out
