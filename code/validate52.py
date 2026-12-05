"""Tail-probability validation and choice of the primary probability scale (protocol steps 7-8).

    python validate52.py plan      [results_dir]          select ~1,500 datasets -> validation/plan.json
    python validate52.py run K NCHUNK [results_dir]       refit the datasets with id % NCHUNK == K
    python validate52.py summarise [--record]             tables; with --record writes primary_scale.json

Reads no estimate and no true value: only stored posterior probabilities, the calibration thresholds and
execution diagnostics.  Comparative performance stays locked until primary_scale.json exists.

Strata (about 300 datasets each): small (n = 15 or 30 per arm), nulls (N3, N4, U0, U13), tight (tight-prior
sensitivity fits), extreme (benefit probability > 0.999 on either scale), near (within 0.002 of a calibrated
threshold on either scale).  For every dataset, every Bayesian model fitted in its cell is refitted:
  * reproduction: the original 4,000-draw fit is rerun from its own sampler stream and must match the
    stored probability exactly; the regenerated data must match the stored event counts;
  * long chains: 4 chains x 25,000 draws (draws of Delta_18 and Delta_6 stored);
  * reference: Pr(Delta_18 <= 0 | data) by self-normalised importance sampling from
    q = 0.5 q1 + 0.5 q2 (q1 = Laplace multivariate t, 5 df, scale x1.3; q2 = q1 recentred at the point of
    {Delta_18 <= 0} nearest the mode in the Laplace metric), 20,000 draws doubled up to 320,000 until the
    relative MCSE <= 10% or the absolute MCSE <= 1e-5; Pareto k-hat <= 0.7; agreement with the long chains
    within 3 combined SEs.  Pr(Delta_6 < 0), Pr(Delta_6 < -0.25) and Pr(Delta_6 < -0.5) use the same draws.
  * Piecewise-exponential models have an exact conjugate posterior, so their reference is direct simulation
    from it (q = posterior; all weights equal), doubled from 20,000 up to 5,120,000 under the same MCSE rule.
"""
import json, os, sys, time
from collections import defaultdict
import numpy as np
from scipy.stats import norm, rankdata
from scipy.special import gammaln, log_ndtr, logsumexp
import cfg52 as C
import models52 as M
import sampler52 as S
import analysis52 as A
import seeds52 as R
import run52

HERE = os.path.dirname(os.path.abspath(__file__))
VDIR = os.path.join(HERE, "validation")
PER_STRATUM = int(os.environ.get("QTEG_VAL_PER_STRATUM", 300))
LC_CHAINS, LC_DRAWS = 4, int(os.environ.get("QTEG_VAL_LC_DRAWS", 25_000))
IS_START, IS_MAX, PE_MAX = 20_000, 320_000, 5_120_000
REL_SE, ABS_SE, KHAT_MAX = 0.10, 1e-5, 0.70
STORE_DRAWS = os.environ.get("QTEG_VAL_DRAWS", "1") == "1"
STRATA = ("nulls", "tight", "small", "near", "extreme")
HARM_TAGS = ("000", "025", "050")
NAN = float("nan")


# ===================================================================== streams
def val_streams(cell, rep, m, prior, n):
    """n independent validation streams for one (dataset, model): chains first, then importance sampling."""
    sub = cell.get("sub", "sens")
    key = (C.SUBSTUDY_ID[sub], C.SCENARIO_ID[cell["scen"]], int(cell["nA"]), int(cell["nB"]), int(cell["setting"]),
           int(rep), C.PURPOSE_ID["validation"], C.METHOD_ID[m], C.PRIOR_ID[prior])
    ss = np.random.SeedSequence(entropy=R.master_entropy(), spawn_key=key)
    return [np.random.Generator(np.random.PCG64(s)) for s in ss.spawn(n)]


# ===================================================================== batched log posteriors
def param_lpost_batch(model, TH, prep):
    """Log posterior for a matrix of parameter vectors (S, d); same formulas as ParamModel.loglik."""
    TH = np.atleast_2d(np.asarray(TH, float)); out = np.full(TH.shape[0], -np.inf)
    good = ~np.any(np.abs(TH) > 30, axis=1)
    if not good.any():
        return out
    T_ = TH[good]
    with np.errstate(all="ignore"):
        nat = model.native(T_); v = np.zeros(T_.shape[0])
        for arm in "AB":
            q, par = prep[arm], nat[arm]
            if model.fam in ("gg", "weib"):
                a, p, b = (np.broadcast_to(par[k], v.shape).astype(float) for k in ("a", "p", "b"))
                stp = q["stp"] if "stp" in q else np.exp(p[:, None] * q["lte"][None, :]).sum(1)
                v += q["n_ev"] * (np.log(p) + a * np.log(b) - gammaln(a)) + (a * p - 1) * q["slt"] - b * stp
                if len(q["tc"]):
                    x = b[:, None] * np.exp(p[:, None] * q["ltc"][None, :])
                    v += (-x).sum(1) if model.fam == "weib" else M.log_gammaincc(a[:, None], x).sum(1)
            elif model.fam == "lnorm":
                mu, s_ = par["mu"], par["s"]; n = q["n_ev"]
                v += (-q["slt"] - n * np.log(s_) - 0.5 * n * M.LOG2PI
                      - 0.5 * (q["slt2"] - 2 * mu * q["slt"] + n * mu * mu) / (s_ * s_))
                if len(q["tc"]):
                    v += log_ndtr(-(q["ltc"][None, :] - mu[:, None]) / s_[:, None]).sum(1)
            elif model.fam == "llogis":
                k, ll = par["k"], np.log(par["lam"])
                u = k[:, None] * (q["lte"][None, :] - ll[:, None])
                v += q["n_ev"] * np.log(k) - q["slt"] + (u - 2 * np.logaddexp(0, u)).sum(1)
                if len(q["tc"]):
                    v += -np.logaddexp(0, k[:, None] * (q["ltc"][None, :] - ll[:, None])).sum(1)
        v = v + model.log_prior(T_.T)
    out[good] = np.where(np.isfinite(v), v, -np.inf)
    return out


class ParamTarget:
    """Unconstrained parameter vector of a parametric model; Delta_tau = RMST_B - RMST_A."""
    def __init__(self, name, prior, data):
        self.model = M.ParamModel(name, prior); self.data = data; self.prep = self.model.prepare(data)
        self.dim = self.model.dim; self.exact = False

    def lpost(self, th):
        return self.model.log_post(th, self.data, self.prep)

    def lpost_batch(self, TH):
        return np.concatenate([param_lpost_batch(self.model, TH[i:i + 20_000], self.prep)
                               for i in range(0, len(TH), 20_000)]) if len(TH) else np.empty(0)

    def delta(self, TH, tau):
        TH = np.atleast_2d(TH); out = np.empty(len(TH))
        for i in range(0, len(TH), 50_000):
            with np.errstate(all="ignore"):
                nat = self.model.native(TH[i:i + 50_000])
                out[i:i + 50_000] = M.rmst(self.model.fam, tau, nat["B"]) - M.rmst(self.model.fam, tau, nat["A"])
        return out

    def starts(self, rng):
        s = [self.model.prior_centre(), self.model.data_start(self.data)]
        return s + [s[1] + rng.normal(0, 0.3, self.dim)]

    def chain(self, rng, n):
        dr, info = S.sample(self.lpost, self.starts(rng), rng, n_keep=n, n_burn=C.N_BURN,
                            prior_centre=self.model.prior_centre())
        return dr, info


class PETarget:
    """theta = log hazards (arm A intervals, then arm B); exact independent gamma posteriors."""
    def __init__(self, cuts, data):
        self.cuts = np.asarray(cuts, float); a0, b0 = C.PE_PRIOR; self.K = len(self.cuts) - 1
        sh, rt = [], []
        for arm in "AB":
            t, d = data[arm]
            for lo, hi in zip(self.cuts[:-1], self.cuts[1:]):
                sh.append(a0 + np.sum((t > lo) & (t <= hi) & (d == 1))); rt.append(b0 + np.sum(np.clip(t, lo, hi) - lo))
        self.a, self.b = np.array(sh, float), np.array(rt, float); self.dim = 2 * self.K; self.exact = True

    def lpost_batch(self, TH):
        return (self.a * TH - self.b * np.exp(TH)).sum(1)

    def lpost(self, th):
        return float(self.lpost_batch(np.atleast_2d(th))[0])

    def delta(self, TH, tau):
        lam = np.exp(np.atleast_2d(TH))
        return A._pe_rmst(lam[:, self.K:], self.cuts, tau) - A._pe_rmst(lam[:, :self.K], self.cuts, tau)

    def exact_draws(self, rng, n):
        return np.log(rng.gamma(self.a, 1 / self.b, size=(n, self.dim)))


# ===================================================================== importance-sampling reference
def _mvt_logpdf_batch(X, mu, Linv, logdet, nu):
    d = len(mu); Z = (X - mu) @ Linv.T; q = np.einsum("ij,ij->i", Z, Z)
    return (gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi) - logdet
            - (nu + d) / 2 * np.log1p(q / nu))


def _mvt_draw(rng, n, mu, L, nu):
    g = rng.chisquare(nu, size=n) / nu
    return mu + (rng.standard_normal((n, len(mu))) @ L.T) / np.sqrt(g)[:, None]


def design_point(tg, mode, cov):
    """Point of {Delta_18 <= 0} nearest the mode in the Laplace metric (Hasofer-Lind / Rackwitz-Fiessler
    iteration, i.e. SQP for min (x-mode)' H (x-mode) subject to Delta_18(x) = 0)."""
    g = lambda x: float(tg.delta(x[None, :], C.TAU)[0])
    if not np.isfinite(g(mode)) or g(mode) <= 0:
        return mode.copy(), 0
    x = mode.copy()
    for it in range(50):
        gx = g(x); h = 1e-5 * np.maximum(1, np.abs(x))
        grad = np.array([(g(x + e) - g(x - e)) / (2 * h[i]) for i, e in enumerate(np.diag(h))])
        Sg = cov @ grad; den = grad @ Sg
        if not np.isfinite(den) or den <= 0:
            break
        lam = (gx + grad @ (mode - x)) / den
        xn = mode - lam * Sg
        step = 1.0
        while step > 1e-3 and not np.isfinite(g(x + step * (xn - x))):
            step /= 2
        xn = x + step * (xn - x)
        if np.max(np.abs(xn - x)) < 1e-9 * (1 + np.max(np.abs(x))):
            x = xn; break
        x = xn
    ok = np.isfinite(g(x)) and abs(g(x)) < 1e-6 * max(1.0, abs(g(mode)))
    return x, int(ok)


def khat(lw):
    """Pareto k-hat of importance weights (tail of size min(0.2 S, 3 sqrt S); Zhang-Stephens fit as in PSIS)."""
    from realdata52 import _gpd_fit
    lw = lw[np.isfinite(lw)]; Sn = len(lw)
    if Sn < 100:
        return NAN
    Mt = int(np.ceil(min(0.2 * Sn, 3 * np.sqrt(Sn))))
    lw = lw - lw.max(); o = np.sort(lw); cutoff = o[-Mt - 1]
    x = np.exp(o[-Mt:]) - np.exp(cutoff)
    if x[-1] <= 0:
        return NAN
    return _gpd_fit(x)[0]


def _snis(lw, ind):
    w = np.exp(lw - lw.max()); sw = w.sum()
    p = float((w * ind).sum() / sw)
    se = float(np.sqrt(np.sum(w * w * (ind - p) ** 2)) / sw)
    tw = w[ind > 0]; tess = float(tw.sum() ** 2 / np.sum(tw * tw)) if len(tw) else 0.0
    return p, se, tess


def _precise(p, se):
    return (p > 0 and se / p <= REL_SE) or (se <= ABS_SE and p > 0)


def reference(tg, rng):
    """Benefit-tail and early-harm references with their diagnostics."""
    res = dict(ok_mode=1)
    if tg.exact:
        mode = np.log(np.maximum(tg.a, 1e-12) / tg.b); xs = np.empty((0, tg.dim)); n = IS_START
        while True:
            xs = np.vstack([xs, tg.exact_draws(rng, n - len(xs))])
            d18 = tg.delta(xs, C.TAU); ind = (d18 <= 0).astype(float)
            p = float(ind.mean()); se = float(np.sqrt(p * (1 - p) / len(ind)))
            if _precise(p, se) or len(xs) >= PE_MAX:
                break
            n *= 2
        lw = np.zeros(len(xs)); res.update(khat=0.0, dp_ok=1, n_is=len(xs))
    else:
        mode, _ = S.find_mode(tg.lpost, tg.starts(rng))
        cov = S.laplace_cov(tg.lpost, mode)[0] if mode is not None else None
        if mode is None or cov is None:
            return dict(ok_mode=0)
        Sg = cov * C.T_INFL ** 2; L = np.linalg.cholesky(Sg); Linv = np.linalg.inv(L)
        logdet = float(np.sum(np.log(np.diag(L))))
        mu2, dp_ok = design_point(tg, mode, cov)
        xs = np.empty((0, tg.dim)); lw = np.empty(0); n = IS_START
        while True:
            k = (n - len(xs)) // 2
            new = np.vstack([_mvt_draw(rng, k, mode, L, C.T_NU), _mvt_draw(rng, n - len(xs) - k, mu2, L, C.T_NU)])
            lq = np.logaddexp(np.log(0.5) + _mvt_logpdf_batch(new, mode, Linv, logdet, C.T_NU),
                              np.log(0.5) + _mvt_logpdf_batch(new, mu2, Linv, logdet, C.T_NU))
            xs = np.vstack([xs, new]); lw = np.r_[lw, tg.lpost_batch(new) - lq]
            d18 = tg.delta(xs, C.TAU); bad = ~np.isfinite(d18)
            lwu = np.where(bad, -np.inf, lw); ind = (np.nan_to_num(d18, nan=1.0) <= 0).astype(float)
            p, se, _ = _snis(lwu, ind)
            if _precise(p, se) or len(xs) >= IS_MAX:
                break
            n *= 2
        lw = lwu; res.update(khat=float(khat(lw)), dp_ok=dp_ok, n_is=len(xs), n_nonfinite=int(bad.sum()),
                             dp_dist=float(np.sqrt((mu2 - mode) @ np.linalg.solve(cov, mu2 - mode))))
    d6 = tg.delta(xs, C.TAU_E)
    for nm, ind in (("ben", (np.nan_to_num(d18, nan=1.0) <= 0)),
                    *((f"harm{t}", (np.nan_to_num(d6, nan=1.0) < -e)) for t, e in zip(HARM_TAGS, C.HARM_MARGINS))):
        p, se, tess = _snis(lw, ind.astype(float))
        res[f"{nm}_p"], res[f"{nm}_se"], res[f"{nm}_tess"], res[f"{nm}_precise"] = p, se, tess, int(_precise(p, se))
    return res


# ===================================================================== long chains
def split_rhat(chains):
    x = np.concatenate([np.split(c[: len(c) // 2 * 2], 2) for c in chains])
    z = norm.ppf((rankdata(x.ravel()).reshape(x.shape) - 0.375) / (x.size + 0.25))
    n = z.shape[1]; W = z.var(axis=1, ddof=1).mean(); Bv = n * z.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + Bv / n) / W)) if W > 0 else NAN


def long_chains(tg, rngs):
    d18s, d6s, info = [], [], dict(lc_ok=1, lc_fallback=0, lc_acc=[])
    for rng in rngs:
        if tg.exact:
            dr = tg.exact_draws(rng, LC_DRAWS)
        else:
            dr, inf = tg.chain(rng, LC_DRAWS)
            if dr is None:
                info["lc_ok"] = 0; return info, None, None
            info["lc_fallback"] += int(inf.get("route") == "fallback"); info["lc_acc"].append(float(inf.get("acc", NAN)))
        d18s.append(tg.delta(dr, C.TAU)); d6s.append(tg.delta(dr, C.TAU_E))
    D18, D6 = np.concatenate(d18s), np.concatenate(d6s)
    if not (np.all(np.isfinite(D18)) and np.all(np.isfinite(D6))):
        info["lc_ok"] = 0; return info, None, None
    info["lc_rhat_d18"] = split_rhat(d18s) if not tg.exact else 1.0
    ess_bulk = float(np.nansum([S.ess_bulk(x) for x in d18s])) if not tg.exact else float(len(D18))
    info["lc_ess_d18"] = ess_bulk
    for nm, chains in (("ben", [x <= 0 for x in d18s]),
                       *((f"harm{t}", [x < -e for x in d6s]) for t, e in zip(HARM_TAGS, C.HARM_MARGINS))):
        p = float(np.mean(np.concatenate(chains)))
        if tg.exact:
            ess = float(len(D18))
        else:
            e = [S.ess_indicator(c) for c in chains]
            ess = float(np.nansum(e)) if np.any(np.isfinite(e)) else ess_bulk
        info[f"{nm}_lc_p"], info[f"{nm}_lc_ess"] = p, ess
    info["lc_acc"] = float(np.nanmean(info["lc_acc"])) if info["lc_acc"] else NAN
    return info, D18, D6


# ===================================================================== plan (dataset selection)
def plan(res_dir):
    import agg52 as G
    G.RES = res_dir
    os.makedirs(VDIR, exist_ok=True)
    print("calibrating thresholds from the calibration replicates ...", flush=True)
    rows, TH = G.calibrate()
    json.dump({"|".join(map(str, k)): v for k, v in TH.items()}, open(os.path.join(VDIR, "thresholds.json"), "w"), indent=0)
    rng = R.rng_for("main", "N1", 0, 0, 0, 0, "validation")
    pools = {s: [] for s in STRATA}                    # (key, group, ci, rep, trigger)

    def offer(s, group, ci, reps, trig):
        if len(reps) == 0:
            return
        keys = rng.uniform(size=len(reps))
        pools[s].extend(zip(keys.tolist(), [group] * len(reps), [ci] * len(reps), reps.tolist(), trig))
        if len(pools[s]) > 20 * PER_STRATUM:
            pools[s] = sorted(pools[s])[: 4 * PER_STRATUM]

    man = G.manifest()
    for group, cl in (("main", man["cells_main"]), ("sens", man["cells_sens"])):
        for ci, c in enumerate(cl):
            if c.get("extrap") or (group == "sens" and c["prior"] != "tight"):
                continue
            D = G.load_cell(group, ci, cache=False)
            if D is None:
                continue
            reps = D["rep"].astype(int)
            if group == "sens":
                offer("tight", group, ci, reps, ["qteg_tight"] * len(reps)); continue
            if c["scen"] in ("N3", "N4", "U0") and c["sub"] == "null_eval" or c["sub"] == "u13":
                offer("nulls", group, ci, reps, [""] * len(reps))
            if c["nA"] == c["nB"] and c["nA"] in (15, 30):
                offer("small", group, ci, reps, [""] * len(reps))
            for m in G.BAYES:
                if f"{m}_pben" not in D:
                    continue
                ok = G.ok_mask(D, m); p, ps = D[f"{m}_pben"], D[f"{m}_pben_s"]
                ext = ok & ((p > 0.999) | (ps > 0.999))
                offer("extreme", group, ci, reps[ext], [m] * int(ext.sum()))
                th = TH.get((m, c["nA"], c["nB"], c["setting"]))
                if th:
                    near = ok & ((np.abs(p - th["gamma_draw"]) <= 0.002) | (np.abs(ps - th["gamma_smooth"]) <= 0.002))
                    offer("near", group, ci, reps[near], [m] * int(near.sum()))
        print(f"  scanned {group} cells", flush=True)
    chosen, seen = [], set()
    for s in STRATA:
        k = 0
        for key, group, ci, rep, trig in sorted(pools[s]):
            if (group, ci, rep) in seen:
                continue
            seen.add((group, ci, rep)); chosen.append(dict(stratum=s, group=group, cell=ci, rep=rep, trigger=trig)); k += 1
            if k >= PER_STRATUM:
                break
        print(f"  stratum {s}: {k} datasets (pool {len(pools[s])})")
    order = rng.permutation(len(chosen))
    plan_ = [dict(id=i, **chosen[j]) for i, j in enumerate(order)]
    json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), per_stratum=PER_STRATUM, datasets=plan_),
              open(os.path.join(VDIR, "plan.json"), "w"), indent=0)
    print(f"plan: {len(plan_)} datasets -> {os.path.join(VDIR, 'plan.json')}")


# ===================================================================== run (one array task)
def _stored_row(res_dir, group, ci, rep):
    import agg52 as G
    G.RES = res_dir
    D = G.load_cell(group, ci, cache=False)
    i = np.where(D["rep"].astype(int) == rep)[0][0]
    return {k: float(v[i]) for k, v in D.items()}


def run_one(ds, man, res_dir):
    cell = (man["cells_main"] if ds["group"] == "main" else man["cells_sens"])[ds["cell"]]
    rep = ds["rep"]; prior = cell.get("prior", "main"); t0 = time.time()
    st = _stored_row(res_dir, ds["group"], ds["cell"], rep)
    data = run52.gen(cell, rep)
    out = dict(ds, scen=cell["scen"], sub=cell.get("sub", "sens"), nA=cell["nA"], nB=cell["nB"], setting=cell["setting"],
               prior=prior, data_match=int(st.get("ev_A") == data["A"][1].sum() and st.get("ev_B") == data["B"][1].sum()),
               models={})
    t_max, t_info = A.ctx_windows(data)
    ctx = dict(extrap=False, L=None, t_max=t_max, t_info=t_info, peaks=False)
    key = lambda purpose, m: R.rng_for(cell["sub"], cell["scen"], cell["nA"], cell["nB"], cell["setting"], rep,
                                       purpose, m, prior)
    models = run52.methods_for(cell) + ([] if cell["kind"] == "sens" else ["pe_fix", "pe_q"])
    draws = {}
    for m in models:
        tm = time.time(); pre = m if prior == "main" else f"{m}_{prior}"
        r = {k: st.get(f"{pre}_{k}", NAN) for k in
             ("fail", "pben", "pben_s", "lcben_s", "skew18", *[f"pharm{t}" for t in HARM_TAGS], *[f"pharm{t}_s" for t in HARM_TAGS])}
        if m.startswith("pe_"):
            cuts = C.PE_CUTS_FIXED if m == "pe_fix" else A.pe_cuts_quartile(data)
            rep_fit = A.fit_pe(data, ctx, key("sampler", m), cuts, m); tg = PETarget(cuts, data)
        else:
            rep_fit = A.fit_param(m, data, ctx, {"sampler": key("sampler", m), "restart": key("restart", m)}, prior)
            tg = ParamTarget(m, prior, data)
        r["repro_pben"] = rep_fit.get(f"{pre}_pben", NAN)
        r["repro_match"] = int(r["repro_pben"] == r["pben"] or (np.isnan(r["pben"]) and np.isnan(r["repro_pben"])))
        rngs = val_streams(cell, rep, m, prior, LC_CHAINS + 2)
        if not tg.exact:                                   # batched log posterior must equal the registered one
            th = np.vstack([tg.model.prior_centre() + rngs[-1].normal(0, 0.2, tg.dim) for _ in range(32)])
            a = tg.lpost_batch(th); b = np.array([tg.lpost(x) for x in th]); fin = np.isfinite(b)
            r["batch_ok"] = int(np.array_equal(np.isfinite(a), fin) and np.allclose(a[fin], b[fin], rtol=1e-9, atol=1e-8))
        else:
            r["batch_ok"] = 1
        r.update(reference(tg, rngs[LC_CHAINS]))
        lc, D18, D6 = long_chains(tg, rngs[:LC_CHAINS])
        r.update(lc)
        if D18 is not None and STORE_DRAWS:
            draws[f"{m}_d18"] = D18.astype(np.float32); draws[f"{m}_d6"] = D6.astype(np.float32)
        for nm in ("ben", *[f"harm{t}" for t in HARM_TAGS]):     # agreement of reference and long chains
            if f"{nm}_p" in r and f"{nm}_lc_p" in r:
                pt = max(r[f"{nm}_lc_p"], r[f"{nm}_p"]); se_lc = np.sqrt(pt * (1 - pt) / max(r[f"{nm}_lc_ess"], 1))
                r[f"{nm}_agree_lc"] = int(abs(r[f"{nm}_p"] - r[f"{nm}_lc_p"]) <= 3 * np.hypot(r[f"{nm}_se"], se_lc))
                r[f"{nm}_resolved"] = int(r.get("ok_mode", 0) == 1 and r["batch_ok"] == 1 and r.get("lc_ok", 0) == 1
                                          and r[f"{nm}_precise"] == 1 and r[f"{nm}_agree_lc"] == 1
                                          and (np.isfinite(r.get("khat", NAN)) and r["khat"] <= KHAT_MAX))
            else:
                r[f"{nm}_resolved"] = 0
        r["sec"] = time.time() - tm
        out["models"][m] = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
                            for k, v in r.items()}
    out["sec"] = time.time() - t0
    return out, draws


def run(k, nchunk, res_dir):
    man = json.load(open(os.environ.get("QTEG_MANIFEST", os.path.join(HERE, "manifest.json"))))
    P = json.load(open(os.path.join(VDIR, "plan.json")))["datasets"]
    od = os.path.join(VDIR, "results"); os.makedirs(od, exist_ok=True)
    if STORE_DRAWS:
        os.makedirs(os.path.join(VDIR, "draws"), exist_ok=True)
    for ds in P:
        if ds["id"] % nchunk != k:
            continue
        f = os.path.join(od, f"ds_{ds['id']:05d}.json")
        if os.path.exists(f):
            continue
        out, draws = run_one(ds, man, res_dir)
        if draws:
            np.savez_compressed(os.path.join(VDIR, "draws", f"ds_{ds['id']:05d}.npz"), **draws)
        tmp = f + ".tmp"; json.dump(out, open(tmp, "w"), indent=0); os.replace(tmp, f)
        print(f"dataset {ds['id']} ({ds['stratum']}, {out['scen']} n{out['nA']}): {out['sec']:.0f}s", flush=True)


# ===================================================================== summary and primary-scale rule
def _thresholds(rec, m, TH):
    """(gamma_draw, lc_gamma_smooth, gamma_h_draw, gamma_h_smooth, label) for this dataset and model."""
    if rec["prior"] != "main":
        return 0.975, np.log(0.025), 0.90, 0.90, "conventional"
    th = TH.get(f"{m}|{rec['nA']}|{rec['nB']}|{rec['setting']}")
    if not th:
        return None
    return th["gamma_draw"], th["lc_gamma_smooth"], th["gamma_h_draw"], th["gamma_h_smooth"], "calibrated"


def summarise(record=False):
    import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
    TH = json.load(open(os.path.join(VDIR, "thresholds.json")))
    P = json.load(open(os.path.join(VDIR, "plan.json")))["datasets"]
    od = os.path.join(VDIR, "results")
    recs = [json.load(open(os.path.join(od, f))) for f in sorted(os.listdir(od)) if f.endswith(".json")]
    print(f"datasets completed: {len(recs)} / {len(P)}")
    rows, acc = [], []
    for rec in recs:
        for m, r in rec["models"].items():
            th = _thresholds(rec, m, TH)
            base = dict(id=rec["id"], stratum=rec["stratum"], scen=rec["scen"], nA=rec["nA"], nB=rec["nB"],
                        setting=rec["setting"], prior=rec["prior"], model=m, data_match=rec["data_match"],
                        repro_match=r.get("repro_match", 0), fail=r.get("fail", NAN))
            ok_fit = r.get("fail", 1) == 0
            # benefit
            b = dict(base, quantity="benefit", resolved=r.get("ben_resolved", 0), khat=r.get("khat", NAN),
                     ref_tail=r.get("ben_p", NAN), ref_se=r.get("ben_se", NAN), lc_tail=r.get("ben_lc_p", NAN),
                     skew18=r.get("skew18", NAN))
            if ok_fit and th:
                gd, lgs, ghd, ghs, lab = th; lref = np.log(r["ben_p"]) if r.get("ben_p", 0) > 0 else -np.inf
                b.update(threshold=lab, dec_ref_draw=int(1 - r.get("ben_p", NAN) > gd), dec_draw=int(r["pben"] > gd),
                         dec_ref_smooth=int(lref < lgs), dec_smooth=int(r["lcben_s"] < lgs),
                         err_draw=(np.log1p(-r["pben"]) - lref) if r["pben"] < 1 else NAN,
                         err_smooth=r["lcben_s"] - lref, draw_saturated=int(r["pben"] >= 1))
                acc.append(b)
            rows.append(b)
            # early harm (Pr(Delta_6 < 0) drives the flag)
            h = dict(base, quantity="harm", resolved=r.get("harm000_resolved", 0), ref_tail=r.get("harm000_p", NAN),
                     ref_se=r.get("harm000_se", NAN), lc_tail=r.get("harm000_lc_p", NAN))
            if ok_fit and th:
                gd, lgs, ghd, ghs, lab = th
                h.update(threshold=lab, dec_ref_draw=int(r["harm000_p"] > ghd), dec_draw=int(r["pharm000"] > ghd),
                         dec_ref_smooth=int(r["harm000_p"] > ghs), dec_smooth=int(r["pharm000_s"] > ghs))
            rows.append(h)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(VDIR, "validation_rows.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")

    def agree(sel, scale):
        s = [r for r in sel if r["resolved"] == 1 and "dec_ref_draw" in r]
        n = len(s); k = sum(r[f"dec_{scale}"] == r[f"dec_ref_{scale}"] for r in s)
        return k, n

    lines, summ = [], []
    for q in ("benefit", "harm"):
        Q = [r for r in rows if r["quantity"] == q]
        for st in ("all",) + STRATA:
            Qs = Q if st == "all" else [r for r in Q if r["stratum"] == st]
            for m in sorted({r["model"] for r in Qs}):
                X = [r for r in Qs if r["model"] == m]; ntot = len(X); nres = sum(r["resolved"] for r in X)
                row = dict(quantity=q, stratum=st, model=m, n_total=ntot, n_resolved=nres,
                           unresolved_rate=1 - nres / ntot if ntot else NAN)
                for sc in ("draw", "smooth"):
                    k, n = agree(X, sc)
                    nt = sum(1 for r in X if "dec_ref_draw" in r)
                    row[f"A_resolved_{sc}"] = k / n if n else NAN; row[f"A_verified_{sc}"] = k / nt if nt else NAN
                    row[f"n_agree_{sc}"] = k
                if q == "benefit":
                    e = [r for r in X if r["resolved"] == 1 and "err_smooth" in r]
                    row["med_abs_err_smooth"] = float(np.nanmedian([abs(r["err_smooth"]) for r in e])) if e else NAN
                    row["med_abs_err_draw"] = float(np.nanmedian([abs(r["err_draw"]) for r in e])) if e else NAN
                    row["draw_saturated"] = sum(r.get("draw_saturated", 0) for r in e)
                summ.append(row)
    keys = list(dict.fromkeys(k for r in summ for k in r))
    with open(os.path.join(VDIR, "validation_summary.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in summ:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

    # ------------------------------------------------ completeness and the primary-scale rule
    ben = [r for r in summ if r["quantity"] == "benefit"]
    allm = [r for r in ben if r["stratum"] == "all"]
    tot = sum(r["n_total"] for r in allm); res = sum(r["n_resolved"] for r in allm)
    unres_all = 1 - res / tot if tot else NAN
    unres_st = {}
    for st in STRATA:
        X = [r for r in ben if r["stratum"] == st]; t = sum(r["n_total"] for r in X); s_ = sum(r["n_resolved"] for r in X)
        unres_st[st] = 1 - s_ / t if t else NAN
    strong = unres_all <= 0.05 and all(v <= 0.10 for v in unres_st.values() if np.isfinite(v))
    incomplete = [s for s, v in unres_st.items() if np.isfinite(v) and v > 0.10]

    def meets(scale):
        fails = []
        for r in ben:
            lvl = {"all": 0.99, "nulls": 0.98, "near": 0.95}.get(r["stratum"])
            if lvl is None:
                continue
            a = r[f"A_resolved_{scale}"]
            if np.isfinite(a) and a < lvl:
                fails.append(f"{r['model']} {r['stratum']} {a:.4f} < {lvl}")
        return not fails, fails

    sm_ok, sm_fail = meets("smooth"); dr_ok, dr_fail = meets("draw")
    scale = "smooth" if sm_ok else "draw"
    repro = [r for r in rows if r["quantity"] == "benefit"]
    lines += [f"Tail-probability validation ({time.strftime('%Y-%m-%d %H:%M')})",
              f"datasets: {len(recs)} of {len(P)} planned; dataset-model pairs: {tot}",
              f"regenerated data match stored event counts: {sum(r['data_match'] for r in repro)}/{len(repro)}",
              f"original fits reproduced exactly: {sum(r['repro_match'] for r in repro)}/{len(repro)}"
              + ("" if all(r['repro_match'] and r['data_match'] for r in repro) else
                 "   <-- WARNING: every regenerated dataset and original fit should match; investigate before recording"),
              f"unresolved rate overall: {unres_all:.4f}; by stratum: " + ", ".join(f"{s} {v:.4f}" for s, v in unres_st.items()),
              "numerical-validation claim: " + ("STRONG (<= 5% overall and <= 10% in every stratum)" if strong
                                                else "incomplete for strata: " + ", ".join(incomplete or ["overall"])),
              f"smooth probability meets 99% / 98% nulls / 95% near for every model: {sm_ok}",
              *[f"   fails: {x}" for x in sm_fail],
              f"draw-based probability meets the same levels: {dr_ok}",
              *[f"   fails: {x}" for x in dr_fail],
              f"PRIMARY PROBABILITY SCALE: {scale}" + ("" if sm_ok or dr_ok else
                                                       "  (neither meets the levels; draw-based used, disagreement reported as a limitation)")]
    txt = "\n".join(lines); print(txt)
    open(os.path.join(VDIR, "validation_report.txt"), "w").write(txt + "\n")
    if record:
        if len(recs) < len(P):
            sys.exit("Not recording: validation is incomplete (resubmit the missing datasets first).")
        p = os.path.join(HERE, "primary_scale.json")
        if os.path.exists(p):
            sys.exit("primary_scale.json already exists; the primary scale is frozen and is not re-recorded.")
        json.dump(dict(scale=scale, recorded=time.strftime("%Y-%m-%d %H:%M:%S %Z"), smooth_meets=sm_ok, draw_meets=dr_ok,
                       unresolved_overall=unres_all, unresolved_by_stratum=unres_st, strong_claim=bool(strong),
                       n_datasets=len(recs), rule="smooth primary if its decisions agree with the reference in >= 99% of "
                       "resolved datasets overall, >= 98% in the null stratum and >= 95% in the near-threshold stratum, "
                       "for every model; otherwise draw-based"), open(p, "w"), indent=1)
        with open(os.path.join(HERE, "DEVIATION_LOG.txt"), "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  Step 8: primary probability scale recorded = {scale} "
                    f"(tail-probability validation, {len(recs)} datasets; no comparative results examined).\n")
        print(f"recorded: primary_scale.json (scale = {scale}); comparative aggregation is now unlocked.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "plan":
        plan(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results"))
    elif cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, "results"))
    elif cmd == "summarise":
        summarise(record="--record" in sys.argv)
    else:
        print(__doc__)
