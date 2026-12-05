"""Post hoc large-sample analysis supporting Propositions 2 and 3.

For each scenario, simulate a very large trial (N per arm) with the calibrated 20% censoring, fit each
parametric model by maximum likelihood, and compute
  * the pseudo-true parameter theta* and the model-implied RMST difference Delta_18(theta*),
  * J = minus the mean Hessian, K = mean outer product of the per-patient scores (both at theta*),
  * the model-based and sandwich asymptotic SD of Delta_18 for n patients per arm,
  * the large-sample prediction of the type I error / power of the rule Pr(Delta_18>0 | D) > 0.975.
For the restriction-correct scenarios A8 and U11, also the first-order variance of Delta_18 with the
power estimated (free-power GG) and fixed at its true value 1/2 (Proposition 3).

usage: python pseudotrue.py <code_dir> <out_json> [N_per_arm]
"""
import sys, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

CODE, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
sys.path.insert(0, CODE)
import cfg52 as C          # noqa: E402
import truth52 as T        # noqa: E402
import models52 as M       # noqa: E402

TAU = 18.0
MODELS = ["qteg", "gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis"]
SCEN = ["N3", "N4", "U13", "N1", "A1", "U2", "A8", "U11"]


def per_obs(model, th, t, d, z):
    nat = model.native(np.asarray(th, float))
    out = np.empty_like(t)
    for arm, zz in (("A", 0), ("B", 1)):
        m = z == zz
        lf, ls = model.logpdf_logsf(t[m], nat[arm])
        out[m] = np.where(d[m] == 1, lf, ls)
    return out


def delta(model, th):
    nat = model.native(np.asarray(th, float))
    return float(M.rmst(model.fam, TAU, nat["B"]) - M.rmst(model.fam, TAU, nat["A"]))


def num_grad(f, x, h=1e-5):
    g = []
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g.append((f(x + e) - f(x - e)) / (2 * h))
    return np.array(g)


def fit(model, data, t, d, z):
    prep = model.prepare(data)
    nll = lambda th: (lambda v: -v / len(t) if np.isfinite(v) else 1e10)(model.loglik(th, data, prep))
    best = None
    for s in (model.data_start(data), model.prior_centre()):
        r = minimize(nll, s, method="BFGS", options=dict(gtol=1e-9, maxiter=5000))
        r = minimize(nll, r.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=20000))
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    # per-patient scores and mean Hessian
    S = num_grad(lambda x: per_obs(model, x, t, d, z), th, 1e-5).T           # N x dim
    K = S.T @ S / len(t)
    Hf = lambda x: num_grad(lambda y: per_obs(model, y, t, d, z).mean(), x, 1e-4)
    J = -num_grad(Hf, th, 1e-4)
    J = 0.5 * (J + J.T)
    g = num_grad(lambda x: delta(model, x), th, 1e-6)
    return th, J, K, g


res = {}
rng = np.random.default_rng(20261129)
for sc in SCEN:
    cal = T.calibrate_censoring(sc, 0.20, rng=np.random.default_rng(7))
    data = T.gen_data(sc, N, N, cal["t_end"], cal["rate"], rng, rng)
    t = np.r_[data["A"][0], data["B"][0]]; d = np.r_[data["A"][1], data["B"][1]]
    z = np.r_[np.zeros(N, int), np.ones(N, int)]
    true = T.true_estimands(sc)["Delta_18"]
    res[sc] = dict(true_delta18=true, censoring=cal["pooled"], models={})
    for mn in MODELS:
        model = M.ParamModel(mn)
        th, J, K, g = fit(model, data, t, d, z)
        Ji = np.linalg.inv(J)
        v_mod = float(g @ Ji @ g)                      # per-patient (total N_tot = 2N) scale
        v_san = float(g @ Ji @ K @ Ji @ g)
        dstar = delta(model, th)
        entry = dict(theta=th.tolist(), delta_star=dstar, bias_star=dstar - true, v_model=v_mod, v_sandwich=v_san)
        for n in (15, 50, 200):
            sm, ss = np.sqrt(v_mod / (2 * n)), np.sqrt(v_san / (2 * n))
            entry[f"pred_reject_{n}"] = float(1 - norm.cdf((1.959964 * sm - dstar) / ss))
        if mn == "ggfree" and sc in ("A8", "U11"):
            # Proposition 3: power estimated vs fixed at its value (index 4 = log p)
            keep = [0, 1, 2, 3]
            v_fixed = float(g[keep] @ np.linalg.inv(J[np.ix_(keep, keep)]) @ g[keep])
            A_, b_, c_ = J[np.ix_(keep, keep)], J[keep, 4], J[4, 4]
            u_, v_ = g[keep], g[4]
            Ai = np.linalg.inv(A_)
            gain = float((v_ - b_ @ Ai @ u_) ** 2 / (c_ - b_ @ Ai @ b_))
            entry.update(p_star=float(np.exp(th[4])), v_free=v_mod, v_fixed=v_fixed, schur_gain=gain,
                         rmse_ratio_fixed_over_free=float(np.sqrt(v_fixed / v_mod)),
                         dlogp_component=float(v_ - b_ @ Ai @ u_))
        res[sc]["models"][mn] = entry
        print(sc, mn, f"D*={dstar:+.3f} true={true:+.3f} pred200={entry['pred_reject_200']:.3f}",
              f"sd_ratio={np.sqrt(v_san / v_mod):.3f}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
