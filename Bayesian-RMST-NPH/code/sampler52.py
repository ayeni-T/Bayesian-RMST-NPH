"""Posterior sampling for low-dimensional survival models.

Laplace-guided independence Metropolis-Hastings (multivariate t proposal, 5 df, scale x1.3) mixed with
random-walk steps (covariance (2.38^2/d) H^-1), with
  * three optimisation starts and the best converged mode,
  * Hessian eigenvalues floored at HESS_FLOOR,
  * an adaptive random-walk fallback when no usable mode/Hessian exists,
  * independence and random-walk acceptance recorded separately.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
import cfg52 as C


def num_hessian(f, x, h=1e-4):
    n = len(x); H = np.zeros((n, n)); f0 = f(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = h
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / (h * h)
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = h
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


def mvt_logpdf(x, mu, Linv, logdet, nu):
    d = len(mu); z = Linv @ (x - mu); q = z @ z
    return (gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi) - logdet
            - (nu + d) / 2 * np.log1p(q / nu))


def find_mode(lpost, starts):
    """Best converged posterior mode over the starts; returns (mode, info) or (None, info)."""
    nlp = lambda z: (lambda v: -v if np.isfinite(v) else 1e300)(lpost(z))
    best, info = None, dict(n_conv=0)
    for x0 in starts:
        x0 = np.asarray(x0, float)
        if not np.isfinite(lpost(x0)):
            continue
        try:
            r = minimize(nlp, x0, method="BFGS", options=dict(maxiter=500, gtol=1e-5))
        except Exception:
            continue
        conv = bool(r.success) or (np.isfinite(r.fun) and np.linalg.norm(r.jac) < 1e-2)
        if conv and np.isfinite(r.fun):
            info["n_conv"] += 1
            if best is None or r.fun < best[1]:
                best = (r.x, r.fun)
    return (None, info) if best is None else (best[0], info)


def laplace_cov(lpost, mode):
    nlp = lambda z: -lpost(z)
    try:
        H = num_hessian(nlp, mode)
        if not np.all(np.isfinite(H)):
            return None, 1
        w, V = np.linalg.eigh((H + H.T) / 2)
        floored = int(np.any(w < C.HESS_FLOOR))
        w = np.clip(w, C.HESS_FLOOR, None)
        return (V / w) @ V.T, floored
    except np.linalg.LinAlgError:
        return None, 1


def imh(lpost, mode, cov, n_keep, n_burn, rng, p_rw=C.P_RW, nu=C.T_NU, infl=C.T_INFL):
    d = len(mode); S = cov * infl ** 2
    L = np.linalg.cholesky(S); Linv = np.linalg.inv(L); logdet = np.sum(np.log(np.diag(L)))
    Lrw = np.linalg.cholesky(cov * (2.38 ** 2 / d))
    x = mode.copy(); lp = lpost(x); lq = mvt_logpdf(x, mode, Linv, logdet, nu)
    out = np.empty((n_keep, d)); lps = np.empty(n_keep)
    acc_i = acc_r = n_i = n_r = 0
    for it in range(n_burn + n_keep):
        keep = it >= n_burn
        if rng.uniform() < p_rw:
            prop = x + Lrw @ rng.standard_normal(d); lpp = lpost(prop)
            if np.log(rng.uniform()) < lpp - lp:
                x, lp = prop, lpp; lq = mvt_logpdf(x, mode, Linv, logdet, nu); acc_r += keep
            n_r += keep
        else:
            g = rng.chisquare(nu) / nu
            prop = mode + (L @ rng.standard_normal(d)) / np.sqrt(g)
            lpp = lpost(prop); lqp = mvt_logpdf(prop, mode, Linv, logdet, nu)
            if np.log(rng.uniform()) < (lpp - lqp) - (lp - lq):
                x, lp, lq = prop, lpp, lqp; acc_i += keep
            n_i += keep
        if keep:
            out[it - n_burn] = x; lps[it - n_burn] = lp
    return out, dict(acc_ind=acc_i / max(n_i, 1), acc_rw=acc_r / max(n_r, 1),
                     acc=(acc_i + acc_r) / max(n_i + n_r, 1))


def adaptive_rw(lpost, x0, n_keep, n_adapt, rng, scale0=0.1):
    """Fallback: adaptive random-walk Metropolis started at x0 (covariance learned, then frozen)."""
    d = len(x0); x = np.asarray(x0, float); lp = lpost(x)
    cov = np.eye(d) * scale0 ** 2; lam = 2.38 ** 2 / d; hist = []; acc = 0
    L = np.linalg.cholesky(lam * cov)
    out = np.empty((n_keep, d))
    for it in range(n_adapt + n_keep):
        prop = x + L @ rng.standard_normal(d); lpp = lpost(prop)
        ok = np.log(rng.uniform()) < lpp - lp
        if ok:
            x, lp = prop, lpp
        if it < n_adapt:
            hist.append(x.copy())
            if it >= 200 and it % 100 == 0:
                Hh = np.array(hist[len(hist) // 2:])
                c = np.cov(Hh.T) + 1e-8 * np.eye(d)
                try:
                    L = np.linalg.cholesky(lam * c)
                except np.linalg.LinAlgError:
                    pass
        else:
            out[it - n_adapt] = x; acc += ok
    return out, dict(acc_ind=np.nan, acc_rw=acc / n_keep, acc=acc / n_keep)


def sample(lpost, starts, rng, n_keep=C.N_DRAWS, n_burn=C.N_BURN, p_rw=C.P_RW, prior_centre=None):
    """Returns draws, info.  info['route'] = 'imh' or 'fallback'; info['ok'] False if nothing worked."""
    mode, minfo = find_mode(lpost, starts)
    info = dict(n_conv=minfo["n_conv"], hess_floor=0, route="imh", ok=True)
    cov = None
    if mode is not None:
        cov, floored = laplace_cov(lpost, mode); info["hess_floor"] = floored
    if mode is None or cov is None:
        info["route"] = "fallback"
        x0 = prior_centre if prior_centre is not None else starts[0]
        if not np.isfinite(lpost(np.asarray(x0, float))):
            info["ok"] = False; return None, info
        dr, ai = adaptive_rw(lpost, x0, n_keep, C.FALLBACK_ADAPT, rng)
    else:
        dr, ai = imh(lpost, mode, cov, n_keep, n_burn, rng, p_rw=p_rw)
    info.update(ai)
    return dr, info


# ------------------------------------------------------------------ effective sample size
def ess_bulk(x):
    """Single-chain ESS of rank-normalised draws (Geyer initial monotone sequence)."""
    x = np.asarray(x, float); n = len(x)
    if n < 20 or not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    from scipy.stats import norm, rankdata
    z = norm.ppf((rankdata(x) - 0.375) / (n + 0.25))
    return _ess(z)


def ess_tail(x):
    x = np.asarray(x, float); n = len(x)
    if n < 20 or not np.all(np.isfinite(x)) or np.ptp(x) == 0:
        return np.nan
    q05, q95 = np.quantile(x, [0.05, 0.95])
    return np.nanmin([_ess((x <= q05).astype(float)), _ess((x >= q95).astype(float))])


def ess_indicator(b):
    b = np.asarray(b, float)
    if np.ptp(b) == 0:
        return np.nan
    return _ess(b)


def _ess(x):
    x = np.asarray(x, float) - np.mean(x); n = len(x)
    if np.allclose(x, 0):
        return np.nan
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac = ac / ac[0]
    s = 0.0; prev = np.inf
    for k in range(0, n - 1, 2):
        pair = ac[k] + ac[k + 1]
        if pair <= 0:
            break
        pair = min(pair, prev); s += pair; prev = pair
    return float(n / max(2 * s - 1, 1e-12))
