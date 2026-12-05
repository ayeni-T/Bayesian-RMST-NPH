"""Bayesian parametric two-arm survival models of protocol v5.2.1.

Families
  gg      S(t) = Q(alpha, beta t^p)            (QTEG p = 1/2, fixed powers 0.25/0.75, gamma p = 1, free p)
  weib    S(t) = exp{-(t/lambda)^k}            (handled as gg with alpha = 1, p = k, beta = lambda^-k)
  lnorm   log T ~ N(mu, sigma^2)
  llogis  S(t) = 1/{1 + (t/lambda)^k}

Parameterization (main, tight, geometry-matched priors): theta = (c0, c1, a0, a1, [power terms])
  log median_Z = c0 + c1 Z,  log shape_Z = a0 + a1 Z  (shape = alpha, k, sigma or k).
v3-equivalent sensitivity prior: theta = (b0, b1, a0, a1, [power terms]) with log rate/scale = b0 + b1 Z.
Power terms: free -> (log p); arm -> (log p_A, log p_B - log p_A); centred -> (log p).
"""
import numpy as np
from scipy.special import gammaincc, gammainc, gammaincinv, gammaln, log_ndtr, ndtr, hyp2f1
from scipy.stats import norm
import cfg52 as C

LOG2PI = np.log(2 * np.pi)
LN2 = np.log(2.0)
TINY = 1e-300


def log_gammaincc(a, x):
    """log Q(a, x) accurate in the far upper tail: direct where Q > 1e-250, otherwise the asymptotic
    expansion log Q = (a-1) log x - x - lgamma(a) + log(1 + (a-1)/x + (a-1)(a-2)/x^2 + ...)."""
    a, x = np.broadcast_arrays(np.asarray(a, float), np.asarray(x, float))
    shape = a.shape; a = a.ravel(); x = x.ravel()
    q = gammaincc(a, x)
    out = np.log(np.where(q > 1e-250, q, 1.0))
    tail = ~(q > 1e-250) & (x > 0)
    if np.any(tail):
        at, xt = a[tail], x[tail]
        term = np.ones_like(xt); ser = np.ones_like(xt)
        for k in range(1, 30):
            term = term * (at - k) / xt; ser = ser + term
            if np.all(np.abs(term) < 1e-16 * np.abs(ser)):
                break
        out[tail] = (at - 1) * np.log(xt) - xt - gammaln(at) + np.log(np.abs(ser))
    return out.reshape(shape)


def _lnorm_pdf(x, m, sd):
    z = (x - m) / sd
    return -0.5 * z * z - np.log(sd) - 0.5 * LOG2PI


class ParamModel:
    def __init__(self, name, prior="main"):
        self.name, self.prior = name, prior
        fam, pw = C.PARAM_METHODS[name]
        self.fam = fam
        self.ptype = ("fixed" if isinstance(pw, float) else pw if isinstance(pw, str)
                      else "centred" if isinstance(pw, tuple) else None)
        self.p_fixed = pw if isinstance(pw, float) else None
        self.p_sd = pw[1] if isinstance(pw, tuple) else None
        self.npow = {"fixed": 0, None: 0, "free": 1, "centred": 1, "arm": 2}[self.ptype]
        self.dim = 4 + self.npow
        self.a0_centre = (C.SHAPE_CENTRE["gam"] if name == "gam" else C.SHAPE_CENTRE[fam])

    # ---------------------------------------------------------------- powers
    def powers(self, th):
        """(p_A, p_B) for gg models (arrays over draws if th is 2-D)."""
        th = np.asarray(th, float)
        if self.ptype == "fixed":
            p = np.full(th.shape[:-1], self.p_fixed); return p, p
        if self.ptype in ("free", "centred"):
            p = np.exp(th[..., 4]); return p, p
        if self.ptype == "arm":
            return np.exp(th[..., 4]), np.exp(th[..., 4] + th[..., 5])
        return None, None

    # ---------------------------------------------------------------- native parameters
    def native(self, th):
        """Per arm: dict with family parameters (arrays over draws allowed)."""
        th = np.asarray(th, float)
        lp_, lq_ = th[..., 0], th[..., 1]               # (c0, c1) or (b0, b1)
        a0, a1 = th[..., 2], th[..., 3]
        out = {}
        pA, pB = self.powers(th)
        for arm, z in (("A", 0.0), ("B", 1.0)):
            sh = np.exp(a0 + a1 * z); loc = lp_ + lq_ * z
            if self.fam == "gg":
                p = pA if arm == "A" else pB
                beta = (gammaincinv(sh, 0.5) / np.exp(loc * p)) if self.prior != "v3" else np.exp(loc)
                out[arm] = dict(a=sh, p=p, b=beta)
            elif self.fam == "weib":
                k = sh
                lam = np.exp(loc) / LN2 ** (1 / k) if self.prior != "v3" else np.exp(loc)
                out[arm] = dict(a=np.ones_like(k), p=k, b=lam ** (-k))
            elif self.fam == "lnorm":
                out[arm] = dict(mu=loc, s=sh)
            elif self.fam == "llogis":
                out[arm] = dict(k=sh, lam=np.exp(loc))
        return out

    # ---------------------------------------------------------------- prior
    def log_prior(self, th):
        lp = _lnorm_pdf(th[2], self.a0_centre if self.prior != "geom" else self._geom_centre(th), C.A0_SD)
        lp += _lnorm_pdf(th[3], 0.0, C.A1_SD)
        if self.prior == "v3":
            lp += _lnorm_pdf(th[0], self._v3_b0_centre(), C.V3_B0_SD) + _lnorm_pdf(th[1], 0.0, C.V3_B1_SD)
        else:
            lp += _lnorm_pdf(th[0], np.log(C.PRIOR_MEDIAN), C.C0_SD) + _lnorm_pdf(th[1], 0.0, C.C1_SD[self.prior])
        if self.ptype == "free":
            lp += _lnorm_pdf(th[4], 0.0, C.LOGP_SD)
        elif self.ptype == "centred":
            lp += _lnorm_pdf(th[4], np.log(0.5), self.p_sd)
        elif self.ptype == "arm":
            lp += _lnorm_pdf(th[4], 0.0, C.LOGP_SD) + _lnorm_pdf(th[5], 0.0, C.DLOGP_SD)
        return lp

    def _geom_centre(self, th):
        if self.fam != "gg":
            return self.a0_centre
        if self.ptype == "fixed":
            return -np.log(self.p_fixed)
        return -th[4]                                    # log alpha | p ~ N(-log p, 1)

    def _v3_b0_centre(self):
        m = C.PRIOR_MEDIAN; ac = np.exp(self.a0_centre)
        if self.fam == "gg":
            p = self.p_fixed if self.ptype == "fixed" else (0.5 if self.ptype == "centred" else 1.0)
            return np.log(gammaincinv(ac, 0.5) / m ** p)
        if self.fam == "weib":
            return np.log(m / LN2 ** (1 / ac))
        return np.log(m)

    def prior_centre(self):
        c = np.zeros(self.dim)
        c[0] = self._v3_b0_centre() if self.prior == "v3" else np.log(C.PRIOR_MEDIAN)
        c[2] = self.a0_centre
        if self.ptype == "centred":
            c[4] = np.log(0.5)
        if self.prior == "geom" and self.fam == "gg":
            c[2] = self._geom_centre(c)
        return c

    def data_start(self, data):
        c = self.prior_centre()
        t = np.r_[data["A"][0], data["B"][0]]; d = np.r_[data["A"][1], data["B"][1]]
        # crude median: exposure-based exponential median
        med = max(LN2 * t.sum() / max(d.sum(), 1), 0.5)
        if self.prior == "v3":
            tmp = ParamModel(self.name, "main"); th = tmp.prior_centre(); th[0] = np.log(med)
            nat = tmp.native(th)["A"]
            if self.fam == "gg":
                c[0] = np.log(nat["b"])
            elif self.fam == "weib":
                c[0] = np.log(nat["b"] ** (-1 / nat["p"]))
            else:
                c[0] = np.log(med)
        else:
            c[0] = np.log(med)
        return c

    # ---------------------------------------------------------------- likelihood
    def logpdf_logsf(self, t, par):
        if self.fam in ("gg", "weib"):
            a, p, b = par["a"], par["p"], par["b"]
            x = b * t ** p
            lf = np.log(p) + a * np.log(b) - gammaln(a) + (a * p - 1) * np.log(t) - x
            ls = log_gammaincc(a, x) if np.any(a != 1) else -x
            return lf, ls
        if self.fam == "lnorm":
            z = (np.log(t) - par["mu"]) / par["s"]
            return -np.log(t) - np.log(par["s"]) - 0.5 * LOG2PI - 0.5 * z * z, log_ndtr(-z)
        if self.fam == "llogis":
            u = par["k"] * (np.log(t) - np.log(par["lam"])); l1p = np.logaddexp(0, u)
            return np.log(par["k"]) - np.log(t) + u - 2 * l1p, -l1p

    def prepare(self, data):
        """Per-arm sufficient statistics: events contribute through sums where possible, censored
        observations through log S only."""
        prep = {}
        for arm in "AB":
            t, d = data[arm]; te, tc = t[d == 1], t[d == 0]
            lte = np.log(te)
            pa = dict(n_ev=len(te), slt=lte.sum(), slt2=(lte ** 2).sum(), lte=lte, tc=tc, ltc=np.log(tc))
            if self.ptype == "fixed":
                pa["stp"] = np.sum(te ** self.p_fixed)
            if self.fam == "weib":
                pa["te"] = te
            prep[arm] = pa
        return prep

    def loglik(self, th, data, prep=None):
        prep = self.prepare(data) if prep is None else prep
        nat = self.native(th); v = 0.0
        for arm in "AB":
            q, par = prep[arm], nat[arm]
            if self.fam in ("gg", "weib"):
                a, p, b = par["a"], par["p"], par["b"]
                stp = q["stp"] if "stp" in q else np.sum(np.exp(p * q["lte"]))
                v += q["n_ev"] * (np.log(p) + a * np.log(b) - gammaln(a)) + (a * p - 1) * q["slt"] - b * stp
                if len(q["tc"]):
                    x = b * np.exp(p * q["ltc"])
                    v += np.sum(-x) if self.fam == "weib" else np.sum(log_gammaincc(a, x))
            elif self.fam == "lnorm":
                mu, s_ = par["mu"], par["s"]; n = q["n_ev"]
                ssq = (q["slt2"] - 2 * mu * q["slt"] + n * mu * mu) / (s_ * s_)
                v += -q["slt"] - n * np.log(s_) - 0.5 * n * LOG2PI - 0.5 * ssq
                if len(q["tc"]):
                    v += np.sum(log_ndtr(-(q["ltc"] - mu) / s_))
            elif self.fam == "llogis":
                k, ll = par["k"], np.log(par["lam"])
                u = k * (q["lte"] - ll)
                v += q["n_ev"] * np.log(k) - q["slt"] + np.sum(u - 2 * np.logaddexp(0, u))
                if len(q["tc"]):
                    v += -np.sum(np.logaddexp(0, k * (q["ltc"] - ll)))
        return v

    def log_post(self, th, data, prep=None):
        th = np.asarray(th, float)
        if np.any(np.abs(th) > 30):
            return -np.inf
        with np.errstate(all="ignore"):
            v = self.loglik(th, data, prep) + self.log_prior(th)
        return v if np.isfinite(v) else -np.inf


# ======================================================================= functionals over draws
def surv(fam, t, par):
    """S(t) for parameter arrays of shape (D,) and times t (scalar or (G,)); returns (D,) or (D, G)."""
    t = np.asarray(t, float)
    P = {k: (v[:, None] if t.ndim else v) for k, v in par.items()}
    tt = t[None, :] if t.ndim else t
    if fam in ("gg", "weib"):
        return gammaincc(P["a"], P["b"] * tt ** P["p"])
    if fam == "lnorm":
        with np.errstate(divide="ignore"):
            return ndtr(-(np.log(tt) - P["mu"]) / P["s"])
    if fam == "llogis":
        return 1 / (1 + (tt / P["lam"]) ** P["k"])


def logh(fam, t, par):
    t = np.asarray(t, float)
    P = {k: (v[:, None] if t.ndim else v) for k, v in par.items()}
    tt = t[None, :] if t.ndim else t
    if fam in ("gg", "weib"):
        a, p, b = P["a"], P["p"], P["b"]; x = b * tt ** p
        lf = np.log(p) + a * np.log(b) - gammaln(a) + (a * p - 1) * np.log(tt) - x
        return lf - log_gammaincc(a, x)
    if fam == "lnorm":
        z = (np.log(tt) - P["mu"]) / P["s"]
        return -np.log(tt) - np.log(P["s"]) - 0.5 * LOG2PI - 0.5 * z * z - log_ndtr(-z)
    if fam == "llogis":
        u = P["k"] * (np.log(tt) - np.log(P["lam"]))
        return np.log(P["k"]) - np.log(tt) + u - np.logaddexp(0, u)


def rmst(fam, tau, par):
    """Closed-form restricted mean survival time to tau, (D,)."""
    if fam in ("gg", "weib"):
        a, p, b = par["a"], par["p"], par["b"]; x = b * tau ** p
        lm = gammaln(a + 1 / p) - gammaln(a) - np.log(b) / p
        return tau * gammaincc(a, x) + np.exp(lm) * gammainc(a + 1 / p, x)
    if fam == "lnorm":
        mu, s = par["mu"], par["s"]; lt = np.log(tau)
        return tau * ndtr(-(lt - mu) / s) + np.exp(mu + 0.5 * s * s) * ndtr((lt - mu - s * s) / s)
    if fam == "llogis":
        k, lam = par["k"], par["lam"]
        return tau * hyp2f1(1.0, 1.0 / k, 1.0 + 1.0 / k, -(tau / lam) ** k)


def quantile(fam, u, par):
    """t(u) with F(t) = u."""
    if fam in ("gg", "weib"):
        return (gammaincinv(par["a"], u) / par["b"]) ** (1 / par["p"])
    if fam == "lnorm":
        return np.exp(par["mu"] + par["s"] * norm.ppf(u))
    if fam == "llogis":
        return par["lam"] * (u / (1 - u)) ** (1 / par["k"])
