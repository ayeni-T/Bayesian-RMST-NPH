"""True survival functions, exact data generation and censoring for the 31 v5.2.1 scenarios.

Each scenario is defined by (S_A, h_A, S_B, h_B) and an exact sampler for each arm.  Arm B in the
hazard-ratio scenarios has h_B(t) = HR(t) h_A(t); it is sampled by inverting its cumulative hazard,
which is tabulated with 8-point Gauss-Legendre quadrature on a fine grid (relative error < 1e-12) and
refined by Newton steps.  The equal-RMST constants are the full-precision values of the protocol.
"""
import numpy as np
from scipy import integrate, stats
from scipy.special import gammaincc, gammaincinv, gammaln, expit, roots_legendre
import cfg52 as C

K_W = 1.2
LAM_W = 12.0 / np.log(2) ** (1 / K_W)
NULL_CONST = {"N3": 0.3296267652420961, "N4": 0.3673383319149362,
              "U13": 0.4551181312429821, "N5": 0.41442577211446996}


# ------------------------------------------------------------------ base distributions
class Base:
    """A parametric arm: S, h, H, H^{-1} and an exact sampler."""
    def __init__(self, S, h, H, Hinv, sample):
        self.S, self.h, self.H, self.Hinv, self.sample = S, h, H, Hinv, sample


def weibull(k=K_W, lam=LAM_W):
    H = lambda t: (np.asarray(t, float) / lam) ** k
    return Base(lambda t: np.exp(-H(t)), lambda t: k / lam * (np.asarray(t, float) / lam) ** (k - 1), H,
                lambda e: lam * np.asarray(e, float) ** (1 / k),
                lambda n, rng: lam * rng.exponential(size=n) ** (1 / k))


def lognormal(mu=np.log(12.0), s=1.0):
    d = stats.lognorm(s, scale=np.exp(mu))
    H = lambda t: -d.logsf(np.maximum(np.asarray(t, float), 1e-300))
    h = lambda t: np.exp(d.logpdf(np.maximum(np.asarray(t, float), 1e-300)) - d.logsf(np.maximum(np.asarray(t, float), 1e-300)))
    return Base(lambda t: d.sf(t), h, H, lambda e: d.isf(np.exp(-np.asarray(e, float))),
                lambda n, rng: np.exp(mu + s * rng.standard_normal(n)))


def loglogistic(sc=12.0, k=2.5):
    H = lambda t: np.log1p((np.asarray(t, float) / sc) ** k)
    h = lambda t: (k / sc) * (np.asarray(t, float) / sc) ** (k - 1) / (1 + (np.asarray(t, float) / sc) ** k)
    Hinv = lambda e: sc * np.expm1(np.asarray(e, float)) ** (1 / k)
    return Base(lambda t: np.exp(-H(t)), h, H, Hinv,
                lambda n, rng: (lambda u: sc * (u / (1 - u)) ** (1 / k))(rng.uniform(size=n)))


def gengamma(a, p, b):
    """X = b T^p ~ Gamma(a, 1)."""
    def h(t):
        t = np.maximum(np.asarray(t, float), 1e-300); x = b * t ** p
        lf = a * np.log(x) - x - gammaln(a) + np.log(p) - np.log(t)
        return np.exp(lf) / np.maximum(gammaincc(a, x), 1e-300)
    H = lambda t: -np.log(np.maximum(gammaincc(a, b * np.asarray(t, float) ** p), 1e-300))
    Hinv = lambda e: (gammainccinv_safe(a, np.exp(-np.asarray(e, float))) / b) ** (1 / p)
    return Base(lambda t: gammaincc(a, b * np.asarray(t, float) ** p), h, H, Hinv,
                lambda n, rng: (rng.gamma(a, 1.0, n) / b) ** (1 / p))


def gammainccinv_safe(a, y):
    from scipy.special import gammainccinv
    return gammainccinv(a, y)


def beta_for_median(a, p, med=12.0):
    return gammaincinv(a, 0.5) / med ** p


def frailty(r, theta=1.0):
    W = weibull()
    S = lambda t: (1 + theta * r * W.H(t)) ** (-1 / theta)
    h = lambda t: r * W.h(t) / (1 + theta * r * W.H(t))
    H = lambda t: np.log1p(theta * r * W.H(t)) / theta

    def sample(n, rng):
        u = rng.gamma(1 / theta, theta, n); e = rng.exponential(size=n)
        return W.Hinv(e / (u * r))
    return Base(S, h, H, lambda e: W.Hinv(np.expm1(theta * np.asarray(e, float)) / (theta * r)), sample)


def cure(pi, lat_med=10.0, k=K_W):
    lam = lat_med / np.log(2) ** (1 / k)
    SL = lambda t: np.exp(-(np.asarray(t, float) / lam) ** k)
    fL = lambda t: k / lam * (np.asarray(t, float) / lam) ** (k - 1) * SL(t)
    S = lambda t: pi + (1 - pi) * SL(t)
    h = lambda t: (1 - pi) * fL(t) / S(t)

    def sample(n, rng):
        T = lam * rng.exponential(size=n) ** (1 / k)
        T[rng.uniform(size=n) < pi] = np.inf
        return T
    return Base(S, h, lambda t: -np.log(S(t)), None, sample)


# ------------------------------------------------------------------ hazard-ratio-modified arm
_GL_X, _GL_W = roots_legendre(8)


class HRArm(Base):
    def __init__(self, base, kind, rE, rL, c=6.0, mid=6.0, s=1.5, t_max=400.0):
        self.base, self.kind, self.rE, self.rL, self.c, self.mid, self.s = base, kind, rE, rL, c, mid, s
        if kind == "abrupt":
            self.HR = lambda t: np.where(np.asarray(t, float) < c, rE, rL)
        else:
            self.HR = lambda t: rE + (rL - rE) * expit((np.asarray(t, float) - mid) / s)
        self.h = lambda t: self.HR(t) * base.h(t)
        if kind == "smooth":
            g = np.unique(np.r_[np.geomspace(1e-6, 1.0, 400), np.linspace(1.0, t_max, 20000)])
            a, b = g[:-1], g[1:]
            x = 0.5 * (b - a)[:, None] * _GL_X[None, :] + 0.5 * (a + b)[:, None]
            seg = 0.5 * (b - a) * np.sum(_GL_W[None, :] * self.h(x), axis=1)
            H0 = rE * base.H(g[0])          # HR ~ rE near zero
            self._g, self._Hg = g, np.r_[H0, H0 + np.cumsum(seg)]
            self._tmax = t_max

    def H(self, t):
        t = np.asarray(t, float)
        if self.kind == "abrupt":
            HA = self.base.H
            return np.where(t < self.c, self.rE * HA(t), self.rE * HA(self.c) + self.rL * (HA(t) - HA(self.c)))
        out = np.interp(t, self._g, self._Hg)   # refined below where needed
        # exact within-segment correction by quadrature from the left grid point
        j = np.clip(np.searchsorted(self._g, t) - 1, 0, len(self._g) - 2)
        a = self._g[j]; b = np.minimum(t, self._tmax)
        x = 0.5 * (b - a)[..., None] * _GL_X + 0.5 * (a + b)[..., None]
        corr = 0.5 * (b - a) * np.sum(_GL_W * self.h(x), axis=-1)
        out = self._Hg[j] + corr
        beyond = t > self._tmax
        if np.any(beyond):
            out = np.where(beyond, self._Hg[-1] + self.rL * (self.base.H(t) - self.base.H(self._tmax)), out)
        return out

    def S(self, t):
        return np.exp(-self.H(t))

    def Hinv(self, e):
        e = np.asarray(e, float)
        if self.kind == "abrupt":
            HA, HAinv = self.base.H, self.base.Hinv; hc = self.rE * HA(self.c)
            with np.errstate(invalid="ignore"):
                return np.where(e < hc, HAinv(e / self.rE), HAinv(HA(self.c) + (e - hc) / self.rL))
        t = np.interp(e, self._Hg, self._g)
        big = e > self._Hg[-1]
        if np.any(big):
            t = np.where(big, self.base.Hinv(self.base.H(self._tmax) + (e - self._Hg[-1]) / self.rL), t)
        for _ in range(3):                                         # Newton refinement
            t = np.maximum(t - (self.H(t) - e) / np.maximum(self.h(t), 1e-300), 1e-12)
        return t

    def sample(self, n, rng):
        return self.Hinv(rng.exponential(size=n))


# ------------------------------------------------------------------ the 31 scenarios
def scenario(name):
    W, LN, LL = weibull(), lognormal(), loglogistic()
    q = lambda a, rho=1.0, p=0.5: gengamma(a, p, rho * beta_for_median(a, p))
    hr = lambda base, kind, rE, rL, **kw: HRArm(base, kind, rE, rL, **kw)
    S = {
        "N1": (W, W), "N2": (q(3), q(3)),
        "N3": (W, hr(W, "abrupt", 1.6, NULL_CONST["N3"])),
        "N4": (W, hr(W, "smooth", 1.6, NULL_CONST["N4"])),
        "N5": (W, hr(W, "abrupt", 1.6, NULL_CONST["N5"], c=2.0)),
        "U0": (LN, LN), "U5": (LL, LL),
        "U13": (LN, hr(LN, "smooth", 1.6, NULL_CONST["U13"])),
        "A1": (W, hr(W, "abrupt", 0.65, 0.65)),
        "A2": (W, hr(W, "abrupt", 1.0, 0.5)), "A3": (W, hr(W, "smooth", 1.0, 0.5)),
        "A4": (W, hr(W, "abrupt", 1.6, 0.5)), "A5": (W, hr(W, "smooth", 1.6, 0.5)),
        "A6": (W, hr(W, "abrupt", 0.5, 1.0)), "A7": (W, hr(W, "smooth", 0.5, 1.0)),
        "A8": (q(3), q(3, 0.8)),
        "A9": (q(2, 1.0, 1 / 3), q(2, 0.75, 1 / 3)),
        "A10": (loglogistic(12.0, 2.0), loglogistic(12.0 / 0.6 ** 0.5, 2.0)),
        "A11": (frailty(1.0), frailty(0.5)),
        "A12": (cure(0.05), cure(0.15)),
        "U1": (LN, hr(LN, "abrupt", 0.65, 0.65)),
        "U2": (LN, hr(LN, "smooth", 0.5, 0.8, mid=12.0, s=4.0)),
        "U3": (LN, hr(LN, "smooth", 1.6, 0.5)),
        "U4": (LL, hr(LL, "smooth", 0.5, 0.8, mid=12.0, s=4.0)),
        "U12": (LN, hr(LN, "smooth", 0.8, 0.4, mid=12.0, s=4.0)),
        "U6": (q(5, 1.0, 0.25), q(5, 0.7, 0.25)),
        "U7": (q(2, 1.0, 0.75), q(2, 0.7, 0.75)),
        "U8": (LN, lognormal(np.log(18.0), 1.2)),
        "U9": (LL, loglogistic(18.0, 2.0)),
        "U10": (q(0.7), q(0.7, 0.7)),
        "U11": (q(4), q(4, 0.75)),
    }
    return S[name]


ALL_SCENARIOS = ("N1", "N2", "N3", "N4", "N5", "U0", "U5", "U13", *[f"A{i}" for i in range(1, 13)],
                 "U1", "U2", "U3", "U4", "U12", "U6", "U7", "U8", "U9", "U10", "U11")
assert len(ALL_SCENARIOS) == 31


# ------------------------------------------------------------------ data generation
def gen_censor(n, t_end, drop_rate, rng):
    entry = rng.uniform(0.0, C.ACCRUAL, n)
    adm = t_end - entry
    drop = rng.exponential(size=n) / drop_rate if drop_rate > 0 else np.full(n, np.inf)
    return np.minimum(adm, drop)


def gen_arm(base, n, t_end, drop_rate, rng_data, rng_cens):
    T = base.sample(n, rng_data)
    Cc = gen_censor(n, t_end, drop_rate, rng_cens)
    t = np.maximum(np.minimum(T, Cc), 1e-4)
    return t, (T <= Cc).astype(np.int8)


def gen_data(scen, nA, nB, t_end, drop_rate, rng_data, rng_cens):
    A, B = scenario(scen)
    return {"A": gen_arm(A, nA, t_end, drop_rate, rng_data, rng_cens),
            "B": gen_arm(B, nB, t_end, drop_rate, rng_data, rng_cens),
            "t_end": t_end}


# ------------------------------------------------------------------ censoring calibration
def calibrate_censoring(scen, target, nA_ratio=1, nB_ratio=1, rng=None, n=C.CENS_CALIB_N):
    """Find the common exponential drop-out rate giving pooled censoring = target (+-CENS_TOL).
    Event times, entry times and the unit exponentials E_i are drawn once, so C_i(lambda) = E_i / lambda
    and the bisection is on a deterministic function.  Returns (rate, t_end, achieved pooled, A, B)."""
    A, B = scenario(scen)
    nA, nB = n * nA_ratio, n * nB_ratio
    TA, TB = A.sample(nA, rng), B.sample(nB, rng)
    eA, eB = rng.uniform(0, C.ACCRUAL, nA), rng.uniform(0, C.ACCRUAL, nB)
    EA, EB = rng.exponential(size=nA), rng.exponential(size=nB)

    def cens(rate, t_end):
        cA = np.minimum(t_end - eA, EA / rate if rate > 0 else np.inf)
        cB = np.minimum(t_end - eB, EB / rate if rate > 0 else np.inf)
        pa, pb = np.mean(TA > cA), np.mean(TB > cB)
        return (nA * pa + nB * pb) / (nA + nB), pa, pb

    t_end = C.T_END_MIN
    while cens(0.0, t_end)[0] > target - C.CENS_TOL:
        t_end += C.T_END_STEP
        if t_end > 240:
            raise RuntimeError(f"{scen}: cannot reach censoring {target}")
    lo, hi = 0.0, 1.0
    while cens(hi, t_end)[0] < target:
        hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if cens(mid, t_end)[0] < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    rate = 0.5 * (lo + hi)
    pooled, pa, pb = cens(rate, t_end)
    assert abs(pooled - target) <= C.CENS_TOL, (scen, target, pooled)
    return dict(rate=rate, t_end=t_end, pooled=pooled, arm_A=pa, arm_B=pb)


def admin_censoring(scen, t_end, rng, n=C.CENS_CALIB_N):
    """Censoring proportions with administrative censoring only (extrapolation design)."""
    A, B = scenario(scen)
    TA, TB = A.sample(n, rng), B.sample(n, rng)
    eA, eB = rng.uniform(0, C.ACCRUAL, n), rng.uniform(0, C.ACCRUAL, n)
    pa, pb = np.mean(TA > t_end - eA), np.mean(TB > t_end - eB)
    return dict(rate=0.0, t_end=t_end, pooled=(pa + pb) / 2, arm_A=pa, arm_B=pb)


# ------------------------------------------------------------------ true estimands
def rmst(S, tau):
    return integrate.quad(lambda t: float(S(t)), 0, tau, points=[2, 6, 12], limit=500, epsabs=1e-13, epsrel=1e-12)[0]


def true_estimands(scen):
    A, B = scenario(scen)
    out = {}
    for tau in (6.0, 12.0, 18.0, 24.0, 36.0, 60.0):
        out[f"rmstA_{tau:g}"] = rmst(A.S, tau); out[f"rmstB_{tau:g}"] = rmst(B.S, tau)
        out[f"Delta_{tau:g}"] = out[f"rmstB_{tau:g}"] - out[f"rmstA_{tau:g}"]
    out["win_0_6"] = out["Delta_6"]; out["win_6_12"] = out["Delta_12"] - out["Delta_6"]
    out["win_12_18"] = out["Delta_18"] - out["Delta_12"]
    out["dS12"] = float(B.S(12.0) - A.S(12.0)); out["dS48"] = float(B.S(48.0) - A.S(48.0))
    for t in C.HR_TIMES:
        out[f"logHR_{t:g}"] = float(np.log(B.h(t) / A.h(t)))
    for L in C.EXTRAP_T_ENDS:
        out[f"Delta60_in_{L:g}"] = out[f"Delta_{L:g}"]; out[f"Delta60_out_{L:g}"] = out["Delta_60"] - out[f"Delta_{L:g}"]
    g = np.geomspace(0.01, 60.0, 6000)
    for arm, X in (("A", A), ("B", B)):
        v = np.asarray(X.h(g), float); d = np.diff(v)
        mx = np.where((d[:-1] > 0) & (d[1:] <= 0))[0] + 1
        mn = np.where((d[:-1] < 0) & (d[1:] >= 0))[0] + 1
        out[f"n_max_{arm}"] = int(len(mx)); out[f"n_min_{arm}"] = int(len(mn))
        out[f"peak_t_{arm}"] = float(g[mx[0]]) if len(mx) else None
        out[f"peak_h_{arm}"] = float(v[mx[0]]) if len(mx) else None
    if out["peak_t_A"] and out["peak_t_B"]:
        out["peak_RT"] = out["peak_t_B"] / out["peak_t_A"]; out["peak_RH"] = out["peak_h_B"] / out["peak_h_A"]
    out["sign_D6"] = int(np.sign(round(out["Delta_6"], 9))); out["sign_D18"] = int(np.sign(round(out["Delta_18"], 9)))
    from scipy.optimize import brentq
    def tq(X, u):
        return brentq(lambda t: float(X.S(t)) - (1 - u), 1e-9, 1e4, xtol=1e-12)
    for u in (0.25, 0.5, 0.75):
        out[f"qratio_{u:g}"] = tq(B, u) / tq(A, u)
    return out


if __name__ == "__main__":
    import json, sys
    res = {s: true_estimands(s) for s in ALL_SCENARIOS}
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "truth_v521.json", "w"), indent=1)
    for s, r in res.items():
        print(f"{s:4s} D6={r['Delta_6']:+.3e} D18={r['Delta_18']:+.3e} D60={r['Delta_60']:+.4f} "
              f"peaks A/B={r['peak_t_A']}/{r['peak_t_B']}")
