"""Prior predictive checks (readiness gate): induced priors on clinical quantities for every model.

    python prior52.py [outdir]      -> prior_predictive.csv and prior_predictive.png
"""
import os, sys
import numpy as np
import cfg52 as C
import models52 as M
import analysis52 as A

N = 20_000


def prior_draws(m, rng):
    c = m.prior_centre(); th = np.empty((N, m.dim))
    th[:, 0] = rng.normal(c[0], C.V3_B0_SD if m.prior == "v3" else C.C0_SD, N)
    th[:, 1] = rng.normal(0, C.V3_B1_SD if m.prior == "v3" else C.C1_SD.get(m.prior, 1.0), N)
    th[:, 3] = rng.normal(0, C.A1_SD, N)
    if m.ptype == "free":
        th[:, 4] = rng.normal(0, C.LOGP_SD, N)
    elif m.ptype == "centred":
        th[:, 4] = rng.normal(np.log(0.5), m.p_sd, N)
    elif m.ptype == "arm":
        th[:, 4] = rng.normal(0, C.LOGP_SD, N); th[:, 5] = rng.normal(0, C.DLOGP_SD, N)
    if m.prior == "geom" and m.fam == "gg":
        centre = -np.log(m.p_fixed) if m.ptype == "fixed" else -th[:, 4]
    else:
        centre = m.a0_centre
    th[:, 2] = rng.normal(centre, C.A0_SD, N)
    return th


def summarise(name, prior, rng):
    m = M.ParamModel(name, prior); th = prior_draws(m, rng)
    with np.errstate(all="ignore"):
        nat = m.native(th)
        d18 = M.rmst(m.fam, 18.0, nat["B"]) - M.rmst(m.fam, 18.0, nat["A"])
        S12 = M.surv(m.fam, 12.0, nat["A"]); S24 = M.surv(m.fam, 24.0, nat["A"])
        lhr12 = M.logh(m.fam, 12.0, nat["B"]) - M.logh(m.fam, 12.0, nat["A"])
        lhr60 = M.logh(m.fam, 60.0, nat["B"]) - M.logh(m.fam, 60.0, nat["A"])
        g = np.geomspace(0.05, 60, 200); lh = M.logh(m.fam, g, {k: v[:2000] for k, v in nat["A"].items()})
        j = np.argmax(np.where(np.isfinite(lh), lh, -np.inf), axis=1); uni = np.mean((j > 0) & (j < len(g) - 1))
    q = lambda v: np.nanquantile(v, [0.025, 0.5, 0.975])
    return dict(model=name, prior=prior, d18=q(d18), S12=q(S12), S24=q(S24), hr12=np.exp(q(lhr12)),
                hr60=np.exp(q(lhr60)), p_peak_0_60=uni, raw=dict(d18=d18, S12=S12, lhr60=lhr60))


def pe_summary(rng):
    a0, b0 = C.PE_PRIOR; cuts = np.array(C.PE_CUTS_FIXED, float)
    lamA = rng.gamma(a0, 1 / b0, (N, 6)); lamB = rng.gamma(a0, 1 / b0, (N, 6))
    d18 = A._pe_rmst(lamB, cuts, 18.0) - A._pe_rmst(lamA, cuts, 18.0)
    S12 = A._pe_S(lamA, cuts, 12.0); S24 = A._pe_S(lamA, cuts, 24.0)
    q = lambda v: np.nanquantile(v, [0.025, 0.5, 0.975])
    j = np.searchsorted(cuts, 12.0, side="right") - 1; j60 = len(cuts) - 2
    return dict(model="pe_fix", prior="main", d18=q(d18), S12=q(S12), S24=q(S24), hr12=q(lamB[:, j] / lamA[:, j]),
                hr60=q(lamB[:, j60] / lamA[:, j60]), p_peak_0_60=np.nan,
                frac_hazard_below_0001=float(np.mean(lamA < 1e-3)), raw=dict(d18=d18, S12=S12, lhr60=np.log(lamB[:, j60] / lamA[:, j60])))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    rng = np.random.default_rng(20261127)
    rows = [summarise(n, "main", rng) for n in C.PARAM_METHODS] + [summarise(n, "geom", rng) for n in ("gg025", "gg075", "ggfree")]
    rows.append(pe_summary(rng))
    with open(os.path.join(out, "prior_predictive.csv"), "w") as f:
        f.write("model,prior,d18_lo,d18_med,d18_hi,S12_lo,S12_med,S12_hi,S24_lo,S24_med,S24_hi,HR12_lo,HR12_med,HR12_hi,HR60_lo,HR60_med,HR60_hi,P_peak_0_60\n")
        for r in rows:
            f.write(",".join([r["model"], r["prior"]] + [f"{v:.4g}" for k in ("d18", "S12", "S24", "hr12", "hr60") for v in r[k]]
                             + [f"{r['p_peak_0_60']:.3f}"]) + "\n")
    for r in rows:
        print(f"{r['model']:7s} {r['prior']:5s} d18 [{r['d18'][0]:6.2f},{r['d18'][1]:5.2f},{r['d18'][2]:5.2f}]  "
              f"S12 [{r['S12'][0]:.2f},{r['S12'][1]:.2f},{r['S12'][2]:.2f}]  HR60 [{r['hr60'][0]:.2f},{r['hr60'][1]:.2f},{r['hr60'][2]:.2f}]"
              f"  P(peak 0-60) {r['p_peak_0_60']:.2f}" + (f"  P(lambda<0.001) {r['frac_hazard_below_0001']:.2f}" if "frac_hazard_below_0001" in r else ""))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        show = [r for r in rows if r["prior"] == "main" and r["model"] in ("qteg", "gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis", "pe_fix")]
        cols = ["#1b6ca8", "#d1495b", "#edae49", "#00798c", "#6a4c93", "#8b5e34", "#2e933c", "#c05299", "#5c5c5c"]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        for r, c in zip(show, cols):
            for a_, k, rngx in ((ax[0], "d18", (-18, 18)), (ax[1], "S12", (0, 1)), (ax[2], "lhr60", (-4, 4))):
                v = np.asarray(r["raw"][k], float); v = v[np.isfinite(v)]
                a_.hist(np.clip(v, *rngx), bins=80, range=rngx, histtype="step", density=True, color=c, label=r["model"], lw=1.3)
        ax[0].set_xlabel("RMST difference at 18 months"); ax[1].set_xlabel("Control survival at 12 months")
        ax[2].set_xlabel("log hazard ratio at 60 months")
        for a_ in ax:
            a_.set_yticks([])
        ax[2].legend(fontsize=8, frameon=False, loc="upper right")
        fig.suptitle("Prior predictive distributions (main matched priors)", fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(out, "prior_predictive.png"), dpi=150)
    except Exception as e:
        print("figure skipped:", e)
