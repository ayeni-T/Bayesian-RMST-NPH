import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg52 as C, prior52 as P
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(20261127)
rows = [P.summarise(n, "main", rng) for n in C.PARAM_METHODS] + [P.summarise(n, "geom", rng) for n in ("gg025", "gg075", "ggfree")]
rows.append(P.pe_summary(rng))
names = {"qteg": "QTEG ($p=1/2$)", "gg025": "GG $p=1/4$", "gg075": "GG $p=3/4$", "gam": "Gamma ($p=1$)",
         "ggfree": "GG free power", "weib": "Weibull", "lnorm": "Log-normal", "llogis": "Log-logistic", "pe_fix": "Piecewise exponential"}
order = ["qteg", "gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis", "pe_fix"]
show = {r["model"]: r for r in rows if r["prior"] == "main" and r["model"] in order}
cols = ["#1b6ca8", "#d1495b", "#edae49", "#00798c", "#6a4c93", "#8b5e34", "#2e933c", "#c05299", "#5c5c5c"]
plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.9))
for m, c in zip(order, cols):
    r = show[m]
    for a_, k, rx in ((ax[0], "d18", (-18, 18)), (ax[1], "S12", (0, 1)), (ax[2], "lhr60", (-4, 4))):
        v = np.asarray(r["raw"][k], float); v = v[np.isfinite(v)]
        a_.hist(np.clip(v, *rx), bins=80, range=rx, histtype="step", density=True, color=c, label=names[m], lw=1.6)
for a_, xl, tl in zip(ax, ["RMST difference at 18 months (months)", "Control-arm survival at 12 months", "Log hazard ratio at 60 months"],
                      ["(a)", "(b)", "(c)"]):
    a_.set_xlabel(xl, fontsize=14); a_.set_ylabel("Density", fontsize=14); a_.set_yticks([]); a_.set_title(tl, loc="left", fontsize=14)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=12.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(sys.argv[1], dpi=200)
