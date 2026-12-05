"""Post hoc analyses for manuscript v7, computed from stored outputs only.

Outputs (in ../tables and ../figures):
  sim_biasvar.tex           variance / squared bias for A8, U11 (fixed powers and free power)
  sim_criteria_full.tex     every component of C1-C3 with verdicts
  sim_threshold_band.tex    decision agreement with the reference by calibrated-threshold band
  app_horizons.tex          Delta_6, Delta_12, Delta_24 and D_Q, B_Q, ELPD ranks for the four trials
  Figure5_rmst_curves.png   RMST difference Delta(t) for five methods in the four trials
"""
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
AGG, VAL, RD = f"{ROOT}/agg", f"{ROOT}/val", f"{ROOT}/realdata_5"
NAME = {"qteg": "QTEG ($p=1/2$)", "gg025": "GG $p=0.25$", "gg075": "GG $p=0.75$", "gam": "Gamma ($p=1$)",
        "ggfree": "GG free $p$", "weib": "Weibull", "lnorm": "Log-normal", "llogis": "Log-logistic",
        "rp": "Royston--Parmar", "km": "Kaplan--Meier"}


def w(path, s):
    open(path, "w").write(s)


# ---------------------------------------------------------------- 1. bias-variance
perf = pd.read_csv(f"{AGG}/performance.csv")
m = ["gg025", "qteg", "gg075", "gam", "ggfree"]
s = perf[(perf.scen.isin(["A8", "U11"])) & perf.method.isin(m) & (perf.estimand == "d18") &
         (perf["sub"] == "main") & (perf.nA == perf.nB) & (perf.setting == 20) & perf.nA.isin([15, 50, 200])].copy()
s["var"] = s.empse ** 2
s["b2"] = s.bias ** 2
rows = []
for (sc, n), g in s.groupby(["scen", "nA"], sort=False):
    g = g.set_index("method").loc[m]
    for i, (mm, r) in enumerate(g.iterrows()):
        lead = (f"\\multirow{{5}}{{*}}{{{sc}}} & \\multirow{{5}}{{*}}{{{n}}}" if i == 0 else " & ")
        best = r.rmse == g.rmse.min()
        rm = f"\\textbf{{{r.rmse:.3f}}}" if best else f"{r.rmse:.3f}"
        rows.append(f"{lead} & {NAME[mm]} & {r.bias:+.3f} & {r.b2:.4f} & {r['var']:.3f} & {rm} & {r.coverage:.3f}\\\\")
    rows.append("\\addlinespace")
w(f"{OUT}/tables/sim_biasvar.tex", r"""\begin{table}[ht]
\centering\small
\caption{Bias--variance decomposition of the RMST difference at 18 months when QTEG is the true model (A8, U11; 20\% censoring; 5{,}000 replicates). $\mathrm{MSE}=\mathrm{Var}+\mathrm{Bias}^2$. Bold: smallest RMSE in the block. Post hoc summary of prespecified outputs.}
\label{tab:biasvar}
\begin{tabular}{llllrrrr}
\toprule
Scenario & $n$ & Model & Bias & Bias$^2$ & Variance & RMSE & Coverage\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- 2. full criteria
D = json.load(open(f"{AGG}/decisions.json"))
def cov(k):
    c = D[k].get("coverage_qteg")
    return f"{min(c):.3f}" if c else "--"
def ci(k):
    return f"{D[k]['mean_R']:.3f} ({D[k]['mean_R_lo']:.3f}, {D[k]['mean_R_hi']:.3f})"
c2 = D["C2"]["cell_detail"]
c2_bias = max(abs(x["bias"]) for x in c2)
c2_cov = min(x["coverage"] for x in c2)
c2_lowest = any(x.get("lowest") for x in c2)
c2_uplim = max(x["R_hi"] for x in D["C2"]["cells"])
crit = [
    ("C1", "U2, U4; $n=15$--50", "best of $\\mathcal M$", ci("C1"), f"{D['C1']['max_R']:.3f}", cov("C1"),
     "mean $\\le0.95$, upper $<1$, max $\\le1.05$, cov $\\ge0.93$", "Not met (similar)"),
    ("C2", "U2, U4; $n=200$, cut 24/36", "best of $\\mathcal M$, $\\Delta_{60}$", ci("C2"), f"{D['C2']['max_R']:.3f}",
     f"{c2_cov:.3f}", f"every $R\\le1.05$, lowest in a cell, cov $\\ge0.93$, $|$bias$|\\le0.5$ (max {c2_bias:.2f})",
     f"Not met ({'lowest in a cell' if c2_lowest else 'never lowest'}); upper limits $\\le${c2_uplim:.3f}"),
    ("C3a", "A8, U11; $n=15$--50", "best other fixed $p$", ci("C3a"), f"{D['C3a']['max_R']:.3f}", cov("C3a"),
     "mean $\\le0.95$, upper $<1$", "Not met"),
    ("C3b", "U2, U4; $n=15$--50", "best other fixed $p$", ci("C3b"), f"{D['C3b']['max_R']:.3f}", cov("C3b"),
     "every upper limit $\\le1.10$", "Met"),
    ("C3c", "A8, U11, U2, U4; $n=15$--50", "free-power GG", ci("C3c"), f"{D['C3c']['max_R']:.3f}", cov("C3c"),
     "mean $\\le0.95$, upper $<1$", "Not met"),
]
rows = [" & ".join(r) + r"\\" for r in crit]
w(f"{OUT}/tables/sim_criteria_full.tex", r"""\begin{table}[ht]
\centering\scriptsize
\caption{Every component of the prespecified estimation criteria (20\% censoring, as specified). Ratios are RMSE of QTEG over the comparator; intervals are paired-bootstrap 95\% intervals with the comparator re-selected in each resample; ``cov'' is the lowest QTEG coverage over the cells.}
\label{tab:criteria_full}
\renewcommand{\arraystretch}{1.3}
\begin{tabular}{>{\raggedright}p{0.6cm}>{\raggedright}p{1.9cm}>{\raggedright}p{1.7cm}>{\centering}p{2.3cm}>{\centering}p{0.8cm}>{\centering}p{0.8cm}>{\raggedright}p{3.4cm}>{\raggedright\arraybackslash}p{2.2cm}}
\toprule
 & Cells & Comparator & Mean ratio (95\% CI) & Max & Min cov & Conditions & Criterion assessment\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- 3. threshold bands
v = pd.read_csv(f"{VAL}/validation_rows.csv")
t = pd.read_csv(f"{AGG}/thresholds.csv")
b = v[(v.quantity == "benefit") & (v.threshold == "calibrated") & (v.resolved == True)]
b = b.merge(t[["method", "nA", "nB", "setting", "gamma_draw"]], left_on=["model", "nA", "nB", "setting"],
            right_on=["method", "nA", "nB", "setting"])
b["mis"] = b.dec_draw != b.dec_ref_draw
edges = [0, 0.99, 0.995, 0.999, 0.99975, 1.01]
labs = ["$<0.99$", "$[0.99,0.995)$", "$[0.995,0.999)$", "$[0.999,0.99975)$", "$0.99975$ (all draws)"]
b["band"] = pd.cut(b.gamma_draw, edges, right=False, labels=labs)
rows = []
for lab in labs:
    a = b[b.band == lab]; nr = a[a.stratum == "near"]
    rows.append(f"{lab} & {len(a)} & {a.mis.mean():.3f} & {a.dec_ref_draw.mean():.3f} & {a.dec_draw.mean():.3f} & "
                f"{len(nr)} & {nr.mis.mean():.3f}\\\\")
top = b[b.band == labs[-1]]
p_all = float(((1 - top.ref_tail.clip(0, 1)) ** 4000).mean())
w(f"{OUT}/tables/sim_threshold_band.tex", r"""\begin{table}[ht]
\centering\small
\caption{Agreement of calibrated benefit decisions with the importance-sampling reference, by calibrated threshold (resolved fits, validation sample). With $S=4{,}000$ draws the draw-based probability moves in steps of $0.00025$, so a threshold of $0.99975$ requires every draw to show benefit. Post hoc.}
\label{tab:threshold_band}
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{4}{c}{All strata} & \multicolumn{2}{c}{Near-threshold stratum}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
Threshold & Fits & Disagreement & Declared (ref.) & Declared (draws) & Fits & Disagreement\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- 4. applications
TR = [("gastric", "GTSG gastric, OS"), ("ncog", "NCOG head and neck, OS"),
      ("colon", "NCCTG colon, OS"), ("colon_rfs", "NCCTG colon, RFS")]
show = ["km", "qteg", "ggfree", "lnorm", "gam"]
rows, ranks = [], {}
for key, lab in TR:
    r = json.load(open(f"{RD}/results_{key}.json"))
    st, M = r["standard"], r["models"]
    tau = r["tau"]
    hz = [6, 12, int(tau)]
    first = True
    for mm in show:
        if mm == "km":
            vals = [st.get(f"km_drmst_{h}") for h in hz]
            vals = [f"{x[0]:.2f}" if x else "--" for x in vals]
        else:
            vals = [f"{M[mm][f'drmst_{h}']['mean']:.2f}" if f"drmst_{h}" in M[mm] else "--" for h in hz]
        q = r["quadratic_diagnostic"]
        lead = (f"\\multirow{{5}}{{*}}{{\\parbox{{2.6cm}}{{\\raggedright {lab}\\\\ $\\tau={int(tau)}$; $D_Q={q['D_Q']:.2g}$, $B_Q={q['B_Q']:.2g}$}}}}"
                if first else "")
        first = False
        rows.append(f"{lead} & {NAME[mm]} & " + " & ".join(vals) + r"\\")
    rows.append("\\addlinespace")
    mc = r["model_comparison"]
    el = {k: vv["elpd"] for k, vv in mc.items() if isinstance(vv, dict) and "elpd" in vv}
    order = sorted(el, key=lambda k: -el[k])
    ranks[key] = {k: order.index(k) + 1 for k in el}
    ranks[key]["_n"] = len(order)
    ranks[key]["_qteg_beats"] = [k for k in ["gam", "weib", "gg075", "gg025"] if el.get("qteg", -1e9) > el.get(k, 1e9)]
    ranks[key]["_beats_qteg"] = [k for k in el if el[k] > el["qteg"]]
w(f"{OUT}/tables/app_horizons.tex", r"""\begin{table}[ht]
\centering\small
\caption{RMST differences (experimental minus control, months; posterior means) at 6 and 12 months and at the trial horizon $\tau$, with the restriction diagnostic. Each horizon is a cumulative difference from time zero.}
\label{tab:horizons}
\begin{tabular}{p{2.8cm}lrrr}
\toprule
Trial & Method & $\Delta_6$ & $\Delta_{12}$ & $\Delta_\tau$\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
json.dump(ranks, open(f"{OUT}/posthoc/elpd_ranks.json", "w"), indent=1)


plt.rcParams.update({"font.size": 13, "axes.titlesize": 13.5, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
# ---------------------------------------------------------------- 5. figure: Delta(t)
OK = {"km": "#000000", "qteg": "#D55E00", "ggfree": "#0072B2", "lnorm": "#009E73", "rp": "#CC79A7"}
LBL = {"km": "Kaplan–Meier", "qteg": "QTEG", "ggfree": "GG free p", "lnorm": "Log-normal", "rp": "Royston–Parmar"}
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
for a, (key, lab) in zip(ax, TR):
    z = np.load(f"{RD}/curves_{key}.npz", allow_pickle=True)
    r = json.load(open(f"{RD}/results_{key}.json"))
    tau = r["tau"]; g = z["grid"]; keep = g <= 60
    # Kaplan-Meier: integrate step functions
    def km_rmst(tt, SS, grid):
        tt = np.r_[0, tt]; SS = np.r_[1, SS]
        out = np.zeros_like(grid)
        for i, x in enumerate(grid):
            j = np.searchsorted(tt, x, side="right") - 1
            seg = np.diff(np.r_[tt[:j + 1], x]); out[i] = np.sum(seg * SS[:j + 1])
        return out
    dk = km_rmst(z["km_t_B"], z["km_S_B"], g) - km_rmst(z["km_t_A"], z["km_S_A"], g)
    maxfu = min(r["standard"]["maxfu_A"], r["standard"]["maxfu_B"])
    kk = keep & (g <= maxfu)
    a.plot(g[kk], dk[kk], color=OK["km"], lw=1.6, drawstyle="default", label=LBL["km"])
    for mm in ["qteg", "ggfree", "lnorm"]:
        d = z[f"{mm}__dRMST"]
        a.plot(g[keep], d[1][keep], color=OK[mm], lw=1.6, label=LBL[mm])
        if mm == "qteg":
            a.fill_between(g[keep], d[0][keep], d[2][keep], color=OK[mm], alpha=0.15, lw=0)
    rg = z["rp__grid"]; rd = np.concatenate([[0], np.cumsum(np.diff(rg) * 0.5 * ((z["rp__SB"][1] - z["rp__SA"][1])[1:] + (z["rp__SB"][1] - z["rp__SA"][1])[:-1]))])
    rk = rg <= 60
    a.plot(rg[rk], rd[rk], color=OK["rp"], lw=1.4, ls="--", label=LBL["rp"])
    a.axhline(0, color="0.6", lw=0.8); a.axvline(tau, color="0.6", lw=0.8, ls=":")
    a.set_title(lab, fontsize=13.0); a.set_xlabel("Months"); a.set_xlim(0, 60)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("RMST difference $\\Delta(t)$, months")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/figures/Figure5_rmst_curves.png", dpi=300)

print(json.dumps({"p_all_draws_top_band": p_all, "top_band_fits": int(len(top)),
                  "c2_bias_max": c2_bias, "c2_cov_min": c2_cov, "c2_lowest_any": c2_lowest,
                  "c2_upper_max": c2_uplim}, indent=1))
print(json.dumps({k: {"qteg_rank": v["qteg"], "of": v["_n"], "qteg_beats": v["_qteg_beats"], "beats_qteg": v["_beats_qteg"]} for k, v in ranks.items()}, indent=1))
