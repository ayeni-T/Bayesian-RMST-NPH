"""Supplementary tables for v7.16 from the stored aggregates and the v7.16 post hoc outputs.
usage: python v716_tables.py <agg_dir> <v716_out_dir> <ms_dir>
"""
import sys
import numpy as np
import pandas as pd

AGG, V, MS = sys.argv[1:4]
rej = pd.read_csv(f"{AGG}/rejection.csv")
NAME = {"qteg": "QTEG", "gg025": "GG $p=0.25$", "gg075": "GG $p=0.75$", "gam": "Gamma", "ggfree": "GG free $p$",
        "weib": "Weibull", "lnorm": "Log-normal", "llogis": "Log-logistic", "pe_fix": "PE (fixed)", "pe_q": "PE (quantile)",
        "km": "Kaplan--Meier", "rp": "Royston--Parmar"}


def write(name, s):
    open(f"{MS}/tables/{name}.tex", "w").write(s)
    print("wrote", name)


# ---------------------------------------------------------------- log-rank and MaxCombo
t = rej[(rej.nA == rej.nB) & rej.method.isin(["tests_lr", "tests_mc"]) & rej["sub"].isin(["null_eval", "u13"])]
rows = []
for sc in ["N3", "N4", "U13"]:
    for i, n in enumerate([15, 30, 50, 100, 200]):
        v = [t[(t.scen == sc) & (t.nA == n) & (t.method == m) & (t.setting == c)].rej_conv.iloc[0]
             for m in ("tests_lr", "tests_mc") for c in (20, 40)]
        rows.append(f"{sc if i == 0 else ''} & {n} & " + " & ".join(f"{x:.3f}" for x in v) + "\\\\")
    rows.append("\\addlinespace")
write("sim_tests", r"""\begin{table}[ht]
\centering\small
\caption{Rejection rates of the two-sided log-rank and MaxCombo tests at level 0.05 in the crossing-hazard nulls, whose RMST difference at 18 months is zero (10{,}000 replicates per cell). These tests address equality of the hazard functions, not of the RMST, so their rejection rates are not type I errors for the RMST null.}
\label{tab:tests}
\begin{tabular}{llrrrr}
\toprule
 & & \multicolumn{2}{c}{Log-rank} & \multicolumn{2}{c}{MaxCombo}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Null & $n$ per arm & 20\% & 40\% & 20\% & 40\%\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- 1:2 allocation
al = rej[rej["sub"].isin(["alloc_null_eval", "alloc_alt"])]
meths = ["qteg", "gam", "ggfree", "lnorm", "km", "rp"]
rows = []
for (nA, nB) in [(50, 100), (100, 200)]:
    for i, m in enumerate(meths):
        a = al[(al.method == m) & (al.nA == nA) & (al.nB == nB)]
        nul = a[a["sub"] == "alloc_null_eval"]
        cells = [f"{nul.rej_conv.max():.3f}", f"{nul.rej_cal.max():.3f}"]
        for sc in ["A1", "A8", "U2"]:
            x = a[(a["sub"] == "alloc_alt") & (a.scen == sc)]
            cells.append(f"{x.rej_cal.iloc[0]:.3f}")
        rows.append(f"{(str(nA) + ' / ' + str(nB)) if i == 0 else ''} & {NAME[m]} & " + " & ".join(cells) + "\\\\")
    rows.append("\\addlinespace")
write("sim_alloc", r"""\begin{table}[ht]
\centering\small
\caption{1:2 allocation design (20\% censoring). Largest type I error over the six evaluation nulls for the conventional and the calibrated rule, and power of the calibrated rule in A1, A8 and U2 (10{,}000 null and 5{,}000 alternative replicates per cell).}
\label{tab:alloc}
\begin{tabular}{llrrrrr}
\toprule
 & & \multicolumn{2}{c}{Largest type I error} & \multicolumn{3}{c}{Calibrated power}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
$n_A/n_B$ & Method & Conventional & Calibrated & A1 & A8 & U2\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- maximum likelihood comparator
ml = pd.read_csv(f"{V}/mle_summary.csv")
rows = []
for lab, col in [("QTEG, maximum likelihood", "mle_qteg"), ("QTEG, Bayesian", "bayes_qteg"),
                 ("GG free $p$, Bayesian", "bayes_ggfree"), ("Royston--Parmar", "rp")]:
    cells = []
    for n in (15, 30):
        d = ml[ml.nA == n]; r = d[f"{col}_ratio_km_common"]
        b = d[f"{col}_bias_common"].median()
        cells += [f"{r.median():.3f}", f"{r.min():.2f}--{r.max():.2f}", f"${b:+.2f}$"]
    rows.append(f"{lab} & " + " & ".join(cells) + "\\\\")
km_b = [ml[ml.nA == n]["km_bias_common"].median() for n in (15, 30)]
rows.append(f"Kaplan--Meier & 1 & -- & ${km_b[0]:+.2f}$ & 1 & -- & ${km_b[1]:+.2f}$\\\\")
bnd = [ml[ml.nA == n] for n in (15, 30)]
bfrac = [(d.ggfree_mle_p_lt_0p05 + d.ggfree_mle_p_gt_5) for d in bnd]
write("sim_mle", r"""\begin{table}[ht]
\centering\small
\caption{Maximum likelihood and Bayesian estimation of the RMST difference at 18 months (post hoc; 18 alternatives, 5{,}000 replicates each, 20\% censoring). RMSE ratio to Kaplan--Meier on replicates in which all methods returned an estimate: median and range over scenarios; median bias in months. The maximum likelihood estimate of the free-power model moved to the boundary of the parameter space ($\hat p<0.05$ or $\hat p>5$) in """
      + f"{bfrac[0].min():.0%}--{bfrac[0].max():.0%}".replace("%", "\\%") + r""" of datasets at 15 patients per arm and """
      + f"{bfrac[1].min():.0%}--{bfrac[1].max():.0%}".replace("%", "\\%") + r""" at 30, where its RMST could not be evaluated reliably; it is therefore not shown.}
\label{tab:mle}
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{$n=15$ per arm} & \multicolumn{3}{c}{$n=30$ per arm}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & Median ratio & Range & Bias & Median ratio & Range & Bias\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- high-precision recomputation
th = pd.read_csv(f"{V}/tail_thresholds.csv"); tr = pd.read_csv(f"{V}/tail_rejection.csv")
rows = []
for _, r in th.iterrows():
    d = tr[(tr.method == r.method) & (tr.setting == r.setting)]
    nul = d[d["sub"] == "null_eval"]
    cells = [f"{r.gamma_orig:.5f}", f"{r.gamma_new:.5f} ({r.gamma_new_se:.5f})", f"{nul.orig.max():.4f}", f"{nul.accP_newG.max():.4f}"]
    for sc in ["A1", "A8", "U2"]:
        x = d[d.scen == sc].iloc[0]; cells.append(f"{x.orig:.2f} / {x.accP_newG:.2f}")
    rows.append(f"{NAME[r.method]}, {int(r.setting)}\\% & " + " & ".join(cells) + "\\\\")
kmr = rej[(rej.method == "km") & (rej.nA == 200) & (rej.nB == 200) & (rej.setting == 20) & (rej["sub"] == "main")]
km_txt = ", ".join(f"{sc} {kmr[kmr.scen == sc].rej_cal.iloc[0]:.2f}" for sc in ["A1", "A8", "U2"])
n_fit = int(open(f"{V}/tail_report.txt").readline().split()[1].split("/")[0])
write("sim_tail", r"""\begin{table}[ht]
\centering\small
\caption{High-precision recomputation of near-threshold posterior probabilities for the seven method--censoring combinations at 200 patients per arm whose calibrated threshold was at least 0.999 (post hoc). Every calibration, evaluation and alternative dataset with a stored $\hat P_B\ge0.95$ was refitted with self-normalized importance sampling (four chains of 25{,}000 draws where importance sampling was unresolved), """
      + f"{n_fit:,}".replace(",", "{,}") + r""" fits in all, and the threshold was recalibrated on the recomputed probabilities. Threshold standard errors are from 1{,}000 bootstrap resamples of the calibration replicates. Worst-null type I error is the largest rejection rate over the six evaluation nulls. Power is shown as original / recomputed. Kaplan--Meier power for comparison: """ + km_txt + r""".}
\label{tab:tail}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lrrrrrrr}
\toprule
 & \multicolumn{2}{c}{Threshold} & \multicolumn{2}{c}{Worst-null type I error} & \multicolumn{3}{c}{Power}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Method, censoring & Original & Recomputed (SE) & Original & Recomputed & A1 & A8 & U2\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")

# ---------------------------------------------------------------- threshold uncertainty
tu = pd.read_csv(f"{V}/thresh_uncertainty.csv")
rows = []
for st in (20, 40):
    rows.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{st}\\% censoring}}}}\\\\")
    mx = tu[(tu.scen == "MAX_OVER_NULLS") & (tu.setting == st)]
    for m in ["qteg", "gam", "ggfree", "lnorm", "km", "rp"]:
        cells = []
        for n in (15, 50, 200):
            x = mx[(mx.method == m) & (mx.nA == n)].iloc[0]
            cells.append(f"{x.rej:.3f} ({x.rej_boot_q025:.3f}, {x.rej_boot_q975:.3f})")
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
write("sim_thresh_unc", r"""\begin{table}[ht]
\centering\small
\caption{Uncertainty in the calibrated threshold (post hoc). Largest type I error over the six evaluation nulls at the estimated threshold, with the 2.5th and 97.5th percentiles of the same quantity when the threshold is re-estimated from 1{,}000 bootstrap resamples of the calibration replicates. The variation reflects calibration-sample uncertainty only; Monte Carlo error in each posterior probability is examined in Table~\ref{tab:tail}.}
\label{tab:thresh_unc}
\begin{tabular}{lrrr}
\toprule
Method & $n=15$ & $n=50$ & $n=200$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
