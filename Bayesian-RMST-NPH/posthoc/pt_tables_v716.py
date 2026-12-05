"""Large-sample tables from five independent large samples (v7.16, post hoc).
usage: python pt_tables_v716.py <pt_by_seed.csv> <rejection.csv> <ms_dir>
Each quantity is the mean over the five samples (100,000 patients per arm each); the seed-to-seed standard
deviation of the pseudo-true RMST difference is given in parentheses. A fit whose power estimate converges to
the log-normal boundary (p < 0.001) is shown as --, because the regularity conditions of Proposition 3 fail.
"""
import sys
import numpy as np
import pandas as pd

PT, REJ, MS = sys.argv[1:4]
b = pd.read_csv(PT); rej = pd.read_csv(REJ)
NAME = {"qteg": "QTEG", "gg025": "GG $p=0.25$", "gg075": "GG $p=0.75$", "gam": "Gamma", "ggfree": "GG free $p$",
        "weib": "Weibull", "lnorm": "Log-normal", "llogis": "Log-logistic"}
ORDER = list(NAME)
SCEN_ORDER = ["N3", "N4", "U13", "N1", "A1", "U2", "A8", "U11"]


def grp(sc, m):
    return b[(b.scen == sc) & (b.model == m)]


def boundary(g):
    return bool((g.p_hat.fillna(1) < 1e-3).any())


def mean(g, k, f):
    return "--" if boundary(g) else format(g[k].mean(), f)


def obs(sc, m, n):
    x = rej[(rej.scen == sc) & (rej.method == m) & (rej.nA == n) & (rej.nB == n) & (rej.setting == 20)]
    x = x[x["sub"].isin(["null_eval", "u13", "main"])]
    return float(x.rej_conv.iloc[0]) if len(x) else float("nan")


def truth_txt(t):
    return "0.00" if abs(t) < 0.005 else f"{t:+.2f}"


rows = []
for sc in ["N3", "U13"]:
    for i, m in enumerate(ORDER):
        g = grp(sc, m)
        lead = f"\\multirow{{8}}{{*}}{{{sc}}}" if i == 0 else ""
        rows.append(f"{lead} & {NAME[m]} & {g.delta_star.mean():+.2f} ({g.delta_star.std(ddof=1):.2f}) & {mean(g, 'sd_ratio', '.2f')} & "
                    f"{mean(g, 'pred_reject_50', '.3f')} & {obs(sc, m, 50):.3f} & {mean(g, 'pred_reject_200', '.3f')} & {obs(sc, m, 200):.3f}\\\\")
    rows.append("\\addlinespace")
open(f"{MS}/tables/sim_pseudotrue.tex", "w").write(r"""\begin{table}[t]
\centering\small
\caption{Large-sample explanation of the type I error of the conventional rule (post hoc). $\Delta^*_{18}$: RMST difference at the pseudo-true parameter (months; the true difference is 0), mean over five independent simulated trials with 100{,}000 patients per arm, with the standard deviation across the five in parentheses; $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$: ratio of posterior to sampling standard deviation; predicted: equation~\eqref{eq:rejapprox}; observed: simulation (10{,}000 replicates, 20\% censoring). --: in U13 the free-power fit converges to the log-normal boundary ($p\to0$), where the conditions of Proposition~\ref{prop:misspec} fail.}
\label{tab:pseudotrue}
\begin{tabular}{llrrrrrr}
\toprule
 & & & & \multicolumn{2}{c}{$n=50$ per arm} & \multicolumn{2}{c}{$n=200$ per arm}\\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Null & Model & $\Delta^*_{18}$ (SD) & $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$ & Predicted & Observed & Predicted & Observed\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

hdr = r"Scenario & Model & $\Delta^*_{18}$ & SD & $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$ & $n=15$ & $n=50$ & $n=200$\\"
body = []
for k, sc in enumerate(SCEN_ORDER):
    if k:
        body.append("\\midrule")
    t = grp(sc, "qteg").truth.iloc[0]
    for i, m in enumerate(ORDER):
        g = grp(sc, m)
        lead = f"{sc} ({truth_txt(t)})" if i == 0 else ""
        end = "\\\\*" if i < len(ORDER) - 1 else "\\\\"
        body.append(f"{lead} & {NAME[m]} & {g.delta_star.mean():+.3f} & {g.delta_star.std(ddof=1):.3f} & {mean(g, 'sd_ratio', '.3f')} & "
                    f"{mean(g, 'pred_reject_15', '.3f')} & {mean(g, 'pred_reject_50', '.3f')} & {mean(g, 'pred_reject_200', '.3f')}{end}")
open(f"{MS}/tables/sim_pseudotrue_full.tex", "w").write(r"""{\small
\setlength{\LTcapwidth}{\textwidth}
\begin{longtable}{llrrrrrr}
\caption{Large-sample quantities for selected scenarios and the eight principal parametric models (true $\Delta_{18}$ in parentheses; 0.00 denotes a difference that is exactly zero). Each quantity is the mean over five independent simulated trials with 100{,}000 patients per arm; SD is the standard deviation of $\Delta^*_{18}$ across the five trials and measures the simulation error of the approximation. In N1 the arms are identical, so the population pseudo-true difference is 0 by symmetry. Rejection: probability that the conventional rule declares benefit, from equation~(\ref{M-eq:rejapprox}); for alternatives this is power. --: power estimate on the log-normal boundary of the parameter space, where the proposition does not apply.}\label{tab:pseudotrue_full}\\
\toprule
""" + hdr + r"""
\midrule
\endfirsthead
\multicolumn{8}{l}{\textbf{Table~\thetable} (continued)}\\
\toprule
""" + hdr + r"""
\midrule
\endhead
\bottomrule
\endlastfoot
\midrule
\multicolumn{8}{r}{\textit{Continued on next page}}\\
\endfoot
""" + "\n".join(body) + r"""
\end{longtable}
}
""")
print("tables written")
