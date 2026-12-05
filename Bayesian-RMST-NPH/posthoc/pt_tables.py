"""Tables and text values from the large-sample analysis (post hoc).
usage: python pt_tables.py <pseudotrue.json> <rejection.csv> <ms_dir>
"""
import sys, json
import pandas as pd

PT, REJ, MS = sys.argv[1:4]
r = json.load(open(PT))
rej = pd.read_csv(REJ)
NAME = {"qteg": "QTEG", "gg025": "GG $p=0.25$", "gg075": "GG $p=0.75$", "gam": "Gamma", "ggfree": "GG free $p$",
        "weib": "Weibull", "lnorm": "Log-normal", "llogis": "Log-logistic"}
ORDER = list(NAME)


def bad(e):
    return e["v_model"] <= 0 or e["v_sandwich"] <= 0 or abs(e["theta"][2]) > 15


def fmt(e, k, f):
    return "--" if bad(e) else format(e[k], f)


def sdr(e, f=".2f"):
    return "--" if bad(e) else format((e["v_model"] / e["v_sandwich"]) ** 0.5, f)


def obs(sc, m, n):
    x = rej[(rej.scen == sc) & (rej.method == m) & (rej.nA == n) & (rej.nB == n) & (rej.setting == 20)]
    x = x[x["sub"].isin(["null_eval", "u13", "main"])]
    return float(x.rej_conv.iloc[0]) if len(x) else float("nan")


# main table: N3, U13 at n = 50, 200
rows = []
for sc in ["N3", "U13"]:
    for i, m in enumerate(ORDER):
        e = r[sc]["models"][m]
        lead = f"\\multirow{{8}}{{*}}{{{sc}}}" if i == 0 else ""
        rows.append(f"{lead} & {NAME[m]} & {e['delta_star']:+.2f} & {sdr(e)} & "
                    f"{fmt(e,'pred_reject_50','.3f')} & {obs(sc, m, 50):.3f} & {fmt(e,'pred_reject_200','.3f')} & {obs(sc, m, 200):.3f}\\\\")
    rows.append("\\addlinespace")
open(f"{MS}/tables/sim_pseudotrue.tex", "w").write(r"""\begin{table}[t]
\centering\small
\caption{Large-sample explanation of the type I error of the conventional rule (post hoc). $\Delta^*_{18}$: RMST difference at the pseudo-true parameter (months; the true difference is 0); $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$: ratio of posterior to sampling standard deviation; predicted: equation~\eqref{eq:rejapprox}; observed: simulation (10{,}000 replicates, 20\% censoring). --: in U13 the free-power fit converges to the log-normal boundary ($\alpha\to\infty$, $p\to0$), where the conditions of Proposition~\ref{prop:misspec} fail.}
\label{tab:pseudotrue}
\begin{tabular}{llrrrrrr}
\toprule
 & & & & \multicolumn{2}{c}{$n=50$ per arm} & \multicolumn{2}{c}{$n=200$ per arm}\\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Null & Model & $\Delta^*_{18}$ & $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$ & Predicted & Observed & Predicted & Observed\\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# full table
rows = []
for sc in r:
    for i, m in enumerate(ORDER):
        e = r[sc]["models"][m]
        lead = f"\\multirow{{8}}{{*}}{{{sc} ({r[sc]['true_delta18']:+.2f})}}" if i == 0 else ""
        rows.append(f"{lead} & {NAME[m]} & {e['delta_star']:+.3f} & {sdr(e,'.3f')} & "
                    f"{fmt(e,'pred_reject_15','.3f')} & {fmt(e,'pred_reject_50','.3f')} & {fmt(e,'pred_reject_200','.3f')}\\\\")
    rows.append("\\addlinespace")
open(f"{MS}/tables/sim_pseudotrue_full.tex", "w").write(r"""\begin{small}
\begin{longtable}{llrrrrr}
\caption{Large-sample quantities for selected scenarios and the eight principal parametric models (true $\Delta_{18}$ in parentheses). All quantities are numerical approximations from one simulated trial with 100{,}000 patients per arm. In N1 the arms are identical, so the population pseudo-true difference is 0 by symmetry; the small negative values (about $-0.04$) reflect simulation error in the single large trial (standard error about 0.025 months). Rejection: probability that the conventional rule declares benefit, from equation~(\ref{M-eq:rejapprox}); for alternatives this is power. --: pseudo-true value on the boundary of the parameter space (log-normal limit), where the proposition does not apply.}\label{tab:pseudotrue_full}\\
\toprule
Scenario & Model & $\Delta^*_{18}$ & $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$ & $n=15$ & $n=50$ & $n=200$\\
\midrule
\endfirsthead
\toprule
Scenario & Model & $\Delta^*_{18}$ & $\sigma_{\mathrm{post}}/\sigma_{\mathrm{samp}}$ & $n=15$ & $n=50$ & $n=200$\\
\midrule
\endhead
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{longtable}
\end{small}
""")

# values for the text
gg = ["qteg", "gg025", "gg075", "gam", "ggfree"]
n3 = [r["N3"]["models"][m]["delta_star"] for m in gg]
sd = [(r[s]["models"][m]["v_model"] / r[s]["models"][m]["v_sandwich"]) ** 0.5 for s in ["N3", "N4"] for m in ORDER if not bad(r[s]["models"][m])]
vals = {
    "N3GG": f"{min(n3):.2f}--{max(n3):.2f}",
    "SDLO": f"{min(sd):.2f}", "SDHI": f"{max(sd):.2f}",
    "N3Q15": f"{r['N3']['models']['qteg']['pred_reject_15']:.3f}",
    "N3Q50": f"{r['N3']['models']['qteg']['pred_reject_50']:.3f}",
    "N3Q200": f"{r['N3']['models']['qteg']['pred_reject_200']:.3f}",
}
for sc in ["A8", "U11"]:
    e = r[sc]["models"]["ggfree"]
    vals[f"EFF{sc}"] = f"{100 * (1 - e['v_fixed'] / e['v_free']):.1f}"
    vals[f"RAT{sc}"] = f"{e['rmse_ratio_fixed_over_free']:.4f}"
    vals[f"PSTAR{sc}"] = f"{e['p_star']:.3f}"
    vals[f"VEFF{sc}"] = f"{e['dlogp_component']:.3f}"
json.dump(vals, open(f"{MS}/posthoc/pt_values.json", "w"), indent=1)
print(json.dumps(vals, indent=1))
