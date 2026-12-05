"""Figures (PNG) and LaTeX tables for the four trial analyses.

    python figures52_real.py [realdata_dir] [out_dir]

Reads results_<trial>.json and curves_<trial>.npz written by realdata52.py.  Same visual system as the
simulation figures: Okabe-Ito colours with line styles as secondary encoding, the same colour for a method in
every figure, control arm grey/dashed and experimental arm blue/solid, one shared legend per figure.
Main-text forest plots show the ten primary models; the targeted variants (arm-specific and centred power)
are reported in the tables.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

RD = sys.argv[1] if len(sys.argv) > 1 else "realdata"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures_real"
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
TRIALS = ["gastric", "ncog", "colon", "colon_rfs"]
TITLE = dict(gastric="GTSG gastric cancer, OS", ncog="NCOG head and neck cancer, OS", colon="NCCTG colon cancer, OS",
             colon_rfs="NCCTG colon cancer, RFS")
ARM = {"A": ("#555555", "--"), "B": ("#0072B2", "-")}
MSTYLE = {"qteg": ("#0072B2", "-"), "ggfree": ("#D55E00", "--"), "gam": ("#E69F00", "-."), "weib": ("#56B4E9", ":"),
          "lnorm": ("#009E73", (0, (5, 1.5))), "llogis": ("#CC79A7", (0, (3, 1, 1, 1)))}
LABEL = dict(qteg="QTEG (p = 1/2)", gg025="GG, p = 0.25", gg075="GG, p = 0.75", gam="Gamma (p = 1)", ggfree="GG, free p",
             ggarm="GG, arm-specific p", ggc010="GG centred, SD 0.10", ggc025="GG centred, SD 0.25",
             ggc050="GG centred, SD 0.50", weib="Weibull", lnorm="Log-normal", llogis="Log-logistic",
             pe_q="PE, quartile cuts", pe_fix="PE, fixed cuts", rp="Royston-Parmar", km="Kaplan-Meier")
ORDER = ["qteg", "gg025", "gg075", "gam", "ggfree", "ggarm", "ggc010", "ggc025", "ggc050", "weib", "lnorm",
         "llogis", "pe_q", "pe_fix", "rp", "km"]
FOREST = ["qteg", "gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis", "pe_q", "rp", "km"]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13.5, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})



def load():
    R, Cv = {}, {}
    for t in TRIALS:
        p = os.path.join(RD, f"results_{t}.json")
        if os.path.exists(p):
            R[t] = json.load(open(p)); Cv[t] = np.load(os.path.join(RD, f"curves_{t}.npz"))
    return R, Cv


def grid4(n, h=7.6):
    fig, ax = plt.subplots(2, 2, figsize=(11, h)); return fig, ax.ravel()[:n]


def save(fig, name, top=None, handles=None, ncol=None):
    if handles:
        fig.tight_layout(rect=(0, 0, 1, top)); fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top),
                                                         ncol=ncol or len(handles), handlelength=2.6, columnspacing=1.4)
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ", name)


def arm_legend(ax, R, t, loc="upper right"):
    h = [Line2D([], [], color=ARM[a][0], ls=ARM[a][1], lw=2, label=R[t]["arms"][a]) for a in "AB"]
    ax.legend(handles=h, loc=loc, fontsize=11.1, title="Arm", title_fontsize=14.4)


def method_handles(extra=()):
    return [Line2D([], [], color=c, ls=ls, lw=2, label=LABEL[m]) for m, (c, ls) in MSTYLE.items()] + list(extra)


def fig_survival(R, Cv):
    fig, axs = grid4(len(R))
    for ax, t in zip(axs, R):
        c = Cv[t]; g = c["grid"]
        for arm in "AB":
            col, ls = ARM[arm]
            ax.step(c[f"km_t_{arm}"], c[f"km_S_{arm}"], where="post", color=col, lw=0.9, alpha=0.8)
            q = c[f"qteg__S{arm}"]
            ax.plot(g, q[1], color=col, lw=2, ls=ls); ax.fill_between(g, q[0], q[2], color=col, alpha=0.13, lw=0)
        ax.set_title(TITLE[t]); ax.set_xlabel("Months"); ax.set_ylabel("Survival probability"); ax.set_ylim(0, 1.02)
        arm_legend(ax, R, t)
    key = [Line2D([], [], color="#333333", lw=0.9, drawstyle="steps-post", label="Kaplan-Meier (step)"),
           Line2D([], [], color="#333333", lw=2, label="QTEG posterior mean"),
           Patch(color="#333333", alpha=0.15, label="QTEG 95% interval")]
    save(fig, "FigR1_survival_qteg_vs_km.png", top=0.95, handles=key)


def _log_hr_axis(ax):
    ax.set_yscale("log"); ticks = [0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 5]
    lo, hi = ax.get_ylim(); ax.yaxis.set_major_locator(FixedLocator([v for v in ticks if lo <= v <= hi]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g")); ax.yaxis.set_minor_locator(NullLocator())


def fig_hr(R, Cv):
    fig, axs = grid4(len(R))
    for ax, t in zip(axs, R):
        c = Cv[t]; g = c["grid"]; keep = (g >= 1) & (g <= max(R[t]["standard"]["maxfu_A"], R[t]["standard"]["maxfu_B"]))
        for m, (col, ls) in MSTYLE.items():
            k = f"{m}__HR"
            if k in c:
                q = c[k]; ax.plot(g[keep], q[1][keep], color=col, ls=ls, lw=1.8)
                if m == "qteg":
                    ax.fill_between(g[keep], q[0][keep], q[2][keep], color=col, alpha=0.12, lw=0)
        ax.axhline(R[t]["standard"]["cox_hr"][0], color="#333333", lw=1.0, ls=(0, (1, 2)))
        ax.axhline(1, color="#999999", lw=0.7)
        _log_hr_axis(ax); ax.set_title(TITLE[t]); ax.set_xlabel("Months"); ax.set_ylabel("Hazard ratio, B vs A (log scale)")
    extra = [Patch(color="#0072B2", alpha=0.15, label="QTEG 95% interval"),
             Line2D([], [], color="#333333", lw=1.0, ls=(0, (1, 2)), label="Cox HR")]
    save(fig, "FigR2_hazard_ratio.png", top=0.92, handles=method_handles(extra), ncol=4)


def fig_drmst(R, Cv):
    fig, axs = grid4(len(R))
    for ax, t in zip(axs, R):
        c = Cv[t]; g = c["grid"]
        for m, (col, ls) in MSTYLE.items():
            k = f"{m}__dRMST"
            if k in c:
                q = c[k]; ax.plot(g, q[1], color=col, ls=ls, lw=1.8)
                if m == "qteg":
                    ax.fill_between(g, q[0], q[2], color=col, alpha=0.12, lw=0)
        taus = sorted(float(k.split("_")[-1]) for k in R[t]["standard"] if k.startswith("km_drmst_"))
        km = [R[t]["standard"][f"km_drmst_{x:g}"] for x in taus]
        ax.errorbar(taus, [v[0] for v in km], yerr=[[v[0] - v[1] for v in km], [v[2] - v[0] for v in km]],
                    fmt="o", color="#000000", ms=4, capsize=2.5, lw=1.0)
        ax.axhline(0, color="#999999", lw=0.7); ax.axvline(R[t]["tau"], color="#333333", lw=0.8, ls=":")
        ax.set_title(TITLE[t]); ax.set_xlabel("Horizon (months)"); ax.set_ylabel("RMST difference, B - A (months)")
    extra = [Patch(color="#0072B2", alpha=0.15, label="QTEG 95% interval"),
             Line2D([], [], color="#000000", marker="o", ls="none", label="Kaplan-Meier (95% CI)"),
             Line2D([], [], color="#333333", lw=0.8, ls=":", label="Prespecified horizon")]
    save(fig, "FigR3_rmst_difference.png", top=0.92, handles=method_handles(extra), ncol=5)


def _forest(ax, rows, ref=None):
    y = np.arange(len(rows))[::-1]
    for yi, (lab, mu, lo, hi, m) in zip(y, rows):
        col = "#0072B2" if m == "qteg" else "#000000" if m == "km" else "#777777"
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.8 if m in ("qteg", "km") else 1.3)
        ax.plot(mu, yi, "s" if m == "km" else "o", color=col, ms=5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=11.1)
    for lab in ax.get_yticklabels():
        if lab.get_text() == LABEL["qteg"]:
            lab.set_color("#0072B2"); lab.set_fontweight("bold")
    ax.grid(axis="y", visible=False)


def fig_forest(R):
    fig, axs = grid4(len(R), h=8)
    for ax, t in zip(axs, R):
        key = f"drmst_{R[t]['tau']:g}"
        rows = [(LABEL[m], v["mean"], v["lo"], v["hi"], m) for m in FOREST
                for v in [R[t]["models"].get(m, {}).get(key)] if v and np.isfinite(v.get("mean", np.nan))]
        _forest(ax, rows); ax.axvline(0, color="#999999", lw=0.7)
        ax.set_title(f"{TITLE[t]}\nRMST difference at {R[t]['tau']:g} months")
        ax.set_xlabel("RMST difference, B - A (months, 95% interval)")
    save(fig, "FigR4_forest_rmst.png")


def fig_elpd(R):
    fig, axs = grid4(len(R), h=7.4)
    for ax, t in zip(axs, R):
        mc = R[t]["model_comparison"]
        rows = [(LABEL[m], mc[m]["qteg_minus"]["d"], mc[m]["qteg_minus"]["se"], m) for m in FOREST if m in mc and m != "qteg"]
        y = np.arange(len(rows))[::-1]
        for yi, (lab, d, se, m) in zip(y, rows):
            col = "#0072B2" if d - 1.96 * se > 0 else "#D55E00" if d + 1.96 * se < 0 else "#777777"
            ax.plot([d - 1.96 * se, d + 1.96 * se], [yi, yi], color=col, lw=1.6); ax.plot(d, yi, "o", color=col, ms=5)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=11.1); ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(TITLE[t]); ax.set_xlabel("ELPD difference, QTEG minus model (95% interval)"); ax.grid(axis="y", visible=False)
    key = [Line2D([], [], color="#0072B2", marker="o", lw=1.6, label="QTEG predicts better"),
           Line2D([], [], color="#777777", marker="o", lw=1.6, label="No clear difference"),
           Line2D([], [], color="#D55E00", marker="o", lw=1.6, label="Comparator predicts better")]
    save(fig, "FigR5_elpd_qteg_minus.png", top=0.94, handles=key)


def fig_agreement(R):
    fig, axs = grid4(len(R), h=8)
    for ax, t in zip(axs, R):
        a = R[t]["agreement_full_followup"]; km = a["km_full"]
        rows = [(LABEL[m], v["mean"], v["lo"], v["hi"], m) for m in FOREST if m != "km"
                for v in [a.get(m)] if isinstance(v, dict) and "mean" in v]
        ax.axvspan(km["lo"], km["hi"], color="#999999", alpha=0.18, lw=0); ax.axvline(km["mean"], color="#333333", lw=1.1)
        _forest(ax, rows)
        ax.set_title(f"{TITLE[t]}\ndata cut at {trunc_of(t)} months, predicted to {horizon_of(t)} months")
        ax.set_xlabel("RMST difference at the horizon (months)")
    key = [Patch(color="#999999", alpha=0.3, label="Kaplan-Meier with full follow-up (95% CI)"),
           Line2D([], [], color="#0072B2", marker="o", lw=1.8, label="QTEG prediction"),
           Line2D([], [], color="#777777", marker="o", lw=1.3, label="Comparator predictions")]
    save(fig, "FigR6_agreement_full_followup.png", top=0.95, handles=key)


def trunc_of(t):
    return dict(gastric=24, ncog=18, colon=36, colon_rfs=24)[t]


def horizon_of(t):
    return dict(gastric=60, ncog=36, colon=96, colon_rfs=60)[t]


def fig_ppc(R, Cv):
    fig, axs = grid4(len(R))
    for ax, t in zip(axs, R):
        c = Cv[t]; gp = c["gridp"]
        for arm in "AB":
            if f"ppc_qteg_{arm}" not in c:
                continue
            col, _ = ARM[arm]; b = c[f"ppc_qteg_{arm}"]
            ax.fill_between(gp, b[0], b[2], color=col, alpha=0.18, lw=0)
            ax.step(c[f"km_t_{arm}"], c[f"km_S_{arm}"], where="post", color=col, lw=1.3)
        ax.set_title(TITLE[t]); ax.set_xlabel("Months"); ax.set_ylabel("Survival probability"); ax.set_ylim(0, 1.02)
        arm_legend(ax, R, t)
    key = [Line2D([], [], color="#333333", lw=1.3, drawstyle="steps-post", label="Observed Kaplan-Meier"),
           Patch(color="#333333", alpha=0.2, label="QTEG 95% posterior predictive band")]
    save(fig, "FigR7_posterior_predictive.png", top=0.95, handles=key)


def fig_peaks(R, Cv):
    fig, axs = grid4(len(R))
    for ax, t in zip(axs, R):
        c = Cv[t]; g = c["grid"]; fu = max(R[t]["standard"]["maxfu_A"], R[t]["standard"]["maxfu_B"]); keep = (g > 0.5) & (g <= fu)
        for arm in "AB":
            col, ls = ARM[arm]; q = c[f"qteg__h{arm}"]
            ax.plot(g[keep], q[1][keep], color=col, ls=ls, lw=2); ax.fill_between(g[keep], q[0][keep], q[2][keep], color=col, alpha=0.13, lw=0)
        pk = R[t]["models"]["qteg"]["peaks"]
        ax.set_title(f"{TITLE[t]}\nPr(hazard peak in both arms) = {pk['pkAB']:.2f}")
        ax.set_xlabel("Months"); ax.set_ylabel("Hazard (per month)"); arm_legend(ax, R, t, loc="best")
    key = [Line2D([], [], color="#333333", lw=2, label="QTEG hazard, posterior mean"),
           Patch(color="#333333", alpha=0.15, label="95% interval")]
    save(fig, "FigR8_qteg_hazards.png", top=0.95, handles=key)


# ------------------------------------------------------------------ LaTeX tables
def f(x, d=2):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def ci(v, d=2):
    return "--" if not v or not np.isfinite(v.get("mean", np.nan)) else f"{v['mean']:.{d}f} ({v['lo']:.{d}f}, {v['hi']:.{d}f})"


def write(name, body, caption, cols):
    tex = ("\\begin{table}[ht]\n\\centering\n\\caption{" + caption + "}\n\\label{tab:" + name + "}\n"
           "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}{" + cols + "}\n\\toprule\n" + body +
           "\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n")
    open(os.path.join(OUT, "tables", name + ".tex"), "w").write(tex); print("  ", name + ".tex")


def tables(R):
    T = list(R)
    hdr = "Quantity & " + " & ".join(TITLE[t] for t in T) + " \\\\\n\\midrule\n"
    rows = []
    s = {t: R[t]["standard"] for t in T}
    rows.append("Patients (A / B) & " + " & ".join(f"{s[t]['n_A']} / {s[t]['n_B']}" for t in T))
    rows.append("Events (A / B) & " + " & ".join(f"{s[t]['events_A']} / {s[t]['events_B']}" for t in T))
    rows.append("Log-rank $p$ & " + " & ".join(f"{s[t]['logrank_p']:.3g}" for t in T))
    rows.append("MaxCombo $p$ & " + " & ".join(f"{s[t]['maxcombo_p']:.3g}" for t in T))
    rows.append("Cox HR (95\\% CI) & " + " & ".join(f"{s[t]['cox_hr'][0]:.2f} ({s[t]['cox_hr'][1]:.2f}, {s[t]['cox_hr'][2]:.2f})" for t in T))
    rows.append("PH test $p$ (treatment $\\times \\log t$) & " + " & ".join(f"{s[t]['ph_test_p']:.3g}" for t in T))
    write("trials_standard", hdr + " \\\\\n".join(rows) + " \\\\\n", "Standard analyses of the four trial endpoints.", "l" + "c" * len(T))
    hdr = "Method & " + " & ".join(f"{TITLE[t]} ($\\tau$ = {R[t]['tau']:g})" for t in T) + " \\\\\n\\midrule\n"
    rows = [LABEL[m] + " & " + " & ".join(ci(R[t]["models"].get(m, {}).get(f"drmst_{R[t]['tau']:g}")) for t in T) for m in ORDER]
    write("trials_drmst", hdr + " \\\\\n".join(rows) + " \\\\\n",
          "RMST difference (B $-$ A, months) at the prespecified horizon $\\tau$, posterior mean (95\\% interval); Royston--Parmar and Kaplan--Meier: estimate (95\\% CI).",
          "l" + "c" * len(T))
    hdr = "Model & " + " & ".join(TITLE[t] for t in T) + " \\\\\n\\midrule\n"
    def el(t, m):
        v = R[t]["model_comparison"].get(m)
        if not v:
            return "--"
        if m == "qteg":
            return f"0 [{v['stacking']:.2f}]"
        return f"{v['qteg_minus']['d']:.1f} ({v['qteg_minus']['se']:.1f}) [{v['stacking']:.2f}]"
    rows = [LABEL[m] + " & " + " & ".join(el(t, m) for t in T) for m in ORDER if m in R[T[0]]["model_comparison"]]
    write("trials_elpd", hdr + " \\\\\n".join(rows) + " \\\\\n",
          "PSIS-LOO ELPD difference, QTEG minus model (SE) [stacking weight]. Positive values favour QTEG.", "l" + "c" * len(T))
    hdr = "Quantity & " + " & ".join(TITLE[t] for t in T) + " \\\\\n\\midrule\n"
    d = {t: R[t].get("quadratic_diagnostic", {}) for t in T}
    med = lambda v: "--" if not v else f"{v['median']:.2f} ({v['lo']:.2f}, {v['hi']:.2f})"
    rows = ["Posterior median of $p$ (95\\% interval) & " + " & ".join(med(d[t].get("p")) for t in T),
            "$D_Q = \\Pr(0.4 < p < 0.6 \\mid \\mathcal{D})$ & " + " & ".join(f(d[t].get("D_Q"), 3) for t in T),
            "$B_Q$ (prior-adjusted odds) & " + " & ".join(f(d[t].get("B_Q"), 2) for t in T)]
    write("trials_quadratic_diagnostic", hdr + " \\\\\n".join(rows) + " \\\\\n",
          f"Quadratic-restriction diagnostic from the common free-power generalized gamma model (prior probability $\\pi_Q$ = {d[T[0]].get('pi_Q', 0):.4f}).",
          "l" + "c" * len(T))
    hdr = "Method & " + " & ".join(f"{TITLE[t]} ({trunc_of(t)} $\\to$ {horizon_of(t)} mo)" for t in T) + " \\\\\n\\midrule\n"
    rows = ["Kaplan--Meier, full follow-up & " + " & ".join(ci(R[t]["agreement_full_followup"]["km_full"]) for t in T)]
    rows += [LABEL[m] + " & " + " & ".join(ci(R[t]["agreement_full_followup"].get(m)) for t in T)
             for m in ORDER if m not in ("km", "pe_fix")]
    write("trials_agreement", hdr + " \\\\\n".join(rows) + " \\\\\n",
          "Agreement with full follow-up: RMST difference at the horizon predicted from data censored at the earlier time, against the full-follow-up Kaplan--Meier estimate.",
          "l" + "c" * len(T))


if __name__ == "__main__":
    R, Cv = load()
    if not R:
        sys.exit(f"no results in {RD}")
    fig_survival(R, Cv); fig_hr(R, Cv); fig_drmst(R, Cv); fig_forest(R); fig_elpd(R); fig_agreement(R); fig_ppc(R, Cv)
    fig_peaks(R, Cv); tables(R)
