"""Simulation figures (PNG) and LaTeX tables from the aggregated outputs of agg52.py.

    python figs52_sim.py [agg_dir] [out_dir] [validation_dir] [exec_diagnostics.csv]

validation_dir (default "validation") is optional: if it holds validation_summary.csv and validation_rows.csv,
the tail-probability validation figure (FigS7) and table (sim_validation.tex) are made too; if
exec_diagnostics.csv (from `python agg52.py --exec`) exists, the execution table (sim_execution.tex) is made.

Main paper (Fig1-Fig7): one message per figure, at most six methods, one shared legend.
Supplement (FigS1-FigS6): the full grids behind the main figures.
Colours: Okabe-Ito (colour-blind safe), with markers/line styles as secondary encoding; the same method always
has the same colour.  Heatmaps use a diverging blue-grey-red scale centred at a ratio of 1.
Needs only the small files in agg_dir (CSV + decisions.json).
"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, FixedLocator

AGG = sys.argv[1] if len(sys.argv) > 1 else "agg"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures_sim"
VAL = sys.argv[3] if len(sys.argv) > 3 else "validation"
EXEC = sys.argv[4] if len(sys.argv) > 4 else "exec_diagnostics.csv"
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13.5, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

STY = {  # colour, line style, marker -- fixed per method across every figure
    "qteg":   ("#0072B2", "-",  "o"), "ggfree": ("#D55E00", "--", "s"), "gam":  ("#E69F00", "-.", "^"),
    "gg025":  ("#56B4E9", ":",  "v"), "gg075":  ("#CC79A7", ":",  "D"), "weib": ("#56B4E9", ":",  "v"),
    "lnorm":  ("#009E73", "--", "D"), "llogis": ("#CC79A7", "-.", "P"), "pe_q": ("#999999", ":",  "x"),
    "rp":     ("#7A5C00", "--", "*"), "km":     ("#000000", "-",  "."), "tests_lr": ("#666666", (0, (1, 1.5)), None),
    "tests_mc": ("#666666", (0, (5, 2)), None)}
LAB = dict(qteg="QTEG (p = 1/2)", gg025="GG, p = 0.25", gg075="GG, p = 0.75", gam="Gamma (p = 1)", ggfree="GG, free p",
           weib="Weibull", lnorm="Log-normal", llogis="Log-logistic", pe_fix="PE, fixed cuts", pe_q="PE, quartile cuts",
           rp="Royston-Parmar", km="Kaplan-Meier", tests_lr="Log-rank test", tests_mc="MaxCombo test")
CORE = ["qteg", "ggfree", "gam", "lnorm", "rp", "km"]
DIV = LinearSegmentedColormap.from_list("bgr", ["#2166ac", "#92c5de", "#f4f4f4", "#f4a582", "#b2182b"])
NS = [15, 30, 50, 100, 200]
MAIN_SCEN = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A12", "U1", "U2", "U3", "U4", "U11", "U12"]


# ------------------------------------------------------------------ helpers
def read(name):
    p = os.path.join(AGG, name)
    if not os.path.exists(p):
        return []
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if v not in ("", None) else np.nan
            except ValueError:
                pass
    return rows


def sel(rows, **kw):
    return [r for r in rows if all((r.get(k) == v) if not isinstance(v, (list, tuple, set)) else (r.get(k) in v)
                                   for k, v in kw.items())]


def one(rows, **kw):
    r = sel(rows, **kw)
    return r[0] if r else None


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("  ", name)


def plot_m(ax, x, y, m, **kw):
    c, ls, mk = STY[m]
    ax.plot(x, y, color=c, ls=ls, marker=mk, ms=4.5 if mk not in ("*", ".") else 7, lw=1.6, label=LAB[m], **kw)


def n_axis(ax, label=True):
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(FixedLocator(NS)); ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlim(13, 230)
    if label:
        ax.set_xlabel("Patients per arm")


def legend_top(fig, methods, ncol=None, y=1.0, extra=()):
    h = [Line2D([], [], color=STY[m][0], ls=STY[m][1], marker=STY[m][2], ms=5, lw=1.6, label=LAB[m]) for m in methods]
    h += list(extra)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(h), handlelength=2.6,
               columnspacing=1.4)


def cell_short(lbl):
    p = lbl.split(":")
    s = f"{p[1]}, n = {p[2][1:].split('/')[0]}"
    return s + (f", L = {p[3][1:]}" if len(p) > 3 and p[3].startswith("L") else "")


# ================================================================== MAIN FIGURES
def fig1_type1(rej):
    """Conventional vs calibrated type I error in four nulls (20% censoring)."""
    nulls = [("N1", "null_eval", "N1: identical Weibull arms"), ("N3", "null_eval", "N3: crossing hazards (abrupt)"),
             ("N4", "null_eval", "N4: crossing hazards (smooth)"), ("U13", "u13", "U13: crossing, not used to calibrate")]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    for j, (s, sub, title) in enumerate(nulls):
        for i, rule in enumerate(("rej_conv", "rej_cal")):
            ax = axs[i, j]
            for m in CORE:
                rr = sorted([r for r in sel(rej, sub=sub, scen=s, method=m, setting=20.0) if r["nA"] == r["nB"]], key=lambda r: r["nA"])
                if rr:
                    plot_m(ax, [r["nA"] for r in rr], [r[rule] for r in rr], m)
            ax.axhline(0.025, color="#333333", lw=0.9, ls=":")
            n_axis(ax, label=(i == 1))
            if i == 0:
                ax.set_title(title)
            ax.set_ylim(0, None)
        axs[0, j].set_ylim(0, max(0.06, axs[0, j].get_ylim()[1]))
        axs[1, j].set_ylim(0, 0.04)
    axs[0, 0].set_ylabel("Type I error\nconventional rule (0.975)"); axs[1, 0].set_ylabel("Type I error\ncalibrated rule")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    legend_top(fig, CORE, y=0.93, extra=[Line2D([], [], color="#333333", ls=":", lw=0.9, label="Nominal 0.025")])
    save(fig, "Fig1_type1_error.png")


def fig2_heat(perf, fname="Fig2_rmse_ratio_heatmap.png"):
    """RMSE of QTEG divided by the RMSE of the best of 11 comparators in the same cell (RMST difference at 18 months).
    Each cell also names that best comparator, so the reader sees what QTEG is measured against."""
    M = ["gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis", "pe_fix", "pe_q", "rp", "km"]
    SHORT = dict(gg025="p=0.25", gg075="p=0.75", gam="Gamma", ggfree="GG free", weib="Weibull", lnorm="LogN",
                 llogis="LogL", pe_fix="PE fix", pe_q="PE q", rp="RP", km="KM")
    g = defaultdict(dict)
    for r in perf:
        if r["estimand"] == "d18" and r["sub"] == "main" and r["extrap"] == 0 and r["nA"] == r["nB"]:
            g[(r["scen"], r["nA"], r["setting"])][r["method"]] = r["rmse"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 9.2), sharey=True)
    ims = None
    for ax, st in zip(axs, (20.0, 40.0)):
        Z = np.full((len(MAIN_SCEN), len(NS)), np.nan); B = {}
        for i, s in enumerate(MAIN_SCEN):
            for j, n in enumerate(NS):
                d = g.get((s, float(n), st))
                if d and "qteg" in d:
                    best = min((v, m) for m, v in d.items() if m in M and np.isfinite(v))
                    Z[i, j] = d["qteg"] / best[0]; B[(i, j)] = best[1]
        ims = ax.imshow(Z, cmap=DIV, norm=TwoSlopeNorm(vmin=0.8, vcenter=1.0, vmax=1.25), aspect="auto")
        for (i, j), m in B.items():
            col = "white" if Z[i, j] > 1.17 else "black"
            ax.text(j, i - 0.13, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=11.2, color=col)
            ax.text(j, i + 0.24, SHORT[m], ha="center", va="center", fontsize=8.3, color=col, alpha=0.85)
        ax.set_xticks(range(len(NS))); ax.set_xticklabels(NS); ax.set_xlabel("Patients per arm")
        ax.set_title(f"{int(st)}% censoring"); ax.grid(False); ax.axhline(11.5, color="white", lw=3)
    axs[0].set_yticks(range(len(MAIN_SCEN))); axs[0].set_yticklabels(MAIN_SCEN)
    fig.subplots_adjust(left=0.06, right=0.86, bottom=0.11, top=0.95, wspace=0.08)
    cax = fig.add_axes([0.885, 0.2, 0.018, 0.65]); cb = fig.colorbar(ims, cax=cax)
    cb.set_label("RMSE(QTEG) / RMSE(best comparator in that cell)\n< 1: QTEG better;  > 1: the named comparator better")
    fig.text(0.46, 0.015, "Small text: the comparator with the lowest RMSE in that cell, chosen from GG p = 0.25 and 0.75, gamma, "
             "free-power GG, Weibull,\nlog-normal (LogN), log-logistic (LogL), piecewise exponential (PE), Royston-Parmar (RP) "
             "and Kaplan-Meier (KM).", ha="center", fontsize=11.1, color="#444444")
    save(fig, fname)


def fig3_criteria(dec):
    """All prespecified efficiency criteria in one forest plot on a shared axis."""
    spec = [("C1", "C1  QTEG vs best comparator (restriction wrong)"),
            ("C3a", "C3a  QTEG vs other fixed powers (restriction correct)"),
            ("C3b", "C3b  QTEG vs other fixed powers (restriction wrong)"),
            ("C3c", "C3c  QTEG vs free-power GG"),
            ("C2", "C2  Extrapolation to 60 months")]
    rows, y, ticks, heads = [], 0, [], []
    for k, t in spec:
        if k not in dec:
            continue
        d = dec[k]; verdict = "met" if d.get("met") else "not met"
        heads.append((y, f"{t}   [mean {d['mean_R']:.3f} ({d['mean_R_lo']:.3f}, {d['mean_R_hi']:.3f}); {verdict}]"))
        y += 1
        for c in d["cells"]:
            rows.append((y, c)); ticks.append((y, cell_short(c["cell"]))); y += 1
        y += 0.6
    fig, ax = plt.subplots(figsize=(9, 0.2 * y + 1.0))
    ax.axvspan(0.95, 1.05, color="#f2f2f2", zorder=0)
    ax.axvline(1.0, color="#333333", lw=0.9)
    for yy, c in rows:
        col = "#0072B2" if c["R"] < 1 else "#D55E00"
        ax.plot([c["R_lo"], c["R_hi"]], [yy, yy], color=col, lw=2); ax.plot(c["R"], yy, "o", color=col, ms=4.5)
        if c.get("best_comparator") != "ggfree":
            ax.text(c["R_hi"] + 0.0015, yy, LAB.get(c.get("best_comparator", ""), c.get("best_comparator", "")), va="center",
                    fontsize=9.8, color="#666666")
    for yy, t in heads:
        ax.text(0.9805, yy, t, va="center", fontsize=11.4, fontweight="bold")
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=10.4)
    ax.set_ylim(y - 0.4, -0.8); ax.set_xlim(0.98, 1.07); ax.grid(axis="y", visible=False)
    ax.set_xlabel("RMSE ratio, 95% paired-bootstrap interval (< 1 favours QTEG); grey text = best comparator")
    fig.tight_layout(); save(fig, "Fig3_decision_criteria.png")


def fig4_biasvar(perf):
    """Why the restriction does not pay off: RMSE relative to Kaplan-Meier and bias, restriction correct vs wrong."""
    meth = ["qteg", "ggfree", "gam", "gg025", "lnorm", "km"]
    cases = [("A8", "A8: QTEG correctly specified"), ("U11", "U11: QTEG correctly specified"),
             ("U2", "U2: log-normal truth (restriction wrong)")]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex=True)
    for j, (s, t) in enumerate(cases):
        km = {r["nA"]: r["rmse"] for r in sel(perf, sub="main", scen=s, setting=20.0, estimand="d18", method="km") if r["nA"] == r["nB"]}
        for m in meth:
            rr = sorted([r for r in sel(perf, sub="main", scen=s, setting=20.0, estimand="d18", method=m) if r["nA"] == r["nB"]],
                        key=lambda r: r["nA"])
            if not rr:
                continue
            x = [r["nA"] for r in rr]
            plot_m(axs[0, j], x, [r["rmse"] / km[r["nA"]] for r in rr], m)
            plot_m(axs[1, j], x, [r["bias"] for r in rr], m)
        axs[0, j].set_title(t); axs[0, j].axhline(1, color="#333333", lw=0.8)
        axs[1, j].axhline(0, color="#333333", lw=0.8)
        n_axis(axs[0, j], label=False); n_axis(axs[1, j])
    axs[0, 0].set_ylabel("RMSE relative to Kaplan-Meier"); axs[1, 0].set_ylabel("Bias (months)")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); legend_top(fig, meth, y=0.93)
    save(fig, "Fig4_bias_variance.png")


def fig5_power(rej):
    """Power under the calibrated rule (20% censoring), four scenarios."""
    scen = [("A1", "A1: delayed proportional effect"), ("A8", "A8: QTEG truth"), ("U2", "U2: log-normal, waning effect"),
            ("U11", "U11: QTEG truth")]
    meth = CORE + ["tests_lr"]
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.9), sharey=True)
    for ax, (s, t) in zip(axs, scen):
        for m in meth:
            key = "rej_conv" if m.startswith("tests") else "rej_cal"
            rr = sorted([r for r in sel(rej, sub="main", scen=s, method=m, setting=20.0) if r["nA"] == r["nB"]], key=lambda r: r["nA"])
            if rr:
                plot_m(ax, [r["nA"] for r in rr], [r[key] for r in rr], m)
        ax.set_title(t); n_axis(ax); ax.set_ylim(0, 1)
    axs[0].set_ylabel("Probability of declaring benefit")
    fig.tight_layout(rect=(0, 0, 1, 0.86)); legend_top(fig, meth, y=0.87)
    save(fig, "Fig5_power_calibrated.png")


def fig6_diagnostic(diag):
    """Cost of fixing p = 1/2 as a function of the posterior evidence D_Q (n = 100 and 200)."""
    cases = [("A8", "A8: p = 1/2 true"), ("U2", "U2: log-normal truth"), ("U6", "U6: true p = 0.25")]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9))
    for ax, (s, t) in zip(axs, cases):
        for n, col, mk in ((100.0, "#0072B2", "o"), (200.0, "#D55E00", "s")):
            rr = sorted([r for r in sel(diag, scen=s, nA=n, setting=20.0) if isinstance(r["dq_lo"], float)], key=lambda r: r["dq_mid"])
            if rr:
                ax.errorbar([r["dq_mid"] for r in rr], [r["g"] for r in rr], yerr=[1.96 * r["g_se"] for r in rr], color=col,
                            marker=mk, ms=4.5, lw=1.4, capsize=2.5, label=f"n = {n:g} per arm")
        ax.axhline(0, color="#333333", lw=0.8); ax.set_title(t)
        ax.set_xlabel(r"$D_Q$ = Pr(0.4 < p < 0.6 | data), decile mean"); ax.set_xlim(0, 0.6)
    axs[0].set_ylabel("Extra squared error of QTEG\nover free-power GG (months$^2$)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=2)
    save(fig, "Fig6_quadratic_diagnostic.png")


def fig7_peaks(pk, dec):
    """Hazard-shape inference: false peaks under monotone hazards and identification under unimodal hazards."""
    meth = ["qteg", "ggfree", "gam", "weib", "lnorm", "llogis"]
    groups = [("False peak, true hazards monotone", [("N1", "N1"), ("A1", "A1")], "fp"),
              ("Both peaks identified, true hazards unimodal", [("U1", "U1"), ("U2", "U2"), ("U4", "U4"), ("U8", "U8"),
                                                                ("U9", "U9"), ("U11", "U11")], "id")]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw=dict(width_ratios=[1, 2.4]), sharey=True)
    w = 0.13
    fp = dec.get("S2", {}).get("false_peak", {})
    for ax, (title, scen, kind) in zip(axs, groups):
        for k, m in enumerate(meth):
            v = []
            for s, _ in scen:
                if kind == "fp":
                    v.append(fp.get(s, {}).get(m, np.nan))
                else:
                    r = one(pk, scen=s, nA=200.0, method=m)
                    v.append(r["identified_both"] if r else np.nan)
            ax.bar(np.arange(len(scen)) + (k - 2.5) * w, v, w * 0.92, color=STY[m][0], label=LAB[m],
                   hatch="//" if m in ("gg025", "weib") else None, edgecolor="white", lw=0.3)
        ax.axhline(0.10 if kind == "fp" else 0.80, color="#333333", lw=0.9, ls=":")
        ax.set_xticks(range(len(scen))); ax.set_xticklabels([s for _, s in scen]); ax.set_title(title); ax.set_ylim(0, 1.02)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Proportion of replicates (n = 200 per arm)")
    h, l = axs[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.87), ncol=6)
    save(fig, "Fig7_hazard_peaks.png")


# ================================================================== COMPACT MAIN-TEXT COMPOSITES
def figM1_calibration(rej):
    """Main Figure 1: why calibration is needed and what it costs (20% censoring)."""
    meth = CORE
    panels = [("N3", "null_eval", "rej_conv", "A. Conventional rule, crossing null N3", (0, None)),
              ("N3", "null_eval", "rej_cal", "B. Calibrated rule, same null", (0, 0.04)),
              ("U13", "u13", "rej_cal", "C. Calibrated rule, null U13 (not used\nto calibrate)", (0, 0.04)),
              ("U2", "main", "rej_cal", "D. Power, calibrated rule (U2)", (0, 1))]
    fig, axs = plt.subplots(1, 4, figsize=(17.5, 4.6))
    for ax, (s, sub, key, title, yl) in zip(axs, panels):
        for m in meth + (["tests_lr"] if s == "U2" else []):
            k = "rej_conv" if m.startswith("tests") else key
            rr = sorted([r for r in sel(rej, sub=sub, scen=s, method=m, setting=20.0) if r["nA"] == r["nB"]], key=lambda r: r["nA"])
            if rr:
                plot_m(ax, [r["nA"] for r in rr], [r[k] for r in rr], m)
        if s != "U2":
            ax.axhline(0.025, color="#333333", lw=0.9, ls=":")
        n_axis(ax); ax.set_title(title, loc="left"); ax.set_ylim(*yl)
    axs[0].set_ylabel("Type I error"); axs[3].set_ylabel("Probability of declaring benefit")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    legend_top(fig, meth + ["tests_lr"], y=0.87, extra=[Line2D([], [], color="#333333", ls=":", lw=0.9, label="Nominal 0.025")])
    save(fig, "Figure1_calibration.png")


def figM4_restriction(pk, dec, diag):
    """Main Figure 4: what fixing p = 1/2 does to hazard shape, and when the data support it."""
    fig = plt.figure(figsize=(17.5, 4.9)); gs = fig.add_gridspec(1, 4, width_ratios=[1.6, 1, 1, 1])
    ax = fig.add_subplot(gs[0]); meth = ["qteg", "ggfree", "gam", "lnorm"]; w = 0.2
    fp = dec.get("S2", {}).get("false_peak", {})
    cats = [("N1", "fp"), ("A1", "fp"), ("U4", "id"), ("U9", "id")]
    for k, m in enumerate(meth):
        v = [fp.get(s, {}).get(m, np.nan) if kind == "fp" else (one(pk, scen=s, nA=200.0, method=m) or {}).get("identified_both", np.nan)
             for s, kind in cats]
        ax.bar(np.arange(len(cats)) + (k - 1.5) * w, v, w * 0.92, color=STY[m][0], label=LAB[m])
    ax.axvline(1.5, color="#999999", lw=0.8)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(["N1", "A1", "U4", "U9"]); ax.set_ylim(0, 1.05)
    ax.text(0.5, 1.02, "false peak\n(monotone truth)", ha="center", va="bottom", fontsize=10.0, transform=ax.get_xaxis_transform())
    ax.text(2.5, 1.02, "both peaks found\n(unimodal truth)", ha="center", va="bottom", fontsize=10.0, transform=ax.get_xaxis_transform())
    ax.set_ylabel("Proportion of replicates (n = 200)"); ax.grid(axis="x", visible=False)
    ax.set_title("A. Hazard-shape inference", loc="left", pad=30)
    h = [Patch(color=STY[m][0], label=LAB[m] + (" (never a peak)" if m == "gam" else "")) for m in meth]
    ax.legend(handles=h, fontsize=10.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1), handlelength=1.2)
    for i, (s, t) in enumerate([("A8", "B. Cost of p = 1/2: A8 (p = 1/2 true)"), ("U2", "C. U2 (log-normal truth)"),
                                ("U6", "D. U6 (true p = 0.25)")]):
        ax = fig.add_subplot(gs[i + 1])
        for n, col, mk in ((100.0, "#0072B2", "o"), (200.0, "#D55E00", "s")):
            rr = sorted([r for r in sel(diag, scen=s, nA=n, setting=20.0) if isinstance(r["dq_lo"], float)], key=lambda r: r["dq_mid"])
            if rr:
                ax.errorbar([r["dq_mid"] for r in rr], [r["g"] for r in rr], yerr=[1.96 * r["g_se"] for r in rr], color=col,
                            marker=mk, ms=4, lw=1.3, capsize=2, label=f"n = {n:g} per arm")
        ax.axhline(0, color="#333333", lw=0.8); ax.set_xlim(0, 0.6); ax.set_title(t, loc="left", pad=30)
        ax.set_xlabel(r"$D_Q$ = Pr(0.4 < p < 0.6 | data)")
        if i == 0:
            ax.set_ylabel("Extra squared error, QTEG\nminus free-power GG"); ax.legend(fontsize=10.4)
    fig.tight_layout(); save(fig, "Figure4_restriction_shape_and_diagnostic.png")


# ================================================================== SUPPLEMENTARY FIGURES
def figS1_type1_all(rej):
    """Type I error, all seven nulls x both censoring levels, calibrated rule (rows = null, cols = censoring)."""
    nulls = [("N1", "null_eval"), ("N2", "null_eval"), ("N3", "null_eval"), ("N4", "null_eval"), ("U0", "null_eval"),
             ("U5", "null_eval"), ("U13", "u13")]
    for rule, nm, ylim in (("rej_conv", "FigS1a_type1_conventional.png", None), ("rej_cal", "FigS1b_type1_calibrated.png", 0.04)):
        fig, axs = plt.subplots(2, 7, figsize=(17, 5.6), sharex=True, sharey="row" if ylim else False)
        for j, (s, sub) in enumerate(nulls):
            for i, st in enumerate((20.0, 40.0)):
                ax = axs[i, j]
                for m in CORE:
                    rr = sorted([r for r in sel(rej, sub=sub, scen=s, method=m, setting=st) if r["nA"] == r["nB"]], key=lambda r: r["nA"])
                    if rr:
                        plot_m(ax, [r["nA"] for r in rr], [r[rule] for r in rr], m)
                ax.axhline(0.025, color="#333333", lw=0.9, ls=":"); n_axis(ax, label=(i == 1))
                if ylim:
                    ax.set_ylim(0, ylim)
                else:
                    ax.set_ylim(0, None)
                if i == 0:
                    ax.set_title(s)
            axs[0, 0].set_ylabel("20% censoring\ntype I error"); axs[1, 0].set_ylabel("40% censoring\ntype I error")
        fig.tight_layout(rect=(0, 0, 1, 0.9)); legend_top(fig, CORE, y=0.9)
        save(fig, nm)


def figS2_power_all(rej):
    scen = ["A1", "A2", "A3", "A6", "A7", "A8", "A9", "A10", "A11", "A12", "U1", "U2", "U4", "U11", "U12"]
    meth = CORE + ["tests_lr", "tests_mc"]
    fig, axs = plt.subplots(3, 5, figsize=(16, 9.2), sharex=True, sharey=True)
    for ax, s in zip(axs.ravel(), scen):
        for m in meth:
            key = "rej_conv" if m.startswith("tests") else "rej_cal"
            rr = sorted([r for r in sel(rej, sub="main", scen=s, method=m, setting=20.0) if r["nA"] == r["nB"]], key=lambda r: r["nA"])
            if rr:
                plot_m(ax, [r["nA"] for r in rr], [r[key] for r in rr], m)
        ax.set_title(s); n_axis(ax, label=False); ax.set_ylim(0, 1)
    for ax in axs[-1]:
        ax.set_xlabel("Patients per arm")
    for ax in axs[:, 0]:
        ax.set_ylabel("Power")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); legend_top(fig, meth, y=0.93)
    save(fig, "FigS2_power_all.png")


def figS3_coverage(perf):
    meth = ["qteg", "ggfree", "gam", "lnorm", "rp", "km"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 6.4), sharey=True)
    for ax, n in zip(axs, (30, 100, 200)):
        for k, m in enumerate(meth):
            xs, ys = [], []
            for i, s in enumerate(MAIN_SCEN):
                r = one(perf, sub="main", scen=s, nA=float(n), nB=float(n), setting=20.0, estimand="d18", method=m)
                if r and np.isfinite(r.get("coverage", np.nan)):
                    xs.append(r["coverage"]); ys.append(i + (k - 2.5) * 0.13)
            c, _, mk = STY[m]; ax.plot(xs, ys, mk, color=c, ms=5 if mk not in ("*", ".") else 8, label=LAB[m], ls="none")
        ax.axvspan(0.93, 0.97, color="#f0f0f0", zorder=0); ax.axvline(0.95, color="#333333", lw=0.8)
        ax.set_title(f"n = {n} per arm"); ax.set_xlim(0.82, 1.0); ax.set_xlabel("Coverage of 95% intervals")
        ax.set_yticks(range(len(MAIN_SCEN))); ax.set_yticklabels(MAIN_SCEN); ax.invert_yaxis()
    fig.tight_layout(rect=(0, 0, 1, 0.92)); legend_top(fig, meth, y=0.92)
    save(fig, "FigS3_coverage.png")


def figS4_decomp(dec_rows):
    contrasts = [("best_parametric_vs_KM", "Best parametric / Kaplan-Meier"),
                 ("best_fixed_power_vs_free", "Best fixed power / free-power GG"),
                 ("QTEG_vs_other_fixed", "QTEG / best other fixed power")]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 6.4), sharey=True)
    for ax, (k, t) in zip(axs, contrasts):
        for n, col, mk, off in ((30.0, "#0072B2", "o", -0.2), (100.0, "#D55E00", "s", 0.0), (200.0, "#009E73", "^", 0.2)):
            for i, s in enumerate(MAIN_SCEN):
                r = one(dec_rows, contrast=k, scen=s, nA=n, setting=20.0)
                if r:
                    ax.plot([r["lo"], r["hi"]], [i + off] * 2, color=col, lw=1.4)
                    ax.plot(r["ratio"], i + off, mk, color=col, ms=4.5, label=f"n = {n:g} per arm" if i == 0 else None)
        ax.axvline(1, color="#333333", lw=0.9); ax.set_title(t)
        ax.set_yticks(range(len(MAIN_SCEN))); ax.set_yticklabels(MAIN_SCEN); ax.invert_yaxis()
        ax.set_xlabel("RMSE ratio (95% interval)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=3)
    save(fig, "FigS4_gain_decomposition.png")


def figS5_sens(sens):
    """Prior sensitivity: RMSE under each sensitivity prior / RMSE under the main prior, same replicates (n = 100)."""
    meth = ["qteg", "ggfree", "gam", "gg025", "gg075", "lnorm"]
    priors = [("tight", "Tight treatment prior"), ("rate_scale", "Rate-scale priors"), ("geom", "Geometry-matched prior")]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 6.0), gridspec_kw=dict(width_ratios=[1, 1, 0.75]))
    for ax, (pr, t) in zip(axs, priors):
        rr = [r for r in sel(sens, prior=pr, nA=100.0) if np.isfinite(r.get("rmse_main_same_reps", np.nan))]
        scen = sorted({r["scen"] for r in rr}, key=lambda s: (s[0], int(s[1:])))
        for k, m in enumerate(meth):
            xs, ys = [], []
            for i, s in enumerate(scen):
                q = one(rr, scen=s, method=m)
                if q:
                    xs.append(q["rmse"] / q["rmse_main_same_reps"]); ys.append(i + (k - 2.5) * 0.12)
            if xs:
                c, _, mk = STY[m]
                ax.plot(xs, ys, mk, color=c, ms=5, ls="none", label=LAB[m],
                        mfc="white" if m in ("gg025", "gg075") else c)
        ax.axvline(1, color="#333333", lw=0.9); ax.set_title(t)
        ax.set_yticks(range(len(scen))); ax.set_yticklabels(scen); ax.invert_yaxis()
        ax.set_xlabel("RMSE ratio: sensitivity / main prior")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=6)
    save(fig, "FigS5_prior_sensitivity.png")


def figS6_extrap(perf):
    M = ["gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis", "pe_fix", "pe_q", "rp"]
    g = defaultdict(dict)
    for r in perf:
        if r["estimand"] == "d60" and r["sub"] in ("extrap", "extrap_pilot") and r["extrap"] == 1:
            g[(r["scen"], r["nA"], r["setting"])][r["method"]] = r["rmse"]
    scen = [s for s in MAIN_SCEN + ["U6", "U7", "U8", "U9", "U10"] if any(k[0] == s for k in g)]
    cols = sorted({(k[1], k[2]) for k in g}, key=lambda x: (x[1], x[0]))
    Z = np.full((len(scen), len(cols)), np.nan)
    for i, s in enumerate(scen):
        for j, c in enumerate(cols):
            d = g.get((s,) + c)
            if d and "qteg" in d:
                Z[i, j] = d["qteg"] / min(v for m, v in d.items() if m in M and np.isfinite(v))
    fig, ax = plt.subplots(figsize=(6.4, 0.36 * len(scen) + 1.8))
    im = ax.imshow(Z, cmap=DIV, norm=TwoSlopeNorm(vmin=0.8, vcenter=1.0, vmax=max(1.25, np.nanmax(Z))), aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=11.1, color="white" if Z[i, j] > 1.17 else "black")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"n = {n:g}\nfollow-up {int(st) - 1000} mo" for n, st in cols])
    ax.set_yticks(range(len(scen))); ax.set_yticklabels(scen); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("RMSE ratio, QTEG / best comparator")
    ax.set_title("RMST difference at 60 months (extrapolated)")
    fig.tight_layout(); save(fig, "FigS6_extrapolation_heatmap.png")


def fig_validation(VD):
    """Supplementary validation table and FigS7 from validation_summary.csv / validation_rows.csv."""
    if not os.path.exists(os.path.join(VD, "validation_summary.csv")):
        print("   (no validation files found in", VD, "- FigS7 and sim_validation.tex skipped)"); return
    S = list(csv.DictReader(open(os.path.join(VD, "validation_summary.csv"))))
    f = lambda v: float(v) if v not in ("", None) else np.nan
    VLAB = dict(LAB, ggarm="GG, arm-specific p", ggc010="GG centred, SD 0.10", ggc025="GG centred, SD 0.25", ggc050="GG centred, SD 0.50")
    ORDER = ["qteg", "gg025", "gg075", "gam", "ggfree", "ggarm", "ggc010", "ggc025", "ggc050", "weib", "lnorm", "llogis", "pe_fix", "pe_q"]
    STRATA = [("all", "All"), ("nulls", "Nulls"), ("small", "Small n"), ("tight", "Tight prior"), ("near", "Near threshold"), ("extreme", "Extreme")]

    # ---------------- table: agreement with the reference decision (resolved datasets), draw / smooth
    rows = []
    for m in ORDER:
        cells = []
        for st, _ in STRATA:
            r = [x for x in S if x["quantity"] == "benefit" and x["stratum"] == st and x["model"] == m]
            cells.append(f"{100 * f(r[0]['A_resolved_draw']):.1f} / {100 * f(r[0]['A_resolved_smooth']):.1f}" if r else "--")
        a = [x for x in S if x["quantity"] == "benefit" and x["stratum"] == "all" and x["model"] == m][0]
        h = [x for x in S if x["quantity"] == "harm" and x["stratum"] == "all" and x["model"] == m][0]
        rows.append(f"{VLAB[m]} & {a['n_resolved']}/{a['n_total']} & " + " & ".join(cells)
                    + f" & {100 * f(h['A_resolved_draw']):.1f} / {100 * f(h['A_resolved_smooth']):.1f}")
    hdr = "Model & Resolved & " + " & ".join(l for _, l in STRATA) + " & Early harm (all)"
    body = hdr + " \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n"
    open(os.path.join(OUT, "tables", "sim_validation.tex"), "w").write(
        "\\begin{table}[ht]\n\\centering\n\\caption{Tail-probability validation: percentage of resolved datasets in which the "
        "benefit decision from the 4,000-draw probability (draw / smooth scale) agrees with the decision from the "
        "importance-sampling reference at the same calibrated threshold. Prespecified levels for the smooth scale: 99\\% overall, "
        "98\\% in the nulls, 95\\% near the threshold.}\n\\label{tab:sim_validation}\n\\begin{adjustbox}{max width=\\textwidth}\n"
        "\\begin{tabular}{lc" + "c" * (len(STRATA) + 1) + "}\n\\toprule\n" + body + "\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n")
    print("   sim_validation.tex")

    # ---------------- figure: agreement by stratum (A) and smooth-approximation error vs skewness (B)
    R = [r for r in csv.DictReader(open(os.path.join(VD, "validation_rows.csv")))
         if r["quantity"] == "benefit" and r["resolved"] == "1" and r.get("err_smooth") not in ("", None)]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]; ms = ["qteg", "ggfree", "gam", "lnorm", "pe_q"]; w = 0.075
    cols = {"qteg": "#0072B2", "ggfree": "#D55E00", "gam": "#E69F00", "lnorm": "#009E73", "pe_q": "#999999"}
    for k, m in enumerate(ms):
        for j, sc in enumerate(("draw", "smooth")):
            y = []
            for st, _ in STRATA:
                r = [x for x in S if x["quantity"] == "benefit" and x["stratum"] == st and x["model"] == m]
                y.append(f(r[0][f"A_resolved_{sc}"]) if r else np.nan)
            x = np.arange(len(STRATA)) + (k - 2) * 2 * w + (j - 0.5) * w
            ax.bar(x, y, w * 0.95, color=cols[m], alpha=0.45 if sc == "draw" else 1.0,
                   label=f"{VLAB[m]}" if sc == "smooth" else None)
    ax.set_ylim(0.8, 1.005); ax.set_xticks(range(len(STRATA))); ax.set_xticklabels([l.replace(" ", "\n") for _, l in STRATA])
    ax.axhline(0.99, color="#333333", ls=":", lw=0.9); ax.axhline(0.95, color="#333333", ls="--", lw=0.8)
    ax.set_ylabel("Decision agreement with reference"); ax.grid(axis="x", visible=False)
    ax.set_title("A. Decision agreement by stratum (pale = draw-based, solid = smooth)", pad=62)
    ax.legend(fontsize=10.4, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=1.2, columnspacing=0.8)
    ax = axs[1]
    sk = np.array([f(r["skew18"]) for r in R]); e = np.array([f(r["err_smooth"]) for r in R]); ed = np.array([f(r["err_draw"]) for r in R])
    ok = np.isfinite(sk) & np.isfinite(e)
    edges = np.quantile(sk[ok], np.linspace(0, 1, 13))
    mid, med, lo, hi, medd, dlo, dhi = [], [], [], [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = ok & (sk >= a) & (sk <= b)
        mid.append(np.median(sk[s])); q = np.quantile(e[s], [0.1, 0.5, 0.9]); lo.append(q[0]); med.append(q[1]); hi.append(q[2])
        medd.append(np.nanmedian(ed[s])); qd = np.nanquantile(ed[s], [0.1, 0.9]); dlo.append(qd[0]); dhi.append(qd[1])
    ax.fill_between(mid, lo, hi, color="#0072B2", alpha=0.18, lw=0, label="Smooth: 10th-90th percentile")
    ax.plot(mid, med, "-o", color="#0072B2", ms=4, label="Smooth: median error")
    ax.plot(mid, medd, "--s", color="#D55E00", ms=4, label="Draw-based: median error")
    ax.plot(mid, dlo, ":", color="#D55E00", lw=1.2, label="Draw-based: 10th and 90th percentiles"); ax.plot(mid, dhi, ":", color="#D55E00", lw=1.2)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xlabel("Skewness of the posterior draws of the RMST difference")
    ax.set_ylabel("Error in log Pr(no benefit) vs reference")
    ax.set_title("B. Accuracy of log Pr(no benefit) against skewness", pad=62); ax.legend(fontsize=10.4, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "FigS7_tail_validation.png")); plt.close(fig)
    print("   FigS7_tail_validation.png")


def table_exec(path):
    """Fit failure and restart rates by sample size and censoring (main design, 1:1 cells, main prior)."""
    if not os.path.exists(path):
        print("   (no", path, "- sim_execution.tex skipped)"); return
    rows = list(csv.DictReader(open(path)))
    f = lambda v: float(v) if v not in ("", None) else np.nan
    meth = ["qteg", "ggfree", "gam", "lnorm", "pe_q", "rp", "km"]
    groups = defaultdict(lambda: defaultdict(list)); rs = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["group"] != "main" or r["nA"] != r["nB"] or r["setting"] not in ("20", "40"):
            continue
        key = (int(r["nA"]), int(r["setting"]))
        for m in meth:
            v = f(r.get(f"{m}_fail"))
            if np.isfinite(v):
                groups[key][m].append(v)
            v = f(r.get(f"{m}_restart"))
            if np.isfinite(v):
                rs[key][m].append(v)
    out = []
    for key in sorted(groups):
        cells = [f"{100 * np.mean(groups[key][m]):.2f} ({100 * np.max(groups[key][m]):.1f})" if groups[key][m] else "--" for m in meth]
        rst = [f"{100 * np.mean(rs[key][m]):.2f}" if rs[key][m] else "--" for m in ("qteg", "ggfree")]
        out.append(f"{key[0]} & {key[1]}\\% & " + " & ".join(cells) + " & " + " & ".join(rst))
    tex("sim_execution", "n per arm & Censoring & " + " & ".join(LAB[m] for m in meth) + " & Restart QTEG & Restart GG free p", out,
        "Fit failures (\\%): mean over all 1:1 tasks at that sample size and censoring (maximum over tasks). A failure counts as "
        "no declaration. Kaplan-Meier and Royston-Parmar fail when the RMST difference at 18 months or a valid spline fit is not "
        "available. The adaptive random-walk fallback was never needed. Restart: percentage of fits restarted with 16,000 draws.",
        "ll" + "c" * (len(meth) + 2))


# ================================================================== LaTeX tables
def tex(name, header, rows, caption, cols):
    body = header + " \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n"
    open(os.path.join(OUT, "tables", name + ".tex"), "w").write(
        "\\begin{table}[ht]\n\\centering\n\\caption{" + caption + "}\n\\label{tab:" + name + "}\n\\begin{adjustbox}{max width=\\textwidth}\n"
        "\\begin{tabular}{" + cols + "}\n\\toprule\n" + body + "\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n")
    print("  ", name + ".tex")


def tables(dec, rej, perf):
    rows = []
    for k, lab in (("C1", "C1 efficiency"), ("C3a", "C3a restriction correct"), ("C3b", "C3b restriction wrong"),
                   ("C3c", "C3c fixing vs estimating p"), ("C2", "C2 extrapolation")):
        if k not in dec:
            continue
        d = dec[k]
        for c in d["cells"]:
            rows.append(f"{lab} & {cell_short(c['cell'])} & {c['R']:.3f} ({c['R_lo']:.3f}, {c['R_hi']:.3f}) & "
                        f"{LAB.get(c.get('best_comparator', ''), '')} & ")
        rows.append(f"\\textit{{{lab}: mean}} & & {d['mean_R']:.3f} ({d['mean_R_lo']:.3f}, {d['mean_R_hi']:.3f}) & & "
                    f"{'met' if d.get('met') else 'not met'}")
    tex("sim_decision_criteria", "Criterion & Cell & RMSE ratio (95\\% bootstrap) & Best comparator & Decision", rows,
        "Prespecified decision criteria. Ratios below 1 favour QTEG; the best comparator is re-selected in every bootstrap resample.", "llccc")
    rows = []
    for s in ("N1", "N2", "N3", "N4", "U0", "U5", "U13"):
        for n in (15.0, 50.0, 200.0):
            cells = []
            for m in ("qteg", "ggfree", "lnorm", "rp", "km"):
                r = one(rej, sub="u13" if s == "U13" else "null_eval", scen=s, method=m, nA=n, nB=n, setting=20.0)
                cells.append(f"{r['rej_conv']:.3f} / {r['rej_cal']:.3f}" if r else "--")
            rows.append(f"{s} & {n:g} & " + " & ".join(cells))
    tex("sim_type1", "Null & n & QTEG & GG free p & Log-normal & Royston-Parmar & Kaplan-Meier", rows,
        "Type I error (conventional / calibrated rule), 20\\% censoring, 10{,}000 replicates per cell (Monte Carlo SE about 0.0016 at 0.025).", "lcccccc")
    rows = []
    for s in ("U2", "U4", "A8", "U11"):
        for n in (15.0, 50.0, 200.0):
            for m in ("qteg", "ggfree", "gam", "gg025", "lnorm", "rp", "km"):
                r = one(perf, sub="main", scen=s, nA=n, nB=n, setting=20.0, estimand="d18", method=m)
                if r:
                    rows.append(f"{s} & {n:g} & {LAB[m]} & {r['bias']:.3f} & {r['empse']:.3f} & {r['rmse']:.3f} & "
                                f"{r.get('coverage', np.nan):.3f} & {r.get('width', np.nan):.2f}")
    tex("sim_decision_cells", "Scenario & n & Method & Bias & Emp. SE & RMSE & Coverage & Width", rows,
        "Performance for the RMST difference at 18 months (months), 20\\% censoring, 5{,}000 replicates per cell.", "llcccccc")


if __name__ == "__main__":
    rej, perf = read("rejection.csv"), read("performance.csv")
    dec = json.load(open(os.path.join(AGG, "decisions.json"))) if os.path.exists(os.path.join(AGG, "decisions.json")) else {}
    diag, pk, dr, sens = read("diagnostic.csv"), read("peaks.csv"), read("decomposition.csv"), read("sensitivity.csv")
    print("main-text figures:")
    if rej:
        figM1_calibration(rej)
    if pk and diag:
        figM4_restriction(pk, dec, diag)
    print("component figures (individual versions):")
    if rej:
        fig1_type1(rej)
    if perf:
        fig2_heat(perf)
    if dec:
        fig3_criteria(dec)
    if perf:
        fig4_biasvar(perf)
    if rej:
        fig5_power(rej)
    if diag:
        fig6_diagnostic(diag)
    if pk:
        fig7_peaks(pk, dec)
    print("supplementary figures:")
    if rej:
        figS1_type1_all(rej); figS2_power_all(rej)
    if perf:
        figS3_coverage(perf); figS6_extrap(perf)
    if dr:
        figS4_decomp(dr)
    if sens:
        figS5_sens(sens)
    fig_validation(VAL); table_exec(EXEC)
    if dec and rej and perf:
        tables(dec, rej, perf)
