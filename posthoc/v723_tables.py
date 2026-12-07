"""Paper A v7.23 tables from the v723 outputs (maximum-likelihood Wald comparator and the U14 null).

    python v723_tables.py wald_summary.csv u14_rejection.csv ms_dir
Writes tables/main_type1.tex (adds the QTEG Wald column and the U14 rows), tables/sim_wald.tex and tables/sim_u14.tex.
"""
import csv, os, re, sys

wald_csv, u14_csv, ms = sys.argv[1:4]
W = {(r["scen"], int(r["nA"]), int(r["setting"])): r for r in csv.DictReader(open(wald_csv))}
U = {(r["scen"], int(r["nA"]), int(r["setting"]), r["method"]): r for r in csv.DictReader(open(u14_csv))}
f = lambda x: float(x) if x not in ("", None) else float("nan")
fmt = lambda x: "--" if x != x else f"{x:.3f}"

# ---------------------------------------------------------------- main Table: add Wald column and U14 rows
os.makedirs(os.path.join(ms, "tables"), exist_ok=True)
p = os.path.join(ms, "tables", "main_type1.tex")
if os.path.exists(p):
    s = open(p).read()
    s = s.replace("\\begin{tabular}{lcccccc}", "\\begin{tabular}{lccccccc}")
    s = s.replace("Null & n & QTEG & GG free p &", "Null & n & QTEG & QTEG Wald & GG free p &")
    out = []
    for line in s.split("\n"):
        m = re.match(r"^(N1|N2|N3|N4|U0|U5|U13) & (\d+) & ([^&]+) & (.*)$", line)
        if m:
            sc, n = m.group(1), int(m.group(2)); w = W.get((sc, n, 20))
            line = f"{sc} & {n} & {m.group(3).strip()} & {fmt(f(w['ml_qteg_rej'])) if w else '--'} & {m.group(4)}"
        out.append(line)
    s = "\n".join(out)
    rows = []
    for n in (15, 50, 200):
        cell = lambda mm: f"{f(U[('U14', n, 20, mm)]['conv']):.3f} / {f(U[('U14', n, 20, mm)]['cal']):.3f}"
        rows.append(f"U14 & {n} & {cell('qteg')} & -- & {cell('ggfree')} & {cell('lnorm')} & {cell('rp')} & {cell('km')} \\\\")
    s = s.replace("\\bottomrule\n\\end{tabular}", "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}", 1)
    s = re.sub(r"\\caption\{.*?\}\n\\label\{tab:type1\}",
               lambda _: "\\caption{Type I error of the conventional / calibrated benefit rule at 20\\% censoring, with the "
               "maximum-likelihood Wald test of QTEG at the same nominal level (one-sided 0.025). N3, N4, U13 and U14 have "
               "crossing hazards with $\\Delta_{18}=0$; U13 and U14 were not used for calibration; 10{,}000 replicates per "
               "cell (Monte Carlo SE about 0.0016 at 0.025).}\n\\label{tab:type1}", s, flags=re.S)
    open(p, "w").write(s)
else:
    print("main_type1.tex not found in", os.path.join(ms, "tables"), "- skipped; writing the supplementary tables only")

# ---------------------------------------------------------------- supplement: Wald comparator
L = ["\\begin{longtable}{llccccccc}",
     "\\caption{Maximum-likelihood Wald test against the conventional Bayesian rule in the evaluation nulls: rejection "
     "rate (one-sided level 0.025) and coverage of the 95\\% interval for $\\Delta_{18}$. Same 10{,}000 datasets per cell for "
     "both procedures. Post hoc.}\\label{tab:wald}\\\\",
     "\\toprule",
     " & & \\multicolumn{2}{c}{QTEG rejection} & \\multicolumn{2}{c}{Gamma rejection} & \\multicolumn{2}{c}{QTEG coverage} & \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
     "Null & $n$ & Wald & Bayes & Wald & Bayes & Wald & Bayes & KM rejection \\\\", "\\midrule\\endfirsthead",
     "\\toprule Null & $n$ & Wald & Bayes & Wald & Bayes & Wald & Bayes & KM rejection \\\\ \\midrule\\endhead",
     "\\bottomrule\\endfoot"]
for st in (20, 40):
    L.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{st}\\% censoring}}}}\\\\*")
    for sc in ("N1", "N2", "U0", "U5", "N3", "N4", "U13"):
        for n in (15, 50, 200):
            r = W[(sc, n, st)]
            L.append(f"{sc} & {n} & {fmt(f(r['ml_qteg_rej']))} & {fmt(f(r['bayes_qteg_rej']))} & {fmt(f(r['ml_gam_rej']))} & "
                     f"{fmt(f(r['bayes_gam_rej']))} & {fmt(f(r['ml_qteg_cov']))} & {fmt(f(r['bayes_qteg_cov']))} & {fmt(f(r['km_rej']))} \\\\")
L.append("\\end{longtable}")
open(os.path.join(ms, "tables", "sim_wald.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- supplement: U14
meth = [("qteg", "QTEG"), ("gam", "Gamma"), ("ggfree", "GG free $p$"), ("weib", "Weibull"), ("lnorm", "Log-normal"),
        ("llogis", "Log-logistic"), ("pe_fix", "PE (fixed)"), ("rp", "Royston--Parmar"), ("km", "Kaplan--Meier")]
L = ["{\\small\\setlength{\\tabcolsep}{3.5pt}", "\\begin{longtable}{lccccccc}",
     "\\caption{Opposite-crossing null U14 (hazard ratio 0.625 before 6 months, 1.477 after; $\\Delta_{18}=0$): "
     "conventional / calibrated rejection rate, bias and 95\\% interval coverage for $\\Delta_{18}$ at 200 patients per arm, and "
     "U13 for comparison. Calibrated thresholds are those of the main design, which U14 did not enter; at 200 patients per arm "
     "the high-precision thresholds gave rejection rates within 0.0002 of those shown. 10{,}000 replicates per cell. Post hoc.}"
     "\\label{tab:u14}\\\\",
     "\\toprule",
     " & \\multicolumn{3}{c}{U14 rejection, conventional / calibrated} & \\multicolumn{2}{c}{U14, $n=200$} & \\multicolumn{2}{c}{U13 rejection, $n=200$} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
     "Method & $n=15$ & $n=50$ & $n=200$ & Bias & Coverage & Conventional & Calibrated \\\\", "\\midrule\\endfirsthead",
     "\\toprule Method & $n=15$ & $n=50$ & $n=200$ & Bias & Coverage & Conventional & Calibrated \\\\ \\midrule\\endhead",
     "\\bottomrule\\endfoot"]
for st in (20, 40):
    L.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{st}\\% censoring}}}}\\\\*")
    for m, lab in meth:
        c = lambda n: f"{f(U[('U14', n, st, m)]['conv']):.3f} / {f(U[('U14', n, st, m)]['cal']):.3f}"
        u = U[("U14", 200, st, m)]; v = U[("U13", 200, st, m)]
        L.append(f"{lab} & {c(15)} & {c(50)} & {c(200)} & ${f(u["bias"]):+.2f}$ & {f(u['coverage']):.3f} & "
                 f"{f(v['conv']):.3f} & {f(v['cal']):.3f} \\\\")
L.append("\\end{longtable}}")
open(os.path.join(ms, "tables", "sim_u14.tex"), "w").write("\n".join(L) + "\n")

hp = [(k, f(r["cal"]), f(r["cal_hp"])) for k, r in U.items() if r.get("cal_hp") not in ("", None)]
print("max |hp - cal| =", max(abs(a - b) for _, a, b in hp))
print("wrote sim_wald.tex and sim_u14.tex" + (" and updated main_type1.tex" if os.path.exists(p) else ""))
