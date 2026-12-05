"""Dataset characteristics for the four trial endpoints (counts, censoring, follow-up)."""
import sys, csv, json
import numpy as np
D, RD, OUT = sys.argv[1:4]
T = [("gastric", "gastric_gtsg.csv", "GTSG gastric, OS", 24),
     ("ncog", "ncog_headneck.csv", "NCOG head and neck, OS", 24),
     ("colon", "colon_lev5fu.csv", "NCCTG colon, OS", 60),
     ("colon_rfs", "colon_rfs_lev5fu.csv", "NCCTG colon, RFS", 60)]

def km_median(t, d):
    o = np.argsort(t); t, d = t[o], d[o]; S = 1.0; n = len(t)
    for i, (ti, di) in enumerate(zip(t, d)):
        if di: S *= 1 - 1 / (n - i)
        if S <= 0.5: return ti
    return np.nan

def atrisk(t, x): return int(np.sum(t >= x))

rows, info = [], {}
for key, f, lab, tau in T:
    r = list(csv.DictReader(open(f"{D}/{f}")))
    t = np.array([float(x["time_months"]) for x in r]); d = np.array([int(x["status"]) for x in r]); a = np.array([x["arm"] for x in r])
    cell = {}
    for arm in "AB":
        m = a == arm; tt, dd = t[m], d[m]
        cell[arm] = dict(n=int(m.sum()), ev=int(dd.sum()), cens=100 * (1 - dd.mean()),
                         med_surv=km_median(tt, dd), med_fu=km_median(tt, 1 - dd), max_fu=tt.max(), risk_tau=atrisk(tt, tau))
    info[key] = cell
    A, B = cell["A"], cell["B"]
    fm = lambda x: "NR" if np.isnan(x) else f"{x:.1f}"
    rows.append(f"{lab} & {A['n']} / {B['n']} & {A['ev']} / {B['ev']} & {A['cens']:.1f} / {B['cens']:.1f} & "
                f"{fm(A['med_surv'])} / {fm(B['med_surv'])} & {fm(A['med_fu'])} / {fm(B['med_fu'])} & "
                f"{A['max_fu']:.0f} / {B['max_fu']:.0f} & {tau} & {A['risk_tau']} / {B['risk_tau']}\\\\")
open(f"{OUT}/tables/trial_characteristics.tex", "w").write(r"""\begin{table}[ht]
\centering\small
\caption{Characteristics of the four trial endpoints (control / experimental arm). Censoring is the percentage of patients without the event; median survival is the Kaplan--Meier median (NR, not reached); median follow-up is estimated by the reverse Kaplan--Meier method. Times in months.}
\label{tab:trialchars}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lcccccccc}
\toprule
Endpoint & Patients & Events & Censored (\%) & Median survival & Median follow-up & Maximum follow-up & Horizon $\tau$ & At risk at $\tau$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
print(json.dumps(info, indent=1, default=float))
