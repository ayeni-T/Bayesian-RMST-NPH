"""Build the computational manifest of protocol v5.2.1.

    python manifest52.py --set-entropy        # once, at registration: writes master_entropy.json (128-bit)
    python manifest52.py --build              # calibrates censoring and writes manifest.json

The manifest lists every design cell (with its calibrated censoring) and every cluster task
(cell, replicate range).  Main design: 3,060 tasks of 1,000 replicates; sensitivity fits: 144 tasks.
"""
import argparse, hashlib, json, os, secrets, sys, time
import numpy as np
import cfg52 as C
import seeds52 as R
import truth52 as T

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "manifest.json")


def set_entropy():
    path = os.path.join(HERE, "master_entropy.json")
    if os.path.exists(path):
        sys.exit("master_entropy.json already exists; it must never be regenerated after registration.")
    e = secrets.randbits(128)
    json.dump({"entropy": e, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, open(path, "w"), indent=1)
    print("master entropy written:", e)


def cells():
    """Every design cell: dict(kind, sub, scen, nA, nB, setting, target/t_end, extrap, reps)."""
    out = []
    def add(**kw):
        kw.setdefault("extrap", False); out.append(kw)
    for sub, reps in (("null_cal", 10_000), ("null_eval", 10_000)):
        for s in C.CAL_NULLS:
            for n in C.SIZES:
                for c in C.CENS:
                    add(kind="main", sub=sub, scen=s, nA=n, nB=n, target=c, ratio=(1, 1), reps=reps)
    for sub in ("harm_cal", "harm_eval"):
        for n in C.SIZES:
            for c in C.CENS:
                add(kind="main", sub=sub, scen="N5", nA=n, nB=n, target=c, ratio=(1, 1), reps=10_000)
    for n in C.SIZES:
        for c in C.CENS:
            add(kind="main", sub="u13", scen="U13", nA=n, nB=n, target=c, ratio=(1, 1), reps=10_000)
    for s in C.MAIN_ALTS:
        for n in C.SIZES:
            for c in C.CENS:
                add(kind="main", sub="main", scen=s, nA=n, nB=n, target=c, ratio=(1, 1), reps=5_000)
    for s in C.PILOT:
        for n in C.PILOT_SIZES:
            add(kind="main", sub="pilot", scen=s, nA=n, nB=n, target=0.20, ratio=(1, 1), reps=2_000)
    for sub in ("alloc_null_cal", "alloc_null_eval"):
        for s in C.CAL_NULLS:
            for nA, nB in C.ALLOC_SIZES:
                add(kind="main", sub=sub, scen=s, nA=nA, nB=nB, target=0.20, ratio=(1, 2), reps=10_000)
    for s in C.ALLOC_ALTS:
        for nA, nB in C.ALLOC_SIZES:
            add(kind="main", sub="alloc_alt", scen=s, nA=nA, nB=nB, target=0.20, ratio=(1, 2), reps=5_000)
    for sub, scen, reps in (("extrap", C.EXTRAP_SCEN, 5_000), ("extrap_pilot", C.PILOT, 2_000)):
        for s in scen:
            for n in C.EXTRAP_SIZES:
                for L in C.EXTRAP_T_ENDS:
                    add(kind="main", sub=sub, scen=s, nA=n, nB=n, t_end=L, extrap=True, reps=reps)
    return out


def sens_cells():
    out = []
    for prior in ("tight", "v3"):
        for s in C.SENS_SCEN:
            for n in C.SENS_SIZES:
                out.append(dict(kind="sens", prior=prior, scen=s, nA=n, nB=n, target=0.20, ratio=(1, 1),
                                reps=C.SENS_REPS, extrap=False,
                                data_sub="null_eval" if s in C.CAL_NULLS else "pilot" if s in C.PILOT else "main"))
    for s in C.GEOM_SCEN:
        for n in C.SENS_SIZES:
            out.append(dict(kind="sens", prior="geom", scen=s, nA=n, nB=n, target=0.20, ratio=(1, 1),
                            reps=C.SENS_REPS, extrap=False, data_sub="pilot" if s in C.PILOT else "main"))
    return out


def calibrate(cl):
    cache = {}
    for c in cl:
        if c.get("extrap"):
            key = ("adm", c["scen"], c["t_end"])
            if key not in cache:
                rng = R.rng_for("main", c["scen"], 0, 0, R.setting_code(t_end=c["t_end"]), 0, "censor_calib")
                cache[key] = T.admin_censoring(c["scen"], c["t_end"], rng)
        else:
            key = ("cal", c["scen"], c["target"], tuple(c["ratio"]))
            if key not in cache:
                rng = R.rng_for("main", c["scen"], c["ratio"][0], c["ratio"][1], R.setting_code(c["target"]), 0, "censor_calib")
                cache[key] = T.calibrate_censoring(c["scen"], c["target"], c["ratio"][0], c["ratio"][1], rng)
                print(f"  censoring {key}: rate {cache[key]['rate']:.5f}, t_end {cache[key]['t_end']}, pooled {cache[key]['pooled']:.4f}", flush=True)
        cal = cache[key]
        c["rate"], c["t_end"] = float(cal["rate"]), float(cal["t_end"])
        c["cens_pooled"], c["cens_A"], c["cens_B"] = float(cal["pooled"]), float(cal["arm_A"]), float(cal["arm_B"])
        c["setting"] = R.setting_code(t_end=c["t_end"]) if c.get("extrap") else R.setting_code(c["target"])
        c.setdefault("sub", "sens")
    return cl


def build():
    R.master_entropy()                           # fails if entropy not set
    main, sens = calibrate(cells()), calibrate(sens_cells())
    tasks = []
    for group, cl in (("main", main), ("sens", sens)):
        for ci, c in enumerate(cl):
            for r0 in range(0, c["reps"], C.REPS_PER_TASK):
                tasks.append(dict(task=len(tasks), group=group, cell=ci, rep0=r0, rep1=min(r0 + C.REPS_PER_TASK, c["reps"])))
    n_main = sum(t["group"] == "main" for t in tasks)
    trials = sum(c["reps"] for c in main)
    man = dict(protocol=C.PROTOCOL_VERSION, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               n_tasks_main=n_main, n_tasks_sens=len(tasks) - n_main, n_trials_main=trials,
               cells_main=main, cells_sens=sens, tasks=tasks,
               code_sha256=code_hash(), numpy=np.__version__, scipy=__import__("scipy").__version__,
               python=sys.version.split()[0])
    assert n_main == 3060 and trials == 3_060_000, (n_main, trials)
    json.dump(man, open(MANIFEST, "w"), indent=1)
    print(f"manifest: {n_main} main tasks ({trials} trials), {len(tasks) - n_main} sensitivity tasks; code {man['code_sha256'][:12]}")


def code_hash():
    h = hashlib.sha256()
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            h.update(f.encode()); h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set-entropy", action="store_true"); ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.set_entropy:
        set_entropy()
    if a.build:
        build()
