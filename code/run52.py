"""Analyse one replicate of one design cell (protocol v5.2.1)."""
import time
import numpy as np
import cfg52 as C
import truth52 as T
import analysis52 as A
import seeds52 as R

_TRUTH_CACHE = {}


def truth_ctx(scen):
    if scen not in _TRUTH_CACHE:
        a, b = T.scenario(scen)
        lh = lambda g: np.log(np.asarray(b.h(g), float) / np.asarray(a.h(g), float))
        _TRUTH_CACHE[scen] = dict(loghr_obs=lh(A.HR_GRID_OBS), loghr_ext=lh(A.HR_GRID_EXT))
    return _TRUTH_CACHE[scen]


def methods_for(cell):
    if cell["kind"] == "sens":
        if cell["prior"] == "geom":
            return [m for m in C.PRIMARY_PARAM + C.TARGETED_PARAM if C.PARAM_METHODS[m][0] == "gg"]
        return list(C.PRIMARY_PARAM)
    m = list(C.PRIMARY_PARAM)
    if cell["scen"] in C.TARGETED:
        m += list(C.TARGETED_PARAM)
    return m


def gen(cell, rep):
    ds = cell.get("data_sub", cell["sub"])
    rd = R.rng_for(ds, cell["scen"], cell["nA"], cell["nB"], cell["setting"], rep, "data")
    rc = R.rng_for(ds, cell["scen"], cell["nA"], cell["nB"], cell["setting"], rep, "censor")
    return T.gen_data(cell["scen"], cell["nA"], cell["nB"], cell["t_end"], cell["rate"], rd, rc)


def analyse(cell, rep, timing=False):
    data = gen(cell, rep)
    t_max, t_info = A.ctx_windows(data)
    ctx = dict(extrap=cell["extrap"], L=cell["t_end"] if cell["extrap"] else None, t_max=t_max, t_info=t_info,
               peaks=cell["scen"] in C.PEAK_SCEN and cell["kind"] != "sens", **truth_ctx(cell["scen"]))
    prior = cell.get("prior", "main")
    key = lambda purpose, m: R.rng_for(cell["sub"], cell["scen"], cell["nA"], cell["nB"], cell["setting"], rep,
                                       purpose, m, prior)
    out = dict(rep=rep, t_max=t_max, t_info=t_info,
               cens_A=float(1 - data["A"][1].mean()), cens_B=float(1 - data["B"][1].mean()),
               ev_A=int(data["A"][1].sum()), ev_B=int(data["B"][1].sum()))
    tim = {}
    for m in methods_for(cell):
        t0 = time.perf_counter()
        out.update(A.fit_param(m, data, ctx, {"sampler": key("sampler", m), "restart": key("restart", m)}, prior))
        tim[m] = time.perf_counter() - t0
    if cell["kind"] != "sens":
        for m, f in (("pe_fix", lambda: A.fit_pe(data, ctx, key("sampler", "pe_fix"), C.PE_CUTS_FIXED, "pe_fix")),
                     ("pe_q", lambda: A.fit_pe(data, ctx, key("sampler", "pe_q"), A.pe_cuts_quartile(data), "pe_q")),
                     ("rp", lambda: A.fit_rp(data, ctx, key("sampler", "rp"))),
                     ("km", lambda: A.fit_km(data, ctx)),
                     ("tests", lambda: A.fit_tests(data, key("permutation", "tests")))):
            t0 = time.perf_counter(); out.update(f()); tim[m] = time.perf_counter() - t0
    out["sec_total"] = float(sum(tim.values()))
    if timing:
        for m, v in tim.items():
            out[f"sec_{m}"] = v
    return out
