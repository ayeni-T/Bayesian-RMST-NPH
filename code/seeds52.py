"""Reproducible random-number streams (NumPy SeedSequence + PCG64).

Every stream is spawned from one 128-bit master entropy with a key built from permanent integer IDs,
so a dataset or a sampler stream can be regenerated in isolation and adding a method changes no
existing stream.  Key layout (all non-negative integers):
    (substudy, scenario, n_A, n_B, setting, replicate, purpose, method, prior)
`setting` is the censoring percentage (20, 40) in the main design and 1000 + analysis time for the
extrapolation design (1024, 1036).  Data and censoring streams use method = prior = 0.
"""
import json, os
import numpy as np
import cfg52 as C

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENTROPY_FILE = os.environ.get("QTEG_ENTROPY_FILE", os.path.join(_HERE, "master_entropy.json"))


def master_entropy():
    if C.MASTER_ENTROPY is not None:
        return int(C.MASTER_ENTROPY)
    if os.path.exists(_ENTROPY_FILE):
        return int(json.load(open(_ENTROPY_FILE))["entropy"])
    raise RuntimeError("Master entropy not set: run `python manifest52.py --set-entropy` once (registration step).")


def setting_code(cens=None, t_end=None):
    return int(round(100 * cens)) if t_end is None else 1000 + int(round(t_end))


def rng_for(sub, scen, nA, nB, setting, rep, purpose, method=0, prior=0, entropy=None):
    key = (C.SUBSTUDY_ID[sub] if isinstance(sub, str) else int(sub),
           C.SCENARIO_ID[scen] if isinstance(scen, str) else int(scen),
           int(nA), int(nB), int(setting), int(rep),
           C.PURPOSE_ID[purpose] if isinstance(purpose, str) else int(purpose),
           C.METHOD_ID[method] if isinstance(method, str) else int(method),
           C.PRIOR_ID[prior] if isinstance(prior, str) else int(prior))
    ss = np.random.SeedSequence(entropy=master_entropy() if entropy is None else entropy, spawn_key=key)
    return np.random.Generator(np.random.PCG64(ss))
