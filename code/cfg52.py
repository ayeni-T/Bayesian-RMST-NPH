"""Paper A protocol v5.2.1: frozen design constants, permanent IDs and prior specification.

Time unit: months. Arm A = control (Z = 0), arm B = experimental (Z = 1).
Nothing in this file may change after registration except through the deviation log.
"""
import numpy as np

PROTOCOL_VERSION = "5.2.1"

# ----------------------------------------------------------------- permanent IDs (never renumber)
SCENARIO_ID = {
    "N1": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5,
    "U0": 10, "U1": 11, "U2": 12, "U3": 13, "U4": 14, "U5": 15, "U6": 16, "U7": 17,
    "U8": 18, "U9": 19, "U10": 20, "U11": 21, "U12": 22, "U13": 23,
    "A1": 31, "A2": 32, "A3": 33, "A4": 34, "A5": 35, "A6": 36, "A7": 37, "A8": 38,
    "A9": 39, "A10": 40, "A11": 41, "A12": 42,
}
SUBSTUDY_ID = {"null_cal": 1, "null_eval": 2, "harm_cal": 3, "harm_eval": 4, "u13": 5, "main": 6,
               "pilot": 7, "alloc_null_cal": 8, "alloc_null_eval": 9, "alloc_alt": 10,
               "extrap": 11, "extrap_pilot": 12, "sens": 13, "pilot_timing": 14}
PURPOSE_ID = {"data": 1, "censor": 2, "sampler": 3, "restart": 4, "bootstrap": 5, "validation": 6,
              "permutation": 7, "censor_calib": 8}
METHOD_ID = {  # new methods only ever receive new IDs
    "qteg": 1, "gg025": 2, "gg075": 3, "gam": 4, "ggfree": 5, "ggarm": 6,
    "ggc010": 7, "ggc025": 8, "ggc050": 9, "weib": 10, "lnorm": 11, "llogis": 12,
    "pe_fix": 13, "pe_q": 14, "rp": 15, "km": 16, "tests": 17,
}
PRIOR_ID = {"main": 0, "tight": 1, "v3": 2, "geom": 3}
MASTER_ENTROPY = None   # 128-bit integer; set once at registration (manifest52.py --set-entropy)

# ----------------------------------------------------------------- trial design
ACCRUAL = 12.0
TAU = 18.0            # primary RMST horizon
TAU_E = 6.0           # early-harm window
LANDMARK = 12.0
EXTRAP_TAU = 60.0
EXTRAP_LAND = 48.0
T_END_MIN = 30.0      # analysis at least 30 months after first entry
T_END_STEP = 6.0      # extension step if administrative censoring alone exceeds the target
EXTRAP_T_ENDS = (24.0, 36.0)
HR_TIMES = (3.0, 12.0, 36.0, 60.0)
HARM_MARGINS = (0.0, 0.25, 0.5)
CENS_TOL = 0.005      # +-0.5 percentage points
CENS_CALIB_N = 200_000

SIZES = (15, 30, 50, 100, 200)
CENS = (0.20, 0.40)
PILOT_SIZES = (30, 100, 200)
ALLOC_SIZES = ((50, 100), (100, 200))   # (n_A, n_B)
EXTRAP_SIZES = (100, 200)
REPS_PER_TASK = 1000
BLOCK = 100                             # checkpoint block

CAL_NULLS = ("N1", "N2", "N3", "N4", "U0", "U5")
HARM_NULLS = ("N5", "N1", "N2", "U0", "U5")
MAIN_ALTS = tuple([f"A{i}" for i in range(1, 13)] + ["U1", "U2", "U3", "U4", "U11", "U12"])
PILOT = ("U6", "U7", "U8", "U9", "U10")
ALLOC_ALTS = ("A1", "A3", "A5", "A8", "U2")
EXTRAP_SCEN = ("A1", "A3", "A4", "A5", "A8", "A9", "A10", "A11", "A12", "U1", "U2", "U3", "U4", "U11", "U12")
TARGETED = ("A8", "U2", "U4", "U6", "U7", "U11")
SENS_SCEN = ("N1", "N2", "N3", "N4", "U0", "U5", "U2", "U4", "U6", "U7", "U8", "U9", "U10", "U11", "U12")
GEOM_SCEN = TARGETED
SENS_SIZES = (30, 100)
SENS_REPS = 2000

# ----------------------------------------------------------------- methods
# fixed-power generalized-gamma family: S(t) = Q(alpha, beta t^p)
PARAM_METHODS = {
    # name: (family, power spec)
    "qteg": ("gg", 0.5), "gg025": ("gg", 0.25), "gg075": ("gg", 0.75), "gam": ("gg", 1.0),
    "ggfree": ("gg", "free"), "ggarm": ("gg", "arm"),
    "ggc010": ("gg", ("centred", 0.10)), "ggc025": ("gg", ("centred", 0.25)), "ggc050": ("gg", ("centred", 0.50)),
    "weib": ("weib", None), "lnorm": ("lnorm", None), "llogis": ("llogis", None),
}
PRIMARY_PARAM = ("qteg", "gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis")
TARGETED_PARAM = ("ggarm", "ggc010", "ggc025", "ggc050")
FREE_POWER = ("ggfree", "ggarm", "ggc010", "ggc025", "ggc050")
COMPARATORS_M = ("gg025", "gg075", "gam", "ggfree", "weib", "lnorm", "llogis", "pe_fix", "pe_q", "rp", "km")

# ----------------------------------------------------------------- priors (main)
PRIOR_MEDIAN = 12.0
C0_SD = 1.5
C1_SD = {"main": 1.0, "tight": 0.5, "geom": 1.0}
A0_SD = 1.0
A1_SD = 0.5
LOGP_SD = 1.0              # free power: log p ~ N(0, 1)
DLOGP_SD = 0.5             # arm-specific power difference
SHAPE_CENTRE = {           # a0 prior mean (log of shape parameter)
    "gg": float(np.log(2.0)), "gam": 0.0, "weib": 0.0, "lnorm": 0.0, "llogis": float(np.log(2.0)),
}
V3_B0_SD, V3_B1_SD = 1.5, 1.0
PE_CUTS_FIXED = (0.0, 3.0, 6.0, 9.0, 12.0, 18.0, np.inf)
PE_N_INT = 4
PE_PRIOR = (0.1, 1.2)      # Gamma(shape, rate)
RP_DF = 3

# ----------------------------------------------------------------- computation
N_DRAWS = 4000
N_BURN = 300
P_RW = 0.20
T_NU, T_INFL = 5.0, 1.3
HESS_FLOOR = 1e-4
N_RESTART = 16000
P_RW_RESTART = 0.50
FALLBACK_ADAPT = 2000
MIN_ACC = 0.10
MIN_ESS_D18 = 400
PEAK_DRAWS = 1000
PEAK_GRID_N = 300
PEAK_MIN_VALID = 200
PEAK_MIN_ESS = 100
PERM_N = 30
PERM_B = 2000
ALPHA = 0.025

# peak quantities are computed in S2 scenarios, the false-peak checks and the mixed-shape audit
PEAK_SCEN = ("U1", "U2", "U4", "U8", "U9", "U11", "A1", "N1", "U10", "A8", "U6", "U7")
