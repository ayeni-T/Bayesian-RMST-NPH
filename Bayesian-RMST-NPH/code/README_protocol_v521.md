# QTEG Paper A — protocol v5.2.1 simulation code (ARCTIC)

This package implements the frozen protocol *Paper A v5.2.1 Simulation and Analysis Protocol*.
It contains no results and no master seed: the seed is created at registration.

## Files

| File | Purpose |
|---|---|
| `cfg52.py` | Frozen design constants, permanent scenario/method/purpose IDs, priors |
| `truth52.py` | The 31 scenarios, exact generators, censoring calibration, true estimands |
| `models52.py` | Median-parameterised parametric models (QTEG, fixed/free-power GG, gamma, Weibull, log-normal, log-logistic), priors, likelihood, closed-form RMST |
| `sampler52.py` | Laplace-guided independence MH with random-walk steps, three starts, Hessian floor, adaptive RW fallback, ESS |
| `analysis52.py` | Per-replicate summaries; piecewise exponential; Royston–Parmar with exact hazard-validity check; Kaplan–Meier; log-rank/MaxCombo |
| `run52.py`, `run_task52.py` | One replicate; one manifest task with checkpoints every 100 replicates |
| `seeds52.py` | NumPy SeedSequence streams keyed by permanent IDs |
| `manifest52.py`, `register52.py` | Manifest (3,060 main + 144 sensitivity tasks) and registration hashes |
| `tests52.py` | Implementation verification (24 checks) |
| `prior52.py` | Prior predictive checks |
| `pilot52.py` | Timing pilot (runtime, memory, failures only) |
| `exec_check52.py` | Execution diagnostics after the main run (no performance results) |
| `truth_v52_independent.json` | Independent truth check used by the tests |
| `qteg_v521_run.sh`, `slurm_*.slurm` | ARCTIC control and job scripts |

## Steps on ARCTIC

```bash
cd ~ && python3 -m zipfile -e QTEG_NPH_v521.zip . && cd QTEG_NPH_v521
bash qteg_v521_run.sh pilot-setup      # ~1 minute on the login node
bash qteg_v521_run.sh tests            # SLURM job; logs/tests_*.out must end with "24/24 checks passed"
bash qteg_v521_run.sh pilot            # 23 array tasks x 50 replicates
bash qteg_v521_run.sh pilot-summary    # after the pilot finishes
bash qteg_v521_run.sh pack-pilot       # upload pilot_outputs.zip for review
```

After the pilot has been reviewed, export the protocol to PDF as `protocol_v5.2.1.pdf` in this folder, then:

```bash
bash qteg_v521_run.sh register         # creates master_entropy.json, manifest.json, REGISTRATION.json
bash qteg_v521_run.sh submit 4         # 4 = hours per task, from the pilot's suggestion
bash qteg_v521_run.sh status
bash qteg_v521_run.sh resubmit 4       # only tasks without DONE; completed blocks are reused
bash qteg_v521_run.sh exec-check       # completion, failures, fallbacks, ESS, censoring
```

`submit` sends the 3,204 tasks as arrays of 1,000 (each at most 200 running at once), chained so
that the next array starts when the previous one ends. If `scontrol show config | grep MaxArraySize`
shows 3205 or more, the chain can be replaced by one array.

## Rules built into the code

* Pilot and tests use a separate pilot seed; the master seed exists only after `register`, and the
  `register` step refuses to run twice.
* Nothing in `exec_check52.py` reads estimates or true values. The comparative aggregation is not
  part of this package; it is released only after the primary probability scale has been recorded.
* A failed fit counts as "no declaration"; failures, fallbacks and restarts are recorded per method.
