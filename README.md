# Bayesian RMST inference under non-proportional hazards

Code and summary results for the paper

> Ayeni, T. M., Himu, U. H., Acquaye, N. A. N., and Zhao, Y. *Bayesian restricted mean survival time inference under non-proportional hazards: generalized gamma power restrictions, estimation efficiency and decision calibration.* (Manuscript under preparation.)

The repository contains the full simulation study (31 scenarios, 3,060,000 simulated trials in the main design and 144,000 prior-sensitivity fits), the analyses of four endpoints from three oncology trials, the post hoc computations reported in the paper (including the maximum likelihood Wald comparator and the opposite-crossing null U14), and the aggregated results from which every table and figure in the paper and its supplement can be regenerated.

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | Simulation, model fitting, aggregation, validation, trial analyses and figure scripts, with the SLURM job scripts used on the cluster. `code/README_protocol_v521.md` describes the individual simulation files. |
| `code/*.csv` | The four trial datasets (GTSG gastric, NCOG head and neck, NCCTG colon overall and recurrence-free survival). |
| `code/v716/` | Post hoc computations: high-precision recomputation of near-threshold posterior probabilities, bootstrap threshold uncertainty, maximum likelihood estimation comparator and large-sample pseudo-true values. |
| `code/v723/` | Post hoc computations: maximum likelihood Wald tests on the evaluation-null datasets and the opposite-crossing null U14. |
| `posthoc/` | Scripts that turn the aggregated results into the post hoc tables of the paper. |
| `results/agg/` | Aggregated simulation results: thresholds, rejection rates, performance, decomposition, hazard-peak and restriction-compatibility summaries. |
| `results/validation/` | Numerical validation of posterior tail probabilities against the importance-sampling reference. |
| `results/realdata/` | Trial analysis results (JSON) and posterior curves (NPZ). |
| `results/v716/` | Outputs of the post hoc computations in `code/v716/`. |
| `results/v723/` | Outputs of the post hoc computations in `code/v723/`: Wald rejection rates and coverage (`wald_summary.csv`), U14 rejection rates (`u14_rejection.csv`), the U14 definition (`u14_setup.json`) and text reports. |
| `results/exec_diagnostics.csv` | Execution diagnostics for every simulation task. |
| `results/criteria_cell_level.csv` | Cell-level evaluation of the prespecified success criteria. |

## Requirements

Python 3 with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`). The simulation was run with NumPy 2.x and SciPy 1.x on a SLURM cluster; the figure and table scripts run on a laptop.

## Regenerating the tables and figures (no cluster needed)

```bash
cd code
python figs52_sim.py ../results/agg figures_sim ../results/validation ../results/exec_diagnostics.csv
python figures52_real.py ../results/realdata figures_real
mkdir -p out/tables
python ../posthoc/v716_tables.py ../results/agg ../results/v716 out
python ../posthoc/pt_tables_v716.py ../results/v716/pt_by_seed.csv ../results/agg/rejection.csv out
python ../posthoc/v723_tables.py ../results/v723/wald_summary.csv ../results/v723/u14_rejection.csv out
```

## Rerunning the simulation on a SLURM cluster

The job scripts contain the placeholders `YOUR_ACCOUNT` and `YOUR_PARTITION`; replace them with your allocation. Set `WORK_DIR` to the full path of the `code/` folder and `QTEG_ENV` to the path of a Python environment with the requirements installed (the scripts load a `miniconda3` module, which may need adjusting on other clusters).

```bash
cd code
bash qteg_v521_run.sh pilot-setup
bash qteg_v521_run.sh tests
bash qteg_v521_run.sh pilot
bash qteg_v521_run.sh register
bash qteg_v521_run.sh submit 4
bash qteg_v521_run.sh status
bash qteg_v521_run.sh exec-check
bash val_run.sh plan
bash val_run.sh submit
bash val_run.sh record
bash agg_run.sh submit
bash realdata_run.sh submit
bash realdata_run.sh figures
```

Every replicate has its own random-number stream, keyed by scenario, sample size, censoring, replicate, purpose, method and prior, so any single fit can be regenerated in isolation. The master seed (`code/master_entropy.json`), the task manifest (`code/manifest.json`) and the registration record (`code/REGISTRATION.json`) used for the published results are included, so the published numbers can be reproduced exactly. Skip `pilot-setup`, `pilot` and `register` to reuse them; `register` refuses to run while `manifest.json` exists.

The post hoc computations are reported separately from the prespecified design. Those in `code/v716/` read the stored simulation results and refit datasets regenerated from their seeds; the only new data they simulate are five trials of 100,000 patients per arm in each of eight scenarios, used for the large-sample pseudo-true values:

```bash
cd code/v716
bash v716_run.sh check
bash v716_run.sh start
bash v716_run.sh tail
bash v716_run.sh summarise
```

Those in `code/v723/` refit the 700,000 evaluation-null datasets by maximum likelihood (regenerated from their seeds; every regenerated dataset reproduced the stored event counts) and simulate 100,000 new trials of the null U14, with their own random-number streams (scenario 24, sub-study 15). They read the calibrated thresholds from `../agg/thresholds.csv` and the high-precision thresholds from `../v716/out/tail_thresholds.csv`, which the aggregation and `code/v716` steps create; to use the copies in this repository instead, set `V723_THRESHOLDS=../../results/agg/thresholds.csv` and `V723_TAIL=../../results/v716/tail_thresholds.csv`.

```bash
cd code/v723
bash v723_run.sh check
bash v723_run.sh start
bash v723_run.sh status
bash v723_run.sh summarise
```

## Code integrity

`code/REGISTRATION.json` records the SHA-256 hash of each simulation file as it was before the main simulation was run. Every Python module and data file listed there is unchanged in this repository. Four files differ from their recorded hashes because, for this release, cluster account details were replaced by placeholders and an outdated upload instruction was removed: `qteg_v521_run.sh`, `register52.py`, `slurm_pilot.slurm` and `slurm_task.slurm`. No computational line was changed. The simulation was run with Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1. The registration (protocol version 5.2.1, 27 November 2026) covers the simulation files; the trial-analysis script `realdata52.py` and the post hoc scripts are not in the registration record, and each trial result file records the protocol version under which it was run. The job scripts in `code/v716/` and `code/v723/` use the same placeholders as the main job scripts.

## Trial data

The four trial datasets in `code/` are publicly available and are widely used in the survival-analysis literature. Times were converted from days to months by dividing by 30.4375.

| File | Trial and endpoint | Sources |
|---|---|---|
| `gastric_gtsg.csv` | Gastrointestinal Tumor Study Group trial in locally advanced gastric cancer (chemotherapy alone, arm A, against chemotherapy plus radiotherapy, arm B; 90 patients); overall survival | Gastrointestinal Tumor Study Group (1982), [doi:10.1002/1097-0142(19820501)49:9<1771::AID-CNCR2820490907>3.0.CO;2-M](https://doi.org/10.1002/1097-0142(19820501)49:9%3C1771::AID-CNCR2820490907%3E3.0.CO;2-M); Stablein, Carter and Novak (1981), [doi:10.1016/0197-2456(81)90005-2](https://doi.org/10.1016/0197-2456(81)90005-2) |
| `ncog_headneck.csv` | Northern California Oncology Group trial in head and neck cancer (radiotherapy alone, A, against radiotherapy plus chemotherapy, B; 96 patients); overall survival | Efron (1988), [doi:10.1080/01621459.1988.10478612](https://doi.org/10.1080/01621459.1988.10478612); Efron and Hastie (2016), *Computer Age Statistical Inference*, [doi:10.1017/CBO9781316576533](https://doi.org/10.1017/CBO9781316576533) |
| `colon_lev5fu.csv`, `colon_rfs_lev5fu.csv` | North Central Cancer Treatment Group trial in resected stage III colon cancer (observation, A, against levamisole plus fluorouracil, B; 619 patients); overall survival and recurrence-free survival | `colon` data of the R package `survival`; Laurie et al. (1989), [doi:10.1200/JCO.1989.7.10.1447](https://doi.org/10.1200/JCO.1989.7.10.1447); Moertel et al. (1990), [doi:10.1056/NEJM199002083220602](https://doi.org/10.1056/NEJM199002083220602) |

## License

The code is released under the MIT License (see `LICENSE`). Please cite the paper when using it.

## Contact

Taiwo Michael Ayeni, Department of Mathematics and Statistics, Georgia State University (tayeni2@gsu.edu).
