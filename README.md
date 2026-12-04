# Correcting Reporting Delays in NHTSA Vehicle Complaint Counts

Code, derived data and results for the paper *Correcting Reporting Delays in NHTSA Vehicle
Complaint Counts: Maturity Factors for Defect Surveillance* (Rafe and Das).

Complaints to the National Highway Traffic Safety Administration (NHTSA) record an incident
date and a receipt date, so the counts of recent incident months are incomplete: many of their
complaints have not yet arrived. This repository reconstructs the complaint stream at the record
level, measures the reporting delay on mature cohorts, estimates maturity factors with a
rolling-window chain ladder, corrects recent counts with stated uncertainty, and evaluates the
correction on held-out origins, on a later snapshot of the file and in a monitoring experiment.

## Repository layout

```
analysis/                 all scripts (steps 01-37), shared modules and tests
Data/processed/           the analysis-ready complaint table (Parquet, 15 MB)
results/                  outputs of the core pipeline (steps 01-11)
  tables/                 maturity factors, delay quantiles, triangles, backtest inputs
  audits/                 per-step audit records, gate outcomes and the backtest scoreboard
  figures/                the figures of the paper (Figure 1 also as its draw.io source)
results/extended/         outputs of the further analyses (steps 12-37), one folder per analysis
prereg/                   pre-specification files of the further analyses
supplement/
  nowcast_count/          function that applies the maturity factors, its data tables, tests and README
  positioning_*.csv, .md  evidence behind the comparison table of the literature review (Table 1)
CHECKSUMS.txt             SHA-256 checksums of the raw NHTSA files of the July 3, 2026 snapshot
```

## Reproducing the results

The analysis-ready table is included, so the statistical results can be reproduced without
downloading the raw files.

```bash
python -m venv .venv
.venv/Scripts/activate          # source .venv/bin/activate on Linux and macOS
pip install -r requirements.txt
python analysis/02_delay_analysis.py   # then steps 03 to 11 in the order of run_all.py
```

Steps 02 to 11 read `Data/processed/complaints_nowcast.parquet` and write `results/`.
`run_all.py` runs all eleven core steps in order, starting with step 01, which needs the raw
files (below), and resets `results/audits/qa.md` first, so the gate log reflects exactly one
clean run. The further analyses are run one script at a time, in the
order of the table below, and write only to `results/extended/`. Each checks that its
pre-specification file in `prereg/` is present before it evaluates anything. The Bayesian
benchmark (`22_bayes_benchmark.R`, `22b_bayes_negbin.R`) needs R and JAGS. Three large
intermediate files (the rebuilt complaint tables of the snapshot check and of the
reconstruction, and one bootstrap array) are not versioned; the scripts that use them
regenerate them.

To rebuild from the raw data instead, download the complaint flat files from the NHTSA public
file server, place them in `Data/`, verify them against `CHECKSUMS.txt`, and run step 01 first.
The raw files total about 4.8 GB and are not versioned. NHTSA republishes them continuously, so
a download made today will not match the July 3, 2026 snapshot used for the published numbers;
the checksums show whether a copy is the same one.

## Pipeline

Core pipeline (writes `results/`):

| Step | Script | Produces |
| --- | --- | --- |
| 01 | `01_build_complaints.py` | record-level complaint table with incident and receipt dates |
| 02 | `02_delay_analysis.py` | delay quantiles, empirical curves |
| 03 | `03_triangle_nowcast.py` | reporting triangles, chain-ladder factors, unit tests |
| 04 | `04_backtest.py` | rolling-origin backtest, prediction intervals, coverage |
| 05 | `05_case_studies.py` | case studies of the monitored streams |
| 06 | `06_figures.py` | figure panels |
| 07, 11 | `07_tables.py`, `11_tables34.py` | tables |
| 08 | `08_robustness.py` | specification variants |
| 09, 10 | `09_summary.py`, `10_qa_audit.py` | results summary and cross-step checks |

Further analyses (write `results/extended/<folder>`; pre-specification in `prereg/`):

| Script | Analysis | Folder | Pre-specification |
| --- | --- | --- | --- |
| `14_hazard_model.py` | discrete-time reporting hazard model | `w8` | `W8_hazard.md` |
| `15_cl_diagnostics.py` | chain-ladder diagnostics and group similarity | `w4` | `W4_diagnostics.md` |
| `26_backtest_grid.py` | backtest on the full grid of origins | `w6` | `W6_bayes.md` |
| `16_gamma_poisson.py`, `16b_gp_surge.py` | Gamma-Poisson estimator for sparse counts | `w5` | `W5_eb.md` |
| `17_small_samples.py` | minimum cohort sizes, thinning and strata checks | `w7` | `W7_small_samples.md` |
| `18_monitoring_sim.py`, `19_monitoring.py` | monitoring experiment | `w10` | `W10_detection.md` |
| `20_reconstruction.py` | reconstruction check | `w3` | `W3_reconstruction.md` |
| `21_snapshots.py` | check on later snapshots | `w11a` | `W11a_snapshots.md` |
| `22a_export_triangles.py`, `22_bayes_benchmark.R`, `23_scoring.py` | hierarchical Bayesian benchmark and scoring | `w6` | `W6_bayes.md` |
| `22b_bayes_negbin.R`, `23b_scoring_negbin.py`, `23c_negbin_r_report.py` | negative binomial benchmark | `w6nb` | `W6b_negbin.md` |
| `37_paired_fatality.py` | paired comparison in the fatality stream | `w6c` | `W6c_paired.md` |
| `24_channel.py` | channel-stratified factors | `w9` | `W9_channel.md` |
| `25_linkage.py` | agreement with investigations and recalls | `w11b` | `W11b_linkage.md` |
| `27_function_data.py` | data tables of the `nowcast_count` function | `supplement/nowcast_count/data` | |
| `28_m1_check.py`, `29_all_consumer_codes.py`, `35_table1_single_row_within.py`, `36_beyond_cap_share.py` | further checks quoted in the paper | `m1`, `w0_7`, `w3`, `beyond_cap` | |

Scripts `12_numbers.py`, `13_untraced_numbers.py` and `30` to `34` assemble the numbers, tables
and supplementary material of the paper from these outputs; they need the manuscript sources,
which are not part of this repository. `chainladder.py` holds the estimator and the censoring
gate, `gp_estimator.py` the Gamma-Poisson estimator, `scoring.py` the interval scores,
`common.py` the shared constants and paths, and `figstyle.py` the figure styling.

## Method in brief

Complaints are arranged in a reporting triangle indexed by incident month and reporting delay
in months. Development factors are estimated by the chain ladder on a rolling 60-month window of
cohorts that are mature at the point of estimation, which yields a maturity factor for each
severity stream and each number of months elapsed. Dividing a partial count by its maturity
factor gives the corrected count. Prediction intervals combine sampling error in the estimated
delay distribution (a model-consistent multinomial bootstrap), the stochastic arrival of the
complaints not yet received (negative binomial), and drift in the delay distribution, whose
scale is read at each origin from the gap between a 60-month and a 24-month fit of the same
censored triangle. Sparse or zero cohorts use a Gamma-Poisson estimator with an empirical-Bayes
prior.

Leakage discipline is enforced in one place: at each forecast origin the factors, the bootstrap,
the dispersion and the drift scale see only the output of a single censoring function, and a
direct test confirms that no cell later than the origin survives it.

## Data source

Complaint flat files published by the NHTSA Office of Defects Investigation, downloaded on
July 3, 2026. The files are United States government works in the public domain. No file in this
repository contains personally identifying information; the complaint narratives are excluded
and only the structured fields are retained.

## Licence

Code is released under the MIT Licence, in `LICENSE`. Derived data files under `Data/processed/`
and `results/` may be reused under CC BY 4.0 with attribution to the paper.

## Citation

Rafe, A., and Das, S. Correcting reporting delays in NHTSA vehicle complaint counts: maturity
factors for defect surveillance. Manuscript under review. Please cite the paper when using this
code or the derived data.
