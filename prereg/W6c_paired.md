# Pre-specification W6c. Paired comparison of the Gamma-Poisson estimator and the Bayesian benchmark in the fatality stream

Status: written 2026-11-28, before any per-origin difference between the two estimators was
computed or viewed. Requested by the authors after `W6_bayes.md` Deviation 3. Inherits the cells,
scores and exclusions of `W6_bayes.md` (with Amendment 1, Deviations 1 to 3) and changes none of
them.

## 1. Known before writing, and why only the fatality stream

Seen: the pooled results of W6 for the fatality stream (Y3) on the common cells: relative WIS 0.745
for the Bayesian model and 0.747 for the GP (pooled WIS 0.363 and 0.364), relative WIS on the log
scale 0.741 and 0.717, 90 percent coverage at h = 0 of 0.893 and 0.929. Known from the cell file
without scores: 28 of the 30 origins are kept in Y3 (two Bayesian fits excluded), each with 25 cells
(h = 0 to 24). Not seen: any per-origin score, difference or sign. This file is therefore written
with knowledge of the pooled means, and its question is fixed here: is the pooled difference
between the two estimators distinguishable from origin-to-origin variation?

Only Y3 is tested because it is the only stream in which both the GP and the Bayesian model qualify
under `W6_bayes.md` Section 9, so it is the only stream where the choice between them arises.

## 2. Data and loss

- Cells: `results/extended/w6/w6_cells.csv`, stream Y3, rows with `excluded` false (the W6 common cells).
- Loss per cell: the W6 Section 5 WIS on the natural scale (`analysis/scoring.py`, `wis`), for the
  GP (`gp_q*`) and the Bayesian model (`by_q*`), against `realized`.
- Loss per origin: the mean WIS over that origin's 25 cells.
- Check against the reported results, before any test: for each method, the mean of the 28
  per-origin losses must equal the Y3 `wis` value of that method in `results/extended/w6/w6_pooled.csv`
  (`gamma_poisson`, `bayes`) to 1e-9; otherwise the script stops.
- Difference per origin: d(o) = L_GP(o) - L_Bayes(o). Positive d means the Bayesian model scored
  lower (better) at that origin.

## 3. Tests (fixed now)

Origins are consecutive months (2021-01 to 2023-06), and nowcasts at nearby origins share cohorts,
so the differences are not independent.

- Primary: mean of d with a 95 percent interval from a circular moving-block bootstrap. The 28 kept
  origins are sorted by `Tstar`, the two excluded origins are dropped and the sequence is closed up
  (positions 0 to 27), and blocks wrap around from position 27 to 0. Block length b = 4 (the integer
  above 28^(1/3)). Each resample draws ceil(28/b) block starts uniformly with replacement from the 28
  positions, concatenates the blocks and truncates to 28 values. 10,000 resamples, numpy
  `default_rng(20261128)`, percentile interval (2.5th and 97.5th percentiles of the resampled means).
  Two-sided p-value: the share of centred resampled means, mean* - mean(d), whose absolute value is
  at least |mean(d)|.
- Secondary (reported in the Supplementary material, never used to change the primary wording):
  (a) the same bootstrap with block length 8 (sensitivity to block length);
  (b) the count of origins with d > 0 (descriptive);
  (c) the primary analysis on the log-scale WIS (`wis(..., log=True)`), with d defined the same way.
- Level: 0.05, two-sided. No other test is run on these data for the paper.

## 4. Wording rules (fixed now; the text uses the branch the primary result selects)

- Interval contains 0: "Across the 28 origins the per-origin difference in interval score between
  the Gamma-Poisson estimator and the Bayesian model is not distinguishable from zero (mean
  difference D, 95 percent block-bootstrap interval [L, U])." The words "equivalent" and "tied" are
  not used.
- Interval above 0: "The Bayesian model's per-origin interval score is lower than the Gamma-Poisson
  estimator's (mean difference D, 95 percent block-bootstrap interval [L, U])." The protocol keeps
  the GP (Deviation 3) and its sentence states this measured advantage of the Bayesian model; the
  text says so.
- Interval below 0: "The Gamma-Poisson estimator's per-origin interval score is lower than the
  Bayesian model's (mean difference D, 95 percent block-bootstrap interval [L, U])." This does not
  reverse the W6 Section 9 ranking, which is fixed on the pooled score; the text reports both.
- In every branch, the Results sentence and the Supplementary material say in one clause that the
  test was specified after the pooled scores were known.
- A secondary result "disagrees" with the primary when one interval excludes 0 and the other
  includes it. If (a) or (c) disagrees, the text says so in one clause.
- D, L and U are printed to three decimals in WIS units, with the pooled WIS of each method beside
  them.

## 5. Code and outputs

`analysis/37_paired_fatality.py` (guarded by `prereg_guard.require_frozen("W6c_paired.md")`) writes
`results/extended/w6c/paired_fatality.json` and `results/extended/w6c/per_origin.csv`. Numbers enter the text
through `analysis/32_text_numbers.py`.

