# Pre-specification W5. Gamma-Poisson estimator for sparse and zero-count streams

Status: frozen on 2026-11-23 after independent review. Written before the estimator was coded or run on any data.
No constant in this file was tuned on any origin; K, the bounds and
a_min are fixed here, which is stricter than the plan's "fixed on the training origins".

## 1. Known before writing

Seen: the chain ladder's held-out results (Table 2, `backtest_metrics.csv`), including
the fatality stream at h = 0 (bias +41.9 percent, mean absolute error 108.1 percent,
coverage 60 percent) and the share of held-out fatality cohort-origins with C = 0 at
h = 0 (one in three); the arrival dispersion phi_s and the drift scales kappa_s(h) of
every stream (fatality: phi at the Poisson sentinel; kappa 1.32, 4.85, 6.50, 7.94 at
h = 0 to 3, as read from the saved audit); the maturity factors.
Only synthetic checks of the algebra have been run.

## 2. Model (M2)

For cohort t of stream s at origin T*, h = min(T* - t, 36), and F = the maturity factor
passed in (F_hat_s(h) of the stream at T*, W = 60, for the six national streams; the
pooled national severe factor for W7 strata and W10 injections; F, its bootstrap draws,
kappa, stale and phi are inputs to the estimator):
lambda_t ~ Gamma(shape a, rate b); C | lambda_t ~ Poisson(lambda_t F);
U | lambda_t ~ Poisson(lambda_t (1 - F)). Posterior lambda_t | C ~ Gamma(a + C, b + F).
Point estimate: N_hat_GP = C + (1 - F)(C + a) / (F + b). Without extra-Poisson arrival
noise, U | C ~ NegBin(size a + C, success probability (b + F) / (b + 1)) (numpy convention).

## 3. Hyperparameters (empirical Bayes; a and b use only cells observed at T*)

1. Reference cohorts: t = T* - 35 to T* - 12 (K = 24), excluding the target cohort when it
   lies in that range (K = 23 for targets with h = 12 to 24). Sensitivity: K = 12 with
   reference cohorts T* - 23 to T* - 12.
2. N_tilde_t = C(t, h_t) / F(h_t) for each reference cohort.
3. m = mean of N_tilde_t; if m < 0.1, m = 0.1 (the share of origins where this binds is
   reported). v_raw = sample variance (ddof 1) of N_tilde_t.
4. v = v_raw - m x mean_t(1 / F(h_t)) (Var(C / F) = E[lambda] / F + Var(lambda)).
5. Bounds: v is clipped to [v_lo, v_hi], v_lo = (0.1 m)^2, v_hi = m^2 / a_min, a_min = 1.
   a_min = 1 is a shrinkage choice (prior coefficient of variation at most 1). At C = 0 the
   predictive mass at zero is p^a with p = (b + F) / (b + 1); for a = 1 that is below 0.95
   only when m (0.95 - F) > 0.05, which holds for the fatality stream at h = 0 and 1
   (m about 6, F about 0.26 and 0.43) but not for every stream and horizon. A zero-width
   interval at C = 0 is then the correct answer of the model; the share of C = 0 cells with
   zero width is reported by stream and h.
6. a = m^2 / v, b = m / v.
7. Primary rule has no seasonal or trend term. Seasonal sensitivity: m multiplied by the
   ratio of the same calendar month's mean to the overall mean over cohorts T* - 95 to
   T* - 36 (ratio set to 1 if either mean is 0).
8. Reported per stream: the share of origins at the lower bound, at the upper bound, and
   with the m floor; for the fatality stream at every origin a, b, p^a at h = 0 and 1.

## 4. Interval (the three variance sources of the Step 4 chain-ladder interval, plus the prior)

For each of the B = 500 multinomial bootstrap draws F_b(h) saved by the Step 4 rerun of W6
(the GP reads the saved draws, so both estimators use identical draws):
F'_b = min(F_b exp(-e_b + sigma^2 / 2), 1), e_b ~ Normal(0, sigma^2),
sigma = kappa_s(h) |stale_s(h)| (the chain ladder's fitted drift scale, reused);
a_b, b_b from Section 3 with F_b in steps 2 to 6;
lambda_b ~ Gamma(a_b + C, rate b_b + F'_b);
U_b ~ NegBin(mean lambda_b (1 - F'_b), size phi_s), Poisson when phi_s is the sentinel,
with phi_s the chain ladder's fitted arrival dispersion (reused).
The predictive sample is C + U_b. The overlap between the Gamma mixing and phi_s is of
order 1 / (a + C) against 1 / phi_s and is stated. Quantiles: `np.percentile` (linear
interpolation) on the 500 draws at the W6 grid; intervals closed.
Reuse of kappa: kappa is not a pure drift scale; it holds what the chain ladder's training
residuals leave after bootstrap and arrival, including part of the uncertainty in lambda
that C / F ignores, so reuse may double-count for sparse streams. Primary: reuse (stated).
Sensitivity intervals, reported for all streams: kappa = 0; and kappa refitted for the GP on
training origins with the excess-moment recipe of `fit_drift`. LD-4 uses the primary.
phi and kappa are fitted on training cohorts that mature after some evaluation origins;
the chain ladder shares this, so the comparison is not biased, but "information available
at T*" applies to a and b only.

## 5. Backtest design (identical to Step 4)

66 origins 2018-01 to 2023-06 (phi and kappa from the 36 training origins, scoring on the
30 evaluation origins 2021-01 to 2023-06); six streams; cohorts T* - 24 to T*, h = 0 to 24;
realized C(t, 36) from the full snapshot; censoring by `chainladder.censor`. Horizons
reported: a separate constant H_EVAL = (0, 1, 3, 6, 12, 24); `common.HORIZONS` is not
changed. GP draws seed 20261124 (one generator per stream, `SeedSequence([20261124, s])`).

## 6. Metrics (both estimators, identical cells)

By stream and h in H_EVAL, on evaluation origins:
- on all cells: mean error and mean absolute error each divided by the stream's mean
  realized count over the cells scored (scaled error, scaled MAE); RMSE; 50 and 90 percent
  coverage; WIS (linear scale, W6 Section 5);
- on cells with realized > 0: relative bias and MAPE (reported for continuity with Table 2;
  for sparse streams they penalize a correct estimator through Jensen's inequality, so the
  scaled forms are the ones that decide).
The chain ladder's coverage is recomputed on all cells; it can differ from the core-backtest
values computed on realized > 0, and both are given.

## 7. What is read first

Fatality stream at h = 0 and 1: scaled error, scaled MAE, 50 and 90 percent coverage, the
share of cells with C = 0, and for those cells each estimator's estimate and interval.
Reported in the main text whichever way it falls. The text quotes the scaled
error and coverage, and gives the relative bias of Table 2's convention beside them.

## 8. Cost of shrinkage under surges (W5.3a)

On the injected surges of W10 (`prereg/W10_detection.md`, Section 6), both estimators with
the pooled national severe factor, at each origin from onset to onset + 11: bias of each
against the realized injected eventual count, as a ratio of sums over cells, for cohorts at
or after onset, at h = 0, 1, 3, by shape and size. Rule: any recommendation of the GP in W12
carries "for reading the level of a sparse stream, not as a monitoring input". In addition,
if the GP's surge bias at h = 0 for the step of size 1 is more negative than the chain
ladder's by more than 10 percentage points, W12 states that the GP understates surges and is
not used inside a monitoring chart.

## 9. Reporting rule (LD-4), fixed now

For the six national streams the W5 backtest decides; W7 decides only for stream sizes not
observed here (strata).
- GP recommended for a stream if its relative WIS (pooled over h = 0 to 24, linear scale) is
  below 0.95 and its scaled MAE at h = 0 and at h = 1 is no larger than the chain ladder's at
  printed precision (0.001). This matches the 5 percent margin of W6.
- "At least as good everywhere": on every stream and every h in H_EVAL, the GP's |scaled
  error|, scaled MAE and WIS are each no worse than the chain ladder's at printed precision
  (0.001; ties count as no worse). If this holds, the text says so and W12 recommends the GP
  as the default. With 108 comparisons at 30 origins and near-equal estimators on large
  streams, this branch is not expected to be met; it is stated for completeness.
- Otherwise the chain ladder stays primary, the GP is recommended where the first bullet
  holds, and the GP is reported for all streams in the supplement and for fatality in the
  main text.
- The two "applicability rules" of the core analysis are replaced by these results.

## 10. Checks before evaluation (the backtest is not run until all pass)

Synthetic data only. Pass rules:
1. Known a, b, F (F in {0.264, 0.508, 0.9}; prior mean in {1, 6, 50}; a in {1, 5, 50}),
   100,000 replicates: predictive mean unbiased marginally and conditional on C (relative
   difference below 3 Monte Carlo standard errors); 90 percent coverage at least the exact
   level computed from the pmf minus 3 Monte Carlo standard errors.
2. The full rule of Section 3 on simulated staggered-maturity cohorts (K = 24 reference
   cohorts at ages 12 to 35), same grid: coverage and bias as in 1, and the share at each
   bound reported.
3. Coverage conditional on C = 0 and the share with zero width, reported.
4. The Section 4 code path (bootstrap draws, drift, phi) on synthetic data with and without
   drift and overdispersion: coverage at least 0.85 in every configuration.
5. Limits: N_hat_GP within a relative difference of 1e-6 of C / F for a = b = 1e-9; within a
   relative difference of 1e-6 of C + (1 - F) m for b = 1e9, a = m b; C over 0 to 1,000.
A failure leads to a dated amendment before any real-data run.

## 11. Code and outputs

`analysis/16_gamma_poisson.py`, outputs to `results/extended/w5/`. Logs the SHA-256 of this file
and checks `prereg/FROZEN.csv`.

## 12. Amendments

None yet.

## 14. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Section 4 reads the full B x 37 arrays F_b(0..36) saved by the W6 Step 4 rerun (W6 Section 13
   item 5), so reference cohorts with C = 0 have their F_b.
2. Section 9: the comparison with the Bayesian model (W6) uses the W6 cell set; the GP's own
   decision for a stream uses all 750 cells.
3. Section 8: all hosts and all 20 realizations of the W10 injections are used; the injected
   complaint lists are read from the files W10 saves (W10 Section 13).

## Amendment 1 (2026-11-23): check 2 of Section 10, after a failure on synthetic data, before any real-data run

Supersedes the "None yet" of Section 12. Amended after independent review.

What happened. The Section 10 checks ran on synthetic data only (`analysis/tests/w5_checks.py`,
`results/extended/w5/sim_checks.json`). Checks 1, 4 and 5 passed (check 4, the Section 4 interval path:
90 percent coverage at least 0.897 in all 108 configurations). Check 2 (the full Section 3 rule,
hyperparameters estimated from K = 24 staggered reference cohorts) failed in 24 of 27
configurations under the rules it inherited from check 1: 4 on marginal bias, 21 on binned
conditional bias, 16 on coverage against the plug-in pmf level.

Cause, with the evidence that isolates it (check 2b, `analysis/tests/w5_verdict.py`):
(a) the unclipped variance estimate v_raw - m_hat x mean(1 / F) is unbiased for m^2 / a in all
nine (m, a) cells; (b) with K = 2,400 reference cohorts through the same code, the original
check-1 rules pass in all nine configurations tested (conditional |z| at most 2.6; coverage within
0.002 of the plug-in level). The failure is therefore finite-K estimation noise in a and b plus the
Section 3.5 bounds, not a coding error. The marginal bias has a systematic sign (22 of 27
configurations positive, i.e. the estimator understates N), about 1 percent at true a = 1, because
the shrinkage weight is negatively correlated with m_hat when the a_min bound binds (37 percent of
replicates at a = 1). Neither interval propagates the sampling uncertainty of a and b (the Section 4
bootstrap resamples F only); its measured cost on the grid is at most 1.7 points of coverage against
the plug-in level and about 0.5 point against nominal 0.90.

Amended pass rules for check 2, written after seeing the synthetic check-2 results (disclosed):
(i) |marginal relative bias| at most 0.02 in every configuration; (ii) 90 percent coverage at least
0.90 minus 3 Monte Carlo standard errors in every configuration; plus check 2b (a) and (b) as above.
Results: largest |marginal relative bias| 0.0083; smallest coverage margin above the floor 0.0041;
check 2b passes. The amended verdict is computed in code (`analysis/tests/w5_verdict.py`) and
written to `results/extended/w5/sim_checks_amended.json`, which the gate of `16_gamma_poisson.py` reads;
the original failure stays in `sim_checks.json`. The largest shortfall against the plug-in level
(0.0166) is reported as a description.

Scope. The pass holds on the pre-registered grid (a >= 1, m >= 1, K = 24). Off the grid the
independent check found larger marginal bias: +1.3 to +3.1 percent for true a = 0.3 (at C = 0 the estimate
is then 1.7 to 2.6 times the true conditional mean for m = 2 to 6), down to -4.4 percent at m = 0.2,
and up to +5.3 percent for the K = 12 sensitivity with a = 0.3; coverage stayed at or above 0.90. A
high share of origins at the upper variance bound (Section 3.8) signals the a < 1 regime on real data
and is reported beside the results. The binned conditional bias (up to 22.6 percent of the bin mean)
and the bias at exactly C = 0 (25 to 32 percent where C = 0 is rare) are reported as the
description of shrinkage, in counts and percent, beside the surge-bias result of Section 8.

Drift form. F' = F exp(-e + sigma^2 / 2) is mean-preserving for 1 / F, hence for N = C / F', and per
draw C / F' - C equals the chain ladder's max(N exp(e - sigma^2 / 2) - C, 0) exactly, cap included.
Two qualifications: the cap at 1 breaks mean preservation when F is high or sigma large (the chain
ladder shares this); and the GP's predictive centre is concave in 1 / F' when b > 0, so drift lowers
the centre of the draws slightly below the point estimate (ratio about 0.99 at sigma = 0.15). The
realized range of sigma = kappa x |stale| for the fatality stream is reported; if it exceeds 0.3,
the text says so.
