# Pre-specification W7. Small samples, fine strata, and a minimum cohort size

Status: frozen on 2026-11-23 after independent review. Written before any W7 computation.
Uses the Gamma-Poisson (GP) estimator of `prereg/W5_eb.md` (Sections 2 to 4) and the
common grid and WIS of `prereg/W6_bayes.md` Section 5.

## 1. Known before writing

Seen: the maturity factors of Table 3; the paper's statements that a national fatality
cohort averages six complaints and that the correction is well behaved above roughly 50
complaints per cohort; the held-out fatality results at h = 0 (bias +41.9 percent, mean
absolute error 108.1 percent, coverage 60 percent) and the one-in-three share of zero
current counts there; the plan's M3 examples (N_min about 16, 45, 21). Known by algebra
(stated in the independent review): the chain ladder's interval, a plug-in that draws the remainder
around C (1 - F) / F, has limiting 90 percent coverage near 2 Phi(1.645 sqrt(F)) - 1 for a
Poisson stream (about 0.60 at F = 0.264, 0.76 at F = 0.508), because it omits the binomial
variance of C itself; with finite phi its coverage rises with mu. Nothing about simulated,
thinned or strata error has been computed.

## 2. Closed form (M3)

N_min(F, c) = (1 - F) / (F c^2). Second form, "pooled national factor applied to a stream of
eventual size N": relative RMSE^2 = (1 - F) / (F N) + v_F(h), N_min = (1 - F) / (F (c^2 -
v_F(h))) when c^2 > v_F(h), otherwise "not attainable". v_F(h) = Var(log F_hat_b(h)) over
the B = 500 national multinomial bootstrap draws at T = 2026-06 (seed 20260723, regenerated
in Step 4 stream order and saved) plus the mean over the 30 evaluation origins of
(kappa_s(h) |stale_s(h)|)^2. kappa is the chain ladder's leftover training residual moment,
not a pure drift variance, so the second form is labeled a relative RMSE, not a coefficient
of variation. Table: six streams, h in {0, 1, 2, 3, 6, 12}, c in {0.10, 0.25}, both forms.

## 3. Simulation (descriptive for the GP; decides mu_CL for the chain ladder)

- Expected eventual cohort size mu in {1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200,
  500}; delay curves F_true(h) = F_hat_s(h) at T = 2026-06 for all six streams;
  h in {0, 1, 2, 3, 6, 12}.
- Dispersion of N from a fixed grid, not from the fitted phi_s: Poisson, NegBin size 10,
  NegBin size 2. C(h) | N ~ Binomial(N, F_true(h)).
- Estimation error: each replicate draws one bootstrap draw F_b* of the stream's saved
  national draws as the analyst's factor. The analyst's interval draws are centered on it:
  log F'_b = log F_b* + (log F_b - log F_hat) for all 500 draws.
- Chain ladder: N_hat = C / F_b*; interval from F'_b times negative binomial arrival of the
  remainder with the stream's fitted phi_s (as in Step 4), no drift.
- GP: W5 Sections 2 to 4 verbatim, with 35 preceding simulated cohorts (ages 12 to 35 at the
  simulated origin, observed at their own maturity with F_b*), redrawn per replicate;
  phi_s as in W5; drift off.
- Scenarios: (i) stationary (the GP's own model, so the GP is near-optimal by construction;
  stated in the text); (ii) linear trend: mu rises 2 percent per month over the 35 reference
  cohorts and the scored cohort; (iii) surge: the scored cohort has 2 x mu.
- 20,000 replicates per cell, chunked; seed 20261123.
- Metrics: relative bias E[N_hat - N] / mu; relative RMSE / mu; 90 percent coverage of N
  (reported beside the analytic plug-in limit of Section 1); share with C = 0 and, for those,
  each estimator's mean estimate and interval width. The closed forms are printed beside the
  chain ladder's simulated relative RMSE (a code check, since the process is binomial).
- One figure: relative RMSE and coverage against mu by horizon, both estimators, severe and
  fatality curves, scenario (i); others in the supplement.

## 4. Thinning of the national severe stream (real data)

- Each complaint kept independently with probability p_k = k / m_sev, k in {5, 10, 20, 50,
  100}, m_sev the mean C(t, 36) of severe cohorts 2016-01 to 2023-06 at T = 2026-06; thinning
  done once per (k, r) on the full complaint table, then censored at each origin; 20
  thinnings per k, seeds 20261123 + 1000 k + r.
- Arm A (primary, used in Section 6): thinned counts with F, bootstrap draws (B = 200),
  drift scale and phi from the un-thinned national severe stream at each origin; GP with the
  same F and draws and its prior from the thinned stream's own history.
- Arm B (reported): Step 4 unchanged on the thinned stream (own F), showing the cost of not
  pooling.
- Scale for every metric: p_k times the mean un-thinned C(t, 36) of the scored cells at that
  h. Metrics on evaluation origins, h in {0, 1, 3, 6, 12}: relative bias, relative MAE,
  relative RMSE, 90 percent coverage, share of C = 0; pooled over the 20 thinnings, with the
  between-thinning standard deviation. Thinning keeps each cohort's delay distribution,
  trend and seasonality.

## 5. Real strata

- The 214 make x family streams of the core sweep (rules of `05_case_studies.py`).
- Both estimators use the pooled national severe F_hat, the same bootstrap draws and the
  same drift scale at each origin; only the GP prior comes from the stratum's own history.
  Chain-ladder interval: those draws, the drift factor, negative binomial arrival with the
  national severe phi (the same arrival rule as Section 3).
- Groups by the stratum's mean C(t, 36) over cohorts 2016-01 to 2018-12 (mature before the
  first evaluation origin): [0, 1), [1, 2), [2, 5), [5, 10), [10, 20), [20, infinity).
  Group metrics on evaluation origins, h in {0, 1, 3, 6, 12}, as pooled ratios: mean error,
  mean absolute error and root mean squared error each divided by the group's mean realized
  count over the scored cells; 90 percent coverage; share of C = 0; share of stratum-origins
  where W5's m floor binds; number of strata.
- Delay-curve check for the ten strata with the most severe complaints in cohorts 2018-07 to
  2023-06: empirical F_g(h) on those mature cohorts against the national empirical curve on
  the same cohorts (`F_onestep` form); max absolute gap and gaps at h = 0, 1, 3; reference
  gap from 1,000 multinomial resamples of the national curve at the stratum's size (seed
  20261134).

## 6. Thresholds and guidance (fixed)

Per stream curve and h, from Section 3 scenario (i):
- mu_CL(h): the smallest grid mu such that the chain ladder's relative RMSE is at most 0.25
  at that mu and at every larger grid mu. Outcomes "below 1" and "not reached at 500" are
  reported as such. Coverage is reported beside it and is not part of the definition
  (Section 1 explains why).
- mu_pool(h): the smallest grid mu such that the chain ladder's relative RMSE is at most 0.50
  at that mu and at every larger one. Below it, the guidance advises pooled monitoring only.
- The stream-level recommendation uses h = 0. For the six national streams, W5 Section 9
  takes precedence; W7 thresholds govern only stream sizes not observed there.
- Whether the GP is recommended below mu_CL is decided on real data, not by the simulation:
  in thinning Arm A at k below mu_CL(0) of the severe curve, and in the strata groups below
  mu_CL(0), the GP is recommended if its relative RMSE is lower than the chain ladder's by
  more than two standard errors (between-thinning standard deviation divided by sqrt(20) for
  thinning; a bootstrap over strata, 1,000 resamples, seed 20261135, for strata). Scenarios
  (ii) and (iii) are reported as the cost of the GP's prior when the stationary assumption
  fails.
- Check against real data: for the severe curve, at each (k, h), the ratio of Arm A's relative
  RMSE to the simulated value at mu = k (scenario (i), Poisson-free grid point closest in
  dispersion: NegBin size 10). If the ratio exceeds 1.5 and the absolute difference exceeds
  0.05 at any h <= 3 for some k, the severe-curve mu_CL and mu_pool are restated as the
  smallest k in the thinning grid that meets the same criteria on Arm A. Fatality-curve
  thresholds stay simulation-based and are flagged as not checked on real data.
- The precautions paragraph (pooled factors; check a stratum's own curve against the
  reference gap; always report intervals; a zero is not read as a nowcast of zero) is
  written after these results and quotes the thresholds as computed.

## 7. Code and outputs

`analysis/17_small_samples.py`, outputs to `results/extended/w7/`. Logs the SHA-256 of this file
and of `W5_eb.md`, and checks `prereg/FROZEN.csv`.

## 8. Amendments

None yet.

## 9. Interfaces

W5 provides the estimator with F, draws, kappa, stale and phi as inputs; W6 provides the
quantile grid and WIS (reported for strata and thinning in the supplement).

## 11. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Section 6: mu_CL and mu_pool are defined on the NegBin size 10 dispersion; Poisson and size 2
   are reported beside them.
2. Section 6, GP rule: horizon h = 0. Decided per size band [1, 2), [2, 5), [5, 10), [10, 20),
   [20, infinity) of mu, each thinning level k mapped to its band; the GP is recommended in a
   band only if both the thinning Arm A results and the strata group in that band meet the
   criterion; otherwise "not recommended, mixed evidence". "Two standard errors" refers to the
   paired difference in relative RMSE (GP minus chain ladder), per thinning (standard deviation
   over the 20 thinnings divided by sqrt(20)) or per bootstrap resample of strata. mu_CL(0) is
   read after any restatement by the real-data check.
3. Section 4: Arm A uses the first 200 of the 500 bootstrap draws of the national severe stream
   saved by the W6 rerun at each origin; Arm B uses `default_rng` seeded with the thinning seed.
   Section 3: one generator per simulation cell, `SeedSequence([20261123, curve, mu index,
   h index, dispersion index, scenario index])`, so results do not depend on chunk size.
4. Section 5: strata are binned on cohorts 2015-02 to 2018-01, which are mature at the first
   evaluation origin (2021-01) and disjoint from every scored cohort.
5. Section 3: simulate ages 1 to 35 before the scored cohort; the 24 at ages 12 to 35 are the
   GP's reference cohorts (W5); in scenario (ii) mu is the scored cohort's mean; F'_b is capped
   at 1 after re-centering.
6. Section 2: the draws at T = 2026-06 are the ones produced by the exact replay of
   `live_nowcast` that W11a performs and saves (A = S2), not a new set.
7. The GP decision here uses relative RMSE on purpose (the quantity behind the minimum-cohort-size threshold); W5 uses
   WIS and scaled MAE for the national streams. The group comparison here (max gap, `F_onestep`
   form, reference gap) differs on purpose from W4 item 9, which reads relative error of the
   pooled factor for the paper's pooled groups; both are reported.
