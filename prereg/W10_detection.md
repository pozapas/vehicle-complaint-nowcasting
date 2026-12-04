# Pre-specification W10. Monitoring with memory, calibrated charts, injection experiment

Status: frozen on 2026-11-23 after independent review. Written before any W10 computation.
W5.3a uses the injections of Section 6.

## 1. Known before writing

Seen: the core detection results (Hyundai and Kia case alarm months May 2017, August
2017 and later for the core nowcast, maturity-matched and naive arms; 214 of 371
candidate streams monitored; the share of streams alarming per arm; the finding that the
corrected score changes which streams alarm rather than when, at matched alarm volume).
The core "maturity-matched" arm (`naive_matched` in `05_case_studies.py`) scores
C(t, 0) against the mean and sd of the same calendar month's counts at their own delay 0;
it uses no maturity factor. By algebra (not from the code), the F-based adjusted
statistic and the corrected statistic defined below are equal at every horizon h. No chart
with memory, no multi-horizon statistic, no calibration and no injection has been run.

## 2. Streams, months, inputs

- Streams: the 214 make x component-family streams of severe consumer complaints of the
  core sweep (rules of `05_case_studies.py` unchanged), and the three fixed cases.
- Months T* = 2005-01 to 2023-06; only cells with t + d <= T* are used. A stream is
  monitored at T* only if its five-year baseline sum (the arm's baseline values) is at
  least 1; the same rule for every arm.
- Maturity factor: the pooled national severe F_hat(h) re-estimated at each T* on the
  censored national triangle, W = 60 (as in the core pipeline). The real F_hat(T*) map is used by
  the statistic code in simulations too.
- Baseline of cohort t at T*: the five same-calendar-month cohorts t - 12k, k = 1 to 5.

## 3. Arms

For cohort T* - h at month T*, h = 0 to 3, with B_k the baseline value of cohort
T* - h - 12k, mu = mean of B_k, sd = their sample sd floored at sqrt(max(mu, 1)):
- U, unadjusted: B_k = raw count as known at T*; z_U(h) = (C(T* - h, h) - mu) / sd.
- E, empirical own-delay (the core maturity-matched arm, extended to h): B_k =
  C(T* - h - 12k, h), the base cohort's count at its own delay h; z_E(h) = (C - mu) / sd.
- A, maturity-adjusted: B_k = chain-ladder nowcast of the base cohort at T*;
  z_A(h) = (C - F mu) / sqrt(F^2 sd^2 + mu F (1 - F)), F = F_hat(h).
- N, corrected: same B_k; z_N(h) = (C / F - mu) / sqrt(sd^2 + mu (1 / F - 1))
  (Equation 10 of the paper).
z_A(h) = z_N(h) for every h. Any chart whose input is one horizon's z is identical for A
and N by construction and carries no information on N against A; those charts are
reported for completeness and for comparisons with U and E.

Multi-horizon statistics (count-unit sums over h = 0 to 3; the sum of z-scores was not
used because it makes A and N identical again). For base year k let S_k be the sum over h
of the arm's baseline values (U, E: B_{k,h}; N: B_{k,h}; A: F_h B_{k,h}), V the sample
variance of S_1..S_5, floored at the Poisson value (mean of S_k, at least 1):
- MH_U = (sum_h C_h - mean S) / sqrt(V); MH_E likewise with own-delay baselines;
- MH_A = (sum_h C_h - sum_h F_h mu_h) / sqrt(V_A + sum_h mu_h F_h (1 - F_h));
- MH_N = (sum_h C_h / F_h - sum_h mu_h) / sqrt(V_N + sum_h mu_h (1 / F_h - 1)).
Estimating V from the base-year sums carries the year-level correlation of adjacent
cohorts. A chart with memory on MH uses each cohort in four consecutive months; the
calibration accounts for this.

## 4. Charts (design choices fixed here; no source attributed in this file)

Inputs x_T = z(0) or MH. Charts, each on both inputs (eight charts, four arms each):
S1, alarm when x_T > L; S2, alarm when x_T > L in two consecutive months, with the run
count reset to 0 after an alarm (a third exceedance does not alarm again); CUSUM,
S_T = max(0, S_{T-1} + x_T - k), k = 0.5, alarm when S_T > H, reset to 0 after an alarm;
EWMA, E_T = max(0, lam x_T + (1 - lam) E_{T-1}), lam = 0.2, alarm when
E_T > L sqrt(lam / (2 - lam)), reset to 0 after an alarm. All states start at 0 in 2005-01.
Nominal thresholds: S1 and S2 L = 3; CUSUM H = 5; EWMA L = 3. Nominal values are used for
arm U only, and descriptively.

## 5. Calibration (primary comparison)

- Target: alarm rate = total alarms / total monitored stream-months = 1/120, pooled over
  streams and simulated histories, chart states carried through (ARL0 = 120 months).
  Secondary target 1/60 (supplement). A strict operating point is also fixed from
  simulation only: the simulated in-control alarm rate of arm A under S2 on z(0) with
  L = 3; reported for the sweep and the case studies.
- In-control model for stream j. Developed count y_j(t) = C_j(t, 36) from the full
  snapshot (cohorts to 2023-06). Seasonal index s(m): the national severe developed
  monthly counts 2005-01 to 2019-12, each calendar month's mean divided by the overall
  monthly mean (one index for all streams). Annual level l_j(y): mean of the developed
  annual counts of years y - 1, y, y + 1 that exist in 2000 to 2023 (2023 counted as twice
  its January to June total), divided by 12. mu_j(t) = s(month of t) l_j(year of t),
  held constant within a year. One robustness pass: Pearson residuals
  (y - mu) / sqrt(mu + mu^2 / phi0) with phi0 from a first fit; months with residual above
  3 are excluded and l_j and phi_j refitted once. phi_j by moments over 2005-01 to 2019-12:
  phi = sum mu^2 / (sum (y - mu)^2 - sum mu), Poisson (1e6) if the denominator is at most 0.
  Var(N) = mu + mu^2 / phi. Cohorts with mu = 0 have N = 0.
- Simulated arrivals: each simulated complaint of stream j and cohort t gets a delay drawn
  from the stream's own complaints with valid delay at most 36 and incident month within
  12 months of t; if fewer than 30 exist, from the national severe consumer complaints of
  cohort t. Simulated histories cover 2000-01 to 2023-06, 200 per stream, seed 20261130.
- Calibration: for arms E, A, N, one threshold (L or H) common to all streams by bisection
  on the bracket [0, 20], stopping when the rate is within 2 percent of the target. Arm U,
  whose in-control mean is far below 0, is calibrated by a common shift c added to its
  input (x - c) with the nominal threshold held, bracket c in [-20, 20]; for CUSUM this is
  equivalent to calibrating k. If no root exists in the bracket, the chart-arm is reported
  as not calibratable. Per-stream simulated alarm rates are reported (distribution), and a
  sensitivity analysis calibrates within terciles of stream size (mean developed monthly
  count 2005 to 2019).
- Empirical check: quiet months are those T* for which the developed counts of cohorts
  T* - 5 to T* all lie within the mean +/- 2 sd of their five prior same-month developed
  counts (full snapshot). The alarm rate in quiet months is computed on the real data and
  on the simulated histories with the same filter, and the ratio real / simulated is
  reported. Simulation calibration stays primary. If the ratio is outside [0.5, 2] for a
  chart-arm, a recalibration on real quiet months is reported as a sensitivity analysis,
  and any claim of Section 9 must hold under both calibrations.
- Arm U is reported at its nominal threshold (realized alarm rate, detection delay) and
  at its calibrated shift.

## 6. Injection experiment

- Hosts: all 214 streams; three onsets per stream drawn uniformly without replacement
  from 2008-01 to 2021-06, seed 20261125.
- Extra intensity in month k = 1 to 12 after onset: step, delta max(mu_j(t), 1); ramp,
  delta max(mu_j(t), 1) k / 6 for k <= 6 and delta max(mu_j(t), 1) after; mu_j(t) is the
  in-control mean of Section 5. Sizes delta in {0.5, 1, 2}. R = 20 realizations per onset
  and shape (seed 20261132): extra complaints for delta = 2 are drawn as Poisson, and those
  for delta = 1 and 0.5 by binomial thinning of them with probability 0.5 and 0.25, so the
  sizes are nested and every arm and chart sees the same injected complaints.
- Delays of injected complaints: drawn with replacement from national severe consumer
  complaints of the same incident month with valid delay at most 36 (above the cap
  excluded, as `build_triangle` does). The pooled F_hat is not changed by injection.
- Replays run over the full monitoring period 2005-01 to 2023-06, with and without the
  injection, so chart states match the sweep.
- Delay of detection = m - onset, where m is the alarm month (for S2 the month of the
  second exceedance). An attributable detection is an alarm at m in [onset, onset + 11]
  in the injected replay with no alarm in [onset, m] in the paired uninjected replay.
- Clean set per chart: injections for which no arm's uninjected replay alarms in
  [onset, onset + 11]. Primary measures on the clean set, per chart, arm, shape and size:
  share detected within 12 months; median and mean delay among detections; mean delay with
  misses counted as 12; mean delay difference among injections detected by both arms of a
  pair. Results are averaged over the 20 realizations within host before the bootstrap.
  The all-injection version, the share of injections excluded from the clean set, and
  results by stream-size tercile are in the supplement. "Alarms before onset" (identical
  in both replays) are reported under that name.
- Paired comparisons at the calibrated thresholds: N against A, N against E, A against E,
  and each against U; differences with intervals from a bootstrap over host streams
  (2,000 resamples, seed 20261131).

## 7. Simulation check of M4 (first deliverable)

Synthetic streams with no seasonality: mu in {2, 5, 20} per month, phi in {0.5, 2, 10, 1e6};
delays from the pooled severe pmf of the cohort's own national empirical delays (with
drift) and, separately, from one fixed pmf (no drift); 500 histories of 282 months per
cell, seed 20261133; one onset per history uniform in months 97 to 258; step and ramp
surges, delta in {0.5, 1, 2}; thresholds calibrated to 1/120 on the same synthetic
in-control model. Reported: detection share and delays by arm and chart. Code checks that
must pass before W10 runs on real streams: z_A(h) = z_N(h) to machine precision for h = 0
to 3 on every simulated month; calibration within 2 percent of target; the new statistic
code reproduces `results/tables/case_z_traces.csv` for the three core arms (naive =
U on z(0), naive_matched = E on z(0), nowcast = N on z(0)) to 1e-9. A failed check means a
code fix, not a design change.

## 8. Empirical sweep and case studies

All charts and arms at the calibrated thresholds, at the strict operating point, and arm U
at nominal. Reported per chart and arm: alarms per stream-year, alarm episodes per
stream-year (alarm months separated by at most two months form one episode), and the
case-study alarm months. The core matched-volume comparison (which is arm E against
the core nowcast arm) stays in the supplement. Monthly partial counts by horizon
(h = 0 to 3), in-control means and variances are saved for every stream.

## 9. Claim rules (fixed, ARL0 = 120 only)

- Primary family: the four MH charts x {step, ramp} x delta = 1, eight cells. A gain of
  arm X over arm Y is established in a cell if, on the clean set, (a) X's detection share is
  at least Y's, (b) X's mean delay with misses counted as 12 is shorter with a bootstrap
  interval at level 1 - 0.05 / 8 that excludes zero, (c) that difference is at least 0.5
  month, and (d) the mean delay difference among injections detected by both is also in X's
  favor. All other cells are descriptive.
- Abstract and Conclusion sentence for N against A:
  N > A in some primary cells and A > N in none: name the chart and shape where N gained.
  A > N in some and N > A in none: state that applying the factors to the expectation
  detected earlier than applying them to the count, naming the chart and shape.
  Both occur in different cells: state that the better form depended on the surge shape,
  naming both.
  Neither: state that, at a common false-alarm rate, applying the factors to the count
  rather than the expectation did not change detection delay in these experiments.
- P4's narrow position ("a chart needs the maturity factors to set its reference") is
  stated only if A or N has an established gain over E in at least one primary cell and E
  has none over both A and N. Otherwise the text says the own-delay baseline, which uses
  no factors, detected about as well, and P4 is reworded to that result.
- Comparisons with U are reported at both thresholds and do not establish a gain of the
  correction unless the calibrated comparison meets the rule.
- Words: "alarm", not "alert"; "reference events" for investigations and recalls; "a surge
  whose onset is known by construction"; no "ground truth".

## 10. Code and outputs

`analysis/18_monitoring_sim.py` (Section 7), `analysis/19_monitoring.py` (Sections 5, 6, 8),
vectorized over histories, statistics computed once per history and charts bisected on the
stored inputs. Outputs to `results/extended/w10/`. Each logs the SHA-256 of this file and checks
`prereg/FROZEN.csv`.

## 11. Amendments

None yet.

## 13. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Chart names: S1 and S2 are renamed R1 and R2 throughout W10 and W11b, so they do not collide
   with the snapshot labels S1 to S3 of W3 and W11a.
2. Section 3, variance floor of the multi-horizon statistics: V is floored at
   sum_h w_h^2 max(mu_h, 1), with w_h = 1 for U, E and N and w_h = F_h for A. At H = 0 this
   reduces to the floors of the single-horizon z, and it keeps the A and N floors symmetric.
3. Sections 5 and 7: simulated histories start in 1999-01 (l_j defined over 1999 to 2023; the
   Section 7 histories have 294 months, onsets uniform in months 109 to 270), so the MH baseline
   exists from 2005-01.
4. Section 2, monitored months: z and MH are computed in every month (the regression check uses
   all months). A stream is monitored in a month, per arm and input, if the baseline sum is at
   least 1 (for MH: the sum over k of S_k). In an unmonitored month no alarm is possible, CUSUM
   and EWMA states are carried unchanged, the R2 run count is reset, and the month is left out
   of the rate denominator.
5. Section 9, P4 rule: "E has an established gain over neither A nor N in any primary cell".
6. Section 5, robustness pass: l_j(y) = sum of retained developed counts over the three-year
   window divided by the sum of s(m) over the same retained months. Stream-specific delay pools
   use cohorts at or before 2023-06 only.
7. Section 6: month k = 1 is the onset month, so the injected cohorts are onset to onset + 11.
8. Sections 6 and 9: intervals at level 1 - 0.05/8 use 10,000 bootstrap resamples over host
   streams (seed 20261131).
9. Section 8: the sweep saves, per stream, chart, arm and input, the alarm months and the
   monitored-month mask; the injection experiment saves the injected complaint lists (host,
   onset, shape, realization, cohort, delay, thinning level). W5 and W11b read these files.
10. Section 8: "alarm run" is used for alarm months separated by at most two months (the term
    "alarm episode" belongs to W11b, which defines it with 12 months).

## Amendment 1 (2026-11-23): calibration of discrete statistics and run rules, before any real-stream run

Amended after independent review. Written after seeing the synthetic Section 7 results only.

1. What happened. The Section 7 checks ran on synthetic streams only. The regression against
   `results/tables/case_z_traces.csv` passed (126 of 126 rows, largest difference 1.4e-14), and
   z_A(h) = z_N(h) held to machine precision (largest relative difference 1.0e-15). Calibration failed in
   23 of 768 chart-arm-cells: all are R1 or R2 on z(0), arm E (18) or arm U (5), mu = 2 or 5. The final
   bisection bracket is one floating-point step wide and the rate jumps across the 2 percent band there:
   with the sd floored at 1, z takes values C - k/5 for small baseline sums k, so its distribution has
   atoms (thresholds at 1.4, 1.6, 1.8, 3.2, 3.4, 4.0, 6.0). Nine CUSUM cells (mu = 20, phi = 0.5) had no
   root in the bracket [0, 20] (rate at H = 20 still 1.03 to 1.72 of target).
2. Discrete-limited rule, for every calibration (1/120, 1/60, the strict point, terciles, and the
   quiet-month recalibration of item 6), applied only when the bracket straddles the target: when no value
   gives a rate within the band, the calibrated value is the end of the final bisection bracket whose rate
   does not exceed the target (the smallest threshold L or H; for arm U the smallest shift c). The
   chart-arm is flagged "discrete-limited" and its achieved in-control rate is reported beside every result
   that uses it. Operational test (otherwise the check fails, so a coding error cannot pass as
   discrete-limited): final bracket width at most 1e-9 x max(1, |value|); rate at one end above 1.02 x
   target and at the other below 0.98 x target; returned value at the end with rate at most the target.
3. CUSUM bracket. For CUSUM the bracket for H is [0, 50] (widened before any real run). A chart-arm
   with no root in its bracket is "not calibratable"; a primary cell that needs it is "not evaluable",
   and the abstract sentence of Section 9 is formed on the evaluable primary cells with their number stated.
4. Unequal achieved rates in a pair. A gain of arm X over arm Y in a primary cell counts only if X's
   achieved in-control rate is at most 1.02 times Y's; otherwise X is recalibrated by the same rule to Y's
   achieved rate and rules (a) to (d) must also hold at that recalibration.
5. Uncalibratable arms. The clean set of a chart is built over its calibratable arms; pairs among
   calibratable arms are evaluated; a pair with an uncalibratable arm is "not evaluable", never "no gain".
6. Quiet-month recalibration (Section 5 consequence rule). If any arm of a chart triggers (real/simulated
   quiet-month rate outside [0.5, 2]), all four arms of that chart are recalibrated on the real quiet months,
   each to its own simulated quiet-month rate (like-for-like). If a recalibration fails, claims that need
   it are "not evaluable under the second calibration". This recalibration is not used for W11b.
7. Rule operationalization (Section 9). Point estimates are means over clean (host, onset) units, the 20
   realizations averaged within each unit first; intervals are percentile intervals from 10,000 resamples of
   host streams (all units of a resampled host included), at level 1 - 0.05/8 for the primary family.
   (a) X's detection share >= Y's (point estimates); (b) X's mean delay with misses counted as 12 is shorter,
   with the upper bound of the interval below 0; (c) that difference is at most -0.5 month; (d) the mean
   delay difference among injections detected by both arms, pooled over unit-realizations, is strictly below 0.
8. Strict operating point. Target rate = the simulated in-control rate of arm A, R2 on z(0) at L = 3, with
   that anchor chart-arm pinned at L = 3; every other chart-arm is calibrated to this rate.
9. Alarm runs (Section 8, descriptive): alarm months whose difference is at most 2 form one run.
10. Housekeeping. Section 7 is rerun with the same seeds after the code change; the gate of
    `19_monitoring.py` requires the prereg hash in `sim_checks.json` to equal the frozen hash; stream counts
    are asserted (371 candidates, 214 streams); no smoke run on real streams before the freeze.
