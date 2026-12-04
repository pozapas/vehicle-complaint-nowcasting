# Pre-specification W4. Diagnostics of the chain-ladder assumptions

Status: frozen on 2026-11-23 after independent review. Written before any diagnostic was computed.

## 1. Known before writing

Seen from the paper and saved outputs: the backtest bias and coverage by stream and
horizon (Table 2, `backtest_metrics.csv`); the per-row staleness gap between the 60- and
24-month windows (`backtest_obs.csv`), which previews the size of drift at each horizon;
the fitted drift scales; the delay quartiles by year (`delay_drift.csv`, which show delay
shortening over time, so the direction of any cohort trend is known in advance); the
negative binomial size parameter of the nowcast residuals (`backtest_audit.json`). The
thresholds of Section 6 were written after seeing these; the manuscript appendix says so.
No residual, dispersion, heterogeneity, trend, or group-similarity statistic of the
reporting triangle itself has been computed.

## 2. Data, streams, origins

- Data file pinned: `Data/processed/complaints_nowcast.parquet`, snapshot nhtsa_20260703,
  SHA-256 2ee0e409b4a8bcf42e09a3e86546df199eab75a298c301b3f7a43f47aee7d3ac, with the
  environment variables `NOWCAST_RAW`, `NOWCAST_OUT`, `NOWCAST_CUTOFF` unset. The script
  checks the hash.
- Triangles as in `03_triangle_nowcast.py` and `04_backtest.py`: consumer channels,
  cohort floor 1995-01, D = 36, streams all, Y0, Y1, Y2, Y3, severe (Y >= 1).
- Origins: T = 2026-06 (primary), and T* = 2018-01 and 2021-01, each on the triangle
  censored by `chainladder.censor`.
- Window of Equation 4: W_d = {t : t + d + 1 <= T, t >= T - d - 1 - 60}, which holds 61
  cohorts (K_d <= 61). If `dev_factors` extends a window because of a zero denominator,
  the diagnostics still use W_d as written and the event is logged.

## 3. Notation and model

C(t, d) cumulative count; n(t, d + 1) = C(t, d + 1) - C(t, d); lambda_hat(d) of Equation 4
at the same origin and window; q_hat(d) = 1 - 1 / lambda_hat(d). The paper's multinomial
delay model implies, under homogeneity, the backward binomial law
C(t, d) | C(t, d + 1) ~ Binomial(C(t, d + 1), 1 / lambda(d)), independent across steps
given the totals. Individual factor f_t(d) = C(t, d + 1) / C(t, d).
Inclusion: items 1, 2, 3 and 5 use every cohort in W_d with C(t, d + 1) > 0 (K_d counts
these). Statistics on log f_t(d) (tau, the per-step trend check of log f, the Spearman
check) additionally need C(t, d) > 0; the number of cohorts dropped for that reason is
reported per step and stream. A step with zero total increments over its included cohorts
(q_hat(d) = 0) is skipped for items 1, 2, 3, 5, 6 and 7, adds nothing to any statistic or
df, and is counted per stream and origin; the simulation of item 8 applies the same skip
rules replicate by replicate. g_t(h) of item 4 and the pooled slope of item 5 use cohorts
with C(t, h) > 0; the number dropped is reported, and tau_F(h) is not interpreted where more
than 10 percent of cohorts are dropped.

## 4. Statistics (fixed)

1. **Residuals.** r_t(d) = (n(t, d + 1) - q_hat(d) C(t, d + 1)) /
   sqrt(C(t, d + 1) q_hat(d) (1 - q_hat(d))), for d = 0 to 35. Plotted against cohort
   month t, delay d, and calendar month t + d + 1.
2. **Dispersion.** omega_hat = sum r^2 / df, df = sum over steps with K_d >= 2 of
   (K_d - 1); by stream and by delay band (d = 0; 1 to 3; 4 to 12; 13 to 35) with the
   band's own df. Reference value 1. The symbol omega is used so as not to clash with the
   paper's negative binomial phi. omega grows with cohort size when heterogeneity is
   present, so it is not compared across streams of different size.
3. **Between-cohort heterogeneity.** Per step d, Pearson chi-square of the K_d x 2 table
   with rows t and columns (C(t, d), n(t, d + 1)); its value equals the sum over t of
   r_t(d)^2. Combined over steps by summing statistics and df; under the multinomial null
   the likelihood factorizes into independent backward binomials, so the combination is
   valid at the null. Effect size per step: tau(d) = sqrt(max(s^2(d) - v_bar(d), 0)), with
   s^2(d) the variance (denominator K_d - 1) of log f_t(d) across included cohorts and
   v_bar(d) the mean of v_t = (lambda_hat(d) - 1) / C(t, d + 1) (the delta-method variance
   with the pooled q_hat). tau(d) is not interpreted where the median C(t, d) of the step
   is below 30. tau includes systematic trend as well as random variation.
4. **Cumulative heterogeneity (the quantity P3 reads).** For h in {0, 1, 3} and cohorts
   with t + 12 <= T and t >= T - 72: g_t(h) = C(t, 12) / C(t, h); tau_F(h) by the same
   excess-variance formula with v_t = q / ((1 - q) C(t, 12)), q = 1 - C_pool(h) /
   C_pool(12) pooled over those cohorts. 95 percent interval from a cohort bootstrap,
   B = 1,000, seed 20261126.
5. **Trend.** Per step, a binomial logit regression of (n(t, d + 1) events out of
   C(t, d + 1)) on cohort month; reported as the slope times 60 months with a
   quasi-binomial standard error, only where the fit converges and the step has at least 5
   increments in total (otherwise skipped and counted). Sign test across steps on the signs
   of the slopes, exact zeros dropped (count used reported). Pooled: the weighted least-squares slope of
   log g_t(0) on t (weights C(t, 12)), with a cohort-bootstrap interval (B = 1,000, seed
   20261127). The main table reports the per-step logit slope at d = 0 with its interval.
6. **Calendar-period check.** X_cal = sum over calendar months c of (sum of r over the
   cells of c)^2 / (sum over those cells of omega_band), on (a) raw residuals and (b)
   residuals of the step-wise logit fits of item 5 (detrended); asymptotic reference
   chi-square with df = number of calendar months with at least one included cell, minus 1.
   Only (b) may be described as
   evidence about calendar-period effects, because within a step a cohort trend is
   identically a calendar trend. Effect size: E_c = sum(n - m) / sum(m) per calendar month,
   m = q_hat C(t, d + 1); its standard deviation across months, beside the same quantity
   under the null from the simulation of item 8.
7. **Successive development factors.** Spearman correlation (midranks for ties) of the
   detrended log f_t(d) and log f_t(d + 1) (residuals of a per-step least-squares line in
   t; primary), and of the raw values (secondary), for d = 0 to 34; a step where either
   variable is constant is skipped and counted. Combined by Fisher-z averaging with
   weights (pairs - 3), standard error 1 / sqrt(sum(pairs - 3)).
8. **Null distributions.** For every stream and origin, p-values of items 2, 3, 6 and 7
   are also computed by parametric simulation under the homogeneous multinomial model:
   draw C(t, d) | C(t, d + 1) from the backward binomial with q_hat(d), recursively from
   the observed C(t, 36) or the latest observed column, refit lambda_hat, recompute.
   B = 1,000, seed 20261128. The simulated p-value is primary; the asymptotic p is
   reported beside it.
9. **Group similarity.** Groups: the four severity classes inside the
   all-complaints stream; Y1, Y2, Y3 inside the severe stream; the four channels inside the
   all-complaints stream; the five largest makes and five largest families (by severe
   complaints in the block) inside the severe stream. `make` and `comp_family` are the first
   row's values of a multi-row complaint. Blocks of mature cohorts: 2018-07 to 2023-06
   (primary), 2010-02 to 2015-01 and 2013-02 to 2018-01 (mature at the two historical
   origins). For each group and block: the empirical curve F_g(h) = sum C_g(t, h) /
   sum C_g(t, 36); the relative error of applying the pooled factor,
   e_g(h) = log(F_pool(h) / F_g(h)), at h = 0, 1, 3, 6, 12; the same against the complement
   of the group; the group's share of the stream; and a reference band from 1,000 draws of
   a group of the same size from the pooled delay distribution (seed 20261129). A group
   with fewer than 200 complaints in the block is listed as too small. A group is called
   dissimilar if |e_g(h)| exceeds 0.05 at some h <= 3 and exceeds the simulated 97.5th
   percentile of |e_g(h)|. The share of each group by cohort year (2000 to 2023) is
   reported, because a dissimilar group biases a pooled factor only when the mix shifts.

## 5. Outputs

- Manuscript appendix: one figure with three panels (residuals against cohort month,
  delay, calendar month) for the severe stream at T = 2026-06; one table with, by stream:
  omega_hat; combined heterogeneity chi-square (statistic, df, simulated and asymptotic
  p); tau_F(0), tau_F(1), tau_F(3) with intervals; the d = 0 trend slope with interval and
  the sign-test count; X_cal detrended (statistic, df, p) and its effect size; the
  combined successive-factor correlation.
- Supplement: the same table at 2018-01 and 2021-01; per-step tables; residual figures for
  the other streams; the group-similarity tables.

## 6. Decision and reporting rules (fixed)

- Every statistic is reported for every stream and origin, with effect sizes beside
  p-values.
- Position P3 (in the large streams, exact-homogeneity tests reject for departures of
  small practical weight) is held **only if** tau_F(0), tau_F(1) and tau_F(3) are each at
  most 0.05 at T = 2026-06 in each of the streams all, Y0 and severe. 0.05 on the log scale
  is a 5 percent cohort-to-cohort spread of the cumulative factor beyond sampling error.
  If a large stream's homogeneity test does not reject (simulated p >= 0.05), the text
  reports that, and P3 is not needed for that stream. If any of the three streams exceeds
  0.05 at any of the three horizons, P3 is dropped: the text states that the factors vary
  across cohorts by more than sampling error in that stream and horizon, and points to the
  measured consequence (the out-of-sample bias of Table 2 and the drift component)
  without calling the departure negligible.
- A value above 0.05 at 2018-01 or 2021-01 is stated in the text even if P3 holds at
  2026-06.
- For Y1, Y2 and Y3: if a test does not reject and the median C(t, 0) over the window is
  below 100, the text says the tests have little power at that cohort size; if a test
  rejects, the text reports the rejection and its effect size.
- Ruling (deviation from the plan's P3 fallback, which says to shorten the window or adopt
  the channel-stratified variant if effect sizes are large): the window and the primary
  estimator do not change because of W4. Reason: the plan's governing principle keeps the
  chain-ladder estimator primary, and the window-length variants (Table 4) and the W9
  variant are already reported as alternatives. Recorded in `progress.md`.
- The Methods paragraph of W4.3 is written after these results and does not call the
  assumption "satisfied" or "verified".
- Statistics 6 and 7 are described without attribution to a named author until a claims
  line exists for that source (plan C6).

## 7. Code and outputs

Script `analysis/15_cl_diagnostics.py`, outputs to `results/extended/w4/`. Logs the SHA-256 of
this file and of the data file, and checks `prereg/FROZEN.csv`.

## 8. Amendments

None yet.

