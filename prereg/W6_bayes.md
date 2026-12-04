# Pre-specification W6. Bayesian benchmark and proper scoring

Status: frozen on 2026-11-23 after independent review. Part A (all sections except the content of Amendment 1) is frozen
before any software is installed.
Defines the quantile grid and scores used by W5, W7, W9, W11a.

## 1. Known before writing

Seen: chain-ladder, naive and one-step results (Table 2, `backtest_metrics.csv`). No
Bayesian model installed or run; the NobBS package and its documentation have not been
read, and nothing about its arguments, outputs or units is assumed here. An unverified
recollection that the package may support only daily or weekly units, return one interval
level, and pool chains is treated as a possibility the routes below must handle.

## 2. Routes (chosen before any evaluation-origin fit, never changed afterwards)

- A1: R package NobBS from CRAN with JAGS, as distributed (model of McGough et al. 2020,
  cited in the paper).
- A2: if A1 cannot return per-chain posterior draws of N_t for every scored cohort, the
  package's own JAGS model file, unmodified and hash-logged, driven directly through rjags.
- B: only if neither A1 nor A2 can run: the same model in Python, with every specification
  element quoted from the article into `claims.csv`.
- If the package accepts only day or week units, month indices are mapped to consecutive
  integer time steps; this does not trigger Route B.
- Cross-check (if two routes run): on origin 2020-12, posterior medians within 2 percent and
  90 percent interval endpoints within 5 percent for every scored cohort.

## 3. Amendment 1 (written after installation, reviewed, frozen before evaluation)

It may set only the following, each by the stated rule, quoting the documentation sentence
it rests on, with package, JAGS and R versions:
- likelihood family: the package default;
- priors: the package defaults; no prior tuned on any origin;
- moving window: 97 months (36 + 60 + 1, every cell the chain ladder can use) if the package
  supports a window of that length; otherwise the documented default, and the text then
  does not claim that both methods see the same data;
- number of chains: 3; retained draws: the smallest of 10,000, 20,000, 40,000 total at which
  every pilot fit meets Section 7; burn-in equal to the retained draws; no thinning;
- how months are passed (Section 2);
- Route B only: library, sampler, priors and likelihood quoted from the article.
Pilot fits (Section 6) are made on training origins; only their run time and Section 7
diagnostics may be read; no pilot nowcast is compared with any realized value. Amendment 1
may not alter Sections 4 to 9.

## 4. Design

The 30 evaluation origins 2021-01 to 2023-06; six streams; cohorts T* - 24 to T*; maximum
delay 36. Every method receives only cells with t + d <= T*; for the Bayesian model the line
list is rebuilt from the censored triangle with d <= 36, so every method targets C(t, 36).
Chain-ladder intervals use phi and kappa fitted on realized outcomes of training origins
(including cohorts 2019-01 to 2020-12 that are scored again at early evaluation origins); the
Bayesian model uses only the censored triangle at T*. This asymmetry is declared in the
Results; no recalibration of the Bayesian intervals is added afterwards.

## 5. Quantile grid, points and scores

- Grid: 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975 (median and central 50, 80,
  90, 95 percent intervals). All nine come from one set of draws of one fit. Quantile
  definition: linear interpolation (NumPy default, R type 7). Draws: 500 for chain ladder and
  GP (a known resolution limit at 0.025 and 0.975), the retained posterior draws for the
  Bayesian model.
- Step 4 rerun with this grid into `results/extended/w6/` (explicit output path; `NOWCAST_OUT` is
  not used because it also moves the processed table): full primary pipeline, all 66 origins,
  six streams, same order, B = 500, `default_rng(SEED)`; it also saves the bootstrap draws
  F_b for W5. Conditions: no code change that reorders draws (the I-1 repair touches
  `08_robustness.py` only); NumPy version logged. Stop check: `lo90, lo50, sim_median, hi50,
  hi90` equal `results/audits/backtest_obs.csv` exactly for all 66 origins; on failure stop
  and report under plan F2 item 1.
- Points: chain ladder N_hat (WIS median = 0.50 quantile of its draws); GP predictive mean
  (WIS median = its 0.50 quantile); Bayesian posterior median of N_t (also its WIS median).
- WIS for one cell: K = 4, alpha = (0.5, 0.2, 0.1, 0.05),
  IS_alpha = (u - l) + (2 / alpha)(l - y) 1{y < l} + (2 / alpha)(y - u) 1{y > u},
  WIS = (1 / (K + 1/2)) (0.5 |y - m| + sum_k (alpha_k / 2) IS_alpha_k); natural scale
  (primary) and log(1 + x) scale. Supplement: WIS decomposition into spread,
  underprediction and overprediction. Naive and one-step (points only): absolute error
  divided by the chain ladder's mean WIS, flagged in the table note as the point-forecast
  limit of WIS. Relative WIS = method's mean WIS over all cells of a stream divided by the
  chain ladder's mean WIS over the same cells.
- Point scores: scaled error and scaled MAE (W5 Section 6), relative bias and MAPE (cells
  with y > 0), absolute error of the median, 50 and 90 percent coverage (all cells).

## 6. Run time and fallback (fixed)

Pilot: origin 2020-12 for every stream. Projection = sum over streams of pilot seconds x 30 x
1.5 (allowance for reruns) / 4 parallel processes. Streams are processed in the fixed
priority order Y3, Y1, Y2, severe, Y0, all (sparse streams first, where the Bayesian comparison
matters most); if the projection exceeds 72 hours, streams are dropped from the end of that
order, then every second evaluation origin is used (starting 2021-01), then the minimum
version (Section 9) applies. A stream is reported only if all its origins were attempted;
no stopping based on results. Run time per origin and stream is reported. The Results state
which streams the comparison does not cover.

## 7. Convergence (fixed)

Monitored: N_t for the 25 scored cohorts and every top-level parameter of the model. A
quantity constant across all chains counts as converged. Criteria: rank-normalized split
R-hat at most 1.05 and total bulk effective sample size at least 400 (computed with the R
package `posterior`, installed under the same authorization). JAGS `.RNG.name`
"base::Mersenne-Twister" and `.RNG.seed` = 100000 x stream index + 100 x origin index +
chain. A non-converged fit is rerun once with burn-in and sampling both multiplied by four;
if still not converged the (origin, stream) fit is excluded.

## 8. Cells, exclusions, reporting

- The exclusion unit is the (origin, stream) fit (25 cells), removed for all methods in the
  W6 comparison only; Table 2 and the W5 tables keep all cells. The W6 table states its cell
  count per stream and the chain ladder's WIS on the excluded cells.
- A stream enters the W6 table and the W12 rule only if at least 27 of its attempted origins
  converged; otherwise it is listed as "not completed".
- Main Results table: methods by stream at h in {0, 1, 12}, with relative WIS, scaled MAE and
  90 percent coverage; the rest in the supplement. Best value marked at printed precision with
  ties marked: smallest relative WIS, scaled MAE and |scaled error|; coverage closest to 0.90.
- One paragraph, no general claim for either family (P2), stating model, software and
  versions, origins, convergence checks, exclusions, and run time.
- The WIS formula's source (Bracher et al. 2021) and its published correction notice are
  checked and recorded in `claims.csv` before the paragraph is written.

## 9. W12 rule and minimum version

- The Bayesian model is recommended for a completed stream if its relative WIS (natural
  scale, all cells pooled over h = 0 to 24) is below 0.95 and its |scaled error| at h = 0 and
  at h = 1 is not larger than the chain ladder's by more than 0.01. The count of origins with
  relative WIS below 1 is reported beside it.
- If the GP (W5) and the Bayesian model both qualify on a stream, the one with the lower
  pooled WIS is recommended; ties at printed precision go to the cheaper method (chain
  ladder, then GP, then Bayesian).
- No recommendation for a stream that was dropped or not completed.
- Minimum version: if no stream is completed, the GP is the Bayesian comparator, and the
  text says exactly that.

## 10. Code and outputs

`analysis/22_bayes_benchmark.R` (Route A) or `.py` (Route B), and `analysis/23_scoring.py`.
Outputs to `results/extended/w6/`. Each logs the SHA-256 of this file and checks `prereg/FROZEN.csv`.

## 11. Amendments

Amendment 1 expected (Section 3).

## 13. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Section 8: a stream enters the W6 table and the W12 rule only if at least 90 percent of its
   attempted origins converged (27 of 30; 14 of 15 under origin halving).
2. Section 6, fallback ladder: drop one stream at a time from the end of the priority order
   until the projection is at most 72 hours. Only if Y3 alone still exceeds 72 hours, use every
   second evaluation origin (15, starting 2021-01) and restore streams in priority order while
   the projection fits. If Y3 alone on 15 origins still exceeds 72 hours, the minimum version
   applies.
3. Section 3: if pilot fits fail Section 7 at 40,000 retained draws, 40,000 is used and the
   Section 7 rerun and exclusion rules apply.
4. Section 2, cross-check: tolerance is "within the stated percent or within 1 count". A failure
   is reported; the higher-priority route stands; no route switch follows.
5. Section 5, saved draws: the Step 4 rerun saves, for every origin and stream, the full
   B x 37 array of bootstrap maturity factors F_b(0..36) (needed by W5 for its reference
   cohorts), and the pooled comparator's predictive quantiles.
6. Section 9, precedence: "lower pooled WIS" between the GP and the Bayesian model is computed on
   the W6 cell set (after exclusions or origin halving) for both.
7. Bias guard used in W5, W6 and W9: |scaled error| (all cells, W5 Section 6) with tolerance
   0.01, at h = 0 and h = 1. Section 9's guard already reads so.
8. W7 thinning uses 200 of the 500 saved draws; its WIS (supplement only) therefore rests on 200
   draws, an exception to Section 5 noted in the W7 table.

## Amendment 1 (2026-11-23): package arguments, written after installation and before any fit

Written under Section 3. Amended after review. Versions: R 4.6.2, NobBS 1.1.1, rjags 5.5, coda 0.19.4.1, posterior 1.8.0,
JAGS 5.0.2. No fit to complaint data has been run; only synthetic JAGS fits have been run.

1. Route: **A2.** A1 cannot meet Section 2, for these verified reasons: with more than one chain,
   `NobBS()` stops, because it calls coda's `as.mcmc` on the sample list ("Can't coerce mcmc.list
   to mcmc object: more than 1 chain"); posterior predictive draws are returned only for the latest
   date (`nowcast.post.samples`), so 24 of the 25 scored cohorts would have quantiles but no draws;
   parameter outputs are hard-coded to 10,000 rows, so the other rungs of the draw ladder break;
   the seed is hard-coded (`.RNG.seed = 1`, "base::Super-Duper"), so Section 7's seeds cannot be
   applied. A2 drives the package's own model file `JAGS/nowcastPois.txt` (557 bytes, SHA-256
   aaa4a7730bb3470e28f1c76732385b4276ce11609adf763d345b55cc95af4882, logged again at run time)
   through rjags. Only one route runs, so the Section 2 cross-check does not apply.
2. Likelihood: the package default, Poisson ("'dist' (Default: "Poisson")").
3. Priors: the package defaults, untuned: beta ~ Dirichlet(0.1, ..., 0.1) over delays 0 to 36
   ("'beta.priors' (Default: 0.1 for each delay d)"); alpha[1] ~ Normal(mean 0, precision 0.001);
   tau2.alpha ~ Gamma(0.001, 0.001) ("'alphat.shape.prior' (Default: 0.001), 'alphat.rate.prior'
   (Default: 0.001), 'alpha1.mean.prior' (Default: 0), 'alpha1.prec.prior' (Default: 0.001)").
4. Window and data: window 97 time steps, t = cohort - (T* - 97), so t = 1 is cohort T* - 96 and
   t = 97 is cohort T*; max delay 36; delays above 36 ignored (the package default `cutoff_D = TRUE`
   does the same). The documentation allows a window "in the same date units as the reporting data"
   and the code stops if "Maximum delay cannot be greater than the length of the moving window minus
   1 time unit"; 36 <= 96 holds. These 97 cohorts are exactly the cells the chain ladder's W = 60
   factors use, provided `dev_factors` extends no window; this is checked (with its log) for the
   30 x 6 evaluation fits, which reads no outcome. Construction, asserted in code: rows
   T* - 96 - t0 to T* - t0 of `chainladder.censor(tri, T*, 36)` for the stream triangle built
   exactly as in `04_backtest.main`; cells with t + d > 97 asserted equal to 0 and then set to NA;
   shape 97 x 37 with exactly 666 NA cells; observed values non-negative integers; `m = rep(0, 97)`;
   `beta.priors = rep(0.1, 37)`; data list names `Today, D, n, m, alpha1.mean.prior,
   alpha1.prec.prior, alphat.rate.prior, alphat.shape.prior, beta.priors`, as `NobBS()` builds
   them. `sum.n[t] = sum(n[t, ]) + m[t]` over d = 0 to 36 therefore targets C(t, 36), as the chain
   ladder does. Section 4's "line list rebuilt from the censored triangle" is met by passing the
   equivalent triangle directly; the information is the same.
5. Hand-off: a Python helper (`analysis/22a_export_triangles.py`) writes one 97 x 37 CSV per origin
   and stream (zeros beyond the diagonal; R sets them to NA) to `results/extended/w6/triangles/`, with a
   SHA-256 list, so the stream definitions cannot diverge from Step 4.
6. Time unit: the package accepts "1 day" or "1 week" only ("Options: "1 day", "1 week""). Under A2
   no unit is passed; months enter as consecutive integer time steps, as Section 2 allows.
7. Settings outside Section 3's closed list that a JAGS run cannot avoid, each set by the
   least-discretionary rule: adaptation 1,000 iterations (the package default `nAdapt`), not
   retained and not counted as burn-in; initial values the JAGS defaults. The JAGS message
   "Adaptation incomplete" is expected (the synthetic runs show it for the Dirichlet
   sampler) and is logged, not treated as a failure.
8. Chains and draws: 3 chains; no thinning; burn-in equal to the retained draws per chain. Rungs
   3,334, 6,667 and 13,334 retained draws per chain (10,002, 20,001, 40,002 in total). All six pilot
   streams run at a rung; if any fails Section 7 (as amended by Deviation 1 below), all move to the
   next rung; if the top rung still fails, it is used (Section 13 item 3). One global rung is used
   for every evaluation fit and recorded in the log before the first evaluation fit. The Section 6
   projection uses the pilot seconds at the chosen rung. The x4 rerun multiplies burn-in and
   sampling of the chosen rung by four, with the same adaptation and seeds.
9. Seeds: `.RNG.name` "base::Mersenne-Twister", `.RNG.seed` = 100000 x stream index + 100 x origin
   index + chain, with stream index 1 to 6 in the order Y3, Y1, Y2, severe, Y0, all; origin index
   1 to 30 for 2021-01 to 2023-06 and 0 for the pilot origin 2020-12; chain 1 to 3.
10. Monitored quantities: `sum.n[73:97]` (the 25 scored cohorts), `alpha[1:97]`, `beta.logged[1:37]`,
    `tau2.alpha`. `beta.logged` is the log of the top-level node `beta`; rank-normalized R-hat and
    ESS are invariant to that transform. Constancy is tested explicitly (all draws equal), not
    through a missing R-hat. No scored cohort has a deterministic `sum.n`, so the constant rule
    applies only when a remainder is zero in every draw.
11. Predictive quantiles of N_t: the nine grid quantiles of the pooled post-burn-in draws of
    `sum.n[t]` (R `quantile`, type 7). Point = posterior median of `sum.n[t]`.
12. Pilot (Section 6): origin 2020-12, each stream, timed; only run time and convergence
    diagnostics are read.

## Deviation 1 to Section 7 (2026-11-23), frozen before the pilot

Section 7 as frozen would exclude a fit unless every monitored quantity converges.
Synthetic JAGS runs with these exact settings (a dense triangle of about 2,000 complaints per
cohort and a sparse one of about 1.5) show that the scored totals `sum.n` converge at the top rung,
and `alpha` converges there in the dense case, but `beta.logged` does not (R-hat up to 1.66, ESS 5
to 85 at 13,334 draws per chain, and still failing after 40,000 adaptation iterations): JAGS samples
the 37-dimensional Dirichlet with a single slow Metropolis sampler. Under Section 7 as written,
every fit would then be excluded and the Bayesian benchmark comparison would be empty for a reason that
concerns a nuisance block, not the quantity scored. This deviation, justified by synthetic evidence
only and written before any fit to complaint data, changes the exclusion criterion to:
a fit converges if `sum.n[73:97]`, `alpha[73:97]` (the levels of the scored cohorts) and
`tau2.alpha` each have rank-normalized split R-hat at most 1.05 and total bulk ESS at least 400
(constant quantities count as converged). The diagnostics of `beta.logged` and `alpha[1:72]` are
reported for every fit and are not used for exclusion. The Results paragraph states this rule and
the share of fits whose `beta.logged` diagnostics exceed the Section 7 thresholds.

## Deviation 2 (2026-11-24): diagnostics of `alpha[1:72]` not produced (reporting only)

Written after all W6 fits and scores were known. Deviation 1 says the diagnostics of `beta.logged`
and `alpha[1:72]` are reported for every fit. `analysis/22_bayes_benchmark.R` computed R-hat and
bulk ESS for the exclusion set and for `beta.logged[1:37]` only, and kept no draws, so the
`alpha[1:72]` diagnostics cannot be produced without refitting. No fit is rerun for this. The
exclusion rule never used `alpha[1:72]`, so no fit's status, no score and no recommendation
changes. The text reports the `beta.logged` share as Deviation 1 says and makes no statement
about `alpha[1:72]`. Found on review of the W6b results.

## Deviation 3 (2026-11-28): estimator of the implementation protocol for the fatality stream

Written after all W5, W6 and W6b results were known. Section 9 recommends, for a stream where
both the GP and the Bayesian model qualify, the one with the lower pooled WIS. For the fatality
stream that is the Bayesian model, by 0.001 in pooled relative WIS (0.745 against 0.747 on the
common cells). The implementation protocol and the released function use the GP for that
stream. Reasons: the margin is the smallest printed difference, and the order reverses on the
log scale (0.717 for the GP against 0.741) and in 90 percent coverage at h = 0 (0.929 against
0.893); the GP also has a closed form. The Results report the Section 9 ranking unchanged, and
the protocol states it beside the choice. No score, exclusion or other stream changes.
Requested by the authors.

## Correction to Deviation 3 (2026-11-28)

Written after the paired comparison of `W6c_paired.md` was run. Two statements of Deviation 3 are
corrected. (1) The 0.001 margin is in pooled WIS (0.363 against 0.364); the pooled relative WIS
values, 0.745 against 0.747, differ by 0.002. (2) Coverage at h = 0 is not a reason for the GP: the
Bayesian interval (0.893) is closer to the nominal 0.90 than the GP interval (0.929). The log-scale
order is reported in the Results as a description only, since the log-scale paired interval of W6c
also contains zero. The reason that remains is the one Section 9 applies to ties, the cheaper
method: W6c finds the pooled difference not distinguishable from zero across the 28 origins
(mean difference 0.001, 95 percent block-bootstrap interval -0.011 to 0.014), and the GP has a
closed form. The protocol states this reason only.
