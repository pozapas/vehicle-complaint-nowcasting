# Pre-specification W6b. Bayesian benchmark with a negative binomial likelihood (sensitivity of W6)

Status: frozen on 2026-11-23 after independent review. Written 2026-11-23 (local time, CST) before any negative binomial fit. Requested by the authors after the Poisson results were known. Inherits every rule of `prereg/W6_bayes.md` (frozen, with
Amendment 1, Deviation 1 and Section 13) except where this file says otherwise.

## 1. Known before writing

Seen: all W6 results (Poisson likelihood). In the two large streams the Poisson Bayesian model had
pooled relative WIS 1.89 (no injury) and 1.95 (all complaints) and 90 percent coverage of 0.17 to
0.18; in the fatality stream relative WIS 0.745 against 0.747 for the Gamma-Poisson estimator. W4
measured residual dispersion of about 3.2 in the large streams. No negative binomial fit has been
run. This file is therefore written with knowledge of the Poisson results, and the question it
answers is fixed here: does the package's own negative binomial likelihood change the benchmark
comparison of W6, stream by stream?

## 2. Model and software (route A2, as in W6 Amendment 1)

- Model file: `JAGS/nowcastNB.txt` (NobBS 1.1.1), unmodified, 675 bytes, SHA-256
  b5169a45479581fb673861463e9cef69695320b5a839f981d911eacde88e364d, asserted at run time. Data list:
  the W6 Amendment 1 item 4 names plus `dispersion.prior.shape = 0.001` and
  `dispersion.prior.rate = 0.001`, as `NobBS()` builds them.
- Likelihood: negative binomial, `n[t, d] ~ dnegbin(p, r)` with `p = r / (r + lambda)`, one
  dispersion `r` per fit, as in the model file.
- Priors: the package defaults. For the dispersion the package code sets
  `dispersion.prior = c(0.001, 0.001)` (shape, rate of a Gamma prior on `r`) when the
  negative binomial distribution is chosen and no prior is given; the other priors are those of
  W6 Amendment 1 item 3. No prior is tuned on any origin.
- Data, window, cells, censoring, time steps, chains (3), adaptation (1,000), monitored totals and
  quantiles: as W6 Amendment 1 items 4 to 7, 10 and 11, with `r` added to the monitored set.
- Software versions: R 4.6.2, NobBS 1.1.1, rjags 5.5, posterior 1.8.0, JAGS 5.0.2 (logged).

## 3. Draws, seeds, convergence (fixed now; no pilot)

- No pilot is run. Every fit uses the W6 global rung: 13,334 retained draws per chain, burn-in
  equal to the retained draws, no thinning. Reason: time (the run must finish overnight); the rung
  is the top rung of W6.
- Seeds: `.RNG.name` "base::Mersenne-Twister", `.RNG.seed` = 1,000,000 + the W6 seed of the same
  stream, origin and chain. The x4 rerun uses the same seeds (W6 Amendment 1 item 8). The seed range
  1,100,101 to 1,603,003 does not overlap W6.
- Convergence (Deviation 1 of W6, extended): a fit converges if `sum.n[73:97]`, `alpha[73:97]`,
  `tau2.alpha` and `r` each have rank-normalized split R-hat at most 1.05 and total bulk ESS at
  least 400 (constant quantities count as converged). `beta.logged` and `alpha[1:72]` diagnostics
  are reported, not used. A fit that does not converge is rerun once with burn-in and sampling
  multiplied by four; if it still does not converge it is excluded. `r` stays in the exclusion rule
  regardless of how many fits it excludes; its diagnostics and the share of fits that fail on `r`
  alone are reported.
- A fit that stops with a JAGS error is treated as not converged: it is rerun once at x4 with the same
  seeds; a second error excludes it. The error message is logged.
- Completion: a stream enters the comparison only if at least 27 of its 30 origins converge.

## 4. Run order and time limit (fixed now)

- 30 evaluation origins x 6 streams, 180 fits, on 16 parallel worker processes. Jobs are queued in
  the W6 priority order of streams (Y3, Y1, Y2, severe, Y0, all), origins in calendar order within
  a stream.
- Deadline 2026-11-24 09:00 local time. Whatever has finished by then is scored. A stream counts
  as completed only if all 30 of its origins were attempted and the floor of Section 3 is met;
  others are reported as "not completed". No stopping or restarting based on results. Run time per
  fit is reported.
- Jobs are dispatched dynamically (load-balanced, one job at a time) in stream-major priority order.
  A job not started by 09:00 is not run. A fit or x4 rerun not finished by 09:00 counts as not
  converged, and no result produced after 09:00 is used. "Attempted" means dispatched before 09:00.
- Projection from the W6 Poisson fit times: 47,837 seconds summed over 180 fits including reruns,
  times 1.5, on 16 workers, is about 1.3 hours; a three-minute negative binomial smoke test (one
  stream, short chains) suggests the negative binomial fits take two to three times as long, so
  about 3 to 4 hours are expected, well inside the deadline. The rung was not chosen for slack.

## 5. Scoring and comparison

- Scores of W6 Section 5 (nine-quantile grid, WIS on natural and log scales, relative WIS against
  the chain ladder, scaled error and scaled MAE, coverage).
- Joint cell set: a cell enters if neither the Poisson nor the negative binomial Bayesian fit of
  its (origin, stream) was excluded. Naive, one-step, chain ladder, Gamma-Poisson, Bayesian
  (Poisson) and Bayesian (negative binomial) are all scored on that set.
- Main reading, fixed now: for each completed stream, the pooled relative WIS (h = 0 to 24) of the
  negative binomial model, its 90 percent coverage by horizon, and the comparison with the Poisson
  model on the same cells.

## 6. Decision rules (fixed now)

- The negative binomial model qualifies on a completed stream if its pooled relative WIS (natural
  scale) is below 0.95 and its |scaled error| at h = 0 and at h = 1 is not larger than the chain
  ladder's by more than 0.01 (W6 Section 9 and Section 13 item 7).
- Qualification and precedence among the W6 estimators stay as frozen in W6, on the W6 cell set.
  The negative binomial model replaces the W6-recommended estimator of a stream only if it
  qualifies and its pooled WIS on the joint cell set is lower at printed precision (0.001) than that
  estimator's on the same cells. A tie keeps the W6 recommendation.
- For a stream that is not completed or where the model does not qualify, the W6 recommendation
  stands and the text says so for that stream.
- Consequence for the text: the negative binomial model is added as a sixth row block of the
  benchmark table and to the benchmark paragraph, and the Poisson results stay reported. If the
  precedence rule changes the recommended estimator of any stream, the Results, the Discussion,
  the protocol, the function's note and the response change with it; otherwise they say that the
  negative binomial likelihood did not change the recommendation. No general claim for either
  family is made in either case. The text states that the negative binomial run was specified after
  the Poisson results were known, at a co-author's request, and that the Poisson model remains the
  W6 primary specification. If the recommendation changes, the text says the chosen estimator was
  added after the W6 results were seen.

## 7. Code and outputs

`analysis/22b_bayes_negbin.R` (copy of `22_bayes_benchmark.R` with the model file, monitored set,
seeds, worker count and the absence of a pilot changed as above) and `analysis/23b_scoring_negbin.py`.
Outputs to `results/extended/w6nb/`. Both check `prereg/FROZEN.csv` for this file.

## Deviation 1 (2026-11-24): two Section 3 reporting items (reporting only)

Written after the run finished and was scored. No fit is rerun and no decision changes.

1. `alpha[1:72]`: as in W6 Deviation 2, `analysis/22b_bayes_negbin.R` computed diagnostics for
   the exclusion set and `beta.logged[1:37]` only and kept no draws. These diagnostics are not
   reported, and the text makes no statement about them.
2. "The share of fits that fail on `r` alone": the per-fit files keep the R-hat and ESS of `r`
   separately, but the other decision quantities are folded into one maximum R-hat and one
   minimum ESS, and no draws were kept. "Alone" therefore cannot be computed. Reported instead,
   from the final attempt of each fit (`analysis/23c_negbin_r_report.py`,
   `results/extended/w6nb/nb_r_report.json`): the number of excluded fits in which `r` was among the
   failing quantities, the number excluded with `r` passing, and the same count for the x4 reruns.
   The text takes these numbers from that file only.
