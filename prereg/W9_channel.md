# Pre-specification W9. Channel-stratified maturity factors

Status: frozen on 2026-11-23 after independent review. Written before any stratified factor was computed.

## 1. Known before writing

Seen: the hazard model's channel ratios and the channel rows of Table 1 (channels differ in
delay); first-row channel counts over the whole file (IVOQ 1,015,859; EVOQ 491,545; VOQ
37,615; MAVQ 201). Not computed: any channel-by-severity triangle, factor, nowcast, score, or
channel mix.

## 2. Units and pooling (fixed; uses only cells observed at the origin)

Consumer channels IVOQ, EVOQ, VOQ, MAVQ partition each stream (the channel is the first-row
value, and the consumer flag is defined from it). At origin T* and stream s, for each channel c:
mature size M_c = mean of C_{s,c}(t, 36) over cohorts T* - 95 to T* - 36 from
`chainladder.censor(tri, T*)`; current size A_c = mean of C_{s,c}(t, min(T* - t, 36)) over
cohorts T* - 24 to T*. Base unit: the channel with the largest sum of C(t, 36) over the mature
window, ties broken in the order IVOQ, EVOQ, VOQ, MAVQ. A channel is thin if M_c < 20 or
A_c < 5; thin channels are pooled into the base unit. If fewer than two units remain, the
stratified estimator equals the pooled one at that origin and stream: the pooled forecast
and interval are copied, not resimulated. A stream with fewer than two units at every
evaluation origin is reported as "not stratifiable at this threshold" and the decision rule
returns "does not help" for it. The number of origins with two or more units is reported per
stream. Deviation from plan W9.2 ("by the rule of W7", "nearest" channel): W7's thresholds do
not exist before W9 runs, so a fixed size rule is used, and the base unit is the pooling
target because a channel's delay should not decide its pooling.

## 3. Estimator and interval (calibrated at stream level, as the pooled estimator is)

- Per unit u: censored triangle, F_hat_{s,u}(h) by Equations 4 and 5 (W = 60; all inherited
  behaviors unchanged: zero-denominator window extension, with the count per unit reported;
  lambda clamp; D = 36).
- Point: N_strat(t) = sum_u C_{s,u}(t, h) / F_hat_{s,u}(h).
- Component (i): sum over units of each unit's multinomial bootstrap draws C_u / F_b,u
  (B = 500; units are disjoint triangles, so independence holds for this component).
- Staleness: log N_strat(W = 60) - log N_strat(W = 24) per cell, which equals the pooled
  definition when there is one unit.
- phi, drift scales and the predictive draws: `fit_phi_centred`, `fit_drift`, `refit_phi`
  and `simulate` of Step 4 run once per stream on the stratified rows, with the same number of
  fitted parameters as the pooled estimator (MIN_DRIFT_OBS = 8, W_SHORT = 24, the phi
  sentinel and floor unchanged).
- Secondary variant (not in the decision rule): per-unit intervals summed under independence.
- No zero-count correction is applied; the share of (origin, cohort, unit) cells with C = 0 at
  h = 0 and h = 1 is reported by stream.
- The all and severe streams are stratified on their own triangles, not assembled from the
  severity classes.

## 4. Design

66 origins: 36 training origins (2018-01 to 2020-12) for phi and the drift scales, 30
evaluation origins (2021-01 to 2023-06) scored. Six streams; cohorts T* - 24 to T*; realized
C(t, 36). Generators: one per (stream, unit) for the bootstrap from
`SeedSequence([20260723, stream index, unit index])`, one per stream for the simulation from
`SeedSequence([20260723, stream index, 99])`. The pooled comparator is read from the W6
rerun in `results/extended/w6/`, not resimulated. Hard checks (the script stops otherwise): the sum
of the unit triangles equals the stream triangle cell by cell; stratified and pooled rows have
identical (T*, cohort, h, realized) keys.

## 5. Channel mix (descriptive, enters no decision)

Share of each channel in C(t, 36) by cohort year within each stream, cohorts through 2023-06
(2023 labeled as a half year), full snapshot.

## 6. Decision rule (fixed)

Stratification helps materially for stream s if (a) its relative WIS against the pooled chain
ladder (natural scale; mean WIS over all 30 x 25 cells of the stream) is below 0.95, and (b)
its |relative bias| at h = 0 and at h = 1 (cells with y > 0) is not larger than the pooled
estimator's by more than 1 percentage point. The rule uses the point ratio, as W6 does; a
descriptive 95 percent interval for the ratio from a moving-block bootstrap over origins
(block length 12, B = 1,000, seed 20261136) is reported beside it. The table also gives the
ratio of mean absolute error of the point nowcasts, so a gain from the factors can be told
from a gain from the interval. If it helps materially, it becomes a documented W12 variant for
that stream; otherwise the table and the channel mix are the answer.

## 7. Code and outputs

`analysis/24_channel.py`, outputs to `results/extended/w9/`. Logs the SHA-256 of this file and checks
`prereg/FROZEN.csv`.

## 8. Amendments

None yet.

## 9. Interfaces

Scores of W6 Section 5; pooled comparator from the W6 rerun.

## 11. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Section 3: staleness is 0 when N_strat = 0; it equals the pooled definition in absolute value.
2. Sections 2 and 3: all 36 training origins enter the stream-level fits; rows of single-unit
   origins use the saved pooled W6 draws C / F_b; on evaluation origins with a single unit only
   the scored quantiles are copied. The unit index of the generator is the channel order
   (IVOQ 0, EVOQ 1, VOQ 2, MAVQ 3) of the unit's own channel, or of its base channel for a
   pooled unit.
3. Section 6, guard (b): |scaled error| (all cells, W5 Section 6) at h = 0 and at h = 1 not larger
   than the pooled estimator's by more than 0.01, the same guard as W5 and W6.
