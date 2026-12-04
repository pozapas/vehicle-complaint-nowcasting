# Pre-specification W8. Reporting hazard model: censoring, vehicle age, proportional hazards, diagnostics

Status: frozen on 2026-11-23 after independent review. Written before any W8 model was fitted.

## 1. Known before writing

Seen from an earlier draft and the saved outputs: the conditional model with late arrivals dropped
(cloglog binomial GLM on aggregated cells, consumer channels, mature cohorts 1995-01 to
2023-06, delay 0 to 36 months, 4,154 cells, 5,637,946 person-periods, deviance pseudo-R2
0.936), its severity hazard ratios (Y1 1.221, Y2 1.195, Y3 0.710; log-scale SE of Y3 about
0.023), its eight family terms (I-7), the descriptive delay medians by severity (Y0 20,
Y1 15, Y2 19, Y3 99 days), and the beyond-cap shares (3.8 percent overall, 13.0 percent
for fatality). An independent check reported covariate counts only (model-year values; complaints
by channel and cohort period, e.g. MAVQ 201 in total, VOQ 108 after 2016-06). Nothing
about vehicle age as a predictor, censored or restricted fits, or interactions has been
computed.

## 2. Data

- Source: `Data/processed/complaints_nowcast.parquet` (snapshot nhtsa_20260703).
- Sample: the month-level mature set of `02_delay_analysis.mature_set` (consumer channels
  VOQ, EVOQ, IVOQ, MAVQ; `valid_delay`; cohorts 1995-01 to 2023-06), **without** the
  `delay_m <= 36` filter, and with receipt month at most 2026-06 (seven complaints received
  later are removed). M0 reapplies `delay_m <= 36`.
- Delay `d` in whole months (Equation 1). Incident year = `cohort_p // 12`.

## 3. Covariates and reference levels (fixed, hard-coded)

- Severity: Y0 (reference), Y1, Y2, Y3.
- Era: 1995-2004, 2005-2014, 2015-2023 (reference).
- Channel: IVOQ (reference), EVOQ, VOQ, MAVQ. In the within-band fits of Section 7 only,
  MAVQ is pooled into IVOQ (both are online channels; MAVQ has 201 complaints in total).
- Component family: exactly these eight levels, as fitted in the model with late arrivals dropped, plus OTHER
  (reference) in every fit: AIR BAGS, ELECTRICAL SYSTEM, ENGINE, ENGINE AND ENGINE COOLING,
  POWER TRAIN, SERVICE BRAKES, HYDRAULIC, STEERING, STRUCTURE. The list is not recomputed
  on any subsample. Ruling for I-7: the text states eight, because eight was fitted. The
  number of families pooled into OTHER in the text is computed by the script.
- Vehicle age: incident year minus the first-row `yeartxt` (no other row is
  searched, as built). Bands: `0-1` (reference; ages -1, 0, 1; age -1 is kept because a
  model year is sold from the calendar year before), `2-3`, `4-6`, `7-10`, `11+`, and
  `unknown or not a vehicle` (model year 9999, blank, non-numeric, before 1950, or age
  -2 or less). The coefficient of the last level is reported and not interpreted, because
  9999 also marks equipment and the table has no product-type column.

## 4. Baseline hazard and risk set (fixed)

Delay categorical for d = 0 to 12, binned 13-18, 19-24, 25-36 after that, d = 0 as reference
(as in the model with late arrivals dropped). Summing events and person-periods within those bins is the correct
likelihood for a hazard that is constant within each bin. Link: complementary log-log.

Risk set, for each covariate cell: events(d) = complaints with delay exactly d, d = 0 to
36; n_cens = complaints with delay above 36 (and at most 120 in the restricted fits);
at_risk(d) = sum of events(u) for u = d to 36, plus n_cens. A censored complaint
contributes 37 person-periods and no event. Coded check: person-periods of M1 equal those
of M0 plus 37 times the number censored; the script stops otherwise.

Estimated baseline hazards h(d) at all covariates at reference are reported for M0 and
M2. In M0 the hazard at d = 36 is 1 by construction, which inflates the 25-36 level; the
table note says so.

## 5. Models

Binomial GLMs, cloglog link, response (events, at_risk - events).

| Model | Cohorts | d > 36 | Covariates |
|---|---|---|---|
| M0-sub | 1995-01 to 2023-06 | dropped | severity, era, channel, family, on the **cells of the printed model with late arrivals dropped** (no age). Reproduction gate: 4,154 cells, 5,637,946 person-periods, Y3 hazard ratio 0.710, pseudo-R2 0.936 (to printed precision). The script stops if not reproduced. |
| M0 | 1995-01 to 2023-06 | dropped | as M0-sub, on the common fine cells (Section 5a) |
| M0a | as M0 | dropped | M0 + age band |
| M1 | 1995-01 to 2023-06 | censored at 36 | as M0 |
| M2 | as M1 | censored | M1 + age band (**primary**) |
| M3 | as M1 | censored | M2 + severity x delay band (Section 6) |
| M4 | as M1 | censored | M2 + severity x age band (Section 7) |
| M0r | 1995-01 to 2016-06 | dropped; d > 120 removed | as M0 |
| M0ar | as M0r | as M0r | M0r + age band |
| M1r | 1995-01 to 2016-06 | censored if 36 < d <= 120; d > 120 removed | as M1 |
| M2r | as M1r | as M1r | M1r + age band |
| M1c | 1995-01 to 2016-06 | censored at 36, no 120 cap | as M1 |
| M2s | as M2, single-row complaints (`n_rows == 1`) | censored | as M2 (feeds W3) |

5a. Fine cells: (delay level x severity x era x channel x family x age band). Deviance,
pseudo-R2 and dispersion are properties of the stated cell definition; AIC, BIC and
pseudo-R2 are not compared between models fitted to different data (M0 against M1,
full against restricted cohorts). In M1r and M2r the reference era holds only cohorts
2015-01 to 2016-06, so era ratios are not compared across full and restricted fits. The
restricted fits estimate the hazard conditional on arrival within 120 months.

Primary model: **M2**, because it adds both censoring and vehicle age.

Mandatory Methods sentence (Appendix M5): recent mature cohorts have only 36 to about 72
months of follow-up, so they can contribute few censored complaints, while old cohorts
contribute all of theirs; the censored model therefore mixes cohorts with different
follow-up, and the restricted fit is reported to show how much this matters.

## 6. Proportional-hazards check

Delay bands for the interaction: `0`, `1`, `2-3`, `4-6`, `7-12`, `13-36`. M3 adds
severity x delay band. Band-specific hazard ratios of each class against Y0 are the
linear combination of main effect and interaction, with delta-method intervals.

Rule (fixed). For a severity class, a departure from proportionality is reported if both
(a) the largest band-specific hazard ratio over the smallest exceeds 1.25, and (b) the
5-df test of that class's interaction terms rejects at 0.01 (scaled test of Section 8).
- (a) and (b): the text describes the M2 ratio as an average over the first 36 months and
  reports the band-specific ratios beside it.
- (b) without (a): the text says the interaction is detectable but no band departs from
  the others by more than 25 percent, and reports the band ratios in the supplement.
- Otherwise: "no departure larger than 25 percent was detected".
The overall likelihood-ratio test of M3 against M2 is reported in every case.

## 7. Vehicle-age analysis

- M2 hazard ratios of the age bands; M4 and its scaled test of the severity x age
  interaction (reported for all classes).
- Within-band fits: M1 fitted on the complaints of one age band (age term absent), every
  band including the unknown level. A covariate column with zero events or zero
  person-periods in that band is dropped and listed. A fit that does not converge in the
  default iterations is reported as not estimable, and its band counts as too thin.
- Median delay in days by severity class and age band on the day-level mature set, in two
  tables: all cohorts (descriptive), and cohorts 1995-01 to 2016-06 (balanced follow-up).
- Rule for the sentence "the severity gradient holds across vehicle ages" (fatality class
  only; Y1 and Y2 are reported without a rule). Written only if, in every known age band
  with at least 100 fatality complaints in the M1 sample, (a) in the balanced table the
  fatality median strictly exceeds the no-injury median (a tie fails), and (b) the Y3
  hazard ratio of the within-band fit is below 1 with a 95 percent interval (scaled per
  Section 8) that excludes 1. Otherwise the text names the failing band and reports it.
  Bands below 100 fatality complaints are reported as too thin to read.

## 8. Fit diagnostics and the dispersion rule (one rule for every fit)

For every fit: deviance, residual df, AIC and BIC (n = number of binomial trials),
deviance pseudo-R2, and the Pearson dispersion statistic computed on cells whose fitted
events and fitted non-events are both at least 5 (the number of such cells reported).
If that dispersion exceeds 1.5, all intervals and p-values of that fit use standard errors
multiplied by its square root, and nested comparisons use the scaled F test (deviance
difference / df difference / dispersion of the larger model). The unscaled values are
reported beside. Nested tests reported: M1 against M2, M2 against M3, M2 against M4.
Observed against fitted hazard by delay level and severity for M2, as a table and a
supplement figure.

## 9. Sensitivity to follow-up of the censored complaints (fixed)

Censoring shift of the Y3 ratio: full = HR(M2) / HR(M0a); restricted = HR(M2r) / HR(M0ar).
The same for M1 against M0 and M1r against M0r, reported. If full / restricted lies
outside [1/1.05, 1.05], the censored estimate is called sensitive to follow-up: **M2r**
becomes the quoted model in the abstract, Results and Discussion, M2 is given beside it,
and the text says why. Otherwise M2 is quoted. M1c is reported in the supplement.

## 10. Reporting (fixed)

- Full coefficient tables of M0, M2, M3 and M4 in the supplement; a compact table of the
  severity and age ratios of M0, M1, M2, M1r, M2r and M2s in the manuscript appendix.
- The severity ratios quoted in the abstract, Results (`05_results.tex` hazard paragraph)
  and Discussion (`06_discussion.tex` around line 25) are replaced by those of the quoted
  model (Section 9), whatever their values; M0 is given once beside them. If the ordering
  differs from M0 (Y3 below 1, Y1 and Y2 above 1), the text says so and the Discussion
  paragraph on the fatality delay is rewritten. The Conclusion sentence on the cap
  (`07_conclusion.tex` lines 52 to 54) is rewritten to what was fitted.
- One Methods sentence states the model's role: it describes how reporting delay varies
  with covariates, and the nowcast does not use it.

## 11. Code and outputs

Script `analysis/14_hazard_model.py`, outputs to `results/extended/w8/`. Writes the SHA-256 of this
file into its audit JSON and refuses to run if this file is not listed in
`prereg/FROZEN.csv` with a matching hash.

## 13. Pre-freeze clarifications (consistency recheck, 2026-11-23; verdict FREEZE)

1. Section 8: Pearson dispersion = Pearson chi-square over qualifying cells divided by (number of
   qualifying cells minus number of parameters).
2. Section 6(b): the per-class 5-df test is a nested-deviance test (M2 plus that class's
   interaction terms against M2), scaled per Section 8.
