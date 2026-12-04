# Pre-specification W11a. Check of nowcasts against later snapshots

Status: frozen on 2026-11-23 after independent review. Written before any comparison between snapshots. Frozen together
with `W3_reconstruction.md`.

## 1. Known before writing

Snapshots on disk: S1 `Data/*.txt` (seven `COMPLAINTS_RECEIVED_*.txt`, file dates
2026-06-03; the plan's inventory reports a latest receipt date of 2026-06-01, which this
file has not recomputed), S2 `Data/external/raw/nhtsa_20260703/` (the paper's; cutoff 2026-06;
files dated 2026-06-25 to 2026-07-03), S3 `Data/external/raw/nhtsa_20261123/` (downloaded
2026-11-23; archive Last-Modified 2026-09-14 to 2026-11-23). The paper's nowcasts at
T = 2026-06 are in `results/audits/live_nowcast.csv`. Nothing has been computed from S1 or S3.

## 2. Cutoff of each snapshot (fixed rule)

As-of date: the file date for S1 (2026-06-03); the Last-Modified date of the
2025-2026 archive for S2 and S3. LDATE values after the as-of date are ignored (count
logged). The cutoff is the last complete receipt month: the month of the latest remaining
LDATE if that date is the last day of its month and the as-of date is later than that day;
otherwise the month before. Expected: 2026-06 for S2 (the paper's). Stop for an amendment if
S1's cutoff is not 2026-05, or if any pair has T_B - T_A <= 0.

## 3. What is predicted

For snapshot A at cutoff T_A, scored on B at T_B, Delta = T_B - T_A: streams all, Y0, Y1,
Y2, Y3, severe (consumer channels); cohorts t = T_A - 23 to T_A (h = 0 to 23; cohorts with
h = 24 to 35 are not scored); target maturity h' = h + Delta (at most 28, below 36).
- Point: C_A(t, h) F_hat(h') / F_hat(h).
- Predictive draws, B = 500, from the core nowcast machinery fitted on A (`live_nowcast` of
  Step 4): bootstrap draws F_b from `default_rng(SEED + 1)` in `live_nowcast`'s stream order;
  drift factor g = exp(e - sigma^2 / 2), e ~ Normal(0, sigma^2), sigma = kappa_s(h)
  |stale_s(h)| (kappa = 0 where Step 4 set it to 0); remainder mean
  U_b = max(C g / F_b(h) - C, 0); share arriving by h':
  pi_b = (F_b(h') - F_b(h)) / (1 - F_b(h)), pi_b = 0 if F_b(h) = 1; arrivals by h' drawn as
  NegBin(mean pi_b U_b, size phi_s) from a separate generator `default_rng(SEED + 2)`; the
  predicted count is C plus those arrivals. Supplementary variant: g applied to F_b at both h
  and h' (which removes the drift component at h'), reported by that name.
- Quantiles on the W6 grid. The point enters bias and error; the simulated median enters the
  WIS.
- Stop rule: on A = S2 the script reproduces `results/audits/live_nowcast.csv` exactly
  (`C_obs`, `N_hat`, `F_hat`, five quantiles) for the scored cohorts before scoring anything.
- phi and kappa were fitted for the 36-month target. Their use at intermediate maturity is an
  extrapolation; a companion check scores the same construction inside A on A's 30
  evaluation origins against C_A(t, h + Delta), with nothing refitted.

## 4. Pipeline on A

`NOWCAST_RAW`, `NOWCAST_CUTOFF`, `NOWCAST_OUT` set for A. Steps 01 (collapse function only;
Gate 1 count checks are specific to S2 and are bypassed and logged for S1 and S3) and 04 run
on A; phi and kappa refitted on A's own training origins. A Gate 4 outcome on S1 is reported
and changes nothing. On B only the collapse is run.

## 5. What is realized

- Primary (new information only): R = C_A(t, h) + the number of complaints in B that meet
  all of: receipt month in (T_A, T_B]; ODINO not in A's set of complaints with receipt month
  at most T_A; valid delay; consumer flag, stream and cohort as classified in B, equal to
  (s, t). C_A keeps A's classification, cohort and receipt date.
- Secondary: C_B(t, h'), B's own count. Scores against R and against C_B are shown side by
  side in the main table, with the difference split into late-entered records (in B with
  receipt month <= T_A, absent from A's set), removed records, records whose stream changed,
  and records whose cohort or receipt date changed.
- For pair (S1, S2), whose only realization month is 2026-06 read two days after month end,
  the primary R is read from S3 restricted to receipt month <= 2026-06; the S2-based value
  is reported beside it.
- For pairs with S3 as B, a sensitivity with T_B one month earlier.
- New arrivals outside the scored cells (older or newer cohorts, missing incident date,
  negative delay) are counted by stream.

## 6. Pairs

(S2, S3) is the headline pair: the paper's own nowcasts at T = 2026-06, scored on complaints
that arrived after the paper's cutoff. (S1, S2) is W11a step 0. (S1, S3) is in the supplement.
The pairs overlap (S1 and S2 triangles are nearly identical; (S1, S3) and (S2, S3) share most
realization months), so cells are never pooled across pairs.

## 7. Metrics

By stream, pooled over cohorts and by horizon group (h = 0; 1 to 3; 4 to 12; 13 to 23), for
the nowcast, the naive forecast (C_A, no further arrivals) and the one-step ratio, on the same
cells: increment scale (sum of predicted increments over sum of realized increments; mean
absolute error of the increment); ratio-of-sums bias and per-cell relative bias (cells with
R > 0); 50 and 90 percent coverage (all cells); WIS (linear and log scale; naive and one-step
by absolute error); number of zero-width interval cells. "k of n cells covered" per stream and
pair. With one origin per pair, all cells share the same calendar months and a common shock
moves them together; no p-value is reported.

## 8. Reporting and wording rules (fixed)

- Reported whichever way it falls. If, for a stream in the headline pair, pooled 90 percent
  coverage is below 0.80 or the increment ratio lies outside [0.8, 1.25], the text says the
  intervals under-covered or the nowcast was biased on this check for that stream, and P1
  leads with that sentence. "Confirms", "validates" and "well calibrated" are not used.
- "Prospective" and "fixed in advance" are never used for pairs with S1 (its nowcasts are
  formed now). For (S2, S3): the scored h' prediction is derived after the S3 download, so the
  text may say "derived from the paper's nowcasts by a rule fixed before any comparison";
  "the nowcasts were fixed before these data existed" is used only if a dated public record of
  `live_nowcast.csv` predates the S3 download (H-4).
- The limitations sentence about a single snapshot is rewritten to what the snapshots cover.
- The SHA-256 of this file is listed in `prereg/FROZEN.csv`; an external dated record of that
  hash (for example a co-author e-mail) is Amir's option and is listed in `open_questions.md`.

## 9. Code and outputs

`analysis/21_snapshots.py`, outputs to `results/extended/w11a/`. Logs the SHA-256 of this file and
checks `prereg/FROZEN.csv`. Records per-file dates of each snapshot.

## 10. Amendments

None yet.

## 12. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Section 2, as-of date of S2: the modification time of the extracted 2025-2026 file (S2 has no
   manifest); S3: the manifest Last-Modified of its 2025-2026 archive; S1: the file date.
2. Section 4: the parse and collapse are the reimplementation of W3 Section 11 item 2, with its S2
   parity gate.
3. Section 3: F_b and the drift normals e_b are the values produced inside an exact replay of
   `live_nowcast` (same generator `default_rng(SEED + 1)` and call order, including its 36-month
   negative binomial draws); only the arrivals by h' use `default_rng(SEED + 2)`.
4. Section 4: with A = S1 (T = 2026-05) the backtest's fixed last origin 2023-06 gives that cohort
   a realized value at delay 35 in one Gate 4 cell; phi and kappa are unaffected; stated.
