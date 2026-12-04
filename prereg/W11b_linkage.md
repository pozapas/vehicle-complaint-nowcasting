# Pre-specification W11b. Agreement with later regulatory action (gated)

Status: frozen on 2026-11-23 after independent review. Written 2026-11-23. Only the dictionaries and,
in an independent check, the first few rows of each flat file have been read; nothing has been matched
or counted.

## 1. Files and reading

`Data/external/raw/nhtsa_inv_20261123/extracted/FLAT_INV.txt` and
`Data/external/raw/nhtsa_rcl_20261123/extracted/FLAT_RCL_PRE_2010.txt` and
`FLAT_RCL_POST_2010.txt` (SHA-256 from each folder's `manifest.json`, logged): tab-delimited,
no header, fields read by position per `INV.txt` and `RCL.txt`, all as strings, latin-1; lines
with the wrong field count are dropped and counted. The two recall files are concatenated and
de-duplicated on RECORD_ID. CAMPNO links between files compare the first nine characters
(CHAR(9) in INV, CHAR(12) in RCL). FLAT_INV has one row per action x make x model x model year
x component; each row contributes its own family.

## 2. Mapping and events (fixed)

- Normalization of make and family strings: upper case, trim, collapse internal white space,
  remove punctuation. Family = the normalized text before the first colon of COMPNAME (the
  complaint rule). Matching is exact equality after normalization; this is a deliberate
  choice (Section 9), and the limitations sentence states that an event filed under a
  different label (for example "ENGINE AND ENGINE COOLING" against an "ENGINE" stream) is not
  linked. The gate output lists monitored makes and families with zero rows in each file.
- Investigation event: one distinct (action number, make, family), dated at the minimum ODATE
  over its rows. Primary set excludes any action whose own CAMPNO links to a recall with
  RCDATE before its ODATE (an action opened after a recall). Action-number prefixes are
  tabulated descriptively and marked as not officially defined, unless an official agency
  definition is recorded in `claims.csv` before the gate runs.
- Recall event: one distinct (CAMPNO, make, family), dated at the minimum RCDATE. Primary set:
  RCLTYPECD = V, INFLUENCED_BY in {MFR, ODI}, FMVSS blank (vehicle defect recalls); compliance
  and non-vehicle campaigns are reported separately.
- Rows with a blank or unparseable date, make, or family are dropped and counted.
- Event episode: events of one stream linked by CAMPNO or within 12 months of each other,
  dated at the first event. Alarm episode: alarms of one stream separated by at most 12 months,
  dated at the first alarm. Episodes are primary; raw alarms and events are in the supplement.

## 3. Feasibility gate (evaluated once, on combined primary events, before any measure)

Alarms monitored 2005-01 to 2023-06; events counted 2005-01 to 2025-06. The linkage proceeds
only if (i) at least 107 of the 214 streams have at least one primary event in that period and
(ii) at least 200 primary events fall in that period across the 214 streams. The gate counts
are reported whether it passes or fails. On failure no Section 4 measure is computed or
inspected, the fallback of P5 applies (the response states the reframing and the injection
experiment; the limitations paragraph says no linkage to reference events was made). No
rerun under another mapping.

## 4. Measures (if the gate passes)

Inputs: the real-data sweep alarms of W10 Section 8 at the frozen calibrated thresholds
(ARL0 = 120), all alarms after resets, the 214 streams (the three fixed case studies are not
make x family streams and are excluded), arm U at its calibrated shift only. No recalibration.
Month convention: alarm month a = T*; event month e. "Followed": a + 1 <= e <= a + 24.
"Preceded": e - 24 <= a <= e - 1. Same-month pairs counted separately.
- Share of alarm episodes followed by an event episode of the same stream (all alarm episodes,
  events through 2025-06).
- Share of event episodes in 2007-01 to 2023-07 preceded by an alarm episode of the same
  stream (the whole look-back lies inside the monitored period).
- Lead time: e minus the earliest alarm in [e - 24, e - 1], one per linked event episode
  (bounded at 24 by construction).
- Descriptive: share of alarm episodes preceded by an event episode in [a - 24, a - 1].
- Context: base rate (share of monitored stream-months with an event episode in the next 24
  months) and alarm counts per arm and chart.
- Pooled shares and stream-averaged shares, the number of streams contributing, intervals from
  a bootstrap over streams (2,000, seed 20261137).
- Chance benchmarks, applied jointly to all streams and the pooled statistic recomputed: primary,
  a random circular shift of each stream's alarm series within its monitored months (keeps
  count and clustering); secondary, each stream's alarm months paired with the event series of
  a randomly drawn other stream (keeps calendar trends). 1,000 draws each, seed 20261138.
  Reported as the observed value's position in the benchmark distribution, not a p-value.
- Cells with fewer than 30 events or 30 alarms: counts only, no share and no benchmark
  statement.

## 5. Claim rules and wording (fixed)

- Primary cells: arm N on S2 with input z(0) (the chart of `05_case_studies.py`) and on CUSUM with input MH,
  combined primary event episodes. Everything else is in the supplement.
- "Agreement above the chance benchmark" is stated only if the observed share lies above the
  97.5th percentile of the primary benchmark; otherwise the text says agreement was not
  distinguishable from the benchmark.
- Arms are compared only by excess over the primary benchmark (observed minus benchmark mean),
  with the stream bootstrap interval; a difference is stated only if the interval excludes
  zero.
- Allowed words: "agreement", "followed by", "preceded by". Not used: "validation",
  "accuracy", "sensitivity", "true or false positive", "ground truth", "predicts", "detects
  defects".
- Fixed sentences: these are measures of agreement with later regulatory action;
  investigations can be opened on the strength of complaints received before them, and recalls
  and investigation publicity raise complaint volume, so the reference events and the monitored
  series are not independent in either direction, and the events do not establish whether a
  defect existed; matching is at make x family, so an event may concern a different model or
  defect than the complaints behind an alarm; INFLUENCED_BY is "the office the recall file
  records as initiating the recall"; no public field records a formal defect determination and
  INFLUENCED_BY is the nearest record.

## 6. Code and outputs

`analysis/25_linkage.py`, outputs to `results/extended/w11b/`. Logs the SHA-256 of this file and
checks `prereg/FROZEN.csv`. Gate counts are written before any Section 4 code runs.

## 7. Amendments

None yet.

## 8. Interfaces

Alarms from W10 Section 8; chart and arm definitions from W10 Sections 3 and 4.

## 10. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Chart names follow W10 Section 13: the chart of `05_case_studies.py` is R2 on z(0). The first primary cell
   (arm N, R2, z(0)) is identical to arm A by W10's identity; stated in the text.
2. Section 5, claim measure: the statement "agreement above the chance benchmark" is made per
   measure, for both the share of alarm episodes followed and the share of event episodes
   preceded, each named, in each primary cell.
3. Section 4: all measures use episode dates. Lead time = e minus the earliest alarm-episode date
   in [e - 24, e - 1]. Raw alarms are in the supplement.
4. Section 4, inputs: the alarm months and monitored-month masks saved by W10 (Section 13 item 9).
   If a primary chart-arm is not calibratable, that cell is reported as unavailable; the W10
   quiet-month recalibration, if triggered, is not used here (the simulation calibration is).
