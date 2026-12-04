# Pre-specification W3. Data reconstruction: ODINO handling, single-row results, duplicates, revision of the record

Status: frozen on 2026-11-23 after independent review. Written before any W3 computation. Frozen together with
`W11a_snapshots.md`, whose cutoffs it uses.

## 1. Known before writing

Seen: the build rules of `01_build_complaints.py` (earliest LDATE, first non-missing
FAILDATE, maximum severity, first-row make, model year, channel and family); the logged
counts (2,221,663 rows, 1,603,201 complaints, 423,403 multi-row); the shares of multi-row
complaints among fatality (35.5 percent) and no-injury (25.3 percent) complaints in the
day-level mature set; the single-row medians (Y3 79, Y0 20, Y1 14, Y2 18 days; ratio 3.95)
and full-sample medians (99, 20, 15, 19; ratio 4.95), regenerated for I-3; complaint counts by
first-row source code (W0.7). Criterion (i) of Section 4 under classification (c) is
therefore already decided (3.95 >= 2) and the threshold of 2 was set knowing it; the open
parts of the P8 rule are classification (b), the duplicate variants, and criterion (ii).
An independent check of a few raw rows reports: 51 fields in all three snapshots; CMPLID
differs across snapshots for the same ODINO; DATEA can precede or follow LDATE by years;
MILES and VIN are often blank; the S2 2025-2026 file is UTF-8 while the parser reads
latin-1. Not computed: any row disagreement, first-row class, duplicate count, snapshot
comparison, or single-row maturity factor.

## 2. Inputs and parsing

- Raw rows: S1 = the seven `Data/COMPLAINTS_RECEIVED_*.txt`, S2 =
  `Data/external/raw/nhtsa_20260703/extracted/`, S3 = `Data/external/raw/nhtsa_20261123/extracted/`;
  files read in sorted name order, rows in file order, latin-1 as the build does (multi-byte
  characters only affect text fields), 51 tab-separated fields, lines with another field
  count dropped and counted per snapshot.
- Field positions (0-based, per `CMPL.txt`): CMPLID 0, ODINO 1, MAKETXT 3, MODELTXT 4,
  YEARTXT 5, CRASH 6, FAILDATE 7, FIRE 8, INJURED 9, DEATHS 10, COMPDESC 11, STATE 13,
  VIN 14, DATEA 15, LDATE 16, MILES 17, CDESCR 19, CMPL_TYPE 20, PROD_TYPE 45. CDESCR is
  kept only as the SHA-256 of its normalized text (lower case, runs of ASCII space, tab, CR,
  LF collapsed), for S2 only.
- Collapse to complaints with the build's rules for existing columns; added fields take the
  literal first-row value (blanks kept as empty strings). The build's `main()` is not run on
  S1 or S3 (its Gate 1 hard-codes S2 counts); the collapse function is called directly.
- `results/extended/w3/complaints_reconstructed.parquet` for S2; its existing columns must equal
  `Data/processed/complaints_nowcast.parquet` exactly or the script stops.
- ODINO is the only key across snapshots; CMPLID is never used as a key.

## 3. ODINO audit (W3.1)

S2 raw rows: rows; distinct ODINO; rows per ODINO (1, 2, 3, 4 to 9, 10 or more). For
multi-row complaints (denominator: multi-row complaints) and for all complaints
(denominator: all), the share whose rows disagree on FAILDATE (non-missing values),
LDATE, CRASH, FIRE, INJURED, DEATHS, row-level class, MAKETXT, YEARTXT, CMPL_TYPE, family.
The share whose maximum-rule class differs from the first-row class, by maximum-rule class,
for all S2 complaints and for the day-level mature set. Complaints whose earliest LDATE is
before 2002-12-15 are reported separately (ODINO may then cover several products).

## 4. Same-complaint comparison and the P8 rule

On `mature_set(day_level=True)` (each classification's own set where it removes complaints),
cohort year = `cohort_p // 12`: delay median, quartiles and 90th percentile by class, and
fatality and no-injury medians by cohort year, under five classifications: (a) maximum rule
(primary); (b) first-row class; (c) single-row complaints; (d) one complaint per candidate
group, loose rule (Section 5); (e) same, strict rule. Described only (not in the rule): two
delay variants on the same complaints (latest LDATE minus earliest FAILDATE; earliest LDATE
minus latest FAILDATE), and (a) restricted to complaints with earliest LDATE on or after
2002-12-15.

P8 rule (supersedes the plan's wording "if any of these changes the ordering", which it
makes precise). P8 is held only if under each of (b), (c), (d), (e): (i) the fatality median
is at least twice the no-injury median; (ii) in every cohort year with at least 20 fatality
complaints in that classification's set, the fatality median strictly exceeds the no-injury
median; and (iii) the fatality class has the longest median of the four classes. The full
rank order of the four medians is reported. The single-row hazard model (W8, M2s) is
reported beside and does not enter the rule. If any classification fails, P8 is dropped and
the text reports what that classification shows. The earlier-draft figure "about a fifth of the gap" is
replaced by 1 - (gap under b) / (gap under a), gaps in days (fatality minus no-injury
median), both gaps reported.

## 5. Duplicates and multiple complaints about one event (W3.2)

- Valid VIN: upper-cased, stripped, exactly 11 characters of `[A-HJ-NPR-Z0-9]`, not one
  repeated character. Complaints without a valid VIN cannot enter a group; their count is
  reported by class and era.
- Candidate pair: two ODINO values sharing valid VIN, non-missing FAILDATE, MAKETXT,
  MODELTXT, YEARTXT (first-row values), plus: loose rule, at least one of (STATE equal and
  non-blank; MILES equal and above 0; normalized CDESCR hash equal and text non-empty);
  strict rule, at least two of them. Groups are connected components of candidate pairs,
  formed within the analysis population (consumer channels, valid delay) for the
  sensitivity; counts over all complaints are reported as description. Every pair shares a
  (VIN, FAILDATE) cell, so chaining cannot cross vehicle types or dates.
- The loose rule is an upper bound aimed at several complainants about one event; the strict
  rule a lower bound aimed at one complaint filed more than once.
- Diagnostics: group-size distribution and maximum; groups of size 3 or more in which some
  pair is not itself a candidate pair; counts by matching criterion (STATE only, MILES only,
  CDESCR only, combinations); availability of STATE, MILES, CDESCR by receipt era.
- Sensitivity: keep one complaint per group (earliest LDATE; ties by lowest ODINO); it keeps
  its own maximum-rule class (the group-maximum class is a second, reported variant).
  Recompute Table 1's quantiles by class and the W = 60 maturity factors at T = 2026-06;
  report the largest absolute factor difference over streams and h in {0, 1, 2, 3, 6, 12,
  24}. Keeping the earliest LDATE can only shorten delays; stated. Reported as variants in
  the robustness table, never as a corrected count.

## 6. Single-row results and multi-family attribution (W3.3)

- Table 1 single-row columns (n, median, quartiles, 90th percentile by class).
- Single-row W = 60 maturity factors for the five severity streams in the supplement; the
  largest absolute difference from the primary factors over streams and h in {0, 1, 2, 3, 6,
  12, 24} in the text. Single-row hazard ratios from W8 M2s in the hazard table.
- Multi-family sweep: a stream is (first-row make, family); a severe complaint is counted in
  every family named on any of its rows (each family once per complaint). The pooled national
  severe F_hat still counts each complaint once. Inclusion rules (60 or more severe ever; 30
  or more in some 24-month window) apply to the multi-counted streams. The core sweep is
  rerun in full, including the specificity-matched timing comparison. Reported: streams
  included and alarming per arm, matched timing, against first-row attribution.

## 7. Revision of the record across snapshots (W3.4)

Pairs (S1, S2), (S2, S3), (S1, S3). "On or before the earlier cutoff" means LDATE on or before
the last day of the earlier snapshot's cutoff month (cutoffs from `W11a_snapshots.md`).
Age band of a complaint = cutoff month index minus receipt month index: received after the
cutoff month; 0 to 1; 2 to 6; 7 to 12; 13 to 36; more than 36. The span of each pair is
reported per five-year file from the file or archive dates.
For ODINO in both snapshots, compared fields: complaint-level class (4 x 4 transition table
by pair and age band, upgrades and downgrades counted separately), CRASH, FIRE, INJURED,
DEATHS, FAILDATE (missing to present and present to missing as their own categories;
missing equals missing), earliest and latest LDATE, `n_rows`, DATEA, make, YEARTXT,
CMPL_TYPE and the consumer flag, family.
New and vanished records: ODINO present only in the later snapshot with LDATE on or before
the earlier cutoff (entered late), and ODINO present only in the earlier one. Each such
record is linked to records of the other snapshot by the Section 5 key (loose and strict):
reported as a class-by-class table of linked pairs, the count where the newer record has the
higher class, and their LDATE difference. Within S2: the number of Section 5 groups that
contain both a fatality and a non-fatality complaint, and in how many the fatality complaint
has the later LDATE (the footprint of new-record upgrades over the whole file).
DATEA minus LDATE is descriptive (share negative, share above 30 days, share of DATEA after
the earlier snapshot's file date), because DATEA is not a clean entry date.
For each complaint upgraded to fatality in place: its delay, and whether it lies below or
above the earlier snapshot's fatality median. Impact number: fatality and no-injury medians
on the day-level mature set at the earlier cutoff, from the earlier snapshot and from the
later snapshot restricted to LDATE on or before that cutoff.

Reporting rule (three branches, whichever the data show):
- no class change: the text says no revision of severity fields was observed over the spans
  measured (with the computed range of spans), and that longer spans and revisions of the record before the
  earliest snapshot are not covered;
- in-place change: the text gives the counts by class and direction, states that an in-place
  upgrade leaves the measured receipt delay unchanged while the fatality information arrived
  later than the receipt date, and gives the impact number;
- new record: the text gives the linked counts, the class movement, and the LDATE gap, and
  states that links without a valid VIN cannot be seen.
Downgrades and LDATE changes without a class change are reported in the same way.

## 8. Code and outputs

`analysis/20_reconstruction.py`, outputs to `results/extended/w3/`. Logs the SHA-256 of this file and
of `W11a_snapshots.md`, and checks `prereg/FROZEN.csv`.

## 9. Amendments

None yet.

## 11. Pre-freeze corrections (consistency recheck, 2026-11-23; these take precedence over the sections named)

1. Section 2: the normalized CDESCR hash, VIN, STATE, MILES and MODELTXT are kept for all three
   snapshots, because Section 7 links records across snapshots by the Section 5 key.
2. Section 2: `01_build_complaints.py` has no separate collapse function. Script 20 reimplements
   the parse and collapse with the build's rules; the parity check against
   `Data/processed/complaints_nowcast.parquet` on S2 is the gate (the script stops on any
   difference). The same implementation serves W11a.
3. Section 7: per-file snapshot dates are the manifest Last-Modified dates for S3, the extracted
   files' modification times for S2, and the file dates for S1.
