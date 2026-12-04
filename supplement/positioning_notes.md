# Positioning evidence: coding notes

Companion file: `positioning_evidence.csv` (126 lines, 18 studies, 7 criteria each). Every quotation was machine-checked as a verbatim substring of the study's text (whitespace, curly quotes and ligatures normalised) and is at most 40 words. Where one cell needs two passages they are joined with ` ... ` in the CSV. The "This study" row is coded in `positioning_evidence_this_study.csv`.

## 1. Rows chosen and why

Four bands, 18 rows.

**Band 1, NHTSA complaint analytics (5 rows)**
- R01 Ayoub 2022, R02 Ghazizadeh 2014, R03 Das 2018, R04 Li 2025: the NHTSA complaint studies reviewed in Section 2.
- R05 Chi 2020: its records are recalls filed with NHTSA, not complaints, so C1 is partial.
- Not rows: Rupp and Taylor 2002 and Bae and Benitez-Silva 2011 concern recall records; Francis 2023 builds retrieval tools on other NHTSA record families.

**Band 2, public-health nowcasting and detection (6 rows)**
- R06 McGough 2020, R07 Hohle 2014, R08 Johnson 2025, R09 Gunther 2021 (A12), R10 Lison 2024 (A30), R18 Salmon 2015.
- Salmon 2015 is the cited study that evaluates outbreak detection with a delay-corrected threshold, the element C6 asks about.
- They cover the main method families: the reporting triangle with Bayesian smoothing, the Bayesian reverse-time hazard, the chain-ladder baseline, and hierarchical nowcasting with a retrospective evaluation.
- Not rows: Charniga 2024 is guidance on delay distributions with no nowcast, so most cells would be `absent`.

**Band 3, actuarial reserving (3 rows)**
- R11 Mack 1993, R12 Kuang 2009, R13 England, Verrall and Wuthrich 2012 (A4): the distribution-free standard error, the Poisson likelihood that reproduces the chain ladder, and the Bayesian link to the Bornhuetter-Ferguson method.

**Band 4, warranty and field reliability (4 rows)**
- R14 Wu 2013 (a review with no data of its own), R15 Lewis-Beck, Tian and Meeker 2022, R16 Kalbfleisch, Lawless and Robinson 1991, R17 Kleyner and Elmore 2022.
- Lewis-Beck is included because it bears on small-count handling and hold-out validation.

## 2. Versions used

The version is repeated in `coder_note` on every line.
- Version of record: Ayoub 2022 (ACM), Ghazizadeh 2014 (Human Factors), Das 2018 (TRR), Li 2025 (Risk Analysis), Chi 2020 (RESS), McGough 2020 (PLOS), Mack 1993 (ASTIN Bulletin), Lewis-Beck 2022 (Technometrics), Kalbfleisch 1991 (Technometrics), Kleyner 2022 (QREI), Salmon 2015 (Biometrical Journal, publisher HTML), Hohle 2014 (Biometrics), Kuang 2009 and England 2012 (Annals of Actuarial Science), Wu 2013 (RESS). For the last four, locations are section names.
- Open-access publisher text via Europe PMC XML: Johnson 2025, Gunther 2021, Lison 2024. Locations for these are section names, not pages.
- For PDFs, `location` gives the printed page where the PDF has one and otherwise the PDF page.

## 3. Ambiguities and the rule applied

Apply the same rule to every row.

- **C1 (public regulatory complaint records).** `full` only for complaint or adverse-event reports filed with a regulator (NHTSA complaints). `partial` for public-health case notifications or line lists held by a health authority (McGough, Hohle, Johnson, Gunther, Lison) and for recall filings with a regulator (Chi). `absent` for insurer claims, manufacturer warranty data and theory papers. Reading the definition strictly, the public-health rows could be coded `absent`. I chose `partial` because the records go to a public body.
- **C2 (both dates).** `full` when the text names an event date and a report or receipt date as separate fields. `partial` when the data have an event-side index and a development or delay index but no explicit report date (the actuarial papers), or when a review only describes the two times (Wu 2013). `absent` when only one date or a date window is used (Ayoub, Lewis-Beck, whose time is operating time). Kalbfleisch is `full`: each claim carries an occurrence day and a report lag, and the lags are estimated from the claims data. Kleyner is `partial`: it names the lag between repair date and warranty-system entry date as a cause of immature data, but its data carry no report date.
- **C3 (truncation-safe delay estimation).** A run-off triangle conditioned on the observed upper triangle counts as `full` (Mack, Kuang, England), although the actuarial papers estimate a development pattern, not a "reporting delay". Lewis-Beck is `partial`: it handles left truncation (delayed entry), not right truncation from reporting delay, and estimates no delay distribution. Wu 2013 is `partial`: it describes reporting delay and reviews techniques but estimates nothing. Kalbfleisch is `full`: the lag distribution is estimated by maximum likelihood from the right-truncated lags and applied to the claims. Kleyner is `absent`: it describes reporting delay but estimates no delay distribution.
- **C4 (nowcast with intervals validated out of sample).** `full` needs intervals or predictive distributions and a proper score or coverage on data that were not used in the fit. For the public-health nowcasts that means retrospective week-by-week or day-by-day evaluation against later-completed counts, and I counted synthetic ground-truth evaluation too (Lison). Gunther's nowcasts use information available up to the nowcast day and are evaluated against the data reported by July 31 (Sections 3.1.2 and 3.3). Lewis-Beck is `partial`: intervals are for future failures, not unreported counts, and are checked by simulation and one hold-out year. Mack and England are `partial`: they give a standard error or predictive distribution with no validation. Kalbfleisch is `partial`: it gives approximate prediction intervals with no validation. Kleyner is `absent`: early predictions are compared with a later refit that includes the early data, without intervals.
- **C5 (sparse or zero counts).** `full` for a dedicated method for small or zero counts in general (Lewis-Beck: hierarchical borrowing, with predictions for groups that have no failures; Das 2018: empirical Bayes shrinkage of small cell counts in a large sparse table). `partial` for a narrower provision: Johnson's zero-count correction and its option to borrow delays for sparse triangles, Hohle's note for a zero reported count, Kuang's analysis of an all-zero development or underwriting year, Chi's switch to Fisher's exact test for small expected frequencies, and Kalbfleisch's advice on the zero-claim end of the curve. No study codes `full` on delay-corrected counts of sparse streams.
- **C6 (monitoring under maturity correction).** A nowcast on its own is not monitoring. A row needs an alarm or detection procedure evaluated with delay-corrected counts or expectations. Salmon 2015 is `full`: a delay-corrected alarm threshold evaluated by simulation. No other row qualifies. Kalbfleisch (Section 3) suggests cumulative sums of residuals from lag-adjusted expected claims to detect variations in claim rates, with no signal limit or evaluation, so it stays `absent`. Lawless, Crowder and Lee 2012 (not a row) show in their concluding remarks how the expected counts of a warranty CUSUM could be adjusted for reporting delay, without evaluating the adjusted chart. 
- **C7 (reusable code or factors).** `full` where the text, or the project record it points to, releases code or software (McGough CRAN, Hohle R package surveillance, Johnson, Gunther, Lison). For Lewis-Beck the Technometrics text lists data and R and Stan code for all three applications in its supplementary materials.
- **Quotation rule.** A quotation shows the part coded. For `partial` the `coder_note` states what is missing. For `absent`, `search_terms_if_absent` lists the same fixed term list for every full-text source. Raw hits were screened by hand. For example, "alarm" and "software" in Ayoub concern ADAS false alarms and vehicle software, and "coverage" in Wu 2013 means warranty coverage.

- **Identifiers.** `bib_key_or_A_B_id` holds a `cas-refs.bib` key where one exists. Five studies carry a short id that `analysis/33_positioning_table.py` maps to the bib key: Gunther 2021 = A12 (Gunther2021), Lison 2024 = A30 (Lison2024), England 2012 = A4 (England2012), Chi 2020 = Chi2020 (Chi2020classification), Lewis-Beck 2022 = LewisBeck2022 (LewisBeck2022prediction). DOIs are copied from the bib or the verified records.
