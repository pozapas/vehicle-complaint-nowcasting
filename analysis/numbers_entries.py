# Registry entries for the numbers of the further analyses quoted in the text.
# Executed inside analysis/12_numbers.py (namespace provides reg, JSONField, CSVCell, Aggregate,
# R1, A, T). Each entry holds a file, an accessor and a format, never a value.

W8A = R1("w8/w8_audit.json")
reg("\\nHazNsample", JSONField(W8A, "n_sample_uncapped"), "int", "W8: mature consumer complaints, no delay filter")
reg("\\nHazNcensored", JSONField(W8A, "n_censored_full"), "int", "W8: complaints with delay above 36, censored")
reg("\\nHazPersonPeriodsMtwo", JSONField(W8A, "person_period_check.M1"), "int",
    "W8: person-periods of M1 (M2 uses the same data and risk set)")
reg("\\nHazFamOther", JSONField(W8A, "n_families_pooled_into_other"), "int", "W8: families pooled into OTHER")

# ---- Appendix A: M1 simulation check (analysis/28_m1_check.py)
M1J = R1("m1/m1_check.json")
reg("\\nMoneCells", JSONField(M1J, "cells"), "int", "M1: variance checks run")
reg("\\nMoneFail", JSONField(M1J, "failures_3se"), "int", "M1: checks outside 3 MC SE")
reg("\\nMoneMaxZ", JSONField(M1J, "max_abs_z"), "fixed:2", "M1: largest |z|")
reg("\\nMoneMaxRel", JSONField(M1J, "max_abs_rel_diff"), "pct:2", "M1: largest relative difference, percent")

# ---- Appendix A: W5 simulation check 2 (amended rule)
W5S = R1("w5/sim_checks_amended.json")
reg("\\nGPSimBias", JSONField(W5S, "check2.max_abs_marginal_rel_bias"), "pct:1",
    "W5 check 2: largest |marginal relative bias| of the predictive mean, percent")

# ---- Appendix A: W7 closed-form minimum cohort size, c = 0.25
CF = R1("w7/closed_form.csv")
reg("\\nNminSevereHzero", CSVCell(CF, {"stream": "severe", "h": 0, "c": 0.25}, "N_min_form1"), "fixed:1", "W7 form 1")
reg("\\nNminFatalHzero", CSVCell(CF, {"stream": "Y3", "h": 0, "c": 0.25}, "N_min_form1"), "fixed:1", "W7 form 1")
reg("\\nNminTwoSevereHzero", CSVCell(CF, {"stream": "severe", "h": 0, "c": 0.25}, "N_min_form2"), "fixed:1", "W7 form 2")
reg("\\nNminTwoFatalHzero", CSVCell(CF, {"stream": "Y3", "h": 0, "c": 0.25}, "N_min_form2"), "fixed:1", "W7 form 2")
reg("\\nFsevereHzero", CSVCell(CF, {"stream": "severe", "h": 0, "c": 0.25}, "F_hat"), "fixed:3", "F_hat severe h=0")
reg("\\nFfatalHzero", CSVCell(CF, {"stream": "Y3", "h": 0, "c": 0.25}, "F_hat"), "fixed:3", "F_hat Y3 h=0")

# ---- Appendix B: W4 diagnostics (results/extended/w4/diagnostics_table.csv)
DG = R1("w4/diagnostics_table.csv")
for _s, _n in (("all", "All"), ("Y0", "Yzero"), ("severe", "Severe")):
    reg("\\nTauFzero" + _n, CSVCell(DG, {"origin": "2026-06", "stream": _s}, "tauF0"), "fixed:3", "W4 tau_F(0) at 2026-06")
    reg("\\nOmega" + _n, CSVCell(DG, {"origin": "2026-06", "stream": _s}, "omega"), "fixed:1", "W4 dispersion at 2026-06")
_hist = [CSVCell(DG, {"origin": o, "stream": s}, "tauF0") for o in ("2018-01", "2021-01") for s in ("all", "Y0")]
reg("\\nTauFzeroHistMin", Aggregate("min", _hist), "fixed:2", "W4 tau_F(0), all and Y0, 2018-01 and 2021-01: min")
reg("\\nTauFzeroHistMax", Aggregate("max", _hist), "fixed:2", "W4 tau_F(0), all and Y0, 2018-01 and 2021-01: max")
_om_hist = [CSVCell(DG, {"origin": o, "stream": s}, "omega") for o in ("2018-01", "2021-01") for s in ("all", "Y0")]
reg("\\nOmegaHistMin", Aggregate("min", _om_hist), "fixed:0", "W4 omega, all and Y0, historical origins: min")
reg("\\nOmegaHistMax", Aggregate("max", _om_hist), "fixed:0", "W4 omega, all and Y0, historical origins: max")

# ---- Appendix C: W8 hazard model
for _k, _lab in (("hr", ""), ("lo95", "Lo"), ("hi95", "Hi")):
    reg("\\nHRfatalMtwo" + _lab, JSONField(W8A, "ratios.M2.severity_3." + _k), "fixed:3", "W8 M2 Y3 hazard ratio")
    reg("\\nHRfatalMzero" + _lab, JSONField(W8A, "ratios.M0.severity_3." + _k), "fixed:3", "W8 M0 Y3 hazard ratio")
for _c, _n in (("Y1", "One"), ("Y2", "Two"), ("Y3", "Three")):
    reg("\\nPHratio" + _n, JSONField(W8A, "proportional_hazards.%s.max_over_min_band_hr" % _c), "fixed:2",
        "W8 largest over smallest band hazard ratio")
reg("\\nPHpThree", JSONField(W8A, "proportional_hazards.Y3.class_test_p"), "fixed:3", "W8 Y3 class interaction test p")
reg("\\nPHtestF", JSONField(W8A, "nested_tests.M2_vs_M3.F"), "fixed:1", "W8 scaled F, M3 vs M2")
reg("\\nPHtestDf", JSONField(W8A, "nested_tests.M2_vs_M3.df"), "int", "W8 df, M3 vs M2")
reg("\\nCensShift", JSONField(W8A, "censoring_shift.ratio"), "fixed:3", "W8 censoring shift full/restricted")
WB = R1("w8/within_band_hr.csv")
for _k, _lab in (("hr", ""), ("lo95", "Lo"), ("hi95", "Hi")):
    reg("\\nHRfatalBandZero" + _lab, CSVCell(WB, {"age": "0-1", "class": "Y3"}, _k), "fixed:3", "W8 within-band Y3, age 0-1")
for _b, _n in (("2-3", "Two"), ("4-6", "Four"), ("7-10", "Seven"), ("11+", "Eleven")):
    pass
_wb = [CSVCell(WB, {"age": b, "class": "Y3"}, "hr") for b in ("2-3", "4-6", "7-10", "11+")]
reg("\\nHRfatalBandOlderMin", Aggregate("min", _wb), "fixed:2", "W8 within-band Y3, ages 2+: min")
reg("\\nHRfatalBandOlderMax", Aggregate("max", _wb), "fixed:2", "W8 within-band Y3, ages 2+: max")

# ---- Results text aggregates (analysis/32_text_numbers.py -> results/extended/text_numbers.json)
TXT = R1("text_numbers.json")
for _k, _v in read_json(TXT).items():
    reg("\\n" + _k, JSONValueWithSupport(TXT, _k), _v["format"])
