"""Aggregates quoted in the text, computed from frozen results.

    python analysis/32_text_numbers.py

Writes results/extended/text_numbers.json: {macro_name: {"value": v, "format": spec, "supports": text}}.
analysis/numbers_entries.py registers every entry, so each number in the text traces to the
computation here and to the results file named in "supports". Nothing is typed.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RESULTS_EXT, write_json  # noqa: E402

R = RESULTS_EXT
OUT = os.path.join(R, "text_numbers.json")
D = {}


def put(name, value, fmt, supports):
    assert name.isalpha() and len(name) >= 4, name
    assert name not in D, name
    D[name] = {"value": float(value) if not isinstance(value, (int, np.integer)) else int(value),
               "format": fmt, "supports": supports}


def j(path):
    return json.load(open(os.path.join(R, path), encoding="utf-8"))


def c(path):
    return pd.read_csv(os.path.join(R, path))


# ---------------------------------------------------------------- W8 hazard (M2)
w8 = j("w8/w8_audit.json")
m2 = c("w8/coef_M2.csv").set_index("term")
for t, nm in (("severity_1", "HRcrashMtwo"), ("severity_2", "HRinjuryMtwo")):
    for k, suf in (("hr", ""), ("hr_lo95", "Lo"), ("hr_hi95", "Hi")):
        put(nm + suf, m2.loc[t, k], "fixed:3", f"w8/coef_M2.csv {t} {k}")
for t, nm in (("channel_EVOQ", "HRhotlineMtwo"), ("channel_VOQ", "HRquestMtwo"),
              ("era_1995-2004", "HReraOneMtwo"), ("era_2005-2014", "HReraTwoMtwo")):
    for k, suf in (("hr", ""), ("hr_lo95", "Lo"), ("hr_hi95", "Hi")):
        put(nm + suf, m2.loc[t, k], "fixed:3", f"w8/coef_M2.csv {t} {k}")
ages = ["age_2-3", "age_4-6", "age_7-10", "age_11+"]
put("HRageMin", m2.loc[ages, "hr"].min(), "fixed:2", "w8/coef_M2.csv age bands 2-3 to 11+: min hr")
put("HRageMax", m2.loc[ages, "hr"].max(), "fixed:2", "w8/coef_M2.csv age bands 2-3 to 11+: max hr")
# W8 Section 6, (a) and (b) branch: band-specific ratios of the crash and injury classes beside the M2 ratio
bh = c("w8/band_hr.csv")
BANDS = (("0", "Zero"), ("1", "One"), ("2-3", "TwoThree"), ("4-6", "FourSix"), ("7-12", "SevenTwelve"),
         ("13-36", "Late"))
for cls, nm in (("Y1", "Crash"), ("Y2", "Injury")):
    b = bh[bh["class"] == cls].set_index("band")
    assert list(b.index) == [x for x, _ in BANDS], b.index
    for band, suf in BANDS:
        put("Band" + nm + suf, b.loc[band, "hr"], "fixed:2", f"w8/band_hr.csv {cls} band {band} hr")
    put("Band" + nm + "Min", b["hr"].min(), "fixed:2", f"w8/band_hr.csv {cls}: min band hr")
    put("Band" + nm + "Max", b["hr"].max(), "fixed:2", f"w8/band_hr.csv {cls}: max band hr")
    assert abs(b["hr"].max() / b["hr"].min() - w8["proportional_hazards"][cls]["max_over_min_band_hr"]) < 1e-6
bal = c("w8/medians_by_age_balanced.csv")
bal = bal[bal.age != "unknown"].pivot(index="age", columns="severity", values="median")
put("AgeBands", len(bal), "int", "w8/medians_by_age_balanced.csv: known age bands")
put("AgeBandsFatalSlower", int((bal[3] > bal[0]).sum()), "int",
    "w8/medians_by_age_balanced.csv: bands where the fatality median delay exceeds the no-injury median")

# ---------------------------------------------------------------- W3 reconstruction
w3 = j("w3/w3_audit.json")
put("FirstRowShareAll", w3["max_vs_first_class"]["share_all"], "pct:2",
    "w3_audit max_vs_first_class.share_all: complaints whose max-rule class differs from first-row class")
put("FirstRowShareFatal", w3["max_vs_first_class"]["all_complaints"]["3"], "pct:1",
    "w3_audit max_vs_first_class.all_complaints[3]: fatality complaints that change class")
pb = w3["P8"]["b_first_row"]
put("FirstRowRatio", pb["ratio"], "fixed:2", "w3_audit P8.b_first_row.ratio")
put("FirstRowMedFatal", pb["medians"]["3"], "int", "w3_audit P8.b_first_row median Y3 days")
pc = w3["P8"]["c_single_row"]
put("SingleRowYearsTested", pc["years_tested"], "int", "w3_audit P8.c_single_row.years_tested")
pa = w3["P8"]["a_max"]
put("MaxRuleYearsTested", pa["years_tested"], "int", "w3_audit P8.a_max.years_tested")
put("DedupLooseGroups", w3["duplicates"]["loose"]["groups"], "int", "w3_audit duplicates.loose.groups")
put("DedupLooseComplaints", w3["duplicates"]["loose"]["complaints_in_groups"], "int",
    "w3_audit duplicates.loose.complaints_in_groups")
put("DedupStrictGroups", w3["duplicates"]["strict"]["groups"], "int", "w3_audit duplicates.strict.groups")
put("DedupFactorMax", w3["dedup_sensitivity"]["loose_own"]["max_abs_factor_diff"], "fixed:4",
    "w3_audit dedup_sensitivity.loose_own.max_abs_factor_diff")
put("SingleRowFactorMax", w3["single_row_factor_max_abs_diff"], "fixed:3", "w3_audit single_row_factor_max_abs_diff")
rr = w3["record_revision"]
put("RevisionNboth", rr["S2-S3"]["n_both"], "int", "w3_audit record_revision S2-S3 n_both")
up = dn = to_fatal = 0
for key, v in rr["S2-S3"]["transitions"].items():
    parts = key.strip("()").replace("'", "").split(", ")
    a, b = int(parts[1]), int(parts[2])
    if b > a:
        up += v
    elif b < a:
        dn += v
    if b == 3 and a != 3:
        to_fatal += v
put("RevisionUp", up, "int", "w3_audit record_revision S2-S3 transitions with a higher class")
put("RevisionDown", dn, "int", "w3_audit record_revision S2-S3 transitions with a lower class")
put("RevisionToFatal", to_fatal, "int", "w3_audit record_revision S2-S3 transitions into class 3")

# ---------------------------------------------------------------- W0.7 all consumer codes
w07 = j("w0_7/all_consumer_codes.json")
put("AllCodesFactorMax", w07["max_abs_delta_F"], "fixed:4", "w0_7/all_consumer_codes.json max_abs_delta_F")
put("AllCodesAdded", w07["n_variant"] - w07["n_base"], "int", "w0_7 n_variant - n_base")

# ---------------------------------------------------------------- W4 group similarity (primary block)
gd = c("w4/group_dissimilar.csv")
gd = gd[gd.block == "2018-07..2023-06"]
gd["dis"] = gd.dissimilar.astype(str).eq("True")
for pool, var, nm in (("all", "severity", "GrpSevAll"), ("all", "channel", "GrpChan"), ("severe", "severity", "GrpSevSevere"),
                      ("severe", "make", "GrpMake"), ("severe", "comp_family", "GrpFam")):
    q = gd[(gd.pool == pool) & (gd["var"] == var)]
    put(nm + "Dis", int(q.dis.sum()), "int", f"w4/group_dissimilar.csv 2018-07..2023-06 {pool} {var}: dissimilar")
    put(nm + "N", int(len(q)), "int", f"same: groups tested")

# ---------------------------------------------------------------- W5 Gamma-Poisson
gs = c("w5/gp_scores.csv")
for mth, pre in (("chain_ladder", "CL"), ("gp_primary", "GP")):
    for h, hn in (("0", "Hzero"), ("1", "Hone")):
        r = gs[(gs.stream == "Y3") & (gs.method == mth) & (gs.h.astype(str) == h)].iloc[0]
        put(f"Fatal{pre}{hn}Smae", r.scaled_mae, "fixed:3", f"w5/gp_scores.csv Y3 {mth} h={h} scaled_mae")
        put(f"Fatal{pre}{hn}Cov", r.cov90, "fixed:2", f"w5/gp_scores.csv Y3 {mth} h={h} cov90")
        put(f"Fatal{pre}{hn}Wis", r.wis, "fixed:3", f"w5/gp_scores.csv Y3 {mth} h={h} wis")
rel = {}
for s in ("all", "Y0", "Y1", "Y2", "Y3", "severe"):
    g = gs[(gs.stream == s) & (gs.h.astype(str) == "h0-24")].set_index("method")
    rel[s] = g.loc["gp_primary", "wis"] / g.loc["chain_ladder", "wis"]
put("GPrelFatal", rel["Y3"], "fixed:3", "w5/gp_scores.csv Y3 h0-24 wis gp_primary / chain_ladder")
others = [rel[s] for s in ("all", "Y0", "Y1", "Y2", "severe")]
put("GPrelOtherMin", min(others), "fixed:3", "w5/gp_scores.csv h0-24 relative WIS, streams other than Y3: min")
put("GPrelOtherMax", max(others), "fixed:3", "w5/gp_scores.csv h0-24 relative WIS, streams other than Y3: max")
gb = c("w5/gp_backtest.csv")
z = gb[(gb.variant == "primary") & (gb.stream == "Y3") & (gb.h == 0) & (gb.Tstar >= 2021 * 12) & (gb.C_obs == 0)]
put("ZeroCells", len(z), "int", "w5/gp_backtest.csv Y3 h=0 evaluation origins with C_obs = 0")
put("ZeroGPmin", z.point.min(), "fixed:1", "same cells, GP point: min")
put("ZeroGPmax", z.point.max(), "fixed:1", "same cells, GP point: max")
put("ZeroInside", int(((z.realized >= z.q05) & (z.realized <= z.q95)).sum()), "int",
    "same cells, realized inside the GP 90% interval")
sb = j("w5/surge_bias_audit.json")
sv = c("w5/surge_bias.csv")
s1 = sv[(sv["shape"] == "step") & (sv["size"] == 1.0) & (sv.h == 0)].set_index("estimator")["bias_ratio_of_sums"]
put("SurgeBiasGP", s1["gamma_poisson"], "signedpct:1", "w5/surge_bias.csv step size 1 h=0 gamma_poisson")
put("SurgeBiasCL", s1["chain_ladder"], "signedpct:1", "w5/surge_bias.csv step size 1 h=0 chain_ladder")

# ---------------------------------------------------------------- W6 benchmark
w6a = j("w6/w6_audit.json")
pool = c("w6/w6_pooled.csv").set_index(["stream", "method"])
put("BayesExcluded", w6a["fits_excluded"], "int", "w6_audit fits_excluded")
put("BayesFits", w6a["fits_attempted"], "int", "w6_audit fits_attempted")
put("BayesReruns", w6a["reruns_x4"], "int", "w6_audit reruns_x4")
put("BayesBetaShare", w6a["share_fits_beta_exceeds_section7"], "pct:0", "w6_audit share_fits_beta_exceeds_section7")
secs = w6a["seconds_median_by_stream"]
put("BayesSecSmallMin", min(secs[s] for s in ("Y1", "Y2", "severe")), "int", "w6_audit median seconds Y1, Y2, severe: min")
put("BayesSecLargeMax", max(secs[s] for s in ("Y3", "Y0", "all")), "int", "w6_audit median seconds Y3, Y0, all: max")
put("BayesRelFatal", pool.loc[("Y3", "bayes"), "rel_wis"], "fixed:3", "w6_pooled Y3 bayes rel_wis")
put("GPrelFatalWsix", pool.loc[("Y3", "gamma_poisson"), "rel_wis"], "fixed:3", "w6_pooled Y3 gamma_poisson rel_wis")
put("BayesWisFatal", pool.loc[("Y3", "bayes"), "wis"], "fixed:3", "w6_pooled Y3 bayes wis")
put("GPWisFatal", pool.loc[("Y3", "gamma_poisson"), "wis"], "fixed:3", "w6_pooled Y3 gamma_poisson wis")
put("GPoverBayesPct", (pool.loc[("Y3", "gamma_poisson"), "wis"] - pool.loc[("Y3", "bayes"), "wis"])
    / pool.loc[("Y3", "gamma_poisson"), "wis"], "pct:1", "w6_pooled Y3: (GP wis - Bayes wis) / GP wis")
put("BayesRelLogFatal", pool.loc[("Y3", "bayes"), "rel_wis_log"], "fixed:3", "w6_pooled Y3 bayes rel_wis_log")
put("GPrelLogFatal", pool.loc[("Y3", "gamma_poisson"), "rel_wis_log"], "fixed:3", "w6_pooled Y3 gamma_poisson rel_wis_log")
put("BayesRelInjury", pool.loc[("Y2", "bayes"), "rel_wis"], "fixed:3", "w6_pooled Y2 bayes rel_wis")
put("BayesRelAll", pool.loc[("all", "bayes"), "rel_wis"], "fixed:3", "w6_pooled all bayes rel_wis")
put("BayesRelNoinj", pool.loc[("Y0", "bayes"), "rel_wis"], "fixed:3", "w6_pooled Y0 bayes rel_wis")
bh = c("w6/w6_scores_by_h.csv")
bc = bh[bh.method == "bayes"].groupby("stream")["cov90"].mean()
put("BayesCovLargeMin", min(bc["all"], bc["Y0"]), "fixed:2", "w6_scores_by_h bayes cov90 mean over h, all and Y0: min")
put("BayesCovLargeMax", max(bc["all"], bc["Y0"]), "fixed:2", "w6_scores_by_h bayes cov90 mean over h, all and Y0: max")
rule = c("w6/w6_rule.csv").set_index("stream")
put("BayesSeInjuryHzero", rule.loc["Y2", "abs_se_h0_bayes"], "fixed:3", "w6_rule Y2 abs_se_h0_bayes")
put("CLSeInjuryHzero", rule.loc["Y2", "abs_se_h0_cl"], "fixed:3", "w6_rule Y2 abs_se_h0_cl")
for mth, pre in (("gamma_poisson", "GP"), ("bayes", "Bayes")):
    r = bh[(bh.stream == "Y3") & (bh.h == 0) & (bh.method == mth)].iloc[0]
    put(f"{pre}CovFatalHzeroWsix", r.cov90, "fixed:3", f"w6_scores_by_h Y3 h=0 {mth} cov90")

# ---------------------------------------------------------------- W6b negative binomial (prereg/W6b_negbin.md)
nba = j("w6nb/nb_audit.json")
nbr = c("w6nb/nb_rule.csv").set_index("stream")
nbp = c("w6nb/nb_pooled.csv").set_index(["stream", "method"])
nbh = c("w6nb/nb_scores_by_h.csv")
put("NBFits", nba["fits_finished"], "int", "w6nb/nb_audit fits_finished")
put("NBReruns", nba["reruns_x4"], "int", "w6nb/nb_audit reruns_x4")
put("NBExcluded", nba["fits_excluded"], "int", "w6nb/nb_audit fits_excluded")
put("NBConvFatal", nba["converged_by_stream"]["Y3"], "int", "w6nb/nb_audit converged_by_stream Y3")
assert not nba["completed"]["Y3"] and all(nba["completed"][s] for s in ("Y1", "Y2", "severe", "Y0", "all"))
assert (nbr["recommendation"].astype(str) != "bayes_nb").all()      # no stream changes recommendation
for s, nm in (("Y0", "Noinj"), ("all", "All"), ("Y2", "Injury"), ("Y1", "Crash"), ("severe", "Severe")):
    put(f"NBRel{nm}", nbp.loc[(s, "bayes_nb"), "rel_wis"], "fixed:3", f"w6nb/nb_pooled {s} bayes_nb rel_wis")
_nl = nbh[(nbh.method == "bayes_nb") & nbh.stream.isin(["Y0", "all"]) & (nbh.h >= 1)]
put("NBCovLargeMin", _nl.cov90.min(), "fixed:2", "w6nb/nb_scores_by_h bayes_nb cov90, Y0 and all, h 1 to 24: min")
put("NBCovLargeMax", _nl.cov90.max(), "fixed:2", "w6nb/nb_scores_by_h bayes_nb cov90, Y0 and all, h 1 to 24: max")
_g = nbh[(nbh.h == 1) & nbh.stream.isin(["Y0", "all", "Y2"])].pivot(index="stream", columns="method", values="scaled_error").abs()
assert ((_g["bayes_nb"] - _g["chain_ladder"]) > 0.01).all()           # the guard fails in these three streams
put("NBSeHoneMin", _g["bayes_nb"].min(), "fixed:3", "w6nb/nb_scores_by_h h=1 |scaled_error| bayes_nb, Y0 all Y2: min")
put("NBSeHoneMax", _g["bayes_nb"].max(), "fixed:3", "w6nb/nb_scores_by_h h=1 |scaled_error| bayes_nb, Y0 all Y2: max")
put("CLSeHoneMax", _g["chain_ladder"].max(), "fixed:3", "w6nb/nb_scores_by_h h=1 |scaled_error| chain_ladder, Y0 all Y2: max")
rr = j("w6nb/nb_r_report.json")
put("NBRFailExcl", rr["excluded_r_failing"], "int", "w6nb/nb_r_report excluded_r_failing")

# ---------------------------------------------------------------- W7 thresholds
th = c("w7/thresholds.csv")
th = th[th.governing == True]  # noqa: E712
for s, nm in (("Y0", "Noinj"), ("Y1", "Crash"), ("severe", "Severe"), ("Y3", "Fatal")):
    for h, hn in ((0, "Hzero"), (1, "Hone")):
        put(f"Mincl{nm}{hn}", int(th[(th.curve == s) & (th.h == h)].mu_CL.iloc[0]), "int",
            f"w7/thresholds.csv governing {s} h={h} mu_CL")

for s, nm in (("severe", "Severe"), ("Y3", "Fatal")):
    put(f"Minpool{nm}Hzero", int(th[(th.curve == s) & (th.h == 0)].mu_pool.iloc[0]), "int",
        f"w7/thresholds.csv governing {s} h=0 mu_pool")

dc = c("w7/delay_curve_check.csv")
put("DelayCurveChecked", len(dc), "int", "w7/delay_curve_check.csv: largest strata checked")
put("DelayCurveExceed", int(dc.exceeds_ref95_max.astype(str).eq("True").sum()), "int",
    "w7/delay_curve_check.csv: strata whose largest gap to the national curve exceeds the 95% reference")

# ---------------------------------------------------------------- W9 channels
w9 = j("w9/w9_audit.json")["decision"]
for s, nm in (("all", "All"), ("Y0", "Noinj"), ("Y1", "Crash"), ("Y2", "Injury"), ("severe", "Severe")):
    put(f"Chan{nm}", w9[s]["relative_wis"], "fixed:3", f"w9_audit decision.{s}.relative_wis")

# ---------------------------------------------------------------- W11a snapshots
hr_ = j("w11a/w11a_audit.json")["headline_rule"]
put("SnapCovMin", min(v["cov90"] for v in hr_.values()), "fixed:2", "w11a_audit headline_rule cov90: min over streams")
put("SnapCovMax", max(v["cov90"] for v in hr_.values()), "fixed:2", "w11a_audit headline_rule cov90: max over streams")
put("SnapIncMin", min(v["inc_ratio"] for v in hr_.values()), "fixed:2", "w11a_audit headline_rule inc_ratio: min")
put("SnapIncMax", max(v["inc_ratio"] for v in hr_.values()), "fixed:2", "w11a_audit headline_rule inc_ratio: max")
cs = pd.concat([c("w11a/companion_scores_S2.csv")])
cv = cs[cs.method == "nowcast"]["cov90"] if "method" in cs else cs["cov90"]
put("CompCovMin", cv.min(), "fixed:2", "w11a/companion_scores_S2.csv nowcast cov90: min")
put("CompCovMax", cv.max(), "fixed:2", "w11a/companion_scores_S2.csv nowcast cov90: max")

# ---------------------------------------------------------------- W10 monitoring
pr = c("w10/injection_pairs.csv")
q = pr[(pr.operating_point == "cal120") & (pr.input == "MH") & (pr.delta == 1.0) & (pr.X == "N") & (pr.Y == "A")]
put("NAdiffMin", q.diff_mean_delay_miss12_X_minus_Y.abs().min(), "fixed:2", "injection_pairs cal120 MH size 1 N-A |diff|: min")
put("NAdiffMax", q.diff_mean_delay_miss12_X_minus_Y.abs().max(), "fixed:2", "injection_pairs cal120 MH size 1 N-A |diff|: max")
for y, nm in (("A", "UAdiffCusumStep"), ("E", "UEdiffCusumStep")):
    r = pr[(pr.operating_point == "cal120") & (pr.input == "MH") & (pr.delta == 1.0) & (pr.chart == "CUSUM")
           & (pr["shape"] == "step") & (pr.X == "U") & (pr.Y == y)].iloc[0]
    put(nm, r.diff_mean_delay_miss12_X_minus_Y, "fixed:2", f"injection_pairs cal120 MH CUSUM step U-{y} diff")
for y, nm in (("E", "NEdiff"),):
    qq = pr[(pr.operating_point == "cal120") & (pr.input == "MH") & (pr.delta == 1.0) & (pr.X == "N") & (pr.Y == y)
            & (pr["shape"] == "step") & (pr.chart.isin(["R1", "R2", "EWMA"]))]
    put(nm + "Min", qq.diff_mean_delay_miss12_X_minus_Y.abs().min(), "fixed:2", "N-E step R1, R2, EWMA |diff|: min")
    put(nm + "Max", qq.diff_mean_delay_miss12_X_minus_Y.abs().max(), "fixed:2", "N-E step R1, R2, EWMA |diff|: max")
crp = c("w10/claim_rules_primary.csv")
put("QuietRecalCharts", crp[crp.quiet_recalibration_required.astype(str) == "True"].chart.nunique(), "int",
    "w10/claim_rules_primary: charts whose quiet-month check required recalibration")
ss = c("w10/injection_summary_clean.csv")
ss = ss[(ss.operating_point == "cal120") & (ss.input == "MH") & (ss.delta == 1.0)]
put("ShareDetMax", ss.share_detected.max(), "pct:0", "injection_summary_clean cal120 MH size 1 share_detected: max over cells and arms")
put("ShareDetMin", ss.share_detected.min(), "pct:0", "same: min")
put("DelayMissMin", ss.mean_delay_miss12.min(), "fixed:1", "same, mean_delay_miss12: min")
put("DelayMissMax", ss.mean_delay_miss12.max(), "fixed:1", "same, mean_delay_miss12: max")
sw = c("w10/sweep_metrics.csv")
sw = sw[(sw.operating_point == "cal120")]
for inp, chart, nm in (("z0", "R2", "SubmittedChart"), ("MH", "CUSUM", "CusumMH")):
    for arm in ("U", "E", "A", "N"):
        r = sw[(sw.input == inp) & (sw.chart == chart) & (sw.arm == arm)].iloc[0]
        put(f"Sweep{nm}{'Uadj' if arm == 'U' else {'E': 'Own', 'A': 'Adj', 'N': 'Corr'}[arm]}",
            int(r.streams_with_alarm), "int", f"w10/sweep_metrics.csv cal120 {inp} {chart} {arm} streams_with_alarm")
csa = c("w10/case_study_alarms.csv")
k = csa[(csa.operating_point == "cal120") & (csa["case"].str.startswith("Hyundai"))]
put("CaseAlarmCount", int(k.first_alarm_in_window.notna().sum()), "int",
    "w10/case_study_alarms cal120 Hyundai/Kia: chart-arm combinations with an alarm in the window")
put("CaseCombos", len(k), "int", "same: chart-arm combinations")
oth = csa[(csa.operating_point == "cal120") & (~csa["case"].str.startswith("Hyundai"))]
put("OtherCaseAlarmCount", int(oth.first_alarm_in_window.notna().sum()), "int",
    "w10/case_study_alarms cal120 Bolt and ARC: chart-arm combinations with an alarm in the window")

# ---------------------------------------------------------------- W11b linkage
ms = c("w11b/measures.csv")
prim = ms[(ms.primary_cell == True) & (ms.event_set == "combined") & (ms.unit == "episode")]  # noqa: E712
for inp, chart, nm in (("z0", "R2", "Rtwo"), ("MH", "CUSUM", "Cusum")):
    for meas, mn in (("followed", "Fol"), ("preceded", "Pre")):
        r = prim[(prim.input == inp) & (prim.chart == chart) & (prim.measure == meas)].iloc[0]
        put(f"Link{nm}{mn}Hits", int(r.hits), "int", f"w11b/measures.csv primary {inp} {chart} {meas} hits")
        put(f"Link{nm}{mn}Den", int(r.denominator), "int", f"same, denominator")
        put(f"Link{nm}{mn}Share", r.pooled_share, "fixed:3", f"same, pooled_share")
        put(f"Link{nm}{mn}Bench", r.bench1_mean, "fixed:3", f"same, bench1_mean")
        put(f"Link{nm}{mn}BenchHi", r.bench1_q975, "fixed:3", f"same, bench1_q975")
        if meas == "preceded":
            put(f"Link{nm}Lead", r.lead_median, "fixed:1", f"same, lead_median (months)")
gate = j("w11b/gate.json")
put("LinkStreams", gate["streams_with_primary_event"], "int", "w11b/gate.json streams_with_primary_event")
put("LinkEvents", gate["primary_events"], "int", "w11b/gate.json primary_events")
put("LinkInv", gate["primary_investigation_events"], "int", "w11b/gate.json primary_investigation_events")
put("LinkRecalls", gate["primary_recall_events"], "int", "w11b/gate.json primary_recall_events")

# ---------------------------------------------------------------- W3 P8 single-row year check, recomputed with
# the W3 script's own functions on its saved complaint table (criterion ii of W3 Section 4)
import importlib.util  # noqa: E402
from common import T_CUTOFF  # noqa: E402
_sp = importlib.util.spec_from_file_location("w3r", os.path.join(HERE, "20_reconstruction.py"))
_w3r = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_w3r)
_c = pd.read_parquet(os.path.join(R, "w3", "complaints_reconstructed.parquet"))
_base = _w3r.day_mature(_c, T_CUTOFF)
_single = _base[_base["n_rows"] == 1]
_yr = (_single["cohort_p"] // 12).astype(int)
_by = _single.assign(yr=_yr).groupby(["yr", "severity"])["delay_days"].agg(["median", "size"]).unstack("severity")
_years = _by[_by[("size", 3)] >= 20]
assert len(_years) == w3["P8"]["c_single_row"]["years_tested"], "year count differs from the W3 audit"
_fail = _years[~(_years[("median", 3)] > _years[("median", 0)])]
put("SingleRowFailYears", len(_fail), "int", "single-row cohort years (>= 20 fatality) where the fatality median is not above no-injury")
if len(_fail) == 1:
    put("SingleRowFailYear", int(_fail.index[0]), "fixed:0", "that cohort year")
    put("SingleRowFailMedFatal", float(_fail[("median", 3)].iloc[0]), "fixed:1", "fatality median days in that year")
    put("SingleRowFailMedNoinj", float(_fail[("median", 0)].iloc[0]), "fixed:0", "no-injury median days in that year")
    put("SingleRowFailNFatal", int(_fail[("size", 3)].iloc[0]), "int", "fatality complaints in that year")

# ---------------------------------------------------------------- Data section (W3.5, I-5, I-6, W0.7)
from common import AUDIT_DIR  # noqa: E402
ba = json.load(open(os.path.join(AUDIT_DIR, "build_audit.json"), encoding="utf-8"))
put("NegDelayComplaints", ba["complaint_level"]["negative_delay"], "int", "results/audits/build_audit.json complaint_level.negative_delay")
put("NegDelayShare", ba["complaint_level"]["negative_delay"] / w3["distinct_odino"], "pct:3",
    "complaint_level.negative_delay / w3_audit distinct_odino")
rd = w3["row_disagreement"]
for f, nm, fmt in (("faildate_dt", "DisFail", "pct:1"), ("ldate_dt", "DisRecv", "pct:1"), ("severity", "DisSev", "pct:1"),
                   ("make", "DisMake", "pct:1"), ("yeartxt", "DisYear", "pct:1"), ("cmpl_type", "DisChan", "pct:1"),
                   ("comp_family", "DisFam", "pct:0")):
    put(nm, rd[f]["share_of_multirow"], fmt, f"w3_audit row_disagreement.{f}.share_of_multirow")
put("MultiRowComplaints", w3["distinct_odino"] - w3["rows_per_odino"]["1"], "int", "w3_audit distinct_odino - rows_per_odino[1]")
_vin = _c["vin"].astype(str).str.strip().str.len()
put("VinMaxLen", int(_vin.max()), "int", "w3/complaints_reconstructed.parquet: longest VIN field value (characters)")
put("VinElevenShare", float((_vin == 11).sum() / (_vin > 0).sum()), "pct:1",
    "w3/complaints_reconstructed.parquet: share of non-empty VIN values with 11 characters")
from common import PARQUET  # noqa: E402
_pq = pd.read_parquet(PARQUET, columns=["cmpl_type"])
_cnt = _pq["cmpl_type"].astype(str).value_counts()
_cnt.rename_axis("cmpl_type").reset_index(name="complaints").to_csv(os.path.join(R, "w0_7", "code_counts.csv"), index=False)
_extra = ["MIVQ", "MVOQ", "SVOQ", "LETR", "CON", "CAG"]
put("ExclConsumerN", int(_cnt.reindex(_extra).fillna(0).sum()), "int", "processed table: complaints under MIVQ, MVOQ, SVOQ, LETR, CON, CAG")
put("ExclConsumerShare", _cnt.reindex(_extra).fillna(0).sum() / _cnt.sum(), "pct:1", "same / all complaints")
put("CodesInFile", int(len(_cnt)), "int", "processed table: distinct first-row CMPL_TYPE values")
un0 = j("untraced_numbers.json")
put("TenYearShare", un0["ten_year_cap_retained_share"]["value"], "pct:1", "untraced_numbers ten_year_cap_retained_share")

# ---------------------------------------------------------------- consistency repairs (repro_log section 5)
un = j("untraced_numbers.json")
nb = [abs(un[f"h0_naive_bias_{s}"]["value"]) for s in ("Y0", "Y1", "Y2", "all", "severe")]
put("NaiveHzeroAbsMin", min(nb), "pct:0", "untraced_numbers h0_naive_bias, streams other than Y3: min |bias|")
put("NaiveHzeroAbsMax", max(nb), "pct:0", "untraced_numbers h0_naive_bias, streams other than Y3: max |bias|")
put("OnestepMarginMin", un["onestep_minus_cl_absbias_margin_min"]["value"], "fixed:1",
    "untraced_numbers onestep_minus_cl_absbias_margin_min (percentage points)")
put("OnestepMarginMax", un["onestep_minus_cl_absbias_margin_max"]["value"], "fixed:1",
    "untraced_numbers onestep_minus_cl_absbias_margin_max (percentage points)")

# ---------------------------------------------------------------- W6c paired comparison (fatality)
pf = j("w6c/paired_fatality.json")
assert pf["branch"] == "contains_zero" and not pf["secondaries_disagreeing"]   # wording branch of W6c Section 4
put("PairedFatalOrigins", pf["n_origins"], "int", "w6c/paired_fatality.json n_origins")
put("PairedFatalMean", pf["natural"]["primary_b4"]["mean"], "fixed:3", "w6c primary_b4 mean of d = WIS_GP - WIS_Bayes")
put("PairedFatalLo", pf["natural"]["primary_b4"]["lo"], "fixed:3", "w6c primary_b4 lower 2.5 percent")
put("PairedFatalHi", pf["natural"]["primary_b4"]["hi"], "fixed:3", "w6c primary_b4 upper 97.5 percent")

write_json(OUT, D)
print(len(D), "entries written to", OUT)
