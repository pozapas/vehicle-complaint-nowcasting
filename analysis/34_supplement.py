"""Supplementary material (tables generated from frozen results, moved text).

    python analysis/34_supplement.py

Writes supplement/supplement.tex. Numbers in prose come from
manuscript/numbers.tex (input by the document); table cells are read here from results/extended files.
The two passages moved out of the main text are taken from an earlier draft of the Results
(backups/05_results_pre_stage2.tex), with the consistency repairs of repro_log.md section 5 and
the G5 word rules applied by explicit replacements that are asserted.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RESULTS_EXT, ROOT  # noqa: E402

REV = os.path.join(ROOT)
OUT = os.path.join(REV, "supplement", "supplement.tex")
R = RESULTS_EXT
MINUS = "$-$"


def f(v, k=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.{k}f}"
    return s.replace("-", MINUS) if v < 0 else s


def esc(t):
    return str(t).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%").replace("#", "\\#")


def longtable(caption, label, cols, head, rows, size="\\footnotesize"):
    # One table style throughout: caption above in the caption-package style, booktabs rules,
    # the header repeated with "(continued)" on later pages. Two body sizes only: footnotesize,
    # and scriptsize for the wide tables (callers that asked for \tiny get scriptsize).
    if size == "\\tiny":
        size = "\\scriptsize"
    ncol = head.count("&") + 1
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    return (f"{{{size}\n\\begin{{longtable}}{{{cols}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n"
            f"{head} \\\\\n\\midrule\n\\endfirsthead\n"
            f"\\caption[]{{\\textit{{(continued)}}}}\\\\\n\\toprule\n{head} \\\\\n\\midrule\n\\endhead\n"
            f"\\midrule\n\\multicolumn{{{ncol}}}{{r}}{{\\textit{{continued on the next page}}}}\\\\\n\\endfoot\n"
            f"\\bottomrule\n\\endlastfoot\n"
            f"{body}\n\\end{{longtable}}\\par}}\n")


parts = []

# S1 complaint-source codes
cc = pd.read_csv(os.path.join(R, "w0_7", "code_counts.csv"))
kept = {"IVOQ", "EVOQ", "VOQ", "MAVQ"}
extra = {"MIVQ", "MVOQ", "SVOQ", "LETR", "CON", "CAG"}
rows = [[esc(r.cmpl_type), f"{int(r.complaints):,}", ("kept" if r.cmpl_type in kept else
        ("consumer-originated, excluded; all-codes variant" if r.cmpl_type in extra else "excluded"))]
        for r in cc.itertuples()]
parts.append("\\section{Complaint-source codes}\n" + longtable(
    "Complaints by first-row complaint-source code (\\texttt{CMPL\\_TYPE}), all reconstructed complaints.",
    "tab:s-codes", "@{}lrl@{}", "Code & Complaints & Use", rows))

# S2 W7 thresholds
th = pd.read_csv(os.path.join(R, "w7", "thresholds.csv"))
th = th[th.governing.astype(str) == "True"]
rows = [[esc(r.curve), str(int(r.h)), esc(r.mu_CL), esc(r.mu_pool), f(r.cov90_cl_at_mu_CL, 2), esc(r.source)]
        for r in th.itertuples()]
parts.append("\\section{Minimum cohort sizes}\nThe chain-ladder threshold $\\mu_{\\mathrm{CL}}$ is the smallest "
             "expected eventual count at which the relative root mean squared error is at most 0.25 at that "
             "size and every larger one; below $\\mu_{\\mathrm{pool}}$ it exceeds 0.50 and only pooled "
             "monitoring is advised (negative binomial size 10, fitted delay curves with bootstrap "
             "and drift error in the factors).\n" + longtable(
                 "Minimum cohort sizes by delay curve and horizon, with the chain-ladder 90\\% coverage at "
                 "$\\mu_{\\mathrm{CL}}$.", "tab:s-thresholds", "@{}lrrrrl@{}",
                 "Curve & $h$ & $\\mu_{\\mathrm{CL}}$ & $\\mu_{\\mathrm{pool}}$ & Cov.\\ at $\\mu_{\\mathrm{CL}}$ & Source", rows))

# S2b thinning of the national severe stream (prereg W7 Section 4) and the check of the thresholds (W7 Section 6)
tr7 = pd.read_csv(os.path.join(R, "w7", "thinning_results.csv"))
EST7 = {"chain_ladder": "chain ladder", "gp": "Gamma-Poisson"}
rows = [[esc(r.arm), EST7.get(r.estimator, esc(r.estimator)), str(int(r.k)), str(int(r.h)), f(r.rel_bias),
         f"{f(r.rel_rmse)} ({f(r.rel_rmse_sd_between)})", f(r.cov90, 2), f(r.rel_wis)] for r in tr7.itertuples()]
tc7 = pd.read_csv(os.path.join(R, "w7", "thinning_check.csv"))
rows2 = [[str(int(r.k)), str(int(r.h)), f(r.armA_cl_rel_rmse), f(r.sim_cl_rel_rmse_nb10), f(r.ratio, 2),
          f(r.abs_diff), ("yes" if str(r.flag) == "True" else "no")] for r in tc7.itertuples()]
parts.append("The thresholds of the severe curve were checked on real data by thinning the national severe "
             "stream. Each complaint was kept with probability $p_k = k/m$, where $m$ is the mean eventual count "
             "of severe cohorts from 2016-01 to 2023-06, for $k$ = 5, 10, 20, 50 and 100, with 20 thinnings per "
             "$k$. In arm A the thinned counts use the maturity factors, bootstrap draws, drift scale and dispersion "
             "of the un-thinned national stream, and the Gamma-Poisson prior comes from the thinned stream's own "
             "history. In arm B the chain ladder is fitted on the thinned stream alone. Metrics are scaled by $p_k$ "
             "times the mean un-thinned eventual count of the scored cells and pooled over the 20 thinnings, with "
             "the between-thinning standard deviation of the relative RMSE in parentheses. The fatality-curve "
             "thresholds were not checked this way and rest on simulation alone.\n"
             + longtable("Thinning of the national severe stream: relative bias, relative RMSE, 90\\% coverage and "
                         "relative WIS by arm, estimator, expected count $k$ and horizon.", "tab:s-thin",
                         "@{}llrrrrrr@{}", "Arm & Estimator & $k$ & $h$ & Rel.\\ bias & Rel.\\ RMSE (SD) & Cov.\\ 90 & Rel.\\ WIS",
                         rows, "\\tiny")
             + longtable("Check of the severe-curve thresholds against simulation: chain-ladder relative RMSE in "
                         "thinning arm A and in the simulation at the same expected count (negative binomial size 10), "
                         "their ratio and absolute difference. A cell is flagged when the ratio exceeds 1.5 and the "
                         "difference exceeds 0.05.", "tab:s-thincheck", "@{}rrrrrrl@{}",
                         "$k$ & $h$ & Arm A & Simulation & Ratio & Difference & Flag", rows2))

# S3 single-row factors
sr = pd.read_csv(os.path.join(R, "w3", "factors_single_row.csv")); sr = sr.rename(columns={sr.columns[0]: "h"})
cols = list(sr.columns)
rows = [[esc(x) if not isinstance(x, float) else f(x) for x in r] for r in sr.itertuples(index=False)]
parts.append("\\section{Single-row maturity factors}\n" + longtable(
    "Maturity factors estimated on single-row complaints, beside the primary factors.", "tab:s-singlerow",
    "@{}" + "l" * len(cols) + "@{}", " & ".join(esc(c) for c in cols), rows))

# S4 channel-stratified variant
w9 = json.load(open(os.path.join(R, "w9", "w9_audit.json"), encoding="utf-8"))["decision"]
rows = []
for s, d in w9.items():
    b = d.get("block_bootstrap_95") or [np.nan, np.nan]
    rows.append([esc(s), f(d.get("relative_wis")), f"[{f(b[0])}, {f(b[1])}]", f(d.get("mae_ratio")),
                 esc(d.get("stratifiable")), esc(d.get("helps_materially"))])
parts.append("\\section{Channel-stratified factors}\n" + longtable(
    "Channel-stratified against pooled nowcasts on the 30 held-out origins: relative WIS with block-bootstrap "
    "interval, ratio of mean absolute errors, and the pre-specified decision.", "tab:s-channel", "@{}lrrrll@{}",
    "Stream & Rel.\\ WIS & 95\\% interval & MAE ratio & Stratifiable & Helps", rows))

# S5 benchmark, all horizons of Table 2
bh = pd.read_csv(os.path.join(R, "w6", "w6_scores_by_h.csv"))
bh = bh[bh.h.isin([0, 1, 3, 6, 12, 24])]
rows = [[esc(r.stream), str(int(r.h)), esc(r.method), f(r.rel_wis), f(r.scaled_error), f(r.scaled_mae),
         f(r.cov50, 2), f(r.cov90, 2)] for r in bh.itertuples()]
parts.append("\\section{Benchmark, all horizons}\n" + longtable(
    "Benchmark scores at horizons 0, 1, 3, 6, 12 and 24 months on the identical cells of Table~\\ref{tab:benchmark} of the "
    "manuscript.", "tab:s-bench", "@{}lrlrrrrr@{}",
    "Stream & $h$ & Method & Rel.\\ WIS & Scaled error & sMAE & Cov.\\ 50 & Cov.\\ 90", rows, "\\tiny"))

# S5b paired comparison in the fatality stream (prereg/W6c_paired.md), added 2026-11-28
pf = json.load(open(os.path.join(R, "w6c", "paired_fatality.json"), encoding="utf-8"))
_p4, _p8, _lg = pf["natural"]["primary_b4"], pf["natural"]["secondary_b8"], pf["log"]["primary_b4"]
rows = [["Interval score, block length 4 (primary)", f(_p4["mean"]), f(_p4["lo"]), f(_p4["hi"]), f(_p4["p"], 2)],
        ["Interval score, block length 8", f(_p8["mean"]), f(_p8["lo"]), f(_p8["hi"]), f(_p8["p"], 2)],
        ["Log-scale interval score, block length 4", f(_lg["mean"]), f(_lg["lo"]), f(_lg["hi"]), f(_lg["p"], 2)]]
parts.append("\\section{Paired comparison in the fatality stream}\nThis comparison was specified after the pooled "
             "scores of Table~\\ref{tab:benchmark} of the manuscript were known, and before any per-origin difference "
             "was computed. For each of the " + str(pf["n_origins"]) + " origins kept in the fatality stream, the loss "
             "of each estimator is its mean interval score over that origin's 25 common cells, and the difference is "
             "the Gamma-Poisson loss minus the Bayesian loss, so a positive value favours the Bayesian model. The "
             "interval is the 2.5th to 97.5th percentile of 10,000 circular moving-block bootstrap means over origins "
             "in time order, and the two-sided p-value is the share of centred bootstrap means at least as far from "
             "zero as the observed mean. The Bayesian model scored lower at " + str(pf["natural"]["origins_bayes_lower"])
             + " origins and the Gamma-Poisson estimator at " + str(pf["natural"]["origins_gp_lower"]) + ".\n"
             + longtable("Paired difference in per-origin interval score, Gamma-Poisson minus Bayesian, fatality stream.",
                         "tab:s-paired", "@{}lrrrr@{}", "Score and block length & Mean & 2.5\\% & 97.5\\% & $p$", rows))

# S6 injection results, all inputs, charts, shapes and sizes at ARL0 = 120
ss = pd.read_csv(os.path.join(R, "w10", "injection_summary_clean.csv"))
ss = ss[ss.operating_point == "cal120"]
rows = [[esc(r.input), esc(r.chart), esc(r.arm), esc(r.shape), f(r.delta, 1), esc(r.calibration_status),
         f(r.achieved_calibration_rate, 4), str(int(r.n_units_clean)), f(r.share_detected, 3),
         f(r.mean_delay_miss12, 2)] for r in ss.itertuples()]
parts.append("\\section{Injection experiment, all cells}\n"
             "Codes used in the tables of this section and of Section~S8: input z0 is the single-month score and MH "
             "the multi-horizon statistic; charts R1 and R2 are the single-month and two-consecutive-month rules; arms "
             "U, E, A and N are the unadjusted, own-delay, maturity-adjusted and corrected arms. Size is the surge size, "
             "Calibration the calibration status (defined in Section~S8), Rate the achieved in-control alarm rate per "
             "stream-month, $n$ the number of injections evaluated, Share the share detected, and Delay the mean "
             "detection delay in months with misses counted as 12.\n" + longtable(
    "Detection of injected surges at one alarm per 120 stream-months, every input, chart, arm, shape and size.",
    "tab:s-inject", "@{}lllllrrrrr@{}",
    "Input & Chart & Arm & Shape & Size & Calibration & Rate & $n$ & Share & Delay", rows, "\\tiny"))

# S6b quiet-month recalibration (W10 Amendment 1, items 2, 4 and 6): calibration status and achieved rates
ct = pd.read_csv(os.path.join(R, "w10", "calibration_thresholds.csv"))
ct = ct[ct.operating_point.str.startswith("cal120_quietrecal")]
lab = lambda op: "all arms" if op == "cal120_quietrecal" else "pair " + op.split("_pair_")[1].replace("_", ", ")  # noqa: E731
rows = [[esc(lab(r.operating_point)), esc(r.input), esc(r.chart), esc(r.arm), f"{r.target_rate:.6f}",
         ("--" if pd.isna(r.achieved_rate) else f"{r.achieved_rate:.6f}"), esc(r.status)] for r in ct.itertuples()]
sq = pd.read_csv(os.path.join(R, "w10", "injection_summary_clean.csv"))
sq = sq[(sq.operating_point == "cal120_quietrecal") & (sq.input == "MH")]
rows2 = [[esc(r.chart), esc(r.arm), esc(r.shape), f(r.delta, 1), esc(r.calibration_status),
          f(r.achieved_calibration_rate, 6), str(int(r.n_units_clean)), f(r.share_detected, 3),
          f(r.mean_delay_miss12, 2)] for r in sq.itertuples()]
parts.append("\\section{Quiet-month recalibration}\nWhen a chart's real and simulated quiet-month alarm rates "
             "differed by more than a factor of two, all four arms of that chart were recalibrated on the real "
             "quiet months, each to its own simulated quiet-month rate. A discrete statistic cannot always reach "
             "its target exactly. In that case the largest threshold whose rate does not exceed the target is "
             "used, the calibration is marked discrete\\_limited, and its achieved rate is reported beside the "
             "results that use it. When the arm credited with a gain has an achieved rate more than 1.02 times "
             "that of the arm it is compared with, it is recalibrated to the other arm's rate (rows marked pair). A calibration with "
             "no threshold in its search range is marked not\\_calibratable, and a claim that needs it is not "
             "evaluable under this calibration. Rates are alarms per monitored stream-month.\n"
             + longtable("Quiet-month recalibration: target and achieved in-control rate of every recalibrated "
                         "chart and arm, and of the pairwise recalibrations.", "tab:s-quietcal", "@{}lllllll@{}",
                         "Calibration & Input & Chart & Arm & Target & Achieved & Status", rows, "\\tiny")
             + longtable("Detection of injected surges on the multi-horizon charts after the quiet-month "
                         "recalibration, with the calibration status and achieved rate of each arm.",
                         "tab:s-quietinj", "@{}llllllrrr@{}",
                         "Chart & Arm & Shape & Size & Calibration & Rate & $n$ & Share & Delay", rows2, "\\tiny"))

# S7 W4 diagnostics at the historical origins
dg = pd.read_csv(os.path.join(R, "w4", "diagnostics_table.csv"))
rows = [[esc(r.origin), esc(r.stream), f(r.omega, 2), f(r.chi_p_sim, 3), f(r.tauF0), f(r.tauF1), f(r.tauF3),
         f(r.x_cal_detr_p_sim, 3), f(r.succ_rho_detr, 2)] for r in dg.itertuples()]
parts.append("\\section{Chain-ladder diagnostics at three origins}\n" + longtable(
    "Diagnostics of the chain-ladder assumptions at the origins 2018-01, 2021-01 and the cutoff.",
    "tab:s-diag", "@{}llrrrrrrr@{}",
    "Origin & Stream & $\\hat\\omega$ & $p_{\\chi^2}$ & $\\tau_F(0)$ & $\\tau_F(1)$ & $\\tau_F(3)$ & $p_{\\mathrm{cal}}$ & $\\rho$", rows))

# S7b tau_F intervals, per-step tables and group similarity (prereg W4 Sections 3 to 5 and 9)
rows = [[esc(r.origin), esc(r.stream)] + [f"{f(getattr(r, 'tauF%d' % h))} [{f(getattr(r, 'tauF%d_lo' % h))}, "
                                         f"{f(getattr(r, 'tauF%d_hi' % h))}]" for h in (0, 1, 3)]
        for r in dg.itertuples()]
parts.append(longtable("Cohort-to-cohort spread $\\tau_F(h)$ of the log cumulative factor from $h$ to 12 months, with "
                       "95\\% cohort-bootstrap intervals, at the three origins.", "tab:s-tauci", "@{}llrrr@{}",
                       "Origin & Stream & $\\tau_F(0)$ & $\\tau_F(1)$ & $\\tau_F(3)$", rows))
ps = pd.read_csv(os.path.join(R, "w4", "per_step.csv"))
tp = pd.read_csv(os.path.join(R, "w4", "trend_per_step.csv"))
ps = ps.merge(tp[["origin", "stream", "d", "slope_per60", "se", "usable"]], on=["origin", "stream", "d"], how="left")
ps = ps.sort_values(["origin", "stream", "d"])
rows = []
for r in ps.itertuples():
    ok = str(r.usable) == "True"
    rows.append([esc(r.origin), esc(r.stream), str(int(r.d)), str(int(r.K)), f"{r.median_c0:,.0f}",
                 (f(r.tau) if str(r.interpretable) == "True" else "n.i."), f(r.chi, 1),
                 (f(r.slope_per60) if ok else "--"), (f(r.se) if ok else "--")])
parts.append("The per-step tables give, for each origin, stream and development step $d$, the number of cohorts "
             "$K_d$, the median count of the step, the excess spread $\\tau(d)$ of the log development factor across "
             "cohorts (not interpreted, n.i., where the median count is below 30), the Pearson chi-square of the "
             "step, and the logit trend slope per 60 cohort months with its quasi-binomial standard error (-- where "
             "the fit was skipped because it did not converge or the step had fewer than five increments).\n"
             + longtable("Per-step heterogeneity and trend statistics at the three origins.", "tab:s-perstep",
                         "@{}llrrrrrrr@{}", "Origin & Stream & $d$ & $K_d$ & Median & $\\tau(d)$ & $\\chi^2$ & Slope & SE",
                         rows, "\\tiny"))
gs = pd.read_csv(os.path.join(R, "w4", "group_similarity.csv"))
gd = pd.read_csv(os.path.join(R, "w4", "group_dissimilar.csv"))
key = ["block", "pool", "var", "group"]
wide = gs.pivot_table(index=key, columns="h", values="e_vs_pool", aggfunc="first").reset_index()
wide.columns = [("e%d" % c) if isinstance(c, (int, float)) and not isinstance(c, bool) else c for c in wide.columns]
meta = gs.drop_duplicates(key)[key + ["n", "share", "too_small"]]
wide = wide.merge(meta, on=key).merge(gd, on=key, how="left")
order = {"2018-07..2023-06": 0, "2010-02..2015-01": 1, "2013-02..2018-01": 2}
wide = wide.assign(_o=wide.block.map(order)).sort_values(["_o", "pool", "var", "group"])
VAR = {"severity": "severity", "channel": "channel", "make": "make", "comp_family": "family"}
rows = []
for r in wide.itertuples():
    status = "too small" if str(r.too_small) == "True" else ("dissimilar" if str(r.dissimilar) == "True" else "similar")
    rows.append([r.block.replace("..", "--"), esc(r.pool), esc(VAR.get(r.var, r.var)), esc(("Y" + str(r.group)) if r.var == "severity" else r.group),
                 f"{int(r.n):,}", f(r.share, 3)] + [f(getattr(r, "e%d" % h)) for h in (0, 1, 3, 6, 12)] + [status])
parts.append("The comparison of delay curves of pooled groups applies, for each group and block of mature cohorts, "
             "the pooled factor to the group and reports the relative error $e_g(h) = \\log\\{F_{\\mathrm{pool}}(h)/"
             "F_g(h)\\}$ at $h$ = 0, 1, 3, 6 and 12. A group is dissimilar if $|e_g(h)|$ exceeds 0.05 at some $h \\le 3$ "
             "and exceeds the 97.5th percentile of $|e_g(h)|$ for a group of the same size drawn from the pooled delay "
             "distribution; a group with fewer than 200 complaints in the block is too small to classify. Severity "
             "classes and channels are compared inside the all-complaints stream, and severity classes, the five "
             "largest makes and the five largest component families inside the severe stream. A dissimilar group "
             "biases a pooled factor only when its share of the stream changes.\n"
             + longtable("Relative error of applying the pooled maturity factor to each group, by block of mature "
                         "cohorts.", "tab:s-groups", "@{}llllrrrrrrrl@{}",
                         "Block & Stream & Grouping & Group & $n$ & Share & $e(0)$ & $e(1)$ & $e(3)$ & $e(6)$ & $e(12)$ & Status",
                         rows, "\\tiny"))

# S8 full coefficient table of the quoted hazard model
cm = pd.read_csv(os.path.join(R, "w8", "coef_M2.csv"))
rows = [[esc(r.term), f(r.beta), f(r.se), f(r.hr), f(r.hr_lo95), f(r.hr_hi95)] for r in cm.itertuples()]
bl = pd.read_csv(os.path.join(R, "w8", "baseline_hazard.csv"))
bl = bl[bl.model == "M2"]
parts.append("\\section{Reporting hazard model}\n" + longtable(
    "All coefficients of the quoted model M2 (standard errors scaled by the Pearson dispersion).",
    "tab:s-coef", "@{}lrrrrr@{}", "Term & $\\beta$ & SE & HR & 2.5\\% & 97.5\\%", rows) + longtable(
    "Baseline hazard of M2 by delay level at the reference covariates.", "tab:s-baseline", "@{}lr@{}",
    "Delay level & Hazard", [[esc(r.dlev), f(r.hazard)] for r in bl.itertuples()]))
bh_ = pd.read_csv(os.path.join(R, "w8", "band_hr.csv"))
parts.append(longtable("Hazard ratio of each severity class against no injury by delay band (proportional-hazards check).",
                       "tab:s-band", "@{}llrrr@{}", "Class & Band & HR & 2.5\\% & 97.5\\%",
                       [[esc(r["class"]), esc(r.band), f(r.hr), f(r.lo95), f(r.hi95)] for _, r in bh_.iterrows()]))

# S8b observed against fitted hazards and the single-row fit (prereg W8 Section 10)
of = pd.read_csv(os.path.join(R, "w8", "obs_vs_fit_M2.csv"))
of["_d"] = of.dlev.astype(str).str.split("-").str[0].astype(int)
rows = []
for d, g in of.sort_values(["_d", "severity"]).groupby("_d", sort=True):
    cells = []
    for sev in (0, 1, 2, 3):
        x = g[g.severity == sev]
        cells += ([f(x.obs_hazard.iloc[0]), f(x.fit_hazard.iloc[0])] if len(x) else ["--", "--"])
    rows.append([esc(g.dlev.iloc[0])] + cells)
s2m = pd.read_csv(os.path.join(R, "w8", "coef_M2s.csv"))
rows2 = [[esc(r.term), f(r.beta), f(r.se), f(r.hr), f(r.hr_lo95), f(r.hr_hi95)] for r in s2m.itertuples()]
parts.append(longtable("Observed against fitted monthly reporting hazard of M2 by delay level and severity class "
                       "(Y0 no injury, Y1 crash or fire, Y2 injury, Y3 fatality).", "tab:s-obsfit",
                       "@{}lrrrrrrrr@{}", "Delay level & Y0 obs. & Y0 fit & Y1 obs. & Y1 fit & Y2 obs. & Y2 fit & Y3 obs. & Y3 fit",
                       rows)
             + longtable("All coefficients of M2 fitted on single-row complaints (M2s), standard errors scaled by "
                         "the Pearson dispersion.", "tab:s-coef-single", "@{}lrrrrr@{}",
                         "Term & $\\beta$ & SE & HR & 2.5\\% & 97.5\\%", rows2))

# S9 snapshot check
sc = pd.read_csv(os.path.join(R, "w11a", "scores.csv"))
sc = sc[(sc.A == "S2") & (sc.B == "S3") & (sc.variant == "main") & (sc.method == "nowcast")]
rows = [[esc(r.stream), esc(r.hgroup), str(int(r.n)), f(r.cov90, 3), f(r.inc_ratio, 2), f(r.scaled_mae, 3)]
        for r in sc.itertuples()]
parts.append("\\section{Check on a later snapshot}\n" + longtable(
    "Nowcasts at the paper's cutoff scored on complaints that arrived by the later snapshot.", "tab:s-snap",
    "@{}llrrrr@{}", "Stream & Horizons & $n$ & Cov.\\ 90 & Increment ratio & sMAE", rows))

# S10 linkage
ms = pd.read_csv(os.path.join(R, "w11b", "measures.csv"))
ms = ms[(ms.unit == "episode") & (ms.measure.isin(["followed", "preceded"])) & (ms.arm == "N")]
rows = [[esc(r.input), esc(r.chart), esc(r.event_set), esc(r.measure), str(int(r.hits)) if not pd.isna(r.hits) else "--",
         str(int(r.denominator)) if not pd.isna(r.denominator) else "--", f(r.pooled_share), f(r.bench1_mean),
         f(r.bench1_q975)] for r in ms.itertuples()]
parts.append("\\section{Agreement with later regulatory action}\n" + longtable(
    "Corrected arm, every chart and event set: share of alarm episodes followed by, and of event episodes "
    "preceded by, the other within 24 months, against the circular-shift benchmark.", "tab:s-link",
    "@{}lllllrrrr@{}", "Input & Chart & Events & Measure & Hits & Of & Share & Bench.\\ mean & Bench.\\ 97.5", rows, "\\tiny"))

# S11 and S12 moved text
src = open(os.path.join(REV, "backups", "05_results_pre_stage2.tex"), encoding="utf-8").read()
i0 = src.index("Pricing drift is what produces those rates")
i1 = src.index("Table \\ref{tab:factors} prints the correction itself")
moved1 = src[i0:i1].strip()
reps1 = [
    ("small\nnegative bias of about 0.5 percent against a residual standard deviation of 0.6 percent, so",
     "small\nnegative residual of about 0.5 percent (a bias of $+0.5$ percent in the convention of Table~\\ref{tab:scoreboard} of the manuscript) against a residual standard deviation of 0.6 percent, so"),
    ("The unpriced version covered that cell only by being three times wider than its\nown dispersion warranted.",
     "The unpriced version covered that cell only because its mean half-width was about 2.3 times its own residual standard deviation."),
    ("land within 0.001 of one another", "land within 0.0011 of one another"),
    ("falls from 0.136 on the training origins to 0.076 on the held-out ones",
     "falls from 0.136 on the training origins to 0.075 on the held-out ones"),
]
for a, b in reps1:
    assert moved1.count(a) == 1, a[:60]
    moved1 = moved1.replace(a, b)
j0 = src.index("The two remaining case studies produce no alarm")
moved2 = src[j0:].strip()
reps2 = [("The decisive test recalibrates", "The third test recalibrates"),
         ("since no\nground truth for defect surges is available anywhere in this design,",
          "since no reference for the onset of defect surges is available in this design,"),
         ("and the honest summary of the three\ntests together is that", "and the three tests together show that"),
         ("across the 126\nmonitored months of that case", "across the 126\nmonitored months of the three cases")]
for a, b in reps2:
    assert moved2.count(a) == 1, a[:60]
    moved2 = moved2.replace(a, b)
moved2 = moved2.replace("maturity-matched", "own-delay")
parts.append("\\section{Interval construction}\nThis section gives further results on the interval "
             "construction of the Method.\n\n" + moved1)
parts.append("\\section{Comparison of the arms at the nominal threshold and at matched alarm volume}\n"
             "These paragraphs compare the monitoring arms at the nominal threshold of the two-consecutive-month "
             "rule and at matched alarm volume. The primary comparison, at a common false-alarm rate, is in "
             "Section~\\ref{sec:monitoring} and the Results of the manuscript.\n\n" + moved2)

# S12b details moved from the main text when it was shortened (cut_plan.md, Tiers 1 and 2)
pc = os.path.join(REV, "backups", "pre_cuts")
dsrc = open(os.path.join(pc, "03_data.tex"), encoding="utf-8").read()
k0 = dsrc.index("Retention into\nthat analysis set")
k1 = dsrc.index("The cost of the 36-month cap")
ret = dsrc[k0:k1].strip()
msrc = open(os.path.join(pc, "04_method.tex"), encoding="utf-8").read()
m0 = msrc.index("Every threshold is set so that")
m1 = msrc.index("Arms are compared by the share detected")
cal = msrc[m0:m1].strip()
for chk in ("78.7", "81.8", "84.5", "76.4"):
    assert chk in ret, chk
for chk in ("200 in-control", "factor of two", "2008-01", "20 realizations", "largest threshold"):
    assert chk in cal, chk
parts.append("\\section{Further details}\n\\paragraph{Retention by severity class (Data "
             "section).} The analysis set is the 1,267,531 consumer complaints of mature cohorts with delays "
             "of up to ten years. " + ret +"\n\n\\paragraph{Calibration and injection (Section~\\ref{sec:monitoring} of the "
             "manuscript).} " + cal)

# S13 pre-specification files
# As of 2026-11-26, the freeze log stays with the authors, so the table gives the dates only.
_fz_path = os.path.join(REV, "prereg", "FROZEN.csv")
fz = list(csv.DictReader(open(_fz_path, encoding="utf-8"))) if os.path.exists(_fz_path) else []
rows = [[esc(r.get("file", "")), esc(r.get("frozen_utc", "")[:16].replace("T", " "))] for r in fz]
parts.append("\\section{Pre-specification files}\nThe reconstruction check, the chain-ladder diagnostics, the "
             "Gamma-Poisson estimator, the Bayesian benchmark, the minimum cohort sizes, the hazard model, the "
             "channel variant, the monitoring experiment, the snapshot check and the linkage each have a "
             "pre-specification file, written before the analysis was evaluated, with dated amendments appended. The "
             "files are in the repository at \\url{https://github.com/pozapas/vehicle-complaint-nowcasting/tree/main/prereg}. The dates on which each file, and each later amendment, was frozen "
             "are listed below.\n" + longtable("Frozen pre-specification files.", "tab:s-prereg", "@{}lr@{}",
                                          "File & Frozen (UTC)", rows))
parts.append("\\section{Positioning evidence and the implementation function}\n"
             "The evidence behind Table~\\ref{tab:positioning} of the manuscript and the function of "
             "Appendix~\\ref{app:algo} are in the repository \\url{https://github.com/pozapas/vehicle-complaint-nowcasting}, at these locations.\n"
             "\\begin{itemize}\n"
             "\\item For every cell of Table~\\ref{tab:positioning}, the code, a verbatim quotation of at most 40 words "
             "from the study or the search terms that found nothing, and the location of the quotation in the study:\\\\\n"
             "\\url{https://github.com/pozapas/vehicle-complaint-nowcasting/blob/main/supplement/positioning_evidence.csv}\n"
             "\\item The same for the row of this study:\\\\\n"
             "\\url{https://github.com/pozapas/vehicle-complaint-nowcasting/blob/main/supplement/positioning_evidence_this_study.csv}\n"
             "\\item The coding rule for each element and the reasons for the choice of studies:\\\\\n"
             "\\url{https://github.com/pozapas/vehicle-complaint-nowcasting/blob/main/supplement/positioning_notes.md}\n"
             "\\item The function \\texttt{nowcast\\_count}, its data tables, its tests, and a README that explains "
             "how to call it:\\\\\n"
             "\\url{https://github.com/pozapas/vehicle-complaint-nowcasting/tree/main/supplement/nowcast_count}\n"
             "\\end{itemize}")

doc = r"""%% Generated by analysis/34_supplement.py. Do not edit.
\documentclass[10pt,a4paper]{article}
\usepackage[margin=2.2cm,headheight=14pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{booktabs,longtable,array,xcolor,graphicx}
\usepackage[font=small,labelfont=bf,labelsep=period,justification=raggedright,singlelinecheck=false,skip=5pt]{caption}
\usepackage{titlesec}
\titleformat{\section}{\normalfont\large\bfseries}{\thesection}{0.8em}{}
\titlespacing*{\section}{0pt}{3ex plus 1ex minus .3ex}{1.2ex plus .2ex}
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\itshape Supplementary material}
\fancyhead[R]{\small\itshape Reporting Delays in NHTSA Complaint Counts}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\thepage}{S\arabic{page}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.7ex plus 0.2ex}
\setlength{\LTcapwidth}{\textwidth}
\setlength{\LTleft}{0pt}
\setlength{\LTright}{\fill}
\setlength{\LTpre}{1ex}
\setlength{\LTpost}{1.5ex}
\setlength{\tabcolsep}{4.5pt}
\definecolor{linkblue}{RGB}{0,70,140}
\usepackage{xurl}
\usepackage[colorlinks,linkcolor=linkblue,urlcolor=linkblue,citecolor=linkblue]{hyperref}
\setcounter{tocdepth}{1}
\usepackage{tocloft}
\renewcommand{\cftsecfont}{\normalfont}
\renewcommand{\cftsecpagefont}{\normalfont}
\setlength{\cftsecnumwidth}{2.6em}
\renewcommand{\cftsecleader}{\cftdotfill{\cftdotsep}}
\setlength{\cftbeforesecskip}{3pt}
\renewcommand{\cfttoctitlefont}{\large\bfseries}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thesection}{S\arabic{section}}
\input{../manuscript/numbers}
\input{../response/msrefs}
\providecommand{\citep}[1]{}\providecommand{\citet}[1]{}
\begin{document}
\begin{center}
{\Large\bfseries Supplementary material}\par\medskip
{\large Correcting Reporting Delays in NHTSA Vehicle Complaint Counts:\\ Maturity Factors for Defect Surveillance}\par\medskip
{\normalsize Amir Rafe and Subasish Das}\par
\end{center}
\vspace{1ex}
This document gives the tables and details cited in the paper as Sections S1 to S17. Every table is
generated from the result files of the repository \url{https://github.com/pozapas/vehicle-complaint-nowcasting}
by the script \url{https://github.com/pozapas/vehicle-complaint-nowcasting/blob/main/analysis/34_supplement.py}.
{\hypersetup{linkcolor=black}\small\tableofcontents}
\clearpage
""" + "\n\n".join(parts) + "\n\\end{document}\n"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8", newline="\n").write(doc)

# Section numbers of this supplement, for the manuscript and the response (\input{supp_sections}).
SUPP_MACROS = {
    "Complaint-source codes": "SuppCodes", "Minimum cohort sizes": "SuppMinCohort",
    "Single-row maturity factors": "SuppSingleRow", "Channel-stratified factors": "SuppChannel",
    "Benchmark, all horizons": "SuppBench", "Paired comparison in the fatality stream": "SuppPaired",
    "Injection experiment, all cells": "SuppInject", "Quiet-month recalibration": "SuppQuiet",
    "Chain-ladder diagnostics at three origins": "SuppDiag", "Reporting hazard model": "SuppHazard",
    "Check on a later snapshot": "SuppSnapshot", "Agreement with later regulatory action": "SuppLinkage",
    "Interval construction": "SuppIntervals",
    "Comparison of the arms at the nominal threshold and at matched alarm volume": "SuppNominal",
    "Further details": "SuppFurther", "Pre-specification files": "SuppPrereg",
    "Positioning evidence and the implementation function": "SuppPositioning"}
titles = re.findall(r"\\section\{([^}]*)\}", doc)
assert len(titles) == len(set(titles)) and set(titles) == set(SUPP_MACROS), sorted(set(titles) ^ set(SUPP_MACROS))
lines = ["%% Generated by analysis/34_supplement.py: section numbers of the Supplementary material. Do not edit."]
for i, t in enumerate(titles, 1):
    lines.append("\\newcommand{\\%s}{S%d}" % (SUPP_MACROS[t], i))
open(os.path.join(REV, "manuscript", "supp_sections.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print("supplement written,", len(parts), "parts")
