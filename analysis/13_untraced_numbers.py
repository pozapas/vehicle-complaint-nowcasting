"""Regenerate the printed numbers that had no producing script.

    python analysis/13_untraced_numbers.py

Every number printed in the Results that no script wrote to a file is
computed here, from the processed table, the saved backtest outputs, and (for the
"unpriced" interval of the Results) a rerun of the Step 4 backtest with
the drift component switched off. Output: results/extended/untraced_numbers.json, with
each number keyed by a short name, the value, and the sentence it supports.

Reads (never writes): Data/processed/complaints_nowcast.parquet,
results/audits/backtest_obs.csv, results/audits/backtest_audit.json,
results/audits/pre_onestep/backtest_audit.json.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
from common import (AUDIT_DIR, COVERAGE_FIRST, D_CAP, HORIZONS, PARQUET,  # noqa: E402
                    PHI_FIT_LAST, RESULTS_EXT, SEED, T_CUTOFF, write_json)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


da = load("02_delay_analysis")
bt = load("04_backtest")
STREAMS = bt.STREAMS
OUT = {}


def put(key, value, sentence):
    OUT[key] = {"value": value, "supports": sentence}


def single_row_check(df):
    m = da.mature_set(df, day_level=True)
    put("single_row_n_all_mature_day", int(len(m)), "base n of the day-level mature set")
    for sev in (0, 3):
        g = m[m.severity == sev]
        put(f"share_multirow_Y{sev}", float((g.n_rows > 1).mean()),
            "35 percent of fatality complaints span more than one row against 25 percent of no-injury")
    s = m[m.n_rows == 1]
    y3, y0 = float(np.median(s.loc[s.severity == 3, "delay_days"])), float(
        np.median(s.loc[s.severity == 0, "delay_days"]))
    put("single_row_n", int(len(s)), "single-row complaints in the day-level mature set")
    put("single_row_median_Y3_days", y3, "The fatality median falls to 79 days")
    put("single_row_median_Y0_days", y0, "and the no-injury median to 20")
    put("single_row_ratio", y3 / y0, "so the ratio falls to 3.95")
    for sev in (1, 2):
        put(f"single_row_median_Y{sev}_days", float(np.median(s.loc[s.severity == sev, "delay_days"])),
            "ordering and non-monotone pattern unchanged")
    full3 = float(np.median(m.loc[m.severity == 3, "delay_days"]))
    full0 = float(np.median(m.loc[m.severity == 0, "delay_days"]))
    put("full_ratio", full3 / full0, "about five times the no-injury median")
    put("share_of_gap_from_multirow", (full3 / full0 - y3 / y0) / (full3 / full0 - 1.0),
        "the multi-row rule accounts for about a fifth of the gap (ratio scale, gap = ratio - 1)")


def h0_and_cohort_checks():
    obs = pd.read_csv(os.path.join(AUDIT_DIR, "backtest_obs.csv"))
    ev = obs[obs.Tstar >= COVERAGE_FIRST]
    h0 = ev[(ev.h == 0) & (ev.realized > 0)]
    for s, g in h0.groupby("stream"):
        rel = (g.N_hat - g.realized) / g.realized
        naive = (g.C_obs - g.realized) / g.realized
        put(f"h0_bias_{s}", float(rel.mean()), "h = 0 relative bias on held-out origins")
        put(f"h0_mape_{s}", float(rel.abs().mean()), "h = 0 mean absolute error")
        # coverage is scored on every cell, as in pooled_coverage() of Step 4; bias and
        # error need a positive realized total and use the filtered cells
        gall = ev[(ev.h == 0) & (ev.stream == s)]
        put(f"h0_cov90_{s}", float(gall.cov90.mean()), "h = 0 90 percent coverage")
        put(f"h0_naive_bias_{s}", float(naive.mean()), "naive count understates at h = 0")
        put(f"h0_n_{s}", int(len(g)), "cells behind the h = 0 rates")
    y3 = ev[(ev.h == 0) & (ev.stream == "Y3")]
    put("h0_Y3_zero_count_share", float((y3.C_obs == 0).mean()),
        "share of held-out fatality cohort-origins with a zero current count")
    # pooled coverage with h = 0 added to the five horizons
    pool = ev[ev.h.isin((0,) + tuple(HORIZONS))]
    for s, g in pool.groupby("stream"):
        put(f"cov90_with_h0_{s}", float(g.cov90.mean()), "Adding h = 0 leaves ... at 93, 89, 99, 97 and 93")
    # never-seen cohorts
    ns = ev[(ev.cohort_p >= COVERAGE_FIRST) & ev.h.isin(HORIZONS)]
    put("never_seen_n_cohorts", int(ns.cohort_p.nunique()), "the 29 cohorts that were never seen")
    put("eval_n_cohorts", int(ev.cohort_p.nunique()), "53 cohorts scored in the evaluation window")
    for s, g in ns.groupby("stream"):
        put(f"never_seen_cov90_{s}", float(g.cov90.mean()), "coverage of 98, 88, 99, 89, 98 and 96 percent")
    # drift scale for the no-injury stream at one month, train vs held-out origins
    aud = json.load(open(os.path.join(AUDIT_DIR, "backtest_audit.json"), encoding="utf-8"))
    kap = aud["variants"][aud["primary_bootstrap"]]["kappa_drift"]
    for s in ("Y0", "all"):
        g = obs[(obs.stream == s) & (obs.h == 1)]
        k = kap[f"{s}|1"]
        put(f"drift_scale_{s}_h1_train", float(k * g[g.Tstar <= PHI_FIT_LAST].stale.abs().mean()),
            "the fitted drift scale for that stream falls from 0.136 on the training origins")
        put(f"drift_scale_{s}_h1_eval", float(k * g[g.Tstar >= COVERAGE_FIRST].stale.abs().mean()),
            "to 0.076 on the held-out ones")
    # residuals of the point nowcast, no-injury stream
    for h in (1, 24):
        g = obs[(obs.stream == "Y0") & (obs.h == h) & (obs.realized > 0)]
        rel = (g.realized - g.N_hat) / g.N_hat
        tr, he = rel[g.Tstar <= PHI_FIT_LAST], rel[g.Tstar >= COVERAGE_FIRST]
        put(f"resid_Y0_h{h}_train_mean", float(tr.mean()), "residual mean on training origins")
        put(f"resid_Y0_h{h}_train_sd", float(tr.std(ddof=1)), "residual standard deviation on training origins")
        put(f"resid_Y0_h{h}_eval_mean", float(he.mean()), "residual mean on held-out origins")
        put(f"resid_Y0_h{h}_eval_sd", float(he.std(ddof=1)), "residual standard deviation on held-out origins")
        bias = (g.N_hat - g.realized) / g.realized
        put(f"bias_Y0_h{h}_eval", float(bias[g.Tstar >= COVERAGE_FIRST].mean()),
            "point nowcast bias at this horizon on held-out origins")


def other_untraced(df):
    """Numbers found by the numeral audit (submitted_numbers.csv) with no producing script."""
    put("complaints_received_2025", int(((df["report_p"] // 12) == 2025).sum()),
        "74,370 of them in 2025 (Introduction)")
    md = da.mature_set(df, day_level=True)
    base = df[df["valid_delay"] & (df["cohort_p"] >= 1995 * 12)
              & (df["cohort_p"] <= da.MATURE_MAX) & df["consumer"]]
    put("ten_year_cap_retained_share", float(len(md) / len(base)),
        "which retains 99.7 percent of the mature set (Data)")
    z = pd.read_csv(os.path.join(os.path.dirname(AUDIT_DIR), "tables", "case_z_traces.csv"))
    d = z["z_nowcast"] - z["z_naive_matched"]
    put("case_months_total", int(len(z)), "the 126 monitored months (three cases pooled)")
    put("case_mean_z_diff_nowcast_minus_matched", float(d.mean()),
        "the scores still differ by a mean of only 0.001")
    m = pd.read_csv(os.path.join(AUDIT_DIR, "backtest_metrics.csv"))
    e = m[m["origin_set"].astype(str).str.startswith("evaluation")]
    p = e[e["h"] <= 12].pivot_table(index=["stream", "h"], columns="method", values=["rel_bias", "mape"])
    margin = (p["rel_bias"]["onestep"].abs() - p["rel_bias"]["nowcast"].abs()) * 100
    put("onestep_minus_cl_absbias_margin_min", float(margin.min()), "That margin runs from 0.6")
    put("onestep_minus_cl_absbias_margin_max", float(margin.max()), "to 9.5 percentage points")
    put("onestep_minus_cl_cells", int(len(margin)), "all 24 stream-by-horizon cells")
    put("cl_smaller_absbias_all_cells", bool((margin > 0).all()), "smaller absolute bias in all 24 cells")
    mm = (p["mape"]["onestep"] - p["mape"]["nowcast"])
    put("cl_lower_mape_all_cells", bool((mm > 0).all()), "lower MAPE in every one")


def unpriced_rerun():
    """Step 4 with the drift component off and the uncentred dispersion fit."""
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    tris = {}
    for s in STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tris[s] = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=bt.T0, severity=sev, mask=msk)
    res = {}
    for method in ("multinomial", "cohort"):
        rng = np.random.default_rng(SEED)
        obs, draws = bt.run_origins(tris, rng, bt.BOOT_METHODS[method])
        phi, _ = bt.fit_uncertainty(obs, draws)
        sim = bt.simulate(obs, draws, phi, {}, rng)
        ev = sim[sim.Tstar >= COVERAGE_FIRST]
        pooled = bt.pooled_coverage(ev)
        res[method] = {
            "phi": phi,
            "pooled_cov90": {k: v["cov90"] for k, v in pooled.items()},
            "mean_abs_pooled_cov90_error": float(np.mean(
                [abs(v["cov90"] - 0.90) for k, v in pooled.items() if k != "__overall__"])),
        }
        g = sim[(sim.stream == "Y0") & (sim.h == 24) & (sim.Tstar >= COVERAGE_FIRST)]
        res[method]["Y0_h24_mean_halfwidth90_rel"] = float(((g.hi90 - g.lo90) / 2 / g.N_hat).mean())
    old = json.load(open(os.path.join(AUDIT_DIR, "pre_onestep", "backtest_audit.json"), encoding="utf-8"))
    for method in res:
        ov = old["variants"][method]
        res[method]["saved_pre_drift_run"] = {
            "pooled_cov90": {k: v["cov90"] for k, v in ov["pooled_coverage_by_stream"].items()},
            "mean_abs_pooled_cov90_error": ov["mean_abs_pooled_cov90_error"]}
    put("unpriced_rerun", res, "Without the third component the same intervals cover 99, 92, 97, 91, 99 "
        "and 98; 0.060 rather than 0.040; 0.060 against 0.059; within 0.001 on pooled coverage")


def main():
    t = time.time()
    df = pd.read_parquet(PARQUET)
    single_row_check(df)
    h0_and_cohort_checks()
    other_untraced(df)
    unpriced_rerun()
    OUT["_meta"] = {"script": "analysis/13_untraced_numbers.py", "seconds": round(time.time() - t, 1)}
    os.makedirs(RESULTS_EXT, exist_ok=True)
    write_json(os.path.join(RESULTS_EXT, "untraced_numbers.json"), OUT)
    for k, v in OUT.items():
        if k != "unpriced_rerun" and k != "_meta":
            val = v["value"]
            print(f"{k:<34} {val:.4f}" if isinstance(val, float) else f"{k:<34} {val}")
    print(json.dumps(OUT["unpriced_rerun"]["value"], indent=1, default=float))


if __name__ == "__main__":
    main()
