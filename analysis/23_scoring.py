"""W6 scoring (prereg/W6_bayes.md Sections 5, 8, 9, 13 and Deviation 1).

    python analysis/23_scoring.py

Scores naive, one-step, chain ladder, Gamma-Poisson (W5) and the Bayesian nowcast (NobBS model,
route A2) on identical cells: the 30 evaluation origins 2021-01 to 2023-06, cohorts T* - 24 to T*,
six streams. The exclusion unit is the (origin, stream) Bayesian fit; excluded fits are removed for
every method in this comparison only. A stream enters the table and the W12 rule only if at least
27 of its 30 attempted origins converged.

Outputs (results/extended/w6/): w6_cells.csv, w6_scores_by_h.csv, w6_pooled.csv, w6_wis_decomposition.csv,
w6_rule.csv, w6_audit.json.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring as sc  # noqa: E402
from common import RESULTS_EXT, p_to_str, str_to_p, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

W6 = os.path.join(RESULTS_EXT, "w6")
W5 = os.path.join(RESULTS_EXT, "w5")
STREAMS = ("Y3", "Y1", "Y2", "severe", "Y0", "all")
EV_FIRST, EV_LAST = str_to_p("2021-01"), str_to_p("2023-06")
H_MAIN = (0, 1, 12)
FLOOR = 27
KEY = ["Tstar", "stream", "h"]


def decomposition(g, y="realized"):
    """WIS = dispersion + underprediction + overprediction (natural scale), mean over cells."""
    yy = g[y].to_numpy(float)
    m = g["q50"].to_numpy(float)
    k = len(sc.INTERVALS) + 0.5
    disp = np.zeros_like(yy)
    under = 0.5 * np.maximum(yy - m, 0)
    over = 0.5 * np.maximum(m - yy, 0)
    for alpha, lo, hi in sc.INTERVALS:
        l, u = g[lo].to_numpy(float), g[hi].to_numpy(float)
        disp += (alpha / 2) * (u - l)
        under += np.maximum(yy - u, 0)
        over += np.maximum(l - yy, 0)
    return {"dispersion": disp.mean() / k, "underprediction": under.mean() / k,
            "overprediction": over.mean() / k}


def main():
    meta = require_frozen("W6_bayes.md")
    require_frozen("W5_eb.md")

    # ---- chain ladder, naive, one-step (Step 4 rerun with the nine-quantile grid)
    cl = pd.read_csv(os.path.join(W6, "backtest_obs_grid.csv"))
    cl = cl[(cl.Tstar >= EV_FIRST) & (cl.Tstar <= EV_LAST) & (cl.h <= 24)].copy()
    assert cl.groupby("stream").size().eq(30 * 25).all(), "CL cell count"

    # ---- Gamma-Poisson (W5 primary variant)
    gp = pd.read_csv(os.path.join(W5, "gp_backtest.csv"))
    gp = gp[(gp.variant == "primary") & (gp.Tstar >= EV_FIRST) & (gp.Tstar <= EV_LAST) & (gp.h <= 24)]

    # ---- Bayesian nowcast
    by = pd.read_csv(os.path.join(W6, "bayes_fits.csv"))
    by["Tstar"] = by["origin"].astype(str).map(str_to_p)
    assert (by["h"] == 97 - by["t"]).all(), "window index and horizon disagree"
    diag = pd.read_csv(os.path.join(W6, "bayes_diagnostics.csv"))
    ev = diag[diag.phase == "evaluation"].copy()
    ev["Tstar"] = ev["origin"].astype(str).map(str_to_p)
    assert len(ev) == 180 and ev.groupby("stream").size().eq(30).all(), "fits attempted"
    # excluded flag in the fits file must agree with the final convergence flag
    exc_fits = by.groupby(["Tstar", "stream"])["excluded"].first().reset_index()
    chk = exc_fits.merge(ev[["Tstar", "stream", "converged"]], on=["Tstar", "stream"])
    assert len(chk) == 180 and (chk["excluded"] == ~chk["converged"].astype(bool)).all(), "flags disagree"

    conv = ev.groupby("stream")["converged"].sum().astype(int)
    completed = {s: bool(conv[s] >= FLOOR) for s in STREAMS}
    excluded_fits = ev.loc[~ev["converged"].astype(bool), ["Tstar", "stream"]]

    # ---- one table of identical cells
    q = list(sc.GRID_COLS)
    base = cl[KEY + ["cohort_p", "C_obs", "N_1s", "N_hat", "realized"] + q].rename(
        columns={c: f"cl_{c}" for c in q})
    g2 = gp[KEY + ["point", "realized"] + q].rename(
        columns={**{c: f"gp_{c}" for c in q}, "point": "gp_point", "realized": "gp_realized"})
    b2 = by[KEY + ["point", "excluded"] + q].rename(
        columns={**{c: f"by_{c}" for c in q}, "point": "by_point"})
    cells = base.merge(g2, on=KEY, how="left", validate="one_to_one").merge(
        b2, on=KEY, how="left", validate="one_to_one")
    assert cells["gp_point"].notna().all() and cells["by_point"].notna().all(), "missing cells"
    assert np.array_equal(cells["realized"].to_numpy(), cells["gp_realized"].to_numpy()), "realized differs"
    assert (cells["by_point"] == cells["by_q50"]).all(), "Bayesian point is not the median"
    # invariant: every draw of sum.n[t] is the observed count plus non-negative imputations
    n_below = int((cells["by_q025"] < cells["C_obs"] - 1e-9).sum())
    assert n_below == 0, f"Bayesian lower quantile below the observed count in {n_below} cells"
    cells["excluded"] = cells["excluded"].astype(bool)
    cells.drop(columns="gp_realized").to_csv(os.path.join(W6, "w6_cells.csv"), index=False)

    def frame(sub, method):
        if method in ("naive", "onestep"):
            col = "C_obs" if method == "naive" else "N_1s"
            return pd.DataFrame({"Tstar": sub.Tstar, "stream": sub.stream, "h": sub.h,
                                 "point": sub[col], "realized": sub.realized})
        p = {"chain_ladder": "cl", "gamma_poisson": "gp", "bayes": "by"}[method]
        pt = {"cl": "N_hat", "gp": "gp_point", "by": "by_point"}[p]
        out = pd.DataFrame({"Tstar": sub.Tstar, "stream": sub.stream, "h": sub.h,
                            "point": sub[pt], "realized": sub.realized})
        for c in q:
            out[c] = sub[f"{p}_{c}"].to_numpy()
        return out

    methods = ("naive", "onestep", "chain_ladder", "gamma_poisson", "bayes")
    kept = cells[~cells["excluded"]]

    # ---- scores by stream and h (all h, main table uses H_MAIN)
    rows = []
    for s in STREAMS:
        ks = kept[kept.stream == s]
        cl_wis_h = {h: sc.wis(frame(g, "chain_ladder")).mean() for h, g in ks.groupby("h")}
        cl_wis_log_h = {h: sc.wis(frame(g, "chain_ladder"), log=True).mean() for h, g in ks.groupby("h")}
        for m in methods:
            for h, g in ks.groupby("h"):
                r = {"stream": s, "h": int(h), "method": m, **sc.score_cells(frame(g, m))}
                if "wis" in r:
                    r["rel_wis"] = r["wis"] / cl_wis_h[h]
                    r["rel_wis_log"] = r["wis_log"] / cl_wis_log_h[h]
                else:
                    r["rel_wis"] = r["wis_point_limit"] / cl_wis_h[h]  # point-forecast limit of WIS
                rows.append(r)
    by_h = pd.DataFrame(rows)
    by_h["completed"] = by_h["stream"].map(completed)
    by_h.to_csv(os.path.join(W6, "w6_scores_by_h.csv"), index=False)

    # ---- pooled over h = 0..24, per-origin counts, decomposition
    pooled, decomp = [], []
    for s in STREAMS:
        ks = kept[kept.stream == s]
        fcl = frame(ks, "chain_ladder")
        w_cl, w_cl_log = sc.wis(fcl), sc.wis(fcl, log=True)
        for m in methods:
            f = frame(ks, m)
            r = {"stream": s, "method": m, "n_cells": len(f), "n_origins": f.Tstar.nunique()}
            if m in ("naive", "onestep"):
                r["rel_wis"] = np.abs(f.point - f.realized).mean() / w_cl.mean()
            else:
                w, wl = sc.wis(f), sc.wis(f, log=True)
                r["wis"] = w.mean()
                r["rel_wis"] = w.mean() / w_cl.mean()
                r["rel_wis_log"] = wl.mean() / w_cl_log.mean()
                per = pd.DataFrame({"T": f.Tstar.to_numpy(), "w": w, "c": w_cl}).groupby("T").sum()
                r["origins_rel_wis_below_1"] = int((per.w / per.c < 1).sum())
                decomp.append({"stream": s, "method": m, **decomposition(f)})
            pooled.append(r)
    pooled = pd.DataFrame(pooled)
    pooled["completed"] = pooled["stream"].map(completed)
    pooled.to_csv(os.path.join(W6, "w6_pooled.csv"), index=False)
    pd.DataFrame(decomp).to_csv(os.path.join(W6, "w6_wis_decomposition.csv"), index=False)

    # ---- W12 rule (Section 9, Section 13 items 6 and 7)
    gp_w5 = pd.read_csv(os.path.join(W5, "gp_scores.csv"))
    rule = []
    for s in STREAMS:
        row = {"stream": s, "converged": int(conv[s]), "completed": completed[s]}
        ks = kept[kept.stream == s]
        excl = cells[(cells.stream == s) & cells.excluded]
        row["cl_wis_excluded_cells"] = float(sc.wis(frame(excl, "chain_ladder")).mean()) if len(excl) else np.nan
        row["n_cells"] = len(ks)
        if not completed[s]:
            row["recommendation"] = "not completed"
            rule.append(row)
            continue
        p = pooled[pooled.stream == s].set_index("method")
        row["rel_wis_bayes"] = float(p.loc["bayes", "rel_wis"])
        row["rel_wis_gp_w6cells"] = float(p.loc["gamma_poisson", "rel_wis"])
        row["origins_bayes_below_1"] = int(p.loc["bayes", "origins_rel_wis_below_1"])
        guard = True
        for h in (0, 1):
            e = by_h[(by_h.stream == s) & (by_h.h == h)].set_index("method")["scaled_error"].abs()
            row[f"abs_se_h{h}_bayes"] = float(e["bayes"])
            row[f"abs_se_h{h}_cl"] = float(e["chain_ladder"])
            guard &= bool(e["bayes"] <= e["chain_ladder"] + 0.01)
        row["bayes_guard"] = guard
        row["bayes_qualifies"] = bool(row["rel_wis_bayes"] < 0.95 and guard)
        # GP qualification: W5 Section 9 on W5's own cells (all 30 origins, h = 0..24).
        g5 = gp_w5[(gp_w5.stream == s) & gp_w5.method.isin(["chain_ladder", "gp_primary"])]
        g5 = g5.set_index(["h", "method"])
        assert g5.loc[("h0-24", "gp_primary"), "n"] == 750, "W5 pooled cells"
        rel5 = g5.loc[("h0-24", "gp_primary"), "wis"] / g5.loc[("h0-24", "chain_ladder"), "wis"]
        mae_ok = all(round(g5.loc[(h, "gp_primary"), "scaled_mae"], 3) <= round(g5.loc[(h, "chain_ladder"), "scaled_mae"], 3)
                     for h in ("0", "1"))
        row["rel_wis_gp_w5"] = float(rel5)
        row["gp_qualifies_w5"] = bool(rel5 < 0.95 and mae_ok)
        wb, wg = float(p.loc["bayes", "wis"]), float(p.loc["gamma_poisson", "wis"])
        if row["bayes_qualifies"] and row["gp_qualifies_w5"]:
            if round(wg, 3) <= round(wb, 3):
                row["recommendation"] = "gamma_poisson (lower or tied pooled WIS on W6 cells)"
            else:
                row["recommendation"] = "bayes (lower pooled WIS on W6 cells)"
        elif row["bayes_qualifies"]:
            row["recommendation"] = "bayes"
        elif row["gp_qualifies_w5"]:
            row["recommendation"] = "gamma_poisson (W5); Bayesian does not qualify"
        else:
            row["recommendation"] = "chain_ladder"
        rule.append(row)
    rule = pd.DataFrame(rule)
    rule.to_csv(os.path.join(W6, "w6_rule.csv"), index=False)

    # ---- run time and Deviation 1 reporting
    ev["beta_exceeds"] = (ev["beta_max_rhat"] > 1.05) | (ev["beta_min_ess"] < 400)
    audit = {
        "prereg": meta,
        "fits_attempted": int(len(ev)),
        "fits_excluded": int((~ev["converged"].astype(bool)).sum()),
        "excluded_fits": [{"origin": p_to_str(int(r.Tstar)), "stream": r.stream} for r in excluded_fits.itertuples()],
        "converged_by_stream": {s: int(conv[s]) for s in STREAMS},
        "completed": completed,
        "reruns_x4": int((ev["mult"] > 1).sum()),
        "share_fits_beta_exceeds_section7": float(ev["beta_exceeds"].mean()),
        "share_fits_beta_exceeds_by_stream": ev.groupby("stream")["beta_exceeds"].mean().round(4).to_dict(),
        "seconds_median_by_stream": ev.groupby("stream")["secs"].median().round(1).to_dict(),
        "seconds_summed_over_fits": float(ev["secs"].sum()),
        "cells_per_stream": kept.groupby("stream").size().to_dict(),
    }
    write_json(os.path.join(W6, "w6_audit.json"), audit)

    pd.set_option("display.width", 200)
    main_tab = by_h[by_h.h.isin(H_MAIN)][["stream", "h", "method", "n", "rel_wis", "scaled_mae",
                                         "scaled_error", "cov90"]]
    print(main_tab.round(3).to_string(index=False))
    print(pooled.round(3).to_string(index=False))
    print(rule.round(3).to_string(index=False))
    print({k: v for k, v in audit.items() if k != "prereg"})


if __name__ == "__main__":
    main()
