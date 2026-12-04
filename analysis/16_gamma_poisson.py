"""W5: Gamma-Poisson backtest beside the chain ladder on identical cells.

    python analysis/16_gamma_poisson.py

Implements prereg/W5_eb.md (frozen, with Amendment 1). Requires results/extended/w5/sim_checks_amended.json
(written by analysis/tests/w5_verdict.py) with every check
passed (Section 10) and the W6 Step 4 rerun outputs (results/extended/w6/). Outputs to results/extended/w5/:
gp_backtest.csv (one row per origin, stream, cohort, variant), gp_scores.csv, gp_audit.json.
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
import gp_estimator as gp  # noqa: E402
import scoring  # noqa: E402
from common import (COVERAGE_FIRST, D_CAP, PARQUET, PHI_FIT_LAST, RESULTS_EXT, T_CUTOFF,  # noqa: E402
                    W_DEFAULT, write_json)
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w5")
W6 = os.path.join(RESULTS_EXT, "w6")
GRID = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
VARIANTS = ("primary", "kappa0", "kappa_gp", "K12", "seasonal")
MIN_DRIFT_OBS = 8


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference(Ts, t, K):
    lo, hi = Ts - 35, Ts - 12
    if K == 12:
        lo = Ts - 23
    ref = [u for u in range(lo, hi + 1) if u != t]
    return np.array(ref)


def seasonal_ratio(C, Ts, t, t0):
    window = np.arange(Ts - 95, Ts - 36 + 1)
    if window[0] < t0:
        return 1.0
    full = C[window - t0, D_CAP]
    same = full[(window % 12) == (t % 12)]
    if full.mean() <= 0 or same.size == 0 or same.mean() <= 0:
        return 1.0
    return float(same.mean() / full.mean())


def run_variant(variant, ctx, kappa_use, rngs):
    rows = []
    for (Ts, s), tri in ctx["tris_c"].items():
        C = np.cumsum(tri, axis=1)
        F = ctx["F_hat"][(Ts, s)]
        Fb = ctx["F_boot"][f"{Ts}_{s}"]
        for t in range(Ts - 24, Ts + 1):
            h = Ts - t
            c = float(C[t - ctx["t0"], h])
            K = 12 if variant == "K12" else 24
            tr = reference(Ts, t, K)
            hr = Ts - tr
            cref = C[tr - ctx["t0"], hr]
            hp = gp.hyperparams(cref, F[hr])
            a, b = float(hp["a"]), float(hp["b"])
            hb = gp.hyperparams(np.broadcast_to(cref, (Fb.shape[0], len(tr))), Fb[:, hr])
            a_b, b_b = hb["a"], hb["b"]
            if variant == "seasonal":
                r = seasonal_ratio(C, Ts, t, ctx["t0"])
                # a seasonal prior mean m * r with the same coefficient of variation: a fixed, b / r
                b, b_b = b / r, b_b / r
            stale = ctx["stale"].get((Ts, s, t), 0.0)
            sigma = kappa_use.get(f"{s}|{h}", 0.0) * abs(stale)
            draws = gp.predictive_draws(c, Fb[:, h], a_b, b_b, sigma, ctx["phi"][s], rngs[s])
            q = np.percentile(draws, GRID)
            rows.append({"variant": variant, "Tstar": Ts, "stream": s, "cohort_p": t, "h": h,
                         "C_obs": c, "F_hat": float(F[h]), "a": a, "b": b,
                         "p_zero_mass": float(((b + F[h]) / (b + 1)) ** a),
                         "at_lower": bool(hp["at_lower"]), "at_upper": bool(hp["at_upper"]),
                         "m_floored": bool(hp["m_floored"]),
                         "point": float(gp.point(c, F[h], a, b)), "draw_var": float(draws.var()),
                         "stale": stale, **dict(zip(scoring.GRID_COLS, q))})
    return pd.DataFrame(rows)


def refit_kappa(df_k0, realized, stale):
    """Excess-moment drift scale for the GP on training origins (W5 Section 4 sensitivity)."""
    tr = df_k0[df_k0["Tstar"] <= PHI_FIT_LAST].merge(realized, on=["Tstar", "stream", "cohort_p"])
    kap = {}
    for (s, h), g in tr.groupby(["stream", "h"]):
        g = g[g["point"] > 1e-9]
        if len(g) < MIN_DRIFT_OBS:
            kap[f"{s}|{h}"] = 0.0
            continue
        m2 = float(np.mean(((g["realized"] - g["point"]) / g["point"]) ** 2))
        v = float(np.mean(g["draw_var"] / g["point"] ** 2))
        st = float(np.mean(g["stale"] ** 2))
        kap[f"{s}|{h}"] = float(np.sqrt(max(m2 - v, 0) / st)) if st > 1e-12 else 0.0
    return kap


def main():
    meta = require_frozen("W5_eb.md")
    # Amendment 1 of W5: check 2 is judged by the amended rule; the original verdicts stay in
    # sim_checks.json, the amended ones are in sim_checks_amended.json
    checks_path = os.path.join(OUT, "sim_checks_amended.json")
    if not os.path.exists(checks_path):
        raise SystemExit("W5 Section 10 checks have not been run")
    checks = json.load(open(checks_path, encoding="utf-8"))
    failed = [k for k, v in checks.items() if isinstance(v, dict) and v.get("pass") is False]
    if failed:
        raise SystemExit(f"W5 Section 10 checks failed: {failed}; a dated amendment is required")
    t_start = time.time()
    bt = load("04_backtest")
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    grid = pd.read_csv(os.path.join(W6, "backtest_obs_grid.csv"))
    aud = json.load(open(os.path.join(W6, "step4_rerun_audit.json"), encoding="utf-8"))
    F_boot = np.load(os.path.join(W6, "F_boot_multinomial.npz"))
    ctx = {"t0": bt.T0, "tris_c": {}, "F_hat": {}, "F_boot": F_boot, "phi": aud["phi"],
           "stale": {(r.Tstar, r.stream, r.cohort_p): r.stale for r in grid.itertuples()}}
    for s in bt.STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=bt.T0, severity=sev, mask=msk)
        for Ts in range(bt.BT_FIRST, bt.BT_LAST + 1):
            tc = cl.censor(tri, Ts, D_CAP, t0=bt.T0)
            ctx["tris_c"][(Ts, s)] = tc
            ctx["F_hat"][(Ts, s)] = cl.fit_F(tc, Ts, D_CAP, W_DEFAULT, t0=bt.T0)[1]

    def rngs():
        return {s: np.random.default_rng(np.random.SeedSequence([20261124, i]))
                for i, s in enumerate(bt.STREAMS)}
    realized = grid[["Tstar", "stream", "cohort_p", "realized"]]
    out = []
    for v in ("primary", "kappa0", "K12", "seasonal"):
        kap = {} if v == "kappa0" else aud["kappa"]
        out.append(run_variant(v, ctx, kap, rngs()))
        print(f"  {v} done ({time.time() - t_start:.0f} s)", flush=True)
    kap_gp = refit_kappa(out[1], realized, None)
    out.append(run_variant("kappa_gp", ctx, kap_gp, rngs()))
    res = pd.concat(out, ignore_index=True).merge(realized, on=["Tstar", "stream", "cohort_p"])
    res.to_csv(os.path.join(OUT, "gp_backtest.csv"), index=False)

    # scores on evaluation origins, identical cells for the chain ladder (W6 rerun grid)
    ev = res[res["Tstar"] >= COVERAGE_FIRST]
    cl_rows = grid[grid["Tstar"] >= COVERAGE_FIRST].rename(columns={"N_hat": "point"})
    tabs = []
    for name, d in [("chain_ladder", cl_rows)] + [(f"gp_{v}", ev[ev["variant"] == v]) for v in VARIANTS]:
        t1 = scoring.score_table(d[d["h"].isin(scoring.H_EVAL)])
        t2 = scoring.score_table(d.assign(pool="h0-24"), by=("stream", "pool"))
        tabs.append(pd.concat([t1, t2.rename(columns={"pool": "h"})]).assign(method=name))
    scores = pd.concat(tabs, ignore_index=True)
    scores.to_csv(os.path.join(OUT, "gp_scores.csv"), index=False)
    y3 = ev[(ev["variant"] == "primary") & (ev["stream"] == "Y3") & ev["h"].isin([0, 1])]
    audit = {"prereg": meta, "kappa_gp": kap_gp, "seconds": round(time.time() - t_start, 1),
             "bound_shares": res[res["variant"] == "primary"].groupby("stream")[["at_lower", "at_upper", "m_floored"]].mean().to_dict(),
             "zero_width_at_C0": res[(res["variant"] == "primary") & (res["C_obs"] == 0)].assign(
                 zw=lambda x: x["q05"] == x["q95"]).groupby(["stream", "h"])["zw"].mean().reset_index().to_dict("records"),
             "Y3_h01_hyper": y3[["Tstar", "h", "a", "b", "p_zero_mass"]].describe().to_dict()}
    write_json(os.path.join(OUT, "gp_audit.json"), audit)
    print(f"done in {audit['seconds']} s")


if __name__ == "__main__":
    main()
