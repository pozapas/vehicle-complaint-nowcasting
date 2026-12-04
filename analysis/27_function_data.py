"""W12: data files and reference values for the supplement function nowcast_count.

    python analysis/27_function_data.py

Writes supplement/nowcast_count/data/:
  factors.csv        stream, h, F_hat at the cutoff T = 2026-06 (W = 60), checked against
                     results/tables/undercount_curves.csv
  F_boot.npz         500 x 37 multinomial bootstrap maturity factors per stream (the live draws
                     saved by W11a for S2, the paper's snapshot)
  params.json        phi (arrival dispersion), kappa (drift scale per stream|h), stale (staleness
                     reading per stream and h), W7 minimum counts (governing rows), cutoff
  gp_prior.npz       Gamma-Poisson prior per stream at T: a, b (point) and a_b, b_b (500 bootstrap
                     values), from the 24 reference cohorts T - 35 to T - 12 (W5 Section 3)
  reference_values.json  values the test file must reproduce, computed here with the pipeline's own
                     functions (chainladder, 04_backtest, gp_estimator) with 200 x 500 draws
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
import gp_estimator as gp  # noqa: E402
from common import D_CAP, PARQUET, RESULTS_EXT, ROOT, T_CUTOFF, W_DEFAULT, p_to_str, write_json  # noqa: E402

W11A = os.path.join(RESULTS_EXT, "w11a")
OUT = os.path.join(ROOT, "supplement", "nowcast_count", "data")
QS = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
TILE = 200


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cl_draws(c, s, h, Fb, fit, rng):
    """Chain-ladder predictive draws as in the live nowcast (bootstrap x drift x NegBin)."""
    fb = np.tile(Fb[s][:, h], TILE)
    Nb = c / np.maximum(fb, 1e-12)
    sg = fit["kappa"].get(f"{s}|{h}", 0.0) * abs(fit["stale"][s][h])
    if sg > 0:
        Nb = Nb * np.exp(rng.normal(0.0, 1.0, Nb.size) * sg - 0.5 * sg ** 2)
    bt = load("04_backtest")
    return c + bt.negbin_draw(np.maximum(Nb - c, 0.0), fit["phi"][s], rng)


def main():
    os.makedirs(OUT, exist_ok=True)
    bt = load("04_backtest")
    fit = json.load(open(os.path.join(W11A, "live_fit_S2.json"), encoding="utf-8"))
    Fb = dict(np.load(os.path.join(W11A, "live_Fboot_S2.npz")))
    shutil.copyfile(os.path.join(W11A, "live_Fboot_S2.npz"), os.path.join(OUT, "F_boot.npz"))

    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    curves = pd.read_csv(os.path.join(ROOT, "results", "tables", "undercount_curves.csv"))
    rows, prior = [], {}
    for s in bt.STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=bt.T0, severity=sev, mask=msk)
        _, F = cl.fit_F(tri, T_CUTOFF, D_CAP, W_DEFAULT, t0=bt.T0)
        ref = curves[(curves.stream == s) & (curves.W == W_DEFAULT)].sort_values("d")["F"].to_numpy()
        assert np.allclose(ref, F[: len(ref)], rtol=0, atol=1e-12), f"factor table differs for {s}"
        rows += [{"stream": s, "h": h, "F_hat": float(F[h])} for h in range(D_CAP + 1)]
        C = np.cumsum(tri, axis=1)
        tr = np.arange(T_CUTOFF - 35, T_CUTOFF - 12 + 1)
        hr = T_CUTOFF - tr
        cref = C[tr - bt.T0, hr]
        hp = gp.hyperparams(cref, F[hr])
        hb = gp.hyperparams(np.broadcast_to(cref, (Fb[s].shape[0], len(tr))), Fb[s][:, hr])
        prior[s] = {"a": float(hp["a"]), "b": float(hp["b"]), "a_b": hb["a"], "b_b": hb["b"],
                    "c_ref": cref.astype(float), "h_ref": hr}
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "factors.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "gp_prior.npz"),
                        **{f"{s}_{k}": np.asarray(v) for s, d in prior.items() for k, v in d.items()})

    th = pd.read_csv(os.path.join(RESULTS_EXT, "w7", "thresholds.csv"))
    th = th[th["governing"] == True]  # noqa: E712
    # W7 governing thresholds; "below 1" means no minimum at that horizon (stored as 0)
    min_counts = {f"{r.curve}|{int(r.h)}": (0 if str(r.mu_CL).startswith("below") else int(r.mu_CL))
                  for r in th.itertuples()}
    write_json(os.path.join(OUT, "params.json"), {
        "cutoff": p_to_str(T_CUTOFF), "window_months": W_DEFAULT, "max_delay": D_CAP,
        "phi": fit["phi"], "phi_poisson_sentinel": gp.PHI_POISSON, "kappa": fit["kappa"],
        "stale": fit["stale"], "min_count_chain_ladder": min_counts,
        "streams": list(bt.STREAMS)})

    # reference values for the tests
    F_tab = pd.DataFrame(rows).set_index(["stream", "h"])["F_hat"]
    rng = np.random.default_rng(20261124)
    cases = [("severe", 41, 0), ("severe", 70, 2), ("Y3", 0, 0), ("Y3", 3, 1), ("all", 5000, 0)]
    refs = []
    for s, c, h in cases:
        F = float(F_tab[(s, h)])
        d_cl = cl_draws(float(c), s, h, Fb, fit, rng)
        sg = fit["kappa"].get(f"{s}|{h}", 0.0) * abs(fit["stale"][s][h])
        p = prior[s]
        d_gp = gp.predictive_draws(float(c), np.tile(Fb[s][:, h], TILE), np.tile(p["a_b"], TILE),
                                   np.tile(p["b_b"], TILE), sg, fit["phi"][s], rng)
        refs.append({"stream": s, "partial_count": c, "h": h, "F_hat": F,
                     "cl_point": c / F, "cl_quantiles": dict(zip(map(str, QS), np.percentile(d_cl, QS).tolist())),
                     "gp_point": float(gp.point(c, F, p["a"], p["b"])),
                     "gp_quantiles": dict(zip(map(str, QS), np.percentile(d_gp, QS).tolist())),
                     "draws": int(d_cl.size)})
    write_json(os.path.join(OUT, "reference_values.json"), {"cases": refs, "quantile_levels": list(QS)})
    for r in refs:
        print(r["stream"], r["partial_count"], r["h"], round(r["F_hat"], 3), round(r["cl_point"], 2),
              [round(r["cl_quantiles"][k], 1) for k in ("5", "50", "95")], round(r["gp_point"], 2),
              [round(r["gp_quantiles"][k], 1) for k in ("5", "50", "95")])


if __name__ == "__main__":
    main()
