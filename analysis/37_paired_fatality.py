"""W6c: paired comparison of the Gamma-Poisson estimator and the Bayesian benchmark
in the fatality stream (prereg/W6c_paired.md).

    python analysis/37_paired_fatality.py

Per-origin mean WIS over the 25 common cells of each kept origin; d = L_GP - L_Bayes; circular
moving-block bootstrap of mean(d) (primary b = 4; secondary b = 8), sign count, and the same on
the log scale. Outputs: results/extended/w6c/paired_fatality.json, results/extended/w6c/per_origin.csv.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring as sc  # noqa: E402
from common import RESULTS_EXT  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

W6 = os.path.join(RESULTS_EXT, "w6")
OUT = os.path.join(RESULTS_EXT, "w6c")
Q = sc.GRID_COLS
B_RESAMPLES = 10_000
SEED = 20261128


def frame(sub, p):
    out = pd.DataFrame({"Tstar": sub.Tstar.to_numpy(), "realized": sub.realized.to_numpy()})
    for c in Q:
        out[c] = sub[f"{p}_{c}"].to_numpy()
    return out


def block_bootstrap(d, b, rng):
    n = len(d)
    k = math.ceil(n / b)
    means = np.empty(B_RESAMPLES)
    for r in range(B_RESAMPLES):
        starts = rng.integers(0, n, size=k)
        idx = ((starts[:, None] + np.arange(b)[None, :]) % n).ravel()[:n]
        means[r] = d[idx].mean()
    m = d.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float(np.mean(np.abs(means - m) >= abs(m)))
    return {"block_length": b, "mean": float(m), "lo": float(lo), "hi": float(hi), "p": p,
            "contains_zero": bool(lo <= 0 <= hi)}


def main():
    meta = require_frozen("W6c_paired.md")
    cells = pd.read_csv(os.path.join(W6, "w6_cells.csv"))
    y = cells[(cells.stream == "Y3") & (~cells.excluded.astype(bool))].sort_values(["Tstar", "h"])
    assert y.Tstar.nunique() == 28 and (y.groupby("Tstar").size() == 25).all()

    per = {}
    for log in (False, True):
        tag = "log" if log else "natural"
        w_gp = sc.wis(frame(y, "gp"), log=log)
        w_by = sc.wis(frame(y, "by"), log=log)
        t = pd.DataFrame({"Tstar": y.Tstar.to_numpy(), "gp": w_gp, "by": w_by}).groupby("Tstar").mean()
        per[tag] = t.sort_index()

    pooled = pd.read_csv(os.path.join(W6, "w6_pooled.csv")).set_index(["stream", "method"])
    for col, m in (("gp", "gamma_poisson"), ("by", "bayes")):
        ref = float(pooled.loc[("Y3", m), "wis"])
        got = float(per["natural"][col].mean())
        assert abs(got - ref) < 1e-9, (m, got, ref)

    res = {"prereg": meta, "n_origins": 28,
           "pooled_wis": {"gamma_poisson": float(per["natural"].gp.mean()),
                          "bayes": float(per["natural"].by.mean())}}
    for tag in ("natural", "log"):
        d = (per[tag].gp - per[tag].by).to_numpy()
        rng = np.random.default_rng(SEED)
        prim = block_bootstrap(d, 4, rng)
        out = {"primary_b4": prim}
        if tag == "natural":
            rng8 = np.random.default_rng(SEED)
            out["secondary_b8"] = block_bootstrap(d, 8, rng8)
            out["origins_bayes_lower"] = int((d > 0).sum())
            out["origins_gp_lower"] = int((d < 0).sum())
        res[tag] = out
    prim = res["natural"]["primary_b4"]
    res["branch"] = ("contains_zero" if prim["contains_zero"] else
                     ("bayes_lower" if prim["lo"] > 0 else "gp_lower"))
    dis = []
    for name, r in (("secondary_b8", res["natural"]["secondary_b8"]), ("log_primary", res["log"]["primary_b4"])):
        if r["contains_zero"] != prim["contains_zero"]:
            dis.append(name)
    res["secondaries_disagreeing"] = dis

    os.makedirs(OUT, exist_ok=True)
    tab = per["natural"].rename(columns={"gp": "wis_gp", "by": "wis_bayes"})
    tab["d"] = tab.wis_gp - tab.wis_bayes
    tab["wis_log_gp"] = per["log"].gp
    tab["wis_log_bayes"] = per["log"].by
    tab.to_csv(os.path.join(OUT, "per_origin.csv"))
    with open(os.path.join(OUT, "paired_fatality.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "prereg"}, indent=2))


if __name__ == "__main__":
    main()
