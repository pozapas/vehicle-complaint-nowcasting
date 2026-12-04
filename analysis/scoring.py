"""Common scores of prereg/W6_bayes.md Section 5 (used by W5, W6, W7, W9, W11a).

Quantile columns follow the W6 grid: q025, q05, q10, q25, q50, q75, q90, q95, q975.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GRID_COLS = ("q025", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q975")
INTERVALS = ((0.5, "q25", "q75"), (0.2, "q10", "q90"), (0.1, "q05", "q95"), (0.05, "q025", "q975"))
H_EVAL = (0, 1, 3, 6, 12, 24)


def wis(df, y="realized", log=False):
    """Weighted interval score per row (K = 4 intervals plus the median)."""
    f = (lambda x: np.log1p(np.maximum(x, 0))) if log else (lambda x: x)
    yy = f(df[y].to_numpy(float))
    total = 0.5 * np.abs(yy - f(df["q50"].to_numpy(float)))
    for alpha, lo, hi in INTERVALS:
        l, u = f(df[lo].to_numpy(float)), f(df[hi].to_numpy(float))
        is_ = (u - l) + (2 / alpha) * (l - yy) * (yy < l) + (2 / alpha) * (yy - u) * (yy > u)
        total = total + (alpha / 2) * is_
    return total / (len(INTERVALS) + 0.5)


def score_cells(g, point="point", y="realized"):
    """Scores of one group of cells (W5 Section 6, W6 Section 5)."""
    yv = g[y].to_numpy(float)
    pv = g[point].to_numpy(float)
    mean_y = yv.mean() if len(yv) else np.nan
    pos = yv > 0
    out = {"n": int(len(g)),
           "scaled_error": float((pv - yv).mean() / mean_y) if mean_y > 0 else np.nan,
           "scaled_mae": float(np.abs(pv - yv).mean() / mean_y) if mean_y > 0 else np.nan,
           "rmse": float(np.sqrt(np.mean((pv - yv) ** 2))),
           "rel_bias": float(np.mean((pv[pos] - yv[pos]) / yv[pos])) if pos.any() else np.nan,
           "mape": float(np.mean(np.abs(pv[pos] - yv[pos]) / yv[pos])) if pos.any() else np.nan}
    if all(c in g for c in GRID_COLS):
        out["ae_median"] = float(np.abs(g["q50"].to_numpy(float) - yv).mean())
        out["cov50"] = float(((yv >= g["q25"]) & (yv <= g["q75"])).mean())
        out["cov90"] = float(((yv >= g["q05"]) & (yv <= g["q95"])).mean())
        out["wis"] = float(wis(g, y).mean())
        out["wis_log"] = float(wis(g, y, log=True).mean())
    else:
        out["wis_point_limit"] = float(np.abs(pv - yv).mean())
    return out


def score_table(df, by=("stream", "h"), point="point"):
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **score_cells(g, point)})
    return pd.DataFrame(rows)
