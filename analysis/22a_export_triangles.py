"""W6 Amendment 1 item 5: export the 97 x 37 censored triangles for the Bayesian fits.

    python analysis/22a_export_triangles.py

One CSV per origin (2020-12 pilot and the 30 evaluation origins) and stream, cohorts T* - 96 to
T*, delays 0 to 36, zeros beyond the diagonal (the R script sets them to NA), built exactly as
04_backtest.main builds the stream triangles. Also checks, with its log, that dev_factors extends
no window at these origins (Amendment 1 item 4). Writes results/extended/w6/triangles/ and a hash list.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
from common import (COVERAGE_FIRST, D_CAP, PARQUET, RESULTS_EXT, T_CUTOFF, W_DEFAULT,  # noqa: E402
                    p_to_str, str_to_p, write_json)
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w6", "triangles")
ORDER = ("Y3", "Y1", "Y2", "severe", "Y0", "all")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    meta = require_frozen("W6_bayes.md")
    os.makedirs(OUT, exist_ok=True)
    bt = load("04_backtest")
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    origins = [str_to_p("2020-12")] + list(range(COVERAGE_FIRST, bt.BT_LAST + 1))
    hashes, extensions = [], []
    for s in ORDER:
        sev, msk = bt.stream_mask(cons, s)
        tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=bt.T0, severity=sev, mask=msk)
        for Ts in origins:
            tc = cl.censor(tri, Ts, D_CAP, t0=bt.T0)
            log = []
            cl.dev_factors(tc, Ts, D_CAP, W_DEFAULT, t0=bt.T0, log=log)
            if log:
                extensions.append({"origin": p_to_str(Ts), "stream": s, "log": log})
            rows = tc[Ts - 96 - bt.T0: Ts - bt.T0 + 1]
            assert rows.shape == (97, D_CAP + 1)
            t = np.arange(1, 98)[:, None]
            d = np.arange(D_CAP + 1)[None, :]
            beyond = (t + d) > 97
            assert beyond.sum() == 666 and np.all(rows[beyond] == 0)
            assert np.all(rows >= 0) and np.all(rows == np.round(rows))
            name = f"tri_{p_to_str(Ts)}_{s}.csv"
            path = os.path.join(OUT, name)
            pd.DataFrame(rows.astype(int)).to_csv(path, index=False, header=False)
            hashes.append({"file": name, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()})
    write_json(os.path.join(OUT, "manifest.json"), {"prereg": meta, "files": hashes,
                                                    "window_extensions": extensions})
    print(f"wrote {len(hashes)} triangles; window extensions: {len(extensions)}")


if __name__ == "__main__":
    main()
