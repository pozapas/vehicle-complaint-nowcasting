"""W3.3 completion: reported-within shares and glyph inputs for the single-row panel of Table 1.

    python analysis/35_table1_single_row_within.py

Table 1 prints, for every row, the share of complaints reported within 1, 6 and 12 months, taken
from the month-level empirical delay distribution of the mature consumer set
(analysis/02_delay_analysis.py, mature_set with day_level=False, ecdf_months). The single-row panel
added in W3.3 printed the quantiles only. This script applies the same gate and the same ECDF to
the reconstructed complaints (results/extended/w3/complaints_reconstructed.parquet) restricted to n_rows == 1.

Check before use: the same code on all rows must reproduce results/tables/ecdf_by_severity.csv at
d = 1, 6, 12 for every severity class (stops otherwise).
Output: results/extended/w3/table1_single_row_within.csv (severity, n_month_set, F1, F6, F12).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import D_CAP, RESULTS_EXT, ROOT, T_CUTOFF  # noqa: E402

PQ = os.path.join(RESULTS_EXT, "w3", "complaints_reconstructed.parquet")
EC = os.path.join(ROOT, "results", "tables", "ecdf_by_severity.csv")
OUT = os.path.join(RESULTS_EXT, "w3", "table1_single_row_within.csv")
HS = (1, 6, 12)


def month_set(c):
    m = (c["valid_delay"] & c["consumer"] & (c["cohort_p"] >= 1995 * 12)
         & (c["cohort_p"] <= T_CUTOFF - D_CAP) & (c["delay_m"] <= D_CAP))
    return c.loc[m]


def ecdf(sub):
    cnt = np.bincount(sub["delay_m"].astype(int).to_numpy(), minlength=D_CAP + 1)[: D_CAP + 1]
    return np.cumsum(cnt) / cnt.sum(), int(cnt.sum())


def main():
    c = pd.read_parquet(PQ, columns=["valid_delay", "consumer", "cohort_p", "delay_m", "severity", "n_rows"])
    ms = month_set(c)
    ref = pd.read_csv(EC)
    for s in range(4):
        F, n = ecdf(ms[ms.severity == s])
        r = ref[ref.severity == s].set_index("d")
        assert n == int(r["n"].iloc[0]), (s, n, int(r["n"].iloc[0]))
        for h in HS:
            assert abs(F[h] - r.loc[h, "F"]) < 1e-12, (s, h, F[h], r.loc[h, "F"])
    print("check passed: all-row ECDF reproduces ecdf_by_severity.csv at d = 1, 6, 12")
    rows = []
    single = ms[ms.n_rows == 1]
    for s in range(4):
        F, n = ecdf(single[single.severity == s])
        rows.append({"severity": s, "n_month_set": n, **{f"F{h}": F[h] for h in HS}})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
