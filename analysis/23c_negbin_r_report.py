"""W6b reporting item (prereg/W6b_negbin.md Section 3 and Deviation 1).

    python analysis/23c_negbin_r_report.py

Section 3 promises the share of fits that fail on the dispersion r. The run saved the diagnostics
of r separately but folded the other decision quantities into dec_max_rhat and dec_min_ess and kept
no draws, so "fails on r alone" cannot be computed. This script reports what can be computed from
the per-fit files of the final attempt (first try, or the x4 rerun when the first try failed):
how many fits had r among the failing quantities, and how many failed with r passing.
Output: results/extended/w6nb/nb_r_report.json.
"""

from __future__ import annotations

import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RESULTS_EXT, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

NB = os.path.join(RESULTS_EXT, "w6nb")


def main():
    meta = require_frozen("W6b_negbin.md")
    dg = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(NB, "fits", "diag_*.csv"))], ignore_index=True)
    dg["excluded"] = dg["excluded"].astype(str).eq("True")
    dg["r_fail"] = (dg["r_rhat"] > 1.05) | (dg["r_ess"] < 400)
    ex = dg[dg["excluded"]]
    rr = dg[dg["mult"] > 1]
    out = {
        "prereg": meta,
        "note": "final attempt per fit; 'r alone' not computable (other decision quantities folded, no draws saved)",
        "fits": int(len(dg)),
        "excluded": int(len(ex)),
        "excluded_r_failing": int(ex["r_fail"].sum()),
        "excluded_r_passing": int((~ex["r_fail"]).sum()),
        "excluded_by_stream": ex.groupby("stream").size().astype(int).to_dict(),
        "excluded_r_failing_by_stream": ex.groupby("stream")["r_fail"].sum().astype(int).to_dict(),
        "reruns_x4": int(len(rr)),
        "reruns_x4_r_failing": int(rr["r_fail"].sum()),
        "converged_r_failing": int(dg.loc[~dg["excluded"], "r_fail"].sum()),
        "excluded_max_rhat_range": [round(float(ex["dec_max_rhat"].min()), 3), round(float(ex["dec_max_rhat"].max()), 3)],
        "excluded_min_ess_range": [round(float(ex["dec_min_ess"].min()), 1), round(float(ex["dec_min_ess"].max()), 1)],
        "excluded_with_rhat_above_1_05": int((ex["dec_max_rhat"] > 1.05).sum()),
    }
    write_json(os.path.join(NB, "nb_r_report.json"), out)
    for k, v in out.items():
        if k != "prereg":
            print(k, v)


if __name__ == "__main__":
    main()
