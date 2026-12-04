"""Share of mature consumer complaints that arrive after the 36-month cap.

    python analysis/36_beyond_cap_share.py

The shares computed with pre-1995 cohorts included (3.8 percent overall, 13.0 percent for fatality) came from
01_build_complaints.py, whose "mature" set has no lower cohort bound and so includes
incident cohorts before 1995, which the paper excludes as left truncated. This script
recomputes both shares on the sample of the reporting-hazard model (consumer channels, valid
delay, incident cohorts January 1995 to June 2023, receipt by the cutoff; the filter of
14_hazard_model.prepare), and asserts that its totals equal the printed hazard-sample counts
(1,270,331 complaints, 44,423 beyond the cap) before writing anything.

Output: results/extended/beyond_cap/beyond_cap_share.json
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import D_CAP, MATURE_MAX, PARQUET, RESULTS_EXT, T_CUTOFF  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "beyond_cap")
W8A = os.path.join(RESULTS_EXT, "w8", "w8_audit.json")


def main():
    df = pd.read_parquet(PARQUET, columns=["valid_delay", "consumer", "cohort_p", "report_p",
                                           "delay_m", "severity"])
    m = (df["valid_delay"] & df["consumer"] & (df["cohort_p"] >= 1995 * 12)
         & (df["cohort_p"] <= MATURE_MAX) & (df["report_p"] <= T_CUTOFF))
    d = df.loc[m]
    beyond = d["delay_m"] > D_CAP
    n, k = int(len(d)), int(beyond.sum())
    assert n == 1270331 and k == 44423, (n, k)       # printed \nHazNsample, \nHazNcensored
    by = {f"Y{int(s)}": {"n": int((d["severity"] == s).sum()),
                          "beyond": int(beyond[d["severity"] == s].sum()),
                          "share": float(beyond[d["severity"] == s].mean())}
          for s in sorted(d["severity"].unique())}
    others = max(v["share"] for key, v in by.items() if key != "Y3")
    res = {"definition": "consumer, valid delay, cohort 1995-01 to 2023-06, receipt <= cutoff "
                         "(sample of the hazard model)",
           "n": n, "beyond": k, "share": k / n, "by_severity": by,
           "fatality_over_max_other": by["Y3"]["share"] / others,
           "pre1995_included": {"share": 0.038072716569950135, "Y3": 0.12952464020933274,
                         "source": "results/audits/build_audit.json (no lower cohort bound)"}}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "beyond_cap_share.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k2: v for k2, v in res.items() if k2 != "pre1995_included"}, indent=2))


if __name__ == "__main__":
    main()
