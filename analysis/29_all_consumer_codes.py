"""W0.7: all-consumer-codes variant for the robustness battery.

    python analysis/29_all_consumer_codes.py

The primary definition keeps the complaint-source codes VOQ, EVOQ, IVOQ, MAVQ (common.py). The
data dictionary lists further consumer-originated codes: MIVQ (second mobile-app code), MVOQ and
SVOQ (questionnaire forms), LETR (consumer letters), CON and CAG (referrals). They hold 55,064
complaints (3.4 percent; repro_log.md section 6). This variant adds them and reruns the battery
step of 08_robustness.py (same function run_variant, same B, same gates) for the base and the
variant, each with a fresh generator seeded with SEED so the pair shares its random stream.
Outputs results/extended/w0_7/all_consumer_codes.csv and .json. The primary definition is unchanged.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CONSUMER_CHANNELS, PARQUET, RESULTS_EXT, SEED, write_json  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w0_7")
EXTRA = ("MIVQ", "MVOQ", "SVOQ", "LETR", "CON", "CAG")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    os.makedirs(OUT, exist_ok=True)
    rob = load("08_robustness")
    base_make = rob.make_variant

    def make_variant(df, key):
        if key == "all_consumer_codes":
            d = df[df["cmpl_type"].isin(tuple(CONSUMER_CHANNELS) + EXTRA)]
            return d, rob.D_CAP, rob.W_DEFAULT
        return base_make(df, key)

    rob.make_variant = make_variant
    df = pd.read_parquet(PARQUET)
    df = df[df["valid_delay"]].copy()
    res = {k: rob.run_variant(df, k, np.random.default_rng(SEED)) for k in ("base", "all_consumer_codes")}
    rows = []
    b, v = res["base"], res["all_consumer_codes"]
    for s in rob.STREAMS:
        for h in rob.HS:
            rows.append({"quantity": "F_hat(h)", "stream": s, "h": h, "base": b["F"][s][h],
                         "variant": v["F"][s][h], "delta": v["F"][s][h] - b["F"][s][h]})
            if h in b["bias"][s] and h in v["bias"][s]:
                rows.append({"quantity": "nowcast_rel_bias", "stream": s, "h": h, "base": b["bias"][s][h],
                             "variant": v["bias"][s][h], "delta": v["bias"][s][h] - b["bias"][s][h]})
        rows.append({"quantity": "pooled_cov90", "stream": s, "h": np.nan, "base": b["cov90"][s],
                     "variant": v["cov90"][s], "delta": v["cov90"][s] - b["cov90"][s]})
    rows.append({"quantity": "n_complaints", "stream": "-", "h": np.nan, "base": b["n_complaints"],
                 "variant": v["n_complaints"], "delta": v["n_complaints"] - b["n_complaints"]})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "all_consumer_codes.csv"), index=False)
    fh = out[out.quantity == "F_hat(h)"]
    write_json(os.path.join(OUT, "all_consumer_codes.json"), {
        "codes_added": list(EXTRA), "n_base": b["n_complaints"], "n_variant": v["n_complaints"],
        "max_abs_delta_F": float(fh["delta"].abs().max()),
        "max_abs_delta_F_by_stream": fh.groupby("stream")["delta"].apply(lambda x: float(x.abs().max())).to_dict(),
        "max_abs_delta_cov90": float(out[out.quantity == "pooled_cov90"]["delta"].abs().max()),
        "B_bootstrap": rob.B_ROB})
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
