"""W5 Section 8 (cost of shrinkage under surges), with Section 14 item 3.

    python analysis/16b_gp_surge.py

For every W10 injection (all hosts, onsets, shapes, the 20 realizations, sizes 0.5, 1, 2 by the
nested thinning levels), at each origin T* from onset to onset + 11 and for cohorts t >= onset with
h = T* - t in {0, 1, 3}: chain ladder C / F and Gamma-Poisson point estimate, both with the pooled
national severe factor F_hat(T*) (as the W10 sweep uses), against the realized injected eventual
count C(t, 36). Bias = sum(estimate - realized) / sum(realized), by estimator, shape, size and h.
The GP prior uses reference cohorts T* - 35 to T* - 12, all before onset (T* <= onset + 11), so it
is unaffected by the injection by construction. Outputs results/extended/w5/surge_bias.csv and audit.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
import gp_estimator as gp  # noqa: E402
from common import D_CAP, PARQUET, RESULTS_EXT, T_CUTOFF, str_to_p, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w5")
W10 = os.path.join(RESULTS_EXT, "w10")
HS = (0, 1, 3)
SIZES = (0.5, 1.0, 2.0)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    meta = require_frozen("W5_eb.md")
    require_frozen("W10_detection.md")
    t_start = time.time()
    cs = load("05_case_studies")
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    sev_mask = cons["severity"].to_numpy() >= 1
    t0 = cs.T0
    sev_tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=t0, mask=sev_mask)
    inj = pd.read_parquet(os.path.join(W10, "injected_complaints.parquet"))
    inj["onset_p"] = inj["onset"].astype(str).map(str_to_p)
    inj["cohort_p"] = inj["cohort"].astype(str).map(str_to_p)
    origins = sorted({o + k for o in inj["onset_p"].unique() for k in range(12)})
    Fmap = cs.pooled_F_by_cutoff(sev_tri, origins)
    make = cons["make"].astype(str).to_numpy()
    fam = cons["comp_family"].astype(str).to_numpy()
    acc = {}  # (estimator, shape, size, h) -> [sum_est - sum_real, sum_real, n]
    for host, gh in inj.groupby("host", observed=True):
        mk, fm = str(host).split("|", 1)
        tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=t0, mask=sev_mask & (make == mk) & (fam == fm))
        C_base = np.cumsum(tri, axis=1)
        prior = {}
        for (onset, shape, real), g in gh.groupby(["onset_p", "shape", "realization"], observed=True):
            for size in SIZES:
                gg = g[g["thinning_level"] <= size]
                add = np.zeros((12, D_CAP + 1))
                np.add.at(add, (gg["cohort_p"].to_numpy() - onset, gg["delay"].to_numpy()), 1.0)
                add_c = np.cumsum(add, axis=1)
                for Ts in range(onset, onset + 12):
                    F = Fmap[Ts]
                    if (Ts, "p") not in prior:
                        ref = np.arange(Ts - 35, Ts - 12 + 1)
                        hr = Ts - ref
                        hp = gp.hyperparams(C_base[ref - t0, hr], F[hr])
                        prior[(Ts, "p")] = (float(hp["a"]), float(hp["b"]))
                    a, b = prior[(Ts, "p")]
                    for h in HS:
                        t = Ts - h
                        if t < onset:
                            continue
                        k = t - onset
                        c = C_base[t - t0, h] + add_c[k, h]
                        real_n = C_base[t - t0, D_CAP] + add_c[k, D_CAP]
                        for est, val in (("chain_ladder", c / F[h]), ("gamma_poisson", gp.point(c, F[h], a, b))):
                            key = (est, str(shape), size, h)
                            r = acc.setdefault(key, [0.0, 0.0, 0])
                            r[0] += val - real_n
                            r[1] += real_n
                            r[2] += 1
    rows = [{"estimator": e, "shape": s, "size": z, "h": h, "n_cells": v[2],
             "bias_ratio_of_sums": v[0] / v[1] if v[1] else np.nan} for (e, s, z, h), v in acc.items()]
    res = pd.DataFrame(rows).sort_values(["shape", "size", "h", "estimator"])
    res.to_csv(os.path.join(OUT, "surge_bias.csv"), index=False)
    gp1 = res[(res["shape"] == "step") & (res["size"] == 1.0) & (res["h"] == 0)].set_index("estimator")["bias_ratio_of_sums"]
    diff = float(gp1["gamma_poisson"] - gp1["chain_ladder"])
    write_json(os.path.join(OUT, "surge_bias_audit.json"), {
        "prereg": meta, "step_size1_h0_gp_minus_cl": diff,
        "W12_rule_gp_understates_surges": bool(diff < -0.10),
        "seconds": round(time.time() - t_start, 1)})
    print(res.to_string(index=False))
    print("step, size 1, h = 0: GP minus CL bias", round(diff, 4), "-> rule fires" if diff < -0.10 else "-> rule does not fire")


if __name__ == "__main__":
    main()
