"""M1: simulation check of Equation 10 (variance of a scaled partial count).

    python analysis/28_m1_check.py

Claim: N ~ (mean mu, variance s2), C | N ~ Binomial(N, F) with F fixed. Then
    Var(C / F) = mu (1/F - 1) + s2,  and  Var(C) = F^2 s2 + mu F (1 - F).
Design (fixed before running): N negative binomial with mean mu and size r (s2 = mu + mu^2 / r);
F in {0.264, 0.508, 0.9}; mu in {6, 80, 2000}; r in {2, 10, 1e6 (about Poisson)}; 400 batches of
5,000 draws per cell (2 million draws), seed 20261123. Pass rule per cell and per statistic: the
simulated variance (mean of batch variances) is within 3 Monte Carlo standard errors (sd of batch
variances / sqrt(400)) of the formula. The check passes if every cell passes, or if the failures
number no more than the 5 percent expected by chance at that tolerance (here at most 2 of 54) and
no failure exceeds 4 standard errors. Output results/extended/m1/m1_check.csv and m1_check.json.
"""

from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RESULTS_EXT, write_json  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "m1")
FS = (0.264, 0.508, 0.9)
MUS = (6.0, 80.0, 2000.0)
RS = (2.0, 10.0, 1e6)
BATCHES, PER = 400, 5000


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261123)
    rows = []
    for F, mu, r in itertools.product(FS, MUS, RS):
        s2 = mu + mu ** 2 / r
        p = r / (r + mu)
        n = rng.negative_binomial(r, p, size=(BATCHES, PER))
        c = rng.binomial(n, F)
        for stat, x, formula in (("var_C_over_F", c / F, mu * (1 / F - 1) + s2),
                                 ("var_C", c.astype(float), F ** 2 * s2 + mu * F * (1 - F))):
            bv = x.var(axis=1, ddof=1)
            est, se = bv.mean(), bv.std(ddof=1) / np.sqrt(BATCHES)
            z = (est - formula) / se
            rows.append({"F": F, "mu": mu, "size_r": r, "s2": s2, "statistic": stat,
                         "formula": formula, "simulated": est, "mc_se": se, "z": z,
                         "rel_diff": est / formula - 1, "pass_3se": bool(abs(z) <= 3)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "m1_check.csv"), index=False)
    n_fail = int((~res["pass_3se"]).sum())
    verdict = bool(n_fail == 0 or (n_fail <= 2 and res["z"].abs().max() <= 4))
    write_json(os.path.join(OUT, "m1_check.json"), {
        "cells": int(len(res)), "failures_3se": n_fail, "max_abs_z": float(res["z"].abs().max()),
        "max_abs_rel_diff": float(res["rel_diff"].abs().max()), "pass": verdict})
    print(res.round(4).to_string(index=False))
    print("failures", n_fail, "max |z|", round(float(res["z"].abs().max()), 2), "PASS" if verdict else "FAIL")


if __name__ == "__main__":
    main()
