"""W5 Amendment 1: check 2b and the amended verdict, computed in code (synthetic data only).

    python analysis/tests/w5_verdict.py

Check 2b(a): the unclipped between-cohort variance estimate v_raw - m_hat * mean(1/F) is unbiased
for Var(lambda) = m^2 / a, K = 24 reference cohorts at ages 12 to 35, 100,000 replicates, nine
cells (m in {1, 6, 50}, a in {1, 5, 50}); pass if |relative difference| <= 3 Monte Carlo SE.
Check 2b(b): with K = 2,400 reference cohorts (the K = 24 ages repeated 100 times) the original
check-1 rules hold (marginal and binned conditional |z| <= 3; coverage >= plug-in level - 3 SE),
F in {0.264, 0.508, 0.9} x (m, a) in {(1, 1), (6, 1), (6, 5)}, 20,000 replicates each.
Amended check 2 (from sim_checks.json): |marginal relative bias| <= 0.02 and 90 percent coverage
>= 0.90 - 3 Monte Carlo SE in every configuration.
Writes results/extended/w5/sim_checks_amended.json, which the gate of 16_gamma_poisson.py reads.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
sys.path.insert(0, ANALYSIS)
import gp_estimator as gp  # noqa: E402

spec = importlib.util.spec_from_file_location("w5c", os.path.join(HERE, "w5_checks.py"))
w5c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w5c)
OUT = os.path.join(ANALYSIS, "..", "results", "extended", "w5")


def check2b_a():
    rows, ok = [], True
    for i, (m, a) in enumerate([(m, a) for m in (1, 6, 50) for a in (1, 5, 50)]):
        rng = np.random.default_rng(np.random.SeedSequence([20261127, 1, i]))
        b = a / m
        lam = rng.gamma(a, 1.0 / b, (100_000, len(w5c.F_REF)))
        c = rng.poisson(lam * w5c.F_REF)
        nt = c / w5c.F_REF
        v = nt.var(axis=1, ddof=1) - nt.mean(axis=1) * (1.0 / w5c.F_REF).mean()
        target = m * m / a
        rel = (v.mean() - target) / target
        se = v.std(ddof=1) / np.sqrt(len(v)) / target
        p = bool(abs(rel) <= 3 * se)
        ok &= p
        rows.append({"m": m, "a": a, "rel_diff": float(rel), "rel_se": float(se), "pass": p})
    return {"pass": ok, "configs": rows}


def check2b_b():
    rows, ok = [], True
    f_ref = np.tile(w5c.F_REF, 100)
    configs = [(F, m, a) for F in (0.264, 0.508, 0.9) for (m, a) in ((1, 1), (6, 1), (6, 5))]
    for i, (F, m, a) in enumerate(configs):
        rng = np.random.default_rng(np.random.SeedSequence([20261127, 2, i]))
        b = a / m
        n, chunk = 20_000, 2_000
        pts, Ns, Cs, Us, los, his, lvls = [], [], [], [], [], [], []
        for _ in range(n // chunk):
            lam_ref = rng.gamma(a, 1.0 / b, (chunk, len(f_ref)))
            hp = gp.hyperparams(rng.poisson(lam_ref * f_ref), f_ref)
            lam = rng.gamma(a, 1.0 / b, chunk)
            C = rng.poisson(lam * F)
            U = rng.poisson(lam * (1 - F))
            size, p = gp.nb_predictive_known(C, F, hp["a"], hp["b"])
            lo, hi, lvl = w5c.nb_interval(size, p)
            pts.append(gp.point(C, F, hp["a"], hp["b"])); Ns.append(C + U); Cs.append(C); Us.append(U)
            los.append(lo); his.append(hi); lvls.append(lvl)
        pt, N, C, U = map(np.concatenate, (pts, Ns, Cs, Us))
        bias = w5c.bias_stats(pt, N, C)
        cov, _ = w5c.coverage_stats(U, np.concatenate(los), np.concatenate(his), np.concatenate(lvls))
        p = bias["pass_marginal"] and bias["pass_conditional"] and cov["pass"]
        ok &= p
        rows.append({"F": F, "m": m, "a": a, "marginal_z": bias["marginal"]["z"],
                     "max_cond_z": bias["max_abs_z_conditional"], "coverage": cov["coverage"],
                     "level": cov["exact_level"], "pass": bool(p)})
    return {"pass": ok, "configs": rows}


def main():
    d = json.load(open(os.path.join(OUT, "sim_checks.json"), encoding="utf-8"))
    cf = d["check2"]["configs"]
    mb = max(abs(x["bias"]["marginal"]["rel_diff"]) for x in cf)
    cov_ok = all(x["coverage"]["coverage"] >= 0.90 - 3 * x["coverage"]["mc_se"] for x in cf)
    min_cov_margin = min(x["coverage"]["coverage"] - (0.90 - 3 * x["coverage"]["mc_se"]) for x in cf)
    max_short = max(x["coverage"]["exact_level"] - x["coverage"]["coverage"] for x in cf)
    a2, b2 = check2b_a(), check2b_b()
    out = {"check1": {"pass": d["check1"]["pass"]}, "check4": {"pass": d["check4"]["pass"]},
           "check5": {"pass": d["check5"]["pass"]},
           "check2": {"pass": bool(mb <= 0.02 and cov_ok), "original_pass": d["check2"]["pass"],
                      "rule": "W5 Amendment 1: |marginal rel bias| <= 0.02; coverage >= 0.90 - 3 MC SE",
                      "max_abs_marginal_rel_bias": mb, "min_coverage_margin": min_cov_margin,
                      "max_shortfall_vs_plugin_level_descriptive": max_short},
           "check2b_a": a2, "check2b_b": b2}
    json.dump(out, open(os.path.join(OUT, "sim_checks_amended.json"), "w"), indent=2)
    print(json.dumps({k: v["pass"] for k, v in out.items()}),
          f"max|bias| {mb:.4f} min cov margin {min_cov_margin:.4f} shortfall {max_short:.4f}")


if __name__ == "__main__":
    main()
