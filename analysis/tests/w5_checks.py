"""W5 Section 10 checks 1 to 5 for the Gamma-Poisson estimator (synthetic data only).

Run: .venv/Scripts/python.exe analysis/tests/w5_checks.py
Writes results/extended/w5/sim_checks.json. Does not import or modify anything but gp_estimator.

Design choices not fixed by W5 Section 10 (stated, and written into the JSON):
* Maturity curve for checks 2 and 4: F(h) = F0 + (1 - F0) (1 - exp(-h / TAU)) / (1 - exp(-36 / TAU)),
  F0 = 0.264, TAU = 8; F(0) = 0.264, F(36) = 1, increasing. Reference cohorts: ages 12..35 (K = 24),
  one cohort per age.
* Interval of a known/estimated NegBin predictive (checks 1 to 3): [q05, q95] of U with
  q = smallest k with cdf >= level (pmf quantiles); the "exact level" is cdf(hi) - cdf(lo - 1)
  under that same pmf, averaged over the simulated C (in check 2, under the estimated pmf).
* Conditional-on-C bias: C values are grouped into at most 10 bins of roughly equal replicate
  counts (a bin may be a single C value); z = mean(N - point) / SE within each bin; pass if
  every bin has |z| <= 3. Marginal: |z| <= 3 on mean(N - point).
* Check 4: R4 replicates per configuration; B = 500 bootstrap draws per replicate;
  F_b(h) = min(F(h) exp(S_LOG (RHO z_b + sqrt(1 - RHO^2) z_bh)), 1), common z_b across horizons.
  Drift: true target maturity F_act = min(F exp(-e + sigma^2 / 2), 1), e ~ N(0, sigma^2).
  Overdispersion: U | lambda ~ NegBin(mean lambda (1 - F_act), size PHI). C stays Poisson.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import betainc
from scipy.stats import nbinom

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import gp_estimator as gp  # noqa: E402

OUT = ROOT / "results" / "extended" / "w5" / "sim_checks.json"

N_REP = 100_000
F_GRID = [0.264, 0.508, 0.9]
M_GRID = [1.0, 6.0, 50.0]
A_GRID = [1.0, 5.0, 50.0]
SEED0 = 20261125

F0, TAU = 0.264, 8.0
REF_AGES = np.arange(12, 36)  # K = 24

R4 = 3000
B = 500
S_LOG, RHO = 0.05, 0.8
SIGMA_DRIFT = 0.15
PHI_OVER = 5.0


def maturity(h):
    h = np.asarray(h, dtype=float)
    return F0 + (1 - F0) * (1 - np.exp(-h / TAU)) / (1 - np.exp(-36.0 / TAU))


F_REF = maturity(REF_AGES)


def rng_for(check, idx):
    return np.random.default_rng(np.random.SeedSequence([SEED0, check, idx]))


# ---------- NegBin helpers (numpy convention: size n, success prob p) ----------
def nb_cdf(k, n, p):
    k = np.asarray(k, dtype=float)
    out = betainc(n, np.maximum(k, 0.0) + 1.0, p)
    return np.where(k < 0, 0.0, out)


def nb_interval(n, p, lo_q=0.05, hi_q=0.95):
    """Pmf-quantile interval [lo, hi]: smallest k with cdf >= q; returns lo, hi, exact level."""
    n, p = np.broadcast_arrays(np.asarray(n, float), np.asarray(p, float))
    lo = nbinom.ppf(lo_q, n, p)
    hi = nbinom.ppf(hi_q, n, p)
    for _ in range(2):  # repair floating-point boundary errors of ppf
        lo = np.where(nb_cdf(lo, n, p) < lo_q, lo + 1, lo)
        lo = np.where((lo > 0) & (nb_cdf(lo - 1, n, p) >= lo_q), lo - 1, lo)
        hi = np.where(nb_cdf(hi, n, p) < hi_q, hi + 1, hi)
        hi = np.where((hi > 0) & (nb_cdf(hi - 1, n, p) >= hi_q), hi - 1, hi)
    level = nb_cdf(hi, n, p) - nb_cdf(lo - 1, n, p)
    return lo, hi, level


# ---------- bias statistics ----------
def cond_bins(C, nbins=10):
    u, inv, cnt = np.unique(C, return_inverse=True, return_counts=True)
    target = len(C) / nbins
    bid = np.zeros(len(u), dtype=int)
    b, acc = 0, 0
    for i, c in enumerate(cnt):
        bid[i] = b
        acc += c
        if acc >= target:
            b += 1
            acc = 0
    ids = bid[inv]
    if acc > 0 and b > 0 and acc < target / 2:
        ids[ids == b] = b - 1
    return ids


def bias_stats(pt, N, C):
    d = N - pt
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    marg = {"rel_diff": float(d.mean() / N.mean()), "rel_se": float(se / N.mean()),
            "z": float(d.mean() / se)}
    ids = cond_bins(C)
    bins = []
    for k in np.unique(ids):
        s = ids == k
        dk = d[s]
        sek = dk.std(ddof=1) / np.sqrt(len(dk)) if dk.std() > 0 else np.nan
        z = float(dk.mean() / sek) if sek and np.isfinite(sek) else 0.0
        bins.append({"C_min": int(C[s].min()), "C_max": int(C[s].max()), "n": int(s.sum()),
                     "rel_diff": float(dk.mean() / N[s].mean()) if N[s].mean() > 0 else 0.0,
                     "z": z})
    zmax = max(abs(b_["z"]) for b_ in bins)
    return {"marginal": marg, "pass_marginal": bool(abs(marg["z"]) <= 3.0),
            "conditional_bins": bins, "max_abs_z_conditional": float(zmax),
            "pass_conditional": bool(zmax <= 3.0)}


def coverage_stats(y, lo_abs, hi_abs, level):
    covered = (y >= lo_abs) & (y <= hi_abs)
    cov = float(covered.mean())
    se = float(np.sqrt(cov * (1 - cov) / len(y)))
    lvl = float(np.mean(level))
    return {"coverage": cov, "mc_se": se, "exact_level": lvl,
            "coverage_minus_level": cov - lvl, "pass": bool(cov >= lvl - 3 * se)}, covered


def c0_stats(C, covered, level, lo, hi):
    m0 = C == 0
    n0 = int(m0.sum())
    out = {"n_C0": n0, "share_C0": float(m0.mean()), "share_zero_width_all": float(np.mean(hi == lo))}
    if n0 > 0:
        cov0 = float(covered[m0].mean())
        se0 = float(np.sqrt(cov0 * (1 - cov0) / n0))
        lvl0 = float(level[m0].mean())
        out.update({"coverage_C0": cov0, "mc_se_C0": se0, "level_C0": lvl0,
                    "share_zero_width_C0": float(np.mean(hi[m0] == lo[m0])),
                    "informational_cov_ge_level_minus_3se": bool(cov0 >= lvl0 - 3 * se0) if n0 >= 200 else None})
    return out


# ---------- check 1 and 3 (known a, b, F) ----------
def sim_known(F, m, a, rng, n=N_REP):
    b = a / m
    lam = rng.gamma(a, 1.0 / b, n)
    C = rng.poisson(lam * F)
    U = rng.poisson(lam * (1 - F))
    N = C + U
    pt = gp.point(C, F, a, b)
    Cu, inv = np.unique(C, return_inverse=True)
    size, p = gp.nb_predictive_known(Cu, F, a, b)
    lo_u, hi_u, lvl_u = nb_interval(size, p)
    lo, hi, lvl = lo_u[inv], hi_u[inv], lvl_u[inv]
    cov_stats, covered = coverage_stats(U, lo, hi, lvl)  # U in [lo, hi]  <=>  N in [C + lo, C + hi]
    return bias_stats(pt, N, C), cov_stats, c0_stats(C, covered, lvl, lo, hi)


# ---------- check 2 and 3 (full Section 3 rule on staggered cohorts) ----------
def sim_eb(F, m, a, rng, n=N_REP):
    b = a / m
    lam_ref = rng.gamma(a, 1.0 / b, (n, len(F_REF)))
    c_ref = rng.poisson(lam_ref * F_REF)
    hp = gp.hyperparams(c_ref, F_REF)
    lam = rng.gamma(a, 1.0 / b, n)
    C = rng.poisson(lam * F)
    U = rng.poisson(lam * (1 - F))
    N = C + U
    pt = gp.point(C, F, hp["a"], hp["b"])
    size, p = gp.nb_predictive_known(C, F, hp["a"], hp["b"])
    lo, hi, lvl = nb_interval(size, p)
    cov_stats, covered = coverage_stats(U, lo, hi, lvl)
    out_bias = bias_stats(pt, N, C)
    # coverage of the interval against the nominal 0.90 (under the TRUE model the level is not exact)
    cov_stats["coverage_vs_0.90"] = cov_stats["coverage"] - 0.90
    bounds = {"share_at_lower": float(hp["at_lower"].mean()), "share_at_upper": float(hp["at_upper"].mean()),
              "share_m_floored": float(hp["m_floored"].mean()),
              "mean_a_hat": float(hp["a"].mean()), "median_a_hat": float(np.median(hp["a"])),
              "true_a": a}
    return out_bias, cov_stats, c0_stats(C, covered, lvl, lo, hi), bounds


# ---------- check 4 (Section 4 code path) ----------
def sim_check4(F_t, m, a, drift, over, rng, R=R4):
    b = a / m
    sigma = SIGMA_DRIFT if drift else 0.0
    phi_est = PHI_OVER if over else gp.PHI_POISSON
    cov = np.zeros(R, dtype=bool)
    for r in range(R):
        c_ref = rng.poisson(rng.gamma(a, 1.0 / b, len(F_REF)) * F_REF)
        lam = rng.gamma(a, 1.0 / b)
        F_act = min(F_t * np.exp(-rng.normal(0, sigma) + 0.5 * sigma ** 2), 1.0) if drift else F_t
        C = rng.poisson(lam * F_act)
        mu = lam * (1 - F_act)
        if over and mu > 0:
            U = rng.negative_binomial(PHI_OVER, PHI_OVER / (PHI_OVER + mu))
        else:
            U = rng.poisson(mu) if not over else 0
        N = C + U
        z0 = rng.standard_normal(B)
        zi = rng.standard_normal((B, len(F_REF) + 1))
        eps = S_LOG * (RHO * z0[:, None] + np.sqrt(1 - RHO ** 2) * zi)
        fb_ref = np.minimum(F_REF * np.exp(eps[:, :-1]), 1.0)
        fb_t = np.minimum(F_t * np.exp(eps[:, -1]), 1.0)
        hp = gp.hyperparams(c_ref, fb_ref)
        d = gp.predictive_draws(C, fb_t, hp["a"], hp["b"], sigma, phi_est, rng)
        q05, q95 = np.percentile(d, [5, 95])
        cov[r] = (q05 <= N) and (N <= q95)
    c = float(cov.mean())
    return {"coverage": c, "mc_se": float(np.sqrt(c * (1 - c) / R)), "R": R, "pass": bool(c >= 0.85)}


# ---------- check 5 ----------
def check5():
    Cs = np.arange(0, 1001, dtype=float)
    res = {"limit1_a_b_1e-9": [], "limit2_b_1e9": []}
    ok = True
    for F in [0.05, 0.264, 0.508, 0.9, 0.99]:
        pt = gp.point(Cs, F, 1e-9, 1e-9)
        ref = Cs / F
        rel_floor = np.abs(pt - ref) / np.maximum(ref, 1.0)  # C = 0: denominator 1 (ref is 0)
        rel_pos = np.abs(pt - ref)[1:] / ref[1:]
        r = {"F": F, "max_rel_diff_C>=1": float(rel_pos.max()), "max_diff_at_C0": float(abs(pt[0] - ref[0])),
             "max_rel_floor1": float(rel_floor.max()), "pass": bool(max(rel_pos.max(), rel_floor.max()) < 1e-6)}
        ok &= r["pass"]
        res["limit1_a_b_1e-9"].append(r)
    for m in [0.1, 1.0, 6.0, 50.0]:
        for F in [0.05, 0.264, 0.508, 0.9, 0.99]:
            b = 1e9
            pt = gp.point(Cs, F, m * b, b)
            ref = Cs + (1 - F) * m
            rel = np.abs(pt - ref) / ref
            r = {"m": m, "F": F, "max_rel_diff": float(rel.max()), "pass": bool(rel.max() < 1e-6)}
            ok &= r["pass"]
            res["limit2_b_1e9"].append(r)
    return {"pass": bool(ok), "tolerance": 1e-6, "C_range": [0, 1000],
            "note": "C = 0 in limit 1: reference C/F = 0, so relative difference uses denominator max(ref, 1)",
            "configs": res}


def main():
    t_start = time.time()
    out = {"seed0": SEED0, "n_rep_checks_1_3": N_REP, "R4": R4, "B": B,
           "maturity_curve": {"F0": F0, "tau": TAU, "form": "F0+(1-F0)(1-exp(-h/tau))/(1-exp(-36/tau))",
                              "F_at_ref_ages_12_to_35": [round(float(x), 4) for x in F_REF]},
           "check4_design": {"s_log": S_LOG, "rho": RHO, "sigma_drift": SIGMA_DRIFT, "phi_over": PHI_OVER}}
    idx = 0
    c1, c2, c3 = [], [], []
    for F in F_GRID:
        for m in M_GRID:
            for a in A_GRID:
                cfg = {"F": F, "prior_mean": m, "a": a, "b": a / m}
                bs, cv, c0 = sim_known(F, m, a, rng_for(1, idx))
                c1.append({**cfg, "bias": bs, "coverage": cv,
                           "pass": bool(bs["pass_marginal"] and bs["pass_conditional"] and cv["pass"])})
                c3.append({**cfg, "source": "known", **c0})
                bs, cv, c0, bd = sim_eb(F, m, a, rng_for(2, idx))
                c2.append({**cfg, "bias": bs, "coverage": cv, "bounds": bd,
                           "pass": bool(bs["pass_marginal"] and bs["pass_conditional"] and cv["pass"])})
                c3.append({**cfg, "source": "eb_staggered", **c0})
                idx += 1
                print(f"[check1/2] {idx}/27 done  {time.time() - t_start:.0f}s", flush=True)
    out["check1"] = {"pass": all(c["pass"] for c in c1), "n_fail": sum(not c["pass"] for c in c1), "configs": c1}
    out["check2"] = {"pass": all(c["pass"] for c in c2), "n_fail": sum(not c["pass"] for c in c2), "configs": c2}
    out["check3"] = {"pass": None, "status": "REPORTED (no pass rule in W5 Section 10)", "configs": c3}

    c4, idx = [], 0
    for drift in (False, True):
        for over in (False, True):
            for F in F_GRID:
                for m in M_GRID:
                    for a in A_GRID:
                        r = sim_check4(F, m, a, drift, over, rng_for(4, idx))
                        c4.append({"F": F, "prior_mean": m, "a": a, "drift": drift, "overdispersion": over, **r})
                        idx += 1
        print(f"[check4] {idx}/108 done  {time.time() - t_start:.0f}s", flush=True)
    out["check4"] = {"pass": all(c["pass"] for c in c4), "n_fail": sum(not c["pass"] for c in c4),
                     "min_coverage": min(c["coverage"] for c in c4), "configs": c4}
    out["check5"] = check5()
    out["runtime_seconds"] = time.time() - t_start

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))

    print("\n=== SUMMARY ===")
    for k in ("check1", "check2"):
        cs = out[k]["configs"]
        print(f"{k}: {'PASS' if out[k]['pass'] else 'FAIL'}  ({out[k]['n_fail']}/27 configs fail)  "
              f"max|z_marg|={max(abs(c['bias']['marginal']['z']) for c in cs):.2f}  "
              f"max|z_cond|={max(c['bias']['max_abs_z_conditional'] for c in cs):.2f}  "
              f"min(cov-level)={min(c['coverage']['coverage_minus_level'] for c in cs):+.4f}")
    print("check3: REPORTED")
    print(f"check4: {'PASS' if out['check4']['pass'] else 'FAIL'}  ({out['check4']['n_fail']}/108 fail)  "
          f"min coverage={out['check4']['min_coverage']:.3f}")
    print(f"check5: {'PASS' if out['check5']['pass'] else 'FAIL'}")
    print(f"runtime {out['runtime_seconds']:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
