"""W5: Gamma-Poisson (empirical Bayes) estimator for sparse and zero-count cohorts.

Implements prereg/W5_eb.md Sections 2 to 4 (and Section 14). Pure functions; no I/O.

Notation: C = count observed so far for the target cohort; F = maturity factor at its horizon;
reference cohorts give N_tilde = C_ref / F_ref. Prior lambda ~ Gamma(shape a, rate b).
"""

from __future__ import annotations

import numpy as np

A_MIN = 1.0          # prior shape lower bound (W5 Section 3.5)
M_FLOOR = 0.1        # floor on the prior mean (W5 Section 3.3)
PHI_POISSON = 1e6    # Step 4 sentinel meaning "no extra-Poisson arrival noise"


def hyperparams(c_ref, f_ref):
    """Empirical-Bayes (a, b) from reference cohorts, vectorized over a leading axis.

    c_ref: (..., K) observed counts of the reference cohorts at their own horizons.
    f_ref: (..., K) maturity factors at those horizons (point or one bootstrap draw).
    Returns dict of arrays: a, b, m, v_raw, v, at_lower, at_upper, m_floored.
    """
    c_ref = np.asarray(c_ref, dtype=float)
    f_ref = np.asarray(f_ref, dtype=float)
    n_t = c_ref / f_ref
    m = n_t.mean(axis=-1)
    m_floored = m < M_FLOOR
    m = np.where(m_floored, M_FLOOR, m)
    v_raw = n_t.var(axis=-1, ddof=1)
    v = v_raw - m * (1.0 / f_ref).mean(axis=-1)
    v_lo, v_hi = (0.1 * m) ** 2, m ** 2 / A_MIN
    at_lower, at_upper = v <= v_lo, v >= v_hi
    v = np.clip(v, v_lo, v_hi)
    return {"a": m ** 2 / v, "b": m / v, "m": m, "v_raw": v_raw, "v": v,
            "at_lower": at_lower, "at_upper": at_upper, "m_floored": m_floored}


def point(c, f, a, b):
    """Posterior predictive mean of the eventual count: C + (1 - F)(C + a) / (F + b)."""
    return c + (1.0 - f) * (c + a) / (f + b)


def predictive_draws(c, f_b, a_b, b_b, sigma, phi, rng):
    """W5 Section 4: B predictive draws of N = C + U for one target cell.

    f_b: (B,) bootstrap maturity factors at the target horizon.
    a_b, b_b: (B,) hyperparameters recomputed with the same bootstrap draw.
    sigma: drift scale kappa_s(h) * |stale_s(h)| (0 switches drift off).
    phi: arrival dispersion (>= PHI_POISSON means Poisson).
    """
    f_b = np.asarray(f_b, dtype=float)
    B = f_b.shape[0]
    if sigma > 0:
        e = rng.normal(0.0, sigma, B)
        f_p = np.minimum(f_b * np.exp(-e + 0.5 * sigma ** 2), 1.0)
    else:
        f_p = np.minimum(f_b, 1.0)
    lam = rng.gamma(shape=a_b + c, scale=1.0 / (b_b + f_p))
    mean_u = lam * (1.0 - f_p)
    if phi >= PHI_POISSON:
        u = rng.poisson(mean_u)
    else:
        # negative binomial with mean mean_u and size phi: success prob phi / (phi + mean)
        p = phi / (phi + np.maximum(mean_u, 1e-300))
        u = np.where(mean_u > 0, rng.negative_binomial(phi, p), 0)
    return c + u


def nb_predictive_known(c, f, a, b):
    """U | C under known (a, b, F) without extra arrival noise: NegBin(size a + C, p = (b + F)/(b + 1))."""
    return a + c, (b + f) / (b + 1.0)
