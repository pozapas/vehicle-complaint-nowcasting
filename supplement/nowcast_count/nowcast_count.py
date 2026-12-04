"""Nowcast of the eventual complaint count for one incident month.

Implements the chain ladder (Equation 7 of the paper, with its three-part
interval) and the Gamma-Poisson estimator, plus the rule that picks
between them. See SPEC.md and README.md. Uses NumPy and pandas only.
"""
import json
import numbers
import os

import numpy as np
import pandas as pd

STREAMS = ("all", "Y0", "Y1", "Y2", "Y3", "severe")
ESTIMATORS = ("auto", "chain_ladder", "gamma_poisson")
MAX_H = 36
QUANTILE_LEVELS = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)
MIN_COUNT_HORIZONS = (0, 1, 2, 3, 6, 12)

NOTE_Y3 = (
    "Gamma-Poisson estimator recommended for the fatality stream (relative WIS "
    "0.745 against the chain ladder). The pre-specified benchmark rule ranks the "
    "Bayesian NobBS model ahead by 0.001 in pooled WIS (0.363 against 0.364); "
    "that model needs R and JAGS and is in analysis/22_bayes_benchmark.R."
)
NOTE_ZERO = "zero count: the chain ladder returns 0 with a zero-width interval"
NOTE_GP = ("for reading the level of a sparse stream, not as a monitoring "
           "input (it understates surges)")
NOTE_OUTSIDE = "the count is treated as complete (36-month horizon)"
NOTE_MIN = ("expected count below the minimum for a reliable chain-ladder "
            "interval at this horizon")

_DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_CACHE = {}


def _load(data_dir):
    """Load the data files once per folder and keep them in memory."""
    key = os.path.abspath(data_dir if data_dir is not None else _DEFAULT_DIR)
    if key not in _CACHE:
        factors = pd.read_csv(os.path.join(key, "factors.csv"))
        f_hat = {}
        for s, grp in factors.groupby("stream"):
            arr = np.full(MAX_H + 1, np.nan)
            arr[grp["h"].to_numpy(int)] = grp["F_hat"].to_numpy(float)
            f_hat[s] = arr
        with np.load(os.path.join(key, "F_boot.npz")) as z:
            f_boot = {s: np.asarray(z[s], float) for s in z.files}
        with open(os.path.join(key, "params.json"), "r", encoding="utf-8") as fh:
            params = json.load(fh)
        with np.load(os.path.join(key, "gp_prior.npz")) as z:
            prior = {}
            for s in STREAMS:
                prior[s] = {
                    "a": float(z[s + "_a"]), "b": float(z[s + "_b"]),
                    "a_b": np.asarray(z[s + "_a_b"], float),
                    "b_b": np.asarray(z[s + "_b_b"], float),
                }
        _CACHE[key] = {"f_hat": f_hat, "f_boot": f_boot,
                       "params": params, "prior": prior}
    return _CACHE[key]


def _as_int(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("%s must be an integer, got %r" % (name, value))
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and float(value).is_integer():
        return int(value)
    raise ValueError("%s must be an integer, got %r" % (name, value))


def _validate(partial_count, severity, months_since_incident, level,
              estimator, draws):
    c = _as_int(partial_count, "partial_count")
    if c < 0:
        raise ValueError("partial_count must be non-negative, got %r" % (partial_count,))
    h = _as_int(months_since_incident, "months_since_incident")
    if h < 0:
        raise ValueError("months_since_incident must be >= 0, got %r" % (months_since_incident,))
    if not isinstance(severity, str):
        raise ValueError("severity must be one of %s, got %r" % (list(STREAMS), severity))
    stream = severity
    if stream not in STREAMS:
        low = {s.lower(): s for s in STREAMS}
        stream = low.get(severity.lower())
    if stream is None:
        raise ValueError("severity must be one of %s, got %r" % (list(STREAMS), severity))
    if (isinstance(level, (bool, np.bool_)) or not isinstance(level, numbers.Real)
            or not 0.0 < float(level) < 1.0):
        raise ValueError("level must be between 0 and 1 (exclusive), got %r" % (level,))
    if estimator not in ESTIMATORS:
        raise ValueError("estimator must be one of %s, got %r" % (list(ESTIMATORS), estimator))
    n = _as_int(draws, "draws")
    if n < 1000:
        raise ValueError("draws must be at least 1000, got %r" % (draws,))
    return c, stream, h, float(level), n


def _count_draws(mean, phi, sentinel, rng):
    """Poisson (phi >= sentinel) or negative binomial draws with the given means."""
    mean = np.asarray(mean, float)
    out = np.zeros(mean.shape)
    pos = mean > 1e-12
    if not pos.any():
        return out
    m = mean[pos]
    if phi >= sentinel:
        out[pos] = rng.poisson(m)
    else:
        p = np.clip(phi / (phi + m), 1e-12, 1 - 1e-12)
        out[pos] = rng.negative_binomial(phi, p)
    return out


def _chain_ladder(c, fb_h, sigma, phi, sentinel, n, rng):
    fb = np.tile(fb_h, int(np.ceil(n / fb_h.size)))[:n]
    nj = c / fb
    if sigma > 0:
        z = rng.standard_normal(n)
        nj = nj * np.exp(z * sigma - sigma ** 2 / 2)
    u = np.maximum(nj - c, 0.0)
    return c + _count_draws(u, phi, sentinel, rng)


def _gamma_poisson(c, fb_h, a_b, b_b, sigma, phi, sentinel, n, rng):
    reps = int(np.ceil(n / fb_h.size))
    fj = np.tile(fb_h, reps)[:n]
    aj = np.tile(a_b, reps)[:n]
    bj = np.tile(b_b, reps)[:n]
    if sigma > 0:
        e = rng.normal(0.0, sigma, n)
        fj = np.minimum(fj * np.exp(-e + sigma ** 2 / 2), 1.0)
    else:
        fj = np.minimum(fj, 1.0)
    lam = rng.gamma(aj + c, 1.0 / (bj + fj))
    m = lam * (1.0 - fj)
    return c + _count_draws(np.where(m > 0, m, 0.0), phi, sentinel, rng)


def nowcast_count(partial_count, severity, months_since_incident, level=0.90,
                  estimator="auto", draws=100_000, seed=None, data_dir=None):
    """Return the adjusted count and predictive interval for one incident month.

    See README.md for the meaning of the arguments and of the returned keys.
    """
    c, s, h, level, n = _validate(partial_count, severity, months_since_incident,
                                  level, estimator, draws)
    flags = {"zero_count": c == 0, "horizon_outside_table": h > MAX_H,
             "below_min_count": False, "min_count_threshold": None}
    notes = []

    if h > MAX_H:
        notes.append(NOTE_OUTSIDE)
        return {"adjusted_count": float(c), "median": float(c),
                "interval": (float(c), float(c)), "level": level,
                "quantiles": {q: float(c) for q in QUANTILE_LEVELS},
                "maturity_factor": 1.0, "estimator_used": "none",
                "flags": flags, "notes": notes}

    d = _load(data_dir)
    params = d["params"]
    f = float(d["f_hat"][s][h])
    fb_h = d["f_boot"][s][:, h]
    phi = float(params["phi"][s])
    sentinel = float(params["phi_poisson_sentinel"])
    kappa = float(params["kappa"].get("%s|%d" % (s, h), 0.0))
    sigma = kappa * abs(float(params["stale"][s][h]))

    # minimum expected count for the chain ladder
    h_star = max(x for x in MIN_COUNT_HORIZONS if x <= h)
    thr = int(params["min_count_chain_ladder"].get("%s|%d" % (s, h_star), 0))
    flags["min_count_threshold"] = thr
    if thr > 0 and c / f < thr:
        flags["below_min_count"] = True
        notes.append(NOTE_MIN)

    if estimator == "auto":
        if s == "Y3":
            used = "gamma_poisson"
            notes.append(NOTE_Y3)
        elif c == 0:
            used = "gamma_poisson"
            notes.append(NOTE_ZERO)
        else:
            used = "chain_ladder"
    else:
        used = estimator

    rng = np.random.default_rng(seed)
    if used == "chain_ladder":
        point = c / f
        sample = _chain_ladder(c, fb_h, sigma, phi, sentinel, n, rng)
    else:
        pr = d["prior"][s]
        point = c + (1.0 - f) * (c + pr["a"]) / (f + pr["b"])
        sample = _gamma_poisson(c, fb_h, pr["a_b"], pr["b_b"], sigma, phi,
                                sentinel, n, rng)
        notes.append(NOTE_GP)

    qs = {q: float(np.percentile(sample, 100.0 * q)) for q in QUANTILE_LEVELS}
    lo, hi = np.percentile(sample, [100.0 * (1 - level) / 2, 100.0 * (1 + level) / 2])
    return {"adjusted_count": float(point), "median": qs[0.50],
            "interval": (float(lo), float(hi)), "level": level,
            "quantiles": qs, "maturity_factor": f, "estimator_used": used,
            "flags": flags, "notes": notes}
