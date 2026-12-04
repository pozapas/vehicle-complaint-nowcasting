"""W10 Section 7: simulation check of M4, plus the shared W10 statistic and chart code.

    python analysis/18_monitoring_sim.py

Implements prereg/W10_detection.md (frozen), Section 7 with the Section 13 corrections and
Amendment 1 (discrete-limited calibration rule, CUSUM bracket [0, 50]).
Code checks that must pass before 19_monitoring.py runs on real streams:
  1. z_A(h) = z_N(h) to machine precision for h = 0..3 on every simulated month;
  2. calibration within 2 percent of the target rate (1/120) for every calibratable chart-arm;
  3. the statistic code reproduces results/tables/case_z_traces.csv (naive = U on z(0),
     naive_matched = E on z(0), nowcast = N on z(0)) to 1e-9 for every row and column.
Also checked: the multi-horizon statistic restricted to h = 0 reproduces z(0) for every arm.

Outputs to results/extended/w10/: sim_checks.json (all_checks_passed), sim_m4_thresholds.csv,
sim_m4_detection.csv. 19_monitoring.py imports the functions below and refuses to run unless
sim_checks.json has all_checks_passed = true.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
from common import (D_CAP, PARQUET, RESULTS_EXT, ROOT, T_CUTOFF, p_to_str,  # noqa: E402
                    str_to_p, write_json)
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w10")
T0 = cl.T0_FLOOR
SCAN_FIRST = str_to_p("2005-01")
SCAN_LAST = str_to_p("2023-06")
TSTARS = np.arange(SCAN_FIRST, SCAN_LAST + 1)
NT = len(TSTARS)                     # 222 monitored months
SIM_FIRST = str_to_p("1999-01")      # Section 13 item 3
N_SIM_MONTHS = SCAN_LAST - SIM_FIRST + 1   # 294
H_MAX = 3
NK = 5
TARGET = 1.0 / 120.0
TOL = 0.02                          # |rate / target - 1| <= 0.02
CHARTS = ("R1", "R2", "CUSUM", "EWMA")
INPUTS = ("z0", "MH")
ARMS = ("U", "E", "A", "N")
NOMINAL = {"R1": 3.0, "R2": 3.0, "CUSUM": 5.0, "EWMA": 3.0}
CUSUM_K = 0.5
EWMA_LAM = 0.2
BRACKET_THR = (0.0, 20.0)
BRACKET_SHIFT = (-20.0, 20.0)
BRACKET_CUSUM = (0.0, 50.0)          # Amendment 1 item 3
MAX_BISECT = 100


def series_key(inp, arm):
    """z(0) of arm A is the z(0) of arm N (identity of Section 3); one stored series."""
    if inp == "z0" and arm == "A":
        return "z0_N"
    return f"{inp}_{arm}"


SERIES = ("z0_U", "z0_E", "z0_N", "MH_U", "MH_E", "MH_A", "MH_N")


def load_mod(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"),
                                                  os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- data
def load_real():
    """Consumer frame, severe mask, national severe triangle and the F_hat(T*) map (as 05)."""
    cs = load_mod("05_case_studies")
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    sev_mask = (cons["severity"].to_numpy() >= 1)
    sev_tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=T0, mask=sev_mask)
    Fmap = cs.pooled_F_by_cutoff(sev_tri, list(TSTARS))
    Fmat = np.stack([Fmap[int(t)] for t in TSTARS])          # (NT, 37)
    return cs, cons, sev_mask, sev_tri, Fmat


# --------------------------------------------------------------------------- statistics
def _gather_index(t0c):
    """Row/column indices of current and base-cohort cells for every T* (h = 0..3, k = 1..5)."""
    h = np.arange(H_MAX + 1)
    k = np.arange(1, NK + 1)
    r_cur = TSTARS[:, None] - h[None, :] - t0c                       # (NT, 4)
    r_b = (TSTARS[:, None, None] - h[None, :, None] - 12 * k[None, None, :]) - t0c   # (NT,4,5)
    c_u = np.minimum(h[:, None] + 12 * k[None, :], D_CAP)            # (4, 5) age at T*, capped
    c_e = np.broadcast_to(h[:, None], (H_MAX + 1, NK))
    return r_cur, r_b, c_u, c_e


def _floor_sd(B):
    """mean and sample sd over k (last axis), sd floored at sqrt(max(mu, 1))."""
    mu = B.mean(axis=-1)
    sd = np.maximum(B.std(axis=-1, ddof=1), np.sqrt(np.maximum(mu, 1.0)))
    return mu, sd


def _mh(cur, B, Fh, arm, H):
    """Multi-horizon count-unit statistic over h = 0..H (Section 3 with Section 13 item 2).

    cur (..., 4) partial counts C(T*-h, h); B (..., 4, 5) baseline values B_{k,h};
    Fh (..., 4) F_hat(h) at T*. Returns (stat, baseline-sum used for the monitored rule).
    """
    cur = cur[..., : H + 1]
    B = B[..., : H + 1, :]
    F = Fh[..., : H + 1]
    mu_h = B.mean(axis=-1)                                           # (..., H+1)
    if arm in ("U", "E"):
        S = B.sum(axis=-2)                                           # (..., 5)
        V = np.maximum(S.var(axis=-1, ddof=1), np.maximum(mu_h, 1.0).sum(axis=-1))
        stat = (cur.sum(axis=-1) - S.mean(axis=-1)) / np.sqrt(V)
    elif arm == "N":
        S = B.sum(axis=-2)
        V = np.maximum(S.var(axis=-1, ddof=1), np.maximum(mu_h, 1.0).sum(axis=-1))
        num = (cur / F).sum(axis=-1) - mu_h.sum(axis=-1)
        stat = num / np.sqrt(V + (mu_h * (1.0 / F - 1.0)).sum(axis=-1))
    elif arm == "A":
        S = (F[..., :, None] * B).sum(axis=-2)
        V = np.maximum(S.var(axis=-1, ddof=1), (F ** 2 * np.maximum(mu_h, 1.0)).sum(axis=-1))
        num = cur.sum(axis=-1) - (F * mu_h).sum(axis=-1)
        stat = num / np.sqrt(V + (mu_h * F * (1.0 - F)).sum(axis=-1))
    else:
        raise ValueError(arm)
    return stat, S.sum(axis=-1)


def compute_stats(C, t0c, Fmat, extras=False):
    """All W10 inputs from cumulative triangles.

    C: (n, n_t, 37) cumulative counts C(t, d) for cohorts t0c..; only cells with t + d <= T*
    are read at T* (current cohort at its own delay h; base cohorts at delay <= their age).
    Returns dict of (NT, n) arrays: the seven series in SERIES and their monitored masks
    'm_<key>'. With extras=True also the h-level pieces used by the checks.
    """
    r_cur, r_b, c_u, c_e = _gather_index(t0c)
    hcol = np.arange(H_MAX + 1)
    cur = C[:, r_cur, hcol[None, :]]                                 # (n, NT, 4)
    BU = C[:, r_b, c_u[None, :, :]]                                  # (n, NT, 4, 5)
    BE = C[:, r_b, c_e[None, :, :]]
    Fu = Fmat[np.arange(NT)[:, None, None], c_u[None, :, :]]         # (NT, 4, 5)
    BN = BU / Fu[None]
    Fh = Fmat[:, : H_MAX + 1][None]                                  # (1, NT, 4)
    Fh = np.broadcast_to(Fh, cur.shape)

    out = {}
    # single-horizon z(0)
    mu, sd = _floor_sd(BU[..., 0, :])
    out["z0_U"] = (cur[..., 0] - mu) / sd
    out["m_z0_U"] = BU[..., 0, :].sum(axis=-1) >= 1.0
    mu, sd = _floor_sd(BE[..., 0, :])
    out["z0_E"] = (cur[..., 0] - mu) / sd
    out["m_z0_E"] = BE[..., 0, :].sum(axis=-1) >= 1.0
    mu, sd = _floor_sd(BN[..., 0, :])
    f0 = Fh[..., 0]
    out["z0_N"] = (cur[..., 0] / f0 - mu) / np.sqrt(sd ** 2 + mu * (1.0 / f0 - 1.0))
    out["m_z0_N"] = BN[..., 0, :].sum(axis=-1) >= 1.0
    # multi-horizon
    for arm, B in (("U", BU), ("E", BE), ("N", BN), ("A", BN)):
        st, bs = _mh(cur, B, Fh, arm, H_MAX)
        out[f"MH_{arm}"] = st
        out[f"m_MH_{arm}"] = bs >= 1.0

    if extras:
        # z_A(h) and z_N(h) at every horizon, computed by their own formulas
        muN, sdN = _floor_sd(BN)                                     # (n, NT, 4)
        out["zA_h"] = (cur - Fh * muN) / np.sqrt(Fh ** 2 * sdN ** 2 + muN * Fh * (1.0 - Fh))
        out["zN_h"] = (cur / Fh - muN) / np.sqrt(sdN ** 2 + muN * (1.0 / Fh - 1.0))
        # MH at H = 0 for every arm (self-test against z(0))
        for arm, B in (("U", BU), ("E", BE), ("N", BN), ("A", BN)):
            out[f"MH0_{arm}"] = _mh(cur, B, Fh, arm, 0)[0]
        out["zA0"] = out["zA_h"][..., 0]
        # pieces for the case_z_traces regression
        out["cur0"] = cur[..., 0]
        out["nowcast0"] = cur[..., 0] / f0
        for arm, B in (("naive", BU), ("naive_matched", BE), ("nowcast", BN)):
            m_, s_ = _floor_sd(B[..., 0, :])
            if arm == "nowcast":
                s_ = np.sqrt(s_ ** 2 + m_ * (1.0 / f0 - 1.0))
            out[f"mu_{arm}"] = m_
            out[f"sd_{arm}"] = s_
        out["cur"] = cur
    # (NT, n) layout for the charts
    return {k: (np.ascontiguousarray(np.moveaxis(v, 0, 1)) if v.ndim >= 2 else v)
            for k, v in out.items()}


# --------------------------------------------------------------------------- charts
def run_chart(x, m, chart, thr, shift=0.0):
    """Alarm matrix (NT, n) for one chart. x, m: (NT, n). Input used is x - shift.

    Unmonitored months: no alarm, CUSUM/EWMA state carried, R2 run count reset (13.4).
    All states start at 0 in the first month.
    """
    T, n = x.shape
    if chart == "R1":
        return m & ((x - shift) > thr)
    al = np.zeros((T, n), dtype=bool)
    if chart == "R2":
        exc = m & ((x - shift) > thr)
        run = np.zeros(n, dtype=np.int16)
        for t in range(T):
            run = (run + 1) * exc[t]
            a = run >= 2
            al[t] = a
            run[a] = 0
        return al
    s = np.zeros(n)
    if chart == "CUSUM":
        kk = shift + CUSUM_K
        for t in range(T):
            new = s + x[t] - kk
            np.maximum(new, 0.0, out=new)
            s = np.where(m[t], new, s)
            a = s > thr
            al[t] = a
            s[a] = 0.0
        return al
    if chart == "EWMA":
        lim = thr * np.sqrt(EWMA_LAM / (2.0 - EWMA_LAM))
        for t in range(T):
            new = EWMA_LAM * (x[t] - shift) + (1.0 - EWMA_LAM) * s
            np.maximum(new, 0.0, out=new)
            s = np.where(m[t], new, s)
            a = s > lim
            al[t] = a
            s[a] = 0.0
        return al
    raise ValueError(chart)


def chart_params(arm, chart, value):
    """(thr, shift) for a calibrated value: U is calibrated by a shift at the nominal threshold."""
    if arm == "U":
        return NOMINAL[chart], value
    return value, 0.0


def alarm_rate(x, m, chart, arm, value, sel=None):
    thr, shift = chart_params(arm, chart, value)
    al = run_chart(x, m, chart, thr, shift)
    den = m if sel is None else (m & sel)
    num = al if sel is None else (al & sel)
    return num.sum() / max(den.sum(), 1)


def bracket_for(chart, arm):
    """Section 5 brackets; CUSUM H bracket widened to [0, 50] by Amendment 1 item 3."""
    if arm == "U":
        return BRACKET_SHIFT
    return BRACKET_CUSUM if chart == "CUSUM" else BRACKET_THR


def discrete_limited_test(res, target):
    """Amendment 1 item 2 operational test for a 'discrete_limited' result."""
    lo, hi = res["final_bracket"]
    r_lo, r_hi = res["rate_at_final_bracket"]
    return bool((hi - lo) <= 1e-9 * max(1.0, abs(res["value"]))
                and r_lo > (1 + TOL) * target and r_hi < (1 - TOL) * target
                and res["value"] == hi and res["rate"] <= target)


def calibrate(x, m, chart, arm, target, sel=None):
    """Bisection (Section 5; brackets per bracket_for) with the Amendment 1 discrete-limited rule.

    Returns dict(value, rate, status, iters). status: 'ok' (rate within 2 percent),
    'discrete_limited' (bracket straddles the target but the rate jumps across the band; the
    returned value is the final-bracket end whose rate does not exceed the target, i.e. the
    smallest threshold or shift with rate <= target), 'not_calibratable' (no root in the
    bracket), or 'tolerance_not_reached' (discrete-limited test failed: a coding error).
    """
    lo, hi = bracket_for(chart, arm)
    f = lambda v: alarm_rate(x, m, chart, arm, v, sel)   # noqa: E731  non-increasing in v
    r_lo, r_hi = f(lo), f(hi)
    within = lambda r: abs(r / target - 1.0) <= TOL       # noqa: E731
    if within(r_lo):
        return {"value": lo, "rate": r_lo, "status": "ok", "iters": 0}
    if within(r_hi):
        return {"value": hi, "rate": r_hi, "status": "ok", "iters": 0}
    if not (r_lo > target > r_hi):
        return {"value": None, "rate": None, "status": "not_calibratable", "iters": 0,
                "rate_at_bracket": [float(r_lo), float(r_hi)], "bracket": [lo, hi]}
    it = 0
    for it in range(1, MAX_BISECT + 1):
        mid = 0.5 * (lo + hi)
        r = f(mid)
        if within(r):
            return {"value": mid, "rate": r, "status": "ok", "iters": it}
        if r > target:
            lo, r_lo = mid, r
        else:
            hi, r_hi = mid, r
        if hi - lo <= 1e-12 * max(1.0, abs(hi)):
            break
    res = {"value": hi, "rate": float(r_hi), "iters": it, "final_bracket": [lo, hi],
           "rate_at_final_bracket": [float(r_lo), float(r_hi)]}
    res["status"] = "discrete_limited" if discrete_limited_test(res, target) else "tolerance_not_reached"
    return res


def first_in_window(al, start, width=12):
    """Offset (0..width-1) of the first alarm in [start, start + width - 1] per column; -1 if none."""
    n = al.shape[1]
    idx = start[None, :] + np.arange(width)[:, None]
    ok = idx < al.shape[0]
    w = al[np.minimum(idx, al.shape[0] - 1), np.arange(n)[None, :]] & ok
    anyw = w.any(axis=0)
    first = np.argmax(w, axis=0)
    first[~anyw] = -1
    return first


def attributable(inj_first, unj_first):
    """Detection at m with no uninjected alarm in [onset, m] (Section 6)."""
    return (inj_first >= 0) & ((unj_first < 0) | (unj_first > inj_first))


# --------------------------------------------------------------------------- injection helper
def surge_means(base_mu, shape, delta=2.0):
    """Extra intensity for k = 1..12 (k = 1 is the onset month), Section 6 / 13 item 7.

    base_mu (..., 12) in-control means of the 12 injected cohorts.
    """
    k = np.arange(1, 13)
    g = np.ones(12) if shape == "step" else np.where(k <= 6, k / 6.0, 1.0)
    return delta * np.maximum(base_mu, 1.0) * g


def nested_thin(rng, n2):
    """Nested binomial thinning of delta = 2 counts: delta = 1 keeps 0.5, delta = 0.5 keeps 0.25.

    Returns counts by thinning level (level 0.5, level 1 only, level 2 only); delta = 0.5 uses
    level 0.5, delta = 1 levels 0.5 + 1, delta = 2 all three.
    """
    n1 = rng.binomial(n2, 0.5)
    n05 = rng.binomial(n1, 0.5)
    return n05, n1 - n05, n2 - n1


# --------------------------------------------------------------------------- Section 7
SEC7_MU = (2.0, 5.0, 20.0)
SEC7_PHI = (0.5, 2.0, 10.0, 1e6)
SEC7_DELAY = ("drift", "fixed")
SEC7_N = 500
SEC7_SEED = 20261133
SHAPES = ("step", "ramp")
DELTAS = (0.5, 1.0, 2.0)


def nb_draw(rng, mu, phi, size):
    """Var(N) = mu + mu^2 / phi via the gamma-Poisson mixture; mu = 0 gives N = 0."""
    mu = np.broadcast_to(np.asarray(mu, dtype=float), size)
    lam = rng.gamma(phi, 1.0, size=size) * (mu / phi)
    return rng.poisson(lam)


def multinomial_rows(rng, N, pmf):
    """N (n, n_t) totals, pmf (n_t, 37) -> counts (n, n_t, 37)."""
    n, n_t = N.shape
    out = np.zeros((n, n_t, D_CAP + 1), dtype=np.float64)
    for t in range(n_t):
        out[:, t, :] = rng.multinomial(N[:, t], pmf[t])
    return out


def run_section7(Fmat, sev_tri, log):
    rows_thr, rows_det = [], []
    max_dev = 0.0
    max_rel = 0.0
    max_dev_mh0 = 0.0
    cal_fail, not_cal = [], []
    # national empirical delay pmf of each cohort 1999-01..2023-06 (valid delay <= 36)
    nat = sev_tri[SIM_FIRST - T0: SCAN_LAST - T0 + 1, :]
    pmf_drift = nat / nat.sum(axis=1, keepdims=True)
    fixed = nat.sum(axis=0)
    pmf_fixed = np.tile(fixed / fixed.sum(), (N_SIM_MONTHS, 1))
    rng = np.random.default_rng(SEC7_SEED)
    for drift in SEC7_DELAY:
        pmf = pmf_drift if drift == "drift" else pmf_fixed
        for mu in SEC7_MU:
            for phi in SEC7_PHI:
                t_cell = time.time()
                N = nb_draw(rng, mu, phi, (SEC7_N, N_SIM_MONTHS))
                tri = multinomial_rows(rng, N, pmf)
                onset = rng.integers(109, 270 + 1, size=SEC7_N)      # 1-based month of history
                o_idx = onset - 1                                    # cohort index (0-based)
                # surge complaints (delta = 2 Poisson, nested thinning), per shape
                inj = {}
                for shape in SHAPES:
                    means = surge_means(np.full(12, mu), shape)
                    n2 = rng.poisson(np.broadcast_to(means, (SEC7_N, 12)))
                    lv = [np.zeros((SEC7_N, 12, D_CAP + 1)) for _ in range(3)]
                    for kk in range(12):
                        c_idx = o_idx + kk
                        for i in range(SEC7_N):
                            cnt = rng.multinomial(n2[i, kk], pmf[c_idx[i]])
                            a, b, c = nested_thin(rng, cnt)
                            lv[0][i, kk] = a
                            lv[1][i, kk] = b
                            lv[2][i, kk] = c
                    inj[shape] = lv
                C = np.cumsum(tri, axis=2)
                st = compute_stats(C, SIM_FIRST, Fmat, extras=True)
                dev = np.abs(st["zA_h"] - st["zN_h"])
                max_dev = max(max_dev, float(dev.max()))
                max_rel = max(max_rel, float((dev / np.maximum(1.0, np.abs(st["zN_h"]))).max()))
                for arm, key in (("U", "z0_U"), ("E", "z0_E"), ("N", "z0_N"), ("A", "zA0")):
                    max_dev_mh0 = max(max_dev_mh0,
                                      float(np.abs(st[f"MH0_{arm}"] - st[key]).max()))
                # calibrate on the in-control histories
                thr = {}
                for inp in INPUTS:
                    for chart in CHARTS:
                        for arm in ARMS:
                            key = series_key(inp, arm)
                            res = calibrate(st[key], st["m_" + key], chart, arm, TARGET)
                            thr[(inp, chart, arm)] = res
                            nom = alarm_rate(st[key], st["m_" + key], chart, "E",
                                             NOMINAL[chart]) if arm == "U" else None
                            rows_thr.append({"delay_pmf": drift, "mu": mu, "phi": phi,
                                             "input": inp, "chart": chart, "arm": arm,
                                             "value": res["value"], "rate": res["rate"],
                                             "status": res["status"], "iters": res["iters"],
                                             "U_nominal_rate": nom,
                                             "bracket_lo": (res.get("final_bracket") or [None, None])[0],
                                             "bracket_hi": (res.get("final_bracket") or [None, None])[1],
                                             "rate_bracket_lo_over_target": (
                                                 res["rate_at_final_bracket"][0] / TARGET
                                                 if "rate_at_final_bracket" in res else
                                                 (res["rate_at_bracket"][0] / TARGET
                                                  if "rate_at_bracket" in res else None)),
                                             "rate_bracket_hi_over_target": (
                                                 res["rate_at_final_bracket"][1] / TARGET
                                                 if "rate_at_final_bracket" in res else
                                                 (res["rate_at_bracket"][1] / TARGET
                                                  if "rate_at_bracket" in res else None))})
                            if res["status"] == "tolerance_not_reached":
                                cal_fail.append((drift, mu, phi, inp, chart, arm))
                            if res["status"] == "not_calibratable":
                                not_cal.append((drift, mu, phi, inp, chart, arm))
                # uninjected alarms in the onset window, then injected replays
                w0 = o_idx - (SCAN_FIRST - SIM_FIRST)                # T* index of onset
                unj = {}
                for key3, res in thr.items():
                    if res["value"] is None:
                        continue
                    inp, chart, arm = key3
                    key = series_key(inp, arm)
                    t_, s_ = chart_params(arm, chart, res["value"])
                    unj[key3] = first_in_window(run_chart(st[key], st["m_" + key], chart, t_, s_), w0)
                # U at nominal (descriptive)
                for inp in INPUTS:
                    for chart in CHARTS:
                        key = series_key(inp, "U")
                        unj[(inp, chart, "U_nominal")] = first_in_window(
                            run_chart(st[key], st["m_" + key], chart, NOMINAL[chart], 0.0), w0)
                ar = np.arange(SEC7_N)
                for shape in SHAPES:
                    lv = inj[shape]
                    for di, delta in enumerate(DELTAS):
                        add = sum(lv[j] for j in range(di + 1))       # (n, 12, 37)
                        tri2 = tri.copy()
                        for kk in range(12):
                            tri2[ar, o_idx + kk, :] += add[:, kk, :]
                        st2 = compute_stats(np.cumsum(tri2, axis=2), SIM_FIRST, Fmat, extras=True)
                        dev = np.abs(st2["zA_h"] - st2["zN_h"])
                        max_dev = max(max_dev, float(dev.max()))
                        max_rel = max(max_rel, float((dev / np.maximum(1.0, np.abs(st2["zN_h"]))).max()))
                        for key3, uf in unj.items():
                            inp, chart, arm = key3
                            if arm == "U_nominal":
                                key = series_key(inp, "U")
                                t_, s_ = NOMINAL[chart], 0.0
                            else:
                                key = series_key(inp, arm)
                                t_, s_ = chart_params(arm, chart, thr[key3]["value"])
                            jf = first_in_window(run_chart(st2[key], st2["m_" + key], chart, t_, s_), w0)
                            det = attributable(jf, uf)
                            d = jf[det].astype(float)
                            rows_det.append({"delay_pmf": drift, "mu": mu, "phi": phi,
                                             "shape": shape, "delta": delta, "input": inp,
                                             "chart": chart, "arm": arm, "n_histories": SEC7_N,
                                             "share_detected": float(det.mean()),
                                             "median_delay": float(np.median(d)) if d.size else None,
                                             "mean_delay": float(d.mean()) if d.size else None,
                                             "mean_delay_miss12": float(np.where(det, jf, 12).mean()),
                                             "share_uninjected_alarm_in_window": float((uf >= 0).mean())})
                log(f"    cell delay={drift} mu={mu} phi={phi:g}: {time.time() - t_cell:.1f}s")
    return (pd.DataFrame(rows_thr), pd.DataFrame(rows_det),
            {"max_abs_zA_minus_zN": max_dev, "max_rel_zA_minus_zN": max_rel,
             "max_abs_MH_h0_minus_z0": max_dev_mh0,
             "tolerance_not_reached": cal_fail, "not_calibratable": not_cal})


# --------------------------------------------------------------------------- regression check
def regression_check(cs, cons, sev_mask, Fmat):
    ref = pd.read_csv(os.path.join(ROOT, "results", "tables", "case_z_traces.csv"))
    make = cons["make"].astype(str).to_numpy()
    fam = cons["comp_family"].astype(str).to_numpy()
    cols = ["obs", "nowcast", "mu_naive", "sd_naive", "z_naive", "mu_naive_matched",
            "sd_naive_matched", "z_naive_matched", "mu_nowcast", "sd_nowcast", "z_nowcast"]
    keymap = {"obs": "cur0", "nowcast": "nowcast0"}
    zmap = {"z_naive": "z0_U", "z_naive_matched": "z0_E", "z_nowcast": "z0_N"}
    max_diff = {c: 0.0 for c in cols}
    n_rows = 0
    for case in cs.CASES:
        sub = ref[ref["case"] == case["name"]]
        if sub.empty:
            continue
        m = sev_mask & np.isin(fam, case["families"])
        if case["makes"]:
            m = m & np.isin(make, case["makes"])
        tri = cs.build_stream_triangle(cons, m)
        st = compute_stats(np.cumsum(tri, axis=1)[None], T0, Fmat, extras=True)
        for _, r in sub.iterrows():
            i = int(r["Tstar"]) - SCAN_FIRST
            n_rows += 1
            for c in cols:
                key = keymap.get(c, zmap.get(c, c))
                v = float(st[key][i, 0])
                max_diff[c] = max(max_diff[c], abs(v - float(r[c])))
    return {"rows_compared": n_rows, "rows_in_file": int(len(ref)),
            "max_abs_diff_by_column": max_diff,
            "pass": bool(n_rows == len(ref) and max(max_diff.values()) <= 1e-9)}


def main():
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    meta = require_frozen("W10_detection.md")
    logf = open(os.path.join(OUT, "sim_m4_run.log"), "w", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log("W10 Section 7: loading data and F_hat(T*) map ...")
    cs, cons, sev_mask, sev_tri, Fmat = load_real()
    log(f"  F_hat map: {Fmat.shape}, {time.time() - t_start:.1f}s")
    reg = regression_check(cs, cons, sev_mask, Fmat)
    log(f"  regression check vs case_z_traces.csv: {reg}")
    if not reg["pass"]:
        write_json(os.path.join(OUT, "sim_checks.json"),
                   {"prereg": meta, "all_checks_passed": False, "regression": reg})
        raise SystemExit("regression check failed; stopping before the simulation")

    log("  Section 7 simulation (24 cells x 500 histories) ...")
    t7 = time.time()
    thr_df, det_df, chk = run_section7(Fmat, sev_tri, log)
    t7 = time.time() - t7
    thr_df.to_csv(os.path.join(OUT, "sim_m4_thresholds.csv"), index=False)
    det_df.to_csv(os.path.join(OUT, "sim_m4_detection.csv"), index=False)

    ok = thr_df[thr_df["status"] == "ok"]
    max_rel_cal = float((ok["rate"] / TARGET - 1).abs().max()) if len(ok) else None
    checks = {
        "identity_zA_equals_zN": {"max_abs_diff": chk["max_abs_zA_minus_zN"],
                                  "max_rel_diff": chk["max_rel_zA_minus_zN"],
                                  "criterion": "max |zA - zN| / max(1, |zN|) <= 1e-12 over all "
                                               "simulated months, h = 0..3, in-control and injected",
                                  "pass": bool(chk["max_rel_zA_minus_zN"] <= 1e-12)},
        "MH_at_h0_equals_z0": {"max_abs_diff": chk["max_abs_MH_h0_minus_z0"],
                               "pass": bool(chk["max_abs_MH_h0_minus_z0"] <= 1e-9)},
        "calibration_within_2pct": {"n_chart_arms": int(len(thr_df)),
                                    "n_ok": int(len(ok)),
                                    "max_rel_dev_ok": max_rel_cal,
                                    "n_discrete_limited": int((thr_df["status"] == "discrete_limited").sum()),
                                    "discrete_limited": thr_df[thr_df["status"] == "discrete_limited"][
                                        ["delay_pmf", "mu", "phi", "input", "chart", "arm", "value",
                                         "rate"]].to_dict("records"),
                                    "n_not_calibratable": int(len(chk["not_calibratable"])),
                                    "tolerance_not_reached": chk["tolerance_not_reached"],
                                    "not_calibratable": chk["not_calibratable"],
                                    "criterion": "every chart-arm in band, discrete_limited by the "
                                                 "Amendment 1 item 2 test, or not calibratable",
                                    "pass": bool(len(chk["tolerance_not_reached"]) == 0)},
        "regression_case_z_traces": reg,
    }
    allp = all(v["pass"] for v in checks.values())
    out = {"prereg": meta, "all_checks_passed": bool(allp), "checks": checks,
           "run_seconds_section7": t7, "run_seconds_total": time.time() - t_start,
           "implementation_choices": [
               "Synthetic histories are placed on the real calendar 1999-01..2023-06 (294 months) "
               "so the real F_hat(T*) map and each cohort's national delay pmf apply; month 1 = "
               "1999-01, onsets uniform in months 109..270 (2008-01..2021-06).",
               "Drift pmf: empirical delay pmf (valid delay <= 36) of national severe consumer "
               "complaints of the cohort's own incident month. Fixed pmf: the pooled pmf of the "
               "same complaints over cohorts 1999-01..2023-06.",
               "Thresholds calibrated separately in each of the 24 cells (mu x phi x delay pmf) "
               "on that cell's 500 in-control histories.",
               "Surges use the Section 6 scheme with one realization per history: delta = 2 extra "
               "complaints Poisson(2 max(mu, 1) g(k)), delays drawn from the cell's pmf, nested "
               "binomial thinning (0.5 for delta = 1, then 0.5 again for delta = 0.5).",
               "Detection = attributable detection of Section 6 against the paired in-control "
               "history; all 500 histories (no clean-set filter) in Section 7.",
               "Negative-binomial draws by gamma(phi, mu/phi)-Poisson mixture; phi = 1e6 as given.",
               "Calibration tolerance |rate/target - 1| <= 0.02; bisection up to 100 halvings or "
               "until the bracket width is <= 1e-12 x max(1, |hi|); endpoint accepted if within "
               "tolerance; 'not calibratable' if the bracket does not contain the target; brackets "
               "[0, 20] for L, [0, 50] for CUSUM H (Amendment 1 item 3), [-20, 20] for the U shift; "
               "discrete-limited rule and test of Amendment 1 item 2.",
               "A single generator (seed 20261133) drives all of Section 7 in the loop order "
               "delay pmf, mu, phi; within a cell: counts, delays, onsets, surges (step, ramp).",
               "Identity check criterion: max |zA - zN| / max(1, |zN|) <= 1e-12.",
           ]}
    write_json(os.path.join(OUT, "sim_checks.json"), out)
    log(f"  checks: { {k: v['pass'] for k, v in checks.items()} }  all={allp}")
    log(f"  total {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
