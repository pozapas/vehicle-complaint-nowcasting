"""W10 Sections 5, 6, 8, 9: calibrated charts, injection experiment, sweep, claim rules.

    python analysis/19_monitoring.py

Implements prereg/W10_detection.md (frozen) with its Section 13 corrections and Amendment 1.
Requires results/extended/w10/sim_checks.json with all_checks_passed = true and the prereg hash equal to
the current frozen hash (written by 18_monitoring_sim.py). Shared statistic and chart code is
imported from 18_monitoring_sim.py. Outputs to results/extended/w10/ (listed in w10_audit.json).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import D_CAP, RESULTS_EXT, p_to_str, str_to_p, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402


def _load18():
    spec = importlib.util.spec_from_file_location("m18", os.path.join(HERE, "18_monitoring_sim.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load18()
T0 = M.T0
TSTARS, NT = M.TSTARS, M.NT
SCAN_FIRST, SCAN_LAST, SIM_FIRST = M.SCAN_FIRST, M.SCAN_LAST, M.SIM_FIRST
NSM = M.N_SIM_MONTHS
CHARTS, INPUTS, ARMS = M.CHARTS, M.INPUTS, M.ARMS
N_HIST = 200
SEED_SIM = 20261130
SEED_ONSET = 20261125
SEED_INJ = 20261132
SEED_BOOT = 20261131
R_INJ = 20
N_ONSET = 3
ONSET_FIRST, ONSET_LAST = str_to_p("2008-01"), str_to_p("2021-06")
SHAPES, DELTAS = M.SHAPES, M.DELTAS
B_BONF, B_DESC = 10_000, 2_000
ALPHA_BONF = 0.05 / 8
PRIMARY_DELTA = 1.0
SEAS_FIRST, SEAS_LAST = str_to_p("2005-01"), str_to_p("2019-12")
CHART_ARMS = [(inp, ch, arm) for inp in INPUTS for ch in CHARTS for arm in ARMS]
PAIRS_CAL = [("N", "A"), ("A", "N"), ("N", "E"), ("E", "N"), ("A", "E"), ("E", "A"),
             ("N", "U"), ("U", "N"), ("A", "U"), ("U", "A"), ("E", "U"), ("U", "E")]
PAIRS_U = [("N", "U"), ("U", "N"), ("A", "U"), ("U", "A"), ("E", "U"), ("U", "E")]
EXPECTED_CAND, EXPECTED_STREAMS = 371, 214
NE = "not evaluable"
NE2 = "not evaluable under the second calibration"


# --------------------------------------------------------------------------- streams
def select_streams(cs, cons, sev_mask):
    """The core sweep's streams, by the rules and order of 05_case_studies.py."""
    make = cons["make"].astype(str).to_numpy()
    fam = cons["comp_family"].astype(str).to_numpy()
    sub = cons[sev_mask]
    pair = sub.groupby([sub["make"].astype(str), sub["comp_family"].astype(str)],
                       observed=True).size()
    cand = pair[pair >= 60].index.tolist()
    out = []
    for mk, fm in cand:
        m = sev_mask & (make == mk) & (fam == fm)
        tri = cs.build_stream_triangle(cons, m)
        tot = np.cumsum(tri, axis=1)[:, D_CAP]
        roll = np.convolve(tot, np.ones(24), mode="valid")
        if roll.max() < 30:
            continue
        out.append({"stream": f"{mk}|{fm}", "make": mk, "comp_family": fm, "tri": tri})
    return out, len(cand)


# --------------------------------------------------------------------------- in-control model
def seasonal_index(sev_tri):
    y = sev_tri.sum(axis=1)[SEAS_FIRST - T0: SEAS_LAST - T0 + 1]   # developed C(t, 36)
    months = np.arange(SEAS_FIRST, SEAS_LAST + 1) % 12
    cm = np.array([y[months == m].mean() for m in range(12)])
    return cm / y.mean()


def fit_incontrol(y, s):
    """Section 5 in-control model with the 13.6 level formula and one robustness pass.

    y: developed counts of cohorts 1999-01..2023-06 (294). Returns dict.
    """
    months = np.arange(SIM_FIRST, SCAN_LAST + 1)
    yr = months // 12
    sm = s[months % 12]
    years = np.arange(SIM_FIRST // 12, SCAN_LAST // 12 + 1)          # 1999..2023
    in_phi = (months >= SEAS_FIRST) & (months <= SEAS_LAST)

    def level(keep):
        lv = np.zeros(len(years))
        for i, y0 in enumerate(years):
            w = keep & (yr >= y0 - 1) & (yr <= y0 + 1)
            den = sm[w].sum()
            lv[i] = y[w].sum() / den if den > 0 else 0.0
        return lv

    def phi_mom(mu, keep):
        sel = keep & in_phi
        den = ((y[sel] - mu[sel]) ** 2).sum() - mu[sel].sum()
        num = (mu[sel] ** 2).sum()
        return float(num / den) if den > 0 else 1e6

    keep0 = np.ones(len(y), dtype=bool)
    l0 = level(keep0)
    mu0 = sm * l0[yr - years[0]]
    phi0 = phi_mom(mu0, keep0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(mu0 > 0, (y - mu0) / np.sqrt(mu0 + mu0 ** 2 / phi0), 0.0)
    keep = ~(r > 3.0)
    l1 = level(keep)
    mu = sm * l1[yr - years[0]]
    phi = phi_mom(mu, keep)
    return {"mu": mu, "phi": phi, "phi0": phi0, "excluded": ~keep, "level": l1}


def delay_pmfs(tri, sev_tri):
    """Per-cohort simulated-delay pmf (1999-01..2023-06): stream complaints within 12 months
    with cohort <= 2023-06 (valid delay <= 36), else national severe cohort t if fewer than 30."""
    pm = np.zeros((NSM, D_CAP + 1))
    fallback = np.zeros(NSM, dtype=bool)
    for i, t in enumerate(range(SIM_FIRST, SCAN_LAST + 1)):
        lo, hi = max(t - 12, T0), min(t + 12, SCAN_LAST)
        cnt = tri[lo - T0: hi - T0 + 1].sum(axis=0)
        if cnt.sum() < 30:
            cnt = sev_tri[t - T0]
            fallback[i] = True
        pm[i] = cnt / cnt.sum()
    return pm, fallback


def quiet_mask(Y, t0y):
    """(NT, n) quiet-month flags from developed counts Y (n, n_coh) with cohort origin t0y.

    Quiet T*: every cohort T*-5..T* lies within mean +/- 2 sd (sample sd, ddof 1, inclusive)
    of its five prior same-month developed counts.
    """
    c = np.arange(TSTARS[0] - 5, TSTARS[-1] + 1)
    prior = np.stack([Y[:, c - 12 * k - t0y] for k in range(1, 6)], axis=-1)   # (n, nc, 5)
    yc = Y[:, c - t0y]
    mu = prior.mean(axis=-1)
    sd = prior.std(axis=-1, ddof=1)
    q = np.abs(yc - mu) <= 2.0 * sd
    out = np.ones((Y.shape[0], NT), dtype=bool)
    for j in range(6):
        out &= q[:, 5 - j: 5 - j + NT]
    return np.ascontiguousarray(out.T)


# --------------------------------------------------------------------------- helpers
def alarms_for(st, key3, opv):
    inp, chart, arm = key3
    key = M.series_key(inp, arm)
    return M.run_chart(st[key], st["m_" + key], chart, opv[0], opv[1])


def runs_count(months_idx):
    """Alarm runs: alarm months whose difference is at most 2 form one run (Amendment 1 item 9)."""
    if len(months_idx) == 0:
        return 0
    return 1 + int((np.diff(months_idx) > 2).sum())


def boot_weights(B, nh, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nh, size=(B, nh))
    W = np.zeros((B, nh), dtype=np.float64)
    np.add.at(W, (np.repeat(np.arange(B), nh), idx.ravel()), 1.0)
    return W


def params(key3, res):
    if res is None or res.get("value") is None:
        return None
    return M.chart_params(key3[2], key3[1], res["value"])


def main():
    t_start = time.time()
    meta = require_frozen("W10_detection.md")
    w10 = os.path.join(RESULTS_EXT, "w10")
    chk = json.load(open(os.path.join(w10, "sim_checks.json"), encoding="utf-8"))
    if not chk.get("all_checks_passed"):
        raise SystemExit("sim_checks.json: Section 7 code checks did not all pass; refusing to run.")
    if chk.get("prereg", {}).get("sha256") != meta["sha256"]:
        raise SystemExit("sim_checks.json was produced under another prereg hash; rerun 18 first.")
    OUT = w10
    logf = open(os.path.join(OUT, "monitoring_run.log"), "w", encoding="utf-8")
    timings = {}

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    audit = {"prereg": meta, "sim_checks_all_passed": True,
             "sim_checks_prereg_sha256": chk["prereg"]["sha256"]}

    # ------------------------------------------------------------------ data and streams
    log("loading data ...")
    cs, cons, sev_mask, sev_tri, Fmat = M.load_real()
    streams, n_cand = select_streams(cs, cons, sev_mask)
    assert n_cand == EXPECTED_CAND, n_cand
    assert len(streams) == EXPECTED_STREAMS, len(streams)
    audit["n_candidate_streams"] = n_cand
    audit["n_streams"] = len(streams)
    J = len(streams)
    names = [s["stream"] for s in streams]
    timings["load"] = time.time() - t_start
    log(f"  {n_cand} candidates, {J} streams")

    # ------------------------------------------------------------------ in-control model
    t1 = time.time()
    s_idx = seasonal_index(sev_tri)
    rows_ic, rows_st = [], []
    months_sim = np.arange(SIM_FIRST, SCAN_LAST + 1)
    for s in streams:
        y = s["tri"].sum(axis=1)                                     # C(t, 36), cohorts from T0
        s["y_full"] = y
        ys = y[SIM_FIRST - T0: SCAN_LAST - T0 + 1]
        fit = fit_incontrol(ys, s_idx)
        s.update(fit)
        s["pmf"], fb = delay_pmfs(s["tri"], sev_tri)
        s["size"] = float(y[SEAS_FIRST - T0: SEAS_LAST - T0 + 1].mean())
        for i, t in enumerate(months_sim):
            rows_ic.append({"stream": s["stream"], "cohort": p_to_str(t), "y_developed": ys[i],
                            "mu": fit["mu"][i], "var": fit["mu"][i] + fit["mu"][i] ** 2 / fit["phi"],
                            "excluded_robustness": bool(fit["excluded"][i]),
                            "delay_pool_national_fallback": bool(fb[i])})
        rows_st.append({"stream": s["stream"], "phi0_first_fit": fit["phi0"], "phi": fit["phi"],
                        "n_months_excluded": int(fit["excluded"].sum()),
                        "n_cohorts_national_delay_pool": int(fb.sum()),
                        "size_mean_dev_monthly_2005_2019": s["size"]})
    sizes = np.array([s["size"] for s in streams])
    terc = pd.qcut(pd.Series(sizes).rank(method="first"), 3, labels=False).to_numpy().astype(int)
    for i, s in enumerate(streams):
        s["tercile"] = int(terc[i])
        rows_st[i]["size_tercile"] = int(terc[i])
    pd.DataFrame(rows_ic).to_csv(os.path.join(OUT, "incontrol_model.csv"), index=False)
    pd.DataFrame(rows_st).to_csv(os.path.join(OUT, "incontrol_streams.csv"), index=False)
    audit["seasonal_index"] = s_idx.tolist()
    timings["incontrol_fit"] = time.time() - t1
    log(f"  in-control fit {timings['incontrol_fit']:.1f}s")

    # ------------------------------------------------------------------ simulated histories
    t1 = time.time()
    n_all = J * N_HIST
    sim = {k: np.empty((NT, n_all)) for k in M.SERIES}
    for k in M.SERIES:
        sim["m_" + k] = np.empty((NT, n_all), dtype=bool)
    sim_quiet = np.empty((NT, n_all), dtype=bool)
    rng = np.random.default_rng(SEED_SIM)
    for j, s in enumerate(streams):
        N = M.nb_draw(rng, s["mu"], s["phi"], (N_HIST, NSM))
        tri = M.multinomial_rows(rng, N, s["pmf"])
        st = M.compute_stats(np.cumsum(tri, axis=2), SIM_FIRST, Fmat)
        cols = slice(j * N_HIST, (j + 1) * N_HIST)
        for k in M.SERIES:
            sim[k][:, cols] = st[k]
            sim["m_" + k][:, cols] = st["m_" + k]
        sim_quiet[:, cols] = quiet_mask(N.astype(float), SIM_FIRST)
        if j % 20 == 0:
            log(f"    simulated stream {j + 1}/{J}  {time.time() - t1:.1f}s")
    col_stream = np.repeat(np.arange(J), N_HIST)
    timings["simulation"] = time.time() - t1
    log(f"  simulation {timings['simulation']:.1f}s")

    # ------------------------------------------------------------------ calibration
    t1 = time.time()
    anchor = ("z0", "R2", "A")
    r_strict = float(M.alarm_rate(sim["z0_N"], sim["m_z0_N"], "R2", "E", 3.0))
    audit["strict_operating_point_rate"] = r_strict
    targets = {"cal120": 1.0 / 120.0, "cal60": 1.0 / 60.0, "strict": r_strict}
    CAL = {}                         # op -> key3 -> result dict (value, rate, status, ...)
    rows_cal = []

    def cal_row(op, tercile, key3, res, tg):
        opv = params(key3, res)
        rows_cal.append({"operating_point": op, "tercile": tercile, "input": key3[0],
                         "chart": key3[1], "arm": key3[2], "target_rate": tg,
                         "calibrated_value": res.get("value"),
                         "threshold": opv[0] if opv else None, "shift": opv[1] if opv else None,
                         "achieved_rate": res.get("rate"), "status": res["status"],
                         "iters": res.get("iters")})

    for op, tg in targets.items():
        CAL[op] = {}
        done = {}
        for key3 in CHART_ARMS:
            inp, chart, arm = key3
            if op == "strict" and key3 == anchor:
                res = {"value": 3.0, "rate": r_strict, "status": "anchor_pinned", "iters": 0}
            else:
                key = M.series_key(inp, arm)
                dk = (key, chart, arm == "U")
                if dk not in done:
                    done[dk] = M.calibrate(sim[key], sim["m_" + key], chart, arm, tg)
                res = done[dk]
            CAL[op][key3] = res
            cal_row(op, "all", key3, res, tg)
        log(f"    calibrated {op}  {time.time() - t1:.1f}s")
    # tercile sensitivity (target 1/120)
    TCAL = {}
    for tt in range(3):
        cols = np.where(terc[col_stream] == tt)[0]
        sub = {k: np.ascontiguousarray(sim[k][:, cols]) for k in M.SERIES}
        for k in M.SERIES:
            sub["m_" + k] = np.ascontiguousarray(sim["m_" + k][:, cols])
        done = {}
        TCAL[tt] = {}
        for key3 in CHART_ARMS:
            inp, chart, arm = key3
            key = M.series_key(inp, arm)
            dk = (key, chart, arm == "U")
            if dk not in done:
                done[dk] = M.calibrate(sub[key], sub["m_" + key], chart, arm, M.TARGET)
            TCAL[tt][key3] = done[dk]
            cal_row("cal120_tercile", tt, key3, done[dk], M.TARGET)
        del sub
    log(f"    calibrated terciles  {time.time() - t1:.1f}s")
    # U at nominal: realized simulated rate
    CAL["U_nominal"] = {}
    for inp in INPUTS:
        for chart in CHARTS:
            key = M.series_key(inp, "U")
            r = M.alarm_rate(sim[key], sim["m_" + key], chart, "E", M.NOMINAL[chart])
            res = {"value": None, "rate": float(r), "status": "nominal", "iters": 0}
            CAL["U_nominal"][(inp, chart, "U")] = res
            rows_cal.append({"operating_point": "U_nominal", "tercile": "all", "input": inp,
                             "chart": chart, "arm": "U", "target_rate": None,
                             "calibrated_value": None, "threshold": M.NOMINAL[chart],
                             "shift": 0.0, "achieved_rate": float(r), "status": "nominal",
                             "iters": 0})

    ops = {}                         # op -> key3 -> (thr, shift) or None
    for op in ("cal120", "cal60", "strict"):
        ops[op] = {k3: params(k3, CAL[op][k3]) for k3 in CHART_ARMS}
    ops["U_nominal"] = {(inp, ch, "U"): (M.NOMINAL[ch], 0.0) for inp in INPUTS for ch in CHARTS}
    terc_ops = {tt: {k3: params(k3, TCAL[tt][k3]) for k3 in CHART_ARMS} for tt in range(3)}

    # Amendment 1 item 4: X recalibrated to Y's achieved rate where X's rate > 1.02 x Y's
    # (primary family: MH charts at 1/120)
    PAIR_OPS = {}                    # base op -> (X, Y, chart) -> op name
    PAIR_OPS["cal120"] = {}
    for chart in CHARTS:
        for X, Y in PAIRS_CAL:
            kX, kY = ("MH", chart, X), ("MH", chart, Y)
            rX, rY = CAL["cal120"][kX], CAL["cal120"][kY]
            if rX.get("value") is None or rY.get("value") is None:
                continue
            if rX["rate"] > 1.02 * rY["rate"]:
                name = f"cal120_pair_{X}{Y}_{chart}"
                key = M.series_key("MH", X)
                res = M.calibrate(sim[key], sim["m_" + key], chart, X, rY["rate"])
                CAL[name] = {kX: res}
                ops[name] = {kX: params(kX, res)}
                PAIR_OPS["cal120"][(X, Y, chart)] = name
                cal_row(name, "all", kX, res, rY["rate"])
    audit["item4_recalibrations_cal120"] = {f"{k[0]}_over_{k[1]}_{k[2]}": v
                                             for k, v in PAIR_OPS["cal120"].items()}
    timings["calibration"] = time.time() - t1
    log(f"  calibration {timings['calibration']:.1f}s")

    # per-stream simulated rates and simulated quiet-month rates at cal120
    t1 = time.time()
    rows_ps = {}
    sim_quiet_rate = {}
    for key3 in CHART_ARMS:
        opv = ops["cal120"][key3]
        if opv is None:
            continue
        key = M.series_key(key3[0], key3[2])
        al = alarms_for(sim, key3, opv)
        m = sim["m_" + key]
        num = np.bincount(col_stream, weights=al.sum(axis=0), minlength=J)
        den = np.bincount(col_stream, weights=m.sum(axis=0), minlength=J)
        rows_ps["_".join(key3)] = num / np.maximum(den, 1)
        qm = m & sim_quiet
        sim_quiet_rate[key3] = float((al & qm).sum() / max(qm.sum(), 1))
    ps = pd.DataFrame(rows_ps)
    ps.insert(0, "stream", names)
    ps.to_csv(os.path.join(OUT, "sim_rates_per_stream.csv"), index=False)
    audit["per_stream_sim_rate_quantiles_cal120"] = {
        c: {str(q): float(ps[c].quantile(q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}
        for c in ps.columns if c != "stream"}
    timings["per_stream_rates"] = time.time() - t1
    del sim, sim_quiet
    gc.collect()

    # ------------------------------------------------------------------ real sweep
    t1 = time.time()
    nrow = SCAN_LAST - T0 + 1
    Creal = np.stack([np.cumsum(s["tri"][:nrow], axis=1) for s in streams])
    real = M.compute_stats(Creal, T0, Fmat, extras=True)
    Yreal = np.stack([s["y_full"][:nrow] for s in streams]).astype(float)
    real_quiet = quiet_mask(Yreal, T0)

    rows_in = []
    cur = real["cur"]                                                # (NT, J, 4)
    for j, s in enumerate(streams):
        for i, t in enumerate(TSTARS):
            r = {"stream": s["stream"], "month": p_to_str(t)}
            for h in range(4):
                r[f"C_h{h}"] = cur[i, j, h]
            for h in range(4):
                r[f"F_h{h}"] = Fmat[i, h]
            for k in M.SERIES:
                r[k] = real[k][i, j]
            r["z0_A"] = real["z0_N"][i, j]
            r["quiet_month"] = bool(real_quiet[i, j])
            rows_in.append(r)
    pd.DataFrame(rows_in).to_csv(os.path.join(OUT, "sweep_inputs.csv"), index=False)
    del rows_in

    def mask_rows(stt, labels):
        out = []
        for j, lab in enumerate(labels):
            for i, t in enumerate(TSTARS):
                r = {"stream": lab, "month": p_to_str(t)}
                for inp in INPUTS:
                    for arm in ARMS:
                        r[f"monitored_{inp}_{arm}"] = bool(stt["m_" + M.series_key(inp, arm)][i, j])
                out.append(r)
        return out
    pd.DataFrame(mask_rows(real, names)).to_csv(
        os.path.join(OUT, "sweep_monitored_masks.csv"), index=False)

    # quiet-month check (cal120); Amendment 1 item 6 recalibration of whole charts if triggered
    rows_q = []
    triggered = set()
    qinfo = {}
    for key3 in CHART_ARMS:
        opv = ops["cal120"][key3]
        if opv is None:
            rows_q.append({"input": key3[0], "chart": key3[1], "arm": key3[2],
                           "status": "not_calibratable"})
            continue
        key = M.series_key(key3[0], key3[2])
        al = alarms_for(real, key3, opv)
        qm = real["m_" + key] & real_quiet
        rr = float((al & qm).sum() / max(qm.sum(), 1))
        rs = sim_quiet_rate[key3]
        ratio = rr / rs if rs > 0 else None
        trig = (ratio is None) or not (0.5 <= ratio <= 2.0)
        if trig:
            triggered.add((key3[0], key3[1]))
        qinfo[key3] = {"input": key3[0], "chart": key3[1], "arm": key3[2],
                       "calibration_status": CAL["cal120"][key3]["status"],
                       "real_quiet_rate": rr, "real_quiet_alarms": int((al & qm).sum()),
                       "real_quiet_months": int(qm.sum()), "sim_quiet_rate": rs,
                       "ratio_real_over_sim": ratio, "outside_0.5_2": bool(trig), "status": "ok"}
    QCAL = {}
    for key3 in CHART_ARMS:
        if (key3[0], key3[1]) in triggered:
            if key3 in qinfo:
                key = M.series_key(key3[0], key3[2])
                res = M.calibrate(real[key], real["m_" + key], key3[1], key3[2],
                                  sim_quiet_rate[key3], sel=real_quiet)
            else:
                res = {"value": None, "rate": None, "status": "not_calibratable"}
            QCAL[key3] = res
            if key3 in qinfo:
                qinfo[key3].update({"chart_recalibrated": True, "recal_target": sim_quiet_rate[key3],
                                    "recal_value": res.get("value"),
                                    "recal_achieved_real_quiet_rate": res.get("rate"),
                                    "recal_status": res["status"]})
            cal_row("cal120_quietrecal", "all", key3, res,
                    sim_quiet_rate.get(key3))
    for key3 in CHART_ARMS:
        if key3 in qinfo:
            rows_q.append(qinfo[key3])
    pd.DataFrame(rows_q).to_csv(os.path.join(OUT, "quiet_month_check.csv"), index=False)
    PAIR_OPS["cal120_quietrecal"] = {}
    if triggered:
        CAL["cal120_quietrecal"] = dict(CAL["cal120"])
        CAL["cal120_quietrecal"].update(QCAL)
        ops["cal120_quietrecal"] = {k3: params(k3, CAL["cal120_quietrecal"][k3]) for k3 in CHART_ARMS}
        # item 4 under the second calibration: achieved real quiet-month rates
        for (inp, chart) in triggered:
            if inp != "MH":
                continue
            for X, Y in PAIRS_CAL:
                kX, kY = ("MH", chart, X), ("MH", chart, Y)
                rX, rY = QCAL[kX], QCAL[kY]
                if rX.get("value") is None or rY.get("value") is None:
                    continue
                if rX["rate"] > 1.02 * rY["rate"]:
                    name = f"cal120_quietrecal_pair_{X}{Y}_{chart}"
                    key = M.series_key("MH", X)
                    res = M.calibrate(real[key], real["m_" + key], chart, X, rY["rate"],
                                      sel=real_quiet)
                    CAL[name] = {kX: res}
                    ops[name] = {kX: params(kX, res)}
                    PAIR_OPS["cal120_quietrecal"][(X, Y, chart)] = name
                    cal_row(name, "all", kX, res, rY["rate"])
    audit["quiet_recalibration_triggered_charts"] = sorted(f"{a}_{b}" for a, b in triggered)
    audit["item4_recalibrations_quietrecal"] = {f"{k[0]}_over_{k[1]}_{k[2]}": v
                                                 for k, v in PAIR_OPS["cal120_quietrecal"].items()}
    cal_df = pd.DataFrame(rows_cal)
    cal_df.to_csv(os.path.join(OUT, "calibration_thresholds.csv"), index=False)

    # sweep metrics and alarm months (pair-recalibration ops are injection-only)
    sweep_ops = [o for o in ops if "_pair_" not in o]
    rows_am, rows_sm = [], []
    for op in sweep_ops:
        for key3, opv in ops[op].items():
            res = CAL[op].get(key3, {})
            if opv is None:
                rows_sm.append({"operating_point": op, "input": key3[0], "chart": key3[1],
                                "arm": key3[2], "calibration_status": res.get("status")})
                continue
            al = alarms_for(real, key3, opv)
            key = M.series_key(key3[0], key3[2])
            m = real["m_" + key]
            nruns = 0
            for j in range(J):
                mo = np.where(al[:, j])[0]
                nruns += runs_count(mo)
                for i in mo:
                    rows_am.append({"operating_point": op, "stream": names[j], "chart": key3[1],
                                    "input": key3[0], "arm": key3[2], "month": p_to_str(TSTARS[i])})
            sy = m.sum() / 12.0
            rows_sm.append({"operating_point": op, "input": key3[0], "chart": key3[1],
                            "arm": key3[2], "threshold": opv[0], "shift": opv[1],
                            "calibration_status": res.get("status"),
                            "achieved_calibration_rate": res.get("rate"),
                            "alarms": int(al.sum()), "monitored_stream_months": int(m.sum()),
                            "alarm_rate": float(al.sum() / max(m.sum(), 1)),
                            "alarms_per_stream_year": float(al.sum() / sy) if sy else None,
                            "alarm_runs": int(nruns),
                            "alarm_runs_per_stream_year": float(nruns / sy) if sy else None,
                            "streams_with_alarm": int(al.any(axis=0).sum())})
    pd.DataFrame(rows_am).to_csv(os.path.join(OUT, "sweep_alarm_months.csv"), index=False)
    pd.DataFrame(rows_sm).to_csv(os.path.join(OUT, "sweep_metrics.csv"), index=False)
    del rows_am

    # case studies: full period from 2005-01; all alarm months, masks, and in-window alarms
    make = cons["make"].astype(str).to_numpy()
    fam = cons["comp_family"].astype(str).to_numpy()
    case_C = []
    for case in cs.CASES:
        mm = sev_mask & np.isin(fam, case["families"])
        if case["makes"]:
            mm = mm & np.isin(make, case["makes"])
        case_C.append(np.cumsum(cs.build_stream_triangle(cons, mm)[:nrow], axis=1))
    cst = M.compute_stats(np.stack(case_C), T0, Fmat)
    case_names = [c["name"] for c in cs.CASES]
    pd.DataFrame(mask_rows(cst, case_names)).to_csv(
        os.path.join(OUT, "case_study_monitored_masks.csv"), index=False)
    rows_cs, rows_cam = [], []
    for op in sweep_ops:
        if op == "cal120_quietrecal":
            continue
        for key3, opv in ops[op].items():
            if opv is None:
                continue
            al = alarms_for(cst, key3, opv)
            for ci, case in enumerate(cs.CASES):
                w0, w1 = str_to_p(case["window"][0]), str_to_p(case["window"][1])
                mo = [int(TSTARS[i]) for i in np.where(al[:, ci])[0]]
                for t in mo:
                    rows_cam.append({"operating_point": op, "case": case["name"], "input": key3[0],
                                     "chart": key3[1], "arm": key3[2], "month": p_to_str(t),
                                     "in_case_window": bool(w0 <= t <= w1)})
                inw = [p_to_str(t) for t in mo if w0 <= t <= w1]
                rows_cs.append({"operating_point": op, "case": case["name"], "input": key3[0],
                                "chart": key3[1], "arm": key3[2],
                                "calibration_status": CAL[op].get(key3, {}).get("status"),
                                "first_alarm_in_window": inw[0] if inw else None,
                                "alarm_months_in_window": ";".join(inw),
                                "n_alarms_full_period": len(mo)})
    pd.DataFrame(rows_cs).to_csv(os.path.join(OUT, "case_study_alarms.csv"), index=False)
    pd.DataFrame(rows_cam).to_csv(os.path.join(OUT, "case_study_alarm_months.csv"), index=False)
    timings["sweep"] = time.time() - t1
    log(f"  sweep + cases + quiet check {timings['sweep']:.1f}s; triggered: "
        f"{audit['quiet_recalibration_triggered_charts']}")

    # ------------------------------------------------------------------ injection experiment
    t1 = time.time()
    rng_on = np.random.default_rng(SEED_ONSET)
    rng_in = np.random.default_rng(SEED_INJ)
    onset_grid = np.arange(ONSET_FIRST, ONSET_LAST + 1)
    nat_pool = {}
    inj_ops = [o for o in ops if o != "strict"] + ["cal120_tercile"]
    INJ = {op: {} for op in inj_ops}
    UNJ = {op: {} for op in inj_ops}
    PRE = {op: {} for op in inj_ops}
    AV = {op: {} for op in inj_ops}

    def opv_for(op, key3, tt):
        if op == "cal120_tercile":
            return terc_ops[tt][key3]
        return ops[op].get(key3)

    comp_rows = []
    onsets_all = np.zeros((J, N_ONSET), dtype=int)
    for j, s in enumerate(streams):
        onsets = rng_on.choice(onset_grid, size=N_ONSET, replace=False)
        onsets_all[j] = onsets
        inj = np.zeros((N_ONSET, 2, R_INJ, 12, D_CAP + 1, 3))
        for oi, o in enumerate(onsets):
            mu12 = s["mu"][o - SIM_FIRST: o - SIM_FIRST + 12]
            for si, shape in enumerate(SHAPES):
                means = M.surge_means(mu12, shape)
                for r in range(R_INJ):
                    n2 = rng_in.poisson(means)
                    for kk in range(12):
                        c = int(o + kk)
                        if n2[kk] == 0:
                            continue
                        if c not in nat_pool:
                            nat_pool[c] = np.repeat(np.arange(D_CAP + 1),
                                                    sev_tri[c - T0].astype(np.int64))
                        d = rng_in.choice(nat_pool[c], size=n2[kk], replace=True)
                        u = rng_in.random(n2[kk])
                        lvl = np.where(u < 0.25, 0, np.where(u < 0.5, 1, 2))
                        np.add.at(inj[oi, si, r, kk], (d, lvl), 1.0)
                        comp_rows.append(np.column_stack([
                            np.full(n2[kk], j), np.full(n2[kk], o), np.full(n2[kk], si),
                            np.full(n2[kk], r), np.full(n2[kk], c), d, lvl]))
        base = s["tri"][:nrow]
        trs = np.broadcast_to(base, (N_ONSET, 2, R_INJ, 3) + base.shape).copy()
        for oi, o in enumerate(onsets):
            ci = o - T0
            for di in range(3):
                trs[oi, :, :, di, ci:ci + 12, :] += inj[oi, :, :, :, :, : di + 1].sum(axis=-1)
        trs = trs.reshape((-1,) + base.shape)
        st = M.compute_stats(np.cumsum(trs, axis=2), T0, Fmat)
        del trs
        rep_onset = np.repeat(onsets - SCAN_FIRST, 2 * R_INJ * 3)
        o_idx = onsets - SCAN_FIRST
        cache = {}
        for op in inj_ops:
            keys = CHART_ARMS if op == "cal120_tercile" else list(ops[op].keys())
            for key3 in keys:
                if key3 not in INJ[op]:
                    INJ[op][key3] = np.full((J, N_ONSET, 2, R_INJ, 3), -1, dtype=np.int8)
                    UNJ[op][key3] = np.full((J, N_ONSET), -1, dtype=np.int8)
                    PRE[op][key3] = np.zeros((J, N_ONSET, 2))
                    AV[op][key3] = np.zeros(J, dtype=bool)
                opv = opv_for(op, key3, s["tercile"])
                if opv is None:
                    continue
                key = M.series_key(key3[0], key3[2])
                ck = (key, key3[1], opv)
                if ck not in cache:
                    al = M.run_chart(st[key], st["m_" + key], key3[1], opv[0], opv[1])
                    jf = M.first_in_window(al, rep_onset).reshape(N_ONSET, 2, R_INJ, 3)
                    alu = M.run_chart(real[key][:, j:j + 1], real["m_" + key][:, j:j + 1],
                                      key3[1], opv[0], opv[1])[:, 0]
                    uf = M.first_in_window(np.repeat(alu[:, None], N_ONSET, axis=1), o_idx)
                    csa = np.concatenate([[0], np.cumsum(alu)])
                    pre = np.stack([csa[o_idx],
                                    (csa[o_idx] - csa[np.maximum(o_idx - 12, 0)]) > 0], axis=1)
                    cache[ck] = (jf, uf, pre)
                jf, uf, pre = cache[ck]
                INJ[op][key3][j] = jf
                UNJ[op][key3][j] = uf
                PRE[op][key3][j] = pre
                AV[op][key3][j] = True
        del st, cache
        if j % 10 == 0:
            el = time.time() - t1
            log(f"    injection host {j + 1}/{J}  {el:.1f}s (projected {el / (j + 1) * J:.0f}s)")
    timings["injection_replays"] = time.time() - t1
    log(f"  injection replays {timings['injection_replays']:.1f}s")
    ckpt = os.environ.get("W10_CHECKPOINT")         # optional crash checkpoint (outside w10/)
    if ckpt:
        import pickle
        with open(ckpt, "wb") as fh:
            pickle.dump({"INJ": INJ, "UNJ": UNJ, "PRE": PRE, "AV": AV}, fh)

    comp = np.concatenate(comp_rows) if comp_rows else np.zeros((0, 7), dtype=np.int64)
    del comp_rows
    lvl_map = np.array([0.5, 1.0, 2.0])
    month_str = {int(v): p_to_str(v) for v in np.unique(comp[:, [1, 4]])}
    comp_df = pd.DataFrame({
        "host": pd.Categorical(np.array(names)[comp[:, 0].astype(int)]),
        "onset": pd.Categorical([month_str[int(v)] for v in comp[:, 1]]),
        "shape": pd.Categorical(np.array(SHAPES)[comp[:, 2].astype(int)]),
        "realization": comp[:, 3].astype(np.int16),
        "cohort": pd.Categorical([month_str[int(v)] for v in comp[:, 4]]),
        "delay": comp[:, 5].astype(np.int16),
        "thinning_level": lvl_map[comp[:, 6].astype(int)]})
    comp_df.to_parquet(os.path.join(OUT, "injected_complaints.parquet"), index=False)
    audit["n_injected_complaints"] = int(len(comp_df))
    del comp_df, comp
    pd.DataFrame([{"host_index": j, "host": names[j], "onset_index": oi,
                   "onset": p_to_str(onsets_all[j, oi]), "size_tercile": int(terc[j])}
                  for j in range(J) for oi in range(N_ONSET)]).to_csv(
        os.path.join(OUT, "injection_onsets.csv"), index=False)
    for op in inj_ops:                       # raw per-replay first alarms, one file per op
        raw = []
        for key3, arr in INJ[op].items():
            if not AV[op][key3].any():
                continue
            u = UNJ[op][key3]
            jj, oo, ss, rr, dd = np.indices(arr.shape)
            raw.append(pd.DataFrame({
                "input": pd.Categorical([key3[0]] * arr.size),
                "chart": pd.Categorical([key3[1]] * arr.size),
                "arm": pd.Categorical([key3[2]] * arr.size),
                "host_index": jj.ravel().astype(np.int16), "onset_index": oo.ravel().astype(np.int8),
                "shape_index": ss.ravel().astype(np.int8), "realization": rr.ravel().astype(np.int8),
                "delta": lvl_map[dd.ravel()].astype(np.float32),
                "arm_available": np.broadcast_to(AV[op][key3][:, None, None, None, None],
                                                 arr.shape).ravel(),
                "inj_first_offset": arr.ravel(),
                "unj_first_offset": np.broadcast_to(u[:, :, None, None, None], arr.shape).ravel()}))
        if raw:
            pd.concat(raw, ignore_index=True).to_parquet(
                os.path.join(OUT, f"injection_first_alarms_{op}.parquet"), index=False)
        del raw
    gc.collect()

    # ------------------------------------------------------------------ summaries and rules
    t1 = time.time()
    Wb = boot_weights(B_BONF, J, SEED_BOOT)
    Wd = boot_weights(B_DESC, J, SEED_BOOT)

    def arms_map(op):
        if op == "U_nominal":
            return {"U": ("U_nominal", "U"), "E": ("cal120", "E"), "A": ("cal120", "A"),
                    "N": ("cal120", "N")}
        return {a: (op, a) for a in ARMS}

    def data_raw(op, key3):
        if op not in INJ or key3 not in INJ[op] or not AV[op][key3].any():
            return None
        return INJ[op][key3], UNJ[op][key3], AV[op][key3]

    def data(op, inp, chart, arm):
        src, a = arms_map(op)[arm]
        return data_raw(src, (inp, chart, a))

    def ach_of(op, inp, chart, arm):
        src, a = arms_map(op)[arm]
        return CAL.get(src, {}).get((inp, chart, a), {})

    def per_arm(d, si, di):
        inj_f = d[0][:, :, si, :, di]
        unj_f = np.broadcast_to(d[1][:, :, None], inj_f.shape)
        det = M.attributable(inj_f, unj_f)
        return det, np.where(det, inj_f, 12).astype(float), inj_f

    def pair_eval(dX, dY, clean, si, di):
        units = clean & dX[2][:, None] & dY[2][:, None]
        n = int(units.sum())
        rec = {"n_units": n}
        if n == 0:
            rec["evaluable"] = False
            return rec
        detX, d12X, iX = per_arm(dX, si, di)
        detY, d12Y, iY = per_arm(dY, si, di)
        diff_u = d12X.mean(axis=2) - d12Y.mean(axis=2)
        cnt_h = units.sum(axis=1).astype(float)
        hs = np.where(units, diff_u, 0.0).sum(axis=1)
        pt = float(hs.sum() / cnt_h.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            bb = (Wb @ hs) / (Wb @ cnt_h)
            bd = (Wd @ hs) / (Wd @ cnt_h)
        bb, bd = bb[np.isfinite(bb)], bd[np.isfinite(bd)]
        ci_b = np.quantile(bb, [ALPHA_BONF / 2, 1 - ALPHA_BONF / 2])
        ci_d = np.quantile(bd, [0.025, 0.975])
        sX = float(detX.mean(axis=2)[units].mean())
        sY = float(detY.mean(axis=2)[units].mean())
        both = detX & detY & units[:, :, None]
        nb = int(both.sum())
        bdiff = float((iX[both].astype(float) - iY[both]).mean()) if nb else None
        a_ = sX >= sY
        b_ = bool(pt < 0 and ci_b[1] < 0)
        c_ = pt <= -0.5
        d_ = bdiff is not None and bdiff < 0
        rec.update({"evaluable": True, "share_X": sX, "share_Y": sY,
                    "diff_mean_delay_miss12_X_minus_Y": pt,
                    "ci95_lo": float(ci_d[0]), "ci95_hi": float(ci_d[1]),
                    "ci_bonf_lo": float(ci_b[0]), "ci_bonf_hi": float(ci_b[1]),
                    "n_both_detected": nb, "mean_delay_diff_both_detected_X_minus_Y": bdiff,
                    "rule_a_share": bool(a_), "rule_b_interval": bool(b_),
                    "rule_c_half_month": bool(c_), "rule_d_both_detected": bool(d_),
                    "rules_a_to_d": bool(a_ and b_ and c_ and d_)})
        return rec

    base_ops = [o for o in inj_ops if "_pair_" not in o]
    summ_rows, pair_rows, terc_rows, all_rows, pre_rows = [], [], [], [], []
    final = {}                       # (op, chart, shape, X, Y) -> True / False / NE
    for op in base_ops:
        for inp in INPUTS:
            for chart in CHARTS:
                dat = {a: data(op, inp, chart, a) for a in ARMS}
                clean = np.ones((J, N_ONSET), dtype=bool)
                for a in ARMS:
                    d = dat[a]
                    if d is None:
                        continue
                    clean &= (d[1] < 0) | ~d[2][:, None]
                n_clean = int(clean.sum())
                for si, shape in enumerate(SHAPES):
                    for di, delta in enumerate(DELTAS):
                        for a in ARMS:
                            cr = ach_of(op, inp, chart, a)
                            base = {"operating_point": op, "input": inp, "chart": chart, "arm": a,
                                    "shape": shape, "delta": delta,
                                    "calibration_status": cr.get("status", "not_calibratable"),
                                    "achieved_calibration_rate": cr.get("rate")}
                            d = dat[a]
                            if d is None:
                                summ_rows.append(dict(base, status=NE))
                                all_rows.append(dict(base, status=NE))
                                continue
                            det, d12, inj_f = per_arm(d, si, di)
                            units = clean & d[2][:, None]
                            nu = int(units.sum())
                            share_u, d12_u = det.mean(axis=2), d12.mean(axis=2)
                            dl = inj_f[det & units[:, :, None]].astype(float)
                            summ_rows.append(dict(
                                base, status="ok", n_units_clean=nu,
                                share_units_excluded=1 - n_clean / (J * N_ONSET),
                                share_detected=float(share_u[units].mean()) if nu else None,
                                median_delay=float(np.median(dl)) if dl.size else None,
                                mean_delay=float(dl.mean()) if dl.size else None,
                                mean_delay_miss12=float(d12_u[units].mean()) if nu else None))
                            ua = np.ones_like(clean) & d[2][:, None]
                            dla = inj_f[det & ua[:, :, None]].astype(float)
                            all_rows.append(dict(
                                base, status="ok", n_units=int(ua.sum()),
                                share_detected=float(share_u[ua].mean()),
                                median_delay=float(np.median(dla)) if dla.size else None,
                                mean_delay=float(dla.mean()) if dla.size else None,
                                mean_delay_miss12=float(d12_u[ua].mean())))
                            for tt in range(3):
                                hm = (terc == tt)[:, None] & units
                                if hm.sum() == 0:
                                    continue
                                dlt = inj_f[det & hm[:, :, None]].astype(float)
                                terc_rows.append(dict(
                                    base, size_tercile=tt, n_units_clean=int(hm.sum()),
                                    share_detected=float(share_u[hm].mean()),
                                    mean_delay=float(dlt.mean()) if dlt.size else None,
                                    mean_delay_miss12=float(d12_u[hm].mean())))
                        pairs = PAIRS_U if op == "U_nominal" else PAIRS_CAL
                        primary = (inp == "MH" and delta == PRIMARY_DELTA)
                        for X, Y in pairs:
                            cX, cY = ach_of(op, inp, chart, X), ach_of(op, inp, chart, Y)
                            rec = {"operating_point": op, "input": inp, "chart": chart,
                                   "shape": shape, "delta": delta, "X": X, "Y": Y,
                                   "status_X": cX.get("status", "not_calibratable"),
                                   "status_Y": cY.get("status", "not_calibratable"),
                                   "achieved_rate_X": cX.get("rate"),
                                   "achieved_rate_Y": cY.get("rate"),
                                   "primary_family_cell": bool(primary and op in
                                                               ("cal120", "cal120_quietrecal"))}
                            if dat[X] is None or dat[Y] is None:
                                rec["pair_status"] = NE
                                pair_rows.append(rec)
                                if primary:
                                    final[(op, chart, shape, X, Y)] = NE
                                continue
                            pe = pair_eval(dat[X], dat[Y], clean, si, di)
                            rec.update(pe)
                            if not pe["evaluable"]:
                                rec["pair_status"] = NE
                                pair_rows.append(rec)
                                if primary:
                                    final[(op, chart, shape, X, Y)] = NE
                                continue
                            rec["pair_status"] = "evaluated"
                            if primary and op in ("cal120", "cal120_quietrecal"):
                                g = pe["rules_a_to_d"]
                                rate_ok = cX["rate"] <= 1.02 * cY["rate"]
                                rec["item4_rate_X_le_1.02_rate_Y"] = bool(rate_ok)
                                if not rate_ok:
                                    pname = PAIR_OPS.get(op, {}).get((X, Y, chart))
                                    dXa = data_raw(pname, ("MH", chart, X)) if pname else None
                                    rec["item4_recalibration_op"] = pname
                                    if pname:
                                        r4 = CAL[pname][("MH", chart, X)]
                                        rec["item4_status_X"] = r4["status"]
                                        rec["item4_achieved_rate_X"] = r4.get("rate")
                                    if dXa is None:
                                        g = NE
                                    else:
                                        pa = pair_eval(dXa, dat[Y], clean, si, di)
                                        for kk_, vv_ in pa.items():
                                            rec["item4_" + kk_] = vv_
                                        g = (bool(g and pa["rules_a_to_d"]) if pa["evaluable"]
                                             else NE)
                                rec["gain_established_this_calibration"] = g
                                final[(op, chart, shape, X, Y)] = g
                            elif primary and op == "U_nominal":
                                rec["rules_a_to_d_descriptive"] = pe["rules_a_to_d"]
                                final[(op, chart, shape, X, Y)] = pe["rules_a_to_d"]
                            pair_rows.append(rec)
                for a in ARMS:
                    src, aa = arms_map(op)[a]
                    if (inp, chart, aa) not in PRE[src] or not AV[src][(inp, chart, aa)].any():
                        continue
                    av = AV[src][(inp, chart, aa)]
                    pre = PRE[src][(inp, chart, aa)][av]
                    pre_rows.append({"operating_point": op, "input": inp, "chart": chart, "arm": a,
                                     "mean_alarms_2005_01_to_onset_minus_1": float(pre[:, :, 0].mean()),
                                     "share_units_alarm_in_12_months_before_onset":
                                         float(pre[:, :, 1].mean())})
    pd.DataFrame(summ_rows).to_csv(os.path.join(OUT, "injection_summary_clean.csv"), index=False)
    pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "injection_summary_all.csv"), index=False)
    pd.DataFrame(terc_rows).to_csv(os.path.join(OUT, "injection_summary_by_tercile.csv"), index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(OUT, "injection_pairs.csv"), index=False)
    pd.DataFrame(pre_rows).to_csv(os.path.join(OUT, "injection_alarms_before_onset.csv"), index=False)
    timings["summaries_bootstrap"] = time.time() - t1

    # ------------------------------------------------------------------ claim rules (Section 9)
    def claim(chart, shape, X, Y):
        v1 = final.get(("cal120", chart, shape, X, Y), NE)
        if v1 == NE:
            return NE
        if ("MH", chart) not in triggered or v1 is False:
            return v1
        v2 = final.get(("cal120_quietrecal", chart, shape, X, Y), NE)
        if v2 == NE:
            return NE2
        return bool(v1 and v2)

    table = []
    for ch in CHARTS:
        for sh in SHAPES:
            r = {"chart": ch, "input": "MH", "shape": sh, "delta": PRIMARY_DELTA,
                 "quiet_recalibration_required": ("MH", ch) in triggered}
            for arm in ARMS:
                cr = CAL["cal120"][("MH", ch, arm)]
                r[f"status_{arm}"] = cr["status"]
                r[f"achieved_rate_{arm}"] = cr.get("rate")
            for X, Y in PAIRS_CAL:
                r[f"{X}_over_{Y}"] = claim(ch, sh, X, Y)
                r[f"{X}_over_{Y}_cal120_only"] = final.get(("cal120", ch, sh, X, Y), NE)
            for X, Y in PAIRS_U:
                r[f"{X}_over_{Y}_Unominal_descriptive"] = final.get(("U_nominal", ch, sh, X, Y), NE)
            table.append(r)
    pd.DataFrame(table).to_csv(os.path.join(OUT, "claim_rules_primary.csv"), index=False)

    def cells_with(col):
        return [f"{r['chart']}/{r['shape']}" for r in table if r[col] is True]

    def evaluable_pair(X, Y):
        return [f"{r['chart']}/{r['shape']}" for r in table
                if isinstance(r[f"{X}_over_{Y}"], bool) and isinstance(r[f"{Y}_over_{X}"], bool)]

    ev_na = evaluable_pair("N", "A")
    n_over_a = [c for c in cells_with("N_over_A") if c in ev_na]
    a_over_n = [c for c in cells_with("A_over_N") if c in ev_na]
    if not ev_na:
        branch = "No primary cell is evaluable for N against A; no abstract sentence branch applies"
    elif n_over_a and not a_over_n:
        branch = "N > A in some primary cells and A > N in none: name the chart and shape where N gained"
    elif a_over_n and not n_over_a:
        branch = ("A > N in some and N > A in none: applying the factors to the expectation detected "
                  "earlier than applying them to the count, naming the chart and shape")
    elif n_over_a and a_over_n:
        branch = "Both occur in different cells: the better form depended on the surge shape, naming both"
    else:
        branch = ("Neither: at a common false-alarm rate, applying the factors to the count rather "
                  "than the expectation did not change detection delay in these experiments")
    ae, ne_ = cells_with("A_over_E"), cells_with("N_over_E")
    ea, en = cells_with("E_over_A"), cells_with("E_over_N")
    p4 = bool((ae or ne_) and not ea and not en)
    audit["claim_rules"] = {
        "second_calibration_charts": sorted(f"{a}_{b}" for a, b in triggered),
        "evaluable_primary_cells_N_vs_A": ev_na, "n_evaluable_primary_cells_N_vs_A": len(ev_na),
        "evaluable_primary_cells_N_vs_E": evaluable_pair("N", "E"),
        "evaluable_primary_cells_A_vs_E": evaluable_pair("A", "E"),
        "evaluable_primary_cells_vs_U": {x: evaluable_pair(x, "U") for x in ("N", "A", "E")},
        "N_over_A": n_over_a, "A_over_N": a_over_n,
        "N_over_E": ne_, "E_over_N": en, "A_over_E": ae, "E_over_A": ea,
        "N_over_U": cells_with("N_over_U"), "U_over_N": cells_with("U_over_N"),
        "A_over_U": cells_with("A_over_U"), "U_over_A": cells_with("U_over_A"),
        "E_over_U": cells_with("E_over_U"), "U_over_E": cells_with("U_over_E"),
        "not_evaluable_entries": {f"{r['chart']}/{r['shape']}": [f"{X}_over_{Y}: {r[f'{X}_over_{Y}']}"
                                                                 for X, Y in PAIRS_CAL
                                                                 if not isinstance(r[f"{X}_over_{Y}"], bool)]
                                  for r in table},
        "at_U_nominal_descriptive": {f"{X}_over_{Y}": cells_with(f"{X}_over_{Y}_Unominal_descriptive")
                                     for X, Y in PAIRS_U},
        "abstract_sentence_branch": branch,
        "abstract_sentence_n_evaluable_cells": len(ev_na),
        "P4_narrow_position_stated": p4,
        "P4_rule": "A or N has an established gain over E in >= 1 primary cell and E has an "
                   "established gain over neither A nor N in any primary cell",
    }

    # ------------------------------------------------------------------ audit
    def cal_summary(op):
        return {"|".join(k): {"value": v.get("value"), "rate": v.get("rate"), "status": v["status"]}
                for k, v in CAL[op].items()}
    audit["calibration"] = {op: cal_summary(op) for op in CAL}
    audit["calibration_status_counts"] = cal_df.groupby(["operating_point", "status"]).size().reset_index(
        name="n").to_dict("records")
    audit["quiet_month_check"] = rows_q
    audit["timings_seconds"] = timings
    audit["implementation_choices"] = [
        "Streams: rebuilt with the rules and order of 05_case_studies.py (groupby order of make, "
        "component family; >= 60 severe complaints, then >= 30 in some 24-month window); 371 and 214 asserted.",
        "Monitored rule: z(0) uses the sum over k of the h = 0 baseline values (U raw at T*, E own "
        "delay 0, A and N chain-ladder nowcasts, so A and N share the z(0) mask); MH uses the sum "
        "over k of S_k (A: F_h-weighted). Masks are per arm and input; they do not depend on the chart.",
        "Calibration: tolerance |rate/target - 1| <= 0.02; brackets [0, 20] for L, [0, 50] for CUSUM "
        "H, [-20, 20] for the U shift; bisection until within tolerance or bracket width <= 1e-12 x "
        "max(1, |hi|); Amendment 1 item 2 discrete-limited rule and test for every calibration.",
        "Strict operating point: anchor A, R2, z(0) pinned at L = 3 (status anchor_pinned); every other "
        "chart-arm, including N on the identical z(0) series, calibrated to that rate.",
        "Secondary target 1/60: calibrated; sweep and injection results reported (supplement).",
        "In-control level l_j(y) = (sum of retained developed counts over the existing months of "
        "years y-1..y+1 within 1999-01..2023-06) / (sum of s(m) over the same months), Section 13 "
        "item 6; 2023 contributes only its existing months January-June to both sums, so the Section "
        "5 'twice its January to June total' rule is superseded by the 13.6 formula. The same formula "
        "is used in the first fit (all months retained).",
        "Pearson residuals computed for all 294 months 1999-01..2023-06 with the first-fit mu and "
        "phi0; months with mu = 0 have residual 0 (never excluded); exclusion is one-sided (> 3). "
        "phi refit by moments over retained months in 2005-01..2019-12.",
        "Stream delay pool for cohort t: stream severe consumer complaints in the build_triangle set "
        "(valid delay 0..36) with cohort in [t-12, t+12], cohorts <= 2023-06; fewer than 30 -> "
        "national severe consumer complaints of cohort t.",
        "Simulated histories: one generator (seed 20261130), streams in sweep order; per stream "
        "gamma-Poisson counts (200 x 294), then multinomial delays cohort by cohort.",
        "Stream-size terciles: rank-based thirds of the mean developed monthly count 2005-2019. "
        "Tercile calibration: per tercile at 1/120; a chart-arm not calibratable in a tercile makes "
        "that tercile's hosts unavailable (excluded, not counted as misses) for that arm.",
        "Quiet months: sample sd (ddof 1), bounds inclusive, no floor; simulated quiet months use "
        "the simulated developed counts. Quiet-month alarm rate = alarms in quiet monitored months "
        "/ quiet monitored months, chart states carried through all months.",
        "Quiet-month recalibration (Amendment 1 item 6): a 'chart' is chart x input; if any arm "
        "triggers, all four arms are recalibrated on the 214 real streams' quiet monitored months, "
        "each to its own simulated quiet-month rate, with the same bisection and discrete-limited rule.",
        "Item 4 (unequal achieved rates): applied to the primary family (MH, 1/120, delta = 1 cells; "
        "the recalibrated threshold is shared across shapes). Under the 1/120 calibration the "
        "achieved rates are simulated in-control rates and X is recalibrated on the simulated histories "
        "to Y's achieved rate; under the quiet-month recalibration the achieved rates are real "
        "quiet-month rates and X is recalibrated on real quiet months. The recalibrated X uses its own "
        "uninjected replay for attribution and the clean set of the base calibration.",
        "Claim value per primary cell and ordered pair: 'not evaluable' if an arm is not calibratable "
        "or no clean unit exists or the item 4 recalibration fails; if the chart needs the second "
        "calibration and it is not evaluable there while the first gives a gain, 'not evaluable under "
        "the second calibration'; otherwise True/False (gain must hold under both calibrations).",
        "Abstract branch: formed on primary cells where both N_over_A and A_over_N are evaluable; their "
        "number is stated.",
        "Comparisons with U at nominal: rules (a)-(d) reported descriptively (no item 4, no claim).",
        "Case studies: charts run from 2005-01 over the full period; all alarm months, the monitored "
        "masks and the in-window alarms are saved.",
        "Injection onsets: one generator (seed 20261125), 3 onsets per host in sweep order, "
        "rng.choice without replacement over 2008-01..2021-06.",
        "Injected complaints: one generator (seed 20261132), loop host, onset, shape (step, ramp), "
        "realization, k; Poisson count for delta = 2, delays drawn with replacement from the "
        "national severe consumer complaints of the cohort (valid delay 0..36), then a uniform u per "
        "complaint: level 0.5 if u < 0.25, level 1 if u < 0.5, else level 2 (delta = 0.5 uses level "
        "0.5; delta = 1 levels 0.5 and 1; delta = 2 all). Saved as parquet (injected_complaints.parquet).",
        "Uninjected replay = the real stream (sweep) at the same thresholds; replays are full-period "
        "(2005-01..2023-06) recomputations from the injected triangles.",
        "Clean set per operating point and chart x input: (host, onset) units with no uninjected "
        "alarm in [onset, onset+11] for any calibratable arm (Amendment 1 item 5). For the U nominal "
        "comparisons the arms are U at nominal and E, A, N at their 1/120 thresholds.",
        "Averaging and intervals as Amendment 1 item 7; median and mean delay among detections pooled "
        "over unit-realizations.",
        "Bootstrap: one host-resample matrix of 10,000 (seed 20261131) for the 1 - 0.05/8 percentile "
        "intervals of every cell, and one of 2,000 (seed 20261131, separate generator) for the 95% "
        "intervals; the same matrices for all cells and pairs.",
        "Alarms before onset: mean number of sweep alarms from 2005-01 to onset-1 per (host, onset) "
        "unit, and the share of units with an alarm in [onset-12, onset-1].",
        "z(0) of arm A uses the stored z(0) series of arm N (identity); calibration shared with N "
        "(except the strict anchor).",
    ]
    audit["outputs"] = sorted(os.listdir(OUT))
    audit["run_seconds_total"] = time.time() - t_start
    write_json(os.path.join(OUT, "w10_audit.json"), audit)
    log(f"done in {audit['run_seconds_total']:.1f}s")
    log(json.dumps({k: audit["claim_rules"][k] for k in
                    ("n_evaluable_primary_cells_N_vs_A", "N_over_A", "A_over_N", "N_over_E",
                     "E_over_N", "A_over_E", "E_over_A", "abstract_sentence_branch",
                     "P4_narrow_position_stated")}, indent=1))


if __name__ == "__main__":
    main()
