"""W4: diagnostics of the chain-ladder assumptions.

    python analysis/15_cl_diagnostics.py [B]

Implements prereg/W4_diagnostics.md (frozen). B = simulation replicates for the null
distributions (default 1,000, the pre-specified value; a smaller B is for testing only and
is recorded in the audit). Outputs to results/extended/w4/.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
from common import D_CAP, PARQUET, RESULTS_EXT, T_CUTOFF, str_to_p, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w4")
DATA_SHA = "2ee0e409b4a8bcf42e09a3e86546df199eab75a298c301b3f7a43f47aee7d3ac"
W = 60
T0 = cl.T0_FLOOR
ORIGINS = {"2026-06": T_CUTOFF, "2018-01": str_to_p("2018-01"), "2021-01": str_to_p("2021-01")}
BANDS = {"d0": range(0, 1), "d1-3": range(1, 4), "d4-12": range(4, 13), "d13-35": range(13, 36)}
LARGE = ("all", "Y0", "severe")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def logit2(x, events, trials, iters=30):
    """Vectorized IRLS for logit(p) = a + b x, rows = independent problems.

    x, events, trials: (P, K) arrays with trials = 0 marking unused cells.
    Returns a, b, p (P, K), converged (P,), and the quasi-binomial SE of b."""
    P, K = x.shape
    w_use = trials > 0
    pbar = np.where(w_use.sum(1) > 0, events.sum(1) / np.maximum(trials.sum(1), 1), 0.5)
    a = np.log(np.clip(pbar, 1e-6, 1 - 1e-6) / (1 - np.clip(pbar, 1e-6, 1 - 1e-6)))
    b = np.zeros(P)
    conv = np.zeros(P, dtype=bool)
    for _ in range(iters):
        eta = a[:, None] + b[:, None] * x
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        wt = trials * p * (1 - p)
        z = eta + np.where(wt > 0, (events - trials * p) / np.maximum(wt, 1e-300), 0)
        s0, s1, s2 = wt.sum(1), (wt * x).sum(1), (wt * x * x).sum(1)
        t0, t1 = (wt * z).sum(1), (wt * x * z).sum(1)
        det = s0 * s2 - s1 * s1
        ok = det > 1e-12
        na = np.where(ok, (s2 * t0 - s1 * t1) / np.where(ok, det, 1), a)
        nb = np.where(ok, (s0 * t1 - s1 * t0) / np.where(ok, det, 1), b)
        conv = ok & (np.abs(na - a) < 1e-9) & (np.abs(nb - b) < 1e-9)
        a, b = na, nb
    eta = a[:, None] + b[:, None] * x
    p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
    wt = trials * p * (1 - p)
    s0, s1, s2 = wt.sum(1), (wt * x).sum(1), (wt * x * x).sum(1)
    det = s0 * s2 - s1 * s1
    k = w_use.sum(1)
    pearson = np.where(w_use, (events - trials * p) ** 2 / np.maximum(trials * p * (1 - p), 1e-300), 0).sum(1)
    scale = np.where(k > 2, pearson / np.maximum(k - 2, 1), 1.0)
    se_b = np.sqrt(np.maximum(s0 / np.maximum(det, 1e-300), 0) * np.maximum(scale, 1e-12))
    return a, b, p, conv & np.isfinite(b), se_b


def step_arrays(tri, T):
    """For each step d: cohort months, C(t,d), C(t,d+1) over W_d (61 cohorts at most)."""
    C = np.cumsum(tri, axis=1)
    out = []
    for d in range(D_CAP):
        tmax, tmin = T - d - 1, max(T0, T - d - 1 - W)
        if tmax < tmin:
            out.append(None)
            continue
        t = np.arange(tmin, tmax + 1)
        i = t - T0
        out.append((t, C[i, d], C[i, d + 1]))
    return out


def statistics(tri, T, lam, detail=False):
    """Items 1, 2, 3, 6, 7 (and E_c) for one triangle. Returns a dict (and cell tables)."""
    steps = step_arrays(tri, T)
    rows = []
    skipped = []
    for d, s in enumerate(steps):
        if s is None:
            skipped.append(d)
            continue
        t, c0, c1 = s
        inc = c1 > 0
        if inc.sum() == 0:
            skipped.append(d)
            continue
        q = 1 - 1 / lam[d]
        n = (c1 - c0)[inc]
        if q <= 0 or n.sum() == 0:
            skipped.append(d)
            continue
        c1i, c0i, ti = c1[inc], c0[inc], t[inc]
        m = q * c1i
        r = (n - m) / np.sqrt(c1i * q * (1 - q))
        rows.append(pd.DataFrame({"d": d, "t": ti, "cal": ti + d + 1, "c0": c0i, "c1": c1i,
                                  "n": n, "m": m, "r": r}))
    if not rows:
        return None
    cells = pd.concat(rows, ignore_index=True)
    K = cells.groupby("d").size()
    df_tot = int((K[K >= 2] - 1).sum())
    omega = float((cells["r"] ** 2).sum() / max(df_tot, 1))
    om_band = {}
    for bname, rng in BANDS.items():
        sub = cells[cells["d"].isin(list(rng))]
        Kb = sub.groupby("d").size()
        dfb = int((Kb[Kb >= 2] - 1).sum())
        om_band[bname] = float((sub["r"] ** 2).sum() / dfb) if dfb > 0 else np.nan
    chi_d = cells.groupby("d")["r"].apply(lambda r: float((r ** 2).sum()))
    chi_tot, chi_df = float(chi_d.sum()), df_tot
    # detrended residuals from per-step logit fits (item 5) for items 6 and 7
    ds = sorted(cells["d"].unique())
    Kmax = int(K.max())
    X = np.zeros((len(ds), Kmax)); E = np.zeros_like(X); N = np.zeros_like(X)
    for j, d in enumerate(ds):
        g = cells[cells["d"] == d]
        k = len(g)
        X[j, :k] = (g["t"].to_numpy() - T) / 60.0
        E[j, :k] = g["n"].to_numpy(); N[j, :k] = g["c1"].to_numpy()
    a, b, p, conv, se_b = logit2(X, E, N)
    det_r = []
    for j, d in enumerate(ds):
        g = cells[cells["d"] == d]
        k = len(g)
        pj = p[j, :k]
        det_r.append((E[j, :k] - N[j, :k] * pj) / np.sqrt(np.maximum(N[j, :k] * pj * (1 - pj), 1e-300)))
    cells["r_detr"] = np.concatenate(det_r)
    band_of = {d: bname for bname, rng in BANDS.items() for d in rng}
    cells["om"] = cells["d"].map(lambda d: om_band.get(band_of[d], omega))
    cells["om"] = cells["om"].fillna(omega)
    cal = cells.groupby("cal").agg(sr=("r", "sum"), srd=("r_detr", "sum"), om=("om", "sum"),
                                   nm=("n", "sum"), mm=("m", "sum"))
    x_cal = float((cal["sr"] ** 2 / cal["om"]).sum())
    x_cal_d = float((cal["srd"] ** 2 / cal["om"]).sum())
    x_df = int(len(cal) - 1)
    e_c_sd = float(((cal["nm"] - cal["mm"]) / cal["mm"].replace(0, np.nan)).std(ddof=1))
    # successive factors (item 7): Fisher z over steps, detrended (primary) and raw
    succ = {}
    for kind in ("detr", "raw"):
        zs, ws, skipped_c = [], [], 0
        lf = {}
        for d in ds:
            g = cells[(cells["d"] == d) & (cells["c0"] > 0)]
            y = np.log(g["c1"].to_numpy() / g["c0"].to_numpy())
            tt = g["t"].to_numpy().astype(float)
            if kind == "detr" and len(y) >= 3:
                coef = np.polyfit(tt, y, 1)
                y = y - np.polyval(coef, tt)
            lf[d] = pd.Series(y, index=g["t"].to_numpy())
        for d in ds:
            if d + 1 not in lf:
                continue
            j = lf[d].index.intersection(lf[d + 1].index)
            if len(j) < 4:
                continue
            u, v = lf[d][j].to_numpy(), lf[d + 1][j].to_numpy()
            if np.ptp(u) == 0 or np.ptp(v) == 0:
                skipped_c += 1
                continue
            rho = stats.spearmanr(u, v).correlation
            zs.append(np.arctanh(np.clip(rho, -0.999999, 0.999999))); ws.append(len(j) - 3)
        if ws:
            zbar = float(np.dot(zs, ws) / np.sum(ws))
            se = 1 / np.sqrt(np.sum(ws))
            succ[kind] = {"rho": float(np.tanh(zbar)), "z": zbar / se,
                          "p_asym": float(2 * stats.norm.sf(abs(zbar / se))), "steps_skipped": skipped_c}
        else:
            succ[kind] = {"rho": np.nan, "z": np.nan, "p_asym": np.nan, "steps_skipped": skipped_c}
    res = {"omega": omega, "omega_band": om_band, "chi": chi_tot, "chi_df": chi_df,
           "x_cal": x_cal, "x_cal_detr": x_cal_d, "x_cal_df": x_df, "e_c_sd": e_c_sd,
           "succ_detr_z": succ["detr"]["z"], "succ": succ, "skipped_steps": skipped}
    if detail:
        trend = pd.DataFrame({"d": ds, "slope_per60": b, "se": se_b, "converged": conv,
                              "events": E.sum(1)})
        trend["usable"] = trend["converged"] & (trend["events"] >= 5)
        return res, cells, trend, chi_d
    return res


def tau_steps(cells, lam):
    rows = []
    for d, g in cells.groupby("d"):
        g = g[g["c0"] > 0]
        if len(g) < 2:
            continue
        y = np.log(g["c1"] / g["c0"])
        v = (lam[d] - 1) / g["c1"]
        s2 = float(np.var(y, ddof=1))
        rows.append({"d": d, "K": len(g), "tau": float(np.sqrt(max(s2 - v.mean(), 0))),
                     "median_c0": float(g["c0"].median()),
                     "interpretable": bool(g["c0"].median() >= 30)})
    return pd.DataFrame(rows)


def tau_F(tri, T, h, rng, B=1000):
    C = np.cumsum(tri, axis=1)
    t = np.arange(max(T0, T - 72), T - 12 + 1)
    i = t - T0
    c12, ch = C[i, 12], C[i, h]
    keep = ch > 0
    drop_share = float(1 - keep.mean())
    c12, ch = c12[keep], ch[keep]

    def est(a, b_):
        q = 1 - a.sum() / b_.sum()
        g = np.log(b_ / a)
        v = q / ((1 - q) * b_) if 0 < q < 1 else np.zeros_like(b_)
        return float(np.sqrt(max(np.var(g, ddof=1) - v.mean(), 0)))
    point = est(ch, c12)
    boots = []
    for _ in range(B):
        j = rng.integers(0, len(ch), len(ch))
        boots.append(est(ch[j], c12[j]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"h": h, "tau_F": point, "lo95": float(lo), "hi95": float(hi), "n": int(len(ch)),
            "dropped_share": drop_share, "interpretable": drop_share <= 0.10}


def pooled_slope(tri, T, rng, B=1000):
    C = np.cumsum(tri, axis=1)
    t = np.arange(max(T0, T - 72), T - 12 + 1)
    i = t - T0
    c12, c0 = C[i, 12], C[i, 0]
    k = c0 > 0
    y, x, w = np.log(c12[k] / c0[k]), (t[k] - T) / 60.0, c12[k]

    def slope(xx, yy, ww):
        xm, ym = np.average(xx, weights=ww), np.average(yy, weights=ww)
        return float(np.sum(ww * (xx - xm) * (yy - ym)) / np.sum(ww * (xx - xm) ** 2))
    s = slope(x, y, w)
    bs = [slope(x[j], y[j], w[j]) for j in (rng.integers(0, len(x), len(x)) for _ in range(B))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"slope_log_g0_per60": s, "lo95": float(lo), "hi95": float(hi)}


def simulate_null(tri, T, lam, rng, B):
    """Item 8: backward-binomial draws under homogeneity, recursively from the top column."""
    n_t = int(T - T0) + 1
    C = np.cumsum(tri, axis=1)[:n_t]
    top = np.minimum(T - (np.arange(n_t) + T0), D_CAP)
    sims = []
    for _ in range(B):
        S = np.zeros_like(C)
        S[np.arange(n_t), top] = C[np.arange(n_t), top]
        for d in range(D_CAP - 1, -1, -1):
            rows = top > d
            S[rows, d] = rng.binomial(S[rows, d + 1].astype(np.int64), 1.0 / lam[d])
        trs = np.diff(np.concatenate([np.zeros((n_t, 1)), S], axis=1), axis=1)
        trs = cl.censor(trs, T, D_CAP, t0=T0)
        lam_s = cl.dev_factors(trs, T, D_CAP, W, t0=T0)
        sims.append(statistics(trs, T, lam_s))
    return sims


def group_similarity(cons, rng):
    blocks = {"2018-07..2023-06": ("2018-07", "2023-06"), "2010-02..2015-01": ("2010-02", "2015-01"),
              "2013-02..2018-01": ("2013-02", "2018-01")}
    hs = [0, 1, 3, 6, 12]
    rows = []
    for bname, (a, b) in blocks.items():
        pa, pb = str_to_p(a), str_to_p(b)
        blk = cons[(cons["cohort_p"] >= pa) & (cons["cohort_p"] <= pb) & cons["valid_delay"]
                   & (cons["delay_m"] >= 0) & (cons["delay_m"] <= D_CAP)]
        sev = blk[blk["severity"] >= 1]
        top_make = sev["make"].astype(str).value_counts().head(5).index
        top_fam = sev["comp_family"].astype(str).value_counts().head(5).index
        specs = ([("all", "severity", str(s), blk) for s in range(4)]
                 + [("severe", "severity", str(s), sev) for s in (1, 2, 3)]
                 + [("all", "channel", c, blk) for c in ("IVOQ", "EVOQ", "VOQ", "MAVQ")]
                 + [("severe", "make", m, sev) for m in top_make]
                 + [("severe", "comp_family", f, sev) for f in top_fam])
        for pool_name, var, lev, pool in specs:
            col = pool["cmpl_type"].astype(str) if var == "channel" else pool[var].astype(str)
            g, comp = pool[col == lev], pool[col != lev]
            pmf_pool = np.bincount(pool["delay_m"].astype(int), minlength=D_CAP + 1) / len(pool)
            Fp = np.cumsum(pmf_pool)

            def Fof(x):
                return np.cumsum(np.bincount(x["delay_m"].astype(int), minlength=D_CAP + 1)) / max(len(x), 1)
            Fg, Fc = Fof(g), Fof(comp)
            ref = np.array([np.cumsum(rng.multinomial(len(g), pmf_pool)) / max(len(g), 1)
                            for _ in range(1000)]) if len(g) > 0 else None
            for h in hs:
                e = np.log(Fp[h] / Fg[h]) if Fg[h] > 0 else np.nan
                ec = np.log(Fc[h] / Fg[h]) if Fg[h] > 0 and Fc[h] > 0 else np.nan
                bound = (float(np.nanpercentile(np.abs(np.log(Fp[h] / np.where(ref[:, h] > 0, ref[:, h], np.nan))), 97.5))
                         if ref is not None else np.nan)
                rows.append({"block": bname, "pool": pool_name, "var": var, "group": lev,
                             "n": int(len(g)), "share": len(g) / len(pool), "h": h,
                             "e_vs_pool": e, "e_vs_complement": ec, "bound97_5": bound,
                             "too_small": len(g) < 200})
    gs = pd.DataFrame(rows)
    flag = (gs.assign(big=lambda x: (x["h"] <= 3) & (x["e_vs_pool"].abs() > 0.05)
                      & (x["e_vs_pool"].abs() > x["bound97_5"]) & ~x["too_small"])
            .groupby(["block", "pool", "var", "group"])["big"].any().rename("dissimilar").reset_index())
    return gs, flag


def main():
    meta = require_frozen("W4_diagnostics.md")
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    t_start = time.time()
    if hashlib.sha256(open(PARQUET, "rb").read()).hexdigest() != DATA_SHA:
        raise SystemExit("data file hash does not match the pinned value")
    for v in ("NOWCAST_RAW", "NOWCAST_OUT", "NOWCAST_CUTOFF"):
        if os.environ.get(v):
            raise SystemExit(f"{v} must be unset")
    os.makedirs(OUT, exist_ok=True)
    bt = load("04_backtest")
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    tris = {}
    for s in bt.STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tris[s] = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=T0, severity=sev, mask=msk)
    rng_tf, rng_sl, rng_sim, rng_gs = (np.random.default_rng(x) for x in
                                       (20261126, 20261127, 20261128, 20261129))
    table, per_step, trend_rows, tauF_rows, sim_rows = [], [], [], [], []
    for oname, T in ORIGINS.items():
        for s in bt.STREAMS:
            tri = cl.censor(tris[s], T, D_CAP, t0=T0)
            log = []
            lam = cl.dev_factors(tri, T, D_CAP, W, t0=T0, log=log)
            obs, cells, trend, chi_d = statistics(tri, T, lam, detail=True)
            taus = tau_steps(cells, lam)
            tfs = [tau_F(tri, T, h, rng_tf) for h in (0, 1, 3)]
            ps = pooled_slope(tri, T, rng_sl)
            sims = simulate_null(tri, T, lam, rng_sim, B)
            sp = {}
            for key in ("omega", "chi", "x_cal", "x_cal_detr", "e_c_sd"):
                vals = np.array([x[key] for x in sims if x is not None])
                sp[key] = float((np.sum(vals >= obs[key]) + 1) / (len(vals) + 1))
            zvals = np.array([abs(x["succ_detr_z"]) for x in sims if x is not None and np.isfinite(x["succ_detr_z"])])
            sp["succ_detr"] = float((np.sum(zvals >= abs(obs["succ_detr_z"])) + 1) / (len(zvals) + 1))
            sp["e_c_sd_null_mean"] = float(np.mean([x["e_c_sd"] for x in sims if x is not None]))
            use = trend[trend["usable"]]
            signs = np.sign(use["slope_per60"].to_numpy())
            signs = signs[signs != 0]
            sign_p = float(stats.binomtest(int((signs < 0).sum()), len(signs), 0.5).pvalue) if len(signs) else np.nan
            d0 = trend[trend["d"] == 0]
            row = {"origin": oname, "stream": s, "omega": obs["omega"], **{f"omega_{k}": v for k, v in obs["omega_band"].items()},
                   "chi": obs["chi"], "chi_df": obs["chi_df"], "chi_p_asym": float(stats.chi2.sf(obs["chi"], obs["chi_df"])),
                   "chi_p_sim": sp["chi"], "omega_p_sim": sp["omega"],
                   "tauF0": tfs[0]["tau_F"], "tauF0_lo": tfs[0]["lo95"], "tauF0_hi": tfs[0]["hi95"],
                   "tauF1": tfs[1]["tau_F"], "tauF1_lo": tfs[1]["lo95"], "tauF1_hi": tfs[1]["hi95"],
                   "tauF3": tfs[2]["tau_F"], "tauF3_lo": tfs[2]["lo95"], "tauF3_hi": tfs[2]["hi95"],
                   "tauF_interpretable": all(x["interpretable"] for x in tfs),
                   "slope_d0_per60": float(d0["slope_per60"].iloc[0]) if len(d0) and bool(d0["usable"].iloc[0]) else np.nan,
                   "slope_d0_se": float(d0["se"].iloc[0]) if len(d0) and bool(d0["usable"].iloc[0]) else np.nan,
                   "sign_neg": int((signs < 0).sum()), "sign_n": int(len(signs)), "sign_p": sign_p,
                   "pooled_slope": ps["slope_log_g0_per60"], "pooled_slope_lo": ps["lo95"], "pooled_slope_hi": ps["hi95"],
                   "x_cal": obs["x_cal"], "x_cal_detr": obs["x_cal_detr"], "x_cal_df": obs["x_cal_df"],
                   "x_cal_detr_p_sim": sp["x_cal_detr"], "x_cal_detr_p_asym": float(stats.chi2.sf(obs["x_cal_detr"], obs["x_cal_df"])),
                   "e_c_sd": obs["e_c_sd"], "e_c_sd_null": sp["e_c_sd_null_mean"],
                   "succ_rho_detr": obs["succ"]["detr"]["rho"], "succ_p_sim": sp["succ_detr"],
                   "succ_p_asym": obs["succ"]["detr"]["p_asym"], "succ_rho_raw": obs["succ"]["raw"]["rho"],
                   "skipped_steps": len(obs["skipped_steps"]), "window_extensions": len(log),
                   "median_c0_d0": float(cells[cells["d"] == 0]["c0"].median()) if (cells["d"] == 0).any() else np.nan}
            table.append(row)
            taus.assign(origin=oname, stream=s).merge(chi_d.rename("chi").reset_index(), on="d", how="left")\
                .pipe(per_step.append)
            trend_rows.append(trend.assign(origin=oname, stream=s))
            if oname == "2026-06" and s == "severe":
                cells.to_csv(os.path.join(OUT, "residual_cells_severe_202606.csv"), index=False)
            cells.assign(origin=oname, stream=s).to_csv(
                os.path.join(OUT, f"residual_cells_{s}_{oname}.csv"), index=False)
            print(f"  {oname} {s}: omega {obs['omega']:.2f}, tauF0 {tfs[0]['tau_F']:.3f}", flush=True)
    tab = pd.DataFrame(table)
    tab.to_csv(os.path.join(OUT, "diagnostics_table.csv"), index=False)
    pd.concat(per_step).to_csv(os.path.join(OUT, "per_step.csv"), index=False)
    pd.concat(trend_rows).to_csv(os.path.join(OUT, "trend_per_step.csv"), index=False)
    gs, flag = group_similarity(cons, rng_gs)
    gs.to_csv(os.path.join(OUT, "group_similarity.csv"), index=False)
    flag.to_csv(os.path.join(OUT, "group_dissimilar.csv"), index=False)
    # P3 decision (Section 6)
    cur = tab[(tab["origin"] == "2026-06") & tab["stream"].isin(LARGE)]
    exceed = cur[(cur[["tauF0", "tauF1", "tauF3"]] > 0.05).any(axis=1)]
    p3 = {"holds": bool(exceed.empty), "exceeding_streams": exceed["stream"].tolist(),
          "non_rejecting_large_streams": cur[cur["chi_p_sim"] >= 0.05]["stream"].tolist(),
          "historical_above_0.05": tab[(tab["origin"] != "2026-06") & tab["stream"].isin(LARGE)
                                       & (tab[["tauF0", "tauF1", "tauF3"]] > 0.05).any(axis=1)][["origin", "stream"]].to_dict("records")}
    write_json(os.path.join(OUT, "w4_audit.json"), {"prereg": meta, "B": B, "data_sha256": DATA_SHA,
                                                   "P3": p3, "seconds": round(time.time() - t_start, 1)})
    print("P3", p3, f"({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
