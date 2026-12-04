"""W7: small samples, fine strata and a minimum cohort size.

    python analysis/17_small_samples.py                 # every stage, then the assembly
    python analysis/17_small_samples.py --stage sim     # one stage (sim | thinning | strata | final)
    python analysis/17_small_samples.py --time          # time a few simulation cells, project, exit

Implements prereg/W7_small_samples.md (frozen; Section 11 takes precedence over the sections it
names), with the Gamma-Poisson estimator of prereg/W5_eb.md Sections 2 to 4 (gp_estimator.py,
used verbatim) and the grid and WIS of prereg/W6_bayes.md Section 5 (scoring.py).

Inputs (read only): Data/processed parquet, results/extended/w6/F_boot_multinomial.npz,
w6/backtest_obs_grid.csv, w6/step4_rerun_audit.json, w11a/live_Fboot_S2.npz, w11a/live_fit_S2.json,
results/audits/live_nowcast.csv (consistency check only).
Outputs: results/extended/w7/ only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
import gp_estimator as gp  # noqa: E402
import scoring  # noqa: E402
from common import (COVERAGE_FIRST, D_CAP, PARQUET, ROOT, RESULTS_EXT, T_CUTOFF,  # noqa: E402
                    W_DEFAULT, p_to_str, str_to_p, write_json)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bt = _load("04_backtest")

OUT = os.path.join(RESULTS_EXT, "w7")
W6 = os.path.join(RESULTS_EXT, "w6")
W11A = os.path.join(RESULTS_EXT, "w11a")
T0 = cl.T0_FLOOR
GRID = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
GCOLS = scoring.GRID_COLS
STREAMS = bt.STREAMS                      # curve index order for the simulation seeds

# Section 2
CF_H = (0, 1, 2, 3, 6, 12)
CF_C = (0.10, 0.25)
# Section 3
SIM_MU = (1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 500)
SIM_H = (0, 1, 2, 3, 6, 12)
DISP = (("poisson", None), ("nb10", 10.0), ("nb2", 2.0))
SCEN = ("stationary", "trend", "surge")
N_REP = 20000
CHUNK = 250                               # fixed within-cell chunk (draw order depends on it)
SIM_SEED = 20261123
TREND = 1.02
# Section 4
TH_K = (5, 10, 20, 50, 100)
N_THIN = 20
B_ARM_A = 200
EVAL_H = (0, 1, 3, 6, 12)
# Section 5
GROUPS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, np.inf))
BANDS = ((1, 2), (2, 5), (5, 10), (10, 20), (20, np.inf))
BIN_FIRST, BIN_LAST = str_to_p("2015-02"), str_to_p("2018-01")
DC_FIRST, DC_LAST = str_to_p("2018-07"), str_to_p("2023-06")
N_DC = 10
DC_SEED = 20261134
BOOT_SEED = 20261135
N_BOOT_STRATA = 1000
# Section 6
C_CL, C_POOL = 0.25, 0.50
EVAL_ORIGINS = list(range(COVERAGE_FIRST, bt.BT_LAST + 1))

IMPLEMENTATION_CHOICES = [
    "Curve index in the Section 3 seed = position in 04_backtest.STREAMS "
    "(all=0, Y0=1, Y1=2, Y2=3, Y3=4, severe=5); dispersion index poisson=0, nb10=1, nb2=2; scenario "
    "index stationary=0, trend=1, surge=2; mu and h indices are positions in the frozen grids.",
    f"Section 3 draws within a cell are made in fixed chunks of {CHUNK} replicates "
    "(80 chunks) from the cell's single generator, in this order per chunk: bootstrap index b*, N of the "
    "scored cohort, N of the 35 preceding cohorts, C of the scored cohort, C of the preceding cohorts, "
    "chain-ladder arrival draws, GP draws (gamma then arrival). Results depend on this fixed chunk size "
    "but not on the number of worker processes.",
    "Section 3: the scored cohort is at age h at the simulated origin; the 35 preceding cohorts are at ages "
    "1..35 excluding h (all drawn); the GP reference set is ages 12..35 excluding the scored cohort (W5 "
    "leave-target-out, so K = 23 at h = 12). Ages 1..11 other than h are drawn but enter no estimator.",
    "Section 3: N ~ Poisson(m) or NegBin(size r, mean m) with numpy p = r / (r + m); C ~ Binomial(N, F_true(age)). "
    "Trend scenario: cohort at age a has mean mu * 1.02^(h - a) (the scored cohort has mean mu; older cohorts "
    "are smaller). Surge: scored cohort mean 2 mu, reference cohorts mu.",
    "Section 3: F'_b = min(F_b* x F_b / F_hat, 1) at every age (the log re-centering of the spec, capped at 1, "
    "Section 11 item 5), with F_hat = cl.fit_F on the full triangle at T = 2026-06 (W = 60) and F_b the 500 "
    "W11a S2 draws; the GP point and its (a, b) use F_b*; its interval hyperparameters a_b, b_b use F'_b.",
    "Section 3: the chain-ladder interval uses 04_backtest.negbin_draw (Step 4's arrival draw, phi = 1e6 sentinel "
    "for Y3 as in Step 4); the GP uses gp_estimator.predictive_draws with sigma = 0, called on (replicate, draw) "
    "arrays (the function broadcasts over a leading axis when sigma = 0); gp.hyperparams is called on "
    "(replicate, draw, K) arrays.",
    "Section 3 metrics: relative bias and relative RMSE are divided by the grid mu in every scenario, including "
    "the surge scenario whose scored cohort has mean 2 mu (literal reading); absolute bias and RMSE are also "
    "saved. Coverage = share with q05 <= N <= q95 of the 500 interval draws (np.percentile, linear). Interval "
    "width at C = 0 = q95 - q05. Closed forms printed beside: sqrt((1 - F)/(F mu)) and sqrt((1 - F)/(F mu) + v_F).",
    "Section 6: mu_CL and mu_pool read on the NegBin size 10 rows (Section 11 item 1); if the criterion holds at "
    "every grid mu the outcome is 'below 1' (threshold at or below the smallest grid value); if it fails at 500 "
    "it is 'not reached at 500'.",
    "Section 2: Var(log F_b(h)) uses ddof = 0 over the 500 W11a S2 draws; the drift term is the mean over the 30 "
    "evaluation origins of (kappa_s(h) |stale_s(T*, h)|)^2, stale read from w6/backtest_obs_grid.csv (rows with "
    "that stream and h) and kappa from w6/step4_rerun_audit.json.",
    "Section 4: thinning draws one uniform per consumer severe complaint row of the processed table, in table "
    "order, from default_rng(20261123 + 1000 k + r); a row is kept if u < p_k. The thinned triangle is then built "
    "with chainladder.build_triangle and censored at each origin.",
    "Section 4 Arm A: chain-ladder and GP draws from default_rng(SeedSequence([thinning seed, 1])), chain ladder "
    "then GP per cell, cells in origin, horizon order; draws: first 200 of the 500 W6 severe draws; chain-ladder "
    "interval = Step 4's rule (bootstrap N, mean-preserving drift via 04_backtest._apply_drift, negbin_draw); "
    "GP = W5 Section 4 with sigma = kappa_severe(h) |stale_severe(T*, h)|.",
    "Section 4 Arm B: Step 4 functions unchanged (run_origins with the multinomial bootstrap and B = N_BOOT = 500, "
    "fit_phi_centred, fit_drift, refit_phi, _sim_draws) on the thinned severe triangle alone, all 66 origins, "
    "default_rng(thinning seed); quantiles at the W6 grid taken from the same _sim_draws draws that Step 4's "
    "simulate() would use (04_backtest.STREAMS set to ('severe',) on the loaded module object only).",
    "Section 4 metrics: realized = the thinned stream's own C(t, 36) from the full thinned table; scale = p_k x "
    "mean un-thinned C(t, 36) of the 30 scored cohorts (T* - h, T* in the evaluation origins). Pooled metric = "
    "over all 20 x 30 cells; between-thinning SD = SD (ddof 1) of the 20 per-thinning metrics.",
    "Section 6 real-data check uses the chain ladder's pooled Arm A relative RMSE against the simulated chain "
    "ladder (severe, NegBin size 10, scenario i, mu = k) at h in {0, 1, 3}. If triggered, mu_CL and mu_pool are "
    "restated for the horizons of the thinning grid (0, 1, 3, 6, 12); h = 2 keeps its simulation value (flagged). "
    "A restated value equal to 5 means 'at or below 5 (smallest thinning level)'; 'not reached at 100' if it fails "
    "at 100.",
    "Section 11 item 2 GP rule (h = 0): paired difference d = relRMSE_GP - relRMSE_CL; thinning: mean of the 20 "
    "per-thinning d, SE = SD(d)/sqrt(20); strata: d on the group, SE = SD of d over 1,000 bootstrap resamples of "
    "strata within the group (default_rng(20261135), groups in order). Criterion: -d > 2 SE. A band is decided "
    "only if its upper edge <= mu_CL(0) of the severe curve (after any restatement; 'not reached' = infinity; "
    "'below 1' = no band); thinning levels used in a band are those with k < mu_CL(0), and all of them must meet "
    "the criterion; a band without such a thinning level cannot meet 'both' and is labelled "
    "'not recommended, mixed evidence'. Group [0, 1) maps to no band (reported only).",
    "Section 5 strata draws: default_rng(SeedSequence([20261123, 5, j])) for the stratum's j-th position in the "
    "sweep order of 05_case_studies (chain ladder then GP per cell, origins then horizons). Chain-ladder interval = "
    "Step 4 rule with the national severe draws (all 500), drift kappa_severe(h)|stale_severe| and phi_severe.",
    "Section 5 group metrics: pooled ratios over all cells (stratum x evaluation origin) of a group at each h; "
    "m-floor share = share of those cells where the point hyperparameters hit W5's m floor.",
    "Section 5 delay-curve check: national curve = national consumer severe stream; F_onestep(tri, T = 2026-06, "
    "D = 36, W = 59), which selects exactly cohorts 2018-07..2023-06 (60 cohorts, asserted); gaps = F_g - F_nat at "
    "h = 0..36; reference gap = 95th percentile over 1,000 resamples of the same statistic (max |gap|, |gap| at "
    "h = 0, 1, 3) where each resample draws the stratum's total C(t, 36) over those cohorts as one multinomial on the "
    "national pmf (diff of the national empirical curve); default_rng(20261134), strata in rank order.",
    "WIS (W6 Section 5, natural scale) is reported for strata and thinning cells (mean per group / per k, h).",
    "Figure: scenario (i) with the NegBin size 10 dispersion (the governing dispersion of Section 11 item 1); "
    "Section 3 names only the scenario.",
    "Strata groups with no stratum are written as explicit rows with n_strata = 0 (group [20, inf) is empty).",
    "The h = 2 'not restated' note applies only if the real-data check triggers a restatement.",
]


# ====================================================================== shared loading
def load_inputs():
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    sev_mask = cons["severity"].to_numpy() >= 1
    sev_tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=T0, mask=sev_mask)
    grid = pd.read_csv(os.path.join(W6, "backtest_obs_grid.csv"))
    aud = json.load(open(os.path.join(W6, "step4_rerun_audit.json"), encoding="utf-8"))
    return cons, sev_mask, sev_tri, grid, aud


def national_origin_ctx(sev_tri, grid, aud):
    """National severe F, W6 draws, stale and kappa at each evaluation origin."""
    Fb_all = np.load(os.path.join(W6, "F_boot_multinomial.npz"))
    g = grid[grid["stream"] == "severe"]
    ctx = {}
    for Ts in EVAL_ORIGINS:
        tc = cl.censor(sev_tri, Ts, D_CAP, t0=T0)
        F = cl.fit_F(tc, Ts, D_CAP, W_DEFAULT, t0=T0)[1]
        gs = g[g["Tstar"] == Ts].set_index("h")
        assert np.allclose(F[gs.index.to_numpy()], gs["F_hat"].to_numpy(), rtol=0, atol=1e-12)
        stale = {int(h): float(v) for h, v in gs["stale"].items()}
        ctx[Ts] = {"F": F, "Fb": np.asarray(Fb_all[f"{Ts}_severe"], dtype=float), "stale": stale}
    kap = {h: float(aud["kappa"].get(f"severe|{h}", 0.0)) for h in range(D_CAP + 1)}
    return ctx, kap, float(aud["phi"]["severe"])


def reference_ages(Ts, t):
    return np.array([u for u in range(Ts - 35, Ts - 12 + 1) if u != t])


def cell_draws(c, Ccum_c, Ts, t, F, Fb, sigma, phi, rng):
    """Chain ladder (Step 4 rule) and GP (W5 Section 4) for one cell. Returns dict."""
    h = Ts - t
    Nb = c / np.maximum(Fb[:, h], 1e-12)
    Nb = bt._apply_drift(Nb[None, :], np.full((1, Nb.size), sigma), rng)[0]
    sim_cl = c + bt.negbin_draw(np.maximum(Nb - c, 0.0), phi, rng)
    tr = reference_ages(Ts, t)
    hr = Ts - tr
    cref = Ccum_c[tr - T0, hr]
    hp = gp.hyperparams(cref, F[hr])
    a, b = float(hp["a"]), float(hp["b"])
    hb = gp.hyperparams(np.broadcast_to(cref, (Fb.shape[0], len(tr))), Fb[:, hr])
    sim_gp = gp.predictive_draws(c, Fb[:, h], hb["a"], hb["b"], sigma, phi, rng)
    return {"C_obs": c, "F_hat": float(F[h]), "sigma": sigma,
            "cl_point": c / F[h], "gp_point": float(gp.point(c, F[h], a, b)),
            "a": a, "b": b, "m_floored": bool(hp["m_floored"]),
            "at_lower": bool(hp["at_lower"]), "at_upper": bool(hp["at_upper"]),
            "cl_q": np.percentile(sim_cl, GRID), "gp_q": np.percentile(sim_gp, GRID)}


def cell_rows(base, d, realized):
    rows = []
    for est in ("cl", "gp"):
        rows.append({**base, "estimator": "chain_ladder" if est == "cl" else "gp",
                     "C_obs": d["C_obs"], "F_hat": d["F_hat"], "sigma": d["sigma"],
                     "point": d[f"{est}_point"], "realized": realized,
                     "a": d["a"], "b": d["b"], "m_floored": d["m_floored"],
                     "at_lower": d["at_lower"], "at_upper": d["at_upper"],
                     **dict(zip(GCOLS, d[f"{est}_q"]))})
    return rows


# ====================================================================== Section 3 simulation
_SIM = {}


def _sim_init(ctx):
    _SIM.update(ctx)


def sim_cell(task):
    ci, mi, hi, di, si = task
    s = STREAMS[ci]
    mu, h = SIM_MU[mi], SIM_H[hi]
    dname, size = DISP[di]
    Fb, Fhat, phi = _SIM["Fb"][s], _SIM["Fhat"][s], _SIM["phi"][s]
    rng = np.random.default_rng(np.random.SeedSequence([SIM_SEED, ci, mi, hi, di, si]))
    pre = np.array([a for a in range(1, 36) if a != h])
    ref = np.array([a for a in range(12, 36) if a != h])
    ref_pos = np.searchsorted(pre, ref)
    m_s = 2.0 * mu if SCEN[si] == "surge" else float(mu)
    m_pre = mu * TREND ** (h - pre) if SCEN[si] == "trend" else np.full(pre.size, float(mu))
    Ftrue = Fhat

    def draw_n(m, shape):
        if size is None:
            return rng.poisson(m, shape)
        return rng.negative_binomial(size, size / (size + m), shape)

    # recentring factors: F'_b = min(F_b* F_b / F_hat, 1)
    ratio_h = Fb[:, h] / Fhat[h]                        # (B,)
    ratio_ref = Fb[:, ref] / Fhat[ref]                  # (B, K)
    acc = {k: 0.0 for k in ("n", "sumN", "n_c0")}
    for est in ("cl", "gp"):
        for k in ("e", "e2", "e4", "cov", "c0_est", "c0_w", "c0_cov", "w"):
            acc[f"{est}_{k}"] = 0.0
    for k in ("m_floored", "at_lower", "at_upper"):
        acc[k] = 0.0
    for _ in range(N_REP // CHUNK):
        n = CHUNK
        bidx = rng.integers(0, Fb.shape[0], n)
        Fs = Fb[bidx]                                    # (n, 37) analyst's factor F_b*
        N_s = draw_n(m_s, n)
        N_p = draw_n(m_pre[None, :], (n, pre.size))
        C_s = rng.binomial(N_s, Ftrue[h]).astype(float)
        C_p = rng.binomial(N_p, Ftrue[pre][None, :]).astype(float)
        cref = C_p[:, ref_pos]
        N = N_s.astype(float)
        # chain ladder
        Fp_h = np.minimum(Fs[:, h, None] * ratio_h[None, :], 1.0)          # (n, B)
        cl_pt = C_s / Fs[:, h]
        Nb = C_s[:, None] / Fp_h
        sim = C_s[:, None] + bt.negbin_draw(np.maximum(Nb - C_s[:, None], 0.0), phi, rng)
        q_cl = np.percentile(sim, [5, 95], axis=1)
        # GP (W5 Sections 2 to 4, drift off)
        hp = gp.hyperparams(cref, Fs[:, ref])
        gp_pt = gp.point(C_s, Fs[:, h], hp["a"], hp["b"])
        Fp_ref = np.minimum(Fs[:, None, ref] * ratio_ref[None, :, :], 1.0)   # (n, B, K)
        hb = gp.hyperparams(cref[:, None, :], Fp_ref)
        dr = gp.predictive_draws(C_s[:, None], Fp_h, hb["a"], hb["b"], 0.0, phi, rng)
        q_gp = np.percentile(dr, [5, 95], axis=1)
        del Fp_ref, hb, dr, sim, Nb
        c0 = C_s == 0
        acc["n"] += n
        acc["sumN"] += N.sum()
        acc["n_c0"] += c0.sum()
        for est, pt, q in (("cl", cl_pt, q_cl), ("gp", gp_pt, q_gp)):
            e = pt - N
            cov = (N >= q[0]) & (N <= q[1])
            w = q[1] - q[0]
            acc[f"{est}_e"] += e.sum()
            acc[f"{est}_e2"] += (e ** 2).sum()
            acc[f"{est}_e4"] += (e ** 4).sum()
            acc[f"{est}_cov"] += cov.sum()
            acc[f"{est}_w"] += w.sum()
            acc[f"{est}_c0_est"] += pt[c0].sum()
            acc[f"{est}_c0_w"] += w[c0].sum()
            acc[f"{est}_c0_cov"] += cov[c0].sum()
        for k in ("m_floored", "at_lower", "at_upper"):
            acc[k] += hp[k].sum()
    n = acc["n"]
    F = float(Fhat[h])
    row = {"curve": s, "mu": mu, "h": h, "dispersion": dname, "scenario": SCEN[si],
           "n_rep": int(n), "F_true": F, "mean_N": acc["sumN"] / n, "share_C0": acc["n_c0"] / n,
           "plugin_limit_cov90": float(2 * norm.cdf(1.645 * np.sqrt(F)) - 1),
           "gp_share_m_floored": acc["m_floored"] / n, "gp_share_at_lower": acc["at_lower"] / n,
           "gp_share_at_upper": acc["at_upper"] / n}
    for est in ("cl", "gp"):
        tag = "chain_ladder" if est == "cl" else "gp"
        me, m2, m4 = acc[f"{est}_e"] / n, acc[f"{est}_e2"] / n, acc[f"{est}_e4"] / n
        rmse = np.sqrt(m2)
        cov = acc[f"{est}_cov"] / n
        nc0 = acc["n_c0"]
        row.update({
            f"{tag}_bias": me, f"{tag}_rmse": rmse,
            f"{tag}_rel_bias": me / mu, f"{tag}_rel_rmse": rmse / mu,
            f"{tag}_rel_bias_mcse": np.sqrt(max(m2 - me ** 2, 0) / n) / mu,
            f"{tag}_rel_rmse_mcse": (np.sqrt(max(m4 - m2 ** 2, 0) / n) / (2 * rmse) / mu) if rmse > 0 else 0.0,
            f"{tag}_cov90": cov, f"{tag}_cov90_mcse": np.sqrt(cov * (1 - cov) / n),
            f"{tag}_mean_width90": acc[f"{est}_w"] / n,
            f"{tag}_C0_mean_est": acc[f"{est}_c0_est"] / nc0 if nc0 else np.nan,
            f"{tag}_C0_mean_width90": acc[f"{est}_c0_w"] / nc0 if nc0 else np.nan,
            f"{tag}_C0_cov90": acc[f"{est}_c0_cov"] / nc0 if nc0 else np.nan})
    return row


def sim_context():
    lb = np.load(os.path.join(W11A, "live_Fboot_S2.npz"))
    aud = json.load(open(os.path.join(W6, "step4_rerun_audit.json"), encoding="utf-8"))
    cons = pd.read_parquet(PARQUET)
    cons = cons[cons["consumer"]]
    Fhat = {}
    for s in STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=T0, severity=sev, mask=msk)
        Fhat[s] = cl.fit_F(tri, T_CUTOFF, D_CAP, W_DEFAULT, t0=T0)[1]
    return {"Fb": {s: np.asarray(lb[s], dtype=float) for s in STREAMS}, "Fhat": Fhat,
            "phi": {s: float(aud["phi"][s]) for s in STREAMS}}


def all_sim_tasks():
    return [(ci, mi, hi, di, si) for ci in range(len(STREAMS)) for mi in range(len(SIM_MU))
            for hi in range(len(SIM_H)) for di in range(len(DISP)) for si in range(len(SCEN))]


def stage_sim(workers):
    ctx = sim_context()
    tasks = all_sim_tasks()
    path = os.path.join(OUT, "sim_results.csv")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_sim_init, initargs=(ctx,)) as ex:
        for i, r in enumerate(ex.map(sim_cell, tasks, chunksize=1)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  sim {i + 1}/{len(tasks)} cells, {el:.0f} s, eta {el / (i + 1) * (len(tasks) - i - 1):.0f} s",
                      flush=True)
                if (i + 1) % 500 == 0:
                    pd.DataFrame(rows).to_csv(path + ".partial", index=False)
    pd.DataFrame(rows).to_csv(path, index=False)
    if os.path.exists(path + ".partial"):
        os.remove(path + ".partial")
    return time.time() - t0


def time_sim(workers):
    ctx = sim_context()
    _sim_init(ctx)
    picks = [(5, 13, 0, 1, 0), (4, 0, 5, 0, 0), (5, 6, 3, 2, 1)]
    out = []
    for t in picks:
        t0 = time.time()
        sim_cell(t)
        out.append(time.time() - t0)
        print(f"  cell {t}: {out[-1]:.1f} s", flush=True)
    n = len(all_sim_tasks())
    per = float(np.mean(out))
    print(f"  {n} cells x {per:.1f} s = {n * per / 3600:.2f} h single process; "
          f"{n * per / 3600 / workers:.2f} h with {workers} workers if they scale")
    return per


# ====================================================================== Section 4 thinning
_TH = {}


def _th_init(ctx):
    _TH.update(ctx)


def thin_job(task):
    k, r = task
    seed = SIM_SEED + 1000 * k + r
    cx = _TH
    rows = cx["rows"]
    p = k / cx["m_sev"]
    keep = np.random.default_rng(seed).random(len(rows)) < p
    tri = cl.build_triangle(rows, T_CUTOFF, D_CAP, t0=T0, mask=keep)
    realized = np.cumsum(tri, axis=1)[:, D_CAP]
    out = []
    # ---------------- Arm A: national F, first 200 draws, drift scale and phi
    rngA = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    for Ts in EVAL_ORIGINS:
        o = cx["nat"][Ts]
        Cc = np.cumsum(cl.censor(tri, Ts, D_CAP, t0=T0), axis=1)
        for h in EVAL_H:
            t = Ts - h
            c = float(Cc[t - T0, h])
            sigma = cx["kap"][h] * abs(o["stale"][h])
            d = cell_draws(c, Cc, Ts, t, o["F"], o["Fb"][:B_ARM_A], sigma, cx["phi"], rngA)
            out += cell_rows({"arm": "A", "k": k, "r": r, "Tstar": Ts, "cohort_p": t, "h": h}, d,
                             float(realized[t - T0]))
    # ---------------- Arm B: Step 4 unchanged on the thinned stream (own F)
    bt.STREAMS = ("severe",)
    rngB = np.random.default_rng(seed)
    obs, draws = bt.run_origins({"severe": tri}, rngB, bt.BOOT_METHODS["multinomial"])
    phi0 = bt.fit_phi_centred(obs, draws)
    sig = bt.fit_drift(obs, draws, phi0)
    phi, _ = bt.refit_phi(obs, draws, sig)
    simd = bt._sim_draws(obs, draws, phi["severe"], sig, "severe", rngB)
    q = np.percentile(simd, GRID, axis=1).T
    sel = (obs["Tstar"] >= COVERAGE_FIRST).to_numpy() & obs["h"].isin(EVAL_H).to_numpy()
    for i in np.where(sel)[0]:
        rw = obs.iloc[i]
        out.append({"arm": "B", "k": k, "r": r, "Tstar": int(rw["Tstar"]), "cohort_p": int(rw["cohort_p"]),
                    "h": int(rw["h"]), "estimator": "chain_ladder", "C_obs": float(rw["C_obs"]),
                    "F_hat": float(rw["F_hat"]), "sigma": np.nan, "point": float(rw["N_hat"]),
                    "realized": float(rw["realized"]), "a": np.nan, "b": np.nan, "m_floored": np.nan,
                    "at_lower": np.nan, "at_upper": np.nan, **dict(zip(GCOLS, q[i]))})
    return out, {"k": k, "r": r, "seed": seed, "n_kept": int(keep.sum()),
                 "armB_phi": float(phi["severe"]),
                 "armB_kappa_h0": float(sig.get(("severe", 0), 0.0))}


def stage_thinning(workers):
    cons, sev_mask, sev_tri, grid, aud = load_inputs()
    nat, kap, phi = national_origin_ctx(sev_tri, grid, aud)
    full = np.cumsum(sev_tri, axis=1)[:, D_CAP]
    m_sev = float(full[str_to_p("2016-01") - T0: str_to_p("2023-06") - T0 + 1].mean())
    rows = cons.loc[sev_mask, ["cohort_p", "delay_m", "report_p", "valid_delay"]].reset_index(drop=True)
    ctx = {"rows": rows, "m_sev": m_sev, "nat": nat, "kap": kap, "phi": phi}
    tasks = [(k, r) for k in TH_K for r in range(N_THIN)]
    t0 = time.time()
    res, meta = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_th_init, initargs=(ctx,)) as ex:
        for i, (o, mt) in enumerate(ex.map(thin_job, tasks, chunksize=1)):
            res += o
            meta.append(mt)
            if (i + 1) % 10 == 0:
                print(f"  thinning {i + 1}/{len(tasks)}, {time.time() - t0:.0f} s", flush=True)
    cells = pd.DataFrame(res)
    # un-thinned realized of the scored cells, for the scale
    cells["realized_unthinned"] = full[cells["cohort_p"].to_numpy() - T0]
    cells.to_csv(os.path.join(OUT, "thinning_cells.csv.gz"), index=False)
    write_json(os.path.join(OUT, "thinning_meta.json"), {"m_sev": m_sev, "p_k": {k: k / m_sev for k in TH_K},
                                                         "jobs": meta, "seconds": time.time() - t0})
    return time.time() - t0


# ====================================================================== Section 5 strata
def select_strata(cons, sev_mask):
    """The stream-wide sweep of 05_case_studies.py: >= 60 severe, >= 30 in some 24-month window."""
    make = cons["make"].astype(str).to_numpy()
    fam = cons["comp_family"].astype(str).to_numpy()
    sub = cons[sev_mask]
    pair = sub.groupby([sub["make"].astype(str), sub["comp_family"].astype(str)], observed=True).size()
    cand = pair[pair >= 60].index.tolist()
    kept = []
    for mk, fm in cand:
        m = sev_mask & (make == mk) & (fam == fm)
        tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=T0, mask=m)
        tot = np.cumsum(tri, axis=1)[:, D_CAP]
        roll = np.convolve(tot, np.ones(24), mode="valid")
        if roll.max() < 30:
            continue
        kept.append((mk, fm, tri))
    return kept, len(cand)


def stage_strata():
    cons, sev_mask, sev_tri, grid, aud = load_inputs()
    nat, kap, phi = national_origin_ctx(sev_tri, grid, aud)
    strata, n_cand = select_strata(cons, sev_mask)
    print(f"  {len(strata)} strata of {n_cand} candidates", flush=True)
    rows, info = [], []
    for j, (mk, fm, tri) in enumerate(strata):
        full = np.cumsum(tri, axis=1)[:, D_CAP]
        size = float(full[BIN_FIRST - T0: BIN_LAST - T0 + 1].mean())
        info.append({"j": j, "make": mk, "comp_family": fm, "bin_mean_C36": size,
                     "dc_total": float(full[DC_FIRST - T0: DC_LAST - T0 + 1].sum())})
        rng = np.random.default_rng(np.random.SeedSequence([SIM_SEED, 5, j]))
        for Ts in EVAL_ORIGINS:
            o = nat[Ts]
            Cc = np.cumsum(cl.censor(tri, Ts, D_CAP, t0=T0), axis=1)
            for h in EVAL_H:
                t = Ts - h
                sigma = kap[h] * abs(o["stale"][h])
                d = cell_draws(float(Cc[t - T0, h]), Cc, Ts, t, o["F"], o["Fb"], sigma, phi, rng)
                rows += cell_rows({"j": j, "Tstar": Ts, "cohort_p": t, "h": h}, d, float(full[t - T0]))
        if (j + 1) % 50 == 0:
            print(f"  strata {j + 1}/{len(strata)}", flush=True)
    info = pd.DataFrame(info)
    edges = [g[0] for g in GROUPS] + [np.inf]
    info["group"] = pd.cut(info["bin_mean_C36"], edges, right=False,
                           labels=[f"[{a:g}, {b:g})" for a, b in GROUPS]).astype(str)
    info.to_csv(os.path.join(OUT, "strata_list.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "strata_cells.csv.gz"), index=False)

    # delay-curve check
    nat_F = cl.F_onestep(sev_tri, T_CUTOFF, D_CAP, 59, t0=T0)
    ncoh = (T_CUTOFF - D_CAP) - max(T0, T_CUTOFF - D_CAP - 59) + 1
    assert ncoh == 60 and T_CUTOFF - D_CAP == DC_LAST and T_CUTOFF - D_CAP - 59 == DC_FIRST
    pmf = np.diff(np.concatenate([[0.0], nat_F]))
    top = info.sort_values("dc_total", ascending=False).head(N_DC)
    rng = np.random.default_rng(DC_SEED)
    dc = []
    for rank, rw in enumerate(top.itertuples(), 1):
        Fg = cl.F_onestep(strata[rw.j][2], T_CUTOFF, D_CAP, 59, t0=T0)
        gap = Fg - nat_F
        n_g = int(round(rw.dc_total))
        cnt = rng.multinomial(n_g, pmf, size=1000)
        Fr = np.cumsum(cnt, axis=1) / n_g
        rg = np.abs(Fr - nat_F[None, :])
        dc.append({"rank": rank, "j": rw.j, "make": rw.make, "comp_family": rw.comp_family,
                   "n_complaints_2018_07_2023_06": n_g,
                   "max_abs_gap": float(np.abs(gap).max()), "h_at_max": int(np.abs(gap).argmax()),
                   "gap_h0": float(gap[0]), "gap_h1": float(gap[1]), "gap_h3": float(gap[3]),
                   "ref95_max_abs_gap": float(np.percentile(rg.max(axis=1), 95)),
                   "ref95_abs_gap_h0": float(np.percentile(rg[:, 0], 95)),
                   "ref95_abs_gap_h1": float(np.percentile(rg[:, 1], 95)),
                   "ref95_abs_gap_h3": float(np.percentile(rg[:, 3], 95)),
                   "ref50_max_abs_gap": float(np.percentile(rg.max(axis=1), 50)),
                   "F_g_h0": float(Fg[0]), "F_nat_h0": float(nat_F[0]),
                   "F_g_h1": float(Fg[1]), "F_nat_h1": float(nat_F[1]),
                   "F_g_h3": float(Fg[3]), "F_nat_h3": float(nat_F[3])})
    dc = pd.DataFrame(dc)
    dc["exceeds_ref95_max"] = dc["max_abs_gap"] > dc["ref95_max_abs_gap"]
    dc.to_csv(os.path.join(OUT, "delay_curve_check.csv"), index=False)
    write_json(os.path.join(OUT, "strata_meta.json"), {"n_candidates": n_cand, "n_strata": len(strata),
                                                       "national_F_onestep": nat_F.tolist()})


# ====================================================================== assembly
def threshold(mus, vals, c):
    """Smallest grid mu with value <= c at that mu and every larger grid mu."""
    ok = np.asarray(vals) <= c
    if not ok[-1]:
        return f"not reached at {mus[-1]:g}", np.inf
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    if i == 0 and mus[0] == SIM_MU[0]:
        return "below 1", 0.0
    return mus[i], float(mus[i])


def metrics(g, scale):
    e = (g["point"] - g["realized"]).to_numpy()
    return {"rel_bias": e.mean() / scale, "rel_mae": np.abs(e).mean() / scale,
            "rel_rmse": np.sqrt((e ** 2).mean()) / scale,
            "cov90": float(((g["realized"] >= g["q05"]) & (g["realized"] <= g["q95"])).mean()),
            "share_C0": float((g["C_obs"] == 0).mean()),
            "wis": float(scoring.wis(g).mean()), "rel_wis": float(scoring.wis(g).mean()) / scale}


def closed_form(Fhat, lb, grid, aud):
    rows = []
    ev = grid[grid["Tstar"] >= COVERAGE_FIRST]
    for s in STREAMS:
        for h in CF_H:
            F = float(Fhat[s][h])
            vboot = float(np.var(np.log(lb[s][:, h])))
            st = ev[(ev["stream"] == s) & (ev["h"] == h)]
            assert len(st) == 30
            kp = float(aud["kappa"].get(f"{s}|{h}", 0.0))
            vdrift = float(np.mean((kp * np.abs(st["stale"].to_numpy())) ** 2))
            vF = vboot + vdrift
            for c in CF_C:
                n1 = (1 - F) / (F * c ** 2)
                n2 = (1 - F) / (F * (c ** 2 - vF)) if c ** 2 > vF else np.nan
                rows.append({"stream": s, "h": h, "c": c, "F_hat": F, "N_min_form1": n1,
                             "v_F_boot": vboot, "v_F_drift": vdrift, "v_F": vF, "kappa": kp,
                             "N_min_form2": n2,
                             "form2_label": "relative RMSE (pooled national factor)",
                             "form2_status": "attainable" if c ** 2 > vF else "not attainable"})
    return pd.DataFrame(rows)


def stage_final(meta_w7, meta_w5, run_seconds):
    cons, sev_mask, sev_tri, grid, aud = load_inputs()
    ctx = sim_context()
    Fhat = ctx["Fhat"]
    lb = ctx["Fb"]
    audit = {"prereg_W7": meta_w7, "prereg_W5": meta_w5, "numpy": np.__version__, "pandas": pd.__version__,
             "implementation_choices": IMPLEMENTATION_CHOICES, "checks": {}}
    # ---- consistency checks
    live = pd.read_csv(os.path.join(ROOT, "results", "audits", "live_nowcast.csv"))
    mx = 0.0
    for r in live.itertuples():
        mx = max(mx, abs(Fhat[r.stream][r.h] - r.F_hat))
    audit["checks"]["F_hat_T2026_06_vs_live_nowcast_max_abs_diff"] = mx
    lf = json.load(open(os.path.join(W11A, "live_fit_S2.json"), encoding="utf-8"))
    audit["checks"]["phi_w6_equals_live_fit_S2"] = all(abs(lf["phi"][s] - aud["phi"][s]) == 0 for s in STREAMS)
    audit["checks"]["kappa_w6_equals_live_fit_S2"] = all(abs(lf["kappa"][k] - aud["kappa"][k]) == 0
                                                         for k in aud["kappa"])
    audit["phi"] = aud["phi"]

    # ---- Section 2
    cf = closed_form(Fhat, lb, grid, aud)
    cf.to_csv(os.path.join(OUT, "closed_form.csv"), index=False)
    vF = cf.drop_duplicates(["stream", "h"]).set_index(["stream", "h"])["v_F"]

    # ---- Section 3
    sim = pd.read_csv(os.path.join(OUT, "sim_results.csv"))
    sim["closed_form1_rel_rmse"] = np.sqrt((1 - sim["F_true"]) / (sim["F_true"] * sim["mu"]))
    sim["closed_form2_rel_rmse"] = np.sqrt((1 - sim["F_true"]) / (sim["F_true"] * sim["mu"])
                                           + [vF[(c, h)] for c, h in zip(sim["curve"], sim["h"])])
    sim.to_csv(os.path.join(OUT, "sim_results.csv"), index=False)
    thr = []
    st = sim[sim["scenario"] == "stationary"]
    for (s, h, dname), g in st.groupby(["curve", "h", "dispersion"]):
        g = g.sort_values("mu")
        mus = g["mu"].to_numpy()
        vals = g["chain_ladder_rel_rmse"].to_numpy()
        lab_cl, _ = threshold(mus, vals, C_CL)
        lab_pool, _ = threshold(mus, vals, C_POOL)
        g_at = g.set_index("mu")
        thr.append({"curve": s, "h": h, "dispersion": dname, "mu_CL": str(lab_cl), "mu_pool": str(lab_pool),
                    "governing": dname == "nb10",
                    "cov90_cl_at_mu_CL": (float(g_at.loc[lab_cl, "chain_ladder_cov90"])
                                          if not isinstance(lab_cl, str) else np.nan),
                    "plugin_limit_cov90": float(g["plugin_limit_cov90"].iloc[0])})
    thr = pd.DataFrame(thr)

    # ---- Section 4
    th = pd.read_csv(os.path.join(OUT, "thinning_cells.csv.gz"))
    tmeta = json.load(open(os.path.join(OUT, "thinning_meta.json"), encoding="utf-8"))
    th_rows, per_r = [], []
    for (arm, est, k, h), g in th.groupby(["arm", "estimator", "k", "h"]):
        p = tmeta["p_k"][str(k)] if str(k) in tmeta["p_k"] else tmeta["p_k"][k]
        scale_un = g[g["r"] == 0]["realized_unthinned"].mean()
        scale = p * scale_un
        pooled = metrics(g, scale)
        pr = pd.DataFrame([{**metrics(gr, scale), "r": r} for r, gr in g.groupby("r")])
        pr = pr.assign(arm=arm, estimator=est, k=k, h=h)
        per_r.append(pr)
        row = {"arm": arm, "estimator": est, "k": k, "h": h, "p_k": p, "scale": scale,
               "n_cells": int(len(g)), **pooled}
        for m in ("rel_bias", "rel_mae", "rel_rmse", "cov90", "share_C0", "rel_wis"):
            row[f"{m}_sd_between"] = float(pr[m].std(ddof=1))
        th_rows.append(row)
    thin = pd.DataFrame(th_rows)
    per_r = pd.concat(per_r, ignore_index=True)
    thin.to_csv(os.path.join(OUT, "thinning_results.csv"), index=False)
    per_r.to_csv(os.path.join(OUT, "thinning_per_thinning.csv"), index=False)

    # ---- Section 6: thresholds and real-data check (severe curve)
    sev_sim = st[(st["curve"] == "severe") & (st["dispersion"] == "nb10")].set_index(["mu", "h"])
    armA_cl = thin[(thin["arm"] == "A") & (thin["estimator"] == "chain_ladder")].set_index(["k", "h"])
    chk = []
    for k in TH_K:
        for h in EVAL_H:
            a = float(armA_cl.loc[(k, h), "rel_rmse"])
            sv = float(sev_sim.loc[(k, h), "chain_ladder_rel_rmse"])
            chk.append({"k": k, "h": h, "armA_cl_rel_rmse": a, "sim_cl_rel_rmse_nb10": sv,
                        "ratio": a / sv, "abs_diff": a - sv,
                        "flag": bool(h <= 3 and a / sv > 1.5 and abs(a - sv) > 0.05)})
    chk = pd.DataFrame(chk)
    chk.to_csv(os.path.join(OUT, "thinning_check.csv"), index=False)
    restate = bool(chk["flag"].any())
    gov = thr[thr["governing"]].copy()
    gov["restated"] = False
    gov["source"] = np.where(gov["curve"] == "Y3", "simulation (not checked on real data)", "simulation")
    if restate:
        for h in EVAL_H:
            vals = armA_cl.loc[[(k, h) for k in TH_K], "rel_rmse"].to_numpy()
            mus = np.array(TH_K, dtype=float)
            out = {}
            for col, c in (("mu_CL", C_CL), ("mu_pool", C_POOL)):
                ok = vals <= c
                if not ok[-1]:
                    out[col] = f"not reached at {TH_K[-1]}"
                else:
                    i = len(ok) - 1
                    while i > 0 and ok[i - 1]:
                        i -= 1
                    out[col] = str(TH_K[i]) + (" (at or below smallest thinning level)" if i == 0 else "")
            ix = (gov["curve"] == "severe") & (gov["h"] == h)
            gov.loc[ix, "mu_CL_simulation"] = gov.loc[ix, "mu_CL"]
            gov.loc[ix, "mu_pool_simulation"] = gov.loc[ix, "mu_pool"]
            gov.loc[ix, "mu_CL"] = out["mu_CL"]
            gov.loc[ix, "mu_pool"] = out["mu_pool"]
            gov.loc[ix, "restated"] = True
            gov.loc[ix, "source"] = "restated from thinning Arm A"
        ix = (gov["curve"] == "severe") & (gov["h"] == 2)
        gov.loc[ix, "source"] = "simulation (h = 2 not in thinning grid; not restated)"
    thr = thr.merge(gov[["curve", "h", "dispersion", "restated", "source"] +
                        [c for c in ("mu_CL_simulation", "mu_pool_simulation") if c in gov]],
                    on=["curve", "h", "dispersion"], how="left")
    for col in ("mu_CL", "mu_pool"):
        m = thr["governing"]
        thr.loc[m, col] = gov.set_index(["curve", "h"]).loc[list(zip(thr.loc[m, "curve"], thr.loc[m, "h"])),
                                                             col].to_numpy()
    thr.to_csv(os.path.join(OUT, "thresholds.csv"), index=False)

    def num(lab):
        if lab == "below 1":
            return 0.0
        if lab.startswith("not reached"):
            return np.inf
        return float(str(lab).split()[0])

    mu_cl0 = gov[(gov["curve"] == "severe") & (gov["h"] == 0)]["mu_CL"].iloc[0]
    mu_cl0_num = num(mu_cl0)

    # ---- Section 5 groups
    sc = pd.read_csv(os.path.join(OUT, "strata_cells.csv.gz"))
    info = pd.read_csv(os.path.join(OUT, "strata_list.csv"))
    sc = sc.merge(info[["j", "group"]], on="j")
    grp_rows = []
    labels = [f"[{a:g}, {b:g})" for a, b in GROUPS]
    for (gname, est, h), g in sc.groupby(["group", "estimator", "h"]):
        my = g["realized"].mean()
        e = (g["point"] - g["realized"]).to_numpy()
        grp_rows.append({"group": gname, "estimator": est, "h": h, "n_strata": int(g["j"].nunique()),
                         "n_cells": int(len(g)), "mean_realized": my,
                         "rel_mean_error": e.mean() / my if my > 0 else np.nan,
                         "rel_mae": np.abs(e).mean() / my if my > 0 else np.nan,
                         "rel_rmse": np.sqrt((e ** 2).mean()) / my if my > 0 else np.nan,
                         "cov90": float(((g["realized"] >= g["q05"]) & (g["realized"] <= g["q95"])).mean()),
                         "share_C0": float((g["C_obs"] == 0).mean()),
                         "share_m_floor": float(g["m_floored"].astype(bool).mean()),
                         "wis": float(scoring.wis(g).mean())})
    present = {r["group"] for r in grp_rows}
    for gname in labels:
        if gname not in present:
            for est in ("chain_ladder", "gp"):
                for h in EVAL_H:
                    grp_rows.append({"group": gname, "estimator": est, "h": h, "n_strata": 0, "n_cells": 0})
    grp = pd.DataFrame(grp_rows)
    grp["group"] = pd.Categorical(grp["group"], labels, ordered=True)
    grp = grp.sort_values(["group", "h", "estimator"])
    # bootstrap over strata at h = 0
    rngb = np.random.default_rng(BOOT_SEED)
    boot = {}
    h0 = sc[sc["h"] == 0]
    for gname in labels:
        g = h0[h0["group"] == gname]
        if g.empty:
            continue
        piv = g.assign(e2=(g["point"] - g["realized"]) ** 2).pivot_table(
            index="j", columns="estimator", values=["e2", "realized"], aggfunc="sum")
        e2c, e2g = piv[("e2", "chain_ladder")].to_numpy(), piv[("e2", "gp")].to_numpy()
        yy = piv[("realized", "chain_ladder")].to_numpy()
        ncell = g[g["estimator"] == "gp"].groupby("j").size().reindex(piv.index).to_numpy()

        def rel(idx, e2):
            n = ncell[idx].sum()
            my = yy[idx].sum() / n
            return np.sqrt(e2[idx].sum() / n) / my if my > 0 else np.nan

        allidx = np.arange(len(yy))
        d_obs = rel(allidx, e2g) - rel(allidx, e2c)
        ds = []
        for _ in range(N_BOOT_STRATA):
            ii = rngb.integers(0, len(yy), len(yy))
            ds.append(rel(ii, e2g) - rel(ii, e2c))
        ds = np.array(ds)
        se = float(np.nanstd(ds, ddof=1))
        boot[gname] = {"n_strata": int(len(yy)), "d_gp_minus_cl": float(d_obs), "se_boot": se,
                       "n_boot_nan": int(np.isnan(ds).sum()),
                       "meets": bool(np.isfinite(d_obs) and -d_obs > 2 * se)}
    grp.to_csv(os.path.join(OUT, "strata_groups.csv"), index=False)

    # thinning paired differences at h = 0 (Arm A)
    pa = per_r[(per_r["arm"] == "A") & (per_r["h"] == 0)].pivot_table(index=["k", "r"], columns="estimator",
                                                                      values="rel_rmse")
    thin_gp = {}
    for k in TH_K:
        d = (pa.loc[k, "gp"] - pa.loc[k, "chain_ladder"]).to_numpy()
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        thin_gp[k] = {"mean_d_gp_minus_cl": float(d.mean()), "se": se, "meets": bool(-d.mean() > 2 * se),
                      "below_mu_CL0": bool(k < mu_cl0_num)}

    # GP recommendation by band
    rec = []
    for lo, hi in BANDS:
        lab = f"[{lo:g}, {hi:g})"
        ks = [k for k in TH_K if lo <= k < hi and k < mu_cl0_num]
        below = hi <= mu_cl0_num
        if not below:
            rec.append({"band": lab, "decided": False, "outcome": "not applicable (band not below mu_CL(0))",
                        "thinning_k": ks, "thinning_meets": None, "strata_meets": boot.get(lab, {}).get("meets")})
            continue
        t_ok = bool(ks) and all(thin_gp[k]["meets"] for k in ks)
        s_ok = bool(boot.get(lab, {}).get("meets", False))
        rec.append({"band": lab, "decided": True,
                    "outcome": "GP recommended" if (t_ok and s_ok) else "not recommended, mixed evidence",
                    "thinning_k": ks, "thinning_meets": (t_ok if ks else "no thinning level in band"),
                    "strata_meets": s_ok})

    # ---- figure
    make_figure(sim)

    audit.update({
        "closed_form_N_min": cf.to_dict("records"),
        "thresholds_governing_nb10": gov.to_dict("records"),
        "thresholds_all_dispersions": thr.to_dict("records"),
        "real_data_check": {"rule": "ratio > 1.5 and |diff| > 0.05 at any h <= 3 for some k (severe, Arm A chain "
                                    "ladder vs simulation NegBin 10, scenario i)",
                            "cells": chk.to_dict("records"), "restated_severe_thresholds": restate},
        "mu_CL0_severe_used_for_GP_rule": mu_cl0,
        "gp_rule_thinning_h0": {str(k): v for k, v in thin_gp.items()},
        "gp_rule_strata_h0": boot,
        "gp_recommendation_by_band": rec,
        "thinning_m_sev": tmeta["m_sev"], "thinning_p_k": tmeta["p_k"],
        "strata_groups_counts": info["group"].value_counts().to_dict(),
        "delay_curve_check": pd.read_csv(os.path.join(OUT, "delay_curve_check.csv")).to_dict("records"),
        "run_seconds": run_seconds,
    })
    write_json(os.path.join(OUT, "w7_audit.json"), audit)
    print(json.dumps({"mu_CL0_severe": mu_cl0, "restated": restate, "gp_bands": rec}, indent=1, default=str))


def make_figure(sim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle
    figstyle.apply()
    d = sim[(sim["scenario"] == "stationary") & (sim["dispersion"] == "nb10")]
    fig, axes = plt.subplots(2, 2, figsize=(figstyle.W2, 4.6), sharex=True)
    cmap = plt.get_cmap("viridis")
    cols = {h: cmap(i / (len(SIM_H) - 1) * 0.9) for i, h in enumerate(SIM_H)}
    for j, (s, title) in enumerate((("severe", "Severe curve"), ("Y3", "Fatality curve"))):
        for h in SIM_H:
            g = d[(d["curve"] == s) & (d["h"] == h)].sort_values("mu")
            for est, ls in (("chain_ladder", "-"), ("gp", "--")):
                axes[0, j].plot(g["mu"], g[f"{est}_rel_rmse"], ls=ls, color=cols[h], lw=0.9,
                                label=f"h = {h}" if est == "chain_ladder" else None)
                axes[1, j].plot(g["mu"], g[f"{est}_cov90"], ls=ls, color=cols[h], lw=0.9)
        axes[0, j].axhline(C_CL, color="0.4", lw=0.5, ls=":")
        axes[0, j].axhline(C_POOL, color="0.4", lw=0.5, ls=":")
        axes[1, j].axhline(0.90, color="0.4", lw=0.5, ls=":")
        axes[0, j].set_title(title)
        axes[0, j].set_yscale("log")
        axes[1, j].set_xscale("log")
        axes[1, j].set_xlabel("Expected eventual cohort size (mu)")
        axes[1, j].set_ylim(0.4, 1.0)
    axes[0, 0].set_ylabel("Relative RMSE")
    axes[1, 0].set_ylabel("90% interval coverage")
    axes[0, 0].legend(frameon=False, fontsize=6, ncol=2)
    axes[1, 1].plot([], [], "k-", lw=0.9, label="chain ladder")
    axes[1, 1].plot([], [], "k--", lw=0.9, label="Gamma-Poisson")
    axes[1, 1].legend(frameon=False, fontsize=6, loc="lower right")
    for ax, lab in zip(axes.flat, "abcd"):
        figstyle.panel_label(ax, lab)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_w7_small_samples.{ext}"), dpi=600 if ext == "png" else None)
    plt.close(fig)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=("all", "sim", "thinning", "strata", "final"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()
    from prereg_guard import require_frozen
    meta_w7 = require_frozen("W7_small_samples.md")
    meta_w5 = require_frozen("W5_eb.md")
    os.makedirs(OUT, exist_ok=True)
    if args.time:
        time_sim(args.workers)
        return
    secs_path = os.path.join(OUT, "stage_seconds.json")
    secs = json.load(open(secs_path)) if os.path.exists(secs_path) else {}
    if args.stage in ("all", "strata"):
        t = time.time()
        stage_strata()
        secs["strata"] = time.time() - t
        write_json(secs_path, secs)
    if args.stage in ("all", "thinning"):
        secs["thinning"] = stage_thinning(args.workers)
        write_json(secs_path, secs)
    if args.stage in ("all", "sim"):
        secs["sim"] = stage_sim(args.workers)
        write_json(secs_path, secs)
    if args.stage in ("all", "final"):
        t = time.time()
        stage_final(meta_w7, meta_w5, secs)
        secs["final"] = time.time() - t
        write_json(secs_path, secs)


if __name__ == "__main__":
    main()
