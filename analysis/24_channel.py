"""W9: channel-stratified maturity factors scored against the pooled chain ladder.

    python analysis/24_channel.py

Implements prereg/W9_channel.md (frozen, Section 11 corrections). Pooled comparator read from the
W6 Step 4 rerun (results/extended/w6/backtest_obs_grid.csv, F_boot_multinomial.npz). Outputs results/extended/w9/.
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
import scoring  # noqa: E402
from common import (COVERAGE_FIRST, D_CAP, PARQUET, PHI_FIT_LAST, RESULTS_EXT, T_CUTOFF,  # noqa: E402
                    W_DEFAULT, write_json)
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w9")
W6 = os.path.join(RESULTS_EXT, "w6")
CHANNELS = ("IVOQ", "EVOQ", "VOQ", "MAVQ")
GRID = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
B = 500


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def units_at(ch_tris, Ts, t0):
    """Pooling decision at origin Ts (W9 Section 2)."""
    stats = {}
    for c, tri in ch_tris.items():
        tc = cl.censor(tri, Ts, D_CAP, t0=t0)
        C = np.cumsum(tc, axis=1)
        mat = np.arange(Ts - 95, Ts - 36 + 1) - t0
        mat = mat[mat >= 0]
        cur = np.arange(Ts - 24, Ts + 1)
        h = np.minimum(Ts - cur, D_CAP)
        stats[c] = {"M": float(C[mat, D_CAP].mean()) if len(mat) else 0.0,
                    "sumM": float(C[mat, D_CAP].sum()) if len(mat) else 0.0,
                    "A": float(C[cur - t0, h].mean())}
    base = sorted(CHANNELS, key=lambda c: (-stats[c]["sumM"], CHANNELS.index(c)))[0]
    units = {base: [base]}
    for c in CHANNELS:
        if c == base:
            continue
        if stats[c]["M"] < 20 or stats[c]["A"] < 5:
            units[base].append(c)
        else:
            units[c] = [c]
    return units, stats


def main():
    meta = require_frozen("W9_channel.md")
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    bt = load("04_backtest")
    t0 = bt.T0
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    grid = pd.read_csv(os.path.join(W6, "backtest_obs_grid.csv"))
    Fpool = np.load(os.path.join(W6, "F_boot_multinomial.npz"))
    origins = list(range(bt.BT_FIRST, bt.BT_LAST + 1))
    all_rows, decisions, mix = [], [], []
    for si, s in enumerate(bt.STREAMS):
        sev, msk = bt.stream_mask(cons, s)
        tri_s = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=t0, severity=sev, mask=msk)
        ch_tris = {}
        for c in CHANNELS:
            sub = cons["cmpl_type"].astype(str).to_numpy() == c
            m2 = sub if msk is None else (sub & np.asarray(msk))
            ch_tris[c] = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=t0, severity=sev, mask=m2)
        if not np.array_equal(sum(ch_tris.values()), tri_s):
            raise SystemExit(f"{s}: channel triangles do not sum to the stream triangle")
        realized = np.cumsum(tri_s, axis=1)[:, D_CAP]
        # channel mix (Section 5, descriptive)
        full = {c: np.cumsum(t_, axis=1)[:, D_CAP] for c, t_ in ch_tris.items()}
        for y in range(2000, 2024):
            i0, i1 = y * 12 - t0, min(y * 12 + 11, 2023 * 12 + 5) - t0
            tot = sum(full[c][i0:i1 + 1].sum() for c in CHANNELS)
            mix.append({"stream": s, "cohort_year": y, "half_year": y == 2023,
                        **{c: float(full[c][i0:i1 + 1].sum() / tot) if tot else np.nan for c in CHANNELS}})
        rngs = {c: np.random.default_rng(np.random.SeedSequence([20260723, si, k])) for k, c in enumerate(CHANNELS)}
        recs, draws = [], []
        for Ts in origins:
            units, st = units_at(ch_tris, Ts, t0)
            decisions.append({"stream": s, "Tstar": Ts, "n_units": len(units),
                              "units": ";".join("+".join(v) for v in units.values()),
                              **{f"M_{c}": st[c]["M"] for c in CHANNELS}, **{f"A_{c}": st[c]["A"] for c in CHANNELS}})
            single = len(units) < 2
            parts = []
            for base, members in units.items():
                tri_u = sum(ch_tris[c] for c in members)
                tc = cl.censor(tri_u, Ts, D_CAP, t0=t0)
                F60 = cl.fit_F(tc, Ts, D_CAP, W_DEFAULT, t0=t0)[1]
                F24 = cl.fit_F(tc, Ts, D_CAP, bt.W_SHORT, t0=t0)[1]
                Fb = None if single else cl.bootstrap_F_multinomial(tc, Ts, D_CAP, W_DEFAULT, B, rngs[base], t0=t0)
                parts.append((np.cumsum(tc, axis=1), F60, F24, Fb))
            for t in range(Ts - 24, Ts + 1):
                h = Ts - t
                i = t - t0
                C_u = [p[0][i, h] for p in parts]
                c_tot = float(sum(C_u))
                n60 = float(sum(c / p[1][h] for c, p in zip(C_u, parts)))
                n24 = float(sum(c / p[2][h] for c, p in zip(C_u, parts)))
                stale = 0.0 if n60 <= 0 or n24 <= 0 else float(np.log(n60) - np.log(n24))
                if single:
                    Fb_pool = Fpool[f"{Ts}_{s}"][:, h]
                    dr = c_tot / np.maximum(Fb_pool, 1e-12)
                else:
                    dr = sum(c / np.maximum(p[3][:, h], 1e-12) for c, p in zip(C_u, parts))
                recs.append({"Tstar": Ts, "stream": s, "cohort_p": t, "h": h, "C_obs": c_tot,
                             "N_hat": n60, "stale": stale, "realized": float(realized[i]),
                             "train": bool(Ts <= PHI_FIT_LAST), "single_unit": single})
                draws.append(np.asarray(dr, dtype=float))
        obs = pd.DataFrame(recs)
        phi0 = bt.fit_phi_centred(obs, draws)
        sig = bt.fit_drift(obs, draws, phi0)
        phi, _ = bt.refit_phi(obs, draws, sig)
        rng_sim = np.random.default_rng(np.random.SeedSequence([20260723, si, 99]))
        sim = bt._sim_draws(obs, draws, phi[s], sig, s, rng_sim)
        q = np.percentile(sim, GRID, axis=1)
        for j, col in enumerate(scoring.GRID_COLS):
            obs[col] = q[j]
        # copy rule: evaluation origins with a single unit take the pooled quantiles
        g = grid[grid["stream"] == s].set_index(["Tstar", "cohort_p"])
        copy = obs["single_unit"] & (obs["Tstar"] >= COVERAGE_FIRST)
        for col in scoring.GRID_COLS:
            obs.loc[copy, col] = g.loc[list(zip(obs.loc[copy, "Tstar"], obs.loc[copy, "cohort_p"])), col].to_numpy()
        obs["phi"], obs["kappa_h1"] = phi[s], sig.get((s, 1), 0.0)
        all_rows.append(obs)
        print(f"  {s}: origins with >=2 units {int((pd.DataFrame(decisions).query('stream == @s')['n_units'] >= 2).sum())}", flush=True)
    strat = pd.concat(all_rows, ignore_index=True)
    strat.to_csv(os.path.join(OUT, "stratified_backtest.csv"), index=False)
    pd.DataFrame(decisions).to_csv(os.path.join(OUT, "pooling_decisions.csv"), index=False)
    pd.DataFrame(mix).to_csv(os.path.join(OUT, "channel_mix.csv"), index=False)
    # scoring and decision (Section 6)
    ev_s = strat[strat["Tstar"] >= COVERAGE_FIRST].rename(columns={"N_hat": "point"})
    ev_p = grid[grid["Tstar"] >= COVERAGE_FIRST].rename(columns={"N_hat": "point"})
    keys = ["Tstar", "stream", "cohort_p", "h", "realized"]
    if not ev_s[keys].sort_values(keys).reset_index(drop=True).equals(ev_p[keys].sort_values(keys).reset_index(drop=True)):
        raise SystemExit("stratified and pooled rows do not have identical keys")
    rng_b = np.random.default_rng(20261136)
    dec, tabs = {}, []
    dd = pd.DataFrame(decisions)
    for s in bt.STREAMS:
        a, b_ = ev_s[ev_s["stream"] == s], ev_p[ev_p["stream"] == s]
        wa, wb = np.asarray(scoring.wis(a)), np.asarray(scoring.wis(b_))
        rel = float(wa.mean() / wb.mean())
        eo = sorted(a["Tstar"].unique())
        ratios = []
        for _ in range(1000):
            starts = rng_b.integers(0, len(eo) - 11, int(np.ceil(len(eo) / 12)))
            pick = np.concatenate([eo[k:k + 12] for k in starts])[:len(eo)]
            ia = np.concatenate([np.where(a["Tstar"].to_numpy() == o)[0] for o in pick])
            ib = np.concatenate([np.where(b_["Tstar"].to_numpy() == o)[0] for o in pick])
            ratios.append(wa[ia].mean() / wb[ib].mean())
        guard = {}
        for h in (0, 1):
            sa = scoring.score_cells(a[a["h"] == h])["scaled_error"]
            sb_ = scoring.score_cells(b_[b_["h"] == h])["scaled_error"]
            guard[h] = abs(sa) <= abs(sb_) + 0.01
        stratifiable = bool((dd[(dd["stream"] == s) & (dd["Tstar"] >= COVERAGE_FIRST)]["n_units"] >= 2).any())
        mae_ratio = float(np.abs(a["point"] - a["realized"]).mean() / np.abs(b_["point"] - b_["realized"]).mean())
        helps = stratifiable and rel < 0.95 and all(guard.values())
        dec[s] = {"relative_wis": rel, "block_bootstrap_95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
                  "mae_ratio": mae_ratio, "guard_h0": bool(guard[0]), "guard_h1": bool(guard[1]),
                  "stratifiable": stratifiable, "helps_materially": bool(helps),
                  "eval_origins_with_2plus_units": int((dd[(dd["stream"] == s) & (dd["Tstar"] >= COVERAGE_FIRST)]["n_units"] >= 2).sum())}
        for name, d in (("stratified", a), ("pooled", b_)):
            t1 = scoring.score_table(d[d["h"].isin(scoring.H_EVAL)]).assign(method=name)
            tabs.append(t1)
    pd.concat(tabs).to_csv(os.path.join(OUT, "scores.csv"), index=False)
    zero = strat[strat["h"].isin([0, 1])]
    write_json(os.path.join(OUT, "w9_audit.json"), {"prereg": meta, "decision": dec,
                                                   "seconds": round(time.time() - t_start, 1)})
    for s, v in dec.items():
        print(f"  {s}: rel WIS {v['relative_wis']:.3f} {v['block_bootstrap_95']}, helps {v['helps_materially']}")


if __name__ == "__main__":
    main()
