"""W6 Section 5 and Section 13 item 5: Step 4 rerun on the common quantile grid.

    python analysis/26_backtest_grid.py

Replays the primary (multinomial) pipeline of 04_backtest.py exactly: same triangles,
66 origins, six streams, same order, B = 500, default_rng(SEED), then the centred
arrival floor, drift scales, refitted dispersion, and simulation. Two additions that
consume no random numbers: (1) the predictive draws are summarized on the W6 grid of
nine quantiles; (2) every bootstrap array F_b(0..36) (B x 37) is saved per origin and
stream, for W5, W7 and W9.

Stop rule (W6 Section 5): C_obs, N_hat and the five core-backtest quantiles (lo90, lo50,
sim_median, hi50, hi90) must equal results/audits/backtest_obs.csv exactly for every row,
otherwise the script exits 1 and writes no scored output.

Outputs (results/extended/w6/): backtest_obs_grid.csv, F_boot_multinomial.npz, step4_rerun_audit.json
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
from common import AUDIT_DIR, D_CAP, PARQUET, RESULTS_EXT, SEED, T_CUTOFF, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

GRID = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
GRID_COLS = ("q025", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q975")
CORE_REFERENCE = {"lo90": "q05", "lo50": "q25", "sim_median": "q50", "hi50": "q75", "hi90": "q95"}


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def simulate_grid(bt, obs, draws, phi, sig, rng):
    """Same draws, same order as 04_backtest.simulate; only the summary differs."""
    out = obs.copy()
    cols = {c: np.empty(len(obs)) for c in GRID_COLS}
    pos = {ix: j for j, ix in enumerate(obs.index)}
    for s, g in obs.groupby("stream"):
        sim = bt._sim_draws(g, draws, phi[s], sig, s, rng)
        q = np.percentile(sim, GRID, axis=1)
        rows = [pos[i] for i in g.index.to_numpy()]
        for j, c in enumerate(GRID_COLS):
            cols[c][rows] = q[j]
    for c, v in cols.items():
        out[c] = v
    return out


def main():
    meta = require_frozen("W6_bayes.md")
    t0 = time.time()
    bt = load("04_backtest")
    df = pd.read_parquet(PARQUET)
    cons = df[df["consumer"]].copy()
    tris = {}
    for s in bt.STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tris[s] = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=bt.T0, severity=sev, mask=msk)

    captured = []
    base_fn = bt.BOOT_METHODS["multinomial"]

    def recording_fn(*args, **kwargs):
        Fb = base_fn(*args, **kwargs)
        captured.append(np.array(Fb, dtype=np.float64))
        return Fb

    rng = np.random.default_rng(SEED)
    obs, draws = bt.run_origins(tris, rng, recording_fn)
    phi0 = bt.fit_phi_centred(obs, draws)
    sig = bt.fit_drift(obs, draws, phi0)
    phi, _ = bt.refit_phi(obs, draws, sig)
    sim = simulate_grid(bt, obs, draws, phi, sig, rng)

    # map captured arrays to (origin, stream): run_origins loops origins, then STREAMS
    origins = list(range(bt.BT_FIRST, bt.BT_LAST + 1))
    keys = [(Ts, s) for Ts in origins for s in bt.STREAMS]
    if len(keys) != len(captured):
        raise SystemExit(f"captured {len(captured)} bootstrap arrays, expected {len(keys)}")

    # stop rule against the core backtest. The core-backtest values exist only as CSV
    # text, so the rerun is compared after the same CSV round trip that produced that file
    # (04_backtest writes with pandas to_csv defaults); exact equality is then required.
    import io
    ref = pd.read_csv(os.path.join(AUDIT_DIR, "backtest_obs.csv"))
    k = ["Tstar", "stream", "cohort_p"]
    buf = io.StringIO()
    sim.to_csv(buf, index=False)
    buf.seek(0)
    sim_rt = pd.read_csv(buf)
    m = ref.merge(sim_rt, on=k, suffixes=("_ref", ""), how="outer", indicator=True)
    problems = []
    if not (m["_merge"] == "both").all():
        problems.append(f"row keys differ: {m['_merge'].value_counts().to_dict()}")
    for c_ref, c_new in [("C_obs_ref", "C_obs"), ("N_hat_ref", "N_hat")] + \
            [(f"{a}", b) for a, b in CORE_REFERENCE.items()]:
        a = m[c_ref].to_numpy(float)
        b = m[c_new].to_numpy(float)
        n_bad = int(np.sum(~np.isclose(a, b, rtol=0, atol=0) & ~(np.isnan(a) & np.isnan(b))))
        if n_bad:
            problems.append(f"{c_new}: {n_bad} rows differ (max abs {np.nanmax(np.abs(a - b)):.3g})")
    out_dir = os.path.join(RESULTS_EXT, "w6")
    os.makedirs(out_dir, exist_ok=True)
    audit = {"prereg": meta, "numpy": np.__version__, "pandas": pd.__version__, "seed": SEED,
             "B": int(captured[0].shape[0]), "n_rows": int(len(sim)), "grid": list(GRID),
             "phi": phi, "kappa": {f"{s}|{h}": v for (s, h), v in sorted(sig.items())},
             "reproduction_problems": problems, "seconds": round(time.time() - t0, 1)}
    write_json(os.path.join(out_dir, "step4_rerun_audit.json"), audit)
    if problems:
        print("STOP: the rerun does not reproduce the core backtest:")
        for p in problems:
            print("  ", p)
        sys.exit(1)
    sim.drop(columns=["train"]).to_csv(os.path.join(out_dir, "backtest_obs_grid.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "F_boot_multinomial.npz"),
                        **{f"{Ts}_{s}": arr for (Ts, s), arr in zip(keys, captured)})
    print(f"reproduction exact on {len(sim)} rows; saved grid and {len(captured)} bootstrap arrays "
          f"({audit['seconds']} s)")


if __name__ == "__main__":
    main()
