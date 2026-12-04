"""W11a: nowcasts from an earlier snapshot scored on a later one.

    python analysis/21_snapshots.py            (runs all phases)

Implements prereg/W11a_snapshots.md (frozen) with Section 12 corrections. Phases:
  build    complaint tables for S1 and S3 (snapshot_build; S2 parity-gated), cutoffs.
  predict  for A in {S1, S2}, in a subprocess with NOWCAST_CUTOFF = T_A: phi and drift fitted on
           A's training origins; exact replay of live_nowcast (S2 must reproduce
           results/audits/live_nowcast.csv); predictions at h' = h + Delta for each B; the
           companion check inside A.
  score    realized values, comparators, metrics, rules.
Outputs to results/extended/w11a/.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PARQUET, RESULTS_EXT, ROOT, month_index, p_to_str, str_to_p, write_json  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w11a")
SNAP = {"S1": os.path.join(ROOT, "Data"),
        "S2": os.path.join(ROOT, "Data", "external", "raw", "nhtsa_20260703", "extracted"),
        "S3": os.path.join(ROOT, "Data", "external", "raw", "nhtsa_20261123", "extracted")}
PAIRS = [("S2", "S3"), ("S1", "S2"), ("S1", "S3")]
GRID = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
GCOLS = ("q025", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q975")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def as_of(name):
    if name == "S1":
        return pd.Timestamp(os.path.getmtime(os.path.join(SNAP["S1"], "COMPLAINTS_RECEIVED_2025-2026.txt")),
                            unit="s").normalize()
    if name == "S2":
        return pd.Timestamp(os.path.getmtime(os.path.join(SNAP["S2"], "COMPLAINTS_RECEIVED_2025-2026.txt")),
                            unit="s").normalize()
    man = json.load(open(os.path.join(os.path.dirname(SNAP["S3"]), "manifest.json"), encoding="utf-8"))
    lm = [f["last_modified"] for f in man["files"] if f["file"] == "COMPLAINTS_RECEIVED_2025-2026.zip"][0]
    return pd.Timestamp(pd.to_datetime(lm).tz_localize(None)).normalize()


# ------------------------------------------------------------------ build
def phase_build():
    sb = load("snapshot_build")
    info = {}
    for name in ("S1", "S2", "S3"):
        rows, st = sb.parse_rows(SNAP[name])
        a = as_of(name)
        future = rows["ldate_dt"] > a
        n_future = int(future.sum())
        latest = rows.loc[~future, "ldate_dt"].max()
        last_day = latest + pd.offsets.MonthEnd(0)
        latest_p = int(latest.year * 12 + latest.month - 1)
        # the latest LDATE's month if that date is its month's last day and the as-of date is
        # later; otherwise the month before (W11a Section 2)
        cutoff_p = latest_p if (latest == last_day and a > latest) else latest_p - 1
        c = sb.collapse(rows, cutoff_p)
        if name == "S2":
            prob = sb.parity_check(c, PARQUET)
            if prob:
                raise SystemExit(f"S2 parity check failed: {prob}")
        c.to_parquet(os.path.join(OUT, f"complaints_{name}.parquet"), index=False)
        info[name] = {"as_of": str(a.date()), "latest_ldate": str(latest.date()),
                      "ldate_after_as_of": n_future, "cutoff": p_to_str(cutoff_p),
                      "cutoff_p": cutoff_p, "rows": st["rows_read"],
                      "bad_fieldcount": st["rows_bad_fieldcount"], "files": st["per_file"],
                      "complaints": int(len(c))}
        print(f"  {name}: cutoff {p_to_str(cutoff_p)}, latest {latest.date()}, as-of {a.date()}", flush=True)
    if info["S1"]["cutoff"] != "2026-05" or info["S2"]["cutoff"] != "2026-06":
        write_json(os.path.join(OUT, "cutoffs.json"), info)
        raise SystemExit("cutoff rule gave an unexpected S1 or S2 cutoff; amendment required")
    for a, b in PAIRS:
        if info[b]["cutoff_p"] - info[a]["cutoff_p"] <= 0:
            raise SystemExit(f"pair {a},{b}: T_B - T_A <= 0")
    write_json(os.path.join(OUT, "cutoffs.json"), info)


# ------------------------------------------------------------------ predict (subprocess)
def phase_predict(A):
    import chainladder as cl
    bt = load("04_backtest")
    from common import D_CAP, SEED, T_CUTOFF, W_DEFAULT
    info = json.load(open(os.path.join(OUT, "cutoffs.json"), encoding="utf-8"))
    if T_CUTOFF != info[A]["cutoff_p"]:
        raise SystemExit("NOWCAST_CUTOFF does not match the snapshot cutoff")
    df = pd.read_parquet(os.path.join(OUT, f"complaints_{A}.parquet"))
    cons = df[df["consumer"]].copy()
    tris = {}
    for s in bt.STREAMS:
        sev, msk = bt.stream_mask(cons, s)
        tris[s] = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=bt.T0, severity=sev, mask=msk)
    rng = np.random.default_rng(SEED)
    captured = []
    base_fn = bt.BOOT_METHODS["multinomial"]

    def recording_fn(*args, **kwargs):
        Fb_ = base_fn(*args, **kwargs)
        captured.append(np.array(Fb_, dtype=np.float64))
        return Fb_
    obs, draws = bt.run_origins(tris, rng, recording_fn)
    keys = [(Ts, s) for Ts in range(bt.BT_FIRST, bt.BT_LAST + 1) for s in bt.STREAMS]
    Fboot = dict(zip(keys, captured))
    phi0 = bt.fit_phi_centred(obs, draws)
    sig = bt.fit_drift(obs, draws, phi0)
    phi, _ = bt.refit_phi(obs, draws, sig)
    deltas = sorted({info[B]["cutoff_p"] - info[A]["cutoff_p"] + k for (a, B) in PAIRS if a == A
                     for k in (0, -1)} - {0})
    # exact replay of live_nowcast with capture (W11a Section 12 item 3)
    rng1 = np.random.default_rng(SEED + 1)
    rng2 = np.random.default_rng(SEED + 2)
    live, pred = [], []
    live_boot = {}
    for s in bt.STREAMS:
        _, F = cl.fit_F(tris[s], T_CUTOFF, D_CAP, W_DEFAULT, t0=bt.T0)
        _, F_sh = cl.fit_F(tris[s], T_CUTOFF, D_CAP, bt.W_SHORT, t0=bt.T0)
        stale = np.log(np.maximum(F, 1e-12)) - np.log(np.maximum(F_sh, 1e-12))
        Fb = bt.BOOT_METHODS["multinomial"](tris[s], T_CUTOFF, D_CAP, W_DEFAULT, bt.N_BOOT, rng1, t0=bt.T0)
        live_boot[s] = np.array(Fb, dtype=np.float64)       # W7 Section 11 item 6 reads these
        F1 = cl.F_onestep(tris[s], T_CUTOFF, D_CAP, W_DEFAULT, t0=bt.T0)
        t, C_obs, N_hat, h = cl.nowcast(tris[s], F, T_CUTOFF, D_CAP, t0=bt.T0)
        for i in np.where(t >= T_CUTOFF - 35)[0]:
            hi = int(h[i]); c = float(C_obs[i])
            Nb = c / np.maximum(Fb[:, hi], 1e-12)
            sgv = sig.get((s, hi), 0.0) * abs(float(stale[hi]))
            if sgv > 0:
                eps = rng1.normal(0.0, 1.0, (1, Nb.size)) * sgv
                g = np.exp(eps[0] - 0.5 * sgv ** 2)
            else:
                g = np.ones(Nb.size)
            Nbd = Nb * g
            sim = c + bt.negbin_draw(np.maximum(Nbd - c, 0.0), phi[s], rng1)
            q = np.percentile(sim, [5, 25, 50, 75, 95])
            live.append({"stream": s, "cohort": p_to_str(int(t[i])), "cohort_p": int(t[i]), "h": hi,
                         "C_obs": c, "N_hat": float(N_hat[i]), "F_hat": float(F[hi]),
                         "lo90": q[0], "lo50": q[1], "sim_median": q[2], "hi50": q[3], "hi90": q[4]})
            if hi > 23:
                continue
            for dlt in deltas:
                hp = min(hi + dlt, D_CAP)
                fb_h, fb_hp = Fb[:, hi], Fb[:, hp]
                pi = np.where(fb_h < 1, (fb_hp - fb_h) / np.maximum(1 - fb_h, 1e-12), 0.0)
                U = np.maximum(c * g / np.maximum(fb_h, 1e-12) - c, 0.0)
                arr = bt.negbin_draw(np.clip(pi, 0, 1) * U, phi[s], rng2)
                arr_a = bt.negbin_draw(np.maximum(c * (fb_hp - fb_h) / np.maximum(fb_h, 1e-12), 0), phi[s], rng2)
                qc, qa = np.percentile(c + arr, GRID), np.percentile(c + arr_a, GRID)
                pred.append({"A": A, "delta": dlt, "stream": s, "cohort_p": int(t[i]), "h": hi, "h_prime": hp,
                             "C_A": c, "point": c * F[hp] / F[hi],
                             "point_onestep": c * F1[hp] / max(F1[hi], 1e-12),
                             **dict(zip(GCOLS, qc)), **{f"a_{k}": v for k, v in zip(GCOLS, qa)}})
    live = pd.DataFrame(live)
    if A == "S2":
        ref = pd.read_csv(os.path.join(ROOT, "results", "audits", "live_nowcast.csv"))
        buf = io.StringIO(); live.to_csv(buf, index=False); buf.seek(0)
        rt = pd.read_csv(buf)
        m = ref.merge(rt, on=["stream", "cohort_p"], suffixes=("_ref", ""))
        bad = {c: int((~np.isclose(m[f"{c}_ref"], m[c], rtol=0, atol=0)).sum())
               for c in ("C_obs", "N_hat", "F_hat", "lo90", "lo50", "sim_median", "hi50", "hi90")}
        if len(m) != len(ref) or any(bad.values()):
            raise SystemExit(f"live_nowcast replay does not reproduce the saved file: {bad}, rows {len(m)}/{len(ref)}")
        print("  S2 replay reproduces results/audits/live_nowcast.csv exactly", flush=True)
    pd.DataFrame(pred).to_csv(os.path.join(OUT, f"pred_{A}.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"live_Fboot_{A}.npz"), **live_boot)
    write_json(os.path.join(OUT, f"live_fit_{A}.json"),
               {"phi": phi, "kappa": {f"{s}|{h}": v for (s, h), v in sorted(sig.items())},
                "stale": {s: (np.log(np.maximum(cl.fit_F(tris[s], T_CUTOFF, D_CAP, W_DEFAULT, t0=bt.T0)[1], 1e-12))
                              - np.log(np.maximum(cl.fit_F(tris[s], T_CUTOFF, D_CAP, bt.W_SHORT, t0=bt.T0)[1], 1e-12))).tolist()
                          for s in bt.STREAMS}})
    # companion check inside A (Section 3, last bullet): evaluation origins, thinned construction
    rng3 = np.random.default_rng(np.random.SeedSequence([SEED, 3, int(A[1])]))
    ev = obs[obs["Tstar"] >= bt.COVERAGE_FIRST].copy()
    rows = []
    C_full = {s: np.cumsum(tris[s], axis=1) for s in bt.STREAMS}
    Fpt = {}
    for dlt in deltas:
        for r in ev.itertuples():
            hi = int(r.h)
            if hi > 23:
                continue
            hp = min(hi + dlt, D_CAP)
            key = (int(r.Tstar), r.stream)
            if key not in Fpt:
                Fpt[key] = cl.fit_F(cl.censor(tris[r.stream], key[0], D_CAP, t0=bt.T0), key[0],
                                    D_CAP, W_DEFAULT, t0=bt.T0)[1]
            Fb_all = Fboot[key]
            fb_h, fb_hp = Fb_all[:, hi], Fb_all[:, hp]
            c = float(r.C_obs)
            sgv = sig.get((r.stream, hi), 0.0) * abs(float(r.stale))
            g = np.exp(rng3.normal(0.0, sgv, fb_h.size) - 0.5 * sgv ** 2) if sgv > 0 else np.ones(fb_h.size)
            U = np.maximum(c * g / np.maximum(fb_h, 1e-12) - c, 0.0)
            pi = np.where(fb_h < 1, (fb_hp - fb_h) / np.maximum(1 - fb_h, 1e-12), 0.0)
            sim = c + bt.negbin_draw(np.clip(pi, 0, 1) * U, phi[r.stream], rng3)
            q = np.percentile(sim, GRID)
            Fp = Fpt[key]
            rows.append({"delta": dlt, "stream": r.stream, "Tstar": key[0], "cohort_p": int(r.cohort_p),
                         "h": hi, "h_prime": hp, "C_A": c, "point": c * Fp[hp] / Fp[hi],
                         "realized": float(C_full[r.stream][int(r.cohort_p) - bt.T0, hp]),
                         **dict(zip(GCOLS, q))})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT, f"companion_{A}.csv"), index=False)
    scoring = load("scoring")
    comp_scores = []
    for (dlt, s), g in comp.groupby(["delta", "stream"]):
        comp_scores.append({"A": A, "delta": dlt, "stream": s, **scoring.score_cells(g, "point", "realized")})
    pd.DataFrame(comp_scores).to_csv(os.path.join(OUT, f"companion_scores_{A}.csv"), index=False)
    write_json(os.path.join(OUT, f"fit_{A}.json"), {"phi": phi, "kappa": {f"{s}|{h}": v for (s, h), v in sorted(sig.items())},
                                                   "deltas": deltas})


# ------------------------------------------------------------------ score
def stream_of(df, s):
    sev = df["severity"].to_numpy()
    return {"all": np.ones(len(df), bool), "severe": sev >= 1}.get(s, sev == int(s[1]) if s.startswith("Y") else None)


def phase_score():
    scoring = load("scoring")
    info = json.load(open(os.path.join(OUT, "cutoffs.json"), encoding="utf-8"))
    tab = {n: pd.read_parquet(os.path.join(OUT, f"complaints_{n}.parquet")) for n in ("S1", "S2", "S3")}
    out_rows, decomp, outside = [], [], []
    for A, B in PAIRS:
        TA, TB = info[A]["cutoff_p"], info[B]["cutoff_p"]
        pred = pd.read_csv(os.path.join(OUT, f"pred_{A}.csv"))
        for variant, TBv, Bsrc in [("main", TB, B), ("TB_minus_1", TB - 1, B)] + \
                ([("S3_read", TB, "S3")] if (A, B) == ("S1", "S2") else []):
            if variant == "TB_minus_1" and B != "S3":
                continue
            dlt = TBv - TA
            p = pred[pred["delta"] == dlt].copy()
            a_df, b_df = tab[A], tab[Bsrc]
            a_in = set(a_df.loc[a_df["report_p"] <= TA, "odino"])
            newb = b_df[(b_df["report_p"] > TA) & (b_df["report_p"] <= TBv) & b_df["valid_delay"]
                        & b_df["consumer"] & ~b_df["odino"].isin(a_in)]
            rows = []
            for s in p["stream"].unique():
                nb = newb[stream_of(newb, s)]
                cnt = nb.groupby("cohort_p").size()
                ps = p[p["stream"] == s]
                for r in ps.itertuples():
                    rows.append(r.Index)
                p.loc[ps.index, "new"] = ps["cohort_p"].map(cnt).fillna(0).to_numpy()
                bvalid = b_df[b_df["valid_delay"] & b_df["consumer"] & (b_df["report_p"] <= TBv)]
                bs = bvalid[stream_of(bvalid, s)]
                cb = bs.groupby("cohort_p").size()
                p.loc[ps.index, "C_B"] = ps["cohort_p"].map(cb).fillna(0).to_numpy()
                inwin = set(ps["cohort_p"])
                outside.append({"A": A, "B": B, "variant": variant, "stream": s,
                                "new_total": int(len(nb)), "new_outside_scored": int((~nb["cohort_p"].isin(inwin)).sum())})
                late = b_df[(b_df["report_p"] <= TA) & b_df["valid_delay"] & b_df["consumer"]
                            & ~b_df["odino"].isin(a_in)]
                decomp.append({"A": A, "B": B, "variant": variant, "stream": s,
                               "late_entered": int(stream_of(late, s).sum())})
            p["R"] = p["C_A"] + p["new"]
            p["inc_pred"] = p["point"] - p["C_A"]
            p["inc_real"] = p["R"] - p["C_A"]
            p["hgroup"] = pd.cut(p["h"], [-1, 0, 3, 12, 23], labels=["0", "1-3", "4-12", "13-23"])
            for target in ("R", "C_B"):
                for method, pc in (("nowcast", "point"), ("naive", "C_A"), ("onestep", "point_onestep")):
                    d = p.assign(realized=p[target], point_use=p[pc])
                    if method != "nowcast":
                        d = d.drop(columns=list(GCOLS))
                    for grp, g in list(d.groupby("stream")) + [((s, hg), g2) for (s, hg), g2 in d.groupby(["stream", "hgroup"], observed=True)]:
                        sc = scoring.score_cells(g, point="point_use", y="realized")
                        key = grp if isinstance(grp, tuple) else (grp, "all")
                        inc_ratio = float((g["point_use"] - g["C_A"]).sum() / max((g["realized"] - g["C_A"]).sum(), 1e-12))
                        out_rows.append({"A": A, "B": B, "variant": variant, "target": target, "method": method,
                                         "stream": key[0], "hgroup": key[1], "inc_ratio": inc_ratio,
                                         "inc_mae": float(np.abs((g["point_use"] - g["C_A"]) - (g["realized"] - g["C_A"])).mean()),
                                         "bias_ratio_of_sums": float(g["point_use"].sum() / max(g["realized"].sum(), 1e-12) - 1),
                                         "k_covered90": int(((g["realized"] >= g["q05"]) & (g["realized"] <= g["q95"])).sum()) if "q05" in g else None,
                                         "zero_width": int((g["q05"] == g["q95"]).sum()) if "q05" in g else None, **sc})
            p.to_csv(os.path.join(OUT, f"scored_{A}_{B}_{variant}.csv"), index=False)
    res = pd.DataFrame(out_rows)
    res.to_csv(os.path.join(OUT, "scores.csv"), index=False)
    pd.DataFrame(decomp).to_csv(os.path.join(OUT, "late_entered.csv"), index=False)
    pd.DataFrame(outside).to_csv(os.path.join(OUT, "new_outside_window.csv"), index=False)
    head = res[(res["A"] == "S2") & (res["B"] == "S3") & (res["variant"] == "main") & (res["target"] == "R")
               & (res["method"] == "nowcast") & (res["hgroup"] == "all")]
    trig = {r.stream: {"cov90": r.cov90, "inc_ratio": r.inc_ratio,
                       "trigger": bool(r.cov90 < 0.80 or not (0.8 <= r.inc_ratio <= 1.25))} for r in head.itertuples()}
    write_json(os.path.join(OUT, "w11a_audit.json"), {"cutoffs": {k: v["cutoff"] for k, v in info.items()},
                                                      "headline_rule": trig})
    print(json.dumps(trig, indent=1))


def main():
    from prereg_guard import require_frozen
    meta = require_frozen("W11a_snapshots.md")
    os.makedirs(OUT, exist_ok=True)
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("build", "all"):
        phase_build()
    if phase in ("predict", "all"):
        info = json.load(open(os.path.join(OUT, "cutoffs.json"), encoding="utf-8"))
        for A in ("S2", "S1"):
            env = dict(os.environ, NOWCAST_CUTOFF=info[A]["cutoff"], PYTHONIOENCODING="utf-8")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "predict_one", A], env=env)
            if r.returncode:
                raise SystemExit(f"predict {A} failed")
    if phase == "predict_one":
        phase_predict(sys.argv[2])
        return
    if phase in ("score", "all"):
        phase_score()
    write_json(os.path.join(OUT, "prereg_meta.json"), meta)


if __name__ == "__main__":
    main()
