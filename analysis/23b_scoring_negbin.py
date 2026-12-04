"""W6b scoring (prereg/W6b_negbin.md Sections 3 to 6).

    python analysis/23b_scoring_negbin.py

Combines the per-fit files of analysis/22b_bayes_negbin.R (results/extended/w6nb/fits/), applies the
completion floor (27 of 30 converged, all 30 attempted), builds the joint cell set (neither the
Poisson nor the negative binomial fit of the origin and stream excluded), and scores naive,
one-step, chain ladder, Gamma-Poisson, Bayesian Poisson and Bayesian negative binomial on it.
Applies the qualification and precedence rules of Section 6. Outputs to results/extended/w6nb/.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring as sc  # noqa: E402
from common import RESULTS_EXT, p_to_str, str_to_p, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

W6, NB = os.path.join(RESULTS_EXT, "w6"), os.path.join(RESULTS_EXT, "w6nb")
STREAMS = ("Y3", "Y1", "Y2", "severe", "Y0", "all")
KEY = ["Tstar", "stream", "h"]
FLOOR = 27


def main():
    meta = require_frozen("W6b_negbin.md")
    est = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(NB, "fits", "est_*.csv"))], ignore_index=True)
    dg = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(NB, "fits", "diag_*.csv"))], ignore_index=True)
    # Section 4: a fit finished after the deadline counts as not converged and its estimates are unused
    late = pd.to_datetime(dg["finished"]) > pd.Timestamp("2026-11-24 09:00:00")
    dg.loc[late, ["converged", "excluded"]] = [False, True]
    late_keys = set(zip(dg.loc[late, "origin"], dg.loc[late, "stream"]))
    est = est[[(o, s) not in late_keys for o, s in zip(est["origin"], est["stream"])]].copy()
    est["Tstar"] = est["origin"].astype(str).map(str_to_p)
    dg["Tstar"] = dg["origin"].astype(str).map(str_to_p)
    dg["converged"] = dg["converged"].astype(str).eq("True")
    dg["excluded"] = dg["excluded"].astype(str).eq("True")
    attempted = dg.groupby("stream").size()
    conv = dg.groupby("stream")["converged"].sum()
    completed = {s: bool(attempted.get(s, 0) == 30 and conv.get(s, 0) >= FLOOR) for s in STREAMS}

    cells = pd.read_csv(os.path.join(W6, "w6_cells.csv"))        # chain ladder, GP, Poisson Bayes, naive
    nb = est[KEY + ["point", "excluded"] + list(sc.GRID_COLS)].rename(
        columns={**{c: f"nb_{c}" for c in sc.GRID_COLS}, "point": "nb_point", "excluded": "nb_excluded"})
    cells = cells.merge(nb, on=KEY, how="left", validate="one_to_one")
    have_nb = cells["nb_point"].notna()
    joint = cells[have_nb & ~cells["excluded"].astype(bool) & ~cells["nb_excluded"].astype(bool)].copy()
    assert (joint["nb_q025"] >= joint["C_obs"] - 1e-9).all(), "NB lower quantile below observed count"

    def frame(sub, m):
        if m in ("naive", "onestep"):
            col = "C_obs" if m == "naive" else "N_1s"
            return pd.DataFrame({"Tstar": sub.Tstar, "stream": sub.stream, "h": sub.h, "point": sub[col],
                                 "realized": sub.realized})
        p = {"chain_ladder": "cl", "gamma_poisson": "gp", "bayes": "by", "bayes_nb": "nb"}[m]
        pt = {"cl": "N_hat", "gp": "gp_point", "by": "by_point", "nb": "nb_point"}[p]
        out = pd.DataFrame({"Tstar": sub.Tstar, "stream": sub.stream, "h": sub.h, "point": sub[pt],
                            "realized": sub.realized})
        for c in sc.GRID_COLS:
            out[c] = sub[f"{p}_{c}"].to_numpy()
        return out

    methods = ("naive", "onestep", "chain_ladder", "gamma_poisson", "bayes", "bayes_nb")
    rows_h, rows_p, rule = [], [], []
    for s in STREAMS:
        js = joint[joint.stream == s]
        if not completed[s] or js.empty:
            rule.append({"stream": s, "completed": completed[s], "attempted": int(attempted.get(s, 0)),
                         "converged": int(conv.get(s, 0)), "recommendation": "not completed"})
            continue
        fcl = frame(js, "chain_ladder")
        wcl, wcl_log = sc.wis(fcl), sc.wis(fcl, log=True)
        for m in methods:
            f = frame(js, m)
            r = {"stream": s, "method": m, "n_cells": len(f)}
            if m in ("naive", "onestep"):
                r["rel_wis"] = np.abs(f.point - f.realized).mean() / wcl.mean()
            else:
                w = sc.wis(f)
                r.update(wis=w.mean(), rel_wis=w.mean() / wcl.mean(), rel_wis_log=sc.wis(f, log=True).mean() / wcl_log.mean())
            rows_p.append(r)
            for h, g in f.groupby("h"):
                rr = {"stream": s, "h": int(h), "method": m, **sc.score_cells(g)}
                cg = frame(js[js.h == h], "chain_ladder")
                base = sc.wis(cg).mean()
                rr["rel_wis"] = (rr["wis"] if "wis" in rr else rr["wis_point_limit"]) / base
                rows_h.append(rr)
        p = pd.DataFrame([x for x in rows_p if x["stream"] == s]).set_index("method")
        bh = pd.DataFrame([x for x in rows_h if x["stream"] == s])
        def guard(m):
            ok = True
            for h in (0, 1):
                e = bh[bh.h == h].set_index("method")["scaled_error"].abs()
                ok &= bool(e[m] <= e["chain_ladder"] + 0.01)
            return ok
        # Section 6: the W6 recommendation stands (computed on the W6 cell set); the negative binomial
        # model replaces it only if it qualifies and its pooled WIS on the joint cells is lower at 0.001
        w6r = pd.read_csv(os.path.join(W6, "w6_rule.csv")).set_index("stream")
        rec6 = str(w6r.loc[s, "recommendation"]).split(" ")[0]
        qual = {"gamma_poisson": bool(w6r.loc[s, "gp_qualifies_w5"]),
                "bayes": bool(w6r.loc[s, "bayes_qualifies"]) if "bayes_qualifies" in w6r else False,
                "bayes_nb": bool(p.loc["bayes_nb", "rel_wis"] < 0.95 and guard("bayes_nb"))}
        best = rec6
        if qual["bayes_nb"] and round(p.loc["bayes_nb", "wis"], 3) < round(p.loc[rec6, "wis"], 3):
            best = "bayes_nb"
        rule.append({"stream": s, "completed": True, "attempted": int(attempted[s]), "converged": int(conv[s]),
                     "n_cells": int(len(js)), "rel_wis_nb": float(p.loc["bayes_nb", "rel_wis"]),
                     "rel_wis_bayes": float(p.loc["bayes", "rel_wis"]), "rel_wis_gp": float(p.loc["gamma_poisson", "rel_wis"]),
                     "nb_guard": guard("bayes_nb"), "nb_qualifies": qual["bayes_nb"], "bayes_qualifies": qual["bayes"],
                     "gp_qualifies_w5": qual["gamma_poisson"], "recommendation": best})
    pd.DataFrame(rows_h).to_csv(os.path.join(NB, "nb_scores_by_h.csv"), index=False)
    pd.DataFrame(rows_p).to_csv(os.path.join(NB, "nb_pooled.csv"), index=False)
    pd.DataFrame(rule).to_csv(os.path.join(NB, "nb_rule.csv"), index=False)
    ev = dg.copy()
    write_json(os.path.join(NB, "nb_audit.json"), {
        "prereg": meta, "fits_finished": int(len(ev)), "fits_excluded": int(ev["excluded"].sum()),
        "excluded_fits": [{"origin": o, "stream": s} for o, s in ev.loc[ev["excluded"], ["origin", "stream"]].itertuples(index=False)],
        "attempted_by_stream": attempted.astype(int).to_dict(), "converged_by_stream": conv.astype(int).to_dict(),
        "completed": completed, "reruns_x4": int((ev["mult"] > 1).sum()),
        "seconds_median_by_stream": ev.groupby("stream")["secs"].median().round(1).to_dict(),
        "r_median_by_stream": ev.groupby("stream")["r_median"].median().round(3).to_dict(),
        "share_fits_beta_exceeds": float(((ev["beta_max_rhat"] > 1.05) | (ev["beta_min_ess"] < 400)).mean()),
        "joint_cells_by_stream": joint.groupby("stream").size().to_dict()})
    print(pd.DataFrame(rule).round(3).to_string(index=False))
    if rows_p:
        print(pd.DataFrame(rows_p).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
