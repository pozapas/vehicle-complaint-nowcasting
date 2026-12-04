"""Generated Results tables, in the style of the paper's Tables 1 to 4.

    python analysis/31_results_tables.py

Writes into manuscript/:
  table_benchmark.tex   W6 Section 8 main table, with the W6b negative binomial block: methods by
                        stream at h = 0, 1, 12 with relative WIS, scaled MAE and 90% coverage, and
                        pooled relative WIS (h = 0 to 24). Best value per column and stream in bold
                        at printed precision (smallest relative WIS and scaled MAE, coverage closest
                        to 0.90, ties all marked). The note states the cell count per stream and the
                        chain ladder's WIS on the excluded cells (W6 Section 8).
  table_monitoring.tex  W10 primary family (multi-horizon charts, surge size 1, ARL0 = 120): share
                        detected within 12 months as in-cell bars, mean delay (misses as 12) by arm,
                        and the corrected-arm differences against the maturity-adjusted and own-delay
                        arms with Bonferroni intervals; a gain that meets the rule is bold and marked.
Style (the paper's tables): short Title Case caption, footnotesize, booktabs, explanation in a Note
below the table, cell shading for the main metric, \\dbar bars for shares, \\gain for wins.
Every value is read from results/extended; nothing is typed.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring as sc  # noqa: E402
from common import RESULTS_EXT, ROOT  # noqa: E402

MS = os.path.join(ROOT, "manuscript")
W6 = os.path.join(RESULTS_EXT, "w6")
NB = os.path.join(RESULTS_EXT, "w6nb")
W10 = os.path.join(RESULTS_EXT, "w10")
STREAMS = [("all", "All complaints"), ("Y0", "No injury (Y0)"), ("Y1", "Crash/fire (Y1)"),
           ("Y2", "Injury (Y2)"), ("Y3", "Fatality (Y3)"), ("severe", r"All severe (Y$\geq$1)")]
METHODS = [("naive", "Naive"), ("onestep", "One-step"), ("chain_ladder", "Chain ladder"),
           ("gamma_poisson", "Gamma-Poisson"), ("bayes", "Bayes, Poisson"), ("bayes_nb", "Bayes, NB")]
HS = (0, 1, 12)

# blue = better than the reference, magenta = worse. Magenta is used instead of amber
# (close to burnt orange) or red, so that the shading is not confused with
# markup colors. The magenta end is darker than the blue end (gray value 140 against 166), so
# the sign still separates in a grayscale print.
BLUE = (0x7F, 0xB0, 0xD6)
MAGENTA = (0xC0, 0x6C, 0xA8)


def mix(rgb, t):
    t = float(np.clip(t, 0, 1))
    return "%02X%02X%02X" % tuple(round(255 + (c - 255) * t) for c in rgb)


def tint_rel(v):
    """Relative score -> background: blue below 1, magenta above, sqrt of log2 distance, saturating at 0.5 and 2."""
    x = float(np.clip(np.log2(v), -1, 1))
    return mix(BLUE if x < 0 else MAGENTA, np.sqrt(abs(x)) * 0.85)


def tint_cov(v):
    """Coverage -> magenta background growing with |coverage - 0.90|, saturating at 0.50 away."""
    return mix(MAGENTA, np.sqrt(min(abs(v - 0.90) / 0.5, 1.0)) * 0.85)


def num(v, k=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.{k}f}"
    return s.replace("-", "$-$") if v < 0 else s


def best_set(vals, key):
    parsed = {m: float(v) for m, v in vals.items() if v != "--"}
    if not parsed:
        return set()
    b = min(key(x) for x in parsed.values())
    return {m for m, x in parsed.items() if abs(key(x) - b) < 1e-12}


def cell(txt, bold, bg):
    t = r"\textbf{" + txt + "}" if bold else txt
    return (r"\cellcolor[HTML]{" + bg + "}" + t) if bg else t


def cl_wis_excluded():
    """W6 Section 8: chain-ladder mean WIS on the excluded cells and on the included cells, by stream."""
    c = pd.read_csv(os.path.join(W6, "w6_cells.csv"))
    out = {}
    for s, g in c.groupby("stream"):
        if not g["excluded"].astype(bool).any():
            continue
        f = pd.DataFrame({"point": g["N_hat"], "realized": g["realized"], **{q: g[f"cl_{q}"] for q in sc.GRID_COLS}})
        w = sc.wis(f)
        ex = g["excluded"].astype(bool).to_numpy()
        out[s] = (float(w[ex].mean()), float(w[~ex].mean()), int(ex.sum()))
    return out


def table_benchmark():
    by_h = pd.read_csv(os.path.join(W6, "w6_scores_by_h.csv"))
    pooled = pd.read_csv(os.path.join(W6, "w6_pooled.csv"))
    nb_h = pd.read_csv(os.path.join(NB, "nb_scores_by_h.csv"))
    nb_h = nb_h[nb_h.method == "bayes_nb"]
    nb_p = pd.read_csv(os.path.join(NB, "nb_pooled.csv"))
    nb_p = nb_p[nb_p.method == "bayes_nb"]
    nba = json.load(open(os.path.join(NB, "nb_audit.json"), encoding="utf-8"))
    lines = []
    for si, (s, lab) in enumerate(STREAMS):
        n_cells = int(pooled[(pooled.stream == s) & (pooled.method == "chain_ladder")]["n_cells"].iloc[0])
        nb_done = bool(nba["completed"][s])
        if nb_done:   # the NB block must sit on the same cells as the W6 rows
            assert int(nb_p[nb_p.stream == s]["n_cells"].iloc[0]) == n_cells
        g = pd.concat([by_h[by_h.stream == s], nb_h[nb_h.stream == s]]) if nb_done else by_h[by_h.stream == s]
        pp = pd.concat([pooled[pooled.stream == s], nb_p[nb_p.stream == s]]) if nb_done else pooled[pooled.stream == s]
        pp = pp.set_index("method")
        meths = [m for m in METHODS if nb_done or m[0] != "bayes_nb"]
        cols = {}
        for h in HS:
            gh = g[g.h == h].set_index("method")
            cols[("rel", h)] = {m: num(gh.loc[m, "rel_wis"]) for m, _ in meths}
            cols[("mae", h)] = {m: num(gh.loc[m, "scaled_mae"]) for m, _ in meths}
            cols[("cov", h)] = {m: (num(gh.loc[m, "cov90"], 2) if not pd.isna(gh.loc[m, "cov90"]) else "--")
                                for m, _ in meths}
        cols[("pool", None)] = {m: num(pp.loc[m, "rel_wis"]) for m, _ in meths}
        order = [("rel", 0), ("mae", 0), ("cov", 0), ("rel", 1), ("mae", 1), ("cov", 1),
                 ("rel", 12), ("mae", 12), ("cov", 12), ("pool", None)]
        best = {k: best_set(cols[k], (lambda x: abs(x - 0.90)) if k[0] == "cov" else (lambda x: x)) for k in order}
        nrow = len(METHODS)
        for i, (m, mlab) in enumerate(METHODS):
            first = (rf"\multirow{{{nrow}}}{{*}}{{\begin{{tabular}}[c]{{@{{}}l@{{}}}}{lab}\\[-1pt]"
                     rf"{{\tiny {n_cells} cells}}\end{{tabular}}}}" if i == 0 else "")
            if m == "bayes_nb" and not nb_done:
                conv = nba["converged_by_stream"][s]
                lines.append(first + " & " + mlab + r" & \multicolumn{10}{l}{\textit{not completed, "
                             + f"{conv} of 30 fits converged (floor 27)" + "}} \\\\")
                continue
            out = []
            for k in order:
                v = cols[k][m]
                bg = None
                if v != "--":
                    bg = tint_rel(float(v)) if k[0] in ("rel", "pool") else (tint_cov(float(v)) if k[0] == "cov" else None)
                out.append(cell(v, m in best[k], bg))
            lines.append(first + " & " + mlab + " & " + " & ".join(out) + r" \\")
        lines.append(r"\addlinespace[1.5pt]")
    lines = lines[:-1]
    ex = cl_wis_excluded()
    names = {"Y0": "no injury", "Y3": "fatality", "Y1": "crash/fire", "Y2": "injury", "all": "all complaints",
             "severe": "all severe"}
    exs = " and ".join(f"{ex[s][0]:.2f} for {names[s]} ({ex[s][2]} cells)" for s in ex)
    inc = " and ".join(f"{ex[s][1]:.2f}" for s in ex)
    tex = r"""%% Generated by analysis/31_results_tables.py from results/extended/w6 and results/extended/w6nb. Do not edit.
\begin{table}[p]
\caption{\rmulti{Benchmark of Six Nowcasting Methods on Held-Out Origins}}
\label{tab:benchmark}
\footnotesize
\centering
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}l l rrr rrr rrr r@{}}
\toprule
 & & \multicolumn{3}{c}{$h = 0$} & \multicolumn{3}{c}{$h = 1$} & \multicolumn{3}{c}{$h = 12$} & \multicolumn{1}{c}{Pooled} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(l){12-12}
Severity stream & Method & Rel.\ WIS & sMAE & Cov. & Rel.\ WIS & sMAE & Cov. & Rel.\ WIS & sMAE & Cov. & Rel.\ WIS \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\parbox{\linewidth}{\footnotesize
\rmulti{Note: 30 held-out origins from 2021-01 to 2023-06, every method scored on the same cells
after removing non-converged Bayesian fits (cell count under each stream name). On the removed
cells the chain ladder's mean WIS is """ + exs + r""", against """ + inc + r""" on the cells shown.
Rel.\ WIS is the weighted interval score divided by the chain ladder's on the same cells, so a value
below 1 beats the chain ladder. For the naive and one-step methods, which give points only, it is
the mean absolute error divided by the chain ladder's mean WIS. sMAE is the mean absolute error
divided by the mean realized count, Cov.\ the coverage of the nominal 90\% interval, and Pooled the
relative WIS over horizons 0 to 24. Rel.\ WIS is shaded blue below 1 and magenta above 1 on a log
scale that saturates at 0.5 and 2, and Cov.\ is shaded by its distance from 0.90. Bold marks the
best value of each column within a stream, with ties all marked. NB is the negative binomial
likelihood, run after the Poisson results were known.}}
\end{table}
"""
    open(os.path.join(MS, "table_benchmark.tex"), "w", encoding="utf-8", newline="\n").write(tex)


def table_monitoring():
    s = pd.read_csv(os.path.join(W10, "injection_summary_clean.csv"))
    p = pd.read_csv(os.path.join(W10, "injection_pairs.csv"))
    s = s[(s.operating_point == "cal120") & (s.input == "MH") & (s.delta == 1.0)]
    p = p[(p.operating_point == "cal120") & (p.input == "MH") & (p.delta == 1.0) & (p.X == "N")]
    charts = [("R1", "Single month"), ("R2", "Two months"), ("CUSUM", "CUSUM"), ("EWMA", "EWMA")]
    arms = ("U", "E", "A", "N")
    share_max = float(s["share_detected"].max())
    full = np.ceil(share_max * 10) / 10          # bar length 1 at the next tenth above the largest share
    lines = []
    for ci, (c, clab) in enumerate(charts):
        for k, sh in enumerate(("step", "ramp")):
            g = s[(s.chart == c) & (s["shape"] == sh)].set_index("arm")
            share = [rf"\dbar{{{g.loc[a, 'share_detected'] / full:.3f}}}{{{g.loc[a, 'share_detected']:.2f}}}" for a in arms]
            delay = [f"{g.loc[a, 'mean_delay_miss12']:.2f}" for a in arms]
            diffs = []
            for y in ("A", "E"):
                r = p[(p.chart == c) & (p["shape"] == sh) & (p.Y == y)].iloc[0]
                top = num(r.diff_mean_delay_miss12_X_minus_Y, 2)
                if str(r.gain_established_this_calibration).strip() == "True":
                    top = r"\textbf{" + top + r"}\,\gain"
                diffs.append(r"\shortstack{" + top + r"\\[-1pt]{\tiny [" + num(r.ci_bonf_lo, 2) + ", "
                             + num(r.ci_bonf_hi, 2) + "]}}")
            n = int(g["n_units_clean"].iloc[0])
            first = rf"\multirow{{2}}{{*}}{{{clab}}}" if k == 0 else ""
            lines.append(f"{first} & {sh} & {n} & " + " & ".join(share) + " & " + " & ".join(delay)
                         + " & " + " & ".join(diffs) + r" \\")
        lines.append(r"\addlinespace[1.5pt]")
    lines = lines[:-1]
    tex = r"""%% Generated by analysis/31_results_tables.py from results/extended/w10/injection_summary_clean.csv and injection_pairs.csv. Do not edit.
\begin{table}[t]
\caption{\rmulti{Detection of Injected Surges by Monitoring Arm and Chart}}
\label{tab:monitoring}
\footnotesize
\centering
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}l l r llll rrrr cc@{}}
\toprule
 & & & \multicolumn{4}{c}{Share detected within 12 months} & \multicolumn{4}{c}{Mean delay (months)} & \multicolumn{2}{c}{Difference in delay} \\
\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(l){12-13}
Chart & Shape & $n$ & \multicolumn{1}{c}{U} & \multicolumn{1}{c}{E} & \multicolumn{1}{c}{A} & \multicolumn{1}{c}{N} & U & E & A & N & N$-$A & N$-$E \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\parbox{\linewidth}{\footnotesize
\rmulti{Note: multi-horizon charts, surges equal in size to the in-control mean, every arm calibrated
to one alarm per 120 stream-months. U is the unadjusted arm, E the own-delay baseline, A the
maturity-adjusted expectation, and N the corrected count. $n$ is the number of clean (stream,
onset) units. Bars show the share detected, with a full bar at """ + f"{full:.1f}" + r""". Mean delay
counts a miss as 12 months. Differences are in mean delay, with Bonferroni intervals over the
eight rows (level $1 - 0.05/8$) from a bootstrap over streams. A negative value means arm N
detected surges earlier. \gain\ and bold mark a gain that meets the pre-specified
rule: no lower share detected, a difference of at least half a month whose interval excludes zero,
and the same sign among surges both arms detect.}}
\end{table}
"""
    open(os.path.join(MS, "table_monitoring.tex"), "w", encoding="utf-8", newline="\n").write(tex)


if __name__ == "__main__":
    table_benchmark()
    table_monitoring()
    print("results tables written")
