"""W8: reporting hazard model with censoring, vehicle age, PH check, diagnostics.

    python analysis/14_hazard_model.py

Implements prereg/W8_hazard.md (frozen; the script stops unless its hash is frozen).
Outputs to results/extended/w8/: coef_<model>.csv, diagnostics.csv, band_hr.csv,
within_band_hr.csv, medians_by_age_all.csv, medians_by_age_balanced.csv,
obs_vs_fit_M2.csv, baseline_hazard.csv, w8_audit.json (all decision rules and checks).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import D_CAP, MATURE_MAX, PARQUET, RESULTS_EXT, T_CUTOFF, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w8")
FAMILIES = ["AIR BAGS", "ELECTRICAL SYSTEM", "ENGINE", "ENGINE AND ENGINE COOLING",
            "POWER TRAIN", "SERVICE BRAKES, HYDRAULIC", "STEERING", "STRUCTURE"]
AGE_LEVELS = ["0-1", "2-3", "4-6", "7-10", "11+", "unknown"]
DLEV = [str(d) for d in range(13)] + ["13-18", "19-24", "25-36"]
PH_BANDS = ["0", "1", "2-3", "4-6", "7-12", "13-36"]
REF = {"dlev": "0", "severity": "0", "era": "2015-2023", "channel": "IVOQ",
       "compfam": "OTHER", "age": "0-1"}
LEVELS = {"severity": ["0", "1", "2", "3"], "era": ["1995-2004", "2005-2014", "2015-2023"],
          "channel": ["IVOQ", "EVOQ", "VOQ", "MAVQ"], "compfam": FAMILIES + ["OTHER"],
          "age": AGE_LEVELS, "dlev": DLEV}
DISP_LIMIT = 1.5
RESTRICT_LAST = 2016 * 12 + 5          # cohorts 1995-01 to 2016-06
LATE_CAP = 120                          # restricted fits drop delays above 120 months


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dlev_of(d):
    d = np.asarray(d)
    return np.where(d <= 12, d.astype(int).astype(str),
                    np.where(d <= 18, "13-18", np.where(d <= 24, "19-24", "25-36")))


def ph_band_of(dlev):
    m = {"0": "0", "1": "1", "2": "2-3", "3": "2-3", "4": "4-6", "5": "4-6", "6": "4-6"}
    return np.array([m.get(x, "7-12" if x in [str(i) for i in range(7, 13)] else "13-36")
                     for x in dlev])


def age_band(df):
    yr = pd.to_numeric(df["yeartxt"].astype(str).str.strip(), errors="coerce")
    inc = df["cohort_p"].to_numpy() // 12
    age = inc - yr.to_numpy()
    bad = yr.isna().to_numpy() | (yr.to_numpy() == 9999) | (yr.to_numpy() < 1950) | (age <= -2)
    band = np.select([age <= 1, age <= 3, age <= 6, age <= 10], ["0-1", "2-3", "4-6", "7-10"], "11+")
    return np.where(bad, "unknown", band)


def prepare(df):
    m = (df["valid_delay"] & df["consumer"] & (df["cohort_p"] >= 1995 * 12)
         & (df["cohort_p"] <= MATURE_MAX) & (df["report_p"] <= T_CUTOFF))
    d = df.loc[m].copy()
    d["severity"] = d["severity"].astype(int).astype(str)
    yr = d["cohort_p"] // 12
    d["era"] = np.where(yr <= 2004, "1995-2004", np.where(yr <= 2014, "2005-2014", "2015-2023"))
    d["channel"] = d["cmpl_type"].astype(str)
    fam = d["comp_family"].astype(str)
    d["compfam"] = np.where(fam.isin(FAMILIES), fam, "OTHER")
    d["age"] = age_band(d)
    d["delay_m"] = d["delay_m"].astype(int)
    return d


def risk_cells(d, keys, censor, late_cap=None):
    """Aggregate to (keys x delay level) with events and person-periods (W8 Section 4)."""
    d = d if late_cap is None else d[d["delay_m"] <= late_cap]
    inside = d[d["delay_m"] <= D_CAP]
    ev = (inside.groupby(keys + ["delay_m"], observed=True).size()
          .unstack("delay_m", fill_value=0).reindex(columns=range(D_CAP + 1), fill_value=0))
    if censor:
        nc = d[d["delay_m"] > D_CAP].groupby(keys, observed=True).size()
        nc = nc.reindex(ev.index.union(nc.index), fill_value=0)
        ev = ev.reindex(nc.index, fill_value=0)
    else:
        nc = pd.Series(0, index=ev.index)
    E = ev.to_numpy(dtype=np.int64)
    at = E[:, ::-1].cumsum(axis=1)[:, ::-1] + nc.to_numpy()[:, None]
    idx = ev.index.to_frame(index=False)
    G, U = E.shape
    long = pd.DataFrame({k: np.repeat(idx[k].to_numpy(), U) for k in keys})
    long["d"] = np.tile(np.arange(U), G)
    long["events"] = E.ravel()
    long["at_risk"] = at.ravel()
    long = long[long["at_risk"] > 0]
    long["dlev"] = dlev_of(long["d"].to_numpy())
    agg = long.groupby(keys + ["dlev"], observed=True)[["events", "at_risk"]].sum().reset_index()
    return agg, int(nc.sum()), int(at.sum())


def design(cells, terms, interactions=()):
    """Dummy matrix with fixed levels and references; interactions as (var, var2[, map])."""
    X = {"const": np.ones(len(cells))}
    for v in terms:
        for lev in LEVELS[v]:
            if lev != REF[v]:
                X[f"{v}_{lev}"] = (cells[v].astype(str).to_numpy() == lev).astype(float)
    for (a, b) in interactions:
        va = cells[a].astype(str).to_numpy()
        vb = cells[b].astype(str).to_numpy() if b != "phband" else ph_band_of(cells["dlev"].astype(str).to_numpy())
        levs_b = PH_BANDS if b == "phband" else LEVELS[b]
        ref_b = "0" if b == "phband" else REF[b]
        for la in LEVELS[a]:
            if la == REF[a]:
                continue
            for lb in levs_b:
                if lb == ref_b:
                    continue
                X[f"{a}_{la}:{b}_{lb}"] = ((va == la) & (vb == lb)).astype(float)
    return pd.DataFrame(X, index=cells.index)


def fit(cells, terms, interactions=(), name=""):
    X = design(cells, terms, interactions)
    y_ev = cells["events"].to_numpy(float)
    y_ne = (cells["at_risk"] - cells["events"]).to_numpy(float)
    # drop-and-list rule (W8 Section 7, applied to every fit): a column with zero events or
    # zero person-periods cannot be estimated
    dropped = [c for c in X.columns if c != "const"
               and (X[c].to_numpy() @ y_ev == 0 or X[c].to_numpy() @ (y_ev + y_ne) == 0)]
    X = X.drop(columns=dropped)
    res = sm.GLM(np.column_stack([y_ev, y_ne]), X.to_numpy(),
                 family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit(maxiter=200)
    n = y_ev + y_ne
    mu = res.fittedvalues
    fe, fn = mu * n, (1 - mu) * n
    q = (fe >= 5) & (fn >= 5)
    pear = (y_ev - fe) / np.sqrt(np.maximum(n * mu * (1 - mu), 1e-300))
    k = X.shape[1]
    disp = float(np.sum(pear[q] ** 2) / max(int(q.sum()) - k, 1))
    scale = np.sqrt(disp) if disp > DISP_LIMIT else 1.0
    se = res.bse * scale
    z = res.params / se
    tab = pd.DataFrame({"term": X.columns, "beta": res.params, "se_naive": res.bse, "se": se,
                        "hr": np.exp(res.params), "hr_lo95": np.exp(res.params - 1.959964 * se),
                        "hr_hi95": np.exp(res.params + 1.959964 * se),
                        "p": 2 * stats.norm.sf(np.abs(z)), "p_naive": res.pvalues})
    ntrials = float(n.sum())
    info = {"model": name, "n_cells": int(len(cells)), "person_periods": int(n.sum()),
            "events": int(y_ev.sum()), "params": k, "deviance": float(res.deviance),
            "df_resid": int(res.df_resid), "aic": float(res.aic),
            "bic": float(res.deviance + k * np.log(ntrials) - 0.0) if False else
            float(-2 * res.llf + k * np.log(ntrials)),
            "pseudo_r2_dev": float(1 - res.deviance / res.null_deviance),
            "pearson_dispersion": disp, "dispersion_cells": int(q.sum()), "scaled": bool(scale > 1),
            "converged": bool(res.converged), "dropped_columns": dropped}
    return res, tab, info, X, scale


def nested_test(small, big):
    """Scaled F test when the larger model's dispersion exceeds the limit, else LR chi-square."""
    (rs, _, is_, Xs, _), (rb, _, ib, Xb, sb) = small, big
    dd = rs.deviance - rb.deviance
    ddf = Xb.shape[1] - Xs.shape[1]
    out = {"deviance_diff": float(dd), "df": int(ddf), "lr_p_naive": float(stats.chi2.sf(dd, ddf))}
    disp = ib["pearson_dispersion"]
    if disp > DISP_LIMIT:
        F = dd / ddf / disp
        out.update({"test": "scaled F", "F": float(F), "p": float(stats.f.sf(F, ddf, rb.df_resid))})
    else:
        out.update({"test": "LR chi-square", "p": out["lr_p_naive"]})
    return out


def hr_of(tab, term):
    r = tab[tab["term"] == term]
    return None if r.empty else {"hr": float(r["hr"].iloc[0]), "lo95": float(r["hr_lo95"].iloc[0]),
                                 "hi95": float(r["hr_hi95"].iloc[0]), "p": float(r["p"].iloc[0])}


def lincomb_hr(res, X, scale, terms):
    cols = list(X.columns)
    w = np.zeros(len(cols))
    for t in terms:
        if t not in cols:
            return None
        w[cols.index(t)] = 1.0
    b = float(w @ res.params)
    v = float(w @ res.cov_params() @ w) * scale ** 2
    se = np.sqrt(v)
    return {"hr": float(np.exp(b)), "lo95": float(np.exp(b - 1.959964 * se)),
            "hi95": float(np.exp(b + 1.959964 * se))}


def main():
    meta = require_frozen("W8_hazard.md")
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    da = load("02_delay_analysis")
    df = pd.read_parquet(PARQUET)
    d = prepare(df)
    audit = {"prereg": meta, "n_sample_uncapped": int(len(d)),
             "n_censored_full": int((d["delay_m"] > D_CAP).sum())}
    base_terms = ["dlev", "severity", "era", "channel", "compfam"]
    keys0 = ["severity", "era", "channel", "compfam"]
    keysf = keys0 + ["age"]

    # ---- M0-sub reproduction gate (cells of the printed model with late arrivals dropped, no age)
    c0s, _, _ = risk_cells(d, keys0, censor=False)
    m0s = fit(c0s, base_terms, name="M0-sub")
    y3 = hr_of(m0s[1], "severity_3")
    gate = {"n_cells": m0s[2]["n_cells"], "person_periods": m0s[2]["person_periods"],
            "Y3_hr": round(y3["hr"], 3), "pseudo_r2": round(m0s[2]["pseudo_r2_dev"], 3)}
    audit["reproduction_gate"] = gate
    if not (gate["n_cells"] == 4154 and gate["person_periods"] == 5637946
            and gate["Y3_hr"] == 0.710 and gate["pseudo_r2"] == 0.936):
        write_json(os.path.join(OUT, "w8_audit.json"), audit)
        raise SystemExit(f"M0-sub does not reproduce the printed model with late arrivals dropped: {gate}")

    # ---- fine cells and models
    fits, diag = {}, []
    c_m0, _, pp_m0 = risk_cells(d, keysf, censor=False)
    c_m1, ncens, pp_m1 = risk_cells(d, keysf, censor=True)
    audit["person_period_check"] = {"M0": pp_m0, "M1": pp_m1, "n_censored": ncens,
                                    "holds": bool(pp_m1 == pp_m0 + 37 * ncens)}
    if not audit["person_period_check"]["holds"]:
        write_json(os.path.join(OUT, "w8_audit.json"), audit)
        raise SystemExit("person-period check failed")
    dr = d[d["cohort_p"] <= RESTRICT_LAST]
    c_m0r, _, _ = risk_cells(dr, keysf, censor=False, late_cap=LATE_CAP)
    c_m1r, _, _ = risk_cells(dr, keysf, censor=True, late_cap=LATE_CAP)
    c_m1c, _, _ = risk_cells(dr, keysf, censor=True)
    c_m2s, _, _ = risk_cells(d[d["n_rows"] == 1], keysf, censor=True)
    plan = {
        "M0": (c_m0, base_terms, ()), "M0a": (c_m0, base_terms + ["age"], ()),
        "M1": (c_m1, base_terms, ()), "M2": (c_m1, base_terms + ["age"], ()),
        "M3": (c_m1, base_terms + ["age"], (("severity", "phband"),)),
        "M4": (c_m1, base_terms + ["age"], (("severity", "age"),)),
        "M0r": (c_m0r, base_terms, ()), "M0ar": (c_m0r, base_terms + ["age"], ()),
        "M1r": (c_m1r, base_terms, ()), "M2r": (c_m1r, base_terms + ["age"], ()),
        "M1c": (c_m1c, base_terms, ()), "M2s": (c_m2s, base_terms + ["age"], ()),
    }
    for name, (cells, terms, inter) in plan.items():
        fits[name] = fit(cells, terms, inter, name=name)
        fits[name][1].to_csv(os.path.join(OUT, f"coef_{name}.csv"), index=False)
        diag.append(fits[name][2])
        print(f"  {name}: cells {fits[name][2]['n_cells']}, dispersion "
              f"{fits[name][2]['pearson_dispersion']:.2f}", flush=True)
    diag.append(m0s[2])
    pd.DataFrame(diag).to_csv(os.path.join(OUT, "diagnostics.csv"), index=False)

    audit["nested_tests"] = {"M1_vs_M2": nested_test(fits["M1"], fits["M2"]),
                             "M2_vs_M3": nested_test(fits["M2"], fits["M3"]),
                             "M2_vs_M4": nested_test(fits["M2"], fits["M4"])}

    # ---- PH check (Section 6)
    rows, ph = [], {}
    res3, _, _, X3, s3 = fits["M3"]
    for c in ["1", "2", "3"]:
        hrs = []
        for b in PH_BANDS:
            terms = [f"severity_{c}"] + ([] if b == "0" else [f"severity_{c}:phband_{b}"])
            r = lincomb_hr(res3, X3, s3, terms)
            if r:
                rows.append({"class": f"Y{c}", "band": b, **r})
                hrs.append(r["hr"])
        ratio = max(hrs) / min(hrs) if hrs else None
        inter = [f"severity_{c}:phband_{b}" for b in PH_BANDS if b != "0"]
        cells = plan["M2"][0]
        small = fits["M2"]
        Xb = design(cells, base_terms + ["age"]).join(design(cells, [], (("severity", "phband"),))[inter])
        big_res = sm.GLM(np.column_stack([cells["events"], cells["at_risk"] - cells["events"]]),
                         Xb.to_numpy(), family=sm.families.Binomial(
                             link=sm.families.links.CLogLog())).fit(maxiter=200)
        dd, ddf = small[0].deviance - big_res.deviance, len(inter)
        disp = fits["M3"][2]["pearson_dispersion"]
        if disp > DISP_LIMIT:
            p = float(stats.f.sf(dd / ddf / disp, ddf, big_res.df_resid))
        else:
            p = float(stats.chi2.sf(dd, ddf))
        a, b_ = (ratio is not None and ratio > 1.25), p < 0.01
        wording = ("departure reported; M2 ratio described as an average over 36 months" if a and b_
                   else "interaction detectable, no band departs by more than 25 percent" if b_
                   else "no departure larger than 25 percent was detected")
        ph[f"Y{c}"] = {"max_over_min_band_hr": ratio, "class_test_p": p, "rule_a": a,
                       "rule_b": b_, "wording": wording}
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "band_hr.csv"), index=False)
    audit["proportional_hazards"] = ph

    # ---- vehicle age (Section 7)
    wb_rows, wb = [], {}
    for band in AGE_LEVELS:
        sub = d[d["age"] == band].copy()
        sub["channel"] = np.where(sub["channel"] == "MAVQ", "IVOQ", sub["channel"])
        n_y3 = int((sub["severity"] == "3").sum())
        try:
            cells, _, _ = risk_cells(sub, keys0, censor=True)
            r, tab, info, X, sc = fit(cells, base_terms, name=f"M1_band_{band}")
            est = info["converged"]
            h3 = hr_of(tab, "severity_3") if est else None
        except Exception as exc:  # not estimable
            est, h3, info = False, None, {"error": str(exc)}
        wb[band] = {"n_Y3": n_y3, "estimable": bool(est), "Y3": h3, "fit": info}
        for c in ["1", "2", "3"]:
            if est:
                hh = hr_of(tab, f"severity_{c}")
                if hh:
                    wb_rows.append({"age": band, "class": f"Y{c}", "n_Y3": n_y3, **hh})
    pd.DataFrame(wb_rows).to_csv(os.path.join(OUT, "within_band_hr.csv"), index=False)

    md = da.mature_set(df, day_level=True)
    md = md.assign(age=age_band(md), severity=md["severity"].astype(int).astype(str))
    def med_table(x):
        return (x.groupby(["age", "severity"])["delay_days"].agg(["median", "count"]).reset_index())
    med_all = med_table(md)
    med_bal = med_table(md[md["cohort_p"] <= RESTRICT_LAST])
    med_all.to_csv(os.path.join(OUT, "medians_by_age_all.csv"), index=False)
    med_bal.to_csv(os.path.join(OUT, "medians_by_age_balanced.csv"), index=False)
    age_rule = {}
    for band in [b for b in AGE_LEVELS if b != "unknown"]:
        n_y3 = wb[band]["n_Y3"]
        if n_y3 < 100:
            age_rule[band] = {"status": "too thin", "n_Y3": n_y3}
            continue
        mb = med_bal[med_bal["age"] == band].set_index("severity")["median"]
        a = bool("3" in mb and "0" in mb and mb["3"] > mb["0"])
        h3 = wb[band]["Y3"]
        b_ = bool(wb[band]["estimable"] and h3 and h3["hr"] < 1 and h3["hi95"] < 1)
        age_rule[band] = {"n_Y3": n_y3, "a_median": a, "b_hazard": b_, "passes": a and b_}
    evaluated = [v for v in age_rule.values() if "passes" in v]
    audit["age_rule"] = {"bands": age_rule, "gradient_holds_sentence_allowed":
                         bool(evaluated) and all(v["passes"] for v in evaluated)}

    # ---- censoring-shift sensitivity (Section 9)
    def y3(name):
        return hr_of(fits[name][1], "severity_3")["hr"]
    full, restr = y3("M2") / y3("M0a"), y3("M2r") / y3("M0ar")
    ratio = full / restr
    sensitive = not (1 / 1.05 <= ratio <= 1.05)
    audit["censoring_shift"] = {"full_M2_over_M0a": full, "restricted_M2r_over_M0ar": restr,
                                "ratio": ratio, "M1_over_M0": y3("M1") / y3("M0"),
                                "M1r_over_M0r": y3("M1r") / y3("M0r"), "sensitive": sensitive,
                                "quoted_model": "M2r" if sensitive else "M2"}

    # ---- severity and age ratios per model, baseline, observed vs fitted
    summ = {}
    for name in ["M0", "M1", "M2", "M1r", "M2r", "M2s", "M0a", "M0ar", "M1c"]:
        tab = fits[name][1]
        summ[name] = {t: hr_of(tab, t) for t in tab["term"] if t.startswith(("severity_", "age_"))}
    summ["M0-sub"] = {t: hr_of(m0s[1], t) for t in m0s[1]["term"] if t.startswith("severity_")}
    audit["ratios"] = summ
    base_rows = []
    for name in ["M0", "M2"]:
        tab = fits[name][1].set_index("term")["beta"]
        for lev in DLEV:
            eta = tab["const"] + (0 if lev == "0" else tab.get(f"dlev_{lev}", np.nan))
            base_rows.append({"model": name, "dlev": lev, "hazard": 1 - np.exp(-np.exp(eta))})
    pd.DataFrame(base_rows).to_csv(os.path.join(OUT, "baseline_hazard.csv"), index=False)
    cells = plan["M2"][0].copy()
    cells["fitted_events"] = fits["M2"][0].fittedvalues * cells["at_risk"]
    ovf = cells.groupby(["dlev", "severity"])[["events", "fitted_events", "at_risk"]].sum().reset_index()
    ovf["obs_hazard"] = ovf["events"] / ovf["at_risk"]
    ovf["fit_hazard"] = ovf["fitted_events"] / ovf["at_risk"]
    ovf.to_csv(os.path.join(OUT, "obs_vs_fit_M2.csv"), index=False)
    audit["n_families_pooled_into_other"] = int(d.loc[d["compfam"] == "OTHER", "comp_family"].nunique())
    audit["seconds"] = round(time.time() - t0, 1)
    write_json(os.path.join(OUT, "w8_audit.json"), audit)
    print("gate", gate, "| quoted model", audit["censoring_shift"]["quoted_model"],
          f"| {audit['seconds']} s")


if __name__ == "__main__":
    main()
