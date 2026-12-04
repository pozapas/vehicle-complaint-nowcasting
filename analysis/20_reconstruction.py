"""W3: ODINO handling, P8 classifications, duplicates, single-row results,
multi-family sweep, revision of the record across snapshots.

    python analysis/20_reconstruction.py

Implements prereg/W3_reconstruction.md (frozen, Section 11 corrections). Needs the snapshot
tables of W11a (results/extended/w11a/complaints_S*.parquet and cutoffs.json). Outputs results/extended/w3/.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chainladder as cl  # noqa: E402
import snapshot_build as sb  # noqa: E402
from common import (D_CAP, PARQUET, RAW_DIR, RESULTS_EXT, T_CUTOFF, W_DEFAULT,  # noqa: E402
                    write_json)
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w3")
W11A = os.path.join(RESULTS_EXT, "w11a")
VIN_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{11}$")
DAY_CAP = 3650
HS = (0, 1, 2, 3, 6, 12, 24)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def day_mature(c, cutoff_p):
    return c[c["valid_delay"] & c["consumer"] & (c["cohort_p"] >= 1995 * 12)
             & (c["cohort_p"] <= cutoff_p - D_CAP) & (c["delay_days"] <= DAY_CAP)]


def quantiles_by(c, cls, delay="delay_days"):
    g = c.groupby(cls)[delay]
    return pd.DataFrame({"n": g.size(), "p25": g.quantile(.25), "median": g.median(),
                         "p75": g.quantile(.75), "p90": g.quantile(.9)})


def p8_check(c, cls):
    q = quantiles_by(c, cls)
    med = q["median"]
    yr = (c["cohort_p"] // 12).astype(int)
    by = c.assign(yr=yr).groupby(["yr", cls])["delay_days"].agg(["median", "size"]).unstack(cls)
    years = by[by[("size", 3)] >= 20] if ("size", 3) in by else by.iloc[0:0]
    ii = bool((years[("median", 3)] > years[("median", 0)]).all()) if len(years) else False
    i = bool(med.get(3, np.nan) >= 2 * med.get(0, np.nan))
    iii = bool(med.idxmax() == 3)
    return {"medians": med.to_dict(), "ratio": float(med.get(3) / med.get(0)),
            "i_ratio_ge_2": i, "ii_every_year": ii, "years_tested": int(len(years)),
            "iii_longest": iii, "order": list(med.sort_values().index.astype(int)),
            "passes": i and ii and iii}


def valid_vin(v):
    v = v.fillna("").astype(str).str.strip().str.upper()
    ok = v.str.match(VIN_RE.pattern) & (v.str.len() == 11)
    rep = v.apply(lambda s: len(set(s)) == 1 if s else True)
    return ok & ~rep


def candidate_groups(c, strict):
    """Connected components of candidate duplicate pairs (W3 Section 5)."""
    d = c[c["vin_ok"] & c["faildate_i"].notna()].copy()
    key = ["vin", "faildate_i", "make", "modeltxt", "yeartxt"]
    d["cell"] = d.groupby(key, observed=True).ngroup()
    sizes = d.groupby("cell").size()
    d = d[d["cell"].isin(sizes[sizes >= 2].index)]
    parent = {o: o for o in d["odino"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    pairs, crit = 0, {"state": 0, "miles": 0, "cdescr": 0}
    for _, g in d.groupby("cell"):
        recs = g[["odino", "state", "miles", "cdescr_hash"]].to_numpy()
        n = len(recs)
        for i in range(n):
            for j in range(i + 1, n):
                st = recs[i][1] != "" and recs[i][1] == recs[j][1]
                mi = recs[i][2] not in ("", "0") and recs[i][2] == recs[j][2]
                cd = recs[i][3] != "" and recs[i][3] == recs[j][3]
                k = st + mi + cd
                if k >= (2 if strict else 1):
                    pairs += 1
                    crit["state"] += st; crit["miles"] += mi; crit["cdescr"] += cd
                    a, b = find(recs[i][0]), find(recs[j][0])
                    if a != b:
                        parent[b] = a
    comp = pd.Series({o: find(o) for o in parent})
    grp = comp[comp.groupby(comp).transform("size") >= 2]
    return grp, pairs, crit


def dedup(c, grp, keep_class="own"):
    if grp.empty:
        return c
    g = c[c["odino"].isin(grp.index)].assign(group=lambda x: x["odino"].map(grp))
    keep = g.sort_values(["ldate_i", "odino"]).groupby("group").head(1)
    if keep_class == "max":
        mx = g.groupby("group")["severity"].max()
        keep = keep.assign(severity=keep["group"].map(mx).to_numpy())
    rest = c[~c["odino"].isin(grp.index)]
    return pd.concat([rest, keep.drop(columns=["group"])], ignore_index=True)


def factors(c, T=T_CUTOFF):
    out = {}
    cons = c[c["consumer"]]
    for s in ("all", "Y0", "Y1", "Y2", "Y3", "severe"):
        sev = cons["severity"].to_numpy()
        msk = None if s == "all" else (sev >= 1 if s == "severe" else sev == int(s[1]))
        tri = cl.build_triangle(cons, T, D_CAP, mask=msk)
        out[s] = cl.fit_F(tri, T, D_CAP, W_DEFAULT)[1]
    return out


def max_factor_diff(fa, fb, streams=("Y0", "Y1", "Y2", "Y3", "severe")):
    return float(max(abs(fa[s][h] - fb[s][h]) for s in streams for h in HS))


def multi_family_sweep(cons, fam_sets):
    cs = load("05_case_studies")
    sev_mask = cons["severity"].to_numpy() >= 1
    sevc = cons[sev_mask]
    long = fam_sets[fam_sets["odino"].isin(sevc["odino"])].merge(
        sevc[["odino", "make"]].astype({"make": str}), on="odino")
    pair = long.groupby(["make", "family"]).size()
    cand = pair[pair >= 60].index.tolist()
    cutoffs = list(range(cs.SCAN_FIRST, min(cs.SCAN_LAST, T_CUTOFF) + 1))
    sev_tri = cl.build_triangle(cons, T_CUTOFF, D_CAP, t0=cs.T0, mask=sev_mask)
    Fmap = cs.pooled_F_by_cutoff(sev_tri, cutoffs)
    od = cons["odino"].to_numpy()
    mk_arr = cons["make"].astype(str).to_numpy()
    rows, ntr, mtr = [], [], []
    fam_index = long.groupby(["make", "family"])["odino"].apply(set)
    for mk, fm in cand:
        m = sev_mask & (mk_arr == mk) & np.isin(od, list(fam_index[(mk, fm)]))
        tri = cs.build_stream_triangle(cons, m)
        tot = np.cumsum(tri, axis=1)[:, D_CAP]
        if np.convolve(tot, np.ones(24), mode="valid").max() < 30:
            continue
        z = cs.z_series(tri, Fmap, cutoffs)
        if len(z) == 0:
            continue
        r = {"make": mk, "comp_family": fm}
        ntr.append((np.asarray(z["z_naive"], float), np.asarray(z["Tstar"])))
        mtr.append((np.asarray(z["z_naive_matched"], float), np.asarray(z["Tstar"])))
        for arm in ("naive", "naive_matched", "nowcast"):
            r[f"tau_{arm}"] = cs.first_alarm(z[f"z_{arm}"], z["Tstar"])
        rows.append(r)
    g = pd.DataFrame(rows)
    n_now = int(g["tau_nowcast"].notna().sum())
    spec = {}
    for arm, tr in (("naive", ntr), ("naive_matched", mtr)):
        th = cs.match_threshold(tr, n_now)
        taus = [cs.first_alarm(zz, mm, th) for zz, mm in tr]
        d = (pd.Series(taus, dtype="float") - g["tau_nowcast"]).dropna()
        spec[arm] = {"threshold": float(th), "n_alarming": int(sum(t is not None for t in taus)),
                     "n_both": int(len(d)), "median_gain": float(d.median()) if len(d) else None,
                     "mean_gain": float(d.mean()) if len(d) else None}
    return {"n_screened": len(cand), "n_evaluated": int(len(g)),
            "n_alarming": {a: int(g[f"tau_{a}"].notna().sum()) for a in ("naive", "naive_matched", "nowcast")},
            "specificity_matched": spec}


def revision(a, b, a_cut, a_name, b_name):
    both = a.merge(b, on="odino", suffixes=("_a", "_b"))
    out = {"pair": f"{a_name}-{b_name}", "n_both": int(len(both))}
    agep = a_cut - both["report_p_a"]
    both["age_band"] = pd.cut(agep, [-1e9, -1, 1, 6, 12, 36, 1e9],
                              labels=["after_cutoff", "0-1", "2-6", "7-12", "13-36", ">36"])
    trans = pd.crosstab([both["age_band"], both["severity_a"]], both["severity_b"])
    out["transitions"] = {str(k): v for k, v in trans.stack().to_dict().items()}
    out["upgrades"] = int((both["severity_b"] > both["severity_a"]).sum())
    out["downgrades"] = int((both["severity_b"] < both["severity_a"]).sum())
    for f in ("crash", "fire", "injured", "deaths", "n_rows", "make", "yeartxt", "cmpl_type",
              "consumer", "comp_family", "ldate_i"):
        out[f"changed_{f}"] = int((both[f"{f}_a"].astype(str) != both[f"{f}_b"].astype(str)).sum())
    fa, fb = both["faildate_i_a"], both["faildate_i_b"]
    out["faildate_missing_to_present"] = int((fa.isna() & fb.notna()).sum())
    out["faildate_present_to_missing"] = int((fa.notna() & fb.isna()).sum())
    out["faildate_changed"] = int((fa.notna() & fb.notna() & (fa != fb)).sum())
    lat_a = both["ldate_latest_dt_a"].astype(str); lat_b = both["ldate_latest_dt_b"].astype(str)
    out["changed_latest_ldate"] = int((lat_a != lat_b).sum())
    up3 = both[(both["severity_b"] == 3) & (both["severity_a"] < 3)]
    out["upgraded_to_fatal"] = int(len(up3))
    out["upgraded_to_fatal_ldate_changed"] = int((up3["ldate_i_a"] != up3["ldate_i_b"]).sum())
    out["upgraded_to_fatal_delays"] = up3["delay_days_b"].tolist()
    a_ids, b_ids = set(a["odino"]), set(b["odino"])
    cut_ld = (a_cut // 12) * 10000 + (a_cut % 12 + 1) * 100 + 31
    new_late = b[~b["odino"].isin(a_ids) & (b["ldate_i"] <= cut_ld)]
    vanished = a[~a["odino"].isin(b_ids)]
    out["entered_late"] = int(len(new_late))
    out["entered_late_by_class"] = new_late["severity"].value_counts().to_dict()
    da = (new_late["datea_first_dt"] - pd.to_datetime(new_late["ldate_i"].astype("Int64").astype(str),
                                                      format="%Y%m%d", errors="coerce")).dt.days
    out["entered_late_datea_minus_ldate"] = {"share_negative": float((da < 0).mean()) if len(da) else None,
                                             "share_over_30": float((da > 30).mean()) if len(da) else None}
    out["vanished"] = int(len(vanished))
    out["vanished_by_class"] = vanished["severity"].value_counts().to_dict()
    return out, new_late, vanished


def link(new, other, strict):
    key = ["vin", "faildate_i", "make", "modeltxt", "yeartxt"]
    x = new[new["vin_ok"] & new["faildate_i"].notna()]
    y = other[other["vin_ok"] & other["faildate_i"].notna()]
    m = x.merge(y, on=key, suffixes=("_n", "_o"))
    if m.empty:
        return {"linked_pairs": 0}
    st = (m["state_n"] != "") & (m["state_n"] == m["state_o"])
    mi = ~m["miles_n"].isin(["", "0"]) & (m["miles_n"] == m["miles_o"])
    cd = (m["cdescr_hash_n"] != "") & (m["cdescr_hash_n"] == m["cdescr_hash_o"])
    m = m[(st.astype(int) + mi.astype(int) + cd.astype(int)) >= (2 if strict else 1)]
    m = m[m["odino_n"] != m["odino_o"]]
    return {"linked_pairs": int(len(m)),
            "class_table": {str(k): int(v) for k, v in pd.crosstab(m["severity_o"], m["severity_n"]).stack().items()},
            "newer_higher_class": int((m["severity_n"] > m["severity_o"]).sum()),
            "median_ldate_gap_days": float((pd.to_datetime(m["ldate_i_n"].astype(str), format="%Y%m%d")
                                            - pd.to_datetime(m["ldate_i_o"].astype(str), format="%Y%m%d")).dt.days.median())}


def main():
    meta = require_frozen("W3_reconstruction.md")
    require_frozen("W11a_snapshots.md")
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    audit = {"prereg": meta}
    # ---- S2 rows and table (parity-gated)
    rows, st = sb.parse_rows(RAW_DIR)
    c = sb.collapse(rows, T_CUTOFF)
    prob = sb.parity_check(c, PARQUET)
    if prob:
        raise SystemExit(f"S2 parity check failed: {prob}")
    c["vin_ok"] = valid_vin(c["vin"]).to_numpy()
    c.to_parquet(os.path.join(OUT, "complaints_reconstructed.parquet"), index=False)
    audit["parse"] = st
    # ---- Section 3 ODINO audit
    r = rows[rows["odino"].notna()].copy()
    r["odino"] = r["odino"].astype("int64")
    npr = r.groupby("odino").size()
    audit["rows"] = int(len(r)); audit["distinct_odino"] = int(npr.size)
    audit["rows_per_odino"] = pd.cut(npr, [0, 1, 2, 3, 9, 1e9], labels=["1", "2", "3", "4-9", "10+"]).value_counts().to_dict()
    multi = npr[npr > 1].index
    rm = r[r["odino"].isin(multi)]
    dis = {}
    for f in ("faildate_dt", "ldate_dt", "crash", "fire", "injured", "deaths", "severity",
              "make", "yeartxt", "cmpl_type", "comp_family"):
        nun = rm.groupby("odino")[f].nunique(dropna=True)
        dis[f] = {"share_of_multirow": float((nun > 1).mean()), "share_of_all": float((nun > 1).sum() / npr.size)}
    audit["row_disagreement"] = dis
    first_cls = r.groupby("odino")["severity"].first()
    c["severity_first"] = c["odino"].map(first_cls).astype(int)
    diff = c["severity"] != c["severity_first"]
    dm = day_mature(c, T_CUTOFF)
    audit["max_vs_first_class"] = {
        "all_complaints": (c["severity"] != c["severity_first"]).groupby(c["severity"]).mean().to_dict(),
        "day_mature": (dm["severity"] != dm["severity_first"]).groupby(dm["severity"]).mean().to_dict(),
        "share_all": float(diff.mean())}
    pre = c["ldate_i"] < 20021215
    audit["pre_2002_12_15"] = {"complaints": int(pre.sum()), "multi_row_share": float((c.loc[pre, "n_rows"] > 1).mean())}
    # ---- Section 5 duplicates
    pop = c[c["consumer"] & c["valid_delay"]].copy()
    dup = {}
    groups = {}
    for name, strict in (("loose", False), ("strict", True)):
        grp_all, pairs_all, _ = candidate_groups(c, strict)
        grp, pairs, crit = candidate_groups(pop, strict)
        groups[name] = grp
        sizes = grp.groupby(grp).size() if len(grp) else pd.Series(dtype=int)
        dup[name] = {"pairs_analysis_pop": pairs, "groups": int(sizes.size), "complaints_in_groups": int(len(grp)),
                     "by_class": pop[pop["odino"].isin(grp.index)]["severity"].value_counts().to_dict(),
                     "group_size_dist": sizes.value_counts().sort_index().to_dict(), "max_group": int(sizes.max()) if len(sizes) else 0,
                     "criterion_counts": crit, "pairs_all_complaints": pairs_all,
                     "groups_all_complaints": int(grp_all.groupby(grp_all).ngroups) if len(grp_all) else 0}
    dup["no_valid_vin_by_class"] = c[~c["vin_ok"]]["severity"].value_counts().to_dict()
    era = pd.cut(c["report_p"] // 12, [1994, 2004, 2014, 2030], labels=["1995-2004", "2005-2014", "2015+"])
    dup["field_availability_by_era"] = {
        f: c.assign(era=era).groupby("era", observed=True)[f].apply(lambda s: float((s.astype(str).str.strip().isin(["", "0"]) == False).mean())).to_dict()
        for f in ("state", "miles", "cdescr_hash")}
    audit["duplicates"] = dup
    # ---- Section 4 classifications and P8
    base = day_mature(c, T_CUTOFF)
    cls_sets = {"a_max": base.assign(cls=base["severity"]),
                "b_first_row": base.assign(cls=base["severity_first"]),
                "c_single_row": base[base["n_rows"] == 1].assign(cls=lambda x: x["severity"])}
    for name in ("loose", "strict"):
        dd = day_mature(dedup(c, groups[name], "own"), T_CUTOFF)
        cls_sets[f"{'d' if name == 'loose' else 'e'}_dedup_{name}"] = dd.assign(cls=dd["severity"])
    p8 = {k: p8_check(v, "cls") for k, v in cls_sets.items()}
    p8["position_held"] = all(p8[k]["passes"] for k in ("b_first_row", "c_single_row", "d_dedup_loose", "e_dedup_strict"))
    ga = p8["a_max"]["medians"][3] - p8["a_max"]["medians"][0]
    gb = p8["b_first_row"]["medians"][3] - p8["b_first_row"]["medians"][0]
    p8["gap_days_a"], p8["gap_days_b"], p8["share_of_gap_from_rule"] = ga, gb, 1 - gb / ga
    audit["P8"] = p8
    fl = r.groupby("odino").agg(ld_last=("ldate_dt", "max"), fd_first=("faildate_dt", "min"),
                                fd_last=("faildate_dt", "max"), ld_first=("ldate_dt", "min"))
    bb = base.set_index("odino").join(fl)
    v1 = (bb["ld_last"] - bb["fd_first"]).dt.days
    v2 = (bb["ld_first"] - bb["fd_last"]).dt.days
    audit["delay_variants_described"] = {
        "latest_ldate_minus_earliest_faildate": bb.assign(v=v1).groupby("severity")["v"].median().to_dict(),
        "earliest_ldate_minus_latest_faildate": bb.assign(v=v2).groupby("severity")["v"].median().to_dict(),
        "post_2002_12_15_max_rule": base[base["ldate_i"] >= 20021215].groupby("severity")["delay_days"].median().to_dict()}
    for k, v in cls_sets.items():
        quantiles_by(v, "cls").to_csv(os.path.join(OUT, f"quantiles_{k}.csv"))
    # ---- Section 5 sensitivity on Table 1 and Table 3
    F0 = factors(c)
    sens = {}
    for name in ("loose", "strict"):
        for kc in ("own", "max"):
            dd = dedup(c, groups[name], kc)
            Fd = factors(dd)
            sens[f"{name}_{kc}"] = {"max_abs_factor_diff": max_factor_diff(F0, Fd),
                                    "quantiles": quantiles_by(day_mature(dd, T_CUTOFF), "severity").to_dict()}
    audit["dedup_sensitivity"] = sens
    # ---- Section 6 single-row results and multi-family sweep
    single = c[c["n_rows"] == 1]
    Fs = factors(single)
    audit["single_row_factor_max_abs_diff"] = max_factor_diff(F0, Fs)
    pd.DataFrame({s: Fs[s][list(HS)] for s in Fs}, index=list(HS)).to_csv(os.path.join(OUT, "factors_single_row.csv"))
    quantiles_by(day_mature(single, T_CUTOFF), "severity").to_csv(os.path.join(OUT, "table1_single_row.csv"))
    fam_sets = r[["odino", "comp_family"]].drop_duplicates().rename(columns={"comp_family": "family"})
    cons = pd.read_parquet(PARQUET)
    cons = cons[cons["consumer"]].copy()
    audit["multi_family_sweep"] = multi_family_sweep(cons, fam_sets)
    print("  multi-family sweep done", flush=True)
    del rows, r
    # ---- Section 7 revision of the record
    cuts = json.load(open(os.path.join(W11A, "cutoffs.json"), encoding="utf-8"))
    snaps = {}
    for n in ("S1", "S2", "S3"):
        t = pd.read_parquet(os.path.join(W11A, f"complaints_{n}.parquet"))
        t["vin_ok"] = valid_vin(t["vin"]).to_numpy()
        snaps[n] = t
    rev = {}
    for a_n, b_n in (("S1", "S2"), ("S2", "S3"), ("S1", "S3")):
        o, new_late, vanished = revision(snaps[a_n], snaps[b_n], cuts[a_n]["cutoff_p"], a_n, b_n)
        for nm, strict in (("loose", False), ("strict", True)):
            o[f"link_new_{nm}"] = link(new_late, snaps[a_n], strict)
            o[f"link_vanished_{nm}"] = link(vanished, snaps[b_n], strict)
        a_m = day_mature(snaps[a_n], cuts[a_n]["cutoff_p"])
        cut_ld = (cuts[a_n]["cutoff_p"] // 12) * 10000 + (cuts[a_n]["cutoff_p"] % 12 + 1) * 100 + 31
        b_r = snaps[b_n][snaps[b_n]["ldate_i"] <= cut_ld]
        b_m = day_mature(b_r, cuts[a_n]["cutoff_p"])
        med_a = a_m.groupby("severity")["delay_days"].median()
        o["impact_medians_earlier"] = med_a.to_dict()
        o["impact_medians_later_restricted"] = b_m.groupby("severity")["delay_days"].median().to_dict()
        o["upgraded_to_fatal_below_earlier_fatal_median"] = int(sum(d < med_a.get(3, np.inf) for d in o["upgraded_to_fatal_delays"] if d == d))
        o["spans_days_by_file"] = {f["file"]: f.get("mtime") for f in cuts[b_n]["files"]}
        rev[f"{a_n}-{b_n}"] = o
        print(f"  severity revision {a_n}-{b_n}: upgrades {o['upgrades']}, to fatal {o['upgraded_to_fatal']}", flush=True)
    s2 = snaps["S2"]; s2 = s2[s2["consumer"] & s2["valid_delay"]]
    fp = s2[s2["odino"].isin(groups["loose"].index)].assign(g=lambda x: x["odino"].map(groups["loose"]))
    mixed = fp.groupby("g").filter(lambda x: (x["severity"] == 3).any() and (x["severity"] < 3).any())
    later = mixed.groupby("g").apply(lambda x: x.loc[x["severity"] == 3, "ldate_i"].min() > x.loc[x["severity"] < 3, "ldate_i"].min())
    rev["within_S2_footprint_loose"] = {"groups_with_fatal_and_nonfatal": int(mixed["g"].nunique()),
                                        "fatal_has_later_ldate": int(later.sum())}
    audit["record_revision"] = rev
    audit["seconds"] = round(time.time() - t0, 1)
    write_json(os.path.join(OUT, "w3_audit.json"), audit)
    print(f"done in {audit['seconds']} s; P8 held: {p8['position_held']}")


if __name__ == "__main__":
    main()
