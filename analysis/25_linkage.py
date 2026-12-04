"""W11b: agreement of the W10 sweep alarms with later regulatory action (gated).

Pre-specification: prereg/W11b_linkage.md (frozen),
with chart and arm definitions from W10_detection.md (frozen). Order (Section 6): the
feasibility gate (Section 3) and the zero-row listing are written to disk before any
Section 4 code runs; on gate failure the script stops after writing the gate and audit.

Outputs: results/extended/w11b/. Never writes into results/ or Data/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import string
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import ROOT, RESULTS_EXT, p_to_str, str_to_p, write_json  # noqa: E402
from prereg_guard import require_frozen  # noqa: E402

OUT = os.path.join(RESULTS_EXT, "w11b")
W10 = os.path.join(RESULTS_EXT, "w10")
RAW = os.path.join(ROOT, "Data", "external", "raw")
INV_DIR = os.path.join(RAW, "nhtsa_inv_20261123")
RCL_DIR = os.path.join(RAW, "nhtsa_rcl_20261123")

N_INV_FIELDS, N_RCL_FIELDS = 11, 29
INV_COLS = {"action": 0, "make": 1, "compname": 4, "odate": 6, "campno": 8}
RCL_COLS = {"record_id": 0, "campno": 1, "make": 2, "compname": 6, "rcltypecd": 10,
            "odate_owner": 12, "influenced_by": 13, "rcdate": 15, "fmvss": 18}

MON_FIRST, MON_LAST = str_to_p("2005-01"), str_to_p("2023-06")     # alarms monitored
EV_FIRST, EV_LAST = str_to_p("2005-01"), str_to_p("2025-06")       # events counted
PRE_FIRST, PRE_LAST = str_to_p("2007-01"), str_to_p("2023-07")     # preceded-share window
NM = MON_LAST - MON_FIRST + 1        # 222 monitored months, index 0..221
NE = EV_LAST - EV_FIRST + 1          # 246 event months, index 0..245
PRE_LO, PRE_HI = PRE_FIRST - EV_FIRST, PRE_LAST - EV_FIRST         # 24..222
GATE_MIN_STREAMS, GATE_MIN_EVENTS, N_STREAMS = 107, 200, 214
EPI_GAP = 12
WIN = 24
B_BOOT, SEED_BOOT = 2000, 20261137
N_BENCH, SEED_BENCH = 1000, 20261138
MIN_CELL = 30
CHARTS = ["R1", "R2", "CUSUM", "EWMA"]
INPUTS = ["z0", "MH"]
ARMS = ["U", "E", "A", "N"]
PRIMARY_CELLS = [("z0", "R2", "N"), ("MH", "CUSUM", "N")]
ARM_PAIRS = [("N", "A"), ("N", "E"), ("A", "E"), ("N", "U"), ("A", "U"), ("E", "U")]
MEASURES = ["followed", "preceded", "reverse_preceded_by_event"]
CLAIM_MEASURES = ("followed", "preceded")     # the descriptive reverse measure carries no claim flag
PUNCT = str.maketrans("", "", string.punctuation)

T_START = time.time()
LOG_LINES = []


def log(msg):
    line = f"[{time.time() - T_START:8.1f}s] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s):
    """Section 2: upper case, remove punctuation, collapse internal white space, trim."""
    return " ".join(str(s).upper().translate(PUNCT).split())


def family(comp):
    """Complaint rule: text before the first colon (split before normalizing)."""
    return norm(str(comp).split(":", 1)[0])


def camp_key(c):
    """CAMPNO link key: first nine characters; 6-character INV values padded with '000'."""
    c = str(c).strip()
    if c == "":
        return ""
    if len(c) == 6:
        c = c + "000"
    return c[:9]


def read_flat(path, nfields, cols):
    with open(path, "r", encoding="latin-1", newline="") as fh:
        data = fh.read()
    lines = data.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    keep, bad = [], 0
    for ln in lines:
        parts = ln.rstrip("\r").split("\t")
        if len(parts) != nfields:
            bad += 1
            continue
        keep.append([parts[i] for i in cols.values()])
    df = pd.DataFrame(keep, columns=list(cols.keys()), dtype=str)
    return df, {"lines_read": len(lines), "lines_wrong_field_count_dropped": bad,
                "rows_kept": len(df)}


def month_of(datestr):
    d = pd.to_datetime(datestr.str.strip(), format="%Y%m%d", errors="coerce")
    return d, (d.dt.year * 12 + d.dt.month - 1)


# --------------------------------------------------------------------------- gate stage
def load_and_gate(audit):
    files = {}
    man_inv = json.load(open(os.path.join(INV_DIR, "manifest.json"), encoding="utf-8"))
    man_rcl = json.load(open(os.path.join(RCL_DIR, "manifest.json"), encoding="utf-8"))
    man = {}
    for m in (man_inv, man_rcl):
        for f in m["files"]:
            man[f["file"]] = f["sha256"]
            for e in f.get("extracted", []):
                man[e["path"]] = e["sha256"]
    paths = {"FLAT_INV.txt": os.path.join(INV_DIR, "extracted", "FLAT_INV.txt"),
             "FLAT_RCL_PRE_2010.txt": os.path.join(RCL_DIR, "extracted", "FLAT_RCL_PRE_2010.txt"),
             "FLAT_RCL_POST_2010.txt": os.path.join(RCL_DIR, "extracted", "FLAT_RCL_POST_2010.txt"),
             "INV.txt": os.path.join(INV_DIR, "INV.txt"), "RCL.txt": os.path.join(RCL_DIR, "RCL.txt")}
    for k, p in paths.items():
        h = sha256(p)
        files[k] = {"path": os.path.relpath(p, ROOT), "sha256": h, "manifest_sha256": man.get(k),
                    "match": h == man.get(k)}
        if h != man.get(k):
            raise SystemExit(f"SHA-256 of {k} does not match its manifest; stopping.")
    audit["input_files"] = files
    log("input hashes match manifests")

    inv, s_inv = read_flat(paths["FLAT_INV.txt"], N_INV_FIELDS, INV_COLS)
    pre, s_pre = read_flat(paths["FLAT_RCL_PRE_2010.txt"], N_RCL_FIELDS, RCL_COLS)
    post, s_post = read_flat(paths["FLAT_RCL_POST_2010.txt"], N_RCL_FIELDS, RCL_COLS)
    audit["reading"] = {"FLAT_INV.txt": s_inv, "FLAT_RCL_PRE_2010.txt": s_pre,
                        "FLAT_RCL_POST_2010.txt": s_post}
    log(f"read INV {s_inv}, PRE {s_pre}, POST {s_post}")
    pre["src"], post["src"] = "PRE", "POST"
    rcl_all = pd.concat([pre, post], ignore_index=True)
    rid = rcl_all["record_id"].str.strip()
    dup = rid.duplicated(keep="first")
    rcl = rcl_all[~dup].copy()
    audit["reading"]["recall_concat_rows"] = int(len(rcl_all))
    audit["reading"]["recall_duplicate_record_id_removed"] = int(dup.sum())
    audit["reading"]["recall_rows_after_dedup"] = int(len(rcl))

    # ---- streams (W10 names MAKE|FAMILY, the 214 sweep streams; case studies are separate files)
    masks = pd.read_csv(os.path.join(W10, "sweep_monitored_masks.csv"), usecols=["stream"])
    names = list(dict.fromkeys(masks["stream"].tolist()))
    assert len(names) == N_STREAMS, len(names)
    assert all(n.count("|") == 1 for n in names)
    st_make = [norm(n.split("|")[0]) for n in names]
    st_fam = [norm(n.split("|")[1]) for n in names]
    keymap = {}
    for j, k in enumerate(zip(st_make, st_fam)):
        assert k not in keymap, f"two streams normalize to {k}"
        keymap[k] = j
    mon_makes, mon_fams = sorted(set(st_make)), sorted(set(st_fam))

    # ---- normalize
    for df in (inv, rcl):
        df["make_n"] = df["make"].map(norm)
        df["fam_n"] = df["compname"].map(family)
        df["ck"] = df["campno"].map(camp_key)
    inv["action"] = inv["action"].str.strip()
    inv["odate_d"], inv["odate_m"] = month_of(inv["odate"])
    rcl["rcdate_d"], rcl["rcdate_m"] = month_of(rcl["rcdate"])

    # ---- zero-row listing (all rows with the right field count, per file)
    zero_rows = []
    per_file = {"FLAT_INV": inv, "FLAT_RCL_PRE_2010": rcl_all[rcl_all["src"] == "PRE"],
                "FLAT_RCL_POST_2010": rcl_all[rcl_all["src"] == "POST"],
                "RCL_combined_dedup": rcl}
    for fname, df in per_file.items():
        mk = set(df["make"].map(norm)) if "make_n" not in df else set(df["make_n"])
        fm = set(df["compname"].map(family)) if "fam_n" not in df else set(df["fam_n"])
        pairs = (set(zip(df["make"].map(norm), df["compname"].map(family)))
                 if "make_n" not in df else set(zip(df["make_n"], df["fam_n"])))
        for x in mon_makes:
            if x not in mk:
                zero_rows.append({"file": fname, "level": "make", "make": x, "family": ""})
        for x in mon_fams:
            if x not in fm:
                zero_rows.append({"file": fname, "level": "family", "make": "", "family": x})
        for j in range(N_STREAMS):
            if (st_make[j], st_fam[j]) not in pairs:
                zero_rows.append({"file": fname, "level": "stream", "make": st_make[j],
                                  "family": st_fam[j]})
    zero_df = pd.DataFrame(zero_rows, columns=["file", "level", "make", "family"])

    # ---- CAMPNO format reconciliation (descriptive)
    rcl_keys = set(rcl["ck"]) - {""}
    inv_c = inv["campno"].str.strip()
    six = inv_c.str.len() == 6
    audit["campno_reconciliation"] = {
        "inv_rows_with_6char_campno": int(six.sum()),
        "inv_actions_with_6char_campno": int(inv.loc[six, "action"].nunique()),
        "distinct_6char_campno": int(inv_c[six].nunique()),
        "distinct_6char_matching_rcl_after_000_padding": int(
            sum((c + "000") in rcl_keys for c in inv_c[six].unique())),
        "distinct_6char_matching_rcl_literal_first9": int(
            sum(c[:9] in rcl_keys for c in inv_c[six].unique())),
        "distinct_9char_campno": int(inv_c[inv_c.str.len() == 9].nunique()),
        "distinct_9char_matching_rcl": int(
            sum(c[:9] in rcl_keys for c in inv_c[inv_c.str.len() == 9].unique())),
    }

    # ---- drops (blank or unparseable date, make, family)
    def drops(df, dcol):
        bd, bm, bf = df[dcol].isna(), df["make_n"].eq(""), df["fam_n"].eq("")
        anyb = bd | bm | bf
        return anyb, {"blank_or_unparseable_date": int(bd.sum()), "blank_make": int(bm.sum()),
                      "blank_family": int(bf.sum()), "rows_dropped_any": int(anyb.sum()),
                      "rows_retained": int((~anyb).sum())}
    inv_bad, inv_drop = drops(inv, "odate_d")
    rcl_bad, rcl_drop = drops(rcl, "rcdate_d")
    audit["row_drops"] = {"investigation": inv_drop, "recall": rcl_drop}

    # ---- post-recall exclusion (action level, any recall record, strict by day)
    camp_min_rc = rcl.loc[rcl["rcdate_d"].notna() & rcl["ck"].ne("")].groupby("ck")["rcdate_d"].min()
    act_odate = inv.loc[inv["odate_d"].notna()].groupby("action")["odate_d"].min()
    act_ck = inv.loc[inv["ck"].ne("")].groupby("action")["ck"].agg(lambda s: sorted(set(s)))
    post_recall = {}
    for a, od in act_odate.items():
        flag = False
        for c in act_ck.get(a, []):
            r = camp_min_rc.get(c)
            if r is not None and r < od:
                flag = True
                break
        post_recall[a] = flag

    # ---- investigation events: (action, make, family), min ODATE
    iv = inv[~inv_bad].copy()
    g = iv.groupby(["action", "make_n", "fam_n"], sort=True)
    ie = g["odate_d"].min().reset_index().rename(columns={"odate_d": "date"})
    ie["campkeys"] = g["ck"].agg(lambda s: "|".join(sorted(set(s) - {""}))).values
    ie["post_recall_action"] = ie["action"].map(post_recall).fillna(False).astype(bool)
    ie["prefix"] = ie["action"].str[:2]
    ie["etype"] = "investigation"
    ie["primary"] = ~ie["post_recall_action"]
    ie["event_id"] = "INV:" + ie["action"]

    # ---- recall events: (CAMPNO, make, family), min RCDATE; primary from primary rows only
    rv = rcl[~rcl_bad].copy()
    infl = rv["influenced_by"].str.strip().str.upper()
    typ = rv["rcltypecd"].str.strip().str.upper()
    fmv = rv["fmvss"].str.strip()
    rv["cat"] = np.where(typ.ne("V"), "non_vehicle",
                         np.where(fmv.ne(""), "compliance_vehicle",
                                  np.where(infl.isin(["MFR", "ODI"]), "primary_vehicle_defect",
                                           "vehicle_defect_other_initiator")))
    audit["row_drops"]["recall"]["rows_blank_campno_dropped"] = int(rv["ck"].eq("").sum())
    rv = rv[rv["ck"].ne("")]
    g = rv.groupby(["ck", "make_n", "fam_n", "cat"], sort=True)
    re_ = g["rcdate_d"].min().reset_index().rename(columns={"rcdate_d": "date"})
    re_["campkeys"] = re_["ck"]
    re_["etype"] = "recall"
    re_["primary"] = re_["cat"].eq("primary_vehicle_defect")
    re_["event_id"] = "RCL:" + re_["ck"]

    for df in (ie, re_):
        df["month"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
        df["stream_idx"] = [keymap.get(k, -1) for k in zip(df["make_n"], df["fam_n"])]
        df["in_window"] = df["month"].between(EV_FIRST, EV_LAST)
        df["stream"] = [names[j] if j >= 0 else "" for j in df["stream_idx"]]

    cols = ["etype", "event_id", "make_n", "fam_n", "stream", "stream_idx", "date", "month",
            "in_window", "primary", "campkeys"]
    ie_s = ie[ie["stream_idx"] >= 0]
    re_s = re_[re_["stream_idx"] >= 0]
    ie_s[cols + ["prefix", "post_recall_action"]].assign(month=lambda d: d["month"].map(p_to_str)) \
        .to_csv(os.path.join(OUT, "events_investigation_streams.csv"), index=False)
    re_s[cols + ["cat"]].assign(month=lambda d: d["month"].map(p_to_str)) \
        .to_csv(os.path.join(OUT, "events_recall_streams.csv"), index=False)

    prim = pd.concat([ie_s.loc[ie_s["primary"] & ie_s["in_window"], cols],
                      re_s.loc[re_s["primary"] & re_s["in_window"], cols]], ignore_index=True)
    n_streams_ev = int(prim["stream_idx"].nunique())
    n_events = int(len(prim))
    passed = (n_streams_ev >= GATE_MIN_STREAMS) and (n_events >= GATE_MIN_EVENTS)

    # descriptive counts (stream-matched, in window)
    w_ie, w_re = ie_s[ie_s["in_window"]], re_s[re_s["in_window"]]
    desc = {
        "investigation_events_all": int(len(w_ie)),
        "investigation_events_primary": int(w_ie["primary"].sum()),
        "investigation_events_excluded_post_recall": int(w_ie["post_recall_action"].sum()),
        "recall_events_by_category": {k: int(v) for k, v in w_re["cat"].value_counts().items()},
        "streams_with_primary_investigation_event": int(w_ie.loc[w_ie["primary"], "stream_idx"].nunique()),
        "streams_with_primary_recall_event": int(w_re.loc[w_re["primary"], "stream_idx"].nunique()),
        "all_files_investigation_events_any_make": int(len(ie)),
        "all_files_recall_events_any_make": int(len(re_)),
    }
    pref = (w_ie.groupby(["prefix", "primary"]).agg(events=("event_id", "size"),
                                                     actions=("event_id", "nunique"))
            .reset_index())
    pref_all = ie.groupby("prefix")["action"].nunique().rename("actions_all_files").reset_index()
    pref = pref.merge(pref_all, on="prefix", how="outer")
    pref["definition_status"] = "not officially defined (no claims.csv entry)"
    pref.to_csv(os.path.join(OUT, "action_prefixes.csv"), index=False)

    gate = {
        "evaluated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "rule": "(i) >= 107 of 214 streams with >= 1 combined primary event in 2005-01..2025-06 and "
                "(ii) >= 200 combined primary events in that period across the 214 streams",
        "streams_with_primary_event": n_streams_ev,
        "primary_events": n_events,
        "primary_investigation_events": int((prim["etype"] == "investigation").sum()),
        "primary_recall_events": int((prim["etype"] == "recall").sum()),
        "condition_i_pass": n_streams_ev >= GATE_MIN_STREAMS,
        "condition_ii_pass": n_events >= GATE_MIN_EVENTS,
        "gate_passed": bool(passed),
        "descriptive": desc,
        "zero_row_counts": {f: {lvl: int(((zero_df["file"] == f) & (zero_df["level"] == lvl)).sum())
                                for lvl in ("make", "family", "stream")} for f in per_file},
    }
    zero_df.to_csv(os.path.join(OUT, "gate_zero_rows.csv"), index=False)
    write_json(os.path.join(OUT, "gate.json"), gate)
    log(f"GATE written: streams {n_streams_ev}, events {n_events}, passed {passed}")
    audit["gate"] = gate
    return gate, prim, names


# --------------------------------------------------------------------------- Section 4 helpers
def wsum(X, lo, hi, P):
    """S[..., p] = sum of X[..., q] for q in [p+lo, p+hi] clipped to [0, L-1], p = 0..P-1."""
    L = X.shape[-1]
    c = np.concatenate([np.zeros(X.shape[:-1] + (1,)), np.cumsum(X, axis=-1)], axis=-1)
    p = np.arange(P)
    a = np.clip(p + lo, 0, L)
    b = np.clip(p + hi + 1, 0, L)
    return c[..., b] - c[..., a]


def alarm_starts(R):
    """Alarm-episode starts: alarm with no alarm in the previous 12 months (gap <= 12 joins)."""
    prev = wsum(R, -EPI_GAP, -1, R.shape[-1])
    return ((R > 0) & (prev == 0)).astype(float)


def event_episodes(ev):
    """ev: DataFrame of one stream's events (month, campkeys). Union-find by CAMPNO or gap <= 12."""
    ev = ev.sort_values("month").reset_index(drop=True)
    n = len(ev)
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    m = ev["month"].to_numpy()
    for i in range(1, n):
        if m[i] - m[i - 1] <= EPI_GAP:
            union(i, i - 1)
    first = {}
    for i, ck in enumerate(ev["campkeys"]):
        for c in [x for x in str(ck).split("|") if x]:
            if c in first:
                union(i, first[c])
            else:
                first[c] = i
    roots = np.array([find(i) for i in range(n)])
    ev["episode"] = roots
    epi = ev.groupby("episode").agg(month=("month", "min"), n_events=("event_id", "size"),
                                    events=("event_id", lambda s: ";".join(s))).reset_index(drop=True)
    return epi


def stream_measures(A, E):
    """A: (..., NM) alarm units on monitored months; E: (NE,) event units on event months.
    Returns dict of hits/units per measure, same-month counts, with leading dims of A."""
    Ef = np.asarray(E, float)
    Fnext = (wsum(Ef, 1, WIN, NM) > 0).astype(float)          # event in [m+1, m+24]
    Eprev = (wsum(Ef, -WIN, -1, NM) > 0).astype(float)        # event in [m-24, m-1]
    Esame = (Ef[:NM] > 0).astype(float)
    Apad = np.concatenate([A, np.zeros(A.shape[:-1] + (NE - NM,))], axis=-1)
    Apre = (wsum(Apad, -WIN, -1, NE) > 0).astype(float)       # alarm in [e-24, e-1]
    Ew = np.zeros(NE)
    Ew[PRE_LO:PRE_HI + 1] = Ef[PRE_LO:PRE_HI + 1]
    return {
        "followed": ((A * Fnext).sum(-1), A.sum(-1)),
        "preceded": ((Apre * Ew).sum(-1), np.broadcast_to(Ew.sum(), A.shape[:-1]).astype(float)),
        "reverse_preceded_by_event": ((A * Eprev).sum(-1), A.sum(-1)),
        "same_month_alarm_side": (A * Esame).sum(-1),
        "same_month_event_side": ((Apad > 0) * Ew).sum(-1),
    }


def lead_times(A, E):
    out = []
    a_idx = np.flatnonzero(A > 0)
    for e in np.flatnonzero(E > 0):
        if not (PRE_LO <= e <= PRE_HI):
            continue
        cand = a_idx[(a_idx >= e - WIN) & (a_idx <= e - 1)]
        if len(cand):
            out += [int(e - cand.min())] * int(E[e])
    return out


def pos_summary(obs, dist):
    return {"mean": float(np.mean(dist)), "q025": float(np.quantile(dist, 0.025)),
            "q50": float(np.quantile(dist, 0.5)), "q975": float(np.quantile(dist, 0.975)),
            "share_draws_below_obs": float(np.mean(dist < obs)),
            "share_draws_at_or_below_obs": float(np.mean(dist <= obs)),
            "obs_above_q975": bool(obs > np.quantile(dist, 0.975))}


# --------------------------------------------------------------------------- Section 4
def section4(audit, prim, names):
    log("Section 4 starts (gate passed)")
    J = len(names)
    sidx = {n: j for j, n in enumerate(names)}
    al = pd.read_csv(os.path.join(W10, "sweep_alarm_months.csv"))
    al = al[al["operating_point"] == "cal120"].copy()
    assert set(al["stream"]) <= set(names)
    al["m"] = al["month"].map(str_to_p) - MON_FIRST
    mk = pd.read_csv(os.path.join(W10, "sweep_monitored_masks.csv"))
    mk["m"] = mk["month"].map(str_to_p) - MON_FIRST
    assert mk["m"].min() == 0 and mk["m"].max() == NM - 1
    masks = {}
    for inp in INPUTS:
        for arm in ARMS:
            col = f"monitored_{inp}_{arm}"
            M = np.zeros((J, NM), bool)
            M[mk["stream"].map(sidx).to_numpy(), mk["m"].to_numpy()] = mk[col].astype(str).eq("True").to_numpy()
            masks[(inp, arm)] = M
    cal = pd.read_csv(os.path.join(W10, "calibration_thresholds.csv"))
    cal = cal[(cal["operating_point"] == "cal120") & (cal["tercile"] == "all")]
    cal_status = {(r.input, r.chart, r.arm): (r.status, r.achieved_rate) for r in cal.itertuples()}

    # raw alarm series per chart-arm
    RAWA = {}
    for (inp, ch, arm), d in al.groupby(["input", "chart", "arm"]):
        R = np.zeros((J, NM))
        R[d["stream"].map(sidx).to_numpy(), d["m"].to_numpy()] = 1.0
        RAWA[(inp, ch, arm)] = R
    for inp in INPUTS:
        for ch in CHARTS:
            for arm in ARMS:
                R = RAWA.setdefault((inp, ch, arm), np.zeros((J, NM)))
                assert not (R.astype(bool) & ~masks[(inp, arm)]).any(), "alarm in unmonitored month"

    # event units per event set and unit type
    prim = prim.copy()
    prim["m"] = prim["month"] - EV_FIRST
    ev_sets = {"combined": prim, "investigation": prim[prim["etype"] == "investigation"],
               "recall": prim[prim["etype"] == "recall"]}
    EVU, epi_rows = {}, []
    for es, df in ev_sets.items():
        Ee, Er = np.zeros((J, NE)), np.zeros((J, NE))
        for j, d in df.groupby("stream_idx"):
            np.add.at(Er[j], d["m"].to_numpy(), 1.0)
            epi = event_episodes(d.assign(month=d["m"]))
            np.add.at(Ee[j], epi["month"].to_numpy(), 1.0)
            for r in epi.itertuples():
                epi_rows.append({"event_set": es, "stream": names[j], "month": p_to_str(r.month + EV_FIRST),
                                 "n_events": r.n_events, "events": r.events})
        assert Ee.max() <= 1
        EVU[(es, "episode")], EVU[(es, "raw")] = Ee, Er
    pd.DataFrame(epi_rows).to_csv(os.path.join(OUT, "event_episodes.csv"), index=False)

    # alarm units
    ALU, aepi_rows = {}, []
    for key, R in RAWA.items():
        S = alarm_starts(R)
        ALU[key + ("episode",)], ALU[key + ("raw",)] = S, R
        js, ms = np.nonzero(S)
        for j, m in zip(js, ms):
            aepi_rows.append({"input": key[0], "chart": key[1], "arm": key[2], "stream": names[j],
                              "month": p_to_str(m + MON_FIRST)})
    pd.DataFrame(aepi_rows).to_csv(os.path.join(OUT, "alarm_episodes_cal120.csv"), index=False)

    # random numbers (common across cells)
    rng_b = np.random.default_rng(SEED_BENCH)
    U_shift = rng_b.random((N_BENCH, J))
    K_other = (np.arange(J)[None, :] + 1 + rng_b.integers(0, J - 1, size=(N_BENCH, J))) % J
    assert not (K_other == np.arange(J)[None, :]).any()
    rng_s = np.random.default_rng(SEED_BOOT)
    W = np.stack([np.bincount(rng_s.integers(0, J, J), minlength=J) for _ in range(B_BOOT)]).astype(float)

    # base rates
    base_rows = []
    for inp in INPUTS:
        for arm in ARMS:
            M = masks[(inp, arm)]
            for (es, ut), E in EVU.items():
                Fn = (wsum(E, 1, WIN, NM) > 0)
                base_rows.append({"input": inp, "arm": arm, "event_set": es, "unit": ut,
                                  "monitored_stream_months": int(M.sum()),
                                  "months_with_event_next24": int((Fn & M).sum()),
                                  "base_rate": float((Fn & M).sum() / M.sum())})
    pd.DataFrame(base_rows).to_csv(os.path.join(OUT, "base_rates.csv"), index=False)

    meas_rows, bench_store, lead_rows, excess_boot = [], [], [], {}
    count_rows = []
    for inp in INPUTS:
        for ch in CHARTS:
            for arm in ARMS:
                st, ach = cal_status[(inp, ch, arm)]
                R = RAWA[(inp, ch, arm)]
                M = masks[(inp, arm)]
                S_obs = ALU[(inp, ch, arm, "episode")]
                count_rows.append({"input": inp, "chart": ch, "arm": arm, "calibration_status": st,
                                   "achieved_calibration_rate": ach, "raw_alarms": int(R.sum()),
                                   "alarm_episodes": int(S_obs.sum()),
                                   "streams_with_alarm": int((R.sum(1) > 0).sum())})
                if st not in ("ok", "discrete_limited"):
                    for es in ev_sets:
                        for ut in ("episode", "raw"):
                            meas_rows.append({"input": inp, "chart": ch, "arm": arm, "event_set": es,
                                              "unit": ut, "status": "unavailable (not calibratable)"})
                    continue
                # primary benchmark: circular shift of raw alarms within monitored months,
                # computed stream by stream; per-stream numerators/denominators stored per draw
                combos = [(ut, es) for ut in ("episode", "raw") for es in ev_sets]
                HB = {(c, mm): np.zeros((N_BENCH, J)) for c in combos for mm in MEASURES}
                UB = {(c, mm): np.zeros((N_BENCH, J)) for c in combos for mm in MEASURES}
                for j in range(J):
                    idx = np.flatnonzero(M[j])
                    n = len(idx)
                    pos = np.flatnonzero(R[j, idx] > 0)
                    Rsh = np.zeros((N_BENCH, NM))
                    if n > 0 and len(pos) > 0:
                        sh = np.floor(U_shift[:, j] * n).astype(int)
                        newpos = (pos[None, :] + sh[:, None]) % n
                        rows = np.repeat(np.arange(N_BENCH), len(pos))
                        Rsh[rows, idx[newpos.ravel()]] = 1.0
                    Ssh = alarm_starts(Rsh)
                    for (ut, es) in combos:
                        b = stream_measures(Ssh if ut == "episode" else Rsh, EVU[(es, ut)][j])
                        for mm in MEASURES:
                            HB[((ut, es), mm)][:, j], UB[((ut, es), mm)][:, j] = b[mm]
                for ut in ("episode", "raw"):
                    A_obs = S_obs if ut == "episode" else R
                    for es in ev_sets:
                        E = EVU[(es, ut)]
                        H_obs = {mm: np.zeros(J) for mm in MEASURES}
                        U_obs = {mm: np.zeros(J) for mm in MEASURES}
                        H_b1 = {mm: HB[((ut, es), mm)] for mm in MEASURES}
                        U_b1 = {mm: UB[((ut, es), mm)] for mm in MEASURES}
                        same_a = same_e = 0.0
                        leads = []
                        for j in range(J):
                            o = stream_measures(A_obs[j], E[j])
                            for mm in MEASURES:
                                H_obs[mm][j], U_obs[mm][j] = o[mm]
                            same_a += o["same_month_alarm_side"]
                            same_e += o["same_month_event_side"]
                            lt = lead_times(A_obs[j], E[j])
                            leads += lt
                            for x in lt:
                                lead_rows.append({"input": inp, "chart": ch, "arm": arm, "event_set": es,
                                                  "unit": ut, "stream": names[j], "lead_months": x})
                        # secondary benchmark: alarms of j with events of a random other stream k
                        Fn = (wsum(E, 1, WIN, NM) > 0).astype(float)
                        Ep = (wsum(E, -WIN, -1, NM) > 0).astype(float)
                        Apad = np.concatenate([A_obs, np.zeros((J, NE - NM))], axis=1)
                        Apre = (wsum(Apad, -WIN, -1, NE) > 0).astype(float)
                        Ew = np.zeros_like(E)
                        Ew[:, PRE_LO:PRE_HI + 1] = E[:, PRE_LO:PRE_HI + 1]
                        sec_H = {"followed": A_obs @ Fn.T, "preceded": Apre @ Ew.T,
                                 "reverse_preceded_by_event": A_obs @ Ep.T}
                        sec_U = {"followed": np.repeat(A_obs.sum(1)[:, None], J, 1),
                                 "preceded": np.repeat(Ew.sum(1)[None, :], J, 0),
                                 "reverse_preceded_by_event": np.repeat(A_obs.sum(1)[:, None], J, 1)}
                        jj = np.broadcast_to(np.arange(J)[None, :], K_other.shape)
                        n_alarm_units = float(A_obs.sum())
                        n_event_units = float(E.sum())
                        for mm in MEASURES:
                            h, u = H_obs[mm], U_obs[mm]
                            pooled = h.sum() / u.sum() if u.sum() > 0 else np.nan
                            contrib = u > 0
                            savg = float(np.mean(h[contrib] / u[contrib])) if contrib.any() else np.nan
                            eligible = (n_alarm_units >= MIN_CELL and n_event_units >= MIN_CELL
                                        and u.sum() >= MIN_CELL)
                            b1 = H_b1[mm].sum(1) / np.where(U_b1[mm].sum(1) > 0, U_b1[mm].sum(1), np.nan)
                            h2 = sec_H[mm][jj, K_other]
                            u2 = sec_U[mm][jj, K_other]
                            b2 = h2.sum(1) / np.where(u2.sum(1) > 0, u2.sum(1), np.nan)
                            # stream bootstrap
                            WH, WU = W @ h, W @ u
                            with np.errstate(invalid="ignore", divide="ignore"):
                                pooled_b = WH / WU
                                r = np.where(contrib, h / np.where(u > 0, u, 1), 0.0)
                                savg_b = (W @ (r * contrib)) / (W @ contrib.astype(float))
                                bm_b = np.nanmean((W @ H_b1[mm].T) / (W @ U_b1[mm].T), axis=1)
                            exc_b = pooled_b - bm_b
                            excess = pooled - np.nanmean(b1)
                            excess_boot[(inp, ch, arm, es, ut, mm)] = exc_b
                            row = {"input": inp, "chart": ch, "arm": arm, "event_set": es, "unit": ut,
                                   "measure": mm, "status": "ok" if eligible else "counts only (<30)",
                                   "calibration_status": st, "achieved_calibration_rate": ach,
                                   "primary_cell": (inp, ch, arm) in PRIMARY_CELLS and es == "combined"
                                   and ut == "episode",
                                   "alarm_units": n_alarm_units, "event_units": n_event_units,
                                   "hits": float(h.sum()), "denominator": float(u.sum()),
                                   "streams_contributing": int(contrib.sum())}
                            if mm == "followed":
                                row["same_month_pairs"] = float(same_a)
                            elif mm == "preceded":
                                row["same_month_pairs"] = float(same_e)
                            if eligible:
                                p1, p2 = pos_summary(pooled, b1[~np.isnan(b1)]), pos_summary(pooled, b2[~np.isnan(b2)])
                                row.update({
                                    "pooled_share": pooled, "pooled_ci_lo": float(np.nanquantile(pooled_b, 0.025)),
                                    "pooled_ci_hi": float(np.nanquantile(pooled_b, 0.975)),
                                    "stream_avg_share": savg, "stream_avg_ci_lo": float(np.nanquantile(savg_b, 0.025)),
                                    "stream_avg_ci_hi": float(np.nanquantile(savg_b, 0.975)),
                                    **{f"bench1_{k}": v for k, v in p1.items()},
                                    **{f"bench2_{k}": v for k, v in p2.items()},
                                    "excess_over_bench1": excess,
                                    "excess_ci_lo": float(np.nanquantile(exc_b, 0.025)),
                                    "excess_ci_hi": float(np.nanquantile(exc_b, 0.975)),
                                    # claim rule (Sections 5, 10.2) covers followed and preceded only
                                    "agreement_above_chance_benchmark": (bool(p1["obs_above_q975"])
                                                                         if mm in CLAIM_MEASURES else None),
                                })
                            if mm == "preceded":
                                lt = np.array(leads)
                                row.update({"lead_n": int(len(lt))})
                                if len(lt):
                                    row.update({"lead_mean": float(lt.mean()), "lead_median": float(np.median(lt)),
                                                "lead_q25": float(np.quantile(lt, 0.25)),
                                                "lead_q75": float(np.quantile(lt, 0.75)),
                                                "lead_min": int(lt.min()), "lead_max": int(lt.max())})
                            meas_rows.append(row)
                            for bname, dist in (("primary_circular_shift", b1), ("secondary_cross_stream", b2)):
                                bench_store.append(pd.DataFrame({
                                    "input": inp, "chart": ch, "arm": arm, "event_set": es, "unit": ut,
                                    "measure": mm, "benchmark": bname, "draw": np.arange(N_BENCH),
                                    "pooled_share": dist}))
                log(f"  cell {inp} {ch} {arm} done")

    meas = pd.DataFrame(meas_rows)
    meas.to_csv(os.path.join(OUT, "measures.csv"), index=False)
    pd.DataFrame(count_rows).to_csv(os.path.join(OUT, "alarm_counts.csv"), index=False)
    pd.DataFrame(lead_rows).to_csv(os.path.join(OUT, "lead_times.csv"), index=False)
    pd.concat(bench_store, ignore_index=True).to_parquet(
        os.path.join(OUT, "benchmark_distributions.parquet"), index=False)

    # arm comparisons by excess over the primary benchmark
    comp_rows = []
    elig = {(r.input, r.chart, r.arm, r.event_set, r.unit, r.measure): r.status == "ok"
            for r in meas.dropna(subset=["measure"]).itertuples()}
    exc_pt = {(r.input, r.chart, r.arm, r.event_set, r.unit, r.measure): r.excess_over_bench1
              for r in meas.dropna(subset=["measure"]).itertuples() if r.status == "ok"}
    for inp in INPUTS:
        for ch in CHARTS:
            for es in ev_sets:
                for ut in ("episode", "raw"):
                    for mm in MEASURES:
                        for x, y in ARM_PAIRS:
                            kx, ky = (inp, ch, x, es, ut, mm), (inp, ch, y, es, ut, mm)
                            row = {"input": inp, "chart": ch, "event_set": es, "unit": ut, "measure": mm,
                                   "arm_x": x, "arm_y": y,
                                   "primary_chart": (inp, ch) in [(c[0], c[1]) for c in PRIMARY_CELLS]
                                   and es == "combined" and ut == "episode"}
                            if not (elig.get(kx) and elig.get(ky)):
                                row["status"] = "not evaluable (cell unavailable or <30)"
                            else:
                                d = excess_boot[kx] - excess_boot[ky]
                                lo, hi = float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))
                                row.update({"status": "ok", "excess_x": exc_pt[kx], "excess_y": exc_pt[ky],
                                            "diff_excess": exc_pt[kx] - exc_pt[ky], "ci_lo": lo, "ci_hi": hi,
                                            "difference_stated": (bool(lo > 0 or hi < 0)
                                                                  if mm in CLAIM_MEASURES else None),
                                            "identical_series": bool(np.array_equal(RAWA[(inp, ch, x)],
                                                                                    RAWA[(inp, ch, y)]))})
                            comp_rows.append(row)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(os.path.join(OUT, "arm_comparisons.csv"), index=False)

    # primary summary into the audit
    prim_out = {}
    for (inp, ch, arm) in PRIMARY_CELLS:
        sub = meas[(meas["input"] == inp) & (meas["chart"] == ch) & (meas["arm"] == arm)
                   & (meas["event_set"] == "combined") & (meas["unit"] == "episode")]
        prim_out[f"{arm}_{ch}_{inp}"] = json.loads(sub.to_json(orient="records"))
    audit["primary_cells"] = prim_out
    audit["primary_arm_comparisons"] = json.loads(comp[comp["primary_chart"]].to_json(orient="records"))
    audit["base_rates_combined_episode"] = [r for r in base_rows if r["event_set"] == "combined"
                                            and r["unit"] == "episode"]
    audit["alarm_counts"] = count_rows
    audit["identity_note"] = ("Arm N on R2 z(0) has the same alarm series as arm A on R2 z(0) "
                              "(W10 identity z_A(h) = z_N(h)); checked: "
                              f"{bool(np.array_equal(RAWA[('z0', 'R2', 'N')], RAWA[('z0', 'R2', 'A')]))}")
    log("Section 4 done")


IMPLEMENTATION_CHOICES = [
    "CAMPNO links: the INV CAMPNO is stripped; a 6-character INV value (the format used on most INV rows "
    "from 2015 on, e.g. '14V668') is right-padded with '000' before taking the first nine characters, "
    "because every RCL CAMPNO is 9 characters and every RCL suffix since 2003 is '000'; counts in "
    "campno_reconciliation (289 of 290 distinct 6-character values match an RCL CAMPNO after padding, 0 "
    "literally). Decided before the gate ran; no alternative was evaluated.",
    "Line reading: file read as latin-1 text, split on LF only, a trailing CR removed; a line whose tab "
    "split does not give 11 (INV) or 29 (RCL) fields is dropped and counted (the 5 empty PRE lines).",
    "Recall de-duplication on stripped RECORD_ID, first occurrence kept (PRE before POST).",
    "Normalization order: upper case, delete ASCII punctuation (Python string.punctuation), collapse "
    "white space, trim. Family: split COMPNAME on the first colon, then normalize the part before it. "
    "The same normalization is applied to the W10 stream names (MAKE|FAMILY, split on '|').",
    "Stream identity taken from the W10 sweep_monitored_masks.csv names (built by 19_monitoring.py with the "
    "05_case_studies.py rules and first-row values); 214 asserted, one '|' each, no collision after "
    "normalization. The three case studies are in separate W10 files and are not used.",
    "Zero-row listing per file (FLAT_INV, FLAT_RCL_PRE_2010, FLAT_RCL_POST_2010, and the de-duplicated "
    "recall union) over all rows with the right field count, at make, family and make x family level.",
    "Dropped rows: blank or unparseable date (ODATE for INV, RCDATE for RCL, format YYYYMMDD), blank "
    "normalized make or blank normalized family; counted per condition and in total.",
    "Post-recall exclusion at action level: action ODATE = minimum valid ODATE over all its rows; the action "
    "is excluded if any CAMPNO on any of its rows links to any recall record (whole recall file, not only "
    "the primary set) whose campaign minimum RCDATE is strictly earlier, compared by day.",
    "claims.csv does not exist (only results/extended/refs/claims_candidates_*.csv), so action-number prefixes "
    "(first two characters) are tabulated as not officially defined.",
    "Recall categories at row level: RCLTYPECD != V -> non_vehicle; V with FMVSS non-blank -> "
    "compliance_vehicle; V, FMVSS blank, INFLUENCED_BY in {MFR, ODI} -> primary; V, FMVSS blank, other "
    "initiator (OVSC or blank) -> vehicle_defect_other_initiator. A recall event is (CAMPNO key, make, "
    "family, category), dated at the minimum RCDATE of its rows; primary events come from primary rows.",
    "Events are restricted to 2005-01..2025-06 (by their dated month) before episodes are formed; earlier "
    "events cannot chain into an episode.",
    "Event episodes: single linkage within a stream; two events are linked if their months differ by at most "
    "12 or they share a CAMPNO key (investigation events carry the CAMPNO keys of their own rows). Dated at "
    "the earliest event. Alarm episodes: consecutive alarm months differing by at most 12 join.",
    "Base rate: share of monitored stream-months m (mask of the arm and input) with an event episode in "
    "[m+1, m+24].",
    "Alarms: W10 sweep_alarm_months.csv rows with operating_point == cal120 (simulation calibration; arm U "
    "at its calibrated shift); masks: monitored_<input>_<arm> of sweep_monitored_masks.csv.",
    "Primary benchmark: per stream, the raw alarm series restricted to its monitored months is shifted "
    "circularly by floor(u * n_j), u uniform, n_j monitored months; episodes re-formed from the shifted "
    "alarms. Secondary: for each stream an independent uniform draw of another stream k != j "
    "(k = (j + 1 + randint(0, 213)) mod 214), whose event units are paired with j's observed alarm units. "
    "One generator (seed 20261138): 1000 x 214 uniforms for the shifts, then 1000 x 214 integers; the same "
    "draws are used for every cell (common random numbers).",
    "Benchmark position: share of draws below (and at or below) the observed pooled share; 97.5th "
    "percentile by numpy linear quantile; 'above' is strict (>).",
    "Bootstrap: 2000 resamples of the 214 streams with replacement (seed 20261137), the same resamples for "
    "every cell; 95 percent percentile intervals. Stream-averaged share = mean of per-stream shares over "
    "streams with a non-zero denominator. Excess interval: per resample, pooled observed share minus the "
    "mean over the 1000 primary draws of the pooled benchmark share on the same resampled streams. Arm "
    "differences in excess use the paired resamples; stated only if the interval excludes zero.",
    "Fewer-than-30 rule per cell and measure: counts only if total alarm units < 30, total event units "
    "(2005-01..2025-06) < 30, or the measure's own denominator < 30.",
    "Lead time: one value per linked event episode (event episode in 2007-01..2023-07 with an alarm episode "
    "in [e-24, e-1]), e minus the earliest such alarm-episode month; summarized pooled (n, mean, median, "
    "quartiles, min, max).",
    "Same-month pairs: alarm units with an event unit in the same month (alarm side), and windowed event "
    "units with an alarm unit in the same month (event side); reported as separate counts, not in shares.",
    "Supplement: the same measures for primary investigation events only and primary recall events only, "
    "and for raw alarms and raw events (unit = 'raw'), for all 32 chart-arms; arm pairs N-A, N-E, A-E, "
    "N-U, A-U, E-U.",
]


def main():
    os.makedirs(OUT, exist_ok=True)
    audit = {"script": "analysis/25_linkage.py",
             "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    audit["prereg_W11b"] = require_frozen("W11b_linkage.md")
    audit["prereg_W10"] = require_frozen("W10_detection.md")
    audit["implementation_choices"] = IMPLEMENTATION_CHOICES
    gate, prim, names = load_and_gate(audit)
    audit_path = os.path.join(OUT, "w11b_audit.json")
    if not gate["gate_passed"]:
        audit["section4"] = ("not computed: gate failed; fallback of P5 applies (no linkage to reference "
                             "events was made)")
        audit["log"] = LOG_LINES
        write_json(audit_path, audit)
        log("gate failed; stopping without Section 4")
        return
    write_json(audit_path, audit)       # gate outcome on disk before Section 4
    section4(audit, prim, names)
    audit["run_seconds"] = time.time() - T_START
    audit["log"] = LOG_LINES
    write_json(audit_path, audit)
    with open(os.path.join(OUT, "w11b_run.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
