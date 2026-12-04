"""Parse and collapse any snapshot (W3 Section 11 item 2, W11a Section 12 item 2).

Reimplements the parse and collapse of 01_build_complaints.py (which has them inline in main())
with identical rules, plus extra fields. `parity_check` compares a rebuilt S2 table with
Data/processed/complaints_nowcast.parquet column by column; callers stop on any difference.
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CONSUMER_CHANNELS, D_CAP, month_index  # noqa: E402

NFIELDS = 51
POS = {"cmplid": 0, "odino": 1, "maketxt": 3, "modeltxt": 4, "yeartxt": 5, "crash": 6,
       "faildate": 7, "fire": 8, "injured": 9, "deaths": 10, "compdesc": 11, "state": 13,
       "vin": 14, "datea": 15, "ldate": 16, "miles": 17, "cdescr": 19, "cmpl_type": 20}
WS = re.compile("[ \t\r\n]+")


def _cdescr_hash(text):
    t = WS.sub(" ", text.lower()).strip()
    return hashlib.sha256(t.encode("utf-8", "replace")).hexdigest()[:20] if t else ""


def parse_rows(raw_dir, keep_cdescr=True):
    """Row-level frame for the seven COMPLAINTS_RECEIVED_*.txt files of one snapshot."""
    files = sorted(glob.glob(os.path.join(raw_dir, "COMPLAINTS_RECEIVED_*.txt")))
    if len(files) != 7:
        raise SystemExit(f"expected 7 files in {raw_dir}, found {len(files)}")
    cols = {k: [] for k in POS}
    cols["cdescr_hash"] = []
    stats = {"rows_read": 0, "rows_bad_fieldcount": 0, "per_file": []}
    for path in files:
        n_lines = n_bad = 0
        with open(path, "r", encoding="latin-1", errors="replace", newline="") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                n_lines += 1
                parts = line.split("\t")
                if len(parts) != NFIELDS:
                    n_bad += 1
                    continue
                for k, i in POS.items():
                    if k != "cdescr":
                        cols[k].append(parts[i])
                cols["cdescr_hash"].append(_cdescr_hash(parts[POS["cdescr"]]) if keep_cdescr else "")
        stats["rows_read"] += n_lines
        stats["rows_bad_fieldcount"] += n_bad
        stats["per_file"].append({"file": os.path.basename(path), "lines": n_lines,
                                  "bad_fieldcount": n_bad,
                                  "mtime": pd.Timestamp(os.path.getmtime(path), unit="s").isoformat()})
    del cols["cdescr"]
    df = pd.DataFrame({k: pd.array(v, dtype="string") for k, v in cols.items()})
    out = pd.DataFrame(index=df.index)
    out["odino"] = pd.to_numeric(df["odino"], errors="coerce").astype("Int64")
    out["ldate_dt"] = pd.to_datetime(df["ldate"], format="%Y%m%d", errors="coerce")
    out["faildate_dt"] = pd.to_datetime(df["faildate"], format="%Y%m%d", errors="coerce")
    out["datea_dt"] = pd.to_datetime(df["datea"], format="%Y%m%d", errors="coerce")
    deaths = pd.to_numeric(df["deaths"], errors="coerce").fillna(0)
    injured = pd.to_numeric(df["injured"], errors="coerce").fillna(0)
    crash = df["crash"].fillna("").str.upper().str.strip().eq("Y")
    fire = df["fire"].fillna("").str.upper().str.strip().eq("Y")
    sev = np.zeros(len(df), dtype="int8")
    sev[(crash | fire).to_numpy()] = 1
    sev[(injured > 0).to_numpy()] = 2
    sev[(deaths > 0).to_numpy()] = 3
    out["severity"] = sev
    out["crash"] = crash.to_numpy()
    out["fire"] = fire.to_numpy()
    out["injured"] = injured.astype("int32").to_numpy()
    out["deaths"] = deaths.astype("int32").to_numpy()
    out["make"] = df["maketxt"].fillna("").str.upper().str.strip()
    out["yeartxt"] = df["yeartxt"].fillna("").str.strip()
    out["cmpl_type"] = df["cmpl_type"].fillna("").str.upper().str.strip()
    comp = df["compdesc"].fillna("").str.upper().str.strip()
    out["comp_family"] = comp.str.split(":", n=1).str[0].str.strip()
    for k in ("modeltxt", "state", "vin", "miles", "cmplid"):
        out[k] = df[k].fillna("").str.strip()
    out["modeltxt"] = out["modeltxt"].str.upper()
    out["vin"] = out["vin"].str.upper()
    out["cdescr_hash"] = df["cdescr_hash"].fillna("")
    return out, stats


def collapse(rows, cutoff_p):
    """Complaint-level frame with the build's rules; extra fields take first-row values."""
    rows = rows[rows["odino"].notna()].copy()
    rows["odino"] = rows["odino"].astype("int64")
    g = rows.groupby("odino", sort=True)
    c = pd.DataFrame({
        "ldate_dt": g["ldate_dt"].min(), "faildate_dt": g["faildate_dt"].first(),
        "severity": g["severity"].max(), "n_rows": g.size().astype("int16"),
        "make": g["make"].first(), "yeartxt": g["yeartxt"].first(),
        "cmpl_type": g["cmpl_type"].first(), "comp_family": g["comp_family"].first(),
        "deaths": g["deaths"].max(), "injured": g["injured"].max(),
        "crash": g["crash"].max(), "fire": g["fire"].max(),
        "ldate_latest_dt": g["ldate_dt"].max(), "datea_first_dt": g["datea_dt"].first(),
        "modeltxt": g["modeltxt"].first(), "state": g["state"].first(), "vin": g["vin"].first(),
        "miles": g["miles"].first(), "cdescr_hash": g["cdescr_hash"].first(),
    }).reset_index()
    c["ldate_i"] = (c["ldate_dt"].dt.year * 10000 + c["ldate_dt"].dt.month * 100
                    + c["ldate_dt"].dt.day).astype("Int64")
    c["faildate_i"] = (c["faildate_dt"].dt.year * 10000 + c["faildate_dt"].dt.month * 100
                       + c["faildate_dt"].dt.day).astype("Int64")
    c["report_p"] = month_index(c["ldate_i"].astype("float64"))
    c["cohort_p"] = month_index(c["faildate_i"].astype("float64"))
    c["delay_m"] = c["report_p"] - c["cohort_p"]
    c["delay_days"] = (c["ldate_dt"] - c["faildate_dt"]).dt.days
    c["has_both_dates"] = c["ldate_dt"].notna() & c["faildate_dt"].notna()
    c["neg_delay"] = (c["delay_days"] < 0).fillna(False)
    c["consumer"] = c["cmpl_type"].isin(CONSUMER_CHANNELS)
    c["pre2003"] = (c["cohort_p"] < 2003 * 12).fillna(False)
    c["beyond_cap"] = (c["delay_m"] > D_CAP).fillna(False)
    c["valid_delay"] = c["has_both_dates"] & (~c["neg_delay"])
    c["mature"] = c["valid_delay"] & (c["cohort_p"] <= cutoff_p - D_CAP)
    c["in_triangle"] = (c["valid_delay"] & (c["delay_m"] <= D_CAP)
                        & (c["report_p"] <= cutoff_p) & (c["cohort_p"] >= 1995 * 12))
    for col in ("report_p", "cohort_p", "delay_m"):
        c[col] = c[col].astype("float32")
    c["delay_days"] = c["delay_days"].astype("float32")
    return c


def parity_check(c, parquet):
    """Compare the build's 25 columns of a rebuilt S2 table with the parquet of 01_build_complaints.py."""
    ref = pd.read_parquet(parquet)
    problems = []
    if len(ref) != len(c):
        return [f"row count {len(c)} vs {len(ref)}"]
    cc = c.set_index("odino").loc[ref["odino"]].reset_index()
    for col in ref.columns:
        a, b = ref[col], cc[col]
        if isinstance(a.dtype, pd.CategoricalDtype):
            a = a.astype(str)
            b = b.astype(str)
        eq = (a.reset_index(drop=True) == b.reset_index(drop=True)) | (a.isna().to_numpy() & b.isna().to_numpy())
        nbad = int((~eq.fillna(False)).sum())
        if nbad:
            problems.append(f"{col}: {nbad} rows differ")
    return problems
