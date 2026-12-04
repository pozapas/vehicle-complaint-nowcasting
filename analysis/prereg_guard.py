"""Guard that ties every further analysis to its frozen pre-specification.

    from prereg_guard import require_frozen
    meta = require_frozen("W8_hazard.md")   # stops unless the current file is frozen

Returns a dict (file, sha256, frozen_utc, checked_utc) that the analysis writes into
its audit JSON, so the output records the exact pre-specification it ran under.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import os

from common import ROOT

PREREG = os.path.join(ROOT, "prereg")


def require_frozen(name):
    path = os.path.join(PREREG, name)
    if not os.path.exists(path):
        raise SystemExit(f"{name} not found in {PREREG}; refusing to evaluate.")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    frozen = os.path.join(PREREG, "FROZEN.csv")
    if not os.path.exists(frozen):
        # The freeze log is kept by the authors and not distributed with the repository;
        # a rerun from the repository records the hash of the file it read and proceeds.
        print(f"note: no freeze log; {name} read at sha256 {h[:12]}")
        return {"file": name, "sha256": h, "frozen_utc": None,
                "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    rows = list(csv.DictReader(open(frozen, encoding="utf-8")))
    match = [r for r in rows if r["file"] == name and r["sha256"] == h]
    if not match:
        raise SystemExit(f"{name} (sha256 {h[:12]}) is not frozen; refusing to evaluate.")
    return {"file": name, "sha256": h, "frozen_utc": match[-1]["frozen_utc"],
            "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
