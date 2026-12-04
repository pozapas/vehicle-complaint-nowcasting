"""The numbers pipeline. Writes one LaTeX macro per reported number.

    python analysis/12_numbers.py --out <path to numbers.tex>

Every number registered here is read from a saved output under results/ or
results/extended/ at run time and written as

    \\newcommand{\\nFooBar}{0.264}

The manuscript then writes \\nFooBar{} (or \\nFooBar\\ ) instead of a typed number. Next to the
.tex file the script writes numbers_registry.csv (macro, value, formatted, source_file, field,
format, note), so a reader can trace each macro to the file and field it came from.

THE REGISTRY (REGISTRY, below) is a list of entries. An entry holds only a file, an accessor
and a format, never a value. Later analyses extend the list: append entries that point at the
new outputs (a JSON path, or a CSV row filter and column, or an aggregate over several
accessors). The script exits with status 1 and writes nothing if any source file or field is
missing, if a macro name is not letters only, or if two entries share a name.

Macro names. LaTeX control words cannot hold digits, so every name is \\n followed by letters.
Names given as snake_case keys are converted by macro_name(): tokens are joined in CamelCase;
a token of one letter and one digit becomes the letter and the digit word in lower case
(Y0 -> Yzero, h0 -> Hzero); any other digits become a capitalised number word (cov90 ->
CovNinety, 24 -> TwentyFour). Example: h0_cov90_Y0 -> \\nHzeroCovNinetyYzero.
Definitions use \\newcommand, which fails if the name already exists, so a collision with a
package macro stops the build instead of being silently ignored. The values carry no trailing
space and no \\xspace; write \\nFoo{} before a space or punctuation, or \\nFoo\\ .

Formats (spec string, then what it prints for the value v):
  int            v rounded to an integer with a thousands separator written {,}   1267531 -> 1{,}267{,}531
  fixed:k        v with k decimals                                              0.2638 -> 0.264 (k = 3)
  pct:k          100 v with k decimals, no percent sign (write "percent" after) 0.9333 -> 93.3 (k = 1)
  pctsym:k       100 v with k decimals followed by \\%                           0.9333 -> 93.3\\%
  signed:k       v with k decimals and an explicit sign (+ or minus)
  signedpct:k    100 v with k decimals and an explicit sign
Minus sign. Every format prints a negative number with a true minus sign, written
\\ensuremath{-}. In text mode that is the same glyph as $-$; unlike a bare $-$ it can also
sit inside a math-mode $...$ without breaking it. Positive numbers in the signed formats print
a plain +. Rounding is Python's format() on the stored double (round half to even on the
binary value), the same rule the earlier checks of the reported numbers used.

Header. The .tex file starts with comment lines that say the file is generated, name this
script, give the UTC time of the run, and list the SHA-256 of every input file that was read.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import AUDIT_DIR, RESULTS, RESULTS_EXT, ROOT, TAB_DIR  # noqa: E402

# ---------------------------------------------------------------- number words and macro names
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy",
         8: "eighty", 9: "ninety"}


def number_word(n: int) -> str:
    """Capitalised English words for 0..9999, no spaces (90 -> Ninety, 24 -> TwentyFour)."""
    if n < 20:
        return _ONES[n].capitalize()
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t].capitalize() + (_ONES[o].capitalize() if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h].capitalize() + "Hundred" + (number_word(r) if r else "")
    th, r = divmod(n, 1000)
    return number_word(th) + "Thousand" + (number_word(r) if r else "")


def macro_name(key: str) -> str:
    """snake_case key -> \\nCamelCase with digits spelled out (see module docstring)."""
    parts = []
    for tok in key.split("_"):
        if not tok:
            continue
        if tok.isdigit():
            parts.append(number_word(int(tok)))
            continue
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", tok)
        if m:
            letters, digits = m.groups()
            if len(letters) == 1 and len(digits) == 1:
                parts.append(letters.upper() + _ONES[int(digits)])
            else:
                parts.append(letters.capitalize() + number_word(int(digits)))
            continue
        parts.append(tok[0].upper() + tok[1:])
    return "\\n" + "".join(parts)


# ---------------------------------------------------------------- readers (record hashes)
_INPUT_HASHES: dict[str, str] = {}
_JSON: dict[str, object] = {}
_CSV: dict[str, list] = {}


class SourceError(Exception):
    pass


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open(path: str) -> str:
    if not os.path.isfile(path):
        raise SourceError("missing source file: %s" % _rel(path))
    rel = _rel(path)
    if rel not in _INPUT_HASHES:
        _INPUT_HASHES[rel] = _sha(path)
    return rel


def read_json(path: str):
    _open(path)
    if path not in _JSON:
        with open(path, encoding="utf-8") as fh:
            _JSON[path] = json.load(fh)
    return _JSON[path]


def read_csv(path: str):
    _open(path)
    if path not in _CSV:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            _CSV[path] = list(csv.DictReader(fh))
    return _CSV[path]


def _walk(obj, path: str):
    cur = obj
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        try:
            cur = cur[int(tok[1:-1])] if tok.startswith("[") else cur[tok]
        except (KeyError, IndexError, TypeError):
            raise SourceError("field %r not found (stopped at %r)" % (path, tok))
    return cur


# ---------------------------------------------------------------- accessors
def A(name):
    """A file in results/audits (AUDIT_DIR)."""
    return os.path.join(AUDIT_DIR, name)


def T(name):
    """A file in results/tables (TAB_DIR)."""
    return os.path.join(TAB_DIR, name)


def R1(name):
    """A file in results/extended (RESULTS_EXT)."""
    return os.path.join(RESULTS_EXT, name)


class JSONField:
    """A numeric leaf of a JSON file, addressed by a dotted path with [i] list indices."""

    def __init__(self, path, field):
        self.path, self.field = path, field

    def read(self):
        v = _walk(read_json(self.path), self.field)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SourceError("field %r of %s is not numeric: %r" % (self.field, _rel(self.path), v))
        return float(v) if isinstance(v, float) else v

    def files(self):
        return [_rel(self.path)]

    def describe(self):
        return self.field

    def note(self):
        return ""


class JSONValueWithSupport(JSONField):
    """key.value of a {"value": ..., "supports": ...} file such as untraced_numbers.json. The
    note is the file's own 'supports' text, read at run time."""

    def __init__(self, path, key):
        super().__init__(path, key + ".value")
        self.key = key

    def note(self):
        try:
            return str(_walk(read_json(self.path), self.key + ".supports"))
        except SourceError:
            return ""


class CSVCell:
    """One cell of a CSV: the single row whose columns equal the filter, column col."""

    def __init__(self, path, filt, col):
        self.path, self.filt, self.col = path, filt, col

    def read(self):
        rows = [r for r in read_csv(self.path)
                if all(_eq(r.get(k), v) for k, v in self.filt.items())]
        if len(rows) != 1:
            raise SourceError("%s: filter %s matched %d rows" % (_rel(self.path), self.filt, len(rows)))
        if self.col not in rows[0]:
            raise SourceError("%s has no column %r" % (_rel(self.path), self.col))
        try:
            return float(rows[0][self.col])
        except (TypeError, ValueError):
            raise SourceError("%s %s: cell %r is not numeric" % (_rel(self.path), self.filt, rows[0][self.col]))

    def files(self):
        return [_rel(self.path)]

    def describe(self):
        return "[%s]:%s" % (";".join("%s=%s" % kv for kv in self.filt.items()), self.col)

    def note(self):
        return ""


def _eq(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a) == str(b)


class Aggregate:
    """min, max or mean over several accessors."""

    def __init__(self, how, parts):
        self.how, self.parts = how, parts

    def read(self):
        vals = [p.read() for p in self.parts]
        return {"min": min, "max": max, "mean": lambda v: sum(v) / len(v)}[self.how](vals)

    def files(self):
        out = []
        for p in self.parts:
            for f in p.files():
                if f not in out:
                    out.append(f)
        return out

    def describe(self):
        return "%s(%s)" % (self.how, "; ".join(p.describe() for p in self.parts))

    def note(self):
        return ""


# ---------------------------------------------------------------- formatting
MINUS = "\\ensuremath{-}"


def _signed(text: str, v: float, explicit_plus: bool) -> str:
    if text.startswith("-") and float(text) == 0:
        text = text[1:]          # a negative value that rounds to zero prints without a sign
    if text.startswith("-"):
        return MINUS + text[1:]
    return ("+" + text) if explicit_plus else text


def format_value(v: float, spec: str) -> str:
    kind, _, arg = spec.partition(":")
    k = int(arg) if arg else 0
    if kind == "int":
        r = round(v)
        s = "{:,}".format(abs(r)).replace(",", "{,}")
        return (MINUS if r < 0 else "") + s
    if kind == "fixed":
        return _signed("%.*f" % (k, v), v, False)
    if kind == "pct":
        return _signed("%.*f" % (k, 100.0 * v), v, False)
    if kind == "pctsym":
        return _signed("%.*f" % (k, 100.0 * v), v, False) + "\\%"
    if kind == "signed":
        t = "%.*f" % (k, v)
        return _signed(t, v, float(t) > 0 or (float(t) == 0 and v >= 0))
    if kind == "signedpct":
        t = "%.*f" % (k, 100.0 * v)
        return _signed(t, v, float(t) > 0 or (float(t) == 0 and v >= 0))
    raise ValueError("unknown format %r" % spec)


# ---------------------------------------------------------------- the registry
REGISTRY: list = []     # entries: dict(macro, source, format, note); extend with reg()


def reg(macro_or_key, source, fmt, note=""):
    """Add an entry. macro_or_key is either a ready macro (starts with a backslash) or a
    snake_case key that macro_name() turns into one."""
    macro = macro_or_key if macro_or_key.startswith("\\") else macro_name(macro_or_key)
    REGISTRY.append(dict(macro=macro, source=source, format=fmt, note=note))


UNTRACED = R1("untraced_numbers.json")

# Every entry of results/extended/untraced_numbers.json (analysis/13_untraced_numbers.py) except the
# nested unpriced_rerun block, whose four needed values follow below. The _meta entry holds the
# script name and run time, not a number, and has no macro. (key, format)
_UNTRACED_KEYS = [
    ("single_row_n_all_mature_day", "int"),
    ("share_multirow_Y0", "pct:1"),
    ("share_multirow_Y3", "pct:1"),
    ("single_row_n", "int"),
    ("single_row_median_Y3_days", "int"),
    ("single_row_median_Y0_days", "int"),
    ("single_row_ratio", "fixed:2"),
    ("single_row_median_Y1_days", "int"),
    ("single_row_median_Y2_days", "int"),
    ("full_ratio", "fixed:2"),
    ("share_of_gap_from_multirow", "pct:0"),
]
for _s in ("Y0", "Y1", "Y2", "Y3", "all", "severe"):
    _UNTRACED_KEYS += [
        ("h0_bias_%s" % _s, "signedpct:1"),
        ("h0_mape_%s" % _s, "pct:1"),
        ("h0_cov90_%s" % _s, "pct:1"),
        ("h0_naive_bias_%s" % _s, "signedpct:1"),
        ("h0_n_%s" % _s, "int"),
    ]
_UNTRACED_KEYS += [("h0_Y3_zero_count_share", "pct:1")]
for _s in ("Y0", "Y1", "Y2", "Y3", "all", "severe"):
    _UNTRACED_KEYS.append(("cov90_with_h0_%s" % _s, "pct:1"))
_UNTRACED_KEYS += [("never_seen_n_cohorts", "int"), ("eval_n_cohorts", "int")]
for _s in ("Y0", "Y1", "Y2", "Y3", "all", "severe"):
    _UNTRACED_KEYS.append(("never_seen_cov90_%s" % _s, "pct:1"))
_UNTRACED_KEYS += [
    ("drift_scale_Y0_h1_train", "fixed:3"),
    ("drift_scale_Y0_h1_eval", "fixed:3"),
    ("drift_scale_all_h1_train", "fixed:3"),
    ("drift_scale_all_h1_eval", "fixed:3"),
    ("resid_Y0_h1_train_mean", "signedpct:1"),
    ("resid_Y0_h1_train_sd", "pct:1"),
    ("resid_Y0_h1_eval_mean", "signedpct:1"),
    ("resid_Y0_h1_eval_sd", "pct:1"),
    ("bias_Y0_h1_eval", "signedpct:1"),
    ("resid_Y0_h24_train_mean", "signedpct:1"),
    ("resid_Y0_h24_train_sd", "pct:1"),
    ("resid_Y0_h24_eval_mean", "signedpct:1"),
    ("resid_Y0_h24_eval_sd", "pct:1"),
    ("bias_Y0_h24_eval", "signedpct:1"),
]
for _key, _fmt in _UNTRACED_KEYS:
    reg(_key, JSONValueWithSupport(UNTRACED, _key), _fmt)

# From the unpriced_rerun block: the mean absolute distance of pooled 90 percent coverage from
# nominal, and the pooled overall coverage, for the two bootstrap constructions.
for _cons in ("multinomial", "cohort"):
    reg("unpriced_%s_mean_abs_pooled_cov90_error" % _cons,
        JSONField(UNTRACED, "unpriced_rerun.value.%s.mean_abs_pooled_cov90_error" % _cons), "fixed:3",
        "unpriced_rerun (drift component off), %s bootstrap" % _cons)
    reg("unpriced_%s_overall_pooled_cov90" % _cons,
        JSONField(UNTRACED, "unpriced_rerun.value.%s.pooled_cov90.__overall__" % _cons), "pct:1",
        "unpriced_rerun (drift component off), %s bootstrap, all streams pooled" % _cons)

# The h = 0 coverage range over the four streams the text quotes (no-injury, crash
# and fire, injury, pooled severe). An earlier run gave 96.7 to 100; the current run gives
# the minimum below.
_H0_STREAMS = ("Y0", "Y1", "Y2", "severe")
reg("h0_cov90_min", Aggregate("min", [JSONField(UNTRACED, "h0_cov90_%s.value" % s) for s in _H0_STREAMS]),
    "pct:1", "minimum over Y0, Y1, Y2, severe of the h = 0 nominal 90 percent coverage")
reg("h0_cov90_max", Aggregate("max", [JSONField(UNTRACED, "h0_cov90_%s.value" % s) for s in _H0_STREAMS]),
    "pct:1", "maximum over Y0, Y1, Y2, severe of the h = 0 nominal 90 percent coverage")


# Further registry entries (kept in their own file so this one stays readable).
exec(open(os.path.join(HERE, "numbers_entries.py"), encoding="utf-8").read())


# ---------------------------------------------------------------- build
def build():
    errors, rows, seen = [], [], {}
    for e in REGISTRY:
        m = e["macro"]
        if not re.fullmatch(r"\\n[A-Za-z]{4,}", m):
            errors.append("macro %r is not \\n followed by letters only" % m)
            continue
        if m in seen:
            errors.append("duplicate macro %s" % m)
            continue
        seen[m] = True
        try:
            v = e["source"].read()
            formatted = format_value(v, e["format"])
            note = e["note"] or e["source"].note()
            rows.append(dict(macro=m, value=repr(v), formatted=formatted,
                             source_file="; ".join(e["source"].files()),
                             field=e["source"].describe(), format=e["format"], note=note))
        except (SourceError, ValueError, OSError) as ex:
            errors.append("%s: %s" % (m, ex))
    return rows, errors


def write_outputs(rows, out_path):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "% GENERATED FILE. Do not edit by hand.",
        "%% Written by analysis/12_numbers.py at %s." % now,
        "% Every macro below was read from a saved output at run time; numbers_registry.csv beside",
        "% this file gives the source file and field of each. Rerun the script to refresh.",
        "% Input files read (SHA-256, path relative to the project root):",
    ]
    for rel in sorted(_INPUT_HASHES):
        lines.append("%%   %s  %s" % (_INPUT_HASHES[rel], rel))
    lines.append("")
    for r in rows:
        lines.append("\\newcommand{%s}{%s}" % (r["macro"], r["formatted"]))
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    reg_path = os.path.join(out_dir, "numbers_registry.csv")
    with open(reg_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["macro", "value", "formatted", "source_file", "field",
                                           "format", "note"])
        w.writeheader()
        w.writerows(rows)
    return reg_path


def main():
    ap = argparse.ArgumentParser(description="Write numbers.tex from the saved outputs.")
    ap.add_argument("--out", required=True, help="path of the numbers.tex to write")
    args = ap.parse_args()
    rows, errors = build()
    if errors:
        sys.stderr.write("12_numbers.py FAILED, nothing written:\n")
        for e in errors:
            sys.stderr.write("  " + e + "\n")
        sys.exit(1)
    reg_path = write_outputs(rows, args.out)
    print("wrote %d macros to %s" % (len(rows), args.out))
    print("wrote registry %s" % reg_path)


if __name__ == "__main__":
    main()
