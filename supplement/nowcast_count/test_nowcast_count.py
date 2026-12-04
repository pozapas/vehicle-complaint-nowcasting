"""Plain-assert tests for nowcast_count. Run: python test_nowcast_count.py"""
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nowcast_count import nowcast_count  # noqa: E402

with open(os.path.join(HERE, "data", "reference_values.json"), encoding="utf-8") as fh:
    REF = json.load(fh)
SEED = 20260601
DRAWS = 100_000


def ref_case(stream, c, h):
    for case in REF["cases"]:
        if case["stream"] == stream and case["partial_count"] == c and case["h"] == h:
            return case
    raise KeyError((stream, c, h))


def check_quantiles(res, ref_q):
    for lvl, key in ((0.05, "5"), (0.50, "50"), (0.95, "95")):
        val, r = res["quantiles"][lvl], ref_q[key]
        tol = max(1.0, 0.02 * r)
        assert abs(val - r) <= tol, "q%s: %r vs reference %r (tol %r)" % (key, val, r, tol)


def run(stream, c, h, **kw):
    return nowcast_count(c, stream, h, draws=DRAWS, seed=SEED, **kw)


def test_worked_example():
    r = run("severe", 41, 0)
    ref = ref_case("severe", 41, 0)
    assert round(r["maturity_factor"], 3) == 0.508
    assert r["adjusted_count"] == 41 / r["maturity_factor"]
    assert round(r["adjusted_count"]) == 81
    assert r["estimator_used"] == "chain_ladder"
    check_quantiles(r, ref["cl_quantiles"])


def test_severe_70_h2():
    r = run("severe", 70, 2)
    assert round(r["maturity_factor"], 3) == 0.794
    assert round(r["adjusted_count"]) == 88


def test_zero_count_auto():
    r = run("Y3", 0, 0)
    ref = ref_case("Y3", 0, 0)
    assert r["estimator_used"] == "gamma_poisson"
    assert r["flags"]["zero_count"] is True
    assert abs(r["adjusted_count"] - ref["gp_point"]) <= 1e-9
    assert r["interval"][1] > 0
    check_quantiles(r, ref["gp_quantiles"])


def test_zero_count_chain_ladder():
    r = run("Y3", 0, 0, estimator="chain_ladder")
    assert r["adjusted_count"] == 0
    assert r["interval"] == (0, 0)


def test_reference_cases():
    r = run("Y3", 3, 1)
    ref = ref_case("Y3", 3, 1)
    assert r["estimator_used"] == "gamma_poisson"
    assert abs(r["adjusted_count"] - ref["gp_point"]) <= 1e-9
    check_quantiles(r, ref["gp_quantiles"])
    r = run("all", 5000, 0)
    ref = ref_case("all", 5000, 0)
    assert r["estimator_used"] == "chain_ladder"
    assert abs(r["adjusted_count"] - ref["cl_point"]) <= 1e-9
    check_quantiles(r, ref["cl_quantiles"])


def test_horizon_outside_table():
    r = run("severe", 12, 40)
    assert r["flags"]["horizon_outside_table"] is True
    assert r["adjusted_count"] == 12
    assert r["interval"] == (12, 12)
    assert r["estimator_used"] == "none"
    assert r["maturity_factor"] == 1.0
    r = run("severe", 12, 40, estimator="gamma_poisson")
    assert r["interval"] == (12, 12)


def test_below_min_count():
    r = run("Y3", 3, 0, estimator="chain_ladder")
    assert r["flags"]["below_min_count"] is True
    assert r["flags"]["min_count_threshold"] == 75
    r = run("all", 5000, 0)
    assert r["flags"]["below_min_count"] is False


def test_invalid_inputs():
    good = dict(partial_count=5, severity="all", months_since_incident=1)
    bad = [("partial_count", -1), ("partial_count", 2.5),
           ("months_since_incident", -1), ("months_since_incident", 1.5),
           ("severity", "Y9"), ("level", 0), ("level", 1), ("level", 1.5),
           ("estimator", "nope"), ("draws", 999)]
    for name, value in bad:
        args = dict(good)
        args[name] = value
        try:
            nowcast_count(seed=1, **args)
        except ValueError as exc:
            assert name in str(exc), "message does not name %s: %s" % (name, exc)
        else:
            raise AssertionError("no ValueError for %s=%r" % (name, value))


def test_seed_and_interval_nesting():
    a = nowcast_count(41, "severe", 0, draws=DRAWS, seed=7)
    b = nowcast_count(41, "severe", 0, draws=DRAWS, seed=7)
    assert a == b
    q = a["quantiles"]
    assert q[0.025] <= a["interval"][0] and a["interval"][1] <= q[0.975]
    assert a["level"] == 0.90
    assert nowcast_count(41, "SEVERE", 0, draws=1000, seed=1)["maturity_factor"] == a["maturity_factor"]
    assert nowcast_count(3, "y3", 1, draws=1000, seed=1)["estimator_used"] == "gamma_poisson"


TESTS = [v for k, v in globals().items() if k.startswith("test_")]
TESTS.sort(key=lambda f: f.__code__.co_firstlineno)

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print("PASS %s" % t.__name__)
        except Exception:
            failed += 1
            print("FAIL %s" % t.__name__)
            traceback.print_exc()
    print("%d tests, %d failed" % (len(TESTS), failed))
    sys.exit(1 if failed else 0)
