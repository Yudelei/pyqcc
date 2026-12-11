"""Replay qcc's attribute-chart fits, including integer probability limits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, poisson

from pyqcc.charts import attributes

FIXTURES = Path(__file__).parent / "fixtures"
LEGACY = json.loads((FIXTURES / "qcc_golden.json").read_text(encoding="utf-8"))
GOLDEN = json.loads((FIXTURES / "attribute_golden.json").read_text(encoding="utf-8"))
TYPES = {name: getattr(attributes, name) for name in ("p", "np", "c", "u")}
CASES = [case for case in LEGACY["cases"] if case["chart_type"] in TYPES] + GOLDEN[
    "cases"
]


def assert_numeric(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_count_chart_fits_finite_mean_even_if_raw_total_overflows():
    # qcc:::stats.c and sd.c both use mean(), which scales an overflowing total.
    chart = attributes.c([1e308, 1e308])
    assert chart.center == 1e308 and chart.std_dev == 1e154
    assert chart.violations["beyond_limits"] == ()


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c["id"] in {"np_lower_jump", "np_upper_jump"}],
    ids=lambda c: c["id"],
)
def test_exact_binomial_chart_at_representable_cdf_jumps(case):
    inputs = dict(case["input"], confidence_level=float.fromhex(case["confidence_hex"]))
    result = attributes.np(**inputs, mode="exact")
    lower, upper = case["expected"]["limits"][0]
    assert set(result.lcl) == {lower}
    assert set(result.ucl) == {upper}
    assert result.violations["beyond_limits"] == tuple(
        i - 1 for i in case["expected"]["violations"]["beyond_limits"]
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_attribute_charts_against_r(case):
    inputs = case["input"].copy()
    if "confidence_hex" in case:
        inputs["confidence_level"] = float.fromhex(case["confidence_hex"])
    if "center_hex" in case:
        center = case["center_hex"]
        inputs["center"] = (
            float.fromhex(center)
            if isinstance(center, str)
            else list(map(float.fromhex, center))
        )
    chart = TYPES[case["chart_type"]]
    if "error" in case:
        assert case["error"]
        with pytest.raises(ValueError, match="sizes|dims"):
            chart(**inputs)
        return

    result = chart(**inputs)
    expected = case["expected"]
    for field in ("statistics", "new_statistics", "center", "std_dev"):
        assert_numeric(getattr(result, field), expected[field])
    for field in ("sizes", "new_sizes"):
        assert getattr(result, field) == tuple(expected[field])
    assert result.chart_type == case["chart_type"]
    assert result.nsigmas == expected["nsigmas"]
    if result.confidence_level is not None:
        assert_numeric(result.confidence_level, expected["confidence_level"])
    assert result.std_dev_method == (
        "specified"
        if "std_dev" in inputs
        else "binomial"
        if case["chart_type"] in ("p", "np")
        else "poisson"
    )

    n = len(result.statistics) + len(result.new_statistics)
    limits = np.asarray(expected["limits"], dtype=float)
    lower, upper = (np.resize(col, n) for col in limits.T)
    assert_numeric(result.lcl, lower)
    assert_numeric(result.ucl, upper)
    if result.confidence_level and result.chart_type in ("c", "np"):
        np.testing.assert_array_equal(result.lcl, lower)
        np.testing.assert_array_equal(result.ucl, upper)
    assert result.violations == {
        name: tuple(None if i is None else i - 1 for i in indices)
        for name, indices in expected["violations"].items()
    }


def test_equal_size_p_chart_exact_mode_uses_the_binomial_quantiles():
    # qcc 2.7's limits.p divides a single-row probability matrix by a 4-vector.
    inputs = {"data": [0, 2, 4, 8], "sizes": 10, "confidence_level": 0.95}
    with pytest.raises(ValueError, match="limits.p: dims"):
        attributes.p(**inputs)
    result = attributes.p(**inputs, mode="exact")
    low, high = binom.ppf([0.025, 0.975], 10, 0.35) / 10
    assert result.lcl == (low,) * 4 and result.ucl == (high,) * 4
    assert result.mode == "exact"


def test_attribute_labels_and_stored_numeric_override():
    data = pd.Series([2, 4], index=["A", "B"])
    watch = pd.Series([4, 6], index=["C", "D"])
    object_ = attributes.np(data, 10, newdata=watch, newsizes=10, std_dev=50)
    assert object_.labels == ("A", "B") and object_.new_labels == ("C", "D")
    assert object_.std_dev == 50 and object_.std_dev_method == "specified"
    assert object_.ucl == attributes.np(data, 10, newdata=watch, newsizes=10).ucl


def test_theoretical_mode_inverts_tails_without_r_discrete_quantile_fuzz():
    options = {
        "sizes": 52,
        "center": 52 * 0.5674563909415156,
        "confidence_level": 1 - 2 * 0.3930238856237252,
    }
    assert attributes.np([29, 30, 31], **options).ucl == (30,) * 3
    assert attributes.np([29, 30, 31], mode="exact", **options).ucl == (31,) * 3

    level = 1 - 2**-53
    tail = (1 - level) / 2
    high = attributes.np([50], 100, confidence_level=level, mode="exact").ucl[0]
    assert binom.sf(high, 100, 0.5) <= tail < binom.sf(high - 1, 100, 0.5)
    assert attributes.c([23], confidence_level=level).ucl == (np.inf,)
    high = attributes.c([23], confidence_level=level, mode="exact").ucl[0]
    assert poisson.sf(high, 23) <= tail < poisson.sf(high - 1, 23)


def test_exact_mode_rejects_invalid_binomial_sizes_and_accepts_rate_exposure():
    with pytest.raises(ValueError, match="integers"):
        attributes.np([1, 3], [2.5, 4.5], mode="exact")
    with pytest.raises(ValueError, match="positive"):
        attributes.u([0, 1], [0, 1], mode="exact")
    assert attributes.u([1, 2], [0.5, 1.5], mode="exact").sizes == (0.5, 1.5)
