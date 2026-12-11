"""Compare every statistical field and both plotted series to installed R qcc."""

import json
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from math import hypot
from pathlib import Path

import numpy as np
import pytest

from pyqcc import R, xbar, xbar_one
from pyqcc.capability import process_capability

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures/capability_golden.json").read_text(
        encoding="utf-8"
    )
)


def assert_numeric(value, reference):
    actual, expected = (
        np.asarray(value, dtype=float),
        np.asarray(reference, dtype=float),
    )
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["id"])
def test_capability_golden(case):
    chart = {"xbar": xbar, "xbar.one": xbar_one}[case["chart"]](
        case["data"], **case["fit"]
    )
    expectation = (
        pytest.warns(UserWarning, match="target")
        if case["id"] == "reversed_limits"
        else nullcontext()
    )
    with expectation:
        result = process_capability(chart, case["spec_limits"], **case["options"])
    expected = case["expected"]
    assert result.nobs == expected["nobs"]
    assert result.has_target is expected["has_target"]
    assert result.cpmk is None
    assert [result.lsl, result.usl] == expected["spec_limits"]
    assert result.nsigmas == case["options"].get("nsigmas", chart.nsigmas)
    assert result.confidence_level == case["options"].get("confidence_level", 0.95)
    for name in (
        "center",
        "std_dev",
        "target",
        "cp",
        "cpl",
        "cpu",
        "cpk",
        "cpm",
        "observed_tails",
        "expected_tails",
        "bin_edges",
        "bin_density",
        "curve_x",
        "curve_density",
    ):
        assert_numeric(getattr(result, name), expected[name])
    assert_numeric([result.obs_below, result.obs_above], expected["observed_tails"])
    assert_numeric([result.exp_below, result.exp_above], expected["expected_tails"])
    assert result.confidence_intervals.keys() == expected["confidence_intervals"].keys()
    for name, interval in expected["confidence_intervals"].items():
        assert_numeric(result.confidence_intervals[name], interval)


def test_scott_histogram_preserves_r_pretty_endpoint_bin():
    edge = REFERENCE["scott_edge"]
    x = list(map(float.fromhex, edge["data_hex"]))
    result = process_capability(
        xbar_one(x, std_dev=1e-10), [-1.0000000002, -0.9999999998]
    )
    np.testing.assert_array_equal(
        result.bin_edges, list(map(float.fromhex, edge["breaks_hex"]))
    )
    np.testing.assert_array_equal(
        np.rint(len(x) * np.diff(result.bin_edges) * result.bin_density), edge["counts"]
    )
    assert_numeric(result.bin_density, edge["density"])


def test_optional_cpmk_extension_and_immutable_result():
    chart = xbar_one([-2, -1, 0, 1, 2], std_dev=1.2)
    result = process_capability(chart, [-3, 4], target=1, include_cpmk=True)
    assert result.cpmk == pytest.approx(3 / (3 * hypot(1.2, 1)))
    assert "cpmk" not in result.confidence_intervals
    with pytest.raises(FrozenInstanceError):
        result.nobs = 0
    constant = process_capability(
        xbar_one([1, 1, 1]), [0, 2], target=0.5, include_cpmk=True
    )
    assert constant.cpmk == pytest.approx(1 / (3 * 0.5))


def test_missing_nsigmas_single_sided_target_and_unsupported_chart():
    probability_chart = xbar_one([0, 2, 4], confidence_level=0.95)
    with pytest.raises(ValueError, match="nsigmas"):
        process_capability(probability_chart, [2, 3])
    with pytest.raises(ValueError, match="specification limit"):
        process_capability(probability_chart, [None, None], nsigmas=3)
    with pytest.raises(ValueError, match="xbar"):
        process_capability(R([[0, 2], [3, 4]]), [1, 3])
    assert REFERENCE["singleton_error"]
    with pytest.raises(ValueError, match="two finite"):
        process_capability(xbar_one([12], std_dev=2), [2, 13])
    with pytest.warns(UserWarning, match="target"):
        result = process_capability(probability_chart, [None, 5], target=8, nsigmas=3)
    assert result.has_target and result.target == 8
