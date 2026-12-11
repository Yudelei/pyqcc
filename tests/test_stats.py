"""Check qcc dispatch against R and exact-mode estimates against closed forms."""

import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyqcc import cusum, ewma, xbar_one
from pyqcc.stats import (
    _row_means,
    _sample_sds,
    estimate_std_dev,
    sd_r,
    sd_s,
    sd_xbar,
    sd_xbar_one,
)


@pytest.mark.parametrize(
    "entry", [xbar_one, ewma, cusum, sd_xbar_one, estimate_std_dev]
)
def test_negative_given_sigma_rejected_only_in_exact_mode(entry):
    with pytest.raises(ValueError, match="std_dev must be nonnegative"):
        entry([0, 1], std_dev=-1, mode="exact")
    assert sd_xbar_one([0, 1], std_dev=-1) == -1


GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/qcc_golden.json").read_text(encoding="utf-8")
)
CASES = [
    case
    for case in GOLDEN["cases"]
    if case["chart_type"] in ("xbar", "R", "S", "xbar.one")
]
PROBES = [
    probe for probe in GOLDEN["estimation_probes"] if probe["r_function"] != "limits.R"
]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_qcc_sigma(case):
    inputs = case["input"]
    result = estimate_std_dev(
        inputs["data"],
        case["chart_type"],
        inputs.get("std_dev"),
        sizes=inputs.get("sizes"),
    )
    assert result.chart_type == case["chart_type"]
    assert result.mode == "qcc"
    assert np.allclose(
        result.std_dev, case["expected"]["std_dev"], rtol=1e-6, atol=1e-8
    )


def run_sigma_probe(probe):
    inputs = probe["input"].copy()
    if probe["r_function"] == "qcc":
        chart_type = inputs.pop("type")
        return estimate_std_dev(chart_type=chart_type, mode="qcc", **inputs).std_dev
    function = {
        "sd.xbar": sd_xbar,
        "sd.R": sd_r,
        "sd.S": sd_s,
        "sd.xbar.one": sd_xbar_one,
    }
    return function[probe["r_function"]](mode="qcc", **inputs)


@pytest.mark.parametrize("probe", PROBES, ids=[probe["id"] for probe in PROBES])
def test_r_estimation_probes(probe):
    expected = probe["expected"]
    if expected["status"] == "error":
        with pytest.raises(ValueError):
            run_sigma_probe(probe)
    elif expected["status"] in ("NA", "NaN"):
        assert np.isnan(run_sigma_probe(probe))
    elif expected["status"] in ("Inf", "-Inf"):
        assert run_sigma_probe(probe) == float(expected["status"])
    else:
        assert expected["status"] == "ok"
        assert np.allclose(
            run_sigma_probe(probe), expected["value"], rtol=1e-6, atol=1e-8
        )


def test_exact_grouped_methods():
    # Two different subgroup sizes and ranges expose normalization and weighting.
    data = pd.DataFrame([[0, 4, pd.NA], [1, 3, 7]], dtype="Float64")
    ranges = np.array([4.0, 6.0])
    sample_vars = np.array([8.0, 28.0 / 3.0])
    expected_ranges = np.array([2.0, 3.0]) / sqrt(pi)
    range_vars = np.array([2 - 4 / pi, 2 + (3 * sqrt(3) - 9) / pi])
    c4s = np.array([sqrt(2 / pi), sqrt(pi) / 2])
    range_estimates = ranges / expected_ranges
    s_estimates = np.sqrt(sample_vars) / c4s
    expected = {
        "UWAVE-R": np.mean(range_estimates),
        "MVLUE-R": np.average(range_estimates, weights=expected_ranges**2 / range_vars),
        "UWAVE-SD": np.mean(s_estimates),
        "MVLUE-SD": np.average(s_estimates, weights=c4s**2 / (1 - c4s**2)),
        "RMSDF": sqrt(np.average(sample_vars, weights=[1, 2])) / sqrt(8 / (3 * pi)),
    }
    for method, reference in expected.items():
        sigma = sd_xbar(data, std_dev=method, mode="exact")
        assert np.allclose(sigma, reference, rtol=1e-10, atol=1e-12), method
    assert sd_s(data, std_dev="UWAVE-S") == sd_xbar(data, std_dev="UWAVE-SD")
    assert sd_s(data, std_dev="MVLUE-S") == sd_xbar(data, std_dev="MVLUE-SD")


def test_ragged_sequences_and_empty_groups():
    ragged = [[1, 2], [3, 4, 5]]
    padded = [[1, 2, np.nan], [3, 4, 5]]
    frame = pd.DataFrame(padded)
    for mode in ("qcc", "exact"):
        for method in ("UWAVE-R", "MVLUE-R", "UWAVE-SD", "MVLUE-SD", "RMSDF"):
            sigma = sd_xbar(ragged, std_dev=method, mode=mode)
            assert sigma == sd_xbar(padded, std_dev=method, mode=mode)
            assert sigma == sd_xbar(frame, std_dev=method, mode=mode)
            if mode == "exact":
                with pytest.raises(ValueError, match="empty subgroups"):
                    estimate_std_dev([[1, 2], []], std_dev=method, mode=mode)
    assert sd_r([[]]) == 0.0


def test_individuals_exact_window_and_sd():
    data = pd.Series([0, 1, 4, 2], dtype="Int64")
    # Three two-observation ranges of 1, 3 and 2; two three-observation ranges of 4 and 3.
    assert np.allclose(
        sd_xbar_one(data, mode="exact"), sqrt(pi), rtol=1e-10, atol=1e-12
    )
    assert np.allclose(
        sd_xbar_one(data, k=3, mode="exact"),
        (3.5 * sqrt(pi) / 3),
        rtol=1e-10,
        atol=1e-12,
    )
    assert np.allclose(
        sd_xbar_one(data, std_dev="SD", mode="exact"),
        sqrt(35 / 12) / sqrt(8 / (3 * pi)),
        rtol=1e-10,
        atol=1e-12,
    )
    # R's as.vector traverses matrices column by column.
    matrix = np.array([[0, 4], [1, 2]])
    assert sd_xbar_one(matrix) == sd_xbar_one(data)
    with_gap = pd.Series([0, pd.NA, 1, 2], dtype="Float64")
    for method in ("MR", "SD"):
        assert np.isnan(sd_xbar_one(with_gap, std_dev=method))


def test_row_moments_and_sigma_for_repeated_decimals():
    # R mean(rep(0.1,3)) is exactly the input value; sd is exactly zero.
    matrix = np.array([[0.1, 0.1, 0.1], [0.3, np.nan, 0.3]])
    assert np.array_equal(_row_means(matrix), [0.1, 0.3])
    assert np.array_equal(_sample_sds(matrix), [0.0, 0.0])
    for method in ("UWAVE-SD", "MVLUE-SD", "RMSDF"):
        assert sd_s(matrix, std_dev=method) == 0.0
    assert sd_xbar_one(matrix[0], std_dev="SD") == 0.0


def test_row_moments_missing_and_nonfinite_values():
    rows = np.array(
        [
            [1, np.nan, 3],
            [2, np.nan, np.nan],
            [np.nan] * 3,
            [np.inf, 2, np.nan],
            [np.inf, -np.inf, 2],
            [np.inf, np.inf, np.inf],
            [1.7e308] * 3,
            [1e308, -1e308, 1],
        ]
    )
    # R's mean and sd with na.rm=TRUE, on the R 4.6.2 reference platform.
    assert np.array_equal(
        _row_means(rows),
        [
            2,
            2,
            np.nan,
            np.inf,
            np.nan,
            np.inf,
            1.7e308,
            float.fromhex("0x1.1c71c71c71c72p-1"),
        ],
        equal_nan=True,
    )
    assert np.array_equal(
        _sample_sds(rows),
        [
            np.sqrt(2),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            0,
            np.inf,
        ],
        equal_nan=True,
    )


def test_exact_mvlue_sd_large_explicit_sizes():
    # At these sizes c4 rounds to 1, but inverse-variance weights approach 2*(n-1).
    result = sd_s(
        [[0, 2], [0, 6]], sizes=[10**16, 2 * 10**16], std_dev="MVLUE-SD", mode="exact"
    )
    assert np.allclose(result, 14 / (3 * sqrt(2)), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [25, 26, 50, 51])
def test_group_size_boundaries(n):
    data = np.arange(n, dtype=float)
    grouped = np.stack((data, data + 2))
    grouped_range = sd_r(grouped)
    assert bool(np.isfinite(grouped_range)) == (n <= 25)
    assert bool(np.isfinite(sd_xbar_one(data, k=n))) == (n <= 25)
    assert np.allclose(
        sd_xbar(grouped), grouped_range, rtol=1e-6, atol=1e-8, equal_nan=True
    )
    if n > 25:
        result = estimate_std_dev(grouped)
        assert result.method == "RMSDF"
        assert np.allclose(
            result.std_dev, sd_xbar(grouped, std_dev="RMSDF"), rtol=1e-6, atol=1e-8
        )
        assert np.isnan(sd_r(grouped, std_dev="MVLUE-R"))
    assert np.isfinite(sd_r(grouped, std_dev="MVLUE-R", mode="exact"))
    result = estimate_std_dev(grouped, "R", mode="exact")
    assert (result.method, result.mode) == ("UWAVE-R", "exact")
    assert np.isfinite(result.std_dev)
    assert np.isfinite(sd_xbar_one(data, k=n, mode="exact"))


def test_numeric_sigma_and_bad_group_size():
    result = estimate_std_dev([4, 5], std_dev=0.125)
    assert (result.method, result.std_dev) == ("specified", 0.125)
    assert estimate_std_dev([2, 3], "xbar_one").chart_type == "xbar.one"
    with pytest.raises(ValueError, match="larger than one"):
        sd_xbar([[4], [5]], std_dev=0.125)
    with pytest.raises(ValueError, match="sizes length"):
        estimate_std_dev([[0, 1], [2, 3]], sizes=[2, 2, 2])
    with pytest.raises(ValueError, match="std_dev"):
        sd_r([[2, 6]], std_dev="UWAVE-SD")
    with pytest.raises(ValueError, match="std_dev"):
        sd_s([[2, 6]], std_dev="MVLUE-R")
    with pytest.raises(ValueError, match="mode"):
        estimate_std_dev([[1, 2]], std_dev=2.0, mode="invalid")
    assert np.isnan(sd_xbar_one([4]))


@pytest.mark.parametrize("estimator", [sd_xbar, sd_r, sd_s, sd_xbar_one])
def test_known_sigma_is_a_scalar(estimator):
    with pytest.raises(ValueError, match="std_dev"):
        estimator([[1, 2], [3, 4]], std_dev=[1.0, 2.0])


def test_explicit_scalar_size_direct_and_chart_dispatch():
    data = [[2, 3], [7, 8]]
    # Direct sd.xbar divides by length(sizes), whereas qcc expands a scalar first.
    direct = sd_xbar(data, sizes=2)
    assert np.allclose(direct, 2 / 1.128, rtol=1e-6, atol=1e-8)
    assert np.allclose(
        estimate_std_dev(data, sizes=2).std_dev, direct / 2, rtol=1e-6, atol=1e-8
    )


@pytest.mark.parametrize("dtype", [np.uint64, np.float64])
def test_sizes_larger_than_a_dimension(dtype):
    size = dtype(int(np.iinfo(np.intp).max) + 1)
    with pytest.raises(ValueError, match="maximum array dimension"):
        estimate_std_dev([[2, 3]], sizes=size)
