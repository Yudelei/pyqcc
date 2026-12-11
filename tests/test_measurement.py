"""Public chart behavior across input formats, modes and custom rule sets."""

from math import pi, sqrt

import numpy as np
import pandas as pd
import pytest

from pyqcc import (
    R,
    S,
    overdispersion_test,
    p,
    pareto_analysis,
    qcc_groups,
    xbar,
    xbar_one,
)
from pyqcc.rules import evaluate_rules


@pytest.mark.parametrize("chart", [xbar, R, S])
def test_input_forms_share_one_subgroup_interpretation(chart):
    long = pd.DataFrame({"batch": [2, 1, 2, 1, 1], "reading": [4, 1, 6, 2, 3]})
    grouped = qcc_groups(long["reading"], long["batch"])
    expected = chart([[1, 2, 3], [4, 6]], newdata=[[1, 2], [3, 4, 5]])
    for values in (grouped, grouped.to_numpy(), grouped.astype("Float64")):
        actual = chart(values, newdata=[[1, 2], [3, 4, 5]])
        assert actual.sizes == (3, 2)
        assert actual.new_sizes == (2, 3)
        assert actual.statistics == expected.statistics
        assert actual.std_dev == expected.std_dev
        assert actual.lcl == expected.lcl
        assert actual.violations == expected.violations
    assert chart(grouped).labels == ("1", "2")


def test_individual_series_preserves_labels_and_global_indices():
    trial = pd.Series([0, 1, 1], index=["a", "b", "c"])
    monitor = pd.Series([1, -4], index=["d", "e"])
    chart = xbar_one(trial, newdata=monitor, center=0, std_dev=1, run_length=3)
    assert chart.labels == tuple("abc") and chart.new_labels == tuple("de")
    assert chart.violations == {"beyond_limits": (4,), "violating_runs": (3,)}
    assert evaluate_rules(chart) == chart.violations
    assert chart.limits_source == "nsigmas"


@pytest.mark.parametrize("dtype", [int, float])
def test_masked_observations_match_nan_in_both_phases(dtype):
    trial = np.ma.array(
        [[10, 9999, 11], [9, 10, 11]], dtype=dtype, mask=[[0, 1, 0], [0, 0, 0]]
    )
    monitor = [trial[1, :2], trial[0]]
    chart = xbar(trial, newdata=monitor)
    expected = xbar(
        [[10, np.nan, 11], [9, 10, 11]], newdata=[[9, 10], [10, np.nan, 11]]
    )
    assert chart.statistics == expected.statistics == (10.5, 10)
    assert chart.sizes == expected.sizes == (2, 3)
    assert chart.new_statistics == expected.new_statistics
    assert chart.new_sizes == expected.new_sizes
    assert chart.ucl == expected.ucl and chart.violations == expected.violations
    assert xbar(list(trial)).statistics == expected.statistics
    assert trial.data[0, 1] == 9999 and trial.mask[0, 1]


def test_masked_count_observations_and_exposures():
    counts = np.ma.array([1, 9999, 3], mask=[0, 1, 0])
    assert np.isnan(overdispersion_test(counts).observed_variance)
    pareto = pareto_analysis(counts, labels=["a", "b", "c"])
    assert pareto.categories == ("c", "a", "b")
    np.testing.assert_equal(pareto.frequencies, (3, 1, np.nan))
    with pytest.raises(ValueError, match="sizes"):
        p([1, 2, 3], sizes=counts, mode="exact")


@pytest.mark.parametrize("chart", [xbar, R, S])
def test_two_observation_exact_charts(chart):
    result = chart([[1, 3], [2, 6]], mode="exact")
    sigma = 1.5 * sqrt(pi)
    center, spread = {
        xbar: (3.0, sigma / sqrt(2)),
        R: (3.0, sigma * sqrt(2 - 4 / pi)),
        S: (3 / sqrt(2), sigma * sqrt(1 - 2 / pi)),
    }[chart]
    lower = center - 3 * spread
    if chart in (R, S):
        lower = max(0, lower)
    assert np.allclose(result.std_dev, sigma, rtol=1e-12, atol=1e-12)
    assert np.allclose(result.lcl, lower, rtol=1e-12, atol=1e-12)
    assert np.allclose(result.ucl, center + 3 * spread, rtol=1e-12, atol=1e-12)
    assert result.mode == "exact"


def test_monitoring_keeps_calibration_mr_and_exposes_effective_settings():
    result = xbar_one(
        [0, 2, 4],
        k=3,
        mode="exact",
        newdata=[100, 101],
        nsigmas=4,
        confidence_level=0.95,
    )
    assert np.allclose(result.std_dev, 4 * sqrt(pi) / 3, rtol=1e-12, atol=1e-12)
    assert result.center == 2
    assert result.k == 3 and result.std_dev_method == "MR"
    assert result.limits_source == "confidence_level"
    assert result.nsigmas is None and result.confidence_level == 0.95


def test_custom_rule_receives_a_frozen_snapshot_and_preserves_order():
    seen = []

    def flag_last(result):
        seen.append(result)
        return (len(result.statistics) + len(result.new_statistics) - 1,)

    chart = xbar(
        [[0, 1], [1, 2]], newdata=[[2, 4]], rules={"last": flag_last}, limits=(0, 5)
    )
    assert chart.violations == {"last": (2,)}
    assert chart.limits_source == "specified"
    assert chart.data is seen[0].data and seen[0].violations == {}
    with pytest.raises(TypeError):
        chart.violations["last"] = ()
    assert xbar([[1, 2]], rules={}).violations == {}
    with pytest.raises(ValueError, match="outside"):
        xbar([[1, 2]], rules={"bad": lambda r: [-1]})


def test_range_chart_all_empty_calibration_matches_r():
    result = R([[np.nan, np.nan]])
    assert result.statistics == (-np.inf,)
    assert result.lcl == result.ucl == ()
    assert result.violations == {"beyond_limits": (), "violating_runs": ()}


@pytest.mark.parametrize("chart", [xbar, R, S])
@pytest.mark.parametrize("conf", [3, 0.95])
def test_exact_chart_keeps_empty_monitoring_group(chart, conf):
    result = chart(
        [[1, 2], [3, 5]],
        newdata=[[np.nan, np.nan]],
        std_dev=1,
        nsigmas=conf,
        mode="exact",
    )
    assert result.new_sizes == (0,)
    assert len(result.lcl) == len(result.ucl) == 3
    if chart is xbar:
        assert (result.lcl[-1], result.ucl[-1]) == (-np.inf, np.inf)
    else:
        assert np.isnan(result.lcl[-1]) and np.isnan(result.ucl[-1])
