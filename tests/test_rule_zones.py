"""Analytical one-sigma widths for Nelson rules on the plotted statistic."""

from math import pi, sqrt

import numpy as np
import pytest

from pyqcc import R, S, c, g, p, u, xbar, xbar_one
from pyqcc import np as np_chart
from pyqcc._zones import rule_series


@pytest.mark.parametrize(
    ("chart", "width"),
    [(R, sqrt(2 - 4 / pi)), (S, sqrt(1 - 2 / pi))],
)
def test_exact_range_and_sd_use_the_variation_of_the_plotted_statistic(chart, width):
    result = chart([[1, 5], [2, 6]], center=0.25, std_dev=2, mode="exact")
    _, center, sigma = rule_series(result)
    assert result.lcl == (0, 0)
    np.testing.assert_array_equal(center, [0.25, 0.25])
    np.testing.assert_allclose(sigma, [2 * width] * 2, rtol=1e-12, atol=0)


def test_qcc_range_uses_tabulated_spread_and_preserves_undefined_positions():
    fit = R([1, 2, 3], sizes=[2, 1, 51], center=1, std_dev=1, limits=(0, 5))
    np.testing.assert_array_equal(rule_series(fit)[2], [0.8525033, np.nan, np.nan])


def test_xbar_scales_by_subgroup_sizes_across_the_phase_boundary():
    fit = xbar(
        [[1, 3], [2, 2, 5, 3]],
        newdata=[[3] * 9],
        center=4,
        std_dev=3,
        confidence_level=0.90,
    )
    points, center, sigma = rule_series(fit)
    np.testing.assert_array_equal(points, [2, 3, 3])
    np.testing.assert_array_equal(center, [4] * 3)
    np.testing.assert_allclose(sigma, [3 / sqrt(2), 1.5, 1], rtol=1e-15, atol=0)


def test_individuals_use_the_process_sigma_even_for_multicolumn_inputs():
    fit = xbar_one([[1, 4], [5, 7]], center=1, std_dev=2, limits=(-1, 1))
    points, center, sigma = rule_series(fit)
    np.testing.assert_array_equal(points, [1, 5, 4, 7])
    np.testing.assert_array_equal(center, [1] * 4)
    np.testing.assert_array_equal(sigma, [2] * 4)


def test_fraction_nonconforming_uses_local_sizes_for_each_matrix_column_and_phase():
    fit = p(
        [[2, 4], [4, 8]],
        sizes=[10, 20],
        newdata=[[1, 2, 3]],
        newsizes=[5],
        center=0.25,
        std_dev=99,
        limits=(0, 0.8),
    )
    points, center, sigma = rule_series(fit)
    np.testing.assert_array_equal(points, [0.2, 0.2, 0.4, 0.4, 0.2, 0.4, 0.6])
    np.testing.assert_array_equal(center, [0.25] * 7)
    sizes = np.array([10, 20, 10, 20, 5, 5, 5])
    np.testing.assert_allclose(sigma, np.sqrt(0.25 * 0.75 / sizes), rtol=1e-15)


def test_np_monitoring_new_exposures_preserve_calibration_zones():
    fit = np_chart([3, 6], sizes=[10, 20])
    watched = np_chart([3, 6], [10, 20], newdata=[6, 1], newsizes=[30, 2])
    _, centers, widths = rule_series(watched)
    np.testing.assert_array_equal(centers, [3, 6, 3, 6])
    np.testing.assert_array_equal(widths[:2], rule_series(fit)[2])
    # The last recycled center of 6 exceeds that subgroup's size of 2.
    np.testing.assert_allclose(widths, np.sqrt([2.1, 4.2, 2.7, np.nan]), rtol=1e-15)


def test_poisson_counts_rates_and_geometric_waiting_times_use_model_variance():
    for fit, expected in [
        (c([1, 7], center=9, std_dev=99), [3, 3]),
        (u([1, 2], [1, 4], center=4, std_dev=99), [2, 1]),
        (g([2, 3], center=4, std_dev=99, confidence_level=0.9), [sqrt(12)] * 2),
    ]:
        np.testing.assert_allclose(rule_series(fit)[2], expected, rtol=1e-15)


def test_zero_dispersion_and_invalid_exposures_stay_distinct():
    np.testing.assert_array_equal(rule_series(c([0, 0]))[2], [0, 0])
    fit = u([1, 2, 3], [1, 0, -2], center=2, limits=(0, 4))
    np.testing.assert_array_equal(rule_series(fit)[2], [sqrt(2), np.nan, np.nan])
