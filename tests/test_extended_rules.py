"""Hand-scored Nelson sequences, indexed by the signal endpoint."""

from math import inf, nan, nextafter

import pytest

from pyqcc import qcc, xbar, xbar_one
from pyqcc.rules import evaluate_rules, nelson_rules


def individuals(values, **options):
    return xbar_one(values, center=0.0, std_dev=1.0, **options)


@pytest.mark.parametrize("direction", [1, -1], ids=["as-written", "reflected"])
@pytest.mark.parametrize(
    ("number", "values", "endpoints"),
    [
        (1, [3, nextafter(3, inf), -3, nextafter(-3, -inf)], (1, 3)),
        (2, [0.5] * 10 + [0] + [-0.5] * 9, (8, 9, 19)),
        (3, [-2, -1, 0, 1, 2, 3, 4, 4, 3, 2, 1, 0, -1], (5, 6, 12)),
        (4, [0, 1] * 7 + [0, 0] + [1, 0] * 7, (13, 14, 28, 29)),
        (5, [2.5, 2.5], ()),
        (5, [-2.5, 0, 2.5], ()),
        (5, [2, -2.1, 2.1, 2.1, 0, -2.1, -2.1], (3, 4, 6)),
        (6, [-1.5] * 4, ()),
        (6, [-1.5, 1.5, 1.5, -1.5, 1.5], ()),
        (6, [1, -1.5, 1.5, 1.5, 1.5, 1.5, 0], (5, 6)),
        (7, [1] + [0.75, 0, -0.75] * 5 + [0, -1], (15, 16)),
        (8, [2] * 8 + [-2, 1, -2] + [2] * 7, (8, 17)),
    ],
)
def test_nelson_terminal_windows(number, values, endpoints, direction):
    chart = individuals([direction * v for v in values], rules="nelson")
    assert chart.violations[f"nelson_{number}"] == endpoints


@pytest.mark.parametrize("gap", [nan, inf, -inf])
@pytest.mark.parametrize(
    ("number", "window"),
    [
        (1, [4]),
        (2, [0.5] * 9),
        (3, list(range(6))),
        (4, [0, 1] * 7),
        (5, [3, 0, 3]),
        (6, [2, 2, 0, 2, 2]),
        (7, [0] * 15),
        (8, [-2, 2] * 4),
    ],
)
def test_nonfinite_observations_interrupt_every_rule(number, window, gap):
    # A partial window, a gap, then precisely one complete window.
    size = len(window)
    values = [*window[:-1], gap, *window]
    chart = individuals(values, rules="nelson")
    assert chart.violations[f"nelson_{number}"] == (2 * size - 1,)


def test_named_presets_and_combined_calibration_monitoring_indices():
    # Nine consecutive above-center points span the changeover at position six.
    chart = qcc(
        [0] + [0.25] * 5,
        type="xbar.one",
        center=0,
        std_dev=1,
        newdata=[0.25] * 4,
        rules=("qcc", "nelson"),
    )
    default = evaluate_rules(chart)
    assert default == {"beyond_limits": (), "violating_runs": (7, 8, 9)}
    assert evaluate_rules(chart, "qcc") == default
    assert evaluate_rules(chart, "qcc", run_length=0)["violating_runs"] == ()
    nelson = nelson_rules(chart)
    assert set(nelson) == {f"nelson_{i}" for i in range(1, 9)}
    assert nelson["nelson_2"] == (9,)
    assert chart.violations == {**default, **nelson}
    assert evaluate_rules(chart, {}) == {}
    assert evaluate_rules(chart, {"first_monitor": lambda r: [len(r.statistics)]}) == {
        "first_monitor": (6,),
    }
    with pytest.raises(TypeError):
        nelson["nelson_2"] = ()


@pytest.mark.parametrize("options", [{"confidence_level": 0.95}, {"limits": [-2, 2]}])
def test_three_sigma_and_configured_control_limits_can_signal_different_points(options):
    chart = individuals([0, 2.5, 3, 3.5], rules=("qcc", "nelson"), **options)
    assert chart.violations["beyond_limits"] == (1, 2, 3)
    assert chart.violations["nelson_1"] == (3,)


def test_immediate_outside_neighbors_at_a_nonzero_center():
    # Subtracting the center first would round the second residual to -3 sigma.
    lower, upper = 2.0, 14.0
    chart = xbar_one(
        [lower, nextafter(lower, -inf), upper, nextafter(upper, inf)],
        center=8,
        std_dev=2,
        rules="nelson",
    )
    assert chart.violations["nelson_1"] == (1, 3)


def test_zero_sigma_still_permits_same_side_and_trend_tests():
    chart = xbar_one(list(range(1, 10)), center=0, std_dev=0, rules="nelson")
    assert chart.violations["nelson_2"] == (8,)
    assert chart.violations["nelson_3"] == (5, 6, 7, 8)
    for number in (1, 5, 6, 7, 8):
        assert chart.violations[f"nelson_{number}"] == ()


def test_varying_size_uses_standard_errors_for_zones_and_plotted_means_for_trends():
    # The means rise monotonically. Their standardized distances (0.5, 2,
    # 1.5, 4, 2.5, 6) do not. Means at exactly two sigma are on the boundary.
    chart = xbar(
        [[1], [2] * 4, [3], [4] * 4, [5], [6] * 4],
        center=0,
        std_dev=2,
        rules="nelson",
    )
    assert chart.violations["nelson_1"] == (3, 5)
    assert chart.violations["nelson_3"] == (5,)
    assert chart.violations["nelson_5"] == (4, 5)


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="nelsoon"):
        individuals([0, 1], rules="nelsoon")
