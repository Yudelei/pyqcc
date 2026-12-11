"""Shewhart rules with global, zero-based calibration and monitoring indices."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from numbers import Integral
from typing import Literal

import numpy as np

from ._zones import rule_series
from .results import ControlChartResult, _ResultMapping

type Rule = Callable[[ControlChartResult], Iterable[int | None]]
type RuleSet = Literal["qcc", "nelson"]
type Rules = Mapping[str, Rule] | RuleSet | Sequence[RuleSet]


def _beyond_limits(values, lower, upper) -> tuple[int | None, ...]:
    """Apply R's two strict comparisons and index its original point sequence."""
    if not len(upper):
        return ()
    n = len(values)
    size = max(n, len(upper))
    values = np.asarray(values) if size == n else np.resize(values, size)
    indices = []
    for bounds, compare in ((upper, np.greater), (lower, np.less)):
        bounds = np.asarray(bounds)
        if len(bounds) != size:
            bounds = np.resize(bounds, size)
        unknown = np.isnan(values) | np.isnan(bounds)
        indices.extend(
            None if unknown[i] or i >= n else int(i)
            for i in np.flatnonzero(compare(values, bounds) | unknown)
        )
    return tuple(indices)


def beyond_limits(result: ControlChartResult) -> tuple[int | None, ...]:
    """Return points strictly above the UCL, then those strictly below the LCL.

    Each indeterminate comparison contributes None in the position where R's
    logical indexing selects NA. The two sides are evaluated independently.
    """
    return _beyond_limits(
        result.statistics + result.new_statistics, result.lcl, result.ucl
    )


def violating_runs(result: ControlChartResult, run_length: int = 7) -> tuple[int, ...]:
    """Signal from the run_length-th consecutive point on one side of center.

    Equalities break runs. Zero disables this rule. As in qcc 2.7, positive
    runs precede negative runs in the returned indices.
    """
    if (
        isinstance(run_length, (bool, np.bool_))
        or not isinstance(run_length, Integral)
        or run_length < 0
    ):
        raise ValueError("run_length must be a nonnegative integer")
    if run_length == 0:
        return ()
    values = np.asarray(result.statistics + result.new_statistics)
    # R recycles a vector center across the combined series (e.g. an np chart).
    center = np.resize(result.center, values.shape)
    with np.errstate(invalid="ignore"):
        side = np.sign(values - center)
    if run_length == 1 and np.any(np.isnan(side)):
        raise ValueError("NA/NaN argument in violating.runs")
    positions = np.arange(len(values))
    indices = []
    for same_side in (side > 0, side < 0):
        last_break = np.maximum.accumulate(np.where(same_side, -1, positions))
        indices.extend(
            int(i) for i in np.flatnonzero(positions - last_break >= run_length)
        )
    return tuple(indices)


def _window_counts(mask: np.ndarray, width: int) -> np.ndarray:
    """Count true entries in each full window, including overlapping windows."""
    totals = np.cumulative_sum(mask, dtype=np.intp, include_initial=True)
    return totals[width:] - totals[:-width]


def _endpoints(hits: np.ndarray, width: int) -> tuple[int, ...]:
    return tuple(map(int, np.flatnonzero(hits) + width - 1))


def _same_side(
    above: np.ndarray, below: np.ndarray, valid: np.ndarray, width: int, minimum: int
) -> tuple[int, ...]:
    positive = _window_counts(above, width) >= minimum
    negative = _window_counts(below, width) >= minimum
    return _endpoints(
        (positive | negative) & (_window_counts(valid, width) == width), width
    )


def nelson_rules(result: ControlChartResult) -> Mapping[str, tuple[int, ...]]:
    """Evaluate Nelson tests 1–8, returning each qualifying window's last point.

    Bands are strict multiples of the chart statistic's pointwise sigma.
    Nonfinite observations/centers break all windows. Nonpositive or nonfinite
    sigmas break zone tests. Ties interrupt trends and alternating sequences.
    Test 8 requires points on both sides, all outside ±1 sigma.
    """
    values, center, sigma = rule_series(result)
    valid = np.isfinite(values) & np.isfinite(center)
    zone_valid = valid & np.isfinite(sigma) & (sigma > 0)

    # Compare the plotted values directly to the bands. Subtraction and division
    # to obtain a z-score can round a point just outside a band onto its edge.
    with np.errstate(invalid="ignore", over="ignore"):
        upper_one, lower_one = center + sigma, center - sigma
        above_one = zone_valid & (values > upper_one)
        below_one = zone_valid & (values < lower_one)
        above_two = zone_valid & (values > center + 2 * sigma)
        below_two = zone_valid & (values < center - 2 * sigma)
        extreme = zone_valid & (
            (values > center + 3 * sigma) | (values < center - 3 * sigma)
        )

    beyond_three = _endpoints(extreme, 1)
    two_of_three = _same_side(above_two, below_two, zone_valid, 3, 2)
    four_of_five = _same_side(above_one, below_one, zone_valid, 5, 4)
    one_side = _same_side(values > center, values < center, valid, 9, 9)

    adjacent_valid = valid[1:] & valid[:-1]
    up = adjacent_valid & (values[1:] > values[:-1])
    down = adjacent_valid & (values[1:] < values[:-1])
    trend = _endpoints((_window_counts(up, 5) == 5) | (_window_counts(down, 5) == 5), 6)
    turns = (up[1:] & down[:-1]) | (down[1:] & up[:-1])
    alternating = _endpoints(_window_counts(turns, 12) == 12, 14)

    # A positive sub-ULP width can round either endpoint back to the center.
    inside = zone_valid & (
        (values == center) | ((values > lower_one) & (values < upper_one))
    )
    near_center = _endpoints(_window_counts(inside, 15) == 15, 15)
    all_outside = _window_counts(above_one | below_one, 8) == 8
    n_above = _window_counts(above_one, 8)
    both_sides = _endpoints(all_outside & (n_above > 0) & (n_above < 8), 8)
    return _ResultMapping(
        {
            "nelson_1": beyond_three,
            "nelson_2": one_side,
            "nelson_3": trend,
            "nelson_4": alternating,
            "nelson_5": two_of_three,
            "nelson_6": four_of_five,
            "nelson_7": near_center,
            "nelson_8": both_sides,
        }
    )


def evaluate_rules(
    result: ControlChartResult,
    rules: Rules | None = None,
    *,
    run_length: int | None = None,
) -> Mapping[str, tuple[int | None, ...]]:
    """Apply a preset, a sequence of presets, or a mapping of named callables.

    The default is "qcc". Pass ("qcc", "nelson") to enable both sets. Extended
    rules report the last index of each qualifying window in time order across
    calibration and monitoring. Only "qcc" uses the run_length override.
    A custom rule receives the complete chart snapshot and yields global
    zero-based indices. An empty mapping disables all rules.
    """
    if isinstance(rules, Mapping):
        return _ResultMapping(
            {name: tuple(rule(result)) for name, rule in rules.items()}
        )
    if rules is None:
        rules = "qcc"
    presets = (rules,) if isinstance(rules, str) else rules
    if not isinstance(presets, Sequence):
        raise TypeError(
            "rules must be a preset name, a sequence of presets, or a mapping"
        )
    violations = {}
    for name in presets:
        if name == "qcc":
            violations["beyond_limits"] = beyond_limits(result)
            violations["violating_runs"] = violating_runs(
                result, result.run_length if run_length is None else run_length
            )
        elif name == "nelson":
            violations.update(nelson_rules(result))
        else:
            raise ValueError(f"unknown rule set {name!r}. Choose 'qcc' or 'nelson'")
    return _ResultMapping(violations)
