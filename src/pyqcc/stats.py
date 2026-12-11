# SPDX-License-Identifier: GPL-2.0-or-later
# R cov.c variance convention adapted for pyqcc 0.6.3, 2026-12-11.
# Copyright 1995–2025 The R Core Team, 2003 The R Foundation (cov.c).
"""Within-group standard deviation estimators for univariate qcc charts."""

from fractions import Fraction
from math import isnan
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._data import observation_matrix, subgroup_sizes
from .constants import (
    QCC_XBAR_RANGE_MAX_SIZE,
    ConstantMode,
    _s_relative_sd,
    _validate_mode,
    c4,
    d2,
    d3,
)
from .results import StdDevResult

type ChartType = Literal["xbar", "R", "S", "xbar.one", "xbar_one"]
type Estimate = str | float

_METHODS = {
    "xbar": ("UWAVE-R", "UWAVE-SD", "MVLUE-R", "MVLUE-SD", "RMSDF"),
    "R": ("UWAVE-R", "MVLUE-R"),
    "S": ("UWAVE-SD", "MVLUE-SD", "RMSDF"),
    "xbar.one": ("MR", "SD"),
}


def _round_extended(x: Fraction) -> Fraction:
    """Round to the 64 significant binary digits of R's long-double accumulator."""
    if not x:
        return x
    step = Fraction(2) ** (x.numerator.bit_length() - x.denominator.bit_length())
    if abs(x) < step:
        step /= 2
    step /= 2**63
    return round(x / step) * step


def _round_units(value: int, divisor: int = 1) -> int:
    """Round a fixed-point quotient to 64 significant bits, nearest-even."""
    if divisor == 1:
        if value.bit_length() <= 64:
            return value
        shift = value.bit_length() - 64
    else:
        exponent = max(0, value.bit_length() - divisor.bit_length())
        if abs(value) < divisor << exponent:
            exponent -= 1
        shift = max(0, exponent - 63)
    step = divisor << shift
    quotient, remainder = divmod(value, step)
    twice = remainder * 2
    return (quotient + (twice > step or (twice == step and quotient % 2))) << shift


def _extended_accumulation(row: NDArray[np.float64]) -> tuple[int, int, list[int]]:
    """Sequential 64-bit-significand sum in shared power-of-two units."""
    ratios = [x.as_integer_ratio() for x in row.tolist() if not isnan(x)]
    scale = max(den for _, den in ratios)
    units = [num * (scale // den) for num, den in ratios]
    total = 0
    for value in units:
        total = _round_units(total + value)
    return total, scale, units


def _r_sum(values: NDArray[np.float64]) -> float:
    """R sum() rounds its long-double accumulator to double before division."""
    if not values.size:
        return 0.0
    if not np.isfinite(values).all():
        return float(np.sum(values))
    if np.finfo(np.longdouble).nmant == 63:
        return float(np.cumsum(values, dtype=np.longdouble)[-1])
    total, scale, _ = _extended_accumulation(values)
    try:
        return total / scale
    except OverflowError:
        return float("-inf") if total < 0 else float("inf")


def _extended_mean(row: NDArray[np.float64]) -> float:
    total, scale, units = _extended_accumulation(row)
    n = len(units)
    if total.bit_length() >= 1024 and abs(total) > int(np.finfo(float).max) * scale:
        # R recomputes the first pass using each binary64 x/n if its sum
        # exceeds DBL_MAX. Keep the rare overflow path in rational arithmetic.
        mean = correction = Fraction()
        for value in units:
            mean = _round_extended(mean + Fraction.from_float((value / scale) / n))
        for value in units:
            delta = _round_extended(Fraction(value, scale) - mean)
            correction = _round_extended(correction + _round_extended(delta / n))
        return float(_round_extended(mean + correction))

    # Before each division by n, refine the common unit enough to represent
    # even a unit numerator / n with a full 64-bit significand. Round each
    # subtraction, addition and division in the same order as R's mean_real.
    guard = 64 + n.bit_length()
    mean = _round_units(total << guard, n)
    residual = 0
    for value in units:
        delta = _round_units((value << guard) - mean)
        residual = _round_units(residual + delta)
    corrected = _round_units((mean << guard) + _round_units(residual << guard, n))
    return corrected / (scale << (2 * guard))


def _row_means(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """R mean(..., na.rm=TRUE), including its residual correction."""
    valid = ~np.isnan(values)
    n = valid.sum(axis=1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = np.sum(values, axis=1, where=valid, dtype=np.longdouble) / n
        residual = values - mean[:, None]
        correction = np.sum(residual, axis=1, where=valid, dtype=np.longdouble) / n
        result = np.where(np.isfinite(mean), mean + correction, mean).astype(float)
        # Nearby same-sign observations have exact residuals (Sterbenz's lemma).
        # Even then, an uncertain midpoint must take the extended-precision path.
        relative = values / mean[:, None]
        wide = np.any(valid & ((relative < 0.5) | (relative > 2)), axis=1)
        spread = np.max(np.abs(residual), axis=1, where=valid, initial=0)
        largest = np.max(np.abs(values), axis=1, where=valid, initial=0)
        # Summing and dividing the exact residuals incurs at most ~n units
        # of roundoff times their maximum magnitude. R's extended second pass
        # uses residuals bounded by 3*largest. Use conservative factors for
        # the additions, division and final 64-bit-significand rounding.
        # In a narrow row every residual is an integer multiple of at least
        # half the ulp of mean. A sum bounded by |mean|/4 therefore fits
        # in the working significand exactly; only its division can round.
        exact_sum = n * spread <= 0.25 * np.abs(mean)
        error = np.where(
            exact_sum, 2**-52 * np.abs(correction), (n + 2) * 2**-51 * spread
        )
        error += (n + 2) * 2**-61 * largest
        distance = np.abs((mean - result) + correction)
        half_gap = 0.5 * np.abs(result - np.nextafter(result, 0.0))
        uncertain = (distance + error >= half_gap) & (spread != 0)
        fallback = (wide | uncertain | ~np.isfinite(result)) & (n > 0)
        for i in np.flatnonzero(fallback & ~np.isinf(values).any(axis=1)):
            result[i] = _extended_mean(values[i])
        return result


def _extended_variance(row: NDArray[np.float64], center: float) -> float:
    """R cov.c subtracts the stored double mean and sums squares in long double."""
    num, den = center.as_integer_ratio()
    scale = max(den, max(value.as_integer_ratio()[1] for value in row))
    center_units = num * (scale // den)
    total = 0
    for value in row:
        num, den = value.as_integer_ratio()
        delta = _round_units(num * (scale // den) - center_units)
        total = _round_units(total + _round_units(delta * delta))
    df = len(row) - 1
    # Keep 64 significant bits after division even for small integer data.
    guard = max(0, 65 + df.bit_length() - total.bit_length())
    numerator = _round_units(total << guard, df)
    try:
        return numerator / (scale**2 << guard)
    except OverflowError:
        return float("inf")


def _sample_sds(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """R sd(..., na.rm=TRUE), with extended arithmetic and n-1 degrees of freedom."""
    valid = ~np.isnan(values)
    df = valid.sum(axis=1) - 1
    centers = _row_means(values)
    if np.finfo(np.longdouble).nmant == 63 and values.shape[1]:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            delta = values.astype(np.longdouble) - centers[:, None]
            squares = np.where(valid, delta**2, 0)
            totals = np.cumsum(squares, axis=1)[:, -1]
            return np.sqrt(np.where(df > 0, totals / df, np.nan).astype(float))
    variance = np.full(len(values), np.nan)
    for i in np.flatnonzero((df > 0) & np.isfinite(centers)):
        variance[i] = _extended_variance(values[i, valid[i]], centers[i])
    return np.sqrt(variance)


def _method(value: Estimate, chart_type: str, mode: ConstantMode) -> str | float:
    if isinstance(value, Real) and not isinstance(value, bool):
        if mode == "exact" and value < 0:
            raise ValueError("std_dev must be nonnegative in exact mode")
        return float(value)
    methods = _METHODS[chart_type]
    # R match.arg accepts a unique nonempty prefix, including UWAVE-S / MVLUE-S.
    if isinstance(value, str) and value:
        matches = [name for name in methods if name.startswith(value)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"std_dev must be numeric or a method for {chart_type}: {methods}")


def _grouped_sd(
    data: ArrayLike,
    sizes: ArrayLike | None,
    std_dev: Estimate,
    chart_type: str,
    mode: ConstantMode,
) -> float:
    _validate_mode(mode)
    values = observation_matrix(data)
    counts = subgroup_sizes(values, sizes)
    method = _method(std_dev, chart_type, mode)
    if np.any(counts == 1):
        raise ValueError("group sizes must be larger than one")
    empty_rows = np.all(np.isnan(values), axis=1)
    if mode == "exact" and (np.any(empty_rows) or np.any(counts == 0)):
        raise ValueError("empty subgroups cannot be estimated in exact mode")
    if isinstance(method, float):
        return method
    # Every sum() in qcc's grouped estimators uses the same sequential
    # long-double accumulator, including the denominator of a weighted fit.
    reduce_sum = _r_sum if mode == "qcc" else np.sum

    if method in ("UWAVE-R", "MVLUE-R"):
        # R range(..., na.rm=TRUE) has difference -Inf for an all-missing row.
        ranges = np.nanmax(values, axis=1, initial=-np.inf) - np.nanmin(
            values, axis=1, initial=np.inf
        )
        # A zero R index drops that entry from the table lookup. Subsequent
        # vector arithmetic recycles the remaining factors across rows.
        table_sizes = counts[counts != 0]
        if not len(table_sizes):
            return 0.0 if method == "UWAVE-R" else float("nan")
        expected_ranges = np.array([d2(int(n), mode=mode) for n in table_sizes])
        positions = np.arange(len(ranges)) % len(table_sizes)
        estimates = ranges / expected_ranges[positions]
        if method == "UWAVE-R":
            return float(reduce_sum(estimates) / len(counts))
        range_sds = np.array([d3(int(n), mode=mode) for n in table_sizes])
        weights = (expected_ranges / range_sds) ** 2
        return float(reduce_sum(estimates * weights[positions]) / reduce_sum(weights))

    if np.any(empty_rows) or (method != "RMSDF" and np.any(counts == 0)):
        return float("nan")
    sample_sds = _sample_sds(values)
    if method == "RMSDF":
        dfs = counts - 1
        total_df = sum(map(int, dfs))
        if total_df <= 0:
            return float("nan")
        pooled = np.sqrt(reduce_sum(sample_sds**2 * dfs) / total_df)
        return float(pooled / c4(total_df + 1, mode=mode))
    correction = np.array([c4(int(n), mode=mode) for n in counts])
    estimates = sample_sds / correction
    if method == "UWAVE-SD":
        return float(reduce_sum(estimates) / len(counts))
    if mode == "exact":
        # The returned c4 can round to 1 when sizes are supplied explicitly.
        relative_sds = np.array([_s_relative_sd(int(n), mode) for n in counts])
        weights = 1 / relative_sds**2
    else:
        weights = correction**2 / (1 - correction**2)
    return float(reduce_sum(estimates * weights) / reduce_sum(weights))


def sd_xbar(
    data: ArrayLike,
    sizes: ArrayLike | None = None,
    std_dev: Estimate = "UWAVE-R",
    *,
    mode: ConstantMode = "qcc",
) -> float:
    """Estimate sigma as sd.xbar does. The direct default is always UWAVE-R.

    Rows are subgroups, with NaN padding permitted. Leave sizes unspecified to
    count observations per row. Supply a vector for explicit subgroup sizes.
    """
    return _grouped_sd(data, sizes, std_dev, "xbar", mode)


def sd_r(
    data: ArrayLike,
    sizes: ArrayLike | None = None,
    std_dev: Estimate = "UWAVE-R",
    *,
    mode: ConstantMode = "qcc",
) -> float:
    """Estimate sigma using a range chart method (R sd.R)."""
    return _grouped_sd(data, sizes, std_dev, "R", mode)


def sd_s(
    data: ArrayLike,
    sizes: ArrayLike | None = None,
    std_dev: Estimate = "UWAVE-SD",
    *,
    mode: ConstantMode = "qcc",
) -> float:
    """Estimate sigma using a standard-deviation chart method (R sd.S)."""
    return _grouped_sd(data, sizes, std_dev, "S", mode)


def sd_xbar_one(
    data: ArrayLike,
    sizes: ArrayLike | None = None,
    std_dev: Estimate = "MR",
    k: int = 2,
    *,
    mode: ConstantMode = "qcc",
) -> float:
    """Estimate sigma from successive individuals (R sd.xbar.one).

    MR averages ranges in overlapping windows of length k. SD uses the
    corrected sample standard deviation. Both propagate missing observations.
    The sizes argument matches the R signature and is unused.
    """
    _validate_mode(mode)
    values = observation_matrix(data).ravel(order="F")
    method = _method(std_dev, "xbar.one", mode)
    if isinstance(method, float):
        return method
    if method == "SD":
        if len(values) < 2 or np.any(np.isnan(values)):
            return float("nan")
        return float(_sample_sds(values[None, :])[0] / c4(len(values), mode=mode))
    if not isinstance(k, Integral) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    k = int(k)
    if k == 1 or k == len(values) + 1:
        return float("nan")
    if k > len(values):
        raise ValueError("moving-range window exceeds the observation count")
    windows = np.lib.stride_tricks.sliding_window_view(values, k)
    ranges = np.ptp(windows, axis=1)
    if mode == "qcc":
        # sd.xbar.one updates its binary64 running sum once for each window.
        average = np.add.accumulate(ranges)[-1] / len(ranges)
    else:
        average = np.mean(ranges)
    return float(average / d2(k, mode=mode))


def estimate_std_dev(
    data: ArrayLike,
    chart_type: ChartType = "xbar",
    std_dev: Estimate | None = None,
    *,
    sizes: ArrayLike | None = None,
    mode: ConstantMode = "qcc",
    k: int = 2,
) -> StdDevResult:
    """Select and run a sigma estimator using qcc() chart defaults.

    For xbar, any calibration subgroup above size 25 selects RMSDF. A scalar
    size is expanded to all rows. A numeric std_dev directly supplies sigma.
    Only calibration observations belong in data. Chart limits are calculated
    separately and can have their own sample-size boundaries.
    """
    _validate_mode(mode)
    if chart_type == "xbar_one":
        chart_type = "xbar.one"
    if chart_type not in _METHODS:
        raise ValueError(f"unsupported chart type {chart_type!r}")
    values = observation_matrix(data)
    counts = subgroup_sizes(values, sizes, expand=True)
    if std_dev is None:
        std_dev = _METHODS[chart_type][0]
        if chart_type == "xbar" and np.any(counts > QCC_XBAR_RANGE_MAX_SIZE):
            std_dev = "RMSDF"
    method = _method(std_dev, chart_type, mode)
    if isinstance(method, float):
        return StdDevResult(
            chart_type=chart_type, method="specified", std_dev=method, mode=mode
        )
    if chart_type == "xbar.one":
        sigma = sd_xbar_one(values, std_dev=method, k=k, mode=mode)
    else:
        sigma = _grouped_sd(values, counts, method, chart_type, mode)
    return StdDevResult(chart_type=chart_type, method=method, std_dev=sigma, mode=mode)
