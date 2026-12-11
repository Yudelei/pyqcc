"""Shewhart measurement charts. Fit on calibration rows and score both phases."""

from collections.abc import Sequence
from itertools import repeat
from math import sumprod
from typing import TypedDict, Unpack

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .._data import as_float_array, observation_matrix, subgroup_sizes
from ..constants import ConstantMode
from ..results import ControlChartResult
from ..rules import Rules, evaluate_rules
from ..stats import ChartType, Estimate, _row_means, _sample_sds, estimate_std_dev
from ._limits import control_limits


class ShewhartOptions(TypedDict, total=False):
    newdata: ArrayLike
    newsizes: ArrayLike
    nsigmas: float
    confidence_level: float
    limits: ArrayLike
    labels: Sequence[object]
    newlabels: Sequence[object]
    mode: ConstantMode
    run_length: int
    rules: Rules


class ChartOptions(ShewhartOptions, total=False):
    sizes: ArrayLike
    center: float
    std_dev: Estimate


def _statistics(
    chart_type: ChartType, values: NDArray[np.float64]
) -> NDArray[np.float64]:
    if chart_type == "xbar.one":
        return values.ravel(order="F")
    if chart_type == "xbar":
        return _row_means(values)
    if values.shape[1] == 1:
        # qcc accepts one column of precomputed ranges or standard deviations.
        return values[:, 0]
    if chart_type == "S":
        return _sample_sds(values)
    return np.nanmax(values, axis=1, initial=-np.inf) - np.nanmin(
        values, axis=1, initial=np.inf
    )


def _center(
    chart_type: ChartType, statistics: NDArray[np.float64], sizes: NDArray[np.intp]
) -> float:
    if chart_type == "xbar.one":
        return (
            np.nan
            if np.isnan(statistics).any()
            else float(_row_means(statistics[None, :])[0])
        )
    # stats.R and stats.S repeat the size vector once per statistic. Compute
    # that same rounded numerator and denominator without a quadratic array.
    copies = len(statistics) if chart_type in ("R", "S") else 1
    with np.errstate(invalid="ignore", over="ignore"):
        products = sizes * statistics
        denominator = sum(map(int, sizes)) * copies
        if not denominator:
            return float("nan")
        if not np.isfinite(products).all():
            return float(np.sum(products) / denominator)
        return sumprod(products.tolist(), repeat(copies, len(products))) / denominator


def _labels(
    data: ArrayLike, supplied: Sequence[object] | None, nrows: int, start: int
) -> tuple[str, ...]:
    labels = supplied
    if labels is None:
        labels = (
            data.index
            if isinstance(data, (pd.Series, pd.DataFrame))
            else range(start, start + nrows)
        )
    if isinstance(labels, str):
        labels = (labels,)
    if len(labels) != nrows:
        raise ValueError("labels must match the number of input rows")
    return tuple(map(str, labels))


def _limit_parameter(nsigmas, confidence_level, limits) -> float:
    conf = float(nsigmas if confidence_level is None else confidence_level)
    if np.isnan(conf) or (limits is None and conf <= 0):
        raise ValueError("the effective control-limit parameter must be positive")
    return conf


def _specified_limits(limits: ArrayLike, npoints: int):
    bounds = np.atleast_2d(as_float_array(limits))
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) not in (1, npoints):
        raise ValueError("limits must be a lower/upper pair or a pair for each point")
    return bounds.T


def _chart(
    chart_type: ChartType,
    data: ArrayLike,
    *,
    sizes: ArrayLike | None = None,
    center: float | None = None,
    std_dev: Estimate | None = None,
    newdata: ArrayLike | None = None,
    newsizes: ArrayLike | None = None,
    nsigmas: float = 3.0,
    confidence_level: float | None = None,
    limits: ArrayLike | None = None,
    labels: Sequence[object] | None = None,
    newlabels: Sequence[object] | None = None,
    mode: ConstantMode = "qcc",
    run_length: int = 7,
    rules: Rules | None = None,
    k: int = 2,
) -> ControlChartResult:
    values = observation_matrix(data)
    counts = subgroup_sizes(values, sizes, expand=True)
    stats = _statistics(chart_type, values)
    fitted_center = (
        _center(chart_type, stats, counts) if center is None else float(center)
    )
    sigma = estimate_std_dev(values, chart_type, std_dev, sizes=counts, mode=mode, k=k)

    if newdata is None:
        if newsizes is not None or newlabels is not None:
            raise ValueError("newsizes and newlabels require newdata")
        new_values, new_stats, new_counts, new_labels = (), (), (), ()
        all_counts = counts
    else:
        new_values = observation_matrix(newdata)
        new_counts = subgroup_sizes(new_values, newsizes, expand=True)
        new_stats = _statistics(chart_type, new_values)
        new_labels = _labels(newdata, newlabels, len(new_values), len(stats) + 1)
        all_counts = np.concatenate((counts, new_counts))

    conf = _limit_parameter(nsigmas, confidence_level, limits)
    npoints = len(stats) + len(new_stats)
    if limits is None:
        # Individuals have a common limit regardless of matrix width or subgroup sizes.
        limit_sizes = (
            np.ones(npoints, dtype=np.intp) if chart_type == "xbar.one" else all_counts
        )
        lower, upper = control_limits(
            chart_type, fitted_center, sigma.std_dev, limit_sizes, conf, mode=mode
        )
        source = "nsigmas" if conf >= 1 else "confidence_level"
    else:
        lower, upper = _specified_limits(limits, npoints)
        source = "specified"

    result = ControlChartResult(
        chart_type=chart_type,
        data=values,
        statistics=stats,
        sizes=counts,
        center=fitted_center,
        std_dev=sigma.std_dev,
        std_dev_method=sigma.method,
        new_data=new_values,
        new_statistics=new_stats,
        new_sizes=new_counts,
        lcl=lower,
        ucl=upper,
        nsigmas=conf if conf >= 1 else None,
        confidence_level=conf if 0 < conf < 1 else None,
        limits_source=source,
        labels=_labels(data, labels, len(values), 1),
        new_labels=new_labels,
        k=int(k) if sigma.method == "MR" else None,
        run_length=run_length,
        mode=mode,
    )
    return result.with_violations(evaluate_rules(result, rules, run_length=run_length))


def xbar(data: ArrayLike, **options: Unpack[ChartOptions]) -> ControlChartResult:
    """Chart subgroup means. Supply monitoring observations via newdata."""
    return _chart("xbar", data, **options)


def R(data: ArrayLike, **options: Unpack[ChartOptions]) -> ControlChartResult:
    """Chart subgroup ranges, or precomputed ranges with known sizes and sigma."""
    return _chart("R", data, **options)


def S(data: ArrayLike, **options: Unpack[ChartOptions]) -> ControlChartResult:
    """Chart subgroup sample standard deviations."""
    return _chart("S", data, **options)


def xbar_one(
    data: ArrayLike, *, k: int = 2, **options: Unpack[ChartOptions]
) -> ControlChartResult:
    """Chart individuals, using a moving range of k observations by default."""
    return _chart("xbar.one", data, k=k, **options)
