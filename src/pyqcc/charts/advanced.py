"""Univariate EWMA and two-sided tabular CUSUM charts as fitted by qcc 2.7."""

from collections.abc import Sequence
from math import hypot, isfinite
from typing import TypedDict, Unpack

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .._data import observation_matrix, subgroup_sizes
from ..constants import ConstantMode
from ..results import CusumResult, EwmaResult
from ..stats import Estimate, estimate_std_dev
from .measurement import _center, _labels, _statistics


class SampleOptions(TypedDict, total=False):
    sizes: ArrayLike
    center: float
    std_dev: Estimate
    labels: Sequence[object]
    newdata: ArrayLike
    newsizes: ArrayLike
    newlabels: Sequence[object]
    mode: ConstantMode


def _prepare(
    data: ArrayLike,
    *,
    cusum_chart: bool,
    sizes: ArrayLike | None = None,
    center: float | None = None,
    std_dev: Estimate | None = None,
    labels: Sequence[object] | None = None,
    newdata: ArrayLike | None = None,
    newsizes: ArrayLike | None = None,
    newlabels: Sequence[object] | None = None,
    mode: ConstantMode = "qcc",
):
    matrix = observation_matrix(data)
    counts = subgroup_sizes(matrix, sizes, expand=True)
    if cusum_chart and matrix.shape[1] == 1 and np.any(counts > 1) and std_dev is None:
        raise ValueError("CUSUM of subgroup summaries requires an explicit std_dev")
    sample_type = "xbar.one" if np.any(counts == 1) else "xbar"
    stats = _statistics(sample_type, matrix)
    fitted_center = (
        _center(sample_type, stats, counts) if center is None else float(center)
    )
    estimate = estimate_std_dev(matrix, sample_type, std_dev, sizes=counts, mode=mode)
    row_labels = _labels(data, labels, len(matrix), 1)

    fields = {
        "sample_type": sample_type,
        "std_dev_method": estimate.method,
        "mode": mode,
        "data": matrix,
        "statistics": stats,
        "sizes": counts,
        "labels": row_labels * (len(stats) // len(matrix)),
        "center": fitted_center,
        "std_dev": estimate.std_dev,
    }
    if newdata is None:
        if newsizes is not None or newlabels is not None:
            raise ValueError("newsizes and newlabels require newdata")
    else:
        monitor = observation_matrix(newdata)
        new_counts = subgroup_sizes(monitor, newsizes, expand=True)
        new_stats = _statistics(sample_type, monitor)
        if isinstance(newlabels, str):
            newlabels = (newlabels,)
        if newlabels is None and not isinstance(newdata, (pd.Series, pd.DataFrame)):
            tick_labels = _labels(newdata, None, len(new_stats), len(stats) + 1)
        elif newlabels is not None and len(newlabels) == len(new_stats):
            tick_labels = tuple(map(str, newlabels))
        else:
            tick_labels = _labels(newdata, newlabels, len(monitor), len(stats) + 1)
            tick_labels *= len(new_stats) // len(monitor)
        fields.update(
            new_data=monitor,
            new_sizes=new_counts,
            new_statistics=new_stats,
            new_labels=tick_labels,
        )
        if mode == "exact" and (
            len(counts) != len(stats) or len(new_counts) != len(new_stats)
        ):
            # Flattened individuals repeat the sizes of their own phase. Adding
            # monitoring groups must not change previously scored observations.
            counts = np.resize(counts, len(stats))
            new_counts = np.resize(new_counts, len(new_stats))
        stats = np.concatenate((stats, new_stats))
        counts = np.concatenate((counts, new_counts))

    # When a calibration subgroup has one member, R uses as.vector(data)
    # and recycles its row-size vector against the column-major statistics.
    if len(counts) != len(stats):
        counts = np.resize(counts, len(stats))
    return fields, stats, counts


def _ewma_update(previous: float, value: float, weight: float) -> float:
    """Update from the previous level, including an overflowing difference."""
    if weight == 0:
        return previous
    if weight == 1:
        return value
    change = value - previous
    if isfinite(change):
        return previous + weight * change
    return weight * value + (1 - weight) * previous


def ewma(
    data: ArrayLike,
    *,
    lambda_: float = 0.2,
    nsigmas: float = 3.0,
    **options: Unpack[SampleOptions],
) -> EwmaResult:
    """Smooth the combined series starting at the fitted calibration center.

    qcc uses each group's current sample size in its time-dependent limits.
    Its ewmaSmooth accepts weights with abs(lambda_) <= 1, including zero.
    """
    weight = float(lambda_)
    multiplier = float(nsigmas)
    if not -1 <= weight <= 1:
        raise ValueError("lambda_ must have absolute value at most one")
    fields, stats, counts = _prepare(data, cusum_chart=False, **options)
    if fields["mode"] == "exact" and (np.isnan(multiplier) or multiplier < 0):
        raise ValueError("nsigmas must be nonnegative")
    center = fields["center"]
    previous = center
    y = np.empty(len(stats))
    raw_width = None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        decay = 1 - weight
        if fields["mode"] == "exact":
            # The weights are lambda * (1, decay, ..., decay**(t-1)).
            # Accumulate their norm without squaring lambda or subtracting
            # nearly equal powers. Each point uses its current subgroup size.
            norm = 0.0
            sigma = abs(fields["std_dev"]) / np.sqrt(counts)
            raw_width = multiplier * sigma[0]
            if weight == 0:
                sigma.fill(0.0)
            for i, value in enumerate(stats):
                previous = _ewma_update(previous, value, weight)
                y[i] = previous
                norm = hypot(1.0, decay * norm)
                sigma[i] *= abs(weight) * norm
        else:
            for i, value in enumerate(stats):
                previous = weight * value + decay * previous
                y[i] = previous
            time = np.arange(1, len(stats) + 1)
            powers = np.power(decay, 2 * time)
            # R_pow in src/main/arithmetic.c specializes x^2 and x^4. The latter
            # uses three left-associated multiplications for all EWMA bases [0, 2].
            # A different rounding here can change the flag at the second point.
            powers[0] = decay * decay
            if len(powers) > 1:
                powers[1] = decay * decay * decay * decay
            factor = weight / (2 - weight) * (1 - powers)
            sigma = np.sqrt(np.square(fields["std_dev"]) / counts * factor)
        width = multiplier * sigma
        lower, upper = center - width, center + width
        if raw_width is not None and isfinite(raw_width):
            # At startup a point on either raw control bound must map to the
            # corresponding smoothed bound under precisely the same update.
            signed_width = -raw_width if weight < 0 else raw_width
            for limits, delta in ((lower, -signed_width), (upper, signed_width)):
                bound = center + delta
                limits[0] = (
                    _ewma_update(center, bound, weight)
                    if isfinite(bound)
                    else center + weight * delta
                )
    return EwmaResult(
        **fields,
        y=y,
        sigma=sigma,
        lcl=lower,
        ucl=upper,
        lambda_=weight,
        nsigmas=multiplier,
        violations=np.flatnonzero((y < lower) | (y > upper)),
    )


def cusum(
    data: ArrayLike,
    *,
    head_start: float = 0.0,
    decision_interval: float = 5.0,
    se_shift: float = 1.0,
    **options: Unpack[SampleOptions],
) -> CusumResult:
    """Accumulate signed deviations in standard-error units through monitoring."""
    bound, start, shift = float(decision_interval), float(head_start), float(se_shift)
    if not bound > 0:
        raise ValueError("decision_interval must be positive")
    if not 0 <= start < bound:
        raise ValueError(
            "head_start must be nonnegative and less than decision_interval"
        )
    fields, stats, counts = _prepare(data, cusum_chart=True, **options)
    if len(stats) == 1 and fields["mode"] == "qcc":
        # R's for (i in 2:n) visits 2, then 1. The return is (0, NA)
        # even for a one-observation process with a nonzero head start.
        pos, neg = np.array([0.0, np.nan]), np.array([-0.0, np.nan])
    else:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            center, std_dev = fields["center"], fields["std_dev"]
            root_n = np.sqrt(counts)
            difference = stats - center
            error = std_dev / root_n
            z = difference / error
            if fields["mode"] == "exact" and isfinite(center) and 0 < std_dev < np.inf:
                # Opposite finite values can overflow on subtraction even when
                # their difference in standard-error units is small.
                overflow = np.isinf(difference) & np.isfinite(stats)
                z[overflow] = (
                    stats[overflow] / error[overflow] - center / error[overflow]
                )
                # Dividing a tiny sigma by sqrt(n) can round it to zero before
                # the observation is standardized.
                tiny = (error < np.finfo(float).tiny) & (counts > 0)
                z[tiny] = difference[tiny] / std_dev * root_n[tiny]
            excess, deficit = z - shift / 2, z + shift / 2
            pos, neg = np.empty(len(stats)), np.empty(len(stats))
            above = below = start
            for i in range(len(stats)):
                above = np.maximum(0, above + excess[i])
                below = np.maximum(0, below - deficit[i])
                pos[i], neg[i] = above, -below
    return CusumResult(
        **fields,
        pos=pos,
        neg=neg,
        head_start=start,
        decision_interval=bound,
        se_shift=shift,
        violations={
            "lower": np.flatnonzero(neg < -bound),
            "upper": np.flatnonzero(pos > bound),
        },
    )
