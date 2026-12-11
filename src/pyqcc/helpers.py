"""Public univariate counterparts of qcc 2.7's stats.*, sd.* and limits.*.

Statistics retain R's column-major ordering. Limit columns preserve the row count
returned by the standalone R function, before a chart repeats constant bounds.
The conf argument is a sigma multiplier at or above one and a probability below one.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._data import as_float_array, observation_matrix, subgroup_sizes
from .charts._limits import measurement_bounds
from .charts.attributes import _attribute_statistics, _compact_limits, _fit
from .charts.measurement import _center, _statistics
from .constants import ConstantMode, _validate_mode
from .results import Vector, _vector
from .stats import sd_r, sd_s, sd_xbar, sd_xbar_one


def _scalar_or_vector(value: ArrayLike) -> float | Vector:
    values = np.atleast_1d(value)
    return float(values[0]) if len(values) == 1 else _vector(values)


@dataclass(frozen=True, slots=True)
class StatsResult:
    """Subgroup or individual statistics and their fitted center."""

    statistics: Vector
    center: float | Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistics", _vector(self.statistics))
        object.__setattr__(self, "center", _scalar_or_vector(self.center))


@dataclass(frozen=True, slots=True)
class LimitsResult:
    """Lower and upper columns of qcc's direct control-limit matrix."""

    lcl: Vector
    ucl: Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "lcl", _vector(self.lcl))
        object.__setattr__(self, "ucl", _vector(self.ucl))
        if len(self.lcl) != len(self.ucl):
            raise ValueError("lower and upper limit columns must have equal length")


def _measurement_stats(kind, data, sizes):
    matrix = observation_matrix(data)
    statistics = _statistics(kind, matrix)
    # stats.R and stats.S explicitly repeat a scalar size for each statistic.
    # stats.xbar recycles it only in the numerator, so does not broadcast it here.
    counts = (
        np.array([1])
        if kind == "xbar.one"
        else subgroup_sizes(matrix, sizes, expand=kind in ("R", "S"))
    )
    return StatsResult(statistics, _center(kind, statistics, counts))


def _direct_sizes(kind, sizes):
    """Keep the supplied length: chart-level scalar expansion changes direct fits."""
    if sizes is None and kind not in ("c", "g"):
        raise ValueError(f"sizes are required for {kind}")
    counts = as_float_array(1 if sizes is None else sizes).ravel(order="F")
    return counts


def _attribute_fit(kind, data, sizes):
    matrix = observation_matrix(data)
    counts = _direct_sizes(kind, sizes)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        statistics = _attribute_statistics(kind, matrix, counts)
        center, sigma = _fit(kind, matrix, counts, statistics)
    return statistics, center, sigma


def _attribute_stats(kind, data, sizes):
    if kind == "c" and np.unique(sizes).size != 1:
        raise ValueError("all sizes must be equal for a c chart")
    statistics, center, _ = _attribute_fit(kind, data, sizes)
    return StatsResult(statistics, center)


def _attribute_sd(kind, data, sizes):
    _, _, sigma = _attribute_fit(kind, data, sizes)
    return _scalar_or_vector(sigma)


def _attribute_limits(kind, center, sizes, conf, mode):
    _validate_mode(mode)
    if not conf > 0:
        raise ValueError("effective confidence or sigma multiplier must be positive")
    counts = _direct_sizes(kind, sizes)
    if mode == "exact" and kind in ("p", "np", "u"):
        if not len(counts) or np.any(~np.isfinite(counts) | (counts <= 0)):
            raise ValueError("sizes must be positive and finite in exact mode")
        if kind in ("p", "np") and np.any(counts != np.floor(counts)):
            raise ValueError("binomial sample sizes must be integers in exact mode")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return LimitsResult(*_compact_limits(kind, center, counts, conf, mode))


def stats_xbar(data: ArrayLike, sizes: ArrayLike | None = None) -> StatsResult:
    """Compute subgroup means and their center (R stats.xbar)."""
    return _measurement_stats("xbar", data, sizes)


def stats_r(data: ArrayLike, sizes: ArrayLike | None = None) -> StatsResult:
    """Compute subgroup ranges and their center (R stats.R)."""
    return _measurement_stats("R", data, sizes)


def stats_s(data: ArrayLike, sizes: ArrayLike | None = None) -> StatsResult:
    """Compute subgroup standard deviations and their center (R stats.S)."""
    return _measurement_stats("S", data, sizes)


def stats_xbar_one(data: ArrayLike, sizes: ArrayLike | None = None) -> StatsResult:
    """Compute individual measurements and their center (R stats.xbar.one)."""
    return _measurement_stats("xbar.one", data, sizes)


def stats_p(data: ArrayLike, sizes: ArrayLike) -> StatsResult:
    """Compute fractions nonconforming and their center (R stats.p)."""
    return _attribute_stats("p", data, sizes)


def stats_np(data: ArrayLike, sizes: ArrayLike) -> StatsResult:
    """Compute counts nonconforming and their center (R stats.np)."""
    return _attribute_stats("np", data, sizes)


def stats_c(data: ArrayLike, sizes: ArrayLike) -> StatsResult:
    """Compute nonconformity counts and their center (R stats.c)."""
    return _attribute_stats("c", data, sizes)


def stats_u(data: ArrayLike, sizes: ArrayLike) -> StatsResult:
    """Compute nonconformities per unit and their center (R stats.u)."""
    return _attribute_stats("u", data, sizes)


def stats_g(data: ArrayLike, sizes: ArrayLike | None = None) -> StatsResult:
    """Compute geometric waiting counts and their center (R stats.g)."""
    return _attribute_stats("g", data, None)


def sd_p(data: ArrayLike, sizes: ArrayLike) -> float:
    """Return the fitted standard deviation for fractions nonconforming (R sd.p)."""
    return _attribute_sd("p", data, sizes)


def sd_np(data: ArrayLike, sizes: ArrayLike) -> float | Vector:
    """Return the fitted standard deviation for counts nonconforming (R sd.np)."""
    return _attribute_sd("np", data, sizes)


def sd_c(data: ArrayLike, sizes: ArrayLike | None = None) -> float:
    """Return the fitted standard deviation for nonconformity counts (R sd.c)."""
    return _attribute_sd("c", data, None)


def sd_u(data: ArrayLike, sizes: ArrayLike) -> float:
    """Return the fitted standard deviation for nonconformities per unit (R sd.u)."""
    return _attribute_sd("u", data, sizes)


def sd_g(data: ArrayLike, sizes: ArrayLike | None = None) -> float:
    """Return the fitted standard deviation for geometric waiting counts (R sd.g)."""
    return _attribute_sd("g", data, None)


def limits_xbar(
    center: ArrayLike,
    std_dev: ArrayLike,
    sizes: ArrayLike,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for subgroup means (R limits.xbar)."""
    return LimitsResult(*measurement_bounds("xbar", center, std_dev, sizes, conf, mode))


def limits_r(
    center: ArrayLike,
    std_dev: ArrayLike,
    sizes: ArrayLike,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for subgroup ranges (R limits.R)."""
    return LimitsResult(*measurement_bounds("R", center, std_dev, sizes, conf, mode))


def limits_s(
    center: ArrayLike,
    std_dev: ArrayLike,
    sizes: ArrayLike,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for subgroup standard deviations (R limits.S)."""
    return LimitsResult(*measurement_bounds("S", center, std_dev, sizes, conf, mode))


def limits_xbar_one(
    center: ArrayLike,
    std_dev: ArrayLike,
    sizes: ArrayLike | None = None,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for individual measurements (R limits.xbar.one)."""
    return LimitsResult(
        *measurement_bounds("xbar.one", center, std_dev, sizes, conf, mode)
    )


def limits_p(
    center: ArrayLike,
    std_dev: ArrayLike | None = None,
    sizes: ArrayLike | None = None,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for fractions nonconforming (R limits.p)."""
    return _attribute_limits("p", center, sizes, conf, mode)


def limits_np(
    center: ArrayLike,
    std_dev: ArrayLike | None = None,
    sizes: ArrayLike | None = None,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for counts nonconforming (R limits.np)."""
    return _attribute_limits("np", center, sizes, conf, mode)


def limits_c(
    center: ArrayLike,
    std_dev: ArrayLike | None = None,
    sizes: ArrayLike | None = None,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for nonconformity counts (R limits.c)."""
    return _attribute_limits("c", center, None, conf, mode)


def limits_u(
    center: ArrayLike,
    std_dev: ArrayLike | None = None,
    sizes: ArrayLike | None = None,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for nonconformities per unit (R limits.u)."""
    return _attribute_limits("u", center, sizes, conf, mode)


def limits_g(
    center: ArrayLike,
    std_dev: ArrayLike | None = None,
    sizes: ArrayLike | None = None,
    conf: float = 3.0,
    *,
    mode: ConstantMode = "qcc",
) -> LimitsResult:
    """Return compact control limits for geometric waiting counts (R limits.g)."""
    return _attribute_limits("g", center, None, conf, mode)


__all__ = [
    "LimitsResult",
    "StatsResult",
    "limits_c",
    "limits_g",
    "limits_np",
    "limits_p",
    "limits_r",
    "limits_s",
    "limits_u",
    "limits_xbar",
    "limits_xbar_one",
    "sd_c",
    "sd_g",
    "sd_np",
    "sd_p",
    "sd_r",
    "sd_s",
    "sd_u",
    "sd_xbar",
    "sd_xbar_one",
    "stats_c",
    "stats_g",
    "stats_np",
    "stats_p",
    "stats_r",
    "stats_s",
    "stats_u",
    "stats_xbar",
    "stats_xbar_one",
]
