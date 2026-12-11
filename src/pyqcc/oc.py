"""Operating characteristic curves of univariate Shewhart charts."""

from dataclasses import dataclass
from math import ceil, exp, expm1, inf, isfinite, log, log1p, pi, sqrt
from sys import float_info
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import fixed_quad, quad
from scipy.special import erfinv, log_ndtr, ndtr, ndtri
from scipy.stats import binom, chi2, poisson, studentized_range

from ._data import as_float_array
from ._mathlib import extended_exp
from .charts._beta import binomial_tail
from .charts._chisq import _pgamma
from .charts._limits import measurement_bounds
from .charts._tukey import _hartley_cdf, qcc_range_quantile
from .constants import QCC_XBAR_RANGE_MAX_SIZE, _s_spread, c4, d2, d3
from .results import ControlChartResult, Matrix, Sizes, Vector, _vector


@dataclass(frozen=True, slots=True, kw_only=True)
class OcCurvesResult:
    """Type II error probabilities for each grid point (row) and size (column).

    Attribute charts have one column. Their reference point marks the first
    maximum of that column, as in qcc's plot at the native parameter grid.
    """

    chart_type: str
    grid: Vector
    n: Sizes
    beta: Matrix
    xlabel: str
    reference_point: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        grid, sizes = _vector(self.grid), tuple(self.n)
        beta = tuple(_vector(row) for row in self.beta)
        if len(beta) != len(grid) or any(len(row) != len(sizes) for row in beta):
            raise ValueError("beta dimensions must match the grid and sample sizes")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "n", sizes)
        object.__setattr__(self, "beta", beta)
        if self.reference_point is not None:
            x, y = self.reference_point
            object.__setattr__(self, "reference_point", (float(x), float(y)))


def _axis(values: ArrayLike, name: str) -> np.ndarray:
    array = np.atleast_1d(as_float_array(values))
    if array.ndim != 1 or not len(array) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    return array


def _normal_interval_probability(half_width, shift):
    """Mass of a normal interval, retaining its width even below one shift ULP."""
    distance = np.abs(shift)
    if half_width == inf:
        return np.ones_like(distance)
    # Reflect to the lower tail and difference the two probabilities in log space.
    log_hi = log_ndtr(half_width - distance)
    log_lo = log_ndtr(-half_width - distance)
    mass = np.where(
        np.isneginf(log_hi), 0.0, np.exp(log_hi) * -np.expm1(log_lo - log_hi)
    )
    narrow = half_width * (1 + distance) < 0.1
    if np.any(narrow):
        # The endpoint CDFs can round to the same value. Integrate on [-1, 1]
        # so the interval width is retained explicitly. Over these intervals
        # the normal density varies slowly, even at large shifts.
        centers = distance[narrow, None]

        def density(nodes):
            return np.exp(-0.5 * (centers + half_width * nodes) ** 2) / np.sqrt(
                2 * np.pi
            )

        integral, _ = fixed_quad(density, -1, 1, n=5)
        mass[narrow] = half_width * integral
    return mass


def _range_tail_band(lo: float, hi: float, n: int) -> float:
    """Normal range probability in an upper-tail band, conditional on the minimum."""
    if hi == lo or log(n * (n - 1)) + log_ndtr(-lo / sqrt(2)) < -746:
        return 0.0  # Union bound over ordered pairs underflows even in binary64.

    def mass(x):
        # Any one observation can be the minimum x. The other n-1 must all
        # lie in (x, x+hi), with at least one in (x+lo, x+hi).
        near, far = x + lo, x + hi
        entire = ndtr(-x) - ndtr(-far) if x > 0 else ndtr(far) - ndtr(x)
        if entire <= 0:
            return 0.0
        band = ndtr(-near) - ndtr(-far) if near > 0 else ndtr(far) - ndtr(near)
        fraction = min(1.0, max(0.0, band / entire))
        hit = 1.0 if fraction == 1 else -expm1((n - 1) * log1p(-fraction))
        return n * exp(-x * x / 2) * entire ** (n - 1) * hit / sqrt(2 * pi)

    # Rare extreme pairs are centered near -lo/2 and lo/2. Shifting the
    # integration window keeps the peak in view even for very small tail mass.
    middle = -lo / 2
    return quad(mass, middle - 14, middle + 14, epsabs=1e-315, epsrel=1e-11)[0]


def _measurement_column(chart, size, grid, nsigmas):
    kind = chart.chart_type
    sigma = chart.nsigmas if nsigmas is None else nsigmas
    tail = None
    if sigma is None:
        if chart.confidence_level is None:
            raise ValueError("provide nsigmas or a chart with a confidence level")
        tail = (1 - chart.confidence_level) / 2
    if kind == "xbar":
        if sigma is None:
            sigma = (
                np.sqrt(2) * erfinv(chart.confidence_level)
                if chart.mode == "exact"
                else ndtri(1 - tail)
            )
        shift = grid * np.sqrt(size)
        if chart.mode == "exact":
            return _normal_interval_probability(sigma, shift)
        return ndtr(sigma - shift) - ndtr(-sigma - shift)
    if size == 1:
        return np.full(grid.shape, np.nan)
    df = size - 1
    if sigma is None:
        if chart.mode == "exact":
            lower, upper = measurement_bounds(
                kind, 0, 1, [size], chart.confidence_level, mode="exact"
            )
            lo, hi = lower[0], upper[0]
        elif kind == "S":
            lo, hi = np.sqrt(chi2.ppf([tail, 1 - tail], df) / df)
        else:
            lo = qcc_range_quantile(tail, size)
            probability = (0.5 - tail) + 0.5
            # qtukey(tail, lower.tail=FALSE) checks the upper-tail argument
            # before taking its complement. If a positive tail rounds away,
            # R enters the secant iteration and returns NaN (not infinity).
            if tail > 0 and probability == 1:
                return np.full(grid.shape, np.nan)
            hi = qcc_range_quantile(probability, size)
    elif kind == "S":
        center = c4(size, chart.mode)
        width = sigma * _s_spread(size, chart.mode)
        lo, hi = max(0, center - width), center + width
    else:
        if chart.mode == "qcc" and size > QCC_XBAR_RANGE_MAX_SIZE:
            raise ValueError(
                f"group size must be less than {QCC_XBAR_RANGE_MAX_SIZE + 1} when giving nsigmas"
            )
        center, width = d2(size, chart.mode), sigma * d3(size, chart.mode)
        lo, hi = max(0, center - width), center + width
    if kind == "S":
        lower, upper = df * (lo / grid) ** 2, df * (hi / grid) ** 2
        below = chi2.cdf(lower, df)
        mass = chi2.cdf(upper, df) - below
        if chart.mode == "exact":
            tail = below > 0.5
            mass[tail] = chi2.sf(lower[tail], df) - chi2.sf(upper[tail], df)
        return mass
    if chart.mode == "exact":
        lower, upper = lo / grid, hi / grid
        below = studentized_range.cdf(lower, size, np.inf)
        mass = studentized_range.cdf(upper, size, np.inf) - below
        for i in np.flatnonzero(below > 0.99):
            mass[i] = _range_tail_band(lower[i], upper[i], size)
        return mass
    if np.isnan(lo) or np.isnan(hi):
        return np.full(grid.shape, np.nan)
    lower, upper = lo / grid, hi / grid
    return np.array(
        [
            np.nan
            if np.isnan(a) or np.isnan(b)
            else _hartley_cdf(b, size) - _hartley_cdf(a, size)
            for a, b in zip(lower, upper, strict=True)
        ]
    )


def _poisson_cdf(bound, means):
    if np.isnan(bound):
        return np.full(means.shape, np.nan)
    if bound < 0 or bound == inf:
        return np.full(means.shape, float(bound == inf))
    # R's ppois evaluates the opposite gamma tail. Rounding at the top of
    # broad, nearly flat curves determines which grid point first attains max.
    shape = float(bound + 1)
    values = []
    for mean in means:
        value = _pgamma(float(mean), shape, False, lower_tail=False)
        if value < float_info.min / float_info.epsilon:
            value = extended_exp(_pgamma(float(mean), shape, True, lower_tail=False))
        values.append(value)
    return np.asarray(values)


def _exact_count_probability(distribution, lower, upper, scale):
    """Probability of lower <= count / scale <= upper in plotted units."""
    # Multiplying a saved rate by the exposure can put an integral endpoint
    # one ULP to either side of its count. Compare candidates on the chart's
    # original scale, including a count that falls exactly on a saved limit.
    with np.errstate(over="ignore"):
        lo, hi = np.floor(lower * scale), np.ceil(upper * scale)
    lo += lo / scale < lower
    hi -= hi / scale > upper
    below = distribution.cdf(lo - 1)
    # In the upper tail both CDF values can round to one. Work with the
    # survival function there to retain the interval mass.
    mass = np.where(
        below > 0.5,
        distribution.sf(lo - 1) - distribution.sf(hi),
        distribution.cdf(hi) - below,
    )
    return np.maximum(0.0, mass)  # Disjoint fitted intervals have zero mass.


def _attribute_curve(chart, size, grid):
    if not chart.lcl or not chart.ucl:
        raise ValueError("OC curves require fitted control limits")
    if chart.chart_type in ("p", "np"):
        grid = np.linspace(0, 1, 101) if grid is None else _axis(grid, "grid")
        if np.any((grid < 0) | (grid > 1)):
            raise ValueError("binomial probabilities must be in [0, 1]")
        scale = size if chart.chart_type == "p" else 1
        # The R p and np functions intersect *all* stored limit rows.
        if chart.mode == "exact":
            beta = _exact_count_probability(
                binom(size, grid), np.max(chart.lcl), np.min(chart.ucl), scale
            )
        else:
            lo = np.maximum(np.max(np.floor(np.asarray(chart.lcl) * scale)), 0)
            hi = np.minimum(np.min(np.floor(np.asarray(chart.ucl) * scale)), size)
            if not size.is_integer() or np.isnan(lo) or np.isnan(hi):
                beta = np.full(grid.shape, np.nan)
            else:
                beta = np.array(
                    [
                        binomial_tail(hi, size, p, upper=False)
                        - binomial_tail(lo - 1, size, p, upper=False)
                        for p in grid
                    ]
                )
        xlabel = "Fraction nonconforming"
    else:
        scale = size if chart.chart_type == "u" else 1
        if grid is None:
            center = float(np.atleast_1d(chart.center)[0])
            sigma = float(np.atleast_1d(chart.std_dev)[0])
            endpoint = scale * center + 10 * sigma
            if not isfinite(endpoint) or endpoint < 0:
                raise ValueError(
                    "Poisson OC grid requires a finite nonnegative endpoint"
                )
            grid = np.arange(ceil(endpoint) + 1, dtype=float)
        else:
            grid = _axis(grid, "grid")
            if np.any(grid < 0):
                raise ValueError("Poisson means must be nonnegative")
        # c and u only read the first stored row, including for supplied limits.
        if chart.mode == "exact":
            beta = _exact_count_probability(
                poisson(grid), chart.lcl[0], chart.ucl[0], scale
            )
        else:
            lo, hi = np.floor(scale * np.array([chart.lcl[0], chart.ucl[0]]))
            beta = _poisson_cdf(hi, grid) - _poisson_cdf(lo - 1, grid)
        xlabel = "Mean count"
    if chart.mode == "qcc":
        warn(
            "For discrete counts, limits are rounded and ARL values can be misleading.",
            UserWarning,
            stacklevel=3,
        )
    # R which.max selects the first maximum and discards NA.
    reference = None
    if np.any(~np.isnan(beta)):
        peak = np.nanargmax(beta)
        reference = (grid[peak], np.max(beta))
    return grid, beta[:, None], xlabel, reference


def oc_curves(
    result: ControlChartResult,
    *,
    n: ArrayLike | None = None,
    grid: ArrayLike | None = None,
    nsigmas: float | None = None,
) -> OcCurvesResult:
    """Compute beta for an equal-calibration-size xbar, R, S, p, np, c or u chart.

    For xbar, grid is a mean shift in sigma units; for R/S it is the
    multiplicative change in sigma. n selects the comparison subgroup sizes.
    For p/np the grid is a fraction nonconforming; for c/u it is a mean
    count per subgroup. Attribute charts always use their fitted limits.
    """
    if not isinstance(result, ControlChartResult):
        raise TypeError("oc_curves requires a ControlChartResult")
    if len(set(result.sizes)) != 1:
        raise ValueError("OC curves require equal calibration sample sizes")
    kind, fitted_size = result.chart_type, float(result.sizes[0])
    if kind in ("xbar", "R", "S"):
        if nsigmas is not None:
            nsigmas = float(nsigmas)
            if np.isnan(nsigmas) or nsigmas < 0:
                raise ValueError("nsigmas must be nonnegative")
        if n is None:
            first = 1 if kind == "xbar" else 2
            n = tuple(dict.fromkeys([fitted_size, first, 5, 10, 15, 20]))
        values = _axis(n, "n")
        if np.any((values <= 0) | (values != np.floor(values))):
            raise ValueError("n must contain positive integer sample sizes")
        sizes = tuple(map(int, values))
        if grid is None:
            grid = np.linspace(0, 5, 101) if kind == "xbar" else np.linspace(1, 6, 101)
        grid = _axis(grid, "grid")
        if result.mode == "exact" and kind != "xbar" and np.any(grid <= 0):
            raise ValueError("scale multipliers must be positive")
        # The R scale branches use ordinary division, including 0/0 for a
        # zero multiplier and a zero lower limit.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            beta = np.column_stack(
                [_measurement_column(result, s, grid, nsigmas) for s in sizes]
            )
        xlabel = (
            "Process shift (std.dev)" if kind == "xbar" else "Process scale multiplier"
        )
        reference = None
    elif kind in ("c", "u", "p", "np"):
        if n is not None:
            raise ValueError("count charts use their fitted sample size")
        sizes = (fitted_size,)
        grid, beta, xlabel, reference = _attribute_curve(result, fitted_size, grid)
    else:
        raise ValueError(f"OC curves are unavailable for {kind!r} charts")
    return OcCurvesResult(
        chart_type=kind,
        n=sizes,
        grid=grid,
        beta=beta,
        xlabel=xlabel,
        reference_point=reference,
    )
