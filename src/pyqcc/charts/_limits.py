"""Numerical limits for the four univariate measurement charts in qcc 2.7."""

from functools import lru_cache
from math import exp, expm1, inf, log, log1p, nan, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfcinv, erfinv, log_ndtr, ndtri_exp
from scipy.stats import chi2

from .._data import as_float_array
from ..constants import (
    QCC_R_SIGMA_MAX_SIZE,
    ConstantMode,
    _s_spread,
    _validate_mode,
    d3,
)
from ._chisq import qcc_chisq_quantile
from ._normal import qcc_normal_quantile
from ._tukey import qcc_range_quantile


@lru_cache(maxsize=512)
def _exact_range_quantile(p: float, n: int, *, upper: bool = False) -> float:
    """Invert the lower or upper tail of the normal range conditional on its maximum."""
    if n < 2:
        return nan
    if p == 0:
        return inf if upper else 0.0
    if p == 1:
        return 0.0 if upper else inf
    if n == 2:
        return float(2 * (erfcinv(p) if upper else erfinv(p)))

    if p > 0.5:
        upper, p = not upper, 1 - p

    def residual(width: float) -> float:
        if width == 0:
            return p - 1 if upper else -p

        def density(z: float) -> float:
            # Transform a standard normal Z into a maximum M with
            # Phi(M) = Phi(Z)**(1/n). Conditional on M, all n-1 remaining
            # observations must lie between M-width and M.
            log_cdf_max = float(log_ndtr(z)) / n
            maximum = -ndtri_exp(log(-expm1(log_cdf_max)))
            if width * (1 + abs(maximum)) < 1e-3:
                # Integrate the density over a short interval about its midpoint
                # to avoid subtracting nearly identical normal probabilities.
                mid = maximum - width / 2
                log_mass = log(width) - 0.5 * mid**2 - 0.5 * log(2 * pi)
                log_mass += log1p((mid**2 - 1) * width**2 / 24)
                log_conditional = (n - 1) * (log_mass - log_cdf_max)
            else:
                log_fraction = float(log_ndtr(maximum - width)) - log_cdf_max
                if log_fraction < -0.6931471805599453:
                    log_conditional = (n - 1) * log1p(-exp(log_fraction))
                else:
                    log_conditional = (n - 1) * log(-expm1(log_fraction))
            prob = -expm1(log_conditional) if upper else exp(log_conditional)
            return exp(-0.5 * z * z) / sqrt(2 * pi) * prob

        # Standard normal mass outside this interval is below 1.3e-38.
        value, _ = quad(density, -13, 13, epsabs=p * 1e-12, epsrel=1e-12)
        return p - value if upper else value - p

    # P(range > 2x) <= 2*n*Phi(-x) gives an analytic upper bracket.
    log_survival = log(p) if upper else log1p(-p)
    bound = 1 - 2 * ndtri_exp(log_survival - log(2 * n))
    return float(brentq(residual, 0, bound, xtol=1e-14, rtol=5e-15))


def _recycle(left, right):
    """Apply R's elementwise arithmetic with scalar or vector parameters."""
    lengths = np.size(left), np.size(right)
    size = 0 if 0 in lengths else max(lengths)
    return np.resize(left, size), np.resize(right, size)


def measurement_bounds(
    chart_type: str,
    center: ArrayLike,
    std_dev: ArrayLike,
    sizes: ArrayLike,
    conf: float,
    mode: ConstantMode = "qcc",
    *,
    allow_empty_groups: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Direct limits.* result with R's compact row count and size ordering."""
    _validate_mode(mode)
    if not conf > 0:
        raise ValueError("effective confidence or sigma multiplier must be positive")
    if mode == "exact":
        std_dev = as_float_array(std_dev)
        if np.any(std_dev < 0):
            raise ValueError("std_dev must be nonnegative in exact mode")
    counts = (
        np.atleast_1d(as_float_array(sizes))
        if chart_type != "xbar.one"
        else np.array([1])
    )
    if counts.ndim != 1:
        raise ValueError("sizes must be a vector")
    if mode == "exact" and (
        not len(counts)
        or np.any(~np.isfinite(counts) | (counts != np.floor(counts)))
        or np.any(counts < (0 if allow_empty_groups else 1))
    ):
        raise ValueError("sizes must be positive finite integers in exact mode")
    if not len(counts):
        return np.empty(0), np.empty(0)
    if np.unique(counts).size == 1:
        counts = counts[:1]
    if chart_type == "R" and conf >= 1 and mode == "qcc":
        if np.any(counts > QCC_R_SIGMA_MAX_SIZE):
            raise ValueError(
                f"group size must be less than {QCC_R_SIGMA_MAX_SIZE + 1} when giving nsigmas"
            )
        if np.any(np.isnan(counts)):
            raise ValueError("missing group size in limits.R sigma lookup")
        # Numeric subscripts truncate. Negative subscripts exclude table positions.
        counts = np.trunc(counts)
        if np.any(counts < 0):
            if np.any(counts > 0):
                raise ValueError(
                    "only zeros may be mixed with negative sizes in limits.R"
                )
            counts = np.setdiff1d(np.arange(1, QCC_R_SIGMA_MAX_SIZE + 1), -counts)
        else:
            counts = counts[counts != 0]
        if not len(counts):
            return np.empty(0), np.empty(0)

    n, restore_order = np.unique(counts, return_inverse=True)
    probability = conf < 1
    lower_p = (1 - conf) / 2 if probability else 0.0
    upper_p = 1 - lower_p
    with np.errstate(invalid="ignore", divide="ignore"):
        if chart_type in ("xbar", "xbar.one"):
            multiplier = conf
            if probability:
                multiplier = (
                    qcc_normal_quantile(upper_p)
                    if mode == "qcc"
                    else sqrt(2) * erfinv(conf)
                )
            scale = np.sqrt(n) if chart_type == "xbar" else np.ones(n.shape)
            sigma, scale = _recycle(std_dev, scale[restore_order])
            width = multiplier * (sigma / scale)
        elif chart_type == "S" and probability:
            df = n.astype(float) - 1
            if mode == "qcc":

                def quantile(p, v):
                    if np.isfinite(v) and v.is_integer():
                        return qcc_chisq_quantile(p, int(v))
                    return chi2.ppf(p, v)

                lo = np.array([quantile(lower_p, v) for v in df])
                hi = np.array([quantile(upper_p, v) for v in df])
            else:
                lo, hi = chi2.ppf(lower_p, df), chi2.isf(lower_p, df)
            factors_lo, factors_hi = np.sqrt(lo / df), np.sqrt(hi / df)
        elif chart_type == "R" and probability:
            if mode == "qcc":
                factors_lo = np.array([qcc_range_quantile(lower_p, v) for v in n])
                factors_hi = np.array([qcc_range_quantile(upper_p, v) for v in n])
            else:
                factors_lo = np.array([_exact_range_quantile(lower_p, v) for v in n])
                factors_hi = np.array(
                    [_exact_range_quantile(lower_p, v, upper=True) for v in n]
                )
        elif chart_type in ("S", "R"):
            factors = (
                [_s_spread(v, mode) for v in n]
                if chart_type == "S"
                else [d3(int(v), mode) if v >= 2 else nan for v in n]
            )
            sigma, factors = _recycle(std_dev, np.asarray(factors)[restore_order])
            width = conf * (sigma * factors)
        else:
            raise ValueError(f"unsupported measurement chart {chart_type!r}")
        if chart_type in ("S", "R") and probability:
            sigma, lower = _recycle(std_dev, factors_lo[restore_order])
            return sigma * lower, sigma * np.resize(
                factors_hi[restore_order], len(sigma)
            )
        center, width = _recycle(center, width)
        lower = center - width
        if chart_type in ("S", "R"):
            lower = np.maximum(0, lower)
        return lower, center + width


def control_limits(
    chart_type: str,
    center: float,
    std_dev: float,
    sizes: ArrayLike,
    conf: float,
    mode: ConstantMode = "qcc",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Expand fitted limits over chart points, retaining R's empty range lookup."""
    # An entirely missing chart row still occupies its original position.
    low, high = measurement_bounds(
        chart_type, center, std_dev, sizes, conf, mode, allow_empty_groups=True
    )
    if not len(low):
        return low, high
    return np.resize(low, np.size(sizes)), np.resize(high, np.size(sizes))
