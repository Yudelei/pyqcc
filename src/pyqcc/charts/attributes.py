# SPDX-License-Identifier: GPL-2.0-or-later
# Discrete quantile conventions adapted for pyqcc 0.6.3, 2026-12-11.
# qgeom.c: Copyright 1998 Ross Ihaka, 2000–2016 The R Core Team, 2004–2016 The R Foundation.
# qDiscrete_search.h: Copyright 2000–2024 The R Core Team, 2005–2021 The R Foundation.
"""Attribute control charts following the count and exposure conventions of qcc 2.7."""

from collections.abc import Sequence
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from typing import Unpack
from warnings import warn

import numpy
from numpy.typing import ArrayLike
from scipy.stats import binom

from .._data import as_float_array, observation_matrix
from .._mathlib import r_log1p
from ..constants import ConstantMode, _validate_mode
from ..results import ControlChartResult
from ..rules import Rules, evaluate_rules
from ..stats import _r_sum, _row_means
from ._beta import binomial_tail
from ._poisson_quantile import poisson_quantile
from .measurement import ShewhartOptions, _labels, _limit_parameter, _specified_limits


def _phase(data, sizes, kind, mode):
    matrix = observation_matrix(data)
    if sizes is None:
        if kind not in ("c", "g"):
            raise ValueError(f"sample sizes must be given for a {kind} chart")
        sizes = numpy.count_nonzero(~numpy.isnan(matrix), axis=1)
    counts = numpy.atleast_1d(as_float_array(sizes))
    if counts.ndim != 1 or len(counts) not in (1, len(matrix)):
        raise ValueError("sizes length doesn't match with data")
    counts = numpy.broadcast_to(counts, (len(matrix),))
    if kind == "c" and numpy.unique(counts).size != 1:
        raise ValueError("all sizes must be equal for a c chart")
    if mode == "exact":
        if numpy.any(~numpy.isfinite(counts) | (counts <= 0)):
            raise ValueError("sizes must be positive and finite in exact mode")
        if kind in ("p", "np") and numpy.any(counts != numpy.floor(counts)):
            raise ValueError("binomial sample sizes must be integers in exact mode")
    return matrix, counts, _attribute_statistics(kind, matrix, counts)


def _attribute_statistics(kind, matrix, sizes):
    values = matrix.ravel(order="F")
    if kind in ("p", "u"):
        if not len(sizes):
            return numpy.empty(0)
        length = max(len(values), len(sizes))
        return numpy.resize(values, length) / numpy.resize(sizes, length)
    return values


def _mean(values):
    # R mean() retains missing observations and corrects its first-pass mean.
    return numpy.nan if numpy.isnan(values).any() else _row_means(values[None, :])[0]


def _compact(values):
    """Drop a constant vector to a scalar as stats.np and sd.np do."""
    return values[0] if numpy.unique(values).size == 1 else values


def _fit(kind, matrix, sizes, stats):
    if kind == "g":
        mean = _mean(stats)
        probability = numpy.divide(1.0, mean)
        return mean, numpy.sqrt(1 - probability) / probability
    if kind == "c":
        mean = _mean(stats)
        return mean, numpy.sqrt(mean)
    total = _r_sum(matrix.ravel(order="F"))
    size = _r_sum(sizes)
    rate = numpy.divide(total, size)
    if kind == "u":
        products = numpy.resize(sizes, len(stats)) * stats
        center = numpy.divide(_r_sum(products), size)
        return center, numpy.sqrt(rate)
    if kind == "p":
        return rate, numpy.sqrt(rate * (1 - rate))
    return _compact(sizes * rate), _compact(numpy.sqrt(sizes * rate * (1 - rate)))


def _exact_geometric_pair(probability, confidence):
    """Invert both survival probabilities, including exact integer CDF jumps."""
    if probability == 1:
        return 0.0, 0.0
    if not 0 < probability < 1:
        return numpy.nan, numpy.nan
    chance = Decimal.from_float(float(probability))
    confidence = Decimal.from_float(float(confidence))
    # Preserve small probabilities in 1-p and small central intervals around 1/2.
    with localcontext(
        Context(prec=max(80, 50 - min(chance.adjusted(), confidence.adjusted())))
    ):
        tail = (1 - confidence) / 2
        failure = 1 - chance
        log_failure = failure.ln()
        bounds = []
        for survival in (1 - tail, tail):
            periods = survival.ln() / log_failure
            if periods > 2**53:
                bounds.append(float(periods - 1))
                continue
            k = int(periods)
            # Logarithms can round to either side of an integer. The defining
            # CDF inequality resolves equality at the candidate count.
            bounds.append(float(k - (failure**k <= survival)))
        return bounds


def _geometric_limits(center, conf, mode):
    """Limits on qcc's waiting-count scale. Sizes and supplied sigma are unused."""
    center = numpy.atleast_1d(numpy.asarray(center, dtype=float))
    with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
        probability = 1 / center
        if conf >= 1:
            warn(
                "The geometric distribution is quite skewed; "
                "consider using confidence_level for probability limits.",
                UserWarning,
                stacklevel=3,
            )
            width = conf * numpy.sqrt(1 - probability) / probability
            return numpy.maximum(0, center - width), center + width
        if not 0 < conf < 1:
            raise ValueError("invalid conf for geometric limits")

        tail = (1 - conf) / 2
        if mode == "exact":
            return numpy.asarray(
                [_exact_geometric_pair(p, conf) for p in probability]
            ).T
        # R Mathlib qgeom returns failures before success. Its inverse CDF
        # subtracts 1e-12 before the ceiling for left continuity.
        valid = (probability > 0) & (probability <= 1)
        # A one-ULP log error can move a large integer quantile by a full count.
        log_failure = numpy.array(
            [
                r_log1p(-float(p)) if keep else numpy.nan
                for p, keep in zip(probability, valid, strict=True)
            ]
        )
        bounds = []
        for log_survival in (r_log1p(-tail), r_log1p(-(1 - tail))):
            rounded = numpy.ceil(log_survival / log_failure - 1 - 1e-12)
            quantile = numpy.where(rounded > 0, rounded, 0.0)
            bounds.append(
                numpy.where(
                    valid, numpy.where(probability == 1, 0, quantile), numpy.nan
                )
            )
        return tuple(bounds)


_QUANTILE_FUZZ = 8 * numpy.finfo(float).eps  # R Mathlib qDiscrete_search.h


def _binomial_jump_reached(k: int, n: int, rate: float, target: Fraction) -> bool:
    """Compare the inclusive CDF to the exact dyadic target at a near jump."""
    success, denominator = rate.as_integer_ratio()
    failure = denominator - success
    if success == failure and 2 * k + 1 == n:
        return target <= Fraction(1, 2)

    # For large supports only visit the appreciable mass around k. Expressing
    # both sides in units of P(X=k) avoids factorials and tiny absolute PMFs.
    if n > 256:

        def relative_tail(j, a, b):
            term = total = Decimal(1)
            while j:
                term = term * (j * b) / ((n - j + 1) * a)
                previous = total
                total += term
                if total == previous:
                    break
                j -= 1
            return total

        with localcontext(Context(prec=64)):
            below = relative_tail(k, success, failure)
            above = relative_tail(n - k, failure, success) - 1
            lhs = below * (target.denominator - target.numerator)
            rhs = above * target.numerator
            if abs(lhs - rhs) > max(lhs, rhs) * Decimal("1e-48"):
                return lhs > rhs

    # An actual tie is inclusive. Integer arithmetic also distinguishes its
    # adjacent binary64 confidence levels without applying a probability fuzz.
    complement = k > n - k - 1
    if complement:
        success, failure = failure, success
        k = n - k - 1
        target = 1 - target
    term = total = failure**n
    for i in range(k):
        term = term * (n - i) * success // ((i + 1) * failure)
        total += term
    lhs = total * target.denominator
    rhs = target.numerator << ((denominator.bit_length() - 1) * n)
    return lhs <= rhs if complement else lhs >= rhs


def _binomial_quantile(conf, sizes, rate, *, upper, mode="qcc"):
    """Invert the requested tail directly, including R's left-continuity fuzz."""
    n, inverse = numpy.unique(numpy.rint(sizes), return_inverse=True)
    if not 0 <= rate <= 1:
        return numpy.full(sizes.shape, numpy.nan)
    valid = numpy.isfinite(n) & (n >= 0)
    low = numpy.full(n.shape, -1.0)
    high = numpy.where(valid, n, 0.0)
    # Inverting 1-tail rounds away small upper tails. Search on the survival
    # function itself, as limits.np calls qbinom(..., lower.tail=FALSE).
    target = (1 - conf) / 2
    if mode == "qcc":
        target *= 1 + _QUANTILE_FUZZ if upper else 1 - _QUANTILE_FUZZ
    else:
        confidence = Fraction.from_float(float(conf))
        cdf_target = (1 + confidence if upper else 1 - confidence) / 2
    while True:
        mid = numpy.floor(low + (high - low) * 0.5)
        active = (low < mid) & (mid < high)
        if not active.any():
            break
        if mode == "qcc":
            probabilities = numpy.zeros(n.shape)
            probabilities[active] = [
                binomial_tail(k, size, rate, upper=upper)
                for k, size in zip(mid[active], n[active], strict=True)
            ]
            left = probabilities < target if upper else probabilities >= target
        else:
            probabilities = (binom.sf if upper else binom.cdf)(mid, n, rate)
            left = probabilities <= target if upper else probabilities >= target
            near = numpy.isclose(probabilities, target, rtol=1e-12, atol=0)
            for i in numpy.flatnonzero(active & near):
                left[i] = _binomial_jump_reached(
                    int(mid[i]), int(n[i]), rate, cdf_target
                )
        high = numpy.where(active & left, mid, high)
        low = numpy.where(active & ~left, mid, low)
    return numpy.where(valid, high, numpy.nan)[inverse]


def _compact_limits(kind, center, sizes, conf, mode):
    """Return R's original two columns before extending them across chart points."""
    center = numpy.atleast_1d(numpy.asarray(center, dtype=float))
    if kind == "g":
        return _geometric_limits(center, conf, mode)
    if kind in ("u", "np") and numpy.unique(sizes).size == 1:
        sizes = sizes[:1]
    if kind in ("u", "p"):
        # Both R functions call a count-chart helper, then divide its matrix
        # column-major by sizes. Recycling can span the column boundary.
        n = max(len(center), len(sizes)) if len(center) and len(sizes) else 0
        means = numpy.resize(center, n) * numpy.resize(sizes, n)
        counts_kind = "np" if kind == "p" else "c"
        low, high = _compact_limits(counts_kind, means, sizes, conf, mode)
        if not len(low):
            return low, high
        if len(sizes) > 2 * len(low) and mode == "qcc":
            raise ValueError(f"limits.{kind}: dims do not match the length of sizes")
        denominators = numpy.resize(sizes, 2 * len(low))
        return low / denominators[: len(low)], high / denominators[len(low) :]
    tail = (1 - conf) / 2
    if kind == "c":
        if conf >= 1:
            width = conf * numpy.sqrt(center)
            return numpy.maximum(center - width, 0), center + width
        if mode == "exact":
            tail = (1 - Fraction(float(conf))) / 2
        low = poisson_quantile(tail, center, mode=mode)
        high = (
            poisson_quantile(1 - tail, center)
            if mode == "qcc"
            else poisson_quantile(tail, center, upper=True, mode=mode)
        )
        return low, high
    if not len(sizes) or not len(center):
        # qbinom(size, NaN) yields NaNs even when the fitted center was empty.
        empty = numpy.full(len(sizes), numpy.nan) if conf < 1 else numpy.empty(0)
        return empty, empty.copy()
    length = max(len(center), len(sizes))
    counts = numpy.resize(sizes, length)
    means = numpy.resize(center, length)
    rate = _mean(means / counts)
    if conf >= 1:
        width = conf * numpy.sqrt(rate * (1 - rate) * counts)
        return numpy.maximum(means - width, 0), numpy.minimum(means + width, counts)
    return (
        _binomial_quantile(conf, sizes, rate, upper=False, mode=mode),
        _binomial_quantile(conf, sizes, rate, upper=True, mode=mode),
    )


def _limits(kind, center, sizes, conf, npoints, mode):
    low, high = _compact_limits(kind, center, sizes, conf, mode)
    return numpy.resize(low, npoints), numpy.resize(high, npoints)


def _attribute_chart(
    kind: str,
    data: ArrayLike,
    sizes: ArrayLike | None,
    *,
    center: ArrayLike | None = None,
    std_dev: ArrayLike | None = None,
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
) -> ControlChartResult:
    _validate_mode(mode)
    conf = _limit_parameter(nsigmas, confidence_level, limits)
    with numpy.errstate(divide="ignore", invalid="ignore", over="ignore"):
        matrix, counts, stats = _phase(data, sizes, kind, mode)
        fitted_center, sigma = _fit(kind, matrix, counts, stats)
        if center is not None:
            fitted_center = center
        if std_dev is not None and not isinstance(std_dev, str):
            sigma = std_dev
        if newdata is None:
            if newsizes is not None or newlabels is not None:
                raise ValueError("newsizes and newlabels require newdata")
            monitor, new_counts, new_stats, new_labels = (), (), (), ()
            all_counts = counts
        else:
            monitor, new_counts, new_stats = _phase(newdata, newsizes, kind, mode)
            new_labels = _labels(newdata, newlabels, len(monitor), len(stats) + 1)
            all_counts = numpy.concatenate((counts, new_counts))
        npoints = len(stats) + len(new_stats)
        if limits is not None:
            lower, upper = _specified_limits(limits, npoints)
            source = "specified"
        else:
            lower, upper = _limits(kind, fitted_center, all_counts, conf, npoints, mode)
            source = "nsigmas" if conf >= 1 else "confidence_level"
    result = ControlChartResult(
        chart_type=kind,
        data=matrix,
        statistics=stats,
        sizes=counts,
        new_data=monitor,
        new_statistics=new_stats,
        new_sizes=new_counts,
        center=fitted_center,
        std_dev=sigma,
        lcl=lower,
        ucl=upper,
        std_dev_method="specified"
        if std_dev is not None and not isinstance(std_dev, str)
        else {
            "p": "binomial",
            "np": "binomial",
            "c": "poisson",
            "u": "poisson",
            "g": "geometric",
        }[kind],
        nsigmas=conf if conf >= 1 else None,
        confidence_level=conf if 0 < conf < 1 else None,
        limits_source=source,
        mode=mode,
        run_length=run_length,
        labels=_labels(data, labels, len(matrix), 1),
        new_labels=new_labels,
    )
    return result.with_violations(evaluate_rules(result, rules))


class _Options(ShewhartOptions, total=False):
    center: ArrayLike
    std_dev: ArrayLike


def p(
    data: ArrayLike, sizes: ArrayLike | None = None, **options: Unpack[_Options]
) -> ControlChartResult:
    """Chart fractions nonconforming from defect counts and inspected totals."""
    return _attribute_chart("p", data, sizes, **options)


def np(
    data: ArrayLike, sizes: ArrayLike | None = None, **options: Unpack[_Options]
) -> ControlChartResult:
    """Chart numbers nonconforming against binomial limits."""
    return _attribute_chart("np", data, sizes, **options)


def c(
    data: ArrayLike, sizes: ArrayLike | None = None, **options: Unpack[_Options]
) -> ControlChartResult:
    """Chart counts of nonconformities with equal inspection exposure in each phase."""
    return _attribute_chart("c", data, sizes, **options)


def u(
    data: ArrayLike, sizes: ArrayLike | None = None, **options: Unpack[_Options]
) -> ControlChartResult:
    """Chart nonconformities per inspection unit, allowing fractional exposure."""
    return _attribute_chart("u", data, sizes, **options)


def g(
    data: ArrayLike, sizes: ArrayLike | None = None, **options: Unpack[_Options]
) -> ControlChartResult:
    """Chart waiting counts between events with qcc's geometric limits.

    The calibration mean determines the success probability, 1 / center.
    Probability limits use the zero-based geometric quantiles returned by R.
    """
    return _attribute_chart("g", data, sizes, **options)
