# SPDX-License-Identifier: GPL-2.0-or-later
# Python adaptation of R's discrete quantile search for pyqcc 0.6.3, 2026-12-11.
# qDiscrete_search.h: Copyright 2000–2024 The R Core Team, 2005–2021 The R Foundation.
# qpois.c: Copyright 1998 Ross Ihaka, 1999–2021 The R Core Team.
"""Discrete Poisson bounds for count charts, with explicit lower/upper tails."""

from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor, inf, isclose, isfinite, nan, sqrt
from sys import float_info

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammainc, gammaincc, ndtri

from .._mathlib import extended_exp
from ..constants import ConstantMode
from ._chisq import _pgamma


def _large_poisson_masses(k: int, mu: Decimal) -> tuple[Decimal, Decimal]:
    """Unnormalized Poisson CDF and survival via the gamma integral.

    x = k + u*sqrt(k) keeps the gamma peak of unit width at every count.
    At the large shapes used here, extending 18 standardized units beyond
    either the peak or the target makes truncation negligible in both tails.
    """
    scale = Decimal(k).sqrt()
    z = (mu - k) / scale
    end = abs(z) + 18

    def integrate(left, right):
        panels = ceil(right - left)
        half = (right - left) / (2 * panels)
        total = Decimal(0)
        for i in range(panels):
            mid = left + (2 * i + 1) * half
            base = 1 + mid / scale
            density = (k * base.ln() - mid * scale).exp()
            # (1 + u/sqrt(k))*g'(u) = -u*g(u). Integrate its Taylor series
            # about the panel midpoint; only even powers contribute.
            prev, coef, average = Decimal(0), Decimal(1), Decimal(1)
            small = 0
            for j in range(1, 201):
                prev, coef = (
                    coef,
                    -half * ((mid + (j - 1) / scale) * coef + half * prev) / (j * base),
                )
                if j % 2 == 0:
                    term = coef / (j + 1)
                    average += term
                    small = (
                        small + 1 if abs(term) < abs(average) * Decimal("1e-40") else 0
                    )
                    if small == 2:
                        break
            total += average * density
        return total * 2 * half

    # P(X <= k) = Q(k + 1, mu), the upper gamma tail.
    return integrate(z, end), integrate(-end, z)


def _compare_poisson_tail(
    k: int, mean: float, probability: Fraction, upper: bool
) -> bool:
    """Compare at a CDF jump using probabilities relative to P(X=k).

    Scaling removes exp(-mean) and k! even when both exceed binary64 range.
    The successive terms decrease geometrically away from the mode.
    """
    mu = Decimal.from_float(mean)
    with localcontext(Context(prec=64)):
        if k >= 1_000_000:
            below, above = _large_poisson_masses(k, mu)
        else:
            term = below = Decimal(1)
            for i in range(k, 0, -1):
                term = term * i / mu
                previous = below
                below += term
                if below == previous:
                    break
            term, above = Decimal(1), Decimal(0)
            i = k
            while True:
                i += 1
                term = term * mu / i
                previous = above
                above += term
                if above == previous:
                    break
        total = (below + above) * probability.numerator
        if upper:
            return above * probability.denominator <= total
        return below * probability.denominator >= total


@lru_cache(maxsize=1024)
def _quantile(
    p: float | Fraction, mean: float, upper: bool, mode: ConstantMode
) -> float:
    if not isfinite(mean) or mean < 0 or not 0 <= p <= 1:
        return nan
    if mean == 0 or p == (1 if upper else 0):
        return 0.0
    if p == (0 if upper else 1):
        return inf

    # R Mathlib qDiscrete_search.h adjusts the target for left continuity.
    # Its upper-tail search uses a strict comparison; limits.c calls qpois
    # with lower-tail probabilities for both bounds.
    target = float(p)
    fuzz = 8 * float_info.epsilon
    if mode == "qcc" and (not upper or 1 - p > 4 * fuzz):
        target *= 1 + fuzz if upper else 1 - fuzz

    def reached(k: float) -> bool:
        if k < 0:
            return False
        shape = float(k + 1)
        if mode == "qcc":
            # R's ppois(k, mean) evaluates the opposite gamma tail.
            value = _pgamma(mean, shape, False, lower_tail=upper)
            if value < float_info.min / float_info.epsilon:
                value = extended_exp(_pgamma(mean, shape, True, lower_tail=upper))
            return value < target if upper else value >= target
        value = gammainc(shape, mean) if upper else gammaincc(shape, mean)
        if k < 2**53 and isclose(value, target, rel_tol=1e-13):
            return _compare_poisson_tail(int(k), mean, Fraction(p), upper)
        return value <= target if upper else value >= target

    z = float(ndtri(float(p))) * (-1 if upper else 1)
    guess = max(0, round(mean + sqrt(mean) * z + (z * z - 1) / 6))
    if mean >= 1e38:
        # Every binary64 input probability is within 39 standard deviations.
        # Here even this full quantile range rounds to a single count.
        return mean
    if mode == "qcc" and guess >= 1e15 - sqrt(mean) * 40:
        # R stops its coarse search at relative precision 1e-15, sometimes
        # before reaching a unit increment (even for representable integers).
        y = float(guess)
        step = floor(y / 64)
        while True:
            if reached(y):
                while y > 0 and reached(y - step):
                    y = max(0, y - step)
            else:
                while not reached(y + step):
                    y += step
                if step == 1:
                    y += step
            next_step = max(1, floor(step / 8))
            if step == 1 or next_step <= y * 1e-15:
                return float(y)
            step = next_step
    stride = 1
    if reached(guess):
        high = guess
        low = high - stride
        while low >= 0 and reached(low):
            high = low
            stride *= 2
            low = high - stride
        low = max(-1, low)
    else:
        low = guess
        high = low + stride
        while not reached(high):
            low = high
            stride *= 2
            high = low + stride
    while high - low > 1:
        mid = (low + high) // 2
        if reached(mid):
            high = mid
        else:
            low = mid
    return float(high)


def poisson_quantile(
    p: float | Fraction,
    means: ArrayLike,
    *,
    upper: bool = False,
    mode: ConstantMode = "qcc",
) -> NDArray[np.float64]:
    """Invert one probability for an array of means, retaining endpoint values."""
    values = np.asarray(means, dtype=float)
    result = np.fromiter(
        (_quantile(p, float(mean), upper, mode) for mean in values.flat),
        dtype=float,
        count=values.size,
    )
    return result.reshape(values.shape)
