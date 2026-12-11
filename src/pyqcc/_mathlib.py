# SPDX-License-Identifier: GPL-2.0-or-later
# Log-gamma correction adapted from R Mathlib lgamma.c and lgammacor.c.
# Copyright 1998 Ross Ihaka; 2000–2021 The R Core Team; 2004–2015 R Foundation.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
# See charts/GPL-2.txt and https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/.
"""Elementary operations shared by the numerical R-compatibility paths."""

from decimal import Context, Decimal
from functools import lru_cache
from math import factorial, frexp, inf, ldexp, log

_CONTEXT = Context(prec=50)


def r_log1p(x: float) -> float:
    """Accurately round log(1+x) at the gamma CDF's Newton stopping test."""
    if abs(x) < 2**-54:
        return x
    return float(_CONTEXT.ln(_CONTEXT.add(Decimal(1), Decimal.from_float(x))))


@lru_cache(maxsize=8192)
def extended_exp(x: float) -> float:
    """Evaluate exp through a 64-bit significand before rounding to binary64.

    The extra rounding step is significant for R Mathlib's iterative probability
    limits on the Windows reference build. Decimal operations have their own
    context so caller precision settings cannot affect the control limits.
    """
    if x < -746:
        return 0.0
    if x > 710:
        return inf
    value = _CONTEXT.exp(Decimal.from_float(x))
    approximate = float(value)
    if approximate == 0 or approximate == inf:
        return approximate
    shift = 64 - frexp(approximate)[1]
    significand = (
        _CONTEXT.multiply(value, Decimal(1 << shift))
        if shift >= 0
        else _CONTEXT.divide(value, Decimal(1 << -shift))
    )
    return ldexp(float(round(significand)), -shift)


@lru_cache(maxsize=1024)
def half_integer_lgamma(a: float) -> float:
    """R's lgamma for positive integer and half-integer shapes."""
    if a <= 10:
        if a.is_integer():
            return log(factorial(int(a) - 1))
        # Gamma(1/2), rounded after high-precision evaluation.
        value = 1.772453850905516027298167483341145
        for j in range(int(a)):
            value *= 0.5 + j
        return log(value)
    if a > 1e17:
        return a * (log(a) - 1)
    value = 0.91893853320467274178032973640562 + (a - 0.5) * log(a) - a
    if a <= 4934720:
        # R's Chebyshev correction for the Stirling approximation (Clenshaw).
        x = (10 / a) ** 2 * 2 - 1
        current = previous = previous2 = 0.0
        for coef in (
            6.221098041892605e-14,
            -1.8091294755724942e-11,
            9.81082564692473e-9,
            -1.3849481760675638e-5,
            0.16663894804518632,
        ):
            previous2, previous = previous, current
            current = x * 2 * previous - previous2 + coef
        value += (current - previous2) * 0.5 / a
    return value
