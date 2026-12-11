# SPDX-License-Identifier: GPL-2.0-or-later
# Adapted from R Mathlib dpois.c, bd0.c and stirlerr.c by Catherine Loader,
# Morten Welinder and the R Core Team. Copyright (C) 2000–2025 The R Core Team.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
# https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/
"""Poisson kernel used by R's gamma CDF for integer/half-integer shapes."""

import math
from decimal import Context, Decimal, localcontext
from functools import lru_cache
from sys import float_info

from .._mathlib import extended_exp

_CONTEXT = Context(prec=80)


@lru_cache(maxsize=129)
def _log_parts(f: int) -> tuple[float, ...]:
    """Split log(f/1024) into short significands for compensated multiplication."""
    with localcontext(_CONTEXT):
        residual = (Decimal(f) / 1024).ln()
        parts = []
        for bits in (23, 23, 23, 24):
            exponent = math.frexp(float(residual))[1]
            quantum = Decimal(2) ** (exponent - bits)
            term = round(residual / quantum) * quantum
            parts.append(float(term))
            residual -= term
    return tuple(parts)


def _deviance(k: float, lam: float) -> tuple[float, float]:
    """Split k*log(k/lam) + lam - k into R's integer and fractional sums."""
    if k == lam:
        return 0.0, 0.0
    ratio = lam / k
    if math.isinf(ratio):
        return lam, 0.0
    mantissa, exponent = math.frexp(ratio)
    bucket = math.floor((mantissa - 0.5) * 256 + 0.5)
    f = math.floor(1024 / (0.5 + bucket / 256) + 0.5)
    try:
        scale = math.ldexp(f, -exponent - 10)
    except OverflowError:
        return math.inf, 0.0
    high = low = 0.0

    def add(term: float) -> None:
        nonlocal high, low
        integer = float(math.floor(term + 0.5))
        high += integer
        low += term - integer

    # Bucket scaling keeps |u| < 0.01, the polynomial branch of R's log1pmx.
    u = (lam * scale - k) / k
    r = u / (2 + u)
    y = r * r
    remainder = r * ((((2 / 9 * y + 2 / 7) * y + 2 / 5) * y + 2 / 3) * y - u)
    add(-k * remainder)
    if scale != 1:
        for a, b in zip(_log_parts(f), _log_parts(2048), strict=True):
            add(k * a)
            add(-k * b * exponent)
        add(lam)
        add(-lam * scale)
    return high, low


@lru_cache(maxsize=128)
def _stirling_error(k: float) -> float:
    # This kernel is called only with positive integer or half-integer k.
    if k <= 15:
        with localcontext(_CONTEXT):
            x = Decimal.from_float(float(k))
            pi = Decimal(
                "3.141592653589793238462643383279502884197169399375105820974944592307816"
            )
            if k.is_integer():
                factorial = Decimal(math.factorial(int(k)))
            else:
                m = int(k + 0.5)
                factorial = (
                    pi.sqrt() * math.factorial(2 * m) / (4**m * math.factorial(m))
                )
            return float(
                factorial.ln() - (x + Decimal("0.5")) * x.ln() + x - (2 * pi).ln() / 2
            )

    coefficients = (
        1 / 12,
        1 / 360,
        1 / 1260,
        1 / 1680,
        1 / 1188,
        691 / 360360,
        1 / 156,
    )
    order = next(
        (
            i
            for i, threshold in enumerate((15.7e6, 6180, 205, 86, 27, 23.5))
            if k > threshold
        ),
        6,
    )
    value = coefficients[order]
    for coefficient in reversed(coefficients[:order]):
        value = coefficient - value / (k * k)
    return value / k


def dpois_raw(k: float, lam: float, log_p: bool = False) -> float:
    """R Mathlib Poisson kernel, also defined at fractional counts."""
    k = float(k)
    if lam == 0 and k == 0:
        return 0.0 if log_p else 1.0
    if lam == 0 or not math.isfinite(lam) or k < 0 or not math.isfinite(k):
        return -math.inf if log_p else 0.0
    if k <= lam * float_info.min:
        return -lam if log_p else extended_exp(-lam)
    if lam < k * float_info.min:
        log_value = -lam + k * math.log(lam) - math.lgamma(k + 1)
        return log_value if log_p else extended_exp(log_value)
    high, low = _deviance(k, lam)
    low += _stirling_error(k)
    scale = math.tau * k
    if log_p:
        return -low - high - 0.5 * math.log(scale)
    return extended_exp(-low) * extended_exp(-high) / math.sqrt(scale)
