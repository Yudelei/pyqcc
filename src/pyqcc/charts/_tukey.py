# SPDX-License-Identifier: GPL-2.0-or-later
# Adapted from R Mathlib qtukey.c, ptukey.c and pnorm.c (R 4.6).
# Copyright (C) 1998 Ross Ihaka, 2000–2024 The R Core Team, 2003 The R Foundation.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
# Initial approximation based in part on AS 70 (C) 1974 Royal Statistical Society.
# See GPL-2.txt distributed alongside this module.
"""Normal range quantiles with the integration and stopping rules of R Mathlib.

qcc calls qtukey(p, n, 1e100), for which R takes its infinite-df branch.
Only the single-range, lower-tail, infinite-df case is needed here.
Sources: https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/qtukey.c
and https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/ptukey.c
"""

from functools import lru_cache
from itertools import repeat
from math import fma, inf, log, nan, sqrt, sumprod, trunc

import numpy as np

from .._mathlib import extended_exp as _exp
from .._mathlib import r_log1p

# Rounded-to-double 12-point Gauss–Legendre nodes and weights. Generating
# weights numerically can shift the saturated CDF by an ulp in the far tail.
_POS_NODES = (
    0.9815606342467192,
    0.9041172563704749,
    0.7699026741943047,
    0.5873179542866175,
    0.3678314989981802,
    0.1252334085114689,
)
_POS_WEIGHTS = (
    0.04717533638651183,
    0.10693932599531843,
    0.16007832854334623,
    0.20316742672306592,
    0.23349253653835481,
    0.24914704581340277,
)
_NODES = tuple(-x for x in _POS_NODES) + _POS_NODES[::-1]
_WEIGHTS = _POS_WEIGHTS + _POS_WEIGHTS[::-1]

# Cody's rational approximants as evaluated by pnorm_both. A one-ulp
# difference in the normal CDF can change qtukey's extreme-tail iterates.
_CENTER_NUM = (
    0.065682337918207449113,
    2.2352520354606839287,
    161.02823106855587881,
    1067.6894854603709582,
    18154.981253343561249,
)
_CENTER_DEN = (
    1.0,
    47.20258190468824187,
    976.09855173777669322,
    10260.932208618978205,
    45507.789335026729956,
)
_MIDDLE_NUM = (
    1.0765576773720192317e-8,
    0.39894151208813466764,
    8.8831497943883759412,
    93.506656132177855979,
    597.27027639480026226,
    2494.5375852903726711,
    6848.1904505362823326,
    11602.651437647350124,
    9842.7148383839780218,
)
_MIDDLE_DEN = (
    1.0,
    22.266688044328115691,
    235.38790178262499861,
    1519.377599407554805,
    6485.558298266760755,
    18615.571640885098091,
    34900.952721145977266,
    38912.003286093271411,
    19685.429676859990727,
)
_TAIL_NUM = (
    0.02307344176494017303,
    0.21589853405795699,
    0.1274011611602473639,
    0.022235277870649807,
    0.001421619193227893466,
    2.9112874951168792e-5,
)
_TAIL_DEN = (
    1.0,
    1.28426009614491121,
    0.468238212480865118,
    0.0659881378689285515,
    0.00378239633202758244,
    7.29751555083966205e-5,
)


def _poly(coefficients: tuple[float, ...], x: float) -> float:
    value = coefficients[0]
    for coefficient in coefficients[1:]:
        value = value * x + coefficient
    return value


def _normal_cdf(x: float, log_p: bool = False) -> float:
    """Lower-tail pnorm for the range CDF and the gamma asymptotic expansion."""
    y = abs(x)
    if y <= 0.67448975:
        p = 0.5 + x * _poly(_CENTER_NUM, x * x) / _poly(_CENTER_DEN, x * x)
        return log(p) if log_p else p
    if y <= sqrt(32):
        scale = _poly(_MIDDLE_NUM, y) / _poly(_MIDDLE_DEN, y)
    else:
        u = 1 / (x * x)
        scale = (
            0.398942280401432678 - u * _poly(_TAIL_NUM, u) / _poly(_TAIL_DEN, u)
        ) / y
    coarse = trunc(16 * y) / 16
    correction = (y - coarse) * (y + coarse)
    if log_p and x <= 0:
        return -0.5 * coarse**2 - 0.5 * correction + log(scale)
    tail = _exp(-0.5 * coarse**2) * _exp(-0.5 * correction) * scale
    if log_p:
        return r_log1p(-tail)
    return 1 - tail if x > 0 else tail


def _count_power(base: float, exponent: float) -> float:
    """Use repeated squaring when the treatment count is an integer."""
    if not isinstance(exponent, int):
        return base**exponent
    result = 1.0
    while exponent:
        if exponent & 1:
            result = result * base
        exponent >>= 1
        if exponent:
            base = base * base
    return result


def _hartley_cdf(width: float, n: float) -> float:
    """Integrate Hartley's normal range probability using R's cutoffs."""
    if width <= 0:
        return 0.0
    if width >= 16:
        return 1.0
    half = width / 2
    central = 2 * _normal_cdf(half) - 1
    central_mass = _count_power(central, n) if central >= _exp(-50 / n) else 0.0
    terms = []
    intervals = 2 if width > 3 else 3
    step = (8 - half) / intervals
    scale = step * n * 0.398942280401432678
    cutoff = _exp(-30 / (n - 1))
    for i in range(intervals):
        midpoint = fma(i + 0.5, step, half)
        for node, weight in zip(_NODES, _WEIGHTS):
            v = midpoint + (step / 2) * node
            square = v * v
            if square > 60:
                break
            mass = _normal_cdf(v) - _normal_cdf(v - width)
            if mass >= cutoff:
                terms.append((weight * _exp(-0.5 * square)) * _count_power(mass, n - 1))
    # Mathlib accumulates the integral at extended precision before combining
    # it with the (separately rounded) central mass.
    integral = sumprod(terms, repeat(scale, len(terms)))
    probability = central_mass + integral
    return min(probability, 1.0) if probability > _exp(-30.0) else 0.0


def _initial_quantile(p: float, n: float) -> float:
    # Odeh–Evans starting approximation, specialized to infinite df.
    tail = 0.5 - 0.5 * p
    z = sqrt(log(1 / (tail * tail)))
    numerator = (
        ((-0.0000453642210148 * z - 0.204231210125) * z - 0.342242088547) * z - 1
    ) * z + 0.322232421088
    denominator = (
        ((0.0038560700634 * z + 0.103537752850) * z + 0.531103462366) * z
        + 0.588581570495
    ) * z + 0.0993484626060
    t = z + numerator / denominator
    return t * ((0.8832 - 0.2368 * t) * log(n - 1) + 1.4142)


@lru_cache(maxsize=512)
def qcc_range_quantile(p: float, n: float) -> float:
    """Reproduce qtukey's secant iterates, including nonconvergent tails."""
    if not np.isfinite(n) or n < 2:
        return nan
    if float(n).is_integer():
        n = int(n)
    if p == 0 or p == 1:
        return 0.0 if p == 0 else inf
    previous = _initial_quantile(p, n)
    prev_error = _hartley_cdf(previous, n) - p
    current = max(previous - 1, 0.0) if prev_error > 0 else previous + 1
    error = _hartley_cdf(current, n) - p
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(49):
            # IEEE division preserves R's behavior on flat sections of the CDF.
            estimate = current - np.divide(
                error * (current - previous), error - prev_error
            )
            if np.isnan(estimate):
                return nan
            estimate = max(0.0, float(estimate))
            if abs(estimate - current) < 1e-4:
                return estimate
            previous, current = current, estimate
            prev_error, error = error, _hartley_cdf(current, n) - p
    return current
