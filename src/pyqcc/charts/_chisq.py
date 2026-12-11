# SPDX-License-Identifier: GPL-2.0-or-later
# Adapted from R Mathlib qgamma.c, pgamma.c, lgamma.c and lgammacor.c (R 4.6).
# Copyright 1998 Ross Ihaka; 2000–2021 R Core Team; 2004–2015 R Foundation;
# 2005–2006 Morten Welinder. See GPL-2.txt and https://svn.r-project.org/R/.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
"""Lower-tail qchisq for the integer degrees of freedom of an S chart."""

from decimal import Context, Decimal
from functools import lru_cache
from math import inf, isfinite, isnan, log, nan, sqrt
from sys import float_info

from .._mathlib import extended_exp as exp
from .._mathlib import half_integer_lgamma
from .._mathlib import r_log1p as _log1p
from ._normal import qcc_normal_quantile
from ._poisson import dpois_raw
from ._tukey import _normal_cdf

_EPS = float_info.epsilon
_LN2 = log(2)
_LOG_CONTEXT = Context(prec=55)
_DECIMAL_LN2 = _LOG_CONTEXT.ln(Decimal(2))


def _expm1(x: float) -> float:
    """Keep the small upper-tail complement accurate in binary64."""
    if abs(x) < 2**-54:
        return x
    return float(
        _LOG_CONTEXT.subtract(_LOG_CONTEXT.exp(Decimal.from_float(x)), Decimal(1))
    )


def _lower_cf(y: float, denominator: float) -> float:
    """Continued fraction for the fractional term in the upper gamma tail."""
    initial = y / denominator
    if abs(y - 1) < abs(denominator) * _EPS:
        return initial
    a1, b1, a2, b2 = 0.0, 1.0, y, denominator
    previous = -1.0
    for i in range(1, 200001, 2):
        y -= 1
        denominator += 2
        a1, b1 = denominator * a2 + i * y * a1, denominator * b2 + i * y * b1
        y -= 1
        denominator += 2
        a2, b2 = (
            denominator * a1 + (i + 1) * y * a2,
            denominator * b1 + (i + 1) * y * b2,
        )
        if b2 > 2**256:
            a1, b1, a2, b2 = (v / 2**256 for v in (a1, b1, a2, b2))
        if b2:
            f = a2 / b2
            if abs(f - previous) <= _EPS * max(min(1, initial), abs(f)):
                return f
            previous = f
    return previous


def _log1pmx(x: float) -> float:
    """R log(1+x)-x, including its cancellation-free branch near zero."""
    if x < -0.79149064 or x > 1:
        return _log1p(x) - x
    r = x / (2 + x)
    y = r * r
    if abs(x) < 0.01:
        return r * ((((2 / 9 * y + 2 / 7) * y + 2 / 5) * y + 2 / 3) * y - x)
    # logcf(y, 3, 2). Here y <= 0.43, so the fraction converges before
    # the numerator and denominator require rescaling.
    c1, c2, c4 = 4.0, 5.0, 7.0
    a1, b1 = 5.0, 3 * (5 - 3 * y)
    a2, b2 = 35 - 4 * y, 7 * b1 - 12 * y
    while abs(a2 * b1 - a1 * b2) > abs(1e-14 * b1 * b2):
        c3 = c2 * c2 * y
        c2, c4 = c2 + 2, c4 + 2
        a1, b1 = c4 * a2 - c3 * a1, c4 * b2 - c3 * b1
        c3 = c1 * c1 * y
        c1, c4 = c1 + 2, c4 + 2
        a2, b2 = c4 * a1 - c3 * a2, c4 * b1 - c3 * b2
    return r * (2 * y * (a2 / b2) - x)


_COEFS_A = (
    2 / 3,
    -4 / 135,
    8 / 2835,
    16 / 8505,
    -8992 / 12629925,
    -334144 / 492567075,
    698752 / 1477701225,
)
_COEFS_B = (
    1 / 12,
    1 / 288,
    -139 / 51840,
    -571 / 2488320,
    163879 / 209018880,
    5246819 / 75246796800,
    -534703531 / 902961561600,
)


def _central_gamma(x: float, a: float, log_p: bool, lower_tail: bool) -> float:
    """R's Poisson asymptotic expansion for a large shape near its mean."""
    shape = a - 1
    delta = x - shape
    pt = -_log1pmx(delta / shape)
    z = sqrt(2 * shape * pt)
    if delta < 0:
        z = -z
    term1 = integral1 = sqrt(shape)
    term2 = integral2 = z
    residual = 0.0
    scale, scale_term = shape, 1.0
    for i, (ca, cb) in enumerate(zip(_COEFS_A, _COEFS_B, strict=True), start=1):
        residual += integral1 * ca
        residual += integral2 * cb
        term1 *= pt / i
        term2 *= 2 * pt / (2 * i + 1)
        integral1 = integral1 / shape + term1
        integral2 = integral2 / shape + term2
        scale += scale_term * cb
        scale_term /= shape
    correction = (-residual if lower_tail else residual) / scale
    if not lower_tail:
        z = -z
    density = 0.398942280401432678 * exp(-0.5 * z * z)
    if not log_p:
        return _normal_cdf(z) + correction * density
    log_cdf = _normal_cdf(z, log_p=True)
    if z < -10:
        # Mills ratio; exp(log_cdf) can underflow in this tail.
        term = total = -1 / z
        i = 1
        while True:
            term *= -i / (z * z)
            total += term
            if abs(term) <= _EPS * total:
                break
            i += 2
        ratio = 1 / total
    else:
        ratio = density / exp(log_cdf)
    return log_cdf + _log1p(correction * ratio)


def _log_complement(log_prob: float) -> float:
    if log_prob == 0:
        return -inf
    return log(-_expm1(log_prob)) if log_prob > -_LN2 else _log1p(-exp(log_prob))


def _pgamma(x: float, a: float, log_p: bool, lower_tail: bool = True) -> float:
    if x == inf:
        return (0.0 if log_p else 1.0) if lower_tail else (-inf if log_p else 0.0)
    if isnan(x):
        return nan
    if x <= 0:
        return (-inf if log_p else 0.0) if lower_tail else (0.0 if log_p else 1.0)
    if x < 1:
        total, coefficient, n = 0.0, a, 0
        while True:
            n += 1
            coefficient *= -x / n
            term = coefficient / (a + n)
            total += term
            if abs(term) <= _EPS * abs(total):
                break
        if not lower_tail:
            # R's small-x upper tail combines (1+total)*(1+expm1(lf2))
            # without the cancellation of one minus a rounded lower tail.
            lf2 = a * log(x) - half_integer_lgamma(a + 1)
            if log_p:
                return _log_complement(_log1p(total) + lf2)
            if abs(lf2) >= _LN2:
                offset = exp(lf2) - 1
            else:
                # The reference math library uses base-two range reduction
                # for expm1 on this interval. Keep the rounded base-two
                # exponent and evaluate 2^r - 1 without cancellation.
                exponent = Decimal.from_float(lf2 / _LN2)
                value = _LOG_CONTEXT.exp(_LOG_CONTEXT.multiply(exponent, _DECIMAL_LN2))
                offset = float(_LOG_CONTEXT.subtract(value, Decimal(1)))
            return -(total + offset + total * offset)
        if a > 1:
            factor = dpois_raw(a, x, log_p)
            factor = factor + x if log_p else factor * exp(x)
        else:
            factor = (
                a * log(x) - half_integer_lgamma(a + 1)
                if log_p
                else x**a / exp(half_integer_lgamma(a + 1))
            )
        return _log1p(total) + factor if log_p else (1 + total) * factor

    if a > 1:
        density = dpois_raw(a - 1, x, log_p)
    elif x > abs(a - 1) * (_LN2 * float_info.max_exp / _EPS):
        exponent = -x - half_integer_lgamma(a)
        density = exponent if log_p else exp(exponent)
    else:
        d = dpois_raw(a, x, log_p)
        density = d + log(a / x) if log_p else d * (a / x)
    if x <= a - 1 and x < 0.8 * (a + 50):
        term = total = x / a
        k = a
        while term > total * _EPS:
            k += 1
            term *= x / k
            total += term
        tail = log(total) + density if log_p else total * density
        if lower_tail:
            return tail
        return _log_complement(tail) if log_p else 1 - tail
    if a - 1 < x and a < 0.8 * (x + 50):
        if a < 1:
            factor = 1.0 if x * _EPS > 1 - a else _lower_cf(a, x - (a - 1)) * x / a
            tail = log(factor) + density if log_p else factor * density
        else:
            y, total, term = a - 1, 0.0, 1.0
            while y >= 1 and term > total * _EPS:
                term *= y / x
                total += term
                y -= 1
            if y != int(y):
                total += term * _lower_cf(y, x + 1 - y)
            tail = _log1p(total) + density if log_p else (1 + total) * density
        if not lower_tail:
            return tail
        return _log_complement(tail) if log_p else 1 - tail
    return _central_gamma(x, a, log_p, lower_tail)


@lru_cache(maxsize=512)
def qcc_chisq_quantile(p: float, df: int) -> float:
    """AS 91 chi-square initial estimate and refinement used by R qgamma."""
    if p == 0 or p == 1:
        return 0.0 if p == 0 else inf
    if not 0 < p < 1 or df < 0:
        return nan
    if df == 0:
        return 0.0
    a, c = 0.5 * df, 0.5 * df - 1
    g = half_integer_lgamma(a)
    lp = log(p)
    if df < -1.24 * lp:
        ch = exp(((log(a) + g) + lp) / a + _LN2)
    else:
        fraction = 2 / (9 * df)
        base = qcc_normal_quantile(p) * sqrt(fraction) + 1 - fraction
        # The reference build evaluates pow(base, 3) by two multiplications.
        ch = df * (base * base * base)
        if ch > 2.2 * df + 6:
            ch = -2 * (_log1p(-p) - c * log(0.5 * ch) + g)
    iterations = 1
    if ch < 5e-7 or p > 1 - 1e-14 or p < 1e-100:
        iterations = 20
    else:
        original = ch
        s6 = (120 + c * (346 + 127 * c)) * (1 / 5040)
        for _ in range(1000):
            previous = ch
            x = 0.5 * ch
            delta = p - _pgamma(x, a, False)
            if ch <= 0 or not isfinite(delta):
                ch, iterations = original, 27
                break
            t = delta * exp(a * _LN2 + g + x - c * log(ch))
            b = t / ch
            h = 0.5 * t - b * c
            s1 = (210 + h * (140 + h * (105 + h * (84 + h * (70 + 60 * h))))) * (
                1 / 420
            )
            s2 = (420 + h * (735 + h * (966 + h * (1141 + 1278 * h)))) * (1 / 2520)
            s3 = (210 + h * (462 + h * (707 + 932 * h))) * (1 / 2520)
            s4 = (252 + h * (672 + 1182 * h) + c * (294 + h * (889 + 1740 * h))) * (
                1 / 5040
            )
            s5 = (84 + 2264 * h + c * (1175 + 606 * h)) * (1 / 2520)
            ch += t * (
                1
                + 0.5 * t * s1
                - b * c * (s1 - b * (s2 - b * (s3 - b * (s4 - b * (s5 - b * s6)))))
            )
            if abs(previous - ch) < 5e-7 * ch:
                break
            if abs(previous - ch) > 0.1 * ch:
                ch = (0.9 if ch < previous else 1.1) * previous
    if ch == 0:
        ch = float_info.min
        if _pgamma(ch / 2, a, True) > lp * (1 + 1e-7):
            return 0.0
    cdf = _pgamma(ch / 2, a, True)
    if cdf == -inf:
        return 0.0
    for i in range(iterations):
        residual = cdf - lp
        if abs(residual) < abs(1e-15 * lp):
            break
        if a < 1:
            density = dpois_raw(a, ch / 2, True) + log(a / ch)
        else:
            density = dpois_raw(a - 1, ch / 2, True) - _LN2
        if density == -inf:
            break
        candidate = ch - residual * exp(cdf - density)
        new_cdf = _pgamma(candidate / 2, a, True)
        error = abs(new_cdf - lp)
        if error > abs(residual) or (i and error == abs(residual)):
            break
        ch, cdf = candidate, new_cdf
    return ch
