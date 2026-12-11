# SPDX-License-Identifier: GPL-2.0-or-later
# Integer-shape paths adapted from R Mathlib toms708.c and pbinom.c.
# Algorithm 708, A. R. DiDonato and A. H. Morris; R Core Team (see GPL-2.txt).
# pbinom.c: Copyright 1998 Ross Ihaka, 2000–2015 The R Core Team, 2004–2015 The R Foundation.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
"""Incomplete-beta tails for qcc binomial limits at discrete probability jumps.

Reference: https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/toms708.c
"""

from math import log, sqrt
from sys import float_info

from .._mathlib import extended_exp as exp

_EPS = 1e-15
_STIRLING = (
    0.0833333333333333,
    -0.00277777777760991,
    7.9365066682539e-4,
    -5.9520293135187e-4,
    8.37308034031215e-4,
    -0.00165322962780713,
)


def _alnrel(x):
    if abs(x) > 0.375:
        return log(1 + x)
    r = x / (x + 2)
    z = r * r
    top = ((-0.0178874546012214 * z + 0.405303492862024) * z - 1.29418923021993) * z + 1
    bottom = (
        (-0.0845104217945565 * z + 0.747811014037616) * z - 1.62752256355323
    ) * z + 1
    return r * 2 * (top / bottom)


def _rlog1(x):
    """TOMS 708 rational evaluation of x - log(1+x)."""
    if x < -0.39 or x > 0.57:
        return x - log(x + 0.5 + 0.5)
    if x < -0.18:
        h = (x + 0.3) / 0.7
        offset = 0.0566749439387324 - h * 0.3
    elif x > 0.18:
        h = x * 0.75 - 0.25
        offset = 0.0456512608815524 + h / 3
    else:
        h, offset = x, 0
    r = h / (h + 2)
    z = r * r
    num = (0.00620886815375787 * z - 0.224696413112536) * z + 0.333333333333333
    den = (0.354508718369557 * z - 1.27408923933623) * z + 1
    return z * 2 * (1 / (1 - r) - r * (num / den)) + offset


def _delta(b, x, c, t):
    """Stirling correction difference delta(b) - delta(a+b)."""
    power = 1.0
    series = [_STIRLING[0]]
    for coef in _STIRLING[1:]:
        power = x + x * x * power + 1
        series.append(coef * power)
    total = series.pop()
    for coef in reversed(series):
        total = total * t + coef
    return total * (c / b)


def _bcorr(a, b):
    a, b = min(a, b), max(a, b)
    h = a / b
    correction = _delta(b, 1 / (h + 1), h / (h + 1), (1 / b) ** 2)
    t = (1 / a) ** 2
    total = _STIRLING[-1]
    for coef in reversed(_STIRLING[:-1]):
        total = total * t + coef
    return total / a + correction


def _algdiv(a, b):
    # In all integer-parameter callers a <= b and b >= 8.
    h = a / b
    delta = _delta(b, 1 / (h + 1), h / (h + 1), 1 / (b * b))
    u, v = (b + (a - 0.5)) * _alnrel(h), a * (log(b) - 1)
    return delta - min(u, v) - max(u, v)


def _betaln(a, b):
    a, b = min(a, b), max(a, b)
    if a >= 8:
        corr = _bcorr(a, b)
        h = a / b
        u, v = -(a - 0.5) * log(h / (1 + h)), b * _alnrel(h)
        return log(b) * -0.5 + 0.918938533204673 + corr - min(u, v) - max(u, v)
    if a == 1 and b <= 2:
        return 0.0 if b == 1 else -log(2)
    prod = 1.0
    steps = int(a - 1)
    for _ in range(steps):
        a -= 1
        h = a / b
        prod *= (a if b > 1000 else h) / (h + 1.0)
    value = log(prod)
    if b >= 8:
        if b > 1000:
            value -= steps * log(b)
        return value + _algdiv(a, b)
    prod = 1.0
    while b > 1:
        b -= 1
        prod *= b / (a + b)
    return value + log(prod)


def _brcomp(a, b, x, y, delta, mu=0):
    """Scaled beta density factor used by both bfrac and bup."""
    if min(a, b) < 8:
        lx = _alnrel(-y) if y <= 0.375 else log(x)
        ly = _alnrel(-x) if x <= 0.375 else log(y)
        z = a * lx + b * ly - _betaln(a, b)
        if mu and z + mu > 0:
            return exp(float(mu)) * exp(z)
        return exp(mu + z)
    h = min(a, b) / max(a, b)
    x0, y0 = (h / (h + 1), 1 / (h + 1)) if a <= b else (1 / (h + 1), h / (h + 1))
    e = -delta / a
    u = e - log(x / x0) if abs(e) > 0.6 else _rlog1(e)
    e = delta / b
    v = e - log(y / y0) if abs(e) > 0.6 else _rlog1(e)
    return 0.398942280401433 * sqrt(b * x0) * exp(-(a * u + b * v)) * exp(-_bcorr(a, b))


def _bfrac(a, b, x, y, delta):
    factor = _brcomp(a, b, x, y, delta)
    if not factor:
        return 0.0
    c, c0, c1 = delta + 1, b / a, 1 / a + 1
    p, s, ratio = 1.0, a + 1, c1 / c
    an, bn, next_a, next_b = 0.0, 1.0, 1.0, c / c1
    for n in range(1, 1001):
        w = n * x * (b - n)
        t = n / a
        e = a / s
        alpha = p * (p + c0) * e * e * (w * x)
        e = (t + 1) / (c1 + t + t)
        beta = w / s + (n + e * (c + n * (y + 1)))
        p, s = t + 1, s + 2
        an, next_a = next_a, alpha * an + beta * next_a
        bn, next_b = next_b, alpha * bn + beta * next_b
        old, ratio = ratio, next_a / next_b
        if abs(ratio - old) <= (15 * _EPS) * ratio:
            break
        an, bn, next_a, next_b = an / next_b, bn / next_b, ratio, 1.0
    return factor * ratio


def _bpser(a, b, x):
    factor = exp(a * log(x) - _betaln(a, b)) / a
    if not factor or b == 1:
        return factor
    total, term = 0.0, 1.0
    for n in range(1, int(b) + 1):
        term *= (0.5 - b / n + 0.5) * x
        increment = term / (a + n)
        total += increment
        if abs(increment) <= _EPS / a:
            break
    return factor * max(1 + a * total, 0.0)


def _bup(a, b, x, y, n):
    # TOMS exparg(1) uses DBL_MIN_EXP - 1 (-1022 in binary64).
    mu = (
        int(abs((float_info.min_exp - 1) * 0.69314718055995 * 0.99999))
        if n > 1 and a + b >= (a + 1) * 1.1
        else 0
    )
    factor = _brcomp(a, b, x, y, 0.0, mu) / a
    if n == 1 or not factor:
        return factor
    term = total = exp(float(-mu))
    maximum = (b - 1) * x / y - a if y > 1e-4 else n - 1
    for i in range(n - 1):
        term *= (a + b + i) / (a + 1 + i) * x
        total += term
        if i >= min(n - 1, int(maximum)) and term <= _EPS * total:
            break
    return factor * total


def _bgrat_one(a, x, y):
    """bgrat with integer reduced second parameter, necessarily b=1."""
    lx = log(x) if y > 0.375 else _alnrel(-y)
    z = -a * lx
    if z == 0:
        return 1.0
    lr = log(z) + a * lx
    u = exp(lr - (_algdiv(1.0, a) + log(a)))
    # grat_r(1,z) = 1/z. In bgrat, all further terms contain b-1.
    return u * (1 / z)


def binomial_tail(k, n, rate, *, upper):
    """R pbinom: pbeta(rate, k+1, n-k) with the requested complement."""
    if k < 0 or k >= n or rate == 0 or rate == 1:
        below = k < (n if rate == 1 else 0) or (0 < rate < 1 and k < 0)
        return float(below if upper else not below)
    x, y = rate, 0.5 - rate + 0.5
    a, b = float(k + 1), float(n - k)
    delta = (a + b) * y - b if a > b else a - (a + b) * x
    unit_shape = min(a, b) == 1
    swap = x > 0.5 if unit_shape else delta < 0
    if swap:
        a, b, x, y = b, a, y, x
        delta = -delta
    complement = upper == swap
    if unit_shape:
        if b == 1 or (x < 0.1 and x * b <= 0.7):
            value = _bpser(a, b, x)
        elif x >= 0.29:
            value = _bpser(b, a, y)
            complement = not complement
        else:
            value = 0.0
            if b <= 15:
                value = _bup(b, a, y, x, 20)
                b += 20
            value += _bgrat_one(b, y, x)
            complement = not complement
    elif b < 40:
        if b * x <= 0.7:
            value = _bpser(a, b, x)
        else:
            value = _bup(1.0, a, y, x, int(b) - 1)
            if x <= 0.7:
                value += _bpser(a, 1.0, x)
            else:
                if a <= 15:
                    value += _bup(a, 1.0, x, y, 20)
                    a += 20
                value += _bgrat_one(a, x, y)
    elif min(a, b) <= 100 or delta > 0.03 * min(a, b):
        value = _bfrac(a, b, x, y, delta)
    else:
        from ._beta_asymptotic import beta_asymptotic

        value = beta_asymptotic(a, b, delta)
    return 0.5 - value + 0.5 if complement else value
