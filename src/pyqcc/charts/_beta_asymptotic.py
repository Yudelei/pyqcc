# SPDX-License-Identifier: GPL-2.0-or-later
# Adapted from the R Mathlib translation of ACM Algorithm 708,
# A. R. DiDonato and A. H. Morris Jr., with changes by the R Core Team.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
# https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/toms708.c
"""Large-shape incomplete beta expansion for R's binomial probability limits."""

from math import sqrt

from .._mathlib import extended_exp
from ._beta import _bcorr, _rlog1


def _polynomial(x: float, coefficients: tuple[float, ...]) -> float:
    value = coefficients[0]
    for coefficient in coefficients[1:]:
        value = value * x + coefficient
    return value


def _scaled_erfc(x: float) -> float:
    """TOMS 708 erfc1(1, x), specialized to nonnegative x."""
    if x <= 0.5:
        t = x * x
        num = (
            _polynomial(
                t,
                (
                    7.7105849500132e-5,
                    -0.00133733772997339,
                    0.0323076579225834,
                    0.0479137145607681,
                    0.128379167095513,
                ),
            )
            + 1
        )
        den = _polynomial(
            t, (0.00301048631703895, 0.0538971687740286, 0.375795757275549, 1.0)
        )
        return extended_exp(t) * (0.5 - x * (num / den) + 0.5)
    if x <= 4:
        num = _polynomial(
            x,
            (
                -1.36864857382717e-7,
                0.564195517478974,
                7.21175825088309,
                43.1622272220567,
                152.98928504694,
                339.320816734344,
                451.918953711873,
                300.459261020162,
            ),
        )
        den = _polynomial(
            x,
            (
                1.0,
                12.7827273196294,
                77.0001529352295,
                277.585444743988,
                638.980264465631,
                931.35409485061,
                790.950925327898,
                300.459260956983,
            ),
        )
        return num / den
    t = 1 / (x * x)
    num = _polynomial(
        t,
        (
            2.10144126479064,
            26.2370141675169,
            21.3688200555087,
            4.6580782871847,
            0.282094791773523,
        ),
    )
    den = _polynomial(
        t, (94.153775055546, 187.11481179959, 99.0191814623914, 18.0124575948747, 1.0)
    )
    return (0.564189583547756 - t * num / den) / x


def beta_asymptotic(a: float, b: float, delta: float) -> float:
    """I_x(a,b) when both shapes exceed 100 and delta = a - (a+b)*x is small."""
    # These rounded coefficients and the summation order belong to TOMS 708.
    e0 = 1.12837916709551
    e1 = 0.353553390593274
    f = a * _rlog1(-delta / a) + b * _rlog1(delta / b)
    decay = extended_exp(-f)
    if decay == 0:
        return 0.0
    small, large = min(a, b), max(a, b)
    h = small / large
    r0 = 1 / (h + 1)
    r1 = (b - a) / large
    w0 = 1 / sqrt(small * (h + 1))
    z0 = sqrt(f)
    z2 = f + f
    j0 = 0.5 / e0 * _scaled_erfc(z0)
    j1 = e1

    # Parallel coefficient sequences from the asymptotic expansion. Each
    # even order contributes two terms before the stopping condition is tested.
    a0, b0, c, d = ([0.0] * 21 for _ in range(4))
    a0[0] = r1 * (2 / 3)
    c[0] = -0.5 * a0[0]
    d[0] = -c[0]
    total = j0 + d[0] * w0 * j1
    h2 = h * h
    hpower = hsum = 1.0
    w = w0
    zprev, znext = z0 / e1 * 0.5, z2
    for n in range(2, 21, 2):
        hpower *= h2
        hsum += hpower
        a0[n - 1] = r0 * 2 * (h * hpower + 1) / (n + 2)
        a0[n] = r1 * 2 * hsum / (n + 3)
        for i in (n, n + 1):
            r = (i + 1) * -0.5
            b0[0] = r * a0[0]
            for m in range(2, i + 1):
                convolution = 0.0
                for j in range(1, m):
                    k = m - j
                    convolution += (j * r - k) * a0[j - 1] * b0[k - 1]
                b0[m - 1] = r * a0[m - 1] + convolution / m
            c[i - 1] = b0[i - 1] / (i + 1)
            correction = 0.0
            for j in range(1, i):
                correction += d[i - j - 1] * c[j - 1]
            d[i - 1] = -(correction + c[i - 1])
        j0 = e1 * zprev + (n - 1) * j0
        j1 = e1 * znext + n * j1
        zprev *= z2
        znext *= z2
        w *= w0
        even = d[n - 1] * w * j0
        w *= w0
        odd = d[n] * w * j1
        total += even + odd
        if abs(even) + abs(odd) <= 1e-13 * total:
            break
    return e0 * decay * extended_exp(-_bcorr(a, b)) * total
