"""Poisson inversion near the binary64 jumps recorded by R's ppois/qpois."""

import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammainc

from pyqcc import c, limits_u
from pyqcc.charts._poisson_quantile import poisson_quantile

PROBES = json.loads(
    (Path(__file__).parent / "fixtures/attribute_golden.json").read_text(
        encoding="utf-8"
    )
)["poisson_probes"]


@pytest.mark.parametrize("probe", PROBES)
def test_poisson_discrete_search_against_r(probe):
    p, mean, expected = (float.fromhex(probe[key]) for key in ("p", "mean", "quantile"))
    assert poisson_quantile(p, mean, upper=probe["upper"]) == expected


def test_exact_upper_tail_below_machine_epsilon():
    p = 2**-60
    means = np.array([0.5, 3.125, 120])
    bounds = poisson_quantile(p, means, upper=True, mode="exact")
    assert np.all(gammainc(bounds, means) > p)
    assert np.all(gammainc(bounds + 1, means) <= p)


@pytest.mark.parametrize("mean,k", [(0.25, 0), (1, 0), (2, 1), (20, 14), (512, 530)])
def test_exact_poisson_bounds_at_rounded_cdf_jumps(mean, k):
    with localcontext() as ctx:
        ctx.prec = 90
        mu = Decimal(mean)
        term = cdf = (-mu).exp()
        for i in range(1, k + 1):
            term = term * mu / i
            cdf += term
        level = float(abs(2 * cdf - 1))
        for conf in (np.nextafter(level, 0), level, np.nextafter(level, 1)):
            tail = (1 - Decimal.from_float(float(conf))) / 2
            upper = cdf > Decimal("0.5")
            target = 1 - tail if upper else tail
            expected = k + (target > cdf)
            fit = c([mean, mean], newdata=[k], confidence_level=conf, mode="exact")
            assert (fit.ucl if upper else fit.lcl)[-1] == expected
            bounds = limits_u(mean / 4, sizes=[4], conf=conf, mode="exact")
            assert (bounds.ucl if upper else bounds.lcl) == (expected / 4,)


@pytest.mark.parametrize("k", [10**12, 10**15])
def test_large_mean_poisson_median_jump(k):
    # At the mean, integrating the Stirling expansion gives
    # P(X<=k) = 1/2 + (2/3 - 23/(270*k))/sqrt(2*pi*k) + O(k**-2.5).
    # At these k the omitted term is far below a confidence-level ULP.
    with localcontext() as ctx:
        ctx.prec = 60
        pi = Decimal("3.1415926535897932384626433832795028841971693993751")
        jump = 2 * (Decimal(2) / 3 - Decimal(23) / (270 * k)) / (2 * pi * k).sqrt()
        rounded = float(jump)
        for level in (np.nextafter(rounded, 0), rounded, np.nextafter(rounded, 1)):
            expected = k + (Decimal.from_float(float(level)) > jump)
            fit = c([k, k], confidence_level=level, mode="exact")
            assert fit.ucl[-1] == expected
