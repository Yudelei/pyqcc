"""Regression cases for qcc rounding order and exact-mode extreme tails."""

from bisect import bisect_left
from fractions import Fraction
from itertools import accumulate
from math import comb, erf, erfc, exp, inf, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtri

from pyqcc import (
    limits_np,
    limits_r,
    limits_s,
    limits_xbar,
    limits_xbar_one,
    process_capability,
    sd_xbar,
    stats_xbar,
    xbar_one,
)


def test_qcc_uwave_range_accumulates_with_a_64_bit_significand():
    # The small late terms round away in R's accumulator. An exact sum
    # rounds to the other side of the final binary64 midpoint.
    ranges = np.array([2.0**64, 2048, 0.25, 0.25, 0.25, 0.25]) * 1.128
    assert sd_xbar(np.column_stack((np.zeros(6), ranges))) == float.fromhex(
        "0x1.5555555555555p+61"
    )
    assert sd_xbar([[0, 1e308]] * 3) == inf


@pytest.mark.parametrize("n,k", [(15, 4), (30, 7), (513, 230)])
def test_binomial_probability_limits_against_exact_integer_tail_masses(n, k):
    masses = list(accumulate(comb(n, j) for j in range(n + 1)))
    denominator = 2**n
    confidence = float(1 - 2 * Fraction(masses[k], denominator))
    for level in (np.nextafter(confidence, 0), confidence, np.nextafter(confidence, 1)):
        tail = (1 - Fraction.from_float(float(level))) / 2
        fit = limits_np(n / 2, sizes=[n], conf=level, mode="exact")
        assert fit.lcl == (bisect_left(masses, tail * denominator),)
        assert fit.ucl == (bisect_left(masses, (1 - tail) * denominator),)


def test_exact_binomial_median_distinguishes_tiny_positive_confidence():
    fit = limits_np(2500.5, sizes=[5001], conf=1e-25, mode="exact")
    assert fit.lcl == (2500,) and fit.ucl == (2501,)


def test_scott_histogram_expands_at_the_upper_endpoint():
    x = np.linspace(0.9999999999, 1, 4)
    fit = process_capability(
        xbar_one(x, std_dev=1e-10), [x.min() - 1e-10, x.max() + 1e-10]
    )
    # hist(x, breaks="scott", plot=FALSE) on the local R reference.
    expected_edges = [
        float.fromhex(x)
        for x in (
            "0x1.ffffffff2418fp-1",
            "0x1.ffffffff920c7p-1",
            "0x1p+0",
            "0x1.0000000036f9cp+0",
        )
    ]
    np.testing.assert_array_equal(fit.bin_edges, expected_edges)
    np.testing.assert_allclose(
        fit.bin_density, [2, 2, 0] / (4 * np.diff(expected_edges))
    )


def test_qcc_moving_range_monitor_at_upper_limit():
    # R qcc 2.7: qcc(rep(c(0,.1),20), type="xbar.one", center=0,
    # newdata=.2659574468085108). sprintf("%a", ...) preserves the exact UCL.
    upper = float.fromhex("0x1.10572620ae4c7p-2")
    result = xbar_one(
        [0, 0.1] * 20, center=0, newdata=[upper, np.nextafter(upper, inf)]
    )
    assert result.std_dev == float.fromhex("0x1.6b1edd80e865fp-4")
    assert result.ucl[-1] == upper
    assert result.violations["beyond_limits"] == (41,)


def test_group_means_round_as_in_r():
    # R 4.6.2: sprintf("%a", mean(x, na.rm=TRUE)). The nearby negative
    # values in the first row straddle a binary64 rounding midpoint.
    rows = [
        [
            float.fromhex("-0x1.62bc5faa69b57p+0"),
            np.nan,
            float.fromhex("-0x1.7593ff30e33f9p-2"),
            float.fromhex("-0x1.c012b6536213ep-2"),
        ],
        [0.23, -1.52, -0.13, 0.37, 1.31],
        [2**52, 0.1, -(2**52), -0.2, 0.04],
        [1e-310, -2e-310, 8e-311],
    ]
    expected = (
        "-0x1.756eb35cfcb18p-1",
        "0x1.a9fbe76c8b43ap-5",
        "-0x1.88ebedfa43fe8p-7",
        "-0x1.3a2b6ded36p-1034",
    )
    assert stats_xbar(rows).statistics == tuple(map(float.fromhex, expected))


def test_exact_measurement_limits_invert_representable_tail():
    conf = np.nextafter(1.0, 0.0)
    tail = (1 - conf) / 2
    normal = -ndtri(tail)
    for fit, divisor in [
        (limits_xbar_one(0, 1, conf=conf, mode="exact"), 1),
        (limits_xbar(0, 1, [4], conf=conf, mode="exact"), 2),
    ]:
        assert fit.lcl[0] == pytest.approx(-normal / divisor, rel=1e-14)
        assert fit.ucl[0] == pytest.approx(normal / divisor, rel=1e-14)
    # n=2 sample SD and range have half-normal distributions at distinct scales.
    s = limits_s(0, 1, [2], conf=conf, mode="exact")
    r = limits_r(0, 1, [2, 3], conf=conf, mode="exact")
    assert erfc(s.ucl[0] / sqrt(2)) == pytest.approx(tail, rel=1e-12, abs=0)
    assert erfc(r.ucl[0] / 2) == pytest.approx(tail, rel=1e-12, abs=0)
    # For three standard normals the range density integrates analytically
    # over the minimum, leaving only this independent one-dimensional tail.
    sf, _ = quad(
        lambda w: 3 / sqrt(pi) * exp(-w * w / 4) * erf(w / sqrt(12)),
        r.ucl[1],
        inf,
        epsabs=1e-32,
    )
    assert sf == pytest.approx(tail, rel=1e-11, abs=0)
    assert limits_xbar_one(0, 1, conf=conf).ucl == (inf,)
