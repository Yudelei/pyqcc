"""Control limits checked against captured R output and independent distributions."""

import json
from math import exp, log1p, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import studentized_range

from pyqcc import S, limits_xbar
from pyqcc.charts._limits import control_limits
from pyqcc.constants import c4, d3


def test_exact_limits_reject_negative_member_of_sigma_vector():
    with pytest.raises(ValueError, match="std_dev must be nonnegative"):
        limits_xbar(0, [0, -1], [2, 3], mode="exact")


GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/qcc_golden.json").read_text(encoding="utf-8")
)
LIMIT_PROBES = [
    probe for probe in GOLDEN["estimation_probes"] if probe["r_function"] == "limits.R"
]


@pytest.mark.parametrize(
    "probe", LIMIT_PROBES, ids=[probe["id"] for probe in LIMIT_PROBES]
)
def test_r_limit_boundaries(probe):
    args = probe["input"]
    expected = probe["expected"]
    if expected["status"] == "error":
        with pytest.raises(ValueError, match="less than 51"):
            control_limits("R", **args)
    else:
        actual = np.column_stack(control_limits("R", **args))
        reference = np.asarray(expected["value"], dtype=float)
        assert actual.shape == reference.shape
        assert np.allclose(actual, reference, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_noninteger_sigma_and_clipping():
    sizes = [2, 3, 2]
    for chart_type, spread in (("R", d3), ("S", lambda n: sqrt(1 - c4(n) ** 2))):
        lcl, ucl = control_limits(chart_type, 0.2, 2.0, sizes, 1.25)
        assert np.array_equal(lcl, [0, 0, 0])
        assert np.allclose(
            ucl, [0.2 + 1.25 * 2 * spread(n) for n in sizes], rtol=1e-6, atol=1e-8
        )


@pytest.mark.parametrize(
    ("n", "lcl_hex", "ucl_hex"),
    [
        # Rscript: sprintf("%a", qcc:::limits.S(3, 1, n, 3))
        (13, "0x1.32782a8e85e3cp+1", "0x1.cd87d5717a1c4p+1"),
        (24, "0x1.47b2863485447p+1", "0x1.b84d79cb7abb9p+1"),
    ],
)
def test_s_sigma_ties_and_neighbors(n, lcl_hex, ucl_hex):
    lo, hi = float.fromhex(lcl_hex), float.fromhex(ucl_hex)
    observed = [
        np.nextafter(lo, -np.inf),
        lo,
        np.nextafter(lo, hi),
        np.nextafter(hi, lo),
        hi,
        np.nextafter(hi, np.inf),
    ]
    result = S(observed, sizes=n, std_dev=1, center=3)
    assert result.lcl == (lo,) * 6
    assert result.ucl == (hi,) * 6
    assert result.violations["beyond_limits"] == (5, 0)


def test_qcc_range_zero_index_recycling():
    # R drops index zero during the d3 lookup and recycles the two remaining limits.
    lcl, ucl = control_limits("R", 5, 1, [2, 0, 3], 3)
    for column, sign in ((lcl, -1), (ucl, 1)):
        assert np.allclose(
            column, [5 + sign * 3 * d3(n) for n in (2, 3, 2)], rtol=1e-6, atol=1e-8
        )
    assert all(col.size == 0 for col in control_limits("R", 5, 1, [0, 0], 3))


@pytest.mark.parametrize(
    ("n", "confidence", "r_ucl"),
    [
        # R 4.6.2: qtukey(1 - (1 - confidence)/2, n, 1e100).
        (6, 0.99999999999, 10.297322352374792),
        (3, 0.999999999999, 10.435095438275951),
        (5, 0.9999999999999, 11.941129387979037),
    ],
)
def test_qcc_range_quantile_extreme_stopping_behavior(n, confidence, r_ucl):
    _, ucl = control_limits("R", 5, 1, [n], confidence)
    assert np.allclose(ucl, [r_ucl], rtol=1e-6, atol=1e-8)


def test_exact_range_and_s_beyond_both_qcc_tables():
    n = 101
    lcl, ucl = control_limits("R", 5, 1, [n], 3, "exact")
    assert np.allclose(
        [lcl[0], ucl[0]], [5 - 3 * d3(n, "exact"), 5 + 3 * d3(n, "exact")]
    )
    lo, hi = control_limits("R", 5, 1, [2, 51, n], 0.95, "exact")
    for p, values in ((0.025, lo), (0.975, hi)):
        reference = studentized_range.ppf(p, [2, 51, n], np.inf)
        assert np.allclose(values, reference, rtol=1e-10, atol=1e-12)
    # The sqrt(1-c4^2) subtraction is ill-conditioned at these sizes.
    lo, hi = control_limits("S", 1, 1, [10**16], 3, "exact")
    assert np.allclose(
        [1 - lo[0], hi[0] - 1], 3 / sqrt(2 * 10**16), rtol=1e-8, atol=2e-16
    )


def test_exact_range_probability_at_large_n():
    n = 10**16
    lo, hi = control_limits("R", 0, 1, [n], 0.95, "exact")

    # Independent CDF in observation coordinates, integrating the density
    # of one maximum and the probability that n-1 samples lie in [x-w,x].
    def density(x, width):
        tails = ndtr(-x) + ndtr(x - width)
        if tails >= 1:
            return 0.0
        return n / sqrt(2 * pi) * exp(-(x * x) / 2 + (n - 1) * log1p(-tails))

    for width, reference in ((lo[0], 0.025), (hi[0], 0.975)):
        probability, _ = quad(density, 2, 14, args=(width,), epsrel=1e-12, epsabs=1e-14)
        assert np.allclose(probability, reference, rtol=1e-10, atol=1e-12)
