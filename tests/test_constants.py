"""Reference checks for qcc 2.7 tables and theoretical normal-range moments."""

import json
from math import isfinite, isnan, pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from pyqcc.constants import A2, A3, B3, B4, D3, D4, c4, d2, d3

QCC = json.loads(
    (Path(__file__).parent / "fixtures/qcc_golden.json").read_text(encoding="utf-8")
)["constants"]

# Regenerate with: uv run scripts/reference_normal_range.py
# Integration of the joint min/max density in x,y at 50 decimal digits.
EXACT = [
    (4, 2.058750746007928264, 0.879808202824983312),
    (10, 3.077505461670345712, 0.797050673519411245),
    (26, 3.964315679522623964, 0.704988337803487401),
    (52, 4.528637392819731413, 0.649248817832549045),
    (1000, 6.482871538266881723, 0.496735185782887153),
    (10**9, 12.17536916889191730, 0.285832306217288141),
]


@pytest.mark.parametrize("function", [d2, d3, c4])
def test_qcc_constants_against_all_r_values(function):
    reference = QCC[function.__name__]
    default = [function(n) for n in reference["n"]]
    explicit = [function(n, mode="qcc") for n in reference["n"]]
    assert default == explicit
    assert np.allclose(default, reference["values"], rtol=1e-6, atol=1e-8)


def test_qcc_table_boundaries():
    assert isfinite(d2(25))
    assert isnan(d2(26))
    assert isfinite(d3(26))
    assert isfinite(d3(50))
    assert isnan(d3(51))
    assert isnan(A2(26))
    assert isnan(D3(26))
    assert isnan(D4(26))
    assert isfinite(c4(51))


@pytest.mark.parametrize("n", range(2, 26))
def test_qcc_factors_from_r_reference(n):
    # Each of these qcc 2.7 grids starts at n = 2.
    d2_ref, d3_ref, c4_ref = (QCC[name]["values"][n - 2] for name in ("d2", "d3", "c4"))
    width_s = 3 * sqrt(1 / c4_ref**2 - 1)
    width_r = 3 * d3_ref / d2_ref
    actual = [A2(n), A3(n), B3(n), B4(n), D3(n), D4(n)]
    expected = [
        3 / (d2_ref * sqrt(n)),
        3 / (c4_ref * sqrt(n)),
        max(0, 1 - width_s),
        1 + width_s,
        max(0, 1 - width_r),
        1 + width_r,
    ]
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_exact_two_observations():
    expected = [2 / sqrt(pi), sqrt(2 - 4 / pi), sqrt(2 / pi)]
    actual = [function(2, mode="exact") for function in (d2, d3, c4)]
    assert np.allclose(actual, expected, rtol=1e-11, atol=1e-13)


def test_exact_three_observations():
    # Gamma(3/2) = sqrt(pi)/2 and E[max of 3 normals] = 3/(2*sqrt(pi)).
    actual = [c4(3, mode="exact"), d2(3, mode="exact")]
    assert np.allclose(actual, [sqrt(pi) / 2, 3 / sqrt(pi)], rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize(("n", "mean", "sd"), EXACT)
def test_exact_range_moments(n, mean, sd):
    actual = [d2(n, mode="exact"), d3(n, mode="exact")]
    assert np.allclose(actual, [mean, sd], rtol=1e-11, atol=1e-13)
    ratio = 3 * sd / mean
    factors = [A2(n, mode="exact"), D3(n, mode="exact"), D4(n, mode="exact")]
    expected = [3 / (sqrt(n) * mean), max(0, 1 - ratio), 1 + ratio]
    assert np.allclose(factors, expected, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize(
    ("n", "c4_ref", "half_width"),
    [
        (10**9, 0.99999999974999999978125, 0.0000670820393669199655034132),
        (10**16, 0.999999999999999975, 0.0000000212132034355964270578505),
    ],
)
def test_exact_gamma_ratio_at_large_n(n, c4_ref, half_width):
    # 55-digit gamma ratio sqrt(2/(n-1)) * gamma(n/2) / gamma((n-1)/2).
    # Evaluate 3*sqrt(1/c4**2 - 1) before rounding either result to float.
    assert np.allclose(c4(n, mode="exact"), c4_ref, rtol=1e-13, atol=0)
    assert np.allclose(A3(n, mode="exact"), 3 / (sqrt(n) * c4_ref), rtol=1e-13, atol=0)
    widths = [1 - B3(n, mode="exact"), B4(n, mode="exact") - 1]
    assert np.allclose(widths, half_width, rtol=1e-8, atol=2e-16)


@pytest.mark.parametrize("n", [0, 1, -3, True, 2.5])
@pytest.mark.parametrize("mode", ["qcc", "exact"])
def test_invalid_group_size(n, mode):
    with pytest.raises(ValueError):
        d2(n, mode=mode)


def test_numpy_integer_and_invalid_mode():
    assert d3(np.int64(3)) == d3(3)
    with pytest.raises(ValueError):
        c4(3, mode="rounded")
