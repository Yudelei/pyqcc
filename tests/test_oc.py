"""Compare OC probabilities, grids and sample sizes against the R returns."""

import json
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from math import erf, erfc, exp, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom, studentized_range

from pyqcc import qcc
from pyqcc.oc import OcCurvesResult, oc_curves

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/oc_golden.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["id"])
def test_oc_curves_against_r(case):
    source = GOLDEN["charts"][case["chart"]]
    inputs = source["input"].copy()
    if "confidence_hex" in source:
        inputs["confidence_level"] = float.fromhex(source["confidence_hex"])
    chart = qcc(type=source["chart_type"], **inputs)
    params = dict(case["params"])
    if "error" in case:
        with pytest.raises(
            ValueError, match="equal calibration|unavailable|less than 26"
        ):
            oc_curves(chart, **params)
        return
    context = (
        pytest.warns(UserWarning, match="discrete")
        if case["discrete_warning"]
        else nullcontext()
    )
    with context:
        result = oc_curves(chart, **params)
    assert isinstance(result, OcCurvesResult)
    assert result.chart_type == chart.chart_type
    expected = case["expected"]
    for key in ("grid", "beta", "n"):
        actual = np.asarray(getattr(result, key))
        saved = np.asarray(expected[key], dtype=float)
        assert actual.shape == saved.shape
        assert np.allclose(actual, saved, rtol=1e-6, atol=1e-8, equal_nan=True)
    if "peak_index" in case:
        i = case["peak_index"] - 1
        assert np.argmax(np.array(result.beta)[:, 0]) == i
        assert result.reference_point == (result.grid[i], result.beta[i][0])
    else:
        assert result.reference_point is None


def test_custom_attribute_grid_and_frozen_result():
    grid = np.array([0, 0.37, 0.71, 1])
    chart = qcc([3, 4], type="np", sizes=10, limits=[2, 5])
    with pytest.warns(UserWarning, match="discrete"):
        result = oc_curves(chart, grid=grid)
    np.testing.assert_allclose(
        np.array(result.beta)[:, 0], binom.cdf(5, 10, grid) - binom.cdf(1, 10, grid)
    )
    grid[2] = 0
    assert result.grid[2] == 0.71
    with pytest.raises(FrozenInstanceError):
        result.grid = ()
    with pytest.raises(TypeError):
        result.beta[0][0] = 0.5
    with pytest.raises(ValueError, match="fitted sample size"):
        oc_curves(chart, n=4)
    with pytest.raises(ValueError, match="probabilities"):
        oc_curves(chart, grid=[1.1])


def test_exact_range_mode_and_invalid_inputs():
    chart = qcc([[1, 3], [2, 5]], type="R", confidence_level=0.95, mode="exact")
    result = oc_curves(chart, n=26, grid=[1, 2])
    lo, hi = studentized_range.ppf([0.025, 0.975], 26, np.inf)
    expected = studentized_range.cdf(hi / 2, 26, np.inf) - studentized_range.cdf(
        lo / 2, 26, np.inf
    )
    assert np.allclose(result.beta, [[0.95], [expected]], rtol=1e-6, atol=1e-8)
    for invalid in (0, -2, [2.5], []):
        with pytest.raises(ValueError, match="sample sizes|nonempty"):
            oc_curves(chart, n=invalid)
    with pytest.raises(TypeError, match="ControlChartResult"):
        oc_curves("R")


@pytest.mark.parametrize("kind", ["xbar", "R", "S"])
@pytest.mark.parametrize("mode", ["qcc", "exact"])
def test_measurement_oc_rejects_invalid_sigma_overrides(kind, mode):
    chart = qcc([[1, 2], [3, 4]], type=kind, mode=mode)
    for invalid in (-1, np.nan):
        with pytest.raises(ValueError, match="nsigmas"):
            oc_curves(chart, n=2, grid=[1], nsigmas=invalid)


def test_exact_xbar_oc_preserves_narrow_confidence_intervals():
    confidence = 1e-17
    chart = qcc(
        [[1, 2], [3, 4]], type="xbar", mode="exact", confidence_level=confidence
    )
    result = oc_curves(chart, n=4, grid=[-1.5, 0, 1.5])
    # Across this tiny interval the off-center density ratio equals exp(-3²/2)
    # to double precision, even though both shifted endpoints round to 3.
    shifted_beta = confidence * exp(-4.5)
    np.testing.assert_allclose(
        result.beta, [[shifted_beta], [confidence], [shifted_beta]], rtol=1e-14, atol=0
    )


def test_exact_xbar_oc_is_symmetric_in_both_tails():
    chart = qcc([[1, 2], [3, 4]], type="xbar", mode="exact")
    negative, positive = oc_curves(chart, n=9, grid=[-4, 4]).beta
    expected = (erfc(9 / sqrt(2)) - erfc(15 / sqrt(2))) / 2
    assert negative == positive
    assert positive[0] == pytest.approx(expected, rel=1e-13, abs=0)


@pytest.mark.parametrize(
    "kind,n,scale", [("S", 2, 0.02), ("S", 3, 0.025), ("R", 2, 0.02), ("R", 3, 0.05)]
)
def test_exact_spread_chart_oc_after_large_scale_reduction(kind, n, scale):
    # For n=2 the range and sample SD are scaled half-normal variables.
    # For n=3 the squared SD has an exponential law and the range a known density.
    from pyqcc.constants import c4, d2, d3

    fit = qcc([list(range(n))] * 2, type=kind, mode="exact", std_dev=1, nsigmas=1)
    if kind == "R":
        center, sd = d2(n, "exact"), d3(n, "exact")
        lo, hi = (center - sd) / scale, (center + sd) / scale
        if n == 2:
            expected = erfc(lo / 2) - erfc(hi / 2)
        else:
            expected = quad(
                lambda r: 3 / sqrt(pi) * exp(-r * r / 4) * erf(r / sqrt(12)),
                lo,
                hi,
                epsabs=0,
                epsrel=1e-12,
            )[0]
    else:
        center = c4(n, "exact")
        sd = sqrt(1 - center**2)
        lo, hi = (center - sd) / scale, (center + sd) / scale
        expected = (
            erfc(lo / sqrt(2)) - erfc(hi / sqrt(2))
            if n == 2
            else exp(-lo * lo) - exp(-hi * hi)
        )
    assert expected > 0
    assert oc_curves(fit, n=n, grid=[scale]).beta[0][0] == pytest.approx(
        expected, rel=1e-10, abs=0
    )


def test_oc_grid_with_masked_observations_is_rejected():
    fit = qcc([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="finite vector"):
        oc_curves(fit, grid=np.ma.array([0, 9999], mask=[0, 1]))


def test_exact_s_oc_retains_spread_when_large_group_c4_rounds_to_one():
    fit = qcc([[1, 2], [3, 4]], type="S", mode="exact", std_dev=1)
    beta = oc_curves(fit, n=10**16, grid=[1]).beta[0][0]
    assert beta == pytest.approx(erf(3 / sqrt(2)), rel=1e-8)
