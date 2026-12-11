"""EWMA and CUSUM regressions against qcc 2.7 and public API boundaries."""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyqcc.charts.advanced import cusum, ewma
from pyqcc.results import CusumResult, EwmaResult

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/advanced_golden.json").read_text(
        encoding="utf-8"
    )
)
CHARTS = {"ewma": ewma, "cusum": cusum}


@pytest.mark.parametrize(
    "case", FIXTURE["cases"], ids=lambda case: f"{case['chart_type']}-{case['id']}"
)
def test_advanced_chart_against_r(case):
    expected = case["expected"]
    result = CHARTS[case["chart_type"]](**case["input"])
    for name, reference in expected.items():
        actual = getattr(result, name)
        if name == "violations":
            if isinstance(result, CusumResult):
                assert actual == {
                    key: tuple(i - FIXTURE["index_base"] for i in group)
                    for key, group in reference.items()
                }
            else:
                assert actual == tuple(i - FIXTURE["index_base"] for i in reference)
        elif name in ("x", "sizes", "new_sizes", "new_labels"):
            assert actual == tuple(reference)
        else:
            a = np.asarray(actual, dtype=float)
            b = np.asarray(reference, dtype=float)
            assert a.shape == b.shape
            assert np.array_equal(np.isnan(a), np.isnan(b))
            assert np.allclose(a[~np.isnan(b)], b[~np.isnan(b)], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("chart", [ewma, cusum])
def test_calibration_snapshot_and_pandas_labels(chart):
    cal = pd.DataFrame([[1, 2, None], [5, 4, 3]], index=["C1", "C2"])
    monitor = pd.DataFrame([[12, 15]], index=["N1"])
    result = chart(cal, newdata=monitor)
    assert result.std_dev_method == "UWAVE-R" and result.sample_type == "xbar"
    assert result.labels == ("C1", "C2") and result.new_labels == ("N1",)
    assert result.x == (1, 2, 3)
    cal.iloc[0, 0] = 200
    monitor.iloc[0, 1] = 90
    assert result.data[0][0] == 1 and result.new_data == ((12, 15),)
    with pytest.raises(FrozenInstanceError):
        result.center = 0
    if isinstance(result, EwmaResult):
        assert isinstance(result.y, tuple) and isinstance(result.violations, tuple)
    else:
        assert (result.ldb, result.udb) == (-5, 5)
        with pytest.raises(TypeError):
            result.violations["upper"] = ()


@pytest.mark.parametrize("chart", [ewma, cusum])
def test_calibration_selects_fallback_independently_of_monitoring(chart):
    big = [list(range(26)), list(range(26))]
    assert chart(big).std_dev_method == "RMSDF"
    assert chart([[1, 2], [3, 5]], newdata=big).std_dev_method == "UWAVE-R"
    assert chart([1, 2, 3], mode="exact").mode == "exact"


@pytest.mark.parametrize("edge", FIXTURE["ewma_edges"])
def test_ewma_strict_bounds_across_phase_boundary(edge):
    value = float.fromhex(edge["value_hex"])
    fitted = ewma(
        [0] * (edge["point"] - 1),
        newdata=[value],
        lambda_=edge["lambda_"],
        center=0,
        std_dev=1,
    )
    limits = (fitted.lcl[-1], fitted.ucl[-1])
    reference = tuple(float.fromhex(edge[name]) for name in ("lcl_hex", "ucl_hex"))
    if edge["neighbors"]:
        # R explicitly multiplies four factors for the second observation.
        assert limits == reference
    else:
        # At later times base R uses the local pow/powl for generic powers.
        # These observations are 1e-12 inside or outside in EWMA units.
        assert np.allclose(limits, reference, rtol=1e-6, atol=1e-8)
    assert fitted.y[-1] == float.fromhex(edge["y_hex"])
    assert fitted.violations == tuple(i - 1 for i in edge["violations"])


@pytest.mark.parametrize("weight", [0.2, 1e-12, 1e-17, 1e-200, -0.2, 1.0, 0.0])
def test_exact_ewma_startup_limit_and_small_weights(weight):
    fitted = ewma(
        [3], newdata=[0, 0], center=0, std_dev=1, lambda_=weight, mode="exact"
    )
    assert fitted.sigma[0] == abs(weight)
    assert fitted.ucl[0] == 3 * abs(weight)
    assert fitted.y[0] == (fitted.lcl[0] if weight < 0 else fitted.ucl[0])
    assert fitted.violations == ()
    expected_sigma = [
        abs(weight) * np.linalg.norm([(1 - weight) ** j for j in range(t)])
        for t in (1, 2, 3)
    ]
    np.testing.assert_allclose(fitted.sigma, expected_sigma, rtol=1e-14, atol=0)


def test_exact_ewma_preserves_current_subgroup_size_across_monitoring():
    fitted = ewma(
        [[0, 0], [0, 0, 0]], newdata=[[0, 0, 0, 0]], center=0, std_dev=2, mode="exact"
    )
    expected = [
        2 / np.sqrt(n) * 0.2 * np.linalg.norm([0.8**j for j in range(t)])
        for t, n in enumerate([2, 3, 4], start=1)
    ]
    np.testing.assert_allclose(fitted.sigma, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("side", [-1, 1])
def test_exact_ewma_strict_startup_boundary_at_nonzero_center(side):
    center = 3.0
    for offset, expected in [(3, ()), (3 + 1e-12, (0,))]:
        result = ewma([center + side * offset], center=center, std_dev=1, mode="exact")
        assert result.violations == expected


def test_exact_ewma_updates_across_opposite_float_extremes():
    result = ewma([1e308], center=-1e308, std_dev=1e308, lambda_=0.5, mode="exact")
    assert result.y == (0,)
    assert result.sigma == (5e307,)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("weight", [-0.2, 0.2])
def test_exact_ewma_smooths_the_actual_initial_control_bound(side, weight):
    for center, deviation in [(0, 43), (0.1, 0.11)]:
        bound = center + side * (3 * deviation)
        result = ewma(
            [bound], center=center, std_dev=deviation, lambda_=weight, mode="exact"
        )
        limits = result.ucl if weight * side > 0 else result.lcl
        assert result.y[0] == limits[0]
        assert result.violations == ()

    outside = np.nextafter(side * 129.0, side * np.inf)
    result = ewma([outside], center=0, std_dev=43, lambda_=weight, mode="exact")
    assert result.violations == (0,)


def test_exact_ewma_finite_smoothed_limit_when_raw_boundary_overflows():
    result = ewma([0], center=0, std_dev=1e308, lambda_=0.2, mode="exact")
    assert result.ucl == (3 * (0.2 * 1e308),)
    result = ewma([1e308], center=1e308, std_dev=4e307, lambda_=0.2, mode="exact")
    assert result.ucl == (1e308 + 0.2 * (3 * 4e307),)


@pytest.mark.parametrize(
    "kind, settings, curve",
    [
        (cusum, {"decision_interval": 7}, "pos"),
        (ewma, {"nsigmas": 6}, "ucl"),
    ],
)
def test_exact_monitoring_preserves_mixed_calibration_prefix(kind, settings, curve):
    groups = [[1, 3], [2, np.nan]]
    options = dict(center=0, std_dev=1, mode="exact", **settings)
    before = kind(groups, **options)
    after = kind(groups, newdata=[[4, 5, 6, 7]], **options)
    n = len(before.statistics)
    np.testing.assert_equal(getattr(after, curve)[:n], getattr(before, curve))
    assert after.new_labels == ("5", "6", "7", "8")
    old_signals = after.violations if kind is ewma else after.violations["upper"]
    assert not [i for i in old_signals if i < n]


@pytest.mark.parametrize(
    "weight, expected",
    [
        (0, (0, 0, 0)),
        (1, (0, np.nan, 4)),
    ],
)
def test_exact_ewma_endpoints_through_a_missing_value(weight, expected):
    result = ewma(
        [0, np.nan], newdata=[4], center=0, std_dev=1, lambda_=weight, mode="exact"
    )
    np.testing.assert_equal(result.y, expected)
    if weight == 0:
        assert result.sigma == (0, 0, 0)
    else:
        assert result.violations == (2,)


@pytest.mark.parametrize("nsigmas", [-1, np.nan])
def test_exact_ewma_validates_limit_width(nsigmas):
    with pytest.raises(ValueError, match="nsigmas"):
        ewma([0, 0], center=0, std_dev=1, mode="exact", nsigmas=nsigmas)


@pytest.mark.parametrize("value, direction", [(6, "upper"), (-6, "lower")])
def test_exact_singleton_cusum_applies_head_start_and_signals(value, direction):
    options = {"center": 0, "std_dev": 1, "mode": "exact", "head_start": 0.5}
    first = cusum([value], **options)
    more = cusum([value], newdata=[0, 0], **options)
    assert first.pos == more.pos[:1] and first.neg == more.neg[:1]
    assert first.violations[direction] == (0,)


def test_exact_cusum_standardizes_representable_scores_at_extreme_scales():
    fit = cusum([-1e308, 1e308], center=1e308, std_dev=1e308, mode="exact")
    assert fit.neg == (-1.5, -1.0) and not fit.violations["lower"]
    tiny = np.nextafter(0.0, 1.0)
    fit = cusum([0, tiny], sizes=4, center=0, std_dev=tiny, mode="exact")
    assert fit.pos == (0, 1.5) and fit.neg == (0, 0)


@pytest.mark.parametrize(
    ("chart", "options", "message"),
    [
        (ewma, {"lambda_": 1.1}, "lambda"),
        (cusum, {"decision_interval": 0}, "decision_interval"),
        (cusum, {"head_start": 5}, "head_start"),
        (cusum, {"head_start": -1}, "head_start"),
        (cusum, {"sizes": 5}, "std_dev"),
        (ewma, {"sizes": [1, 2]}, "sizes length"),
        (cusum, {"newdata": [1, 2], "newsizes": [1, 2, 3]}, "sizes length"),
    ],
)
def test_chart_errors(chart, options, message):
    with pytest.raises(ValueError, match=message):
        chart([1, 2, 3], **options)
