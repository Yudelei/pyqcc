"""Compare each public helper with a direct call to its exported R counterpart."""

import json
import warnings
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

import pyqcc
from pyqcc import helpers

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/helpers_golden.json").read_text(encoding="utf-8")
)


def assert_vector(values, reference):
    actual = np.atleast_1d(np.asarray(values, dtype=float))
    expected = np.asarray(reference, dtype=float)
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_public_helpers_match_direct_r(case):
    name = case["fun"].replace(".", "_").lower()
    helper = getattr(pyqcc, name)
    assert helper is getattr(helpers, name)
    expected = case["expected"]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning, message=".*[Gg]eometric.*"
        )
        if "error" in expected:
            with pytest.raises(ValueError):
                helper(**case["input"])
            return
        result = helper(**case["input"])

    if name.startswith("stats_"):
        assert isinstance(result, pyqcc.StatsResult)
        assert_vector(result.statistics, expected["statistics"])
        assert_vector(result.center, expected["center"])
        assert isinstance(result.statistics, tuple)
        assert isinstance(
            result.center, float if len(expected["center"]) == 1 else tuple
        )
    elif name.startswith("sd_"):
        assert_vector(result, expected["std_dev"])
        assert isinstance(result, float if len(expected["std_dev"]) == 1 else tuple)
    else:
        assert isinstance(result, pyqcc.LimitsResult)
        assert_vector(result.lcl, expected["lcl"])
        assert_vector(result.ucl, expected["ucl"])


def test_all_nine_chart_families_have_three_direct_r_references():
    types = ("xbar", "R", "S", "xbar.one", "p", "np", "c", "u", "g")
    assert {case["fun"] for case in GOLDEN["cases"]} == {
        f"{family}.{kind}" for family in ("stats", "sd", "limits") for kind in types
    }


def test_helpers_return_frozen_snapshots():
    values = np.array([2.0, 5.0])
    result = pyqcc.stats_np(values, [10, 20])
    limits = pyqcc.limits_c(values)
    values[:] = 100
    assert result.statistics == (2, 5)
    assert isinstance(result.center, tuple)
    assert isinstance(limits.lcl, tuple)
    assert limits.ucl[1] < 12
    with pytest.raises(FrozenInstanceError):
        limits.lcl = ()
    with pytest.raises(TypeError):
        result.statistics[0] = 0


def test_direct_exact_limits_and_size_checks():
    limits = pyqcc.limits_r(1.2, 0.5, [56, 56], 3, mode="exact")
    assert len(limits.ucl) == 1
    assert limits.lcl[0] < 1.2 < limits.ucl[0]
    with pytest.raises(ValueError, match="integers"):
        pyqcc.limits_p(0.2, sizes=[1.5], mode="exact")
    for helper in (pyqcc.limits_s, pyqcc.limits_r, pyqcc.limits_xbar):
        for sizes in ([], [2.5], [0], [np.inf], [np.nan]):
            with pytest.raises(ValueError, match="positive finite integers"):
                helper(1, 1, sizes, mode="exact")
