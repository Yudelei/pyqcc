"""Replay each multivariate result against qcc and validate Python input layouts."""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyqcc import multivariate as mv

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/multivariate_golden.json").read_text("utf-8")
)


def assert_numeric(actual, expected):
    a, b = (np.asarray(v, dtype=float) for v in (actual, expected))
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_mqcc_matches_r(case):
    expected = case["expected"]
    inputs = case["input"].copy()
    if "confidence_hex" in case:
        inputs["confidence_level"] = float.fromhex(case["confidence_hex"])
    if "error" in expected:
        with pytest.raises(ValueError):
            mv.mqcc(**inputs)
        return
    result = mv.mqcc(**inputs)
    assert result.chart_type == expected["type"]
    assert_numeric(result.confidence_level, expected["confidence_level"])
    for name in (
        "statistics",
        "means",
        "cov",
        "center",
        "new_statistics",
        "new_means",
        "limits",
        "pred_limits",
    ):
        assert_numeric(getattr(result, name), expected[name])
    assert result.violations == {
        rule: tuple(None if i is None else i - 1 for i in indices)
        for rule, indices in expected["violations"].items()
    }


@pytest.mark.parametrize("case", GOLDEN["helpers"], ids=lambda c: c["id"])
def test_t2_helpers_match_direct_r(case):
    func = getattr(mv, case["name"].lower().replace(".", "_"))
    result = func(**case["input"])
    for key, value in case["expected"].items():
        assert_numeric(getattr(result, key), value)


def test_grouped_layouts_snapshot_and_named_newdata():
    rng = np.random.default_rng(420)
    cube = rng.normal(size=(7, 4, 3))
    first, second, third = np.moveaxis(cube, 2, 0)
    mapped = {"B": first, "C": second, "A": third}
    shifted = cube[0:2] + 3
    reordered = {"A": shifted[:, :, 2], "C": shifted[:, :, 1], "B": shifted[:, :, 0]}
    fit = mv.mqcc(mapped, newdata=reordered, pred_limits=True)
    other = mv.mqcc(cube, newdata=shifted, pred_limits=True)
    assert_numeric(fit.statistics, other.statistics)
    assert_numeric(fit.new_statistics, other.new_statistics)
    assert_numeric(fit.means, mv.mqcc([first, second, third]).means)
    assert fit.variable_names == ("B", "C", "A")
    assert fit.new_labels == ("8", "9")
    assert (fit.ngroups, fit.size, fit.nvars) == cube.shape
    cube[:] = 0
    assert fit.data == other.data
    assert np.any(np.asarray(fit.data))
    assert isinstance(fit.data[0][0], tuple)
    with pytest.raises(FrozenInstanceError):
        fit.center = ()
    with pytest.raises(TypeError):
        fit.violations["beyond_limits"] = ()


def test_individual_dataframe_and_grouped_index_labels():
    frame = pd.DataFrame(
        {"B": [1, 2, 4, 6], "A": [2, 3, 2, 5]}, index=["a", "b", "c", "d"]
    )
    result = mv.mqcc(frame, newdata=frame[["A", "B"]].iloc[:2])
    assert result.chart_type == "T2.single"
    assert result.labels == ("a", "b", "c", "d")
    assert result.new_labels == ("a", "b")
    assert_numeric(result.statistics[:2], result.new_statistics)
    by_variable = {name: frame[[name]] for name in frame}
    assert result.means == mv.mqcc(by_variable).means
    with pytest.raises(ValueError, match="group labels"):
        mv.mqcc({"x": frame, "y": frame.iloc[::-1]})
    with pytest.raises(ValueError, match="variable names"):
        mv.mqcc(frame, newdata=frame.rename(columns={"B": "X"}))


def test_bad_input_and_known_distribution_validation():
    rows = [[1, 2], [3, 4], [3, 2], [5, 1]]
    with pytest.raises(ValueError, match="matching group"):
        mv.mqcc({"x": np.ones((3, 2)), "y": np.ones((4, 2))})
    with pytest.raises(ValueError, match="center and cov"):
        mv.mqcc(rows, parameter_mode="known", center=[0, 0])
    with pytest.raises(ValueError, match="center must be finite"):
        mv.mqcc(rows, parameter_mode="known", center=[np.nan, 0], cov=np.eye(2))
    with pytest.raises(ValueError, match="positive definite"):
        mv.mqcc(rows, parameter_mode="known", center=[0, 0], cov=[[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="parameter_mode"):
        mv.mqcc(rows, parameter_mode="plugin")
    with pytest.raises(ValueError, match="center"):
        mv.mqcc(rows, center=[0])
    with pytest.raises(ValueError, match="pair"):
        mv.mqcc(rows, limits=[1])
    with pytest.raises(ValueError, match="newlabels"):
        mv.mqcc(rows, newlabels=["x"])
    with pytest.raises(ValueError, match="labels"):
        mv.mqcc(rows, labels=["x"])
