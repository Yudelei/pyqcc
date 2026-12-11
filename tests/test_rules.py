"""Exercise rules independently of the chart's calculation of statistics and limits."""

import json
from pathlib import Path

import numpy as np
import pytest

from pyqcc.results import ControlChartResult
from pyqcc.rules import beyond_limits, evaluate_rules, violating_runs


def snapshot(values, new=(), *, center=0.0, lcl=(-1,), ucl=(1,)):
    return ControlChartResult(
        chart_type="xbar.one",
        data=values,
        statistics=values,
        sizes=(1,) * len(values),
        new_data=new,
        new_statistics=new,
        new_sizes=(1,) * len(new),
        center=center,
        std_dev=1.0,
        lcl=lcl,
        ucl=ucl,
    )


GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/qcc_golden.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["id"])
def test_rules_from_r_chart_result(case):
    expected = case["expected"]
    lcl, ucl = np.asarray(expected["limits"], dtype=float).T
    result = snapshot(
        expected["statistics"],
        expected["new_statistics"],
        center=np.asarray(expected["center"], dtype=float),
        lcl=lcl,
        ucl=ucl,
    )
    actual = evaluate_rules(result, run_length=case["input"].get("run_length", 7))
    reference = {
        name: tuple(None if i is None else i - 1 for i in indices)
        for name, indices in expected["violations"].items()
    }
    assert actual == reference


def test_ties_split_runs_and_control_limits_are_inclusive():
    result = snapshot([-2, -1, 0, 1], [1, -1, -1, 2])
    assert beyond_limits(result) == (7, 0)
    assert violating_runs(result, 2) == (4, 1, 6)
    assert violating_runs(result, 1) == (3, 4, 7, 0, 1, 5, 6)
    assert evaluate_rules(result, run_length=0) == {
        "beyond_limits": (7, 0),
        "violating_runs": (),
    }


def test_indeterminate_comparisons_retain_r_na_positions():
    result = snapshot(
        [-1, -1, np.nan],
        [1, 1, 2],
        lcl=[-2, 0, -2, -2, -2, -2],
        ucl=[np.nan, 2, 2, 2, 2, 1],
    )
    assert beyond_limits(result) == (None, None, 5, 1, None)
    assert violating_runs(result, 2) == (4, 5, 1)
    with pytest.raises(ValueError, match="NA/NaN"):
        violating_runs(result, 1)


def test_all_missing_range_subgroup_with_empty_control_limits():
    result = ControlChartResult(
        chart_type="R",
        data=[[np.nan, np.nan]],
        statistics=[-np.inf],
        sizes=[0],
        center=np.nan,
        std_dev=0.0,
        lcl=(),
        ucl=(),
    )
    assert evaluate_rules(result) == {"beyond_limits": (), "violating_runs": ()}


def test_custom_rules_receive_the_full_snapshot():
    result = snapshot([1, 2], [1, -3])

    def below_one_sigma(chart):
        combined = chart.statistics + chart.new_statistics
        return (i for i, x in enumerate(combined) if x < chart.center - chart.std_dev)

    mapping = evaluate_rules(
        result, {"below_one_sigma": below_one_sigma, "outside": beyond_limits}
    )
    assert mapping == {"below_one_sigma": (3,), "outside": (1, 3)}
    assert evaluate_rules(result, {}) == {}
    with pytest.raises(TypeError):
        mapping["outside"] = (0,)


@pytest.mark.parametrize("invalid", [-1, 1.5, True])
def test_invalid_run_length(invalid):
    with pytest.raises(ValueError, match="nonnegative integer"):
        violating_runs(snapshot([1]), invalid)
