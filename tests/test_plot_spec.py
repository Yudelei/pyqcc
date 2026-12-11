from dataclasses import FrozenInstanceError
from math import isnan

import pytest

from pyqcc import ControlChartResult, xbar_one
from pyqcc._plot_spec import make_plot_spec


def test_multicolumn_individuals_repeat_row_labels_in_each_phase():
    chart = xbar_one(
        [[1, 4], [2, 5], [3, 6]],
        newdata=[[7, 9], [8, 10]],
        labels=["A", "B", "C"],
        newlabels=["D", "E"],
        std_dev=1,
    )
    spec = make_plot_spec(chart)
    assert spec.labels == tuple("ABCABCDEDE")
    assert spec.x == spec.y == tuple(range(1, 11))
    assert (spec.calibration_count, spec.separator) == (6, 6.5)
    assert make_plot_spec(chart, labels=range(10)).labels == tuple(map(str, range(10)))
    with pytest.raises(ValueError, match="per plotted point"):
        make_plot_spec(chart, labels=chart.labels + chart.new_labels)


def test_preserve_partial_center_and_overlapping_rules_in_saved_snapshot():
    chart = ControlChartResult(
        chart_type="xbar",
        data=[[1], [2]],
        statistics=(1, 2),
        sizes=(1, 1),
        new_data=[[3]],
        new_statistics=(3,),
        new_sizes=(1,),
        center=(10, 12),
        std_dev=(1, 2),
        lcl=(-1, -2, -3),
        ucl=(1, 2, 3),
        violations={"a": (2, None, 0, 2), "b": (None, 0), "unknown": (None,)},
    )
    spec = make_plot_spec(chart)
    assert spec.labels == ("1", "2", "3")
    assert spec.center[:2] == (10, 12) and isnan(spec.center[2])
    assert spec.std_dev is chart.std_dev
    assert spec.lcl is chart.lcl and spec.ucl is chart.ucl
    assert spec.violations == {"a": (3, 1), "b": (1,), "unknown": ()}
    assert spec.signalled_count == 2
    with pytest.raises(FrozenInstanceError):
        spec.separator = 2.5
    with pytest.raises(TypeError):
        spec.violations["a"] = ()
