"""Structural contracts shared by analysis and visualization."""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace

import numpy as np
import pytest

from pyqcc import (
    CapabilityResult,
    ControlChartResult,
    StdDevResult,
    cusum,
    mqcc,
    process_capability,
    xbar_one,
)


def test_chart_keeps_immutable_snapshots_and_combined_limits():
    data = np.array([[1.0, 2.0], [2.0, 3.0]])
    upper = np.array([3.0, 3.1, 3.2])
    violations = {"beyond_limits": [2]}
    result = ControlChartResult(
        chart_type="xbar",
        data=data,
        statistics=[1.5, 2.5],
        sizes=[2, 2],
        new_data=[[2.2, 4.4]],
        new_statistics=[3.3],
        new_sizes=[2],
        center=2,
        std_dev=0.5,
        lcl=[0],
        ucl=upper,
        violations=violations,
    )
    data[0, 0] = upper[0] = 100
    violations["beyond_limits"].clear()
    assert result.data[0] == (1, 2)
    assert result.ucl == (3, 3.1, 3.2)
    assert result.lcl == (0, 0, 0)
    assert result.violations["beyond_limits"] == (2,)
    with pytest.raises(FrozenInstanceError):
        result.mode = "exact"
    with pytest.raises(TypeError):
        result.violations["beyond_limits"] = (1,)
    with pytest.raises(ValueError, match="outside"):
        replace(result, violations={"violating_runs": [3]})
    with pytest.raises(ValueError, match="ucl"):
        replace(result, ucl=[3, 4])


def test_variable_center_and_sizes():
    sizes = [2**54 + 1, 2**54 + 2]
    result = ControlChartResult(
        chart_type="np",
        data=[[1], [0]],
        statistics=[1, 0],
        sizes=sizes,
        center=np.array([0.5, 0.7]),
        std_dev=np.array([0.4, 0.6]),
        lcl=[0],
        ucl=[1, 2],
        nsigmas=None,
        confidence_level=0.95,
    )
    assert result.center == (0.5, 0.7)
    assert result.std_dev == (0.4, 0.6)
    assert result.sizes == tuple(sizes)
    assert result.new_statistics == ()
    assert not hasattr(result, "__dict__")


def test_capability_keeps_numerical_plot_series_and_intervals():
    intervals = {"cp": [0.8, 1.3]}
    density = np.array([0.5, 0.5])
    result = CapabilityResult(
        nobs=8,
        center=0,
        std_dev=1,
        lsl=-3,
        usl=3,
        target=0,
        nsigmas=3,
        confidence_level=0.95,
        cp=1,
        cpl=1,
        cpu=1,
        cpk=1,
        cpm=1,
        cpmk=1,
        confidence_intervals=intervals,
        expected_tails=(0.00135, 0.00135),
        observed_tails=(0, 0),
        bin_edges=[-1, 0, 1],
        bin_density=density,
        curve_x=[-1, 0, 1],
        curve_density=[0.242, 0.399, 0.242],
    )
    intervals["cp"][0] = 0
    density[0] = 0
    assert result.confidence_intervals["cp"] == (0.8, 1.3)
    assert result.bin_density == (0.5, 0.5)
    with pytest.raises(TypeError):
        result.confidence_intervals["cp"] = (0, 1)
    with pytest.raises(ValueError, match="edges"):
        replace(result, bin_edges=[])


def test_sigma_result_is_frozen():
    result = StdDevResult(chart_type="xbar", method="RMSDF", std_dev=0.5, mode="qcc")
    with pytest.raises(FrozenInstanceError):
        result.std_dev = 1.0


@pytest.mark.parametrize(
    ("result", "field"),
    [
        (xbar_one([1, 2, 3], newdata=[15], rules=("qcc", "nelson")), "violations"),
        (cusum([1, 2, 3], std_dev=1), "violations"),
        (process_capability(xbar_one([1, 2, 3]), [0, 4]), "confidence_intervals"),
        (mqcc([[1, 2], [3, 4], [0, 2], [3, 1]]), "violations"),
    ],
    ids=["shewhart", "cusum", "capability", "multivariate"],
)
def test_result_mappings_export_and_round_trip(result, field):
    original = getattr(result, field)
    exported = asdict(result)
    assert exported[field] == original
    assert json.loads(json.dumps(exported))[field] == {
        name: list(values) for name, values in original.items()
    }
    exported[field].clear()
    assert original
    with pytest.raises(TypeError):
        dict.clear(original)
    for restored in (deepcopy(result), pickle.loads(pickle.dumps(result))):
        assert restored == result
        mapping = getattr(restored, field)
        with pytest.raises(TypeError):
            mapping["extra"] = ()
        with pytest.raises((TypeError, AttributeError)):
            mapping.update({"extra": ()})


def test_worker_returns_a_read_only_chart():
    with ProcessPoolExecutor(max_workers=1) as pool:
        chart = pool.submit(xbar_one, [1, 2, 3], newdata=[15]).result(timeout=60)
    assert chart.violations["beyond_limits"] == (3,)


def test_result_vectors_keep_numpy_masks_when_replacing_chart_fields():
    chart = xbar_one([1, 2, 3])
    masked = np.ma.array([0, 99, 2], mask=[False, True, False])
    result = replace(chart, statistics=masked)
    np.testing.assert_equal(result.statistics, (0, np.nan, 2))


def test_masked_control_and_specification_limits_preserve_missing_sides():
    limits = np.ma.array([[-1, 7], [-1, 7]], mask=[[0, 1], [0, 0]])
    chart = xbar_one([10, 10], center=0, std_dev=1, limits=limits)
    assert chart.violations["beyond_limits"] == (None, 1)
    assert np.isnan(chart.ucl[0])
    multivariate = mqcc(
        [[1, 0], [3, 0]],
        center=[0, 0],
        cov=np.eye(2),
        limits=limits,
        parameter_mode="known",
    )
    assert multivariate.violations["beyond_limits"] == (None, 1)
    cap = process_capability(chart, np.ma.array([0, 7], mask=[1, 0]))
    assert cap.lsl is None and np.isnan(cap.cp) and np.isfinite(cap.cpu)
    with pytest.raises(TypeError):
        chart.violations["beyond_limits"] = ()
