"""Regression cases for replicate pairing, known covariance, and phase-specific T²."""

import pickle
from dataclasses import asdict, fields, replace

import numpy as np
import pandas as pd
import pytest

from pyqcc import ellipse_chart, mqcc, plot_ellipse, stats_t2


def test_known_covariance_rejects_asymmetry_in_small_units():
    with pytest.raises(ValueError, match="symmetric positive definite"):
        mqcc(
            [[1e-5, 1e-5], [0, 0]],
            center=[0, 0],
            cov=[[1e-10, 5e-9], [0, 1e-10]],
            parameter_mode="known",
        )


@pytest.mark.parametrize("units", [[1, 1], [1e-3, 2e3]])
def test_nearly_symmetric_known_covariance_scores_both_phases_consistently(units):
    units = np.array(units)
    covariance = np.array([[1, 0.5], [0.50000001, 1]]) * np.outer(units, units)
    original = covariance.copy()
    data = np.array([[1.0, -2.0], [0.5, 1.5]]) * units
    result = mqcc(
        data, newdata=data, center=[0, 0], cov=covariance, parameter_mode="known"
    )
    symmetric = (original + original.T) / 2
    np.testing.assert_array_equal(covariance, original)
    np.testing.assert_array_equal(result.cov, np.asarray(result.cov).T)
    np.testing.assert_allclose(result.cov, symmetric, rtol=1e-15, atol=0)
    expected = np.sum(data * np.linalg.solve(symmetric, data.T).T, axis=1)
    np.testing.assert_allclose(result.statistics, expected, rtol=1e-12)
    np.testing.assert_allclose(result.new_statistics, expected, rtol=1e-12)


def _variables():
    return (
        pd.DataFrame([[0, 2], [0, 4], [1, 2], [1, 3]], columns=["rep1", "rep2"]),
        pd.DataFrame([[0, 1], [1, 2], [0, 2], [2, 4]], columns=["rep1", "rep2"]),
    )


def test_grouped_dataframes_pair_observations_by_replicate():
    x, y = _variables()
    # Independently pair each of the four group samples before pooling.
    expected_cov = np.mean(
        [
            np.cov(xrow, yrow)
            for xrow, yrow in zip(x.to_numpy(), y.to_numpy(), strict=True)
        ],
        axis=0,
    )
    reordered = y[["rep2", "rep1"]]
    chart = mqcc({"x": x, "y": reordered}, newdata={"x": x, "y": reordered})
    np.testing.assert_allclose(chart.cov, expected_cov)
    np.testing.assert_allclose(chart.statistics[-1], 6.665094339622641)
    expected_data = np.stack((x.to_numpy(), y.to_numpy()), axis=-1)
    np.testing.assert_array_equal(chart.data, expected_data)
    np.testing.assert_array_equal(chart.new_data, expected_data)
    np.testing.assert_allclose(stats_t2([x, reordered]).cov, expected_cov)


@pytest.mark.parametrize("columns", [["rep1", "rep3"], ["rep1", "rep1"]])
def test_grouped_dataframes_reject_unpaired_replicates_in_either_phase(columns):
    x, y = _variables()
    invalid = y.set_axis(columns, axis="columns")
    with pytest.raises(ValueError, match="replicate labels"):
        mqcc({"x": x, "y": invalid})
    with pytest.raises(ValueError, match="replicate labels"):
        mqcc({"x": x, "y": y}, newdata={"x": x, "y": invalid})


def _unequal_grouped_chart():
    return mqcc(
        np.array([[[-1, -1], [1, 1]], [[1, -1], [-1, 1]], [[0, 0], [2, 2]]]),
        newdata=np.array([[[1.5, 0]] * 4]),
        center=[0, 0],
        cov=np.eye(2),
        parameter_mode="known",
        confidence_level=0.95,
    )


_GRID = {"ngrid": 5, "xlim": [-3, 3], "ylim": [-3, 3]}


def test_ellipse_uses_monitoring_sample_size_for_its_grid_and_contour():
    chart = _unequal_grouped_chart()
    watch = ellipse_chart(chart, chart_all=False, **_GRID)
    both = ellipse_chart(chart, **_GRID)
    assert watch.calibration_count == chart.ngroups
    assert watch.points == ((1.5, 0),)
    # Both grids contain the exact monitoring point at x[3], y[2].
    assert watch.t2_grid[3][2] == chart.new_statistics[0] == 9
    assert both.t2_grid[3][2] == 4.5 < watch.contour_level < 9
    assert watch.violations == (3,)
    assert both.monitoring_t2_grid == watch.t2_grid
    assert both.monitoring_segments == watch.segments
    assert both.segments != watch.segments
    assert watch.monitoring_t2_grid == watch.monitoring_segments == ()


def test_mixed_phase_ellipse_plot_draws_both_precomputed_contours():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    region = ellipse_chart(_unequal_grouped_chart(), **_GRID)
    fig, ax = plt.subplots()
    try:
        plot_ellipse(region, ax=ax)
        geometries = {artist.get_gid(): artist for artist in ax.collections}
        np.testing.assert_array_equal(
            geometries["pyqcc-ellipse"].get_segments(), region.segments
        )
        np.testing.assert_array_equal(
            geometries["pyqcc-monitoring-ellipse"].get_segments(),
            region.monitoring_segments,
        )
        assert "Calibration ellipse" in ax.get_legend_handles_labels()[1]
        assert "Monitoring ellipse" in ax.get_legend_handles_labels()[1]
    finally:
        plt.close(fig)


def test_sequence_of_grouped_frames_checks_group_indices_in_both_phases():
    x, y = _variables()
    x.index = y.index = list("ABCD")
    result = mqcc([x, y], newdata=[x, y])
    assert result.labels == result.new_labels == tuple("ABCD")
    with pytest.raises(ValueError, match="group labels"):
        mqcc([x, y.iloc[::-1]])
    with pytest.raises(ValueError, match="group labels"):
        mqcc([x, y], newdata=[x, y.iloc[::-1]])
    with pytest.raises(ValueError, match="group labels"):
        mqcc([x.set_axis(["A", "A", "B", "C"]), y.set_axis(["A", "A", "B", "C"])])


_KNOWN = {
    "center": [0, 0],
    "cov": np.eye(2),
    "parameter_mode": "known",
    "confidence_level": 0.95,
}


def test_known_population_group_means_retain_cancelling_measurements():
    data = {"x": [[1e20, 10, -1e20]], "y": [[0, 0, 0]]}
    fit = mqcc(data, newdata=data, limits=(0, 40), **_KNOWN)
    assert fit.means == fit.new_means == ((10 / 3, 0),)
    assert fit.statistics == pytest.approx([100 / 3])
    assert fit.statistics == fit.new_statistics
    assert fit.violations["beyond_limits"] == ()


def test_known_correlated_covariance_at_subnormal_measurement_scale():
    unit = np.nextafter(0.0, 1.0)
    scale = np.sqrt(unit)
    # [[1,1],[1,2]] is positive definite and its inverse diagonal is [2,1].
    fit = mqcc(
        [[scale, 0], [0, scale]],
        center=[0, 0],
        cov=[[unit, unit], [unit, 2 * unit]],
        parameter_mode="known",
    )
    assert fit.statistics == pytest.approx((2, 1))


def test_known_ellipse_corrected_joint_confidence_retains_its_tail():
    from scipy.special import ndtri

    confidence = np.nextafter(1.0, 0.0)
    chart = mqcc([[0, 0]], **(_KNOWN | {"confidence_level": confidence}))
    bound = -ndtri((1 - confidence) / (2 * (1 + np.sqrt(confidence))))
    region = ellipse_chart(chart)
    np.testing.assert_allclose(region.x_limits, [-bound, bound], rtol=1e-14)
    np.testing.assert_allclose(region.y_limits, region.x_limits, rtol=0)


def test_padding_does_not_change_known_scores_or_violations():
    # First mean is (2,0): at one complete replicate T²=4, at two T²=8.
    groups = np.full((2, 4, 2), np.nan)
    groups[0, 2] = [2, 0]
    groups[1, :2] = [2, 0]
    result = mqcc(groups, newdata=groups[::-1], **_KNOWN)
    assert result.sizes == (1, 2) and result.new_sizes == (2, 1)
    assert result.statistics == (4, 8) and result.new_statistics == (8, 4)
    assert result.violations["beyond_limits"] == (1, 2)
    individual = mqcc([[2, 0]], newdata=groups[:1], **_KNOWN)
    assert individual.statistics == individual.new_statistics == (4,)


@pytest.mark.parametrize("calibration", [True, False])
@pytest.mark.parametrize("row", [[0, np.nan], [np.nan, np.nan]])
def test_known_fit_requires_at_least_one_completely_observed_replicate(
    calibration, row
):
    with pytest.raises(ValueError, match="complete"):
        mqcc([row] if calibration else [[0, 0]], newdata=[row], **_KNOWN)


@pytest.mark.parametrize("units", [[1, 1e-9], [1e150, 1e-155]])
def test_known_covariance_scores_and_ellipse_are_invariant_to_measurement_units(units):
    scale = np.asarray(units)
    points = np.array([[1, 1], [0, 0], [-1, 1]]) * scale
    result = mqcc(points, newdata=points, **(_KNOWN | {"cov": np.diag(scale**2)}))
    np.testing.assert_allclose(result.statistics, [2, 0, 2])
    np.testing.assert_allclose(result.new_statistics, result.statistics)
    region = ellipse_chart(result)
    vertices = np.asarray(region.segments)[:, 0, :] / scale
    np.testing.assert_allclose(np.sum(vertices**2, axis=1), region.contour_level)


def test_known_default_ellipse_includes_population_boundary_and_uses_known_margins():
    result = mqcc([[0, 0], [0.01, 0.01], [-0.01, -0.01]], **_KNOWN)
    region = ellipse_chart(result, correct_multiple=False)
    radius = np.sqrt(result.limits[0][1])
    assert region.x_grid[0] <= -radius <= radius <= region.x_grid[-1]
    assert region.y_grid[0] <= -radius <= radius <= region.y_grid[-1]
    assert region.segments
    np.testing.assert_allclose(region.x_limits, [-1.959963984540054, 1.959963984540054])
    # Even a single observation at the known center determines a valid grid.
    assert ellipse_chart(mqcc([[0, 0]], **_KNOWN)).segments
    clipped = ellipse_chart(result, xlim=[-0.1, 0.1])
    assert (clipped.x_grid[0], clipped.x_grid[-1]) == (-0.1, 0.1)


def test_known_ellipse_draws_each_distinct_effective_size():
    groups = np.full((3, 3, 2), np.nan)
    for i in range(3):
        groups[i, : i + 1] = [1, 0]
    result = mqcc(groups, newdata=groups[::-1], **_KNOWN)
    region = ellipse_chart(result)
    assert region.contour_sizes == (1, 3, 2)
    curves = (region.segments, region.monitoring_segments, *region.additional_segments)
    for size, curve in zip(region.contour_sizes, curves, strict=True):
        vertices = np.asarray(curve)[:, 0, :]
        np.testing.assert_allclose(
            size * np.sum(vertices**2, axis=1), region.contour_level
        )
    monitor = ellipse_chart(result, chart_all=False)
    assert monitor.contour_sizes == (3, 2, 1)
    assert not monitor.monitoring_segments


def test_extra_size_ellipse_plot_uses_precomputed_contours():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    result = mqcc(np.array([[[0, 0], [np.nan, np.nan]], [[1, 0], [1, 0]]]), **_KNOWN)
    region = ellipse_chart(result)
    fig, ax = plot_ellipse(region)
    try:
        extra = next(c for c in ax.collections if c.get_gid() == "pyqcc-ellipse-n-2")
        np.testing.assert_array_equal(
            extra.get_segments(), region.additional_segments[0]
        )
    finally:
        plt.close(fig)


def test_two_sizes_shared_by_both_phases_have_size_labels():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    groups = np.array([[[0, 0], [np.nan, np.nan]], [[1, 0], [1, 0]]])
    chart = mqcc(groups, newdata=groups[::-1], **_KNOWN)
    region = ellipse_chart(chart)
    assert region.contour_sizes == (1, 2) and region.monitoring_t2_grid
    assert region.additional_segments == ()
    fig, ax = plot_ellipse(region)
    try:
        labels = [collection.get_label() for collection in ax.collections]
        assert labels == ["Control ellipse (n=1)", "Control ellipse (n=2)"]
    finally:
        plt.close(fig)


def _legacy_pickle(monkeypatch, obj, last_field):
    # Frozen slotted dataclasses write field values in declaration order.
    names = [field.name for field in fields(obj)]
    names = names[: names.index(last_field) + 1]
    with monkeypatch.context() as patch:
        patch.setattr(
            type(obj),
            "__getstate__",
            lambda self: [getattr(self, name) for name in names],
        )
        payload = pickle.dumps(obj)
    return pickle.loads(payload)


def test_load_061_mqcc_pickle_keeps_nominal_sizes_for_saved_scores(monkeypatch):
    groups = np.array([[[2, 0], [np.nan, np.nan]]])
    monitor = np.pad(groups, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan)
    current = mqcc(groups, newdata=monitor, **_KNOWN)
    old = replace(current, statistics=(8.0,), new_statistics=(12.0,))
    restored = _legacy_pickle(monkeypatch, old, "violations")
    assert restored.sizes == (2,) and restored.new_sizes == (3,)
    assert restored.statistics == (8.0,) and restored.new_statistics == (12.0,)
    assert asdict(restored)["sizes"] == (2,)
    assert ellipse_chart(restored).contour_sizes == (2, 3)
    assert pickle.loads(pickle.dumps(restored)).new_sizes == (3,)


def test_load_061_ellipse_pickle_retains_geometry_without_new_fields(monkeypatch):
    region = ellipse_chart(_unequal_grouped_chart())
    restored = _legacy_pickle(monkeypatch, region, "monitoring_segments")
    assert restored.contour_sizes == restored.additional_segments == ()
    assert not restored.within_phase_sizes_vary
    assert restored.segments == region.segments
    assert restored.monitoring_segments == region.monitoring_segments
    assert asdict(restored)["contour_sizes"] == ()
    assert repr(pickle.loads(pickle.dumps(restored))) == repr(restored)
