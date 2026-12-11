"""Inspect the rendered artists on an Agg canvas, independent of screen resolution."""

import pickle
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

import pyqcc
from pyqcc import ControlChartResult, R, S, xbar, xbar_one
from pyqcc.plotting import plot_control_chart


@pytest.fixture
def pyplot():
    matplotlib = pytest.importorskip("matplotlib", reason="requires pyqcc[plot]")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    existing = set(plt.get_fignums())
    yield plt
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


def chart_artists(ax):
    return {obj.get_gid(): obj for obj in ax.get_children() if obj.get_gid()}


def test_default_chart_figure_round_trips_with_summary_and_redraws(pyplot):
    fig, ax = plot_control_chart(xbar_one([1, 2, 3]))
    fig.canvas.draw()
    restored = pickle.loads(pickle.dumps(fig))
    restored.canvas.draw()
    old = chart_artists(ax)["pyqcc-summary"]
    new = chart_artists(restored.axes[0])["pyqcc-summary"]
    assert new.get_text() == old.get_text()
    np.testing.assert_allclose(
        new.get_window_extent().bounds, old.get_window_extent().bounds
    )


@pytest.mark.parametrize("chart_type", ["p", "np", "c", "u"])
def test_attribute_charts_plot_saved_limits_and_phases(pyplot, chart_type):
    chart = getattr(pyqcc, chart_type)
    sizes = {} if chart_type == "c" else {"sizes": [10, 30, 20], "newsizes": [25, 24]}
    result = chart([1, 4, 2], newdata=[2, 20], **sizes)
    fig, ax = plot_control_chart(result)
    fig.canvas.draw()
    artists = chart_artists(ax)
    np.testing.assert_array_equal(
        artists["pyqcc-monitoring"].get_ydata(), result.new_statistics
    )
    assert artists["pyqcc-divider"].get_xdata()[0] == 3.5
    ucl = artists["pyqcc-ucl"]
    if chart_type == "c":
        assert np.all(np.asarray(ucl.get_ydata()) == result.ucl[0])
    else:
        np.testing.assert_array_equal(ucl.get_ydata(), result.ucl)
        assert ucl.get_drawstyle() == "steps-post"


@pytest.mark.parametrize("specs,draw_target", [((0, 8), True), ((None, 8), False)])
def test_capability_draws_precomputed_densities_and_valid_limits(
    pyplot, specs, draw_target
):
    fit = pyqcc.process_capability(xbar_one([1, 2, 4, 3]), specs)
    fit = replace(
        fit,
        bin_edges=(-2, 1, 7),
        bin_density=(0.2, 0.7),
        curve_x=(-3, 1, 5, 9),
        curve_density=(0.1, 0.4, 0.8, 0.0),
    )
    fig, ax = pyplot.subplots()
    assert pyqcc.plot_capability(fit, ax=ax, xlabel="mm") == (fig, ax)
    fig.canvas.draw()
    artists = chart_artists(ax)
    histogram = artists["pyqcc-histogram"].get_data()
    np.testing.assert_array_equal(histogram.edges, fit.bin_edges)
    np.testing.assert_array_equal(histogram.values, fit.bin_density)
    np.testing.assert_array_equal(artists["pyqcc-density"].get_xdata(), fit.curve_x)
    np.testing.assert_array_equal(
        artists["pyqcc-density"].get_ydata(), fit.curve_density
    )
    assert ("pyqcc-lsl" in artists) == (specs[0] is not None)
    assert ("pyqcc-target" in artists) == draw_target
    assert np.all(np.asarray(artists["pyqcc-usl"].get_xdata()) == specs[1])


def test_advanced_plots_use_saved_trajectories_and_indices(pyplot):
    # Artificial signals deliberately contradict the limits to catch re-detection.
    args = {"newdata": [5, -4], "center": 0, "std_dev": 1}
    smoothed = replace(
        pyqcc.ewma([1, 2, 3], **args), y=(1, 8, 3, 9, 7), violations=(4, 0)
    )
    sums = replace(
        pyqcc.cusum([1, 2, 3], **args),
        pos=(2, 8, 4, 1, 5),
        neg=(-1, -2, -1, -9, -8),
        violations={"upper": (0,), "lower": (2,)},
    )
    fig, (top, bottom) = pyplot.subplots(2, 1, layout="constrained")
    assert pyqcc.plot_ewma(smoothed, ax=top, labels=list("ABCDE")) == (fig, top)
    assert pyqcc.plot_cusum(sums, ax=bottom, add_stats=False) == (fig, bottom)
    fig.canvas.draw()
    artists, other = chart_artists(top), chart_artists(bottom)
    np.testing.assert_array_equal(
        artists["pyqcc-observed"].get_ydata(), [1, 2, 3, 5, -4]
    )
    for name in ("lcl", "ucl", "ewma"):
        line = artists[f"pyqcc-{name}"]
        actual = smoothed.y if name == "ewma" else getattr(smoothed, name)
        np.testing.assert_array_equal(line.get_ydata(), actual)
        assert line.get_drawstyle() == "default"
    np.testing.assert_array_equal(
        artists["pyqcc-signal-ewma"].get_data(), [[5, 1], [7, 1]]
    )
    for key in ("pos", "neg"):
        np.testing.assert_array_equal(
            other[f"pyqcc-{key}"].get_ydata(), getattr(sums, key)
        )
    np.testing.assert_array_equal(other["pyqcc-signal-lower"].get_data(), [[3], [-1]])
    np.testing.assert_array_equal(other["pyqcc-signal-upper"].get_data(), [[1], [2]])
    assert (
        artists["pyqcc-divider"].get_xdata()[0]
        == other["pyqcc-divider"].get_xdata()[0]
        == 3.5
    )
    assert "pyqcc-summary" not in other
    assert [label.get_text() for label in top.get_xticklabels()] == list("ABCDE")


@pytest.mark.parametrize("chart", [xbar, R, S, xbar_one])
def test_calibration_only_and_constant_limits(pyplot, chart):
    values = [2, 4, 9] if chart is xbar_one else [[2, 3], [4, 1], [9, 5]]
    result = chart(values)
    fig, ax = plot_control_chart(result, add_stats=False, legend=False)
    fig.canvas.draw()

    assert ax.figure is fig and ax.get_legend() is None
    artists = chart_artists(ax)
    assert {"pyqcc-monitoring", "pyqcc-divider", "pyqcc-summary"}.isdisjoint(artists)
    series = artists["pyqcc-calibration"]
    np.testing.assert_array_equal(series.get_xdata(), [1, 2, 3])
    np.testing.assert_array_equal(series.get_ydata(), result.statistics)
    for name, value in (
        ("center", result.center),
        ("lcl", result.lcl[0]),
        ("ucl", result.ucl[0]),
    ):
        assert np.all(np.asarray(artists[f"pyqcc-{name}"].get_ydata()) == value)


def test_variable_limits_step_at_next_group_and_monitoring_follows_calibration(pyplot):
    result = xbar([[2, 3], [4, 1, 2]], newdata=[[9, 5], [4, 2, 3, 1]])
    fig, ax = plot_control_chart(result, add_stats=False)
    fig.canvas.draw()
    artists = chart_artists(ax)
    for key, limits in (("pyqcc-ucl", result.ucl), ("pyqcc-lcl", result.lcl)):
        line = artists[key]
        vertices = line.get_path().vertices
        # R plot.qcc uses lines(..., type="s"). The horizontal plateau holds
        # the current group's limit all the way to the next group's position.
        for i, (previous, following) in enumerate(pairwise(limits), start=1):
            assert previous != following
            assert any(
                np.array_equal(start, (i + 1, previous))
                and np.array_equal(end, (i + 1, following))
                for start, end in pairwise(vertices)
            )
    trial, monitor = artists["pyqcc-calibration"], artists["pyqcc-monitoring"]
    np.testing.assert_array_equal(trial.get_xdata(), [1, 2])
    np.testing.assert_array_equal(monitor.get_xdata(), [3, 4])
    np.testing.assert_array_equal(monitor.get_ydata(), result.new_statistics)
    assert (trial.get_marker(), trial.get_linestyle()) != (
        monitor.get_marker(),
        monitor.get_linestyle(),
    )
    np.testing.assert_array_equal(artists["pyqcc-divider"].get_xdata(), [2.5, 2.5])


def test_renderer_uses_stored_statistics_rules_and_labels(pyplot):
    # Deliberately inconsistent with the raw observations, the supplied bounds,
    # and default SPC rules. A renderer that silently refits would change this.
    result = ControlChartResult(
        chart_type="xbar",
        data=[[99, 99], [99, 99], [99, 99]],
        statistics=[27, 17, 25],
        sizes=[2, 2, 2],
        new_data=[[99, 99], [99, 99]],
        new_statistics=[24, 18],
        new_sizes=[2, 2],
        labels=["A", "B", "C"],
        new_labels=["D", "E"],
        center=23,
        std_dev=8.25,
        lcl=[10],
        ucl=[34],
        violations={
            "beyond_limits": (4, None, 1),
            "violating_runs": (4, 0),
            "review": (3,),
        },
    )
    fig, ax = plot_control_chart(result, title="Gauge A", xlabel="Batch", ylabel="mm")
    fig.canvas.draw()
    artists = chart_artists(ax)
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == (
        "Gauge A",
        "Batch",
        "mm",
    )
    assert [tick.get_text() for tick in ax.get_xticklabels()] == list("ABCDE")
    np.testing.assert_array_equal(
        artists["pyqcc-calibration"].get_ydata(), [27, 17, 25]
    )
    np.testing.assert_array_equal(artists["pyqcc-center"].get_ydata(), [23, 23])
    for name, x, y in [
        ("beyond_limits", [5, 2], [18, 17]),
        ("violating_runs", [5, 1], [18, 27]),
        ("review", [4], [24]),
    ]:
        mark = artists[f"pyqcc-rule-{name}"]
        np.testing.assert_array_equal(mark.get_xdata(), x)
        np.testing.assert_array_equal(mark.get_ydata(), y)
        assert mark.get_label() in [t.get_text() for t in ax.get_legend().get_texts()]
    outside = artists["pyqcc-rule-beyond_limits"]
    runs = artists["pyqcc-rule-violating_runs"]
    assert outside.get_marker() != runs.get_marker()
    assert outside.get_color() != runs.get_color()
    summary = artists["pyqcc-summary"].get_text()
    for field in (
        "Groups 5",
        "Center 23",
        "StdDev 8.25",
        "LCL 10",
        "UCL 34",
        "Signalled 4",
    ):
        assert field in summary


@pytest.mark.parametrize("layout", [None, "constrained"])
def test_external_axes_compose_xbar_and_range_charts(pyplot, layout):
    groups = [[1, 3, 2], [2, 4, 1], [3, 1, 5], [4, 3, 1]]
    fig, axes = pyplot.subplots(2, 1, layout=layout)
    figures = pyplot.get_fignums()
    for ax, chart in zip(axes, (xbar, R), strict=True):
        returned = plot_control_chart(chart(groups), ax=ax, labels=["A", "B", "C", "D"])
        assert returned == (fig, ax)
    fig.canvas.draw()
    assert fig.axes == list(axes) and pyplot.get_fignums() == figures
    for ax in axes:
        assert [tick.get_text() for tick in ax.get_xticklabels()] == list("ABCD")
        summary = chart_artists(ax)["pyqcc-summary"].get_window_extent()
        assert fig.bbox.contains(*summary.min) and fig.bbox.contains(*summary.max)
        assert summary.ymax <= ax.xaxis.label.get_window_extent().ymin
    assert chart_artists(axes[0])["pyqcc-summary"].get_window_extent().ymin >= (
        axes[1].title.get_window_extent().ymax
    )


def test_empty_range_limits_do_not_create_spurious_lines(pyplot):
    result = R([[np.nan, np.nan]])
    fig, ax = plot_control_chart(result)
    fig.canvas.draw()
    artists = chart_artists(ax)
    assert {"pyqcc-lcl", "pyqcc-ucl"}.isdisjoint(artists)


def test_redrawing_manual_axes_preserves_available_space(pyplot):
    fig, ax = pyplot.subplots(layout="none")
    result = xbar_one([3, 1, 5])
    fig.canvas.draw()
    original = ax.get_position().bounds
    heights = []
    for _ in range(3):
        ax.clear()
        plot_control_chart(result, ax=ax)
        fig.canvas.draw()
        heights.append(ax.get_position().height)
    assert heights[0] < original[3]
    assert heights == [heights[0]] * 3
    ax.clear()
    plot_control_chart(result, ax=ax, add_stats=False)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_position().bounds, original, rtol=0, atol=1e-12)


def test_long_chart_ticks_include_last_point_and_preserve_explicit_labels(pyplot):
    result = xbar_one(range(26))
    fig, ax = plot_control_chart(result, add_stats=False)
    fig.canvas.draw()
    ticks = [tick.get_text() for tick in ax.get_xticklabels()]
    assert (ticks[0], ticks[-1]) == ("1", "26") and len(ticks) < 26
    ax.clear()
    labels = [f"B{i + 1}" for i in range(26)]
    plot_control_chart(result, ax=ax, labels=labels, add_stats=False)
    fig.canvas.draw()
    assert [tick.get_text() for tick in ax.get_xticklabels()] == labels
