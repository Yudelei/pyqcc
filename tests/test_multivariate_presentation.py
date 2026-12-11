"""Verify the plotting layer projects stored fields, including phase indices."""

from dataclasses import replace

import numpy as np
import pytest

import pyqcc


@pytest.fixture
def figure():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot

    fig, ax = pyplot.subplots(layout="constrained")
    try:
        yield fig, ax
        fig.canvas.draw()
    finally:
        pyplot.close(fig)


def _fit():
    return pyqcc.mqcc(
        [[0, 2], [2, 0], [1, 3], [6, 4], [3, 2]],
        newdata=[[0, 5], [4, 7]],
        pred_limits=True,
        newlabels=["late A", "late B"],
    )


@pytest.mark.parametrize("chart_all", [True, False])
def test_mqcc_plots_precomputed_state_on_global_axis(figure, chart_all):
    fig, ax = figure
    fit = replace(
        _fit(),
        statistics=(7, 8, 9, 10, 11),
        new_statistics=(3, 14),
        limits=((0, 10), (1, 13)),
        pred_limits=((0, 22),),
        violations={"beyond_limits": (2, 6), "beyond_pred_limits": (5,)},
    )
    assert pyqcc.plot_mqcc(fit, ax=ax, chart_all=chart_all) == (fig, ax)
    lines = {ln.get_gid(): ln for ln in ax.lines}
    np.testing.assert_array_equal(lines["pyqcc-monitoring"].get_ydata(), [3, 14])
    np.testing.assert_array_equal(lines["pyqcc-monitoring"].get_xdata(), [6, 7])
    np.testing.assert_array_equal(
        lines["pyqcc-rule-beyond_limits"].get_xdata(), [3, 7] if chart_all else [7]
    )
    np.testing.assert_array_equal(
        lines["pyqcc-rule-beyond_pred_limits"].get_ydata(), [3]
    )
    np.testing.assert_array_equal(
        lines["pyqcc-ucl"].get_ydata(),
        [10, 13, 10, 13, 10, 13, 10] if chart_all else [13, 10],
    )
    assert lines["pyqcc-ucl"].get_drawstyle() == "steps-post"
    assert ("pyqcc-divider" in lines) == chart_all
    assert [t.get_text() for t in ax.get_xticklabels()][-2:] == ["late A", "late B"]


def test_oc_plots_saved_columns_and_reference(figure):
    fig, ax = figure
    oc = pyqcc.oc_curves(pyqcc.xbar([[1, 2], [3, 4]]), n=[2, 3], grid=[0, 1])
    oc = replace(oc, beta=((0.2, 0.4), (0.5, 0.6)), reference_point=(0.75, 0.9))
    assert pyqcc.plot_oc_curves(oc, ax=ax) == (fig, ax)
    for line, column in zip(ax.lines[:2], ((0.2, 0.5), (0.4, 0.6)), strict=True):
        np.testing.assert_array_equal(line.get_ydata(), column)
        np.testing.assert_array_equal(line.get_xdata(), oc.grid)
    np.testing.assert_array_equal(ax.lines[2].get_xdata(), (0.75, 0.75))


def test_pareto_draws_two_physical_scales(figure):
    fig, ax = figure
    result = replace(
        pyqcc.pareto_analysis({"A": 4, "B": 5}), cumulative_percentages=(40, 80)
    )
    assert pyqcc.plot_pareto(result, ax=ax) == (fig, ax)
    right = fig.axes[1]
    assert right.get_ylabel() == "Cumulative percentage"
    assert [p.get_height() for p in ax.patches] == [5, 4]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["B", "A"]
    np.testing.assert_array_equal(right.lines[0].get_ydata(), [40, 80])
    np.testing.assert_allclose(
        np.array(ax.get_ylim()) / result.percentage_base * 100, right.get_ylim()
    )


def test_text_reports_for_all_new_result_types():
    t2 = _fit()
    cases = [
        (
            t2,
            [
                "Calibration groups = 5",
                "Monitoring groups = 2",
                "Prediction limits",
                "beyond_pred_limits (0-based)",
            ],
        ),
        (pyqcc.stats_t2_single([[0, 1], [1, 5], [4, 0], [2, 4]]), ["T²", "Covariance"]),
        (pyqcc.limits_t2(10, 3, 2, 0.95), ["Control limits", "Prediction limits"]),
        (
            pyqcc.ellipse_chart(t2, ngrid=12),
            ["T² contour level", "Displayed points = 7"],
        ),
        (
            pyqcc.oc_curves(pyqcc.xbar([[1, 2], [3, 4]])),
            ["Type II error", "Sample sizes"],
        ),
        (
            pyqcc.pareto_analysis({"b": 4, "a": 4}),
            ["b\t4\t4\t50\t50\na\t4\t8\t50\t100"],
        ),
    ]
    for result, expected in cases:
        text = pyqcc.format_summary(result)
        assert all(line in text for line in expected)
