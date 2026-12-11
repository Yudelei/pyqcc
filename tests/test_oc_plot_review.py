"""Discrete acceptance on the plotted scale and redraws on caller-owned axes."""

import numpy as np
import pytest
from scipy.special import ndtr, ndtri
from scipy.stats import binom, poisson

from pyqcc import oc_curves, pareto_analysis, plot_oc_curves, plot_pareto, qcc, xbar


def test_poisson_oc_excludes_the_out_of_control_zero():
    fit = qcc([10] * 3, type="c", newdata=[0], mode="exact")
    assert fit.violations["beyond_limits"] == (3,)
    assert 0 < fit.lcl[0] < 1 and 19 < fit.ucl[0] < 20
    beta = oc_curves(fit, grid=[0, 1]).beta
    expected = poisson.pmf(np.arange(1, 20), 1).sum()
    np.testing.assert_allclose(beta, [[0], [expected]], rtol=1e-14)


def test_binomial_oc_intersects_all_limit_rows_including_empty_intersection():
    for mode in ("qcc", "exact"):
        fit = qcc([0, 9], type="np", sizes=10, limits=[[0, 1], [8, 10]], mode=mode)
        if mode == "exact":
            assert oc_curves(fit, grid=[0, 0.5, 1]).beta == ((0,), (0,), (0,))
        else:
            with pytest.warns(UserWarning, match="discrete"):
                beta = oc_curves(fit, grid=[0.5]).beta
            assert beta[0][0] == pytest.approx(-0.9345703125)


@pytest.mark.parametrize("kind", ["p", "u"])
@pytest.mark.parametrize("border_included", [True, False])
def test_rate_limits_include_exactly_the_counts_accepted_by_chart(
    kind, border_included
):
    # 7/100 * 100 rounds above 7; 29/100 * 100 rounds below 29.
    lo, hi = 7 / 100, 29 / 100
    if not border_included:
        lo, hi = np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf)
    grid = [0.2] if kind == "p" else [20]
    counts = np.arange(101)
    fit = qcc(counts, type=kind, sizes=100, limits=(lo, hi), mode="exact")
    accepted = np.delete(counts, fit.violations["beyond_limits"])
    distribution = binom(100, grid[0]) if kind == "p" else poisson(grid[0])
    expected = distribution.pmf(accepted).sum()
    np.testing.assert_allclose(oc_curves(fit, grid=grid).beta, [[expected]], rtol=1e-13)


def test_small_upper_tail_oc_probability_survives_cdf_cancellation():
    fit = qcc([3], type="np", sizes=100, limits=(29.5, 30.5), mode="exact")
    expected = binom.pmf(30, 100, 0.01)
    assert oc_curves(fit, grid=[0.01]).beta[0][0] == pytest.approx(
        expected, rel=1e-13, abs=0
    )


@pytest.mark.parametrize("kind", ["xbar", "R", "S"])
def test_exact_oc_retains_finite_extreme_probability_limits(kind):
    conf = np.nextafter(1.0, 0.0)
    fit = qcc(
        [[1, 2], [2, 3]], type=kind, std_dev=1, confidence_level=conf, mode="exact"
    )
    tail = (1 - conf) / 2
    if kind == "xbar":
        # Choose a shift placing the chart upper bound at the shifted mean.
        grid = [-ndtri(tail) / np.sqrt(2)]
        expected = 0.5
    else:
        # For two observations, both the range and S are scaled |Z|.
        # The half-normal upper bound uses P(Z > z) = tail/2.
        grid = [8]
        expected = 2 * ndtr(-ndtri(tail / 2) / grid[0]) - 1
    np.testing.assert_allclose(
        oc_curves(fit, n=2, grid=grid).beta, [[expected]], rtol=1e-10
    )


@pytest.fixture
def axes():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    try:
        yield fig, ax
    finally:
        plt.close(fig)


def test_single_grid_point_has_a_visible_oc_marker(axes):
    _, ax = axes
    fit = xbar([[1, 2], [3, 4], [5, 6]])
    plot_oc_curves(oc_curves(fit, n=[2], grid=[0]), ax=ax)
    line = ax.lines[0]
    assert line.get_marker() == "o"
    np.testing.assert_allclose(line.get_ydata(), [0.99730020393674])


def test_pareto_redraw_reuses_its_twin_and_preserves_external_artists(axes):
    fig, ax = axes
    external = ax.twinx()
    external_line = external.axhline(42)
    plot_pareto(pareto_analysis({"A": 9, "B": 1}), ax=ax)
    right = fig.axes[-1]
    custom_line = right.axhline(70)

    ax.clear()
    plot_pareto(pareto_analysis({"X": 1, "Y": 1}), ax=ax)
    assert fig.axes == [ax, external, right]
    assert external_line in external.lines and custom_line in right.lines
    saved = [
        line for line in right.lines if line.get_gid() == "pyqcc-pareto-cumulative"
    ]
    assert len(saved) == 1
    np.testing.assert_array_equal(saved[0].get_ydata(), [50, 100])
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["X", "Y"]

    right.remove()
    ax.clear()
    plot_pareto(pareto_analysis({"Z": 1}), ax=ax)
    assert len(fig.axes) == 3 and fig.axes[-1] is not right


def test_pareto_zoom_keeps_percentages_on_their_frequency_scale(axes):
    import pickle

    from matplotlib import pyplot as plt

    fig, ax = axes
    plot_pareto(pareto_analysis([8, 2]), ax=ax)
    restored = pickle.loads(pickle.dumps(fig))
    try:
        for chart in (fig, restored):
            left, right = chart.axes
            left.set_ylim(-1, 20)
            chart.canvas.draw()
            assert right.get_ylim() == (-10, 200)
            np.testing.assert_allclose(
                left.transData.transform((0, 10))[1],
                right.transData.transform((0, 100))[1],
            )
            left.clear()
            plot_pareto(pareto_analysis([1, 1]), ax=left)
            left.set_ylim(-1, 5)
            chart.canvas.draw()
            assert right.get_ylim() == (-50, 250)
            left.clear()
            plot_pareto(pareto_analysis([0, 0]), ax=left)
            chart.canvas.draw()
            assert right.get_axes_locator() is None
    finally:
        plt.close(restored)
