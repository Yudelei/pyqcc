"""Compare geometric waiting-count charts to R qcc 2.7, including discrete jumps."""

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from pyqcc.charts import g
from pyqcc.plotting import plot_control_chart

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/geometric_golden.json").read_text("utf-8")
)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["id"])
def test_geometric_chart_against_r(case):
    inputs = case["input"].copy()
    if "confidence_hex" in case:
        inputs["confidence_level"] = float.fromhex(case["confidence_hex"])
    if "center_hex" in case:
        center = case["center_hex"]
        inputs["center"] = (
            float.fromhex(center)
            if isinstance(center, str)
            else list(map(float.fromhex, center))
        )
    if "error" in case:
        with pytest.raises(ValueError, match="sizes|positive"):
            g(**inputs)
        return

    skew_warning = any("quite skewed" in warning for warning in case["warnings"])
    with (
        pytest.warns(UserWarning, match="quite skewed")
        if skew_warning
        else nullcontext()
    ):
        fit = g(**inputs)
    expected = case["expected"]
    assert fit.chart_type == "g"
    assert fit.std_dev_method == ("specified" if "std_dev" in inputs else "geometric")
    for key in ("statistics", "new_statistics", "center", "std_dev"):
        value = np.asarray(getattr(fit, key), dtype=float)
        reference = np.asarray(expected[key], dtype=float)
        assert value.shape == reference.shape
        assert np.allclose(value, reference, rtol=1e-6, atol=1e-8, equal_nan=True)
    for key in ("sizes", "new_sizes"):
        assert getattr(fit, key) == tuple(expected[key])
    assert fit.nsigmas == expected["nsigmas"]
    if expected["confidence_level"] is None:
        assert fit.confidence_level is None
    else:
        assert fit.confidence_level == inputs["confidence_level"]
    for col, actual in enumerate((fit.lcl, fit.ucl)):
        raw = [row[col] for row in expected["limits_hex"]]
        reference = np.resize(
            [np.nan if x == "NA" else float.fromhex(x) for x in raw], len(actual)
        )
        if fit.limits_source == "confidence_level":
            np.testing.assert_array_equal(actual, reference)
            zeros = reference == 0
            np.testing.assert_array_equal(
                np.signbit(actual)[zeros], np.signbit(reference[zeros])
            )
        else:
            assert np.allclose(actual, reference, rtol=1e-6, atol=1e-8, equal_nan=True)
    assert fit.violations == {
        rule: tuple(None if i is None else i - 1 for i in indices)
        for rule, indices in expected["violations"].items()
    }


def test_exact_geometric_quantiles_at_a_jump_and_in_the_far_upper_tail():
    data = [2, 2, 2]
    assert g(data, confidence_level=0.75 + 1e-14).ucl[0] == 2
    assert g(data, confidence_level=0.75 + 1e-14, mode="exact").ucl[0] == 3
    # The nominal upper survival probability 2**-54 rounds away in 1 - tail.
    assert g(data, confidence_level=1 - 2**-53, mode="exact").ucl[0] == 53
    # P(X <= 2) = 1 - (3/4)**3. A binary64 log ratio can exceed 3 here.
    assert g([4, 4], confidence_level=0.15625, mode="exact").ucl[0] == 2


@pytest.mark.parametrize("level", [1e-17, 1e-32, float.fromhex("0x1p-1074")])
def test_positive_exact_geometric_interval_straddles_median_jump(level):
    fit = g([2, 2], newdata=[1], confidence_level=level, mode="exact")
    assert fit.lcl[-1] == 0 and fit.ucl[-1] == 1
    assert 2 not in fit.violations["beyond_limits"]


def test_geometric_plot_uses_saved_phases_limits_and_violations():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot

    fit = g([1, 2, 5], newdata=[7, 3], confidence_level=0.8)
    fig, ax = pyplot.subplots()
    try:
        assert plot_control_chart(fit, ax=ax) == (fig, ax)
        fig.canvas.draw()
        artists = {line.get_gid(): line for line in ax.lines}
        assert ax.get_title() == "g chart"
        np.testing.assert_array_equal(
            artists["pyqcc-monitoring"].get_ydata(), fit.new_statistics
        )
        assert np.all(np.asarray(artists["pyqcc-ucl"].get_ydata()) == fit.ucl[0])
        assert np.all(np.asarray(artists["pyqcc-lcl"].get_ydata()) == fit.lcl[0])
        indices = fit.violations["beyond_limits"]
        np.testing.assert_array_equal(
            artists["pyqcc-rule-beyond_limits"].get_xdata(), [i + 1 for i in indices]
        )
    finally:
        pyplot.close(fig)
