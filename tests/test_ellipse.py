"""Bivariate grid, marginal control lines, and contour geometry from R graphics."""

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from pyqcc.ellipse import _pretty_bounds, ellipse_chart
from pyqcc.multivariate import mqcc
from pyqcc.plotting import plot_ellipse

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/ellipse_golden.json").read_bytes()
)
CASES = GOLDEN["cases"]


@pytest.mark.parametrize("case", GOLDEN["axis_probes"])
def test_default_ellipse_range_against_r_pretty(case):
    np.testing.assert_allclose(
        _pretty_bounds(np.array(case["input"])), case["bounds"], rtol=1e-6, atol=1e-8
    )


def chart(case):
    inputs = case["input"]
    return mqcc(
        inputs["data"],
        type=inputs["type"],
        newdata=inputs["newdata"],
        **dict(inputs["chart"]),
    )


def canonical_segments(segments):
    lines = np.asarray(segments, dtype=float).reshape(-1, 2, 2)

    # R stitches the cell segments into directed polylines. Segment orientation
    # and path order are arbitrary, so compare their two-dimensional geometry.
    def key(point):
        return tuple(np.round(point, decimals=9))

    normalized = [sorted(segment, key=key) for segment in lines]
    return sorted(normalized, key=lambda segment: (key(segment[0]), key(segment[1])))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_ellipse_against_r(case):
    fit = chart(case)
    options = case["input"]["ellipse"]
    if "error" in case:
        with pytest.raises(ValueError):
            ellipse_chart(fit, **options)
        return
    result = ellipse_chart(fit, **options)
    expected = case["expected"]
    for actual, field in (
        (result.points, "points"),
        (result.t2_grid, "z"),
        (result.x_grid, "x"),
        (result.y_grid, "y"),
        (result.contour_level, "level"),
        (result.marginal_confidence_level, "marginal_confidence"),
        (result.x_limits, "x_limits"),
        (result.y_limits, "y_limits"),
        (canonical_segments(result.segments), "segments"),
    ):
        target = (
            expected[field]
            if field != "segments"
            else canonical_segments(expected[field])
        )
        np.testing.assert_allclose(actual, target, rtol=1e-6, atol=1e-8)
    assert result.indices == tuple(i - 1 for i in expected["indices"])
    assert result.violations == tuple(i - 1 for i in expected["violations"])
    assert result.labels == tuple(
        (fit.labels + fit.new_labels)[i] for i in result.indices
    )


def test_ellipse_parameter_edges_and_frozen_geometry():
    fit = chart(CASES[0])
    original = ellipse_chart(fit)
    assert len(original.x_grid) == len(original.y_grid) == 50
    mutable = np.array(original.segments)
    result = replace(original, segments=mutable)
    assert result.segments == original.segments
    mutable.flat[0] += 10
    assert result.segments == original.segments
    with pytest.raises(FrozenInstanceError):
        result.points = ()
    for options in (
        {"confidence_level": 1},
        {"ngrid": 1},
        {"ngrid": 3.5},
        {"ylim": [1, 1]},
    ):
        with pytest.raises(ValueError):
            ellipse_chart(fit, **options)
    with pytest.raises(ValueError, match="bivariate"):
        ellipse_chart(mqcc([[1], [3], [2], [4]]))


def test_plot_ellipse_uses_stored_geometry_and_monitoring_indices():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    from matplotlib import pyplot as plt

    case = next(c for c in CASES if c["id"] == "calibration_plus_monitoring")
    result = ellipse_chart(chart(case), ngrid=11)
    result = replace(result, segments=(((50, 10), (60, 20)),), violations=(3, 16))
    fig, ax = plt.subplots()
    try:
        assert plot_ellipse(result, ax=ax, show_id=True) == (fig, ax)
        fig.canvas.draw()
        np.testing.assert_array_equal(ax.collections[0].get_segments(), result.segments)
        highlights = next(
            line for line in ax.lines if line.get_gid() == "pyqcc-ellipse-beyond-limits"
        )
        np.testing.assert_array_equal(
            highlights.get_xydata(), [result.points[3], result.points[16]]
        )
        assert tuple(text.get_text() for text in ax.texts) == result.labels
        assert (ax.get_xlabel(), ax.get_ylabel()) == result.variable_names
    finally:
        plt.close(fig)
