# SPDX-License-Identifier: GPL-2.0-or-later
# Pretty bounds and contour conventions follow R's pretty.c and contour-common.h.
# Copyright 1995–2025 The R Core Team; 1995–1996 R. Gentleman and R. Ihaka.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
# License: charts/GPL-2.txt. Sources: https://svn.r-project.org/R/branches/R-4-6-branch/src/
"""Bivariate T² control regions and their marginal Shewhart reference limits."""

from dataclasses import MISSING, dataclass, fields
from math import ceil, floor, isfinite, log10, sqrt
from numbers import Integral
from operator import index

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erfcinv, erfinv

from .charts.measurement import xbar, xbar_one
from .multivariate import MultivariateControlChartResult, _known_covariance

type Point = tuple[float, float]
type Segment = tuple[Point, Point]


@dataclass(frozen=True, slots=True, kw_only=True)
class EllipseChartResult:
    """Contour segments and points in the original two measurement units.

    Grid rows correspond to x, columns to y, matching R's contour matrix.
    Displayed point indices and violations refer to the full combined series.
    x_limits/y_limits hold the marginal control lines, in R column order.
    For a combined chart with different phase sizes, t2_grid and segments
    describe calibration. monitoring_t2_grid and monitoring_segments use the
    same axes and control level with the monitoring subgroup size.
    contour_sizes identifies the size of each boundary in display order.
    Additional known-parameter subgroup sizes have their own contours.
    """

    variable_names: tuple[str, str]
    center: Point
    contour_level: float
    confidence_level: float
    marginal_confidence_level: float
    correct_multiple: bool
    x_limits: tuple[float, ...]
    y_limits: tuple[float, ...]
    x_grid: tuple[float, ...]
    y_grid: tuple[float, ...]
    t2_grid: tuple[tuple[float, ...], ...]
    segments: tuple[Segment, ...]
    points: tuple[Point, ...]
    indices: tuple[int, ...]
    labels: tuple[str, ...]
    calibration_count: int
    violations: tuple[int, ...]
    monitoring_t2_grid: tuple[tuple[float, ...], ...] = ()
    monitoring_segments: tuple[Segment, ...] = ()
    contour_sizes: tuple[int, ...] = ()
    additional_segments: tuple[tuple[Segment, ...], ...] = ()
    within_phase_sizes_vary: bool = False

    def __setstate__(self, state):
        # Older frozen-slot pickles end before the optional contour metadata.
        # Keep the saved geometry; the original subgroup sizes are unavailable.
        saved = iter(state)
        for field in fields(self):
            value = next(saved, field.default)
            if value is MISSING:
                raise ValueError(f"ellipse pickle is missing {field.name}")
            object.__setattr__(self, field.name, value)

    def __post_init__(self) -> None:
        for field in ("x_limits", "y_limits", "x_grid", "y_grid", "center"):
            object.__setattr__(self, field, tuple(map(float, getattr(self, field))))
        for field in ("points", "t2_grid", "monitoring_t2_grid"):
            object.__setattr__(
                self,
                field,
                tuple(tuple(map(float, row)) for row in getattr(self, field)),
            )
        for field in ("segments", "monitoring_segments"):
            object.__setattr__(self, field, _segments(getattr(self, field)))
        object.__setattr__(
            self, "additional_segments", tuple(map(_segments, self.additional_segments))
        )
        object.__setattr__(self, "contour_sizes", tuple(map(index, self.contour_sizes)))
        for field in ("variable_names", "labels"):
            object.__setattr__(self, field, tuple(map(str, getattr(self, field))))
        for field in ("indices", "violations"):
            object.__setattr__(self, field, tuple(map(index, getattr(self, field))))
        if not len(self.indices) == len(self.labels) == len(self.points):
            raise ValueError(
                "ellipse points, labels and indices must have equal lengths"
            )
        if (
            len(self.variable_names) != 2
            or len(self.center) != 2
            or any(len(p) != 2 for p in self.points)
        ):
            raise ValueError("ellipse points and center must be bivariate")
        grids = (
            (self.t2_grid, self.monitoring_t2_grid)
            if self.monitoring_t2_grid
            else (self.t2_grid,)
        )
        for grid in grids:
            if len(grid) != len(self.x_grid) or any(
                len(row) != len(self.y_grid) for row in grid
            ):
                raise ValueError("T² grid dimensions must match its coordinate axes")


def _segments(lines) -> tuple[Segment, ...]:
    segments = tuple(tuple(tuple(map(float, p)) for p in line) for line in lines)
    if any(len(line) != 2 or any(len(p) != 2 for p in line) for line in segments):
        raise ValueError("ellipse segments must consist of two bivariate endpoints")
    return segments


def _pretty_bounds(values: np.ndarray) -> Point:
    """Endpoints of base::pretty(values, n=1), with its default unit biases."""
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("cannot determine ellipse range from missing points")
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    largest = max(abs(lo), abs(hi)) or 1.0
    if span < largest * (4.2 * np.finfo(float).eps):
        span = 0.75 * (9 + largest / 10 if largest > 10 else largest)
    info = np.finfo(float)
    cell = min(max(span, info.tiny * 2**-20), info.max / 1.25)
    base = 10.0 ** floor(log10(cell))
    unit = base
    for factor, bias in ((2, 1.5), (5, 2.75), (10, 1.5)):
        if factor * base - cell >= bias * (cell - unit):
            break
        unit = factor * base
    first, last = floor(lo / unit + 1e-10), ceil(hi / unit - 1e-10)
    lo, hi = min(lo, first * unit), max(hi, last * unit)
    if first == last:
        return lo, lo
    # pretty.default snaps negligible members of its final sequence to zero.
    delta = hi / (last - first) - lo / (last - first)
    return (
        0.0 if abs(lo) < 1e-14 * delta else lo,
        0.0 if abs(hi) < 1e-14 * delta else hi,
    )


def _axis_grid(values, lines, supplied, ngrid):
    if supplied is None:
        reference = list(lines)
        if np.isfinite(values).any():
            reference.extend(_pretty_bounds(values))
        bounds = (np.min(reference), np.max(reference))
    else:
        bounds = np.asarray(supplied, dtype=float)
    if (
        np.shape(bounds) != (2,)
        or not np.isfinite(bounds).all()
        or bounds[0] >= bounds[1]
    ):
        raise ValueError("ellipse axis limits must be two increasing finite values")
    return np.linspace(*bounds, ngrid)


def _contour_segments(x, y, z, level) -> tuple[Segment, ...]:
    # R displaces vertices exactly on the level by a fraction of the full
    # vertical range before linearly interpolating each crossed cell edge.
    heights = np.where(z == level, z + 0.001 * np.ptp(z), z)
    below = heights < level
    corners = [below[:-1, :-1], below[1:, :-1], below[:-1, 1:], below[1:, 1:]]
    crossed = np.logical_or.reduce([corner != corners[0] for corner in corners[1:]])
    segments = []
    for i, j in np.argwhere(crossed):
        bottom_left, bottom_right = (i, j), (i + 1, j)
        top_left, top_right = (i, j + 1), (i + 1, j + 1)
        edges = (
            (bottom_left, bottom_right),
            (bottom_left, top_left),
            (bottom_right, top_right),
            (top_left, top_right),
        )
        intersections = []
        for a, b in edges:
            if below[a] == below[b]:
                continue
            fraction = (level - heights[a]) / (heights[b] - heights[a])
            intersections.append(
                (
                    float(x[a[0]] + fraction * (x[b[0]] - x[a[0]])),
                    float(y[a[1]] + fraction * (y[b[1]] - y[a[1]])),
                )
            )
        if len(intersections) == 4:
            intersections.sort(key=lambda point: point[0])
        segments.extend(zip(intersections[::2], intersections[1::2], strict=True))
    return tuple(segments)


def ellipse_chart(
    result: MultivariateControlChartResult,
    *,
    chart_all: bool = True,
    ngrid: int = 50,
    confidence_level: float | None = None,
    correct_multiple: bool = True,
    xlim: ArrayLike | None = None,
    ylim: ArrayLike | None = None,
) -> EllipseChartResult:
    """Compute the control contour and marginal limits used by qcc::ellipseChart.

    The contour uses the fitted chart's control limit. confidence_level affects
    the two marginal charts, optionally applying sqrt(confidence_level).
    chart_all=False selects monitoring observations when they are available.
    The contour for each displayed phase uses that phase's subgroup size.
    """
    if not isinstance(result, MultivariateControlChartResult) or result.nvars != 2:
        raise ValueError("ellipse_chart requires a bivariate mqcc result")
    if not result.limits:
        raise ValueError("ellipse_chart requires control limits for its contour level")
    if isinstance(ngrid, bool) or not isinstance(ngrid, Integral) or ngrid < 2:
        raise ValueError("ngrid must be an integer of at least 2")
    level = float(np.asarray(result.limits).ravel(order="F")[1])
    if not isfinite(level):
        raise ValueError("ellipse contour level must be finite")
    confidence = (
        result.confidence_level if confidence_level is None else float(confidence_level)
    )
    if not 0 < confidence < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    start = result.ngroups if result.new_means and not chart_all else 0
    points = (result.means + result.new_means)[start:]
    coords = np.asarray(points)
    sizes = (result.sizes + result.new_sizes)[start:]
    primary = sizes[0]
    monitoring = result.new_sizes[0] if chart_all and result.new_sizes else primary
    contour_sizes = tuple(dict.fromkeys((primary, monitoring, *sizes)))
    second_grid = monitoring != primary
    known = result.parameter_mode == "known"
    if known:
        if level < 0:
            raise ValueError(
                "known-parameter ellipse requires a nonnegative contour level"
            )
        model = _known_covariance(result.cov, 2)
        center = np.asarray(result.center)
        marginal_confidence = sqrt(confidence) if correct_multiple else confidence
        if correct_multiple and confidence > 0.5:
            # 1 - sqrt(confidence) loses a full bit of tail probability
            # for confidence adjacent to one. Rationalize the complement.
            alpha = (1 - confidence) / (1 + marginal_confidence)
            z_score = sqrt(2) * erfcinv(alpha)
        else:
            z_score = sqrt(2) * erfinv(marginal_confidence)
        standard_errors = model.scales / np.sqrt(contour_sizes)[:, None]
        widths = z_score * standard_errors
        marginal_limits = np.concatenate((center - widths, center + widths)).T
        radii = model.scales * (sqrt(level) / sqrt(min(contour_sizes)))
        axis_limits = [
            (*lines, x - r, x + r)
            for lines, x, r in zip(marginal_limits, center, radii, strict=True)
        ]
    else:
        alpha = 1.0 - confidence
        if correct_multiple:
            alpha = 1.0 - sqrt(1.0 - alpha)
        marginal_confidence = 1.0 - alpha
        data = np.asarray(result.data)
        marginal_limits = []
        fit = xbar_one if result.size == 1 else xbar
        for axis in range(2):
            ref = fit(data[:, :, axis], confidence_level=marginal_confidence, rules={})
            if len(set(ref.sizes)) == 1 or result.size == 1:
                marginal_limits.append((ref.lcl[0], ref.ucl[0]))
            else:
                marginal_limits.append(ref.lcl + ref.ucl)
        axis_limits = marginal_limits
    x = _axis_grid(coords[:, 0], axis_limits[0], xlim, ngrid)
    y = _axis_grid(coords[:, 1], axis_limits[1], ylim, ngrid)
    offsets = np.stack(
        np.meshgrid(x - result.center[0], y - result.center[1], indexing="ij"), axis=-1
    )
    if known:
        distance_sq = model.squared_distance(offsets)
        # Draw the analytic contour even when outliers or a very narrow tilted
        # ellipse leave no grid vertex in its interior. The axes clip the view.
        angles = np.linspace(0, 2 * np.pi, 4 * (ngrid - 1), endpoint=False)
        circle = np.column_stack((np.cos(angles), np.sin(angles)))
        unit_ellipse = ((circle @ model.factor.T) * model.scales) * sqrt(level)
        contours = []
        for n in contour_sizes:
            vertices = center + unit_ellipse / sqrt(n)
            contours.append(zip(vertices, np.roll(vertices, -1, axis=0), strict=True))
    else:
        inv = np.linalg.inv(result.cov)
        distance_sq = np.sum((offsets @ inv) * offsets, axis=-1)
        contours = [
            _contour_segments(x, y, n * distance_sq, level) for n in contour_sizes
        ]
    z = primary * distance_sq
    monitoring_z = monitoring * distance_sq if second_grid else ()
    if not np.isfinite(z).all() or not np.isfinite(monitoring_z).all():
        raise ValueError("ellipse grid contains non-finite T² values")
    return EllipseChartResult(
        variable_names=result.variable_names,
        center=result.center,
        contour_level=level,
        confidence_level=confidence,
        marginal_confidence_level=marginal_confidence,
        correct_multiple=correct_multiple,
        x_limits=marginal_limits[0],
        y_limits=marginal_limits[1],
        x_grid=x,
        y_grid=y,
        t2_grid=z,
        segments=contours[0],
        monitoring_t2_grid=monitoring_z,
        monitoring_segments=contours[1] if second_grid else (),
        contour_sizes=contour_sizes,
        additional_segments=contours[2 if second_grid else 1 :],
        within_phase_sizes_vary=(
            (not start and len(set(result.sizes)) > 1) or len(set(result.new_sizes)) > 1
        ),
        points=points,
        indices=tuple(range(start, start + len(points))),
        labels=(result.labels + result.new_labels)[start:],
        calibration_count=result.ngroups,
        violations=tuple(
            i
            for i in result.violations.get("beyond_limits", ())
            if i is not None and i >= start
        ),
    )
