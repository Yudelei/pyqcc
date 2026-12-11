"""Backend-independent coordinates for a fitted control chart."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import nan
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .multivariate import MultivariateControlChartResult

from .results import (
    CapabilityResult,
    ControlChartResult,
    CusumResult,
    EwmaResult,
    Vector,
    _ImmutableSnapshot,
    _ResultMapping,
)


@dataclass(frozen=True, slots=True)
class PlotSpec(_ImmutableSnapshot):
    """One-based display positions in calibration-then-monitoring order.

    Varying limit and center vectors use a post-step at each x, matching
    plot.qcc's type="s". A phase separator belongs halfway between points.
    Violations contain display positions, in the order provided by each rule.
    """

    chart_type: str
    x: tuple[int, ...]
    y: Vector
    calibration_count: int
    separator: float | None
    labels: tuple[str, ...]
    center: float | Vector
    std_dev: float | Vector
    lcl: Vector
    ucl: Vector
    violations: Mapping[str, tuple[int, ...]]
    signalled_count: int


def _phase_labels(labels: tuple[str, ...], count: int, start: int) -> tuple[str, ...]:
    if not labels:
        return tuple(map(str, range(start, start + count)))
    # Labels describe input rows. Multicolumn individuals statistics visit
    # all those rows once per column, separately in each phase.
    return labels * (count // len(labels))


def _point_labels(result, labels, count, calibration) -> tuple[str, ...]:
    if labels is None:
        return _phase_labels(result.labels, calibration, 1) + _phase_labels(
            result.new_labels, count - calibration, calibration + 1
        )
    ticks = (labels,) if isinstance(labels, str) else tuple(map(str, labels))
    if len(ticks) != count:
        raise ValueError("labels must contain one label per plotted point")
    return ticks


def make_plot_spec(
    result: ControlChartResult, *, labels: Sequence[object] | None = None
) -> PlotSpec:
    """Project the saved chart state onto display coordinates for any renderer."""
    if not isinstance(result, ControlChartResult):
        raise TypeError("result must be a ControlChartResult")
    y = result.statistics + result.new_statistics
    count = len(y)
    calibration = len(result.statistics)
    ticks = _point_labels(result, labels, count, calibration)

    center = result.center
    if isinstance(center, tuple):
        if len(center) == 1:
            center = center[0]
        elif len(center) < count:
            # R plots center[indices]; a calibration-only center vector
            # has no recorded value for a monitoring point.
            center += (nan,) * (count - len(center))
    # An R NA index identifies no point. Keep known indices even when the
    # corresponding observation is missing, so the summary reflects the rules.
    positions = {
        name: tuple(dict.fromkeys(i + 1 for i in indices if i is not None))
        for name, indices in result.violations.items()
    }
    return PlotSpec(
        chart_type=result.chart_type,
        x=tuple(range(1, count + 1)),
        y=y,
        calibration_count=calibration,
        separator=calibration + 0.5 if result.new_statistics else None,
        labels=ticks,
        center=center,
        std_dev=result.std_dev,
        lcl=result.lcl,
        ucl=result.ucl,
        violations=_ResultMapping(positions),
        signalled_count=len({x for group in positions.values() for x in group}),
    )


@dataclass(frozen=True, slots=True)
class CapabilityPlotSpec:
    edges: Vector
    density: Vector
    curve_x: Vector
    curve_density: Vector
    markers: tuple[tuple[str, float], ...]
    indices: tuple[tuple[str, float], ...]
    nobs: int
    center: float
    std_dev: float


def make_capability_spec(result: CapabilityResult) -> CapabilityPlotSpec:
    if not isinstance(result, CapabilityResult):
        raise TypeError("result must be a CapabilityResult")
    markers = (
        ("LSL", result.lsl),
        ("USL", result.usl),
        ("Target", result.target if result.has_target else None),
    )
    indices = [
        (name, getattr(result, name.lower()))
        for name in ("Cp", "Cpl", "Cpu", "Cpk", "Cpm")
    ]
    if result.cpmk is not None:
        indices.append(("Cpmk", result.cpmk))
    return CapabilityPlotSpec(
        edges=result.bin_edges,
        density=result.bin_density,
        curve_x=result.curve_x,
        curve_density=result.curve_density,
        markers=tuple((name, value) for name, value in markers if value is not None),
        indices=tuple(indices),
        nobs=result.nobs,
        center=result.center,
        std_dev=result.std_dev,
    )


@dataclass(frozen=True, slots=True)
class TimeChartSpec:
    x: tuple[int, ...]
    labels: tuple[str, ...]
    separator: float | None
    curves: tuple[tuple[str, Vector], ...]
    reference_lines: tuple[tuple[str, float], ...]
    signals: tuple[tuple[str, tuple[int, ...], Vector], ...]
    parameters: tuple[tuple[str, float], ...]
    center: float
    std_dev: float


def _signal_points(name, indices, values):
    # Only project the saved global indices onto the corresponding saved curve.
    return name, tuple(i + 1 for i in indices), tuple(values[i] for i in indices)


@dataclass(frozen=True, slots=True)
class MqccPlotSpec:
    x: tuple[int, ...]
    labels: tuple[str, ...]
    separator: float | None
    phases: tuple[tuple[str, tuple[int, ...], Vector], ...]
    limits: tuple[tuple[str, Vector], ...]
    signals: tuple[tuple[str, tuple[int, ...], Vector], ...]


def make_mqcc_spec(
    result: MultivariateControlChartResult, chart_all: bool
) -> MqccPlotSpec:
    """Project stored T² values and both sets of limits onto global positions."""
    values = result.statistics + result.new_statistics
    cal = len(result.statistics)
    start = cal if result.new_statistics and not chart_all else 0
    x = tuple(range(start + 1, len(values) + 1))
    phases = []
    if start == 0:
        phases.append(("Calibration", x[:cal], result.statistics))
    if result.new_statistics:
        phases.append(
            (
                "Monitoring",
                tuple(range(cal + 1, len(values) + 1)),
                result.new_statistics,
            )
        )
    bounds = []
    for rows, names in (
        (result.limits, ("LCL", "UCL")),
        (result.pred_limits, ("LPL", "UPL")),
    ):
        if rows:
            for col, name in enumerate(names):
                bounds.append((name, tuple(rows[(i - 1) % len(rows)][col] for i in x)))
    signals = []
    for name in ("beyond_limits", "beyond_pred_limits"):
        indices = [
            i
            for i in result.violations.get(name, ())
            if i is not None and start <= i < len(values)
        ]
        signals.append(_signal_points(name, indices, values))
    return MqccPlotSpec(
        x=x,
        labels=(result.labels + result.new_labels)[start:],
        separator=cal + 0.5 if chart_all and result.new_statistics else None,
        phases=tuple(phases),
        limits=tuple(bounds),
        signals=tuple(signals),
    )


def make_time_spec(result: EwmaResult | CusumResult, *, labels=None) -> TimeChartSpec:
    if not isinstance(result, (EwmaResult, CusumResult)):
        raise TypeError("an EwmaResult or CusumResult is required")
    cal = len(result.statistics)
    count = cal + len(result.new_statistics)
    if isinstance(result, EwmaResult):
        curves = (
            ("observed", result.statistics + result.new_statistics),
            ("ewma", result.y),
            ("lcl", result.lcl),
            ("ucl", result.ucl),
        )
        refs = (("center", result.center),)
        signals = (_signal_points("ewma", result.violations, result.y),)
        params = (("λ", result.lambda_), ("Sigma multiplier", result.nsigmas))
    else:
        # qcc's one-point CUSUM may carry a second NA. R plots only x[1:n].
        curves = (("pos", result.pos[:count]), ("neg", result.neg[:count]))
        refs = (("zero", 0.0), ("ldb", result.ldb), ("udb", result.udb))
        signals = (
            _signal_points("upper", result.violations["upper"], result.pos),
            _signal_points("lower", result.violations["lower"], result.neg),
        )
        params = (
            ("Decision interval", result.decision_interval),
            ("Shift (SE)", result.se_shift),
        )
    signalled = {position for _, positions, _ in signals for position in positions}
    return TimeChartSpec(
        x=result.x,
        labels=_point_labels(result, labels, count, cal),
        separator=cal + 0.5 if result.new_statistics else None,
        curves=curves,
        reference_lines=refs,
        signals=signals,
        parameters=(*params, ("Signalled", len(signalled))),
        center=result.center,
        std_dev=result.std_dev,
    )
