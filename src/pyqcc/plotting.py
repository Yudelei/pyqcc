"""Optional Matplotlib rendering of immutable control chart results."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from itertools import cycle
from math import ceil, isfinite, isnan
from typing import TYPE_CHECKING

from ._plot_spec import (
    TimeChartSpec,
    make_capability_spec,
    make_mqcc_spec,
    make_plot_spec,
    make_time_spec,
)
from .ellipse import EllipseChartResult
from .multivariate import MultivariateControlChartResult
from .oc import OcCurvesResult
from .pareto import ParetoResult
from .results import (
    CapabilityResult,
    ControlChartResult,
    CusumResult,
    EwmaResult,
    Vector,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


_TITLES = {
    "xbar": ("Xbar chart", "Subgroup mean"),
    "R": ("R chart", "Subgroup range"),
    "S": ("S chart", "Subgroup standard deviation"),
    "xbar.one": ("Individuals chart", "Individual value"),
    "p": ("p chart", "Fraction nonconforming"),
    "np": ("np chart", "Number nonconforming"),
    "c": ("c chart", "Number of defects"),
    "u": ("u chart", "Defects per unit"),
    "g": ("g chart", "Waiting count between events"),
}


def _constant(values: Vector) -> bool:
    first = values[0]
    return all(value == first or (isnan(value) and isnan(first)) for value in values)


def _reference(ax, x, values, name, color, linestyle, label):
    if isinstance(values, tuple) and not values:
        return
    style = {
        "color": color,
        "linestyle": linestyle,
        "linewidth": 1.2,
        "label": label,
        "gid": f"pyqcc-{name}",
        "zorder": 2,
    }
    if isinstance(values, tuple) and not _constant(values):
        # R plot.qcc uses type="s": a vertical transition at the next point.
        ax.step(x, values, where="post", **style)
    else:
        ax.axhline(values[0] if isinstance(values, tuple) else values, **style)


def _display_value(value: float | Vector) -> str:
    if isinstance(value, tuple):
        if not value:
            return "—"
        if not _constant(value):
            return "variable"
        value = value[0]
    return "—" if isnan(value) else f"{value:.6g}"


class _FooterLocator:
    """Reserve a physical strip in a manual layout while the footer is visible."""

    def __init__(self, ax):
        self.previous = ax.get_axes_locator()
        # TightLayoutEngine asks the locator for the owning GridSpec.
        self.get_subplotspec = getattr(
            self.previous, "get_subplotspec", ax.get_subplotspec
        )

    def __call__(self, ax, renderer):
        from matplotlib.layout_engine import TightLayoutEngine
        from matplotlib.transforms import Bbox

        bounds = (
            self.previous(ax, renderer)
            if self.previous
            else ax.get_position(original=True)
        )
        figure = ax.get_figure(root=True)
        layout = figure.get_layout_engine()
        nested = ax.figure is not figure
        # Constrained layout and ordinary tight layout include the annotation.
        # Tight layout computes margins in root coordinates for a SubFigure.
        if layout is not None and not (
            nested and isinstance(layout, TightLayoutEngine)
        ):
            return bounds
        if not any(
            t.get_gid() == "pyqcc-summary" and t.get_visible() for t in ax.texts
        ):
            return bounds
        slot = ax.get_subplotspec()
        inches = 0.75 if slot is not None and not slot.is_last_row() else 0.45
        parent_height = ax.figure.bbox.height / figure.dpi
        bottom = bounds.y0 + inches / parent_height
        top = bounds.y1
        if nested:
            bottom = max(bottom, 0.88 / parent_height)
            top = min(top, 1 - 0.30 / parent_height)
        bottom = min(bottom, bounds.y0 + bounds.height * 0.5)
        top = max(top, bounds.y0 + bounds.height * 0.7)
        return Bbox.from_extents(bounds.x0, bottom, bounds.x1, top)


def _x_axis_bounds(ax, renderer):
    return ax.xaxis.get_tightbbox(renderer) or ax.bbox


def _summary(ax: Axes, text: str) -> None:
    previous = ax.get_axes_locator()
    if not isinstance(previous, _FooterLocator):
        ax.set_axes_locator(_FooterLocator(ax))

    # Anchor under the actual x-axis decorations, including rotated tick labels.
    ax.annotate(
        text,
        xy=(0.5, 0),
        xycoords=(ax.transAxes, partial(_x_axis_bounds, ax)),
        xytext=(0, -5),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8,
        linespacing=1.4,
        color="#445461",
        annotation_clip=False,
        gid="pyqcc-summary",
    )


def _axes(ax):
    try:
        from matplotlib import pyplot as plt
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ImportError("Plotting requires matplotlib. Install pyqcc[plot].") from exc
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    return ax


def _time_axis(ax, spec, show_all_ticks):
    stride = 1 if show_all_ticks else max(1, ceil(len(spec.x) / 12))
    ticks = list(spec.x[::stride])
    if ticks[-1] != spec.x[-1]:
        ticks.append(spec.x[-1])
    ax.set_xticks(ticks, [spec.labels[x - spec.x[0]] for x in ticks])
    ax.set_xlim(spec.x[0] - 0.5, spec.x[-1] + 0.5)
    if spec.separator is not None:
        ax.axvline(
            spec.separator,
            color="#667681",
            linestyle=":",
            linewidth=1.2,
            gid="pyqcc-divider",
            zorder=1.5,
        )


def _style_axes(ax, title, xlabel, ylabel, legend):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde2e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    if legend:
        if (
            ax.figure.get_layout_engine() is not None
            and ax.bbox.width / ax.figure.dpi >= 4.5
        ):
            ax.legend(
                loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, frameon=False
            )
        else:
            ax.legend(
                loc="best", ncols=2, fontsize=8, framealpha=0.95, handlelength=1.9
            )


def plot_control_chart(
    result: ControlChartResult,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    labels: Sequence[object] | None = None,
    add_stats: bool = True,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Draw a fitted result and return its (figure, axes).

    Display positions start at one. Labels, when supplied, cover calibration
    followed by monitoring. The footer counts distinct signalled points across
    all saved rules. Use add_stats=False or legend=False to omit either.
    """
    spec = make_plot_spec(result, labels=labels)
    ax = _axes(ax)

    cal = spec.calibration_count
    ax.plot(
        spec.x[:cal],
        spec.y[:cal],
        color="#345675",
        marker="o",
        markersize=4,
        linewidth=1.35,
        label="Calibration",
        gid="pyqcc-calibration",
        zorder=3,
    )
    if spec.separator is not None:
        ax.plot(
            spec.x[cal:],
            spec.y[cal:],
            color="#007773",
            marker="D",
            markersize=4,
            linewidth=1.35,
            linestyle="--",
            label="Monitoring",
            gid="pyqcc-monitoring",
            zorder=3,
        )

    _reference(ax, spec.x, spec.center, "center", "#467558", "-", "Center")
    _reference(ax, spec.x, spec.lcl, "lcl", "#935369", "--", "Control limits")
    _reference(ax, spec.x, spec.ucl, "ucl", "#935369", "--", "_nolegend_")

    custom_markers = cycle(("s", "^", "v", "D", "p", "h", "P", "*"))
    custom_colors = cycle(("#62498a", "#005c85", "#705530"))
    for name, positions in spec.violations.items():
        if not positions:
            continue
        if name == "beyond_limits":
            marker, color, size, label = "x", "#b43e28", 7.5, "Beyond limits"
        elif name == "violating_runs":
            marker, color, size, label = "o", "#986400", 11, "Violating runs"
        else:
            marker, color = next(custom_markers), next(custom_colors)
            size, label = 10, name
        ax.plot(
            positions,
            [spec.y[x - 1] for x in positions],
            linestyle="none",
            marker=marker,
            color=color,
            markersize=size,
            markerfacecolor="none",
            markeredgewidth=1.6,
            label=label,
            gid=f"pyqcc-rule-{name}",
            zorder=4,
        )

    default_title, default_ylabel = _TITLES.get(
        spec.chart_type, (f"{spec.chart_type} chart", "Statistic")
    )
    _time_axis(ax, spec, labels is not None)
    _style_axes(
        ax,
        default_title if title is None else title,
        "Group" if xlabel is None else xlabel,
        default_ylabel if ylabel is None else ylabel,
        legend,
    )
    if add_stats:
        _summary(
            ax,
            f"Groups {len(spec.x)}     Center {_display_value(spec.center)}     "
            f"StdDev {_display_value(spec.std_dev)}\n"
            f"Signalled {spec.signalled_count}     LCL {_display_value(spec.lcl)}     "
            f"UCL {_display_value(spec.ucl)}",
        )
    return ax.get_figure(root=True), ax


def plot_mqcc(
    result: MultivariateControlChartResult,
    *,
    ax: Axes | None = None,
    chart_all: bool = True,
    title: str | None = None,
    xlabel: str = "Group",
    ylabel: str = "Hotelling T²",
    add_stats: bool = True,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Render stored T² scores, control/prediction limits and global signals."""
    if not isinstance(result, MultivariateControlChartResult):
        raise TypeError("result must be a MultivariateControlChartResult")
    spec = make_mqcc_spec(result, chart_all)
    ax = _axes(ax)
    for phase, positions, scores in spec.phases:
        style = "o-" if phase == "Calibration" else "D--"
        ax.plot(
            positions,
            scores,
            style,
            markersize=4,
            linewidth=1.3,
            label=phase,
            gid="pyqcc-" + phase.lower(),
        )
    for name, bounds in spec.limits:
        prediction = name in ("LPL", "UPL")
        _reference(
            ax,
            spec.x,
            bounds,
            name.lower(),
            "#416e69" if prediction else "#935369",
            ":" if prediction else "--",
            name,
        )
    for name, positions, scores in spec.signals:
        if positions:
            control = name == "beyond_limits"
            ax.plot(
                positions,
                scores,
                linestyle="none",
                marker="x" if control else "o",
                markerfacecolor="none",
                markersize=8 if control else 11,
                color="#b43e28" if control else "#7b549d",
                label="Beyond control limits"
                if control
                else "Beyond prediction limits",
                gid="pyqcc-rule-" + name,
            )
    _time_axis(ax, spec, False)
    _style_axes(
        ax,
        f"{result.chart_type} chart" if title is None else title,
        xlabel,
        ylabel,
        legend,
    )
    if add_stats:
        _summary(
            ax,
            f"Calibration {len(result.statistics)}     Monitoring {len(result.new_statistics)}"
            f"     Variables {result.nvars}     Confidence {result.confidence_level:.6g}",
        )
    return ax.get_figure(root=True), ax


def plot_oc_curves(
    result: OcCurvesResult,
    *,
    ax: Axes | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str = "Probability of Type II error (β)",
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Plot the saved beta column for each sample size on its parameter grid."""
    if not isinstance(result, OcCurvesResult):
        raise TypeError("result must be an OcCurvesResult")
    ax = _axes(ax)
    for i, (n, beta) in enumerate(
        zip(result.n, zip(*result.beta, strict=True), strict=True)
    ):
        ax.plot(
            result.grid,
            beta,
            marker="o" if len(result.grid) == 1 else None,
            label=f"n = {n:g}",
            gid=f"pyqcc-oc-{i}",
        )
    if result.reference_point is not None:
        x, y = result.reference_point
        ax.plot(
            [x, x], [0, y], linestyle="--", color="#667681", gid="pyqcc-oc-reference"
        )
    ax.set_ylim(0, 1)
    _style_axes(
        ax,
        f"{result.chart_type} operating characteristic" if title is None else title,
        result.xlabel if xlabel is None else xlabel,
        ylabel,
        legend,
    )
    return ax.get_figure(root=True), ax


class _ParetoScaleLocator:
    """Keep the twin's percentage scale aligned when the frequency axis moves."""

    def __init__(self, left, right):
        self.left = left
        self.previous = right.get_axes_locator()
        self.get_subplotspec = getattr(
            self.previous, "get_subplotspec", right.get_subplotspec
        )
        self.base = 1.0

    def sync(self, right):
        bounds = tuple(v / self.base * 100 for v in self.left.get_ylim())
        if bounds != right.get_ylim():
            right.set_ylim(bounds, emit=False)

    def __call__(self, right, renderer):
        self.sync(right)
        if self.previous is not None:
            return self.previous(right, renderer)
        return right.get_position(original=True)


def plot_pareto(
    result: ParetoResult,
    *,
    ax: Axes | None = None,
    title: str = "Pareto chart",
    xlabel: str = "Category",
    ylabel: str = "Frequency",
    ylabel2: str = "Cumulative percentage",
) -> tuple[Figure, Axes]:
    """Render sorted counts on the returned axis and cumulative percentages on its twin."""
    if not isinstance(result, ParetoResult):
        raise TypeError("result must be a ParetoResult")
    ax = _axes(ax)
    from matplotlib.ticker import PercentFormatter

    x = range(len(result.categories))
    ax.bar(x, result.frequencies, color="#6288a3", label=ylabel)
    ax.set_xticks(x, result.categories)
    _style_axes(ax, title, xlabel, ylabel, False)
    # The caller may clear the primary axes between dashboard updates. The
    # cumulative curve lives on a separate twin which survives that clear.
    right = getattr(ax, "_pyqcc_pareto_twin", None)
    if right is None or right not in ax.figure.axes:
        right = ax.twinx()
        ax._pyqcc_pareto_twin = right
    else:
        for line in tuple(right.lines):
            if line.get_gid() == "pyqcc-pareto-cumulative":
                line.remove()
    right.plot(
        x,
        result.cumulative_percentages,
        color="#903f35",
        marker="o",
        label=ylabel2,
        gid="pyqcc-pareto-cumulative",
    )
    right.set_ylabel(ylabel2)
    right.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    # Align both zeroes and map the 100% tick to the saved frequency scale.
    locator = right.get_axes_locator()
    if isfinite(result.percentage_base) and result.percentage_base > 0:
        lo, hi = ax.get_ylim()
        hi = max(hi, result.percentage_base * 1.05)
        ax.set_ylim(lo, hi)
        if not isinstance(locator, _ParetoScaleLocator):
            locator = _ParetoScaleLocator(ax, right)
            right.set_axes_locator(locator)
        locator.base = result.percentage_base
        locator.sync(right)
    else:
        if isinstance(locator, _ParetoScaleLocator):
            right.set_axes_locator(locator.previous)
        right.relim()
        right.autoscale(axis="y")
    return ax.get_figure(root=True), ax


def plot_capability(
    result: CapabilityResult,
    *,
    ax: Axes | None = None,
    title: str = "Process capability",
    xlabel: str = "Measurement",
    ylabel: str = "Density",
    add_stats: bool = True,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Render the stored calibration histogram, fitted density and specification limits."""
    spec = make_capability_spec(result)
    ax = _axes(ax)
    ax.stairs(
        spec.density,
        spec.edges,
        fill=True,
        facecolor="#d8e7ef",
        edgecolor="#7392a6",
        label="Calibration",
        gid="pyqcc-histogram",
    )
    ax.plot(
        spec.curve_x,
        spec.curve_density,
        color="#345675",
        linewidth=1.7,
        label="Normal density",
        gid="pyqcc-density",
    )
    for label, point in spec.markers:
        target = label == "Target"
        ax.axvline(
            point,
            color="#467558" if target else "#935369",
            linestyle=":" if target else "--",
            label=label,
            gid=f"pyqcc-{label.lower()}",
        )
    _style_axes(ax, title, xlabel, ylabel, legend)
    if add_stats:
        indices = "     ".join(
            f"{name} {_display_value(index)}" for name, index in spec.indices
        )
        _summary(
            ax,
            f"Observations {spec.nobs}     Center {_display_value(spec.center)}     "
            f"StdDev {_display_value(spec.std_dev)}\n{indices}",
        )
    return ax.get_figure(root=True), ax


_CURVE_STYLES = {
    "observed": ("Group statistic", "#8696a1", "none", "+"),
    "ewma": ("EWMA", "#345675", "-", "o"),
    "lcl": ("Control limits", "#935369", "--", ""),
    "ucl": ("_nolegend_", "#935369", "--", ""),
    "pos": ("Upper CUSUM", "#345675", "-", "o"),
    "neg": ("Lower CUSUM", "#007773", "-", "D"),
}


def _plot_time(
    spec: TimeChartSpec, ax, title, xlabel, ylabel, all_ticks, add_stats, legend
):
    ax = _axes(ax)
    for name, values in spec.curves:
        label, color, line, marker = _CURVE_STYLES[name]
        ax.plot(
            spec.x,
            values,
            color=color,
            linestyle=line,
            marker=marker,
            markersize=4,
            linewidth=1.3,
            label=label,
            gid=f"pyqcc-{name}",
        )
    for name, value in spec.reference_lines:
        boundary = name in ("ldb", "udb")
        label = {"ldb": "Decision bounds", "center": "Center"}.get(name, "_nolegend_")
        _reference(
            ax,
            spec.x,
            value,
            name,
            "#935369" if boundary else "#467558",
            "--" if boundary else "-",
            label,
        )
    for name, positions, values in spec.signals:
        if positions:
            label = {
                "ewma": "Beyond limits",
                "upper": "Upper signal",
                "lower": "Lower signal",
            }[name]
            ax.plot(
                positions,
                values,
                linestyle="none",
                marker="x",
                color="#b43e28",
                markersize=8,
                markeredgewidth=1.7,
                label=label,
                gid=f"pyqcc-signal-{name}",
            )
    _time_axis(ax, spec, all_ticks)
    _style_axes(ax, title, xlabel, ylabel, legend)
    if add_stats:
        params = "     ".join(
            f"{key} {_display_value(value)}" for key, value in spec.parameters
        )
        _summary(
            ax,
            f"Groups {len(spec.x)}     Center {_display_value(spec.center)}     "
            f"StdDev {_display_value(spec.std_dev)}\n{params}",
        )
    return ax.get_figure(root=True), ax


def plot_ewma(
    result: EwmaResult,
    *,
    ax: Axes | None = None,
    title: str = "EWMA chart",
    xlabel: str = "Group",
    ylabel: str = "Group statistic",
    labels: Sequence[object] | None = None,
    add_stats: bool = True,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Plot raw statistics, the saved EWMA, and its time-varying limits."""
    if not isinstance(result, EwmaResult):
        raise TypeError("result must be an EwmaResult")
    return _plot_time(
        make_time_spec(result, labels=labels),
        ax,
        title,
        xlabel,
        ylabel,
        labels is not None,
        add_stats,
        legend,
    )


def plot_cusum(
    result: CusumResult,
    *,
    ax: Axes | None = None,
    title: str = "CUSUM chart",
    xlabel: str = "Group",
    ylabel: str = "Cumulative sum (standard errors)",
    labels: Sequence[object] | None = None,
    add_stats: bool = True,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Plot saved upper and lower cumulative sums on a common time axis."""
    if not isinstance(result, CusumResult):
        raise TypeError("result must be a CusumResult")
    return _plot_time(
        make_time_spec(result, labels=labels),
        ax,
        title,
        xlabel,
        ylabel,
        labels is not None,
        add_stats,
        legend,
    )


def plot_ellipse(
    result: EllipseChartResult,
    *,
    ax: Axes | None = None,
    show_id: bool = False,
    title: str = "Ellipse chart",
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend: bool = True,
) -> tuple[Figure, Axes]:
    """Draw the precomputed bivariate control contour and its marginal limits."""
    if not isinstance(result, EllipseChartResult):
        raise TypeError("result must be an EllipseChartResult")
    ax = _axes(ax)
    from matplotlib.collections import LineCollection

    primary_label = (
        "Calibration ellipse" if result.monitoring_t2_grid else "Control ellipse"
    )
    monitoring_label = "Monitoring ellipse"
    if result.within_phase_sizes_vary:
        primary_label = f"Control ellipse (n={result.contour_sizes[0]})"
        if result.monitoring_t2_grid:
            monitoring_label = f"Control ellipse (n={result.contour_sizes[1]})"
    boundary = LineCollection(
        result.segments,
        colors="#243647",
        linewidths=1.5,
        label=primary_label,
        gid="pyqcc-ellipse",
    )
    ax.add_collection(boundary)
    if result.monitoring_t2_grid:
        ax.add_collection(
            LineCollection(
                result.monitoring_segments,
                colors="#278075",
                linewidths=1.5,
                linestyles="--",
                label=monitoring_label,
                gid="pyqcc-monitoring-ellipse",
            )
        )
    for size, segments in zip(
        result.contour_sizes[2 if result.monitoring_t2_grid else 1 :],
        result.additional_segments,
        strict=True,
    ):
        ax.add_collection(
            LineCollection(
                segments,
                colors="#596778",
                linestyles=":",
                linewidths=1.5,
                label=f"Control ellipse (n={size})",
                gid=f"pyqcc-ellipse-n-{size}",
            )
        )
    for axis, lines, draw in (
        ("x", result.x_limits, ax.axvline),
        ("y", result.y_limits, ax.axhline),
    ):
        for line in lines:
            draw(
                line,
                color="#8d99a1",
                linestyle="--",
                linewidth=0.8,
                gid=f"pyqcc-ellipse-{axis}-limit",
            )
    ax.plot(
        *result.center,
        marker="+",
        markersize=11,
        color="#1c2730",
        linestyle="none",
        label="Center",
        gid="pyqcc-ellipse-center",
    )
    flagged = set(result.violations)
    for label, marker, color, selected in (
        (
            "Calibration",
            "o",
            "#286485",
            [
                i
                for i, idx in enumerate(result.indices)
                if idx < result.calibration_count
            ],
        ),
        (
            "Monitoring",
            "^",
            "#278075",
            [
                i
                for i, idx in enumerate(result.indices)
                if idx >= result.calibration_count
            ],
        ),
        (
            "Beyond limits",
            "x",
            "#b93b36",
            [i for i, idx in enumerate(result.indices) if idx in flagged],
        ),
    ):
        if selected:
            xs, ys = zip(*(result.points[i] for i in selected), strict=True)
            ax.plot(
                xs,
                ys,
                marker=marker,
                linestyle="none",
                color=color,
                label=label,
                gid="pyqcc-ellipse-" + label.lower().replace(" ", "-"),
            )
    if show_id:
        for point, label in zip(result.points, result.labels, strict=True):
            ax.annotate(
                label, point, xytext=(3, 3), textcoords="offset points", fontsize=8
            )
    ax.set_xlim(result.x_grid[0], result.x_grid[-1])
    ax.set_ylim(result.y_grid[0], result.y_grid[-1])
    _style_axes(
        ax,
        title,
        xlabel or result.variable_names[0],
        ylabel or result.variable_names[1],
        legend,
    )
    return ax.get_figure(root=True), ax
