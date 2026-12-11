"""用已有 pyqcc Result 编排工程仪表板、异常明细和纯数值回退。"""

import argparse
import json
import re
import warnings
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from pyqcc import (
    CapabilityResult,
    ControlChartResult,
    CusumResult,
    EllipseChartResult,
    EwmaResult,
    MultivariateControlChartResult,
    OcCurvesResult,
    ParetoResult,
    ellipse_chart,
    plot_capability,
    plot_control_chart,
    plot_cusum,
    plot_ellipse,
    plot_ewma,
    plot_mqcc,
    plot_oc_curves,
    plot_pareto,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

if __package__:
    from .preflight_check import run_cli
    from .spc_language import Language, localized_summary
else:
    from preflight_check import run_cli
    from spc_language import Language, localized_summary

type Chart = (
    ControlChartResult | EwmaResult | CusumResult | MultivariateControlChartResult
)
type Plottable = (
    Chart | CapabilityResult | EllipseChartResult | ParetoResult | OcCurvesResult
)


def _font_fallback(ax: "Axes") -> None:
    """Preserve the caller's typography and add installed CJK fonts to actual text."""
    from matplotlib import font_manager
    from matplotlib.text import Text

    fonts = font_manager.get_font_names()
    available = [
        f
        for f in (
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "PingFang SC",
            "SimHei",
            "WenQuanYi Zen Hei",
            "SimSun",
        )
        if f in fonts
    ]
    if available:
        for text in ax.findobj(Text):
            if any(ord(c) >= 0x2E80 for c in text.get_text()):
                text.set_fontfamily(
                    list(dict.fromkeys([*text.get_fontfamily(), *available]))
                )


def plot_localized(
    result: Plottable, *, ax: "Axes | None" = None, lang: str | None = None, **options
) -> tuple["Figure", "Axes"]:
    """Render with pyqcc. Only localize its own captions, keeping data labels verbatim."""
    language = Language.resolve(lang)
    renderers = {
        ControlChartResult: plot_control_chart,
        CapabilityResult: plot_capability,
        MultivariateControlChartResult: plot_mqcc,
        EllipseChartResult: plot_ellipse,
        ParetoResult: plot_pareto,
        EwmaResult: plot_ewma,
        CusumResult: plot_cusum,
        OcCurvesResult: plot_oc_curves,
    }
    renderer = next(
        (fn for typ, fn in renderers.items() if isinstance(result, typ)), None
    )
    if renderer is None:
        raise TypeError("Expected a plottable pyqcc result")
    if isinstance(result, ParetoResult):
        options.setdefault("ylabel", language.label("Frequency"))
        options.setdefault("ylabel2", language.label("Cumulative percentage"))
    previous_legend = ax.get_legend() if ax is not None else None
    prior_annotations = (
        set(ax.texts)
        if ax is not None and isinstance(result, EllipseChartResult)
        else set()
    )
    fig, axis = renderer(result, ax=ax, **options)
    # Lot identifiers and category/variable names are literal data, even when they
    # contain dollar signs. Leave mathematical formatting available for custom titles.
    if isinstance(result, EllipseChartResult):
        identifiers = [text for text in axis.texts if text not in prior_annotations]
        if not options.get("xlabel"):
            identifiers.append(axis.xaxis.label)
        if not options.get("ylabel"):
            identifiers.append(axis.yaxis.label)
    elif isinstance(
        result,
        (
            ControlChartResult,
            EwmaResult,
            CusumResult,
            MultivariateControlChartResult,
            ParetoResult,
        ),
    ):
        identifiers = axis.get_xticklabels()
    else:
        identifiers = ()
    for text in identifiers:
        text.set_parse_math(False)
        text.set_usetex(False)
    if options.get("title") is None:
        axis.set_title(language.label(axis.get_title()))
    if not isinstance(
        result, EllipseChartResult
    ):  # ellipse axis names identify source variables
        if options.get("xlabel") is None:
            axis.set_xlabel(language.label(axis.get_xlabel()))
        if options.get("ylabel") is None:
            axis.set_ylabel(language.label(axis.get_ylabel()))
    legend = axis.get_legend()
    handles, labels = axis.get_legend_handles_labels()
    captions = []
    for handle, label in zip(handles, labels, strict=True):
        gid = getattr(handle, "get_gid", lambda: None)() or ""
        caption = label
        if gid.startswith("pyqcc-"):
            caption = (
                language.rule(gid.removeprefix("pyqcc-rule-"))
                if isinstance(result, ControlChartResult)
                and gid.startswith("pyqcc-rule-")
                else language.label(label)
            )
            handle.set_label(caption)
        captions.append(caption)
    if legend is not None and legend is not previous_legend:
        # In a supplied Axes an unrelated artist may have the same English caption.
        for text, caption in zip(legend.get_texts(), captions, strict=True):
            text.set_text(caption)
    for text in axis.texts:
        if text.get_gid() == "pyqcc-summary" and language == Language.ZH:
            # The core footer separates numeric fields with five spaces.
            lines = []
            for line in text.get_text().splitlines():
                fields = []
                for field in line.split("     "):
                    key, _, value = field.rpartition(" ")
                    fields.append(f"{language.label(key)} {language.label(value)}")
                lines.append("     ".join(fields))
            text.set_text("\n".join(lines))
    _font_fallback(axis)
    if isinstance(result, ParetoResult):
        # The core creates a twin for cumulative percentage. Its ticks are numeric.
        for other in fig.axes:
            if other is not axis and axis.get_shared_x_axes().joined(axis, other):
                _font_fallback(other)
    return fig, axis


def format_violation_table(result: Chart | EllipseChartResult) -> list[dict]:
    """每个命中位置一行；多规则保持原名，未知位置只在原始快照中保留。"""
    if isinstance(result, EllipseChartResult):
        hits = set(result.violations)
        return [
            {
                "index": i,
                "plot_number": i + 1,
                "label": label,
                "statistic": point,
                "phase": "Calibration"
                if i < result.calibration_count
                else "Monitoring",
                "rules": ["beyond_limits"],
            }
            for i, label, point in zip(
                result.indices, result.labels, result.points, strict=True
            )
            if i in hits
        ]
    if not isinstance(
        result,
        (ControlChartResult, EwmaResult, CusumResult, MultivariateControlChartResult),
    ):
        raise TypeError("异常表需要控制图、EWMA、CUSUM、T² 或椭圆快照")
    rules = (
        {"ewma": result.violations}
        if isinstance(result, EwmaResult)
        else result.violations
    )
    hits = defaultdict(list)
    for rule, indices in rules.items():
        for i in indices:
            if i is not None and rule not in hits[i]:
                hits[i].append(rule)
    n = len(result.statistics)
    rows = []
    for i, names in sorted(hits.items()):
        calibration = i < n
        j = i if calibration else i - n
        labels = result.labels if calibration else result.new_labels
        stats = result.statistics if calibration else result.new_statistics
        row = {
            "index": i,
            "phase": "Calibration" if calibration else "Monitoring",
            "plot_number": i + 1,
            "label": labels[j % len(labels)] if labels else str(i + 1),
            "statistic": stats[j],
            "rules": names,
        }
        if labels and len(stats) > len(labels):
            row["replicate_column"] = j // len(labels) + 1
        if isinstance(result, EwmaResult):
            row["y"] = result.y[i]
        elif isinstance(result, CusumResult):
            row.update(pos=result.pos[i], neg=result.neg[i])
        elif isinstance(result, MultivariateControlChartResult):
            applicable = "beyond_limits" if calibration else "beyond_pred_limits"
            row["phase_limit_hit"] = applicable in names
        rows.append(row)
    return rows


def _save(
    output: str | Path,
    results: tuple,
    render: Callable[["Figure"], None],
    figsize: tuple[float, float],
    language: Language,
) -> dict:
    path = Path(output)
    report = {
        "image": None,
        "summaries": [localized_summary(r, lang=language) for r in results],
        "warning": None,
    }
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        report["warning"] = language.text(
            "Matplotlib is unavailable. The numeric summary is ready. Install plotting support with uv sync --locked --extra plot.",
            "缺少绘图依赖。已保留数值摘要，可运行 uv sync --locked --extra plot 安装。",
        )
        return report
    temp = None
    try:
        fig = Figure(figsize=figsize, layout="constrained")
        FigureCanvasAgg(fig)
        render(fig)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as f:
            temp = Path(f.name)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r"Glyph \d+ .*missing from .*font",
                category=UserWarning,
            )
            fig.savefig(temp, format="png", dpi=150)
        temp.replace(path)
        report["image"] = str(path)
    except UserWarning as exc:
        if not re.match(r"Glyph \d+ .*missing from .*font", str(exc)):
            raise
        report["warning"] = language.text(
            "The installed fonts cannot display all labels. Install a font covering those characters, such as Noto Sans CJK SC for Chinese. The numeric summary is ready.",
            "已安装的字体无法显示全部标签。请安装覆盖相应字符的字体，中文可用思源黑体或 Noto Sans CJK SC。已保留数值摘要。",
        )
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
        ArithmeticError,
    ) as exc:
        # 此处仅执行可选渲染和图像写入；拟合和输入校验在此边界之外。
        report["warning"] = language.text(
            f"Image export failed ({type(exc).__name__}: {exc}). The numeric report is ready.",
            f"绘图失败（{type(exc).__name__}: {exc}）。已保留数值报告。",
        )
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return report


def save_xbar_dispersion_dashboard(
    mean_chart: ControlChartResult,
    disp_chart: ControlChartResult,
    cap_result: CapabilityResult | None = None,
    output: str | Path = "xbar-dispersion.png",
    *,
    lang: str | None = None,
) -> dict:
    language = Language.resolve(lang)
    if mean_chart.chart_type != "xbar" or disp_chart.chart_type not in {"R", "S"}:
        raise ValueError("双图需配对 xbar 与 R 或 S")
    if (
        mean_chart.labels,
        mean_chart.new_labels,
        mean_chart.sizes,
        mean_chart.new_sizes,
    ) != (
        disp_chart.labels,
        disp_chart.new_labels,
        disp_chart.sizes,
        disp_chart.new_sizes,
    ):
        raise ValueError("均值图和散度图的子组、阶段及标签必须一致")

    def render(fig: "Figure") -> None:
        if cap_result is None:
            mean_ax, disp_ax = fig.subplots(2, 1, sharex=True)
        else:
            grid = fig.add_gridspec(2, 2)
            mean_ax = fig.add_subplot(grid[0, 0])
            disp_ax = fig.add_subplot(grid[0, 1], sharex=mean_ax)
            plot_localized(
                cap_result,
                ax=fig.add_subplot(grid[1, :]),
                add_stats=False,
                lang=language,
            )
        plot_localized(mean_chart, ax=mean_ax, add_stats=False, lang=language)
        plot_localized(disp_chart, ax=disp_ax, add_stats=False, lang=language)
        for axis in (mean_ax, disp_ax):
            axis.tick_params(axis="x", labelrotation=45, labelsize=8)
            for label in axis.get_xticklabels():
                label.set_horizontalalignment("right")

    results = (mean_chart, disp_chart) + (
        (cap_result,) if cap_result is not None else ()
    )
    return _save(output, results, render, (13, 8), language)


def save_multivariate_dashboard(
    mqcc_result: MultivariateControlChartResult,
    ellipse_result: EllipseChartResult | None = None,
    output: str | Path = "multivariate.png",
    *,
    lang: str | None = None,
) -> dict:
    """上游可传已算好的椭圆；省略时双变量且启用控制限则由 pyqcc 计算一次。"""
    language = Language.resolve(lang)
    if ellipse_result is None and mqcc_result.nvars == 2 and mqcc_result.limits:
        ellipse_result = ellipse_chart(mqcc_result)

    def render(fig: "Figure") -> None:
        if ellipse_result is None:
            plot_localized(
                mqcc_result, ax=fig.subplots(), add_stats=False, lang=language
            )
        else:
            left, right = fig.subplots(1, 2)
            plot_localized(mqcc_result, ax=left, add_stats=False, lang=language)
            plot_localized(ellipse_result, ax=right, lang=language)

    results = (mqcc_result,) + ((ellipse_result,) if ellipse_result is not None else ())
    return _save(output, results, render, (12, 5), language)


def save_pareto_triage(
    pareto_result: ParetoResult,
    output: str | Path = "pareto.png",
    *,
    lang: str | None = None,
) -> dict:
    language = Language.resolve(lang)
    return _save(
        output,
        (pareto_result,),
        lambda fig: plot_localized(pareto_result, ax=fig.subplots(), lang=language),
        (8, 5),
        language,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["xbar", "multivariate", "pareto"])
    parser.add_argument(
        "snapshot", type=Path, help="包含 results 字典的 UTF-8 JSON 快照"
    )
    parser.add_argument("--image", required=True, type=Path, help="PNG 路径")

    def action(args: argparse.Namespace) -> dict:
        parts = json.loads(args.snapshot.read_text(encoding="utf-8"))["results"]
        if args.kind == "pareto":
            return save_pareto_triage(
                ParetoResult(**parts["pareto"]), args.image, lang=args.lang
            )
        if args.kind == "multivariate":
            model = MultivariateControlChartResult(**parts["mqcc"])
            contour = (
                EllipseChartResult(**parts["ellipse"]) if parts.get("ellipse") else None
            )
            return save_multivariate_dashboard(
                model, contour, args.image, lang=args.lang
            )
        mean, disp = (ControlChartResult(**parts[k]) for k in ("mean", "dispersion"))
        cap = (
            CapabilityResult(**parts["capability"]) if parts.get("capability") else None
        )
        return save_xbar_dispersion_dashboard(
            mean, disp, cap, args.image, lang=args.lang
        )

    return run_cli(parser, action)


if __name__ == "__main__":
    raise SystemExit(main())
