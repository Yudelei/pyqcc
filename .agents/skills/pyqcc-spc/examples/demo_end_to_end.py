"""从轴径长表生成校准/监控快照、异常报告与多联图（示例数据为合成数据）。"""

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from string import Template

import pandas as pd

from pyqcc import R, process_capability, xbar

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
from preflight_check import (
    grouped_values,
    json_ready,
    preflight,
    read_csv,
    run_cli,
    split_phases,
)
from spc_dashboard import format_violation_table, save_xbar_dispersion_dashboard
from spc_extras import non_normal_capability, overall_performance
from spc_language import Language, localized_summary


def _fmt(value: float | None) -> str:
    return f"{value:.5g}" if value is not None and isfinite(value) else "—"


_TABLE_LITERAL = str.maketrans({c: f"&#{ord(c)};" for c in "&<>\\|`*_$[]~"})


def _cell(value: object) -> str:
    # Character references display literally in a Markdown table, including Markdown
    # math delimiters and pipes. In the JSON snapshot we keep the original string.
    return (
        str(value).translate(_TABLE_LITERAL).replace("\r\n", "\n").replace("\n", "<br>")
    )


def _table(rows: list[dict], language: Language) -> str:
    lines = [
        language.text(
            "| Chart | Phase | Global index / chart point | Lot | Statistic (mm) | Triggered rules | Cause hypothesis |",
            "| 图 | 阶段 | 全局索引 / 图号 | 批号 | 统计量 (mm) | 命中规则 | 物理根因假设 |",
        ),
        "|---|---|---|---|---:|---|---|",
    ]
    for row in rows:
        cells = (
            row["chart"],
            language.label(row["phase"]),
            f"{row['index']} / {row['plot_number']}",
            row["label"],
            _fmt(row["statistic"]),
            ", ".join(language.rule(rule) for rule in row["rules"]),
            language.text(
                "Check gauge, tool-change and incoming material records",
                "待查量具、换刀及来料记录",
            ),
        )
        lines.append("| " + " | ".join(map(_cell, cells)) + " |")
    if not rows:
        lines.append(
            language.text(
                "| — | — | — | — | — | No rule signals | — |",
                "| — | — | — | — | — | 本次规则未报警 | — |",
            )
        )
    return "\n".join(lines)


def _spec_trace(
    phases: dict[str, pd.DataFrame],
    limits: tuple[float, float],
    language: Language,
) -> tuple[list[dict], str]:
    """按批追溯实测越规格件，包括控制图未报警的批次。"""
    hits = []
    lines = [
        language.text(
            "**Individual measurements outside specification**", "**逐件规格追溯**"
        ),
        "",
        language.text(
            "| Phase | Lot | Count below LSL / above USL | Out-of-specification measurements (mm) |",
            "| 阶段 | 批号 | 低于 LSL / 高于 USL（件） | 超差实测值（mm） |",
        ),
        "|---|---|---:|---|",
    ]
    for phase, matrix in phases.items():
        for label, group in matrix.iterrows():
            below = group[group < limits[0]].tolist()
            above = group[group > limits[1]].tolist()
            if below or above:
                hits.append(
                    {
                        "phase": phase,
                        "label": str(label),
                        "below": below,
                        "above": above,
                    }
                )
                readings = ", ".join(map(_fmt, below + above))
                lines.append(
                    f"| {language.label(phase)} | {_cell(label)} | {len(below)} / {len(above)} | {readings} |"
                )
    if not hits:
        lines.append(
            language.text(
                "| — | — | 0 / 0 | All observed values met specification |",
                "| — | — | 0 / 0 | 本次未观察到越规格件 |",
            )
        )
    lines.append("")
    for phase, matrix in phases.items():
        total = int(matrix.count().sum())
        defects = sum(
            len(r["below"]) + len(r["above"]) for r in hits if r["phase"] == phase
        )
        lines.append(
            language.text(
                f"{phase}: {defects}/{total} measurements outside specification ({defects / total * 1e6:.1f} PPM).",
                f"{language.label(phase)}实测合计 {defects}/{total} 件越规格（{defects / total * 1e6:.1f} PPM）。",
            )
        )
        lines.append("")
    return hits, "\n".join(lines)


def run(
    csv: Path, output_dir: Path, *, plot: bool = True, lang: str | None = None
) -> dict:
    language = Language.resolve(lang)
    tr = language.text
    frame = read_csv(csv)
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("输入须按真实生产时间排序")
    value = "shaft_diameter_mm"
    base, stream = split_phases(frame, "phase")
    check = preflight(
        frame,
        layout="long",
        values=[value],
        group="batch",
        phase="phase",
        lang=language,
    )
    if check["recommended_chart"] != "xbar+R":
        raise ValueError("本演示要求有适合 Xbar–R 的合理子组，可按场景路由选择其他图型")
    first = grouped_values(base, value, "batch")
    second = grouped_values(stream, value, "batch") if len(stream) else None
    if any((x.count(axis=1) < 2).any() for x in (first, second) if x is not None):
        raise ValueError("散度估计要求每个子组至少两次有效测量")
    options = {"mode": "exact", "newdata": second, "rules": ("qcc", "nelson")}
    dispersion = R(first, **options)
    mean = xbar(first, **options)
    limits, target = (19.94, 20.06), 20.0  # 本合成实例的图纸规格，单位 mm
    rows = [
        dict(chart=c.chart_type, **row)
        for c in (dispersion, mean)
        for row in format_violation_table(c)
    ]
    cap = process_capability(
        mean, limits, target=target, nsigmas=3.0, include_cpmk=True
    )
    within_vs_overall = overall_performance(first.to_numpy(), limits, target=target)
    phases = {"Calibration": first}
    if second is not None:
        phases["Monitoring"] = second
    spec_hits, spec_trace = _spec_trace(phases, limits, language)
    status = " / ".join(
        language.label(phase)
        + (
            tr(" signalled", "有报警")
            if any(r["phase"] == phase for r in rows)
            else tr(" had no rule signals", "未见规则报警")
        )
        for phase in phases
    )
    diagnostic = check["diagnostics"][value]
    nonnormal = None
    if diagnostic["normality"]["significant"]:
        nonnormal = non_normal_capability(first.to_numpy(), limits, lang=language)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        k: localized_summary(v, lang=language)
        for k, v in (("dispersion", dispersion), ("mean", mean), ("capability", cap))
    }
    warnings = [
        *check["warnings"],
        tr(
            "Range statistics are skewed. Nelson rules can have a different false-alarm rate on the R chart.",
            "R 图分布偏斜，Nelson 标称误报率会改变。",
        ),
    ]
    if rows:
        warning = tr(
            "The process has signalled. Treat calibration capability and overall performance as descriptive. Hold capability-based release.",
            "过程出现失控信号。校准期组内能力与整体绩效仅作描述，暂停能力放行结论。",
        )
    elif nonnormal or diagnostic["lag1"]["significant"] is not False:
        warning = tr(
            "Review the distribution and independence assumptions. Capability and performance are descriptive.",
            "分布或独立性需复核，能力与绩效仅作描述。",
        )
    else:
        warning = tr(
            "No rule signalled. Capability conclusions apply to the sampled calibration conditions.",
            "本次规则未报警。能力结论限于已抽样的校准工况。",
        )
    if spec_hits:
        warning += tr(
            " Individual measurements exceeded specification. Contain and trace the listed lots under the control plan.",
            " 存在逐件实测越规格，按控制计划隔离并追溯下列批次。",
        )
    snapshot = {
        "pyqcc_version": version("pyqcc"),
        "preflight": check,
        "status": status,
        "warnings": warnings,
        "capability_warning": warning,
        "rules": options["rules"],
        "results": {
            "dispersion": asdict(dispersion),
            "mean": asdict(mean),
            "capability": asdict(cap),
        },
        "overall_calibration": within_vs_overall,
        "non_normal_calibration": nonnormal,
        "violations": rows,
        "summaries": summary,
        "spec_exceedance_lots": spec_hits,
    }
    if second is not None and int(second.count().sum()) >= 2:
        monitoring_values = pd.Series(second.to_numpy().ravel()).dropna()
        if monitoring_values.nunique() >= 2:
            snapshot["overall_monitoring"] = overall_performance(
                monitoring_values, limits, target=target
            )
    payload = json.dumps(
        json_ready(snapshot), ensure_ascii=False, allow_nan=False, indent=2
    )
    (output_dir / "snapshot.json").write_text(payload + "\n", encoding="utf-8")
    table = _table(rows, language)
    (output_dir / "violations.md").write_text(table + "\n", encoding="utf-8")
    (output_dir / "summary.txt").write_text(
        "\n\n".join(summary.values()) + "\n", encoding="utf-8"
    )
    dashboard = (
        save_xbar_dispersion_dashboard(
            mean, dispersion, cap, output_dir / "dashboard.png", lang=language
        )
        if plot
        else {
            "image": None,
            "warning": tr(
                "Numeric-only output was requested.", "按选项生成纯数值报告。"
            ),
        }
    )
    if dashboard["warning"]:
        warnings.append(dashboard["warning"])
    cap_rows = []
    for key in ("cp", "cpl", "cpu", "cpk", "cpm", "cpmk"):
        ci = cap.confidence_intervals.get(key)
        note = (
            tr("95% CI ", "95% 置信区间 ") + " – ".join(map(_fmt, ci))
            if ci
            else tr("Extended index, no qcc interval", "扩展项，无 qcc 区间")
        )
        cap_rows.append(f"| {key.capitalize()} | {_fmt(getattr(cap, key))} | {note} |")
    for key, label in (
        ("pp", "Pp"),
        ("ppl", "Ppl"),
        ("ppu", "Ppu"),
        ("ppk", "Ppk"),
        ("ppm", "Ppm"),
    ):
        note = tr("Overall sample standard deviation, ddof=1", "整体样本标准差，ddof=1")
        cap_rows.append(f"| {label} | {_fmt(within_vs_overall[key])} | {note} |")
    if "overall_monitoring" in snapshot:
        observed = snapshot["overall_monitoring"]
        label = tr("Monitoring Pp / Ppk", "监控期 Pp / Ppk")
        note = tr("Monitoring observations only", "单列监控期描述")
        cap_rows.append(
            f"| {label} | {_fmt(observed['pp'])} / {_fmt(observed['ppk'])} | {note} |"
        )
    normality, acf = diagnostic["normality"], diagnostic["lag1"]
    tests = [
        f"{name} p={_fmt(normality[k]['p_value'])}"
        for k, name in (
            ("anderson_darling", "Anderson–Darling"),
            ("shapiro_wilk", "Shapiro–Wilk"),
        )
        if normality[k] is not None
    ]
    report = Template(
        (
            SKILL / "resources" / tr("report_template.en.md", "report_template.md")
        ).read_text(encoding="utf-8")
    ).substitute(
        characteristic=tr(
            "Turned shaft diameter (mm, synthetic example)", "精车轴径（mm，合成示例）"
        ),
        status=status,
        capability_warning=warning,
        within_card=f"{_fmt(cap.cp)} / {_fmt(cap.cpk)}",
        overall_card=f"{_fmt(within_vs_overall['pp'])} / {_fmt(within_vs_overall['ppk'])}",
        signal_count=len({r["index"] for r in rows}),
        scope=tr(" to ", " 至 ").join(
            map(str, (timestamps.iloc[0], timestamps.iloc[-1]))
        ),
        risk=tr("Contain and investigate", "需遏制排查")
        if rows or spec_hits
        else tr("Routine monitoring", "例行监控"),
        owner=tr(
            "Site quality engineer to assign the owner and due date",
            "示例，由现场质量工程师指派并记录期限",
        ),
        basis=tr(
            "Consecutive diameter measurements form rational subgroups by production lot. Review within-lot ranges before subgroup means.",
            "连续轴径按生产批组成合理子组。先检查组内极差，再检查均值。",
        ),
        cal_n=len(first),
        observations=cap.nobs,
        mon_n=len(mean.new_statistics),
        sizes=dict(check["size_distribution"]),
        mode=language.setting(mean.mode),
        sigma_method=mean.std_dev_method,
        normality=" / ".join(tests)
        or tr("Insufficient or constant sample", "样本不足或恒定"),
        acf=tr(
            "Subgroup mean ACF={acf}, approximate bounds ±{bound}",
            "子组均值 ACF={acf}，近似界 ±{bound}",
        ).format(acf=_fmt(acf["acf"]), bound=_fmt(acf["approx_95_bound"])),
        dispersion_gate=tr(
            "Not applicable to continuous measurements", "计量数据，本项不适用"
        ),
        warnings=" ".join(warnings),
        violation_table=table,
        spec_source=tr(
            "synthetic drawing, LSL={lo}, USL={hi}, target={target} mm",
            "合成图纸示例 LSL={lo}、USL={hi}、目标={target} mm",
        ).format(lo=limits[0], hi=limits[1], target=target),
        performance_period=tr(
            "raw measurements from the same calibration period (monitoring is shown separately)",
            "相同校准期的原始测量（监控期另列）",
        ),
        capability_rows="\n".join(cap_rows),
        obs_ppm=" / ".join(_fmt(v * 1e6) for v in cap.observed_tails),
        exp_ppm=" / ".join(_fmt(v * 1e6) for v in cap.expected_tails),
        spec_trace=spec_trace,
        non_normal=(
            tr("Empirical percentile Ppk=", "经验分位数绩效 Ppk=")
            + _fmt(nonnormal["ppk"])
            + "  "
            + " ".join(nonnormal["warnings"])
            if nonnormal
            else tr(
                "Normality screening did not trigger a percentile analysis. Very small expected tails follow the qcc rounding convention.",
                "未触发非正态分位数补充。模型预期小尾部沿用 qcc 的归零约定。",
            )
        ),
        figure=tr(
            "![Mean, range and capability](dashboard.png)",
            "![均值、极差与能力](dashboard.png)",
        )
        if dashboard["image"]
        else dashboard["warning"],
        artifacts=tr(
            "[Full snapshot](snapshot.json) · [Text summary](summary.txt) · [Signal log](violations.md)",
            "[完整数值快照](snapshot.json) · [纯文本摘要](summary.txt) · [异常点明细](violations.md)",
        ),
        effect=tr("Shaft diameter location or dispersion signal", "轴径位置或散度信号"),
        actions=(
            tr(
                "| Signal windows, nonconforming lots and adjacent suspect lots | Contain and remeasure under the control plan. Check tool-change times. | Shift lead / quality engineer | Before release | Pending verification |",
                "| 报警窗口、越规格批及相邻可疑批 | 按控制计划隔离、复测、核查换刀时间 | 班组长/质量工程师 | 放行前 | 待验证 |",
            )
            if rows or spec_hits
            else tr(
                "| Routine monitoring | Continue scheduled sampling | Shift lead | Next lot | Record results |",
                "| 例行监控 | 延续既定采样 | 班组长 | 下个批次 | 记录结果 |",
            )
        ),
        baseline_revision=tr(
            "First calibration baseline, with all subgroups included.",
            "首版校准基线，包含全部子组。",
        ),
    )
    report_path = output_dir / "report.md"
    image_path = output_dir / "dashboard.png"
    if dashboard["image"] is None and image_path.is_file() and report_path.is_file():
        # A numeric-only rerun replaces the figure from our previous report in this
        # directory. An unrelated PNG in a newly chosen output directory is user data.
        previous = report_path.read_text(encoding="utf-8", errors="replace")
        if (
            previous.startswith("# SPC ")
            and "](dashboard.png)" in previous
            and "](snapshot.json)" in previous
        ):
            image_path.unlink()
    report_path.write_text(report + "\n", encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "snapshot": str(output_dir / "snapshot.json"),
        "violations_file": str(output_dir / "violations.md"),
        "report": str(output_dir / "report.md"),
        "summary_file": str(output_dir / "summary.txt"),
        "image": dashboard["image"],
        "status": status,
        "warning": dashboard["warning"],
        "chart_event_rows": len(rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=Path(__file__).with_name("sample_xbar_r.csv")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    return run_cli(
        parser, lambda a: run(a.csv, a.output_dir, plot=not a.no_plot, lang=a.lang)
    )


if __name__ == "__main__":
    raise SystemExit(main())
