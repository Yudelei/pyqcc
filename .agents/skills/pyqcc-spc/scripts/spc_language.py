"""Language selection and display labels for the Skill's exports."""

import os
from enum import StrEnum

from pyqcc import (
    EllipseChartResult,
    MultivariateControlChartResult,
    ParetoResult,
    format_summary,
)


class Language(StrEnum):
    EN = "en"
    ZH = "zh-CN"

    @classmethod
    def resolve(cls, lang: str | None = None) -> "Language":
        # The calling agent knows the conversation language. A standalone CLI does not.
        return cls(
            lang if lang is not None else os.environ.get("PYQCC_SPC_LANG", "zh-CN")
        )

    def text(self, en: str, zh: str) -> str:
        return zh if self == Language.ZH else en

    def setting(self, value: str) -> str:
        return _SETTINGS_ZH.get(value, value) if self == Language.ZH else value

    def rule(self, name: str) -> str:
        caption = _RULES.get(name)
        return self.label(caption) if caption is not None else name

    def label(self, name: str) -> str:
        """Translate a library-owned label. Never pass source identifiers or tick labels."""
        name = _NELSON.get(name, name)
        if name.endswith(" (0-based)"):
            return self.rule(name.removesuffix(" (0-based)")) + self.text(
                " (0-based)", "（从 0 起算）"
            )
        if self == Language.EN:
            return name
        if name in _ZH:
            return _ZH[name]
        if name.endswith(" CI"):
            return name.removesuffix(" CI") + " 置信区间"
        for suffix, translated in (
            (" Hotelling control chart", " Hotelling 控制图"),
            (" control chart", " 控制图"),
            (" operating characteristic", " OC 曲线"),
            (" chart", " 控制图"),
        ):
            if name.endswith(suffix):
                return name.removesuffix(suffix) + translated
        if name.startswith("Control ellipse (n="):
            return name.replace("Control ellipse", "控制椭圆", 1)
        return name


_NELSON = {f"nelson_{i}": f"Nelson rule {i}" for i in range(1, 9)}
_SETTINGS_ZH = {
    "exact": "理论精确值（exact）",
    "qcc": "qcc 兼容模式",
    "known": "已知总体参数",
    "nsigmas": "σ 倍数",
    "confidence_level": "中央概率",
    "specified": "显式指定",
}
_RULES = {
    **_NELSON,
    "beyond_limits": "Beyond limits",
    "violating_runs": "Violating runs",
    "beyond_pred_limits": "Beyond prediction limits",
    "Violations": "Violations",
    "upper": "Upper signal",
    "lower": "Lower signal",
    "ewma": "EWMA",
}

# These are presentation strings produced by pyqcc 0.6.3, not JSON field names.
_ZH = {
    **{f"Nelson rule {i}": f"Nelson 规则 {i}" for i in range(1, 9)},
    "Calibration": "校准段",
    "Monitoring": "监控段",
    "Center": "中心",
    "Control limits": "控制限",
    "Prediction limits": "预测限",
    "Beyond limits": "越过控制限",
    "Beyond control limits": "越过控制限",
    "Beyond prediction limits": "越过预测限",
    "Violating runs": "同侧连续链",
    "Violations": "报警点",
    "Upper signal": "上侧报警",
    "Lower signal": "下侧报警",
    "Group": "子组",
    "Groups": "子组数",
    "Signalled": "报警点数",
    "Signalled points": "报警点数",
    "StdDev": "标准差",
    "StdDev method": "标准差估计法",
    "Mode": "常数模式",
    "Limits source": "控制限来源",
    "Run length": "连续链长度",
    "Confidence level": "置信水平",
    "Confidence": "置信水平",
    "Sigma multiplier": "σ 倍数",
    "Moving range span": "移动极差跨度",
    "Calibration observations": "校准观测数",
    "Calibration points": "校准点数",
    "Calibration statistics": "校准统计量",
    "Calibration sizes": "校准子组大小",
    "Monitoring points": "监控点数",
    "Monitoring statistics": "监控统计量",
    "Monitoring sizes": "监控子组大小",
    "Process capability": "过程能力",
    "Measurement": "测量值",
    "Density": "密度",
    "Normal density": "正态密度",
    "Target": "目标值",
    "LSL": "规格下限",
    "USL": "规格上限",
    "LCL": "控制下限",
    "UCL": "控制上限",
    "LPL": "预测下限",
    "UPL": "预测上限",
    "Observed fractions [below, above]": "实测超规格比例（下侧、上侧）",
    "Expected fractions [below, above]": "预期超规格比例（下侧、上侧）",
    "Subgroup mean": "子组均值",
    "Subgroup range": "子组极差",
    "Subgroup standard deviation": "子组标准差",
    "Individuals chart": "单值控制图",
    "Individual value": "单值",
    "Fraction nonconforming": "不合格品比例",
    "Number nonconforming": "不合格品数",
    "Number of defects": "缺陷数",
    "Defects per unit": "单位缺陷数",
    "Waiting count between events": "事件间等待计数",
    "Group statistic": "子组统计量",
    "Statistic": "统计量",
    "Statistics": "统计量",
    "Positive CUSUM": "正向累积和",
    "Negative CUSUM": "负向累积和",
    "Upper CUSUM": "上侧累积和",
    "Lower CUSUM": "下侧累积和",
    "Decision bounds": "决策界限",
    "Head start": "初始累积量",
    "Decision interval": "决策间隔",
    "Lambda": "平滑系数 λ",
    "Shift (standard errors)": "偏移量（标准误）",
    "Shift (SE)": "偏移量（标准误）",
    "Cumulative sum (standard errors)": "累积和（标准误）",
    "Variables": "变量",
    "Calibration groups": "校准组数",
    "Monitoring groups": "监控组数",
    "Calibration T²": "校准 T²",
    "Monitoring T²": "监控 T²",
    "Group size": "子组大小",
    "Covariance": "协方差",
    "Parameter mode": "参数模式",
    "Bivariate control ellipse": "双变量控制椭圆",
    "Ellipse chart": "控制椭圆图",
    "Control ellipse": "控制椭圆",
    "Calibration ellipse": "校准椭圆",
    "Monitoring ellipse": "监控椭圆",
    "Control ellipses": "控制椭圆",
    "T² contour level": "T² 等值线水平",
    "Marginal confidence level": "边际置信水平",
    "X marginal limits": "X 边际界限",
    "Y marginal limits": "Y 边际界限",
    "Displayed points": "显示点数",
    "Contour sample sizes": "等值线样本量",
    "Hotelling T² statistics": "Hotelling T² 统计量",
    "Hotelling T² limits": "Hotelling T² 界限",
    "Means": "均值",
    "Sample sizes": "样本量",
    "Process shift (std.dev)": "过程偏移（标准差）",
    "Process scale multiplier": "过程尺度倍数",
    "Mean count": "平均计数",
    "Type II error probabilities (grid × n)": "第二类错误概率（网格 × 样本量）",
    "Probability of Type II error (β)": "第二类错误概率（β）",
    "Pareto chart": "帕累托图",
    "Pareto analysis": "帕累托分析",
    "Category": "类别",
    "Frequency": "频数",
    "Cumulative frequency": "累计频数",
    "Percentage": "百分比",
    "Cumulative percentage": "累计百分比",
    "Within-process standard deviation": "组内标准差",
    "Chart": "图型",
    "Method": "方法",
    "Subgroup statistics": "子组统计量",
    "Observations": "观测数",
    "Degrees of freedom": "自由度",
    "poisson overdispersion test": "泊松过度离散检验",
    "binomial overdispersion test": "二项过度离散检验",
    "Observed variance": "观测方差",
    "Theoretical variance": "理论方差",
    "Variance ratio": "方差比",
    "P-value": "p 值",
    "variable": "可变",
}


def localized_summary(result, *, lang: str | None = None, digits: int = 6) -> str:
    """Keep pyqcc's numeric formatting, order and truncation. Translate only its captions."""
    language = Language.resolve(lang)
    original = format_summary(result, digits=digits)
    title, _, body = original.partition("\n")
    if isinstance(result, ParetoResult):
        # Category values can include spaces, tabs or even a translated header word.
        header, newline, rows = body.partition("\n")
        return (
            language.label(title)
            + "\n"
            + "\t".join(language.label(cell) for cell in header.split("\t"))
            + newline
            + rows
        )
    lines = [language.label(title)]
    if isinstance(result, (EllipseChartResult, MultivariateControlChartResult)):
        # The first field contains user-supplied variable names, including possible
        # newlines or literal " = ". Retain its entire value as supplied by pyqcc.
        next_key = (
            "Center" if isinstance(result, EllipseChartResult) else "Calibration groups"
        )
        names, sep, remaining = body.rpartition(f"\n{next_key} = ")
        if sep:
            lines.append(
                language.label("Variables") + " = " + names.removeprefix("Variables = ")
            )
            body = f"{next_key} = " + remaining
    for line in body.split("\n"):
        key, sep, value = line.rpartition(" = ")
        if key == "Control ellipses" and value == "[Calibration, Monitoring]":
            value = language.text("[Calibration, Monitoring]", "[校准段, 监控段]")
        elif key in {
            "Limits source",
            "Mode",
            "Method",
            "StdDev method",
            "Parameter mode",
        }:
            value = language.setting(value)
        lines.append(language.label(key) + sep + value if sep else line)
    return "\n".join(lines)
