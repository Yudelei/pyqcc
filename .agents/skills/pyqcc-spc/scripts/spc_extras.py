"""整体绩效、非正态能力参考及具名特殊原因的 Phase I 基线修订。"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from math import hypot, isfinite
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import special, stats

from pyqcc import ControlChartResult, qcc

if __package__:
    from .preflight_check import (
        grouped_values,
        numeric,
        preflight,
        read_csv,
        run_cli,
        split_phases,
    )
    from .spc_language import Language
else:
    from preflight_check import (
        grouped_values,
        numeric,
        preflight,
        read_csv,
        run_cli,
        split_phases,
    )
    from spc_language import Language

type SpecLimits = Sequence[float | None]
COUNT_CHARTS = ("p", "np", "c", "u", "g")


def _sample(values: ArrayLike) -> np.ndarray:
    data = np.asarray(values, dtype=float).ravel()
    data = data[~np.isnan(data)]  # 允许子组矩阵中的缺测/填充
    if len(data) < 2 or not np.isfinite(data).all() or np.ptp(data) == 0:
        raise ValueError("至少需要两个有限且有变异的观测；请核对缺测、量具分辨率及单位")
    return data


def _specs(spec_limits: SpecLimits) -> tuple[float | None, float | None]:
    if len(spec_limits) != 2:
        raise ValueError("spec_limits 应为 (LSL, USL)，缺侧用 None")
    low, high = [None if x is None else float(x) for x in spec_limits]
    if all(x is None for x in (low, high)) or any(
        x is not None and not isfinite(x) for x in (low, high)
    ):
        raise ValueError("需要至少一个有限规格限")
    if low is not None and high is not None and low >= high:
        raise ValueError("LSL 必须小于 USL")
    return low, high


def _indices(
    low: float | None,
    high: float | None,
    center: float,
    left: float,
    right: float,
) -> dict:
    if min(left, right) <= 0 or not all(map(isfinite, (left, right, center))):
        raise ValueError("过程宽度为零或非有限，无法计算能力参考")
    lower = (center - low) / left if low is not None else None
    upper = (high - center) / right if high is not None else None
    return {
        "pp": (high - low) / (left + right) if None not in (low, high) else None,
        "ppl": lower,
        "ppu": upper,
        "ppk": min(x for x in (lower, upper) if x is not None),
    }


def overall_performance(
    values: ArrayLike,
    spec_limits: SpecLimits,
    *,
    target: float | None = None,
    nsigmas: float = 3.0,
) -> dict:
    """整体样本标准差 ddof=1；单边 Ppk 取可用侧，双侧 Ppm 可含目标偏移。"""
    data = _sample(values)
    low, high = _specs(spec_limits)
    if (
        not isfinite(nsigmas)
        or nsigmas <= 0
        or (target is not None and not isfinite(target))
    ):
        raise ValueError("nsigmas 必须为有限正数，target 必须有限")
    center, sd = float(data.mean()), float(data.std(ddof=1))
    indices = _indices(low, high, center, nsigmas * sd, nsigmas * sd)
    ppm = None
    if low is not None and high is not None:
        if target is None:
            target = low / 2 + high / 2
        ppm = (high - low) / (2 * nsigmas * hypot(sd, center - target))
    return {
        "method": "overall_sample_sd",
        "n": len(data),
        "lsl": low,
        "usl": high,
        "target": target,
        "nsigmas": nsigmas,
        "mean": center,
        "overall_sd": sd,
        **indices,
        "ppm": ppm,
    }


def non_normal_capability(
    values: ArrayLike,
    spec_limits: SpecLimits,
    *,
    method: Literal["percentile", "boxcox"] = "percentile",
    lang: str | None = None,
) -> dict:
    """工程补充，统一使用整体原始观测。Box-Cox 规格使用同一 λ 变换。"""
    data = _sample(values)
    low, high = _specs(spec_limits)
    language = Language.resolve(lang)
    notes = []
    if method == "percentile":
        lo, med, hi = np.quantile(data, [0.00135, 0.5, 0.99865], method="linear")
        indices = _indices(low, high, med, med - lo, hi - med)
        if len(data) * 0.00135 < 1:
            notes.append(
                language.text(
                    "Fewer than one observation is expected in each extreme tail. Empirical quantiles are sensitive to the endpoints.",
                    "每个极端尾部的期望观测不足 1 个，经验分位数对端点敏感。",
                )
            )
        return {
            "method": method,
            "n": len(data),
            "lsl": low,
            "usl": high,
            "quantiles": {"p0.135": lo, "p50": med, "p99.865": hi},
            **indices,
            "warnings": notes,
        }
    if method != "boxcox":
        raise ValueError("method 仅支持 percentile 或 boxcox")
    if min(data) <= 0 or any(x is not None and x <= 0 for x in (low, high)):
        raise ValueError("Box-Cox 要求全部观测及已给规格限严格为正")
    # 紧公差的非零尺寸可拟合出很大的 λ。用同一正参考量消除单位，
    # 固定 λ 时这只对变换结果作正仿射变换，规格距离/标准差之比不变。
    reference = float(np.median(data))
    with np.errstate(over="ignore", under="ignore"):
        ratios = data / reference
    if not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise ValueError("Box-Cox 输入跨度超出浮点范围")
    transformed, power = stats.boxcox(ratios)
    transformed_limits = [
        None if x is None else special.boxcox(x / reference, power) for x in (low, high)
    ]
    fitted = overall_performance(transformed, transformed_limits)
    if len(data) >= 3:
        p_value = float(
            stats.anderson(transformed, dist="norm", method="interpolate").pvalue
        )
    else:
        p_value = None
    if p_value is None or p_value < 0.05:
        notes.append(
            language.text(
                "Normality after transformation is unsupported or the sample is too small. Treat the indices as descriptive.",
                "变换后正态性未获支持或样本不足。指标仅作参考。",
            )
        )
    return {
        "method": method,
        "n": len(data),
        "lsl": low,
        "usl": high,
        "lambda": power,
        "reference_scale": reference,
        "transformed_limits": transformed_limits,
        "transformed_ad_p_value": p_value,
        **{k: fitted[k] for k in ("pp", "ppl", "ppu", "ppk")},
        "warnings": notes,
    }


def phase1_exclude_and_refit(
    data: pd.DataFrame | ArrayLike,
    rounds: Sequence[Sequence[Mapping[str, Any]]],
    *,
    chart_type: str = "xbar",
    labels: Sequence[str] | None = None,
    mode: str = "exact",
    std_dev: str | float | None = None,
    sizes: ArrayLike | None = None,
    nsigmas: float = 3.0,
    confidence_level: float | None = None,
    rules: str | Sequence[str] = "qcc",
    run_length: int = 7,
    k: int = 2,
    lang: str | None = None,
) -> dict:
    """每轮给 [{index: 原始行号, reason: 已确认的特殊原因}]，输入只含校准原始值。"""
    grouped = chart_type in {"xbar", "R", "S"}
    if not grouped and chart_type not in (*COUNT_CHARTS, "xbar_one"):
        raise ValueError("重拟合需要内置 Shewhart 图型")
    matrix = pd.DataFrame(data).copy()
    raw_names = matrix.index if labels is None else labels
    names = list(map(str, raw_names))
    if (
        pd.isna(raw_names).any()
        or len(names) != len(matrix)
        or len(set(names)) != len(names)
        or any(not label.strip() for label in names)
    ):
        raise ValueError("每个原始子组均需对应非空、唯一的批号")
    matrix.index = names
    if not grouped and matrix.shape[1] != 1:
        raise ValueError("计数图或个体图每行需要一个原始观测")
    if sizes is not None and chart_type not in COUNT_CHARTS:
        raise ValueError("计量剔点审计使用原始测量，组大小从有效观测读取")
    exposures = (
        None if sizes is None else np.broadcast_to(np.asarray(sizes), (len(matrix),))
    )
    active = list(range(len(matrix)))

    def fit() -> tuple[ControlChartResult, dict]:
        sample = matrix.iloc[active]
        if len(sample) < 2 or (grouped and (sample.count(axis=1) < 2).any()):
            raise ValueError("重拟合至少保留两个子组，组内估计每组至少两个原始观测")
        if not grouped and sample.isna().any().any():
            raise ValueError("个体观测或计数缺测，需先追溯再重拟合")
        options = {}
        gate = None
        if chart_type == "xbar_one":
            options["k"] = k
        if chart_type in COUNT_CHARTS:
            counts = sample.set_axis(["count"], axis=1)
            if exposures is not None:
                counts["size"] = options["sizes"] = exposures[active]
            gate = preflight(
                counts,
                layout="count",
                values=["count"],
                kind=chart_type,
                size="size" if exposures is not None else None,
                mode=mode,
                lang=lang,
            )
            if gate["missing_cells"]:
                raise ValueError("计数重拟合缺少检验数或暴露量")
        fitted = qcc(
            sample,
            type=chart_type,
            mode=mode,
            std_dev=std_dev,
            nsigmas=nsigmas,
            confidence_level=confidence_level,
            rules=rules,
            run_length=run_length,
            **options,
        )
        if not all(
            np.isfinite(v).all()
            for v in (fitted.center, fitted.std_dev, fitted.lcl, fitted.ucl)
        ):
            raise ValueError("重拟合得到未定义的基线，检查方法、子组大小与常数模式")
        state = {
            "active_original_indices": active.copy(),
            "labels": fitted.labels,
            "center": fitted.center,
            "std_dev": fitted.std_dev,
            "std_dev_method": fitted.std_dev_method,
            "ucl": fitted.ucl,
            "lcl": fitted.lcl,
        }
        if gate is not None:
            state.update(
                overdispersion=gate["overdispersion"], warnings=gate["warnings"]
            )
        return fitted, state

    fitted, current = fit()
    audit = []
    for iteration, decisions in enumerate(rounds, 1):
        if not decisions:
            raise ValueError("每一轮必须提供已确认的原因与原始索引")
        removed = {}
        for decision in decisions:
            i, reason = decision["index"], decision["reason"]
            if type(i) is not int or i not in active or i in removed:
                raise ValueError(f"第 {iteration} 轮索引无效或已剔除：{i}")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("每个剔除须提供非空的特殊原因及证据说明")
            removed[i] = {"index": i, "label": names[i], "reason": reason.strip()}
        before = current
        active = [i for i in active if i not in removed]
        fitted, current = fit()
        audit.append(
            {
                "iteration": iteration,
                "removed": list(removed.values()),
                "before": before,
                "after": current,
            }
        )
    return {
        "chart_type": chart_type,
        "mode": mode,
        "audit": audit,
        "retained_original_indices": active,
        "baseline": current,
        "result": asdict(fitted),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=["overall", "percentile", "boxcox", "refit"]
    )
    parser.add_argument("csv", type=Path, help="只含目标分析时期的 CSV")
    parser.add_argument("--value", required=True)
    parser.add_argument("--lsl", type=float)
    parser.add_argument("--usl", type=float)
    parser.add_argument("--target", type=float)
    parser.add_argument("--nsigmas", type=float, default=3.0)
    parser.add_argument("--group", help="refit 的批号列")
    parser.add_argument("--rounds", type=Path, help="refit 的 UTF-8 JSON 轮次清单")
    parser.add_argument(
        "--chart", choices=["xbar", "R", "S", "xbar_one", *COUNT_CHARTS], default="xbar"
    )
    parser.add_argument("--size", help="计数重拟合的检验数或暴露量列")
    parser.add_argument("--confidence-level", type=float, help="重拟合的中央概率限")
    parser.add_argument(
        "--rules", nargs="+", choices=["qcc", "nelson"], default=["qcc"]
    )
    parser.add_argument("--mode", choices=["exact", "qcc"], default="exact")
    parser.add_argument("--phase", help="阶段列；给定时只分析校准段")
    parser.add_argument("--calibration", default="Calibration")
    parser.add_argument("--monitoring", default="Monitoring")

    def action(args: argparse.Namespace) -> dict:
        frame, _ = split_phases(
            read_csv(args.csv), args.phase, args.calibration, args.monitoring
        )
        if args.operation == "refit":
            if not args.rounds or not args.group:
                raise ValueError("refit 需要 --group、--rounds 和仅含 Phase I 的输入")
            if args.chart in COUNT_CHARTS:
                matrix = numeric(frame, [args.value]).set_axis(
                    frame[args.group], axis=0
                )
            else:
                matrix = grouped_values(frame, args.value, args.group)
            return phase1_exclude_and_refit(
                matrix,
                json.loads(args.rounds.read_text(encoding="utf-8")),
                chart_type=args.chart,
                mode=args.mode,
                sizes=numeric(frame, [args.size])[args.size].to_numpy()
                if args.size
                else None,
                nsigmas=args.nsigmas,
                confidence_level=args.confidence_level,
                rules=args.rules,
                lang=args.lang,
            )
        data = numeric(frame, [args.value]).to_numpy()
        limits = (args.lsl, args.usl)
        if args.operation == "overall":
            return overall_performance(
                data, limits, target=args.target, nsigmas=args.nsigmas
            )
        return non_normal_capability(
            data, limits, method=args.operation, lang=args.lang
        )

    return run_cli(parser, action)


if __name__ == "__main__":
    raise SystemExit(main())
