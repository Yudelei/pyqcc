"""按生产顺序体检 Phase I CSV，输出严格 JSON。"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pyqcc import overdispersion_test, qcc_groups

if __package__:
    from .spc_language import Language
else:
    from spc_language import Language


def json_ready(value: Any) -> Any:
    """保留数组结构，把快照中的 NaN/Inf 转为标准 JSON null。"""
    if is_dataclass(value) and not isinstance(value, type):
        return json_ready(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def emit_json(result: Any, output: Path | None = None) -> None:
    payload = json.dumps(
        json_ready(result), ensure_ascii=False, indent=2, allow_nan=False
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def run_cli(parser: argparse.ArgumentParser, action: Callable) -> int:
    parser.add_argument(
        "--lang",
        choices=[lang.value for lang in Language],
        help="交付语言 / output language (PYQCC_SPC_LANG, default: zh-CN)",
    )
    parser.add_argument("--output", type=Path, help="另存标准输出 JSON（UTF-8）")
    args = parser.parse_args()
    try:
        args.lang = Language.resolve(args.lang)
        emit_json(action(args), args.output)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


def read_csv(path: Path) -> pd.DataFrame:
    # 在数值转换前保留带前导零的批号，以及字面标签 "NA"。
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def numeric(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("请指定非重复的数值列")
    cells = frame.loc[:, list(columns)].replace(["", "NA", "NaN", "N/A"], np.nan)
    block = cells.apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(block.to_numpy()).any():
        raise ValueError("数值列含无穷值")
    return block


def split_phases(
    frame: pd.DataFrame,
    phase: str | None,
    calibration: str = "Calibration",
    monitoring: str = "Monitoring",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        raise ValueError("CSV 中没有观测行")
    if phase is None:
        return frame, frame.iloc[:0]
    tags = frame[phase]
    if calibration == monitoring or not tags.isin([calibration, monitoring]).all():
        raise ValueError("阶段标签缺失、未知或两阶段同名，请检查阶段列与标签")
    monitor = tags.eq(monitoring)
    if monitor.all() or (monitor.cummax() & ~monitor).any():
        raise ValueError("需要按时间先校准再监控，且校准段不能为空")
    return frame.loc[~monitor], frame.loc[monitor]


def _ordered_keys(keys: pd.Series) -> pd.Categorical:
    if keys.isna().any():
        raise ValueError("子组标识缺失")
    order = keys.drop_duplicates().tolist()
    if len(keys.loc[keys.ne(keys.shift()).fillna(True)]) != len(order):
        raise ValueError("同一批号出现在不连续的时间段，请核对生产顺序或增加唯一子组键")
    return pd.Categorical(keys, categories=order, ordered=True)


def grouped_values(frame: pd.DataFrame, value: str, group: str) -> pd.DataFrame:
    keys = _ordered_keys(frame[group])
    matrix = qcc_groups(numeric(frame, [value])[value], keys)
    # R 的所有子组都是一条记录时会化简成一行。
    if len(frame) == len(keys.categories):
        matrix = matrix.T
    return matrix


def _diagnostics(raw: np.ndarray, time_series: np.ndarray, language: Language) -> dict:
    sample = raw[np.isfinite(raw)]
    normality: dict = {
        "alpha": 0.05,
        "n": len(sample),
        "shapiro_wilk": None,
        "anderson_darling": None,
        "significant": None,
    }
    if len(sample) >= 3 and np.ptp(sample) > 0:
        ad = stats.anderson(sample, dist="norm", method="interpolate")
        normality["anderson_darling"] = {
            "statistic": ad.statistic,
            "p_value": ad.pvalue,
        }
        reject = ad.pvalue < 0.05
        if len(sample) <= 5000:
            sw = stats.shapiro(sample)
            normality["shapiro_wilk"] = {
                "statistic": sw.statistic,
                "p_value": sw.pvalue,
            }
            reject = reject or sw.pvalue < 0.05
        else:
            normality["shapiro_note"] = language.text(
                "Above 5,000 observations the Shapiro–Wilk p-value is unreliable. Using Anderson–Darling.",
                "n > 5000，Shapiro-Wilk p 值近似不可靠，采用 AD",
            )
        normality["significant"] = bool(reject)
    # 只有相邻且都有效的时点才配对，不把缺测两侧拼接成相邻观测。
    valid = np.isfinite(time_series)
    pairs = valid[1:] & valid[:-1]
    m = int(pairs.sum())
    acf: dict = {
        "lag": 1,
        "n_pairs": m,
        "acf": None,
        "approx_95_bound": None,
        "significant": None,
    }
    if m >= 3:
        centered = time_series - time_series[valid].mean()
        denom = np.dot(centered[valid], centered[valid])
        if denom > 0:
            rho = np.dot(centered[:-1][pairs], centered[1:][pairs]) / denom
            bound = 1.96 / np.sqrt(m + 1)
            acf.update(
                acf=rho, approx_95_bound=bound, significant=bool(abs(rho) > bound)
            )
    return {"normality": normality, "lag1": acf}


def _count_gate(
    frame: pd.DataFrame,
    column: str,
    kind: str,
    size: str | None,
    warnings: list[str],
    language: Language,
) -> tuple[str, dict, np.ndarray]:
    if kind not in {"p", "np", "c", "u", "g"}:
        raise ValueError("计数图须选 p、np、c、u 或 g")
    raw = numeric(frame, [column])[column].to_numpy()
    known_counts = raw[np.isfinite(raw)]
    if (known_counts < 0).any() or (known_counts != np.floor(known_counts)).any():
        raise ValueError("每个子组需要非负整数计数")
    if kind in {"p", "np", "u"} and size is None:
        raise ValueError("该图需要检验数或暴露量列 --size")
    exposure = numeric(frame, [size])[size].to_numpy() if size else np.ones(len(raw))
    if (exposure <= 0).any():
        raise ValueError("暴露量必须为有限正数")
    complete = np.isfinite(raw) & np.isfinite(exposure)
    missing_cells = int(np.isnan(raw).sum() + np.isnan(exposure).sum())
    coverage = {"complete_groups": int(complete.sum()), "missing_cells": missing_cells}
    if not complete.any():
        raise ValueError("没有计数与暴露量均完整的子组")
    if missing_cells:
        warnings.append(
            language.text(
                "Some counts or exposures are missing. Trace these records separately. Only complete groups entered the test.",
                "计数或暴露量缺测，门禁只评估完整组，缺失记录需追溯。",
            )
        )
    if kind == "g":
        if size is not None or raw[complete].mean() < 1:
            raise ValueError("g 使用等待计数且要求其均值至少为 1，不传检验数")
        return kind, {"status": "not_applicable", "strata": [], **coverage}, exposure
    binomial = kind in {"p", "np"}
    known_sizes = exposure[np.isfinite(exposure)]
    if binomial and (
        (known_sizes != np.floor(known_sizes)).any() or (raw > exposure).any()
    ):
        raise ValueError("二项检验数必须为整数，不合格品数不能超过检验数")
    strata = []
    by_exposure = pd.Series(raw).groupby(exposure, sort=True)
    if by_exposure.ngroups > 1:
        warnings.append(
            language.text(
                "Dispersion was screened within equal-exposure strata. Assess a common rate separately and interpret the multiple p-values as screening results.",
                "按相同暴露量筛查层内离散。即使各层均未检出，合用同一率中心仍须核实。多层 p 值仅作筛查。",
            )
        )
        if kind in {"c", "np"}:
            kind = "p" if binomial else "u"
    for level, group_counts in by_exposure:
        counts = group_counts.dropna().to_numpy()
        entry = {"exposure": level, "n": len(counts), "test": None, "significant": None}
        if len(counts) >= 2:
            result = overdispersion_test(
                counts,
                np.full(len(counts), level) if binomial else None,
                type="binomial" if binomial else "poisson",
            )
            entry["test"] = asdict(result)
            if isfinite(result.p_value):
                entry["significant"] = result.p_value < 0.05
        strata.append(entry)
    flags = [s["significant"] for s in strata]
    status = (
        "overdispersed"
        if True in flags
        else "inconclusive"
        if None in flags or missing_cells
        else "not_detected"
    )
    if status == "overdispersed":
        warnings.append(
            language.text(
                "Overdispersion can narrow conventional limits and increase false alarms. Check strata, inspection opportunities and dependence.",
                "过度离散显著，传统控制限偏窄易误报。核查分层、检验机会及相关性。",
            )
        )
    if None in flags:
        warnings.append(
            language.text(
                "Some strata lack replication or have zero theoretical variance. Their dispersion is undetermined.",
                "部分暴露层缺少重复或理论方差为零，无法完成其离散门禁。",
            )
        )
    return (
        kind,
        {"alpha": 0.05, "status": status, "strata": strata, **coverage},
        exposure,
    )


def preflight(
    frame: pd.DataFrame,
    *,
    layout: str,
    values: Sequence[str],
    group: str | None = None,
    phase: str | None = None,
    calibration: str = "Calibration",
    monitoring: str = "Monitoring",
    size: str | None = None,
    kind: str = "p",
    mode: str = "exact",
    lang: str | None = None,
) -> dict:
    language = Language.resolve(lang)
    if mode not in {"qcc", "exact"}:
        raise ValueError("mode 应为 exact 或 qcc")
    base, stream = split_phases(frame, phase, calibration, monitoring)
    values = list(values)
    if not values or len(set(values)) != len(values):
        raise ValueError("请指定非重复的数值列")
    warnings: list[str] = []
    details: dict = {}
    if layout == "count":
        if len(values) != 1:
            raise ValueError("计数表每行一个子组，只指定一列计数")
        chart, gate, exposures = _count_gate(
            base, values[0], kind, size, warnings, language
        )
        details.update(
            overdispersion=gate,
            exposure_distribution=dict(Counter(exposures[np.isfinite(exposures)])),
        )
        sizes = exposures
        nobs, nmissing = gate["complete_groups"], gate["missing_cells"]
    elif layout in {"long", "wide", "multivariate"}:
        if layout == "long":
            if not group or len(values) != 1:
                raise ValueError("长表需要一个测量列和 --group")
            matrix = grouped_values(base, values[0], group)
        else:
            matrix = numeric(base, values)
        if layout == "multivariate":
            if matrix.shape[1] < 2:
                raise ValueError("多变量体检至少需要两个配对变量")
            complete = matrix.notna().all(axis=1)
            sizes = complete.to_numpy(dtype=int)
            nobs = int(complete.sum())
            nmissing = int(matrix.isna().sum().sum())
            paired = matrix.where(complete, axis=0)
            time_series = paired
            if group is not None:
                keys = _ordered_keys(base[group])
                sizes = complete.groupby(keys, observed=True).sum().to_numpy(dtype=int)
                time_series = paired.groupby(keys, observed=True).mean()
                if len(set(sizes)) > 1:
                    warnings.append(
                        language.text(
                            "Paired replicate counts vary. Check missing observations and the group width used for qcc limits.",
                            "多变量组内配对数有变化，核实缺测与 qcc 界限所用的组宽。",
                        )
                    )
            chart = "T2" if max(sizes) > 1 else "T2.single"
            diagnostics = {
                v: _diagnostics(
                    paired[v].to_numpy(), time_series[v].to_numpy(), language
                )
                for v in values
            }
            details["complete_vectors"] = nobs
            if nmissing:
                warnings.append(
                    language.text(
                        "Some multivariate pairs are incomplete. Trace the entire paired observation by lot before handling missing values.",
                        "多变量表有不完整配对。按同一批号追溯，禁止逐列独立删除或填补。",
                    )
                )
        else:
            sizes = matrix.notna().sum(axis=1).to_numpy()
            nobs = int(sizes.sum())
            nmissing = (
                int(numeric(base, values).isna().sum().sum())
                if layout == "long"
                else int(matrix.isna().sum().sum())
            )
            chart = (
                "xbar_one"
                if max(sizes) <= 1
                else "xbar+R"
                if max(sizes) <= 10
                else "xbar+S"
            )
            diagnostics = {
                values[0] if layout == "long" else "measurement": _diagnostics(
                    matrix.to_numpy().ravel(), matrix.mean(axis=1).to_numpy(), language
                )
            }
            if min(sizes) <= 1 < max(sizes):
                warnings.append(
                    language.text(
                        "Singleton or empty groups are mixed with replicated groups. Verify rational subgrouping before estimating within-group variation.",
                        "混有单值或空组，估计组内标准差前请核实合理子组。",
                    )
                )
        details["diagnostics"] = diagnostics
        if not nobs:
            raise ValueError("没有有效测量或完整配对")
        for field, diagnostic in diagnostics.items():
            for key, note in (
                (
                    "normality",
                    language.text(
                        "Normality screening flagged the raw values. Check capability using quantiles or a transformation.",
                        "正态性检验提示原始值偏离正态，需用分位数或变换复核能力。",
                    ),
                ),
                (
                    "lag1",
                    language.text(
                        "Possible serial correlation. Check the sampling interval and drift.",
                        "时序可能相关，请核实采样间隔或漂移。",
                    ),
                ),
            ):
                flag = diagnostic[key]["significant"]
                if flag or flag is None:
                    test = (
                        language.text("normality", "正态性")
                        if key == "normality"
                        else language.text("lag-1 correlation", "一阶自相关")
                    )
                    finding = (
                        note
                        if flag
                        else language.text(
                            "Insufficient or constant observations. The test is inconclusive.",
                            "样本不足或恒定，无法判定。",
                        )
                    )
                    warnings.append(f"{field} ({test}) — {finding}")
    else:
        raise ValueError("layout 应为 long、wide、count 或 multivariate")
    hist = Counter(float(n) for n in sizes if np.isfinite(n))
    if len(sizes) < 25:
        warnings.append(
            language.text(
                "Phase I contains fewer than 25 subgroups. Check coverage of shifts and operating conditions.",
                "Phase I 少于 25 个子组，基线充分性需结合覆盖班次与工况复核。",
            )
        )
    if nmissing:
        warnings.append(
            language.text(
                "Missing cells or padding are present. Verify the missingness pattern and effective subgroup sizes.",
                "存在缺测或宽表填充空格，请核实缺测机制与实际有效组大小。",
            )
        )
    if layout != "count" and min(sizes) == 0:
        warnings.append(
            language.text(
                "Resolve or audit empty groups and incomplete pairs before fitting.",
                "有空组或不完整配对，修复或审计后再拟合。",
            )
        )
    return {
        "layout": layout,
        "scope": "Calibration",
        "calibration_rows": len(base),
        "monitoring_rows_held_out": len(stream),
        "valid_observations": nobs,
        "groups": len(sizes),
        "size_distribution": dict(sorted(hist.items())),
        "variable_size": len(hist) > 1,
        "has_singletons": 1 in hist,
        "missing_cells": nmissing,
        "recommended_chart": chart,
        "mode_parameter": "parameter_mode" if layout == "multivariate" else "mode",
        "recommended_mode": "qcc" if layout == "multivariate" else mode,
        **details,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--layout", required=True, choices=["long", "wide", "count", "multivariate"]
    )
    parser.add_argument(
        "--values", required=True, nargs="+", help="测量列、重复测量列或计数列"
    )
    parser.add_argument("--group", help="长表或多变量配对重复测量的子组键")
    parser.add_argument("--phase", help="阶段列，省略即整表属于校准段")
    parser.add_argument("--calibration", default="Calibration")
    parser.add_argument("--monitoring", default="Monitoring")
    parser.add_argument("--size", help="计数表的检验数或暴露量列")
    parser.add_argument("--kind", default="p", choices=["p", "np", "c", "u", "g"])
    parser.add_argument("--mode", default="exact", choices=["exact", "qcc"])
    return run_cli(
        parser,
        lambda a: preflight(
            read_csv(a.csv),
            layout=a.layout,
            values=a.values,
            group=a.group,
            phase=a.phase,
            calibration=a.calibration,
            monitoring=a.monitoring,
            size=a.size,
            kind=a.kind,
            mode=a.mode,
            lang=a.lang,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
