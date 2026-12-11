"""Regression tests for translated presentation and verbatim source identifiers."""

import html
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

import pyqcc as qc

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
from spc_dashboard import plot_localized, save_pareto_triage
from spc_language import Language, localized_summary

DEMO = SKILL / "examples/demo_end_to_end.py"


def test_language_precedence(monkeypatch):
    monkeypatch.delenv("PYQCC_SPC_LANG", raising=False)
    assert Language.resolve() == "zh-CN"
    monkeypatch.setenv("PYQCC_SPC_LANG", "en")
    assert Language.resolve() == "en"
    assert Language.resolve("zh-CN") == "zh-CN"
    with pytest.raises(ValueError):
        Language.resolve("unknown")


def test_bilingual_exports_preserve_machine_data_and_lots(tmp_path):
    csv = tmp_path / "data.csv"
    sample = DEMO.with_name("sample_xbar_r.csv").read_text(encoding="utf-8")
    csv.write_text(
        sample.replace("PIN-450", "0007")
        .replace("PIN-451", "Monitoring")
        .replace("PIN-452", "批次甲")
        .replace("PIN-432", "LOT-<QA01>|$432$"),
        encoding="utf-8",
    )
    snapshots = []
    for language, args in (("en", ()), ("zh-CN", ("--lang", "zh-CN"))):
        dest = tmp_path / language
        result = subprocess.run(
            [
                sys.executable,
                str(DEMO),
                "--csv",
                str(csv),
                "--output-dir",
                str(dest),
                "--no-plot",
                *args,
            ],
            env={**os.environ, "PYQCC_SPC_LANG": "en", "PYTHONUTF8": "1"},
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        snapshot = json.loads((dest / "snapshot.json").read_text(encoding="utf-8"))
        snapshots.append(snapshot)
        report = (dest / "report.md").read_text(encoding="utf-8")
        events = (dest / "violations.md").read_text(encoding="utf-8")
        summary = (dest / "summary.txt").read_text(encoding="utf-8")
        assert all(lot in events for lot in ("0007", "Monitoring", "批次甲"))
        assert "LOT-<QA01>|$432$" in html.unescape(events)
        assert "LOT-<QA01>" not in report and "$432$" not in report
        assert snapshot["results"]["mean"]["labels"][11] == "LOT-<QA01>|$432$"
        assert events.strip() in report
        assert snapshot["summaries"]["mean"] in summary
        assert snapshot["status"] == json.loads(result.stdout)["status"]
        assert snapshot["results"]["mean"]["new_labels"][3:6] == [
            "0007",
            "Monitoring",
            "批次甲",
        ]
        assert "nelson_5" in snapshot["results"]["mean"]["violations"]
        if language == "en":
            assert not re.search(
                r"[\u3400-\u9fff]", (report + events + summary).replace("批次甲", "")
            )
            assert "Monitoring: 7/33" in report and "Beyond limits" in events
        else:
            assert "监控段实测合计 7/33" in report and "| 监控段 |" in events
            assert "校准统计量 =" in summary and "Nelson 规则 5" in events

    en, zh = snapshots
    assert en.keys() == zh.keys()
    for key in (
        "results",
        "violations",
        "spec_exceedance_lots",
        "rules",
        "overall_calibration",
        "overall_monitoring",
    ):
        assert en[key] == zh[key]
    assert en["preflight"]["diagnostics"] == zh["preflight"]["diagnostics"]


def test_translated_summaries_keep_user_text():
    table = qc.pareto_analysis({"Calibration": 7, "Frequency": 4, "0007": 2})
    src = qc.format_summary(table).splitlines()
    out = localized_summary(table, lang="zh-CN").splitlines()
    assert out[1].startswith("类别\t频数")
    assert out[2:] == src[2:]
    model = qc.mqcc(
        pd.DataFrame(
            [[1, 2], [3, 2], [2, 0], [0, 1], [3, 4]],
            columns=["Center", "X\nCalibration groups = user"],
        )
    )
    assert "变量 = [Center, X\nCalibration groups = user]" in localized_summary(
        model, lang="zh-CN"
    )


@pytest.mark.parametrize(
    "lang,phase,axis_label,signal",
    [
        ("en", "Calibration", "Group", "Beyond limits"),
        ("zh-CN", "校准段", "子组", "越过控制限"),
    ],
)
def test_plot_translates_captions_only(lang, phase, axis_label, signal):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    fit = qc.xbar_one(
        [1, 0, -0.5],
        center=0,
        std_dev=1,
        labels=["Center", "Calibration", "0007"],
        newdata=[8],
        newlabels=["监控甲-$451$"],
        rules=("qcc", "nelson"),
    )
    fig = Figure()
    ax = fig.subplots()
    ax.plot(
        [], [], label="Calibration"
    )  # An external legend entry with a colliding name.
    _, ax = plot_localized(fit, lang=lang, ax=ax, title="Owner's caption")
    assert ax.get_title() == "Owner's caption" and ax.get_xlabel() == axis_label
    ticks = ax.get_xticklabels()
    assert [t.get_text() for t in ticks] == [
        "Center",
        "Calibration",
        "0007",
        "监控甲-$451$",
    ]
    assert all(not t.get_parse_math() and not t.get_usetex() for t in ticks)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[0] == "Calibration" and phase in legend[1:] and signal in legend
    assert signal in ax.get_legend_handles_labels()[1]
    assert ("报警点数 1" if lang == "zh-CN" else "Signalled 1") in ax.texts[
        -1
    ].get_text()


def test_pareto_and_ellipse_keep_category_and_variable_names():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    plot = qc.pareto_analysis({"Frequency": 4, "分类甲": 2})
    fig, ax = plot_localized(plot, ax=Figure().subplots(), lang="zh-CN")
    assert [t.get_text() for t in ax.get_xticklabels()] == list(plot.categories)
    assert ax.get_ylabel() == "频数" and fig.axes[1].get_ylabel() == "累计百分比"
    assert ax.get_legend_handles_labels()[1] == ["频数"]
    coords = pd.DataFrame(
        [[1, 2], [3, 2], [2, 0], [0, 1], [3, 4]], columns=["Center", "Frequency"]
    )
    ellipse = qc.ellipse_chart(qc.mqcc(coords))
    _, ax = plot_localized(ellipse, ax=Figure().subplots(), lang="zh-CN")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Center", "Frequency")


def test_advanced_charts_share_the_selected_language():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    data = [[1, 2], [3, 2], [2, 0], [0, 1], [3, 4]]
    charts = (
        (qc.ewma(data), "子组统计量", "平滑系数 λ"),
        (qc.cusum(data), "累积和（标准误）", "决策间隔"),
        (qc.mqcc(pd.DataFrame(data)), "Hotelling T²", "预测限"),
        (
            qc.oc_curves(qc.xbar(data), n=[2], grid=[0, 1]),
            "第二类错误概率（β）",
            "样本量",
        ),
    )
    for chart, ylabel, summary_field in charts:
        _, ax = plot_localized(chart, lang="zh-CN", ax=Figure().subplots())
        assert ax.get_ylabel() == ylabel
        assert summary_field + " = " in localized_summary(chart, lang="zh-CN")
        assert summary_field + " = " not in localized_summary(chart, lang="en")


def test_missing_glyph_returns_a_localized_warning(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    def missing_glyph(*args, **kwargs):
        warnings.warn(
            "Glyph 20013 (CJK UNIFIED IDEOGRAPH-4E2D) missing from font(s) DejaVu Sans.",
            UserWarning,
        )

    monkeypatch.setattr(Figure, "savefig", missing_glyph)
    target = tmp_path / "chart.png"
    result = qc.pareto_analysis({"Center": 3, "甲": 2})
    for lang, warning in (("en", "installed fonts"), ("zh-CN", "已安装的字体")):
        manifest = save_pareto_triage(result, target, lang=lang)
        assert manifest["image"] is None and not target.exists()
        assert warning in manifest["warning"]
        assert manifest["summaries"] == [localized_summary(result, lang=lang)]


def test_missing_plot_dependency_replaces_only_previous_report_image(tmp_path):
    # Model a previously published demo, even on machines without any CJK fonts.
    image = tmp_path / "dashboard.png"
    image.write_bytes(b"previous dashboard")
    report = tmp_path / "report.md"
    report.write_text(
        "# SPC engineering report · Shaft\n![Chart](dashboard.png)\n[Data](snapshot.json)",
        encoding="utf-8",
    )
    data = [
        sys.executable,
        "-c",
        "import sys,runpy;sys.modules['matplotlib']=None;runpy.run_path(sys.argv.pop(1),run_name='__main__')",
        str(DEMO),
        "--output-dir",
        str(tmp_path),
    ]
    for lang in ("zh-CN", "en"):
        completed = subprocess.run(
            [*data, "--lang", lang],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        manifest = json.loads(completed.stdout)
        assert (
            manifest["image"] is None
            and "uv sync --locked --extra plot" in manifest["warning"]
        )
        assert manifest["warning"] in report.read_text(encoding="utf-8")
        assert not image.exists()
    image.write_bytes(b"unrelated user file")
    subprocess.run([*data, "--no-plot"], capture_output=True, check=True)
    assert image.read_bytes() == b"unrelated user file"
