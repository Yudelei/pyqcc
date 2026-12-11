from dataclasses import replace

import numpy as np
import pytest

import pyqcc


@pytest.mark.parametrize(
    "kind", ["xbar", "R", "S", "xbar.one", "p", "np", "c", "u", "g"]
)
def test_builtin_dispatch(kind):
    if kind in ("xbar", "R", "S"):
        data, options = [[1, 2, 3], [4, 3, 4]], {"newdata": [[5, 7, 9]]}
    else:
        data, options = [3, 2, 4], {"newdata": [9]}
    if kind in ("p", "np", "u"):
        options.update(sizes=[10, 12, 11], newsizes=[12])
    if kind == "g":
        options["confidence_level"] = 0.95
    chart = pyqcc.qcc(data, type=kind, **options)
    direct = getattr(pyqcc, kind.replace(".", "_"))(data, **options)
    assert chart == direct
    assert chart.chart_type == kind


def test_default_dispatch_and_invalid_type():
    data = [[0, 1], [2, 3]]
    assert pyqcc.qcc(data) == pyqcc.xbar(data)
    assert pyqcc.qcc([1, 2, 3], "xbar_one") == pyqcc.xbar_one([1, 2, 3])
    with pytest.raises(ValueError, match="unknown Shewhart chart type"):
        pyqcc.qcc(data, "unknown")


def test_summary_formats_stored_chart_fields_and_global_index_order(capsys):
    chart = pyqcc.xbar_one([2, 3, 2], newdata=[10, 1])
    snapshot = replace(
        chart,
        center=9.87654,
        ucl=(11,),
        violations={"custom": (4, 1, None), "second": (4,)},
    )
    report = pyqcc.format_summary(snapshot, digits=3)
    assert report.startswith("xbar.one control chart\n")
    assert "Center = 9.88\n" in report
    assert "Calibration points = 3" in report and "Monitoring points = 2" in report
    assert "UCL = [11, 11, 11, 11, 11]" in report
    assert "custom (0-based) = [4, 1, NA]" in report
    assert "Signalled points = 2" in report
    assert capsys.readouterr() == ("", "")


def test_helper_estimate_and_dispersion_summaries():
    stats = pyqcc.stats_xbar([[1, 2], [3, 4]])
    assert pyqcc.format_summary(stats).splitlines() == [
        "Subgroup statistics",
        "Statistics = [1.5, 3.5]",
        "Center = 2.5",
    ]
    bounds = pyqcc.limits_xbar(4, 1, [4], 2)
    assert pyqcc.format_summary(bounds) == "Control limits\nLCL = [3]\nUCL = [5]"
    sd = pyqcc.estimate_std_dev([[2, 4], [3, 5]])
    assert "Method = UWAVE-R" in pyqcc.format_summary(sd)
    fit = pyqcc.overdispersion_test([1, 4, 7])
    text = pyqcc.format_summary(fit)
    assert text.startswith("poisson overdispersion test")
    assert "Statistic = 4.5\n" in text and "Variance ratio = 2.25" in text
    assert f"P-value = {fit.p_value:g}" in text


def test_sequential_and_capability_summaries():
    avg = pyqcc.ewma([1, 3, 4], newdata=[8], lambda_=0.5)
    assert "Lambda = 0.5" in pyqcc.format_summary(avg)
    sums = pyqcc.cusum([1, 3, 4], newdata=[8], decision_interval=2.5)
    report = pyqcc.format_summary(sums)
    assert "Decision interval = 2.5" in report and "upper (0-based)" in report
    cap = pyqcc.process_capability(pyqcc.xbar_one([1, 3, 4, 3]), (None, 5))
    report = pyqcc.format_summary(cap)
    assert "LSL = NA" in report and "USL = 5" in report
    assert (
        "Cpu CI = [" in report
        and "Observed fractions [below, above] = [NA, 0]" in report
    )


def test_known_t2_summary_uses_observed_replicate_counts():
    groups = np.array([[[1, 0], [np.nan, np.nan]], [[-1, 1], [1, -1]]])
    fit = pyqcc.mqcc(
        groups, newdata=groups[:1], center=[0, 0], cov=np.eye(2), parameter_mode="known"
    )
    report = pyqcc.format_summary(fit)
    assert "Calibration sizes = [1, 2]" in report
    assert "Monitoring sizes = [1]" in report
    assert "Contour sample sizes = [1, 2]" in pyqcc.format_summary(
        pyqcc.ellipse_chart(fit)
    )


def test_long_series_and_summary_validation():
    result = pyqcc.xbar_one(range(10))
    assert (
        "Calibration statistics = [0, 1, 2, ..., 8, 9] (n=10)"
        in pyqcc.format_summary(result)
    )
    for digits in (0, 18, True, 2.5):
        with pytest.raises(ValueError, match="digits"):
            pyqcc.format_summary(result, digits=digits)
    with pytest.raises(TypeError, match="pyqcc result"):
        pyqcc.format_summary("some text")
