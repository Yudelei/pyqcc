"""Compare the public measurement-chart entry points with actual R qcc objects."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyqcc import ControlChartResult, R, S, qcc_groups, xbar, xbar_one
from pyqcc.charts._normal import qcc_normal_quantile

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures/qcc_golden.json").read_text(encoding="utf-8")
)
CHARTS = {"xbar": xbar, "R": R, "S": S, "xbar.one": xbar_one}
CHART_CASES = [
    case
    for case in REFERENCE["cases"] + REFERENCE["measurement_cases"]
    if case["chart_type"] in CHARTS
]


@pytest.mark.parametrize(
    "edge",
    [REFERENCE["subgroup_range_edge"], *REFERENCE["grouped_sd_edges"]],
    ids=lambda edge: edge.get("method", "default"),
)
def test_grouped_sigma_reductions_retain_r_boundary(edge):
    monitor = [[float.fromhex(mean)] * 2 for mean in edge["new_means_hex"]]
    chart = xbar(edge["data"], center=0, std_dev=edge.get("method"), newdata=monitor)
    assert chart.std_dev == float.fromhex(edge["std_dev_hex"])
    assert chart.ucl[-1] == float.fromhex(edge["upper_hex"])
    assert chart.violations["beyond_limits"] == tuple(i - 1 for i in edge["violations"])


def test_sample_sd_preserves_r_upper_bound_in_monitoring():
    edge = REFERENCE["sample_sd_edge"]
    values = np.array(list(map(float.fromhex, edge["data_hex"])))
    upper = float.fromhex(edge["upper_hex"])
    result = S(
        [[1, 2, 3], [2, 3, 4]],
        newdata=[values, 2 * values],
        center=0,
        std_dev=1,
        limits=[0, upper],
    )
    assert result.new_statistics == (upper, 2 * upper)
    assert result.violations["beyond_limits"] == tuple(
        i - 1 for i in edge["violations"]
    )


def assert_r_numeric(actual, reference):
    """JSON null in numerical output is R NA/NaN; its position must also match."""
    value = np.asarray(actual, dtype=float)
    expected = np.asarray(reference, dtype=float)
    assert value.shape == expected.shape
    missing = np.isnan(expected)
    assert np.array_equal(np.isnan(value), missing)
    assert np.allclose(value[~missing], expected[~missing], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("case", CHART_CASES, ids=[case["id"] for case in CHART_CASES])
def test_public_chart_matches_r(case):
    inputs = case["input"]
    expected = case["expected"]
    chart_type = case["chart_type"]
    result = CHARTS[chart_type](**inputs)
    assert isinstance(result, ControlChartResult)
    assert (result.chart_type, result.mode) == (chart_type, "qcc")

    for attr in ("statistics", "new_statistics", "center", "std_dev"):
        assert_r_numeric(getattr(result, attr), expected[attr])
    assert_r_numeric(result.data, inputs["data"])
    assert_r_numeric(result.new_data, inputs.get("newdata", []))
    assert result.sizes == tuple(expected["sizes"])
    assert result.new_sizes == tuple(expected["new_sizes"])
    for attr in ("labels", "new_labels"):
        if attr in expected:
            assert getattr(result, attr) == tuple(expected[attr])

    # R stores constant bounds as one compact row. Every Python point has both.
    n = len(result.statistics) + len(result.new_statistics)
    limits = np.broadcast_to(np.asarray(expected["limits"], dtype=float), (n, 2))
    assert_r_numeric(result.lcl, limits[:, 0])
    assert_r_numeric(result.ucl, limits[:, 1])
    assert result.nsigmas == expected["nsigmas"]
    assert result.confidence_level == expected["confidence_level"]
    if "limits" in inputs:
        assert result.limits_source == "specified"
    else:
        assert result.limits_source == (
            "confidence_level" if expected["nsigmas"] is None else "nsigmas"
        )

    method = inputs.get("std_dev")
    if method is None:
        method = {
            "xbar": "RMSDF" if max(expected["sizes"]) > 25 else "UWAVE-R",
            "R": "UWAVE-R",
            "S": "UWAVE-SD",
            "xbar.one": "MR",
        }[chart_type]
    elif not isinstance(method, str):
        method = "specified"
    assert result.std_dev_method == method
    assert result.k == (inputs.get("k", 2) if method == "MR" else None)
    assert result.run_length == inputs.get(
        "run_length", REFERENCE["reference"]["run_length"]
    )
    assert dict(result.violations) == {
        rule: tuple(None if i is None else i - 1 for i in indices)
        for rule, indices in expected["violations"].items()
    }


@pytest.mark.parametrize("case", REFERENCE["chart_errors"], ids=lambda case: case["id"])
def test_public_chart_preserves_r_error_boundaries(case):
    inputs = case["input"].copy()
    chart_type = inputs.pop("type")
    assert case["expected"]["status"] == "error"
    message = {
        "range_n51_sigma": "51",
        "range_n51_only_in_monitoring": "51",
        "xbar_invalid_confidence": "positive|invalid",
        "s_newsizes_mismatch": "sizes length",
    }[case["id"]]
    with pytest.raises(ValueError, match=message):
        CHARTS[chart_type](**inputs)


@pytest.mark.parametrize(
    "case", REFERENCE["grouping_cases"], ids=lambda case: case["id"]
)
def test_grouping_against_r(case):
    inputs, expected = case["input"], case["expected"]
    groups = inputs["groups"]
    if "levels" in inputs:
        groups = pd.Categorical(groups, categories=inputs["levels"])
    result = qcc_groups(inputs["values"], groups)
    assert isinstance(result, pd.DataFrame)
    assert_r_numeric(result.to_numpy(), expected["data"])
    # R dimnames are always strings; pandas can retain the numeric group keys.
    numeric_groups = all(
        x is None or isinstance(x, (int, float)) for x in inputs["groups"]
    )
    for labels, reference in (
        (result.index, expected["rows"]),
        (result.columns, expected["columns"]),
    ):
        if reference is not None:
            if numeric_groups:
                assert list(map(float, labels)) == list(map(float, reference))
            else:
                assert list(labels) == reference


@pytest.mark.parametrize(
    "edge",
    REFERENCE["probability_edges"],
    ids=lambda e: f"{e['chart_type']}-{e['size']}-{e['confidence_hex']}",
)
def test_probability_limit_ties_and_adjacent_floats(edge):
    n = edge["size"]
    values = np.array([float.fromhex(x) for x in edge["values_hex"]])
    lower, upper = (float.fromhex(x) for x in edge["limits_hex"])
    if np.isfinite(lower) and np.isfinite(upper):
        assert values.tolist() == [
            np.nextafter(lower, -np.inf),
            lower,
            np.nextafter(lower, np.inf),
            np.nextafter(upper, -np.inf),
            upper,
            np.nextafter(upper, np.inf),
        ]
    data = (
        np.repeat(values[:, None], n, axis=1)
        if edge["chart_type"] == "xbar"
        else values
    )
    chart = CHARTS[edge["chart_type"]](
        data,
        sizes=n,
        center=0,
        std_dev=1,
        confidence_level=float.fromhex(edge["confidence_hex"]),
    )
    assert chart.lcl == (lower,) * len(values)
    assert chart.ucl == (upper,) * len(values)
    assert dict(chart.violations) == {
        rule: tuple(i - 1 for i in indices)
        for rule, indices in edge["violations"].items()
    }


def test_normal_quantile_endpoints_and_tail_branches():
    reference = REFERENCE["normal_quantiles"]
    inputs = map(float.fromhex, reference["p_hex"])
    assert [qcc_normal_quantile(p) for p in inputs] == list(
        map(float.fromhex, reference["quantile_hex"])
    )


@pytest.mark.parametrize(
    "edge,offset_edge",
    list(
        zip(
            REFERENCE["platform_sensitive_edges"],
            REFERENCE["platform_sensitive_offset_edges"],
            strict=True,
        )
    ),
    ids=[e["confidence_hex"] for e in REFERENCE["platform_sensitive_edges"]],
)
def test_platform_sensitive_probability_limits(edge, offset_edge):
    # A 1-ULP difference in Windows R's x87 log versus Python's libm can
    # propagate to several ULPs in the final AS 241 quantile.
    # Compare independently computed continuous limits at the specified tolerances.
    kwargs = {
        "center": 0,
        "std_dev": 1,
        "confidence_level": float.fromhex(edge["confidence_hex"]),
    }
    lower, upper = map(float.fromhex, edge["limits_hex"])
    assert offset_edge["limits_hex"] == edge["limits_hex"]
    assert offset_edge["confidence_hex"] == edge["confidence_hex"]
    offset = 1e-12
    obs = list(map(float.fromhex, offset_edge["values_hex"]))
    assert obs == [lower - offset, lower + offset, upper - offset, upper + offset]
    chart = xbar_one(obs, **kwargs)
    assert_r_numeric(chart.lcl, [lower] * len(obs))
    assert_r_numeric(chart.ucl, [upper] * len(obs))
    assert dict(chart.violations) == {
        rule: tuple(i - 1 for i in indices)
        for rule, indices in offset_edge["violations"].items()
    }

    # Give both engines the same exact R boundaries to replay its equality
    # and one-ULP-neighbor corpus, including qcc's upper-then-lower ordering.
    obs = list(map(float.fromhex, edge["values_hex"]))
    fixed = xbar_one(obs, limits=[lower, upper], **kwargs)
    assert dict(fixed.violations) == {
        rule: tuple(i - 1 for i in indices)
        for rule, indices in edge["violations"].items()
    }

    # Each Python limit itself and both adjacent binary64 values exercise the
    # strict rule even on hosts where the independent R limit differs.
    low, high = chart.lcl[0], chart.ucl[0]
    obs = [
        low - offset,
        np.nextafter(low, -np.inf),
        low,
        np.nextafter(low, np.inf),
        low + offset,
        high - offset,
        np.nextafter(high, -np.inf),
        high,
        np.nextafter(high, np.inf),
        high + offset,
    ]
    local = xbar_one(obs, **kwargs)
    assert local.lcl == (low,) * len(obs)
    assert local.ucl == (high,) * len(obs)
    assert dict(local.violations) == {
        "beyond_limits": (8, 9, 0, 1),
        "violating_runs": (),
    }


def test_default_moving_range_keeps_the_r_monitoring_boundary():
    edge = REFERENCE["moving_range_edge"]
    monitor = float.fromhex(edge["newdata_hex"])
    result = xbar_one(edge["data"], center=0, newdata=[monitor])
    assert result.ucl[-1] == float.fromhex(edge["ucl_hex"]) == monitor
    assert result.violations["beyond_limits"] == tuple(
        i - 1 for i in edge["beyond_limits"]
    )
