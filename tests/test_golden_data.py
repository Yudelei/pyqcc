"""Check the qcc reference corpus and reproduce it with the installed R package."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads(
    (ROOT / "tests/fixtures/qcc_golden.json").read_text(encoding="utf-8")
)
CASES = GOLDEN["cases"]


def assert_numeric(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    missing = np.isnan(expected)
    assert np.array_equal(np.isnan(actual), missing)
    assert np.allclose(actual[~missing], expected[~missing], rtol=1e-6, atol=1e-8)


def test_reference_coverage():
    assert GOLDEN["schema_version"] == 1
    assert GOLDEN["reference"]["qcc_version"] == "2.7"
    assert GOLDEN["reference"]["index_base"] == 1
    assert GOLDEN["reference"]["limit_columns"] == ["lcl", "ucl"]
    assert GOLDEN["reference"]["run_length"] == 7
    assert len({case["id"] for case in CASES}) == len(CASES)
    assert {"xbar", "R", "S", "xbar.one", "p", "np", "c", "u"} <= {
        case["chart_type"] for case in CASES
    }
    methods = {case["input"].get("std_dev") for case in CASES}
    assert {
        "UWAVE-R",
        "UWAVE-SD",
        "MVLUE-R",
        "MVLUE-SD",
        "RMSDF",
        "MR",
        "SD",
    } <= methods
    assert {"pistonrings", "orangejuice", "circuit", "pcmanufact", "viscosity"} <= {
        case["dataset"] for case in CASES
    }


def test_monitoring_preserves_pistonrings_calibration():
    cases = {case["id"]: case["expected"] for case in CASES}
    trial = cases["pistonrings_trial"]
    monitored = cases["pistonrings_newdata"]
    assert len(trial["statistics"]) == 25
    assert len(monitored["new_statistics"]) == 15
    for name in ("statistics", "center", "std_dev", "limits"):
        assert_numeric(monitored[name], trial[name])


def test_rule_boundaries_and_index_conversion():
    expected = next(
        case["expected"] for case in CASES if case["id"] == "rule_boundaries"
    )
    assert len(expected["statistics"]) == 9
    # Python indices for this known sequence. Preserve qcc's ordering by side.
    assert [i - 1 for i in expected["violations"]["beyond_limits"]] == [21, 0]
    assert [i - 1 for i in expected["violations"]["violating_runs"]] == [
        18,
        19,
        20,
        21,
        9,
        10,
    ]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case_layout(case):
    inputs, expected = case["input"], case["expected"]
    for data, stats, sizes in (
        ("data", "statistics", "sizes"),
        ("newdata", "new_statistics", "new_sizes"),
    ):
        values = inputs.get(data, [])
        assert len(values) == len(expected[stats]) == len(expected[sizes])
        if values:
            assert np.asarray(values, dtype=float).ndim == 2
            assert np.all(np.isfinite(expected[stats]))
            assert np.all(np.asarray(expected[sizes]) > 0)

    n = len(expected["statistics"]) + len(expected["new_statistics"])
    limits = np.asarray(expected["limits"])
    assert limits.shape in {(1, 2), (n, 2)}
    assert np.all(np.isfinite(limits))
    assert np.all(limits[:, 0] <= limits[:, 1])
    assert set(expected["violations"]) == {"beyond_limits", "violating_runs"}
    for indices in expected["violations"].values():
        assert len(indices) == len(set(indices))
        assert all(type(i) is int and 1 <= i <= n for i in indices)
    statistics = np.array(expected["statistics"] + expected["new_statistics"])
    outside = (statistics < limits[:, 0]) | (statistics > limits[:, 1])
    assert set(np.flatnonzero(outside) + 1) == set(
        expected["violations"]["beyond_limits"]
    )


def find_rscript() -> str | None:
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if rscript or sys.platform != "win32":
        return rscript

    # Windows installers register R even when an open terminal has an older PATH.
    import winreg

    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, r"Software\R-core\R") as key:
                base, _ = winreg.QueryValueEx(key, "InstallPath")
        except FileNotFoundError:
            continue
        executable = Path(base) / "bin" / "Rscript.exe"
        if executable.is_file():
            return str(executable)
    return None


def _check_fresh_reference(actual, expected, path=()):
    """Exact discrete outputs and missingness, with the project tolerance for reals."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            # Runtime provenance may differ on another machine with qcc 2.7.
            if key in {"r_version", "r_platform"}:
                continue
            _check_fresh_reference(actual[key], value, (*path, key))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (item, value) in enumerate(zip(actual, expected, strict=True)):
            _check_fresh_reference(item, value, (*path, i))
    elif isinstance(expected, float) and "violations" not in path:
        assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8, equal_nan=True), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize(
    "family",
    [
        "attribute",
        "advanced",
        "capability",
        "geometric",
        "helpers",
        "dispersion",
        "multivariate",
        "ellipse",
        "oc",
        "pareto",
        "nelson",
    ],
)
def test_family_r_regeneration(family):
    rscript = find_rscript()
    if not rscript:
        pytest.skip("Install R or set RSCRIPT to run the live R comparison")
    with TemporaryDirectory(prefix="pyqcc-") as directory:
        output = Path(directory) / f"{family}.json"
        subprocess.run(
            [rscript, "--vanilla", f"scripts/generate_{family}_data.R", str(output)],
            cwd=ROOT,
            check=True,
        )
        fresh = json.loads(output.read_text(encoding="utf-8"))
    fixture = ROOT / "tests/fixtures" / f"{family}_golden.json"
    _check_fresh_reference(
        fresh,
        json.loads(fixture.read_text(encoding="utf-8")),
    )


def test_r_regenerates_golden_data():
    rscript = find_rscript()
    if not rscript:
        pytest.skip("Install R or set RSCRIPT to run the live R comparison")

    with TemporaryDirectory(prefix="pyqcc-") as directory:
        output = Path(directory) / "regenerated.json"
        subprocess.run(
            [rscript, "--vanilla", "scripts/generate_golden_data.R", str(output)],
            cwd=ROOT,
            check=True,
        )
        fresh = json.loads(output.read_text(encoding="utf-8"))
    assert fresh["schema_version"] == GOLDEN["schema_version"]
    assert fresh["reference"]["qcc_version"] == GOLDEN["reference"]["qcc_version"]
    assert fresh["reference"]["index_base"] == GOLDEN["reference"]["index_base"]
    assert fresh["constants"].keys() == GOLDEN["constants"].keys()
    for name, table in GOLDEN["constants"].items():
        assert fresh["constants"][name]["n"] == table["n"]
        assert_numeric(fresh["constants"][name]["values"], table["values"])

    for group in ("cases", "measurement_cases"):
        for actual, saved in zip(fresh[group], GOLDEN[group], strict=True):
            assert actual["id"] == saved["id"]
            assert actual["dataset"] == saved["dataset"]
            assert actual["chart_type"] == saved["chart_type"]
            assert actual["input"] == saved["input"]
            assert actual.get("warnings") == saved.get("warnings")
            assert actual["expected"].keys() == saved["expected"].keys()
            for name, reference in saved["expected"].items():
                value = actual["expected"][name]
                if reference is None or name in {
                    "sizes",
                    "new_sizes",
                    "labels",
                    "new_labels",
                    "violations",
                }:
                    assert value == reference, (saved["id"], name)
                else:
                    assert_numeric(value, reference)

    assert fresh["chart_errors"] == GOLDEN["chart_errors"]
    assert fresh["probability_edges"] == GOLDEN["probability_edges"]
    assert fresh["moving_range_edge"] == GOLDEN["moving_range_edge"]
    assert fresh["subgroup_range_edge"] == GOLDEN["subgroup_range_edge"]
    assert fresh["grouped_sd_edges"] == GOLDEN["grouped_sd_edges"]
    assert fresh["sample_sd_edge"] == GOLDEN["sample_sd_edge"]
    assert fresh["normal_quantiles"] == GOLDEN["normal_quantiles"]
    for name in ("platform_sensitive_edges", "platform_sensitive_offset_edges"):
        for actual, saved in zip(fresh[name], GOLDEN[name], strict=True):
            assert actual["confidence_hex"] == saved["confidence_hex"]
            assert actual["violations"] == saved["violations"]
            assert_numeric(
                list(map(float.fromhex, actual["limits_hex"])),
                list(map(float.fromhex, saved["limits_hex"])),
            )
    if fresh["reference"]["r_platform"] == GOLDEN["reference"]["r_platform"]:
        assert fresh["platform_sensitive_edges"] == GOLDEN["platform_sensitive_edges"]
        assert (
            fresh["platform_sensitive_offset_edges"]
            == GOLDEN["platform_sensitive_offset_edges"]
        )
    for actual, saved in zip(
        fresh["grouping_cases"], GOLDEN["grouping_cases"], strict=True
    ):
        assert actual["id"] == saved["id"]
        assert actual["input"] == saved["input"]
        assert actual["expected"]["rows"] == saved["expected"]["rows"]
        assert actual["expected"]["columns"] == saved["expected"]["columns"]
        assert_numeric(actual["expected"]["data"], saved["expected"]["data"])

    for actual, saved in zip(
        fresh["estimation_probes"], GOLDEN["estimation_probes"], strict=True
    ):
        assert actual["id"] == saved["id"]
        assert actual["r_function"] == saved["r_function"]
        assert actual["input"] == saved["input"]
        expected, regenerated = saved["expected"].copy(), actual["expected"].copy()
        if expected["status"] == "ok":
            reference = np.asarray(expected.pop("value"), dtype=float)
            value = np.asarray(regenerated.pop("value"), dtype=float)
            # qtukey can return an undefined lower quantile with a finite upper quantile.
            assert np.array_equal(np.isnan(value), np.isnan(reference))
            assert_numeric(value[~np.isnan(value)], reference[~np.isnan(reference)])
        assert regenerated == expected
