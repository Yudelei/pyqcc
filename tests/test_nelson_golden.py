"""Independently scored R windows on chart statistics fitted by qcc 2.7."""

import json
from pathlib import Path

import pytest

from pyqcc import qcc

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures/nelson_golden.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["id"])
def test_nelson_signal_endpoints_match_r(case):
    chart = qcc(**case["input"], type=case["type"], rules="nelson")
    expected = {
        name: tuple(i - REFERENCE["reference"]["index_base"] for i in indices)
        for name, indices in case["violations"].items()
    }
    assert chart.violations == expected
