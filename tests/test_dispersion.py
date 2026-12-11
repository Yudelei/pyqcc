"""Compare the overdispersion test directly with the installed R reference."""

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyqcc.dispersion import OverdispersionResult, overdispersion_test

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/dispersion_golden.json").read_text("utf-8")
)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["id"])
def test_overdispersion_against_r(case):
    if "error" in case:
        with pytest.raises(ValueError, match="size|type"):
            overdispersion_test(**case["input"])
        return
    actual = overdispersion_test(**case["input"])
    expected = case["expected"]
    assert isinstance(actual, OverdispersionResult)
    assert actual.distribution == expected["distribution"]
    assert (actual.n, actual.df) == (expected["n"], expected["df"])
    for key in (
        "observed_variance",
        "theoretical_variance",
        "variance_ratio",
        "statistic",
        "p_value",
    ):
        ref = np.nan if expected[key] is None else float(expected[key])
        assert np.allclose(
            getattr(actual, key), ref, rtol=1e-6, atol=1e-8, equal_nan=True
        )
    if expected["p_value"] is not None:
        # The absolute tolerance alone masks a rounded zero in a tiny tail.
        assert np.isclose(actual.p_value, expected["p_value"], rtol=1e-6, atol=0)


def test_overdispersion_result_and_vector_inputs():
    counts = pd.Series([1, 2, 3], dtype="Int64")
    sizes = np.array([3, 6, 9])
    result = overdispersion_test(counts, sizes)
    assert result == overdispersion_test(counts.to_frame(), sizes[:, None])
    with pytest.raises(FrozenInstanceError):
        result.p_value = 0
    counts.iloc[0] = pd.NA
    assert np.isnan(overdispersion_test(counts, sizes).p_value)
    with pytest.raises(ValueError, match="vectors"):
        overdispersion_test([[1, 2], [3, 4]])
