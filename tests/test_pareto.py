import json
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyqcc.pareto import pareto_analysis

CASES = json.loads(
    (Path(__file__).parent / "fixtures/pareto_golden.json").read_text("utf-8")
)["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_frequency_table_matches_r(case):
    counts = (
        np.asarray(case["counts"], dtype=np.int32)
        if case["integer32"]
        else case["counts"]
    )
    with (
        pytest.warns(RuntimeWarning, match="integer overflow")
        if case["overflow"]
        else nullcontext()
    ):
        result = pareto_analysis(counts, labels=case["labels"])
    assert result.categories == tuple(case["categories"])
    for field in (
        "frequencies",
        "cumulative_frequencies",
        "percentages",
        "cumulative_percentages",
    ):
        actual = getattr(result, field)
        expected = np.asarray(case[field], dtype=float)
        assert np.shape(actual) == expected.shape
        assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_labeled_inputs_and_immutable_snapshots():
    counts = {"c": 4, "a": 7, "b": 4}
    series = pd.Series(counts)
    result = pareto_analysis(counts)
    assert result == pareto_analysis(series)
    assert result.categories == ("a", "c", "b")
    series.iloc[:] = 0
    assert result.frequencies == (7, 4, 4)
    with pytest.raises(FrozenInstanceError):
        result.percentages = ()
    with pytest.raises(ValueError, match="one-dimensional"):
        pareto_analysis([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="labels"):
        pareto_analysis([3, 5], labels=["A"])


@pytest.mark.parametrize("dtype", ["<i4", ">i4", "Int32"])
def test_integer_cumulative_overflow_respects_storage_order(dtype):
    raw = [2**31 - 1, 1]
    data = (
        pd.Series(raw, dtype=dtype) if dtype == "Int32" else np.array(raw, dtype=dtype)
    )
    with pytest.warns(RuntimeWarning, match="integer overflow"):
        result = pareto_analysis(data)
    np.testing.assert_equal(result.cumulative_frequencies, [2**31 - 1, np.nan])
