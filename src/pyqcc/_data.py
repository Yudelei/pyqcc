"""Normalize univariate observations to a matrix with one subgroup per row."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


def as_float_array(data: ArrayLike) -> NDArray[np.float64]:
    """Convert numeric observations to floats, representing missing values as NaN."""
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return data.to_numpy(dtype=float, na_value=np.nan)
    if np.ma.isMaskedArray(data):
        return np.ma.asarray(data, dtype=float).filled(np.nan)
    if isinstance(data, (list, tuple)) and any(np.ma.isMaskedArray(x) for x in data):
        # Stacking masked rows with np.asarray would expose their storage values.
        data = [as_float_array(x) if np.ma.isMaskedArray(x) else x for x in data]
    return np.asarray(data, dtype=float)


def observation_matrix(data: ArrayLike) -> NDArray[np.float64]:
    """Preserve row order, promote vectors to columns and pad ragged rows with NaN."""
    try:
        values = as_float_array(data)
    except ValueError:
        if isinstance(data, (pd.DataFrame, pd.Series)):
            raise
        rows = [as_float_array(row) for row in data]
        if not rows or any(row.ndim != 1 for row in rows):
            raise ValueError(
                "ragged data must contain one-dimensional subgroups"
            ) from None
        values = np.full((len(rows), max(map(len, rows))), np.nan)
        for i, row in enumerate(rows):
            values[i, : len(row)] = row
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not len(values):
        raise ValueError("data must be a nonempty vector or matrix with groups in rows")
    return values


def subgroup_sizes(
    matrix: NDArray[np.float64], sizes: ArrayLike | None, *, expand: bool = False
) -> NDArray[np.intp]:
    """Infer valid counts per row. Chart entry points expand a supplied scalar."""
    if sizes is None:
        return np.count_nonzero(~np.isnan(matrix), axis=1)
    if np.ma.is_masked(sizes):
        raise ValueError("sizes must be nonnegative integers")
    values = np.atleast_1d(np.asarray(sizes))
    if values.ndim != 1 or len(values) not in (1, len(matrix)):
        raise ValueError("sizes length doesn't match with data")
    if values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
        raise ValueError("sizes must be nonnegative integers")
    if np.any(values != np.floor(values)) or np.any(values < 0):
        raise ValueError("sizes must be nonnegative integers")
    if int(np.max(values)) > np.iinfo(np.intp).max:
        raise ValueError("sizes exceed the platform's maximum array dimension")
    counts = values.astype(np.intp)
    return np.broadcast_to(counts, (len(matrix),)) if expand else counts


def qcc_groups(data: ArrayLike, sample: ArrayLike) -> pd.DataFrame:
    """Split a long measurement vector by sample, as in qcc.groups().

    Group order follows sorted keys or categorical levels. Missing group keys
    are dropped, observations retain input order, and short rows are NaN-padded.
    When every group has at most one value, R simplifies to one row with
    group names on its columns.
    """
    if np.ndim(data) != 1 or np.ndim(sample) != 1 or len(data) != len(sample):
        raise ValueError("data and sample must be vectors of equal length")
    values = pd.Series(data).reset_index(drop=True)
    keys = pd.Series(sample).reset_index(drop=True)
    groups = values.groupby(keys, sort=True, observed=False, dropna=True).indices
    if not groups:
        raise ValueError("at least one nonmissing sample key is required")
    labels = list(groups)
    values = values.to_numpy(dtype=float, na_value=np.nan)
    width = max(map(len, groups.values()))
    if width == 0:
        raise ValueError("at least one observation must have a nonmissing sample key")
    rows = np.full((len(labels), width), np.nan)
    for row, indices in zip(rows, groups.values(), strict=True):
        row[: len(indices)] = values[indices]
    if width == 1:
        return pd.DataFrame(rows.T, index=pd.RangeIndex(1, 2), columns=labels)
    return pd.DataFrame(rows, index=labels)
