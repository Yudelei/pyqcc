"""One-dimensional Pareto frequency tables, following qcc 2.7."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from string import ascii_uppercase
from warnings import warn

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._data import as_float_array
from .results import Vector, _vector
from .stats import _round_extended


@dataclass(frozen=True, slots=True, kw_only=True)
class ParetoResult:
    """A sorted table. Percentages are on the 0–100 scale used by R."""

    categories: tuple[str, ...]
    frequencies: Vector
    cumulative_frequencies: Vector
    percentages: Vector
    cumulative_percentages: Vector
    percentage_base: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "categories", tuple(map(str, self.categories)))
        for field in (
            "frequencies",
            "cumulative_frequencies",
            "percentages",
            "cumulative_percentages",
        ):
            values = _vector(getattr(self, field))
            if len(values) != len(self.categories):
                raise ValueError(f"{field} must have one entry per category")
            object.__setattr__(self, field, values)
        object.__setattr__(self, "percentage_base", float(self.percentage_base))


def _cumulative(freq: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(freq, dtype=np.longdouble).astype(float)
    # On Windows NumPy longdouble has 53 significant bits; R accumulates with
    # 64. Normal integer frequency tables sum exactly in either format.
    if np.finfo(np.longdouble).nmant == 52:
        finite = freq[np.isfinite(freq)]
        if np.all(finite == np.trunc(finite)) and np.sum(np.abs(finite)) < 2**52:
            return cumulative
        total = Fraction(0)
        for i, value in enumerate(freq):
            if not np.isfinite(value):
                break
            total = _round_extended(total + Fraction.from_float(float(value)))
            try:
                cumulative[i] = float(total)
            except OverflowError:
                cumulative[i] = np.inf if total > 0 else -np.inf
    return cumulative


def pareto_analysis(
    counts: Mapping[object, float] | ArrayLike,
    *,
    labels: Sequence[object] | None = None,
) -> ParetoResult:
    """Sort frequencies stably in descending order, with missing values last.

    Mapping keys or a Series index supply labels. An unnamed vector receives R's
    A, B, ..., Z, A1, B1, ... labels. Ties retain input order.
    """
    # R's integer cumsum has an explicit 32-bit overflow boundary. Ordinary
    # Python sequences use the numeric (double) convention of the qcc example.
    dtype = getattr(counts, "dtype", None)
    integer32 = getattr(dtype, "kind", None) == "i" and dtype.itemsize == 4
    if isinstance(counts, Mapping):
        if labels is None:
            labels = tuple(counts)
        counts = tuple(counts.values())
    elif isinstance(counts, pd.Series) and labels is None:
        labels = counts.index
    values = np.atleast_1d(as_float_array(counts))
    if values.ndim != 1:
        raise ValueError("counts must be a one-dimensional frequency vector")
    if labels is None:
        labels = tuple(
            ascii_uppercase[i % 26] + (str(i // 26) if i >= 26 else "")
            for i in range(len(values))
        )
    if isinstance(labels, str) or len(labels) != len(values):
        raise ValueError("labels must contain one entry per frequency")
    names = tuple(map(str, labels))
    order = np.argsort(-values, kind="stable")
    freq = values[order]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        cumulative = _cumulative(freq)
        if integer32:
            overflow = np.flatnonzero((cumulative >= 2**31) | (cumulative <= -(2**31)))
            if overflow.size:
                warn(
                    "integer overflow in cumulative frequency",
                    RuntimeWarning,
                    stacklevel=2,
                )
                cumulative[overflow[0] :] = np.nan
        # pareto.chart scales both columns by max(cumsum, na.rm=TRUE).
        base = np.fmax.reduce(cumulative, initial=-np.inf)
        return ParetoResult(
            categories=tuple(names[i] for i in order),
            frequencies=freq,
            cumulative_frequencies=cumulative,
            percentages=freq / base * 100,
            cumulative_percentages=cumulative / base * 100,
            percentage_base=base,
        )
