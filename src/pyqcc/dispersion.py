"""Variance-ratio test for overdispersion in Poisson or binomial counts."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

from ._data import as_float_array
from .stats import _r_sum, _row_means

type Distribution = Literal["poisson", "binomial"]


@dataclass(frozen=True, slots=True, kw_only=True)
class OverdispersionResult:
    """Variance components and the chi-squared test returned by qcc 2.7."""

    distribution: Distribution
    n: int
    df: int
    observed_variance: float
    theoretical_variance: float
    variance_ratio: float
    statistic: float
    p_value: float


def _vector(values: ArrayLike) -> NDArray[np.float64]:
    array = np.atleast_1d(as_float_array(values))
    if array.ndim == 2 and array.shape[1] == 1:
        return array[:, 0]
    if array.ndim != 1:
        raise ValueError("counts and sizes must be vectors")
    return array


def _mean(values: NDArray[np.float64]) -> float:
    if not values.size or np.isnan(values).any():
        return np.nan
    return float(_row_means(values[None, :])[0])


def overdispersion_test(
    x: ArrayLike, size: ArrayLike | None = None, *, type: str | None = None
) -> OverdispersionResult:
    """Test count dispersion relative to a Poisson or binomial model.

    Supplying one sample size per count selects the binomial model by default.
    The observed variance is the sample variance of the raw counts. qcc uses
    a common binomial probability and the arithmetic mean sample size.
    As in R, missing values propagate and the p-value has five significant
    digits after subtraction of the lower-tail chi-squared probability from 1.
    """
    model = type if type is not None else ("poisson" if size is None else "binomial")
    if isinstance(model, str) and model and "poisson".startswith(model):
        distribution: Distribution = "poisson"
    elif isinstance(model, str) and model and "binomial".startswith(model):
        distribution = "binomial"
    else:
        raise ValueError("type must be 'poisson' or 'binomial'")

    counts = _vector(x)
    sizes = None if size is None else _vector(size)
    n = len(counts)
    if distribution == "binomial" and sizes is None:
        raise ValueError("binomial data require size")
    if sizes is not None and len(sizes) != n:
        raise ValueError("x and size must have the same length")

    df = n - 1
    mean = _mean(counts)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        observed = np.var(counts, mean=mean, ddof=1) if df > 0 else np.nan
        if np.isinf(observed) and df > 1:
            # R can accumulate a sum of squares wider than binary64 before
            # dividing by df. Scale first when only that sum overflowed.
            observed = np.sum(np.square((counts - mean) / np.sqrt(df)))
        if distribution == "binomial":
            rate = np.divide(_r_sum(counts), _r_sum(sizes))
            theoretical = _mean(sizes) * rate * (1 - rate)
        else:
            theoretical = mean
        ratio = np.divide(observed, theoretical)
        statistic = np.divide(observed * df, theoretical)
        probability = 1.0 - chi2.cdf(statistic, df)

    return OverdispersionResult(
        distribution=distribution,
        n=n,
        df=df,
        observed_variance=float(observed),
        theoretical_variance=float(theoretical),
        variance_ratio=float(ratio),
        statistic=float(statistic),
        p_value=float(format(probability, ".5g")),
    )
