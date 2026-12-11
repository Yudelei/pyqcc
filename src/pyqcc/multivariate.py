"""Hotelling T² charts and finite-sample limits following R qcc 2.7."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dgecon, dgesv, dpocon
from scipy.special import betaincinv, gammaincinv
from scipy.stats import f

from ._data import as_float_array
from .results import Matrix, Vector, _ImmutableSnapshot, _ResultMapping
from .rules import _beyond_limits
from .stats import _extended_accumulation, _round_extended, _row_means

type ParameterMode = Literal["qcc", "known"]
type ChartKind = Literal["T2", "T2.single"]
type MultivariateData = ArrayLike | Mapping[str, ArrayLike]
type Cube = tuple[Matrix, ...]


def _matrix(rows) -> Matrix:
    return tuple(tuple(map(float, row)) for row in rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class T2StatsResult(_ImmutableSnapshot):
    """The T² values, group means, location and covariance used in the fit."""

    statistics: Vector
    means: Matrix
    center: Vector
    cov: Matrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "statistics", tuple(map(float, self.statistics)))
        object.__setattr__(self, "means", _matrix(self.means))
        object.__setattr__(self, "center", tuple(map(float, self.center)))
        object.__setattr__(self, "cov", _matrix(self.cov))


@dataclass(frozen=True, slots=True, kw_only=True)
class T2LimitsResult:
    """The lower/upper pair for each of the two fitted-limit distributions."""

    control: tuple[float, float]
    prediction: tuple[float, float]

    def __post_init__(self) -> None:
        for name in ("control", "prediction"):
            low, high = getattr(self, name)
            object.__setattr__(self, name, (float(low), float(high)))


@dataclass(frozen=True, slots=True, kw_only=True)
class MultivariateControlChartResult(T2StatsResult):
    """Calibration fit and monitoring scores. Data axes are group, replicate, variable.

    limits and pred_limits retain their compact two-column shapes. Each enabled
    rule compares the full calibration-plus-monitoring sequence, in qcc order.
    """

    chart_type: ChartKind
    data: Cube
    new_data: Cube
    new_statistics: Vector
    new_means: Matrix
    labels: tuple[str, ...]
    new_labels: tuple[str, ...]
    variable_names: tuple[str, ...]
    limits: Matrix
    pred_limits: Matrix
    confidence_level: float
    parameter_mode: ParameterMode
    violations: Mapping[str, tuple[int | None, ...]]
    sizes: tuple[int, ...] = ()
    new_sizes: tuple[int, ...] = ()

    def __setstate__(self, state):
        T2StatsResult.__setstate__(self, state)
        # Through 0.6.1, every score used the full stored replicate-axis width.
        for name, groups in (("sizes", self.data), ("new_sizes", self.new_data)):
            if not hasattr(self, name):
                object.__setattr__(self, name, tuple(map(len, groups)))

    def __post_init__(self) -> None:
        T2StatsResult.__post_init__(self)
        for name in ("data", "new_data"):
            object.__setattr__(
                self, name, tuple(_matrix(row) for row in getattr(self, name))
            )
        for name, groups in (("sizes", self.data), ("new_sizes", self.new_data)):
            counts = tuple(map(int, getattr(self, name)))
            if groups and not counts:
                counts = tuple(
                    map(
                        int,
                        _group_sizes(
                            np.asarray(groups), self.parameter_mode == "known"
                        ),
                    )
                )
            if len(counts) != len(groups) or any(n <= 0 for n in counts):
                raise ValueError("sizes must provide a positive count for every group")
            object.__setattr__(self, name, counts)
        for name in ("new_means", "limits", "pred_limits"):
            object.__setattr__(self, name, _matrix(getattr(self, name)))
        object.__setattr__(
            self, "new_statistics", tuple(map(float, self.new_statistics))
        )
        for name in ("labels", "new_labels", "variable_names"):
            object.__setattr__(self, name, tuple(map(str, getattr(self, name))))
        object.__setattr__(
            self,
            "violations",
            _ResultMapping(
                {key: tuple(indices) for key, indices in self.violations.items()}
            ),
        )

    @property
    def ngroups(self) -> int:
        return len(self.statistics)

    @property
    def size(self) -> int:
        """Width of the calibration replicate axis, including any padding."""
        return len(self.data[0])

    @property
    def nvars(self) -> int:
        return len(self.center)


def _column_cube(columns):
    matrices = []
    groups = None
    replicates = None
    for column in columns:
        if isinstance(column, (pd.Series, pd.DataFrame)):
            if groups is not None:
                if not groups.is_unique or not column.index.is_unique:
                    raise ValueError(
                        "group labels must be unique to pair variable matrices"
                    )
                if not groups.equals(column.index):
                    raise ValueError("variable matrices have different group labels")
            groups = column.index
        # A single observation per group is already paired by row. In grouped
        # DataFrames each column identifies a particular paired replicate.
        if isinstance(column, pd.DataFrame) and column.shape[1] > 1:
            if not column.columns.is_unique:
                raise ValueError("replicate labels must be unique within each variable")
            if replicates is None:
                replicates = column.columns
            elif not replicates.equals(column.columns):
                order = column.columns.get_indexer(replicates)
                if len(column.columns) != len(replicates) or np.any(order < 0):
                    raise ValueError(
                        "variable matrices have different replicate labels"
                    )
                column = column.iloc[:, order]
        values = as_float_array(column)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or (matrices and values.shape != matrices[0].shape):
            raise ValueError(
                "each variable must have matching group counts and sample sizes"
            )
        matrices.append(values)
    return np.stack(matrices, axis=-1), groups


def _observations(data: MultivariateData):
    names = labels = None
    if isinstance(data, Mapping):
        if not data:
            raise ValueError("data must contain at least one variable")
        names = tuple(map(str, data))
        cube, labels = _column_cube(data.values())
    elif isinstance(data, pd.DataFrame):
        names = tuple(map(str, data.columns))
        labels = tuple(map(str, data.index))
        cube = as_float_array(data)[:, None, :]
    elif isinstance(data, Sequence) and len(data) and np.ndim(data[0]) == 2:
        # A sequence of variable matrices follows the convention of an R list.
        cube, labels = _column_cube(data)
    else:
        cube = as_float_array(data)
        if cube.ndim == 2:
            cube = cube[:, None, :]
    if cube.ndim != 3 or min(cube.shape) == 0:
        raise ValueError(
            "expected nonempty observations with group, replicate and variable axes"
        )
    if names is not None and len(set(names)) != len(names):
        raise ValueError("variable names must be unique")
    return cube, names, labels


def _endpoint_scores(centered, covariance):
    """Score the degenerate Phase I beta boundary using reference BLAS order.

    With m=p+1 individuals and estimated parameters, every mathematical
    statistic equals the UCL. The Windows R reference uses separate products
    and additions in its solve() and %*% calls. A fused BLAS operation can
    reverse a strict comparison. Keep this small-matrix path local to the tie.
    """
    lu = covariance.copy()
    p = len(lu)
    inverse = np.eye(p)
    # Partial-pivot LU followed by lower and upper triangular solves.
    # Separate each rank-one update to retain the reference rounding.
    for k in range(p):
        pivot = k + int(np.argmax(abs(lu[k:, k])))
        if pivot != k:
            lu[[k, pivot]] = lu[[pivot, k]]
            inverse[[k, pivot]] = inverse[[pivot, k]]
        diagonal = lu[k, k]
        if diagonal == 0:
            raise ValueError("covariance matrix is singular")
        if abs(diagonal) >= np.finfo(float).tiny:
            lu[k + 1 :, k] *= 1 / diagonal
        else:
            lu[k + 1 :, k] /= diagonal
        lu[k + 1 :, k + 1 :] -= lu[k + 1 :, k, None] * lu[k, k + 1 :]
    for k in range(p):
        inverse[k + 1 :] -= lu[k + 1 :, k, None] * inverse[k]
    for k in reversed(range(p)):
        inverse[k] /= lu[k, k]
        inverse[:k] -= lu[:k, k, None] * inverse[k]
    transformed = np.zeros_like(centered)
    for k in range(p):
        transformed += centered[:, k, None] * inverse[k, :]
    scores = np.zeros(len(centered))
    for k in range(p):
        scores += transformed[:, k] * centered[:, k]
    return scores


def _subgroup_mean(row, known):
    values = row[~np.isnan(row)]
    n = len(values)
    if not n:
        return np.nan
    if np.isinf(values).any():
        with np.errstate(invalid="ignore"):
            return np.mean(values)
    if known:
        try:
            return fsum(values) / n
        except OverflowError:
            return float(sum(map(Fraction, values)) / n)
    # stats.T2 uses base::rowMeans: accumulate in long double, divide once,
    # then store in binary64. R's mean() adds a different residual correction.
    if np.finfo(np.longdouble).nmant == 63:
        return float(np.cumsum(values, dtype=np.longdouble)[-1] / n)
    total, scale, _ = _extended_accumulation(values)
    return float(_round_extended(Fraction(total, n * scale)))


def _fit(
    cube: np.ndarray,
    center,
    cov,
    *,
    single: bool,
    endpoint_scoring: bool = False,
    sizes: np.ndarray | None = None,
) -> T2StatsResult:
    m, n, p = cube.shape
    beta_endpoint = single and m == p + 1 and center is None and cov is None
    if (
        single
        and n != 1
        and not (isinstance(cov, _KnownCovariance) and np.all(sizes == 1))
    ):
        raise ValueError("T2.single requires one observation per group")
    if not single and n == 1 and cov is None:
        raise ValueError(
            "pooled covariance requires at least two observations per group"
        )
    by_variable = np.moveaxis(cube, -1, 0)
    if center is None:
        # sapply(data, mean) traverses each variable matrix down columns.
        center = _row_means(by_variable.transpose(0, 2, 1).reshape(p, m * n))
        if single:
            center[np.isnan(by_variable).any(axis=(1, 2))] = np.nan
    center = np.atleast_1d(as_float_array(center))
    if center.shape != (p,):
        raise ValueError(f"center must contain {p} variable means")
    means = (
        cube[:, 0, :]
        if single and n == 1
        else np.array(
            [
                _subgroup_mean(row, isinstance(cov, _KnownCovariance))
                for row in by_variable.reshape(p * m, n)
            ]
        )
        .reshape(p, m)
        .T
    )
    centered = means - center
    if isinstance(cov, _KnownCovariance):
        return T2StatsResult(
            statistics=sizes * cov.squared_distance(centered),
            means=means,
            center=center,
            cov=cov.matrix,
        )
    if cov is None:
        if single:
            with np.errstate(invalid="ignore", divide="ignore"):
                if beta_endpoint:
                    cov = np.zeros((p, p))
                    for row in centered:
                        cov += row[:, None] * row[None, :]
                    cov /= m - 1
                else:
                    cov = (centered.T @ centered) / (m - 1)
        else:
            within = cube - means[:, None, :]
            cov = ((within.transpose(0, 2, 1) @ within) / (n - 1)).mean(axis=0)
    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    if cov.shape != (p, p):
        raise ValueError(f"covariance must be a {p} by {p} matrix")
    # Like R's solve.default, reject both an exact singularity and reciprocal
    # condition numbers below machine epsilon in the matrix 1-norm.
    lu, _, inverse, info = dgesv(cov, np.eye(p))
    if info != 0 or (
        np.isfinite(lu).all()
        and dgecon(lu, np.linalg.norm(cov, 1))[0] < np.finfo(float).eps
    ):
        raise ValueError("covariance matrix is singular or computationally singular")
    if (beta_endpoint or endpoint_scoring) and np.isfinite(cov).all():
        statistics = _endpoint_scores(centered, cov)
    else:
        statistics = n * np.array([(row @ inverse) @ row for row in centered])
    return T2StatsResult(statistics=statistics, means=means, center=center, cov=cov)


def stats_t2(data: MultivariateData, center=None, cov=None) -> T2StatsResult:
    """Compute group-mean T² values using the pooled within-group covariance."""
    return _fit(_observations(data)[0], center, cov, single=False)


def stats_t2_single(data: MultivariateData, center=None, cov=None) -> T2StatsResult:
    """Compute individual T² values. An explicit center also centers covariance estimation."""
    return _fit(_observations(data)[0], center, cov, single=True)


def _t2_limits(m, n, p, conf, parameter_mode, single):
    if not all(
        isinstance(v, Integral) and not isinstance(v, bool) and v > 0 for v in (m, n, p)
    ):
        raise ValueError("ngroups, size and nvars must be positive integers")
    if not 0 <= conf <= 1:
        raise ValueError("conf must be between 0 and 1")
    if parameter_mode == "known":
        # R qchisq(conf, p). The mean and covariance are known independently
        # of the calibration observations, so both phases use the same law.
        ctrl = pred = 2 * gammaincinv(p / 2, conf)
    elif parameter_mode != "qcc":
        raise ValueError("parameter_mode must be 'qcc' or 'known'")
    elif single:
        shape = (m - p - 1) / 2
        quantile = float(conf > 0) if shape == 0 else betaincinv(p / 2, shape, conf)
        ctrl = (m - 1) ** 2 / m * quantile
        pred = (
            p * (m + 1) * (m - 1) / (m * (m - p)) * f.ppf(conf, p, m - p)
            if m > p
            else np.nan
        )
    else:
        df = m * (n - 1) - p + 1
        factor = p * (n - 1) / df * f.ppf(conf, p, df) if df > 0 else np.nan
        ctrl, pred = (m - 1) * factor, (m + 1) * factor
    return T2LimitsResult(control=(0.0, ctrl), prediction=(0.0, pred))


def limits_t2(
    ngroups: int,
    size: int,
    nvars: int,
    conf: float,
    *,
    parameter_mode: ParameterMode = "qcc",
) -> T2LimitsResult:
    """Phase I and II limits for grouped data, using qcc's two F multipliers."""
    return _t2_limits(ngroups, size, nvars, conf, parameter_mode, False)


def limits_t2_single(
    ngroups: int,
    size: int = 1,
    nvars: int | None = None,
    conf: float = 0.95,
    *,
    parameter_mode: ParameterMode = "qcc",
) -> T2LimitsResult:
    """Phase I beta and Phase II F limits for individuals (R limits.T2.single)."""
    return _t2_limits(ngroups, size, nvars, conf, parameter_mode, True)


def _bounds(spec, calculated):
    if isinstance(spec, (bool, np.bool_)):
        return (calculated,) if spec else ()
    pairs = np.atleast_2d(as_float_array(spec))
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError("limits must be a lower/upper pair or a two-column matrix")
    return _matrix(pairs)


def _outside(statistics, limits):
    if not limits:
        return ()
    low, high = np.asarray(limits).T
    return _beyond_limits(statistics, low, high)


def _labels(labels, start, count):
    chosen = range(start, start + count) if labels is None else labels
    if isinstance(chosen, str) or len(chosen) != count:
        raise ValueError("labels must match the number of groups")
    return tuple(map(str, chosen))


@dataclass(frozen=True, slots=True)
class _KnownCovariance:
    matrix: np.ndarray
    scales: np.ndarray
    factor: np.ndarray

    def squared_distance(self, offsets: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distances in correlation units, over the last axis."""
        rows = offsets.reshape(-1, len(self.scales)) / self.scales
        white = solve_triangular(self.factor, rows.T, lower=True, check_finite=False)
        return np.sum(white * white, axis=0).reshape(offsets.shape[:-1])


def _known_covariance(cov, p: int) -> _KnownCovariance:
    matrix = np.atleast_2d(as_float_array(cov))
    message = "known covariance must be symmetric positive definite"
    if (
        matrix.shape != (p, p)
        or not np.isfinite(matrix).all()
        or np.any(matrix.diagonal() <= 0)
    ):
        raise ValueError(message)
    scales = np.sqrt(matrix.diagonal())
    # At subnormal variances the product of two standard deviations may
    # round to a different covariance. Divide by the smaller scale first
    # so the intermediate remains representable for widely differing units.
    smaller = np.minimum.outer(scales, scales)
    larger = np.maximum.outer(scales, scales)
    with np.errstate(over="ignore", invalid="ignore"):
        correlations = matrix / smaller / larger
    if not np.isfinite(correlations).all() or not np.allclose(
        correlations, correlations.T
    ):
        raise ValueError(message)
    if not np.array_equal(matrix, matrix.T):
        # Use the same symmetric matrix for Cholesky validation and T² scoring.
        # Preserve the diagonal and average each off-diagonal pair only once.
        matrix = matrix.copy()
        i, j = np.tril_indices(p, -1)
        matrix[i, j] += (matrix[j, i] - matrix[i, j]) * 0.5
        matrix[j, i] = matrix[i, j]
        correlations = matrix / smaller / larger
    np.fill_diagonal(correlations, 1.0)
    try:
        factor = np.linalg.cholesky(correlations)
    except np.linalg.LinAlgError as exc:
        raise ValueError(message) from exc
    if (
        dpocon(factor, np.linalg.norm(correlations, 1), uplo="L")[0]
        < np.finfo(float).eps
    ):
        raise ValueError("covariance matrix is computationally singular")
    return _KnownCovariance(matrix, scales, factor)


def _group_sizes(cube: np.ndarray, known: bool) -> np.ndarray:
    if not known:
        return np.full(len(cube), cube.shape[1])
    missing = np.isnan(cube)
    empty = missing.all(axis=2)
    if np.any(missing.any(axis=2) != empty):
        raise ValueError(
            "known parameters require complete multivariate replicates or all-NaN padding"
        )
    sizes = (~empty).sum(axis=1)
    if np.any(sizes == 0):
        raise ValueError(
            "each known-parameter group needs at least one complete replicate"
        )
    return sizes


def mqcc(
    data: MultivariateData,
    type: ChartKind = "T2",
    *,
    center: ArrayLike | None = None,
    cov: ArrayLike | None = None,
    limits: bool | ArrayLike = True,
    pred_limits: bool | ArrayLike = False,
    labels: Sequence[object] | None = None,
    newdata: MultivariateData | None = None,
    newlabels: Sequence[object] | None = None,
    confidence_level: float | None = None,
    parameter_mode: ParameterMode = "qcc",
) -> MultivariateControlChartResult:
    """Fit on calibration data and apply that fit to all monitoring observations.

    A 3-D ndarray uses (groups, within-group observations, variables). A mapping
    or a sequence of matrices provides one groups-by-observations matrix per
    variable. Grouped DataFrames must have matching group indices, and their
    columns pair replicates by label. A 2-D array or DataFrame holds individual
    rows by variable.
    Named monitoring variables are aligned to the named calibration variables.
    The default matches qcc even when center/cov are supplied. Select 'known'
    explicitly to use chi-squared limits for externally known population values.
    In this mode, all-NaN replicate rows are padding; each subgroup needs
    at least one complete multivariate replicate.
    """
    if type not in ("T2", "T2.single"):
        raise ValueError("type must be 'T2' or 'T2.single'")
    cube, names, row_labels = _observations(data)
    m, n, p = cube.shape
    chart_type = "T2.single" if n == 1 else type
    level = (1 - 0.0027) ** p if confidence_level is None else float(confidence_level)
    if not isfinite(level) or not 0 < level < 1:
        raise ValueError("confidence_level must be in (0, 1)")
    known = parameter_mode == "known"
    if known:
        if center is None or cov is None:
            raise ValueError("known population limits require both center and cov")
        if not np.isfinite(as_float_array(center)).all():
            raise ValueError("known population center must be finite")
        cov = _known_covariance(cov, p)
    both = _t2_limits(m, n, p, level, parameter_mode, chart_type == "T2.single")
    ctrl, pred = _bounds(limits, both.control), _bounds(pred_limits, both.prediction)
    sizes = _group_sizes(cube, known)
    fit = _fit(cube, center, cov, single=chart_type == "T2.single", sizes=sizes)
    labels = _labels(labels if labels is not None else row_labels, 1, m)
    if newdata is None:
        if newlabels is not None:
            raise ValueError("newlabels require newdata")
        monitor, newstats, newmeans, newlabels, new_sizes = (), (), (), (), ()
    else:
        monitor, new_names, next_labels = _observations(newdata)
        if monitor.shape[2] != p:
            raise ValueError("newdata must have the calibration variable count")
        if names is not None and new_names is not None:
            if set(names) != set(new_names):
                raise ValueError("newdata variable names must match calibration data")
            monitor = monitor[:, :, [new_names.index(key) for key in names]]
        single = chart_type == "T2.single"
        new_sizes = _group_sizes(monitor, known)
        scored = _fit(
            monitor,
            fit.center,
            cov if known else fit.cov,
            single=single,
            sizes=new_sizes,
            endpoint_scoring=(single and m == p + 1 and center is None and cov is None),
        )
        newstats, newmeans = scored.statistics, scored.means
        newlabels = _labels(
            newlabels if newlabels is not None else next_labels, m + 1, len(newstats)
        )
    combined = fit.statistics + newstats
    return MultivariateControlChartResult(
        chart_type=chart_type,
        data=cube,
        new_data=monitor,
        sizes=sizes,
        new_sizes=new_sizes,
        means=fit.means,
        new_means=newmeans,
        center=fit.center,
        cov=fit.cov,
        statistics=fit.statistics,
        new_statistics=newstats,
        labels=labels,
        new_labels=newlabels,
        variable_names=names
        if names is not None
        else tuple(f"X{i + 1}" for i in range(p)),
        confidence_level=level,
        parameter_mode=parameter_mode,
        limits=ctrl,
        pred_limits=pred,
        violations={
            "beyond_limits": _outside(combined, ctrl),
            "violating_runs": (),
            "beyond_pred_limits": _outside(combined, pred),
        },
    )
