"""Immutable snapshots exchanged between the numerical and plotting layers."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field
from numbers import Integral
from operator import index
from types import MappingProxyType
from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from ._data import as_float_array, observation_matrix
from .constants import ConstantMode, _validate_mode

type Vector = tuple[float, ...]
type Matrix = tuple[Vector, ...]
type Sizes = tuple[int | float, ...]


class _ImmutableSnapshot:
    """All fields are immutable, so a deep copy may share the snapshot."""

    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


class _ResultMapping[K, V](Mapping[K, V]):
    """Read-only view of snapshotted tuples with a plain-dict export for asdict."""

    __slots__ = ("_proxy",)

    def __new__(cls, items):
        instance = super().__new__(cls)
        object.__setattr__(instance, "_proxy", MappingProxyType(dict(items)))
        return instance

    def __setattr__(self, name, value):
        raise AttributeError("result mappings are read-only")

    def __delattr__(self, name):
        raise AttributeError("result mappings are read-only")

    def __getitem__(self, key):
        return self._proxy[key]

    def __iter__(self):
        return iter(self._proxy)

    def __len__(self):
        return len(self._proxy)

    def __repr__(self):
        return repr(self._proxy)

    def copy(self):
        return self._proxy.copy()

    def __or__(self, other):
        return self._proxy | other

    def __ror__(self, other):
        return other | self._proxy

    def __reduce__(self):
        return type(self), (self.copy(),)

    def __deepcopy__(self, memo):
        # dataclasses.asdict delegates non-dict mappings to deepcopy. All keys
        # and tuple members are immutable; only the exported dict needs a copy.
        return self.copy()


@dataclass(frozen=True, slots=True, kw_only=True)
class StdDevResult:
    """Within-process sigma and the method actually selected for calibration."""

    chart_type: str
    method: str
    std_dev: float
    mode: ConstantMode


def _vector(values: ArrayLike) -> Vector:
    array = as_float_array(values)
    if array.ndim != 1:
        raise ValueError("expected a one-dimensional sequence")
    return tuple(map(float, array))


def _matrix(values) -> Matrix:
    if len(values) == 0:
        return ()
    return tuple(tuple(map(float, row)) for row in observation_matrix(values))


@dataclass(frozen=True, slots=True, kw_only=True)
class _SequentialResult(_ImmutableSnapshot):
    """Calibration and monitoring inputs shared by time-ordered chart results."""

    data: Matrix
    statistics: Vector
    sizes: Sizes
    center: float
    std_dev: float
    std_dev_method: str
    sample_type: Literal["xbar", "xbar.one"]
    mode: ConstantMode = "qcc"
    labels: tuple[str, ...] = ()
    new_data: Matrix = ()
    new_statistics: Vector = ()
    new_sizes: Sizes = ()
    new_labels: tuple[str, ...] = ()
    x: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        _validate_mode(self.mode)
        for prefix in ("", "new_"):
            data = _matrix(getattr(self, prefix + "data"))
            sizes = tuple(map(index, getattr(self, prefix + "sizes")))
            stats = _vector(getattr(self, prefix + "statistics"))
            labels = tuple(map(str, getattr(self, prefix + "labels")))
            n = sum(map(len, data)) if self.sample_type == "xbar.one" else len(data)
            if len(stats) != n or len(sizes) != len(data):
                raise ValueError(f"{prefix}data, sizes and statistics must align")
            if labels and len(labels) != len(stats):
                raise ValueError(f"{prefix}labels must match the number of statistics")
            for key, value in (
                ("data", data),
                ("sizes", sizes),
                ("statistics", stats),
                ("labels", labels),
            ):
                object.__setattr__(self, prefix + key, value)
        if not self.statistics:
            raise ValueError("at least one calibration point is required")
        object.__setattr__(self, "std_dev", float(self.std_dev))
        object.__setattr__(self, "center", float(self.center))
        count = len(self.statistics) + len(self.new_statistics)
        object.__setattr__(self, "x", tuple(range(1, count + 1)))

    def _indices(self, values) -> tuple[int, ...]:
        indices = tuple(map(index, values))
        if any(i < 0 or i >= len(self.x) for i in indices):
            raise ValueError("violation index outside the combined series")
        return indices


@dataclass(frozen=True, slots=True, kw_only=True)
class EwmaResult(_SequentialResult):
    """EWMA trajectory and time-dependent standard errors and limits."""

    chart_type: ClassVar[str] = "ewma"
    lambda_: float
    nsigmas: float
    y: Vector
    sigma: Vector
    lcl: Vector
    ucl: Vector
    violations: tuple[int, ...]

    def __post_init__(self) -> None:
        _SequentialResult.__post_init__(self)
        for name in ("y", "sigma", "lcl", "ucl"):
            values = _vector(getattr(self, name))
            if len(values) != len(self.x):
                raise ValueError(f"{name} must match the number of chart points")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "lambda_", float(self.lambda_))
        object.__setattr__(self, "nsigmas", float(self.nsigmas))
        object.__setattr__(self, "violations", self._indices(self.violations))


@dataclass(frozen=True, slots=True, kw_only=True)
class CusumResult(_SequentialResult):
    """Two signed standardized cumulative sums and their 0-based signals."""

    chart_type: ClassVar[str] = "cusum"
    head_start: float
    decision_interval: float
    se_shift: float
    pos: Vector
    neg: Vector
    violations: Mapping[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        _SequentialResult.__post_init__(self)
        for name in ("head_start", "decision_interval", "se_shift"):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("pos", "neg"):
            values = _vector(getattr(self, name))
            # qcc 2.7's 2:n loop appended NA for one point; older saved exact
            # results also have that representation. Newly fitted exact paths
            # contain just the observation that was scored.
            legacy_singleton = (
                len(self.x) == 1 and len(values) == 2 and np.isnan(values[1])
            )
            if len(values) != len(self.x) and not legacy_singleton:
                raise ValueError(f"{name} length does not match the CUSUM series")
            object.__setattr__(self, name, values)
        indices = {
            key: self._indices(self.violations[key]) for key in ("lower", "upper")
        }
        object.__setattr__(self, "violations", _ResultMapping(indices))

    @property
    def ldb(self) -> float:
        return -self.decision_interval

    @property
    def udb(self) -> float:
        return self.decision_interval


@dataclass(frozen=True, slots=True, kw_only=True)
class ControlChartResult(_ImmutableSnapshot):
    """Calibration and monitoring in time order, with one LCL/UCL per point.

    Sequences are snapshotted as tuples. Raw rows retain NaN padding. Violations
    index the concatenated series from zero and preserve the rule's own order.
    R NA indices are represented by None. A varying np chart can have a vector
    of centers and standard deviations. For multicolumn individuals or attribute charts,
    sizes and labels describe input rows and statistics follow R column order.
    """

    chart_type: str
    data: Matrix
    statistics: Vector
    sizes: Sizes
    center: float | Vector
    std_dev: float | Vector
    lcl: Vector
    ucl: Vector
    nsigmas: float | None = 3.0
    confidence_level: float | None = None
    new_data: Matrix = ()
    new_statistics: Vector = ()
    new_sizes: Sizes = ()
    labels: tuple[str, ...] = ()
    new_labels: tuple[str, ...] = ()
    violations: Mapping[str, tuple[int | None, ...]] = field(default_factory=dict)
    mode: ConstantMode = "qcc"
    std_dev_method: str | None = None
    k: int | None = None
    run_length: int = 7
    limits_source: Literal["nsigmas", "confidence_level", "specified"] | None = None

    def __post_init__(self) -> None:
        _validate_mode(self.mode)
        for prefix in ("", "new_"):
            data = _matrix(getattr(self, prefix + "data"))
            stats = _vector(getattr(self, prefix + "statistics"))
            sizes = tuple(
                int(n) if isinstance(n, Integral) else float(n)
                for n in getattr(self, prefix + "sizes")
            )
            labels = tuple(map(str, getattr(self, prefix + "labels")))
            point_count = (
                sum(map(len, data))
                if self.chart_type in ("xbar.one", "p", "np", "c", "u", "g")
                else len(data)
            )
            if len(stats) != point_count or len(sizes) != len(data):
                raise ValueError(f"{prefix}data, statistics and sizes must align")
            if labels and len(labels) != len(data):
                raise ValueError(f"{prefix}labels must match the subgroup count")
            object.__setattr__(self, prefix + "data", data)
            object.__setattr__(self, prefix + "statistics", stats)
            object.__setattr__(self, prefix + "sizes", sizes)
            object.__setattr__(self, prefix + "labels", labels)

        if not self.statistics:
            raise ValueError("at least one calibration subgroup is required")
        n = len(self.statistics) + len(self.new_statistics)
        empty_range_limits = (
            self.chart_type == "R"
            and self.mode == "qcc"
            and not any(self.sizes + self.new_sizes)
            and len(self.lcl) == len(self.ucl) == 0
        )
        for name in ("lcl", "ucl"):
            values = _vector(getattr(self, name))
            if len(values) == 1:
                values *= n
            if len(values) != n and not empty_range_limits:
                raise ValueError(
                    f"{name} must have length one or the total point count"
                )
            object.__setattr__(self, name, values)
        for name in ("center", "std_dev"):
            value = getattr(self, name)
            value = float(value) if np.ndim(value) == 0 else _vector(value)
            if isinstance(value, tuple) and len(value) not in (
                1,
                len(self.statistics),
                len(self.data),
                n,
            ):
                raise ValueError(
                    f"{name} must align with the calibration or combined series"
                )
            object.__setattr__(self, name, value)
        for name in ("nsigmas", "confidence_level"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, float(value))

        object.__setattr__(
            self, "violations", self._checked_violations(self.violations)
        )

    def _checked_violations(self, violations: Mapping[str, tuple[int | None, ...]]):
        n = len(self.statistics) + len(self.new_statistics)
        indices = {
            rule: tuple(None if i is None else index(i) for i in points)
            for rule, points in violations.items()
        }
        if any(
            i is not None and not 0 <= i < n
            for points in indices.values()
            for i in points
        ):
            raise ValueError("violation index outside the combined series")
        return _ResultMapping(indices)

    def with_violations(self, violations: Mapping[str, tuple[int | None, ...]]) -> Self:
        """Attach rule results to a new snapshot, sharing the immutable observations."""
        result = copy(self)
        object.__setattr__(result, "violations", self._checked_violations(violations))
        return result


@dataclass(frozen=True, slots=True, kw_only=True)
class CapabilityResult(_ImmutableSnapshot):
    """Capability indices, uncertainty and the numerical series for plotting.

    Intervals use lowercase index names. Tail probabilities are fractions in
    lower/upper order. Histogram heights are densities at the supplied bins.
    """

    nobs: int
    center: float
    std_dev: float
    lsl: float | None
    usl: float | None
    target: float
    nsigmas: float
    confidence_level: float
    cp: float
    cpl: float
    cpu: float
    cpk: float
    cpm: float
    cpmk: float | None = None
    confidence_intervals: Mapping[str, tuple[float, float]]
    observed_tails: tuple[float, float]
    expected_tails: tuple[float, float]
    bin_edges: Vector
    bin_density: Vector
    curve_x: Vector
    curve_density: Vector
    has_target: bool = True

    @property
    def obs_below(self) -> float:
        return self.observed_tails[0]

    @property
    def obs_above(self) -> float:
        return self.observed_tails[1]

    @property
    def exp_below(self) -> float:
        return self.expected_tails[0]

    @property
    def exp_above(self) -> float:
        return self.expected_tails[1]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nobs", index(self.nobs))
        for name in (
            "center",
            "std_dev",
            "target",
            "nsigmas",
            "confidence_level",
            "lsl",
            "usl",
            "cp",
            "cpl",
            "cpu",
            "cpk",
            "cpm",
            "cpmk",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, float(value))
        intervals = {
            name: _vector(pair) for name, pair in self.confidence_intervals.items()
        }
        if any(len(pair) != 2 for pair in intervals.values()):
            raise ValueError("confidence intervals must be lower/upper pairs")
        object.__setattr__(self, "confidence_intervals", _ResultMapping(intervals))
        for name in (
            "observed_tails",
            "expected_tails",
            "bin_edges",
            "bin_density",
            "curve_x",
            "curve_density",
        ):
            object.__setattr__(self, name, _vector(getattr(self, name)))
        if len(self.observed_tails) != 2 or len(self.expected_tails) != 2:
            raise ValueError("tail probabilities must be lower/upper pairs")
        if len(self.bin_edges) != len(self.bin_density) + 1:
            raise ValueError("each histogram bin needs two adjacent edges")
        if len(self.curve_x) != len(self.curve_density):
            raise ValueError("curve coordinates and densities must align")
