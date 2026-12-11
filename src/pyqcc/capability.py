# SPDX-License-Identifier: GPL-2.0-or-later
# Python adaptation of the R pretty/histogram conventions for pyqcc 0.6.3, 2026-12-11.
# pretty.c: Copyright 1995–2025 The R Core Team. hist.R: Copyright 1995–2026 The R Core Team.
"""Normal process capability and its sampling intervals, as in qcc 2.7."""

from collections.abc import Sequence
from math import ceil, floor, log10
from warnings import warn

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from ._data import as_float_array
from .results import CapabilityResult, ControlChartResult


def _scott_histogram(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R hist(x, breaks="scott") uses pretty boundaries and right-closed bins.

    The interval selection follows R's pretty.c, with hist.default's min.n=1
    and default biases. R Core Team, GPL-2.0-or-later (charts/GPL-2.txt).
    """
    lo, hi = float(x.min()), float(x.max())
    span = hi - lo
    width = 3.5 * x.std(ddof=1) * len(x) ** (-1 / 3)
    divisions = min(1_000_000, max(1, ceil(span / width))) if width > 0 else 1
    scale = max(abs(lo), abs(hi))
    if span == 0 or span < scale * (1.4 * divisions * np.finfo(float).eps) * 3:
        cell = 0.75 * ((9 + scale / 10) if scale > 10 else (scale or 1))
    else:
        cell = span / divisions
    cell = max(cell, np.finfo(float).tiny * 2**-20)
    base = 10.0 ** floor(log10(cell))
    unit = base
    for multiple, bias in ((2, 1.5), (5, 2.75), (10, 1.5)):
        candidate = multiple * base
        if candidate - cell >= bias * (cell - unit):
            break
        unit = candidate

    first = floor(lo / unit + 1e-10)
    last = ceil(hi / unit - 1e-10)
    # R_pretty rechecks the rounded integer multiples against the endpoints
    # before computing the number of bins. Clipping alone loses an entire bin.
    while first * unit > lo + 1e-10 * unit:
        first -= 1
    while last * unit < hi - 1e-10 * unit:
        last += 1
    if first == last:
        if (lo == 0 and hi != 0) or (first < 0 and hi != 0):
            last += 1
        else:
            first -= 1
    edges = np.linspace(min(lo, first * unit), max(hi, last * unit), last - first + 1)
    edges[np.abs(edges) < 1e-14 * (edges[-1] - edges[0]) / (len(edges) - 1)] = 0
    widths = np.diff(edges)
    # Base R shifts internal edges by a small amount before assigning ties.
    if len(edges) > 5:
        fuzz = np.median(widths)
    else:
        fuzz = span if len(edges) <= 3 else widths.min()
    bins = np.searchsorted(edges[1:-1] + 1e-7 * fuzz, x, side="left")
    return edges, np.bincount(bins, minlength=len(widths)) / (len(x) * widths)


def _spec_limits(spec_limits: Sequence[float | None]) -> tuple[float, float]:
    limits = as_float_array(spec_limits)
    if limits.ndim != 1 or not len(limits):
        raise ValueError("provide lower and/or upper specification limits")
    lower = float(limits[0])
    upper = float(limits[1]) if len(limits) > 1 else np.nan
    if not (np.isfinite(lower) or np.isfinite(upper)):
        raise ValueError("at least one specification limit must be finite")
    return (
        lower if np.isfinite(lower) else np.nan,
        upper if np.isfinite(upper) else np.nan,
    )


def process_capability(
    result: ControlChartResult,
    spec_limits: Sequence[float | None],
    *,
    target: float | None = None,
    std_dev: float | None = None,
    nsigmas: float | None = None,
    confidence_level: float = 0.95,
    include_cpmk: bool = False,
) -> CapabilityResult:
    """Analyze the calibration observations of an Xbar or individuals chart.

    A missing specification side is represented by None. Its tail fractions
    and any unavailable qcc indices are NaN. Expected fractions below 0.0001
    are reported as zero by qcc. include_cpmk also returns the distance to
    the nearer limit divided by nsigmas * sqrt(sigma² + (center-target)²).
    """
    if not isinstance(result, ControlChartResult):
        raise TypeError("result must be a ControlChartResult")
    if result.chart_type not in ("xbar", "xbar.one"):
        raise ValueError("capability requires an xbar or xbar.one chart")
    if not 0 <= confidence_level <= 1:
        raise ValueError("confidence_level must be between 0 and 1")
    k = result.nsigmas if nsigmas is None else float(nsigmas)
    if k is None or not np.isfinite(k):
        raise ValueError("provide nsigmas for a chart without a sigma multiplier")
    sigma = np.float64(result.std_dev if std_dev is None else std_dev)
    center = float(result.center)
    if not np.isfinite(sigma) or sigma < 0 or not np.isfinite(center):
        raise ValueError(
            "capability requires a finite center and a finite nonnegative std_dev"
        )
    lower, upper = _spec_limits(spec_limits)
    has_target = target is not None or (np.isfinite(lower) and np.isfinite(upper))
    target = float(np.nanmean([lower, upper]) if target is None else target)
    if not np.isfinite(target):
        raise ValueError("target must be finite")
    if target < lower or target > upper:
        warn("target is outside the specification limits", UserWarning, stacklevel=2)

    x = np.asarray(result.data).ravel(order="F")
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2 or not np.all(np.isfinite(x)):
        raise ValueError("at least two finite calibration observations are required")
    left = (1 - confidence_level) / 2
    probs = [left, 1 - left]
    obs = (
        np.mean(x < lower) if np.isfinite(lower) else np.nan,
        np.mean(x > upper) if np.isfinite(upper) else np.nan,
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        low_z, high_z = (lower - center) / sigma, (upper - center) / sigma
        expected = np.array([ndtr(low_z), 1 - ndtr(high_z)])
        if np.any(np.isnan(expected) & np.isfinite([lower, upper])):
            raise ValueError(
                "a specification limit equals the center with zero std_dev"
            )
        expected[expected * 100 < 0.01] = 0
        cp = (upper - lower) / (2 * k * sigma)
        cpl, cpu = (center - lower) / (k * sigma), (upper - center) / (k * sigma)
        cpk = np.minimum(cpl, cpu)
        bias_sq = ((center - target) / sigma) ** 2
        penalty = np.sqrt(1 + bias_sq)
        cpm = cp / penalty
        cpmk = None
        if include_cpmk:
            distance = np.minimum(center - lower, upper - center)
            cpmk = distance / (k * np.hypot(sigma, center - target))
        df = n * (1 + bias_sq) / (1 + 2 * bias_sq)
        intervals = {
            "cp": cp * np.sqrt(chi2.ppf(probs, n - 1) / (n - 1)),
            "cpm": cpm * np.sqrt(chi2.ppf(probs, df) / df),
        }
        for name, index in (("cpl", cpl), ("cpu", cpu), ("cpk", cpk)):
            # qcc uses 9 here for every nsigmas setting, and different normal
            # quantiles for one-sided indices and the two-sided Cpk.
            z = ndtri(1 - left if name == "cpk" else confidence_level)
            error = z * np.sqrt(1 / (9 * n * index**2) + 1 / (2 * (n - 1)))
            intervals[name] = index * (1 + np.array([-error, error]))

    edges, density = _scott_histogram(x)
    bounds = [x.min(), x.max(), target, lower, upper]
    lo, hi = np.nanmin(bounds), np.nanmax(bounds)
    pad = 0.1 * (hi - lo)
    curve_x = np.linspace(lo - pad, hi + pad, 250)
    if sigma == 0:
        curve_density = np.zeros_like(curve_x)
        if np.any(curve_x == center):
            raise ValueError(
                "fitted density is infinite at the center with zero std_dev"
            )
    else:
        with np.errstate(over="ignore", under="ignore"):
            curve_density = np.exp(-0.5 * ((curve_x - center) / sigma) ** 2) / (
                np.sqrt(2 * np.pi) * sigma
            )
    return CapabilityResult(
        nobs=n,
        center=center,
        std_dev=sigma,
        lsl=None if np.isnan(lower) else lower,
        usl=None if np.isnan(upper) else upper,
        target=target,
        has_target=bool(has_target),
        nsigmas=k,
        confidence_level=confidence_level,
        cp=cp,
        cpl=cpl,
        cpu=cpu,
        cpk=cpk,
        cpm=cpm,
        cpmk=cpmk,
        confidence_intervals=intervals,
        observed_tails=obs,
        expected_tails=expected,
        bin_edges=edges,
        bin_density=density,
        curve_x=curve_x,
        curve_density=curve_density,
    )
