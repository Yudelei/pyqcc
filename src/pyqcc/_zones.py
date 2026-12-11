"""Pointwise center lines and one-sigma widths for Shewhart zone rules."""

import numpy as np
from numpy.typing import NDArray

from .constants import _s_spread, d3
from .results import ControlChartResult


def rule_series(
    result: ControlChartResult,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return observations, centers and statistic SDs on the combined time axis.

    The widths represent one untruncated standard deviation of the plotted
    statistic. Attribute charts derive dispersion from their center and exposure.
    """
    values = np.asarray(result.statistics + result.new_statistics, dtype=float)
    center = np.resize(result.center, len(values))
    kind = result.chart_type
    # Each matrix is flattened in column-major order within its own phase.
    sizes = np.concatenate(
        (
            np.resize(result.sizes, len(result.statistics)),
            np.resize(result.new_sizes, len(result.new_statistics)),
        )
    )
    sizes = np.where(np.isfinite(sizes) & (sizes > 0), sizes, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if kind in ("xbar", "xbar.one", "R", "S"):
            sigma = np.resize(result.std_dev, len(values))
            if kind == "xbar":
                sigma /= np.sqrt(sizes)
            elif kind in ("R", "S"):
                distinct, rows = np.unique(sizes, return_inverse=True)
                spread = d3 if kind == "R" else _s_spread
                factors = [
                    spread(int(n), result.mode) if np.isfinite(n) and n >= 2 else np.nan
                    for n in distinct
                ]
                sigma *= np.asarray(factors)[rows]
        elif kind == "np":
            # Each saved expected count determines p for that point's own n.
            # Appending a monitoring exposure must preserve past zone widths.
            sigma = np.sqrt(center * (1 - center / sizes))
        elif kind == "p":
            sigma = np.sqrt(center * (1 - center) / sizes)
        elif kind == "c":
            sigma = np.sqrt(center)
        elif kind == "u":
            sigma = np.sqrt(center / sizes)
        elif kind == "g":
            probability = 1 / center
            sigma = np.sqrt(1 - probability) / probability
        else:
            raise ValueError(f"unsupported chart type for Nelson rules: {kind!r}")
    return values, center, np.where(np.isfinite(sigma) & (sigma >= 0), sigma, np.nan)
