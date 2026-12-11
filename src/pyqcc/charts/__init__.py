"""Univariate Shewhart, EWMA and CUSUM charts."""

from typing import Literal

from numpy.typing import ArrayLike

from ..results import ControlChartResult
from .advanced import cusum, ewma
from .attributes import c, g, np, p, u
from .measurement import R, S, xbar, xbar_one

__all__ = [
    "R",
    "S",
    "c",
    "cusum",
    "ewma",
    "g",
    "np",
    "p",
    "qcc",
    "u",
    "xbar",
    "xbar_one",
]

_BUILTINS = {
    "xbar": xbar,
    "R": R,
    "S": S,
    "xbar.one": xbar_one,
    "xbar_one": xbar_one,
    "p": p,
    "np": np,
    "c": c,
    "u": u,
    "g": g,
}


def qcc(
    data: ArrayLike,
    type: Literal[
        "xbar", "R", "S", "xbar.one", "xbar_one", "p", "np", "c", "u", "g"
    ] = "xbar",
    **options,
) -> ControlChartResult:
    """Fit a built-in Shewhart chart using its named entry point's options."""
    if type not in _BUILTINS:
        raise ValueError(f"unknown Shewhart chart type {type!r}")
    return _BUILTINS[type](data, **options)
