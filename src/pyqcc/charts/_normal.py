# SPDX-License-Identifier: GPL-2.0-or-later
# Small-probability refinement adapted from R Mathlib qnorm.c (R 4.6).
# Copyright (C) 1998 Ross Ihaka, 2000–2023 The R Core Team.
# Python adaptation for pyqcc 0.6.3, 2026-12-11.
# See GPL-2.txt alongside this module.
"""Normal quantiles for R-compatible probability limits.

Source: https://svn.r-project.org/R/branches/R-4-6-branch/src/nmath/qnorm.c
"""

from math import inf, log, log1p, nan, pi, sqrt
from statistics import NormalDist
from sys import float_info

_STANDARD_NORMAL = NormalDist()


def qcc_normal_quantile(p: float) -> float:
    """Use AS 241 and R's extreme lower-tail refinement for binary64 inputs."""
    if p == 0:
        return -inf
    if p == 1:
        return inf
    if not 0 < p < 1:
        return nan

    # CPython 3.13 and R both use Wichura's AS 241 here. Platform log
    # rounding can change the final binary64 quantile in the tails.
    if p >= float_info.min or sqrt(-log(p)) <= 27:
        return _STANDARD_NORMAL.inv_cdf(p)

    # Only tiny subnormal lower-tail probabilities reach this R refinement.
    s2 = -2 * log(p)
    x2 = s2 - log(2 * pi * s2)
    x2 = s2 - log(2 * pi * x2) - 2 / (2 + x2)

    def refine(x2: float, term: float) -> float:
        return s2 - log(2 * pi * x2) + 2 * log1p(-(1 - term) / (2 + x2))

    x2 = refine(x2, 1 / (4 + x2))
    x2 = refine(x2, (1 - 5 / (6 + x2)) / (4 + x2))
    x2 = refine(x2, (1 - (5 - 9 / (8 + x2)) / (6 + x2)) / (4 + x2))
    return -sqrt(x2)
