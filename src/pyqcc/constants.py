"""Three-sigma Shewhart factors for independent standard normal observations.

The default mode uses the range tables distributed in CRAN qcc 2.7. A
positive group size outside a table returns NaN, the counterpart of R's NA.
The exact mode integrates the normal order statistics at the requested size.
"""

from functools import lru_cache
from math import exp, expm1, log, nan, sqrt
from numbers import Integral
from typing import Literal

import numpy as np
from scipy.special import exprel, gamma, gammaln, log_ndtr, ndtri_exp, roots_hermitenorm

from ._mathlib import extended_exp, half_integer_lgamma

type ConstantMode = Literal["qcc", "exact"]

# qcc.options("exp.R.unscaled") and qcc.options("se.R.unscaled"), starting at n=2.
# fmt: off
_QCC_D2 = (
    1.128, 1.693, 2.059, 2.326, 2.534, 2.704, 2.847, 2.970,
    3.078, 3.173, 3.258, 3.336, 3.407, 3.472, 3.532, 3.588,
    3.640, 3.689, 3.735, 3.778, 3.819, 3.858, 3.895, 3.931,
)
_QCC_D3 = (
    0.8525033, 0.8883697, 0.8798108, 0.8640855, 0.8480442, 0.8332108,
    0.8198378, 0.8078413, 0.7970584, 0.7873230, 0.7784873, 0.7704257,
    0.7630330, 0.7562217, 0.7499188, 0.7440627, 0.7386021, 0.7334929,
    0.7286980, 0.7241851, 0.7199267, 0.7158987, 0.7120802, 0.7084528,
    0.7050004, 0.7017086, 0.6985648, 0.6955576, 0.6926770, 0.6899137,
    0.6872596, 0.6847074, 0.6822502, 0.6798821, 0.6775973, 0.6753910,
    0.6732584, 0.6711952, 0.6691976, 0.6672619, 0.6653848, 0.6635632,
    0.6617943, 0.6600754, 0.6584041, 0.6567780, 0.6551950, 0.6536532,
    0.6521506,
)
# fmt: on

# qcc(), cusum() and ewma() select RMSDF above this calibration subgroup size.
QCC_XBAR_RANGE_MAX_SIZE = 25
QCC_R_SIGMA_MAX_SIZE = len(_QCC_D3) + 1


def _validate_mode(mode: ConstantMode) -> None:
    if mode not in ("qcc", "exact"):
        raise ValueError("mode must be 'qcc' or 'exact'")


def _group_size(n: int, mode: ConstantMode) -> int:
    _validate_mode(mode)
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 2:
        raise ValueError("group size n must be an integer of at least 2")
    return int(n)


# U = Phi(Z) is uniform when Z is normal. These Gauss-Hermite nodes integrate
# expectations over Z; the weights sum to one.
_nodes, _weights = roots_hermitenorm(128)
_weights /= np.sqrt(2 * np.pi)
_log_exp_nodes = np.log(-log_ndtr(_nodes))


def _log_uniform_power(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return log(P) and log(1-P) at the nodes for P = U**(1/n)."""
    log_t = _log_exp_nodes - log(n)
    t = np.exp(log_t)
    # P = exp(-t). For small t, 1-P = t*exprel(-t) even when t underflows.
    log_tail = log_t + np.log(exprel(-t))
    np.log1p(-np.exp(-t), out=log_tail, where=t > 1)
    return -t, log_tail


@lru_cache(maxsize=128)
def _mean_range(n: int) -> float:
    _, log_tail = _log_uniform_power(n)
    # By symmetry E[R] = 2 E[max]. The CDF at the maximum is U**(1/n).
    return float(-2 * (_weights @ ndtri_exp(log_tail)))


@lru_cache(maxsize=128)
def _sd_range(n: int) -> float:
    log_max_cdf, log_max_tail = _log_uniform_power(n)
    _, log_cond_min = _log_uniform_power(n - 1)
    # Given uniform maximum P, the other n-1 uniforms are independent on
    # (0,P). Their minimum has law P * (1 - V**(1/(n-1))) for independent V.
    maximum = -ndtri_exp(log_max_tail)
    minimum = ndtri_exp(log_max_cdf[:, None] + log_cond_min)
    centered_range = maximum[:, None] - minimum - _mean_range(n)
    return sqrt(_weights @ (centered_range**2) @ _weights)


def d2(n: int, mode: ConstantMode = "qcc") -> float:
    """Expected range of n independent standard normals (qcc table at n=2..25)."""
    n = _group_size(n, mode)
    if mode == "exact":
        return _mean_range(n)
    return _QCC_D2[n - 2] if n - 2 < len(_QCC_D2) else nan


def d3(n: int, mode: ConstantMode = "qcc") -> float:
    """Range standard deviation (qcc table at n=2..50)."""
    n = _group_size(n, mode)
    if mode == "exact":
        return _sd_range(n)
    return _QCC_D3[n - 2] if n - 2 < len(_QCC_D3) else nan


def _exact_log_c4(n: int) -> float:
    df = n - 1
    if df < 256:
        return log(gamma(n / 2) / gamma(df / 2) / sqrt(df / 2))
    # Log gamma-ratio expansion. The first omitted term, 17/(112*df**7),
    # is below 3e-18 here. Keeping log(c4) also preserves the variance of S.
    inv = 1 / df
    return inv * (-1 / 4 + inv**2 * (1 / 24 - inv**2 / 20))


def c4(n: int, mode: ConstantMode = "qcc") -> float:
    """Expected sample standard deviation for a standard normal subgroup."""
    n = _group_size(n, mode)
    if mode == "exact":
        return exp(_exact_log_c4(n))
    # Preserve the expression evaluated by qcc:::.qcc.c4, including roundoff.
    if n > 2 * 2.5327372760800758e305:  # R's lgamma overflows at n/2.
        return nan
    size = float(n)
    difference = half_integer_lgamma(size / 2) - half_integer_lgamma((size - 1) / 2)
    return sqrt(2 / (size - 1)) * extended_exp(difference)


def A2(n: int, mode: ConstantMode = "qcc") -> float:
    """Three-sigma xbar multiplier for the average subgroup range."""
    scale = d2(n, mode)
    return 3 * exp(-0.5 * log(n)) / scale


def A3(n: int, mode: ConstantMode = "qcc") -> float:
    """Three-sigma xbar multiplier for the average subgroup standard deviation."""
    scale = c4(n, mode)
    return 3 * exp(-0.5 * log(n)) / scale


def _s_relative_sd(n: int, mode: ConstantMode) -> float:
    if mode == "exact":
        return sqrt(expm1(-2 * _exact_log_c4(_group_size(n, mode))))
    scale = c4(n, mode)
    return float(np.sqrt(1 - scale**2) / scale)


def _s_spread(n: float, mode: ConstantMode) -> float:
    """SD of a subgroup sample standard deviation, in units of process sigma."""
    if not np.isfinite(n) or n <= 1:
        return nan
    if not float(n).is_integer():
        # Direct limits.S evaluates the gamma ratio at the real-valued size.
        correction = sqrt(2 / (n - 1)) * exp(gammaln(n / 2) - gammaln((n - 1) / 2))
        return float(np.sqrt(1 - correction**2))
    n = int(n)
    correction = c4(n, mode)
    if mode == "exact":
        # Avoid loss of the variance when the rounded gamma ratio equals one.
        return correction * _s_relative_sd(n, mode)
    return float(np.sqrt(1 - correction**2))


def B3(n: int, mode: ConstantMode = "qcc") -> float:
    """Lower three-sigma S-chart multiplier."""
    return max(1 - 3 * _s_relative_sd(n, mode), 0.0)


def B4(n: int, mode: ConstantMode = "qcc") -> float:
    """Upper three-sigma S-chart multiplier."""
    return 1 + 3 * _s_relative_sd(n, mode)


def D3(n: int, mode: ConstantMode = "qcc") -> float:
    """Lower three-sigma R-chart multiplier."""
    return max(1 - 3 * d3(n, mode) / d2(n, mode), 0.0)


def D4(n: int, mode: ConstantMode = "qcc") -> float:
    """Upper three-sigma R-chart multiplier."""
    return 1 + 3 * d3(n, mode) / d2(n, mode)
