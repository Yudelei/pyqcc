"""Plain-text reports for immutable numerical results."""

from math import isnan

from .dispersion import OverdispersionResult
from .ellipse import EllipseChartResult
from .helpers import LimitsResult, StatsResult
from .multivariate import MultivariateControlChartResult, T2LimitsResult, T2StatsResult
from .oc import OcCurvesResult
from .pareto import ParetoResult
from .results import (
    CapabilityResult,
    ControlChartResult,
    CusumResult,
    EwmaResult,
    StdDevResult,
)

type Result = (
    ControlChartResult
    | EwmaResult
    | CusumResult
    | CapabilityResult
    | StdDevResult
    | OverdispersionResult
    | StatsResult
    | LimitsResult
    | MultivariateControlChartResult
    | T2StatsResult
    | T2LimitsResult
    | EllipseChartResult
    | OcCurvesResult
    | ParetoResult
)


def _display(value, digits: int) -> str:
    if isinstance(value, tuple):
        if len(value) > 6:
            first = ", ".join(_display(v, digits) for v in value[:3])
            last = ", ".join(_display(v, digits) for v in value[-2:])
            return f"[{first}, ..., {last}] (n={len(value)})"
        return "[" + ", ".join(_display(v, digits) for v in value) + "]"
    if value is None or (isinstance(value, float) and isnan(value)):
        return "NA"
    if isinstance(value, float):
        return format(value, f".{digits}g")
    return str(value)


def _chart_fields(result: ControlChartResult | EwmaResult | CusumResult):
    fields = [
        ("Calibration points", len(result.statistics)),
        ("Calibration statistics", result.statistics),
        ("Calibration sizes", result.sizes),
        ("Monitoring points", len(result.new_statistics)),
    ]
    if result.new_statistics:
        fields.extend(
            (
                ("Monitoring statistics", result.new_statistics),
                ("Monitoring sizes", result.new_sizes),
            )
        )
    fields.extend(
        (
            ("Center", result.center),
            ("StdDev", result.std_dev),
            ("StdDev method", result.std_dev_method),
            ("Mode", result.mode),
        )
    )
    if isinstance(result, ControlChartResult):
        fields.extend(
            (
                ("Limits source", result.limits_source),
                ("Run length", result.run_length),
            )
        )
        if result.confidence_level is not None:
            fields.append(("Confidence level", result.confidence_level))
        if result.k is not None:
            fields.append(("Moving range span", result.k))
    if isinstance(result, EwmaResult):
        fields.extend((("Lambda", result.lambda_), ("EWMA", result.y)))
    if isinstance(result, CusumResult):
        fields.extend(
            (
                ("Decision interval", result.decision_interval),
                ("Head start", result.head_start),
                ("Shift (standard errors)", result.se_shift),
                ("Positive CUSUM", result.pos),
                ("Negative CUSUM", result.neg),
            )
        )
    else:
        if result.nsigmas is not None:
            fields.append(("Sigma multiplier", result.nsigmas))
        fields.extend((("LCL", result.lcl), ("UCL", result.ucl)))
    rules = (
        {"Violations": result.violations}
        if isinstance(result, EwmaResult)
        else result.violations
    )
    signalled = {i for indices in rules.values() for i in indices if i is not None}
    fields.append(("Signalled points", len(signalled)))
    for rule, indices in rules.items():
        fields.append((f"{rule} (0-based)", indices))
    return fields


def _capability_fields(result: CapabilityResult):
    fields = [
        ("Calibration observations", result.nobs),
        ("Center", result.center),
        ("StdDev", result.std_dev),
        ("LSL", result.lsl),
        ("USL", result.usl),
        ("Target", result.target if result.has_target else None),
        ("Sigma multiplier", result.nsigmas),
        ("Confidence level", result.confidence_level),
    ]
    for name in ("Cp", "Cpl", "Cpu", "Cpk", "Cpm"):
        key = name.lower()
        fields.append((name, getattr(result, key)))
        if key in result.confidence_intervals:
            fields.append((name + " CI", result.confidence_intervals[key]))
    if result.cpmk is not None:
        fields.append(("Cpmk", result.cpmk))
    fields.extend(
        (
            ("Observed fractions [below, above]", result.observed_tails),
            ("Expected fractions [below, above]", result.expected_tails),
        )
    )
    return fields


def format_summary(result: Result, *, digits: int = 6) -> str:
    """Format saved result fields with 1–17 significant digits, without printing.

    Long vectors show their first three and last two elements and total length.
    Violation indices follow the combined calibration/monitoring sequence.
    """
    if type(digits) is not int or not 1 <= digits <= 17:
        raise ValueError("digits must be an integer from 1 to 17")
    match result:
        case ControlChartResult() | EwmaResult() | CusumResult():
            title = f"{result.chart_type} control chart"
            fields = _chart_fields(result)
        case CapabilityResult():
            title, fields = "Process capability", _capability_fields(result)
        case MultivariateControlChartResult():
            title = f"{result.chart_type} Hotelling control chart"
            fields = [
                ("Variables", result.variable_names),
                ("Calibration groups", result.ngroups),
                ("Group size", result.sizes[0])
                if len(set(result.sizes)) == 1
                else ("Calibration sizes", result.sizes),
                ("Calibration T²", result.statistics),
                ("Monitoring groups", len(result.new_statistics)),
                ("Monitoring T²", result.new_statistics),
                ("Center", result.center),
                ("Covariance", result.cov),
                ("Confidence level", result.confidence_level),
                ("Parameter mode", result.parameter_mode),
                ("Control limits", result.limits),
                ("Prediction limits", result.pred_limits),
            ]
            if result.new_sizes:
                fields.append(("Monitoring sizes", result.new_sizes))
            fields.extend(
                (f"{name} (0-based)", indices)
                for name, indices in result.violations.items()
            )
        case T2StatsResult():
            title = "Hotelling T² statistics"
            fields = [
                ("T²", result.statistics),
                ("Means", result.means),
                ("Center", result.center),
                ("Covariance", result.cov),
            ]
        case T2LimitsResult():
            title = "Hotelling T² limits"
            fields = [
                ("Control limits", result.control),
                ("Prediction limits", result.prediction),
            ]
        case EllipseChartResult():
            title = "Bivariate control ellipse"
            fields = [
                ("Variables", result.variable_names),
                ("Center", result.center),
                ("T² contour level", result.contour_level),
                ("Marginal confidence level", result.marginal_confidence_level),
                ("X marginal limits", result.x_limits),
                ("Y marginal limits", result.y_limits),
                ("Displayed points", len(result.points)),
                ("Violations (0-based)", result.violations),
            ]
            if result.monitoring_t2_grid and not result.within_phase_sizes_vary:
                fields.append(("Control ellipses", ("Calibration", "Monitoring")))
            if result.contour_sizes:
                fields.append(("Contour sample sizes", result.contour_sizes))
        case OcCurvesResult():
            title = f"{result.chart_type} operating characteristic"
            fields = [
                ("Sample sizes", result.n),
                (result.xlabel, result.grid),
                ("Type II error probabilities (grid × n)", result.beta),
            ]
        case ParetoResult():
            # Preserve row alignment, including duplicate labels and stable ties.
            header = "Category\tFrequency\tCumulative frequency\tPercentage\tCumulative percentage"
            rows = zip(
                result.categories,
                result.frequencies,
                result.cumulative_frequencies,
                result.percentages,
                result.cumulative_percentages,
                strict=True,
            )
            return "\n".join(
                [
                    "Pareto analysis",
                    header,
                    *(
                        "\t".join(_display(value, digits) for value in row)
                        for row in rows
                    ),
                ]
            )
        case StdDevResult():
            title = "Within-process standard deviation"
            fields = [
                ("Chart", result.chart_type),
                ("Method", result.method),
                ("StdDev", result.std_dev),
                ("Mode", result.mode),
            ]
        case StatsResult():
            title = "Subgroup statistics"
            fields = [("Statistics", result.statistics), ("Center", result.center)]
        case LimitsResult():
            title = "Control limits"
            fields = [("LCL", result.lcl), ("UCL", result.ucl)]
        case OverdispersionResult():
            title = f"{result.distribution} overdispersion test"
            fields = [
                ("Observations", result.n),
                ("Degrees of freedom", result.df),
                ("Observed variance", result.observed_variance),
                ("Theoretical variance", result.theoretical_variance),
                ("Variance ratio", result.variance_ratio),
                ("Statistic", result.statistic),
                ("P-value", result.p_value),
            ]
        case _:
            raise TypeError("format_summary requires a pyqcc result")
    return "\n".join([title, *(f"{k} = {_display(v, digits)}" for k, v in fields)])
