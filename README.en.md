# pyqcc

[简体中文](README.md) · English

pyqcc brings statistical process control (SPC) workflows from R’s `qcc` 2.7 to Python 3.13. Fit a baseline to historical subgroups, then monitor later batches with `newdata`. The immutable result stores the control limits for each subgroup and the positions of rule signals. A monitoring service can read those values directly, and a plotting function can draw the same result with Matplotlib.

Alongside the nine univariate Shewhart charts, use EWMA or CUSUM for small shifts and Hotelling’s T² and control ellipses for correlated variables. The library also provides within-subgroup standard deviation estimates, process capability indices, overdispersion tests, operating characteristic (OC) curves and Pareto charts.

From a source checkout, run `uv sync --locked` to install the core library or `uv sync --locked --extra plot` to include plotting. R is needed only to regenerate the reference data. [Fit your first chart](#fit-a-chart-and-monitor-new-data)

pyqcc is licensed under the GNU General Public License, version 2 or later (`GPL-2.0-or-later`). Its statistical reference is Luca Scrucca’s qcc 2.7. Some numerical and graphics routines are adapted from R. [License](LICENSE) · [Upstream credits and data sources](THIRD_PARTY_NOTICES.md)

## When to choose pyqcc

- **Migrate an existing control plan.** Refit the chart to the same historical subgroups and compare each subgroup’s limits, the first signal and the order of subsequent signals. The supplied reference cases include both inputs and expected results. [Reference data and verification](#generating-and-verifying-reference-data)
- **Monitor batches with different sample sizes.** Pass monitoring subgroups to a mean chart with `newdata`. The chart uses the calibration center and within-subgroup σ and computes limits for the size of each new subgroup. [Fitting and monitoring example](#fit-a-chart-and-monitor-new-data)
- **Identify the observation that triggers an alarm.** With `rules="nelson"`, the result gives signal indices by rule. For example, with center 0 and σ = 1, the sequence `[2.5, 2.5, 0]` satisfies rule 5 when the third observation arrives. Its `violations["nelson_5"]` entry is `(2,)`. [Nelson’s eight rules](#nelsons-eight-rules)
- **Report process capability against specification limits.** Pass a fitted mean or individuals chart and the specification limits to `process_capability`. It uses the calibration chart’s within-subgroup σ to calculate Cpk and reports its confidence interval along with the observed and expected proportions outside specification. [Process capability](#process-capability)

## Generate an SPC report with pyqcc-spc

The source repository includes the `pyqcc-spc` agent skill. It checks the data and subgroup assignments, fits charts with pyqcc, and traces each signal to its original lot. In a Codex chat opened in this repository, try “Use `$pyqcc-spc` to analyze this shaft-diameter CSV. List the lots that triggered a signal in calibration and monitoring, and write the report in English.” Charts, reports and summaries use the language you request or, by default, the language of the conversation. JSON field names and original lot IDs are preserved. [Skill guide](.agents/skills/pyqcc-spc/SKILL.md)

From the repository root, generate an English Xbar–R report using the included synthetic shaft measurements.

```shell
uv run --locked --extra plot python .agents/skills/pyqcc-spc/examples/demo_end_to_end.py --lang en --output-dir outputs/spc-en
```

Open `outputs/spc-en/report.md` for the mean and range charts, capability analysis and signal log by lot. The same directory contains the text summary (`summary.txt`), signal table (`violations.md`) and numerical snapshot (`snapshot.json`). For a Simplified Chinese edition, use `--lang zh-CN --output-dir outputs/spc-zh-CN`.

## Coverage of qcc 2.7

The R package exports 67 functions, including 14 S3 methods. The test suite compares numerical results against reference cases, checks Matplotlib artists with the Agg backend, and verifies the fields and formatting of text summaries.

| R exports | Count | Python API and coverage in pyqcc 0.6.3 |
|---|---:|---|
| `qcc` | 1 | `qcc` and nine named chart functions cover all built-in chart types. The dispatcher supports these types only. |
| `qcc.groups` | 1 | `qcc_groups` converts long-format observations into a subgroup matrix. Values must be convertible to floats. |
| `stats.*`, `sd.*`, `limits.*` for the nine univariate charts | 27 | The 27 public helpers preserve the output lengths and scalar handling of the corresponding R functions. |
| `beyond.limits`, `violating.runs`, `shewhart.rules` | 3 | `pyqcc.rules.beyond_limits`, `violating_runs` and `evaluate_rules` read limits from the fitted result. Set custom limits when fitting the chart. |
| `qcc.overdispersion.test`, `process.capability` | 2 | `overdispersion_test` and `process_capability`. The capability histogram uses Scott’s binning rule and has no custom `breaks` argument. |
| `ewma`, `cusum` | 2 | `ewma` and `cusum` accept a fixed σ or an estimation method and carry the calculation from calibration into monitoring. |
| `ewmaSmooth` | 1 | `ewma` implements the smoothing recurrence internally. The separate R interface for sorting arbitrary x-coordinates and setting `start` has no Python equivalent. |
| `mqcc`, `stats.T2`, `stats.T2.single`, `limits.T2`, `limits.T2.single`, `ellipseChart` | 6 | `mqcc`, `stats_t2`, `stats_t2_single`, `limits_t2`, `limits_t2_single` and `ellipse_chart` support both phases, monitoring data and bivariate contours. |
| `oc.curves` and `oc.curves.{xbar,R,S,p,c}` | 6 | `oc_curves` selects the method from the fitted chart. The `p`/`np` pair uses the binomial model and `c`/`u` uses the Poisson model. `plot_oc_curves` plots the result. |
| `pareto.chart` | 1 | `pareto_analysis` returns the sorted frequency table, including percentages. |
| `plot.qcc`, `plot.ewma.qcc`, `plot.cusum.qcc`, `plot.mqcc`, `plot.pareto.chart` | 5 | `plot_control_chart`, `plot_ewma`, `plot_cusum`, `plot_mqcc` and `plot_pareto` accept an existing Matplotlib `ax`. The multivariate chart and ellipse also support a monitoring-only view. |
| Five `print.*` and four `summary.*` methods for `qcc`, `ewma.qcc`, `cusum.qcc`, `mqcc` and Pareto output | 9 | `format_summary` returns plain text. Pareto rows contain all five columns. R console layout and interactive point identification are specific to R. |
| `qcc.options`, `blues.colors`, `cause.and.effect` | 3 | See [Intentional differences](#intentional-differences). |

## Fit a chart and monitor new data

Group the diameter measurements by lot, fit an X̄ chart to lots A and B, and check lot C against the fitted process.

```python
import pandas as pd
from pyqcc import qcc_groups, xbar

observations = pd.DataFrame(
    {"lot": ["A", "B", "A", "B", "A"], "diameter": [10.0, 10.1, 10.2, 10.0, 9.9]}
)
trial = qcc_groups(observations["diameter"], observations["lot"])
chart = xbar(trial, newdata=[[10.6, 10.7]], newlabels=["C"], run_length=7)
print(chart.std_dev_method, chart.sizes, chart.new_sizes)
print(chart.ucl, chart.violations["beyond_limits"])
```

The measurement charts (`xbar`, `R`, `S`, `xbar_one`) accept 2D arrays with one subgroup per row, ragged sequences and pandas inputs. Subgroup sizes count observations after excluding `NaN` and masked elements of NumPy `MaskedArray` inputs. You can supply `sizes` and `newsizes` explicitly. A scalar applies to every row in its phase. On an `R` or `S` chart, single-column input supplies subgroup ranges or standard deviations. You can pass known subgroup sizes and σ with these summaries. Individuals charts usually take a 1D sequence. With multiple columns, they flatten observations in R’s column-major order and retain the original rows and sizes in the result.

`qcc_groups(values, sample)` returns a DataFrame. It sorts the group keys and preserves observation order within each group. A pandas Categorical supplies its own category order, including unused categories. Missing group keys are skipped. Missing measurements retain their positions. When every group has at most one observation, R’s matrix simplification produces a single row with the group names as columns. Numeric grouping requires at least one observation with a group key.

| Parameter | Effect |
|---|---|
| `newdata` | Monitoring uses the calibration center and σ. Each monitoring subgroup gets limits for its own size. A subgroup larger than 25 in monitoring alone leaves the calibration estimator in effect. |
| `center`, `std_dev` | Supply a center, a numerical σ or the name of an estimator. `std_dev_method` records the method used, or `specified` for a supplied σ. |
| `nsigmas`, `confidence_level` | The default is 3σ. When both arguments are given, `confidence_level` takes precedence. Following R, a value ≥ 1 is a σ multiplier and a value between 0 and 1 is a central probability. The result records the effective argument in its corresponding field. |
| `limits` | Override model limits with a single `[LCL, UCL]` pair or one pair per point. `limits_source` is `specified`, `nsigmas` or `confidence_level`. |
| `k` | Moving-range window for `xbar_one`, default 2. It uses overlapping windows in calibration. The result records `k` for the `MR` method. For nondefault windows, the reference tests call `sd.xbar.one(k=...)` first and pass the resulting σ to the R chart, because the qcc 2.7 chart interface does not forward `k`. |
| `labels`, `newlabels` | Explicit labels take precedence over pandas indices. Plain arrays use R-style consecutive numbers for display. Violation indices start at zero. |

`R` and `S` charts clip lower sigma limits at zero. Probability limits use quantiles of the normal range and chi-squared distribution, respectively. They depend on the fitted σ and are unaffected by shifts to a custom center. In compatibility mode the range quantile follows R Mathlib’s integration and stopping criteria, including `NaN` for some lower-tail probabilities. Exact mode uses SciPy quantiles. [Range quantile implementation and license](src/pyqcc/charts/_tukey.py)

**Floating-point precision at a limit.** On an individuals chart with `center=0`, `std_dev=1` and `confidence_level=0.903350830078125`, rounding in Windows R’s x87 logarithm and Python’s math library can shift the upper limit by one unit in the last place (ULP), about `2.22e-16`. An observation copied from the R limit can therefore be classified differently. Across five nonstandard confidence levels in the fixtures, the observed differences were 1–4 ULPs. Tests compare the limits within the fixed numerical tolerance, check exact agreement on indices for points `1e-12` inside and outside the R limits, and verify that a point exactly on Python’s own limit raises no signal. The rule uses strict comparisons.

### Signal rules

`beyond_limits` reports points strictly outside a control limit. `violating_runs` starts reporting when a run on one side reaches `run_length`. A point on the center line breaks the run. A run can span calibration and monitoring. Both rules return global zero-based indices, listing the upper side first. A missing R index is represented by `None`. Set `run_length=0` to disable the run rule or `rules={}` to disable all rules.

To choose rules, pass a mapping of names to functions. Each function takes a frozen `ControlChartResult` and returns global indices. To score an existing result, use `pyqcc.rules.evaluate_rules`. This example reuses `trial` from the diameter example above.

```python
from pyqcc.rules import beyond_limits, violating_runs

rules = {
    "beyond_limits": beyond_limits,
    "same_side_5": lambda result: violating_runs(result, run_length=5),
}
custom_chart = xbar(trial, newdata=[[10.6, 10.7]], rules=rules)
```

#### Nelson’s eight rules

All nine univariate Shewhart charts accept `rules="nelson"`. Choose `rules=("qcc", "nelson")` to run both rule sets, or call `nelson_rules(chart)` on a fitted result. The default is qcc’s two rules. In the table, σ is the standard deviation of the **plotted statistic at that point**. For a subgroup mean, divide the within-subgroup σ by the square root of the subgroup size. [Nelson (1984)](https://doi.org/10.1080/00224065.1984.11978921)

| Result key | Signal condition |
|---|---|
| `nelson_1` | One point lies strictly beyond 3σ on either side of the center. |
| `nelson_2` | Nine consecutive points lie on the same side of the center. A point on the center line breaks the run. |
| `nelson_3` | Six consecutive statistics strictly increase or strictly decrease. |
| `nelson_4` | Fourteen consecutive points alternate up and down, starting in either direction. |
| `nelson_5` | At least two of three consecutive points lie strictly beyond 2σ on the same side. |
| `nelson_6` | At least four of five consecutive points lie strictly beyond 1σ on the same side. |
| `nelson_7` | Fifteen consecutive points lie strictly within ±1σ. Points on the center line count. |
| `nelson_8` | Eight consecutive points lie strictly outside ±1σ, with points on both sides of the center. |

```python
from pyqcc import xbar_one

nelson_chart = xbar_one(
    [0.2] * 7,
    newdata=[0.2, 0.2, 3.5],
    center=0,
    std_dev=1,
    rules=("qcc", "nelson"),
)
print(nelson_chart.violations["nelson_2"])  # (8, 9)
print(nelson_chart.violations["nelson_1"])  # (9,)
```

Each signal identifies the **last point of a completed window**, using chronological, zero-based indices across calibration and monitoring. Overlapping windows are scored separately. For example, with statistics `[2.5, 2.5, 0]`, center 0 and σ = 1, rule 5 signals at index 2. A point can trigger several rules. Rules 3 and 4 compare the plotted statistics. Adjacent ties break the trend or alternation. A nonfinite observation or center breaks a window, and zero or invalid σ breaks rules that use σ. Rule 2 always uses nine points. `run_length` configures the qcc run rule.

Nelson zones use the model center and pointwise σ. Rule 1 uses ±3σ even with probability limits, clipped limits or user-supplied limits. Enable `beyond_limits` as well to check the actual chart limits. On a variable-size `np` chart, the center vector repeats over the combined series as in qcc, and the binomial probability at each point is its center count divided by its sample size. Nelson’s published false-alarm rates assume approximately normal means or individuals. Skewed distributions such as counts, ranges and waiting times give different rates. [Nelson, pp. 237–239](https://doi.org/10.1080/00224065.1984.11978921)

## Plot a control chart

To generate an X̄–R pair, run this command from the project root. Both panels use the same lot axis, with unequal calibration subgroup sizes and four monitoring subgroups. [Complete example](examples/xbar_r.py)

```sh
uv run --locked --extra plot python examples/xbar_r.py xbar-r.png
```

`plot_control_chart` accepts a fitted `ControlChartResult` and returns `(fig, ax)`. Supply `ax=` to draw on existing axes. The x-axis starts at 1 and displays subgroup labels from the result. Long series show fewer ticks while retaining the first and last labels. Use `labels=` to override labels in calibration-then-monitoring order. Indices in `result.violations` start at zero. To plot the `chart` from the diameter example above, run the following in the same session.

```python
from pyqcc import plot_control_chart

fig, ax = plot_control_chart(chart, title="Diameter by batch", ylabel="Diameter (mm)")
fig.savefig("diameter.png", dpi=150)
```

For variable subgroup sizes, each limit extends horizontally to the next subgroup, then changes height as in R’s `plot.qcc`. A vertical separator marks the midpoint between calibration and monitoring. Markers identify violations by rule. The summary shows the subgroup count, center, within-subgroup standard deviation and limits. Values that vary by subgroup are labeled `variable`. `Signalled` counts distinct points that trigger at least one rule. Use `add_stats=False` to hide the summary or `legend=False` to hide the legend. [Matplotlib step plots](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.step.html)

Install the optional plotting extra with `uv sync --locked --extra plot` in a source checkout. Downstream projects can request `pyqcc[plot]`. Matplotlib loads when you call a plotting function.

## Attribute charts

| Chart | Input and plotted statistic | Sample sizes and probability limits |
|---|---|---|
| `p` | Supply the number of nonconforming units to plot the fraction of inspected units that are nonconforming. | Supply `sizes` for calibration and `newsizes` for monitoring. Binomial probability limits are expressed as proportions for each subgroup. |
| `np` | Supply and plot the number of nonconforming units. | Supply the number of units inspected. Sigma limits are clipped to the interval from zero to the number inspected in each subgroup. |
| `c` | Supply and plot the number of defects. | `sizes` is optional. Inspection size must be constant within each phase. Probability limits use Poisson quantiles. |
| `u` | Supply defect counts to plot defects per unit of exposure. | Supply the exposure for each subgroup. Fractional exposures are supported. Poisson probability limits are expressed as rates. |
| `g` | Supply and plot the waiting count between successive events. | The probability parameter is `1 / center`. Probability limits use R’s zero-based geometric distribution, which counts failures before the first success. |

```python
from pyqcc import p, plot_control_chart

rejects = p(
    [3, 2, 4], sizes=[100, 80, 120], newdata=[8], newsizes=[90], confidence_level=0.95
)
fig, ax = plot_control_chart(rejects, ylabel="Fraction nonconforming")
```

All five charts estimate parameters from the calibration data alone. Control limits depend on the center, and `p`, `np`, and `u` limits also depend on the sample sizes. The result retains any supplied `std_dev`. With varying sample sizes, an `np` chart retains R’s vector of calibration centers and recycles it across both phases when computing limits. When all subgroups have the same size, there are at least three in total, and a `p` chart requests probability limits, R’s `limits.p` raises a matrix dimension error. The default `mode="qcc"` reproduces this behavior. Use `mode="exact"` to compute limits for this configuration.

The geometric distribution is typically right-skewed. The `g` chart defaults to 3σ limits and, like R, suggests using `confidence_level` for probability limits. In this example the four calibration points give a center of 2.5, which also applies to the two monitoring points. All nine Shewhart charts are available through `qcc(data, type=..., **options)`.

```python
from pyqcc import format_summary, qcc

waits = qcc([1, 4, 2, 3], type="g", newdata=[3, 12], confidence_level=0.95)
print(format_summary(waits))
# With the plotting extra installed, call plot_control_chart(waits).
```

## Overdispersion tests

`overdispersion_test(x)` tests Poisson counts by default. Passing the subgroup inspection sizes in `size` selects a binomial test. You can also specify `type="poisson"` or `type="binomial"` directly. The test compares the observed sample variance with the variance under the assumed distribution and uses the upper tail of the chi-squared distribution. The returned `p_value` uses five significant digits, as in qcc 2.7.

```python
from pyqcc import format_summary, overdispersion_test

test = overdispersion_test([1, 4, 7], size=[12, 15, 20])
print(test.variance_ratio, test.statistic, test.p_value)
print(format_summary(test))
```

## Univariate helpers and text summaries

All 27 functions below can be imported directly from `pyqcc`. Each family uses the same nine suffixes. Lowercase `r` and `s` correspond to R’s uppercase chart names.

| Function family | Suffixes | Return value |
|---|---|---|
| `stats_*` | `xbar`, `r`, `s`, `xbar_one`, `p`, `np`, `c`, `u`, `g` | A frozen `StatsResult` with `statistics` and `center`. |
| `sd_*` | Same nine suffixes | A standard deviation. For varying sample sizes, `sd_np` can return a tuple of subgroup estimates. |
| `limits_*` | Same nine suffixes | A frozen `LimitsResult` with `lcl` and `ucl` tuples. Their lengths preserve the number of rows returned by the R helper. |

```python
from pyqcc import limits_xbar, sd_xbar, stats_xbar

groups = [[1, 3], [2, 4, 6]]
stats = stats_xbar(groups)
sigma = sd_xbar(groups)
bounds = limits_xbar(stats.center, sigma, [2, 3], 3)
print(stats.statistics, bounds.lcl, bounds.ucl)
```

When you call `stats_xbar` directly, omitting `sizes` weights each row by its number of nonmissing observations. When specifying sizes explicitly, supply one value per subgroup. Following the underlying R function, a single supplied size is recycled across subgroups in the weighted numerator and counted only once in the denominator. The chart-level `xbar` function expands a single size to all subgroups before calculating the center.

`format_summary(result, *, digits=6)` returns a string you can print or log. It accepts control charts, process capability results, overdispersion tests, standard deviation estimates, and results from the statistics and limits helpers. Chart summaries distinguish calibration and monitoring and report global zero-based violation indices. Long vectors are displayed with their first three elements, last two elements, and total length. The result object holds the full values.

## Intentional Differences

| R interface or behavior | pyqcc convention |
|---|---|
| Global mutable settings in `qcc.options` | Pass options such as `mode` and `run_length` explicitly on each call. |
| `blues.colors` | The plotting backend supplies the color palette. Matplotlib provides `Blues`. |
| `cause.and.effect` | This static fishbone diagram is outside the library’s scope of statistical analysis and plotting fitted results. |
| Measurement-chart `sd.*` functions return a supplied numeric σ vector unchanged | Estimators accept a method name or a known scalar σ. For varying sample sizes, `sd_np` can return a vector of σ values calculated from the data. |

## Multivariate Hotelling T² and control ellipses

When supplying grouped variables in a mapping or a sequence of matrices, all DataFrames must share the same subgroup row index in the same order. Columns representing replicate observations within each subgroup are matched by label in the column order of the first labeled variable. Duplicate or mismatched column labels raise an error. Unlabeled arrays are matched by position.

`mqcc` interprets a two-dimensional array or DataFrame as observations × variables. A three-dimensional ndarray uses the axis order **subgroups × observations within subgroup × variables**. A mapping or sequence of matrices follows R’s list representation, with one subgroup-by-observation matrix per variable. The elements of `center` and both axes of `cov` follow the calibration variable order. Named monitoring variables are aligned to the calibration variable names. Monitoring labels use the actual number of monitoring points. Rules use global zero-based indices across both phases.

```python
import pandas as pd
from pyqcc import mqcc, ellipse_chart, plot_mqcc, plot_ellipse

trial = pd.DataFrame(
    {"pressure": [21, 18, 22, 20, 23, 19], "temp": [70, 72, 71, 69, 73, 68]}
)
watch = pd.DataFrame({"pressure": [20, 29], "temp": [71, 79]}, index=["A", "B"])
fit = mqcc(trial, type="T2.single", newdata=watch, pred_limits=True)
region = ellipse_chart(fit)
fig, ax = plot_mqcc(fit)
fig_region, ax_region = plot_ellipse(region)
```

| Parameter mode and data | Phase I control limits | Phase II prediction limits |
|---|---|---|
| `parameter_mode="qcc"`, multiple observations per subgroup | Pooled within-subgroup covariance, with limits based on an F quantile and the number of calibration subgroups | The same F quantile with the prediction-phase scale factor |
| `parameter_mode="qcc"`, individual observations | Beta quantile | F quantile |
| `parameter_mode="known"`, both population `center` and `cov` supplied | Chi-squared quantile with one degree of freedom per variable | The same chi-squared quantile |

The default confidence level is `(1 - 0.0027) ** p`, where `p` is the number of variables. qcc 2.7 uses the first two rows even when you supply a center or covariance. Select `known` explicitly to use the known-population formula. Control limits (`limits`) are enabled by default. Set `pred_limits=True` to compute prediction limits as well, or supply limits separately for each phase. As in R, each enabled set of limits is checked against the entire calibration and monitoring sequence, so one point can trigger both rules. Singular covariance matrices raise an error.

`ellipse_chart` requires exactly two variables and enabled control limits. It computes the T² grid, contour segments, and univariate reference limits for both axes. The contour normally follows the upper control limit. For limits supplied as multiple rows, it uses the second element in R’s column-major order. Overriding the confidence level or adjusting for multiple comparisons affects only the marginal reference limits. Use `ellipse_chart(fit, chart_all=False)` to show monitoring points with their global indices. The plot uses the segments and points stored in the result.

With `parameter_mode="known"`, you can pad replicates within a subgroup with rows consisting entirely of `NaN`. The `sizes` and `new_sizes` fields record the number of complete observations per calibration and monitoring subgroup, respectively. T² and the ellipses use these effective sample sizes. Each subgroup needs at least one complete observation. A row missing only some of its variables raises an error. The automatically chosen axis ranges include the control ellipse for the known population parameters. Use `xlim` and `ylim` to specify your own bounds.

When the monitoring subgroup size differs from the calibration subgroup size, `ellipse_chart(fit, chart_all=False)` uses the monitoring subgroup size for the contour. For a combined plot, `t2_grid` and `segments` describe the main contour. If the first monitoring subgroup and first calibration subgroup have different sizes, `monitoring_t2_grid` and `monitoring_segments` hold the monitoring contour. In known-parameter mode, `contour_sizes` lists the effective sample size for each contour, and `additional_segments` holds contours for any remaining sizes.

## OC curves and Pareto analysis

In `mode="exact"`, discrete operating characteristic (OC) curves use the integer counts the chart actually accepts. Counts exactly on a control limit are included. If the rows of a binomial chart’s control limits have no accepted count in common, β is zero. In `mode="qcc"`, count boundaries follow the rounding convention in R’s qcc 2.7.

`oc_curves` accepts `xbar`, `R`, `S`, `p`, `np`, `c`, and `u` charts with a constant calibration subgroup size. The returned `beta[i][j]` is the probability of a Type II error at grid point `i` for sample size `j`. For `xbar`, the grid gives the mean shift in units of σ. For `R` and `S`, it gives the scale multiplier. For `p` and `np`, it gives the probability of a nonconforming unit, and for `c` and `u`, it gives the mean defect count per subgroup. The attribute charts use the stored fitted limits and produce a single column of β values.

```python
from pyqcc import (
    xbar,
    oc_curves,
    plot_oc_curves,
    pareto_analysis,
    plot_pareto,
    format_summary,
)

chart = xbar([[10, 11, 12], [11, 13, 12], [9, 12, 11]])
oc = oc_curves(chart, n=[3, 5], grid=[0, 0.5, 1, 1.5, 2])
fig_oc, ax_oc = plot_oc_curves(oc)

table = pareto_analysis({"scratch": 18, "chip": 7, "dent": 7})
print(format_summary(table))
fig_pareto, ax_frequency = plot_pareto(table)
```

`pareto_analysis` accepts a mapping, an indexed Series, or a one-dimensional numeric sequence with optional `labels`. Categories are sorted by descending frequency. Ties retain their input order, and missing values sort last. Percentages use a 0–100 scale with the largest nonmissing cumulative frequency as the denominator. If all frequencies are zero, percentages are `NaN`. Ordinary Python sequences follow R’s double-precision numeric convention. When an explicitly 32-bit integer array or Series overflows during accumulation, pyqcc issues a warning and returns missing cumulative values starting at the affected row. The dual-axis plot shows frequency on the left and the stored cumulative percentage on the right.

## Process capability

```python
from pyqcc import plot_capability, process_capability, xbar

fit = xbar([[9.8, 10.1, 10.0], [10.2, 9.9], [9.9, 10.0, 10.1]])
cap = process_capability(fit, (9.5, 10.5), target=10.0)
print(cap.cpk, cap.confidence_intervals["cpk"], cap.obs_above, cap.exp_above)
fig, ax = plot_capability(cap)
```

`process_capability` uses the raw calibration observations, stored center, and within-subgroup σ from an `xbar` or `xbar_one` chart. Pass `nsigmas` explicitly for a chart fitted with probability limits. The result includes Cp, Cpl, Cpu, Cpk, and Cpm, each with a confidence interval. For one-sided specifications, pass `(None, usl)` or `(lsl, None)`. As in qcc, the available index is Cpu for an upper specification or Cpl for a lower specification. The missing side’s tail probabilities and unavailable indices are `NaN`.

`obs_below`, `obs_above`, `exp_below`, and `exp_above` are proportions. The observed proportions count values strictly below or above the respective specification. Expected proportions below 0.0001 are reported as zero, following R. Set `include_cpmk=True` to calculate the optional Cpmk index, which defaults to `None`. Its formula is `min(center − LSL, USL − center) / (nsigmas × hypot(std_dev, center − target))`. Confidence intervals cover the five indices provided by qcc 2.7. The plot uses the stored histogram bin edges and densities and the 250 samples of the fitted normal curve.

## EWMA and CUSUM

```python
from pyqcc import cusum, ewma, plot_cusum, plot_ewma

trial = [10.1, 9.9, 10.0, 10.2, 9.8]
watch = [10.2, 10.3, 10.3]
smooth = ewma(trial, newdata=watch, lambda_=0.2)
sums = cusum(trial, newdata=watch, head_start=0, decision_interval=5, se_shift=1)
fig_ewma, ax_ewma = plot_ewma(smooth)
fig_cusum, ax_cusum = plot_cusum(sums)
```

Both charts accept raw subgroup observations and carry the final calibration state into monitoring. `EwmaResult.y` stores the smoothed values. The `sigma`, `lcl`, and `ucl` fields store the standard error and limits at each point. For varying subgroup sizes, the standard error uses qcc’s formula based on the current subgroup size. `CusumResult.pos` and `neg` store the positive and signed negative cumulative sums. Decision limits are `±decision_interval` in standard error units. EWMA returns `violations` as a chronologically ordered tuple of indices. CUSUM groups them by `lower` and `upper`. Both use zero-based indices. The plotting functions accept `ax=` and draw the stored curves and violations.

In exact mode, CUSUM accumulates observations and checks limits starting at the first observation. With `lambda_=0`, the EWMA stays at the center line. With `lambda_=1`, its smoothed values equal the original statistics and a missing value affects only that point. When multicolumn data with single-observation subgroups are flattened in column-major order, exact mode uses each phase’s own subgroup sizes. Appending monitoring subgroups preserves the existing calibration curve and signals. The default `mode="qcc"` reproduces qcc 2.7’s single-point CUSUM behavior and its recycling of subgroup sizes across phases.

## Shewhart constants and standard deviation estimates

```python
from pyqcc import estimate_std_dev
from pyqcc.constants import d2

groups = [[10.0, 12.0, None], [11.0, 13.0, 15.0]]
fit = estimate_std_dev(groups, chart_type="xbar", std_dev="MVLUE-R")
print(fit.std_dev, fit.method, fit.mode)
print(d2(2), d2(2, mode="exact"))  # 1.128, 1.128379167...
theoretical = estimate_std_dev(groups, std_dev="MVLUE-R", mode="exact")
```

Each row represents one subgroup. Use `NaN` for missing observations. Python sequences of unequal length are padded automatically. NumPy arrays, pandas DataFrames and pandas Series are also accepted. `estimate_std_dev` uses the supplied calibration data and returns a frozen `StdDevResult`. The lower-level `sd_xbar`, `sd_r`, `sd_s` and `sd_xbar_one` functions in `pyqcc.stats` return scalars, matching their R counterparts. Both modes accept a known numerical standard deviation and use the same default method for `xbar`. To estimate σ from ranges for large subgroups, select `std_dev="UWAVE-R"` or `"MVLUE-R"` together with `mode="exact"`.

### qcc 2.7 implementation and edge cases

The table summarizes the source and observed behavior of `qcc`, `sd.xbar`, `sd.R`, `sd.S`, `sd.xbar.one`, `.qcc.c4`, `limits.R` and `limits.S`, checked with `Rscript`. The Python constant functions accept integer subgroup sizes `n >= 2`. In compatibility mode, an out-of-table `NA` from R becomes `NaN` in Python. [qcc 2.7 source](https://raw.githubusercontent.com/cran/qcc/2.7/R/qcc.R)

| Function or factor | Definition and behavior |
|---|---|
| `d2`, `d3` | By default, `d2` reads `exp.R.unscaled` for subgroup sizes 2–25 and `d3` reads `se.R.unscaled` for sizes 2–50. Both retain the precision of the upstream tables. |
| `c4` | qcc evaluates `sqrt(2/(n-1)) * exp(lgamma(n/2)-lgamma((n-1)/2))`. Compatibility mode preserves the rounding that occurs when subtracting the two log-gamma values at large `n`. |
| `UWAVE-R`, `UWAVE-SD` | Take the arithmetic mean of the subgroup estimates `R/d2` or `S/c4`, respectively. Each within-subgroup sample variance uses `n-1` degrees of freedom. |
| `MVLUE-R`, `MVLUE-SD` | Weight those estimates by `(d2/d3)²` or `c4²/(1-c4²)`, respectively, using the size of each subgroup. R accepts unambiguous abbreviations, including `UWAVE-S` and `MVLUE-S`. |
| `RMSDF` | Pool the sample variances by their degrees of freedom, take the square root and divide by `c4(total degrees of freedom + 1)`. |
| Default methods for subgroups | A direct call to `sd_xbar` defaults to `UWAVE-R`. At the chart level, `xbar` switches to `RMSDF` when any calibration subgroup has more than 25 observations. `R` defaults to `UWAVE-R` and `S` to `UWAVE-SD`. The lower-level subgroup estimators raise an error for a subgroup of size 1. The chart functions can accept a known σ. |
| All-missing subgroups | Compatibility mode follows R's handling of empty subgroups. For example, `UWAVE-R` returns 0 for a single all-missing subgroup and can return negative infinity when one is mixed with ordinary subgroups. Exact mode requires enough observations in each subgroup used for estimation. |
| Individuals charts | `MR` divides the mean range across overlapping windows of length `k` by `d2(k)`. The default is `k=2`. In compatibility mode, a window longer than 25 returns `NaN` if it fits within the series. `SD` divides the sample standard deviation by `c4(n)`. |
| `limits.R` | In compatibility mode, sigma limits use `d3` and raise an error if a calibration or monitoring subgroup exceeds 50 observations, even with a supplied σ. Probability limits use `qtukey`. |
| `A2/A3`, `B3/B4`, `D3/D4` | For equal subgroup sizes, the three-sigma factors `A2` and `A3` are `3/(√n·d2)` and `3/(√n·c4)`. The lower and upper factors are `1 ± 3√(1-c4²)/c4` for `B3/B4` and `1 ± 3d3/d2` for `D3/D4`. Both lower factors are clipped at 0. The selected mode applies to every constant in these formulas. |

In qcc 2.7, `cusum` and `ewma` also switch their default estimation method above a subgroup size of 25. The sigma-limit branch of `oc.curves.R` uses both range tables and supports subgroup sizes up to 25. The corresponding branch of `oc.curves.S` uses the analytical `c4`.

### Exact mode

`mode="exact"` computes the mean and standard deviation of the normal range by numerical integration over normal order statistics. It integrates in log-probability coordinates and computes central moments directly to reduce cancellation at large subgroup sizes. The `c4` calculation uses a ratio of gamma functions, with an equivalent log-ratio expansion for large samples. Both calculations return double-precision values for the requested subgroup size.

The tests check the closed forms `d2(2) = 2/√π` and `d3(2) = √(2−4/π)`. They also compare six subgroup sizes (4, 10, 26, 52, 1000 and 10⁹) against independent 50-digit numerical integration. Run `uv run scripts/reference_normal_range.py` to reproduce those values. The script integrates the joint density of the minimum and maximum in the original normal coordinates and reports the difference between two grid resolutions.

### Result objects

Use `dataclasses.asdict(result)` to pass result fields to a JSON encoder, or `pickle` to store a complete result or pass it between processes. The mappings of violations and confidence intervals remain read-only after deserialization.

`StdDevResult` records the method used, the mode and the resulting σ. `ControlChartResult` stores the calibration and monitoring observations, statistics and subgroup sizes, together with the center, limits and violation indices for each rule. Limits are expanded to one pair per point, except for the sigma limits of an `R` chart in compatibility mode, which are empty if every subgroup has size 0. `CapabilityResult` holds the capability indices, intervals, tail probabilities, histogram data and curve coordinates used for plotting. Numerical sequences are copied into tuples at construction and can be passed to NumPy. Rule results and intervals are stored in read-only mappings.

## Environment setup

pyqcc is written entirely in Python and builds a `py3-none-any` wheel with `uv build`. It requires Python 3.13. From a downstream project, use `uv add <path-to-wheel>` to install the package with its numerical dependencies. R is used to generate and verify the golden fixtures.

From the project root, synchronize the development environment. The default environment includes NumPy, SciPy, pandas, pytest and Ruff. To include Matplotlib, run `uv sync --locked --extra plot`.

```powershell
uv sync --locked
uv run --locked python --version
```

Fixture generation uses a separate R installation. On Windows, these PowerShell commands install CRAN R for the current user, add it to the current session's search path and install jsonlite and qcc 2.7 in the user's R library.

```powershell
winget install --id RProject.R --exact --source winget --silent --custom "/CURRENTUSER" --accept-package-agreements --accept-source-agreements
$rBin = Join-Path (Get-ItemProperty 'HKCU:\Software\R-core\R').InstallPath 'bin'
$env:Path = $rBin + ';' + $env:Path
Rscript --vanilla -e "lib <- Sys.getenv('R_LIBS_USER'); dir.create(lib, recursive=TRUE, showWarnings=FALSE); .libPaths(c(lib, .libPaths())); install.packages('jsonlite', lib=lib, repos='https://cloud.r-project.org', type='binary')"
Rscript --vanilla -e "install.packages('https://codeload.github.com/cran/qcc/tar.gz/refs/tags/2.7', lib=Sys.getenv('R_LIBS_USER'), repos=NULL, type='source')"
Rscript --vanilla -e "library(qcc); stopifnot(packageVersion('qcc') == '2.7', requireNamespace('jsonlite', quietly=TRUE)); print(packageVersion('qcc'))"
```

## Generating and verifying reference data

```powershell
Rscript --vanilla scripts/generate_golden_data.R
Rscript --vanilla scripts/generate_attribute_data.R
Rscript --vanilla scripts/generate_capability_data.R
Rscript --vanilla scripts/generate_advanced_data.R
Rscript --vanilla scripts/generate_geometric_data.R
Rscript --vanilla scripts/generate_helpers_data.R
Rscript --vanilla scripts/generate_dispersion_data.R
Rscript --vanilla scripts/generate_multivariate_data.R
Rscript --vanilla scripts/generate_ellipse_data.R
Rscript --vanilla scripts/generate_oc_data.R
Rscript --vanilla scripts/generate_pareto_data.R
Rscript --vanilla scripts/generate_nelson_data.R
uv run --locked --extra plot pytest -q -rs
uv run --locked ruff check .
```

Each R script writes JSON to `tests/fixtures/`. Pass an alternative output path as the final argument to write elsewhere. With R available, pytest regenerates all twelve fixture suites in temporary directories and compares cases individually. The multivariate fixtures use `boiler` and the grouped Ryan data from the qcc help page. The ellipse fixtures check the grid, contours and marginal reference lines. The OC fixtures check the returned β values, and the Pareto fixtures check category order and the full frequency table. To check the eight Nelson rules, qcc 2.7 fits the charts and independent R code evaluates sliding windows on constructed sequences and `pistonrings` subgroups of varying sizes. Tests check array shapes before comparing continuous values with `rtol=1e-6, atol=1e-8`. They check violation indices and their order exactly.

The tests find `Rscript` on `PATH` or in the Windows registry. To select a particular executable, set `RSCRIPT` to its full path. In a Python-only environment, pytest runs the fixture structure and boundary checks and skips live R comparisons.

## Golden fixture conventions

- `reference` records the R version and platform, qcc and jsonlite versions, run length, control-limit column names and index convention. The generator checks that qcc is version 2.7.
- Each case has a stable `id`, data source, R chart type, inputs and results. Input observations form a two-dimensional array with one subgroup per row. `null` represents an R missing value. Dots in parameter names become underscores, so `std.dev` is stored as `std_dev`.
- `statistics` and `sizes` describe calibration data. `new_statistics` and `new_sizes` describe monitoring data. Each row of `limits` is `[lcl, ucl]`. The fixture retains the number of rows R returned. A single row applies throughout the segment.
- Both default `violations` categories store global **1-based** indices across the calibration and monitoring segments, in R's original order. Subtract 1 from each index when comparing it with a Python result.
- `pistonrings`, `orangejuice`, `circuit` and `pcmanufact` are read from the installed qcc package. `viscosity` uses the 15 observations listed in the author's example. Other cases cover points beyond and exactly on control limits, same-side runs spanning calibration and monitoring, and zero variance. [qcc examples](https://cran.r-project.org/web/packages/qcc/vignettes/qcc_a_quick_tour.html)
- `constants` records qcc's `d2` and `d3` option tables and the analytical `c4` reference values. qcc reads the tabulated range factors directly. For `n = 2`, its table gives `d2 = 1.128` and the theoretical normal range gives `2 / sqrt(pi) ≈ 1.128379167`. Substituting the latter exceeds the comparison tolerance. [qcc 2.7 source](https://raw.githubusercontent.com/cran/qcc/2.7/R/qcc.R)
- `estimation_probes` stores R function names, reproducible inputs, result status and original diagnostics for estimators and `limits.R` at their boundaries. The records distinguish finite values, `NA`, `NaN`, infinities and errors.
- `measurement_cases`, `chart_errors` and `grouping_cases` cover chart-level calls, error conditions and R grouping matrices, respectively. Probability-limit boundary samples are stored as hexadecimal floating-point values to preserve the double-precision values used to generate them.
