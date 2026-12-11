# SPC engineering report · $characteristic

> **Control status and risk**　$status  
> **Capability interpretation**　$capability_warning

| Characteristic and unit | Sampling period | Risk | Owner and due date |
|---|---|---|---|
| $characteristic | $scope | $risk | $owner |

| Calibration Cp / Cpk | Overall Pp / Ppk for the same period | Distinct subgroups with a signal |
|---|---|---:|
| $within_card | $overall_card | $signal_count |

## Sampling, diagnostics and chart selection

$basis

| Calibration subgroups / valid measurements | Monitoring subgroups | Subgroup size distribution | Constants mode / σ estimator |
|---|---|---|---|
| $cal_n / $observations | $mon_n | $sizes | $mode / $sigma_method |

| Diagnostic | Finding and action |
|---|---|
| Normality of raw measurements | $normality |
| Lag-1 correlation in production order | $acf |
| Count overdispersion | $dispersion_gate |
| Missing data, sample coverage and other findings | $warnings |

## Signal log

$violation_table

Review dispersion before location. Each chart lists all rules triggered at a given point. A window rule marks the final point. Trace every lot in the window, including lots from the preceding phase when applicable. Record hypotheses and confirmed causes separately.

## Process capability and overall performance

The specifications and target come from $spec_source. The estimates below use $performance_period. Engineering specifications define conformance. Calibration data determine control limits.

| Index | Value | Interval or interpretation |
|---|---:|---|
$capability_rows

| Observed below LSL / above USL (PPM) | Normal-model expectation below / above (PPM) |
|---|---|
| $obs_ppm | $exp_ppm |

$spec_trace

$non_normal

## Chart and supporting data

$figure

$artifacts

## 5M1E cause investigation

Add a record or measurement to each branch as evidence becomes available.

~~~mermaid
flowchart LR
  A["People · shift and operator records"] --> E["$effect"]
  B["Machine · maintenance and tool life"] --> E
  C["Material · incoming lot"] --> E
  D["Method · settings and program revision"] --> E
  F["Measurement · gauge, calibration and rechecks"] --> E
  G["Environment · temperature, humidity and warm-up"] --> E
~~~

## Out-of-control action plan (OCAP)

| Trigger and scope | Containment or investigation | Owner | Due | Closure evidence and status |
|---|---|---|---|---|
$actions

**Baseline revision and special-cause exclusions**  
$baseline_revision
