# Regenerate from any working directory with Rscript --vanilla <this file> [output.json].
suppressPackageStartupMessages(library(qcc))
if (as.character(packageVersion("qcc")) != "2.7") {
  stop("These fixtures target CRAN qcc 2.7. Install that version before regenerating.")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) stop("Install the R package jsonlite.")
Sys.setenv(LANGUAGE = "en")  # Keep captured base-R error messages reproducible.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1L) stop("Expected at most one output path.")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests", "fixtures", "qcc_golden.json")

# JSON vectors must stay arrays even for a single observation or violation.
numbers <- function(x) I(as.numeric(x))
integers <- function(x) I(as.integer(x))
record <- function(id, dataset, type, data, ..., k = NULL, run_length = NULL) {
  inputs <- list(data = unname(as.matrix(data)), ...)
  if (!is.null(inputs$newdata)) inputs$newdata <- unname(as.matrix(inputs$newdata))
  arguments <- inputs
  if (!is.null(k)) {
    inputs$k <- k
    # qcc 2.7 has no chart-level k argument. Its estimator accepts k directly.
    if (is.null(arguments$std.dev) || identical(arguments$std.dev, "MR")) {
      arguments$std.dev <- qcc:::sd.xbar.one(inputs$data, std.dev = "MR", k = k)
    }
  }
  if (!is.null(run_length)) {
    inputs$run_length <- run_length
    arguments$rules <- function(object) qcc::shewhart.rules(object, run.length = run_length)
  }
  warnings <- character()
  fit <- withCallingHandlers(do.call(qcc::qcc, c(list(type = type, plot = FALSE), arguments)),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    })

  names(inputs) <- chartr(".", "_", names(inputs))
  for (key in intersect(c("sizes", "newsizes"), names(inputs))) {
    inputs[[key]] <- integers(inputs[[key]])
  }
  case <- list(
    id = id, dataset = dataset, chart_type = type, input = inputs,
    expected = list(
      statistics = numbers(fit$statistics), sizes = integers(fit$sizes),
      new_statistics = numbers(fit$newstats), new_sizes = integers(fit$newsizes),
      center = unname(fit$center), std_dev = unname(fit$std.dev),
      nsigmas = fit$nsigmas, confidence_level = fit$confidence.level,
      limits = unname(fit$limits),
      violations = list(
        beyond_limits = integers(fit$violations$beyond.limits),
        violating_runs = integers(fit$violations$violating.runs)
      )
    )
  )
  if (length(warnings)) case$warnings <- I(warnings)
  if (!is.null(inputs$labels)) case$expected$labels <- I(rownames(fit$data))
  if (!is.null(inputs$newlabels)) case$expected$new_labels <- I(names(fit$newstats))
  case
}

data(list = c("pistonrings", "orangejuice", "circuit", "pcmanufact"), package = "qcc")
ring_groups <- function(rows) {
  qcc::qcc.groups(pistonrings$diameter[rows], pistonrings$sample[rows])
}
trial <- ring_groups(pistonrings$trial)
monitor <- ring_groups(!pistonrings$trial)
# Deterministic NA padding at different positions tests groups of sizes 2, 3, 4 and 5.
ragged <- trial[1:6, ]
ragged[1, 3:5] <- NA
ragged[3, c(1, 5)] <- NA
ragged[5, 2] <- NA
ragged[6, 2:4] <- NA
large <- matrix(pistonrings$diameter[1:104], ncol = 26, byrow = TRUE)

# The qcc 2.7 vignette 'A quick tour of qcc' embeds the observations inline.
# Section 'Continuous one-at-time data', Montgomery p. 242.
viscosity <- c(33.75, 33.05, 34, 33.81, 33.46, 34.02, 33.68, 33.27,
               33.49, 33.20, 33.62, 33.00, 33.54, 33.12, 33.84)

cases <- list(
  record("pistonrings_trial", "pistonrings", "xbar", trial),
  record("pistonrings_newdata", "pistonrings", "xbar", trial, newdata = monitor),
  record("pistonrings_variable_newdata", "pistonrings", "xbar", ragged,
         newdata = ragged[3:5, , drop = FALSE] + 0.1),
  record("pistonrings_size_26", "pistonrings", "xbar", large),
  record("pistonrings_range_probability", "pistonrings", "R", ragged,
         confidence.level = 0.95),
  record("pistonrings_s_probability", "pistonrings", "S", ragged,
         confidence.level = 0.95),
  record("pistonrings_xbar_probability", "pistonrings", "xbar", ragged,
         confidence.level = 0.95),
  record("viscosity_moving_range", "viscosity", "xbar.one", viscosity, std.dev = "MR"),
  record("viscosity_sample_sd", "viscosity", "xbar.one", viscosity, std.dev = "SD"),
  # Strict inequalities at +/-3, a center tie, two run directions and a run
  # starting in calibration and first signalled on the first monitoring point.
  record("rule_boundaries", "synthetic", "xbar.one", c(-4, -3, 0, rep(-1, 6)),
         newdata = c(-1, -1, 0, rep(1, 8), 3, 4), center = 0, std.dev = 1),
  record("zero_variance", "synthetic", "xbar", matrix(4, nrow = 4, ncol = 2),
         newdata = matrix(c(5, 5), nrow = 1)),
  record("orangejuice_monitoring", "orangejuice", "p", orangejuice$D[orangejuice$trial],
         sizes = orangejuice$size[orangejuice$trial],
         newdata = orangejuice$D[!orangejuice$trial], newsizes = orangejuice$size[!orangejuice$trial]),
  record("orangejuice_defective_counts", "orangejuice", "np", orangejuice$D[orangejuice$trial],
         sizes = orangejuice$size[orangejuice$trial]),
  record("circuit_monitoring", "circuit", "c", circuit$x[circuit$trial],
         sizes = circuit$size[circuit$trial],
         newdata = circuit$x[!circuit$trial], newsizes = circuit$size[!circuit$trial]),
  record("pcmanufact_defects_per_unit", "pcmanufact", "u", pcmanufact$x, sizes = pcmanufact$size),
  record("variable_denominators", "synthetic", "p", c(0, 1, 4, 2), sizes = c(3, 8, 11, 9),
         newdata = c(0, 5), newsizes = c(4, 6), confidence.level = 0.95)
)
methods <- list(xbar = c("UWAVE-R", "UWAVE-SD", "MVLUE-R", "MVLUE-SD", "RMSDF"),
                R = c("UWAVE-R", "MVLUE-R"), S = c("UWAVE-SD", "MVLUE-SD", "RMSDF"))
for (type in names(methods)) {
  for (method in methods[[type]]) {
    id <- paste("pistonrings", type, method, sep = "_")
    cases[[length(cases) + 1L]] <- record(id, "pistonrings", type, ragged, std.dev = method)
  }
}

# End-to-end chart contracts. Keep the original finite corpus available
# for the Phase 0 checks, and keep non-default MR windows out of sigma-only tests.
small <- trial[1:3, 1:3]
watch <- ragged[c(1, 2, 5), , drop = FALSE]
groups25 <- matrix(pistonrings$diameter[1:75], ncol = 25, byrow = TRUE)
groups50 <- matrix(pistonrings$diameter[1:100], ncol = 50, byrow = TRUE)
groups51 <- matrix(pistonrings$diameter[1:102], ncol = 51, byrow = TRUE)
measurement_cases <- list(
  record("xbar_variable_fixed_parameters", "pistonrings", "xbar", ragged,
         newdata = watch, center = 74.001, std.dev = 0.01, nsigmas = 2.5,
         labels = letters[1:6], newlabels = LETTERS[1:3]),
  record("xbar_probability_precedence", "pistonrings", "xbar", ragged,
         newdata = watch, nsigmas = 4, confidence.level = 0.90, run_length = 2L),
  record("xbar_probability_via_nsigmas", "pistonrings", "xbar", small, nsigmas = 0.95),
  record("xbar_sigma_via_confidence_level", "pistonrings", "xbar", small,
         nsigmas = 0.95, confidence.level = 2),
  record("xbar_size25_calibration_size26_monitoring", "pistonrings", "xbar",
         groups25, newdata = large),
  record("xbar_size26_explicit_range", "pistonrings", "xbar", large, std.dev = "UWAVE-R"),
  record("range_variable_sigma_monitoring", "pistonrings", "R", ragged,
         newdata = watch, center = 0.03, std.dev = 0.01, nsigmas = 2, run_length = 2L),
  record("range_variable_probability_monitoring", "pistonrings", "R", ragged,
         newdata = watch, center = 0.2, std.dev = "MVLUE-R", nsigmas = 4, confidence.level = 0.95),
  record("range_n26_default_missing_limits", "pistonrings", "R", large),
  record("range_n50_given_sigma", "pistonrings", "R", groups50,
         center = 0.06, std.dev = 0.02, newdata = small),
  record("range_n51_probability", "pistonrings", "R", groups51, std.dev = 0.5,
         confidence.level = 0.95),
  record("range_subgroup_summaries", "synthetic", "R", c(2, 2.5, 1, 5),
         sizes = c(2, 4, 3, 2), std.dev = 1, newdata = 8, newsizes = 3),
  record("s_variable_sigma_monitoring", "pistonrings", "S", ragged, newdata = watch,
         std.dev = "MVLUE-SD", nsigmas = 1.5, run_length = 2L),
  record("s_variable_probability_monitoring", "pistonrings", "S", ragged, newdata = watch,
         center = 0.5, std.dev = 0.02, nsigmas = 2, confidence.level = 0.99),
  record("s_subgroup_summaries", "synthetic", "S", c(2, 2.5, 1, 5), sizes = 4L,
         std.dev = 1, newdata = c(7, 1), newsizes = c(2, 3)),
  record("s_constant_decimal_groups", "synthetic", "S", rbind(rep(0.1, 3), rep(0.2, 3)),
         newdata = matrix(rep(0.7, 3), nrow = 1)),
  record("individual_custom_fixed_limits", "synthetic", "xbar.one", c(-2, -1, 1, 2),
         newdata = c(3, -3), center = 0, limits = c(-2, 2), run_length = 2L),
  record("individual_custom_limits_confidence_zero", "synthetic", "xbar.one", c(-2, -1, 1, 2),
         newdata = c(3, -3), center = 0, limits = c(-2, 2), confidence.level = 0),
  record("individual_custom_variable_limits", "synthetic", "xbar.one", c(-2, -1, 2, 3),
         newdata = c(3, -3), center = 0, limits = cbind(c(-2, 0, 0, 0, -1, -4),
                                                          c(2, 2, 2, 4, 2, 4))),
  record("individual_mr3_monitoring", "viscosity", "xbar.one", viscosity[1:10],
         newdata = viscosity[11:15], k = 3L),
  record("individual_mr4_probability", "viscosity", "xbar.one", viscosity[1:10],
         newdata = viscosity[11:15], std.dev = "MR", center = 33.5,
         k = 4L, nsigmas = 2, confidence.level = 0.95),
  record("individual_sd_monitoring", "viscosity", "xbar.one", viscosity[1:9],
         newdata = viscosity[10:15], std.dev = "SD", k = 4L, nsigmas = 2),
  record("individual_matrix_column_order", "synthetic", "xbar.one",
         matrix(c(3, 9, 1, 8, 6, 5), ncol = 2), newdata = matrix(c(4, 11, 7, 2), ncol = 2)),
  record("rules_ties_split_runs", "synthetic", "xbar.one", c(-3, -1, 0, -1, -1),
         newdata = c(-1, -4, 0, 3, 1, 4), center = 0, std.dev = 1, run_length = 3L),
  record("rules_length_zero", "synthetic", "xbar.one", c(4, 3, 3, 2, 0, -4),
         center = 0, std.dev = 1, run_length = 0L),
  record("rules_length_one", "synthetic", "xbar.one", c(0, 2, -3, 4, -2),
         center = 0, std.dev = 1, run_length = 1L),
  record("rules_missing_observation", "synthetic", "xbar.one", c(2, 3, 4),
         newdata = c(NA_real_, -2, -3), center = 0, std.dev = 1, run_length = 2L)
)

group_case <- function(id, data, sample) {
  result <- qcc::qcc.groups(data, sample)
  inputs <- list(values = numbers(data), groups = I(as.vector(sample)))
  if (is.factor(sample)) inputs$levels <- I(levels(sample))
  list(id = id, input = inputs, expected = list(
    data = unname(result),
    rows = if (!is.null(rownames(result))) I(rownames(result)),
    columns = if (!is.null(colnames(result))) I(colnames(result))))
}
grouping_cases <- list(
  group_case("unsorted_numeric_groups", c(3, NA, 7, 8, 2, 4), c(10, 2, 10, NA, 2, 1)),
  group_case("unused_factor_level", c(3, 6, NA, 8, 2), factor(c("b", "a", "b", NA, "a"),
             levels = c("b", "unused", "a"))),
  group_case("singleton_groups", c(10, 20, 30), c(3, 1, 2)),
  group_case("one_group", c(9, NA, 7), c("only", "only", "only"))
)

# A decimal rendering can put an observation on the wrong side of a strict
# bound. Preserve its binary64 representation for the equality/one-ULP cases.
probability_edge <- function(type, size, confidence, offset = NULL) {
  limits.fun <- getFromNamespace(paste0("limits.", type), "qcc")
  # The subsequent full chart call captures any diagnostics from this same calculation.
  limits <- as.numeric(suppressWarnings(limits.fun(center = 0, std.dev = 1, sizes = size,
                                                    conf = confidence)))
  adjacent <- function(x) {
    # All finite limits in these examples are normal and not powers of two.
    spacing <- 2^(floor(log2(abs(x))) - 52)
    stopifnot(abs(x) != 2^floor(log2(abs(x))))
    c(x - spacing, x, x + spacing)
  }
  values <- if (!is.null(offset)) {
    c(limits[1] - offset, limits[1] + offset, limits[2] - offset, limits[2] + offset)
  } else if (all(is.finite(limits))) {
    c(adjacent(limits[1]), adjacent(limits[2]))
  } else c(-1, 0, 1)
  # For R and S, qcc accepts one column of precomputed subgroup statistics.
  data <- matrix(values, nrow = length(values), ncol = if (type == "xbar") size else 1L)
  warnings <- character()
  fit <- withCallingHandlers(
    qcc::qcc(data, type = type, center = 0, std.dev = 1, sizes = size,
             confidence.level = confidence, plot = FALSE),
    warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  list(chart_type = type, size = size, confidence_hex = sprintf("%a", confidence),
       values_hex = I(sprintf("%a", values)), limits_hex = I(sprintf("%a", fit$limits)),
       warnings = I(warnings), violations = list(
         beyond_limits = integers(fit$violations$beyond.limits),
         violating_runs = integers(fit$violations$violating.runs)))
}
probability_edges <- list(
  probability_edge("xbar.one", 1L, 0.8),
  probability_edge("xbar.one", 1L, 0.95),
  probability_edge("xbar", 3L, 0.95),
  probability_edge("xbar", 5L, 1 - 2^-45),
  probability_edge("xbar.one", 1L, 1 - 2^-53),
  probability_edge("R", 13L, 0.95),
  probability_edge("R", 5L, 0.9999999999999),
  probability_edge("S", 5L, 0.95),
  probability_edge("S", 2L, 0.95),
  probability_edge("S", 3L, 0.90),
  probability_edge("S", 10L, 0.95),
  probability_edge("S", 9L, 0.2),
  probability_edge("S", 47L, 0.2),
  probability_edge("S", 1000000000L, 1 - 2^-45)
)

# Keep the monitoring observation and fitted UCL bit-for-bit at the default
# MR boundary. The regular decimal JSON corpus rounds away this distinction.
mr_data <- rep(c(0, 0.1), 20)
mr_monitor <- 0.2659574468085108
mr_fit <- qcc(mr_data, type = "xbar.one", center = 0, newdata = mr_monitor, plot = FALSE)
moving_range_edge <- list(data = numbers(mr_data), newdata_hex = sprintf("%a", mr_monitor),
                          ucl_hex = sprintf("%a", mr_fit$limits[1, 2]),
                          beyond_limits = integers(mr_fit$violations$beyond.limits))

# Preserve the exact binary inputs to the default 3-sigma UWAVE-R comparison.
range_groups <- cbind(0, c(1, 3, 1))
watch_means <- 3.134338569089307 + c(0, 1e-12)
range_fit <- qcc(range_groups, type = "xbar", center = 0,
                 newdata = cbind(watch_means, watch_means), plot = FALSE)
subgroup_range_edge <- list(data = unname(range_groups), new_means_hex = sprintf("%a", watch_means),
                            upper_hex = sprintf("%a", range_fit$limits[1, 2]),
                            std_dev_hex = sprintf("%a", range_fit$std.dev),
                            violations = integers(range_fit$violations$beyond.limits))

# Exercise the other sum() reductions in sd.xbar, including both weighted fits.
grouped_sd_edges <- Map(function(method, a, b) {
  data <- cbind(0, c(a, b, b, a, 1))
  fit <- qcc(data, type = "xbar", center = 0, std.dev = method, plot = FALSE)
  limit <- fit$limits[1, 2]
  monitor <- limit + c(0, 1e-12)
  scored <- qcc(data, type = "xbar", center = 0, std.dev = method,
                newdata = cbind(monitor, monitor), plot = FALSE)
  list(method = method, data = unname(data), new_means_hex = sprintf("%a", monitor),
       upper_hex = sprintf("%a", limit), std_dev_hex = sprintf("%a", fit$std.dev),
       violations = integers(scored$violations$beyond.limits))
}, c("MVLUE-R", "RMSDF", "UWAVE-SD", "MVLUE-SD"), c(3, 3, 1, 1), c(8, 4, 3, 3))
names(grouped_sd_edges) <- NULL

# stats.S uses the double variance produced by R's long-double sum of squares.
s_values <- c(29, -2, 33, 79, 9, 19, -25)/3
s_limit <- sd(s_values)
s_fit <- qcc(rbind(1:3, 2:4), type = "S", center = 0,
             limits = c(0, s_limit), newdata = rbind(s_values, 2*s_values), plot = FALSE)
sample_sd_edge <- list(data_hex = sprintf("%a", s_values), upper_hex = sprintf("%a", s_limit),
                       violations = integers(s_fit$violations$beyond.limits))

# Windows R's x87 log and Python's system libm can round differently for the
# AS 241 tails. Retain the original ties and one-ULP neighbors for replay
# against fixed R limits. Generate nonambiguous observations for the
# independently computed chart limits, using a fixed offset in input units.
platform_sensitive_p <- c((1 + 0.903350830078125) / 2, 0x1.da23e6f0b3bd8p-1,
                          0x1.ed7f13e57a4bep-1, 0x1.ed69c52926667p-1, 0x1.fffffff01431fp-1)
platform_sensitive_edges <- lapply(platform_sensitive_p,
                                   function(p) probability_edge("xbar.one", 1L, 2*p - 1))
platform_sensitive_offset_edges <- lapply(platform_sensitive_p,
    function(p) probability_edge("xbar.one", 1L, 2*p - 1, offset = 1e-12))

# Exercise qnorm endpoints, both polynomial transitions and the small-subnormal
# asymptotic refinement without losing the input precision on JSON export.
normal_p <- c(0, 2^-1074, 2^-1060, 2^-1022, exp(-25), 0.075, 0.5, 0.925,
              1 - 2^-53, 1)
normal_quantiles <- list(p_hex = I(sprintf("%a", normal_p)),
                         quantile_hex = I(sprintf("%a", qnorm(normal_p))))

# Isolate helper and chart dispatch so an NA estimate and a subsequent
# limits.R failure can both be observed. Each record contains its own inputs.
probe <- function(id, fun, ...) {
  inputs <- list(...)
  if (!is.null(inputs$data)) inputs$data <- unname(as.matrix(inputs$data))
  warnings <- character()
  expected <- tryCatch({
    arguments <- inputs
    if (fun == "qcc") arguments$plot <- FALSE
    value <- withCallingHandlers(do.call(getFromNamespace(fun, "qcc"), arguments),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      })
    if (fun == "qcc") value <- value$std.dev
    if (length(value) == 1L && is.na(value)) {
      list(status = if (is.nan(value)) "NaN" else "NA")
    } else if (length(value) == 1L && is.infinite(value)) {
      list(status = as.character(value))
    } else {
      list(status = "ok", value = unname(value))
    }
  }, error = function(e) list(status = "error", message = conditionMessage(e)))
  if (length(warnings)) expected$warnings <- I(warnings)
  names(inputs) <- chartr(".", "_", names(inputs))
  list(id = id, r_function = fun, input = inputs, expected = expected)
}

empty_row <- matrix(NA_real_, nrow = 1, ncol = 3)
mixed_empty <- rbind(c(1, 3, 2), empty_row, c(5, 7, NA))
chart_errors <- list(
  probe("range_n51_sigma", "qcc", type = "R", data = groups51, std.dev = 0.02),
  probe("range_n51_only_in_monitoring", "qcc", type = "R", data = small, newdata = groups51),
  probe("xbar_invalid_confidence", "qcc", type = "xbar", data = small, confidence.level = 0),
  probe("s_newsizes_mismatch", "qcc", type = "S", data = ragged, newdata = watch, newsizes = c(4, 5))
)
stopifnot(all(vapply(chart_errors, function(x) x$expected$status == "error", logical(1))))
estimation_probes <- list(
  probe("direct_scalar_size", "sd.xbar", data = ragged[2:3, ], sizes = 5L),
  probe("dispatch_scalar_size", "qcc", type = "xbar", data = ragged[2:3, ], sizes = 5L),
  probe("singleton_estimate", "sd.xbar", data = matrix(c(1, 2, 3, NA), nrow = 2)),
  probe("singleton_direct_numeric", "sd.xbar", data = 1:4, std.dev = 1.5),
  probe("singleton_dispatch_numeric", "qcc", type = "xbar", data = 1:4, std.dev = 1.5),
  probe("individual_mr_k3", "sd.xbar.one", data = viscosity, k = 3L),
  probe("individual_mr_k25", "sd.xbar.one", data = 1:30, k = 25L),
  probe("individual_mr_k26", "sd.xbar.one", data = 1:30, k = 26L),
  probe("individual_mr_singleton", "sd.xbar.one", data = 4),
  probe("individual_sd_singleton", "sd.xbar.one", data = 4, std.dev = "SD"),
  probe("individual_mr_missing", "sd.xbar.one", data = c(0, NA, 2)),
  probe("individual_sd_missing", "sd.xbar.one", data = c(0, NA, 2), std.dev = "SD"),
  probe("individual_window_too_long", "sd.xbar.one", data = 1:3, k = 5L),
  probe("range_method_rejected", "sd.R", data = trial[1:2, ], std.dev = "MVLUE-SD"),
  probe("s_method_rejected", "sd.S", data = trial[1:2, ], std.dev = "MVLUE-R"),
  probe("range_all_missing", "sd.R", data = empty_row),
  probe("range_mvlue_all_missing", "sd.R", data = empty_row, std.dev = "MVLUE-R"),
  probe("range_mixed_empty", "sd.R", data = mixed_empty),
  probe("range_mvlue_mixed_empty", "sd.R", data = mixed_empty, std.dev = "MVLUE-R"),
  probe("s_mixed_empty", "sd.S", data = mixed_empty),
  probe("s_mvlue_mixed_empty", "sd.S", data = mixed_empty, std.dev = "MVLUE-SD"),
  probe("rmsdf_mixed_empty", "sd.xbar", data = mixed_empty, std.dev = "RMSDF"),
  probe("numeric_mixed_empty", "sd.xbar", data = mixed_empty, std.dev = 1.5),
  probe("empty_and_singleton", "sd.xbar", data = rbind(empty_row, c(2, NA, NA))),
  probe("empty_beyond_range_table", "sd.xbar", data = rbind(1:26, rep(NA_real_, 26))),
  probe("range_limits_n50", "limits.R", center = 5, std.dev = 1, sizes = 50L, conf = 3),
  probe("range_limits_n51", "limits.R", center = 5, std.dev = 1, sizes = 51L, conf = 3),
  probe("range_probability_n51", "limits.R", center = 5, std.dev = 1, sizes = 51L, conf = 0.95)
)
for (n in c(25L, 26L, 50L, 51L)) {
  data <- rbind(seq_len(n), rev(seq_len(n)) * 2)
  at_size <- function(label, fun, ...) probe(paste0(label, "_n", n), fun, data = data, ...)
  estimation_probes <- c(estimation_probes, list(
    at_size("direct_xbar", "sd.xbar"),
    at_size("direct_range_mvlue", "sd.R", std.dev = "MVLUE-R"),
    at_size("direct_s", "sd.S"),
    at_size("dispatch_xbar", "qcc", type = "xbar")
  ))
  if (n <= 50L) {
    estimation_probes[[length(estimation_probes) + 1L]] <- at_size("dispatch_range", "qcc", type = "R")
  }
}

# Preserve qcc's actual range constants at their published precision.
range_table <- function(name) {
  values <- qcc::qcc.options(name)
  n <- which(!is.na(values))
  list(n = integers(n), values = numbers(values[n]))
}
c4_n <- c(2:51, 10000, 1e6, 1e9, 1e14, 1e14 + 1)
golden <- list(
  schema_version = 1L,
  reference = list(
    r_version = as.character(getRversion()), r_platform = R.version$platform,
    qcc_version = as.character(packageVersion("qcc")),
    jsonlite_version = as.character(packageVersion("jsonlite")), index_base = 1L,
    index_scope = "Calibration followed by monitoring; each rule retains qcc order.",
    run_length = qcc::qcc.options("run.length"), limit_columns = c("lcl", "ucl")
  ),
  constants = list(
    c4 = list(n = numbers(c4_n), values = numbers(qcc:::.qcc.c4(c4_n))),
    d2 = range_table("exp.R.unscaled"), d3 = range_table("se.R.unscaled")
  ),
  cases = cases, estimation_probes = estimation_probes, measurement_cases = measurement_cases,
  chart_errors = chart_errors, grouping_cases = grouping_cases, probability_edges = probability_edges,
  platform_sensitive_edges = platform_sensitive_edges,
  platform_sensitive_offset_edges = platform_sensitive_offset_edges,
  normal_quantiles = normal_quantiles, moving_range_edge = moving_range_edge,
  subgroup_range_edge = subgroup_range_edge, grouped_sd_edges = grouped_sd_edges,
  sample_sd_edge = sample_sd_edge
)
json <- jsonlite::toJSON(golden, digits = NA, auto_unbox = TRUE, matrix = "rowmajor",
                         na = "null", null = "null", pretty = TRUE)
dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
writeLines(json, con = output, useBytes = TRUE)
cat(sprintf("Wrote %d chart cases, %d chart errors, %d grouping cases and %d qcc %s probes to %s\n",
            length(cases) + length(measurement_cases), length(chart_errors), length(grouping_cases),
            length(estimation_probes), golden$reference$qcc_version, output))
