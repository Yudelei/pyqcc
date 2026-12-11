# Run with Rscript --vanilla scripts/generate_geometric_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests", "fixtures", "geometric_golden.json")
Sys.setenv(LANGUAGE = "en")

record <- function(id, data, ..., run_length = 7L) {
  inputs <- list(data = data, ...)
  rules <- function(object) shewhart.rules(object, run.length = run_length)
  call <- c(inputs, list(type = "g", rules = rules, plot = FALSE))
  warnings <- character()
  fit <- tryCatch(withCallingHandlers(do.call(qcc, call), warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) e)
  inputs$data <- unname(as.matrix(inputs$data))
  if (!is.null(inputs$newdata)) inputs$newdata <- unname(as.matrix(inputs$newdata))
  names(inputs) <- chartr(".", "_", names(inputs))
  inputs$run_length <- run_length
  case <- list(id = id, input = inputs, warnings = I(warnings))
  if (!is.null(inputs$confidence_level)) case$confidence_hex <- sprintf("%a", inputs$confidence_level)
  if (!is.null(inputs$center)) case$center_hex <- sprintf("%a", inputs$center)
  if (inherits(fit, "error")) {
    case$error <- conditionMessage(fit)
  } else {
    case$expected <- list(statistics = I(as.numeric(fit$statistics)),
                          new_statistics = I(as.numeric(fit$newstats)),
                          sizes = I(as.numeric(fit$sizes)), new_sizes = I(as.numeric(fit$newsizes)),
                          center = unname(fit$center), std_dev = unname(fit$std.dev),
                          nsigmas = fit$nsigmas, confidence_level = fit$confidence.level,
                          # Hex strings preserve infinity, missingness and exact integer jumps.
                          limits_hex = matrix(sprintf("%a", fit$limits), ncol = 2),
                          violations = list(beyond_limits = I(as.integer(fit$violations$beyond.limits)),
                                            violating_runs = I(as.integer(fit$violations$violating.runs))))
  }
  case
}

data(circuit, package = "qcc")
# Each waiting count ends with a batch containing at least 20 defects.
waits <- diff(which(circuit$x >= 20))
cases <- list(
  record("circuit_batch_waits", waits[1:12], newdata = waits[13:length(waits)]),
  record("circuit_batch_waits_probability", waits[1:12], nsigmas = 2,
         confidence.level = .95, newdata = waits[13:length(waits)]),
  record("fractional_sizes_ignored", c(2, 4, 3), sizes = c(.5, 0, 99),
         newdata = c(1, 15), newsizes = c(12, 21), confidence.level = .9),
  record("column_major", matrix(c(2, 1, 8, 3), 2),
         newdata = matrix(c(1, 5, 10, 2), 2), confidence.level = .90),
  record("known_sigma_unused_by_limits", c(2, 4, 8), center = 3,
         std.dev = 100, newdata = c(1, 8, 12), nsigmas = 1.25),
  record("vector_center", c(8, 10, 3), center = c(8, 20, 10),
         newdata = c(1, 55, 9), confidence.level = .5),
  record("p_one_exact_jumps", rep(1, 4), newdata = c(0, 1), confidence.level = .95),
  record("positive_lower_limit", c(20, 30, 15, 14), center = 20, confidence.level = .5),
  record("qgeom_left_continuity", c(1, 2, 3, 2), center = 2, confidence.level = .75 + 1e-14),
  record("qgeom_resolved_next_jump", c(1, 2, 3, 2), center = 2, confidence.level = .75 + 1e-12),
  # At these integer CDF jumps one ULP in log1p(-1 / center) changes the signal.
  record("qgeom_large_center_jump", c(200000, 200001, 200002), center = 100000.1871035553,
         confidence.level = .7293338340521065),
  record("qgeom_small_probability_jump", c(100000000, 100000001), center = 100000000.19394393,
         confidence.level = .26424112726653903),
  record("rounded_upper_tail", c(1, 2, 3, 2), center = 2, confidence.level = 1 - 2^-53),
  record("specified_limits_ties_and_runs", c(1, 2, 4, 4), newdata = c(4, 5, 6, 1),
         center = 3, limits = c(1, 5), run_length = 3L),
  record("missing_calibration", c(2, NA_real_, 3), newdata = 2),
  record("invalid_geometric_probability", c(0, 1, 0), confidence.level = .95),
  record("bad_sizes_length", c(1, 2, 3), sizes = 1:2),
  record("bad_newsizes_length", c(1, 2), newdata = c(1, 4), newsizes = 1:3),
  record("invalid_conf", c(1, 2), confidence.level = 0)
)
out <- list(reference = list(qcc_version = as.character(packageVersion("qcc")),
                             r_version = as.character(getRversion()), index_base = 1),
            cases = cases)
jsonlite::write_json(out, output, pretty = TRUE, digits = NA, auto_unbox = TRUE, null = "null", na = "null")
