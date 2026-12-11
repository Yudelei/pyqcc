# Run with Rscript --vanilla scripts/generate_dispersion_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
Sys.setenv(LANGUAGE = "en")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests/fixtures/dispersion_golden.json")

# Capture the intermediate variances of the fitted model directly. R's
# returned one-row table contains only their ratio, the statistic and p-value.
suppressMessages(trace("qcc.overdispersion.test", where = asNamespace("qcc"),
  print = FALSE, exit = quote({
    if (exists("theor.var", inherits = FALSE)) {
      assign(".variances", c(observed = obs.var, theoretical = theor.var),
             envir = .GlobalEnv)
    }
  })))
number <- function(x) {
  if (is.infinite(x)) as.character(x) else unname(as.numeric(x))
}
record <- function(id, x, ...) {
  inputs <- c(list(x = I(x)), list(...))
  if (!is.null(inputs$size)) inputs$size <- I(inputs$size)
  result <- tryCatch(do.call(qcc::qcc.overdispersion.test, inputs), error = identity)
  if (any(is.infinite(x))) inputs$x <- lapply(x, number)
  if (inherits(result, "error")) {
    return(list(id = id, input = inputs, error = conditionMessage(result)))
  }
  expected <- list(distribution = sub(" data$", "", rownames(result)),
                   n = length(x), df = length(x) - 1L,
                   observed_variance = number(.variances["observed"]),
                   theoretical_variance = number(.variances["theoretical"]),
                   variance_ratio = number(result[1, 1]), statistic = number(result[1, 2]),
                   p_value = number(result[1, 3]))
  list(id = id, input = inputs, expected = expected)
}

data("orangejuice", package = "qcc")
data("circuit", package = "qcc")
trial <- subset(orangejuice, trial)
cases <- list(
  record("orangejuice_trial", trial$D, size = trial$size),
  record("circuit_trial", circuit$x[circuit$trial]),
  record("varying_sizes", c(0, 3, 6, 1), size = c(5, 9, 25, 20)),
  record("poisson_with_unused_sizes", c(1, 2, 4), size = c(3, NA, 5), type = "po"),
  record("binomial_prefix", c(0, 1, 2), size = c(4, 4, 4), type = "b"),
  record("constant_positive", rep(4, 5)),
  record("all_zero", c(0, 0, 0)),
  record("binomial_unit_probability", c(1, 3, 4), size = c(1, 3, 4)),
  record("zero_exposure", c(0, 1), size = c(0, 0)),
  record("missing_counts", c(NA, 4, 2)),
  record("missing_sizes", c(2, 4, 2), size = c(20, NA, 30)),
  record("negative_mean", c(-4, -5, -3)),
  record("singleton", 5),
  record("empty", numeric(0)),
  record("large_counts", 1e16 + c(0, 2, 2)),
  record("large_offset", 1e16 + c(0, 2, 4, 4, 8)),
  record("near_saturated_large_binomial", 1e16 + c(0, 0, 2), size = 1e16 + c(2, 0, 2)),
  record("binomial_sequential_sum_at_midpoint", c(1e20, 8192, 0), size = c(1e20, 8192, 1)),
  record("opposite_infinities", c(1, Inf, -Inf)),
  record("infinite_counts_and_na", c(1, Inf, NA_real_)),
  record("finite_variance_overflowing_sum_of_squares", 1e155 + c(0, 0, 2e154)),
  record("rounded_lower_tail", c(0, 0, 0, 0, 18)),
  record("lower_tail_rounds_to_one", c(0, 0, 0, 0, 30)),
  record("size_required", c(1, 2, 1), type = "binomial"),
  record("mismatched_sizes", c(1, 2, 3), size = 10),
  record("poisson_checks_sizes", c(1, 2), size = 8, type = "poisson"),
  record("unknown_type", c(1, 2, 1), type = "normal")
)
suppressMessages(untrace("qcc.overdispersion.test", where = asNamespace("qcc")))
jsonlite::write_json(list(reference = list(qcc_version = as.character(packageVersion("qcc")),
  r_version = as.character(getRversion())), cases = cases), output,
  pretty = TRUE, auto_unbox = TRUE, na = "null", digits = 17)
