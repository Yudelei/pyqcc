# Run with Rscript --vanilla generate_capability_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
Sys.setenv(LANGUAGE = "en")
args <- commandArgs(trailingOnly = TRUE)
path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(path)))
output <- if (length(args)) args[[1]] else file.path(root, "tests/fixtures/capability_golden.json")

# The returned table omits the plotted series. Capture the actual local
# variables at return from the installed function, on a file-free PDF device.
pdf(NULL)
suppressMessages(trace("process.capability", where = asNamespace("qcc"), print = FALSE,
  exit = quote(assign(".capability_geometry", list(bin_edges = I(h$breaks),
    bin_density = I(h$density), curve_x = xx, curve_density = dx, has_target = has.target),
    envir = .GlobalEnv))))

number <- function(x) {
  if (is.infinite(x)) if (x > 0) "Inf" else "-Inf" else unname(as.numeric(x))
}
py_names <- function(args) { names(args) <- chartr(".", "_", names(args)); args }
record <- function(id, type, data, spec, fit = list(), options = list()) {
  obj <- do.call(qcc::qcc, c(list(data = data, type = type, plot = FALSE), fit))
  # restore.par normally registers its own on.exit handler, replacing the trace.
  cap <- do.call(qcc::process.capability, c(list(object = obj, spec.limits = spec,
                                                print = FALSE, restore.par = FALSE), options))
  indices <- cap$indices
  keys <- c("cp", "cpl", "cpu", "cpk", "cpm")
  points <- setNames(lapply(indices[, 1L], number), keys)
  cis <- setNames(lapply(seq_along(keys), function(i) unname(lapply(indices[i, 2:3], number))), keys)
  expected <- c(list(nobs = cap$nobs, center = cap$center, std_dev = cap$std.dev,
    target = cap$target, spec_limits = I(unname(cap$spec.limits)),
    observed_tails = I(unname(cap$obs)), expected_tails = I(unname(cap$exp)),
    confidence_intervals = cis), points, .capability_geometry)
  list(id = id, chart = type, data = unname(data), fit = py_names(fit),
       spec_limits = I(spec), options = py_names(options), expected = expected)
}

data("pistonrings", package = "qcc")
rings <- with(subset(pistonrings, trial), qcc.groups(diameter, sample))
ragged <- rings[1:6, 1:4]
ragged[3, 3:4] <- NA
v <- c(33.75, 33.05, 34.00, 33.81, 33.46, 34.02, 33.68, 33.27,
       33.49, 33.20, 33.62, 33.00, 33.54, 33.12, 33.84)
cases <- list(
  record("pistonrings", "xbar", rings, c(73.95, 74.05)),
  record("calibration_only_ragged", "xbar", ragged, c(73.99, 74.015),
         list(newdata = matrix(c(-60, -30, 20, 40), nrow = 1))),
  record("overrides", "xbar", ragged, c(73.97, 74.025),
         list(center = 74.009, nsigmas = 2.5),
         list(std.dev = 0.031, target = 74.017, nsigmas = 4, confidence.level = 0.90)),
  record("viscosity_individuals", "xbar.one", v, c(33.00, 34.02)),
  record("lower_only", "xbar.one", v, c(33.25, NA_real_)),
  record("upper_only_target", "xbar.one", v, c(NA_real_, 33.70), options = list(target = 33.5)),
  record("upper_only_implicit_target", "xbar.one", v, c(NA_real_, 33.70)),
  record("negative_index", "xbar.one", v, c(33.8, 34.2), options = list(target = 34)),
  record("constant_with_known_sigma", "xbar.one", rep(4, 12), c(0, 8), list(std.dev = 1)),
  record("zero_sigma", "xbar.one", rep(1, 4), c(0, 2)),
  record("boundary_hits", "xbar.one", c(-1, 0, 0, 1, 2, 3), c(0, 2), list(center=0, std.dev=1)),
  record("explicit_sigma_probability_chart", "xbar.one", v, c(33.25, 33.7),
         fit = list(confidence.level = 0.99), options = list(nsigmas = 3)),
  record("confidence_zero", "xbar.one", c(-2, -1, 1, 2), c(-3, 4),
         options = list(confidence.level = 0)),
  record("confidence_one", "xbar.one", c(-2, -1, 1, 2), c(-3, 4),
         options = list(confidence.level = 1)),
  record("near_constant_large_origin", "xbar.one", 1e15 + c(0, 0.25, 0.25, 0.5),
         1e15 + c(-1, 1), fit = list(std.dev = 0.25)),
  suppressWarnings(record("reversed_limits", "xbar.one", c(-2, -1, 1, 2), c(3, -2),
                          fit = list(std.dev = 1)))
)
suppressMessages(untrace("process.capability", where = asNamespace("qcc")))
one <- qcc(12, type = "xbar.one", std.dev = 2, plot = FALSE)
singleton_error <- tryCatch({
  process.capability(one, c(2, 13), print = FALSE)
  NULL
}, error = conditionMessage)
stopifnot(is.character(singleton_error))
invisible(dev.off())
# R's pretty() expands the grid by a full bin near this negative endpoint.
near_minus_one <- seq(-1, -.9999999999, length.out = 4)
h <- hist(near_minus_one, breaks = "scott", plot = FALSE)
scott_edge <- list(data_hex = sprintf("%a", near_minus_one), breaks_hex = sprintf("%a", h$breaks),
                   counts = I(h$counts), density = I(h$density))
jsonlite::write_json(list(reference = list(qcc_version = as.character(packageVersion("qcc")),
    r_version = as.character(getRversion())), cases = cases,
    singleton_error = singleton_error, scott_edge = scott_edge), output,
    pretty = TRUE, auto_unbox = TRUE, na = "null", digits = 17)
