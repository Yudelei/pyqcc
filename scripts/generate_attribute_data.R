# Run with Rscript --vanilla scripts/generate_attribute_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests", "fixtures", "attribute_golden.json")
Sys.setenv(LANGUAGE = "en")

record <- function(id, type, data, ..., run_length = NULL) {
  inputs <- list(data = data, ...)
  call <- c(inputs, list(type = type, plot = FALSE))
  if (!is.null(run_length)) {
    inputs$run_length <- run_length
    call$rules <- function(object) shewhart.rules(object, run.length = run_length)
  }
  diagnostic <- character()
  fit <- tryCatch(withCallingHandlers(do.call(qcc, call), warning = function(w) {
    diagnostic <<- c(diagnostic, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) e)
  inputs$data <- unname(as.matrix(inputs$data))
  if (!is.null(inputs$newdata)) inputs$newdata <- unname(as.matrix(inputs$newdata))
  names(inputs) <- chartr(".", "_", names(inputs))
  case <- list(id = id, chart_type = type, input = inputs)
  if (!is.null(call$confidence.level)) case$confidence_hex <- sprintf("%a", call$confidence.level)
  if (!is.null(call$center)) case$center_hex <- sprintf("%a", call$center)
  if (length(diagnostic)) case$warnings <- I(diagnostic)
  if (inherits(fit, "error")) {
    case$error <- conditionMessage(fit)
  } else {
    case$expected <- list(statistics = I(as.numeric(fit$statistics)),
                          new_statistics = I(as.numeric(fit$newstats)),
                          sizes = I(as.numeric(fit$sizes)), new_sizes = I(as.numeric(fit$newsizes)),
                          center = unname(fit$center), std_dev = unname(fit$std.dev),
                          limits = unname(fit$limits), nsigmas = fit$nsigmas,
                          confidence_level = fit$confidence.level,
                          violations = list(beyond_limits = I(as.integer(fit$violations$beyond.limits)),
                                            violating_runs = I(as.integer(fit$violations$violating.runs))))
  }
  case
}

data(orangejuice, package = "qcc")
data(circuit, package = "qcc")
data(pcmanufact, package = "qcc")
orange_trial <- orangejuice[orangejuice$trial, ]
orange_watch <- orangejuice[!orangejuice$trial, ]
circuit_trial <- circuit[circuit$trial, ]
circuit_watch <- circuit[!circuit$trial, ]
z <- c(0, 2, 4, 8)
n <- c(5, 12, 7, 10)
cases <- list(
  record("orangejuice_np_probability", "np", orange_trial$D, sizes = orange_trial$size,
         newdata = orange_watch$D, newsizes = orange_watch$size, confidence.level = 0.90),
  record("orangejuice_p_clipped", "p", orange_trial$D, sizes = orange_trial$size,
         newdata = orange_watch$D, newsizes = orange_watch$size, nsigmas = 9),
  record("circuit_probability", "c", circuit_trial$x, newdata = circuit_watch$x,
         nsigmas = 2, confidence.level = 0.95),
  record("pcmanufact_probability_monitoring", "u", pcmanufact$x[1:12], sizes = pcmanufact$size[1:12],
         newdata = pcmanufact$x[13:20], newsizes = pcmanufact$size[13:20], confidence.level = 0.95),
  record("p_constant_probability_error", "p", z, sizes = 10, confidence.level = .95),
  record("p_two_constant_groups_probability", "p", c(0, 6), sizes = 10, confidence.level = .95),
  record("np_recycled_center", "np", z, sizes = n, newdata = c(1, 9, 0),
         newsizes = c(8, 12, 5), run_length = 2L),
  record("np_recycled_center_probability", "np", z, sizes = n, newdata = c(1, 9, 0),
         newsizes = c(8, 12, 5), confidence.level = .90),
  record("np_constant_calibration_variable_monitoring", "np", z, sizes = 10,
         newdata = c(0, 2, 11), newsizes = c(4, 6, 12), nsigmas = 1.5),
  record("np_vector_specified", "np", z, sizes = n, center = c(1, 3, 2, 4),
         std.dev = c(3, 9, 8, 7), confidence.level = .95),
  record("p_degenerate_zero", "p", rep(0, 4), sizes = n, newdata = 1, newsizes = 3,
         confidence.level = .99),
  record("p_degenerate_one", "p", n, sizes = n, newdata = 1, newsizes = 3, confidence.level = .8),
  record("np_bernoulli_ties", "np", c(0, 1, 0, 1), sizes = 1, center = .75, confidence.level = .5),
  record("np_near_one_confidence", "np", c(50, 45, 55, 50), sizes = 100,
         confidence.level = 1 - 2^-53),
  record("c_distinct_constant_exposures_each_phase", "c", c(3, 0, 1), sizes = 8,
         newdata = c(1, 7), newsizes = 2, std.dev = 100, center = 1.5),
  record("c_degenerate_zero", "c", c(0, 0), newdata = c(0, 1), confidence.level = .99),
  record("u_fractional_exposure", "u", c(1, 2, 7), sizes = c(.5, 1.25, 3),
         newdata = c(0, 5), newsizes = c(1.25, 1.5), confidence.level = .95),
  record("p_zero_exposure", "p", c(0, 1, 2), sizes = c(0, 4, 6)),
  record("u_missing_monitor", "u", z, sizes = n, newdata = c(NA_real_, 2), newsizes = 5),
  record("np_all_column_major", "np", matrix(c(1, 3, 0, 4), nrow = 2), sizes = c(10, 20),
         newdata = matrix(c(4, 1, 3, 2), nrow = 2), newsizes = c(5, 11)),
  record("u_fixed_bounds", "u", z, sizes = n, center = .5, std.dev = 4,
         newdata = c(3, 0), newsizes = c(3, 4), limits = c(.1, .9), run_length = 2L),
  record("c_invalid_calibration", "c", z, sizes = n),
  record("c_invalid_monitor", "c", z, sizes = 4, newdata = c(0, 7), newsizes = c(5, 6)),
  record("p_missing_sizes", "p", z),
  record("np_missing_newsizes", "np", z, sizes = n, newdata = c(2, 4)),
  record("u_mismatched_sizes", "u", z, sizes = n[1:3]),
  record("p_mismatched_newsizes", "p", z, sizes = n, newdata = 2, newsizes = c(1, 2))
)
for (type in c("p", "np", "c", "u")) {
  sizes <- if (type == "c") rep(10, 4) else n
  fixed <- if (type %in% c("p", "u")) .7 else 3
  cases[[length(cases) + 1L]] <- record(paste0(type, "_known_sigma"), type, z,
      sizes = sizes, center = fixed, std.dev = 99, nsigmas = 4)
}
for (conf in c(3, .95)) {
  cases[[length(cases) + 1L]] <- record(paste0("np_equal_sizes_vector_center_", conf),
      "np", c(2, 3, 2), sizes = 10, center = c(1, 9, 6), newdata = 1, newsizes = 10,
      confidence.level = conf)
}
cases <- c(cases, list(
  # Invert real R CDF jumps. Even a one-count discrepancy changes these signals.
  record("np_lower_jump", "np", c(7, 8), sizes = 15, confidence.level = .88153076171875,
         newdata = c(4, 3, 10, 11), newsizes = 15),
  record("np_upper_jump", "np", c(14, 16), sizes = 30, confidence.level = .9947771206498146,
         newdata = c(7, 6, 22, 23), newsizes = 30),
  record("np_toms_beta_reduction", "np", c(29, 30, 31), sizes = 52,
         center = 52 * .5674563909415156, confidence.level = 1 - 2 * .3930238856237252),
  record("np_toms_beta_scaling", "np", c(11, 12, 13), sizes = 31,
         center = 31 * .20574951148591936, confidence.level = 1 - 2 * .015860351454558108),
  record("np_toms_beta_asymptotic_lower", "np", c(21393, 21394, 21395), sizes = 57249,
         center = 57249 * .375, confidence.level = 0x1.e7a932231dcecp-2),
  record("np_toms_beta_asymptotic_upper", "np", c(45171, 45172, 45173), sizes = 55532,
         center = 55532 * .8125, confidence.level = 0x1.bb94656395c92p-2),
  record("c_poisson_gamma_jump", "c", c(287, 288, 289), center = 268.9648782697435,
         confidence.level = 2 * .8824262260402571 - 1),
  record("c_poisson_upper_jump", "c", c(195, 196, 197), center = 187.87371161268007,
         confidence.level = 2 * .7378390222751519 - 1),
  record("c_poisson_lower_jump", "c", c(23, 24, 25), center = 31.734926971875904,
         confidence.level = 1 - 2 * .09553402420192433)
))
# Both tails around integer-valued CDF jumps, including small gamma arguments,
# large-shape approximations and R's coarse search for very large counts.
probe <- function(p, mu, upper) {
  list(p = sprintf("%a", p), mean = sprintf("%a", mu), upper = upper,
       quantile = sprintf("%a", qpois(p, mu, lower.tail = !upper)))
}
poisson_probes <- list()
for (mu in c(.18712247581023017, .8380877768361495, 1, 31.734926971875904, 268.9648782697435, 1e5)) {
  for (upper in c(FALSE, TRUE)) {
    prob <- ppois(floor(mu), mu, lower.tail = !upper)
    target <- prob / (1 + if (upper) 8 * .Machine$double.eps else -8 * .Machine$double.eps)
    step <- 2^(floor(log2(target)) - 52)
    for (p in target + c(-1, 0, 1)*step)
      poisson_probes[[length(poisson_probes) + 1L]] <- probe(p, mu, upper)
  }
}
for (mu in c(0, 1.5, 1e16, 1e20)) {
  for (p in c(0, .95, 1 - 2^-53, 1))
    poisson_probes[[length(poisson_probes) + 1L]] <- probe(p, mu, FALSE)
}
out <- list(reference = list(r_version = as.character(getRversion()), r_platform = R.version$platform,
                            qcc_version = as.character(packageVersion("qcc")), index_base = 1),
            cases = cases, poisson_probes = poisson_probes)
jsonlite::write_json(out, output, pretty = TRUE, digits = NA, auto_unbox = TRUE, null = "null", na = "null")
