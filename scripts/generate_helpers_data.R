# Direct calls to the 27 exported univariate helpers in qcc 2.7.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else "tests/fixtures/helpers_golden.json"
stopifnot(as.character(packageVersion("qcc")) == "2.7")
options(warn = -1)

record <- function(fun, id, ...) {
  input <- list(...)
  probe <- tryCatch(do.call(getExportedValue("qcc", fun), input), error = identity)
  names(input)[names(input) == "std.dev"] <- "std_dev"
  # Explicit vectors stay JSON arrays, even for a single observed statistic.
  numeric_vector <- function(x) I(as.numeric(x))
  expected <- if (inherits(probe, "error")) {
    list(error = TRUE)
  } else if (startsWith(fun, "stats.")) {
    list(statistics = numeric_vector(probe$statistics), center = numeric_vector(probe$center))
  } else if (startsWith(fun, "limits.")) {
    list(lcl = numeric_vector(probe[, 1]), ucl = numeric_vector(probe[, 2]))
  } else {
    list(std_dev = numeric_vector(probe))
  }
  list(id = paste(fun, id, sep = "/"), fun = fun, input = input, expected = expected)
}

groups <- rbind(c(1, 2, 3), c(4, 7, NA), c(3, 5, 9))
column <- matrix(c(.3, 2, .6), ncol = 1)
observations <- matrix(c(2, 4, 7, 1, 9, 5), nrow = 2)
counts <- c(2, 0, 5)
sizes <- c(8, 3, 12)
cases <- list()
add <- function(...) cases[[length(cases) + 1L]] <<- record(...)

for (type in c("xbar", "R", "S")) {
  fun <- paste0("stats.", type)
  add(fun, "infer", data = groups)
  add(fun, "scalar_size", data = groups, sizes = 3L)
  add(fun, "variable_size", data = groups, sizes = c(8, 2, 4))
  add(fun, "column_summaries", data = column, sizes = c(5, 2, 3))
  fun <- paste0("sd.", type)
  add(fun, "default", data = groups)
  add(fun, "weighted", data = groups, std.dev = if (type == "S") "MVLUE-SD" else "MVLUE-R")
  add(fun, "supplied_scalar", data = groups, std.dev = 1.25)
  add(fun, "singleton_error", data = column)
}
for (type in c("xbar.one", "g")) {
  add(paste0("stats.", type), "matrix_order", data = observations)
  add(paste0("stats.", type), "missing_observation", data = groups)
  add(paste0("sd.", type), "default", data = observations)
}
add("sd.xbar.one", "span_three", data = observations, k = 3)
add("sd.xbar.one", "sample_sd", data = observations, std.dev = "SD")
for (type in c("p", "np", "c", "u")) {
  for (fun in paste(c("stats", "sd"), type, sep = ".")) {
    add(fun, "scalar_size", data = counts, sizes = 12)
    add(fun, "equal_sizes", data = counts, sizes = rep(12, 3))
    add(fun, "varying_sizes", data = counts, sizes = sizes)
    add(fun, "column_major", data = observations, sizes = c(10, 20))
  }
}
add("stats.u", "fractional_exposure", data = counts, sizes = c(.5, 2, 1.25))
add("sd.c", "sizes_unused", data = counts)

for (type in c("xbar", "R", "S", "xbar.one", "p", "np", "c", "u", "g")) {
  fun <- paste0("limits.", type)
  center <- switch(type, p = .36, u = .8, g = 4, 2.7)
  for (conf in c(3, .95)) {
    add(fun, paste0("equal_", conf), center = center, std.dev = .8, sizes = rep(5, 3), conf = conf)
    add(fun, paste0("variable_", conf), center = center, std.dev = .8, sizes = c(5, 3, 7), conf = conf)
  }
  add(fun, "invalid_conf", center = center, std.dev = .8, sizes = 3, conf = 0)
}
for (type in c("xbar", "R", "S", "xbar.one")) {
  fun <- paste0("limits.", type)
  add(fun, "vector_parameters", center = c(1, 2, 3, 4), std.dev = c(.5, .7), sizes = c(3, 4, 3), conf = 2)
  add(fun, "vector_probability", center = c(1, 2, 3, 4), std.dev = c(.5, .7), sizes = c(3, 4, 3), conf = .9)
}
add("limits.R", "empty_lookup", center = 1, std.dev = 1, sizes = 0, conf = 3)
add("limits.R", "skip_zero", center = 1, std.dev = 1, sizes = c(3, 0, 5), conf = 3)
add("limits.R", "size_51_error", center = 1, std.dev = 1, sizes = 51, conf = 3)
add("limits.np", "vector_center_compact_quantile", center = c(3, 1, 4), sizes = c(8, 8), conf = .95)
add("limits.p", "vector_center_two_sizes", center = c(.2, .5, .7), sizes = c(4, 8), conf = 2)
add("limits.u", "vector_center_two_sizes", center = c(.5, 1, 2), sizes = c(.5, 3), conf = .95)
add("limits.g", "vector_center", center = c(1, 2, 7), conf = .95)
for (type in c("xbar", "R", "S")) {
  fun <- paste0("limits.", type)
  for (conf in c(.95, 3)) {
    add(fun, paste0("real_sizes_", conf), center = 2, std.dev = 1, sizes = c(.8, 2.5, 4), conf = conf)
    add(fun, paste0("na_sizes_", conf), center = 2, std.dev = 1, sizes = c(2, NA), conf = conf)
    add(fun, paste0("empty_sigma_", conf), center = 2, std.dev = numeric(), sizes = 3, conf = conf)
  }
}
add("limits.R", "exclude_table_positions", center = 2, std.dev = 1, sizes = -(1:47), conf = 3)
for (type in c("xbar", "R", "S", "xbar.one", "p", "np", "c", "u", "g")) {
  fun <- paste0("limits.", type)
  for (conf in c(.9, 3))
    add(fun, paste0("empty_center_", conf), center = numeric(), std.dev = 1, sizes = c(2, 5), conf = conf)
}

jsonlite::write_json(list(reference = list(qcc_version = "2.7"), cases = cases), out,
                     auto_unbox = TRUE, pretty = TRUE, digits = NA, na = "null")
