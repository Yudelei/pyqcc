# Run with Rscript --vanilla scripts/generate_oc_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
Sys.setenv(LANGUAGE = "en")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests/fixtures/oc_golden.json")

# R's exported OC functions unconditionally draw their results.
pdf(NULL)
data("pistonrings", package = "qcc")
data("orangejuice", package = "qcc")
data("circuit", package = "qcc")
data("pcmanufact", package = "qcc")
rings <- with(subset(pistonrings, trial), qcc.groups(diameter, sample))[1:5, ]
juice <- subset(orangejuice, trial)[1:10, ]
boards <- subset(circuit, trial)
chart_input <- list()
fitted <- list()
chart <- function(id, kind, data, ...) {
  params <- list(data = data, ...)
  fitted[[id]] <<- suppressWarnings(do.call(qcc, c(params, list(type = kind, plot = FALSE))))
  if (is.null(dim(data))) params$data <- I(data)
  if (!is.null(params$newdata) && is.null(dim(params$newdata))) params$newdata <- I(params$newdata)
  names(params) <- gsub("\\.", "_", names(params))
  chart_input[[id]] <<- list(chart_type = kind, input = params)
  if (!is.null(params$confidence_level)) {
    chart_input[[id]]$confidence_hex <<- sprintf("%a", params$confidence_level)
  }
}
chart("means", "xbar", rings)
chart("mean_probability", "xbar", rings, confidence.level = .93)
chart("ranges", "R", rings)
chart("range_probability", "R", rings, confidence.level = .97)
chart("range_extreme_confidence", "R", rings, confidence.level = 1 - 2^-53)
chart("sds", "S", rings)
chart("sd_probability", "S", rings, confidence.level = .934)
chart("p", "p", juice$D, sizes = juice$size)
chart("np", "np", juice$D, sizes = juice$size, confidence.level = .98)
chart("p_monitor", "p", juice$D, sizes = juice$size, newdata = c(6, 9), newsizes = c(75, 250))
chart("np_limits", "np", c(4, 3), sizes = 12, limits = rbind(c(1.4, 8.8), c(2.3, 7.1)))
chart("c", "c", boards$x)
chart("u", "u", pcmanufact$x, sizes = 9.5)
chart("u_limits", "u", c(1, 4), sizes = 4, limits = rbind(c(.51, 1.29), c(.75, .9)))
chart("c_single_grid", "c", c(0, 0))
chart("c_plateau", "c", 1:5, center = 2175, std.dev = sqrt(2175), limits = c(1797, 2553))
chart("variable", "xbar", rbind(c(.1, .4, NA), c(1.4, .3, 3)))
chart("individual", "xbar.one", c(2, 3, 5, 6))
chart("geometric", "g", c(1, 5, 3), confidence.level = .95)

cases <- list()
record <- function(id, key, ...) {
  params <- list(...)
  chart <- fitted[[key]]
  notes <- character()
  result <- tryCatch(withCallingHandlers(do.call(oc.curves, c(list(chart), params)),
    warning = function(w) { notes <<- c(notes, conditionMessage(w)); invokeRestart("muffleWarning") }),
    error = identity)
  if (!is.null(params$c)) { params$grid <- params$c; params$c <- NULL }
  entry <- list(id = id, chart = key, params = params)
  if (inherits(result, "error")) {
    entry$error <- conditionMessage(result)
  } else {
    if (is.matrix(result)) {
      grid <- as.numeric(rownames(result))
      sizes <- as.numeric(sub("n=", "", colnames(result), fixed = TRUE))
      beta <- unname(result)
    } else {
      grid <- as.numeric(names(result))
      sizes <- unique(chart$sizes)
      beta <- unname(matrix(result, ncol = 1))
      entry$peak_index <- which.max(result)
    }
    entry$expected <- list(grid = I(grid), n = I(sizes), beta = beta)
    entry$discrete_warning <- any(grepl("discreteness", notes))
  }
  cases[[length(cases) + 1L]] <<- entry
}
record("default_xbar", "means")
record("xbar_signed_shifts", "means", n = c(4, 2, 4), c = c(-2, -.1, 0, 1, 5), nsigmas = 2.1)
record("xbar_probability", "mean_probability", n = 5, c = c(0, .25, 1.75, 4))
record("default_range", "ranges")
record("range_last_table_row", "ranges", n = c(2, 6, 25), c = c(1, 1.25, 3, 9))
record("range_zero_scale", "ranges", n = c(2, 25), c = c(-1, 0, 1))
record("range_probability_above_table", "range_probability", n = c(2, 26), c = c(1, 1.25, 3, 9))
record("range_probability_to_sigma", "range_probability", n = 3, c = c(1, 2, 4), nsigmas = 1.8)
record("range_positive_tail_rounds_away", "range_extreme_confidence", n = c(2, 5, 26), c = c(1, 3))
record("range_sigma_size_error", "ranges", n = 26)
record("default_s", "sds")
record("s_probability", "sd_probability", n = c(2, 16, 29), c = c(.4, 1, 1.5, 3))
record("s_sigma_override", "sds", n = c(5, 3), c = c(1, 1.5, 4), nsigmas = 1.85)
record("s_zero_scale", "sds", n = c(2, 25), c = c(-1, 0, 1))
for (id in c("p", "np", "p_monitor", "np_limits", "c", "u", "u_limits", "c_single_grid", "c_plateau"))
  record(paste0("attribute_", id), id)
record("attribute_ignores_sigma_override", "c", nsigmas = 1.25)
record("variable_sizes_error", "variable")
record("individual_error", "individual")
record("geometric_error", "geometric")
invisible(dev.off())
jsonlite::write_json(list(reference = list(r_version = as.character(getRversion()), qcc_version = "2.7"),
  charts = chart_input, cases = cases), output, pretty = TRUE, digits = NA, na = "null", auto_unbox = TRUE)
