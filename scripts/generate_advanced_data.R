# Run with Rscript --vanilla scripts/generate_advanced_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests", "fixtures", "advanced_golden.json")

numbers <- function(x) {
  x <- as.numeric(x)
  # JSON null denotes missing values. Preserve genuine infinite control limits.
  if (any(is.infinite(x))) return(lapply(x, function(v) if (is.infinite(v)) as.character(v) else v))
  I(x)
}
indices <- function(x) I(as.integer(x))
record <- function(id, type, data, ...) {
  input <- list(data = unname(as.matrix(data)), ...)
  if (!is.null(input$newdata)) input$newdata <- unname(as.matrix(input$newdata))
  # qcc recycles the sizes of mixed individual/matrix inputs, with a warning.
  fit <- suppressWarnings(do.call(getFromNamespace(type, "qcc"), c(input, list(plot = FALSE))))
  names(input) <- chartr(".", "_", names(input))
  names(input)[names(input) == "lambda"] <- "lambda_"
  expected <- list(statistics = numbers(fit$statistics), new_statistics = numbers(fit$newstats),
                   sizes = indices(fit$sizes), new_sizes = indices(fit$newsizes),
                   center = fit$center, std_dev = fit$std.dev)
  if (id == "mixed_singletons") expected$new_labels <- I(names(fit$newstats))
  if (type == "ewma") {
    expected <- c(expected, list(x = indices(fit$x), y = numbers(fit$y), sigma = numbers(fit$sigma),
                                lcl = numbers(fit$limits[,1]), ucl = numbers(fit$limits[,2]),
                                lambda_ = fit$lambda, nsigmas = fit$nsigmas,
                                violations = indices(fit$violations)))
  } else {
    expected <- c(expected, list(pos = numbers(fit$pos), neg = numbers(fit$neg),
                                head_start = fit$head.start, decision_interval = fit$decision.interval,
                                se_shift = fit$se.shift,
                                violations = lapply(fit$violations, indices)))
  }
  list(id = id, chart_type = type, input = input, expected = expected)
}

data(pistonrings, package = "qcc")
rings <- with(pistonrings, qcc.groups(diameter, sample))
ragged <- matrix(c(2, 3, NA, 1, 2, 3, 3, 5, NA, 4, 2, 1), ncol = 3, byrow = TRUE)
monitor <- matrix(c(9, 8, NA, 7, 9, 8), ncol = 3, byrow = TRUE)
large <- matrix(seq_len(78) / 10, ncol = 26, byrow = TRUE)

cases <- list()
for (type in c("ewma", "cusum")) {
  cases <- c(cases, list(
    record("pistonrings", type, rings[1:25, ], newdata = rings[26:40, ]),
    record("individuals", type, c(1.02, 1.11, 0.93, 1.03, 1.09), newdata = c(3, 4, 3, -4, -7)),
    record("variable_sizes", type, ragged, newdata = monitor, std.dev = "MVLUE-SD"),
    record("summarized", type, c(1, 2, 4), sizes = c(5, 8, 3), center = 1.5, std.dev = 0.75,
           newdata = c(5, -4), newsizes = c(3, 10)),
    record("large_subgroup_default", type, large),
    record("single_point", type, 4, center = 0, std.dev = 1),
    record("missing_observation", type, c(1, 2, 3), newdata = c(3, NA_real_, 7),
           center = 2, std.dev = 1),
    record("mixed_singletons", type, matrix(c(1, 2, NA, 3), nrow = 2),
           newdata = matrix(1:6, nrow = 2), std.dev = 1, center = 0)
  ))
}
cases <- c(cases, list(
  record("custom_ewma", "ewma", ragged, lambda = 0.35, nsigmas = 1.75, newdata = monitor),
  record("lambda_zero", "ewma", c(-1, 1), center = 0, std.dev = 1, lambda = 0),
  record("negative_lambda", "ewma", c(1, 2, 4, 7), center = 0, std.dev = 1, lambda = -0.2),
  record("strict_control_limits", "ewma", c(-1, 1, 1 + 1e-12), newdata = -1 - 1e-12,
         center = 0, std.dev = 1, lambda = 1, nsigmas = 1),
  record("nonzero_head_start", "cusum", ragged, head.start = 0.75, decision.interval = 2,
         se.shift = 1.5, newdata = monitor),
  record("strict_bounds", "cusum", c(2, 0), center = 0, std.dev = 1, newdata = c(1, -2, -1),
         decision.interval = 2, se.shift = 0),
  record("zero_variance", "cusum", c(0, 0, 0), center = 0, std.dev = 0),
  record("zero_variance", "ewma", c(0, 0, 0), newdata = 1, center = 0, std.dev = 0)
))

# Store binary64 observations exactly. R's fourth-power shortcut affects the
# second EWMA limit, particularly when lambda is close to zero.
edge_cases <- function(w, point, neighbors) {
  z <- rep(0, point - 1L)
  ref <- ewma(z, newdata = 0, center = 0, std.dev = 1, lambda = w, plot = FALSE)
  upper <- tail(ref$limits[,2], 1L)
  x <- upper / w
  # x is positive and normal in the selected cases.
  delta <- if (neighbors) 2^(floor(log2(x)) - 52) else 1e-12 / w
  lapply(c(-1, 1), function(side) lapply(if (neighbors) -1:1 else c(-1, 1), function(j) {
    value <- side * (x + j * delta)
    fit <- ewma(z, newdata = value, center = 0, std.dev = 1, lambda = w, plot = FALSE)
    list(lambda_ = w, point = point, value_hex = sprintf("%a", value),
         y_hex = sprintf("%a", tail(fit$y, 1L)),
         ucl_hex = sprintf("%a", tail(fit$limits[,2], 1L)),
         lcl_hex = sprintf("%a", tail(fit$limits[,1], 1L)),
         neighbors = neighbors, violations = indices(fit$violations))
  }))
}
edges <- unlist(lapply(c(0.1, 0.2, 1e-8, 1e-16), edge_cases, point = 2L, neighbors = TRUE),
                recursive = FALSE)
edges <- c(unlist(edges, recursive = FALSE),
           unlist(edge_cases(1e-3, 16L, FALSE), recursive = FALSE))

writeLines(jsonlite::toJSON(list(qcc_version = as.character(packageVersion("qcc")),
                                 index_base = 1L, cases = cases, ewma_edges = edges),
                            pretty = TRUE, auto_unbox = TRUE, na = "null", digits = NA),
           output, useBytes = TRUE)
