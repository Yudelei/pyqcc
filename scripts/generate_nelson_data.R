# Rebuild the Nelson reference with Rscript --vanilla scripts/generate_nelson_data.R.
# qcc 2.7 supplies the chart fits. The eight predicates below are an independent
# whole-window reference for the Python extension, not qcc::shewhart.rules.
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
output <- if (length(args)) args[[1]] else file.path(root, "tests/fixtures/nelson_golden.json")

signals <- function(stat, center, sigma) {
  z <- (stat - center) / sigma
  ends <- function(series, width, test) {
    keep <- function(i) {
      if (i < width) return(FALSE)
      window <- series[seq.int(i - width + 1L, i)]
      all(is.finite(window)) && test(window)
    }
    I(which(vapply(seq_along(series), keep, logical(1))))
  }
  same_side <- function(x, threshold, k) sum(x > threshold) >= k || sum(x < -threshold) >= k
  list(
    nelson_1 = ends(z, 1, function(x) abs(x) > 3),
    nelson_2 = ends(stat - center, 9, function(x) all(x > 0) || all(x < 0)),
    nelson_3 = ends(stat, 6, function(x) all(diff(x) > 0) || all(diff(x) < 0)),
    nelson_4 = ends(stat, 14, function(x) all(abs(diff(sign(diff(x)))) == 2)),
    nelson_5 = ends(z, 3, function(x) same_side(x, 2, 2)),
    nelson_6 = ends(z, 5, function(x) same_side(x, 1, 4)),
    nelson_7 = ends(z, 15, function(x) all(abs(x) < 1)),
    nelson_8 = ends(z, 8, function(x) all(abs(x) > 1) && any(x > 0) && any(x < 0))
  )
}

record <- function(id, type, data, newdata, ...) {
  fit <- qcc(data, type = type, newdata = newdata, plot = FALSE, ...)
  sizes <- c(fit$sizes, fit$newsizes)
  sigma <- if (type == "xbar") fit$std.dev / sqrt(sizes) else fit$std.dev
  stat <- unname(c(fit$statistics, fit$newstats))
  list(id = id, type = type, input = list(data = unname(data), newdata = unname(newdata)),
       violations = signals(stat, fit$center, sigma))
}

# This trace exercises every rule and carries a same-side run into monitoring.
x <- c(rep(0.25, 9), 0:6, rep(c(-2.5, 2.5), 8), rep(c(0, 0.5, -0.5), 6),
       -3.25, -2.25, rep(1.5, 5))
synthetic <- record("eight_patterns", "xbar.one", as.matrix(x[1:7]), as.matrix(x[-(1:7)]),
                    center = 0, std.dev = 1)
synthetic$input$center <- 0
synthetic$input$std_dev <- 1
stopifnot(all(lengths(synthetic$violations) > 0))

data("pistonrings", package = "qcc")
groups <- qcc.groups(pistonrings$diameter, pistonrings$sample)
groups[seq(2, nrow(groups), by = 3), 5] <- NA_real_
# The fitted one-sigma band is narrower than half a binary64 step at 100.
narrow <- record("center_inside_sub_ulp_band", "xbar.one",
                 as.matrix(c(100, 100 + 64 * .Machine$double.eps, 100, 100, 100)),
                 as.matrix(rep(100, 15)))
stopifnot(identical(as.integer(narrow$violations$nelson_7), 17:20))
cases <- list(synthetic, narrow, record("pistonrings_variable_sizes", "xbar", groups[1:25, ], groups[-(1:25), ]))
jsonlite::write_json(list(reference = list(qcc_version = "2.7", index_base = 1L),
                          cases = cases), output, pretty = TRUE, auto_unbox = TRUE,
                     digits = 17, na = "null")
