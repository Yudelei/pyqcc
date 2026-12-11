# Run with Rscript --vanilla scripts/generate_pareto_data.R [output.json]
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
Sys.setenv(LANGUAGE = "en")
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else "tests/fixtures/pareto_golden.json"
record <- function(id, counts, labels = NULL) {
  names(counts) <- labels
  warnings <- character()
  tab <- withCallingHandlers(pareto.chart(counts, plot = FALSE), warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(id = id, counts = I(unname(counts)), integer32 = is.integer(counts),
       overflow = any(grepl("integer overflow", warnings, fixed = TRUE)),
       labels = if (!is.null(labels)) I(labels),
       categories = I(as.character(rownames(tab))), frequencies = I(as.numeric(tab[,1])),
       cumulative_frequencies = I(as.numeric(tab[,2])), percentages = I(as.numeric(tab[,3])),
       cumulative_percentages = I(as.numeric(tab[,4])))
}
cases <- list(
  record("qcc_help_defects", c(80, 27, 66, 94, 33),
         c("price code", "schedule date", "supplier code", "contact num.", "part num.")),
  record("stable_ties", c(2, 8, 2, 8, 0), c("zero", "z", "alpha", "a", "empty")),
  record("duplicate_labels", c(0, 4, 2, 4), c("A", "A", "", "A")),
  record("unnamed_beyond_z", rep(c(0.25, 0.5), 16)),
  record("zero_total", c(0, 0)), record("singleton", 3), record("empty", numeric(0)),
  record("missing_counts", c(1, NA_real_, 0, 6, NA_real_)),
  record("all_missing", rep(NA_real_, 2)), record("signed_inputs", c(-5, -2, 4, 3)),
  record("extended_cumulative", c(1e16, 1, 1, -1e16)),
  record("extended_rounding", c(1e18, 0.01, -1e18)),
  record("integer32", c(6L, 1L, 6L)), record("integer32_overflow", c(2147483647L, 2L, -2L))
)
jsonlite::write_json(list(reference = list(qcc_version = "2.7"), cases = cases),
  out, pretty = TRUE, digits = NA, null = "null", na = "null", auto_unbox = TRUE)
