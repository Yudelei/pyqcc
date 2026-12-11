# Run with Rscript --vanilla scripts/generate_multivariate_data.R [output.json].
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
Sys.setenv(LANGUAGE = "en")
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
root <- dirname(dirname(normalizePath(script)))
out <- if (length(args)) args[[1]] else file.path(root, "tests/fixtures/multivariate_golden.json")

# Read Ryan (2000), Table 9.2 from the installed mqcc help example. Evaluate
# only its two literal data-matrix assignments, not the interactive plots.
rd <- utils:::.getHelpFile(help("mqcc", package = "qcc"))
example <- Filter(function(x) identical(attr(x, "Rd_tag"), "\\examples"), rd)[[1]]
for (expr in parse(text = paste(example, collapse = ""))) {
  if (is.call(expr) && identical(expr[[1]], as.name("<-")) &&
      as.character(expr[[2]])[1] %in% c("X1", "X2")) eval(expr)
}
ryan <- list(X1 = X1, X2 = X2)
data("boiler", package = "qcc")
boiler <- as.matrix(boiler)

vec <- function(x) I(as.numeric(x))
mat <- function(x) if (is.null(x)) list() else unname(as.matrix(x))
stat_fields <- function(s) list(statistics = vec(s$statistics), means = mat(s$means),
                                center = vec(s$center), cov = mat(s$cov))
cases <- list()
chart <- function(id, data, type = "T2", ..., known = FALSE) {
  options <- list(...)
  # mqcc 2.7 otherwise labels newdata with length(stats helper list) = 4.
  if (!is.null(options$newdata)) {
    m <- if (is.list(data)) nrow(data[[1]]) else nrow(data)
    count <- if (is.list(options$newdata)) nrow(options$newdata[[1]]) else nrow(options$newdata)
    options$newlabels <- paste0("M", seq_len(count))
  }
  inputs <- c(list(data = data, type = type), options)
  if (known) {
    inputs$parameter_mode <- "known"
    p <- length(options$center)
    conf <- if (is.null(options$confidence.level)) (1 - 0.0027)^p else options$confidence.level
    # The supplied known population makes the squared distance chi-squared.
    # qcc::mqcc requires explicit limits to request this branch.
    pair <- c(0, qchisq(conf, p))
    options$limits <- pair
    options$pred.limits <- pair
  }
  fitted <- tryCatch(suppressWarnings(do.call(qcc::mqcc, c(list(data = data, type = type,
                                      plot = FALSE), options))), error = identity)
  names(inputs) <- gsub("\\.", "_", names(inputs))
  expected <- if (inherits(fitted, "error")) {
    list(error = conditionMessage(fitted))
  } else {
    v <- fitted$violations
    c(stat_fields(fitted), list(type = fitted$type, confidence_level = fitted$confidence.level,
      limits = mat(fitted$limits), pred_limits = mat(fitted$pred.limits),
      new_statistics = vec(fitted$newstats), new_means = mat(fitted$newmeans),
      violations = list(beyond_limits = I(as.integer(v$beyond.limits)),
                        violating_runs = I(as.integer(v$violating.runs)),
                        beyond_pred_limits = I(as.integer(v$beyond.pred.limits)))))
  }
  probe <- list(id = id, input = inputs, expected = expected)
  if (!is.null(options$confidence.level)) probe$confidence_hex <- sprintf("%a", options$confidence.level)
  cases[[length(cases) + 1]] <<- probe
}

future <- lapply(ryan, function(x) x[1:3, , drop = FALSE])
future$X2[2, ] <- future$X2[2, ] + 20
chart("ryan_grouped", ryan)
chart("ryan_monitoring", ryan, newdata = future, pred.limits = TRUE)
chart("ryan_different_monitor_size", ryan, newdata = lapply(future, function(x) x[, 1:2]),
      pred.limits = TRUE, confidence.level = .9)
chart("ryan_fixed_center", ryan, center = c(60, 20), pred.limits = TRUE)
chart("ryan_fixed_cov", ryan, cov = diag(c(144, 25)), pred.limits = TRUE)
chart("ryan_both_supplied", ryan, center = c(60, 20), cov = diag(c(144, 25)),
      pred.limits = TRUE, confidence.level = .975)
# rowMeans and mean differ under cancellation; the overall mean visits each
# variable matrix in column-major order, independently of its rowMeans.
mixed <- rbind(c(1e20, 10, -1e20), c(0, 0, 0))
mixed_groups <- list(x = mixed, y = 0 * mixed)
chart("grouped_rowmeans_cancellation", mixed_groups, center = c(0, 0), cov = diag(2),
      limits = c(0, 40), newdata = mixed_groups, newlabels = c("A", "B"))
mixed <- rbind(c(1e20, -1e20), c(10, 0))
chart("grouped_column_major_center", list(x = mixed, y = 0 * mixed), cov = diag(2))
chart("ryan_population_known", ryan, center = c(60, 20), cov = diag(c(144,25)),
      pred.limits = TRUE, confidence.level = .975, known = TRUE)
partial <- future
partial$X1[1,1] <- NA_real_
chart("grouped_missing_fixed_cov", partial, cov = diag(c(144,25)))
chart("grouped_missing_cov_propagates", partial)
chart("grouped_collinear", list(x = X1, y = X1 * 2))

chart("boiler_single_default", boiler)
chart("boiler_eight_variables", boiler, type = "T2.single", pred.limits = TRUE, confidence.level = .999)
chart("boiler_phase2", boiler[1:20,], newdata = boiler[21:25,], pred.limits = TRUE)
sample <- boiler[1:12, 1:2]
watch <- boiler[13:15, 1:2]
chart("single_fixed_center", sample, center = c(510,518), newdata = watch, pred.limits = TRUE)
chart("single_fixed_cov", sample, cov = matrix(c(64,12,12,100), 2), pred.limits = TRUE)
chart("single_population_known", sample, center = c(510,518), cov = matrix(c(64,12,12,100),2),
      newdata = watch, pred.limits = TRUE, known = TRUE)
chart("single_prediction_only", sample, newdata = watch, limits = FALSE, pred.limits = TRUE)
chart("both_limits_off", sample, limits = FALSE, pred.limits = FALSE)
integer_data <- rbind(c(0,0), c(1,0), c(0,2), c(-2,1), c(0,-1), c(1,1))
chart("custom_limits_and_ties", integer_data, center = c(0,0), cov = diag(2),
      limits = rbind(c(.5,4), c(1,2)), pred.limits = c(1,3),
      newdata = rbind(c(2,0), c(NA_real_,0), c(1,-1)))
chart("single_singular", cbind(1:6, 3*(1:6)))
chart("single_numerically_singular", integer_data, cov = diag(c(1,1e-18)))
chart("wrong_new_variable_count", sample, newdata = boiler[1:3, 1:3])
chart("single_missing_cov_propagates", rbind(integer_data, c(NA_real_,0)))
chart("single_invalid_confidence", sample, confidence.level = 1)
for (confidence in c(1e-20, 1 - .Machine$double.eps)) {
  tag <- if (confidence < .5) "lower_tail" else "upper_tail"
  chart(paste0("boiler_",tag),boiler,confidence.level=confidence,pred.limits=TRUE)
  chart(paste0("known_",tag),boiler,center=colMeans(boiler),cov=cov(boiler),
        confidence.level=confidence,pred.limits=TRUE,known=TRUE)
  chart(paste0("ryan_",tag),ryan,confidence.level=confidence,pred.limits=TRUE)
}
# On each monitoring sequence, values on the threshold are surrounded by
# distinct representable values. The three cases exercise F, beta and chi-square.
at <- c(1 - 1e-12, 1, 1 + 1e-12)
two <- list(x = matrix(rep(c(1,1,1),2),3,2), y = matrix(rep(c(0,1,2),2),3,2))
watch <- list(x = matrix(rep(c(at,at),2),6,2), y = matrix(rep(rep(c(0,1),each=3),2),6,2))
chart("computed_f_ties", two, center=c(0,0), cov=diag(2), newdata=watch,
      confidence.level=.5, pred.limits=TRUE)
three <- rbind(c(1,0,0),c(0,1,0),c(0,0,1),c(0,0,0))
chart("computed_beta_ties", three, center=rep(0,3), cov=diag(3), newdata=cbind(1.5*at,0,0),
      confidence.level=.95,pred.limits=TRUE)
endpoint_data <- rbind(c(13,-12),c(7,16),c(18,13))
chart("estimated_beta_endpoint", endpoint_data)
chart("estimated_beta_endpoint_monitoring", endpoint_data, newdata=endpoint_data[c(3,1),])
chart("estimated_beta_endpoint_boiler", boiler[1:9,], pred.limits=TRUE)
chart("computed_chisq_ties", integer_data, center=c(0,0),cov=diag(2),
      newdata=cbind(2*at,0),confidence.level=pchisq(4,2),pred.limits=TRUE,known=TRUE)
chart("limits_longer_than_samples", integer_data, center=c(0,0), cov=diag(2),
      limits=cbind(rep(.5,9),rep(1,9)))

helpers <- list()
direct <- function(name, id, ...) {
  arguments <- list(...)
  obj <- suppressWarnings(do.call(getExportedValue("qcc", name), arguments))
  expected <- if (startsWith(name, "stats")) stat_fields(obj) else {
    list(control = vec(obj$control), prediction = vec(obj$prediction))
  }
  helpers[[length(helpers)+1]] <<- list(id = id, name = name, input = arguments, expected = expected)
}
direct("stats.T2", "ryan_pooled", data = ryan)
direct("stats.T2", "grouped_known_center", data = future, center = c(40,15))
direct("stats.T2.single", "boiler_sample_cov", data = boiler)
direct("stats.T2.single", "individual_known_center", data = sample, center = c(510,518))
for (mode in c("limits.T2", "limits.T2.single")) {
  for (conf in c(.75, .95, .9999)) {
    direct(mode, paste(mode, conf), ngroups = 15, size = 3, nvars = 4, conf = conf)
  }
}
direct("limits.T2.single", "beta_zero_shape", ngroups = 3, size = 1, nvars = 2, conf = .95)
direct("limits.T2.single", "undefined_f", ngroups = 2, size = 1, nvars = 2, conf = .95)
direct("limits.T2", "undefined_group_f", ngroups = 3, size = 2, nvars = 4, conf = .95)
jsonlite::write_json(list(reference = list(qcc_version = as.character(packageVersion("qcc")),
  r_version = as.character(getRversion()), index_base = 1L), cases = cases, helpers = helpers),
  out, digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null")
