# Capture the values passed to graphics::contour by the installed qcc 2.7.
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else "tests/fixtures/ellipse_golden.json"
suppressPackageStartupMessages(library(qcc))
stopifnot(as.character(packageVersion("qcc")) == "2.7")
Sys.setenv(LANGUAGE = "en")
pdf(NULL)

# ellipseChart returns invisible(NULL); trace between q <- object$limits[2]
# and the first graphics call to observe its actual grid and univariate limits.
stopifnot(identical(body(ellipseChart)[[23]], quote(q <- object$limits[2])))
suppressMessages(trace("ellipseChart", where = asNamespace("qcc"), at = 24,
    print = FALSE, tracer = quote({
        assign(".geometry", list(x = grid[, 1], y = grid[, 2], z = T2,
            level = q, points = unname(as.matrix(stats)), x_limits = as.numeric(q1$limits),
            y_limits = as.numeric(q2$limits), marginal_confidence = 1-alpha), .GlobalEnv)
    })))

# The grouped example is Ryan (2000), Table 9.2, as bundled in qcc's mqcc help.
example_data <- new.env()
for (expr in parse(text = example("mqcc", give.lines = TRUE))) {
    if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
        as.character(expr[[2L]])[1L] %in% c("X1", "X2")) eval(expr, example_data)
}
grouped <- as.list(example_data)[c("X1", "X2")]
data("boiler", package = "qcc")
single <- lapply(boiler[1:2], as.matrix)
slice <- function(data, rows) lapply(data, function(x) x[rows,,drop=FALSE])
record <- function(id, data, newdata = NULL, chart = list(), ellipse = list()) {
    type <- if (ncol(data[[1]]) == 1) "T2.single" else "T2"
    call <- c(list(data=data, type=type, plot=FALSE), chart)
    if (!is.null(newdata)) {
        call$newdata <- newdata
        call$newlabels <- as.character(nrow(data[[1]]) + seq_len(nrow(newdata[[1]])))
    }
    obj <- do.call(qcc::mqcc, call)
    params <- modifyList(list(ngrid=13L), ellipse)
    got <- tryCatch(do.call(qcc::ellipseChart, c(list(object=obj, show.id=TRUE), params)), error=identity)
    py_names <- function(x) setNames(x, gsub("\\.", "_", names(x)))
    input <- list(type=type, data=data, newdata=newdata, chart=py_names(chart), ellipse=py_names(params))
    if (inherits(got, "error")) return(list(id=id, input=input, error=conditionMessage(got)))
    vertices <- with(.geometry, grDevices::contourLines(x, y, z, levels=level))
    # A set of elementary segments is independent of traversal order, winding
    # and whether the device represents the clipped contour with several paths.
    ends <- lapply(vertices, function(k) unname(cbind(head(k$x,-1),head(k$y,-1),tail(k$x,-1),tail(k$y,-1))))
    expected <- .geometry
    expected$segments <- if (length(ends)) do.call(rbind, ends) else matrix(numeric(),0,4)
    start <- if (identical(params$chart.all, FALSE) && !is.null(newdata)) nrow(data[[1]]) else 0L
    total <- nrow(data[[1]]) + if (is.null(newdata)) 0L else nrow(newdata[[1]])
    expected$indices <- I(seq_len(total - start) + start)
    ids <- obj$violations$beyond.limits
    expected$violations <- I(unname(ids[ids > start]))
    list(id=id, input=input, expected=expected)
}
cases <- list(
    record("boiler_default_axes", single),
    record("ryan_grouped", grouped),
    record("calibration_plus_monitoring", slice(grouped,1:16), slice(grouped,17:20),
           chart=list(pred.limits=TRUE)),
    record("monitoring_only", slice(single,1:20), slice(single,21:25),
           ellipse=list(chart.all=FALSE, correct.multiple=FALSE, confidence.level=.80)),
    record("custom_center_cov_clipped", grouped, chart=list(center=c(62,19), cov=matrix(c(120,20,20,16),2)),
           ellipse=list(xlim=c(57,68), ylim=c(14,21), ngrid=12L)),
    record("explicit_upper_level", grouped, chart=list(limits=c(0,4), pred.limits=c(0,12))),
    record("matrix_level_column_order", single, chart=list(limits=rbind(c(0,8),c(2,10)))),
    record("grid_vertex_exactly_on_level", single,
           chart=list(center=c(0,0), cov=diag(2), limits=c(0,1)),
           ellipse=list(xlim=c(-2,2), ylim=c(-2,2), ngrid=5L)),
    record("four_crossings_in_one_cell", single,
           chart=list(center=c(0,0), cov=matrix(c(1,.9,.9,1),2), limits=c(0,4)),
           ellipse=list(xlim=c(-1,1), ylim=c(-1,1), ngrid=2L)),
    record("control_disabled", grouped, chart=list(limits=FALSE, pred.limits=TRUE)),
    record("three_variables", lapply(boiler[1:3],as.matrix)),
    record("reversed_range", grouped, ellipse=list(xlim=c(80,40))),
    record("one_grid_value", grouped, ellipse=list(ngrid=1L))
)
suppressMessages(untrace("ellipseChart", where=asNamespace("qcc")))
invisible(dev.off())
axis_probes <- lapply(list(c(-1,9e14), c(.11,.11), c(0,0), c(-1,-1), c(0.1,0.1000000000000001),
                   c(1,1.4), c(-10,-2.3)), function(lim) list(input=lim, bounds=range(pretty(lim,1))))
jsonlite::write_json(list(reference=list(qcc_version="2.7"), cases=cases, axis_probes=axis_probes), out,
                     pretty=TRUE, auto_unbox=TRUE, digits=NA, na="null", null="null")
