args <- commandArgs(trailingOnly = TRUE)
fit_file <- normalizePath(args[[1]], mustWork = TRUE)
expected_draws <- as.integer(args[[2]])
rlib <- Sys.getenv("M31_R_LIB", "")
.libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})
fit <- readRDS(fit_file)
x <- posterior::as_draws_matrix(fit$draws("lp__"))
if (nrow(x) != expected_draws || ncol(x) != 1L || any(!is.finite(x))) {
  stop("fit verification failed: expected ", expected_draws, " finite lp__ draws")
}
cat("fit object is self-contained and readable:", fit_file, "\n")
