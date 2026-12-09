args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop("Missing value after ", flag)
  args[[i + 1L]]
}
root <- normalizePath(get_arg("--root"), mustWork = TRUE)
rlib <- Sys.getenv("M31_R_LIB", "")
.libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages({library(cmdstanr); library(posterior)})

fit_file <- file.path(root, "fits", "M3_condA_mac2B_final", "fit.rds")
data_file <- file.path(root, "data", "formal_osla__h16_b200__mac2B.rds")
fit <- readRDS(fit_file)
d <- readRDS(data_file)
nT <- d$nTrials; nS <- d$nSubjects

trajectory_summary <- function(variable, prefix) {
  x <- posterior::as_draws_matrix(fit$draws(variable))
  if (ncol(x) != nT * nS) stop(variable, ": unexpected width")
  result <- matrix(NA_real_, nrow = nT, ncol = 5)
  colnames(result) <- paste0(prefix, c("_mean", "_sd", "_q05", "_median", "_q95"))
  for (trial in seq_len(nT)) {
    cols <- seq(trial, nT * nS, by = nT)
    group_draw <- rowMeans(x[, cols, drop = FALSE])
    result[trial, ] <- c(mean(group_draw), sd(group_draw),
                         quantile(group_draw, c(0.05, 0.5, 0.95), names = FALSE))
  }
  rm(x); invisible(gc(verbose = FALSE))
  result
}

pos <- trajectory_summary("lr_pos_time", "lr_pos")
neg <- trajectory_summary("lr_neg_time", "lr_neg")
trajectory <- data.frame(trial = seq_len(nT), pos, neg, check.names = FALSE)

variables <- c("lr_pos_mu1", "lr_pos_mu2", "lr_neg_mu1", "lr_neg_mu2",
               "tau_mu", "theta_mu_out")
parameters <- do.call(rbind, lapply(variables, function(variable) {
  x <- as.numeric(posterior::as_draws_matrix(fit$draws(variable)))
  data.frame(variable = variable, mean = mean(x), sd = sd(x),
             q05 = quantile(x, 0.05), median = median(x), q95 = quantile(x, 0.95))
}))

metrics <- file.path(root, "metrics")
dir.create(metrics, recursive = TRUE, showWarnings = FALSE)
write.csv(trajectory, file.path(metrics, "mac2b_m3_posterior_trajectory.csv"), row.names = FALSE)
write.csv(parameters, file.path(metrics, "mac2b_m3_group_parameters.csv"), row.names = FALSE)
cat("mac2B M3 posterior trajectory and parameters saved\n")

