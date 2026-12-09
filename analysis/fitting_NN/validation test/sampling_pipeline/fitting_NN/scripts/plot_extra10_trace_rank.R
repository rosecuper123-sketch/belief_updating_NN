try(Sys.setlocale("LC_CTYPE", "English_United States.utf8"), silent = TRUE)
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
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(jsonlite)})
config <- jsonlite::read_json(file.path(root, "config", "mac2b_m3_extra10.json"), simplifyVector = TRUE)
result_base <- file.path(root, "results", config$results_subdir)
output <- file.path(result_base, "summary", "trace_rank")
dir.create(output, recursive = TRUE, showWarnings = FALSE)
variables <- c("lr_pos_mu_raw1", "lr_pos_mu_raw2", "lr_neg_mu_raw1",
               "lr_neg_mu_raw2", "tau_mu_raw", "theta_mu")
chain_colors <- c("#0072B2", "#D55E00", "#009E73", "#CC79A7")

draw_panel <- function(fit, draw) {
  x <- posterior::as_draws_array(fit$draws(variables))
  iterations <- dim(x)[1]
  chains <- dim(x)[2]
  par(mfrow = c(length(variables), 2), mar = c(2.2, 3.1, 2.1, 0.8),
      oma = c(1, 1, 3, 0))
  for (v in seq_along(variables)) {
    series <- x[, , v, drop = FALSE][, , 1]
    matplot(seq_len(iterations), series, type = "l", lty = 1, col = chain_colors[seq_len(chains)],
            xlab = "Iteration", ylab = "Value", main = paste(variables[v], "trace"), cex.main = 0.85)
    flattened <- as.vector(series)
    ranks <- rank(flattened, ties.method = "average")
    rank_matrix <- matrix(ranks, nrow = iterations, ncol = chains)
    bins <- matrix(
      cut(as.vector(rank_matrix), breaks = seq(0, length(flattened), length.out = 21),
          include.lowest = TRUE, labels = FALSE),
      nrow = iterations, ncol = chains
    )
    counts <- sapply(seq_len(chains), function(chain) tabulate(bins[, chain], nbins = 20))
    matplot(seq_len(20), counts, type = "l", lty = 1, lwd = 1.3,
            col = chain_colors[seq_len(chains)], xlab = "Rank bin", ylab = "Count",
            main = paste(variables[v], "rank"), cex.main = 0.85)
  }
  mtext(paste("mac2B/M3 draw", draw, "trace and rank diagnostics"), outer = TRUE,
        side = 3, line = 1, cex = 1.1)
}

for (draw in config$draws) {
  fit_file <- file.path(result_base, paste0("draw_", draw), "fits",
                        "M3_condA_mac2B_final", "fit.rds")
  if (!file.exists(fit_file)) stop("Missing fit: ", fit_file)
  fit <- readRDS(fit_file)
  pdf(file.path(output, paste0("trace_rank_", draw, ".pdf")), width = 11, height = 15)
  draw_panel(fit, draw)
  dev.off()
  png(file.path(output, paste0("trace_rank_", draw, ".png")),
      width = 3300, height = 4500, res = 300)
  draw_panel(fit, draw)
  dev.off()
  rm(fit); invisible(gc(verbose = FALSE))
  cat("trace/rank:", draw, "\n")
}
