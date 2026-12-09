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
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(loo)})

groups <- c("mac1A", "mac1B", "mac2A", "mac2B")
models <- c("M1", "M2", "M3")
rows <- list(); point <- list(); pareto <- list()

for (group in groups) for (model in models) {
  fit_file <- file.path(root, "fits", paste0(model, "_condA_", group, "_final"), "fit.rds")
  if (!file.exists(fit_file)) stop("Missing fit: ", fit_file)
  cat("comparing", group, model, "\n")
  fit <- readRDS(fit_file)
  ll <- as.matrix(posterior::as_draws_matrix(fit$draws("log_lik")))
  l <- suppressWarnings(fit$loo())
  w <- suppressWarnings(loo::waic(ll))
  key <- paste(group, model, sep = "|")
  k <- l$diagnostics$pareto_k
  pareto[[key]] <- c(n_k_gt_07 = sum(k > 0.7, na.rm = TRUE),
                     n_k_gt_10 = sum(k > 1.0, na.rm = TRUE),
                     n_k_inf = sum(is.infinite(k)), max_k = max(k, na.rm = TRUE))
  point[[key]] <- list(LOOIC = -2 * l$pointwise[, "elpd_loo"],
                       WAIC = -2 * w$pointwise[, "elpd_waic"])
  rows[[length(rows) + 1L]] <- data.frame(
    group = group, model = model, n_obs = ncol(ll),
    looic = l$estimates["looic", "Estimate"], se_looic = l$estimates["looic", "SE"],
    waic = w$estimates["waic", "Estimate"], se_waic = w$estimates["waic", "SE"],
    p_loo = l$estimates["p_loo", "Estimate"], p_waic = w$estimates["p_waic", "Estimate"],
    n_k_gt_07 = pareto[[key]]["n_k_gt_07"], n_k_gt_10 = pareto[[key]]["n_k_gt_10"],
    n_k_inf = pareto[[key]]["n_k_inf"], max_k = pareto[[key]]["max_k"])
  rm(fit, ll, l, w); invisible(gc(verbose = FALSE))
}

comparison <- do.call(rbind, rows)
comparison$rank_looic <- ave(comparison$looic, comparison$group, FUN = rank)
comparison$rank_waic <- ave(comparison$waic, comparison$group, FUN = rank)
comparison$criterion_agree <- comparison$rank_looic == comparison$rank_waic

pairs <- list()
for (group in groups) for (i in 1:2) for (j in (i + 1):3) {
  a <- models[[i]]; b <- models[[j]]
  pa <- point[[paste(group, a, sep = "|")]]
  pb <- point[[paste(group, b, sep = "|")]]
  for (criterion in c("LOOIC", "WAIC")) {
    d <- pa[[criterion]] - pb[[criterion]]
    se <- sqrt(length(d)) * sd(d)
    pairs[[length(pairs) + 1L]] <- data.frame(
      group = group, model_a = a, model_b = b, criterion = criterion,
      delta = sum(d), se_paired = se, abs_delta_over_se = abs(sum(d)) / se,
      direction = ifelse(sum(d) < 0, paste(a, "better"), paste(b, "better")))
  }
}

dir.create(file.path(root, "metrics"), recursive = TRUE, showWarnings = FALSE)
write.csv(comparison, file.path(root, "metrics", "ic_comparison.csv"), row.names = FALSE)
write.csv(do.call(rbind, pairs), file.path(root, "metrics", "ic_pairwise.csv"), row.names = FALSE)
cat("model comparison saved under", file.path(root, "metrics"), "\n")

