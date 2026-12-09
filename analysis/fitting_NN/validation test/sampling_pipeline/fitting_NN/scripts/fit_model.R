try(Sys.setlocale("LC_CTYPE", "English_United States.utf8"), silent = TRUE)
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop("Missing value after ", flag)
  args[[i + 1L]]
}

root <- normalizePath(get_arg("--root"), mustWork = TRUE)
model_id <- get_arg("--model")
group <- get_arg("--group")
arm <- get_arg("--arm", "h16_b200")
chains <- as.integer(get_arg("--chains", "4"))
warmup <- as.integer(get_arg("--warmup", "2000"))
sampling <- as.integer(get_arg("--sampling", "2000"))
threads <- as.integer(get_arg("--threads", "4"))
seed <- as.integer(get_arg("--seed", "13283435"))
adapt_delta <- as.numeric(get_arg("--adapt-delta", "0.95"))
max_treedepth <- as.integer(get_arg("--max-treedepth", "14"))

rlib <- Sys.getenv("M31_R_LIB", "")
if (!nzchar(rlib) || !dir.exists(rlib)) stop("M31_R_LIB is missing: run setup first")
.libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages(library(cmdstanr))

package_root <- normalizePath(file.path(dirname(root), ".."), mustWork = TRUE)
stan_map <- c(M1 = "M1.1.stan", M2 = "M2.1.stan", M3 = "M3.1.stan")
if (!model_id %in% names(stan_map)) stop("Unknown model: ", model_id)
stan_file <- file.path(package_root, "fitting_NN", "stan", stan_map[[model_id]])
data_file <- file.path(root, "data", paste0("formal_osla__", arm, "__", group, ".rds"))
fit_dir <- file.path(root, "fits", paste0(model_id, "_condA_", group, "_final"))
runtime_base <- normalizePath(Sys.getenv("M31_RUNTIME_ROOT"), mustWork = FALSE)
if (!nzchar(runtime_base) || grepl("[^ -~]", runtime_base)) stop("M31_RUNTIME_ROOT must be ASCII")
runtime <- file.path(runtime_base, basename(root), paste0(model_id, "_", group))
model_runtime <- file.path(runtime_base, "compiled_models")
dir.create(runtime, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(runtime, "cmdstan_csv"), recursive = TRUE, showWarnings = FALSE)
dir.create(model_runtime, recursive = TRUE, showWarnings = FALSE)
dir.create(fit_dir, recursive = TRUE, showWarnings = FALSE)

cmdstanr::set_cmdstan_path(Sys.getenv("CMDSTAN"))
staged_stan <- file.path(model_runtime, stan_map[[model_id]])
if (!file.exists(staged_stan) || tools::md5sum(staged_stan) != tools::md5sum(stan_file)) {
  file.copy(stan_file, staged_stan, overwrite = TRUE)
}
model <- cmdstanr::cmdstan_model(
  staged_stan,
  cpp_options = list(stan_threads = TRUE),
  force_recompile = FALSE
)
data_list <- readRDS(data_file)
if (model_id != "M3") data_list$k <- NULL

cat(sprintf("FIT model=%s group=%s chains=%d warmup=%d sampling=%d adapt_delta=%.3f treedepth=%d threads=%d seed=%d\n",
            model_id, group, chains, warmup, sampling, adapt_delta, max_treedepth, threads, seed))
fit <- model$sample(
  data = data_list, seed = seed, chains = chains, parallel_chains = chains,
  threads_per_chain = threads, iter_warmup = warmup, iter_sampling = sampling,
  adapt_delta = adapt_delta, max_treedepth = max_treedepth,
  refresh = 400L, output_dir = file.path(runtime, "cmdstan_csv"),
  output_basename = paste(model_id, group, sep = "_"), save_cmdstan_config = TRUE
)
fit$save_object(file.path(fit_dir, "fit.rds"))
write.csv(fit$summary(), file.path(fit_dir, "parameter_summary.csv"), row.names = FALSE)
write.csv(fit$diagnostic_summary(), file.path(fit_dir, "diagnostic_summary.csv"), row.names = FALSE)

provenance <- list(model = model_id, group = group, arm = arm, chains = chains,
                   warmup = warmup, sampling = sampling, threads_per_chain = threads,
                   seed = seed, adapt_delta = adapt_delta, max_treedepth = max_treedepth,
                   stan_file = basename(stan_file), completed_at = format(Sys.time(), tz = "UTC"))
jsonlite::write_json(provenance, file.path(fit_dir, "fit_provenance.json"), auto_unbox = TRUE, pretty = TRUE)
cat("saved", fit_dir, "\n")

