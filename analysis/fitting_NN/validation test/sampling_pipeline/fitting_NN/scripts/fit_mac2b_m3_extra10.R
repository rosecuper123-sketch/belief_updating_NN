try(Sys.setlocale("LC_CTYPE", "English_United States.utf8"), silent = TRUE)
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop("Missing value after ", flag)
  args[[i + 1L]]
}

package_root <- normalizePath(get_arg("--package-root"), mustWork = TRUE)
draw_root <- normalizePath(get_arg("--draw-root"), mustWork = TRUE)
draw <- as.integer(get_arg("--draw"))
mode <- match.arg(get_arg("--mode", "formal"), c("smoke", "formal"))

rlib <- Sys.getenv("M31_R_LIB", "")
if (!nzchar(rlib) || !dir.exists(rlib)) stop("M31_R_LIB is missing: run setup first")
.libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages({library(cmdstanr); library(jsonlite)})
config <- jsonlite::read_json(file.path(package_root, "config", "mac2b_m3_extra10.json"), simplifyVector = TRUE)
cmdstan <- Sys.getenv("CMDSTAN", "")
if (!nzchar(cmdstan) || !dir.exists(cmdstan)) stop("CMDSTAN is missing: run setup first")
cmdstanr::set_cmdstan_path(cmdstan)

runtime_base <- normalizePath(Sys.getenv("M31_RUNTIME_ROOT"), mustWork = FALSE)
if (!nzchar(runtime_base) || grepl("[^ -~]", runtime_base)) stop("M31_RUNTIME_ROOT must be ASCII")
model_dir <- file.path(runtime_base, config$runtime_subdir, "compiled_models")
staged_stan <- file.path(model_dir, "M3.1.stan")
marker_path <- file.path(model_dir, "threaded_compile.json")
if (!file.exists(staged_stan) || !file.exists(marker_path)) stop("Run threaded compilation first")
marker <- jsonlite::read_json(marker_path, simplifyVector = TRUE)
source_stan <- file.path(package_root, "fitting_NN", "stan", "M3.1.stan")
if (!isTRUE(marker$stan_threads) || marker$stan_md5 != unname(tools::md5sum(source_stan))) {
  stop("Threaded compile marker does not match the current M3 source")
}
model <- cmdstanr::cmdstan_model(
  staged_stan,
  cpp_options = list(stan_threads = TRUE),
  force_recompile = FALSE
)
if (!identical(normalizePath(model$exe_file(), mustWork = TRUE),
               normalizePath(marker$executable, mustWork = TRUE))) {
  stop("Loaded executable does not match threaded compile provenance")
}

settings <- if (mode == "smoke") {
  list(chains = 1L, warmup = 20L, sampling = 20L, adapt_delta = 0.90,
       max_treedepth = 10L, refresh = 1L)
} else {
  list(chains = as.integer(config$chains), warmup = as.integer(config$warmup),
       sampling = as.integer(config$sampling), adapt_delta = config$adapt_delta,
       max_treedepth = as.integer(config$max_treedepth), refresh = 100L)
}
threads <- as.integer(config$threads_per_chain)
Sys.setenv(STAN_NUM_THREADS = as.character(threads))
cat(sprintf("THREAD CHECK: stan_threads=TRUE; STAN_NUM_THREADS=%d; executable=%s\n",
            threads, model$exe_file()))

data_file <- file.path(draw_root, "data", paste0("formal_osla__", config$arm, "__mac2B.rds"))
data_list <- readRDS(data_file)
if (data_list$nSubjects != 30L || data_list$nTrials != 120L) stop("Unexpected M3 data dimensions")

fit_name <- if (mode == "formal") "M3_condA_mac2B_final" else "M3_condA_mac2B_smoke"
fit_dir <- file.path(draw_root, "fits", fit_name)
if (dir.exists(fit_dir) && length(list.files(fit_dir, all.files = TRUE, no.. = TRUE))) {
  stop("Refusing to overwrite a non-empty fit directory: ", fit_dir)
}
attempt <- paste0("draw_", draw, "_", mode, "_pid", Sys.getpid())
runtime <- file.path(runtime_base, config$runtime_subdir, attempt)
csv_dir <- file.path(runtime, "cmdstan_csv")
dir.create(csv_dir, recursive = TRUE, showWarnings = FALSE)

cat(sprintf(paste0("FIT draw=%d model=M3 group=mac2B chains=%d warmup=%d sampling=%d ",
                   "adapt_delta=%.3f treedepth=%d threads=%d seed=%d\n"),
            draw, settings$chains, settings$warmup, settings$sampling,
            settings$adapt_delta, settings$max_treedepth, threads, config$stan_seed))
started <- Sys.time()
fit <- withCallingHandlers(
  model$sample(
    data = data_list,
    seed = as.integer(config$stan_seed),
    chains = settings$chains,
    parallel_chains = settings$chains,
    threads_per_chain = threads,
    iter_warmup = settings$warmup,
    iter_sampling = settings$sampling,
    adapt_delta = settings$adapt_delta,
    max_treedepth = settings$max_treedepth,
    refresh = settings$refresh,
    output_dir = csv_dir,
    output_basename = paste0("M3_mac2B_", draw, "_", mode),
    save_cmdstan_config = TRUE
  ),
  warning = function(w) {
    message <- conditionMessage(w)
    if (grepl("threads_per_chain.*not compiled", message, ignore.case = TRUE)) {
      stop("THREADING VERIFICATION FAILED: ", message, call. = FALSE)
    }
  }
)
elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))
dir.create(fit_dir, recursive = TRUE, showWarnings = FALSE)
fit$save_object(file.path(fit_dir, "fit.rds"))
write.csv(fit$summary(), file.path(fit_dir, "parameter_summary.csv"), row.names = FALSE)
write.csv(fit$diagnostic_summary(), file.path(fit_dir, "diagnostic_summary.csv"), row.names = FALSE)
provenance <- list(
  analysis_id = config$analysis_id,
  draw = draw,
  model = "M3",
  group = "mac2B",
  mode = mode,
  arm = config$arm,
  chains = settings$chains,
  warmup = settings$warmup,
  sampling = settings$sampling,
  threads_per_chain = threads,
  stan_num_threads = Sys.getenv("STAN_NUM_THREADS"),
  stan_threads = TRUE,
  seed = as.integer(config$stan_seed),
  adapt_delta = settings$adapt_delta,
  max_treedepth = settings$max_treedepth,
  stan_file = basename(source_stan),
  stan_md5 = unname(tools::md5sum(source_stan)),
  executable = normalizePath(model$exe_file()),
  compile_provenance = normalizePath(marker_path),
  cmdstan_csv_dir = normalizePath(csv_dir),
  elapsed_seconds = elapsed,
  completed_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE)
)
jsonlite::write_json(provenance, file.path(fit_dir, "fit_provenance.json"),
                     auto_unbox = TRUE, pretty = TRUE)
cat("saved ", fit_dir, "\n", sep = "")
