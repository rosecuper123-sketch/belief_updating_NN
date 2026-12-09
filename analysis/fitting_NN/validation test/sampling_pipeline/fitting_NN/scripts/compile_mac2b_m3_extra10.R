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
if (!nzchar(rlib) || !dir.exists(rlib)) stop("M31_R_LIB is missing: run setup first")
.libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages({library(cmdstanr); library(jsonlite)})
cmdstan <- Sys.getenv("CMDSTAN", "")
if (!nzchar(cmdstan) || !dir.exists(cmdstan)) stop("CMDSTAN is missing: run setup first")
cmdstanr::set_cmdstan_path(cmdstan)

runtime_base <- normalizePath(Sys.getenv("M31_RUNTIME_ROOT"), mustWork = FALSE)
if (!nzchar(runtime_base) || grepl("[^ -~]", runtime_base)) stop("M31_RUNTIME_ROOT must be ASCII")
model_dir <- file.path(runtime_base, "mac2b_m3_extra10", "compiled_models")
dir.create(model_dir, recursive = TRUE, showWarnings = FALSE)
source_stan <- file.path(root, "fitting_NN", "stan", "M3.1.stan")
staged_stan <- file.path(model_dir, "M3.1.stan")
if (!file.copy(source_stan, staged_stan, overwrite = TRUE)) stop("Unable to stage M3.1.stan")

cat("FORCED RECOMPILE: building extra10 M3 with STAN_THREADS=TRUE...\n")
started <- Sys.time()
model <- cmdstanr::cmdstan_model(
  staged_stan,
  cpp_options = list(stan_threads = TRUE),
  force_recompile = TRUE
)
elapsed <- as.numeric(difftime(Sys.time(), started, units = "secs"))
exe <- normalizePath(model$exe_file(), mustWork = TRUE)
expected_exe <- sub("\\.stan$", if (.Platform$OS.type == "windows") ".exe" else "", staged_stan)
if (!identical(exe, normalizePath(expected_exe, mustWork = TRUE))) {
  stop("Unexpected compiled executable: ", exe)
}
marker <- list(
  analysis_id = "mac2b_m3_extra10",
  stan_md5 = unname(tools::md5sum(source_stan)),
  staged_stan_md5 = unname(tools::md5sum(staged_stan)),
  stan_threads = TRUE,
  cpp_options = list(stan_threads = TRUE),
  cmdstan = normalizePath(cmdstan),
  cmdstan_version = as.character(cmdstanr::cmdstan_version()),
  executable = exe,
  compile_seconds = elapsed,
  compiled_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE)
)
marker_path <- file.path(model_dir, "threaded_compile.json")
jsonlite::write_json(marker, marker_path, auto_unbox = TRUE, pretty = TRUE)
cat("THREAD CHECK: compiled with stan_threads=TRUE; executable=", exe, "\n", sep = "")
cat("compile provenance: ", marker_path, "\n", sep = "")
