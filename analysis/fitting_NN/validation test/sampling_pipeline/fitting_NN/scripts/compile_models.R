try(Sys.setlocale("LC_CTYPE", "English_United States.utf8"), silent = TRUE)
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop("Missing value after ", flag)
  args[[i + 1L]]
}

package_root <- normalizePath(get_arg("--root"), mustWork = TRUE)
model_ids <- strsplit(get_arg("--models", "M1,M2,M3"), ",", fixed = TRUE)[[1L]]
stan_map <- c(M1 = "M1.1.stan", M2 = "M2.1.stan", M3 = "M3.1.stan")
if (any(!model_ids %in% names(stan_map))) {
  stop("Unknown model(s): ", paste(setdiff(model_ids, names(stan_map)), collapse = ", "))
}

rlib <- Sys.getenv("M31_R_LIB", "")
if (!nzchar(rlib) || !dir.exists(rlib)) stop("M31_R_LIB is missing: run setup first")
.libPaths(c(rlib, .libPaths()))
suppressPackageStartupMessages(library(cmdstanr))
cmdstanr::set_cmdstan_path(Sys.getenv("CMDSTAN"))

runtime_base <- normalizePath(Sys.getenv("M31_RUNTIME_ROOT"), mustWork = FALSE)
if (!nzchar(runtime_base) || grepl("[^ -~]", runtime_base)) stop("M31_RUNTIME_ROOT must be ASCII")
model_runtime <- file.path(runtime_base, "compiled_models")
dir.create(model_runtime, recursive = TRUE, showWarnings = FALSE)

for (model_id in model_ids) {
  source_stan <- file.path(package_root, "fitting_NN", "stan", stan_map[[model_id]])
  staged_stan <- file.path(model_runtime, stan_map[[model_id]])
  source_changed <- !file.exists(staged_stan) ||
    !identical(unname(tools::md5sum(staged_stan)), unname(tools::md5sum(source_stan)))
  if (source_changed && !file.copy(source_stan, staged_stan, overwrite = TRUE)) {
    stop("Unable to stage Stan file: ", source_stan)
  }
  cat(sprintf("PRECOMPILE model=%s changed=%s\n", model_id, source_changed))
  compiled <- cmdstanr::cmdstan_model(
    staged_stan,
    cpp_options = list(stan_threads = TRUE),
    force_recompile = source_changed
  )
  if (!file.exists(compiled$exe_file())) stop("Compiled executable missing: ", compiled$exe_file())
  cat("ready ", compiled$exe_file(), "\n", sep = "")
}
