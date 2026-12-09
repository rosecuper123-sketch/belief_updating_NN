args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i)) return(default)
  if (i == length(args)) stop("Missing value after ", flag)
  args[[i + 1L]]
}
root <- normalizePath(get_arg("--root"), mustWork = TRUE)
arm <- get_arg("--arm", "h16_b200")
metrics <- file.path(root, "metrics")
data_dir <- file.path(root, "data")
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)

for (group in c("mac1A", "mac1B", "mac2A", "mac2B")) {
  input <- file.path(metrics, paste0("formal_osla__", arm, "__", group, "_m3_subjects.csv"))
  d <- read.csv(input)
  subjects <- sort(unique(d$subject_index))
  trials <- sort(unique(d$trial_in_block))
  if (!identical(subjects, 0:29)) stop(group, ": subject indices are not 0:29")
  if (!identical(trials, 1:120)) stop(group, ": trial indices are not 1:120")
  d <- d[order(d$subject_index, d$trial_in_block), ]
  choice <- matrix(as.integer(d$choice), nrow = 120, ncol = 30)
  reward <- matrix(as.integer(d$reward), nrow = 120, ncol = 30)
  p0 <- vapply(subjects, function(s) unique(d$p0[d$subject_index == s]), numeric(1))
  if (any(!choice %in% 0:1) || any(!reward %in% 0:1)) stop(group, ": non-binary input")
  obj <- list(nSubjects = 30L, nTrials = 120L, choice = choice, reward = reward,
              mean_p = matrix(p0, nrow = 1), k = 10)
  output <- file.path(data_dir, paste0("formal_osla__", arm, "__", group, ".rds"))
  saveRDS(obj, output)
  cat(group, "->", output, "\n")
}

