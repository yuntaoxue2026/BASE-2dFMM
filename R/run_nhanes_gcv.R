#!/usr/bin/env Rscript
# GCV fixed-effect fits for the matched NHANES folds.
# Reads results/nhanes/nhanes_compare_manifest.csv and folds/*_train.csv,
# writes folds/*_cao.csv, results/nhanes/nhanes_compare_timed.csv and R_session_nhanes.txt.
# Usage: Rscript R/run_nhanes_gcv.R [project_root]

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else "."
lib <- Sys.getenv("BASE_R_LIB", file.path(root, "Rlib"))
.libPaths(c(lib, .libPaths()))
library(refund)

folds_dir <- file.path(root, "results", "nhanes", "folds")
m <- read.csv(file.path(root, "results", "nhanes", "nhanes_compare_manifest.csv"))
stopifnot(packageVersion("refund") == "0.1-40", identical(formals(fbps)$selection, "GCV"))
for (i in seq_len(nrow(m))) {
  r <- as.matrix(read.csv(file.path(folds_dir, paste0(m$key[i], "_train.csv")), header = FALSE))
  start <- proc.time()[3]
  fit <- fbps(t(r), knots = c(min(round(ncol(r) / 4), 35), min(round(nrow(r) / 1.5), 35)))
  m$cao_fixed_stage_seconds[i] <- proc.time()[3] - start
  write.table(t(fit$Yhat), file.path(folds_dir, paste0(m$key[i], "_cao.csv")),
              sep = ",", row.names = FALSE, col.names = FALSE)
  if (i %% 8 == 0) cat(i, "/", nrow(m), "complete\n")
}
write.csv(m, file.path(root, "results", "nhanes", "nhanes_compare_timed.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()),
           file.path(root, "results", "nhanes", "R_session_nhanes.txt"))
