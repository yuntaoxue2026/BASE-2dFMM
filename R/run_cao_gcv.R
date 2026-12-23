#!/usr/bin/env Rscript
# Paired GCV comparison with the author-code fbps fixed-effect smoother.
# Reads results/cao/inputs/*.csv and results/cao/cao_input_manifest.csv,
# writes results/cao/cao_paired_replicates.csv, cao_equivalence.csv and R_session.txt.
# Usage: Rscript R/run_cao_gcv.R [project_root]

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else "."
lib <- Sys.getenv("BASE_R_LIB", file.path(root, "Rlib"))
.libPaths(c(lib, .libPaths()))
library(refund); library(dplyr); library(Matrix); library(fdapace); library(mvtnorm)
stopifnot(packageVersion("refund") == "0.1-40",
          identical(formals(fbps)$selection, "GCV"))

cao_source <- file.path(root, "vendor", "2DFMM.R")
if (!file.exists(cao_source)) {
  stop("Run scripts/fetch_cao_source.py first (see README).")
}
source(cao_source)

raw_dir <- file.path(root, "results", "cao", "inputs")
res_dir <- file.path(root, "results", "cao")

# Equivalence of the extracted fbps step and the full official pipeline.
x <- scan(file.path(raw_dir, "smoke_x.csv"), quiet = TRUE)
y <- as.matrix(read.csv(file.path(raw_dir, "smoke_Y.csv"), header = FALSE))
d <- data.frame(x = x)
d$Y <- I(y)
a <- proc.time()[3]
official <- fmm2d(Y ~ x, data = d, S = 10, pcb = FALSE, scb = FALSE, silence = TRUE)
full_seconds <- proc.time()[3] - a
r <- as.matrix(read.csv(file.path(raw_dir, "t_only_0.csv"), header = FALSE))
equiv <- fbps(t(r), knots = c(12, 7))$Yhat
err <- max(abs(official$betaHat[[2]] - equiv))
stopifnot(err < 1e-8)
write.csv(data.frame(max_difference = err, official_fixed_pipeline_seconds = full_seconds),
          file.path(res_dir, "cao_equivalence.csv"), row.names = FALSE)

m <- read.csv(file.path(res_dir, "cao_input_manifest.csv"))
for (i in seq_len(nrow(m))) {
  raw <- as.matrix(read.csv(file.path(raw_dir, paste0(m$key[i], ".csv")), header = FALSE))
  truth <- as.matrix(read.csv(file.path(raw_dir, paste0(m$key[i], "_truth.csv")), header = FALSE))
  a <- proc.time()[3]
  fitted <- t(fbps(t(raw), knots = c(12, 7))$Yhat)
  m$cao_surface_seconds[i] <- proc.time()[3] - a
  m$cao_ise[i] <- mean((fitted - truth)^2)
  if (i %% 50 == 0) {
    write.csv(m[1:i, ], file.path(res_dir, "cao_paired_replicates.csv"), row.names = FALSE)
    cat(i, "complete\n")
  }
}
write.csv(m, file.path(res_dir, "cao_paired_replicates.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(res_dir, "R_session.txt"))
writeLines(capture.output(fbps), file.path(root, "vendor", "fbps_installed.txt"))
