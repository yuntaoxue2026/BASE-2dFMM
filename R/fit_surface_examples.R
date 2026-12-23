#!/usr/bin/env Rscript
# GCV surfaces for the three fixed-replicate examples.
# Reads results/surface_examples/{truth}_raw.csv, writes {truth}_cao.csv.
# Usage: Rscript R/fit_surface_examples.R [project_root]

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else "."
.libPaths(c(Sys.getenv("BASE_R_LIB", file.path(root, "Rlib")), .libPaths()))
suppressPackageStartupMessages(library(refund))
stopifnot(packageVersion("refund") == "0.1-40", identical(formals(fbps)$selection, "GCV"))
out <- file.path(root, "results", "surface_examples")
m <- read.csv(file.path(out, "examples_manifest.csv"))
for (truth in m$truth) {
  raw <- as.matrix(read.csv(file.path(out, paste0(truth, "_raw.csv")), header = FALSE))
  fit <- t(fbps(t(raw), knots = c(12, 7))$Yhat)
  write.table(fit, file.path(out, paste0(truth, "_cao.csv")),
              sep = ",", row.names = FALSE, col.names = FALSE)
}
writeLines(capture.output(sessionInfo()), file.path(out, "R_session.txt"))
cat("Exported GCV surfaces for all three preselected examples.\n")
