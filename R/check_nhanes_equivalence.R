#!/usr/bin/env Rscript
# Check that the multi-covariate official pipeline agrees with the exported GCV fit
# on one NHANES training fold.
# Usage: Rscript R/check_nhanes_equivalence.R [project_root]

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else "."
.libPaths(c(Sys.getenv("BASE_R_LIB", file.path(root, "Rlib")), .libPaths()))
library(refund); library(dplyr); library(Matrix); library(fdapace); library(mvtnorm)
stopifnot(packageVersion("refund") == "0.1-40", identical(formals(fbps)$selection, "GCV"))

cao_source <- file.path(root, "vendor", "2DFMM.R")
if (!file.exists(cao_source)) {
  stop("Run scripts/fetch_cao_source.py first (see README).")
}
source(cao_source)

p <- file.path(root, "results", "nhanes", "folds")
X <- read.csv(file.path(p, "equivalence_X.csv"), header = FALSE)
names(X) <- c("x", "age", "bmi", "sex")
X$Y <- I(as.matrix(read.csv(file.path(p, "equivalence_Y.csv"), header = FALSE)))
f <- fmm2d(Y ~ x + age + bmi + sex, data = X, S = 7, pcb = FALSE, scb = FALSE, silence = TRUE)
z <- as.matrix(read.csv(file.path(p, "main_0_0_0_0_cao.csv"), header = FALSE))
err <- max(abs(t(f$betaHat[[2]]) - z))
stopifnot(err < 1e-8)
write.csv(data.frame(max_surface_error = err),
          file.path(root, "results", "nhanes", "nhanes_official_equivalence.csv"),
          row.names = FALSE)
