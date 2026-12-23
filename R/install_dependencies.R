#!/usr/bin/env Rscript
# Install the R packages used by the GCV comparison into a project-local library.
# Usage: Rscript R/install_dependencies.R [project_root]

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else "."
lib <- Sys.getenv("BASE_R_LIB", file.path(root, "Rlib"))
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
install.packages(c("refund", "fdapace", "dplyr", "Matrix", "mvtnorm"),
                 lib = lib, repos = "https://cloud.r-project.org")

.libPaths(c(lib, .libPaths()))
if (packageVersion("refund") != "0.1-40") {
  install.packages("https://cran.r-project.org/src/contrib/Archive/refund/refund_0.1-40.tar.gz",
                   lib = lib, repos = NULL, type = "source")
}
stopifnot(packageVersion("refund") == "0.1-40")
cat("Installed into", lib, "\n")
