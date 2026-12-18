#!/usr/bin/env Rscript
# Installs the R packages needed to export CellMinerCDB data.
#
# Usage:
#   Rscript scripts/install_r_deps.R                 # NCI-60 only (rcellminerData)
#   Rscript scripts/install_r_deps.R nciSarcomaData ctrpData ...
#
# Extra package names are downloaded from the CellMinerCDB Zenodo record
# (https://zenodo.org/records/14846168). Available there:
#   nciSarcomaData (~24 MB), mdaMillsData (~1.4 MB), ctrpData (~171 MB),
#   ccleData (~1.2 GB), gdscDataDec15 (~1.5 GB)

# Keep a preconfigured CRAN mirror (e.g. the binary repos in the Bioconductor
# Docker image); only fall back to cloud.r-project.org when none is set.
if (getOption("repos")[["CRAN"]] %in% c("@CRAN@", "", NA)) {
  options(repos = c(CRAN = "https://cloud.r-project.org"))
}
options(timeout = 3600)

if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
if (!requireNamespace("data.table", quietly = TRUE)) install.packages("data.table")
if (!requireNamespace("jsonlite", quietly = TRUE)) install.packages("jsonlite")
for (p in c("Biobase", "rcellminer", "rcellminerData")) {
  if (!requireNamespace(p, quietly = TRUE)) BiocManager::install(p, update = FALSE, ask = FALSE)
}

zenodo <- c(
  nciSarcomaData = "nciSarcomaData_0.1.1.tar.gz",
  mdaMillsData   = "mdaMillsData_0.1.7.tar.gz",
  ctrpData       = "ctrpData_1.0.8.tar.gz",
  ccleData       = "ccleData_1.1.3.tar.gz",
  gdscDataDec15  = "gdscDataDec15_1.1.4.tar.gz"
)

for (pkg in commandArgs(trailingOnly = TRUE)) {
  if (requireNamespace(pkg, quietly = TRUE)) { message(pkg, " already installed"); next }
  if (!pkg %in% names(zenodo)) stop("Unknown package: ", pkg,
                                    ". Choose from: ", paste(names(zenodo), collapse = ", "))
  url <- sprintf("https://zenodo.org/records/14846168/files/%s?download=1", zenodo[[pkg]])
  dest <- file.path(tempdir(), zenodo[[pkg]])
  message("Downloading ", url)
  download.file(url, dest, mode = "wb")
  install.packages(dest, repos = NULL, type = "source")
  unlink(dest)
}
