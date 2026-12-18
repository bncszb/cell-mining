#!/usr/bin/env Rscript
# Exports CellMiner / CellMinerCDB R data packages to plain gzipped CSV files
# that can be read from Python (see src/cell_mining/data.py).
#
# Usage:
#   Rscript scripts/export_cellminer.R <out_dir> [package ...]
#   Rscript scripts/export_cellminer.R data rcellminerData nciSarcomaData
#
# Output layout, per package:
#   <out_dir>/<package>/samples.csv.gz              cell line metadata
#   <out_dir>/<package>/mol/<type>.csv.gz           features x cell lines matrix
#   <out_dir>/<package>/mol/<type>_annot.csv.gz     feature annotation
#   <out_dir>/<package>/drug/act.csv.gz             drugs x cell lines activity
#   <out_dir>/<package>/drug/act_annot.csv.gz       drug annotation
#   <out_dir>/<package>/drug/repeat_act.csv.gz      replicate-level activity (if present)
#   <out_dir>/<package>/manifest.json               what was written

suppressPackageStartupMessages({
  library(Biobase)
  library(rcellminer)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: export_cellminer.R <out_dir> [package ...]")
outDir <- args[1]
pkgs <- if (length(args) > 1) args[-1] else "rcellminerData"

writeMatrix <- function(m, path) {
  dt <- data.table(feature = rownames(m), as.data.frame(m, check.names = FALSE))
  fwrite(dt, path, na = "")
}

writeFrame <- function(df, path, idCol = "id") {
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  if (ncol(df) == 0) df <- data.frame(row.names = rownames(df))
  dt <- data.table(rn = rownames(df), df, check.names = FALSE)
  setnames(dt, "rn", idCol)
  fwrite(dt, path, na = "")
}

loadObj <- function(name, pkg) {
  env <- new.env()
  ok <- suppressWarnings(tryCatch({
    data(list = name, package = pkg, envir = env); exists(name, envir = env, inherits = FALSE)
  }, error = function(e) FALSE))
  if (ok) get(name, envir = env) else NULL
}

for (pkg in pkgs) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    warning("Package not installed, skipping: ", pkg); next
  }
  message("== ", pkg)
  pkgDir <- file.path(outDir, pkg)
  dir.create(file.path(pkgDir, "mol"), recursive = TRUE, showWarnings = FALSE)
  manifest <- list(package = pkg, version = as.character(packageVersion(pkg)),
                   mol = list(), drug = list())
  samples <- NULL

  molData <- loadObj("molData", pkg)
  if (!is.null(molData)) {
    samples <- getSampleData(molData)
    for (type in names(molData@eSetList)) {
      eset <- molData@eSetList[[type]]
      m <- exprs(eset)
      message("  mol/", type, ": ", nrow(m), " x ", ncol(m))
      writeMatrix(m, file.path(pkgDir, "mol", paste0(type, ".csv.gz")))
      writeFrame(fData(eset), file.path(pkgDir, "mol", paste0(type, "_annot.csv.gz")), "feature")
      manifest$mol[[type]] <- list(n_features = nrow(m), n_samples = ncol(m))
    }
  }

  drugData <- loadObj("drugData", pkg)
  if (!is.null(drugData)) {
    dir.create(file.path(pkgDir, "drug"), showWarnings = FALSE)
    if (is.null(samples)) samples <- getSampleData(drugData)
    act <- getAct(drugData)
    m <- exprs(act)
    message("  drug/act: ", nrow(m), " x ", ncol(m))
    writeMatrix(m, file.path(pkgDir, "drug", "act.csv.gz"))
    writeFrame(getFeatureAnnot(drugData)[["drug"]],
               file.path(pkgDir, "drug", "act_annot.csv.gz"), "feature")
    manifest$drug$act <- list(n_features = nrow(m), n_samples = ncol(m))

    rep <- tryCatch(getRepeatAct(drugData), error = function(e) NULL)
    if (!is.null(rep) && nrow(exprs(rep)) > 0) {
      rm_ <- exprs(rep)
      message("  drug/repeat_act: ", nrow(rm_), " x ", ncol(rm_))
      writeMatrix(rm_, file.path(pkgDir, "drug", "repeat_act.csv.gz"))
      writeFrame(getFeatureAnnot(drugData)[["drugRepeat"]],
                 file.path(pkgDir, "drug", "repeat_act_annot.csv.gz"), "feature")
      manifest$drug$repeat_act <- list(n_features = nrow(rm_), n_samples = ncol(rm_))
    }
  }

  if (!is.null(samples)) {
    fwrite(as.data.table(samples), file.path(pkgDir, "samples.csv.gz"), na = "")
  }
  jsonlite::write_json(manifest, file.path(pkgDir, "manifest.json"),
                       auto_unbox = TRUE, pretty = TRUE)
}
message("Done. Output in ", normalizePath(outDir))
