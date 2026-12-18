#!/usr/bin/env Rscript
# Installs the R packages needed to run the CellMinerCDB Shiny app in ./cellminercdb.
# Run scripts/install_r_deps.R first (it installs rcellminer and the data packages).

# Keep a preconfigured CRAN mirror (e.g. the binary repos in the Bioconductor
# Docker image); only fall back to cloud.r-project.org when none is set.
if (getOption("repos")[["CRAN"]] %in% c("@CRAN@", "", NA)) {
  options(repos = c(CRAN = "https://cloud.r-project.org"))
}
options(timeout = 3600)
need <- function(p) !requireNamespace(p, quietly = TRUE)

cran <- c("shiny", "jsonlite", "stringr", "glmnet", "ggplot2", "plotly",
          "shinycssloaders", "gplots", "heatmaply", "memoise", "DT",
          "foreach", "doSNOW", "markdown", "remotes", "BiocManager")
install.packages(Filter(need, cran))

bioc <- c("rcellminer", "clusterProfiler")
missingBioc <- Filter(need, bioc)
if (length(missingBioc)) BiocManager::install(missingBioc, update = FALSE, ask = FALSE)

github <- c(rcellminerUtilsCDB      = "CBIIT/rcellminerUtilsCDB",
            rcellminerElasticNet    = "CBIIT/rcellminerElasticNet",
            geneSetPathwayAnalysis  = "CBIIT/geneSetPathwayAnalysis")
for (p in names(github)) {
  # Bioconductor repos too: e.g. rcellminerElasticNet needs 'impute'.
  if (need(p)) remotes::install_github(github[[p]], upgrade = "never",
                                       dependencies = TRUE,
                                       repos = BiocManager::repositories())
}

stillMissing <- Filter(need, c(cran, bioc, names(github)))
if (length(stillMissing)) stop("Failed to install: ", paste(stillMissing, collapse = ", "))
message("All app dependencies installed.")
