# CellMinerCDB Shiny app (https://github.com/CBIIT/cellminercdb) in a container.
#
#   docker build -t cellminercdb .
#   docker run --rm -p 3838:3838 cellminercdb      # then open http://localhost:3838
#
# Data sources: the app loads the packages listed in the upstream config.json
# (NCI Sarcoma). DATA_PACKAGES must cover them; see scripts/install_r_deps.R.
FROM bioconductor/bioconductor_docker:RELEASE_3_24-r-4.6.2

ARG CELLMINERCDB_REF=4578d4f08e8581602855991e9bc0bfcb9b14f89b
ARG DATA_PACKAGES="nciSarcomaData"

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglpk-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/cell-mining
COPY scripts/install_r_deps.R scripts/install_app_deps.R scripts/

# Data packages first: the big Zenodo downloads stay cached across app-dep changes.
RUN Rscript scripts/install_r_deps.R ${DATA_PACKAGES}
RUN Rscript scripts/install_app_deps.R

# Upstream app at a pinned commit, unmodified.
RUN git clone https://github.com/CBIIT/cellminercdb.git /srv/app \
 && git -C /srv/app checkout --quiet ${CELLMINERCDB_REF} \
 && rm -rf /srv/app/.git

# Precompute srcContent.rds so the app doesn't build it on first launch.
WORKDIR /srv/app
RUN Rscript buildSrcContent.R && test -s srcContent.rds

EXPOSE 3838
CMD ["R", "--no-save", "-e", "shiny::runApp('/srv/app', host = '0.0.0.0', port = 3838, launch.browser = FALSE)"]
