FROM rocker/r-ver:4.5.1

ENV DEBIAN_FRONTEND=noninteractive

# Fix package repository issues by using more stable approach
RUN apt-get update && apt-get install -y --no-install-recommends \
    apt-utils \
    && apt-get update --fix-missing

# Install only essential development packages for core data science
RUN apt-get install -y --no-install-recommends \
    build-essential \
    libxml2-dev \
    libssl-dev \
    libcurl4-openssl-dev \
    libfontconfig1-dev \
    libharfbuzz-dev \
    libfribidi-dev \
    libfreetype6-dev \
    libpng-dev \
    libtiff5-dev \
    libjpeg-dev \
    libuv1-dev \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r sandbox && useradd -ms /bin/bash -g sandbox sandbox \
    && mkdir -p /tmp/sandbox_output /tmp/sandbox_plots && chown -R sandbox:sandbox /tmp/sandbox_*

# install.packages() and BiocManager::install() only warn when a package fails,
# so each step below checks that everything it asked for is installed.

# Install core tidyverse and data manipulation packages
RUN R -e "pkgs <- c('tidyverse', 'data.table'); install.packages(pkgs, repos='https://cran.rstudio.com/', dependencies=TRUE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install essential visualization packages
RUN R -e "pkgs <- c('plotly', 'gridExtra', 'RColorBrewer', 'viridis'); install.packages(pkgs, repos='https://cran.rstudio.com/', dependencies=TRUE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install core statistical modeling and machine learning packages
RUN R -e "pkgs <- c('caret', 'randomForest', 'glmnet', 'broom'); install.packages(pkgs, repos='https://cran.rstudio.com/', dependencies=TRUE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install time series analysis packages
RUN R -e "pkgs <- c('forecast', 'zoo', 'xts', 'lubridate'); install.packages(pkgs, repos='https://cran.rstudio.com/', dependencies=TRUE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install basic text analysis packages
RUN R -e "pkgs <- c('tm', 'stringr'); install.packages(pkgs, repos='https://cran.rstudio.com/', dependencies=TRUE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install essential utility packages
RUN R -e "pkgs <- c('devtools', 'here', 'janitor'); install.packages(pkgs, repos='https://cran.rstudio.com/', dependencies=TRUE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install BiocManager for Bioconductor packages
RUN R -e "pkgs <- 'BiocManager'; install.packages(pkgs, repos='https://cran.rstudio.com/'); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install core Bioconductor packages for biological analysis
RUN R -e "pkgs <- c('Biobase', 'BiocGenerics', 'S4Vectors', 'IRanges', 'GenomeInfoDb'); BiocManager::install(pkgs, ask = FALSE, update = FALSE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# BiocParallel from Bioconductor 3.22, the release for R 4.5, does not compile with newer Boost headers
RUN R -e "remotes::install_version('BH', '1.87.0-1', repos='https://cran.rstudio.com/', upgrade='never'); stopifnot(packageVersion('BH') == '1.87.0-1')"

# Install essential genomics and bioinformatics packages
RUN R -e "pkgs <- c('GenomicRanges', 'GenomicFeatures', 'AnnotationDbi', 'org.Hs.eg.db'); BiocManager::install(pkgs, ask = FALSE, update = FALSE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install popular analysis packages
RUN R -e "pkgs <- c('DESeq2', 'edgeR', 'limma', 'ComplexHeatmap', 'EnhancedVolcano'); BiocManager::install(pkgs, ask = FALSE, update = FALSE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# clusterProfiler needs newer versions than the CRAN snapshot that the base image configures for BiocManager
RUN R -e "pkgs <- c('ggtangle', 'yulab.utils'); install.packages(pkgs, repos='https://cran.rstudio.com/'); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"

# Install additional useful Bioconductor packages
RUN R -e "pkgs <- c('biomaRt', 'GO.db', 'KEGGREST', 'clusterProfiler'); BiocManager::install(pkgs, ask = FALSE, update = FALSE); missing <- setdiff(pkgs, rownames(installed.packages())); if (length(missing) > 0) stop('Not installed: ', toString(missing))"
USER sandbox

WORKDIR /sandbox
