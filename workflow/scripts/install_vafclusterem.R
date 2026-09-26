#!/usr/bin/env Rscript
# Ensures B-SCITE's VAFclusterEMpackage (github.com/smalikic/B-SCITE) is installed
# into a pipeline-local library, exactly as its own README prescribes:
#   install.packages(PATH_SOURCE_FOLDER, repos=NULL, type="source")
#
# Run this once, synchronously, BEFORE any parallel cluster_vafs.R calls --
# installing concurrently from multiple processes into the same library directory
# would race (two `install.packages()` calls writing the same files at once).
# cluster_vafs.R also guards with the same requireNamespace() check, so calling it
# without this pre-install step still works, just not safely in parallel.
#
# Usage: Rscript install_vafclusterem.R <vafclusterem_pkg_dir> <r_lib_dir>
args <- commandArgs(trailingOnly = TRUE)
vafclusterem_pkg_dir <- args[1]
r_lib_dir <- args[2]

dir.create(r_lib_dir, recursive = TRUE, showWarnings = FALSE)
if (!requireNamespace("VAFclusterEM", quietly = TRUE, lib.loc = r_lib_dir)) {
    install.packages(vafclusterem_pkg_dir, repos = NULL, type = "source", lib = r_lib_dir)
}
