#!/usr/bin/env Rscript
# Minimal CLI driver for B-SCITE's VAFclusterEMpackage (github.com/smalikic/B-SCITE),
# installed exactly as its own README prescribes:
#   install.packages(PATH_SOURCE_FOLDER, repos=NULL, type="source")
# (bestAICsearch.R calls VAFclusterEM::VAFclusterEM(...) internally -- a namespace-
# qualified call, which requires the package to actually be installed; merely
# source()-ing the .R files isn't enough.) Installed into a pipeline-local library
# directory, not the ambient R install, and skipped if already present there.
# Mirrors VAFclusterEMpackage/clusterVAFs.R's own logic; see compress_bscite_tree.py's
# module docstring for how this fits into the overall tree-compression step.
#
# Usage: Rscript cluster_vafs.R <vafclusterem_pkg_dir> <r_lib_dir> <input.tsv> <output.tsv> <maxK> <coverage>
args <- commandArgs(trailingOnly = TRUE)
vafclusterem_pkg_dir <- args[1]
r_lib_dir <- args[2]
input_path <- args[3]
output_path <- args[4]
maxK <- as.numeric(args[5])
coverage <- as.numeric(args[6])

dir.create(r_lib_dir, recursive = TRUE, showWarnings = FALSE)
if (!requireNamespace("VAFclusterEM", quietly = TRUE, lib.loc = r_lib_dir)) {
    install.packages(vafclusterem_pkg_dir, repos = NULL, type = "source", lib = r_lib_dir)
}
library(VAFclusterEM, lib.loc = r_lib_dir)

# VAFclusterEMpackage/clusterVAFs.R divides its input by 2: inputs are naive diploid-
# heterozygous clonal-fraction estimates (2 x VAF), converted back to VAF space here
# for the read-count noise model (sdfromcoverage's binomial approximation).
# check.names=FALSE: mutation ids contain ':'/'/' (chr<chr>:<pos>:<ref>/<alt>), which
# read.table's default make.names() sanitization would otherwise mangle.
datas <- read.table(input_path, sep = "\t", header = TRUE, check.names = FALSE) / 2
mutation_ids <- colnames(datas)

AICsearch <- bestAICsearch(
    dataVec = datas, minK = 1, maxK = maxK, coverage = coverage,
    startseed = 100, nIterations = 40, breakOnIncrease = TRUE, verbose = FALSE
)
AICs <- sapply(AICsearch, function(x) x$AIC)
clusterAssignment <- AICsearch[[which.min(AICs)]]$newclustermembership

output <- as.data.frame(t(as.matrix(clusterAssignment)))
colnames(output) <- mutation_ids
write.table(output, output_path, sep = "\t", row.names = FALSE, col.names = TRUE, quote = FALSE)
