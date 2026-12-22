# MONDRIAN → INSCITE → B-SCITE workflow

Converts [MONDRIAN](https://github.com/JohannesGawron/MONDRIAN) (Tapestri scDNA) output into
INSCITE `SingleCellData` h5ad files, one per `{patient}/{sample}/{library}`, prepares
[B-SCITE](https://algo-cancer.github.io/projects/bsite.html) input from it — scDNA-seq
always, plus matching CAPP-seq bulk data for samples that configure a `cappseq_patient` —
and, for those same samples, runs B-SCITE itself:

```
results/{patient}/{sample}/{library}/single_cell.h5ad
results/{patient}/{sample}/{library}/bscite/scdna/input.SC                  # scDNA-only, intermediate
results/{patient}/{sample}/{library}/bscite/scdna/mutation_order.txt        # scDNA-only, intermediate
results/{patient}/{sample}/{library}/bscite/reconciled/input.SC             # union, unfiltered, intermediate
results/{patient}/{sample}/{library}/bscite/reconciled/mutation_order.txt   # union, unfiltered, intermediate
results/{patient}/{sample}/{library}/bscite/input.SC                        # final (see "Reconciliation")
results/{patient}/{sample}/{library}/bscite/mutation_order.txt              # final
results/{patient}/{sample}/{library}/bscite/input.bulk                      # only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/output.matrices                 # B-SCITE's output; only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/clonal_tree.mutations.tsv       # compressed clonal tree; only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/clonal_tree.parents.tsv
results/{patient}/{sample}/{library}/bscite/clonal_tree.gv
results/{patient}/{sample}/{library}/bscite/clonal_tree.png                 # rendered clonal_tree.gv; only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/variant_pathogenicity.tsv       # DLBCL driver-gene flags; only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/clonal_tree.driver_mutations.tsv  # per-clone new driver mutations
results/{patient}/{sample}/{library}/bscite/clonal_structure.h5ad           # INSCITE ClonalStructure; only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/cell_assignment.tsv            # cell -> clone, for SingleCellData.set_cell_assignment
results/{patient}/{sample}/{library}/bscite/clonal_structure.simplified.h5ad  # clustered clones; only if cappseq_patient is set
results/{patient}/{sample}/{library}/bscite/cell_assignment.simplified.tsv
results/{patient}/{sample}/{library}/bscite/clonal_structure.simplified.driver_mutations.tsv  # per-cluster driver genes since the reference clone
results/{patient}/{sample}/{library}/cappseq_data.h5ad                     # INSCITE CappseqData; only if cappseq_patient is set
results/{patient}/{sample}/{library}/inscite/clonal_structure.png          # only if cappseq_patient is set
results/{patient}/{sample}/{library}/inscite/cappseq_data.png
results/{patient}/{sample}/{library}/inscite/fish_independent.png
results/{patient}/{sample}/{library}/inscite/fish_dependent_projected.png
results/{patient}/{sample}/{library}/inscite_simplified/clonal_structure.png  # same, against the simplified structure
results/{patient}/{sample}/{library}/inscite_simplified/cappseq_data.png
results/{patient}/{sample}/{library}/inscite_simplified/fish_independent.png
results/{patient}/{sample}/{library}/inscite_simplified/fish_dependent_projected.png
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/run_info.json  # start time, commit, uncommitted changes, config
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/chain_{c}/best_tree.json  # INSCITE tree search, one dir per chain
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/chain_{c}/score_trace.txt
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/chain_{c}/summary.json
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/clonal_evolution.json  # dependent fit with purity on the best chain's tree
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/fish.png
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/summary.json
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/clonal_tree.gv   # the fitted tree: variants, first appearance, fitness per clone
results/{patient}/{sample}/{library}/inscite_tree/{run_id}/clonal_tree.png  # rendered clonal_tree.gv
```

Pipeline: `mondrian_to_single_cell` → `preprocess_bscite` (scDNA-only) → `reconcile_bscite`
(merges in CAPP-seq variants, if configured — the one explicit step where the two datasets
meet) → `filter_bscite_variants` (drops variants with weak CAPP-seq support, if configured)
→ `preprocess_bscite_bulk` (CAPP-seq only, if configured) → `run_bscite` (if configured) →
`compress_bscite_tree` (if configured) → `bscite_clonal_structure` (if configured) →
`simplify_clonal_structure` (if configured; clusters clones that are hard to tell
apart) → `render_clonal_tree` (if configured). `preprocess_bscite`'s own output never depends on
CAPP-seq config — see "Reconciliation" below. Separately, `preprocess_cappseq` (if
configured) builds `cappseq_data.h5ad` straight from the raw CAPP-seq bulk tables,
independent of the B-SCITE side entirely — see "CappseqData" below. `run_inscite` (if
configured) is where the two meet again — see "Fitting INSCITE" below.
`run_inscite_simplified` is exactly `run_inscite`, but against
`simplify_clonal_structure`'s simplified clonal structure instead.
`inscite_tree_search` → `inscite_fit_best_tree` (if configured) is the path without
B-SCITE: INSCITE's own tree search on `single_cell.h5ad` + `cappseq_data.h5ad`, then
the dependent fit with tumour purity — see "INSCITE tree search" below.

## Running the pipeline

All commands run from `workflow/`.

**1. Configure.** List the libraries in a config file (`samples`, with
`cappseq_patient` for the CAPP-seq-dependent rules) and set MONDRIAN's and CAPP-seq's
directories. `config/config.yaml` is the default; for another file, pass
`--configfile` instead of editing the Snakefile's `configfile:` line. `--configfile`
(like `--config` and `--allowed-rules`) takes several values, so put targets *before*
it, or end the options with `--`:

```bash
pixi run -e workflow snakemake -n <targets> --configfile config/<file>.yaml
pixi run -e workflow snakemake -n --configfile config/<file>.yaml -- <targets>
```

A target's patient/sample/library must match a `samples` entry of the loaded config
exactly; otherwise rules that look the sample up (e.g. `preprocess_cappseq`) fail
with a `KeyError`.

**2. Choose a run ID (tree search only).** Every INSCITE tree-search run writes to
`results/<patient>/<sample>/<library>/inscite_tree/<run_id>/`, so runs never
overwrite each other. Use a new ID per run, e.g. the date plus a letter
(`2026-12-22a`). Name it in the target path, or pass `--config run_id=…`; `rule all`
refuses to run without it. Reusing an ID doesn't start a new run: Snakemake keeps
the existing outputs.

**3. Commit, then dry-run.** Commit the code and config first: the run's
`run_info.json` records the commit HEAD points to and whether tracked files had
uncommitted changes, so a committed state is what makes a result traceable. Then
check what would run:

```bash
# everything in the config (B-SCITE path, INSCITE fits, tree search for run_id)
pixi run -e workflow snakemake -n --config run_id=2026-12-22a

# only the tree search for one library
pixi run -e workflow snakemake -n \
    results/<patient>/<sample>/<library>/inscite_tree/2026-12-22a/fish.png \
    results/<patient>/<sample>/<library>/inscite_tree/2026-12-22a/clonal_tree.png
```

Check each job's "reason" line: if a rule you didn't expect reruns (e.g.
`preprocess_cappseq` after its script changed), decide whether that is wanted before
running.

**4. Run on the cluster.** Don't run on a login node. Either submit one job that runs
the whole pipeline, with enough cores for the 4 chains in parallel and enough time
for the longest chain plus the fit:

```bash
sbatch --cpus-per-task=4 --time=50:00:00 --wrap="pixi run -e workflow snakemake --cores 4 \
    results/<patient>/<sample>/<library>/inscite_tree/2026-12-22a/fish.png \
    results/<patient>/<sample>/<library>/inscite_tree/2026-12-22a/clonal_tree.png"
```

or let Snakemake submit every job separately with the SLURM executor (in the
`workflow` environment); each chain job then asks for its own `runtime`
(`inscite_tree_search_params.runtime_minutes`, 48 h by default):

```bash
pixi run -e workflow snakemake --executor slurm --jobs 8 --config run_id=2026-12-22a
```

With the executor, Snakemake itself must stay alive for the whole run (start it in
`tmux`/`screen`, or inside a small long-running `sbatch` job).

**5. Record the run.** Outputs are listed above; for the tree search, look first at
each chain's best score in `inscite_tree/<run_id>/chain_*/summary.json`: chains whose
best scores differ by much more than a few log units haven't found the same mode.
Note the run ID, what changed against the previous run and the result in a lab
journal.

The `workflow` pixi environment (see `pyproject.toml`) has Snakemake, the SLURM executor
plugin, and INSCITE's dependencies, so `--use-conda` isn't needed; outside pixi,
`snakemake --use-conda` builds `envs/anndata.yaml` instead.

Load the result with `SingleCellData.from_h5ad(...)`; `ClonalStructure.from_scDNA(...)`
works on it directly, since clone assignments are included.

## What goes into the h5ad

| Field | Content | MONDRIAN source |
|---|---|---|
| `var_names` | `chr1:203275512:C/T` | `NAME` (`chr1.203275512.C_T(BTG2)`) of `dna/variants/*.variants.COMPASS.filtered.csv` |
| `layers["total_alleles"]`, `["variant_alleles"]`, `["genotype"]` | per-cell ref+alt, alt, genotype (0/1/2, 3 = no call) | per-cell `ref:alt:genotype` entries of the same file |
| `obs["cell_assignment"]` | `Clone_<node>` | `COMPASS/*.COMPASS_cellAssignments.tsv` |
| `varm["clonal_copy_numbers"]` | copy number per variant × clone (at the variant's amplicon) | `dna/read_depth/*.read_depths_COMPASS_clustering_denoised_pseudobulk.clonal_copy_numbers.csv` |
| `varm["clonal_variant_copies"]` | mutated copies per variant × clone, derived as `round(mean VAF by clone × clonal copy number)` | variants file and clonal copy-number table |
| `var` | `gene`, `amplicon`, `mondrian_name`, and MONDRIAN's annotation/filter flags (`germline_or_false_positive`, `CNV_affected`, …) — kept, not applied | variants file |
| `uns` | `reference_genome` (hg19), `patient`, `sample`, `library` | config |

COMPASS doublets are dropped (MONDRIAN already leaves them out of the variants file).
Libraries whose COMPASS run failed make the rule fail with an explicit error — leave them
out of the config.

## B-SCITE input

`input.SC` is B-SCITE's ternary single-cell matrix (whitespace-separated, no header, one
row per mutation and one column per cell — verified against B-SCITE's own
`src/findBestTrees.cpp::getDataMatrix`, not just its README). It's built from the h5ad's
`layers["genotype"]`, collapsing MONDRIAN/COMPASS's het (1) and hom (2) calls to B-SCITE's
single "present" value (1), since B-SCITE has no zygosity concept — `0`/`3` (wt/no-call)
map straight across to B-SCITE's absent/missing.

`mutation_order.txt` lists the variants in the exact row order used in `input.SC`/`input.bulk`
— needed to map B-SCITE's output (which refers to mutations only by row index) back to
variant identities.

`input.bulk` is B-SCITE's tab-separated bulk file (`ID  Chromosome  Position  MutantCount
ReferenceCount  INFO`, one header line — verified against B-SCITE's own
`src/findBestTrees.cpp::readMutationsFromBulkFile`), built from `<cappseq_patient>-P<n>...`
CAPP-seq variant-call tables under `cappseq_directory` (`inscite_py.data.cappseq`'s raw
format), one per pseudotime. `MutantCount`/`ReferenceCount` are `;`-joined per-pseudotime
read counts (`ReferenceCount` = depth - supporting reads, not total depth).

## Reconciliation

**The scDNA-seq and CAPP-seq variant panels don't have to match** (different assays,
different filtering). Reconciling them is a separate, explicit step (`reconcile_bscite`)
rather than folded into scDNA conversion — `preprocess_bscite`'s own output
(`bscite/scdna/input.SC`) is always scDNA-only and never depends on whether a sample
happens to have CAPP-seq data configured; anyone reading its row count doesn't need to
also know about `cappseq_patient`.

`reconcile_bscite` runs for every sample (every sample needs a final `bscite/input.SC`),
but only actually merges in CAPP-seq data for samples with `cappseq_patient` set —
otherwise it's a pass-through of the scDNA-only files. When both are present,
`mutation_order` is their *union*, not either one alone: a variant CAPP-seq called but
scDNA-seq didn't gets genotype `3` (no call) for every cell in `input.SC`; a variant
scDNA-seq called but CAPP-seq didn't gets `0` mutant / `0` reference reads for every
pseudotime in `input.bulk` (in `preprocess_bscite_bulk`). Either way it's padded, not
dropped — dropping it would silently discard real information the other assay does have.

After reconciliation, `filter_bscite_variants` drops any variant CAPP-seq detected
(mutant-read support > 0) in fewer than `MIN_BULK_SAMPLES_DETECTED` (2) bulk samples —
including one detected in none of them (e.g. a variant only scDNA-seq called). A variant
seen in at most one sample is more likely panel noise/an artifact than a real, trackable
mutation. Like `reconcile_bscite`, it's a pass-through with no CAPP-seq data configured.

## Running B-SCITE

`run_bscite` invokes a pre-built B-SCITE executable (`bscite_executable` in the config) —
this workflow doesn't compile B-SCITE itself, since it needs CPLEX (a licensed optimization
solver) to build; point `bscite_executable` at one you've already built (see B-SCITE's own
README for build instructions). `-n`/`-m` (mutation/cell counts) are derived from
`input.SC`'s own dimensions rather than kept in the config, so they can't drift out of sync
with it; `bscite_params` (`fd`/`ad`/`r`/`l` — false-discovery rate, allele-dropout rate,
MCMC repeats, MCMC loops) are B-SCITE's own parameters, verified against its
`testExample/run_B-SCITE.py` — `fd`/`ad` are the scDNA assay's real error rates, not
universal constants, so tune them to the actual data rather than trusting the defaults
(which just match B-SCITE's own example). Output: only `output.matrices` (ancestry
matrix — see B-SCITE's own README for how to interpret it); `mutation_order.txt` maps
a row/column index back to a variant.

B-SCITE's own `.gv`/`.newick` tree-output code (and the `-names`/`-a` flags feeding
it) is dead in the version of B-SCITE this workflow links: the writing loop in
`src/findBestTrees.cpp::main` is wrapped in a `/* ... */` block comment, and even
enabled it names files `<prefix>_ml<i>.gv`/`.newick`, not `<prefix>.gv`/`.newick` —
declaring those as rule outputs would fail Snakemake's missing-output check on every
run, so this workflow doesn't. Nothing downstream needs them either: cell -> clone
attachment is *not* taken from B-SCITE's own `-a` flag — see "Converting to INSCITE's
clonal structure and cell assignment" below for how it's computed instead.

## Compressing into a clonal tree

`compress_bscite_tree` implements B-SCITE's own README section "Compression of mutation
trees into clonal trees": a branch-point mutation (the root, or a node with >=2 children
in the best-scoring tree from `output.matrices`) is always its own clone; only a maximal
unbranched run of mutations strictly between two such points is a candidate to merge.
Which of a chain's mutations actually belong together is decided by B-SCITE's own
`VAFclusterEMpackage` — a Gaussian-mixture EM over each mutation's bulk VAF (from
`input.bulk`) — not by tree structure alone; consecutive mutations the EM assigns the same
cluster collapse into one clonal-tree node. `VAFclusterEMpackage`'s R package is installed
(exactly as its own instructions say: `install.packages(path, repos=NULL, type="source")`)
from `<bscite_executable's repo root>/VAFclusterEMpackage/VAFclusterEM`, into a
pipeline-local library directory, the first time it's needed.

Output: `clonal_tree.mutations.tsv` (`clone_id`, `mutations` — `;`-joined member variant
ids; clone `0` is always the root, with no members), `clonal_tree.parents.tsv` (`clone_id`,
`parent_clone_id` — the root has no row), and `clonal_tree.gv` (Graphviz, for
visualization, matching B-SCITE's own `.gv` convention).

**Controlling how much a chain compresses:** left alone, `bestAICsearch` tries every
cluster count up to a chain's own length and picks whichever minimizes its AIC — a
weak, `+1`-per-cluster complexity penalty (not the standard `+2`) that, combined with
realistically high per-chain read coverage, tends to bias the search toward maximal
fragmentation on real, noisy bulk data (e.g. 255 mutations collapsing into 250
clones — barely any compression at all). `compress_bscite_params.
max_clusters_per_chain` (config, unset by default) caps `bestAICsearch`'s own search
range per chain, matching B-SCITE's own `VAFclusterEMpackage/commandLineExample.txt`
convention (`Rscript clusterVAFs.R example.input example.output 8` — the `8` is this
same cap); a chain longer than the cap can still only merge down to the cap's cluster
count, trading away some bulk-VAF-driven resolution for a smaller, more interpretable
tree.

**Performance:** chains are independent, so they're clustered concurrently, one
`Rscript` subprocess per chain at a time, up to the rule's `threads` (8 by default —
override with `--set-threads compress_bscite_tree=N`). This matters in practice: on
real, noisy bulk data, B-SCITE's own `bestAICsearch` can be slow per chain (it tries
every cluster count up to the chain's length until the AIC stops improving, each with
40 EM restarts), so a tree with many multi-mutation chains genuinely benefits from
running several at once rather than one after another. Run this (and the rest of the
pipeline) via `sbatch` with `--cpus-per-task` matching (or exceeding)
`compress_bscite_tree`'s `threads`, not interactively on a login node — sustained heavy
computation there is against typical HPC etiquette and risks being killed by a
watchdog. `VAFclusterEMpackage` is still installed exactly once, synchronously, before
any chain is clustered — installing it from several concurrent processes into the same
library directory would race.

## Converting to INSCITE's clonal structure and cell assignment

`bscite_clonal_structure` (`scripts/bscite_to_inscite.py`) turns the compressed
clonal tree into two INSCITE-native artifacts:

- `clonal_structure.h5ad`, loadable via `ClonalStructure.from_h5ad(...)`.
- `cell_assignment.tsv` (`cell_id`, `clone_id`), loadable via
  `pandas.read_csv(...).set_index("cell_id")["clone_id"]` and passed straight to
  `SingleCellData.set_cell_assignment(...)`. Clone ids are `bscite_clone_<n>` —
  prefixed so they're never confused with the original MONDRIAN/COMPASS
  `Clone_<node>` labels already in `single_cell.h5ad`'s own `cell_assignment` column;
  this is a *separate*, B-SCITE-derived assignment.

A clone's genotype is the union of its own member mutations and every ancestor
clone's (the standard infinite-sites convention — a clone carries every mutation its
lineage acquired, not just the ones assigned to its own clonal-tree node). Since
B-SCITE's clones don't correspond to any independently known copy-number state
(they're derived from the mutation tree alone, not from MONDRIAN/COMPASS),
`clonal_structure.h5ad` assumes diploidy throughout (`total_alleles=2` everywhere)
rather than a real, measured copy number — `variant_alleles=1` if the clone's
genotype carries the variant, else `0`, so a present variant reads as a
heterozygous VAF of 0.5 (not a homozygous 1.0) and an absent one as 0.0. A deliberate
simplification, not an attempt at quantitative copy number.

**Cell attachment is scored directly against each compressed clone, not taken from
B-SCITE's own `-a` flag.** B-SCITE's `-a` output scores every cell against the
*original, uncompressed* mutation-tree nodes; a cell's best-scoring node there can sit
partway through a chain that `compress_bscite_tree` then merges into a single, larger
clone (chains are merged by clustering their *bulk* VAFs, a signal a per-cell
attachment score never sees) — mapping that node to its post-compression clone would
silently credit the cell with every mutation the clone's *other*, later member
mutations added, not just the ones its own single-cell data actually supports. Instead,
`bscite_to_inscite.py` reuses B-SCITE's own per-mutation log-likelihood formula
(`compute_log_scores`/`score_cells_against_clones`, verified against
`src/output.cpp::attachmentPoints`/`src/scoreTree.cpp::getLogScores` — B-SCITE's own
attachment-scoring source) but applies it to each clone's cumulative genotype directly,
using `bscite/input.SC` and the same `fd`/`ad` error rates `run_bscite` itself was
invoked with. A cell's clone is whichever scores highest; an exact tie (vanishingly
unlikely with continuous log-scores) breaks toward the lowest clone id.
`relative_proportions` is the fraction of cells assigned to each clone this way.

## Simplifying the clonal structure

`simplify_clonal_structure` (`scripts/simplify_clonal_structure.py`) addresses a
practical problem: `bscite_clonal_structure` can produce a clonal structure with as
many clones as the compressed clonal tree has nodes, many of which differ from each
other by only one or two variants and aren't really distinguishable in practice. It
clusters clones via average-linkage hierarchical clustering on Hamming distance
between clones' binary `variant_alleles` genotypes — the natural distance metric for
binary presence/absence vectors — but doesn't cut that clustering at a fixed clone
count. Instead, the final clone count is chosen automatically, by minimizing

    -2 * cluster_log_likelihood(k) + prior_strength * (k - k_prior)**2

over candidate cluster counts `k`. The first term is a real fit measure (a Bernoulli
log-likelihood of each clone's genotype against its cluster's own empirical
per-variant presence proportion, mirroring `compress_bscite_tree`'s own AIC-style
search); the second is a Gaussian-prior-style penalty centered at
`simplify_clonal_structure_params.k_prior` (your preferred/expected clone count) —
`prior_strength` is that prior's precision: `0` disables it entirely (pure fit, which
trivially prefers one cluster per original clone), and a very large value effectively
forces exactly `k_prior` regardless of what the data alone would suggest.

A cluster's consensus genotype, per variant, is a plain majority vote across its
member clones (at least half carry it → present, an exact tie rounds toward
presence) — deliberately *not* the infinite-sites cumulative union
`bscite_clonal_structure` itself uses to build each original clone's genotype: a
simplified clone here is a practical, one-off summary of several already-built
clones, not a phylogenetically principled genotype in its own right. As in
`clonal_structure.h5ad`, diploidy is assumed throughout, so a present consensus
variant reads as a heterozygous VAF of 0.5, not a homozygous 1.0.
`relative_proportions` is the sum of a cluster's member clones' own (merging clones
doesn't change any cell's attachment, only which broader group its clone now belongs
to); `cell_assignment.tsv` is rewritten to map every cell straight to its new,
merged clone id (`simplified_clone_<n>` — distinct from `bscite_clonal_structure`'s
own `bscite_clone_<n>` labels, since this is a separate, coarser clone set), so it
stays a valid `SingleCellData.set_cell_assignment` input.

## Rendering the clonal tree

`render_clonal_tree` renders `clonal_tree.gv` to `clonal_tree.png` via Graphviz's
`dot` (the `graphviz` pixi package, not a Python binding — just the CLI), for a quick
visual check of tree size/shape without needing a separate Graphviz install or
viewer.

## Annotating variants for DLBCL pathogenicity

`annotate_variant_pathogenicity` (`scripts/annotate_pathogenicity.py`) flags which of
the clonal tree's variants are in a gene recurrently implicated as a driver in
diffuse large B-cell lymphoma (DLBCL), and reports, per clone, which of its own
newly-acquired mutations (relative to its direct ancestor clone) are among them.

The driver-gene reference, `data/dlbcl_driver_genes.csv`, is a curated compilation
from three major peer-reviewed DLBCL genomics studies (Reddy et al. 2017 *Cell*,
Chapuy et al. 2018 *Nat Med*, Schmitz et al. 2018 *NEJM*/LymphGen) — not a full
reproduction of any one paper's complete supplementary gene table; see that file's
own `source` column for which study/studies list each gene, and extend it directly
(a plain `gene`/`pathway_or_role`/`source` CSV) for genes from your own reading of
the primary literature.

A variant's gene is preferably `single_cell.h5ad`'s own `var["gene"]` column
(MONDRIAN's own annotation, not re-derived here). A CAPP-seq-only variant added
during `reconcile_bscite`'s union has no MONDRIAN-derived gene name at all, so for
those (only), the driver-gene reference doubles as a genomic-coordinate lookup: if
the variant's own `chr:pos` (parsed from its `chr<chr>:<pos>:<ref>/<alt>` id) falls
inside one of the 51 curated genes' hg19 intervals (`data/dlbcl_driver_genes.csv`'s
own `chr_hg19`/`start_hg19`/`end_hg19` columns), it's identified as that gene — never
a general-purpose gene mapper, but that's exactly what pathogenicity annotation
needs. `variant_pathogenicity.tsv`'s `gene_source` column records which of the two
identified each variant's gene (`"mondrian"`, `"coordinate"`, or `""` if neither
could). A clone's "new" mutations are exactly `compress_bscite_tree`'s own per-clone
`clonal_tree.mutations.tsv` entries, not a recomputed cumulative-set difference: that
file's own construction already assigns each mutation to the single clone where it's
first acquired, so a clone's own entry there *is* "acquired relative to the direct
ancestor" by construction.

Output: `variant_pathogenicity.tsv` (`variant`, `gene`, `gene_source`,
`is_dlbcl_driver`, `dlbcl_driver_source`, one row per variant in the clonal tree) and
`clonal_tree.driver_mutations.tsv` (`clone_id`, `driver_mutations`, `driver_genes`,
`;`-joined and empty for a clone with no driver hits among its own new mutations —
always empty for the root clone).

`annotate_variant_pathogenicity_simplified` runs the same driver-gene reference (and
the same MONDRIAN/coordinate gene lookup) against `simplify_clonal_structure`'s flat-
clustered structure instead. That structure has no direct-ancestor relationships at
all (see its own section above), so there's no well-defined "new since parent" there
— instead, each simplified clone's summary is *cumulative since the reference clone*
(`simplified_clone_0`, forced to the wild-type/unmutated genotype): every DLBCL-driver
gene the clone's own consensus genotype carries that the reference clone doesn't.
Output: `clonal_structure.simplified.driver_mutations.tsv`, same two columns as
`clonal_tree.driver_mutations.tsv` above.

## CappseqData

`preprocess_cappseq` (`scripts/preprocess_cappseq.py`) builds `cappseq_data.h5ad`
directly from the raw CAPP-seq bulk tables, loadable via
`CappseqData.from_h5ad(...)` — entirely independent of the scDNA-seq/B-SCITE side
(no `mutation_order.txt`/reconciliation involved at all): `CappseqData` is
"longitudinal read counts, independent of any clonal structure" (see
`inscite_py.types`'s module docstring), so whoever later pairs it with a
`ClonalStructure` (e.g. `run_inscite`, below) reconciles the two variant panels
themselves — `run_inscite` does it with `inscite_py.types.reconcile_variants`
(shared variants only for a CAPP-seq/clonal-structure pair, sorted by genomic
position, with a warning about any variant present in only one of them).

One row per pseudotime (one per CAPP-seq bulk table for that sample's
`cappseq_patient`); `pseudotime_points` is each table's real elapsed time in months
since the patient's single-cell biopsy (time 0; the first CAPP-seq sample can be
later, see "INSCITE tree search"), looked up from `metadata.csv`'s own
`CAPP-ID`/`months` columns (a manually-curated reference file, not generated by this
pipeline — see `scripts/preprocess_cappseq.py`'s module docstring) — not an arbitrary
per-pseudotime ordinal, since `run_inscite`/`run_inscite_purity_corrected` (below)
both read `pseudotime_points` straight off this h5ad and fit against it directly. A
variant missing from one pseudotime's table (rare — CAPP-seq panels are normally
fixed across timepoints) gets `0` mutant / `0` reference reads for that timepoint,
not dropped — same padding convention as `preprocess_bscite.py`'s `build_bulk_table`.

## Fitting INSCITE

`run_inscite` (`scripts/run_inscite.py`) is where the B-SCITE-derived clonal
structure and the CAPP-seq longitudinal data finally meet: it loads both h5ads,
restricts them to their shared variants (`bscite_clonal_structure`'s and
`preprocess_cappseq`'s outputs are built independently and aren't guaranteed to
cover the same variant panel), plots each on its own, fits INSCITE in both modes
(`Inscite.fit`), and plots the fitted dynamics.

The two modes' plots differ in an important way: `"dependent"` (growth-rate) mode
has a parametric model of clonal dynamics, so its plot also projects
`inscite_fit_params.prediction_horizon` pseudotime units past the last observed
timepoint — rendered fading out via `plot_fish`'s own `most_recent_time_point`, so
the projected region is visually distinct from what was actually observed.
`"independent"` mode fits free, per-timepoint clone fractions with no dynamics
model at all, so there is nothing principled to extrapolate with — its plot covers
only the observed timepoints.

`inscite_fit_params` (config) also sets `fix_initial_timepoint` (whether the first
CAPP-seq timepoint's clone fractions are held fixed at the clonal structure's own
`relative_proportions`, or fit freely too) and `n_restarts`/`random_seed` (passed to
`Inscite.fit` as-is — `random_seed` defaults to a fixed value, not `None`, so the
pipeline's own plots are reproducible across runs).

`run_inscite_simplified` runs the exact same script against
`simplify_clonal_structure`'s simplified clonal structure instead of
`bscite_clonal_structure`'s original one (output under `inscite_simplified/` rather
than `inscite/`) — same `inscite_fit_params`, same algorithm, just fewer, coarser
clones to fit against.

## INSCITE tree search

`inscite_tree_search` and `inscite_fit_best_tree` (`scripts/run_inscite_tree_search.py`)
infer the clonal tree with INSCITE itself instead of B-SCITE, from
`single_cell.h5ad` and `cappseq_data.h5ad`:

0. **Run directory and record:** every run writes to `inscite_tree/<run_id>/`, so runs
   never overwrite each other. `run_id` is required: name it in the target path, or
   pass `--config run_id=…` (needed for `rule all`). Before the chains start,
   `inscite_run_info` writes `run_info.json`: the start time, the commit HEAD points
   to, whether tracked files had uncommitted changes, the run ID and the complete
   config. Commit before a real-data run, so the commit identifies the code.

1. **Variants:** the union of both data sets' variants
   (`inscite_py.types.reconcile_variants`, zero coverage where a technology doesn't
   measure a variant), minus variants that can't be dated: not in the single-cell
   data and never supported by a CAPP-seq read (logged and listed in each chain's
   `summary.json`). **Time 0** is the single-cell sample: CAPP-seq samples must not
   lie before it, and if no CAPP-seq sample was taken at 0, an empty (zero-depth)
   time point is added there, so dating and the growth model still start at 0.
2. **Tree search** (`inscite_tree_search`, one job per chain, `n_chains` chains,
   chain c with seed `seed + c`): `SingleCellModel.search_tree` with the independent
   CAPP-seq score, from a random tree with `start_subclones` subclones, for
   `n_iterations` iterations, with at most `max_subclones` subclones. The single-cell
   site parameters are fixed in the config. Each chain writes its best tree, score
   trace and a summary (scores, acceptance per move, run time).
3. **Fit** (`inscite_fit_best_tree`): the tree of the chain with the highest log
   posterior, fitted with `CappseqModel.fit(mode="dependent", tree=...)` and a
   Gaussian-process prior on tumour purity (`purity_length_scale`,
   `purity_amplitude`, `purity_mean`; months). Writes `clonal_evolution.json`, a fish
   plot projected `prediction_horizon` months past the last time point, and a summary
   with the chosen chain and every chain's score. Without a CAPP-seq sample at 0,
   the initial tumour composition is fixed from the single cells: each clone's
   posterior-mean number of attached cells, plus 0.5 per clone present at 0,
   normalised (`initial_condition_fixed` in the summary); the purity at 0 is still
   fitted, since the cells' healthy fraction is the tissue's, not the plasma's.
4. **Tree graph** (`inscite_tree_graph` → `render_inscite_tree`): the fitted tree as
   `clonal_tree.gv` and `clonal_tree.png`. Each clone shows its own number of
   variants (not inherited ones), its first appearance (months) and its relative
   fitness; the fitness reference (fitness 1, the lowest-numbered tumour clone
   present at the first time point) is marked. Clone 0 is healthy tissue.

Chains are only compared by their best score; there is no convergence check yet.
Each chain job asks for `runtime_minutes` (48 h by default; about 0.035 s per
iteration was measured on simulated data with 99 variants, more with more variants).
All settings: `inscite_tree_search_params` in `config/config.yaml`.
