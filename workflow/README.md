# MONDRIAN → INSCITE workflow

Converts [MONDRIAN](https://github.com/JohannesGawron/MONDRIAN) (Tapestri scDNA) output into
INSCITE `SingleCellData` h5ad files, one per `{patient}/{sample}/{library}`:

```
results/{patient}/{sample}/{library}/single_cell.h5ad
```

List the libraries to convert and MONDRIAN's `output_directory` in `config/config.yaml`, then:

```bash
cd workflow
pixi run -e workflow snakemake --cores 4 -n   # dry run
pixi run -e workflow snakemake --cores 4
```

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
| `varm["clonal_variant_copies"]` | mutated copies per variant × clone | `dna/variants/*.alternative_allele_count.clone_level.tsv` |
| `var` | `gene`, `amplicon`, `mondrian_name`, and MONDRIAN's annotation/filter flags (`germline_or_false_positive`, `CNV_affected`, …) — kept, not applied | variants file |
| `uns` | `reference_genome` (hg19), `patient`, `sample`, `library` | config |

COMPASS doublets are dropped (MONDRIAN already leaves them out of the variants file).
Libraries whose COMPASS run failed make the rule fail with an explicit error — leave them
out of the config.
