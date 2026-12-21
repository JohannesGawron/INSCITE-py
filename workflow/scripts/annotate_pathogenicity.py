"""Annotate clonal-structure variants for pathogenicity, specifically whether each is
in a gene recurrently implicated as a driver in diffuse large B-cell lymphoma
(DLBCL) — and, per clone, which of its own newly-acquired mutations are among them.

Driver-gene reference: `workflow/data/dlbcl_driver_genes.csv`, a curated compilation
from three major peer-reviewed DLBCL genomics studies (not a full reproduction of any
one paper's complete supplementary gene table — see that file's own `source` column
for which study/studies list each gene):
    Reddy2017            Reddy et al., Cell 2017, "Genetic and Functional Drivers of
                          Diffuse Large B Cell Lymphoma" (whole-exome/transcriptome
                          sequencing of 1,001 DLBCLs; ~150 significantly mutated
                          genes reported in that paper's own supplementary tables).
    Chapuy2018           Chapuy et al., Nat Med 2018, "Molecular subtypes of diffuse
                          large B cell lymphoma..." (304 primary DLBCLs; defined the
                          C1-C5 genetic clusters).
    Schmitz2018_LymphGen Schmitz et al., NEJM 2018, "Genetics and Pathogenesis of
                          Diffuse Large B-Cell Lymphoma" (the LymphGen genetic
                          subtypes: MCD, BN2, N1, EZB, ...).
Extend that file directly (it's a plain CSV: `gene`, `pathway_or_role`, `source`,
`chr_hg19`, `start_hg19`, `end_hg19` -- 1-based closed hg19 intervals, e.g. from
mygene.info) if you want to add genes from your own reading of the primary
literature -- this module never needs to change to do so.

Gene assignment per variant is `single_cell.h5ad`'s own `var["gene"]` column
(populated by `mondrian_to_single_cell.py` from MONDRIAN's own variant annotation, not
re-derived here) when it has one. A CAPP-seq-only variant added during
`reconcile_bscite`'s union (see `preprocess_bscite.py`'s module docstring) has no
MONDRIAN-derived gene name at all, since it never went through MONDRIAN's own variant
annotation -- for exactly those (and only those; a variant with a real MONDRIAN gene
is never second-guessed), `gene_by_coordinate` instead checks whether the variant's
own `chr:pos` (parsed from its `chr<chr>:<pos>:<ref>/<alt>` id -- see
`preprocess_bscite.py`'s module docstring for that convention) falls inside one of
`dlbcl_driver_genes.csv`'s own 51 gene intervals. This is deliberately not a general-
purpose genomic-coordinate-to-gene mapper (it can only ever name one of these 51
genes, never any other) -- but that's exactly what pathogenicity annotation needs: a
CAPP-seq-only variant inside, say, BCL6's real hg19 span is a DLBCL driver hit
regardless of which side of the assay first observed it.

Two clonal structures can be annotated:

  * The original (`bscite_clonal_structure`/`compress_bscite_tree`-derived) tree,
    where "new" mutations for a clone are exactly `compress_bscite_tree.py`'s own
    per-clone `clonal_tree.mutations.tsv` entries, not a recomputed set difference:
    that file's whole construction already assigns each original mutation to the
    single clone where it's first acquired (the infinite-sites model
    `bscite_to_inscite.py`'s cumulative genotype relies on) — a clone's cumulative
    genotype is the union of its own entry there and every ancestor's, so its own
    entry *is* "acquired relative to the direct ancestor" by construction. The root
    clone's entry is always empty, so it always comes back with no new mutations, no
    special-casing needed.

  * `simplify_clonal_structure.py`'s simplified structure, a *flat* clustering with
    no infinite-sites tree at all (see that script's own module docstring — a
    simplified clone's consensus genotype is a majority vote, not a phylogenetically
    principled one, and simplified clones have no direct-ancestor relationship to
    speak of). The only structural feature that IS always well-defined there is the
    designated reference clone at row 0 (`simplified_clone_0`, forced to the
    wild-type/unmutated genotype -- see that script's module docstring). So instead
    of "new since direct ancestor" (undefined for a flat clustering), each simplified
    clone's driver summary here is *cumulative*: every DLBCL-driver gene its own
    consensus genotype carries that the reference clone doesn't -- i.e. every driver
    mutation that clone has acquired at some point since the founding/wild-type
    state, without attempting to further attribute it to one particular precursor
    clone among the (arbitrary, non-nested) other simplified clusters.

Kept free of `inscite_py` imports (only reads `var_names`/`obs_names`/`var["gene"]`/
`layers["variant_alleles"]` off an h5ad via plain `anndata`) so it runs in the
workflow's lightweight conda env.
"""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

# chr<chrom>:<pos>:<ref>/<alt>, as produced by mondrian_to_single_cell.py and by
# preprocess_bscite.py's own CAPP-seq-side variant ids -- duplicated locally rather
# than imported (Snakemake `script:` files aren't reliably importable from one
# another; see that module's own docstring for the same convention).
_VARIANT_ID_PATTERN = re.compile(
    r"^chr(?P<chr>[^:]+):(?P<pos>\d+):(?P<ref>[^/]+)/(?P<alt>.+)$"
)


def read_driver_genes(path: str | Path) -> pd.DataFrame:
    """`dlbcl_driver_genes.csv` read back, indexed by `gene` (uppercased, matching
    `read_variant_genes`'s own uppercasing -- gene-symbol case shouldn't matter for
    matching). Also carries that file's own `chr_hg19`/`start_hg19`/`end_hg19`
    columns, used by `gene_by_coordinate`.

    Raises:
        ValueError: if `path` lists the same gene more than once.
    """
    driver_genes = pd.read_csv(path)
    driver_genes["gene"] = driver_genes["gene"].str.upper()
    duplicates = sorted(set(driver_genes["gene"][driver_genes["gene"].duplicated()]))
    if duplicates:
        raise ValueError(f"{path} lists gene(s) more than once: {duplicates}")
    driver_genes = driver_genes.set_index("gene")
    driver_genes["chr_hg19"] = driver_genes["chr_hg19"].astype(str)
    return driver_genes


def read_variant_genes(single_cell_h5ad_path: str | Path) -> dict[str, str]:
    """variant id -> gene symbol (uppercased; `""` if MONDRIAN's own annotation had no
    gene for that variant), from an INSCITE `SingleCellData` h5ad's own `var["gene"]`
    column -- see module docstring for how a `""` here is then handled.

    A missing gene can round-trip through h5ad as `None`, `""`, or NaN (a float, if
    the column has a mix of strings and missing values) depending on how it got
    there -- `isinstance(gene, str)` catches exactly the real, non-missing case.
    """
    data = ad.read_h5ad(single_cell_h5ad_path)
    return {
        variant: (gene.upper() if isinstance(gene, str) else "")
        for variant, gene in zip(data.var_names, data.var["gene"])
    }


def parse_variant_locus(variant: str) -> tuple[str, int]:
    """`chr<chr>:<pos>:<ref>/<alt>` -> `(chr, pos)`.

    Raises:
        ValueError: if `variant` isn't in that format.
    """
    match = _VARIANT_ID_PATTERN.match(variant)
    if match is None:
        raise ValueError(f"'{variant}' isn't in 'chr<chr>:<pos>:<ref>/<alt>' format.")
    return match["chr"], int(match["pos"])


def gene_by_coordinate(variant: str, driver_genes: pd.DataFrame) -> str:
    """The driver gene (see module docstring) whose hg19 interval contains `variant`'s
    own position, or `""` if none of them do -- this can only ever name one of
    `driver_genes`'s own genes, never a variant's *actual* gene in general (see
    module docstring for why that's fine here). If a variant's position happens to
    fall inside more than one of these genes' intervals, the first (alphabetical,
    since `driver_genes` is indexed by gene) is returned.
    """
    chrom, pos = parse_variant_locus(variant)
    hits = driver_genes[
        (driver_genes["chr_hg19"] == chrom)
        & (driver_genes["start_hg19"] <= pos)
        & (pos <= driver_genes["end_hg19"])
    ]
    return "" if hits.empty else str(hits.index[0])


def annotate_variants(
    variant_order: list[str],
    variant_genes: dict[str, str],
    driver_genes: pd.DataFrame,
) -> pd.DataFrame:
    """One row per `variant_order` entry: its gene, how that gene was identified
    (`gene_source`: `"mondrian"`, `"coordinate"`, or `""` if neither could -- see
    module docstring), and whether that gene is a DLBCL driver.
    """
    genes = []
    gene_sources = []
    for variant in variant_order:
        gene = variant_genes.get(variant, "")
        if gene:
            gene_sources.append("mondrian")
        else:
            gene = gene_by_coordinate(variant, driver_genes)
            gene_sources.append("coordinate" if gene else "")
        genes.append(gene)
    is_driver = [bool(gene) and gene in driver_genes.index for gene in genes]
    return pd.DataFrame(
        {
            "variant": variant_order,
            "gene": genes,
            "gene_source": gene_sources,
            "is_dlbcl_driver": is_driver,
            "dlbcl_driver_source": [
                driver_genes.loc[gene, "source"] if hit else ""
                for gene, hit in zip(genes, is_driver)
            ],
        }
    )


def read_clonal_tree_mutations(path: str | Path) -> dict[int, list[str]]:
    """`compress_bscite_tree.py`'s `clonal_tree.mutations.tsv` read back into
    clone_id -> that clone's own (newly-acquired) member mutation ids. Duplicated
    from `bscite_to_inscite.py`'s own `read_clonal_tree` (kept local rather than
    imported -- Snakemake `script:` files aren't reliably importable from one
    another; also, unlike that function, this one doesn't need `clonal_tree.parents.
    tsv` at all -- see module docstring for why).
    """
    # keep_default_na=False: an empty `mutations` field (the root clone's) must read
    # back as "", not NaN (a float) -- pandas' default NA-sniffing would otherwise
    # silently turn it into one.
    mutations_df = pd.read_csv(path, sep="\t", keep_default_na=False)
    return {
        int(row.clone_id): (row.mutations.split(";") if row.mutations else [])
        for row in mutations_df.itertuples()
    }


def build_clone_driver_summary(
    clone_mutations: dict[int, list[str]], variant_annotation: pd.DataFrame
) -> pd.DataFrame:
    """One row per clone: which of its own new mutations (see module docstring) are
    DLBCL drivers, and which genes those are -- `""` for a clone with none (including
    the root, which never has any new mutations at all)."""
    annotation_by_variant = variant_annotation.set_index("variant")
    rows = []
    for clone_id in sorted(clone_mutations):
        mutations = clone_mutations[clone_id]
        driver_mutations = [
            m for m in mutations if annotation_by_variant.loc[m, "is_dlbcl_driver"]
        ]
        driver_genes = sorted(
            {annotation_by_variant.loc[m, "gene"] for m in driver_mutations}
        )
        rows.append(
            {
                "clone_id": clone_id,
                "driver_mutations": ";".join(driver_mutations),
                "driver_genes": ";".join(driver_genes),
            }
        )
    return pd.DataFrame(rows)


def read_clonal_structure_genotypes(
    path: str | Path,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """A `ClonalStructure` h5ad's own variant order (`var_names`) and each clone's own
    binary `variant_alleles` presence/absence genotype (`obs_names` -> a 0/1 array in
    that same variant order) -- read as plain `anndata`, without an `inscite_py`
    import (see module docstring)."""
    data = ad.read_h5ad(path)
    variant_names = list(data.var_names)
    genotypes = {
        str(clone_id): np.asarray(row).astype(int)
        for clone_id, row in zip(data.obs_names, data.layers["variant_alleles"])
    }
    return variant_names, genotypes


def build_simplified_clone_driver_summary(
    variant_names: list[str],
    clone_genotypes: dict[str, np.ndarray],
    variant_annotation: pd.DataFrame,
    *,
    reference_clone_id: str = "simplified_clone_0",
) -> pd.DataFrame:
    """One row per simplified clone: which DLBCL-driver mutations it carries that
    `reference_clone_id` (the wild-type reference clone, forced unmutated by
    `simplify_clonal_structure.py`) doesn't -- see module docstring for why this
    *cumulative-since-reference* framing replaces "new since direct ancestor" for a
    flat clustering with no ancestor relationships at all. The reference clone's own
    genotype is always forced to all-zero by `simplify_clonal_structure.py` (even in
    its "no cluster survived unmutated" fallback case), so it always comes back with
    no driver mutations here too.

    Raises:
        KeyError: if `reference_clone_id` isn't one of `clone_genotypes`.
    """
    is_driver = dict(
        zip(variant_annotation["variant"], variant_annotation["is_dlbcl_driver"])
    )
    genes = dict(zip(variant_annotation["variant"], variant_annotation["gene"]))
    reference_genotype = clone_genotypes[reference_clone_id]

    rows = []
    for clone_id in sorted(clone_genotypes):
        genotype = clone_genotypes[clone_id]
        acquired = (genotype == 1) & (reference_genotype == 0)
        driver_mutations = [
            variant
            for variant, present in zip(variant_names, acquired)
            if present and is_driver.get(variant, False)
        ]
        driver_genes = sorted({genes[m] for m in driver_mutations})
        rows.append(
            {
                "clone_id": clone_id,
                "driver_mutations": ";".join(driver_mutations),
                "driver_genes": ";".join(driver_genes),
            }
        )
    return pd.DataFrame(rows)


def annotate(
    *,
    single_cell_h5ad_path: str | Path,
    mutation_order_path: str | Path,
    clonal_tree_mutations_path: str | Path,
    driver_genes_path: str | Path,
    variant_pathogenicity_output_path: str | Path,
    clone_driver_mutations_output_path: str | Path,
) -> None:
    """Build both output tables for the original clonal tree and write them."""
    variant_order = Path(mutation_order_path).read_text().splitlines()
    variant_genes = read_variant_genes(single_cell_h5ad_path)
    driver_genes = read_driver_genes(driver_genes_path)

    variant_annotation = annotate_variants(variant_order, variant_genes, driver_genes)
    clone_mutations = read_clonal_tree_mutations(clonal_tree_mutations_path)
    clone_summary = build_clone_driver_summary(clone_mutations, variant_annotation)

    variant_pathogenicity_output_path = Path(variant_pathogenicity_output_path)
    variant_pathogenicity_output_path.parent.mkdir(parents=True, exist_ok=True)
    variant_annotation.to_csv(variant_pathogenicity_output_path, sep="\t", index=False)

    clone_driver_mutations_output_path = Path(clone_driver_mutations_output_path)
    clone_driver_mutations_output_path.parent.mkdir(parents=True, exist_ok=True)
    clone_summary.to_csv(clone_driver_mutations_output_path, sep="\t", index=False)


def annotate_simplified(
    *,
    single_cell_h5ad_path: str | Path,
    clonal_structure_path: str | Path,
    driver_genes_path: str | Path,
    clone_driver_mutations_output_path: str | Path,
) -> None:
    """Build the simplified structure's per-clone driver summary and write it -- see
    module docstring for how "new" is defined there (cumulative since the reference
    clone, not since a direct ancestor)."""
    variant_genes = read_variant_genes(single_cell_h5ad_path)
    driver_genes = read_driver_genes(driver_genes_path)
    variant_names, clone_genotypes = read_clonal_structure_genotypes(
        clonal_structure_path
    )

    variant_annotation = annotate_variants(variant_names, variant_genes, driver_genes)
    clone_summary = build_simplified_clone_driver_summary(
        variant_names, clone_genotypes, variant_annotation
    )

    clone_driver_mutations_output_path = Path(clone_driver_mutations_output_path)
    clone_driver_mutations_output_path.parent.mkdir(parents=True, exist_ok=True)
    clone_summary.to_csv(clone_driver_mutations_output_path, sep="\t", index=False)


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    # smk.input is a Snakemake Namedlist (a plain `list` subclass) -- `in` checks
    # membership among its file-path *values*, not its named keys, so a named-key
    # check has to go through `.get()`/`.keys()` instead.
    if smk.input.get("clonal_structure") is not None:
        annotate_simplified(
            single_cell_h5ad_path=smk.input.single_cell,
            clonal_structure_path=smk.input.clonal_structure,
            driver_genes_path=smk.input.driver_genes,
            clone_driver_mutations_output_path=smk.output.clone_driver_mutations,
        )
    else:
        annotate(
            single_cell_h5ad_path=smk.input.single_cell,
            mutation_order_path=smk.input.mutation_order,
            clonal_tree_mutations_path=smk.input.clonal_tree_mutations,
            driver_genes_path=smk.input.driver_genes,
            variant_pathogenicity_output_path=smk.output.variant_pathogenicity,
            clone_driver_mutations_output_path=smk.output.clone_driver_mutations,
        )
