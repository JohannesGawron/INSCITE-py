"""Convert one MONDRIAN (Tapestri scDNA) library into an INSCITE `SingleCellData` h5ad.

Inputs, all per `{patient}/{sample}/{library}` in the MONDRIAN output directory:
    variants:          `dna/variants/*.variants.COMPASS.filtered.csv` — one row per variant,
                       annotation columns followed by one column per cell barcode, each
                       entry `ref_count:alt_count:genotype` (genotype: 0 wt, 1 het, 2 hom,
                       3 no call).
    cell_assignments:  `COMPASS/*.COMPASS_cellAssignments.tsv` — `cell`, `node`, `doublet`.
    copy_numbers:      `dna/read_depth/*.read_depths_COMPASS_clustering_denoised_pseudobulk
                       .clonal_copy_numbers.csv` — tab-separated despite the extension, one
                       row per amplicon, one `Clone_<node>` column per clone.
    variant_copies:    `dna/variants/*.alternative_allele_count.clone_level.tsv` — mutated
                       copies per variant (`NAME`) and clone (`Clone <node>[: Healthy]`).

Output: an h5ad readable by `inscite_py.types.SingleCellData.from_h5ad`, one obs per cell
(barcode), one var per variant:
    var_names:        `chr<chrom>:<pos>:<ref>/<alt>`, from MONDRIAN's `NAME`
                      (`chr1.203275512.C_T(BTG2)` -> `chr1:203275512:C/T`).
    layers:           `total_alleles` (ref + alt), `variant_alleles` (alt), `genotype`.
    obs:              `cell_ids`, `cell_assignment` (`Clone_<node>`).
    var:              `mondrian_name`, `gene`, `amplicon`, and MONDRIAN's variant
                      annotation/filter columns, kept (not applied) for later filtering.
    varm:             `clonal_copy_numbers` / `clonal_variant_copies` (n_vars x n_clones),
                      MONDRIAN's per-clone copy number at the variant's amplicon and number
                      of mutated copies — together a copy-number-aware clonal genotype.
    uns:              `reference_genome`, plus `patient`/`sample`/`library` provenance.

Cells absent from the variants file (MONDRIAN drops COMPASS doublets there) are dropped;
cells in the variants file without a clone assignment are an error.

Kept free of `inscite_py` imports so it runs in the workflow's lightweight conda env; the
key names below mirror `inscite_py.types`' constants, and `tests/test_workflow.py` checks
the output loads as `SingleCellData`.
"""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

# Mirrors inscite_py.types constants.
LAYER_TOTAL_ALLELES = "total_alleles"
LAYER_VARIANT_ALLELES = "variant_alleles"
LAYER_GENOTYPE = "genotype"
UNS_REFERENCE_GENOME = "reference_genome"
OBS_CELL_ID_COL = "cell_ids"
OBS_CELL_ASSIGNMENT_COL = "cell_assignment"

# `chr1.203275512.C_T(BTG2)` -> chrom, pos, ref, alt, gene
_MONDRIAN_NAME_PATTERN = re.compile(
    r"^chr(?P<chr>[0-9]{1,2}|X|Y|MT|M)\.(?P<pos>\d+)\."
    r"(?P<ref>[ACGTN]+)_(?P<alt>[ACGTN]+)(?:\((?P<gene>[^)]*)\))?$"
)
_CELL_BARCODE_PATTERN = re.compile(r"^[ACGTN]+-\d+$")
# Variant-level columns of the variants file dropped from `var`: coordinates are carried by
# var_names already, `NAME`/`REGION` are kept under clearer names.
_DROPPED_VARIANT_COLUMNS = ["CHR", "POS", "REF", "ALT", "NAME", "REGION"]


def clone_label(node: int | str) -> str:
    """COMPASS node id -> clone label, matching the copy-number file's `Clone_<node>`."""
    return f"Clone_{int(node)}"


def convert_variant_name(mondrian_name: str) -> tuple[str, str | None]:
    """`chr1.203275512.C_T(BTG2)` -> (`chr1:203275512:C/T`, `BTG2`).

    Raises:
        ValueError: if `mondrian_name` doesn't follow MONDRIAN's naming scheme.
    """
    match = _MONDRIAN_NAME_PATTERN.match(mondrian_name)
    if match is None:
        raise ValueError(
            f"Unexpected MONDRIAN variant name {mondrian_name!r}, expected e.g. "
            "'chr1.203275512.C_T(BTG2)'."
        )
    name = f"chr{match['chr']}:{match['pos']}:{match['ref']}/{match['alt']}"
    return name, match["gene"]


def read_cell_assignments(path: str | Path) -> pd.Series:
    """Read COMPASS cell assignments as a barcode -> `Clone_<node>` Series.

    Raises:
        ValueError: if the file is a COMPASS failure stub or lacks `cell`/`node` columns.
    """
    assignments = pd.read_csv(path, sep="\t")
    if not {"cell", "node"} <= set(assignments.columns):
        raise ValueError(
            f"{path} has no 'cell'/'node' columns (header: {list(assignments.columns)}) — "
            "likely a failed COMPASS run; remove this library from the workflow config."
        )
    return pd.Series(
        [clone_label(n) for n in assignments["node"]],
        index=assignments["cell"].astype(str),
        name=OBS_CELL_ASSIGNMENT_COL,
    )


def read_clonal_copy_numbers(path: str | Path) -> pd.DataFrame:
    """Amplicon x `Clone_<node>` copy numbers (tab-separated despite `.csv`)."""
    copy_numbers = pd.read_csv(path, sep="\t").set_index("Amplicon")
    if copy_numbers.index.duplicated().any():
        raise ValueError(f"{path} lists some amplicons more than once.")
    return copy_numbers[[c for c in copy_numbers.columns if c.startswith("Clone_")]]


def read_clonal_variant_copies(path: str | Path) -> pd.DataFrame:
    """MONDRIAN variant name x `Clone_<node>` mutated copies; `Clone 0: Healthy` and
    `Clone 3` style headers are normalized to `Clone_0`/`Clone_3`."""
    variant_copies = pd.read_csv(path, sep="\t").set_index("NAME")
    clone_columns = {
        c: clone_label(m.group(1))
        for c in variant_copies.columns
        if (m := re.match(r"^Clone (\d+)", c))
    }
    return variant_copies[list(clone_columns)].rename(columns=clone_columns)


def _split_counts(entries: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """Split variant x cell `ref:alt:genotype` strings into three int arrays."""
    parts = entries.astype(str).stack().str.split(":", expand=True)
    if parts.shape[1] != 3:
        raise ValueError(
            "Expected per-cell entries of the form 'ref:alt:genotype', got "
            f"{parts.shape[1]} ':'-separated fields."
        )
    shape = entries.shape
    return tuple(parts[i].astype(int).to_numpy().reshape(shape) for i in range(3))


def build_single_cell_anndata(
    variants: pd.DataFrame,
    cell_assignments: pd.Series,
    copy_numbers: pd.DataFrame,
    variant_copies: pd.DataFrame,
    *,
    reference_genome: str = "hg19",
    provenance: dict[str, str] | None = None,
) -> ad.AnnData:
    """Assemble the `SingleCellData`-compatible AnnData described in the module docstring
    from the four already-read MONDRIAN tables.

    Raises:
        ValueError: on malformed variant names, cells without a clone assignment, or
            clones/amplicons/variants missing from the copy-number tables.
    """
    cell_columns = [c for c in variants.columns if _CELL_BARCODE_PATTERN.match(c)]
    if not cell_columns:
        raise ValueError("Variants table has no cell barcode columns.")

    unassigned = set(cell_columns) - set(cell_assignments.index)
    if unassigned:
        raise ValueError(
            f"{len(unassigned)} cell(s) have counts but no clone assignment: "
            f"{sorted(unassigned)[:5]}"
        )

    names_and_genes = [convert_variant_name(n) for n in variants["NAME"]]
    var_names = [name for name, _ in names_and_genes]
    if len(set(var_names)) != len(var_names):
        raise ValueError("Variants table contains duplicate variants.")

    var = variants.drop(columns=cell_columns + _DROPPED_VARIANT_COLUMNS).copy()
    var.insert(0, "mondrian_name", variants["NAME"].to_numpy())
    var.insert(1, "gene", [gene or "" for _, gene in names_and_genes])
    var.insert(2, "amplicon", variants["REGION"].to_numpy())
    for col in var.columns[var.dtypes == object]:
        var[col] = var[col].fillna("").astype(str)  # h5ad-safe
    var.index = pd.Index(var_names)

    # Clone columns ordered by numeric node id; only clones that have cells here.
    clones = sorted(
        set(cell_assignments.loc[cell_columns]), key=lambda c: int(c.split("_")[1])
    )
    for table, label in [
        (copy_numbers, "copy numbers"),
        (variant_copies, "variant copies"),
    ]:
        if missing := set(clones) - set(table.columns):
            raise ValueError(f"Clonal {label} missing clone(s): {sorted(missing)}")
    if missing := set(variants["REGION"]) - set(copy_numbers.index):
        raise ValueError(f"Clonal copy numbers missing amplicon(s): {sorted(missing)}")
    if missing := set(variants["NAME"]) - set(variant_copies.index):
        raise ValueError(f"Clonal variant copies missing variant(s): {sorted(missing)}")

    clonal_copy_numbers = copy_numbers.loc[variants["REGION"], clones]
    clonal_variant_copies = variant_copies.loc[variants["NAME"], clones]
    clonal_copy_numbers.index = clonal_variant_copies.index = pd.Index(var_names)

    ref, alt, genotype = _split_counts(variants[cell_columns])
    obs = pd.DataFrame(
        {
            OBS_CELL_ID_COL: cell_columns,
            OBS_CELL_ASSIGNMENT_COL: cell_assignments.loc[cell_columns].to_numpy(),
        },
        index=pd.Index(cell_columns),
    )
    return ad.AnnData(
        X=None,
        obs=obs,
        var=var,
        layers={
            LAYER_TOTAL_ALLELES: (ref + alt).T,
            LAYER_VARIANT_ALLELES: alt.T,
            LAYER_GENOTYPE: genotype.T.astype(np.int8),
        },
        varm={
            "clonal_copy_numbers": clonal_copy_numbers.astype(float),
            "clonal_variant_copies": clonal_variant_copies.astype(float),
        },
        uns={UNS_REFERENCE_GENOME: reference_genome, **(provenance or {})},
    )


def convert(
    *,
    variants_path: str | Path,
    cell_assignments_path: str | Path,
    copy_numbers_path: str | Path,
    variant_copies_path: str | Path,
    output_path: str | Path,
    reference_genome: str = "hg19",
    provenance: dict[str, str] | None = None,
) -> ad.AnnData:
    """Read the four MONDRIAN files, build the AnnData, and write it to `output_path`."""
    adata = build_single_cell_anndata(
        pd.read_csv(variants_path),
        read_cell_assignments(cell_assignments_path),
        read_clonal_copy_numbers(copy_numbers_path),
        read_clonal_variant_copies(variant_copies_path),
        reference_genome=reference_genome,
        provenance=provenance,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    return adata


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    convert(
        variants_path=smk.input.variants,
        cell_assignments_path=smk.input.cell_assignments,
        copy_numbers_path=smk.input.copy_numbers,
        variant_copies_path=smk.input.variant_copies,
        output_path=smk.output.single_cell,
        reference_genome=smk.params.reference_genome,
        provenance=dict(smk.params.provenance),
    )
