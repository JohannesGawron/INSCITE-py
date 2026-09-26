"""Build an INSCITE `CappseqData` h5ad directly from raw CAPP-seq bulk variant-call
tables (`inscite_py.data.cappseq`'s raw `<cappseq_patient>-P<n>...` format) — always
CAPP-seq-only, independent of any scDNA-seq/B-SCITE reconciliation. `CappseqData` is
"longitudinal read counts, independent of any clonal structure" (see
`inscite_py.types`'s module docstring); whoever later pairs it with a
`ClonalStructure` (e.g. `CappseqModel`, or `inscite_py.types.reconcile_variants`)
reconciles the two variant panels themselves — this rule doesn't need to know
anything about scDNA-seq/B-SCITE at all, mirroring `preprocess_bscite.py`'s own
scDNA-only `convert_single_cell` (see its module docstring for the same reasoning
from the other side).

One row per pseudotime (one per input CAPP-seq bulk table, already given in
ascending pseudotime order by the Snakefile's `cappseq_bulk_tables`, but sorted
again here for a self-contained guarantee). `pseudotime_points` is the 0-indexed
pseudotime number extracted from each table's own `-P<n>` filename suffix (`n - 1`),
matching this lab's established convention
(`inscite_py.data.cappseq.load_data`'s own `extract_patient_number(...) - 1`).
Variants not present in every pseudotime's table (rare — CAPP-seq panels are
normally fixed across timepoints) get `0` mutant / `0` reference reads for that
timepoint, not dropped — same padding convention as `preprocess_bscite.py`'s
`build_bulk_table`.

Needs `inscite_py` installed (unlike `preprocess_bscite.py`, which avoids it to stay
usable in the workflow's lightweight conda env) — this script relies on
`inscite_py.types.CappseqData.from_matrices` for the h5ad's construction and
validation, so it runs in the ambient `workflow` pixi env (no `conda:` on its rule,
matching `run_bscite`/`compress_bscite_tree`/`bscite_to_inscite.py`).
"""

import re
from pathlib import Path

import pandas as pd

_PSEUDOTIME_PATTERN = re.compile(r"-P(\d+)")


def extract_pseudotime(path: str | Path) -> int:
    """The 0-indexed pseudotime number from a CAPP-seq bulk table's own `-P<n>`
    filename suffix (`n - 1`) — matches `inscite_py.data.cappseq.load_data`'s own
    `extract_patient_number(...) - 1` convention.

    Raises:
        ValueError: if the filename has no `-P<n>` suffix.
    """
    match = _PSEUDOTIME_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"{path} has no '-P<n>' pseudotime suffix in its filename.")
    return int(match.group(1)) - 1


def read_cappseq_bulk_table(path: str | Path) -> pd.DataFrame:
    """One pseudotime's raw CAPP-seq variant-call table (`inscite_py.data.cappseq`'s
    `<cappseq_patient>-P<n>...` format: tab-separated, `chr`/`pos`/`ref`/`alt`/
    `depth`/`Supporting_reads` columns among others) into a `total_alleles`
    (depth)/`variant_alleles` (Supporting_reads) table indexed by variant id
    (`chr<chr>:<pos>:<ref>/<alt>`, matching `mondrian_to_single_cell.py`'s
    convention). Duplicated from `preprocess_bscite.py`'s function of the same name
    (kept local rather than imported — Snakemake `script:` files aren't reliably
    importable from one another) — see that module for further detail.

    Raises:
        ValueError: if `path` has more than one row for the same variant.
    """
    table = pd.read_csv(path, sep="\t")
    variant = (
        table["chr"]
        + ":"
        + table["pos"].astype(str)
        + ":"
        + table["ref"]
        + "/"
        + table["alt"]
    )
    duplicates = sorted(set(variant[variant.duplicated()]))
    if duplicates:
        raise ValueError(f"{path} has duplicate variant(s): {duplicates}")
    return pd.DataFrame(
        {
            "total_alleles": table["depth"].to_numpy(),
            "variant_alleles": table["Supporting_reads"].to_numpy(),
        },
        index=pd.Index(variant, name="variant"),
    )


def build_cappseq_data(bulk_paths: list[str | Path], *, reference_genome: str):
    """Read one or more per-pseudotime CAPP-seq bulk tables into an INSCITE
    `CappseqData` — see module docstring for the pseudotime/padding conventions.
    """
    # Deferred: this is the one function in this script that needs inscite_py itself
    # (see module docstring for why the rest doesn't).
    from inscite_py.types import CappseqData

    tables = {p: read_cappseq_bulk_table(p) for p in bulk_paths}
    variant_order = sorted({v for t in tables.values() for v in t.index})

    ordered_paths = sorted(bulk_paths, key=extract_pseudotime)
    pseudotimes = [extract_pseudotime(p) for p in ordered_paths]
    aligned = [tables[p].reindex(variant_order, fill_value=0) for p in ordered_paths]

    def with_obs_column(column: str) -> pd.DataFrame:
        df = pd.DataFrame(
            [table[column].to_numpy() for table in aligned], columns=variant_order
        )
        df.insert(0, "pseudotime_points", pseudotimes)
        return df

    return CappseqData.from_matrices(
        total_alleles=with_obs_column("total_alleles"),
        variant_alleles=with_obs_column("variant_alleles"),
        reference_genome=reference_genome,
    )


def convert(
    *,
    bulk_paths: list[str | Path],
    reference_genome: str,
    output_path: str | Path,
) -> None:
    """Build the `CappseqData` and write it to `output_path`."""
    cappseq_data = build_cappseq_data(bulk_paths, reference_genome=reference_genome)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cappseq_data.data.write_h5ad(output_path)


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    convert(
        bulk_paths=list(smk.input.bulk_tables),
        reference_genome=smk.params.reference_genome,
        output_path=smk.output.cappseq_data,
    )
