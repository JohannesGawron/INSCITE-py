"""Build an INSCITE `CappseqData` h5ad directly from raw CAPP-seq bulk variant-call
tables (`inscite_py.data.cappseq`'s raw `<cappseq_patient>-P<n>...` format) — always
CAPP-seq-only, independent of any scDNA-seq/B-SCITE reconciliation. `CappseqData` is
"longitudinal read counts, independent of any clonal structure" (see
`inscite_py.types`'s module docstring); whoever later pairs it with a
`ClonalStructure` (e.g. `run_inscite`, via `inscite_py.types.reconcile_variants`)
reconciles the two variant panels themselves — this rule doesn't need to know
anything about scDNA-seq/B-SCITE at all, mirroring `preprocess_bscite.py`'s own
scDNA-only `convert_single_cell` (see its module docstring for the same reasoning
from the other side).

One row per pseudotime (one per input CAPP-seq bulk table, sorted here into
ascending pseudotime order). `pseudotime_points` is each table's real elapsed time
in months since the patient's single-cell biopsy (time 0; the first CAPP-seq sample
can be later), looked up from `metadata.csv`'s own `CAPP-ID`/`months` columns — not
an arbitrary per-pseudotime ordinal — so
`run_inscite.py`/`run_inscite_purity_corrected.py` (which both read
`pseudotime_points` straight off this h5ad, nothing else in the pipeline derives it
independently) fit against the actual sampling times.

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

from pathlib import Path

import pandas as pd


def cappseq_id(path: str | Path) -> str:
    """The CAPP-seq sample id (e.g. `LYM004-P1`) a bulk table's filename starts with,
    up to its first `.` — matches `metadata.csv`'s own `CAPP-ID` column exactly
    (verified against real bulk table filenames, e.g.
    `LYM004-P1.sorted.dualindex-deduped...clean_GT.txt`, and real `metadata.csv` rows;
    the id itself never contains a `.`, so splitting on the first one is safe)."""
    return Path(path).name.split(".")[0]


def read_pseudotime_months(metadata_path: str | Path) -> pd.Series:
    """`metadata.csv`'s own `CAPP-ID` -> `months` columns, as a Series indexed by
    CAPP-ID — the real elapsed time (in months) since a patient's single-cell biopsy
    (time 0; the first CAPP-seq sample can be later), used as `pseudotime_points`
    instead of an arbitrary per-pseudotime ordinal.

    Raises:
        ValueError: if `metadata_path` has more than one row for the same CAPP-ID.
    """
    # utf-8-sig: metadata.csv's own header starts with a byte-order mark.
    metadata = pd.read_csv(metadata_path, encoding="utf-8-sig")
    duplicates = sorted(set(metadata["CAPP-ID"][metadata["CAPP-ID"].duplicated()]))
    if duplicates:
        raise ValueError(f"{metadata_path} has duplicate CAPP-ID(s): {duplicates}")
    return metadata.set_index("CAPP-ID")["months"]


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


def build_cappseq_data(
    bulk_paths: list[str | Path], *, metadata_path: str | Path, reference_genome: str
):
    """Read one or more per-pseudotime CAPP-seq bulk tables into an INSCITE
    `CappseqData` — see module docstring for the pseudotime/padding conventions.

    Raises:
        ValueError: if `metadata_path` has no `months` entry for one of `bulk_paths`'
            own CAPP-seq sample ids.
    """
    # Deferred: this is the one function in this script that needs inscite_py itself
    # (see module docstring for why the rest doesn't).
    from inscite_py.types import CappseqData

    tables = {p: read_cappseq_bulk_table(p) for p in bulk_paths}
    variant_order = sorted({v for t in tables.values() for v in t.index})

    months_by_id = read_pseudotime_months(metadata_path)
    ids = {p: cappseq_id(p) for p in bulk_paths}
    if missing := set(ids.values()) - set(months_by_id.index):
        raise ValueError(
            f"{metadata_path} has no 'months' entry for CAPP-ID(s): {sorted(missing)}"
        )

    ordered_paths = sorted(bulk_paths, key=lambda p: months_by_id[ids[p]])
    pseudotimes = [float(months_by_id[ids[p]]) for p in ordered_paths]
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
    metadata_path: str | Path,
    reference_genome: str,
    output_path: str | Path,
) -> None:
    """Build the `CappseqData` and write it to `output_path`."""
    cappseq_data = build_cappseq_data(
        bulk_paths, metadata_path=metadata_path, reference_genome=reference_genome
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cappseq_data.data.write_h5ad(output_path)


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    convert(
        bulk_paths=list(smk.input.bulk_tables),
        metadata_path=smk.input.metadata,
        reference_genome=smk.params.reference_genome,
        output_path=smk.output.cappseq_data,
    )
