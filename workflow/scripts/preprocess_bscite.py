"""Convert INSCITE's scDNA-seq and CAPP-seq data into B-SCITE's input format
(https://algo-cancer.github.io/projects/bsite.html).

Formats verified against B-SCITE's own source (`src/findBestTrees.cpp`'s
`getDataMatrix`/`readMutationsFromBulkFile`), not just its README:

- **Single-cell** (`.SC`): whitespace-separated, no header, n mutations (rows) x m
  cells (columns), entries `0`/`1`/`3` for absent/present/no-call. Built from an
  INSCITE `SingleCellData` h5ad's `layers["genotype"]` (e.g. from
  `mondrian_to_single_cell.py`) — MONDRIAN/COMPASS's het (1) and hom (2) calls both
  collapse to B-SCITE's single "present" (1), since B-SCITE has no zygosity concept.
- **Bulk** (`.bulk`): tab-separated, one header line, columns `ID  Chromosome
  Position  MutantCount  ReferenceCount  INFO`; `MutantCount`/`ReferenceCount` are
  `;`-joined per-bulk-sample read counts (one value per input CAPP-seq table, in the
  order given). Built from one or more per-pseudotime CAPP-seq variant-call tables
  (`inscite_py.data.cappseq`'s raw `LYM004-P<n>...` format: tab-separated, `chr`,
  `pos`, `ref`, `alt`, `depth`, `Supporting_reads` columns).

Both files' mutation rows must be in the exact same order — B-SCITE identifies
mutations by row position only, not by name. `mutation_order.txt` records that order
so the bulk tables can be aligned to it, and so B-SCITE's output (which refers to
mutations only by row index) can be mapped back to variant identities afterwards.

The scDNA-seq and CAPP-seq variant panels don't have to match (different assays,
different filtering). Reconciling them is a deliberately separate, explicit pipeline
step (`reconcile_bscite`/`reconcile_single_cell` below) rather than folded into scDNA
conversion itself — `convert_single_cell` alone is always scDNA-only, so its output
never silently depends on whether a sample happens to have CAPP-seq data configured.
When CAPP-seq bulk tables are given, `reconcile_single_cell` makes `mutation_order`
their *union* with the scDNA-seq variants (`reconcile_bscite_variants`) rather than
either one alone — a variant missing from one side is padded rather than dropped,
since dropping it would silently discard real information the other assay does have:
missing from scDNA-seq becomes genotype `3` (no call) for every cell; missing from
CAPP-seq becomes `0` mutant / `0` reference reads for every bulk sample (the latter in
`build_bulk_table`, not here).

After reconciliation, `filter_by_bulk_support` drops variants CAPP-seq detected
(mutant-read support > 0) in fewer than `MIN_BULK_SAMPLES_DETECTED` bulk samples — a
variant seen in at most one sample is more likely panel noise than a real, trackable
mutation. Also a pass-through with no CAPP-seq data, or with fewer bulk samples than
`MIN_BULK_SAMPLES_DETECTED` to begin with (the filter isn't meaningful otherwise —
see that function's own docstring); raises if every variant ends up filtered out.

Kept free of `inscite_py` imports so it runs in the workflow's lightweight conda env;
`tests/test_workflow.py` checks its output.
"""

import logging
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Mirrors inscite_py.types constants.
LAYER_GENOTYPE = "genotype"

# MONDRIAN/COMPASS genotype -> B-SCITE ternary call.
_GENOTYPE_TO_BSCITE_CALL = {0: 0, 1: 1, 2: 1, 3: 3}

# chr<chrom>:<pos>:<ref>/<alt>, as produced by mondrian_to_single_cell.py and by this
# module's own read_cappseq_bulk_table.
_VARIANT_ID_PATTERN = re.compile(
    r"^chr(?P<chr>[^:]+):(?P<pos>\d+):(?P<ref>[^/]+)/(?P<alt>.+)$"
)

# filter_by_bulk_support: a variant needs mutant-read support in at least this many
# bulk samples to be kept.
MIN_BULK_SAMPLES_DETECTED = 2


def genotype_to_bscite_calls(genotype: np.ndarray) -> np.ndarray:
    """Map MONDRIAN/COMPASS `genotype` values (0 wt, 1 het, 2 hom, 3 no call) to
    B-SCITE's ternary encoding (0 absent, 1 present, 3 missing) — het and hom both
    become `1`, since B-SCITE has no zygosity concept.

    Args:
        genotype: Integer array of any shape, values in `{0, 1, 2, 3}`.

    Returns:
        Same shape, values in `{0, 1, 3}`.

    Raises:
        ValueError: if `genotype` contains a value outside `{0, 1, 2, 3}`.
    """
    unexpected = set(np.unique(genotype).tolist()) - set(_GENOTYPE_TO_BSCITE_CALL)
    if unexpected:
        raise ValueError(
            f"genotype contains value(s) outside the expected {{0, 1, 2, 3}}: "
            f"{sorted(unexpected)}."
        )
    lookup = np.zeros(max(_GENOTYPE_TO_BSCITE_CALL) + 1, dtype=genotype.dtype)
    for raw, call in _GENOTYPE_TO_BSCITE_CALL.items():
        lookup[raw] = call
    return lookup[genotype]


def write_sc_file(bscite_calls: np.ndarray, output_path: str | Path) -> None:
    """Write `bscite_calls` (n_cells, n_variants) to `output_path` as B-SCITE's `.SC`
    format: whitespace-separated, no header, transposed to (n_variants, n_cells) —
    B-SCITE's row-per-mutation, column-per-cell convention.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, bscite_calls.T, fmt="%d")


def write_mutation_order(var_names: list[str], output_path: str | Path) -> None:
    """Write `var_names`, one per line, in the row order used by `write_sc_file` — the
    mapping from a `.SC`/bulk-file row index back to a variant identity."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(var_names) + "\n")


def read_sc_calls(path: str | Path, *, n_mutations: int) -> np.ndarray:
    """`write_sc_file`'s own output format read back: whitespace-separated, no
    header, n_mutations rows x n_cells columns.

    Reshaped explicitly to `n_mutations` rows rather than trusting `loadtxt`'s own
    shape inference (e.g. via `atleast_2d`): `loadtxt` collapses a single-*row* file
    (one mutation) to 1-D just as readily as a single-*column* one (one cell), and
    `atleast_2d` always turns a 1-D array into one row -- silently transposing
    mutations and cells for a one-cell panel instead of restoring the one-mutation
    case it was meant to guard. Knowing the true row count from the caller's own
    already-loaded mutation order sidesteps the ambiguity entirely.

    Raises:
        ValueError: if the file's value count isn't a multiple of `n_mutations`.
    """
    raw = np.loadtxt(path, dtype=int).reshape(-1)
    if raw.size % n_mutations != 0:
        raise ValueError(
            f"{path} has {raw.size} value(s), not a multiple of n_mutations={n_mutations}."
        )
    return raw.reshape(n_mutations, -1)


def write_cell_order(cell_ids: list[str], output_path: str | Path) -> None:
    """Write `cell_ids`, one per line, in the column order used by `write_sc_file` —
    the mapping from a `.SC` column index (and B-SCITE's own `s<j>` sample index, e.g.
    in `-a`'s cell-attachment output) back to a cell identity. `reconcile_single_cell`/
    `filter_by_bulk_support` only reindex/filter mutations (rows), never cells
    (columns), so this file — written once here, at the scDNA-only stage — stays
    valid for the final `bscite/input.SC` too."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(cell_ids) + "\n")


def read_cappseq_bulk_table(path: str | Path) -> pd.DataFrame:
    """Read one pseudotime's raw CAPP-seq variant-call table (`inscite_py.data.cappseq`'s
    `LYM004-P<n>...` format: tab-separated, `chr`/`pos`/`ref`/`alt`/`depth`/
    `Supporting_reads` columns among others) into a `total_alleles`
    (depth)/`variant_alleles` (Supporting_reads) table indexed by variant id
    (`chr<chr>:<pos>:<ref>/<alt>`, matching `mondrian_to_single_cell.py`'s convention).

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


def reconcile_bscite_variants(
    scdna_variants: list[str], cappseq_variants: list[str]
) -> list[str]:
    """The union of scDNA-seq and CAPP-seq variant ids, sorted for a deterministic,
    reproducible row order — the two assays' variant panels don't have to match; a
    variant missing from one side is padded rather than dropped (see module
    docstring)."""
    return sorted(set(scdna_variants) | set(cappseq_variants))


def build_bulk_table(
    bulk_paths: list[str | Path], mutation_order: list[str]
) -> pd.DataFrame:
    """Combine one or more CAPP-seq bulk tables (already in the desired sample order,
    e.g. ascending pseudotime) into one row per `mutation_order` entry, with
    `;`-joined `MutantCount`/`ReferenceCount` across samples (one value per
    `bulk_paths` entry, ReferenceCount = total_alleles - variant_alleles). A
    `mutation_order` variant missing from a table (e.g. one only scDNA-seq called —
    see `reconcile_bscite_variants`) gets `0` mutant / `0` reference reads for that
    sample, not dropped or an error.

    Args:
        bulk_paths: Paths to per-sample CAPP-seq tables, in the order their read
            counts should appear (`;`-joined) in the output.
        mutation_order: Variant ids, in the exact row order the matching `.SC` file
            uses (see `write_mutation_order`).

    Raises:
        ValueError: if a `mutation_order` entry doesn't match the expected
            `chr<chr>:<pos>:<ref>/<alt>` format.
    """
    aligned = [
        read_cappseq_bulk_table(p).reindex(mutation_order, fill_value=0)
        for p in bulk_paths
    ]

    chromosomes, positions = [], []
    for variant in mutation_order:
        match = _VARIANT_ID_PATTERN.match(variant)
        if match is None:
            raise ValueError(
                f"mutation_order entry {variant!r} doesn't match the expected "
                "'chr<chr>:<pos>:<ref>/<alt>' format."
            )
        chromosomes.append(match["chr"])
        positions.append(int(match["pos"]))

    mutant_counts = [t["variant_alleles"] for t in aligned]
    reference_counts = [t["total_alleles"] - t["variant_alleles"] for t in aligned]
    return pd.DataFrame(
        {
            "ID": mutation_order,
            "Chromosome": chromosomes,
            "Position": positions,
            "MutantCount": [
                ";".join(str(counts.loc[v]) for counts in mutant_counts)
                for v in mutation_order
            ],
            "ReferenceCount": [
                ";".join(str(counts.loc[v]) for counts in reference_counts)
                for v in mutation_order
            ],
        }
    )


def write_bulk_file(bulk_table: pd.DataFrame, output_path: str | Path) -> None:
    """Write `bulk_table` (as built by `build_bulk_table`) to `output_path` as
    B-SCITE's `.bulk` format: tab-separated, one header line, an `INFO` column
    (`ID=<variant>;`) — always non-empty, since B-SCITE's line parser splits on
    tabs/spaces without producing an empty trailing field for a truly empty one.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        f.write("ID\tChromosome\tPosition\tMutantCount\tReferenceCount\tINFO\n")
        for row in bulk_table.itertuples(index=False):
            f.write(
                f"{row.ID}\t{row.Chromosome}\t{row.Position}\t{row.MutantCount}\t"
                f"{row.ReferenceCount}\tID={row.ID};\n"
            )


def convert_single_cell(
    *,
    single_cell_path: str | Path,
    sc_output_path: str | Path,
    mutation_order_output_path: str | Path,
    cell_order_output_path: str | Path,
) -> None:
    """Read a `SingleCellData` h5ad and write B-SCITE's `.SC`, mutation-order, and
    cell-order files. Always scDNA-only — `mutation_order` is exactly the h5ad's own
    `var_names`, `cell_order` its `obs_names`. See `reconcile_single_cell` for folding
    in CAPP-seq variants too.
    """
    data = ad.read_h5ad(single_cell_path)
    bscite_calls = genotype_to_bscite_calls(np.asarray(data.layers[LAYER_GENOTYPE]))
    write_sc_file(bscite_calls, sc_output_path)
    write_mutation_order(list(data.var_names), mutation_order_output_path)
    write_cell_order(list(data.obs_names), cell_order_output_path)


def reconcile_single_cell(
    *,
    scdna_sc_path: str | Path,
    scdna_mutation_order_path: str | Path,
    bulk_paths: list[str | Path],
    sc_output_path: str | Path,
    mutation_order_output_path: str | Path,
) -> None:
    """Read `convert_single_cell`'s scDNA-only `.SC`/mutation-order files and, if
    `bulk_paths` is non-empty, reconcile them against those CAPP-seq tables' variants
    (`reconcile_bscite_variants`) — any CAPP-seq-only variant gets genotype `3` (no
    call) for every cell. With no `bulk_paths`, this is a pass-through: the scDNA-only
    files are rewritten unchanged (every sample gets a `bscite/input.SC`, whether or
    not it has CAPP-seq data — only its content differs).
    """
    scdna_mutation_order = Path(scdna_mutation_order_path).read_text().splitlines()
    scdna_calls = read_sc_calls(scdna_sc_path, n_mutations=len(scdna_mutation_order))

    if bulk_paths:
        cappseq_variants = sorted(
            {v for p in bulk_paths for v in read_cappseq_bulk_table(p).index}
        )
        mutation_order = reconcile_bscite_variants(
            scdna_mutation_order, cappseq_variants
        )
        bscite_calls = (
            pd.DataFrame(scdna_calls.T, columns=scdna_mutation_order)
            .reindex(columns=mutation_order, fill_value=3)
            .to_numpy()
            .astype(scdna_calls.dtype)
        )
    else:
        mutation_order = scdna_mutation_order
        bscite_calls = scdna_calls.T

    write_sc_file(bscite_calls, sc_output_path)
    write_mutation_order(mutation_order, mutation_order_output_path)


def filter_by_bulk_support(
    *,
    sc_path: str | Path,
    mutation_order_path: str | Path,
    bulk_paths: list[str | Path],
    sc_output_path: str | Path,
    mutation_order_output_path: str | Path,
) -> None:
    """Read `reconcile_single_cell`'s `.SC`/mutation-order files and drop any variant
    with mutant-read support (`variant_alleles > 0`) in fewer than
    `MIN_BULK_SAMPLES_DETECTED` of `bulk_paths` — including one detected in none of
    them (e.g. a variant only scDNA-seq called; see `reconcile_single_cell`).

    A "seen in >= N samples" filter isn't meaningful with fewer than N samples to
    check in the first place (with exactly one bulk table, every variant it detects
    would trivially have "support in 1 of 1 samples" and the threshold could never be
    met, dropping everything) — so this is a pass-through whenever there are fewer
    than `MIN_BULK_SAMPLES_DETECTED` bulk tables to begin with, logging a warning if
    that's because some CAPP-seq data was actually given (just not enough of it) —
    unlike the ordinary, silent pass-through with no `bulk_paths` at all (no CAPP-seq
    data configured for this sample, nothing unusual about that).

    Raises:
        ValueError: if every variant is filtered out (there were enough bulk samples
            to apply the filter, but none passed it) — nothing meaningful would be
            left to run B-SCITE on.
    """
    mutation_order = Path(mutation_order_path).read_text().splitlines()
    calls = read_sc_calls(sc_path, n_mutations=len(mutation_order))

    if len(bulk_paths) >= MIN_BULK_SAMPLES_DETECTED:
        tables = [
            read_cappseq_bulk_table(p).reindex(mutation_order, fill_value=0)
            for p in bulk_paths
        ]
        samples_detected = sum(
            (table["variant_alleles"].to_numpy() > 0).astype(int) for table in tables
        )
        keep = samples_detected >= MIN_BULK_SAMPLES_DETECTED
        mutation_order = [v for v, k in zip(mutation_order, keep) if k]
        calls = calls[keep]
        if not mutation_order:
            raise ValueError(
                f"filter_by_bulk_support dropped every variant: none had mutant-read "
                f"support in >= {MIN_BULK_SAMPLES_DETECTED} of {len(bulk_paths)} bulk "
                "sample(s)."
            )
    elif bulk_paths:
        logger.warning(
            "filter_by_bulk_support skipped: only %d bulk sample(s) given, fewer "
            "than MIN_BULK_SAMPLES_DETECTED (%d) -- every variant passes through "
            "unfiltered.",
            len(bulk_paths),
            MIN_BULK_SAMPLES_DETECTED,
        )

    write_sc_file(calls.T, sc_output_path)
    write_mutation_order(mutation_order, mutation_order_output_path)


def convert_bulk(
    *,
    mutation_order_path: str | Path,
    bulk_paths: list[str | Path],
    bulk_output_path: str | Path,
) -> None:
    """Read `convert_single_cell`'s mutation-order file and one or more CAPP-seq bulk
    tables, and write B-SCITE's `.bulk` file — only for samples that have CAPP-seq
    data; not every sample does."""
    mutation_order = Path(mutation_order_path).read_text().splitlines()
    bulk_table = build_bulk_table(bulk_paths, mutation_order)
    write_bulk_file(bulk_table, bulk_output_path)


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    if smk.rule == "preprocess_bscite":
        convert_single_cell(
            single_cell_path=smk.input.single_cell,
            sc_output_path=smk.output.sc_file,
            mutation_order_output_path=smk.output.mutation_order,
            cell_order_output_path=smk.output.cell_order,
        )
    elif smk.rule == "reconcile_bscite":
        reconcile_single_cell(
            scdna_sc_path=smk.input.scdna_sc,
            scdna_mutation_order_path=smk.input.scdna_mutation_order,
            bulk_paths=smk.input.bulk_tables,
            sc_output_path=smk.output.sc_file,
            mutation_order_output_path=smk.output.mutation_order,
        )
    elif smk.rule == "filter_bscite_variants":
        filter_by_bulk_support(
            sc_path=smk.input.sc_file,
            mutation_order_path=smk.input.mutation_order,
            bulk_paths=smk.input.bulk_tables,
            sc_output_path=smk.output.sc_file,
            mutation_order_output_path=smk.output.mutation_order,
        )
    elif smk.rule == "preprocess_bscite_bulk":
        convert_bulk(
            mutation_order_path=smk.input.mutation_order,
            bulk_paths=smk.input.bulk_tables,
            bulk_output_path=smk.output.bulk_file,
        )
    else:
        raise ValueError(f"preprocess_bscite.py not wired up for rule {smk.rule!r}.")
