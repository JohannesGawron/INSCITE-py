import re
from pathlib import Path

import jax.numpy as jnp
import polars as pl

from inscite_py.data.scdna import get_allele_matrices
from inscite_py.types import (
    CappseqData,
    ClonalEvolutionData,
    ClonalStructure,
)  # , compute_vafs


def extract_patient_number(name: str) -> int | float:
    """Extract the numeric patient identifier from a CAPP-Seq table name.

    Parameters:
        name: Table or file name containing a ``LYM004-P<number>`` identifier.

    Returns:
        The extracted patient number, or infinity when no identifier is found.
    """
    match = re.search(r"LYM004-P(\d+)", name)
    return int(match.group(1)) if match else float("inf")


def load_data(cappseq_dir: str) -> tuple[dict[str, pl.DataFrame], jnp.ndarray]:
    """
    Load cappseq variant calls from the specified directory.

    Parameters:
    cappseq_dir (str): Path to the directory containing cappseq variant call files.

    Returns:
    tuple[dict[str, pl.DataFrame], jnp.ndarray]: Dictionary of cappseq DataFrames and array of pseudotime points.
    """
    cappseq_tables = {}
    for file in Path(cappseq_dir).glob("LYM004*"):
        if file.is_file():
            table_name = file.stem
            cappseq_tables[table_name] = pl.read_csv(str(file), separator="\t")
            # Transform the first column format from chr1:203275512,T to chr1.203275512.C_T
            df = cappseq_tables[table_name]
            first_col = "id_base"
            cappseq_tables[table_name] = df.with_columns(
                pl.concat_str(
                    [
                        pl.col(first_col).str.extract(r"(chr\d+):", 1),
                        pl.lit(":"),
                        pl.col(first_col).str.extract(r":(\d+),", 1),
                        pl.lit(":"),
                        pl.col("ref"),
                        pl.lit("/"),
                        pl.col("alt"),
                    ]
                ).alias(first_col),
                (pl.col("AF").str.replace("%", "").cast(pl.Float64) / 100.0).alias(
                    "AF"
                ),
            ).select("id_base", "depth", "Supporting_reads", "AF")

            cappseq_tables = dict(
                sorted(
                    cappseq_tables.items(), key=lambda x: extract_patient_number(x[0])
                )
            )

    # Extract Time points in pseudotime from cappseq table names into a numerical vector
    pseudotime_points = jnp.array(
        [extract_patient_number(table_name) - 1 for table_name in cappseq_tables.keys()]
    )

    return cappseq_tables, pseudotime_points


def convert_cappseq_data(
    cappseq_tables: dict[str, pl.DataFrame],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Pivot per-timepoint cappseq tables into wide depth and supporting-reads tables.

    Parameters:
    cappseq_tables (dict[str, pl.DataFrame]): Dictionary of cappseq DataFrames, one per time point.

    Returns:
    tuple[pl.DataFrame, pl.DataFrame]: Wide depths and supporting-reads tables, each with a
        `variant` column plus one column per time point (named after the `cappseq_tables` keys).
    """
    depth_tables = []
    supporting_reads_tables = []

    for table_name, table in cappseq_tables.items():
        depth_tables.append(
            table.select(["id_base", "depth"]).rename(
                {"id_base": "variant", "depth": table_name}
            )
        )
        supporting_reads_tables.append(
            table.select(["id_base", "Supporting_reads"]).rename(
                {"id_base": "variant", "Supporting_reads": table_name}
            )
        )

    depths = depth_tables[0]
    supporting_reads = supporting_reads_tables[0]

    for dt in depth_tables[1:]:
        depths = depths.join(dt, on="variant", how="full", coalesce=True)
    for srt in supporting_reads_tables[1:]:
        supporting_reads = supporting_reads.join(
            srt, on="variant", how="full", coalesce=True
        )

    return depths, supporting_reads


# def load_mondrian_cappseq_data(
#     cappseq_dir: str,
#     df_alt_file: str,
#     df_dp_file: str,
#     cell_assignments_file: str,
#     copy_numbers_file: str,
#     region_name_file: str
# ) -> ClonalEvolutionData:
#     """
#     Load a longitudinal CAPP-seq + scDNA-seq dataset from one specific pipeline's raw
#     output layout: MONDRIAN/COMPASS demultiplexed variant calls for the scDNA-seq side,
#     `LYM004-P<n>`-named tables for the CAPP-seq side.

#     This is one adapter for one lab's file layout, not a generic loader. For any other raw
#     format, write the equivalent of this function for your own files and end it with the
#     `ClonalEvolutionData` constructor (or `ClonalEvolutionData.from_csv` if your data is
#     already saved as plain CSVs in this class's field shapes).

#     Args:
#         cappseq_dir (str): Path to the directory containing CAPP-Seq data tables.
#         df_alt_file (str): Path to the file containing alternative allele counts for single-cell DNA data.
#         df_dp_file (str): Path to the file containing total allele counts (depth) for single-cell DNA data.
#         cell_assignments_file (str): Path to the file with cell-to-clone assignment information.
#         copy_numbers_file (str): Path to the file with copy number information for each cell.
#         region_name_file (str): Path to the file with region names for each variant.

#     Returns:
#         ClonalEvolutionData: The preprocessed CAPP-Seq depths and supporting reads together
#             with the scDNA-seq allele matrices. Variants unique to one side are dropped by
#             the constructor's own reconciliation, with a warning.
#     """
#     cappseq_tables, pseudotime_points = load_data(cappseq_dir)
#     alt_allele_matrix, allele_count_matrix = get_allele_matrices(
#         file_names=(df_alt_file, df_dp_file, cell_assignments_file, copy_numbers_file, region_name_file)
#     )
#     depths, supporting_reads = convert_cappseq_data(cappseq_tables)

#     reads = CappseqData(
#         depths=depths,
#         supporting_reads=supporting_reads,
#         vafs=compute_vafs(depths, supporting_reads),
#         pseudotime_points=pseudotime_points,
#     )
#     structure = ClonalStructure(alt_allele_matrix=alt_allele_matrix, allele_count_matrix=allele_count_matrix)

#     return ClonalEvolutionData(reads=reads, structure=structure)
