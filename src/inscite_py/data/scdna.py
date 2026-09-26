import numpy as np
import polars as pl


def load_data(
    file_names: tuple[str, str, str, str, str],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load alt allele counts and total read depths from CSV files into Polars DataFrames.

    Parameters:
    file_names (tuple): A tuple containing paths to the input files in the following order:
        alt_file (str): Path to the CSV file containing alt allele counts.
        dp_file (str): Path to the CSV file containing total read depths.
        cell_assignments_file (str): Path to the TSV file containing cell assignments.
        copy_numbers_file (str): Path to the TSV file containing copy numbers.
        region_name_file (str): Path to the CSV file containing a mapping from variant names to amplicons

    Returns:
    tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]
    """

    alt_file, dp_file, cell_assignments_file, copy_numbers_file, region_name_file = (
        file_names
    )
    df_alt = pl.read_csv(alt_file)
    df_dp = pl.read_csv(dp_file)
    cell_assignments = pl.read_csv(cell_assignments_file, separator="\t").rename(
        {"cell": "cell_id"}
    )
    df_copy_numbers = pl.read_csv(copy_numbers_file, separator="\t")
    # Dynamically rename all columns that are named 'Clone_i' where i is an integer to "Copies_Clone_i"
    rename_dict_copy_numbers = {
        col: f"{col}_Copies"
        for col in df_copy_numbers.columns
        if col.startswith("Clone_") and col.split("_")[1].isdigit()
    }
    df_copy_numbers = df_copy_numbers.rename(rename_dict_copy_numbers)
    df_region_names = pl.read_csv(region_name_file, columns=["REGION", "NAME"])
    df_region_names = df_region_names.with_columns(
        (
            pl.lit("chr")
            + pl.col("NAME")
            .str.replace_all(r"\([^)]*\)", "", literal=False)
            .str.replace_all(r"\.", ":", literal=False)
            .str.replace_all("_", "/")
            .str.replace("chr", "")
        ).alias("NAME")
    )

    return df_alt, df_dp, cell_assignments, df_copy_numbers, df_region_names


def get_VAFs(
    df_alt: pl.DataFrame, df_dp: pl.DataFrame, variant_names: list[str]
) -> pl.DataFrame:
    """
    Calculate Variant Allele Frequencies (VAFs) by dividing alt allele counts by total read depths.
    Parameters:
    df_alt (pl.DataFrame): DataFrame containing alt allele counts with 'cell_id'
    df_dp (pl.DataFrame): DataFrame containing total read depths with 'cell_id'
    Returns:
    pl.DataFrame: DataFrame representing the VAF matrix.
    """
    # Drop first column and convert to numpy
    alt_matrix = df_alt.drop("cell_id").to_numpy().T
    dp_matrix = df_dp.drop("cell_id").to_numpy().T

    # Divide alt by dp, replacing with nan where dp is 0
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(dp_matrix != 0, alt_matrix / dp_matrix, np.nan)

    # Get cell ids from df_dp
    cell_ids = df_dp["cell_id"]

    # Create polars DataFrame from result matrix
    result_df = pl.DataFrame(result, schema=variant_names)

    # Add cell_id column at the beginning
    return result_df.insert_column(0, cell_ids)


def compute_mean_vaf_by_clone(
    vafs: pl.DataFrame, cell_assignments: pl.DataFrame, variant_names: list[str]
) -> pl.DataFrame:
    """
    Compute the mean VAF for each clone by grouping cells based on their assignments.

    Parameters:
    vafs (pl.DataFrame): DataFrame representing the VAF matrix with 'cell_id' column.
    cell_assignments (pl.DataFrame): DataFrame containing cell assignments with 'cell_id' and 'node' columns.
    variant_names (list[str]): List of variant names (column names) in the VAF DataFrame.

    Returns:
    pl.DataFrame: DataFrame with mean VAFs for each node.
    """
    # Join cell_assignments with vafs on cell_id
    joined_df = vafs.join(cell_assignments, on="cell_id", how="inner")

    # Group by node and compute mean for each variant column
    mean_by_node = joined_df.group_by("node").agg(
        [pl.col(col).drop_nans().mean() for col in variant_names]
    )
    # Transpose mean_by_node: node values become columns, variant names become rows
    mean_by_node = mean_by_node.with_columns(pl.col("node").cast(pl.Utf8))
    mean_by_node = mean_by_node.transpose(
        include_header=True, header_name="variant", column_names="node"
    )
    # Sort the node columns in ascending order
    node_cols = sorted(
        [col for col in mean_by_node.columns if col != "variant" and col.isdigit()],
        key=int,
    )
    mean_by_node = mean_by_node.select(["variant"] + node_cols)

    # Dynamically rename all columns that are integers to "VAF_clone_i"
    rename_dict = {
        col: f"Clone_{col}_VAF" for col in mean_by_node.columns if col.isdigit()
    }
    mean_by_node = mean_by_node.rename(rename_dict).with_columns(
        (pl.lit("chr") + pl.col("variant")).alias("variant")
    )

    return mean_by_node


def get_allele_matrices(
    file_names: tuple[str, str, str, str, str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Calculate the A matrix by dividing alt allele counts by total read depths.

    Parameters:
    file_names (tuple[str, str, str, str, str]): Tuple of file paths for
    alt allele counts
    total read depths
    cell assignments
    copy numbers
    and region names.

    Returns:
    pl.DataFrame: DataFrame representing the A matrix with 'cell_id' column.
    """

    df_alt, df_dp, cell_assignments, df_copy_numbers, df_region_names = load_data(
        file_names
    )

    # Get variant names (column names from df_dp, excluding cell_id)
    variant_names = df_dp.columns[1:]

    vafs = get_VAFs(df_alt, df_dp, variant_names)
    mean_vaf_by_clone = compute_mean_vaf_by_clone(vafs, cell_assignments, variant_names)

    # Join df_region_name to mean_vaf_by_clone on NAME/variant
    mean_vaf_by_clone = mean_vaf_by_clone.join(
        df_region_names, left_on="variant", right_on="NAME", how="left"
    )

    # Join df_copy_numbers to mean_vaf_by_clone on REGION
    mean_vaf_by_clone = mean_vaf_by_clone.join(
        df_copy_numbers, left_on="REGION", right_on="Amplicon", how="left"
    )

    # Get the node columns (Clone_0_VAF, Clone_1_VAF, Clone_2_VAF, etc.) and corresponding copy number columns (Clone_0_Copies, Clone_1_Copies, Clone_2_Copies, etc.)
    node_cols = sorted(
        [col for col in mean_vaf_by_clone.columns if "_VAF" in col],
        key=lambda x: int(x.split("_")[1]),
    )
    copy_cols = sorted(
        [col for col in mean_vaf_by_clone.columns if "_Copies" in col],
        key=lambda x: int(x.split("_")[1]),
    )

    # Multiply each node column by its corresponding copy number column and round to nearest non-negative integer
    for idx, (node_col, copy_col) in enumerate(zip(node_cols, copy_cols)):
        if copy_col in mean_vaf_by_clone.columns:
            mean_vaf_by_clone = mean_vaf_by_clone.with_columns(
                (pl.col(node_col) * pl.col(copy_col))
                .round(0)
                .clip(lower_bound=0)
                .cast(pl.Int64)
                .alias(f"Clone_{idx}_alt_alleles"),
            )

    # alt_allele_matrix and allele_count_matrix must have identical clone columns
    # (ClonalEvolutionData requires it), so both are renamed to the same Clone_<idx> scheme.
    clone_columns = [f"Clone_{idx}" for idx in range(len(node_cols))]

    alt_allele_matrix = mean_vaf_by_clone.select(
        ["variant"] + [f"Clone_{idx}_alt_alleles" for idx in range(len(node_cols))]
    )
    alt_allele_matrix = alt_allele_matrix.rename(
        dict(zip(alt_allele_matrix.columns[1:], clone_columns))
    )

    allele_count_matrix = mean_vaf_by_clone.select(
        ["variant"] + [f"Clone_{idx}_Copies" for idx in range(len(node_cols))]
    )
    allele_count_matrix = allele_count_matrix.rename(
        dict(zip(allele_count_matrix.columns[1:], clone_columns))
    )

    return alt_allele_matrix, allele_count_matrix
