"""Tests for VariantData and its subclasses (CappseqData, SingleCellData, ClonalStructure)
and for ClonalEvolution.

Several tests here are regression tests for bugs found and fixed during development —
noted in their docstrings — rather than just spec coverage.
"""

import logging

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import pytest

from inscite_py.types import (
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    SingleCellData,
    anndata_matrix_to_polars,
    reconcile_variants,
)

VARIANT_NAMES = ["chr1:100:C/T", "chr1:200:A/G"]


# ---------------------------------------------------------------------------
# Small factories for the matrix shapes each class expects from `from_matrices`.
# Each returns a fresh (total_alleles, variant_alleles) pandas DataFrame pair.
# ---------------------------------------------------------------------------


def _capp_matrices():
    total_alleles = pd.DataFrame(
        {
            "pseudotime_points": [0.0, 1.0],
            "chr1:100:C/T": [50, 55],
            "chr1:200:A/G": [40, 42],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "pseudotime_points": [0.0, 1.0],
            "chr1:100:C/T": [5, 8],
            "chr1:200:A/G": [0, 1],
        }
    )
    return total_alleles, variant_alleles


def _single_cell_matrices():
    total_alleles = pd.DataFrame(
        {
            "cell_ids": ["cellA", "cellB", "cellC", "cellD"],
            "chr1:100:C/T": [10, 10, 10, 10],
            "chr1:200:A/G": [10, 10, 10, 10],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "cell_ids": ["cellA", "cellB", "cellC", "cellD"],
            "chr1:100:C/T": [5, 5, 0, 0],
            "chr1:200:A/G": [0, 0, 8, 10],
        }
    )
    return total_alleles, variant_alleles


def _clonal_structure_matrices():
    total_alleles = pd.DataFrame(
        {
            "clone_ids": ["clone_0", "clone_1"],
            "relative_proportions": [0.6, 0.4],
            "chr1:100:C/T": [2, 2],
            "chr1:200:A/G": [2, 1],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "clone_ids": ["clone_0", "clone_1"],
            "relative_proportions": [0.6, 0.4],
            "chr1:100:C/T": [0, 1],
            "chr1:200:A/G": [0, 0],
        }
    )
    return total_alleles, variant_alleles


def _single_cell_data_with_assignment(assignment):
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    data.set_cell_assignment(assignment)
    return data


# ---------------------------------------------------------------------------
# anndata_matrix_to_polars
# ---------------------------------------------------------------------------


def test_anndata_matrix_to_polars_converts_named_layer():
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    df = anndata_matrix_to_polars(
        data.data, matrix="total_alleles", row_id_col="pseudotime"
    )
    assert df.columns == ["pseudotime", "chr1:100:C/T", "chr1:200:A/G"]
    assert df["chr1:100:C/T"].to_list() == [50, 55]


def test_anndata_matrix_to_polars_defaults_to_x():
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    df = anndata_matrix_to_polars(data.data)
    assert df.columns[0] == "row_id"
    assert df["chr1:100:C/T"].to_list() == pytest.approx([5 / 50, 8 / 55])


# ---------------------------------------------------------------------------
# Variant-name validation & expansion (VariantData._expand_variant_annotation),
# shared by all three subclasses — exercised here via CappseqData.
# ---------------------------------------------------------------------------


def test_expand_variant_annotation_populates_chr_pos_ref_alt():
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    var = data.data.var
    assert var.loc["chr1:100:C/T", ["chr", "pos", "ref", "alt"]].tolist() == [
        "1",
        100,
        "C",
        "T",
    ]
    assert var.loc["chr1:200:A/G", ["chr", "pos", "ref", "alt"]].tolist() == [
        "1",
        200,
        "A",
        "G",
    ]


def test_invalid_variant_name_raises():
    total_alleles = pd.DataFrame({"pseudotime_points": [0.0], "not_a_variant": [1]})
    variant_alleles = pd.DataFrame({"pseudotime_points": [0.0], "not_a_variant": [1]})
    with pytest.raises(ValueError, match="coordinate"):
        CappseqData.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )


# ---------------------------------------------------------------------------
# _verify_ann_data_integrity: required layers / uns entry.
# ---------------------------------------------------------------------------


def test_missing_layer_raises():
    var = pd.DataFrame(index=VARIANT_NAMES)
    obs = pd.DataFrame({"pseudotime_points": [0.0]}, index=["t0"])
    data = ad.AnnData(
        X=None,
        obs=obs,
        var=var,
        layers={"total_alleles": np.zeros((1, 2))},  # "variant_alleles" missing
        uns={"reference_genome": "hg19"},
    )
    with pytest.raises(ValueError, match="missing required layers"):
        CappseqData(data)


def test_missing_reference_genome_raises():
    var = pd.DataFrame(index=VARIANT_NAMES)
    obs = pd.DataFrame({"pseudotime_points": [0.0]}, index=["t0"])
    data = ad.AnnData(
        X=None,
        obs=obs,
        var=var,
        layers={"total_alleles": np.zeros((1, 2)), "variant_alleles": np.zeros((1, 2))},
    )
    with pytest.raises(ValueError, match="reference_genome"):
        CappseqData(data)


# ---------------------------------------------------------------------------
# _compute_vafs: base (NaN-on-zero-depth) behavior, shared by CappseqData/SingleCellData.
# ---------------------------------------------------------------------------


def test_compute_vafs_is_elementwise_ratio():
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    expected = np.array([[5 / 50, 0 / 40], [8 / 55, 1 / 42]])
    assert np.allclose(data.data.X, expected)


def test_compute_vafs_nan_on_zero_depth():
    total_alleles = pd.DataFrame(
        {"pseudotime_points": [0.0], "chr1:100:C/T": [0], "chr1:200:A/G": [10]}
    )
    variant_alleles = pd.DataFrame(
        {"pseudotime_points": [0.0], "chr1:100:C/T": [0], "chr1:200:A/G": [5]}
    )
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert np.isnan(data.data.X[0, 0])
    assert data.data.X[0, 1] == pytest.approx(0.5)


def test_from_matrices_accepts_polars_input():
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=pl.from_pandas(total_alleles),
        variant_alleles=pl.from_pandas(variant_alleles),
    )
    assert data.n_cells == 2


# ---------------------------------------------------------------------------
# Read-count checks, shared by all three subclasses: both count layers finite and
# non-negative, variant alleles not above total alleles.
# ---------------------------------------------------------------------------

_MATRIX_FACTORIES = {
    CappseqData: _capp_matrices,
    SingleCellData: _single_cell_matrices,
    ClonalStructure: _clonal_structure_matrices,
}


def _from_matrices_with_entry(cls, layer, value):
    """`cls` built from its factory matrices, with the first row's `chr1:100:C/T`
    entry of `layer` ("total" or "variant") set to `value`."""
    total_alleles, variant_alleles = _MATRIX_FACTORIES[cls]()
    frame = total_alleles if layer == "total" else variant_alleles
    frame["chr1:100:C/T"] = frame["chr1:100:C/T"].astype(float)
    frame.loc[0, "chr1:100:C/T"] = value
    return cls.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )


@pytest.mark.parametrize("cls", list(_MATRIX_FACTORIES))
@pytest.mark.parametrize(
    "layer, value, match",
    [
        ("variant", np.nan, "finite"),
        ("total", np.nan, "finite"),
        ("variant", np.inf, "finite"),
        ("total", np.inf, "finite"),
        ("variant", -1, "non-negative"),
        ("total", -1, "non-negative"),
        ("variant", 1000, "exceed"),
    ],
)
def test_read_counts_must_be_finite_non_negative_and_alt_at_most_total(
    cls, layer, value, match
):
    with pytest.raises(ValueError, match=match):
        _from_matrices_with_entry(cls, layer, value)


@pytest.mark.parametrize("cls", list(_MATRIX_FACTORIES))
def test_read_counts_accept_alt_equal_to_total(cls):
    total_alleles, _ = _MATRIX_FACTORIES[cls]()
    data = _from_matrices_with_entry(
        cls, "variant", total_alleles.loc[0, "chr1:100:C/T"]
    )
    assert data.data.X[0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("cls", list(_MATRIX_FACTORIES))
def test_read_counts_accept_zero_coverage(cls):
    """Zero total and zero variant alleles (no coverage, as `reconcile_variants` pads
    with) pass the checks."""
    total_alleles, variant_alleles = _MATRIX_FACTORIES[cls]()
    total_alleles["chr1:100:C/T"] = 0
    variant_alleles["chr1:100:C/T"] = 0
    data = cls.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert data.data.n_vars == 2


# ---------------------------------------------------------------------------
# CappseqData
# ---------------------------------------------------------------------------


def test_cappseq_data_from_matrices_sets_pseudotime_obs():
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert data.n_cells == 2
    assert data.data.obs["pseudotime_points"].tolist() == [0.0, 1.0]
    assert list(data.data.obs_names) == ["0.0", "1.0"]


def test_cappseq_data_requires_pseudotime_column():
    var = pd.DataFrame(index=VARIANT_NAMES)
    obs = pd.DataFrame(index=["t0"])  # no pseudotime_points column
    data = ad.AnnData(
        X=None,
        obs=obs,
        var=var,
        layers={"total_alleles": np.ones((1, 2)), "variant_alleles": np.ones((1, 2))},
        uns={"reference_genome": "hg19"},
    )
    with pytest.raises(ValueError, match="pseudotime_points"):
        CappseqData(data)


# ---------------------------------------------------------------------------
# CappseqData.masked_vaf
# ---------------------------------------------------------------------------


def _stray_read_capp_data():
    """A high-depth timepoint (t=0.0) with a single stray supporting read (VAF
    1/500 = 0.002 -- background noise, not a real detection), a zero-read timepoint
    (t=1.0), and a genuinely detected timepoint (t=2.0, VAF 50/500 = 0.1)."""
    total_alleles = pd.DataFrame(
        {"pseudotime_points": [0.0, 1.0, 2.0], "chr1:100:C/T": [500, 500, 500]}
    )
    variant_alleles = pd.DataFrame(
        {"pseudotime_points": [0.0, 1.0, 2.0], "chr1:100:C/T": [1, 0, 50]}
    )
    return CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )


def test_masked_vaf_defaults_reproduce_bare_nonzero_read_check():
    """min_vaf=0.0/min_reads=0 (the defaults) must reproduce the old, pre-masked_vaf
    behavior exactly: any nonzero read count counts, including the stray one."""
    data = _stray_read_capp_data()
    masked = data.masked_vaf()
    reads = np.asarray(data.data.layers["variant_alleles"])
    assert np.array_equal(np.isnan(masked), reads == 0)
    assert masked[0, 0] == pytest.approx(1 / 500)  # the stray read, kept by default
    assert masked[2, 0] == pytest.approx(50 / 500)


def test_masked_vaf_min_vaf_masks_a_stray_read_at_high_depth():
    """Regression test for the reported bug: a single stray read at high depth must
    not count as a detection once min_vaf excludes it, while a genuine detection
    elsewhere is kept."""
    data = _stray_read_capp_data()
    masked = data.masked_vaf(min_vaf=0.01)
    assert np.isnan(masked[0, 0])  # 1/500 = 0.002 -- below min_vaf, masked out
    assert masked[2, 0] == pytest.approx(50 / 500)  # 0.1 -- above min_vaf, kept


def test_masked_vaf_min_reads_masks_a_low_depth_high_vaf_entry():
    """A low-depth entry can clear min_vaf on VAF alone while still being backed by
    too few reads to trust -- min_reads must catch that case too."""
    total_alleles = pd.DataFrame(
        {"pseudotime_points": [0.0, 1.0], "chr1:100:C/T": [20, 20]}
    )
    variant_alleles = pd.DataFrame(
        {"pseudotime_points": [0.0, 1.0], "chr1:100:C/T": [1, 2]}
    )
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    masked = data.masked_vaf(min_vaf=0.01, min_reads=2)
    assert np.isnan(masked[0, 0])  # 1 read, VAF 0.05 > min_vaf but < min_reads
    assert masked[1, 0] == pytest.approx(0.1)  # 2 reads, clears both thresholds


def test_masked_vaf_keeps_zero_depth_as_nan():
    total_alleles = pd.DataFrame({"pseudotime_points": [0.0], "chr1:100:C/T": [0]})
    variant_alleles = pd.DataFrame({"pseudotime_points": [0.0], "chr1:100:C/T": [0]})
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert np.isnan(data.masked_vaf()[0, 0])


def test_masked_vaf_rejects_out_of_range_min_vaf():
    data = _stray_read_capp_data()
    with pytest.raises(ValueError, match="min_vaf"):
        data.masked_vaf(min_vaf=1.5)


def test_masked_vaf_rejects_negative_min_reads():
    data = _stray_read_capp_data()
    with pytest.raises(ValueError, match="min_reads"):
        data.masked_vaf(min_reads=-1)


def test_cappseq_data_sorts_out_of_order_pseudotimes(caplog):
    """Regression test: many downstream computations (CappseqModel's growth-model
    methods) assume capp_data's pseudotimes are ascending but nothing previously
    enforced it. Values are chosen so each row is uniquely identifiable, confirming
    the whole row (obs + every layer) moves together, not just the pseudotime column."""
    total_alleles = pd.DataFrame(
        {
            "pseudotime_points": [2.0, 0.0, 1.0],
            "chr1:100:C/T": [100, 100, 100],
            "chr1:200:A/G": [100, 100, 100],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "pseudotime_points": [2.0, 0.0, 1.0],
            "chr1:100:C/T": [20, 0, 10],
            "chr1:200:A/G": [0, 0, 0],
        }
    )

    with caplog.at_level(logging.WARNING):
        data = CappseqData.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )

    assert "not sorted ascending" in caplog.text
    assert data.data.obs["pseudotime_points"].tolist() == [0.0, 1.0, 2.0]
    # The row that originally carried variant_alleles=0 had pseudotime=0.0, the row
    # carrying 10 had pseudotime=1.0, and 20 had pseudotime=2.0 — so after sorting by
    # pseudotime ascending, this column should read [0, 10, 20], not the original
    # input order [20, 0, 10].
    assert data.data.layers["variant_alleles"][:, 0].tolist() == [0, 10, 20]


def test_cappseq_data_already_sorted_pseudotimes_no_reorder_warning(caplog):
    total_alleles, variant_alleles = _capp_matrices()  # already ascending: [0.0, 1.0]
    with caplog.at_level(logging.WARNING):
        CappseqData.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )
    assert "not sorted ascending" not in caplog.text


def test_cappseq_data_from_csv_round_trip(tmp_path):
    total_alleles, variant_alleles = _capp_matrices()
    total_alleles_path = tmp_path / "total_alleles.csv"
    variant_alleles_path = tmp_path / "variant_alleles.csv"
    total_alleles.to_csv(total_alleles_path, index=False)
    variant_alleles.to_csv(variant_alleles_path, index=False)

    data = CappseqData.from_csv(
        total_alleles_path=total_alleles_path, variant_alleles_path=variant_alleles_path
    )

    assert data.n_cells == 2
    assert data.data.obs["pseudotime_points"].tolist() == [0.0, 1.0]


def test_cappseq_data_from_h5ad_round_trip(tmp_path):
    total_alleles, variant_alleles = _capp_matrices()
    data = CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    path = tmp_path / "capp.h5ad"
    data.data.write_h5ad(path)

    reloaded = CappseqData.from_h5ad(path)

    assert reloaded.n_cells == data.n_cells
    assert (
        reloaded.data.obs["pseudotime_points"].tolist()
        == data.data.obs["pseudotime_points"].tolist()
    )


# ---------------------------------------------------------------------------
# SingleCellData
# ---------------------------------------------------------------------------


def test_single_cell_data_from_matrices_sets_cell_ids_obs_names():
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert data.cell_ids == ["cellA", "cellB", "cellC", "cellD"]
    assert data.n_cells == 4


def test_single_cell_data_rejects_duplicate_cell_ids():
    total_alleles = pd.DataFrame(
        {
            "cell_ids": ["cellA", "cellA"],
            "chr1:100:C/T": [10, 10],
            "chr1:200:A/G": [10, 10],
        }
    )
    variant_alleles = pd.DataFrame(
        {"cell_ids": ["cellA", "cellA"], "chr1:100:C/T": [1, 1], "chr1:200:A/G": [1, 1]}
    )
    with pytest.raises(ValueError, match="unique"):
        SingleCellData.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )


def test_single_cell_data_rejects_empty_data():
    total_alleles = pd.DataFrame(
        {"cell_ids": [], "chr1:100:C/T": [], "chr1:200:A/G": []}
    )
    variant_alleles = pd.DataFrame(
        {"cell_ids": [], "chr1:100:C/T": [], "chr1:200:A/G": []}
    )
    with pytest.raises(ValueError, match="must not be empty"):
        SingleCellData.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )


def test_cell_assignment_is_none_when_absent():
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert data.cell_assignment is None


def test_set_cell_assignment_applies_mapping():
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )

    data.set_cell_assignment(
        {"cellA": "clone_X", "cellB": "clone_X", "cellC": "clone_Y", "cellD": "clone_Y"}
    )

    assert data.cell_assignment.tolist() == ["clone_X", "clone_X", "clone_Y", "clone_Y"]


def test_set_cell_assignment_keeps_unassigned_cells_missing():
    """A missing label (None or NaN) stays missing instead of becoming the string
    'None'/'nan', so it can never turn into a clone of its own."""
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )

    data.set_cell_assignment(
        {"cellA": "clone_X", "cellB": None, "cellC": float("nan"), "cellD": 3}
    )

    stored = data.cell_assignment
    assert stored.isna().tolist() == [False, True, True, False]
    assert stored[["cellA", "cellD"]].tolist() == ["clone_X", "3"]


def test_set_cell_assignment_rejects_missing_cells():
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    with pytest.raises(ValueError, match="missing"):
        data.set_cell_assignment({"cellA": "clone_X"})


def test_set_cell_assignment_rejects_unknown_cells():
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    mapping = {cell_id: "clone_X" for cell_id in data.cell_ids}
    mapping["cellZ"] = "clone_X"
    with pytest.raises(ValueError, match="not in this data"):
        data.set_cell_assignment(mapping)


def test_assign_cells_randomly_covers_all_cells_with_given_clones():
    total_alleles, variant_alleles = _single_cell_matrices()
    data = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )

    data.assign_cells_randomly(["clone_X", "clone_Y"], rng=np.random.default_rng(0))

    assert set(data.cell_assignment.index) == set(data.cell_ids)
    assert set(data.cell_assignment.unique()).issubset({"clone_X", "clone_Y"})


# ---------------------------------------------------------------------------
# ClonalStructure
# ---------------------------------------------------------------------------


def test_clonal_structure_from_matrices_sets_clone_obs_columns():
    total_alleles, variant_alleles = _clonal_structure_matrices()
    structure = ClonalStructure.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )

    assert structure.n_clones == 2
    assert structure.data.obs["clone_ids"].tolist() == ["clone_0", "clone_1"]
    assert structure.data.obs["relative_proportions"].tolist() == [0.6, 0.4]
    assert list(structure.data.obs_names) == ["clone_0", "clone_1"]
    # clone_ids/relative_proportions must not leak into var_names as fake variants.
    assert set(structure.variant_names) == set(VARIANT_NAMES)


def test_clonal_structure_rejects_negative_relative_proportions():
    total_alleles, variant_alleles = _clonal_structure_matrices()
    total_alleles["relative_proportions"] = [-0.1, 1.1]
    variant_alleles["relative_proportions"] = [-0.1, 1.1]
    with pytest.raises(ValueError, match="non-negative"):
        ClonalStructure.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )


def test_clonal_structure_rejects_variant_alleles_exceeding_total_alleles():
    total_alleles, variant_alleles = _clonal_structure_matrices()
    # clone_1 has a total of 1 copy at chr1:200:A/G; 2 alt copies can't fit.
    variant_alleles["chr1:200:A/G"] = [0, 2]
    with pytest.raises(ValueError, match="exceed"):
        ClonalStructure.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )


def test_clonal_structure_accepts_variant_alleles_equal_to_total_alleles():
    total_alleles, variant_alleles = _clonal_structure_matrices()
    # Homozygous mutated (and hemizygous) clones are valid: alt == total.
    variant_alleles["chr1:100:C/T"] = [2, 2]
    variant_alleles["chr1:200:A/G"] = [0, 1]
    structure = ClonalStructure.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )

    np.testing.assert_array_equal(structure.data.X, [[1.0, 0.0], [1.0, 1.0]])


def test_clonal_structure_renormalizes_and_warns_when_not_summing_to_one(caplog):
    total_alleles, variant_alleles = _clonal_structure_matrices()
    total_alleles["relative_proportions"] = [0.6, 0.6]
    variant_alleles["relative_proportions"] = [0.6, 0.6]

    with caplog.at_level(logging.WARNING):
        structure = ClonalStructure.from_matrices(
            total_alleles=total_alleles, variant_alleles=variant_alleles
        )

    assert "renormalizing" in caplog.text
    assert structure.data.obs["relative_proportions"].tolist() == pytest.approx(
        [0.5, 0.5]
    )


def test_clonal_structure_compute_vafs_uses_zero_not_nan_on_zero_depth():
    """ClonalStructure overrides _compute_vafs to fill 0 (not NaN) on zero depth,
    unlike the base VariantData behavior."""
    total_alleles = pd.DataFrame(
        {
            "clone_ids": ["clone_0"],
            "relative_proportions": [1.0],
            "chr1:100:C/T": [0],
            "chr1:200:A/G": [10],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "clone_ids": ["clone_0"],
            "relative_proportions": [1.0],
            "chr1:100:C/T": [0],
            "chr1:200:A/G": [5],
        }
    )
    structure = ClonalStructure.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )

    assert structure.data.X[0, 0] == 0.0
    assert not np.isnan(structure.data.X[0, 0])
    assert structure.data.X[0, 1] == pytest.approx(0.5)


def test_n_clones_matches_number_of_obs_rows():
    """Regression test: n_clones used to read self.allele_count_matrix, an attribute
    that no longer exists once ClonalStructure moved to the AnnData-backed model —
    it raised AttributeError on every access."""
    total_alleles, variant_alleles = _clonal_structure_matrices()
    structure = ClonalStructure.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert structure.n_clones == 2


# ---------------------------------------------------------------------------
# ClonalStructure.from_genotypes
# ---------------------------------------------------------------------------


def _source() -> ClonalStructure:
    """A 2-clone `ClonalStructure` as variant source; any `VariantData` works."""
    total_alleles, variant_alleles = _clonal_structure_matrices()
    return ClonalStructure.from_matrices(
        total_alleles=total_alleles,
        variant_alleles=variant_alleles,
        reference_genome="hg38",
    )


def _three_clone_genotypes() -> dict:
    """Genotypes over the source's variants, with a different clone count (3)."""
    return {
        "clone_ids": ["0", "1", "2"],
        "variant_alleles": np.array([[0, 0], [1, 0], [1, 1]]),
        "total_alleles": np.array([[2, 2], [2, 2], [2, 2]]),
        "relative_proportions": [0.5, 0.3, 0.2],
    }


def test_from_genotypes_equals_a_structure_built_from_matrices():
    genotypes = _three_clone_genotypes()

    result = ClonalStructure.from_genotypes(variants=_source(), **genotypes)

    def frame(values):
        df = pd.DataFrame(values, columns=VARIANT_NAMES)
        df.insert(0, "clone_ids", genotypes["clone_ids"])
        df.insert(1, "relative_proportions", genotypes["relative_proportions"])
        return df

    expected = ClonalStructure.from_matrices(
        total_alleles=frame(genotypes["total_alleles"]),
        variant_alleles=frame(genotypes["variant_alleles"]),
        reference_genome="hg38",
    )
    assert isinstance(result, ClonalStructure)
    assert result.n_clones == 3
    assert list(result.data.obs_names) == ["0", "1", "2"]
    pd.testing.assert_frame_equal(result.data.obs, expected.data.obs)
    pd.testing.assert_frame_equal(result.data.var, expected.data.var)
    for layer in ("total_alleles", "variant_alleles"):
        np.testing.assert_array_equal(
            result.data.layers[layer], expected.data.layers[layer]
        )
    np.testing.assert_allclose(result.data.X, expected.data.X)
    assert result.data.uns["reference_genome"] == "hg38"


def test_from_genotypes_keeps_the_sources_extra_annotation():
    """Extra var columns (e.g. a gene annotation) and uns entries come from the
    source unchanged."""
    source = _source()
    source.data.var["gene"] = ["GENE_A", "GENE_B"]
    source.data.uns["source"] = "bscite"

    result = ClonalStructure.from_genotypes(variants=source, **_three_clone_genotypes())

    assert result.data.var["gene"].tolist() == ["GENE_A", "GENE_B"]
    assert result.data.uns["source"] == "bscite"


def test_from_genotypes_leaves_the_source_unchanged():
    source = _source()
    obs, var = source.data.obs.copy(), source.data.var.copy()
    layers = {k: np.array(v, copy=True) for k, v in source.data.layers.items()}

    result = ClonalStructure.from_genotypes(variants=source, **_three_clone_genotypes())
    result.data.layers["variant_alleles"][0, 0] = 2
    result.data.var["gene"] = ["X", "Y"]
    result.data.uns["reference_genome"] = "changed"

    pd.testing.assert_frame_equal(source.data.obs, obs)
    pd.testing.assert_frame_equal(source.data.var, var)
    for name, values in layers.items():
        np.testing.assert_array_equal(source.data.layers[name], values)
    assert source.data.uns["reference_genome"] == "hg38"


def test_from_genotypes_copies_its_input_arrays():
    genotypes = _three_clone_genotypes()

    result = ClonalStructure.from_genotypes(variants=_source(), **genotypes)
    genotypes["variant_alleles"][:] = 0
    genotypes["total_alleles"][:] = 9

    np.testing.assert_array_equal(
        result.data.layers["variant_alleles"], [[0, 0], [1, 0], [1, 1]]
    )
    np.testing.assert_array_equal(result.data.layers["total_alleles"], 2)


def test_from_genotypes_renormalizes_proportions_like_from_matrices(caplog):
    genotypes = {**_three_clone_genotypes(), "relative_proportions": [2.0, 1.0, 1.0]}

    with caplog.at_level(logging.WARNING):
        result = ClonalStructure.from_genotypes(variants=_source(), **genotypes)

    assert "renormalizing" in caplog.text
    assert result.data.obs["relative_proportions"].tolist() == pytest.approx(
        [0.5, 0.25, 0.25]
    )


@pytest.mark.parametrize(
    "change, match",
    [
        ({"variant_alleles": np.zeros((3, 3), dtype=int)}, "variant_alleles"),
        ({"total_alleles": np.full((2, 2), 2)}, "total_alleles"),
        ({"clone_ids": ["0", "1"]}, "clone_ids"),
        ({"relative_proportions": [0.5, 0.5]}, "relative_proportions"),
        ({"clone_ids": ["0", "1", "1"]}, "unique"),
        ({"variant_alleles": np.array([[0, 0], [-1, 0], [1, 1]])}, "non-negative"),
        ({"total_alleles": np.array([[2, 2], [2, -2], [2, 2]])}, "non-negative"),
        ({"variant_alleles": np.array([[0, 0], [np.nan, 0], [1, 1]])}, "finite"),
        ({"total_alleles": np.array([[2, 2], [2, np.inf], [2, 2]])}, "finite"),
        ({"relative_proportions": [0.5, -0.1, 0.6]}, "non-negative"),
        ({"variant_alleles": np.array([[0, 0], [3, 0], [1, 1]])}, "exceed"),
    ],
)
def test_from_genotypes_rejects_inconsistent_input(change, match):
    with pytest.raises(ValueError, match=match):
        ClonalStructure.from_genotypes(
            variants=_source(), **{**_three_clone_genotypes(), **change}
        )


def _cappseq_source() -> CappseqData:
    total = pd.DataFrame(
        {"pseudotime_points": [0.0, 1.0], **{v: [100, 100] for v in VARIANT_NAMES}}
    )
    variant = pd.DataFrame(
        {"pseudotime_points": [0.0, 1.0], **{v: [10, 20] for v in VARIANT_NAMES}}
    )
    return CappseqData.from_matrices(
        total_alleles=total, variant_alleles=variant, reference_genome="hg38"
    )


def _single_cell_source() -> SingleCellData:
    total_alleles, variant_alleles = _single_cell_matrices()
    return SingleCellData.from_matrices(
        total_alleles=total_alleles,
        variant_alleles=variant_alleles,
        reference_genome="hg38",
    )


@pytest.mark.parametrize("make_source", [_cappseq_source, _single_cell_source, _source])
def test_from_genotypes_accepts_any_variant_data_as_source(make_source):
    """Only the source's variant annotation, variant order and uns are used; its own
    rows (time points, cells, clones) and their annotation are not."""
    source = make_source()
    source.data.var["gene"] = ["GENE_A", "GENE_B"]
    source.data.uns["patient"] = "P1"

    result = ClonalStructure.from_genotypes(variants=source, **_three_clone_genotypes())

    assert isinstance(result, ClonalStructure)
    assert list(result.variant_names) == list(source.variant_names)
    pd.testing.assert_frame_equal(result.data.var, source.data.var)
    assert result.data.uns["reference_genome"] == "hg38"
    assert result.data.uns["patient"] == "P1"
    assert list(result.data.obs.columns) == ["clone_ids", "relative_proportions"]
    assert list(result.data.obs_names) == ["0", "1", "2"]
    np.testing.assert_array_equal(
        result.data.layers["variant_alleles"], [[0, 0], [1, 0], [1, 1]]
    )


# ---------------------------------------------------------------------------
# ClonalStructure.from_scDNA
# ---------------------------------------------------------------------------


def test_from_scdna_aggregates_cells_into_clones():
    sc = _single_cell_data_with_assignment(
        {"cellA": "clone_X", "cellB": "clone_X", "cellC": "clone_Y", "cellD": "clone_Y"}
    )

    structure = ClonalStructure.from_scDNA(sc)

    assert structure.n_clones == 2
    assert sorted(structure.data.obs_names) == ["clone_X", "clone_Y"]

    total_by_clone = dict(
        zip(structure.data.obs_names, structure.data.layers["total_alleles"].tolist())
    )
    assert total_by_clone["clone_X"] == [20, 20]
    assert total_by_clone["clone_Y"] == [20, 20]

    variant_by_clone = dict(
        zip(structure.data.obs_names, structure.data.layers["variant_alleles"].tolist())
    )
    assert variant_by_clone["clone_X"] == pytest.approx([10.0, 0.0])
    assert variant_by_clone["clone_Y"] == pytest.approx([0.0, 18.0])

    assert structure.data.obs["relative_proportions"].tolist() == pytest.approx(
        [0.5, 0.5]
    )


def test_from_scdna_keeps_clones_and_variants_apart_with_as_many_clones_as_variants():
    """Regression test: with n_clones == n_variants, the variant allele matrix was read
    back transposed (clone rows became variant columns). The counts here are
    asymmetric, so a transposition changes them."""
    total_alleles, variant_alleles = _single_cell_matrices()
    variant_alleles["chr1:100:C/T"] = [5, 5, 2, 2]
    sc = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    sc.set_cell_assignment(
        pd.Series(
            ["clone_X", "clone_X", "clone_Y", "clone_Y"],
            index=["cellA", "cellB", "cellC", "cellD"],
        )
    )

    structure = ClonalStructure.from_scDNA(sc)

    assert list(structure.data.obs_names) == ["clone_X", "clone_Y"]
    assert list(structure.variant_names) == ["chr1:100:C/T", "chr1:200:A/G"]
    np.testing.assert_array_equal(
        structure.data.layers["variant_alleles"], [[10, 0], [4, 18]]
    )
    np.testing.assert_array_equal(
        structure.data.layers["total_alleles"], [[20, 20], [20, 20]]
    )


def test_from_scdna_requires_cell_assignment_column():
    total_alleles, variant_alleles = _single_cell_matrices()
    sc = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    with pytest.raises(ValueError, match="cell_assignment"):
        ClonalStructure.from_scDNA(sc)


def test_from_scdna_rejects_missing_assignment_values():
    sc = _single_cell_data_with_assignment(
        {"cellA": "clone_X", "cellB": "clone_X", "cellC": "clone_Y", "cellD": "clone_Y"}
    )
    sc.data.obs.loc["cellB", "cell_assignment"] = None

    with pytest.raises(ValueError, match="missing values"):
        ClonalStructure.from_scDNA(sc)


def test_from_scdna_drops_nan_cells_before_averaging():
    """Regression test: a clone with one zero-depth (NaN VAF) cell must still recover
    the mean VAF from its other cells. Plain polars `.mean()` propagates NaN instead
    of skipping it (unlike pandas), so this silently produced NaN before the fix."""
    total_alleles = pd.DataFrame(
        {
            "cell_ids": ["cellA", "cellB"],
            "chr1:100:C/T": [10, 0],
            "chr1:200:A/G": [10, 10],
        }
    )
    variant_alleles = pd.DataFrame(
        {"cell_ids": ["cellA", "cellB"], "chr1:100:C/T": [5, 0], "chr1:200:A/G": [0, 0]}
    )
    sc = SingleCellData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    sc.set_cell_assignment({"cellA": "clone_X", "cellB": "clone_X"})

    structure = ClonalStructure.from_scDNA(sc)

    assert not np.isnan(structure.data.layers["variant_alleles"]).any()
    assert structure.data.layers["variant_alleles"].ravel().tolist() == pytest.approx(
        [5.0, 0.0]
    )


def test_clonal_evolution_rejects_initial_condition_shape_mismatch():
    with pytest.raises(ValueError, match="initial_condition"):
        ClonalEvolution(
            relative_fitness=np.array([1.2]),
            clone_first_appearance=np.array([0, 1]),
            clonal_fractions=np.zeros((2, 3)),
            resolution=1,
            initial_condition=np.array([0.5, 0.5, 0.1]),  # shape (3,), n_clones is 2
        )


def test_clonal_evolution_accepts_matching_initial_condition_shape():
    ClonalEvolution(
        relative_fitness=np.array([1.2]),
        clone_first_appearance=np.array([0, 1]),
        clonal_fractions=np.zeros((2, 3)),
        resolution=1,
        initial_condition=np.array([0.5, 0.5]),
    )


def _evolution_with_appearance_fraction(
    appearance_fraction, appearance=(0.0, 1.0, 1.0)
):
    return ClonalEvolution(
        relative_fitness=np.array([1.5, 2.0]),
        initial_condition=np.array([1.0, 0.0, 0.0]),
        clone_first_appearance=np.array(appearance),
        appearance_fraction=np.array(appearance_fraction),
    )


def test_clonal_evolution_rejects_appearance_fraction_shape_mismatch():
    with pytest.raises(ValueError, match="appearance_fraction"):
        _evolution_with_appearance_fraction([np.nan, 0.1])


def test_clonal_evolution_ignores_appearance_fraction_of_founding_clones():
    """Founding clones start with initial_condition; their entries become NaN."""
    evolution = _evolution_with_appearance_fraction([0.3, 0.1, 0.2])
    np.testing.assert_array_equal(
        np.isnan(np.asarray(evolution.appearance_fraction)), [True, False, False]
    )


@pytest.mark.parametrize("value", [0.0, 1.0, -0.1, np.nan])
def test_clonal_evolution_rejects_appearance_fraction_outside_0_1(value):
    with pytest.raises(ValueError, match="appearance_fraction"):
        _evolution_with_appearance_fraction([np.nan, 0.1, value])


def test_clonal_evolution_rejects_appearance_fractions_summing_to_1_at_one_time():
    """Clones 1 and 2 both appear at t=1: their seeds must leave room for the
    clones already present."""
    with pytest.raises(ValueError, match="appearance_fraction"):
        _evolution_with_appearance_fraction([np.nan, 0.6, 0.4])


def test_clonal_evolution_accepts_appearance_fractions_at_different_times():
    """The sum limit applies per appearance time, not over all clones."""
    _evolution_with_appearance_fraction([np.nan, 0.6, 0.5], appearance=(0.0, 1.0, 2.0))


def test_clonal_evolution_allows_all_fields_none():
    """Every field is optional — which ones are set depends on which CappseqModel fit
    mode this is for (see ClonalEvolution's docstring); an all-None instance itself
    isn't an error, since there's nothing to validate."""
    ClonalEvolution()


def test_clonal_evolution_allows_a_single_field_set():
    """Only clonal_fractions set (independent_vaf_objective's contract) — no other
    field to cross-check n_clones against, so this must not raise."""
    ClonalEvolution(clonal_fractions=np.zeros((3, 5)))


def test_clonal_evolution_rejects_inconsistent_n_clones_across_provided_fields():
    with pytest.raises(ValueError, match="Inconsistent n_clones"):
        ClonalEvolution(
            relative_fitness=np.array([1.2]), clonal_fractions=np.zeros((5, 3))
        )


# ---------------------------------------------------------------------------
# reconcile_variants
# ---------------------------------------------------------------------------
# Two data sets (CappseqData + SingleCellData): union of their variants, each padded
# with zero coverage where it didn't measure a variant. CappseqData + ClonalStructure:
# the shared variants only (CappseqModel needs both over the same variants, and a
# structure can't be padded without inventing genotypes). Both cases: sorted by
# genomic position (chromosome 1-22, X, Y, M/MT, then position), a warning about the
# variants one side doesn't cover, and errors on different reference genomes or no
# shared variant.

V_CHR1_20 = "chr1:20:A/C"
V_CHR1_100 = "chr1:100:C/T"
V_CHR2 = "chr2:50:A/G"
V_CHR10 = "chr10:5:G/A"
V_CHRX = "chrX:7:T/C"


def _capp_over(names, reference_genome="hg19") -> CappseqData:
    """2 time points; variant j has depth 100 + j and j + 1 alt reads."""
    n = len(names)
    total = pd.DataFrame([[100 + j for j in range(n)]] * 2, columns=names)
    alt = pd.DataFrame([[j + 1 for j in range(n)]] * 2, columns=names)
    for df in (total, alt):
        df.insert(0, "pseudotime_points", [0.0, 1.0])
    capp = CappseqData.from_matrices(
        total_alleles=total, variant_alleles=alt, reference_genome=reference_genome
    )
    capp.data.var["gene"] = [f"GENE_{name}" for name in names]
    return capp


def _cells_over(names, reference_genome="hg19") -> SingleCellData:
    """2 cells (assigned to clones), a genotype layer and a per-variant varm table,
    like the workflow's single_cell.h5ad; variant j has depth 10 + j and j alt
    reads."""
    n = len(names)
    total = pd.DataFrame([[10 + j for j in range(n)]] * 2, columns=names)
    alt = pd.DataFrame([list(range(n))] * 2, columns=names)
    for df in (total, alt):
        df.insert(0, "cell_ids", ["cellA", "cellB"])
    cells = SingleCellData.from_matrices(
        total_alleles=total, variant_alleles=alt, reference_genome=reference_genome
    )
    cells.set_cell_assignment(pd.Series(["c1", "c2"], index=["cellA", "cellB"]))
    cells.data.layers["genotype"] = np.ones((2, n), dtype=np.int8)
    cells.data.varm["clonal_copy_numbers"] = pd.DataFrame(
        {"c1": [2.0] * n, "c2": [3.0] * n}, index=list(names)
    )
    return cells


def _structure_over(names, reference_genome="hg19") -> ClonalStructure:
    """2 clones; clone c1 carries every variant."""
    n = len(names)
    total = pd.DataFrame([[2] * n] * 2, columns=names)
    alt = pd.DataFrame([[0] * n, [1] * n], columns=names)
    for df in (total, alt):
        df.insert(0, "clone_ids", ["c0", "c1"])
        df.insert(1, "relative_proportions", [0.5, 0.5])
    return ClonalStructure.from_matrices(
        total_alleles=total, variant_alleles=alt, reference_genome=reference_genome
    )


def _column(data, layer, name):
    return np.asarray(data.data.layers[layer])[:, list(data.variant_names).index(name)]


UNION_ORDER = [V_CHR1_20, V_CHR1_100, V_CHR2, V_CHR10, V_CHRX]


def test_reconcile_variants_unions_two_data_sets_sorted_by_genomic_position():
    """chr10 sorts after chr2 (by number, not as text), chrX after the autosomes,
    and two variants on chr1 by position."""
    capp, cells = (
        _capp_over([V_CHR10, V_CHR1_100, V_CHRX]),
        _cells_over([V_CHR2, V_CHR1_100, V_CHR1_20]),
    )

    capp_out, cells_out = reconcile_variants(capp, cells)

    assert isinstance(capp_out, CappseqData)
    assert isinstance(cells_out, SingleCellData)
    assert list(capp_out.variant_names) == UNION_ORDER
    assert list(cells_out.variant_names) == UNION_ORDER


def test_reconcile_variants_keeps_measured_counts_and_pads_with_zero_coverage():
    capp, cells = (
        _capp_over([V_CHR10, V_CHR1_100, V_CHRX]),
        _cells_over([V_CHR2, V_CHR1_100, V_CHR1_20]),
    )

    capp_out, cells_out = reconcile_variants(capp, cells)

    # Measured variants keep their counts (capp: V_CHR10 was column 0, V_CHRX 2).
    np.testing.assert_array_equal(_column(capp_out, "total_alleles", V_CHR10), 100)
    np.testing.assert_array_equal(_column(capp_out, "variant_alleles", V_CHRX), 3)
    np.testing.assert_array_equal(_column(cells_out, "total_alleles", V_CHR1_20), 12)
    np.testing.assert_array_equal(_column(cells_out, "variant_alleles", V_CHR2), 0)
    # Variants the other technology measured are zero coverage.
    for name in (V_CHR1_20, V_CHR2):
        np.testing.assert_array_equal(_column(capp_out, "total_alleles", name), 0)
        np.testing.assert_array_equal(_column(capp_out, "variant_alleles", name), 0)
    for name in (V_CHR10, V_CHRX):
        np.testing.assert_array_equal(_column(cells_out, "total_alleles", name), 0)
        np.testing.assert_array_equal(_column(cells_out, "variant_alleles", name), 0)


def test_reconcile_variants_keeps_rows_and_annotation_of_both_data_sets():
    capp, cells = (
        _capp_over([V_CHR10, V_CHR1_100, V_CHRX]),
        _cells_over([V_CHR2, V_CHR1_100, V_CHR1_20]),
    )

    capp_out, cells_out = reconcile_variants(capp, cells)

    pd.testing.assert_frame_equal(capp_out.data.obs, capp.data.obs)
    pd.testing.assert_frame_equal(cells_out.data.obs, cells.data.obs)
    assert capp_out.data.uns["reference_genome"] == "hg19"
    assert cells_out.data.uns["reference_genome"] == "hg19"
    # chr/pos/ref/alt are filled in for every variant, padded ones included.
    assert capp_out.data.var["chr"].tolist() == ["1", "1", "2", "10", "X"]
    assert capp_out.data.var["pos"].tolist() == [20, 100, 50, 5, 7]
    # Extra annotation is kept for measured variants and missing for padded ones.
    gene = capp_out.data.var["gene"]
    assert gene[V_CHR10] == f"GENE_{V_CHR10}"
    assert pd.isna(gene[V_CHR2])


def test_reconcile_variants_pads_other_layers_and_varm_with_missing_values():
    """The genotype layer and per-variant varm tables of real single-cell data get
    missing values (NaN) for padded variants, not invented values."""
    capp, cells = (
        _capp_over([V_CHR10, V_CHR1_100, V_CHRX]),
        _cells_over([V_CHR2, V_CHR1_100, V_CHR1_20]),
    )

    _, cells_out = reconcile_variants(capp, cells)

    genotype = _column(cells_out, "genotype", V_CHR1_100)
    np.testing.assert_array_equal(genotype, 1)
    assert np.isnan(_column(cells_out, "genotype", V_CHR10)).all()
    copy_numbers = cells_out.data.varm["clonal_copy_numbers"]
    assert list(copy_numbers.index) == UNION_ORDER
    assert copy_numbers.loc[V_CHR2, "c2"] == 3.0
    assert copy_numbers.loc[[V_CHR10, V_CHRX]].isna().all().all()


def test_reconcile_variants_warns_about_variants_the_other_technology_misses(caplog):
    capp, cells = (
        _capp_over([V_CHR10, V_CHR1_100, V_CHRX]),
        _cells_over([V_CHR2, V_CHR1_100, V_CHR1_20]),
    )

    with caplog.at_level(logging.WARNING):
        reconcile_variants(capp, cells)

    for name in (V_CHR10, V_CHRX, V_CHR2, V_CHR1_20):
        assert name in caplog.text
    assert V_CHR1_100 not in caplog.text


def test_reconcile_variants_sorts_without_warning_when_the_variant_sets_agree(caplog):
    capp, cells = _capp_over([V_CHR2, V_CHR1_100]), _cells_over([V_CHR1_100, V_CHR2])

    with caplog.at_level(logging.WARNING):
        capp_out, cells_out = reconcile_variants(capp, cells)

    assert list(capp_out.variant_names) == [V_CHR1_100, V_CHR2]
    assert list(cells_out.variant_names) == [V_CHR1_100, V_CHR2]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_reconcile_variants_restricts_a_clonal_structure_to_the_shared_variants(
    caplog,
):
    capp = _capp_over([V_CHR10, V_CHR1_100, V_CHRX])
    structure = _structure_over([V_CHR2, V_CHR1_100, V_CHR10])

    with caplog.at_level(logging.WARNING):
        capp_out, structure_out = reconcile_variants(capp, structure)

    assert isinstance(structure_out, ClonalStructure)
    assert list(capp_out.variant_names) == [V_CHR1_100, V_CHR10]
    assert list(structure_out.variant_names) == [V_CHR1_100, V_CHR10]
    np.testing.assert_array_equal(_column(capp_out, "total_alleles", V_CHR10), 100)
    np.testing.assert_array_equal(
        _column(structure_out, "variant_alleles", V_CHR10), [0, 1]
    )
    pd.testing.assert_frame_equal(structure_out.data.obs, structure.data.obs)
    for name in (V_CHRX, V_CHR2):  # dropped from one side each
        assert name in caplog.text


def test_reconcile_variants_leaves_its_inputs_unchanged():
    capp, cells = _capp_over([V_CHR10, V_CHR1_100]), _cells_over([V_CHR2, V_CHR1_100])
    capp_names, cells_names = list(capp.variant_names), list(cells.variant_names)

    reconcile_variants(capp, cells)

    assert list(capp.variant_names) == capp_names
    assert list(cells.variant_names) == cells_names
    assert np.asarray(capp.data.layers["total_alleles"]).shape == (2, 2)


@pytest.mark.parametrize("make_other", [_cells_over, _structure_over])
def test_reconcile_variants_rejects_different_reference_genomes(make_other):
    capp = _capp_over([V_CHR1_100], reference_genome="hg19")
    other = make_other([V_CHR1_100], reference_genome="hg38")

    with pytest.raises(ValueError, match="reference_genome"):
        reconcile_variants(capp, other)


@pytest.mark.parametrize("make_other", [_cells_over, _structure_over])
def test_reconcile_variants_rejects_variant_sets_without_a_shared_variant(make_other):
    with pytest.raises(ValueError, match="shared"):
        reconcile_variants(_capp_over([V_CHR1_100]), make_other([V_CHR2]))


def test_reconcile_variants_rejects_other_kinds_of_data():
    with pytest.raises(TypeError, match="SingleCellData or ClonalStructure"):
        reconcile_variants(_capp_over([V_CHR1_100]), _capp_over([V_CHR1_100]))


# ---------------------------------------------------------------------------
# CappseqData.with_empty_time_point: a time point without CAPP-seq data (zero depth),
# e.g. the single-cell sample's time when no plasma was drawn then.
# ---------------------------------------------------------------------------


def _capp_at(times: list[float]) -> CappseqData:
    total = pd.DataFrame(
        {
            "pseudotime_points": times,
            "chr1:100:C/T": [50 + i for i in range(len(times))],
            "chr1:200:A/G": [40 + i for i in range(len(times))],
        }
    )
    variant = pd.DataFrame(
        {
            "pseudotime_points": times,
            "chr1:100:C/T": [5 + i for i in range(len(times))],
            "chr1:200:A/G": [i for i in range(len(times))],
        }
    )
    return CappseqData.from_matrices(total_alleles=total, variant_alleles=variant)


def _times(data: CappseqData) -> list[float]:
    return data.data.obs["pseudotime_points"].astype(float).tolist()


def test_with_empty_time_point_adds_a_zero_depth_row_in_time_order():
    data = _capp_at([4.0, 7.0])

    result = data.with_empty_time_point(0.0)

    assert _times(result) == [0.0, 4.0, 7.0]
    np.testing.assert_array_equal(
        np.asarray(result.data.layers["total_alleles"]), [[0, 0], [50, 40], [51, 41]]
    )
    np.testing.assert_array_equal(
        np.asarray(result.data.layers["variant_alleles"]), [[0, 0], [5, 0], [6, 1]]
    )
    assert list(result.variant_names) == list(data.variant_names)


def test_with_empty_time_point_inserts_between_existing_time_points():
    result = _capp_at([0.0, 7.0]).with_empty_time_point(4.0)

    assert _times(result) == [0.0, 4.0, 7.0]
    np.testing.assert_array_equal(
        np.asarray(result.data.layers["total_alleles"])[1], [0, 0]
    )


def test_with_empty_time_point_leaves_the_original_unchanged():
    data = _capp_at([4.0, 7.0])

    data.with_empty_time_point(0.0)

    assert _times(data) == [4.0, 7.0]


def test_with_empty_time_point_gives_the_new_row_a_unique_name():
    result = _capp_at([4.0, 7.0]).with_empty_time_point(0.0)

    assert result.data.obs_names.is_unique


def test_with_empty_time_point_rejects_an_existing_time_point():
    with pytest.raises(ValueError, match="already"):
        _capp_at([0.0, 7.0]).with_empty_time_point(0.0)
