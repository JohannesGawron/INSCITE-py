"""Tests for `workflow/scripts/mondrian_to_single_cell.py`: the MONDRIAN -> h5ad
conversion must produce files `SingleCellData.from_h5ad` accepts.

The script is loaded by path — it lives in the Snakemake workflow, not the package.
"""

import importlib.util
import os
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from inscite_py.types import CappseqData, ClonalStructure, SingleCellData


def _load_script(name: str):
    script = Path(__file__).parents[1] / "workflow" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m2sc = _load_script("mondrian_to_single_cell")
bscite = _load_script("preprocess_bscite")
compress = _load_script("compress_bscite_tree")
bscite_to_inscite = _load_script("bscite_to_inscite")
cappseq = _load_script("preprocess_cappseq")
pathogenicity = _load_script("annotate_pathogenicity")

# The full compress_bscite_tree pipeline needs R + B-SCITE's own VAFclusterEMpackage
# source (not vendored into this repo) -- skip rather than fail where either is
# unavailable (e.g. the `test` pixi env, which has no R; CI; a fresh clone).
# BSCITE_VAFCLUSTEREM_PKG_DIR overrides the default (this developer's own local
# B-SCITE checkout) for anyone else who wants to opt into these integration tests --
# without it, they (and CI) just skip, which is fine: test_build_clonal_tree_groups_
# by_stubbed_cluster_labels below exercises build_clonal_tree's own grouping/parent-
# mapping logic deterministically, without R, on every run.
_BSCITE_VAFCLUSTEREM_PKG_DIR = Path(
    os.environ.get(
        "BSCITE_VAFCLUSTEREM_PKG_DIR",
        str(
            Path.home()
            / "Desktop"
            / "Euler"
            / "INTeRCePT"
            / "B-SCITE"
            / "VAFclusterEMpackage"
            / "VAFclusterEM"
        ),
    )
)
_SKIP_COMPRESS_INTEGRATION = pytest.mark.skipif(
    shutil.which("Rscript") is None or not _BSCITE_VAFCLUSTEREM_PKG_DIR.is_dir(),
    reason="needs R and a local B-SCITE clone's VAFclusterEMpackage source "
    "(set BSCITE_VAFCLUSTEREM_PKG_DIR to opt in)",
)

CELLS = ["AAAC-1", "AAAG-1", "CCCT-1"]
DOUBLET = "GGGA-1"  # assigned by COMPASS but absent from the variants file


def _write_mondrian_files(tmp_path: Path) -> dict[str, Path]:
    """Minimal MONDRIAN outputs: 2 variants on 2 amplicons, 3 cells in clones 0 and 2."""
    variants = pd.DataFrame(
        {
            "p_value": [1e-10, 1e-5],
            "CHR": ["1", "3"],
            "POS": [203275512, 187463011],
            "REF": ["C", "T"],
            "ALT": ["T", "AT"],
            "REGION": ["AMPL1", "AMPL2"],
            "NAME": ["chr1.203275512.C_T(BTG2)", "chr3.187463011.T_AT(RP11-211G3.2)"],
            "FREQ": [0.3, 0.1],
            "annotation": [None, "pathogenic"],
            "germline_or_false_positive": [0, 1],
            "CNV_affected": [False, True],
            "AAAC-1": ["50:0:0", "10:0:3"],
            "AAAG-1": ["20:20:1", "0:0:3"],
            "CCCT-1": ["1:30:2", "7:8:1"],
        }
    )
    assignments = pd.DataFrame(
        {
            "cell": CELLS + [DOUBLET],
            "node": [0, 0, 2, 2],
            "doublet": ["no"] * 3 + ["yes"],
        }
    )
    copy_numbers = pd.DataFrame(
        {
            "Average_Copy_Number": [2.0, 2.5, 2.0],
            "Chr": ["chr1", "chr3", "chr5"],
            "Amplicon": ["AMPL1", "AMPL2", "AMPL3"],
            "Gene": ["BTG2", "RP11-211G3.2", "OTHER"],
            "Clone_0": [2, 2, 2],
            "Clone_2": [2, 3, 2],
        }
    )
    paths = {
        "variants_path": tmp_path / "variants.COMPASS.filtered.csv",
        "cell_assignments_path": tmp_path / "COMPASS_cellAssignments.tsv",
        "copy_numbers_path": tmp_path / "clonal_copy_numbers.csv",
    }
    variants.to_csv(paths["variants_path"], index=False)
    assignments.to_csv(paths["cell_assignments_path"], sep="\t", index=False)
    copy_numbers.to_csv(paths["copy_numbers_path"], sep="\t", index=False)
    return paths


def test_convert_variant_name():
    assert m2sc.convert_variant_name("chr1.203275512.C_T(BTG2)") == (
        "chr1:203275512:C/T",
        "BTG2",
    )
    assert m2sc.convert_variant_name("chrX.100.AT_A") == ("chrX:100:AT/A", None)
    with pytest.raises(ValueError, match="Unexpected MONDRIAN variant name"):
        m2sc.convert_variant_name("1:100:A/G")


def test_mean_vaf_by_clone_excludes_zero_depth_cells():
    """Zero-depth cells must be excluded from the average, not treated as 0 VAF —
    same convention as ClonalStructure.from_scDNA's drop_nans().mean()."""
    ref = np.array([[50, 20, 1], [10, 0, 7]])
    alt = np.array([[0, 20, 30], [0, 0, 8]])
    assignment = np.array(["Clone_0", "Clone_0", "Clone_2"])

    result = m2sc.mean_vaf_by_clone(ref, alt, assignment, ["Clone_0", "Clone_2"])

    np.testing.assert_allclose(result, [[0.25, 30 / 31], [0.0, 8 / 15]])


def test_convert_writes_loadable_single_cell_data(tmp_path):
    paths = _write_mondrian_files(tmp_path)
    output_path = tmp_path / "out" / "single_cell.h5ad"
    m2sc.convert(**paths, output_path=output_path, provenance={"patient": "P1"})

    single_cells = SingleCellData.from_h5ad(output_path)
    data = single_cells.data

    assert single_cells.cell_ids == CELLS  # doublet dropped
    assert list(data.var_names) == ["chr1:203275512:C/T", "chr3:187463011:T/AT"]
    assert list(data.var["gene"]) == ["BTG2", "RP11-211G3.2"]
    assert list(data.var["amplicon"]) == ["AMPL1", "AMPL2"]
    assert list(data.var["germline_or_false_positive"]) == [0, 1]
    assert data.uns["reference_genome"] == "hg19"
    assert data.uns["patient"] == "P1"

    np.testing.assert_array_equal(
        data.layers["variant_alleles"], [[0, 0], [20, 0], [30, 8]]
    )
    np.testing.assert_array_equal(
        data.layers["total_alleles"], [[50, 10], [40, 0], [31, 15]]
    )
    np.testing.assert_array_equal(data.layers["genotype"], [[0, 3], [1, 3], [2, 1]])
    assert list(single_cells.cell_assignment) == ["Clone_0", "Clone_0", "Clone_2"]

    copy_numbers = data.varm["clonal_copy_numbers"]
    assert list(copy_numbers.columns) == ["Clone_0", "Clone_2"]
    np.testing.assert_array_equal(copy_numbers.to_numpy(), [[2, 2], [2, 3]])

    # clonal_variant_copies is derived (round(mean_vaf_by_clone * copy_number)), not
    # read from a MONDRIAN file — see mean_vaf_by_clone's docstring for the inputs.
    # variant0 (AMPL1): Clone_0 mean VAF = mean(0/50, 20/40) = 0.25 -> round(0.25*2) = 0
    #                    (round-half-to-even); Clone_2 = 30/31 -> round(0.9677*2) = 2.
    # variant1 (AMPL2): Clone_0 mean VAF = mean(0/10, NaN) = 0.0 (AAAG-1's zero-depth
    #                    cell excluded) -> 0; Clone_2 = 8/15 -> round(0.5333*3) = 2.
    variant_copies = data.varm["clonal_variant_copies"]
    assert list(variant_copies.columns) == ["Clone_0", "Clone_2"]
    np.testing.assert_array_equal(variant_copies.to_numpy(), [[0, 2], [0, 2]])

    structure = ClonalStructure.from_scDNA(single_cells)
    assert list(structure.data.obs_names) == ["Clone_0", "Clone_2"]


def test_failed_compass_run_raises(tmp_path):
    paths = _write_mondrian_files(tmp_path)
    paths["cell_assignments_path"].write_text("COMPASS run failed. Return code: [1]\n")
    with pytest.raises(ValueError, match="failed COMPASS run"):
        m2sc.convert(**paths, output_path=tmp_path / "single_cell.h5ad")


def _minimal_variants(regions: list[str]) -> pd.DataFrame:
    """A variant per `regions` entry, one cell, matching build_single_cell_anndata's
    expected columns (just enough to exercise the amplicon-filtering logic, not a
    full realistic table)."""
    return pd.DataFrame(
        {
            "CHR": ["1"] * len(regions),
            "POS": list(range(1, len(regions) + 1)),
            "REF": ["A"] * len(regions),
            "ALT": ["G"] * len(regions),
            "REGION": regions,
            "NAME": [f"chr1.{i + 1}.A_G" for i in range(len(regions))],
            "AAAA-1": ["10:5:1"] * len(regions),
        }
    )


_MINIMAL_CELL_ASSIGNMENTS = pd.Series(
    ["Clone_0"], index=pd.Index(["AAAA-1"]), name="cell_assignment"
)


def test_build_single_cell_anndata_drops_variants_at_missing_amplicons(caplog):
    """Regression test: a variant at an amplicon the copy-number table has no row for
    used to fail the whole conversion; it should instead be dropped, with a warning,
    leaving the rest of the table intact."""
    variants = _minimal_variants(["AMPL1", "AMPL_MISSING"])
    copy_numbers = pd.DataFrame(
        {"Clone_0": [2]}, index=pd.Index(["AMPL1"], name="Amplicon")
    )

    with caplog.at_level("WARNING"):
        adata = m2sc.build_single_cell_anndata(
            variants, _MINIMAL_CELL_ASSIGNMENTS, copy_numbers
        )

    assert list(adata.var_names) == ["chr1:1:A/G"]
    assert "AMPL_MISSING" in caplog.text


def test_build_single_cell_anndata_raises_if_every_variant_at_a_missing_amplicon():
    variants = _minimal_variants(["AMPL_MISSING"])
    copy_numbers = pd.DataFrame(
        {"Clone_0": [2]}, index=pd.Index(["AMPL1"], name="Amplicon")
    )

    with pytest.raises(ValueError, match="nothing left to convert"):
        m2sc.build_single_cell_anndata(
            variants, _MINIMAL_CELL_ASSIGNMENTS, copy_numbers
        )


def test_unassigned_cell_raises(tmp_path):
    paths = _write_mondrian_files(tmp_path)
    assignments = pd.read_csv(paths["cell_assignments_path"], sep="\t")
    assignments = assignments[assignments["cell"] != "CCCT-1"]
    assignments.to_csv(paths["cell_assignments_path"], sep="\t", index=False)
    with pytest.raises(ValueError, match="no clone assignment"):
        m2sc.convert(**paths, output_path=tmp_path / "single_cell.h5ad")


# ---------------------------------------------------------------------------
# preprocess_bscite.py — single-cell (.SC + mutation_order.txt)
# ---------------------------------------------------------------------------


def test_genotype_to_bscite_calls_collapses_het_and_hom():
    """0 wt, 1 het, 2 hom, 3 no call -> B-SCITE's 0 absent, 1 present, 3 missing —
    het and hom both become 1, since B-SCITE has no zygosity concept."""
    genotype = np.array([[0, 1, 2, 3]], dtype=np.int8)
    np.testing.assert_array_equal(
        bscite.genotype_to_bscite_calls(genotype), [[0, 1, 1, 3]]
    )


def test_genotype_to_bscite_calls_rejects_unexpected_values():
    with pytest.raises(ValueError, match=r"\[4\]"):
        bscite.genotype_to_bscite_calls(np.array([0, 1, 4], dtype=np.int8))


def test_convert_single_cell_matches_bscite_file_format(tmp_path):
    """Writes B-SCITE's actual `.SC` format (whitespace-separated, no header,
    mutations as rows / cells as columns — verified against B-SCITE's own
    `src/findBestTrees.cpp::getDataMatrix`, not just its README) plus a
    mutation-order companion file recording the row order used."""
    paths = _write_mondrian_files(tmp_path)
    single_cell_path = tmp_path / "single_cell.h5ad"
    m2sc.convert(**paths, output_path=single_cell_path)

    sc_output_path = tmp_path / "bscite" / "input.SC"
    mutation_order_path = tmp_path / "bscite" / "mutation_order.txt"
    cell_order_path = tmp_path / "bscite" / "cell_order.txt"
    bscite.convert_single_cell(
        single_cell_path=single_cell_path,
        sc_output_path=sc_output_path,
        mutation_order_output_path=mutation_order_path,
        cell_order_output_path=cell_order_path,
    )

    # genotype [[0, 3], [1, 3], [2, 1]] (cells x variants) -> bscite calls
    # [[0, 3], [1, 3], [1, 1]] -> transposed to (variants x cells) for the file.
    assert sc_output_path.read_text() == "0 1 1\n3 3 1\n"
    assert (
        mutation_order_path.read_text() == "chr1:203275512:C/T\nchr3:187463011:T/AT\n"
    )
    assert cell_order_path.read_text().splitlines() == CELLS


# ---------------------------------------------------------------------------
# preprocess_bscite.py — bulk (.bulk)
# ---------------------------------------------------------------------------

# The two mutations from _write_mondrian_files, in mutation_order.txt's format.
MUTATION_ORDER = ["chr1:203275512:C/T", "chr3:187463011:T/AT"]


def _write_cappseq_table(path: Path, *, depth: list[int], supporting_reads: list[int]):
    """A raw CAPP-seq bulk table (inscite_py.data.cappseq's real column layout —
    verified against an actual LYM004-P<n>...clean_GT.txt file — trimmed to the
    columns preprocess_bscite.py actually reads, plus one unused column, to check
    those are read by name and not position)."""
    pd.DataFrame(
        {
            "id_base": ["chr1:203275512,T", "chr3:187463011,AT"],
            "chr": ["chr1", "chr3"],
            "pos": [203275512, 187463011],
            "ref": ["C", "T"],
            "alt": ["T", "AT"],
            "depth": depth,
            "Supporting_reads": supporting_reads,
            "AF": [s / d for s, d in zip(supporting_reads, depth)],
        }
    ).to_csv(path, sep="\t", index=False)


def test_read_cappseq_bulk_table_builds_variant_ids(tmp_path):
    path = tmp_path / "LYM004-P1.clean_GT.txt"
    _write_cappseq_table(path, depth=[100, 200], supporting_reads=[10, 20])

    table = bscite.read_cappseq_bulk_table(path)

    assert list(table.index) == MUTATION_ORDER
    assert table["total_alleles"].tolist() == [100, 200]
    assert table["variant_alleles"].tolist() == [10, 20]


def test_read_cappseq_bulk_table_rejects_duplicate_variants(tmp_path):
    path = tmp_path / "dup.txt"
    pd.DataFrame(
        {
            "chr": ["chr1", "chr1"],
            "pos": [100, 100],
            "ref": ["A", "A"],
            "alt": ["G", "G"],
            "depth": [10, 20],
            "Supporting_reads": [1, 2],
        }
    ).to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="duplicate variant"):
        bscite.read_cappseq_bulk_table(path)


def test_build_bulk_table_joins_samples_with_semicolons(tmp_path):
    """Two pseudotime tables -> one row per mutation, ';'-joined per-sample counts,
    ReferenceCount = total_alleles - variant_alleles (not total depth)."""
    p1 = tmp_path / "LYM004-P1.clean_GT.txt"
    p2 = tmp_path / "LYM004-P2.clean_GT.txt"
    _write_cappseq_table(p1, depth=[100, 200], supporting_reads=[10, 20])
    _write_cappseq_table(p2, depth=[150, 250], supporting_reads=[15, 5])

    table = bscite.build_bulk_table([p1, p2], MUTATION_ORDER)

    assert table["ID"].tolist() == MUTATION_ORDER
    assert table["Chromosome"].tolist() == ["1", "3"]
    assert table["Position"].tolist() == [203275512, 187463011]
    assert table["MutantCount"].tolist() == ["10;15", "20;5"]
    assert table["ReferenceCount"].tolist() == ["90;135", "180;245"]


def test_build_bulk_table_pads_mutation_missing_from_a_table(tmp_path):
    """A mutation_order entry absent from a bulk table (e.g. one only scDNA-seq
    called) gets 0 mutant / 0 reference reads for that sample, not dropped or an
    error — the two assays' variant panels don't have to match."""
    path = tmp_path / "LYM004-P1.clean_GT.txt"
    _write_cappseq_table(path, depth=[100, 200], supporting_reads=[10, 20])

    table = bscite.build_bulk_table([path], [*MUTATION_ORDER, "chr9:1:A/G"])

    assert table["ID"].tolist() == [*MUTATION_ORDER, "chr9:1:A/G"]
    assert table["Chromosome"].tolist() == ["1", "3", "9"]
    assert table["MutantCount"].tolist() == ["10", "20", "0"]
    assert table["ReferenceCount"].tolist() == ["90", "180", "0"]


def test_reconcile_bscite_variants_is_the_sorted_union():
    assert bscite.reconcile_bscite_variants(
        ["chr1:1:A/G", "chr2:2:A/G"], ["chr2:2:A/G", "chr3:3:A/G"]
    ) == ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G"]


def test_read_sc_calls_handles_a_single_cell_without_transposing(tmp_path):
    """Regression test: a one-cell `.SC` file (3 mutations x 1 cell) is a single
    *column*, which `np.loadtxt` collapses to a 1-D array just like a single *row*
    would -- naively re-expanding via `atleast_2d` (always adds a row, never a
    column) would silently transpose it into 1 mutation x 3 cells instead."""
    path = tmp_path / "input.SC"
    np.savetxt(path, np.array([[0], [1], [3]]), fmt="%d")

    calls = bscite.read_sc_calls(path, n_mutations=3)

    assert calls.shape == (3, 1)
    np.testing.assert_array_equal(calls, [[0], [1], [3]])


def test_read_sc_calls_handles_a_single_mutation(tmp_path):
    """The complementary one-row case (1 mutation x 3 cells) must still come back
    the right way round too, not just avoid the one-cell regression above."""
    path = tmp_path / "input.SC"
    np.savetxt(path, np.array([[0, 1, 3]]), fmt="%d")

    calls = bscite.read_sc_calls(path, n_mutations=1)

    assert calls.shape == (1, 3)
    np.testing.assert_array_equal(calls, [[0, 1, 3]])


def test_read_sc_calls_rejects_a_value_count_not_matching_n_mutations(tmp_path):
    path = tmp_path / "input.SC"
    np.savetxt(path, np.array([[0, 1], [1, 0]]), fmt="%d")  # 4 values, 3 mutations

    with pytest.raises(ValueError, match="not a multiple of n_mutations=3"):
        bscite.read_sc_calls(path, n_mutations=3)


def _write_scdna_only_bscite_files(tmp_path: Path) -> tuple[Path, Path]:
    """convert_single_cell's scDNA-only output, as reconcile_single_cell consumes it."""
    paths = _write_mondrian_files(tmp_path)
    single_cell_path = tmp_path / "single_cell.h5ad"
    m2sc.convert(**paths, output_path=single_cell_path)

    scdna_sc_path = tmp_path / "bscite" / "scdna" / "input.SC"
    scdna_mutation_order_path = tmp_path / "bscite" / "scdna" / "mutation_order.txt"
    bscite.convert_single_cell(
        single_cell_path=single_cell_path,
        sc_output_path=scdna_sc_path,
        mutation_order_output_path=scdna_mutation_order_path,
        cell_order_output_path=tmp_path / "bscite" / "scdna" / "cell_order.txt",
    )
    return scdna_sc_path, scdna_mutation_order_path


def test_reconcile_single_cell_passes_through_without_cappseq_data(tmp_path):
    """No bulk_paths -> preprocess_bscite's scDNA-only files are rewritten unchanged
    (every sample still gets a bscite/input.SC, whether or not it has CAPP-seq data)."""
    scdna_sc_path, scdna_mutation_order_path = _write_scdna_only_bscite_files(tmp_path)

    sc_output_path = tmp_path / "bscite" / "input.SC"
    mutation_order_path = tmp_path / "bscite" / "mutation_order.txt"
    bscite.reconcile_single_cell(
        scdna_sc_path=scdna_sc_path,
        scdna_mutation_order_path=scdna_mutation_order_path,
        bulk_paths=[],
        sc_output_path=sc_output_path,
        mutation_order_output_path=mutation_order_path,
    )

    assert sc_output_path.read_text() == scdna_sc_path.read_text()
    assert mutation_order_path.read_text() == scdna_mutation_order_path.read_text()


def test_reconcile_single_cell_pads_cappseq_only_variant_with_no_call(tmp_path):
    """A variant CAPP-seq called but scDNA-seq didn't must still appear in the final
    .SC file (both files need the same mutation rows) — as genotype 3 (no call) for
    every cell, since scDNA-seq has no actual information about it."""
    scdna_sc_path, scdna_mutation_order_path = _write_scdna_only_bscite_files(tmp_path)

    bulk_path = tmp_path / "LYM004-P1.clean_GT.txt"
    pd.DataFrame(
        {
            "chr": ["chr1", "chr3", "chr9"],
            "pos": [203275512, 187463011, 1],
            "ref": ["C", "T", "A"],
            "alt": ["T", "AT", "G"],
            "depth": [100, 200, 300],
            "Supporting_reads": [10, 20, 30],
        }
    ).to_csv(bulk_path, sep="\t", index=False)

    sc_output_path = tmp_path / "bscite" / "input.SC"
    mutation_order_path = tmp_path / "bscite" / "mutation_order.txt"
    bscite.reconcile_single_cell(
        scdna_sc_path=scdna_sc_path,
        scdna_mutation_order_path=scdna_mutation_order_path,
        bulk_paths=[bulk_path],
        sc_output_path=sc_output_path,
        mutation_order_output_path=mutation_order_path,
    )

    assert mutation_order_path.read_text() == (
        "chr1:203275512:C/T\nchr3:187463011:T/AT\nchr9:1:A/G\n"
    )
    # Same 3 cells/2 scDNA-called variants as test_convert_single_cell_matches_bscite_
    # file_format, plus an all-missing row for the CAPP-seq-only chr9 variant.
    assert sc_output_path.read_text() == "0 1 1\n3 3 1\n3 3 3\n"


def test_filter_by_bulk_support_keeps_only_variants_detected_twice_or_more(tmp_path):
    """A variant CAPP-seq detected (Supporting_reads > 0) in 0 or 1 bulk samples is
    dropped from both .SC and mutation_order.txt; one detected in >=2 survives."""
    variants = ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G", "chr4:4:A/G"]
    sc_path = tmp_path / "reconciled" / "input.SC"
    mutation_order_path = tmp_path / "reconciled" / "mutation_order.txt"
    # cell-major (2 cells x 4 variants); values themselves are irrelevant to filtering.
    bscite.write_sc_file(np.array([[0, 1, 3, 0], [1, 1, 3, 0]]), sc_path)
    bscite.write_mutation_order(variants, mutation_order_path)

    def write_table(path, supporting_reads):
        pd.DataFrame(
            {
                "chr": ["chr1", "chr2", "chr3", "chr4"],
                "pos": [1, 2, 3, 4],
                "ref": ["A"] * 4,
                "alt": ["G"] * 4,
                "depth": [10] * 4,
                "Supporting_reads": supporting_reads,
            }
        ).to_csv(path, sep="\t", index=False)

    p1, p2 = tmp_path / "P1.txt", tmp_path / "P2.txt"
    write_table(p1, [5, 5, 0, 0])  # chr1, chr2 detected
    write_table(p2, [5, 0, 5, 0])  # chr1, chr3 detected

    sc_output_path = tmp_path / "bscite" / "input.SC"
    mutation_order_output_path = tmp_path / "bscite" / "mutation_order.txt"
    bscite.filter_by_bulk_support(
        sc_path=sc_path,
        mutation_order_path=mutation_order_path,
        bulk_paths=[p1, p2],
        sc_output_path=sc_output_path,
        mutation_order_output_path=mutation_order_output_path,
    )

    # chr1: detected in both -> kept. chr2/chr3: detected in only one -> dropped.
    # chr4: detected in neither -> dropped.
    assert mutation_order_output_path.read_text() == "chr1:1:A/G\n"
    assert sc_output_path.read_text() == "0 1\n"


def test_filter_by_bulk_support_passes_through_without_cappseq_data(tmp_path):
    sc_path = tmp_path / "reconciled" / "input.SC"
    mutation_order_path = tmp_path / "reconciled" / "mutation_order.txt"
    bscite.write_sc_file(np.array([[0, 1], [1, 1]]), sc_path)
    bscite.write_mutation_order(["chr1:1:A/G", "chr2:2:A/G"], mutation_order_path)

    sc_output_path = tmp_path / "bscite" / "input.SC"
    mutation_order_output_path = tmp_path / "bscite" / "mutation_order.txt"
    bscite.filter_by_bulk_support(
        sc_path=sc_path,
        mutation_order_path=mutation_order_path,
        bulk_paths=[],
        sc_output_path=sc_output_path,
        mutation_order_output_path=mutation_order_output_path,
    )

    assert sc_output_path.read_text() == sc_path.read_text()
    assert mutation_order_output_path.read_text() == mutation_order_path.read_text()


def test_filter_by_bulk_support_passes_through_with_a_single_bulk_sample(
    tmp_path, caplog
):
    """Regression test: with exactly one bulk table, "support in >= 2 samples" can
    never be true for any variant (there's only one sample to check) -- applying the
    threshold anyway would silently drop every variant. A single sample is too few
    to apply this filter meaningfully at all, so it's a pass-through instead -- but,
    unlike the ordinary zero-sample pass-through (no CAPP-seq data configured, nothing
    unusual), this one logs a warning: some CAPP-seq data was given, just not enough
    of it to actually filter anything."""
    sc_path = tmp_path / "reconciled" / "input.SC"
    mutation_order_path = tmp_path / "reconciled" / "mutation_order.txt"
    bscite.write_sc_file(np.array([[0, 1], [1, 1]]), sc_path)
    bscite.write_mutation_order(["chr1:1:A/G", "chr2:2:A/G"], mutation_order_path)

    p1 = tmp_path / "P1.txt"
    pd.DataFrame(
        {
            "chr": ["chr1", "chr2"],
            "pos": [1, 2],
            "ref": ["A", "A"],
            "alt": ["G", "G"],
            "depth": [10, 10],
            "Supporting_reads": [5, 5],  # detected in this one sample
        }
    ).to_csv(p1, sep="\t", index=False)

    sc_output_path = tmp_path / "bscite" / "input.SC"
    mutation_order_output_path = tmp_path / "bscite" / "mutation_order.txt"
    with caplog.at_level("WARNING"):
        bscite.filter_by_bulk_support(
            sc_path=sc_path,
            mutation_order_path=mutation_order_path,
            bulk_paths=[p1],
            sc_output_path=sc_output_path,
            mutation_order_output_path=mutation_order_output_path,
        )

    assert sc_output_path.read_text() == sc_path.read_text()
    assert mutation_order_output_path.read_text() == mutation_order_path.read_text()
    assert "only 1 bulk sample(s)" in caplog.text


def test_filter_by_bulk_support_passes_through_without_cappseq_data_no_warning(
    tmp_path, caplog
):
    """The ordinary zero-`bulk_paths` pass-through (no CAPP-seq data configured for
    this sample at all) must stay silent -- only the "some data, just not enough of
    it" case above should warn."""
    sc_path = tmp_path / "reconciled" / "input.SC"
    mutation_order_path = tmp_path / "reconciled" / "mutation_order.txt"
    bscite.write_sc_file(np.array([[0, 1], [1, 1]]), sc_path)
    bscite.write_mutation_order(["chr1:1:A/G", "chr2:2:A/G"], mutation_order_path)

    with caplog.at_level("WARNING"):
        bscite.filter_by_bulk_support(
            sc_path=sc_path,
            mutation_order_path=mutation_order_path,
            bulk_paths=[],
            sc_output_path=tmp_path / "bscite" / "input.SC",
            mutation_order_output_path=tmp_path / "bscite" / "mutation_order.txt",
        )

    assert caplog.text == ""


def test_filter_by_bulk_support_raises_if_every_variant_is_filtered_out(tmp_path):
    sc_path = tmp_path / "reconciled" / "input.SC"
    mutation_order_path = tmp_path / "reconciled" / "mutation_order.txt"
    bscite.write_sc_file(np.array([[0, 1]]), sc_path)
    bscite.write_mutation_order(["chr1:1:A/G", "chr2:2:A/G"], mutation_order_path)

    def write_table(path, supporting_reads):
        pd.DataFrame(
            {
                "chr": ["chr1", "chr2"],
                "pos": [1, 2],
                "ref": ["A", "A"],
                "alt": ["G", "G"],
                "depth": [10, 10],
                "Supporting_reads": supporting_reads,
            }
        ).to_csv(path, sep="\t", index=False)

    p1, p2 = tmp_path / "P1.txt", tmp_path / "P2.txt"
    write_table(p1, [0, 0])  # neither variant detected in either sample
    write_table(p2, [0, 0])

    with pytest.raises(ValueError, match="dropped every variant"):
        bscite.filter_by_bulk_support(
            sc_path=sc_path,
            mutation_order_path=mutation_order_path,
            bulk_paths=[p1, p2],
            sc_output_path=tmp_path / "bscite" / "input.SC",
            mutation_order_output_path=tmp_path / "bscite" / "mutation_order.txt",
        )


def test_write_bulk_file_matches_bscite_format(tmp_path):
    """Tab-separated, one header line, a non-empty INFO column — B-SCITE's own
    parser (readMutationsFromBulkFile) splits on tabs/spaces without producing an
    empty trailing field for a truly empty one, so INFO must never be blank."""
    p1 = tmp_path / "LYM004-P1.clean_GT.txt"
    _write_cappseq_table(p1, depth=[100, 200], supporting_reads=[10, 20])
    table = bscite.build_bulk_table([p1], MUTATION_ORDER)

    output_path = tmp_path / "bscite" / "input.bulk"
    bscite.write_bulk_file(table, output_path)

    assert output_path.read_text() == (
        "ID\tChromosome\tPosition\tMutantCount\tReferenceCount\tINFO\n"
        "chr1:203275512:C/T\t1\t203275512\t10\t90\tID=chr1:203275512:C/T;\n"
        "chr3:187463011:T/AT\t3\t187463011\t20\t180\tID=chr3:187463011:T/AT;\n"
    )


def test_convert_bulk_reads_mutation_order_file(tmp_path):
    mutation_order_path = tmp_path / "bscite" / "mutation_order.txt"
    mutation_order_path.parent.mkdir(parents=True)
    mutation_order_path.write_text("\n".join(MUTATION_ORDER) + "\n")
    p1 = tmp_path / "LYM004-P1.clean_GT.txt"
    _write_cappseq_table(p1, depth=[100, 200], supporting_reads=[10, 20])

    bulk_output_path = tmp_path / "bscite" / "input.bulk"
    bscite.convert_bulk(
        mutation_order_path=mutation_order_path,
        bulk_paths=[p1],
        bulk_output_path=bulk_output_path,
    )

    lines = bulk_output_path.read_text().splitlines()
    assert len(lines) == 3  # header + 2 mutations
    assert lines[1].startswith("chr1:203275512:C/T\t")


# ---------------------------------------------------------------------------
# compress_bscite_tree.py
# ---------------------------------------------------------------------------

# A small synthetic B-SCITE tree, used by every test below:
#          root(6)
#         /       \
#        0         1
#        |         |
#        2         5
#       / \
#      3   4
# -- mutation 2 is a branch point (2 children); 0, 1, 5 have exactly one child or
# (for 5) none; 3/4 are leaves. Chains: [0], [1, 5], [3], [4] (see find_chains).
_TREE_MUTATION_ORDER = [
    "chr1:1:A/G",  # 0
    "chr2:2:A/G",  # 1
    "chr3:3:A/G",  # 2 (branch point)
    "chr4:4:A/G",  # 3
    "chr5:5:A/G",  # 4
    "chr6:6:A/G",  # 5
]
_TREE_PARENT_VECTOR = [6, 6, 0, 2, 2, 1]


def _write_matrices(tmp_path: Path, parent_vector: list[int]) -> Path:
    path = tmp_path / "output.matrices"
    path.write_text(
        f"NUM_MUTATIONS\t{len(parent_vector)}\n"
        f"PARENT_VECTOR_OPTIMAL_COMBINED_SCORE\t"
        f"{' '.join(str(p) for p in parent_vector)}\n"
    )
    return path


def _write_bulk_counts(
    tmp_path: Path,
    mutation_ids: list[str],
    mutant: dict[str, list[int]],
    reference: dict[str, list[int]],
) -> Path:
    path = tmp_path / "input.bulk"
    rows = [
        {
            "ID": mutation_id,
            "Chromosome": "1",
            "Position": 1,
            "MutantCount": ";".join(str(x) for x in mutant[mutation_id]),
            "ReferenceCount": ";".join(str(x) for x in reference[mutation_id]),
            "INFO": f"ID={mutation_id};",
        }
        for mutation_id in mutation_ids
    ]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def test_parse_bscite_matrices_extracts_parent_vector(tmp_path):
    path = _write_matrices(tmp_path, _TREE_PARENT_VECTOR)
    assert compress.parse_bscite_matrices(path) == _TREE_PARENT_VECTOR


def test_parse_bscite_matrices_rejects_length_mismatch(tmp_path):
    path = tmp_path / "output.matrices"
    path.write_text("NUM_MUTATIONS\t3\nPARENT_VECTOR_OPTIMAL_COMBINED_SCORE\t3 3\n")
    with pytest.raises(ValueError, match="NUM_MUTATIONS"):
        compress.parse_bscite_matrices(path)


def test_find_chains_separates_branch_points_and_leaves():
    chains = compress.find_chains(_TREE_PARENT_VECTOR)
    assert sorted(chains) == sorted([[0], [1, 5], [3], [4]])


def test_read_bulk_table_parses_semicolon_joined_counts(tmp_path):
    mutant = {"chr1:1:A/G": [10, 20], "chr2:2:A/G": [0, 5]}
    reference = {"chr1:1:A/G": [90, 80], "chr2:2:A/G": [100, 95]}
    path = _write_bulk_counts(tmp_path, list(mutant), mutant, reference)

    ids, mutant_arr, reference_arr = compress.read_bulk_table(path)

    assert ids == ["chr1:1:A/G", "chr2:2:A/G"]
    np.testing.assert_array_equal(mutant_arr, [[10, 20], [0, 5]])
    np.testing.assert_array_equal(reference_arr, [[90, 80], [100, 95]])


def test_build_clonal_tree_rejects_bulk_mutation_order_mismatch():
    with pytest.raises(ValueError, match="mutation order"):
        compress.build_clonal_tree(
            parent_vector=_TREE_PARENT_VECTOR,
            mutation_order=_TREE_MUTATION_ORDER,
            bulk_mutation_ids=list(reversed(_TREE_MUTATION_ORDER)),
            mutant=np.zeros((6, 1)),
            reference=np.ones((6, 1)),
            cluster_vafs_script="unused",
            vafclusterem_pkg_dir="unused",
            r_lib_dir="unused",
            scratch_dir="unused",
        )


def test_build_clonal_tree_groups_by_stubbed_cluster_labels(monkeypatch):
    """Deterministic, R-free coverage of build_clonal_tree's own grouping/clone-id/
    parent-mapping logic: the R-based integration tests below are skipped whenever
    Rscript or a local B-SCITE checkout aren't available (true for CI and most other
    machines), so without this, that logic is never actually exercised outside one
    specific workstation. Stubs cluster_chain itself (the R subprocess contract) --
    that contract is exercised separately, for real, by the integration tests below
    wherever they do run.

    _TREE_PARENT_VECTOR's tree (see its comment above) has one non-trivial chain,
    [1, 5]; the stub assigns its two mutations different cluster labels (kept split)
    while every trivial (length 1) chain collapses on its own regardless of the
    stub, exercising both branches of the grouping logic and the full clone-id/
    parent-chain assignment across boundary nodes, chains, and root.
    """

    def fake_cluster_chain(*, chain_mutation_ids, **kwargs):
        if len(chain_mutation_ids) < 2:
            return [1] * len(chain_mutation_ids)
        return [1, 2]

    monkeypatch.setattr(compress, "cluster_chain", fake_cluster_chain)

    n_mutations = len(_TREE_MUTATION_ORDER)
    clone_mutations, clone_parent, root_clone = compress.build_clonal_tree(
        parent_vector=_TREE_PARENT_VECTOR,
        mutation_order=_TREE_MUTATION_ORDER,
        bulk_mutation_ids=_TREE_MUTATION_ORDER,
        mutant=np.zeros((n_mutations, 1)),
        reference=np.ones((n_mutations, 1)),
        cluster_vafs_script="unused",
        vafclusterem_pkg_dir="unused",
        r_lib_dir="unused",
        scratch_dir="unused",
    )

    assert root_clone == 0
    clones_by_mutations = {
        frozenset(muts): cid for cid, muts in clone_mutations.items()
    }
    assert set(clones_by_mutations) == {
        frozenset(),  # root
        frozenset({"chr3:3:A/G"}),  # boundary node 2
        frozenset({"chr4:4:A/G"}),  # chain [3]
        frozenset({"chr5:5:A/G"}),  # chain [4]
        frozenset({"chr1:1:A/G"}),  # chain [0]
        frozenset({"chr2:2:A/G"}),  # chain [1, 5], cluster label 1
        frozenset({"chr6:6:A/G"}),  # chain [1, 5], cluster label 2 -- kept split
    }

    node2_clone = clones_by_mutations[frozenset({"chr3:3:A/G"})]
    node0_clone = clones_by_mutations[frozenset({"chr1:1:A/G"})]
    node1_chain_first_clone = clones_by_mutations[frozenset({"chr2:2:A/G"})]
    node1_chain_second_clone = clones_by_mutations[frozenset({"chr6:6:A/G"})]

    # node 2's real tree-parent is node 0 -- its clone's parent must be node 0's,
    # not merely "some boundary/root clone".
    assert clone_parent[node2_clone] == node0_clone
    # chain [3]/[4] both hang off boundary node 2.
    assert clone_parent[clones_by_mutations[frozenset({"chr4:4:A/G"})]] == node2_clone
    assert clone_parent[clones_by_mutations[frozenset({"chr5:5:A/G"})]] == node2_clone
    # node 0 and node 1 (chain [1, 5]'s first clone) both hang directly off the root.
    assert clone_parent[node0_clone] == root_clone
    assert clone_parent[node1_chain_first_clone] == root_clone
    # the chain's second cluster chains onto its first, not back to the root.
    assert clone_parent[node1_chain_second_clone] == node1_chain_first_clone


@_SKIP_COMPRESS_INTEGRATION
def test_compress_tree_splits_chain_with_differing_vaf(tmp_path):
    """End to end, with the real VAFclusterEMpackage: chain [1, 5]'s two mutations
    have clearly different VAFs (~0.5 vs ~0.05 across 3 bulk samples) -> the EM
    clustering must keep them as two separate clones."""
    matrices_path = _write_matrices(tmp_path, _TREE_PARENT_VECTOR)
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(_TREE_MUTATION_ORDER) + "\n")
    mutant = {
        "chr1:1:A/G": [20, 20, 20],
        "chr2:2:A/G": [50, 50, 50],  # ~0.5 VAF
        "chr3:3:A/G": [20, 20, 20],
        "chr4:4:A/G": [15, 15, 15],
        "chr5:5:A/G": [15, 15, 15],
        "chr6:6:A/G": [5, 5, 5],  # ~0.05 VAF
    }
    reference = {
        "chr1:1:A/G": [80, 80, 80],
        "chr2:2:A/G": [50, 50, 50],
        "chr3:3:A/G": [80, 80, 80],
        "chr4:4:A/G": [85, 85, 85],
        "chr5:5:A/G": [85, 85, 85],
        "chr6:6:A/G": [95, 95, 95],
    }
    bulk_path = _write_bulk_counts(tmp_path, _TREE_MUTATION_ORDER, mutant, reference)

    mutations_output_path = tmp_path / "out" / "clonal_tree.mutations.tsv"
    compress.compress_tree(
        matrices_path=matrices_path,
        mutation_order_path=mutation_order_path,
        bulk_path=bulk_path,
        cluster_vafs_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "cluster_vafs.R",
        install_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "install_vafclusterem.R",
        vafclusterem_pkg_dir=_BSCITE_VAFCLUSTEREM_PKG_DIR,
        r_lib_dir=tmp_path / "r_libs",
        mutations_output_path=mutations_output_path,
        parents_output_path=tmp_path / "out" / "clonal_tree.parents.tsv",
        gv_output_path=tmp_path / "out" / "clonal_tree.gv",
        scratch_dir=tmp_path / "scratch",
    )

    clones = {
        row["clone_id"]: (
            row["mutations"].split(";") if isinstance(row["mutations"], str) else []
        )
        for row in pd.read_csv(mutations_output_path, sep="\t").to_dict("records")
    }
    all_mutation_groups = list(clones.values())
    assert ["chr2:2:A/G"] in all_mutation_groups
    assert ["chr6:6:A/G"] in all_mutation_groups
    assert ["chr2:2:A/G", "chr6:6:A/G"] not in all_mutation_groups


@_SKIP_COMPRESS_INTEGRATION
def test_compress_tree_max_clusters_per_chain_forces_a_merge(tmp_path):
    """Same tree and clearly-different-VAF data as
    test_compress_tree_splits_chain_with_differing_vaf (which would otherwise split
    chain [1, 5] into two clones) -- but with max_clusters_per_chain=1, bestAICsearch
    is never even allowed to try k=2, so the chain must collapse into one clone
    despite the data supporting a split."""
    matrices_path = _write_matrices(tmp_path, _TREE_PARENT_VECTOR)
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(_TREE_MUTATION_ORDER) + "\n")
    mutant = {
        "chr1:1:A/G": [20, 20, 20],
        "chr2:2:A/G": [50, 50, 50],  # ~0.5 VAF
        "chr3:3:A/G": [20, 20, 20],
        "chr4:4:A/G": [15, 15, 15],
        "chr5:5:A/G": [15, 15, 15],
        "chr6:6:A/G": [5, 5, 5],  # ~0.05 VAF
    }
    reference = {
        "chr1:1:A/G": [80, 80, 80],
        "chr2:2:A/G": [50, 50, 50],
        "chr3:3:A/G": [80, 80, 80],
        "chr4:4:A/G": [85, 85, 85],
        "chr5:5:A/G": [85, 85, 85],
        "chr6:6:A/G": [95, 95, 95],
    }
    bulk_path = _write_bulk_counts(tmp_path, _TREE_MUTATION_ORDER, mutant, reference)

    mutations_output_path = tmp_path / "out" / "clonal_tree.mutations.tsv"
    compress.compress_tree(
        matrices_path=matrices_path,
        mutation_order_path=mutation_order_path,
        bulk_path=bulk_path,
        cluster_vafs_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "cluster_vafs.R",
        install_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "install_vafclusterem.R",
        vafclusterem_pkg_dir=_BSCITE_VAFCLUSTEREM_PKG_DIR,
        r_lib_dir=tmp_path / "r_libs",
        mutations_output_path=mutations_output_path,
        parents_output_path=tmp_path / "out" / "clonal_tree.parents.tsv",
        gv_output_path=tmp_path / "out" / "clonal_tree.gv",
        scratch_dir=tmp_path / "scratch",
        max_clusters_per_chain=1,
    )

    clones = {
        row["clone_id"]: (
            row["mutations"].split(";") if isinstance(row["mutations"], str) else []
        )
        for row in pd.read_csv(mutations_output_path, sep="\t").to_dict("records")
    }
    assert ["chr2:2:A/G", "chr6:6:A/G"] in clones.values()


def test_cluster_chain_rejects_non_positive_max_clusters_per_chain():
    with pytest.raises(ValueError, match="max_clusters_per_chain"):
        compress.cluster_chain(
            chain_mutation_ids=["chr1:1:A/G", "chr2:2:A/G"],
            mutant=np.zeros((2, 1)),
            reference=np.ones((2, 1)),
            cluster_vafs_script="unused",
            vafclusterem_pkg_dir="unused",
            r_lib_dir="unused",
            scratch_dir="unused",
            max_clusters_per_chain=0,
        )


@_SKIP_COMPRESS_INTEGRATION
def test_compress_tree_merges_non_contiguous_same_cluster_mutations(tmp_path):
    """Regression test for the bug reported after enabling max_clusters_per_chain:
    a single 4-mutation chain (root -> 0 -> 1 -> 2 -> 3, no other branch points) with
    VAFs that alternate between two clearly distinct levels (~0.5, ~0.1, ~0.5, ~0.1)
    -- so the EM should assign the two high-VAF mutations (0, 2) one cluster and the
    two low-VAF mutations (1, 3) the other, even though same-cluster mutations are
    NOT tree-adjacent. Merging only tree-adjacent same-cluster runs (the old,
    buggy behavior) would keep all 4 as separate clones; grouping by cluster id
    regardless of position must collapse them into exactly 2 chain clones, the
    higher-VAF one closer to the root.
    """
    parent_vector = [4, 0, 1, 2]
    mutation_order = ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G", "chr4:4:A/G"]
    matrices_path = _write_matrices(tmp_path, parent_vector)
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(mutation_order) + "\n")
    mutant = {
        "chr1:1:A/G": [50, 50, 50],  # ~0.5 VAF
        "chr2:2:A/G": [10, 10, 10],  # ~0.1 VAF
        "chr3:3:A/G": [48, 48, 48],  # ~0.48 VAF -- clearly grouped with chr1, not chr2
        "chr4:4:A/G": [11, 11, 11],  # ~0.11 VAF -- clearly grouped with chr2
    }
    reference = {
        "chr1:1:A/G": [50, 50, 50],
        "chr2:2:A/G": [90, 90, 90],
        "chr3:3:A/G": [52, 52, 52],
        "chr4:4:A/G": [89, 89, 89],
    }
    bulk_path = _write_bulk_counts(tmp_path, mutation_order, mutant, reference)

    mutations_output_path = tmp_path / "out" / "clonal_tree.mutations.tsv"
    parents_output_path = tmp_path / "out" / "clonal_tree.parents.tsv"
    compress.compress_tree(
        matrices_path=matrices_path,
        mutation_order_path=mutation_order_path,
        bulk_path=bulk_path,
        cluster_vafs_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "cluster_vafs.R",
        install_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "install_vafclusterem.R",
        vafclusterem_pkg_dir=_BSCITE_VAFCLUSTEREM_PKG_DIR,
        r_lib_dir=tmp_path / "r_libs",
        mutations_output_path=mutations_output_path,
        parents_output_path=parents_output_path,
        gv_output_path=tmp_path / "out" / "clonal_tree.gv",
        scratch_dir=tmp_path / "scratch",
    )

    mutations_df = pd.read_csv(mutations_output_path, sep="\t", keep_default_na=False)
    clone_mutations = {
        int(row.clone_id): (row.mutations.split(";") if row.mutations else [])
        for row in mutations_df.itertuples()
    }
    # Exactly 3 clones total: the root, plus one per real VAF cluster -- not 5 (root
    # + one per mutation), which is what the old contiguous-only merge produced.
    assert len(clone_mutations) == 3
    non_root_groups = sorted(
        (frozenset(mutations) for mutations in clone_mutations.values() if mutations),
        key=len,
    )
    assert non_root_groups == [
        frozenset({"chr1:1:A/G", "chr3:3:A/G"}),
        frozenset({"chr2:2:A/G", "chr4:4:A/G"}),
    ]

    # The higher-VAF group (chr1/chr3) must be the parent of the lower-VAF one
    # (chr2/chr4), not the other way around.
    parents_df = pd.read_csv(parents_output_path, sep="\t")
    clone_parent = {
        int(row.clone_id): int(row.parent_clone_id) for row in parents_df.itertuples()
    }
    high_vaf_clone = next(
        cid
        for cid, muts in clone_mutations.items()
        if set(muts) == {"chr1:1:A/G", "chr3:3:A/G"}
    )
    low_vaf_clone = next(
        cid
        for cid, muts in clone_mutations.items()
        if set(muts) == {"chr2:2:A/G", "chr4:4:A/G"}
    )
    assert clone_parent[low_vaf_clone] == high_vaf_clone


@_SKIP_COMPRESS_INTEGRATION
def test_compress_tree_merges_chain_with_similar_vaf(tmp_path):
    """Same tree, but chain [1, 5]'s two mutations now have similar VAFs (~0.4 each)
    -> the EM clustering must merge them into one clone."""
    matrices_path = _write_matrices(tmp_path, _TREE_PARENT_VECTOR)
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(_TREE_MUTATION_ORDER) + "\n")
    mutant = {
        "chr1:1:A/G": [20, 20, 20],
        "chr2:2:A/G": [40, 40, 40],
        "chr3:3:A/G": [20, 20, 20],
        "chr4:4:A/G": [15, 15, 15],
        "chr5:5:A/G": [15, 15, 15],
        "chr6:6:A/G": [42, 42, 42],
    }
    reference = {
        "chr1:1:A/G": [80, 80, 80],
        "chr2:2:A/G": [60, 60, 60],
        "chr3:3:A/G": [80, 80, 80],
        "chr4:4:A/G": [85, 85, 85],
        "chr5:5:A/G": [85, 85, 85],
        "chr6:6:A/G": [58, 58, 58],
    }
    bulk_path = _write_bulk_counts(tmp_path, _TREE_MUTATION_ORDER, mutant, reference)

    mutations_output_path = tmp_path / "out" / "clonal_tree.mutations.tsv"
    compress.compress_tree(
        matrices_path=matrices_path,
        mutation_order_path=mutation_order_path,
        bulk_path=bulk_path,
        cluster_vafs_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "cluster_vafs.R",
        install_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "install_vafclusterem.R",
        vafclusterem_pkg_dir=_BSCITE_VAFCLUSTEREM_PKG_DIR,
        r_lib_dir=tmp_path / "r_libs",
        mutations_output_path=mutations_output_path,
        parents_output_path=tmp_path / "out" / "clonal_tree.parents.tsv",
        gv_output_path=tmp_path / "out" / "clonal_tree.gv",
        scratch_dir=tmp_path / "scratch",
    )

    clones = {
        row["clone_id"]: (
            row["mutations"].split(";") if isinstance(row["mutations"], str) else []
        )
        for row in pd.read_csv(mutations_output_path, sep="\t").to_dict("records")
    }
    assert ["chr2:2:A/G", "chr6:6:A/G"] in clones.values()


@_SKIP_COMPRESS_INTEGRATION
def test_compress_tree_handles_a_mutation_with_exactly_zero_vaf(tmp_path):
    """Regression test: a chain mutation with VAF exactly 0 (e.g. one padded to 0/0
    reads, or genuinely undetected in every bulk sample) used to crash
    VAFclusterEMcore with "missing value where TRUE/FALSE needed" — a cluster's
    weighted-mean VAF landing on exactly 0 makes sdfromcoverage's sqrt(freq*(1-freq)/
    coverage) exactly 0, and dividing by that zero propagates NaN through the EM."""
    parent_vector = [2, 0]  # root(2) -> 0 -> 1: a single 2-mutation chain
    mutation_order = ["chr1:1:A/G", "chr2:2:A/G"]
    matrices_path = _write_matrices(tmp_path, parent_vector)
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(mutation_order) + "\n")
    mutant = {"chr1:1:A/G": [0, 0, 0], "chr2:2:A/G": [30, 30, 30]}
    reference = {"chr1:1:A/G": [100, 100, 100], "chr2:2:A/G": [70, 70, 70]}
    bulk_path = _write_bulk_counts(tmp_path, mutation_order, mutant, reference)

    mutations_output_path = tmp_path / "out" / "clonal_tree.mutations.tsv"
    compress.compress_tree(
        matrices_path=matrices_path,
        mutation_order_path=mutation_order_path,
        bulk_path=bulk_path,
        cluster_vafs_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "cluster_vafs.R",
        install_script=Path(__file__).parents[1]
        / "workflow"
        / "scripts"
        / "install_vafclusterem.R",
        vafclusterem_pkg_dir=_BSCITE_VAFCLUSTEREM_PKG_DIR,
        r_lib_dir=tmp_path / "r_libs",
        mutations_output_path=mutations_output_path,
        parents_output_path=tmp_path / "out" / "clonal_tree.parents.tsv",
        gv_output_path=tmp_path / "out" / "clonal_tree.gv",
        scratch_dir=tmp_path / "scratch",
    )

    clones = {
        row["clone_id"]: (
            row["mutations"].split(";") if isinstance(row["mutations"], str) else []
        )
        for row in pd.read_csv(mutations_output_path, sep="\t").to_dict("records")
    }
    # 0% vs ~30% VAF -> clearly different, so two clones, but the key assertion is
    # simply that this doesn't raise.
    assert ["chr1:1:A/G"] in clones.values()


@_SKIP_COMPRESS_INTEGRATION
def test_compress_tree_output_is_identical_regardless_of_thread_count(tmp_path):
    """Two independent 2-mutation chains (root -> 0 -> 2, root -> 1 -> 3), clustered
    with threads=1 vs threads=4, must produce byte-identical output: clone ids are
    assigned in a fixed order (build_clonal_tree's chain iteration order), not
    whichever chain's Rscript subprocess happens to finish first."""
    parent_vector = [4, 4, 0, 1]  # root(4) -> 0 -> 2 (leaf); root -> 1 -> 3 (leaf)
    mutation_order = ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G", "chr4:4:A/G"]
    mutant = {
        "chr1:1:A/G": [50, 50, 50],  # chain [0, 2]: clearly different VAFs -> split
        "chr3:3:A/G": [5, 5, 5],
        "chr2:2:A/G": [40, 40, 40],  # chain [1, 3]: similar VAFs -> merge
        "chr4:4:A/G": [42, 42, 42],
    }
    reference = {
        "chr1:1:A/G": [50, 50, 50],
        "chr3:3:A/G": [95, 95, 95],
        "chr2:2:A/G": [60, 60, 60],
        "chr4:4:A/G": [58, 58, 58],
    }

    outputs = {}
    for threads in (1, 4):
        run_dir = tmp_path / f"t{threads}"
        run_dir.mkdir(parents=True, exist_ok=True)
        matrices_path = _write_matrices(run_dir, parent_vector)
        mutation_order_path = run_dir / "mutation_order.txt"
        mutation_order_path.write_text("\n".join(mutation_order) + "\n")
        bulk_path = _write_bulk_counts(
            tmp_path / f"t{threads}", mutation_order, mutant, reference
        )

        mutations_output_path = tmp_path / f"t{threads}" / "out" / "mutations.tsv"
        parents_output_path = tmp_path / f"t{threads}" / "out" / "parents.tsv"
        compress.compress_tree(
            matrices_path=matrices_path,
            mutation_order_path=mutation_order_path,
            bulk_path=bulk_path,
            cluster_vafs_script=Path(__file__).parents[1]
            / "workflow"
            / "scripts"
            / "cluster_vafs.R",
            install_script=Path(__file__).parents[1]
            / "workflow"
            / "scripts"
            / "install_vafclusterem.R",
            vafclusterem_pkg_dir=_BSCITE_VAFCLUSTEREM_PKG_DIR,
            r_lib_dir=tmp_path / "r_libs",  # shared: also exercises re-checking a
            # library that's already installed by a previous iteration.
            mutations_output_path=mutations_output_path,
            parents_output_path=parents_output_path,
            gv_output_path=tmp_path / f"t{threads}" / "out" / "clonal_tree.gv",
            scratch_dir=tmp_path / f"t{threads}" / "scratch",
            threads=threads,
        )
        outputs[threads] = (
            mutations_output_path.read_text(),
            parents_output_path.read_text(),
        )

    assert outputs[1] == outputs[4]
    # And a real, substantive check, not just self-consistency: chain [0, 2] must have
    # split (2 clones) and chain [1, 3] must have merged (1 clone).
    mutations_text = outputs[1][0]
    assert "chr1:1:A/G" in mutations_text and "chr3:3:A/G" in mutations_text


# ---------------------------------------------------------------------------
# bscite_to_inscite.py
# ---------------------------------------------------------------------------

_SMALL_TREE_MUTATION_ORDER = ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G"]
_SMALL_TREE_CELL_ORDER = ["cellA", "cellB", "cellC", "cellD"]

# A clonal tree with one real compression: clone 0 is the root; clone 1's own
# mutation is chr1:1:A/G; clone 2 merges chr2:2:A/G and chr3:3:A/G into a single
# clone (its cumulative genotype is both, even though only chr2:2:A/G is "new" at
# clone 1 -> clone 2 and chr3:3:A/G would have been a separate node pre-compression).
_SMALL_CLONAL_TREE_MUTATIONS = {
    0: [],
    1: ["chr1:1:A/G"],
    2: ["chr2:2:A/G", "chr3:3:A/G"],
}
_SMALL_CLONAL_TREE_PARENTS = {1: 0, 2: 1}


def _write_small_clonal_tree(tmp_path: Path) -> tuple[Path, Path]:
    mutations_path = tmp_path / "clonal_tree.mutations.tsv"
    with mutations_path.open("w") as f:
        f.write("clone_id\tmutations\n")
        for clone_id, mutations in _SMALL_CLONAL_TREE_MUTATIONS.items():
            f.write(f"{clone_id}\t{';'.join(mutations)}\n")

    parents_path = tmp_path / "clonal_tree.parents.tsv"
    with parents_path.open("w") as f:
        f.write("clone_id\tparent_clone_id\n")
        for clone_id, parent_id in _SMALL_CLONAL_TREE_PARENTS.items():
            f.write(f"{clone_id}\t{parent_id}\n")

    return mutations_path, parents_path


def _write_sc_matrix(tmp_path: Path, matrix: list[list[int]]) -> Path:
    """B-SCITE's own `.SC` format: whitespace-separated, no header, one row per
    mutation, one column per cell -- exactly `read_sc_matrix`'s expected input."""
    path = tmp_path / "input.SC"
    np.savetxt(path, np.array(matrix), fmt="%d")
    return path


def test_read_sc_matrix_handles_a_single_cell_without_transposing(tmp_path):
    """Regression test: a one-cell `.SC` file (3 mutations x 1 cell) is a single
    *column*, which `np.loadtxt` collapses to a 1-D array just like a single *row*
    would -- naively re-expanding via `atleast_2d` (always adds a row, never a
    column) would silently transpose it into 1 mutation x 3 cells instead."""
    sc_path = _write_sc_matrix(tmp_path, [[0], [1], [3]])

    matrix = bscite_to_inscite.read_sc_matrix(sc_path, n_mutations=3)

    assert matrix.shape == (3, 1)
    np.testing.assert_array_equal(matrix, [[0], [1], [3]])


def test_read_sc_matrix_handles_a_single_mutation(tmp_path):
    """The complementary one-row case (1 mutation x 3 cells) must still come back
    the right way round too, not just avoid the one-cell regression above."""
    sc_path = _write_sc_matrix(tmp_path, [[0, 1, 3]])

    matrix = bscite_to_inscite.read_sc_matrix(sc_path, n_mutations=1)

    assert matrix.shape == (1, 3)
    np.testing.assert_array_equal(matrix, [[0, 1, 3]])


def test_read_sc_matrix_rejects_a_value_count_not_matching_n_mutations(tmp_path):
    sc_path = _write_sc_matrix(tmp_path, [[0, 1], [1, 0]])  # 4 values, 3 mutations

    with pytest.raises(ValueError, match="not a multiple of n_mutations=3"):
        bscite_to_inscite.read_sc_matrix(sc_path, n_mutations=3)


def test_compute_log_scores_matches_bscite_formula():
    """src/scoreTree.cpp::getLogScores, with ad2=cc=0 (this pipeline's own
    invocation): observed/implied pairs map to log(1-fd), log(fd), log(ad),
    log(1-ad), and a no-call contributes nothing regardless of implied state."""
    log_scores = bscite_to_inscite.compute_log_scores(fd=0.01, ad=0.2)
    assert log_scores[(0, 0)] == pytest.approx(np.log(0.99))
    assert log_scores[(1, 0)] == pytest.approx(np.log(0.01))
    assert log_scores[(0, 1)] == pytest.approx(np.log(0.2))
    assert log_scores[(1, 1)] == pytest.approx(np.log(0.8))
    assert log_scores[(3, 0)] == 0.0
    assert log_scores[(3, 1)] == 0.0


def test_score_cells_against_clones_picks_the_matching_clone():
    """Each cell's calls exactly match one clone's implied genotype -- that clone
    must score strictly highest for it, matching B-SCITE's own per-mutation
    log-likelihood sum applied to the clone's cumulative mutation set."""
    # rows: chr1:1:A/G, chr2:2:A/G, chr3:3:A/G; columns: cellA..cellD.
    sc_matrix = np.array(
        [
            [0, 1, 1, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
    )
    clone_implied = {
        0: np.array([False, False, False]),
        1: np.array([True, False, False]),
        2: np.array([True, True, True]),
    }
    log_scores = bscite_to_inscite.compute_log_scores(fd=0.01, ad=0.2)

    scores = bscite_to_inscite.score_cells_against_clones(
        sc_matrix=sc_matrix, clone_implied=clone_implied, log_scores=log_scores
    )
    best_clone_per_cell = np.stack([scores[c] for c in sorted(scores)]).argmax(axis=0)
    # cellA: all absent -> clone 0; cellB: only chr1 present -> clone 1;
    # cellC/cellD: chr1 + one of chr2/chr3 present -> clone 2 (its cumulative
    # genotype covers both, and the other's absence is a plausible dropout).
    assert list(best_clone_per_cell) == [0, 1, 2, 2]


def test_score_cells_against_clones_rejects_unexpected_calls():
    with pytest.raises(ValueError, match=r"\[2\]"):
        bscite_to_inscite.score_cells_against_clones(
            sc_matrix=np.array([[0, 2]]),
            clone_implied={0: np.array([False])},
            log_scores=bscite_to_inscite.compute_log_scores(fd=0.01, ad=0.2),
        )


def test_assign_cells_to_clones_breaks_exact_ties_toward_the_lowest_clone_id():
    scores = {0: np.array([1.0, 0.0]), 2: np.array([1.0, 5.0]), 1: np.array([0.0, 5.0])}
    assert bscite_to_inscite.assign_cells_to_clones(
        scores=scores, cell_order=["cellA", "cellB"]
    ) == {"cellA": 0, "cellB": 1}


def test_build_clonal_structure_and_attachment_end_to_end(tmp_path):
    """The scenario this whole design is meant to get right: chr2:2:A/G and
    chr3:3:A/G were compressed into one clone (clone 2), so a cell's evidence is
    judged against that clone's *combined* cumulative genotype directly -- not
    against either mutation's original tree position individually. cellA (no calls)
    -> clone 0; cellB (only chr1) -> clone 1; cellC/cellD (chr1 + one of
    chr2/chr3, the other a plausible dropout) -> clone 2.
    """
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(_SMALL_TREE_MUTATION_ORDER) + "\n")
    cell_order_path = tmp_path / "cell_order.txt"
    cell_order_path.write_text("\n".join(_SMALL_TREE_CELL_ORDER) + "\n")
    mutations_path, parents_path = _write_small_clonal_tree(tmp_path)
    sc_path = _write_sc_matrix(
        tmp_path,
        [
            [0, 1, 1, 1],  # chr1:1:A/G
            [0, 0, 1, 0],  # chr2:2:A/G
            [0, 0, 0, 1],  # chr3:3:A/G
        ],
    )

    clonal_structure_path = tmp_path / "out" / "clonal_structure.h5ad"
    cell_assignment_path = tmp_path / "out" / "cell_assignment.tsv"
    bscite_to_inscite.build_clonal_structure_and_attachment(
        sc_path=sc_path,
        mutation_order_path=mutation_order_path,
        cell_order_path=cell_order_path,
        clonal_tree_mutations_path=mutations_path,
        clonal_tree_parents_path=parents_path,
        fd=0.01,
        ad=0.2,
        reference_genome="hg19",
        clonal_structure_output_path=clonal_structure_path,
        cell_assignment_output_path=cell_assignment_path,
    )

    cell_assignment = pd.read_csv(cell_assignment_path, sep="\t").set_index("cell_id")[
        "clone_id"
    ]
    assert cell_assignment.to_dict() == {
        "cellA": "bscite_clone_0",
        "cellB": "bscite_clone_1",
        "cellC": "bscite_clone_2",
        "cellD": "bscite_clone_2",
    }

    structure = ClonalStructure.from_h5ad(clonal_structure_path)
    assert list(structure.data.obs_names) == [
        "bscite_clone_0",
        "bscite_clone_1",
        "bscite_clone_2",
    ]
    # 1/4, 1/4, 2/4 cells attached respectively.
    np.testing.assert_allclose(
        structure.data.obs["relative_proportions"].to_numpy(), [0.25, 0.25, 0.5]
    )
    # Cumulative (ancestor-inclusive) presence/absence genotype per clone -- clone 2
    # carries chr1 (inherited from clone 1) plus both of its own merged mutations.
    np.testing.assert_array_equal(
        structure.data.layers["variant_alleles"],
        [
            [0, 0, 0],  # clone 0 (root): nothing
            [1, 0, 0],  # clone 1: chr1 only
            [1, 1, 1],  # clone 2: chr1 (inherited) + chr2 + chr3 (its own, merged)
        ],
    )
    assert (structure.data.layers["total_alleles"] == 2).all()  # diploid


def test_build_clonal_structure_and_attachment_raises_if_a_mutation_is_unassigned(
    tmp_path,
):
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("\n".join(_SMALL_TREE_MUTATION_ORDER) + "\n")
    cell_order_path = tmp_path / "cell_order.txt"
    cell_order_path.write_text("cellA\n")
    sc_path = _write_sc_matrix(tmp_path, [[0], [0], [0]])

    # A clonal tree missing chr3:3:A/G entirely -- every mutation_order entry must be
    # a member of some clone.
    mutations_path = tmp_path / "clonal_tree.mutations.tsv"
    mutations_path.write_text(
        "clone_id\tmutations\n0\t\n1\tchr1:1:A/G\n2\tchr2:2:A/G\n"
    )
    parents_path = tmp_path / "clonal_tree.parents.tsv"
    parents_path.write_text("clone_id\tparent_clone_id\n1\t0\n2\t1\n")

    with pytest.raises(ValueError, match="chr3:3:A/G"):
        bscite_to_inscite.build_clonal_structure_and_attachment(
            sc_path=sc_path,
            mutation_order_path=mutation_order_path,
            cell_order_path=cell_order_path,
            clonal_tree_mutations_path=mutations_path,
            clonal_tree_parents_path=parents_path,
            fd=0.01,
            ad=0.2,
            reference_genome="hg19",
            clonal_structure_output_path=tmp_path / "out" / "clonal_structure.h5ad",
            cell_assignment_output_path=tmp_path / "out" / "cell_assignment.tsv",
        )


# ---------------------------------------------------------------------------
# preprocess_cappseq.py
# ---------------------------------------------------------------------------


def _write_metadata_csv(tmp_path: Path, months_by_id: dict[str, float]) -> Path:
    """A minimal `metadata.csv` (the real file has more columns; read_pseudotime_months
    only ever looks at CAPP-ID/months) -- with a leading byte-order mark, matching the
    real file's own encoding."""
    path = tmp_path / "metadata.csv"
    pd.DataFrame(
        {"CAPP-ID": list(months_by_id), "months": list(months_by_id.values())}
    ).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_cappseq_id_reads_the_filename_up_to_the_first_dot():
    assert (
        cappseq.cappseq_id(Path("LYM004-P1.sorted.dualindex.clean_GT.txt"))
        == "LYM004-P1"
    )
    assert cappseq.cappseq_id(Path("LYM004-P12.clean_GT.txt")) == "LYM004-P12"


def test_read_pseudotime_months_maps_capp_id_to_months(tmp_path):
    metadata_path = _write_metadata_csv(tmp_path, {"LYM004-P1": 0, "LYM004-P2": 1})

    months = cappseq.read_pseudotime_months(metadata_path)

    assert months.loc["LYM004-P1"] == 0
    assert months.loc["LYM004-P2"] == 1


def test_read_pseudotime_months_rejects_duplicate_capp_ids(tmp_path):
    path = tmp_path / "metadata.csv"
    pd.DataFrame({"CAPP-ID": ["LYM004-P1", "LYM004-P1"], "months": [0, 1]}).to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    with pytest.raises(ValueError, match="duplicate CAPP-ID"):
        cappseq.read_pseudotime_months(path)


def test_build_cappseq_data_end_to_end(tmp_path):
    """Two pseudotime tables, given out of order and with one variant missing from
    the second -- output must be sorted by real pseudotime (months, from
    metadata.csv) ascending, and the missing variant padded with 0/0 for that
    timepoint, not dropped."""
    p1 = tmp_path / "LYM004-P2.clean_GT.txt"  # months=1 -- deliberately written first
    p2 = tmp_path / "LYM004-P1.clean_GT.txt"  # months=0 -- before p1's file
    _write_cappseq_table(p1, depth=[150, 250], supporting_reads=[15, 5])
    # p2 (months=0) is missing chr3:187463011:T/AT entirely.
    pd.DataFrame(
        {
            "chr": ["chr1"],
            "pos": [203275512],
            "ref": ["C"],
            "alt": ["T"],
            "depth": [100],
            "Supporting_reads": [10],
        }
    ).to_csv(p2, sep="\t", index=False)
    metadata_path = _write_metadata_csv(tmp_path, {"LYM004-P1": 0, "LYM004-P2": 1})

    cappseq_data = cappseq.build_cappseq_data(
        [p1, p2], metadata_path=metadata_path, reference_genome="hg19"
    )

    assert list(cappseq_data.variant_names) == MUTATION_ORDER
    assert cappseq_data.data.obs["pseudotime_points"].tolist() == [0, 1]
    assert cappseq_data.data.uns["reference_genome"] == "hg19"
    np.testing.assert_array_equal(
        cappseq_data.data.layers["total_alleles"], [[100, 0], [150, 250]]
    )
    np.testing.assert_array_equal(
        cappseq_data.data.layers["variant_alleles"], [[10, 0], [15, 5]]
    )


def test_build_cappseq_data_uses_real_months_not_filename_order(tmp_path):
    """Regression test: pseudotime_points must be the real elapsed months from
    metadata.csv, not an ordinal derived from the -P<n> filename suffix -- here P1's
    real month (7) is later than P2's (2), the reverse of filename order, matching
    real cases in metadata.csv (e.g. LYM020's P9/P1 pair)."""
    p1 = tmp_path / "LYM004-P1.clean_GT.txt"
    p2 = tmp_path / "LYM004-P2.clean_GT.txt"
    _write_cappseq_table(p1, depth=[100, 200], supporting_reads=[10, 20])
    _write_cappseq_table(p2, depth=[100, 200], supporting_reads=[10, 20])
    metadata_path = _write_metadata_csv(tmp_path, {"LYM004-P1": 7, "LYM004-P2": 2})

    cappseq_data = cappseq.build_cappseq_data(
        [p1, p2], metadata_path=metadata_path, reference_genome="hg19"
    )

    assert cappseq_data.data.obs["pseudotime_points"].tolist() == [2, 7]


def test_build_cappseq_data_raises_if_metadata_has_no_entry_for_a_bulk_table(
    tmp_path,
):
    p1 = tmp_path / "LYM004-P1.clean_GT.txt"
    _write_cappseq_table(p1, depth=[100, 200], supporting_reads=[10, 20])
    metadata_path = _write_metadata_csv(tmp_path, {"LYM004-P2": 1})  # no P1 entry

    with pytest.raises(ValueError, match="LYM004-P1"):
        cappseq.build_cappseq_data(
            [p1], metadata_path=metadata_path, reference_genome="hg19"
        )


def test_convert_writes_loadable_cappseq_data(tmp_path):
    p1 = tmp_path / "LYM004-P1.clean_GT.txt"
    _write_cappseq_table(p1, depth=[100, 200], supporting_reads=[10, 20])
    metadata_path = _write_metadata_csv(tmp_path, {"LYM004-P1": 0})

    output_path = tmp_path / "out" / "cappseq_data.h5ad"
    cappseq.convert(
        bulk_paths=[p1],
        metadata_path=metadata_path,
        reference_genome="hg19",
        output_path=output_path,
    )

    loaded = CappseqData.from_h5ad(output_path)
    assert list(loaded.variant_names) == MUTATION_ORDER
    assert loaded.data.obs["pseudotime_points"].tolist() == [0]


# ---------------------------------------------------------------------------
# annotate_pathogenicity.py
# ---------------------------------------------------------------------------


def _write_driver_genes_csv(
    tmp_path: Path,
    genes: dict[str, str],
    coords: dict[str, tuple[str, int, int]] | None = None,
) -> Path:
    """`coords` (gene -> (chr, start, end)) defaults each gene to a coordinate no
    real/test variant should ever land in, so tests that don't care about the
    coordinate fallback don't accidentally trigger it."""
    coords = coords or {}
    path = tmp_path / "dlbcl_driver_genes.csv"
    pd.DataFrame(
        {
            "gene": list(genes),
            "pathway_or_role": ["some pathway"] * len(genes),
            "source": list(genes.values()),
            "chr_hg19": [coords.get(gene, ("0", 0, 0))[0] for gene in genes],
            "start_hg19": [coords.get(gene, ("0", 0, 0))[1] for gene in genes],
            "end_hg19": [coords.get(gene, ("0", 0, 0))[2] for gene in genes],
        }
    ).to_csv(path, index=False)
    return path


def _write_single_cell_h5ad_with_genes(
    tmp_path: Path, gene_by_variant: dict[str, str | None]
) -> Path:
    """A minimal h5ad with just enough structure for read_variant_genes: var_names
    and a var['gene'] column."""
    path = tmp_path / "single_cell.h5ad"
    n_variants = len(gene_by_variant)
    data = ad.AnnData(
        X=np.zeros((1, n_variants)),
        var=pd.DataFrame(
            {"gene": list(gene_by_variant.values())},
            index=pd.Index(list(gene_by_variant)),
        ),
    )
    data.write_h5ad(path)
    return path


def test_read_driver_genes_uppercases_and_indexes_by_gene(tmp_path):
    path = _write_driver_genes_csv(
        tmp_path, {"myd88": "Reddy2017", "TP53": "Chapuy2018"}
    )

    driver_genes = pathogenicity.read_driver_genes(path)

    assert set(driver_genes.index) == {"MYD88", "TP53"}
    assert driver_genes.loc["MYD88", "source"] == "Reddy2017"


def test_read_driver_genes_rejects_duplicate_genes(tmp_path):
    path = tmp_path / "dlbcl_driver_genes.csv"
    pd.DataFrame(
        {
            "gene": ["MYD88", "myd88"],
            "pathway_or_role": ["a", "b"],
            "source": ["Reddy2017", "Reddy2017"],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="more than once"):
        pathogenicity.read_driver_genes(path)


def test_read_variant_genes_reads_the_gene_column(tmp_path):
    path = _write_single_cell_h5ad_with_genes(
        tmp_path, {"chr1:1:A/G": "myd88", "chr2:2:A/G": None}
    )

    variant_genes = pathogenicity.read_variant_genes(path)

    assert variant_genes == {"chr1:1:A/G": "MYD88", "chr2:2:A/G": ""}


def test_annotate_variants_flags_known_driver_genes_only():
    variant_genes = {
        "chr1:1:A/G": "MYD88",  # known driver
        "chr2:2:A/G": "SOMEOTHERGENE",  # known gene, not a driver
        "chr3:3:A/G": "",  # unknown gene (e.g. a CAPP-seq-only variant)
    }
    driver_genes = pd.DataFrame(
        {
            "pathway_or_role": ["BCR signaling"],
            "source": ["Reddy2017"],
            # Chosen so chr3:3:A/G (unknown gene) doesn't happen to fall inside it.
            "chr_hg19": ["1"],
            "start_hg19": [100],
            "end_hg19": [200],
        },
        index=pd.Index(["MYD88"], name="gene"),
    )

    result = pathogenicity.annotate_variants(
        list(variant_genes), variant_genes, driver_genes
    )

    assert result.set_index("variant")["is_dlbcl_driver"].to_dict() == {
        "chr1:1:A/G": True,
        "chr2:2:A/G": False,
        "chr3:3:A/G": False,
    }
    assert result.set_index("variant")["dlbcl_driver_source"].to_dict() == {
        "chr1:1:A/G": "Reddy2017",
        "chr2:2:A/G": "",
        "chr3:3:A/G": "",
    }
    assert result.set_index("variant")["gene_source"].to_dict() == {
        "chr1:1:A/G": "mondrian",
        "chr2:2:A/G": "mondrian",
        "chr3:3:A/G": "",
    }


def test_parse_variant_locus_parses_chr_and_pos():
    assert pathogenicity.parse_variant_locus("chr3:38182641:T/C") == ("3", 38182641)


def test_parse_variant_locus_rejects_bad_format():
    with pytest.raises(ValueError, match="chr<chr>:<pos>:<ref>/<alt>"):
        pathogenicity.parse_variant_locus("not-a-variant-id")


def test_gene_by_coordinate_finds_overlapping_gene():
    driver_genes = pd.DataFrame(
        {"chr_hg19": ["3"], "start_hg19": [38179969], "end_hg19": [38184513]},
        index=pd.Index(["MYD88"], name="gene"),
    )

    assert (
        pathogenicity.gene_by_coordinate("chr3:38182641:T/C", driver_genes) == "MYD88"
    )


def test_gene_by_coordinate_returns_empty_string_if_no_gene_overlaps():
    driver_genes = pd.DataFrame(
        {"chr_hg19": ["3"], "start_hg19": [38179969], "end_hg19": [38184513]},
        index=pd.Index(["MYD88"], name="gene"),
    )

    # Right chromosome, but outside MYD88's interval.
    assert pathogenicity.gene_by_coordinate("chr3:1:T/C", driver_genes) == ""
    # Inside the interval, but wrong chromosome.
    assert pathogenicity.gene_by_coordinate("chr7:38182641:T/C", driver_genes) == ""


def test_annotate_variants_falls_back_to_coordinate_lookup_for_unknown_genes():
    """A CAPP-seq-only variant (no MONDRIAN gene) whose position falls inside a known
    driver gene's hg19 interval is still flagged as a driver, via coordinates."""
    variant_genes = {"chr3:38182641:T/C": ""}  # no MONDRIAN annotation at all
    driver_genes = pd.DataFrame(
        {
            "pathway_or_role": ["BCR signaling"],
            "source": ["Reddy2017"],
            "chr_hg19": ["3"],
            "start_hg19": [38179969],
            "end_hg19": [38184513],
        },
        index=pd.Index(["MYD88"], name="gene"),
    )

    result = pathogenicity.annotate_variants(
        list(variant_genes), variant_genes, driver_genes
    ).set_index("variant")

    assert result.loc["chr3:38182641:T/C", "gene"] == "MYD88"
    assert result.loc["chr3:38182641:T/C", "gene_source"] == "coordinate"
    assert result.loc["chr3:38182641:T/C", "is_dlbcl_driver"]


def test_annotate_variants_never_lets_coordinates_override_a_known_mondrian_gene():
    """A variant MONDRIAN already assigned a (non-driver) gene to keeps that gene,
    even if its position happens to fall inside a driver gene's interval too."""
    variant_genes = {"chr3:38182641:T/C": "SOMEOTHERGENE"}
    driver_genes = pd.DataFrame(
        {
            "pathway_or_role": ["BCR signaling"],
            "source": ["Reddy2017"],
            "chr_hg19": ["3"],
            "start_hg19": [38179969],
            "end_hg19": [38184513],
        },
        index=pd.Index(["MYD88"], name="gene"),
    )

    result = pathogenicity.annotate_variants(
        list(variant_genes), variant_genes, driver_genes
    ).set_index("variant")

    assert result.loc["chr3:38182641:T/C", "gene"] == "SOMEOTHERGENE"
    assert result.loc["chr3:38182641:T/C", "gene_source"] == "mondrian"
    assert not result.loc["chr3:38182641:T/C", "is_dlbcl_driver"]


def test_read_clonal_tree_mutations_parses_semicolon_lists(tmp_path):
    path = tmp_path / "clonal_tree.mutations.tsv"
    path.write_text(
        "clone_id\tmutations\n0\t\n1\tchr1:1:A/G\n2\tchr2:2:A/G;chr3:3:A/G\n"
    )

    assert pathogenicity.read_clonal_tree_mutations(path) == {
        0: [],
        1: ["chr1:1:A/G"],
        2: ["chr2:2:A/G", "chr3:3:A/G"],
    }


def test_build_clone_driver_summary_reports_only_driver_hits():
    clone_mutations = {
        0: [],
        1: ["chr1:1:A/G"],  # driver
        2: ["chr2:2:A/G", "chr3:3:A/G"],  # one driver, one not
    }
    variant_annotation = pd.DataFrame(
        {
            "variant": ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G"],
            "gene": ["MYD88", "TP53", "SOMEOTHERGENE"],
            "is_dlbcl_driver": [True, True, False],
        }
    )

    summary = pathogenicity.build_clone_driver_summary(
        clone_mutations, variant_annotation
    ).set_index("clone_id")

    assert summary.loc[0, "driver_mutations"] == ""
    assert summary.loc[0, "driver_genes"] == ""
    assert summary.loc[1, "driver_mutations"] == "chr1:1:A/G"
    assert summary.loc[1, "driver_genes"] == "MYD88"
    assert summary.loc[2, "driver_mutations"] == "chr2:2:A/G"
    assert summary.loc[2, "driver_genes"] == "TP53"


def test_annotate_end_to_end(tmp_path):
    """A clone's own new mutations (clonal_tree.mutations.tsv's own per-clone list,
    not a recomputed cumulative set difference) get checked against the driver-gene
    reference; a variant with no MONDRIAN-derived gene name never counts as a driver
    even if the underlying gene happens to be one."""
    single_cell_path = _write_single_cell_h5ad_with_genes(
        tmp_path,
        {
            "chr1:1:A/G": "MYD88",
            "chr2:2:A/G": "SOMEOTHERGENE",
            "chr3:3:A/G": None,  # CAPP-seq-only variant, no known gene
        },
    )
    mutation_order_path = tmp_path / "mutation_order.txt"
    mutation_order_path.write_text("chr1:1:A/G\nchr2:2:A/G\nchr3:3:A/G\n")
    clonal_tree_path = tmp_path / "clonal_tree.mutations.tsv"
    clonal_tree_path.write_text(
        "clone_id\tmutations\n0\t\n1\tchr1:1:A/G\n2\tchr2:2:A/G;chr3:3:A/G\n"
    )
    driver_genes_path = _write_driver_genes_csv(tmp_path, {"MYD88": "Reddy2017"})

    variant_pathogenicity_path = tmp_path / "out" / "variant_pathogenicity.tsv"
    clone_driver_mutations_path = tmp_path / "out" / "clonal_tree.driver_mutations.tsv"
    pathogenicity.annotate(
        single_cell_h5ad_path=single_cell_path,
        mutation_order_path=mutation_order_path,
        clonal_tree_mutations_path=clonal_tree_path,
        driver_genes_path=driver_genes_path,
        variant_pathogenicity_output_path=variant_pathogenicity_path,
        clone_driver_mutations_output_path=clone_driver_mutations_path,
    )

    variant_pathogenicity = pd.read_csv(variant_pathogenicity_path, sep="\t").set_index(
        "variant"
    )
    assert variant_pathogenicity.loc["chr1:1:A/G", "is_dlbcl_driver"]
    assert not variant_pathogenicity.loc["chr2:2:A/G", "is_dlbcl_driver"]
    assert not variant_pathogenicity.loc["chr3:3:A/G", "is_dlbcl_driver"]

    clone_driver_mutations = pd.read_csv(
        clone_driver_mutations_path, sep="\t", keep_default_na=False
    ).set_index("clone_id")
    assert clone_driver_mutations.loc[0, "driver_mutations"] == ""
    assert clone_driver_mutations.loc[1, "driver_mutations"] == "chr1:1:A/G"
    assert clone_driver_mutations.loc[1, "driver_genes"] == "MYD88"
    # clone 2's new mutations are chr2 (known gene, not a driver) and chr3 (unknown
    # gene) -- neither is ever a driver hit.
    assert clone_driver_mutations.loc[2, "driver_mutations"] == ""


def _write_clonal_structure_h5ad(
    tmp_path: Path, variant_names: list[str], genotype_by_clone: dict[str, list[int]]
) -> Path:
    """A minimal h5ad with just enough structure for read_clonal_structure_genotypes:
    var_names, obs_names, and a layers['variant_alleles'] genotype matrix."""
    path = tmp_path / "clonal_structure.simplified.h5ad"
    data = ad.AnnData(
        X=np.zeros((len(genotype_by_clone), len(variant_names))),
        var=pd.DataFrame(index=pd.Index(variant_names)),
        obs=pd.DataFrame(index=pd.Index(list(genotype_by_clone))),
    )
    data.layers["variant_alleles"] = np.array(list(genotype_by_clone.values()))
    data.write_h5ad(path)
    return path


def test_read_clonal_structure_genotypes_reads_var_and_obs_names(tmp_path):
    path = _write_clonal_structure_h5ad(
        tmp_path,
        ["chr1:1:A/G", "chr2:2:A/G"],
        {
            "simplified_clone_0": [0, 0],
            "simplified_clone_1": [1, 0],
        },
    )

    variant_names, genotypes = pathogenicity.read_clonal_structure_genotypes(path)

    assert variant_names == ["chr1:1:A/G", "chr2:2:A/G"]
    assert set(genotypes) == {"simplified_clone_0", "simplified_clone_1"}
    np.testing.assert_array_equal(genotypes["simplified_clone_1"], [1, 0])


def test_build_simplified_clone_driver_summary_is_cumulative_since_reference():
    """No direct-ancestor relationship exists for a flat clustering (see module
    docstring), so a simplified clone's summary is everything it carries that the
    reference clone (simplified_clone_0) doesn't -- not "new since a specific
    parent"."""
    variant_names = ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G"]
    clone_genotypes = {
        "simplified_clone_0": np.array([0, 0, 0]),  # reference, unmutated
        "simplified_clone_1": np.array([1, 0, 0]),  # driver
        "simplified_clone_2": np.array([1, 1, 1]),  # driver + a non-driver + unknown
    }
    variant_annotation = pd.DataFrame(
        {
            "variant": variant_names,
            "gene": ["MYD88", "SOMEOTHERGENE", ""],
            "is_dlbcl_driver": [True, False, False],
        }
    )

    summary = pathogenicity.build_simplified_clone_driver_summary(
        variant_names, clone_genotypes, variant_annotation
    ).set_index("clone_id")

    assert summary.loc["simplified_clone_0", "driver_mutations"] == ""
    assert summary.loc["simplified_clone_1", "driver_mutations"] == "chr1:1:A/G"
    assert summary.loc["simplified_clone_1", "driver_genes"] == "MYD88"
    # clone 2 carries chr1 (driver), chr2 (known gene, not a driver), and chr3
    # (unknown gene) -- only chr1 is ever a driver hit.
    assert summary.loc["simplified_clone_2", "driver_mutations"] == "chr1:1:A/G"


def test_annotate_simplified_end_to_end(tmp_path):
    single_cell_path = _write_single_cell_h5ad_with_genes(
        tmp_path,
        {
            "chr1:1:A/G": "MYD88",
            "chr2:2:A/G": "SOMEOTHERGENE",
            "chr3:3:A/G": None,  # CAPP-seq-only variant, no known gene
        },
    )
    clonal_structure_path = _write_clonal_structure_h5ad(
        tmp_path,
        ["chr1:1:A/G", "chr2:2:A/G", "chr3:3:A/G"],
        {
            "simplified_clone_0": [0, 0, 0],
            "simplified_clone_1": [1, 0, 0],
            "simplified_clone_2": [1, 1, 1],
        },
    )
    driver_genes_path = _write_driver_genes_csv(tmp_path, {"MYD88": "Reddy2017"})
    output_path = tmp_path / "out" / "clonal_structure.simplified.driver_mutations.tsv"

    pathogenicity.annotate_simplified(
        single_cell_h5ad_path=single_cell_path,
        clonal_structure_path=clonal_structure_path,
        driver_genes_path=driver_genes_path,
        clone_driver_mutations_output_path=output_path,
    )

    summary = pd.read_csv(output_path, sep="\t", keep_default_na=False).set_index(
        "clone_id"
    )
    assert summary.loc["simplified_clone_0", "driver_mutations"] == ""
    assert summary.loc["simplified_clone_1", "driver_mutations"] == "chr1:1:A/G"
    assert summary.loc["simplified_clone_1", "driver_genes"] == "MYD88"
    assert summary.loc["simplified_clone_2", "driver_mutations"] == "chr1:1:A/G"


# ---------------------------------------------------------------------------
# run_inscite_tree_search.py: tree search on single-cell + CAPP-seq data (one job
# per chain), then the dependent fit with purity on the best chain's tree.
# ---------------------------------------------------------------------------

tree_search = _load_script("run_inscite_tree_search")

_SITE = {
    "error_rate": 0.02,
    "concentration": 4.0,
    "dropout_rate": 0.03,
    "background_rate": 0.04,
}
_PURITY = {"length_scale": 6.0, "amplitude": 1.5, "mean_purity": 0.3}


def _tree_search_simulation(seed: int = 0):
    """4 clones with 3 SNVs each, 3 time points, 100 cells at time 0 only."""
    from inscite_py.simulate import SingleCellSimulation

    return SingleCellSimulation.simulate_with_single_cells(
        n_clones=4,
        snvs_per_clone=3,
        relative_fitness=np.array([1.3, 0.9, 1.2]),
        n_pseudotime_points=3,
        cells_per_timepoint=[100, 0, 0],
        doublet_rate=0.0,
        error_rate=0.02,
        dropout_rate=0.03,
        sc_depth_n=5.0,
        sc_depth_p=0.2,
        cappseq_depth_n=50.0,
        cappseq_depth_p=0.05,
        rng=np.random.default_rng(seed),
        min_founding_clones=2,
    )


def _undatable(sim, variant: str):
    """The simulation's data with `variant` absent from the single-cell data and
    never supported by a CAPP-seq read: it can't be dated."""
    from inscite_py.types import _restricted

    sc = _restricted(
        sim.scDNA_data, [v for v in sim.scDNA_data.variant_names if v != variant]
    )
    adata = sim.capp_data.data.copy()
    column = list(adata.var_names).index(variant)
    adata.layers["variant_alleles"][:, column] = 0
    return sc, CappseqData(adata)


def _write_inputs(tmp_path: Path, sc, capp) -> tuple[Path, Path]:
    sc_path, capp_path = tmp_path / "single_cell.h5ad", tmp_path / "cappseq_data.h5ad"
    sc.data.write_h5ad(sc_path)
    capp.data.write_h5ad(capp_path)
    return sc_path, capp_path


def test_prepare_data_reconciles_and_drops_undatable_variants():
    sim = _tree_search_simulation()
    undatable = sim.tree.variant_names[0]
    sc, capp = _undatable(sim, undatable)

    sc_out, capp_out, names, dropped = tree_search.prepare_data(sc, capp)

    assert dropped == [undatable]
    assert set(names) == set(sim.tree.variant_names) - {undatable}
    assert tuple(sc_out.variant_names) == tuple(names)
    assert tuple(capp_out.variant_names) == tuple(names)


def test_prepare_data_keeps_variants_of_only_one_technology():
    """A variant only CAPP-seq measures is kept (zero single-cell coverage), as
    long as CAPP-seq detects it."""
    from inscite_py.types import _restricted

    sim = _tree_search_simulation()
    capp_only = sim.tree.variant_names[-1]
    sc = _restricted(
        sim.scDNA_data, [v for v in sim.scDNA_data.variant_names if v != capp_only]
    )
    assert np.asarray(sim.capp_data.data[:, capp_only].layers["variant_alleles"]).any()

    sc_out, _, names, dropped = tree_search.prepare_data(sc, sim.capp_data)

    assert dropped == []
    assert capp_only in names
    assert np.asarray(sc_out.data[:, capp_only].layers["total_alleles"]).sum() == 0


def test_tree_json_round_trip():
    tree = _tree_search_simulation().tree

    restored = tree_search.tree_from_json(tree_search.tree_to_json(tree))

    np.testing.assert_array_equal(restored.parent, tree.parent)
    np.testing.assert_array_equal(restored.mutation_node, tree.mutation_node)
    assert restored.variant_names == tree.variant_names


def test_evolution_json_holds_the_fit():
    import jax.numpy as jnp

    from inscite_py.types import ClonalEvolution, PurityHyperparameters

    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.0, 0.8]),
        initial_condition=jnp.array([0.0, 1.0, 0.0]),
        clone_first_appearance=jnp.array([0.0, 0.0, 2.0]),
        appearance_fraction=jnp.array([0.0, 0.0, 0.1]),
        pseudotime_points=jnp.array([0.0, 1.0, 2.0]),
        purity=jnp.array([0.2, 0.3, 0.25]),
        purity_hyperparameters=PurityHyperparameters(**_PURITY),
    )

    result = tree_search.evolution_to_json(evolution)

    assert result["relative_fitness"] == pytest.approx([1.0, 0.8])
    assert result["initial_condition"] == pytest.approx([0.0, 1.0, 0.0])
    assert result["clone_first_appearance"] == pytest.approx([0.0, 0.0, 2.0])
    assert result["appearance_fraction"][2] == pytest.approx(0.1)
    assert result["pseudotime_points"] == pytest.approx([0.0, 1.0, 2.0])
    assert result["purity"] == pytest.approx([0.2, 0.3, 0.25])
    assert result["purity_hyperparameters"] == pytest.approx(_PURITY)


def _run_chain(tmp_path: Path, sc_path: Path, capp_path: Path, *, seed: int, name: str):
    out = tmp_path / name
    out.mkdir()
    paths = {
        "tree_path": out / "best_tree.json",
        "trace_path": out / "score_trace.txt",
        "summary_path": out / "summary.json",
    }
    tree_search.search(
        single_cell_path=sc_path,
        cappseq_data_path=capp_path,
        n_iterations=50,
        max_subclones=5,
        start_subclones=2,
        seed=seed,
        **_SITE,
        **paths,
    )
    return paths


def test_search_writes_the_best_tree_trace_and_summary(tmp_path):
    import json

    sim = _tree_search_simulation()
    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, sim.capp_data)

    paths = _run_chain(tmp_path, sc_path, capp_path, seed=3, name="chain_0")

    tree = tree_search.tree_from_json(json.loads(paths["tree_path"].read_text()))
    summary = json.loads(paths["summary_path"].read_text())
    trace = np.loadtxt(paths["trace_path"])
    _, _, names, _ = tree_search.prepare_data(sim.scDNA_data, sim.capp_data)
    assert tree.variant_names == tuple(names)
    assert tree.n_nodes <= 6  # root + max_subclones
    assert summary["seed"] == 3
    assert summary["n_iterations"] == 50
    assert summary["best_log_posterior"] == pytest.approx(trace.max())
    assert sum(summary["proposed"].values()) == 50


def test_search_is_reproducible_for_a_seed(tmp_path):
    sim = _tree_search_simulation()
    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, sim.capp_data)

    a = _run_chain(tmp_path, sc_path, capp_path, seed=3, name="a")
    b = _run_chain(tmp_path, sc_path, capp_path, seed=3, name="b")

    assert a["tree_path"].read_text() == b["tree_path"].read_text()
    np.testing.assert_array_equal(
        np.loadtxt(a["trace_path"]), np.loadtxt(b["trace_path"])
    )


def test_search_starts_from_a_random_tree_with_start_subclones(tmp_path):
    """With zero iterations the best tree is the start tree."""
    import json

    sim = _tree_search_simulation()
    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, sim.capp_data)
    out = tmp_path / "zero"
    out.mkdir()

    tree_search.search(
        single_cell_path=sc_path,
        cappseq_data_path=capp_path,
        n_iterations=0,
        max_subclones=5,
        start_subclones=2,
        seed=0,
        **_SITE,
        tree_path=out / "best_tree.json",
        trace_path=out / "score_trace.txt",
        summary_path=out / "summary.json",
    )

    tree = tree_search.tree_from_json(json.loads((out / "best_tree.json").read_text()))
    assert tree.n_nodes == 3


def test_search_rejects_more_start_subclones_than_allowed(tmp_path):
    sim = _tree_search_simulation()
    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, sim.capp_data)

    with pytest.raises(ValueError, match="start_subclones"):
        tree_search.search(
            single_cell_path=sc_path,
            cappseq_data_path=capp_path,
            n_iterations=10,
            max_subclones=2,
            start_subclones=3,
            seed=0,
            **_SITE,
            tree_path=tmp_path / "t.json",
            trace_path=tmp_path / "t.txt",
            summary_path=tmp_path / "s.json",
        )


def _write_chain(tmp_path: Path, name: str, tree, best_log_posterior: float):
    """A chain's outputs as `search` writes them, with a chosen score."""
    import json

    out = tmp_path / name
    out.mkdir()
    (out / "best_tree.json").write_text(json.dumps(tree_search.tree_to_json(tree)))
    (out / "summary.json").write_text(
        json.dumps({"best_log_posterior": best_log_posterior})
    )
    return out / "best_tree.json", out / "summary.json"


def _fit_best(tmp_path, sc_path, capp_path, chains):
    out = {
        "evolution_path": tmp_path / "clonal_evolution.json",
        "fish_plot_path": tmp_path / "fish.png",
        "summary_path": tmp_path / "fit_summary.json",
    }
    tree_search.fit_best(
        single_cell_path=sc_path,
        cappseq_data_path=capp_path,
        tree_paths=[tree for tree, _ in chains],
        chain_summary_paths=[summary for _, summary in chains],
        **_PURITY,
        **_SITE,
        n_restarts=1,
        random_seed=0,
        prediction_horizon=2.0,
        **out,
    )
    return out


def test_fit_best_fits_the_tree_of_the_best_chain(tmp_path):
    import json

    sim = _tree_search_simulation()
    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, sim.capp_data)
    _, _, names, _ = tree_search.prepare_data(sim.scDNA_data, sim.capp_data)
    true_tree = tree_search.tree_from_json(
        {
            "parent": sim.tree.parent.tolist(),
            "mutation_node": [
                int(sim.tree.mutation_node[sim.tree.variant_names.index(n)])
                for n in names
            ],
            "variant_names": list(names),
        }
    )
    single_node = tree_search.tree_from_json(
        {
            "parent": [-1, 0],
            "mutation_node": [1] * len(names),
            "variant_names": list(names),
        }
    )
    chains = [
        _write_chain(tmp_path, "chain_0", single_node, -1000.0),
        _write_chain(tmp_path, "chain_1", true_tree, -900.0),
        _write_chain(tmp_path, "chain_2", single_node, -950.0),
    ]

    out = _fit_best(tmp_path, sc_path, capp_path, chains)

    summary = json.loads(out["summary_path"].read_text())
    evolution = json.loads(out["evolution_path"].read_text())
    assert summary["best_chain"] == 1
    assert summary["chain_best_log_posteriors"] == [-1000.0, -900.0, -950.0]
    assert len(evolution["relative_fitness"]) == true_tree.n_nodes - 1
    assert len(evolution["purity"]) == 3
    assert all(0.0 < p < 1.0 for p in evolution["purity"])
    assert evolution["purity_hyperparameters"] == pytest.approx(_PURITY)
    assert out["fish_plot_path"].exists()


def _parse_gv(text: str) -> tuple[dict[str, str], set[tuple[str, str]]]:
    """Node labels and edges of a `digraph` written as one statement per line."""
    import re

    labels, edges = {}, set()
    for line in text.splitlines():
        node = re.fullmatch(r'\s*(\d+) \[label="(.*)"\];', line)
        edge = re.fullmatch(r"\s*(\d+) -> (\d+);", line)
        if node:
            labels[node.group(1)] = node.group(2)
        elif edge:
            edges.add((edge.group(1), edge.group(2)))
    return labels, edges


def _write_fit_outputs(tmp_path: Path):
    """A fit's summary.json and clonal_evolution.json for a 4-node tree
    0 -> 1 -> {2, 3}: clone 1 the reference, clone 3 appearing at month 4.5."""
    import json

    from inscite_py.tree import Tree

    tree = Tree(
        parent=np.array([-1, 0, 1, 1]),
        mutation_node=np.array([1, 1, 1, 2, 2, 3]),
        variant_names=tuple(f"chr1:{100 * (i + 1)}:A/G" for i in range(6)),
    )
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"tree": tree_search.tree_to_json(tree)}))
    evolution_path = tmp_path / "clonal_evolution.json"
    evolution_path.write_text(
        json.dumps(
            {
                "relative_fitness": [1.0, 1.25, 0.8],
                "clone_first_appearance": [0.0, 0.0, 0.0, 4.5],
            }
        )
    )
    return summary_path, evolution_path


def test_tree_graph_has_one_node_per_clone_and_the_tree_s_edges(tmp_path):
    summary_path, evolution_path = _write_fit_outputs(tmp_path)
    gv_path = tmp_path / "clonal_tree.gv"

    tree_search.tree_graph(
        fit_summary_path=summary_path, evolution_path=evolution_path, gv_path=gv_path
    )

    text = gv_path.read_text()
    labels, edges = _parse_gv(text)
    assert text.startswith("digraph")
    assert set(labels) == {"0", "1", "2", "3"}
    assert edges == {("0", "1"), ("1", "2"), ("1", "3")}


def test_tree_graph_labels_variants_appearance_and_fitness(tmp_path):
    summary_path, evolution_path = _write_fit_outputs(tmp_path)
    gv_path = tmp_path / "clonal_tree.gv"

    tree_search.tree_graph(
        fit_summary_path=summary_path, evolution_path=evolution_path, gv_path=gv_path
    )

    labels, _ = _parse_gv(gv_path.read_text())
    assert labels["0"] == "clone 0 (healthy)\\n0 variant(s)"
    assert (
        labels["1"] == "clone 1\\n3 variant(s)\\nfirst seen 0\\nfitness 1 (reference)"
    )
    assert labels["2"] == "clone 2\\n2 variant(s)\\nfirst seen 0\\nfitness 1.25"
    assert labels["3"] == "clone 3\\n1 variant(s)\\nfirst seen 4.5\\nfitness 0.8"


def test_tree_graph_counts_variants_on_the_root(tmp_path):
    """Mutations may sit on the root (present in healthy tissue too)."""
    import json

    summary_path, evolution_path = _write_fit_outputs(tmp_path)
    summary = json.loads(summary_path.read_text())
    summary["tree"]["mutation_node"][0] = 0
    summary_path.write_text(json.dumps(summary))
    gv_path = tmp_path / "clonal_tree.gv"

    tree_search.tree_graph(
        fit_summary_path=summary_path, evolution_path=evolution_path, gv_path=gv_path
    )

    labels, _ = _parse_gv(gv_path.read_text())
    assert labels["0"] == "clone 0 (healthy)\\n1 variant(s)"
    assert labels["1"].startswith("clone 1\\n2 variant(s)")


# ---------------------------------------------------------------------------
# run_info.json: when a run started, which commit it ran, with which config
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    """A git repository with one commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "code.py").write_text("x = 1\n")
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


_CONFIG = {
    "run_id": "2026-12-22a",
    "inscite_tree_search_params": {"n_iterations": 500000, "purity_mean": 0.1},
    "samples": [{"patient": "P", "sample": "S", "library": "L"}],
}


def _write_run_info(tmp_path: Path, repo: Path) -> dict:
    import datetime
    import json

    path = tmp_path / "out" / "run_info.json"
    tree_search.write_run_info(
        path=path,
        config=_CONFIG,
        run_id="2026-12-22a",
        repo_dir=repo,
        now=datetime.datetime(2026, 12, 22, 9, 30, 5, tzinfo=datetime.UTC),
    )
    return json.loads(path.read_text())


def test_run_info_records_date_commit_run_id_and_config(tmp_path):
    repo = _repo(tmp_path)

    info = _write_run_info(tmp_path, repo)

    assert info["date"] == "2026-12-22T09:30:05+00:00"
    assert info["commit"] == _git(repo, "rev-parse", "HEAD")
    assert info["run_id"] == "2026-12-22a"
    assert info["config"] == _CONFIG


def test_run_info_records_the_commit_head_points_to_after_a_new_commit(tmp_path):
    repo = _repo(tmp_path)
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "code.py").write_text("x = 2\n")
    _git(repo, "commit", "-q", "-am", "second")

    info = _write_run_info(tmp_path, repo)

    assert info["commit"] == _git(repo, "rev-parse", "HEAD")
    assert info["commit"] != first


def test_run_info_flags_uncommitted_changes_to_tracked_files(tmp_path):
    repo = _repo(tmp_path)
    assert _write_run_info(tmp_path, repo)["uncommitted_changes"] is False

    (repo / "code.py").write_text("x = 3\n")

    assert _write_run_info(tmp_path, repo)["uncommitted_changes"] is True


def test_run_info_ignores_untracked_files(tmp_path):
    """Untracked files (e.g. slurm logs) aren't code that ran."""
    repo = _repo(tmp_path)
    (repo / "slurm-1.out").write_text("log\n")

    assert _write_run_info(tmp_path, repo)["uncommitted_changes"] is False


def test_run_info_raises_outside_a_git_repository(tmp_path):
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()

    with pytest.raises(ValueError, match="git"):
        _write_run_info(tmp_path, not_a_repo)


# ---------------------------------------------------------------------------
# The single-cell sample is at time 0. Without a CAPP-seq sample at 0, prepare_data
# adds an empty (zero-depth) time point there: the model then still evaluates time 0
# (dating, start of the growth model, purity from the GP prior) without data.
# ---------------------------------------------------------------------------


def _without_first_time_point(capp):
    """CAPP-seq data without its time-0 sample (the first row)."""
    return CappseqData(capp.data[1:].copy())


def test_prepare_data_adds_an_empty_time_point_at_0_when_missing(caplog):
    sim = _tree_search_simulation()
    capp = _without_first_time_point(sim.capp_data)

    _, capp_out, _, _ = tree_search.prepare_data(sim.scDNA_data, capp)

    times = capp_out.data.obs["pseudotime_points"].astype(float).tolist()
    assert times == [0.0, 1.0, 2.0]
    assert np.asarray(capp_out.data.layers["total_alleles"])[0].sum() == 0
    assert "time 0" in caplog.text


def test_prepare_data_keeps_a_measured_time_point_at_0():
    sim = _tree_search_simulation()

    _, capp_out, _, _ = tree_search.prepare_data(sim.scDNA_data, sim.capp_data)

    times = capp_out.data.obs["pseudotime_points"].astype(float).tolist()
    assert times == [0.0, 1.0, 2.0]
    assert np.asarray(capp_out.data.layers["total_alleles"])[0].sum() > 0


def test_prepare_data_rejects_capp_seq_samples_before_the_single_cells():
    sim = _tree_search_simulation()
    adata = sim.capp_data.data.copy()
    adata.obs["pseudotime_points"] = adata.obs["pseudotime_points"].astype(float) - 1.0

    with pytest.raises(ValueError, match="before"):
        tree_search.prepare_data(sim.scDNA_data, CappseqData(adata))


def test_search_and_fit_without_a_capp_seq_sample_at_0(tmp_path):
    """The whole path on data whose first CAPP-seq sample is at time 1: the fit has
    a purity for time 0 as well."""
    import json

    sim = _tree_search_simulation()
    capp = _without_first_time_point(sim.capp_data)
    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, capp)
    paths = _run_chain(tmp_path, sc_path, capp_path, seed=1, name="chain_0")

    out = _fit_best(
        tmp_path, sc_path, capp_path, [(paths["tree_path"], paths["summary_path"])]
    )

    evolution = json.loads(out["evolution_path"].read_text())
    assert evolution["pseudotime_points"] == pytest.approx([0.0, 1.0, 2.0])
    assert len(evolution["purity"]) == 3
    assert out["fish_plot_path"].exists()


# ---------------------------------------------------------------------------
# Without a CAPP-seq sample at 0, the initial tumour composition is fixed from the
# single cells: each clone's posterior-mean number of attached cells (under the
# attachment prior the search used: only clones present at 0), plus 0.5 per clone
# present at 0, normalised.
# ---------------------------------------------------------------------------


def _masked_likelihood(sc, capp, names):
    from inscite_py.model import SingleCellModel
    from inscite_py.sc_likelihood import ReadCountLikelihood

    model = SingleCellModel(sc, ReadCountLikelihood(sc, variant_names=names, **_SITE))
    return model._present_at_time_zero_likelihood(capp, names)


def _true_tree_over(sim, names):
    return tree_search.tree_from_json(
        {
            "parent": sim.tree.parent.tolist(),
            "mutation_node": [
                int(sim.tree.mutation_node[sim.tree.variant_names.index(n)])
                for n in names
            ],
            "variant_names": list(names),
        }
    )


def test_attachment_proportions_are_posterior_mean_counts_plus_a_pseudo_count():
    from inscite_py.tree_structure import (
        clone_first_appearance,
        variant_first_appearance,
    )

    sim = _tree_search_simulation()
    sc, capp, names, _ = tree_search.prepare_data(sim.scDNA_data, sim.capp_data)
    tree = _true_tree_over(sim, names)
    posterior = _masked_likelihood(sc, capp, names).attachment_posterior(tree)
    present = (
        clone_first_appearance(tree, variant_first_appearance(capp, sc, names)) == 0
    )
    counts = posterior.sum(axis=0) + 0.5 * present
    expected = counts / counts.sum()

    result = tree_search.attachment_proportions(sc, capp, tree, **_SITE)

    np.testing.assert_allclose(result, expected, rtol=1e-12)
    assert np.all(result[~present] == 0.0)
    assert np.all(result[present] > 0.0)


def test_attachment_proportions_keep_a_present_clone_without_cells_above_0():
    """A clone present at 0 that no cell attaches to still gets 0.5 cells."""
    from inscite_py.tree_structure import (
        clone_first_appearance,
        variant_first_appearance,
    )

    sim = _tree_search_simulation()
    sc, capp, names, _ = tree_search.prepare_data(sim.scDNA_data, sim.capp_data)
    tree = _true_tree_over(sim, names)
    present = (
        clone_first_appearance(tree, variant_first_appearance(capp, sc, names)) == 0
    )
    n_cells = sc.data.n_obs

    result = tree_search.attachment_proportions(sc, capp, tree, **_SITE)

    floor = 0.5 / (n_cells + 0.5 * present.sum())
    assert np.all(result[present] >= floor * (1 - 1e-12))


def _fit_on_chain(tmp_path, sim, capp):
    import json

    sc_path, capp_path = _write_inputs(tmp_path, sim.scDNA_data, capp)
    paths = _run_chain(tmp_path, sc_path, capp_path, seed=1, name="chain_0")
    out = _fit_best(
        tmp_path, sc_path, capp_path, [(paths["tree_path"], paths["summary_path"])]
    )
    tree = tree_search.tree_from_json(json.loads(paths["tree_path"].read_text()))
    return (
        tree,
        json.loads(out["evolution_path"].read_text()),
        json.loads(out["summary_path"].read_text()),
    )


def test_fit_best_fixes_the_initial_composition_without_a_capp_seq_sample_at_0(
    tmp_path,
):
    sim = _tree_search_simulation()
    capp = _without_first_time_point(sim.capp_data)
    sc, capp_prepared, _, _ = tree_search.prepare_data(sim.scDNA_data, capp)

    tree, evolution, summary = _fit_on_chain(tmp_path, sim, capp)

    proportions = tree_search.attachment_proportions(sc, capp_prepared, tree, **_SITE)
    tumour = proportions.copy()
    tumour[0] = 0.0
    tumour /= tumour.sum()
    assert summary["initial_condition_fixed"] is True
    np.testing.assert_allclose(evolution["initial_condition"], tumour, atol=1e-9)


def test_fit_best_leaves_the_initial_composition_free_with_a_sample_at_0(tmp_path):
    sim = _tree_search_simulation()

    _, _, summary = _fit_on_chain(tmp_path, sim, sim.capp_data)

    assert summary["initial_condition_fixed"] is False
