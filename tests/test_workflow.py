"""Tests for `workflow/scripts/mondrian_to_single_cell.py`: the MONDRIAN -> h5ad
conversion must produce files `SingleCellData.from_h5ad` accepts.

The script is loaded by path — it lives in the Snakemake workflow, not the package.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inscite_py.types import ClonalStructure, SingleCellData

_SCRIPT = (
    Path(__file__).parents[1] / "workflow" / "scripts" / "mondrian_to_single_cell.py"
)
_spec = importlib.util.spec_from_file_location("mondrian_to_single_cell", _SCRIPT)
assert _spec is not None and _spec.loader is not None
m2sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m2sc)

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
    variant_copies = pd.DataFrame(
        {
            "NAME": variants["NAME"],
            "Gene": ["BTG2", "RP11-211G3.2"],
            "Amplicon": ["AMPL1", "AMPL2"],
            "Clone 0: Healthy": [0.0, 0.0],
            "Clone 2": [2.0, 1.0],
        }
    )
    paths = {
        "variants_path": tmp_path / "variants.COMPASS.filtered.csv",
        "cell_assignments_path": tmp_path / "COMPASS_cellAssignments.tsv",
        "copy_numbers_path": tmp_path / "clonal_copy_numbers.csv",
        "variant_copies_path": tmp_path / "alternative_allele_count.clone_level.tsv",
    }
    variants.to_csv(paths["variants_path"], index=False)
    assignments.to_csv(paths["cell_assignments_path"], sep="\t", index=False)
    copy_numbers.to_csv(paths["copy_numbers_path"], sep="\t", index=False)
    variant_copies.to_csv(paths["variant_copies_path"], sep="\t", index=False)
    return paths


def test_convert_variant_name():
    assert m2sc.convert_variant_name("chr1.203275512.C_T(BTG2)") == (
        "chr1:203275512:C/T",
        "BTG2",
    )
    assert m2sc.convert_variant_name("chrX.100.AT_A") == ("chrX:100:AT/A", None)
    with pytest.raises(ValueError, match="Unexpected MONDRIAN variant name"):
        m2sc.convert_variant_name("1:100:A/G")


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
    np.testing.assert_array_equal(
        data.varm["clonal_variant_copies"].to_numpy(), [[0, 2], [0, 1]]
    )

    structure = ClonalStructure.from_scDNA(single_cells)
    assert list(structure.data.obs_names) == ["Clone_0", "Clone_2"]


def test_failed_compass_run_raises(tmp_path):
    paths = _write_mondrian_files(tmp_path)
    paths["cell_assignments_path"].write_text("COMPASS run failed. Return code: [1]\n")
    with pytest.raises(ValueError, match="failed COMPASS run"):
        m2sc.convert(**paths, output_path=tmp_path / "single_cell.h5ad")


def test_unassigned_cell_raises(tmp_path):
    paths = _write_mondrian_files(tmp_path)
    assignments = pd.read_csv(paths["cell_assignments_path"], sep="\t")
    assignments = assignments[assignments["cell"] != "CCCT-1"]
    assignments.to_csv(paths["cell_assignments_path"], sep="\t", index=False)
    with pytest.raises(ValueError, match="no clone assignment"):
        m2sc.convert(**paths, output_path=tmp_path / "single_cell.h5ad")
