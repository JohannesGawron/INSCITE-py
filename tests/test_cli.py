"""Tests for the Inscite/InsciteResults front-end (src/inscite_py/cli.py)."""

import numpy as np
import polars as pl
import pytest

from inscite_py.cli import Inscite, InsciteResults
from inscite_py.types import CappseqData, ClonalStructure

VARIANTS = ["chr1:100:A/G", "chr1:200:C/T"]


def _capp_matrices():
    total = pl.DataFrame(
        {
            "pseudotime_points": [0.0, 1.0, 2.0],
            VARIANTS[0]: [100, 100, 100],
            VARIANTS[1]: [100, 100, 100],
        }
    )
    variant = pl.DataFrame(
        {
            "pseudotime_points": [0.0, 1.0, 2.0],
            VARIANTS[0]: [10, 40, 70],
            VARIANTS[1]: [5, 5, 5],
        }
    )
    return total, variant


def _structure_matrices():
    total = pl.DataFrame(
        {
            "clone_ids": ["c0", "c1"],
            "relative_proportions": [0.7, 0.3],
            VARIANTS[0]: [100, 100],
            VARIANTS[1]: [100, 100],
        }
    )
    variant = pl.DataFrame(
        {
            "clone_ids": ["c0", "c1"],
            "relative_proportions": [0.7, 0.3],
            VARIANTS[0]: [0, 100],
            VARIANTS[1]: [0, 0],
        }
    )
    return total, variant


def _model():
    capp_total, capp_variant = _capp_matrices()
    structure_total, structure_variant = _structure_matrices()
    return Inscite(
        capp_data=CappseqData.from_matrices(
            total_alleles=capp_total, variant_alleles=capp_variant
        ),
        structure=ClonalStructure.from_matrices(
            total_alleles=structure_total, variant_alleles=structure_variant
        ),
    )


# ---------------------------------------------------------------------------
# fit() / InsciteResults
# ---------------------------------------------------------------------------


def test_fit_returns_inscite_results():
    model = _model()
    results = model.fit(
        mode="dependent", fix_initial_timepoint=False, n_restarts=3, random_seed=0
    )
    assert isinstance(results, InsciteResults)
    assert results.model is model
    assert results.optimize_result.success
    assert np.isclose(results.neg_log_likelihood, results.optimize_result.fun)


def test_fit_dependent_populates_relative_fitness_and_initial_condition():
    model = _model()
    results = model.fit(
        mode="dependent", fix_initial_timepoint=False, n_restarts=3, random_seed=0
    )
    evolution = results.clonal_evolution
    assert evolution.relative_fitness is not None
    assert evolution.initial_condition is not None
    assert evolution.clonal_fractions is None  # irrelevant to dependent mode


def test_fit_dependent_forwards_min_vaf_to_the_model():
    """Inscite.fit must forward min_vaf/min_reads to CappseqModel.fit, not just
    accept and drop them. Verified indirectly (fit() doesn't expose its internal
    clone_first_appearance seed on the returned evolution): a scenario with a single
    stray read at high depth, early in the series, must produce a measurably
    different fit once that stray read is excluded via min_vaf.
    """
    capp_data = CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "pseudotime_points": [0.0, 1.0, 2.0],
                VARIANTS[0]: [500, 500, 500],
                VARIANTS[1]: [100, 100, 100],
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "pseudotime_points": [0.0, 1.0, 2.0],
                VARIANTS[0]: [1, 0, 50],
                VARIANTS[1]: [0, 0, 0],
            }
        ),
    )
    structure_total, structure_variant = _structure_matrices()
    model = Inscite(
        capp_data=capp_data,
        structure=ClonalStructure.from_matrices(
            total_alleles=structure_total, variant_alleles=structure_variant
        ),
    )
    default_results = model.fit(
        mode="dependent", fix_initial_timepoint=True, n_restarts=3, random_seed=0
    )
    thresholded_results = model.fit(
        mode="dependent",
        fix_initial_timepoint=True,
        n_restarts=3,
        random_seed=0,
        min_vaf=0.01,
    )
    assert not np.isclose(
        default_results.neg_log_likelihood, thresholded_results.neg_log_likelihood
    )


def test_fit_independent_populates_clonal_fractions():
    model = _model()
    results = model.fit(
        mode="independent", fix_initial_timepoint=True, n_restarts=2, random_seed=0
    )
    evolution = results.clonal_evolution
    assert evolution.clonal_fractions is not None
    assert evolution.relative_fitness is None  # irrelevant to independent mode


def test_fit_rejects_unknown_mode():
    model = _model()
    with pytest.raises(ValueError, match="mode"):
        model.fit(mode="bogus")


def test_results_summary_not_yet_implemented():
    model = _model()
    results = model.fit(mode="dependent", n_restarts=2, random_seed=0)
    with pytest.raises(NotImplementedError):
        results.summary()


def test_results_plot_not_yet_implemented():
    model = _model()
    results = model.fit(mode="dependent", n_restarts=2, random_seed=0)
    with pytest.raises(NotImplementedError):
        results.plot()


# ---------------------------------------------------------------------------
# Propagated construction: from_matrices / from_csv / from_h5ad
# ---------------------------------------------------------------------------


def test_from_matrices_builds_matching_capp_data_and_structure():
    capp_total, capp_variant = _capp_matrices()
    structure_total, structure_variant = _structure_matrices()
    model = Inscite.from_matrices(
        capp_total_alleles=capp_total,
        capp_variant_alleles=capp_variant,
        structure_total_alleles=structure_total,
        structure_variant_alleles=structure_variant,
    )
    assert isinstance(model, Inscite)
    assert model.capp_data.n_cells == 3
    assert model.structure.n_clones == 2
    assert list(model.capp_data.variant_names) == list(model.structure.variant_names)


def test_from_csv_builds_matching_capp_data_and_structure(tmp_path):
    capp_total, capp_variant = _capp_matrices()
    structure_total, structure_variant = _structure_matrices()
    capp_total_path = tmp_path / "capp_total.csv"
    capp_variant_path = tmp_path / "capp_variant.csv"
    structure_total_path = tmp_path / "structure_total.csv"
    structure_variant_path = tmp_path / "structure_variant.csv"
    capp_total.write_csv(capp_total_path)
    capp_variant.write_csv(capp_variant_path)
    structure_total.write_csv(structure_total_path)
    structure_variant.write_csv(structure_variant_path)

    model = Inscite.from_csv(
        capp_total_alleles_path=capp_total_path,
        capp_variant_alleles_path=capp_variant_path,
        structure_total_alleles_path=structure_total_path,
        structure_variant_alleles_path=structure_variant_path,
    )
    assert model.capp_data.n_cells == 3
    assert model.structure.n_clones == 2


def test_from_h5ad_builds_matching_capp_data_and_structure(tmp_path):
    capp_total, capp_variant = _capp_matrices()
    structure_total, structure_variant = _structure_matrices()
    capp_data = CappseqData.from_matrices(
        total_alleles=capp_total, variant_alleles=capp_variant
    )
    structure = ClonalStructure.from_matrices(
        total_alleles=structure_total, variant_alleles=structure_variant
    )
    capp_path = tmp_path / "capp.h5ad"
    structure_path = tmp_path / "structure.h5ad"
    capp_data.data.write_h5ad(capp_path)
    structure.data.write_h5ad(structure_path)

    model = Inscite.from_h5ad(
        capp_h5ad_path=capp_path, structure_h5ad_path=structure_path
    )
    assert model.capp_data.n_cells == 3
    assert model.structure.n_clones == 2


def test_from_matrices_forwards_kwargs_to_constructor():
    capp_total, capp_variant = _capp_matrices()
    structure_total, structure_variant = _structure_matrices()
    model = Inscite.from_matrices(
        capp_total_alleles=capp_total,
        capp_variant_alleles=capp_variant,
        structure_total_alleles=structure_total,
        structure_variant_alleles=structure_variant,
        sequencing_depth_n=10.0,
        sequencing_depth_p=0.5,
    )
    assert model.sequencing_depth_n == 10.0
    assert model.sequencing_depth_p == 0.5
