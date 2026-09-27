"""Tests for the plotting methods on `ClonalEvolution` (`plot_fish`), `CappseqData`,
and `ClonalStructure` (both `plot`, via the shared `VariantData._plot_vaf_heatmap`) —
and for the lazy-loading of their matplotlib/scipy dependencies (deferred imports
inside the plotting methods, not module-level in `types.py`).
"""

import builtins
import sys

import matplotlib

matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from inscite_py.types import CappseqData, ClonalEvolution, ClonalStructure

# ---------------------------------------------------------------------------
# Small factories, mirroring test_types.py's style but with 3 variants/clones
# (enough to exercise real hierarchical clustering, not just the n<=1 guard)
# and one zero-depth cell (to exercise NaN handling in CappseqData's VAFs).
# ---------------------------------------------------------------------------


def _capp_matrices():
    total_alleles = pd.DataFrame(
        {
            "pseudotime_points": [0.0, 1.0, 2.0],
            "chr1:100:C/T": [50, 55, 60],
            "chr1:200:A/G": [40, 42, 0],  # zero depth at t=2 -> NaN VAF
            "chr1:300:G/A": [30, 32, 35],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "pseudotime_points": [0.0, 1.0, 2.0],
            "chr1:100:C/T": [5, 8, 12],
            "chr1:200:A/G": [0, 1, 0],
            "chr1:300:G/A": [20, 22, 25],
        }
    )
    return total_alleles, variant_alleles


def _capp_data():
    total_alleles, variant_alleles = _capp_matrices()
    return CappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )


def _structure_matrices():
    total_alleles = pd.DataFrame(
        {
            "clone_ids": ["clone_0", "clone_1", "clone_2"],
            "relative_proportions": [0.5, 0.3, 0.2],
            "chr1:100:C/T": [2, 2, 2],
            "chr1:200:A/G": [2, 2, 2],
            "chr1:300:G/A": [2, 2, 2],
        }
    )
    variant_alleles = pd.DataFrame(
        {
            "clone_ids": ["clone_0", "clone_1", "clone_2"],
            "relative_proportions": [0.5, 0.3, 0.2],
            "chr1:100:C/T": [0, 1, 2],
            "chr1:200:A/G": [2, 1, 0],
            "chr1:300:G/A": [0, 0, 2],
        }
    )
    return total_alleles, variant_alleles


def _structure():
    total_alleles, variant_alleles = _structure_matrices()
    return ClonalStructure.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )


# ---------------------------------------------------------------------------
# Lazy loading of matplotlib/scipy — regression tests for the deferred-import
# refactor: importing inscite_py, and constructing any VariantData/ClonalEvolution,
# must never require matplotlib or scipy's clustering submodules; only actually
# calling a plot method should.
# ---------------------------------------------------------------------------


def _reimport_inscite_py_with_blocked(monkeypatch, blocked_prefixes):
    """Purge inscite_py (and submodules) from sys.modules, then patch `__import__`
    so importing any of `blocked_prefixes` (or a submodule thereof) raises
    ImportError. The next `import inscite_py...` in the test body therefore
    re-executes the whole package fresh, under the block — rather than silently
    returning an already-cached module from an earlier test, which would make the
    block never actually get exercised. monkeypatch auto-restores both
    `sys.modules` and `builtins.__import__` when the test ends.
    """
    for name in list(sys.modules):
        if name == "inscite_py" or name.startswith("inscite_py."):
            monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = builtins.__import__

    def blocking_import(name, *args, **kwargs):
        if any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in blocked_prefixes
        ):
            raise ImportError(f"blocked for this test: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocking_import)


def test_package_import_and_construction_do_not_require_matplotlib(monkeypatch):
    """types.py's matplotlib import must be deferred inside the plot methods, not
    sitting at module level — otherwise importing inscite_py at all, or building any
    VariantData/ClonalEvolution, would require matplotlib installed even for pure
    data work. Only actually calling a plot method should need it.
    """
    _reimport_inscite_py_with_blocked(monkeypatch, {"matplotlib"})

    import inscite_py  # noqa: F401 -- re-executes __init__ -> cli -> model -> types with matplotlib blocked
    from inscite_py.types import ClonalEvolution as FreshClonalEvolution

    evolution = FreshClonalEvolution(
        clonal_fractions=jnp.ones((2, 3)) / 2, pseudotime_points=jnp.arange(3.0)
    )
    assert (
        evolution.clonal_fractions is not None
    )  # construction alone never touched matplotlib

    with pytest.raises(ImportError, match="matplotlib"):
        evolution.plot_fish()


def test_heatmap_plot_methods_do_not_require_scipy_clustering_until_called(monkeypatch):
    """Same property for `CappseqData.plot`/`ClonalStructure.plot`'s scipy.cluster/
    scipy.spatial dependency specifically. scipy.optimize is a separate, legitimate,
    unconditional dependency elsewhere in the package (model.py/cli.py) — only the
    clustering submodules `_plot_vaf_heatmap` defers are blocked here.
    """
    _reimport_inscite_py_with_blocked(monkeypatch, {"scipy.cluster", "scipy.spatial"})

    import inscite_py  # noqa: F401 -- re-executes the package; scipy.optimize still importable, clustering isn't
    from inscite_py.types import CappseqData as FreshCappseqData

    total_alleles, variant_alleles = _capp_matrices()
    data = FreshCappseqData.from_matrices(
        total_alleles=total_alleles, variant_alleles=variant_alleles
    )
    assert (
        data.n_variants == 3
    )  # construction alone never touched scipy's clustering submodules

    with pytest.raises(ImportError, match="scipy"):
        data.plot()


# ---------------------------------------------------------------------------
# ClonalEvolution.plot_fish
# ---------------------------------------------------------------------------


def test_plot_fish_requires_pseudotime_points():
    evolution = ClonalEvolution(clonal_fractions=jnp.ones((2, 3)) / 2)
    with pytest.raises(ValueError, match="pseudotime_points"):
        evolution.plot_fish()


def test_plot_fish_requires_something_to_plot():
    evolution = ClonalEvolution(pseudotime_points=jnp.arange(3.0))
    with pytest.raises(ValueError, match="Nothing to plot"):
        evolution.plot_fish()


def test_plot_fish_independent_mode_plots_given_fractions_directly():
    fractions = jnp.array([[0.5, 0.4, 0.3], [0.3, 0.3, 0.3], [0.2, 0.3, 0.4]])
    evolution = ClonalEvolution(
        clonal_fractions=fractions, pseudotime_points=jnp.arange(3.0)
    )

    ax = evolution.plot_fish()

    assert ax.get_xlabel() == "Pseudotime"
    assert len(ax.get_legend().get_texts()) == 2  # n_clones - 1 (clone 0 excluded)


def test_plot_fish_dependent_mode_produces_smooth_curve():
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.2, 0.8]),
        initial_condition=jnp.array([0.5, 0.3, 0.2]),
        pseudotime_points=jnp.arange(4.0),
    )

    ax = evolution.plot_fish(n_smooth_points=50)

    assert len(ax.collections) > 0  # stackplot produced at least one filled area


def test_plot_fish_handles_heterogeneous_clone_first_appearance():
    """Exercises the branch that folds clone_first_appearance into the smooth grid
    and switches to predict_clonal_fractions_with_appearing_subclones."""
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.2, 1.5]),
        initial_condition=jnp.array([1.0, 0.0, 0.0]),
        clone_first_appearance=jnp.array([0.0, 0.0, 2.0]),
        pseudotime_points=jnp.arange(5.0),
    )

    ax = evolution.plot_fish(n_smooth_points=20)

    assert ax is not None


def test_plot_fish_most_recent_time_point_fade_out_runs():
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.2]),
        initial_condition=jnp.array([0.6, 0.4]),
        pseudotime_points=jnp.arange(6.0),
    )

    ax = evolution.plot_fish(n_smooth_points=30, most_recent_time_point=3.0)

    assert any(line.get_linestyle() == "--" for line in ax.get_lines())


def test_plot_fish_reuses_given_axes_and_custom_title(tmp_path):
    import matplotlib.pyplot as plt

    _fig, given_ax = plt.subplots()
    fractions = jnp.array([[0.6, 0.5], [0.4, 0.5]])
    evolution = ClonalEvolution(
        clonal_fractions=fractions, pseudotime_points=jnp.arange(2.0)
    )

    returned_ax = evolution.plot_fish(ax=given_ax, title="Custom Title")

    assert returned_ax is given_ax
    assert given_ax.get_title() == "Custom Title"


def test_plot_fish_saves_to_path(tmp_path):
    fractions = jnp.array([[0.6, 0.5], [0.4, 0.5]])
    evolution = ClonalEvolution(
        clonal_fractions=fractions, pseudotime_points=jnp.arange(2.0)
    )
    out_path = tmp_path / "fish.png"

    evolution.plot_fish(path=str(out_path))

    assert out_path.exists()


# ---------------------------------------------------------------------------
# CappseqData.plot / ClonalStructure.plot (shared VariantData._plot_vaf_heatmap)
# ---------------------------------------------------------------------------


def test_cappseq_data_plot_xticks_are_pseudotimes():
    ax = _capp_data().plot()

    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2"]
    assert ax.get_xlabel() == "Pseudotime"
    assert ax.get_ylabel() == "Variant"


def test_cappseq_data_plot_rows_are_a_permutation_of_variants_data():
    """Clustering reorders rows but must never corrupt them: every displayed row,
    matched up with its (possibly reordered) y-tick label, must equal that variant's
    original VAF vector."""
    data = _capp_data()
    original_vafs = np.asarray(data.data.X).T  # (n_variants, n_timepoints)
    original_names = list(data.variant_names)

    ax = data.plot()

    displayed = ax.images[0].get_array()
    displayed_names = [t.get_text() for t in ax.get_yticklabels()]

    assert sorted(displayed_names) == sorted(original_names)
    for row, name in zip(displayed, displayed_names):
        expected = original_vafs[original_names.index(name)]
        np.testing.assert_allclose(np.ma.filled(row, np.nan), expected, equal_nan=True)


def test_cappseq_data_plot_masks_the_zero_depth_cell():
    ax = _capp_data().plot()

    displayed = ax.images[0].get_array()
    assert np.ma.is_masked(displayed) and displayed.mask.any()


def test_cappseq_data_plot_reuses_given_axes_and_custom_title():
    import matplotlib.pyplot as plt

    _fig, given_ax = plt.subplots()

    returned_ax = _capp_data().plot(ax=given_ax, title="Custom Title")

    assert returned_ax is given_ax
    assert given_ax.get_title() == "Custom Title"


def test_cappseq_data_plot_saves_to_path(tmp_path):
    out_path = tmp_path / "heatmap.png"

    _capp_data().plot(path=str(out_path))

    assert out_path.exists()


def test_clonal_structure_plot_matches_cappseq_layout_with_clones_as_columns():
    """Same shared rendering as CappseqData.plot, just with clones instead of
    pseudotime on the columns — variants stay on the rows either way."""
    ax = _structure().plot()

    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "clone_2",
        "clone_0",
        "clone_1",
    ]
    assert ax.get_xlabel() == "Clone"
    assert ax.get_ylabel() == "Variant"
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == sorted(
        _structure().variant_names
    )
