"""Tests for `inscite_py.tree_structure.TreeToStructure`: converting a `Tree` into a
`ClonalStructure`, so a tree can be scored by the existing `CappseqModel`.

`TreeToStructure(variants, cache_size=...)` takes any `VariantData` as variant
source, normally the `CappseqData` the structure will be scored against. It uses
only the source's variant annotation, variant order and `uns`. Calling it on a
tree, `to_structure(tree, cell_assignment=None)`, returns one clone per node: node
`v` becomes clone `"v"`, the root is row 0, the genotypes are the tree's
`genotype_alt`/`genotype_total`, and the proportions are uniform or, given a cell
assignment, the share of assigned cells per clone.

Variant sets (see the roadmap's "Variant sets"): the output has the variants that
the tree and the source share, in the source's order. Tree variants the source
lacks are dropped with a warning; source variants the tree lacks are left out.
"""

import logging

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from inscite_py.model import CappseqModel, SingleCellModel
from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_structure import TreeToStructure
from inscite_py.types import (
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    SingleCellData,
)

NAMES = ("chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A")
PARAMS = {
    "error_rate": 0.02,
    "concentration": 4.0,
    "dropout_rate": 0.05,
    "background_rate": 0.05,
}


def _tree() -> Tree:
    """root -> 1 [m0] -> 2 [m1]; 3 [m2] under the root.

    genotype_alt rows: 0: [0,0,0], 1: [1,0,0], 2: [1,1,0], 3: [0,0,1].
    """
    return Tree(parent=[-1, 0, 1, 0], mutation_node=[1, 2, 3], variant_names=NAMES)


def _capp_data(variant_order=NAMES) -> CappseqData:
    """CAPP-seq data over `variant_order` (2 time points), with an extra `gene`
    annotation and an extra `uns` entry. Serves as the variant source.
    """
    variants = list(variant_order)
    times = {"pseudotime_points": [0.0, 1.0]}
    total_alleles = pd.DataFrame({**times, **{v: [100, 100] for v in variants}})
    variant_alleles = pd.DataFrame(
        {**times, **{v: [5 * (i + 1), 10 * (i + 1)] for i, v in enumerate(variants)}}
    )
    capp = CappseqData.from_matrices(
        total_alleles=total_alleles,
        variant_alleles=variant_alleles,
        reference_genome="hg38",
    )
    capp.data.var["gene"] = [f"GENE_{name[5:8]}" for name in variants]
    capp.data.uns["patient"] = "P1"
    return capp


def _layer(structure: ClonalStructure, name: str) -> np.ndarray:
    return np.asarray(structure.data.layers[name])


# ---------------------------------------------------------------------------
# Clones and genotypes
# ---------------------------------------------------------------------------


def test_every_node_becomes_a_clone_named_by_its_node_id():
    structure = TreeToStructure(_capp_data())(_tree())

    assert isinstance(structure, ClonalStructure)
    assert list(structure.data.obs_names) == ["0", "1", "2", "3"]
    assert structure.data.obs["clone_ids"].tolist() == ["0", "1", "2", "3"]


def test_genotypes_come_from_the_tree():
    tree = _tree()

    structure = TreeToStructure(_capp_data())(tree)

    np.testing.assert_array_equal(
        _layer(structure, "variant_alleles"),
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1]],
    )
    np.testing.assert_array_equal(_layer(structure, "total_alleles"), 2)
    np.testing.assert_allclose(
        structure.data.X, [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0, 0, 0.5]]
    )


def test_a_mutated_root_stays_row_zero_and_its_mutation_is_in_every_clone():
    """No extra unmutated row is prepended: the root is clone 0 (healthy tissue)."""
    tree = Tree(parent=[-1, 0, 1], mutation_node=[0, 1, 2], variant_names=NAMES)

    structure = TreeToStructure(_capp_data())(tree)

    assert list(structure.data.obs_names) == ["0", "1", "2"]
    np.testing.assert_array_equal(
        _layer(structure, "variant_alleles"), [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
    )


def test_an_excluded_mutation_is_wild_type_in_every_clone():
    tree = Tree(parent=[-1, 0, 1], mutation_node=[1, 2, -1], variant_names=NAMES)

    structure = TreeToStructure(_capp_data())(tree)

    np.testing.assert_array_equal(_layer(structure, "variant_alleles")[:, 2], 0)
    np.testing.assert_array_equal(_layer(structure, "total_alleles")[:, 2], 2)


def test_columns_follow_the_sources_variant_order():
    """The tree lists m0, m1, m2; the source m2, m0, m1. CappseqModel needs the
    structure in the CAPP-seq data's order, i.e. the source's."""
    order = (NAMES[2], NAMES[0], NAMES[1])

    structure = TreeToStructure(_capp_data(order))(_tree())

    assert list(structure.variant_names) == list(order)
    np.testing.assert_array_equal(
        _layer(structure, "variant_alleles"),
        [[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 0]],
    )


def test_keeps_the_sources_variant_annotation_and_leaves_the_source_unchanged():
    capp = _capp_data()
    obs = capp.data.obs.copy()
    layers = {k: np.array(v, copy=True) for k, v in capp.data.layers.items()}

    structure = TreeToStructure(capp)(_tree())

    pd.testing.assert_frame_equal(structure.data.var, capp.data.var)
    assert structure.data.uns["reference_genome"] == "hg38"
    assert structure.data.uns["patient"] == "P1"
    # The source's own rows (time points) don't leak into the clones.
    assert list(structure.data.obs.columns) == ["clone_ids", "relative_proportions"]
    pd.testing.assert_frame_equal(capp.data.obs, obs)
    for name, values in layers.items():
        np.testing.assert_array_equal(capp.data.layers[name], values)


# ---------------------------------------------------------------------------
# Variant sets
# ---------------------------------------------------------------------------


def test_tree_variants_missing_from_the_source_are_dropped_with_a_warning(caplog):
    """The source lacks m1: its column is dropped, the shared ones (m2, m0) keep
    the source's order, and the warning names the dropped variant."""
    source_order = (NAMES[2], NAMES[0])

    with caplog.at_level(logging.WARNING):
        structure = TreeToStructure(_capp_data(source_order))(_tree())

    assert list(structure.variant_names) == list(source_order)
    np.testing.assert_array_equal(
        _layer(structure, "variant_alleles"), [[0, 0], [0, 1], [0, 1], [1, 0]]
    )
    assert NAMES[1] in caplog.text


def test_source_variants_missing_from_the_tree_are_left_out_without_a_warning(caplog):
    source_order = (NAMES[0], NAMES[1], "chr2:400:T/C", NAMES[2])

    with caplog.at_level(logging.WARNING):
        structure = TreeToStructure(_capp_data(source_order))(_tree())

    assert list(structure.variant_names) == list(NAMES)
    np.testing.assert_array_equal(
        _layer(structure, "variant_alleles"),
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1]],
    )
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_missing_variant_warning_is_logged_once_per_variant_set(caplog):
    """In the MCMC every tree has the same variants: one warning, not one per call."""
    to_structure = TreeToStructure(_capp_data((NAMES[2], NAMES[0])))
    other = Tree(parent=[-1, 0, 0, 0], mutation_node=[1, 2, 3], variant_names=NAMES)

    with caplog.at_level(logging.WARNING):
        to_structure(_tree())
        to_structure(other)

    assert len([r for r in caplog.records if NAMES[1] in r.getMessage()]) == 1


def test_rejects_a_tree_sharing_no_variant_with_the_source():
    with pytest.raises(ValueError, match="shared"):
        TreeToStructure(_capp_data(("chr2:400:T/C",)))(_tree())


# ---------------------------------------------------------------------------
# Relative proportions
# ---------------------------------------------------------------------------


def test_proportions_are_uniform_without_a_cell_assignment():
    structure = TreeToStructure(_capp_data())(_tree())

    assert structure.data.obs["relative_proportions"].tolist() == pytest.approx(
        [0.25] * 4
    )


def test_proportions_are_the_share_of_assigned_cells_per_clone():
    """Unassigned (missing) cells are left out; clones without cells get 0."""
    assignment = pd.Series(
        ["1", "1", "3", None], index=["c0", "c1", "c2", "c3"], dtype=object
    )

    structure = TreeToStructure(_capp_data())(_tree(), cell_assignment=assignment)

    assert structure.data.obs["relative_proportions"].tolist() == pytest.approx(
        [0.0, 2 / 3, 0.0, 1 / 3]
    )


def test_rejects_a_cell_assignment_to_a_clone_the_tree_lacks():
    assignment = pd.Series(["1", "7"], index=["c0", "c1"], dtype=object)

    with pytest.raises(ValueError, match="clone"):
        TreeToStructure(_capp_data())(_tree(), cell_assignment=assignment)


def test_rejects_a_cell_assignment_without_assigned_cells():
    assignment = pd.Series([None, None], index=["c0", "c1"], dtype=object)

    with pytest.raises(ValueError, match="assigned"):
        TreeToStructure(_capp_data())(_tree(), cell_assignment=assignment)


# ---------------------------------------------------------------------------
# Consistency with SingleCellModel's cell assignment
# ---------------------------------------------------------------------------


def _single_cell_model(tree: Tree, true_nodes) -> SingleCellModel:
    genotype = tree.genotype_alt[list(true_nodes)]
    cells = [f"cell{i}" for i in range(len(true_nodes))]

    def frame(values):
        df = pd.DataFrame(values, columns=list(NAMES))
        df.insert(0, "cell_ids", cells)
        return df

    data = SingleCellData.from_matrices(
        total_alleles=frame(np.full(genotype.shape, 20)),
        variant_alleles=frame(10 * genotype),
    )
    return SingleCellModel(
        data, ReadCountLikelihood(data, variant_names=NAMES, **PARAMS)
    )


def test_clone_ids_match_the_single_cell_models_assignment():
    """Each cell's assigned clone must carry the genotype of the node the likelihood
    attaches it to, and the proportions must count those cells."""
    tree = _tree()
    model = _single_cell_model(tree, true_nodes=(0, 1, 2, 3, 2, 1, 1))
    assignment = model.assign_cells_by_max_posterior(tree)
    nodes = model.likelihood.map_attachment(tree)

    structure = TreeToStructure(_capp_data())(tree, cell_assignment=assignment)

    alt = _layer(structure, "variant_alleles")
    for cell, node in zip(assignment.index, nodes):
        row = structure.data.obs_names.get_loc(assignment[cell])
        np.testing.assert_array_equal(alt[row], tree.genotype_alt[node])
    counts = np.bincount(nodes, minlength=tree.n_nodes)
    assert structure.data.obs["relative_proportions"].tolist() == pytest.approx(
        counts / counts.sum()
    )
    # The assignment can be stored on the data next to the structure's clones.
    model.single_cell_data.set_cell_assignment(assignment)
    assert set(model.single_cell_data.cell_assignment) <= set(structure.data.obs_names)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_the_same_tree_is_converted_once():
    to_structure = TreeToStructure(_capp_data())
    tree = _tree()

    first = to_structure(tree)

    assert to_structure(tree) is first
    # A separate but equal tree (same as_key) hits the cache too.
    assert to_structure(_tree()) is first


def test_different_trees_get_different_structures():
    to_structure = TreeToStructure(_capp_data())
    other = Tree(parent=[-1, 0, 0, 0], mutation_node=[1, 2, 3], variant_names=NAMES)

    first = to_structure(_tree())
    second = to_structure(other)

    assert second is not first
    np.testing.assert_array_equal(
        _layer(second, "variant_alleles"), [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )


def test_a_cached_uniform_result_is_not_reused_for_a_cell_assignment():
    to_structure = TreeToStructure(_capp_data())
    tree = _tree()
    to_structure(tree)
    assignment = pd.Series(["3"], index=["c0"], dtype=object)

    structure = to_structure(tree, cell_assignment=assignment)

    assert structure.data.obs["relative_proportions"].tolist() == pytest.approx(
        [0.0, 0.0, 0.0, 1.0]
    )


def test_the_cache_evicts_the_least_recently_used_tree():
    to_structure = TreeToStructure(_capp_data(), cache_size=1)
    tree = _tree()
    other = Tree(parent=[-1, 0, 0, 0], mutation_node=[1, 2, 3], variant_names=NAMES)

    first = to_structure(tree)
    to_structure(other)

    assert to_structure(tree) is not first


def test_rejects_a_negative_cache_size():
    with pytest.raises(ValueError, match="cache_size"):
        TreeToStructure(_capp_data(), cache_size=-1)


# ---------------------------------------------------------------------------
# Feeding CappseqModel
# ---------------------------------------------------------------------------


def test_the_structure_scores_like_one_built_from_matrices_in_cappseq_model():
    """The main use: the CAPP-seq data is both the variant source and the data the
    structure is scored against."""
    capp = _capp_data()
    tree = _tree()

    def structure_frame(values):
        df = pd.DataFrame(values, columns=list(NAMES))
        df.insert(0, "clone_ids", ["0", "1", "2", "3"])
        df.insert(1, "relative_proportions", [0.25] * 4)
        return df

    expected_structure = ClonalStructure.from_matrices(
        total_alleles=structure_frame(np.asarray(tree.genotype_total)),
        variant_alleles=structure_frame(np.asarray(tree.genotype_alt)),
    )
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.1, 1.3, 0.9]),
        initial_condition=jnp.array([0.4, 0.3, 0.2, 0.1]),
        clone_first_appearance=jnp.array([0.0, 0.0, 0.0, 0.0]),
    )

    result = CappseqModel(
        capp_data=capp, structure=TreeToStructure(capp)(tree)
    ).binomial_objective(evolution)
    expected = CappseqModel(
        capp_data=capp, structure=expected_structure
    ).binomial_objective(evolution)

    assert np.isfinite(float(result))
    assert float(result) == pytest.approx(float(expected))
