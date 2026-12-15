"""Tests for `inscite_py.model.SingleCellModel`: the package's entry point for
single-cell inference, a thin facade over a `SingleCellLikelihood` and the MCMC.

`SingleCellModel(single_cell_data, likelihood)` requires both, checks they are
about the same cells, passes `log_lik`/`cell_log_lik` through to the
likelihood, assigns cells to tree nodes (`assign_cells_by_max_likelihood`,
directly on a `Tree`), and runs the tree search (`search_tree`).
"""

import numpy as np
import pandas as pd
import pytest

from inscite_py.model import SingleCellModel
from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet
from inscite_py.tree_search import (
    MutationTreeMCMC,
    SingleCellTreeScore,
    TreeSearchResult,
)
from inscite_py.types import SingleCellData

NAMES = ("chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A")
PARAMS = {
    "error_rate": 0.02,
    "concentration": 4.0,
    "dropout_rate": 0.05,
    "background_rate": 0.05,
}


def _tree() -> Tree:
    """root -> 1 [m0] -> 2 [m1]; 3 [m2] under the root."""
    return Tree(parent=[-1, 0, 1, 0], mutation_node=[1, 2, 3], variant_names=NAMES)


def _data(true_nodes=(0, 1, 2, 3, 2, 1), prefix="cell") -> SingleCellData:
    genotype = _tree().genotype_alt[list(true_nodes)]
    cells = [f"{prefix}{i}" for i in range(len(true_nodes))]

    def frame(values):
        df = pd.DataFrame(values, columns=list(NAMES))
        df.insert(0, "cell_ids", cells)
        return df

    return SingleCellData.from_matrices(
        total_alleles=frame(np.full(genotype.shape, 20)),
        variant_alleles=frame(10 * genotype),
    )


def _model(data=None) -> SingleCellModel:
    data = _data() if data is None else data
    return SingleCellModel(
        data, ReadCountLikelihood(data, variant_names=NAMES, **PARAMS)
    )


def test_requires_a_single_cell_likelihood():
    with pytest.raises(TypeError, match="likelihood"):
        SingleCellModel(_data(), likelihood=None)


def test_rejects_a_likelihood_built_from_other_cells():
    other = _data(prefix="other")

    with pytest.raises(ValueError, match="cell"):
        SingleCellModel(
            _data(), ReadCountLikelihood(other, variant_names=NAMES, **PARAMS)
        )


def test_passes_log_likelihoods_through_to_the_likelihood():
    model, tree = _model(), _tree()

    np.testing.assert_allclose(
        model.cell_log_lik(tree), model.likelihood.cell_log_lik(tree)
    )
    assert model.log_lik(tree) == pytest.approx(model.likelihood.log_lik(tree))


def test_assigns_each_cell_to_its_most_likely_node():
    model, tree = _model(), _tree()

    assignment = model.assign_cells_by_max_likelihood(tree)

    assert isinstance(assignment, pd.Series)
    assert assignment.index.tolist() == model.single_cell_data.cell_ids
    assert assignment.tolist() == ["0", "1", "2", "3", "2", "1"]


def _data_with_uninformative_cell() -> SingleCellData:
    """`_data()` plus a last cell with no reads at all, so its posterior is flat
    over the 4 nodes (0.25 each)."""
    data = _data()
    genotype = _tree().genotype_alt[[0, 1, 2, 3, 2, 1]]
    cells = [*data.cell_ids, "empty"]
    total = np.vstack([np.full(genotype.shape, 20), np.zeros((1, 3), dtype=int)])
    alt = np.vstack([10 * genotype, np.zeros((1, 3), dtype=int)])

    def frame(values):
        df = pd.DataFrame(values, columns=list(NAMES))
        df.insert(0, "cell_ids", cells)
        return df

    return SingleCellData.from_matrices(
        total_alleles=frame(total), variant_alleles=frame(alt)
    )


def test_leaves_cells_below_the_posterior_threshold_unassigned():
    model, tree = _model(_data_with_uninformative_cell()), _tree()

    assignment = model.assign_cells_by_max_likelihood(tree, min_posterior=0.3)

    assert assignment.iloc[:-1].tolist() == ["0", "1", "2", "3", "2", "1"]
    assert pd.isna(assignment.iloc[-1])


def test_default_posterior_threshold_is_0_2():
    """The flat posterior 0.25 of the empty cell is above the default 0.2, so it
    is assigned (to the first node); just above 0.25 it is not."""
    model, tree = _model(_data_with_uninformative_cell()), _tree()

    assert model.assign_cells_by_max_likelihood(tree).iloc[-1] == "0"
    assert pd.isna(
        model.assign_cells_by_max_likelihood(tree, min_posterior=0.26).iloc[-1]
    )


@pytest.mark.parametrize("min_posterior", [-0.1, 1.1, float("nan")])
def test_rejects_a_posterior_threshold_outside_0_1(min_posterior):
    with pytest.raises(ValueError, match="min_posterior"):
        _model().assign_cells_by_max_likelihood(_tree(), min_posterior=min_posterior)


def test_unassigned_cells_stay_missing_when_stored_on_the_data():
    model, tree = _model(_data_with_uninformative_cell()), _tree()

    model.single_cell_data.set_cell_assignment(
        model.assign_cells_by_max_likelihood(tree, min_posterior=0.3)
    )

    stored = model.single_cell_data.cell_assignment
    assert stored.iloc[:-1].tolist() == ["0", "1", "2", "3", "2", "1"]
    assert pd.isna(stored.iloc[-1])


def test_the_assignment_can_be_stored_on_the_data():
    model, tree = _model(), _tree()

    model.single_cell_data.set_cell_assignment(
        model.assign_cells_by_max_likelihood(tree)
    )

    assert model.single_cell_data.cell_assignment.tolist() == [
        "0",
        "1",
        "2",
        "3",
        "2",
        "1",
    ]


def test_search_tree_runs_the_mcmc_on_the_single_cell_score():
    """Same seed, same settings: identical to running `MutationTreeMCMC` with a
    `SingleCellTreeScore` of the model's likelihood and the default moves."""
    model, start = _model(), Tree.random(NAMES, rng=np.random.default_rng(3), n_nodes=4)

    result = model.search_tree(
        start, n_iterations=200, thin=2, rng=np.random.default_rng(4)
    )
    direct = MutationTreeMCMC(
        score=SingleCellTreeScore(model.likelihood),
        moves=MoveSet.default(),
        n_iterations=200,
        thin=2,
    ).run(start, rng=np.random.default_rng(4))

    assert isinstance(result, TreeSearchResult)
    np.testing.assert_array_equal(result.trace, direct.trace)
    assert result.best_tree.as_key() == direct.best_tree.as_key()
