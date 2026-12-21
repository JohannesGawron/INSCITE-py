"""Tests for `inscite_py.model.SingleCellModel`: the package's entry point for
single-cell inference, a thin facade over a `SingleCellLikelihood` and the MCMC.

`SingleCellModel(single_cell_data, likelihood)` requires both, checks they are
about the same cells, passes `log_lik`/`cell_log_lik` through to the
likelihood, assigns cells to tree nodes (`assign_cells_by_max_posterior`,
directly on a `Tree`), and runs the tree search (`search_tree`). With CAPP-seq
data, `search_tree` scores every proposed tree on both data sets: single-cell
log-likelihood + `cappseq_weight` x the CAPP-seq score: `CappseqTreeScore`
(free fractions per time point, `cappseq_score="independent"`, the default) or
`DependentCappseqTreeScore` (the dependent growth-model fit,
`cappseq_score="dependent"`).

With `max_subclones`, `search_tree` lets the number of nodes vary: it adds the
split and merge moves (`MoveSet.default(split_merge=True)`) and uses
`TreeSizePrior(max_subclones)` (uniform over 1..max_subclones subclones, with
the counting correction). It can't be combined with custom `moves` or `prior`
(pass both yourself instead). Moves that change the number of nodes with the
uniform tree prior get a warning: larger trees would be favoured.
"""

import itertools
import logging

import numpy as np
import pandas as pd
import pytest

from inscite_py.model import SingleCellModel
from inscite_py.sc_likelihood import (
    AttachmentPrior,
    PresentAtTimeZeroAttachment,
    ReadCountLikelihood,
)
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet
from inscite_py.tree_search import (
    CappseqTreeScore,
    CombinedScore,
    MutationTreeMCMC,
    SingleCellTreeScore,
    TreeSearchResult,
    TreeSizePrior,
)
from inscite_py.types import CappseqData, SingleCellData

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

    assignment = model.assign_cells_by_max_posterior(tree)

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

    assignment = model.assign_cells_by_max_posterior(tree, min_posterior=0.3)

    assert assignment.iloc[:-1].tolist() == ["0", "1", "2", "3", "2", "1"]
    assert pd.isna(assignment.iloc[-1])


def test_default_posterior_threshold_is_0_2():
    """The flat posterior 0.25 of the empty cell is above the default 0.2, so it
    is assigned (to the first node); just above 0.25 it is not."""
    model, tree = _model(_data_with_uninformative_cell()), _tree()

    assert model.assign_cells_by_max_posterior(tree).iloc[-1] == "0"
    assert pd.isna(
        model.assign_cells_by_max_posterior(tree, min_posterior=0.26).iloc[-1]
    )


@pytest.mark.parametrize("min_posterior", [-0.1, 1.1, float("nan")])
def test_rejects_a_posterior_threshold_outside_0_1(min_posterior):
    with pytest.raises(ValueError, match="min_posterior"):
        _model().assign_cells_by_max_posterior(_tree(), min_posterior=min_posterior)


def test_unassigned_cells_stay_missing_when_stored_on_the_data():
    model, tree = _model(_data_with_uninformative_cell()), _tree()

    model.single_cell_data.set_cell_assignment(
        model.assign_cells_by_max_posterior(tree, min_posterior=0.3)
    )

    stored = model.single_cell_data.cell_assignment
    assert stored.iloc[:-1].tolist() == ["0", "1", "2", "3", "2", "1"]
    assert pd.isna(stored.iloc[-1])


def test_the_assignment_can_be_stored_on_the_data():
    model, tree = _model(), _tree()

    model.single_cell_data.set_cell_assignment(
        model.assign_cells_by_max_posterior(tree)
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


# ---------------------------------------------------------------------------
# Joint search: single-cell + CAPP-seq
# ---------------------------------------------------------------------------


def _capp_data() -> CappseqData:
    """CAPP-seq reads for NAMES at 2 time points, expected from `_tree()` with clone
    fractions (0.1, 0.2, 0.3, 0.4) and (0.4, 0.3, 0.2, 0.1) at depth 2000 (VAFs
    0.25/0.15/0.2 and 0.25/0.1/0.05; exact integers). Same (default) reference
    genome as the single-cell fixtures, as `search_tree` requires."""
    times = {"pseudotime_points": [0.0, 1.0]}
    depth = {name: [2000, 2000] for name in NAMES}
    alt = dict(zip(NAMES, [[500, 500], [300, 200], [400, 100]], strict=True))
    return CappseqData.from_matrices(
        total_alleles=pd.DataFrame({**times, **depth}),
        variant_alleles=pd.DataFrame({**times, **alt}),
    )


def _uninformative_model() -> SingleCellModel:
    """Single cells without any reads: every tree with the same node count gets the
    same single-cell score, so only the CAPP-seq term can tell trees apart."""
    cells = [f"cell{i}" for i in range(6)]

    def frame(values):
        df = pd.DataFrame(values, columns=list(NAMES))
        df.insert(0, "cell_ids", cells)
        return df

    zeros = np.zeros((len(cells), len(NAMES)), dtype=int)
    data = SingleCellData.from_matrices(
        total_alleles=frame(zeros), variant_alleles=frame(zeros)
    )
    return SingleCellModel(
        data, ReadCountLikelihood(data, variant_names=NAMES, **PARAMS)
    )


def _all_four_node_trees() -> list[Tree]:
    trees = {}
    for parents in itertools.product(range(4), repeat=3):
        for mutation_node in itertools.product(range(4), repeat=3):
            try:
                tree = Tree(
                    parent=[-1, *parents],
                    mutation_node=mutation_node,
                    variant_names=NAMES,
                )
            except ValueError:
                continue
            trees[tree.as_key()] = tree
    return list(trees.values())


def test_search_tree_with_cappseq_data_runs_the_mcmc_on_the_joint_score():
    """Same seed, same settings: identical to running `MutationTreeMCMC` on
    `CombinedScore` of the single-cell score (weight 1) and a `CappseqTreeScore` over
    the start tree's variants (weight `cappseq_weight`), with the default moves."""
    model, capp = _model(), _capp_data()
    start = Tree.random(NAMES, rng=np.random.default_rng(3), n_nodes=4)

    result = model.search_tree(
        start,
        n_iterations=200,
        thin=2,
        rng=np.random.default_rng(4),
        capp_data=capp,
        cappseq_weight=0.5,
    )
    direct = MutationTreeMCMC(
        score=CombinedScore(
            terms=[
                SingleCellTreeScore(model.likelihood),
                CappseqTreeScore(capp, NAMES),
            ],
            weights=[1.0, 0.5],
        ),
        moves=MoveSet.default(),
        n_iterations=200,
        thin=2,
    ).run(start, rng=np.random.default_rng(4))

    np.testing.assert_allclose(result.trace, direct.trace)
    assert result.best_tree.as_key() == direct.best_tree.as_key()


def test_search_tree_best_score_includes_the_cappseq_term():
    """The best tree's recorded score is its single-cell log-likelihood plus the
    weighted CAPP-seq score (uniform prior, temperature 1)."""
    model, capp = _model(), _capp_data()
    start = Tree.random(NAMES, rng=np.random.default_rng(3), n_nodes=4)

    result = model.search_tree(
        start,
        n_iterations=100,
        rng=np.random.default_rng(5),
        capp_data=capp,
        cappseq_weight=2.0,
    )

    best = result.best_tree
    expected = model.log_lik(best) + 2.0 * CappseqTreeScore(capp, NAMES)(best)
    assert result.best_log_posterior == pytest.approx(expected, abs=1e-6)


def test_search_tree_is_driven_by_the_cappseq_data_when_cells_carry_no_reads():
    """Single cells without reads can't tell trees apart, so the chain can only find
    the best tree through the CAPP-seq term evaluated inside the loop: its best tree
    reaches the maximum CAPP-seq score over all 4-node trees, which is clearly above
    the start tree's."""
    model, capp = _uninformative_model(), _capp_data()
    cappseq = CappseqTreeScore(capp, NAMES)
    best_possible = max(cappseq(tree) for tree in _all_four_node_trees())
    start = Tree(parent=[-1, 0, 1, 2], mutation_node=[3, 2, 1], variant_names=NAMES)
    assert cappseq(start) < best_possible - 10  # the start is a poor fit

    result = model.search_tree(
        start, n_iterations=500, rng=np.random.default_rng(6), capp_data=capp
    )

    assert cappseq(result.best_tree) == pytest.approx(best_possible, abs=1e-6)


def test_search_tree_with_the_dependent_cappseq_score_runs_the_mcmc_on_it():
    """cappseq_score="dependent": identical to running `MutationTreeMCMC` on
    `CombinedScore` of the single-cell score and a `DependentCappseqTreeScore` (the
    model's single-cell data, the start tree's variants, default settings)."""
    from inscite_py.tree_search import DependentCappseqTreeScore

    model, capp = _model(), _capp_data()
    start = Tree.random(NAMES, rng=np.random.default_rng(3), n_nodes=4)

    result = model.search_tree(
        start,
        n_iterations=15,
        rng=np.random.default_rng(4),
        capp_data=capp,
        cappseq_weight=0.5,
        cappseq_score="dependent",
    )
    direct = MutationTreeMCMC(
        score=CombinedScore(
            terms=[
                SingleCellTreeScore(model.likelihood),
                DependentCappseqTreeScore(capp, model.single_cell_data, NAMES),
            ],
            weights=[1.0, 0.5],
        ),
        moves=MoveSet.default(),
        n_iterations=15,
    ).run(start, rng=np.random.default_rng(4))

    np.testing.assert_allclose(result.trace, direct.trace)
    assert result.best_tree.as_key() == direct.best_tree.as_key()


def test_search_tree_independent_is_the_default_cappseq_score():
    model, capp = _model(), _capp_data()
    start = Tree.random(NAMES, rng=np.random.default_rng(3), n_nodes=4)
    kwargs = {"n_iterations": 50, "capp_data": capp}

    default = model.search_tree(start, rng=np.random.default_rng(4), **kwargs)
    independent = model.search_tree(
        start, rng=np.random.default_rng(4), cappseq_score="independent", **kwargs
    )
    np.testing.assert_allclose(default.trace, independent.trace)


def test_search_tree_no_longer_accepts_profiled():
    """The free-fractions score was renamed to match fit(mode="independent")."""
    with pytest.raises(ValueError, match="cappseq_score"):
        _model().search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            capp_data=_capp_data(),
            cappseq_score="profiled",
        )


def test_search_tree_rejects_an_unknown_cappseq_score():
    with pytest.raises(ValueError, match="cappseq_score"):
        _model().search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            capp_data=_capp_data(),
            cappseq_score="growth",
        )


def test_search_tree_rejects_a_cappseq_score_without_cappseq_data():
    with pytest.raises(ValueError, match="capp_data"):
        _model().search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            cappseq_score="dependent",
        )


def test_search_tree_rejects_a_cappseq_weight_without_cappseq_data():
    with pytest.raises(ValueError, match="capp_data"):
        _model().search_tree(
            _tree(), n_iterations=1, rng=np.random.default_rng(0), cappseq_weight=2.0
        )


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_search_tree_rejects_an_invalid_cappseq_weight(weight):
    with pytest.raises(ValueError, match="cappseq_weight"):
        _model().search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            capp_data=_capp_data(),
            cappseq_weight=weight,
        )


# ---------------------------------------------------------------------------
# Joint search: only clones present at the single-cell time point hold cells
#
# With capp_data, the variants are dated (`variant_first_appearance`: 0 if covered
# in the single cells, else the first CAPP-seq detection), and the single-cell
# term uses `PresentAtTimeZeroAttachment` instead of the uniform prior: clones
# dated after 0 hold no cells.
# ---------------------------------------------------------------------------


def _late_m2_model() -> SingleCellModel:
    """Single cells over m0 and m1 only: m2 isn't measured at the single-cell time
    point (a variant of a later clone)."""
    true_nodes = (0, 1, 2, 2, 1, 0)
    genotype = _tree().genotype_alt[list(true_nodes)][:, :2]
    cells = [f"cell{i}" for i in range(len(true_nodes))]

    def frame(values):
        df = pd.DataFrame(values, columns=list(NAMES[:2]))
        df.insert(0, "cell_ids", cells)
        return df

    data = SingleCellData.from_matrices(
        total_alleles=frame(np.full(genotype.shape, 20)),
        variant_alleles=frame(10 * genotype),
    )
    return SingleCellModel(
        data, ReadCountLikelihood(data, variant_names=NAMES, **PARAMS)
    )


def _late_m2_capp_data(m2_alt=(0, 100)) -> CappseqData:
    """As `_capp_data`, but m2 is first detected at time 1 (by default)."""
    times = {"pseudotime_points": [0.0, 1.0]}
    depth = {name: [2000, 2000] for name in NAMES}
    alt = dict(zip(NAMES, [[500, 500], [300, 200], list(m2_alt)], strict=True))
    return CappseqData.from_matrices(
        total_alleles=pd.DataFrame({**times, **depth}),
        variant_alleles=pd.DataFrame({**times, **alt}),
    )


def test_joint_search_scores_single_cells_over_clones_present_at_time_zero():
    """_tree(): node 3 holds m2, dated 1, so it holds no cells. With no iterations
    and CAPP-seq weight 0, the best log-posterior is the start tree's single-cell
    score under that prior (the uniform tree prior adds 0)."""
    model = _late_m2_model()

    result = model.search_tree(
        _tree(),
        n_iterations=0,
        rng=np.random.default_rng(0),
        capp_data=_late_m2_capp_data(),
        cappseq_weight=0.0,
    )
    masked = ReadCountLikelihood(
        model.single_cell_data,
        variant_names=NAMES,
        **PARAMS,
        attachment_prior=PresentAtTimeZeroAttachment(
            variant_names=NAMES, variant_dates=np.array([0.0, 0.0, 1.0])
        ),
    )

    assert result.best_log_posterior == pytest.approx(
        masked.log_lik(_tree()), rel=0, abs=1e-9
    )
    assert result.best_log_posterior != pytest.approx(
        model.log_lik(_tree()), rel=0, abs=1e-6
    )


def test_search_without_cappseq_data_keeps_the_likelihood_s_prior():
    model = _late_m2_model()

    result = model.search_tree(_tree(), n_iterations=0, rng=np.random.default_rng(0))

    assert result.best_log_posterior == pytest.approx(
        model.log_lik(_tree()), rel=0, abs=1e-9
    )


def test_joint_search_does_not_change_the_model_s_likelihood():
    model = _late_m2_model()
    before = model.log_lik(_tree())

    model.search_tree(
        _tree(),
        n_iterations=5,
        rng=np.random.default_rng(0),
        capp_data=_late_m2_capp_data(),
    )

    assert model.log_lik(_tree()) == before


class _FirstNodeFavoured(AttachmentPrior):
    """Test input: a non-uniform attachment prior."""

    def log_probs(self, tree: Tree) -> np.ndarray:
        weights = np.ones(tree.n_nodes)
        weights[0] = 2.0
        return np.log(weights / weights.sum())


def test_joint_search_rejects_a_likelihood_with_a_non_uniform_attachment_prior():
    """The joint search sets the attachment prior itself; a custom prior would be
    silently replaced."""
    data = _late_m2_model().single_cell_data
    model = SingleCellModel(
        data,
        ReadCountLikelihood(
            data,
            variant_names=NAMES,
            **PARAMS,
            attachment_prior=_FirstNodeFavoured(),
        ),
    )

    with pytest.raises(ValueError, match="attachment_prior"):
        model.search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            capp_data=_late_m2_capp_data(),
        )


def test_joint_search_rejects_a_tree_variant_unsupported_by_either_data_set():
    """m2 is neither in the single cells nor ever detected by CAPP-seq: it can't be
    dated, so no tree over it can be scored."""
    with pytest.raises(ValueError, match=NAMES[2]):
        _late_m2_model().search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            capp_data=_late_m2_capp_data(m2_alt=(0, 0)),
        )


# ---------------------------------------------------------------------------
# Search over the number of nodes: max_subclones
# ---------------------------------------------------------------------------


def _three_node_start() -> Tree:
    """root -> 1 [m0, m1] -> 2 [m2]: splittable and mergeable."""
    return Tree(parent=[-1, 0, 1], mutation_node=[1, 1, 2], variant_names=NAMES)


def test_search_tree_with_max_subclones_runs_the_mcmc_with_split_merge_and_size_prior():
    """Same seed, same settings: identical to running `MutationTreeMCMC` with
    the split and merge moves and `TreeSizePrior(max_subclones)`."""
    model, start = _model(), _three_node_start()

    result = model.search_tree(
        start, n_iterations=200, thin=2, rng=np.random.default_rng(4), max_subclones=3
    )
    direct = MutationTreeMCMC(
        score=SingleCellTreeScore(model.likelihood),
        moves=MoveSet.default(split_merge=True),
        prior=TreeSizePrior(max_subclones=3),
        n_iterations=200,
        thin=2,
    ).run(start, rng=np.random.default_rng(4))

    np.testing.assert_array_equal(result.trace, direct.trace)
    assert result.best_tree.as_key() == direct.best_tree.as_key()
    assert result.proposed["split_node"] > 0
    assert result.proposed["merge_nodes"] > 0


def test_search_tree_with_max_subclones_and_cappseq_data_uses_the_joint_score():
    model, capp, start = _model(), _capp_data(), _three_node_start()

    result = model.search_tree(
        start,
        n_iterations=100,
        rng=np.random.default_rng(5),
        capp_data=capp,
        max_subclones=3,
    )
    direct = MutationTreeMCMC(
        score=CombinedScore(
            terms=[
                SingleCellTreeScore(model.likelihood),
                CappseqTreeScore(capp, NAMES),
            ],
            weights=[1.0, 1.0],
        ),
        moves=MoveSet.default(split_merge=True),
        prior=TreeSizePrior(max_subclones=3),
        n_iterations=100,
    ).run(start, rng=np.random.default_rng(5))

    np.testing.assert_allclose(result.trace, direct.trace)
    assert result.best_tree.as_key() == direct.best_tree.as_key()


def test_search_tree_varies_the_number_of_nodes_up_to_max_subclones():
    """Cells without reads leave the size to the prior: the chain visits both
    allowed sizes and never exceeds max_subclones + 1 nodes (2 subclones here,
    although 3 mutations would allow 3)."""
    result = _uninformative_model().search_tree(
        _three_node_start(),
        n_iterations=400,
        rng=np.random.default_rng(6),
        max_subclones=2,
    )

    sizes = {tree.n_nodes for tree in result.sample_trees()}
    assert sizes == {2, 3}


def test_search_tree_best_score_includes_the_size_prior():
    model = _model()

    result = model.search_tree(
        _three_node_start(),
        n_iterations=100,
        rng=np.random.default_rng(7),
        max_subclones=3,
    )

    best = result.best_tree
    expected = model.log_lik(best) + TreeSizePrior(max_subclones=3).log_prior(best)
    assert result.best_log_posterior == pytest.approx(expected)


def test_search_tree_rejects_a_start_tree_larger_than_max_subclones():
    with pytest.raises(ValueError, match="initial"):
        _model().search_tree(
            _tree(), n_iterations=1, rng=np.random.default_rng(0), max_subclones=2
        )


def test_search_tree_rejects_an_invalid_max_subclones():
    with pytest.raises(ValueError, match="max_subclones"):
        _model().search_tree(
            _tree(), n_iterations=1, rng=np.random.default_rng(0), max_subclones=0
        )


@pytest.mark.parametrize(
    "custom",
    [{"moves": MoveSet.default()}, {"prior": TreeSizePrior(max_subclones=3)}],
    ids=["moves", "prior"],
)
def test_search_tree_rejects_max_subclones_together_with_custom_moves_or_prior(
    custom,
):
    with pytest.raises(ValueError, match="max_subclones"):
        _model().search_tree(
            _tree(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            max_subclones=3,
            **custom,
        )


def test_search_tree_warns_about_size_changing_moves_with_the_uniform_prior(caplog):
    with caplog.at_level(logging.WARNING, logger="inscite_py"):
        _model().search_tree(
            _three_node_start(),
            n_iterations=1,
            rng=np.random.default_rng(0),
            moves=MoveSet.default(split_merge=True),
        )

    assert "TreeSizePrior" in caplog.text


def test_search_tree_does_not_warn_with_a_size_prior_or_fixed_size_moves(caplog):
    model, start = _model(), _three_node_start()

    with caplog.at_level(logging.WARNING, logger="inscite_py"):
        model.search_tree(start, n_iterations=1, rng=np.random.default_rng(0))
        model.search_tree(
            start, n_iterations=1, rng=np.random.default_rng(0), max_subclones=3
        )
        model.search_tree(
            start,
            n_iterations=1,
            rng=np.random.default_rng(0),
            moves=MoveSet.default(split_merge=True),
            prior=TreeSizePrior(max_subclones=3),
        )

    assert "TreeSizePrior" not in caplog.text
