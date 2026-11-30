"""Tests for `inscite_py.tree_search`: tree priors, tree scores and the MCMC.

- `TreePrior` (`UniformTreePrior`: 0) and `TreeScore` are abstract base classes.
  A score can keep state for incremental updates: `initial(tree)` returns
  `(score, state)`, `updated(state, proposal)` returns the proposed tree's
  `(score, state)`; by default both just call the score on the tree.
- `SingleCellTreeScore(likelihood)` is the likelihood's total log-likelihood,
  updated incrementally through `node_log_lik`/`update_node_log_lik`.
- `CappseqTreeScore` is a stub; `CombinedScore` is a weighted sum of scores.
- `MutationTreeMCMC` accepts a proposal with
  `log alpha = (score_new - score_old) / T + (prior_new - prior_old) + log_hastings`
  (`log_acceptance_ratio`), so its stationary distribution is proportional to
  `exp(score / T + log_prior)`.

The detailed-balance check is exact: it builds the sampler's transition matrix
from the enumerated move distributions, `MoveSet.complete` and the sampler's own
`log_acceptance_ratio`, for a non-flat target.
"""

import math

import numpy as np
import pandas as pd
import pytest
from _enumeration import _enumerate

from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet
from inscite_py.tree_search import (
    CappseqTreeScore,
    CombinedScore,
    MutationTreeMCMC,
    SingleCellTreeScore,
    TreePrior,
    TreeScore,
    TreeSearchResult,
    UniformTreePrior,
)
from inscite_py.types import SingleCellData

NAMES = ("chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A")
PARAMS = {
    "error_rate": 0.02,
    "concentration": 4.0,
    "dropout_rate": 0.05,
    "background_rate": 0.05,
}


# ---------------------------------------------------------------------------
# Factories (test inputs)
# ---------------------------------------------------------------------------


class _ToyScore(TreeScore):
    """A non-flat, deterministic score: rewards mutations on the root and
    penalises depth. No state, so it uses the base class's defaults."""

    def __call__(self, tree: Tree) -> float:
        depth = 0
        for v in range(tree.n_nodes):
            node = v
            while node != 0:
                depth += 1
                node = int(tree.parent[node])
        return 0.7 * float((tree.mutation_node == 0).sum()) - 0.3 * depth


class _ToyPrior(TreePrior):
    """A non-flat prior: penalises children of the root."""

    def log_prior(self, tree: Tree) -> float:
        return -0.4 * float((tree.parent[1:] == 0).sum())


def _all_trees(n_nodes: int) -> list[Tree]:
    """Every valid tree with `n_nodes` nodes over the 3 test mutations."""
    import itertools

    trees = {}
    for parents in itertools.product(range(n_nodes), repeat=n_nodes - 1):
        for mutation_node in itertools.product(range(n_nodes), repeat=3):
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


def _clean_data(tree: Tree, true_nodes: list[int]) -> SingleCellData:
    """Noise-free reads: depth 20, 10 supporting reads where the cell's node
    carries the mutation, none elsewhere."""
    genotype = tree.genotype_alt[true_nodes]
    total = np.full(genotype.shape, 20)
    alt = 10 * genotype
    cells = [f"cell{i}" for i in range(len(true_nodes))]

    def frame(values):
        df = pd.DataFrame(values, columns=list(NAMES))
        df.insert(0, "cell_ids", cells)
        return df

    return SingleCellData.from_matrices(
        total_alleles=frame(total), variant_alleles=frame(alt)
    )


def _true_tree() -> Tree:
    """root -> 1 [m0] -> 2 [m1]; 3 [m2] under the root."""
    return Tree(parent=[-1, 0, 1, 0], mutation_node=[1, 2, 3], variant_names=NAMES)


def _single_cell_score() -> SingleCellTreeScore:
    true_nodes = [0, 1, 2, 3] * 6
    data = _clean_data(_true_tree(), true_nodes)
    return SingleCellTreeScore(ReadCountLikelihood(data, variant_names=NAMES, **PARAMS))


# ---------------------------------------------------------------------------
# Priors and scores
# ---------------------------------------------------------------------------


def test_interfaces_cannot_be_instantiated():
    with pytest.raises(TypeError):
        TreePrior()
    with pytest.raises(TypeError):
        TreeScore()


def test_uniform_tree_prior_is_zero():
    assert UniformTreePrior().log_prior(_true_tree()) == 0.0


def test_a_score_without_state_falls_back_to_full_evaluation():
    score, tree = _ToyScore(), _true_tree()
    proposal = MoveSet.default().propose(tree, np.random.default_rng(0))

    assert score.initial(tree) == (score(tree), None)
    assert score.updated(None, proposal) == (score(proposal.tree), None)
    assert score.accept(None, "pending") == "pending"


def test_single_cell_score_is_the_total_log_likelihood():
    score, tree = _single_cell_score(), _true_tree()

    assert score(tree) == pytest.approx(score.likelihood.log_lik(tree))


def test_single_cell_score_updates_incrementally_and_exactly():
    """Along a chain of 200 accepted proposals, every incremental score equals
    a full evaluation of the proposed tree."""
    score, tree = _single_cell_score(), _true_tree()
    moves, rng = MoveSet.default(), np.random.default_rng(1)
    value, state = score.initial(tree)
    assert value == pytest.approx(score(tree))

    for _ in range(200):
        proposal = moves.propose(tree, rng)
        value, pending = score.updated(state, proposal)
        assert value == pytest.approx(score(proposal.tree))
        state = score.accept(state, pending)
        tree = proposal.tree


def test_cappseq_tree_score_is_a_stub():
    with pytest.raises(NotImplementedError):
        CappseqTreeScore()


def test_combined_score_is_the_weighted_sum_and_updates_each_term():
    single_cell, toy = _single_cell_score(), _ToyScore()
    combined = CombinedScore(terms=[single_cell, toy], weights=[1.0, 2.5])
    tree = _true_tree()
    proposal = MoveSet.default().propose(tree, np.random.default_rng(2))

    assert combined(tree) == pytest.approx(single_cell(tree) + 2.5 * toy(tree))
    value, state = combined.initial(tree)
    assert value == pytest.approx(combined(tree))
    value, _ = combined.updated(state, proposal)
    assert value == pytest.approx(combined(proposal.tree))


def test_combined_score_rejects_mismatched_weights():
    with pytest.raises(ValueError, match="weights"):
        CombinedScore(terms=[_ToyScore()], weights=[1.0, 2.0])


# ---------------------------------------------------------------------------
# MutationTreeMCMC: configuration and acceptance
# ---------------------------------------------------------------------------


def _mcmc(**overrides) -> MutationTreeMCMC:
    kwargs = {"score": _ToyScore(), "moves": MoveSet.default(), "n_iterations": 10}
    kwargs.update(overrides)
    return MutationTreeMCMC(**kwargs)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"n_iterations": -1}, "n_iterations"),
        ({"thin": 0}, "thin"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": math.inf}, "temperature"),
    ],
)
def test_mcmc_rejects_invalid_settings(overrides, match):
    with pytest.raises(ValueError, match=match):
        _mcmc(**overrides)


def test_mcmc_defaults_to_a_uniform_prior_and_temperature_one():
    mcmc = _mcmc()

    assert isinstance(mcmc.prior, UniformTreePrior)
    assert mcmc.temperature == 1.0
    assert mcmc.thin == 1


def test_log_acceptance_ratio_combines_score_prior_and_hastings_terms():
    """Distinct values for every term, so a swapped sign or term shows up."""
    mcmc = _mcmc(temperature=2.0)

    result = mcmc.log_acceptance_ratio(
        score_old=-10.0,
        score_new=-7.0,
        log_prior_old=-1.5,
        log_prior_new=-2.25,
        log_hastings=0.4,
    )

    assert result == pytest.approx((-7.0 + 10.0) / 2.0 + (-2.25 + 1.5) + 0.4)


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("n_nodes", [2, 3])
def test_detailed_balance_for_a_non_flat_target(n_nodes, temperature):
    """Exact transition matrix over all trees with `n_nodes` nodes and 3
    mutations, with a non-flat score and prior: pi_i P_ij == pi_j P_ji for
    pi proportional to exp(score / T + log_prior)."""
    mcmc = _mcmc(prior=_ToyPrior(), temperature=temperature)
    moves, score, prior = mcmc.moves, mcmc.score, mcmc.prior
    states = _all_trees(n_nodes)
    index = {tree.as_key(): i for i, tree in enumerate(states)}

    matrix = np.zeros((len(states), len(states)))
    for i, tree in enumerate(states):
        for move in moves.moves:
            if not move.is_applicable(tree):
                continue
            pick = math.exp(moves.log_selection_prob(move.name, tree))
            for key, (probability, proposal) in _enumerate(move, tree).items():
                completed = moves.complete(tree, move.name, proposal)
                log_alpha = mcmc.log_acceptance_ratio(
                    score_old=score(tree),
                    score_new=score(completed.tree),
                    log_prior_old=prior.log_prior(tree),
                    log_prior_new=prior.log_prior(completed.tree),
                    log_hastings=completed.log_hastings,
                )
                matrix[i, index[key]] += (
                    pick * probability * min(1.0, math.exp(log_alpha))
                )

    log_pi = np.array(
        [score(tree) / temperature + prior.log_prior(tree) for tree in states]
    )
    flow = np.exp(log_pi)[:, None] * matrix
    np.testing.assert_allclose(flow, flow.T, rtol=1e-10, atol=1e-14)


# ---------------------------------------------------------------------------
# MutationTreeMCMC.run
# ---------------------------------------------------------------------------


def _run(n_iterations=400, thin=1, seed=0, score=None, start=None) -> TreeSearchResult:
    mcmc = MutationTreeMCMC(
        score=_single_cell_score() if score is None else score,
        moves=MoveSet.default(),
        n_iterations=n_iterations,
        thin=thin,
        prior=_ToyPrior(),
    )
    start = (
        Tree.random(NAMES, rng=np.random.default_rng(99), n_nodes=4)
        if start is None
        else start
    )
    return mcmc.run(start, rng=np.random.default_rng(seed))


def test_run_returns_a_trace_thinned_samples_and_move_statistics():
    result = _run(n_iterations=400, thin=10)

    assert isinstance(result, TreeSearchResult)
    assert len(result.trace) == 40
    assert len(result.samples) == 40
    assert sum(result.proposed.values()) == 400
    for name, accepted in result.accepted.items():
        assert 0 <= accepted <= result.proposed[name]


def test_run_keeps_its_incremental_state_consistent():
    """The final and best log-posteriors equal full evaluations of the final
    and best trees, so the incremental state followed every accepted move."""
    result = _run(n_iterations=400)
    score, prior = _single_cell_score(), _ToyPrior()

    for tree, value in [
        (result.final_tree, result.final_log_posterior),
        (result.best_tree, result.best_log_posterior),
    ]:
        assert value == pytest.approx(score(tree) + prior.log_prior(tree))
    assert result.trace[-1] == pytest.approx(result.final_log_posterior)
    assert result.best_log_posterior >= result.trace.max() - 1e-9


def test_samples_rebuild_to_valid_trees_in_trace_order():
    result = _run(n_iterations=50, thin=5)
    score, prior = _single_cell_score(), _ToyPrior()

    trees = result.sample_trees()

    assert len(trees) == 10
    for tree, value in zip(trees, result.trace, strict=True):
        assert value == pytest.approx(score(tree) + prior.log_prior(tree))


def test_run_is_reproducible_for_a_given_seed():
    a, b = _run(seed=5), _run(seed=5)

    np.testing.assert_array_equal(a.trace, b.trace)
    assert a.final_tree.as_key() == b.final_tree.as_key()


def test_zero_iterations_return_the_start_tree():
    start = _true_tree()

    result = _run(n_iterations=0, start=start)

    assert result.final_tree.as_key() == start.as_key()
    assert result.best_tree.as_key() == start.as_key()
    assert len(result.trace) == 0


def test_mcmc_recovers_the_true_genotypes_from_clean_data():
    """24 cells with noise-free reads from a 4-node tree; starting from a random
    4-node tree, the best tree found has the true set of node genotypes
    (node labels may differ)."""
    result = _run(n_iterations=3000, seed=11)

    def genotypes(tree):
        return {tuple(row) for row in tree.genotype_alt.tolist()}

    assert genotypes(result.best_tree) == genotypes(_true_tree())
