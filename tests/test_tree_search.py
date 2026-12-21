"""Tests for `inscite_py.tree_search`: tree priors, tree scores and the MCMC.

- `TreePrior` (`UniformTreePrior`: 0) and `TreeScore` are abstract base classes.
- `TreeSizePrior(max_subclones, size_weights=None)`: an explicit prior on the
  number of subclones k = n_nodes - 1, P(k) proportional to `size_weights[k - 1]`
  on 1..max_subclones (uniform by default), spread evenly over the trees of
  that size: `log P(k) - log_tree_count(n_nodes, n_mutations)`.
  `log_tree_count` is the log of the number of trees up to renumbering of the
  non-root nodes, n ** (n - 2) * S(M + 1, n) (root may carry mutations,
  non-root nodes non-empty), with M the tree's included mutations.
  A score can keep state for incremental updates: `initial(tree)` returns
  `(score, state)`, `updated(state, proposal)` returns the proposed tree's
  `(score, state)`; by default both just call the score on the tree.
- `SingleCellTreeScore(likelihood)` is the likelihood's total log-likelihood,
  updated incrementally through `node_log_lik`/`update_node_log_lik`.
- `CappseqTreeScore(capp_data, variant_names)` scores a tree on CAPP-seq data:
  the CAPP-seq binomial log-likelihood (as in `CappseqModel`), maximised over
  free clone fractions at each time point (no growth model). The maximiser is
  `profile_clone_fractions`; its tests check the maximum, not how it is found.
- `DependentCappseqTreeScore(capp_data, single_cell_data, variant_names)` scores a
  tree by the dependent (growth-model) CAPP-seq fit on it, with the clones dated
  from the tree (variants dated once, at construction); cached by tree, fixed seed.
- `CombinedScore` is a weighted sum of scores.
- `MutationTreeMCMC` accepts a proposal with
  `log alpha = (score_new - score_old) / T + (prior_new - prior_old) + log_hastings`
  (`log_acceptance_ratio`), so its stationary distribution is proportional to
  `exp(score / T + log_prior)`.

The detailed-balance check is exact: it builds the sampler's transition matrix
from the enumerated move distributions, `MoveSet.complete` and the sampler's own
`log_acceptance_ratio`, for a non-flat target.
"""

import itertools
import logging
import math

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from _enumeration import _enumerate
from scipy.stats import binom

from inscite_py.model import CappseqModel
from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_moves import MergeNodes, MoveSet, Proposal, SplitNode
from inscite_py.tree_search import (
    CappseqTreeScore,
    CombinedScore,
    MutationTreeMCMC,
    SingleCellTreeScore,
    TreePrior,
    TreeScore,
    TreeSearchResult,
    TreeSizePrior,
    UniformTreePrior,
    log_tree_count,
    profile_clone_fractions,
)
from inscite_py.tree_structure import TreeToStructure
from inscite_py.types import CappseqData, ClonalEvolution, SingleCellData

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


# ---------------------------------------------------------------------------
# CAPP-seq score: free clone fractions (the independent model)
# ---------------------------------------------------------------------------

EPS = 1e-7  # CappseqModel's VAF scaling, p -> p (1 - 2 eps) + eps


def _capp(alt, depth, names=NAMES) -> CappseqData:
    """CAPP-seq data with reads `alt` out of `depth`, both (n_timepoints, n_variants)
    over `names`; time points 0, 1, 2, ..."""
    alt, depth = np.asarray(alt), np.asarray(depth)
    times = {"pseudotime_points": np.arange(alt.shape[0], dtype=float)}

    def frame(values):
        return pd.DataFrame({**times, **dict(zip(names, values.T, strict=True))})

    return CappseqData.from_matrices(
        total_alleles=frame(depth), variant_alleles=frame(alt), reference_genome="hg38"
    )


def _reference_log_lik(clone_vafs, fractions, alt, depth) -> float:
    """The CAPP-seq log-likelihood written out with scipy: expected VAF per time point
    and variant `fractions.T @ clone_vafs`, scaled like CappseqModel's, binomial
    log-pmf, zero depth contributing 0."""
    p = np.asarray(fractions).T @ np.asarray(clone_vafs) * (1 - 2 * EPS) + EPS
    alt, depth = np.asarray(alt), np.asarray(depth)
    return float(np.where(depth > 0, binom.logpmf(alt, depth, p), 0.0).sum())


def _simplex_grid(n_clones: int, steps: int) -> np.ndarray:
    """All fraction vectors with entries in multiples of 1/steps: (n_points, n_clones)."""
    points = [
        c
        for c in itertools.product(range(steps + 1), repeat=n_clones - 1)
        if sum(c) <= steps
    ]
    head = np.array(points, dtype=float) / steps
    return np.column_stack([head, 1 - head.sum(axis=1)])


def _grid_max(clone_vafs, alt, depth, steps=100) -> float:
    """Brute-force maximum over a fraction grid, separately per time point."""
    grid = _simplex_grid(len(clone_vafs), steps)
    p = grid @ np.asarray(clone_vafs) * (1 - 2 * EPS) + EPS  # (n_points, n_variants)
    alt, depth = np.asarray(alt), np.asarray(depth)
    total = 0.0
    for t in range(alt.shape[0]):
        per_point = np.where(depth[t] > 0, binom.logpmf(alt[t], depth[t], p), 0.0)
        total += float(per_point.sum(axis=1).max())
    return total


def _random_problem(seed: int):
    """3 clones, 4 variants, 2 time points; clone VAFs in {0, 0.5}, random reads."""
    rng = np.random.default_rng(seed)
    clone_vafs = rng.choice([0.0, 0.5], size=(3, 4))
    clone_vafs[0] = 0.0
    depth = rng.integers(20, 200, size=(2, 4))
    alt = rng.binomial(depth, rng.uniform(0.0, 0.5, size=(2, 4)))
    return clone_vafs, alt, depth


def _assert_on_simplex(fractions, shape):
    assert fractions.shape == shape
    assert np.all(fractions >= 0)
    np.testing.assert_allclose(fractions.sum(axis=0), 1.0, atol=1e-9)


# --- the maximiser --------------------------------------------------------


def test_profile_matches_the_closed_form_for_two_clones():
    """Clone VAFs 0 and 0.5, one variant, 30 of 100 reads: the maximum is at an
    expected VAF of 0.3, i.e. the binomial log-pmf at its own MLE."""
    value, fractions = profile_clone_fractions(
        np.array([[0.0], [0.5]]), np.array([[30]]), np.array([[100]])
    )

    assert value == pytest.approx(binom.logpmf(30, 100, 0.3), abs=1e-6)
    f1 = (0.3 - EPS) / (0.5 * (1 - 2 * EPS))
    np.testing.assert_allclose(fractions[:, 0], [1 - f1, f1], atol=1e-4)


def test_profile_stops_at_the_boundary_when_the_data_lie_outside():
    """80 of 100 reads can't be reached with clone VAFs 0 and 0.5: all weight goes
    to the 0.5 clone."""
    value, fractions = profile_clone_fractions(
        np.array([[0.0], [0.5]]), np.array([[80]]), np.array([[100]])
    )

    assert value == pytest.approx(binom.logpmf(80, 100, 0.5), abs=1e-6)
    np.testing.assert_allclose(fractions[:, 0], [0.0, 1.0], atol=1e-4)


@pytest.mark.parametrize("seed", range(4))
def test_profile_reaches_the_brute_force_maximum(seed):
    """At least as high as the best point of a 0.01 fraction grid, and exactly the
    likelihood of the fractions it returns, which lie on the simplex."""
    clone_vafs, alt, depth = _random_problem(seed)

    value, fractions = profile_clone_fractions(clone_vafs, alt, depth)

    _assert_on_simplex(fractions, (3, 2))
    assert value == pytest.approx(
        _reference_log_lik(clone_vafs, fractions, alt, depth), abs=1e-9
    )
    assert value >= _grid_max(clone_vafs, alt, depth) - 1e-6


def test_profile_with_one_clone_is_the_fixed_fraction_likelihood():
    clone_vafs = np.array([[0.5, 0.0, 0.5]])
    alt, depth = np.array([[40, 3, 55], [48, 0, 52]]), np.array([[100, 90, 110]] * 2)

    value, fractions = profile_clone_fractions(clone_vafs, alt, depth)

    np.testing.assert_array_equal(fractions, np.ones((1, 2)))
    assert value == pytest.approx(
        _reference_log_lik(clone_vafs, np.ones((1, 2)), alt, depth), abs=1e-9
    )


def test_profile_ignores_entries_with_zero_depth():
    """A variant with zero depth everywhere, and a zero-depth entry, add nothing."""
    clone_vafs, alt, depth = _random_problem(0)
    value, _ = profile_clone_fractions(clone_vafs, alt, depth)

    padded_vafs = np.column_stack([clone_vafs, [0.0, 0.5, 0.5]])
    padded_alt = np.column_stack([alt, [0, 0]])
    padded_depth = np.column_stack([depth, [0, 0]])
    padded, _ = profile_clone_fractions(padded_vafs, padded_alt, padded_depth)
    assert padded == pytest.approx(value, abs=1e-9)

    depth_one_off, alt_one_off = depth.copy(), alt.copy()
    depth_one_off[1, 2], alt_one_off[1, 2] = 0, 0
    reduced, fractions = profile_clone_fractions(clone_vafs, alt_one_off, depth_one_off)
    assert reduced == pytest.approx(
        _reference_log_lik(clone_vafs, fractions, alt_one_off, depth_one_off),
        abs=1e-9,
    )


def test_profile_warm_start_reaches_the_same_maximum():
    clone_vafs, alt, depth = _random_problem(2)
    cold, _ = profile_clone_fractions(clone_vafs, alt, depth)

    start = np.random.default_rng(5).dirichlet(np.ones(3), size=2).T
    warm, _ = profile_clone_fractions(clone_vafs, alt, depth, initial=start)

    assert warm == pytest.approx(cold, abs=1e-6)


@pytest.mark.parametrize(
    "layer, value, match",
    [
        ("alt", np.nan, "finite"),
        ("alt", np.inf, "finite"),
        ("depth", np.inf, "finite"),
        ("alt", -1, "non-negative"),
        ("depth", -1, "non-negative"),
        ("alt", 10_000, "exceed"),
    ],
)
def test_profile_rejects_invalid_read_counts(layer, value, match):
    """At a covered entry (depth > 0), a NaN alt count would otherwise be read as 0
    alt reads, i.e. as reference-only evidence."""
    clone_vafs, alt, depth = _random_problem(0)
    alt, depth = alt.astype(float), depth.astype(float)
    (alt if layer == "alt" else depth)[1, 2] = value
    with pytest.raises(ValueError, match=match):
        profile_clone_fractions(clone_vafs, alt, depth)


def test_profile_treats_missing_depth_like_zero_depth():
    """Missing depth (NaN) means not observed, as documented: that entry contributes
    0 whatever its alt count, exactly as with zero depth."""
    clone_vafs, alt, depth = _random_problem(0)
    zero_alt, zero_depth = alt.copy(), depth.copy()
    zero_alt[1, 2], zero_depth[1, 2] = 0, 0
    expected, _ = profile_clone_fractions(clone_vafs, zero_alt, zero_depth)

    missing_alt, missing_depth = alt.astype(float), depth.astype(float)
    missing_alt[1, 2], missing_depth[1, 2] = np.nan, np.nan
    value, _ = profile_clone_fractions(clone_vafs, missing_alt, missing_depth)

    assert value == pytest.approx(expected, abs=1e-9)


def test_profile_rejects_a_start_of_the_wrong_shape():
    clone_vafs, alt, depth = _random_problem(0)
    with pytest.raises(ValueError, match="initial"):
        profile_clone_fractions(clone_vafs, alt, depth, initial=np.ones((2, 2)) / 2)


# --- the tree score -------------------------------------------------------


def _capp_reads() -> CappseqData:
    """Reads for NAMES at 3 time points, deep enough to be informative."""
    alt = np.array([[45, 20, 30], [30, 10, 40], [12, 4, 50]])
    depth = np.array([[200, 180, 220], [210, 190, 200], [190, 200, 210]])
    return _capp(alt, depth)


def _cappseq_score(capp=None, names=NAMES, **kwargs) -> CappseqTreeScore:
    return CappseqTreeScore(
        capp if capp is not None else _capp_reads(), names, **kwargs
    )


def test_cappseq_score_equals_cappseq_models_likelihood_at_its_fractions():
    """The score is CappseqModel's own (independent-mode) log-likelihood of the tree's
    clonal structure at the returned fractions."""
    capp, tree = _capp_reads(), _true_tree()
    value, fractions = _cappseq_score(capp).profile(tree)

    _assert_on_simplex(fractions, (tree.n_nodes, 3))
    structure = TreeToStructure(capp)(tree)
    evolution = ClonalEvolution(
        clonal_fractions=jnp.asarray(fractions),
        pseudotime_points=jnp.asarray([0.0, 1.0, 2.0]),
    )
    objective = CappseqModel(capp, structure).independent_vaf_objective(evolution)
    assert value == pytest.approx(-float(objective), rel=1e-5)
    assert _cappseq_score(capp)(tree) == value


def test_cappseq_score_reaches_the_brute_force_maximum():
    capp, tree = _capp_reads(), _true_tree()
    alt = np.asarray(capp.data.layers["variant_alleles"])
    depth = np.asarray(capp.data.layers["total_alleles"])

    value = _cappseq_score(capp)(tree)

    assert value >= _grid_max(tree.genotype_alt / 2, alt, depth, steps=30) - 1e-6


def test_cappseq_score_of_a_single_node_tree_is_the_heterozygous_likelihood():
    """All mutations on the root: one clone with VAF 0.5 everywhere."""
    capp = _capp_reads()
    tree = Tree(parent=[-1], mutation_node=[0, 0, 0], variant_names=NAMES)
    alt = np.asarray(capp.data.layers["variant_alleles"])
    depth = np.asarray(capp.data.layers["total_alleles"])

    assert _cappseq_score(capp)(tree) == pytest.approx(
        _reference_log_lik(np.full((1, 3), 0.5), np.ones((1, 3)), alt, depth),
        abs=1e-9,
    )


def test_cappseq_score_follows_the_tree_variants_not_the_data_order():
    """The data's variant order and extra CAPP-seq-only variants don't matter."""
    tree = _true_tree()
    alt = np.array([[45, 20, 30], [30, 10, 40], [12, 4, 50]])
    depth = np.array([[200, 180, 220], [210, 190, 200], [190, 200, 210]])
    reference = _cappseq_score(_capp(alt, depth))(tree)

    reordered = _capp(alt[:, ::-1], depth[:, ::-1], names=NAMES[::-1])
    assert _cappseq_score(reordered)(tree) == pytest.approx(reference, abs=1e-9)

    extra_names = (*NAMES, "chr5:10:A/T")
    with_extra = _capp(
        np.column_stack([alt, [90, 90, 90]]),
        np.column_stack([depth, [100, 100, 100]]),
        names=extra_names,
    )
    assert _cappseq_score(with_extra)(tree) == pytest.approx(reference, abs=1e-9)


def test_cappseq_score_ignores_tree_variants_the_data_lack_and_warns(caplog):
    """A tree variant missing from the CAPP-seq data contributes nothing, like a
    variant with zero depth; the warning names it once, at construction."""
    missing = "chr7:70:C/G"
    names = (*NAMES, missing)
    tree = Tree(parent=[-1, 0, 1, 0], mutation_node=[1, 2, 3, 2], variant_names=names)
    alt = np.array([[45, 20, 30], [30, 10, 40], [12, 4, 50]])
    depth = np.array([[200, 180, 220], [210, 190, 200], [190, 200, 210]])

    with caplog.at_level(logging.WARNING, logger="inscite_py"):
        score = _cappseq_score(_capp(alt, depth), names=names)
    assert missing in caplog.text
    assert not any(n in caplog.text for n in NAMES)
    caplog.clear()

    zero_depth = _capp(
        np.column_stack([alt, [0, 0, 0]]),
        np.column_stack([depth, [0, 0, 0]]),
        names=names,
    )
    expected = _cappseq_score(zero_depth, names=names)(tree)
    assert score(tree) == pytest.approx(expected, abs=1e-9)
    assert missing not in caplog.text  # scoring doesn't warn again


def test_cappseq_score_rejects_a_tree_over_other_variants():
    other = Tree(
        parent=[-1, 0, 1, 0], mutation_node=[1, 2, 3], variant_names=NAMES[::-1]
    )
    with pytest.raises(ValueError, match="variant_names"):
        _cappseq_score()(other)


def test_cappseq_score_needs_a_shared_variant():
    data = _capp(np.array([[5]]), np.array([[50]]), names=("chr9:9:A/C",))
    with pytest.raises(ValueError, match="shared"):
        CappseqTreeScore(data, NAMES)


def test_cappseq_score_rejects_a_negative_cache_size():
    with pytest.raises(ValueError, match="cache_size"):
        _cappseq_score(cache_size=-1)


def test_cappseq_score_updates_along_a_chain_agree_with_cold_evaluations():
    """Along a chain of 100 accepted proposals, every warm-started incremental score
    equals a cold evaluation (no cache) of the proposed tree, up to the tolerance."""
    score, cold = _cappseq_score(), _cappseq_score(cache_size=0)
    tree = _true_tree()
    value, state = score.initial(tree)
    assert value == pytest.approx(cold(tree), abs=1e-6)

    moves, rng = MoveSet.default(), np.random.default_rng(3)
    for _ in range(100):
        proposal = moves.propose(tree, rng)
        value, pending = score.updated(state, proposal)
        assert value == pytest.approx(cold(proposal.tree), abs=1e-6)
        state = score.accept(state, pending)
        tree = proposal.tree


def _with_split_merge() -> MoveSet:
    default = MoveSet.default()
    return MoveSet(
        moves=[*default.moves, SplitNode(), MergeNodes()],
        weights=[*default.weights, 1.0, 1.0],
    )


def test_cappseq_score_updates_agree_with_cold_evaluations_when_the_node_count_changes():
    """As above, with split and merge in the move set: a warm start from a tree
    with another number of nodes must not leak into the proposed tree's score."""
    score, cold = _cappseq_score(), _cappseq_score(cache_size=0)
    tree = _true_tree()
    _, state = score.initial(tree)

    moves, rng = _with_split_merge(), np.random.default_rng(5)
    sizes = {tree.n_nodes}
    for _ in range(100):
        proposal = moves.propose(tree, rng)
        value, pending = score.updated(state, proposal)
        assert value == pytest.approx(cold(proposal.tree), abs=1e-6)
        state = score.accept(state, pending)
        tree = proposal.tree
        sizes.add(tree.n_nodes)
    assert len(sizes) > 1


def test_cappseq_score_returns_the_cached_value_for_a_revisited_tree():
    """Revisiting a tree gives exactly the same value, whatever the warm start,
    so a tree's score doesn't depend on the path the chain took to it."""
    score, tree = _cappseq_score(), _true_tree()
    first, state = score.initial(tree)

    moves, rng = MoveSet.default(), np.random.default_rng(4)
    for _ in range(20):
        proposal = moves.propose(tree, rng)
        _, pending = score.updated(state, proposal)
        state, tree = score.accept(state, pending), proposal.tree

    back = Proposal(
        tree=_true_tree(),
        log_q_forward=0.0,
        log_q_reverse=0.0,
        changed_nodes=np.arange(_true_tree().n_nodes),
    )
    assert score.updated(state, back)[0] == first
    assert score(_true_tree()) == first


def _expected_reads(tree: Tree, fractions: np.ndarray, depth: int) -> CappseqData:
    """Noise-free reads: `depth` reads, alt = depth x the expected VAF (exact
    integers for the fractions used below)."""
    vaf = fractions.T @ (tree.genotype_alt / 2)
    alt = np.rint(depth * vaf).astype(int)
    np.testing.assert_allclose(alt, depth * vaf)  # the test's input is exact
    return _capp(alt, np.full(alt.shape, depth))


def test_cappseq_score_ranks_the_true_tree_highest():
    """Noise-free deep reads from the true tree: no 4-node tree over the 3
    mutations scores higher (CAPP-seq alone can't tell some trees apart, so ties are
    allowed), and a tree with two mutations' order swapped scores clearly lower."""
    true = _true_tree()
    fractions = np.array([[0.1, 0.4], [0.2, 0.3], [0.3, 0.2], [0.4, 0.1]])
    score = _cappseq_score(_expected_reads(true, fractions, depth=2000), cache_size=0)

    true_value = score(true)
    assert all(score(t) <= true_value + 1e-6 for t in _all_trees(4))

    swapped = Tree(parent=[-1, 0, 1, 0], mutation_node=[2, 1, 3], variant_names=NAMES)
    assert score(swapped) < true_value - 10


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
# CAPP-seq score: dependent (growth-model) fit
#
# DependentCappseqTreeScore(capp_data, single_cell_data, variant_names, *,
# min_vaf=0.0, min_reads=0, n_restarts=1, random_seed=0, cache_size=128) scores a
# tree by the dependent CAPP-seq fit: -nll of CappseqModel(...).fit(
# mode="dependent", fix_initial_timepoint=False) on the tree's structure
# (TreeToStructure over the CAPP-seq data), with the clones dated from the tree.
# The variants are dated once, at construction (variant_first_appearance); each
# tree only groups the dates by node (clone_first_appearance). Fixed seed and a
# cache by tree make the score a deterministic function of the tree.
# ---------------------------------------------------------------------------

DEP_NAMES = ("chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A")
DEP_TIMES = (0.0, 1.0, 2.0)


def _dep_tree() -> Tree:
    """root -> 1 [m0] -> 2 [m1]; 3 [m2] under the root."""
    return Tree(parent=[-1, 0, 1, 0], mutation_node=[1, 2, 3], variant_names=DEP_NAMES)


def _dep_capp(
    extra: str | None = None, m2_reads=(0, 0, 80), times=DEP_TIMES
) -> CappseqData:
    """m0 detected from t=0, m1 from t=1, m2 from t=2 (all at depth 4000); with
    ``extra``, one more variant the trees don't carry."""
    alt = {
        DEP_NAMES[0]: [300, 350, 400],
        DEP_NAMES[1]: [0, 60, 150],
        DEP_NAMES[2]: list(m2_reads),
    }
    if extra is not None:
        alt[extra] = [100, 100, 100]
    times = {"pseudotime_points": list(times)}
    return CappseqData.from_matrices(
        total_alleles=pd.DataFrame({**times, **{n: [4000] * 3 for n in alt}}),
        variant_alleles=pd.DataFrame({**times, **alt}),
    )


def _dep_sc(*covered: str) -> SingleCellData:
    """Single-cell data covering ``covered`` (depth 20 in two cells)."""
    names = list(covered) or ["chr9:900:T/C"]

    def frame(value):
        df = pd.DataFrame([[value] * len(names)] * 2, columns=names)
        df.insert(0, "cell_ids", ["cell0", "cell1"])
        return df

    return SingleCellData.from_matrices(
        total_alleles=frame(20), variant_alleles=frame(0)
    )


def _dep_score(capp=None, sc=None, **kwargs):
    from inscite_py.tree_search import DependentCappseqTreeScore

    return DependentCappseqTreeScore(
        _dep_capp() if capp is None else capp,
        _dep_sc(DEP_NAMES[0]) if sc is None else sc,
        DEP_NAMES,
        **kwargs,
    )


def _reference_dependent_fit(tree, capp, appearance, n_restarts=1, random_seed=0):
    structure = TreeToStructure(capp)(tree)
    _, result = CappseqModel(capp, structure).fit(
        mode="dependent",
        fix_initial_timepoint=False,
        clone_first_appearance=jnp.asarray(appearance),
        n_restarts=n_restarts,
        random_seed=random_seed,
    )
    return -float(result.fun)


def test_dependent_score_is_minus_the_dependent_fits_negative_log_likelihood():
    """m0 is covered in the single cells (date 0); m1 and m2 are dated by their
    first CAPP-seq detection (1 and 2). Node dates: [0, 0, 1, 2]."""
    tree = _dep_tree()
    expected = _reference_dependent_fit(tree, _dep_capp(), [0.0, 0.0, 1.0, 2.0])
    assert _dep_score()(tree) == pytest.approx(expected, rel=1e-9)


def test_dependent_score_uses_the_detection_thresholds():
    """With min_reads=100, m1 is first detected at t=2 (60 < 100 at t=1) and m2
    never (80 < 100): m2 can then only be excluded from the tree."""
    tree = Tree(parent=[-1, 0, 1], mutation_node=[1, 2, -1], variant_names=DEP_NAMES)
    expected = _reference_dependent_fit(tree, _dep_capp(), [0.0, 0.0, 2.0])
    assert _dep_score(min_reads=100)(tree) == pytest.approx(expected, rel=1e-9)
    with pytest.raises(ValueError, match=DEP_NAMES[2]):
        _dep_score(min_reads=100)(_dep_tree())


def test_dependent_score_passes_restarts_and_seed_to_the_fit():
    tree = _dep_tree()
    expected = _reference_dependent_fit(
        tree, _dep_capp(), [0.0, 0.0, 1.0, 2.0], n_restarts=3, random_seed=7
    )
    score = _dep_score(n_restarts=3, random_seed=7)
    assert score(tree) == pytest.approx(expected, rel=1e-9)


def test_dependent_score_is_a_deterministic_function_of_the_tree():
    tree = _dep_tree()
    assert _dep_score(cache_size=0)(tree) == _dep_score(cache_size=0)(tree)


def test_dependent_score_dates_the_variants_once_at_construction(monkeypatch):
    import inscite_py.tree_search as tree_search_module

    calls = []
    original = tree_search_module.variant_first_appearance

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tree_search_module, "variant_first_appearance", counting)
    score = _dep_score(cache_size=0)
    assert len(calls) == 1
    score(_dep_tree())
    score(Tree(parent=[-1, 0, 0], mutation_node=[1, 2, 2], variant_names=DEP_NAMES))
    assert len(calls) == 1


@pytest.mark.parametrize(("cache_size", "expected_fits"), [(128, 1), (0, 2)])
def test_dependent_score_caches_fits_by_tree(monkeypatch, cache_size, expected_fits):
    calls = []
    original = CappseqModel.fit

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CappseqModel, "fit", counting)
    score = _dep_score(cache_size=cache_size)
    first = score(_dep_tree())
    assert score(_dep_tree()) == first
    assert len(calls) == expected_fits


def test_dependent_score_incremental_interface_matches_the_full_score():
    score = _dep_score()
    tree = _dep_tree()
    other = Tree(parent=[-1, 0, 0], mutation_node=[1, 2, 2], variant_names=DEP_NAMES)
    value, state = score.initial(tree)
    assert value == score(tree)
    proposal = Proposal(
        tree=other, log_q_forward=0.0, log_q_reverse=0.0, changed_nodes=np.array([1])
    )
    proposed, _ = score.updated(state, proposal)
    assert proposed == score(other)


def test_dependent_score_ignores_cappseq_variants_the_trees_lack():
    tree = _dep_tree()
    with_extra = _dep_score(capp=_dep_capp(extra="chr2:500:T/G"))
    assert with_extra(tree) == pytest.approx(_dep_score()(tree), rel=1e-9)


def test_dependent_score_raises_for_a_tree_variant_unsupported_by_data():
    """m2 is neither covered in the single cells nor detected by CAPP-seq."""
    with pytest.raises(ValueError, match=DEP_NAMES[2]):
        _dep_score(capp=_dep_capp(m2_reads=(0, 0, 0)))(_dep_tree())


def test_dependent_score_needs_cappseq_time_zero():
    with pytest.raises(ValueError, match="0"):
        _dep_score(capp=_dep_capp(times=(1.0, 2.0, 3.0)))


def test_dependent_score_rejects_a_tree_over_other_variants():
    other = Tree(parent=[-1, 0], mutation_node=[1, 1, 1], variant_names=DEP_NAMES[::-1])
    with pytest.raises(ValueError, match="variant_names"):
        _dep_score()(other)


def test_dependent_score_rejects_a_negative_cache_size():
    with pytest.raises(ValueError, match="cache_size"):
        _dep_score(cache_size=-1)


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
# TreeSizePrior
# ---------------------------------------------------------------------------


def _n_biological_trees(n_nodes: int, n_mutations: int) -> int:
    """Brute force: valid `Tree` arrays with these sizes, divided by the
    (n_nodes - 1)! numberings of the non-root nodes."""
    names = tuple(f"chr2:{i + 1}:C/T" for i in range(n_mutations))
    count = 0
    for parents in itertools.product(range(n_nodes), repeat=n_nodes - 1):
        for mutation_node in itertools.product(range(n_nodes), repeat=n_mutations):
            try:
                Tree(
                    parent=[-1, *parents],
                    mutation_node=mutation_node,
                    variant_names=names,
                )
            except ValueError:
                continue
            count += 1
    assert count % math.factorial(n_nodes - 1) == 0
    return count // math.factorial(n_nodes - 1)


def _stirling2(n: int, k: int) -> int:
    """Stirling number of the second kind, exactly (inclusion-exclusion)."""
    return sum(
        (-1) ** (k - j) * math.comb(k, j) * j**n for j in range(k + 1)
    ) // math.factorial(k)


@pytest.mark.parametrize(
    ("n_nodes", "n_mutations"),
    [(1, 1), (1, 3), (2, 1), (2, 3), (3, 2), (3, 3), (4, 3), (3, 4), (4, 4)],
)
def test_log_tree_count_matches_brute_force_enumeration(n_nodes, n_mutations):
    assert log_tree_count(n_nodes, n_mutations) == pytest.approx(
        math.log(_n_biological_trees(n_nodes, n_mutations))
    )


@pytest.mark.parametrize(
    ("n_nodes", "n_mutations"), [(2, 250), (10, 250), (60, 250), (251, 250), (40, 100)]
)
def test_log_tree_count_matches_the_closed_form_at_realistic_sizes(
    n_nodes, n_mutations
):
    exact = n_nodes ** (n_nodes - 2) * _stirling2(n_mutations + 1, n_nodes)

    assert log_tree_count(n_nodes, n_mutations) == pytest.approx(
        math.log(exact), rel=1e-12
    )


def test_log_tree_count_is_minus_infinity_without_room_for_non_empty_nodes():
    """More non-root nodes than mutations: no valid tree."""
    assert log_tree_count(5, 3) == -math.inf


def _tree_with(n_nodes: int) -> Tree:
    """A chain over the 3 test mutations with `n_nodes` nodes (1-4); the
    mutations not needed for the non-root nodes sit on the root."""
    return Tree(
        parent=[-1, *range(n_nodes - 1)],
        mutation_node=[
            min(i + 1, n_nodes - 1) if i < n_nodes - 1 else 0 for i in range(3)
        ],
        variant_names=NAMES,
    )


@pytest.mark.parametrize("n_nodes", [2, 3, 4])
def test_uniform_size_prior_is_minus_the_log_tree_count_up_to_a_constant(n_nodes):
    prior = TreeSizePrior(max_subclones=3)

    assert prior.log_prior(_tree_with(n_nodes)) == pytest.approx(
        -math.log(3) - log_tree_count(n_nodes, 3)
    )


def test_size_weights_set_the_prior_on_the_number_of_subclones():
    prior = TreeSizePrior(max_subclones=3, size_weights=[1.0, 3.0, 0.5])

    for n_nodes, weight in [(2, 1.0), (3, 3.0), (4, 0.5)]:
        assert prior.log_prior(_tree_with(n_nodes)) == pytest.approx(
            math.log(weight / 4.5) - log_tree_count(n_nodes, 3)
        )


def test_trees_above_the_maximal_size_or_without_subclones_are_impossible():
    prior = TreeSizePrior(max_subclones=2)

    assert prior.log_prior(_tree_with(4)) == -math.inf
    assert prior.log_prior(_tree_with(1)) == -math.inf
    assert math.isfinite(prior.log_prior(_tree_with(3)))


def test_a_zero_weight_makes_that_size_impossible():
    prior = TreeSizePrior(max_subclones=3, size_weights=[1.0, 0.0, 1.0])

    assert prior.log_prior(_tree_with(3)) == -math.inf


def test_excluded_mutations_are_not_counted():
    """The count uses the tree's included mutations only."""
    tree = Tree(parent=[-1, 0, 1], mutation_node=[1, 2, -1], variant_names=NAMES)

    assert TreeSizePrior(max_subclones=3).log_prior(tree) == pytest.approx(
        -math.log(3) - log_tree_count(3, 2)
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_subclones": 0}, "max_subclones"),
        ({"max_subclones": 2, "size_weights": [1.0]}, "size_weights"),
        ({"max_subclones": 2, "size_weights": [1.0, -1.0]}, "size_weights"),
        ({"max_subclones": 2, "size_weights": [0.0, 0.0]}, "size_weights"),
        ({"max_subclones": 2, "size_weights": [1.0, math.nan]}, "size_weights"),
        ({"max_subclones": 2, "size_weights": [1.0, math.inf]}, "size_weights"),
    ],
)
def test_tree_size_prior_rejects_invalid_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TreeSizePrior(**kwargs)


class _FlatScore(TreeScore):
    """No data: every tree scores 0."""

    def __call__(self, tree: Tree) -> float:
        return 0.0


def _with_split_merge_moves() -> MoveSet:
    default = MoveSet.default()
    return MoveSet(
        moves=[*default.moves, SplitNode(), MergeNodes()],
        weights=[*default.weights, 1.0, 1.0],
    )


def _stationary_size_distribution(prior: TreePrior) -> dict[int, float]:
    """Exact: the sampler's transition matrix over all trees with 1-4 nodes and
    3 mutations (flat score, `prior`, split and merge included), its stationary
    distribution, summed by number of subclones."""
    mcmc = MutationTreeMCMC(
        score=_FlatScore(), moves=_with_split_merge_moves(), n_iterations=1, prior=prior
    )
    moves = mcmc.moves
    states = [tree for n in (1, 2, 3, 4) for tree in _all_trees(n)]
    index = {tree.as_key(): i for i, tree in enumerate(states)}
    log_prior = [prior.log_prior(tree) for tree in states]

    matrix = np.zeros((len(states), len(states)))
    for i, tree in enumerate(states):
        if log_prior[i] == -math.inf:
            continue  # never visited; its row doesn't matter
        for move in moves.moves:
            if not move.is_applicable(tree):
                continue
            pick = math.exp(moves.log_selection_prob(move.name, tree))
            for key, (probability, proposal) in _enumerate(move, tree).items():
                completed = moves.complete(tree, move.name, proposal)
                log_alpha = mcmc.log_acceptance_ratio(
                    score_old=0.0,
                    score_new=0.0,
                    log_prior_old=log_prior[i],
                    log_prior_new=log_prior[index[key]],
                    log_hastings=completed.log_hastings,
                )
                matrix[i, index[key]] += (
                    pick * probability * min(1.0, math.exp(log_alpha))
                )
    matrix[np.diag_indices_from(matrix)] = 1.0 - matrix.sum(axis=1)

    start = np.array([0.0 if lp == -math.inf else 1.0 for lp in log_prior])
    pi = start / start.sum()
    for _ in range(20_000):  # power iteration from the allowed trees
        pi = pi @ matrix
    sizes: dict[int, float] = {}
    for tree, mass in zip(states, pi, strict=True):
        sizes[tree.n_nodes - 1] = sizes.get(tree.n_nodes - 1, 0.0) + mass
    return sizes


@pytest.mark.parametrize(
    ("prior", "expected"),
    [
        (TreeSizePrior(max_subclones=3), {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}),
        (
            TreeSizePrior(max_subclones=3, size_weights=[1.0, 3.0, 0.5]),
            {1: 1 / 4.5, 2: 3 / 4.5, 3: 0.5 / 4.5},
        ),
        (TreeSizePrior(max_subclones=2), {0: 0.0, 1: 0.5, 2: 0.5, 3: 0.0}),
    ],
    ids=["uniform", "weighted", "capped"],
)
def test_without_data_the_sampler_visits_each_size_with_its_prior_probability(
    prior, expected
):
    """The counting correction removes the excess of larger trees exactly: with
    a flat score, split and merge, the chain's stationary distribution over the
    number of subclones is P(k)."""
    sizes = _stationary_size_distribution(prior)

    for k, probability in expected.items():
        assert sizes[k] == pytest.approx(probability, abs=1e-9)


def test_without_the_counting_correction_larger_trees_dominate():
    """For contrast, a flat prior over trees: sizes are visited in proportion to
    their number of trees (1, 7, 18 and 16 for 0, 1, 2 and 3 subclones)."""
    sizes = _stationary_size_distribution(UniformTreePrior())

    for k, count in [(0, 1), (1, 7), (2, 18), (3, 16)]:
        assert sizes[k] == pytest.approx(count / 42, abs=1e-9)


def test_run_rejects_a_start_tree_the_prior_rules_out():
    """A start tree with log prior -inf would never be left correctly."""
    mcmc = _mcmc(prior=TreeSizePrior(max_subclones=1))

    with pytest.raises(ValueError, match="initial"):
        mcmc.run(_true_tree(), rng=np.random.default_rng(0))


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


def test_run_with_split_and_merge_keeps_its_incremental_state_consistent():
    """As above, with a move set that changes the number of nodes."""
    mcmc = MutationTreeMCMC(
        score=_single_cell_score(),
        moves=_with_split_merge(),
        n_iterations=400,
        prior=_ToyPrior(),
    )
    start = Tree.random(NAMES, rng=np.random.default_rng(99), n_nodes=3)
    result = mcmc.run(start, rng=np.random.default_rng(1))
    score, prior = _single_cell_score(), _ToyPrior()

    assert result.proposed["split_node"] > 0 and result.proposed["merge_nodes"] > 0
    for tree, value in [
        (result.final_tree, result.final_log_posterior),
        (result.best_tree, result.best_log_posterior),
    ]:
        assert value == pytest.approx(score(tree) + prior.log_prior(tree))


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
