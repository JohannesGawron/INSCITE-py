"""Tests for `inscite_py.sc_likelihood`: the single-cell likelihood of a tree.

Model (`ReadCountLikelihood`): each cell is attached to one node of the tree and
carries that node's genotype. Per cell and mutation, given `total` reads of which
`alt` support the variant, the site model is SCATI's joint BetaBinomial with
allelic dropout and background (`site_log_lik`), for a genotype state
`(c_ref, c_alt)` of copies:
- each copy survives with probability 1 - d (`dropout_rate`);
- for k surviving ref and l surviving alt copies (k + l >= 1), with weight
  C(c_ref, k) C(c_alt, l) (1-d)^(k+l) d^(c_ref-k+c_alt-l), the alt reads are
  BetaBinomial(total, w (k+l) f, w (k+l) (1-f)) with
  f = (l (1-e) + k e) / (k+l), e = `error_rate`, w = `concentration` per copy;
- if every copy drops out (weight d^(c_ref+c_alt)), the reads are background:
  BetaBinomial(total, w b / 2, w b / 2), b = `background_rate`.
The states used for now are (2, 0) wild type, (1, 1) heterozygous and (0, 2)
homozygous mutated; the formula accepts any state. A tree currently puts each
included mutation in state (1, 1) below the node acquiring it and (2, 0)
elsewhere; excluded mutations are (2, 0) everywhere. Sites are independent given
the attachment. Zero-depth entries have probability 1, so they contribute 0.

`node_log_lik(tree)[c, v]` is log P(reads of cell c | c attached to node v).
`cell_log_lik` marginalises the attachment under an `AttachmentPrior`
(`UniformAttachment`: 1 / n_nodes). `update_node_log_lik` recomputes only the
proposal's `changed_nodes` and must equal a full recomputation.

The reference computations here use `scipy.stats` directly and derive genotypes
by walking up the parent links, so they share no code with the package.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import betabinom

from inscite_py.sc_likelihood import (
    GENOTYPE_STATES,
    AttachmentPrior,
    BinaryGenotypeLikelihood,
    ReadCountLikelihood,
    SingleCellLikelihood,
    UniformAttachment,
    site_log_lik,
)
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet
from inscite_py.types import SingleCellData

PARAMS = {
    "error_rate": 0.02,
    "concentration": 4.0,
    "dropout_rate": 0.1,
    "background_rate": 0.05,
}
NAMES = ("chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A", "chr1:400:T/C", "chr1:500:C/A")
CELLS = ("cellA", "cellB", "cellC", "cellD", "cellE")

# 5 cells x 5 mutations. cellC has no coverage at all; other zeros are scattered.
TOTAL = np.array(
    [
        [10, 0, 8, 12, 4],
        [5, 7, 0, 9, 3],
        [0, 0, 0, 0, 0],
        [20, 3, 6, 1, 7],
        [9, 9, 9, 9, 9],
    ]
)
ALT = np.array(
    [
        [5, 0, 1, 6, 0],
        [0, 3, 0, 9, 1],
        [0, 0, 0, 0, 0],
        [10, 0, 3, 1, 2],
        [0, 9, 4, 2, 0],
    ]
)


# ---------------------------------------------------------------------------
# Factories and references
# ---------------------------------------------------------------------------


def _sc_data(total=TOTAL, alt=ALT, names=NAMES, cells=CELLS) -> SingleCellData:
    def frame(values):
        df = pd.DataFrame(np.asarray(values), columns=list(names))
        df.insert(0, "cell_ids", list(cells))
        return df

    return SingleCellData.from_matrices(
        total_alleles=frame(total), variant_alleles=frame(alt)
    )


def _likelihood(data=None, names=NAMES, prior=None) -> ReadCountLikelihood:
    kwargs = {} if prior is None else {"attachment_prior": prior}
    return ReadCountLikelihood(
        _sc_data() if data is None else data, variant_names=names, **PARAMS, **kwargs
    )


def _tree() -> Tree:
    """root [m3] with children 1 [m0] and 2 [m1]; 3 [m2] under 1; m4 excluded."""
    return Tree(
        parent=[-1, 0, 0, 1], mutation_node=[1, 2, 3, 0, -1], variant_names=NAMES
    )


def _reference_genotype(tree: Tree) -> np.ndarray:
    """(n_nodes, n_mutations) 0/1, by walking up the parent links."""
    parent = tree.parent.tolist()
    genotype = np.zeros((tree.n_nodes, tree.n_mutations), dtype=int)
    for v in range(tree.n_nodes):
        node = v
        while node != -1:
            genotype[v, tree.mutation_node == node] = 1
            node = parent[node]
    return genotype


def _reference_site_prob(alt: int, total: int, c_ref: int, c_alt: int) -> float:
    """The site model written out term by term with scipy.stats and math.comb."""
    e, w = PARAMS["error_rate"], PARAMS["concentration"]
    d, b = PARAMS["dropout_rate"], PARAMS["background_rate"]
    prob = 0.0
    for ref_left in range(c_ref + 1):
        for alt_left in range(c_alt + 1):
            if ref_left + alt_left == 0:
                continue
            weight = (
                math.comb(c_ref, ref_left)
                * math.comb(c_alt, alt_left)
                * (1 - d) ** (ref_left + alt_left)
                * d ** (c_ref - ref_left + c_alt - alt_left)
            )
            f = (alt_left * (1 - e) + ref_left * e) / (ref_left + alt_left)
            prob += weight * betabinom.pmf(
                alt,
                total,
                w * (ref_left + alt_left) * f,
                w * (ref_left + alt_left) * (1 - f),
            )
    background = betabinom.pmf(alt, total, w * b / 2, w * b / 2)
    return prob + d ** (c_ref + c_alt) * background


def _reference_node_log_lik(tree: Tree, total=TOTAL, alt=ALT) -> np.ndarray:
    """Naive loop over cells, nodes and mutations: state (1, 1) where the node
    carries the mutation, (2, 0) elsewhere."""
    genotype = _reference_genotype(tree)
    result = np.zeros((total.shape[0], tree.n_nodes))
    for c in range(total.shape[0]):
        for v in range(tree.n_nodes):
            for j in range(tree.n_mutations):
                state = (1, 1) if genotype[v, j] else (2, 0)
                result[c, v] += math.log(
                    _reference_site_prob(int(alt[c, j]), int(total[c, j]), *state)
                )
    return result


class _FixedPrior(AttachmentPrior):
    """Test input: a fixed, non-uniform attachment prior."""

    def __init__(self, probs):
        self._log_probs = np.log(np.asarray(probs, dtype=float))

    def log_probs(self, tree: Tree) -> np.ndarray:
        return self._log_probs


# ---------------------------------------------------------------------------
# Interfaces and the uniform prior
# ---------------------------------------------------------------------------


def test_interfaces_cannot_be_instantiated():
    with pytest.raises(TypeError):
        SingleCellLikelihood()
    with pytest.raises(TypeError):
        AttachmentPrior()


def test_read_count_likelihood_is_a_single_cell_likelihood():
    assert isinstance(_likelihood(), SingleCellLikelihood)


def test_uniform_attachment_gives_every_node_one_over_n():
    log_probs = UniformAttachment().log_probs(_tree())

    np.testing.assert_allclose(log_probs, np.full(4, -math.log(4)))


def test_binary_genotype_likelihood_is_a_stub():
    with pytest.raises(NotImplementedError):
        BinaryGenotypeLikelihood()


# ---------------------------------------------------------------------------
# Site model
# ---------------------------------------------------------------------------


def test_the_states_in_use_are_wild_type_heterozygous_and_homozygous_mutated():
    assert tuple(GENOTYPE_STATES) == ((2, 0), (1, 1), (0, 2))


@pytest.mark.parametrize("state", [(2, 0), (1, 1), (0, 2)])
def test_site_log_lik_matches_the_reference_for_the_states_in_use(state):
    total = np.array([0, 1, 5, 12, 12, 12, 30])
    alt = np.array([0, 1, 2, 0, 6, 12, 29])

    result = site_log_lik(alt, total, *state, **PARAMS)

    expected = [
        math.log(_reference_site_prob(a, n, *state))
        for a, n in zip(alt, total, strict=True)
    ]
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("state", [(0, 0), (1, 0), (0, 1), (2, 1), (3, 1)])
def test_site_log_lik_accepts_any_copy_number_state(state):
    """Not used yet, but the formula must already be right for copy-number
    changes, including a full deletion (0, 0), which is pure background."""
    total = np.array([0, 3, 10, 10])
    alt = np.array([0, 3, 0, 7])

    result = site_log_lik(alt, total, *state, **PARAMS)

    expected = [
        math.log(_reference_site_prob(a, n, *state))
        for a, n in zip(alt, total, strict=True)
    ]
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("state", [(2, 0), (1, 1), (0, 2), (0, 0), (3, 1)])
@pytest.mark.parametrize("total", [0, 1, 7, 25])
def test_site_probabilities_sum_to_one_over_all_alt_counts(state, total):
    alt = np.arange(total + 1)

    probs = np.exp(site_log_lik(alt, np.full(total + 1, total), *state, **PARAMS))

    assert probs.sum() == pytest.approx(1.0)


def test_zero_depth_has_probability_one_in_every_state():
    for state in [(2, 0), (1, 1), (0, 2), (0, 0)]:
        assert site_log_lik(np.array([0]), np.array([0]), *state, **PARAMS)[0] == 0.0


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"error_rate": 0.0}, "error_rate"),
        ({"error_rate": 1.0}, "error_rate"),
        ({"dropout_rate": 0.0}, "dropout_rate"),
        ({"dropout_rate": 1.0}, "dropout_rate"),
        ({"background_rate": 0.0}, "background_rate"),
        ({"background_rate": 1.0}, "background_rate"),
        ({"concentration": 0.0}, "concentration"),
        ({"concentration": -1.0}, "concentration"),
        ({"concentration": math.inf}, "concentration"),
    ],
)
def test_rejects_invalid_parameters(change, match):
    """Rates lie strictly between 0 and 1; the concentration is positive and
    finite."""
    with pytest.raises(ValueError, match=match):
        ReadCountLikelihood(_sc_data(), variant_names=NAMES, **{**PARAMS, **change})


def test_warns_about_variants_missing_from_the_data(caplog):
    data = _sc_data(total=TOTAL[:, :4], alt=ALT[:, :4], names=NAMES[:4])

    with caplog.at_level("WARNING", logger="inscite_py.sc_likelihood"):
        _likelihood(data=data)

    assert "chr1:500:C/A" in caplog.text


def test_a_missing_variant_contributes_nothing():
    """A variant absent from the data scores like zero coverage: the result
    equals that of data where its column has no reads."""
    missing = _sc_data(total=TOTAL[:, :4], alt=ALT[:, :4], names=NAMES[:4])
    total, alt = TOTAL.copy(), ALT.copy()
    total[:, 4] = alt[:, 4] = 0
    zero_depth = _sc_data(total=total, alt=alt)

    np.testing.assert_allclose(
        _likelihood(data=missing).node_log_lik(_tree()),
        _likelihood(data=zero_depth).node_log_lik(_tree()),
    )


def test_where_a_missing_variant_sits_in_the_tree_does_not_matter():
    """Moving a mutation that is absent from the data between nodes leaves
    every node's log-likelihood unchanged."""
    names = (*NAMES[:4], "chr9:1:A/C")
    likelihood = _likelihood(names=names)
    on_root = Tree(
        parent=[-1, 0, 0, 1], mutation_node=[1, 2, 3, 0, 0], variant_names=names
    )
    on_leaf = Tree(
        parent=[-1, 0, 0, 1], mutation_node=[1, 2, 3, 0, 3], variant_names=names
    )

    np.testing.assert_allclose(
        likelihood.node_log_lik(on_root), likelihood.node_log_lik(on_leaf)
    )


def test_rejects_more_supporting_reads_than_total_reads():
    alt = ALT.copy()
    alt[0, 0] = TOTAL[0, 0] + 1

    with pytest.raises(ValueError, match="alt"):
        _likelihood(data=_sc_data(alt=alt))


def test_rejects_a_tree_over_other_variants():
    other = Tree(parent=[-1, 0], mutation_node=[1], variant_names=["chr2:1:A/C"])

    with pytest.raises(ValueError, match="variant_names"):
        _likelihood().node_log_lik(other)


def test_selects_and_reorders_the_data_columns_by_variant_name():
    """Data with the columns in another order plus an extra variant gives the
    same result as data aligned with the tree."""
    order = [3, 0, 4, 2, 1]
    extra_total = np.column_stack([TOTAL[:, order], np.full(5, 11)])
    extra_alt = np.column_stack([ALT[:, order], np.full(5, 4)])
    shuffled = _sc_data(
        total=extra_total,
        alt=extra_alt,
        names=[NAMES[i] for i in order] + ["chr9:1:A/C"],
    )

    np.testing.assert_allclose(
        _likelihood(data=shuffled).node_log_lik(_tree()),
        _likelihood().node_log_lik(_tree()),
    )


# ---------------------------------------------------------------------------
# node_log_lik
# ---------------------------------------------------------------------------


def test_node_log_lik_matches_the_naive_reference():
    """Branching tree with a mutated root and an excluded mutation."""
    result = _likelihood().node_log_lik(_tree())

    assert result.shape == (5, 4)
    np.testing.assert_allclose(result, _reference_node_log_lik(_tree()))


def test_a_cell_without_coverage_has_log_likelihood_zero_everywhere():
    result = _likelihood().node_log_lik(_tree())

    np.testing.assert_array_equal(result[2], np.zeros(4))


def test_zero_depth_entries_contribute_nothing():
    """Removing all reads at one site (depth 0) changes nothing beyond that
    site's own terms: the remaining sites give the same values."""
    total, alt = TOTAL.copy(), ALT.copy()
    total[:, 1] = alt[:, 1] = 0
    reference = _reference_node_log_lik(_tree(), total=total, alt=alt)

    np.testing.assert_allclose(
        _likelihood(data=_sc_data(total=total, alt=alt)).node_log_lik(_tree()),
        reference,
    )


def test_excluded_mutations_are_scored_as_wild_type_in_every_node():
    """The reads of the excluded mutation m4 add the same wild-type (2, 0) term
    to every node of a cell."""
    total, alt = TOTAL.copy(), ALT.copy()
    total[:, 4] = alt[:, 4] = 0
    without = _likelihood(data=_sc_data(total=total, alt=alt)).node_log_lik(_tree())

    difference = _likelihood().node_log_lik(_tree()) - without

    expected = np.log(
        [
            _reference_site_prob(int(a), int(n), 2, 0)
            for a, n in zip(ALT[:, 4], TOTAL[:, 4], strict=True)
        ]
    )
    np.testing.assert_allclose(difference, np.repeat(expected[:, None], 4, axis=1))


# ---------------------------------------------------------------------------
# Marginalising the attachment
# ---------------------------------------------------------------------------


def test_cell_log_lik_marginalises_the_attachment_under_the_uniform_prior():
    expected = logsumexp(_reference_node_log_lik(_tree()) - math.log(4), axis=1)

    np.testing.assert_allclose(_likelihood().cell_log_lik(_tree()), expected)


def test_cell_log_lik_uses_the_given_attachment_prior():
    probs = [0.1, 0.2, 0.3, 0.4]
    likelihood = _likelihood(prior=_FixedPrior(probs))

    expected = logsumexp(_reference_node_log_lik(_tree()) + np.log(probs), axis=1)

    np.testing.assert_allclose(likelihood.cell_log_lik(_tree()), expected)


def test_log_lik_is_the_sum_over_cells():
    likelihood = _likelihood()

    assert likelihood.log_lik(_tree()) == pytest.approx(
        likelihood.cell_log_lik(_tree()).sum()
    )


def test_attachment_posterior_is_the_normalised_attachment_weight():
    joint = _reference_node_log_lik(_tree()) - math.log(4)
    expected = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))

    posterior = _likelihood().attachment_posterior(_tree())

    np.testing.assert_allclose(posterior, expected)
    np.testing.assert_allclose(posterior.sum(axis=1), np.ones(5))


def test_map_attachment_is_the_most_probable_node_per_cell():
    joint = _reference_node_log_lik(_tree()) - math.log(4)

    result = _likelihood().map_attachment(_tree())

    assert result.tolist() == joint.argmax(axis=1).tolist()


def test_a_precomputed_node_log_lik_gives_the_same_results():
    likelihood, tree = _likelihood(), _tree()
    node_log_lik = likelihood.node_log_lik(tree)

    np.testing.assert_allclose(
        likelihood.cell_log_lik(tree, node_log_lik=node_log_lik),
        likelihood.cell_log_lik(tree),
    )
    assert likelihood.log_lik(tree, node_log_lik=node_log_lik) == pytest.approx(
        likelihood.log_lik(tree)
    )
    np.testing.assert_allclose(
        likelihood.attachment_posterior(tree, node_log_lik=node_log_lik),
        likelihood.attachment_posterior(tree),
    )


def test_clean_data_attaches_every_cell_to_its_true_node():
    """Noise-free reads: each cell has depth 20 everywhere, with 10 supporting
    reads at the mutations of its true node and none elsewhere. Every node has a
    distinct genotype, so the most probable node is the true one."""
    tree = _tree()
    genotype = _reference_genotype(tree)
    true_nodes = [0, 1, 2, 3, 1, 3, 0, 2]
    cells = [f"cell{i}" for i in range(len(true_nodes))]
    total = np.full((len(true_nodes), 5), 20)
    alt = 10 * genotype[true_nodes]
    likelihood = _likelihood(data=_sc_data(total=total, alt=alt, cells=cells))

    assert likelihood.map_attachment(tree).tolist() == true_nodes


# ---------------------------------------------------------------------------
# Incremental update
# ---------------------------------------------------------------------------


def _update_trees():
    """Trees for the incremental-update tests, over the 5 test mutations."""
    return [
        _tree(),
        Tree(
            parent=[-1, 0, 1, 2, 3, 4],
            mutation_node=[1, 2, 3, 4, 5],
            variant_names=NAMES,
        ),
        Tree(parent=[-1, 0, 0], mutation_node=[1, 1, 2, 2, 0], variant_names=NAMES),
        Tree(parent=[-1, 0, 1, 1], mutation_node=[0, 1, 2, 3, -1], variant_names=NAMES),
    ]


@pytest.mark.parametrize("tree", _update_trees())
def test_update_equals_a_full_recomputation_for_every_kind_of_move(tree):
    """300 proposals from every tree, all four moves; each update is compared
    exactly with a full recomputation of the proposed tree."""
    likelihood = _likelihood()
    moves = MoveSet.default()
    rng = np.random.default_rng(0)
    current = likelihood.node_log_lik(tree)

    for _ in range(300):
        proposal = moves.propose(tree, rng)
        updated = likelihood.update_node_log_lik(current, proposal)
        np.testing.assert_allclose(updated, likelihood.node_log_lik(proposal.tree))


def test_updates_stay_exact_along_a_chain_of_accepted_proposals():
    """Apply 500 successive proposals, always updating incrementally; the end
    result still equals a full recomputation (no accumulating drift)."""
    likelihood = _likelihood()
    moves = MoveSet.default()
    rng = np.random.default_rng(1)
    tree = _update_trees()[2]
    current = likelihood.node_log_lik(tree)

    for _ in range(500):
        proposal = moves.propose(tree, rng)
        current = likelihood.update_node_log_lik(current, proposal)
        tree = proposal.tree

    np.testing.assert_allclose(current, likelihood.node_log_lik(tree))


def test_update_leaves_its_input_unchanged():
    likelihood, tree = _likelihood(), _tree()
    current = likelihood.node_log_lik(tree)
    before = current.copy()

    likelihood.update_node_log_lik(
        current, MoveSet.default().propose(tree, np.random.default_rng(2))
    )

    np.testing.assert_array_equal(current, before)


def test_update_does_not_build_the_proposed_trees_whole_tree_caches():
    """Performance requirement: the update uses only `changed_nodes` and the
    proposed tree's parent links and mutation placement."""
    likelihood, tree = _likelihood(), _tree()
    current = likelihood.node_log_lik(tree)
    moves, rng = MoveSet.default(), np.random.default_rng(3)

    for _ in range(50):
        proposal = moves.propose(tree, rng)
        likelihood.update_node_log_lik(current, proposal)
        built = set(vars(proposal.tree))
        assert not built & {"dft_order", "node_ancestor_matrix", "genotype_alt"}, built


# ---------------------------------------------------------------------------
# Incremental state for the sampler
#
# `initial_state(tree)` holds everything needed to score the current tree;
# `propose_state(state, proposal)` scores a proposal touching only its changed
# nodes (no full copy, no full marginalisation) and leaves `state` unchanged;
# `accept_state(state, pending)` makes the proposal current, in place. The
# marginalisation is kept incrementally per cell and refreshed in full every
# `refresh_every` accepted proposals, and for any cell whose running sum would
# lose precision.
# ---------------------------------------------------------------------------


def _chain_of_states(likelihood, tree, n, seed, accept_every=1):
    """Walk a chain, checking every proposal's and every accepted state's
    log-likelihood against a full evaluation. Accept every `accept_every`-th
    proposal; return the final state and tree."""
    moves, rng = MoveSet.default(), np.random.default_rng(seed)
    state = likelihood.initial_state(tree)
    for i in range(n):
        proposal = moves.propose(tree, rng)
        pending = likelihood.propose_state(state, proposal)
        assert pending.log_lik == pytest.approx(
            likelihood.log_lik(proposal.tree), rel=0, abs=1e-7
        )
        if i % accept_every == 0:
            state = likelihood.accept_state(state, pending)
            tree = proposal.tree
            assert state.log_lik == pytest.approx(
                likelihood.log_lik(tree), rel=0, abs=1e-7
            )
    return state, tree


def test_initial_state_has_the_full_log_likelihood():
    likelihood, tree = _likelihood(), _tree()

    state = likelihood.initial_state(tree)

    assert state.log_lik == pytest.approx(likelihood.log_lik(tree), rel=0, abs=1e-9)


@pytest.mark.parametrize("tree", _update_trees())
@pytest.mark.parametrize("accept_every", [1, 3])
def test_proposed_and_accepted_states_match_full_evaluations(tree, accept_every):
    _chain_of_states(_likelihood(), tree, n=300, seed=5, accept_every=accept_every)


def test_a_rejected_proposal_leaves_the_state_unchanged():
    likelihood, tree = _likelihood(), _tree()
    state = likelihood.initial_state(tree)
    before = state.log_lik

    for proposal in [
        MoveSet.default().propose(tree, np.random.default_rng(i)) for i in range(20)
    ]:
        likelihood.propose_state(state, proposal)

    assert state.log_lik == before
    assert likelihood.propose_state(
        state, MoveSet.default().propose(tree, np.random.default_rng(0))
    ).log_lik == pytest.approx(
        likelihood.log_lik(
            MoveSet.default().propose(tree, np.random.default_rng(0)).tree
        ),
        rel=0,
        abs=1e-7,
    )


def test_states_stay_exact_with_sharply_peaked_cells():
    """Deep, noise-free coverage makes each cell's attachment extremely peaked
    (score gaps of thousands of log units), which stresses the incremental
    marginalisation: removing a cell's dominant node must not lose precision."""
    tree = _tree()
    genotype = _reference_genotype(tree)
    true_nodes = [0, 1, 2, 3] * 3
    cells = [f"cell{i}" for i in range(len(true_nodes))]
    total = np.full((len(true_nodes), 5), 500)
    data = _sc_data(total=total, alt=250 * genotype[true_nodes], cells=cells)

    _chain_of_states(_likelihood(data=data), tree, n=400, seed=6)


def test_states_do_not_drift_without_refreshing():
    """With refreshing effectively off, 1000 accepted proposals still end at the
    full evaluation of the final tree."""
    likelihood = ReadCountLikelihood(
        _sc_data(), variant_names=NAMES, **PARAMS, refresh_every=10**9
    )
    tree = _update_trees()[2]

    state, tree = _chain_of_states(likelihood, tree, n=1000, seed=7)

    assert state.log_lik == pytest.approx(likelihood.log_lik(tree), rel=0, abs=1e-7)


def test_the_state_is_refreshed_every_refresh_every_accepted_proposals():
    likelihood = ReadCountLikelihood(
        _sc_data(), variant_names=NAMES, **PARAMS, refresh_every=5
    )
    tree = _tree()
    moves, rng = MoveSet.default(), np.random.default_rng(8)
    state = likelihood.initial_state(tree)

    counts = []
    for _ in range(12):
        proposal = moves.propose(tree, rng)
        state = likelihood.accept_state(
            state, likelihood.propose_state(state, proposal)
        )
        tree = proposal.tree
        counts.append(state.accepted_since_refresh)

    assert counts == [1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2]


def test_rejects_a_non_positive_refresh_interval():
    with pytest.raises(ValueError, match="refresh_every"):
        ReadCountLikelihood(_sc_data(), variant_names=NAMES, **PARAMS, refresh_every=0)


class _TreeDependentPrior(AttachmentPrior):
    """Test input: a prior that changes with the tree's shape (favours nodes
    with many children), so the incremental shortcut can't be used."""

    def log_probs(self, tree: Tree) -> np.ndarray:
        weights = 1.0 + np.bincount(tree.parent[1:], minlength=tree.n_nodes)
        return np.log(weights / weights.sum())


def test_states_stay_exact_when_the_attachment_prior_changes_with_the_tree():
    _chain_of_states(_likelihood(prior=_TreeDependentPrior()), _tree(), n=200, seed=9)
