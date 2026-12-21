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
by walking up the parent links, so they share no code with the package. The
"Hand-checkable cases" section adds values worked out on paper (one or two
reads, a two-cell tree), so a misreading of the model shared by the package and
the reference would still be caught.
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
    PresentAtTimeZeroAttachment,
    ReadCountLikelihood,
    SingleCellLikelihood,
    UniformAttachment,
    sample_site_alt,
    site_log_lik,
)
from inscite_py.tree import Tree
from inscite_py.tree_moves import MergeNodes, MoveSet, Proposal, SplitNode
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
# Hand-checkable cases
#
# Values worked out on paper from the model in the module docstring, not from a
# second implementation. Each expected value is written as its formula in the
# model's parameters (below), with the resulting number in a comment.
# Useful facts: BetaBinomial(1, a, b) puts probability a / (a + b) on 1 read, i.e.
# its mean f; BetaBinomial(2, a, b) puts a (a + 1) / ((a + b)(a + b + 1)) on 2
# reads, which with a = w k f, b = w k (1 - f) (k surviving copies) is
# f (w k f + 1) / (w k + 1).
# ---------------------------------------------------------------------------

EPSILON = 0.02  # e, error_rate
OMEGA = 4.0  # w, concentration per surviving copy
DROPOUT = 0.05  # d, dropout_rate (the main tests above use 0.1)
BACKGROUND = 0.05  # b, background_rate
HAND = {
    "error_rate": EPSILON,
    "concentration": OMEGA,
    "dropout_rate": DROPOUT,
    "background_rate": BACKGROUND,
}

# P(one alt read | one read), by state. With one read every BetaBinomial term is
# its mean, so w and b drop out.
# Heterozygous (1, 1): both copies survive (1-d)^2, mean 1/2; only ref d(1-d),
# mean e; only alt d(1-d), mean 1-e; none d^2, background mean 1/2. Sums to 1/2.
P_ALT_HET = (
    (1 - DROPOUT) ** 2 * 0.5
    + DROPOUT * (1 - DROPOUT) * (EPSILON + (1 - EPSILON))
    + DROPOUT**2 * 0.5
)  # = 0.5 exactly
# Wild type (2, 0): surviving copies are ref (mean e, total weight 1 - d^2);
# none d^2, mean 1/2.
P_ALT_WT = EPSILON * (1 - DROPOUT**2) + DROPOUT**2 / 2  # = 0.01995 + 0.00125 = 0.0212
# Homozygous mutated (0, 2): surviving copies are alt, mean 1 - e.
P_ALT_HOM = (1 - EPSILON) * (1 - DROPOUT**2) + DROPOUT**2 / 2  # = 0.9788


def test_hand_values_have_the_numbers_quoted_in_the_comments():  ### Values hand verified
    """Guards the arithmetic in the comments, so they can be read as the values."""
    assert P_ALT_HET == pytest.approx(0.5, abs=1e-15)
    assert P_ALT_WT == pytest.approx(0.0212, abs=1e-15)
    assert P_ALT_HOM == pytest.approx(0.9788, abs=1e-15)


@pytest.mark.parametrize(
    ("state", "expected"),
    [((1, 1), P_ALT_HET), ((2, 0), P_ALT_WT), ((0, 2), P_ALT_HOM)],
    ids=["heterozygous", "wild type", "homozygous"],
)
def test_one_alt_read_has_the_hand_computed_probability(state, expected):
    result = site_log_lik(np.array([1]), np.array([1]), *state, **HAND)

    assert math.exp(result[0]) == pytest.approx(expected, rel=1e-12)


def _p_two_of_two(k: int, f: float) -> float:
    """P(2 alt reads | 2 reads) for k surviving copies with mean f."""
    return f * (OMEGA * k * f + 1) / (OMEGA * k + 1)


def test_two_alt_reads_in_a_heterozygous_cell_have_the_hand_computed_probability():
    """Brings in the concentration w and the background rate b."""
    a = OMEGA * BACKGROUND / 2  # background BetaBinomial(2, a, a), a = 0.1
    expected = (
        (1 - DROPOUT) ** 2 * _p_two_of_two(2, 0.5)  # 0.9025 * 5/18 = 0.250694
        + DROPOUT * (1 - DROPOUT) * _p_two_of_two(1, EPSILON)  # 0.0475 * 0.00432
        + DROPOUT * (1 - DROPOUT) * _p_two_of_two(1, 1 - EPSILON)  # 0.0475 * 0.96432
        + DROPOUT**2 * a * (a + 1) / (2 * a * (2 * a + 1))  # 0.0025 * 0.458333
    )  # = 0.297851

    result = site_log_lik(np.array([2]), np.array([2]), 1, 1, **HAND)

    assert math.exp(result[0]) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.297851, abs=1e-6)


def test_a_cell_with_no_copies_left_sees_only_background():
    """State (0, 0): always background, BetaBinomial(2, a, a) with a = w b / 2 = 0.1,
    at 2 alt reads: a (a + 1) / (2a (2a + 1)) = 0.11 / 0.24."""
    a = OMEGA * BACKGROUND / 2
    result = site_log_lik(np.array([2]), np.array([2]), 0, 0, **HAND)

    assert math.exp(result[0]) == pytest.approx(
        a * (a + 1) / (2 * a * (2 * a + 1)), rel=1e-12
    )
    assert math.exp(result[0]) == pytest.approx(0.11 / 0.24, rel=1e-12)


def _two_cell_likelihood() -> tuple[ReadCountLikelihood, Tree]:
    """Tree root -> node 1 carrying the only mutation; cell A has one alt read,
    cell B one ref read; uniform attachment over the 2 nodes."""
    name = "chr1:100:C/T"
    data = _sc_data(total=[[1], [1]], alt=[[1], [0]], names=[name], cells=["A", "B"])
    tree = Tree(parent=[-1, 0], mutation_node=[1], variant_names=(name,))
    return ReadCountLikelihood(data, variant_names=(name,), **HAND), tree


def test_two_cell_tree_has_the_hand_computed_node_log_likelihoods():
    """Rows: cells A (alt read), B (ref read). Columns: root (wild type), node 1
    (heterozygous). P(alt) = P_ALT_WT = 0.0212 at the root, P_ALT_HET = 1/2 at
    node 1; a ref read has the complementary probability."""
    likelihood, tree = _two_cell_likelihood()

    expected = np.log([[P_ALT_WT, P_ALT_HET], [1 - P_ALT_WT, 1 - P_ALT_HET]])
    np.testing.assert_allclose(likelihood.node_log_lik(tree), expected, rtol=1e-12)


def test_two_cell_tree_has_the_hand_computed_total_log_likelihood():
    """Each cell averages its two node probabilities (prior 1/2 each):
    A: (0.0212 + 0.5)/2 = 0.2606, B: (0.9788 + 0.5)/2 = 0.7394;
    total ln 0.2606 + ln 0.7394 = -1.64668..."""
    likelihood, tree = _two_cell_likelihood()
    cell_a = (P_ALT_WT + P_ALT_HET) / 2
    cell_b = ((1 - P_ALT_WT) + (1 - P_ALT_HET)) / 2

    np.testing.assert_allclose(
        likelihood.cell_log_lik(tree), np.log([cell_a, cell_b]), rtol=1e-12
    )
    assert likelihood.log_lik(tree) == pytest.approx(
        math.log(cell_a) + math.log(cell_b), rel=1e-12
    )
    assert likelihood.log_lik(tree) == pytest.approx(-1.64668, abs=1e-5)


def test_two_cell_tree_has_the_hand_computed_attachment_posterior():
    """Cell A sits on node 1 with probability 0.5 / 0.5212 = 0.95932; cell B on
    the root with probability 0.9788 / 1.4788 = 0.66189."""
    likelihood, tree = _two_cell_likelihood()
    a_total = P_ALT_WT + P_ALT_HET
    b_total = (1 - P_ALT_WT) + (1 - P_ALT_HET)

    expected = np.array(
        [
            [P_ALT_WT / a_total, P_ALT_HET / a_total],
            [(1 - P_ALT_WT) / b_total, (1 - P_ALT_HET) / b_total],
        ]
    )
    np.testing.assert_allclose(
        likelihood.attachment_posterior(tree), expected, rtol=1e-12
    )
    assert expected[0, 1] == pytest.approx(0.95932, abs=1e-5)
    assert expected[1, 0] == pytest.approx(0.66189, abs=1e-5)
    np.testing.assert_array_equal(likelihood.map_attachment(tree), [1, 0])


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


def _chain_of_states(likelihood, tree, n, seed, accept_every=1, moves=None):
    """Walk a chain, checking every proposal's and every accepted state's
    log-likelihood against a full evaluation. Accept every `accept_every`-th
    proposal; return the final state and tree."""
    moves = MoveSet.default() if moves is None else moves
    rng = np.random.default_rng(seed)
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


@pytest.mark.parametrize("tree", _update_trees())
def test_states_stay_exact_when_the_node_count_changes(tree):
    """With split and merge in the move set, the number of nodes goes up and
    down along the chain; every proposed and accepted state still equals a full
    evaluation."""
    default = MoveSet.default()
    moves = MoveSet(
        moves=[*default.moves, SplitNode(), MergeNodes()],
        weights=[*default.weights, 1.0, 1.0],
    )

    _chain_of_states(_likelihood(), tree, n=300, seed=9, moves=moves)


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


# ---------------------------------------------------------------------------
# PresentAtTimeZeroAttachment: only clones present at the single-cell time point
#
# The single cells are sequenced at time 0, so a clone that appears later (dated
# by `clone_first_appearance`: the earliest date among its own variants) can't hold
# any of them. Such nodes get prior 0 (log -inf); the clones present at time 0
# share the prior uniformly, -log n_active. Without the mask, a late clone, whose
# own variants aren't in the single-cell data, duplicates its parent's single-cell
# genotype, and the uniform prior then pulls it under the node with most cells.
# ---------------------------------------------------------------------------

# Variant dates for NAMES (m0..m4), as `variant_first_appearance` gives them.
DATES = np.array([0.0, 3.0, 2.0, 0.0, 1.0])


def _present_prior(dates=DATES) -> PresentAtTimeZeroAttachment:
    return PresentAtTimeZeroAttachment(variant_names=NAMES, variant_dates=dates)


def test_present_at_time_zero_prior_is_uniform_over_clones_dated_zero():
    """_tree(): root [m3] and 1 [m0] are dated 0; 2 [m1] is dated 3, 3 [m2] 2."""
    log_probs = _present_prior().log_probs(_tree())

    np.testing.assert_array_equal(
        log_probs, [-math.log(2), -math.log(2), -np.inf, -np.inf]
    )


def test_a_node_is_present_at_time_zero_if_any_of_its_own_variants_is():
    """Node 2 holds m1 (dated 3) and m3 (dated 0): dated 0, present."""
    tree = Tree(
        parent=[-1, 0, 0, 1], mutation_node=[1, 2, 3, 2, -1], variant_names=NAMES
    )

    log_probs = _present_prior().log_probs(tree)

    np.testing.assert_array_equal(
        log_probs, [-math.log(3), -math.log(3), -math.log(3), -np.inf]
    )


def test_the_root_is_always_present_at_time_zero():
    """All of the root's variants are dated later; the root still counts."""
    tree = Tree(parent=[-1, 0], mutation_node=[1, 0, 0, 1, 1], variant_names=NAMES)

    log_probs = _present_prior(np.array([0.0, 3.0, 2.0, 0.0, 0.0])).log_probs(tree)

    np.testing.assert_array_equal(log_probs, [-math.log(2), -math.log(2)])


def test_present_at_time_zero_prior_rejects_dates_of_the_wrong_length():
    with pytest.raises(ValueError, match="variant_dates"):
        PresentAtTimeZeroAttachment(variant_names=NAMES, variant_dates=DATES[:4])


def test_present_at_time_zero_prior_rejects_a_tree_over_other_variants():
    tree = Tree(parent=[-1, 0], mutation_node=[1], variant_names=("chr2:1:A/C",))

    with pytest.raises(ValueError, match="variant"):
        _present_prior().log_probs(tree)


def test_present_at_time_zero_prior_rejects_an_unsupported_tree_variant():
    """A variant without a date (NaN: not covered in the single cells, never
    detected by CAPP-seq) can't date its node."""
    dates = DATES.copy()
    dates[1] = np.nan

    with pytest.raises(ValueError, match=NAMES[1]):
        _present_prior(dates).log_probs(_tree())


def test_an_excluded_variant_needs_no_date():
    """_tree() excludes m4, so its missing date doesn't matter."""
    dates = DATES.copy()
    dates[4] = np.nan

    np.testing.assert_array_equal(
        _present_prior(dates).log_probs(_tree()), _present_prior().log_probs(_tree())
    )


def test_cell_log_lik_marginalises_over_the_clones_present_at_time_zero():
    likelihood = _likelihood(prior=_present_prior())

    node_log_lik = _reference_node_log_lik(_tree())
    expected = logsumexp(node_log_lik[:, [0, 1]] - math.log(2), axis=1)

    np.testing.assert_allclose(likelihood.cell_log_lik(_tree()), expected)


def test_late_clones_get_no_attachment_posterior():
    posterior = _likelihood(prior=_present_prior()).attachment_posterior(_tree())

    np.testing.assert_array_equal(posterior[:, [2, 3]], 0.0)
    np.testing.assert_allclose(posterior.sum(axis=1), np.ones(5))


def test_where_a_late_clone_sits_does_not_change_the_single_cell_likelihood():
    """Node 2 (m1, dated 3) under the root or under node 1: a different single-cell
    genotype, but it holds no cells either way. Under the uniform prior the two
    placements score differently."""
    under_root = _tree()
    under_node_1 = Tree(
        parent=[-1, 0, 1, 1], mutation_node=[1, 2, 3, 0, -1], variant_names=NAMES
    )
    masked = _likelihood(prior=_present_prior())
    uniform = _likelihood()

    assert masked.log_lik(under_root) == pytest.approx(
        masked.log_lik(under_node_1), rel=0, abs=1e-12
    )
    assert uniform.log_lik(under_root) != pytest.approx(
        uniform.log_lik(under_node_1), rel=0, abs=1e-6
    )


def test_a_late_clone_given_a_time_zero_variant_joins_the_mixture():
    """Known residual of the mask: moving a variant dated 0 (m3) onto the late node
    2 dates it 0, so it joins the attachment mixture with its new single-cell
    genotype and the prior becomes -log 3. Whether that pays depends on the cells;
    this pins down the score it gets."""
    tree = Tree(
        parent=[-1, 0, 0, 1], mutation_node=[1, 2, 3, 2, -1], variant_names=NAMES
    )

    node_log_lik = _reference_node_log_lik(tree)
    expected = logsumexp(node_log_lik[:, [0, 1, 2]] - math.log(3), axis=1)

    np.testing.assert_allclose(
        _likelihood(prior=_present_prior()).cell_log_lik(tree), expected
    )


@pytest.mark.parametrize("tree", _update_trees())
def test_states_stay_exact_under_the_present_at_time_zero_prior(tree):
    _chain_of_states(_likelihood(prior=_present_prior()), tree, n=300, seed=11)


@pytest.mark.parametrize("tree", _update_trees())
def test_states_stay_exact_under_the_present_at_time_zero_prior_with_split_merge(
    tree,
):
    default = MoveSet.default()
    moves = MoveSet(
        moves=[*default.moves, SplitNode(), MergeNodes()],
        weights=[*default.weights, 1.0, 1.0],
    )

    _chain_of_states(
        _likelihood(prior=_present_prior()), tree, n=300, seed=12, moves=moves
    )


def test_a_change_in_the_number_of_present_clones_is_scored_incrementally():
    """Moving m3 from node 1 onto the late node 2 dates node 2 to 0: the prior of
    every present clone changes from -log 2 to -log 3, including the unchanged
    root. That is the same constant on every unchanged node, so the update stays
    incremental (no full recomputation) and still equals a full evaluation."""
    tree = Tree(
        parent=[-1, 0, 0, 1], mutation_node=[1, 2, 3, 1, -1], variant_names=NAMES
    )
    moved = tree.move_mutation(3, 2)
    proposal = Proposal(
        tree=moved,
        log_q_forward=0.0,
        log_q_reverse=0.0,
        changed_nodes=np.array([1, 2, 3]),
    )
    likelihood = _likelihood(prior=_present_prior())
    state = likelihood.initial_state(tree)

    pending = likelihood.propose_state(state, proposal)

    assert pending.full is None
    assert pending.log_lik == pytest.approx(likelihood.log_lik(moved), rel=0, abs=1e-9)
    state = likelihood.accept_state(state, pending)
    assert state.log_lik == pytest.approx(likelihood.log_lik(moved), rel=0, abs=1e-9)


# ---------------------------------------------------------------------------
# with_attachment_prior: the same likelihood under another attachment prior
# ---------------------------------------------------------------------------


def test_with_attachment_prior_scores_like_a_likelihood_built_with_that_prior():
    original = _likelihood()

    swapped = original.with_attachment_prior(_present_prior())

    np.testing.assert_allclose(
        swapped.cell_log_lik(_tree()),
        _likelihood(prior=_present_prior()).cell_log_lik(_tree()),
    )


def test_with_attachment_prior_leaves_the_original_unchanged():
    original = _likelihood()
    before = original.cell_log_lik(_tree())

    original.with_attachment_prior(_present_prior())

    assert isinstance(original.attachment_prior, UniformAttachment)
    np.testing.assert_array_equal(original.cell_log_lik(_tree()), before)


# ---------------------------------------------------------------------------
# sample_site_alt: the generative counterpart of site_log_lik (used by the
# simulation). Statistical checks with a fixed seed and wide bounds (5 standard
# errors), so they are deterministic.
# ---------------------------------------------------------------------------

SAMPLER_STATES = [(2, 0), (1, 1), (0, 2), (0, 0), (3, 1)]


@pytest.mark.parametrize("state", SAMPLER_STATES)
def test_sampled_alt_counts_follow_site_log_lik(state):
    """At 4 reads per site, the share of each alt count 0..4 among 200,000 draws
    matches exp(site_log_lik) for that count."""
    n_draws, depth = 200_000, 4
    alt = sample_site_alt(
        np.full(n_draws, depth), *state, **PARAMS, rng=np.random.default_rng(0)
    )

    observed = np.bincount(alt, minlength=depth + 1) / n_draws
    expected = np.exp(
        site_log_lik(np.arange(depth + 1), np.full(depth + 1, depth), *state, **PARAMS)
    )
    tolerance = 5 * np.sqrt(expected * (1 - expected) / n_draws) + 1e-4
    assert len(observed) == depth + 1
    np.testing.assert_array_less(np.abs(observed - expected), tolerance)


def test_sampler_takes_one_state_per_entry():
    """States given as arrays apply entry by entry: with one read per site, the
    share of alt reads per column equals P(1 alt read | 1 read) of its state."""
    n_rows = 100_000
    c_ref = np.tile([2, 1, 0, 3], (n_rows, 1))
    c_alt = np.tile([0, 1, 2, 1], (n_rows, 1))
    alt = sample_site_alt(
        np.ones((n_rows, 4), dtype=int),
        c_ref,
        c_alt,
        **PARAMS,
        rng=np.random.default_rng(1),
    )

    assert alt.shape == (n_rows, 4)
    for column, state in enumerate([(2, 0), (1, 1), (0, 2), (3, 1)]):
        p = math.exp(site_log_lik(np.array([1]), np.array([1]), *state, **PARAMS)[0])
        assert abs(alt[:, column].mean() - p) < 5 * math.sqrt(p * (1 - p) / n_rows)


def test_sampled_alt_is_zero_at_zero_depth_and_never_above_depth():
    total = np.random.default_rng(2).integers(0, 30, size=(50, 40))
    alt = sample_site_alt(total, 1, 1, **PARAMS, rng=np.random.default_rng(3))

    assert np.all(alt[total == 0] == 0)
    assert np.all((alt >= 0) & (alt <= total))


def test_sampler_is_reproducible_with_the_same_seed():
    total = np.full((20, 10), 15)
    first = sample_site_alt(total, 1, 1, **PARAMS, rng=np.random.default_rng(4))
    second = sample_site_alt(total, 1, 1, **PARAMS, rng=np.random.default_rng(4))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "change, match",
    [({"error_rate": 0.0}, "error_rate"), ({"dropout_rate": 1.0}, "dropout_rate")],
)
def test_sampler_rejects_invalid_parameters(change, match):
    with pytest.raises(ValueError, match=match):
        sample_site_alt(
            np.ones(3, dtype=int),
            1,
            1,
            **{**PARAMS, **change},
            rng=np.random.default_rng(0),
        )
