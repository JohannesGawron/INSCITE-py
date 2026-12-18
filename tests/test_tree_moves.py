"""Tests for `inscite_py.tree_moves`: pluggable tree moves for MCMC.

The `TreeMove` abstract base class, which every move inherits from:
- `name`: the move's name, used for selection weights and diagnostics;
- `reverse_name`: the name of the move that undoes it (its own name for a
  symmetric move, e.g. `split` <-> `merge` for an asymmetric pair);
- `is_applicable(tree)`: whether the move has at least one valid proposal in
  `tree`;
- `propose(tree, rng)`: a random proposal together with its own `log_q` terms.

All four members are abstract, so an incomplete move can't be instantiated. The
subclasses defined here are only inputs: every assertion checks what `TreeMove`
in `tree_moves.py` allows or refuses.

`Proposal`, the frozen record a move returns:
- set by the move: `tree`, `log_q_forward`, `log_q_reverse`, `changed_nodes`;
- set by `MoveSet` (defaults when a move is called directly): `move_name`,
  `log_sel_forward`, `log_sel_reverse`;
- `log_hastings`, the complete proposal correction
  `(log_sel_reverse - log_sel_forward) + (log_q_reverse - log_q_forward)`.

`Proposal` is a pure record without checks, so creating one is cheap in long
chains. Validating proposals (finite log terms, `changed_nodes`, tree validity,
no no-ops) is the job of `MoveSet`'s debug mode and is tested there.

`MoveSet`, the single entry point for proposals:
- holds moves with positive weights; checks on construction that names are
  unique and every move's reverse is in the set;
- `log_selection_prob(name, tree)`: the move's weight over the total weight of
  the moves applicable in `tree` (-inf if it doesn't apply);
- `propose(tree, rng)`: picks an applicable move, calls it, and fills in
  `move_name`, `log_sel_forward` (old tree) and `log_sel_reverse` (reverse move,
  new tree);
- `debug=True` checks every proposal; `debug=False` (default) checks nothing.

The scripted moves defined here are only inputs: each assertion checks what
`MoveSet` does with them.

The real moves (`PruneReattach`, `SwapNodeLabels`, `SwapSubtrees`,
`MoveMutation`) and
`MoveSet.default()` are tested against an oracle that needs no knowledge of how a
move draws its choices: the set of trees the `Tree` edit primitive can produce.
Each move must
- be applicable exactly when that set is non-empty;
- propose exactly the trees in that set;
- report as `log_q_forward` the exact probability of proposing each tree;
- report as `log_q_reverse` the reverse move's exact probability of going back;
- report as `changed_nodes` exactly the nodes whose genotype changed.

These checks are exact, not statistical. The current moves draw their random
choices only through discrete draws (`rng.integers`, `rng.choice`), so
`_EnumeratingRng` can run a move once along every possible sequence of choices
and add up the exact probability of each proposed tree. (The `TreeMove`
contract allows any draws; a future move with continuous draws would need
other tests.) The detailed-balance test builds the exact
Metropolis-Hastings transition matrix over all trees with a fixed number of
nodes and checks detailed balance and connectivity directly.

The dimension-changing pair `SplitNode` <-> `MergeNodes` (after SCATI's
`split_merge_node`, with mutation *sets* instead of ordered event lists):
- split: a node v gets a new child w (index n, appended); w takes a non-empty
  subset of v's mutations, chosen uniformly, and each child of v moves to w
  with probability 1/2. A non-root node must keep a mutation (a proper subset,
  2 ** m - 2 options, so it needs m >= 2); the root may be left empty (any
  non-empty subset, 2 ** m - 1 options, so it needs m >= 1);
- merge: any non-root node u is merged into its parent, the root included
  (mutations and children); the last node then takes u's index.
Unlike SCATI, the root takes part: INSCITE allows mutations on the root, and
without these moves a chain that has put the root's mutations on an extra
subclone below it can hardly get back (found by simulation-based calibration).
Because a merge renumbers the last node, a merge followed by a split doesn't
restore the same arrays, only the same tree up to renumbering of the non-root
nodes. Their `log_q` terms therefore count trees up to renumbering
(`_canonical`), and their detailed-balance test works on those classes: with a
flat target over biological trees, the chain must move between any two classes
equally often in both directions, across node counts.
"""

import dataclasses
import itertools
import math

import numpy as np
import pytest
from _enumeration import _all_proposals, _enumerate, _walk

from inscite_py.tree import Tree
from inscite_py.tree_moves import (
    MergeNodes,
    MoveMutation,
    MoveSet,
    Proposal,
    PruneReattach,
    SplitNode,
    SwapNodeLabels,
    SwapSubtrees,
    TreeMove,
)

# ---------------------------------------------------------------------------
# Small factories
# ---------------------------------------------------------------------------


class _CompleteMove(TreeMove):
    """Implements every abstract member. `propose` is never called here."""

    name = "dummy"
    reverse_name = "dummy"

    def is_applicable(self, tree: Tree) -> bool:
        return True

    def propose(self, tree: Tree, rng: np.random.Generator):
        raise AssertionError("not called in these tests")


class _MissingPropose(TreeMove):
    name = "dummy"
    reverse_name = "dummy"

    def is_applicable(self, tree: Tree) -> bool:
        return True


class _MissingIsApplicable(TreeMove):
    name = "dummy"
    reverse_name = "dummy"

    def propose(self, tree: Tree, rng: np.random.Generator):
        raise AssertionError("not called in these tests")


class _MissingReverseName(TreeMove):
    name = "dummy"

    def is_applicable(self, tree: Tree) -> bool:
        return True

    def propose(self, tree: Tree, rng: np.random.Generator):
        raise AssertionError("not called in these tests")


class _MissingName(TreeMove):
    reverse_name = "dummy"

    def is_applicable(self, tree: Tree) -> bool:
        return True

    def propose(self, tree: Tree, rng: np.random.Generator):
        raise AssertionError("not called in these tests")


# ---------------------------------------------------------------------------
# TreeMove
# ---------------------------------------------------------------------------


def test_tree_move_itself_cannot_be_instantiated():
    with pytest.raises(TypeError):
        TreeMove()


def test_a_subclass_implementing_every_member_can_be_instantiated():
    move = _CompleteMove()

    assert isinstance(move, TreeMove)
    assert move.name == "dummy"
    assert move.reverse_name == "dummy"


@pytest.mark.parametrize(
    ("incomplete", "missing"),
    [
        (_MissingPropose, "propose"),
        (_MissingIsApplicable, "is_applicable"),
        (_MissingReverseName, "reverse_name"),
        (_MissingName, "name"),
    ],
)
def test_a_subclass_missing_a_member_cannot_be_instantiated(incomplete, missing):
    """The error is raised when the move is created and names what's missing."""
    with pytest.raises(TypeError, match=f"'{missing}'"):
        incomplete()


# ---------------------------------------------------------------------------
# Proposal
# ---------------------------------------------------------------------------


def _small_tree() -> Tree:
    """root(0) -> 1 -> 2, plus node 3 under the root: 4 nodes."""
    return Tree(
        parent=[-1, 0, 1, 0],
        mutation_node=[1, 2, 3],
        variant_names=["chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A"],
    )


def _proposal(**overrides) -> Proposal:
    fields = {
        "tree": _small_tree(),
        "log_q_forward": -2.0,
        "log_q_reverse": -3.5,
        "changed_nodes": np.array([2]),
    }
    fields.update(overrides)
    return Proposal(**fields)


def test_selection_fields_default_to_a_move_called_directly():
    proposal = _proposal()

    assert proposal.move_name == ""
    assert proposal.log_sel_forward == 0.0
    assert proposal.log_sel_reverse == 0.0


def test_log_hastings_without_selection_terms_is_the_log_q_difference():
    assert _proposal().log_hastings == pytest.approx(-3.5 - (-2.0))


def test_log_hastings_combines_selection_and_move_terms():
    """Distinct values for all four terms, so a swapped sign or term shows up."""
    proposal = _proposal(log_sel_forward=-0.7, log_sel_reverse=-0.1)

    assert proposal.log_hastings == pytest.approx((-0.1 - (-0.7)) + (-3.5 - (-2.0)))


def test_proposal_is_frozen():
    proposal = _proposal()

    with pytest.raises(dataclasses.FrozenInstanceError):
        proposal.log_q_forward = 0.0  # type: ignore[misc]


def test_filling_in_selection_fields_returns_a_new_complete_proposal():
    """This is how `MoveSet` completes a move's proposal: a copy with the selection
    fields set and `log_hastings` updated; the original stays as it was."""
    proposal = _proposal()

    completed = dataclasses.replace(
        proposal,
        move_name="prune_reattach",
        log_sel_forward=math.log(1 / 2),
        log_sel_reverse=math.log(1.0),
    )

    assert completed.move_name == "prune_reattach"
    assert completed.tree is proposal.tree
    assert completed.changed_nodes is proposal.changed_nodes
    assert completed.log_hastings == pytest.approx(math.log(2) + (-3.5 - (-2.0)))
    assert proposal.move_name == ""
    assert proposal.log_hastings == pytest.approx(-3.5 - (-2.0))


# ---------------------------------------------------------------------------
# MoveSet: factories
# ---------------------------------------------------------------------------

TWO_NAMES = ("chr1:100:C/T", "chr1:200:A/G")


def _mutated_root_tree() -> Tree:
    """root [m0] -> node 1 [m1]."""
    return Tree(parent=[-1, 0], mutation_node=[0, 1], variant_names=TWO_NAMES)


def _root_has_mutations(tree: Tree) -> bool:
    return bool((tree.mutation_node == 0).any())


def _empty_the_root(tree: Tree, rng: np.random.Generator) -> Proposal:
    """root [m0] -> 1 [m1]  becomes  root [ ] -> 1 [m0, m1]; the root's genotype
    changes (it loses m0)."""
    return Proposal(
        tree=tree.move_mutation(0, 1),
        log_q_forward=math.log(1 / 2),
        log_q_reverse=math.log(1 / 3),
        changed_nodes=np.array([0]),
    )


class _ScriptedMove(TreeMove):
    """A move whose applicability and proposal are given as functions."""

    def __init__(
        self,
        name,
        reverse_name=None,
        *,
        applicable=lambda tree: True,
        propose=_empty_the_root,
    ):
        self._name = name
        self._reverse_name = reverse_name or name
        self._applicable = applicable
        self._propose = propose

    @property
    def name(self) -> str:
        return self._name

    @property
    def reverse_name(self) -> str:
        return self._reverse_name

    def is_applicable(self, tree: Tree) -> bool:
        return self._applicable(tree)

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        return self._propose(tree, rng)


def _propose_until(moves: MoveSet, tree: Tree, name: str) -> Proposal:
    """Propose repeatedly until the move set picks the move called `name`."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        proposal = moves.propose(tree, rng)
        if proposal.move_name == name:
            return proposal
    raise AssertionError(f"{name} was never picked")


# ---------------------------------------------------------------------------
# MoveSet: construction
# ---------------------------------------------------------------------------


def test_move_set_stores_moves_and_weights_as_tuples():
    a, b = _ScriptedMove("a"), _ScriptedMove("b")

    moves = MoveSet(moves=[a, b], weights=[1, 3])

    assert moves.moves == (a, b)
    assert moves.weights == (1.0, 3.0)
    assert moves.debug is False


def test_move_set_is_frozen():
    moves = MoveSet(moves=[_ScriptedMove("a")], weights=[1.0])

    with pytest.raises(dataclasses.FrozenInstanceError):
        moves.debug = True  # type: ignore[misc]


def test_move_set_needs_at_least_one_move():
    with pytest.raises(ValueError, match="at least one"):
        MoveSet(moves=[], weights=[])


def test_move_set_rejects_mismatched_weights():
    with pytest.raises(ValueError, match="weights"):
        MoveSet(moves=[_ScriptedMove("a")], weights=[1.0, 2.0])


@pytest.mark.parametrize("weight", [0.0, -1.0, math.nan, math.inf])
def test_move_set_rejects_non_positive_or_non_finite_weights(weight):
    with pytest.raises(ValueError, match="weight"):
        MoveSet(moves=[_ScriptedMove("a")], weights=[weight])


def test_move_set_rejects_duplicate_move_names():
    with pytest.raises(ValueError, match="unique"):
        MoveSet(moves=[_ScriptedMove("a"), _ScriptedMove("a")], weights=[1.0, 1.0])


def test_move_set_rejects_a_move_whose_reverse_is_missing():
    """Without its reverse, a move's proposals could never be undone, which
    breaks detailed balance."""
    with pytest.raises(ValueError, match="merge"):
        MoveSet(moves=[_ScriptedMove("split", "merge")], weights=[1.0])


def test_move_set_accepts_an_asymmetric_pair():
    split = _ScriptedMove("split", "merge")
    merge = _ScriptedMove("merge", "split")

    moves = MoveSet(moves=[split, merge], weights=[1.0, 1.0])

    assert moves.moves == (split, merge)


# ---------------------------------------------------------------------------
# MoveSet: log_selection_prob
# ---------------------------------------------------------------------------


def test_log_selection_prob_is_weight_over_total_applicable_weight():
    moves = MoveSet(moves=[_ScriptedMove("a"), _ScriptedMove("b")], weights=[1, 3])
    tree = _mutated_root_tree()

    assert moves.log_selection_prob("a", tree) == pytest.approx(math.log(1 / 4))
    assert moves.log_selection_prob("b", tree) == pytest.approx(math.log(3 / 4))


def test_log_selection_prob_renormalises_over_applicable_moves_only():
    moves = MoveSet(
        moves=[
            _ScriptedMove("a"),
            _ScriptedMove("b"),
            _ScriptedMove("never", applicable=lambda tree: False),
        ],
        weights=[1, 3, 100],
    )

    assert moves.log_selection_prob("b", _mutated_root_tree()) == pytest.approx(
        math.log(3 / 4)
    )


def test_log_selection_prob_of_an_inapplicable_move_is_minus_infinity():
    moves = MoveSet(
        moves=[_ScriptedMove("a"), _ScriptedMove("never", applicable=lambda t: False)],
        weights=[1, 1],
    )

    assert moves.log_selection_prob("never", _mutated_root_tree()) == -math.inf


def test_log_selection_prob_rejects_unknown_move_names():
    moves = MoveSet(moves=[_ScriptedMove("a")], weights=[1.0])

    with pytest.raises(ValueError, match="unknown"):
        moves.log_selection_prob("b", _mutated_root_tree())


# ---------------------------------------------------------------------------
# MoveSet: propose
# ---------------------------------------------------------------------------


class _UniformGridRng:
    """Stands in for the generator in `MoveSet.propose`, which draws exactly one
    `rng.random()` per proposal to select a move. Over `k` proposals it returns
    the midpoints of `k` equal bins of [0, 1), so every part of [0, 1) is used
    once: the share of proposals per move is then exact, not sampled."""

    def __init__(self, k: int):
        self._values = iter((np.arange(k) + 0.5) / k)

    def random(self) -> float:
        return float(next(self._values))


def test_propose_picks_moves_in_proportion_to_their_weights():
    moves = MoveSet(moves=[_ScriptedMove("a"), _ScriptedMove("b")], weights=[1, 3])
    tree, rng = _mutated_root_tree(), _UniformGridRng(1000)

    names = [moves.propose(tree, rng).move_name for _ in range(1000)]

    assert names.count("a") == 250
    assert names.count("b") == 750


def test_propose_never_picks_an_inapplicable_move():
    """An inapplicable move in the middle of the set gets no share at all; the
    others split [0, 1) by their weights."""
    moves = MoveSet(
        moves=[
            _ScriptedMove("a"),
            _ScriptedMove("never", applicable=lambda t: False),
            _ScriptedMove("b"),
        ],
        weights=[1, 100, 3],
    )
    tree, rng = _mutated_root_tree(), _UniformGridRng(1000)

    names = [moves.propose(tree, rng).move_name for _ in range(1000)]

    assert names.count("never") == 0
    assert names.count("a") == 250
    assert names.count("b") == 750


def test_propose_raises_when_no_move_applies():
    moves = MoveSet(
        moves=[_ScriptedMove("never", applicable=lambda t: False)], weights=[1.0]
    )

    with pytest.raises(ValueError, match="applicable"):
        moves.propose(_mutated_root_tree(), np.random.default_rng(0))


def test_propose_keeps_the_moves_tree_and_log_q_terms():
    moves = MoveSet(moves=[_ScriptedMove("a")], weights=[1.0])
    tree = _mutated_root_tree()

    proposal = moves.propose(tree, np.random.default_rng(0))

    assert proposal.tree.mutation_node.tolist() == [1, 1]
    assert proposal.log_q_forward == pytest.approx(math.log(1 / 2))
    assert proposal.log_q_reverse == pytest.approx(math.log(1 / 3))
    assert proposal.changed_nodes.tolist() == [0]


def test_propose_fills_in_selection_terms_from_old_and_new_tree():
    """Move `b` empties the root. Move `a` only applies while the root carries
    mutations, so in the new tree `b` is the only applicable move:

    - forward: P(pick b | old tree) = 3 / (1 + 3)
    - reverse: P(pick b | new tree) = 3 / 3 = 1
    """
    moves = MoveSet(
        moves=[_ScriptedMove("a", applicable=_root_has_mutations), _ScriptedMove("b")],
        weights=[1, 3],
    )

    proposal = _propose_until(moves, _mutated_root_tree(), "b")

    assert proposal.move_name == "b"
    assert proposal.log_sel_forward == pytest.approx(math.log(3 / 4))
    assert proposal.log_sel_reverse == pytest.approx(0.0)
    assert proposal.log_hastings == pytest.approx(
        (0.0 - math.log(3 / 4)) + (math.log(1 / 3) - math.log(1 / 2))
    )


def test_propose_uses_the_reverse_moves_selection_probability_in_the_new_tree():
    """`split` (weight 1) and `merge` (weight 4): the reverse term must be
    merge's probability in the new tree, not split's."""
    moves = MoveSet(
        moves=[
            _ScriptedMove("split", "merge"),
            _ScriptedMove("merge", "split"),
            _ScriptedMove("other"),
        ],
        weights=[1, 4, 5],
    )

    proposal = _propose_until(moves, _mutated_root_tree(), "split")

    assert proposal.log_sel_forward == pytest.approx(math.log(1 / 10))
    assert proposal.log_sel_reverse == pytest.approx(math.log(4 / 10))


# ---------------------------------------------------------------------------
# MoveSet: debug mode
# ---------------------------------------------------------------------------


def _with(**changes):
    """A proposal function returning `_empty_the_root`'s proposal with `changes`."""

    def propose(tree: Tree, rng: np.random.Generator) -> Proposal:
        return dataclasses.replace(_empty_the_root(tree, rng), **changes)

    return propose


def _invalid_tree(tree: Tree, rng: np.random.Generator) -> Proposal:
    """A tree with an empty non-root node, built past validation the way an edit
    primitive with a bug might."""
    broken = Tree._trusted(np.array([-1, 0, 0]), np.array([0, 1]), tree.variant_names)
    return Proposal(
        tree=broken, log_q_forward=0.0, log_q_reverse=0.0, changed_nodes=np.array([2])
    )


def _no_op(tree: Tree, rng: np.random.Generator) -> Proposal:
    return Proposal(
        tree=Tree(
            parent=tree.parent,
            mutation_node=tree.mutation_node,
            variant_names=tree.variant_names,
        ),
        log_q_forward=0.0,
        log_q_reverse=0.0,
        changed_nodes=np.array([], dtype=np.int64),
    )


FAULTY_PROPOSALS = [
    pytest.param(
        _with(log_q_forward=math.nan), "log_q_forward", id="nan_log_q_forward"
    ),
    pytest.param(
        _with(log_q_reverse=-math.inf), "log_q_reverse", id="inf_log_q_reverse"
    ),
    pytest.param(_with(changed_nodes=np.array([1, 0])), "changed_nodes", id="unsorted"),
    pytest.param(
        _with(changed_nodes=np.array([0, 0])), "changed_nodes", id="duplicate"
    ),
    pytest.param(
        _with(changed_nodes=np.array([2])), "changed_nodes", id="out_of_range"
    ),
    pytest.param(_with(changed_nodes=np.array([[0]])), "changed_nodes", id="not_1d"),
    pytest.param(
        _with(changed_nodes=np.array([0.0])), "changed_nodes", id="not_integer"
    ),
    pytest.param(_invalid_tree, "empty", id="invalid_tree"),
    pytest.param(_no_op, "no-op", id="no_op"),
]


@pytest.mark.parametrize(("propose", "match"), FAULTY_PROPOSALS)
def test_debug_mode_rejects_faulty_proposals(propose, match):
    moves = MoveSet(
        moves=[_ScriptedMove("a", propose=propose)], weights=[1.0], debug=True
    )

    with pytest.raises(ValueError, match=match):
        moves.propose(_mutated_root_tree(), np.random.default_rng(0))


@pytest.mark.parametrize(("propose", "match"), FAULTY_PROPOSALS)
def test_normal_mode_skips_the_checks(propose, match):
    """Without debug mode the faulty proposal passes through unchecked."""
    moves = MoveSet(moves=[_ScriptedMove("a", propose=propose)], weights=[1.0])

    proposal = moves.propose(_mutated_root_tree(), np.random.default_rng(0))

    assert proposal.move_name == "a"


def test_debug_mode_rejects_a_reverse_move_that_cannot_apply_in_the_new_tree():
    """`x` empties the root, but its reverse `y` only applies while the root
    carries mutations: the proposal could never be undone, so
    log_sel_reverse is -inf."""
    x = _ScriptedMove("x", "y")
    y = _ScriptedMove("y", "x", applicable=_root_has_mutations)

    debug = MoveSet(moves=[x, y], weights=[1.0, 1.0], debug=True)
    with pytest.raises(ValueError, match="log_sel_reverse"):
        _propose_until(debug, _mutated_root_tree(), "x")

    normal = MoveSet(moves=[x, y], weights=[1.0, 1.0])
    assert _propose_until(normal, _mutated_root_tree(), "x").log_sel_reverse == (
        -math.inf
    )


def test_debug_mode_accepts_a_valid_proposal():
    moves = MoveSet(moves=[_ScriptedMove("a")], weights=[1.0], debug=True)

    proposal = moves.propose(_mutated_root_tree(), np.random.default_rng(0))

    assert proposal.move_name == "a"


# ---------------------------------------------------------------------------
# Real moves: oracles and trees
# ---------------------------------------------------------------------------

NAMES = tuple(f"chr1:{100 * (i + 1)}:C/T" for i in range(6))


def _valid_key(tree: Tree, parent, mutation_node):
    """The key of the tree with these arrays if it is valid and differs from
    `tree`, else None. Validity is decided by the public constructor alone."""
    try:
        candidate = Tree(
            parent=parent, mutation_node=mutation_node, variant_names=tree.variant_names
        )
    except ValueError:
        return None
    return None if candidate.as_key() == tree.as_key() else candidate.as_key()


def _outcomes(tree: Tree, candidates) -> set:
    keys = {
        _valid_key(tree, parent, mutation_node) for parent, mutation_node in candidates
    }
    keys.discard(None)
    return keys


# The references for prune-reattach, swap node labels and move mutation are
# structural: they rewrite the arrays directly and keep the valid, different
# results, so they depend only on the constructor's validation, not on any edit
# primitive. Swap subtrees has no simple structural definition, so its reference
# uses the `Tree.swap_subtrees` primitive (tested on its own in test_tree.py);
# the detailed-balance test covers it independently.


def _prune_outcomes(tree: Tree) -> set:
    """Valid trees with the same `mutation_node` whose `parent` differs in
    exactly one entry."""
    candidates = []
    for node, new_parent in itertools.product(
        range(1, tree.n_nodes), range(tree.n_nodes)
    ):
        parent = tree.parent.copy()
        parent[node] = new_parent
        candidates.append((parent, tree.mutation_node))
    return _outcomes(tree, candidates)


def _swap_outcomes(tree: Tree) -> set:
    """Valid trees with the same `parent` in which the mutation sets of exactly
    two nodes are exchanged."""
    candidates = []
    mutation_node = tree.mutation_node
    for a, b in itertools.combinations(range(tree.n_nodes), 2):
        swapped = np.where(
            mutation_node == a, b, np.where(mutation_node == b, a, mutation_node)
        )
        candidates.append((tree.parent, swapped))
    return _outcomes(tree, candidates)


def _swap_subtrees_outcomes(tree: Tree) -> set:
    """Every tree `Tree.swap_subtrees` can produce from `tree`."""
    outcomes = set()
    attach_options = [None, *range(tree.n_nodes)]
    for a, b in itertools.combinations(range(tree.n_nodes), 2):
        for attach_to in attach_options:
            try:
                outcomes.add(tree.swap_subtrees(a, b, attach_to=attach_to).as_key())
            except ValueError:
                pass
    return outcomes


def _move_mutation_outcomes(tree: Tree) -> set:
    """Valid trees with the same `parent` whose `mutation_node` differs in
    exactly one entry, for an included mutation that stays included (including
    or excluding mutations is not this move's job)."""
    candidates = []
    for mutation in np.flatnonzero(tree.mutation_node != -1):
        for node in range(tree.n_nodes):
            mutation_node = tree.mutation_node.copy()
            mutation_node[mutation] = node
            candidates.append((tree.parent, mutation_node))
    return _outcomes(tree, candidates)


ORACLES = {
    "prune_reattach": _prune_outcomes,
    "swap_node_labels": _swap_outcomes,
    "swap_subtrees": _swap_subtrees_outcomes,
    "move_mutation": _move_mutation_outcomes,
}


def _all_trees(n_nodes: int, n_mutations: int = 3, *, exclusion: bool = False):
    """Every valid tree with `n_nodes` nodes over the first `n_mutations` names,
    found by brute force through the validating constructor."""
    names = NAMES[:n_mutations]
    placements = range(-1 if exclusion else 0, n_nodes)
    trees = {}
    for parents in itertools.product(range(n_nodes), repeat=n_nodes - 1):
        for mutation_node in itertools.product(placements, repeat=n_mutations):
            try:
                tree = Tree(
                    parent=[-1, *parents],
                    mutation_node=mutation_node,
                    variant_names=names,
                )
            except ValueError:
                continue
            trees[tree.as_key()] = tree
    return list(trees.values())


def _chain() -> Tree:
    """root -> 1 -> 2 -> 3, one mutation per node (the SCITE case)."""
    return Tree(parent=[-1, 0, 1, 2], mutation_node=[1, 2, 3], variant_names=NAMES[:3])


def _branching() -> Tree:
    """root [m4] with children 1 [m0] and 2 [m1]; 3 [m2] and 4 [m3] under 1;
    m5 excluded."""
    return Tree(
        parent=[-1, 0, 0, 1, 1], mutation_node=[1, 2, 3, 4, 0, -1], variant_names=NAMES
    )


def _two_per_node() -> Tree:
    """Unmutated root with children 1 [m0, m1] and 2 [m2, m3]."""
    return Tree(parent=[-1, 0, 0], mutation_node=[1, 1, 2, 2], variant_names=NAMES[:4])


def _two_nodes() -> Tree:
    """root [m0] -> 1 [m1]."""
    return Tree(parent=[-1, 0], mutation_node=[0, 1], variant_names=NAMES[:2])


MOVES = {
    "prune_reattach": PruneReattach(),
    "swap_node_labels": SwapNodeLabels(),
    "swap_subtrees": SwapSubtrees(),
    "move_mutation": MoveMutation(),
}

# (move, tree) pairs where the move applies; see the applicability test for why.
CASES = [
    pytest.param("prune_reattach", _chain, id="prune-chain"),
    pytest.param("prune_reattach", _branching, id="prune-branching"),
    pytest.param("prune_reattach", _two_per_node, id="prune-two_per_node"),
    pytest.param("swap_node_labels", _chain, id="swap-chain"),
    pytest.param("swap_node_labels", _branching, id="swap-branching"),
    pytest.param("swap_node_labels", _two_per_node, id="swap-two_per_node"),
    pytest.param("swap_node_labels", _two_nodes, id="swap-two_nodes"),
    pytest.param("swap_subtrees", _chain, id="swap_subtrees-chain"),
    pytest.param("swap_subtrees", _branching, id="swap_subtrees-branching"),
    pytest.param("move_mutation", _branching, id="move_mutation-branching"),
    pytest.param("move_mutation", _two_per_node, id="move_mutation-two_per_node"),
    pytest.param("move_mutation", _two_nodes, id="move_mutation-two_nodes"),
]


# ---------------------------------------------------------------------------
# Real moves: identity and applicability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(MOVES))
def test_real_moves_are_symmetric_tree_moves(name):
    move = MOVES[name]

    assert isinstance(move, TreeMove)
    assert move.name == name
    assert move.reverse_name == name


@pytest.mark.parametrize("name", list(MOVES))
@pytest.mark.parametrize("n_nodes", [1, 2, 3, 4])
def test_is_applicable_exactly_when_the_primitive_can_change_the_tree(name, n_nodes):
    """Checked on every tree with `n_nodes` nodes and 3 mutations, including
    mutated roots and excluded mutations."""
    move, oracle = MOVES[name], ORACLES[name]

    for tree in _all_trees(n_nodes, exclusion=True):
        assert move.is_applicable(tree) == bool(oracle(tree)), (
            tree.parent.tolist(),
            tree.mutation_node.tolist(),
        )


# ---------------------------------------------------------------------------
# Real moves: proposals and their probabilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "make_tree"), CASES)
def test_move_proposes_exactly_the_trees_its_primitive_can_produce(name, make_tree):
    tree = make_tree()

    distribution = _enumerate(MOVES[name], tree)

    assert set(distribution) == ORACLES[name](tree)
    assert sum(prob for prob, _ in distribution.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(("name", "make_tree"), CASES)
def test_log_q_forward_is_the_exact_proposal_probability(name, make_tree):
    """Every proposal of a tree reports log of the total probability of all
    sequences of choices leading to that tree."""
    move, tree = MOVES[name], make_tree()
    distribution = _enumerate(move, tree)

    for proposal in _all_proposals(move, tree):
        probability, _ = distribution[proposal.tree.as_key()]
        assert proposal.log_q_forward == pytest.approx(math.log(probability))


@pytest.mark.parametrize(("name", "make_tree"), CASES)
def test_log_q_reverse_is_the_reverse_moves_exact_probability_of_going_back(
    name, make_tree
):
    move = MOVES[name]
    reverse = MOVES[move.reverse_name]
    tree = make_tree()

    for proposal in _all_proposals(move, tree):
        back = _enumerate(reverse, proposal.tree)
        assert tree.as_key() in back, "the reverse move can't go back"
        probability, _ = back[tree.as_key()]
        assert proposal.log_q_reverse == pytest.approx(math.log(probability))


@pytest.mark.parametrize(("name", "make_tree"), CASES)
def test_changed_nodes_are_exactly_the_nodes_whose_genotype_changed(name, make_tree):
    tree = make_tree()

    for proposal in _all_proposals(MOVES[name], tree):
        differs = (proposal.tree.genotype_alt != tree.genotype_alt).any(axis=1)
        assert proposal.changed_nodes.tolist() == np.flatnonzero(differs).tolist()


@pytest.mark.parametrize(("name", "make_tree"), CASES)
def test_real_moves_do_not_build_the_full_ancestor_matrix(name, make_tree):
    """Neither `is_applicable` nor `propose` may build the n x n ancestor matrix
    of the current or the proposed tree; per-node subtree queries suffice."""
    move, tree = MOVES[name], make_tree()

    move.is_applicable(tree)
    proposal = move.propose(tree, np.random.default_rng(4))
    move.is_applicable(proposal.tree)

    assert "node_ancestor_matrix" not in vars(tree)
    assert "node_ancestor_matrix" not in vars(proposal.tree)


@pytest.mark.parametrize(("name", "make_tree"), CASES)
def test_real_moves_pass_the_debug_checks(name, make_tree):
    """Finite log terms, well-formed `changed_nodes`, valid trees, no no-ops."""
    moves = MoveSet(moves=[MOVES[name]], weights=[1.0], debug=True)
    tree, rng = make_tree(), np.random.default_rng(2)

    for _ in range(300):
        moves.propose(tree, rng)


# ---------------------------------------------------------------------------
# MoveSet.default
# ---------------------------------------------------------------------------


def test_default_move_set_holds_the_four_moves_with_equal_weights():
    moves = MoveSet.default()

    assert [move.name for move in moves.moves] == [
        "prune_reattach",
        "swap_node_labels",
        "swap_subtrees",
        "move_mutation",
    ]
    assert len(set(moves.weights)) == 1
    assert moves.debug is False


def test_default_move_set_passes_on_debug():
    assert MoveSet.default(debug=True).debug is True


def test_default_move_set_adds_split_and_merge_on_request():
    """The four fixed-dimension moves, then split and merge, all with equal
    weights."""
    moves = MoveSet.default(split_merge=True, debug=True)

    assert [move.name for move in moves.moves] == [
        "prune_reattach",
        "swap_node_labels",
        "swap_subtrees",
        "move_mutation",
        "split_node",
        "merge_nodes",
    ]
    assert len(set(moves.weights)) == 1
    assert moves.debug is True


# ---------------------------------------------------------------------------
# Detailed balance
# ---------------------------------------------------------------------------


def _transition_matrix(
    moves: MoveSet, states: list[Tree], log_target=None
) -> np.ndarray:
    """The exact Metropolis-Hastings transition matrix over `states`, off the
    diagonal, for the target `log_target(tree)` (flat if None).

    P[i, j] = sum over moves m applicable in state i of
        P(MoveSet picks m | i) * P(m proposes j | i)
        * min(1, exp(log_target(j) - log_target(i) + log_hastings)),
    with the pick probability from `moves.log_selection_prob`, the move's
    probability from `_enumerate`, and `log_hastings` from `moves.complete`, the
    same completion `MoveSet.propose` uses.
    """
    target = [0.0 if log_target is None else log_target(tree) for tree in states]
    index = {tree.as_key(): i for i, tree in enumerate(states)}
    matrix = np.zeros((len(states), len(states)))
    for i, tree in enumerate(states):
        for move in moves.moves:
            if not move.is_applicable(tree):
                continue
            pick = math.exp(moves.log_selection_prob(move.name, tree))
            for key, (probability, proposal) in _enumerate(move, tree).items():
                assert key in index, "a move left the enumerated tree space"
                completed = moves.complete(tree, move.name, proposal)
                log_alpha = target[index[key]] - target[i] + completed.log_hastings
                accept = min(1.0, math.exp(log_alpha))
                matrix[i, index[key]] += pick * probability * accept
    return matrix


@pytest.mark.parametrize("n_nodes", [2, 3, 4])
def test_default_moves_satisfy_detailed_balance_for_a_flat_target(n_nodes):
    """All trees with `n_nodes` nodes and 3 mutations, mutated roots included.
    With a flat target, detailed balance means P[i, j] == P[j, i] for every pair
    of trees, so the flat distribution is stationary. Connectivity means the
    chain can get from any tree to any other, so it is also the only one. The
    moves never change the number of nodes, so each node count is its own tree
    space."""
    states = _all_trees(n_nodes)

    matrix = _transition_matrix(MoveSet.default(), states)

    np.testing.assert_allclose(matrix, matrix.T, rtol=1e-12, atol=1e-15)
    assert (matrix.sum(axis=1) <= 1.0 + 1e-12).all()
    reached, frontier = {0}, [0]
    while frontier:
        i = frontier.pop()
        for j in np.flatnonzero(matrix[i] > 0):
            if j not in reached:
                reached.add(int(j))
                frontier.append(int(j))
    assert len(reached) == len(states), "some trees can't be reached"


# ---------------------------------------------------------------------------
# Split and merge (dimension-changing)
# ---------------------------------------------------------------------------


def _canonical(tree: Tree):
    """The tree up to renumbering of its non-root nodes: the root's mutation set,
    and each non-root node's mutation set paired with its parent's (None for the
    root's children). Non-root nodes carry distinct, non-empty sets, so this
    identifies the biological tree."""
    sets = [
        frozenset(np.flatnonzero(tree.mutation_node == v).tolist())
        for v in range(tree.n_nodes)
    ]
    parent = tree.parent.tolist()
    return (
        sets[0],
        frozenset(
            (sets[v], None if parent[v] == 0 else sets[parent[v]])
            for v in range(1, tree.n_nodes)
        ),
    )


def _mutations_of(tree: Tree, node: int) -> list[int]:
    return np.flatnonzero(tree.mutation_node == node).tolist()


def _split_outcomes(tree: Tree) -> set:
    """Structural reference for a split: for every node v, every non-empty
    subset S of its mutations (proper unless v is the root) and every subset C
    of its children, append node n under v, carrying S, with C moved under it."""
    n = tree.n_nodes
    candidates = []
    for v in range(n):
        mutations = _mutations_of(tree, v)
        children = np.flatnonzero(tree.parent == v).tolist()
        largest = len(mutations) if v == 0 else len(mutations) - 1
        for size in range(1, largest + 1):
            for subset in itertools.combinations(mutations, size):
                for k in range(len(children) + 1):
                    for moved in itertools.combinations(children, k):
                        parent = np.append(tree.parent, v)
                        parent[list(moved)] = n
                        mutation_node = tree.mutation_node.copy()
                        mutation_node[list(subset)] = n
                        candidates.append((parent, mutation_node))
    return _outcomes(tree, candidates)


def _merged(tree: Tree, u: int) -> tuple[np.ndarray, np.ndarray]:
    """Arrays after merging non-root node u into its parent, SCATI-style: u's
    mutations and children go to its parent, then the last node takes u's index
    (nothing moves if u is the last node)."""
    n, last = tree.n_nodes, tree.n_nodes - 1
    parent, mutation_node = tree.parent.copy(), tree.mutation_node.copy()
    p = parent[u]
    parent[parent == u] = p
    parent[u] = -2  # u is gone; never read below
    mutation_node[mutation_node == u] = p
    relabel = np.arange(n)
    relabel[last] = u
    order = [last if i == u else i for i in range(n - 1)]
    new_parent = np.array(
        [-1 if parent[o] == -1 else relabel[parent[o]] for o in order]
    )
    new_mutation_node = np.where(mutation_node == -1, -1, relabel[mutation_node])
    return new_parent, new_mutation_node


def _merge_outcomes(tree: Tree) -> set:
    """Structural reference for a merge: every non-root node, merged into its
    parent (`_merged`), the root included."""
    candidates = [_merged(tree, u) for u in range(1, tree.n_nodes)]
    return _outcomes(tree, candidates)


def _class_distribution(move: TreeMove, tree: Tree) -> dict:
    """The exact distribution of the move's proposals, by tree up to renumbering:
    canonical key -> total probability."""
    distribution: dict = {}
    for proposal, probability in _walk(move, tree):
        key = _canonical(proposal.tree)
        distribution[key] = distribution.get(key, 0.0) + probability
    return distribution


def _wide_node() -> Tree:
    """root -> 1 [m0, m1, m2]; 2 [m3] and 3 [m4] under 1; m5 excluded."""
    return Tree(
        parent=[-1, 0, 1, 1], mutation_node=[1, 1, 1, 2, 3, -1], variant_names=NAMES
    )


SPLIT_MERGE = {"split_node": SplitNode(), "merge_nodes": MergeNodes()}
SPLIT_MERGE_ORACLES = {"split_node": _split_outcomes, "merge_nodes": _merge_outcomes}

# (move, tree) pairs where the move applies.
SPLIT_MERGE_CASES = [
    pytest.param("split_node", _two_per_node, id="split-two_per_node"),
    pytest.param("split_node", _wide_node, id="split-wide_node"),
    pytest.param("split_node", _branching, id="split-branching_root"),
    pytest.param("split_node", _two_nodes, id="split-two_nodes_root"),
    pytest.param("merge_nodes", _chain, id="merge-chain"),
    pytest.param("merge_nodes", _branching, id="merge-branching"),
    pytest.param("merge_nodes", _wide_node, id="merge-wide_node"),
    pytest.param("merge_nodes", _two_per_node, id="merge-two_per_node_root"),
    pytest.param("merge_nodes", _two_nodes, id="merge-two_nodes_root"),
]


def test_split_and_merge_are_each_others_reverse():
    split, merge = SplitNode(), MergeNodes()

    assert isinstance(split, TreeMove) and isinstance(merge, TreeMove)
    assert (split.name, split.reverse_name) == ("split_node", "merge_nodes")
    assert (merge.name, merge.reverse_name) == ("merge_nodes", "split_node")


@pytest.mark.parametrize("name", list(SPLIT_MERGE))
@pytest.mark.parametrize("n_nodes", [1, 2, 3, 4])
def test_split_merge_applicable_exactly_when_the_reference_has_an_outcome(
    name, n_nodes
):
    """Split: the root carries a mutation, or some non-root node carries at
    least 2. Merge: the tree has a non-root node. Checked on every tree with
    `n_nodes` nodes and 3 mutations, including mutated roots and excluded
    mutations."""
    move, oracle = SPLIT_MERGE[name], SPLIT_MERGE_ORACLES[name]

    for tree in _all_trees(n_nodes, exclusion=True):
        assert move.is_applicable(tree) == bool(oracle(tree)), (
            tree.parent.tolist(),
            tree.mutation_node.tolist(),
        )


@pytest.mark.parametrize(("name", "make_tree"), SPLIT_MERGE_CASES)
def test_split_merge_propose_exactly_the_reference_trees(name, make_tree):
    """Exact arrays, so the numbering is pinned too: a split appends the new
    node, a merge gives the last node the merged node's index."""
    tree = make_tree()

    distribution = _enumerate(SPLIT_MERGE[name], tree)

    assert set(distribution) == SPLIT_MERGE_ORACLES[name](tree)
    assert sum(prob for prob, _ in distribution.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(("name", "make_tree"), SPLIT_MERGE_CASES)
def test_split_merge_log_q_forward_is_the_exact_probability_of_the_tree(
    name, make_tree
):
    """The total probability of proposing that tree up to renumbering."""
    move, tree = SPLIT_MERGE[name], make_tree()
    distribution = _class_distribution(move, tree)

    for proposal in _all_proposals(move, tree):
        probability = distribution[_canonical(proposal.tree)]
        assert proposal.log_q_forward == pytest.approx(math.log(probability))


@pytest.mark.parametrize(("name", "make_tree"), SPLIT_MERGE_CASES)
def test_split_merge_log_q_reverse_is_the_exact_probability_of_going_back(
    name, make_tree
):
    """The reverse move's total probability of proposing the input tree, up to
    renumbering, from the proposed tree."""
    move, tree = SPLIT_MERGE[name], make_tree()
    reverse = SPLIT_MERGE[move.reverse_name]

    for proposal in _all_proposals(move, tree):
        back = _class_distribution(reverse, proposal.tree)
        assert _canonical(tree) in back, "the reverse move can't go back"
        assert proposal.log_q_reverse == pytest.approx(math.log(back[_canonical(tree)]))


def test_split_probabilities_on_a_hand_computed_example():
    """root -> 1 [m0, m1], root -> 2 [m2, m3]. Split: 2 splittable nodes (the
    root carries nothing), then 2 ** 2 - 2 = 2 subsets, no children: 1/4 per
    tree. The result has 3 non-root nodes, each mergeable: the reverse merge
    has probability 1/3."""
    proposals = _all_proposals(SplitNode(), _two_per_node())

    assert len(proposals) == 4
    for proposal in proposals:
        assert proposal.log_q_forward == pytest.approx(math.log(1 / 4))
        assert proposal.log_q_reverse == pytest.approx(math.log(1 / 3))


def test_root_split_counts_subsets_that_empty_the_root():
    """_branching: root [m4] with children 1 and 2, every non-root node with a
    single mutation, so only the root is splittable. Its one mutation can only
    go to the new node (2 ** 1 - 1 = 1 subset, leaving the root empty), and its
    2 children each move or not: 1/4 per tree. The result has 5 non-root nodes:
    the reverse merge has probability 1/5."""
    tree = _branching()
    proposals = _all_proposals(SplitNode(), tree)

    assert len(proposals) == 4
    for proposal in proposals:
        assert not (proposal.tree.mutation_node == 0).any()
        assert proposal.log_q_forward == pytest.approx(math.log(1 / 4))
        assert proposal.log_q_reverse == pytest.approx(math.log(1 / 5))


def test_merge_into_the_root_moves_the_mutations_onto_the_root():
    """root [m0] -> 1 [m1]: the only merge gives the root-only tree with both
    mutations on the root. Reverse: the root is the only splittable node, with
    2 ** 2 - 1 = 3 subsets."""
    proposals = _all_proposals(MergeNodes(), _two_nodes())

    assert len(proposals) == 1
    (proposal,) = proposals
    assert proposal.tree.parent.tolist() == [-1]
    assert proposal.tree.mutation_node.tolist() == [0, 0]
    assert proposal.log_q_forward == pytest.approx(0.0)
    assert proposal.log_q_reverse == pytest.approx(math.log(1 / 3))


def test_split_counts_subsets_and_children_exactly():
    """_wide_node: node 1 is the only splittable node (3 mutations, 2
    children): 1 / (2 ** 3 - 2) * 1 / 2 ** 2 = 1/24 per tree. This is where
    COMPASS's 2 ** m factor for the mutations would be wrong."""
    proposals = _all_proposals(SplitNode(), _wide_node())

    assert len(proposals) == 24
    for proposal in proposals:
        assert proposal.log_q_forward == pytest.approx(math.log(1 / 24))


@pytest.mark.parametrize(("name", "make_tree"), SPLIT_MERGE_CASES)
def test_split_merge_report_every_node_as_changed(name, make_tree):
    """The node count changes, so no column of the current tree's likelihood
    can be reused by index: every node of the proposed tree is reported."""
    tree = make_tree()

    for proposal in _all_proposals(SPLIT_MERGE[name], tree):
        assert proposal.changed_nodes.tolist() == list(range(proposal.tree.n_nodes))


@pytest.mark.parametrize(("name", "make_tree"), SPLIT_MERGE_CASES)
def test_split_merge_do_not_build_the_full_ancestor_matrix(name, make_tree):
    move, tree = SPLIT_MERGE[name], make_tree()

    move.is_applicable(tree)
    proposal = move.propose(tree, np.random.default_rng(4))
    move.is_applicable(proposal.tree)

    assert "node_ancestor_matrix" not in vars(tree)
    assert "node_ancestor_matrix" not in vars(proposal.tree)


def _with_split_merge(*, debug: bool = False) -> MoveSet:
    default = MoveSet.default()
    return MoveSet(
        moves=[*default.moves, SplitNode(), MergeNodes()],
        weights=[*default.weights, 1.0, 1.0],
        debug=debug,
    )


@pytest.mark.parametrize("make_tree", [_wide_node, _two_per_node, _chain, _branching])
def test_split_merge_pass_the_debug_checks_along_a_chain(make_tree):
    """Every proposal of a move set with split and merge passes the debug checks
    (finite log terms, well-formed changed nodes, valid trees, no no-ops) along
    a chain that accepts everything, so the node count goes up and down."""
    moves, tree, rng = (
        _with_split_merge(debug=True),
        make_tree(),
        np.random.default_rng(3),
    )
    sizes = set()

    for _ in range(300):
        tree = moves.propose(tree, rng).tree
        sizes.add(tree.n_nodes)

    assert len(sizes) > 1


def test_moves_with_split_and_merge_satisfy_detailed_balance_across_node_counts():
    """All trees with 1-4 nodes and 3 mutations, mutated roots and the
    root-only tree included. The target gives each biological tree a random log weight (fixed
    seed, spread of several log units): with a flat target, splits would almost
    always be accepted, and an underestimated split probability would go
    unnoticed. Up to renumbering:
    - every numbering of the same tree has the same transition probabilities
      to every other tree (the moves don't depend on the numbering);
    - pi[I] P[I, J] == pi[J] P[J, I] for every pair of trees, so the target over
      biological trees is stationary;
    - every tree reaches every other, across node counts."""
    states = [tree for n in (1, 2, 3, 4) for tree in _all_trees(n)]
    keys = sorted({_canonical(tree) for tree in states}, key=repr)
    weights = dict(zip(keys, np.random.default_rng(0).normal(0.0, 2.0, len(keys))))
    matrix = _transition_matrix(
        _with_split_merge(), states, log_target=lambda tree: weights[_canonical(tree)]
    )

    classes: dict = {}
    for i, tree in enumerate(states):
        classes.setdefault(_canonical(tree), []).append(i)
    members = list(classes.values())
    by_class = np.stack(
        [matrix[:, indices].sum(axis=1) for indices in members], axis=1
    )  # (array, class)
    for indices in members:
        np.testing.assert_allclose(
            by_class[indices],
            by_class[indices[:1]].repeat(len(indices), axis=0),
            rtol=1e-12,
            atol=1e-15,
        )
    class_matrix = by_class[[indices[0] for indices in members]]
    pi = np.exp([weights[_canonical(states[indices[0]])] for indices in members])
    flow = pi[:, None] * class_matrix

    np.testing.assert_allclose(flow, flow.T, rtol=1e-12, atol=1e-15)
    assert (class_matrix.sum(axis=1) <= 1.0 + 1e-12).all()
    assert {tree.n_nodes for tree in states} == {1, 2, 3, 4}
    reached, frontier = {0}, [0]
    while frontier:
        i = frontier.pop()
        for j in np.flatnonzero(class_matrix[i] > 0):
            if j not in reached:
                reached.add(int(j))
                frontier.append(int(j))
    assert len(reached) == len(members), "some trees can't be reached"
