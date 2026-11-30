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
`MoveSet` does with them. `MoveSet.default()` holds the real moves and is tested
with them (bullet point 4).
"""

import dataclasses
import math

import numpy as np
import pytest

from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet, Proposal, TreeMove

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


def test_propose_picks_moves_in_proportion_to_their_weights():
    moves = MoveSet(moves=[_ScriptedMove("a"), _ScriptedMove("b")], weights=[1, 3])
    tree, rng = _mutated_root_tree(), np.random.default_rng(1)

    names = [moves.propose(tree, rng).move_name for _ in range(4000)]

    # Expected 0.75; the standard error is ~0.007.
    assert names.count("b") / len(names) == pytest.approx(0.75, abs=0.03)


def test_propose_never_picks_an_inapplicable_move():
    moves = MoveSet(
        moves=[_ScriptedMove("a"), _ScriptedMove("never", applicable=lambda t: False)],
        weights=[1, 100],
    )
    tree, rng = _mutated_root_tree(), np.random.default_rng(2)

    names = {moves.propose(tree, rng).move_name for _ in range(200)}

    assert names == {"a"}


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
