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
"""

import dataclasses
import math

import numpy as np
import pytest

from inscite_py.tree import Tree
from inscite_py.tree_moves import Proposal, TreeMove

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
