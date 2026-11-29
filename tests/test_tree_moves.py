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
"""

import numpy as np
import pytest

from inscite_py.tree import Tree
from inscite_py.tree_moves import TreeMove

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
