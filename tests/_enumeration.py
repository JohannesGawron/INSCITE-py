"""Test helper: exact enumeration of a tree move's random choices.

Shared by `test_tree_moves.py` and `test_tree_search.py`. Not a test module.
A move whose random choices are all discrete draws (`rng.integers`,
`rng.choice`) is run once along every possible sequence of choices, which gives
its exact distribution of proposed trees.
"""

import math

import numpy as np

from inscite_py.tree import Tree
from inscite_py.tree_moves import Proposal, TreeMove


class _EnumeratingRng:
    """A stand-in generator that replays a fixed sequence of choices.

    Each discrete draw takes the next choice from `prefix`; past the prefix it
    takes the first option. Every draw is recorded with its number of options and
    the probability of the option taken, so `_enumerate` can explore every
    sequence of choices. Continuous draws are refused: they can't be enumerated.
    """

    def __init__(self, prefix: list[int]):
        self._prefix = prefix
        self.trace: list[tuple[int, int, float]] = []  # (choice, options, prob)

    def _draw(self, probabilities: list[float]) -> int:
        depth = len(self.trace)
        choice = self._prefix[depth] if depth < len(self._prefix) else 0
        self.trace.append((choice, len(probabilities), probabilities[choice]))
        return choice

    def integers(self, low, high=None):
        if high is None:
            low, high = 0, low
        low, high = int(low), int(high)
        n = high - low
        assert n > 0, "integers() over an empty range"
        return low + self._draw([1.0 / n] * n)

    def choice(self, a, p=None):
        options = list(range(a)) if isinstance(a, int | np.integer) else list(a)
        probabilities = [1.0 / len(options)] * len(options) if p is None else list(p)
        return options[self._draw(probabilities)]

    def __getattr__(self, name):
        raise AssertionError(
            f"{name}() can't be enumerated; these exact tests only cover moves "
            "that draw via integers() or choice()"
        )


def _walk(move: TreeMove, tree: Tree):
    """Run `move.propose(tree, ...)` once along every possible sequence of
    choices (depth-first), yielding each proposal with that sequence's
    probability."""
    stack: list[list[int]] = [[]]
    while stack:
        prefix = stack.pop()
        rng = _EnumeratingRng(prefix)
        proposal = move.propose(tree, rng)
        for depth in range(len(prefix), len(rng.trace)):
            for alternative in range(1, rng.trace[depth][1]):
                stack.append([c for c, _, _ in rng.trace[:depth]] + [alternative])
        yield proposal, math.prod(prob for _, _, prob in rng.trace)


def _enumerate(move: TreeMove, tree: Tree) -> dict:
    """The exact distribution of `move.propose(tree, ...)`: proposed tree key ->
    (total probability, one of its proposals)."""
    distribution: dict = {}
    for proposal, probability in _walk(move, tree):
        key = proposal.tree.as_key()
        previous, _ = distribution.get(key, (0.0, proposal))
        distribution[key] = (previous + probability, proposal)
    return distribution


def _all_proposals(move: TreeMove, tree: Tree) -> list[Proposal]:
    """Every proposal along every sequence of choices (a tree reached along
    several sequences appears several times)."""
    return [proposal for proposal, _ in _walk(move, tree)]
