"""Pluggable tree moves for MCMC over ``Tree`` objects.

A move decides *how* to change a tree at random and with what probability. *What*
a tree may become is defined by the deterministic edit primitives on ``Tree``
(``reattach``, ``swap_mutation_sets``, ``move_mutation``, ...), which moves call.

Every move inherits from the ``TreeMove`` abstract base class. A move is defined
together with its own proposal probabilities (``log_q`` terms); the probability of
choosing the move is added by the move set, so the sampler only ever sees the
complete Hastings correction.
"""

from abc import ABC, abstractmethod

import numpy as np

from inscite_py.tree import Tree

__all__ = ["TreeMove"]


class TreeMove(ABC):
    """Base class for tree moves.

    All four members are abstract, so an incomplete move can't be instantiated:
    Python raises ``TypeError`` when the move is created, not when a missing
    member is first used. ``name`` and ``reverse_name`` may be plain class
    attributes in the subclass (``name = "prune_reattach"``).

    Contract for ``propose``:

    - It returns a valid tree different from the input (never a no-op).
    - ``log_q_forward`` is the log-probability of the random choices this move
      made to reach the new tree, given that this move was chosen.
    - ``log_q_reverse`` is the log-probability that the move named
      ``reverse_name`` makes the choices leading from the new tree back to the
      input tree, given that it was chosen.
    - Only the move's own choices are counted. The probability of choosing the
      move itself is added by the move set.
    - A move that creates continuous parameters would also need a Jacobian term.
      No current move does, so none is implemented.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """The move's name, used for selection weights and diagnostics."""

    @property
    @abstractmethod
    def reverse_name(self) -> str:
        """The name of the move that undoes this one.

        Its own name for a symmetric move. For an asymmetric pair, each names the
        other, e.g. ``split`` <-> ``merge``.
        """

    @abstractmethod
    def is_applicable(self, tree: Tree) -> bool:
        """Whether the move has at least one valid proposal in ``tree``."""

    @abstractmethod
    def propose(self, tree: Tree, rng: np.random.Generator) -> object:
        """Draw a random proposal from ``tree``.

        Only called when ``is_applicable(tree)`` is True.

        Returns:
            A ``Proposal`` (bullet point 2 of Step 2 adds the class and narrows
            this annotation): the new tree with its ``log_q`` terms and the nodes
            whose genotype changed.
        """
