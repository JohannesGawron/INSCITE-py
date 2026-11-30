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
from dataclasses import dataclass

import numpy as np

from inscite_py.tree import Tree

__all__ = ["Proposal", "TreeMove"]


@dataclass(frozen=True)
class Proposal:
    """A proposed new tree together with its proposal probabilities.

    A pure record: no checks or normalisation on construction, so creating one
    costs nothing in long chains. Validation is the job of the move set's debug
    mode.

    Attributes:
        tree: the proposed new tree.
        log_q_forward: log-probability of the move's random choices leading from
            the current tree to ``tree``.
        log_q_reverse: log-probability of the reverse move's random choices
            leading from ``tree`` back to the current tree.
        changed_nodes: nodes of ``tree`` whose genotype changed, as a sorted,
            unique 1-D int array. Used for incremental scoring only.
        move_name: name of the move that produced the proposal. Set by the move
            set; empty when a move is called directly.
        log_sel_forward: log-probability that the move set chooses this move in
            the current tree. Set by the move set; 0 when a move is called
            directly.
        log_sel_reverse: log-probability that the move set chooses the reverse
            move in ``tree``. Set by the move set; 0 when a move is called
            directly.
    """

    tree: Tree
    log_q_forward: float
    log_q_reverse: float
    changed_nodes: np.ndarray
    move_name: str = ""
    log_sel_forward: float = 0.0
    log_sel_reverse: float = 0.0

    @property
    def log_hastings(self) -> float:
        """The complete log Hastings correction of the proposal mechanism:
        ``(log_sel_reverse - log_sel_forward) + (log_q_reverse - log_q_forward)``.
        """
        return (self.log_sel_reverse - self.log_sel_forward) + (
            self.log_q_reverse - self.log_q_forward
        )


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

    Performance: ``is_applicable`` runs for every move on every iteration, on
    both the current and the proposed tree, and ``propose`` runs on every
    iteration. Neither should build the *proposed* tree's whole-tree caches
    (``dft_order``, ``node_ancestor_matrix``, ``genotype_alt``): on a fresh
    ~230-node tree these cost ~125-450 µs, against ~6 µs for the proposal
    itself. Prefer cheap counts, or quantities from the current tree's caches,
    which already exist. For example, compute ``log_q_reverse`` from what the
    edit leaves unchanged.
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
    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Draw a random proposal from ``tree``.

        Only called when ``is_applicable(tree)`` is True.

        Returns:
            The new tree with this move's ``log_q`` terms and the nodes whose
            genotype changed. The selection fields are left at their defaults;
            the move set fills them in.
        """
