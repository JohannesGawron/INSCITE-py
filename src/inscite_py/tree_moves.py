"""Pluggable tree moves for MCMC over ``Tree`` objects.

A move decides *how* to change a tree at random and with what probability. *What*
a tree may become is defined by the deterministic edit primitives on ``Tree``
(``reattach``, ``swap_mutation_sets``, ``move_mutation``, ...), which moves call.

Every move inherits from the ``TreeMove`` abstract base class. A move is defined
together with its own proposal probabilities (``log_q`` terms); the probability of
choosing the move is added by the move set, so the sampler only ever sees the
complete Hastings correction.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from inscite_py.tree import Tree

__all__ = ["MoveSet", "Proposal", "TreeMove"]

_LOG_TERMS = ("log_q_forward", "log_q_reverse", "log_sel_forward", "log_sel_reverse")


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


@dataclass(frozen=True)
class MoveSet:
    """Weighted moves: the single entry point for proposals and their complete
    Hastings correction.

    Each iteration, ``propose`` picks one of the moves applicable in the current
    tree, with probability proportional to its weight, lets it propose, and adds
    the selection probabilities of both directions to the proposal.

    Attributes:
        moves: the moves; names must be unique, and every move's reverse must be
            in the set.
        weights: positive, finite selection weights aligned with ``moves``.
        debug: if True, ``propose`` checks every proposal and raises
            ``ValueError`` on a non-finite log term, malformed ``changed_nodes``,
            an invalid proposed tree, or a no-op. If False (default), nothing is
            checked, so long chains pay nothing for it.
    """

    moves: tuple[TreeMove, ...]
    weights: tuple[float, ...]
    debug: bool = False
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Normalise to tuples and check the set once, on construction.

        Raises:
            TypeError: if an element of ``moves`` isn't a ``TreeMove``.
            ValueError: if the set is empty, the weights don't match the moves or
                aren't positive and finite, names aren't unique, or a move's
                reverse is missing.
        """
        moves = tuple(self.moves)
        weights = tuple(float(w) for w in self.weights)
        object.__setattr__(self, "moves", moves)
        object.__setattr__(self, "weights", weights)

        if not moves:
            raise ValueError("A MoveSet needs at least one move.")
        for move in moves:
            if not isinstance(move, TreeMove):
                raise TypeError(f"{move!r} is not a TreeMove.")
        if len(weights) != len(moves):
            raise ValueError(f"Got {len(weights)} weights for {len(moves)} moves.")
        for move, weight in zip(moves, weights, strict=True):
            if not (math.isfinite(weight) and weight > 0):
                raise ValueError(
                    f"The weight of move {move.name!r} must be positive and "
                    f"finite, got {weight}."
                )
        names = [move.name for move in moves]
        if len(set(names)) != len(names):
            raise ValueError(f"Move names must be unique, got {names}.")
        for move in moves:
            if move.reverse_name not in names:
                raise ValueError(
                    f"The reverse of move {move.name!r}, {move.reverse_name!r}, "
                    "is not in the set; its proposals could never be undone."
                )
        object.__setattr__(self, "_index", {n: i for i, n in enumerate(names)})

    def log_selection_prob(self, move_name: str, tree: Tree) -> float:
        """Log-probability of choosing ``move_name`` in ``tree``.

        The move's weight over the total weight of the moves applicable in
        ``tree``; ``-inf`` if the move doesn't apply.

        Raises:
            ValueError: if no move in the set is called ``move_name``.
        """
        index = self._index.get(move_name)
        if index is None:
            raise ValueError(f"unknown move {move_name!r}.")
        return self._log_selection_prob(index, self._applicable_weights(tree))

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Pick an applicable move, let it propose, and complete the proposal.

        Returns:
            The move's proposal with ``move_name``, ``log_sel_forward`` (this
            move in ``tree``) and ``log_sel_reverse`` (the reverse move in the
            proposed tree) filled in.

        Raises:
            ValueError: if no move applies in ``tree``, or, in debug mode, if the
                proposal fails a check.
        """
        weights = self._applicable_weights(tree)
        total = weights.sum()
        if total == 0:
            raise ValueError("No move in the set is applicable to this tree.")
        index = int(np.searchsorted(np.cumsum(weights), rng.random() * total, "right"))
        move = self.moves[index]
        proposal = move.propose(tree, rng)

        reverse = self._index[move.reverse_name]
        completed = Proposal(
            tree=proposal.tree,
            log_q_forward=proposal.log_q_forward,
            log_q_reverse=proposal.log_q_reverse,
            changed_nodes=proposal.changed_nodes,
            move_name=move.name,
            log_sel_forward=self._log_selection_prob(index, weights),
            log_sel_reverse=self._log_selection_prob(
                reverse, self._applicable_weights(proposal.tree)
            ),
        )
        if self.debug:
            _check_proposal(tree, completed)
        return completed

    def _applicable_weights(self, tree: Tree) -> np.ndarray:
        """Each move's weight, or 0 where it doesn't apply in ``tree``."""
        return np.array(
            [
                weight if move.is_applicable(tree) else 0.0
                for move, weight in zip(self.moves, self.weights, strict=True)
            ]
        )

    @staticmethod
    def _log_selection_prob(index: int, weights: np.ndarray) -> float:
        """``log(weights[index] / weights.sum())``, or ``-inf`` if it is 0."""
        if weights[index] == 0:
            return -math.inf
        return math.log(weights[index] / weights.sum())


def _check_proposal(old: Tree, proposal: Proposal) -> None:
    """Debug-mode checks of a completed proposal.

    Raises:
        ValueError: on a non-finite log term, malformed ``changed_nodes``, an
            invalid proposed tree, or a no-op.
    """
    name = proposal.move_name
    for term in _LOG_TERMS:
        value = getattr(proposal, term)
        if not math.isfinite(value):
            raise ValueError(f"Move {name!r}: {term} is not finite ({value}).")

    nodes = proposal.changed_nodes
    if not isinstance(nodes, np.ndarray) or nodes.ndim != 1:
        raise ValueError(f"Move {name!r}: changed_nodes must be a 1-D array.")
    if not np.issubdtype(nodes.dtype, np.integer):
        raise ValueError(
            f"Move {name!r}: changed_nodes must be integers, got {nodes.dtype}."
        )
    if (np.diff(nodes) <= 0).any():
        raise ValueError(
            f"Move {name!r}: changed_nodes must be sorted and unique, got "
            f"{nodes.tolist()}."
        )
    if nodes.size and (nodes[0] < 0 or nodes[-1] >= proposal.tree.n_nodes):
        raise ValueError(
            f"Move {name!r}: changed_nodes {nodes.tolist()} are not all nodes of "
            f"the proposed tree (0 to {proposal.tree.n_nodes - 1})."
        )

    try:
        Tree(
            parent=proposal.tree.parent,
            mutation_node=proposal.tree.mutation_node,
            variant_names=proposal.tree.variant_names,
        )
    except ValueError as error:
        raise ValueError(f"Move {name!r} proposed an invalid tree: {error}") from error

    if proposal.tree.as_key() == old.as_key():
        raise ValueError(f"Move {name!r} proposed a no-op: the tree is unchanged.")
