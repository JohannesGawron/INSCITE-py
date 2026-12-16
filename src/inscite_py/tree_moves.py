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

__all__ = [
    "MoveMutation",
    "MoveSet",
    "Proposal",
    "PruneReattach",
    "SwapNodeLabels",
    "SwapSubtrees",
    "TreeMove",
]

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
    - Randomness: any draws on ``rng`` are allowed. A move whose random choices
      are all discrete (``rng.integers(...)``, ``rng.choice(..., p=...)``) can
      be tested exactly, by running it along every possible sequence of
      choices; the moves in this module are written that way.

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


# ---------------------------------------------------------------------------
# Fixed-dimension moves
#
# None of them changes the number of nodes or includes/excludes a mutation. Each
# draws its choices only through discrete draws (``rng.integers`` or
# ``rng.choice``), counts its choices in both trees without building the
# proposed tree's whole-tree caches, and reports as ``changed_nodes`` exactly
# the nodes whose genotype changes. Distinct nodes always have distinct
# genotypes (every non-root node carries its own mutations), which is why whole
# subtrees change below.
# ---------------------------------------------------------------------------


def _root_child_count(parent: np.ndarray) -> int:
    """Number of children of the root."""
    return int((parent[1:] == 0).sum())


def _sibling_pairs_from_counts(child_counts: np.ndarray) -> int:
    """Number of unordered pairs of distinct nodes sharing a parent, given each
    node's number of children."""
    return int((child_counts * (child_counts - 1)).sum()) // 2


def _sibling_pairs(parent: np.ndarray) -> int:
    """Number of unordered pairs of distinct nodes sharing a parent."""
    return _sibling_pairs_from_counts(np.bincount(parent[1:], minlength=len(parent)))


def _non_root_pairs(n_nodes: int) -> int:
    """Number of unordered pairs of distinct non-root nodes."""
    return (n_nodes - 1) * (n_nodes - 2) // 2


def _root_is_mutated(tree: Tree) -> bool:
    return bool((tree.mutation_node == 0).any())


def _subtree(tree: Tree, node: int) -> np.ndarray:
    """Bool mask of ``node`` and its descendants (from the tree's preorder
    intervals; the full ancestor matrix is never needed)."""
    return tree.subtree_mask(node)


class PruneReattach(TreeMove):
    """Cut a node with its subtree and attach it to another node outside it.

    Choices: a non-root node uniformly among those with at least one new parent
    available (all of them, except the root's only child when the root has
    exactly one), then a new parent uniformly among the nodes outside its subtree
    other than its current parent. The subtree keeps its size, so the reverse
    has the same number of parents to choose from; only the number of eligible
    nodes can change, through the root's child count.
    """

    name = "prune_reattach"
    reverse_name = "prune_reattach"

    def is_applicable(self, tree: Tree) -> bool:
        """At least three nodes (with two, the only child can't move)."""
        return tree.n_nodes >= 3

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Reattach a random eligible node to a random new parent."""
        n = tree.n_nodes
        root_children = _root_child_count(tree.parent)
        candidates = tree.non_root_nodes
        if root_children == 1:
            candidates = candidates[tree.parent[candidates] != 0]
        node = int(candidates[int(rng.integers(len(candidates)))])
        old_parent = int(tree.parent[node])

        outside = tree.non_descendants(node)
        targets = outside[outside != old_parent]
        new_parent = int(targets[int(rng.integers(len(targets)))])
        new_tree = tree.reattach(node, new_parent)

        new_root_children = root_children - (old_parent == 0) + (new_parent == 0)
        eligible_new = (n - 1) - (new_root_children == 1)
        log_parents = math.log(len(targets))
        subtree = _subtree(tree, node)
        return Proposal(
            tree=new_tree,
            log_q_forward=-math.log(len(candidates)) - log_parents,
            log_q_reverse=-math.log(eligible_new) - log_parents,
            changed_nodes=np.flatnonzero(subtree),
        )


class SwapNodeLabels(TreeMove):
    """Exchange the mutation sets of two nodes; the topology is unchanged.

    Choices: an unordered pair of distinct nodes, uniformly among the valid
    pairs. Pairs with the root are valid only while the root carries mutations
    (otherwise the other node would become empty). Swapping never changes
    whether the root is mutated, so the reverse has the same number of pairs.
    """

    name = "swap_node_labels"
    reverse_name = "swap_node_labels"

    def is_applicable(self, tree: Tree) -> bool:
        """At least one valid pair."""
        return tree.n_nodes >= 3 or (tree.n_nodes == 2 and _root_is_mutated(tree))

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Swap the mutation sets of a random valid pair of nodes."""
        first = 0 if _root_is_mutated(tree) else 1
        m = tree.n_nodes - first
        i = int(rng.integers(m))
        j = int(rng.integers(m - 1))
        j += j >= i
        a, b = first + i, first + j
        new_tree = tree.swap_mutation_sets(a, b)

        log_q = -math.log(m * (m - 1) // 2)
        return Proposal(
            tree=new_tree,
            log_q_forward=log_q,
            log_q_reverse=log_q,
            changed_nodes=np.flatnonzero(_subtree(tree, a) ^ _subtree(tree, b)),
        )


class SwapSubtrees(TreeMove):
    """Swap the subtrees of two non-root nodes (SCITE's third move).

    Choices: an unordered pair of distinct non-root nodes that aren't siblings
    (swapping siblings is a no-op), uniformly; drawn as one uniform index over
    all ordered valid pairs (each unordered pair appears twice). If one node is an ancestor of the other, the ancestor is then
    attached to a node of the descendant's subtree D, uniformly. The reverse
    picks the same pair in the new tree (whose number of valid pairs can differ)
    and, if related, the old parent of the descendant among the ancestor's
    remaining subtree N.
    """

    name = "swap_subtrees"
    reverse_name = "swap_subtrees"

    def is_applicable(self, tree: Tree) -> bool:
        """At least one pair of non-root nodes that aren't siblings.

        Equivalent: some non-root node hangs below another non-root node (that
        pair is related). Otherwise all non-root nodes are children of the root,
        so every pair is a sibling pair.
        """
        return bool((tree.parent[1:] != 0).any())

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Swap the subtrees of a random valid pair."""
        n = tree.n_nodes
        parent = tree.parent
        nodes = tree.non_root_nodes
        child_counts = np.bincount(parent[1:], minlength=n)
        # Node a has (n - 2) - (its siblings) valid partners; the ordered valid
        # pairs are laid out node by node, and one uniform index picks one.
        partners = (n - 2) - (child_counts[parent[1:]] - 1)
        cumulative = np.cumsum(partners)
        k = int(rng.integers(int(cumulative[-1])))
        index = int(np.searchsorted(cumulative, k, side="right"))
        a = index + 1
        offset = k - (int(cumulative[index]) - int(partners[index]))
        options = nodes[(nodes != a) & (parent[1:] != parent[a])]
        b = int(options[offset])

        log_pairs_old = math.log(int(cumulative[-1]) // 2)
        changed = np.flatnonzero(_subtree(tree, a) | _subtree(tree, b))
        if tree.is_ancestor(a, b) or tree.is_ancestor(b, a):
            upper, lower = (a, b) if tree.is_ancestor(a, b) else (b, a)
            inside = np.flatnonzero(_subtree(tree, lower))
            attach_to = int(inside[int(rng.integers(len(inside)))])
            new_tree = tree.swap_subtrees(a, b, attach_to=attach_to)
            size_d = len(inside)
            size_n = int(tree.subtree_sizes[upper]) - size_d
            log_attach_forward, log_attach_reverse = math.log(size_d), math.log(size_n)
        else:
            new_tree = tree.swap_subtrees(a, b)
            log_attach_forward = log_attach_reverse = 0.0

        log_pairs_new = math.log(_non_root_pairs(n) - _sibling_pairs(new_tree.parent))
        return Proposal(
            tree=new_tree,
            log_q_forward=-log_pairs_old - log_attach_forward,
            log_q_reverse=-log_pairs_new - log_attach_reverse,
            changed_nodes=changed,
        )


class MoveMutation(TreeMove):
    """Move one mutation to another node (the root included); topology unchanged.

    Choices: a movable mutation uniformly (included, and either on the root or
    sharing its node with another mutation, so no node becomes empty), then a
    target uniformly among the other nodes. The reverse moves it back; the
    number of movable mutations can differ in the new tree.
    """

    name = "move_mutation"
    reverse_name = "move_mutation"

    def is_applicable(self, tree: Tree) -> bool:
        """At least one movable mutation and another node to move it to.

        Equivalent to counting movable mutations: a root mutation is always
        movable, and otherwise some non-root node carries two or more mutations
        exactly when there are more of them than non-root nodes.
        """
        if tree.n_nodes < 2:
            return False
        on_root = tree.mutation_node == 0
        if on_root.any():
            return True
        return int((tree.mutation_node > 0).sum()) > tree.n_nodes - 1

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Move a random movable mutation to a random other node."""
        n = tree.n_nodes
        mutation_node = tree.mutation_node
        included = mutation_node >= 0
        counts = np.bincount(mutation_node[included], minlength=n)
        node = np.where(included, mutation_node, 0)
        movable = np.flatnonzero(included & ((node == 0) | (counts[node] >= 2)))
        mutation = int(movable[int(rng.integers(len(movable)))])
        source = int(mutation_node[mutation])
        target = int(rng.integers(n - 1))
        target += target >= source
        new_tree = tree.move_mutation(mutation, target)

        # Only the mutations on the source and target nodes can change status.
        count_s, count_t = int(counts[source]), int(counts[target])
        movable_new = (
            len(movable)
            - _movable_on(source, count_s)
            - _movable_on(target, count_t)
            + _movable_on(source, count_s - 1)
            + _movable_on(target, count_t + 1)
        )
        log_targets = math.log(n - 1)
        return Proposal(
            tree=new_tree,
            log_q_forward=-math.log(len(movable)) - log_targets,
            log_q_reverse=-math.log(movable_new) - log_targets,
            changed_nodes=np.flatnonzero(
                _subtree(tree, source) ^ _subtree(tree, target)
            ),
        )


def _movable_on(node: int, count: int) -> int:
    """How many of the ``count`` mutations on ``node`` can move without
    emptying it: all on the root, all if there are two or more, else none."""
    return count if node == 0 or count >= 2 else 0


@dataclass(frozen=True)
class MoveSet:
    """Weighted moves: the single entry point for proposals and their complete
    Hastings correction.

    Each iteration, ``propose`` picks one of the moves applicable in the current
    tree, with probability proportional to its weight, lets it propose, and adds
    the selection probabilities of both directions to the proposal (``complete``).
    The pick uses exactly one ``rng.random()`` draw per proposal.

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

    @classmethod
    def default(cls, *, debug: bool = False) -> "MoveSet":
        """The fixed-dimension moves with equal weights: ``PruneReattach``,
        ``SwapNodeLabels``, ``SwapSubtrees`` and ``MoveMutation``."""
        return cls(
            moves=(PruneReattach(), SwapNodeLabels(), SwapSubtrees(), MoveMutation()),
            weights=(1.0, 1.0, 1.0, 1.0),
            debug=debug,
        )

    def propose(self, tree: Tree, rng: np.random.Generator) -> Proposal:
        """Pick an applicable move, let it propose, and complete the proposal.

        Returns:
            The move's proposal, completed as by ``complete``.

        Raises:
            ValueError: if no move applies in ``tree``, or, in debug mode, if the
                proposal fails a check.
        """
        weights = self._applicable_weights(tree)
        total = sum(weights)
        if total == 0:
            raise ValueError("No move in the set is applicable to this tree.")
        threshold = rng.random() * total
        cumulative = 0.0
        index = -1
        for i, weight in enumerate(weights):
            if weight > 0:
                index = i
                cumulative += weight
                if threshold < cumulative:
                    break
        proposal = self.moves[index].propose(tree, rng)
        return self._complete(tree, index, weights, proposal)

    def complete(self, tree: Tree, move_name: str, proposal: Proposal) -> Proposal:
        """Fill in the selection fields of a proposal that ``move_name`` made
        from ``tree``, exactly as ``propose`` does.

        Returns:
            A copy of ``proposal`` with ``move_name``, ``log_sel_forward`` (this
            move in ``tree``) and ``log_sel_reverse`` (the reverse move in the
            proposed tree) set. In debug mode it is checked first.

        Raises:
            ValueError: if no move is called ``move_name``, or, in debug mode, if
                the proposal fails a check.
        """
        index = self._index.get(move_name)
        if index is None:
            raise ValueError(f"unknown move {move_name!r}.")
        return self._complete(tree, index, self._applicable_weights(tree), proposal)

    def _complete(
        self, tree: Tree, index: int, weights: list[float], proposal: Proposal
    ) -> Proposal:
        """``complete``, given the move's index and ``tree``'s applicable
        weights (which ``propose`` has already computed)."""
        move = self.moves[index]
        completed = Proposal(
            tree=proposal.tree,
            log_q_forward=proposal.log_q_forward,
            log_q_reverse=proposal.log_q_reverse,
            changed_nodes=proposal.changed_nodes,
            move_name=move.name,
            log_sel_forward=self._log_selection_prob(index, weights),
            log_sel_reverse=self._log_selection_prob(
                self._index[move.reverse_name],
                self._applicable_weights(proposal.tree),
            ),
        )
        if self.debug:
            _check_proposal(tree, completed)
        return completed

    def _applicable_weights(self, tree: Tree) -> list[float]:
        """Each move's weight, or 0 where it doesn't apply in ``tree``."""
        return [
            weight if move.is_applicable(tree) else 0.0
            for move, weight in zip(self.moves, self.weights, strict=True)
        ]

    @staticmethod
    def _log_selection_prob(index: int, weights: list[float]) -> float:
        """``log(weights[index] / sum(weights))``, or ``-inf`` if it is 0."""
        if weights[index] == 0:
            return -math.inf
        return math.log(weights[index] / sum(weights))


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
