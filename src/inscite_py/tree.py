"""Node trees for clonal tree inference (COMPASS-style representation).

A ``Tree`` is a rooted tree over *nodes* (clones), with every mutation placed on
the node where it is acquired:

- ``parent[v]`` is the parent node of node ``v``. The root is node 0, with
  ``parent[0] == -1``; this matches INSCITE's clone-0-is-reference convention.
- ``mutation_node[m]`` is the node at which mutation ``m`` is acquired. It may be
  the root (a mutation shared by every cell); ``-1`` means the mutation is excluded
  from the tree.
- ``variant_names[m]`` names mutation ``m``.

Every non-root node must carry at least one (non-excluded) mutation: an empty node
can never be supported by data. The root is exempt.

``Tree`` is a pure, immutable data structure. How trees are changed during a search
(random moves and their proposal probabilities) lives outside this module.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np

__all__ = ["Tree"]

_ROOT = 0
_EXCLUDED = -1


def _as_frozen_int_array(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    """Copy ``values`` into a read-only 1-D int64 array.

    Raises:
        ValueError: if ``values`` isn't 1-D.
    """
    array = np.array(values, dtype=np.int64, copy=True)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}.")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Tree:
    """A rooted node tree with mutations placed on nodes.

    Inputs are copied into read-only integer arrays and validated on construction.
    Equality is identity (``eq=False``): numpy fields don't support value equality
    with ``==``.

    Attributes:
        parent: ``(n_nodes,)`` parent node of each node; ``parent[0] == -1``.
        mutation_node: ``(n_mutations,)`` node acquiring each mutation, or ``-1``
            for an excluded mutation.
        variant_names: ``(n_mutations,)`` unique mutation names, aligned with
            ``mutation_node``.
    """

    parent: np.ndarray
    mutation_node: np.ndarray
    variant_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Normalise the fields and validate the tree.

        Raises:
            ValueError: if the arrays aren't 1-D, the parent vector isn't a tree
                rooted at node 0, a ``mutation_node`` entry is out of range,
                ``variant_names`` is misaligned or not unique, or a non-root node
                carries no mutation.
        """
        parent = _as_frozen_int_array(self.parent, "parent")
        mutation_node = _as_frozen_int_array(self.mutation_node, "mutation_node")
        variant_names = tuple(self.variant_names)
        object.__setattr__(self, "parent", parent)
        object.__setattr__(self, "mutation_node", mutation_node)
        object.__setattr__(self, "variant_names", variant_names)

        _validate_parent(parent)
        n_nodes = len(parent)
        bad = (mutation_node < _EXCLUDED) | (mutation_node >= n_nodes)
        if bad.any():
            raise ValueError(
                f"mutation_node entries must be -1 (excluded) or a node in "
                f"[0, {n_nodes}); got {mutation_node[bad].tolist()}."
            )
        if len(variant_names) != len(mutation_node):
            raise ValueError(
                f"variant_names has {len(variant_names)} entries but mutation_node "
                f"has {len(mutation_node)}."
            )
        if len(set(variant_names)) != len(variant_names):
            raise ValueError("variant_names must be unique.")

        carries_mutation = np.zeros(n_nodes, dtype=bool)
        carries_mutation[mutation_node[mutation_node != _EXCLUDED]] = True
        carries_mutation[_ROOT] = True
        if not carries_mutation.all():
            empty = np.flatnonzero(~carries_mutation).tolist()
            raise ValueError(
                f"Non-root nodes {empty} are empty: every non-root node must carry "
                "at least one non-excluded mutation."
            )

    @property
    def n_nodes(self) -> int:
        """Number of nodes, including the root."""
        return len(self.parent)

    @property
    def n_mutations(self) -> int:
        """Number of mutations, including excluded ones."""
        return len(self.mutation_node)

    # ------------------------------------------------------------------
    # Cached derived quantities
    #
    # Computed on first access and kept on the instance. This is safe because a
    # Tree never changes; a modified tree is a new instance with an empty cache.
    #
    # Ancestry is answered from preorder intervals: in depth-first preorder a
    # subtree is a contiguous range, so node ``a`` is an ancestor-or-self of ``d``
    # iff ``tin[a] <= tin[d] < tin[a] + size[a]``. Subtree and ancestor queries
    # therefore cost O(1) or O(n) and never build the n x n matrix; the matrix is
    # built (in one broadcast) only when something asks for it.
    # ------------------------------------------------------------------

    @cached_property
    def children(self) -> tuple[tuple[int, ...], ...]:
        """Children of each node, in ascending order."""
        parent = self.parent.tolist()
        children: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for child in range(1, self.n_nodes):
            children[parent[child]].append(child)
        return tuple(map(tuple, children))

    @cached_property
    def _dft_list(self) -> list[int]:
        """``dft_order`` as a plain list (fast scalar access)."""
        children = self.children
        order: list[int] = []
        stack = [_ROOT]
        while stack:
            node = stack.pop()
            order.append(node)
            stack.extend(reversed(children[node]))
        return order

    @cached_property
    def dft_order(self) -> np.ndarray:
        """``(n_nodes,)`` nodes in depth-first preorder from the root.

        Every parent comes before its children, and siblings are visited in
        ascending order. Read-only.
        """
        order = np.array(self._dft_list, dtype=np.int64)
        order.setflags(write=False)
        return order

    @cached_property
    def _intervals(self) -> tuple[list[int], list[int]]:
        """Each node's preorder position ``tin`` and subtree size, as lists."""
        order = self._dft_list
        parent = self.parent.tolist()
        size = [1] * self.n_nodes
        for node in reversed(order[1:]):
            size[parent[node]] += size[node]
        tin = [0] * self.n_nodes
        for position, node in enumerate(order):
            tin[node] = position
        return tin, size

    @cached_property
    def _tin(self) -> np.ndarray:
        """``(n_nodes,)`` each node's position in ``dft_order``."""
        return np.array(self._intervals[0], dtype=np.int64)

    @cached_property
    def subtree_sizes(self) -> np.ndarray:
        """``(n_nodes,)`` number of nodes in each node's subtree, itself
        included. Read-only."""
        sizes = np.array(self._intervals[1], dtype=np.int64)
        sizes.setflags(write=False)
        return sizes

    @cached_property
    def node_ancestor_matrix(self) -> np.ndarray:
        """``(n_nodes, n_nodes)`` bool; ``[a, d]`` is True if ``a`` is ``d`` or an
        ancestor of ``d``. Read-only. Built only when asked for; subtree and
        ancestor queries don't need it."""
        tin = self._tin
        end = tin + self.subtree_sizes
        matrix = (tin[:, None] <= tin[None, :]) & (tin[None, :] < end[:, None])
        matrix.setflags(write=False)
        return matrix

    def is_ancestor(self, ancestor: int, descendant: int) -> bool:
        """Whether ``ancestor`` is ``descendant`` or one of its ancestors."""
        tin, size = self._intervals
        start = tin[ancestor]
        return start <= tin[descendant] < start + size[ancestor]

    def subtree_mask(self, node: int) -> np.ndarray:
        """``(n_nodes,)`` bool mask of ``node`` and its descendants.

        Raises:
            ValueError: if ``node`` is not a node.
        """
        self._check_node(node, "node")
        tin, size = self._intervals
        start = tin[node]
        position = self._tin
        return (position >= start) & (position < start + size[node])

    @cached_property
    def genotype_alt(self) -> np.ndarray:
        """``(n_nodes, n_mutations)`` int; alt-allele copies of each mutation in
        each node.

        A node carries a mutation (1 copy) if the mutation is placed on the node
        itself or on one of its ancestors, the root included. Excluded mutations
        are 0 in every node. Read-only.
        """
        genotype = np.zeros((self.n_nodes, self.n_mutations), dtype=np.int64)
        included = self.mutation_node != _EXCLUDED
        genotype[:, included] = self.node_ancestor_matrix[
            self.mutation_node[included]
        ].T
        genotype.setflags(write=False)
        return genotype

    @cached_property
    def genotype_total(self) -> np.ndarray:
        """``(n_nodes, n_mutations)`` int; total allele copies at each mutation's
        locus in each node.

        Diploid (2) everywhere for now. It has the same shape as ``genotype_alt``
        so that copy-number states can change it later without changing its
        consumers. Read-only.
        """
        total = np.full((self.n_nodes, self.n_mutations), 2, dtype=np.int64)
        total.setflags(write=False)
        return total

    def as_key(self) -> tuple[bytes, bytes]:
        """A hashable key identifying the tree, for score caches and visit counts.

        Two trees over the same mutations have equal keys exactly when their
        ``parent`` and ``mutation_node`` arrays are equal. ``variant_names`` is
        not part of the key, so don't mix trees over different mutations in one
        cache.
        """
        return (self.parent.tobytes(), self.mutation_node.tobytes())

    # ------------------------------------------------------------------
    # Helpers for counting a move's choices
    # ------------------------------------------------------------------

    @cached_property
    def non_root_nodes(self) -> np.ndarray:
        """``(n_nodes - 1,)`` all nodes except the root, ascending. Read-only."""
        nodes = np.arange(1, self.n_nodes, dtype=np.int64)
        nodes.setflags(write=False)
        return nodes

    def descendants(self, node: int) -> np.ndarray:
        """Strict descendants of ``node`` (not the node itself), ascending."""
        below = self.subtree_mask(node)
        below[node] = False
        return np.flatnonzero(below)

    def non_descendants(self, node: int) -> np.ndarray:
        """Nodes outside ``node``'s subtree (the node itself excluded), ascending.

        These are exactly the nodes ``node`` can be reattached to, its current
        parent included.
        """
        return np.flatnonzero(~self.subtree_mask(node))

    # ------------------------------------------------------------------
    # Edit primitives
    #
    # Deterministic: each returns a new Tree and leaves this one unchanged. They
    # raise instead of returning an invalid tree or a no-op, so a buggy move fails
    # loudly. Results are built with `_trusted`, which skips the O(n) validation;
    # the checks here are the O(1)/O(n_mutations) ones each edit needs.
    # ------------------------------------------------------------------

    def reattach(self, node: int, new_parent: int) -> "Tree":
        """Move the subtree rooted at ``node`` under ``new_parent``.

        Raises:
            ValueError: if either is not a node, ``node`` is the root,
                ``new_parent`` is in ``node``'s subtree (including ``node``
                itself), or ``new_parent`` is already ``node``'s parent.
        """
        self._check_node(node, "node")
        self._check_node(new_parent, "new_parent")
        if node == _ROOT:
            raise ValueError("The root can't be reattached.")
        if self.is_ancestor(node, new_parent):
            raise ValueError(
                f"new_parent {new_parent} is in the subtree of node {node}; "
                "reattaching would create a cycle."
            )
        if self.parent[node] == new_parent:
            raise ValueError(f"Node {new_parent} is already the parent of {node}.")
        parent = self.parent.copy()
        parent[node] = new_parent
        return self._trusted(parent, self.mutation_node, self.variant_names)

    def swap_mutation_sets(self, a: int, b: int) -> "Tree":
        """Exchange the mutation sets of nodes ``a`` and ``b``; topology unchanged.

        Raises:
            ValueError: if either is not a node, ``a == b``, or the swap would
                leave a non-root node empty (swapping with an unmutated root).
        """
        self._check_node(a, "a")
        self._check_node(b, "b")
        if a == b:
            raise ValueError(f"Can't swap node {a}'s mutations with the same node.")
        on_a = self.mutation_node == a
        on_b = self.mutation_node == b
        for node, receives in ((a, on_b), (b, on_a)):
            if node != _ROOT and not receives.any():
                raise ValueError(f"Swapping would leave node {node} empty.")
        mutation_node = self.mutation_node.copy()
        mutation_node[on_a] = b
        mutation_node[on_b] = a
        return self._trusted(self.parent, mutation_node, self.variant_names)

    def move_mutation(self, mutation: int, node: int) -> "Tree":
        """Place ``mutation`` on ``node`` (the root allowed); topology unchanged.

        Raises:
            ValueError: if ``mutation`` or ``node`` is out of range (``-1``
                included: excluding is not an edit here), ``mutation`` is
                excluded, already on ``node``, or alone on a non-root node that
                the move would leave empty.
        """
        if not 0 <= mutation < self.n_mutations:
            raise ValueError(f"mutation {mutation} is not in [0, {self.n_mutations}).")
        self._check_node(node, "node")
        source = int(self.mutation_node[mutation])
        if source == _EXCLUDED:
            raise ValueError(
                f"mutation {mutation} is excluded; including it is not an edit here."
            )
        if source == node:
            raise ValueError(f"mutation {mutation} is already on node {node}.")
        if source != _ROOT and (self.mutation_node == source).sum() == 1:
            raise ValueError(
                f"Moving mutation {mutation} would leave node {source} empty."
            )
        mutation_node = self.mutation_node.copy()
        mutation_node[mutation] = node
        return self._trusted(self.parent, mutation_node, self.variant_names)

    def swap_subtrees(self, a: int, b: int, attach_to: int | None = None) -> "Tree":
        """Swap the subtrees of two non-root nodes (SCITE's swap-subtrees edit).

        The order of ``a`` and ``b`` doesn't matter.

        - Unrelated nodes (neither is an ancestor of the other) exchange parents;
          each keeps its own subtree. ``attach_to`` must be None.
        - Related nodes: the descendant (``lower``) moves with its subtree to the
          ancestor's (``upper``'s) old parent, and ``upper`` (with the rest of its
          subtree) is attached to ``attach_to``, which must lie in ``lower``'s
          subtree (``lower`` included).

        Raises:
            ValueError: if either is not a node, ``a == b``, either is the root,
                the nodes are siblings (a no-op), or ``attach_to`` is given for
                unrelated nodes, missing for related ones, or outside ``lower``'s
                subtree.
        """
        self._check_node(a, "a")
        self._check_node(b, "b")
        if a == b:
            raise ValueError(f"Can't swap node {a}'s subtree with the same node.")
        if _ROOT in (a, b):
            raise ValueError("The root's subtree can't be swapped.")

        parent = self.parent.copy()
        if self.is_ancestor(a, b) or self.is_ancestor(b, a):
            upper, lower = (a, b) if self.is_ancestor(a, b) else (b, a)
            if attach_to is None:
                raise ValueError(
                    f"Nodes {upper} and {lower} are related: attach_to is required."
                )
            self._check_node(attach_to, "attach_to")
            if not self.is_ancestor(lower, attach_to):
                raise ValueError(
                    f"attach_to {attach_to} is not in the subtree of node {lower}."
                )
            parent[lower] = self.parent[upper]
            parent[upper] = attach_to
        else:
            if attach_to is not None:
                raise ValueError(
                    f"Nodes {a} and {b} are unrelated: attach_to must be None."
                )
            if self.parent[a] == self.parent[b]:
                raise ValueError(
                    f"Nodes {a} and {b} are siblings: swapping them is a no-op."
                )
            parent[a], parent[b] = self.parent[b], self.parent[a]
        return self._trusted(parent, self.mutation_node, self.variant_names)

    @classmethod
    def _trusted(
        cls,
        parent: np.ndarray,
        mutation_node: np.ndarray,
        variant_names: tuple[str, ...],
    ) -> Self:
        """Build a tree from arrays already known to be valid, skipping
        ``__post_init__``.

        Arrays are stored as given (made read-only, not copied), so callers pass
        fresh copies for the arrays they changed and may share the rest.
        """
        tree = cls.__new__(cls)
        for array in (parent, mutation_node):
            array.setflags(write=False)
        object.__setattr__(tree, "parent", parent)
        object.__setattr__(tree, "mutation_node", mutation_node)
        object.__setattr__(tree, "variant_names", variant_names)
        return tree

    def _check_node(self, value: int, name: str) -> None:
        """Raise ``ValueError`` if ``value`` is not a node index."""
        if not 0 <= value < self.n_nodes:
            raise ValueError(f"{name} {value} is not a node in [0, {self.n_nodes}).")

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def plot_tree(
        self, path: str | Path | None = None, *, with_cells: bool = False
    ) -> str:
        """Render the tree in Graphviz DOT format (``.gv``).

        Each node is a box labelled with its index (``root`` for node 0) and the
        names of the mutations it acquires. Excluded mutations are left out.
        Render the file with e.g. ``dot -Tpdf tree.gv -o tree.pdf``.

        Args:
            path: if given, the DOT text is also written to this file.
            with_cells: also draw the cells attached to each node. Not implemented
                yet.

        Returns:
            The DOT text.

        Raises:
            NotImplementedError: if ``with_cells`` is True.
        """
        if with_cells:
            raise NotImplementedError(
                "plot_tree(with_cells=True) isn't implemented yet."
            )

        node_mutations: list[list[str]] = [[] for _ in range(self.n_nodes)]
        for name, node in zip(self.variant_names, self.mutation_node, strict=True):
            if node != _EXCLUDED:
                node_mutations[node].append(name)

        lines = ["digraph tree {", "    node [shape=box];"]
        for node, names in enumerate(node_mutations):
            title = "root" if node == _ROOT else str(node)
            label = "\\n".join(_escape_dot(text) for text in [title, *names])
            lines.append(f'    {node} [label="{label}"];')
        for child in range(1, self.n_nodes):
            lines.append(f"    {self.parent[child]} -> {child};")
        lines.append("}")
        dot = "\n".join(lines) + "\n"

        if path is not None:
            Path(path).write_text(dot)
        return dot

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_mutation_parent_vector(
        cls, parent_vector: Sequence[int], *, variant_names: Sequence[str]
    ) -> Self:
        """Build a tree from a SCITE/B-SCITE mutation parent vector.

        In that layout, ``parent_vector[i]`` is the parent of mutation ``i`` and the
        root is ``n = len(parent_vector)``. Each mutation becomes its own node:
        mutation ``i`` -> node ``i + 1``, root ``n`` -> node 0.

        Args:
            parent_vector: ``(n_mutations,)`` SCITE-style parent vector.
            variant_names: names aligned with ``parent_vector``.

        Raises:
            ValueError: if the lengths differ, an entry is outside ``[0, n]``, or
                the vector doesn't form a tree.
        """
        vector = np.asarray(parent_vector, dtype=np.int64)
        n = len(variant_names)
        if vector.ndim != 1 or len(vector) != n:
            raise ValueError(
                f"parent vector has shape {vector.shape}, expected ({n},) to match "
                "variant_names."
            )
        if ((vector < 0) | (vector > n)).any():
            raise ValueError(
                f"parent vector entries must lie in [0, {n}] (root = {n})."
            )
        parent = np.empty(n + 1, dtype=np.int64)
        parent[_ROOT] = -1
        parent[1:] = np.where(vector == n, _ROOT, vector + 1)
        return cls(
            parent=parent,
            mutation_node=np.arange(1, n + 1),
            variant_names=tuple(variant_names),
        )

    @classmethod
    def from_bscite_matrices(
        cls,
        path: str | Path,
        *,
        mutation_order_path: str | Path,
        score: str = "OPTIMAL_COMBINED_SCORE",
    ) -> Self:
        """Load a tree from B-SCITE's ``.matrices`` output.

        The file starts with ``NUM_MUTATIONS\\t<n>`` and contains lines
        ``PARENT_VECTOR_<score>\\t<space-separated ints>``; everything else (the
        ancestry matrices) is skipped. Mutation names come from
        ``mutation_order.txt``, one per line, in B-SCITE's row order.

        Args:
            path: the ``.matrices`` file.
            mutation_order_path: the ``mutation_order.txt`` file.
            score: which parent vector to read, e.g. ``OPTIMAL_COMBINED_SCORE``,
                ``OPTIMAL_SC_SCORE`` or ``SECOND_BEST_BULK_SCORE``.

        Raises:
            ValueError: if the ``NUM_MUTATIONS`` header or the requested parent
                vector is missing, or the lengths of the parent vector and
                ``mutation_order`` don't match ``NUM_MUTATIONS``.
        """
        lines = Path(path).read_text().splitlines()
        if not lines or not lines[0].startswith("NUM_MUTATIONS"):
            raise ValueError(f"{path} doesn't start with a NUM_MUTATIONS line.")
        n = int(lines[0].split("\t")[1])

        key = f"PARENT_VECTOR_{score}"
        for line in lines:
            name, _, values = line.partition("\t")
            if name == key:
                parent_vector = [int(v) for v in values.split()]
                break
        else:
            raise ValueError(f"{path} has no {key} line.")
        if len(parent_vector) != n:
            raise ValueError(
                f"{path}: NUM_MUTATIONS is {n} but {key} has "
                f"{len(parent_vector)} entries."
            )

        names = [
            line.strip()
            for line in Path(mutation_order_path).read_text().splitlines()
            if line.strip()
        ]
        if len(names) != n:
            raise ValueError(
                f"mutation_order file {mutation_order_path} lists {len(names)} "
                f"mutations but NUM_MUTATIONS is {n}."
            )
        return cls.from_mutation_parent_vector(parent_vector, variant_names=names)

    @classmethod
    def random(
        cls,
        variant_names: Sequence[str],
        *,
        rng: np.random.Generator,
        n_nodes: int | None = None,
    ) -> Self:
        """Draw a random tree carrying every mutation.

        The topology is uniform over trees on ``n_nodes`` labelled nodes rooted at
        node 0 (a random Prüfer sequence). Mutations are placed on non-root nodes:
        a random permutation gives each non-root node one mutation, and the rest go
        to uniformly random non-root nodes. No mutation is placed on the root or
        excluded.

        Args:
            variant_names: mutation names.
            rng: random generator.
            n_nodes: number of nodes including the root, in
                ``[2, n_mutations + 1]``. Defaults to ``n_mutations + 1``, one
                mutation per node (the SCITE special case).

        Raises:
            ValueError: if ``n_nodes`` is outside ``[2, n_mutations + 1]``.
        """
        names = tuple(variant_names)
        n_mutations = len(names)
        if n_nodes is None:
            n_nodes = n_mutations + 1
        if not 2 <= n_nodes <= n_mutations + 1:
            raise ValueError(
                f"n_nodes must lie in [2, {n_mutations + 1}] (the root plus 1 to "
                f"n_mutations non-empty nodes), got {n_nodes}."
            )

        parent = _random_parent_vector(n_nodes, rng)
        order = rng.permutation(n_mutations)
        mutation_node = np.empty(n_mutations, dtype=np.int64)
        n_non_root = n_nodes - 1
        mutation_node[order[:n_non_root]] = np.arange(1, n_nodes)
        mutation_node[order[n_non_root:]] = rng.integers(
            1, n_nodes, size=n_mutations - n_non_root
        )
        return cls(parent=parent, mutation_node=mutation_node, variant_names=names)


def _escape_dot(text: str) -> str:
    """Escape backslashes and double quotes for a quoted DOT string."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _validate_parent(parent: np.ndarray) -> None:
    """Check that ``parent`` is a tree rooted at node 0.

    Raises:
        ValueError: if node 0 isn't the unique root, an entry is out of range, or
            some node never reaches the root (a cycle).
    """
    n_nodes = len(parent)
    if n_nodes == 0 or parent[_ROOT] != -1:
        raise ValueError("parent[0] must be -1: node 0 is the root.")
    others = parent[1:]
    if (others == -1).any():
        roots = (np.flatnonzero(others == -1) + 1).tolist()
        raise ValueError(
            f"Only node 0 may be a root; nodes {roots} also have parent -1."
        )
    if ((others < 0) | (others >= n_nodes)).any():
        raise ValueError(
            f"parent entries must lie in [0, {n_nodes}) for non-root nodes."
        )

    # Each node is resolved at most once: walk up until reaching a node already
    # known to reach the root, then mark the whole path.
    reaches_root = np.zeros(n_nodes, dtype=bool)
    reaches_root[_ROOT] = True
    for start in range(1, n_nodes):
        path: list[int] = []
        node = start
        while not reaches_root[node]:
            if len(path) >= n_nodes:
                raise ValueError(
                    f"parent vector contains a cycle: node {start} never reaches "
                    "the root."
                )
            path.append(node)
            node = int(parent[node])
        reaches_root[path] = True


def _random_parent_vector(n_nodes: int, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random tree on ``n_nodes`` labelled nodes, rooted at node 0.

    Decodes a uniform random Prüfer sequence (uniform over unrooted labelled trees),
    then orients every edge towards node 0.
    """
    parent = np.full(n_nodes, -1, dtype=np.int64)
    if n_nodes == 1:
        return parent
    sequence = rng.integers(0, n_nodes, size=n_nodes - 2)
    degree = np.ones(n_nodes, dtype=np.int64)
    np.add.at(degree, sequence, 1)
    neighbours: list[list[int]] = [[] for _ in range(n_nodes)]
    for value in sequence:
        leaf = int(np.flatnonzero(degree == 1)[0])
        neighbours[leaf].append(int(value))
        neighbours[int(value)].append(leaf)
        degree[leaf] -= 1
        degree[value] -= 1
    u, v = np.flatnonzero(degree == 1)
    neighbours[u].append(int(v))
    neighbours[v].append(int(u))

    stack = [_ROOT]
    visited = np.zeros(n_nodes, dtype=bool)
    visited[_ROOT] = True
    while stack:
        node = stack.pop()
        for child in neighbours[node]:
            if not visited[child]:
                visited[child] = True
                parent[child] = node
                stack.append(child)
    return parent
