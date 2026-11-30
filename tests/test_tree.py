"""Tests for `inscite_py.tree.Tree`: the dataclass, its validation, its
constructors, its cached derived quantities, its edit primitives, and its Graphviz
export.

Representation under test (COMPASS-style node tree):
- `parent[v]` is the parent node of node `v`. The root is node 0, with
  `parent[0] == -1`.
- `mutation_node[m]` is the node at which mutation `m` is acquired. It may be the
  root (a mutation shared by all cells); `-1` means the mutation is excluded from
  the tree.
- `variant_names[m]` names mutation `m`.

"""

from pathlib import Path

import numpy as np
import pytest

from inscite_py.tree import Tree

VARIANT_NAMES = ("chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A")


# ---------------------------------------------------------------------------
# Small factories
# ---------------------------------------------------------------------------


def _chain_tree() -> Tree:
    """root(0) -> 1 -> 2, with mutation 0 on node 1 and mutations 1 and 2 together
    on node 2 (a node carrying several mutations)."""
    return Tree(
        parent=np.array([-1, 0, 1]),
        mutation_node=np.array([1, 2, 2]),
        variant_names=VARIANT_NAMES,
    )


BRANCHING_NAMES = (
    "chr1:100:C/T",
    "chr1:200:A/G",
    "chr1:300:G/A",
    "chr1:400:T/C",
    "chr1:500:C/A",
    "chr1:600:G/T",
)


def _branching_tree() -> Tree:
    """A branching tree with a mutated root and an excluded mutation:

        root(0) [m4]
        ├── 1 [m0]
        │   ├── 3 [m2]
        │   └── 4 [m3]
        └── 2 [m1]

    m5 is excluded (-1)."""
    return Tree(
        parent=[-1, 0, 0, 1, 1],
        mutation_node=[1, 2, 3, 4, 0, -1],
        variant_names=BRANCHING_NAMES,
    )


def _write_matrices(path: Path, **parent_vectors: list[int]) -> Path:
    """A minimal B-SCITE-style `.matrices` file: a `NUM_MUTATIONS` header plus one
    `PARENT_VECTOR_<key>` line per keyword argument (tab after the key, spaces
    between entries, as in B-SCITE's real output). The real file's ancestry matrix
    blocks are left out; the parser must skip anything it doesn't need."""
    n = len(next(iter(parent_vectors.values())))
    lines = [f"NUM_MUTATIONS\t{n}", "ANCESTRY_MATRIX_OPTIMAL_COMBINED_SCORE"]
    lines += ["0 " * n] * n  # stand-in ancestry block, ignored by the parser
    for key, vector in parent_vectors.items():
        lines.append(f"PARENT_VECTOR_{key}\t" + " ".join(map(str, vector)) + " ")
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_mutation_order(path: Path, names=VARIANT_NAMES) -> Path:
    path.write_text("\n".join(names) + "\n")
    return path


# ---------------------------------------------------------------------------
# Construction and validation
# ---------------------------------------------------------------------------


def test_valid_tree_exposes_sizes_and_fields():
    tree = _chain_tree()

    assert tree.n_nodes == 3
    assert tree.n_mutations == 3
    assert tree.variant_names == VARIANT_NAMES
    np.testing.assert_array_equal(tree.parent, [-1, 0, 1])
    np.testing.assert_array_equal(tree.mutation_node, [1, 2, 2])


def test_accepts_lists_and_stores_read_only_int_arrays():
    """Inputs are normalised to integer numpy arrays. They are made read-only, so a
    frozen `Tree` can't be changed through its arrays either."""
    tree = Tree(parent=[-1, 0], mutation_node=[1], variant_names=["chr1:100:C/T"])

    assert isinstance(tree.parent, np.ndarray)
    assert np.issubdtype(tree.parent.dtype, np.integer)
    assert np.issubdtype(tree.mutation_node.dtype, np.integer)
    assert tree.variant_names == ("chr1:100:C/T",)
    with pytest.raises(ValueError):
        tree.parent[1] = 0
    with pytest.raises(ValueError):
        tree.mutation_node[0] = 1


def test_input_arrays_are_copied_not_aliased():
    parent = np.array([-1, 0])
    tree = Tree(parent=parent, mutation_node=[1], variant_names=["chr1:100:C/T"])

    parent[1] = 5

    np.testing.assert_array_equal(tree.parent, [-1, 0])


def test_rejects_empty_non_root_node():
    """Every non-root node must carry at least one mutation. An empty node can
    never be supported by data, so it's meaningless and would only inflate the
    tree space."""
    with pytest.raises(ValueError, match="empty"):
        Tree(parent=[-1, 0, 0], mutation_node=[1], variant_names=["chr1:100:C/T"])


def test_rejects_node_made_empty_by_exclusion():
    """A node whose only mutation is excluded (-1) counts as empty too."""
    with pytest.raises(ValueError, match="empty"):
        Tree(
            parent=[-1, 0, 0],
            mutation_node=[1, -1],
            variant_names=["chr1:100:C/T", "chr1:200:A/G"],
        )


def test_root_only_tree_with_all_mutations_excluded_is_allowed():
    """The root is exempt from the empty-node rule: it may carry no mutations."""
    tree = Tree(parent=[-1], mutation_node=[-1], variant_names=["chr1:100:C/T"])

    assert tree.n_nodes == 1


def test_mutation_on_root_is_allowed():
    """A mutation on the root is shared by every cell (clonal/truncal)."""
    tree = Tree(
        parent=[-1, 0],
        mutation_node=[0, 1],
        variant_names=["chr1:100:C/T", "chr1:200:A/G"],
    )

    assert tree.mutation_node.tolist() == [0, 1]


def test_root_only_tree_with_all_mutations_on_root_is_allowed():
    tree = Tree(
        parent=[-1],
        mutation_node=[0, 0],
        variant_names=["chr1:100:C/T", "chr1:200:A/G"],
    )

    assert tree.n_nodes == 1


def test_excluded_mutation_is_allowed():
    tree = Tree(
        parent=[-1, 0],
        mutation_node=[1, -1],
        variant_names=["chr1:100:C/T", "chr1:200:A/G"],
    )

    assert tree.mutation_node[1] == -1


@pytest.mark.parametrize(
    ("parent", "match"),
    [
        ([0, 0, 1], "root"),  # node 0 isn't marked as the root
        ([-1, -1, 1], "root"),  # a second root
        ([-1, 0, 3], "parent"),  # parent index out of range
        ([-1, 0, -2], "parent"),  # negative parent other than the root's -1
        ([-1, 2, 1], "cycle"),  # 1 <-> 2 never reach the root
        ([-1, 1, 0], "cycle"),  # self-parent
    ],
)
def test_rejects_invalid_parent_vector(parent, match):
    with pytest.raises(ValueError, match=match):
        Tree(parent=parent, mutation_node=[1, 2, 2], variant_names=VARIANT_NAMES)


@pytest.mark.parametrize(
    "mutation_node",
    [
        [1, 3, 2],  # beyond the last node
        [1, -2, 2],  # negative other than the -1 "excluded" marker
    ],
)
def test_rejects_invalid_mutation_node(mutation_node):
    with pytest.raises(ValueError, match="mutation_node"):
        Tree(
            parent=[-1, 0, 1], mutation_node=mutation_node, variant_names=VARIANT_NAMES
        )


def test_rejects_variant_names_length_mismatch():
    with pytest.raises(ValueError, match="variant_names"):
        Tree(parent=[-1, 0, 1], mutation_node=[1, 2], variant_names=VARIANT_NAMES)


def test_rejects_duplicate_variant_names():
    with pytest.raises(ValueError, match="unique"):
        Tree(
            parent=[-1, 0],
            mutation_node=[1, 1],
            variant_names=["chr1:100:C/T", "chr1:100:C/T"],
        )


def test_rejects_non_one_dimensional_arrays():
    with pytest.raises(ValueError, match="1-D"):
        Tree(parent=[[-1, 0]], mutation_node=[1], variant_names=["chr1:100:C/T"])


# ---------------------------------------------------------------------------
# from_mutation_parent_vector (SCITE/B-SCITE layout -> node layout)
# ---------------------------------------------------------------------------


def test_from_mutation_parent_vector_relabels_root_to_zero():
    """SCITE vector [3, 0, 0] (root = 3): m0 under the root, m1 and m2 under m0.
    Node layout: m_i -> node i+1, so node 1 under the root, nodes 2 and 3 under
    node 1."""
    tree = Tree.from_mutation_parent_vector([3, 0, 0], variant_names=VARIANT_NAMES)

    np.testing.assert_array_equal(tree.parent, [-1, 0, 1, 1])
    np.testing.assert_array_equal(tree.mutation_node, [1, 2, 3])
    assert tree.variant_names == VARIANT_NAMES


def test_from_mutation_parent_vector_all_under_root():
    tree = Tree.from_mutation_parent_vector([3, 3, 3], variant_names=VARIANT_NAMES)

    np.testing.assert_array_equal(tree.parent, [-1, 0, 0, 0])


@pytest.mark.parametrize(
    "vector",
    [
        [3, 0],  # wrong length
        [3, 4, 0],  # entry beyond the root index
        [3, 2, 1],  # 1 <-> 2 cycle, never reaching the root
    ],
)
def test_from_mutation_parent_vector_rejects_invalid_vectors(vector):
    with pytest.raises(ValueError):
        Tree.from_mutation_parent_vector(vector, variant_names=VARIANT_NAMES)


# ---------------------------------------------------------------------------
# from_bscite_matrices
# ---------------------------------------------------------------------------


def test_from_bscite_matrices_reads_the_optimal_combined_parent_vector(tmp_path):
    matrices = _write_matrices(
        tmp_path / "output.matrices",
        OPTIMAL_COMBINED_SCORE=[3, 0, 0],
        SECOND_BEST_COMBINED_SCORE=[3, 3, 3],
        OPTIMAL_SC_SCORE=[3, 3, 1],
    )
    order = _write_mutation_order(tmp_path / "mutation_order.txt")

    tree = Tree.from_bscite_matrices(matrices, mutation_order_path=order)

    np.testing.assert_array_equal(tree.parent, [-1, 0, 1, 1])
    assert tree.variant_names == VARIANT_NAMES


def test_from_bscite_matrices_can_select_another_score(tmp_path):
    """B-SCITE writes several parent vectors (combined, single-cell-only and
    bulk-only, each optimal and second best); `score` picks one."""
    matrices = _write_matrices(
        tmp_path / "output.matrices",
        OPTIMAL_COMBINED_SCORE=[3, 0, 0],
        OPTIMAL_SC_SCORE=[3, 3, 1],
    )
    order = _write_mutation_order(tmp_path / "mutation_order.txt")

    tree = Tree.from_bscite_matrices(
        matrices, mutation_order_path=order, score="OPTIMAL_SC_SCORE"
    )

    np.testing.assert_array_equal(tree.parent, [-1, 0, 0, 2])


def test_from_bscite_matrices_rejects_missing_score_line(tmp_path):
    matrices = _write_matrices(
        tmp_path / "output.matrices", OPTIMAL_COMBINED_SCORE=[3, 0, 0]
    )
    order = _write_mutation_order(tmp_path / "mutation_order.txt")

    with pytest.raises(ValueError, match="OPTIMAL_BULK_SCORE"):
        Tree.from_bscite_matrices(
            matrices, mutation_order_path=order, score="OPTIMAL_BULK_SCORE"
        )


def test_from_bscite_matrices_rejects_missing_num_mutations_header(tmp_path):
    matrices = tmp_path / "output.matrices"
    matrices.write_text("PARENT_VECTOR_OPTIMAL_COMBINED_SCORE\t3 0 0\n")
    order = _write_mutation_order(tmp_path / "mutation_order.txt")

    with pytest.raises(ValueError, match="NUM_MUTATIONS"):
        Tree.from_bscite_matrices(matrices, mutation_order_path=order)


def test_from_bscite_matrices_rejects_mutation_order_length_mismatch(tmp_path):
    matrices = _write_matrices(
        tmp_path / "output.matrices", OPTIMAL_COMBINED_SCORE=[3, 0, 0]
    )
    order = _write_mutation_order(
        tmp_path / "mutation_order.txt", names=VARIANT_NAMES[:2]
    )

    with pytest.raises(ValueError, match="mutation_order"):
        Tree.from_bscite_matrices(matrices, mutation_order_path=order)


# ---------------------------------------------------------------------------
# random
# ---------------------------------------------------------------------------


def test_random_default_is_one_mutation_per_node():
    """The SCITE special case: n_mutations + 1 nodes, each non-root node carrying
    exactly one mutation."""
    tree = Tree.random(VARIANT_NAMES, rng=np.random.default_rng(0))

    assert tree.n_nodes == len(VARIANT_NAMES) + 1
    assert sorted(tree.mutation_node.tolist()) == [1, 2, 3]
    assert tree.variant_names == VARIANT_NAMES


def test_random_with_fewer_nodes_puts_every_mutation_in_the_tree():
    names = tuple(f"chr1:{100 * (i + 1)}:C/T" for i in range(10))

    tree = Tree.random(names, rng=np.random.default_rng(1), n_nodes=4)

    assert tree.n_nodes == 4
    assert set(tree.mutation_node.tolist()) == {1, 2, 3}


@pytest.mark.parametrize("n_nodes", [0, 1, 5])
def test_random_rejects_impossible_node_counts(n_nodes):
    """n_nodes must leave room for the root plus at least one node, and can't
    exceed n_mutations + 1, since that would need an empty (invalid) node."""
    with pytest.raises(ValueError, match="n_nodes"):
        Tree.random(VARIANT_NAMES, rng=np.random.default_rng(0), n_nodes=n_nodes)


def test_random_is_reproducible_for_a_given_seed():
    a = Tree.random(VARIANT_NAMES, rng=np.random.default_rng(42))
    b = Tree.random(VARIANT_NAMES, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(a.parent, b.parent)
    np.testing.assert_array_equal(a.mutation_node, b.mutation_node)


def test_random_explores_different_topologies_across_seeds():
    names = tuple(f"chr1:{100 * (i + 1)}:C/T" for i in range(6))

    topologies = {
        tuple(Tree.random(names, rng=np.random.default_rng(seed)).parent)
        for seed in range(20)
    }

    assert len(topologies) > 1


# ---------------------------------------------------------------------------
# plot_tree (Graphviz export)
# ---------------------------------------------------------------------------


def test_plot_tree_returns_dot_with_edges_and_mutation_labels():
    dot = _chain_tree().plot_tree()

    assert dot.startswith("digraph")
    assert "0 -> 1;" in dot
    assert "1 -> 2;" in dot
    for name in VARIANT_NAMES:
        assert name in dot


def test_plot_tree_labels_root_mutations_and_omits_excluded_ones():
    tree = Tree(
        parent=[-1, 0],
        mutation_node=[0, 1, -1],
        variant_names=["chr1:100:C/T", "chr1:200:A/G", "chr1:300:G/A"],
    )

    dot = tree.plot_tree()

    root_line = next(
        line for line in dot.splitlines() if line.strip().startswith("0 [")
    )
    assert "chr1:100:C/T" in root_line
    assert "chr1:300:G/A" not in dot


def test_plot_tree_writes_gv_file(tmp_path):
    path = tmp_path / "tree.gv"

    dot = _chain_tree().plot_tree(path)

    assert path.read_text() == dot


def test_plot_tree_with_cells_is_not_implemented(tmp_path):
    path = tmp_path / "tree.gv"

    with pytest.raises(NotImplementedError):
        _chain_tree().plot_tree(path, with_cells=True)
    assert not path.exists()


# ---------------------------------------------------------------------------
# Cached derived quantities
# ---------------------------------------------------------------------------


def test_children_lists_each_nodes_children_in_ascending_order():
    tree = _branching_tree()

    assert tree.children == ((1, 2), (3, 4), (), (), ())


def test_children_of_a_root_only_tree():
    tree = Tree(parent=[-1], mutation_node=[0], variant_names=["chr1:100:C/T"])

    assert tree.children == ((),)


def test_dft_order_is_preorder_visiting_children_in_ascending_order():
    order = _branching_tree().dft_order

    assert list(order) == [0, 1, 3, 4, 2]


def test_dft_order_puts_parents_before_children_regardless_of_node_index():
    """Node 2 is the parent of node 1, so it must come first even though its
    index is larger."""
    tree = Tree(
        parent=[-1, 2, 0],
        mutation_node=[1, 2],
        variant_names=["chr1:100:C/T", "chr1:200:A/G"],
    )

    assert list(tree.dft_order) == [0, 2, 1]


def test_node_ancestor_matrix_is_ancestor_or_self():
    """Entry [a, d] is True when a is d or an ancestor of d."""
    matrix = _branching_tree().node_ancestor_matrix

    assert matrix.dtype == bool
    np.testing.assert_array_equal(
        matrix,
        [
            [1, 1, 1, 1, 1],
            [0, 1, 0, 1, 1],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ],
    )


@pytest.mark.parametrize(
    ("ancestor", "descendant", "expected"),
    [
        (0, 3, True),  # root is everyone's ancestor
        (1, 4, True),
        (1, 1, True),  # a node counts as its own ancestor
        (3, 1, False),  # a descendant isn't an ancestor
        (2, 3, False),  # different branches
    ],
)
def test_is_ancestor(ancestor, descendant, expected):
    assert _branching_tree().is_ancestor(ancestor, descendant) is expected


def test_genotype_alt_inherits_mutations_down_the_tree():
    """A node carries every mutation placed on itself or an ancestor, including
    the root's. Excluded mutations (m5) are wild type in every node."""
    genotype = _branching_tree().genotype_alt

    assert np.issubdtype(genotype.dtype, np.integer)
    np.testing.assert_array_equal(
        genotype,
        #  m0 m1 m2 m3 m4 m5
        [
            [0, 0, 0, 0, 1, 0],  # root
            [1, 0, 0, 0, 1, 0],  # node 1
            [0, 1, 0, 0, 1, 0],  # node 2
            [1, 0, 1, 0, 1, 0],  # node 3
            [1, 0, 0, 1, 1, 0],  # node 4
        ],
    )


def test_genotype_alt_of_a_chain_with_several_mutations_per_node():
    np.testing.assert_array_equal(
        _chain_tree().genotype_alt,
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 1],
        ],
    )


def test_genotype_total_is_two_copies_everywhere():
    """Diploid for now: same shape as genotype_alt, so copy-number states can
    change it later without changing its consumers."""
    tree = _branching_tree()

    assert tree.genotype_total.shape == tree.genotype_alt.shape
    assert np.issubdtype(tree.genotype_total.dtype, np.integer)
    assert (tree.genotype_total == 2).all()


@pytest.mark.parametrize(
    "name",
    ["dft_order", "node_ancestor_matrix", "genotype_alt", "genotype_total"],
)
def test_cached_arrays_are_read_only(name):
    array = getattr(_branching_tree(), name)

    with pytest.raises(ValueError):
        array[0] = array[0]


@pytest.mark.parametrize(
    "name",
    ["children", "dft_order", "node_ancestor_matrix", "genotype_alt", "genotype_total"],
)
def test_derived_quantities_are_computed_once_and_cached(name):
    tree = _branching_tree()

    assert getattr(tree, name) is getattr(tree, name)


def test_as_key_is_equal_for_trees_built_from_identical_arrays():
    a, b = _branching_tree(), _branching_tree()

    assert a.as_key() == b.as_key()
    assert hash(a.as_key()) == hash(b.as_key())
    assert len({a.as_key(), b.as_key()}) == 1


@pytest.mark.parametrize(
    ("parent", "mutation_node"),
    [
        ([-1, 0, 0, 0, 1], [1, 2, 3, 4, 0, -1]),  # node 3 moved under the root
        ([-1, 0, 0, 1, 1], [1, 2, 3, 4, 0, 1]),  # m5 included on node 1
        ([-1, 0, 0, 1, 1], [2, 1, 3, 4, 0, -1]),  # m0 and m1 swapped
    ],
)
def test_as_key_differs_when_the_tree_differs(parent, mutation_node):
    other = Tree(
        parent=parent, mutation_node=mutation_node, variant_names=BRANCHING_NAMES
    )

    assert other.as_key() != _branching_tree().as_key()


# ---------------------------------------------------------------------------
# Helpers for counting a move's choices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node", "expected"),
    [(0, [1, 2, 3, 4]), (1, [3, 4]), (3, [])],
)
def test_descendants_are_strict_and_ascending(node, expected):
    """The node itself is not its own descendant."""
    assert _branching_tree().descendants(node).tolist() == expected


@pytest.mark.parametrize(
    ("node", "expected"),
    [(0, []), (1, [0, 2]), (3, [0, 1, 2, 4])],
)
def test_non_descendants_exclude_the_node_and_its_subtree(node, expected):
    """These are exactly the nodes `node` can be reattached to (its current
    parent included)."""
    assert _branching_tree().non_descendants(node).tolist() == expected


def test_non_root_nodes():
    assert _branching_tree().non_root_nodes.tolist() == [1, 2, 3, 4]


def test_non_root_nodes_of_a_root_only_tree_is_empty():
    tree = Tree(parent=[-1], mutation_node=[0], variant_names=["chr1:100:C/T"])

    assert tree.non_root_nodes.tolist() == []


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (0, [1, 1, 1, 1, 1]),  # the root's subtree is the whole tree
        (1, [0, 1, 0, 1, 1]),  # node 1 with its children 3 and 4
        (2, [0, 0, 1, 0, 0]),  # a leaf: only itself
    ],
)
def test_subtree_mask_marks_the_node_and_its_descendants(node, expected):
    mask = _branching_tree().subtree_mask(node)

    assert mask.dtype == bool
    assert mask.tolist() == [bool(x) for x in expected]


def test_subtree_mask_rejects_nodes_out_of_range():
    with pytest.raises(ValueError, match="node"):
        _branching_tree().subtree_mask(5)


def test_subtree_sizes_count_each_node_and_its_descendants():
    sizes = _branching_tree().subtree_sizes

    assert sizes.tolist() == [5, 3, 1, 1, 1]
    with pytest.raises(ValueError):
        sizes[0] = 1


# ---------------------------------------------------------------------------
# Ancestry against a reference that walks up the parent links
#
# Moves only ask for subtrees and single ancestor checks, so these answers must
# not require building the full n x n ancestor matrix. The reference below is
# deliberately naive and shares no code with `Tree`.
# ---------------------------------------------------------------------------


def _reference_ancestor_matrix(parent: list[int]) -> np.ndarray:
    """[a, d] is True iff walking up from d reaches a (d itself included)."""
    n = len(parent)
    matrix = np.zeros((n, n), dtype=bool)
    for d in range(n):
        node = d
        while node != -1:
            matrix[node, d] = True
            node = parent[node]
    return matrix


def _ancestry_trees():
    """Random trees of many sizes, plus a deep chain and a star."""
    trees = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n_mutations = int(rng.integers(1, 40))
        names = [f"chr1:{100 * (i + 1)}:C/T" for i in range(n_mutations)]
        n_nodes = int(rng.integers(2, n_mutations + 2))
        trees.append(Tree.random(names, rng=rng, n_nodes=n_nodes))
    names = [f"chr1:{100 * (i + 1)}:C/T" for i in range(30)]
    trees.append(
        Tree(parent=[-1, *range(30)], mutation_node=range(1, 31), variant_names=names)
    )
    trees.append(
        Tree(parent=[-1] + [0] * 30, mutation_node=range(1, 31), variant_names=names)
    )
    return trees


@pytest.mark.parametrize("tree", _ancestry_trees())
def test_ancestry_queries_match_the_reference(tree):
    reference = _reference_ancestor_matrix(tree.parent.tolist())
    n = tree.n_nodes

    for node in range(n):
        assert tree.subtree_mask(node).tolist() == reference[node].tolist()
        expected_descendants = [d for d in range(n) if reference[node, d] and d != node]
        assert tree.descendants(node).tolist() == expected_descendants
        expected_outside = [d for d in range(n) if not reference[node, d]]
        assert tree.non_descendants(node).tolist() == expected_outside
    assert tree.subtree_sizes.tolist() == reference.sum(axis=1).tolist()
    for a in range(n):
        for d in range(n):
            assert tree.is_ancestor(a, d) == bool(reference[a, d])
    np.testing.assert_array_equal(tree.node_ancestor_matrix, reference)


def test_ancestry_queries_do_not_build_the_full_ancestor_matrix():
    """`is_ancestor`, `descendants`, `non_descendants`, `subtree_mask` and
    `subtree_sizes` answer from per-node arrays; the n x n matrix is only built
    when asked for."""
    tree = _branching_tree()

    tree.is_ancestor(1, 3)
    tree.descendants(1)
    tree.non_descendants(1)
    tree.subtree_mask(1)
    _ = tree.subtree_sizes

    assert "node_ancestor_matrix" not in vars(tree)


# ---------------------------------------------------------------------------
# Edit primitives
#
# Deterministic: each returns a new Tree and leaves the original unchanged. No
# randomness and no probabilities; those belong to the moves. A primitive raises
# instead of returning an invalid tree or a no-op, so a buggy move fails loudly.
# ---------------------------------------------------------------------------


def test_reattach_moves_a_subtree_under_a_new_parent():
    tree = _branching_tree()

    new = tree.reattach(1, 2)

    assert new.parent.tolist() == [-1, 2, 0, 1, 1]
    np.testing.assert_array_equal(new.mutation_node, tree.mutation_node)


def test_reattach_moves_a_leaf():
    new = _branching_tree().reattach(3, 2)

    assert new.parent.tolist() == [-1, 0, 0, 2, 1]


def test_reattach_updates_derived_genotypes():
    """Node 3 now sits below node 2 (m1) instead of node 1 (m0)."""
    new = _branching_tree().reattach(3, 2)

    #                                      m0 m1 m2 m3 m4 m5
    assert new.genotype_alt[3].tolist() == [0, 1, 1, 0, 1, 0]


@pytest.mark.parametrize(
    ("node", "new_parent", "match"),
    [
        (0, 1, "root"),  # the root can't be reattached
        (1, 3, "subtree"),  # into its own subtree: would create a cycle
        (1, 1, "subtree"),  # under itself
        (3, 1, "already"),  # its current parent: a no-op
        (1, 5, "node"),  # new parent out of range
        (5, 0, "node"),  # node out of range
    ],
)
def test_reattach_rejects_invalid_requests(node, new_parent, match):
    with pytest.raises(ValueError, match=match):
        _branching_tree().reattach(node, new_parent)


def test_swap_mutation_sets_exchanges_two_nodes_mutations():
    new = _branching_tree().swap_mutation_sets(1, 2)

    assert new.mutation_node.tolist() == [2, 1, 3, 4, 0, -1]
    assert new.parent.tolist() == [-1, 0, 0, 1, 1]


def test_swap_mutation_sets_with_a_mutated_root():
    """The root's m4 goes to node 3 and node 3's m2 to the root."""
    new = _branching_tree().swap_mutation_sets(0, 3)

    assert new.mutation_node.tolist() == [1, 2, 0, 4, 3, -1]


def test_swap_mutation_sets_moves_whole_sets_of_different_sizes():
    """Chain tree: node 1 has {m0}, node 2 has {m1, m2}."""
    new = _chain_tree().swap_mutation_sets(1, 2)

    assert new.mutation_node.tolist() == [2, 1, 1]


@pytest.mark.parametrize(
    ("a", "b", "match"),
    [
        (0, 1, "empty"),  # the chain tree's root is unmutated: node 1 would be empty
        (1, 1, "same"),  # a no-op
        (1, 3, "node"),  # out of range
    ],
)
def test_swap_mutation_sets_rejects_invalid_requests(a, b, match):
    with pytest.raises(ValueError, match=match):
        _chain_tree().swap_mutation_sets(a, b)


def test_move_mutation_to_another_node():
    """Chain tree: m1 leaves node 2 (which keeps m2) for node 1."""
    new = _chain_tree().move_mutation(1, 1)

    assert new.mutation_node.tolist() == [1, 1, 2]
    assert new.parent.tolist() == [-1, 0, 1]


def test_move_mutation_to_the_root():
    new = _chain_tree().move_mutation(2, 0)

    assert new.mutation_node.tolist() == [1, 2, 0]


def test_move_mutation_off_the_root_may_leave_the_root_empty():
    new = _branching_tree().move_mutation(4, 2)

    assert new.mutation_node.tolist() == [1, 2, 3, 4, 2, -1]


@pytest.mark.parametrize(
    ("mutation", "node", "match"),
    [
        (0, 2, "empty"),  # m0 is alone on node 1
        (1, 2, "already"),  # m1 is already on node 2: a no-op
        (5, 1, "excluded"),  # including an excluded mutation is not an edit here
        (0, -1, "node"),  # excluding a mutation is not an edit here either
        (0, 5, "node"),  # node out of range
        (6, 1, "mutation"),  # mutation out of range
    ],
)
def test_move_mutation_rejects_invalid_requests(mutation, node, match):
    with pytest.raises(ValueError, match=match):
        _branching_tree().move_mutation(mutation, node)


def _four_node_chain() -> Tree:
    """root(0) -> 1 [m0] -> 2 [m1] -> 3 [m2]."""
    return Tree(
        parent=[-1, 0, 1, 2], mutation_node=[1, 2, 3], variant_names=VARIANT_NAMES
    )


def test_swap_subtrees_of_unrelated_nodes_exchanges_their_parents():
    """Branching tree: node 3 (under 1) and node 2 (under the root) trade places,
    each taking its own subtree along."""
    new = _branching_tree().swap_subtrees(3, 2)

    assert new.parent.tolist() == [-1, 0, 1, 0, 1]
    np.testing.assert_array_equal(new.mutation_node, _branching_tree().mutation_node)


def test_swap_subtrees_of_related_nodes_reverses_their_order():
    """Branching tree, upper node 1 and lower node 3: node 3 moves to 1's old
    parent (the root), and node 1 is attached inside 3's subtree (here: to 3).
    Node 4 stays under node 1."""
    new = _branching_tree().swap_subtrees(1, 3, attach_to=3)

    assert new.parent.tolist() == [-1, 3, 0, 0, 1]


def test_swap_subtrees_attaches_the_upper_node_anywhere_in_the_lower_subtree():
    """Chain root -> 1 -> 2 -> 3, upper 1, lower 2: node 2 (with 3) moves under
    the root, and node 1 is attached to node 3, a descendant of the lower node."""
    new = _four_node_chain().swap_subtrees(1, 2, attach_to=3)

    assert new.parent.tolist() == [-1, 3, 0, 2]


def test_swap_subtrees_does_not_depend_on_argument_order():
    tree = _branching_tree()

    assert tree.swap_subtrees(3, 1, attach_to=3).as_key() == (
        tree.swap_subtrees(1, 3, attach_to=3).as_key()
    )
    assert tree.swap_subtrees(2, 3).as_key() == tree.swap_subtrees(3, 2).as_key()


@pytest.mark.parametrize(
    ("a", "b", "attach_to", "match"),
    [
        (0, 1, None, "root"),  # the root is never swapped
        (1, 1, None, "same"),  # a no-op
        (1, 5, None, "node"),  # out of range
        (3, 4, None, "sibling"),  # siblings: exchanging equal parents is a no-op
        (3, 2, 1, "attach_to"),  # unrelated nodes take no attachment point
        (1, 3, None, "attach_to"),  # related nodes need one
        (1, 3, 4, "attach_to"),  # it must lie in the lower node's subtree
        (1, 3, 1, "attach_to"),  # the upper node can't attach to itself
    ],
)
def test_swap_subtrees_rejects_invalid_requests(a, b, attach_to, match):
    with pytest.raises(ValueError, match=match):
        _branching_tree().swap_subtrees(a, b, attach_to=attach_to)


EDITS = [
    pytest.param(lambda t: t.reattach(1, 2), id="reattach"),
    pytest.param(lambda t: t.swap_mutation_sets(0, 3), id="swap_mutation_sets"),
    pytest.param(lambda t: t.move_mutation(4, 2), id="move_mutation"),
    pytest.param(lambda t: t.swap_subtrees(3, 2), id="swap_subtrees-unrelated"),
    pytest.param(
        lambda t: t.swap_subtrees(1, 3, attach_to=3), id="swap_subtrees-related"
    ),
]


@pytest.mark.parametrize("edit", EDITS)
def test_edits_leave_the_original_tree_unchanged(edit):
    tree = _branching_tree()
    before = tree.as_key()
    genotype_before = tree.genotype_alt.copy()

    edit(tree)

    assert tree.as_key() == before
    np.testing.assert_array_equal(tree.genotype_alt, genotype_before)


@pytest.mark.parametrize("edit", EDITS)
def test_edits_return_trees_that_pass_full_validation(edit):
    """Primitives skip the O(n) validation for speed; their output must still
    be a valid tree."""
    new = edit(_branching_tree())

    Tree(
        parent=new.parent,
        mutation_node=new.mutation_node,
        variant_names=new.variant_names,
    )


@pytest.mark.parametrize("edit", EDITS)
def test_edits_return_read_only_arrays_and_share_variant_names(edit):
    tree = _branching_tree()

    new = edit(tree)

    assert new.variant_names is tree.variant_names
    with pytest.raises(ValueError):
        new.parent[1] = 0
    with pytest.raises(ValueError):
        new.mutation_node[0] = 1
