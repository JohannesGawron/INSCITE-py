"""Tests for `inscite_py.tree.Tree`: the dataclass, its validation, and its
constructors.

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
