"""Step 1 real-data check: load a B-SCITE tree into `Tree`, summarise it, and write
it as a Graphviz file per score for manual inspection.

Usage:
    python dev/tree_scaffold/step1_load_bscite.py <.../bscite directory> [<output dir>]

Writes `<output dir>/<score>.gv` (default output dir: the current directory). Render
with e.g. `dot -Tpdf OPTIMAL_COMBINED_SCORE.gv -o OPTIMAL_COMBINED_SCORE.pdf`.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from inscite_py.tree import Tree

bscite = Path(sys.argv[1])  # .../<patient>/<sample>/<library>/bscite
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path()
out_dir.mkdir(parents=True, exist_ok=True)

for score in ("OPTIMAL_COMBINED_SCORE", "OPTIMAL_SC_SCORE", "OPTIMAL_BULK_SCORE"):
    tree = Tree.from_bscite_matrices(
        bscite / "output.matrices",
        mutation_order_path=bscite / "mutation_order.txt",
        score=score,
    )
    depth = np.zeros(tree.n_nodes, dtype=int)
    for v in range(1, tree.n_nodes):
        u = v
        while u != 0:
            depth[v] += 1
            u = tree.parent[u]
    n_children = np.bincount(tree.parent[1:], minlength=tree.n_nodes)
    per_node = Counter(np.bincount(tree.mutation_node, minlength=tree.n_nodes)[1:])
    print(
        f"{score}: {tree.n_nodes} nodes, {tree.n_mutations} mutations, "
        f"max depth {depth.max()}, root children {n_children[0]}, "
        f"leaves {(n_children == 0).sum()}, branch points {(n_children >= 2).sum()}, "
        f"mutations per non-root node {dict(per_node)}"
    )
    gv_path = out_dir / f"{score}.gv"
    tree.plot_tree(gv_path)
    print(f"  wrote {gv_path}")
