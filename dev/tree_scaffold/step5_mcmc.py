"""Step 5 real-data check: run the tree MCMC on single-cell read counts.

Loads `single_cell.h5ad` and the B-SCITE output of one library, builds a
`SingleCellModel` with the SCATI-style read-count likelihood, and runs chains
from (a) the B-SCITE tree and (b) a random tree with the same number of nodes.
Prints the B-SCITE tree's log-likelihood, each chain's score progression, speed
and acceptance rates, and how often the chains' best trees attach cells to the
same node as the B-SCITE tree.

Usage:
    python dev/tree_scaffold/step5_mcmc.py <.../<library> directory>
        [--iterations 20000] [--seed 0] [--start-nodes K]
        [--error-rate 0.02] [--concentration 4] [--dropout-rate 0.03]
        [--background-rate 0.04] [--out-dir DIR] [--profile]

The library directory must contain `single_cell.h5ad` and `bscite/`
(`output.matrices`, `mutation_order.txt`). The site-model defaults are SCATI's
(error 0.02, dropout 0.03, background 0.04); the concentration per copy is a
guess and worth varying.

Notes:
- The moves never change the number of nodes. From the B-SCITE tree (one
  mutation per node) the chain explores trees with that node count; with
  `--start-nodes K` both chains start from random trees with K nodes instead.
- The random start uses the same seed-derived generator for every run.
- `--out-dir DIR` writes Graphviz files of the B-SCITE tree and of each chain's
  final and best tree (`<chain>_final.gv`, `<chain>_best.gv`), plus the
  chains' traces (`<chain>_trace.tsv`). Render with e.g.
  `dot -Tsvg -Grankdir=LR bscite.gv -o bscite.svg`.
- `--profile` profiles each chain with cProfile and prints the top functions
  by cumulative time (this slows the run down; compare it/s without it).
"""

import argparse
import cProfile
import pstats
import time
from pathlib import Path

import numpy as np

from inscite_py.model import SingleCellModel
from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.types import SingleCellData

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("library", type=Path, help=".../<patient>/<sample>/<library>")
parser.add_argument("--iterations", type=int, default=20_000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--start-nodes", type=int, default=None)
parser.add_argument("--error-rate", type=float, default=0.02)
parser.add_argument("--concentration", type=float, default=4.0)
parser.add_argument("--dropout-rate", type=float, default=0.03)
parser.add_argument("--background-rate", type=float, default=0.04)
parser.add_argument("--out-dir", type=Path, default=None)
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()

bscite = args.library / "bscite"
bscite_tree = Tree.from_bscite_matrices(
    bscite / "output.matrices", mutation_order_path=bscite / "mutation_order.txt"
)
data = SingleCellData.from_h5ad(args.library / "single_cell.h5ad")
start = time.perf_counter()
likelihood = ReadCountLikelihood(
    data,
    variant_names=bscite_tree.variant_names,
    error_rate=args.error_rate,
    concentration=args.concentration,
    dropout_rate=args.dropout_rate,
    background_rate=args.background_rate,
)
model = SingleCellModel(data, likelihood)
print(
    f"{data.n_cells} cells, {bscite_tree.n_mutations} mutations; likelihood built "
    f"in {time.perf_counter() - start:.1f} s"
)

rng = np.random.default_rng(args.seed)
if args.start_nodes is None:
    starts = {
        "B-SCITE start": bscite_tree,
        "random start": Tree.random(bscite_tree.variant_names, rng=rng),
    }
else:
    starts = {
        f"random start {i + 1} ({args.start_nodes} nodes)": Tree.random(
            bscite_tree.variant_names, rng=rng, n_nodes=args.start_nodes
        )
        for i in range(2)
    }

bscite_log_lik = model.log_lik(bscite_tree)
print(f"B-SCITE tree log-likelihood: {bscite_log_lik:.1f}\n")
bscite_assignment = model.assign_cells_by_max_likelihood(bscite_tree)
if args.out_dir is not None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bscite_tree.plot_tree(args.out_dir / "bscite.gv")

thin = max(args.iterations // 20, 1)
for label, initial in starts.items():
    profiler = cProfile.Profile() if args.profile else None
    start = time.perf_counter()
    if profiler is not None:
        profiler.enable()
    result = model.search_tree(
        initial,
        n_iterations=args.iterations,
        thin=thin,
        rng=np.random.default_rng(args.seed),
    )
    if profiler is not None:
        profiler.disable()
    elapsed = time.perf_counter() - start
    print(
        f"=== {label}: {initial.n_nodes} nodes, start log-likelihood {model.log_lik(initial):.1f}"
    )
    print(
        f"  {args.iterations:,} iterations in {elapsed:.1f} s "
        f"({args.iterations / elapsed:.0f} it/s, {elapsed / max(args.iterations, 1) * 1e6:.0f} us/it)"
    )
    print(
        "  trace (every "
        + f"{thin} iterations): "
        + " ".join(f"{v:.0f}" for v in result.trace)
    )
    print(
        f"  best log-likelihood {result.best_log_posterior:.1f} "
        f"(B-SCITE tree: {bscite_log_lik:.1f}; difference "
        f"{result.best_log_posterior - bscite_log_lik:+.1f})"
    )
    for name in sorted(result.proposed):
        print(
            f"  {name:18s} proposed {result.proposed[name]:>8,}  "
            f"accepted {result.acceptance_rate(name):6.1%}"
        )
    if result.best_tree.n_nodes == bscite_tree.n_nodes:
        best_genotypes = {tuple(r) for r in result.best_tree.genotype_alt.tolist()}
        bscite_genotypes = {tuple(r) for r in bscite_tree.genotype_alt.tolist()}
        shared = len(best_genotypes & bscite_genotypes)
        print(
            f"  node genotypes shared with the B-SCITE tree: {shared} of {bscite_tree.n_nodes}"
        )
    best_assignment = model.assign_cells_by_max_likelihood(result.best_tree)
    same = (
        result.best_tree.genotype_alt[best_assignment.astype(int).to_numpy()]
        == bscite_tree.genotype_alt[bscite_assignment.astype(int).to_numpy()]
    ).all(axis=1)
    print(
        f"  cells whose MAP genotype matches their B-SCITE-tree MAP genotype: {same.mean():.1%}"
    )
    if args.out_dir is not None:
        stem = label.split(" (")[0].replace(" ", "_").replace("-", "").lower()
        result.final_tree.plot_tree(args.out_dir / f"{stem}_final.gv")
        result.best_tree.plot_tree(args.out_dir / f"{stem}_best.gv")
        iterations = np.arange(1, len(result.trace) + 1) * thin
        np.savetxt(
            args.out_dir / f"{stem}_trace.tsv",
            np.column_stack([iterations, result.trace]),
            delimiter="\t",
            header="iteration\tlog_posterior",
            comments="",
            fmt=["%d", "%.4f"],
        )
        print(
            f"  wrote {stem}_final.gv, {stem}_best.gv, {stem}_trace.tsv to {args.out_dir}"
        )
    if profiler is not None:
        print("  top functions by cumulative time:")
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(15)
    print()
