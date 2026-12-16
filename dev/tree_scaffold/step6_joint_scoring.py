"""Step 6 real-data check: tree MCMC on the joint single-cell + CAPP-seq score.

Loads `single_cell.h5ad`, `cappseq_data.h5ad` and the B-SCITE output of one
library, and runs one chain on

    score(tree) = single-cell log-likelihood + w * CAPP-seq score,

where the CAPP-seq score is the CAPP-seq binomial log-likelihood maximised over
free clone fractions per time point (`CappseqTreeScore`) and w is
`--cappseq-weight` (default 1). Prints both terms for the start tree and the best
tree, the time per iteration, the score trace and the acceptance rates, and checks
that all scores are finite (exits with an error otherwise). The search runs through
the package entry point `SingleCellModel.search_tree(..., capp_data=...)`.

Usage:
    python dev/tree_scaffold/step6_joint_scoring.py <.../<library> directory>
        [--start compressed|bscite|random] [--start-nodes K]
        [--iterations 1000] [--seed 0] [--cappseq-weight 1]
        [--error-rate 0.02] [--concentration 4] [--dropout-rate 0.03]
        [--background-rate 0.04] [--out-dir DIR]
        [--fit] [--n-restarts 3] [--fix-initial-timepoint]

Start trees (the moves keep the node count, so it fixes the number of clones):
- `compressed` (default): the workflow's compressed clonal tree
  (`bscite/clonal_tree.{mutations,parents}.tsv`; 182 clones on a real dataset).
- `bscite`: the uncompressed B-SCITE tree (`bscite/output.matrices`, one mutation
  per node; 231 nodes on a real dataset).
- `random`: a random tree with `--start-nodes` nodes (default 20).

The variants are those of `bscite/mutation_order.txt` (the tree's variant set,
the master): the single-cell term scores those in `single_cell.h5ad`, the CAPP-seq
term those in `cappseq_data.h5ad`; each warns about the ones it lacks.

Comparison of the start and the best tree (same node count):
- Mutation-pair relations: for every pair of placed mutations, whether they sit on
  the same node, one is above the other, or they are in different branches; the
  share of pairs whose relation is the same in both trees. Unlike shared node
  genotypes, this isn't thrown off by moving one mutation near the root.
- Which mutations changed relations, split by whether they have single-cell reads
  (mutations without them are placed by the CAPP-seq term alone).

`--fit` (optional): `CappseqModel.fit(mode="dependent")` (the growth model) on the
start and the best tree, converted with `TreeToStructure` (uniform proportions) and
fitted on the CAPP-seq data restricted to the shared variants. Lower nll is better.
Both trees have the same clone count, so JAX compiles once. The dependent fit may
not converge at ~180 clones (see the roadmap); the status is printed.
`--n-restarts` (default 3) and `--fix-initial-timepoint` are passed to the fit.

`--out-dir DIR` writes Graphviz files of the start, final and best trees and the
trace (`trace.tsv`). Render with e.g. `dot -Tsvg -Grankdir=LR best.gv -o best.svg`.

Expected time per iteration (synthetic, Mac): ~40-60 ms at 20 clones, ~0.3 s at
182 clones, dominated by the CAPP-seq term; scales about linearly with the number
of CAPP-seq time points.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inscite_py.model import CappseqModel, SingleCellModel
from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_search import CappseqTreeScore, SingleCellTreeScore
from inscite_py.tree_structure import TreeToStructure
from inscite_py.types import CappseqData, SingleCellData


def load_clonal_tree(bscite_dir: Path, variant_names: tuple[str, ...]) -> Tree:
    """The workflow's compressed clonal tree as a `Tree` (as in the step 4 script):
    one node per clone, the root clone as node 0, the others in ascending clone id."""
    mutations = pd.read_csv(
        bscite_dir / "clonal_tree.mutations.tsv", sep="\t", keep_default_na=False
    )
    parents = pd.read_csv(bscite_dir / "clonal_tree.parents.tsv", sep="\t")
    clone_mutations = {
        int(row.clone_id): (row.mutations.split(";") if row.mutations else [])
        for row in mutations.itertuples()
    }
    clone_parent = {
        int(row.clone_id): int(row.parent_clone_id) for row in parents.itertuples()
    }
    roots = [clone for clone in clone_mutations if clone not in clone_parent]
    if len(roots) != 1:
        raise SystemExit(f"Expected one root clone (no parent row), found {roots}.")
    clone_of_node = roots + sorted(c for c in clone_mutations if c != roots[0])
    node_of_clone = {clone: node for node, clone in enumerate(clone_of_node)}

    column = {name: j for j, name in enumerate(variant_names)}
    unknown = [m for ms in clone_mutations.values() for m in ms if m not in column]
    if unknown:
        raise SystemExit(f"Clonal tree mutations not in mutation_order.txt: {unknown}")
    mutation_node = np.full(len(variant_names), -1)
    for clone, members in clone_mutations.items():
        for name in members:
            mutation_node[column[name]] = node_of_clone[clone]
    n_unplaced = int((mutation_node == -1).sum())
    if n_unplaced:
        print(f"note: {n_unplaced} mutations are in no clone (excluded in the tree)")
    return Tree(
        parent=[-1] + [node_of_clone[clone_parent[c]] for c in clone_of_node[1:]],
        mutation_node=mutation_node,
        variant_names=variant_names,
    )


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("library", type=Path, help=".../<patient>/<sample>/<library>")
parser.add_argument(
    "--start", choices=["compressed", "bscite", "random"], default="compressed"
)
parser.add_argument("--start-nodes", type=int, default=20)
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cappseq-weight", type=float, default=1.0)
parser.add_argument("--error-rate", type=float, default=0.02)
parser.add_argument("--concentration", type=float, default=4.0)
parser.add_argument("--dropout-rate", type=float, default=0.03)
parser.add_argument("--background-rate", type=float, default=0.04)
parser.add_argument("--out-dir", type=Path, default=None)
parser.add_argument("--fit", action="store_true")
parser.add_argument("--n-restarts", type=int, default=3)
parser.add_argument("--fix-initial-timepoint", action="store_true")
args = parser.parse_args()

bscite = args.library / "bscite"
bscite_tree = Tree.from_bscite_matrices(
    bscite / "output.matrices", mutation_order_path=bscite / "mutation_order.txt"
)
variant_names = bscite_tree.variant_names
rng = np.random.default_rng(args.seed)
if args.start == "compressed":
    initial = load_clonal_tree(bscite, variant_names)
elif args.start == "bscite":
    initial = bscite_tree
else:
    initial = Tree.random(variant_names, rng=rng, n_nodes=args.start_nodes)

sc_data = SingleCellData.from_h5ad(args.library / "single_cell.h5ad")
capp_data = CappseqData.from_h5ad(args.library / "cappseq_data.h5ad")
start = time.perf_counter()
likelihood = ReadCountLikelihood(
    sc_data,
    variant_names=variant_names,
    error_rate=args.error_rate,
    concentration=args.concentration,
    dropout_rate=args.dropout_rate,
    background_rate=args.background_rate,
)
model = SingleCellModel(sc_data, likelihood)
# Separate score objects for reporting each term; the search builds its own.
single_cell = SingleCellTreeScore(likelihood)
cappseq = CappseqTreeScore(capp_data, variant_names)
print(
    f"{sc_data.n_cells} cells, {capp_data.data.n_obs} CAPP-seq time points, "
    f"{len(variant_names)} tree variants; scores built in "
    f"{time.perf_counter() - start:.1f} s"
)


def report(label: str, tree: Tree) -> tuple[float, float]:
    start = time.perf_counter()
    sc_value, capp_value = single_cell(tree), cappseq(tree)
    print(
        f"{label:11s} {tree.n_nodes:4d} nodes: single-cell {sc_value:12.1f}, "
        f"CAPP-seq {capp_value:12.1f}, joint {sc_value + args.cappseq_weight * capp_value:12.1f} "
        f"({time.perf_counter() - start:.2f} s)"
    )
    return sc_value, capp_value


print(f"\nStart tree: {args.start}")
start_sc, start_capp = report("start", initial)
if args.start != "bscite":
    report("B-SCITE", bscite_tree)

thin = max(args.iterations // 20, 1)
start = time.perf_counter()
# The package entry point: with capp_data, every proposed tree is scored on the
# single-cell and the CAPP-seq data inside the MCMC loop.
result = model.search_tree(
    initial,
    n_iterations=args.iterations,
    thin=thin,
    rng=np.random.default_rng(args.seed),
    capp_data=capp_data,
    cappseq_weight=args.cappseq_weight,
)
elapsed = time.perf_counter() - start

print(
    f"\n{args.iterations:,} iterations in {elapsed:.1f} s "
    f"({elapsed / max(args.iterations, 1) * 1e3:.0f} ms/it)"
)
print(f"trace (every {thin} iterations): " + " ".join(f"{v:.0f}" for v in result.trace))
for name in sorted(result.proposed):
    print(
        f"  {name:18s} proposed {result.proposed[name]:>7,}  "
        f"accepted {result.acceptance_rate(name):6.1%}"
    )
print()
best_sc, best_capp = report("best", result.best_tree)
finite = {
    "start scores": np.isfinite([start_sc, start_capp]).all(),
    "best scores": np.isfinite([best_sc, best_capp]).all(),
    "trace": bool(np.isfinite(result.trace).all()),
    "best/final log posterior": np.isfinite(
        [result.best_log_posterior, result.final_log_posterior]
    ).all(),
}
print("finite: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in finite.items()))
if not all(finite.values()):
    raise SystemExit("Non-finite scores; see above.")
print(
    f"change from start: single-cell {best_sc - start_sc:+.1f}, "
    f"CAPP-seq {best_capp - start_capp:+.1f}"
)
start_genotypes = {tuple(r) for r in initial.genotype_alt.tolist()}
best_genotypes = {tuple(r) for r in result.best_tree.genotype_alt.tolist()}
print(
    f"node genotypes of the best tree shared with the start tree: "
    f"{len(best_genotypes & start_genotypes)} of {result.best_tree.n_nodes}"
)

SAME_NODE, ABOVE, BELOW, OTHER_BRANCH = 0, 1, 2, 3
# Relation of the pair's first mutation (in mutation_order.txt) to its second.
RELATION_NAMES = ["same node", "first above", "first below", "other branch"]


def pair_relations(tree: Tree, placed: np.ndarray) -> np.ndarray:
    """``[i, j]``: relation of mutation i to mutation j (both in ``placed``):
    same node, i above j (i's node a strict ancestor of j's), i below j, or in
    different branches."""
    nodes = tree.mutation_node[placed]
    ancestor = tree.node_ancestor_matrix[
        np.ix_(nodes, nodes)
    ]  # [i, j]: i's node anc-or-self of j's
    same = nodes[:, None] == nodes[None, :]
    relation = np.full(same.shape, OTHER_BRANCH)
    relation[ancestor & ~same] = ABOVE
    relation[ancestor.T & ~same] = BELOW
    relation[same] = SAME_NODE
    return relation


placed = np.flatnonzero(
    (initial.mutation_node >= 0) & (result.best_tree.mutation_node >= 0)
)
before = pair_relations(initial, placed)
after = pair_relations(result.best_tree, placed)
upper = np.triu(np.ones(before.shape, dtype=bool), k=1)
agree = (before == after)[upper]
print(
    f"\nmutation pairs with the same relation in start and best tree: "
    f"{agree.mean():.1%} of {agree.size:,} pairs"
)
confusion = pd.crosstab(
    pd.Series([RELATION_NAMES[r] for r in before[upper]], name="start"),
    pd.Series([RELATION_NAMES[r] for r in after[upper]], name="best"),
)
print(confusion.to_string())

sc_depth = np.nan_to_num(np.asarray(sc_data.data.layers["total_alleles"], dtype=float))
sc_reads = dict(zip(sc_data.variant_names, sc_depth.sum(axis=0), strict=True))
has_sc = np.array([sc_reads.get(variant_names[m], 0.0) > 0 for m in placed])
changed_per_mutation = (before != after).sum(axis=1)
moved = changed_per_mutation > 0
print("mutations with at least one changed relation:")
for label, group in [("with single-cell reads", has_sc), ("CAPP-seq only", ~has_sc)]:
    n = int(group.sum())
    n_moved = int((moved & group).sum())
    share = f"{n_moved / n:.0%}" if n else "-"
    print(f"  {label:23s} {n_moved:4d} of {n:4d} ({share})")
top = np.argsort(-changed_per_mutation)[:10]
print("most changed (mutation, changed relations, single-cell reads):")
for i in top:
    if changed_per_mutation[i] == 0:
        break
    name = variant_names[placed[i]]
    print(f"  {name:28s} {changed_per_mutation[i]:4d}  {sc_reads.get(name, 0.0):8.0f}")

if args.fit:
    print("\n== CappseqModel.fit(mode='dependent') on start and best tree ==")
    to_structure = TreeToStructure(capp_data)
    for label, tree in [("start", initial), ("best", result.best_tree)]:
        structure = to_structure(tree)
        capp_shared = CappseqData(
            capp_data.data[:, list(structure.variant_names)].copy()
        )
        model = CappseqModel(capp_data=capp_shared, structure=structure)
        start = time.perf_counter()
        evolution, fit = model.fit(
            mode="dependent",
            fix_initial_timepoint=args.fix_initial_timepoint,
            n_restarts=args.n_restarts,
            random_seed=args.seed,
        )
        elapsed = time.perf_counter() - start
        fitness = np.asarray(evolution.relative_fitness)
        print(
            f"{label:5s}: {structure.n_clones} clones, nll {float(fit.fun):.2f}, "
            f"success {fit.success} ({fit.message}), {elapsed:.1f} s; relative "
            f"fitness min {fitness.min():.3f}, median {np.median(fitness):.3f}, "
            f"max {fitness.max():.3f}"
        )
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            evolution.plot_fish(
                path=args.out_dir / f"fish_{label}.png",
                title=f"Dependent fit, {label} tree ({structure.n_clones} clones)",
            )

if args.out_dir is not None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    initial.plot_tree(args.out_dir / "start.gv")
    result.final_tree.plot_tree(args.out_dir / "final.gv")
    result.best_tree.plot_tree(args.out_dir / "best.gv")
    iterations = np.arange(1, len(result.trace) + 1) * thin
    np.savetxt(
        args.out_dir / "trace.tsv",
        np.column_stack([iterations, result.trace]),
        delimiter="\t",
        header="iteration\tlog_posterior",
        comments="",
        fmt=["%d", "%.4f"],
    )
    fish = ", fish_start.png, fish_best.png" if args.fit else ""
    print(f"wrote start.gv, final.gv, best.gv, trace.tsv{fish} to {args.out_dir}")
