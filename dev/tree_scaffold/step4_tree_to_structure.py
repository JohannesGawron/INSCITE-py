"""Step 4 real-data check: convert B-SCITE trees into `ClonalStructure`s and fit the
CAPP-seq dynamics on them.

Loads one library's CAPP-seq data (`cappseq_data.h5ad`), the workflow's compressed
B-SCITE clonal tree (`bscite/clonal_tree.mutations.tsv`/`clonal_tree.parents.tsv`)
with the structure the workflow built from it (`bscite/clonal_structure.h5ad`, the
reference), and the uncompressed B-SCITE tree (`bscite/output.matrices`, one
mutation per node). Then:

1. Variant sets: sizes of the trees' (T), the CAPP-seq (C) and the reference's (R)
   variant sets and their overlaps. Everything below uses the variants shared by
   all three, in the CAPP-seq order, so all structures are fitted on exactly the
   same CAPP-seq data.
2. Compressed tree vs reference (the consistency check): the compressed clonal
   tree is loaded as a `Tree` (one node per clone, root = node 0, other clones in
   ascending clone id) and converted with `TreeToStructure`. Both sides describe
   the same tree, and their genotypes are computed by independent code
   (`Tree.genotype_alt` vs the workflow's `bscite_to_inscite.py`), so every clone
   must match its reference row exactly. Rows are paired by clone id (the reference
   labels clones `bscite_clone_<id>`).
3. Conversion of both trees: clone count, unmutated root, timings (first
   conversion, per-tree conversion, cache hit), proportions, and how many clones
   have the same CAPP-seq genotype as their parent (clones CAPP-seq can't tell
   apart; see the roadmap's "Variant sets", Step 6 decision). The uncompressed
   tree's genotypes are not compared with the reference: the workflow's compression
   clusters each chain's mutations by VAF regardless of their order in the chain,
   so the compressed tree is a different tree, not a coarsening of this one.
4. Fit (skip with `--skip-fit`): `CappseqModel.fit(mode="dependent")` on the
   reference and on the converted compressed tree, which have the same genotypes
   and so should reach practically the same negative log-likelihood; with
   `--fit-uncompressed` also on the converted uncompressed tree. Prints the
   negative log-likelihood, optimizer status, time and fitted relative fitness
   range of each.

Usage:
    python dev/tree_scaffold/step4_tree_to_structure.py <.../<library> directory>
        [--proportions uniform|cells] [--n-restarts 3] [--seed 0]
        [--fix-initial-timepoint] [--skip-fit] [--fit-uncompressed]
        [--out-dir DIR] [--error-rate 0.02] [--concentration 4]
        [--dropout-rate 0.03] [--background-rate 0.04]

The library directory must contain `cappseq_data.h5ad` and `bscite/`
(`output.matrices`, `mutation_order.txt`, `clonal_tree.mutations.tsv`,
`clonal_tree.parents.tsv`, `clonal_structure.h5ad`), plus `single_cell.h5ad` for
`--proportions cells`.

Notes:
- The uncompressed tree has one clone per mutation, so its dependent fit has many
  more parameters and can take long; it only runs with `--fit-uncompressed`. Run
  it on the cluster and start with a small `--n-restarts`.
- `--proportions cells` sets the converted trees' clone proportions from the
  single-cell assignment (`SingleCellModel.assign_cells_by_max_posterior` with the
  read-count likelihood and the site-model options); otherwise they are uniform.
  The reference's proportions are the workflow's (cells per clone). Proportions
  only matter for the fit with `--fix-initial-timepoint`.
- `--out-dir DIR` writes the converted structures (`<tree>_structure.h5ad`) and, if
  fitted, fish plots (`fish_<structure>.png`).
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from inscite_py.model import CappseqModel, SingleCellModel
from inscite_py.sc_likelihood import ReadCountLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_structure import TreeToStructure
from inscite_py.types import (
    CappseqData,
    ClonalStructure,
    SingleCellData,
)


def load_clonal_tree(
    bscite_dir: Path, variant_names: tuple[str, ...]
) -> tuple[Tree, list[int]]:
    """The workflow's compressed clonal tree as a `Tree`: one node per clone, the
    root clone as node 0, the other clones in ascending clone id.

    Returns:
        The tree, and the clone id of each node.
    """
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
    tree = Tree(
        parent=[-1] + [node_of_clone[clone_parent[c]] for c in clone_of_node[1:]],
        mutation_node=mutation_node,
        variant_names=variant_names,
    )
    return tree, clone_of_node


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("library", type=Path, help=".../<patient>/<sample>/<library>")
parser.add_argument("--proportions", choices=["uniform", "cells"], default="uniform")
parser.add_argument("--n-restarts", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--fix-initial-timepoint", action="store_true")
parser.add_argument("--skip-fit", action="store_true")
parser.add_argument("--fit-uncompressed", action="store_true")
parser.add_argument("--out-dir", type=Path, default=None)
parser.add_argument("--error-rate", type=float, default=0.02)
parser.add_argument("--concentration", type=float, default=4.0)
parser.add_argument("--dropout-rate", type=float, default=0.03)
parser.add_argument("--background-rate", type=float, default=0.04)
args = parser.parse_args()
if args.out_dir is not None:
    args.out_dir.mkdir(parents=True, exist_ok=True)

bscite = args.library / "bscite"
uncompressed = Tree.from_bscite_matrices(
    bscite / "output.matrices", mutation_order_path=bscite / "mutation_order.txt"
)
compressed, clone_of_node = load_clonal_tree(bscite, uncompressed.variant_names)
capp = CappseqData.from_h5ad(args.library / "cappseq_data.h5ad")
reference = ClonalStructure.from_h5ad(bscite / "clonal_structure.h5ad")

# ---------------------------------------------------------------------------
# 1. Variant sets
# ---------------------------------------------------------------------------
T = set(uncompressed.variant_names)
C, R = set(capp.variant_names), set(reference.variant_names)
print("== Variant sets ==")
print(f"trees T: {len(T)}, CAPP-seq C: {len(C)}, reference R: {len(R)}")
print(f"|T & C| = {len(T & C)}, |T & R| = {len(T & R)}, |C & R| = {len(C & R)}")
shared = [v for v in capp.variant_names if v in T and v in R]
print(f"used below: T & C & R = {len(shared)} variants (CAPP-seq order)")
if not shared:
    raise SystemExit("No variant is shared by the trees, CAPP-seq data and reference.")
capp_shared = CappseqData(capp.data[:, shared].copy())
reference_shared = ClonalStructure(reference.data[:, shared].copy())

sc_model = None
if args.proportions == "cells":
    sc_data = SingleCellData.from_h5ad(args.library / "single_cell.h5ad")
    sc_model = SingleCellModel(
        sc_data,
        ReadCountLikelihood(
            sc_data,
            variant_names=uncompressed.variant_names,
            error_rate=args.error_rate,
            concentration=args.concentration,
            dropout_rate=args.dropout_rate,
            background_rate=args.background_rate,
        ),
    )


# ---------------------------------------------------------------------------
# 2./3. Conversion
# ---------------------------------------------------------------------------
def convert(label: str, tree: Tree) -> ClonalStructure:
    """Convert `tree` and print the conversion checks."""
    print(f"\n== Conversion: {label} tree ==")
    cell_assignment = None
    if sc_model is not None:
        cell_assignment = sc_model.assign_cells_by_max_posterior(tree)
        n_unassigned = int(cell_assignment.isna().sum())
        print(
            f"cell assignment: {len(cell_assignment) - n_unassigned} cells assigned, "
            f"{n_unassigned} unassigned"
        )

    to_structure = TreeToStructure(capp_shared)
    start = time.perf_counter()
    structure = to_structure(tree, cell_assignment=cell_assignment)
    first = time.perf_counter() - start
    # Per-tree cost once the variant restriction is done: a converter without
    # cache, warmed up once, then timed; and a cache hit on `to_structure`.
    uncached = TreeToStructure(capp_shared, cache_size=0)
    uncached(tree)
    start = time.perf_counter()
    uncached(tree)
    per_tree = time.perf_counter() - start
    to_structure(tree)
    start = time.perf_counter()
    to_structure(tree)
    cached = time.perf_counter() - start
    print(
        f"{structure.n_clones} clones (tree has {tree.n_nodes} nodes) x "
        f"{len(structure.variant_names)} variants; first conversion "
        f"{first * 1e3:.1f} ms (incl. variant restriction), per-tree conversion "
        f"{per_tree * 1e3:.1f} ms, cached lookup {cached * 1e6:.0f} us"
    )

    alt = np.asarray(structure.data.layers["variant_alleles"])
    total = np.asarray(structure.data.layers["total_alleles"])
    node_order = [str(v) for v in range(tree.n_nodes)]
    print(f"clone ids in node order: {list(structure.data.obs_names) == node_order}")
    print(
        f"root (row 0) unmutated: {not alt[0].any()}; "
        f"totals all 2: {(total == 2).all()}"
    )
    same_as_parent = [
        v for v in range(1, tree.n_nodes) if np.array_equal(alt[v], alt[tree.parent[v]])
    ]
    print(
        f"clones with their parent's CAPP-seq genotype (no CAPP-seq variant of "
        f"their own): {len(same_as_parent)} of {tree.n_nodes - 1}"
    )
    proportions = structure.data.obs["relative_proportions"].to_numpy()
    print(
        f"proportions: sum {proportions.sum():.3f}, min {proportions.min():.3g}, "
        f"max {proportions.max():.3g}, zero for {(proportions == 0).sum()} clones"
    )
    if args.out_dir is not None:
        structure.data.write_h5ad(args.out_dir / f"{label}_structure.h5ad")
    return structure


converted_compressed = convert("compressed", compressed)

print("\n== Compressed tree vs bscite/clonal_structure.h5ad (same tree) ==")
reference_alt = np.asarray(reference_shared.data.layers["variant_alleles"])
reference_total = np.asarray(reference_shared.data.layers["total_alleles"])
converted_alt = np.asarray(converted_compressed.data.layers["variant_alleles"])
reference_clone_ids = [
    int(name.rsplit("_", 1)[1]) for name in reference_shared.data.obs_names
]
print(
    f"{reference_shared.n_clones} reference clones, {compressed.n_nodes} tree nodes; "
    f"same clone set: {sorted(reference_clone_ids) == sorted(clone_of_node)}; "
    f"same row order: {reference_clone_ids == clone_of_node}"
)
node_of_clone = {clone: node for node, clone in enumerate(clone_of_node)}
mismatched = []
for row, clone in enumerate(reference_clone_ids):
    node = node_of_clone.get(clone)
    if node is None:
        mismatched.append((clone, "not in the clonal tree"))
        continue
    differing = np.flatnonzero(converted_alt[node] != reference_alt[row])
    if differing.size:
        examples = [shared[j] for j in differing[:3]]
        mismatched.append(
            (clone, f"differs at {differing.size} variant(s), e.g. {examples}")
        )
print(
    f"{reference_shared.n_clones - len(mismatched)} of {reference_shared.n_clones} "
    f"reference clones match their tree node exactly; reference totals all 2: "
    f"{(reference_total == 2).all()}"
)
for clone, problem in mismatched:
    print(f"  bscite_clone_{clone}: {problem}")

converted_uncompressed = convert("uncompressed", uncompressed)

# ---------------------------------------------------------------------------
# 4. Fit
# ---------------------------------------------------------------------------
if args.skip_fit:
    raise SystemExit(0)

print("\n== CappseqModel.fit(mode='dependent') ==")
fits = [("reference", reference_shared), ("compressed", converted_compressed)]
if args.fit_uncompressed:
    fits.append(("uncompressed", converted_uncompressed))
for label, structure in fits:
    model = CappseqModel(capp_data=capp_shared, structure=structure)
    start = time.perf_counter()
    evolution, result = model.fit(
        mode="dependent",
        fix_initial_timepoint=args.fix_initial_timepoint,
        n_restarts=args.n_restarts,
        random_seed=args.seed,
    )
    elapsed = time.perf_counter() - start
    fitness = np.asarray(evolution.relative_fitness)
    print(
        f"{label}: {structure.n_clones} clones, nll {float(result.fun):.2f}, "
        f"success {result.success} ({result.message}), {elapsed:.1f} s; "
        f"relative fitness min {fitness.min():.3f}, median {np.median(fitness):.3f}, "
        f"max {fitness.max():.3f}"
    )
    if args.out_dir is not None:
        evolution.plot_fish(
            path=args.out_dir / f"fish_{label}.png",
            title=f"Dependent fit, {label} structure ({structure.n_clones} clones)",
        )
