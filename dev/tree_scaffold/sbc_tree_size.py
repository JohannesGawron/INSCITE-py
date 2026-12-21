"""Simulation-based calibration (Talts, Betancourt, Simpson, Vehtari & Gelman 2018)
of the tree search with split/merge moves and `TreeSizePrior`.

For each replicate:
1. Draw a tree from the prior: the number of subclones k uniformly from
   1..max_subclones, then a uniform tree of that size (uniform labelled topology
   from a Prüfer sequence, uniform placement of the mutations with every non-root
   node non-empty; uniform over arrays is uniform over biological trees, since
   every tree has the same (k)! numberings).
2. Simulate single-cell reads from it with exactly the model the likelihood
   scores: each cell attached uniformly to a node (the `UniformAttachment`
   prior), negative-binomial depth (the likelihood conditions on depth), alt
   reads from `sample_site_alt` with the same site parameters. No doublets and
   no CAPP-seq: the independent CAPP-seq score is not a likelihood with a prior, so
   SBC doesn't apply to it.
3. Run `SingleCellModel.search_tree(..., max_subclones=...)` from an independent
   prior draw, drop the first half as burn-in, thin the rest to `--n-samples`
   draws.
4. For each statistic, record the rank of the true tree's value among the
   draws: the number of draws below it, plus a uniform share of the ties (the
   statistics are discrete).

If the sampler targets the posterior of the model the data came from, every
rank is uniform on 0..n_samples. Statistics: the number of subclones, the number
of ordered mutation pairs where one is an ancestor of the other (structure), and
the number of mutations on the root.

Simulated data only. Usage (from the repository root):

    PYTHONPATH=src python dev/tree_scaffold/sbc_tree_size.py --out sbc_tree_size
    # quick look: --n-replicates 40 --n-iterations 4000

Writes `<out>/ranks.csv` and `<out>/rank_histograms.png`.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = {
    "error_rate": 0.02,
    "concentration": 4.0,
    "dropout_rate": 0.05,
    "background_rate": 0.05,
}
STATISTICS = {
    "n_subclones": "Number of subclones",
    "nested_pairs": "Ancestor-descendant mutation pairs",
    "root_mutations": "Mutations on the root",
}


def _names(n_mutations: int) -> tuple[str, ...]:
    return tuple(f"chr1:{100 * (i + 1)}:C/T" for i in range(n_mutations))


def sample_prior_tree(n_mutations: int, max_subclones: int, rng: np.random.Generator):
    """A draw from `TreeSizePrior(max_subclones)` (uniform size weights)."""
    from inscite_py.tree import Tree, _random_parent_vector

    n_nodes = int(rng.integers(1, max_subclones + 1)) + 1
    parent = _random_parent_vector(n_nodes, rng)
    while True:  # uniform placement, conditioned on non-empty non-root nodes
        mutation_node = rng.integers(0, n_nodes, size=n_mutations)
        if np.isin(np.arange(1, n_nodes), mutation_node).all():
            break
    return Tree(
        parent=parent, mutation_node=mutation_node, variant_names=_names(n_mutations)
    )


def simulate_cells(tree, n_cells: int, depth_n: float, depth_p: float, rng):
    """Single-cell reads from `tree` under the likelihood's own model."""
    from inscite_py.sc_likelihood import sample_site_alt
    from inscite_py.types import SingleCellData

    nodes = rng.integers(0, tree.n_nodes, size=n_cells)
    alt_copies = tree.genotype_alt[nodes]
    total_copies = tree.genotype_total[nodes]
    depth = rng.negative_binomial(depth_n, depth_p, size=alt_copies.shape)
    alt = sample_site_alt(
        depth, total_copies - alt_copies, alt_copies, **PARAMS, rng=rng
    )
    cells = [f"cell{i}" for i in range(n_cells)]

    def frame(values):
        df = pd.DataFrame(values, columns=list(tree.variant_names))
        df.insert(0, "cell_ids", cells)
        return df

    return SingleCellData.from_matrices(
        total_alleles=frame(depth), variant_alleles=frame(alt)
    )


def statistics(tree) -> dict[str, int]:
    """The statistics whose ranks are recorded."""
    on = tree.mutation_node
    ancestor = tree.node_ancestor_matrix  # [v, u]: u is an ancestor of v or v
    a, b = np.meshgrid(on, on, indexing="ij")
    nested = (ancestor[b, a] & (a != b)).sum()  # mutation i's node strictly above j's
    return {
        "n_subclones": tree.n_nodes - 1,
        "nested_pairs": int(nested),
        "root_mutations": int((on == 0).sum()),
    }


def _rank(true_value: float, draws: np.ndarray, rng) -> int:
    below = int((draws < true_value).sum())
    ties = int((draws == true_value).sum())
    return below + int(rng.integers(0, ties + 1))


def run_replicate(seed: int, args) -> dict:
    """One SBC replicate: prior draw, data, chain, ranks."""
    import logging

    from inscite_py.model import SingleCellModel
    from inscite_py.sc_likelihood import ReadCountLikelihood

    logging.getLogger("inscite_py").setLevel(logging.ERROR)
    rng = np.random.default_rng(seed)
    truth = sample_prior_tree(args.n_mutations, args.max_subclones, rng)
    data = simulate_cells(truth, args.n_cells, args.depth_n, args.depth_p, rng)
    model = SingleCellModel(
        data, ReadCountLikelihood(data, variant_names=truth.variant_names, **PARAMS)
    )
    start = sample_prior_tree(args.n_mutations, args.max_subclones, rng)
    kept = args.n_iterations // 2
    thin = max(1, kept // args.n_samples)
    result = model.search_tree(
        start,
        n_iterations=args.n_iterations,
        thin=thin,
        rng=rng,
        max_subclones=args.max_subclones,
    )
    draws = result.sample_trees()[-args.n_samples :]
    true_stats = statistics(truth)
    draw_stats = pd.DataFrame([statistics(tree) for tree in draws])
    row = {"seed": seed, "true_n_subclones": true_stats["n_subclones"]}
    for name in STATISTICS:
        row[f"rank_{name}"] = _rank(true_stats[name], draw_stats[name].to_numpy(), rng)
    row["accept_split_merge"] = sum(
        result.accepted.get(m, 0) for m in ("split_node", "merge_nodes")
    ) / max(1, sum(result.proposed.get(m, 0) for m in ("split_node", "merge_nodes")))
    return row


def plot(ranks: pd.DataFrame, n_samples: int, path: Path) -> None:
    """Rank histograms with the 99% band of a uniform histogram (Talts et al.)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import binom

    n_bins = 20
    edges = np.linspace(-0.5, n_samples + 0.5, n_bins + 1)
    n = len(ranks)
    low, high = binom.ppf([0.005, 0.995], n, 1 / n_bins)
    fig, axes = plt.subplots(
        1, len(STATISTICS), figsize=(4.2 * len(STATISTICS), 3.4), sharey=True
    )
    for ax, (name, title) in zip(axes, STATISTICS.items(), strict=True):
        ax.axhspan(low, high, color="#e6e6e6", lw=0, zorder=0)
        ax.axhline(n / n_bins, color="#8c8c8c", lw=1, zorder=1)
        ax.hist(
            ranks[f"rank_{name}"],
            bins=edges,
            color="#257de0",
            edgecolor="white",
            linewidth=2,
            zorder=2,
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"Rank of the true value among {n_samples} draws")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Replicates")
    fig.suptitle(
        f"SBC rank histograms, {n} simulated replicates "
        "(gray band: 99% range for uniform ranks)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("sbc_tree_size"))
    parser.add_argument("--n-replicates", type=int, default=200)
    parser.add_argument("--n-mutations", type=int, default=5)
    parser.add_argument("--max-subclones", type=int, default=4)
    parser.add_argument("--n-cells", type=int, default=30)
    parser.add_argument("--depth-n", type=float, default=2.0)
    parser.add_argument("--depth-p", type=float, default=0.3)
    parser.add_argument("--n-iterations", type=int, default=20_000)
    parser.add_argument("--n-samples", type=int, default=99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.max_subclones > args.n_mutations:
        parser.error(
            "--max-subclones can't exceed --n-mutations (nodes are non-empty)."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(args.seed).generate_state(args.n_replicates)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_replicate, seeds.tolist(), [args] * len(seeds)))
    ranks = pd.DataFrame(rows)
    ranks.to_csv(args.out / "ranks.csv", index=False)
    plot(ranks, args.n_samples, args.out / "rank_histograms.png")

    expected = args.n_samples / 2
    print(f"{len(ranks)} replicates; mean ranks (uniform: {expected:.1f}):")
    for name in STATISTICS:
        values = ranks[f"rank_{name}"]
        se = math.sqrt((args.n_samples + 1) ** 2 / 12 / len(values))
        print(f"  {name:15s} {values.mean():6.1f}  (± {2 * se:.1f} at 2 SE)")
    print(
        "true sizes:",
        ranks["true_n_subclones"].value_counts().sort_index().to_dict(),
        f"| split/merge acceptance {ranks['accept_split_merge'].mean():.2f}",
    )


if __name__ == "__main__":
    main()
