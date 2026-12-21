"""Simplify a B-SCITE-derived clonal structure by clustering clones that are hard to
tell apart, and representing each cluster by a single consensus clone -- for when
`bscite_clonal_structure`'s own clone count (one per compressed clonal-tree node) is
too fine-grained to be practically useful.

Clones are clustered by average-linkage hierarchical clustering on Hamming distance
between their binary `variant_alleles` genotypes (`scipy.cluster.hierarchy.linkage`) —
Hamming distance is the natural metric for binary presence/absence vectors, matching
`bscite_clonal_structure`'s own genotype convention (see `bscite_to_inscite.py`'s
module docstring). Rather than cutting that dendrogram at a fixed, user-chosen clone
count, the number of clusters `k` is itself chosen automatically, by minimizing

    -2 * cluster_log_likelihood(k) + prior_strength * (k - k_prior)**2

over candidate cuts (`scipy.cluster.hierarchy.fcluster(..., criterion="maxclust")`).
The first term is a real fit measure: each cluster's per-variant consensus is scored
as a Bernoulli log-likelihood against that cluster's own empirical presence
proportion (mirroring `compress_bscite_tree`'s own AIC-style per-chain search — see
its module docstring), normalized by the number of (clone, variant) observations so
its scale doesn't depend on how many clones/variants there are. The second term is a
Gaussian-prior-style penalty centered at `k_prior` (the preferred/expected clone
count): `prior_strength` plays the role of the prior's precision (1/variance) — the
higher it is, the more strongly the choice of `k` is pulled toward `k_prior`
regardless of what the fit term alone would prefer, right up to guaranteeing exactly
`k_prior` in the limit of a very large value.

A cluster's consensus genotype, per variant, is a plain majority vote across its
member clones (at least half carry it -> `1`, else `0`; an exact tie rounds toward
presence) -- deliberately not the infinite-sites cumulative union
`bscite_to_inscite.py` itself uses to build each *original* clone's genotype: a
simplified clone here is a practical, one-off summary of several already-built
clones, not a phylogenetically principled genotype in its own right. As in
`bscite_to_inscite.py`, the output assumes diploidy throughout (`total_alleles=2`
everywhere), so a present consensus variant reads as a heterozygous VAF of 0.5, not a
homozygous 1.0.

A cluster's `relative_proportions` is the sum of its member clones' own (merging
clones doesn't change any cell's attachment, only which broader group its clone now
belongs to); `cell_assignment.tsv` is rewritten to map every cell straight to its new,
merged clone id, so it stays a valid `SingleCellData.set_cell_assignment` input.

Whichever cluster ends up completely unmutated (if any) is placed at row/position 0,
same as `bscite_to_inscite.py`'s own root-clone placement and for the same reason
(INSCITE's fitting treats clone 0 as the fixed wild-type reference) -- unlike there,
this isn't guaranteed to exist here, since clustering can merge the original
wild-type clone with a mutated one. If no cluster survived as completely unmutated,
the least-mutated cluster is designated as clone 0 instead and its consensus
genotype is forced to 0 -- a deliberate override, not a natural consensus-vote
outcome, so it's logged rather than done silently.

Needs `inscite_py` installed (like `bscite_to_inscite.py`) -- runs in the ambient
`workflow` pixi env, no `conda:` on its rule.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

# Nudge cluster proportions away from exactly 0/1 before taking their log -- same fix
# and reason as CappseqModel._neg_log_likelihood's/cluster_vafs.R's (see
# src/inscite_py/model.py): a cluster where every member agrees on a variant (a
# proportion of exactly 0 or 1) would otherwise make log(0) blow up.
_EPS = 1e-7


def cluster_log_likelihood(genotype: np.ndarray, cluster_labels: np.ndarray) -> float:
    """Total Bernoulli log-likelihood of every clone's actual genotype, given its own
    cluster's empirical per-variant presence proportion — how well `cluster_labels`
    explains the data, at whatever `k = len(np.unique(cluster_labels))` it uses.

    Args:
        genotype: Binary (0/1) presence/absence matrix, shape (n_clones, n_variants).
        cluster_labels: One cluster label per row of `genotype`.

    Returns:
        Summed log-likelihood over every (clone, variant) pair — always <= 0, higher
        (closer to 0) is a better fit.
    """
    total = 0.0
    for label in np.unique(cluster_labels):
        members = genotype[cluster_labels == label]
        p = members.mean(axis=0)  # per-variant presence proportion in this cluster
        p = p * (1 - 2 * _EPS) + _EPS
        total += float(np.sum(members * np.log(p) + (1 - members) * np.log1p(-p)))
    return total


def cluster_clones(
    genotype: np.ndarray, *, k_prior: int, prior_strength: float, max_k: int | None = None
) -> np.ndarray:
    """1-indexed cluster label per row of `genotype` (n_original_clones, n_variants),
    via average-linkage hierarchical clustering on Hamming distance, cut at whichever
    candidate cluster count `k` (from 1 to `max_k`) minimizes
    `-2 * cluster_log_likelihood(k) + prior_strength * (k - k_prior)**2` — see module
    docstring for the full reasoning.

    Args:
        genotype: Binary (0/1) presence/absence matrix, shape (n_clones, n_variants).
        k_prior: The preferred/expected number of clusters — the point the quadratic
            penalty is centered at.
        prior_strength: How strongly to prefer `k_prior` over whatever the fit term
            alone would choose (the prior's precision, 1/variance in the Gaussian
            reading of the penalty term). `0` disables the prior entirely (pure
            maximum likelihood, which trivially prefers `k = n_original`, since a
            singleton cluster always fits its own single clone perfectly); very large
            values effectively force `k = k_prior` outright.
        max_k: Largest candidate `k` to consider. Defaults to `genotype.shape[0]`
            (every clone its own cluster).

    Returns:
        Cluster labels, shape (n_clones,).

    Raises:
        ValueError: if `k_prior` is less than 1.
    """
    if k_prior < 1:
        raise ValueError(f"k_prior must be at least 1, got {k_prior}.")

    n_original = genotype.shape[0]
    if n_original < 2:
        return np.arange(1, n_original + 1)
    max_k = min(max_k or n_original, n_original)

    # Deferred: scipy is only needed for this clustering step.
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    z = linkage(pdist(genotype, metric="hamming"), method="average")
    n_observations = genotype.size

    best_score = None
    best_labels = None
    for k in range(1, max_k + 1):
        labels = (
            np.arange(1, n_original + 1)
            if k >= n_original
            else fcluster(z, t=k, criterion="maxclust")
        )
        mean_log_likelihood = cluster_log_likelihood(genotype, labels) / n_observations
        score = -2 * mean_log_likelihood + prior_strength * (k - k_prior) ** 2
        if best_score is None or score < best_score:
            best_score = score
            best_labels = labels
    return best_labels


def consensus_genotype(
    genotype: np.ndarray, cluster_labels: np.ndarray
) -> dict[int, np.ndarray]:
    """Per-cluster consensus genotype: a variant counts as present in the cluster
    (`1`) if at least half its member clones carry it, else absent (`0`) — an exact
    tie rounds toward presence.

    Args:
        genotype: Binary (0/1) presence/absence matrix, shape (n_clones, n_variants).
        cluster_labels: `cluster_clones`'s output, shape (n_clones,).

    Returns:
        cluster label -> consensus genotype, shape (n_variants,).
    """
    return {
        int(label): (
            genotype[cluster_labels == label].sum(axis=0) * 2
            >= (cluster_labels == label).sum()
        ).astype(int)
        for label in np.unique(cluster_labels)
    }


def simplify_clonal_structure(
    *,
    clonal_structure_path: str | Path,
    cell_assignment_path: str | Path,
    k_prior: int,
    prior_strength: float,
    clonal_structure_output_path: str | Path,
    cell_assignment_output_path: str | Path,
) -> None:
    """Read `bscite_clonal_structure`'s `ClonalStructure` h5ad and
    `cell_assignment.tsv`, cluster clones (automatically choosing how many, per
    `cluster_clones`'s `k_prior`/`prior_strength`), and write the simplified versions
    of both. See module docstring for the full clustering/consensus algorithm.

    Raises:
        ValueError: if `cell_assignment_path` references a clone id not present in
            `clonal_structure_path`.
    """
    # Deferred: this is the one function in this script that needs inscite_py itself.
    from inscite_py.types import ClonalStructure

    structure = ClonalStructure.from_h5ad(clonal_structure_path)
    original_clone_ids = list(structure.data.obs_names)
    genotype = np.asarray(structure.data.layers["variant_alleles"])
    relative_proportions = np.asarray(
        structure.data.obs["relative_proportions"].to_numpy()
    )

    cluster_labels = cluster_clones(
        genotype, k_prior=k_prior, prior_strength=prior_strength
    )
    consensus = consensus_genotype(genotype, cluster_labels)

    unique_labels = sorted(consensus)
    # INSCITE's fitting treats clone 0 (position 0) as the fixed wild-type reference
    # (see bscite_to_inscite.py's own build_clonal_structure for the same reasoning).
    # Clustering can merge the original wild-type clone with a mutated one, so unlike
    # there, a completely unmutated cluster isn't guaranteed to exist here -- move one
    # to the front if one does. If none survived clustering as completely unmutated,
    # designate the least-mutated cluster as the reference instead and force its
    # consensus genotype to 0 -- a deliberate override (not a natural consensus-vote
    # outcome), so it's logged rather than done silently. Ties broken toward the
    # lowest cluster label, for a deterministic choice.
    unmutated_labels = [
        label for label in unique_labels if not consensus[label].any()
    ]
    if unmutated_labels:
        reference_label = unmutated_labels[0]
    else:
        reference_label = min(
            unique_labels, key=lambda label: (int(consensus[label].sum()), label)
        )
        n_forced = int(consensus[reference_label].sum())
        consensus[reference_label] = np.zeros_like(consensus[reference_label])
        logging.getLogger(__name__).warning(
            "No cluster is completely unmutated after simplification -- designating "
            "the least-mutated cluster (%d variant(s), now forced to 0) as the "
            "wild-type reference clone 0.",
            n_forced,
        )
    unique_labels = [reference_label] + [
        label for label in unique_labels if label != reference_label
    ]

    label_to_new_id = {
        label: f"simplified_clone_{i}" for i, label in enumerate(unique_labels)
    }
    new_clone_ids = [label_to_new_id[label] for label in unique_labels]
    old_to_new = {
        clone_id: label_to_new_id[int(cluster_labels[i])]
        for i, clone_id in enumerate(original_clone_ids)
    }

    variant_alleles = np.array([consensus[label] for label in unique_labels])
    # Assumed diploid throughout, matching bscite_to_inscite.py's own convention --
    # not a real, measured copy number, just what makes a present variant read as a
    # heterozygous VAF of 0.5 rather than a homozygous 1.0.
    total_alleles = np.full_like(variant_alleles, 2)
    new_relative_proportions = [
        relative_proportions[cluster_labels == label].sum() for label in unique_labels
    ]

    def with_obs_columns(matrix: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(matrix, columns=list(structure.variant_names))
        df.insert(0, "relative_proportions", new_relative_proportions)
        df.insert(0, "clone_ids", new_clone_ids)
        return df

    simplified = ClonalStructure.from_matrices(
        total_alleles=with_obs_columns(total_alleles),
        variant_alleles=with_obs_columns(variant_alleles),
        reference_genome=structure.data.uns["reference_genome"],
    )
    clonal_structure_output_path = Path(clonal_structure_output_path)
    clonal_structure_output_path.parent.mkdir(parents=True, exist_ok=True)
    simplified.data.write_h5ad(clonal_structure_output_path)

    cell_assignment = pd.read_csv(cell_assignment_path, sep="\t")
    original_clone_id_col = cell_assignment["clone_id"].copy()
    cell_assignment["clone_id"] = original_clone_id_col.map(old_to_new)
    unmapped = cell_assignment["clone_id"].isna()
    if unmapped.any():
        raise ValueError(
            f"{cell_assignment_path} references clone id(s) not in "
            f"{clonal_structure_path}: "
            f"{sorted(set(original_clone_id_col[unmapped]))[:5]}"
        )

    cell_assignment_output_path = Path(cell_assignment_output_path)
    cell_assignment_output_path.parent.mkdir(parents=True, exist_ok=True)
    cell_assignment.to_csv(cell_assignment_output_path, sep="\t", index=False)


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    simplify_clonal_structure(
        clonal_structure_path=smk.input.clonal_structure,
        cell_assignment_path=smk.input.cell_assignment,
        k_prior=smk.params.k_prior,
        prior_strength=smk.params.prior_strength,
        clonal_structure_output_path=smk.output.clonal_structure,
        cell_assignment_output_path=smk.output.cell_assignment,
    )
