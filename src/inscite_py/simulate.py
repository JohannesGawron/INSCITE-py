"""Simulates longitudinal clonal evolution data — a ground-truth `ClonalEvolution` +
`ClonalStructure`, and `CappseqData` sampled from them via `growth.py`'s exact production
math, so simulated data is guaranteed to match what `CappseqModel.fit()` assumes rather
than risking a parallel reimplementation drifting from it.

Two simulations:
- `SimulationData.simulate()`: bulk only, from a random genotype matrix (not a tree).
- `SingleCellSimulation.simulate_with_single_cells()`: one random tree drives both the
  CAPP-seq data and single cells sampled per time point, whose reads come from the
  same site model `ReadCountLikelihood` scores (`sc_likelihood.sample_site_alt`); the
  tree, the cell attachments (with doublets) and the parameters are returned as
  ground truth.

Conceptually ported from the pre-AnnData-refactor `model_legacy/simulate.py` (see git
history) — clone-appearance-time sampling, Dirichlet-distributed initial founder
fractions, and random genotype/allele-count generation are unchanged in spirit.

Simplified from the old script: it additionally built a fine, `resolution`-scaled
intermediate step grid purely to get smooth-looking trajectories between observed
points. That's dropped here — `clone_first_appearance` must be one of the actual
observed pseudotimes anyway (`predict_clonal_fractions_with_appearing_subclones`'s own
contract, in `growth.py`), so ground-truth trajectories are evaluated directly at the
`n_pseudotime_points` observed points, reusing that function as-is rather than
reimplementing a parallel fine-grained version of the same growth math. Smooth
intermediate trajectories (e.g. for plotting) are a separate concern from generating a
valid simulated dataset, not handled here.

Lives in its own module (not `types.py`) because it needs `growth.py`'s math, which
itself depends on `types.py` — `types.py` can't import anything that imports it back.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import jax.numpy as jnp
import numpy as np
import pandas as pd
import polars as pl

from inscite_py import growth
from inscite_py.sc_likelihood import sample_site_alt
from inscite_py.tree import Tree, _random_parent_vector
from inscite_py.types import (
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    SingleCellData,
)


@dataclass(frozen=True)
class SimulationData:
    """A bulk simulation, the output of `simulate()`: ground-truth
    `clonal_evolution`/`structure`, and `capp_data` simulated from them — everything
    needed to test whether `CappseqModel.fit()` can recover the ground truth from the
    simulated observations. For single cells as well, see `SingleCellSimulation`.

    Attributes:
        clonal_evolution: Ground-truth `relative_fitness`/`clone_first_appearance`/`initial_condition`.
        structure: Ground-truth clonal genotype.
        capp_data: Simulated CAPP-seq reads, sampled from `clonal_evolution`/`structure`.
    """

    clonal_evolution: ClonalEvolution
    structure: ClonalStructure
    capp_data: CappseqData

    @classmethod
    def simulate(
        cls,
        *,
        relative_fitness: jnp.ndarray,
        n_variants: int,
        n_pseudotime_points: int,
        sequencing_depth_n: float,
        sequencing_depth_p: float,
        rng: np.random.Generator,
        new_subclones: bool = True,
        min_founding_clones: int = 3,
        expected_initial_fraction_clone_0: float = 0.8,
        dirichlet_concentration_scale: float = 2.0,
        mean_allele_count: float = 2.0,
        reference_genome: str = "hg19",
        purity: np.ndarray | jnp.ndarray | None = None,
    ) -> "SimulationData":
        """Simulate a longitudinal clonal evolution dataset.

        Args:
            relative_fitness: Fitness of clones 1..n_clones-1 relative to clone 0, the
                reference/founding clone (fitness 1.0, implicit). Shape (n_clones - 1,).
            n_variants: Number of variants to simulate genotypes for.
            n_pseudotime_points: Number of pseudotime points at which the population is
                observed — pseudotimes are `0, 1, ..., n_pseudotime_points - 1`.
            sequencing_depth_n: Negative-binomial `n` parameter for simulated sequencing depth.
            sequencing_depth_p: Negative-binomial `p` parameter for simulated sequencing depth.
            rng: Source of randomness. Pass an independently seeded `numpy.random.Generator`
                per replicate so parallel simulation runs don't share state.
            new_subclones: If True, clones other than the reference clone appear at random
                observed pseudotime points; if False, all clones are present from the start.
            min_founding_clones: Minimum number of non-reference clones guaranteed to be
                present at the first pseudotime point (only relevant when `new_subclones` is True).
            expected_initial_fraction_clone_0: Expected fraction of the reference clone
                among clones present at the first pseudotime point, used to parametrize
                the Dirichlet prior.
            dirichlet_concentration_scale: Scales the Dirichlet concentration parameters;
                larger values give initial fractions closer to their expectation.
            mean_allele_count: Poisson mean for simulated total allele counts of
                non-reference clones (the reference clone is fixed at 2, i.e. diploid).
            reference_genome: Reference genome recorded on the simulated `structure`/`capp_data`.
            purity: Optional tumour purity at each pseudotime point, in (0, 1). With it,
                clone 0 has fraction ``1 - purity`` and the tumour clones share
                ``purity`` (`growth.clonal_fractions_with_purity`); it is recorded on
                `clonal_evolution`. Needs a tumour clone at the first time point.

        Returns:
            SimulationData: the ground truth (`clonal_evolution`, `structure`) together
                with the simulated observed data (`capp_data`). Always a plain
                `SimulationData`, also when called on a subclass.
        """
        n_clones = int(jnp.asarray(relative_fitness).shape[0]) + 1
        pseudotimes = jnp.arange(n_pseudotime_points, dtype=float)

        appearance_indices = _sample_clone_appearance_indices(
            n_clones, n_pseudotime_points, new_subclones, min_founding_clones, rng
        )
        clone_first_appearance = pseudotimes[appearance_indices]
        initial_condition = _sample_initial_fractions(
            n_clones,
            appearance_indices,
            expected_initial_fraction_clone_0,
            dirichlet_concentration_scale,
            rng,
        )

        clonal_evolution = ClonalEvolution(
            relative_fitness=jnp.asarray(relative_fitness),
            clone_first_appearance=clone_first_appearance,
            initial_condition=initial_condition,
            pseudotime_points=pseudotimes,
            purity=None if purity is None else jnp.asarray(purity, dtype=float),
        )

        structure = _simulate_structure(
            n_variants=n_variants,
            n_clones=n_clones,
            mean_allele_count=mean_allele_count,
            initial_condition=initial_condition,
            rng=rng,
            reference_genome=reference_genome,
        )

        true_fractions = (
            growth.predict_clonal_fractions_with_appearing_subclones(
                clonal_evolution, pseudotimes
            )
            if purity is None
            else growth.clonal_fractions_with_purity(clonal_evolution, pseudotimes)
        )
        expected_vafs = growth.compute_expected_cappseq_VAF(structure, true_fractions)

        capp_data = _simulate_capp_data(
            structure=structure,
            pseudotimes=pseudotimes,
            expected_vafs=expected_vafs,
            sequencing_depth_n=sequencing_depth_n,
            sequencing_depth_p=sequencing_depth_p,
            rng=rng,
            reference_genome=reference_genome,
        )

        # Not `cls(...)`: a subclass may need more fields than this method provides.
        return SimulationData(
            clonal_evolution=clonal_evolution, structure=structure, capp_data=capp_data
        )


@dataclass(frozen=True)
class SingleCellSimulation(SimulationData):
    """A simulation of single cells and CAPP-seq data from one tree, the output of
    `simulate_with_single_cells()`: everything in `SimulationData`, plus the
    single-cell data and its ground truth (all required).

    Attributes:
        scDNA_data: Simulated single-cell reads. Each cell's time point is in
            `obs["pseudotime_points"]`; the true attachment is deliberately not
            stored here, only in `cell_ground_truth`.
        tree: Ground-truth tree; node v is clone v.
        cell_ground_truth: Per cell (index: cell ids, as in `scDNA_data`): `clone_id`
            (the node's id as a string, the format of
            `SingleCellModel.assign_cells_by_max_posterior`), `doublet` (bool),
            `second_clone_id` (a doublet's second cell, missing for singlets) and
            `pseudotime_points`.
        site_parameters: The single-cell site model's `error_rate`, `concentration`,
            `dropout_rate`, `background_rate`, plus `doublet_rate`.
    """

    scDNA_data: SingleCellData
    tree: Tree
    cell_ground_truth: pd.DataFrame
    site_parameters: dict[str, float]

    @classmethod
    def simulate_with_single_cells(
        cls,
        *,
        n_clones: int,
        snvs_per_clone: int | Sequence[int],
        relative_fitness: jnp.ndarray | np.ndarray,
        n_pseudotime_points: int,
        cells_per_timepoint: Sequence[int],
        doublet_rate: float,
        error_rate: float,
        dropout_rate: float,
        sc_depth_n: float,
        sc_depth_p: float,
        cappseq_depth_n: float,
        cappseq_depth_p: float,
        rng: np.random.Generator,
        concentration: float = 4.0,
        background_rate: float = 0.04,
        new_subclones: bool = True,
        min_founding_clones: int = 3,
        expected_initial_fraction_clone_0: float = 0.8,
        dirichlet_concentration_scale: float = 2.0,
        reference_genome: str = "hg19",
    ) -> Self:
        """Simulate single-cell and CAPP-seq data from one random tree and one set of
        growth dynamics, with the ground truth.

        1. Tree: a uniformly random topology on `n_clones` nodes rooted at node 0
           (clone 0, healthy tissue, no SNVs); non-root node v carries
           `snvs_per_clone[v - 1]` SNVs of its own, in random variant order. Genotypes
           are diploid: alt 0/1 out of 2 copies.
        2. Dynamics: drawn as in `simulate` (appearance times, Dirichlet initial
           fractions), except that no clone appears before its parent: a parent
           drawn to appear later than one of its children appears with that child
           instead. Clones only move earlier, so at least `min_founding_clones`
           non-root clones found (more may, as ancestors of founders found too).
        3. CAPP-seq: reads from the growth model at pseudotimes
           `0, ..., n_pseudotime_points - 1`, as in `simulate`.
        4. Single cells: at time point t, `cells_per_timepoint[t]` cells, each
           attached to a clone drawn with the clone fractions at t. With probability
           `doublet_rate` a cell is a doublet: a second clone is drawn the same way
           and the copies are pooled per site (4 copies). Depth per cell and site is
           negative binomial (`sc_depth_n`, `sc_depth_p`); alt reads come from the
           SCATI site model (`sc_likelihood.sample_site_alt`).

        Args:
            n_clones: Number of clones (tree nodes), including the root; at least 2.
            snvs_per_clone: SNVs unique to each non-root clone: one count for all, or
                one per clone (length `n_clones - 1`); each at least 1.
            relative_fitness: Fitness of clones 1..n_clones-1 relative to clone 0.
            n_pseudotime_points: Number of time points; at least 1.
            cells_per_timepoint: Cells sampled per time point (non-negative, at least
                one cell in total).
            doublet_rate: Probability that a cell is a doublet, in [0, 1).
            error_rate: Site model error rate `e`.
            dropout_rate: Site model per-copy dropout rate `d`.
            sc_depth_n: Negative-binomial `n` of single-cell depth.
            sc_depth_p: Negative-binomial `p` of single-cell depth.
            cappseq_depth_n: Negative-binomial `n` of CAPP-seq depth.
            cappseq_depth_p: Negative-binomial `p` of CAPP-seq depth.
            rng: Source of randomness.
            concentration: Site model concentration `w` per copy.
            background_rate: Site model background rate `b`.
            new_subclones: As in `simulate`.
            min_founding_clones: As in `simulate`.
            expected_initial_fraction_clone_0: As in `simulate`.
            dirichlet_concentration_scale: As in `simulate`.
            reference_genome: Recorded on all simulated data.

        Returns:
            The ground truth (`clonal_evolution`, `structure`, `tree`,
            `cell_ground_truth`, `site_parameters`) and the data (`capp_data`,
            `scDNA_data`).

        Raises:
            ValueError: on invalid input (see Args), or site model parameters out of
                range.
        """
        if n_clones < 2:
            raise ValueError(f"n_clones must be at least 2, got {n_clones}.")
        relative_fitness = jnp.asarray(relative_fitness)
        if relative_fitness.shape != (n_clones - 1,):
            raise ValueError(
                f"relative_fitness must have shape ({n_clones - 1},), "
                f"got {relative_fitness.shape}."
            )
        snv_counts = _snv_counts(snvs_per_clone, n_clones)
        if n_pseudotime_points < 1:
            raise ValueError(
                f"n_pseudotime_points must be at least 1, got {n_pseudotime_points}."
            )
        cell_counts = np.asarray(cells_per_timepoint, dtype=int)
        if cell_counts.shape != (n_pseudotime_points,) or (cell_counts < 0).any():
            raise ValueError(
                "cells_per_timepoint must hold one non-negative count per time point "
                f"({n_pseudotime_points}), got {list(cells_per_timepoint)}."
            )
        if cell_counts.sum() < 1:
            raise ValueError("cells_per_timepoint must ask for at least one cell.")
        if not 0.0 <= doublet_rate < 1.0:
            raise ValueError(f"doublet_rate must lie in [0, 1), got {doublet_rate}.")
        site_parameters = {
            "error_rate": error_rate,
            "concentration": concentration,
            "dropout_rate": dropout_rate,
            "background_rate": background_rate,
        }
        sample_site_alt(np.zeros(0, dtype=int), 0, 0, **site_parameters, rng=rng)

        tree = _random_tree(snv_counts, rng)
        pseudotimes = jnp.arange(n_pseudotime_points, dtype=float)
        appearance_indices = _sample_clone_appearance_indices(
            n_clones, n_pseudotime_points, new_subclones, min_founding_clones, rng
        )
        for node in tree.dft_order[:0:-1]:  # children before parents
            parent = tree.parent[node]
            appearance_indices[parent] = min(
                appearance_indices[parent], appearance_indices[node]
            )
        initial_condition = _sample_initial_fractions(
            n_clones,
            appearance_indices,
            expected_initial_fraction_clone_0,
            dirichlet_concentration_scale,
            rng,
        )
        clonal_evolution = ClonalEvolution(
            relative_fitness=relative_fitness,
            clone_first_appearance=pseudotimes[appearance_indices],
            initial_condition=initial_condition,
            pseudotime_points=pseudotimes,
        )
        structure = _structure_from_tree(tree, initial_condition, reference_genome)

        fractions = growth.predict_clonal_fractions_with_appearing_subclones(
            clonal_evolution, pseudotimes
        )
        capp_data = _simulate_capp_data(
            structure=structure,
            pseudotimes=pseudotimes,
            expected_vafs=growth.compute_expected_cappseq_VAF(structure, fractions),
            sequencing_depth_n=cappseq_depth_n,
            sequencing_depth_p=cappseq_depth_p,
            rng=rng,
            reference_genome=reference_genome,
        )

        scDNA_data, cell_ground_truth = _simulate_single_cells(
            tree=tree,
            fractions=np.asarray(fractions),
            pseudotimes=np.asarray(pseudotimes),
            cell_counts=cell_counts,
            doublet_rate=doublet_rate,
            site_parameters=site_parameters,
            sc_depth_n=sc_depth_n,
            sc_depth_p=sc_depth_p,
            rng=rng,
            reference_genome=reference_genome,
        )
        return cls(
            clonal_evolution=clonal_evolution,
            structure=structure,
            capp_data=capp_data,
            scDNA_data=scDNA_data,
            tree=tree,
            cell_ground_truth=cell_ground_truth,
            site_parameters={**site_parameters, "doublet_rate": doublet_rate},
        )


def _sample_clone_appearance_indices(
    n_clones: int,
    n_pseudotime_points: int,
    new_subclones: bool,
    min_founding_clones: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Index into the observed-pseudotimes array at which each clone first appears —
    ported from the old script's `_sample_clone_appearance_times`, adapted to index a
    discrete array of observed pseudotimes instead of a resolution-scaled fine step grid.
    """
    if new_subclones:
        appearance_indices = rng.integers(0, n_pseudotime_points, size=n_clones)
    else:
        appearance_indices = np.zeros(n_clones, dtype=int)
    appearance_indices[0] = 0  # the reference clone is always present from the start

    founding_clones = np.flatnonzero(appearance_indices[1:] == 0) + 1
    if len(founding_clones) < min_founding_clones:
        candidates = np.setdiff1d(np.arange(1, n_clones), founding_clones)
        n_needed = min(min_founding_clones - len(founding_clones), len(candidates))
        chosen = rng.choice(candidates, size=n_needed, replace=False)
        appearance_indices[chosen] = 0

    return appearance_indices


def _sample_initial_fractions(
    n_clones: int,
    appearance_indices: np.ndarray,
    expected_initial_fraction_clone_0: float,
    dirichlet_concentration_scale: float,
    rng: np.random.Generator,
) -> jnp.ndarray:
    """Dirichlet-distributed initial fractions among clones present at the first
    observed pseudotime — ported from the old script's `_sample_initial_fractions`
    unchanged; non-founding clones get exactly 0.
    """
    founders = np.flatnonzero(appearance_indices == 0)
    n_founders = len(founders)

    initial_condition = np.zeros(n_clones)
    if n_founders == 1:  # only the reference clone founds
        initial_condition[founders] = 1.0
        return jnp.asarray(initial_condition)

    alpha = np.ones(n_founders)
    alpha[0] = (
        expected_initial_fraction_clone_0
        * (n_founders - 1)
        / (1 - expected_initial_fraction_clone_0)
    )
    alpha *= dirichlet_concentration_scale

    initial_condition[founders] = rng.dirichlet(alpha)
    return jnp.asarray(initial_condition)


def _variant_names(n_variants: int) -> list[str]:
    """Coordinate-format placeholder variant identifiers (`chr<chrom>:<pos>:<ref>/<alt>`)
    — required by `VariantData._expand_variant_annotation`'s format validation; the old
    script's plain `"variant_{i}"` names don't satisfy it.
    """
    return [f"chr1:{1000 + i * 100}:A/G" for i in range(n_variants)]


def _simulate_structure(
    *,
    n_variants: int,
    n_clones: int,
    mean_allele_count: float,
    initial_condition: jnp.ndarray,
    rng: np.random.Generator,
    reference_genome: str,
) -> ClonalStructure:
    """Random clonal genotype — ported from the old script's `_simulate_allele_matrices`,
    adapted to `ClonalStructure.from_matrices`'s column contract (`clone_ids`/
    `relative_proportions` plus one column per variant, not a bare `"variant"` row) and
    coordinate-format variant names. `relative_proportions` is set to `initial_condition`
    — the same convention `CappseqModel._fit_dependent`'s `fix_initial_timepoint=True`
    branch already relies on (treating `structure`'s proportions as the initial condition).
    """
    non_reference_counts = rng.poisson(
        lam=mean_allele_count, size=(n_variants, n_clones - 1)
    )
    total_allele_counts = np.column_stack(
        [np.full(n_variants, 2), non_reference_counts]
    )  # (n_variants, n_clones)
    alt_allele_counts = rng.integers(
        0, total_allele_counts + 1, size=total_allele_counts.shape
    )

    variant_names = _variant_names(n_variants)
    clone_ids = [f"clone_{i}" for i in range(n_clones)]
    relative_proportions = np.asarray(initial_condition).tolist()

    def as_matrix(counts: np.ndarray) -> pl.DataFrame:
        # counts: (n_variants, n_clones) -> (n_clones, n_variants), one row per clone.
        # np.ascontiguousarray guards against pl.DataFrame silently misreading a
        # Fortran-ordered transpose as if it were row-major (see anndata_matrix_to_polars).
        df = pl.DataFrame(np.ascontiguousarray(counts.T), schema=variant_names)
        return df.insert_column(
            0, pl.Series("relative_proportions", relative_proportions)
        ).insert_column(0, pl.Series("clone_ids", clone_ids))

    return ClonalStructure.from_matrices(
        total_alleles=as_matrix(total_allele_counts),
        variant_alleles=as_matrix(alt_allele_counts),
        reference_genome=reference_genome,
    )


def _sample_sequencing_depths(
    shape: tuple[int, ...],
    *,
    sequencing_depth_n: float,
    sequencing_depth_p: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulated CAPP-seq sequencing depths — negative-binomial, matching the
    `sequencing_depth_n`/`sequencing_depth_p` parameters `cli.py`'s `Inscite` already
    reserves for a future `CappseqModel.sample()` (not built yet; this is the depth-model
    piece it would call into — currently only used internally by `_simulate_capp_data`,
    but kept as its own function so `CappseqModel.sample()` can reuse it later instead of
    reimplementing the same depth model; drop the leading underscore then).

    Args:
        shape: Output shape, e.g. (n_timepoints, n_variants).
        sequencing_depth_n: Negative-binomial `n` parameter.
        sequencing_depth_p: Negative-binomial `p` parameter.
        rng: Source of randomness.

    Returns:
        Simulated total read depths, given `shape`.
    """
    return rng.negative_binomial(n=sequencing_depth_n, p=sequencing_depth_p, size=shape)


def _sample_supporting_reads(
    depths: np.ndarray, vafs: jnp.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Simulated variant-supporting reads given `depths` and expected `vafs` —
    Binomial(depth, vaf), the generative counterpart of `growth.log_binom`'s scoring
    (same Binomial(depth, vaf) relationship — if you change the noise model here,
    change it there too). NaN `vafs` (e.g. where `compute_expected_cappseq_VAF` had zero
    expected total reads) are treated as 0 — no supporting reads possible where nothing
    is expected to be sequenced at all.

    Args:
        depths: Total read depths, e.g. from `_sample_sequencing_depths`.
        vafs: Expected VAFs, same shape as `depths` — e.g. from `compute_expected_cappseq_VAF`.
        rng: Source of randomness.

    Returns:
        Simulated variant-supporting reads, same shape as `depths`.
    """
    return rng.binomial(depths, np.asarray(jnp.nan_to_num(vafs, nan=0.0)))


def _simulate_capp_data(
    *,
    structure: ClonalStructure,
    pseudotimes: jnp.ndarray,
    expected_vafs: jnp.ndarray,
    sequencing_depth_n: float,
    sequencing_depth_p: float,
    rng: np.random.Generator,
    reference_genome: str,
) -> CappseqData:
    """Simulated observed CAPP-seq reads — same negative-binomial depth / binomial
    supporting-reads model as the old script's `_simulate_observed_reads`, via
    `_sample_sequencing_depths`/`_sample_supporting_reads` above. Adapted to
    `CappseqData.from_matrices`'s column contract.
    """
    depths = _sample_sequencing_depths(
        expected_vafs.shape,
        sequencing_depth_n=sequencing_depth_n,
        sequencing_depth_p=sequencing_depth_p,
        rng=rng,
    )
    supporting_reads = _sample_supporting_reads(depths, expected_vafs, rng)

    variant_names = list(structure.variant_names)
    pseudotime_values = np.asarray(pseudotimes).tolist()

    def as_matrix(counts: np.ndarray) -> pl.DataFrame:
        # counts: (n_variants, n_timepoints) -> (n_timepoints, n_variants), one row per timepoint.
        df = pl.DataFrame(np.ascontiguousarray(counts.T), schema=variant_names)
        return df.insert_column(0, pl.Series("pseudotime_points", pseudotime_values))

    return CappseqData.from_matrices(
        total_alleles=as_matrix(depths),
        variant_alleles=as_matrix(supporting_reads),
        reference_genome=reference_genome,
    )


def _snv_counts(snvs_per_clone: int | Sequence[int], n_clones: int) -> np.ndarray:
    """`snvs_per_clone` as one count per non-root clone, validated."""
    if isinstance(snvs_per_clone, int | np.integer):
        counts = np.full(n_clones - 1, int(snvs_per_clone))
    else:
        counts = np.asarray(snvs_per_clone, dtype=int)
    if counts.shape != (n_clones - 1,) or (counts < 1).any():
        raise ValueError(
            "snvs_per_clone must be a count of at least 1, or one such count per "
            f"non-root clone ({n_clones - 1}), got {snvs_per_clone}."
        )
    return counts


def _random_tree(snv_counts: np.ndarray, rng: np.random.Generator) -> Tree:
    """A tree with a uniformly random topology on `len(snv_counts) + 1` nodes rooted
    at 0 (the random Prüfer sequence behind `Tree.random`), whose node v carries `snv_counts[v - 1]` SNVs; the
    root carries none. Variants are placed on nodes in random order."""
    n_nodes = len(snv_counts) + 1
    names = _variant_names(int(snv_counts.sum()))
    parent = _random_parent_vector(n_nodes, rng)
    mutation_node = rng.permutation(np.repeat(np.arange(1, n_nodes), snv_counts))
    return Tree(
        parent=parent,
        mutation_node=mutation_node,
        variant_names=tuple(names),
    )


def _structure_from_tree(
    tree: Tree, relative_proportions: jnp.ndarray, reference_genome: str
) -> ClonalStructure:
    """The tree's genotypes as a `ClonalStructure`: clone v is node v (id `"v"`), with
    alt copies `tree.genotype_alt` out of 2."""
    clone_ids = [str(v) for v in range(tree.n_nodes)]
    proportions = np.asarray(relative_proportions).tolist()

    def as_matrix(counts: np.ndarray) -> pl.DataFrame:
        df = pl.DataFrame(np.ascontiguousarray(counts), schema=list(tree.variant_names))
        return df.insert_column(
            0, pl.Series("relative_proportions", proportions)
        ).insert_column(0, pl.Series("clone_ids", clone_ids))

    return ClonalStructure.from_matrices(
        total_alleles=as_matrix(np.full(tree.genotype_alt.shape, 2)),
        variant_alleles=as_matrix(tree.genotype_alt),
        reference_genome=reference_genome,
    )


def _simulate_single_cells(
    *,
    tree: Tree,
    fractions: np.ndarray,
    pseudotimes: np.ndarray,
    cell_counts: np.ndarray,
    doublet_rate: float,
    site_parameters: dict[str, float],
    sc_depth_n: float,
    sc_depth_p: float,
    rng: np.random.Generator,
    reference_genome: str,
) -> tuple[SingleCellData, pd.DataFrame]:
    """Single cells per time point (see `simulate_with_single_cells`, step 4): the
    `SingleCellData` and the per-cell ground truth."""
    n_clones = tree.n_nodes
    first, second, doublet, times = [], [], [], []
    for t, n_cells in enumerate(cell_counts):
        probs = np.clip(fractions[:, t], 0.0, None)
        probs = probs / probs.sum()
        first.append(rng.choice(n_clones, size=n_cells, p=probs))
        second.append(rng.choice(n_clones, size=n_cells, p=probs))
        doublet.append(rng.random(n_cells) < doublet_rate)
        times.append(np.full(n_cells, pseudotimes[t]))
    first_node = np.concatenate(first)
    is_doublet = np.concatenate(doublet)
    second_node = np.where(is_doublet, np.concatenate(second), -1)
    cell_times = np.concatenate(times)

    genotype = tree.genotype_alt
    c_alt = genotype[first_node] + np.where(
        is_doublet[:, None], genotype[np.maximum(second_node, 0)], 0
    )
    c_ref = np.where(is_doublet[:, None], 4, 2) - c_alt
    depth = rng.negative_binomial(n=sc_depth_n, p=sc_depth_p, size=c_alt.shape)
    alt = sample_site_alt(depth, c_ref, c_alt, **site_parameters, rng=rng)

    cell_ids = [f"cell{i}" for i in range(len(first_node))]
    names = list(tree.variant_names)

    def as_matrix(counts: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(counts, columns=names)
        df.insert(0, "cell_ids", cell_ids)
        return df

    data = SingleCellData.from_matrices(
        total_alleles=as_matrix(depth),
        variant_alleles=as_matrix(alt),
        reference_genome=reference_genome,
    )
    data.data.obs["pseudotime_points"] = cell_times

    truth = pd.DataFrame(
        {
            "clone_id": [str(v) for v in first_node],
            "second_clone_id": [str(v) if v >= 0 else None for v in second_node],
            "doublet": is_doublet,
            "pseudotime_points": cell_times,
        },
        index=pd.Index(cell_ids, name="cell_ids"),
    )
    return data, truth
