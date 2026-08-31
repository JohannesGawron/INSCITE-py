"""Simulator for longitudinal clonal evolution data.

Generates ground-truth clonal dynamics driven by fitness differences, then
observes them through noisy CAPP-seq-like read counts, producing exactly the
`ClonalEvolutionData` that `inscite_py.data.cappseq.preprocessing` produces
from real data. No I/O, no plotting: callers decide where parameters come
from and what to do with the result.
"""

import jax.numpy as jnp
import numpy as np
import polars as pl

from inscite_py.model import growth
from inscite_py.types import (
    ClonalEvolutionData,
    ClonalStructure,
    ObservedReads,
    SimulatedClonalEvolution,
    SimulationGroundTruth,
)


def simulate_clonal_evolution(
    *,
    relative_fitness: jnp.ndarray,
    n_variants: int,
    n_pseudotime_points: int,
    resolution: int,
    sequencing_depth_n: float,
    sequencing_depth_p: float,
    rng: np.random.Generator,
    new_subclones: bool = True,
    min_founding_clones: int = 3,
    initial_clone_frequency: float = 1e-3,
    expected_initial_fraction_clone_0: float = 0.8,
    dirichlet_concentration_scale: float = 2.0,
    mean_allele_count: float = 2.0,
) -> SimulatedClonalEvolution:
    """Simulate a longitudinal clonal evolution dataset.

    Args:
        relative_fitness: Fitness of clones 1..n_clones-1 relative to clone 0, the
            reference/healthy clone (fitness 1.0, implicit). Shape (n_clones - 1,).
        n_variants: Number of variants to simulate scDNA-seq allele counts for.
        n_pseudotime_points: Number of pseudotime points at which the population is observed.
        resolution: Number of discretized simulation steps per pseudotime unit.
        sequencing_depth_n: Negative-binomial `n` parameter for simulated sequencing depth.
        sequencing_depth_p: Negative-binomial `p` parameter for simulated sequencing depth.
        rng: Source of randomness. Pass an independently seeded `numpy.random.Generator`
            per replicate so parallel simulation runs don't share state.
        new_subclones: If True, clones other than the reference clone appear at random
            time points; if False, all clones are present from pseudotime 0.
        min_founding_clones: Minimum number of non-reference clones guaranteed to be
            present at pseudotime 0 (only relevant when `new_subclones` is True).
        initial_clone_frequency: Frequency assigned to a clone at the pseudotime step it
            first appears, before the population renormalizes.
        expected_initial_fraction_clone_0: Expected fraction of the reference clone among
            clones present at pseudotime 0, used to parametrize the Dirichlet prior.
        dirichlet_concentration_scale: Scales the Dirichlet concentration parameters;
            larger values give initial fractions closer to their expectation.
        mean_allele_count: Poisson mean for simulated total allele counts of non-reference
            clones (the reference clone is fixed at 2, i.e. diploid).

    Returns:
        SimulatedClonalEvolution: the observed data (`.data`, a `ClonalEvolutionData`)
            together with the latent state that generated it (`.ground_truth`).
    """
    n_clones = relative_fitness.shape[0] + 1
    interval_boundaries = (n_pseudotime_points - 1) * resolution

    clone_first_appearance = _sample_clone_appearance_times(
        n_clones, interval_boundaries, new_subclones, min_founding_clones, rng
    )
    initial_fractions = _sample_initial_fractions(
        n_clones, clone_first_appearance, expected_initial_fraction_clone_0, dirichlet_concentration_scale, rng
    )
    clonal_fractions = _simulate_clonal_fraction_trajectory(
        relative_fitness, clone_first_appearance, initial_fractions, interval_boundaries, initial_clone_frequency
    )

    alt_allele_matrix, allele_count_matrix = _simulate_allele_matrices(n_variants, n_clones, mean_allele_count, rng)

    sampled_indices = np.arange(n_pseudotime_points) * resolution
    depths, supporting_reads, vafs = _simulate_observed_reads(
        alt_allele_matrix,
        allele_count_matrix,
        jnp.array(clonal_fractions[:, sampled_indices]),
        sequencing_depth_n,
        sequencing_depth_p,
        rng,
    )

    reads = ObservedReads(
        depths=depths,
        supporting_reads=supporting_reads,
        vafs=vafs,
        pseudotime_points=jnp.arange(n_pseudotime_points),
    )
    structure = ClonalStructure(alt_allele_matrix=alt_allele_matrix, allele_count_matrix=allele_count_matrix)
    data = ClonalEvolutionData(reads=reads, structure=structure)
    ground_truth = SimulationGroundTruth(
        relative_fitness=jnp.asarray(relative_fitness),
        clone_first_appearance=jnp.array(clone_first_appearance),
        clonal_fractions=jnp.array(clonal_fractions),
        resolution=resolution,
    )
    return SimulatedClonalEvolution(data=data, ground_truth=ground_truth)


def _sample_clone_appearance_times(
    n_clones: int,
    interval_boundaries: int,
    new_subclones: bool,
    min_founding_clones: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if new_subclones:
        clone_first_appearance = rng.integers(0, interval_boundaries, size=n_clones)
    else:
        clone_first_appearance = np.zeros(n_clones, dtype=int)
    clone_first_appearance[0] = 0  # the reference clone is always present from the start

    founding_clones = np.flatnonzero(clone_first_appearance[1:] == 0) + 1
    if len(founding_clones) < min_founding_clones:
        candidates = np.setdiff1d(np.arange(1, n_clones), founding_clones)
        n_needed = min(min_founding_clones - len(founding_clones), len(candidates))
        chosen = rng.choice(candidates, size=n_needed, replace=False)
        clone_first_appearance[chosen] = 0

    return clone_first_appearance


def _sample_initial_fractions(
    n_clones: int,
    clone_first_appearance: np.ndarray,
    expected_initial_fraction_clone_0: float,
    dirichlet_concentration_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    clones_at_time_0 = np.flatnonzero(clone_first_appearance == 0)
    n_at_time_0 = len(clones_at_time_0)

    alpha = np.ones(n_at_time_0)
    alpha[0] = expected_initial_fraction_clone_0 * (n_at_time_0 - 1) / (1 - expected_initial_fraction_clone_0)
    alpha *= dirichlet_concentration_scale

    initial_fractions = np.zeros(n_clones)
    initial_fractions[clones_at_time_0] = rng.dirichlet(alpha)
    return initial_fractions


def _simulate_clonal_fraction_trajectory(
    relative_fitness: jnp.ndarray,
    clone_first_appearance: np.ndarray,
    initial_fractions: np.ndarray,
    interval_boundaries: int,
    initial_clone_frequency: float,
) -> np.ndarray:
    n_clones = relative_fitness.shape[0] + 1
    full_fitness = np.concatenate([[1.0], np.asarray(relative_fitness)])

    clonal_fractions = np.zeros((n_clones, interval_boundaries + 1))
    clonal_fractions[:, 0] = initial_fractions

    boundaries = np.append(np.sort(np.unique(clone_first_appearance)), interval_boundaries)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        active = clone_first_appearance <= start
        active_fitness = full_fitness[active]

        start_fractions = clonal_fractions[:, start].copy()
        newly_appearing = clone_first_appearance == start
        if start != 0 and np.any(newly_appearing):
            start_fractions[newly_appearing] = initial_clone_frequency
            start_fractions /= start_fractions.sum()
        start_fractions = start_fractions[active]

        n_steps = end - start
        predicted = growth.predict_clonal_fraction_timepoints(
            jnp.log(jnp.array(active_fitness[1:])),
            jnp.arange(n_steps + 1),
            jnp.array(start_fractions),
        )
        clonal_fractions[np.ix_(active, np.arange(start, end + 1))] = np.asarray(predicted)

    return clonal_fractions


def _simulate_allele_matrices(
    n_variants: int,
    n_clones: int,
    mean_allele_count: float,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    non_reference_counts = rng.poisson(lam=mean_allele_count, size=(n_variants, n_clones - 1))
    allele_count_matrix_arr = np.column_stack([np.full(n_variants, 2), non_reference_counts])
    alt_allele_matrix_arr = rng.integers(0, allele_count_matrix_arr + 1, size=allele_count_matrix_arr.shape)

    variant_names = [f"variant_{i}" for i in range(n_variants)]
    clone_columns = [f"clone_{i}" for i in range(n_clones)]

    allele_count_matrix = pl.DataFrame(allele_count_matrix_arr, schema=clone_columns).insert_column(0, pl.Series("variant", variant_names))
    alt_allele_matrix = pl.DataFrame(alt_allele_matrix_arr, schema=clone_columns).insert_column(0, pl.Series("variant", variant_names))
    return alt_allele_matrix, allele_count_matrix


def _simulate_observed_reads(
    alt_allele_matrix: pl.DataFrame,
    allele_count_matrix: pl.DataFrame,
    clonal_fractions_at_sampled_points: jnp.ndarray,
    sequencing_depth_n: float,
    sequencing_depth_p: float,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    expected_vafs = growth.compute_expected_cappseq_VAF(alt_allele_matrix, allele_count_matrix, clonal_fractions_at_sampled_points)

    depths_arr = rng.negative_binomial(n=sequencing_depth_n, p=sequencing_depth_p, size=expected_vafs.shape)
    supporting_reads_arr = rng.binomial(depths_arr, np.asarray(jnp.nan_to_num(expected_vafs, nan=0.0)))
    vafs_arr = np.where(depths_arr > 0, supporting_reads_arr / depths_arr, np.nan)

    variant_names = alt_allele_matrix['variant'].to_list()
    timepoint_columns = [f"t{i}" for i in range(expected_vafs.shape[1])]

    depths = pl.DataFrame(depths_arr, schema=timepoint_columns).insert_column(0, pl.Series("variant", variant_names))
    supporting_reads = pl.DataFrame(supporting_reads_arr, schema=timepoint_columns).insert_column(0, pl.Series("variant", variant_names))
    vafs = pl.DataFrame(vafs_arr, schema=timepoint_columns).insert_column(0, pl.Series("variant", variant_names))

    return depths, supporting_reads, vafs
