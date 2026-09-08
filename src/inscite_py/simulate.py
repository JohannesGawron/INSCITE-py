"""Simulates longitudinal clonal evolution data — a ground-truth `ClonalEvolution` +
`ClonalStructure`, and `CappseqData` sampled from them via `growth.py`'s exact production
math, so simulated data is guaranteed to match what `CappseqModel.fit()` assumes rather
than risking a parallel reimplementation drifting from it.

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

from dataclasses import dataclass
from typing import Self

import jax.numpy as jnp
import numpy as np
import polars as pl

from inscite_py import growth
from inscite_py.types import (
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    SingleCellData,
)


@dataclass(frozen=True)
class SimulationData:
    """The output of `simulate()`: ground-truth `clonal_evolution`/`structure`, and
    `capp_data` simulated from them — everything needed to test whether
    `CappseqModel.fit()` can recover the ground truth from the simulated observations.

    Attributes:
        clonal_evolution: Ground-truth `relative_fitness`/`clone_first_appearance`/`initial_condition`.
        structure: Ground-truth clonal genotype.
        capp_data: Simulated CAPP-seq reads, sampled from `clonal_evolution`/`structure`.
        scDNA_data: Not simulated yet — always `None` for now.
    """

    clonal_evolution: ClonalEvolution
    structure: ClonalStructure
    capp_data: CappseqData
    scDNA_data: SingleCellData | None = None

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
    ) -> Self:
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

        Returns:
            SimulationData: the ground truth (`clonal_evolution`, `structure`) together
                with the simulated observed data (`capp_data`).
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
        )

        structure = _simulate_structure(
            n_variants=n_variants,
            n_clones=n_clones,
            mean_allele_count=mean_allele_count,
            initial_condition=initial_condition,
            rng=rng,
            reference_genome=reference_genome,
        )

        true_fractions = growth.predict_clonal_fractions_with_appearing_subclones(
            clonal_evolution, pseudotimes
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

        return cls(
            clonal_evolution=clonal_evolution, structure=structure, capp_data=capp_data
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

    alpha = np.ones(n_founders)
    alpha[0] = (
        expected_initial_fraction_clone_0
        * (n_founders - 1)
        / (1 - expected_initial_fraction_clone_0)
    )
    alpha *= dirichlet_concentration_scale

    initial_condition = np.zeros(n_clones)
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
