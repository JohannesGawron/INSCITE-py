"""Pure clonal-growth/VAF math: functions of `ClonalStructure`/`ClonalEvolution` and raw
arrays only — no dependency on `CappseqData`, `CappseqModel`, or any "observed data"
concept. Factored out of `CappseqModel` (where these lived as `@staticmethod`s) so both
`model.py` (the fit engine) and `simulate.py` (the generative counterpart) can call this
math directly, without `simulate.py` needing to depend on `CappseqModel`'s fit-only
machinery (`check_compatible*`, `binomial_objective`, `fit`, ...) just to reach it.

`model.py`'s `CappseqModel` re-exposes these under their original names as thin
`staticmethod` aliases, so existing call sites (`self.compute_expected_cappseq_VAF(...)`,
etc.) are unaffected.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import binom

from inscite_py.types import (
    _LAYER_TOTAL_ALLELES,
    _LAYER_VARIANT_ALLELES,
    ClonalEvolution,
    ClonalStructure,
)

INITIAL_CLONE_FREQUENCY = 1e-3


def predict_clonal_fractions(
    clonal_evolution: ClonalEvolution, pseudotime: float | jnp.ndarray
) -> jnp.ndarray:
    """Clonal fractions at one `pseudotime`, under exponential-growth-rate dynamics.

    `growth_rate = ln(relative_fitness)`; fractions are `initial_condition * exp(growth_rate
    * pseudotime)`, renormalized to sum to 1. Takes a single scalar `pseudotime` — this is
    the per-call building block `predict_clonal_fraction_timepoints` (below) vmaps over the
    pseudotime axis to get a full `(n_clones, n_timepoints)` matrix for a fixed `clonal_evolution`.

    Args:
        clonal_evolution: Supplies `relative_fitness` and `initial_condition`.
        pseudotime: A single scalar time point (not an array — see `predict_clonal_fraction_timepoints`).

    Returns:
        Clonal fractions at `pseudotime`, shape (n_clones,), summing to 1.
    """
    relative_fitness = clonal_evolution.relative_fitness
    initial_condition = clonal_evolution.initial_condition
    if relative_fitness is None or initial_condition is None:
        raise ValueError(
            "clonal_evolution.relative_fitness and initial_condition are required to "
            "predict clonal fractions."
        )
    # relative_fitness has shape (n_clones - 1,) — clone 0 is the reference (fitness 1.0,
    # growth_rate 0), so prepend 0 to get one growth rate per clone before broadcasting
    # against initial_condition (shape (n_clones,)).
    growth_rate_vector = jnp.concatenate([jnp.zeros(1), jnp.log(relative_fitness)])

    unnormalized_freqs = initial_condition * jnp.exp(growth_rate_vector * pseudotime)

    return unnormalized_freqs / jnp.sum(unnormalized_freqs)


predict_clonal_fraction_timepoints = jax.vmap(
    predict_clonal_fractions, in_axes=(None, 0), out_axes=1
)


def predict_clonal_fractions_with_appearing_subclones(
    clonal_evolution: ClonalEvolution,
    timepoints: np.ndarray | jnp.ndarray,
) -> jnp.ndarray:
    """Clonal fractions across `timepoints`, honoring `clonal_evolution.clone_first_appearance`:
    a clone contributes exactly 0 before its appearance time, enters at the timepoint it
    appears with `clonal_evolution.appearance_fraction` (the clones already present are
    scaled by 1 minus the entering fractions, so the trajectory jumps there) or, if
    that is None, with `INITIAL_CLONE_FREQUENCY` (renormalized), then grows
    under the same exponential-growth model as `predict_clonal_fraction_timepoints` —
    restricted to the active clone subset for each segment between appearance events.

    ASSUMPTION: every value in `clone_first_appearance` must be one of `timepoints` —
    a clone can only "appear" exactly at an observed pseudotime, not in between.

    Args:
        clonal_evolution: `relative_fitness`; `initial_condition` (only entries for
            founding clones — `clone_first_appearance == timepoints[0]` — are used,
            others ignored); `clone_first_appearance`; optionally
            `appearance_fraction`.
        timepoints: Observed pseudotimes to evaluate at, ascending.

    Returns:
        Clonal fractions, shape (n_clones, len(timepoints)).
    """
    relative_fitness = clonal_evolution.relative_fitness
    if relative_fitness is None:
        raise ValueError(
            "clonal_evolution.relative_fitness is required to predict clonal fractions."
        )
    n_clones = relative_fitness.shape[0] + 1
    full_fitness = jnp.concatenate([jnp.ones(1), relative_fitness])
    appearance = np.asarray(
        clonal_evolution.clone_first_appearance
    )  # fixed, never traced
    times = np.asarray(timepoints)
    time_to_index = {float(t): i for i, t in enumerate(times)}

    clonal_fractions = jnp.zeros((n_clones, len(times)))
    founding = appearance == times[0]

    clonal_fractions = clonal_fractions.at[:, 0].set(
        jnp.where(jnp.array(founding), clonal_evolution.initial_condition, 0.0)
    )

    boundary_times = np.append(np.unique(appearance), times[-1])
    for start_t, end_t in itertools.pairwise(boundary_times):
        start_idx, end_idx = time_to_index[float(start_t)], time_to_index[float(end_t)]
        is_founding_segment = start_t == boundary_times[0]
        active = appearance <= start_t
        active_fitness = full_fitness[active]

        start_fractions = clonal_fractions[:, start_idx]
        newly_appearing = appearance == start_t
        if not is_founding_segment and newly_appearing.any():
            if clonal_evolution.appearance_fraction is None:
                start_fractions = jnp.where(
                    jnp.array(newly_appearing), INITIAL_CLONE_FREQUENCY, start_fractions
                )
                start_fractions = start_fractions / jnp.sum(start_fractions)
            else:
                seeds = jnp.where(
                    jnp.array(newly_appearing),
                    jnp.nan_to_num(clonal_evolution.appearance_fraction),
                    0.0,
                )
                start_fractions = jnp.where(
                    jnp.array(newly_appearing),
                    seeds,
                    start_fractions * (1.0 - jnp.sum(seeds)),
                )

        segment_evolution = ClonalEvolution(
            relative_fitness=active_fitness[1:],
            initial_condition=start_fractions[active],
        )
        segment_times = jnp.asarray(timepoints[start_idx : end_idx + 1])
        if not is_founding_segment:
            # start_fractions represents the fraction AT start_t (not at absolute pseudotime
            # 0, unlike the founding segment's initial_condition) — growth here must be
            # relative to this segment's own start, or it double-counts growth already
            # reflected in start_fractions from prior segments.
            segment_times = segment_times - start_t
        predicted = predict_clonal_fraction_timepoints(segment_evolution, segment_times)
        clonal_fractions = clonal_fractions.at[
            np.ix_(active, np.arange(start_idx, end_idx + 1))
        ].set(predicted)

    return clonal_fractions


def compute_expected_cappseq_VAF(
    structure: ClonalStructure, clone_fractions: jnp.ndarray
) -> jnp.ndarray:
    """Expected per-variant, per-timepoint VAFs, given `structure`'s genotype and `clone_fractions`.

    `expected_alt_alleles = variant_alleles.T @ clone_fractions`, `expected_counts =
    total_alleles.T @ clone_fractions`, and VAF is their ratio, safe against division
    by zero (NaN wherever `expected_counts` is 0, matching `VariantData._compute_vafs`'s
    convention elsewhere in the codebase).

    Args:
        structure: The clonal genotype.
        clone_fractions: Clonal fractions, shape (n_clones, n_timepoints) — e.g. from
            `predict_clonal_fraction_timepoints`. Each column should sum to 1.

    Returns:
        Expected VAFs, shape (n_variants, n_timepoints).
    """

    total_alleles = structure.data.layers[_LAYER_TOTAL_ALLELES]
    variant_alleles = structure.data.layers[_LAYER_VARIANT_ALLELES]

    X = jnp.asarray(variant_alleles).T
    X = jnp.nan_to_num(X, nan=0.0)
    X_prime = jnp.asarray(total_alleles).T
    X_prime = jnp.nan_to_num(X_prime, nan=0.0)

    expected_alt_alleles = X @ jnp.array(clone_fractions)
    expected_counts = X_prime @ jnp.array(clone_fractions)

    # Safe division to avoid NaN gradients when expected_counts is 0
    # We replace 0 with 1.0 in the denominator, but the result is masked anyway.
    # Crucially, this prevents 0/0 or x/0 which can cause NaNs in gradients.
    expected_counts_safe = jnp.where(expected_counts == 0, 1.0, expected_counts)

    expected_vafs = jnp.where(
        expected_counts != 0, expected_alt_alleles / expected_counts_safe, jnp.nan
    )

    return expected_vafs


def log_binom(supporting_reads, depth, vaf):
    """Elementwise binomial log-pmf of one (supporting_reads, depth, vaf) triple; 0 if invalid
    (any NaN, or depth <= 0). Uses `jax.scipy.stats.binom`, not plain `scipy.stats` — the
    latter isn't JAX-traceable and breaks under `vmap`/`jit`/`grad`.

    Not meant to be called directly on arrays — `log_binomial_model` (below) is this
    vmapped twice (rows, then columns) to apply it elementwise over a 2D matrix.

    The scoring counterpart of `simulate.py`'s `_sample_supporting_reads` — both describe
    the same Binomial(depth, vaf) relationship between supporting reads, depth, and VAF;
    if you change the noise model here, change it there too. Zero depth is no
    observation and scores exactly 0; `CappseqModel._neg_log_likelihood` relies on this.
    """
    # Compute log-likelihood, return 0 if invalid
    valid = (
        ~jnp.isnan(supporting_reads) & ~jnp.isnan(depth) & ~jnp.isnan(vaf) & (depth > 0)
    )
    log_likelihood = jnp.where(
        valid, binom.logpmf(supporting_reads.astype(int), depth.astype(int), vaf), 0.0
    )
    return log_likelihood


log_binomial_model = jax.vmap(jax.vmap(log_binom, in_axes=(0, 0, 0)), in_axes=(0, 0, 0))
