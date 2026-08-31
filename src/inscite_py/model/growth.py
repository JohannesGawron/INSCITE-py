"""Core clonal growth model.

Pure math only: no I/O, no plotting. Shared by inference (`model.inference`)
and simulation (`model.simulate`), since both need to map fitness values and
an initial condition to clonal fractions over time.
"""

import jax
import jax.numpy as jnp
import polars as pl


def predict_clonal_fractions(growth_rate_vector: jnp.ndarray, pseudotime: float, initial_condition: jnp.ndarray) -> jnp.ndarray:
    """
    Parametrize clone fractions using fitness-based model. growth_rate=ln(fitness). We parametrize by growth rate.
    Args:
        growth_rate_vector: relative growth rates for clones 2 to n (clone 1 has growth_rate 0)
        pseudotime: time point
        initial_condition: initial frequencies of clones (sum to 1)

    Returns:
        Clone fractions at given pseudotime
    """
    growth_rate_vector = jnp.concatenate([jnp.array([0]), growth_rate_vector])
    assert initial_condition.shape == growth_rate_vector.shape, print('mismatching lengths!')
    unnormalized_freqs = initial_condition * jnp.exp(growth_rate_vector * pseudotime)
    return unnormalized_freqs / jnp.sum(unnormalized_freqs)


predict_clonal_fraction_timepoints = jax.vmap(predict_clonal_fractions, in_axes=(None, 0, None), out_axes=1)


def compute_expected_cappseq_VAF(alt_allele_matrix: pl.DataFrame, allele_count_matrix: pl.DataFrame, clone_fractions: jnp.ndarray) -> jnp.ndarray:
    """
    Compute expected cappseq VAFs from clone definitions and relative proportions of clones.

    Parameters:
    alt_allele_matrix (pl.DataFrame): DataFrame containing alt allele counts.
    allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts.
    clone_fractions: A point on the simplex representing the relative abundance of each clone.

    Returns:
    jnp.ndarray: Expected cappseq VAFs.
    """
    X = alt_allele_matrix.drop('variant').to_jax()
    X = jnp.nan_to_num(X, nan=0.0)
    X_prime = allele_count_matrix.drop('variant').to_jax()
    X_prime = jnp.nan_to_num(X_prime, nan=0.0)

    expected_alt_alleles = X @ jnp.array(clone_fractions)
    expected_counts = X_prime @ jnp.array(clone_fractions)

    # Safe division to avoid NaN gradients when expected_counts is 0
    # We replace 0 with 1.0 in the denominator, but the result is masked anyway.
    # Crucially, this prevents 0/0 or x/0 which can cause NaNs in gradients.
    expected_counts_safe = jnp.where(expected_counts == 0, 1.0, expected_counts)

    expected_vafs = jnp.where(
        expected_counts != 0,
        expected_alt_alleles / expected_counts_safe,
        jnp.nan
    )

    return expected_vafs
