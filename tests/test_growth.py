"""Tests for `inscite_py.growth.predict_clonal_fractions_with_appearing_subclones`
with fitted appearance fractions.

A clone that appears after the first time point enters at its appearance time with
the fraction `ClonalEvolution.appearance_fraction[i]` (its seed). The clones
already present are scaled by (1 - sum of the seeds entering at that time); from
then on all present clones grow as before (fraction_i proportional to
start_i * fitness_i ** (t - t_start), renormalised). The trajectory jumps at each
appearance time. Without `appearance_fraction`, the seed stays the constant
`INITIAL_CLONE_FREQUENCY`, renormalised, as before.
"""

import jax
import jax.numpy as jnp
import numpy as np

from inscite_py.growth import (
    INITIAL_CLONE_FREQUENCY,
    predict_clonal_fractions_with_appearing_subclones,
)
from inscite_py.types import ClonalEvolution

TIMES = np.array([0.0, 1.0, 2.0])


def _grow(fitness, start, dt):
    """Closed form of the growth model over ``dt`` from fractions ``start``."""
    weights = np.asarray(start) * np.asarray(fitness) ** dt
    return weights / weights.sum()


def _predict(**fields):
    return np.asarray(
        predict_clonal_fractions_with_appearing_subclones(
            ClonalEvolution(**fields), TIMES
        )
    )


def test_an_appearing_clone_enters_with_its_appearance_fraction():
    """Clone 2 appears at t=1 with 0.2; clones 0 and 1 are scaled by 0.8 there."""
    fractions = _predict(
        relative_fitness=jnp.array([1.5, 2.0]),
        initial_condition=jnp.array([0.7, 0.3, 0.0]),
        clone_first_appearance=jnp.array([0.0, 0.0, 1.0]),
        appearance_fraction=jnp.array([np.nan, np.nan, 0.2]),
    )
    at_1 = np.append(0.8 * _grow([1.0, 1.5], [0.7, 0.3], 1.0), 0.2)
    at_2 = _grow([1.0, 1.5, 2.0], at_1, 1.0)

    np.testing.assert_allclose(fractions[:, 0], [0.7, 0.3, 0.0], atol=1e-6)
    np.testing.assert_allclose(fractions[:, 1], at_1, rtol=1e-5)
    np.testing.assert_allclose(fractions[:, 2], at_2, rtol=1e-5)


def test_clones_appearing_together_each_get_their_own_fraction():
    fractions = _predict(
        relative_fitness=jnp.array([1.5, 2.0]),
        initial_condition=jnp.array([1.0, 0.0, 0.0]),
        clone_first_appearance=jnp.array([0.0, 1.0, 1.0]),
        appearance_fraction=jnp.array([np.nan, 0.1, 0.25]),
    )
    np.testing.assert_allclose(fractions[:, 1], [0.65, 0.1, 0.25], rtol=1e-5)
    np.testing.assert_allclose(
        fractions[:, 2], _grow([1.0, 1.5, 2.0], [0.65, 0.1, 0.25], 1.0), rtol=1e-5
    )


def test_without_appearance_fraction_the_constant_seed_is_kept():
    fractions = _predict(
        relative_fitness=jnp.array([1.5]),
        initial_condition=jnp.array([1.0, 0.0]),
        clone_first_appearance=jnp.array([0.0, 1.0]),
    )
    seed = INITIAL_CLONE_FREQUENCY / (1.0 + INITIAL_CLONE_FREQUENCY)
    np.testing.assert_allclose(fractions[1, 1], seed, rtol=1e-5)


def test_the_appearance_fraction_is_differentiable():
    """The fit optimises it with JAX gradients: a larger seed gives the clone a
    larger fraction later on."""

    def later_fraction(seed):
        evolution = ClonalEvolution(
            relative_fitness=jnp.array([1.5]),
            initial_condition=jnp.array([1.0, 0.0]),
            clone_first_appearance=jnp.array([0.0, 1.0]),
            appearance_fraction=jnp.array([0.0, 1.0]) * seed,  # clone 0 ignored
        )
        return predict_clonal_fractions_with_appearing_subclones(evolution, TIMES)[1, 2]

    gradient = float(jax.grad(later_fraction)(0.2))
    assert np.isfinite(gradient)
    assert gradient > 0
