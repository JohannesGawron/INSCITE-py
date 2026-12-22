"""Tumour purity in the dependent model.

Plasma DNA is a mixture of tumour and non-tumour DNA. With a purity model, clone 0
(healthy) has fraction ``1 - purity(t)`` at every time point and no dynamics; the
tumour clones share ``purity(t)`` according to the growth model, run over the tumour
clones only. Purity gets a Gaussian-process prior on the logit scale,
``logit purity ~ N(logit(mean_purity), K)`` with
``K[i, j] = amplitude**2 * exp(-(t_i - t_j)**2 / (2 * length_scale**2))`` plus a
fixed jitter on the diagonal; the hyperparameters are passed in
(`PurityHyperparameters`).
``fit(mode="dependent", purity_hyperparameters=...)`` fits the purity at every observed time
point jointly with the dynamics (MAP: negative log-likelihood minus the GP's log
density). Only the dependent mode has a purity model.

The tumour composition depends only on fitness ratios among tumour clones, so one
tumour clone is the reference with fitness 1: the lowest-numbered tumour clone
present at the first time point.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import multivariate_normal

from inscite_py.growth import (
    PURITY_JITTER,
    clonal_fractions_with_purity,
    forecast_purity,
    predict_clonal_fractions_with_appearing_subclones,
    predict_clonal_fractions_with_purity,
    purity_log_prior,
)
from inscite_py.model import CappseqModel
from inscite_py.simulate import SimulationData
from inscite_py.types import ClonalEvolution, PurityHyperparameters

TIMES = np.arange(6, dtype=float)
HYPERPARAMETERS = PurityHyperparameters(
    length_scale=2.0, amplitude=1.5, mean_purity=0.4
)
TRUE_PURITY = np.array([0.6, 0.45, 0.3, 0.25, 0.35, 0.5])


def _kernel(times_a, times_b, hyperparameters=HYPERPARAMETERS):
    """The squared-exponential kernel, written out."""
    a, b = np.asarray(times_a)[:, None], np.asarray(times_b)[None, :]
    h = hyperparameters
    return h.amplitude**2 * np.exp(-((a - b) ** 2) / (2 * h.length_scale**2))


def _evolution(**fields) -> ClonalEvolution:
    """4 clones, all present from the start."""
    base = {
        "relative_fitness": jnp.array([1.3, 0.8, 1.1]),
        "initial_condition": jnp.array([0.7, 0.1, 0.15, 0.05]),
        "clone_first_appearance": jnp.zeros(4),
        "pseudotime_points": jnp.asarray(TIMES),
    }
    return ClonalEvolution(**{**base, **fields})


def _simulation(purity=TRUE_PURITY, seed=0):
    """4 clones, all present from the start, 30 variants, depth ~4000."""
    return SimulationData.simulate(
        relative_fitness=jnp.array([1.4, 0.8, 1.2]),
        n_variants=30,
        n_pseudotime_points=len(TIMES),
        sequencing_depth_n=4000.0,
        sequencing_depth_p=0.5,
        rng=np.random.default_rng(seed),
        new_subclones=False,
        purity=purity,
    )


# ---------------------------------------------------------------------------
# PurityHyperparameters and ClonalEvolution.purity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields, match",
    [
        ({"length_scale": 0.0}, "length_scale"),
        ({"amplitude": -1.0}, "amplitude"),
        ({"mean_purity": 0.0}, "mean_purity"),
        ({"mean_purity": 1.0}, "mean_purity"),
    ],
)
def test_purity_hyperparameters_rejects_invalid_values(fields, match):
    values = {"length_scale": 2.0, "amplitude": 1.5, "mean_purity": 0.4, **fields}
    with pytest.raises(ValueError, match=match):
        PurityHyperparameters(**values)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.2])
def test_clonal_evolution_rejects_purity_outside_zero_one(bad):
    purity = TRUE_PURITY.copy()
    purity[2] = bad
    with pytest.raises(ValueError, match="purity"):
        _evolution(purity=jnp.asarray(purity))


def test_clonal_evolution_rejects_purity_of_the_wrong_length():
    with pytest.raises(ValueError, match="purity"):
        _evolution(purity=jnp.asarray(TRUE_PURITY[:5]))


def test_purity_does_not_change_the_number_of_clones():
    evolution = _evolution(purity=jnp.asarray(TRUE_PURITY))
    assert evolution.relative_fitness.shape == (3,)
    np.testing.assert_allclose(evolution.purity, TRUE_PURITY)


# ---------------------------------------------------------------------------
# The Gaussian-process prior
# ---------------------------------------------------------------------------


def test_purity_log_prior_is_the_gaussian_density_of_logit_purity():
    expected = multivariate_normal.logpdf(
        logit(TRUE_PURITY),
        mean=np.full(len(TIMES), logit(HYPERPARAMETERS.mean_purity)),
        cov=_kernel(TIMES, TIMES) + PURITY_JITTER * np.eye(len(TIMES)),
    )

    result = float(purity_log_prior(jnp.asarray(TRUE_PURITY), TIMES, HYPERPARAMETERS))

    assert result == pytest.approx(expected, rel=1e-9)


def test_a_smoother_purity_trajectory_has_a_higher_prior():
    flat = np.full(len(TIMES), 0.4)
    jagged = np.array([0.8, 0.1, 0.8, 0.1, 0.8, 0.1])

    assert purity_log_prior(
        jnp.asarray(flat), TIMES, HYPERPARAMETERS
    ) > purity_log_prior(jnp.asarray(jagged), TIMES, HYPERPARAMETERS)


def test_forecast_purity_is_the_gp_conditional_mean():
    new_times = np.array([2.5, 6.0, 8.0])
    mu = logit(HYPERPARAMETERS.mean_purity)
    k = _kernel(TIMES, TIMES) + PURITY_JITTER * np.eye(len(TIMES))
    k_star = _kernel(TIMES, new_times)
    expected = expit(mu + k_star.T @ np.linalg.solve(k, logit(TRUE_PURITY) - mu))

    result = forecast_purity(
        jnp.asarray(TRUE_PURITY), TIMES, new_times, HYPERPARAMETERS
    )

    np.testing.assert_allclose(result, expected, rtol=1e-9)


def test_forecast_purity_reverts_to_the_mean_far_from_the_data():
    result = forecast_purity(
        jnp.asarray(TRUE_PURITY), TIMES, np.array([1000.0]), HYPERPARAMETERS
    )

    assert float(result[0]) == pytest.approx(HYPERPARAMETERS.mean_purity, rel=1e-9)


def test_forecast_purity_reproduces_the_observed_purity():
    result = forecast_purity(jnp.asarray(TRUE_PURITY), TIMES, TIMES, HYPERPARAMETERS)

    np.testing.assert_allclose(result, TRUE_PURITY, atol=1e-4)


# ---------------------------------------------------------------------------
# Clone fractions with purity
# ---------------------------------------------------------------------------


def test_clone_0_has_one_minus_purity():
    fractions = clonal_fractions_with_purity(
        _evolution(purity=jnp.asarray(TRUE_PURITY)), TIMES
    )

    np.testing.assert_allclose(fractions[0], 1.0 - TRUE_PURITY, rtol=1e-6)


def test_tumour_clones_share_the_purity_by_the_growth_model_without_clone_0():
    """The tumour composition is the growth model with clone 0's initial fraction
    set to 0 (so clone 0 drops out of the normalisation)."""
    evolution = _evolution(purity=jnp.asarray(TRUE_PURITY))
    without_clone_0 = _evolution(initial_condition=jnp.array([0.0, 0.1, 0.15, 0.05]))
    composition = np.asarray(
        predict_clonal_fractions_with_appearing_subclones(without_clone_0, TIMES)
    )[1:]

    fractions = np.asarray(clonal_fractions_with_purity(evolution, TIMES))

    np.testing.assert_allclose(fractions[1:], TRUE_PURITY * composition, rtol=1e-6)
    np.testing.assert_allclose(fractions.sum(axis=0), np.ones(len(TIMES)), rtol=1e-6)


def test_clone_0_s_initial_fraction_does_not_matter_with_purity():
    a = clonal_fractions_with_purity(_evolution(purity=jnp.asarray(TRUE_PURITY)), TIMES)
    b = clonal_fractions_with_purity(
        _evolution(
            purity=jnp.asarray(TRUE_PURITY),
            initial_condition=jnp.array([0.2, 0.1, 0.15, 0.05]),
        ),
        TIMES,
    )

    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_only_fitness_ratios_among_tumour_clones_matter():
    """Multiplying every tumour clone's fitness by the same factor leaves the
    fractions unchanged: one tumour clone has to be the fitness reference."""
    a = clonal_fractions_with_purity(_evolution(purity=jnp.asarray(TRUE_PURITY)), TIMES)
    b = clonal_fractions_with_purity(
        _evolution(
            purity=jnp.asarray(TRUE_PURITY),
            relative_fitness=1.7 * jnp.array([1.3, 0.8, 1.1]),
        ),
        TIMES,
    )

    np.testing.assert_allclose(a, b, rtol=1e-6)


# ---------------------------------------------------------------------------
# CappseqModel: objective and fit
# ---------------------------------------------------------------------------


def test_binomial_objective_uses_the_purity_fractions():
    sim = _simulation()
    model = CappseqModel(sim.capp_data, sim.structure)
    evolution = sim.clonal_evolution
    fractions = clonal_fractions_with_purity(evolution, TIMES)

    expected = model.independent_vaf_objective(
        ClonalEvolution(
            clonal_fractions=fractions, pseudotime_points=jnp.asarray(TIMES)
        )
    )

    assert float(model.binomial_objective(evolution)) == pytest.approx(
        float(expected), rel=1e-9
    )


def test_check_compatible_rejects_purity_with_another_number_of_time_points():
    sim = _simulation()
    model = CappseqModel(sim.capp_data, sim.structure)
    evolution = ClonalEvolution(
        relative_fitness=sim.clonal_evolution.relative_fitness,
        initial_condition=sim.clonal_evolution.initial_condition,
        clone_first_appearance=sim.clonal_evolution.clone_first_appearance,
        purity=jnp.asarray(TRUE_PURITY[:5]),
    )

    with pytest.raises(ValueError, match="purity"):
        model.binomial_objective(evolution)


def _purity_fit(sim):
    model = CappseqModel(sim.capp_data, sim.structure)
    evolution, result = model.fit(
        mode="dependent",
        clone_first_appearance=sim.clonal_evolution.clone_first_appearance,
        purity_hyperparameters=HYPERPARAMETERS,
        n_restarts=1,
        random_seed=0,
    )
    return model, evolution, result


def test_fit_with_purity_hyperparameters_returns_purity_and_its_hyperparameters():
    _, evolution, result = _purity_fit(_simulation())

    assert result.success, result.message
    assert evolution.purity.shape == (len(TIMES),)
    assert np.all(
        (np.asarray(evolution.purity) > 0) & (np.asarray(evolution.purity) < 1)
    )
    assert evolution.purity_hyperparameters == HYPERPARAMETERS


def test_fit_with_purity_hyperparameters_minimises_nll_minus_the_log_prior():
    model, evolution, result = _purity_fit(_simulation())

    expected = float(model.binomial_objective(evolution)) - float(
        purity_log_prior(evolution.purity, TIMES, HYPERPARAMETERS)
    )

    assert result.fun == pytest.approx(expected, rel=1e-9)


def test_fit_recovers_the_purity():
    _, evolution, _ = _purity_fit(_simulation())

    np.testing.assert_allclose(evolution.purity, TRUE_PURITY, atol=0.05)


def test_fit_recovers_fitness_ratios_relative_to_the_reference_tumour_clone():
    """Clone 1 is the reference (fitness 1); the true fitness is relative to clone 0,
    so compare ratios to clone 1."""
    sim = _simulation()
    _, evolution, _ = _purity_fit(sim)
    true = np.asarray(sim.clonal_evolution.relative_fitness)

    np.testing.assert_allclose(
        np.asarray(evolution.relative_fitness), true / true[0], rtol=0.1
    )


def test_the_reference_tumour_clone_has_fitness_one():
    _, evolution, _ = _purity_fit(_simulation())

    assert float(evolution.relative_fitness[0]) == 1.0


def test_fit_without_purity_hyperparameters_has_no_purity():
    sim = _simulation()
    evolution, _ = CappseqModel(sim.capp_data, sim.structure).fit(
        mode="dependent",
        clone_first_appearance=sim.clonal_evolution.clone_first_appearance,
        n_restarts=1,
        random_seed=0,
    )

    assert evolution.purity is None
    assert evolution.purity_hyperparameters is None


def test_independent_fit_rejects_purity_hyperparameters():
    sim = _simulation()
    with pytest.raises(ValueError, match="purity_hyperparameters"):
        CappseqModel(sim.capp_data, sim.structure).fit(
            mode="independent", purity_hyperparameters=HYPERPARAMETERS
        )


def _fixed_fit(sim):
    return CappseqModel(sim.capp_data, sim.structure).fit(
        mode="dependent",
        clone_first_appearance=sim.clonal_evolution.clone_first_appearance,
        purity_hyperparameters=HYPERPARAMETERS,
        fix_initial_timepoint=True,
        n_restarts=1,
        random_seed=0,
    )


def _tumour_proportions(structure) -> np.ndarray:
    """The structure's proportions without clone 0, renormalised."""
    proportions = np.asarray(
        structure.data.obs["relative_proportions"], dtype=float
    ).copy()
    proportions[0] = 0.0
    return proportions / proportions.sum()


def test_fixed_initial_timepoint_with_purity_fixes_the_tumour_composition():
    """With purity, fix_initial_timepoint fixes only the composition among tumour
    clones: the structure's proportions without clone 0, renormalised. Clone 0's
    proportion is the tissue's healthy fraction, not 1 - purity, so it's ignored."""
    sim = _simulation()

    evolution, result = _fixed_fit(sim)

    assert result.success, result.message
    np.testing.assert_allclose(
        evolution.initial_condition, _tumour_proportions(sim.structure), atol=1e-12
    )


def test_fixed_initial_timepoint_with_purity_fits_the_purity_at_time_0():
    """Purity at 0 is a parameter: the fitted fractions at 0 are clone 0 = 1 - the
    fitted purity, tumour clones = purity x the fixed composition."""
    sim = _simulation()

    evolution, _ = _fixed_fit(sim)

    fractions = np.asarray(clonal_fractions_with_purity(evolution, TIMES))
    purity_0 = float(evolution.purity[0])
    assert fractions[0, 0] == pytest.approx(1.0 - purity_0, rel=1e-9)
    np.testing.assert_allclose(
        fractions[1:, 0], purity_0 * _tumour_proportions(sim.structure)[1:], rtol=1e-9
    )
    np.testing.assert_allclose(evolution.purity[0], TRUE_PURITY[0], atol=0.05)


def test_purity_hyperparameters_needs_a_tumour_clone_at_the_first_time_point():
    """Only clone 0 at the first time point: the tumour has no composition there."""
    sim = _simulation()
    appearance = jnp.array([0.0, 1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="tumour clone"):
        CappseqModel(sim.capp_data, sim.structure).fit(
            mode="dependent",
            clone_first_appearance=appearance,
            purity_hyperparameters=HYPERPARAMETERS,
        )


# ---------------------------------------------------------------------------
# Simulation with purity
# ---------------------------------------------------------------------------


def test_simulation_records_the_purity():
    sim = _simulation()

    np.testing.assert_allclose(sim.clonal_evolution.purity, TRUE_PURITY)


def test_simulated_reads_follow_the_purity_fractions():
    """At depth ~10^6 the observed VAFs are within 5 standard errors of the expected
    VAFs from the purity fractions (fixed seed, so deterministic)."""
    sim = SimulationData.simulate(
        relative_fitness=jnp.array([1.4, 0.8, 1.2]),
        n_variants=30,
        n_pseudotime_points=len(TIMES),
        sequencing_depth_n=1e6,
        sequencing_depth_p=0.5,
        rng=np.random.default_rng(1),
        new_subclones=False,
        purity=TRUE_PURITY,
    )
    fractions = clonal_fractions_with_purity(sim.clonal_evolution, TIMES)
    expected = np.asarray(
        CappseqModel.compute_expected_cappseq_VAF(sim.structure, fractions)
    )
    alt = np.asarray(sim.capp_data.data.layers["variant_alleles"]).T
    total = np.asarray(sim.capp_data.data.layers["total_alleles"]).T
    observed = alt / total
    standard_error = np.sqrt(expected * (1 - expected) / total) + 1e-9

    assert observed.shape == expected.shape
    assert np.all(np.abs(observed - expected) <= 5 * standard_error)


def test_simulation_without_purity_is_unchanged():
    a = SimulationData.simulate(
        relative_fitness=jnp.array([1.4, 0.8, 1.2]),
        n_variants=30,
        n_pseudotime_points=len(TIMES),
        sequencing_depth_n=4000.0,
        sequencing_depth_p=0.5,
        rng=np.random.default_rng(2),
        new_subclones=False,
    )

    assert a.clonal_evolution.purity is None


def test_simulation_rejects_purity_of_the_wrong_length():
    with pytest.raises(ValueError, match="purity"):
        _simulation(purity=TRUE_PURITY[:4])


# ---------------------------------------------------------------------------
# Fractions at arbitrary times (for plotting and projection)
# ---------------------------------------------------------------------------


def _fitted_like(**fields) -> ClonalEvolution:
    """A purity evolution as `fit` returns it: purity at the observed times plus the
    hyperparameters it was fitted with."""
    return _evolution(
        purity=jnp.asarray(TRUE_PURITY),
        purity_hyperparameters=HYPERPARAMETERS,
        **fields,
    )


def test_predicted_fractions_at_the_observed_times_use_the_fitted_purity():
    evolution = _fitted_like()

    result = predict_clonal_fractions_with_purity(evolution, TIMES)

    np.testing.assert_allclose(
        result, clonal_fractions_with_purity(evolution, TIMES), rtol=1e-6
    )


def test_predicted_fractions_between_and_after_the_observed_times():
    """Purity at new times is the GP forecast, at observed times (0 and 5 here) the
    fitted purity; the tumour composition is the growth model without clone 0,
    evaluated at the same times."""
    evolution = _fitted_like()
    times = np.array([0.0, 0.5, 2.5, 5.0, 6.5, 9.0])
    purity = np.asarray(
        forecast_purity(jnp.asarray(TRUE_PURITY), TIMES, times, HYPERPARAMETERS)
    )
    purity[[0, 3]] = TRUE_PURITY[[0, 5]]
    without_clone_0 = _evolution(initial_condition=jnp.array([0.0, 0.1, 0.15, 0.05]))
    composition = np.asarray(
        predict_clonal_fractions_with_appearing_subclones(without_clone_0, times)
    )[1:]

    result = np.asarray(predict_clonal_fractions_with_purity(evolution, times))

    np.testing.assert_allclose(result[0], 1.0 - purity, rtol=1e-6)
    np.testing.assert_allclose(result[1:], purity * composition, rtol=1e-6)


def test_predicted_fractions_need_the_purity_hyperparameters():
    evolution = _evolution(purity=jnp.asarray(TRUE_PURITY))

    with pytest.raises(ValueError, match="purity_hyperparameters"):
        predict_clonal_fractions_with_purity(evolution, np.array([0.0, 6.5]))


def test_predicted_fractions_need_the_observed_times():
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.3, 0.8, 1.1]),
        initial_condition=jnp.array([0.7, 0.1, 0.15, 0.05]),
        purity=jnp.asarray(TRUE_PURITY),
        purity_hyperparameters=HYPERPARAMETERS,
    )

    with pytest.raises(ValueError, match="pseudotime_points"):
        predict_clonal_fractions_with_purity(evolution, np.array([0.0, 6.5]))
