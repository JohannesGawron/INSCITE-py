"""Tests for CappseqModel (src/inscite_py/model.py).

Several tests here are regression tests for bugs found and fixed while building this
class, rather than just spec coverage — noted in their docstrings:

- `predict_clonal_fractions` never prepending the reference clone's growth rate of 0,
  which silently broadcast a single growth rate across all clones for n_clones == 2
  (clonal fractions were constant over time, dynamics were a no-op) and raised a
  `TypeError` outright for n_clones >= 3.
- `log_binom`/`log_binomial_model` relying on plain `scipy.stats.binom` (not
  JAX-traceable) instead of `jax.scipy.stats.binom`, and not accounting for `self`
  in `jax.vmap`'s `in_axes`.
- A transpose mismatch between `capp_data`'s native `(n_timepoints, n_variants)` AnnData
  layout and `compute_expected_cappseq_VAF`'s `(n_variants, n_timepoints)` output.
- A stray debug-printing block (`if np.any(mask): ...`) that broke `jax.jit`, since it
  required converting a traced array to a concrete Python bool.

`fit()`'s tests check actual parameter recovery from simulated data (mode="dependent"),
not just that the optimizer runs — a bug there could easily still produce a finite,
converged-looking result.
"""

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
from scipy.stats import binom as scipy_binom

from inscite_py.growth import predict_clonal_fractions_with_appearing_subclones
from inscite_py.model import CappseqModel
from inscite_py.simulate import SimulationData
from inscite_py.tree import Tree
from inscite_py.types import (
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    SingleCellData,
    reconcile_variants,
)

VARIANTS = ["chr1:100:A/G", "chr1:200:C/T"]


# ---------------------------------------------------------------------------
# Factories for CappseqData/ClonalStructure/ClonalEvolution fixtures.
# ---------------------------------------------------------------------------


def _capp_data(pseudotimes=(0.0, 1.0, 2.0)):
    n = len(pseudotimes)
    total = pl.DataFrame(
        {
            "pseudotime_points": list(pseudotimes),
            VARIANTS[0]: [100] * n,
            VARIANTS[1]: [100] * n,
        }
    )
    variant = pl.DataFrame(
        {
            "pseudotime_points": list(pseudotimes),
            VARIANTS[0]: [10, 20, 30][:n],
            VARIANTS[1]: [5] * n,
        }
    )
    return CappseqData.from_matrices(total_alleles=total, variant_alleles=variant)


def _structure(n_clones=2):
    clone_ids = [f"c{i}" for i in range(n_clones)]
    proportions = [1.0 / n_clones] * n_clones
    alt0 = [0] * n_clones
    if n_clones > 1:
        alt0[1] = 50
    total = pl.DataFrame(
        {
            "clone_ids": clone_ids,
            "relative_proportions": proportions,
            VARIANTS[0]: [100] * n_clones,
            VARIANTS[1]: [100] * n_clones,
        }
    )
    variant = pl.DataFrame(
        {
            "clone_ids": clone_ids,
            "relative_proportions": proportions,
            VARIANTS[0]: alt0,
            VARIANTS[1]: [0] * n_clones,
        }
    )
    return ClonalStructure.from_matrices(total_alleles=total, variant_alleles=variant)


def _model(pseudotimes=(0.0, 1.0, 2.0), n_clones=2):
    return CappseqModel(
        capp_data=_capp_data(pseudotimes), structure=_structure(n_clones)
    )


def _binomial_evolution(
    model, *, relative_fitness=(1.2,), initial_condition=(0.5, 0.5)
):
    """A ClonalEvolution with only the fields binomial_objective actually uses —
    clone_first_appearance/clonal_fractions/resolution are irrelevant to it and are
    left None (see ClonalEvolution's docstring)."""
    return ClonalEvolution(
        relative_fitness=jnp.array(relative_fitness),
        initial_condition=jnp.array(initial_condition),
    )


def _independent_evolution(clonal_fractions):
    """A ClonalEvolution with only the field independent_vaf_objective actually uses —
    relative_fitness/clone_first_appearance/resolution/initial_condition are irrelevant
    to it and are left None."""
    return ClonalEvolution(clonal_fractions=jnp.array(clonal_fractions))


# ---------------------------------------------------------------------------
# fit(mode="dependent", clone_first_appearance=...)
#
# The appearance times are passed in, or computed from a tree (next section). fit
# no longer derives them from the structure's genotypes; a structure without a tree
# can't be dated yet.
# ---------------------------------------------------------------------------


def _fit_dependent(model, appearance, **kwargs):
    return model.fit(
        mode="dependent",
        clone_first_appearance=jnp.asarray(appearance),
        fix_initial_timepoint=True,
        n_restarts=3,
        random_seed=0,
        **kwargs,
    )


def test_fit_dependent_without_clone_first_appearance_is_not_implemented():
    """A structure without a tree (e.g. from B-SCITE) can't be dated yet."""
    with pytest.raises(NotImplementedError, match="tree"):
        _model().fit(mode="dependent", n_restarts=1, random_seed=0)


@pytest.mark.parametrize(
    "appearance",
    [
        [0.0],  # one entry for two clones
        [0.0, 1.5],  # 1.5 is not an observed pseudotime
        [1.0, 1.0],  # clone 0 must appear at the earliest pseudotime
    ],
)
def test_fit_dependent_rejects_invalid_clone_first_appearance(appearance):
    with pytest.raises(ValueError, match="clone_first_appearance"):
        _fit_dependent(_model(), appearance)


def test_fit_independent_rejects_clone_first_appearance():
    """Independent fractions per time point have no appearance times; passing them
    is a mistake, not something to ignore silently."""
    with pytest.raises(ValueError, match="clone_first_appearance"):
        _model().fit(
            mode="independent",
            clone_first_appearance=jnp.array([0.0, 0.0]),
            n_restarts=1,
            random_seed=0,
        )


def test_fit_dependent_uses_the_given_appearance_times():
    """The fitted evolution carries the appearance times it was fitted with, and
    its objective value is binomial_objective at the fitted parameters with those
    times; different times give a different fit."""
    model = _model()
    early, result_early = _fit_dependent(model, [0.0, 0.0])
    late, result_late = _fit_dependent(model, [0.0, 2.0])

    np.testing.assert_array_equal(np.asarray(early.clone_first_appearance), [0, 0])
    np.testing.assert_array_equal(np.asarray(late.clone_first_appearance), [0, 2])
    for evolution, result in ((early, result_early), (late, result_late)):
        assert float(model.binomial_objective(evolution)) == pytest.approx(result.fun)
    assert not np.isclose(result_early.fun, result_late.fun)


def _model_with_a_mutated_root():
    """A structure as the tree search can produce it: clone 0 (the root, healthy
    tissue) carries VARIANTS[0], so every clone does; clone 1 also carries
    VARIANTS[1]."""
    capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "pseudotime_points": [0.0, 1.0, 2.0],
                VARIANTS[0]: [500, 500, 500],
                VARIANTS[1]: [100, 100, 100],
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "pseudotime_points": [0.0, 1.0, 2.0],
                VARIANTS[0]: [0, 0, 50],
                VARIANTS[1]: [0, 0, 0],
            }
        ),
    )
    clones = {"clone_ids": ["c0", "c1"], "relative_proportions": [0.5, 0.5]}
    structure = ClonalStructure.from_matrices(
        total_alleles=pl.DataFrame(
            {**clones, VARIANTS[0]: [2, 2], VARIANTS[1]: [2, 2]}
        ),
        variant_alleles=pl.DataFrame(
            {**clones, VARIANTS[0]: [1, 1], VARIANTS[1]: [0, 1]}
        ),
    )
    return CappseqModel(capp_data=capp, structure=structure)


def test_mutated_root_with_clone_0_founding_gives_a_finite_fit():
    """With clone 0 founding, a mutated root still gives finite predicted fractions
    that sum to 1, and a finite fit."""
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.2]),
        initial_condition=jnp.array([1.0, 0.0]),
        clone_first_appearance=jnp.array([0.0, 2.0]),
    )
    fractions = np.asarray(
        predict_clonal_fractions_with_appearing_subclones(
            evolution, np.array([0.0, 1.0, 2.0])
        )
    )
    assert np.isfinite(fractions).all()
    np.testing.assert_allclose(fractions.sum(axis=0), 1.0, atol=1e-6)

    _, result = _fit_dependent(_model_with_a_mutated_root(), [0.0, 2.0])
    assert np.isfinite(result.fun)


# ---------------------------------------------------------------------------
# Objective scaling for the optimizer
#
# The negative log-likelihood grows with the number of reads (here ~10^5 at depth
# 4000), and SLSQP isn't scale-invariant: on the raw objective it can stop after the
# first evaluation ("Positive directional derivative for linesearch"). Both fit
# modes therefore hand SLSQP the objective divided by the number of observations
# (variants x time points). The optimum doesn't move, and result.fun stays the
# unscaled negative log-likelihood.
# ---------------------------------------------------------------------------


def _deep_simulation():
    """6 clones (some appearing later), 10 variants, 4 time points, depth ~4000.
    On this case the unscaled dependent fit stops early (nll ~210, not converged)."""
    rng = np.random.default_rng(0)
    return SimulationData.simulate(
        relative_fitness=jnp.asarray(rng.uniform(0.8, 1.5, 5)),
        n_variants=10,
        n_pseudotime_points=4,
        sequencing_depth_n=4000.0,
        sequencing_depth_p=0.5,
        rng=rng,
        new_subclones=True,
        min_founding_clones=1,
    )


def _wide_simulation():
    """20 clones, 60 variants, 6 time points, depth ~4000. On this case the unscaled
    independent fit stops after its first evaluation."""
    rng = np.random.default_rng(7)
    return SimulationData.simulate(
        relative_fitness=jnp.asarray(rng.uniform(0.7, 1.6, 19)),
        n_variants=60,
        n_pseudotime_points=6,
        sequencing_depth_n=4000.0,
        sequencing_depth_p=0.5,
        rng=rng,
        new_subclones=True,
        min_founding_clones=3,
    )


def test_fit_dependent_converges_to_at_most_the_true_parameters_nll():
    """The true parameters are in the model (the simulation's constant seed is a
    valid appearance fraction), so the maximum-likelihood fit can't be worse."""
    sim = _deep_simulation()
    model = CappseqModel(sim.capp_data, sim.structure)
    true_nll = float(model.binomial_objective(sim.clonal_evolution))

    _, result = model.fit(
        mode="dependent",
        clone_first_appearance=sim.clonal_evolution.clone_first_appearance,
        n_restarts=1,
        random_seed=0,
    )
    assert result.success, result.message
    assert result.fun <= true_nll + 1e-3


def test_fit_independent_reaches_at_most_the_true_fractions_nll():
    """Free fractions per time point include the true ones, so the fit can't be
    worse than the true fractions."""
    sim = _wide_simulation()
    model = CappseqModel(sim.capp_data, sim.structure)
    pseudotimes = np.asarray(sim.capp_data.data.obs["pseudotime_points"], dtype=float)
    true_fractions = predict_clonal_fractions_with_appearing_subclones(
        sim.clonal_evolution, pseudotimes
    )
    true_nll = float(
        model.independent_vaf_objective(
            ClonalEvolution(clonal_fractions=true_fractions)
        )
    )

    _, result = model.fit(mode="independent", n_restarts=1, random_seed=0)
    assert result.fun <= true_nll + 1e-3


@pytest.mark.parametrize("mode", ["dependent", "independent"])
def test_fit_reports_the_unscaled_negative_log_likelihood(mode):
    sim = _deep_simulation()
    model = CappseqModel(sim.capp_data, sim.structure)
    kwargs = (
        {"clone_first_appearance": sim.clonal_evolution.clone_first_appearance}
        if mode == "dependent"
        else {}
    )
    evolution, result = model.fit(mode=mode, n_restarts=1, random_seed=0, **kwargs)
    objective = (
        model.binomial_objective
        if mode == "dependent"
        else model.independent_vaf_objective
    )
    assert result.fun == pytest.approx(float(objective(evolution)), rel=1e-9)


# ---------------------------------------------------------------------------
# fit(mode="dependent"): fitted appearance fractions
#
# Each clone that appears after the first time point gets one free parameter, its
# fraction at its appearance time (ClonalEvolution.appearance_fraction, see
# tests/test_growth.py), fitted with the fitness (and, unless fixed, the initial
# fractions). Founding clones keep initial_condition; their entries are NaN.
# ---------------------------------------------------------------------------

SEED_TIMES = (0.0, 1.0, 2.0, 3.0)
TRUE_FITNESS = 1.6
TRUE_SEED = 0.15


def _seeded_clone_model() -> CappseqModel:
    """Clone 1 (carrying VARIANTS[0], heterozygous) appears at t=1 with fraction
    0.15 and fitness 1.6; reads are the expected counts at depth 4,000, rounded."""
    fraction = [0.0, TRUE_SEED]
    for _ in SEED_TIMES[2:]:
        grown = fraction[-1] * TRUE_FITNESS
        fraction.append(grown / (1.0 - fraction[-1] + grown))
    depth = 4_000
    capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(SEED_TIMES),
                VARIANTS[0]: [depth] * 4,
                VARIANTS[1]: [depth] * 4,
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(SEED_TIMES),
                VARIANTS[0]: [round(depth * f / 2) for f in fraction],
                VARIANTS[1]: [0] * 4,
            }
        ),
    )
    clones = {"clone_ids": ["c0", "c1"], "relative_proportions": [1.0, 0.0]}
    structure = ClonalStructure.from_matrices(
        total_alleles=pl.DataFrame(
            {**clones, VARIANTS[0]: [2, 2], VARIANTS[1]: [2, 2]}
        ),
        variant_alleles=pl.DataFrame(
            {**clones, VARIANTS[0]: [0, 1], VARIANTS[1]: [0, 0]}
        ),
    )
    return CappseqModel(capp_data=capp, structure=structure)


@pytest.mark.parametrize("fix_initial_timepoint", [True, False])
def test_fit_dependent_recovers_the_appearance_fraction(fix_initial_timepoint):
    """Noise-free reads: the fit recovers the seed of the clone appearing at t=1
    and its fitness. With the old constant seed (1e-3) it could not reach the
    observed fraction 0.15 at t=1."""
    evolution, _ = _seeded_clone_model().fit(
        mode="dependent",
        clone_first_appearance=jnp.array([0.0, 1.0]),
        fix_initial_timepoint=fix_initial_timepoint,
        n_restarts=3,
        random_seed=0,
    )
    seeds = np.asarray(evolution.appearance_fraction)
    assert np.isnan(seeds[0])
    assert seeds[1] == pytest.approx(TRUE_SEED, abs=2e-3)
    assert float(evolution.relative_fitness[0]) == pytest.approx(TRUE_FITNESS, rel=1e-2)


def test_fit_dependent_with_founding_clones_only_has_no_appearance_fractions():
    evolution, _ = _fit_dependent(_model(), [0.0, 0.0])
    assert np.isnan(np.asarray(evolution.appearance_fraction)).all()


# ---------------------------------------------------------------------------
# fit(mode="dependent", tree=...): dates computed by the model
#
# With single_cell_data, CappseqModel dates every variant once, at creation
# (tree_structure.variant_first_appearance, with the model's min_vaf/min_reads).
# fit(mode="dependent", tree=...) then only calls clone_first_appearance, so it can
# run once per tree inside an MCMC.
# ---------------------------------------------------------------------------

OTHER_SC_VARIANT = "chr9:900:T/C"
TREE = Tree(parent=[-1, 0], mutation_node=[1, -1], variant_names=VARIANTS)


def _sc_naming(*variants) -> SingleCellData:
    """Single-cell data naming `variants` (plus an unrelated one), all covered."""
    names = [*variants, OTHER_SC_VARIANT]

    def frame(value):
        return pl.DataFrame(
            {"cell_ids": ["cell0", "cell1"], **{n: [value, value] for n in names}}
        )

    return SingleCellData.from_matrices(
        total_alleles=frame(20), variant_alleles=frame(0)
    )


def _stray_read_capp(pseudotimes=(0.0, 1.0, 2.0)) -> CappseqData:
    """VARIANTS[0] (clone 1's own variant in TREE) has one stray read at t=0
    (1/500 = 0.002) and a real detection at t=2."""
    n = len(pseudotimes)
    return CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(pseudotimes),
                VARIANTS[0]: [500] * n,
                VARIANTS[1]: [100] * n,
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(pseudotimes),
                VARIANTS[0]: [1, 0, 50][:n],
                VARIANTS[1]: [0] * n,
            }
        ),
    )


def _dated_model(sc=None, **fields) -> CappseqModel:
    return CappseqModel(
        capp_data=_stray_read_capp(),
        structure=_structure(n_clones=2),
        single_cell_data=_sc_naming() if sc is None else sc,
        **fields,
    )


def _fit_tree(model, tree=TREE, **kwargs):
    return model.fit(
        mode="dependent",
        tree=tree,
        fix_initial_timepoint=True,
        n_restarts=3,
        random_seed=0,
        **kwargs,
    )


def test_fit_dependent_dates_the_clones_from_the_tree():
    """Clone 1 introduces VARIANTS[0], first detected at t=2 (with min_vaf above the
    stray read). The fit uses exactly those dates: same result as passing them."""
    model = _dated_model(min_vaf=0.01)
    evolution, result = _fit_tree(model)
    _, explicit = _fit_dependent(model, [0.0, 2.0])

    np.testing.assert_array_equal(
        np.asarray(evolution.clone_first_appearance), [0.0, 2.0]
    )
    assert result.fun == pytest.approx(explicit.fun)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [({}, [0.0, 0.0]), ({"min_vaf": 0.01}, [0.0, 2.0]), ({"min_reads": 2}, [0.0, 2.0])],
)
def test_detection_thresholds_are_model_fields(fields, expected):
    evolution, _ = _fit_tree(_dated_model(**fields))
    np.testing.assert_array_equal(
        np.asarray(evolution.clone_first_appearance), expected
    )


def test_a_variant_covered_in_the_single_cells_dates_its_clone_to_time_zero():
    """The single-cell sample is time 0, whatever CAPP-seq detects later."""
    model = _dated_model(sc=_sc_naming(VARIANTS[0]), min_vaf=0.01)
    evolution, _ = _fit_tree(model)
    np.testing.assert_array_equal(
        np.asarray(evolution.clone_first_appearance), [0.0, 0.0]
    )


def test_variant_dates_are_computed_once_at_creation_not_per_fit(monkeypatch):
    """The per-variant dating runs once, when the model is created; fits (one per
    tree in an MCMC) only group the dates by node."""
    import inscite_py.model as model_module

    calls = []
    original = model_module.variant_first_appearance

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model_module, "variant_first_appearance", counting)
    model = _dated_model(min_vaf=0.01)
    assert len(calls) == 1

    _fit_tree(model)
    _fit_tree(model)
    assert len(calls) == 1


def test_creation_with_single_cell_data_needs_capp_seq_time_zero():
    with pytest.raises(ValueError, match="0"):
        CappseqModel(
            capp_data=_capp_data(pseudotimes=(1.0, 2.0, 3.0)),
            structure=_structure(n_clones=2),
            single_cell_data=_sc_naming(),
        )


def test_fit_with_a_tree_needs_single_cell_data():
    model = CappseqModel(capp_data=_stray_read_capp(), structure=_structure(2))
    with pytest.raises(ValueError, match="single_cell_data"):
        _fit_tree(model)


def test_fit_rejects_both_a_tree_and_clone_first_appearance():
    with pytest.raises(ValueError, match="clone_first_appearance"):
        _fit_tree(_dated_model(), clone_first_appearance=jnp.array([0.0, 0.0]))


def test_fit_independent_rejects_a_tree():
    with pytest.raises(ValueError, match="tree"):
        _dated_model().fit(mode="independent", tree=TREE, n_restarts=1, random_seed=0)


def test_fit_with_a_tree_variant_unsupported_by_data_raises():
    """VARIANTS[1] is included in this tree but never detected by CAPP-seq and not
    in the single-cell data."""
    tree = Tree(parent=[-1, 0], mutation_node=[1, 1], variant_names=VARIANTS)
    with pytest.raises(ValueError, match=VARIANTS[1]):
        _fit_tree(_dated_model(), tree=tree)


# ---------------------------------------------------------------------------
# Construction / __post_init__
# ---------------------------------------------------------------------------


def test_construction_accepts_matching_variants():
    _model()  # should not raise


def test_construction_rejects_variant_mismatch():
    capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame({"pseudotime_points": [0.0], "chr9:1:A/G": [100]}),
        variant_alleles=pl.DataFrame({"pseudotime_points": [0.0], "chr9:1:A/G": [10]}),
    )
    with pytest.raises(ValueError, match="must share the exact same variants"):
        CappseqModel(capp_data=capp, structure=_structure())


# ---------------------------------------------------------------------------
# check_compatible (binomial_objective's contract)
# ---------------------------------------------------------------------------


def test_check_compatible_accepts_valid_evolution():
    model = _model()
    model.check_compatible(_binomial_evolution(model))  # should not raise


def test_check_compatible_rejects_n_clones_mismatch():
    model = _model(n_clones=2)
    bad = _binomial_evolution(
        model, relative_fitness=(1.2, 1.3), initial_condition=(0.3, 0.3, 0.4)
    )
    with pytest.raises(ValueError, match="clone"):
        model.check_compatible(bad)


def test_check_compatible_rejects_missing_relative_fitness():
    model = _model()
    evolution = ClonalEvolution(initial_condition=jnp.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="relative_fitness"):
        model.check_compatible(evolution)


def test_check_compatible_rejects_missing_initial_condition():
    model = _model()
    evolution = ClonalEvolution(relative_fitness=jnp.array([1.2]))
    with pytest.raises(ValueError, match="initial_condition"):
        model.check_compatible(evolution)


# ---------------------------------------------------------------------------
# check_compatible_independent (independent_vaf_objective's contract — a
# genuinely different one from check_compatible's, since it validates against
# capp_data's actual observed time points, not the resolution-discretized grid)
# ---------------------------------------------------------------------------


def test_check_compatible_independent_accepts_valid_evolution():
    model = _model(pseudotimes=(0.0, 1.0, 2.0))
    evolution = _independent_evolution(jnp.full((2, 3), 0.5))
    model.check_compatible_independent(evolution)  # should not raise


def test_check_compatible_independent_rejects_n_clones_mismatch():
    model = _model(n_clones=2)
    evolution = _independent_evolution(jnp.full((3, 3), 1.0 / 3))
    with pytest.raises(ValueError, match="clone"):
        model.check_compatible_independent(evolution)


def test_check_compatible_independent_rejects_timepoint_mismatch():
    model = _model(pseudotimes=(0.0, 1.0, 2.0))
    evolution = _independent_evolution(jnp.full((2, 5), 0.5))
    with pytest.raises(ValueError, match="time step"):
        model.check_compatible_independent(evolution)


def test_check_compatible_independent_rejects_missing_clonal_fractions():
    model = _model()
    with pytest.raises(ValueError, match="clonal_fractions"):
        model.check_compatible_independent(ClonalEvolution())


# ---------------------------------------------------------------------------
# predict_clonal_fractions / predict_clonal_fraction_timepoints
# ---------------------------------------------------------------------------


def test_predict_clonal_fractions_matches_hand_computation():
    """Regression test: the reference clone's growth rate must be 0, not the same
    rate as every other clone (see module docstring)."""
    model = _model()
    evolution = _binomial_evolution(
        model, relative_fitness=(1.2,), initial_condition=(0.5, 0.5)
    )
    result = model.predict_clonal_fractions(evolution, 1.0)
    unnormalized = np.array([0.5 * np.exp(0.0), 0.5 * np.exp(np.log(1.2))])
    expected = unnormalized / unnormalized.sum()
    assert np.allclose(result, expected)


def test_predict_clonal_fractions_at_pseudotime_zero_returns_initial_condition():
    model = _model()
    evolution = _binomial_evolution(
        model, relative_fitness=(1.2,), initial_condition=(0.5, 0.5)
    )
    result = model.predict_clonal_fractions(evolution, 0.0)
    assert np.allclose(result, [0.5, 0.5])


def test_predict_clonal_fractions_supports_three_clones():
    """Regression test: used to raise TypeError (broadcasting (3,) against (2,))."""
    model = _model(n_clones=3)
    evolution = _binomial_evolution(
        model, relative_fitness=(1.2, 1.5), initial_condition=(0.3, 0.3, 0.4)
    )
    result = model.predict_clonal_fractions(evolution, 1.0)
    assert result.shape == (3,)
    assert np.isclose(float(jnp.sum(result)), 1.0)


def test_predict_clonal_fraction_timepoints_matches_per_timepoint_calls():
    """Regression test for the vmap wiring: batching over pseudotime must give the
    same result as calling predict_clonal_fractions once per pseudotime."""
    model = _model(pseudotimes=(0.0, 1.0, 2.0))
    evolution = _binomial_evolution(model)
    pseudotimes = jnp.array([0.0, 1.0, 2.0])
    per_call = jnp.stack(
        [model.predict_clonal_fractions(evolution, t) for t in pseudotimes], axis=1
    )
    vmapped = model.predict_clonal_fraction_timepoints(evolution, pseudotimes)
    assert jnp.allclose(per_call, vmapped)


# ---------------------------------------------------------------------------
# log_binom / log_binomial_model
# ---------------------------------------------------------------------------


def test_log_binom_matches_scipy_reference():
    model = _model()
    result = model.log_binom(jnp.array(5.0), jnp.array(10.0), jnp.array(0.5))
    assert np.isclose(float(result), scipy_binom.logpmf(5, 10, 0.5))


@pytest.mark.parametrize(
    "supporting_reads,depth,vaf",
    [(5.0, 0.0, 0.5), (5.0, 10.0, float("nan")), (float("nan"), 10.0, 0.5)],
)
def test_log_binom_zero_for_invalid_entries(supporting_reads, depth, vaf):
    model = _model()
    result = model.log_binom(
        jnp.array(supporting_reads), jnp.array(depth), jnp.array(vaf)
    )
    assert float(result) == 0.0


def test_log_binomial_model_matches_scipy_elementwise():
    """Regression test for the double-vmap: self must not be batched (in_axes), and
    jax.scipy.stats.binom must be used, not plain scipy.stats (not JAX-traceable)."""
    model = _model()
    supporting_reads = jnp.array([[5.0, 3.0], [2.0, 0.0]])
    depth = jnp.array([[10.0, 10.0], [10.0, 0.0]])
    vaf = jnp.array([[0.5, 0.3], [0.2, 0.5]])
    result = model.log_binomial_model(supporting_reads, depth, vaf)
    expected = np.array(
        [
            [scipy_binom.logpmf(5, 10, 0.5), scipy_binom.logpmf(3, 10, 0.3)],
            [scipy_binom.logpmf(2, 10, 0.2), 0.0],  # depth == 0 -> invalid -> 0
        ]
    )
    assert result.shape == (2, 2)
    assert np.allclose(result, expected)


# ---------------------------------------------------------------------------
# compute_expected_cappseq_VAF
# ---------------------------------------------------------------------------


def test_compute_expected_cappseq_VAF_matches_hand_computation():
    model = (
        _model()
    )  # structure: c0 has 0 alt alleles for both variants, c1 has 50 for VARIANTS[0]
    clonal_fractions = jnp.array([[0.4], [0.6]])
    result = model.compute_expected_cappseq_VAF(model.structure, clonal_fractions)
    # VARIANTS[0]: alt = 0*0.4 + 50*0.6 = 30, total = 100*0.4 + 100*0.6 = 100 -> VAF 0.3
    # VARIANTS[1]: alt = 0, total = 100 -> VAF 0.0
    assert np.allclose(result, [[0.3], [0.0]])


def test_compute_expected_cappseq_VAF_nan_when_total_alleles_zero():
    capp = _capp_data(pseudotimes=(0.0,))
    structure = ClonalStructure.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "clone_ids": ["c0", "c1"],
                "relative_proportions": [0.5, 0.5],
                VARIANTS[0]: [0, 0],
                VARIANTS[1]: [0, 0],
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "clone_ids": ["c0", "c1"],
                "relative_proportions": [0.5, 0.5],
                VARIANTS[0]: [0, 0],
                VARIANTS[1]: [0, 0],
            }
        ),
    )
    model = CappseqModel(capp_data=capp, structure=structure)
    result = model.compute_expected_cappseq_VAF(
        model.structure, jnp.array([[0.5], [0.5]])
    )
    assert bool(jnp.all(jnp.isnan(result)))


# ---------------------------------------------------------------------------
# binomial_objective
# ---------------------------------------------------------------------------


def _minimal_binomial_model():
    """1 timepoint, 1 variant, 2 clones — small enough to hand-compute exactly."""
    capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame({"pseudotime_points": [0.0], VARIANTS[0]: [100]}),
        variant_alleles=pl.DataFrame({"pseudotime_points": [0.0], VARIANTS[0]: [30]}),
    )
    structure = ClonalStructure.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "clone_ids": ["c0", "c1"],
                "relative_proportions": [0.5, 0.5],
                VARIANTS[0]: [100, 100],
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "clone_ids": ["c0", "c1"],
                "relative_proportions": [0.5, 0.5],
                VARIANTS[0]: [0, 50],
            }
        ),
    )
    return CappseqModel(capp_data=capp, structure=structure)


def test_binomial_objective_matches_hand_computation():
    """Regression test for the capp_data/VAF transpose mismatch: an orientation bug
    here would still produce *a* finite number, so this checks the exact value, not
    just that it runs."""
    model = _minimal_binomial_model()
    # relative_fitness=1.0 and pseudotime=0.0 both make growth irrelevant, isolating
    # the VAF/binomial-likelihood plumbing being tested here from the growth model.
    evolution = _binomial_evolution(
        model, relative_fitness=(1.0,), initial_condition=(0.5, 0.5)
    )
    result = model.binomial_objective(evolution)

    vaf = 25.0 / 100.0  # alt = 0*0.5 + 50*0.5 = 25, total = 100*0.5 + 100*0.5 = 100
    eps = 1e-7
    vaf_scaled = vaf * (1 - 2 * eps) + eps
    expected = -scipy_binom.logpmf(30, 100, vaf_scaled)
    assert np.isclose(float(result), expected)


def test_binomial_objective_is_differentiable():
    model = _minimal_binomial_model()
    evolution = _binomial_evolution(
        model, relative_fitness=(1.2,), initial_condition=(0.5, 0.5)
    )

    def objective(relative_fitness, initial_condition):
        candidate = ClonalEvolution(
            relative_fitness=relative_fitness,
            clone_first_appearance=evolution.clone_first_appearance,
            clonal_fractions=evolution.clonal_fractions,
            resolution=evolution.resolution,
            initial_condition=initial_condition,
        )
        return model.binomial_objective(candidate)

    value, grads = jax.value_and_grad(objective, argnums=(0, 1))(
        evolution.relative_fitness, evolution.initial_condition
    )
    assert np.isfinite(value)
    assert all(np.all(np.isfinite(g)) for g in grads)
    assert not np.allclose(grads[1], 0.0)  # a real, non-trivial gradient


def test_binomial_objective_is_jit_compatible():
    """Regression test for the `if np.any(mask): ...` debug block, which broke
    jax.jit with TracerBoolConversionError."""
    model = _minimal_binomial_model()
    evolution = _binomial_evolution(
        model, relative_fitness=(1.2,), initial_condition=(0.5, 0.5)
    )

    def objective(relative_fitness):
        candidate = ClonalEvolution(
            relative_fitness=relative_fitness,
            clone_first_appearance=evolution.clone_first_appearance,
            clonal_fractions=evolution.clonal_fractions,
            resolution=evolution.resolution,
            initial_condition=evolution.initial_condition,
        )
        return model.binomial_objective(candidate)

    eager = objective(evolution.relative_fitness)
    jitted = jax.jit(objective)(evolution.relative_fitness)
    assert np.isclose(float(eager), float(jitted))


def test_binomial_objective_ignores_clonal_fractions_and_resolution_fields():
    """binomial_objective (now always the appearance-aware implementation) derives
    fractions from relative_fitness/initial_condition/clone_first_appearance —
    clonal_evolution.clonal_fractions/resolution are irrelevant to it (they matter for
    independent_vaf_objective/check_compatible_independent instead). clone_first_appearance
    itself is deliberately NOT varied here — unlike clonal_fractions/resolution, it does
    change the result (see test_binomial_objective_with_all_founders_matches_classic_growth_model)."""
    model = _model()
    evolution_a = ClonalEvolution(
        relative_fitness=jnp.array([1.2]),
        initial_condition=jnp.array([0.5, 0.5]),
        clone_first_appearance=jnp.zeros(2),
    )
    evolution_b = ClonalEvolution(
        relative_fitness=evolution_a.relative_fitness,
        clone_first_appearance=evolution_a.clone_first_appearance,
        clonal_fractions=jnp.ones((2, 7))
        * 0.9,  # arbitrary shape — irrelevant field, never read
        resolution=5,
        initial_condition=evolution_a.initial_condition,
    )
    assert np.isclose(
        float(model.binomial_objective(evolution_a)),
        float(model.binomial_objective(evolution_b)),
    )


def test_binomial_objective_with_all_founders_matches_classic_growth_model():
    """binomial_objective is now always the appearance-aware implementation — the old,
    appearance-independent version was deliberately discontinued. This verifies that
    setting every clone's clone_first_appearance to the earliest observed pseudotime (0)
    makes it reduce exactly to the classic growth-rate computation
    (predict_clonal_fraction_timepoints + _neg_log_likelihood, with no per-clone
    appearance-time distinctions at all) — i.e. nothing was lost by discontinuing it."""
    model = _model(pseudotimes=(0.0, 1.0, 2.0))
    pseudotimes = jnp.array([0.0, 1.0, 2.0])
    evolution = ClonalEvolution(
        relative_fitness=jnp.array([1.2]),
        initial_condition=jnp.array([0.5, 0.5]),
        clone_first_appearance=jnp.zeros(2),
    )

    expected_fractions = model.predict_clonal_fraction_timepoints(
        evolution, pseudotimes
    )
    expected = model._neg_log_likelihood(expected_fractions)
    actual = model.binomial_objective(evolution)

    assert np.isclose(float(actual), float(expected))


# ---------------------------------------------------------------------------
# independent_vaf_objective
# ---------------------------------------------------------------------------


def test_independent_vaf_objective_matches_hand_computation():
    model = _minimal_binomial_model()
    evolution = _independent_evolution([[0.4], [0.6]])
    result = model.independent_vaf_objective(evolution)

    vaf = 30.0 / 100.0  # alt = 0*0.4 + 50*0.6 = 30, total = 100*0.4 + 100*0.6 = 100
    eps = 1e-7
    vaf_scaled = vaf * (1 - 2 * eps) + eps
    expected = -scipy_binom.logpmf(30, 100, vaf_scaled)
    assert np.isclose(float(result), expected)


def _model_with_a_zero_depth_entry():
    """_minimal_binomial_model's data plus a second time point with zero depth (no
    observation)."""
    capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {"pseudotime_points": [0.0, 1.0], VARIANTS[0]: [100, 0]}
        ),
        variant_alleles=pl.DataFrame(
            {"pseudotime_points": [0.0, 1.0], VARIANTS[0]: [30, 0]}
        ),
    )
    return CappseqModel(capp_data=capp, structure=_minimal_binomial_model().structure)


def test_independent_vaf_objective_ignores_zero_depth_entries():
    """A zero-depth entry is no observation and contributes 0, whatever the expected
    VAF there (0.5 at t=1.0); it must not be scored as one reference read."""
    model = _model_with_a_zero_depth_entry()
    result = model.independent_vaf_objective(
        _independent_evolution([[0.4, 0.0], [0.6, 1.0]])
    )

    eps = 1e-7
    expected = -scipy_binom.logpmf(30, 100, 0.3 * (1 - 2 * eps) + eps)
    assert np.isclose(float(result), expected)


def test_objective_gradient_is_finite_with_zero_depth_entries():
    model = _model_with_a_zero_depth_entry()
    fractions = jnp.array([[0.4, 0.3], [0.6, 0.7]])

    def objective(clonal_fractions):
        return model.independent_vaf_objective(
            ClonalEvolution(clonal_fractions=clonal_fractions)
        )

    value, grad = jax.value_and_grad(objective)(fractions)
    assert np.isfinite(value)
    assert np.all(np.isfinite(grad))
    np.testing.assert_array_equal(grad[:, 1], [0.0, 0.0])


def test_variants_padded_by_reconcile_variants_leave_the_objectives_unchanged():
    """Regression for the reconciliation -> fit path: a single-cell-only variant is
    padded into the CAPP-seq data with zero coverage, and the structure built over
    the padded data gives clone 1 that variant. Both objectives must equal those
    without the padded variant."""
    capp = _capp_data()
    total = pl.DataFrame(
        {"cell_ids": ["a", "b"], VARIANTS[0]: [10, 10], "chr2:5:G/A": [10, 10]}
    )
    alt = pl.DataFrame(
        {"cell_ids": ["a", "b"], VARIANTS[0]: [0, 5], "chr2:5:G/A": [0, 5]}
    )
    single_cells = SingleCellData.from_matrices(
        total_alleles=total, variant_alleles=alt
    )
    padded_capp, _ = reconcile_variants(
        CappseqData(capp.data[:, [VARIANTS[0]]].copy()), single_cells
    )
    assert list(padded_capp.variant_names) == [VARIANTS[0], "chr2:5:G/A"]

    genotypes = {
        "clone_ids": ["c0", "c1"],
        "total_alleles": np.full((2, 2), 2),
        "relative_proportions": [0.5, 0.5],
    }
    padded = CappseqModel(
        capp_data=padded_capp,
        structure=ClonalStructure.from_genotypes(
            variants=padded_capp,
            variant_alleles=np.array([[0, 0], [1, 1]]),
            **genotypes,
        ),
    )
    unpadded_capp = CappseqData(capp.data[:, [VARIANTS[0]]].copy())
    unpadded = CappseqModel(
        capp_data=unpadded_capp,
        structure=ClonalStructure.from_genotypes(
            variants=unpadded_capp,
            variant_alleles=np.array([[0], [1]]),
            **{**genotypes, "total_alleles": np.full((2, 1), 2)},
        ),
    )

    independent = _independent_evolution([[0.7, 0.5, 0.3], [0.3, 0.5, 0.7]])
    assert np.isclose(
        float(padded.independent_vaf_objective(independent)),
        float(unpadded.independent_vaf_objective(independent)),
    )
    dependent = ClonalEvolution(
        relative_fitness=jnp.array([1.3]),
        initial_condition=jnp.array([0.8, 0.2]),
        clone_first_appearance=jnp.array([0.0, 0.0]),
    )
    assert np.isclose(
        float(padded.binomial_objective(dependent)),
        float(unpadded.binomial_objective(dependent)),
    )


def test_independent_vaf_objective_is_differentiable():
    model = _model()
    evolution = _independent_evolution([[0.5, 0.4, 0.3], [0.5, 0.6, 0.7]])

    def objective(clonal_fractions):
        candidate = ClonalEvolution(
            relative_fitness=evolution.relative_fitness,
            clone_first_appearance=evolution.clone_first_appearance,
            clonal_fractions=clonal_fractions,
            resolution=evolution.resolution,
            initial_condition=evolution.initial_condition,
        )
        return model.independent_vaf_objective(candidate)

    value, grad = jax.value_and_grad(objective)(evolution.clonal_fractions)
    assert np.isfinite(value)
    assert grad.shape == evolution.clonal_fractions.shape
    assert np.all(np.isfinite(grad))


def test_independent_vaf_objective_is_jit_compatible():
    model = _model()
    evolution = _independent_evolution([[0.5, 0.4, 0.3], [0.5, 0.6, 0.7]])

    def objective(clonal_fractions):
        candidate = ClonalEvolution(
            relative_fitness=evolution.relative_fitness,
            clone_first_appearance=evolution.clone_first_appearance,
            clonal_fractions=clonal_fractions,
            resolution=evolution.resolution,
            initial_condition=evolution.initial_condition,
        )
        return model.independent_vaf_objective(candidate)

    eager = objective(evolution.clonal_fractions)
    jitted = jax.jit(objective)(evolution.clonal_fractions)
    assert np.isclose(float(eager), float(jitted))


# ---------------------------------------------------------------------------
# fit() — all four mode / fix_initial_timepoint combinations
# ---------------------------------------------------------------------------


def _dependent_fit_fixture(
    *,
    true_relative_fitness,
    true_initial_condition,
    depth=300,
    pseudotimes=(0.0, 1.0, 2.0, 3.0, 4.0),
    seed=0,
):
    """A CappseqModel whose capp_data is simulated from known ground-truth dynamics —
    for testing that fit(mode="dependent") actually recovers those parameters, not
    just that the optimizer converges to *some* finite value."""
    n = len(pseudotimes)
    structure = ClonalStructure.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "clone_ids": ["c0", "c1"],
                "relative_proportions": list(true_initial_condition),
                VARIANTS[0]: [100, 100],
                VARIANTS[1]: [100, 100],
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "clone_ids": ["c0", "c1"],
                "relative_proportions": list(true_initial_condition),
                VARIANTS[0]: [0, 100],
                VARIANTS[1]: [0, 0],
            }
        ),
    )
    scaffold_capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(pseudotimes),
                VARIANTS[0]: [depth] * n,
                VARIANTS[1]: [depth] * n,
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(pseudotimes),
                VARIANTS[0]: [0] * n,
                VARIANTS[1]: [0] * n,
            }
        ),
    )
    scaffold_model = CappseqModel(capp_data=scaffold_capp, structure=structure)
    true_evolution = ClonalEvolution(
        relative_fitness=jnp.array(true_relative_fitness),
        clone_first_appearance=jnp.zeros(2, dtype=int),
        clonal_fractions=jnp.zeros((2, 1)),
        resolution=1,
        initial_condition=jnp.array(true_initial_condition),
    )
    true_fractions = scaffold_model.predict_clonal_fraction_timepoints(
        true_evolution, jnp.array(pseudotimes)
    )
    true_vafs = scaffold_model.compute_expected_cappseq_VAF(structure, true_fractions)

    rng = np.random.default_rng(seed)
    simulated_supporting = rng.binomial(depth, np.array(true_vafs[0])).tolist()

    capp = CappseqData.from_matrices(
        total_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(pseudotimes),
                VARIANTS[0]: [depth] * n,
                VARIANTS[1]: [depth] * n,
            }
        ),
        variant_alleles=pl.DataFrame(
            {
                "pseudotime_points": list(pseudotimes),
                VARIANTS[0]: simulated_supporting,
                VARIANTS[1]: [0] * n,
            }
        ),
    )
    return CappseqModel(capp_data=capp, structure=structure)


def test_fit_independent_free_all_timepoints():
    model = _model(pseudotimes=(0.0, 1.0, 2.0))
    evolution, result = model.fit(
        mode="independent", fix_initial_timepoint=False, n_restarts=2, random_seed=0
    )
    assert result.success
    assert evolution.clonal_fractions.shape == (
        2,
        3,
    )  # 2 clones, 3 time points, none fixed
    assert evolution.relative_fitness is None  # irrelevant to independent mode
    assert np.allclose(evolution.clonal_fractions.sum(axis=0), 1.0, atol=1e-4)


def test_fit_independent_fix_initial_timepoint():
    model = _model(pseudotimes=(0.0, 1.0, 2.0))
    evolution, result = model.fit(
        mode="independent", fix_initial_timepoint=True, n_restarts=2, random_seed=0
    )
    assert result.success
    assert evolution.clonal_fractions.shape == (
        2,
        3,
    )  # t=0 fixed but still present in the full matrix
    assert np.allclose(evolution.clonal_fractions.sum(axis=0), 1.0, atol=1e-4)


def test_fit_dependent_free_initial_condition_recovers_parameters():
    model = _dependent_fit_fixture(
        true_relative_fitness=[1.5], true_initial_condition=[0.7, 0.3]
    )
    evolution, result = model.fit(
        mode="dependent",
        clone_first_appearance=jnp.array([0.0, 0.0]),
        fix_initial_timepoint=False,
        n_restarts=8,
        random_seed=1,
    )
    assert result.success
    assert evolution.clonal_fractions is None  # irrelevant to dependent mode
    assert np.isclose(evolution.relative_fitness[0], 1.5, atol=0.1)
    assert np.allclose(evolution.initial_condition, [0.7, 0.3], atol=0.05)
    assert np.isclose(evolution.initial_condition.sum(), 1.0, atol=1e-4)


def test_fit_dependent_fix_initial_timepoint_recovers_relative_fitness():
    model = _dependent_fit_fixture(
        true_relative_fitness=[1.5], true_initial_condition=[0.7, 0.3]
    )
    evolution, result = model.fit(
        mode="dependent",
        clone_first_appearance=jnp.array([0.0, 0.0]),
        fix_initial_timepoint=True,
        n_restarts=8,
        random_seed=1,
    )
    assert result.success
    assert evolution.relative_fitness.shape == (1,)  # only relative_fitness is free
    assert np.isclose(evolution.relative_fitness[0], 1.5, atol=0.1)
    assert np.allclose(
        evolution.initial_condition, [0.7, 0.3]
    )  # fixed at structure's own value


def test_fit_rejects_unknown_mode():
    model = _model()
    with pytest.raises(ValueError, match="mode"):
        model.fit(mode="bogus")
