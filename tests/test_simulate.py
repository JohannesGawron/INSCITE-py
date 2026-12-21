"""Tests for `SingleCellSimulation.simulate_with_single_cells` (src/inscite_py/simulate.py):
single-cell and CAPP-seq data simulated from one random tree and one set of growth
dynamics, with the ground truth returned alongside.

Ground truth: a random tree with `n_clones` nodes (node v = clone v, the root is clone
0, healthy tissue, without SNVs) whose non-root node v carries exactly
`snvs_per_clone[v - 1]` SNVs; growth dynamics drawn like `SimulationData.simulate`
(fitness given, appearance times and initial fractions drawn), with no clone appearing
before its parent. CAPP-seq reads follow the growth model; single cells are drawn per
time point from the clone fractions there, and their reads from the SCATI site model
(`sc_likelihood.sample_site_alt`). A cell is a doublet with probability
`doublet_rate`: two cells of the same time point, with their copies pooled per site.

Statistical checks use a fixed seed and wide bounds (5 standard errors), so they are
deterministic.
"""

import math

import numpy as np
import pytest

from inscite_py import growth
from inscite_py.model import SingleCellModel
from inscite_py.sc_likelihood import ReadCountLikelihood, site_log_lik
from inscite_py.simulate import (
    SimulationData,
    SingleCellSimulation,
    _sample_initial_fractions,
)
from inscite_py.tree import Tree
from inscite_py.types import CappseqData, ClonalStructure, SingleCellData

SITE_PARAMS = {"error_rate": 0.02, "dropout_rate": 0.05}


def _simulate(seed=0, **changes) -> SingleCellSimulation:
    """4 clones with 2 SNVs each, 3 time points of 30 cells, 10% doublets."""
    kwargs = {
        "n_clones": 4,
        "snvs_per_clone": 2,
        "relative_fitness": np.array([1.2, 0.9, 1.5]),
        "n_pseudotime_points": 3,
        "cells_per_timepoint": [30, 30, 30],
        "doublet_rate": 0.1,
        **SITE_PARAMS,
        "sc_depth_n": 5.0,
        "sc_depth_p": 0.2,  # mean depth 20
        "cappseq_depth_n": 50.0,
        "cappseq_depth_p": 0.05,  # mean depth 950
        "rng": np.random.default_rng(seed),
        **changes,
    }
    return SingleCellSimulation.simulate_with_single_cells(**kwargs)


def _cell_times(sim: SingleCellSimulation) -> np.ndarray:
    return sim.scDNA_data.data.obs["pseudotime_points"].to_numpy()


def _appearance(sim: SingleCellSimulation) -> np.ndarray:
    return np.asarray(sim.clonal_evolution.clone_first_appearance)


# ---------------------------------------------------------------------------
# The result types: bulk-only `SimulationData`, and `SingleCellSimulation` with the
# single-cell data and its ground truth as required fields
# ---------------------------------------------------------------------------


def test_the_result_is_a_single_cell_simulation():
    sim = _simulate()
    assert isinstance(sim, SingleCellSimulation)
    assert isinstance(sim, SimulationData)


def test_a_single_cell_simulation_requires_its_single_cell_fields():
    sim = _simulate()
    with pytest.raises(TypeError):
        SingleCellSimulation(
            clonal_evolution=sim.clonal_evolution,
            structure=sim.structure,
            capp_data=sim.capp_data,
        )


def test_a_bulk_simulation_has_no_single_cell_fields():
    bulk = SimulationData.simulate(
        relative_fitness=np.array([1.2, 0.8]),
        n_variants=4,
        n_pseudotime_points=3,
        sequencing_depth_n=50.0,
        sequencing_depth_p=0.05,
        rng=np.random.default_rng(0),
    )
    assert type(bulk) is SimulationData
    for name in ("scDNA_data", "tree", "cell_ground_truth", "site_parameters"):
        assert not hasattr(bulk, name)


# ---------------------------------------------------------------------------
# The tree and the clonal structure
# ---------------------------------------------------------------------------


def test_the_tree_has_one_node_per_clone_and_the_requested_snvs():
    sim = _simulate(snvs_per_clone=[1, 2, 3])

    assert isinstance(sim.tree, Tree)
    assert sim.tree.n_nodes == 4
    counts = np.bincount(sim.tree.mutation_node, minlength=4)
    np.testing.assert_array_equal(counts, [0, 1, 2, 3])


def test_one_snv_count_applies_to_every_non_root_clone():
    sim = _simulate(n_clones=5, snvs_per_clone=2, relative_fitness=np.ones(4))

    np.testing.assert_array_equal(
        np.bincount(sim.tree.mutation_node, minlength=5), [0, 2, 2, 2, 2]
    )


def test_all_data_share_the_trees_variants_in_the_same_order():
    sim = _simulate()

    names = list(sim.tree.variant_names)
    assert len(names) == 6
    assert list(sim.scDNA_data.variant_names) == names
    assert list(sim.capp_data.variant_names) == names
    assert list(sim.structure.variant_names) == names


def test_the_structure_is_the_trees_genotypes():
    """Clone v is node v, with id "v" (as `TreeToStructure` and
    `assign_cells_by_max_posterior` name them); alt copies are the tree's genotypes
    out of 2."""
    sim = _simulate()

    assert isinstance(sim.structure, ClonalStructure)
    assert list(sim.structure.data.obs_names) == ["0", "1", "2", "3"]
    np.testing.assert_array_equal(
        sim.structure.data.layers["variant_alleles"], sim.tree.genotype_alt
    )
    assert (sim.structure.data.layers["total_alleles"] == 2).all()


# ---------------------------------------------------------------------------
# Dynamics and cells
# ---------------------------------------------------------------------------


def test_no_clone_appears_before_its_parent():
    for seed in range(20):
        sim = _simulate(seed=seed, n_clones=6, relative_fitness=np.ones(5))
        appearance = _appearance(sim)
        parent = sim.tree.parent
        assert all(appearance[v] >= appearance[parent[v]] for v in range(1, 6))


@pytest.mark.parametrize("min_founding_clones", [1, 2, 3, 5])
def test_at_least_min_founding_clones_found_besides_the_root(min_founding_clones):
    """The parent rule never removes a founder: at least `min_founding_clones`
    non-root clones appear at the first time point, in every seed."""
    for seed in range(20):
        sim = _simulate(
            seed=seed,
            n_clones=6,
            relative_fitness=np.ones(5),
            n_pseudotime_points=4,
            cells_per_timepoint=[5, 5, 5, 5],
            min_founding_clones=min_founding_clones,
        )
        assert (_appearance(sim)[1:] == 0.0).sum() >= min_founding_clones


def test_the_reference_clone_takes_all_initial_mass_when_it_founds_alone():
    """Regression: with no other founding clone, the Dirichlet over founders got a
    zero concentration for clone 0 and returned 0, so no clone had any initial mass
    (and the growth model would predict NaN fractions). Clone 0 now gets fraction 1
    (shared by `simulate` and `simulate_with_single_cells`)."""
    initial = _sample_initial_fractions(
        4,
        np.array([0, 1, 2, 1]),
        expected_initial_fraction_clone_0=0.8,
        dirichlet_concentration_scale=2.0,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(np.asarray(initial), [1.0, 0.0, 0.0, 0.0])


def test_cells_come_in_the_requested_numbers_per_time_point():
    sim = _simulate(cells_per_timepoint=[10, 0, 25])

    assert isinstance(sim.scDNA_data, SingleCellData)
    times = _cell_times(sim)
    assert sim.scDNA_data.n_cells == 35
    assert [int((times == t).sum()) for t in (0.0, 1.0, 2.0)] == [10, 0, 25]
    np.testing.assert_array_equal(
        np.asarray(sim.capp_data.data.obs["pseudotime_points"]), [0.0, 1.0, 2.0]
    )


def test_the_ground_truth_lists_every_cell():
    sim = _simulate()
    truth = sim.cell_ground_truth

    assert list(truth.index) == list(sim.scDNA_data.data.obs_names)
    assert set(truth.columns) == {
        "clone_id",
        "second_clone_id",
        "doublet",
        "pseudotime_points",
    }
    np.testing.assert_array_equal(truth["pseudotime_points"], _cell_times(sim))
    assert set(truth["clone_id"]) <= {"0", "1", "2", "3"}
    assert truth.loc[~truth["doublet"], "second_clone_id"].isna().all()
    assert truth.loc[truth["doublet"], "second_clone_id"].notna().all()


def test_no_cell_belongs_to_a_clone_before_it_appears():
    sim = _simulate(seed=3, cells_per_timepoint=[200, 200, 200], doublet_rate=0.3)
    appearance = _appearance(sim)
    truth = sim.cell_ground_truth

    for column in ("clone_id", "second_clone_id"):
        attached = truth[column].dropna()
        clones = attached.astype(int).to_numpy()
        times = truth.loc[attached.index, "pseudotime_points"].to_numpy()
        assert np.all(appearance[clones] <= times)


def test_cells_are_attached_with_the_clone_fractions_of_their_time_point():
    n = 3000
    sim = _simulate(seed=4, cells_per_timepoint=[n, n, n], doublet_rate=0.0)
    fractions = np.asarray(
        growth.predict_clonal_fractions_with_appearing_subclones(
            sim.clonal_evolution, np.array([0.0, 1.0, 2.0])
        )
    )
    truth = sim.cell_ground_truth

    for t in range(3):
        clones = truth.loc[truth["pseudotime_points"] == t, "clone_id"].astype(int)
        observed = np.bincount(clones, minlength=4) / n
        tolerance = 5 * np.sqrt(fractions[:, t] * (1 - fractions[:, t]) / n) + 1e-3
        np.testing.assert_array_less(np.abs(observed - fractions[:, t]), tolerance)


def test_doublets_occur_at_the_doublet_rate():
    n = 3000
    sim = _simulate(seed=5, cells_per_timepoint=[n, 0, 0], doublet_rate=0.3)
    share = sim.cell_ground_truth["doublet"].mean()
    assert abs(share - 0.3) < 5 * math.sqrt(0.3 * 0.7 / n)


def test_no_doublets_at_rate_zero():
    sim = _simulate(doublet_rate=0.0)
    assert not sim.cell_ground_truth["doublet"].any()


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def _expected_alt_share(c_ref: int, c_alt: int, params: dict) -> float:
    """The model's expected alt fraction of a site in state (c_ref, c_alt):
    P(1 alt read | 1 read)."""
    return math.exp(
        site_log_lik(np.array([1]), np.array([1]), c_ref, c_alt, **params)[0]
    )


def test_alt_reads_match_the_states_of_singlets_and_pooled_doublets():
    """Per cell and site the state is the attached node's genotype (alt of 2
    copies), for a doublet the sum of both cells' copies. Summed over all singlet
    (and, separately, doublet) entries, the alt reads match the model's expected
    alt fraction of each entry's state times its depth, within 3%."""
    sim = _simulate(seed=6, cells_per_timepoint=[1500, 1500, 0], doublet_rate=0.5)
    truth = sim.cell_ground_truth
    params = sim.site_parameters
    site = {
        k: params[k]
        for k in ("error_rate", "concentration", "dropout_rate", "background_rate")
    }
    genotype = sim.tree.genotype_alt
    alt = np.asarray(sim.scDNA_data.data.layers["variant_alleles"])
    depth = np.asarray(sim.scDNA_data.data.layers["total_alleles"])

    first = genotype[truth["clone_id"].astype(int).to_numpy()]
    second_ids = truth["second_clone_id"].fillna(-1).astype(int).to_numpy()
    doublet = truth["doublet"].to_numpy()
    c_alt = first + np.where(doublet[:, None], genotype[second_ids], 0)
    c_ref = np.where(doublet[:, None], 4, 2) - c_alt

    share = np.vectorize(lambda r, a: _expected_alt_share(int(r), int(a), site))(
        c_ref, c_alt
    )
    for rows in (~doublet, doublet):
        expected = (depth[rows] * share[rows]).sum()
        assert abs(alt[rows].sum() / expected - 1) < 0.03


def test_site_parameters_are_returned_with_their_defaults():
    sim = _simulate()
    assert sim.site_parameters == {
        "error_rate": 0.02,
        "dropout_rate": 0.05,
        "concentration": 4.0,
        "background_rate": 0.04,
        "doublet_rate": 0.1,
    }


def test_the_single_cell_data_score_under_read_count_likelihood():
    sim = _simulate()
    site = {
        k: sim.site_parameters[k]
        for k in ("error_rate", "concentration", "dropout_rate", "background_rate")
    }
    likelihood = ReadCountLikelihood(
        sim.scDNA_data, variant_names=sim.tree.variant_names, **site
    )
    assert np.isfinite(likelihood.log_lik(sim.tree))


def test_the_same_seed_gives_the_same_data():
    first, second = _simulate(seed=7), _simulate(seed=7)

    for a, b in [
        (first.scDNA_data, second.scDNA_data),
        (first.capp_data, second.capp_data),
    ]:
        for layer in ("total_alleles", "variant_alleles"):
            np.testing.assert_array_equal(a.data.layers[layer], b.data.layers[layer])
    assert first.tree.as_key() == second.tree.as_key()
    assert first.cell_ground_truth.equals(second.cell_ground_truth)


def test_capp_data_is_valid_cappseq_data():
    sim = _simulate()
    assert isinstance(sim.capp_data, CappseqData)
    assert sim.capp_data.n_cells == 3


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change, match",
    [
        ({"snvs_per_clone": [1, 2]}, "snvs_per_clone"),
        ({"snvs_per_clone": 0}, "snvs_per_clone"),
        ({"snvs_per_clone": [1, 0, 2]}, "snvs_per_clone"),
        ({"cells_per_timepoint": [30, 30]}, "cells_per_timepoint"),
        ({"cells_per_timepoint": [30, -1, 30]}, "cells_per_timepoint"),
        ({"cells_per_timepoint": [0, 0, 0]}, "cells_per_timepoint"),
        ({"n_pseudotime_points": 0, "cells_per_timepoint": []}, "n_pseudotime_points"),
        ({"relative_fitness": np.ones(2)}, "relative_fitness"),
        ({"n_clones": 1, "relative_fitness": np.ones(0)}, "n_clones"),
        ({"doublet_rate": -0.1}, "doublet_rate"),
        ({"doublet_rate": 1.0}, "doublet_rate"),
        ({"error_rate": 0.0}, "error_rate"),
    ],
)
def test_rejects_invalid_input(change, match):
    with pytest.raises(ValueError, match=match):
        _simulate(**change)


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


def test_mcmc_recovers_the_true_genotypes_from_simulated_cells():
    """4 clones with 2 SNVs each, 200 cells at depth ~20, no doublets, all clones
    founding with similar fractions: starting from a random 4-node tree over the same
    variants, the best tree found has the true set of node genotypes (node labels
    may differ)."""
    sim = _simulate(
        seed=8,
        relative_fitness=np.ones(3),
        n_pseudotime_points=1,
        cells_per_timepoint=[200],
        doublet_rate=0.0,
        new_subclones=False,
        expected_initial_fraction_clone_0=0.25,
        dirichlet_concentration_scale=50.0,
    )
    site = {
        k: sim.site_parameters[k]
        for k in ("error_rate", "concentration", "dropout_rate", "background_rate")
    }
    names = sim.tree.variant_names
    model = SingleCellModel(
        sim.scDNA_data,
        ReadCountLikelihood(sim.scDNA_data, variant_names=names, **site),
    )
    rng = np.random.default_rng(9)

    result = model.search_tree(
        Tree.random(names, rng=rng, n_nodes=4), n_iterations=3000, rng=rng
    )

    def genotypes(tree):
        return {tuple(row) for row in tree.genotype_alt.tolist()}

    assert genotypes(result.best_tree) == genotypes(sim.tree)
