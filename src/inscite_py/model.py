"""CappseqModel pairs a fixed CappseqData + ClonalStructure and evaluates/fits
ClonalEvolution candidates against them (`binomial_objective`, `independent_vaf_objective`,
`fit`). SingleCellModel pairs fixed SingleCellData with a single-cell likelihood and
scores, assigns cells to, and searches trees (a thin facade over `sc_likelihood.py`
and `tree_search.py`).

`_optimize_parameters` (multi-restart SLSQP) is ported unmodified from the now-retired
`inscite_py.model_legacy.plot_fish`. The pure growth/VAF math (`predict_clonal_fractions`,
`predict_clonal_fraction_timepoints`, `predict_clonal_fractions_with_appearing_subclones`,
`compute_expected_cappseq_VAF`) lives in `growth.py` — `CappseqModel` re-exposes it under
these same names as thin `staticmethod` aliases, so existing call sites are unaffected;
`simulate.py` (the generative counterpart) calls `growth.py` directly instead, without
depending on any of `CappseqModel`'s fit-only machinery.

Plotting a fit lives elsewhere — `ClonalEvolution.plot_fish` (in `types.py`) plots
any `ClonalEvolution`, whether it came from `fit()` here or from `SimulationData.simulate()`.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize

from inscite_py import growth
from inscite_py.sc_likelihood import (
    PresentAtTimeZeroAttachment,
    ReadCountLikelihood,
    SingleCellLikelihood,
    UniformAttachment,
)
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet
from inscite_py.tree_search import (
    CappseqTreeScore,
    CombinedScore,
    DependentCappseqTreeScore,
    MutationTreeMCMC,
    SingleCellTreeScore,
    TreePrior,
    TreeScore,
    TreeSearchResult,
    TreeSizePrior,
    UniformTreePrior,
)
from inscite_py.tree_structure import clone_first_appearance as clone_dates_of
from inscite_py.tree_structure import variant_first_appearance
from inscite_py.types import (
    _LAYER_TOTAL_ALLELES,
    _LAYER_VARIANT_ALLELES,
    _OBS_PSEUDOTIME_COL,
    _OBS_RELATIVE_PROPORTION_COL,
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    PurityHyperparameters,
    SingleCellData,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SingleCellModel:
    """Single-cell inference on a tree: the package's entry point, a thin facade.

    Pairs fixed single-cell data with a single-cell likelihood built from it
    (the counterpart of ``CappseqModel``). The likelihood lives in
    ``sc_likelihood.py`` and the tree search in ``tree_search.py``.

    Attributes:
        single_cell_data: the cells' read counts.
        likelihood: a ``SingleCellLikelihood`` over the same cells, e.g. a
            ``ReadCountLikelihood``.

    Raises:
        TypeError: if ``likelihood`` isn't a ``SingleCellLikelihood``.
        ValueError: if the likelihood is about other cells than the data.
    """

    single_cell_data: SingleCellData
    likelihood: SingleCellLikelihood

    def __post_init__(self) -> None:
        """Check that the likelihood fits the data."""
        if not isinstance(self.likelihood, SingleCellLikelihood):
            raise TypeError(
                f"likelihood must be a SingleCellLikelihood, got {type(self.likelihood).__name__}."
            )
        if list(self.likelihood.cell_ids) != list(self.single_cell_data.cell_ids):
            raise ValueError(
                "The likelihood's cells differ from single_cell_data's cells."
            )

    def log_lik(self, tree: Tree) -> float:
        """Total log-likelihood of the data given ``tree``."""
        return self.likelihood.log_lik(tree)

    def cell_log_lik(self, tree: Tree) -> np.ndarray:
        """``(n_cells,)`` log-likelihood of each cell given ``tree``."""
        return self.likelihood.cell_log_lik(tree)

    def assign_cells_by_max_posterior(
        self, tree: Tree, *, min_posterior: float = 0.2
    ) -> pd.Series:
        """Each cell's most probable node of ``tree``, or unassigned if that node's
        attachment posterior is below ``min_posterior``.

        Cells without informative reads have a flat posterior (``1/n_nodes`` per
        node); leaving weakly supported cells unassigned keeps them from being
        put on the first node (the root) by default.

        Args:
            tree: the tree to assign cells to.
            min_posterior: smallest posterior probability, in [0, 1], at which a
                cell is assigned to its most probable node.

        Returns:
            Node index (as a string) per cell id, missing (``None``) for unassigned
            cells; ready for ``SingleCellData.set_cell_assignment``.

        Raises:
            ValueError: if ``min_posterior`` is not in [0, 1].
        """
        if not 0.0 <= min_posterior <= 1.0:
            raise ValueError(f"min_posterior must be in [0, 1], got {min_posterior}.")
        posterior = self.likelihood.attachment_posterior(tree)
        nodes = posterior.argmax(axis=1)
        support = posterior[np.arange(len(nodes)), nodes]
        return pd.Series(
            [
                str(node) if p >= min_posterior else None
                for node, p in zip(nodes.tolist(), support.tolist(), strict=True)
            ],
            index=pd.Index(self.likelihood.cell_ids, name="cell_ids"),
            dtype=object,
        )

    def search_tree(
        self,
        initial_tree: Tree,
        *,
        n_iterations: int,
        rng: np.random.Generator,
        moves: MoveSet | None = None,
        prior: TreePrior | None = None,
        thin: int = 1,
        temperature: float = 1.0,
        capp_data: CappseqData | None = None,
        cappseq_weight: float | None = None,
        max_subclones: int | None = None,
        cappseq_score: str | None = None,
    ) -> TreeSearchResult:
        """Run ``MutationTreeMCMC`` on this model's single-cell score, or, with
        ``capp_data``, on the joint single-cell + CAPP-seq score.

        The joint score of a tree is its single-cell log-likelihood plus
        ``cappseq_weight`` times its CAPP-seq score, evaluated for every proposed
        tree. ``cappseq_score`` chooses that score:

        - ``"independent"`` (default): ``CappseqTreeScore``, the CAPP-seq binomial
          log-likelihood maximised over free clone fractions per time point, with
          no growth model (the model of ``CappseqModel.fit(mode="independent")``). Fit the growth dynamics afterwards on the chosen tree,
          e.g. with ``CappseqModel(...).fit(mode="dependent")``.
        - ``"dependent"``: ``DependentCappseqTreeScore``, the dependent growth-model
          fit on every tree, with the clones dated from the tree and this model's
          single-cell data (default settings: no detection thresholds, 1 restart,
          seed 0). Much slower per tree; build the score yourself and run
          ``MutationTreeMCMC`` for other settings.

        The CAPP-seq score is built over the start tree's variants (the tree's
        variant set is the master; CAPP-seq data it lacks are ignored, tree variants
        missing from it contribute nothing, with a warning).

        With ``capp_data`` the single-cell term only lets clones present at the
        single-cell time point hold cells (``PresentAtTimeZeroAttachment`` instead
        of the uniform attachment prior): the variants are dated once
        (`variant_first_appearance`: 0 if covered in the single cells, else the
        first CAPP-seq detection), and each tree's nodes by their earliest own
        variant. Every tree variant must therefore be covered in the single cells
        or detected by CAPP-seq. ``self.likelihood`` itself is not changed.

        By default the number of nodes stays that of ``initial_tree``. With
        ``max_subclones`` it varies: the split and merge moves are added
        (``MoveSet.default(split_merge=True)``) and the prior is
        ``TreeSizePrior(max_subclones)``, uniform over 1..max_subclones subclones.
        Read the number of subclones from the samples (the share of samples per
        size), not from ``best_tree``: single trees of larger sizes carry less
        prior mass each, so the best single tree is biased towards smaller trees.
        For other move weights or another prior on the size, pass ``moves`` and a
        ``TreeSizePrior`` yourself instead. Moves that change the number of nodes
        with the uniform tree prior give a warning: larger trees would be
        favoured simply because there are more of them.

        Args:
            initial_tree: the chain's start.
            n_iterations: number of proposals.
            rng: random generator.
            moves: defaults to ``MoveSet.default()``.
            prior: defaults to ``UniformTreePrior()``.
            thin: record every ``thin``-th iteration.
            temperature: divides the score.
            capp_data: optional CAPP-seq data to score trees on as well.
            cappseq_weight: weight of the CAPP-seq term (default 1); only with
                ``capp_data``.
            max_subclones: let the number of nodes vary, up to this many
                subclones (see above); not together with ``moves`` or ``prior``.
            cappseq_score: ``"independent"`` or ``"dependent"`` (see above); only
                with ``capp_data``. None means ``"independent"``.

        Raises:
            ValueError: if ``cappseq_weight`` or ``cappseq_score`` is given without
                ``capp_data``; if, with ``capp_data``, the likelihood isn't a
                ``ReadCountLikelihood`` with the uniform attachment prior, or (when
                the search starts) a tree variant is in neither data set; if ``cappseq_weight`` is negative or not finite; if
                ``cappseq_score`` is neither ``"independent"`` nor ``"dependent"``; if
                ``max_subclones`` is given together with ``moves`` or ``prior``, or
                is below 1; if the prior rules out ``initial_tree`` (e.g. more
                subclones than ``max_subclones``).
        """
        if max_subclones is not None:
            if moves is not None or prior is not None:
                raise ValueError(
                    "max_subclones sets the moves and the prior; pass either "
                    "max_subclones, or moves and prior yourself."
                )
            prior = TreeSizePrior(max_subclones)
            moves = MoveSet.default(split_merge=True)
        moves = MoveSet.default() if moves is None else moves
        prior = UniformTreePrior() if prior is None else prior
        if isinstance(prior, UniformTreePrior) and any(
            move.name in _SIZE_CHANGING_MOVES for move in moves.moves
        ):
            logger.warning(
                "The moves change the number of nodes, but the prior is uniform over "
                "trees: larger trees will be favoured simply because there are more "
                "of them. Use a TreeSizePrior (or max_subclones)."
            )
        if cappseq_score not in (None, "independent", "dependent"):
            raise ValueError(
                "cappseq_score must be 'independent' or 'dependent', got "
                f"{cappseq_score!r}."
            )
        score: SingleCellTreeScore | CombinedScore
        if capp_data is None:
            if cappseq_weight is not None:
                raise ValueError("cappseq_weight is only used with capp_data.")
            if cappseq_score is not None:
                raise ValueError("cappseq_score is only used with capp_data.")
            score = SingleCellTreeScore(self.likelihood)
        else:
            score = SingleCellTreeScore(
                self._present_at_time_zero_likelihood(
                    capp_data, initial_tree.variant_names
                )
            )
            weight = 1.0 if cappseq_weight is None else float(cappseq_weight)
            if not (math.isfinite(weight) and weight >= 0):
                raise ValueError(
                    f"cappseq_weight must be finite and non-negative, got {weight}."
                )
            if weight > 0:
                if (
                    capp_data.data.uns["reference_genome"]
                    != self.single_cell_data.data.uns["reference_genome"]
                ):
                    raise ValueError(
                        "capp_data and single_cell_data must use the same reference_genome."
                    )
                cappseq: TreeScore
                if cappseq_score == "dependent":
                    cappseq = DependentCappseqTreeScore(
                        capp_data, self.single_cell_data, initial_tree.variant_names
                    )
                else:
                    cappseq = CappseqTreeScore(capp_data, initial_tree.variant_names)
                score = CombinedScore(terms=[score, cappseq], weights=[1.0, weight])
        mcmc = MutationTreeMCMC(
            score=score,
            moves=moves,
            n_iterations=n_iterations,
            prior=prior,
            thin=thin,
            temperature=temperature,
        )
        return mcmc.run(initial_tree, rng=rng)

    def _present_at_time_zero_likelihood(
        self, capp_data: CappseqData, variant_names: tuple[str, ...]
    ) -> ReadCountLikelihood:
        """This model's likelihood with ``PresentAtTimeZeroAttachment`` over
        ``variant_names``, dated from ``capp_data`` and the single cells."""
        likelihood = self.likelihood
        if not (
            isinstance(likelihood, ReadCountLikelihood)
            and type(likelihood.attachment_prior) is UniformAttachment
        ):
            raise ValueError(
                "With capp_data the search sets the attachment prior itself "
                "(PresentAtTimeZeroAttachment); build the ReadCountLikelihood with "
                "the default attachment_prior."
            )
        dates = variant_first_appearance(
            capp_data, self.single_cell_data, variant_names
        )
        return likelihood.with_attachment_prior(
            PresentAtTimeZeroAttachment(
                variant_names=variant_names, variant_dates=dates
            )
        )


# Starting value of each appearing clone's fraction at its appearance time.
_INITIAL_APPEARANCE_FRACTION_GUESS = 0.05


def _entering_fractions_constraint(indices: np.ndarray) -> dict:
    """scipy inequality-constraint dict: the appearance fractions at ``indices``
    (clones appearing at the same time) sum to less than 1."""
    index = jnp.asarray(indices)

    def constraint_fun(params):
        """Room left for the clones already present (must stay positive)."""
        return 1.0 - 1e-6 - jnp.sum(params[index])

    def constraint_jac(params):
        """-1 on ``indices``, 0 elsewhere."""
        return jnp.zeros_like(params).at[index].set(-1.0)

    return {"type": "ineq", "fun": constraint_fun, "jac": constraint_jac}


# Moves that change the number of nodes (by name, so custom moves can opt in).
_SIZE_CHANGING_MOVES = frozenset({"split_node", "merge_nodes"})


def _optimize_parameters(
    binomial_objective: Callable,
    initial_guess: np.ndarray,
    bounds: list,
    constraints: list | None = None,
    n_restarts: int = 10,
    random_seed: int | None = None,
    scale: float = 1.0,
) -> OptimizeResult:
    """
    Optimize parameters for the ctDNA model using multiple random restarts.

    SLSQP isn't scale-invariant: on a negative log-likelihood of many reads (large
    values and gradients) it can stop after its first step ("Positive directional
    derivative for linesearch"). It therefore minimises the objective divided by
    ``scale``; the optimum doesn't move, and the returned ``fun``/``jac`` are
    multiplied back, so they belong to the unscaled objective.

    Args:
        binomial_objective (callable): The objective function to minimize, returning
            ``(value, gradient)``.
        initial_guess (np.ndarray): Initial guess for the optimizer.
        bounds (list): Bounds for the optimizer.
        constraints (list, optional): Constraints for the optimizer. Defaults to None.
        n_restarts (int, optional): Number of random restarts. Defaults to 10.
        random_seed (int, optional): Random seed for reproducibility. Defaults to 42.
        scale (float, optional): Positive divisor of the objective for the
            optimizer; the fit modes pass the number of observations (variants x
            time points). Defaults to 1.

    Returns:
        scipy.optimize.OptimizeResult: The best optimization result found.
    """
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be at least 1, got {n_restarts}.")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be positive and finite, got {scale}.")

    def scaled_objective(params):
        """The objective and its gradient, divided by ``scale``."""
        value, gradient = binomial_objective(params)
        return value / scale, gradient / scale

    if random_seed is not None:
        np.random.seed(random_seed)
    results = []
    for _ in range(n_restarts):
        initial_guess_perturbed = initial_guess * (
            1 + 0.1 * np.random.randn(len(initial_guess))
        )
        results.append(
            minimize(
                scaled_objective,
                initial_guess_perturbed,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                jac=True,
                options={"ftol": 1e-9, "maxiter": 1000},
            )
        )

    for result in results:
        result.fun = result.fun * scale
        result.jac = result.jac * scale
    # min() keeps the first of tied results, same as a strict `<` running best.
    return min(results, key=lambda result: result.fun)


@dataclass(frozen=True)
class CappseqModel:
    """CAPP-seq clonal-dynamics log-likelihood for a fixed `capp_data` + `structure` pair.

    Attributes:
        capp_data: Observed longitudinal CAPP-seq reads.
        structure: The (fixed) clonal genotype to evaluate dynamics against.
        single_cell_data: Optional single-cell data, sampled at time 0. With it, every
            variant (CAPP-seq or single-cell) is dated once, at construction
            (`tree_structure.variant_first_appearance`), so `fit(mode="dependent",
            tree=...)` only has to group the dates by node; that keeps a fit per tree
            cheap enough for an MCMC.
        min_vaf: CAPP-seq detection threshold for that dating (see
            `CappseqData.masked_vaf`).
        min_reads: Likewise, the minimum number of supporting reads.

    `capp_data` and `structure` must already share the exact same variants, in the exact
    same order — checked at construction. Reconciling two independently-produced variant
    sets is out of scope for this class; this class assumes that's already been done.

    Deliberately stateless with respect to model parameters: a `ClonalEvolution` (the thing
    an optimizer/MH sampler searches over) is never stored on `self` — it's passed as an
    argument to `binomial_objective`/`predict_clonal_fractions` each time, so evaluating a
    new candidate never requires rebuilding this instance. `binomial_objective` is verified
    differentiable (`jax.grad`/`value_and_grad`) and `jax.jit`-compatible.
    """

    capp_data: CappseqData
    structure: ClonalStructure
    single_cell_data: SingleCellData | None = None
    min_vaf: float = 0.0
    min_reads: int = 0
    _variant_dates: dict[str, float] | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _dates_by_variant_set: dict[tuple[str, ...], np.ndarray] = field(
        init=False, default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate that `capp_data` and `structure` share the exact same variants, in
        the exact same order, and, given `single_cell_data`, date every variant.

        Raises:
            ValueError: if the two variant lists differ, whether in membership or
                order; or, given `single_cell_data`, if 0 is not a CAPP-seq time point.
        """
        capp_variants = list(self.capp_data.variant_names)
        structure_variants = list(self.structure.variant_names)
        if capp_variants != structure_variants:
            raise ValueError(
                "capp_data and structure must share the exact same variants, in the exact "
                "same order — got "
                f"{len(capp_variants)} vs. {len(structure_variants)} variants, "
                f"{'same set, different order' if set(capp_variants) == set(structure_variants) else 'different sets'}."
            )
        if self.single_cell_data is not None:
            in_capp = set(capp_variants)
            names = capp_variants + [
                name
                for name in self.single_cell_data.variant_names
                if name not in in_capp
            ]
            dates = variant_first_appearance(
                self.capp_data,
                self.single_cell_data,
                names,
                min_vaf=self.min_vaf,
                min_reads=self.min_reads,
            )
            object.__setattr__(
                self, "_variant_dates", dict(zip(names, dates.tolist(), strict=True))
            )

    def check_compatible_independent(self, evolution: ClonalEvolution) -> None:
        """Validate `evolution` for `independent_vaf_objective`, which needs
        `clonal_fractions` (used directly, no growth-rate model) — a different contract
        than `check_compatible`'s (which needs `relative_fitness`/`initial_condition`
        instead). A `ClonalEvolution` valid for one is not necessarily valid for the other.

        Raises:
            ValueError: if `clonal_fractions` is `None`, has the wrong shape, or
                `pseudotime_points` (if set) doesn't match `capp_data`'s observed
                pseudotimes.
        """
        if evolution.clonal_fractions is None:
            raise ValueError(
                "evolution.clonal_fractions is required for independent_vaf_objective."
            )
        n_clones = self.structure.n_clones
        if evolution.clonal_fractions.shape[0] != n_clones:
            raise ValueError(
                f"evolution.clonal_fractions has {evolution.clonal_fractions.shape[0]} clone(s), "
                f"structure has {n_clones}."
            )
        n_timepoints = len(self.capp_data.data.obs[_OBS_PSEUDOTIME_COL])
        if evolution.clonal_fractions.shape[1] != n_timepoints:
            raise ValueError(
                f"evolution.clonal_fractions has {evolution.clonal_fractions.shape[1]} time step(s), "
                f"capp_data has {n_timepoints} observed time point(s)."
            )
        observed_pseudotimes = np.asarray(
            self.capp_data.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        )
        if evolution.pseudotime_points is not None and not np.array_equal(
            np.asarray(evolution.pseudotime_points), observed_pseudotimes
        ):
            raise ValueError(
                "evolution.pseudotime_points does not match capp_data's observed pseudotimes."
            )

    def check_compatible(self, evolution: ClonalEvolution) -> None:
        """Validate `evolution` for `binomial_objective`, which needs `relative_fitness`,
        `initial_condition`, and `clone_first_appearance` — a growth-rate model
        restricted per-segment to whichever clones have already appeared (see
        `growth.predict_clonal_fractions_with_appearing_subclones`). `evolution.clonal_fractions`/
        `resolution` are irrelevant to it and aren't checked here.

        Raises:
            ValueError: if `relative_fitness`/`initial_condition`/`clone_first_appearance`
                is `None`, has the wrong shape for `structure.n_clones`,
                `clone_first_appearance` contains a value not among `capp_data`'s
                observed pseudotimes, or `pseudotime_points` (if set) doesn't match
                `capp_data`'s observed pseudotimes.
        """
        n_clones = self.structure.n_clones
        if evolution.relative_fitness is None:
            raise ValueError(
                "evolution.relative_fitness is required for appearing_binomial_objective."
            )
        if evolution.initial_condition is None:
            raise ValueError(
                "evolution.initial_condition is required for appearing_binomial_objective."
            )
        if evolution.clone_first_appearance is None:
            raise ValueError(
                "evolution.clone_first_appearance is required for appearing_binomial_objective."
            )
        if evolution.relative_fitness.shape[0] != n_clones - 1:
            raise ValueError(
                f"evolution.relative_fitness has {evolution.relative_fitness.shape[0]} value(s), "
                f"expected {n_clones - 1} (structure has {n_clones} clones)."
            )
        if evolution.initial_condition.shape[0] != n_clones:
            raise ValueError(
                f"evolution.initial_condition has {evolution.initial_condition.shape[0]} value(s), "
                f"expected {n_clones} (structure has {n_clones} clones)."
            )
        if evolution.clone_first_appearance.shape[0] != n_clones:
            raise ValueError(
                f"evolution.clone_first_appearance has {evolution.clone_first_appearance.shape[0]} "
                f"value(s), expected {n_clones} (structure has {n_clones} clones)."
            )
        observed_pseudotimes_arr = np.asarray(
            self.capp_data.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        )
        observed_pseudotimes = set(observed_pseudotimes_arr.tolist())
        unknown = (
            set(np.asarray(evolution.clone_first_appearance).tolist())
            - observed_pseudotimes
        )
        if unknown:
            raise ValueError(
                f"evolution.clone_first_appearance has value(s) not among capp_data's "
                f"observed pseudotimes: {sorted(unknown)}."
            )
        if evolution.pseudotime_points is not None and not np.array_equal(
            np.asarray(evolution.pseudotime_points), observed_pseudotimes_arr
        ):
            raise ValueError(
                "evolution.pseudotime_points does not match capp_data's observed pseudotimes."
            )
        if (
            evolution.purity is not None
            and jnp.shape(evolution.purity)[0] != observed_pseudotimes_arr.shape[0]
        ):
            raise ValueError(
                f"evolution.purity has {jnp.shape(evolution.purity)[0]} value(s), "
                f"capp_data has {observed_pseudotimes_arr.shape[0]} time point(s)."
            )

    # -- Public API: same two objective modes plot_fish.setup_ctDNA_model offers. --

    def _neg_log_likelihood(self, clonal_fractions: jnp.ndarray) -> jax.Array:
        """Negative log-binomial likelihood of `capp_data`'s observed reads, given
        `clonal_fractions`; entries with zero depth contribute 0. Shared by `binomial_objective`/`independent_vaf_objective` —
        they differ only in how `clonal_fractions` (n_clones, n_timepoints) is derived,
        not in how it's scored against the observed reads.
        """
        cappseq_variant_alleles = np.asarray(
            self.capp_data.data.layers[_LAYER_VARIANT_ALLELES]
        ).T
        cappseq_total_alleles = np.asarray(
            self.capp_data.data.layers[_LAYER_TOTAL_ALLELES]
        ).T

        vafs = self.compute_expected_cappseq_VAF(self.structure, clonal_fractions)

        # Linear scaling to avoid log(0) or log(1) issues while preserving gradients
        eps = 1e-7
        vafs = vafs * (1 - 2 * eps) + eps

        # Zero depth is no observation: log_binom scores it as exactly 0 (no clamp to
        # depth 1, which would count it as one reference read).
        depths_int = cappseq_total_alleles.astype(jnp.int32)
        supporting_reads_int = cappseq_variant_alleles.astype(jnp.int32)
        log_binomial_probs = self.log_binomial_model(
            supporting_reads_int, depths_int, vafs
        )

        # Return negative log-likelihood for minimization
        return -jnp.sum(log_binomial_probs)

    def binomial_objective(self, clonal_evolution: ClonalEvolution) -> jax.Array:
        """Negative log-binomial likelihood of `capp_data`'s observed reads under
        `clonal_evolution`, honoring per-clone appearance times
        (`clonal_evolution.clone_first_appearance`) — clones contribute exactly 0 before
        they first appear, then grow under the same exponential-growth model as
        `predict_clonal_fraction_timepoints`, restricted to the active clone subset per
        segment (see `growth.predict_clonal_fractions_with_appearing_subclones`).

        Args:
            clonal_evolution: Candidate parameters — `relative_fitness`, `initial_condition`
                (only founding clones' entries used), and (fixed, not fit)
                `clone_first_appearance`. With `purity`, clone 0 has ``1 - purity``
                and the tumour clones share ``purity``
                (`growth.clonal_fractions_with_purity`).

        Returns:
            Negative log-likelihood (scalar) — lower is a better fit; minimize this to fit.
        """
        self.check_compatible(clonal_evolution)
        pseudotimes = self.capp_data.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        if clonal_evolution.purity is not None:
            clonal_fractions = growth.clonal_fractions_with_purity(
                clonal_evolution, pseudotimes
            )
        else:
            clonal_fractions = self.predict_clonal_fractions_with_appearing_subclones(
                clonal_evolution, pseudotimes
            )
        return self._neg_log_likelihood(clonal_fractions)

    def independent_vaf_objective(self, clonal_evolution: ClonalEvolution) -> jax.Array:
        """Negative log-binomial likelihood of `capp_data`'s observed reads under
        `clonal_evolution.clonal_fractions`, with no growth-rate/dynamics model.

        Unlike `binomial_objective` (which derives fractions from `relative_fitness`/
        `initial_condition` via `predict_clonal_fraction_timepoints`), this uses
        `clonal_evolution.clonal_fractions` directly — free, independent per-time-point
        fractions, not constrained by any dynamics model. Maximum flexibility, but no
        assumption of temporal consistency between time points.

        Args:
            clonal_evolution: Supplies `clonal_fractions`, shape (n_clones, n_timepoints),
                each column (one per time point) summing to 1. Must match `capp_data`'s
                actual number of observed time points (see `check_compatible_independent`).

        Returns:
            Negative log-likelihood (scalar) — lower is a better fit; minimize this to fit.
        """
        self.check_compatible_independent(clonal_evolution)
        # Non-None: check_compatible_independent raises if clonal_fractions is None.
        clonal_fractions = cast("jnp.ndarray", clonal_evolution.clonal_fractions)
        return self._neg_log_likelihood(clonal_fractions)

    # -- Pure growth/VAF math now lives in growth.py; re-exposed here under the same
    #    names as thin staticmethod aliases so existing call sites are unaffected. --
    predict_clonal_fractions = staticmethod(growth.predict_clonal_fractions)
    predict_clonal_fraction_timepoints = staticmethod(
        growth.predict_clonal_fraction_timepoints
    )
    predict_clonal_fractions_with_appearing_subclones = staticmethod(
        growth.predict_clonal_fractions_with_appearing_subclones
    )

    log_binom = staticmethod(growth.log_binom)
    log_binomial_model = staticmethod(growth.log_binomial_model)
    compute_expected_cappseq_VAF = staticmethod(growth.compute_expected_cappseq_VAF)

    def fit(
        self,
        *,
        mode: str = "independent",
        fix_initial_timepoint: bool = False,
        n_restarts: int = 10,
        random_seed: int | None = None,
        clone_first_appearance: jnp.ndarray | np.ndarray | None = None,
        tree: Tree | None = None,
        purity_hyperparameters: PurityHyperparameters | None = None,
    ):
        """Fit clonal dynamics to `capp_data`'s observed reads.

        Args:
            mode: `"independent"` fits `independent_vaf_objective` — free, per-time-point
                clone fractions, no growth-rate model. `"dependent"` fits `binomial_objective`
                — clone fractions derived from `relative_fitness`/`initial_condition` under
                exponential-growth-rate dynamics (`predict_clonal_fraction_timepoints`).
            fix_initial_timepoint: If True, the first time point's clone fractions
                (`mode="independent"`) or `initial_condition` (`mode="dependent"`) are held
                fixed at `structure`'s own `relative_proportions` (its scDNA-derived genotype
                proportions) rather than optimized. If False, they're free parameters too.
                In `mode="dependent"`, each clone appearing after the first time point
                has one more free parameter either way: its fraction at its appearance
                time (`ClonalEvolution.appearance_fraction`).
            n_restarts: Number of random restarts (see `_optimize_parameters`).
            random_seed: Random seed for the restarts.
            clone_first_appearance: `mode="dependent"` only, required there: each
                clone's first-appearance pseudotime, held fixed during the fit,
                normally from `tree_structure.clone_first_appearance`. Each value
                must be one of `capp_data`'s pseudotimes, and clone 0 must appear at
                the earliest. The fitted `ClonalEvolution` carries it.
            tree: `mode="dependent"` only, instead of `clone_first_appearance`: the
                tree `structure` was converted from (node ``v`` is clone ``v``, not
                checked). Its clones are dated with `tree_structure.clone_first_appearance`
                from the dates computed at construction, which needs
                `single_cell_data`.
            purity_hyperparameters: `mode="dependent"` only: fit the tumour purity at
                every observed time point jointly with the dynamics, under a
                Gaussian-process prior with these hyperparameters (MAP:
                ``result.fun`` is the negative log-likelihood minus
                `growth.purity_log_prior`). Clone 0 then has ``1 - purity`` and no
                dynamics; the fitness reference (fitness 1) is the lowest-numbered
                tumour clone present at the first time point, so `relative_fitness`
                is relative to that clone. With `fix_initial_timepoint`, only the
                composition among tumour clones is fixed: `structure`'s proportions
                without clone 0, renormalised (clone 0's proportion is the tissue's
                healthy fraction, not ``1 - purity``); the purity at the first time
                point is still fitted.

        Returns:
            A `(clonal_evolution, optimize_result)` pair: the fitted parameters as a
            `ClonalEvolution` (only the fields this `mode`/`fix_initial_timepoint`
            combination actually fits are set — the rest are `None`, see
            `ClonalEvolution`'s docstring), and the raw `scipy.optimize.OptimizeResult`
            for diagnostics (`.success`, `.message`, `.nit`, ...).

        Raises:
            ValueError: if `mode` is neither `"independent"` nor `"dependent"`; if
                `clone_first_appearance`, `tree` or `purity_hyperparameters` is passed
                with `mode="independent"`; if `purity_hyperparameters` is passed and
                no tumour clone is present at the first time point, or, with
                `fix_initial_timepoint`, `structure` gives the tumour clones no
                proportion;
                if both are passed; if `tree` is passed without `single_cell_data`; if
                a tree variant is unsupported by data; or if the dates are invalid
                (see above).
            NotImplementedError: with `mode="dependent"` and neither
                `clone_first_appearance` nor `tree`; dating the clones of a structure
                without a tree isn't implemented.
        """
        if mode == "independent":
            if purity_hyperparameters is not None:
                raise ValueError(
                    'purity_hyperparameters is only used with mode="dependent".'
                )
            if clone_first_appearance is not None or tree is not None:
                raise ValueError(
                    'clone_first_appearance and tree are only used with mode="dependent".'
                )
            return self._fit_independent(
                fix_initial_timepoint=fix_initial_timepoint,
                n_restarts=n_restarts,
                random_seed=random_seed,
            )
        if mode == "dependent":
            appearance: jnp.ndarray | np.ndarray
            if tree is not None:
                if clone_first_appearance is not None:
                    raise ValueError("Pass either clone_first_appearance or tree.")
                appearance = clone_dates_of(tree, self._tree_variant_dates(tree))
            elif clone_first_appearance is not None:
                appearance = clone_first_appearance
            else:
                raise NotImplementedError(
                    'fit(mode="dependent") needs a tree (or clone_first_appearance); '
                    "dating the clones of a structure without a tree isn't implemented."
                )
            return self._fit_dependent(
                fix_initial_timepoint=fix_initial_timepoint,
                clone_first_appearance=self._checked_first_appearance(appearance),
                n_restarts=n_restarts,
                random_seed=random_seed,
                purity_hyperparameters=purity_hyperparameters,
            )
        raise ValueError(f"mode must be 'independent' or 'dependent', got {mode!r}.")

    def _tree_variant_dates(self, tree: Tree) -> np.ndarray:
        """The construction-time dates of ``tree``'s variants (NaN if the data don't
        support one), cached per variant set, which a tree search keeps fixed.

        Raises:
            ValueError: if the model has no `single_cell_data`.
        """
        if self._variant_dates is None:
            raise ValueError(
                "Dating a tree's clones needs single_cell_data (the time-0 sample); "
                "create the CappseqModel with it."
            )
        names = tuple(tree.variant_names)
        dates = self._dates_by_variant_set.get(names)
        if dates is None:
            dates = np.array([self._variant_dates.get(n, np.nan) for n in names])
            self._dates_by_variant_set[names] = dates
        return dates

    @property
    def _n_observations(self) -> int:
        """Number of CAPP-seq observations (variants x time points): the divisor of
        the objective for the optimizer (see `_optimize_parameters`)."""
        return int(np.asarray(self.capp_data.data.layers[_LAYER_TOTAL_ALLELES]).size)

    def _checked_first_appearance(
        self, appearance: jnp.ndarray | np.ndarray
    ) -> jnp.ndarray:
        """``appearance`` as a float array, after checking it has one entry per clone,
        only observed pseudotimes, and clone 0 at the earliest one.

        Raises:
            ValueError: naming ``clone_first_appearance``, if any check fails.
        """
        values = np.asarray(appearance, dtype=float)
        pseudotimes = np.asarray(
            self.capp_data.data.obs[_OBS_PSEUDOTIME_COL], dtype=float
        )
        if values.shape != (self.structure.n_clones,):
            raise ValueError(
                f"clone_first_appearance must have one entry per clone "
                f"({self.structure.n_clones}), got shape {values.shape}."
            )
        unobserved = sorted(set(values.tolist()) - set(pseudotimes.tolist()))
        if unobserved:
            raise ValueError(
                f"clone_first_appearance must use observed pseudotimes; {unobserved} "
                f"are not among {pseudotimes.tolist()}."
            )
        if values[0] != pseudotimes[0]:
            raise ValueError(
                "clone_first_appearance must put clone 0 (the reference clone) at the "
                f"earliest pseudotime {pseudotimes[0]}, got {values[0]}."
            )
        return jnp.asarray(values)

    @staticmethod
    def _simplex_constraint(start: int, end: int) -> dict:
        """scipy equality-constraint dict enforcing `params[start:end]` sums to 1 — one
        block of a flat optimizer parameter vector living on a probability simplex.
        Shared by `_fit_independent` (one call per free time point) and `_fit_dependent`
        (one call, for the `initial_condition` block).
        """

        def constraint_fun(params):
            """`params[start:end]`'s sum minus 1 — zero exactly on the simplex."""
            return jnp.sum(params[start:end]) - 1

        def constraint_jac(params):
            """Gradient of `constraint_fun`: 1 on `[start:end)`, 0 elsewhere."""
            return jnp.zeros_like(params).at[start:end].set(1.0)

        return {"type": "eq", "fun": constraint_fun, "jac": constraint_jac}

    def _fit_dependent(
        self,
        *,
        fix_initial_timepoint: bool,
        clone_first_appearance: jnp.ndarray,
        n_restarts: int,
        random_seed: int | None,
        purity_hyperparameters: PurityHyperparameters | None = None,
    ):
        """`fit(mode="dependent")`'s implementation: fit `relative_fitness` (always free),
        `initial_condition` (free unless `fix_initial_timepoint`) and each appearing
        clone's `appearance_fraction` (always free) against `binomial_objective`, with
        `clone_first_appearance` held fixed throughout. With `purity_hyperparameters`
        also the purity at every time point (as logits), with the Gaussian-process
        prior's negative log density added to the objective.

        Builds a flat optimizer parameter vector, an `objective`/`unpack` closure pair
        matching that layout, and hands them to `_optimize_parameters`. Fractions of
        clones appearing at the same time are constrained to sum to less than 1.

        With purity, clone 0 has no dynamics: its initial fraction is 0 (not a
        parameter), the initial fractions of the tumour clones sum to 1, and the
        reference tumour clone (the lowest-numbered one present at the first time
        point) has fitness 1 (not a parameter).

        Args:
            fix_initial_timepoint: If True, `initial_condition` is fixed at `structure`'s
                own `relative_proportions` and only `relative_fitness` is optimized. If
                False, both are free parameters. With `purity_hyperparameters`, only
                the tumour clones' composition is fixed (clone 0 set to 0,
                renormalised); the purity stays free.
            clone_first_appearance: Fixed (not fit) per-clone first-appearance pseudotimes,
                normally from `tree_structure.clone_first_appearance`.
            n_restarts: Number of random restarts (see `_optimize_parameters`).
            random_seed: Random seed for the restarts.
            purity_hyperparameters: If given, fit the purity (see `fit`).

        Returns:
            A `(clonal_evolution, optimize_result)` pair, as documented on `fit`.

        Raises:
            ValueError: with `purity_hyperparameters`, if no tumour clone is present
                at the first time point, or, with `fix_initial_timepoint`, the
                structure gives the tumour clones no proportion.
        """
        n_clones = self.structure.n_clones
        pseudotimes = jnp.asarray(
            self.capp_data.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        )
        n_timepoints = len(pseudotimes)
        appearance = np.asarray(clone_first_appearance)
        appearing = np.flatnonzero(appearance > appearance.min())
        n_fitness = n_clones - 1
        with_purity = purity_hyperparameters is not None
        if with_purity:
            tumour_founders = np.flatnonzero(appearance[1:] == appearance.min()) + 1
            if len(tumour_founders) == 0:
                raise ValueError(
                    "With purity_hyperparameters, at least one tumour clone must be "
                    "present at the first time point."
                )
            reference = int(tumour_founders[0])
            free_fitness = np.array(
                [k - 1 for k in range(1, n_clones) if k != reference], dtype=int
            )
            initial_clones = np.arange(1, n_clones)
        else:
            free_fitness = np.arange(n_fitness)
            initial_clones = np.arange(n_clones)
        # params = [free relative_fitness, initial_condition of `initial_clones`
        # (absent if fixed), appearance_fraction of the appearing clones, logit
        # purity per time point (only with purity)].
        n_free_fitness = len(free_fitness)
        n_initial = 0 if fix_initial_timepoint else len(initial_clones)
        seeds_start = n_free_fitness + n_initial
        purity_start = seeds_start + len(appearing)
        # Fixed initial_condition: structure's own relative_proportions, same convention
        # as _fit_independent's fixed t0.
        fixed_ic = None
        if fix_initial_timepoint:
            proportions = np.asarray(
                self.structure.data.obs[_OBS_RELATIVE_PROPORTION_COL].to_numpy(),
                dtype=float,
            )
            if with_purity:
                # Only the tumour composition: clone 0's proportion is the tissue's
                # healthy fraction, not 1 - purity, which stays a parameter.
                proportions = proportions.copy()
                proportions[0] = 0.0
                total = proportions.sum()
                if not total > 0:
                    raise ValueError(
                        "fix_initial_timepoint with purity_hyperparameters: the "
                        "structure gives the tumour clones no proportion."
                    )
                proportions = proportions / total
            fixed_ic = jnp.asarray(proportions)

        def evolution_of(params: jnp.ndarray, **extra) -> ClonalEvolution:
            """The flat optimizer ``params`` as a `ClonalEvolution`."""
            fitness = jnp.ones(n_fitness).at[free_fitness].set(params[:n_free_fitness])
            initial = (
                fixed_ic
                if fixed_ic is not None
                else jnp.zeros(n_clones)
                .at[initial_clones]
                .set(params[n_free_fitness:seeds_start])
            )
            seeds = (
                jnp.zeros(n_clones).at[appearing].set(params[seeds_start:purity_start])
            )
            if with_purity:
                extra["purity"] = jax.nn.sigmoid(params[purity_start:])
            return ClonalEvolution(
                relative_fitness=fitness,
                initial_condition=initial,
                clone_first_appearance=clone_first_appearance,
                appearance_fraction=seeds,
                **extra,
            )

        def objective(params: jnp.ndarray) -> jax.Array:
            """`binomial_objective` of the evolution ``params`` describe, minus the
            purity prior's log density (with purity)."""
            evolution = evolution_of(params)
            value = self.binomial_objective(evolution)
            if purity_hyperparameters is not None and evolution.purity is not None:
                value = value - growth.purity_log_prior(
                    evolution.purity, pseudotimes, purity_hyperparameters
                )
            return value

        def unpack(params: jnp.ndarray) -> ClonalEvolution:
            """The fitted evolution, with the observed pseudotimes attached."""
            extra: dict[str, Any] = {"pseudotime_points": pseudotimes}
            if with_purity:
                extra["purity_hyperparameters"] = purity_hyperparameters
            return evolution_of(params, **extra)

        # Compiled once per fit (the closure is new each time); evaluating eagerly
        # costs far more over the optimizer's many calls.
        objective_and_grad = jax.jit(jax.value_and_grad(objective))
        logit_mean = (
            math.log(
                purity_hyperparameters.mean_purity
                / (1 - purity_hyperparameters.mean_purity)
            )
            if purity_hyperparameters is not None
            else 0.0
        )
        initial_guess = np.concatenate(
            [
                np.ones(n_free_fitness),
                np.full(n_initial, 1.0 / len(initial_clones)),
                np.full(len(appearing), _INITIAL_APPEARANCE_FRACTION_GUESS),
                np.full(n_timepoints if with_purity else 0, logit_mean),
            ]
        )
        bounds = (
            [(0.5, 2.0)] * n_free_fitness
            + [(1e-6, 1.0)] * n_initial
            + [(1e-6, 1.0 - 1e-6)] * len(appearing)
            + [(-10.0, 10.0)] * (n_timepoints if with_purity else 0)
        )
        constraints = []
        if not fix_initial_timepoint:
            constraints.append(self._simplex_constraint(n_free_fitness, seeds_start))
        for time in np.unique(appearance[appearing]):
            together = seeds_start + np.flatnonzero(appearance[appearing] == time)
            if len(together) > 1:
                constraints.append(_entering_fractions_constraint(together))

        result = _optimize_parameters(
            objective_and_grad,
            initial_guess,
            bounds,
            constraints or None,
            n_restarts=n_restarts,
            random_seed=random_seed,
            scale=self._n_observations,
        )
        return unpack(result.x), result

    def _fit_independent(
        self, *, fix_initial_timepoint: bool, n_restarts: int, random_seed: int | None
    ):
        """`fit(mode="independent")`'s implementation: fit free, per-time-point clone
        fractions against `independent_vaf_objective`, with no growth-rate model tying
        time points together.

        Builds a flat optimizer parameter vector (one probability-simplex block of
        `n_clones` entries per free time point), an `objective` closure over
        `unpack_clonal_fractions` for that layout, and hands them to
        `_optimize_parameters`.

        Args:
            fix_initial_timepoint: If True, the first time point's fractions are fixed at
                `structure`'s own `relative_proportions` and only the remaining time
                points are optimized. If False, every time point is free.
            n_restarts: Number of random restarts (see `_optimize_parameters`).
            random_seed: Random seed for the restarts.

        Returns:
            A `(clonal_evolution, optimize_result)` pair, as documented on `fit`.
        """
        n_clones = self.structure.n_clones
        pseudotimes = jnp.asarray(
            self.capp_data.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        )
        n_timepoints = len(pseudotimes)
        n_free_timepoints = n_timepoints - 1 if fix_initial_timepoint else n_timepoints

        fixed_t0 = (
            jnp.asarray(
                self.structure.data.obs[_OBS_RELATIVE_PROPORTION_COL].to_numpy()
            )
            if fix_initial_timepoint
            else None
        )

        def unpack_clonal_fractions(params: jnp.ndarray) -> jnp.ndarray:
            """The optimizer's flat `params` (`n_free_timepoints * n_clones,`, one
            `n_clones`-block per free time point), reshaped to `(n_clones,
            n_free_timepoints)` and, if `fix_initial_timepoint`, prepended with the
            fixed `fixed_t0` column.
            """
            # params is flat, (n_free_timepoints * n_clones,); one n_clones-block per free
            # time point (same flattening convention as plot_fish.setup_ctDNA_model's
            # independent mode). -> (n_clones, n_free_timepoints), prepending the fixed
            # t0 column if there is one.
            free = jnp.reshape(params, (n_free_timepoints, n_clones)).T
            if fixed_t0 is not None:
                return jnp.concatenate([fixed_t0[:, None], free], axis=1)
            return free

        def objective(params: jnp.ndarray) -> jax.Array:
            """`independent_vaf_objective` with `params` unpacked into
            `clonal_fractions` via `unpack_clonal_fractions`."""
            evolution = ClonalEvolution(
                clonal_fractions=unpack_clonal_fractions(params)
            )
            return self.independent_vaf_objective(evolution)

        objective_and_grad = jax.value_and_grad(objective)

        initial_guess = np.full(n_free_timepoints * n_clones, 1.0 / n_clones)
        bounds = [(1e-6, 1.0)] * (n_free_timepoints * n_clones)

        constraints = [
            self._simplex_constraint(t * n_clones, (t + 1) * n_clones)
            for t in range(n_free_timepoints)
        ]

        result = _optimize_parameters(
            objective_and_grad,
            initial_guess,
            bounds,
            constraints,
            n_restarts=n_restarts,
            random_seed=random_seed,
            scale=self._n_observations,
        )
        return ClonalEvolution(
            clonal_fractions=unpack_clonal_fractions(result.x),
            pseudotime_points=pseudotimes,
        ), result
