"""MCMC over trees: tree priors, tree scores and the sampler.

``MutationTreeMCMC`` runs Metropolis-Hastings over ``Tree`` objects. Each
iteration it asks a ``MoveSet`` for a proposal (which carries the complete
Hastings correction, ``Proposal.log_hastings``) and accepts it with

``log alpha = (score_new - score_old) / T + (log_prior_new - log_prior_old) + log_hastings``,

so the chain's stationary distribution is proportional to
``exp(score / T + log_prior)``. The score is the log-likelihood-like target
(``SingleCellTreeScore``; for CAPP-seq data ``CappseqTreeScore``, maximised over
free clone fractions (the independent model), or ``DependentCappseqTreeScore``, the dependent growth-model
fit; ``CombinedScore`` adds weighted terms); the prior is a ``TreePrior``
(``UniformTreePrior``, or ``TreeSizePrior`` once moves change the number of
nodes). Scores may keep state for incremental updates.
"""

import logging
import math
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from inscite_py.sc_likelihood import SingleCellLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet, Proposal
from inscite_py.tree_structure import (
    TreeToStructure,
    clone_first_appearance,
    variant_first_appearance,
)
from inscite_py.types import (
    _LAYER_TOTAL_ALLELES,
    _LAYER_VARIANT_ALLELES,
    _restricted,
)

if TYPE_CHECKING:
    from inscite_py.types import CappseqData, SingleCellData

__all__ = [
    "CappseqTreeScore",
    "CombinedScore",
    "DependentCappseqTreeScore",
    "MutationTreeMCMC",
    "SingleCellTreeScore",
    "TreePrior",
    "TreeScore",
    "TreeSearchResult",
    "TreeSizePrior",
    "UniformTreePrior",
    "log_tree_count",
    "profile_clone_fractions",
]

logger = logging.getLogger(__name__)


class TreePrior(ABC):
    """Log prior probability of a tree (up to a constant)."""

    @abstractmethod
    def log_prior(self, tree: Tree) -> float:
        """The tree's log prior."""


class UniformTreePrior(TreePrior):
    """All trees equally likely: 0.

    Fine while the number of nodes is fixed. With moves that change it
    (``SplitNode``/``MergeNodes``), every biological tree gets the same weight,
    so the number of nodes is drawn towards the sizes with the most trees (see
    ``log_tree_count``); use ``TreeSizePrior`` instead.
    """

    def log_prior(self, tree: Tree) -> float:
        """Always 0."""
        return 0.0


def _log_tree_counts(max_nodes: int, n_mutations: int) -> np.ndarray:
    """``log_tree_count(n, n_mutations)`` for n = 0..max_nodes (index n; -inf
    for n = 0 and wherever no tree exists).

    Builds log S(r, k) row by row for r = 1..n_mutations + 1 with the recurrence
    S(r, k) = k S(r - 1, k) + S(r - 1, k - 1), in log space:
    O(n_mutations * max_nodes).
    """
    log_k = np.log(np.arange(1, max_nodes + 1))
    log_stirling = np.full(max_nodes + 1, -np.inf)
    log_stirling[0] = 0.0  # S(0, 0) = 1
    for _ in range(n_mutations + 1):
        nxt = np.full(max_nodes + 1, -np.inf)
        nxt[1:] = np.logaddexp(log_k + log_stirling[1:], log_stirling[:-1])
        log_stirling = nxt
    n = np.arange(max_nodes + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_topologies = np.where(n >= 1, (n - 2) * np.log(np.maximum(n, 1)), -np.inf)
    return log_topologies + log_stirling


def log_tree_count(n_nodes: int, n_mutations: int) -> float:
    """Log of the number of trees with ``n_nodes`` nodes over ``n_mutations``
    mutations, up to renumbering of the non-root nodes.

    Under ``Tree``'s rules (the root may carry mutations, every non-root node
    carries at least one, every mutation sits on one node) this is
    ``n ** (n - 2) * S(M + 1, n)``: ``n ** (n - 2)`` labelled topologies rooted
    at node 0 (Cayley), and ``(n - 1)! * S(M + 1, n)`` ways to place the
    mutations with non-empty non-root nodes, divided by the ``(n - 1)!``
    numberings. S is the Stirling number of the second kind. ``-inf`` if no such
    tree exists (more non-root nodes than mutations).

    Raises:
        ValueError: if ``n_nodes < 1`` or ``n_mutations < 0``.
    """
    if n_nodes < 1 or n_mutations < 0:
        raise ValueError(
            f"Need n_nodes >= 1 and n_mutations >= 0, got {n_nodes}, {n_mutations}."
        )
    return float(_log_tree_counts(n_nodes, n_mutations)[n_nodes])


class TreeSizePrior(TreePrior):
    """An explicit prior on the number of subclones k = n_nodes - 1, spread
    evenly over the trees of each size:

    ``log P(tree) = log P(k) - log_tree_count(n_nodes, M)``,

    with M the tree's included mutations. Without the second term, larger
    sizes would be favoured simply because there are more trees of that size.
    With it, P(k) is exactly the prior probability of k subclones: a chain
    without data spends a fraction P(k) of its time at size k.

    P(k) is proportional to ``size_weights[k - 1]`` for k = 1..max_subclones
    (uniform by default) and 0 elsewhere, including the root-only tree. Any
    family (e.g. a truncated negative binomial) can be passed as weights. The
    prior doesn't depend on the data or the number of cells.

    Args:
        max_subclones: Largest number of subclones allowed, at least 1.
        size_weights: Non-negative relative weights for k = 1..max_subclones,
            with a positive sum. A zero weight rules that size out.

    Raises:
        ValueError: on an invalid ``max_subclones`` or ``size_weights``.
    """

    def __init__(
        self, max_subclones: int, size_weights: Sequence[float] | None = None
    ) -> None:
        if max_subclones < 1:
            raise ValueError(f"max_subclones must be at least 1, got {max_subclones}.")
        weights = (
            np.ones(max_subclones)
            if size_weights is None
            else np.asarray(size_weights, dtype=float)
        )
        if (
            weights.shape != (max_subclones,)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError(
                f"size_weights must be {max_subclones} finite, non-negative values "
                "with a positive sum."
            )
        self.max_subclones = max_subclones
        with np.errstate(divide="ignore"):
            self._log_size_probs = np.log(weights / weights.sum())
        self._log_counts: dict[int, np.ndarray] = {}  # by number of mutations

    def log_prior(self, tree: Tree) -> float:
        """``log P(k) - log_tree_count(n_nodes, M)``; -inf outside
        1..max_subclones."""
        k = tree.n_nodes - 1
        if not 1 <= k <= self.max_subclones:
            return -math.inf
        log_size = float(self._log_size_probs[k - 1])
        if log_size == -math.inf:
            return -math.inf
        n_mutations = int((tree.mutation_node >= 0).sum())
        counts = self._log_counts.get(n_mutations)
        if counts is None:
            counts = _log_tree_counts(self.max_subclones + 1, n_mutations)
            self._log_counts[n_mutations] = counts
        return log_size - float(counts[tree.n_nodes])


class TreeScore(ABC):
    """Log-likelihood-like score of a tree.

    A score may keep state for incremental updates: ``initial`` returns the
    score of a tree with a state, ``updated`` the score of a proposal's tree from
    the current state. By default both evaluate the score in full.
    """

    @abstractmethod
    def __call__(self, tree: Tree) -> float:
        """The tree's score, evaluated in full."""

    def initial(self, tree: Tree) -> tuple[float, Any]:
        """``(score, state)`` of ``tree``."""
        return self(tree), None

    def updated(self, state: Any, proposal: Proposal) -> tuple[float, Any]:
        """``(score, pending)`` of ``proposal.tree``, given the current state.
        ``state`` must not be modified (the proposal may be rejected)."""
        return self(proposal.tree), None

    def accept(self, state: Any, pending: Any) -> Any:
        """The new current state once a proposal is accepted (may update
        ``state`` in place). By default, ``pending`` itself."""
        return pending


class SingleCellTreeScore(TreeScore):
    """Total single-cell log-likelihood of a tree.

    If the likelihood supports incremental updates (``initial_state``,
    ``propose_state`` and ``accept_state``, as ``ReadCountLikelihood`` does),
    each iteration only touches the proposal's changed nodes.
    """

    def __init__(self, likelihood: SingleCellLikelihood) -> None:
        self.likelihood = likelihood
        self._incremental = all(
            hasattr(likelihood, name)
            for name in ("initial_state", "propose_state", "accept_state")
        )

    def __call__(self, tree: Tree) -> float:
        """The likelihood's total log-likelihood."""
        return self.likelihood.log_lik(tree)

    def initial(self, tree: Tree) -> tuple[float, Any]:
        """Score and per-node log-likelihoods (if incremental)."""
        if not self._incremental:
            return self(tree), None
        state = self.likelihood.initial_state(tree)  # type: ignore[attr-defined]
        return state.log_lik, state

    def updated(self, state: Any, proposal: Proposal) -> tuple[float, Any]:
        """Score of the proposed tree, updating only the changed nodes."""
        if not self._incremental:
            return self(proposal.tree), None
        pending = self.likelihood.propose_state(state, proposal)  # type: ignore[attr-defined]
        return pending.log_lik, pending

    def accept(self, state: Any, pending: Any) -> Any:
        """Make the accepted proposal's scores current."""
        if not self._incremental:
            return pending
        return self.likelihood.accept_state(state, pending)  # type: ignore[attr-defined]


# CappseqModel's VAF scaling (``p -> p (1 - 2 eps) + eps``), so log(0) never occurs
# and the score uses the same likelihood as the later dependent fit.
_VAF_EPS = 1e-7


def profile_clone_fractions(
    clone_vafs: np.ndarray,
    alt: np.ndarray,
    depth: np.ndarray,
    *,
    initial: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iterations: int = 20_000,
) -> tuple[float, np.ndarray]:
    """Maximise the CAPP-seq binomial log-likelihood over free clone fractions.

    At time point ``t`` the expected VAF of variant ``j`` is
    ``p_tj = sum_k f_kt * clone_vafs[k, j]``, scaled like ``CappseqModel``'s
    (``p (1 - 2 eps) + eps``, eps = 1e-7), and the reads are
    ``Binomial(depth_tj, p_tj)``. The fractions of each time point lie on the
    simplex and are maximised independently; no growth model links the time points.
    Entries with zero (or missing) depth contribute 0.

    The log-likelihood is concave in the fractions (the VAFs are linear in them), so
    the maximum value is unique, even where the fractions aren't. Each time point is
    a mixture-proportion problem: an alt read has likelihood ``(V f)_j``, a ref read
    ``1 - (V f)_j``. With ``W`` reads in total, maximising
    ``sum_reads log(likelihood) - W sum_k f_k`` over ``f >= 0`` alone has the same
    maximiser, and its optimality conditions force ``sum_k f_k = 1``. That
    bound-constrained form is solved with L-BFGS-B (``scipy.optimize``), with
    analytic gradients. It was the fastest of plain EM, SQUAREM-accelerated EM, an
    interior-point Newton method and L-BFGS-B that reached the maximum in a benchmark
    at 182 clones x 230 variants x 6 time points (2026-12-15); looser tolerances
    left gaps of several log-likelihood units.

    Args:
        clone_vafs: Each clone's VAF per variant, ``(n_clones, n_variants)``.
        alt: Supporting reads, ``(n_timepoints, n_variants)``.
        depth: Total reads, ``(n_timepoints, n_variants)``.
        initial: Starting fractions ``(n_clones, n_timepoints)`` (e.g. from a
            similar tree). Default: uniform.
        tol: L-BFGS-B's tolerance on the projected gradient (``gtol``); its
            relative tolerance on the objective (``ftol``) is fixed at 1e-15.
        max_iterations: Upper bound on L-BFGS-B iterations per time point.

    Returns:
        The maximum log-likelihood (summed over time points and variants, including
        the binomial coefficients) and the fractions ``(n_clones, n_timepoints)``
        reaching it; each column sums to 1.

    Raises:
        ValueError: if the shapes don't fit together, or where depth isn't missing,
            if alt or depth are non-finite or negative, or alt exceeds depth.
    """
    vafs = np.asarray(clone_vafs, dtype=float) * (1 - 2 * _VAF_EPS) + _VAF_EPS
    alt_reads = np.asarray(alt, dtype=float)
    total = np.asarray(depth, dtype=float)
    if vafs.ndim != 2 or alt_reads.ndim != 2 or alt_reads.shape != total.shape:
        raise ValueError(
            "clone_vafs must be (n_clones, n_variants), alt and depth both "
            "(n_timepoints, n_variants)."
        )
    if alt_reads.shape[1] != vafs.shape[1]:
        raise ValueError(
            f"clone_vafs has {vafs.shape[1]} variants, the reads {alt_reads.shape[1]}."
        )
    n_clones, n_timepoints = vafs.shape[0], alt_reads.shape[0]

    measured = ~np.isnan(total)  # missing depth: not observed, contributes 0
    measured_alt, measured_depth = alt_reads[measured], total[measured]
    if not (np.isfinite(measured_alt).all() and np.isfinite(measured_depth).all()):
        raise ValueError("alt and depth must be finite where depth isn't missing.")
    if (measured_alt < 0).any() or (measured_depth < 0).any():
        raise ValueError("alt and depth must be non-negative.")
    if (measured_alt > measured_depth).any():
        raise ValueError("alt must not exceed depth.")
    observed = np.nan_to_num(total) > 0
    alt_reads = np.where(observed, alt_reads, 0.0)
    ref_reads = np.where(observed, total - alt_reads, 0.0)
    log_coefficients = float(
        np.where(
            observed,
            gammaln(alt_reads + ref_reads + 1)
            - gammaln(alt_reads + 1)
            - gammaln(ref_reads + 1),
            0.0,
        ).sum()
    )

    if initial is None:
        fractions = np.full((n_clones, n_timepoints), 1.0 / n_clones)
    else:
        fractions = np.array(initial, dtype=float)
        if fractions.shape != (n_clones, n_timepoints):
            raise ValueError(
                f"initial must have shape {(n_clones, n_timepoints)}, "
                f"got {fractions.shape}."
            )
        fractions = fractions / fractions.sum(axis=0)

    # Rows: one per (variant, allele); likelihood of one read = (rows @ f).
    rows = np.vstack([vafs.T, 1 - vafs.T])
    for t in range(n_timepoints):
        weights = np.concatenate([alt_reads[t], ref_reads[t]])
        used = weights > 0
        if not used.any():
            continue  # no reads: nothing to fit, keep the start
        w, mixture = weights[used], rows[used]
        n_reads = w.sum()

        def objective(f: np.ndarray, w=w, mixture=mixture, n_reads=n_reads):
            p = mixture @ f
            value = -(w * np.log(p)).sum() + n_reads * f.sum()
            return value, n_reads - mixture.T @ (w / p)

        result = minimize(
            objective,
            fractions[:, t],
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * n_clones,
            options={"ftol": 1e-15, "gtol": tol, "maxiter": max_iterations},
        )
        fractions[:, t] = result.x / result.x.sum()

    p = fractions.T @ vafs
    value = float((alt_reads * np.log(p) + ref_reads * np.log1p(-p)).sum())
    return value + log_coefficients, fractions


class CappseqTreeScore(TreeScore):
    """CAPP-seq log-likelihood of a tree, maximised over free clone fractions (the
    independent model).

    Every node is a clone with the tree's genotype (VAF ``genotype_alt / 2``); the
    score is the CAPP-seq binomial log-likelihood (as in ``CappseqModel``),
    maximised over each time point's clone fractions with no growth model
    (``profile_clone_fractions``). Fit the growth dynamics afterwards, on the chosen
    tree(s), with ``CappseqModel(...).fit(mode="dependent")``.

    Variants: the tree's variants are the master. Tree variants missing from the
    CAPP-seq data contribute nothing (one warning, at construction); CAPP-seq-only
    variants are ignored. Zero-depth entries contribute 0, as in ``CappseqModel``.

    Speed: incremental updates start from the current tree's fractions (nodes keep
    their ids under fixed-dimension moves), and results are cached by tree, so a
    revisited tree gets exactly the same value whatever the path to it.

    Args:
        capp_data: The CAPP-seq data.
        variant_names: The trees' variants, in the trees' order.
        tol: Passed to ``profile_clone_fractions``.
        max_iterations: Passed to ``profile_clone_fractions``.
        cache_size: Most trees kept in the cache; 0 disables it.

    Raises:
        ValueError: if ``cache_size`` is negative, or no tree variant is in the
            CAPP-seq data.
    """

    def __init__(
        self,
        capp_data: "CappseqData",
        variant_names: Sequence[str],
        *,
        tol: float = 1e-10,
        max_iterations: int = 20_000,
        cache_size: int = 128,
    ) -> None:
        if cache_size < 0:
            raise ValueError(f"cache_size must be non-negative, got {cache_size}.")
        self.variant_names = tuple(variant_names)
        self.tol = tol
        self.max_iterations = max_iterations
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, tuple[float, np.ndarray]] = OrderedDict()

        index = capp_data.variant_names.get_indexer(pd.Index(self.variant_names))
        present = index >= 0
        if not present.any():
            raise ValueError(
                "No variant is shared between the tree variants and the CAPP-seq data."
            )
        missing = [
            n for n, found in zip(self.variant_names, present, strict=True) if not found
        ]
        if missing:
            logger.warning(
                "%d tree variant(s) are not in the CAPP-seq data and contribute "
                "nothing to the CAPP-seq score: %s",
                len(missing),
                missing,
            )
        self._columns = np.flatnonzero(present)
        source = index[present]
        layers = capp_data.data.layers
        self._alt = np.asarray(layers[_LAYER_VARIANT_ALLELES], dtype=float)[:, source]
        self._depth = np.asarray(layers[_LAYER_TOTAL_ALLELES], dtype=float)[:, source]

    def profile(
        self, tree: Tree, *, initial: np.ndarray | None = None
    ) -> tuple[float, np.ndarray]:
        """The score and the maximising fractions ``(n_nodes, n_timepoints)``.

        Args:
            tree: The tree, over this score's ``variant_names``.
            initial: Optional warm start; ignored if its shape doesn't fit the tree
                or the tree is cached.

        Raises:
            ValueError: if ``tree`` is over other variants than this score.
        """
        if tree.variant_names != self.variant_names:
            raise ValueError(
                "tree.variant_names differ from the score's variant_names."
            )
        key = tree.as_key()
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        if initial is not None and initial.shape != (tree.n_nodes, self._alt.shape[0]):
            initial = None
        result = profile_clone_fractions(
            tree.genotype_alt[:, self._columns] / tree.genotype_total[:, self._columns],
            self._alt,
            self._depth,
            initial=initial,
            tol=self.tol,
            max_iterations=self.max_iterations,
        )
        if self.cache_size > 0:
            self._cache[key] = result
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def __call__(self, tree: Tree) -> float:
        """The CAPP-seq log-likelihood, maximised over free clone fractions."""
        return self.profile(tree)[0]

    def initial(self, tree: Tree) -> tuple[float, Any]:
        """Score and maximising fractions (the warm start for the next proposal)."""
        return self.profile(tree)

    def updated(self, state: Any, proposal: Proposal) -> tuple[float, Any]:
        """Score of the proposed tree, warm-started from the current fractions."""
        return self.profile(proposal.tree, initial=state)


class DependentCappseqTreeScore(TreeScore):
    """CAPP-seq log-likelihood of a tree under the dependent (growth-model) fit.

    The score is ``-nll`` of ``CappseqModel(...).fit(mode="dependent",
    fix_initial_timepoint=False)`` on the tree's structure (``TreeToStructure`` over
    the CAPP-seq data): the binomial log-likelihood maximised over relative fitness,
    initial fractions and the appearing clones' appearance fractions. The clones are
    dated by the variants they introduce: every variant is dated once, at
    construction (``tree_structure.variant_first_appearance``), and each tree only
    groups the dates by node (``tree_structure.clone_first_appearance``).

    The fit uses a fixed ``random_seed`` and results are cached by tree, so the score
    is a deterministic function of the tree. If the optimizer doesn't converge, the
    score is too low (it is reproducible, not exact). Each fit compiles its objective
    once.

    Variants: the tree's variants are the master. CAPP-seq variants the trees lack
    are dropped; tree variants missing from the CAPP-seq data are left out of the fit
    (``TreeToStructure`` warns) but still date their clones, from the single-cell
    data.

    Args:
        capp_data: The CAPP-seq data; its time points must include 0.
        single_cell_data: The single-cell data, sampled at time 0.
        variant_names: The trees' variants, in the trees' order.
        min_vaf: CAPP-seq detection threshold for the dating
            (``CappseqData.masked_vaf``).
        min_reads: Likewise, the minimum number of supporting reads.
        n_restarts: Restarts of each fit.
        random_seed: Seed of each fit.
        cache_size: Most trees kept in the cache; 0 disables it.

    Raises:
        ValueError: if ``cache_size`` is negative, 0 is not a CAPP-seq time point, or
            no tree variant is in the CAPP-seq data. Scoring a tree raises if it is
            over other variants, or an included variant is unsupported by the data.
    """

    def __init__(
        self,
        capp_data: "CappseqData",
        single_cell_data: "SingleCellData",
        variant_names: Sequence[str],
        *,
        min_vaf: float = 0.0,
        min_reads: int = 0,
        n_restarts: int = 1,
        random_seed: int = 0,
        cache_size: int = 128,
    ) -> None:
        if cache_size < 0:
            raise ValueError(f"cache_size must be non-negative, got {cache_size}.")
        self.variant_names = tuple(variant_names)
        self.n_restarts = n_restarts
        self.random_seed = random_seed
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, float] = OrderedDict()

        self._variant_dates = variant_first_appearance(
            capp_data,
            single_cell_data,
            self.variant_names,
            min_vaf=min_vaf,
            min_reads=min_reads,
        )
        in_tree = set(self.variant_names)
        shared = [name for name in capp_data.variant_names if name in in_tree]
        if not shared:
            raise ValueError(
                "No variant is shared between the tree variants and the CAPP-seq data."
            )
        if len(shared) < len(capp_data.variant_names):
            capp_data = _restricted(capp_data, shared)
        self._capp_data = capp_data
        self._to_structure = TreeToStructure(capp_data, cache_size=0)

    def __call__(self, tree: Tree) -> float:
        """The dependent fit's maximised CAPP-seq log-likelihood."""
        if tree.variant_names != self.variant_names:
            raise ValueError(
                "tree.variant_names differ from the score's variant_names."
            )
        key = tree.as_key()
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        from inscite_py.model import CappseqModel  # model.py imports this module

        appearance = clone_first_appearance(tree, self._variant_dates)
        _, result = CappseqModel(self._capp_data, self._to_structure(tree)).fit(
            mode="dependent",
            fix_initial_timepoint=False,
            clone_first_appearance=appearance,
            n_restarts=self.n_restarts,
            random_seed=self.random_seed,
        )
        value = -float(result.fun)
        if self.cache_size > 0:
            self._cache[key] = value
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return value


class CombinedScore(TreeScore):
    """Weighted sum of scores; each term keeps its own state.

    Raises:
        ValueError: if the numbers of terms and weights differ.
    """

    def __init__(self, terms: Sequence[TreeScore], weights: Sequence[float]) -> None:
        if len(terms) != len(weights):
            raise ValueError(f"Got {len(weights)} weights for {len(terms)} terms.")
        self.terms = tuple(terms)
        self.weights = tuple(float(w) for w in weights)

    def __call__(self, tree: Tree) -> float:
        """Weighted sum of the terms' scores."""
        return sum(
            w * term(tree) for term, w in zip(self.terms, self.weights, strict=True)
        )

    def initial(self, tree: Tree) -> tuple[float, Any]:
        """Weighted sum, with one state per term."""
        results = [term.initial(tree) for term in self.terms]
        return self._combine(results)

    def updated(self, state: Any, proposal: Proposal) -> tuple[float, Any]:
        """Weighted sum, each term updated from its own state."""
        results = [
            term.updated(term_state, proposal)
            for term, term_state in zip(self.terms, state, strict=True)
        ]
        return self._combine(results)

    def accept(self, state: Any, pending: Any) -> Any:
        """Each term accepts its own pending state."""
        return tuple(
            term.accept(term_state, term_pending)
            for term, term_state, term_pending in zip(
                self.terms, state, pending, strict=True
            )
        )

    def _combine(self, results: list[tuple[float, Any]]) -> tuple[float, Any]:
        score = sum(
            w * value for (value, _), w in zip(results, self.weights, strict=True)
        )
        return score, tuple(term_state for _, term_state in results)


@dataclass(frozen=True)
class TreeSearchResult:
    """Outcome of an MCMC run.

    Attributes:
        best_tree: the highest log-posterior tree visited.
        best_log_posterior: its ``score + log_prior`` (untempered).
        final_tree: the chain's last tree.
        final_log_posterior: its log-posterior.
        trace: log-posterior of the current tree after every ``thin``-th
            iteration.
        samples: the current tree's ``(parent, mutation_node)`` arrays at the
            same iterations (kept as arrays, not ``Tree`` objects, to save
            memory).
        variant_names: the trees' mutation names, to rebuild samples.
        proposed: number of proposals per move.
        accepted: number of accepted proposals per move.
    """

    best_tree: Tree
    best_log_posterior: float
    final_tree: Tree
    final_log_posterior: float
    trace: np.ndarray
    samples: list[tuple[np.ndarray, np.ndarray]]
    variant_names: tuple[str, ...]
    proposed: dict[str, int] = field(default_factory=dict)
    accepted: dict[str, int] = field(default_factory=dict)

    def sample_trees(self) -> list[Tree]:
        """The samples rebuilt as ``Tree`` objects."""
        return [
            Tree(
                parent=parent,
                mutation_node=mutation_node,
                variant_names=self.variant_names,
            )
            for parent, mutation_node in self.samples
        ]

    def acceptance_rate(self, move_name: str) -> float:
        """Accepted over proposed for one move (0 if never proposed)."""
        proposed = self.proposed.get(move_name, 0)
        return self.accepted.get(move_name, 0) / proposed if proposed else 0.0


@dataclass(frozen=True)
class MutationTreeMCMC:
    """Metropolis-Hastings over trees.

    Attributes:
        score: the target's log-likelihood-like score.
        moves: the proposal mechanism; its proposals carry the complete
            Hastings correction.
        n_iterations: number of proposals.
        prior: the tree prior (``UniformTreePrior()`` by default).
        thin: record the trace and samples every ``thin`` iterations.
        temperature: the score is divided by it (1 = the posterior; > 1
            flattens it).

    Raises:
        ValueError: if ``n_iterations`` is negative, ``thin`` below 1, or the
            temperature not positive and finite.
    """

    score: TreeScore
    moves: MoveSet
    n_iterations: int
    prior: TreePrior = field(default_factory=UniformTreePrior)
    thin: int = 1
    temperature: float = 1.0

    def __post_init__(self) -> None:
        """Check the settings."""
        if self.n_iterations < 0:
            raise ValueError(f"n_iterations must be >= 0, got {self.n_iterations}.")
        if self.thin < 1:
            raise ValueError(f"thin must be >= 1, got {self.thin}.")
        if not (math.isfinite(self.temperature) and self.temperature > 0):
            raise ValueError(
                f"temperature must be positive and finite, got {self.temperature}."
            )

    def log_acceptance_ratio(
        self,
        *,
        score_old: float,
        score_new: float,
        log_prior_old: float,
        log_prior_new: float,
        log_hastings: float,
    ) -> float:
        """``(score_new - score_old) / T + (log_prior_new - log_prior_old) +
        log_hastings``."""
        return (
            (score_new - score_old) / self.temperature
            + (log_prior_new - log_prior_old)
            + log_hastings
        )

    def run(self, initial_tree: Tree, *, rng: np.random.Generator) -> TreeSearchResult:
        """Run the chain from ``initial_tree``.

        Raises:
            ValueError: if the prior rules out ``initial_tree`` (log prior not
                finite), since the chain couldn't leave it correctly.
        """
        tree = initial_tree
        log_prior = self.prior.log_prior(tree)
        if not math.isfinite(log_prior):
            raise ValueError(
                f"The prior rules out the initial tree (log prior {log_prior}); "
                "start from a tree it allows."
            )
        score, state = self.score.initial(tree)
        best_tree, best = tree, score + log_prior
        trace: list[float] = []
        samples: list[tuple[np.ndarray, np.ndarray]] = []
        proposed: Counter[str] = Counter()
        accepted: Counter[str] = Counter()

        for iteration in range(1, self.n_iterations + 1):
            proposal = self.moves.propose(tree, rng)
            proposed[proposal.move_name] += 1
            if proposal.log_hastings > -math.inf:
                new_score, new_state = self.score.updated(state, proposal)
                new_log_prior = self.prior.log_prior(proposal.tree)
                log_alpha = self.log_acceptance_ratio(
                    score_old=score,
                    score_new=new_score,
                    log_prior_old=log_prior,
                    log_prior_new=new_log_prior,
                    log_hastings=proposal.log_hastings,
                )
                if log_alpha >= 0 or rng.random() < math.exp(log_alpha):
                    tree, score, log_prior = proposal.tree, new_score, new_log_prior
                    state = self.score.accept(state, new_state)
                    accepted[proposal.move_name] += 1
                    if score + log_prior > best:
                        best_tree, best = tree, score + log_prior
            if iteration % self.thin == 0:
                trace.append(score + log_prior)
                samples.append((tree.parent, tree.mutation_node))

        return TreeSearchResult(
            best_tree=best_tree,
            best_log_posterior=best,
            final_tree=tree,
            final_log_posterior=score + log_prior,
            trace=np.array(trace),
            samples=samples,
            variant_names=initial_tree.variant_names,
            proposed=dict(proposed),
            accepted=dict(accepted),
        )
