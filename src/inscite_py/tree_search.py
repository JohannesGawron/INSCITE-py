"""MCMC over trees: tree priors, tree scores and the sampler.

``MutationTreeMCMC`` runs Metropolis-Hastings over ``Tree`` objects. Each
iteration it asks a ``MoveSet`` for a proposal (which carries the complete
Hastings correction, ``Proposal.log_hastings``) and accepts it with

``log alpha = (score_new - score_old) / T + (log_prior_new - log_prior_old) + log_hastings``,

so the chain's stationary distribution is proportional to
``exp(score / T + log_prior)``. The score is the log-likelihood-like target
(``SingleCellTreeScore``; ``CappseqTreeScore`` is a stub for the CAPP-seq term;
``CombinedScore`` adds weighted terms); the prior is a ``TreePrior``
(``UniformTreePrior`` for now). Scores may keep state for incremental updates.
"""

import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from inscite_py.sc_likelihood import SingleCellLikelihood
from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet, Proposal

__all__ = [
    "CappseqTreeScore",
    "CombinedScore",
    "MutationTreeMCMC",
    "SingleCellTreeScore",
    "TreePrior",
    "TreeScore",
    "TreeSearchResult",
    "UniformTreePrior",
]


class TreePrior(ABC):
    """Log prior probability of a tree (up to a constant)."""

    @abstractmethod
    def log_prior(self, tree: Tree) -> float:
        """The tree's log prior."""


class UniformTreePrior(TreePrior):
    """All trees equally likely: 0. With dimension-changing moves a node-count
    term (including the label-multiplicity correction) becomes necessary."""

    def log_prior(self, tree: Tree) -> float:
        """Always 0."""
        return 0.0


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


class CappseqTreeScore(TreeScore):
    """Hook for scoring a tree on longitudinal CAPP-seq data. Not implemented.

    Intended design: convert the tree to a ``ClonalStructure`` (Step 4), fit
    ``CappseqModel(...).fit(mode="dependent")`` on the CAPP-seq data, and score
    the tree by the fit's negative objective. Combine it with the single-cell
    score through ``CombinedScore``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("CappseqTreeScore is not implemented yet.")

    def __call__(self, tree: Tree) -> float:
        """Not implemented."""
        raise NotImplementedError("CappseqTreeScore is not implemented yet.")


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
        """Run the chain from ``initial_tree``."""
        tree = initial_tree
        score, state = self.score.initial(tree)
        log_prior = self.prior.log_prior(tree)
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
                if log_alpha >= 0 or math.log(rng.random()) < log_alpha:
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
