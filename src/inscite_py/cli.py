"""User-facing statsmodels-style front-end for fitting/simulating clonal evolution.

Usage (once the pieces below are implemented):

    model = ClonalEvolutionModel(capp_data, sc_data=sc_data, sequencing_depth_n=..., sequencing_depth_p=...)
    results = model.fit(initial_structure=..., n_iterations=2000)
    results.structure
    results.dynamics
    results.summary()
    results.plot()
    simulated = results.sample()

`ClonalEvolutionModel` takes data at construction (statsmodels convention) and stays
immutable; `.fit()` never mutates it, and returns a new, immutable `ClonalEvolutionResults`
instead of storing fitted state on `self` (unlike scikit-learn's mutate-in-place/trailing-
underscore convention) — consistent with every other class in this codebase.

This is a placeholder: it wires up the intended user-facing shape, but the pieces it
depends on don't exist yet — `ClonalDynamics`, `CellAssignment`, `StructureSample`,
`CappseqModel`, `SingleCellModel`, and `ClonalStructureSampler` are all still just
designed, not implemented. Type hints referencing them are deferred (see
`from __future__ import annotations` below) so this module is at least importable on
its own before those exist.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from inscite_py.types import CappseqData, ClonalStructure, SingleCellData


@dataclass(frozen=True)
class Inscite:
    """Configuration + data for fitting a clonal evolution model.

    Immutable and reusable: construct once, call `fit()` as many times as you like
    (e.g. with different `initial_structure`/`n_iterations`) without it ever changing.

    Attributes:
        capp_data: Observed longitudinal CAPP-seq reads.
        sc_data: Optional per-cell scDNA-seq data. If `None`, `fit()` only uses the
            CAPP-seq likelihood; if provided, the single-cell likelihood is added too.
        sequencing_depth_n: Negative-binomial `n` parameter for the CAPP-seq depth model
            (used by `CappseqModel.sample`, not by likelihood/fit — depths are observed).
        sequencing_depth_p: Negative-binomial `p` parameter for the CAPP-seq depth model.
    """

    capp_data: CappseqData
    sequencing_depth_n: float
    sequencing_depth_p: float
    sc_data: SingleCellData | None = None

    def fit(
        self, *, initial_structure: ClonalStructure, n_iterations: int, rng=None
    ) -> "ClonalEvolutionResults":
        """Run Metropolis-Hastings over clonal structures, nested MLE-fitting dynamics
        parameters at each proposal, evaluated against `capp_data` and (if present)
        `sc_data`.

        Args:
            initial_structure: Starting point for the MH chain.
            n_iterations: Number of MH iterations to run.
            rng: Source of randomness.

        Returns:
            ClonalEvolutionResults: the full trace, plus convenience accessors.
        """
        raise NotImplementedError(
            "Needs CappseqModel, SingleCellModel, and ClonalStructureSampler — not yet implemented."
        )


@dataclass(frozen=True)
class ClonalEvolution:
    """The outcome of `ClonalEvolutionModel.fit()`: an immutable snapshot, not a live
    reference back to the model's internals.

    Attributes:
        trace: One `StructureSample` (structure, dynamics, log_likelihood) per MH
            iteration, in order.
        model: The `ClonalEvolutionModel` that produced this trace — kept so `sample()`
            can reuse its data/hyperparameters without the caller repeating them.
    """

    trace: Sequence["StructureSample"] = field(repr=False)
    model: ClonalEvolutionModel

    @property
    def structure(self) -> ClonalStructure:
        """The best (highest-log_likelihood, or final) sampled `ClonalStructure`."""
        return max(self.trace, key=lambda sample: sample.log_likelihood).structure

    @property
    def dynamics(self) -> "ClonalDynamics":
        """The `ClonalDynamics` fit alongside `structure`."""
        return max(self.trace, key=lambda sample: sample.log_likelihood).dynamics

    @property
    def log_likelihood(self) -> float:
        """The log-likelihood of `structure`/`dynamics`."""
        return max(sample.log_likelihood for sample in self.trace)

    def sample(self, *, rng=None) -> CappseqData:
        """Simulate CAPP-seq data from the fitted `structure`/`dynamics`."""
        raise NotImplementedError("Needs CappseqModel.sample — not yet implemented.")

    def summary(self) -> None:
        """Print a human-readable report of the fit. Delegates to a formatting
        function rather than building the report inline here."""
        raise NotImplementedError("Formatting/reporting not yet designed.")

    def plot(self, **kwargs) -> None:
        """Plot the fit. Delegates to `inscite_py.model.plot_fish` (or a sibling
        module) rather than plotting inline — this class stays a thin dispatcher."""
        raise NotImplementedError("Delegates to plot_fish.py once that hookup exists.")
