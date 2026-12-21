"""User-facing statsmodels-style front-end for fitting clonal evolution dynamics.

Usage:

    model = Inscite(capp_data, structure)
    # or, propagating CappseqData/ClonalStructure's own constructors:
    model = Inscite.from_csv(
        capp_total_alleles_path=..., capp_variant_alleles_path=...,
        structure_total_alleles_path=..., structure_variant_alleles_path=...,
    )
    results = model.fit(
        mode="dependent", fix_initial_timepoint=True, clone_first_appearance=...
    )
    results.clonal_evolution.relative_fitness
    results.neg_log_likelihood

`Inscite` takes data at construction (statsmodels convention) and stays immutable;
`.fit()` never mutates it, and returns a new, immutable `InsciteResults` instead of
storing fitted state on `self` (unlike scikit-learn's mutate-in-place/trailing-
underscore convention) — consistent with every other class in this codebase.

`.fit()` delegates directly to `CappseqModel.fit()` for a *fixed* `structure`.
Searching over the structure itself is not part of `Inscite` yet, but it works
through the lower-level API: `SingleCellModel.search_tree(..., capp_data=...)` runs
the tree search (`tree_search.MutationTreeMCMC`) on the single-cell and the CAPP-seq
data jointly. Each proposed tree is scored by its single-cell log-likelihood plus its
CAPP-seq log-likelihood maximised over free clone fractions per time point
(`tree_search.CappseqTreeScore`), without a growth model. `tree_structure.TreeToStructure`
then turns the chosen tree into a `ClonalStructure` whose dynamics `.fit()` (or
`CappseqModel.fit()`) can fit. A front-end for this belongs behind a separate method
(e.g. `search_structure`), rather than overloading `.fit()`'s signature for a mode it
can't run.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import pandas as pd
import polars as pl
from scipy.optimize import OptimizeResult

from inscite_py.model import CappseqModel
from inscite_py.types import (
    CappseqData,
    ClonalEvolution,
    ClonalStructure,
    SingleCellData,
)


@dataclass(frozen=True)
class Inscite:
    """Configuration + data for fitting clonal evolution dynamics against a fixed
    clonal structure.

    Immutable and reusable: construct once, call `fit()` as many times as you like
    (e.g. with different `mode`/`fix_initial_timepoint`) without it ever changing.

    Attributes:
        capp_data: Observed longitudinal CAPP-seq reads.
        structure: The (fixed) clonal genotype to fit dynamics against.
        sc_data: Optional per-cell scDNA-seq data. Not used by `fit()`; reserved for
            the planned `search_structure` front-end of the joint tree search
            (available now as `SingleCellModel.search_tree(..., capp_data=...)`).
        sequencing_depth_n: Negative-binomial `n` parameter for the CAPP-seq depth model
            (for a future `.sample()`, not used by `fit()` — depths are observed).
        sequencing_depth_p: Negative-binomial `p` parameter for the CAPP-seq depth model.
    """

    capp_data: CappseqData
    structure: ClonalStructure
    sc_data: SingleCellData | None = None
    sequencing_depth_n: float | None = None
    sequencing_depth_p: float | None = None

    @classmethod
    def from_matrices(
        cls,
        *,
        capp_total_alleles: pl.DataFrame | pd.DataFrame,
        capp_variant_alleles: pl.DataFrame | pd.DataFrame,
        structure_total_alleles: pl.DataFrame | pd.DataFrame,
        structure_variant_alleles: pl.DataFrame | pd.DataFrame,
        reference_genome: str = "hg19",
        **kwargs,
    ) -> Inscite:
        """Construct directly from CAPP-seq + structure matrices, propagating
        `CappseqData.from_matrices`/`ClonalStructure.from_matrices`.

        Args:
            capp_total_alleles/capp_variant_alleles: Forwarded to `CappseqData.from_matrices`.
            structure_total_alleles/structure_variant_alleles: Forwarded to
                `ClonalStructure.from_matrices`.
            reference_genome: Shared reference genome for both.
            **kwargs: Forwarded to `Inscite`'s constructor (e.g. `sc_data`).
        """
        return cls(
            capp_data=CappseqData.from_matrices(
                total_alleles=capp_total_alleles,
                variant_alleles=capp_variant_alleles,
                reference_genome=reference_genome,
            ),
            structure=ClonalStructure.from_matrices(
                total_alleles=structure_total_alleles,
                variant_alleles=structure_variant_alleles,
                reference_genome=reference_genome,
            ),
            **kwargs,
        )

    @classmethod
    def from_csv(
        cls,
        *,
        capp_total_alleles_path: str,
        capp_variant_alleles_path: str,
        structure_total_alleles_path: str,
        structure_variant_alleles_path: str,
        reference_genome: str = "hg19",
        **kwargs,
    ) -> Inscite:
        """Construct directly from CAPP-seq + structure CSVs, propagating
        `CappseqData.from_csv`/`ClonalStructure.from_csv`.

        Args:
            capp_total_alleles_path/capp_variant_alleles_path: Forwarded to
                `CappseqData.from_csv`.
            structure_total_alleles_path/structure_variant_alleles_path: Forwarded to
                `ClonalStructure.from_csv`.
            reference_genome: Shared reference genome for both.
            **kwargs: Forwarded to `Inscite`'s constructor (e.g. `sc_data`).
        """
        return cls(
            capp_data=CappseqData.from_csv(
                total_alleles_path=capp_total_alleles_path,
                variant_alleles_path=capp_variant_alleles_path,
                reference_genome=reference_genome,
            ),
            structure=ClonalStructure.from_csv(
                total_alleles_path=structure_total_alleles_path,
                variant_alleles_path=structure_variant_alleles_path,
                reference_genome=reference_genome,
            ),
            **kwargs,
        )

    @classmethod
    def from_h5ad(
        cls, *, capp_h5ad_path: str, structure_h5ad_path: str, **kwargs
    ) -> Inscite:
        """Construct directly from CAPP-seq + structure H5AD files, propagating
        `CappseqData.from_h5ad`/`ClonalStructure.from_h5ad`.

        Args:
            capp_h5ad_path: Forwarded to `CappseqData.from_h5ad`.
            structure_h5ad_path: Forwarded to `ClonalStructure.from_h5ad`.
            **kwargs: Forwarded to `Inscite`'s constructor (e.g. `sc_data`).
        """
        return cls(
            capp_data=CappseqData.from_h5ad(capp_h5ad_path),
            structure=ClonalStructure.from_h5ad(structure_h5ad_path),
            **kwargs,
        )

    def fit(
        self,
        *,
        mode: str = "independent",
        fix_initial_timepoint: bool = False,
        n_restarts: int = 10,
        random_seed: int | None = None,
        clone_first_appearance: jnp.ndarray | None = None,
    ) -> InsciteResults:
        """Fit clonal dynamics to `capp_data`'s observed reads, against `structure`
        (fixed). Delegates to `CappseqModel.fit` — see its docstring for `mode`/
        `fix_initial_timepoint`'s exact meaning.

        Args:
            mode: `"independent"` or `"dependent"` (see `CappseqModel.fit`).
            fix_initial_timepoint: See `CappseqModel.fit`.
            n_restarts: Number of random restarts (see `CappseqModel.fit`).
            random_seed: Random seed for the restarts.
            clone_first_appearance: `mode="dependent"` only, required there: each
                clone's first-appearance pseudotime (see `CappseqModel.fit`).
                Computing it here for a structure without a tree isn't
                implemented; without it the dependent fit raises
                `NotImplementedError`.

        Returns:
            An immutable `InsciteResults` snapshot of this fit.
        """
        clonal_evolution, optimize_result = CappseqModel(
            self.capp_data, self.structure
        ).fit(
            mode=mode,
            fix_initial_timepoint=fix_initial_timepoint,
            n_restarts=n_restarts,
            random_seed=random_seed,
            clone_first_appearance=clone_first_appearance,
        )
        return InsciteResults(
            model=self,
            clonal_evolution=clonal_evolution,
            optimize_result=optimize_result,
        )


@dataclass(frozen=True)
class InsciteResults:
    """Immutable snapshot of an `Inscite.fit()` call — not a live reference back into
    the model or the optimizer.

    Attributes:
        model: The `Inscite` that produced this fit.
        clonal_evolution: The fitted parameters — only the fields the fit's `mode`/
            `fix_initial_timepoint` combination actually fits are set, the rest are
            `None` (see `ClonalEvolution`'s docstring).
        optimize_result: The raw `scipy.optimize.OptimizeResult`, kept for diagnostics
            (`.success`, `.message`, `.nit`, ...).
    """

    model: Inscite
    clonal_evolution: ClonalEvolution
    optimize_result: OptimizeResult

    @property
    def neg_log_likelihood(self) -> float:
        """The fitted negative log-likelihood — `optimize_result.fun`."""
        return float(self.optimize_result.fun)

    def summary(self) -> None:
        """Print a human-readable report of the fit. Delegates to a formatting
        function rather than building the report inline here."""
        raise NotImplementedError("Formatting/reporting not yet designed.")

    def plot(self, **kwargs) -> None:
        """Plot the fit. Not wired up yet — once implemented, should delegate to
        `self.clonal_evolution.plot_fish(**kwargs)` rather than plotting inline, so this
        class stays a thin dispatcher."""
        raise NotImplementedError("Not yet wired up to ClonalEvolution.plot_fish.")
