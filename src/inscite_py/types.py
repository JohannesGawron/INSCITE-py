"""Shared data types for INSCITE-py.

``ClonalEvolutionData`` is the contract between data sources (real CAPP-seq
preprocessing, simulated data) and model code (inference, plotting): both
``inscite_py.data`` and ``inscite_py.model.simulate`` produce it, and
``inscite_py.model.inference`` only ever consumes it. Nothing in this module
does I/O or plotting.

It's split into two independently-meaningful pieces:

- ``ObservedReads``: longitudinal read counts. Always fixed, however the
  clonal structure was obtained.
- ``ClonalStructure``: a clonal genotype (which clones exist, what they
  carry). Fixed input today; a future mode may instead derive this from raw
  scDNA-seq data plus a candidate mutation tree, recomputing it as a search
  proposes different trees, while ``ObservedReads`` stays untouched.

``ClonalEvolutionData`` bundles one of each, reconciling their variant sets
against each other exactly once, at construction — not something a caller
(e.g. a future tree-search loop) needs to redo per iteration.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import polars as pl

_VARIANT_COL = "variant"


def compute_vafs(depths: pl.DataFrame, supporting_reads: pl.DataFrame) -> pl.DataFrame:
    """Elementwise `supporting_reads / depths`, safe against zero depth.

    Args:
        depths: `variant` column plus one column per time point.
        supporting_reads: Identical columns to `depths`, in the same order.

    Returns:
        pl.DataFrame: Same columns as `depths`; NaN wherever depth is 0.
    """
    if depths.columns != supporting_reads.columns:
        raise ValueError(
            f"depths and supporting_reads must have identical columns, got {depths.columns} and {supporting_reads.columns}"
        )

    timepoint_columns = [c for c in depths.columns if c != _VARIANT_COL]
    depths_arr = depths.select(timepoint_columns).to_numpy()
    supporting_arr = supporting_reads.select(timepoint_columns).to_numpy()
    depths_safe = np.where(depths_arr == 0, 1, depths_arr)
    vafs_arr = np.where(depths_arr > 0, supporting_arr / depths_safe, np.nan)

    return pl.DataFrame(vafs_arr, schema=timepoint_columns).insert_column(0, depths[_VARIANT_COL])


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservedReads:
    """Longitudinal read counts, independent of any clonal structure.

    Attributes:
        depths: `variant` column plus one column per time point.
        supporting_reads: Alt-allele supporting reads. Same columns as `depths`, in the same order.
        vafs: Observed variant allele frequencies. Same columns as `depths`, in the same order.
        pseudotime_points: Time coordinate of each non-`variant` column, in order. Shape (n_timepoints,).
    """

    depths: pl.DataFrame
    supporting_reads: pl.DataFrame
    vafs: pl.DataFrame
    pseudotime_points: jnp.ndarray

    def __post_init__(self) -> None:
        if _VARIANT_COL not in self.depths.columns:
            raise ValueError(f"depths must contain a '{_VARIANT_COL}' column")

        for name, df in (("supporting_reads", self.supporting_reads), ("vafs", self.vafs)):
            if df.columns != self.depths.columns:
                raise ValueError(
                    f"{name} must have identical columns to depths, got {df.columns} and {self.depths.columns}"
                )
            if df[_VARIANT_COL].to_list() != self.depths[_VARIANT_COL].to_list():
                raise ValueError(f"{name} must list the same variants in the same order as depths")

        n_timepoints = len(self.depths.columns) - 1
        if self.pseudotime_points.shape != (n_timepoints,):
            raise ValueError(
                f"pseudotime_points must have shape ({n_timepoints},) to match the time axis of "
                f"depths/supporting_reads/vafs, got {self.pseudotime_points.shape}"
            )

    @property
    def n_variants(self) -> int:
        return self.depths.shape[0]

    @property
    def n_timepoints(self) -> int:
        return self.depths.shape[1] - 1

    @property
    def variant_names(self) -> list[str]:
        return self.depths[_VARIANT_COL].to_list()

    @classmethod
    def from_csv(
        cls,
        *,
        depths_path: str | Path,
        supporting_reads_path: str | Path,
        pseudotime_points: Sequence[float],
    ) -> "ObservedReads":
        """Read depths and supporting reads from two CSV files; `vafs` is computed, not read.

        Args:
            depths_path: CSV with a `variant` column plus one column per time point.
            supporting_reads_path: CSV, same shape as `depths_path`.
            pseudotime_points: Time coordinate for each non-`variant` column of the CSVs, in order.
        """
        depths = pl.read_csv(depths_path)
        supporting_reads = pl.read_csv(supporting_reads_path)
        return cls(
            depths=depths,
            supporting_reads=supporting_reads,
            vafs=compute_vafs(depths, supporting_reads),
            pseudotime_points=jnp.array(pseudotime_points),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ClonalStructure:
    """A clonal genotype: which clones exist, and what they carry.

    Fixed input in the current mode; a future mode may instead derive this from raw
    scDNA-seq data plus a candidate mutation tree, one instance per tree proposal.

    Attributes:
        alt_allele_matrix: `variant` column plus one column per clone.
        allele_count_matrix: Must list the exact same variants (rows, same order) and the
            exact same clones (columns, same names) as `alt_allele_matrix` — this is one
            genotype, so any mismatch is a construction error, not something to reconcile.
    """

    alt_allele_matrix: pl.DataFrame
    allele_count_matrix: pl.DataFrame

    def __post_init__(self) -> None:
        for name, matrix in (
            ("alt_allele_matrix", self.alt_allele_matrix),
            ("allele_count_matrix", self.allele_count_matrix),
        ):
            if _VARIANT_COL not in matrix.columns:
                raise ValueError(f"{name} must contain a '{_VARIANT_COL}' column")

        if self.alt_allele_matrix.columns != self.allele_count_matrix.columns:
            raise ValueError(
                "alt_allele_matrix and allele_count_matrix must have identical columns, got "
                f"{self.alt_allele_matrix.columns} and {self.allele_count_matrix.columns}"
            )
        if self.alt_allele_matrix[_VARIANT_COL].to_list() != self.allele_count_matrix[_VARIANT_COL].to_list():
            raise ValueError("alt_allele_matrix and allele_count_matrix must list the same variants in the same order")

    @property
    def n_clones(self) -> int:
        return self.allele_count_matrix.shape[1] - 1

    @property
    def variant_names(self) -> list[str]:
        return self.alt_allele_matrix[_VARIANT_COL].to_list()

    @classmethod
    def from_csv(
        cls,
        *,
        alt_allele_matrix_path: str | Path,
        allele_count_matrix_path: str | Path,
    ) -> "ClonalStructure":
        """Read alt-allele and total-allele-count matrices from two CSV files.

        Args:
            alt_allele_matrix_path: CSV with a `variant` column plus one column per clone.
            allele_count_matrix_path: CSV, same shape as `alt_allele_matrix_path`.
        """
        return cls(
            alt_allele_matrix=pl.read_csv(alt_allele_matrix_path),
            allele_count_matrix=pl.read_csv(allele_count_matrix_path),
        )


def reconcile_variants(reads: ObservedReads, structure: ClonalStructure) -> tuple[ObservedReads, ClonalStructure]:
    """Restrict `reads` and `structure` to their shared variants, in a common (sorted) order.

    `reads` and `structure` are typically produced independently and may not cover the same
    variants; anything not shared by both is dropped, with a warning. This is a one-time
    setup operation — used by `ClonalEvolutionData.__post_init__` — not something to repeat
    every time a new `ClonalStructure` is derived later (e.g. from successive mutation-tree
    proposals in a search): the variant panel is fixed once here, and stays fixed for the
    life of whatever holds onto the resulting `ObservedReads`.

    Raises:
        ValueError: if `reads` and `structure` share no variants at all.
    """
    reads_variants = set(reads.variant_names)
    structure_variants = set(structure.variant_names)
    shared_variants = reads_variants & structure_variants
    if not shared_variants:
        raise ValueError("no variants are shared between the read-count data and the clonal structure")

    dropped_variants = (reads_variants | structure_variants) - shared_variants
    if dropped_variants:
        warnings.warn(
            f"Dropping {len(dropped_variants)} variant(s) not present in both the read-count data "
            f"and the clonal structure: {sorted(dropped_variants)}",
            stacklevel=2,
        )

    keep = pl.col(_VARIANT_COL).is_in(list(shared_variants))
    reads = ObservedReads(
        depths=reads.depths.filter(keep).sort(_VARIANT_COL),
        supporting_reads=reads.supporting_reads.filter(keep).sort(_VARIANT_COL),
        vafs=reads.vafs.filter(keep).sort(_VARIANT_COL),
        pseudotime_points=reads.pseudotime_points,
    )
    structure = ClonalStructure(
        alt_allele_matrix=structure.alt_allele_matrix.filter(keep).sort(_VARIANT_COL),
        allele_count_matrix=structure.allele_count_matrix.filter(keep).sort(_VARIANT_COL),
    )
    return reads, structure


@dataclass(frozen=True, slots=True, kw_only=True)
class ClonalEvolutionData:
    """A single longitudinal CAPP-seq + scDNA-seq dataset, real or simulated.

    Call `help(ClonalEvolutionData)` (or `help(ClonalEvolutionData.from_csv)`) to see this
    in a terminal or notebook — everything a caller needs is in this docstring.

    Bundles an `ObservedReads` and a `ClonalStructure`, reconciling their variant sets
    against each other exactly once, at construction (see `reconcile_variants`). This is a
    one-time event for the life of the object: `structure` may later be swapped out for a
    freshly-derived one (e.g. from a mutation-tree search) without redoing reconciliation,
    as long as the replacement is built over the same fixed variant panel established here.

    Attributes:
        reads: The longitudinal read counts (depths, supporting_reads, vafs, pseudotime_points).
        structure: The clonal genotype (alt_allele_matrix, allele_count_matrix).

    Example:
        >>> import polars as pl, jax.numpy as jnp
        >>> from inscite_py.types import ObservedReads, ClonalStructure, ClonalEvolutionData, compute_vafs
        >>> depths = pl.DataFrame({"variant": ["v1", "v2"], "t0": [50, 40], "t1": [55, 42]})
        >>> supporting_reads = pl.DataFrame({"variant": ["v1", "v2"], "t0": [5, 0], "t1": [8, 1]})
        >>> reads = ObservedReads(
        ...     depths=depths,
        ...     supporting_reads=supporting_reads,
        ...     vafs=compute_vafs(depths, supporting_reads),
        ...     pseudotime_points=jnp.array([0.0, 1.0]),
        ... )
        >>> structure = ClonalStructure(
        ...     alt_allele_matrix=pl.DataFrame({"variant": ["v1", "v2"], "clone_0": [0, 0], "clone_1": [1, 1]}),
        ...     allele_count_matrix=pl.DataFrame({"variant": ["v1", "v2"], "clone_0": [2, 2], "clone_1": [2, 2]}),
        ... )
        >>> data = ClonalEvolutionData(reads=reads, structure=structure)

    See also `ClonalEvolutionData.from_csv` to build this from four CSV files on disk.
    """

    reads: ObservedReads
    structure: ClonalStructure

    def __post_init__(self) -> None:
        reads, structure = reconcile_variants(self.reads, self.structure)
        object.__setattr__(self, "reads", reads)
        object.__setattr__(self, "structure", structure)

    @property
    def n_variants(self) -> int:
        return self.reads.n_variants

    @property
    def n_timepoints(self) -> int:
        return self.reads.n_timepoints

    @property
    def n_clones(self) -> int:
        return self.structure.n_clones

    @property
    def variant_names(self) -> list[str]:
        return self.structure.variant_names

    @classmethod
    def from_csv(
        cls,
        *,
        depths_path: str | Path,
        supporting_reads_path: str | Path,
        alt_allele_matrix_path: str | Path,
        allele_count_matrix_path: str | Path,
        pseudotime_points: Sequence[float],
    ) -> "ClonalEvolutionData":
        """Read a ClonalEvolutionData from four CSV files on disk.

        Call `help(ClonalEvolutionData.from_csv)` to see this in a terminal or notebook.

        Each CSV needs a `variant` column:

            depths_path               variant,<time_0>,<time_1>,...     sequencing depth per variant per time point
            supporting_reads_path     variant,<time_0>,<time_1>,...     alt-allele read counts, same columns as depths_path
            alt_allele_matrix_path    variant,<clone_0>,<clone_1>,...   alt-allele counts per clone (scDNA-seq)
            allele_count_matrix_path  same columns as alt_allele_matrix_path, total allele counts per clone

        `pseudotime_points` is passed directly as a plain list, not read from a file — one
        entry per non-`variant` column of depths_path/supporting_reads_path, in the order
        those columns appear in the CSV. `vafs` isn't a file either — it's computed
        automatically as supporting_reads / depths.

        Same rules as `ClonalEvolutionData` itself (see `help(ClonalEvolutionData)`):
            - alt_allele_matrix_path and allele_count_matrix_path must list the exact same
              variants (rows) and the exact same clones (columns), or this raises ValueError.
            - depths_path/supporting_reads_path may list a different set of variants than the
              allele matrices; anything not shared by both is dropped, with a warning.

        Example CSV files:
            depths.csv:                        supporting_reads.csv:
              variant,t0,t1                       variant,t0,t1
              v1,50,55                             v1,5,8
              v2,40,42                             v2,0,1

            alt_allele_matrix.csv:              allele_count_matrix.csv:
              variant,clone_0,clone_1             variant,clone_0,clone_1
              v1,0,1                               v1,2,2
              v2,0,1                               v2,2,2

        Usage:
            >>> from inscite_py.types import ClonalEvolutionData
            >>> data = ClonalEvolutionData.from_csv(
            ...     depths_path="depths.csv",
            ...     supporting_reads_path="supporting_reads.csv",
            ...     alt_allele_matrix_path="alt_allele_matrix.csv",
            ...     allele_count_matrix_path="allele_count_matrix.csv",
            ...     pseudotime_points=[0.0, 1.0],
            ... )

        Args:
            depths_path: CSV with a `variant` column plus one column per time point.
            supporting_reads_path: CSV, same shape as `depths_path`.
            alt_allele_matrix_path: CSV with a `variant` column plus one column per clone.
            allele_count_matrix_path: CSV, same shape as `alt_allele_matrix_path`.
            pseudotime_points: Time coordinate for each non-`variant` column of the
                depths/supporting-reads CSVs, in order.
        """
        return cls(
            reads=ObservedReads.from_csv(
                depths_path=depths_path,
                supporting_reads_path=supporting_reads_path,
                pseudotime_points=pseudotime_points,
            ),
            structure=ClonalStructure.from_csv(
                alt_allele_matrix_path=alt_allele_matrix_path,
                allele_count_matrix_path=allele_count_matrix_path,
            ),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SimulationGroundTruth:
    """The latent state used to generate a `ClonalEvolutionData` in a simulation study.

    This has no counterpart for real data, so it is never a field of
    `ClonalEvolutionData` itself; it is only produced alongside it by
    `inscite_py.model.simulate`, to score inference results against.

    Attributes:
        relative_fitness: Fitness of clones 1..n_clones-1 relative to clone 0 (the reference clone, fitness 1.0). Shape (n_clones - 1,).
        clone_first_appearance: Discretized time step at which each clone first appears. Shape (n_clones,).
        clonal_fractions: True clonal fractions at every discretized time step (resolution steps per pseudotime unit). Shape (n_clones, n_steps).
        resolution: Number of discretized time steps per pseudotime unit in `clonal_fractions`.
    """

    relative_fitness: jnp.ndarray
    clone_first_appearance: jnp.ndarray
    clonal_fractions: jnp.ndarray
    resolution: int

    def __post_init__(self) -> None:
        n_clones = self.relative_fitness.shape[0] + 1
        if self.clone_first_appearance.shape != (n_clones,):
            raise ValueError(
                f"clone_first_appearance must have shape ({n_clones},) given "
                f"{self.relative_fitness.shape[0]} relative_fitness values, got {self.clone_first_appearance.shape}"
            )
        if self.clonal_fractions.shape[0] != n_clones:
            raise ValueError(
                f"clonal_fractions must have {n_clones} rows (one per clone), got {self.clonal_fractions.shape[0]}"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class SimulatedClonalEvolution:
    """The output of a simulation run: observed data plus the ground truth that generated it."""

    data: ClonalEvolutionData
    ground_truth: SimulationGroundTruth
