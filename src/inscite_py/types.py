"""Shared data types for INSCITE-py.

``ClonalEvolutionData`` is the contract between data sources (real CAPP-seq
preprocessing, simulated data) and model code (inference, plotting): both
``inscite_py.data`` and ``inscite_py.model.simulate`` produce it, and
``inscite_py.model.inference`` only ever consumes it. Nothing in this module
does I/O or plotting.

It's split into two independently-meaningful pieces:

- ``CappseqData``: longitudinal read counts. Always fixed, however the
  clonal structure was obtained.
- ``ClonalStructure``: a clonal genotype (which clones exist, what they
  carry). Fixed input today; a future mode may instead derive this from raw
  scDNA-seq data plus a candidate mutation tree, recomputing it as a search
  proposes different trees, while ``CappseqData`` stays untouched.

``ClonalEvolutionData`` bundles one of each, reconciling their variant sets
against each other exactly once, at construction — not something a caller
(e.g. a future tree-search loop) needs to redo per iteration.
"""

import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self

import anndata as ad
import jax.numpy as jnp
import numpy as np
import pandas as pd
import polars as pl

_VARIANT_COL = "variant"

# Layers (VariantData._verify_ann_data_integrity, _compute_vafs, every from_matrices)
_LAYER_TOTAL_ALLELES = "total_alleles"
_LAYER_VARIANT_ALLELES = "variant_alleles"

# uns entry (VariantData._verify_ann_data_integrity, every from_matrices)
_UNS_REFERENCE_GENOME = "reference_genome"

# var columns produced by _expand_variant_annotation
_VAR_CHR_COL = "chr"
_VAR_POS_COL = "pos"
_VAR_REF_COL = "ref"
_VAR_ALT_COL = "alt"

# per-subclass obs/row-id columns
_OBS_PSEUDOTIME_COL = "pseudotime_points"        # CappseqData
_OBS_CELL_ID_COL = "cell_ids"                    # SingleCellData
_OBS_CELL_ASSIGNMENT_COL = "cell_assignment"     # SingleCellData
_OBS_CLONE_ID_COL = "clone_ids"                  # ClonalStructure
_OBS_RELATIVE_PROPORTION_COL = "relative_proportions"  # ClonalStructure



# Coordinate-based variant identifier, e.g. "chr1:12345:A/G" — chromosome 1-22, X, Y, MT/M,
# a 1-based position, and ref/alt alleles (one or more bases each, indels included). Named
# groups let CappseqData.__post_init__ expand `chr`/`pos`/`ref`/`alt` into `var` columns.
_VARIANT_ID_PATTERN = re.compile(
    r"^chr(?P<chr>[1-9]|1\d|2[0-2]|X|Y|MT?)\:(?P<pos>\d+)\:(?P<ref>[ACGTN]+)/(?P<alt>[ACGTN]+)$", re.IGNORECASE
)


def anndata_matrix_to_polars(adata: ad.AnnData, *, matrix: str = "X", row_id_col: str = "row_id") -> pl.DataFrame:
    """Convert one of an AnnData's matrices (`X` or a named layer) to a polars DataFrame.

    Assumes `matrix` is dense (a plain array, not a scipy sparse matrix) — true of
    every `X`/layer this module builds, but not guaranteed for an arbitrary `.h5ad`
    loaded from elsewhere.

    Args:
        adata: The AnnData object.
        matrix: `"X"` for `adata.X`, or a key into `adata.layers`.
        row_id_col: Name of the leading column holding `adata.obs_names`.

    Returns:
        pl.DataFrame: `row_id_col` plus one column per `adata.var_names`.
    """
    array = adata.X if matrix == "X" else adata.layers[matrix]
    # pl.DataFrame(array, schema=...) reads the raw memory buffer assuming C (row-major)
    # order; a Fortran-ordered (column-major) array — which pandas.DataFrame.to_numpy()
    # commonly returns, since pandas stores columns as contiguous blocks — gets silently
    # misread as transposed, with no error. np.ascontiguousarray guards against this.
    df = pl.DataFrame(np.ascontiguousarray(array), schema=adata.var_names.tolist())
    return df.insert_column(0, pl.Series(row_id_col, adata.obs_names.tolist()))


@dataclass(frozen=True)
class VariantData:
    """Generic container for variant-level data (CAPP-seq, single-cell, or clone genotype),
    backed by an AnnData object with basic integrity checks enforced in `__post_init__`.

    Attributes:
        data: An AnnData object containing the data. `var_names` must be coordinate-based
            variant identifiers (`chr<chrom>:<pos>:<ref>/<alt>`, validated and expanded
            into `_VAR_CHR_COL`/`_VAR_POS_COL`/`_VAR_REF_COL`/`_VAR_ALT_COL` `var` columns
            by `_expand_variant_annotation`). Must have `_LAYER_TOTAL_ALLELES` and
            `_LAYER_VARIANT_ALLELES` layers and a `_UNS_REFERENCE_GENOME` entry in `uns`
            (checked by `_verify_ann_data_integrity`). `X` is overwritten by `_compute_vafs`
            with `_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`, elementwise.
    """

    data: ad.AnnData = field(repr=False)
    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = ()  # first column, if any, becomes the row index
    # override for subclasses

    def __post_init__(self) -> None:
        self._expand_variant_annotation()
        self._verify_ann_data_integrity()
        self._compute_vafs()
        self._verify_subclass_specific()
    
    def _expand_variant_annotation(self) -> None:
        """Validate `self.data.var_names` against `_VARIANT_ID_PATTERN` and expand them in
        place into four `var` columns: `_VAR_CHR_COL`, `_VAR_POS_COL` (int), `_VAR_REF_COL`,
        and `_VAR_ALT_COL`.

        Works on any AnnData whose `var_names` are coordinate-based variant identifiers
        (`chr<chrom>:<pos>:<ref>/<alt>`) — shared by `CappseqData`, `SingleCellData`, and
        `ClonalStructure`.

        Raises:
            ValueError: if any entry in `var_names` does not match the expected format.
        """
        matches = [_VARIANT_ID_PATTERN.match(v) for v in self.data.var_names]
        invalid_variants = [v for v, m in zip(self.data.var_names, matches) if m is None]
        if invalid_variants:
            raise ValueError(
                "var_names must follow the 'chr<chrom>:<pos>:<ref>/<alt>' coordinate "
                f"format (e.g. 'chr1:12345:A/G'), got invalid entries: {invalid_variants[:5]}"
            )

        self.data.var[_VAR_CHR_COL] = [m.group("chr") for m in matches]
        self.data.var[_VAR_POS_COL] = [int(m.group("pos")) for m in matches]
        self.data.var[_VAR_REF_COL] = [m.group("ref") for m in matches]
        self.data.var[_VAR_ALT_COL] = [m.group("alt") for m in matches]

    def _verify_ann_data_integrity(self) -> None:
        """Check that `self.data` has the expected structure: `_LAYER_TOTAL_ALLELES` and
        `_LAYER_VARIANT_ALLELES` layers, plus a `_UNS_REFERENCE_GENOME` entry in `uns`.

        Raises:
            ValueError: if any required layer or `uns` entry is missing.
        """
        required_layers = {_LAYER_VARIANT_ALLELES, _LAYER_TOTAL_ALLELES}
        missing_layers = required_layers - set(self.data.layers.keys())
        if missing_layers:
            raise ValueError(f"AnnData is missing required layers: {missing_layers}")

        if _UNS_REFERENCE_GENOME not in self.data.uns:
            raise ValueError(f"AnnData is missing required uns entry: '{_UNS_REFERENCE_GENOME}'")

    def _compute_vafs(self) -> None:
        """Elementwise `_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`, safe against zero.

        Mutates `self.data.X` in place with a 2D array of shape (n_obs, n_vars),
        matching `_LAYER_TOTAL_ALLELES`/`_LAYER_VARIANT_ALLELES`; NaN wherever
        `_LAYER_TOTAL_ALLELES` is 0.
        """
        variant_alleles = np.asarray(self.data.layers[_LAYER_VARIANT_ALLELES])
        total_alleles = np.asarray(self.data.layers[_LAYER_TOTAL_ALLELES])
        depths_safe = np.where(total_alleles == 0, 1, total_alleles)  # avoid division by zero
        self.data.X = np.where(total_alleles > 0, variant_alleles / depths_safe, np.nan)

    def _verify_subclass_specific(self) -> None:
        """Hook for subclasses to enforce additional integrity checks on `self.data`."""
        pass

    @property
    def n_variants(self) -> int:
        return self.data.n_vars

    @property
    def variant_names(self) -> Sequence[str]:
        return self.data.var_names

    @staticmethod
    def _normalize_matrix(df: pl.DataFrame | pd.DataFrame) -> pd.DataFrame: ## Ready to be extended when it turns out that a future data type needs different normalization rules.
        """Coerce a raw matrix input to a pandas DataFrame with row labels as the index.

        Handles the input variation `from_matrices` accepts: polars or pandas, and row
        annotations that are either already the index (pandas only) or a plain column.
        Overridable per subclass if a future data type needs different normalization
        rules (e.g. a different default row-label column).

        Args:
            df: A polars or pandas DataFrame.
        """
        if isinstance(df, pl.DataFrame):
            df = df.to_pandas()

        return df

    @classmethod
    def from_h5ad(cls, h5ad_path: str | Path) -> Self:
        """Read a Data object from an H5AD file on disk.

        Args:
            h5ad_path: Path to the H5AD file containing the variant data.
        """
        data = ad.read_h5ad(h5ad_path)
        return cls(data)

    @classmethod
    def _extract_obs(
        cls, total_alleles: pl.DataFrame | pd.DataFrame, variant_alleles: pl.DataFrame | pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Pop `cls._OBS_ID_COLUMNS` off `total_alleles`/`variant_alleles` and build `obs`
        from them; the first column (if any) also becomes the row index/`obs_names`.

        Every subclass configures this by setting `_OBS_ID_COLUMNS` — none need to
        override this method itself.
        """
        total_alleles = cls._normalize_matrix(total_alleles)
        variant_alleles = cls._normalize_matrix(variant_alleles)

        if not cls._OBS_ID_COLUMNS:
            return pd.DataFrame(index=total_alleles.index), total_alleles, variant_alleles

        missing = set(cls._OBS_ID_COLUMNS) - set(total_alleles.columns)
        if missing:
            raise ValueError(
                f"Input matrices `total_alleles` and `variant_alleles` must contain columns {sorted(missing)}."
            )

        obs_data = {}
        for col in cls._OBS_ID_COLUMNS:
            obs_data[col] = total_alleles.pop(col).to_numpy()
            variant_alleles.pop(col)

        obs = pd.DataFrame(obs_data, index=obs_data[cls._OBS_ID_COLUMNS[0]])
        return obs, total_alleles, variant_alleles
    

    @classmethod
    def from_matrices(
        cls, *, total_alleles: pl.DataFrame | pd.DataFrame, variant_alleles: pl.DataFrame | pd.DataFrame,
        reference_genome: str = "hg19",
    ) -> Self:
        obs, total_alleles, variant_alleles = cls._extract_obs(total_alleles, variant_alleles)
        annotated_data = ad.AnnData(
            X=None,
            var=pd.DataFrame(index=total_alleles.columns),
            layers={_LAYER_TOTAL_ALLELES: total_alleles.to_numpy(), _LAYER_VARIANT_ALLELES: variant_alleles.to_numpy()},
            obs=obs,
            uns={_UNS_REFERENCE_GENOME: reference_genome},
        )
        return cls(annotated_data)

    @classmethod
    def from_csv(cls, *, total_alleles_path: str | Path, variant_alleles_path: str | Path,
                 reference_genome: str = "hg19") -> Self:
        return cls.from_matrices(
            total_alleles=pl.read_csv(total_alleles_path),
            variant_alleles=pl.read_csv(variant_alleles_path),
            reference_genome=reference_genome,
        )


@dataclass(frozen=True)
class CappseqData(VariantData):
    """Longitudinal read counts, independent of any clonal structure.

    Attributes:
        data: An AnnData object containing the data.
            `var_names` are coordinate-based variant identifiers of the form
            `chr<chrom>:<pos>:<ref>/<alt>` (e.g. `chr1:12345:A/G`) — chromosome
            1-22, X, Y, or MT/M; a 1-based position; ref/alt allele blocks of one
            or more `A`/`C`/`G`/`T`/`N` bases each (indels included). Validated in
            `__post_init__`, which rejects any `var_names` entry not matching this
            format, then expands it into four `var` columns: `chr`, `pos` (int),
            `ref`, and `alt`.
            `_OBS_PSEUDOTIME_COL` is a required obs (row) annotation, one value per time
            point — checked in `__post_init__`.
            `_LAYER_TOTAL_ALLELES` and `_LAYER_VARIANT_ALLELES` are layers.
            `X` may be omitted at construction — `__post_init__` overwrites it with
            the variant allele frequency matrix (`_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`,
            elementwise, safe against zero depth).
    """
    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = (_OBS_PSEUDOTIME_COL,)  # row annotation column for CappseqData


    @property
    def n_cells(self) -> int:
        return self.data.n_obs

    def _verify_subclass_specific(self) -> None:
        """Check that `self.data` has the expected structure for CappseqData: a
        `_OBS_PSEUDOTIME_COL` column in `obs`.

        Raises:
            ValueError: if the required `obs` column is missing.
        """
        if _OBS_PSEUDOTIME_COL not in self.data.obs.columns:
            raise ValueError(f"data must contain a '{_OBS_PSEUDOTIME_COL}' column in obs. Please check your input data.")

   

@dataclass(frozen=True)
class SingleCellData(VariantData):
    """Per-cell scDNA-seq data, optional in a ClonalEvolutionData.

    Attributes:
        data: An AnnData object containing the data.
            `var_names` are coordinate-based variant identifiers of the form
            `chr<chrom>:<pos>:<ref>/<alt>` (e.g. `chr1:12345:A/G`) — chromosome
            1-22, X, Y, or MT/M; a 1-based position; ref/alt allele blocks of one
            or more `A`/`C`/`G`/`T`/`N` bases each (indels included). Validated in
            `__post_init__`, which rejects any `var_names` entry not matching this
            format, then expands it into four `var` columns: `chr`, `pos` (int),
            `ref`, and `alt`.
            `obs_names` are per-cell IDs (from a `_OBS_CELL_ID_COL` column at construction,
            see `from_matrices`) — `__post_init__` requires them to be non-empty and
            unique, one per cell.
            `_LAYER_TOTAL_ALLELES` and `_LAYER_VARIANT_ALLELES` are layers.
            `X` may be omitted at construction — `__post_init__` overwrites it with
            the variant allele frequency matrix (`_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`,
            elementwise, safe against zero depth).
    """
    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = (_OBS_CELL_ID_COL,)  # row annotation column for SingleCellData

    @property
    def n_cells(self) -> int:
        return self.data.n_obs

    @property       
    def cell_ids(self) -> list[str]:
        """Return the list of cell IDs from the obs DataFrame."""
        return self.data.obs_names.tolist()

    @property
    def cell_assignment(self) -> pd.Series:
        """Return the cell assignment as a pandas Series."""
        return self.data.obs.get(_OBS_CELL_ASSIGNMENT_COL, pd.Series(index=self.data.obs_names, dtype=str)) if _OBS_CELL_ASSIGNMENT_COL in self.data.obs.columns else None

    def _verify_subclass_specific(self) -> None:
        """Validate the cell identifiers in ``self.data.obs_names``.

        Cell identifiers must be non-empty and unique. They are exposed by
        :attr:`cell_ids` and are populated from the ``_OBS_CELL_ID_COL`` column when
        constructing an instance with :meth:`from_matrices`.

        Raises:
            ValueError: if ``obs_names`` is empty or contains duplicate names.
        """
        if len(self.data.obs_names) == 0:
                    raise ValueError(
                        "SingleCellData.data.obs_names must not be empty. Please check your input data."
                    )
        if not len(list(set(self.data.obs_names))) == self.n_cells:
                        raise ValueError("SingleCellData.data.obs_names must contain unique names for each cell")
    
    def set_cell_assignment(self, assignment: Mapping[str, str] | pd.Series) -> None:
        """Validate `assignment` covers exactly this instance's cells, then write it
        into `self.data.obs[_OBS_CELL_ASSIGNMENT_COL]`, in place.

        The one place all three assignment strategies converge — each produces a
        mapping, then calls this to apply it, so validation/application exists once.

        Raises:
            ValueError: if `assignment` is missing any of this instance's cells, or
                references cells that aren't in it.
        """
        assignment = pd.Series(assignment, dtype=str)
        cell_ids = set(self.data.obs_names)
        if missing := cell_ids - set(assignment.index):
            raise ValueError(f"assignment is missing {len(missing)} cell(s): {sorted(missing)[:5]}")
        if extra := set(assignment.index) - cell_ids:
            raise ValueError(f"assignment references {len(extra)} cell(s) not in this data: {sorted(extra)[:5]}")
        self.data.obs[_OBS_CELL_ASSIGNMENT_COL] = assignment.loc[self.data.obs_names].to_numpy()

    def assign_cells_randomly(self, clone_ids: Sequence[str], *, rng: np.random.Generator | None = None) -> None:
        """Uniformly-random cell -> clone assignment, applied via `set_cell_assignment`."""
        rng = rng if rng is not None else np.random.default_rng()
        labels = rng.choice(clone_ids, size=self.n_cells)
        self.set_cell_assignment(pd.Series(labels, index=self.data.obs_names))



@dataclass(frozen=True)
class ClonalStructure(VariantData):
    """A clonal genotype: ref/alt allele counts per variant, for each of a set of clones.

    Attributes:
        data: An AnnData object containing the data, one row (obs) per clone and one
            column (var) per variant.
            `var_names` are coordinate-based variant identifiers of the form
            `chr<chrom>:<pos>:<ref>/<alt>` (e.g. `chr1:12345:A/G`) — chromosome
            1-22, X, Y, or MT/M; a 1-based position; ref/alt allele blocks of one
            or more `A`/`C`/`G`/`T`/`N` bases each (indels included). Validated in
            `__post_init__`, which rejects any `var_names` entry not matching this
            format, then expands it into four `var` columns: `chr`, `pos` (int),
            `ref`, and `alt`.
            `obs_names` are clone IDs; `obs` also carries `_OBS_CLONE_ID_COL` and
            `_OBS_RELATIVE_PROPORTION_COL` columns (see `from_matrices`).
            `_LAYER_TOTAL_ALLELES` and `_LAYER_VARIANT_ALLELES` are layers.
            `X` may be omitted at construction — `__post_init__` overwrites it with
            the variant allele frequency matrix (`_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`,
            elementwise, safe against zero depth).
    """
    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = (_OBS_CLONE_ID_COL, _OBS_RELATIVE_PROPORTION_COL)  # row annotation columns for ClonalStructure
    @property
    def n_clones(self) -> int:
        return self.data.n_obs
    
    def _verify_subclass_specific(self) -> None:
        """Validate `_OBS_RELATIVE_PROPORTION_COL`: every value must be non-negative;
        if the values don't sum to 1, warn and renormalize them in place.

        Raises:
            ValueError: if any value is negative.
        """
        relative_proportions = self.data.obs[_OBS_RELATIVE_PROPORTION_COL]
        if (relative_proportions < 0).any():
            raise ValueError(f"All values in '{_OBS_RELATIVE_PROPORTION_COL}' must be non-negative.")

        total = relative_proportions.sum()
        if not np.isclose(total, 1.0):
            warnings.warn(
                f"'{_OBS_RELATIVE_PROPORTION_COL}' values sum to {total}, not 1 — renormalizing.",
                stacklevel=2,
            )
            self.data.obs[_OBS_RELATIVE_PROPORTION_COL] = relative_proportions / total

    def _compute_vafs(self) -> None:
            """Elementwise `_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`, safe against zero.

            Mutates `self.data.X` in place with a 2D array of shape (n_obs, n_vars),
            matching `_LAYER_TOTAL_ALLELES`/`_LAYER_VARIANT_ALLELES`; 0 wherever
            `_LAYER_TOTAL_ALLELES` is 0.
            """
            variant_alleles = np.asarray(self.data.layers[_LAYER_VARIANT_ALLELES])
            total_alleles = np.asarray(self.data.layers[_LAYER_TOTAL_ALLELES])
            depths_safe = np.where(total_alleles == 0, 1, total_alleles)  # avoid division by zero
            self.data.X = np.where(total_alleles > 0, variant_alleles / depths_safe, 0)

    @classmethod
    def from_scDNA(cls, single_cells: SingleCellData, *, reference_genome: str = "hg19") -> Self:
        """Aggregate per-cell scDNA-seq allele counts into a `ClonalStructure`, given a
        fixed cell -> clone assignment.

        `variant_alleles` is derived as `round(mean_vaf_by_clone * summed_total_alleles_by_clone)`:
        per-cell VAFs (already computed by `SingleCellData.__post_init__` as `.data.X`,
        NaN wherever a cell had zero depth at a variant) are averaged per clone via
        `drop_nans().mean()` — zero-depth cells are excluded from the average rather
        than poisoning it with NaN (polars' plain `.mean()` propagates NaN instead of
        skipping it, unlike pandas) — and each clone's `total_alleles` is its cells'
        pooled (summed) read depth, standing in for the external copy-number input
        this data type doesn't have.

        Args:
            single_cells: Must have a `_OBS_CELL_ASSIGNMENT_COL` column in `.data.obs`,
                mapping every cell to a clone label (no missing values).
            reference_genome: The reference genome to use.

        Raises:
            ValueError: if `single_cells.data.obs` has no `_OBS_CELL_ASSIGNMENT_COL`
                column, or it contains any missing values.
        """
        if single_cells.cell_assignment is None:
            raise ValueError(f"single_cells.data.obs must contain a '{_OBS_CELL_ASSIGNMENT_COL}' column.")
        if single_cells.cell_assignment.isna().any():
            raise ValueError(
                f"single_cells.data.obs['{_OBS_CELL_ASSIGNMENT_COL}'] must not contain missing values — "
                "every cell must be assigned to a clone."
            )

        variant_names = list(single_cells.variant_names)
        assignment = single_cells.cell_assignment.astype(str).to_numpy()

        vaf_per_cell = anndata_matrix_to_polars(single_cells.data, matrix="X", row_id_col="cell_id").with_columns(
            pl.Series(_OBS_CELL_ASSIGNMENT_COL, assignment)
        )
        total_alleles_per_cell = anndata_matrix_to_polars(
            single_cells.data, matrix=_LAYER_TOTAL_ALLELES, row_id_col="cell_id"
        ).with_columns(pl.Series(_OBS_CELL_ASSIGNMENT_COL, assignment))

        mean_vaf_by_clone = (
            vaf_per_cell.group_by(_OBS_CELL_ASSIGNMENT_COL)
            .agg([pl.col(v).drop_nans().mean() for v in variant_names])
            .sort(_OBS_CELL_ASSIGNMENT_COL)
        )
        summed_total_alleles = (
            total_alleles_per_cell.group_by(_OBS_CELL_ASSIGNMENT_COL)
            .agg([pl.col(v).sum() for v in variant_names])
            .sort(_OBS_CELL_ASSIGNMENT_COL)
        )
        clone_ids = mean_vaf_by_clone[_OBS_CELL_ASSIGNMENT_COL].to_list()

        variant_alleles_arr = np.clip(
            np.round(
                mean_vaf_by_clone.select(variant_names).to_numpy()
                * summed_total_alleles.select(variant_names).to_numpy()
            ),
            0,
            None,
        )

        n_cells_per_clone = (
            pl.DataFrame({_OBS_CELL_ASSIGNMENT_COL: assignment})
            .group_by(_OBS_CELL_ASSIGNMENT_COL)
            .agg(pl.len().alias("n_cells"))
            .sort(_OBS_CELL_ASSIGNMENT_COL)
        )
        relative_proportions = (n_cells_per_clone["n_cells"] / n_cells_per_clone["n_cells"].sum()).to_list()

        def with_clone_obs_columns(df: pl.DataFrame) -> pl.DataFrame:
            return df.insert_column(0, pl.Series(_OBS_RELATIVE_PROPORTION_COL, relative_proportions)).insert_column(
                0, pl.Series(_OBS_CLONE_ID_COL, clone_ids)
            )

        total_alleles_df = with_clone_obs_columns(summed_total_alleles.select(variant_names))
        variant_alleles_df = with_clone_obs_columns(pl.DataFrame(variant_alleles_arr, schema=variant_names))

        return cls.from_matrices(
            total_alleles=total_alleles_df, variant_alleles=variant_alleles_df, reference_genome=reference_genome
        )




def reconcile_variants(reads: CappseqData, structure: ClonalStructure) -> tuple[CappseqData, ClonalStructure]:
    """Restrict `reads` and `structure` to their shared variants, in a common (sorted) order.

    `reads` and `structure` are typically produced independently and may not cover the same
    variants; anything not shared by both is dropped, with a warning. This is a one-time
    setup operation — used by `ClonalEvolutionData.__post_init__` — not something to repeat
    every time a new `ClonalStructure` is derived later (e.g. from successive mutation-tree
    proposals in a search): the variant panel is fixed once here, and stays fixed for the
    life of whatever holds onto the resulting `CappseqData`.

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
    reads = CappseqData(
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

    Bundles an `CappseqData` and a `ClonalStructure`, reconciling their variant sets
    against each other exactly once, at construction (see `reconcile_variants`). This is a
    one-time event for the life of the object: `structure` may later be swapped out for a
    freshly-derived one (e.g. from a mutation-tree search) without redoing reconciliation,
    as long as the replacement is built over the same fixed variant panel established here.

    Attributes:
        reads: The longitudinal read counts (depths, supporting_reads, vafs, pseudotime_points).
        structure: The clonal genotype (alt_allele_matrix, allele_count_matrix).

    Example:
        >>> import polars as pl, jax.numpy as jnp
        >>> from inscite_py.types import CappseqData, ClonalStructure, ClonalEvolutionData, compute_vafs
        >>> depths = pl.DataFrame({"variant": ["v1", "v2"], "t0": [50, 40], "t1": [55, 42]})
        >>> supporting_reads = pl.DataFrame({"variant": ["v1", "v2"], "t0": [5, 0], "t1": [8, 1]})
        >>> reads = CappseqData(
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

    reads: CappseqData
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
            reads=CappseqData.from_csv(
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
        clonal_fractions: True clonal fractions at every discretized time step (resolution steps per pseudotime_points unit). Shape (n_clones, n_steps).
        resolution: Number of discretized time steps per pseudotime_points unit in `clonal_fractions`.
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
