"""Shared data types for INSCITE-py. Nothing in this module does data-loading I/O or
inference — that's ``inscite_py.model``'s job (see ``CappseqModel``). The exceptions are
``ClonalEvolution.plot_fish``, ``CappseqData.plot``, and ``ClonalStructure.plot``:
self-contained visualization methods that only render the object's own fields (plus an
optional ``savefig``), with no data loading or fitting involved — a different kind of
"plotting" than the legacy script's habit of mixing I/O, fitting, and visualization
together in one place.

Each subclass of ``VariantData`` (AnnData-backed) covers one data shape:

- ``CappseqData``: longitudinal CAPP-seq read counts, independent of any clonal
  structure.
- ``SingleCellData``: per-cell scDNA-seq read counts, optionally annotated with a
  cell -> clone assignment (``set_cell_assignment``/``assign_cells_randomly``).
- ``ClonalStructure``: a clonal genotype (which clones exist, what they carry) —
  either given directly (``from_matrices``/``from_csv``), or derived from
  ``SingleCellData`` via ``from_scDNA``.

``ClonalEvolution`` is a separate, lightweight dataclass holding model parameters
(relative fitness, initial condition, clonal fractions) — not AnnData-backed, and
deliberately not tied to any particular ``CappseqData``/``ClonalStructure`` pair;
``CappseqModel`` (in ``inscite_py.model``) is what pairs a fixed ``CappseqData`` +
``ClonalStructure`` and evaluates/fits ``ClonalEvolution`` candidates against them.

A draft variant-reconciliation helper remains commented out below for future reuse
in a ``SingleCellData`` integration path that isn't wired up yet.
"""

import copy
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self, TypeVar, cast

import anndata as ad
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import polars as pl

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.typing import ColorType

logger = logging.getLogger(__name__)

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
_OBS_PSEUDOTIME_COL = "pseudotime_points"  # CappseqData
_OBS_CELL_ID_COL = "cell_ids"  # SingleCellData
_OBS_CELL_ASSIGNMENT_COL = "cell_assignment"  # SingleCellData
_OBS_CLONE_ID_COL = "clone_ids"  # ClonalStructure
_OBS_RELATIVE_PROPORTION_COL = "relative_proportions"  # ClonalStructure


# Coordinate-based variant identifier, e.g. "chr1:12345:A/G" — chromosome 1-22, X, Y, MT/M,
# a 1-based position, and ref/alt alleles (one or more bases each, indels included). Named
# groups let CappseqData.__post_init__ expand `chr`/`pos`/`ref`/`alt` into `var` columns.
_VARIANT_ID_PATTERN = re.compile(
    r"^chr(?P<chr>[1-9]|1\d|2[0-2]|X|Y|MT?)\:(?P<pos>\d+)\:(?P<ref>[ACGTN]+)/(?P<alt>[ACGTN]+)$",
    re.IGNORECASE,
)


def anndata_matrix_to_polars(
    adata: ad.AnnData, *, matrix: str = "X", row_id_col: str = "row_id"
) -> pl.DataFrame:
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
    _OBS_ID_COLUMNS: ClassVar[
        Sequence[str]
    ] = ()  # first column, if any, becomes the row index
    # override for subclasses

    def __post_init__(self) -> None:
        """Validate and finish setting up `self.data`: expand `var_names` into
        chr/pos/ref/alt columns, check the required layers/`uns` entries are present,
        check the read counts (`_verify_read_counts`), compute `X` (VAFs) from them,
        then run any subclass-specific checks.
        """
        self._expand_variant_annotation()
        self._verify_ann_data_integrity()
        self._verify_read_counts()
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
        invalid_variants = [
            v for v, m in zip(self.data.var_names, matches) if m is None
        ]
        if invalid_variants:
            raise ValueError(
                "var_names must follow the 'chr<chrom>:<pos>:<ref>/<alt>' coordinate "
                f"format (e.g. 'chr1:12345:A/G'), got invalid entries: {invalid_variants[:5]}"
            )

        # Every entry matched (invalid ones raised above); filtering only narrows the type.
        valid_matches = [m for m in matches if m is not None]
        self.data.var[_VAR_CHR_COL] = [m.group("chr") for m in valid_matches]
        self.data.var[_VAR_POS_COL] = [int(m.group("pos")) for m in valid_matches]
        self.data.var[_VAR_REF_COL] = [m.group("ref") for m in valid_matches]
        self.data.var[_VAR_ALT_COL] = [m.group("alt") for m in valid_matches]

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
            raise ValueError(
                f"AnnData is missing required uns entry: '{_UNS_REFERENCE_GENOME}'"
            )

    def _compute_vafs(self) -> None:
        """Elementwise `_LAYER_VARIANT_ALLELES / _LAYER_TOTAL_ALLELES`, safe against zero.

        Mutates `self.data.X` in place with a 2D array of shape (n_obs, n_vars),
        matching `_LAYER_TOTAL_ALLELES`/`_LAYER_VARIANT_ALLELES`; NaN wherever
        `_LAYER_TOTAL_ALLELES` is 0.
        """
        variant_alleles = np.asarray(self.data.layers[_LAYER_VARIANT_ALLELES])
        total_alleles = np.asarray(self.data.layers[_LAYER_TOTAL_ALLELES])
        depths_safe = np.where(
            total_alleles == 0, 1, total_alleles
        )  # avoid division by zero
        self.data.X = np.where(total_alleles > 0, variant_alleles / depths_safe, np.nan)

    def _verify_read_counts(self) -> None:
        """Check the `_LAYER_TOTAL_ALLELES` and `_LAYER_VARIANT_ALLELES` values: both
        finite (no NaN, no inf) and non-negative, and no variant allele count above its
        total allele count (equal is fine). Zero coverage (0 in both) passes.

        Raises:
            ValueError: if any of these fails, naming up to five (row, variant) pairs
                where it does.
        """
        variant_alleles = np.asarray(
            self.data.layers[_LAYER_VARIANT_ALLELES], dtype=float
        )
        total_alleles = np.asarray(self.data.layers[_LAYER_TOTAL_ALLELES], dtype=float)

        def examples(mask: np.ndarray) -> list[tuple[str, str]]:
            rows, columns = np.nonzero(mask)
            return [
                (self.data.obs_names[r], self.data.var_names[c])
                for r, c in zip(rows[:5], columns[:5])
            ]

        not_finite = ~np.isfinite(variant_alleles) | ~np.isfinite(total_alleles)
        if not_finite.any():
            raise ValueError(
                f"'{_LAYER_VARIANT_ALLELES}' and '{_LAYER_TOTAL_ALLELES}' must be "
                f"finite; (row, variant) pairs where they aren't: {examples(not_finite)}"
            )
        negative = (variant_alleles < 0) | (total_alleles < 0)
        if negative.any():
            raise ValueError(
                f"'{_LAYER_VARIANT_ALLELES}' and '{_LAYER_TOTAL_ALLELES}' must be "
                f"non-negative; (row, variant) pairs where they aren't: "
                f"{examples(negative)}"
            )
        exceeding = variant_alleles > total_alleles
        if exceeding.any():
            raise ValueError(
                f"'{_LAYER_VARIANT_ALLELES}' must not exceed '{_LAYER_TOTAL_ALLELES}'; "
                f"(row, variant) pairs where it does: {examples(exceeding)}"
            )

    def _verify_subclass_specific(self) -> None:
        """Hook for subclasses to enforce additional integrity checks on `self.data`."""

    @staticmethod
    def _hierarchical_order(vafs: np.ndarray) -> np.ndarray:
        """Average-linkage hierarchical clustering (Euclidean distance) leaf order
        over `vafs`'s rows — NaN imputed to 0 just for this distance computation, so
        an undetected row doesn't break clustering. Shared by `_plot_vaf_heatmap`'s
        default row ordering and `variant_order`, so both compute the exact same
        thing.

        Returns:
            An index array into `vafs`'s rows, shape (n_rows,).
        """
        # Deferred: scipy is only needed for plotting/ordering, not for constructing or
        # validating any VariantData.
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import pdist

        if vafs.shape[0] <= 1:
            return np.arange(vafs.shape[0])
        vafs_for_clustering = np.nan_to_num(vafs, nan=0.0)
        return leaves_list(linkage(pdist(vafs_for_clustering), method="average"))

    def variant_order(self) -> list[str]:
        """This instance's `variant_names`, reordered by the same hierarchical
        clustering `plot()` uses by default (average-linkage, Euclidean distance, on
        `self.data.X`) — without needing to render a plot.

        Pass this to another `VariantData`'s `plot(row_order=...)` to make its
        variants line up with this one's, e.g.
        `capp_data.plot(row_order=structure.variant_order())` orders `capp_data`'s
        heatmap by `structure`'s own clustering instead of computing `capp_data`'s own.
        """
        vafs = np.asarray(self.data.X).T  # (n_variants, n_rows)
        order = self._hierarchical_order(vafs)
        return list(np.asarray(self.variant_names)[order])

    def _plot_vaf_heatmap(
        self,
        vafs: np.ndarray,
        row_labels: Sequence[str] | pd.Index,
        column_labels: Sequence[str] | pd.Index,
        *,
        path: str | Path | None,
        ax: "Axes | None",
        cmap: str,
        title: str,
        row_axis_label: str,
        column_axis_label: str,
        row_order: Sequence[str] | None = None,
        cluster_columns: bool = False,
    ) -> "Axes":
        """Shared rendering for `CappseqData.plot`/`ClonalStructure.plot` (and any
        future `plot` on a `VariantData` subclass, e.g. `SingleCellData` — override
        this hook rather than duplicating the rendering if its VAF matrix needs
        different clustering/orientation): a heatmap of a variant-major VAF matrix,
        with rows reordered by hierarchical clustering (Euclidean distance + average
        linkage on `vafs`; NaN imputed to 0 for this distance computation only) and NaN
        rendered as a distinct grey rather than silently treated as 0. Current callers
        put variants on the rows and differ only in what the columns represent
        (pseudotime vs. clone) and the resulting labels/title, which is exactly what
        this method parametrizes; everything else (clustering, colors, layout) is
        identical.

        Args:
            vafs: VAF matrix, shape (n_rows, n_columns) — rows are what gets clustered
                and reordered (variants, for both current callers).
            row_labels: One label per row of `vafs`, before reordering.
            column_labels: One label per column of `vafs`.
            path: If given, save the figure here via `savefig` (300 DPI). If `None`,
                the figure is left for the caller to show/save.
            ax: Existing matplotlib axes to draw on. A new figure/axes is created if `None`.
            cmap: Matplotlib colormap name for VAF values (0 to 1).
            title: Plot title.
            row_axis_label: Y-axis label.
            column_axis_label: X-axis label.
            row_order: If given, use this row order instead of computing hierarchical
                clustering — must contain exactly `row_labels`' own values, just
                reordered (e.g. from another `VariantData`'s `variant_order()`).
                `None` (the default) computes hierarchical clustering as before.
            cluster_columns: If True, also reorder columns by the same hierarchical
                clustering (on `vafs.T`, i.e. each column's VAF profile across rows).
                Default False, since a caller whose columns have an inherent order
                that shouldn't be scrambled (e.g. `CappseqData.plot`'s pseudotimes)
                must never set this.

        Returns:
            The matplotlib `Axes` the heatmap was drawn on.

        Raises:
            ValueError: if `row_order` is given but doesn't contain exactly
                `row_labels`' own values.
        """
        # Deferred: matplotlib is only needed for plotting, not for constructing or
        # validating any VariantData — don't force every import of this module to pay
        # its import cost (or require it installed at all) just to use the data.
        from matplotlib import pyplot as plt

        row_label_array = np.asarray(row_labels)
        column_label_array = np.asarray(column_labels)

        if row_order is not None:
            row_order = list(row_order)
            if (
                len(row_order) != len(row_label_array)
                or len(set(row_order)) != len(row_order)
                or set(row_order) != set(row_label_array.tolist())
            ):
                raise ValueError(
                    "row_order must contain exactly row_labels' own values, just "
                    "reordered — missing: "
                    f"{sorted(set(row_label_array.tolist()) - set(row_order))[:5]}, "
                    f"extra: {sorted(set(row_order) - set(row_label_array.tolist()))[:5]}."
                )
            position = {label: i for i, label in enumerate(row_label_array)}
            order = np.array([position[label] for label in row_order])
        else:
            order = self._hierarchical_order(vafs)

        column_order = (
            self._hierarchical_order(vafs.T)
            if cluster_columns
            else np.arange(vafs.shape[1])
        )

        ordered_vafs = vafs[np.ix_(order, column_order)]
        ordered_row_labels = row_label_array[order]
        ordered_column_labels = column_label_array[column_order]

        if ax is None:
            fig, ax = plt.subplots(figsize=(14, 7), facecolor="white")
        else:
            # ax.figure is typed Figure | SubFigure (an Axes could in principle live
            # inside a SubFigure); root=True walks up to the actual top-level Figure,
            # which is what savefig/tight_layout need — always a real Figure in
            # practice (every Axes is attached to one), never None. A `cast` (not an
            # `assert`, which python -O strips) documents that for type checkers with
            # no runtime behavior either way — there's nothing here worth checking at
            # runtime, since a None here isn't a state we could sensibly recover from.
            fig = cast("Figure", ax.get_figure(root=True))

        cmap_obj = plt.get_cmap(cmap).with_extremes(bad="lightgrey")
        im = ax.imshow(
            np.ma.masked_invalid(ordered_vafs),
            aspect="auto",
            cmap=cmap_obj,
            vmin=0,
            vmax=1,
        )

        ax.set_xticks(range(len(ordered_column_labels)))
        ax.set_xticklabels(ordered_column_labels)
        ax.set_yticks(range(len(ordered_row_labels)))
        ax.set_yticklabels(ordered_row_labels)

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("VAF", fontsize=14, fontweight="semibold", color="#1D3557")

        ax.set_title(title, fontsize=16, fontweight="semibold", pad=10, color="#1D3557")
        ax.set_xlabel(
            column_axis_label,
            fontsize=16,
            fontweight="semibold",
            labelpad=10,
            color="#1D3557",
        )
        ax.set_ylabel(
            row_axis_label,
            fontsize=16,
            fontweight="semibold",
            labelpad=10,
            color="#1D3557",
        )
        ax.tick_params(axis="both", which="major", labelsize=14)
        fig.tight_layout()

        if path is not None:
            fig.savefig(path, dpi=300)

        return ax

    @property
    def n_variants(self) -> int:
        """Number of variants (`self.data.n_vars`)."""
        return self.data.n_vars

    @property
    def variant_names(self) -> pd.Index:
        """The variants' coordinate-based identifiers (`self.data.var_names`)."""
        return self.data.var_names

    @staticmethod
    def _normalize_matrix(
        df: pl.DataFrame | pd.DataFrame,
    ) -> pd.DataFrame:  ## Ready to be extended when it turns out that a future data type needs different normalization rules.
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
        cls,
        total_alleles: pl.DataFrame | pd.DataFrame,
        variant_alleles: pl.DataFrame | pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Pop `cls._OBS_ID_COLUMNS` off `total_alleles`/`variant_alleles` and build `obs`
        from them; the first column (if any) also becomes the row index/`obs_names`.

        Every subclass configures this by setting `_OBS_ID_COLUMNS` — none need to
        override this method itself.
        """
        total_alleles = cls._normalize_matrix(total_alleles)
        variant_alleles = cls._normalize_matrix(variant_alleles)

        if not cls._OBS_ID_COLUMNS:
            return (
                pd.DataFrame(index=total_alleles.index),
                total_alleles,
                variant_alleles,
            )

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
        cls,
        *,
        total_alleles: pl.DataFrame | pd.DataFrame,
        variant_alleles: pl.DataFrame | pd.DataFrame,
        reference_genome: str = "hg19",
    ) -> Self:
        """Build an instance directly from a `total_alleles`/`variant_alleles` matrix
        pair (polars or pandas), one row per observation and one column per variant.

        Row-annotation columns (as declared by the subclass's `_OBS_ID_COLUMNS`, e.g.
        pseudotime for `CappseqData`, cell ID for `SingleCellData`) are popped off both
        matrices via `_extract_obs` and become `obs`; the remaining columns become the
        `_LAYER_TOTAL_ALLELES`/`_LAYER_VARIANT_ALLELES` layers, and their (shared) column
        labels become `var_names`.

        Args:
            total_alleles: Read depth per observation/variant, plus any
                `_OBS_ID_COLUMNS` columns.
            variant_alleles: Supporting-read count per observation/variant, plus any
                `_OBS_ID_COLUMNS` columns.
            reference_genome: Stored in `uns[_UNS_REFERENCE_GENOME]`.

        Returns:
            A new instance wrapping the assembled `AnnData`.
        """
        obs, total_alleles, variant_alleles = cls._extract_obs(
            total_alleles, variant_alleles
        )
        annotated_data = ad.AnnData(
            X=None,
            var=pd.DataFrame(index=total_alleles.columns),
            # .to_numpy().copy() (not just .to_numpy()): pandas may return a read-only,
            # non-owning view into its internal block manager, which would make any
            # later in-place edit of the layers fail.
            layers={
                _LAYER_TOTAL_ALLELES: total_alleles.to_numpy().copy(),
                _LAYER_VARIANT_ALLELES: variant_alleles.to_numpy().copy(),
            },
            obs=obs,
            uns={_UNS_REFERENCE_GENOME: reference_genome},
        )
        return cls(annotated_data)

    @classmethod
    def from_csv(
        cls,
        *,
        total_alleles_path: str | Path,
        variant_alleles_path: str | Path,
        reference_genome: str = "hg19",
    ) -> Self:
        """Build an instance from `total_alleles`/`variant_alleles` matrices saved as
        CSV files, same shape/columns as `from_matrices` expects.

        Args:
            total_alleles_path: Path to the read-depth CSV.
            variant_alleles_path: Path to the supporting-read-count CSV.
            reference_genome: Stored in `uns[_UNS_REFERENCE_GENOME]`.

        Returns:
            A new instance wrapping the assembled `AnnData`.
        """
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

    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = (
        _OBS_PSEUDOTIME_COL,
    )  # row annotation column for CappseqData

    @property
    def n_cells(self) -> int:
        """Number of observed pseudotime points (`self.data.n_obs`)."""
        return self.data.n_obs

    def _verify_subclass_specific(self) -> None:
        """Check that `self.data` has the expected structure for CappseqData: a
        `_OBS_PSEUDOTIME_COL` column in `obs`, with pseudotimes sorted ascending — many
        downstream computations (`growth.predict_clonal_fractions_with_appearing_subclones`,
        `tree_structure.variant_first_appearance`, ...) assume this and would
        otherwise silently misbehave rather than error. Rows (`obs`, `X`, and every layer)
        are reordered together in place if they aren't already sorted.

        Raises:
            ValueError: if the required `obs` column is missing.
        """
        if _OBS_PSEUDOTIME_COL not in self.data.obs.columns:
            raise ValueError(
                f"data must contain a '{_OBS_PSEUDOTIME_COL}' column in obs. Please check your input data."
            )

        pseudotimes = self.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        order = np.argsort(pseudotimes, kind="stable")
        if not np.array_equal(order, np.arange(len(pseudotimes))):
            logger.warning(
                "'%s' values are not sorted ascending — reordering rows in place.",
                _OBS_PSEUDOTIME_COL,
            )
            object.__setattr__(self, "data", self.data[order].copy())

    def with_empty_time_point(self, time: float) -> Self:
        """A copy with an extra time point at `time` without data: zero depth (0 total
        and 0 alt reads) for every variant, so it contributes nothing to a likelihood,
        but models still evaluate that time (e.g. the single-cell sample's time when
        no CAPP-seq sample was taken then). Rows stay in time order; other layers and
        `obs` columns get missing values (NaN) in the new row.

        Raises:
            ValueError: if `time` is already one of the time points.
        """
        adata = self.data
        times = adata.obs[_OBS_PSEUDOTIME_COL].to_numpy(dtype=float)
        if np.any(times == time):
            raise ValueError(f"Time point {time} is already in the data.")
        name = f"no_sample_{time:g}"
        while name in adata.obs_names:
            name += "_"
        new_obs = pd.DataFrame(
            {column: [np.nan] for column in adata.obs.columns}, index=[name]
        )
        new_obs[_OBS_PSEUDOTIME_COL] = float(time)
        obs = pd.concat([adata.obs, new_obs])
        obs[_OBS_PSEUDOTIME_COL] = obs[_OBS_PSEUDOTIME_COL].astype(float)
        order = np.argsort(obs[_OBS_PSEUDOTIME_COL].to_numpy(), kind="stable")

        def extended(matrix, fill: float) -> np.ndarray:
            """`matrix` with the new row appended, then rows in time order."""
            values = np.asarray(matrix)
            dtype = values.dtype if fill == 0 else np.result_type(values.dtype, float)
            row = np.full((1, values.shape[1]), fill, dtype=dtype)
            return np.vstack([values.astype(dtype), row])[order]

        layers = {
            key: extended(
                value,
                0 if key in (_LAYER_TOTAL_ALLELES, _LAYER_VARIANT_ALLELES) else np.nan,
            )
            for key, value in adata.layers.items()
        }
        new = ad.AnnData(
            X=np.zeros((adata.n_obs + 1, adata.n_vars)),
            obs=obs.iloc[order],
            var=adata.var.copy(),
            layers=layers,
            varm={key: np.asarray(value).copy() for key, value in adata.varm.items()},
            uns=copy.deepcopy(dict(adata.uns)),
        )
        return type(self)(new)

    def plot(
        self,
        *,
        path: str | Path | None = None,
        ax: "Axes | None" = None,
        cmap: str = "viridis",
        title: str | None = None,
        row_order: Sequence[str] | None = None,
    ) -> "Axes":
        """Heatmap of variant allele frequencies (VAF) over time: rows are variants
        (by default, reordered by hierarchical clustering on their VAF time series),
        columns are `_OBS_PSEUDOTIME_COL`'s observed pseudotimes, color encodes VAF.
        Layout matches `ClonalStructure.plot`/`ClonalEvolution.plot_fish` — both plot
        methods share `_plot_vaf_heatmap` and differ only in what the columns
        represent (pseudotime here, clone there) and the resulting labels/title.

        Clustering (when `row_order` isn't given) uses Euclidean distance + average
        linkage on the VAF matrix (NaN — zero read depth at that variant/timepoint,
        see `_compute_vafs` — imputed to 0 for this distance computation only, so an
        undetected timepoint doesn't break clustering). The heatmap itself renders NaN
        as a distinct grey rather than silently treating it as 0, so missing coverage
        stays visually distinguishable from an actually-zero VAF.

        Args:
            path: If given, save the figure here via `savefig` (300 DPI, matching
                `ClonalEvolution.plot_fish`). If `None`, the figure is left for the
                caller to show/save.
            ax: Existing matplotlib axes to draw on. A new figure/axes is created if `None`.
            cmap: Matplotlib colormap name for VAF values (0 to 1).
            title: Plot title. Defaults to a generic title.
            row_order: If given, order variants this way instead of computing
                hierarchical clustering — e.g. `structure.variant_order()`, to match
                a `ClonalStructure.plot()`'s ordering. Must contain exactly this
                instance's `variant_names`, just reordered.

        Returns:
            The matplotlib `Axes` the heatmap was drawn on.
        """
        vafs = np.asarray(self.data.X).T  # (n_variants, n_timepoints)
        pseudotimes = self.data.obs[_OBS_PSEUDOTIME_COL].to_numpy()
        return self._plot_vaf_heatmap(
            vafs,
            self.variant_names,
            [f"{t:g}" for t in pseudotimes],
            path=path,
            ax=ax,
            cmap=cmap,
            title=title or "CAPP-seq Variant Allele Frequencies Over Time",
            row_axis_label="Variant",
            column_axis_label="Pseudotime",
            row_order=row_order,
        )

    def masked_vaf(self, *, min_vaf: float = 0.0, min_reads: int = 0) -> np.ndarray:
        """This instance's VAF matrix (`self.data.X`, already NaN at zero depth), with
        any additional entry below `min_vaf` or backed by fewer than `min_reads`
        supporting reads also replaced by NaN.

        Defaults (`min_vaf=0.0`, `min_reads=0`) accept any non-negative read count as
        a genuine detection -- i.e. reproduce the old, pre-`masked_vaf` behavior of a
        bare `variant_alleles > 0` check exactly (`vaf > 0.0` is true iff `reads > 0`,
        given `vaf = reads / total_alleles`). Raise `min_vaf`/`min_reads` above their
        defaults to instead require the caller's own notion of a confident detection.

        A single stray supporting read at high depth can imply a deceptively nonzero
        VAF without being a real detection (sequencing error, index hopping, low-level
        contamination) -- a caller that needs to distinguish a genuine detection from
        background noise (e.g. `tree_structure.variant_first_appearance`) should
        read off this instead of `self.data.X`/`self.data.layers[_LAYER_VARIANT_ALLELES]`
        directly.

        Purely derived -- does not mutate `self.data`. In particular, this is not meant
        to feed into `CappseqModel._neg_log_likelihood`'s actual binomial likelihood,
        which needs the real, unmasked read counts (that model already accounts for
        read-count noise probabilistically; masking there would double-count it and
        silently discard real information).

        Args:
            min_vaf: A variant/timepoint entry needs a VAF strictly above this to count
                as a real detection.
            min_reads: ...and at least this many supporting reads -- guards against a
                low-depth timepoint where one read alone implies a deceptively high VAF.

        Returns:
            Shape (n_timepoints, n_variants), matching `self.data.X`.
        """
        vaf = np.asarray(self.data.X)
        reads = np.asarray(self.data.layers[_LAYER_VARIANT_ALLELES])
        if not 0.0 <= min_vaf <= 1.0:
            raise ValueError("min_vaf must be between 0 and 1.")
        if min_reads < 0:
            raise ValueError("min_reads must be non-negative.")
        return np.where((vaf > min_vaf) & (reads >= min_reads), vaf, np.nan)


@dataclass(frozen=True)
class SingleCellData(VariantData):
    """Per-cell scDNA-seq data — optional input, e.g. `cli.py`'s `Inscite.sc_data`, or
    for deriving a `ClonalStructure` via `ClonalStructure.from_scDNA`.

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

    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = (
        _OBS_CELL_ID_COL,
    )  # row annotation column for SingleCellData

    @property
    def n_cells(self) -> int:
        """Number of cells (`self.data.n_obs`)."""
        return self.data.n_obs

    @property
    def cell_ids(self) -> list[str]:
        """Return the list of cell IDs from the obs DataFrame."""
        return self.data.obs_names.tolist()

    @property
    def cell_assignment(self) -> pd.Series | None:
        """Return the cell assignment as a pandas Series, or `None` if no cell has been
        assigned to a clone yet (`_OBS_CELL_ASSIGNMENT_COL` not present in `obs`)."""
        return (
            self.data.obs.get(
                _OBS_CELL_ASSIGNMENT_COL,
                pd.Series(index=self.data.obs_names, dtype=str),
            )
            if _OBS_CELL_ASSIGNMENT_COL in self.data.obs.columns
            else None
        )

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
            raise ValueError(
                "SingleCellData.data.obs_names must contain unique names for each cell"
            )

    def set_cell_assignment(self, assignment: Mapping[str, str] | pd.Series) -> None:
        """Validate `assignment` covers exactly this instance's cells, then write it
        into `self.data.obs[_OBS_CELL_ASSIGNMENT_COL]`, in place.

        The one place all three assignment strategies converge — each produces a
        mapping, then calls this to apply it, so validation/application exists once.

        Labels are stored as strings. A missing label (`None`/NaN) marks an
        unassigned cell and is stored as missing, never as the string "None"/"nan",
        so it can't become a clone of its own.

        Raises:
            ValueError: if `assignment` is missing any of this instance's cells, or
                references cells that aren't in it.
        """
        assignment = pd.Series(assignment, dtype=object)
        unassigned = assignment.isna()
        assignment = assignment.astype(str).where(~unassigned, None)
        cell_ids = set(self.data.obs_names)
        if missing := cell_ids - set(assignment.index):
            raise ValueError(
                f"assignment is missing {len(missing)} cell(s): {sorted(missing)[:5]}"
            )
        if extra := set(assignment.index) - cell_ids:
            raise ValueError(
                f"assignment references {len(extra)} cell(s) not in this data: {sorted(extra)[:5]}"
            )
        self.data.obs[_OBS_CELL_ASSIGNMENT_COL] = assignment.loc[
            self.data.obs_names
        ].to_numpy()

    def assign_cells_randomly(
        self, clone_ids: Sequence[str], *, rng: np.random.Generator | None = None
    ) -> None:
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

    _OBS_ID_COLUMNS: ClassVar[Sequence[str]] = (
        _OBS_CLONE_ID_COL,
        _OBS_RELATIVE_PROPORTION_COL,
    )  # row annotation columns for ClonalStructure

    @property
    def n_clones(self) -> int:
        """Number of clones (`self.data.n_obs`)."""
        return self.data.n_obs

    def _verify_subclass_specific(self) -> None:
        """Validate `_OBS_RELATIVE_PROPORTION_COL`: every proportion must be
        non-negative; if the proportions don't sum to 1, warn and renormalize them in
        place. (The allele counts are checked by `_verify_read_counts`: a clone may
        carry as many variant as total allele copies, e.g. homozygous mutated, but not
        more.)

        Raises:
            ValueError: if any proportion is negative.
        """
        relative_proportions = self.data.obs[_OBS_RELATIVE_PROPORTION_COL]
        if (relative_proportions < 0).any():
            raise ValueError(
                f"All values in '{_OBS_RELATIVE_PROPORTION_COL}' must be non-negative."
            )

        total = relative_proportions.sum()
        if not np.isclose(total, 1.0):
            logger.warning(
                "'%s' values sum to %s, not 1 — renormalizing.",
                _OBS_RELATIVE_PROPORTION_COL,
                total,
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
        depths_safe = np.where(
            total_alleles == 0, 1, total_alleles
        )  # avoid division by zero
        self.data.X = np.where(total_alleles > 0, variant_alleles / depths_safe, 0)

    def plot(
        self,
        *,
        path: str | Path | None = None,
        ax: "Axes | None" = None,
        cmap: str = "viridis",
        title: str | None = None,
        row_order: Sequence[str] | None = None,
        cluster_columns: bool = True,
    ) -> "Axes":
        """Heatmap of variant allele frequencies (VAF) by clone: rows are variants
        (by default, reordered by hierarchical clustering on their VAF profile across
        clones), columns are clones (by default, also reordered by hierarchical
        clustering, on each clone's VAF profile across variants), color encodes VAF.
        Layout matches `CappseqData.plot`/`ClonalEvolution.plot_fish` — both plot
        methods share `_plot_vaf_heatmap` and differ only in what the columns
        represent (clone here, pseudotime there) and the resulting labels/title;
        unlike here, `CappseqData.plot` never clusters its columns, since pseudotime
        order is meaningful and must stay chronological — clone order carries no such
        constraint, so clustering it by default surfaces similar clones next to each
        other instead of leaving them in whatever order `structure` happened to list
        them.

        Clustering (when `row_order` isn't given, and for columns when
        `cluster_columns` is true) uses Euclidean distance + average linkage on the
        variant-by-clone VAF matrix. Unlike `CappseqData.plot`, `self.data.X` here is
        never NaN (this class's `_compute_vafs` maps zero depth to 0, not NaN — see
        its docstring), but NaN is still rendered as a distinct grey defensively, for
        consistency with `CappseqData.plot`.

        Args:
            path: If given, save the figure here via `savefig` (300 DPI, matching
                `ClonalEvolution.plot_fish`). If `None`, the figure is left for the
                caller to show/save.
            ax: Existing matplotlib axes to draw on. A new figure/axes is created if `None`.
            cmap: Matplotlib colormap name for VAF values (0 to 1).
            title: Plot title. Defaults to a generic title.
            row_order: If given, order variants this way instead of computing
                hierarchical clustering — e.g. another `VariantData`'s
                `variant_order()`. Must contain exactly this instance's
                `variant_names`, just reordered.
            cluster_columns: If True (the default), also reorder clones by
                hierarchical clustering. Set False to keep `structure`'s own clone
                order (`self.data.obs_names`'s order) instead.

        Returns:
            The matplotlib `Axes` the heatmap was drawn on.
        """
        vafs = np.asarray(self.data.X).T  # (n_variants, n_clones)
        return self._plot_vaf_heatmap(
            vafs,
            self.variant_names,
            self.data.obs_names,
            path=path,
            ax=ax,
            cmap=cmap,
            title=title or "Clonal Structure Variant Allele Frequencies",
            row_axis_label="Variant",
            column_axis_label="Clone",
            row_order=row_order,
            cluster_columns=cluster_columns,
        )

    @classmethod
    def from_scDNA(
        cls, single_cells: SingleCellData, *, reference_genome: str = "hg19"
    ) -> Self:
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
            raise ValueError(
                f"single_cells.data.obs must contain a '{_OBS_CELL_ASSIGNMENT_COL}' column."
            )
        if single_cells.cell_assignment.isna().any():
            raise ValueError(
                f"single_cells.data.obs['{_OBS_CELL_ASSIGNMENT_COL}'] must not contain missing values — "
                "every cell must be assigned to a clone."
            )

        variant_names = list(single_cells.variant_names)
        assignment = single_cells.cell_assignment.astype(str).to_numpy()

        vaf_per_cell = anndata_matrix_to_polars(
            single_cells.data, matrix="X", row_id_col="cell_id"
        ).with_columns(pl.Series(_OBS_CELL_ASSIGNMENT_COL, assignment))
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
        relative_proportions = (
            n_cells_per_clone["n_cells"] / n_cells_per_clone["n_cells"].sum()
        ).to_list()

        def with_clone_obs_columns(df: pl.DataFrame) -> pl.DataFrame:
            """Prepend `_OBS_CLONE_ID_COL`/`_OBS_RELATIVE_PROPORTION_COL` columns (the
            row-identifying columns `from_matrices`/`_extract_obs` expect) to `df`."""
            return df.insert_column(
                0, pl.Series(_OBS_RELATIVE_PROPORTION_COL, relative_proportions)
            ).insert_column(0, pl.Series(_OBS_CLONE_ID_COL, clone_ids))

        total_alleles_df = with_clone_obs_columns(
            summed_total_alleles.select(variant_names)
        )
        variant_alleles_df = with_clone_obs_columns(
            pl.DataFrame(variant_alleles_arr, schema=variant_names, orient="row")
        )

        return cls.from_matrices(
            total_alleles=total_alleles_df,
            variant_alleles=variant_alleles_df,
            reference_genome=reference_genome,
        )

    @classmethod
    def from_genotypes(
        cls,
        *,
        variants: VariantData,
        clone_ids: Sequence[str],
        variant_alleles: np.ndarray,
        total_alleles: np.ndarray,
        relative_proportions: Sequence[float] | np.ndarray,
    ) -> Self:
        """A `ClonalStructure` over the variants of `variants`, with the given clones.

        `variants` is any validated `VariantData` (normally the `CappseqData` the
        structure will be scored against; a `SingleCellData` or `ClonalStructure`
        works too). Only its variant order, a copy of its `var` (variant annotation,
        including any extra columns) and a copy of its `uns` are used; its rows (time
        points, cells or clones) are not. Meant for building many structures over
        the same variants cheaply, e.g. one per tree in a tree search
        (`tree_structure.TreeToStructure`).

        Skips `__post_init__`'s variant-identity work (parsing and expanding
        `var_names`, checking the layers/`uns` entries exist), which `variants`
        already passed. Still computes `X` and runs the same allele-count and
        proportion checks as `from_matrices` (including the renormalization
        warning), plus shape and uniqueness checks of the inputs. The
        result equals `from_matrices` on the same values. The input arrays are
        copied, and `variants` is left unchanged.

        Args:
            variants: The variant source.
            clone_ids: One unique ID per clone; becomes `obs_names` and
                `_OBS_CLONE_ID_COL`.
            variant_alleles: Variant allele copies, shape (n_clones, n_variants), in
                the variant order of `variants`.
            total_alleles: Total allele copies, same shape as `variant_alleles`.
            relative_proportions: One proportion per clone.

        Returns:
            A new `ClonalStructure`.

        Raises:
            ValueError: on shape mismatches, duplicate clone IDs, non-finite or
                negative allele counts, negative proportions, or variant allele
                counts exceeding total allele counts.
        """
        variant_alleles = np.array(variant_alleles, copy=True)
        total_alleles = np.array(total_alleles, copy=True)
        clone_ids = list(clone_ids)
        relative_proportions = np.array(relative_proportions, dtype=float, copy=True)

        n_variants = variants.data.n_vars
        if variant_alleles.ndim != 2 or variant_alleles.shape[1] != n_variants:
            raise ValueError(
                f"variant_alleles must have shape (n_clones, {n_variants}), "
                f"got {variant_alleles.shape}."
            )
        n_clones = variant_alleles.shape[0]
        if total_alleles.shape != variant_alleles.shape:
            raise ValueError(
                f"total_alleles must have the same shape as variant_alleles "
                f"{variant_alleles.shape}, got {total_alleles.shape}."
            )
        if len(clone_ids) != n_clones:
            raise ValueError(
                f"clone_ids must have one entry per clone ({n_clones}), "
                f"got {len(clone_ids)}."
            )
        if relative_proportions.shape != (n_clones,):
            raise ValueError(
                f"relative_proportions must have one entry per clone ({n_clones}), "
                f"got shape {relative_proportions.shape}."
            )
        if len(set(clone_ids)) != n_clones:
            raise ValueError(f"clone_ids must be unique, got {clone_ids}.")

        clone_id_values = pd.Series(clone_ids).to_numpy()
        obs = pd.DataFrame(
            {
                _OBS_CLONE_ID_COL: clone_id_values,
                _OBS_RELATIVE_PROPORTION_COL: relative_proportions,
            },
            index=clone_id_values,
        )
        annotated_data = ad.AnnData(
            X=None,
            obs=obs,
            var=variants.data.var.copy(),
            layers={
                _LAYER_TOTAL_ALLELES: total_alleles,
                _LAYER_VARIANT_ALLELES: variant_alleles,
            },
            uns=copy.deepcopy(dict(variants.data.uns)),
        )

        # Bypass __post_init__ (frozen dataclass: set the field directly), then run
        # only the parts that depend on the new values.
        result = object.__new__(cls)
        object.__setattr__(result, "data", annotated_data)
        result._verify_read_counts()
        result._compute_vafs()
        result._verify_subclass_specific()
        return result


_D = TypeVar("_D", bound=VariantData)

_CHROMOSOME_RANK = {
    **{str(i): i for i in range(1, 23)},
    "X": 23,
    "Y": 24,
    "M": 25,
    "MT": 25,
}


def _genomic_position_key(variant: str) -> tuple[int, int, str, str]:
    """Sort key for a variant id: chromosome (1-22, X, Y, M/MT), position, ref, alt."""
    match = _VARIANT_ID_PATTERN.match(variant)
    if match is None:  # every VariantData's var_names are validated on construction
        raise ValueError(f"Not a valid variant id: {variant!r}")
    return (
        _CHROMOSOME_RANK[match.group("chr").upper()],
        int(match.group("pos")),
        match.group("ref").upper(),
        match.group("alt").upper(),
    )


def _sorted_variants(variants: set[str]) -> list[str]:
    """`variants` sorted by genomic position (`_genomic_position_key`)."""
    return sorted(variants, key=_genomic_position_key)


def _restricted(data: _D, variants: list[str]) -> _D:
    """A copy of `data` over exactly `variants`, which it must all have, in that
    order; rebuilt through its constructor, so `X` and the checks are redone."""
    return type(data)(data.data[:, variants].copy())


def _padded(data: _D, variants: list[str]) -> _D:
    """A copy of `data` over `variants`, in that order: its own variants keep their
    values; the others get zero coverage (0 in `_LAYER_TOTAL_ALLELES` and
    `_LAYER_VARIANT_ALLELES`) and missing values (NaN) in every other layer, `var`
    column and `varm` entry. `obs`, `obsm` and `uns` are copied unchanged.
    """
    adata = data.data
    own_index = {name: j for j, name in enumerate(adata.var_names)}
    source = np.array([own_index.get(name, -1) for name in variants])
    measured = source >= 0

    def widen(matrix: np.ndarray, fill: float, *, axis: int) -> np.ndarray:
        """`matrix` with its variant axis (`axis`) laid out as `variants`."""
        values = np.asarray(matrix)
        dtype = values.dtype if fill == 0 else np.result_type(values.dtype, np.float64)
        shape = list(values.shape)
        shape[axis] = len(variants)
        out = np.full(shape, fill, dtype=dtype)
        if axis == 1:
            out[:, measured] = values[:, source[measured]]
        else:
            out[measured] = values[source[measured]]
        return out

    layers = {
        name: widen(
            values,
            0 if name in (_LAYER_TOTAL_ALLELES, _LAYER_VARIANT_ALLELES) else np.nan,
            axis=1,
        )
        for name, values in adata.layers.items()
    }
    varm: dict[str, object] = {}
    for name, values in adata.varm.items():
        if isinstance(values, pd.DataFrame):
            table = values.copy()
            table.index = adata.var_names
            varm[name] = table.reindex(variants)
        else:
            varm[name] = widen(values, np.nan, axis=0)

    padded = ad.AnnData(
        X=None,
        obs=adata.obs.copy(),
        var=adata.var.reindex(variants),
        layers=layers,
        varm=varm,
        obsm={name: values.copy() for name, values in adata.obsm.items()},
        uns=copy.deepcopy(dict(adata.uns)),
    )
    return type(data)(padded)


def _log_uncovered(
    variants: list[str], *, measured_by: str, missing_in: str, action: str
) -> None:
    """Warn about the `variants` that `measured_by` has but `missing_in` lacks."""
    if variants:
        logger.warning(
            "%d variant(s) of the %s are not covered by the %s and are %s: %s",
            len(variants),
            measured_by,
            missing_in,
            action,
            variants,
        )


def reconcile_variants(
    capp_data: CappseqData, other: "SingleCellData | ClonalStructure"
) -> "tuple[CappseqData, SingleCellData | ClonalStructure]":
    """Bring CAPP-seq data and a second object onto one common variant set.

    - **With single-cell data** (two technologies measuring variants): the union of
      their variants. Each data set is padded with zero coverage (0 total and 0 alt
      reads) for the variants only the other one measured, so they contribute
      nothing to its likelihood; other layers, extra `var` columns and `varm`
      entries get missing values (NaN) there.
    - **With a clonal structure**: the shared variants only. `CappseqModel` needs
      both over the same variants, and padding a structure would mean inventing
      genotypes for variants it doesn't describe.

    Either way the variants come sorted by genomic position (chromosome 1-22, X, Y,
    M/MT, then position), a warning lists the variants one side doesn't cover, and
    both results are new objects (the inputs are left unchanged). Matching is by
    variant id (`chr<chrom>:<pos>:<ref>/<alt>`); differently written ids of the same
    variant (e.g. indels) are not recognised as equal.

    Args:
        capp_data: The CAPP-seq data.
        other: A `SingleCellData` or `ClonalStructure`.

    Returns:
        `(capp_data, other)` over the common variant set, each of its input's type.

    Raises:
        TypeError: if `other` is neither a `SingleCellData` nor a `ClonalStructure`.
        ValueError: if the two have different `uns["reference_genome"]` entries, or
            share no variant.
    """
    if not isinstance(other, (SingleCellData, ClonalStructure)):
        raise TypeError(
            "other must be a SingleCellData or ClonalStructure, got "
            f"{type(other).__name__}."
        )
    capp_genome = capp_data.data.uns.get(_UNS_REFERENCE_GENOME)
    other_genome = other.data.uns.get(_UNS_REFERENCE_GENOME)
    if capp_genome != other_genome:
        raise ValueError(
            f"The two have different {_UNS_REFERENCE_GENOME} entries: CAPP-seq data "
            f"{capp_genome!r}, {type(other).__name__} {other_genome!r}."
        )

    capp_variants, other_variants = (
        set(capp_data.variant_names),
        set(other.variant_names),
    )
    shared = capp_variants & other_variants
    if not shared:
        raise ValueError(
            "No variant is shared between the CAPP-seq data and the "
            f"{type(other).__name__}."
        )
    capp_only = _sorted_variants(capp_variants - other_variants)
    other_only = _sorted_variants(other_variants - capp_variants)

    if isinstance(other, ClonalStructure):
        _log_uncovered(
            capp_only,
            measured_by="CAPP-seq data",
            missing_in="clonal structure",
            action="dropped",
        )
        _log_uncovered(
            other_only,
            measured_by="clonal structure",
            missing_in="CAPP-seq data",
            action="dropped",
        )
        variants = _sorted_variants(shared)
        return _restricted(capp_data, variants), _restricted(other, variants)

    _log_uncovered(
        capp_only,
        measured_by="CAPP-seq data",
        missing_in="single-cell data",
        action="padded with zero coverage there",
    )
    _log_uncovered(
        other_only,
        measured_by="single-cell data",
        missing_in="CAPP-seq data",
        action="padded with zero coverage there",
    )
    variants = _sorted_variants(capp_variants | other_variants)
    return _padded(capp_data, variants), _padded(other, variants)


@dataclass(frozen=True)
class PurityHyperparameters:
    """Hyperparameters of the Gaussian-process prior on tumour purity over time.

    The prior is on the logit scale: ``logit purity ~ GP(logit(mean_purity), k)``
    with the squared-exponential kernel
    ``k(t, t') = amplitude**2 * exp(-(t - t')**2 / (2 * length_scale**2))``.
    Used by `CappseqModel.fit(mode="dependent", purity_hyperparameters=...)`; see
    `growth.purity_log_prior` and `growth.forecast_purity`.

    Attributes:
        length_scale: How fast purity can change, in pseudotime units: time points
            closer than about this are strongly correlated. Positive.
        amplitude: How far logit purity may deviate from its mean (about 95% of the
            prior mass within +-2 amplitude). Non-negative.
        mean_purity: Prior mean on the purity scale, in (0, 1); forecasts far from
            the observed time points return it.

    Raises:
        ValueError: if a value is out of range.
    """

    length_scale: float
    amplitude: float
    mean_purity: float

    def __post_init__(self) -> None:
        """Check the ranges."""
        if not (np.isfinite(self.length_scale) and self.length_scale > 0):
            raise ValueError(f"length_scale must be positive, got {self.length_scale}.")
        if not (np.isfinite(self.amplitude) and self.amplitude >= 0):
            raise ValueError(f"amplitude must be non-negative, got {self.amplitude}.")
        if not (0.0 < self.mean_purity < 1.0):
            raise ValueError(f"mean_purity must be in (0, 1), got {self.mean_purity}.")


@dataclass(frozen=True)
class ClonalEvolution:
    """Parameters of the clonal evolution model. Which fields are set depends on which
    `CappseqModel` fit mode this is for — `binomial_objective` (growth-rate model) needs
    `relative_fitness`/`initial_condition`; `independent_vaf_objective` (free per-time-point
    fractions) needs `clonal_fractions` instead. Fields irrelevant to a given use are left
    `None` rather than filled with placeholder values — `CappseqModel.check_compatible`/
    `check_compatible_independent` validate that the fields a given objective actually
    needs are present (not `None`) and correctly shaped, since this object can't see
    `structure`/`capp_data` to check that itself.

    Attributes:
        relative_fitness: Fitness of clones 1..n_clones-1 relative to clone 0 (the reference clone, fitness 1.0). Shape (n_clones - 1,).
        clone_first_appearance: Discretized time step at which each clone first appears. Shape (n_clones,).
        clonal_fractions: True clonal fractions at every discretized time step (resolution steps per pseudotime_points unit). Shape (n_clones, n_steps).
        resolution: Number of discretized time steps per pseudotime_points unit in `clonal_fractions`.
        initial_condition: Clonal fractions at pseudotime 0. Shape (n_clones,).
            Only founding clones' entries are used (the others are set to 0).
        appearance_fraction: Optional. Each clone's fraction at its appearance time,
            for clones appearing after the first time point (founding clones'
            entries are set to NaN). At that time the clones already present are
            scaled by 1 minus the sum of the entering fractions, so the trajectory
            jumps there. Shape (n_clones,). If None, an appearing clone enters with
            `growth.INITIAL_CLONE_FREQUENCY` instead (renormalised).
        pseudotime_points: The observed pseudotimes this evolution was fit/simulated against —
            a copy, not a live reference to any `CappseqData`. Auto-populated by
            `CappseqModel.fit()`/`SimulationData.simulate()`, always copied directly from the
            `capp_data` they used; not meant to be hand-supplied. `check_compatible`/
            `check_compatible_independent` re-verify it against `capp_data` on every use, so
            it can't silently drift out of sync with the data it's paired with at fit time.
            Lets `plot_fish` (below) be genuinely self-contained.
        purity: Optional. Tumour purity at each of `pseudotime_points`, in (0, 1).
            With it, clone 0 (healthy) has fraction ``1 - purity`` and no dynamics,
            and the tumour clones share ``purity`` by the growth model run without
            clone 0 (`growth.clonal_fractions_with_purity`). Shape (n_timepoints,).
        purity_hyperparameters: Optional. The `PurityHyperparameters` the purity was
            fitted with, so forecasts use the same Gaussian process.
    """

    relative_fitness: jnp.ndarray | None = None
    clone_first_appearance: jnp.ndarray | None = None
    clonal_fractions: jnp.ndarray | None = None
    resolution: int | None = None
    initial_condition: jnp.ndarray | None = None
    pseudotime_points: jnp.ndarray | None = None
    appearance_fraction: jnp.ndarray | None = None
    purity: jnp.ndarray | None = None
    purity_hyperparameters: PurityHyperparameters | None = None

    def __post_init__(
        self,
    ) -> None:  ### Keep lightweight, as clonal structures might have the be generated many times throughout MCMC
        """Cross-validate whichever fields were actually provided (every field is
        optional — see class docstring), default `clone_first_appearance` to all-zeros
        when it's unset but other fields imply `n_clones`, and zero out
        `initial_condition` for any clone that isn't a founder (per the defaulted or
        given `clone_first_appearance`).

        `appearance_fraction`'s entries for founding clones are set to NaN.

        Raises:
            ValueError: if the provided fields imply different `n_clones`; if
                `clonal_fractions`' time-step count doesn't match `pseudotime_points`;
                or if an appearing clone's `appearance_fraction` is not in (0, 1), or
                the fractions of the clones appearing at one time sum to 1 or more
                (not checked while JAX traces the values, e.g. inside the fit).
        """
        # Every field is optional (see class docstring) — validate n_clones agreement only
        # across whichever fields are actually provided, rather than requiring all of them.
        implied_n_clones = {}
        if self.relative_fitness is not None:
            implied_n_clones["relative_fitness"] = self.relative_fitness.shape[0] + 1
        if self.clone_first_appearance is not None:
            implied_n_clones["clone_first_appearance"] = (
                self.clone_first_appearance.shape[0]
            )
        if self.clonal_fractions is not None:
            implied_n_clones["clonal_fractions"] = self.clonal_fractions.shape[0]
        if self.initial_condition is not None:
            implied_n_clones["initial_condition"] = self.initial_condition.shape[0]
        if self.appearance_fraction is not None:
            implied_n_clones["appearance_fraction"] = self.appearance_fraction.shape[0]
        if len(set(implied_n_clones.values())) > 1:
            raise ValueError(
                f"Inconsistent n_clones across provided fields: {implied_n_clones}"
            )

        if (
            self.clonal_fractions is not None
            and self.pseudotime_points is not None
            and self.clonal_fractions.shape[1] != self.pseudotime_points.shape[0]
        ):
            raise ValueError(
                f"clonal_fractions has {self.clonal_fractions.shape[1]} time step(s), "
                f"pseudotime_points has {self.pseudotime_points.shape[0]}."
            )

        if self.clone_first_appearance is None and implied_n_clones:
            n_clones = next(iter(implied_n_clones.values()))
            object.__setattr__(self, "clone_first_appearance", jnp.zeros(n_clones))
        if self.initial_condition is not None:
            # Guaranteed non-None here: initial_condition being set means
            # implied_n_clones was non-empty above, so the block just above always
            # defaults clone_first_appearance to zeros when it wasn't already set —
            # but that's established via object.__setattr__ on a previous line, which
            # type checkers can't trace back to this attribute read. Bind to a local
            # and guard-raise (rather than cast/assert) so the invariant is both
            # verified for type-narrowing purposes and enforced at runtime — if it's
            # ever violated (e.g. by a future edit above), this fails loudly instead
            # of silently comparing against None.
            clone_first_appearance = self.clone_first_appearance
            if clone_first_appearance is None:
                raise ValueError(
                    "initial_condition is set but clone_first_appearance is still "
                    "None — this should never happen (would mean implied_n_clones "
                    "was empty above despite initial_condition being one of the "
                    "fields it's built from)."
                )
            is_founder = clone_first_appearance == jnp.min(clone_first_appearance)
            object.__setattr__(
                self,
                "initial_condition",
                jnp.where(is_founder, self.initial_condition, 0.0),
            )
        if self.appearance_fraction is not None:
            self._set_appearance_fraction()
        if self.purity is not None:
            self._check_purity()

    def _check_purity(self) -> None:
        """Length against `pseudotime_points` (if set); values in (0, 1) (concrete
        values only: inside a JAX trace the fit's logit parametrisation keeps them
        valid)."""
        purity = self.purity
        assert purity is not None  # only called when purity is set
        if (
            self.pseudotime_points is not None
            and jnp.shape(purity)[0] != jnp.shape(self.pseudotime_points)[0]
        ):
            raise ValueError(
                f"purity has {jnp.shape(purity)[0]} value(s), pseudotime_points has "
                f"{jnp.shape(self.pseudotime_points)[0]}."
            )
        if isinstance(purity, jax.core.Tracer):
            return
        values = np.asarray(purity, dtype=float)
        if not np.all((values > 0) & (values < 1)):
            raise ValueError(f"purity must be in (0, 1), got {values.tolist()}.")

    def _set_appearance_fraction(self) -> None:
        """NaN for founding clones; check the appearing clones' values (concrete
        values only: inside a JAX trace the fit's parametrisation keeps them valid)."""
        appearance = jnp.asarray(self.clone_first_appearance)
        is_founder = appearance == jnp.min(appearance)
        seeds = jnp.where(
            is_founder, jnp.nan, jnp.asarray(self.appearance_fraction, dtype=float)
        )
        object.__setattr__(self, "appearance_fraction", seeds)
        if isinstance(seeds, jax.core.Tracer) or isinstance(
            appearance, jax.core.Tracer
        ):
            return
        values = np.asarray(seeds)
        times = np.asarray(appearance)
        appearing = ~np.asarray(is_founder)
        outside = appearing & ~((values > 0) & (values < 1))
        if outside.any():
            raise ValueError(
                "appearance_fraction must be in (0, 1) for every appearing clone; "
                f"got {values[outside].tolist()} for clone(s) "
                f"{np.flatnonzero(outside).tolist()}."
            )
        for time in np.unique(times[appearing]):
            total = float(values[appearing & (times == time)].sum())
            if total >= 1.0:
                raise ValueError(
                    "The appearance_fraction values of the clones appearing at "
                    f"{float(time)} sum to {total}; they must sum to less than 1."
                )

    def plot_fish(
        self,
        *,
        path: str | Path | None = None,
        ax: "Axes | None" = None,
        n_smooth_points: int = 500,
        title: str | None = None,
        most_recent_time_point: float | None = None,
        end_time: float | None = None,
    ) -> "Axes":
        """Fish plot (stacked-area / Muller-style plot) of clonal fractions over
        `self.pseudotime_points`.

        Which of two modes is used is chosen automatically from which fields are set:
        - `clonal_fractions` set (independent-mode fit result): plotted directly at
          `self.pseudotime_points`, assumed to align 1:1 with its columns — no
          smoothing, since there is no growth model to interpolate with.
        - `relative_fitness`/`initial_condition` set (dependent/growth-rate-mode fit
          result): a smooth curve is computed via `growth.py`'s growth-rate model,
          evaluated at `n_smooth_points` points evenly spaced across
          `self.pseudotime_points`'s range (matching the old script's
          `jnp.linspace(0, max(pseudotime_points), 500)`). If `clone_first_appearance`
          describes genuine appearance-time heterogeneity (not every clone founding at
          the same time), those exact appearance times are folded into the smooth grid
          and `growth.predict_clonal_fractions_with_appearing_subclones` is used — it
          requires every `clone_first_appearance` value to be exactly one of the
          timepoints it's evaluated at. Otherwise the plain
          `growth.predict_clonal_fraction_timepoints` is used. With
          `appearance_fraction` set, the curves jump at each appearance time: the
          appearing clone enters with its fraction, the others drop to make room.
          With `purity` set, `growth.predict_clonal_fractions_with_purity` is used:
          the tumour clones stack up to the purity (the fitted values at the
          observed time points, the Gaussian process's forecast between and after
          them); clone 0 (1 - purity) is not drawn.

        Args:
            path: If given, save the figure here via `savefig` (300 DPI, matching the
                old script). If `None`, the figure is left for the caller to show/save.
            ax: Existing matplotlib axes to draw on. A new figure/axes is created if `None`.
            n_smooth_points: Number of points for the smooth growth-rate curve
                (dependent mode only; ignored in independent mode).
            title: Plot title. Defaults to a generic title naming which mode was used.
            most_recent_time_point: If given, draws a vertical dashed line there and
                fades the plot out after it (matching the old script's "last
                measurement" behavior).
            end_time: If given, the curve runs to this time instead of the last
                observed time point (a projection with the growth model, and with
                the purity forecast if `purity` is set). Growth-model results only;
                at least the last observed time point.

        Returns:
            The matplotlib `Axes` the plot was drawn on.

        Raises:
            ValueError: if `pseudotime_points` is `None` (normally populated by
                `CappseqModel.fit()`/`SimulationData.simulate()`), or if neither
                `clonal_fractions` nor `relative_fitness` + `initial_condition` is set —
                there is nothing to plot; if `end_time` is given for
                `clonal_fractions` or lies before the last observed time point; if
                `purity` is set without `purity_hyperparameters`.
        """
        if self.pseudotime_points is None:
            raise ValueError(
                "pseudotime_points is not set — nothing to plot against. This is normally "
                "populated automatically by CappseqModel.fit()/SimulationData.simulate()."
            )

        # Deferred: matplotlib is only needed for plotting — don't force every import
        # of this module to pay its import cost (or require it installed at all).
        from matplotlib import pyplot as plt

        # Deferred: growth.py imports from this module, so importing it at module level
        # here would be circular (see module docstring / growth.py's docstring).
        from inscite_py import growth

        timepoints = jnp.asarray(self.pseudotime_points)

        if self.clonal_fractions is not None:
            if end_time is not None:
                raise ValueError(
                    "end_time needs a growth model; clonal_fractions alone can't be "
                    "projected past the observed time points."
                )
            times = timepoints
            predicted_fractions = self.clonal_fractions
        elif self.relative_fitness is not None and self.initial_condition is not None:
            last_observed = float(jnp.max(timepoints))
            if end_time is not None and end_time < last_observed:
                raise ValueError(
                    f"end_time ({end_time}) lies before the last observed time point "
                    f"({last_observed})."
                )
            times = jnp.linspace(
                jnp.min(timepoints),
                last_observed if end_time is None else end_time,
                n_smooth_points,
            )
            # __post_init__ always defaults clone_first_appearance to zeros whenever
            # relative_fitness/initial_condition are set (see its docstring) — so it
            # being None here would mean that invariant was somehow violated. Fail
            # loudly rather than silently falling back to the non-appearance-aware
            # growth model below, which would mask the bug instead of surfacing it.
            # This guard-clause form (raise, then use unconditionally) is also what
            # lets type checkers narrow clone_first_appearance to non-None for the
            # rest of this block — narrowing wouldn't survive being folded into a
            # separate `has_heterogeneous_appearance` bool checked afterward instead.
            clone_first_appearance = self.clone_first_appearance
            if clone_first_appearance is None:
                raise ValueError(
                    "clone_first_appearance is unexpectedly None despite "
                    "relative_fitness/initial_condition being set — __post_init__ "
                    "should have defaulted it to zeros. This should never happen."
                )
            if self.purity is not None:
                times = jnp.sort(
                    jnp.unique(
                        jnp.concatenate([times, clone_first_appearance, timepoints])
                    )
                )
                predicted_fractions = growth.predict_clonal_fractions_with_purity(
                    self, times
                )
            elif not bool(jnp.all(clone_first_appearance == clone_first_appearance[0])):
                times = jnp.sort(
                    jnp.unique(jnp.concatenate([times, clone_first_appearance]))
                )
                predicted_fractions = (
                    growth.predict_clonal_fractions_with_appearing_subclones(
                        self, times
                    )
                )
            else:
                predicted_fractions = growth.predict_clonal_fraction_timepoints(
                    self, times
                )
        else:
            raise ValueError(
                "Nothing to plot: ClonalEvolution needs either clonal_fractions, or "
                "relative_fitness and initial_condition, to be set."
            )

        n_clones = predicted_fractions.shape[0]
        times_np = np.asarray(times)
        predicted_fractions_np = np.asarray(predicted_fractions)

        if ax is None:
            fig, ax = plt.subplots(figsize=(14, 7), facecolor="white")
        else:
            # ax.figure is typed Figure | SubFigure (an Axes could in principle live
            # inside a SubFigure); root=True walks up to the actual top-level Figure,
            # which is what savefig/tight_layout need — always a real Figure in
            # practice (every Axes is attached to one), never None. A `cast` (not an
            # `assert`, which python -O strips) documents that for type checkers with
            # no runtime behavior either way — there's nothing here worth checking at
            # runtime, since a None here isn't a state we could sensibly recover from.
            fig = cast("Figure", ax.get_figure(root=True))

        if most_recent_time_point is not None:
            split_idx = int(np.searchsorted(times_np, most_recent_time_point))
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            # Default to the plain color cycle; overridden below with the actual
            # colors stackplot picked, if the first (pre-split) segment was drawn at
            # all — set unconditionally up front (rather than checked for `None`
            # further down) so it's always bound by the time it's used, however the
            # two `if`s below play out.
            used_colors = colors[: n_clones - 1]
            if split_idx > 0:
                polycollections = ax.stackplot(
                    times_np[: split_idx + 1],
                    predicted_fractions_np[1:, : split_idx + 1],
                    labels=[f"Clone {i + 1}" for i in range(n_clones - 1)],
                    baseline="sym",
                    alpha=1.0,
                )
                used_colors = [poly.get_facecolor()[0] for poly in polycollections]
            if split_idx < len(times_np) - 1:
                n_fade_points = len(times_np) - split_idx
                alpha_values = np.linspace(1.0, 0.0, n_fade_points)
                for i in range(n_fade_points - 1):
                    time_segment = times_np[split_idx + i : split_idx + i + 2]
                    fraction_segment = predicted_fractions_np[
                        1:, split_idx + i : split_idx + i + 2
                    ]
                    ax.stackplot(
                        time_segment,
                        fraction_segment,
                        # get_facecolor()'s stubbed return element type is broader
                        # than stackplot's `colors: Iterable[ColorType] | None` —
                        # a mismatch between matplotlib's own stubs, not a real type
                        # error (this is the standard way to reuse a previous plot's
                        # colors, and get_facecolor() always returns valid color
                        # specs at runtime).
                        colors=cast("list[ColorType]", used_colors),
                        baseline="sym",
                        alpha=alpha_values[i],
                    )
            ax.axvline(
                x=most_recent_time_point,
                color="black",
                linestyle="--",
                linewidth=2,
                label="Last measurement",
            )
        else:
            ax.stackplot(
                times_np,
                predicted_fractions_np[1:],
                labels=[f"Clone {i + 1}" for i in range(n_clones - 1)],
                baseline="sym",
            )

        current_ylim = ax.get_ylim()
        ax.set_ylim(current_ylim[0], current_ylim[1])
        y_ticks = ax.get_yticks()
        shifted_labels = [
            f"{abs(tick - current_ylim[0]):.2f}" if tick >= current_ylim[0] else ""
            for tick in y_ticks
        ]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(shifted_labels)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            prop={"size": 14, "weight": "semibold"},
            labelcolor="#1D3557",
        )

        if title is None:
            mode = (
                "Independent per-timepoint fractions"
                if self.clonal_fractions is not None
                else "Growth-rate model"
            )
            title = f"Fish Plot of Clonal Evolution ({mode})"
        ax.set_title(title, fontsize=16, fontweight="semibold", pad=10, color="#1D3557")
        ax.set_xlabel(
            "Pseudotime",
            fontsize=16,
            fontweight="semibold",
            labelpad=10,
            color="#1D3557",
        )
        ax.set_ylabel(
            "Relative Abundance",
            fontsize=16,
            fontweight="semibold",
            labelpad=10,
            color="#1D3557",
        )
        ax.tick_params(axis="both", which="major", labelsize=14)
        fig.tight_layout()

        if path is not None:
            fig.savefig(path, dpi=300)

        return ax
