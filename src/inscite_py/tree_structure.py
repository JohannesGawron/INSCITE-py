"""Converting a `Tree` into a `ClonalStructure`, so a tree can be scored by the
existing `CappseqModel`.

Every node becomes a clone: node ``v`` is clone ``"v"`` (the same id
`SingleCellModel.assign_cells_by_max_posterior` gives cells attached to ``v``), and
the root is row 0, i.e. clone 0, healthy tissue, whether or not it carries
mutations. The genotypes are the tree's ``genotype_alt``/``genotype_total``.

Variant sets: the tree's variants are the master, and each data source scores only
the tree variants it measures. The output therefore has the variants that the tree
and the variant source share, in the source's order (as `CappseqModel` requires).
Tree variants the source lacks are dropped with a warning; source variants the tree
lacks are left out.
"""

import logging
from collections import OrderedDict

import numpy as np
import pandas as pd

from inscite_py.tree import Tree
from inscite_py.types import ClonalStructure, VariantData

logger = logging.getLogger(__name__)


class TreeToStructure:
    """Converts trees into `ClonalStructure`s over the variants of a fixed source.

    Build it once, e.g. before an MCMC run, and call it on each tree. Results
    without a cell assignment (uniform proportions) are kept in a small LRU cache
    keyed by the tree, so a tree that was already converted costs a lookup.

    A cached result is returned as the same object on every hit: don't modify a
    returned structure in place.

    Attributes:
        variants: The variant source, any validated `VariantData` (normally the
            `CappseqData` the structures will be scored against). Only its variant
            order, `var` and `uns` are used.
        cache_size: Most trees kept in the cache; 0 disables it.
    """

    def __init__(self, variants: VariantData, *, cache_size: int = 128) -> None:
        """Store the variant source and set up the cache.

        Raises:
            ValueError: if ``cache_size`` is negative.
        """
        if cache_size < 0:
            raise ValueError(f"cache_size must be non-negative, got {cache_size}.")
        self.variants = variants
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, ClonalStructure] = OrderedDict()
        # Per tree variant set: the source restricted to the shared variants, and
        # the tree's column for each of them (in the source's order).
        self._restrictions: dict[tuple[str, ...], tuple[VariantData, np.ndarray]] = {}

    def __call__(
        self, tree: Tree, *, cell_assignment: pd.Series | None = None
    ) -> ClonalStructure:
        """The `ClonalStructure` of ``tree``: one clone per node.

        Args:
            tree: The tree to convert.
            cell_assignment: Optional cell → clone id (as returned by
                `SingleCellModel.assign_cells_by_max_posterior`). If given, each
                clone's proportion is its share of the assigned cells; missing
                values (unassigned cells) are left out. Otherwise the proportions
                are uniform. Only uniform results are cached.

        Returns:
            A `ClonalStructure` with clones ``"0"``, ..., ``"n_nodes - 1"`` in node
            order, over the shared variants in the source's order.

        Raises:
            ValueError: if the tree shares no variant with the source, or the cell
                assignment names a clone the tree lacks or assigns no cell.
        """
        key = (tree.variant_names, *tree.as_key())
        if cell_assignment is None:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        source, columns = self._restriction(tree.variant_names)
        clone_ids = [str(node) for node in range(tree.n_nodes)]
        if cell_assignment is None:
            proportions = np.full(tree.n_nodes, 1.0 / tree.n_nodes)
        else:
            proportions = _proportions_from_assignment(cell_assignment, clone_ids)

        structure = ClonalStructure.from_genotypes(
            variants=source,
            clone_ids=clone_ids,
            variant_alleles=tree.genotype_alt[:, columns],
            total_alleles=tree.genotype_total[:, columns],
            relative_proportions=proportions,
        )

        if cell_assignment is None and self.cache_size > 0:
            self._cache[key] = structure
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return structure

    def _restriction(
        self, tree_variants: tuple[str, ...]
    ) -> tuple[VariantData, np.ndarray]:
        """The source restricted to the variants it shares with the tree, and the
        tree's column of each shared variant, in the source's order. Computed (and
        the warning about tree variants the source lacks logged) once per tree
        variant set.
        """
        restriction = self._restrictions.get(tree_variants)
        if restriction is not None:
            return restriction

        tree_column = {name: j for j, name in enumerate(tree_variants)}
        source_names = list(self.variants.variant_names)
        shared = [name for name in source_names if name in tree_column]
        if not shared:
            raise ValueError(
                "No variant is shared between the tree and the variant source; "
                "nothing is left to build a structure over."
            )
        in_source = set(source_names)
        missing = [name for name in tree_variants if name not in in_source]
        if missing:
            logger.warning(
                "%d of the tree's %d variants are not in the variant source and are "
                "left out of its clonal structures: %s",
                len(missing),
                len(tree_variants),
                missing,
            )

        if len(shared) == len(source_names):
            source = self.variants
        else:
            keep = np.isin(np.asarray(source_names), shared)
            source = type(self.variants)(self.variants.data[:, keep].copy())
        columns = np.array([tree_column[name] for name in shared], dtype=np.intp)
        restriction = (source, columns)
        self._restrictions[tree_variants] = restriction
        return restriction


def _proportions_from_assignment(
    cell_assignment: pd.Series, clone_ids: list[str]
) -> np.ndarray:
    """Each clone's share of the assigned cells; unassigned (missing) cells are
    left out.

    Raises:
        ValueError: if a cell is assigned to a clone not in ``clone_ids``, or no
            cell is assigned.
    """
    assigned = cell_assignment.dropna().astype(str)
    if assigned.empty:
        raise ValueError("No cell is assigned to a clone; can't compute proportions.")
    unknown = sorted(set(assigned) - set(clone_ids))
    if unknown:
        raise ValueError(
            f"Cells are assigned to clone(s) the tree lacks: {unknown[:5]} "
            f"(the tree's clones are {clone_ids[0]}..{clone_ids[-1]})."
        )
    counts = assigned.value_counts().reindex(clone_ids, fill_value=0)
    return counts.to_numpy(dtype=float) / len(assigned)
