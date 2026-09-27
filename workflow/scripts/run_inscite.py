"""Load the B-SCITE-derived clonal structure and the CAPP-seq longitudinal data,
plot both, fit INSCITE in both modes, and plot the fitted dynamics — the
growth-rate (`"dependent"`) mode's plot additionally projects a bit into the near
future, since only that mode has a parametric growth model to extrapolate with; the
`"independent"` mode's plot is retrospective only (free per-timepoint fractions,
no dynamics model to extend beyond the observed timepoints).

`bscite_clonal_structure`'s `clonal_structure.h5ad` and `preprocess_cappseq`'s
`cappseq_data.h5ad` are built independently (see their own module docstrings) and
don't have to share the exact same variant panel — B-SCITE's final mutation set can
drop or add variants relative to what CAPP-seq itself called. `CappseqModel`/`Inscite`
require the two to share the exact same variants, in the exact same order, so
`reconcile_variants` below restricts both to their shared variants first (any
variant present in only one is dropped, with a warning) — a from-scratch
reimplementation of `inscite_py.types`'s own `reconcile_variants`, which is currently
commented out there as dead draft code (still written against a pre-AnnData-backed
API from an earlier version of these classes; verified by reading it, not just
assumed).

Needs `inscite_py` installed (unlike `preprocess_bscite.py`/`compress_bscite_tree.py`,
which avoid it to stay usable in the workflow's lightweight conda env) — runs in the
ambient `workflow` pixi env, no `conda:` on its rule.
"""

import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inscite_py.cli import InsciteResults
    from inscite_py.types import CappseqData, ClonalEvolution, ClonalStructure

logger = logging.getLogger(__name__)


def reconcile_variants(
    reads: "CappseqData", structure: "ClonalStructure"
) -> tuple["CappseqData", "ClonalStructure"]:
    """Restrict `reads` and `structure` to their shared variants, in a common
    (sorted) order — see module docstring for why this is needed and why it isn't
    just `inscite_py.types.reconcile_variants` (currently dead code there).

    Implemented as a plain AnnData slice + reconstruction (`CappseqData(sliced)`/
    `ClonalStructure(sliced)`) rather than routing back through `from_matrices`:
    slicing preserves every existing obs/uns/var annotation as-is, and
    reconstructing through the class's own constructor re-runs `__post_init__`
    (recomputes `X`/VAFs on the restricted panel, re-validates), so the result is
    exactly as if it had been built from the restricted data from the start.

    Raises:
        ValueError: if `reads` and `structure` share no variants at all.
    """
    # Deferred: only this function needs inscite_py's actual classes at runtime (the
    # module-level TYPE_CHECKING import above is type-only) -- see module docstring.
    from inscite_py.types import CappseqData, ClonalStructure

    reads_variants = set(reads.variant_names)
    structure_variants = set(structure.variant_names)
    shared_variants = sorted(reads_variants & structure_variants)
    if not shared_variants:
        raise ValueError(
            "no variants are shared between the CAPP-seq read-count data and the "
            "clonal structure"
        )

    dropped_variants = (reads_variants | structure_variants) - set(shared_variants)
    if dropped_variants:
        logger.warning(
            "Dropping %d variant(s) not present in both the CAPP-seq data and the "
            "clonal structure: %s",
            len(dropped_variants),
            sorted(dropped_variants)[:10],
        )

    return (
        CappseqData(reads.data[:, shared_variants].copy()),
        ClonalStructure(structure.data[:, shared_variants].copy()),
    )


def project_into_the_future(
    evolution: "ClonalEvolution", *, horizon: float, n_points: int = 25
) -> tuple["ClonalEvolution", float]:
    """A copy of `evolution` (dependent-mode result: `relative_fitness`/
    `initial_condition` set, `clonal_fractions` None) whose `pseudotime_points`
    extend `horizon` pseudotime units past its last observed one, for `plot_fish` to
    smooth/extrapolate over via its own growth-rate model.

    Not meaningful for an independent-mode result (no growth model to extrapolate
    with) -- never call this with one.

    Returns:
        `(extended_evolution, last_observed_pseudotime)` -- the latter is meant to be
        passed straight to `plot_fish`'s `most_recent_time_point`, so the plot fades
        out the projected (not actually observed) region.
    """
    import jax.numpy as jnp

    last_observed = float(jnp.max(evolution.pseudotime_points))
    future = jnp.linspace(last_observed, last_observed + horizon, n_points)[1:]
    extended = jnp.concatenate([evolution.pseudotime_points, future])
    return dataclasses.replace(evolution, pseudotime_points=extended), last_observed


def run(
    *,
    clonal_structure_path: str | Path,
    cappseq_data_path: str | Path,
    fix_initial_timepoint: bool,
    n_restarts: int,
    random_seed: int | None,
    prediction_horizon: float,
    structure_plot_path: str | Path,
    cappseq_plot_path: str | Path,
    independent_fish_plot_path: str | Path,
    dependent_fish_plot_path: str | Path,
) -> None:
    """Load both h5ads, reconcile their variant panels, plot the raw data, fit
    INSCITE in both modes, and plot the fitted dynamics. See module docstring.
    """
    # Deferred: matplotlib needs a non-interactive backend before pyplot is touched
    # anywhere (this script never shows a window, only saves figures), and the rest
    # of inscite_py is only needed here, not by anything imported at module level.
    import matplotlib

    matplotlib.use("Agg")

    from inscite_py.cli import Inscite
    from inscite_py.types import CappseqData, ClonalStructure

    capp_data = CappseqData.from_h5ad(cappseq_data_path)
    structure = ClonalStructure.from_h5ad(clonal_structure_path)
    capp_data, structure = reconcile_variants(capp_data, structure)

    for output_path in (
        structure_plot_path,
        cappseq_plot_path,
        independent_fish_plot_path,
        dependent_fish_plot_path,
    ):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # structure.plot's own defaults already cluster both variants (rows) and clones
    # (columns) hierarchically; capp_data.plot reuses structure's variant order
    # (row_order) instead of computing its own, independent clustering, so the two
    # plots' variant rows line up directly.
    structure.plot(path=structure_plot_path, title="B-SCITE-derived clonal structure")
    capp_data.plot(
        path=cappseq_plot_path,
        title="CAPP-seq variant allele frequencies",
        row_order=structure.variant_order(),
    )

    model = Inscite(capp_data=capp_data, structure=structure)

    independent_results: InsciteResults = model.fit(
        mode="independent",
        fix_initial_timepoint=fix_initial_timepoint,
        n_restarts=n_restarts,
        random_seed=random_seed,
    )
    independent_results.clonal_evolution.plot_fish(
        path=independent_fish_plot_path,
        title="INSCITE fit (independent mode) — observed only, no future projection",
    )

    dependent_results: InsciteResults = model.fit(
        mode="dependent",
        fix_initial_timepoint=fix_initial_timepoint,
        n_restarts=n_restarts,
        random_seed=random_seed,
    )
    projected_evolution, last_observed = project_into_the_future(
        dependent_results.clonal_evolution, horizon=prediction_horizon
    )
    projected_evolution.plot_fish(
        path=dependent_fish_plot_path,
        title="INSCITE fit (growth-rate mode) — projected into the near future",
        most_recent_time_point=last_observed,
    )


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    run(
        clonal_structure_path=smk.input.clonal_structure,
        cappseq_data_path=smk.input.cappseq_data,
        fix_initial_timepoint=smk.params.fix_initial_timepoint,
        n_restarts=smk.params.n_restarts,
        random_seed=smk.params.random_seed,
        prediction_horizon=smk.params.prediction_horizon,
        structure_plot_path=smk.output.structure_plot,
        cappseq_plot_path=smk.output.cappseq_plot,
        independent_fish_plot_path=smk.output.independent_fish_plot,
        dependent_fish_plot_path=smk.output.dependent_fish_plot,
    )
