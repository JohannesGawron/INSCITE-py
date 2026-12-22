# INSCITE-py

Infers clonal evolution dynamics of a tumor by fitting a model of clonal growth to
longitudinal circulating tumor DNA (ctDNA / CAPP-seq) variant allele frequencies
(VAFs), given a fixed clonal genotype (typically derived from single-cell DNA
sequencing). The model fits either a fitness-based exponential growth model or free
per-timepoint clone frequencies to the observed CAPP-seq read counts, and can
visualize the result as a "fish plot" (stacked-area / Muller-style plot) of clonal
abundance over pseudotime.

## Scientific idea

1. **`CappseqData`** holds longitudinal, bulk CAPP-seq read counts (depth +
   supporting reads per variant, per observed pseudotime) — but not which clone each
   read came from.
2. **`ClonalStructure`** holds a fixed clonal genotype (which clones exist, what
   variants each carries) — given directly, or derived from single-cell DNA-seq data
   (`SingleCellData`) via `ClonalStructure.from_scDNA`, given a cell → clone
   assignment.
3. **`CappseqModel`** (wrapped by the user-facing `Inscite` class) pairs a fixed
   `CappseqData` + `ClonalStructure` and asks: *given the clones' known genotypes,
   what mixture of clones at each timepoint best explains the observed bulk CAPP-seq
   read counts?* It optimizes a `ClonalEvolution` (the fitted parameters) against a
   binomial read-count likelihood, in one of two modes:
   - **`mode="dependent"`** — clone fractions follow deterministic exponential
     growth from a per-clone fitness and initial condition, optionally with clones
     appearing partway through the observed history rather than all being present
     from the start. Each such clone enters at its appearance time with a fitted
     fraction (`ClonalEvolution.appearance_fraction`; the clones already present
     are scaled down to make room), so the trajectory jumps there: the clone's growth
     before its first observation is not modelled.
     With `purity_hyperparameters=PurityHyperparameters(...)` the dependent fit
     also fits the tumour purity at every time point (`ClonalEvolution.purity`):
     clone 0 (healthy) has fraction 1 − purity and no dynamics, and the tumour
     clones share the purity by the growth model, relative to the lowest-numbered
     tumour clone present at the first time point (fitness 1). The purity has a
     Gaussian-process prior on the logit scale with user-given length scale,
     amplitude and mean (MAP fit); `growth.forecast_purity` gives the GP's
     conditional mean at new times. Only in this mode. With
     `fix_initial_timepoint`, only the composition among tumour clones is fixed
     (the structure's proportions without clone 0, renormalised); the purity at
     the first time point is still fitted.
   - **`mode="independent"`** — clone fractions are free, fit separately at each
     timepoint with no temporal model.
4. **`SimulationData.simulate()`** is the generative counterpart: it samples a
   ground-truth `ClonalEvolution`/`ClonalStructure` and CAPP-seq reads from them,
   using the exact same growth/VAF math the fitting engine uses — for validating
   that fitting recovers a known ground truth.
   **`SingleCellSimulation.simulate_with_single_cells()`** adds single cells: one
   random tree drives both the CAPP-seq reads and per-time-point single-cell reads
   (same site model as `ReadCountLikelihood`, optional doublets), returning the tree
   and cell attachments as ground truth — for validating the tree search.
5. Results can be visualized directly: `ClonalEvolution.plot_fish()` (a fish plot of
   clonal fractions over time), and `CappseqData.plot()` / `ClonalStructure.plot()`
   (heatmaps of variant allele frequencies, rows clustered by trajectory similarity).

## Repository layout

```
src/inscite_py/
  __init__.py    # package init: enables jax's x64 mode, exposes Inscite/CappseqModel/SimulationData/SingleCellSimulation, ...
  types.py       # VariantData (AnnData-backed base) + CappseqData/SingleCellData/ClonalStructure,
                 # and ClonalEvolution (model parameters/results) — the shared data layer;
                 # depends on nothing else in this package
  growth.py      # pure clonal-growth/VAF math (no data-loading, no fitting); depends only on types.py
  model.py       # CappseqModel (the fitting engine) + SingleCellModel (early scaffold);
                 # depends on growth.py + types.py
  simulate.py    # SimulationData.simulate() (bulk) and SingleCellSimulation.simulate_with_single_cells()
                 # (single cells + bulk from one tree) — the generative counterparts to the
                 # fitting engine and the tree search, calling growth.py directly rather than
                 # depending on model.py
  cli.py         # Inscite / InsciteResults — the user-facing, statsmodels-style front-end
  data/          # legacy, pre-refactor loaders (cappseq.py, scdna.py) — not migrated to the
                 # current AnnData-based types yet; currently broken if imported (see below)
tests/
  test_types.py             # VariantData subclasses, ClonalEvolution
  test_growth.py            # growth model with appearing clones (appearance fractions)
  test_model.py             # CappseqModel: both fit modes, likelihood, appearance input
  test_cli.py               # Inscite / InsciteResults
  test_plot_fish_coverage.py  # plot_fish / CappseqData.plot / ClonalStructure.plot,
                              # including lazy-loading of matplotlib/scipy
  test_instability.py       # currently all commented out
notebooks/
  00_getting_started.qmd    # worked example: simulate, plot, fit both modes, compare to ground truth
sandbox/
  simulation_study.py, held_out_timepoint_study.py  # preliminary, ad hoc simulation studies
  comparing both fit modes and a naive single-variant VAF-tracking baseline; not part of the
  package or its test suite
docs/
  tutorials/     # quarto-rendered notebooks/ (generated, gitignored)
```

## Installation & running checks

Dependencies and tasks are managed with [pixi](https://pixi.sh)
(`pyproject.toml` / `pixi.lock`); core deps are `polars`, `matplotlib`, `jax` (with
`jax.config.update("jax_enable_x64", True)`), `anndata`, `pandas`, `pyarrow`.

```bash
pixi install
pixi run -e test test              # pytest --cov-report=term-missing --cov=src
pixi run -e test lint              # ruff check
pixi run -e test format-check       # ruff format --check
pixi run -e test typecheck          # pyright src/ (typecheck-ci uses mypy instead, for CI)
pixi run -e test docstring-cov      # interrogate src/ -v --fail-under=80
pixi run -e test check              # all of the above together
pixi run -e docs docs               # quarto-render notebooks/ into docs/tutorials/
```

There is no committed CI workflow in this repository yet (no `.github/workflows/`) —
the `check` task above is what a CI pipeline would need to run.

## Getting started

```python
import numpy as np
import jax.numpy as jnp
from inscite_py import Inscite, SimulationData

# Simulate a ground-truth clonal evolution and the CAPP-seq reads it would produce.
simulation = SimulationData.simulate(
    relative_fitness=jnp.array([1.3, 0.8]),
    n_variants=12,
    n_pseudotime_points=6,
    sequencing_depth_n=30.0,
    sequencing_depth_p=0.4,
    rng=np.random.default_rng(42),
)

# Fit clonal dynamics back to the simulated reads. The dependent fit needs each
# clone's first appearance; a simulation has no tree, so pass its ground truth.
model = Inscite(capp_data=simulation.capp_data, structure=simulation.structure)
results = model.fit(
    mode="dependent",
    clone_first_appearance=simulation.clonal_evolution.clone_first_appearance,
    n_restarts=10,
    random_seed=42,
)

print(results.clonal_evolution.relative_fitness)
print(results.neg_log_likelihood)

# Visualize: a fish plot of the fit, and model-free heatmaps of the raw data.
results.clonal_evolution.plot_fish(path="fish_plot.png")
simulation.capp_data.plot(path="raw_vafs.png")
simulation.structure.plot(path="clonal_structure.png")
```

`Inscite.from_matrices(...)`/`.from_csv(...)`/`.from_h5ad(...)` construct directly
from real CAPP-seq + clonal-structure data instead of simulating it — see their
docstrings for the expected matrix/file layout.

For a fuller worked example (both fit modes, subclones appearing partway through
history, comparing fitted trajectories to ground truth), see
`notebooks/00_getting_started.qmd`, or its rendered form in `docs/tutorials/` after
running the `docs` task above.

## Known limitations / good places to pick back up

- **Tree search is an MVP, reachable through `SingleCellModel`, not `Inscite`.**
  `SingleCellModel.search_tree(..., capp_data=...)` runs an MCMC over clonal trees
  scored on single-cell and CAPP-seq data jointly. `assign_cells_by_max_posterior`
  assigns cells to a tree's nodes, leaving weakly supported cells unassigned, and
  `tree_structure.TreeToStructure` converts the chosen tree into a `ClonalStructure`
  for `Inscite`/`CappseqModel`. Not built yet:
  - a `search_structure` front-end on `Inscite`;
  - moves that change the number of clones (the start tree fixes it);
  - learning the single-cell site-model parameters from the data.

  The CAPP-seq term is either the independent model, maximised over free clone
  fractions per time point (`cappseq_score="independent"`, default,
  `CappseqTreeScore`, ~0.3–0.4 s per iteration at ~180 clones) or, with
  `cappseq_score="dependent"`, the dependent growth-model fit on every tree
  (`DependentCappseqTreeScore`; clones dated from the tree). The dependent score
  compiles once per fit (~0.6 s per tree even at 4 clones) and uses the fit's value
  whether or not it converged, so a fit that stops early makes the score depend on
  the optimizer, not just the tree. The CAPP-seq term tends to dominate the joint
  score (`cappseq_weight` adjusts it). See `dev/tree_scaffold/ROADMAP.md`.

  In the joint search only clones present at the single-cell time point hold cells
  (`PresentAtTimeZeroAttachment`): a clone dated after 0 has its parent's
  single-cell genotype, and the uniform attachment prior would pull it under the
  node with most cells. Every tree variant must then be covered in the single cells
  or detected by CAPP-seq. Residual: the prior still counts nodes, not genotypes,
  so a node made present by one barely covered variant can still gain likelihood as
  a near-copy of a populated node (fitted node probabilities would remove that).
- **`InsciteResults.summary()` / `.plot()`** are stubs. The plotting itself already
  works standalone (`ClonalEvolution.plot_fish`, `CappseqData.plot`,
  `ClonalStructure.plot`) — it's just not wired into `InsciteResults` yet.
- **`CappseqModel.fit(mode="dependent")` dates the clones only for a tree.** Create
  the model with `single_cell_data` (and optionally `min_vaf`/`min_reads`, the
  CAPP-seq detection thresholds, both 0 by default). It then dates every variant
  once, at construction (`tree_structure.variant_first_appearance`): 0 (the
  single-cell sample) if the single-cell data covers it, otherwise its first
  CAPP-seq detection. `fit(mode="dependent", tree=...)` dates each clone by the
  variants it introduces (`tree_structure.clone_first_appearance`, ~10 µs), cheap
  enough for a fit per tree in an MCMC. Dates can also be passed directly
  (`clone_first_appearance=...`). A child may come out earlier than its parent;
  the tree search doesn't account for that yet. Each appearing clone's fraction at
  its appearance time is fitted (one parameter per clone), so a clone dated at its
  first detection can start at the fraction observed there.

  Possible follow-ups, not built:
  - dating the clones of a fixed `ClonalStructure` without a tree (e.g. from
    B-SCITE in the workflow; `fit` raises `NotImplementedError`): rebuild the tree
    from the structure's nested genotypes (each clone's parent is the clone with the
    largest proper subset of its variants), or load B-SCITE's `clonal_tree.*.tsv`,
    or let `Inscite` take a tree. Until then `workflow/scripts/run_inscite.py`'s
    dependent fit raises `NotImplementedError`;
  - drawing the unobserved growth of an appearing clone before its appearance time
    in `plot_fish` (e.g. a dashed back-extrapolation) instead of the jump;
  - exposing the detection thresholds `min_vaf`/`min_reads` in the CLI
    (`Inscite`). They are `CappseqModel` constructor fields now; `Inscite` doesn't
    pass them on, so through `Inscite` the dates can only be passed in;
  - dating a tree without single-cell data (now an error). The tree search lives on
    `SingleCellModel.search_tree`, so it always has single-cell data; once it is
    refactored to run without them (e.g. on CAPP-seq alone), a tree should be dated
    from CAPP-seq alone instead of being rejected;
  - using the growth model inside the tree search, so the dependent fit (and its
    dates) enters every proposed tree's score.
- **Clones founded by losing a variant** (deletion or loss of heterozygosity) can't
  be dated by detecting new reads: a loss only lowers a variant's VAF. Possible
  follow-up: date them by the first significant drop of the variant's VAF relative
  to variants every carrier shares (cancels burden changes), by the allele balance
  of nearby germline heterozygous SNPs and read depth, or by a profile likelihood
  over candidate appearance times. Losses are detectable only once the clone is a
  few percent of the tumour, so their dates would be later than for clones founded
  by a gain.
- **`data/cappseq.py` / `data/scdna.py`** are legacy, pre-refactor loaders, not
  migrated to the current AnnData-based types and not part of the primary
  AnnData-based workflow.
- A draft variant-reconciliation helper remains commented out in `types.py` and
  isn't wired into any real data-loading path yet.
