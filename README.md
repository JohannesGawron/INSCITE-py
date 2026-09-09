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
     from the start.
   - **`mode="independent"`** — clone fractions are free, fit separately at each
     timepoint with no temporal model.
4. **`SimulationData.simulate()`** is the generative counterpart: it samples a
   ground-truth `ClonalEvolution`/`ClonalStructure` and CAPP-seq reads from them,
   using the exact same growth/VAF math the fitting engine uses — for validating
   that fitting recovers a known ground truth.
5. Results can be visualized directly: `ClonalEvolution.plot_fish()` (a fish plot of
   clonal fractions over time), and `CappseqData.plot()` / `ClonalStructure.plot()`
   (heatmaps of variant allele frequencies, rows clustered by trajectory similarity).

## Repository layout

```
src/inscite_py/
  __init__.py    # package init: enables jax's x64 mode, exposes Inscite/CappseqModel/SimulationData
  types.py       # VariantData (AnnData-backed base) + CappseqData/SingleCellData/ClonalStructure,
                 # and ClonalEvolution (model parameters/results) — the shared data layer;
                 # depends on nothing else in this package
  growth.py      # pure clonal-growth/VAF math (no data-loading, no fitting); depends only on types.py
  model.py       # CappseqModel (the fitting engine) + SingleCellModel (early scaffold);
                 # depends on growth.py + types.py
  simulate.py    # SimulationData.simulate() — the generative counterpart to model.py's fitting
                 # engine, calling growth.py directly rather than depending on model.py
  cli.py         # Inscite / InsciteResults — the user-facing, statsmodels-style front-end
  data/          # legacy, pre-refactor loaders (cappseq.py, scdna.py) — not migrated to the
                 # current AnnData-based types yet; currently broken if imported (see below)
tests/
  test_types.py             # VariantData subclasses, ClonalEvolution
  test_model.py             # CappseqModel: both fit modes, likelihood, appearance heuristic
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

# Fit clonal dynamics back to the simulated reads.
model = Inscite(capp_data=simulation.capp_data, structure=simulation.structure)
results = model.fit(mode="dependent", n_restarts=10, random_seed=42)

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

- **Clonal structure is always fixed input, never searched.** Everything above
  assumes `ClonalStructure` is given. Searching over candidate clonal structures
  (e.g. Metropolis-Hastings over mutation trees, refitting `ClonalEvolution` at each
  proposal) is designed but not built — see `cli.py`'s module docstring for the
  pieces this would need (`ClonalDynamics`, `CellAssignment`, `StructureSample`,
  `ClonalStructureSampler`), none of which exist yet.
- **`SingleCellModel`** (assigning single cells to clones via a likelihood model) is
  an early scaffold; `assign_cells_by_max_likelihood` raises `NotImplementedError`.
- **`ClonalStructure.update_allele_counts`** (cheaply mutating one clone's allele
  counts in place, needed for an eventual structure-search MH loop) is a documented
  but unimplemented stub.
- **`InsciteResults.summary()` / `.plot()`** are stubs. The plotting itself already
  works standalone (`ClonalEvolution.plot_fish`, `CappseqData.plot`,
  `ClonalStructure.plot`) — it's just not wired into `InsciteResults` yet.
- **`CappseqModel._compute_clonal_first_appearance`** (the heuristic that seeds
  `clone_first_appearance` for `mode="dependent"`) calls a variant "detected" from a
  bare nonzero-read-count check, with no VAF or significance threshold — a single
  spurious read can bias its appearance-time estimate too early. See the tracked
  enhancement idea for a VAF-aware detection threshold instead.
- **`data/cappseq.py` / `data/scdna.py`** are legacy, pre-refactor loaders, not
  migrated to the current AnnData-based types — `data/cappseq.py` currently fails to
  import at all (it imports a class name that no longer exists).
- **`reconcile_variants`** (in `types.py`, for aligning two independently-produced
  variant panels) exists but isn't wired into any real data-loading path yet.
