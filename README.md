# INSCITE-py

Infers clonal evolution dynamics of a tumor by combining single-cell DNA
sequencing (scDNA-seq) genotypes with longitudinal circulating tumor DNA
(ctDNA / CAPP-Seq) variant allele frequencies (VAFs). The model fits either
a fitness-based exponential growth model or independent per-timepoint clone
frequencies to the observed ctDNA read counts, and visualizes the result as
a "fish plot" of clonal abundance over pseudotime.

## Scientific idea

1. **scDNA-seq (COMPASS)** gives you a clone tree: which clones exist, and
   their copy number / genotype at each variant site
   (`data/scdna.py: get_allele_matrices`).
2. **CAPP-Seq** gives you longitudinal, bulk allele counts (depth +
   supporting reads) for a panel of variants across several pseudotime
   points, but *not* which clone each read came from
   (`data/cappseq.py: load_data`, `convert_cappseq_data`).
3. Both are combined into a single `ClonalEvolutionData` object (see
   [Loading data](#loading-data) below) — the shared contract between data
   loading and the model.
4. The model asks: *given the clones' known genotypes, what mixture of
   clones at each timepoint best explains the bulk ctDNA read counts?* It
   optimizes clone fractions per timepoint against a binomial read-count
   likelihood (`model/plot_fish.py: log_binom`, `create_binomial_objective`,
   `create_independent_vaf_objective`), either:
   - **Fitness model**: clone fractions follow deterministic exponential
     growth from a shared initial condition, parametrized by a per-clone
     growth rate (`model/growth.py: predict_clonal_fractions`), or
   - **Independent model**: clone fractions are optimized separately at
     each timepoint with no temporal model.
5. Results are rendered as a stacked-area "fish plot" (`plot_fish`) and a
   boxplot of predicted-vs-observed VAF deviations
   (`plot_deviations_from_observed_vafs`).

## Repository layout

```
src/inscite_py/
  __init__.py           # package init: enables jax's x64 mode, exposes __version__
  types.py               # ClonalEvolutionData / ObservedReads / ClonalStructure — the
                          # shared data contract between loading and modeling code
  data/
    cappseq.py            # CAPP-Seq loading + MONDRIAN/COMPASS pipeline adapter
                           # -> load_mondrian_cappseq_data() returns a ClonalEvolutionData
    scdna.py               # scDNA-seq (COMPASS) -> per-clone allele/copy-number matrices
  model/
    growth.py               # pure math: fitness -> clonal fractions over time
    simulate.py              # simulate_clonal_evolution(): generates a ground-truth
                              # ClonalEvolutionData for validating the model against
                              # known clonal trajectories
    plot_fish.py              # likelihood model, optimization, plotting — the main module
tests/
  test_plot_fish.py     # unit tests for the growth model and optimization objectives
  test_instability.py   # currently all commented out
  test_plot_fish_coverage.py # currently empty
```

There is no top-level CLI yet; `model/plot_fish.py`'s
`if __name__ == "__main__":` block is a runnable script.

## Data flow

```
ClonalEvolutionData.from_csv()          plain CSV files already in this project's
        |                               shape (see "Loading data" below), OR
data.cappseq.load_mondrian_cappseq_data()   MONDRIAN/COMPASS raw pipeline output, OR
        |                               (real data)
model.simulate.simulate_clonal_evolution()  synthetic ground truth
        |                               (simulated data)
        v
ClonalEvolutionData                    reconciles CAPP-Seq variants against scDNA
        |                              variants once, at construction (drops anything
        |                              not shared by both, with a warning)
        v
plot_fish.setup_ctDNA_model()      builds the objective/hessian (fitness or
        |                          independent mode) + initial guess/bounds/
        |                          simplex constraints
        v
plot_fish.optimize_parameters()    SLSQP with multi-restart
        |
        v
plot_fish.run_optimization_diagnostics()
plot_fish.generate_fish_plot()             -> fish plot PNG
plot_fish.plot_deviations_from_observed_vafs() -> deviation boxplot PNG
```

`plot_fish.run_model()` wires the optimization/plotting half of this
together (given a `ClonalEvolutionData`'s fields) and is the function
`plot_fish.py`'s own `__main__` block calls.

## Loading data

Everything downstream (`plot_fish.run_model()` and friends) consumes a
single `inscite_py.types.ClonalEvolutionData` object, regardless of
whether the data is real or simulated. It bundles two independently
meaningful pieces:

- `reads` (`ObservedReads`): longitudinal read counts — `depths`,
  `supporting_reads`, `vafs` (computed automatically as
  `supporting_reads / depths`), and `pseudotime_points`.
- `structure` (`ClonalStructure`): the clonal genotype from scDNA-seq —
  `alt_allele_matrix` and `allele_count_matrix`.

At construction, `ClonalEvolutionData` reconciles the variant sets of
`reads` and `structure` against each other exactly once — any variant not
shared by both is dropped, with a warning. There are three ways to build
one, depending on where your data comes from:

**1. From plain CSV files**, already in this project's shape (a `variant`
column plus one column per timepoint/clone):

```python
from inscite_py.types import ClonalEvolutionData

data = ClonalEvolutionData.from_csv(
    depths_path="depths.csv",                       # variant,<time_0>,<time_1>,...
    supporting_reads_path="supporting_reads.csv",    # same columns as depths_path
    alt_allele_matrix_path="alt_allele_matrix.csv",  # variant,<clone_0>,<clone_1>,...
    allele_count_matrix_path="allele_count_matrix.csv",  # same columns as alt_allele_matrix_path
    pseudotime_points=[0.0, 1.0],                    # one entry per timepoint column, in order
)
```

Run `help(ClonalEvolutionData.from_csv)` for the exact CSV layout and a
worked example. If you already have depths/supporting-reads and
allele-count matrices as `polars.DataFrame`s in memory instead of on
disk, construct `ObservedReads` and `ClonalStructure` directly and pass
them to `ClonalEvolutionData(reads=..., structure=...)` — see
`help(ClonalEvolutionData)` for that lower-level form.

**2. From this lab's raw MONDRIAN/COMPASS pipeline output** — the CAPP-Seq
`LYM004-P<n>` tables plus COMPASS scDNA-seq variant/cell-assignment/copy-
number files:

```python
from inscite_py.data.cappseq import load_mondrian_cappseq_data

data = load_mondrian_cappseq_data(
    cappseq_dir,          # dir of LYM004-P<n>-named CAPP-Seq TSVs, one per pseudotime point
    df_alt_file,           # scDNA-seq alt-allele counts (CSV)
    df_dp_file,            # scDNA-seq total read depths (CSV)
    cell_assignments_file, # cell -> clone assignment (TSV)
    copy_numbers_file,     # per-clone copy numbers (TSV)
    region_name_file,      # variant -> amplicon/region name mapping (CSV)
)
```

This is one adapter for one lab's file layout (see
`model/plot_fish.py`'s `__main__` block for a full example with real
paths). For any other raw format, write the equivalent function for your
own files and end it with the `ClonalEvolutionData` constructor.

**3. Simulated**, for validating the model against a known ground truth:

```python
import numpy as np
import jax.numpy as jnp
from inscite_py.model.simulate import simulate_clonal_evolution

result = simulate_clonal_evolution(
    relative_fitness=jnp.array([1.2, 0.9]),  # fitness of clones 1, 2 relative to clone 0
    n_variants=20,
    n_pseudotime_points=5,
    resolution=10,
    sequencing_depth_n=50.0,
    sequencing_depth_p=0.5,
    rng=np.random.default_rng(42),
)
data = result.data              # a ClonalEvolutionData, same shape as real data
ground_truth = result.ground_truth  # the latent fitness/trajectory used to generate it
```

Once you have a `ClonalEvolutionData`, feed its fields into
`plot_fish.run_model()`:

```python
from inscite_py.model.plot_fish import run_model

run_model(
    use_fitness_model=True,
    cappseq_supporting_reads=data.reads.supporting_reads.drop("variant").to_jax(),
    cappseq_depths=data.reads.depths.drop("variant").to_jax(),
    alt_allele_matrix=data.structure.alt_allele_matrix,
    allele_count_matrix=data.structure.allele_count_matrix,
    pseudotime_points=data.reads.pseudotime_points,
    cappseq_vafs=data.reads.vafs.drop("variant").to_jax(),
    fixed_ic=None,
    fish_plot_path="fish_plot.png",
    vaf_deviations_path="vaf_deviations_boxplot.png",
    random_seed=42,
    n_restarts=10,
)
```

## Environment & running

Dependencies and tasks are managed with [pixi](https://pixi.sh)
(`pyproject.toml` / `pixi.lock`); core deps are `polars`, `matplotlib`,
`jax` (with `jax.config.update('jax_enable_x64', True)`), `scipy`.

```bash
pixi install
pixi run -e test test           # pytest --cov-report=term-missing --cov=src
pixi run -e test typecheck      # pyright src/
pixi run -e test typecheck-ci   # mypy src/
```

**There is no configurable entry point yet.** `plot_fish.py`'s `__main__`
block hardcodes absolute input/output paths under
`/cluster/work/bewi/members/jgawron/...` (an ETH Euler cluster path). To
run against your own data you currently have to edit those paths directly,
or — preferably — build a `ClonalEvolutionData` yourself (see
[Loading data](#loading-data)) and call `run_model()` from your own
script, rather than pass CLI args or a config file. Introducing a proper
CLI/config layer is the most impactful thing to fix if you want this to be
runnable outside your own cluster session.

## Known issues / good places to pick back up

- **Dead/empty test files:** `tests/test_instability.py` is fully
  commented out and `tests/test_plot_fish_coverage.py` is empty — either
  finish them or remove them so `pixi run test` output isn't misleading.
- **No CLI/config layer:** all real-data paths are hardcoded literals in
  `plot_fish.py`'s `__main__` block (see above) — introducing argparse/a
  config file would be the natural next step toward making this usable by
  anyone but you.
- **Stale docstring reference:** `model/simulate.py`'s module docstring
  refers to `inscite_py.data.cappseq.preprocessing`, which doesn't exist —
  the real loader is `inscite_py.data.cappseq.load_mondrian_cappseq_data`.
