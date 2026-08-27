# INSCITE-py

Infers clonal evolution dynamics of a tumor by combining single-cell DNA
sequencing (scDNA-seq) genotypes with longitudinal circulating tumor DNA
(ctDNA / CAPP-Seq) variant allele frequencies (VAFs). The model fits either
a fitness-based exponential growth model or independent per-timepoint clone
frequencies to the observed ctDNA read counts, and visualizes the result as
a "fish plot" of clonal abundance over pseudotime.

## Scientific idea

1. **scDNA-seq (COMPASS)** gives you a clone tree: which clones exist, and
   their copy number / genotype at each variant site (`get_A_matrix.py`).
2. **CAPP-Seq** gives you longitudinal, bulk allele counts (depth +
   supporting reads) for a panel of variants across several pseudotime
   points, but *not* which clone each read came from (`plot_fish.py:
   load_data`, `convert_cappseq_data`).
3. The model asks: *given the clones' known genotypes, what mixture of
   clones at each timepoint best explains the bulk ctDNA read counts?* It
   optimizes clone fractions per timepoint against a binomial read-count
   likelihood (`plot_fish.py: log_binom`, `create_binomial_objective`,
   `create_independent_vaf_objective`), either:
   - **Fitness model**: clone fractions follow deterministic exponential
     growth from a shared initial condition, parametrized by a per-clone
     growth rate (`predict_clonal_fractions`), or
   - **Independent model**: clone fractions are optimized separately at
     each timepoint with no temporal model.
4. Results are rendered as a stacked-area "fish plot" (`plot_fish`) and a
   boxplot of predicted-vs-observed VAF deviations
   (`plot_deviations_from_observed_vafs`).

## Repository layout

```
src/inscite_py/
  __init__.py                       # empty — inscite_py is a namespace package
  model/
    get_A_matrix.py                 # scDNA-seq (COMPASS) -> per-clone allele/copy-number matrices
    plot_fish.py                    # CAPP-Seq loading, likelihood model, optimization, plotting — the main module
    simulate_clonal_trajectories.py # standalone script: simulates ground-truth clonal trajectories
                                     # and synthetic ctDNA reads, then re-fits the model to check recovery
tests/
  test_plot_fish.py                 # unit tests for the growth model and optimization objectives
  test_instability.py               # currently all commented out
  test_plot_fish_coverage.py        # currently empty
```

There is no top-level CLI yet; each module's `if __name__ == "__main__":`
block (or the whole body, for `simulate_clonal_trajectories.py`) is a
runnable script.

## Data flow

```
get_A_matrix.load_data()           scDNA CSV/TSV files (alt counts, depth,
        |                          cell-clone assignments, copy numbers,
        v                          region names)
get_A_matrix.get_allele_matrices() -> alt_allele_matrix, allele_count_matrix
        |                              (one row per variant, one column per clone)
        v
plot_fish.preprocessing()
  - plot_fish.load_data()          CAPP-Seq TSVs (one per pseudotime point)
  - filters scDNA variants down to the CAPP-Seq panel, and vice versa
        |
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

`plot_fish.run_model()` wires all of the above together and is the
function both the real pipeline (`plot_fish.py:__main__`) and the
simulation script (`simulate_clonal_trajectories.py`) call.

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

**There is no configurable entry point yet.** Both `plot_fish.py` and
`simulate_clonal_trajectories.py` hardcode absolute input/output paths
under `/cluster/work/bewi/members/jgawron/...` (an ETH Euler cluster path)
inside their `__main__`/module body. To run against your own data you
currently have to edit those paths directly rather than pass CLI args or a
config file — that's the most impactful thing to fix if you want this to
be runnable outside your own cluster session.

## Known issues / good places to pick back up

- **Import-time side effect in `plot_fish.py` (line 87):**
  `scDNA_df = pl.read_csv('/cluster/work/.../COMPASS_nodes_genotypes.tsv', ...)`
  runs at module import time, is hardcoded to a cluster path, and its
  result (`scDNA_df`) is never used anywhere else in the file. Anyone who
  imports `inscite_py.model.plot_fish` off-cluster (including the test
  suite) will hit this. It looks like debugging leftover — safe to delete.
- **`simulate_clonal_trajectories.py` has broken imports for the package
  layout:** it does `import get_A_matrix`, `import plot_fish` (top-level
  module imports) instead of `from inscite_py.model import get_A_matrix,
  plot_fish`, so it can't currently be run as `python -m
  inscite_py.model.simulate_clonal_trajectories` — only by running it from
  inside `src/inscite_py/model/` with that dir on `sys.path`.
- **Dead/empty test files:** `tests/test_instability.py` is fully
  commented out and `tests/test_plot_fish_coverage.py` is empty — either
  finish them or remove them so `pixi run test` output isn't misleading.
- **No CLI/config layer:** all real-data paths are hardcoded literals in
  `__main__` blocks (see above) — introducing argparse/a config file would
  be the natural next step toward making this usable by anyone but you.
- **`fitness_values`, `clone_first_appearance`, etc. in
  `simulate_clonal_trajectories.py`** are set through a mix of random
  sampling and hand-picked overrides (e.g. lines 136–142, 168) — worth a
  comment or config surface if you intend to reuse this simulation for
  systematic validation rather than one-off exploration.
