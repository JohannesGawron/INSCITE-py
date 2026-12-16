# Scaffold: tree inference from single-cell read counts

## Context
INSCITE currently fits clonal dynamics only for a *fixed* `ClonalStructure` that comes from the external B-SCITE + compression pipeline. The goal is a structure search inside INSCITE itself. This first scaffold is an MCMC over trees scored by a single-cell read-count likelihood. The CAPP-seq term is a stubbed hook for now. The design has to allow later moves that change the dimension of the tree space, in the COMPASS style (add/delete node, split/merge, move mutation), so the acceptance ratio needs to be reversible-jump-ready from the start.

Existing pieces it builds on:
- `SingleCellModel` (`src/inscite_py/model.py:41`): only a constructor guard; `assign_cells_by_max_likelihood` raises `NotImplementedError`.
- `ClonalStructure.update_allele_counts` (`types.py:1006`): a stub.
- `cli.py` docstring: names `search_structure` as future work.

User decisions:
- Node tree in the COMPASS style.
- Pluggable likelihood, read-count model first.
- Single-cell-only scoring, with a CAPP-seq hook stubbed.
- NumPy (JAX later).
- Efficient tree → `ClonalStructure` so `CappseqModel` is reused unchanged.
- Pluggable moves with a correct Hastings ratio for dimension-changing moves.

**Terminology (user decision, 2026-11-29).** The plan has two levels. Keep them apart in conversation:
- **Steps** are the upper level: Step 0 to Step 7 (the `## Step` / `### Step` headings).
- **Bullet points** are the lower level: the top-level bullets within one step, counted from 1 in order. Example: Step 2 has bullet points 1–5 (`TreeMove`, `Proposal`, `MoveSet`, initial moves, later dimension-changing moves). Refer to them as "bullet point 3 of Step 2", never as "substeps" or "points".

**Order of execution (user decision, 2026-11-30):** 0 → 1 → 2 → **Step 1 addendum** → 3 → **`SingleCellModel` (from Step 6)** → **5** → **walkthrough** → **4** → rest of 6 → 7 → mutation-exclusion decision (scheduled 2026-12-15) → **8** (direction-flip move with root-relative likelihoods, and dimension-changing moves; added 2026-12-15) → JAX decision (moved behind Step 8 on 2026-12-15). Step 5 (MCMC) runs before Step 4 (Tree → `ClonalStructure`), so tree inference can be tested on real data as early as possible. The step numbers are kept unchanged, so commits and notes that refer to them stay valid. Why it works:
- Step 5 needs only Step 2 (moves), Step 3 (likelihood) and its own `TreePrior`. Its CAPP-seq score is a stub raising `NotImplementedError`, so it doesn't need Step 4's conversion.
- Comparing MCMC results with B-SCITE's cell assignment uses `map_attachment` from Step 3 (via `SingleCellModel.assign_cells_by_max_posterior`).
- Step 4 follows, to run an inferred tree through `CappseqModel.fit`. Step 6 stays after both, because its joint scoring uses Step 4's `TreeToStructure`.

**Working mode:**
- The user approves each edit and sets the pace. Only start a step when the user says so.
- Tests first: for each step, write the test file first; the user reviews it, then write the module until it passes.
- Then a real-data check script, then one local commit, then stop for review.
- Branch: a local feature branch `tree-scaffold`, created from `main` *after* Step 0, in the repo on the Euler mount. Commit locally only; never push without asking.

## Status (2026-12-15)
Branch `tree-scaffold`, 20 local commits on top of `main`, none pushed.

| Step | State | Commits |
|---|---|---|
| 0. Workflow WIP committed by theme | done (untested; see Step 7) | on `workflow-updates`, `prototype_fitness_model_tweat` |
| 1. `Tree` | done | `5112041`, `59b8689`, `59a9453` |
| 1 addendum. Faster tree caches | done | `abd3141` |
| 2. Moves (`TreeMove`, `Proposal`, `MoveSet`, 4 moves) | done; bullet point 5 is a note for later | `ecce698`, `8efd6fb`, `55ebc62`, `c17ce21` |
| 3. Single-cell likelihood | done, plus missing-variant warning and incremental state | `fbbcbfd`, `dac0522`, `61c89ee` |
| `SingleCellModel` (from Step 6) | done | `e462be0` |
| 5. MCMC sampler | done; first real-data runs on a real dataset | `3aacb17`, `dbc308a`, `e070604` |
| Walkthrough of likelihood, wiring, sampler | done (2026-12-15); fixes from it: no `log(0)` in the acceptance test, uncertain cells left unassigned (`min_posterior`, default 0.2) | `bbd398f`, `1fef325` |
| 4. Tree → `ClonalStructure` | done (2026-12-15), real-data check passed on a real dataset. Bullet point 1: `ClonalStructure.from_genotypes` (variant source: any `VariantData`), alt ≤ total check in every `ClonalStructure`, `update_allele_counts` stub removed, fix for `from_scDNA` reading square clone × variant tables transposed. Bullet point 2: `tree_structure.TreeToStructure` (variant-set rule, LRU cache). Also `assign_cells_by_max_likelihood` renamed to `assign_cells_by_max_posterior`. `attach_cells` and `ChainCompression` dropped. Check script `dev/tree_scaffold/step4_tree_to_structure.py` (not yet committed) | `b8799ed`, `edd0f74` |
| Rest of 6 | in progress (started 2026-12-15; uncommitted). Done: exports (`Tree`, `MutationTreeMCMC`, `SingleCellModel`), docstrings (`cli.py`, `README.md`, `model.py`), `reconcile_variants` (union for two data sets, intersection with a structure; `run_inscite.py` switched to it), `CappseqTreeScore` (profiled free fractions, L-BFGS-B), joint search through `SingleCellModel.search_tree(..., capp_data=..., cappseq_weight=...)`. Open: manual verification of the joint search (user), speed of the CAPP-seq score | |
| 7. Test and merge `workflow-updates` (user) | open | |
| Mutation-exclusion decision (keep or drop `-1`) | open (scheduled 2026-12-15) | |
| 8. Direction-flip move with root-relative likelihoods, and dimension-changing moves | bullet points 1–2 done, 3–5 open (added 2026-12-15) | |
| JAX decision | after Step 8 (moved 2026-12-15) | |

Findings from the Step 4 real-data check (real dataset, 2026-12-15):
- The converted compressed B-SCITE tree (`bscite/clonal_tree.{mutations,parents}.tsv`) matches `bscite/clonal_structure.h5ad` exactly: 182 of 182 clones, same order, all totals 2. All 230 tree variants are in the CAPP-seq data (which has 242).
- The uncompressed tree (`output.matrices`) is not comparable with that structure: the workflow's compression clusters each chain's mutations by bulk VAF regardless of their order in the chain and orders the clusters by VAF, so the compressed tree reorders chains (first comparison: 87 of 182 clones matched, mismatches in runs along chains).
- No clone has its parent's CAPP-seq genotype (0 of 181 compressed, 0 of 230 uncompressed), so the Step 6 question of clones CAPP-seq can't tell apart doesn't arise for that dataset.
- Conversion costs ~1.4 ms per tree (182–231 clones × 230 variants); a cached tree ~5 µs.
- `CappseqModel.fit(mode="dependent")` gives identical results on the reference and on the converted compressed tree (nll 39982.94, relative fitness 0.745 / 1.007 / 1.238 min / median / max). The 48.6 s vs 0.6 s is JAX compilation on the first fit.
- **Finding, deferred (user decision 2026-12-15, lower priority; see "Deferred: convergence of the dependent CAPP-seq fit" under Step 6):** neither dependent fit converged (`success False`, "Positive directional derivative for linesearch", 181 fitness parameters, `--n-restarts 1`). This is a property of `CappseqModel.fit` at this size, not of Step 4 (the reference fails the same way), and likely affects the workflow's existing `inscite/` fits too. Options: more restarts, rescaled parameters, another optimizer.

Findings from the first real run (real dataset: 1,852 cells, 255 mutations):
- Only ~31 of B-SCITE's 255 mutations are in `single_cell.h5ad`. The final `bscite/mutation_order.txt` is the CAPP-seq-filtered union of both panels, so most mutations carry no single-cell signal. For single-cell-only inference, use the scDNA variant set (`bscite/scdna/mutation_order.txt`); for B-SCITE's set, the CAPP-seq term (Step 4 + `CappseqTreeScore`) is needed.
- Speed after the incremental state (synthetic, Mac): ~0.4 ms per iteration at 500 cells × 50 mutations, ~7.9 ms at 8,000 × 250. The cost now scales with cells × changed nodes. A further option, keeping each node's own mutation sum in the state, is noted but not done.
- A pre-existing unrelated test failure: `tests/test_workflow.py::test_build_clonal_structure_and_attachment_end_to_end` (also on `main`). Cause found 2026-12-16: a stale assertion; fix scheduled in Step 7, item 5.

## Step 0. Commit the uncommitted workflow work on `main` by theme (user chose option B)
Findings:
- `prototype_fitness_model_tweat` has **no commits of its own**; it points at `main`'s HEAD (`6aea88b`). The purity prototype was never committed anywhere.
- Some hunks in `Snakefile`, `README.md`, `config.yaml` and `tests/test_workflow.py` belong to different themes.
- Interactive `git add -p` is unavailable here. Split those files per theme instead: `git diff <file>` → per-theme hunk patches in the scratchpad → `git apply --cached`.
- Before each commit, show `git diff --cached` for approval.

On a new branch `workflow-updates` (from `main`, carrying the work in progress):
1. `fix(workflow): drop variants at amplicons missing from the copy-number table`: `mondrian_to_single_cell.py`, plus its 3 tests in `test_workflow.py`.
2. `fix(workflow): designate least-mutated cluster as reference clone when none is unmutated`: `simplify_clonal_structure.py`.
3. `feat(workflow): CAPP-seq pseudotime in months from metadata.csv`:
   - `preprocess_cappseq.py`,
   - the `preprocess_cappseq` rule hunk,
   - the README pseudotime hunk,
   - the `prediction_horizon` comment in the config,
   - the metadata tests.
4. `feat(workflow): annotate DLBCL driver mutations per clone`:
   - `annotate_pathogenicity.py`,
   - `data/dlbcl_driver_genes.csv`,
   - the 2 rules, the `rule all` entries and the module-docstring hunk,
   - README hunks,
   - the annotation tests.
5. `chore(workflow): tune compression/fit defaults`: `max_clusters_per_chain` 8, `fix_initial_timepoint` false, `threads` 40.
6. `chore: ignore slurm logs`: add `workflow/slurm-*.out` to `.gitignore`. The logs stay on disk.

Then the purity prototype:
- Fast-forward `prototype_fitness_model_tweat` to `workflow-updates` without checking it out (`git fetch . workflow-updates:prototype_fitness_model_tweat`; fast-forward only, nothing is lost).
- Switch to it and commit 7. `feat(prototype): purity-corrected INSCITE fit`: `run_inscite_purity_corrected.py`, its 2 rules, and the `purity_fit_params` config block.

Open question to ask at that point: the per-patient config files contain cluster paths and the purity block. Commit them on the prototype branch, or keep them untracked?

Finally: `git switch main` (clean tree) → `git switch -c tree-scaffold`. Merging `workflow-updates` into `main` is the user's decision (PR/push only when asked).

## Real-data checkpoints (every step is checked on real data before the next)
Each step adds `dev/tree_scaffold/step<N>_*.py`: a small script outside the package that loads real data and prints/plots results. Run it with `pixi exec` + `PYTHONPATH=src`.

Data available for all 3 patients in `workflow/results/<patient>/<sample>/<library>/`:
- `single_cell.h5ad`
- `cappseq_data.h5ad`
- `bscite/`: `input.SC`, `mutation_order.txt`, `output.matrices`, `clonal_tree.{mutations,parents}.tsv`, `cell_assignment.tsv`, `clonal_structure.h5ad`
- `inscite/` (existing fits)

Use the smallest real dataset first (230 mutations × 257 cells). Another dataset also has `bscite/runs_<N>` for several MCMC lengths, useful for comparing scores.

| Step | Real-data check |
|---|---|
| 1 Tree | Load a real dataset's B-SCITE `output.matrices` → `Tree`. Check that applying `ChainCompression` (or comparing to `clonal_tree.mutations.tsv`/`parents.tsv`) gives consistent genotypes. Print node count, depth, and mutations per node. |
| 2 Moves | Run ~10k random proposals from the real B-SCITE tree (no likelihood): all trees stay valid, plus acceptance/applicability stats per move. The exact detailed-balance check stays in the unit tests (3 mutations). |
| 3 Likelihood | Score a real dataset's `single_cell.h5ad` (restricted to `mutation_order.txt`): the B-SCITE tree vs random trees vs trees after a few moves. Expect B-SCITE ≫ random. MAP cell attachment vs `bscite/cell_assignment.tsv` (agreement rate / confusion table). Time per evaluation. |
| 4 Tree→ClonalStructure (after 5) | Script: `dev/tree_scaffold/step4_tree_to_structure.py <library>` (`--skip-fit` for the conversion checks only; `--fit-uncompressed` to also fit the uncompressed tree; `--proportions cells` for proportions from the single-cell assignment). Uses the variants shared by tree, CAPP-seq data and reference, in the CAPP-seq order. **Consistency check (revised 2026-12-15, user decision):** the workflow's compressed clonal tree (`bscite/clonal_tree.{mutations,parents}.tsv`, loaded by a loader inside the script) is converted and compared clone by clone with `bscite/clonal_structure.h5ad`, which the workflow built from the same tree with independent code (`bscite_to_inscite.py`): exact match expected. The uncompressed tree (`output.matrices`) can't be compared with that structure: the compression clusters each chain's mutations by VAF regardless of their order in the chain, so it's a different tree (first run on a real dataset: only 87 of 182 clones matched, all mismatches in runs along chains). The uncompressed tree is still converted (timings, clones CAPP-seq can't tell apart: 0 of 230 on a real dataset). Fit: reference and converted compressed tree should give practically the same negative log-likelihood (the workflow's `inscite/` holds only plots, so the reference is refitted). |
| 5 MCMC (before 4) | Short runs on a real dataset started from (a) the B-SCITE tree and (b) a random tree: score traces, iterations/s, and whether (b) approaches the B-SCITE score. MAP cell attachment of the best tree vs `bscite/cell_assignment.tsv` via `map_attachment`. |

## Design

### Step 1. `src/inscite_py/tree.py`: `Tree` (COMPASS-style representation)
`@dataclass(frozen=True)`; moves return new instances.
- Fields:
  - `parent: np.ndarray` (int, length `n_nodes`). Root = node 0 with `parent[0] = -1`, as in COMPASS `Tree.h`; this also matches INSCITE's clone-0-is-reference convention.
  - `mutation_node: np.ndarray` (int, length `n_mutations`). The node that acquires each mutation. This is the inverse of COMPASS's per-node `mutations` list; it is chosen because genotypes can then be built with numpy indexing.
    - `-1` = excluded from the tree. Representable and validated, but no move uses it yet (open question below).
    - Mutations may sit on the root (user decision): they are shared by all cells. Constructors from SCITE/B-SCITE vectors and `random` put none there. The root's genotype is then not necessarily wild type; whether the search may produce mutated roots is decided in Step 2, bullet point 4.
  - `variant_names: tuple[str, ...]`, aligned with `mutation_node`.
- `__post_init__` checks:
  - the parent vector forms a tree rooted at 0 (acyclic, everything reaches the root),
  - `mutation_node` values are in `{-1} ∪ [0, n_nodes)`,
  - lengths match.
  - Empty non-root nodes are **not** allowed (user decision): a node without mutations can never be supported by data. A node whose only mutations are excluded (`-1`) also counts as empty; the root is exempt.
- Constructors:
  - `random(variant_names, rng, n_nodes=None)`: the default is one mutation per node, the SCITE special case.
  - `from_mutation_parent_vector(parent, variant_names)`: SCITE/B-SCITE convention (root = n) → one node per mutation, root relabelled to 0.
  - `from_bscite_matrices(path, mutation_order_path)`: re-implements the small parser from `workflow/scripts/compress_bscite_tree.py:64`, because workflow scripts deliberately don't import `inscite_py`.
- Cached derived quantities (`functools.cached_property`):
  - `children`, `dft_order`, `is_ancestor(a, d)`.
  - `node_ancestor_matrix`: bool `(n_nodes, n_nodes)`, ancestors-or-self.
  - `genotype_alt`: int `(n_nodes, n_mutations)`. Alt-allele copies per node, from `node_ancestor_matrix[:, mutation_node]` with excluded columns set to 0. 0/1 copies now.
  - `genotype_total`: constant 2. This follows COMPASS's `n_ref_allele`/`n_alt_allele` idea, so copy-number events can change it later without changing any consumer.
  - `as_key()`: hashable key for score caches.
- **Cost of creating a new `Tree` per proposal.** Each primitive copies two int arrays of length ~n (≈ µs) and shares everything else (`variant_names`).
  - Internal primitives go through a private `_trusted` constructor that skips the `O(n)` validation. Full validation only happens in public constructors, and in `MoveSet`'s debug mode (Step 2, bullet point 3), which re-validates every proposed tree. There is no environment flag.
  - Derived properties are lazy, so a proposal that is rejected before scoring never builds them.
  - Expected to be ≪ 1% of each iteration's cost; the likelihood dominates (see step 3). Measure this in the step 1/3 real-data checks. If profiling disagrees, switch to in-place edits with undo (COMPASS/SCITE style) behind the same primitive API, so the moves don't change.
  - Measured on 2026-11-30 (synthetic 231-node tree): creating a `Tree` through a primitive costs ~2.4 µs, but the first access to the cached properties on a fresh tree costs `children` ~60 µs, `dft_order` ~125 µs, `node_ancestor_matrix` ~376 µs and `genotype_alt` ~452 µs (cumulative). Those builds are Python loops over nodes.
  - Faster cache builds: see **Step 1 addendum** below (decided 2026-11-30 after profiling the real tree).
- Deterministic edit primitives. Each returns a new `Tree`; there is no randomness and no probabilities. Moves are built from these:
  - `reattach(node, new_parent)`: raises if `new_parent` is in the subtree.
  - `swap_mutation_sets(a, b)`.
  - `move_mutation(mutation, node)`.
  - `swap_subtrees(a, b, attach_to=None)` (added 2026-11-30 for `SwapSubtrees`, Step 2 bullet point 4). `a` and `b` are distinct non-root nodes, in either order.
    - Unrelated (neither is an ancestor of the other): `a` and `b` exchange parents; each keeps its own subtree. Siblings raise, since exchanging equal parents is a no-op. `attach_to` must be None.
    - Related: let `upper` be the ancestor and `lower` the descendant. `lower`'s subtree moves to `upper`'s old parent, and `upper` is attached to `attach_to`, which is required and must lie in `lower`'s subtree (`lower` included).
  - Later: `add_node(parent, children_subset, mutations_subset)`, `delete_node(node)`, `split_node(...)`, `merge_nodes(...)`.
  - Helpers that moves use to count their choices: `descendants(node)`, `non_descendants(node)`, `non_root_nodes`.
- **Where trees are moved:** `Tree` has *no* `propose` method. *What* a tree may become lives in `Tree` (the primitives above). *How to choose randomly, and with what probability*, lives in the move objects (`tree_moves.py`). The sampler calls `MoveSet.propose(tree, rng)` → `move.propose(tree, rng)` → which calls the `Tree` primitives.
  - This keeps `Tree` a pure data structure and keeps the moves pluggable without editing `Tree`.
  - It differs from COMPASS, where move methods on `Tree` (`prune_reattach()`, `split_merge_node()`, …) set `hastings_ratio` themselves. That works there but makes moves hard to plug in.

### Step 1 addendum. Faster tree caches (user decision, 2026-11-30)
Runs now, after Step 2's moves are committed and before Step 3. It changes only internals of `Tree`, the moves and `MoveSet` (scope extended 2026-11-30 after a second profile). There are no interface changes, no change to the `TreeMove` contract and no change to any agreed design decision.

**Why.** The likelihood-free profile on the real dataset's B-SCITE tree (231 nodes, `dev/tree_scaffold/step2_move_overhead.py`, 10,000 iterations, accept rate 1.0, cluster login node, cProfile) gave ~1.76 ms per iteration. 76% of that was rebuilding the new tree's caches: `node_ancestor_matrix` ~0.57 ms own time, `dft_order` ~0.75 ms including `children` ~0.38 ms, all Python loops over nodes. The moves' own work was ~0.4 ms. The moves need the current tree's caches, so every accepted proposal pays for a full rebuild.

**Key observation.** The moves never need the full n×n ancestor matrix. They only ask for the subtree of 1–2 nodes and for single ancestor checks. In depth-first preorder a subtree is a contiguous range, so both follow from two length-n arrays.

**Changes:**
1. `children` and `dft_order`: same results, built with plain Python lists (`parent.tolist()`) instead of reading NumPy elements one at a time. `dft_order` stays a read-only array.
2. New cached internals: each node's preorder position (`tin`) and subtree size (one backward pass over `dft_order`).
3. `is_ancestor(a, d)`: an O(1) range check, `tin[a] ≤ tin[d] < tin[a] + size[a]`. `descendants`, `non_descendants` and a new public helper `subtree_mask(node)` (bool mask of the node and its descendants) are O(n) vectorised comparisons. None of them builds the n×n matrix.
4. `node_ancestor_matrix` and `genotype_alt` keep their behaviour for the likelihood, but are built from the intervals in one broadcast, and only when someone asks for them.
5. The moves (`tree_moves.py`) use `subtree_mask` and the subtree sizes instead of rows of `node_ancestor_matrix`. This is internal only; proposals, `log_q` and `changed_nodes` are unchanged.
6. **Fewer tiny NumPy calls in `MoveSet`** (added 2026-11-30): `_applicable_weights` and `_log_selection_prob` use plain Python lists and arithmetic instead of building small NumPy arrays and reductions twice per iteration. Move selection still uses exactly one `rng.random()` draw.
7. **Fewer tiny NumPy calls inside the moves** (added 2026-11-30), with the same proposals, `log_q` and `changed_nodes`. For example:
   - `MoveMutation` computes its movable mutations once and derives the new tree's count by updating it, instead of calling `_movable` twice.
   - `SwapSubtrees` replaces the weighted `rng.choice` (and its probability array) with a cheaper discrete draw of the same distribution, and avoids repeated `bincount`/sum reductions.
   - Cheap `is_applicable` checks avoid NumPy reductions where a count is already known.
   - Any replacement draw must stay discrete (`rng.integers`/`rng.choice`), so the exact enumeration tests keep covering it.

**Measured on a synthetic 231-node tree (Mac):** a fresh tree's cache cost drops from ~470 µs to ~80 µs: `children` ~25, `dft_order` ~42, sizes ~9 µs. The matrix broadcast alone would add ~88 µs, which is why it is no longer built for moves. The prototype gave identical `children`, `dft_order` and ancestor matrices on 200 random trees. Expected effect at accept rate 1.0: ~650 → ~260 µs per iteration on the Mac, ~1.76 → ~0.65 ms on the cluster.

**Tests first:**
- Hand-computed tests for `subtree_mask`.
- A randomised comparison, on many random trees, of `is_ancestor`, `descendants`, `non_descendants`, `subtree_mask` and `node_ancestor_matrix` against a simple reference that walks up the parent links.
- All existing `Tree` and move tests pass unchanged, including the exact detailed-balance test.
- Changes 6 and 7 are covered by the existing exact tests: the enumeration tests pin each move's proposals and `log_q` exactly, and the `MoveSet` tests pin selection and the selection terms. No new tests are needed for them.
- Real-data check: you re-run `step2_move_overhead.py` on the cluster, each setting once **without** `--profile` (the true iteration rate: cProfile adds overhead to every call and exaggerates call-heavy code) and once with it:
  - the B-SCITE tree at `--accept-rate 1.0` (cache-heavy);
  - `--start-nodes 60 --accept-rate 0.2` (call-overhead-heavy, all four moves).

**Second profile (2026-11-30, cluster, `--start-nodes 60 --accept-rate 0.2`, 100,000 iterations, cProfile):** 155 µs per iteration. Here the cache rebuilds were only ~20% (fewer accepted trees, and 60 nodes instead of 231), while the rest was spread over many tiny NumPy calls: ~957,000 `ufunc.reduce`, 482,000 `sum` and 475,000 `any` calls, about 20 small reductions per iteration at ~1–2 µs overhead each. They came from `is_applicable` on both trees, `_applicable_weights`/`_log_selection_prob`, and the moves' own counting (`SwapSubtrees.propose` ~22%, `MoveMutation.propose` ~17%). That is why changes 6 and 7 were added.

JAX/GPU is not used for any of this: the arrays are tiny, and dispatch overhead would exceed the work.

### Step 2. `src/inscite_py/tree_moves.py`: pluggable, reversible-jump-ready moves
- `TreeMove`: an abstract base class (`abc.ABC`, user decision 2026-11-29, instead of a `typing.Protocol`). Every concrete move inherits from it (`class PruneReattach(TreeMove)`), so an incomplete move can't be instantiated: Python raises `TypeError` when the move is created, e.g. when the `MoveSet` is built, rather than mid-run. `TreeMove` itself can't be instantiated.
  - Abstract members, all four enforced:
    - `name -> str`,
    - `reverse_name -> str` (its own name for symmetric moves; e.g. `split` ↔ `merge`, `add_node` ↔ `delete_node`),
    - `is_applicable(tree) -> bool`,
    - `propose(tree, rng) -> Proposal`.
  - `name` and `reverse_name` are declared as abstract read-only properties. A plain class attribute in the subclass (`name = "prune_reattach"`) satisfies them, so the attributes are enforced just like the methods.
  - Shared helpers for all moves can live on the base class later, e.g. a check that a proposal isn't a no-op.
  - No `isinstance(move, TreeMove)` checks in the hot loop; if needed, check once when building the `MoveSet`.
  - **Performance note in the contract (user decision, 2026-11-30)**, written generically so it applies to any move: `is_applicable` (run for every move on both the current and the proposed tree) and `propose` should not build the proposed tree's whole-tree caches. Prefer cheap counts or the current tree's caches, e.g. derive `log_q_reverse` from what the edit leaves unchanged. This is guidance in the `TreeMove` docstring, not enforced.
- `Proposal`: frozen dataclass, a pure record. No checks or normalisation in `__post_init__`, so creating one costs nothing beyond the dataclass itself; all checks live in `MoveSet`'s debug mode.
  - Set by the move: `tree`, `log_q_forward`, `log_q_reverse` and `changed_nodes` (the nodes whose genotype changed, e.g. the moved subtree; used for incremental scoring). Moves must pass `changed_nodes` as a sorted, unique, in-range int array (`np.flatnonzero` and `Tree.descendants` already return that); debug mode verifies it. The `log_q` values are the log-probabilities of the specific random choices made *within* the move, and of the choices its reverse move would make from the new tree back to the old one.
  - Set by `MoveSet`: `move_name`, `log_sel_forward` and `log_sel_reverse` (default 0 when a move is called directly).
  - Property `log_hastings = (log_sel_reverse − log_sel_forward) + (log_q_reverse − log_q_forward)`: the complete proposal correction. The separate parts stay available for diagnostics.
  - Each move only counts its own choices, e.g. choose 1 of k nodes, then a subset of mutations.
  - A Jacobian term is only needed if a future move creates continuous parameters. Document this in the `TreeMove` docstring but don't implement it; it would join `log_hastings`.
- `MoveSet`: immutable `(TreeMove, weight)` pairs. **The single entry point for proposals and their complete Hastings correction** (user decision, 2026-11-29). A move is defined together with its own `log_q` terms, and `MoveSet` adds the selection term, so the sampler never deals with move mechanics.
  - `propose(tree, rng) -> Proposal`:
    - chooses a move among those *applicable* in `tree`, with renormalised weights, using exactly one `rng.random()` draw (documented, so tests can drive the selection deterministically);
    - calls `move.propose`;
    - passes the result through `complete`.
  - `complete(tree, move_name, proposal) -> Proposal` (added 2026-11-30 for the exact detailed-balance test): fills in `move_name`, `log_sel_forward = log_selection_prob(move.name, old)` and `log_sel_reverse = log_selection_prob(move.reverse_name, new)`, and runs the debug checks if `debug=True`. Public so tests compute `log_hastings` with exactly the code `propose` uses, without sampling the move selection.
  - `log_selection_prob(move_name, tree)`: the probability of choosing that move in `tree` (−inf if it doesn't apply). Public for tests and diagnostics, but only `MoveSet.propose` uses it in the search. Changes in which moves apply between trees are therefore handled in one place, not in each move or in the sampler.
  - `MoveSet.default()` returns the initial moves.
  - Raises if no move applies in `tree`.
  - **Debug mode** (user decision, 2026-11-29): field `debug: bool = False`, also accepted by `MoveSet.default(debug=...)`. In normal mode `propose` runs no checks, so long chains (10⁵–10⁶ iterations) pay nothing for them. With `debug=True`, `propose` checks every completed proposal and raises `ValueError` if:
    - any of the four log terms is non-finite (NaN, ±inf; a sign of a counting bug or an inapplicable reverse move);
    - `changed_nodes` is not a sorted, unique, 1-D int array within the proposed tree's nodes;
    - the proposed tree fails full `Tree` validation (this covers the primitives' `_trusted` shortcut);
    - the proposed tree equals the input tree (a no-op, compared via `as_key()`).
  - An explicit field was chosen over `assert` statements (on by default, so normal runs would pay unless run with `python -O`) and over an environment variable (hidden global state).
  - All move tests and the detailed-balance test run with `debug=True`.
- Initial moves (fixed dimension, as in SCITE/COMPASS):
  - `PruneReattach`,
  - `SwapNodeLabels` (swaps the mutation sets of two nodes),
  - `SwapSubtrees` (added 2026-11-30, user decision; SCITE's third move, checked against SCITE's `mcmcTreeMove.cpp`, `proposeNewTree`, move 3). Symmetric, its own reverse. Not needed for reaching every tree, but helps mixing: it makes large rearrangements in one step that prune-reattach needs several steps for.
    - SCITE: picks an unordered pair of distinct non-root nodes uniformly. If unrelated, they exchange parents. If related, the lower node's subtree goes to the upper node's old parent, and the upper node is attached to a uniformly chosen node of the lower node's subtree D (lower node included). Correction `|D| / |N|`, where N is the upper node's subtree after the cut (upper included). SCITE allows sibling pairs, which are no-ops there.
    - Ours: the same, built on `Tree.swap_subtrees`, but sibling pairs are excluded (no no-ops). The number of valid pairs then differs between trees, so `log_q` counts the valid pairs in both trees. That count needs only child counts from `parent` (a `bincount`), not the proposed tree's whole-tree caches. The root is never chosen.
    - `log_q_forward = −log(valid pairs in old tree) − [related] log |D|`; `log_q_reverse = −log(valid pairs in new tree) − [related] log |N|`.
    - Applicable iff some non-root node's parent is not the root (otherwise all non-root nodes are siblings, or there are fewer than two).
    - `changed_nodes`: the nodes in the two moved subtrees whose genotype changed.
  - `MoveMutation` (moves one mutation to another node, the root included, so the search can reach trees with a mutated root; COMPASS `move_SNV`). Because empty nodes are invalid, it is not applicable to a mutation that is alone on its node. Emptying a node is a dimension change (a later merge/delete move), not a fixed-dimension move.
  - **Mutated root: decided 2026-11-30 (user).** Mutations are allowed on the root. `MoveMutation` may target the root, and `SwapNodeLabels` may involve it. The detailed-balance test enumerates trees with and without a mutated root. Rejected alternative: require an unmutated root, so moves never touch it.
    - **The root always represents healthy tissue** in the dynamics model: it is INSCITE's clone 0, the fixed reference (fitness 1, growth rate 0; `growth.py:54`). Mutations on the root are therefore mutations present in healthy tissue as well (e.g. germline variants or clonal haematopoiesis); they are carried by every clone.
    - **No additional root node is ever introduced**, neither by the moves nor by the Step 4 conversion, even if the root carries mutations. The tree's root maps to row 0 directly.
    - Points to revisit in Step 4 (not blockers): `model.py:270` documents clone 0 as carrying no variants, and `simplify_clonal_structure.py` warns when no unmutated clone sits at row 0. Both conventions must accept a mutated clone 0 for trees from this search.
- Dimension-changing moves come later and only need new classes: `SplitMerge`, `AddDeleteNode`, add/remove mutation. Check against COMPASS `Tree.cpp` when writing them.
  - **Note: label multiplicity (found 2026-11-30 while writing the bullet point 4 tests).** `Tree` numbers its nodes, so arrays that differ only by renumbering the non-root nodes describe the same biological tree. Every non-root node carries a distinct, non-empty mutation set, so each biological tree with n nodes appears exactly (n−1)! times as an array.
    - With fixed-dimension moves this is a constant factor and changes nothing; the detailed-balance test samples uniformly over arrays.
    - Once moves change n, a flat prior over arrays favours larger trees by (n−1)!. The `TreePrior` (Step 5) must include a −log (n−1)! term, or the dimension-changing moves must work on a canonical labelling. Decide this together with these moves, and extend the detailed-balance test across node counts to check it.
  - **Note: moves that change many nodes (raised 2026-12-14, during the walkthrough; scheduled as Step 8 on 2026-12-15, together with the direction-flip move).** Example: a *direction swap*, where a mutation's state goes (1,1) → (2,0) at node v instead of (2,0) → (1,1). Then every node changes: the subtree of v by −Δ[m] and all others by +Δ[m]. This already happens today whenever `MoveMutation` or `SwapNodeLabels` involve the root (`changed_nodes` = everything outside one subtree).
    - **Key fact:** adding the same per-cell amount c to *every* node's row doesn't change that cell's attachment posterior. It only adds c to its log-likelihood (log Σ exp(L + c) = c + log Σ exp L), so it costs O(cells), not O(nodes × cells).
    - **Proposed fix: store the rows relative to the root.** Keep the root's row as a per-cell offset `R`, and every node's row as `L[v] − L[root]`. In `ReadCountState` this means `log_lik = Σ_c (R_c + shift_c + log S_c)`, with the weights and running sums built from the relative rows. A change that hits all nodes equally is then a change of `R` alone. Example costs:
      - a direction swap at v: `R += Δ[m]`, and only the subtree of v changes (by −2Δ[m]);
      - moving a mutation onto the root: `R += Δ[m]`, and only the old node's subtree changes (by −Δ[m]).
      - So the cost is O(cells × the subtree), as for the current non-root moves.
    - **Contract change needed:** today `changed_nodes` would be "all nodes". Redefine it as *the root, if its genotype changed, plus every node whose genotype relative to the root changed*. For moves that don't touch the root this is identical to today's definition, so `PruneReattach`, `SwapSubtrees` and non-root uses of the other moves are unaffected. Only the root cases of `MoveMutation`/`SwapNodeLabels` get smaller sets. Verify with the existing exact `changed_nodes` tests (updated for the root cases) and the incremental-vs-full comparison along chains.
    - **Modelling:** a direction swap is equivalent to "mutation on the root plus a loss at v", e.g. a germline heterozygous SNP with copy-neutral LOH in a subclone. It fits the general per-edge state-change recursion (Step 3: add `T[state(child)] − T[state(parent)]` on each edge). Losses need a sign in `_acquired_sums` (+Δ for gains, −Δ for losses).

### Step 3. `src/inscite_py/sc_likelihood.py`: pluggable single-cell likelihood
- `SingleCellLikelihood` Protocol: `cell_log_lik(tree) -> (n_cells,)`. Each cell's attachment is marginalised, and the attachment prior is included.
- `AttachmentPrior` Protocol: `log_probs(tree) -> (n_nodes,)`. Starts as `UniformAttachment` (−log n_nodes, which is *not* constant once n_nodes varies). Node probabilities learned with EM (COMPASS `node_probabilities`) come later.
- `ReadCountLikelihood(sc_data, variant_names, error_rate, concentration, dropout_rate, background_rate, attachment_prior)` is the first implementation. **Site model (user decision, 2026-11-30): SCATI's joint BetaBinomial model with allelic dropout and background** (cbg-ethz/SCATI, `Scores::compute_SNV_loglikelihoods_joint`), written for a general copy-number state:
  - A genotype state is `(c_ref, c_alt)` copies at a locus. **For now only three states are used:** `(2, 0)` wild type, `(1, 1)` heterozygous, `(0, 2)` homozygous mutated. The formula and code accept any state, so copy-number changes only need new states, not a new model.
  - Each copy survives (is amplified) independently with probability `1 − d` (`dropout_rate`). For each subset with `k` surviving ref and `l` surviving alt copies, `k + l ≥ 1`, with weight `C(c_ref, k)·C(c_alt, l)·(1−d)^(k+l)·d^(c_ref−k+c_alt−l)`, the alt reads are `BetaBinomial(total, ω·(k+l)·f, ω·(k+l)·(1−f))` with mean `f = (l·(1−ε) + k·ε)/(k+l)`. Here ε (`error_rate`) is the allelic/sequencing error and ω (`concentration`) the concentration per surviving copy.
  - If every copy drops out (weight `d^(c_ref+c_alt)`; the whole likelihood for `c_ref = c_alt = 0`), reads are background: `BetaBinomial(total, ω·b/2, ω·b/2)`, mean 0.5, with b = `background_rate`. This covers ambient DNA, contamination and mis-mapping.
  - The site probability is the weighted sum (log-sum-exp) of these terms. Zero depth gives probability 1, so it contributes 0. Relation to an overdispersion ρ: the effective Beta concentration is `ω·(k+l)`, so `ρ = 1/(ω·(k+l) + 1)`.
  - SCATI's defaults for reference: ε = 0.02, d = 0.03, b = 0.04. In our API all four parameters are required, with no defaults.
  - At construction the likelihood precomputes one `(n_cells, n_mutations)` table of site log-likelihoods per supported state. The tree assigns each node × mutation a state from `genotype_total` and `genotype_alt` (c_ref = total − alt). Currently every included mutation is `(1, 1)` below the node acquiring it and `(2, 0)` elsewhere. Excluded mutations are `(2, 0)` everywhere. `(0, 2)` is supported by the model but no tree produces it yet; it needs a later mechanism, e.g. loss of heterozygosity.
  - Per tree: `L[c, v] = Σ_j T[state(v, j)][c, j]`. With the current two states this is `Σ_j T₂₀[c, j] + Δ[c, :] @ genotype_alt[v, :]`, with `Δ = T₁₁ − T₂₀`.
  - Equivalently, recursively down the tree: `L[:, v] = L[:, parent(v)] + Σ_{m ∈ mutations(v)} Δ[:, m]` (COMPASS `compute_attachment_scores_parent`). A full evaluation is then O(cells × mutations), not O(cells × mutations × nodes).
  - **Incremental update:** `update(prev_L, proposal)` recomputes only the columns in `proposal.changed_nodes`, walking the moved subtree in DFT order. The sampler keeps the current tree's `L` (n_cells × n_nodes, ~250 × 250 floats) and replaces it on accept.
  - **Performance requirement (user decision, 2026-11-30):** the update must work from `changed_nodes` and the parent links of the proposed tree only. It must not touch the new tree's whole-tree caches (`dft_order`, `node_ancestor_matrix`, `genotype_alt`). Measured on a synthetic 231-node tree: building those on a fresh tree costs ~125–450 µs, i.e. 2–7.5 min per 10⁶ proposals, while creating the `Proposal` and doing the edit cost ~6 µs. The requirement relies only on the generic `Proposal.changed_nodes` contract, so it holds for any move.
  - Must always match the full recompute; this is a unit test and a real-data check (random proposals on a real dataset, `np.allclose`).
  - Real-data check reports time per full vs incremental evaluation.
  - Zero-depth entries contribute 0.
  - Excluded mutations (`-1`) are scored as wild type `(2, 0)` in every cell, so every tree is scored on the same data.
  - **Variants missing from the single-cell data** (user decision, 2026-11-30): logged as a warning, not an error. They contribute nothing to the likelihood: they are scored as zero coverage, so where they sit in the tree doesn't matter.
  - Generalising to more states only changes which state each node × mutation gets; the recursion then adds `T[state(v)] − T[state(parent)]` for the mutations whose state changes on the edge.
- `attachment_posterior(tree) -> (n_cells, n_nodes)` and `map_attachment(tree)`: used for cell assignment.
- `BinaryGenotypeLikelihood` (fd/ad on the `genotype` layer, can be checked against `workflow/scripts/bscite_to_inscite.py:96`): a stub raising `NotImplementedError`.

### Step 4. Tree → `ClonalStructure` (CAPP-seq reuse) — runs after Step 5
- `ClonalStructure.from_genotypes(*, variants, clone_ids, variant_alleles, total_alleles, relative_proportions)` in `types.py` (first written as the method `with_genotypes(self, ...)` on a template structure; reworked 2026-12-15).
  - **Done (2026-12-15, uncommitted).** It copies `var`/`uns` from a validated variant source and skips the `var_names` regex and annotation expansion by bypassing `__post_init__`.
  - It re-runs only `X` and the clone checks, plus shape, uniqueness and non-negativity checks of its inputs.
  - The clone count is free (independent of the source's rows).
  - Variant allele counts may not exceed total allele counts (user decision, 2026-12-15). The check lives in `ClonalStructure._verify_subclass_specific`, so `from_matrices`, `from_scDNA` and `from_genotypes` all enforce it. It exposed a bug in `from_scDNA` (a square clone × variant table was read transposed by polars), fixed with `orient="row"` and a regression test.
  - The never-implemented `update_allele_counts` stub is removed (user decision), with its README line.
  - **Reworked (user decision, 2026-12-15, variant-set split; done):** the variant source no longer has to be a `ClonalStructure`. It is the class method `ClonalStructure.from_genotypes(variants=..., ...)`, where `variants` is any `VariantData` (normally the `CappseqData`; a `SingleCellData` or `ClonalStructure` also works). It uses only the source's `var`, `uns` (copied whole, including e.g. a patient entry) and variant order; the source's rows don't leak into `obs`.
- New `src/inscite_py/tree_structure.py`:
  - `TreeToStructure(variants, *, cache_size=128)` (**done 2026-12-15, uncommitted**; `tests/test_tree_structure.py`, 21 tests): every node is a clone, which is natural now that nodes already group mutations. No empty-node handling is needed, since `Tree` forbids them.
    - **Variant source (user decision, 2026-12-15):** `variants` is any `VariantData`, normally the CAPP-seq data, built once before the MCMC. No template from an earlier iteration or from B-SCITE is needed, so the first iteration is no special case. See "Variant sets" below.
    - The output has the variants of T ∩ source, in the source's order (as `CappseqModel` requires). Tree variants missing from the source are dropped with a warning (not an error); source variants not in the tree are left out.
    - The root → row 0 (clone 0, healthy tissue), whether or not it carries mutations. No extra row is prepended (user decision, Step 2 bullet point 4). A mutated root's variants are then non-zero in row 0 and in every other clone.
    - `variant_alleles = genotype_alt`, `total_alleles = genotype_total`, matching `bscite_to_inscite.py:273`.
    - Proportions from attachment counts when given, else uniform.
    - Small LRU cache keyed on the tree's variant names and `tree.as_key()`, for uniform-proportion results only (calls with a cell assignment aren't cached). A cache hit returns the same object, so returned structures must not be modified in place (documented).
    - The variant restriction (restricted copy of the source if it has extra variants, tree column per shared variant, the warning) is computed once per tree variant set, so the warning appears once per run, not per tree.
    - No shared variant at all raises `ValueError`.
    - **Consistency with the cell assignment (user decision, 2026-12-15):** node `v` becomes clone id `"v"`, the same string `SingleCellModel.assign_cells_by_max_posterior` returns for cells attached to `v`. A test checks that the converted structure's clone ids match that assignment, so cell assignments and clones always line up.
  - ~~`attach_cells`~~: **dropped (2026-12-15).** `SingleCellModel.assign_cells_by_max_posterior(tree, min_posterior=...)` already returns cell → clone id in the format `SingleCellData.set_cell_assignment` accepts, with uncertain cells left missing.
  - ~~`ChainCompression`~~: **dropped for now (2026-12-15).** It would merge unbranched chains of B-SCITE trees (port of `find_chains`, `compress_bscite_tree.py:91`). A convenient add-on for later, but far too slow to run inside the MCMC. See Out of scope.

### Variant sets: tree vs single-cell vs CAPP-seq (GitHub issue; split adopted 2026-12-15, user decision)
The issue: "Once a CappSeqData object and a SingleCellData or ClonalStructure object is loaded, a strategy needs to be found to deal with non-identical variant sets." Three sets: T (the tree's `variant_names`), S (single-cell), C (CAPP-seq).

**Rule: the tree's variant set is the master. Each data source scores only the tree variants it measures; a variant it doesn't measure contributes nothing to that source's likelihood.**
- Single cells vs tree: already so since Step 3 (tree variants missing from S: warning, scored as zero coverage; S-only variants ignored).
- CAPP-seq term: restrict the CAPP-seq data and the converted structure to T ∩ C, in the CAPP-seq order. The restricted CAPP-seq data is computed once before the MCMC and doubles as `TreeToStructure`'s variant source. The intersection is fixed for the run, so every tree is scored on the same data.
- CAPP-seq variants not in the tree are dropped from the CAPP-seq term with a warning listing them. To use them, put them in the tree's variant set so the search places them.
- Choice of T: single-cell-only inference uses T = S; with joint scoring (Step 6) use T = S ∪ C, as B-SCITE does. C-only variants are then placed by the CAPP-seq term alone.

**Split:**
- **Step 4 (now):** `ClonalStructure.from_genotypes` and `TreeToStructure` take any `VariantData` as variant source and restrict to T ∩ source, in the source's order, with a warning for tree variants the source lacks.
- **Step 6 (joint scoring):**
  - **Done (2026-12-15, uncommitted; user decisions):** `reconcile_variants(capp_data, other)` in `types.py`, replacing the commented-out draft. With a `SingleCellData` it takes the **union** of variants: each data set is padded with zero coverage for variants only the other technology measured (other layers, extra `var` columns and `varm` entries get NaN). With a `ClonalStructure` it takes the **intersection** (padding a structure would invent genotypes; `CappseqModel` needs identical variants). Both cases: sorted by **genomic position** (chromosome 1-22, X, Y, M/MT, then position), a warning about the variants one side doesn't cover. Any other `other` raises `TypeError`. The workflow's `run_inscite.py` now uses it instead of its own copy (its variant order changes from alphabetical to genomic).
  - It raises if the two `uns["reference_genome"]` entries differ or no variant is shared. Matching is by variant id `chr:pos:ref/alt`; normalising indel representations is a bigger job, possibly a separate issue.
  - **Decision needed before writing `CappseqTreeScore`: clones that CAPP-seq can't tell apart.** After restricting to T ∩ C, a clone whose distinguishing mutations are all missing from C has its parent's CAPP-seq genotype, so its fitness isn't identifiable from CAPP-seq. Options: merge such clones for the CAPP-seq term only (adding up their proportions), or keep them and let the single-cell term and a prior decide. Less frequent with T = S ∪ C, but S-only variants can still cause it.

### Step 5. `src/inscite_py/tree_search.py`: sampler, prior, CAPP-seq hook — runs before Step 4
- `TreePrior` Protocol: `log_prior(tree)`.
  - `UniformTreePrior` first.
  - Later: penalties per node or per event (COMPASS `compute_prior_score`). This prior is required as soon as dimension-changing moves exist.
- `TreeScore` Protocol: `__call__(tree) -> float`.
  - `SingleCellTreeScore(lik)` = Σ `cell_log_lik`.
  - `CappseqTreeScore(to_structure, capp_data, ...)` is the hook. Its intended body is a nested `CappseqModel(...).fit(mode="dependent")` → −nll. It raises `NotImplementedError` with that design documented.
  - `CombinedScore(terms, weights)`.
- `MutationTreeMCMC` (frozen): `score`, `prior`, `moves: MoveSet`, `n_iterations`, `thin`, `temperature=1.0`. Debug checks are switched on through the move set (`MoveSet.default(debug=True)`); the sampler adds none of its own in the loop.
  - Acceptance, with `proposal = moves.propose(tree, rng)`:
    `log α = Δscore/T + Δlog_prior + proposal.log_hastings`.
    The score and prior define the target distribution; `log_hastings` is everything about the proposal mechanism. The sampler adds the two and never computes selection or `log_q` terms itself.
  - `run(initial_tree, rng) -> TreeSearchResult` (`best_tree`, `best_score`, `score_trace`, thinned `samples`, acceptance per move).
  - Explicit keyword-only `rng: np.random.Generator`, as in `simulate.py`.

### Walkthrough after Step 5 (user's to-do, 2026-11-30)
Right after the MCMC is up and running: **"walk me through the sc-likelihood, the wiring and the mcmc engine so I can validate everything myself"**. Steps 3, the `SingleCellModel` wiring and Step 5 were implemented without the user's step-by-step review, at the user's request, to get a working sampler quickly. This walkthrough is where they get reviewed.

### Decision point: JAX (user decision, 2026-11-30; moved behind Step 8 on 2026-12-15)
Once the sampler works (Step 5), measure real chains on a real dataset, then decide whether and how to use JAX. Until then everything stays NumPy.

**Expected data sizes (user, 2026-11-30):** 500–8,000 cells and 10–250 mutations. Benchmarks and the JAX decision use these sizes. At 8,000 cells × 251 nodes the per-node matrix has ~2 million entries, so per-iteration work must scale with the changed nodes, not with all nodes.

**Measure first:** iterations per second; how many iterations a chain needs to converge (score traces from the B-SCITE start and from random starts); and the split of time between likelihood update, marginalisation, moves and `MoveSet`.

**Known facts going in** (synthetic data at the real dataset's size, 250 cells × 230 mutations, Mac):
- ~360 µs per iteration on a 231-node tree: update ~157 µs, marginalisation ~200 µs. That's ~180 µs on a 60-node tree. The moves add ~0.1–0.2 ms.
- A jitted JAX call from Python costs ~10–50 µs fixed overhead.
- The incremental update has a different number of changed nodes every iteration, while JAX compiles for fixed shapes (recompiles or padding).
- So a drop-in JAX `ReadCountLikelihood` is unlikely to speed up a single chain at this size.

**Options to decide between:**
1. **Stay with NumPy**, if real chains are fast enough.
2. **Batch many chains or temperatures with `jax.vmap`** (parallel tempering, restarts). This is the most likely candidate: it gives a GPU enough work.
3. **The whole MCMC loop in JAX (`lax.while_loop`).** It removes per-iteration Python overhead, but needs trees as fixed-size arrays (padding plus "node in use" masks once node counts vary) and moves as pure functions. That is a redesign of Steps 2 and 5.
4. **JAX only for large datasets** (thousands of cells), where single full evaluations become big enough.

**Preserved for any choice:**
- The `SingleCellLikelihood` interface lets a `JaxReadCountLikelihood` sit next to the NumPy one without touching moves, `MoveSet` or sampler.
- The exact NumPy implementation and its tests serve as the correctness reference.

### Step 6. Wiring
- **`SingleCellModel` as the package's entry point for single-cell inference (user decisions, 2026-11-30).** It is a thin facade in `model.py`, the counterpart of `CappseqModel`. The implementation stays in `sc_likelihood.py` (and the sampler in `tree_search.py`), following the existing `growth.py` / `CappseqModel` split:
  - The constructor simply requires the data and a likelihood: `SingleCellModel(single_cell_data, likelihood)`, frozen. The old "data *or* clonal structure" guard (a simulation use case) is dropped.
  - `log_lik(tree)` and `cell_log_lik(tree)` are thin pass-throughs to the likelihood.
  - `assign_cells_by_max_posterior(tree)` (renamed from `assign_cells_by_max_likelihood` on 2026-12-15, user decision) works **directly on a `Tree`**, with no Tree → `ClonalStructure` conversion. It takes each cell's most probable node from `attachment_posterior`, leaves cells whose posterior is below `min_posterior` (default 0.2) unassigned, and returns a cell → node assignment that `SingleCellData.set_cell_assignment` accepts.
  - Later, `search_tree(...)` drives the Step 5 MCMC.
  - **Done before Step 5** (user decision, 2026-11-30), so the MCMC is driven through `SingleCellModel` from the start. `search_tree(...)` is then added in Step 5. The rest of Step 6 (exports, docstrings) stays at its place.
- `__init__.py`: export `Tree` and `MutationTreeMCMC`. **Done (2026-12-15, uncommitted):** also `SingleCellModel`; `tests/test_package.py`.
- Update the "not implemented" docstrings in `model.py` and `cli.py`. `Inscite.search_structure` stays future work. **Done (2026-12-15, uncommitted):** `cli.py` module docstring and `Inscite.sc_data`, the first "Known limitations" bullet in `README.md`, and the clone 0 note in `model.py`'s `_compute_clonal_first_appearance`.
- **Joint single-cell + CAPP-seq scoring** (moved here from out of scope, 2026-12-15): implement `CappseqTreeScore` (needs Step 4's `TreeToStructure`) and score trees with `CombinedScore` of `SingleCellTreeScore` and `CappseqTreeScore`.
  - **Design decision (2026-12-15, user): profiled free-fractions score (option B).** A nested dependent fit per tree (the original plan) costs ~0.6 s per tree plus ~50 s JAX compilation per new clone count, and doesn't converge reliably (see the deferred item below). Instead, `CappseqTreeScore(tree)` = the maximum over each time point's clone fractions (free, on the simplex, no growth model) of the CAPP-seq binomial log-likelihood. With 2 total copies everywhere the expected VAF is linear in the fractions, so the log-likelihood is concave: a unique maximum value, cheap to find (per time point, warm-started, cached by tree). The growth dynamics are fitted afterwards (`CappseqModel.fit(mode="dependent")`) on the chosen tree(s). The fractions themselves aren't identifiable with many clones and few time points; only the maximum value is used. With copy-number states (total ≠ 2) the VAF stops being linear and concavity may be lost.
  - Options considered and not taken now: nested dependent fit (A); sampling the dynamics parameters jointly with the tree (C, recorded as a possible later step after Step 8); two-stage acceptance, single-cell first (D, can be added on top of B if profiling shows it pays); padding to a fixed clone count for JAX (E, only needed for JAX-based options).
  - **Done (2026-12-15, uncommitted):** `tree_search.profile_clone_fractions` (the maximiser, a separate function: clone VAFs and reads in, maximum log-likelihood and fractions out) and `CappseqTreeScore(capp_data, variant_names, *, tol, max_iterations, cache_size)` with `profile(tree)`, incremental `initial`/`updated` (warm start from the current fractions) and an LRU cache by tree. Same likelihood as `CappseqModel` (ε = 1e-7 VAF scaling, binomial coefficients included; zero-depth entries contribute 0 in both since `CappseqModel`'s clamp of zero depth to 1 was removed on 2026-12-16). Tree variants missing from the CAPP-seq data: one warning at construction, contribute nothing. 18 tests in `tests/test_tree_search.py`, independent of the solver (closed forms, brute-force grid maximum, equivalence with `CappseqModel.independent_vaf_objective`, variant handling, warm vs cold along a chain, exact cache hits, the true tree ranked highest on noise-free data).
  - **Solver benchmark (2026-12-15, synthetic, Mac, 182 clones × 230 variants × 6 time points):** each time point is a mixture-proportion MLE, solved in the equivalent bound-constrained form (maximise Σ reads·log likelihood − W Σf over f ≥ 0; the optimum has Σf = 1).

    | Solver | Cold | Warm (median, 10 proposals) | Max gap to best |
    |---|---|---|---|
    | L-BFGS-B, ftol 1e-15, gtol 1e-10 (**chosen**) | 0.53 s | 0.37 s | 3e-7 |
    | Interior-point Newton | 1.2 s | 1.4 s | 0 |
    | SQUAREM-accelerated EM | 17.5 s | 11 s | 1e-2 |
    | Plain EM, 20,000 iterations (first implementation, replaced) | 4.2 s | – | 4.5 |

    - Plain EM converges far too slowly when fractions are poorly determined; EM also can't move a clone off fraction 0, which breaks warm starts.
    - Looser L-BFGS-B tolerances are up to 8× faster but leave gaps of 3.6–24 log units: not acceptable as MCMC noise.
    - Warm starts help little (0.53 → 0.37 s). Most time is Python/scipy overhead (~2,300 iterations at ~145 µs; the matrix products take ~10 µs).
    - In the package: ~0.4 s cold, ~0.32 s warm, gap ≤ 3e-7. That is ~50–1,000× a single-cell iteration (0.4–8 ms); 10⁴ iterations ≈ 1 h.
  - **Done (2026-12-15, uncommitted; user decision: extend `search_tree`): the CAPP-seq likelihood is called inside the inference loop.** `SingleCellModel.search_tree(initial_tree, *, ..., capp_data=None, cappseq_weight=None)`: with `capp_data` the MCMC scores every proposed tree with `CombinedScore([SingleCellTreeScore, CappseqTreeScore(capp_data, initial_tree.variant_names)], [1, w])`, w defaulting to 1. Without it, unchanged. `cappseq_weight` without `capp_data`, or a negative/non-finite weight, raises `ValueError`. 7 tests in `tests/test_single_cell_model.py`; the key one: single cells without reads can't tell trees apart, so only the CAPP-seq term evaluated in the loop lets the chain reach the best CAPP-seq tree among all 4-node trees.
  - **To do later (user's manual verification of this step, requested 2026-12-15):** walk through the joint search yourself, as in the walkthrough after Step 5: `CappseqTreeScore` (likelihood, variant handling, warm starts, cache), `profile_clone_fractions` (the L-BFGS-B reformulation), and the `search_tree` wiring, plus the step-6 real-data script and its output. Open questions to look at then: (1) single-cell coverage on a real dataset (the step-6 run found reads for only 2 of the 230 tree variants, vs ~31 expected; check names vs coverage); (2) with few covered variants the single-cell term mostly rewards node counts per genotype class (uniform attachment prior), not structure; (3) the CAPP-seq term dominates (+2,370 vs +445 on a real dataset, compressed start, 1,000 iterations; tree relations changed substantially: only 29% of nested pairs kept); (4) the dependent fit on start and best tree didn't move (identical fitness min/median/max for both trees, `success False`), so it can't yet confirm the joint search's trees (see the deferred convergence item).
  - **Open: speed of the CAPP-seq score.** Decide after a real joint run on a real dataset. Options: (1) two-stage acceptance (D): evaluate the CAPP-seq term only for proposals that pass the single-cell stage (exact; saves 5–10× if most proposals are rejected there); (2) a solver built for mixture proportions (mixSQP, Kim, Carbonetto & Stephens 2020) or a compiled solver (JAX/numba) to remove the overhead; (3) parallelise over time points (up to 6×). Benchmark scripts: scratchpad only (`bench_solvers.py`, `bench_loose.py`), to be moved to `dev/tree_scaffold/` if kept.
  - **Note (2026-12-15, user decision): caching with a cell assignment.** `TreeToStructure` caches only uniform-proportion results; calls with a cell assignment build a new structure every time. Kept that way until this step shows whether it matters. If `CappseqTreeScore` uses proportions from the single-cell assignment for every tree (e.g. with `fix_initial_timepoint`), add a cache keyed on the tree plus the computed proportions (one value per clone, cheap to hash), not on the assignment itself: hashing up to 8,000 cells costs about as much as converting, and keying on the Series object is wrong because it is mutable. The assignment follows from the tree, so the score could compute it once per tree, alongside the single-cell score.
- **Variant-set reconciliation** (added 2026-12-15): `reconcile_variants` **done** (see "Variant sets" under Step 4). Still open, to decide before `CappseqTreeScore`: clones CAPP-seq can't tell apart (none on a real dataset, see the Step 4 findings).

#### Deferred: convergence of the dependent CAPP-seq fit (added 2026-12-15, user decision: lower priority)
On a real dataset (182 clones, 181 fitness parameters, 1 restart), `CappseqModel.fit(mode="dependent")` stopped without converging ("Positive directional derivative for linesearch") on both the workflow's structure and the converted tree. If a tree score relies on this fit, optimizer noise would enter the MCMC's acceptance decisions. Options, in order:
1. Measure first: rerun on a real dataset with more restarts and/or another optimizer (e.g. L-BFGS-B), and compare the non-converged result with the best one found. If the gap is small next to typical score differences between trees, accept it.
2. Otherwise fix the fit in `CappseqModel`: rescale parameters, pass JAX gradients to the optimizer, or switch optimizers. This would also improve the workflow's existing `inscite/` fits.
Not a blocker for the CAPP-seq tree score design, which is decided separately (see the Step 6 joint-scoring bullet).

### Step 7 (last task, done by the user). Test the step-0 workflow commits, then merge `workflow-updates` into `main`
The step-0 commits were staged per theme in mixed files and haven't been tested on their own. The user:
1. Runs the tests on `workflow-updates`: on Euler, `git switch workflow-updates && pixi run -e test test` (at least `tests/test_workflow.py`). Optionally checks commit by commit with `git rebase -x "pixi run -e test pytest tests/test_workflow.py" main` to find a bad split.
2. Runs a Snakemake dry run against the real config (`snakemake -n` in `workflow/`). New in this branch:
   - `preprocess_cappseq` needs `results/metadata.csv`,
   - the driver-annotation rules need `data/dlbcl_driver_genes.csv`.
   Optionally runs the changed rules for real on one patient and checks the outputs (`cappseq_data.h5ad` months axis, `*driver_mutations.tsv`).
3. If everything passes, merges `workflow-updates` into `main`, locally or via a PR. Claude pushes or opens a PR only when asked.
4. Afterwards:
   - Rebase `tree-scaffold` onto the new `main`, so it picks up the `.gitignore` entries for slurm logs and per-patient configs.
   - Optionally rebase `prototype_fitness_model_tweat` (commit `6ed00ff`) onto it too.
5. Fix the stale assertion in `tests/test_workflow.py::test_build_clonal_structure_and_attachment_end_to_end` (added 2026-12-16). Commit `8ebfd61` made `bscite_to_inscite.py` diploid (`total_alleles = 2` everywhere, a carried variant reads as VAF 0.5), but the test's last line still expects `total_alleles == 1`. Change it to `== 2`, with a comment on the diploid convention. This is the only failure in the full suite on Euler (also on `main`); the other assertions pass.

### Decision point before Step 8: mutation exclusion (scheduled 2026-12-15, user decision)
Keep mutation exclusion (`mutation_node = -1`) or drop it. Decide before writing dimension-changing moves (Step 8). See "Open question" below for the background.

### Step 8 (added 2026-12-15, user decision). Direction-flip move with root-relative likelihoods, and dimension-changing moves
A new move flips a mutation's direction: at its node it goes (1,1) → (2,0) instead of (2,0) → (1,1), so the mutation is present outside that node's subtree and absent inside it. Such a move changes every node's genotype. The likelihood change that keeps it cheap is done **in the same step, not earlier** (user decision): design and reasoning in the Step 2 note "moves that change many nodes".
1. **(done)** **Representation (decide first):** how `Tree` records a flipped mutation (e.g. a per-mutation direction flag, or the per-edge gain/loss events of the general state recursion). Check the biological reading: a flipped mutation is present at the root, i.e. in healthy tissue (e.g. a germline heterozygous SNP with copy-neutral LOH in a subclone).
2. **(done)** **Likelihood:** signed `_acquired_sums` (+Δ for gains, −Δ for losses), and root-relative rows in `ReadCountState` (per-cell root offset `R`; `log_lik = Σ_c (R_c + shift_c + log S_c)`).
3. **`changed_nodes` contract change:** the root, if its genotype changed, plus every node whose genotype relative to the root changed. This also shrinks today's root cases of `MoveMutation`/`SwapNodeLabels`.
4. **The move itself**, with exact enumeration tests and the exact detailed-balance test (with and without flipped mutations).
5. **Dimension-changing moves** (moved here from out of scope, 2026-12-15): `SplitMerge`, `AddDeleteNode`, and add/remove mutation if exclusion is kept. Design notes in Step 2, bullet point 5, including the label-multiplicity decision (−log (n−1)! in the `TreePrior` or canonical labelling) and the detailed-balance test across node counts.
- Tests first: incremental vs full recomputation along chains that include root moves and flips; exact `changed_nodes` for the root cases.
- Real-data check: per-iteration time on a real dataset before and after, with the root moves in the move set.

### Possible later step (recorded 2026-12-15, user decision): joint sampling of the dynamics parameters (option C)
Instead of profiling the CAPP-seq fractions (Step 6), make the growth-model parameters part of the MCMC state, so temporal consistency (the growth model) also guides the choice of tree. Rough size: Steps 3 and 5 together or more. Only after Step 8, and only if B's results suggest the growth model is needed to choose trees (e.g. if B fails to recover B-SCITE's structure on a real dataset). Parts:
1. Model decisions: priors on relative fitness (e.g. log-normal around 1) and initial fractions (e.g. Dirichlet); `clone_first_appearance` kept as a deterministic function of tree and data, or sampled.
2. Sampler state (tree, θ): `MutationTreeMCMC`, `TreeScore` and `TreeSearchResult` contracts change; tree moves carry θ by node.
3. Moves for θ: gradient-based (MALA/HMC) with JAX gradients of `binomial_objective`, a simplex parametrisation with its Jacobian, step-size adaptation.
4. CAPP-seq term in tree moves: one forward pass per proposal at the current θ (compiled once per clone count).
5. Dimension-changing moves (Step 8) then need θ proposals for new clones and Jacobian terms (reversible jump).
6. Testing: statistical instead of exact (prior recovery with no data, simulation-based calibration, mixing diagnostics).
7. Validation needs joint scDNA + CAPP-seq simulation (scDNA simulation is an open GitHub issue).
Risks: identifiability ridges (many clones, few time points), interacting tree/parameter mixing, slower iterations. B's CAPP-seq scoring code (genotypes vs bulk reads, variant handling, caching) carries over.

## Open question
- **Mutation exclusion (`mutation_node = -1`).** It is supported in the representation and the likelihood (scored as background), but no add/remove-mutation move is written yet. COMPASS has this move commented out. Decide before writing dimension-changing moves (scheduled as the decision point before Step 8); if not needed, drop `-1` and filter mutations up front as the workflow already does.

## Out of scope
All items below are tracked as GitHub issues (2026-12-15), as are the `annotate_pathogenicity.py` under-calling bug and the dynamics-based resistance analysis.
- Learning ε and ρ, and EM node probabilities.
- JAX (decided after Step 8; see the decision point above).
- Doublets.
- CNAs.
- A Snakemake rule.
- scDNA simulation in `SimulationData`.

Not yet a GitHub issue:
- Normalising variant ids across callers (indel representation) before matching variant sets; see "Variant sets" under Step 4.
- `ChainCompression` (dropped from Step 4 on 2026-12-15): merging unbranched chains of one-mutation-per-node trees (B-SCITE), as a convenience for loading and comparing such trees outside the MCMC.

## Tests (one file per module: `tests/test_tree.py`, `test_tree_moves.py`, `test_sc_likelihood.py`, `test_tree_structure.py`, `test_tree_search.py`)
Follow the existing style: module-level factory functions, no fixtures, `SingleCellData.from_matrices` with pandas frames (as in `tests/test_types.py:51`).
- `Tree`:
  - rejects invalid trees,
  - `genotype_alt` on a hand-built tree with several mutations in one node,
  - SCITE/B-SCITE parent vector round trip (root relabelling).
- Moves:
  - `TreeMove` (bullet point 1): it can't be instantiated itself, and a subclass missing any of its four abstract members can't be instantiated. Test-defined subclasses are only inputs here; each assertion must be able to fail because of `tree_moves.py`.
  - `Proposal` (bullet point 2): defaults of the `MoveSet` fields, `log_hastings` from all four terms, frozen, and completion via `dataclasses.replace` leaving the original unchanged. No validation tests here; `Proposal` has no checks.
  - `MoveSet` debug mode (bullet point 3): each of the four checks raises with `debug=True` and is skipped with `debug=False`, using test-defined faulty moves as inputs (non-finite `log_q`, bad `changed_nodes`, invalid tree, no-op).
  - every proposal stays valid,
  - `log_q` values are consistent,
  - a dummy custom move plugs into `MoveSet`,
  - `log_selection_prob` renormalises correctly when a move doesn't apply,
  - `MoveSet.propose` fills in the selection terms, and `log_hastings` equals the sum of its parts.
- **Exact, not statistical, for the current moves (user decision, 2026-11-30).** The existing tests assert on no sampled frequencies, so a correct change in how one of these moves draws random numbers can never make a test fail by chance.
  - This is possible because the four current moves draw only discrete choices (`rng.integers`, `rng.choice`). A test helper (`_EnumeratingRng`) runs such a move once along every possible sequence of choices, which gives its exact distribution of proposed trees.
  - It is **not** a rule for all future moves: the `TreeMove` contract allows any draws. A future move with continuous draws would need its own (e.g. statistical) tests.
  - Per move: proposed trees equal the reference set exactly; `log_q_forward` equals the exact probability of each tree; `log_q_reverse` equals the reverse move's exact probability of going back; `changed_nodes` checked on every enumerated proposal.
  - `MoveSet` selection: a stand-in generator feeds `random()` the midpoints of 1000 equal bins, so the share per move is exact (e.g. 250/750 for weights 1/3).
- **Detailed balance**, exact: for each fixed node count (2, 3, 4 nodes, 3 mutations, mutated roots included), build the exact Metropolis–Hastings transition matrix for a flat target from `log_selection_prob`, the enumerated move distributions and `MoveSet.complete(...).log_hastings` (the same code `propose` uses). Check `P == Pᵀ` (detailed balance for a flat target), row sums ≤ 1, and that every tree is reachable. Every new move must pass this; it is the main safeguard against Hastings-ratio bugs. Replaces the earlier simulated chain with a χ² test.
- Likelihood:
  - vectorised result equals a naive loop,
  - zero depth contributes 0,
  - excluded mutations are scored as wild type,
  - the attachment prior is included,
  - the true attachment wins on clean simulated data.
- `TreeToStructure`:
  - variant source is any `VariantData` (CAPP-seq data in the main case); output in T ∩ source, in the source's order; warning (not error) for tree variants the source lacks,
  - root at row 0,
  - genotypes are correct,
  - the result feeds `CappseqModel(...).binomial_objective` without error,
  - cache hits,
  - clone ids match `SingleCellModel.assign_cells_by_max_posterior` on the same tree.
- Search: on simulated data (5–6 mutations, ~200 cells, depth ~20, fixed seed), the MCMC recovers the true genotype matrix.

## Verification
1. `pixi run -e test test`, then `pixi run check` (lint, mypy, interrogate ≥ 80%). The `.pixi` env is linux-only, so run on Euler, or use `pixi exec` + `PYTHONPATH=src` on the Mac.
2. The real-data checkpoints above, at every step. The final end-to-end check is the smoke run on a real dataset (`workflow/results/<patient>/<sample>/<library>/`): `single_cell.h5ad` restricted to `bscite/mutation_order.txt`.
   - Start from `Tree.from_bscite_matrices(bscite/output.matrices, ...)`.
   - Check the score is finite and the speed is reasonable (target ≥ 1k iterations/s).
   - Compare the B-SCITE tree's score with that of random trees.
3. Run the best tree through `TreeToStructure` → existing `CappseqModel.fit(mode="dependent")` on `cappseq_data.h5ad`.
