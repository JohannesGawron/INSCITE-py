"""Turn B-SCITE's compressed clonal tree into INSCITE-native artifacts: a
`ClonalStructure` h5ad, and a cell -> clone assignment `SingleCellData.
set_cell_assignment` can consume directly.

Cell -> clone attachment is scored directly against each *compressed* clone's own
cumulative genotype, reusing B-SCITE's own per-mutation log-likelihood formula rather
than reimplementing an unrelated one -- but *not* by taking B-SCITE's own `-a`
attachment output as-is. That output scores every cell against the original,
uncompressed mutation-tree nodes; a cell's best-scoring node there can sit partway
through a chain that `compress_bscite_tree` then merges into a single, larger clone
(chains are merged by clustering their *bulk* VAFs, a signal a per-cell attachment
score never sees) -- naively mapping that node to its post-compression clone would
silently credit the cell with every mutation the clone's *other*, later member
mutations added, not just the ones its own single-cell data actually supports.
Scoring cells against each clone's cumulative mutation set directly avoids that
mismatch: attachment is computed at exactly the granularity of the tree actually
delivered.

The scoring formula (`compute_log_scores`/`score_cells_against_clones`) is B-SCITE's
own: for each mutation, `logScores[observed_call][implied_true_call]`, summed over all
mutations -- verified against `src/output.cpp::attachmentPoints` and
`src/scoreTree.cpp::getLogScores` (B-SCITE's own attachment-scoring source), using the
same `fd`/`ad` error rates `run_bscite` itself was invoked with. `implied_true_call`
here is 1 if the mutation is in a *clone's* cumulative genotype (this module's
generalization), rather than 1 if it's an ancestor of a single mutation-tree *node*
(B-SCITE's own, finer-grained generalization) -- everything else about the formula is
unchanged. A clone's cumulative genotype is the union of its own member mutations
(`compress_bscite_tree.py`'s `clonal_tree.mutations.tsv`) and every ancestor clone's
(the standard infinite-sites convention: a clone carries every mutation its lineage
acquired).

Since B-SCITE's clones don't correspond to any independently known copy-number state
(they're derived from the mutation tree alone, not from MONDRIAN/COMPASS), each
variant's allele counts in the resulting `ClonalStructure` assume diploidy throughout
(`total_alleles=2` everywhere) rather than a real, measured copy number --
`variant_alleles` is `1` if the clone's genotype carries the variant, else `0`, so a
present variant reads as a heterozygous VAF of 0.5 (one mutant copy out of two) and
an absent one as 0.0 -- not an attempt at quantitative copy number, just a fixed,
disclosed assumption in place of one.

The clonal tree's root (the clone with a completely empty cumulative genotype -- see
`cumulative_clone_mutations`) is always placed at row/position 0, regardless of its
own numeric B-SCITE clone id: INSCITE's fitting treats clone 0 as the fixed wild-type
reference (`relative_fitness` is defined relative to it -- see `growth.py`'s
`predict_clonal_fractions`), so that position must actually be unmutated for the
fitted fitnesses to mean what they're supposed to.

Needs `inscite_py` installed (unlike `preprocess_bscite.py`/`compress_bscite_tree.py`,
which avoid it to stay usable in the workflow's lightweight conda env) — this script
relies on `inscite_py.types.ClonalStructure.from_matrices` for the h5ad's construction
and validation, so it runs in the ambient `workflow` pixi env (no `conda:` on its
rule, matching `run_bscite`/`compress_bscite_tree`).
"""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# clone_id label written into both the h5ad's clone_ids and cell_assignment.tsv --
# prefixed so it's never confused with the original MONDRIAN/COMPASS `Clone_<node>`
# labels already present in single_cell.h5ad's own cell_assignment column.
_CLONE_LABEL = "bscite_clone_{}"

# B-SCITE's own `.SC` ternary calls (see preprocess_bscite.py's
# genotype_to_bscite_calls) -> the row index into compute_log_scores' lookup table.
_CALL_ROW = {0: 0, 1: 1, 3: 2}


def read_sc_matrix(path: str | Path, *, n_mutations: int) -> np.ndarray:
    """B-SCITE's own `.SC` format read back: whitespace-separated, no header, one row
    per mutation (`mutation_order`-aligned) and one column per cell
    (`cell_order`-aligned) -- exactly the file `run_bscite` itself was invoked on.

    Reshaped explicitly to `n_mutations` rows rather than trusting `loadtxt`'s own
    shape inference (e.g. via `atleast_2d`): `loadtxt` collapses a single-*row* file
    (one mutation) to 1-D just as readily as a single-*column* one (one cell), and
    `atleast_2d` always turns a 1-D array into one row -- silently transposing
    mutations and cells for a one-cell panel instead of restoring the one-mutation
    case it was meant to guard. Knowing the true row count from `mutation_order`
    (already loaded by the caller) sidesteps the ambiguity entirely.

    Raises:
        ValueError: if the file's value count isn't a multiple of `n_mutations`.
    """
    raw = np.loadtxt(path, dtype=int).reshape(-1)
    if raw.size % n_mutations != 0:
        raise ValueError(
            f"{path} has {raw.size} value(s), not a multiple of n_mutations={n_mutations}."
        )
    return raw.reshape(n_mutations, -1)


def compute_log_scores(fd: float, ad: float) -> dict[tuple[int, int], float]:
    """B-SCITE's own per-call log-likelihood table (`src/scoreTree.cpp::getLogScores`,
    verified against that source), restricted to the entries this pipeline can ever
    look up: an observed B-SCITE call (0 absent, 1 present, 3 no-call -- this
    pipeline's `.SC` files never contain `2`, B-SCITE's homozygous-mutation call,
    since `genotype_to_bscite_calls` collapses het/hom to a single "present") against
    whether a mutation is implied present (`1`) or absent (`0`) by a candidate clone's
    cumulative genotype. B-SCITE's homozygous-specific error rates (`ad2`/`cc`) are
    left at its own defaults (`0.0`), matching how `run_bscite` invokes it (no
    `-ad2`/`-cc` flags passed).
    """
    return {
        (0, 0): math.log(1 - fd),
        (1, 0): math.log(fd),
        (3, 0): 0.0,
        (0, 1): math.log(ad),
        (1, 1): math.log(1 - ad),
        (3, 1): 0.0,
    }


def score_cells_against_clones(
    *,
    sc_matrix: np.ndarray,
    clone_implied: dict[int, np.ndarray],
    log_scores: dict[tuple[int, int], float],
) -> dict[int, np.ndarray]:
    """Score every cell against every clone with B-SCITE's own per-mutation
    log-likelihood model (see module docstring and `compute_log_scores`), applied to
    each clone's cumulative genotype.

    Args:
        sc_matrix: (n_mutations, n_cells) B-SCITE calls, `mutation_order`-aligned rows
            (`read_sc_matrix`'s output).
        clone_implied: clone_id -> boolean array, shape (n_mutations,) -- whether that
            clone's cumulative genotype carries each mutation, `mutation_order`-aligned
            (same alignment `build_clonal_structure` uses for its `variant_alleles`
            layer, so a cell's assigned clone and its genotype are always consistent).

    Returns:
        clone_id -> per-cell total log-score, shape (n_cells,).

    Raises:
        ValueError: if `sc_matrix` contains a call outside `{0, 1, 3}`.
    """
    unexpected = set(np.unique(sc_matrix).tolist()) - set(_CALL_ROW)
    if unexpected:
        raise ValueError(
            f"sc_matrix contains B-SCITE call(s) outside the expected {{0, 1, 3}}: "
            f"{sorted(unexpected)}."
        )
    table = np.array(
        [
            [log_scores[(0, 0)], log_scores[(0, 1)]],
            [log_scores[(1, 0)], log_scores[(1, 1)]],
            [log_scores[(3, 0)], log_scores[(3, 1)]],
        ]
    )
    row_index = np.vectorize(_CALL_ROW.get)(sc_matrix)  # (n_mutations, n_cells)

    scores = {}
    for clone_id, implied in clone_implied.items():
        true_state = np.broadcast_to(implied.astype(int)[:, None], row_index.shape)
        scores[clone_id] = table[row_index, true_state].sum(axis=0)
    return scores


def assign_cells_to_clones(
    *, scores: dict[int, np.ndarray], cell_order: list[str]
) -> dict[str, int]:
    """Each cell's best-scoring clone (`score_cells_against_clones`'s output). An
    exact tie (vanishingly unlikely with real, continuous log-scores) breaks toward
    the lowest clone id, via `argmax`'s own first-occurrence behavior."""
    clone_ids = sorted(scores)
    score_matrix = np.stack([scores[clone_id] for clone_id in clone_ids])
    best = score_matrix.argmax(axis=0)
    return {cell_id: clone_ids[best[j]] for j, cell_id in enumerate(cell_order)}


def read_clonal_tree(
    mutations_path: str | Path, parents_path: str | Path
) -> tuple[dict[int, list[str]], dict[int, int], int]:
    """`compress_bscite_tree.py`'s `clonal_tree.mutations.tsv`/`clonal_tree.parents.tsv`,
    read back into `(clone_mutations, clone_parent, root_clone)` -- see
    `build_clonal_tree` there for what each holds. The root clone is identified as the
    one clone_id absent from `clone_parent` (root has no parent row), not by an empty
    mutation list, to stay correct even if some other clone also happens to end up
    with no member mutations.
    """
    # keep_default_na=False: an empty `mutations` field (the root clone's) must read
    # back as "", not NaN (a float) -- pandas' default NA-sniffing would otherwise
    # silently turn it into one.
    mutations_df = pd.read_csv(mutations_path, sep="\t", keep_default_na=False)
    clone_mutations = {
        int(row.clone_id): (row.mutations.split(";") if row.mutations else [])
        for row in mutations_df.itertuples()
    }

    parents_df = pd.read_csv(parents_path, sep="\t")
    clone_parent = {
        int(row.clone_id): int(row.parent_clone_id) for row in parents_df.itertuples()
    }

    root_candidates = [cid for cid in clone_mutations if cid not in clone_parent]
    if len(root_candidates) != 1:
        raise ValueError(
            f"Expected exactly one clone with no parent row in {parents_path}, "
            f"found {len(root_candidates)}: {root_candidates}."
        )
    return clone_mutations, clone_parent, root_candidates[0]


def cumulative_clone_mutations(
    clone_mutations: dict[int, list[str]], clone_parent: dict[int, int], root_clone: int
) -> dict[int, set[str]]:
    """Every clone's own mutations union its ancestors' -- the infinite-sites
    convention that a clone carries every mutation its lineage acquired, not just the
    ones assigned to its own clonal-tree node."""
    cache: dict[int, set[str]] = {}

    def resolve(clone_id: int) -> set[str]:
        if clone_id in cache:
            return cache[clone_id]
        own = set(clone_mutations[clone_id])
        if clone_id != root_clone and clone_id in clone_parent:
            own = own | resolve(clone_parent[clone_id])
        cache[clone_id] = own
        return own

    return {clone_id: resolve(clone_id) for clone_id in clone_mutations}


def build_clonal_structure(
    *,
    clone_mutations: dict[int, list[str]],
    clone_parent: dict[int, int],
    root_clone: int,
    mutation_order: list[str],
    cell_to_clone: dict[str, int],
    reference_genome: str,
):
    """Build an INSCITE `ClonalStructure` from the compressed clonal tree and a
    per-cell clone assignment -- see module docstring for the presence/absence
    genotype convention and `relative_proportions`' derivation.
    """
    # Deferred: this is the one function in this script that needs inscite_py itself
    # (see module docstring for why the rest doesn't).
    from inscite_py.types import ClonalStructure

    cumulative = cumulative_clone_mutations(clone_mutations, clone_parent, root_clone)
    clone_ids = sorted(clone_mutations)
    # INSCITE's fitting treats clone 0 (position 0, not any particular label) as the
    # fixed wild-type reference -- relative_fitness is defined relative to it (see
    # growth.py's predict_clonal_fractions). root_clone is always the one clone with
    # a completely empty cumulative genotype (cumulative_clone_mutations: every other
    # clone's own mutation list is non-empty by construction, so its cumulative
    # genotype can never be empty either), so move it to position 0 regardless of its
    # own numeric B-SCITE clone id.
    clone_ids.remove(root_clone)
    clone_ids.insert(0, root_clone)
    clone_labels = [_CLONE_LABEL.format(clone_id) for clone_id in clone_ids]

    n_cells_per_clone = Counter(cell_to_clone.values())
    total_cells = len(cell_to_clone)
    relative_proportions = [
        n_cells_per_clone.get(clone_id, 0) / total_cells for clone_id in clone_ids
    ]

    variant_alleles = np.array(
        [
            [1 if variant in cumulative[clone_id] else 0 for variant in mutation_order]
            for clone_id in clone_ids
        ]
    )
    # Assumed diploid throughout (2 allele copies per variant, everywhere) -- not a
    # real, measured copy number (see module docstring), just what makes a present
    # variant read as a heterozygous VAF of 0.5 rather than a homozygous 1.0.
    total_alleles = np.full_like(variant_alleles, 2)

    def with_obs_columns(matrix: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(matrix, columns=mutation_order)
        df.insert(0, "relative_proportions", relative_proportions)
        df.insert(0, "clone_ids", clone_labels)
        return df

    return ClonalStructure.from_matrices(
        total_alleles=with_obs_columns(total_alleles),
        variant_alleles=with_obs_columns(variant_alleles),
        reference_genome=reference_genome,
    )


def write_cell_assignment(
    cell_to_clone: dict[str, int], output_path: str | Path
) -> None:
    """Write `cell_id`/`clone_id` TSV (clone_id formatted exactly as `ClonalStructure`'s
    clone_ids), loadable via `pandas.read_csv(...).set_index("cell_id")["clone_id"]`
    and passed straight to `SingleCellData.set_cell_assignment`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "cell_id": list(cell_to_clone),
            "clone_id": [_CLONE_LABEL.format(cid) for cid in cell_to_clone.values()],
        }
    ).to_csv(output_path, sep="\t", index=False)


def build_clonal_structure_and_attachment(
    *,
    sc_path: str | Path,
    mutation_order_path: str | Path,
    cell_order_path: str | Path,
    clonal_tree_mutations_path: str | Path,
    clonal_tree_parents_path: str | Path,
    fd: float,
    ad: float,
    reference_genome: str,
    clonal_structure_output_path: str | Path,
    cell_assignment_output_path: str | Path,
) -> None:
    """Read the final `.SC` matrix and the compressed clonal tree, score every cell
    against every clone, and write the `ClonalStructure` h5ad and
    `cell_assignment.tsv`.

    Raises:
        ValueError: if any mutation_order entry isn't a member of some clonal-tree
            clone -- every original mutation must end up assigned to exactly one
            clone by `compress_bscite_tree`.
    """
    mutation_order = Path(mutation_order_path).read_text().splitlines()
    cell_order = Path(cell_order_path).read_text().splitlines()
    sc_matrix = read_sc_matrix(sc_path, n_mutations=len(mutation_order))

    clone_mutations, clone_parent, root_clone = read_clonal_tree(
        clonal_tree_mutations_path, clonal_tree_parents_path
    )
    all_own_mutations = {m for muts in clone_mutations.values() for m in muts}
    missing = set(mutation_order) - all_own_mutations
    if missing:
        raise ValueError(
            f"{len(missing)} mutation(s) in {mutation_order_path} aren't a member of "
            f"any clone in {clonal_tree_mutations_path}: {sorted(missing)[:5]}"
        )

    cumulative = cumulative_clone_mutations(clone_mutations, clone_parent, root_clone)
    # np.isin over the whole mutation_order list, once per clone -- cheap at this
    # pipeline's scale (hundreds of mutations/clones), so not worth a cleverer
    # per-mutation-index construction.
    clone_implied = {
        clone_id: np.isin(mutation_order, list(mutations))
        for clone_id, mutations in cumulative.items()
    }

    log_scores = compute_log_scores(fd, ad)
    scores = score_cells_against_clones(
        sc_matrix=sc_matrix, clone_implied=clone_implied, log_scores=log_scores
    )
    cell_to_clone = assign_cells_to_clones(scores=scores, cell_order=cell_order)

    clonal_structure = build_clonal_structure(
        clone_mutations=clone_mutations,
        clone_parent=clone_parent,
        root_clone=root_clone,
        mutation_order=mutation_order,
        cell_to_clone=cell_to_clone,
        reference_genome=reference_genome,
    )
    clonal_structure_output_path = Path(clonal_structure_output_path)
    clonal_structure_output_path.parent.mkdir(parents=True, exist_ok=True)
    clonal_structure.data.write_h5ad(clonal_structure_output_path)

    write_cell_assignment(cell_to_clone, cell_assignment_output_path)


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    build_clonal_structure_and_attachment(
        sc_path=smk.input.sc_file,
        mutation_order_path=smk.input.mutation_order,
        cell_order_path=smk.input.cell_order,
        clonal_tree_mutations_path=smk.input.clonal_tree_mutations,
        clonal_tree_parents_path=smk.input.clonal_tree_parents,
        fd=smk.params.fd,
        ad=smk.params.ad,
        reference_genome=smk.params.reference_genome,
        clonal_structure_output_path=smk.output.clonal_structure,
        cell_assignment_output_path=smk.output.cell_assignment,
    )
