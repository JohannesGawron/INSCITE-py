"""Compress a B-SCITE mutation tree into a clonal tree, per B-SCITE's own README
(github.com/smalikic/B-SCITE, "Compression of mutation trees into clonal trees"):

    Clustering is performed along the chains formed by nodes x that lie between nodes
    A and B such that each of A and B is different and is either root node or has at
    least two descendants (i.e. is node where branching occurs).

A branch-point mutation (or the root) is never merged with anything — it's always its
own clone. Only a maximal run of mutations strictly between two such points is a
candidate to merge: B-SCITE's own `VAFclusterEMpackage` (a Gaussian-mixture EM over
each mutation's bulk VAF, via `cluster_vafs.R` — installed into a pipeline-local R
library exactly as B-SCITE's own README prescribes, since `bestAICsearch`'s
`VAFclusterEM::VAFclusterEM(...)` namespace-qualified call needs the package actually
installed, not just its `.R` files sourced) decides, from the data, which of a chain's
mutations actually belong to the same clone; consecutive mutations assigned the same
cluster collapse into one clonal-tree node.

Chains are independent of each other, so they're clustered concurrently (bounded by
`threads`, one `Rscript` subprocess per chain at a time) — on real, noisy bulk data
`bestAICsearch` can be slow per chain (it tries every k up to the chain's length until
the AIC stops improving, each with 40 EM restarts), so a tree with many multi-mutation
chains benefits from real parallelism, not just from being handed more CPUs it can't
use. `ensure_vafclusterem_installed` must run once, synchronously, before that: the R
package installs lazily into a shared library directory, and installing it from
several concurrent processes at once would race.

Inputs: B-SCITE's own `output.matrices` (for the best-scoring tree's parent vector —
see B-SCITE's README for the exact format), `mutation_order.txt` (row index -> variant
id), and `input.bulk` (per-mutation, per-bulk-sample read counts — the same file
bscite.exe itself was run on, so it's guaranteed variant-order-aligned).

Kept free of `inscite_py` imports so it runs in the workflow's lightweight conda env;
`tests/test_workflow.py` checks its output.
"""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def parse_bscite_matrices(path: str | Path) -> list[int]:
    """The best-scoring tree's parent vector from B-SCITE's `.matrices` output
    (`PARENT_VECTOR_OPTIMAL_COMBINED_SCORE` line): `parent_vector[i]` is the parent
    node of mutation `i` (0-indexed, matching `mutation_order.txt`'s row order); the
    root is node `len(parent_vector)` (`NUM_MUTATIONS`).

    Raises:
        ValueError: if the file has no `NUM_MUTATIONS`/`PARENT_VECTOR_OPTIMAL_COMBINED_SCORE`
            line, or the parent vector's length doesn't match `NUM_MUTATIONS`.
    """
    lines = Path(path).read_text().splitlines()
    if not lines or not lines[0].startswith("NUM_MUTATIONS"):
        raise ValueError(f"{path} doesn't start with a NUM_MUTATIONS line.")
    n = int(lines[0].split("\t")[1])

    for line in lines:
        if line.startswith("PARENT_VECTOR_OPTIMAL_COMBINED_SCORE"):
            parent_vector = [int(v) for v in line.split("\t")[1].split()]
            if len(parent_vector) != n:
                raise ValueError(
                    f"{path}: NUM_MUTATIONS is {n} but the parent vector has "
                    f"{len(parent_vector)} entries."
                )
            return parent_vector
    raise ValueError(f"{path} has no PARENT_VECTOR_OPTIMAL_COMBINED_SCORE line.")


def find_chains(parent_vector: list[int]) -> list[list[int]]:
    """The maximal unbranched interior runs of a B-SCITE tree (see module docstring):
    mutations lying strictly between two branch points (the root, or a node with >=2
    children) — a chain never includes its two enclosing branch points, only the
    interior nodes actually eligible to merge into the same clone.

    Args:
        parent_vector: `parse_bscite_matrices`'s output; root is `len(parent_vector)`.

    Returns:
        One list of mutation indices per chain, in tree order (parent before child).
        A branch point immediately followed by another branch point contributes no
        chain at all.
    """
    n = len(parent_vector)
    root = n
    children: dict[int, list[int]] = {}
    for mutation, parent in enumerate(parent_vector):
        children.setdefault(parent, []).append(mutation)

    def is_boundary(node: int) -> bool:
        return node == root or len(children.get(node, [])) >= 2

    chains = []
    for boundary in range(n + 1):
        if not is_boundary(boundary):
            continue
        for child in children.get(boundary, []):
            if is_boundary(child):
                continue  # child is itself a boundary; visited in its own right above
            chain = []
            node = child
            while True:
                chain.append(node)
                kids = children.get(node, [])
                if len(kids) != 1 or is_boundary(kids[0]):
                    break
                node = kids[0]
            chains.append(chain)
    return chains


def read_bulk_table(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """`preprocess_bscite.py`'s own `input.bulk` file, read back into per-mutation,
    per-bulk-sample `MutantCount`/`ReferenceCount` matrices (rows in the file's own,
    `mutation_order`-aligned order)."""
    table = pd.read_csv(path, sep="\t")
    mutant = np.array([[int(v) for v in s.split(";")] for s in table["MutantCount"]])
    reference = np.array(
        [[int(v) for v in s.split(";")] for s in table["ReferenceCount"]]
    )
    return list(table["ID"]), mutant, reference


def ensure_vafclusterem_installed(
    *,
    install_script: str | Path,
    vafclusterem_pkg_dir: str | Path,
    r_lib_dir: str | Path,
) -> None:
    """Install VAFclusterEMpackage into `r_lib_dir` (a no-op if already there). Call
    this once, synchronously, before any parallel `cluster_chain` calls — see module
    docstring for why running it concurrently from multiple processes isn't safe.
    """
    subprocess.run(
        ["Rscript", str(install_script), str(vafclusterem_pkg_dir), str(r_lib_dir)],
        check=True,
    )


def cluster_chain(
    *,
    chain_mutation_ids: list[str],
    mutant: np.ndarray,
    reference: np.ndarray,
    cluster_vafs_script: str | Path,
    vafclusterem_pkg_dir: str | Path,
    r_lib_dir: str | Path,
    scratch_dir: str | Path,
) -> list[int]:
    """Run VAFclusterEMpackage's EM clustering (via `cluster_vafs.R`) on one chain's
    mutations. A chain of a single mutation is trivially its own cluster — clustering
    needs at least 2 mutations (`bestAICsearch` itself requires `maxK >= 2`), so this
    skips calling R for it.

    Args:
        chain_mutation_ids: The chain's mutation ids, in tree order.
        mutant: `MutantCount`, one row per `chain_mutation_ids` entry (same order),
            one column per bulk sample.
        reference: `ReferenceCount`, same shape.

    Returns:
        One cluster id per `chain_mutation_ids` entry, same order (arbitrary ids —
        only equality between entries is meaningful).
    """
    if len(chain_mutation_ids) < 2:
        return [1] * len(chain_mutation_ids)

    depth = mutant + reference
    vaf = np.where(depth > 0, mutant / np.maximum(depth, 1), 0.0)
    # Nudge away from exactly 0/1, same fix and reason as
    # CappseqModel._neg_log_likelihood's (src/inscite_py/model.py): a cluster's
    # weighted-mean VAF landing on exactly 0 or 1 makes VAFclusterEMcore's
    # sdfromcoverage(freq, coverage) = sqrt(freq*(1-freq)/coverage) exactly 0,
    # dividing by that zero and crashing the EM with "missing value where
    # TRUE/FALSE needed" -- a real, observed failure on real bulk data, not a
    # theoretical one.
    eps = 1e-7
    vaf = vaf * (1 - 2 * eps) + eps
    # cluster_vafs.R divides by 2 -- feed it 2xVAF (a naive diploid-heterozygous
    # clonal-fraction proxy; see its own comment for why).
    clonal_fraction = np.clip(2 * vaf, 0, 2)

    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    input_path = scratch_dir / "input.tsv"
    output_path = scratch_dir / "output.tsv"
    pd.DataFrame(clonal_fraction.T, columns=chain_mutation_ids).to_csv(
        input_path, sep="\t", index=False
    )

    coverage = float(depth.mean())
    subprocess.run(
        [
            "Rscript",
            str(cluster_vafs_script),
            str(vafclusterem_pkg_dir),
            str(r_lib_dir),
            str(input_path),
            str(output_path),
            str(len(chain_mutation_ids)),
            str(coverage),
        ],
        check=True,
    )
    result = pd.read_csv(output_path, sep="\t")
    return [int(result[mutation_id].iloc[0]) for mutation_id in chain_mutation_ids]


def build_clonal_tree(
    *,
    parent_vector: list[int],
    mutation_order: list[str],
    bulk_mutation_ids: list[str],
    mutant: np.ndarray,
    reference: np.ndarray,
    cluster_vafs_script: str | Path,
    vafclusterem_pkg_dir: str | Path,
    r_lib_dir: str | Path,
    scratch_dir: str | Path,
    threads: int = 1,
) -> tuple[dict[int, list[str]], dict[int, int], int]:
    """Build the clonal tree: every branch-point mutation is its own clone (see
    `find_chains`); every chain's mutations are grouped into one or more clones by
    `cluster_chain`, merging maximal contiguous (tree-order) runs assigned the same
    cluster id; the root is its own clone with no member mutations.

    Chains are clustered concurrently, up to `threads` at a time (via
    `ensure_vafclusterem_installed`'s caller having already installed the R package —
    running `cluster_chain` before that finishes is a race, not just a slowdown).
    Clone ids are still assigned in a fixed, reproducible order (boundary nodes, then
    chains in `find_chains`' order) regardless of which chain's R subprocess finishes
    first.

    Args:
        bulk_mutation_ids: `read_bulk_table`'s own row order — must match
            `mutation_order` exactly (both come from the same, already-aligned final
            pipeline stage).

    Returns:
        `(clone_mutations, clone_parent, root_clone)`: `clone_mutations[clone_id]` is
        that clone's member mutation ids, in tree order (`[]` for `root_clone`);
        `clone_parent[clone_id]` is its parent clone id (`root_clone` has no entry).

    Raises:
        ValueError: if `bulk_mutation_ids` doesn't match `mutation_order`.
    """
    if bulk_mutation_ids != mutation_order:
        raise ValueError(
            "The bulk file's mutation order doesn't match mutation_order.txt's."
        )

    n = len(parent_vector)
    root = n
    children: dict[int, list[int]] = {}
    for mutation, parent in enumerate(parent_vector):
        children.setdefault(parent, []).append(mutation)

    def is_boundary(node: int) -> bool:
        return node == root or len(children.get(node, [])) >= 2

    node_to_clone: dict[int, int] = {}
    clone_mutations: dict[int, list[str]] = {}
    clone_first_node: dict[int, int] = {}
    next_clone_id = 0

    def new_clone(nodes: list[int]) -> int:
        nonlocal next_clone_id
        clone_id = next_clone_id
        next_clone_id += 1
        clone_mutations[clone_id] = [mutation_order[node] for node in nodes]
        for node in nodes:
            node_to_clone[node] = clone_id
        if nodes:
            clone_first_node[clone_id] = nodes[0]
        return clone_id

    root_clone = new_clone([])
    node_to_clone[root] = root_clone

    for boundary in range(n):
        if is_boundary(boundary):
            new_clone([boundary])

    chains = find_chains(parent_vector)

    def run_chain(item: tuple[int, list[int]]) -> list[int]:
        chain_index, chain = item
        chain_ids = [mutation_order[node] for node in chain]
        rows = [bulk_mutation_ids.index(mutation_id) for mutation_id in chain_ids]
        return cluster_chain(
            chain_mutation_ids=chain_ids,
            mutant=mutant[rows],
            reference=reference[rows],
            cluster_vafs_script=cluster_vafs_script,
            vafclusterem_pkg_dir=vafclusterem_pkg_dir,
            r_lib_dir=r_lib_dir,
            scratch_dir=Path(scratch_dir) / f"chain_{chain_index}",
        )

    # ThreadPoolExecutor, not a process pool: each cluster_chain call just launches
    # and waits on an Rscript subprocess, so the threads spend their time blocked on
    # I/O, not competing for the GIL. map() returns results in input order regardless
    # of completion order, keeping clone-id assignment below deterministic.
    with ThreadPoolExecutor(max_workers=max(threads, 1)) as executor:
        for chain, clusters in zip(
            chains, executor.map(run_chain, enumerate(chains)), strict=True
        ):
            run_start = 0
            for i in range(1, len(chain) + 1):
                if i == len(chain) or clusters[i] != clusters[run_start]:
                    new_clone(chain[run_start:i])
                    run_start = i

    clone_parent = {
        clone_id: node_to_clone[parent_vector[first_node]]
        for clone_id, first_node in clone_first_node.items()
    }
    return clone_mutations, clone_parent, root_clone


def write_clonal_tree_files(
    *,
    clone_mutations: dict[int, list[str]],
    clone_parent: dict[int, int],
    root_clone: int,
    mutations_output_path: str | Path,
    parents_output_path: str | Path,
    gv_output_path: str | Path,
) -> None:
    """Write the clonal tree as two TSVs (`clone_id`/`mutations`,
    `clone_id`/`parent_clone_id` — `root_clone` has no row in the latter) and a
    Graphviz `.gv` file, matching B-SCITE's own tree output convention.
    """
    mutations_output_path = Path(mutations_output_path)
    mutations_output_path.parent.mkdir(parents=True, exist_ok=True)
    with mutations_output_path.open("w") as f:
        f.write("clone_id\tmutations\n")
        for clone_id in sorted(clone_mutations):
            f.write(f"{clone_id}\t{';'.join(clone_mutations[clone_id])}\n")

    parents_output_path = Path(parents_output_path)
    parents_output_path.parent.mkdir(parents=True, exist_ok=True)
    with parents_output_path.open("w") as f:
        f.write("clone_id\tparent_clone_id\n")
        for clone_id in sorted(clone_parent):
            f.write(f"{clone_id}\t{clone_parent[clone_id]}\n")

    gv_output_path = Path(gv_output_path)
    gv_output_path.parent.mkdir(parents=True, exist_ok=True)
    with gv_output_path.open("w") as f:
        f.write("digraph clonalTree {\n")
        for clone_id in sorted(clone_mutations):
            label = (
                "root"
                if clone_id == root_clone
                else f"clone {clone_id}\\n{len(clone_mutations[clone_id])} mutation(s)"
            )
            f.write(f'    {clone_id} [label="{label}"];\n')
        for clone_id in sorted(clone_parent):
            f.write(f"    {clone_parent[clone_id]} -> {clone_id};\n")
        f.write("}\n")


def compress_tree(
    *,
    matrices_path: str | Path,
    mutation_order_path: str | Path,
    bulk_path: str | Path,
    cluster_vafs_script: str | Path,
    install_script: str | Path,
    vafclusterem_pkg_dir: str | Path,
    r_lib_dir: str | Path,
    mutations_output_path: str | Path,
    parents_output_path: str | Path,
    gv_output_path: str | Path,
    scratch_dir: str | Path,
    threads: int = 1,
) -> None:
    """Read B-SCITE's tree/bulk output and write the compressed clonal tree files."""
    parent_vector = parse_bscite_matrices(matrices_path)
    mutation_order = Path(mutation_order_path).read_text().splitlines()
    if len(mutation_order) != len(parent_vector):
        raise ValueError(
            f"{mutation_order_path} has {len(mutation_order)} mutation(s) but "
            f"{matrices_path}'s parent vector has {len(parent_vector)}."
        )
    bulk_mutation_ids, mutant, reference = read_bulk_table(bulk_path)

    ensure_vafclusterem_installed(
        install_script=install_script,
        vafclusterem_pkg_dir=vafclusterem_pkg_dir,
        r_lib_dir=r_lib_dir,
    )
    clone_mutations, clone_parent, root_clone = build_clonal_tree(
        parent_vector=parent_vector,
        mutation_order=mutation_order,
        bulk_mutation_ids=bulk_mutation_ids,
        mutant=mutant,
        reference=reference,
        cluster_vafs_script=cluster_vafs_script,
        vafclusterem_pkg_dir=vafclusterem_pkg_dir,
        r_lib_dir=r_lib_dir,
        scratch_dir=scratch_dir,
        threads=threads,
    )
    write_clonal_tree_files(
        clone_mutations=clone_mutations,
        clone_parent=clone_parent,
        root_clone=root_clone,
        mutations_output_path=mutations_output_path,
        parents_output_path=parents_output_path,
        gv_output_path=gv_output_path,
    )


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    bscite_dir = Path(smk.params.bscite_executable).parents[1]
    output_dir = Path(smk.output.mutations).parent
    compress_tree(
        matrices_path=smk.input.matrices,
        mutation_order_path=smk.input.mutation_order,
        bulk_path=smk.input.bulk_file,
        cluster_vafs_script=Path(__file__).parent / "cluster_vafs.R",
        install_script=Path(__file__).parent / "install_vafclusterem.R",
        vafclusterem_pkg_dir=bscite_dir / "VAFclusterEMpackage" / "VAFclusterEM",
        r_lib_dir=output_dir / "r_libs",
        mutations_output_path=smk.output.mutations,
        parents_output_path=smk.output.parents,
        gv_output_path=smk.output.gv,
        scratch_dir=output_dir / "clonal_tree_scratch",
        threads=smk.threads,
    )
