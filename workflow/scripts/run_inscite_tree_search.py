"""Infer the clonal tree from single-cell and CAPP-seq data with INSCITE's tree search,
then fit the clonal dynamics, with tumour purity, on the best tree found.

Three steps, one Snakemake rule each (plus rendering), all under
`inscite_tree/<run_id>/`; rule `inscite_run_info` first records the run
(`write_run_info`: start time, commit, uncommitted changes, config):

1. `search` (rule `inscite_tree_search`, one job per chain): reconcile the variants of
   `single_cell.h5ad` and `cappseq_data.h5ad` (`prepare_data`), start from a random
   tree with `start_subclones` subclones, and run `SingleCellModel.search_tree` with
   the independent CAPP-seq score for `n_iterations`. Writes the chain's best tree,
   its score trace and a summary.
2. `fit_best` (rule `inscite_fit_best_tree`, after all chains): take the tree of the
   chain with the highest log posterior and fit `CappseqModel.fit(mode="dependent",
   tree=..., purity_hyperparameters=...)` on it. Writes the fitted `ClonalEvolution`
   as JSON, a fish plot projected `prediction_horizon` time units (months) past the
   last time point, and a summary.
3. `tree_graph` (rule `inscite_tree_graph`): the fitted tree as a Graphviz `.gv`
   file (clones with variant counts, first appearance and fitness), rendered to PNG
   by rule `render_inscite_tree`.

Variants: the union of both data sets' variants (`reconcile_variants`), minus those
that can't be dated: not in the single-cell data and never supported by a CAPP-seq
read. The real single-cell data hold only variants present at time 0, so coverage
there dates a variant to 0.

Needs `inscite_py` installed; runs in the ambient `workflow` pixi env.
"""

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import datetime

    from inscite_py.tree import Tree
    from inscite_py.types import CappseqData, ClonalEvolution, SingleCellData

logger = logging.getLogger(__name__)


def prepare_data(
    single_cell_data: "SingleCellData", capp_data: "CappseqData"
) -> tuple["SingleCellData", "CappseqData", tuple[str, ...], list[str]]:
    """Both data sets over one variant set: the union of their variants, minus the
    variants that can't be dated.

    The single cells are the sample at time 0. If the CAPP-seq data have no sample
    at 0, an empty (zero-depth) time point is added there, so the models still
    evaluate time 0 (dating, start of the growth model) without CAPP-seq data.

    Returns:
        `(single_cell_data, capp_data, variant_names, dropped)`: both data sets over
        `variant_names` in the same order, and the dropped (undatable) variants.

    Raises:
        ValueError: if no variant can be dated, or a CAPP-seq sample lies before 0
            (before the single cells).
    """
    from inscite_py.tree_structure import variant_first_appearance
    from inscite_py.types import _OBS_PSEUDOTIME_COL, _restricted, reconcile_variants

    times = capp_data.data.obs[_OBS_PSEUDOTIME_COL].to_numpy(dtype=float)
    if np.any(times < 0):
        raise ValueError(
            f"CAPP-seq time points {sorted(times[times < 0].tolist())} lie before the "
            "single-cell sample (time 0); the single cells must be the first sample."
        )
    if not np.any(times == 0):
        logger.warning(
            "No CAPP-seq sample at time 0 (the single-cell sample): adding an empty "
            "time point there; the initial tumour composition is then fixed from the "
            "single cells."
        )
        capp_data = capp_data.with_empty_time_point(0.0)
    capp, sc = reconcile_variants(capp_data, single_cell_data)
    names = tuple(capp.variant_names)
    dates = variant_first_appearance(capp, sc, names)
    keep = ~np.isnan(dates)
    dropped = [name for name, k in zip(names, keep, strict=True) if not k]
    kept = [name for name, k in zip(names, keep, strict=True) if k]
    if not kept:
        raise ValueError("No variant can be dated; nothing to build a tree from.")
    if dropped:
        logger.warning(
            "Dropping %d variant(s) that can't be dated (not in the single-cell data, "
            "never supported by a CAPP-seq read): %s",
            len(dropped),
            dropped,
        )
        capp, sc = _restricted(capp, kept), _restricted(sc, kept)
    return sc, capp, tuple(kept), dropped


def tree_to_json(tree: "Tree") -> dict[str, Any]:
    """`tree` as plain JSON values."""
    return {
        "parent": [int(p) for p in tree.parent],
        "mutation_node": [int(m) for m in tree.mutation_node],
        "variant_names": list(tree.variant_names),
    }


def tree_from_json(data: dict[str, Any]) -> "Tree":
    """The `Tree` `tree_to_json` wrote (fully validated)."""
    from inscite_py.tree import Tree

    return Tree(
        parent=np.asarray(data["parent"], dtype=int),
        mutation_node=np.asarray(data["mutation_node"], dtype=int),
        variant_names=tuple(data["variant_names"]),
    )


def evolution_to_json(evolution: "ClonalEvolution") -> dict[str, Any]:
    """The fitted fields of `evolution` as plain JSON values (None if unset; NaN
    entries, e.g. founders' `appearance_fraction`, as null)."""

    def values(array) -> list[float | None] | None:
        if array is None:
            return None
        return [None if np.isnan(v) else float(v) for v in np.asarray(array, float)]

    hyperparameters = evolution.purity_hyperparameters
    return {
        "relative_fitness": values(evolution.relative_fitness),
        "initial_condition": values(evolution.initial_condition),
        "clone_first_appearance": values(evolution.clone_first_appearance),
        "appearance_fraction": values(evolution.appearance_fraction),
        "pseudotime_points": values(evolution.pseudotime_points),
        "purity": values(evolution.purity),
        "purity_hyperparameters": None
        if hyperparameters is None
        else {
            "length_scale": hyperparameters.length_scale,
            "amplitude": hyperparameters.amplitude,
            "mean_purity": hyperparameters.mean_purity,
        },
    }


def attachment_proportions(
    single_cell_data: "SingleCellData",
    capp_data: "CappseqData",
    tree: "Tree",
    *,
    error_rate: float,
    concentration: float,
    dropout_rate: float,
    background_rate: float,
    pseudo_count: float = 0.5,
) -> np.ndarray:
    """Clone proportions in the single-cell sample: each clone's posterior-mean
    number of attached cells, under the attachment prior the tree search uses (only
    clones present at time 0), plus `pseudo_count` cells for every clone present at
    0, normalised. Clones not present at 0 get 0; a present clone without cells
    keeps a small proportion, so the growth model can still grow it.

    Args:
        single_cell_data, capp_data: As returned by `prepare_data`.
        tree: A tree over `prepare_data`'s variant names.

    Returns:
        (n_nodes,) proportions summing to 1; entry 0 is the root (healthy cells).
    """
    from inscite_py.model import SingleCellModel
    from inscite_py.sc_likelihood import ReadCountLikelihood
    from inscite_py.tree_structure import (
        clone_first_appearance,
        variant_first_appearance,
    )

    names = tree.variant_names
    likelihood = ReadCountLikelihood(
        single_cell_data,
        variant_names=names,
        error_rate=error_rate,
        concentration=concentration,
        dropout_rate=dropout_rate,
        background_rate=background_rate,
    )
    masked = SingleCellModel(
        single_cell_data, likelihood
    )._present_at_time_zero_likelihood(capp_data, names)
    present = (
        clone_first_appearance(
            tree, variant_first_appearance(capp_data, single_cell_data, names)
        )
        == 0
    )
    counts = masked.attachment_posterior(tree).sum(axis=0) + pseudo_count * present
    return counts / counts.sum()


def _load(single_cell_path, cappseq_data_path):
    """Both h5ads, prepared by `prepare_data`."""
    from inscite_py.types import CappseqData, SingleCellData

    return prepare_data(
        SingleCellData.from_h5ad(single_cell_path),
        CappseqData.from_h5ad(cappseq_data_path),
    )


def search(
    *,
    single_cell_path: str | Path,
    cappseq_data_path: str | Path,
    n_iterations: int,
    max_subclones: int,
    start_subclones: int,
    seed: int,
    error_rate: float,
    concentration: float,
    dropout_rate: float,
    background_rate: float,
    tree_path: str | Path,
    trace_path: str | Path,
    summary_path: str | Path,
) -> None:
    """One chain of the tree search; see the module docstring.

    Raises:
        ValueError: if `start_subclones` exceeds `max_subclones` or the number of
            variants.
    """
    from inscite_py.model import SingleCellModel
    from inscite_py.sc_likelihood import ReadCountLikelihood
    from inscite_py.tree import Tree

    if not 1 <= start_subclones <= max_subclones:
        raise ValueError(
            f"start_subclones must be between 1 and max_subclones ({max_subclones}), "
            f"got {start_subclones}."
        )
    sc, capp, names, dropped = _load(single_cell_path, cappseq_data_path)
    if start_subclones > len(names):
        raise ValueError(
            f"start_subclones ({start_subclones}) exceeds the number of variants "
            f"({len(names)})."
        )
    likelihood = ReadCountLikelihood(
        sc,
        variant_names=names,
        error_rate=error_rate,
        concentration=concentration,
        dropout_rate=dropout_rate,
        background_rate=background_rate,
    )
    model = SingleCellModel(sc, likelihood)
    rng = np.random.default_rng(seed)
    start = Tree.random(names, rng=rng, n_nodes=start_subclones + 1)

    t0 = time.perf_counter()
    result = model.search_tree(
        start,
        n_iterations=n_iterations,
        rng=rng,
        capp_data=capp,
        cappseq_score="independent",
        max_subclones=max_subclones,
        # Keep about 1,000 trace points, whatever the chain length.
        thin=max(1, n_iterations // 1000),
    )
    seconds = time.perf_counter() - t0

    Path(tree_path).write_text(json.dumps(tree_to_json(result.best_tree), indent=1))
    np.savetxt(trace_path, np.asarray(result.trace, dtype=float))
    summary = {
        "seed": seed,
        "n_iterations": n_iterations,
        "max_subclones": max_subclones,
        "start_subclones": start_subclones,
        "site_parameters": {
            "error_rate": error_rate,
            "concentration": concentration,
            "dropout_rate": dropout_rate,
            "background_rate": background_rate,
        },
        "n_variants": len(names),
        "dropped_variants": dropped,
        "best_log_posterior": float(result.best_log_posterior),
        "final_log_posterior": float(result.final_log_posterior),
        "best_tree_n_nodes": int(result.best_tree.n_nodes),
        "proposed": dict(result.proposed),
        "accepted": dict(result.accepted),
        "seconds": seconds,
    }
    Path(summary_path).write_text(json.dumps(summary, indent=1))


def fit_best(
    *,
    single_cell_path: str | Path,
    cappseq_data_path: str | Path,
    tree_paths: list,
    chain_summary_paths: list,
    length_scale: float,
    amplitude: float,
    mean_purity: float,
    error_rate: float,
    concentration: float,
    dropout_rate: float,
    background_rate: float,
    n_restarts: int,
    random_seed: int,
    prediction_horizon: float,
    evolution_path: str | Path,
    fish_plot_path: str | Path,
    summary_path: str | Path,
) -> None:
    """The dependent fit with purity on the best chain's tree; see the module
    docstring. Ties between chains go to the lowest chain index.

    Without a CAPP-seq sample at time 0 (`prepare_data` then added an empty one),
    the initial tumour composition is fixed from the single cells
    (`attachment_proportions`; `fix_initial_timepoint`); the purity at 0 is still
    fitted. With a sample at 0 the initial composition is free.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    from inscite_py.model import CappseqModel
    from inscite_py.tree_structure import TreeToStructure
    from inscite_py.types import (
        _LAYER_TOTAL_ALLELES,
        _OBS_PSEUDOTIME_COL,
        ClonalStructure,
        PurityHyperparameters,
    )

    if len(tree_paths) != len(chain_summary_paths) or not tree_paths:
        raise ValueError(
            "tree_paths and chain_summary_paths must be non-empty and of equal length."
        )
    scores = [
        float(json.loads(Path(p).read_text())["best_log_posterior"])
        for p in chain_summary_paths
    ]
    best = int(np.argmax(scores))
    tree = tree_from_json(json.loads(Path(tree_paths[best]).read_text()))

    sc, capp, names, _ = _load(single_cell_path, cappseq_data_path)
    if tree.variant_names != names:
        raise ValueError(
            "The best tree's variants differ from the prepared data's variants."
        )
    hyperparameters = PurityHyperparameters(
        length_scale=length_scale, amplitude=amplitude, mean_purity=mean_purity
    )
    structure = TreeToStructure(capp)(tree)
    times = capp.data.obs[_OBS_PSEUDOTIME_COL].to_numpy(dtype=float)
    depth_at_0 = np.asarray(capp.data.layers[_LAYER_TOTAL_ALLELES])[times == 0]
    fix_initial = bool(depth_at_0.sum() == 0)
    if fix_initial:
        adata = structure.data.copy()
        adata.obs["relative_proportions"] = attachment_proportions(
            sc,
            capp,
            tree,
            error_rate=error_rate,
            concentration=concentration,
            dropout_rate=dropout_rate,
            background_rate=background_rate,
        )
        structure = ClonalStructure(adata)
    model = CappseqModel(capp, structure, single_cell_data=sc)
    evolution, result = model.fit(
        mode="dependent",
        tree=tree,
        purity_hyperparameters=hyperparameters,
        fix_initial_timepoint=fix_initial,
        n_restarts=n_restarts,
        random_seed=random_seed,
    )

    Path(evolution_path).write_text(json.dumps(evolution_to_json(evolution), indent=1))
    last = float(np.max(np.asarray(evolution.pseudotime_points)))
    evolution.plot_fish(
        path=fish_plot_path,
        end_time=last + prediction_horizon,
        most_recent_time_point=last,
        title="INSCITE: clonal evolution on the best tree",
    )
    plt.close("all")
    summary = {
        "best_chain": best,
        "chain_best_log_posteriors": scores,
        "tree": tree_to_json(tree),
        "initial_condition_fixed": fix_initial,
        "objective": float(result.fun),
        "success": bool(result.success),
        "message": str(result.message),
    }
    Path(summary_path).write_text(json.dumps(summary, indent=1))


def tree_graph(
    *,
    fit_summary_path: str | Path,
    evolution_path: str | Path,
    gv_path: str | Path,
) -> None:
    """Write the fitted tree as a Graphviz digraph: one node per clone, labelled with
    its number of variants (its own, not inherited), first appearance and relative
    fitness; one edge per parent -> child. Clone 0 is healthy tissue. The fitness
    reference (fitness 1) is the clone the fit uses: the lowest-numbered tumour
    clone present at the first time point.
    """
    tree = tree_from_json(json.loads(Path(fit_summary_path).read_text())["tree"])
    evolution = json.loads(Path(evolution_path).read_text())
    fitness = evolution["relative_fitness"]
    appearance = evolution["clone_first_appearance"]
    counts = np.bincount(
        tree.mutation_node[tree.mutation_node >= 0], minlength=tree.n_nodes
    )
    first = min(appearance)
    founders = [v for v in range(1, tree.n_nodes) if appearance[v] == first]
    reference = founders[0] if founders else None

    lines = ["digraph clonalTree {"]
    for v in range(tree.n_nodes):
        if v == 0:
            label = f"clone 0 (healthy)\\n{counts[0]} variant(s)"
        else:
            value = f"fitness {fitness[v - 1]:.3g}"
            if v == reference:
                value += " (reference)"
            label = (
                f"clone {v}\\n{counts[v]} variant(s)"
                f"\\nfirst seen {appearance[v]:g}\\n{value}"
            )
        lines.append(f'    {v} [label="{label}"];')
    for v in range(1, tree.n_nodes):
        lines.append(f"    {int(tree.parent[v])} -> {v};")
    lines.append("}")
    gv_path = Path(gv_path)
    gv_path.parent.mkdir(parents=True, exist_ok=True)
    gv_path.write_text("\n".join(lines) + "\n")


def _git(repo_dir: str | Path, *args: str) -> str:
    """Output of a git command in `repo_dir`."""
    import subprocess

    return subprocess.run(
        ["git", *args], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()


def write_run_info(
    *,
    path: str | Path,
    config: dict[str, Any],
    run_id: str,
    repo_dir: str | Path,
    now: "datetime.datetime | None" = None,
) -> None:
    """Record what a run was: its start time (local, with UTC offset; `now` should
    be timezone-aware), the commit HEAD points to in
    `repo_dir`, whether tracked files had uncommitted changes (untracked files such
    as logs are ignored), the run ID and the complete config.

    Raises:
        ValueError: if `repo_dir` is not inside a git repository.
    """
    import datetime
    import subprocess

    try:
        commit = _git(repo_dir, "rev-parse", "HEAD")
        status = _git(repo_dir, "status", "--porcelain", "--untracked-files=no")
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        raise ValueError(
            f"Can't read the git commit of {repo_dir}: run from a git repository."
        ) from error
    # Local time with its UTC offset, so the record is unambiguous.
    start = datetime.datetime.now(datetime.UTC).astimezone() if now is None else now
    info = {
        "date": start.isoformat(timespec="seconds"),
        "commit": commit,
        "uncommitted_changes": bool(status),
        "run_id": run_id,
        "config": config,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=1, default=str))


if "snakemake" in globals():  # run via Snakemake's `script:` directive
    smk = globals()["snakemake"]
    logging.basicConfig(level=logging.INFO)
    if smk.rule == "inscite_tree_search":
        search(
            single_cell_path=smk.input.single_cell,
            cappseq_data_path=smk.input.cappseq_data,
            n_iterations=smk.params.n_iterations,
            max_subclones=smk.params.max_subclones,
            start_subclones=smk.params.start_subclones,
            seed=smk.params.seed,
            error_rate=smk.params.error_rate,
            concentration=smk.params.concentration,
            dropout_rate=smk.params.dropout_rate,
            background_rate=smk.params.background_rate,
            tree_path=smk.output.tree,
            trace_path=smk.output.trace,
            summary_path=smk.output.summary,
        )
    elif smk.rule == "inscite_run_info":
        write_run_info(
            path=smk.output.run_info,
            config=dict(smk.config),
            run_id=smk.wildcards.run_id,
            repo_dir=smk.params.repo_dir,
        )
    elif smk.rule == "inscite_tree_graph":
        tree_graph(
            fit_summary_path=smk.input.summary,
            evolution_path=smk.input.evolution,
            gv_path=smk.output.gv,
        )
    else:
        fit_best(
            single_cell_path=smk.input.single_cell,
            cappseq_data_path=smk.input.cappseq_data,
            tree_paths=list(smk.input.trees),
            chain_summary_paths=list(smk.input.summaries),
            length_scale=smk.params.length_scale,
            amplitude=smk.params.amplitude,
            mean_purity=smk.params.mean_purity,
            error_rate=smk.params.error_rate,
            concentration=smk.params.concentration,
            dropout_rate=smk.params.dropout_rate,
            background_rate=smk.params.background_rate,
            n_restarts=smk.params.n_restarts,
            random_seed=smk.params.random_seed,
            prediction_horizon=smk.params.prediction_horizon,
            evolution_path=smk.output.evolution,
            fish_plot_path=smk.output.fish_plot,
            summary_path=smk.output.summary,
        )
