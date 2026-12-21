"""Single-cell likelihood of a tree.

Each cell is attached to one node of a ``Tree`` and carries that node's genotype.
Given the cell's read counts, ``ReadCountLikelihood`` scores every possible
attachment (``node_log_lik``), marginalises the attachment under an
``AttachmentPrior`` (``cell_log_lik``), and updates its per-node scores
incrementally after a tree move (``update_node_log_lik``). The attachment prior is
``UniformAttachment`` by default; ``PresentAtTimeZeroAttachment`` restricts it to the
clones present at the single-cell time point (used by the joint search).

Site model (``site_log_lik``): SCATI's joint BetaBinomial model with allelic
dropout and background (cbg-ethz/SCATI, ``Scores::compute_SNV_loglikelihoods_joint``),
for a genotype state ``(c_ref, c_alt)`` of copies at a locus:

- each copy survives (is amplified) independently with probability ``1 - d``;
- for ``k`` surviving reference and ``l`` surviving mutated copies (``k + l >= 1``),
  with weight ``C(c_ref, k) C(c_alt, l) (1-d)^(k+l) d^(c_ref-k+c_alt-l)``, the
  supporting reads are ``BetaBinomial(total, w (k+l) f, w (k+l) (1-f))`` with mean
  ``f = (l (1-e) + k e) / (k+l)``;
- if every copy drops out (weight ``d^(c_ref+c_alt)``), the reads are background:
  ``BetaBinomial(total, w b / 2, w b / 2)``.

Here ``e`` is ``error_rate``, ``w`` the ``concentration`` per surviving copy, ``d``
the ``dropout_rate`` and ``b`` the ``background_rate``. The formula accepts any
state; the states used for now are ``GENOTYPE_STATES``. Zero-depth entries have
probability 1, so they contribute 0.
"""

import copy
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.special import betaln, gammaln, logsumexp

from inscite_py.tree import Tree
from inscite_py.tree_moves import Proposal
from inscite_py.tree_structure import clone_first_appearance
from inscite_py.types import (
    _LAYER_TOTAL_ALLELES,
    _LAYER_VARIANT_ALLELES,
    SingleCellData,
)

logger = logging.getLogger(__name__)

__all__ = [
    "GENOTYPE_STATES",
    "AttachmentPrior",
    "BinaryGenotypeLikelihood",
    "PresentAtTimeZeroAttachment",
    "ReadCountLikelihood",
    "SingleCellLikelihood",
    "UniformAttachment",
    "sample_site_alt",
    "site_log_lik",
]

#: Genotype states ``(c_ref, c_alt)`` used for now: wild type, heterozygous and
#: homozygous mutated.
#: Needs to be adapted if copy number variants should be allowed
GENOTYPE_STATES: tuple[tuple[int, int], ...] = ((2, 0), (1, 1), (0, 2))

_WILD_TYPE = (2, 0)
_HETEROZYGOUS = (1, 1)


def _check_params(
    error_rate: float, concentration: float, dropout_rate: float, background_rate: float
) -> None:
    """Raise ``ValueError`` unless the rates lie in (0, 1) and the concentration is
    positive and finite."""
    for name, value in (
        ("error_rate", error_rate),
        ("dropout_rate", dropout_rate),
        ("background_rate", background_rate),
    ):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}.")
    if not (math.isfinite(concentration) and concentration > 0):
        raise ValueError(
            f"concentration must be positive and finite, got {concentration}."
        )


def _betabinom_logpmf(
    alt: np.ndarray, total: np.ndarray, a: float, b: float
) -> np.ndarray:
    """``log BetaBinomial(alt | total, a, b)``, elementwise."""
    log_choose = gammaln(total + 1) - gammaln(alt + 1) - gammaln(total - alt + 1)
    return log_choose + betaln(alt + a, total - alt + b) - betaln(a, b)


def sample_site_alt(
    total: np.ndarray,
    c_ref: int | np.ndarray,
    c_alt: int | np.ndarray,
    *,
    error_rate: float,
    concentration: float,
    dropout_rate: float,
    background_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw alt (supporting) read counts out of ``total`` reads at sites in genotype
    state ``(c_ref, c_alt)``, elementwise: the generative counterpart of
    ``site_log_lik`` (same model, see the module docstring; if you change one,
    change the other).

    Per entry, each copy survives with probability ``1 - dropout_rate``. With ``k``
    surviving ref and ``l`` surviving alt copies, ``k + l >= 1``, the alt fraction is
    ``p ~ Beta(w (k+l) f, w (k+l) (1-f))`` with ``f = (l (1-e) + k e) / (k+l)``; if
    every copy dropped out, ``p ~ Beta(w b / 2, w b / 2)``. Then
    ``alt ~ Binomial(total, p)``.

    Args:
        total: Reads per site (any shape).
        c_ref: Reference copies, a scalar or an array broadcastable to ``total``.
        c_alt: Alt copies, likewise.
        error_rate: ``e``.
        concentration: ``w``, per surviving copy.
        dropout_rate: per-copy dropout probability.
        background_rate: ``b``.
        rng: random generator.

    Returns:
        Alt read counts, shape of ``total``; 0 where ``total`` is 0.

    Raises:
        ValueError: if a parameter is out of range.
    """
    _check_params(error_rate, concentration, dropout_rate, background_rate)
    total = np.asarray(total)
    c_ref_arr = np.broadcast_to(np.asarray(c_ref, dtype=int), total.shape)
    c_alt_arr = np.broadcast_to(np.asarray(c_alt, dtype=int), total.shape)

    kept_ref = rng.binomial(c_ref_arr, 1 - dropout_rate)
    kept_alt = rng.binomial(c_alt_arr, 1 - dropout_rate)
    survivors = kept_ref + kept_alt
    any_survivor = survivors > 0
    f = (kept_alt * (1 - error_rate) + kept_ref * error_rate) / np.maximum(survivors, 1)
    scale = concentration * survivors
    background = concentration * background_rate / 2
    p = rng.beta(
        np.where(any_survivor, scale * f, background),
        np.where(any_survivor, scale * (1 - f), background),
    )
    return rng.binomial(total, p)


def site_log_lik(
    alt: np.ndarray,
    total: np.ndarray,
    c_ref: int,
    c_alt: int,
    *,
    error_rate: float,
    concentration: float,
    dropout_rate: float,
    background_rate: float,
) -> np.ndarray:
    """Log-probability of ``alt`` supporting reads out of ``total`` at a site in
    genotype state ``(c_ref, c_alt)``, elementwise (see the module docstring).

    Raises:
        ValueError: if a parameter is out of range.
    """
    _check_params(error_rate, concentration, dropout_rate, background_rate)
    alt = np.asarray(alt, dtype=float)
    total = np.asarray(total, dtype=float)
    log_drop, log_keep = math.log(dropout_rate), math.log1p(-dropout_rate)

    terms = []
    for n_ref in range(c_ref + 1):
        for n_alt in range(c_alt + 1):
            survivors = n_ref + n_alt
            if survivors == 0:
                continue
            log_weight = (
                math.log(math.comb(c_ref, n_ref) * math.comb(c_alt, n_alt))
                + survivors * log_keep
                + (c_ref + c_alt - survivors) * log_drop
            )
            f = (n_alt * (1 - error_rate) + n_ref * error_rate) / survivors
            scale = concentration * survivors
            terms.append(
                log_weight + _betabinom_logpmf(alt, total, scale * f, scale * (1 - f))
            )
    background = concentration * background_rate / 2
    terms.append(
        (c_ref + c_alt) * log_drop
        + _betabinom_logpmf(alt, total, background, background)
    )
    result = logsumexp(np.stack(terms), axis=0)
    # The weights sum to 1, so zero depth has probability exactly 1.
    return np.where(total == 0, 0.0, result)


class AttachmentPrior(ABC):
    """Prior probability of a cell attaching to each node of a tree."""

    @abstractmethod
    def log_probs(self, tree: Tree) -> np.ndarray:
        """``(n_nodes,)`` log-probabilities, summing to 1 over nodes."""


class UniformAttachment(AttachmentPrior):
    """Every node equally likely: ``-log n_nodes``. Not constant once the number
    of nodes can change."""

    def log_probs(self, tree: Tree) -> np.ndarray:
        """``(n_nodes,)`` all equal to ``-log n_nodes``."""
        return np.full(tree.n_nodes, -math.log(tree.n_nodes))


class PresentAtTimeZeroAttachment(AttachmentPrior):
    """Uniform over the clones present at the single-cell time point (time 0); the
    others get probability 0 (log -inf).

    The single cells are sequenced at time 0, so a clone that appears later can't
    hold any of them. A node's time is `clone_first_appearance`: the earliest date
    among its own variants (the root is always at 0). Without this mask a late
    clone, whose own variants aren't in the single-cell data, has its parent's
    single-cell genotype, and the uniform prior then favours placing it under the
    node with most cells.

    Residual: a node becomes present as soon as it holds one variant dated 0, and
    then joins the mixture with its own single-cell genotype. Nodes are still
    counted, not genotypes, so a near-copy of a populated node (its distinguishing
    variant barely covered) still gains likelihood.

    Changing the number of present clones changes every present node's prior by the
    same constant; ``ReadCountLikelihood``'s incremental update absorbs that without
    a full recomputation.

    Args:
        variant_names: the variants the dates belong to; trees must use exactly
            these, in this order.
        variant_dates: ``(n_variants,)`` dates from `variant_first_appearance`
            (NaN: unsupported by data; allowed only for excluded variants).

    Raises:
        ValueError: if the dates don't match the variants in length.
    """

    def __init__(
        self, *, variant_names: Sequence[str], variant_dates: np.ndarray
    ) -> None:
        self.variant_names = tuple(variant_names)
        self.variant_dates = np.asarray(variant_dates, dtype=float)
        if self.variant_dates.shape != (len(self.variant_names),):
            raise ValueError(
                f"variant_dates must have one date per variant "
                f"({len(self.variant_names)}), got shape {self.variant_dates.shape}."
            )

    def log_probs(self, tree: Tree) -> np.ndarray:
        """``(n_nodes,)``: ``-log n_present`` for nodes dated 0, ``-inf`` otherwise.

        Raises:
            ValueError: if the tree uses other variants, or an included variant has
                no date.
        """
        if tree.variant_names != self.variant_names:
            raise ValueError(
                "The tree's variants differ from the variants the dates belong to."
            )
        present = clone_first_appearance(tree, self.variant_dates) == 0
        result = np.full(tree.n_nodes, -np.inf)
        result[present] = -math.log(int(present.sum()))
        return result


class SingleCellLikelihood(ABC):
    """Likelihood of single-cell data given a tree, each cell's attachment
    marginalised."""

    @property
    @abstractmethod
    def cell_ids(self) -> list[str]:
        """The cells, in the order of all per-cell results."""

    @abstractmethod
    def cell_log_lik(self, tree: Tree) -> np.ndarray:
        """``(n_cells,)`` log-likelihood of each cell, attachment marginalised and
        the attachment prior included."""

    @abstractmethod
    def map_attachment(self, tree: Tree) -> np.ndarray:
        """``(n_cells,)`` most probable node for each cell."""

    @abstractmethod
    def attachment_posterior(self, tree: Tree) -> np.ndarray:
        """``(n_cells, n_nodes)`` posterior probability of each attachment."""

    def log_lik(self, tree: Tree) -> float:
        """Total log-likelihood over cells."""
        return float(self.cell_log_lik(tree).sum())


class ReadCountLikelihood(SingleCellLikelihood):
    """Read-count likelihood with SCATI's site model.

    At construction it picks the data columns of ``variant_names`` (the tree's
    mutation order) and precomputes one ``(n_cells, n_mutations)`` table of site
    log-likelihoods per genotype state. A tree assigns each node x mutation a
    state; currently ``(1, 1)`` where the node carries the mutation and
    ``(2, 0)`` elsewhere (excluded mutations are ``(2, 0)`` everywhere). Scores are
    then built down the tree: a node's column is its parent's plus the change for
    the mutations acquired at the node.

    Args:
        sc_data: single-cell read counts (``total_alleles``/``variant_alleles``).
        variant_names: the mutations, in the tree's order. Variants missing
            from ``sc_data`` are logged as a warning and contribute nothing (they
            are scored as zero coverage).
        error_rate, concentration, dropout_rate, background_rate: site-model
            parameters (see the module docstring).
        attachment_prior: defaults to ``UniformAttachment()``.
        refresh_every: the incremental state (``initial_state``) recomputes its
            marginalisation in full after this many accepted proposals, to bound
            rounding drift.

    Raises:
        ValueError: if a parameter is out of range, or the counts are negative,
            non-integer or missing. (More supporting than total reads can't
            occur: ``SingleCellData`` rejects them.)
    """

    def __init__(
        self,
        sc_data: SingleCellData,
        *,
        variant_names: Sequence[str],
        error_rate: float,
        concentration: float,
        dropout_rate: float,
        background_rate: float,
        attachment_prior: AttachmentPrior | None = None,
        refresh_every: int = 500,
    ) -> None:
        _check_params(error_rate, concentration, dropout_rate, background_rate)
        if refresh_every < 1:
            raise ValueError(f"refresh_every must be >= 1, got {refresh_every}.")
        self.refresh_every = refresh_every
        self.variant_names = tuple(variant_names)
        self.attachment_prior = (
            UniformAttachment() if attachment_prior is None else attachment_prior
        )
        self._cell_ids = list(sc_data.cell_ids)

        index = sc_data.variant_names.get_indexer(list(self.variant_names))
        present = index >= 0
        missing = [
            n for n, found in zip(self.variant_names, present, strict=True) if not found
        ]
        if missing:
            logger.warning(
                "%d variant(s) missing from the single-cell data; they contribute "
                "nothing to the likelihood (scored as zero coverage): %s",
                len(missing),
                missing,
            )
        layers = sc_data.data.layers
        total = np.zeros((sc_data.n_cells, len(index)))
        alt = np.zeros((sc_data.n_cells, len(index)))
        total[:, present] = _counts(
            np.asarray(layers[_LAYER_TOTAL_ALLELES])[:, index[present]], "total"
        )
        alt[:, present] = _counts(
            np.asarray(layers[_LAYER_VARIANT_ALLELES])[:, index[present]], "alt"
        )

        tables = {
            state: site_log_lik(
                alt,
                total,
                *state,
                error_rate=error_rate,
                concentration=concentration,
                dropout_rate=dropout_rate,
                background_rate=background_rate,
            )
            for state in GENOTYPE_STATES
        }
        self._wild_type_sum = tables[_WILD_TYPE].sum(axis=1)
        # Per mutation x cell: change from wild type to heterozygous.
        self._delta_t = np.ascontiguousarray(
            (tables[_HETEROZYGOUS] - tables[_WILD_TYPE]).T
        )
        # Mutations without reads in any cell change nothing; skip them.
        self._informative = (total > 0).any(axis=0)

    @property
    def cell_ids(self) -> list[str]:
        """The cells, in the order of all per-cell results."""
        return self._cell_ids

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return len(self._cell_ids)

    def node_log_lik(self, tree: Tree) -> np.ndarray:
        """``(n_cells, n_nodes)``: log P(reads of a cell | attached to a node),
        without the attachment prior.

        Raises:
            ValueError: if ``tree`` is over other variants than this likelihood.
        """
        return self._node_rows(tree).T

    def update_node_log_lik(
        self, node_log_lik: np.ndarray, proposal: Proposal
    ) -> np.ndarray:
        """``node_log_lik`` of ``proposal.tree``, from that of the current tree.

        Only the columns of ``proposal.changed_nodes`` are recomputed (every other
        node's genotype, hence its column, is unchanged), parents before
        children, using only the proposed tree's parent links and mutation
        placement. The input is not modified.
        """
        rows = node_log_lik.T.copy()
        changed = proposal.changed_nodes
        rows[changed] = self._changed_rows(rows, proposal)
        return rows.T

    def cell_log_lik(
        self, tree: Tree, node_log_lik: np.ndarray | None = None
    ) -> np.ndarray:
        """``(n_cells,)`` log-likelihood of each cell, attachment marginalised
        under the attachment prior. Pass ``node_log_lik`` to reuse it."""
        return _logsumexp_over_nodes(self._joint_rows(tree, node_log_lik))

    def log_lik(  # type: ignore[override]
        self, tree: Tree, node_log_lik: np.ndarray | None = None
    ) -> float:
        """Total log-likelihood over cells."""
        return float(self.cell_log_lik(tree, node_log_lik).sum())

    def attachment_posterior(
        self, tree: Tree, node_log_lik: np.ndarray | None = None
    ) -> np.ndarray:
        """``(n_cells, n_nodes)`` posterior probability of each attachment."""
        joint = self._joint_rows(tree, node_log_lik)
        return np.exp(joint - _logsumexp_over_nodes(joint)).T

    def map_attachment(
        self, tree: Tree, node_log_lik: np.ndarray | None = None
    ) -> np.ndarray:
        """``(n_cells,)`` most probable node for each cell."""
        return self._joint_rows(tree, node_log_lik).argmax(axis=0)

    def with_attachment_prior(self, prior: AttachmentPrior) -> "ReadCountLikelihood":
        """The same likelihood under another attachment prior: a shallow copy that
        shares the precomputed site tables (nothing is recomputed); ``self`` is
        unchanged."""
        result = copy.copy(self)
        result.attachment_prior = prior
        return result

    # ------------------------------------------------------------------
    # Incremental state for the sampler
    # ------------------------------------------------------------------

    def initial_state(self, tree: Tree) -> "ReadCountState":
        """Everything needed to score ``tree`` and update it incrementally."""
        rows = self._node_rows(tree)
        state = ReadCountState(
            rows=rows,
            prior=np.asarray(self.attachment_prior.log_probs(tree), dtype=float),
            shift=np.empty(self.n_cells),
            weights=np.empty_like(rows),
            sums=np.empty(self.n_cells),
            log_lik=0.0,
            accepted_since_refresh=0,
        )
        state.refresh()
        return state

    def propose_state(
        self, state: "ReadCountState", proposal: Proposal
    ) -> "PendingState":
        """Score ``proposal.tree`` from ``state``, touching only the changed nodes.

        ``state`` is not modified. Each cell's marginalisation is updated by
        replacing the changed nodes' terms in its running sum; a cell whose sum
        would lose precision (its dominant terms removed, or a new term far
        above its shift) is recomputed in full. If the attachment prior changes
        on unchanged nodes by the same constant (e.g. ``-log n`` of a uniform prior
        over a changed number of nodes), every cell's shift moves by it; any other
        change on unchanged nodes recomputes the whole state.
        """
        tree = proposal.tree
        changed = proposal.changed_nodes
        prior = np.asarray(self.attachment_prior.log_probs(tree), dtype=float)
        offset = (
            None
            if len(prior) != len(state.prior)
            else _common_offset(
                np.delete(state.prior, changed), np.delete(prior, changed)
            )
        )
        if offset is None:
            full = self.initial_state(tree)
            return PendingState(changed=changed, full=full, log_lik=full.log_lik)

        # The unchanged nodes' prior moved by `offset`: shifting every cell by the
        # same amount keeps their stored weights exp(rows + prior - shift) valid.
        base_shift = state.shift + offset if offset else state.shift
        new_rows = self._changed_rows(state.rows, proposal)
        joint = new_rows + prior[changed, None]
        exponent = joint - base_shift
        removed = state.weights[changed].sum(axis=0)
        new_weights = np.exp(np.minimum(exponent, _MAX_EXPONENT))
        sums = state.sums - removed + new_weights.sum(axis=0)
        unsafe = (
            (exponent.max(axis=0) > _MAX_EXPONENT)
            | (sums <= state.sums * _CANCELLATION)
            | ~np.isfinite(sums)
        )
        shift = base_shift
        if unsafe.any():
            cells = np.flatnonzero(unsafe)
            all_joint = state.rows[:, cells] + prior[:, None]
            all_joint[changed] = joint[:, cells]
            shift = shift.copy()
            shift[cells] = all_joint.max(axis=0)
            sums[cells] = np.exp(all_joint - shift[cells]).sum(axis=0)
            new_weights[:, cells] = np.exp(joint[:, cells] - shift[cells])
        log_lik = float((shift + np.log(sums)).sum())
        return PendingState(
            changed=changed,
            rows=new_rows,
            prior=prior,
            weights=new_weights,
            sums=sums,
            shift=shift,
            recentred=np.flatnonzero(unsafe),
            log_lik=log_lik,
        )

    def accept_state(
        self, state: "ReadCountState", pending: "PendingState"
    ) -> "ReadCountState":
        """Make ``pending`` the current state, updating ``state`` in place
        (returns it, or the fully recomputed state). Recomputes the
        marginalisation in full every ``refresh_every`` accepted proposals."""
        if pending.full is not None:
            return pending.full
        assert pending.rows is not None and pending.prior is not None
        assert pending.weights is not None and pending.sums is not None
        assert pending.shift is not None
        changed = pending.changed
        state.rows[changed] = pending.rows
        state.prior = pending.prior
        cells = pending.recentred
        if len(cells):
            # Re-centred cells: every node's term needs the new shift.
            joint = state.rows[:, cells] + state.prior[:, None]
            state.weights[:, cells] = np.exp(joint - pending.shift[cells])
        state.weights[changed] = pending.weights
        state.shift = pending.shift
        state.sums = pending.sums
        state.log_lik = pending.log_lik
        state.accepted_since_refresh += 1
        if state.accepted_since_refresh >= self.refresh_every:
            state.refresh()
        return state

    # ------------------------------------------------------------------
    # Internals (node-major: rows are nodes, columns are cells)
    # ------------------------------------------------------------------

    def _node_rows(self, tree: Tree) -> np.ndarray:
        """``(n_nodes, n_cells)`` node log-likelihoods, built down the tree.

        Raises:
            ValueError: if ``tree`` is over other variants than this likelihood.
        """
        if tree.variant_names != self.variant_names:
            raise ValueError(
                "tree.variant_names differ from the likelihood's variant_names."
            )
        acquired = self._acquired_sums(
            tree.mutation_node, np.arange(tree.n_nodes), tree.n_nodes
        )
        rows = np.empty((tree.n_nodes, self.n_cells))
        parent = tree.parent.tolist()
        order = tree.dft_order.tolist()
        rows[order[0]] = self._wild_type_sum + acquired[order[0]]
        for node in order[1:]:
            rows[node] = rows[parent[node]] + acquired[node]
        return rows

    def _changed_rows(self, rows: np.ndarray, proposal: Proposal) -> np.ndarray:
        """``(len(changed), n_cells)`` new rows of the proposal's changed nodes,
        parents before children, from the current ``rows`` (unchanged nodes'
        rows are still valid) and the proposed tree's parent links and
        mutation placement only."""
        tree = proposal.tree
        changed = proposal.changed_nodes
        acquired = self._acquired_sums(tree.mutation_node, changed, tree.n_nodes)
        result = np.empty((len(changed), self.n_cells))
        parent = tree.parent.tolist()
        position = {int(node): i for i, node in enumerate(changed)}
        done: set[int] = set()
        for start in position:
            path = []
            node = start
            while node in position and node not in done:
                path.append(node)
                node = parent[node]
            for node in reversed(path):
                up = parent[node]
                if node == 0:
                    base = self._wild_type_sum
                elif up in position:
                    base = result[position[up]]
                else:
                    base = rows[up]
                result[position[node]] = base + acquired[position[node]]
                done.add(node)
        return result

    def _joint_rows(self, tree: Tree, node_log_lik: np.ndarray | None) -> np.ndarray:
        """``(n_nodes, n_cells)``: node log-likelihoods plus the attachment
        prior."""
        rows = self._node_rows(tree) if node_log_lik is None else node_log_lik.T
        return rows + np.asarray(self.attachment_prior.log_probs(tree))[:, None]

    def _acquired_sums(
        self, mutation_node: np.ndarray, nodes: np.ndarray, n_nodes: int
    ) -> np.ndarray:
        """``(len(nodes), n_cells)``: for each node in ``nodes``, the summed change
        from wild type to heterozygous over the mutations acquired at it."""
        row_of_node = np.full(n_nodes, -1)
        row_of_node[nodes] = np.arange(len(nodes))
        usable = (mutation_node >= 0) & self._informative
        rows = np.where(usable, row_of_node[mutation_node], -1)
        mutations = np.flatnonzero(rows >= 0)
        result = np.zeros((len(nodes), self.n_cells))
        if len(mutations) == 0:
            return result
        # Group the mutations by row and sum each group (faster than np.add.at).
        order = mutations[np.argsort(rows[mutations], kind="stable")]
        sorted_rows = rows[order]
        starts = np.flatnonzero(np.r_[True, sorted_rows[1:] != sorted_rows[:-1]])
        result[sorted_rows[starts]] = np.add.reduceat(
            self._delta_t[order], starts, axis=0
        )
        return result


class BinaryGenotypeLikelihood(SingleCellLikelihood):
    """Placeholder for a likelihood on binary mutation calls (the ``genotype``
    layer, as used for B-SCITE). Not implemented."""

    def __init__(self) -> None:
        raise NotImplementedError("BinaryGenotypeLikelihood is not implemented yet.")

    @property
    def cell_ids(self) -> list[str]:
        """Not implemented."""
        raise NotImplementedError("BinaryGenotypeLikelihood is not implemented yet.")

    def cell_log_lik(self, tree: Tree) -> np.ndarray:
        """Not implemented."""
        raise NotImplementedError("BinaryGenotypeLikelihood is not implemented yet.")

    def map_attachment(self, tree: Tree) -> np.ndarray:
        """Not implemented."""
        raise NotImplementedError("BinaryGenotypeLikelihood is not implemented yet.")

    def attachment_posterior(self, tree: Tree) -> np.ndarray:
        """Not implemented."""
        raise NotImplementedError("BinaryGenotypeLikelihood is not implemented yet.")


def _counts(values: np.ndarray, name: str) -> np.ndarray:
    """Read counts as a float array of non-negative integers.

    Raises:
        ValueError: if values are missing, negative or non-integer.
    """
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} read counts contain missing or infinite values.")
    if (values < 0).any() or (values != np.round(values)).any():
        raise ValueError(f"{name} read counts must be non-negative integers.")
    return values


def _logsumexp_over_nodes(values: np.ndarray) -> np.ndarray:
    """``log(sum(exp(values), axis=0))`` for a node-major ``(n_nodes, n_cells)``
    array, stably (shift by each cell's maximum)."""
    shift = values.max(axis=0)
    return shift + np.log(np.exp(values - shift).sum(axis=0))


def _common_offset(old: np.ndarray, new: np.ndarray) -> float | None:
    """The constant ``c`` with ``new == old + c`` (the same entries ``-inf`` in
    both, ``c = 0`` if none is finite), or None if there is none."""
    finite = np.isfinite(old)
    if not np.array_equal(finite, np.isfinite(new)):
        return None
    if not np.array_equal(old[~finite], new[~finite]):
        return None
    difference = new[finite] - old[finite]
    if difference.size == 0:
        return 0.0
    offset = float(difference[0])
    if not np.allclose(difference, offset, rtol=0.0, atol=1e-12):
        return None
    return offset


# Incremental marginalisation: a new term exp(x - shift) is capped here; a cell
# exceeding it is re-centred. A running sum falling below this fraction of its
# previous value has lost too much to cancellation and is recomputed.
_MAX_EXPONENT = 50.0
_CANCELLATION = 1e-6


@dataclass
class ReadCountState:
    """Current tree's scores for incremental updates (owned by the sampler).

    Attributes:
        rows: ``(n_nodes, n_cells)`` node log-likelihoods.
        prior: ``(n_nodes,)`` attachment log-prior.
        shift: ``(n_cells,)`` per-cell shift of the running sums.
        weights: ``(n_nodes, n_cells)`` ``exp(rows + prior - shift)``.
        sums: ``(n_cells,)`` running sums of ``weights`` over nodes.
        log_lik: total log-likelihood, ``sum(shift + log(sums))``.
        accepted_since_refresh: accepted proposals since the last full refresh.
    """

    rows: np.ndarray
    prior: np.ndarray
    shift: np.ndarray
    weights: np.ndarray
    sums: np.ndarray
    log_lik: float
    accepted_since_refresh: int

    def refresh(self) -> None:
        """Recompute the marginalisation in full (re-centres every cell)."""
        joint = self.rows + self.prior[:, None]
        self.shift = joint.max(axis=0)
        self.weights = np.exp(joint - self.shift)
        self.sums = self.weights.sum(axis=0)
        self.log_lik = float((self.shift + np.log(self.sums)).sum())
        self.accepted_since_refresh = 0


@dataclass
class PendingState:
    """A proposal's scores relative to a ``ReadCountState`` (only the changed
    nodes' rows), or a fully recomputed state (``full``)."""

    changed: np.ndarray
    log_lik: float
    rows: np.ndarray | None = None
    prior: np.ndarray | None = None
    weights: np.ndarray | None = None
    sums: np.ndarray | None = None
    shift: np.ndarray | None = None
    recentred: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    full: ReadCountState | None = None
