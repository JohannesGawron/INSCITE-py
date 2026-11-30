"""Step 2 real-data check: likelihood-free run of the tree moves, to profile the
overhead of everything except the likelihood.

Loads a B-SCITE tree (or, with `--start-nodes K`, starts from a random tree with
K nodes over the same real mutation names) and runs `--iterations` proposals
from `MoveSet.default()`.
There is no likelihood: each proposal is accepted with probability
`--accept-rate` (default 1.0, i.e. always). Prints timing, the number of
proposals per move, and optionally a cProfile breakdown.

Usage:
    python dev/tree_scaffold/step2_move_overhead.py <.../bscite directory>
        [--iterations 1000000] [--accept-rate 1.0] [--seed 0]
        [--start-nodes K] [--debug] [--profile]

Notes on what is measured:
- Accepting a proposal makes its tree the current one, and the moves need the
  current tree's cached ancestor matrix, which is built once per accepted tree
  (~400 us at ~230 nodes). With `--accept-rate 1.0` that happens every
  iteration, so this is the worst case. A realistic chain accepts far less
  often; try e.g. `--accept-rate 0.2`.
- A B-SCITE tree has one mutation per node and an unmutated root, so
  `MoveMutation` never applies and is never proposed. `--start-nodes K` (K at
  most the number of mutations) starts instead from a random tree with K nodes
  over the real mutation names: nodes then carry several mutations, so
  `MoveMutation` is exercised too. Its topology is synthetic; only its size and
  mutation names are real.
- `--debug` turns on `MoveSet`'s per-proposal checks (much slower).
"""

import argparse
import cProfile
import pstats
import time
from collections import Counter
from pathlib import Path

import numpy as np

from inscite_py.tree import Tree
from inscite_py.tree_moves import MoveSet

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("bscite", type=Path, help=".../<patient>/<sample>/<library>/bscite")
parser.add_argument("--iterations", type=int, default=1_000_000)
parser.add_argument("--accept-rate", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--start-nodes",
    type=int,
    default=None,
    help="start from a random tree with this many nodes instead of the B-SCITE tree",
)
parser.add_argument("--debug", action="store_true")
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()

tree = Tree.from_bscite_matrices(
    args.bscite / "output.matrices",
    mutation_order_path=args.bscite / "mutation_order.txt",
)
moves = MoveSet.default(debug=args.debug)
rng = np.random.default_rng(args.seed)
if args.start_nodes is not None:
    tree = Tree.random(tree.variant_names, rng=rng, n_nodes=args.start_nodes)
    print(f"Random start tree with {args.start_nodes} nodes over the real mutations")
applicable = [m.name for m in moves.moves if m.is_applicable(tree)]
print(
    f"Start tree: {tree.n_nodes} nodes, {tree.n_mutations} mutations; "
    f"applicable moves: {applicable}"
)
print(
    f"Running {args.iterations:,} iterations, accept rate {args.accept_rate}, "
    f"debug={args.debug}"
)

proposed: Counter[str] = Counter()
accepted = 0


def run() -> None:
    """The likelihood-free chain."""
    global tree, accepted
    report_every = max(args.iterations // 10, 1)
    start = time.perf_counter()
    for i in range(1, args.iterations + 1):
        proposal = moves.propose(tree, rng)
        proposed[proposal.move_name] += 1
        if args.accept_rate >= 1.0 or rng.random() < args.accept_rate:
            tree = proposal.tree
            accepted += 1
        if i % report_every == 0:
            elapsed = time.perf_counter() - start
            print(f"  {i:>10,} iterations  {elapsed:8.1f} s  {i / elapsed:8.0f} it/s")


start = time.perf_counter()
if args.profile:
    profiler = cProfile.Profile()
    profiler.runcall(run)
else:
    run()
elapsed = time.perf_counter() - start

print(
    f"\nTotal: {elapsed:.1f} s, {elapsed / args.iterations * 1e6:.1f} us per "
    f"iteration, {accepted:,} accepted"
)
for name, count in proposed.most_common():
    print(f"  {name:18s} {count:>10,} proposals ({count / args.iterations:.1%})")
print(f"End tree: {tree.n_nodes} nodes")

if args.profile:
    print("\nTop 25 functions by cumulative time:")
    pstats.Stats(profiler).sort_stats("cumulative").print_stats(25)
