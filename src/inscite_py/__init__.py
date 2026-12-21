"""INSCITE-py: Longitudinal Analysis of Clonal Evolution."""

import jax

from inscite_py._version import __version__
from inscite_py.cli import Inscite
from inscite_py.model import CappseqModel, SingleCellModel
from inscite_py.simulate import SimulationData, SingleCellSimulation
from inscite_py.tree import Tree
from inscite_py.tree_search import MutationTreeMCMC

jax.config.update("jax_enable_x64", True)

__all__ = [
    "CappseqModel",
    "Inscite",
    "MutationTreeMCMC",
    "SimulationData",
    "SingleCellModel",
    "SingleCellSimulation",
    "Tree",
    "__version__",
]
