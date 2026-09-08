"""INSCITE-py: Longitudinal Analysis of Clonal Evolution."""

import jax

from inscite_py._version import __version__
from inscite_py.cli import Inscite
from inscite_py.model import CappseqModel
from inscite_py.simulate import SimulationData

jax.config.update("jax_enable_x64", True)

__all__ = ["CappseqModel", "Inscite", "SimulationData", "__version__"]
