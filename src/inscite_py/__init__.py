"""INSCITE-py: Longitudinal Analysis of Clonal Evolution."""

import jax
import numpy as np
import jax.numpy as jnp

from inscite_py._version import __version__
from inscite_py.cli import Inscite
from inscite_py.simulate import SimulationData
from inscite_py.model import CappseqModel

jax.config.update("jax_enable_x64", True)

__all__ = ["__version__", "Inscite", "SimulationData", "CappseqModel"]