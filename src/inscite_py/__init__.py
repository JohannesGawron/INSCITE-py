"""INSCITE-py: Longitudinal Analysis of Clonal Evolution."""

import jax

from inscite_py._version import __version__
from inscite_py.cli import ClonalEvolution, Inscite

jax.config.update("jax_enable_x64", True)

__all__ = ["__version__", "Inscite", "ClonalEvolution"]