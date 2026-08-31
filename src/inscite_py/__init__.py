"""INSCITE-py: Longitudinal Analysis of Clonal Evolution."""

import jax

from inscite_py._version import __version__

jax.config.update("jax_enable_x64", True)

__all__ = ["__version__"]