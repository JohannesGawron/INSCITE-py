"""Version information for INSCITE-py.
Read from the installed distribution's metadata (the version in pyproject.toml).
When the package is imported without being installed, a fallback version is provided.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("INSCITE-py")
except PackageNotFoundError:
    # Fallback when running from a source tree that isn't installed
    __version__ = "0.1.0.dev0"
