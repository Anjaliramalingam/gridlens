"""
GridLens package root.
"""

from importlib.metadata import version

try:
    __version__ = version("gridlens")
except Exception:
    __version__ = "0.0.0+dev"

__all__ = ["__version__"]
