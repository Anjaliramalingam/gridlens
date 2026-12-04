"""
SVG → raster conversion using CairoSVG.

CairoSVG requires the native Cairo DLL.  This module imports it only
when a function is first called, so code that only uses svg_builder
(and skips rasterisation) can be imported without Cairo installed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_GTK_DEFAULT_DIRS = (
    r"C:\Program Files\GTK3-Runtime Win64\bin",
    r"C:\Program Files (x86)\GTK3-Runtime Win64\bin",
)


def _import_cairosvg():  # noqa: ANN202
    """Import cairosvg, registering standard Windows GTK3 DLL paths if present."""
    if sys.platform == "win32":
        for dll_dir in _GTK_DEFAULT_DIRS:
            if os.path.isdir(dll_dir):
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(dll_dir)
                if dll_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
    import cairosvg  # noqa: PLC0415 — deferred to avoid import error when Cairo DLL absent

    return cairosvg


def svg_to_png(svg_string: str, output_path: str | Path, scale: float = 1.0) -> bytes:
    """
    Convert an SVG string to PNG.

    Parameters
    ----------
    svg_string : str
        SVG markup.
    output_path : path-like
        Where to write the PNG file.
    scale : float
        Upscale factor (e.g. 2.0 → 2× resolution).

    Returns
    -------
    bytes
        Raw PNG bytes.
    """
    cairosvg = _import_cairosvg()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    png_bytes = cairosvg.svg2png(bytestring=svg_string.encode(), scale=scale)
    output_path.write_bytes(png_bytes)
    return png_bytes


def svg_to_png_bytes(svg_string: str, scale: float = 1.0) -> bytes:
    """Return PNG bytes without writing to disk."""
    cairosvg = _import_cairosvg()

    return cairosvg.svg2png(bytestring=svg_string.encode(), scale=scale)
