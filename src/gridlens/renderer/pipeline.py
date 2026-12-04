"""
Rendering pipeline: generate SVG → rasterise → augment → save.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

from gridlens.circuit.graph import CircuitGraph
from gridlens.renderer.augment import AugmentConfig, Style, augment
from gridlens.renderer.rasteriser import svg_to_png_bytes
from gridlens.renderer.svg_builder import build_svg
from gridlens.tasks.schema import ImageRecord, Task


def render_task(
    task: Task,
    output_dir: str | Path,
    styles: Sequence[Style] = ("clean",),
    width: int = 640,
    height: int = 500,
    scale: float = 1.5,
) -> list[ImageRecord]:
    """
    Render all requested style variations of a task's circuit diagram.

    Returns a list of ImageRecord objects (one per style).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    circuit = CircuitGraph.from_dict(task.circuit)
    svg_str = build_svg(circuit, width=width, height=height)
    base_png = svg_to_png_bytes(svg_str, scale=scale)

    records: list[ImageRecord] = []

    for style in styles:
        cfg = AugmentConfig(
            style=style,
            noise_sigma=10 if style == "scanned" else 0,
            seed=hash(task.task_id) & 0xFFFFFF,
        )
        final_png = augment(base_png, cfg)

        filename = f"{task.task_id}_{style}.png"
        filepath = output_dir / filename
        filepath.write_bytes(final_png)

        sha256 = hashlib.sha256(final_png).hexdigest()

        # Determine actual image size
        from PIL import Image
        import io
        with Image.open(io.BytesIO(final_png)) as im:
            img_w, img_h = im.size

        record = ImageRecord(
            image_id=f"{task.task_id}_{style}",
            path=str(filepath),
            width=img_w,
            height=img_h,
            style=style,
            sha256=sha256,
        )
        records.append(record)

    return records
