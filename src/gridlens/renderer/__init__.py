# Renderer sub-modules are imported lazily to avoid failing at import time
# when the native Cairo library is not installed (Windows / CI without GTK).
# Use `from gridlens.renderer.svg_builder import build_svg` etc. directly.

def __getattr__(name: str):  # noqa: ANN001, ANN201
    if name in ("build_svg",):
        from gridlens.renderer import svg_builder
        return getattr(svg_builder, name)
    if name in ("svg_to_png", "svg_to_png_bytes"):
        from gridlens.renderer import rasteriser
        return getattr(rasteriser, name)
    if name in ("augment", "AugmentConfig", "augment_variations"):
        from gridlens.renderer import augment as _aug
        return getattr(_aug, name)
    if name in ("render_task",):
        from gridlens.renderer import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module 'gridlens.renderer' has no attribute {name!r}")

