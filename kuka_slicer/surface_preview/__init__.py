"""Standalone tools for inspecting parameterised deposition surfaces.

This package deliberately has no dependency on the slicer or the integrated
web UI.  It can therefore be embedded by a later UI integration, run through
its own local server, or removed without changing slicing behaviour.
"""

from .model import DoubleSineSurface, SurfaceGrid

__all__ = ["DoubleSineSurface", "SurfaceGrid", "run_surface_preview_server"]


def __getattr__(name: str):
    if name == "run_surface_preview_server":
        from .server import run_surface_preview_server

        return run_surface_preview_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
