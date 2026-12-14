"""Independent extrusion compensation for already-mapped source NPZ jobs."""

from .compensator import (
    DEFAULT_MAX_THICKNESS_RATIO,
    DEFAULT_MIN_THICKNESS_RATIO,
    ExtrusionCompensationResult,
    compensate_extrusion,
)

__all__ = [
    "DEFAULT_MAX_THICKNESS_RATIO",
    "DEFAULT_MIN_THICKNESS_RATIO",
    "ExtrusionCompensationResult",
    "compensate_extrusion",
]
