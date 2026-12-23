"""Independent planar-to-surface path mapping tools.

The mapper consumes the portable surface definition exported by
``surface_preview`` and an ``external_layer_paths_v1`` source NPZ.  It owns
layer progression and Z mapping, while leaving slicing and Core conversion
unchanged.
"""

from .contracts import (
    SourceNPZ,
    SurfaceHeightField,
    SurfaceTarget,
    load_surface_target,
    read_source_npz,
)
from .mapper import MappingResult, SurfaceMappingPlan, map_source_job
from .mesh_heightfield import (
    ExtractedMeshHeightField,
    MeshHeightFieldSurface,
    extract_mesh_bottom_heightfield,
    extrude_footprint_prism_mesh,
    subdivide_mesh_xy,
    unwarp_mesh_by_heightfield,
)
from .progression import LayerProgression
from .sampling import SurfaceSamplingConfig
from .server import run_surface_mapper_server

__all__ = [
    "ExtractedMeshHeightField",
    "LayerProgression",
    "MappingResult",
    "MeshHeightFieldSurface",
    "SourceNPZ",
    "SurfaceHeightField",
    "SurfaceMappingPlan",
    "SurfaceSamplingConfig",
    "SurfaceTarget",
    "extract_mesh_bottom_heightfield",
    "extrude_footprint_prism_mesh",
    "load_surface_target",
    "map_source_job",
    "read_source_npz",
    "run_surface_mapper_server",
    "subdivide_mesh_xy",
    "unwarp_mesh_by_heightfield",
]
