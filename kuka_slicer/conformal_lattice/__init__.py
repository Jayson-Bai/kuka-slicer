"""Independent conformal-lattice structure geometry pipeline.

This package deliberately does not import or alter ``surface_mapper``.  Its
first gate establishes a validated triangular surface domain; lattice and path
generation are added by later gates.
"""

from .contracts import ConformalLatticeSpec, load_conformal_lattice_spec
from .continuous_course import DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM, subdivide_polyline_xy
from .distortion import ConformalQuality, evaluate_conformal_quality, nonadjacent_triangle_overlap_pairs
from .dynamic_extrusion import (
    DEFAULT_FIBER_FILAMENT_DIAMETER_MM,
    DEFAULT_FIBER_LINE_WIDTH_MM,
    DEFAULT_FIBER_OCCUPANCY_FACTOR,
    DEFAULT_MAX_EXTRUSION_RATIO,
    DEFAULT_MIN_EXTRUSION_RATIO,
    DynamicResinExtrusionConfig,
    apply_dynamic_resin_extrusion_to_job,
    compute_dynamic_resin_profile,
    compute_layer_dynamic_resin_profiles,
    evaluate_segment_fiber_coverage_mask,
)
from .mesh_domain import (
    SurfaceMeshDomain,
    build_double_sine_surface_domain,
    build_planar_surface_domain,
    cut_mesh_along_edges,
    load_triangle_mesh_domain,
    prepare_surface_mesh_domain,
)
from .parameterization import (
    LSCMParameterization,
    farthest_boundary_anchors,
    parameterize_lscm,
    parameterize_spec_lscm,
)
from .orientation_field import OrientationField, build_orientation_field
from .lattice_generator import ConformalLatticeGeometry, generate_conformal_lattice_geometry
from .layer_embedding import LayerEmbedding, embed_lattice_layers
from .path_bridge import (
    ConformalLatticePathGraph,
    ExtrusionVolumeModel,
    build_conformal_lattice_path_graph,
    write_conformal_lattice_external_npz,
)
from .preview import conformal_lattice_preview_payload
from .server import conformal_lattice_preview_html, run_conformal_lattice_preview_server
from .fill_ratio_validation import CellScaleCorrection, FillRatioValidation, derive_fill_ratio_cell_size_override, validate_realized_fill_ratio
from .phase_coordinates import (
    PhaseAnchor,
    PhaseCoordinates,
    PhaseQuality,
    evaluate_phase_quality,
    require_valid_phase,
    solve_phase_coordinates,
)
from .scalar_fields import (
    DesignFieldResult,
    ExternalScalarMetadata,
    FieldComponent,
    compose_design_fields,
    compose_design_fields_from_spec,
    constant_driver,
    curvature_driver,
    external_scalar_driver,
    roi_driver,
)
from .pipeline import ConformalLatticeRun, run_conformal_lattice_pipeline, write_conformal_lattice_outputs
from .main_preview import main_preview_payload_from_conformal_path_graph

__all__ = [
    "ConformalLatticeSpec",
    "ConformalLatticeRun",
    "CellScaleCorrection",
    "ConformalLatticeGeometry",
    "ConformalLatticePathGraph",
    "ConformalQuality",
    "DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM",
    "DEFAULT_FIBER_FILAMENT_DIAMETER_MM",
    "DEFAULT_FIBER_LINE_WIDTH_MM",
    "DEFAULT_FIBER_OCCUPANCY_FACTOR",
    "DEFAULT_MAX_EXTRUSION_RATIO",
    "DEFAULT_MIN_EXTRUSION_RATIO",
    "DesignFieldResult",
    "DynamicResinExtrusionConfig",
    "ExternalScalarMetadata",
    "ExtrusionVolumeModel",
    "FieldComponent",
    "FillRatioValidation",
    "LSCMParameterization",
    "LayerEmbedding",
    "OrientationField",
    "PhaseAnchor",
    "PhaseCoordinates",
    "PhaseQuality",
    "SurfaceMeshDomain",
    "apply_dynamic_resin_extrusion_to_job",
    "build_double_sine_surface_domain",
    "build_planar_surface_domain",
    "build_orientation_field",
    "build_conformal_lattice_path_graph",
    "compute_dynamic_resin_profile",
    "compute_layer_dynamic_resin_profiles",
    "compose_design_fields",
    "compose_design_fields_from_spec",
    "conformal_lattice_preview_payload",
    "conformal_lattice_preview_html",
    "constant_driver",
    "curvature_driver",
    "cut_mesh_along_edges",
    "derive_fill_ratio_cell_size_override",
    "evaluate_conformal_quality",
    "evaluate_phase_quality",
    "evaluate_segment_fiber_coverage_mask",
    "embed_lattice_layers",
    "external_scalar_driver",
    "farthest_boundary_anchors",
    "generate_conformal_lattice_geometry",
    "load_conformal_lattice_spec",
    "load_triangle_mesh_domain",
    "prepare_surface_mesh_domain",
    "parameterize_lscm",
    "parameterize_spec_lscm",
    "nonadjacent_triangle_overlap_pairs",
    "main_preview_payload_from_conformal_path_graph",
    "require_valid_phase",
    "run_conformal_lattice_preview_server",
    "run_conformal_lattice_pipeline",
    "roi_driver",
    "solve_phase_coordinates",
    "subdivide_polyline_xy",
    "validate_realized_fill_ratio",
    "write_conformal_lattice_external_npz",
    "write_conformal_lattice_outputs",
]
