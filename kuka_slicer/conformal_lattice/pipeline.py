"""Ordered, side-effect-free orchestration of the conformal lattice gates."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from .contracts import ConformalLatticeSpec, load_conformal_lattice_spec
from .continuous_course import (
    ContinuousCoursePlan,
    DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
    FiberSmoothedCoursePlan,
    build_continuous_course_plan,
    embed_continuous_course_plan,
    embed_fiber_smoothed_course_plan,
    embed_resin_staggered_course_plan,
    subdivide_polyline_xy,
)
from .fill_ratio_validation import FillRatioValidation, validate_realized_fill_ratio
from ..fiber_interlayers import plan_flat_resin_interlayers
from .height_planning import nearest_resin_layer_count
from .layer_embedding import (
    LayerEmbedding,
    _base_z_by_layer,
    _maximum_symmetric_transition_steps,
    _symmetric_alphas,
    _symmetric_alphas_at_physical_z,
    embed_lattice_layers,
)
from .lattice_generator import (
    ConformalLatticeGeometry,
    choose_boundary_safe_phase_origin,
    generate_conformal_lattice_geometry,
)
from .mesh_domain import SurfaceMeshDomain, build_double_sine_surface_domain, build_planar_surface_domain
from .orientation_field import OrientationField, build_orientation_field
from .parameterization import LSCMParameterization, parameterize_spec_lscm
from .path_bridge import (
    ConformalLatticePathGraph,
    ExtrusionVolumeModel,
    build_analytic_base_path_graph,
    build_conformal_lattice_path_graph,
    write_conformal_lattice_external_npz,
)
from .phase_coordinates import PhaseCoordinates, solve_phase_coordinates
from .preview import conformal_lattice_preview_payload
from .scalar_fields import DesignFieldResult, compose_design_fields_from_spec
from .surface_field import HeightField, has_nonzero_surface_curvature, height_field_from_spec


@dataclass(frozen=True, slots=True)
class ConformalLatticeRun:
    """All immutable outputs from Gates 1--8 for one validated UI config."""

    spec: ConformalLatticeSpec
    domain: SurfaceMeshDomain
    parameterization: LSCMParameterization | None
    design_fields: DesignFieldResult | None
    orientation: OrientationField | None
    phase: PhaseCoordinates | None
    geometry: ConformalLatticeGeometry | None
    # Gate 6 is an expensive diagnostic.  It is intentionally absent from
    # normal production exports, where it must not delay path planning/Core.
    fill_validation: FillRatioValidation | None
    layer_embedding: LayerEmbedding
    path_graph: ConformalLatticePathGraph | None
    # The production resin/fiber fill is the designer's red continuous-course
    # topology, mapped only after its planar geometry has been fixed.
    continuous_course_plan: ContinuousCoursePlan | None
    continuous_course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...]
    resin_course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...] = ()
    resin_course_segment_width_scales_by_layer: tuple[tuple[np.ndarray, ...], ...] = ()
    fiber_smoothed_course_plan: FiberSmoothedCoursePlan | None = None
    fiber_course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...] = ()

    def preview_payload(self) -> dict[str, object]:
        """Return Gate 7 diagnostics without changing any generated geometry."""

        return conformal_lattice_preview_payload(
            self.domain,
            self.parameterization,
            self.design_fields,
            self.orientation,
            self.phase,
            self.geometry,
            fill_validation=self.fill_validation,
            layer_embedding=self.layer_embedding,
        )

    def main_preview_payload(self, *, planning_line_width_mm: float) -> dict[str, object]:
        """Return the final user-facing payload for the existing main Canvas."""

        if self.path_graph is None:
            raise ValueError("main preview requires an explicit process E conversion and path graph")
        from .main_preview import main_preview_payload_from_conformal_path_graph

        return main_preview_payload_from_conformal_path_graph(
            self.path_graph,
            planning_line_width_mm=planning_line_width_mm,
        )

    @property
    def report(self) -> dict[str, object]:
        """Summarise output availability without pretending a path export exists."""

        return {
            "format": "conformal_lattice_run_v1",
            "source_surface_sha256": self.spec.source_sha256,
            "geometry_npz_export_available": self.geometry is not None,
            "path_npz_export_available": self.path_graph is not None,
            "path_npz_requirement": None
            if self.path_graph is not None
            else "provide explicit bead_cross_section_area_mm2 and e_volume_per_unit_mm3 from a process preset",
            "layer_embedding": self.layer_embedding.report,
            "fill_ratio": (
                self.fill_validation.report
                if self.fill_validation is not None
                else {
                    "status": "skipped",
                    "reason": "Gate 6 实际填充率测量仅用于质量诊断，未在生产导出中执行",
                }
            ),
        }


def target_height_reference_plan(
    spec: ConformalLatticeSpec,
    *,
    resin_layer_height_mm: float,
    fiber_layer_height_mm: float,
) -> dict[str, object]:
    """Informational reference only; runtime always replans with active presets.

    Neither a fibre-enabled estimate nor the top bead centre Z may override
    part.final_height_mm. A design can still be exported for resin-only use
    when its requested fibre schedule cannot fit the reference stack.
    """
    kwargs = dict(physical_layer_height_mm=resin_layer_height_mm,
                  fiber_layer_height_mm=fiber_layer_height_mm)
    _, _, resin_plan = _physical_layer_schedule(spec, None, **kwargs)
    result = {
        "format": "target_height_reference_plan_v1",
        "target_final_height_mm": float(spec.part["final_height_mm"]),
        "reference_resin_layer_height_mm": resin_layer_height_mm,
        "reference_fiber_layer_height_mm": fiber_layer_height_mm,
        "resin_only": resin_plan,
        "rounding": "nearest_complete_stack_ties_lower",
    }
    try:
        _, _, fiber_plan = _physical_layer_schedule(spec, None, plan_for_continuous_fiber=True, **kwargs)
    except ValueError as exc:
        result["fiber_enabled"] = None
        result["fiber_unavailable_reason"] = str(exc)
    else:
        result["fiber_enabled"] = fiber_plan
    return result


def _build_generated_surface_domain(
    spec: ConformalLatticeSpec,
    *,
    xy_bounds_mm: tuple[float, float, float, float] | None = None,
) -> SurfaceMeshDomain:
    """Dispatch generated geometry without leaking provider checks downstream."""

    if spec.source_provider == "double_sine":
        return build_double_sine_surface_domain(spec, xy_bounds_mm=xy_bounds_mm)
    if spec.source_provider == "planar":
        return build_planar_surface_domain(spec, xy_bounds_mm=xy_bounds_mm)
    raise ValueError(f"unsupported generated source provider: {spec.source_provider}")


def run_conformal_lattice_pipeline(
    config: ConformalLatticeSpec | bytes | str | Mapping[str, object],
    *,
    logical_layer_count: int | None = None,
    physical_layer_height_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_deposited_width_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
    plan_for_continuous_fiber: bool = False,
    include_fiber_courses: bool = True,
    resin_only_reference_height_mm: float | None = None,
    extrusion: ExtrusionVolumeModel | None = None,
    validate_fill_ratio: bool = False,
    fill_samples_per_triangle_side: int = 6,
    skip_legacy_mesh_solve: bool = False,
) -> ConformalLatticeRun:
    """Run Gates 1--8 for generated curved or planar honeycomb designs.

    ``logical_layer_count`` belongs to the slicer/process side of the interface,
    not to the analytical surface definition.  Path export stays unavailable
    until its explicit physical E conversion is supplied.  Gate 6 actual-fill
    measurement is opt-in because its per-cell/per-triangle sampling is a
    quality diagnostic, not an input to the one-stroke path or Core export.
    """

    spec = config if isinstance(config, ConformalLatticeSpec) else load_conformal_lattice_spec(config)
    if spec.source_provider not in ("double_sine", "planar"):
        raise ValueError("UI lattice pipeline supports source_surface.provider=double_sine or planar")
    reference = spec.source_surface.get("reference_stl")
    if spec.part:
        logical_layer_count, base_z_by_layer, physical_stack_plan = _physical_layer_schedule(
            spec,
            logical_layer_count,
            physical_layer_height_mm=physical_layer_height_mm,
            fiber_layer_height_mm=fiber_layer_height_mm,
            plan_for_continuous_fiber=plan_for_continuous_fiber,
            resin_only_reference_height_mm=resin_only_reference_height_mm,
        )
    elif spec.source_provider == "planar":
        raise ValueError("planar lattice workflow requires a rectangular part")
    elif not isinstance(reference, Mapping) or reference.get("build_axis") != "z":
        raise ValueError("first-version double-sine conformal workflow requires reference_stl.build_axis=z")
    else:
        base_z_by_layer = None
        physical_stack_plan = None
    if not isinstance(logical_layer_count, int) or isinstance(logical_layer_count, bool) or logical_layer_count < 1:
        raise ValueError("logical_layer_count must be an integer >= 1")
    if not isinstance(fill_samples_per_triangle_side, int) or fill_samples_per_triangle_side < 2:
        raise ValueError("fill_samples_per_triangle_side must be an integer >= 2")
    if not isinstance(validate_fill_ratio, bool):
        raise ValueError("validate_fill_ratio must be a boolean")

    domain = _build_generated_surface_domain(spec)
    use_analytic_fast_path = (
        bool(skip_legacy_mesh_solve)
        and bool(spec.part)
        and (not validate_fill_ratio)
        and extrusion is not None
    )
    if use_analytic_fast_path:
        layer_embedding = _analytic_layer_embedding_for_spec(
            spec,
            logical_layer_count,
            base_z_by_layer,
            physical_stack_plan,
        )
        continuous_course_plan = build_continuous_course_plan(spec)
        continuous_course_paths_by_layer = embed_continuous_course_plan(
            continuous_course_plan, spec, layer_embedding
        )
        resin_staggered = bool(spec.lattice.get("resin_staggered_seam_enabled", False))
        if resin_staggered:
            resin_course_paths_by_layer, resin_course_segment_width_scales_by_layer = (
                embed_resin_staggered_course_plan(continuous_course_plan, spec, layer_embedding)
            )
        else:
            resin_course_paths_by_layer = ()
            resin_course_segment_width_scales_by_layer = ()
        fiber_corner_smoothing = bool(spec.lattice.get("fiber_corner_smoothing_enabled", False))
        has_planned_fiber_layers = True
        if plan_for_continuous_fiber and isinstance(physical_stack_plan, Mapping):
            planned_idx = physical_stack_plan.get("fiber_layer_indices")
            if isinstance(planned_idx, (list, tuple)) and len(planned_idx) == 0:
                has_planned_fiber_layers = False
        if include_fiber_courses and has_planned_fiber_layers and fiber_corner_smoothing:
            fiber_smoothed_course_plan, fiber_course_paths_by_layer = (
                embed_fiber_smoothed_course_plan(
                    continuous_course_plan,
                    spec,
                    layer_embedding,
                    fiber_deposited_width_mm=fiber_deposited_width_mm,
                    fiber_pair_clearance_mm=fiber_pair_clearance_mm,
                    fiber_layer_height_mm=float(fiber_layer_height_mm or 0.0),
                )
            )
        else:
            fiber_smoothed_course_plan = None
            fiber_course_paths_by_layer = ()
        outer_boundary, outer_boundary_tool_normals = _layered_outer_boundary_analytic(
            domain, spec, layer_embedding
        )
        path_graph = build_analytic_base_path_graph(
            extrusion,
            layer_embedding=layer_embedding,
            source_surface_sha256=spec.source_sha256,
            solver_seed=spec.random_seed,
            wall_bead_count=int(spec.lattice.get("wall_bead_count", 1)),
            nominal_bead_width_mm=float(spec.manufacturing.get("nominal_bead_width_mm", 2.0)),
            config_metadata=spec.metadata(),
            outer_boundary_paths_xyz=outer_boundary,
            outer_boundary_tool_normals_xyz=outer_boundary_tool_normals,
        )
        return ConformalLatticeRun(
            spec=spec,
            domain=domain,
            parameterization=None,
            design_fields=None,
            orientation=None,
            phase=None,
            geometry=None,
            fill_validation=None,
            layer_embedding=layer_embedding,
            path_graph=path_graph,
            continuous_course_plan=continuous_course_plan,
            continuous_course_paths_by_layer=continuous_course_paths_by_layer,
            resin_course_paths_by_layer=resin_course_paths_by_layer,
            resin_course_segment_width_scales_by_layer=resin_course_segment_width_scales_by_layer,
            fiber_smoothed_course_plan=fiber_smoothed_course_plan,
            fiber_course_paths_by_layer=fiber_course_paths_by_layer,
        )

    parameterization = parameterize_spec_lscm(spec, domain)
    design_fields = compose_design_fields_from_spec(domain, spec)
    orientation = _orientation_from_spec(domain, spec)
    phase = solve_phase_coordinates(domain, parameterization, design_fields, orientation)
    requested_boundary_mode = str(spec.lattice["boundary_mode"])
    boundary_mode = requested_boundary_mode
    if boundary_mode not in ("clip", "inset"):
        raise ValueError("first-version UI pipeline supports lattice.boundary_mode=clip or inset")
    requested_phase_origin = tuple(float(value) for value in spec.lattice["phase_origin"])
    boundary_phase_policy = str(spec.lattice.get("boundary_phase_policy", "manual"))
    effective_phase_origin, load_line_alignment = _resolved_phase_origin(spec, domain, phase)
    if load_line_alignment["enabled"]:
        boundary_phase_report = {
            "policy": "superseded_by_" + str(load_line_alignment.get("mode", "length_midplane_wall_alignment")),
            "requested_phase_origin": list(requested_phase_origin),
            "effective_phase_origin": list(effective_phase_origin),
        }
    elif boundary_phase_policy == "auto_avoid_outer_boundary_coincidence":
        effective_phase_origin, boundary_phase_report = choose_boundary_safe_phase_origin(
            domain, phase, requested_phase_origin
        )
    elif boundary_phase_policy == "manual":
        effective_phase_origin = requested_phase_origin
        boundary_phase_report = {
            "policy": "manual",
            "requested_phase_origin": list(requested_phase_origin),
            "effective_phase_origin": list(effective_phase_origin),
        }
    else:  # The contract loader rejects this; retain a local guard for direct specs.
        raise ValueError("unsupported lattice.boundary_phase_policy")
    geometry = generate_conformal_lattice_geometry(
        domain,
        parameterization,
        design_fields,
        orientation,
        phase,
        boundary_mode=boundary_mode,
        phase_origin=effective_phase_origin,
        random_seed=spec.random_seed,
        config_metadata={
            **spec.metadata(),
            "boundary_phase": boundary_phase_report,
            "load_line_alignment": load_line_alignment,
            "partition_connection": {
                "mode": "not_partitioned",
                "requested_boundary_mode": requested_boundary_mode,
                "effective_boundary_mode": boundary_mode,
                "honeycomb_xy_bounds_mm": None,
            },
        },
        load_line_alignment=load_line_alignment,
    )
    fill_validation = None
    if validate_fill_ratio:
        fill_validation = validate_realized_fill_ratio(
            domain,
            parameterization,
            design_fields,
            phase,
            geometry,
            wall_width_mm=float(spec.lattice["wall_width_mm"]),
            samples_per_triangle_side=fill_samples_per_triangle_side,
        )
    layer_embedding = _layer_embedding_for_spec(
        domain,
        orientation,
        geometry,
        spec,
        logical_layer_count,
        base_z_by_layer,
        physical_stack_plan,
    )
    continuous_course_plan = build_continuous_course_plan(spec) if spec.part else None
    continuous_course_paths_by_layer = (
        embed_continuous_course_plan(continuous_course_plan, spec, layer_embedding)
        if continuous_course_plan is not None
        else ()
    )
    resin_staggered = bool(spec.lattice.get("resin_staggered_seam_enabled", False))
    if continuous_course_plan is not None and resin_staggered:
        resin_course_paths_by_layer, resin_course_segment_width_scales_by_layer = (
            embed_resin_staggered_course_plan(continuous_course_plan, spec, layer_embedding)
        )
    else:
        resin_course_paths_by_layer = ()
        resin_course_segment_width_scales_by_layer = ()
    fiber_corner_smoothing = bool(spec.lattice.get("fiber_corner_smoothing_enabled", False))
    has_planned_fiber_layers = True
    if plan_for_continuous_fiber and isinstance(physical_stack_plan, Mapping):
        planned_idx = physical_stack_plan.get("fiber_layer_indices")
        if isinstance(planned_idx, (list, tuple)) and len(planned_idx) == 0:
            has_planned_fiber_layers = False
    if (
        continuous_course_plan is not None
        and include_fiber_courses
        and has_planned_fiber_layers
        and fiber_corner_smoothing
    ):
        fiber_smoothed_course_plan, fiber_course_paths_by_layer = (
            embed_fiber_smoothed_course_plan(
                continuous_course_plan,
                spec,
                layer_embedding,
                fiber_deposited_width_mm=fiber_deposited_width_mm,
                fiber_pair_clearance_mm=fiber_pair_clearance_mm,
                fiber_layer_height_mm=float(fiber_layer_height_mm or 0.0),
            )
        )
    else:
        fiber_smoothed_course_plan = None
        fiber_course_paths_by_layer = ()
    target_node_normals = _lattice_node_normals(domain, orientation, geometry)
    layer_tool_normals = _symmetric_tool_normals(target_node_normals, layer_embedding)
    outer_boundary, outer_boundary_tool_normals = (
        _layered_outer_boundary(domain, orientation, spec, layer_embedding)
        if spec.part
        else (None, None)
    )
    path_graph = None if extrusion is None else build_conformal_lattice_path_graph(
        geometry,
        extrusion,
        layer_embedding=layer_embedding,
        node_normals_xyz=target_node_normals,
        wall_bead_count=int(spec.lattice.get("wall_bead_count", 1)),
        nominal_bead_width_mm=float(spec.manufacturing.get("nominal_bead_width_mm", 2.0)),
        config_metadata=spec.metadata(),
        outer_boundary_paths_xyz=outer_boundary,
        layer_tool_normals_xyz=layer_tool_normals,
        outer_boundary_tool_normals_xyz=outer_boundary_tool_normals,
    )
    return ConformalLatticeRun(
        spec=spec,
        domain=domain,
        parameterization=parameterization,
        design_fields=design_fields,
        orientation=orientation,
        phase=phase,
        geometry=geometry,
        fill_validation=fill_validation,
        layer_embedding=layer_embedding,
        path_graph=path_graph,
        continuous_course_plan=continuous_course_plan,
        continuous_course_paths_by_layer=continuous_course_paths_by_layer,
        resin_course_paths_by_layer=resin_course_paths_by_layer,
        resin_course_segment_width_scales_by_layer=resin_course_segment_width_scales_by_layer,
        fiber_smoothed_course_plan=fiber_smoothed_course_plan,
        fiber_course_paths_by_layer=fiber_course_paths_by_layer,
    )


def write_conformal_lattice_outputs(
    run: ConformalLatticeRun,
    output_directory: str | Path,
    *,
    material: str = "R",
) -> dict[str, Path]:
    """Write fresh output sidecars; never overwrite an existing user artifact."""

    destination = Path(output_directory)
    if not destination.is_dir():
        raise ValueError("output_directory must be an existing directory")
    geometry_path = destination / "conformal_lattice_geometry_v1.npz"
    if geometry_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {geometry_path}")
    run.geometry.save_npz(
        geometry_path,
        domain=run.domain,
        parameterization=run.parameterization,
        design_fields=run.design_fields,
        orientation=run.orientation,
        phase=run.phase,
        fill_validation=run.fill_validation,
    )
    outputs = {"geometry": geometry_path}
    if run.path_graph is not None:
        path_path = destination / "external_layer_paths_v1.npz"
        if path_path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path_path}")
        write_conformal_lattice_external_npz(run.path_graph, path_path, material=material)  # type: ignore[arg-type]
        outputs["paths"] = path_path
    return outputs


def _horizontal_one_stroke_zigzag(
    bounds: tuple[float, float, float, float],
    bead_width_mm: float,
    *,
    spacing_mm: float | None = None,
) -> np.ndarray:
    """Adapter for the established resin zigzag planner; no duplicate planner.

    ``spacing_mm`` is the hatch centre-line pitch; it defaults to the bead
    width for dense solid fills.  Sparse preview strokes (the terminal fibers)
    pass a wider pitch.  The planner only joins adjacent scan-lines whose
    pitch is within ``min(line_width, spacing+adj)``, so a sparse pitch still
    needs ``line_width >= spacing`` to stay a single one-stroke path; that
    planning width only affects centre-line topology, not deposited bead size
    (Core derives extrusion from its own fiber process parameters).
    """

    from shapely.geometry import box
    from ..slicer import _solid_zigzag_infill_paths

    spacing = spacing_mm if spacing_mm is not None else bead_width_mm
    paths = _solid_zigzag_infill_paths(
        box(*bounds),
        spacing=spacing,
        line_width=max(bead_width_mm, spacing),
        angle_degrees=0.0,
        minimum_clearance=0.05,
        tolerance=1e-6,
        connect_adjacent=True,
        follow_boundaries=True,
    )
    if len(paths) != 1:
        raise ValueError("horizontal grip zigzag must resolve to exactly one continuous path")
    return np.asarray(paths[0], dtype=np.float64)


def _embed_planar_path(
    points_xy: np.ndarray,
    surface: HeightField,
    alpha: float,
    base_z_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply global H, smoothstep alpha, and the matching height-field normal."""

    xy = np.asarray(points_xy, dtype=np.float64)
    heights = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
    dz_dx, dz_dy = surface.gradient(xy[:, 0], xy[:, 1])
    xyz = np.column_stack((xy, base_z_mm + alpha * (heights - surface.z_reference_mm)))
    normals = np.column_stack((-alpha * dz_dx, -alpha * dz_dy, np.ones(len(xy))))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return xyz, normals


def _orientation_from_spec(domain: SurfaceMeshDomain, spec: ConformalLatticeSpec) -> OrientationField:
    if spec.orientation_field.get("mode") != "global_axis":
        raise ValueError("first-version UI pipeline supports orientation_field.mode=global_axis")
    angle = math.radians(float(spec.orientation_field.get("angle_deg", 0.0)))
    return build_orientation_field(
        domain,
        mode="global_axis",
        global_axis_xyz=np.asarray([math.cos(angle), math.sin(angle), 0.0]),
    )


def _resolved_phase_origin(
    spec: ConformalLatticeSpec,
    domain: SurfaceMeshDomain,
    phase: PhaseCoordinates,
) -> tuple[tuple[float, float], dict[str, object]]:
    """Resolve semantic X/Y honeycomb features in solved phase coordinates."""

    manual_origin = tuple(float(value) for value in spec.lattice["phase_origin"])
    request = spec.lattice.get("load_line_alignment")
    honeycomb_request = spec.lattice.get("honeycomb_feature_alignment")
    load_alignment = isinstance(request, Mapping) and request.get("enabled", False)
    explicit_feature_alignment = isinstance(honeycomb_request, Mapping)
    align_x = explicit_feature_alignment and honeycomb_request.get("align_x", False) is True
    align_y = explicit_feature_alignment and honeycomb_request.get("align_y", False) is True
    if not load_alignment and not align_x and not align_y:
        return manual_origin, {"enabled": False, "mode": "boundary_phase_policy"}

    angle_deg = float(spec.orientation_field.get("angle_deg", 0.0))
    if not math.isclose(math.sin(math.radians(angle_deg)), 0.0, abs_tol=1e-9):
        raise ValueError("honeycomb feature alignment requires a global grid direction parallel to X")

    part_center_xy = np.asarray(
        [float(spec.part["length_mm"]) / 2.0, float(spec.part["width_mm"]) / 2.0], dtype=np.float64
    )
    target_xy = np.array(part_center_xy, copy=True)
    if explicit_feature_alignment:
        target_xy[0] = float(honeycomb_request["target_x_mm"])
        target_xy[1] = float(honeycomb_request["target_y_mm"])
    target_phase = _phase_at_planar_point(domain, phase, target_xy)
    if load_alignment:
        # Historical bending semantics centre the whole local honeycomb phase
        # at the load point, not only its p coordinate.  Keep existing JSON
        # exports bit-for-bit meaningful.
        origin = target_phase - np.asarray([0.5, 0.0], dtype=np.float64)
    else:
        origin = np.asarray(manual_origin, dtype=np.float64)
        if align_x:
            origin[0] = target_phase[0] - 0.5
        if align_y:
            # In the normalized triangular-lattice phase basis, the requested
            # X-progressing zigzag centre-line is sqrt(3)/4 above the
            # cell-centre origin.
            origin[1] = target_phase[1] - math.sqrt(3.0) / 4.0
        if align_x or align_y:
            # A feature may otherwise land exactly on an LSCM-domain edge;
            # move one hundredth of a micron in phase space so inverse
            # mapping remains well-defined without a measurable shift.
            origin[1] += 1e-7
    mode = "honeycomb_center_features" if explicit_feature_alignment else "length_midplane_wall_alignment"
    return (float(origin[0]), float(origin[1])), {
        "enabled": True,
        "mode": mode,
        "align_x": bool(load_alignment or align_x),
        "align_y": bool(align_y),
        "target_xy_mm": target_xy.tolist(),
        "target_phase": target_phase.tolist(),
        "resolved_phase_origin": origin.tolist(),
        # Retained for existing bending exports and their downstream readers.
        **(
            {
                "axis": "x",
                "position": "part_length_midplane",
                "feature": "wall",
                "load_center_xy_mm": target_xy.tolist(),
                "load_center_phase": target_phase.tolist(),
            }
            if load_alignment
            else {}
        ),
    }


def _phase_at_planar_point(
    domain: SurfaceMeshDomain,
    phase: PhaseCoordinates,
    point_xy: np.ndarray,
) -> np.ndarray:
    """Interpolate solved phase coordinates at one XY point in the domain."""

    triangles = domain.vertices[domain.faces, :2]
    origin = triangles[:, 2, :]
    first = triangles[:, 0, :] - origin
    second = triangles[:, 1, :] - origin
    relative = point_xy - origin
    determinant = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    valid = np.abs(determinant) > 1e-14
    first_weight = np.zeros(len(triangles), dtype=np.float64)
    second_weight = np.zeros(len(triangles), dtype=np.float64)
    first_weight[valid] = (
        relative[valid, 0] * second[valid, 1] - relative[valid, 1] * second[valid, 0]
    ) / determinant[valid]
    second_weight[valid] = (
        first[valid, 0] * relative[valid, 1] - first[valid, 1] * relative[valid, 0]
    ) / determinant[valid]
    third_weight = 1.0 - first_weight - second_weight
    matches = np.flatnonzero(
        valid & (first_weight >= -1e-10) & (second_weight >= -1e-10) & (third_weight >= -1e-10)
    )
    if len(matches) == 0:
        raise ValueError("length-midplane load centre is outside the conformal surface domain")
    face_index = int(matches[0])
    weights = np.asarray(
        [first_weight[face_index], second_weight[face_index], third_weight[face_index]], dtype=np.float64
    )
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum()
    phase_vertices = np.column_stack((phase.phi_p, phase.phi_q))[domain.faces[face_index]]
    return weights @ phase_vertices


def _layer_embedding_for_spec(
    domain: SurfaceMeshDomain,
    orientation: OrientationField,
    geometry: ConformalLatticeGeometry,
    spec: ConformalLatticeSpec,
    logical_layer_count: int,
    base_z_by_layer: np.ndarray | None,
    physical_stack_plan: Mapping[str, object] | None,
) -> LayerEmbedding:
    embedding = spec.layer_embedding
    if spec.source_provider == "planar":
        if embedding.get("mode") != "planar_stack":
            raise ValueError("planar lattice pipeline requires layer_embedding.mode=planar_stack")
        if base_z_by_layer is None:
            raise ValueError("planar lattice pipeline requires physical layer Z positions")
        result = embed_lattice_layers(
            domain,
            orientation,
            geometry,
            mode="planar_stack",
            layer_offsets_mm=base_z_by_layer,
        )
        if physical_stack_plan is not None:
            result.report["physical_stack_plan"] = dict(physical_stack_plan)
        return result
    if embedding.get("mode") != "symmetric_shape_morphing" or embedding.get("transition") not in ("linear", "smoothstep"):
        raise ValueError("UI pipeline supports symmetric_shape_morphing with transition=linear or smoothstep")
    transition = str(embedding.get("transition", "linear"))
    transition_steps = (
        int(embedding["transition_step_count"])
        if embedding.get("transition_step_policy", "auto_to_midplane") == "manual"
        else None
    )
    surface = spec.source_surface["double_sine"]
    if not isinstance(surface, Mapping):
        raise ValueError("double-sine source metadata is malformed")
    flat = np.array(geometry.lattice_nodes_xyz, copy=True)
    flat[:, 2] = float(surface["z_reference_mm"])
    result = embed_lattice_layers(
        domain,
        orientation,
        geometry,
        mode="symmetric_shape_morphing",
        symmetric_layer_count=logical_layer_count,
        surface_start_layer=int(embedding["surface_start_layer"]),
        transition_step_count=transition_steps,
        transition=transition,  # type: ignore[arg-type]
        flat_reference_nodes_xyz=flat,
        base_z_by_layer_mm=base_z_by_layer,
        symmetric_progress_z_mm=base_z_by_layer,
    )
    if physical_stack_plan is not None:
        result.report["physical_stack_plan"] = dict(physical_stack_plan)
    amplitude_mm = abs(float(surface["amplitude_mm"]))
    alphas = np.asarray(result.report["alpha_by_layer"], dtype=np.float64)
    base_zs = np.asarray(result.report["base_z_by_layer_mm"], dtype=np.float64)
    if len(alphas) > 1:
        delta_base = np.diff(base_zs)
        delta_alpha = np.abs(np.diff(alphas))
        min_dz = float(np.min(delta_base - delta_alpha * amplitude_mm))
        max_dz = float(np.max(delta_base + delta_alpha * amplitude_mm))
        fiber_h = float(physical_stack_plan.get("fiber_layer_height_mm", 0.0)) if (
            physical_stack_plan is not None and physical_stack_plan.get("fiber_enabled")
        ) else 0.0
        fiber_indices = set(int(v) for v in (physical_stack_plan.get("fiber_layer_indices", []) if physical_stack_plan else []))
        net_mins = [
            float(delta_base[k - 1] - delta_alpha[k - 1] * amplitude_mm - (fiber_h if (k - 1) in fiber_indices else 0.0))
            for k in range(1, len(alphas))
        ]
        result.report["local_layer_height_diagnostics"] = {
            "transition": transition,
            "amplitude_mm": amplitude_mm,
            "max_delta_alpha": float(np.max(delta_alpha)),
            "min_vertical_layer_height_mm": min_dz,
            "max_vertical_layer_height_mm": max_dz,
            "min_net_resin_height_after_fiber_mm": float(min(net_mins)),
        }
    return result


def _lattice_node_normals(
    domain: SurfaceMeshDomain,
    orientation: OrientationField,
    geometry: ConformalLatticeGeometry,
) -> np.ndarray:
    normals = np.empty_like(geometry.lattice_nodes_xyz, dtype=np.float64)
    for index, (face_id, barycentric) in enumerate(
        zip(geometry.source_triangle_id_per_node, geometry.barycentric_weights_per_node)
    ):
        normal = barycentric @ orientation.vertex_normals_xyz[domain.faces[face_id]]
        length = float(np.linalg.norm(normal))
        if length <= 1e-12:
            raise ValueError("conformal lattice node has an undefined surface normal")
        normals[index] = normal / length
    return normals


def _analytic_layer_embedding_for_spec(
    spec: ConformalLatticeSpec,
    logical_layer_count: int,
    base_z_by_layer: np.ndarray | None,
    physical_stack_plan: Mapping[str, object] | None,
) -> LayerEmbedding:
    """Build the exact layer schedule and diagnostics without legacy hex-mesh nodes."""
    embedding = spec.layer_embedding
    empty_pos = np.empty((logical_layer_count, 0, 3), dtype=np.float64)
    empty_pos.setflags(write=False)
    empty_edges = np.empty((0, 2), dtype=np.int64)
    empty_edges.setflags(write=False)
    empty_tri = np.empty(0, dtype=np.int64)
    empty_tri.setflags(write=False)
    empty_bary = np.empty((0, 3), dtype=np.float64)
    empty_bary.setflags(write=False)

    if spec.source_provider == "planar":
        if embedding.get("mode") != "planar_stack":
            raise ValueError("planar lattice pipeline requires layer_embedding.mode=planar_stack")
        if base_z_by_layer is None:
            raise ValueError("planar lattice pipeline requires physical layer Z positions")
        offsets = np.asarray(base_z_by_layer, dtype=np.float64)
        offsets.setflags(write=False)
        report: dict[str, object] = {
            "mode": "planar_stack",
            "strict_conformal_claim": "not_applicable; all layers are parallel to the print plane",
            "topology_shared_across_layers": True,
            "node_count_per_layer": 0,
            "alpha_by_layer": np.zeros(len(offsets), dtype=np.float64).tolist(),
            "base_z_by_layer_mm": offsets.tolist(),
            "fiber_interface_policy": "all_resin_interfaces_except_top_cap",
        }
        if physical_stack_plan is not None:
            report["physical_stack_plan"] = dict(physical_stack_plan)
        return LayerEmbedding(
            mode="planar_stack",
            node_positions_xyz=empty_pos,
            layer_offsets_mm=offsets,
            lattice_edges=empty_edges,
            source_triangle_id_per_node=empty_tri,
            barycentric_weights_per_node=empty_bary,
            report=report,
        )

    if embedding.get("mode") != "symmetric_shape_morphing" or embedding.get("transition") not in ("linear", "smoothstep"):
        raise ValueError("UI pipeline supports symmetric_shape_morphing with transition=linear or smoothstep")
    transition = str(embedding.get("transition", "linear"))
    transition_steps = (
        int(embedding["transition_step_count"])
        if embedding.get("transition_step_policy", "auto_to_midplane") == "manual"
        else None
    )
    surface_meta = spec.source_surface["double_sine"]
    if not isinstance(surface_meta, Mapping):
        raise ValueError("double-sine source metadata is malformed")
    surface_start_layer = int(embedding["surface_start_layer"])
    alphas = (
        _symmetric_alphas(
            logical_layer_count,
            surface_start_layer=surface_start_layer,
            transition_step_count=transition_steps,
            transition=transition,  # type: ignore[arg-type]
        )
        if base_z_by_layer is None
        else _symmetric_alphas_at_physical_z(
            logical_layer_count,
            surface_start_layer=surface_start_layer,
            transition_step_count=transition_steps,
            positions_mm=base_z_by_layer,
            transition=transition,  # type: ignore[arg-type]
        )
    )
    base_zs = _base_z_by_layer(base_z_by_layer, logical_layer_count)
    final_layer = logical_layer_count - 1
    return_layer = final_layer - surface_start_layer
    maximum_steps = _maximum_symmetric_transition_steps(
        logical_layer_count, surface_start_layer=surface_start_layer
    )
    max_delta_alpha = float(np.max(np.abs(np.diff(alphas)))) if len(alphas) > 1 else 0.0
    report = {
        "mode": "symmetric_shape_morphing",
        "transition": transition,
        "strict_conformal_claim": "not_claimed_for_intermediate_layers; this is a legacy-compatible morphology transition",
        "topology_shared_across_layers": True,
        "node_count_per_layer": 0,
        "surface_start_layer": surface_start_layer,
        "surface_return_layer": return_layer,
        "transition_step_count": maximum_steps if transition_steps is None else transition_steps,
        "maximum_transition_step_count": maximum_steps,
        "max_delta_alpha": max_delta_alpha,
        "peak_layer_indices": np.flatnonzero(np.isclose(alphas, 1.0)).tolist(),
        "alpha_range": {"min": float(np.min(alphas)), "max": float(np.max(alphas))},
        "alpha_by_layer": alphas.tolist(),
        "base_z_by_layer_mm": base_zs.tolist(),
        "surface_progress_basis": "physical_stack_z_mm" if base_z_by_layer is not None else "resin_layer_index",
    }
    if physical_stack_plan is not None:
        report["physical_stack_plan"] = dict(physical_stack_plan)
    amplitude_mm = abs(float(surface_meta["amplitude_mm"]))
    if len(alphas) > 1:
        delta_base = np.diff(base_zs)
        delta_alpha = np.abs(np.diff(alphas))
        min_dz = float(np.min(delta_base - delta_alpha * amplitude_mm))
        max_dz = float(np.max(delta_base + delta_alpha * amplitude_mm))
        fiber_h = float(physical_stack_plan.get("fiber_layer_height_mm", 0.0)) if (
            physical_stack_plan is not None and physical_stack_plan.get("fiber_enabled")
        ) else 0.0
        fiber_indices = set(int(v) for v in (physical_stack_plan.get("fiber_layer_indices", []) if physical_stack_plan else []))
        net_mins = [
            float(delta_base[k - 1] - delta_alpha[k - 1] * amplitude_mm - (fiber_h if (k - 1) in fiber_indices else 0.0))
            for k in range(1, len(alphas))
        ]
        report["local_layer_height_diagnostics"] = {
            "transition": transition,
            "amplitude_mm": amplitude_mm,
            "max_delta_alpha": float(np.max(delta_alpha)),
            "min_vertical_layer_height_mm": min_dz,
            "max_vertical_layer_height_mm": max_dz,
            "min_net_resin_height_after_fiber_mm": float(min(net_mins)),
        }
    offsets = np.asarray(alphas, dtype=np.float64)
    offsets.setflags(write=False)
    return LayerEmbedding(
        mode="symmetric_shape_morphing",
        node_positions_xyz=empty_pos,
        layer_offsets_mm=offsets,
        lattice_edges=empty_edges,
        source_triangle_id_per_node=empty_tri,
        barycentric_weights_per_node=empty_bary,
        report=report,
    )


def _layered_outer_boundary_analytic(
    domain: SurfaceMeshDomain,
    spec: ConformalLatticeSpec,
    layer_embedding: LayerEmbedding,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed the rectangular XY boundary directly from the analytical height field."""
    if len(domain.boundary_loops) != 1:
        raise ValueError("rectangular conformal production requires exactly one surface boundary loop")
    surface = height_field_from_spec(spec)
    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    base_z = np.asarray(layer_embedding.report.get("base_z_by_layer_mm"), dtype=np.float64)
    if alpha.shape != (len(layer_embedding.node_positions_xyz),) or base_z.shape != alpha.shape:
        raise ValueError("symmetric layer embedding report is missing boundary-compatible layer data")
    boundary_surface = np.asarray(domain.vertices[domain.boundary_loops[0]], dtype=np.float64)
    if has_nonzero_surface_curvature(spec.source_surface):
        closed_xy = np.vstack((boundary_surface[:, :2], boundary_surface[:1, :2]))
        sampled_xy = subdivide_polyline_xy(closed_xy, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)
        heights = np.asarray(surface.height(sampled_xy[:, 0], sampled_xy[:, 1]), dtype=np.float64)
        dz_dx, dz_dy = surface.gradient(sampled_xy[:, 0], sampled_xy[:, 1])
        z_delta = heights - float(surface.z_reference_mm)
        layer_paths = []
        layer_normals = []
        for layer_alpha, layer_base_z in zip(alpha, base_z):
            xyz = np.column_stack((sampled_xy, layer_base_z + layer_alpha * z_delta))
            norms = np.column_stack((-layer_alpha * dz_dx, -layer_alpha * dz_dy, np.ones(len(sampled_xy))))
            norms /= np.linalg.norm(norms, axis=1, keepdims=True)
            layer_paths.append(xyz)
            layer_normals.append(norms)
        return np.asarray(layer_paths, dtype=np.float64), np.asarray(layer_normals, dtype=np.float64)
    boundary_flat = np.array(boundary_surface, copy=True)
    boundary_flat[:, 2] = float(surface.z_reference_mm)
    paths = boundary_flat[None, :, :] + alpha[:, None, None] * (boundary_surface[None, :, :] - boundary_flat[None, :, :])
    paths[:, :, 2] += base_z[:, None]
    closed_paths = np.concatenate((paths, paths[:, :1, :]), axis=1)
    flat_normals = np.zeros_like(closed_paths)
    flat_normals[:, :, 2] = 1.0
    return closed_paths, flat_normals


def _layered_outer_boundary(
    domain: SurfaceMeshDomain,
    orientation: OrientationField,
    spec: ConformalLatticeSpec,
    layer_embedding: LayerEmbedding,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed the rectangular XY boundary with the selected layer schedule."""

    if len(domain.boundary_loops) != 1:
        raise ValueError("rectangular conformal production requires exactly one surface boundary loop")
    surface = height_field_from_spec(spec)
    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    base_z = np.asarray(layer_embedding.report.get("base_z_by_layer_mm"), dtype=np.float64)
    if alpha.shape != (len(layer_embedding.node_positions_xyz),) or base_z.shape != alpha.shape:
        raise ValueError("symmetric layer embedding report is missing boundary-compatible layer data")
    boundary_surface = np.asarray(domain.vertices[domain.boundary_loops[0]], dtype=np.float64)
    if has_nonzero_surface_curvature(spec.source_surface):
        closed_xy = np.vstack((boundary_surface[:, :2], boundary_surface[:1, :2]))
        sampled_xy = subdivide_polyline_xy(closed_xy, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)
        heights = np.asarray(surface.height(sampled_xy[:, 0], sampled_xy[:, 1]), dtype=np.float64)
        dz_dx, dz_dy = surface.gradient(sampled_xy[:, 0], sampled_xy[:, 1])
        z_delta = heights - float(surface.z_reference_mm)
        layer_paths = []
        layer_normals = []
        for layer_alpha, layer_base_z in zip(alpha, base_z):
            xyz = np.column_stack((sampled_xy, layer_base_z + layer_alpha * z_delta))
            norms = np.column_stack((-layer_alpha * dz_dx, -layer_alpha * dz_dy, np.ones(len(sampled_xy))))
            norms /= np.linalg.norm(norms, axis=1, keepdims=True)
            layer_paths.append(xyz)
            layer_normals.append(norms)
        return np.asarray(layer_paths, dtype=np.float64), np.asarray(layer_normals, dtype=np.float64)
    boundary_target_normals = np.asarray(orientation.vertex_normals_xyz[domain.boundary_loops[0]], dtype=np.float64)
    boundary_flat = np.array(boundary_surface, copy=True)
    boundary_flat[:, 2] = float(surface.z_reference_mm)
    paths = boundary_flat[None, :, :] + alpha[:, None, None] * (boundary_surface[None, :, :] - boundary_flat[None, :, :])
    paths[:, :, 2] += base_z[:, None]
    closed_paths = np.concatenate((paths, paths[:, :1, :]), axis=1)
    normals = _symmetric_tool_normals(boundary_target_normals, layer_embedding)
    return closed_paths, np.concatenate((normals, normals[:, :1, :]), axis=1)


def _symmetric_tool_normals(target_normals_xyz: np.ndarray, layer_embedding: LayerEmbedding) -> np.ndarray:
    """Interpolate height-field slopes with the same smoothstep alpha as XYZ."""

    target = np.asarray(target_normals_xyz, dtype=np.float64)
    if target.ndim != 2 or target.shape[1] != 3 or not np.all(np.isfinite(target)):
        raise ValueError("target surface normals must be a finite Nx3 array")
    target = target / np.linalg.norm(target, axis=1, keepdims=True)
    target[target[:, 2] < 0.0] *= -1.0
    if np.any(np.abs(target[:, 2]) <= 1e-9):
        raise ValueError("target surface normals are too close to horizontal for the KUKA height-field ABC convention")
    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    if alpha.shape != (len(layer_embedding.node_positions_xyz),):
        raise ValueError("symmetric layer embedding report is missing alpha_by_layer")
    slope_x = -target[:, 0] / target[:, 2]
    slope_y = -target[:, 1] / target[:, 2]
    normals = np.stack(
        (-alpha[:, None] * slope_x[None, :], -alpha[:, None] * slope_y[None, :], np.ones((len(alpha), len(target)))),
        axis=2,
    )
    return normals / np.linalg.norm(normals, axis=2, keepdims=True)


def _physical_layer_schedule(
    spec: ConformalLatticeSpec,
    requested_count: int | None,
    *,
    physical_layer_height_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    plan_for_continuous_fiber: bool = False,
    resin_only_reference_height_mm: float | None = None,
) -> tuple[int, np.ndarray, dict[str, object]]:
    """Choose the whole-layer stack nearest the requested physical top extent.

    The legacy resin_only_reference_height_mm argument is accepted for API
    compatibility but deliberately cannot override the user's target height.
    """

    final_height = float(spec.part["final_height_mm"])
    nominal_height = float(spec.manufacturing["layer_height_mm"] if physical_layer_height_mm is None else physical_layer_height_mm)
    if not math.isfinite(nominal_height) or nominal_height <= 0.0:
        raise ValueError("physical_layer_height_mm must be positive and finite")
    if plan_for_continuous_fiber:
        if spec.source_provider not in {"double_sine", "planar"}:
            raise ValueError("continuous-fiber stack planning requires a generated rectangular part")
        fiber_height = float(fiber_layer_height_mm if fiber_layer_height_mm is not None else 0.0)
        if not math.isfinite(fiber_height) or fiber_height <= 0.0:
            raise ValueError("fiber_layer_height_mm must be positive and finite when planning continuous fiber")
        # Choose the resin grid exactly as for a resin-only part. Fiber is
        # covered by subsequent resin; it neither consumes height budget nor
        # translates later resin centres. Curved and planar honeycombs share
        # the same interlayer schedule: layer 1 and the top cap stay
        # resin-only, while continuous fiber runs from physical layer 2
        # through the penultimate resin layer.
        count = nearest_resin_layer_count(final_height, nominal_height)
        selected_layers = plan_flat_resin_interlayers(range(count)).after_resin_layer_indices
        if not selected_layers:
            raise ValueError("target final height cannot accommodate the authored continuous-fiber schedule")
        actual_height = count * nominal_height
        if requested_count is not None and requested_count != count:
            raise ValueError("logical_layer_count must match the height-guided continuous-fiber stack plan")
        resin_tops = (np.arange(count, dtype=np.float64) + 1.0) * nominal_height
        return count, resin_tops, {
            "target_final_height_mm": final_height,
            "planned_final_height_mm": actual_height,
            "height_error_mm": actual_height - final_height,
            "resin_layer_count": count,
            "resin_layer_height_mm": nominal_height,
            "fiber_enabled": True,
            "fiber_layer_height_mm": fiber_height,
            "fiber_layer_indices": list(selected_layers),
            "fiber_layer_count": len(selected_layers),
            # Compatibility flag: the source already owns its final resin Z.
            # It does not mean that fiber thickness has been added to resin.
            "resin_z_preplanned_for_fiber": True,
        }

    count = nearest_resin_layer_count(final_height, nominal_height)
    if requested_count is not None and requested_count != count:
        raise ValueError("logical_layer_count must match the rectangular part final_height_mm and active physical layer height")
    tops = (np.arange(count, dtype=np.float64) + 1.0) * nominal_height
    return count, tops, {
        "target_final_height_mm": final_height,
        "planned_final_height_mm": count * nominal_height,
        "height_error_mm": count * nominal_height - final_height,
        "resin_layer_count": count,
        "resin_layer_height_mm": nominal_height,
        "fiber_enabled": False,
        "fiber_layer_count": 0,
        "fiber_layer_indices": [],
        "resin_z_preplanned_for_fiber": False,
    }
