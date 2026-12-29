"""Reserved continuous-fiber layer interfaces for conformal lattices.

The previous honeycomb-chain planner intentionally no longer lives here.  This
module keeps a small, stable boundary for a future fiber-path strategy without
creating fiber geometry or changing any resin trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from .contracts import ConformalLatticeSpec
from .course_optimizer import BoundaryRouter, optimize_block
from .dynamic_extrusion import (
    DEFAULT_FIBER_FILAMENT_DIAMETER_MM,
    DEFAULT_FIBER_LINE_WIDTH_MM,
    DEFAULT_FIBER_OCCUPANCY_FACTOR,
    DEFAULT_MAX_EXTRUSION_RATIO,
    DEFAULT_MIN_EXTRUSION_RATIO,
    DynamicResinExtrusionConfig,
    apply_dynamic_resin_extrusion_to_job,
)
from .layer_embedding import LayerEmbedding
from .path_bridge import ConformalLatticePathGraph, _with_kuka_surface_orientation
from .surface_field import PlanarSurface, height_field_from_source_surface
from ..external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from ..fiber_interlayers import (
    FLAT_RESIN_INTERLAYER_POLICY_SOURCE,
    plan_flat_resin_interlayers,
)
from ..fiber_travel import predict_resin_layer_end_wipe_xy
from ..honeycomb_pathing.planner import _Edge, _minimum_trail_cover


@dataclass(frozen=True, slots=True)
class FiberReinforcementResult:
    """Auditable reservation of future fiber interfaces, with no paths."""

    enabled: bool
    reserved: bool
    resin_layer_indices: tuple[int, ...]
    paths_per_layer: int
    fiber_layer_height_mm: float
    nominal_final_height_mm: float
    total_path_count: int
    report: dict[str, object]


@dataclass(frozen=True, slots=True)
class MixedWallFiberSettings:
    """Deprecated mixed-wall settings retained for compatibility tests."""

    enabled: bool
    first_after_resin_layer_physical: int
    last_after_resin_layer_physical: int
    double_track_offset_mm: float = 1.0


@dataclass(frozen=True, slots=True)
class ContinuousCourseFiberSettings:
    """Runtime-only material settings for the designer's red course plan."""

    enabled: bool
    first_after_resin_layer_physical: int
    last_after_resin_layer_physical: int
    layer_interface_source: str = FLAT_RESIN_INTERLAYER_POLICY_SOURCE
    resin_z_preplanned_for_fiber: bool = False
    planned_resin_layer_indices: tuple[int, ...] = ()
    # Retained only for backwards-compatible caller signatures; dynamic local
    # thickness + fiber-occupancy deduction below replaces the retired 1.2x scale.
    compensate_fiber_gap_extrusion: bool = False
    dynamic_resin_extrusion: bool = True
    fiber_filament_diameter_mm: float | None = DEFAULT_FIBER_FILAMENT_DIAMETER_MM
    fiber_line_width_mm: float = DEFAULT_FIBER_LINE_WIDTH_MM
    fiber_occupancy_factor: float = DEFAULT_FIBER_OCCUPANCY_FACTOR
    min_extrusion_ratio: float = DEFAULT_MIN_EXTRUSION_RATIO
    max_extrusion_ratio: float = DEFAULT_MAX_EXTRUSION_RATIO
    use_surface_normal_thickness: bool = True
    use_stadium_cross_section: bool = True
    use_curvature_volume_correction: bool = True
    deduct_adjacent_resin_overlap: bool = True
    strict_extrusion_bounds: bool = False
    min_travel: bool = True
    initial_start_xy: tuple[float, float] | None = None


def derive_symmetric_curvature_fiber_interfaces(
    layer_embedding: LayerEmbedding,
) -> tuple[int, int]:
    """Derive resin/fiber interfaces using the shared honeycomb interlayer policy.

    Curved and planar honeycombs share the same default placement rule:
    physical layer 1 is resin-only, continuous fiber starts after physical
    resin layer 2 and continues through the penultimate resin layer, and the
    final resin layer stays a resin-only top cap.

    Returned values use the one-based physical resin-layer convention used by
    ``ContinuousCourseFiberSettings``.
    """

    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    if alpha.ndim != 1 or len(alpha) != len(layer_embedding.node_positions_xyz):
        raise ValueError("conformal layer embedding is missing a valid alpha_by_layer schedule")
    first, last, _selected = symmetric_curvature_fiber_schedule(alpha)
    return first, last


def symmetric_curvature_fiber_schedule(
    alpha_by_layer: np.ndarray | tuple[float, ...] | list[float],
) -> tuple[int, int, tuple[int, ...]]:
    """Return the shared honeycomb fiber window and zero-based resin interfaces.

    Curved conformal honeycombs follow the same ``plan_flat_resin_interlayers``
    schedule as planar honeycombs: physical layer 1 is resin-only, continuous
    fiber is placed after physical layer 2 through the penultimate resin layer
    (physical layer ``N - 1``), and the final resin layer acts as the top cap.
    """

    alpha = np.asarray(alpha_by_layer, dtype=np.float64)
    if alpha.ndim != 1 or len(alpha) < 1 or not np.all(np.isfinite(alpha)):
        raise ValueError("conformal layer embedding is missing a valid alpha_by_layer schedule")
    schedule = plan_flat_resin_interlayers(range(len(alpha)))
    window = schedule.physical_interface_window
    if window is None:
        raise ValueError(
            "continuous fiber requires at least 3 resin layers (resin-only first layer, at least one fiber interface, and top resin cap)"
        )
    first_after_resin_layer_physical, last_after_resin_layer_physical = window
    return (
        first_after_resin_layer_physical,
        last_after_resin_layer_physical,
        schedule.after_resin_layer_indices,
    )


def reserve_fiber_layer_interfaces(
    *,
    spec: ConformalLatticeSpec,
    layer_embedding: LayerEmbedding,
) -> FiberReinforcementResult:
    """Validate and retain the selected resin-layer interfaces only.

    No ``F`` material paths are emitted.  In particular this function never
    changes resin Z coordinates, material ordering, Core inputs, or height.
    A subsequent fiber planner can consume ``resin_layer_indices`` through the
    same result contract.
    """

    settings = spec.raw_config.get("fiber_reinforcement")
    if not isinstance(settings, Mapping):
        return _empty_result(spec, "not_configured")

    first_value = settings.get("first_after_resin_layer_physical")
    last_value = settings.get("last_after_resin_layer_physical")
    if first_value is None or last_value is None:
        return _empty_result(spec, "not_configured")
    first_physical = int(first_value)
    last_physical = int(last_value)
    layer_count = len(layer_embedding.node_positions_xyz)
    if first_physical < 1 or last_physical < first_physical:
        raise ValueError("fiber layer interfaces must be ordered positive physical resin layers")
    # This is a non-executing reservation.  A short development coupon must
    # still be sliceable even if its layer count cannot reach the saved
    # research window (for example, the default 2–19 interfaces).  The next
    # real planner owns the top-cap and material-specific feasibility check.
    selected_layers = tuple(
        layer_index
        for layer_index in range(first_physical - 1, last_physical)
        if 0 <= layer_index < max(0, layer_count - 1)
    )
    report: dict[str, object] = {
        "enabled": False,
        "reserved": True,
        "mode": "reserved_future_path_v1",
        "path_generation": "disabled_pending_replacement",
        "resin_layer_index_basis": "zero_based; physical layer = index + 1",
        "after_resin_physical_layers": [first_physical, last_physical],
        "resin_layer_indices": list(selected_layers),
        "active_window_clipped_to_available_resin_layers": last_physical >= layer_count,
        "paths_per_fiber_layer": 0,
        "total_fiber_path_count": 0,
        "automatic_resin_z_raise": False,
        "core_material_paths": "none",
        "nominal_resin_stack_height_mm": float(spec.part.get("final_height_mm", 0.0)),
        "nominal_final_height_mm": float(spec.part.get("final_height_mm", 0.0)),
    }
    return FiberReinforcementResult(
        enabled=False,
        reserved=True,
        resin_layer_indices=selected_layers,
        paths_per_layer=0,
        fiber_layer_height_mm=0.0,
        nominal_final_height_mm=float(spec.part.get("final_height_mm", 0.0)),
        total_path_count=0,
        report=report,
    )


@dataclass(frozen=True, slots=True)
class _MixedWallChainPlan:
    """Layer-invariant honeycomb courses expressed on the planar skeleton.

    A course owns complete honeycomb walls (and their mapping transition
    points), never individual triangle-clipped wall segments.  ``lane_offset``
    is applied only after the complete planar course has been embedded on a
    physical layer.
    """

    node_paths: tuple[tuple[int, ...], ...]
    lane_offsets_mm: tuple[float, ...]
    lane_roles: tuple[str, ...]
    primary_parent_edge_count: int
    secondary_parent_edge_count: int
    primary_wall_selection: str


def apply_mixed_wall_fiber_strategy(
    *,
    source_job: ExternalSourceJob,
    graph: ConformalLatticePathGraph,
    settings: MixedWallFiberSettings,
    fiber_layer_height_mm: float,
    fiber_e_per_mm: float,
) -> FiberReinforcementResult:
    """Use one complete-wall-chain plan for conformal resin and fiber paths.

    The designer owns only the honeycomb skeleton.  At the main-UI process
    boundary this function expands it into the selected mixed-wall layout:
    primary walls get two tangent-plane lanes and the remaining walls get one
    centre lane.  The resin honeycomb and the optional fiber share precisely
    the same course topology.  Fiber is merely emitted on the selected layer
    interfaces and raised by its material thickness.

    The former segment-per-path implementation is intentionally retained below
    as an unused compatibility reference.  It must not be called for a
    conformal job because its triangle-clipped segments cause pathological Core
    start/stop overhead.
    """

    if not np.isfinite(settings.double_track_offset_mm) or settings.double_track_offset_mm <= 0.0:
        raise ValueError("mixed-wall fiber double_track_offset_mm must be positive and finite")
    if any(group.material == "F" for group in source_job.material_paths):
        raise ValueError("conformal source job already contains F material paths")

    chain_plan = _plan_mixed_wall_chains(graph, settings)
    resin_paths_per_layer = _replace_honeycomb_resin_with_mixed_wall_chains(
        source_job,
        graph=graph,
        plan=chain_plan,
    )

    if not settings.enabled:
        height = _source_job_max_z(source_job)
        return FiberReinforcementResult(
            enabled=False,
            reserved=False,
            resin_layer_indices=(),
            paths_per_layer=0,
            fiber_layer_height_mm=0.0,
            nominal_final_height_mm=height,
            total_path_count=0,
            report={
                "enabled": False,
                "reserved": False,
                "mode": "uniform_mixed_wall_chain_v2",
                "configured_in": "main_ui_runtime",
                "reason": "disabled_in_main_ui",
                "primary_wall_selection": chain_plan.primary_wall_selection,
                "primary_axis_source": "automatic_longest_planar_span",
                "resin_path_strategy": "complete_planar_honeycomb_wall_chains_then_conformal_embedding",
                "resin_honeycomb_paths_per_layer": resin_paths_per_layer,
                "paths_per_fiber_layer": 0,
                "total_fiber_path_count": 0,
                "automatic_resin_z_raise": False,
                "core_material_paths": "none",
                "nominal_final_height_mm": height,
            },
        )
    if not np.isfinite(fiber_layer_height_mm) or fiber_layer_height_mm <= 0.0:
        raise ValueError("fiber_layer_height_mm must be positive and finite")
    if not np.isfinite(fiber_e_per_mm) or fiber_e_per_mm <= 0.0:
        raise ValueError("fiber_e_per_mm must be positive and finite")
    if settings.first_after_resin_layer_physical < 1:
        raise ValueError("first fiber interface must follow physical resin layer >= 1")
    if settings.last_after_resin_layer_physical < settings.first_after_resin_layer_physical:
        raise ValueError("last fiber interface must not precede the first")

    resin_layer_indices = sorted({int(group.layer_index) for group in source_job.material_paths if group.material == "R"})
    if not resin_layer_indices:
        raise ValueError("mixed-wall fiber strategy requires resin source paths")
    final_resin_layer = resin_layer_indices[-1]
    selected_layers = tuple(
        physical_layer - 1
        for physical_layer in range(
            settings.first_after_resin_layer_physical,
            settings.last_after_resin_layer_physical + 1,
        )
        if physical_layer - 1 in resin_layer_indices and physical_layer - 1 < final_resin_layer
    )
    if not selected_layers:
        return _empty_result_from_height(
            source_job,
            reason="requested_interfaces_not_available_before_top_resin_cap",
            settings=settings,
        )
    if max(selected_layers) >= len(graph.layer_node_positions_xyz):
        raise ValueError("fiber interface is outside the conformal layer embedding")

    fiber_groups: list[MaterialPaths] = []
    total_length_mm = 0.0
    for layer_index in selected_layers:
        prior_fiber_count = sum(previous < layer_index for previous in selected_layers)
        paths, profiles, length_mm = _render_mixed_wall_chain_paths(
            graph,
            chain_plan,
            layer_index=layer_index,
            e_per_mm=float(fiber_e_per_mm),
            z_offset_mm=prior_fiber_count * float(fiber_layer_height_mm) + float(fiber_layer_height_mm),
        )
        fiber_groups.append(MaterialPaths(layer_index, "F", paths, profiles))
        total_length_mm += length_mm

    _raise_resin_and_travel_z_after_fiber_interfaces(
        source_job,
        selected_layers=selected_layers,
        fiber_layer_height_mm=float(fiber_layer_height_mm),
    )
    source_job.material_paths.extend(fiber_groups)
    source_job.material_paths.sort(key=lambda group: (int(group.layer_index), 0 if group.material == "R" else 1))
    source_job.meta["fiber_reinforcement"] = {
        "enabled": True,
        "mode": "uniform_mixed_wall_chain_v2",
        "configured_in": "main_ui_runtime",
        "primary_axis_source": "automatic_longest_planar_span",
        "double_track_offset_mm": float(settings.double_track_offset_mm),
        "double_track_center_spacing_mm": float(settings.double_track_offset_mm) * 2.0,
        "first_after_resin_layer_physical": settings.first_after_resin_layer_physical,
        "last_after_resin_layer_physical": settings.last_after_resin_layer_physical,
        "layer_interface_source": "design_json_symmetric_nonzero_curvature",
        "active_resin_layer_indices": list(selected_layers),
        "primary_wall_selection": chain_plan.primary_wall_selection,
        "course_semantics": "complete supported honeycomb-wall chains; primary walls double, remaining walls single; no cross-void connector",
        "planar_skeleton_then_surface_embedding": True,
    }
    nominal_resin_height = _source_job_max_z(source_job) - len(selected_layers) * float(fiber_layer_height_mm)
    report: dict[str, object] = {
        "enabled": True,
        "reserved": False,
        "mode": "uniform_mixed_wall_chain_v2",
        "configured_in": "main_ui_runtime",
        "primary_axis_source": "automatic_longest_planar_span",
        "double_track_offset_mm": float(settings.double_track_offset_mm),
        "double_track_center_spacing_mm": float(settings.double_track_offset_mm) * 2.0,
        "after_resin_physical_layers": [settings.first_after_resin_layer_physical, settings.last_after_resin_layer_physical],
        "layer_interface_source": "design_json_symmetric_nonzero_curvature",
        "resin_layer_indices": list(selected_layers),
        "paths_per_fiber_layer": len(chain_plan.node_paths),
        "total_fiber_path_count": len(chain_plan.node_paths) * len(selected_layers),
        "resin_honeycomb_paths_per_layer": resin_paths_per_layer,
        "total_resin_honeycomb_path_count": resin_paths_per_layer * len(resin_layer_indices),
        "primary_parent_wall_count": chain_plan.primary_parent_edge_count,
        "primary_wall_selection": chain_plan.primary_wall_selection,
        "single_secondary_parent_wall_count": chain_plan.secondary_parent_edge_count,
        "total_fiber_length_mm": total_length_mm,
        "fiber_layer_height_mm": float(fiber_layer_height_mm),
        "automatic_resin_z_raise": True,
        "nominal_resin_stack_height_mm": nominal_resin_height,
        "nominal_final_height_mm": _source_job_max_z(source_job),
        "core_material_paths": "F",
        "course_semantics": "complete supported honeycomb-wall chains; no unsupported cross-void connection",
        "resin_path_strategy": "complete_planar_honeycomb_wall_chains_then_conformal_embedding",
        "planar_skeleton_then_surface_embedding": True,
        "junction_template_status": "chain endpoints preserve existing honeycomb junctions; dedicated widened-node template remains pending",
    }
    return FiberReinforcementResult(
        enabled=True,
        reserved=False,
        resin_layer_indices=selected_layers,
        paths_per_layer=len(chain_plan.node_paths),
        fiber_layer_height_mm=float(fiber_layer_height_mm),
        nominal_final_height_mm=float(report["nominal_final_height_mm"]),
        total_path_count=int(report["total_fiber_path_count"]),
        report=report,
    )


def apply_continuous_course_fiber_strategy(
    *,
    source_job: ExternalSourceJob,
    graph: ConformalLatticePathGraph,
    course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...],
    settings: ContinuousCourseFiberSettings,
    fiber_layer_height_mm: float,
    fiber_e_per_mm: float,
    resin_course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...] | None = None,
    resin_course_segment_width_scales_by_layer: tuple[tuple[np.ndarray, ...], ...] | None = None,
    fiber_corner_smoothing_report: Mapping[str, object] | None = None,
) -> FiberReinforcementResult:
    """Replace legacy honeycomb walls with the preview's continuous courses.

    Only the central ``conformal_honeycomb_macro_partition`` material is
    replaced.  The pre-existing rectangular contour, separator walls and grip
    infill remain in their original roles and order.
    """

    if any(group.material == "F" for group in source_job.material_paths):
        raise ValueError("conformal source job already contains F material paths")
    if settings.enabled:
        if not np.isfinite(fiber_layer_height_mm) or fiber_layer_height_mm <= 0.0:
            raise ValueError("fiber_layer_height_mm must be positive and finite")
        if not np.isfinite(fiber_e_per_mm) or fiber_e_per_mm <= 0.0:
            raise ValueError("fiber_e_per_mm must be positive and finite")
        if settings.first_after_resin_layer_physical < 1:
            raise ValueError("first fiber interface must follow physical resin layer >= 1")
        if settings.last_after_resin_layer_physical < settings.first_after_resin_layer_physical:
            raise ValueError("last fiber interface must not precede the first")

    resin_layer_indices = sorted({int(group.layer_index) for group in source_job.material_paths if group.material == "R"})
    selected_layers: tuple[int, ...] = ()
    if settings.enabled:
        if not resin_layer_indices:
            raise ValueError("continuous course fiber strategy requires resin source paths")
        final_resin_layer = resin_layer_indices[-1]
        selected_layers = tuple(
            physical_layer - 1
            for physical_layer in range(settings.first_after_resin_layer_physical, settings.last_after_resin_layer_physical + 1)
            if physical_layer - 1 in resin_layer_indices and physical_layer - 1 < final_resin_layer
        )
        if selected_layers and settings.resin_z_preplanned_for_fiber and settings.planned_resin_layer_indices != selected_layers:
            raise ValueError("height-guided fiber stack plan does not match the configured fiber interfaces")

    resin_courses_effective = (
        resin_course_paths_by_layer
        if resin_course_paths_by_layer is not None
        else course_paths_by_layer
    )
    if not settings.enabled or not selected_layers:
        course_orders: dict[int, list[tuple[int, bool]]] = {}
        min_travel_summary: dict[str, object] = {}
        resin_paths_per_layer = _replace_honeycomb_resin_with_continuous_courses(
            source_job,
            graph=graph,
            course_paths_by_layer=resin_courses_effective,
            course_segment_width_scales_by_layer=resin_course_segment_width_scales_by_layer,
            course_orders=course_orders,
            min_travel=bool(settings.min_travel),
            initial_start_xy=settings.initial_start_xy,
            min_travel_summary=min_travel_summary,
        )
        if not settings.enabled:
            dynamic_report = _apply_dynamic_resin_extrusion_for_graph(
                source_job,
                graph=graph,
                selected_layers=(),
                fiber_enabled=False,
                fiber_layer_height_mm=0.0,
                settings=settings,
            )
            core_processing = source_job.meta.get("core_processing")
            core_processing = dict(core_processing) if isinstance(core_processing, dict) else {}
            has_explicit_skeleton = (
                bool(dynamic_report.get("enabled", False))
                and isinstance(source_job.meta.get("dynamic_resin_geometry_skeleton_masks"), dict)
            )
            req_caps_no_fiber: list[str] = []
            if has_explicit_skeleton:
                req_caps_no_fiber.append("explicit_skeleton_arc_e_v1")
            req_caps_no_fiber.append("resin_coasting")
            core_processing.update(
                {
                    "source_e_profile_mode": "piecewise_preserve_v1",
                    "zero_e_connector_semantics": "print_context_constant_e",
                    "required_core_capabilities": req_caps_no_fiber,
                    "recommended_runtime_workflow": "offline_core_4ms_base_npz_then_upper_local_injector",
                }
            )
            source_job.meta["core_processing"] = core_processing
            height = _height_guided_final_height(source_job)
            return FiberReinforcementResult(
                enabled=False,
                reserved=False,
                resin_layer_indices=(),
                paths_per_layer=0,
                fiber_layer_height_mm=0.0,
                nominal_final_height_mm=height,
                total_path_count=0,
                report={
                    "enabled": False,
                    "reserved": False,
                    "mode": "continuous_course_network_v1",
                    "configured_in": "main_ui_runtime",
                    "reason": "disabled_in_main_ui",
                    "resin_path_strategy": "preview_continuous_courses_then_conformal_embedding",
                    "resin_honeycomb_paths_per_layer": resin_paths_per_layer,
                    "paths_per_fiber_layer": 0,
                    "total_fiber_path_count": 0,
                    "automatic_resin_z_raise": False,
                    "dynamic_resin_extrusion": dynamic_report,
                    "min_travel": min_travel_summary,
                    "post_fiber_resin_extrusion_height": {
                        "enabled": False,
                        "reason": "fiber_disabled",
                        "policy": "dynamic_local_layer_thickness_curvature_and_prepreg_volume_v3",
                    },
                    "core_material_paths": "none",
                    "nominal_final_height_mm": height,
                },
            )
        return _empty_continuous_course_result(source_job, "requested_interfaces_not_available_before_top_resin_cap", settings)

    # Plan resin and fiber layers in true chronological execution order so that:
    # 1. Each fiber layer starts closest to the preceding resin end-wipe pose;
    # 2. Each subsequent resin layer rotates its outer contour seam to the exact
    #    end pose of the previous layer (post-fiber if fiber printed, else post-resin).
    course_orders: dict[int, list[tuple[int, bool]]] = {}
    fiber_groups: list[MaterialPaths] = []
    total_length_mm = 0.0
    work_bounds = _continuous_work_bounds(graph)
    fiber_route_specs: list[tuple[int, list[np.ndarray]]] = []
    fiber_path_roles: dict[str, list[str]] = {}
    fiber_travel_indexes: dict[str, list[int]] = {}
    fiber_opt_reports: dict[str, dict[str, object]] = {}
    r_to_f_jumps: list[float] = []
    selected_set = set(selected_layers)

    def _plan_fiber_for_layer(
        layer_index: int,
        resin_ordered: list[tuple[np.ndarray, np.ndarray, str]],
        boundary_sources: list[np.ndarray],
        resin_course_order: list[tuple[int, bool]],
    ) -> tuple[float, float] | None:
        nonlocal total_length_mm
        if layer_index not in selected_set:
            return None
        layer_courses = _courses_for_layer(course_paths_by_layer, layer_index)
        # Offset fiber strictly along the matching resin layer's unit surface
        # normal so clearance stays exactly ``fiber_layer_height_mm`` on curved
        # slopes, and compute fiber E from the resulting true 3-D surface arc length.
        z_offset = float(fiber_layer_height_mm)
        paths, profiles, length_mm = _render_continuous_courses(
            layer_courses,
            float(fiber_e_per_mm),
            z_offset,
            along_surface_normal=True,
        )
        course_records = [
            (path, profile, "conformal_continuous_course_fragment")
            for path, profile in zip(paths, profiles)
        ]
        router = _continuous_boundary_router(
            work_bounds,
            boundary_sources,
            z_offset_mm=z_offset,
            along_surface_normal=True,
        )
        resin_end_xy = (
            float(resin_ordered[-1][0][-1, 0]),
            float(resin_ordered[-1][0][-1, 1]),
        )
        y_vals = np.concatenate([record[0][:, 1] for record in resin_ordered if len(record[0])])
        layer_y_bounds = (float(y_vals.min()), float(y_vals.max())) if len(y_vals) else None
        wipe_xy = predict_resin_layer_end_wipe_xy(resin_end_xy, layer_y_bounds)

        if settings.min_travel:
            # Core bridges directly at safe height from post-wipe resin pose
            # to the first fiber path start; subsequent fiber transitions stay
            # strictly on the hole-safe boundary network.
            entry_costs = np.array(
                [
                    float(math.hypot(float(p[-1 if d else 0, 0]) - wipe_xy[0], float(p[-1 if d else 0, 1]) - wipe_xy[1]))
                    for p in paths
                    for d in (0, 1)
                ],
                dtype=np.float64,
            )
            visits, f_report = optimize_block(
                paths,
                router,
                allow_any_start=True,
                entry_costs=entry_costs,
            )
            fiber_opt_reports[str(layer_index)] = f_report
        else:
            visits = list(resin_course_order)

        ordered_records = []
        for index, reverse in visits:
            path, profile, role = course_records[index]
            if reverse:
                path, profile = _reverse_deposition_path(path, profile)
            ordered_records.append((path, profile, role))

        f_paths = [path for path, _profile, _role in ordered_records]
        f_profiles = [profile for _path, profile, _role in ordered_records]
        fiber_path_roles[str(layer_index)] = [role for _path, _profile, role in ordered_records]
        fiber_route_specs.append((layer_index, f_paths))
        fiber_groups.append(MaterialPaths(layer_index, "F", f_paths, f_profiles))
        total_length_mm += length_mm
        if f_paths:
            r_to_f_jumps.append(
                float(math.hypot(float(f_paths[0][0, 0]) - wipe_xy[0], float(f_paths[0][0, 1]) - wipe_xy[1]))
            )
            return (float(f_paths[-1][-1, 0]), float(f_paths[-1][-1, 1]))
        return None

    min_travel_summary: dict[str, object] = {}
    resin_paths_per_layer = _replace_honeycomb_resin_with_continuous_courses(
        source_job,
        graph=graph,
        course_paths_by_layer=resin_courses_effective,
        course_segment_width_scales_by_layer=resin_course_segment_width_scales_by_layer,
        course_orders=course_orders,
        min_travel=bool(settings.min_travel),
        initial_start_xy=settings.initial_start_xy,
        after_resin_layer_hook=_plan_fiber_for_layer,
        min_travel_summary=min_travel_summary,
    )
    min_travel_summary["resin_to_fiber_travel_total_mm"] = float(sum(r_to_f_jumps))
    min_travel_summary["resin_to_fiber_travel_max_mm"] = float(max(r_to_f_jumps)) if r_to_f_jumps else 0.0
    min_travel_summary["fiber_layers_optimized"] = len(fiber_opt_reports)

    fiber_paths_by_layer = {
        int(group.layer_index): group.paths
        for group in fiber_groups
        if group.paths
    }
    dynamic_resin_extrusion = _apply_dynamic_resin_extrusion_for_graph(
        source_job,
        graph=graph,
        selected_layers=selected_layers,
        fiber_enabled=True,
        fiber_layer_height_mm=float(fiber_layer_height_mm),
        fiber_e_per_mm=float(fiber_e_per_mm),
        fiber_paths_by_layer=fiber_paths_by_layer,
        settings=settings,
    )
    post_fiber_resin_extrusion = {
        "enabled": bool(dynamic_resin_extrusion.get("enabled", False)),
        "policy": "dynamic_local_layer_thickness_curvature_and_prepreg_volume_v3",
        "resin_layer_height_mm": dynamic_resin_extrusion.get("nominal_resin_layer_height_mm"),
        "fiber_layer_height_mm": float(fiber_layer_height_mm),
        "fiber_filament_diameter_mm": dynamic_resin_extrusion.get("fiber_filament_diameter_mm"),
        "fiber_line_width_mm": float(settings.fiber_line_width_mm),
        "fiber_occupancy_factor": float(settings.fiber_occupancy_factor),
        "fiber_solid_area_mm2": dynamic_resin_extrusion.get("fiber_solid_area_mm2"),
        "fiber_area_deduction_mm2": dynamic_resin_extrusion.get("fiber_area_deduction_mm2"),
        "affected_resin_layer_indices": dynamic_resin_extrusion.get("affected_resin_layer_indices_above_fiber", []),
        "min_local_h_eff_mm": dynamic_resin_extrusion.get("min_local_h_eff_mm"),
        "max_local_h_eff_mm": dynamic_resin_extrusion.get("max_local_h_eff_mm"),
        "min_effective_width_mm": dynamic_resin_extrusion.get("min_effective_width_mm"),
        "max_effective_width_mm": dynamic_resin_extrusion.get("max_effective_width_mm"),
        "min_net_resin_height_mm": dynamic_resin_extrusion.get("min_net_resin_height_mm"),
        "max_net_resin_height_mm": dynamic_resin_extrusion.get("max_net_resin_height_mm"),
        "clamped_segment_count": dynamic_resin_extrusion.get("clamped_segment_count", 0),
    }
    resin_roles_root = source_job.meta.get("path_roles", {}).get("R", {})
    for layer_index, paths in fiber_route_specs:
        resin_group = next(
            (group for group in source_job.material_paths if group.material == "R" and int(group.layer_index) == layer_index),
            None,
        )
        if resin_group is None or not isinstance(resin_roles_root, dict):
            raise ValueError("continuous fiber travel planner is missing its resin surface layer")
        resin_roles = resin_roles_root.get(str(layer_index), [])
        boundary_sources = [
            np.asarray(path, dtype=np.float64)
            for path, role in zip(resin_group.paths, resin_roles)
            if role == "conformal_outer_boundary"
        ]
        if not boundary_sources:
            raise ValueError("continuous fiber travel planner is missing embedded perimeter paths")
        router = _continuous_boundary_router(
            work_bounds,
            boundary_sources,
            z_offset_mm=float(fiber_layer_height_mm),
            along_surface_normal=True,
        )
        connectors = [
            router.route(paths[index - 1][-1], paths[index][0])
            for index in range(1, len(paths))
        ]
        travel_group = next((group for group in source_job.travel_paths if int(group.layer_index) == layer_index), None)
        if travel_group is None:
            travel_group = TravelPaths(layer_index, [])
            source_job.travel_paths.append(travel_group)
        first_connector_index = len(travel_group.paths)
        travel_group.paths.extend(connectors)
        fiber_travel_indexes[str(layer_index)] = list(range(first_connector_index, first_connector_index + len(connectors)))
    source_job.material_paths.extend(fiber_groups)
    source_job.material_paths.sort(key=lambda group: (int(group.layer_index), 0 if group.material == "R" else 1))
    source_job.travel_paths.sort(key=lambda group: int(group.layer_index))
    path_roles = source_job.meta.get("path_roles")
    if not isinstance(path_roles, dict):
        raise ValueError("continuous fiber strategy requires source path-role metadata")
    fiber_roles = path_roles.setdefault("F", {})
    if not isinstance(fiber_roles, dict):
        raise ValueError("continuous fiber strategy requires fiber path roles to be an object")
    for layer_index, paths in fiber_route_specs:
        fiber_roles[str(layer_index)] = fiber_path_roles[str(layer_index)]
    source_job.meta["fiber_travel_path_indexes"] = fiber_travel_indexes
    motion_order = source_job.meta.get("motion_order")
    if isinstance(motion_order, dict):
        for layer_index, paths in fiber_route_specs:
            records = motion_order.setdefault(str(layer_index), [])
            if not isinstance(records, list):
                raise ValueError("continuous fiber travel planner requires list motion-order records")
            for fiber_index in range(len(paths)):
                if fiber_index:
                    records.append({"kind": "fiber_travel", "index": fiber_travel_indexes[str(layer_index)][fiber_index - 1]})
                records.append({"kind": "fiber_deposit", "index": fiber_index})
    continuous_roles = source_job.meta.get("continuous_deposition_roles")
    if isinstance(continuous_roles, dict):
        # Always route conformal honeycomb continuous-fiber courses through
        # Core's shape-preserving FIBER_PRINT POLYLINE sampler (independent of
        # whether Plan A corner smoothing is enabled), so smoothed and baseline
        # raw-polyline runs share identical Core interpolation semantics.
        continuous_roles = dict(continuous_roles)
        continuous_roles["F"] = []
        source_job.meta["continuous_deposition_roles"] = continuous_roles
    core_processing = source_job.meta.get("core_processing")
    if isinstance(core_processing, dict):
        core_processing = dict(core_processing)
    else:
        core_processing = {}
    has_explicit_skeleton = (
        bool(dynamic_resin_extrusion.get("enabled", False))
        and isinstance(source_job.meta.get("dynamic_resin_geometry_skeleton_masks"), dict)
    )
    req_caps_fiber: list[str] = []
    if has_explicit_skeleton:
        req_caps_fiber.append("explicit_skeleton_arc_e_v1")
    req_caps_fiber.extend(
        [
            "fiber_preserve_polyline",
            "fiber_corner_slowdown",
            "resin_coasting",
            "fiber_lead_in_feed",
        ]
    )
    core_processing.update(
        {
            "source_e_profile_mode": "piecewise_preserve_v1",
            "zero_e_connector_semantics": "print_context_constant_e",
            "fiber_geometry_policy": "preserve_polyline",
            "required_core_capabilities": req_caps_fiber,
            "recommended_runtime_workflow": "offline_core_4ms_base_npz_then_upper_local_injector",
        }
    )
    source_job.meta["core_processing"] = core_processing
    source_job.meta["fiber_reinforcement"] = {
        "enabled": True,
        "mode": "continuous_course_network_v1",
        "configured_in": "main_ui_runtime",
        "layer_interface_source": settings.layer_interface_source,
        "active_resin_layer_indices": list(selected_layers),
        "fiber_surface_normal_offset": True,
        "fiber_extrusion_basis": "true_surface_normal_offset_3d_arc_length",
        "core_geometry_policy": "preserve_polyline",
        "course_semantics": "every rectangle-clipped continuous-course fragment is an independent resin/F path with normal Core travel/cut boundaries",
        "planar_skeleton_then_surface_embedding": True,
        **(
            {"corner_smoothing": dict(fiber_corner_smoothing_report)}
            if fiber_corner_smoothing_report is not None
            else {}
        ),
    }
    final_height = _height_guided_final_height(source_job)
    nominal_resin_height = final_height
    fiber_paths_per_layer = resin_paths_per_layer
    if isinstance(source_job.meta.get("course_travel_optimization"), dict):
        source_job.meta["course_travel_optimization"]["fiber_layers"] = fiber_opt_reports
        source_job.meta["course_travel_optimization"]["min_travel"] = dict(min_travel_summary)
    report = {
        "enabled": True,
        "reserved": False,
        "mode": "continuous_course_network_v1",
        "configured_in": "main_ui_runtime",
        "after_resin_physical_layers": [settings.first_after_resin_layer_physical, settings.last_after_resin_layer_physical],
        "layer_interface_source": settings.layer_interface_source,
        "resin_layer_indices": list(selected_layers),
        "paths_per_fiber_layer": fiber_paths_per_layer,
        "total_fiber_path_count": fiber_paths_per_layer * len(selected_layers),
        "resin_honeycomb_paths_per_layer": resin_paths_per_layer,
        "total_resin_honeycomb_path_count": resin_paths_per_layer * len(resin_layer_indices),
        "total_fiber_length_mm": total_length_mm,
        "fiber_layer_height_mm": float(fiber_layer_height_mm),
        "automatic_resin_z_raise": False,
        "resin_z_preplanned_for_fiber": bool(settings.resin_z_preplanned_for_fiber),
        "dynamic_resin_extrusion": dynamic_resin_extrusion,
        "min_travel": min_travel_summary,
        "post_fiber_resin_extrusion_height": post_fiber_resin_extrusion,
        "nominal_resin_stack_height_mm": nominal_resin_height,
        "nominal_final_height_mm": final_height,
        "core_material_paths": "F",
        "course_semantics": "every rectangle-clipped continuous-course fragment is an independent resin/F path with normal Core travel/cut boundaries",
        "resin_path_strategy": "preview_continuous_courses_then_conformal_embedding",
        "planar_skeleton_then_surface_embedding": True,
        **(
            {"fiber_corner_smoothing": dict(fiber_corner_smoothing_report)}
            if fiber_corner_smoothing_report is not None
            else {}
        ),
    }
    return FiberReinforcementResult(
        enabled=True,
        reserved=False,
        resin_layer_indices=selected_layers,
        paths_per_layer=fiber_paths_per_layer,
        fiber_layer_height_mm=float(fiber_layer_height_mm),
        nominal_final_height_mm=final_height,
        total_path_count=int(report["total_fiber_path_count"]),
        report=report,
    )


def _apply_mixed_wall_segment_strategy_legacy(
    *,
    source_job: ExternalSourceJob,
    graph: ConformalLatticePathGraph,
    settings: MixedWallFiberSettings,
    fiber_layer_height_mm: float,
    fiber_e_per_mm: float,
) -> FiberReinforcementResult:
    """Append supported mixed-wall F paths without changing lattice geometry.

    The design graph remains the sole source of resin walls.  This process-side
    adapter classifies straight honeycomb walls in the UI-selected global axis:
    those walls receive two tangent-plane lanes at ``±offset``; all oblique
    walls receive one centre lane.  Each course follows an existing resin edge.
    It intentionally never creates a fictitious connector across a cell void.
    """

    if not settings.enabled:
        return _empty_result_from_height(
            source_job,
            reason="disabled_in_main_ui",
            settings=settings,
        )
    if not np.isfinite(fiber_layer_height_mm) or fiber_layer_height_mm <= 0.0:
        raise ValueError("fiber_layer_height_mm must be positive and finite")
    if not np.isfinite(fiber_e_per_mm) or fiber_e_per_mm <= 0.0:
        raise ValueError("fiber_e_per_mm must be positive and finite")
    if settings.first_after_resin_layer_physical < 1:
        raise ValueError("first fiber interface must follow physical resin layer >= 1")
    if settings.last_after_resin_layer_physical < settings.first_after_resin_layer_physical:
        raise ValueError("last fiber interface must not precede the first")
    if not np.isfinite(settings.double_track_offset_mm) or settings.double_track_offset_mm <= 0.0:
        raise ValueError("mixed-wall fiber double_track_offset_mm must be positive and finite")
    if any(group.material == "F" for group in source_job.material_paths):
        raise ValueError("conformal source job already contains F material paths")

    resin_layer_indices = sorted({int(group.layer_index) for group in source_job.material_paths if group.material == "R"})
    if not resin_layer_indices:
        raise ValueError("mixed-wall fiber strategy requires resin source paths")
    final_resin_layer = resin_layer_indices[-1]
    selected_layers = tuple(
        physical_layer - 1
        for physical_layer in range(
            settings.first_after_resin_layer_physical,
            settings.last_after_resin_layer_physical + 1,
        )
        if physical_layer - 1 in resin_layer_indices and physical_layer - 1 < final_resin_layer
    )
    if not selected_layers:
        return _empty_result_from_height(
            source_job,
            reason="requested_interfaces_not_available_before_top_resin_cap",
            settings=settings,
        )
    if max(selected_layers) >= len(graph.layer_node_positions_xyz):
        raise ValueError("fiber interface is outside the conformal layer embedding")

    reference_positions = np.asarray(graph.layer_node_positions_xyz[0], dtype=np.float64)
    axis_index = _automatic_primary_axis(reference_positions)
    edge_nodes = np.asarray(graph.edge_node_ids, dtype=np.int64)
    primary_mask, primary_selection = _primary_wall_mask(reference_positions, edge_nodes, axis_index)
    if not bool(np.any(primary_mask)):
        raise ValueError("no honeycomb walls were found along the automatically selected primary span")

    fiber_groups: list[MaterialPaths] = []
    paths_per_layer = 0
    primary_edge_count = int(np.count_nonzero(primary_mask))
    oblique_edge_count = int(len(edge_nodes) - primary_edge_count)
    total_length_mm = 0.0
    for layer_index in selected_layers:
        prior_fiber_count = sum(previous < layer_index for previous in selected_layers)
        xyz = np.asarray(graph.layer_node_positions_xyz[layer_index], dtype=np.float64)
        normals = np.asarray(graph.layer_tool_normals_xyz[layer_index], dtype=np.float64)
        layer_paths: list[np.ndarray] = []
        layer_extrusion: list[np.ndarray] = []
        for edge_index, (first, second) in enumerate(edge_nodes):
            points = np.vstack((xyz[first], xyz[second]))
            point_normals = np.vstack((normals[first], normals[second]))
            if primary_mask[edge_index]:
                for side in (-1.0, 1.0):
                    offset_points = _offset_edge_in_surface_tangent(
                        points,
                        point_normals,
                        side * float(settings.double_track_offset_mm),
                    )
                    offset_points[:, 2] += prior_fiber_count * fiber_layer_height_mm + fiber_layer_height_mm
                    length_mm = float(np.linalg.norm(offset_points[1] - offset_points[0]))
                    layer_paths.append(_with_kuka_surface_orientation(offset_points, point_normals))
                    layer_extrusion.append(np.asarray((0.0, length_mm * fiber_e_per_mm), dtype=np.float64))
                    total_length_mm += length_mm
            else:
                centre_points = np.array(points, copy=True)
                centre_points[:, 2] += prior_fiber_count * fiber_layer_height_mm + fiber_layer_height_mm
                length_mm = float(np.linalg.norm(centre_points[1] - centre_points[0]))
                layer_paths.append(_with_kuka_surface_orientation(centre_points, point_normals))
                layer_extrusion.append(np.asarray((0.0, length_mm * fiber_e_per_mm), dtype=np.float64))
                total_length_mm += length_mm
        fiber_groups.append(MaterialPaths(layer_index, "F", layer_paths, layer_extrusion))
        paths_per_layer = len(layer_paths)

    _raise_resin_and_travel_z_after_fiber_interfaces(
        source_job,
        selected_layers=selected_layers,
        fiber_layer_height_mm=float(fiber_layer_height_mm),
    )
    source_job.material_paths.extend(fiber_groups)
    source_job.material_paths.sort(key=lambda group: (int(group.layer_index), 0 if group.material == "R" else 1))
    source_job.meta["fiber_reinforcement"] = {
        "enabled": True,
        "mode": "uniform_mixed_wall_v1",
        "configured_in": "main_ui_runtime",
        "primary_axis_source": "automatic_longest_planar_span",
        "double_track_offset_mm": float(settings.double_track_offset_mm),
        "double_track_center_spacing_mm": float(settings.double_track_offset_mm) * 2.0,
        "first_after_resin_layer_physical": settings.first_after_resin_layer_physical,
        "last_after_resin_layer_physical": settings.last_after_resin_layer_physical,
        "layer_interface_source": "design_json_symmetric_nonzero_curvature",
        "active_resin_layer_indices": list(selected_layers),
        "primary_wall_selection": primary_selection,
        "course_semantics": "supported edge courses; primary walls double, oblique walls single; no cross-void connector",
    }
    nominal_resin_height = _source_job_max_z(source_job) - len(selected_layers) * float(fiber_layer_height_mm)
    report: dict[str, object] = {
        "enabled": True,
        "reserved": False,
        "mode": "uniform_mixed_wall_v1",
        "configured_in": "main_ui_runtime",
        "primary_axis_source": "automatic_longest_planar_span",
        "double_track_offset_mm": float(settings.double_track_offset_mm),
        "double_track_center_spacing_mm": float(settings.double_track_offset_mm) * 2.0,
        "after_resin_physical_layers": [settings.first_after_resin_layer_physical, settings.last_after_resin_layer_physical],
        "layer_interface_source": "design_json_symmetric_nonzero_curvature",
        "resin_layer_indices": list(selected_layers),
        "paths_per_fiber_layer": paths_per_layer,
        "total_fiber_path_count": paths_per_layer * len(selected_layers),
        "primary_wall_edge_count": primary_edge_count,
        "primary_wall_selection": primary_selection,
        "single_oblique_wall_edge_count": oblique_edge_count,
        "total_fiber_length_mm": total_length_mm,
        "fiber_layer_height_mm": float(fiber_layer_height_mm),
        "automatic_resin_z_raise": True,
        "nominal_resin_stack_height_mm": nominal_resin_height,
        "nominal_final_height_mm": _source_job_max_z(source_job),
        "core_material_paths": "F",
        "course_semantics": "individual supported honeycomb edge courses; no unsupported cross-void connection",
        "junction_template_status": "pending_dedicated_node-template planner",
    }
    return FiberReinforcementResult(
        enabled=True,
        reserved=False,
        resin_layer_indices=selected_layers,
        paths_per_layer=paths_per_layer,
        fiber_layer_height_mm=float(fiber_layer_height_mm),
        nominal_final_height_mm=float(report["nominal_final_height_mm"]),
        total_path_count=int(report["total_fiber_path_count"]),
        report=report,
    )


def _plan_mixed_wall_chains(
    graph: ConformalLatticePathGraph,
    settings: MixedWallFiberSettings,
) -> _MixedWallChainPlan:
    """Restore complete planar honeycomb walls and cover them with courses."""

    parent_paths = _complete_parent_wall_node_paths(graph)
    reference_positions = np.asarray(graph.layer_node_positions_xyz[0], dtype=np.float64)
    parent_ids = tuple(sorted(parent_paths))
    endpoint_pairs = np.asarray(
        [[parent_paths[parent][0], parent_paths[parent][-1]] for parent in parent_ids],
        dtype=np.int64,
    )
    axis_index = _automatic_primary_axis(reference_positions)
    primary_mask, selection = _primary_wall_mask(reference_positions, endpoint_pairs, axis_index)
    if not bool(np.any(primary_mask)):
        raise ValueError("no honeycomb walls were found along the automatically selected primary span")

    primary_ids = tuple(parent for parent, is_primary in zip(parent_ids, primary_mask) if is_primary)
    secondary_ids = tuple(parent for parent, is_primary in zip(parent_ids, primary_mask) if not is_primary)
    primary_chains = _cover_parent_walls_with_complete_chains(parent_paths, primary_ids)
    secondary_chains = _cover_parent_walls_with_complete_chains(parent_paths, secondary_ids)
    node_paths: list[tuple[int, ...]] = []
    lane_offsets: list[float] = []
    lane_roles: list[str] = []
    # Do not add a centre track to a primary wall: its two ±1 mm courses are
    # the two tracks of the mixed wall.  Secondary walls stay as one centre
    # course.  This matches the reference uniform-mixed-wall topology.
    for chain in primary_chains:
        for offset in (-float(settings.double_track_offset_mm), float(settings.double_track_offset_mm)):
            node_paths.append(chain)
            lane_offsets.append(offset)
            lane_roles.append("double_primary_honeycomb_wall_chain")
    for chain in secondary_chains:
        node_paths.append(chain)
        lane_offsets.append(0.0)
        lane_roles.append("single_secondary_honeycomb_wall_chain")
    if not node_paths:
        raise ValueError("mixed-wall chain planner found no complete honeycomb courses")
    return _MixedWallChainPlan(
        node_paths=tuple(node_paths),
        lane_offsets_mm=tuple(lane_offsets),
        lane_roles=tuple(lane_roles),
        primary_parent_edge_count=len(primary_ids),
        secondary_parent_edge_count=len(secondary_ids),
        primary_wall_selection=selection,
    )


def _complete_parent_wall_node_paths(graph: ConformalLatticePathGraph) -> dict[int, tuple[int, ...]]:
    """Join triangle-clipped segments back into their original planar wall.

    ``edge_parent_id`` is assigned before an abstract honeycomb wall crosses
    surface triangles.  Rejoining by this identifier retains every mapping
    transition node in order, yet prevents those transitions from becoming
    artificial fiber/path starts.
    """

    edge_nodes = np.asarray(graph.edge_node_ids, dtype=np.int64)
    parent_ids = np.asarray(graph.edge_parent_id, dtype=np.int64)
    grouped: dict[int, list[tuple[int, int]]] = {}
    for (first, second), parent in zip(edge_nodes, parent_ids):
        grouped.setdefault(int(parent), []).append((int(first), int(second)))
    result: dict[int, tuple[int, ...]] = {}
    for parent, segments in grouped.items():
        adjacency: dict[int, list[tuple[int, int]]] = {}
        for segment_index, (first, second) in enumerate(segments):
            adjacency.setdefault(first, []).append((second, segment_index))
            adjacency.setdefault(second, []).append((first, segment_index))
        endpoints = sorted(node for node, entries in adjacency.items() if len(entries) == 1)
        if len(endpoints) != 2 or any(len(entries) > 2 for entries in adjacency.values()):
            raise ValueError("a conformal honeycomb parent wall must be a single non-branching mapped chain")
        nodes = [endpoints[0]]
        used: set[int] = set()
        previous: int | None = None
        current = endpoints[0]
        while True:
            choices = [(other, segment) for other, segment in adjacency[current] if segment not in used]
            if not choices:
                break
            other, segment = min(choices, key=lambda item: (item[0], item[1]))
            used.add(segment)
            nodes.append(other)
            previous, current = current, other
            if previous == current:
                raise ValueError("conformal honeycomb parent wall contains a zero-length segment")
        if len(used) != len(segments) or nodes[-1] != endpoints[1]:
            raise ValueError("failed to reconstruct a complete conformal honeycomb parent wall")
        result[parent] = tuple(nodes)
    return result


def _cover_parent_walls_with_complete_chains(
    parent_paths: Mapping[int, tuple[int, ...]],
    parent_ids: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Create an exact, no-cross-void trail cover from full honeycomb walls."""

    if not parent_ids:
        return ()
    parent_by_endpoint: dict[frozenset[int], int] = {}
    graph_edges: list[_Edge] = []
    for parent in parent_ids:
        nodes = parent_paths[parent]
        first, second = nodes[0], nodes[-1]
        key = frozenset((first, second))
        if len(key) != 2 or key in parent_by_endpoint:
            raise ValueError("complete honeycomb parent walls must have unique non-zero endpoint pairs")
        parent_by_endpoint[key] = parent
        graph_edges.append(_Edge((float(first), 0.0), (float(second), 0.0), 1.0))

    result: list[tuple[int, ...]] = []
    for raw_trail in _minimum_trail_cover(graph_edges):
        endpoints = [int(round(point[0])) for point in raw_trail]
        if len(endpoints) < 2:
            continue
        nodes: list[int] = []
        for first, second in zip(endpoints, endpoints[1:]):
            parent = parent_by_endpoint.get(frozenset((first, second)))
            if parent is None:
                raise ValueError("parent-wall trail cover introduced a non-honeycomb connector")
            wall = list(parent_paths[parent])
            if wall[0] != first:
                wall.reverse()
            if wall[0] != first or wall[-1] != second:
                raise ValueError("parent-wall trail orientation does not match its complete wall endpoints")
            nodes.extend(wall if not nodes else wall[1:])
        if len(nodes) >= 2:
            result.append(tuple(nodes))
    if not result:
        raise ValueError("complete honeycomb parent-wall cover produced no paths")
    return tuple(result)


def _render_mixed_wall_chain_paths(
    graph: ConformalLatticePathGraph,
    plan: _MixedWallChainPlan,
    *,
    layer_index: int,
    e_per_mm: float,
    z_offset_mm: float,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Embed a layer-invariant wall skeleton and create physical E profiles."""

    positions = np.asarray(graph.layer_node_positions_xyz[layer_index], dtype=np.float64)
    tool_normals = np.asarray(graph.layer_tool_normals_xyz[layer_index], dtype=np.float64)
    paths: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    total_length_mm = 0.0
    for nodes, lateral_offset in zip(plan.node_paths, plan.lane_offsets_mm):
        node_ids = np.asarray(nodes, dtype=np.int64)
        points = np.array(positions[node_ids], copy=True)
        normals = np.asarray(tool_normals[node_ids], dtype=np.float64)
        if abs(lateral_offset) > 1e-12:
            points = _offset_chain_in_surface_tangent(points, normals, lateral_offset)
        points[:, 2] += z_offset_mm
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(lengths <= 1e-9):
            raise ValueError("complete honeycomb wall chain contains a zero-length mapped segment")
        profiles.append(np.concatenate(([0.0], np.cumsum(lengths * float(e_per_mm)))))
        paths.append(_with_kuka_surface_orientation(points, normals))
        total_length_mm += float(np.sum(lengths))
    return paths, profiles, total_length_mm


def _offset_chain_in_surface_tangent(points: np.ndarray, normals: np.ndarray, offset_mm: float) -> np.ndarray:
    """Offset a complete chain smoothly without splitting it at mesh borders."""

    result = np.empty_like(points)
    for index, point in enumerate(points):
        before = points[max(0, index - 1)]
        after = points[min(len(points) - 1, index + 1)]
        tangent = after - before
        tangent_length = float(np.linalg.norm(tangent))
        lateral = np.cross(normals[index], tangent / tangent_length) if tangent_length > 1e-12 else np.zeros(3)
        lateral_length = float(np.linalg.norm(lateral))
        result[index] = point if lateral_length <= 1e-12 else point + offset_mm * lateral / lateral_length
    return result


def _courses_for_layer(
    course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...],
    layer_index: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    if layer_index < 0 or layer_index >= len(course_paths_by_layer):
        raise ValueError("continuous course paths are missing a physical resin layer")
    courses = course_paths_by_layer[layer_index]
    if not courses:
        raise ValueError("continuous course plan has no printable paths for a physical resin layer")
    return courses


def _render_continuous_courses(
    courses: tuple[tuple[np.ndarray, np.ndarray], ...],
    e_per_mm: float,
    z_offset_mm: float,
    *,
    along_surface_normal: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    paths: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    total_length = 0.0
    for points_xyz, normals_xyz in courses:
        points = np.asarray(points_xyz, dtype=np.float64).copy()
        normals = np.asarray(normals_xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape or len(points) < 2:
            raise ValueError("continuous course embedding must provide matching Nx3 points/normals")
        norm_len = np.linalg.norm(normals, axis=1, keepdims=True)
        if np.any(norm_len <= 1e-12):
            raise ValueError("continuous course embedding contains a zero-length surface normal")
        unit_normals = normals / norm_len
        if abs(float(z_offset_mm)) > 0.0:
            if along_surface_normal:
                points = points + float(z_offset_mm) * unit_normals
            else:
                points[:, 2] += float(z_offset_mm)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        paths.append(_with_kuka_surface_orientation(points, unit_normals))
        profiles.append(np.concatenate(([0.0], np.cumsum(lengths * e_per_mm))))
        total_length += float(lengths.sum())
    return paths, profiles, total_length


def _reverse_deposition_path(path: np.ndarray, profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reverse a path while retaining its zero-based cumulative-E meaning."""
    reversed_path = np.asarray(path, dtype=np.float64)[::-1].copy()
    values = np.asarray(profile, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(reversed_path):
        raise ValueError("continuous-course path/profile lengths must match")
    return reversed_path, values[-1] - values[::-1]


def _orient_record_from_current(
    record: tuple[np.ndarray, np.ndarray, str],
    current_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    path, profile, role = record
    if len(path) < 2:
        raise ValueError("continuous-course travel planner received a one-point deposition path")
    if np.linalg.norm(path[-1, :2] - current_xy) < np.linalg.norm(path[0, :2] - current_xy):
        reversed_path, reversed_profile = _reverse_deposition_path(path, profile)
        return reversed_path, reversed_profile, role
    return path, profile, role


def _split_course_boundary_groups(
    records: list[tuple[np.ndarray, np.ndarray, str]],
) -> tuple[list[tuple[np.ndarray, np.ndarray, str]], list[tuple[np.ndarray, np.ndarray, str]], list[tuple[np.ndarray, np.ndarray, str]]]:
    """Separate lower/upper clipped fragments from through-course fragments."""
    endpoint_y = np.asarray([point[1] for path, _profile, _role in records for point in (path[0], path[-1])])
    if endpoint_y.size == 0:
        return [], [], []
    lower_y = float(endpoint_y.min())
    upper_y = float(endpoint_y.max())
    tolerance = 1e-6
    lower = [record for record in records if np.all(np.abs(record[0][[0, -1], 1] - lower_y) <= tolerance)]
    upper = [record for record in records if np.all(np.abs(record[0][[0, -1], 1] - upper_y) <= tolerance)]
    boundary_ids = {id(record) for record in [*lower, *upper]}
    middle = [record for record in records if id(record) not in boundary_ids]
    return lower, middle, upper


def _append_oriented_records(
    target: list[tuple[np.ndarray, np.ndarray, str]],
    records: list[tuple[np.ndarray, np.ndarray, str]],
    current_xy: np.ndarray,
) -> np.ndarray:
    for record in records:
        oriented = _orient_record_from_current(record, current_xy)
        target.append(oriented)
        current_xy = oriented[0][-1, :2]
    return current_xy


def _continuous_course_sequence(
    records: list[tuple[np.ndarray, np.ndarray, str]],
    *,
    current_xy: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray, str]], list[tuple[np.ndarray, np.ndarray, str]], list[tuple[np.ndarray, np.ndarray, str]]]:
    """Return lower, central and upper course visits in safe serpentine order."""
    lower, middle, upper = _split_course_boundary_groups(records)
    lower.sort(key=lambda record: float(np.mean(record[0][:, 0])))
    middle.sort(key=lambda record: float(np.mean(record[0][:, 1])))
    lower_ordered: list[tuple[np.ndarray, np.ndarray, str]] = []
    current_xy = _append_oriented_records(lower_ordered, lower, current_xy)
    middle_ordered: list[tuple[np.ndarray, np.ndarray, str]] = []
    current_xy = _append_oriented_records(middle_ordered, middle, current_xy)
    # After central serpentine courses, begin at the nearer upper fragment and
    # continue outward.  This keeps every connector on a rectangle boundary.
    upper.sort(
        key=lambda record: float(np.mean(record[0][:, 0])),
        reverse=bool(upper and current_xy[0] >= np.mean([np.mean(record[0][:, 0]) for record in upper])),
    )
    upper_ordered: list[tuple[np.ndarray, np.ndarray, str]] = []
    _append_oriented_records(upper_ordered, upper, current_xy)
    return lower_ordered, middle_ordered, upper_ordered


def _continuous_work_bounds(graph: ConformalLatticePathGraph) -> tuple[float, float, float, float]:
    config = graph.metadata.get("config", {})
    additional = config.get("additional", {}) if isinstance(config, Mapping) else {}
    part = additional.get("part", {}) if isinstance(additional, Mapping) else {}
    try:
        length = float(part["length_mm"])
        width = float(part["width_mm"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("continuous-course travel planner is missing rectangular part metadata") from error
    if not (length > 0.0 and width > 0.0):
        raise ValueError("continuous-course travel planner received invalid work bounds")
    return 0.0, 0.0, length, width


def _corner_start_outer_record(record):
    """Rotate a rectangular closed contour to its lower-left authored corner.

    Keep every XYZABC sample and its segment extrusion. This is local to
    continuous honeycomb; the shared mesh and other slicing paths are untouched.
    """
    path, profile, role = record
    if len(path) < 4 or not np.allclose(path[0], path[-1], rtol=0.0, atol=1e-8):
        raise ValueError("honeycomb outer contour must be a closed XYZABC path")
    vertices = path[:-1]
    corner = vertices[:, :2].min(axis=0)
    matches = np.flatnonzero(np.all(np.isclose(vertices[:, :2], corner, rtol=0.0, atol=1e-7), axis=1))
    if not len(matches):
        raise ValueError("honeycomb outer contour is missing its lower-left corner")
    start = int(matches[0])
    if start == 0:
        return record
    rotated = np.concatenate((vertices[start:], vertices[:start], vertices[start:start + 1]))
    increments = np.diff(profile)
    rotated_e = np.r_[profile[0], profile[0] + np.cumsum(np.r_[increments[start:], increments[:start]])]
    return rotated, rotated_e, role


def _rotate_closed_record_to_target(
    record: tuple[np.ndarray, np.ndarray, str],
    target_xy: tuple[float, float] | np.ndarray,
    *,
    allow_planar_edge_split: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Rotate a closed XYZABC deposition ring to start nearest ``target_xy``.

    Preserves exact 3-D path geometry, per-segment orientation, and cumulative
    extrusion ``E``.  On sparse planar straight edges (constant Z and ABC),
    projects ``target_xy`` onto the closest edge so inter-layer jumps drop to
    near-zero without waiting for a distant corner vertex.
    """
    path, profile, role = record
    if len(path) < 4 or not np.allclose(path[0], path[-1], rtol=0.0, atol=1e-8):
        raise ValueError("closed deposition record must have matching start and end poses")
    vertices = path[:-1]
    increments = np.diff(profile)
    tx, ty = float(target_xy[0]), float(target_xy[1])
    v_dists = np.hypot(vertices[:, 0] - tx, vertices[:, 1] - ty)
    best_v_idx = int(np.argmin(v_dists))
    best_v_dist = float(v_dists[best_v_idx])

    if allow_planar_edge_split and best_v_dist > 1.0:
        m = len(vertices)
        best_edge: tuple[float, int, float] | None = None
        for idx in range(m):
            nxt = (idx + 1) % m
            a = vertices[idx]
            b = vertices[nxt]
            # Split only flat, constant-orientation straight edges (planar borders).
            if abs(float(a[2] - b[2])) > 1e-9 or not np.allclose(a[3:], b[3:], rtol=0.0, atol=1e-8):
                continue
            dx = float(b[0] - a[0])
            dy = float(b[1] - a[1])
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq <= 4.0:
                continue
            t = max(0.0, min(1.0, ((tx - float(a[0])) * dx + (ty - float(a[1])) * dy) / seg_len_sq))
            seg_len = math.sqrt(seg_len_sq)
            if t * seg_len <= 0.1 or (1.0 - t) * seg_len <= 0.1:
                continue
            px = float(a[0]) + t * dx
            py = float(a[1]) + t * dy
            dist = math.hypot(px - tx, py - ty)
            if dist + 1e-6 < best_v_dist and (best_edge is None or dist < best_edge[0]):
                best_edge = (dist, idx, t)
        if best_edge is not None:
            _dist, e_idx, t = best_edge
            nxt = (e_idx + 1) % m
            split_pose = (1.0 - t) * vertices[e_idx] + t * vertices[nxt]
            de = float(increments[e_idx])
            de_first = de * t
            de_second = de - de_first
            tail_verts = vertices[nxt:] if nxt > 0 else np.empty((0, path.shape[1]), dtype=path.dtype)
            head_verts = vertices[: e_idx + 1] if nxt > 0 else vertices[:m]
            rotated = np.vstack((split_pose[None, :], tail_verts, head_verts, split_pose[None, :]))
            tail_inc = increments[nxt:] if nxt > 0 else np.empty((0,), dtype=increments.dtype)
            head_inc = increments[:e_idx]
            rotated_inc = np.concatenate(([de_second], tail_inc, head_inc, [de_first]))
            rotated_e = np.r_[profile[0], profile[0] + np.cumsum(rotated_inc)]
            return rotated, rotated_e, role

    if best_v_idx == 0:
        return record
    rotated = np.concatenate((vertices[best_v_idx:], vertices[:best_v_idx], vertices[best_v_idx : best_v_idx + 1]))
    rotated_e = np.r_[profile[0], profile[0] + np.cumsum(np.r_[increments[best_v_idx:], increments[:best_v_idx]])]
    return rotated, rotated_e, role


def _order_resin_records_for_continuous_courses(
    retained: list[tuple[np.ndarray, np.ndarray, str]],
    courses: list[tuple[np.ndarray, np.ndarray, str]],
    *,
    entry_xy: tuple[float, float] | None = None,
    min_travel: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Order brim, outer contour, and course fragments for minimum travel."""
    brims = [record for record in retained if record[2] == "brim"]
    raw_outer = [record for record in retained if record[2] == "conformal_outer_boundary"]
    known = {id(record) for record in [*brims, *raw_outer]}
    other = [record for record in retained if id(record) not in known]

    result: list[tuple[np.ndarray, np.ndarray, str]] = []
    current_xy = (
        np.asarray(entry_xy, dtype=np.float64)
        if entry_xy is not None
        else np.asarray([0.0, 0.0], dtype=np.float64)
    )
    if brims:
        # Brim always prints before the part outer contour.
        remaining_brims = list(brims)
        while remaining_brims:
            if min_travel and entry_xy is not None:
                best_idx = 0
                best_rec = remaining_brims[0]
                best_dist = float("inf")
                for b_idx, rec in enumerate(remaining_brims):
                    p, _e, _r = rec
                    if len(p) >= 4 and np.allclose(p[0], p[-1], rtol=0.0, atol=1e-8):
                        cand = _rotate_closed_record_to_target(rec, current_xy, allow_planar_edge_split=False)
                        dist = float(np.linalg.norm(cand[0][0, :2] - current_xy))
                    else:
                        cand = rec
                        dist = float(np.linalg.norm(cand[0][0, :2] - current_xy))
                    if dist < best_dist - 1e-9:
                        best_dist = dist
                        best_idx = b_idx
                        best_rec = cand
                remaining_brims.pop(best_idx)
                result.append(best_rec)
                current_xy = np.asarray(best_rec[0][-1, :2], dtype=np.float64)
            else:
                rec = remaining_brims.pop(0)
                result.append(rec)
                current_xy = np.asarray(rec[0][-1, :2], dtype=np.float64)

    outer = [
        _rotate_closed_record_to_target(record, current_xy)
        if (min_travel and (entry_xy is not None or brims))
        else _corner_start_outer_record(record)
        for record in raw_outer
    ]
    current_xy = _append_oriented_records(result, outer, current_xy)
    current_xy = _append_oriented_records(result, other, current_xy)

    lower, middle, upper = _continuous_course_sequence(courses, current_xy=current_xy)
    current_xy = _append_oriented_records(result, lower, current_xy)
    current_xy = _append_oriented_records(result, middle, current_xy)
    _append_oriented_records(result, upper, current_xy)
    return result


def _boundary_candidates(point_xy: np.ndarray, bounds: tuple[float, float, float, float]) -> list[tuple[float, np.ndarray]]:
    left, lower, right, upper = bounds
    width = right - left
    height = upper - lower
    bottom_x = min(right, max(left, float(point_xy[0])))
    right_y = min(upper, max(lower, float(point_xy[1])))
    top_x = bottom_x
    left_y = right_y
    return [
        (bottom_x - left, np.asarray([bottom_x, lower], dtype=np.float64)),
        (width + right_y - lower, np.asarray([right, right_y], dtype=np.float64)),
        (width + height + right - top_x, np.asarray([top_x, upper], dtype=np.float64)),
        (2.0 * width + height + upper - left_y, np.asarray([left, left_y], dtype=np.float64)),
    ]


def _perimeter_point(parameter: float, bounds: tuple[float, float, float, float]) -> np.ndarray:
    left, lower, right, upper = bounds
    width = right - left
    height = upper - lower
    perimeter = 2.0 * (width + height)
    value = parameter % perimeter
    if value <= width:
        return np.asarray([left + value, lower], dtype=np.float64)
    if value <= width + height:
        return np.asarray([right, lower + value - width], dtype=np.float64)
    if value <= 2.0 * width + height:
        return np.asarray([right - (value - width - height), upper], dtype=np.float64)
    return np.asarray([left, upper - (value - 2.0 * width - height)], dtype=np.float64)


def _perimeter_route(start_parameter: float, end_parameter: float, bounds: tuple[float, float, float, float], forward: bool) -> list[np.ndarray]:
    left, lower, right, upper = bounds
    del left, lower
    width = right - bounds[0]
    height = upper - bounds[1]
    perimeter = 2.0 * (width + height)
    if forward:
        distance = (end_parameter - start_parameter) % perimeter
        target = start_parameter + distance
        corner_parameters = [width, width + height, 2.0 * width + height, perimeter]
        points = [_perimeter_point(start_parameter, bounds)]
        for corner in corner_parameters:
            while corner <= start_parameter:
                corner += perimeter
            if corner < target - 1e-9:
                points.append(_perimeter_point(corner, bounds))
        points.append(_perimeter_point(end_parameter, bounds))
        return points
    reverse = _perimeter_route(end_parameter, start_parameter, bounds, True)
    return list(reversed(reverse))


def _upward_normal_from_pose_abc(pose: np.ndarray) -> np.ndarray:
    """Recover upward unit surface normal from relative KUKA ``(A, B, C)`` angles."""

    a = math.radians(float(pose[3]))
    b = math.radians(float(pose[4]))
    c = math.radians(float(pose[5]))
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    normal = np.asarray(
        [
            ca * sb * cc + sa * sc,
            sa * sb * cc - ca * sc,
            cb * cc,
        ],
        dtype=np.float64,
    )
    length = float(np.linalg.norm(normal))
    if length <= 1e-12:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    return normal / length


def _upward_normals_from_poses_abc_batch(poses: np.ndarray) -> np.ndarray:
    """Vectorized upward surface normals ``R(A,B,C) @ [0,0,1]`` for ``(N, 6+)`` poses."""
    if poses.shape[1] < 6:
        out = np.zeros((poses.shape[0], 3), dtype=np.float64)
        out[:, 2] = 1.0
        return out
    a = np.deg2rad(poses[:, 3])
    b = np.deg2rad(poses[:, 4])
    c = np.deg2rad(poses[:, 5])
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cc, sc = np.cos(c), np.sin(c)
    nx = ca * sb * cc + sa * sc
    ny = sa * sb * cc - ca * sc
    nz = cb * cc
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    good = length > 1e-12
    safe_len = np.where(good, length, 1.0)
    out = np.empty((poses.shape[0], 3), dtype=np.float64)
    out[:, 0] = np.where(good, nx / safe_len, 0.0)
    out[:, 1] = np.where(good, ny / safe_len, 0.0)
    out[:, 2] = np.where(good, nz / safe_len, 1.0)
    return out


class _BoundaryPoseLookup:
    """Precomputed vectorized XY-to-boundary pose lookup matching ``_boundary_pose_at_xy``."""

    __slots__ = (
        "_starts",
        "_deltas",
        "_sx",
        "_sy",
        "_dx",
        "_dy",
        "_inv_len2",
        "_z_offset",
        "_along_normal",
    )

    def __init__(
        self,
        boundary_sources: list[np.ndarray],
        *,
        z_offset_mm: float,
        along_surface_normal: bool = False,
    ) -> None:
        start_chunks: list[np.ndarray] = []
        delta_chunks: list[np.ndarray] = []
        for path in boundary_sources:
            arr = np.asarray(path, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 2:
                start_chunks.append(arr[:-1])
                delta_chunks.append(arr[1:] - arr[:-1])
        if start_chunks:
            starts = np.ascontiguousarray(np.vstack(start_chunks), dtype=np.float64)
            deltas = np.ascontiguousarray(np.vstack(delta_chunks), dtype=np.float64)
            sx = np.ascontiguousarray(starts[:, 0])
            sy = np.ascontiguousarray(starts[:, 1])
            dx = np.ascontiguousarray(deltas[:, 0])
            dy = np.ascontiguousarray(deltas[:, 1])
            len2 = dx * dx + dy * dy
            safe = len2 > 1e-16
            inv_len2 = np.where(safe, 1.0 / np.where(safe, len2, 1.0), 0.0)
        else:
            starts = np.empty((0, 3), dtype=np.float64)
            deltas = np.empty((0, 3), dtype=np.float64)
            sx = sy = dx = dy = inv_len2 = np.empty(0, dtype=np.float64)
        self._starts = starts
        self._deltas = deltas
        self._sx = sx
        self._sy = sy
        self._dx = dx
        self._dy = dy
        self._inv_len2 = inv_len2
        self._z_offset = float(z_offset_mm)
        self._along_normal = bool(along_surface_normal)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        if self._starts.shape[0] == 0:
            raise ValueError("continuous-course travel waypoint is not covered by an embedded boundary path")
        qx = float(xy[0])
        qy = float(xy[1])
        px = qx - self._sx
        py = qy - self._sy
        frac = (px * self._dx + py * self._dy) * self._inv_len2
        np.clip(frac, 0.0, 1.0, out=frac)
        rx = (self._sx + frac * self._dx) - qx
        ry = (self._sy + frac * self._dy) - qy
        d2 = rx * rx + ry * ry
        best_i = int(np.argmin(d2))
        if math.sqrt(float(d2[best_i])) > 1e-4:
            raise ValueError("continuous-course travel waypoint is not covered by an embedded boundary path")
        pose = self._starts[best_i] + float(frac[best_i]) * self._deltas[best_i]
        if abs(self._z_offset) > 0.0:
            if self._along_normal:
                pose[:3] += self._z_offset * _upward_normal_from_pose_abc(pose)
            else:
                pose[2] += self._z_offset
        return pose

    def poses_at(self, xy_batch: np.ndarray) -> np.ndarray:
        pts = np.asarray(xy_batch, dtype=np.float64)
        n_q = pts.shape[0]
        if n_q == 0:
            return np.empty((0, self._starts.shape[1]), dtype=np.float64)
        if self._starts.shape[0] == 0:
            raise ValueError("continuous-course travel waypoint is not covered by an embedded boundary path")
        qx = pts[:, 0:1]
        qy = pts[:, 1:2]
        px = qx - self._sx[None, :]
        py = qy - self._sy[None, :]
        frac = (px * self._dx[None, :] + py * self._dy[None, :]) * self._inv_len2[None, :]
        np.clip(frac, 0.0, 1.0, out=frac)
        rx = (self._sx[None, :] + frac * self._dx[None, :]) - qx
        ry = (self._sy[None, :] + frac * self._dy[None, :]) - qy
        d2 = rx * rx + ry * ry
        best_idx = np.argmin(d2, axis=1)
        best_d2 = d2[np.arange(n_q), best_idx]
        if float(np.max(best_d2)) > 1e-8:
            if float(np.sqrt(np.max(best_d2))) > 1e-4:
                raise ValueError("continuous-course travel waypoint is not covered by an embedded boundary path")
        best_frac = frac[np.arange(n_q), best_idx]
        poses = self._starts[best_idx] + best_frac[:, None] * self._deltas[best_idx]
        if abs(self._z_offset) > 0.0:
            if self._along_normal:
                poses[:, :3] += self._z_offset * _upward_normals_from_poses_abc_batch(poses)
            else:
                poses[:, 2] += self._z_offset
        return poses


def _boundary_pose_at_xy(
    xy: np.ndarray,
    boundary_sources: list[np.ndarray],
    *,
    z_offset_mm: float,
    along_surface_normal: bool = False,
) -> np.ndarray:
    return _BoundaryPoseLookup(
        boundary_sources,
        z_offset_mm=z_offset_mm,
        along_surface_normal=along_surface_normal,
    )(xy)


def _boundary_aware_travel(
    start: np.ndarray,
    end: np.ndarray,
    *,
    bounds: tuple[float, float, float, float],
    boundary_sources: list[np.ndarray],
    z_offset_mm: float = 0.0,
    along_surface_normal: bool = False,
) -> np.ndarray:
    """Return the shortest verified boundary route with its surface samples."""
    return _continuous_boundary_router(
        bounds,
        boundary_sources,
        z_offset_mm=z_offset_mm,
        along_surface_normal=along_surface_normal,
    ).route(start, end)


def _continuous_boundary_router(
    bounds,
    boundary_sources,
    *,
    z_offset_mm=0.0,
    along_surface_normal=False,
):
    offset = float(z_offset_mm)
    footprint_fn = None
    if along_surface_normal and abs(offset) > 0.0:
        def _footprint_xy(pose: np.ndarray) -> np.ndarray:
            n = _upward_normal_from_pose_abc(pose)
            return np.asarray(pose[:2], dtype=np.float64) - offset * n[:2]

        footprint_fn = _footprint_xy
    lookup = _BoundaryPoseLookup(
        boundary_sources,
        z_offset_mm=offset,
        along_surface_normal=along_surface_normal,
    )
    return BoundaryRouter(
        bounds,
        boundary_sources,
        lookup,
        footprint_xy=footprint_fn,
    )


def _optimize_continuous_records(records, router, *, allow_any_start: bool = False):
    """Keep non-course records; optimize honeycomb entry, visits and exit."""
    result, reports = [], []
    start = 0
    while start < len(records):
        if records[start][2] != "conformal_continuous_course_fragment":
            result.append(records[start])
            start += 1
            continue
        end = start + 1
        while end < len(records) and records[end][2] == "conformal_continuous_course_fragment":
            end += 1
        block = records[start:end]
        entry = result[-1][0][-1] if result else router.pose_at(np.asarray(router.bounds[:2]))
        exit = records[end][0][0] if end < len(records) else None
        visits, report = optimize_block(
            [record[0] for record in block],
            router,
            entry=entry,
            exit=exit,
            allow_any_start=allow_any_start,
        )
        for index, reverse in visits:
            path, profile, role = block[index]
            if reverse:
                path, profile = _reverse_deposition_path(path, profile)
            result.append((path, profile, role))
        reports.append(report)
        start = end
    return result, reports


def _replace_honeycomb_resin_with_continuous_courses(
    source_job: ExternalSourceJob,
    *,
    graph: ConformalLatticePathGraph,
    course_paths_by_layer: tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...],
    course_segment_width_scales_by_layer: tuple[tuple[np.ndarray, ...], ...] | None = None,
    course_orders: dict[int, list[tuple[int, bool]]] | None = None,
    min_travel: bool = True,
    initial_start_xy: tuple[float, float] | None = None,
    after_resin_layer_hook=None,
    min_travel_summary: dict[str, object] | None = None,
) -> int:
    """Replace only central legacy walls; preserve contour and brim materials."""

    extrusion_config = graph.metadata.get("config", {}).get("extrusion")
    if not isinstance(extrusion_config, Mapping):
        raise ValueError("conformal path graph is missing extrusion conversion metadata")
    bead_area = float(extrusion_config["bead_cross_section_area_mm2"])
    e_volume = float(extrusion_config["e_volume_per_unit_mm3"])
    if not np.isfinite(bead_area) or not np.isfinite(e_volume) or bead_area <= 0.0 or e_volume <= 0.0:
        raise ValueError("conformal path graph has invalid resin extrusion conversion metadata")
    resin_roles = source_job.meta.setdefault("path_roles", {}).get("R")
    if not isinstance(resin_roles, dict):
        raise ValueError("conformal source job is missing resin path role metadata")
    travel_groups: list[TravelPaths] = []
    motion_order = source_job.meta.setdefault("motion_order", {})
    if not isinstance(motion_order, dict):
        raise ValueError("conformal source job motion_order metadata must be an object")
    expected_count: int | None = None
    optimization_reports = {}
    carrier_xy: tuple[float, float] | None = (
        (float(initial_start_xy[0]), float(initial_start_xy[1]))
        if (min_travel and initial_start_xy is not None)
        else None
    )
    prev_layer_end_xy: tuple[float, float] | None = None
    interlayer_jumps: list[float] = []
    resin_groups = sorted(
        (group for group in source_job.material_paths if group.material == "R"),
        key=lambda g: int(g.layer_index),
    )
    for group in resin_groups:
        roles = resin_roles.get(str(group.layer_index))
        if not isinstance(roles, list) or len(roles) != len(group.paths):
            raise ValueError("conformal resin path roles do not match its source paths")
        if group.extrusion is None or len(group.extrusion) != len(group.paths):
            raise ValueError("conformal resin paths require matching physical E profiles")
        retained = [
            (path, extrusion, role)
            for path, extrusion, role in zip(group.paths, group.extrusion, roles)
            if role != "conformal_honeycomb_macro_partition"
        ]
        paths, profiles, _ = _render_continuous_courses(
            _courses_for_layer(course_paths_by_layer, int(group.layer_index)),
            bead_area / e_volume,
            0.0,
        )
        course_records = [
            (path, profile, "conformal_continuous_course_fragment")
            for path, profile in zip(paths, profiles)
        ]
        ordered = _order_resin_records_for_continuous_courses(
            retained,
            course_records,
            entry_xy=carrier_xy,
            min_travel=bool(min_travel),
        )
        boundary_sources = [
            np.asarray(path, dtype=np.float64)
            for path, _profile, role in ordered
            if role == "conformal_outer_boundary"
        ]
        if not boundary_sources:
            raise ValueError("continuous-course travel planner is missing embedded perimeter paths")
        work_bounds = _continuous_work_bounds(graph)
        router = _continuous_boundary_router(work_bounds, boundary_sources)
        ordered, reports = _optimize_continuous_records(
            ordered,
            router,
            allow_any_start=bool(min_travel),
        )
        optimization_reports[str(group.layer_index)] = reports
        identities = {}
        for index, path in enumerate(paths):
            identities[path.tobytes()] = (index, False)
            identities[path[::-1].tobytes()] = (index, True)
        layer_course_order = [
            identities[path.tobytes()]
            for path, _profile, role in ordered
            if role == "conformal_continuous_course_fragment"
        ]
        if course_orders is not None:
            course_orders[int(group.layer_index)] = layer_course_order
        if course_segment_width_scales_by_layer is not None:
            layer_idx_int = int(group.layer_index)
            layer_raw_scales = course_segment_width_scales_by_layer[layer_idx_int]
            ordered_scales: list[np.ndarray | None] = []
            for path, _profile, role in ordered:
                if role == "conformal_continuous_course_fragment":
                    orig_idx, was_reversed = identities[path.tobytes()]
                    seg_sc = np.asarray(layer_raw_scales[orig_idx], dtype=np.float64)
                    ordered_scales.append(seg_sc[::-1].copy() if was_reversed else seg_sc.copy())
                else:
                    ordered_scales.append(None)
            source_job.meta.setdefault("resin_segment_width_scales", {})[str(layer_idx_int)] = ordered_scales
        travels = [
            router.route(ordered[index - 1][0][-1], ordered[index][0][0])
            for index in range(1, len(ordered))
        ]
        expected_count = len(paths) if expected_count is None else expected_count
        if len(paths) != expected_count:
            raise ValueError("continuous course count must be invariant across physical layers")
        if prev_layer_end_xy is not None and ordered:
            start_pt = ordered[0][0][0, :2]
            interlayer_jumps.append(
                float(math.hypot(float(start_pt[0]) - prev_layer_end_xy[0], float(start_pt[1]) - prev_layer_end_xy[1]))
            )
        group.paths = [path for path, _profile, _role in ordered]
        group.extrusion = [profile for _path, profile, _role in ordered]
        resin_roles[str(group.layer_index)] = [role for _path, _profile, role in ordered]
        travel_groups.append(TravelPaths(int(group.layer_index), travels))
        motion_order[str(group.layer_index)] = [
            record
            for index in range(len(ordered))
            for record in (
                ([] if index == 0 else [{"kind": "travel", "index": index - 1}])
                + [{"kind": "deposit", "index": index}]
            )
        ]
        layer_end_xy = (
            (float(ordered[-1][0][-1, 0]), float(ordered[-1][0][-1, 1]))
            if ordered
            else prev_layer_end_xy
        )
        if after_resin_layer_hook is not None:
            post_fiber_xy = after_resin_layer_hook(
                int(group.layer_index),
                ordered,
                boundary_sources,
                layer_course_order,
            )
            if post_fiber_xy is not None:
                layer_end_xy = post_fiber_xy
        prev_layer_end_xy = layer_end_xy
        if min_travel and layer_end_xy is not None:
            carrier_xy = layer_end_xy
    source_job.travel_paths = travel_groups
    summary_payload = {
        "enabled": bool(min_travel),
        "interlayer_travel_total_mm": float(sum(interlayer_jumps)),
        "interlayer_travel_max_mm": float(max(interlayer_jumps)) if interlayer_jumps else 0.0,
        "interlayer_transition_count": len(interlayer_jumps),
    }
    if min_travel_summary is not None:
        min_travel_summary.update(summary_payload)
    source_job.meta["course_travel_optimization"] = {
        "scope": (
            "inter-layer seam rotation + free-start minimum-travel resin & fiber blocks + safe boundary network"
            if min_travel
            else "same-layer course blocks; side-boundary entry; preserved non-course records; shared resin/fiber visits"
        ),
        "min_travel": summary_payload,
        "layers": optimization_reports,
    }
    bridge = source_job.meta.get("conformal_lattice_path_bridge")
    if isinstance(bridge, dict):
        bridge["path_order"] = "preview continuous courses embedded per physical layer"
        bridge["trail_partition_status"] = "superseded_by_continuous_course_network_v1"
    return 0 if expected_count is None else expected_count


def _empty_continuous_course_result(
    source_job: ExternalSourceJob,
    reason: str,
    settings: ContinuousCourseFiberSettings,
) -> FiberReinforcementResult:
    height = _source_job_max_z(source_job)
    return FiberReinforcementResult(
        enabled=False,
        reserved=False,
        resin_layer_indices=(),
        paths_per_layer=0,
        fiber_layer_height_mm=0.0,
        nominal_final_height_mm=height,
        total_path_count=0,
        report={
            "enabled": False,
            "reserved": False,
            "mode": "continuous_course_network_v1",
            "reason": reason,
            "after_resin_physical_layers": [settings.first_after_resin_layer_physical, settings.last_after_resin_layer_physical],
            "paths_per_fiber_layer": 0,
            "total_fiber_path_count": 0,
            "automatic_resin_z_raise": False,
            "core_material_paths": "none",
            "nominal_final_height_mm": height,
        },
    )


def _replace_honeycomb_resin_with_mixed_wall_chains(
    source_job: ExternalSourceJob,
    *,
    graph: ConformalLatticePathGraph,
    plan: _MixedWallChainPlan,
) -> int:
    """Replace only honeycomb resin; retain perimeter and solid-grip paths."""

    extrusion_config = graph.metadata.get("config", {}).get("extrusion")
    if not isinstance(extrusion_config, Mapping):
        raise ValueError("conformal path graph is missing extrusion conversion metadata")
    bead_area = float(extrusion_config["bead_cross_section_area_mm2"])
    e_volume = float(extrusion_config["e_volume_per_unit_mm3"])
    if not np.isfinite(bead_area) or not np.isfinite(e_volume) or bead_area <= 0.0 or e_volume <= 0.0:
        raise ValueError("conformal path graph has invalid resin extrusion conversion metadata")
    resin_e_per_mm = bead_area / e_volume
    path_roles = source_job.meta.setdefault("path_roles", {})
    if not isinstance(path_roles, dict):
        raise ValueError("conformal source job path_roles metadata must be an object")
    resin_roles = path_roles.get("R")
    if not isinstance(resin_roles, dict):
        raise ValueError("conformal source job is missing resin path role metadata")
    for group in source_job.material_paths:
        if group.material != "R":
            continue
        roles = resin_roles.get(str(group.layer_index))
        if not isinstance(roles, list) or len(roles) != len(group.paths):
            raise ValueError("conformal resin path roles do not match its source paths")
        if group.extrusion is None or len(group.extrusion) != len(group.paths):
            raise ValueError("conformal resin paths require matching physical E profiles")
        retained = [
            (path, extrusion, role)
            for path, extrusion, role in zip(group.paths, group.extrusion, roles)
            if role != "conformal_honeycomb_macro_partition"
        ]
        paths, profiles, _length = _render_mixed_wall_chain_paths(
            graph,
            plan,
            layer_index=int(group.layer_index),
            e_per_mm=resin_e_per_mm,
            z_offset_mm=0.0,
        )
        group.paths = [path for path, _extrusion, _role in retained] + paths
        group.extrusion = [extrusion for _path, extrusion, _role in retained] + profiles
        resin_roles[str(group.layer_index)] = [role for _path, _extrusion, role in retained] + list(plan.lane_roles)

    # The old macro partition emits explicit zero-E travel links for its own
    # trail cover.  Those links do not belong to the new complete-wall courses;
    # Core now receives just the shared resin/fiber wall paths and handles the
    # inter-course non-depositing motion in its normal source-job stage.
    source_job.travel_paths = []
    bridge = source_job.meta.get("conformal_lattice_path_bridge")
    if isinstance(bridge, dict):
        bridge["path_order"] = "complete planar honeycomb-wall chains embedded per physical layer"
        bridge["trail_partition_status"] = "superseded_by_main_ui_uniform_mixed_wall_chain_v2"
    return len(plan.node_paths)


def _automatic_primary_axis(reference_positions: np.ndarray) -> int:
    """Select the longer planar part span for the deprecated fallback."""

    positions = np.asarray(reference_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] < 2 or len(positions) == 0:
        raise ValueError("reference_positions must contain planar XY coordinates")
    return int(np.argmax(np.ptp(positions[:, :2], axis=0)))


def _primary_wall_mask(
    positions: np.ndarray,
    edge_nodes: np.ndarray,
    axis_index: int,
) -> tuple[np.ndarray, str]:
    """Select the double-wall family without redefining the resin topology.

    A regular honeycomb can contain a wall family directly parallel to the
    requested global axis.  In the other valid orientation it instead carries
    load through a pair of inclined edges that form an axis-progressing zigzag
    chain.  The latter is the intended X-direction chain in the designer's
    default, vertical-wall honeycomb layout.  Treating only perfectly parallel
    edges as valid caused a false failure for that normal configuration.
    """

    deltas = positions[edge_nodes[:, 1], :2] - positions[edge_nodes[:, 0], :2]
    lengths = np.linalg.norm(deltas, axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("fiber planner received a zero-length honeycomb edge")
    axis_projection = np.abs(deltas[:, axis_index]) / lengths
    # A 15° window isolates a wall family directly parallel to the requested
    # axis whenever the selected honeycomb orientation contains one.
    direct = axis_projection >= float(np.cos(np.deg2rad(15.0)))
    if bool(np.any(direct)):
        return direct, "direct_parallel_wall_family"

    # Otherwise select both inclined families whose alternating segments form
    # a continuous zigzag progression along the requested axis. For a regular
    # hexagon their projection is sqrt(3)/2; 0.5 leaves a wide separation from
    # the perpendicular wall family (projection 0) without depending on an
    # exact tessellation angle.
    zigzag = axis_projection >= 0.5
    if bool(np.any(zigzag)):
        return zigzag, "axis_progressing_zigzag_wall_chain"
    return direct, "no_compatible_wall_family"


def _offset_edge_in_surface_tangent(points: np.ndarray, normals: np.ndarray, offset_mm: float) -> np.ndarray:
    tangent = points[1] - points[0]
    tangent_length = float(np.linalg.norm(tangent))
    if tangent_length <= 1e-9:
        raise ValueError("cannot offset a zero-length honeycomb fiber edge")
    tangent /= tangent_length
    lateral = np.cross(normals, tangent[None, :])
    lateral_lengths = np.linalg.norm(lateral, axis=1)
    if np.any(lateral_lengths <= 1e-9):
        raise ValueError("cannot derive a surface-tangent double-wall offset")
    return np.asarray(points, dtype=np.float64) + lateral / lateral_lengths[:, None] * offset_mm


def _raise_resin_and_travel_z_after_fiber_interfaces(
    source_job: ExternalSourceJob,
    *,
    selected_layers: tuple[int, ...],
    fiber_layer_height_mm: float,
) -> None:
    for group in [*source_job.material_paths, *source_job.travel_paths]:
        offset = sum(interface < int(group.layer_index) for interface in selected_layers) * fiber_layer_height_mm
        if offset == 0.0:
            continue
        group.paths = [np.asarray(path, dtype=np.float64).copy() for path in group.paths]
        for path in group.paths:
            path[:, 2] += offset


def _apply_dynamic_resin_extrusion_for_graph(
    source_job: ExternalSourceJob,
    *,
    graph: ConformalLatticePathGraph,
    selected_layers: tuple[int, ...],
    fiber_enabled: bool,
    fiber_layer_height_mm: float,
    settings: ContinuousCourseFiberSettings,
    fiber_e_per_mm: float = 1.0,
    fiber_paths_by_layer: Mapping[int, list[np.ndarray]] | None = None,
) -> dict[str, object]:
    """Recompute every resin path E profile using 3-D volume conservation."""

    if not settings.dynamic_resin_extrusion:
        return {
            "enabled": False,
            "reason": "disabled_by_settings",
            "policy": "dynamic_local_layer_thickness_curvature_and_prepreg_volume_v3",
        }
    config_root = graph.metadata.get("config", {})
    if not isinstance(config_root, Mapping):
        raise ValueError("conformal path graph is missing config metadata for dynamic extrusion")
    extrusion_config = config_root.get("extrusion")
    if not isinstance(extrusion_config, Mapping):
        raise ValueError("conformal path graph is missing extrusion metadata")
    bead_area = float(extrusion_config["bead_cross_section_area_mm2"])
    e_volume = float(extrusion_config["e_volume_per_unit_mm3"])
    nominal_resin_e_per_mm = bead_area / e_volume

    additional = config_root.get("additional")
    source_surface = additional.get("source_surface") if isinstance(additional, Mapping) else None
    schedule = config_root.get("layer_embedding_schedule")

    if isinstance(schedule, Mapping) and "alpha_by_layer" in schedule and "base_z_by_layer_mm" in schedule:
        alpha_by_layer = np.asarray(schedule["alpha_by_layer"], dtype=np.float64)
        base_z_by_layer = np.asarray(schedule["base_z_by_layer_mm"], dtype=np.float64)
    else:
        # Lightweight unit-test stubs may provide a minimal graph without
        # serialized layer-embedding schedules. Infer planar Z levels from the
        # resin paths so dynamic extrusion and fiber deduction remain exact.
        z_by_layer: dict[int, list[float]] = {}
        for group in source_job.material_paths:
            if group.material != "R":
                continue
            layer_idx = int(group.layer_index)
            for path in group.paths:
                arr = np.asarray(path, dtype=np.float64)
                if len(arr):
                    z_by_layer.setdefault(layer_idx, []).append(float(np.median(arr[:, 2])))
        if not z_by_layer:
            raise ValueError("conformal path graph is missing layer_embedding_schedule metadata")
        max_layer = max(z_by_layer)
        sorted_layers = sorted(z_by_layer)
        layer_medians = {idx: float(np.median(vals)) for idx, vals in z_by_layer.items()}
        step = (
            float(np.median(np.diff([layer_medians[i] for i in sorted_layers])))
            if len(sorted_layers) > 1
            else float(layer_medians[sorted_layers[0]])
        )
        first_z = layer_medians[sorted_layers[0]] - sorted_layers[0] * step
        base_z_by_layer = np.asarray(
            [layer_medians.get(i, first_z + i * step) for i in range(max_layer + 1)],
            dtype=np.float64,
        )
        alpha_by_layer = np.zeros(max_layer + 1, dtype=np.float64)

    plan = source_job.meta.get("physical_stack_plan")
    resin_height: float | None = None
    if isinstance(plan, Mapping) and isinstance(plan.get("resin_layer_height_mm"), (int, float)):
        resin_height = float(plan["resin_layer_height_mm"])
    if resin_height is None and isinstance(additional, Mapping):
        manufacturing = additional.get("manufacturing")
        if isinstance(manufacturing, Mapping) and isinstance(manufacturing.get("layer_height_mm"), (int, float)):
            resin_height = float(manufacturing["layer_height_mm"])
    if resin_height is None:
        resin_height = float(np.median(np.diff(base_z_by_layer))) if len(base_z_by_layer) > 1 else float(base_z_by_layer[0])

    manufacturing = additional.get("manufacturing") if isinstance(additional, Mapping) else None
    resin_line_width = (
        float(manufacturing["nominal_bead_width_mm"])
        if isinstance(manufacturing, Mapping) and isinstance(manufacturing.get("nominal_bead_width_mm"), (int, float))
        else float(getattr(graph, "nominal_bead_width_mm", bead_area / max(resin_height, 1e-6)))
    )
    surface = height_field_from_source_surface(source_surface) if isinstance(source_surface, Mapping) else PlanarSurface()
    dyn_config = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=resin_height,
        nominal_resin_line_width_mm=resin_line_width,
        previous_resin_line_width_mm=resin_line_width,
        nominal_resin_e_per_mm=nominal_resin_e_per_mm,
        fiber_enabled=bool(fiber_enabled),
        fiber_layer_indices=tuple(int(v) for v in selected_layers) if fiber_enabled else (),
        fiber_line_width_mm=float(settings.fiber_line_width_mm),
        fiber_layer_height_mm=float(fiber_layer_height_mm) if fiber_enabled else 0.0,
        fiber_filament_diameter_mm=settings.fiber_filament_diameter_mm,
        fiber_extrusion_scale=float(fiber_e_per_mm) if fiber_enabled else 1.0,
        fiber_occupancy_factor=float(settings.fiber_occupancy_factor),
        use_surface_normal_thickness=bool(settings.use_surface_normal_thickness),
        use_stadium_cross_section=bool(settings.use_stadium_cross_section),
        use_curvature_volume_correction=bool(settings.use_curvature_volume_correction),
        deduct_adjacent_resin_overlap=bool(settings.deduct_adjacent_resin_overlap),
        min_extrusion_ratio=float(settings.min_extrusion_ratio),
        max_extrusion_ratio=float(settings.max_extrusion_ratio),
        strict_bounds=bool(settings.strict_extrusion_bounds),
    )
    return apply_dynamic_resin_extrusion_to_job(
        source_job,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer,
        config=dyn_config,
        fiber_paths_by_layer=fiber_paths_by_layer,
    )


def _height_guided_final_height(source_job: ExternalSourceJob) -> float:
    """Return the physical part extent when the UI supplied a stack plan."""

    plan = source_job.meta.get("physical_stack_plan")
    if isinstance(plan, Mapping):
        planned_height = plan.get("planned_final_height_mm")
        if isinstance(planned_height, (int, float)) and np.isfinite(float(planned_height)):
            return float(planned_height)
    return _source_job_max_z(source_job)


def _source_job_max_z(source_job: ExternalSourceJob) -> float:
    maxima = [float(np.max(np.asarray(path, dtype=np.float64)[:, 2])) for group in source_job.material_paths for path in group.paths if len(path)]
    if not maxima:
        raise ValueError("fiber planner cannot determine source-job Z extent")
    return max(maxima)


def _empty_result_from_height(
    source_job: ExternalSourceJob,
    *,
    reason: str,
    settings: MixedWallFiberSettings,
) -> FiberReinforcementResult:
    height = _source_job_max_z(source_job)
    return FiberReinforcementResult(
        enabled=False,
        reserved=False,
        resin_layer_indices=(),
        paths_per_layer=0,
        fiber_layer_height_mm=0.0,
        nominal_final_height_mm=height,
        total_path_count=0,
        report={
            "enabled": False,
            "reserved": False,
            "mode": "uniform_mixed_wall_v1",
            "configured_in": "main_ui_runtime",
            "reason": reason,
            "primary_axis_source": "automatic_longest_planar_span",
            "after_resin_physical_layers": [settings.first_after_resin_layer_physical, settings.last_after_resin_layer_physical],
            "paths_per_fiber_layer": 0,
            "total_fiber_path_count": 0,
            "automatic_resin_z_raise": False,
            "core_material_paths": "none",
            "nominal_final_height_mm": height,
        },
    )


def _empty_result(spec: ConformalLatticeSpec, reason: str) -> FiberReinforcementResult:
    height = float(spec.part.get("final_height_mm", 0.0))
    return FiberReinforcementResult(
        enabled=False,
        reserved=False,
        resin_layer_indices=(),
        paths_per_layer=0,
        fiber_layer_height_mm=0.0,
        nominal_final_height_mm=height,
        total_path_count=0,
        report={
            "enabled": False,
            "reserved": False,
            "mode": "reserved_future_path_v1",
            "path_generation": "disabled_pending_replacement",
            "reason": reason,
            "paths_per_fiber_layer": 0,
            "total_fiber_path_count": 0,
            "automatic_resin_z_raise": False,
            "core_material_paths": "none",
            "nominal_final_height_mm": height,
        },
    )
