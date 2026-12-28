"""Route B (v2): Adaptive, zero-overhang, material-minimal freeform curved PVA support.

Given an arbitrary single-valued freeform STL (for example a cambered or pitched
aircraft wing), this module builds a two-stage single-channel FFF job:

1. Extract a smooth, slope-bounded bottom height field ``H(x, y) >= 0`` from the
   oriented STL via ``extract_mesh_bottom_heightfield``.
2. Plan an adaptive, strictly nested ``C^1`` curvature-graded support-body family
   ``0 = S_0 <= S_1 <= ... <= S_M = H(x, y)`` (with zero unnecessary flat bottom
   slabs by default, ``flat_base_layers = 0``):
   - Every layer starts nearly flat near the build plate and smoothly ramps its
     local curvature toward ``H(x, y)`` via a quadratic smooth-minimum envelope.
   - Regions that have already reached ``H(x, y)`` terminate cleanly instead of
     accumulating wasted flat stacks (so trailing edges with ``H ~= 0`` are NOT
     lifted by 10+ mm of dead material).
   - Active support footprints are strictly nested (``Omega_k <= Omega_{k-1}``)
     and sliced with a single globally anchored open-flow lattice coordinate
     system, mathematically guaranteeing **zero mid-air overhang** while leaving
     unobstructed water-dissolution channels from the build plate up.
   - Crossing lines in orthogonal grids attenuate local ``dE`` inside the bead
     intersection to prevent nozzle bumps and save additional PVA while keeping
     continuous one-stroke motion.
3. Top the graded support body with ``interface_layers`` (default 2: a 50%
   bridging-leveling layer at +45 deg followed by a quasi-dense 85% conformal
   cradle at -45 deg; or 1 single dense layer when configured to 1) whose bottom
   absorbs the tiny ``< h_min`` residual smoothly and whose top sits exactly on
   ``z_flat_pad + H(x, y) + interface_height_mm``.
4. Unwarp the freeform STL by ``z' = z - H(x, y)``, slice Stage 1 (PLA part)
   natively with PrusaSlicer, stack it directly atop the conformal PVA cradle
   (lifting low edges by only ``interface_height_mm``, e.g. 0.5-1.0 mm instead
   of 10.5 mm), and map every Stage 1 layer at constant ``alpha = 1.0`` so the
   exact 3-D freeform part geometry is restored with uniform layer thickness.
5. Run both a geometric zero-overhang audit on the PVA support skeleton and a
   6-DOF three-component CAD clearance audit (``nozzle``, ``heater_block``,
   ``upper_housing``) against both the cured curved PVA top surface and the
   rigid ``Z = 0`` build plate.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely import contains_xy
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Polygon,
    box,
)
from shapely.ops import unary_union

from .conformal_lattice.material_estimate import RESIN_FILAMENT_AREA_MM2
from .external_npz import ExternalSourceJob, MaterialPaths, TravelPaths, write_external_source_npz
from .extrusion_compensator import ExtrusionCompensationResult
from .prusa_backend import slice_mesh_to_job_with_prusa
from .slicer import (
    DEFAULT_PRUSA_SUPPORT_MAX_SPACING_LINE_WIDTH_FACTOR,
    PrusaRaftConfig,
    PrusaSupportConfig,
    SliceConfig,
    effective_support_body_spacing_mm,
    orient_mesh_for_build_axis,
)
from .soluble_support_one_stroke import (
    CorrugatedWallBlueprint,
    OneStrokeSegmentRun,
    audit_layer_non_overlapping,
    build_non_overlapping_wall_blueprint,
    plan_non_overlapping_serpentine_layer,
    plan_smooth_conformal_interface_layer,
    stitch_contour_and_hatches_one_stroke,
)
from .stl_io import Mesh
from .surface_mapper.contracts import SourceNPZ, SurfaceTarget, read_source_npz
from .surface_mapper.mapper import MappingResult, SurfaceMappingPlan, map_source_job
from .surface_mapper.mesh_heightfield import (
    ExtractedMeshHeightField,
    MeshHeightFieldSurface,
    extract_mesh_bottom_heightfield,
    unwarp_mesh_by_heightfield,
)
from .surface_mapper.orientation import kuka_abc_for_surface
from .surface_mapper.progression import LayerProgression
from .surface_mapper.sampling import SurfaceSamplingResult


_PRINTHEAD_ASSET_PATH = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "printhead"
    / "printhead_interference_check.preview.json"
)
_ALL_PRINTHEAD_COMPONENTS = ("nozzle", "heater_block", "upper_housing")
_MAX_SUPPORT_SEGMENT_MM = 2.0
_CURVATURE_BLEND_P = 0.50
_CROSSING_EXTRUSION_SCALE = 0.15


@dataclass(frozen=True, slots=True)
class FreeformCurvedSupportResult:
    """Complete Route-B freeform curved soluble-support output bundle."""

    curved_source: SourceNPZ
    flat_source: SourceNPZ
    extracted: ExtractedMeshHeightField
    mapping_result: MappingResult
    compensation: ExtrusionCompensationResult
    collision_audit: dict[str, object]
    soluble_support_summary: dict[str, object]
    unwarp_z_shift_mm: float
    part_center_in_normalized_xy: tuple[float, float]


@dataclass(frozen=True, slots=True)
class _GridField:
    """Bilinearly sampled 2-D scalar height grid with continuous numerical gradient."""

    x0_mm: float
    y0_mm: float
    step_mm: float
    z_grid: np.ndarray
    dz_dx_grid: np.ndarray
    dz_dy_grid: np.ndarray

    @classmethod
    def from_grid(
        cls,
        x0_mm: float,
        y0_mm: float,
        step_mm: float,
        z_grid: np.ndarray,
        *,
        gradient_grid: np.ndarray | None = None,
        max_slope_tan: float | None = None,
    ) -> "_GridField":
        arr = np.asarray(z_grid, dtype=np.float64)
        grad_src = np.asarray(gradient_grid, dtype=np.float64) if gradient_grid is not None else arr
        dz_dy, dz_dx = np.gradient(grad_src, step_mm, step_mm)
        if max_slope_tan is not None and math.isfinite(max_slope_tan) and max_slope_tan > 0.0:
            mag = np.hypot(dz_dx, dz_dy)
            # C^2 soft-knee saturation (exact below 80% of max_slope_tan, asymptotically
            # approaching max_slope_tan via tanh above) eliminates sharp C^0 kinks at
            # the tilt ceiling that otherwise trigger angular-acceleration spikes.
            knee = 0.80 * max_slope_tan
            span = max(1e-9, max_slope_tan - knee)
            over = mag > knee
            if np.any(over):
                soft_mag = np.where(over, knee + span * np.tanh((mag - knee) / span), mag)
                scale = np.where(over, soft_mag / np.maximum(mag, 1e-12), 1.0)
                dz_dx = dz_dx * scale
                dz_dy = dz_dy * scale
        return cls(
            x0_mm=float(x0_mm),
            y0_mm=float(y0_mm),
            step_mm=float(step_mm),
            z_grid=arr,
            dz_dx_grid=dz_dx,
            dz_dy_grid=dz_dy,
        )

    def _sample(self, grid: np.ndarray, x_mm, y_mm) -> np.ndarray:
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x_mm, dtype=np.float64),
            np.asarray(y_mm, dtype=np.float64),
        )
        ny, nx = grid.shape
        fx = np.clip((x_arr - self.x0_mm) / self.step_mm, 0.0, max(0.0, nx - 1.0 - 1e-12))
        fy = np.clip((y_arr - self.y0_mm) / self.step_mm, 0.0, max(0.0, ny - 1.0 - 1e-12))
        ix0 = np.floor(fx).astype(np.int64)
        iy0 = np.floor(fy).astype(np.int64)
        ix1 = np.minimum(ix0 + 1, nx - 1)
        iy1 = np.minimum(iy0 + 1, ny - 1)
        tx = fx - ix0
        ty = fy - iy0
        return (
            (1.0 - ty) * ((1.0 - tx) * grid[iy0, ix0] + tx * grid[iy0, ix1])
            + ty * ((1.0 - tx) * grid[iy1, ix0] + tx * grid[iy1, ix1])
        )

    def height(self, x_mm, y_mm) -> np.ndarray:
        return self._sample(self.z_grid, x_mm, y_mm)

    def gradient(self, x_mm, y_mm) -> tuple[np.ndarray, np.ndarray]:
        return (
            self._sample(self.dz_dx_grid, x_mm, y_mm),
            self._sample(self.dz_dy_grid, x_mm, y_mm),
        )


@dataclass(slots=True)
class _PlannedPvaLayer:
    """One planned PVA layer (flat base, nested graded body, or conformal interface)."""

    kind: str  # "flat_base" | "graded_body" | "interface"
    role: str  # "support" | "support_interface"
    alpha_equiv: float
    nominal_flat_z_mm: float
    polygon: Polygon | MultiPolygon
    top_field: _GridField
    prev_built_field: _GridField
    paths_3d: list[np.ndarray]
    paths_flat: list[np.ndarray]
    extrusions: list[np.ndarray]
    travels_3d: list[np.ndarray]
    travels_flat: list[np.ndarray]
    motions: list[dict[str, object]]
    thickness_ratios: list[float]
    local_heights_mm: list[float]
    length_ratios: list[float]
    clamped_segments: int
    zero_e_connector_length_mm: float = 0.0


def build_freeform_curved_soluble_support_job(
    mesh: Mesh,
    config: SliceConfig,
    *,
    source_file_name: str = "model.stl",
    source_sha256: str = "",
    initial_start_xy=None,
    after_resin_layer_end_xy=None,
    next_layer_exit_candidates=None,
) -> FreeformCurvedSupportResult:
    """Run the Route-B v2 adaptive, zero-overhang curved PVA + conformal PLA pipeline."""

    sup = config.prusa_support
    if not sup.enabled:
        raise ValueError("prusa_support must be enabled for freeform curved soluble support")
    if config.slicing_kernel != "prusa":
        raise ValueError("freeform curved soluble support currently requires the Prusa kernel")

    oriented = orient_mesh_for_build_axis(mesh, config.build_axis)
    resolved_sha256 = source_sha256 or hashlib.sha256(
        np.ascontiguousarray(oriented.triangles, dtype=np.float32).tobytes()
    ).hexdigest()
    xy_expansion = max(0.0, float(sup.curved_xy_expansion_mm))
    extracted = extract_mesh_bottom_heightfield(
        oriented.triangles,
        grid_step_mm=float(sup.curved_grid_step_mm),
        smooth_sigma_mm=float(sup.curved_smooth_sigma_mm),
        max_slope_deg=float(sup.curved_max_slope_deg),
        margin_mm=max(4.0, xy_expansion + 3.0),
    )

    layer_h = float(config.layer_height)
    first_h = float(config.first_layer_height)
    surface = extracted.surface
    support_lw = (
        float(sup.extrusion_width_mm)
        if float(sup.extrusion_width_mm) > 1e-6
        else float(config.line_width)
    )
    flat_base_layers = max(0, int(sup.curved_flat_base_layers))
    iface_layers = max(1, int(sup.interface_layers))
    max_ratio = max(1.15, min(2.45, float(sup.curved_max_thickness_ratio)))
    min_ratio = 0.25

    pva_footprint = _expand_footprint(extracted.footprint_polygon, xy_expansion)
    one_stroke_enabled = bool(
        config.prusa_geometry.min_travel or config.prusa_geometry.infill_zigzag_one_stroke
    )

    # 1. Plan & generate Stage 0 PVA support directly with nested C^1 graded surfaces.
    (
        pva_layers,
        z_flat_pad_mm,
        pva_cradle_base_z_mm,
        actual_flat_layers,
        actual_graded_layers,
        actual_iface_layers,
    ) = _build_adaptive_pva_support_layers(
        surface=surface,
        pva_footprint=pva_footprint,
        layer_h=layer_h,
        first_h=first_h,
        line_width=support_lw,
        max_ratio=max_ratio,
        min_ratio=min_ratio,
        flat_base_layers=flat_base_layers,
        iface_layers=iface_layers,
        support_config=sup,
        one_stroke_enabled=one_stroke_enabled,
        initial_start_xy=(
            np.asarray(initial_start_xy, dtype=np.float64)[:2]
            if initial_start_xy is not None
            else None
        ),
    )
    if not pva_layers:
        raise ValueError("freeform curved support planning produced zero PVA layers")

    # 2. Unwarp original freeform STL onto Z = 0 and slice Stage 1 PLA part via native Prusa.
    unwarped_tris, unwarp_z_shift = unwarp_mesh_by_heightfield(
        extracted.normalized_triangles,
        surface,
    )
    part_config = replace(
        config,
        build_axis="z",
        prusa_support=PrusaSupportConfig(enabled=False),
        brim_enabled=False,
        prusa_raft=PrusaRaftConfig(),
    )
    part_job = slice_mesh_to_job_with_prusa(
        Mesh(triangles=unwarped_tris),
        part_config,
        initial_start_xy=initial_start_xy,
        after_resin_layer_end_xy=after_resin_layer_end_xy,
        next_layer_exit_candidates=next_layer_exit_candidates,
    )

    # Map Stage 1 (PLA part) onto H(x, y) at constant alpha = 1.0, sitting directly
    # on top of the conformal PVA cradle (Z_cradle = pva_cradle_base_z + H(x, y)).
    part_z_offset = pva_cradle_base_z_mm + max(0.0, float(sup.contact_distance_mm))
    part_flat_job = _shift_part_job_for_stage1(
        part_job=part_job,
        z_shift_mm=part_z_offset,
        source_file_name=source_file_name,
        source_sha256=resolved_sha256,
    )
    actual_part_layers = sum(
        1 for g in part_flat_job.material_paths if g.material == "R" and g.paths
    )
    if actual_part_layers == 0:
        raise ValueError("freeform curved support staging produced empty Stage 1 part")

    part_flat_source = read_source_npz(
        _job_to_source_npz_bytes(part_flat_job),
        source_name="freeform_part_flat.npz",
    )
    part_layer_indices = part_flat_source.layer_indices
    target_raw_config: dict[str, object] = {
        "format": "mesh_heightfield_v1",
        "surface": surface.to_metadata(),
        "domain": {
            "source": {
                "file_name": source_file_name,
                "sha256": resolved_sha256,
                "xy_bounds_mm": [0.0, 0.0, extracted.size_xyz_mm[0], extracted.size_xyz_mm[1]],
            }
        },
        "layer_progression": {
            "mode": "adaptive_nested_soluble_conformal_v2",
            "flat_layers": actual_flat_layers,
            "graded_body_layers": actual_graded_layers,
            "full_curvature_layers": actual_iface_layers,
            "support_layer_end": len(pva_layers) - 1,
        },
    }
    part_target = SurfaceTarget(
        surface=surface,
        width_mm=extracted.size_xyz_mm[0],
        height_mm=extracted.size_xyz_mm[1],
        source_file_name=source_file_name,
        source_sha256=resolved_sha256,
        raw_config=target_raw_config,
        progression_mode="staged_soluble_base_conformal",
        surface_start_layer=0,
        flat_layers=0,
        full_curvature_layers=max(1, len(part_layer_indices)),
        domain_margin_mm=max(4.0, xy_expansion + 2.0),
    )
    part_plan = SurfaceMappingPlan(
        progression=LayerProgression(
            part_layer_indices[0],
            part_layer_indices[-1],
            mode="staged_soluble_base_conformal",
            flat_layers=0,
            full_curvature_layers=max(1, len(part_layer_indices)),
            support_layer_end=part_layer_indices[-1],
        )
    )
    part_mapping = map_source_job(part_flat_source, part_target, part_plan)
    # Stage 1 prints at constant alpha = 1.0 directly above the conformal PVA cradle,
    # so every PLA layer has exact uniform local vertical thickness (delta_alpha = 0,
    # volume-conserving thickness ratio = 1.0 -> preserve native Prusa E verbatim).
    part_comp = _uniform_conformal_part_compensation(
        part_mapping.flat_source,
        part_mapping.source,
        layer_h=layer_h,
        first_h=first_h,
    )

    # 3. Combine Stage 0 (adaptive PVA) and Stage 1 (mapped PLA) into unified flat/curved SourceNPZs.
    (
        flat_source,
        curved_source,
        alpha_by_layer,
        pva_mapped_max_z,
        combined_mapping,
        combined_comp,
    ) = _combine_stage0_and_stage1_sources(
        pva_layers=pva_layers,
        part_flat_source=part_mapping.flat_source,
        part_curved_source=part_comp.source,
        part_mapping=part_mapping,
        part_comp=part_comp,
        part_base_meta=part_job.meta,
        target_raw_config=target_raw_config,
        surface=surface,
        support_config=sup,
        source_file_name=source_file_name,
        source_sha256=resolved_sha256,
        pva_cradle_base_z_mm=pva_cradle_base_z_mm,
        min_ratio_bound=min_ratio,
        max_ratio_bound=max_ratio,
    )

    # 4. Run zero-overhang and zero-overlap geometric self-audits on Stage 0 PVA support.
    eff_body_spacing = effective_support_body_spacing_mm(float(sup.spacing_mm), support_lw)
    overhang_audit = audit_support_overhang(
        pva_layers=pva_layers,
        line_width_mm=support_lw,
        spacing_mm=eff_body_spacing,
    )
    overlap_audit = audit_support_non_overlapping(
        pva_layers=pva_layers,
    )

    # 5. Run 6-DOF three-component CAD collision preflight against both curved PVA top and Z=0 bed.
    actual_pva_layers = len(pva_layers)
    collision_audit = audit_curved_soluble_support_clearance(
        curved_source=curved_source,
        surface=surface,
        footprint_polygon=extracted.footprint_polygon,
        xy_expansion_mm=xy_expansion,
        pva_flat_top_z_mm=pva_cradle_base_z_mm,
        support_layer_end=actual_pva_layers - 1,
        check_build_plate=True,
    )

    pva_length_mm, pva_feed_mm = _sum_stage_material(
        curved_source, layer_start=0, layer_end=actual_pva_layers - 1
    )
    pva_stroke_count = sum(len(l.paths_3d) for l in pva_layers)
    pva_intralayer_travel_count = sum(len(l.travels_3d) for l in pva_layers)
    pva_travel_length_mm = sum(
        float(np.sum(np.linalg.norm(np.diff(t[:, :3], axis=0), axis=1)))
        for l in pva_layers
        for t in l.travels_3d
        if len(t) >= 2
    )
    pva_interlayer_jump_mm = 0.0
    for l_prev, l_next in zip(pva_layers[:-1], pva_layers[1:]):
        if l_prev.paths_3d and l_next.paths_3d:
            p0 = l_prev.paths_3d[-1][-1, :3]
            p1 = l_next.paths_3d[0][0, :3]
            pva_interlayer_jump_mm += float(np.linalg.norm(p1 - p0))
    pva_zero_e_connector_mm = sum(float(l.zero_e_connector_length_mm) for l in pva_layers)
    part_length_mm, part_feed_mm = _sum_stage_material(
        curved_source,
        layer_start=actual_pva_layers,
        layer_end=actual_pva_layers + actual_part_layers - 1,
    )

    soluble_summary: dict[str, object] = {
        "enabled": True,
        "mode": "freeform_conformal",
        "planner_version": "adaptive_nested_graded_v2",
        "stage_before_part": bool(sup.stage_before_part),
        "has_support": True,
        "pva_one_stroke_enabled": bool(one_stroke_enabled),
        "pva_body_spacing_mm": round(float(eff_body_spacing), 3),
        "pva_max_body_spacing_mm": round(
            float(DEFAULT_PRUSA_SUPPORT_MAX_SPACING_LINE_WIDTH_FACTOR * support_lw), 3
        ),
        "pva_layer_count": int(actual_pva_layers),
        "pva_body_layer_count": int(actual_flat_layers + actual_graded_layers),
        "pva_interface_layer_count": int(actual_iface_layers),
        "pva_flat_base_layers": int(actual_flat_layers),
        "pva_graded_layers": int(actual_graded_layers),
        "pva_stroke_count": int(pva_stroke_count),
        "pva_intralayer_travel_count": int(pva_intralayer_travel_count),
        "pva_travel_length_mm": round(float(pva_travel_length_mm), 2),
        "pva_interlayer_jump_mm": round(float(pva_interlayer_jump_mm), 2),
        "pva_zero_e_connector_length_mm": round(float(pva_zero_e_connector_mm), 2),
        "part_layer_count": int(actual_part_layers),
        "pva_flat_top_z_mm": round(float(pva_cradle_base_z_mm), 4),
        "pva_min_top_z_mm": round(float(pva_cradle_base_z_mm), 4),
        "pva_max_z_mm": round(float(pva_mapped_max_z), 4),
        "pva_flat_pad_z_mm": round(float(z_flat_pad_mm), 4),
        "pva_path_length_mm": round(float(pva_length_mm), 2),
        "pva_feed_mm": round(float(pva_feed_mm), 2),
        "pva_volume_mm3": round(float(pva_feed_mm * RESIN_FILAMENT_AREA_MM2), 1),
        "part_volume_mm3": round(float(part_feed_mm * RESIN_FILAMENT_AREA_MM2), 1),
        "pva_to_part_volume_ratio": (
            round(float(pva_feed_mm / part_feed_mm), 3) if part_feed_mm > 1e-6 else None
        ),
        "zhop_travel_count": 0,
        "heightfield": surface.to_metadata(),
        "unwarp_z_shift_mm": round(float(unwarp_z_shift), 4),
        "extrusion_thickness_ratio_range": [
            round(float(combined_comp.min_thickness_ratio), 3)
            if combined_comp.min_thickness_ratio is not None
            else None,
            round(float(combined_comp.max_thickness_ratio), 3)
            if combined_comp.max_thickness_ratio is not None
            else None,
        ],
        "clamped_extrusion_segment_count": int(combined_comp.clamped_segment_count),
        "overhang_audit": overhang_audit,
        "overlap_audit": overlap_audit,
        "collision_status": collision_audit["status"],
        "collision_message": collision_audit["message"],
        "collision_audit": collision_audit,
        "pause_safe_lift_mm": float(sup.pause_safe_lift_mm),
        "pause_park_offset_xy_mm": [
            float(sup.pause_park_offset_x_mm),
            float(sup.pause_park_offset_y_mm),
        ],
    }

    curved_source.meta["soluble_support"] = soluble_summary
    curved_source.meta["freeform_surface_heightfield"] = surface.to_metadata()
    if isinstance(curved_source.meta.get("material_stages"), list):
        for st in curved_source.meta["material_stages"]:
            if isinstance(st, dict) and st.get("role") == "support_pva":
                st["max_z_mm"] = round(float(pva_mapped_max_z), 4)
            elif isinstance(st, dict) and st.get("role") == "part_pla":
                st["max_z_mm"] = round(float(combined_mapping.mapped_z_bounds_mm[1]), 4)

    part_center_xy = (0.5 * extracted.size_xyz_mm[0], 0.5 * extracted.size_xyz_mm[1])
    return FreeformCurvedSupportResult(
        curved_source=curved_source,
        flat_source=flat_source,
        extracted=extracted,
        mapping_result=combined_mapping,
        compensation=combined_comp,
        collision_audit=collision_audit,
        soluble_support_summary=soluble_summary,
        unwarp_z_shift_mm=float(unwarp_z_shift),
        part_center_in_normalized_xy=part_center_xy,
    )


def _expand_footprint(
    footprint: Polygon | MultiPolygon,
    xy_expansion_mm: float,
) -> Polygon | MultiPolygon:
    geom = footprint
    if xy_expansion_mm > 1e-6:
        geom = geom.buffer(xy_expansion_mm, join_style=2)
    geom = geom.buffer(0.0)
    if geom.is_empty or not isinstance(geom, (Polygon, MultiPolygon)):
        raise ValueError("PVA support footprint is empty after expansion")
    return geom


def _build_gentle_thickness_schedule(
    *,
    total_height_mm: float,
    base_step_mm: float,
    max_step_mm: float,
) -> list[float]:
    """Build normalized cumulative progress ``t_1 < ... < t_N = 1.0`` with smooth step ramp-in.

    Starts near ``base_step_mm`` (1.0x nominal layer height) immediately above the flat
    first layer and eases gradually up toward ``max_step_mm`` over the first few layers so
    layer-to-layer thickness changes remain small and PVA stays well-squished throughout.
    """

    total = max(1e-6, float(total_height_mm))
    h_base = max(0.05, float(base_step_mm))
    h_cap = max(h_base, float(max_step_mm))
    if total <= h_cap + 1e-6:
        return [1.0]

    # Pick minimal layer count N that satisfies soft ramp-in weights without exceeding h_cap.
    n_min = max(2, int(math.ceil(total / h_cap)))
    for n_layers in range(n_min, n_min + 12):
        # Smooth ramp weights: first ~4 layers ramp smoothly from 1.0*h_base toward h_cap.
        raw_steps: list[float] = []
        ramp_span = min(4, max(1, n_layers // 2))
        for k in range(n_layers):
            alpha = min(1.0, float(k + 1) / float(ramp_span + 1))
            # Smoothstep 3a^2 - 2a^3 for C^1 gentle thickness transition.
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            raw_steps.append(h_base + s * (h_cap - h_base))
        raw_sum = sum(raw_steps)
        if raw_sum >= total - 1e-6:
            scale = total / raw_sum
            scaled = [v * scale for v in raw_steps]
            if max(scaled) <= h_cap + 1e-5:
                cum = 0.0
                out: list[float] = []
                for v in scaled[:-1]:
                    cum += v
                    out.append(min(1.0, cum / total))
                out.append(1.0)
                return out

    # Uniform fallback bounded by h_cap.
    n_u = max(1, int(math.ceil(total / h_cap)))
    return [float(i) / float(n_u) for i in range(1, n_u + 1)]


def _smooth_min_quadratic(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    """C^1-continuous quadratic smooth minimum satisfying smin(a, b) <= min(a, b)."""

    if radius <= 1e-9:
        return np.minimum(a, b)
    h = np.maximum(0.0, radius - np.abs(a - b))
    return np.minimum(a, b) - (h * h) / (4.0 * radius)


def _mask_to_polygon(
    mask: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    step_mm: float,
    clip_poly: Polygon | MultiPolygon,
    *,
    min_area_mm2: float,
) -> Polygon | MultiPolygon | None:
    """Convert a boolean grid mask into a clean 2-D polygon clipped to ``clip_poly``."""

    iy, ix = np.nonzero(mask)
    if iy.size == 0:
        return None
    half = 0.5 * step_mm
    cells = [
        box(float(xs[c]) - half, float(ys[r]) - half, float(xs[c]) + half, float(ys[r]) + half)
        for r, c in zip(iy.tolist(), ix.tolist())
    ]
    merged = unary_union(cells).buffer(0.0)
    # Remove single-cell stair-stepping spurs while preserving narrow ridges.
    smooth_r = 0.45 * step_mm
    cleaned = merged.buffer(smooth_r, join_style=2).buffer(-smooth_r, join_style=2).buffer(0.0)
    if cleaned.is_empty:
        cleaned = merged
    clipped = cleaned.intersection(clip_poly).buffer(0.0)
    if clipped.is_empty:
        return None
    polys = _extract_polygons(clipped, min_area_mm2=min_area_mm2)
    if not polys:
        return None
    result = unary_union(polys).buffer(0.0)
    if result.is_empty or not isinstance(result, (Polygon, MultiPolygon)):
        return None
    return result


def _extract_polygons(geom, *, min_area_mm2: float = 1e-4) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area >= min_area_mm2 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub, min_area_mm2=min_area_mm2))
        return out
    return []


def _extract_lines(geom, *, min_len_mm: float = 0.25) -> list[np.ndarray]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        if geom.length < min_len_mm:
            return []
        coords = np.asarray(geom.coords, dtype=np.float64)
        return [coords[:, :2]] if coords.shape[0] >= 2 else []
    if isinstance(geom, (MultiLineString, GeometryCollection)):
        out: list[np.ndarray] = []
        for sub in geom.geoms:
            out.extend(_extract_lines(sub, min_len_mm=min_len_mm))
        return out
    return []


def _anchored_grid_coords(lo: float, hi: float, spacing: float) -> np.ndarray:
    """Place uniformly spaced coordinates anchored cleanly to both ``lo`` and ``hi``."""

    span = hi - lo
    if span <= 1e-6:
        return np.array([0.5 * (lo + hi)], dtype=np.float64)
    if span <= spacing * 0.6:
        return np.array([0.5 * (lo + hi)], dtype=np.float64)
    count = max(1, int(round(span / spacing)))
    return np.linspace(lo, hi, count + 1, dtype=np.float64)


def _clip_segment_to_poly(
    p0: tuple[float, float],
    p1: tuple[float, float],
    poly: Polygon | MultiPolygon,
    *,
    min_len_mm: float,
) -> list[np.ndarray]:
    seg = LineString([p0, p1])
    inter = seg.intersection(poly)
    return _extract_lines(inter, min_len_mm=min_len_mm)


def _build_global_lattice_blueprint(
    base_poly: Polygon | MultiPolygon,
    surface: MeshHeightFieldSurface,
    *,
    pattern: str,
    spacing_mm: float,
    line_width: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build globally aligned 2-D lattice lines shared across all nested support body layers.

    Returns ``(primary_lines, secondary_lines)`` in part XY coordinates.
    Because every layer ``k`` clips this exact same fixed line set to its
    strictly nested polygon ``Omega_k <= Omega_{k-1}``, every upper support rib
    rests 100% directly atop the identical lower rib with zero mid-air overhang.
    """

    bx0, by0, bx1, by1 = base_poly.bounds
    inset = 0.5 * line_width
    ix0 = bx0 + inset
    ix1 = bx1 - inset
    iy0 = by0 + inset
    iy1 = by1 - inset
    if ix1 <= ix0:
        ix0 = ix1 = 0.5 * (bx0 + bx1)
    if iy1 <= iy0:
        iy0 = iy1 = 0.5 * (by0 + by1)
    pad = max(2.0, spacing_mm)

    if pattern == "honeycomb":
        # Globally aligned true touching zigzag honeycomb walls: peak meets adjacent row trough
        # using exact realized row spacing so unary_union nodes every cell into 1 connected graph.
        pitch = max(line_width * 2.2, spacing_mm)
        ys = _anchored_grid_coords(iy0, iy1, pitch)
        row_step = float(ys[1] - ys[0]) if len(ys) >= 2 else pitch
        amp = 0.50 * row_step + 0.02
        half_wave = 0.65 * row_step
        xs_sample = np.arange(bx0 - pad, bx1 + pad + half_wave, half_wave, dtype=np.float64)
        primary: list[np.ndarray] = []
        for row_idx, y_center in enumerate(ys):
            sign = 1.0 if (row_idx % 2 == 0) else -1.0
            pts: list[tuple[float, float]] = []
            for seg_i, xv in enumerate(xs_sample):
                phase = seg_i % 4
                dy = sign * amp if phase in (0, 1) else -sign * amp
                pts.append((float(xv), float(y_center + dy)))
            if len(pts) >= 2:
                primary.append(np.asarray(pts, dtype=np.float64))
        # Add sparse anchored vertical ties so every receding honeycomb layer stays 1 connected graph.
        xs_ties = _anchored_grid_coords(ix0, ix1, max(pitch * 2.5, line_width * 6.0))
        secondary: list[np.ndarray] = [
            np.asarray([[float(xv), by0 - pad], [float(xv), by1 + pad]], dtype=np.float64)
            for xv in xs_ties
        ]
        return primary, secondary

    # Detect dominant height gradient axis so primary ribs run along the slope
    # (terminating smoothly against H(x, y) without stair-stepping gaps).
    mask = surface.footprint_mask
    gx_rms = float(np.sqrt(np.mean(surface.dz_dx_grid[mask] ** 2))) if np.any(mask) else 1.0
    gy_rms = float(np.sqrt(np.mean(surface.dz_dy_grid[mask] ** 2))) if np.any(mask) else 0.0
    slope_along_x = gx_rms >= gy_rms

    if pattern == "rectilinear":
        # Material-minimal parallel walls along dominant slope + sparse anti-tip cross ties.
        if slope_along_x:
            ys = _anchored_grid_coords(iy0, iy1, spacing_mm)
            xs = _anchored_grid_coords(ix0, ix1, max(spacing_mm * 2.5, line_width * 6.0))
            primary = [
                np.asarray([[bx0 - pad, float(y)], [bx1 + pad, float(y)]], dtype=np.float64)
                for y in ys
            ]
            secondary = [
                np.asarray([[float(x), by0 - pad], [float(x), by1 + pad]], dtype=np.float64)
                for x in xs
            ]
        else:
            xs = _anchored_grid_coords(ix0, ix1, spacing_mm)
            ys = _anchored_grid_coords(iy0, iy1, max(spacing_mm * 2.5, line_width * 6.0))
            primary = [
                np.asarray([[float(x), by0 - pad], [float(x), by1 + pad]], dtype=np.float64)
                for x in xs
            ]
            secondary = [
                np.asarray([[bx0 - pad, float(y)], [bx1 + pad, float(y)]], dtype=np.float64)
                for y in ys
            ]
        return primary, secondary

    # Default "rectilinear-grid": full orthogonal globally-anchored open-flow grid.
    xs = _anchored_grid_coords(ix0, ix1, spacing_mm)
    ys = _anchored_grid_coords(iy0, iy1, spacing_mm)
    x_lines = [
        np.asarray([[bx0 - pad, float(y)], [bx1 + pad, float(y)]], dtype=np.float64)
        for y in ys
    ]
    y_lines = [
        np.asarray([[float(x), by0 - pad], [float(x), by1 + pad]], dtype=np.float64)
        for x in xs
    ]
    if slope_along_x:
        return x_lines, y_lines
    return y_lines, x_lines


def _clip_blueprint_to_layer(
    primary_lines: list[np.ndarray],
    secondary_lines: list[np.ndarray],
    layer_poly: Polygon | MultiPolygon,
    *,
    line_width: float,
    with_sheath: bool,
    is_buildplate_layer: bool,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Clip the globally aligned lattice lines to ``layer_poly`` (with inset)."""

    inset_poly = layer_poly.buffer(-0.45 * line_width, join_style=2).buffer(0.0)
    clip_target = inset_poly if (not inset_poly.is_empty and inset_poly.area > 1e-3) else layer_poly
    min_seg = max(0.8, 0.5 * line_width)

    prim_clipped: list[np.ndarray] = []
    for line in primary_lines:
        inter = LineString(line).intersection(clip_target)
        prim_clipped.extend(_extract_lines(inter, min_len_mm=min_seg))

    sec_clipped: list[np.ndarray] = []
    for line in secondary_lines:
        inter = LineString(line).intersection(clip_target)
        sec_clipped.extend(_extract_lines(inter, min_len_mm=min_seg))

    # Optional outer sheath or buildplate anchor ring (never float an unsupported edge).
    if with_sheath or (is_buildplate_layer and not prim_clipped and not sec_clipped):
        for poly in _extract_polygons(clip_target, min_area_mm2=1e-2):
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)[:, :2]
            if len(ext) >= 3:
                prim_clipped.append(ext)

    # Guarantee very narrow peak strips (e.g. top ridge width ~2-3 mm) retain at least
    # one backbone stroke aligned with the clipped polygon interior.
    if not prim_clipped and not sec_clipped:
        for poly in _extract_polygons(layer_poly, min_area_mm2=1e-2):
            x0, y0, x1, y1 = poly.bounds
            if (x1 - x0) >= (y1 - y0):
                ym = 0.5 * (y0 + y1)
                prim_clipped.extend(
                    _clip_segment_to_poly((x0, ym), (x1, ym), poly, min_len_mm=0.4)
                )
            else:
                xm = 0.5 * (x0 + x1)
                prim_clipped.extend(
                    _clip_segment_to_poly((xm, y0), (xm, y1), poly, min_len_mm=0.4)
                )

    return prim_clipped, sec_clipped


def _generate_parallel_hatches_xy(
    poly: Polygon | MultiPolygon,
    *,
    pitch_mm: float,
    angle_deg: float,
    line_width: float,
    include_perimeter: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate clean rotated parallel hatches with serpentine connection + optional perimeter.

    Returns ``(contours_xy, hatch_chains_xy)`` so one-stroke stitching can rotate
    the contour seam to meet the hatch entry cleanly.
    """

    inset_poly = poly.buffer(-0.5 * line_width, join_style=2).buffer(0.0)
    if inset_poly.is_empty:
        inset_poly = poly
    hatch_poly = (
        inset_poly.buffer(-0.35 * line_width, join_style=2).buffer(0.0)
        if include_perimeter
        else inset_poly
    )
    if hatch_poly.is_empty:
        hatch_poly = inset_poly

    contours: list[np.ndarray] = []
    hatches: list[np.ndarray] = []
    if include_perimeter:
        for sub in _extract_polygons(inset_poly, min_area_mm2=1e-2):
            ext = np.asarray(sub.exterior.coords, dtype=np.float64)[:, :2]
            if len(ext) >= 3:
                contours.append(ext)
            for hole in sub.interiors:
                h_coords = np.asarray(hole.coords, dtype=np.float64)[:, :2]
                if len(h_coords) >= 3:
                    contours.append(h_coords)

    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Direction along hatch line = (ca, sa); perpendicular sweep = (-sa, ca).
    d_vec = np.array([ca, sa], dtype=np.float64)
    n_vec = np.array([-sa, ca], dtype=np.float64)

    bx0, by0, bx1, by1 = hatch_poly.bounds
    corners = np.array(
        [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]],
        dtype=np.float64,
    )
    u_proj = corners @ d_vec
    v_proj = corners @ n_vec
    u_min, u_max = float(u_proj.min()) - 2.0, float(u_proj.max()) + 2.0
    v_min, v_max = float(v_proj.min()), float(v_proj.max())
    if v_max - v_min < 1e-4:
        return contours, hatches

    n_lines = max(1, int(math.ceil((v_max - v_min) / max(0.2, pitch_mm))))
    vs = np.linspace(v_min + 0.25 * pitch_mm, v_max - 0.25 * pitch_mm, max(1, n_lines))
    if len(vs) == 1:
        vs = np.array([0.5 * (v_min + v_max)], dtype=np.float64)

    raw_rows: list[list[np.ndarray]] = []
    min_seg = max(0.6, 0.35 * line_width)
    for row_i, v_val in enumerate(vs):
        p0 = u_min * d_vec + v_val * n_vec
        p1 = u_max * d_vec + v_val * n_vec
        segs = _extract_lines(LineString([p0, p1]).intersection(hatch_poly), min_len_mm=min_seg)
        if not segs:
            continue
        # Sort segments along hatch direction (alternating for serpentine).
        segs.sort(key=lambda s: float(np.mean(s @ d_vec)), reverse=bool(row_i % 2))
        ordered_row: list[np.ndarray] = []
        for s in segs:
            proj0 = float(s[0] @ d_vec)
            proj1 = float(s[-1] @ d_vec)
            want_rev = bool(row_i % 2)
            if (not want_rev and proj0 > proj1) or (want_rev and proj0 < proj1):
                s = s[::-1]
            ordered_row.append(s)
        raw_rows.append(ordered_row)

    # Stitch adjacent serpentine hatches when the short connector lies inside inset_poly.
    max_bridge_connect = max(pitch_mm * 1.9, line_width * 2.2)
    current_chain: list[np.ndarray] = []
    for row in raw_rows:
        for seg in row:
            if not current_chain:
                current_chain.append(seg)
                continue
            prev_end = current_chain[-1][-1]
            next_start = seg[0]
            gap = float(np.linalg.norm(next_start - prev_end))
            if gap <= max_bridge_connect:
                connector = LineString([prev_end, next_start])
                if inset_poly.buffer(0.15 * line_width).covers(connector):
                    current_chain.append(seg)
                    continue
            hatches.append(np.vstack(current_chain))
            current_chain = [seg]
    if current_chain:
        hatches.append(np.vstack(current_chain))
    return contours, hatches


def _generate_concentric_interface_xy(
    poly: Polygon | MultiPolygon,
    *,
    pitch_mm: float,
    line_width: float,
) -> list[np.ndarray]:
    """Generate concentric inward offset rings for concentric conformal interface."""

    paths: list[np.ndarray] = []
    current = poly.buffer(-0.5 * line_width, join_style=2).buffer(0.0)
    step = max(0.4, pitch_mm)
    for _ in range(256):
        if current.is_empty:
            break
        polys = _extract_polygons(current, min_area_mm2=0.25)
        if not polys:
            break
        for sub in polys:
            ext = np.asarray(sub.exterior.coords, dtype=np.float64)[:, :2]
            if len(ext) >= 3:
                paths.append(ext)
            for hole in sub.interiors:
                h_coords = np.asarray(hole.coords, dtype=np.float64)[:, :2]
                if len(h_coords) >= 3:
                    paths.append(h_coords)
        current = current.buffer(-step, join_style=2).buffer(0.0)
    return paths


def _order_paths_nearest(
    paths_xy: list[np.ndarray],
    start_xy: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Greedy nearest-endpoint path ordering with automatic stroke reversal."""

    if len(paths_xy) <= 1:
        return list(paths_xy)
    remaining = list(range(len(paths_xy)))
    ordered: list[np.ndarray] = []
    if start_xy is None:
        # Start near lower-left corner for deterministic clean motion.
        best_idx = min(
            remaining,
            key=lambda i: float(paths_xy[i][0, 0] + paths_xy[i][0, 1]),
        )
        cur = paths_xy[best_idx]
        remaining.remove(best_idx)
        ordered.append(cur)
        cursor = cur[-1]
    else:
        cursor = np.asarray(start_xy, dtype=np.float64)

    while remaining:
        best_i = remaining[0]
        best_rev = False
        best_d = float("inf")
        for idx in remaining:
            p = paths_xy[idx]
            d0 = float(np.hypot(p[0, 0] - cursor[0], p[0, 1] - cursor[1]))
            if d0 < best_d:
                best_d = d0
                best_i = idx
                best_rev = False
            d1 = float(np.hypot(p[-1, 0] - cursor[0], p[-1, 1] - cursor[1]))
            if d1 < best_d:
                best_d = d1
                best_i = idx
                best_rev = True
        chosen = paths_xy[best_i][::-1].copy() if best_rev else paths_xy[best_i]
        remaining.remove(best_i)
        ordered.append(chosen)
        cursor = chosen[-1]
    return ordered


def _subdivide_polyline_xy(xy: np.ndarray, max_seg_mm: float) -> np.ndarray:
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return pts
    out: list[np.ndarray] = [pts[0]]
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        seg_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if seg_len > max_seg_mm:
            n_sub = max(2, int(math.ceil(seg_len / max_seg_mm)))
            for k in range(1, n_sub):
                t = k / n_sub
                out.append(p0 + t * (p1 - p0))
        if seg_len > 1e-7:
            out.append(p1)
    if len(out) < 2:
        return pts[:2]
    return np.asarray(out, dtype=np.float64)


def _rounded_bead_e_per_mm(line_width_mm: float, local_h_mm: float) -> float:
    """Prusa-consistent filament feed per XY mm for rounded-rectangle bead cross section."""

    h = max(1e-4, float(local_h_mm))
    w = max(h, float(line_width_mm))
    area = (w - h * (1.0 - math.pi * 0.25)) * h
    return area / RESIN_FILAMENT_AREA_MM2


def _subdivide_run_xy(
    points_xy: np.ndarray,
    segment_extrude: np.ndarray,
    max_seg_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide a one-stroke polyline while preserving exact per-segment extrusion flags."""

    pts = np.asarray(points_xy, dtype=np.float64)
    flags = np.asarray(segment_extrude, dtype=bool)
    if pts.ndim != 2 or len(pts) < 2:
        return pts, flags
    out_pts: list[np.ndarray] = [pts[0]]
    out_flags: list[bool] = []
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        flag = bool(flags[i]) if i < len(flags) else True
        seg_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if seg_len <= 1e-7:
            continue
        if seg_len > max_seg_mm:
            n_sub = max(2, int(math.ceil(seg_len / max_seg_mm)))
            for k in range(1, n_sub):
                t = k / n_sub
                out_pts.append(p0 + t * (p1 - p0))
                out_flags.append(flag)
        out_pts.append(p1)
        out_flags.append(flag)
    if len(out_pts) < 2:
        return pts[:2], np.array([bool(flags[0]) if len(flags) else True], dtype=bool)
    return np.asarray(out_pts, dtype=np.float64), np.asarray(out_flags, dtype=bool)


def _project_runs_to_curved_layer(
    *,
    runs: list[OneStrokeSegmentRun],
    top_field: _GridField,
    prev_built_field: _GridField,
    nominal_flat_z_mm: float,
    nominal_layer_h_mm: float,
    line_width_mm: float,
    min_ratio: float,
    max_ratio: float,
    start_cursor_xy: np.ndarray | None,
    attenuate_self_crossings: bool = False,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[dict[str, object]],
    list[float],
    list[float],
    list[float],
    int,
    float,
    np.ndarray | None,
]:
    """Project one-stroke 2-D runs onto ``top_field`` with exact variable ``E`` & ``dE=0`` glides."""

    paths_3d: list[np.ndarray] = []
    paths_flat: list[np.ndarray] = []
    extrusions: list[np.ndarray] = []
    travels_3d: list[np.ndarray] = []
    travels_flat: list[np.ndarray] = []
    motions: list[dict[str, object]] = []
    thickness_ratios: list[float] = []
    local_heights_mm: list[float] = []
    length_ratios: list[float] = []
    clamped_segments = 0
    zero_e_length_mm = 0.0

    cumulative_e = 0.0
    prev_end_3d: np.ndarray | None = None
    prev_end_flat: np.ndarray | None = None

    # Spatial grid hash (3x3 neighborhood) for exact O(1) self-crossing attenuation inside lattices.
    cross_radius = max(0.35, 0.45 * line_width_mm)
    cross_radius_sq = cross_radius * cross_radius
    cell_size = cross_radius
    occupied_cells: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}

    for run in runs:
        xy, seg_ext = _subdivide_run_xy(run.points_xy, run.segment_extrude, _MAX_SUPPORT_SEGMENT_MM)
        if len(xy) < 2:
            continue
        xs = xy[:, 0]
        ys = xy[:, 1]
        zs = top_field.height(xs, ys)
        gx, gy = top_field.gradient(xs, ys)
        a, b, c = kuka_abc_for_surface(gx, gy)
        pts_3d = np.column_stack((xs, ys, zs, a, b, c))
        pts_flat = np.column_stack((xs, ys, np.full_like(xs, nominal_flat_z_mm)))

        mids_x = 0.5 * (xs[:-1] + xs[1:])
        mids_y = 0.5 * (ys[:-1] + ys[1:])
        dx = np.diff(xs)
        dy = np.diff(ys)
        ds_xy = np.hypot(dx, dy)
        ds_3d = np.linalg.norm(np.diff(pts_3d[:, :3], axis=0), axis=1)

        z_top_mid = top_field.height(mids_x, mids_y)
        z_bot_mid = prev_built_field.height(mids_x, mids_y)
        raw_h = np.maximum(0.0, z_top_mid - z_bot_mid)
        raw_ratio = raw_h / max(1e-6, nominal_layer_h_mm)
        applied_ratio = np.clip(raw_ratio, min_ratio, max_ratio)
        applied_h = applied_ratio * nominal_layer_h_mm

        e_prof = np.empty(len(xy), dtype=np.float64)
        e_prof[0] = cumulative_e
        for seg_i in range(len(ds_xy)):
            seg_xy = float(ds_xy[seg_i])
            if seg_xy <= 1e-9:
                e_prof[seg_i + 1] = e_prof[seg_i]
                continue
            if not bool(seg_ext[seg_i]):
                # Zero-extrusion skeleton glide: no material deposited, no Z-lift needed.
                e_prof[seg_i + 1] = e_prof[seg_i]
                zero_e_length_mm += float(ds_3d[seg_i])
                continue

            r_raw = float(raw_ratio[seg_i])
            r_app = float(applied_ratio[seg_i])
            h_app = float(applied_h[seg_i])
            if r_raw < min_ratio - 1e-9 or r_raw > max_ratio + 1e-9:
                clamped_segments += 1
            thickness_ratios.append(r_app)
            local_heights_mm.append(h_app)
            length_ratios.append(float(ds_3d[seg_i]) / seg_xy)

            cross_factor = 1.0
            if attenuate_self_crossings:
                mx = float(mids_x[seg_i])
                my = float(mids_y[seg_i])
                ux = float(dx[seg_i]) / seg_xy
                uy = float(dy[seg_i]) / seg_xy
                cx = int(math.floor(mx / cell_size))
                cy = int(math.floor(my / cell_size))
                hit_cross = False
                for ox in (-1, 0, 1):
                    if hit_cross:
                        break
                    for oy in (-1, 0, 1):
                        bucket = occupied_cells.get((cx + ox, cy + oy))
                        if not bucket:
                            continue
                        for px_b, py_b, ux_b, uy_b in bucket:
                            if (mx - px_b) ** 2 + (my - py_b) ** 2 <= cross_radius_sq:
                                if abs(ux_b * ux + uy_b * uy) < 0.55:
                                    hit_cross = True
                                    break
                        if hit_cross:
                            break
                if hit_cross:
                    cross_factor = _CROSSING_EXTRUSION_SCALE
                occupied_cells.setdefault((cx, cy), []).append((mx, my, ux, uy))

            de = _rounded_bead_e_per_mm(line_width_mm, h_app) * seg_xy * cross_factor
            e_prof[seg_i + 1] = e_prof[seg_i] + de
        cumulative_e = float(e_prof[-1])

        if prev_end_3d is not None and prev_end_flat is not None:
            gap_xy = float(np.hypot(pts_3d[0, 0] - prev_end_3d[0], pts_3d[0, 1] - prev_end_3d[1]))
            if gap_xy > 1e-4:
                travel_3d = _build_safe_surface_travel(prev_end_3d, pts_3d[0], top_field)
                travel_flat = np.vstack((prev_end_flat, pts_flat[0])).astype(np.float64)
                motions.append({"kind": "travel", "index": len(travels_3d)})
                travels_3d.append(travel_3d)
                travels_flat.append(travel_flat)

        motions.append({"kind": "deposit", "index": len(paths_3d)})
        paths_3d.append(pts_3d)
        paths_flat.append(pts_flat)
        extrusions.append(e_prof)
        prev_end_3d = pts_3d[-1]
        prev_end_flat = pts_flat[-1]

    last_cursor = prev_end_3d[:2].copy() if prev_end_3d is not None else start_cursor_xy
    return (
        paths_3d,
        paths_flat,
        extrusions,
        travels_3d,
        travels_flat,
        motions,
        thickness_ratios,
        local_heights_mm,
        length_ratios,
        clamped_segments,
        zero_e_length_mm,
        last_cursor,
    )


def _project_xy_paths_to_curved_layer(
    *,
    primary_xy: list[np.ndarray],
    secondary_xy: list[np.ndarray],
    top_field: _GridField,
    prev_built_field: _GridField,
    nominal_flat_z_mm: float,
    nominal_layer_h_mm: float,
    line_width_mm: float,
    min_ratio: float,
    max_ratio: float,
    start_cursor_xy: np.ndarray | None,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[dict[str, object]],
    list[float],
    list[float],
    list[float],
    int,
    float,
    np.ndarray | None,
]:
    """Legacy multi-stroke projection (used when one-stroke optimization is disabled)."""

    ordered_prim = _order_paths_nearest(primary_xy, start_cursor_xy)
    cursor = ordered_prim[-1][-1] if ordered_prim else start_cursor_xy
    ordered_sec = _order_paths_nearest(secondary_xy, cursor)
    runs = [
        OneStrokeSegmentRun(p, np.ones(len(p) - 1, dtype=bool))
        for p in (ordered_prim + ordered_sec)
        if len(p) >= 2
    ]
    return _project_runs_to_curved_layer(
        runs=runs,
        top_field=top_field,
        prev_built_field=prev_built_field,
        nominal_flat_z_mm=nominal_flat_z_mm,
        nominal_layer_h_mm=nominal_layer_h_mm,
        line_width_mm=line_width_mm,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        start_cursor_xy=start_cursor_xy,
        attenuate_self_crossings=bool(ordered_prim and ordered_sec),
    )


def _build_safe_surface_travel(
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    surface_field: _GridField,
    *,
    z_lift_mm: float = 0.6,
) -> np.ndarray:
    """Route intra-layer PVA travel above the local curved layer surface to avoid scraping."""

    p0 = np.asarray(start_pose, dtype=np.float64)
    p1 = np.asarray(end_pose, dtype=np.float64)
    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    n_samples = max(2, int(math.ceil(dist / 3.0)) + 1)
    ts = np.linspace(0.0, 1.0, n_samples)
    xs = p0[0] + ts * (p1[0] - p0[0])
    ys = p0[1] + ts * (p1[1] - p0[1])
    z_surf = surface_field.height(xs, ys)
    z_lin = p0[2] + ts * (p1[2] - p0[2])
    peak_z = float(max(np.max(z_surf) + z_lift_mm, np.max(z_lin) + 0.25))
    if np.max(z_surf - z_lin) <= 0.15 and dist <= 6.0:
        return np.vstack((p0, p1))
    mid0 = p0.copy()
    mid0[2] = peak_z
    mid1 = p1.copy()
    mid1[2] = peak_z
    return np.vstack((p0, mid0, mid1, p1))


def _build_adaptive_pva_support_layers(
    *,
    surface: MeshHeightFieldSurface,
    pva_footprint: Polygon | MultiPolygon,
    layer_h: float,
    first_h: float,
    line_width: float,
    max_ratio: float,
    min_ratio: float,
    flat_base_layers: int,
    iface_layers: int,
    support_config: PrusaSupportConfig,
    one_stroke_enabled: bool = True,
    initial_start_xy: np.ndarray | None = None,
) -> tuple[list[_PlannedPvaLayer], float, float, int, int, int]:
    """Plan and generate Stage 0 PVA support layers (zero wasted flat slabs, zero overhang)."""

    ny, nx = surface.z_grid.shape
    xs = surface.x0_mm + np.arange(nx, dtype=np.float64) * surface.step_mm
    ys = surface.y0_mm + np.arange(ny, dtype=np.float64) * surface.step_mm
    gx_grid, gy_grid = np.meshgrid(xs, ys)
    in_pva_mask = contains_xy(pva_footprint, gx_grid, gy_grid)
    if not np.any(in_pva_mask):
        in_pva_mask = surface.footprint_mask.copy()

    h_grid = np.maximum(0.0, surface.z_grid)
    h_max = float(np.max(h_grid[in_pva_mask])) if np.any(in_pva_mask) else float(surface.max_height_mm)
    max_slope_tan = math.tan(math.radians(float(surface.slope_limit_deg)))

    h_max_step = max(layer_h * 1.1, max_ratio * layer_h)
    h_min_active = max(0.14, (min_ratio + 0.05) * layer_h)
    min_island_area = max(1.0, 0.8 * line_width * line_width)

    body_spacing = effective_support_body_spacing_mm(float(support_config.spacing_mm), line_width)
    iface_gap = max(0.0, float(support_config.interface_spacing_mm))
    iface_dense_pitch = max(line_width * 0.85, line_width + iface_gap)

    planned: list[_PlannedPvaLayer] = []
    z_built = np.zeros_like(h_grid, dtype=np.float64)
    cursor_xy: np.ndarray | None = initial_start_xy
    nominal_flat_z = 0.0

    # Global non-overlapping serpentine wall blueprint shared across all support layers.
    mask_fp = surface.footprint_mask
    gx_rms = float(np.sqrt(np.mean(surface.dz_dx_grid[mask_fp] ** 2))) if np.any(mask_fp) else 1.0
    gy_rms = float(np.sqrt(np.mean(surface.dz_dy_grid[mask_fp] ** 2))) if np.any(mask_fp) else 0.0

    wall_blueprint: CorrugatedWallBlueprint = build_non_overlapping_wall_blueprint(
        pva_footprint,
        gx_rms=gx_rms,
        gy_rms=gy_rms,
        pattern=str(support_config.pattern),
        spacing_mm=body_spacing,
        line_width=line_width,
    )
    prev_wall_segments_uv: dict[int, list[np.ndarray]] | None = None

    def _project_serpentine_body_layer(
        layer_poly: Polygon | MultiPolygon,
        top_field: _GridField,
        prev_field: _GridField,
        nom_z: float,
        nom_h: float,
        cur_xy: np.ndarray | None,
    ):
        nonlocal prev_wall_segments_uv
        runs, curr_walls_uv, _end_xy = plan_non_overlapping_serpentine_layer(
            wall_blueprint,
            layer_poly,
            prev_wall_segments_uv=prev_wall_segments_uv,
            line_width=line_width,
            start_cursor_xy=cur_xy,
            allow_u_turn_connect=one_stroke_enabled,
        )
        if not runs:
            return None
        prev_wall_segments_uv = curr_walls_uv
        return _project_runs_to_curved_layer(
            runs=runs,
            top_field=top_field,
            prev_built_field=prev_field,
            nominal_flat_z_mm=nom_z,
            nominal_layer_h_mm=nom_h,
            line_width_mm=line_width,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            start_cursor_xy=cur_xy,
            attenuate_self_crossings=False,
        )

    # Phase A (optional, default 0 layers): user-requested extra flat adhesion layers.
    actual_flat_layers = 0
    z_flat_pad = 0.0
    for f_idx in range(flat_base_layers):
        step_h = first_h if f_idx == 0 else layer_h
        z_next = z_flat_pad + step_h
        prev_field = _GridField.from_grid(surface.x0_mm, surface.y0_mm, surface.step_mm, z_built)
        next_grid = np.full_like(h_grid, z_next)
        top_field = _GridField.from_grid(surface.x0_mm, surface.y0_mm, surface.step_mm, next_grid)
        nominal_flat_z = z_next
        proj = _project_serpentine_body_layer(
            pva_footprint,
            top_field,
            prev_field,
            nominal_flat_z,
            step_h,
            cursor_xy,
        )
        if proj is None:
            continue
        (
            p3d,
            pfl,
            ext,
            t3d,
            tfl,
            mot,
            tr,
            lh,
            lr,
            clamped,
            zero_e_len,
            cursor_xy,
        ) = proj
        planned.append(
            _PlannedPvaLayer(
                kind="flat_base",
                role="support",
                alpha_equiv=0.0,
                nominal_flat_z_mm=nominal_flat_z,
                polygon=pva_footprint,
                top_field=top_field,
                prev_built_field=prev_field,
                paths_3d=p3d,
                paths_flat=pfl,
                extrusions=ext,
                travels_3d=t3d,
                travels_flat=tfl,
                motions=mot,
                thickness_ratios=tr,
                local_heights_mm=lh,
                length_ratios=lr,
                clamped_segments=clamped,
                zero_e_connector_length_mm=zero_e_len,
            )
        )
        z_built = np.where(in_pva_mask, z_next, z_built)
        z_flat_pad = z_next
        actual_flat_layers += 1

    # Phase B: Strictly nested C^1 smooth curvature-graded support body filling 0 .. H(x, y).
    # When flat_base_layers == 0, the very first build-plate layer (L00) is strictly flat at
    # z = first_h (zero curvature, zero nozzle tilt, exact first_layer_height bed adhesion)
    # across H >= first_h while keeping trailing edges (H < first_h) un-elevated.
    # Subsequent layers smoothly ramp BOTH height and curvature from 0% -> 100% via:
    #     P(t) = base_rel + t * ((1 - t) * R_max + t * R(x, y)),   t in (0, 1]
    # whose slope & curvature scale strictly as t^2 * grad/Hess(H) while max step <= R_max / N.
    actual_graded_layers = 0
    if h_max >= h_min_active:
        prev_active_poly: Polygon | MultiPolygon = pva_footprint
        prev_active_mask = in_pva_mask.copy()
        prev_target_rel = np.zeros_like(h_grid, dtype=np.float64)
        base_rel = 0.0

        # Step B0: Strictly flat build-plate adhesion layer at exact z = first_h (only where H >= first_h).
        if flat_base_layers == 0 and h_max >= first_h - 1e-6:
            first_mask = in_pva_mask & (h_grid >= first_h - 1e-6)
            first_poly = _mask_to_polygon(
                first_mask,
                xs,
                ys,
                surface.step_mm,
                prev_active_poly,
                min_area_mm2=min_island_area,
            )
            if first_poly is not None and not first_poly.is_empty:
                wall_blueprint = build_non_overlapping_wall_blueprint(
                    first_poly,
                    gx_rms=gx_rms,
                    gy_rms=gy_rms,
                    pattern=str(support_config.pattern),
                    spacing_mm=body_spacing,
                    line_width=line_width,
                )
                prev_wall_segments_uv = None

                prev_field = _GridField.from_grid(surface.x0_mm, surface.y0_mm, surface.step_mm, z_built)
                flat_first_grid = np.full_like(h_grid, first_h, dtype=np.float64)
                top_field = _GridField.from_grid(surface.x0_mm, surface.y0_mm, surface.step_mm, flat_first_grid)
                nominal_flat_z += first_h
                proj = _project_serpentine_body_layer(
                    first_poly,
                    top_field,
                    prev_field,
                    nominal_flat_z,
                    first_h,
                    cursor_xy,
                )
                if proj is not None and proj[0]:
                    (
                        p3d,
                        pfl,
                        ext,
                        t3d,
                        tfl,
                        mot,
                        tr,
                        lh,
                        lr,
                        clamped,
                        zero_e_len,
                        cursor_xy,
                    ) = proj
                    in_layer = contains_xy(first_poly, gx_grid, gy_grid)
                    z_built = np.where(in_layer, first_h, z_built)
                    prev_active_poly = first_poly
                    prev_active_mask = in_layer
                    prev_target_rel = np.minimum(h_grid, first_h)
                    base_rel = first_h
                    actual_graded_layers += 1

                    planned.append(
                        _PlannedPvaLayer(
                            kind="graded_body",
                            role="support",
                            alpha_equiv=0.0,
                            nominal_flat_z_mm=nominal_flat_z,
                            polygon=first_poly,
                            top_field=top_field,
                            prev_built_field=prev_field,
                            paths_3d=p3d,
                            paths_flat=pfl,
                            extrusions=ext,
                            travels_3d=t3d,
                            travels_flat=tfl,
                            motions=mot,
                            thickness_ratios=tr,
                            local_heights_mm=lh,
                            length_ratios=lr,
                            clamped_segments=clamped,
                            zero_e_connector_length_mm=zero_e_len,
                        )
                    )

        # Step B1..BN: Smooth curvature-ramping layers with gentle, gradual thickness progression.
        # Cap body peak step conservatively (<= min(max_ratio, 1.40) * layer_h) and ramp step
        # thickness gently upward from 1.0 * layer_h over the first few layers so viscoelastic PVA
        # stays well-squished (w/h >= 2.9) with minimal layer-to-layer thickness jump.
        r_grid = np.maximum(0.0, h_grid - base_rel)
        r_max = float(np.max(r_grid[prev_active_mask])) if np.any(prev_active_mask) else 0.0
        if r_max >= h_min_active:
            body_ratio_cap = min(float(max_ratio), 1.40)
            h_body_cap = max(layer_h, 0.94 * body_ratio_cap * layer_h)
            step_progress = _build_gentle_thickness_schedule(
                total_height_mm=r_max,
                base_step_mm=layer_h,
                max_step_mm=h_body_cap,
            )
            n_rem = len(step_progress)
            avg_step = r_max / max(1, n_rem)
            blend_radius = min(0.50 * layer_h, 0.35 * avg_step)

            for m_idx, t in enumerate(step_progress):
                is_last_body = m_idx == (n_rem - 1)
                if not is_last_body:
                    # Curvature weight beta = t => local slope & curvature scale strictly as t^2
                    # (0% at L00 -> smoothly ramping up -> 100% at top of support body).
                    beta = float(t)
                    ramp_rel = base_rel + float(t) * ((1.0 - beta) * r_max + beta * r_grid)
                    target_rel = _smooth_min_quadratic(h_grid, ramp_rel, blend_radius)
                    target_rel = np.clip(target_rel, prev_target_rel, h_grid)
                else:
                    target_rel = h_grid.copy()
                prev_target_rel = target_rel

                target_abs = z_flat_pad + target_rel
                delta_k = target_abs - z_built
                cand_mask = in_pva_mask & prev_active_mask & (delta_k >= h_min_active)
                layer_poly = _mask_to_polygon(
                    cand_mask,
                    xs,
                    ys,
                    surface.step_mm,
                    prev_active_poly,
                    min_area_mm2=min_island_area,
                )
                if layer_poly is None or layer_poly.is_empty:
                    continue

                if actual_flat_layers == 0 and actual_graded_layers == 0:
                    wall_blueprint = build_non_overlapping_wall_blueprint(
                        layer_poly,
                        gx_rms=gx_rms,
                        gy_rms=gy_rms,
                        pattern=str(support_config.pattern),
                        spacing_mm=body_spacing,
                        line_width=line_width,
                    )
                    prev_wall_segments_uv = None

                prev_field = _GridField.from_grid(surface.x0_mm, surface.y0_mm, surface.step_mm, z_built)
                top_field = _GridField.from_grid(
                    surface.x0_mm,
                    surface.y0_mm,
                    surface.step_mm,
                    target_abs,
                    max_slope_tan=max_slope_tan,
                )
                step_nom = first_h if (actual_flat_layers == 0 and actual_graded_layers == 0) else layer_h
                nominal_flat_z += step_nom
                proj = _project_serpentine_body_layer(
                    layer_poly,
                    top_field,
                    prev_field,
                    nominal_flat_z,
                    step_nom,
                    cursor_xy,
                )
                if proj is None:
                    continue
                (
                    p3d,
                    pfl,
                    ext,
                    t3d,
                    tfl,
                    mot,
                    tr,
                    lh,
                    lr,
                    clamped,
                    zero_e_len,
                    cursor_xy,
                ) = proj
                if not p3d:
                    continue

                # Update actual built height inside this active polygon (strictly nested).
                in_layer = contains_xy(layer_poly, gx_grid, gy_grid)
                z_built = np.where(in_layer, target_abs, z_built)
                prev_active_poly = layer_poly
                prev_active_mask = in_layer
                actual_graded_layers += 1

                planned.append(
                    _PlannedPvaLayer(
                        kind="graded_body",
                        role="support",
                        alpha_equiv=round(t * t, 6),
                        nominal_flat_z_mm=nominal_flat_z,
                        polygon=layer_poly,
                        top_field=top_field,
                        prev_built_field=prev_field,
                        paths_3d=p3d,
                        paths_flat=pfl,
                        extrusions=ext,
                        travels_3d=t3d,
                        travels_flat=tfl,
                        motions=mot,
                        thickness_ratios=tr,
                        local_heights_mm=lh,
                        length_ratios=lr,
                        clamped_segments=clamped,
                        zero_e_connector_length_mm=zero_e_len,
                    )
                )

    # Phase C: Full-footprint smooth conformal cradle interface layers (1..iface_layers).
    # Top of last interface layer sits at exactly: z_flat_pad + iface_layers * layer_h + H(x, y).
    # When iface_layers >= 2, blend smoothly (C^2 quintic smootherstep purely as a function of
    # smooth h_grid — NEVER inheriting the terraced polygon mask jumps from z_built!) from
    # equal-split thickness on the shallow trailing edge (H < first_h) into the full conformal
    # nominal surface on the supported body.  This guarantees zero step cliffs, zero sign-flip
    # normal oscillations, and zero clamping under conservative max_thickness_ratio (e.g. 1.5x).
    actual_iface_layers = 0
    z_iface_final = z_flat_pad + iface_layers * layer_h + h_grid
    h_blend_lo = 0.90 * first_h
    h_blend_hi = max(h_blend_lo + 0.5 * layer_h, 1.75 * first_h)
    blend_t = np.clip((h_grid - h_blend_lo) / max(h_blend_hi - h_blend_lo, 1e-6), 0.0, 1.0)
    blend_w = blend_t * blend_t * blend_t * (10.0 + blend_t * (-15.0 + 6.0 * blend_t))
    for j in range(iface_layers):
        is_top_iface = j == (iface_layers - 1)
        nominal_iface = z_flat_pad + (j + 1) * layer_h + h_grid
        if is_top_iface or iface_layers == 1:
            iface_grid = nominal_iface
        else:
            frac = float(j + 1) / float(iface_layers)
            even_from_zero = z_flat_pad + frac * np.maximum(0.0, z_iface_final - z_flat_pad)
            iface_grid = (1.0 - blend_w) * even_from_zero + blend_w * nominal_iface
        prev_field = _GridField.from_grid(surface.x0_mm, surface.y0_mm, surface.step_mm, z_built)
        # Always derive interface tool orientation from the pure smooth conformal surface
        # ``nominal_iface`` so the gentle trailing-edge thickness blend never introduces
        # transient slope bumps in robot wrist attitude.
        top_field = _GridField.from_grid(
            surface.x0_mm,
            surface.y0_mm,
            surface.step_mm,
            iface_grid,
            gradient_grid=nominal_iface,
            max_slope_tan=max_slope_tan,
        )

        # Material-saving smooth conformal two-tier interface:
        # - Lower bridge-leveling layer(s) use a clean ~0.8 mm gap (2.80 mm pitch at 2.0 mm
        #   line width) with seamless twin tangential concentric spirals (large R <= 3.2 mm
        #   fillets, ~14-deg merge ramp, C^1 circular inner caps, zero tight hooks/U-tongues).
        # - Top contact cradle layer (or explicit concentric pattern) uses a continuous
        #   filleted concentric spiral at the exact user-specified dense pitch for zero PLA sag
        #   and zero tight 180-degree reversals.
        if is_top_iface or iface_layers == 1:
            pitch = iface_dense_pitch
        else:
            pitch = max(
                iface_dense_pitch,
                min(2.0 * line_width, max(line_width * 1.40, line_width + 0.8, 0.5 * body_spacing)),
            )

        nominal_flat_z += layer_h
        if one_stroke_enabled:
            iface_swap_xy = (
                bool(wall_blueprint.swap_xy)
                if wall_blueprint is not None
                else bool(gy_rms > gx_rms)
            )
            if support_config.interface_pattern == "concentric":
                iface_mode = "concentric_spiral"
            elif is_top_iface and iface_layers >= 2:
                # Top layer rests atop a fully bridged lower interface deck -> smooth concentric spiral.
                iface_mode = "concentric_spiral"
            else:
                # Direct bridge layer atop straight support walls -> perpendicular cross-bridging Fermat spiral.
                iface_mode = "cross_fermat"
            iface_runs, _ = plan_smooth_conformal_interface_layer(
                pva_footprint,
                pitch_mm=pitch,
                line_width=line_width,
                swap_xy=iface_swap_xy,
                mode=iface_mode,
                start_cursor_xy=cursor_xy,
            )
            (
                p3d,
                pfl,
                ext,
                t3d,
                tfl,
                mot,
                tr,
                lh,
                lr,
                clamped,
                zero_e_len,
                cursor_xy,
            ) = _project_runs_to_curved_layer(
                runs=iface_runs,
                top_field=top_field,
                prev_built_field=prev_field,
                nominal_flat_z_mm=nominal_flat_z,
                nominal_layer_h_mm=layer_h,
                line_width_mm=line_width,
                min_ratio=min_ratio,
                max_ratio=max_ratio,
                start_cursor_xy=cursor_xy,
                attenuate_self_crossings=False,
            )
        else:
            if support_config.interface_pattern == "concentric":
                iface_contours = _generate_concentric_interface_xy(
                    pva_footprint,
                    pitch_mm=pitch,
                    line_width=line_width,
                )
                iface_hatches: list[np.ndarray] = []
            else:
                angle = 45.0 if (j % 2 == 0) else -45.0
                iface_contours, iface_hatches = _generate_parallel_hatches_xy(
                    pva_footprint,
                    pitch_mm=pitch,
                    angle_deg=angle,
                    line_width=line_width,
                    include_perimeter=True,
                )
            (
                p3d,
                pfl,
                ext,
                t3d,
                tfl,
                mot,
                tr,
                lh,
                lr,
                clamped,
                zero_e_len,
                cursor_xy,
            ) = _project_xy_paths_to_curved_layer(
                primary_xy=iface_contours + iface_hatches,
                secondary_xy=[],
                top_field=top_field,
                prev_built_field=prev_field,
                nominal_flat_z_mm=nominal_flat_z,
                nominal_layer_h_mm=layer_h,
                line_width_mm=line_width,
                min_ratio=min_ratio,
                max_ratio=max_ratio,
                start_cursor_xy=cursor_xy,
            )
        if not p3d:
            continue
        z_built = np.where(in_pva_mask, iface_grid, z_built)
        actual_iface_layers += 1

        planned.append(
            _PlannedPvaLayer(
                kind="interface",
                role="support_interface",
                alpha_equiv=1.0,
                nominal_flat_z_mm=nominal_flat_z,
                polygon=pva_footprint,
                top_field=top_field,
                prev_built_field=prev_field,
                paths_3d=p3d,
                paths_flat=pfl,
                extrusions=ext,
                travels_3d=t3d,
                travels_flat=tfl,
                motions=mot,
                thickness_ratios=tr,
                local_heights_mm=lh,
                length_ratios=lr,
                clamped_segments=clamped,
                zero_e_connector_length_mm=zero_e_len,
            )
        )

    pva_cradle_base_z_mm = z_flat_pad + actual_iface_layers * layer_h
    return (
        planned,
        z_flat_pad,
        pva_cradle_base_z_mm,
        actual_flat_layers,
        actual_graded_layers,
        actual_iface_layers,
    )


def _shift_part_job_for_stage1(
    *,
    part_job: ExternalSourceJob,
    z_shift_mm: float,
    source_file_name: str,
    source_sha256: str,
) -> ExternalSourceJob:
    """Shift unwarped Stage 1 PLA part up by ``z_shift_mm`` and strip startup bed travel."""

    material_paths: list[MaterialPaths] = []
    travel_paths: list[TravelPaths] = []
    roles_r: dict[str, list[str]] = {}
    motion_order: dict[str, list[dict[str, object]]] = {}

    travel_by_layer = {g.layer_index: list(g.paths) for g in part_job.travel_paths}
    src_roles = (
        part_job.meta.get("path_roles", {}).get("R", {})
        if isinstance(part_job.meta.get("path_roles"), dict)
        else {}
    )
    src_motions = (
        part_job.meta.get("motion_order", {})
        if isinstance(part_job.meta.get("motion_order"), dict)
        else {}
    )

    next_layer = 0
    for group in sorted(part_job.material_paths, key=lambda g: g.layer_index):
        if group.material != "R" or not group.paths:
            continue
        shifted_paths: list[np.ndarray] = []
        for p in group.paths:
            arr = np.asarray(p, dtype=np.float64).copy()
            arr[:, 2] += z_shift_mm
            shifted_paths.append(arr)
        extrusions = (
            [np.asarray(e, dtype=np.float64).copy() for e in group.extrusion]
            if group.extrusion is not None
            else None
        )
        material_paths.append(MaterialPaths(next_layer, "R", shifted_paths, extrusions))

        raw_travels = travel_by_layer.get(group.layer_index, [])
        orig_motion = src_motions.get(str(group.layer_index))
        drop_leading_travels = next_layer == 0
        kept_travels: list[np.ndarray] = []
        kept_motions: list[dict[str, object]] = []
        if isinstance(orig_motion, list) and orig_motion:
            seen_deposit = False
            for m in orig_motion:
                if not isinstance(m, dict):
                    continue
                kind = m.get("kind")
                idx_val = m.get("index")
                if not isinstance(idx_val, int):
                    continue
                if kind == "deposit":
                    seen_deposit = True
                    kept_motions.append({"kind": "deposit", "index": idx_val})
                elif kind == "travel" and 0 <= idx_val < len(raw_travels):
                    if drop_leading_travels and not seen_deposit:
                        continue
                    t_arr = np.asarray(raw_travels[idx_val], dtype=np.float64).copy()
                    t_arr[:, 2] += z_shift_mm
                    kept_motions.append({"kind": "travel", "index": len(kept_travels)})
                    kept_travels.append(t_arr)
        elif raw_travels:
            start_t = 1 if drop_leading_travels else 0
            for t in raw_travels[start_t:]:
                t_arr = np.asarray(t, dtype=np.float64).copy()
                t_arr[:, 2] += z_shift_mm
                kept_travels.append(t_arr)

        if kept_travels:
            travel_paths.append(TravelPaths(next_layer, kept_travels))
        orig_roles = src_roles.get(str(group.layer_index), [])
        roles_r[str(next_layer)] = (
            list(orig_roles)
            if len(orig_roles) == len(shifted_paths)
            else ["other"] * len(shifted_paths)
        )
        if kept_motions:
            motion_order[str(next_layer)] = kept_motions
        next_layer += 1

    meta = dict(part_job.meta)
    meta["path_roles"] = {"R": roles_r}
    meta["motion_order"] = motion_order
    meta["source_model"] = {"file_name": source_file_name, "sha256": source_sha256}
    return ExternalSourceJob(
        material_paths=material_paths,
        travel_paths=travel_paths,
        meta=meta,
        native_gcode=None,
    )


def _pad_path_list(paths: list[np.ndarray], cols: int) -> np.ndarray:
    max_pts = max((len(p) for p in paths), default=0)
    out = np.full((len(paths), max_pts, cols), np.nan, dtype=np.float64)
    for i, p in enumerate(paths):
        arr = np.asarray(p, dtype=np.float64)
        out[i, : len(arr), : arr.shape[1]] = arr
    return out


def _pad_extrusion_list(extrusions: list[np.ndarray]) -> np.ndarray:
    max_pts = max((len(e) for e in extrusions), default=0)
    out = np.full((len(extrusions), max_pts), np.nan, dtype=np.float64)
    for i, e in enumerate(extrusions):
        arr = np.asarray(e, dtype=np.float64)
        out[i, : len(arr)] = arr
    return out


def _combine_stage0_and_stage1_sources(
    *,
    pva_layers: list[_PlannedPvaLayer],
    part_flat_source: SourceNPZ,
    part_curved_source: SourceNPZ,
    part_mapping: MappingResult,
    part_comp: ExtrusionCompensationResult,
    part_base_meta: dict[str, object],
    target_raw_config: dict[str, object],
    surface: MeshHeightFieldSurface,
    support_config: PrusaSupportConfig,
    source_file_name: str,
    source_sha256: str,
    pva_cradle_base_z_mm: float,
    min_ratio_bound: float,
    max_ratio_bound: float,
) -> tuple[
    SourceNPZ,
    SourceNPZ,
    dict[int, float],
    float,
    MappingResult,
    ExtrusionCompensationResult,
]:
    """Assemble combined Stage 0 (PVA) + Stage 1 (PLA) flat & curved SourceNPZ bundles."""

    flat_arrays: dict[str, np.ndarray] = {}
    curved_arrays: dict[str, np.ndarray] = {}
    roles_r: dict[str, list[str]] = {}
    motion_order: dict[str, list[dict[str, object]]] = {}
    alpha_by_layer: dict[int, float] = {}

    all_thick_ratios: list[float] = []
    all_local_h: list[float] = []
    all_len_ratios: list[float] = []
    clamped_total = int(part_comp.clamped_segment_count)
    positive_segments = int(part_comp.positive_segment_count)

    pva_count = len(pva_layers)
    for idx, layer in enumerate(pva_layers):
        curved_arrays[f"layer_{idx:04d}_R"] = _pad_path_list(layer.paths_3d, 6)
        curved_arrays[f"layer_{idx:04d}_R_E"] = _pad_extrusion_list(layer.extrusions)
        flat_arrays[f"layer_{idx:04d}_R"] = _pad_path_list(layer.paths_flat, 3)
        flat_arrays[f"layer_{idx:04d}_R_E"] = _pad_extrusion_list(layer.extrusions)
        if layer.travels_3d:
            curved_arrays[f"layer_{idx:04d}_T"] = _pad_path_list(layer.travels_3d, 6)
            flat_arrays[f"layer_{idx:04d}_T"] = _pad_path_list(layer.travels_flat, 3)
        roles_r[str(idx)] = [layer.role] * len(layer.paths_3d)
        if layer.motions:
            motion_order[str(idx)] = list(layer.motions)
        alpha_by_layer[idx] = float(layer.alpha_equiv)
        all_thick_ratios.extend(layer.thickness_ratios)
        all_local_h.extend(layer.local_heights_mm)
        all_len_ratios.extend(layer.length_ratios)
        clamped_total += int(layer.clamped_segments)
        positive_segments += len(layer.thickness_ratios)

    part_roles_src = (
        part_curved_source.meta.get("path_roles", {}).get("R", {})
        if isinstance(part_curved_source.meta.get("path_roles"), dict)
        else {}
    )
    part_motions_src = (
        part_curved_source.meta.get("motion_order", {})
        if isinstance(part_curved_source.meta.get("motion_order"), dict)
        else {}
    )
    part_indices = sorted(part_curved_source.layer_indices)
    for rel_i, old_idx in enumerate(part_indices):
        new_idx = pva_count + rel_i
        for suffix in ("_R", "_R_E", "_F", "_F_E", "_T"):
            old_key = f"layer_{old_idx:04d}{suffix}"
            new_key = f"layer_{new_idx:04d}{suffix}"
            if old_key in part_curved_source.arrays:
                curved_arrays[new_key] = part_curved_source.arrays[old_key].copy()
            if old_key in part_flat_source.arrays:
                flat_arrays[new_key] = part_flat_source.arrays[old_key].copy()
        if str(old_idx) in part_roles_src:
            roles_r[str(new_idx)] = list(part_roles_src[str(old_idx)])
        if str(old_idx) in part_motions_src:
            motion_order[str(new_idx)] = list(part_motions_src[str(old_idx)])
        alpha_by_layer[new_idx] = 1.0

    # Fold Stage 1 part extrusion stats into combined compensation diagnostics.
    if part_comp.min_thickness_ratio is not None:
        all_thick_ratios.append(float(part_comp.min_thickness_ratio))
    if part_comp.max_thickness_ratio is not None:
        all_thick_ratios.append(float(part_comp.max_thickness_ratio))
    if part_comp.min_local_layer_height_mm is not None:
        all_local_h.append(float(part_comp.min_local_layer_height_mm))
    if part_comp.max_local_layer_height_mm is not None:
        all_local_h.append(float(part_comp.max_local_layer_height_mm))
    if part_comp.mean_length_ratio is not None:
        all_len_ratios.append(float(part_comp.mean_length_ratio))
    if part_comp.max_length_ratio is not None:
        all_len_ratios.append(float(part_comp.max_length_ratio))

    total_layers = pva_count + len(part_indices)
    pva_mapped_max_z = 0.0
    for idx in range(pva_count):
        arr = curved_arrays.get(f"layer_{idx:04d}_R")
        if arr is not None:
            valid = np.isfinite(arr[..., 2])
            if np.any(valid):
                pva_mapped_max_z = max(pva_mapped_max_z, float(np.max(arr[..., 2][valid])))

    peak_layers = [idx for idx, a in sorted(alpha_by_layer.items()) if a >= 1.0 - 1e-6]
    base_meta = dict(part_base_meta)
    base_meta["format"] = "external_layer_paths_v1"
    base_meta["path_roles"] = {"R": roles_r}
    base_meta["motion_order"] = motion_order
    base_meta["source_model"] = {"file_name": source_file_name, "sha256": source_sha256}
    base_meta["material_stages"] = [
        {
            "stage_id": 0,
            "role": "support_pva",
            "material_label": "水溶支撑 (PVA)",
            "layer_range": [0, pva_count - 1],
            "layer_count": pva_count,
            "max_z_mm": round(float(pva_mapped_max_z), 4),
        },
        {
            "stage_id": 1,
            "role": "part_pla",
            "material_label": "主体树脂 (PLA)",
            "layer_range": [pva_count, total_layers - 1],
            "layer_count": len(part_indices),
        },
    ]
    if support_config.stage_before_part:
        base_meta["stage_transitions"] = [
            {
                "after_layer": pva_count - 1,
                "next_layer": pva_count,
                "from_stage": "pva_support",
                "to_stage": "part_pla",
                "event_type": "pause_material_change",
                "payload": "PLA",
                "safe_lift_mm": float(support_config.pause_safe_lift_mm),
                "park_offset_xy_mm": [
                    float(support_config.pause_park_offset_x_mm),
                    float(support_config.pause_park_offset_y_mm),
                ],
                "pva_max_z_mm": round(float(pva_mapped_max_z), 4),
            }
        ]
    else:
        base_meta["stage_transitions"] = []

    flat_source = SourceNPZ(
        arrays=flat_arrays,
        meta=dict(base_meta),
        source_name="freeform_staged_flat.npz",
    )

    curved_meta = dict(base_meta)
    curved_meta["point_columns"] = "XYZABC"
    curved_meta["core_processing"] = {
        "source_e_profile_mode": "piecewise_preserve_v1",
        "zero_e_connector_semantics": "print_context_constant_e",
    }
    target_digest = hashlib.sha256(
        json.dumps(target_raw_config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    curved_meta["surface_mapping"] = {
        "format": "surface_mapping_v1",
        "formula": "stage0: adaptive C^1 nested S_k(x,y) -> H(x,y)+t_iface; stage1: z_flat + H(x,y)",
        "target_surface_format": "mesh_heightfield_v1",
        "target_surface_sha256": target_digest,
        "target_source_file_name": source_file_name,
        "target_source_sha256": source_sha256,
        "progression": {
            "basis": "logical_layer_index",
            "mode": "staged_soluble_base_conformal",
            "planner_version": "adaptive_nested_graded_v2",
            "surface_start_layer": 0,
            "surface_return_layer": total_layers - 1,
            "peak_layers": peak_layers,
            "alpha_by_layer": {str(k): v for k, v in sorted(alpha_by_layer.items())},
            "support_layer_end": pva_count - 1,
        },
        "z_validation": "all mapped points must be greater than or equal to 0 mm",
        "extrusion": "local_layer_thickness_compensated",
        "orientation": {
            "mode": "surface_normal_kuka_zyx",
            "kuka_abc_order": "A=Z,B=Y,C=X",
            "frame": "relative_to_calibrated_flat_printing_pose",
            "tool_work_axis": "+X_TOOL",
            "tool_work_axis_direction": "opposite_upward_surface_normal",
            "roll_reference": "projected_workpiece_+Y_minimum_twist",
            "flat_reference": "+X_TOOL=-Z_BASE,+Y_TOOL=+Y_BASE,+Z_TOOL=+X_BASE",
        },
    }
    min_thick = float(min(all_thick_ratios)) if all_thick_ratios else None
    mean_thick = float(np.mean(all_thick_ratios)) if all_thick_ratios else None
    max_thick = float(max(all_thick_ratios)) if all_thick_ratios else None
    min_h = float(min(all_local_h)) if all_local_h else None
    max_h = float(max(all_local_h)) if all_local_h else None
    mean_lr = float(np.mean(all_len_ratios)) if all_len_ratios else 1.0
    max_lr = float(max(all_len_ratios)) if all_len_ratios else 1.0

    curved_meta["extrusion_compensation"] = {
        "format": "local_layer_thickness_v1",
        "min_thickness_ratio_bound": min_ratio_bound,
        "max_thickness_ratio_bound": max_ratio_bound,
        "min_thickness_ratio": min_thick,
        "mean_thickness_ratio": mean_thick,
        "max_thickness_ratio": max_thick,
        "min_local_layer_height_mm": min_h,
        "max_local_layer_height_mm": max_h,
        "clamped_segment_count": clamped_total,
        "scope": "exact_local_vertical_thickness_for_adaptive_pva_and_conformal_part",
    }
    curved_source = SourceNPZ(
        arrays=curved_arrays,
        meta=curved_meta,
        source_name="freeform_curved_support.npz",
    )
    mapped_z_bounds = curved_source.z_bounds_mm
    if mapped_z_bounds[0] < -1e-6:
        raise ValueError(
            f"freeform curved support produced negative Z ({mapped_z_bounds[0]:.4f} mm)"
        )

    combined_mapping = MappingResult(
        source=curved_source,
        flat_source=flat_source,
        alpha_by_layer=alpha_by_layer,
        source_z_bounds_mm=flat_source.z_bounds_mm,
        mapped_z_bounds_mm=mapped_z_bounds,
        xy_bounds_mm=curved_source.xy_bounds_mm,
        sampling=SurfaceSamplingResult(
            source=flat_source,
            material_point_count_before=part_mapping.sampling.material_point_count_before,
            material_point_count_after=part_mapping.sampling.material_point_count_after,
            resampled_path_count=part_mapping.sampling.resampled_path_count,
        ),
    )
    replaced_keys = tuple(sorted(k for k in curved_arrays if k.endswith("_E")))
    combined_comp = ExtrusionCompensationResult(
        source=curved_source,
        replaced_arrays=replaced_keys,
        positive_segment_count=positive_segments,
        mean_length_ratio=mean_lr,
        max_length_ratio=max_lr,
        mode="local_layer_thickness_v1",
        min_thickness_ratio=min_thick,
        mean_thickness_ratio=mean_thick,
        max_thickness_ratio=max_thick,
        min_local_layer_height_mm=min_h,
        max_local_layer_height_mm=max_h,
        clamped_segment_count=clamped_total,
    )
    return (
        flat_source,
        curved_source,
        alpha_by_layer,
        pva_mapped_max_z,
        combined_mapping,
        combined_comp,
    )


def audit_support_non_overlapping(
    *,
    pva_layers: list[_PlannedPvaLayer],
) -> dict[str, object]:
    """Verify every PVA layer is strictly non-overlapping (zero self-crossings, zero retraces)."""

    total_crossings = 0
    total_overlaps = 0
    body_retrace_mm = 0.0
    for layer in pva_layers:
        paths_xy = [p[:, :2] for p in layer.paths_3d if len(p) >= 2]
        c_cnt, o_cnt = audit_layer_non_overlapping(paths_xy)
        total_crossings += c_cnt
        total_overlaps += o_cnt
        if layer.kind in ("flat_base", "graded_body"):
            body_retrace_mm += float(layer.zero_e_connector_length_mm)

    passed = (total_crossings == 0) and (total_overlaps == 0) and (body_retrace_mm <= 1e-6)
    return {
        "passed": bool(passed),
        "checked_layers": len(pva_layers),
        "self_crossing_count": int(total_crossings),
        "overlapping_segment_count": int(total_overlaps),
        "body_retrace_length_mm": round(float(body_retrace_mm), 3),
        "message": (
            f"PVA 零重叠校验通过（共检 {len(pva_layers)} 层：0 交叉、0 重叠、0.0 mm 支撑体重走）。"
            if passed
            else f"检测到路径重叠（交叉 {total_crossings} 处、重叠 {total_overlaps} 处、支撑体重走 {body_retrace_mm:.2f} mm）。"
        ),
    }


def audit_support_overhang(
    *,
    pva_layers: list[_PlannedPvaLayer],
    line_width_mm: float,
    spacing_mm: float,
) -> dict[str, object]:
    """Verify mathematically that every support-body stroke rests on the bed or previous layer."""

    body_layers = [l for l in pva_layers if l.kind in ("flat_base", "graded_body")]
    max_body_xy_deviation_mm = 0.0
    unsupported_body_points = 0
    checked_body_points = 0

    prev_support_geom = None
    # Two adjacent beads of width ``w`` remain in direct physical contact / short-bridge
    # support whenever centerline offset < 0.95 * w (leaving >= 0.05 * w positive overlap or
    # bridging <= 0.8 mm clear gaps across the dense concentric end-rail deck without scraping).
    support_tol = max(0.25, 0.95 * line_width_mm)

    for idx, layer in enumerate(body_layers):
        lines = [LineString(p[:, :2]) for p in layer.paths_3d if len(p) >= 2]
        if idx > 0 and prev_support_geom is not None:
            for p in layer.paths_3d:
                pts = p[:, :2]
                checked_body_points += len(pts)
                # Fast vectorized check via buffered previous skeleton polygon.
                inside = contains_xy(prev_support_geom, pts[:, 0], pts[:, 1])
                if not np.all(inside):
                    bad = pts[~inside]
                    for pt in bad:
                        d = float(prev_support_geom.distance(LineString([pt, pt])))
                        if d > 1e-3:
                            max_body_xy_deviation_mm = max(max_body_xy_deviation_mm, d)
                            unsupported_body_points += 1
        if lines:
            prev_support_geom = unary_union(lines).buffer(support_tol, cap_style=1, join_style=2)

    passed = unsupported_body_points == 0
    return {
        "passed": bool(passed),
        "checked_body_layers": len(body_layers),
        "checked_body_points": int(checked_body_points),
        "unsupported_body_points": int(unsupported_body_points),
        "max_body_xy_deviation_mm": round(float(max_body_xy_deviation_mm), 4),
        "max_interface_bridge_span_mm": round(max(0.0, float(spacing_mm) - float(line_width_mm)), 2),
        "message": (
            f"支撑体零悬空校验通过（共检 {len(body_layers)} 层 {checked_body_points} 点，0 悬空点；"
            f"界面层最大桥跨 {max(0.0, spacing_mm - line_width_mm):.1f} mm）。"
            if passed
            else f"检测到 {unsupported_body_points} 个支撑体偏离下层骨架点（最大偏移 {max_body_xy_deviation_mm:.2f} mm）。"
        ),
    }


def audit_curved_soluble_support_clearance(
    *,
    curved_source: SourceNPZ,
    surface: MeshHeightFieldSurface,
    footprint_polygon,
    xy_expansion_mm: float,
    pva_flat_top_z_mm: float,
    support_layer_end: int,
    sample_spacing_mm: float = 1.5,
    max_poses_per_layer: int = 180,
    check_build_plate: bool = True,
) -> dict[str, object]:
    """Check 6-DOF clearance of nozzle + heater_block + upper_housing vs PVA top and Z=0 bed."""

    if not _PRINTHEAD_ASSET_PATH.is_file():
        return {
            "status": "caution",
            "passed": True,
            "message": "未找到喷头实测 CAD 资产文件，已跳过 6-DOF 全三部件碰撞预检。",
            "components": {},
        }

    component_probes = _load_printhead_component_probes(sample_spacing_mm)
    pva_footprint = footprint_polygon
    if xy_expansion_mm > 1e-6:
        pva_footprint = pva_footprint.buffer(xy_expansion_mm, join_style=2).buffer(0.0)

    # Check top PVA interface layer + first PLA part layer against cured PVA surface;
    # also sample representative lower tilted PVA layers against the Z=0 build plate.
    surface_check_layers = {
        idx
        for idx in (support_layer_end, support_layer_end + 1)
        if f"layer_{idx:04d}_R" in curved_source.arrays
    }
    bed_check_layers = set(surface_check_layers)
    if check_build_plate:
        for idx in (0, max(0, support_layer_end // 2), max(0, support_layer_end - 1)):
            if f"layer_{idx:04d}_R" in curved_source.arrays:
                bed_check_layers.add(idx)

    check_layers = sorted(surface_check_layers | bed_check_layers)
    if not check_layers:
        return {
            "status": "ok",
            "passed": True,
            "message": "6-DOF 预检无可检层。",
            "components": {},
        }

    component_min_clearance: dict[str, float] = {name: float("inf") for name in _ALL_PRINTHEAD_COMPONENTS}
    component_worst_pose: dict[str, list[float] | None] = {name: None for name in _ALL_PRINTHEAD_COMPONENTS}
    min_bed_clearance = float("inf")
    tested_poses = 0

    for layer_idx in check_layers:
        arr = curved_source.arrays.get(f"layer_{layer_idx:04d}_R")
        if arr is None or arr.shape[-1] != 6:
            continue
        valid = np.isfinite(arr).all(axis=2)
        poses = np.asarray(arr[valid], dtype=np.float64)
        if not len(poses):
            continue
        if len(poses) > max_poses_per_layer:
            stride = max(1, len(poses) // max_poses_per_layer)
            keep = set(range(0, len(poses), stride))
            tilt = np.hypot(poses[:, 4], poses[:, 5])
            keep.add(int(np.argmax(tilt)))
            keep.add(int(np.argmax(poses[:, 2])))
            keep.add(int(np.argmin(poses[:, 2])))
            keep.add(len(poses) - 1)
            poses = poses[sorted(keep)]

        do_surface = layer_idx in surface_check_layers
        do_bed = check_build_plate and (layer_idx in bed_check_layers)

        for pose in poses:
            tested_poses += 1
            frame = _rotation_frame(pose[3:6])
            tcp = pose[:3]
            for name in _ALL_PRINTHEAD_COMPONENTS:
                probes = component_probes.get(name)
                if probes is None or not len(probes):
                    continue
                probe_world = tcp + probes @ frame.T
                if do_bed:
                    bed_min = float(np.min(probe_world[:, 2]))
                    if bed_min < min_bed_clearance:
                        min_bed_clearance = bed_min
                    if bed_min < component_min_clearance[name]:
                        component_min_clearance[name] = bed_min
                        component_worst_pose[name] = [round(float(v), 3) for v in pose]
                if do_surface:
                    in_pva = contains_xy(pva_footprint, probe_world[:, 0], probe_world[:, 1])
                    if not np.any(in_pva):
                        continue
                    pts = probe_world[in_pva]
                    z_pva_top = pva_flat_top_z_mm + surface.height(pts[:, 0], pts[:, 1])
                    clearance = pts[:, 2] - z_pva_top
                    local_min = float(np.min(clearance))
                    if local_min < component_min_clearance[name]:
                        component_min_clearance[name] = local_min
                        component_worst_pose[name] = [round(float(v), 3) for v in pose]

    comp_report: dict[str, object] = {}
    overall_min = float("inf")
    worst_comp = ""
    for name in _ALL_PRINTHEAD_COMPONENTS:
        val = component_min_clearance[name]
        finite = math.isfinite(val)
        if finite and val < overall_min:
            overall_min = val
            worst_comp = name
        comp_report[name] = {
            "min_clearance_mm": round(val, 3) if finite else None,
            "worst_tcp_xyzabc": component_worst_pose[name],
        }

    comp_labels = {
        "nozzle": "喷嘴/螺母",
        "heater_block": "加热块",
        "upper_housing": "散热块/风扇",
    }
    detail_parts = [
        f"{comp_labels[k]} {comp_report[k]['min_clearance_mm']:.2f} mm"
        for k in _ALL_PRINTHEAD_COMPONENTS
        if comp_report[k]["min_clearance_mm"] is not None
    ]
    if check_build_plate and math.isfinite(min_bed_clearance):
        detail_parts.append(f"热床净空 {min_bed_clearance:.2f} mm")
    detail_text = "，".join(detail_parts) if detail_parts else "无重叠探针"

    if not math.isfinite(overall_min) or overall_min >= 0.8:
        status = "ok"
        passed = True
        message = f"6-DOF 全三部件预检通过（抽检 {tested_poses} 位姿；最小净空：{detail_text}）。"
    elif overall_min >= -0.05:
        status = "caution"
        passed = True
        message = (
            f"6-DOF 全三部件预检告警（{comp_labels.get(worst_comp, worst_comp)}净空偏紧："
            f"{detail_text}），建议适当降低最大坡角限幅或检查首层走空。"
        )
    else:
        status = "collision"
        passed = False
        message = (
            f"6-DOF 全三部件预检发现干涉（{comp_labels.get(worst_comp, worst_comp)}穿透 "
            f"{abs(overall_min):.2f} mm；净空：{detail_text}），请调低最大坡角或平滑曲面。"
        )

    return {
        "status": status,
        "passed": passed,
        "tested_pose_count": int(tested_poses),
        "checked_layers": [int(v) for v in check_layers],
        "overall_min_clearance_mm": round(overall_min, 3) if math.isfinite(overall_min) else None,
        "min_bed_clearance_mm": round(min_bed_clearance, 3) if math.isfinite(min_bed_clearance) else None,
        "worst_component": worst_comp or None,
        "components": comp_report,
        "message": message,
    }


def _load_printhead_component_probes(sample_spacing_mm: float) -> dict[str, np.ndarray]:
    data = json.loads(_PRINTHEAD_ASSET_PATH.read_text(encoding="utf-8"))
    positions = np.asarray(data["positions"], dtype=np.float64)
    triangles = np.asarray(data["triangles"], dtype=np.int64)
    components = data.get("model_components", [])
    probes_by_name: dict[str, np.ndarray] = {}
    for item in components:
        name = str(item.get("name", ""))
        if name not in _ALL_PRINTHEAD_COMPONENTS:
            continue
        tri_idx = np.asarray(item["triangle_indices"], dtype=np.int64)
        mesh = positions[triangles[tri_idx]]
        pts = _sample_component_surface(mesh, sample_spacing_mm)
        if name == "nozzle":
            radial = np.hypot(pts[:, 1], pts[:, 2])
            keep = (pts[:, 0] <= -1.2) | (radial >= 2.2)
            pts = pts[keep]
        probes_by_name[name] = pts
    return probes_by_name


def _sample_component_surface(mesh: np.ndarray, spacing_mm: float) -> np.ndarray:
    samples: list[np.ndarray] = [mesh.reshape(-1, 3), np.mean(mesh, axis=1)]
    edges = np.concatenate((mesh[:, (0, 1)], mesh[:, (1, 2)], mesh[:, (2, 0)]), axis=0)
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    long_edges = edges[lengths > spacing_mm]
    for start, end in long_edges:
        count = max(2, int(math.ceil(float(np.linalg.norm(end - start)) / spacing_mm)))
        fracs = np.arange(1, count, dtype=np.float64)[:, None] / count
        samples.append(start + fracs * (end - start))
    joined = np.vstack(samples)
    keys = np.round(joined / 0.35).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return joined[np.sort(unique_idx)]


def _rotation_frame(abc_deg: np.ndarray) -> np.ndarray:
    """Tool axes in base coordinates matching surface_mapper/surface_peak_collision Z-Y-X convention."""

    a, b, c = np.radians(abc_deg)
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    rz = np.array(((ca, -sa, 0.0), (sa, ca, 0.0), (0.0, 0.0, 1.0)))
    ry = np.array(((cb, 0.0, sb), (0.0, 1.0, 0.0), (-sb, 0.0, cb)))
    rx = np.array(((1.0, 0.0, 0.0), (0.0, cc, -sc), (0.0, sc, cc)))
    flat = np.array(((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
    return rz @ ry @ rx @ flat


def _sum_stage_material(
    source: SourceNPZ,
    *,
    layer_start: int,
    layer_end: int,
) -> tuple[float, float]:
    total_len = 0.0
    total_feed = 0.0
    for idx in range(layer_start, layer_end + 1):
        pts = source.arrays.get(f"layer_{idx:04d}_R")
        es = source.arrays.get(f"layer_{idx:04d}_R_E")
        if pts is None:
            continue
        for pi in range(pts.shape[0]):
            valid = np.isfinite(pts[pi, :, 0])
            p = pts[pi, valid, :3]
            if len(p) < 2:
                continue
            total_len += float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            if es is not None:
                e = es[pi, valid]
                total_feed += float(np.sum(np.maximum(0.0, np.diff(e))))
    return total_len, total_feed


def _uniform_conformal_part_compensation(
    flat_source: SourceNPZ,
    curved_source: SourceNPZ,
    *,
    layer_h: float,
    first_h: float,
) -> ExtrusionCompensationResult:
    """Exact volume-conserving E accounting for constant-alpha=1.0 Stage 1 conformal layers.

    Under XY-preserving Z mapping at constant ``alpha = 1.0``, adjacent layers are
    purely vertically shifted by ``h_flat``, so ``dA_surface * dn = (dA_xy / cos θ) *
    (h_flat * cos θ) = dA_xy * h_flat``: native Prusa ``E`` values already conserve
    3-D volume with exact thickness ratio ``1.0`` and zero clamping.
    """

    length_ratios: list[float] = []
    positive_segments = 0
    replaced: list[str] = []
    local_heights: list[float] = []
    ordered_layers = sorted(curved_source.layer_indices)
    for pos, layer_idx in enumerate(ordered_layers):
        e_key = f"layer_{layer_idx:04d}_R_E"
        p_key = f"layer_{layer_idx:04d}_R"
        if e_key not in curved_source.arrays or p_key not in curved_source.arrays:
            continue
        replaced.append(e_key)
        flat_p = flat_source.arrays[p_key]
        curved_p = curved_source.arrays[p_key]
        e_arr = curved_source.arrays[e_key]
        h_layer = first_h if pos == 0 else layer_h
        for pi in range(flat_p.shape[0]):
            valid = np.isfinite(flat_p[pi, :, 0])
            if int(np.sum(valid)) < 2:
                continue
            fp = flat_p[pi, valid, :3]
            cp = curved_p[pi, valid, :3]
            de = np.diff(e_arr[pi, valid])
            d_flat = np.linalg.norm(np.diff(fp, axis=0), axis=1)
            d_curv = np.linalg.norm(np.diff(cp, axis=0), axis=1)
            pos_mask = (de > 0.0) & (d_flat > 1e-12)
            if np.any(pos_mask):
                length_ratios.extend((d_curv[pos_mask] / d_flat[pos_mask]).tolist())
                positive_segments += int(np.sum(pos_mask))
                local_heights.append(h_layer)

    return ExtrusionCompensationResult(
        source=curved_source,
        replaced_arrays=tuple(replaced),
        positive_segment_count=positive_segments,
        mean_length_ratio=float(np.mean(length_ratios)) if length_ratios else 1.0,
        max_length_ratio=float(np.max(length_ratios)) if length_ratios else 1.0,
        mode="local_layer_thickness_v1",
        min_thickness_ratio=1.0,
        mean_thickness_ratio=1.0,
        max_thickness_ratio=1.0,
        min_local_layer_height_mm=min(local_heights) if local_heights else layer_h,
        max_local_layer_height_mm=max(local_heights) if local_heights else layer_h,
        clamped_segment_count=0,
    )


def _job_to_source_npz_bytes(job: ExternalSourceJob) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "staged_flat.npz"
        write_external_source_npz(job, path)
        return path.read_bytes()
