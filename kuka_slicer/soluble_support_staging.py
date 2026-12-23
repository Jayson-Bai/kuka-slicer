"""Two-stage PVA soluble-support ordering, 3D obstacle Z-hop, and nozzle clearance audit.

When single-channel resin hardware prints water-soluble PVA supports before
pausing for manual filament change to PLA:
  Stage 0 (logical layers 0 .. M-1): PVA support / support_interface paths.
  Transition: lift above PVA max Z -> park -> extrude_reset -> pause_material_change.
  Stage 1 (logical layers M .. M+N-1): PLA part paths (+ optional fiber courses).

This module keeps the Prusa part-optimization passes isolated from support
geometry, builds clean staged ExternalSourceJob metadata, inserts 3D Z-hop
detours when Stage 1 planar travel crosses taller cured PVA columns, and runs a
conservative multi-tier printhead envelope check based on the measured resin
nozzle CAD geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from .external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from .soluble_support_one_stroke import optimize_planar_support_layer_strokes

SOLUBLE_SUPPORT_ROLES = frozenset({"support", "support_interface"})

# Measured resin printhead envelope from assets/printhead/source/干涉检查用喷嘴模块装配体.STEP
# Coordinates in calibrated flat pose: h = +Z above TCP, y_tool = +Y_world, z_tool = +X_world.
_NOZZLE_TIP_END_R_MM = 1.3393
_NOZZLE_CONE_H0_MM = 0.2132
_NOZZLE_CONE_R0_MM = 1.7489
_NOZZLE_CONE_H1_MM = 2.0000
_NOZZLE_CONE_R1_MM = 3.0000
_NOZZLE_HEX_H1_MM = 5.0000
_NOZZLE_HEX_R_MM = 4.0415
_HEATER_BLOCK_H0_MM = 5.0000
_HEATER_BLOCK_H1_MM = 17.0000
_HEATER_BLOCK_X_RANGE_MM = (-11.0, 5.0)   # z_tool -> +X_world
_HEATER_BLOCK_Y_RANGE_MM = (-7.0, 9.0)    # y_tool -> +Y_world
_HEATER_BLOCK_R_MAX_MM = 14.2127
_UPPER_HOUSING_H0_MM = 24.5000
_UPPER_HOUSING_H1_MM = 74.5000
_UPPER_HOUSING_X_RANGE_MM = (-28.5, 12.0)
_UPPER_HOUSING_Y_RANGE_MM = (-25.0, 25.0)
_UPPER_HOUSING_R_MAX_MM = 37.9111


@dataclass(frozen=True)
class ExtractedSupportLayer:
    """One Z-level slice of PVA support paths separated prior to part optimization."""

    z_mm: float
    paths: list[np.ndarray]
    extrusion: list[np.ndarray]
    roles: list[str]
    travel: list[np.ndarray]
    motions: list[dict[str, object]]


def split_soluble_support_from_job(
    job: ExternalSourceJob,
) -> tuple[list[ExtractedSupportLayer], ExternalSourceJob]:
    """Separate support/support_interface paths from part paths before Prusa part passes."""

    resin_roles_root = (
        job.meta.get("path_roles", {}).get("R", {})
        if isinstance(job.meta.get("path_roles"), dict)
        else {}
    )
    motion_order_root = (
        job.meta.get("motion_order", {})
        if isinstance(job.meta.get("motion_order"), dict)
        else {}
    )
    travel_by_layer = {group.layer_index: list(group.paths) for group in job.travel_paths}

    support_layers: list[ExtractedSupportLayer] = []
    part_material_paths: list[MaterialPaths] = []
    part_travel_paths: list[TravelPaths] = []
    part_roles_r: dict[str, list[str]] = {}
    part_motion_order: dict[str, list[dict[str, object]]] = {}

    for group in job.material_paths:
        if group.material != "R":
            part_material_paths.append(group)
            continue

        layer_idx = group.layer_index
        roles = list(resin_roles_root.get(str(layer_idx), []))
        if len(roles) != len(group.paths):
            roles = ["other"] * len(group.paths)
        extrusions = (
            list(group.extrusion)
            if group.extrusion is not None and len(group.extrusion) == len(group.paths)
            else [np.zeros(len(path), dtype=np.float64) for path in group.paths]
        )
        raw_travels = travel_by_layer.get(layer_idx, [])
        raw_motions = motion_order_root.get(str(layer_idx), [])
        if not isinstance(raw_motions, list) or not raw_motions:
            raw_motions = [
                {"kind": "deposit", "index": i} for i in range(len(group.paths))
            ] + [{"kind": "travel", "index": i} for i in range(len(raw_travels))]

        sup_paths: list[np.ndarray] = []
        sup_ext: list[np.ndarray] = []
        sup_roles: list[str] = []
        sup_travels: list[np.ndarray] = []
        sup_motions: list[dict[str, object]] = []
        sup_old_to_new: dict[int, int] = {}

        prt_paths: list[np.ndarray] = []
        prt_ext: list[np.ndarray] = []
        prt_roles: list[str] = []
        prt_travels: list[np.ndarray] = []
        prt_motions: list[dict[str, object]] = []
        prt_old_to_new: dict[int, int] = {}

        for idx, (path, ext, role) in enumerate(zip(group.paths, extrusions, roles)):
            if role in SOLUBLE_SUPPORT_ROLES:
                sup_old_to_new[idx] = len(sup_paths)
                sup_paths.append(path)
                sup_ext.append(ext)
                sup_roles.append(role)
            else:
                prt_old_to_new[idx] = len(prt_paths)
                prt_paths.append(path)
                prt_ext.append(ext)
                prt_roles.append(role)

        # Assign travels only between consecutive strokes belonging to the same bucket.
        pending_travels: list[int] = []
        prev_bucket: str | None = None
        for motion in raw_motions:
            if not isinstance(motion, dict):
                continue
            kind = motion.get("kind")
            index = motion.get("index")
            if not isinstance(index, int):
                continue
            if kind == "travel" and 0 <= index < len(raw_travels):
                pending_travels.append(index)
            elif kind == "deposit":
                if index in sup_old_to_new:
                    bucket = "support"
                    if prev_bucket == "support":
                        for t_idx in pending_travels:
                            sup_motions.append({"kind": "travel", "index": len(sup_travels)})
                            sup_travels.append(raw_travels[t_idx])
                    pending_travels = []
                    sup_motions.append({"kind": "deposit", "index": sup_old_to_new[index]})
                    prev_bucket = bucket
                elif index in prt_old_to_new:
                    bucket = "part"
                    if prev_bucket == "part":
                        for t_idx in pending_travels:
                            prt_motions.append({"kind": "travel", "index": len(prt_travels)})
                            prt_travels.append(raw_travels[t_idx])
                    pending_travels = []
                    prt_motions.append({"kind": "deposit", "index": prt_old_to_new[index]})
                    prev_bucket = bucket

        if sup_paths:
            # Re-link gaps between kept support strokes with clean planar travel.
            sup_travels, sup_motions = _rebuild_clean_layer_travels(
                sup_paths, sup_travels, sup_motions
            )
            z_mm = float(sup_paths[0][0, 2])
            support_layers.append(
                ExtractedSupportLayer(
                    z_mm=z_mm,
                    paths=sup_paths,
                    extrusion=sup_ext,
                    roles=sup_roles,
                    travel=sup_travels,
                    motions=sup_motions,
                )
            )

        if prt_paths:
            new_part_layer_idx = sum(1 for g in part_material_paths if g.material == "R")
            prt_travels, prt_motions = _rebuild_clean_layer_travels(
                prt_paths, prt_travels, prt_motions
            )
            part_material_paths.append(
                MaterialPaths(new_part_layer_idx, "R", prt_paths, prt_ext)
            )
            part_roles_r[str(new_part_layer_idx)] = prt_roles
            if prt_travels:
                part_travel_paths.append(TravelPaths(new_part_layer_idx, prt_travels))
            if prt_motions:
                part_motion_order[str(new_part_layer_idx)] = prt_motions

    support_layers.sort(key=lambda item: item.z_mm)

    part_meta = dict(job.meta)
    part_meta["path_roles"] = {
        **(part_meta.get("path_roles", {}) if isinstance(part_meta.get("path_roles"), dict) else {}),
        "R": part_roles_r,
    }
    part_meta["motion_order"] = part_motion_order
    part_job = ExternalSourceJob(
        material_paths=part_material_paths,
        travel_paths=part_travel_paths,
        meta=part_meta,
        native_gcode=None,
        native_gcode_translation_mm=job.native_gcode_translation_mm,
    )
    return support_layers, part_job


def _rebuild_clean_layer_travels(
    paths: list[np.ndarray],
    travels: list[np.ndarray],
    motions: list[dict[str, object]],
    *,
    gap_tol: float = 1e-4,
) -> tuple[list[np.ndarray], list[dict[str, object]]]:
    """Ensure consecutive deposits in one bucket are connected by valid travel segments."""

    if len(paths) <= 1:
        return travels, motions

    deposit_order = [
        int(m["index"])
        for m in motions
        if isinstance(m, dict) and m.get("kind") == "deposit" and isinstance(m.get("index"), int)
    ]
    if not deposit_order:
        deposit_order = list(range(len(paths)))

    # Map existing travel chains between consecutive deposits.
    existing_between: dict[tuple[int, int], list[np.ndarray]] = {}
    pending: list[np.ndarray] = []
    last_dep: int | None = None
    for m in motions:
        if not isinstance(m, dict):
            continue
        kind = m.get("kind")
        idx = m.get("index")
        if not isinstance(idx, int):
            continue
        if kind == "travel" and 0 <= idx < len(travels):
            pending.append(travels[idx])
        elif kind == "deposit":
            if last_dep is not None and pending:
                existing_between[(last_dep, idx)] = list(pending)
            pending = []
            last_dep = idx

    out_travels: list[np.ndarray] = []
    out_motions: list[dict[str, object]] = []
    prev_dep: int | None = None
    for dep_idx in deposit_order:
        if prev_dep is not None:
            p_end = paths[prev_dep][-1]
            p_start = paths[dep_idx][0]
            dist = float(np.linalg.norm(p_start[:2] - p_end[:2]))
            kept_chain = existing_between.get((prev_dep, dep_idx))
            if kept_chain and _travel_chain_matches(kept_chain, p_end, p_start, gap_tol):
                for seg in kept_chain:
                    out_motions.append({"kind": "travel", "index": len(out_travels)})
                    out_travels.append(seg)
            elif dist > gap_tol:
                out_motions.append({"kind": "travel", "index": len(out_travels)})
                out_travels.append(np.vstack((p_end, p_start)).astype(np.float64))
        out_motions.append({"kind": "deposit", "index": dep_idx})
        prev_dep = dep_idx
    return out_travels, out_motions


def _travel_chain_matches(
    chain: list[np.ndarray],
    start_pt: np.ndarray,
    end_pt: np.ndarray,
    tol: float,
) -> bool:
    if not chain:
        return False
    first_pt = chain[0][0]
    last_pt = chain[-1][-1]
    return (
        float(np.linalg.norm(first_pt[:2] - start_pt[:2])) <= max(tol, 0.05)
        and float(np.linalg.norm(last_pt[:2] - end_pt[:2])) <= max(tol, 0.05)
    )


def assemble_staged_soluble_support_job(
    support_layers: list[ExtractedSupportLayer],
    part_job: ExternalSourceJob,
    *,
    support_config: Any,
    line_width_mm: float,
    layer_height_mm: float,
    optimize_travel: bool = True,
    one_stroke_connect: bool = True,
) -> ExternalSourceJob:
    """Combine Stage 0 (PVA support) and Stage 1 (PLA part) with 3D Z-hop & collision check."""

    if not support_layers:
        meta = dict(part_job.meta)
        meta["soluble_support"] = {
            "enabled": True,
            "has_support": False,
            "staged": bool(support_config.stage_before_part),
            "pva_layer_count": 0,
            "pva_path_count": 0,
            "pva_max_z_mm": 0.0,
            "part_layer_count": len(
                {g.layer_index for g in part_job.material_paths if g.material == "R"}
            ),
            "zhop_travel_count": 0,
            "collision_status": "no_support",
            "collision_message": "当前模型在所选悬垂角度下无需生成水溶支撑。",
        }
        return ExternalSourceJob(
            material_paths=list(part_job.material_paths),
            travel_paths=list(part_job.travel_paths),
            meta=meta,
            native_gcode=part_job.native_gcode,
            native_gcode_translation_mm=part_job.native_gcode_translation_mm,
        )

    support_width = (
        float(support_config.extrusion_width_mm)
        if float(getattr(support_config, "extrusion_width_mm", 0.0)) > 0.0
        else float(line_width_mm)
    )
    half_w = max(0.2, support_width * 0.5)
    pva_max_z = max(layer.z_mm for layer in support_layers)
    pva_layer_count = len(support_layers)
    pva_path_count = sum(len(layer.paths) for layer in support_layers)

    # Build per-layer 2D cured-PVA footprints for 3D Z-hop routing and collision audit.
    pva_footprints: list[tuple[float, Polygon | MultiPolygon]] = []
    for layer in support_layers:
        geoms = []
        for path in layer.paths:
            if len(path) >= 2:
                geoms.append(LineString(path[:, :2]).buffer(half_w, cap_style=1, join_style=2))
        if geoms:
            pva_footprints.append((layer.z_mm, unary_union(geoms)))

    # Optionally optimize 2.5D PVA support layer path ordering and stitch safe short gaps
    # via dE=0 connectors so planar soluble supports also minimize travel & lifts.
    effective_support_layers = support_layers
    pva_intralayer_travel_count = 0
    if optimize_travel:
        optimized_layers: list[ExtractedSupportLayer] = []
        cursor_xy: np.ndarray | None = None
        from .slicer import effective_support_body_spacing_mm

        support_spacing = effective_support_body_spacing_mm(
            float(getattr(support_config, "spacing_mm", 4.0)),
            support_width,
        )
        max_connect = (
            max(support_width * 2.2, min(support_spacing * 1.15, 10.0))
            if one_stroke_connect
            else 0.0
        )
        for l_idx, layer in enumerate(support_layers):
            safe_poly = pva_footprints[l_idx][1] if l_idx < len(pva_footprints) else None
            # Expand slightly so adjacent parallel grid/interface bars inside the same island connect cleanly.
            safe_env = (
                safe_poly.buffer(max(support_width, support_spacing * 0.55), join_style=2)
                if safe_poly is not None
                else None
            )
            opt_p, opt_e, opt_r, opt_t, opt_m, cursor_xy = optimize_planar_support_layer_strokes(
                layer.paths,
                layer.extrusion,
                layer.roles,
                start_cursor_xy=cursor_xy,
                max_zero_e_connect_mm=max_connect,
                safe_region=safe_env,
            )
            pva_intralayer_travel_count += len(opt_t)
            optimized_layers.append(
                ExtractedSupportLayer(
                    z_mm=layer.z_mm,
                    paths=opt_p,
                    extrusion=opt_e,
                    roles=opt_r,
                    travel=opt_t,
                    motions=opt_m,
                )
            )
        effective_support_layers = optimized_layers
        pva_path_count = sum(len(layer.paths) for layer in effective_support_layers)
    else:
        pva_intralayer_travel_count = sum(len(layer.travel) for layer in effective_support_layers)

    # Assemble logical layers: Stage 0 = 0..M-1 (PVA), Stage 1 = M..M+N-1 (PLA part).
    material_paths: list[MaterialPaths] = []
    travel_paths: list[TravelPaths] = []
    roles_r: dict[str, list[str]] = {}
    motion_order: dict[str, list[dict[str, object]]] = {}

    for stage_idx, layer in enumerate(effective_support_layers):
        material_paths.append(
            MaterialPaths(stage_idx, "R", list(layer.paths), list(layer.extrusion))
        )
        roles_r[str(stage_idx)] = list(layer.roles)
        if layer.travel:
            travel_paths.append(TravelPaths(stage_idx, list(layer.travel)))
        if layer.motions:
            motion_order[str(stage_idx)] = [dict(m) for m in layer.motions]

    part_roles_old = (
        part_job.meta.get("path_roles", {}).get("R", {})
        if isinstance(part_job.meta.get("path_roles"), dict)
        else {}
    )
    part_motion_old = (
        part_job.meta.get("motion_order", {})
        if isinstance(part_job.meta.get("motion_order"), dict)
        else {}
    )
    part_travel_by_old_layer = {
        g.layer_index: list(g.paths) for g in part_job.travel_paths
    }
    part_layer_offset = pva_layer_count
    part_layer_indices: list[int] = []
    zhop_travel_count = 0
    zhop_clearance_mm = max(2.0, float(layer_height_mm) * 4.0)

    for group in part_job.material_paths:
        new_idx = group.layer_index + part_layer_offset
        material_paths.append(
            MaterialPaths(
                new_idx,
                group.material,
                list(group.paths),
                None if group.extrusion is None else list(group.extrusion),
            )
        )
        if group.material == "R":
            part_layer_indices.append(new_idx)
            old_roles = part_roles_old.get(str(group.layer_index))
            if isinstance(old_roles, list):
                roles_r[str(new_idx)] = list(old_roles)

            old_travels = part_travel_by_old_layer.get(group.layer_index, [])
            if old_travels:
                routed_travels: list[np.ndarray] = []
                for t_path in old_travels:
                    hopped, did_hop = _apply_3d_zhop_over_pva(
                        t_path,
                        pva_footprints,
                        clearance_mm=zhop_clearance_mm,
                        z_tol_mm=max(0.1, float(layer_height_mm) * 0.5),
                    )
                    if did_hop:
                        zhop_travel_count += 1
                    routed_travels.append(hopped)
                travel_paths.append(TravelPaths(new_idx, routed_travels))

            old_motions = part_motion_old.get(str(group.layer_index))
            if isinstance(old_motions, list):
                motion_order[str(new_idx)] = [dict(m) for m in old_motions]

    part_max_z = 0.0
    part_points_by_z: list[tuple[float, np.ndarray]] = []
    for group in material_paths:
        if group.layer_index < part_layer_offset or group.material != "R":
            continue
        for path in group.paths:
            if len(path) > 0:
                z_val = float(np.max(path[:, 2]))
                part_max_z = max(part_max_z, z_val)
                part_points_by_z.append((float(path[0, 2]), path))

    collision_report = _audit_printhead_clearance_against_pva(
        part_points_by_z,
        support_layers,
        support_half_width_mm=half_w,
        layer_height_mm=float(layer_height_mm),
    )

    stage_start_part = min(part_layer_indices) if part_layer_indices else part_layer_offset
    stage_end_part = max(part_layer_indices) if part_layer_indices else part_layer_offset
    material_stages = [
        {
            "stage_id": 0,
            "role": "support_pva",
            "material_label": "水溶支撑 (PVA)",
            "layer_range": [0, pva_layer_count - 1],
            "layer_count": pva_layer_count,
            "max_z_mm": round(float(pva_max_z), 4),
        },
        {
            "stage_id": 1,
            "role": "part_pla",
            "material_label": "主体树脂 (PLA)",
            "layer_range": [stage_start_part, stage_end_part],
            "layer_count": len(part_layer_indices),
            "max_z_mm": round(float(part_max_z), 4),
        },
    ]
    stage_transitions = [
        {
            "after_layer": pva_layer_count - 1,
            "next_layer": stage_start_part,
            "event_type": "pause_material_change",
            "payload": "PLA",
            "park_offset_xy_mm": [
                float(support_config.pause_park_offset_x_mm),
                float(support_config.pause_park_offset_y_mm),
            ],
            "safe_lift_mm": float(support_config.pause_safe_lift_mm),
            "pva_max_z_mm": round(float(pva_max_z), 4),
            "primeline_after_resume": False,
        }
    ]

    meta = dict(part_job.meta)
    meta["path_roles"] = {
        **(meta.get("path_roles", {}) if isinstance(meta.get("path_roles"), dict) else {}),
        "R": roles_r,
    }
    meta["motion_order"] = motion_order
    meta["material_stages"] = material_stages
    meta["stage_transitions"] = stage_transitions
    if optimize_travel and one_stroke_connect and "core_processing" not in meta:
        meta["core_processing"] = {
            "source_e_profile_mode": "piecewise_preserve_v1",
            "zero_e_connector_semantics": "print_context_constant_e",
        }
    meta["soluble_support"] = {
        "enabled": True,
        "has_support": True,
        "staged": True,
        "style": str(support_config.style),
        "pva_one_stroke_enabled": bool(optimize_travel and one_stroke_connect),
        "pva_layer_count": pva_layer_count,
        "pva_path_count": pva_path_count,
        "pva_stroke_count": pva_path_count,
        "pva_intralayer_travel_count": int(pva_intralayer_travel_count),
        "pva_max_z_mm": round(float(pva_max_z), 4),
        "part_layer_count": len(part_layer_indices),
        "zhop_travel_count": zhop_travel_count,
        **collision_report,
    }
    return ExternalSourceJob(
        material_paths=material_paths,
        travel_paths=travel_paths,
        meta=meta,
        native_gcode=None,
        native_gcode_translation_mm=part_job.native_gcode_translation_mm,
    )


def _apply_3d_zhop_over_pva(
    travel_path: np.ndarray,
    pva_footprints: list[tuple[float, Polygon | MultiPolygon]],
    *,
    clearance_mm: float,
    z_tol_mm: float,
) -> tuple[np.ndarray, bool]:
    """Lift Stage-2 planar travel above any cured PVA obstacle intersecting its XY span."""

    arr = np.asarray(travel_path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or not pva_footprints:
        return arr, False
    cur_z = float(np.min(arr[:, 2]))
    line = LineString(arr[:, :2])
    if line.length <= 1e-6:
        return arr, False

    blocking_top_z: float | None = None
    for pva_z, footprint in pva_footprints:
        if pva_z <= cur_z - z_tol_mm:
            continue
        if line.intersects(footprint):
            blocking_top_z = pva_z if blocking_top_z is None else max(blocking_top_z, pva_z)

    if blocking_top_z is None:
        return arr, False

    hop_z = max(cur_z + clearance_mm, blocking_top_z + clearance_mm)
    start_pt = arr[0].copy()
    end_pt = arr[-1].copy()
    lifted = arr.copy()
    lifted[:, 2] = hop_z
    hopped = np.vstack((start_pt, lifted, end_pt))
    return hopped, True


def _audit_printhead_clearance_against_pva(
    part_paths: list[tuple[float, np.ndarray]],
    support_layers: list[ExtractedSupportLayer],
    *,
    support_half_width_mm: float,
    layer_height_mm: float,
) -> dict[str, object]:
    """Check measured resin nozzle/heater-block/upper-housing clearance vs cured PVA."""

    if not support_layers or not part_paths:
        return {
            "collision_status": "ok",
            "part_class": "A/B",
            "heater_block_collision_count": 0,
            "upper_housing_collision_count": 0,
            "nozzle_cone_near_count": 0,
            "min_heater_clearance_mm": None,
            "collision_message": "3D 喷头包络预检通过：未发现与已成型 PVA 支撑碰撞。",
        }

    # Sample cured PVA obstacle voxels (x, y, z_top) at ~1.5 mm resolution along each support path.
    pva_samples: list[np.ndarray] = []
    for layer in support_layers:
        for path in layer.paths:
            pts = _resample_polyline_xy(path, step_mm=1.5)
            if len(pts) > 0:
                pva_samples.append(pts)
    if not pva_samples:
        return {
            "collision_status": "ok",
            "part_class": "A/B",
            "heater_block_collision_count": 0,
            "upper_housing_collision_count": 0,
            "nozzle_cone_near_count": 0,
            "min_heater_clearance_mm": None,
            "collision_message": "3D 喷头包络预检通过：无 PVA 碰撞风险。",
        }

    pva_xyz = np.vstack(pva_samples)
    pva_max_z = float(pva_xyz[:, 2].max())

    heater_hits = 0
    housing_hits = 0
    nozzle_near = 0
    min_heater_margin: float | None = None

    for z_part, path in part_paths:
        if z_part >= pva_max_z - 1e-3:
            continue
        # Sample TCP positions along Stage-2 path below PVA top.
        tcp_pts = _resample_polyline_xy(path, step_mm=2.5)
        if len(tcp_pts) == 0:
            continue
        for tcp in tcp_pts:
            dz = pva_xyz[:, 2] - tcp[2]
            above_mask = dz > (layer_height_mm * 0.5)
            if not np.any(above_mask):
                continue
            dx = pva_xyz[above_mask, 0] - tcp[0]
            dy = pva_xyz[above_mask, 1] - tcp[1]
            dz_a = dz[above_mask]

            # Tier 3: Heater block (h in [5.0, 17.0], X in [-11, 5], Y in [-7, 9])
            hb_mask = (dz_a >= _HEATER_BLOCK_H0_MM - 0.1) & (dz_a <= _HEATER_BLOCK_H1_MM + 0.1)
            if np.any(hb_mask):
                hx = dx[hb_mask]
                hy = dy[hb_mask]
                # Signed distance to expanded heater block rectangle
                ox = np.maximum(
                    _HEATER_BLOCK_X_RANGE_MM[0] - support_half_width_mm - hx,
                    hx - (_HEATER_BLOCK_X_RANGE_MM[1] + support_half_width_mm),
                )
                oy = np.maximum(
                    _HEATER_BLOCK_Y_RANGE_MM[0] - support_half_width_mm - hy,
                    hy - (_HEATER_BLOCK_Y_RANGE_MM[1] + support_half_width_mm),
                )
                outside_x = np.maximum(ox, 0.0)
                outside_y = np.maximum(oy, 0.0)
                inside_pen = np.minimum(np.maximum(ox, oy), 0.0)
                margin = np.hypot(outside_x, outside_y) + inside_pen
                local_min = float(margin.min())
                min_heater_margin = (
                    local_min if min_heater_margin is None else min(min_heater_margin, local_min)
                )
                if local_min < 0.0:
                    heater_hits += 1

            # Tier 4: Upper housing + fan (h in [24.5, 74.5])
            uh_mask = (dz_a >= _UPPER_HOUSING_H0_MM - 0.1) & (dz_a <= _UPPER_HOUSING_H1_MM + 0.1)
            if np.any(uh_mask):
                ux = dx[uh_mask]
                uy = dy[uh_mask]
                hit_uh = (
                    (ux >= _UPPER_HOUSING_X_RANGE_MM[0] - support_half_width_mm)
                    & (ux <= _UPPER_HOUSING_X_RANGE_MM[1] + support_half_width_mm)
                    & (uy >= _UPPER_HOUSING_Y_RANGE_MM[0] - support_half_width_mm)
                    & (uy <= _UPPER_HOUSING_Y_RANGE_MM[1] + support_half_width_mm)
                )
                if np.any(hit_uh):
                    housing_hits += 1

            # Tier 1-2: Nozzle cone / hex (h in (0.25, 5.0))
            nz_mask = (dz_a > layer_height_mm) & (dz_a < _HEATER_BLOCK_H0_MM)
            if np.any(nz_mask):
                r_xy = np.hypot(dx[nz_mask], dy[nz_mask])
                dz_n = dz_a[nz_mask]
                cone_r = np.where(
                    dz_n <= _NOZZLE_CONE_H1_MM,
                    _NOZZLE_CONE_R0_MM
                    + np.maximum(0.0, dz_n - _NOZZLE_CONE_H0_MM)
                    / (_NOZZLE_CONE_H1_MM - _NOZZLE_CONE_H0_MM)
                    * (_NOZZLE_CONE_R1_MM - _NOZZLE_CONE_R0_MM),
                    _NOZZLE_HEX_R_MM,
                )
                if np.any(r_xy < cone_r + support_half_width_mm * 0.35):
                    nozzle_near += 1

    if heater_hits > 0 or housing_hits > 0:
        status = "collision"
        part_class = "C"
        msg = (
            f"检测到 3D 喷头干涉风险（C 类）：加热铝块冲突 {heater_hits} 处、"
            f"散热块/风扇冲突 {housing_hits} 处；建议增大水平退让、调整朝向或分阶段换料。"
        )
    elif nozzle_near > 0:
        status = "caution"
        part_class = "B"
        msg = (
            f"加热铝块与散热块无碰撞（B 类），但喷嘴锥面/六角段与已成型 PVA 邻近 "
            f"{nozzle_near} 处；可一次性打印并建议实机空跑复核。"
        )
    else:
        status = "ok"
        part_class = "A/B"
        msg = "3D 喷头三段包络（喷嘴/加热块/散热风扇）预检全部通过：支持一次性打完 PVA 支撑后快换 PLA。"

    return {
        "collision_status": status,
        "part_class": part_class,
        "heater_block_collision_count": int(heater_hits),
        "upper_housing_collision_count": int(housing_hits),
        "nozzle_cone_near_count": int(nozzle_near),
        "min_heater_clearance_mm": (
            None if min_heater_margin is None else round(float(min_heater_margin), 3)
        ),
        "collision_message": msg,
    }


def _resample_polyline_xy(path: np.ndarray, *, step_mm: float) -> np.ndarray:
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.shape[0] == 1:
        return arr[:, :3]
    out: list[np.ndarray] = [arr[0, :3]]
    for i in range(len(arr) - 1):
        p0 = arr[i, :3]
        p1 = arr[i + 1, :3]
        seg_len = float(np.linalg.norm(p1[:2] - p0[:2]))
        if seg_len > step_mm:
            n_steps = max(2, int(math.ceil(seg_len / step_mm)))
            for k in range(1, n_steps):
                t = k / n_steps
                out.append(p0 + (p1 - p0) * t)
        out.append(p1)
    return np.asarray(out, dtype=np.float64)
