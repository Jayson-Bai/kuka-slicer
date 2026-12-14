"""Drop short Prusa resin infill strokes while preserving travel/print continuity.

This pass is strictly scoped to the Prusa resin pipeline (both planar G-code
and curved-surface external-NPZ paths).  It removes only ``role == "infill"``
resin strokes whose nominal polyline arc length is below the configured
threshold (default 3.0 mm), then rebuilds affected intra-layer and cross-layer
non-depositing travels using ``HoleSafeTravelRouter`` so downstream Core
conversion and previews never see dangling travels, ghost detours, or invalid
``motion_order`` indexes.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math

import numpy as np

from .external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from .honeycomb_pathing import HoleSafeTravelRouter, solid_geometry_at_z
from .stl_io import Mesh


DEFAULT_PRUSA_MIN_INFILL_PATH_LENGTH_MM = 3.0
_LENGTH_EPS_MM = 1e-9


@dataclass(slots=True)
class PrusaLayerMotion:
    """Normalized per-layer resin deposit/travel sequence for Prusa filtering."""

    layer_index: int
    paths: list[np.ndarray]
    extrusion: list[np.ndarray | None]
    roles: list[str]
    travel: list[np.ndarray]
    motions: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class ShortInfillFilterReport:
    """Compact audit record attached to job metadata after filtering."""

    min_length_mm: float
    dropped_count_total: int
    dropped_by_layer: dict[str, int]
    changed_layers: list[int]
    floor_guarded_layers: list[int]

    def to_metadata(self) -> dict[str, object]:
        return {
            "min_length_mm": float(self.min_length_mm),
            "dropped_count_total": int(self.dropped_count_total),
            "dropped_by_layer": dict(self.dropped_by_layer),
            "changed_layers": list(self.changed_layers),
            "floor_guarded_layers": list(self.floor_guarded_layers),
        }


def path_nominal_length_mm(points: np.ndarray) -> float:
    """Return the 3D Euclidean polyline arc length of a deposited stroke."""

    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] < 2 or coords.shape[1] < 2:
        return 0.0
    columns = min(3, coords.shape[1])
    deltas = np.diff(coords[:, :columns], axis=0)
    return float(np.linalg.norm(deltas, axis=1).sum())


def _default_motions(deposit_count: int, travel_count: int) -> list[dict[str, object]]:
    motions: list[dict[str, object]] = [
        {"kind": "deposit", "index": index} for index in range(deposit_count)
    ]
    motions.extend({"kind": "travel", "index": index} for index in range(travel_count))
    return motions


def _last_deposit_index(
    motions: list[dict[str, object]],
    deposit_count: int,
) -> int | None:
    for motion in reversed(motions):
        if motion.get("kind") == "deposit":
            index = motion.get("index")
            if isinstance(index, int) and 0 <= index < deposit_count:
                return index
    return deposit_count - 1 if deposit_count > 0 else None


def _build_layer_router(
    oriented_mesh: Mesh | None,
    z_value: float,
    line_width: float,
    tolerance: float,
) -> HoleSafeTravelRouter | None:
    if oriented_mesh is None:
        return None
    try:
        solid = solid_geometry_at_z(oriented_mesh, z_value, float(tolerance))
    except ValueError:
        return None
    if solid.is_empty:
        return None
    spacing = max(float(line_width) * 0.5, float(tolerance) * 10.0, 0.25)
    return HoleSafeTravelRouter(solid, {}, spacing_mm=spacing)


def _route_xy_points(
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    z_value: float,
    reference_point: np.ndarray,
    router: HoleSafeTravelRouter | None,
) -> np.ndarray:
    """Create a >=2-point travel polyline at ``z_value`` with matching columns."""

    start_tuple = (float(start_xy[0]), float(start_xy[1]))
    end_tuple = (float(end_xy[0]), float(end_xy[1]))
    route: list[tuple[float, float]] | None = None
    if start_tuple == end_tuple:
        route = [start_tuple, end_tuple]
    elif router is not None:
        try:
            route = router.route(start_tuple, end_tuple)
        except RuntimeError:
            route = None
    if route is None or len(route) < 2:
        route = [start_tuple, end_tuple]

    ncol = int(reference_point.shape[0])
    if ncol >= 6:
        abc = np.asarray(reference_point[3:6], dtype=np.float64)
        return np.asarray(
            [[px, py, z_value, abc[0], abc[1], abc[2]] for px, py in route],
            dtype=np.float64,
        )
    return np.asarray([[px, py, z_value] for px, py in route], dtype=np.float64)


def filter_short_prusa_infill_layers(
    layers: list[PrusaLayerMotion],
    *,
    oriented_mesh: Mesh | None,
    min_length_mm: float,
    line_width: float,
    tolerance: float,
) -> tuple[list[PrusaLayerMotion], ShortInfillFilterReport]:
    """Filter resin ``infill`` paths shorter than ``min_length_mm`` across layers.

    Guarantees:
    - Only paths with ``role == "infill"`` are eligible for removal.
    - If a layer has no non-infill paths and every infill path is below the
      threshold, the single longest infill path on that layer is retained so
      logical layer indexing never collapses into an empty layer.
    - All intra-layer and cross-layer travels affected by removed strokes are
      rebuilt cleanly and ``motions`` indexes are remapped 1:1.
    """

    threshold = float(min_length_mm)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("prusa min_infill_path_length_mm must be finite and non-negative")

    if threshold <= 0.0 or not layers:
        return (
            layers,
            ShortInfillFilterReport(
                min_length_mm=threshold,
                dropped_count_total=0,
                dropped_by_layer={},
                changed_layers=[],
                floor_guarded_layers=[],
            ),
        )

    endpoint_tol = max(float(tolerance), 1e-6)
    updated_layers: list[PrusaLayerMotion] = []
    dropped_by_layer: dict[str, int] = {}
    changed_layers: list[int] = []
    floor_guarded_layers: list[int] = []
    dropped_total = 0

    prev_layer_end_xy: np.ndarray | None = None
    prev_layer_end_changed = False

    for layer in layers:
        deposit_count = len(layer.paths)
        if deposit_count == 0 or len(layer.roles) != deposit_count:
            updated_layers.append(layer)
            continue

        motions = (
            list(layer.motions)
            if layer.motions
            else _default_motions(deposit_count, len(layer.travel))
        )
        lengths = [path_nominal_length_mm(path) for path in layer.paths]
        droppable = [
            index
            for index, role in enumerate(layer.roles)
            if role == "infill" and lengths[index] < threshold - _LENGTH_EPS_MM
        ]

        # Empty-layer floor guard: if dropping all short infill paths would
        # leave zero resin paths on this layer, retain the longest one.
        if len(droppable) == deposit_count and deposit_count > 0:
            longest_index = max(droppable, key=lambda idx: lengths[idx])
            droppable = [index for index in droppable if index != longest_index]
            floor_guarded_layers.append(layer.layer_index)

        dropped_set = set(droppable)
        orig_last_deposit = _last_deposit_index(motions, deposit_count)

        if not dropped_set and not prev_layer_end_changed:
            updated_layers.append(layer)
            if orig_last_deposit is not None:
                prev_layer_end_xy = np.asarray(
                    layer.paths[orig_last_deposit][-1, :2], dtype=np.float64
                ).copy()
            prev_layer_end_changed = False
            continue

        # Compress kept deposits while preserving original relative order.
        new_paths: list[np.ndarray] = []
        new_extrusion: list[np.ndarray | None] = []
        new_roles: list[str] = []
        old_to_new: dict[int, int] = {}
        for old_index in range(deposit_count):
            if old_index in dropped_set:
                continue
            old_to_new[old_index] = len(new_paths)
            new_paths.append(np.asarray(layer.paths[old_index], dtype=np.float64).copy())
            ext = layer.extrusion[old_index] if old_index < len(layer.extrusion) else None
            new_extrusion.append(None if ext is None else np.asarray(ext, dtype=np.float64).copy())
            new_roles.append(layer.roles[old_index])

        router_initialized = False
        router: HoleSafeTravelRouter | None = None

        def get_router(z_value: float) -> HoleSafeTravelRouter | None:
            nonlocal router_initialized, router
            if not router_initialized:
                router = _build_layer_router(oriented_mesh, z_value, line_width, tolerance)
                router_initialized = True
            return router

        new_travel: list[np.ndarray] = []
        new_motions: list[dict[str, object]] = []
        travel_copied = False

        seen_any_deposit = False
        seen_kept_deposit = False
        had_leading_travel = False
        last_kept_old_index: int | None = None
        pending_travels: list[int] = []
        dropped_since_last_kept = False

        def append_existing_travels(indices: list[int]) -> None:
            for t_idx in indices:
                new_idx = len(new_travel)
                new_travel.append(np.asarray(layer.travel[t_idx], dtype=np.float64).copy())
                new_motions.append({"kind": "travel", "index": new_idx})

        for motion in motions:
            kind = motion.get("kind")
            index = motion.get("index")
            if not isinstance(index, int):
                continue
            if kind == "travel":
                if 0 <= index < len(layer.travel):
                    if not seen_any_deposit:
                        had_leading_travel = True
                    pending_travels.append(index)
                continue
            if kind != "deposit" or not (0 <= index < deposit_count):
                continue

            seen_any_deposit = True
            if index in dropped_set:
                dropped_since_last_kept = True
                continue

            target_point = np.asarray(layer.paths[index][0], dtype=np.float64)
            target_z = float(target_point[2])

            if not seen_kept_deposit:
                need_rebuild_lead = dropped_since_last_kept or prev_layer_end_changed
                if not need_rebuild_lead:
                    append_existing_travels(pending_travels)
                elif had_leading_travel and pending_travels:
                    lead_start_xy = (
                        prev_layer_end_xy
                        if prev_layer_end_xy is not None
                        else np.asarray(layer.travel[pending_travels[0]][0, :2], dtype=np.float64)
                    )
                    rebuilt = _route_xy_points(
                        lead_start_xy,
                        target_point[:2],
                        target_z,
                        target_point,
                        get_router(target_z),
                    )
                    new_idx = len(new_travel)
                    new_travel.append(rebuilt)
                    new_motions.append({"kind": "travel", "index": new_idx})
                    travel_copied = True
            else:
                assert last_kept_old_index is not None
                if not dropped_since_last_kept:
                    append_existing_travels(pending_travels)
                else:
                    start_point = np.asarray(
                        layer.paths[last_kept_old_index][-1], dtype=np.float64
                    )
                    rebuilt = _route_xy_points(
                        start_point[:2],
                        target_point[:2],
                        target_z,
                        target_point,
                        get_router(target_z),
                    )
                    new_idx = len(new_travel)
                    new_travel.append(rebuilt)
                    new_motions.append({"kind": "travel", "index": new_idx})
                    travel_copied = True

            new_motions.append({"kind": "deposit", "index": old_to_new[index]})
            seen_kept_deposit = True
            last_kept_old_index = index
            pending_travels = []
            dropped_since_last_kept = False

        # Handle trailing travels after the last kept deposit.
        if not dropped_since_last_kept and pending_travels:
            append_existing_travels(pending_travels)

        layer_changed = bool(dropped_set) or travel_copied
        if dropped_set:
            dropped_count = len(dropped_set)
            dropped_by_layer[str(layer.layer_index)] = dropped_count
            dropped_total += dropped_count
        if layer_changed:
            changed_layers.append(layer.layer_index)

        if last_kept_old_index is not None:
            new_end_xy = np.asarray(
                layer.paths[last_kept_old_index][-1, :2], dtype=np.float64
            ).copy()
            if orig_last_deposit is not None and last_kept_old_index != orig_last_deposit:
                orig_end_xy = np.asarray(
                    layer.paths[orig_last_deposit][-1, :2], dtype=np.float64
                )
                prev_layer_end_changed = (
                    float(np.linalg.norm(new_end_xy - orig_end_xy)) > endpoint_tol
                )
            else:
                prev_layer_end_changed = False
            prev_layer_end_xy = new_end_xy
        else:
            prev_layer_end_changed = False

        updated_layers.append(
            PrusaLayerMotion(
                layer_index=layer.layer_index,
                paths=new_paths,
                extrusion=new_extrusion,
                roles=new_roles,
                travel=new_travel,
                motions=new_motions,
            )
        )

    report = ShortInfillFilterReport(
        min_length_mm=threshold,
        dropped_count_total=dropped_total,
        dropped_by_layer=dropped_by_layer,
        changed_layers=changed_layers,
        floor_guarded_layers=floor_guarded_layers,
    )
    return updated_layers, report


def filter_short_prusa_infill_external_job(
    job: ExternalSourceJob,
    oriented_mesh: Mesh | None,
    *,
    min_length_mm: float,
    line_width: float,
    tolerance: float,
) -> ExternalSourceJob:
    """Apply Prusa short-infill filtering to an ``ExternalSourceJob``."""

    roles_root = job.meta.get("path_roles")
    roles_by_layer = roles_root.get("R", {}) if isinstance(roles_root, dict) else {}
    motion_order = job.meta.get("motion_order", {})
    if not isinstance(roles_by_layer, dict) or not isinstance(motion_order, dict):
        return job

    travel_by_layer = {group.layer_index: group for group in job.travel_paths}
    resin_groups = [group for group in job.material_paths if group.material == "R"]
    if not resin_groups:
        return job

    layer_inputs: list[PrusaLayerMotion] = []
    for group in sorted(resin_groups, key=lambda item: item.layer_index):
        layer_key = str(group.layer_index)
        roles = roles_by_layer.get(layer_key, [])
        motions = motion_order.get(layer_key, [])
        travel_group = travel_by_layer.get(group.layer_index)
        extrusion_list: list[np.ndarray | None] = (
            list(group.extrusion)
            if group.extrusion is not None
            else [None] * len(group.paths)
        )
        layer_inputs.append(
            PrusaLayerMotion(
                layer_index=group.layer_index,
                paths=list(group.paths),
                extrusion=extrusion_list,
                roles=list(roles) if isinstance(roles, list) else [],
                travel=list(travel_group.paths) if travel_group is not None else [],
                motions=list(motions) if isinstance(motions, list) else [],
            )
        )

    filtered_layers, report = filter_short_prusa_infill_layers(
        layer_inputs,
        oriented_mesh=oriented_mesh,
        min_length_mm=min_length_mm,
        line_width=line_width,
        tolerance=tolerance,
    )
    if not report.changed_layers and not report.floor_guarded_layers:
        return job

    filtered_by_layer = {item.layer_index: item for item in filtered_layers}
    updated_material_paths: list[MaterialPaths] = []
    for group in job.material_paths:
        if group.material != "R" or group.layer_index not in filtered_by_layer:
            updated_material_paths.append(group)
            continue
        item = filtered_by_layer[group.layer_index]
        extrusion = (
            None
            if group.extrusion is None
            else [
                np.asarray(values, dtype=np.float64)
                for values in item.extrusion
                if values is not None
            ]
        )
        updated_material_paths.append(
            MaterialPaths(group.layer_index, "R", item.paths, extrusion)
        )

    updated_travel_paths: list[TravelPaths] = []
    seen_travel_layers: set[int] = set()
    for group in job.travel_paths:
        seen_travel_layers.add(group.layer_index)
        if group.layer_index in filtered_by_layer:
            travels = filtered_by_layer[group.layer_index].travel
            if travels:
                updated_travel_paths.append(TravelPaths(group.layer_index, travels))
        else:
            updated_travel_paths.append(group)
    for item in filtered_layers:
        if item.layer_index not in seen_travel_layers and item.travel:
            updated_travel_paths.append(TravelPaths(item.layer_index, item.travel))
    updated_travel_paths.sort(key=lambda item: item.layer_index)

    updated_roles_r = dict(roles_by_layer)
    updated_motion_order = dict(motion_order)
    for item in filtered_layers:
        key = str(item.layer_index)
        if key in updated_roles_r or item.roles:
            updated_roles_r[key] = list(item.roles)
        if item.motions:
            updated_motion_order[key] = list(item.motions)

    meta = dict(job.meta)
    meta["path_roles"] = {**(dict(roles_root) if isinstance(roles_root, dict) else {}), "R": updated_roles_r}
    meta["motion_order"] = updated_motion_order
    meta["prusa_short_infill_filter"] = report.to_metadata()
    return ExternalSourceJob(
        material_paths=updated_material_paths,
        travel_paths=updated_travel_paths,
        meta=meta,
        native_gcode=job.native_gcode,
        native_gcode_translation_mm=job.native_gcode_translation_mm,
    )


def filter_short_prusa_infill_source_job(
    job,
    planning_mesh: Mesh | None,
    *,
    min_length_mm: float,
    line_width: float,
    tolerance: float,
):
    """Apply Prusa short-infill filtering to an ``external_npz_preprocessor.SourceJob``."""

    roles_root = job.meta.get("path_roles")
    roles_by_layer = roles_root.get("R", {}) if isinstance(roles_root, dict) else {}
    motion_order = job.meta.get("motion_order", {})
    if not isinstance(roles_by_layer, dict) or not isinstance(motion_order, dict):
        return job

    source_npz = importlib.import_module("external_npz_preprocessor.source_npz")
    LayerPaths = source_npz.LayerPaths
    MaterialPath = source_npz.MaterialPath
    SourceJob = source_npz.SourceJob
    TravelPath = source_npz.TravelPath

    fiber_travel_root = job.meta.get("fiber_travel_path_indexes")
    fiber_travel_by_layer = (
        dict(fiber_travel_root) if isinstance(fiber_travel_root, dict) else {}
    )

    layer_inputs: list[PrusaLayerMotion] = []
    for layer in job.layers:
        key = str(layer.index)
        roles = roles_by_layer.get(key, [])
        motions = motion_order.get(key, [])
        layer_inputs.append(
            PrusaLayerMotion(
                layer_index=layer.index,
                paths=[np.asarray(path.points, dtype=np.float64) for path in layer.resin_paths],
                extrusion=[
                    None if path.extrusion is None else np.asarray(path.extrusion, dtype=np.float64)
                    for path in layer.resin_paths
                ],
                roles=list(roles) if isinstance(roles, list) else [],
                travel=[np.asarray(path.points, dtype=np.float64) for path in layer.travel_paths],
                motions=list(motions) if isinstance(motions, list) else [],
            )
        )

    filtered_layers, report = filter_short_prusa_infill_layers(
        layer_inputs,
        oriented_mesh=planning_mesh,
        min_length_mm=min_length_mm,
        line_width=line_width,
        tolerance=tolerance,
    )
    if not report.changed_layers and not report.floor_guarded_layers:
        return job

    updated_layers = []
    updated_roles_r = dict(roles_by_layer)
    updated_motion_order = dict(motion_order)
    updated_fiber_travel = dict(fiber_travel_by_layer)

    for orig_layer, filtered in zip(job.layers, filtered_layers):
        key = str(orig_layer.index)
        resin_paths = [
            MaterialPath("R", new_order, points, extrusion)
            for new_order, (points, extrusion) in enumerate(
                zip(filtered.paths, filtered.extrusion)
            )
        ]
        travel_paths = [
            TravelPath(new_order, points)
            for new_order, points in enumerate(filtered.travel)
        ]
        # Preserve any appended fiber-only interpath travels and remap their indexes.
        orig_fiber_indices = fiber_travel_by_layer.get(key)
        if isinstance(orig_fiber_indices, list) and orig_fiber_indices:
            new_fiber_indices: list[int] = []
            for old_t_idx in orig_fiber_indices:
                if isinstance(old_t_idx, int) and 0 <= old_t_idx < len(orig_layer.travel_paths):
                    new_t_idx = len(travel_paths)
                    travel_paths.append(
                        TravelPath(
                            new_t_idx,
                            np.asarray(orig_layer.travel_paths[old_t_idx].points, dtype=np.float64).copy(),
                        )
                    )
                    new_fiber_indices.append(new_t_idx)
            updated_fiber_travel[key] = new_fiber_indices

        updated_layers.append(
            LayerPaths(
                index=orig_layer.index,
                resin_paths=resin_paths,
                fiber_paths=list(orig_layer.fiber_paths),
                travel_paths=travel_paths,
            )
        )
        if key in updated_roles_r or filtered.roles:
            updated_roles_r[key] = list(filtered.roles)
        if filtered.motions:
            updated_motion_order[key] = list(filtered.motions)

    meta = dict(job.meta)
    meta["path_roles"] = {**(dict(roles_root) if isinstance(roles_root, dict) else {}), "R": updated_roles_r}
    meta["motion_order"] = updated_motion_order
    if fiber_travel_by_layer:
        meta["fiber_travel_path_indexes"] = updated_fiber_travel
    meta["prusa_short_infill_filter"] = report.to_metadata()
    return SourceJob(meta=meta, layers=updated_layers)
