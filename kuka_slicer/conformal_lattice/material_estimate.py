"""Material accounting from analytic path lengths (fast UI path).

The continuous-course workflow replaces the honeycomb wall graph entirely with
analytic X courses; the retained resin material is the rectangular perimeter,
optional grip partitions, and those courses.  All of these are functions of
the design JSON and the height field, so the length-based estimate never needs
the expensive LSCM parameterization / overlap scan / rosy-6 orientation solve.

Resin volume = path length * fixed 2 mm bead width * layer height * extrusion
scale.  Fiber feed = path length * fiber extrusion scale.  These are pure
"path theory" values; the older exact estimate (which also resolves course
visit order and Core fitting) remains available as estimate_material_exact.
"""
from __future__ import annotations

import hashlib
import json
import math
import copy
import threading

import numpy as np

RESIN_FIXED_BEAD_WIDTH_MM = 2.0
RESIN_FILAMENT_DIAMETER_MM = 1.75
RESIN_FILAMENT_AREA_MM2 = math.pi * (RESIN_FILAMENT_DIAMETER_MM / 2.0) ** 2
RESIN_FILAMENT_LENGTH_PER_MM3 = 1.0 / RESIN_FILAMENT_AREA_MM2

_estimate_cache: dict[tuple, dict] = {}
_estimate_inflight: dict[tuple, list[object]] = {}
_estimate_cache_lock = threading.Lock()
_ESTIMATE_CACHE_LIMIT = 128


def _polyline_length_mm(points_xyz) -> float:
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1).sum())


def _layer_schedule(spec, core):
    """Return (alpha_by_layer, base_z_by_layer, layer_count) without embedding."""
    from .height_planning import nearest_resin_layer_count

    layer_height = float(core.resin.layer_height_mm)
    count = nearest_resin_layer_count(float(spec.part["final_height_mm"]), layer_height)
    base_z = (np.arange(count, dtype=np.float64) + 1.0) * layer_height
    if spec.source_provider == "planar":
        return np.zeros(count, dtype=np.float64), base_z, count
    from .layer_embedding import _symmetric_alphas_at_physical_z

    embedding = spec.layer_embedding
    transition = str(embedding.get("transition", "linear"))
    transition_steps = (
        int(embedding["transition_step_count"])
        if embedding.get("transition_step_policy", "auto_to_midplane") == "manual"
        else None
    )
    alpha = _symmetric_alphas_at_physical_z(
        count,
        surface_start_layer=int(embedding["surface_start_layer"]),
        transition_step_count=transition_steps,
        positions_mm=base_z,
        transition=transition,  # type: ignore[arg-type]
    )
    return alpha, base_z, count


def _perimeter_xy(spec, should_subdivide: bool) -> np.ndarray:
    length = float(spec.part["length_mm"])
    width = float(spec.part["width_mm"])
    rect = np.asarray(
        [[0.0, 0.0], [length, 0.0], [length, width], [0.0, width], [0.0, 0.0]],
        dtype=np.float64,
    )
    if not should_subdivide:
        return rect
    from .continuous_course import DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM, subdivide_polyline_xy

    return subdivide_polyline_xy(rect, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)


def _conformal_perimeter_length(surface, alpha, base_z, bounds, samples) -> float:
    """3-D arc length of the rectangular boundary sampled on the grid."""
    x_min, y_min, x_max, y_max = bounds
    samples_x, samples_y = samples
    total = 0.0
    for xs, ys in (
        (np.linspace(x_min, x_max, samples_x), np.full(samples_x, y_min)),
        (np.full(samples_y, x_max), np.linspace(y_min, y_max, samples_y)),
        (np.linspace(x_max, x_min, samples_x), np.full(samples_x, y_max)),
        (np.full(samples_y, x_min), np.linspace(y_max, y_min, samples_y)),
    ):
        h = np.asarray(surface.height(xs, ys), dtype=np.float64)
        z = base_z + alpha * (h - surface.z_reference_mm)
        pts = np.column_stack((xs, ys, z))
        total += _polyline_length_mm(pts)
    return total


def _planar_perimeter_length(spec) -> float:
    return 2.0 * (float(spec.part["length_mm"]) + float(spec.part["width_mm"]))


def _course_length(path_xy, surface, alpha, base_z) -> float:
    xy = np.asarray(path_xy, dtype=np.float64)
    h = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
    z = base_z + alpha * (h - surface.z_reference_mm)
    return _polyline_length_mm(np.column_stack((xy, z)))


def _fiber_interface_indices(spec, alpha) -> tuple[int, ...]:
    from ..fiber_interlayers import plan_flat_resin_interlayers

    schedule = plan_flat_resin_interlayers(range(len(alpha)))
    return schedule.after_resin_layer_indices


def _segment_coasting_removed_e(xyz: np.ndarray, e: np.ndarray, coast_distance_mm: float) -> float:
    coast = float(coast_distance_mm)
    if coast <= 0.0 or len(e) < 2:
        return 0.0
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz[:, :3], axis=0), axis=1))]
    path_length = float(distance[-1])
    if path_length <= 2.0 * coast:
        return 0.0
    return max(0.0, float(e[-1] - np.interp(path_length - coast, distance, e)))


def _resolve_layer_last_coast_distance_mm(core) -> float:
    base_coast = max(0.0, float(getattr(core.resin, "coast_distance_mm", 0.0)))
    raw_last = getattr(core.resin, "layer_last_coast_distance_mm", None)
    # Match Core npz_exporter semantics: inherit base coast ONLY when None;
    # an explicit 0.0 disables coasting on the last resin path of each layer.
    if raw_last is None:
        return base_coast
    last_val = float(raw_last)
    if not math.isfinite(last_val) or last_val < 0.0:
        raise ValueError("layer_last_coast_distance_mm must be finite and nonnegative")
    return last_val


def _compute_fast_estimate(
    config,
    *,
    fiber_enabled,
    core,
    core_explicit,
    fiber_line_width_mm: float | None = None,
    fiber_filament_diameter_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
):
    from ..ui_server import _core_print_params_path
    from .contracts import load_conformal_lattice_spec
    from .continuous_course import (
        DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
        DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM,
        build_continuous_course_plan,
        build_fiber_smoothed_course_plan,
        build_resin_staggered_course_xy,
        resolve_fiber_corner_smoothing_params,
        subdivide_polyline_xy,
        subdivide_polyline_xy_with_segment_scales,
    )
    from .dynamic_extrusion import (
        DynamicResinExtrusionConfig,
        compute_layers_dynamic_resin_paths_and_profiles,
    )
    from .fiber_params import resolve_conformal_fiber_process_params
    from .surface_field import has_nonzero_surface_curvature, height_field_from_spec

    spec = load_conformal_lattice_spec(json.dumps(config).encode("utf-8"))
    is_planar = spec.source_provider == "planar"
    should_subdivide = has_nonzero_surface_curvature(spec.source_surface)
    surface = height_field_from_spec(spec)
    alpha, base_z, layer_count = _layer_schedule(spec, core)
    plan = build_continuous_course_plan(spec)

    fiber_indices = _fiber_interface_indices(spec, alpha)
    valid_fiber_layers = tuple(i for i in fiber_indices if 0 <= i < layer_count)
    valid_fiber_set = set(valid_fiber_layers)

    resin = core.resin
    fiber = core.fiber
    resin_line_width = float(spec.manufacturing.get("nominal_bead_width_mm", RESIN_FIXED_BEAD_WIDTH_MM))
    resolved_fiber = resolve_conformal_fiber_process_params(
        spec,
        core_params=core,
        fiber_deposited_width_mm=fiber_line_width_mm,
        fiber_filament_diameter_mm=fiber_filament_diameter_mm,
        fiber_layer_height_mm=fiber_layer_height_mm,
        fiber_pair_clearance_mm=fiber_pair_clearance_mm,
    )
    fiber_h = float(resolved_fiber.fiber_layer_height_mm) if fiber_enabled else 0.0
    fiber_w = float(resolved_fiber.fiber_deposited_width_mm)
    fiber_d = float(resolved_fiber.fiber_filament_diameter_mm)
    fiber_clr = float(resolved_fiber.fiber_pair_clearance_mm)
    coast_distance_mm = max(0.0, float(getattr(resin, "coast_distance_mm", 0.0)))
    layer_last_coast_distance_mm = _resolve_layer_last_coast_distance_mm(core)
    dyn_config = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=float(resin.layer_height_mm),
        nominal_resin_line_width_mm=resin_line_width,
        previous_resin_line_width_mm=resin_line_width,
        nominal_resin_e_per_mm=float(resin.e_per_mm()),
        fiber_enabled=bool(fiber_enabled),
        fiber_layer_indices=valid_fiber_layers if fiber_enabled else (),
        fiber_line_width_mm=fiber_w,
        fiber_layer_height_mm=fiber_h,
        fiber_filament_diameter_mm=fiber_d,
        fiber_extrusion_scale=float(fiber.e_per_mm()) if fiber_enabled else 1.0,
    )

    staggered_resin = bool(spec.lattice.get("resin_staggered_seam_enabled", False))
    seam_offset_mm = float(
        spec.lattice.get("resin_staggered_seam_offset_mm", DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM)
    )
    fiber_corner_smoothing = bool(spec.lattice.get("fiber_corner_smoothing_enabled", False))
    sampled_courses_xy = tuple(
        subdivide_polyline_xy(xy, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)
        if should_subdivide
        else np.asarray(xy, dtype=np.float64)
        for xy in plan.paths_xy
    )
    if fiber_enabled and valid_fiber_layers and fiber_corner_smoothing:
        resolved_smooth = resolve_fiber_corner_smoothing_params(
            spec,
            fiber_deposited_width_mm=fiber_w,
            fiber_pair_clearance_mm=fiber_clr,
        )
        smoothed_fiber_plan = build_fiber_smoothed_course_plan(
            plan,
            horizontal_outward_offset_mm=float(resolved_smooth["horizontal_outward_offset_mm"]),
            diagonal_outward_offset_mm=float(resolved_smooth["diagonal_outward_offset_mm"]),
            corner_radius_mm=float(resolved_smooth["corner_radius_mm"]),
            min_bending_radius_mm=float(resolved_smooth["min_bending_radius_mm"]),
            fiber_deposited_width_mm=float(resolved_smooth["fiber_deposited_width_mm"]),
            fiber_pair_clearance_mm=float(resolved_smooth["fiber_pair_clearance_mm"]),
            nominal_tow_width_mm=resin_line_width,
            compute_band_diagnostics=False,
        )
        sampled_fiber_courses_xy = tuple(
            subdivide_polyline_xy(xy, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)
            if should_subdivide
            else np.asarray(xy, dtype=np.float64)
            for xy in smoothed_fiber_plan.paths_xy
        )
    else:
        sampled_fiber_courses_xy = sampled_courses_xy
    perim_xy = _perimeter_xy(spec, should_subdivide)

    def _embed_surface_xyz_and_normals(xy: np.ndarray, a_val: float, bz_val: float) -> tuple[np.ndarray, np.ndarray]:
        h_val = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
        xyz = np.column_stack((xy, bz_val + a_val * (h_val - surface.z_reference_mm)))
        if abs(a_val) <= 1e-12:
            norms = np.zeros_like(xyz)
            norms[:, 2] = 1.0
        else:
            gx, gy = surface.gradient(xy[:, 0], xy[:, 1])
            norms = np.column_stack((-a_val * np.asarray(gx, dtype=np.float64), -a_val * np.asarray(gy, dtype=np.float64), np.ones(len(xy))))
            norms /= np.linalg.norm(norms, axis=1, keepdims=True)
        return xyz, norms

    resin_length_mm = 0.0
    resin_feed_mm = 0.0
    resin_coasting_removed_mm = 0.0
    resin_path_count = 0
    layer_last_paths: list[dict[str, object]] = []
    fiber_length_mm = 0.0
    fiber_path_count = 0
    prev_fiber_paths: list[np.ndarray] = []
    prepared_layers: list[tuple[int, list[np.ndarray], list[str], list[np.ndarray | None], list[np.ndarray]]] = []
    for index in range(layer_count):
        a = float(alpha[index])
        bz = float(base_z[index])

        pts_p, _ = _embed_surface_xyz_and_normals(perim_xy, a, bz)
        layer_resin_paths: list[np.ndarray] = [pts_p]
        layer_resin_roles: list[str] = ["conformal_outer_boundary"]
        layer_resin_scales: list[np.ndarray | None] = [None]

        if staggered_resin:
            staggered_items = build_resin_staggered_course_xy(
                plan, layer_index=index, seam_offset_mm=seam_offset_mm
            )
            resin_iter = [
                subdivide_polyline_xy_with_segment_scales(xy, sc, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)
                if should_subdivide
                else (np.asarray(xy, dtype=np.float64), np.asarray(sc, dtype=np.float64))
                for xy, sc in staggered_items
            ]
        else:
            resin_iter = [(xy, None) for xy in sampled_courses_xy]

        for xy, seg_scales in resin_iter:
            pts_c, _ = _embed_surface_xyz_and_normals(xy, a, bz)
            layer_resin_paths.append(pts_c)
            layer_resin_roles.append("conformal_continuous_course_fragment")
            layer_resin_scales.append(seg_scales)

        prepared_layers.append(
            (index, layer_resin_paths, layer_resin_roles, layer_resin_scales, prev_fiber_paths)
        )

        # Embed normal-offset fiber paths for this layer so both fiber arc
        # length and next layer's spatial fiber-volume deduction match Core exactly.
        if fiber_enabled and index in valid_fiber_set:
            curr_fiber_paths: list[np.ndarray] = []
            for xy in sampled_fiber_courses_xy:
                base_xyz, norms = _embed_surface_xyz_and_normals(xy, a, bz)
                fiber_xyz = base_xyz + fiber_h * norms
                curr_fiber_paths.append(fiber_xyz)
                fiber_length_mm += _polyline_length_mm(fiber_xyz)
                fiber_path_count += 1
            prev_fiber_paths = curr_fiber_paths
        else:
            prev_fiber_paths = []

    layer_tasks = [
        (idx, r_paths, r_roles, [None] * len(r_paths), p_fibers, r_scales)
        for idx, r_paths, r_roles, r_scales, p_fibers in prepared_layers
    ]
    layer_results = compute_layers_dynamic_resin_paths_and_profiles(
        layer_tasks,
        surface=surface,
        alpha_by_layer=alpha,
        base_z_by_layer_mm=base_z,
        config=dyn_config,
        allow_subdivide=False,
    )
    for (index, layer_resin_paths, layer_resin_roles, _scales, _pf), (
        _out_paths,
        profiles,
        _out_scales,
        _stats,
    ) in zip(prepared_layers, layer_results):
        n_layer_paths = len(layer_resin_paths)
        for p_idx, (pts_r, prof_r) in enumerate(zip(layer_resin_paths, profiles)):
            resin_length_mm += _polyline_length_mm(pts_r)
            resin_feed_mm += float(prof_r[-1] - prof_r[0])
            active_coast = (
                layer_last_coast_distance_mm
                if p_idx == n_layer_paths - 1
                else coast_distance_mm
            )
            removed_i = _segment_coasting_removed_e(pts_r, prof_r, active_coast)
            resin_coasting_removed_mm += removed_i
            if p_idx == n_layer_paths - 1 and len(pts_r) >= 2:
                layer_last_paths.append(
                    {
                        "layer_index": int(index),
                        "path_idx": int(p_idx),
                        "role": str(layer_resin_roles[p_idx]),
                        "start_xy": [float(pts_r[0, 0]), float(pts_r[0, 1])],
                        "end_xy": [float(pts_r[-1, 0]), float(pts_r[-1, 1])],
                        "length_mm": float(_polyline_length_mm(pts_r)),
                        "coast_distance_mm": float(active_coast),
                        "tail_e_removed_mm": float(removed_i),
                    }
                )
            resin_path_count += 1

    resin_volume_mm3 = resin_feed_mm * RESIN_FILAMENT_AREA_MM2
    resin_effective_feed_mm = max(0.0, resin_feed_mm - resin_coasting_removed_mm)
    resin_effective_volume_mm3 = resin_effective_feed_mm * RESIN_FILAMENT_AREA_MM2
    fiber_feed_mm = fiber_length_mm * float(fiber.e_per_mm())

    return {
        "R": {
            "path_length_mm": resin_length_mm,
            "volume_mm3": resin_volume_mm3,
            "feed_mm": resin_feed_mm,
            "source_feed_mm": resin_feed_mm,
            "coasting_removed_feed_mm": resin_coasting_removed_mm,
            "effective_print_feed_mm": resin_effective_feed_mm,
            "source_coasting_feed_mm": resin_effective_feed_mm,
            "effective_print_volume_mm3": resin_effective_volume_mm3,
            "source_coasting_volume_mm3": resin_effective_volume_mm3,
            "layer_count": layer_count,
            "path_count": resin_path_count,
        },
        "F": {
            "path_length_mm": fiber_length_mm,
            "feed_mm": fiber_feed_mm,
            "layer_count": len(valid_fiber_layers) if fiber_enabled else 0,
            "path_count": fiber_path_count,
        },
        "basis": "dynamic_local_layer_thickness_curvature_and_prepreg_volume_v3",
        "resin_e_per_mm": float(resin.e_per_mm()),
        "fiber_e_per_mm": float(fiber.e_per_mm()),
        "resin_layer_height_mm": float(resin.layer_height_mm),
        "fiber_layer_height_mm": float(resolved_fiber.fiber_layer_height_mm),
        "fiber_filament_diameter_mm": fiber_d,
        "fiber_line_width_mm": fiber_w,
        "fiber_pair_clearance_mm": fiber_clr,
        "resolved_fiber_process_params": resolved_fiber.to_report_dict(),
        "resin_extrusion_scale": float(resin.extrusion_scale),
        "resin_coast_distance_mm": coast_distance_mm,
        "resin_layer_last_coast_distance_mm": layer_last_coast_distance_mm,
        "coasting_audit": {
            "coast_distance_mm": coast_distance_mm,
            "layer_last_coast_distance_mm": layer_last_coast_distance_mm,
            "removed_feed_mm": resin_coasting_removed_mm,
            "removed_volume_mm3": resin_coasting_removed_mm * RESIN_FILAMENT_AREA_MM2,
            "prime_length_mm": float(getattr(resin, "prime_length_mm", 0.0)),
            "retract_length_mm": float(getattr(resin, "retract_length_mm", 0.0)),
            "layer_start_prime_mm": getattr(resin, "layer_start_prime_mm", None),
            "layer_end_retract_mm": getattr(resin, "layer_end_retract_mm", None),
            "layer_last_paths": layer_last_paths,
            "includes_min_travel_order": False,
        },
        "bead_width_mm": resin_line_width,
        "filament_diameter_mm": RESIN_FILAMENT_DIAMETER_MM,
        "design_kind": "planar" if is_planar else "conformal",
        "design_label": "平面件" if is_planar else "曲面件",
        "core_params_source": "explicit" if core_explicit else str(_core_print_params_path()),
        "core_params_sha256": hashlib.sha256(repr(core).encode()).hexdigest(),
        "fiber_layer_indices": list(valid_fiber_layers),
        "exclusions": ["brim", "primeline", "stationary priming", "retraction", "cut waste", "course-visit-order", "core-fitting"],
    }


def _resolve_estimate_cache_context(
    config,
    *,
    fiber_enabled=True,
    core_params=None,
    brim_params=None,
    include_auxiliary=False,
    exact=False,
    fiber_line_width_mm: float | None = None,
    fiber_filament_diameter_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
):
    from ..ui_server import _load_core_print_params, _load_prusa_params
    from .contracts import load_conformal_lattice_spec
    from .fiber_params import resolve_conformal_fiber_process_params

    core_explicit = core_params is not None
    core = core_params if core_explicit else _load_core_print_params()
    core_sha = hashlib.sha256(repr(core).encode()).hexdigest()
    # Resolve actual saved brim configuration BEFORE computing the cache key
    # so on-disk Brim updates never return a stale cached auxiliary result.
    resolved_brim_params = brim_params
    if exact and include_auxiliary and resolved_brim_params is None:
        resolved_brim_params = _load_prusa_params()
    brim_key = (
        json.dumps(resolved_brim_params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if resolved_brim_params is not None
        else None
    )
    config_json = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    spec = load_conformal_lattice_spec(config_json.encode("utf-8"))
    resolved_fiber = resolve_conformal_fiber_process_params(
        spec,
        core_params=core,
        fiber_deposited_width_mm=fiber_line_width_mm,
        fiber_filament_diameter_mm=fiber_filament_diameter_mm,
        fiber_layer_height_mm=fiber_layer_height_mm,
        fiber_pair_clearance_mm=fiber_pair_clearance_mm,
    )
    cache_key = (
        config_json,
        bool(fiber_enabled),
        core_sha,
        bool(exact),
        bool(include_auxiliary),
        brim_key,
        float(resolved_fiber.fiber_deposited_width_mm),
        float(resolved_fiber.fiber_filament_diameter_mm),
        float(resolved_fiber.fiber_layer_height_mm),
        float(resolved_fiber.fiber_pair_clearance_mm),
    )
    return cache_key, core, core_explicit, resolved_brim_params


def get_cached_material_estimate(
    config,
    *,
    fiber_enabled=True,
    core_params=None,
    brim_params=None,
    include_auxiliary=False,
    exact=False,
    fiber_line_width_mm: float | None = None,
    fiber_filament_diameter_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
) -> dict | None:
    """Return a cached estimate immediately without triggering dynamic extrusion."""
    cache_key, _core, _core_explicit, _brim = _resolve_estimate_cache_context(
        config,
        fiber_enabled=fiber_enabled,
        core_params=core_params,
        brim_params=brim_params,
        include_auxiliary=include_auxiliary,
        exact=exact,
        fiber_line_width_mm=fiber_line_width_mm,
        fiber_filament_diameter_mm=fiber_filament_diameter_mm,
        fiber_layer_height_mm=fiber_layer_height_mm,
        fiber_pair_clearance_mm=fiber_pair_clearance_mm,
    )
    with _estimate_cache_lock:
        cached = _estimate_cache.get(cache_key)
    return copy.deepcopy(cached) if cached is not None else None


def estimate_material(
    config,
    *,
    fiber_enabled=True,
    core_params=None,
    brim_params=None,
    include_auxiliary=False,
    exact=False,
    fiber_line_width_mm: float | None = None,
    fiber_filament_diameter_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
):
    cache_key, core, core_explicit, resolved_brim_params = _resolve_estimate_cache_context(
        config,
        fiber_enabled=fiber_enabled,
        core_params=core_params,
        brim_params=brim_params,
        include_auxiliary=include_auxiliary,
        exact=exact,
        fiber_line_width_mm=fiber_line_width_mm,
        fiber_filament_diameter_mm=fiber_filament_diameter_mm,
        fiber_layer_height_mm=fiber_layer_height_mm,
        fiber_pair_clearance_mm=fiber_pair_clearance_mm,
    )
    with _estimate_cache_lock:
        cached = _estimate_cache.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)
        inflight = _estimate_inflight.get(cache_key)
        if inflight is None:
            inflight = [threading.Event(), None, None]
            _estimate_inflight[cache_key] = inflight
            is_owner = True
        else:
            is_owner = False

    if not is_owner:
        event = inflight[0]
        assert isinstance(event, threading.Event)
        event.wait()
        if inflight[2] is not None:
            raise inflight[2]  # type: ignore[misc]
        return copy.deepcopy(inflight[1])

    try:
        if exact:
            result = _compute_exact_estimate(
                config,
                fiber_enabled=fiber_enabled,
                core=core,
                core_explicit=core_explicit,
                brim_params=resolved_brim_params,
                include_auxiliary=include_auxiliary,
                fiber_line_width_mm=fiber_line_width_mm,
                fiber_filament_diameter_mm=fiber_filament_diameter_mm,
                fiber_layer_height_mm=fiber_layer_height_mm,
                fiber_pair_clearance_mm=fiber_pair_clearance_mm,
            )
        else:
            result = _compute_fast_estimate(
                config,
                fiber_enabled=fiber_enabled,
                core=core,
                core_explicit=core_explicit,
                fiber_line_width_mm=fiber_line_width_mm,
                fiber_filament_diameter_mm=fiber_filament_diameter_mm,
                fiber_layer_height_mm=fiber_layer_height_mm,
                fiber_pair_clearance_mm=fiber_pair_clearance_mm,
            )
    except BaseException as exc:
        with _estimate_cache_lock:
            inflight[2] = exc
            _estimate_inflight.pop(cache_key, None)
            event = inflight[0]
            assert isinstance(event, threading.Event)
            event.set()
        raise

    with _estimate_cache_lock:
        if len(_estimate_cache) >= _ESTIMATE_CACHE_LIMIT:
            _estimate_cache.clear()
        _estimate_cache[cache_key] = copy.deepcopy(result)
        inflight[1] = copy.deepcopy(result)
        _estimate_inflight.pop(cache_key, None)
        event = inflight[0]
        assert isinstance(event, threading.Event)
        event.set()
    return result


def _compute_exact_estimate(
    config,
    *,
    fiber_enabled,
    core,
    core_explicit,
    brim_params,
    include_auxiliary,
    fiber_line_width_mm: float | None = None,
    fiber_filament_diameter_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
):
    """Authoritative-source estimate with course ordering and Core fitting.

    Kept for calibration/comparison only. The UI fast path does not call this.
    """
    from .contracts import load_conformal_lattice_spec
    from .fiber_params import resolve_conformal_fiber_process_params
    from .material_source import prepare_material_source
    from ..ui_server import _core_print_params_path, _load_prusa_params
    from .brim import ConformalBrimSettings, apply_conformal_brim

    spec = load_conformal_lattice_spec(json.dumps(config).encode("utf-8"))
    is_planar = spec.source_provider == "planar"
    resolved_fiber = resolve_conformal_fiber_process_params(
        spec,
        core_params=core,
        fiber_deposited_width_mm=fiber_line_width_mm,
        fiber_filament_diameter_mm=fiber_filament_diameter_mm,
        fiber_layer_height_mm=fiber_layer_height_mm,
        fiber_pair_clearance_mm=fiber_pair_clearance_mm,
    )
    source_params: dict[str, list[str]] = {"conformal_fiber_enabled": [str(fiber_enabled).lower()]}
    if fiber_line_width_mm is not None:
        source_params["conformal_fiber_line_width_mm"] = [str(float(fiber_line_width_mm))]
    if fiber_filament_diameter_mm is not None:
        source_params["conformal_fiber_filament_diameter_mm"] = [str(float(fiber_filament_diameter_mm))]
    if fiber_layer_height_mm is not None:
        source_params["conformal_fiber_layer_height_mm"] = [str(float(fiber_layer_height_mm))]
    if fiber_pair_clearance_mm is not None:
        source_params["conformal_fiber_pair_clearance_mm"] = [str(float(fiber_pair_clearance_mm))]
    job, run, _, _ = prepare_material_source(spec, core, source_params)
    coast_distance_mm = max(0.0, float(getattr(core.resin, "coast_distance_mm", 0.0)))
    layer_last_coast_distance_mm = _resolve_layer_last_coast_distance_mm(core)
    result = _measure_source(
        job,
        coast_distance_mm,
        layer_last_coast_distance_mm=layer_last_coast_distance_mm,
    )
    if include_auxiliary:
        saved = _load_prusa_params() if brim_params is None else brim_params
        brim = apply_conformal_brim(job, ConformalBrimSettings(
            enabled=saved.get("prusa_brim_enabled", False) is True,
            width_mm=float(saved.get("prusa_brim_width", 5.0)),
            brim_type=str(saved.get("prusa_brim_type", "outer_only")),
            separation_mm=float(saved.get("prusa_brim_separation", 0.0)),
            one_stroke=saved.get("prusa_brim_one_stroke", False) is True,
            line_width_mm=2.0,
        ))
        with_brim = _measure_source(
            job,
            coast_distance_mm,
            layer_last_coast_distance_mm=layer_last_coast_distance_mm,
        )
        brim_volume = with_brim["R"]["volume_mm3"] - result["R"]["volume_mm3"]
        primeline_volume = (core.primeline_length_mm * core.resin.e_per_mm() * RESIN_FILAMENT_AREA_MM2
                           if core.primeline_enabled else 0.0)
        result["auxiliary"] = dict(brim_volume_mm3=brim_volume,
                                   primeline_volume_mm3=primeline_volume, brim=brim)
        result["total_deposition_resin_volume_mm3"] = with_brim["R"]["volume_mm3"] + primeline_volume
    result.update(
        basis="authoritative_source_paths_before_core_fitting",
        core_params_source="explicit" if core_explicit else str(_core_print_params_path()),
        core_params_sha256=hashlib.sha256(repr(core).encode()).hexdigest(),
        design_kind="planar" if is_planar else "conformal",
        design_label="平面件" if is_planar else "曲面件",
        resin_e_per_mm=core.resin.e_per_mm(),
        fiber_e_per_mm=core.fiber.e_per_mm(),
        fiber_line_width_mm=float(resolved_fiber.fiber_deposited_width_mm),
        fiber_filament_diameter_mm=float(resolved_fiber.fiber_filament_diameter_mm),
        fiber_layer_height_mm=float(resolved_fiber.fiber_layer_height_mm),
        fiber_pair_clearance_mm=float(resolved_fiber.fiber_pair_clearance_mm),
        resolved_fiber_process_params=resolved_fiber.to_report_dict(),
        resin_coast_distance_mm=coast_distance_mm,
        resin_layer_last_coast_distance_mm=layer_last_coast_distance_mm,
        coasting_audit={
            "coast_distance_mm": coast_distance_mm,
            "layer_last_coast_distance_mm": layer_last_coast_distance_mm,
            "removed_feed_mm": result["R"]["coasting_removed_feed_mm"],
            "removed_volume_mm3": result["R"]["coasting_removed_feed_mm"] * RESIN_FILAMENT_AREA_MM2,
            "prime_length_mm": float(getattr(core.resin, "prime_length_mm", 0.0)),
            "retract_length_mm": float(getattr(core.resin, "retract_length_mm", 0.0)),
            "layer_start_prime_mm": getattr(core.resin, "layer_start_prime_mm", None),
            "layer_end_retract_mm": getattr(core.resin, "layer_end_retract_mm", None),
            "layer_last_paths": result["R"].get("layer_last_paths", []),
            "includes_min_travel_order": True,
        },
        filament_diameter_mm=1.75,
        physical_stack_plan=run.layer_embedding.report.get("physical_stack_plan", {}),
        exclusions=["brim", "primeline", "stationary priming", "retraction", "cut waste"],
    )
    return result


def _measure_source(job, coast_distance_mm=0.0, *, layer_last_coast_distance_mm=None):
    coast = float(coast_distance_mm)
    if not math.isfinite(coast) or coast < 0:
        raise ValueError("coast distance must be finite and nonnegative")
    if layer_last_coast_distance_mm is None:
        last_coast = coast
    else:
        last_coast = float(layer_last_coast_distance_mm)
        if not math.isfinite(last_coast) or last_coast < 0:
            raise ValueError("layer_last_coast_distance_mm must be finite and nonnegative")
    resin_roles_map = (job.meta.get("path_roles") or {}).get("R", {}) if isinstance(job.meta, dict) else {}
    totals = {}
    for material in ("R", "F"):
        length = feed = removed = 0.0
        count = 0
        layers = set()
        layer_last_paths: list[dict[str, object]] = []
        for group in job.material_paths:
            if group.material != material:
                continue
            if group.extrusion is None or len(group.extrusion) != len(group.paths):
                raise ValueError("material accounting requires authoritative E profiles")
            roles = resin_roles_map.get(str(group.layer_index)) if material == "R" else None
            valid_indices = [
                idx for idx, profile in enumerate(group.extrusion)
                if len(np.asarray(profile, dtype=float)) >= 2
            ]
            last_non_brim_idx = None
            if material == "R" and valid_indices:
                for idx in reversed(valid_indices):
                    role_name = roles[idx] if isinstance(roles, list) and idx < len(roles) else ""
                    if role_name != "brim":
                        last_non_brim_idx = idx
                        break
            for idx, (path, profile) in enumerate(zip(group.paths, group.extrusion)):
                xyz = np.asarray(path, dtype=float)[:, :3]
                e = np.asarray(profile, dtype=float)
                if len(xyz) != len(e) or not np.isfinite(xyz).all() or not np.isfinite(e).all():
                    raise ValueError("invalid source path/E profile")
                if len(e) < 2:
                    continue
                if np.any(np.diff(e) < -1e-7):
                    raise ValueError("source deposition E must be monotonic")
                distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
                path_length = float(distance[-1])
                length += path_length
                feed += float(e[-1] - e[0])
                if material == "R":
                    role_name = roles[idx] if isinstance(roles, list) and idx < len(roles) else ""
                    if role_name != "brim":
                        active_coast = last_coast if idx == last_non_brim_idx else coast
                        removed_i = 0.0
                        if active_coast > 0 and path_length > 2 * active_coast:
                            removed_i = float(e[-1] - np.interp(path_length - active_coast, distance, e))
                            removed += removed_i
                        if idx == last_non_brim_idx:
                            layer_last_paths.append(
                                {
                                    "layer_index": int(group.layer_index),
                                    "path_idx": int(idx),
                                    "role": str(role_name),
                                    "start_xy": [float(xyz[0, 0]), float(xyz[0, 1])],
                                    "end_xy": [float(xyz[-1, 0]), float(xyz[-1, 1])],
                                    "length_mm": path_length,
                                    "coast_distance_mm": float(active_coast),
                                    "tail_e_removed_mm": removed_i,
                                }
                            )
                count += 1
                layers.add(group.layer_index)
        eff_feed = feed - removed
        totals[material] = dict(
            path_length_mm=length,
            feed_mm=feed,
            source_feed_mm=feed,
            effective_print_feed_mm=eff_feed,
            source_coasting_feed_mm=eff_feed,
            coasting_removed_feed_mm=removed,
            path_count=count,
            layer_count=len(layers),
            **({"layer_last_paths": layer_last_paths} if material == "R" else {}),
        )
    totals["R"]["volume_mm3"] = totals["R"]["feed_mm"] * RESIN_FILAMENT_AREA_MM2
    totals["R"]["effective_print_volume_mm3"] = totals["R"]["effective_print_feed_mm"] * RESIN_FILAMENT_AREA_MM2
    totals["R"]["source_coasting_volume_mm3"] = totals["R"]["source_coasting_feed_mm"] * RESIN_FILAMENT_AREA_MM2
    return totals
