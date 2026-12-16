"""Unified dynamic resin extrusion model for planar and conformal honeycombs.

Computes spatially varying cumulative resin ``E`` profiles along every resin
path in the part coordinate frame (before build-plate XY translation) using:

1. Exact local layer spacing ``dz_k(x, y) = (base_z[k] - base_z[k-1])
   + (alpha[k] - alpha[k-1]) * (H(x, y) - z_ref)`` for upper layers ``k >= 1``
   (and nominal ``h_nom`` on flat first layer ``k = 0``).
2. Six-axis surface-normal layer thickness ``h_eff = dz_k * n_z`` (or optional
   XY-projected vertical volume ``dz_k * (ds_xy / ds_3d)``).
3. Per-segment deduction of the underlying continuous-fiber cross-section on
   layer ``k - 1`` wherever fiber was actually deposited beneath that segment:
   ``A_net = W_R * h_eff - min(W_R, W_R_prev, W_F) * h_F * eta_F``.
4. Hard rejection if any depositing segment has ``A_net <= 0`` (geometric
   interference), and bounded safety clamping on ``A_net / (W_R * h_nom)``
   with full diagnostics recorded in ``ExternalSourceJob.meta``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from ..external_npz import ExternalSourceJob
from .surface_field import HeightField

DEFAULT_FIBER_LINE_WIDTH_MM = 2.0
DEFAULT_FIBER_OCCUPANCY_FACTOR = 1.0
DEFAULT_MIN_EXTRUSION_RATIO = 0.25
DEFAULT_MAX_EXTRUSION_RATIO = 1.80
_LENGTH_EPSILON_MM = 1e-12


@dataclass(frozen=True, slots=True)
class DynamicResinExtrusionConfig:
    """Authoritative parameters for dynamic planar/conformal resin extrusion."""

    nominal_resin_layer_height_mm: float
    nominal_resin_line_width_mm: float
    nominal_resin_e_per_mm: float
    previous_resin_line_width_mm: float | None = None
    fiber_enabled: bool = False
    fiber_layer_indices: tuple[int, ...] = ()
    fiber_line_width_mm: float = DEFAULT_FIBER_LINE_WIDTH_MM
    fiber_layer_height_mm: float = 0.1
    fiber_occupancy_factor: float = DEFAULT_FIBER_OCCUPANCY_FACTOR
    print_outer_contour_fiber: bool = False
    use_surface_normal_thickness: bool = True
    min_extrusion_ratio: float = DEFAULT_MIN_EXTRUSION_RATIO
    max_extrusion_ratio: float = DEFAULT_MAX_EXTRUSION_RATIO
    strict_bounds: bool = False
    spatial_fiber_tolerance_mm: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            "nominal_resin_layer_height_mm",
            "nominal_resin_line_width_mm",
            "nominal_resin_e_per_mm",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.previous_resin_line_width_mm is not None:
            prev_w = float(self.previous_resin_line_width_mm)
            if not math.isfinite(prev_w) or prev_w <= 0.0:
                raise ValueError("previous_resin_line_width_mm must be positive and finite")
        if self.fiber_enabled:
            for name in ("fiber_line_width_mm", "fiber_layer_height_mm"):
                value = float(getattr(self, name))
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{name} must be positive and finite when fiber is enabled")
            eta = float(self.fiber_occupancy_factor)
            if not math.isfinite(eta) or eta < 0.0:
                raise ValueError("fiber_occupancy_factor must be finite and >= 0")
        min_r = float(self.min_extrusion_ratio)
        max_r = float(self.max_extrusion_ratio)
        if not math.isfinite(min_r) or not math.isfinite(max_r) or min_r <= 0.0 or min_r > max_r:
            raise ValueError("extrusion ratio bounds must satisfy 0 < min_extrusion_ratio <= max_extrusion_ratio")

    @property
    def resolved_previous_resin_line_width_mm(self) -> float:
        if self.previous_resin_line_width_mm is None:
            return float(self.nominal_resin_line_width_mm)
        return float(self.previous_resin_line_width_mm)

    @property
    def fiber_overlap_width_mm(self) -> float:
        return min(
            float(self.nominal_resin_line_width_mm),
            self.resolved_previous_resin_line_width_mm,
            float(self.fiber_line_width_mm),
        )

    @property
    def fiber_area_deduction_mm2(self) -> float:
        if not self.fiber_enabled:
            return 0.0
        return self.fiber_overlap_width_mm * float(self.fiber_layer_height_mm) * float(self.fiber_occupancy_factor)


def evaluate_segment_fiber_coverage_mask(
    points_xy: np.ndarray,
    prev_fiber_paths_xy: Sequence[np.ndarray],
    *,
    tolerance_mm: float = 0.25,
) -> np.ndarray:
    """Return a boolean mask of segments whose midpoint lies on an underlying fiber path.

    Useful when only a spatial subset of a layer receives continuous fiber
    reinforcement (e.g. local reinforcement zones).
    """

    xy = np.asarray(points_xy, dtype=np.float64)
    seg_count = max(0, len(xy) - 1)
    if seg_count == 0 or not prev_fiber_paths_xy:
        return np.zeros(seg_count, dtype=bool)
    mids = 0.5 * (xy[:-1] + xy[1:])
    starts_list: list[np.ndarray] = []
    ends_list: list[np.ndarray] = []
    for path in prev_fiber_paths_xy:
        arr = np.asarray(path, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2:
            starts_list.append(arr[:-1, :2])
            ends_list.append(arr[1:, :2])
    if not starts_list:
        return np.zeros(seg_count, dtype=bool)
    seg_a = np.vstack(starts_list)
    seg_b = np.vstack(ends_list)
    ab = seg_b - seg_a
    ab_len2 = np.sum(ab * ab, axis=1)
    tol2 = float(tolerance_mm) ** 2
    covered = np.zeros(seg_count, dtype=bool)
    # Chunk midpoint checks to keep peak memory small on dense curved meshes.
    chunk_size = 512
    for offset in range(0, seg_count, chunk_size):
        chunk = mids[offset : offset + chunk_size]
        ap = chunk[:, None, :] - seg_a[None, :, :]
        denom = np.where(ab_len2 > 1e-18, ab_len2, 1.0)
        t = np.sum(ap * ab[None, :, :], axis=2) / denom[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = chunk[:, None, :] - proj
        dist2 = np.sum(diff * diff, axis=2)
        covered[offset : offset + len(chunk)] = np.any(dist2 <= tol2, axis=1)
    return covered


def compute_dynamic_resin_profile(
    points_xyz: np.ndarray,
    *,
    layer_index: int,
    role: str,
    surface: HeightField,
    alpha_by_layer: np.ndarray,
    base_z_by_layer_mm: np.ndarray,
    config: DynamicResinExtrusionConfig,
    existing_profile: np.ndarray | None = None,
    prev_fiber_paths_xy: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Compute a monotone cumulative resin ``E`` profile for one path."""

    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("resin path must be an Nx3+ coordinate array")
    n_points = len(pts)
    if n_points == 0:
        return np.zeros(0, dtype=np.float64), _empty_path_stats()
    if n_points == 1:
        start_e = 0.0 if existing_profile is None else float(existing_profile[0])
        return np.asarray([start_e], dtype=np.float64), _empty_path_stats()

    seg_count = n_points - 1
    dxyz = np.diff(pts[:, :3], axis=0)
    ds_3d = np.linalg.norm(dxyz, axis=1)
    ds_xy = np.linalg.norm(dxyz[:, :2], axis=1)

    if existing_profile is not None:
        orig = np.asarray(existing_profile, dtype=np.float64)
        if orig.shape != (n_points,):
            raise ValueError("existing resin E profile length must match path point count")
        orig_de = np.diff(orig)
        start_e = float(orig[0])
        depositing = (orig_de > 0.0) & (ds_3d > _LENGTH_EPSILON_MM)
    else:
        orig_de = None
        start_e = 0.0
        depositing = ds_3d > _LENGTH_EPSILON_MM

    h_nom = float(config.nominal_resin_layer_height_mm)
    w_r = float(config.nominal_resin_line_width_mm)
    nominal_area = w_r * h_nom
    e_nom = float(config.nominal_resin_e_per_mm)
    kappa_r = e_nom / nominal_area

    mid_xy = 0.5 * (pts[:-1, :2] + pts[1:, :2])
    if layer_index == 0:
        dz_local = np.full(seg_count, h_nom, dtype=np.float64)
        a_k = float(alpha_by_layer[0])
        if abs(a_k) <= 1e-12:
            n_z = np.ones(seg_count, dtype=np.float64)
        else:
            dz_dx, dz_dy = surface.gradient(mid_xy[:, 0], mid_xy[:, 1])
            gx = a_k * np.asarray(dz_dx, dtype=np.float64)
            gy = a_k * np.asarray(dz_dy, dtype=np.float64)
            n_z = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)
    else:
        dh_base = float(base_z_by_layer_mm[layer_index] - base_z_by_layer_mm[layer_index - 1])
        d_alpha = float(alpha_by_layer[layer_index] - alpha_by_layer[layer_index - 1])
        if abs(d_alpha) <= 1e-12:
            dz_local = np.full(seg_count, dh_base, dtype=np.float64)
        else:
            h_surf = np.asarray(surface.height(mid_xy[:, 0], mid_xy[:, 1]), dtype=np.float64) - float(
                surface.z_reference_mm
            )
            dz_local = dh_base + d_alpha * h_surf
        a_k = float(alpha_by_layer[layer_index])
        if abs(a_k) <= 1e-12:
            n_z = np.ones(seg_count, dtype=np.float64)
        else:
            dz_dx, dz_dy = surface.gradient(mid_xy[:, 0], mid_xy[:, 1])
            gx = a_k * np.asarray(dz_dx, dtype=np.float64)
            gy = a_k * np.asarray(dz_dy, dtype=np.float64)
            n_z = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)

    if config.use_surface_normal_thickness:
        h_eff = dz_local * n_z
    else:
        cos_t = np.where(ds_3d > _LENGTH_EPSILON_MM, ds_xy / ds_3d, 1.0)
        h_eff = dz_local * cos_t

    has_fiber_mask = _resolve_segment_fiber_mask(
        pts[:, :2],
        layer_index=layer_index,
        role=role,
        config=config,
        prev_fiber_paths_xy=prev_fiber_paths_xy,
    )

    fiber_deduction = config.fiber_area_deduction_mm2
    raw_area = w_r * h_eff - np.where(has_fiber_mask, fiber_deduction, 0.0)

    # Reject any non-positive net cross-section on active depositing segments.
    invalid = depositing & (raw_area <= 0.0)
    if np.any(invalid):
        bad_idx = int(np.flatnonzero(invalid)[0])
        bad_x, bad_y = float(mid_xy[bad_idx, 0]), float(mid_xy[bad_idx, 1])
        raise ValueError(
            f"第 {layer_index} 层（物理第 {layer_index + 1} 层，角色={role}）在 "
            f"({bad_x:.2f}, {bad_y:.2f}) mm 处局部净树脂截面积 <= 0 "
            f"(Δz={float(dz_local[bad_idx]):.4f} mm, h_eff={float(h_eff[bad_idx]):.4f} mm, "
            f"下方纤维扣减={fiber_deduction if has_fiber_mask[bad_idx] else 0.0:.4f} mm^2)。"
            "请改用线性渐变(transition=linear)、增大起始过渡步数、减小曲面幅值或增大零件总高。"
        )

    raw_ratio = raw_area / nominal_area
    min_r = float(config.min_extrusion_ratio)
    max_r = float(config.max_extrusion_ratio)
    out_of_bounds = depositing & ((raw_ratio < min_r - 1e-12) | (raw_ratio > max_r + 1e-12))
    if config.strict_bounds and np.any(out_of_bounds):
        bad_idx = int(np.flatnonzero(out_of_bounds)[0])
        raise ValueError(
            f"第 {layer_index} 层（角色={role}）局部树脂挤出比 {float(raw_ratio[bad_idx]):.4f} "
            f"超出安全区间 [{min_r:.3f}, {max_r:.3f}]"
        )
    clamped_ratio = np.clip(raw_ratio, min_r, max_r)
    clamped_area = clamped_ratio * nominal_area

    new_de = np.zeros(seg_count, dtype=np.float64)
    if orig_de is not None:
        # Preserve explicit non-positive segments (e.g. zero-E connectors / retractions).
        non_dep = ~depositing
        new_de[non_dep] = np.where(orig_de[non_dep] <= 0.0, orig_de[non_dep], 0.0)
    new_de[depositing] = kappa_r * clamped_area[depositing] * ds_3d[depositing]

    profile = np.empty(n_points, dtype=np.float64)
    profile[0] = start_e
    profile[1:] = start_e + np.cumsum(new_de)

    dep_h_eff = h_eff[depositing]
    dep_dz = dz_local[depositing]
    dep_raw_ratio = raw_ratio[depositing]
    dep_clamped_ratio = clamped_ratio[depositing]
    dep_with_fiber = depositing & has_fiber_mask
    dep_without_fiber = depositing & (~has_fiber_mask)
    stats = {
        "depositing_segments": int(np.sum(depositing)),
        "with_fiber_segments": int(np.sum(dep_with_fiber)),
        "without_fiber_segments": int(np.sum(dep_without_fiber)),
        "clamped_segments": int(np.sum(out_of_bounds)),
        "length_with_fiber_mm": float(np.sum(ds_3d[dep_with_fiber])),
        "length_without_fiber_mm": float(np.sum(ds_3d[dep_without_fiber])),
        "e_with_fiber_mm": float(np.sum(new_de[dep_with_fiber])),
        "e_without_fiber_mm": float(np.sum(new_de[dep_without_fiber])),
        "min_dz_mm": float(np.min(dep_dz)) if len(dep_dz) else None,
        "max_dz_mm": float(np.max(dep_dz)) if len(dep_dz) else None,
        "min_h_eff_mm": float(np.min(dep_h_eff)) if len(dep_h_eff) else None,
        "max_h_eff_mm": float(np.max(dep_h_eff)) if len(dep_h_eff) else None,
        "min_raw_ratio": float(np.min(dep_raw_ratio)) if len(dep_raw_ratio) else None,
        "max_raw_ratio": float(np.max(dep_raw_ratio)) if len(dep_raw_ratio) else None,
        "min_applied_ratio": float(np.min(dep_clamped_ratio)) if len(dep_clamped_ratio) else None,
        "max_applied_ratio": float(np.max(dep_clamped_ratio)) if len(dep_clamped_ratio) else None,
        "min_net_height_mm": float(np.min(raw_area[depositing] / w_r)) if len(dep_dz) else None,
        "max_net_height_mm": float(np.max(raw_area[depositing] / w_r)) if len(dep_dz) else None,
    }
    return profile, stats


def apply_dynamic_resin_extrusion_to_job(
    source_job: ExternalSourceJob,
    *,
    surface: HeightField,
    alpha_by_layer: Sequence[float] | np.ndarray,
    base_z_by_layer_mm: Sequence[float] | np.ndarray,
    config: DynamicResinExtrusionConfig,
    fiber_paths_by_layer: Mapping[int, Sequence[np.ndarray]] | None = None,
) -> dict[str, object]:
    """Recompute all resin ``E`` profiles on ``source_job`` in-place and return audit report."""

    alphas = np.asarray(alpha_by_layer, dtype=np.float64)
    base_zs = np.asarray(base_z_by_layer_mm, dtype=np.float64)
    if alphas.ndim != 1 or alphas.shape != base_zs.shape or len(alphas) == 0:
        raise ValueError("dynamic resin extrusion requires matching non-empty alpha and base_z layer arrays")

    resin_roles_map = source_job.meta.get("path_roles", {}).get("R", {})
    if not isinstance(resin_roles_map, Mapping):
        resin_roles_map = {}

    agg_dep_segs = 0
    agg_wf_segs = 0
    agg_wof_segs = 0
    agg_clamped = 0
    agg_len_wf = 0.0
    agg_len_wof = 0.0
    agg_e_wf = 0.0
    agg_e_wof = 0.0
    min_dz: float | None = None
    max_dz: float | None = None
    min_h_eff: float | None = None
    max_h_eff: float | None = None
    min_raw_ratio: float | None = None
    max_raw_ratio: float | None = None
    min_applied_ratio: float | None = None
    max_applied_ratio: float | None = None
    min_net_h: float | None = None
    max_net_h: float | None = None
    affected_fiber_layers: set[int] = set()

    for group in source_job.material_paths:
        if group.material != "R":
            continue
        layer_idx = int(group.layer_index)
        if layer_idx < 0 or layer_idx >= len(alphas):
            raise ValueError(f"resin layer_index {layer_idx} exceeds layer embedding length {len(alphas)}")
        roles = resin_roles_map.get(str(layer_idx))
        if not isinstance(roles, list) or len(roles) != len(group.paths):
            roles = ["conformal_resin"] * len(group.paths)
        existing_list = (
            group.extrusion
            if group.extrusion is not None and len(group.extrusion) == len(group.paths)
            else [None] * len(group.paths)
        )
        prev_fibers = None
        if fiber_paths_by_layer is not None and layer_idx > 0:
            prev_fibers = fiber_paths_by_layer.get(layer_idx - 1)

        new_profiles: list[np.ndarray] = []
        for path, role, existing in zip(group.paths, roles, existing_list):
            profile, stats = compute_dynamic_resin_profile(
                path,
                layer_index=layer_idx,
                role=str(role),
                surface=surface,
                alpha_by_layer=alphas,
                base_z_by_layer_mm=base_zs,
                config=config,
                existing_profile=existing,
                prev_fiber_paths_xy=prev_fibers,
            )
            new_profiles.append(profile)
            agg_dep_segs += int(stats["depositing_segments"])
            agg_wf_segs += int(stats["with_fiber_segments"])
            agg_wof_segs += int(stats["without_fiber_segments"])
            agg_clamped += int(stats["clamped_segments"])
            agg_len_wf += float(stats["length_with_fiber_mm"])
            agg_len_wof += float(stats["length_without_fiber_mm"])
            agg_e_wf += float(stats["e_with_fiber_mm"])
            agg_e_wof += float(stats["e_without_fiber_mm"])
            if int(stats["with_fiber_segments"]) > 0:
                affected_fiber_layers.add(layer_idx)
            min_dz = _opt_min(min_dz, stats["min_dz_mm"])
            max_dz = _opt_max(max_dz, stats["max_dz_mm"])
            min_h_eff = _opt_min(min_h_eff, stats["min_h_eff_mm"])
            max_h_eff = _opt_max(max_h_eff, stats["max_h_eff_mm"])
            min_raw_ratio = _opt_min(min_raw_ratio, stats["min_raw_ratio"])
            max_raw_ratio = _opt_max(max_raw_ratio, stats["max_raw_ratio"])
            min_applied_ratio = _opt_min(min_applied_ratio, stats["min_applied_ratio"])
            max_applied_ratio = _opt_max(max_applied_ratio, stats["max_applied_ratio"])
            min_net_h = _opt_min(min_net_h, stats["min_net_height_mm"])
            max_net_h = _opt_max(max_net_h, stats["max_net_height_mm"])
        group.extrusion = new_profiles

    total_len = agg_len_wf + agg_len_wof
    total_e = agg_e_wf + agg_e_wof
    report: dict[str, object] = {
        "enabled": True,
        "format": "conformal_dynamic_resin_fiber_aware_v2",
        "thickness_mode": "surface_normal_h_eff" if config.use_surface_normal_thickness else "xy_projected_vertical",
        "formula": (
            "A_net = W_R * h_eff - I_fiber * min(W_R, W_R_prev, W_F) * h_F * eta_F; "
            "dE_R = (e_nom / (W_R * h_nom)) * clip(A_net / (W_R * h_nom), min_r, max_r) * (W_R * h_nom) * ds_3d"
        ),
        "nominal_resin_layer_height_mm": float(config.nominal_resin_layer_height_mm),
        "nominal_resin_line_width_mm": float(config.nominal_resin_line_width_mm),
        "previous_resin_line_width_mm": config.resolved_previous_resin_line_width_mm,
        "nominal_resin_e_per_mm": float(config.nominal_resin_e_per_mm),
        "fiber_enabled": bool(config.fiber_enabled),
        "fiber_line_width_mm": float(config.fiber_line_width_mm) if config.fiber_enabled else 0.0,
        "fiber_layer_height_mm": float(config.fiber_layer_height_mm) if config.fiber_enabled else 0.0,
        "fiber_occupancy_factor": float(config.fiber_occupancy_factor) if config.fiber_enabled else 0.0,
        "fiber_area_deduction_mm2": config.fiber_area_deduction_mm2,
        "print_outer_contour_fiber": bool(config.print_outer_contour_fiber),
        "affected_resin_layer_indices_above_fiber": sorted(affected_fiber_layers),
        "min_extrusion_ratio_bound": float(config.min_extrusion_ratio),
        "max_extrusion_ratio_bound": float(config.max_extrusion_ratio),
        "depositing_segment_count": agg_dep_segs,
        "with_fiber_segment_count": agg_wf_segs,
        "without_fiber_segment_count": agg_wof_segs,
        "clamped_segment_count": agg_clamped,
        "total_resin_length_mm": total_len,
        "total_resin_e_mm": total_e,
        "mean_resin_e_per_mm": (total_e / total_len) if total_len > 0.0 else 0.0,
        "with_fiber_length_mm": agg_len_wf,
        "with_fiber_e_mm": agg_e_wf,
        "mean_with_fiber_e_per_mm": (agg_e_wf / agg_len_wf) if agg_len_wf > 0.0 else 0.0,
        "without_fiber_length_mm": agg_len_wof,
        "without_fiber_e_mm": agg_e_wof,
        "mean_without_fiber_e_per_mm": (agg_e_wof / agg_len_wof) if agg_len_wof > 0.0 else 0.0,
        "min_local_dz_mm": min_dz,
        "max_local_dz_mm": max_dz,
        "min_local_h_eff_mm": min_h_eff,
        "max_local_h_eff_mm": max_h_eff,
        "min_net_resin_height_mm": min_net_h,
        "max_net_resin_height_mm": max_net_h,
        "min_raw_extrusion_ratio": min_raw_ratio,
        "max_raw_extrusion_ratio": max_raw_ratio,
        "min_applied_extrusion_ratio": min_applied_ratio,
        "max_applied_extrusion_ratio": max_applied_ratio,
    }
    source_job.meta["extrusion_compensation"] = {
        **report,
        "scope": "per-segment dynamic local layer thickness and per-segment underlying fiber cross-section deduction",
        "requires_xy_preservation": False,
        "replaces_legacy_arc_length_ratio": True,
    }
    return report


def _resolve_segment_fiber_mask(
    points_xy: np.ndarray,
    *,
    layer_index: int,
    role: str,
    config: DynamicResinExtrusionConfig,
    prev_fiber_paths_xy: Sequence[np.ndarray] | None,
) -> np.ndarray:
    seg_count = max(0, len(points_xy) - 1)
    if (
        seg_count == 0
        or not config.fiber_enabled
        or layer_index <= 0
        or (layer_index - 1) not in set(config.fiber_layer_indices)
    ):
        return np.zeros(seg_count, dtype=bool)
    if prev_fiber_paths_xy is not None:
        return evaluate_segment_fiber_coverage_mask(
            points_xy,
            prev_fiber_paths_xy,
            tolerance_mm=float(config.spatial_fiber_tolerance_mm),
        )
    if role == "conformal_continuous_course_fragment":
        return np.ones(seg_count, dtype=bool)
    if role == "conformal_outer_boundary":
        return np.full(seg_count, bool(config.print_outer_contour_fiber), dtype=bool)
    return np.zeros(seg_count, dtype=bool)


def _empty_path_stats() -> dict[str, object]:
    return {
        "depositing_segments": 0,
        "with_fiber_segments": 0,
        "without_fiber_segments": 0,
        "clamped_segments": 0,
        "length_with_fiber_mm": 0.0,
        "length_without_fiber_mm": 0.0,
        "e_with_fiber_mm": 0.0,
        "e_without_fiber_mm": 0.0,
        "min_dz_mm": None,
        "max_dz_mm": None,
        "min_h_eff_mm": None,
        "max_h_eff_mm": None,
        "min_raw_ratio": None,
        "max_raw_ratio": None,
        "min_applied_ratio": None,
        "max_applied_ratio": None,
        "min_net_height_mm": None,
        "max_net_height_mm": None,
    }


def _opt_min(current: float | None, candidate: object) -> float | None:
    if candidate is None:
        return current
    value = float(candidate)
    return value if current is None else min(current, value)


def _opt_max(current: float | None, candidate: object) -> float | None:
    if candidate is None:
        return current
    value = float(candidate)
    return value if current is None else max(current, value)
