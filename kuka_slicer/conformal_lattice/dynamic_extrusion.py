"""Unified 3-D volume-conserving dynamic resin extrusion for planar & conformal honeycombs.

Computes spatially varying cumulative resin ``E`` profiles along every resin
path in the part coordinate frame (before build-plate XY translation) using:

1. Exact non-parallel local surface-normal layer thickness ``h_perp`` solved by
   intersecting the layer-``k`` surface-normal ray with layer ``k - 1`` (2-step
   Newton refinement from the first-order wedge thickness, exact on flat and
   double-sine morphed layers).
2. True 3-D tangent-plane adjacent-bead partitioning across all part resin paths
   on the same layer, so double-wall overlap, outer-frame overlap, and Plan 3B
   odd-even staggered seams divide every shared overlap cleanly along its exact
   physical seam without double-extruding resin.
3. Realistic stadium (rounded-edge) bead cross-section modulated by the surface
   second-fundamental-form curvature shell factor ``C_curv`` (using
   ``surface.second_derivatives``), reducing crest over-extrusion and
   compensating trough under-extrusion.
4. Per-segment 3-D volume deduction of the actual underlying continuous-fiber
   prepreg laid on layer ``k - 1``:
   - Solid prepreg cross-section ``A_F_solid = pi * (d_F / 2)^2 * s_F * eta_F``
     (default ``d_F = 0.6 mm`` prepreg filament diameter, flattened width
     ``W_F = 1.5 mm``, ``eta_F = 1.0``).
   - Continuous lateral overlap intersection between each resin bead's owned
     interval ``[u_min, u_max]`` and every distinct underlying fiber path
     (deduplicated per fiber path so corners never double-count), guaranteeing
     exact total fiber-volume conservation across 3B staggered wide/narrow
     tracks and outer-frame junctions.
   - True layer-``(k - 1)`` normal-offset fiber 3-D arc length ``ds_{F,k-1}``.
5. Hard rejection if any depositing segment has non-positive net resin volume
   (geometric interference), and bounded safety clamping with full diagnostics
   recorded in ``ExternalSourceJob.meta``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from ..external_npz import ExternalSourceJob
from .surface_field import HeightField

DEFAULT_FIBER_FILAMENT_DIAMETER_MM = 0.6
DEFAULT_FIBER_LINE_WIDTH_MM = 1.5
DEFAULT_FIBER_OCCUPANCY_FACTOR = 1.0
DEFAULT_MIN_EXTRUSION_RATIO = 0.05
DEFAULT_MAX_EXTRUSION_RATIO = 1.80
_LENGTH_EPSILON_MM = 1e-12
_STADIUM_CORNER_DEFICIT = 1.0 - 0.25 * math.pi  # ≈ 0.2146018366
_RESIN_PARALLEL_COS = math.cos(math.radians(15.0))
_FIBER_PARALLEL_COS = math.cos(math.radians(20.0))
_MAX_INTEGRATION_STEP_MM = 1.0


@dataclass(frozen=True, slots=True)
class DynamicResinExtrusionConfig:
    """Authoritative parameters for 3-D volume-conserving resin extrusion."""

    nominal_resin_layer_height_mm: float
    nominal_resin_line_width_mm: float
    nominal_resin_e_per_mm: float
    previous_resin_line_width_mm: float | None = None
    fiber_enabled: bool = False
    fiber_layer_indices: tuple[int, ...] = ()
    fiber_line_width_mm: float = DEFAULT_FIBER_LINE_WIDTH_MM
    fiber_layer_height_mm: float = 0.1
    fiber_filament_diameter_mm: float | None = DEFAULT_FIBER_FILAMENT_DIAMETER_MM
    fiber_extrusion_scale: float = 1.0
    fiber_occupancy_factor: float = DEFAULT_FIBER_OCCUPANCY_FACTOR
    use_surface_normal_thickness: bool = True
    use_stadium_cross_section: bool = True
    use_curvature_volume_correction: bool = True
    deduct_adjacent_resin_overlap: bool = True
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
            for name in ("fiber_line_width_mm", "fiber_layer_height_mm", "fiber_extrusion_scale"):
                value = float(getattr(self, name))
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{name} must be positive and finite when fiber is enabled")
            if self.fiber_filament_diameter_mm is not None:
                diam = float(self.fiber_filament_diameter_mm)
                if not math.isfinite(diam) or diam <= 0.0:
                    raise ValueError("fiber_filament_diameter_mm must be positive and finite when set")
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
    def fiber_solid_area_mm2(self) -> float:
        """True solid cross-sectional volume per mm of deposited fiber path."""

        if not self.fiber_enabled:
            return 0.0
        if self.fiber_filament_diameter_mm is not None:
            radius = 0.5 * float(self.fiber_filament_diameter_mm)
            return (
                math.pi
                * radius
                * radius
                * float(self.fiber_extrusion_scale)
                * float(self.fiber_occupancy_factor)
            )
        return (
            self.fiber_overlap_width_mm
            * float(self.fiber_layer_height_mm)
            * float(self.fiber_occupancy_factor)
        )

    @property
    def fiber_area_deduction_mm2(self) -> float:
        """Alias for the full single-track fiber area deduction (mm^2)."""

        return self.fiber_solid_area_mm2


@dataclass(frozen=True, slots=True)
class _SegmentTable:
    """Flattened 3-D segment table for fast vectorized neighbor/fiber queries."""

    seg_a: np.ndarray  # (M, 3)
    seg_b: np.ndarray  # (M, 3)
    seg_ab: np.ndarray  # (M, 3)
    seg_len2: np.ndarray  # (M,)
    seg_unit: np.ndarray  # (M, 3)
    seg_width: np.ndarray  # (M,)
    seg_path_id: np.ndarray  # (M,) int64
    bbox_min_xy: np.ndarray  # (M, 2)
    bbox_max_xy: np.ndarray  # (M, 2)


def _build_segment_table(
    paths: Sequence[np.ndarray],
    widths_per_path: Sequence[np.ndarray | float] | None = None,
    *,
    default_width_mm: float = 2.0,
) -> _SegmentTable | None:
    a_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    pid_list: list[np.ndarray] = []
    for path_id, raw in enumerate(paths):
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 2:
            continue
        if arr.shape[1] == 2:
            pts = np.column_stack((arr, np.zeros(len(arr), dtype=np.float64)))
        else:
            pts = arr[:, :3]
        seg_a = pts[:-1]
        seg_b = pts[1:]
        ab = seg_b - seg_a
        len2 = np.sum(ab * ab, axis=1)
        valid = len2 > (_LENGTH_EPSILON_MM * _LENGTH_EPSILON_MM)
        if not np.any(valid):
            continue
        seg_a = seg_a[valid]
        seg_b = seg_b[valid]
        n_seg = len(seg_a)
        if widths_per_path is None:
            seg_w = np.full(n_seg, float(default_width_mm), dtype=np.float64)
        else:
            raw_w = widths_per_path[path_id]
            if isinstance(raw_w, (int, float)):
                seg_w = np.full(n_seg, float(raw_w), dtype=np.float64)
            else:
                w_arr = np.asarray(raw_w, dtype=np.float64)
                seg_w = w_arr[valid] if len(w_arr) == len(valid) else np.full(n_seg, float(default_width_mm), dtype=np.float64)
        a_list.append(seg_a)
        b_list.append(seg_b)
        w_list.append(seg_w)
        pid_list.append(np.full(n_seg, path_id, dtype=np.int64))
    if not a_list:
        return None
    seg_a_all = np.vstack(a_list)
    seg_b_all = np.vstack(b_list)
    seg_ab_all = seg_b_all - seg_a_all
    seg_len2_all = np.sum(seg_ab_all * seg_ab_all, axis=1)
    seg_unit_all = seg_ab_all / np.sqrt(seg_len2_all)[:, None]
    seg_w_all = np.concatenate(w_list)
    seg_pid_all = np.concatenate(pid_list)
    bbox_min = np.minimum(seg_a_all[:, :2], seg_b_all[:, :2])
    bbox_max = np.maximum(seg_a_all[:, :2], seg_b_all[:, :2])
    return _SegmentTable(
        seg_a=seg_a_all,
        seg_b=seg_b_all,
        seg_ab=seg_ab_all,
        seg_len2=seg_len2_all,
        seg_unit=seg_unit_all,
        seg_width=seg_w_all,
        seg_path_id=seg_pid_all,
        bbox_min_xy=bbox_min,
        bbox_max_xy=bbox_max,
    )


def evaluate_segment_fiber_coverage_mask(
    points_xy: np.ndarray,
    prev_fiber_paths_xy: Sequence[np.ndarray],
    *,
    tolerance_mm: float = 0.25,
) -> np.ndarray:
    """Return a boolean mask of segments whose midpoint lies on an underlying fiber path."""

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


def _evaluate_surface_second_derivatives(
    surface: HeightField,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fn = getattr(surface, "second_derivatives", None)
    if callable(fn):
        hxx, hyy, hxy = fn(x, y)
        return (
            np.asarray(hxx, dtype=np.float64),
            np.asarray(hyy, dtype=np.float64),
            np.asarray(hxy, dtype=np.float64),
        )
    zeros = np.zeros_like(x, dtype=np.float64)
    return zeros, zeros.copy(), zeros.copy()


def _compute_normal_thickness_and_frame(
    sample_xyz: np.ndarray,
    seg_unit_t: np.ndarray,
    ds_xy_over_ds_3d: np.ndarray,
    *,
    layer_index: int,
    surface: HeightField,
    alpha_by_layer: np.ndarray,
    base_z_by_layer_mm: np.ndarray,
    config: DynamicResinExtrusionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(dz_local, h_perp, n_vec, b_vec, h_x, h_y, n_z)`` at each sample."""

    n_samples = len(sample_xyz)
    sx = sample_xyz[:, 0]
    sy = sample_xyz[:, 1]
    h_nom = float(config.nominal_resin_layer_height_mm)
    a_k = float(alpha_by_layer[layer_index])

    if abs(a_k) <= 1e-12 and (layer_index == 0 or abs(float(alpha_by_layer[layer_index - 1])) <= 1e-12):
        hx = np.zeros(n_samples, dtype=np.float64)
        hy = np.zeros(n_samples, dtype=np.float64)
        n_z = np.ones(n_samples, dtype=np.float64)
        n_vec = np.zeros((n_samples, 3), dtype=np.float64)
        n_vec[:, 2] = 1.0
    else:
        raw_hx, raw_hy = surface.gradient(sx, sy)
        hx = np.asarray(raw_hx, dtype=np.float64)
        hy = np.asarray(raw_hy, dtype=np.float64)
        if abs(a_k) <= 1e-12:
            n_z = np.ones(n_samples, dtype=np.float64)
            n_vec = np.zeros((n_samples, 3), dtype=np.float64)
            n_vec[:, 2] = 1.0
        else:
            gx = a_k * hx
            gy = a_k * hy
            n_z = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)
            n_vec = np.column_stack((-gx * n_z, -gy * n_z, n_z))

    if layer_index == 0:
        dz_local = np.full(n_samples, h_nom, dtype=np.float64)
        if config.use_surface_normal_thickness:
            h_perp = dz_local * n_z
        else:
            h_perp = dz_local * ds_xy_over_ds_3d
    else:
        dh_base = float(base_z_by_layer_mm[layer_index] - base_z_by_layer_mm[layer_index - 1])
        a_prev = float(alpha_by_layer[layer_index - 1])
        d_alpha = a_k - a_prev
        if abs(d_alpha) <= 1e-12:
            dz_local = np.full(n_samples, dh_base, dtype=np.float64)
        else:
            h_surf = np.asarray(surface.height(sx, sy), dtype=np.float64) - float(surface.z_reference_mm)
            dz_local = dh_base + d_alpha * h_surf

        if config.use_surface_normal_thickness:
            if config.use_curvature_volume_correction and (abs(a_k) > 1e-12 or abs(a_prev) > 1e-12):
                # Solve P_k - t * n_k lying on S_{k-1}(x, y) via 2 Newton steps.
                denom0 = n_z * (1.0 + a_k * a_prev * (hx * hx + hy * hy))
                t = dz_local / np.maximum(denom0, 1e-9)
                z_k = float(base_z_by_layer_mm[layer_index]) + a_k * (
                    np.asarray(surface.height(sx, sy), dtype=np.float64) - float(surface.z_reference_mm)
                )
                base_prev = float(base_z_by_layer_mm[layer_index - 1])
                z_ref = float(surface.z_reference_mm)
                for _ in range(2):
                    xt = sx - t * n_vec[:, 0]
                    yt = sy - t * n_vec[:, 1]
                    ht = np.asarray(surface.height(xt, yt), dtype=np.float64) - z_ref
                    g_val = (z_k - t * n_z) - (base_prev + a_prev * ht)
                    if abs(a_prev) <= 1e-12:
                        gp = -n_z
                    else:
                        hxt, hyt = surface.gradient(xt, yt)
                        gp = -n_z + a_prev * (
                            np.asarray(hxt, dtype=np.float64) * n_vec[:, 0]
                            + np.asarray(hyt, dtype=np.float64) * n_vec[:, 1]
                        )
                    safe_gp = np.where(gp < -1e-6, gp, -1.0)
                    step = np.where(gp < -1e-6, g_val / safe_gp, 0.0)
                    t = t - step
                h_perp = t
            else:
                h_perp = dz_local * n_z
        else:
            h_perp = dz_local * ds_xy_over_ds_3d

    # Tangent-plane lateral unit vector b = normalize(n x t).
    b_raw = np.cross(n_vec, seg_unit_t)
    b_norm = np.linalg.norm(b_raw, axis=1)
    fallback_b = np.column_stack((-seg_unit_t[:, 1], seg_unit_t[:, 0], np.zeros(n_samples, dtype=np.float64)))
    fb_norm = np.linalg.norm(fallback_b, axis=1)
    fallback_b = np.where(fb_norm[:, None] > 1e-12, fallback_b / np.maximum(fb_norm[:, None], 1e-12), np.array([0.0, 1.0, 0.0]))
    b_vec = np.where(b_norm[:, None] > 1e-12, b_raw / np.maximum(b_norm[:, None], 1e-12), fallback_b)

    return dz_local, h_perp, n_vec, b_vec, hx, hy, n_z


def _compute_resin_owned_intervals(
    sample_xyz: np.ndarray,
    sample_t: np.ndarray,
    sample_b: np.ndarray,
    sample_n: np.ndarray,
    sample_width: np.ndarray,
    *,
    self_path_id: int | None,
    layer_resin_table: _SegmentTable | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u_min, u_max, rounded_edge_count)`` for each sample point.

    Partitions any parallel adjacent resin bead overlap along its exact
    physical fusion seam in the 3-D surface tangent plane:
    - Positive ``+b`` neighbor at ``d_perp > 0``: ``u_seam = d_perp / 2 + (w_i - w_j) / 4``
    - Negative ``-b`` neighbor at ``d_perp < 0``: ``u_seam = d_perp / 2 + (w_j - w_i) / 4``
    """

    n_samples = len(sample_xyz)
    half_w = 0.5 * sample_width
    u_min = -half_w.copy()
    u_max = half_w.copy()
    left_clipped = np.zeros(n_samples, dtype=bool)
    right_clipped = np.zeros(n_samples, dtype=bool)

    if layer_resin_table is None or n_samples == 0:
        return u_min, u_max, np.full(n_samples, 2, dtype=np.int64)

    max_w_j = float(np.max(layer_resin_table.seg_width))
    max_w_i = float(np.max(sample_width))
    search_pad = 0.5 * (max_w_i + max_w_j) + 0.25

    chunk_size = 64
    for offset in range(0, n_samples, chunk_size):
        sl = slice(offset, min(n_samples, offset + chunk_size))
        pts = sample_xyz[sl]
        tv = sample_t[sl]
        bv = sample_b[sl]
        nv = sample_n[sl]
        wi = sample_width[sl]

        c_min_xy = np.min(pts[:, :2], axis=0) - search_pad
        c_max_xy = np.max(pts[:, :2], axis=0) + search_pad
        cand_mask = (
            (layer_resin_table.bbox_max_xy[:, 0] >= c_min_xy[0])
            & (layer_resin_table.bbox_min_xy[:, 0] <= c_max_xy[0])
            & (layer_resin_table.bbox_max_xy[:, 1] >= c_min_xy[1])
            & (layer_resin_table.bbox_min_xy[:, 1] <= c_max_xy[1])
        )
        if self_path_id is not None:
            cand_mask &= layer_resin_table.seg_path_id != self_path_id
        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size == 0:
            continue

        # Point-vs-segment 2-D AABB pruning to keep only sparse local pairs.
        c_bmin = layer_resin_table.bbox_min_xy[cand_idx]
        c_bmax = layer_resin_table.bbox_max_xy[cand_idx]
        near = (
            (pts[:, 0:1] >= c_bmin[None, :, 0] - search_pad)
            & (pts[:, 0:1] <= c_bmax[None, :, 0] + search_pad)
            & (pts[:, 1:2] >= c_bmin[None, :, 1] - search_pad)
            & (pts[:, 1:2] <= c_bmax[None, :, 1] + search_pad)
        )
        ii, jj = np.nonzero(near)
        if ii.size == 0:
            continue
        seg_idx = cand_idx[jj]

        # Parallelism test: |t_i . t_j| >= cos(15 deg).
        cos_ang = np.abs(np.sum(tv[ii] * layer_resin_table.seg_unit[seg_idx], axis=1))
        par = cos_ang >= _RESIN_PARALLEL_COS
        if not np.any(par):
            continue
        ii = ii[par]
        seg_idx = seg_idx[par]

        seg_a = layer_resin_table.seg_a[seg_idx]
        seg_ab = layer_resin_table.seg_ab[seg_idx]
        seg_len2 = layer_resin_table.seg_len2[seg_idx]
        t_proj = np.sum((pts[ii] - seg_a) * seg_ab, axis=1) / seg_len2
        in_span = (t_proj >= -1e-4) & (t_proj <= 1.0 + 1e-4)
        if not np.any(in_span):
            continue
        ii = ii[in_span]
        seg_idx = seg_idx[in_span]
        seg_a = seg_a[in_span]
        seg_ab = seg_ab[in_span]
        t_clamped = np.clip(t_proj[in_span], 0.0, 1.0)

        q = seg_a + t_clamped[:, None] * seg_ab
        delta = q - pts[ii]
        d_perp = np.sum(delta * bv[ii], axis=1)
        d_norm = np.abs(np.sum(delta * nv[ii], axis=1))
        wi_p = wi[ii]
        wj_p = layer_resin_table.seg_width[seg_idx]
        sum_half = 0.5 * (wi_p + wj_p)
        overlaps = (d_norm <= 1.0) & (np.abs(d_perp) > 0.05) & (np.abs(d_perp) < sum_half - 1e-6)
        if not np.any(overlaps):
            continue

        ii = ii[overlaps]
        d_perp = d_perp[overlaps]
        wi_p = wi_p[overlaps]
        wj_p = wj_p[overlaps]

        # Positive side (+b) clipping
        pos_mask = d_perp > 0.0
        if np.any(pos_mask):
            u_seam_pos = 0.5 * d_perp[pos_mask] + 0.25 * (wi_p[pos_mask] - wj_p[pos_mask])
            best_pos = np.full(len(pts), np.inf, dtype=np.float64)
            np.minimum.at(best_pos, ii[pos_mask], u_seam_pos)
            u_max_chunk = u_max[sl]
            hit_pos = best_pos < u_max_chunk
            u_max_chunk[hit_pos] = best_pos[hit_pos]
            right_clipped[sl] |= hit_pos

        # Negative side (-b) clipping
        neg_mask = d_perp < 0.0
        if np.any(neg_mask):
            u_seam_neg = 0.5 * d_perp[neg_mask] + 0.25 * (wj_p[neg_mask] - wi_p[neg_mask])
            best_neg = np.full(len(pts), -np.inf, dtype=np.float64)
            np.maximum.at(best_neg, ii[neg_mask], u_seam_neg)
            u_min_chunk = u_min[sl]
            hit_neg = best_neg > u_min_chunk
            u_min_chunk[hit_neg] = best_neg[hit_neg]
            left_clipped[sl] |= hit_neg

    u_max = np.maximum(u_max, u_min)
    rounded_edges = (2 - left_clipped.astype(np.int64) - right_clipped.astype(np.int64))
    return u_min, u_max, rounded_edges


def _compute_fiber_overlap_fractions(
    sample_xyz: np.ndarray,
    sample_t: np.ndarray,
    sample_b: np.ndarray,
    u_min: np.ndarray,
    u_max: np.ndarray,
    *,
    fiber_width_mm: float,
    prev_fiber_table: _SegmentTable | None,
) -> np.ndarray:
    """Return continuous fraction of full fiber width(s) falling inside ``[u_min, u_max]``.

    Deduplicates per ``fiber_path_id`` so consecutive segments meeting at a
    corner never double-count the same fiber stroke, while distinct adjacent
    fiber paths (e.g. a wide 3B resin track spanning part of a neighbor fiber)
    accumulate cleanly to conserve total fiber volume to machine precision.
    """

    n_samples = len(sample_xyz)
    fractions = np.zeros(n_samples, dtype=np.float64)
    if prev_fiber_table is None or n_samples == 0 or fiber_width_mm <= 0.0:
        return fractions

    half_wf = 0.5 * float(fiber_width_mm)
    max_reach = float(np.max(np.maximum(np.abs(u_min), np.abs(u_max)))) + half_wf + 0.35

    # Pre-normalize XY tangents once per call.
    t_xy = sample_t[:, :2]
    t_xy_n = np.linalg.norm(t_xy, axis=1, keepdims=True)
    t_xy_u = np.where(t_xy_n > 1e-12, t_xy / np.maximum(t_xy_n, 1e-12), np.array([1.0, 0.0]))
    f_xy = prev_fiber_table.seg_unit[:, :2]
    f_xy_n = np.linalg.norm(f_xy, axis=1, keepdims=True)
    f_xy_u = np.where(f_xy_n > 1e-12, f_xy / np.maximum(f_xy_n, 1e-12), np.array([1.0, 0.0]))

    chunk_size = 64
    for offset in range(0, n_samples, chunk_size):
        sl = slice(offset, min(n_samples, offset + chunk_size))
        pts = sample_xyz[sl]
        tv_xy_u = t_xy_u[sl]
        bv = sample_b[sl]
        umin_c = u_min[sl]
        umax_c = u_max[sl]

        c_min_xy = np.min(pts[:, :2], axis=0) - max_reach
        c_max_xy = np.max(pts[:, :2], axis=0) + max_reach
        cand_mask = (
            (prev_fiber_table.bbox_max_xy[:, 0] >= c_min_xy[0])
            & (prev_fiber_table.bbox_min_xy[:, 0] <= c_max_xy[0])
            & (prev_fiber_table.bbox_max_xy[:, 1] >= c_min_xy[1])
            & (prev_fiber_table.bbox_min_xy[:, 1] <= c_max_xy[1])
        )
        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size == 0:
            continue

        c_bmin = prev_fiber_table.bbox_min_xy[cand_idx]
        c_bmax = prev_fiber_table.bbox_max_xy[cand_idx]
        near = (
            (pts[:, 0:1] >= c_bmin[None, :, 0] - max_reach)
            & (pts[:, 0:1] <= c_bmax[None, :, 0] + max_reach)
            & (pts[:, 1:2] >= c_bmin[None, :, 1] - max_reach)
            & (pts[:, 1:2] <= c_bmax[None, :, 1] + max_reach)
        )
        ii, jj = np.nonzero(near)
        if ii.size == 0:
            continue
        seg_idx = cand_idx[jj]

        # Check XY parallelism (tangent directions of resin and previous fiber).
        par = np.abs(np.sum(tv_xy_u[ii] * f_xy_u[seg_idx], axis=1)) >= _FIBER_PARALLEL_COS
        if not np.any(par):
            continue
        ii = ii[par]
        seg_idx = seg_idx[par]

        # Project sample XY onto candidate fiber segments in XY to avoid Z-gap
        # foreshortening; measure lateral offset along tangent-plane b_vec.
        seg_a = prev_fiber_table.seg_a[seg_idx]
        seg_ab = prev_fiber_table.seg_ab[seg_idx]
        ab_xy = seg_ab[:, :2]
        ab_xy_len2 = np.sum(ab_xy * ab_xy, axis=1)
        valid_len = ab_xy_len2 > 1e-18
        if not np.any(valid_len):
            continue
        ii = ii[valid_len]
        seg_idx = seg_idx[valid_len]
        seg_a = seg_a[valid_len]
        seg_ab = seg_ab[valid_len]
        ab_xy = ab_xy[valid_len]
        ab_xy_len2 = ab_xy_len2[valid_len]

        ap_xy = pts[ii, :2] - seg_a[:, :2]
        t_proj = np.sum(ap_xy * ab_xy, axis=1) / ab_xy_len2
        # Allow a tiny axial tolerance (0.02 mm) for subdivision endpoint alignment.
        axial_tol_t = 0.02 / np.maximum(np.sqrt(ab_xy_len2), 1e-6)
        in_span = (t_proj >= -axial_tol_t) & (t_proj <= 1.0 + axial_tol_t)
        if not np.any(in_span):
            continue
        ii = ii[in_span]
        seg_idx = seg_idx[in_span]
        seg_a = seg_a[in_span]
        seg_ab = seg_ab[in_span]
        t_clamped = np.clip(t_proj[in_span], 0.0, 1.0)

        q_xyz = seg_a + t_clamped[:, None] * seg_ab
        delta_xyz = q_xyz - pts[ii]
        d_perp = np.sum(delta_xyz * bv[ii], axis=1)
        ov_w = np.maximum(
            0.0,
            np.minimum(umax_c[ii], d_perp + half_wf) - np.maximum(umin_c[ii], d_perp - half_wf),
        )
        hits = ov_w > 1e-9
        if not np.any(hits):
            continue

        ii = ii[hits]
        pids = prev_fiber_table.seg_path_id[seg_idx[hits]]
        ov_w = ov_w[hits]
        diff_xy = q_xyz[hits, :2] - pts[ii, :2]
        dist_xy2 = np.sum(diff_xy * diff_xy, axis=1)

        # Deduplicate per distinct (sample_idx, fiber_path_id): keep the closest hit segment.
        order = np.lexsort((dist_xy2, pids, ii))
        ii_s = ii[order]
        pids_s = pids[order]
        ov_s = ov_w[order]
        first = np.empty(len(order), dtype=bool)
        first[0] = True
        if len(order) > 1:
            first[1:] = (ii_s[1:] != ii_s[:-1]) | (pids_s[1:] != pids_s[:-1])
        chunk_total_ov = np.zeros(len(pts), dtype=np.float64)
        np.add.at(chunk_total_ov, ii_s[first], ov_s[first])
        fractions[sl] = chunk_total_ov / float(fiber_width_mm)

    return fractions


def _bead_cross_section_area(
    w_eff: np.ndarray,
    h_perp: np.ndarray,
    rounded_edges: np.ndarray,
    *,
    use_stadium: bool,
) -> np.ndarray:
    """Compute realistic stadium (rounded-edge) or rectangular bead cross-section."""

    if not use_stadium:
        return w_eff * h_perp
    # Standard stadium area with 0, 1, or 2 free rounded edges:
    # A = w*h - (n_round / 2) * (1 - pi/4) * h^2  when w >= h.
    # For narrow clipped slivers (w < h), fall back to smooth elliptic cap to stay > 0.
    stadium = w_eff * h_perp - (0.5 * rounded_edges.astype(np.float64)) * _STADIUM_CORNER_DEFICIT * (h_perp * h_perp)
    narrow = (0.25 * math.pi) * w_eff * h_perp
    return np.where(w_eff >= h_perp, np.maximum(stadium, 0.0), np.maximum(narrow, 0.0))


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
    segment_width_scales: Sequence[float] | np.ndarray | None = None,
    same_layer_resin_table: _SegmentTable | None = None,
    self_path_id: int | None = None,
    prev_fiber_table: _SegmentTable | None = None,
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
    # Physical volume-to-filament conversion: e_nom / (W_R * h_nom) == scale / A_filament.
    kappa_r = e_nom / nominal_area

    if segment_width_scales is not None:
        w_scales = np.asarray(segment_width_scales, dtype=np.float64)
        if w_scales.shape != (seg_count,) or not np.all(np.isfinite(w_scales)) or np.any(w_scales <= 0.0):
            raise ValueError("segment_width_scales must be a positive finite 1-D array matching segment count")
    else:
        w_scales = np.ones(seg_count, dtype=np.float64)
    target_widths = w_r * w_scales

    # Sub-sample long straight segments (e.g. unsubdivided planar perimeters) so
    # adjacent-wall overlap and fiber volume integration stays exact everywhere
    # without altering the path vertices.
    need_spatial_queries = (
        (config.deduct_adjacent_resin_overlap and same_layer_resin_table is not None and role != "brim")
        or (
            config.fiber_enabled
            and layer_index > 0
            and (layer_index - 1) in set(config.fiber_layer_indices)
            and (prev_fiber_table is not None or prev_fiber_paths_xy is not None)
        )
    )
    if need_spatial_queries:
        sub_counts = np.maximum(1, np.ceil(ds_xy / _MAX_INTEGRATION_STEP_MM).astype(np.int64))
        sub_counts = np.where(depositing, sub_counts, 1)
    else:
        sub_counts = np.ones(seg_count, dtype=np.int64)

    total_samples = int(np.sum(sub_counts))
    seg_owner = np.repeat(np.arange(seg_count, dtype=np.int64), sub_counts)
    ends = np.cumsum(sub_counts)
    starts = ends - sub_counts
    local_idx = np.arange(total_samples, dtype=np.float64) - np.repeat(starts, sub_counts)
    t_mid = (local_idx + 0.5) / np.repeat(sub_counts.astype(np.float64), sub_counts)

    sample_xyz = pts[seg_owner, :3] + t_mid[:, None] * dxyz[seg_owner]
    sample_ds_3d = ds_3d[seg_owner] / sub_counts[seg_owner]
    sample_ds_xy = ds_xy[seg_owner] / sub_counts[seg_owner]
    safe_ds3 = np.where(ds_3d[seg_owner] > _LENGTH_EPSILON_MM, ds_3d[seg_owner], 1.0)
    sample_t = np.where(
        (ds_3d[seg_owner] > _LENGTH_EPSILON_MM)[:, None],
        dxyz[seg_owner] / safe_ds3[:, None],
        np.array([1.0, 0.0, 0.0]),
    )
    ds_xy_over_3d = np.where(ds_3d[seg_owner] > _LENGTH_EPSILON_MM, ds_xy[seg_owner] / safe_ds3, 1.0)
    sample_target_w = target_widths[seg_owner]

    dz_s, h_perp_s, n_s, b_s, hx_s, hy_s, nz_s = _compute_normal_thickness_and_frame(
        sample_xyz,
        sample_t,
        ds_xy_over_3d,
        layer_index=layer_index,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
    )

    # Adjacent same-layer resin bead overlap partitioning (skipped for brim).
    if config.deduct_adjacent_resin_overlap and same_layer_resin_table is not None and role != "brim":
        u_min_s, u_max_s, round_edges_s = _compute_resin_owned_intervals(
            sample_xyz,
            sample_t,
            sample_b=b_s,
            sample_n=n_s,
            sample_width=sample_target_w,
            self_path_id=self_path_id,
            layer_resin_table=same_layer_resin_table,
        )
    else:
        u_min_s = -0.5 * sample_target_w
        u_max_s = 0.5 * sample_target_w
        round_edges_s = np.full(total_samples, 2, dtype=np.int64)
    w_eff_s = np.maximum(0.0, u_max_s - u_min_s)

    # Stadium / rectangular cross-section + curvature shell volume factor.
    bead_area_s = _bead_cross_section_area(
        w_eff_s,
        h_perp_s,
        round_edges_s,
        use_stadium=bool(config.use_stadium_cross_section),
    )

    a_k = float(alpha_by_layer[layer_index])
    if config.use_curvature_volume_correction and abs(a_k) > 1e-12:
        hxx_s, hyy_s, hxy_s = _evaluate_surface_second_derivatives(surface, sample_xyz[:, 0], sample_xyz[:, 1])
        kappa_t_s = nz_s * a_k * (
            hxx_s * sample_t[:, 0] ** 2
            + 2.0 * hxy_s * sample_t[:, 0] * sample_t[:, 1]
            + hyy_s * sample_t[:, 1] ** 2
        )
        kappa_b_s = nz_s * a_k * (
            hxx_s * b_s[:, 0] ** 2
            + 2.0 * hxy_s * b_s[:, 0] * b_s[:, 1]
            + hyy_s * b_s[:, 1] ** 2
        )
        single_wall_factor = 1.0 + 0.5 * kappa_t_s * h_perp_s
        fused_wall_factor = (
            1.0
            + 0.5 * (kappa_t_s + kappa_b_s) * h_perp_s
            + (1.0 / 3.0) * kappa_t_s * kappa_b_s * (h_perp_s * h_perp_s)
        )
        curv_factor_s = np.where(round_edges_s >= 2, single_wall_factor, fused_wall_factor)
        curv_factor_s = np.maximum(curv_factor_s, 0.1)
    else:
        hxx_s = hyy_s = hxy_s = None
        curv_factor_s = np.ones(total_samples, dtype=np.float64)

    dv_gross_s = bead_area_s * curv_factor_s * sample_ds_3d

    # Underlying continuous-fiber 3-D volume deduction.
    has_prev_fiber_layer = (
        config.fiber_enabled
        and layer_index > 0
        and (layer_index - 1) in set(config.fiber_layer_indices)
        and role != "brim"
    )
    fiber_solid_area = config.fiber_solid_area_mm2
    if has_prev_fiber_layer and fiber_solid_area > 0.0:
        resolved_fiber_table = prev_fiber_table
        if resolved_fiber_table is None and prev_fiber_paths_xy is not None:
            resolved_fiber_table = _build_segment_table(
                prev_fiber_paths_xy,
                default_width_mm=float(config.fiber_line_width_mm),
            )
        if resolved_fiber_table is not None:
            fiber_frac_s = _compute_fiber_overlap_fractions(
                sample_xyz,
                sample_t,
                b_s,
                u_min_s,
                u_max_s,
                fiber_width_mm=float(config.fiber_line_width_mm),
                prev_fiber_table=resolved_fiber_table,
            )
        elif role == "conformal_continuous_course_fragment":
            # Fallback when called standalone without explicit prev-layer fiber paths.
            w_f = float(config.fiber_line_width_mm)
            ov = np.maximum(0.0, np.minimum(u_max_s, 0.5 * w_f) - np.maximum(u_min_s, -0.5 * w_f))
            fiber_frac_s = ov / w_f
        else:
            fiber_frac_s = np.zeros(total_samples, dtype=np.float64)

        # True layer-(k-1) normal-offset fiber 3-D arc length corresponding to sample_ds_xy.
        a_prev = float(alpha_by_layer[layer_index - 1])
        if abs(a_prev) <= 1e-12:
            ds_fiber_prev_s = sample_ds_xy
        else:
            safe_dxy = np.where(sample_ds_xy > _LENGTH_EPSILON_MM, sample_ds_xy, 1.0)
            ux = dxyz[seg_owner, 0] / np.where(ds_xy[seg_owner] > _LENGTH_EPSILON_MM, ds_xy[seg_owner], 1.0)
            uy = dxyz[seg_owner, 1] / np.where(ds_xy[seg_owner] > _LENGTH_EPSILON_MM, ds_xy[seg_owner], 1.0)
            g_t_prev = a_prev * (hx_s * ux + hy_s * uy)
            ds_base_prev = sample_ds_xy * np.sqrt(1.0 + g_t_prev * g_t_prev)
            if config.use_curvature_volume_correction:
                if hxx_s is None:
                    hxx_s, hyy_s, hxy_s = _evaluate_surface_second_derivatives(
                        surface, sample_xyz[:, 0], sample_xyz[:, 1]
                    )
                gx_p = a_prev * hx_s
                gy_p = a_prev * hy_s
                nz_p = 1.0 / np.sqrt(1.0 + gx_p * gx_p + gy_p * gy_p)
                inv_slope_p = 1.0 / np.sqrt(1.0 + g_t_prev * g_t_prev)
                tx_p = ux * inv_slope_p
                ty_p = uy * inv_slope_p
                kappa_t_prev = nz_p * a_prev * (
                    hxx_s * tx_p * tx_p + 2.0 * hxy_s * tx_p * ty_p + hyy_s * ty_p * ty_p
                )
                ds_fiber_prev_s = ds_base_prev * np.maximum(
                    0.1, 1.0 - kappa_t_prev * float(config.fiber_layer_height_mm)
                )
            else:
                ds_fiber_prev_s = ds_base_prev
            del safe_dxy
        dv_fiber_s = fiber_frac_s * fiber_solid_area * ds_fiber_prev_s
    else:
        fiber_frac_s = np.zeros(total_samples, dtype=np.float64)
        dv_fiber_s = np.zeros(total_samples, dtype=np.float64)

    dv_net_s = dv_gross_s - dv_fiber_s

    # Aggregate sub-samples back to per-segment quantities.
    if total_samples == seg_count:
        seg_dv_gross = dv_gross_s
        seg_dv_fiber = dv_fiber_s
        seg_dv_net = dv_net_s
        dz_local = dz_s
        h_eff = h_perp_s
        seg_w_eff = w_eff_s
        seg_curv_factor = curv_factor_s
        has_fiber_mask = fiber_frac_s > 1e-6
    else:
        seg_dv_gross = np.bincount(seg_owner, weights=dv_gross_s, minlength=seg_count)
        seg_dv_fiber = np.bincount(seg_owner, weights=dv_fiber_s, minlength=seg_count)
        seg_dv_net = np.bincount(seg_owner, weights=dv_net_s, minlength=seg_count)
        inv_counts = 1.0 / sub_counts.astype(np.float64)
        dz_local = np.bincount(seg_owner, weights=dz_s, minlength=seg_count) * inv_counts
        h_eff = np.bincount(seg_owner, weights=h_perp_s, minlength=seg_count) * inv_counts
        seg_w_eff = np.bincount(seg_owner, weights=w_eff_s, minlength=seg_count) * inv_counts
        seg_curv_factor = np.bincount(seg_owner, weights=curv_factor_s, minlength=seg_count) * inv_counts
        seg_fiber_frac_sum = np.bincount(seg_owner, weights=fiber_frac_s, minlength=seg_count)
        has_fiber_mask = seg_fiber_frac_sum > 1e-6

    safe_seg_ds = np.where(ds_3d > _LENGTH_EPSILON_MM, ds_3d, 1.0)
    raw_area = np.where(ds_3d > _LENGTH_EPSILON_MM, seg_dv_net / safe_seg_ds, 0.0)
    mid_xy = 0.5 * (pts[:-1, :2] + pts[1:, :2])

    # Reject any non-positive net volume on active depositing segments.
    invalid = depositing & (raw_area <= 0.0)
    if np.any(invalid):
        bad_idx = int(np.flatnonzero(invalid)[0])
        bad_x, bad_y = float(mid_xy[bad_idx, 0]), float(mid_xy[bad_idx, 1])
        bad_fiber_a = float(seg_dv_fiber[bad_idx] / safe_seg_ds[bad_idx])
        bad_gross_a = float(seg_dv_gross[bad_idx] / safe_seg_ds[bad_idx])
        raise ValueError(
            f"第 {layer_index} 层（物理第 {layer_index + 1} 层，角色={role}）在 "
            f"({bad_x:.2f}, {bad_y:.2f}) mm 处局部净树脂截面积 <= 0 "
            f"(Δz={float(dz_local[bad_idx]):.4f} mm, h_perp={float(h_eff[bad_idx]):.4f} mm, "
            f"W_eff={float(seg_w_eff[bad_idx]):.3f} mm, 毛截面={bad_gross_a:.4f} mm^2, "
            f"下方纤维扣减={bad_fiber_a:.4f} mm^2)。"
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
    dep_w_eff = seg_w_eff[depositing]
    dep_curv = seg_curv_factor[depositing]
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
        "gross_volume_mm3": float(np.sum(seg_dv_gross[depositing])),
        "fiber_deducted_volume_mm3": float(np.sum(seg_dv_fiber[depositing])),
        "net_volume_mm3": float(np.sum(seg_dv_net[depositing])),
        "min_dz_mm": float(np.min(dep_dz)) if len(dep_dz) else None,
        "max_dz_mm": float(np.max(dep_dz)) if len(dep_dz) else None,
        "min_h_eff_mm": float(np.min(dep_h_eff)) if len(dep_h_eff) else None,
        "max_h_eff_mm": float(np.max(dep_h_eff)) if len(dep_h_eff) else None,
        "min_w_eff_mm": float(np.min(dep_w_eff)) if len(dep_w_eff) else None,
        "max_w_eff_mm": float(np.max(dep_w_eff)) if len(dep_w_eff) else None,
        "min_curvature_factor": float(np.min(dep_curv)) if len(dep_curv) else None,
        "max_curvature_factor": float(np.max(dep_curv)) if len(dep_curv) else None,
        "min_raw_ratio": float(np.min(dep_raw_ratio)) if len(dep_raw_ratio) else None,
        "max_raw_ratio": float(np.max(dep_raw_ratio)) if len(dep_raw_ratio) else None,
        "min_applied_ratio": float(np.min(dep_clamped_ratio)) if len(dep_clamped_ratio) else None,
        "max_applied_ratio": float(np.max(dep_clamped_ratio)) if len(dep_clamped_ratio) else None,
        "min_net_height_mm": float(np.min(raw_area[depositing] / np.maximum(dep_w_eff, 1e-6))) if len(dep_dz) else None,
        "max_net_height_mm": float(np.max(raw_area[depositing] / np.maximum(dep_w_eff, 1e-6))) if len(dep_dz) else None,
    }
    return profile, stats


def compute_layer_dynamic_resin_profiles(
    layer_paths: Sequence[np.ndarray],
    *,
    layer_index: int,
    roles: Sequence[str],
    surface: HeightField,
    alpha_by_layer: np.ndarray,
    base_z_by_layer_mm: np.ndarray,
    config: DynamicResinExtrusionConfig,
    existing_profiles: Sequence[np.ndarray | None] | None = None,
    prev_fiber_paths: Sequence[np.ndarray] | None = None,
    segment_width_scales_per_path: Sequence[Sequence[float] | np.ndarray | None] | None = None,
) -> tuple[list[np.ndarray], list[dict[str, object]]]:
    """Compute coupled 3-D volume-conserving E profiles for all resin paths on one layer."""

    n_paths = len(layer_paths)
    if existing_profiles is None:
        existing_list: list[np.ndarray | None] = [None] * n_paths
    else:
        existing_list = list(existing_profiles)
    if segment_width_scales_per_path is None:
        width_scales_list: list[Sequence[float] | np.ndarray | None] = [None] * n_paths
    else:
        width_scales_list = list(segment_width_scales_per_path)

    w_r = float(config.nominal_resin_line_width_mm)
    same_layer_table: _SegmentTable | None = None
    part_path_id_by_idx: dict[int, int] = {}
    if config.deduct_adjacent_resin_overlap:
        part_paths: list[np.ndarray] = []
        part_widths: list[np.ndarray | float] = []
        for idx, (path, role, w_sc) in enumerate(zip(layer_paths, roles, width_scales_list)):
            if str(role) == "brim":
                continue
            part_path_id_by_idx[idx] = len(part_paths)
            part_paths.append(np.asarray(path, dtype=np.float64))
            if w_sc is None:
                part_widths.append(w_r)
            else:
                part_widths.append(np.asarray(w_sc, dtype=np.float64) * w_r)
        same_layer_table = _build_segment_table(part_paths, part_widths, default_width_mm=w_r)

    prev_fiber_table: _SegmentTable | None = None
    if (
        config.fiber_enabled
        and layer_index > 0
        and (layer_index - 1) in set(config.fiber_layer_indices)
        and prev_fiber_paths
    ):
        prev_fiber_table = _build_segment_table(
            prev_fiber_paths,
            default_width_mm=float(config.fiber_line_width_mm),
        )

    profiles: list[np.ndarray] = []
    stats_list: list[dict[str, object]] = []
    for idx, (path, role, existing, w_sc) in enumerate(
        zip(layer_paths, roles, existing_list, width_scales_list)
    ):
        prof, st = compute_dynamic_resin_profile(
            path,
            layer_index=layer_index,
            role=str(role),
            surface=surface,
            alpha_by_layer=alpha_by_layer,
            base_z_by_layer_mm=base_z_by_layer_mm,
            config=config,
            existing_profile=existing,
            prev_fiber_paths_xy=prev_fiber_paths,
            segment_width_scales=w_sc,
            same_layer_resin_table=same_layer_table,
            self_path_id=part_path_id_by_idx.get(idx),
            prev_fiber_table=prev_fiber_table,
        )
        profiles.append(prof)
        stats_list.append(st)
    return profiles, stats_list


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
    seg_width_scales_map = source_job.meta.get("resin_segment_width_scales", {})
    if not isinstance(seg_width_scales_map, Mapping):
        seg_width_scales_map = {}

    # Fall back to fiber groups already attached to source_job when caller did
    # not pass an explicit fiber_paths_by_layer mapping.
    resolved_fiber_by_layer: dict[int, Sequence[np.ndarray]] | None = None
    if fiber_paths_by_layer is not None:
        resolved_fiber_by_layer = {int(k): v for k, v in fiber_paths_by_layer.items()}
    else:
        job_fibers: dict[int, list[np.ndarray]] = {}
        for group in source_job.material_paths:
            if group.material == "F" and group.paths:
                job_fibers.setdefault(int(group.layer_index), []).extend(group.paths)
        if job_fibers:
            resolved_fiber_by_layer = job_fibers

    agg_dep_segs = 0
    agg_wf_segs = 0
    agg_wof_segs = 0
    agg_clamped = 0
    agg_len_wf = 0.0
    agg_len_wof = 0.0
    agg_e_wf = 0.0
    agg_e_wof = 0.0
    agg_gross_vol = 0.0
    agg_fiber_vol = 0.0
    agg_net_vol = 0.0
    min_dz: float | None = None
    max_dz: float | None = None
    min_h_eff: float | None = None
    max_h_eff: float | None = None
    min_w_eff: float | None = None
    max_w_eff: float | None = None
    min_curv: float | None = None
    max_curv: float | None = None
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
        layer_width_scales = seg_width_scales_map.get(str(layer_idx))
        if not isinstance(layer_width_scales, Sequence) or len(layer_width_scales) != len(group.paths):
            layer_width_scales = [None] * len(group.paths)
        prev_fibers = None
        if resolved_fiber_by_layer is not None and layer_idx > 0:
            prev_fibers = resolved_fiber_by_layer.get(layer_idx - 1)

        new_profiles, stats_list = compute_layer_dynamic_resin_profiles(
            group.paths,
            layer_index=layer_idx,
            roles=roles,
            surface=surface,
            alpha_by_layer=alphas,
            base_z_by_layer_mm=base_zs,
            config=config,
            existing_profiles=existing_list,
            prev_fiber_paths=prev_fibers,
            segment_width_scales_per_path=layer_width_scales,
        )
        for stats in stats_list:
            agg_dep_segs += int(stats["depositing_segments"])
            agg_wf_segs += int(stats["with_fiber_segments"])
            agg_wof_segs += int(stats["without_fiber_segments"])
            agg_clamped += int(stats["clamped_segments"])
            agg_len_wf += float(stats["length_with_fiber_mm"])
            agg_len_wof += float(stats["length_without_fiber_mm"])
            agg_e_wf += float(stats["e_with_fiber_mm"])
            agg_e_wof += float(stats["e_without_fiber_mm"])
            agg_gross_vol += float(stats["gross_volume_mm3"])
            agg_fiber_vol += float(stats["fiber_deducted_volume_mm3"])
            agg_net_vol += float(stats["net_volume_mm3"])
            if int(stats["with_fiber_segments"]) > 0:
                affected_fiber_layers.add(layer_idx)
            min_dz = _opt_min(min_dz, stats["min_dz_mm"])
            max_dz = _opt_max(max_dz, stats["max_dz_mm"])
            min_h_eff = _opt_min(min_h_eff, stats["min_h_eff_mm"])
            max_h_eff = _opt_max(max_h_eff, stats["max_h_eff_mm"])
            min_w_eff = _opt_min(min_w_eff, stats["min_w_eff_mm"])
            max_w_eff = _opt_max(max_w_eff, stats["max_w_eff_mm"])
            min_curv = _opt_min(min_curv, stats["min_curvature_factor"])
            max_curv = _opt_max(max_curv, stats["max_curvature_factor"])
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
        "format": "conformal_dynamic_resin_true_volume_v3",
        "thickness_mode": "surface_normal_ray_h_perp" if config.use_surface_normal_thickness else "xy_projected_vertical",
        "bead_cross_section_model": "stadium_owned_interval" if config.use_stadium_cross_section else "rectangular_owned_interval",
        "curvature_volume_correction": bool(config.use_curvature_volume_correction),
        "adjacent_resin_overlap_deduction": bool(config.deduct_adjacent_resin_overlap),
        "formula": (
            "dV_gross = A_stadium(W_eff, h_perp, n_round) * C_curv(kappa_t, kappa_b, h_perp) * ds_R; "
            "dV_F = sum_pid(ov_w_pid / W_F) * (pi * (d_F / 2)^2 * s_F * eta_F) * ds_{F,k-1}; "
            "dE_R = (e_nom / (W_R * h_nom)) * clip((dV_gross - dV_F) / (W_R * h_nom * ds_R), min_r, max_r) * (W_R * h_nom) * ds_R"
        ),
        "nominal_resin_layer_height_mm": float(config.nominal_resin_layer_height_mm),
        "nominal_resin_line_width_mm": float(config.nominal_resin_line_width_mm),
        "previous_resin_line_width_mm": config.resolved_previous_resin_line_width_mm,
        "nominal_resin_e_per_mm": float(config.nominal_resin_e_per_mm),
        "fiber_enabled": bool(config.fiber_enabled),
        "fiber_filament_diameter_mm": (
            float(config.fiber_filament_diameter_mm)
            if (config.fiber_enabled and config.fiber_filament_diameter_mm is not None)
            else 0.0
        ),
        "fiber_line_width_mm": float(config.fiber_line_width_mm) if config.fiber_enabled else 0.0,
        "fiber_layer_height_mm": float(config.fiber_layer_height_mm) if config.fiber_enabled else 0.0,
        "fiber_extrusion_scale": float(config.fiber_extrusion_scale) if config.fiber_enabled else 0.0,
        "fiber_occupancy_factor": float(config.fiber_occupancy_factor) if config.fiber_enabled else 0.0,
        "fiber_solid_area_mm2": config.fiber_solid_area_mm2,
        "fiber_area_deduction_mm2": config.fiber_area_deduction_mm2,
        "affected_resin_layer_indices_above_fiber": sorted(affected_fiber_layers),
        "min_extrusion_ratio_bound": float(config.min_extrusion_ratio),
        "max_extrusion_ratio_bound": float(config.max_extrusion_ratio),
        "depositing_segment_count": agg_dep_segs,
        "with_fiber_segment_count": agg_wf_segs,
        "without_fiber_segment_count": agg_wof_segs,
        "clamped_segment_count": agg_clamped,
        "total_resin_length_mm": total_len,
        "total_resin_e_mm": total_e,
        "total_gross_resin_volume_mm3": agg_gross_vol,
        "total_deducted_fiber_volume_mm3": agg_fiber_vol,
        "total_net_resin_volume_mm3": agg_net_vol,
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
        "min_effective_width_mm": min_w_eff,
        "max_effective_width_mm": max_w_eff,
        "min_curvature_factor": min_curv,
        "max_curvature_factor": max_curv,
        "min_net_resin_height_mm": min_net_h,
        "max_net_resin_height_mm": max_net_h,
        "min_raw_extrusion_ratio": min_raw_ratio,
        "max_raw_extrusion_ratio": max_raw_ratio,
        "min_applied_extrusion_ratio": min_applied_ratio,
        "max_applied_extrusion_ratio": max_applied_ratio,
    }
    source_job.meta["extrusion_compensation"] = {
        **report,
        "scope": (
            "per-segment 3-D volume conservation: exact surface-normal thickness, "
            "curvature shell volume, tangent-plane adjacent overlap partitioning, "
            "and prepreg fiber solid volume deduction"
        ),
        "requires_xy_preservation": False,
        "replaces_legacy_arc_length_ratio": True,
    }
    return report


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
        "gross_volume_mm3": 0.0,
        "fiber_deducted_volume_mm3": 0.0,
        "net_volume_mm3": 0.0,
        "min_dz_mm": None,
        "max_dz_mm": None,
        "min_h_eff_mm": None,
        "max_h_eff_mm": None,
        "min_w_eff_mm": None,
        "max_w_eff_mm": None,
        "min_curvature_factor": None,
        "max_curvature_factor": None,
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
