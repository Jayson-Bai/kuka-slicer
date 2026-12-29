"""Unified 3-D volume-conserving dynamic resin extrusion for planar & conformal honeycombs.

Computes spatially varying cumulative resin ``E`` profiles along every resin
path in the part coordinate frame (before build-plate XY translation) using:

1. Exact non-parallel local surface-normal layer thickness ``h_perp`` solved by
   intersecting the layer-``k`` surface-normal ray with layer ``k - 1`` (2-step
   Newton refinement from the first-order wedge thickness, exact on flat and
   double-sine morphed layers) with residual tracking.
2. True 3-D tangent-plane adjacent-bead partitioning across all depositing part
   resin segments on the same layer (including non-adjacent parallel return legs
   within the same continuous path while excluding zero-extrusion links), so
   double-wall overlap, outer-frame overlap, and Plan 3B odd-even staggered
   seams divide every shared overlap cleanly along its physical seam.
3. Realistic stadium (rounded-edge) bead cross-section modulated by the surface
   second-fundamental-form curvature shell factor ``C_curv`` using the exact
   Gaussian curvature ``K = alpha^2 (H_xx H_yy - H_xy^2) / (1 + alpha^2 (H_x^2 + H_y^2))^2``.
4. Micro-segment 3-D volume deduction of the actual underlying continuous-fiber
   prepreg laid on layer ``k - 1``:
   - Solid prepreg cross-section ``A_F_solid = pi * (d_F / 2)^2 * s_F * eta_F``
     (default ``d_F = 0.6 mm`` prepreg filament diameter, flattened width
     ``W_F = 1.5 mm``, ``eta_F = 1.0``).
   - Micro-segment breakpoints augmented with projected endpoints of nearby
     parallel fiber and resin segments, eliminating sub-step phase misses.
   - Local arc-length cluster deduplication per ``(sample, fiber_path_id)`` so
     adjacent subdivided segments at a shared vertex never double-count while
     independent parallel return legs on a U-shaped continuous fiber path both
     deduct accurately.
   - Explicit distinction between ``prev_fiber_paths_xy=None`` (standalone
     fallback) and ``prev_fiber_paths_xy=[]`` (explicitly no fiber).
5. Micro-segment-level hard rejection of any non-positive net resin volume or
   layer thickness before any aggregation, adaptive insertion of intermediate E
   control points wherever local E/mm varies significantly along a segment, and
   full per-layer fiber conservation diagnostics recorded in
   ``ExternalSourceJob.meta``.
"""

from __future__ import annotations

import atexit
import bisect
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import math
import multiprocessing
import os
import threading
from typing import Mapping, Sequence

import numpy as np


class FiberCapacityShortfallError(ValueError):
    """Structured fail-closed exception raised when underlying fiber volume exceeds resin capacity."""

    def __init__(
        self,
        message: str,
        *,
        layer_index: int,
        unallocated_mm3: float,
        events: list[dict[str, object]],
        exclusive_shortfall_mm3: float = 0.0,
        shared_unallocated_mm3: float | None = None,
    ) -> None:
        super().__init__(message)
        self.layer_index = int(layer_index)
        self.exclusive_shortfall_mm3 = float(exclusive_shortfall_mm3)
        self.shared_unallocated_mm3 = (
            float(unallocated_mm3) if shared_unallocated_mm3 is None else float(shared_unallocated_mm3)
        )
        self.unallocated_mm3 = float(unallocated_mm3)
        self.total_shortfall_mm3 = float(self.exclusive_shortfall_mm3 + self.shared_unallocated_mm3)
        self.events = list(events)

from ..external_npz import ExternalSourceJob
from ..surface_mapper.orientation import kuka_abc_for_surface
from .surface_field import HeightField

DEFAULT_FIBER_FILAMENT_DIAMETER_MM = 0.6
DEFAULT_FIBER_LINE_WIDTH_MM = 1.5
DEFAULT_FIBER_OCCUPANCY_FACTOR = 1.0
DEFAULT_MIN_EXTRUSION_RATIO = 0.05
DEFAULT_MAX_EXTRUSION_RATIO = 1.80
DEFAULT_ADAPTIVE_AREA_ABS_TOL_MM2 = 0.015
DEFAULT_ADAPTIVE_AREA_REL_TOL = 0.02
_LENGTH_EPSILON_MM = 1e-12
_STADIUM_CORNER_DEFICIT = 1.0 - 0.25 * math.pi  # ≈ 0.2146018366
_RESIN_PARALLEL_COS = math.cos(math.radians(15.0))
_FIBER_PARALLEL_COS = math.cos(math.radians(20.0))
_MAX_INTEGRATION_STEP_MM = 1.0
_FIBER_ARC_CLUSTER_TOL_MM = 0.5
_FIBER_SPATIAL_CLUSTER_TOL_MM = 0.5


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
    adaptive_subdivide_e_points: bool = True
    adaptive_area_abs_tol_mm2: float = DEFAULT_ADAPTIVE_AREA_ABS_TOL_MM2
    adaptive_area_rel_tol: float = DEFAULT_ADAPTIVE_AREA_REL_TOL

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
    seg_len: np.ndarray  # (M,)
    seg_len2: np.ndarray  # (M,)
    seg_unit: np.ndarray  # (M, 3)
    seg_width: np.ndarray  # (M,)
    seg_path_id: np.ndarray  # (M,) int64
    seg_local_idx: np.ndarray  # (M,) int64
    seg_arc_start: np.ndarray  # (M,)
    seg_arc_end: np.ndarray  # (M,)
    bbox_min_xy: np.ndarray  # (M, 2)
    bbox_max_xy: np.ndarray  # (M, 2)


def _canonicalize_monotone_chain_symmetric(
    work: np.ndarray,
    a_idx: int,
    b_idx: int,
    *,
    collinear_tol_mm: float,
    coord_scale: float,
    mach_eps: float,
) -> list[int]:
    """Validate a candidate co-directional sub-chain ``[a_idx .. b_idx]`` symmetrically.

    Returns interior+end vertex indices to retain (excluding ``a_idx``, including ``b_idx``):
    - If chord is degenerate or interior projections are not strictly monotone in ``(0, 1)``,
      conservatively retains all original vertices of the sub-chain.
    - If max 3-D perpendicular distance is within tolerance, collapses the sub-chain to
      ``[b_idx]``.
    - If projections are strictly monotone and only perpendicular distance exceeds tolerance,
      splits symmetrically at the maximum-deviation interior vertex (with traversal-order-
      independent geometric coordinate tie-breaking) and validates both halves iteratively.
    """

    kept: list[int] = []
    stack: list[tuple[int, int]] = [(a_idx, b_idx)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            kept.append(hi)
            continue
        chord = work[hi] - work[lo]
        chord_len2 = float(np.dot(chord, chord))
        if chord_len2 <= _LENGTH_EPSILON_MM * _LENGTH_EPSILON_MM:
            kept.extend(range(lo + 1, hi + 1))
            continue
        chord_len = math.sqrt(chord_len2)
        interior = work[lo + 1 : hi] - work[lo]
        proj_t = (interior @ chord) / chord_len2
        if (
            float(proj_t[0]) <= 0.0
            or float(proj_t[-1]) >= 1.0
            or (len(proj_t) > 1 and bool(np.any(np.diff(proj_t) <= 0.0)))
        ):
            kept.extend(range(lo + 1, hi + 1))
            continue

        # Cross-product perpendicular distance ||(p - a) x (b - a)|| / ||b - a|| is
        # algebraically invariant under endpoint reversal (a <-> b).
        perps = np.linalg.norm(np.cross(interior, chord[None, :]), axis=1) / chord_len
        max_perp = float(np.max(perps))
        eff_chord_tol = max(
            float(collinear_tol_mm),
            1e-11 * chord_len,
            64.0 * mach_eps * coord_scale,
        )
        if max_perp <= eff_chord_tol:
            kept.append(hi)
            continue

        # Monotone chain with genuine deviation: split at the max-deviation vertex
        # using traversal-order-independent coordinate tie-breaking.
        tie_tol = max(1e-15, 1e-12 * max_perp, 64.0 * mach_eps * coord_scale)
        tied_offsets = np.flatnonzero(perps >= max_perp - tie_tol).tolist()
        if len(tied_offsets) == 1:
            best_off = tied_offsets[0]
        else:
            best_off = min(
                tied_offsets,
                key=lambda off: (
                    round(float(work[lo + 1 + off, 0]), 12),
                    round(float(work[lo + 1 + off, 1]), 12),
                    round(float(work[lo + 1 + off, 2]), 12),
                ),
            )
        split_idx = lo + 1 + best_off
        # Push right half first so left half is processed first (preserving vertex order).
        stack.append((split_idx, hi))
        stack.append((lo, split_idx))
    return kept


def _canonicalize_fiber_coverage_paths(
    paths: Sequence[np.ndarray],
    *,
    collinear_tol_mm: float = 1e-9,
    sin_tol: float = 1e-9,
    max_len_rel_err: float = 1e-6,
) -> list[np.ndarray]:
    """Return a traversal-order-symmetric canonicalized copy of fiber paths for coverage queries.

    Only used to build previous-layer fiber coverage lookup tables (never alters
    execution waypoints, surface normals, or source E profiles).

    Stage 1 removes zero-length duplicates. Stage 2 identifies genuine corners via
    a traversal-order-symmetric adjacent-segment direction-angle check (preserving
    fold-backs and tiny real bends regardless of linear subdivision density).
    Stage 3 validates each interior candidate chain with symmetric cross-product
    chord distance and iterative max-deviation splitting when a monotone chain
    exceeds chord tolerance, guarded by a full-path arc-length conservation check.
    """

    out: list[np.ndarray] = []
    mach_eps = float(np.finfo(np.float64).eps)
    for raw in paths:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 2:
            out.append(arr)
            continue
        is_2d = arr.shape[1] == 2
        pts3 = (
            np.column_stack((arr, np.zeros(len(arr), dtype=np.float64)))
            if is_2d
            else np.asarray(arr[:, :3], dtype=np.float64)
        )
        dedup_idx = [0]
        for idx in range(1, len(pts3)):
            if float(np.linalg.norm(pts3[idx] - pts3[dedup_idx[-1]])) > _LENGTH_EPSILON_MM:
                dedup_idx.append(idx)
        if len(dedup_idx) < 2:
            out.append(arr.copy())
            continue
        work = pts3[dedup_idx]
        n_pts = len(work)
        if n_pts == 2:
            out.append(work[:, :2].copy() if is_2d else work.copy())
            continue

        diffs = np.diff(work, axis=0)
        lens = np.linalg.norm(diffs, axis=1)
        orig_len = float(np.sum(lens))
        units = diffs / lens[:, None]
        coord_scale = max(1.0, float(np.max(np.abs(work))))

        is_anchor = np.ones(n_pts, dtype=bool)
        for idx in range(1, n_pts - 1):
            u_prev = units[idx - 1]
            u_next = units[idx]
            if float(np.dot(u_prev, u_next)) <= 0.0:
                continue
            cross_n = float(np.linalg.norm(np.cross(u_prev, u_next)))
            min_seg = min(float(lens[idx - 1]), float(lens[idx]))
            eff_sin_tol = min(
                1e-7,
                max(float(sin_tol), 128.0 * mach_eps * coord_scale / max(min_seg, 1e-9)),
            )
            if cross_n <= eff_sin_tol:
                is_anchor[idx] = False

        anchors = np.flatnonzero(is_anchor).tolist()
        kept_idx = [anchors[0]]
        for a_idx, b_idx in zip(anchors[:-1], anchors[1:]):
            if b_idx - a_idx <= 1:
                kept_idx.append(b_idx)
            else:
                kept_idx.extend(
                    _canonicalize_monotone_chain_symmetric(
                        work,
                        a_idx,
                        b_idx,
                        collinear_tol_mm=float(collinear_tol_mm),
                        coord_scale=coord_scale,
                        mach_eps=mach_eps,
                    )
                )

        canon3 = work[kept_idx]
        canon_len = float(np.sum(np.linalg.norm(np.diff(canon3, axis=0), axis=1)))
        if abs(orig_len - canon_len) > max(1e-9, float(max_len_rel_err) * orig_len):
            out.append(arr.copy())
        elif is_2d:
            out.append(canon3[:, :2].copy())
        else:
            out.append(canon3.copy())
    return out


def _build_segment_table(
    paths: Sequence[np.ndarray],
    widths_per_path: Sequence[np.ndarray | float] | None = None,
    *,
    default_width_mm: float = 2.0,
    depositing_masks_per_path: Sequence[np.ndarray | None] | None = None,
) -> _SegmentTable | None:
    a_list: list[np.ndarray] = []
    b_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    pid_list: list[np.ndarray] = []
    lidx_list: list[np.ndarray] = []
    arc_s_list: list[np.ndarray] = []
    arc_e_list: list[np.ndarray] = []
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
        seg_len_all = np.sqrt(np.maximum(len2, 0.0))
        arc_ends_all = np.cumsum(seg_len_all)
        arc_starts_all = arc_ends_all - seg_len_all
        local_idx_all = np.arange(len(seg_a), dtype=np.int64)

        valid = len2 > (_LENGTH_EPSILON_MM * _LENGTH_EPSILON_MM)
        if depositing_masks_per_path is not None and path_id < len(depositing_masks_per_path):
            dep_mask = depositing_masks_per_path[path_id]
            if dep_mask is not None:
                dep_arr = np.asarray(dep_mask, dtype=bool)
                if dep_arr.shape == valid.shape:
                    valid &= dep_arr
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
        lidx_list.append(local_idx_all[valid])
        arc_s_list.append(arc_starts_all[valid])
        arc_e_list.append(arc_ends_all[valid])
    if not a_list:
        return None
    seg_a_all = np.vstack(a_list)
    seg_b_all = np.vstack(b_list)
    seg_ab_all = seg_b_all - seg_a_all
    seg_len2_all = np.sum(seg_ab_all * seg_ab_all, axis=1)
    seg_len_all = np.sqrt(seg_len2_all)
    seg_unit_all = seg_ab_all / seg_len_all[:, None]
    seg_w_all = np.concatenate(w_list)
    seg_pid_all = np.concatenate(pid_list)
    seg_lidx_all = np.concatenate(lidx_list)
    seg_arc_s_all = np.concatenate(arc_s_list)
    seg_arc_e_all = np.concatenate(arc_e_list)
    bbox_min = np.minimum(seg_a_all[:, :2], seg_b_all[:, :2])
    bbox_max = np.maximum(seg_a_all[:, :2], seg_b_all[:, :2])
    return _SegmentTable(
        seg_a=seg_a_all,
        seg_b=seg_b_all,
        seg_ab=seg_ab_all,
        seg_len=seg_len_all,
        seg_len2=seg_len2_all,
        seg_unit=seg_unit_all,
        seg_width=seg_w_all,
        seg_path_id=seg_pid_all,
        seg_local_idx=seg_lidx_all,
        seg_arc_start=seg_arc_s_all,
        seg_arc_end=seg_arc_e_all,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(dz_local, h_perp, n_vec, b_vec, h_x, h_y, n_z, ray_residual_mm)`` at each sample."""

    n_samples = len(sample_xyz)
    sx = sample_xyz[:, 0]
    sy = sample_xyz[:, 1]
    h_nom = float(config.nominal_resin_layer_height_mm)
    a_k = float(alpha_by_layer[layer_index])
    ray_residual = np.zeros(n_samples, dtype=np.float64)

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
                xt_f = sx - t * n_vec[:, 0]
                yt_f = sy - t * n_vec[:, 1]
                ht_f = np.asarray(surface.height(xt_f, yt_f), dtype=np.float64) - z_ref
                ray_residual = np.abs((z_k - t * n_z) - (base_prev + a_prev * ht_f))
                h_perp = t
            else:
                h_perp = dz_local * n_z
        else:
            h_perp = dz_local * ds_xy_over_ds_3d

    # Tangent-plane lateral unit vector b = normalize(n x t) via explicit 3-component cross.
    nx, ny, nz_v = n_vec[:, 0], n_vec[:, 1], n_vec[:, 2]
    tx, ty, tz = seg_unit_t[:, 0], seg_unit_t[:, 1], seg_unit_t[:, 2]
    bx = ny * tz - nz_v * ty
    by = nz_v * tx - nx * tz
    bz = nx * ty - ny * tx
    b_norm = np.sqrt(bx * bx + by * by + bz * bz)
    fb_x = -ty
    fb_y = tx
    fb_norm = np.sqrt(fb_x * fb_x + fb_y * fb_y)
    fb_good = fb_norm > 1e-12
    fb_inv = np.where(fb_good, 1.0 / np.where(fb_good, fb_norm, 1.0), 0.0)
    b_good = b_norm > 1e-12
    b_inv = np.where(b_good, 1.0 / np.where(b_good, b_norm, 1.0), 0.0)
    b_vec = np.empty((n_samples, 3), dtype=np.float64)
    b_vec[:, 0] = np.where(b_good, bx * b_inv, np.where(fb_good, fb_x * fb_inv, 0.0))
    b_vec[:, 1] = np.where(b_good, by * b_inv, np.where(fb_good, fb_y * fb_inv, 1.0))
    b_vec[:, 2] = np.where(b_good, bz * b_inv, 0.0)

    return dz_local, h_perp, n_vec, b_vec, hx, hy, n_z, ray_residual


def _build_protected_breakpoint_grid(
    base_grid: np.ndarray,
    extra_t: Sequence[np.ndarray],
    min_dt: float,
    max_dt: float,
) -> np.ndarray:
    """Protect the uniform base integration grid while symmetrically merging projection candidates.

    Prevents single-linkage chaining of dense fiber-endpoint projections from
    absorbing or shifting uniform integration knots:
      1. Every point of ``base_grid`` (including 0.0 and 1.0) is immutable.
      2. Projection candidates closer than ``min_dt`` to any base knot are dropped.
      3. Remaining candidates inside each base interval ``(g_k, g_{k+1})`` are
         clustered with bounded span: clusters of span ``<= 2 * min_dt`` collapse
         to their symmetric arithmetic mean, whereas wider chains are subdivided
         symmetrically at spacing ``>= min_dt`` so resolution never coarsens.
      4. Final guard ensures every interval stays ``<= max_dt`` symmetrically.
    """
    base = np.asarray(base_grid, dtype=np.float64)
    if base.size < 2:
        return np.array([0.0, 1.0], dtype=np.float64)
    if not extra_t:
        out = base.copy()
    else:
        cand = np.sort(np.concatenate([np.asarray(arr, dtype=np.float64) for arr in extra_t]))
        cand = cand[(cand > min_dt) & (cand < 1.0 - min_dt)]
        if cand.size == 0:
            out = base.copy()
        else:
            # Drop candidates too close to any immutable base integration knot.
            idx_r = np.searchsorted(base, cand, side="left")
            idx_r = np.clip(idx_r, 0, base.size - 1)
            idx_l = np.clip(idx_r - 1, 0, base.size - 1)
            dist_base = np.minimum(np.abs(cand - base[idx_r]), np.abs(cand - base[idx_l]))
            cand = cand[dist_base >= min_dt]
            if cand.size == 0:
                out = base.copy()
            else:
                # Partition surviving candidates strictly inside each base interval (g_k, g_{k+1}).
                kept_extra: list[float] = []
                interval_ids = np.clip(
                    np.searchsorted(base, cand, side="right") - 1, 0, base.size - 2
                )
                cand_list = cand.tolist()
                iv_list = interval_ids.tolist()
                n_cand = len(cand_list)
                two_min_dt = 2.0 * min_dt + 1e-12
                min_dt_safe = max(min_dt, 1e-12)
                pos = 0
                while pos < n_cand:
                    cur_iv = iv_list[pos]
                    end_iv = pos + 1
                    while end_iv < n_cand and iv_list[end_iv] == cur_iv:
                        end_iv += 1
                    # Cluster candidates inside this base interval symmetrically.
                    c_start = pos
                    c_sum = cand_list[pos]
                    c_prev = c_sum
                    c_cnt = 1
                    for j in range(pos + 1, end_iv):
                        v = cand_list[j]
                        if v - c_prev >= min_dt:
                            span = c_prev - cand_list[c_start]
                            if span <= two_min_dt:
                                kept_extra.append(c_sum / c_cnt)
                            else:
                                n_bins = max(2, int(math.floor(span / min_dt_safe)))
                                if span / float(n_bins) < min_dt:
                                    n_bins = max(1, n_bins - 1)
                                lo_v = cand_list[c_start]
                                inv_nb = 1.0 / float(n_bins)
                                for b_k in range(n_bins + 1):
                                    kept_extra.append(lo_v + span * (b_k * inv_nb))
                            c_start = j
                            c_sum = v
                            c_cnt = 1
                        else:
                            c_sum += v
                            c_cnt += 1
                        c_prev = v
                    span = c_prev - cand_list[c_start]
                    if span <= two_min_dt:
                        kept_extra.append(c_sum / c_cnt)
                    else:
                        n_bins = max(2, int(math.floor(span / min_dt_safe)))
                        if span / float(n_bins) < min_dt:
                            n_bins = max(1, n_bins - 1)
                        lo_v = cand_list[c_start]
                        inv_nb = 1.0 / float(n_bins)
                        for b_k in range(n_bins + 1):
                            kept_extra.append(lo_v + span * (b_k * inv_nb))
                    pos = end_iv
                if kept_extra:
                    out = np.sort(np.concatenate((base, np.asarray(kept_extra, dtype=np.float64))))
                else:
                    out = base.copy()

    # Final symmetric max-spacing safeguard so no micro-segment ever exceeds max_dt.
    if max_dt > 0.0 and out.size >= 2:
        diffs = np.diff(out)
        if bool(np.any(diffs > max_dt + 1e-12)):
            pieces: list[np.ndarray] = [out[:1]]
            for k in range(out.size - 1):
                d = float(diffs[k])
                if d > max_dt + 1e-12:
                    n_sub = int(math.ceil(d / max_dt))
                    pieces.append(np.linspace(float(out[k]), float(out[k + 1]), n_sub + 1, dtype=np.float64)[1:])
                else:
                    pieces.append(out[k + 1 : k + 2])
            out = np.concatenate(pieces)
    return out


def _merge_sorted_t_symmetric(raw_t: np.ndarray, min_dt: float) -> np.ndarray:
    """Symmetrically merge near-duplicate breakpoints in [0, 1] by cluster mean.

    Unlike left-to-right greedy deduplication, clustering adjacent values within
    ``min_dt`` and replacing each interior cluster by its arithmetic mean keeps
    the resulting breakpoint grid strictly invariant under polyline reversal
    (``t -> 1 - t``).
    """

    vals = np.sort(np.asarray(raw_t, dtype=np.float64))
    interior = vals[(vals > min_dt) & (vals < 1.0 - min_dt)]
    if interior.size == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    in_list = interior.tolist()
    centers: list[float] = [0.0]
    c_sum = c_prev = in_list[0]
    c_cnt = 1
    for v in in_list[1:]:
        if v - c_prev >= min_dt:
            centers.append(c_sum / c_cnt)
            c_sum = v
            c_cnt = 1
        else:
            c_sum += v
            c_cnt += 1
        c_prev = v
    centers.append(c_sum / c_cnt)
    centers.append(1.0)
    return np.asarray(centers, dtype=np.float64)


def _merge_1d_intervals_union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return sorted disjoint closed intervals representing the union."""

    if len(intervals) <= 1:
        return [(lo, hi) for lo, hi in intervals if hi > lo + 1e-11]
    clean = [(lo, hi) for lo, hi in intervals if hi > lo + 1e-11]
    if len(clean) <= 1:
        return clean
    clean.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [clean[0]]
    for lo, hi in clean[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1e-11:
            if hi > prev_hi:
                merged[-1] = (prev_lo, hi)
        else:
            merged.append((lo, hi))
    return merged


def _build_segment_breakpoints(
    pts_xy: np.ndarray,
    depositing: np.ndarray,
    ds_xy: np.ndarray,
    target_widths: np.ndarray,
    *,
    need_spatial_queries: bool,
    same_layer_resin_table: _SegmentTable | None,
    prev_fiber_table: _SegmentTable | None,
    fiber_width_mm: float,
    self_path_id: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition each segment into micro-intervals including nearby endpoint projections.

    Returns ``(seg_owner, t_starts, t_ends, t_mid, dt_frac, sub_counts)``.
    """

    seg_count = len(pts_xy) - 1
    if not need_spatial_queries:
        seg_owner = np.arange(seg_count, dtype=np.int64)
        t_starts = np.zeros(seg_count, dtype=np.float64)
        t_ends = np.ones(seg_count, dtype=np.float64)
        t_mid = np.full(seg_count, 0.5, dtype=np.float64)
        dt_frac = np.ones(seg_count, dtype=np.float64)
        sub_counts = np.ones(seg_count, dtype=np.int64)
        return seg_owner, t_starts, t_ends, t_mid, dt_frac, sub_counts

    p_min_xy = np.min(pts_xy, axis=0)
    p_max_xy = np.max(pts_xy, axis=0)
    max_w_i = float(np.max(target_widths)) if len(target_widths) else 2.0

    # Pre-filter candidate neighbor resin and fiber segments against whole-path AABB,
    # sorted by bmin_x for exact O(log N) zero-copy slice culling via max_dx.
    r_ax = r_ay = r_bx = r_by = r_bmin_x = r_bmin_y = r_bmax_x = r_bmax_y = r_ux = r_uy = None
    r_cand_pid = r_cand_lidx = None
    r_bmin_x_list: list[float] | None = None
    r_max_dx = 0.0
    r_pad = 0.0
    if same_layer_resin_table is not None:
        max_w_j = float(np.max(same_layer_resin_table.seg_width))
        r_pad = 0.5 * (max_w_i + max_w_j) + 0.25
        rmask = (
            (same_layer_resin_table.bbox_max_xy[:, 0] >= p_min_xy[0] - r_pad)
            & (same_layer_resin_table.bbox_min_xy[:, 0] <= p_max_xy[0] + r_pad)
            & (same_layer_resin_table.bbox_max_xy[:, 1] >= p_min_xy[1] - r_pad)
            & (same_layer_resin_table.bbox_min_xy[:, 1] <= p_max_xy[1] + r_pad)
        )
        r_idx = np.flatnonzero(rmask)
        if r_idx.size > 0:
            r_order = np.argsort(same_layer_resin_table.bbox_min_xy[r_idx, 0], kind="mergesort")
            r_idx = r_idx[r_order]
            r_cand_a = same_layer_resin_table.seg_a[r_idx, :2]
            r_cand_b = same_layer_resin_table.seg_b[r_idx, :2]
            r_cand_bmin = same_layer_resin_table.bbox_min_xy[r_idx]
            r_cand_bmax = same_layer_resin_table.bbox_max_xy[r_idx]
            r_u = same_layer_resin_table.seg_unit[r_idx, :2]
            r_un = np.linalg.norm(r_u, axis=1, keepdims=True)
            r_cand_uxy = np.where(r_un > 1e-12, r_u / np.maximum(r_un, 1e-12), np.array([1.0, 0.0]))
            r_ax = np.ascontiguousarray(r_cand_a[:, 0])
            r_ay = np.ascontiguousarray(r_cand_a[:, 1])
            r_bx = np.ascontiguousarray(r_cand_b[:, 0])
            r_by = np.ascontiguousarray(r_cand_b[:, 1])
            r_bmin_x = np.ascontiguousarray(r_cand_bmin[:, 0])
            r_bmin_y = np.ascontiguousarray(r_cand_bmin[:, 1])
            r_bmax_x = np.ascontiguousarray(r_cand_bmax[:, 0])
            r_bmax_y = np.ascontiguousarray(r_cand_bmax[:, 1])
            r_ux = np.ascontiguousarray(r_cand_uxy[:, 0])
            r_uy = np.ascontiguousarray(r_cand_uxy[:, 1])
            r_cand_pid = same_layer_resin_table.seg_path_id[r_idx]
            r_cand_lidx = same_layer_resin_table.seg_local_idx[r_idx]
            r_max_dx = float(np.max(r_bmax_x - r_bmin_x))
            r_bmin_x_list = r_bmin_x.tolist()

    f_ax = f_ay = f_bx = f_by = f_bmin_x = f_bmin_y = f_bmax_x = f_bmax_y = f_ux = f_uy = None
    f_bmin_x_list: list[float] | None = None
    f_max_dx = 0.0
    f_pad = 0.0
    if prev_fiber_table is not None and fiber_width_mm > 0.0:
        f_pad = 0.5 * max_w_i + 0.5 * float(fiber_width_mm) + 0.35
        fmask = (
            (prev_fiber_table.bbox_max_xy[:, 0] >= p_min_xy[0] - f_pad)
            & (prev_fiber_table.bbox_min_xy[:, 0] <= p_max_xy[0] + f_pad)
            & (prev_fiber_table.bbox_max_xy[:, 1] >= p_min_xy[1] - f_pad)
            & (prev_fiber_table.bbox_min_xy[:, 1] <= p_max_xy[1] + f_pad)
        )
        f_idx = np.flatnonzero(fmask)
        if f_idx.size > 0:
            f_order = np.argsort(prev_fiber_table.bbox_min_xy[f_idx, 0], kind="mergesort")
            f_idx = f_idx[f_order]
            f_cand_a = prev_fiber_table.seg_a[f_idx, :2]
            f_cand_b = prev_fiber_table.seg_b[f_idx, :2]
            f_cand_bmin = prev_fiber_table.bbox_min_xy[f_idx]
            f_cand_bmax = prev_fiber_table.bbox_max_xy[f_idx]
            f_u = prev_fiber_table.seg_unit[f_idx, :2]
            f_un = np.linalg.norm(f_u, axis=1, keepdims=True)
            f_cand_uxy = np.where(f_un > 1e-12, f_u / np.maximum(f_un, 1e-12), np.array([1.0, 0.0]))
            f_ax = np.ascontiguousarray(f_cand_a[:, 0])
            f_ay = np.ascontiguousarray(f_cand_a[:, 1])
            f_bx = np.ascontiguousarray(f_cand_b[:, 0])
            f_by = np.ascontiguousarray(f_cand_b[:, 1])
            f_bmin_x = np.ascontiguousarray(f_cand_bmin[:, 0])
            f_bmin_y = np.ascontiguousarray(f_cand_bmin[:, 1])
            f_bmax_x = np.ascontiguousarray(f_cand_bmax[:, 0])
            f_bmax_y = np.ascontiguousarray(f_cand_bmax[:, 1])
            f_ux = np.ascontiguousarray(f_cand_uxy[:, 0])
            f_uy = np.ascontiguousarray(f_cand_uxy[:, 1])
            f_max_dx = float(np.max(f_bmax_x - f_bmin_x))
            f_bmin_x_list = f_bmin_x.tolist()

    owner_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []
    sub_counts = np.ones(seg_count, dtype=np.int64)
    dep_list = depositing.tolist()
    ds_list = ds_xy.tolist()
    tw_list = target_widths.tolist()
    px_list = pts_xy[:, 0].tolist()
    py_list = pts_xy[:, 1].tolist()
    base_grid_cache: dict[int, np.ndarray] = {}
    arr_0 = np.asarray([0.0], dtype=np.float64)
    arr_1 = np.asarray([1.0], dtype=np.float64)

    for s in range(seg_count):
        seg_len_xy = ds_list[s]
        if (not dep_list[s]) or seg_len_xy <= 0.02:
            owner_parts.append(np.asarray([s], dtype=np.int64))
            ts_parts.append(arr_0)
            te_parts.append(arr_1)
            sub_counts[s] = 1
            continue

        n_u = max(1, int(math.ceil(seg_len_xy / _MAX_INTEGRATION_STEP_MM)))
        p0x = px_list[s]
        p0y = py_list[s]
        p1x = px_list[s + 1]
        p1y = py_list[s + 1]
        inv_len = 1.0 / seg_len_xy
        ux = (p1x - p0x) * inv_len
        uy = (p1y - p0y) * inv_len
        s_min_x = p0x if p0x <= p1x else p1x
        s_max_x = p1x if p0x <= p1x else p0x
        s_min_y = p0y if p0y <= p1y else p1y
        s_max_y = p1y if p0y <= p1y else p0y

        extra_t: list[np.ndarray] = []

        has_oblique_fiber_near = False
        if f_ax is not None:
            assert f_bmin_x_list is not None
            qx0 = s_min_x - f_pad
            qx1 = s_max_x + f_pad
            flo = bisect.bisect_left(f_bmin_x_list, qx0 - f_max_dx)
            fhi = bisect.bisect_right(f_bmin_x_list, qx1)
            if fhi > flo:
                near_f = (
                    (f_bmax_x[flo:fhi] >= qx0)
                    & (f_bmax_y[flo:fhi] >= s_min_y - f_pad)
                    & (f_bmin_y[flo:fhi] <= s_max_y + f_pad)
                )
                idx_f = (flo + np.flatnonzero(near_f)) if near_f.any() else None
            else:
                idx_f = None
            if idx_f is not None:
                abs_cos_f = np.abs(f_ux[idx_f] * ux + f_uy[idx_f] * uy)
                par_mask = abs_cos_f >= _FIBER_PARALLEL_COS
                # Project endpoints of ALL nearby fiber segments (parallel and oblique/curved
                # arcs alike) so resin micro-segments resolve curved fiber entry/exit boundaries.
                ra_x = f_ax[idx_f] - p0x
                ra_y = f_ay[idx_f] - p0y
                rb_x = f_bx[idx_f] - p0x
                rb_y = f_by[idx_f] - p0y
                ax_a_all = (ra_x * ux + ra_y * uy) * inv_len
                ax_b_all = (rb_x * ux + rb_y * uy) * inv_len
                lat_a_all = ra_x * (-uy) + ra_y * ux
                lat_b_all = rb_x * (-uy) + rb_y * ux
                keep_a = (ax_a_all > 1e-4) & (ax_a_all < 1.0 - 1e-4) & (np.abs(lat_a_all) <= f_pad)
                if keep_a.any():
                    extra_t.append(ax_a_all[keep_a])
                keep_b = (ax_b_all > 1e-4) & (ax_b_all < 1.0 - 1e-4) & (np.abs(lat_b_all) <= f_pad)
                if keep_b.any():
                    extra_t.append(ax_b_all[keep_b])
                if not par_mask.all():
                    obl_sel = ~par_mask
                    lat_a = lat_a_all[obl_sel]
                    lat_b = lat_b_all[obl_sel]
                    ax_a = ax_a_all[obl_sel]
                    ax_b = ax_b_all[obl_sel]
                    half_r_s = 0.5 * tw_list[s]
                    dlat_ab = lat_b - lat_a
                    non_const_lat = np.abs(dlat_ab) > 1e-9
                    if non_const_lat.any():
                        la_nc = lat_a[non_const_lat]
                        dlat_nc = dlat_ab[non_const_lat]
                        axa_nc = ax_a[non_const_lat]
                        dax_nc = ax_b[non_const_lat] - axa_nc
                        for lat_lvl in (-half_r_s, 0.0, half_r_s):
                            alpha_c = (lat_lvl - la_nc) / dlat_nc
                            in_f = (alpha_c >= 0.0) & (alpha_c <= 1.0)
                            if in_f.any():
                                t_cross = axa_nc[in_f] + alpha_c[in_f] * dax_nc[in_f]
                                ok_c = (t_cross > 1e-4) & (t_cross < 1.0 - 1e-4)
                                if ok_c.any():
                                    extra_t.append(t_cross[ok_c])
                                    has_oblique_fiber_near = True
                    # Refine step size where an oblique/curved fiber passes close to this resin edge.
                    if ((np.minimum(np.abs(lat_a), np.abs(lat_b)) <= f_pad) & (np.maximum(ax_a, ax_b) > 0.0) & (np.minimum(ax_a, ax_b) < 1.0)).any():
                        has_oblique_fiber_near = True

        if r_ax is not None:
            assert r_bmin_x_list is not None
            rqx0 = s_min_x - r_pad
            rqx1 = s_max_x + r_pad
            rlo = bisect.bisect_left(r_bmin_x_list, rqx0 - r_max_dx)
            rhi = bisect.bisect_right(r_bmin_x_list, rqx1)
            if rhi > rlo:
                near_r = (
                    (r_bmax_x[rlo:rhi] >= rqx0)
                    & (r_bmax_y[rlo:rhi] >= s_min_y - r_pad)
                    & (r_bmin_y[rlo:rhi] <= s_max_y + r_pad)
                )
                idx_r = (rlo + np.flatnonzero(near_r)) if near_r.any() else None
            else:
                idx_r = None
            if idx_r is not None:
                if self_path_id is not None:
                    not_adj = (r_cand_pid[idx_r] != self_path_id) | (np.abs(r_cand_lidx[idx_r] - s) > 1)
                    idx_r = idx_r[not_adj]
                if idx_r.size > 0:
                    par_r = np.abs(r_ux[idx_r] * ux + r_uy[idx_r] * uy) >= _RESIN_PARALLEL_COS
                    if par_r.any():
                        idx_r = idx_r[par_r]
                        ra_x = r_ax[idx_r] - p0x
                        ra_y = r_ay[idx_r] - p0y
                        rb_x = r_bx[idx_r] - p0x
                        rb_y = r_by[idx_r] - p0y
                        ta = (ra_x * ux + ra_y * uy) * inv_len
                        da = np.abs(ra_x * (-uy) + ra_y * ux)
                        keep_ra = (ta > 1e-4) & (ta < 1.0 - 1e-4) & (da > 0.05) & (da <= r_pad)
                        if keep_ra.any():
                            extra_t.append(ta[keep_ra])
                        tb = (rb_x * ux + rb_y * uy) * inv_len
                        db = np.abs(rb_x * (-uy) + rb_y * ux)
                        keep_rb = (tb > 1e-4) & (tb < 1.0 - 1e-4) & (db > 0.05) & (db <= r_pad)
                        if keep_rb.any():
                            extra_t.append(tb[keep_rb])

        if has_oblique_fiber_near:
            n_u = max(n_u, int(math.ceil(seg_len_xy / min(_MAX_INTEGRATION_STEP_MM, 0.5))))

        base_grid = base_grid_cache.get(n_u)
        if base_grid is None:
            base_grid = np.linspace(0.0, 1.0, n_u + 1, dtype=np.float64)
            base_grid_cache[n_u] = base_grid
        max_dt = 1.0 / float(max(1, n_u))
        if not extra_t:
            grid = base_grid
        else:
            # Suppress projection slivers on long edges without ever absorbing
            # or shifting the immutable uniform base integration grid.
            min_dt = min(0.25, 0.05 / max(seg_len_xy, 1e-6))
            grid = _build_protected_breakpoint_grid(base_grid, extra_t, min_dt, max_dt)

        k = len(grid) - 1
        sub_counts[s] = k
        owner_parts.append(np.full(k, s, dtype=np.int64))
        ts_parts.append(grid[:-1])
        te_parts.append(grid[1:])

    seg_owner = np.concatenate(owner_parts)
    t_starts = np.concatenate(ts_parts)
    t_ends = np.concatenate(te_parts)
    t_mid = 0.5 * (t_starts + t_ends)
    dt_frac = t_ends - t_starts
    return seg_owner, t_starts, t_ends, t_mid, dt_frac, sub_counts


def _compute_resin_owned_intervals(
    sample_xyz: np.ndarray,
    sample_t: np.ndarray,
    sample_b: np.ndarray,
    sample_n: np.ndarray,
    sample_width: np.ndarray,
    *,
    self_path_id: int | None,
    layer_resin_table: _SegmentTable | None,
    sample_arc_s: np.ndarray | None = None,
    sample_seg_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u_min, u_max, rounded_edge_count)`` for each sample point.

    Partitions any parallel adjacent resin bead overlap along its exact
    physical fusion seam in the 3-D surface tangent plane, including
    non-adjacent parallel return legs within the same continuous path:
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
        arc_chunk = sample_arc_s[sl] if sample_arc_s is not None else None
        seg_chunk = sample_seg_idx[sl] if sample_seg_idx is not None else None

        c_min_xy = np.min(pts[:, :2], axis=0) - search_pad
        c_max_xy = np.max(pts[:, :2], axis=0) + search_pad
        cand_mask = (
            (layer_resin_table.bbox_max_xy[:, 0] >= c_min_xy[0])
            & (layer_resin_table.bbox_min_xy[:, 0] <= c_max_xy[0])
            & (layer_resin_table.bbox_max_xy[:, 1] >= c_min_xy[1])
            & (layer_resin_table.bbox_min_xy[:, 1] <= c_max_xy[1])
        )
        if self_path_id is not None and arc_chunk is None:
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

        # Exclude identical segment immediately when querying same path.
        if self_path_id is not None and seg_chunk is not None:
            not_self_seg = (layer_resin_table.seg_path_id[seg_idx] != self_path_id) | (
                layer_resin_table.seg_local_idx[seg_idx] != seg_chunk[ii]
            )
            if not np.any(not_self_seg):
                continue
            ii = ii[not_self_seg]
            seg_idx = seg_idx[not_self_seg]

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

        # For candidates on the same continuous path, keep only genuine folded
        # parallel return legs whose along-path arc distance exceeds the direct
        # 3-D chord length (ruling out smooth neighboring segments along a curve).
        if self_path_id is not None and arc_chunk is not None:
            same_path = layer_resin_table.seg_path_id[seg_idx] == self_path_id
            if np.any(same_path):
                q_arc = (
                    layer_resin_table.seg_arc_start[seg_idx]
                    + t_clamped * layer_resin_table.seg_len[seg_idx]
                )
                arc_sep = np.abs(q_arc - arc_chunk[ii])
                dist_3d = np.linalg.norm(delta, axis=1)
                valid_pair = (~same_path) | (arc_sep > np.maximum(1.05 * dist_3d, dist_3d + 0.05))
                if not np.any(valid_pair):
                    continue
                ii = ii[valid_pair]
                seg_idx = seg_idx[valid_pair]
                delta = delta[valid_pair]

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
    hit_sink: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Return continuous fraction of full fiber width(s) falling inside ``[u_min, u_max]``.

    Deduplicates within local contiguous arc-length clusters of each
    ``(sample_idx, fiber_path_id)`` so consecutive segments meeting at a shared
    vertex never double-count the same fiber stroke, while independent parallel
    return legs on a U-shaped continuous fiber path accumulate cleanly.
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

    cluster_spatial_tol2 = _FIBER_SPATIAL_CLUSTER_TOL_MM * _FIBER_SPATIAL_CLUSTER_TOL_MM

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
        # Match _compute_same_layer_resin_bounds axial span tolerance (1e-4) so
        # resin width clipping and Stage 1 fiber deduction never disagree across
        # corner-turn / endpoint slivers; Stage 1.5 conserves any remaining corner overlap.
        in_span = (t_proj >= -1e-4) & (t_proj <= 1.0 + 1e-4)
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

        ii_h = ii[hits]
        seg_h = seg_idx[hits]
        pids_h = prev_fiber_table.seg_path_id[seg_h]
        ov_h = ov_w[hits]
        q_xyz_h = q_xyz[hits]
        q_arc_h = (
            prev_fiber_table.seg_arc_start[seg_h]
            + t_clamped[hits] * prev_fiber_table.seg_len[seg_h]
        )
        diff_xy = q_xyz_h[:, :2] - pts[ii_h, :2]
        dist_xy2_h = np.sum(diff_xy * diff_xy, axis=1)

        # Group hits within each (sample, fiber_path_id) into local contiguous
        # arc-length clusters so shared subdivision vertices deduplicate while
        # distinct parallel return legs on the same path each contribute.
        arc_order = np.lexsort((q_arc_h, pids_h, ii_h))
        ii_s = ii_h[arc_order]
        pids_s = pids_h[arc_order]
        q_arc_s = q_arc_h[arc_order]
        q_xy_s = q_xyz_h[arc_order, :2]
        ov_s = ov_h[arc_order]
        dist2_s = dist_xy2_h[arc_order]

        if len(arc_order) == 1:
            cluster_ids = np.zeros(1, dtype=np.int64)
        else:
            same_sp = (ii_s[1:] == ii_s[:-1]) & (pids_s[1:] == pids_s[:-1])
            arc_close = np.abs(q_arc_s[1:] - q_arc_s[:-1]) <= _FIBER_ARC_CLUSTER_TOL_MM
            xy_diff = q_xy_s[1:] - q_xy_s[:-1]
            xy_close = (xy_diff[:, 0] * xy_diff[:, 0] + xy_diff[:, 1] * xy_diff[:, 1]) <= cluster_spatial_tol2
            new_cluster = ~(same_sp & arc_close & xy_close)
            cluster_ids = np.empty(len(arc_order), dtype=np.int64)
            cluster_ids[0] = 0
            cluster_ids[1:] = np.cumsum(new_cluster)

        # Pick the closest segment within each local cluster.
        best_order = np.lexsort((dist2_s, cluster_ids))
        cid_b = cluster_ids[best_order]
        first = np.empty(len(best_order), dtype=bool)
        first[0] = True
        if len(best_order) > 1:
            first[1:] = cid_b[1:] != cid_b[:-1]
        chosen = best_order[first]

        chunk_total_ov = np.zeros(len(pts), dtype=np.float64)
        np.add.at(chunk_total_ov, ii_s[chosen], ov_s[chosen])
        fractions[sl] = chunk_total_ov / float(fiber_width_mm)
        if hit_sink is not None and chosen.size > 0:
            hit_sink.append(
                (
                    ii_s[chosen] + offset,
                    pids_s[chosen],
                    q_arc_s[chosen],
                    ov_s[chosen] / float(fiber_width_mm),
                )
            )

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


def _interpolate_on_surface_point(
    p0: np.ndarray,
    p1: np.ndarray,
    t_val: float,
    *,
    surface: HeightField,
    a_k: float,
    base_z: float,
) -> np.ndarray:
    """Evaluate an intermediate control point along segment ``(p0, p1)`` on layer ``k``."""

    pt = (1.0 - t_val) * p0 + t_val * p1
    if abs(a_k) <= 1e-12:
        return pt
    x_arr = np.asarray([pt[0]], dtype=np.float64)
    y_arr = np.asarray([pt[1]], dtype=np.float64)
    h_val = float(np.asarray(surface.height(x_arr, y_arr), dtype=np.float64)[0])
    pt[2] = base_z + a_k * (h_val - float(surface.z_reference_mm))
    if len(pt) >= 6:
        hx, hy = surface.gradient(x_arr, y_arr)
        a_deg, b_deg, c_deg = kuka_abc_for_surface(
            a_k * np.asarray(hx, dtype=np.float64),
            a_k * np.asarray(hy, dtype=np.float64),
        )
        pt[3] = float(a_deg[0])
        pt[4] = float(b_deg[0])
        pt[5] = float(c_deg[0])
    return pt


@dataclass
class _MicroEvalContext:
    """Intermediate per-path micro-segment quantities before final clipping/subdivision."""

    pts: np.ndarray
    orig_de: np.ndarray | None
    start_e: float
    depositing: np.ndarray
    dxyz: np.ndarray
    ds_3d: np.ndarray
    ds_xy: np.ndarray
    w_scales: np.ndarray
    has_width_scales: bool
    role: str
    seg_owner: np.ndarray
    t_starts: np.ndarray
    t_ends: np.ndarray
    t_mid: np.ndarray
    sub_counts: np.ndarray
    sample_xyz: np.ndarray
    sample_ds_3d: np.ndarray
    sample_t: np.ndarray
    n_s: np.ndarray
    b_s: np.ndarray
    u_min_s: np.ndarray
    u_max_s: np.ndarray
    w_eff_s: np.ndarray
    dz_s: np.ndarray
    h_perp_s: np.ndarray
    ray_res_s: np.ndarray
    curv_factor_s: np.ndarray
    dv_gross_s: np.ndarray
    fiber_frac_s: np.ndarray
    dv_fiber_s: np.ndarray


def _evaluate_path_micro_segments(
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
    fiber_ledger: _FiberSubsegmentLedger | None = None,
    ctx_id: int | None = None,
) -> _MicroEvalContext | None:
    """Stage 1: evaluate micro-segment gross resin volume and parallel fiber deduction."""

    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("resin path must be an Nx3+ coordinate array")
    n_points = len(pts)
    if n_points <= 1:
        return None

    seg_count = n_points - 1
    dxyz = np.diff(pts[:, :3], axis=0)
    ds_3d = np.linalg.norm(dxyz, axis=1)
    ds_xy = np.linalg.norm(dxyz[:, :2], axis=1)
    seg_arc_ends = np.cumsum(ds_3d)
    seg_arc_starts = seg_arc_ends - ds_3d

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

    w_r = float(config.nominal_resin_line_width_mm)
    has_width_scales = segment_width_scales is not None
    if has_width_scales:
        w_scales = np.asarray(segment_width_scales, dtype=np.float64)
        if w_scales.shape != (seg_count,) or not np.all(np.isfinite(w_scales)) or np.any(w_scales <= 0.0):
            raise ValueError("segment_width_scales must be a positive finite 1-D array matching segment count")
    else:
        w_scales = np.ones(seg_count, dtype=np.float64)
    target_widths = w_r * w_scales

    has_prev_fiber_layer = (
        config.fiber_enabled
        and layer_index > 0
        and (layer_index - 1) in set(config.fiber_layer_indices)
        and role != "brim"
    )
    explicit_fiber_geometry = (prev_fiber_table is not None) or (prev_fiber_paths_xy is not None)
    resolved_fiber_table = prev_fiber_table
    if has_prev_fiber_layer and resolved_fiber_table is None and prev_fiber_paths_xy is not None:
        resolved_fiber_table = _build_segment_table(
            _canonicalize_fiber_coverage_paths(prev_fiber_paths_xy),
            default_width_mm=float(config.fiber_line_width_mm),
        )

    use_same_layer = bool(config.deduct_adjacent_resin_overlap and same_layer_resin_table is not None and role != "brim")
    need_spatial_queries = use_same_layer or (has_prev_fiber_layer and resolved_fiber_table is not None)

    seg_owner, t_starts, t_ends, t_mid, dt_frac, sub_counts = _build_segment_breakpoints(
        pts[:, :2],
        depositing,
        ds_xy,
        target_widths,
        need_spatial_queries=need_spatial_queries,
        same_layer_resin_table=same_layer_resin_table if use_same_layer else None,
        prev_fiber_table=resolved_fiber_table if has_prev_fiber_layer else None,
        fiber_width_mm=float(config.fiber_line_width_mm),
        self_path_id=self_path_id,
    )
    total_samples = len(seg_owner)

    sample_xyz = pts[seg_owner, :3] + t_mid[:, None] * dxyz[seg_owner]
    sample_ds_3d = ds_3d[seg_owner] * dt_frac
    sample_ds_xy = ds_xy[seg_owner] * dt_frac
    sample_arc_s = seg_arc_starts[seg_owner] + t_mid * ds_3d[seg_owner]
    safe_ds3 = np.where(ds_3d[seg_owner] > _LENGTH_EPSILON_MM, ds_3d[seg_owner], 1.0)
    sample_t = np.where(
        (ds_3d[seg_owner] > _LENGTH_EPSILON_MM)[:, None],
        dxyz[seg_owner] / safe_ds3[:, None],
        np.array([1.0, 0.0, 0.0]),
    )
    ds_xy_over_3d = np.where(ds_3d[seg_owner] > _LENGTH_EPSILON_MM, ds_xy[seg_owner] / safe_ds3, 1.0)
    sample_target_w = target_widths[seg_owner]

    dz_s, h_perp_s, n_s, b_s, hx_s, hy_s, nz_s, ray_res_s = _compute_normal_thickness_and_frame(
        sample_xyz,
        sample_t,
        ds_xy_over_3d,
        layer_index=layer_index,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
    )

    if use_same_layer:
        u_min_s, u_max_s, round_edges_s = _compute_resin_owned_intervals(
            sample_xyz,
            sample_t,
            sample_b=b_s,
            sample_n=n_s,
            sample_width=sample_target_w,
            self_path_id=self_path_id,
            layer_resin_table=same_layer_resin_table,
            sample_arc_s=sample_arc_s,
            sample_seg_idx=seg_owner,
        )
    else:
        u_min_s = -0.5 * sample_target_w
        u_max_s = 0.5 * sample_target_w
        round_edges_s = np.full(total_samples, 2, dtype=np.int64)
    w_eff_s = np.maximum(0.0, u_max_s - u_min_s)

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
        gauss_k_s = (nz_s ** 4) * (a_k * a_k) * (hxx_s * hyy_s - hxy_s * hxy_s)
        single_wall_factor = 1.0 + 0.5 * kappa_t_s * h_perp_s
        fused_wall_factor = (
            1.0
            + 0.5 * (kappa_t_s + kappa_b_s) * h_perp_s
            + (1.0 / 3.0) * gauss_k_s * (h_perp_s * h_perp_s)
        )
        curv_factor_s = np.where(round_edges_s >= 2, single_wall_factor, fused_wall_factor)
        curv_factor_s = np.maximum(curv_factor_s, 0.1)
    else:
        hxx_s = hyy_s = hxy_s = None
        curv_factor_s = np.ones(total_samples, dtype=np.float64)

    dv_gross_s = bead_area_s * curv_factor_s * sample_ds_3d

    fiber_solid_area = config.fiber_solid_area_mm2
    if has_prev_fiber_layer and fiber_solid_area > 0.0:
        if resolved_fiber_table is not None:
            # Explicit previous-layer fiber geometry is reconciled globally in the
            # unified tangent-plane elementary-interval allocator so parallel, oblique,
            # and curved segments share one order-invariant geometric convention.
            fiber_frac_s = np.zeros(total_samples, dtype=np.float64)
            dv_fiber_s = np.zeros(total_samples, dtype=np.float64)
        elif (not explicit_fiber_geometry) and role == "conformal_continuous_course_fragment":
            w_f = float(config.fiber_line_width_mm)
            ov = np.maximum(0.0, np.minimum(u_max_s, 0.5 * w_f) - np.maximum(u_min_s, -0.5 * w_f))
            fiber_frac_s = ov / w_f
            a_prev = float(alpha_by_layer[layer_index - 1])
            if abs(a_prev) <= 1e-12:
                ds_fiber_prev_s = sample_ds_xy
            else:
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
            dv_fiber_s = fiber_frac_s * fiber_solid_area * ds_fiber_prev_s
        else:
            fiber_frac_s = np.zeros(total_samples, dtype=np.float64)
            dv_fiber_s = np.zeros(total_samples, dtype=np.float64)
    else:
        fiber_frac_s = np.zeros(total_samples, dtype=np.float64)
        dv_fiber_s = np.zeros(total_samples, dtype=np.float64)

    return _MicroEvalContext(
        pts=pts,
        orig_de=orig_de,
        start_e=start_e,
        depositing=depositing,
        dxyz=dxyz,
        ds_3d=ds_3d,
        ds_xy=ds_xy,
        w_scales=w_scales,
        has_width_scales=has_width_scales,
        role=role,
        seg_owner=seg_owner,
        t_starts=t_starts,
        t_ends=t_ends,
        t_mid=t_mid,
        sub_counts=sub_counts,
        sample_xyz=sample_xyz,
        sample_ds_3d=sample_ds_3d,
        sample_t=sample_t,
        n_s=n_s,
        b_s=b_s,
        u_min_s=u_min_s,
        u_max_s=u_max_s,
        w_eff_s=w_eff_s,
        dz_s=dz_s,
        h_perp_s=h_perp_s,
        ray_res_s=ray_res_s,
        curv_factor_s=curv_factor_s,
        dv_gross_s=dv_gross_s,
        fiber_frac_s=fiber_frac_s,
        dv_fiber_s=dv_fiber_s,
    )


@dataclass
class _FiberSubsegmentLedger:
    """Exact per-fiber-micro-span volume ledger with per-source credit provenance."""

    f_mid_xyz: np.ndarray
    f_len_3d: np.ndarray
    f_vol_m: np.ndarray
    f_xy_u: np.ndarray
    f_xy_n: np.ndarray
    f_path_id: np.ndarray
    f_arc_start: np.ndarray
    f_arc_end: np.ndarray
    path_sub_ranges: dict[int, tuple[int, int]]
    stage1_deducted_vol: np.ndarray
    stage1_entries: list[list[tuple[int, int, float]]]

    def record_stage1_hits(
        self,
        hits: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        ds_fiber_prev_s: np.ndarray,
        fiber_solid_area: float,
        active_mask: np.ndarray,
        ctx_id: int | None = None,
    ) -> None:
        """Distribute exact Stage 1 deducted volume over each hit fiber span's arc interval."""
        if not hits or fiber_solid_area <= 0.0:
            return
        s_idx_all = np.concatenate([h[0] for h in hits])
        pid_all = np.concatenate([h[1] for h in hits])
        q_arc_all = np.concatenate([h[2] for h in hits])
        w_frac_all = np.concatenate([h[3] for h in hits])
        keep = active_mask[s_idx_all] & (w_frac_all > 1e-12)
        if not np.any(keep):
            return
        s_idx_all = s_idx_all[keep]
        pid_all = pid_all[keep]
        q_arc_all = q_arc_all[keep]
        w_frac_all = w_frac_all[keep]
        spans = ds_fiber_prev_s[s_idx_all]
        vols = w_frac_all * float(fiber_solid_area) * spans

        # Group by fiber path_id so searchsorted operates on a single sorted arc axis.
        order = np.argsort(pid_all, kind="mergesort")
        s_idx_s = s_idx_all[order]
        pid_s = pid_all[order]
        q_s = q_arc_all[order]
        sp_s = spans[order]
        vol_s = vols[order]
        splits = np.flatnonzero(np.diff(pid_s) != 0) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(pid_s)]

        for g_s, g_e in zip(starts.tolist(), ends.tolist()):
            pid = int(pid_s[g_s])
            rng = self.path_sub_ranges.get(pid)
            if rng is None:
                continue
            sub_lo, sub_hi = rng
            a_arr = self.f_arc_start[sub_lo:sub_hi]
            b_arr = self.f_arc_end[sub_lo:sub_hi]
            n_sub = sub_hi - sub_lo
            if n_sub <= 0:
                continue
            path_min = float(a_arr[0])
            path_max = float(b_arr[-1])
            rs_g = s_idx_s[g_s:g_e]
            q_g = q_s[g_s:g_e]
            half_sp = 0.5 * np.maximum(sp_s[g_s:g_e], 1e-6)
            v_g = vol_s[g_s:g_e]
            lo_arc = np.clip(q_g - half_sp, path_min, path_max)
            hi_arc = np.clip(q_g + half_sp, path_min, path_max)
            i0 = np.clip(np.searchsorted(b_arr, lo_arc, side="right"), 0, n_sub - 1)
            i1 = np.clip(np.searchsorted(a_arr, hi_arc, side="left") - 1, 0, n_sub - 1)
            for r_s_idx, idx_lo, idx_hi, al, ah, vv in zip(
                rs_g.tolist(), i0.tolist(), i1.tolist(), lo_arc.tolist(), hi_arc.tolist(), v_g.tolist()
            ):
                if idx_hi < idx_lo:
                    idx_hi = idx_lo
                if idx_lo == idx_hi:
                    g_idx = sub_lo + idx_lo
                    self.stage1_deducted_vol[g_idx] += vv
                    if ctx_id is not None:
                        self.stage1_entries[g_idx].append((ctx_id, int(r_s_idx), float(vv)))
                    continue
                ovs = np.maximum(
                    0.0,
                    np.minimum(b_arr[idx_lo : idx_hi + 1], ah)
                    - np.maximum(a_arr[idx_lo : idx_hi + 1], al),
                )
                ov_tot = float(np.sum(ovs))
                if ov_tot > 1e-12:
                    for rel_k, ov_v in enumerate(ovs.tolist()):
                        if ov_v <= 0.0:
                            continue
                        share = vv * (ov_v / ov_tot)
                        g_idx = sub_lo + idx_lo + rel_k
                        self.stage1_deducted_vol[g_idx] += share
                        if ctx_id is not None:
                            self.stage1_entries[g_idx].append((ctx_id, int(r_s_idx), float(share)))
                else:
                    g_idx = sub_lo + idx_lo
                    self.stage1_deducted_vol[g_idx] += vv
                    if ctx_id is not None:
                        self.stage1_entries[g_idx].append((ctx_id, int(r_s_idx), float(vv)))


def _build_fiber_subsegment_ledger(
    prev_fiber_table: _SegmentTable,
    *,
    fiber_solid_area: float,
    step_mm: float = 0.5,
) -> _FiberSubsegmentLedger:
    """Discretize previous-layer fiber segments into <= step_mm micro-spans with arc indexing."""
    f_counts = np.maximum(1, np.ceil(prev_fiber_table.seg_len / float(step_mm)).astype(np.int64))
    f_owner = np.repeat(np.arange(len(prev_fiber_table.seg_len), dtype=np.int64), f_counts)
    f_ends = np.cumsum(f_counts)
    f_starts = f_ends - f_counts
    f_local = np.arange(len(f_owner), dtype=np.float64) - np.repeat(f_starts, f_counts)
    rep_counts = np.repeat(f_counts.astype(np.float64), f_counts)
    f_t0 = f_local / rep_counts
    f_t1 = (f_local + 1.0) / rep_counts
    f_tmid = 0.5 * (f_t0 + f_t1)
    f_mid_xyz = prev_fiber_table.seg_a[f_owner] + f_tmid[:, None] * prev_fiber_table.seg_ab[f_owner]
    f_len_3d = prev_fiber_table.seg_len[f_owner] / rep_counts
    f_vol_m = float(fiber_solid_area) * f_len_3d
    f_u_raw = prev_fiber_table.seg_unit[f_owner, :2]
    f_un = np.linalg.norm(f_u_raw, axis=1, keepdims=True)
    f_xy_u = np.where(f_un > 1e-12, f_u_raw / np.maximum(f_un, 1e-12), np.array([1.0, 0.0]))
    f_xy_n = np.column_stack((-f_xy_u[:, 1], f_xy_u[:, 0]))
    f_path_id = prev_fiber_table.seg_path_id[f_owner]
    f_arc_start = prev_fiber_table.seg_arc_start[f_owner] + f_t0 * prev_fiber_table.seg_len[f_owner]
    f_arc_end = prev_fiber_table.seg_arc_start[f_owner] + f_t1 * prev_fiber_table.seg_len[f_owner]

    path_sub_ranges: dict[int, tuple[int, int]] = {}
    if len(f_path_id) > 0:
        splits = np.flatnonzero(np.diff(f_path_id) != 0) + 1
        p_starts = np.r_[0, splits]
        p_ends = np.r_[splits, len(f_path_id)]
        for ps, pe in zip(p_starts.tolist(), p_ends.tolist()):
            path_sub_ranges[int(f_path_id[ps])] = (ps, pe)

    n_f = len(f_owner)
    return _FiberSubsegmentLedger(
        f_mid_xyz=f_mid_xyz,
        f_len_3d=f_len_3d,
        f_vol_m=f_vol_m,
        f_xy_u=f_xy_u,
        f_xy_n=f_xy_n,
        f_path_id=f_path_id,
        f_arc_start=f_arc_start,
        f_arc_end=f_arc_end,
        path_sub_ranges=path_sub_ranges,
        stage1_deducted_vol=np.zeros(n_f, dtype=np.float64),
        stage1_entries=[[] for _ in range(n_f)],
    )


def _clip_linear_interval_vec(
    v_lo: np.ndarray,
    v_hi: np.ndarray,
    x0: np.ndarray,
    c: np.ndarray,
    bound_lo: float | np.ndarray,
    bound_hi: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytically clip [v_lo, v_hi] against bound_lo <= x0 + c * v <= bound_hi."""
    eps = 1e-12
    pos = c > eps
    neg = c < -eps
    zero = ~(pos | neg)
    safe_c = np.where(zero, 1.0, c)
    t1 = (bound_lo - x0) / safe_c
    t2 = (bound_hi - x0) / safe_c
    c_lo = np.where(pos, t1, np.where(neg, t2, -np.inf))
    c_hi = np.where(pos, t2, np.where(neg, t1, np.inf))
    zero_bad = zero & ((x0 < bound_lo - 1e-7) | (x0 > bound_hi + 1e-7))
    out_lo = np.where(zero_bad, 1.0, np.maximum(v_lo, c_lo))
    out_hi = np.where(zero_bad, -1.0, np.minimum(v_hi, c_hi))
    return out_lo, out_hi


def _clip_disk_interval_vec(
    half_wf: float,
    fxy: np.ndarray,
    fn: np.ndarray,
    center: np.ndarray,
    radius: np.ndarray,
    enabled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytically intersect segment fxy + v*fn (|v| <= half_wf) with disk (center, radius)."""
    dc = fxy - center
    bq = dc[:, 0] * fn[:, 0] + dc[:, 1] * fn[:, 1]
    cq = (dc[:, 0] * dc[:, 0] + dc[:, 1] * dc[:, 1]) - (radius + 1e-12) ** 2
    disc = bq * bq - cq
    ok = enabled & (disc > 0.0)
    sq = np.sqrt(np.maximum(disc, 0.0))
    d_lo = np.where(ok, np.maximum(-half_wf, -bq - sq), 1.0)
    d_hi = np.where(ok, np.minimum(half_wf, -bq + sq), -1.0)
    return d_lo, d_hi


def _union_1d_interval_length(intervals: list[tuple[float, float]]) -> float:
    """Exact total length of the union of 1-D closed intervals."""
    if not intervals:
        return 0.0
    if len(intervals) == 1:
        return max(0.0, intervals[0][1] - intervals[0][0])
    intervals.sort(key=lambda pair: pair[0])
    total = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            if hi > cur_hi:
                cur_hi = hi
        else:
            total += max(0.0, cur_hi - cur_lo)
            cur_lo, cur_hi = lo, hi
    total += max(0.0, cur_hi - cur_lo)
    return total


def _refund_stage1_entries(
    contexts: list[_MicroEvalContext | None],
    entries: list[tuple[int, int, float]],
    ref_vol: float,
) -> float:
    """Refund excess Stage 1 deduction strictly back to its exact recorded source credits."""
    if ref_vol <= 1e-12 or not entries:
        return 0.0
    entry_sum = sum(v for _, _, v in entries)
    if entry_sum <= 1e-12:
        return 0.0
    take = min(ref_vol, entry_sum)
    refunded = 0.0
    for cid, lidx, credited in entries:
        ctx = contexts[cid]
        if ctx is None or credited <= 0.0:
            continue
        delta = take * (credited / entry_sum)
        cur = float(ctx.dv_fiber_s[lidx])
        actual = min(cur, delta)
        ctx.dv_fiber_s[lidx] = max(0.0, cur - actual)
        refunded += actual
    return refunded


def _clip_tangent_disk_interval_vec(
    half_wf: float,
    f_xyz: np.ndarray,
    f_b: np.ndarray,
    center_xyz: np.ndarray,
    r_t: np.ndarray,
    r_b: np.ndarray,
    radius: np.ndarray,
    enabled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytically intersect f_xyz + v*f_b (|v| <= half_wf) with disk in resin tangent plane (r_t, r_b)."""

    dc0 = f_xyz[:, 0] - center_xyz[:, 0]
    dc1 = f_xyz[:, 1] - center_xyz[:, 1]
    dc2 = f_xyz[:, 2] - center_xyz[:, 2]
    rt0, rt1, rt2 = r_t[:, 0], r_t[:, 1], r_t[:, 2]
    rb0, rb1, rb2 = r_b[:, 0], r_b[:, 1], r_b[:, 2]
    fb0, fb1, fb2 = f_b[:, 0], f_b[:, 1], f_b[:, 2]
    x0 = dc0 * rt0 + dc1 * rt1 + dc2 * rt2
    y0 = dc0 * rb0 + dc1 * rb1 + dc2 * rb2
    cx = fb0 * rt0 + fb1 * rt1 + fb2 * rt2
    cy = fb0 * rb0 + fb1 * rb1 + fb2 * rb2

    a_q = cx * cx + cy * cy
    b_q = x0 * cx + y0 * cy
    c_q = (x0 * x0 + y0 * y0) - (radius + 1e-12) ** 2

    deg = a_q <= 1e-12
    safe_a = np.where(deg, 1.0, a_q)
    disc = b_q * b_q - safe_a * c_q
    ok_quad = enabled & (~deg) & (disc > 0.0)
    sq = np.sqrt(np.maximum(disc, 0.0))
    q_lo = np.maximum(-half_wf, (-b_q - sq) / safe_a)
    q_hi = np.minimum(half_wf, (-b_q + sq) / safe_a)

    ok_deg = enabled & deg & (c_q <= 0.0)
    d_lo = np.where(ok_quad, q_lo, np.where(ok_deg, -half_wf, 1.0))
    d_hi = np.where(ok_quad, q_hi, np.where(ok_deg, half_wf, -1.0))
    return d_lo, d_hi


def _build_fiber_spans_aligned_to_resin(
    prev_fiber_table: _SegmentTable,
    *,
    resin_endpoints_xy: np.ndarray,
    fiber_solid_area: float,
    pad_mm: float,
    max_step_mm: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Discretize previous-layer fiber segments into <= max_step_mm spans split symmetrically at resin ends.

    Returns ``(f_a_xyz, f_b_xyz, f_unit_3d, f_len_3d, f_vol)`` invariant under fiber reversal.
    """

    n_seg = len(prev_fiber_table.seg_len)
    if n_seg == 0:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        return empty3, empty3, empty3, empty1, empty1

    has_re = len(resin_endpoints_xy) > 0
    re_x = np.ascontiguousarray(resin_endpoints_xy[:, 0]) if has_re else None
    re_y = np.ascontiguousarray(resin_endpoints_xy[:, 1]) if has_re else None
    fa_parts: list[np.ndarray] = []
    fb_parts: list[np.ndarray] = []
    fu_parts: list[np.ndarray] = []
    fl_parts: list[np.ndarray] = []
    seg_lens = prev_fiber_table.seg_len.tolist()
    bmin_x_all = prev_fiber_table.bbox_min_xy[:, 0].tolist()
    bmin_y_all = prev_fiber_table.bbox_min_xy[:, 1].tolist()
    bmax_x_all = prev_fiber_table.bbox_max_xy[:, 0].tolist()
    bmax_y_all = prev_fiber_table.bbox_max_xy[:, 1].tolist()
    inv_max_step = 1.0 / float(max_step_mm)
    lin_cache: dict[int, np.ndarray] = {}

    for s in range(n_seg):
        seg_len = seg_lens[s]
        if seg_len <= _LENGTH_EPSILON_MM:
            continue
        p0 = prev_fiber_table.seg_a[s]
        ab = prev_fiber_table.seg_ab[s]
        u3 = prev_fiber_table.seg_unit[s]
        n_u = max(1, int(math.ceil(seg_len * inv_max_step)))
        extra_t: list[np.ndarray] = []
        if has_re:
            abx = float(ab[0])
            aby = float(ab[1])
            l_xy = math.hypot(abx, aby)
            if l_xy > 1e-9:
                inv_lxy = 1.0 / l_xy
                ux, uy = abx * inv_lxy, aby * inv_lxy
                near = (
                    (re_x >= bmin_x_all[s] - pad_mm)
                    & (re_x <= bmax_x_all[s] + pad_mm)
                    & (re_y >= bmin_y_all[s] - pad_mm)
                    & (re_y <= bmax_y_all[s] + pad_mm)
                )
                if np.any(near):
                    rx = re_x[near] - float(p0[0])
                    ry = re_y[near] - float(p0[1])
                    t_proj = (rx * ux + ry * uy) * inv_lxy
                    d_lat = np.abs(rx * (-uy) + ry * ux)
                    keep = (t_proj > 1e-5) & (t_proj < 1.0 - 1e-5) & (d_lat <= pad_mm)
                    if np.any(keep):
                        extra_t.append(t_proj[keep])
        base_g = lin_cache.get(n_u)
        if base_g is None:
            base_g = np.linspace(0.0, 1.0, n_u + 1, dtype=np.float64)
            lin_cache[n_u] = base_g
        if extra_t:
            raw_t = np.concatenate([base_g, *extra_t])
            min_dt = min(1e-4, 1e-3 / max(seg_len, 1.0))
            grid = _merge_sorted_t_symmetric(raw_t, min_dt)
        else:
            grid = base_g
        pts_g = p0[None, :] + grid[:, None] * ab[None, :]
        fa_parts.append(pts_g[:-1])
        fb_parts.append(pts_g[1:])
        k = len(grid) - 1
        fu_parts.append(np.broadcast_to(u3, (k, 3)).copy())
        fl_parts.append(np.diff(grid) * seg_len)

    if not fa_parts:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        return empty3, empty3, empty3, empty1, empty1

    f_a = np.vstack(fa_parts)
    f_b = np.vstack(fb_parts)
    f_u = np.vstack(fu_parts)
    f_len = np.concatenate(fl_parts)
    f_vol = float(fiber_solid_area) * f_len
    return f_a, f_b, f_u, f_len, f_vol


_GL3_T = np.array(
    [0.5 * (1.0 - math.sqrt(3.0 / 5.0)), 0.5, 0.5 * (1.0 + math.sqrt(3.0 / 5.0))],
    dtype=np.float64,
)
_GL3_W = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=np.float64)


def _fiber_tangent_lateral_vectors(
    pts_xyz: np.ndarray,
    unit_t: np.ndarray,
    *,
    surface: HeightField | None,
    alpha_prev: float,
) -> np.ndarray:
    """Compute unit lateral vectors b_f = normalize(n_f x t_f) in the fiber's surface tangent plane."""

    n_pts = len(pts_xyz)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.float64)
    tx, ty, tz = unit_t[:, 0], unit_t[:, 1], unit_t[:, 2]
    if surface is None or abs(alpha_prev) <= 1e-12:
        bx = -ty
        by = tx
        b_norm = np.sqrt(bx * bx + by * by)
        good = b_norm > 1e-12
        inv = np.where(good, 1.0 / np.where(good, b_norm, 1.0), 0.0)
        out = np.zeros((n_pts, 3), dtype=np.float64)
        out[:, 0] = np.where(good, bx * inv, 0.0)
        out[:, 1] = np.where(good, by * inv, 1.0)
        return out
    hx, hy = surface.gradient(pts_xyz[:, 0], pts_xyz[:, 1])
    gx = alpha_prev * np.asarray(hx, dtype=np.float64)
    gy = alpha_prev * np.asarray(hy, dtype=np.float64)
    nz = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)
    nx = -gx * nz
    ny = -gy * nz
    bx = ny * tz - nz * ty
    by = nz * tx - nx * tz
    bz = nx * ty - ny * tx
    b_norm = np.sqrt(bx * bx + by * by + bz * bz)
    b_good = b_norm > 1e-12
    b_inv = np.where(b_good, 1.0 / np.where(b_good, b_norm, 1.0), 0.0)
    out = np.empty((n_pts, 3), dtype=np.float64)
    if b_good.all():
        out[:, 0] = bx * b_inv
        out[:, 1] = by * b_inv
        out[:, 2] = bz * b_inv
        return out
    fb_x = -ty
    fb_y = tx
    fb_norm = np.sqrt(fb_x * fb_x + fb_y * fb_y)
    fb_good = fb_norm > 1e-12
    fb_inv = np.where(fb_good, 1.0 / np.where(fb_good, fb_norm, 1.0), 0.0)
    out[:, 0] = np.where(b_good, bx * b_inv, np.where(fb_good, fb_x * fb_inv, 0.0))
    out[:, 1] = np.where(b_good, by * b_inv, np.where(fb_good, fb_y * fb_inv, 1.0))
    out[:, 2] = np.where(b_good, bz * b_inv, 0.0)
    return out


def _allocate_fiber_volumes_by_elementary_intervals(
    contexts: list[_MicroEvalContext | None],
    *,
    prev_fiber_table: _SegmentTable,
    config: DynamicResinExtrusionConfig,
    surface: HeightField | None = None,
    alpha_prev: float = 0.0,
    layer_index: int = 0,
) -> dict[str, object]:
    """Unified, order-invariant tangent-plane fiber volume allocator via elementary interval partitioning.

    For every previous-layer fiber micro-span (split symmetrically at nearby overhead
    resin boundaries and integrated with 3-point Gauss-Legendre plus adaptive bisection
    across boundary transitions):
    1. Analytically clips the fiber transverse ribbon ``[-W_F/2, +W_F/2]`` in each
       overhead non-brim resin micro-segment's 3-D surface tangent plane (using
       flat-capped depositing runs with rounded joint disks enabled ONLY at interior
       non-collinear physical corners, never extending beyond open free endpoints).
    2. Partitions ``[-W_F/2, +W_F/2]`` into disjoint elementary sub-intervals ``I_q``:
       - ``|S_q| == 0``: true uncovered fiber volume.
       - ``|S_q| == 1``: **hard exclusive ownership** assigned strictly to that single
         resin micro-segment (never transferred to neighbors, so true local capacity
         shortfalls always trigger Stage 2 rejection).
       - ``|S_q| >= 2``: shared overlap bucket (e.g., 60° junctions / frame crossings),
         allocated symmetrically strictly inside ``S_q`` using static geometric weights.
         If a shared bucket exhausts all members' headroom, the exact shortfall is both
         recorded in ``unallocated_fiber_volume_mm3`` / ``capacity_shortfall_events``
         and written proportionally to ``dv_fiber_s`` so Stage 2 rejects it cleanly.
    """

    fiber_solid_area = config.fiber_solid_area_mm2
    fiber_w = float(config.fiber_line_width_mm)
    empty_audit: dict[str, object] = {
        "uncovered_mm3": 0.0,
        "exclusive_mm3": 0.0,
        "shared_mm3": 0.0,
        "shared_demand_mm3": 0.0,
        "unallocated_mm3": 0.0,
        "exclusive_shortfall_mm3": 0.0,
        "shared_unallocated_mm3": 0.0,
        "total_shortfall_mm3": 0.0,
        "maxflow_invoked_count": 0,
        "maxflow_augmented_mm3": 0.0,
        "refunded_mm3": 0.0,
        "allocated_mm3": 0.0,
        "capacity_shortfall_events": [],
    }
    if fiber_solid_area <= 0.0 or fiber_w <= 0.0:
        return empty_audit

    # 1. Collect active overhead non-brim resin micro-segments and independent physical-corner disks.
    #    Each interior non-collinear physical corner owns a single joint disk whose covered
    #    outer-sector volume is shared symmetrically across all micro-segments within ``r_cap``
    #    of the corner vertex (eliminating sub-millimetre sliver spikes at subdivided corners).
    r_ctx_id: list[np.ndarray] = []
    r_local_idx: list[np.ndarray] = []
    r_a_xyz_list: list[np.ndarray] = []
    r_b_xyz_list: list[np.ndarray] = []
    r_t_vec_list: list[np.ndarray] = []
    r_b_vec_list: list[np.ndarray] = []
    r_umin_list: list[np.ndarray] = []
    r_umax_list: list[np.ndarray] = []
    r_gross_list: list[np.ndarray] = []
    r_ds_list: list[np.ndarray] = []
    resin_boundary_pts_xy: list[np.ndarray] = []

    corner_center_list: list[np.ndarray] = []
    corner_t_list: list[np.ndarray] = []
    corner_b_list: list[np.ndarray] = []
    corner_rad_list: list[float] = []
    corner_members_list: list[tuple[int, ...]] = []
    # Optional free-end half-plane clips per corner: list of (origin_xyz, inward_unit_xyz)
    corner_free_clips: list[list[tuple[np.ndarray, np.ndarray]]] = []

    resin_global_offset = 0
    for cid, ctx in enumerate(contexts):
        if ctx is None or ctx.role == "brim":
            continue
        act_idx = np.flatnonzero(ctx.depositing[ctx.seg_owner] & (ctx.sample_ds_3d > _LENGTH_EPSILON_MM))
        if act_idx.size == 0:
            continue
        seg_count = len(ctx.pts) - 1
        is_closed = (
            math.hypot(
                float(ctx.pts[0, 0] - ctx.pts[-1, 0]),
                float(ctx.pts[0, 1] - ctx.pts[-1, 1]),
            )
            <= 1e-4
        )
        seg_u_xy = np.where(
            ctx.ds_xy[:, None] > 1e-9,
            ctx.dxyz[:, :2] / np.maximum(ctx.ds_xy[:, None], 1e-9),
            np.array([1.0, 0.0]),
        )
        is_phys_corner = np.zeros(seg_count + 1, dtype=bool)
        is_free_vertex = np.zeros(seg_count + 1, dtype=bool)
        for v_i in range(seg_count + 1):
            prev_s = (v_i - 1) if v_i > 0 else ((seg_count - 1) if is_closed else None)
            next_s = v_i if v_i < seg_count else (0 if is_closed else None)
            prev_dep = (prev_s is not None) and bool(ctx.depositing[prev_s]) and float(ctx.ds_xy[prev_s]) > 1e-9
            next_dep = (next_s is not None) and bool(ctx.depositing[next_s]) and float(ctx.ds_xy[next_s]) > 1e-9
            if prev_dep and next_dep:
                cos_ang = float(np.clip(np.dot(seg_u_xy[prev_s], seg_u_xy[next_s]), -1.0, 1.0))  # type: ignore[index]
                if math.acos(cos_ang) > 1e-3:
                    is_phys_corner[v_i] = True
            elif prev_dep or next_dep:
                is_free_vertex[v_i] = True

        so = ctx.seg_owner[act_idx]
        p0_xyz = ctx.pts[so, :3] + ctx.t_starts[act_idx, None] * ctx.dxyz[so, :3]
        p1_xyz = ctx.pts[so, :3] + ctx.t_ends[act_idx, None] * ctx.dxyz[so, :3]

        # Build lookup from original segment index -> local positions inside act_idx.
        act_by_seg: dict[int, list[int]] = {}
        for loc_pos, orig_s in enumerate(so.tolist()):
            act_by_seg.setdefault(orig_s, []).append(loc_pos)

        # Register one corner disk per interior non-collinear physical corner (avoid duplicating closed seam).
        max_v = seg_count if is_closed else (seg_count + 1)
        for v_i in range(max_v):
            if not bool(is_phys_corner[v_i]):
                continue
            prev_s = (v_i - 1) if v_i > 0 else (seg_count - 1)
            next_s = v_i if v_i < seg_count else 0
            in_locs = act_by_seg.get(prev_s, [])
            out_locs = act_by_seg.get(next_s, [])
            if not in_locs or not out_locs:
                continue
            in_end_loc = in_locs[-1]
            out_start_loc = out_locs[0]
            in_ai = int(act_idx[in_end_loc])
            out_ai = int(act_idx[out_start_loc])
            b_in = ctx.b_s[in_ai]
            b_in_n = float(np.linalg.norm(b_in))
            b_in_u = (b_in / b_in_n) if b_in_n > 1e-12 else np.array([0.0, 1.0, 0.0])
            b_out = ctx.b_s[out_ai]
            b_out_n = float(np.linalg.norm(b_out))
            b_out_u = (b_out / b_out_n) if b_out_n > 1e-12 else np.array([0.0, 1.0, 0.0])
            umid_in = 0.5 * float(ctx.u_min_s[in_ai] + ctx.u_max_s[in_ai])
            umid_out = 0.5 * float(ctx.u_min_s[out_ai] + ctx.u_max_s[out_ai])
            rcap_in = 0.5 * max(0.0, float(ctx.u_max_s[in_ai] - ctx.u_min_s[in_ai]))
            rcap_out = 0.5 * max(0.0, float(ctx.u_max_s[out_ai] - ctx.u_min_s[out_ai]))
            c_rad = max(rcap_in, rcap_out)
            if c_rad <= 1e-6:
                continue
            c_xyz = 0.5 * (
                (ctx.pts[v_i, :3] + umid_in * b_in_u)
                + (ctx.pts[v_i, :3] + umid_out * b_out_u)
            )
            t_in = ctx.sample_t[in_ai]
            t_in_n = float(np.linalg.norm(t_in))
            c_t = (t_in / t_in_n) if t_in_n > 1e-12 else np.array([1.0, 0.0, 0.0])
            # Collect all active micro-segments within c_rad arc distance of vertex v_i on both incident legs.
            reach = max(c_rad, 0.5)
            members: list[int] = []
            prev_len = float(ctx.ds_3d[prev_s])
            for lp in in_locs:
                ai = int(act_idx[lp])
                dist_to_v = (1.0 - float(ctx.t_mid[ai])) * prev_len
                if dist_to_v <= reach + 1e-6 or lp == in_end_loc:
                    members.append(resin_global_offset + lp)
            next_len = float(ctx.ds_3d[next_s])
            for lp in out_locs:
                ai = int(act_idx[lp])
                dist_to_v = float(ctx.t_mid[ai]) * next_len
                if dist_to_v <= reach + 1e-6 or lp == out_start_loc:
                    members.append(resin_global_offset + lp)
            clips: list[tuple[np.ndarray, np.ndarray]] = []
            if (not is_closed) and bool(is_free_vertex[prev_s]):
                u_in_dir = ctx.dxyz[prev_s, :3] / max(prev_len, 1e-12)
                clips.append((ctx.pts[prev_s, :3].copy(), u_in_dir))
            if (not is_closed) and bool(is_free_vertex[next_s + 1]):
                u_out_inward = -ctx.dxyz[next_s, :3] / max(next_len, 1e-12)
                clips.append((ctx.pts[next_s + 1, :3].copy(), u_out_inward))
            corner_center_list.append(c_xyz)
            corner_t_list.append(c_t)
            corner_b_list.append(b_in_u)
            corner_rad_list.append(c_rad)
            corner_members_list.append(tuple(sorted(set(members))))
            corner_free_clips.append(clips)

        key_v = is_free_vertex | is_phys_corner
        if np.any(key_v):
            resin_boundary_pts_xy.append(ctx.pts[key_v, :2])
        if len(act_idx) > 1:
            du_min = np.abs(np.diff(ctx.u_min_s[act_idx]))
            du_max = np.abs(np.diff(ctx.u_max_s[act_idx]))
            w_jump = np.flatnonzero((du_min > 1e-3) | (du_max > 1e-3))
            if w_jump.size > 0:
                resin_boundary_pts_xy.append(p1_xyz[w_jump, :2])

        r_ctx_id.append(np.full(len(act_idx), cid, dtype=np.int64))
        r_local_idx.append(act_idx)
        r_a_xyz_list.append(p0_xyz)
        r_b_xyz_list.append(p1_xyz)
        r_t_vec_list.append(ctx.sample_t[act_idx])
        r_b_vec_list.append(ctx.b_s[act_idx])
        r_umin_list.append(ctx.u_min_s[act_idx])
        r_umax_list.append(ctx.u_max_s[act_idx])
        r_gross_list.append(ctx.dv_gross_s[act_idx])
        r_ds_list.append(ctx.sample_ds_3d[act_idx])
        resin_global_offset += len(act_idx)

    if not r_ctx_id:
        total_f_vol = float(np.sum(prev_fiber_table.seg_len) * fiber_solid_area)
        return {**empty_audit, "uncovered_mm3": total_f_vol}

    r_cid = np.concatenate(r_ctx_id)
    r_lidx = np.concatenate(r_local_idx)
    r_a = np.vstack(r_a_xyz_list)
    r_b = np.vstack(r_b_xyz_list)
    r_ab = r_b - r_a
    r_len2 = np.sum(r_ab * r_ab, axis=1)
    r_len = np.sqrt(np.maximum(r_len2, 0.0))
    r_t = np.where(r_len[:, None] > 1e-12, r_ab / np.maximum(r_len[:, None], 1e-12), np.vstack(r_t_vec_list))
    r_bvec = np.vstack(r_b_vec_list)
    r_bn = np.linalg.norm(r_bvec, axis=1, keepdims=True)
    r_bu = np.where(r_bn > 1e-12, r_bvec / np.maximum(r_bn, 1e-12), np.array([0.0, 1.0, 0.0]))
    r_umin = np.concatenate(r_umin_list)
    r_umax = np.concatenate(r_umax_list)
    r_gross = np.concatenate(r_gross_list)
    r_ds = np.concatenate(r_ds_list)
    r_bmin_xy = np.minimum(r_a[:, :2], r_b[:, :2])
    r_bmax_xy = np.maximum(r_a[:, :2], r_b[:, :2])
    n_resin = len(r_cid)

    n_corners = len(corner_center_list)
    if n_corners > 0:
        c_center = np.vstack(corner_center_list)
        c_t_arr = np.vstack(corner_t_list)
        c_b_arr = np.vstack(corner_b_list)
        c_rad_arr = np.asarray(corner_rad_list, dtype=np.float64)
        c_en_all = np.ones(n_corners, dtype=bool)
    else:
        c_center = np.zeros((0, 3), dtype=np.float64)
        c_t_arr = np.zeros((0, 3), dtype=np.float64)
        c_b_arr = np.zeros((0, 3), dtype=np.float64)
        c_rad_arr = np.zeros(0, dtype=np.float64)
        c_en_all = np.zeros(0, dtype=bool)

    half_wf = 0.5 * fiber_w
    max_r_half = float(np.max(np.maximum(np.abs(r_umin), np.abs(r_umax))))
    pad = max_r_half + half_wf + 0.35

    resin_ep_xy = (
        np.vstack(resin_boundary_pts_xy) if resin_boundary_pts_xy else np.zeros((0, 2), dtype=np.float64)
    )
    f_a_all, f_b_all, f_u_all, f_len_all, f_vol_all = _build_fiber_spans_aligned_to_resin(
        prev_fiber_table,
        resin_endpoints_xy=resin_ep_xy,
        fiber_solid_area=fiber_solid_area,
        pad_mm=pad,
        max_step_mm=0.5,
    )
    n_spans = len(f_len_all)
    if n_spans == 0:
        return empty_audit

    excl_vol = np.zeros(n_resin, dtype=np.float64)
    shared_buckets: dict[frozenset[int], float] = {}
    shared_bucket_xyz: dict[frozenset[int], np.ndarray] = {}
    uncovered_total = 0.0

    # Pre-split contiguous 1-D arrays so hot-path clipping avoids strided slicing
    # and repeatedly filtering zero-length micro-segments.
    valid_r_all = r_len2 > 1e-18
    r_bmin_x = np.ascontiguousarray(r_bmin_xy[:, 0])
    r_bmin_y = np.ascontiguousarray(r_bmin_xy[:, 1])
    r_bmax_x = np.ascontiguousarray(np.where(valid_r_all, r_bmax_xy[:, 0], -np.inf))
    r_bmax_y = np.ascontiguousarray(r_bmax_xy[:, 1])
    r_ax = np.ascontiguousarray(r_a[:, 0])
    r_ay = np.ascontiguousarray(r_a[:, 1])
    r_az = np.ascontiguousarray(r_a[:, 2])
    r_tx = np.ascontiguousarray(r_t[:, 0])
    r_ty = np.ascontiguousarray(r_t[:, 1])
    r_tz = np.ascontiguousarray(r_t[:, 2])
    r_bux = np.ascontiguousarray(r_bu[:, 0])
    r_buy = np.ascontiguousarray(r_bu[:, 1])
    r_buz = np.ascontiguousarray(r_bu[:, 2])
    r_len_hi = r_len + 1e-12
    r_umin_lo = r_umin - 1e-12
    r_umax_hi = r_umax + 1e-12

    if n_corners > 0:
        c_cx = np.ascontiguousarray(c_center[:, 0])
        c_cy = np.ascontiguousarray(c_center[:, 1])
        c_xmin = c_cx - c_rad_arr
        c_xmax = c_cx + c_rad_arr
        c_ymin = c_cy - c_rad_arr
        c_ymax = c_cy + c_rad_arr
        c_pad_r = c_rad_arr + half_wf + 0.1
    else:
        c_cx = c_cy = c_xmin = c_xmax = c_ymin = c_ymax = c_pad_r = None

    # Sort valid resin micro-segments and corners by min-X for exact O(log N)
    # zero-copy slice culling via max_dx, while preserving original entity IDs.
    r_valid_ids = np.flatnonzero(valid_r_all)
    if r_valid_ids.size > 0:
        r_x_order = r_valid_ids[np.argsort(r_bmin_x[r_valid_ids], kind="mergesort")]
        rs_orig_id = r_x_order
        rs_bmin_x = np.ascontiguousarray(r_bmin_x[r_x_order])
        rs_bmax_x = np.ascontiguousarray(r_bmax_x[r_x_order])
        rs_bmin_y = np.ascontiguousarray(r_bmin_y[r_x_order])
        rs_bmax_y = np.ascontiguousarray(r_bmax_y[r_x_order])
        rs_bmin_x_pad = rs_bmin_x - pad
        rs_bmax_x_pad = rs_bmax_x + pad
        rs_bmin_y_pad = rs_bmin_y - pad
        rs_bmax_y_pad = rs_bmax_y + pad
        rs_max_dx = float(np.max(rs_bmax_x - rs_bmin_x))
        rs_bmin_x_list = rs_bmin_x.tolist()
    else:
        rs_orig_id = rs_bmin_x = rs_bmax_x = rs_bmin_y = rs_bmax_y = None
        rs_bmin_x_pad = rs_bmax_x_pad = rs_bmin_y_pad = rs_bmax_y_pad = None
        rs_max_dx = 0.0
        rs_bmin_x_list = None

    if n_corners > 0:
        c_x_order = np.argsort(c_xmin, kind="mergesort")
        cs_orig_id = c_x_order
        cs_xmin = np.ascontiguousarray(c_xmin[c_x_order])
        cs_xmax = np.ascontiguousarray(c_xmax[c_x_order])
        cs_ymin = np.ascontiguousarray(c_ymin[c_x_order])
        cs_ymax = np.ascontiguousarray(c_ymax[c_x_order])
        cs_cx = np.ascontiguousarray(c_cx[c_x_order])
        cs_cy = np.ascontiguousarray(c_cy[c_x_order])
        cs_pad_r = np.ascontiguousarray(c_pad_r[c_x_order])
        cs_max_dx = float(np.max(cs_xmax - cs_xmin))
        cs_xmin_list = cs_xmin.tolist()
    else:
        cs_orig_id = cs_xmin = cs_xmax = cs_ymin = cs_ymax = cs_cx = cs_cy = cs_pad_r = None
        cs_max_dx = 0.0
        cs_xmin_list = None

    inv_fiber_w = 1.0 / fiber_w
    lo_interior_cut = -half_wf + 1e-10
    hi_interior_cut = half_wf - 1e-10

    def _eval_sample_points_batch(
        pts_xyz: np.ndarray,
        unit_t: np.ndarray,
    ) -> list[dict[int, list[tuple[float, float]]]]:
        """Return per-sample map ``entity_id -> disjoint covered v-intervals``.

        ``entity_id < n_resin`` refers to a resin micro-segment rectangle;
        ``entity_id >= n_resin`` refers to physical corner disk ``entity_id - n_resin``.
        """
        m = len(pts_xyz)
        out_hits: list[dict[int, list[tuple[float, float]]]] = [{} for _ in range(m)]
        if m == 0:
            return out_hits
        f_bvec = _fiber_tangent_lateral_vectors(pts_xyz, unit_t, surface=surface, alpha_prev=alpha_prev)
        px = pts_xyz[:, 0]
        py = pts_xyz[:, 1]
        c_min_x = float(px.min()) - pad
        c_max_x = float(px.max()) + pad
        c_min_y = float(py.min()) - pad
        c_max_y = float(py.max()) + pad

        # 1) Exact tangent-plane oriented rectangle clipping against resin micro-segments.
        if rs_bmin_x_list is not None:
            rlo = bisect.bisect_left(rs_bmin_x_list, c_min_x - rs_max_dx)
            rhi = bisect.bisect_right(rs_bmin_x_list, c_max_x)
            if rhi > rlo:
                sub_mask = (
                    (rs_bmax_x[rlo:rhi] >= c_min_x)
                    & (rs_bmax_y[rlo:rhi] >= c_min_y)
                    & (rs_bmin_y[rlo:rhi] <= c_max_y)
                )
                if sub_mask.any():
                    cand_s = rlo + np.flatnonzero(sub_mask)
                    near = (
                        (px[:, None] >= rs_bmin_x_pad[cand_s][None, :])
                        & (px[:, None] <= rs_bmax_x_pad[cand_s][None, :])
                        & (py[:, None] >= rs_bmin_y_pad[cand_s][None, :])
                        & (py[:, None] <= rs_bmax_y_pad[cand_s][None, :])
                    )
                    fi, cj = np.nonzero(near)
                    if fi.size > 0:
                        ri = rs_orig_id[cand_s[cj]]
                        n_pairs = fi.size
                        dx = px[fi] - r_ax[ri]
                        dy = py[fi] - r_ay[ri]
                        dz = pts_xyz[fi, 2] - r_az[ri]
                        fbx = f_bvec[fi, 0]
                        fby = f_bvec[fi, 1]
                        fbz = f_bvec[fi, 2]
                        rtx_i = r_tx[ri]
                        rty_i = r_ty[ri]
                        rtz_i = r_tz[ri]
                        rbux_i = r_bux[ri]
                        rbuy_i = r_buy[ri]
                        rbuz_i = r_buz[ri]
                        s0 = dx * rtx_i + dy * rty_i + dz * rtz_i
                        cs = fbx * rtx_i + fby * rty_i + fbz * rtz_i
                        u0 = dx * rbux_i + dy * rbuy_i + dz * rbuz_i
                        cu = fbx * rbux_i + fby * rbuy_i + fbz * rbuz_i

                        v_lo = np.full(n_pairs, -half_wf, dtype=np.float64)
                        v_hi = np.full(n_pairs, half_wf, dtype=np.float64)
                        v_lo, v_hi = _clip_linear_interval_vec(
                            v_lo, v_hi, s0, cs, -1e-12, r_len_hi[ri]
                        )
                        v_lo, v_hi = _clip_linear_interval_vec(
                            v_lo, v_hi, u0, cu, r_umin_lo[ri], r_umax_hi[ri]
                        )
                        rect_ok = v_hi > v_lo + 1e-10
                        if rect_ok.any():
                            for sl_i, r_i, lo_v, hi_v in zip(
                                fi[rect_ok].tolist(),
                                ri[rect_ok].tolist(),
                                v_lo[rect_ok].tolist(),
                                v_hi[rect_ok].tolist(),
                            ):
                                slot = out_hits[sl_i]
                                prev_ivs = slot.get(r_i)
                                if prev_ivs is None:
                                    slot[r_i] = [(lo_v, hi_v)]
                                else:
                                    slot[r_i] = _merge_1d_intervals_union(prev_ivs + [(lo_v, hi_v)])

        # 2) Exact tangent-plane physical-corner joint disk clipping (independent entities).
        if cs_xmin_list is not None:
            clo = bisect.bisect_left(cs_xmin_list, c_min_x - cs_max_dx)
            chi = bisect.bisect_right(cs_xmin_list, c_max_x)
            if chi > clo:
                c_mask = (
                    (cs_xmax[clo:chi] >= c_min_x)
                    & (cs_ymax[clo:chi] >= c_min_y)
                    & (cs_ymin[clo:chi] <= c_max_y)
                )
                if c_mask.any():
                    c_cand_s = clo + np.flatnonzero(c_mask)
                    cr = cs_pad_r[c_cand_s]
                    near_c = (
                        (np.abs(px[:, None] - cs_cx[c_cand_s][None, :]) <= cr[None, :])
                        & (np.abs(py[:, None] - cs_cy[c_cand_s][None, :]) <= cr[None, :])
                    )
                    fi_c, cj_c = np.nonzero(near_c)
                    if fi_c.size > 0:
                        ci = cs_orig_id[c_cand_s[cj_c]]
                        d_lo, d_hi = _clip_tangent_disk_interval_vec(
                            half_wf,
                            pts_xyz[fi_c],
                            f_bvec[fi_c],
                            c_center[ci],
                            c_t_arr[ci],
                            c_b_arr[ci],
                            c_rad_arr[ci],
                            c_en_all[ci],
                        )
                        c_ok = d_hi > d_lo + 1e-10
                        if c_ok.any():
                            for sl_i, c_i, lo_f, hi_f in zip(
                                fi_c[c_ok].tolist(),
                                ci[c_ok].tolist(),
                                d_lo[c_ok].tolist(),
                                d_hi[c_ok].tolist(),
                            ):
                                clips = corner_free_clips[c_i]
                                if clips:
                                    f0 = pts_xyz[sl_i]
                                    fb = f_bvec[sl_i]
                                    for orig_p, in_dir in clips:
                                        x0_c = float(
                                            (f0[0] - orig_p[0]) * in_dir[0]
                                            + (f0[1] - orig_p[1]) * in_dir[1]
                                            + (f0[2] - orig_p[2]) * in_dir[2]
                                        )
                                        c_c = float(fb[0] * in_dir[0] + fb[1] * in_dir[1] + fb[2] * in_dir[2])
                                        if abs(c_c) <= 1e-12:
                                            if x0_c < -1e-7:
                                                lo_f, hi_f = 1.0, -1.0
                                                break
                                        elif c_c > 0.0:
                                            lo_f = max(lo_f, (-1e-12 - x0_c) / c_c)
                                        else:
                                            hi_f = min(hi_f, (-1e-12 - x0_c) / c_c)
                                if hi_f > lo_f + 1e-10:
                                    out_hits[sl_i][n_resin + c_i] = [(lo_f, hi_f)]
        return out_hits

    def _accumulate_point_partition(
        hit_map: dict[int, list[tuple[float, float]]],
        vol_weight: float,
        pt_xyz: np.ndarray,
    ) -> float:
        """Partition [-half_wf, +half_wf] into elementary sub-intervals; rectangles take precedence over corner disks."""
        nonlocal uncovered_total
        if vol_weight <= 0.0:
            return 0.0
        n_hit = len(hit_map)
        if n_hit == 0:
            uncovered_total += vol_weight
            return 0.0
        if n_hit == 1:
            ent_only, ivs = next(iter(hit_map.items()))
            w_cov = (ivs[0][1] - ivs[0][0]) if len(ivs) == 1 else sum(hi - lo for lo, hi in ivs)
            eta = w_cov * inv_fiber_w
            if eta > 1.0:
                eta = 1.0
            elif eta < 0.0:
                eta = 0.0
            cov_v = eta * vol_weight
            uncovered_total += (1.0 - eta) * vol_weight
            if ent_only < n_resin:
                excl_vol[ent_only] += cov_v
            else:
                members = corner_members_list[ent_only - n_resin]
                if len(members) == 1:
                    excl_vol[members[0]] += cov_v
                else:
                    key = frozenset(members)
                    shared_buckets[key] = shared_buckets.get(key, 0.0) + cov_v
                    if key not in shared_bucket_xyz:
                        shared_bucket_xyz[key] = pt_xyz.copy()
            return eta

        # Collect only interior endpoints strictly inside (-half_wf + 1e-10, half_wf - 1e-10)
        # using pure Python scalars (avoids millions of tiny NumPy array allocations).
        interior_pts: list[float] = []
        for ivs in hit_map.values():
            for lo, hi in ivs:
                if lo_interior_cut < lo < hi_interior_cut:
                    interior_pts.append(lo)
                if lo_interior_cut < hi < hi_interior_cut:
                    interior_pts.append(hi)

        if not interior_pts:
            # Fast path: single elementary span [-half_wf, +half_wf] with midpoint 0.0.
            rect_owners: list[int] = []
            corner_owners: list[int] = []
            for ent_i, ivs in hit_map.items():
                for lo, hi in ivs:
                    if lo - 1e-11 <= 0.0 <= hi + 1e-11:
                        if ent_i < n_resin:
                            rect_owners.append(ent_i)
                        else:
                            corner_owners.append(ent_i - n_resin)
                        break
            if rect_owners:
                if len(rect_owners) == 1:
                    excl_vol[rect_owners[0]] += vol_weight
                else:
                    key = frozenset(rect_owners)
                    shared_buckets[key] = shared_buckets.get(key, 0.0) + vol_weight
                    if key not in shared_bucket_xyz:
                        shared_bucket_xyz[key] = pt_xyz.copy()
                return 1.0
            if corner_owners:
                expanded: set[int] = set()
                for c_idx in corner_owners:
                    expanded.update(corner_members_list[c_idx])
                if len(expanded) == 1:
                    excl_vol[next(iter(expanded))] += vol_weight
                else:
                    key = frozenset(expanded)
                    shared_buckets[key] = shared_buckets.get(key, 0.0) + vol_weight
                    if key not in shared_bucket_xyz:
                        shared_bucket_xyz[key] = pt_xyz.copy()
                return 1.0
            uncovered_total += vol_weight
            return 0.0

        if len(interior_pts) == 1:
            coords = [-half_wf, interior_pts[0], half_wf]
        else:
            interior_pts.sort()
            coords = [-half_wf]
            c_sum = c_prev = interior_pts[0]
            c_cnt = 1
            for val in interior_pts[1:]:
                if val - c_prev >= 1e-10:
                    coords.append(c_sum / c_cnt)
                    c_sum = val
                    c_cnt = 1
                else:
                    c_sum += val
                    c_cnt += 1
                c_prev = val
            coords.append(c_sum / c_cnt)
            coords.append(half_wf)

        items = list(hit_map.items())
        cov_w_sum = 0.0
        vol_per_w = vol_weight * inv_fiber_w
        n_coords = len(coords) - 1
        for k_c in range(n_coords):
            c0 = coords[k_c]
            c1 = coords[k_c + 1]
            dw = c1 - c0
            if dw <= 1e-11:
                continue
            mid = 0.5 * (c0 + c1)
            rect_owners = []
            corner_owners = []
            for ent_i, ivs in items:
                if len(ivs) == 1:
                    lo, hi = ivs[0]
                    if lo - 1e-11 <= mid <= hi + 1e-11:
                        if ent_i < n_resin:
                            rect_owners.append(ent_i)
                        else:
                            corner_owners.append(ent_i - n_resin)
                else:
                    for lo, hi in ivs:
                        if lo - 1e-11 <= mid <= hi + 1e-11:
                            if ent_i < n_resin:
                                rect_owners.append(ent_i)
                            else:
                                corner_owners.append(ent_i - n_resin)
                            break
            sub_v = vol_per_w * dw
            if rect_owners:
                cov_w_sum += dw
                if len(rect_owners) == 1:
                    excl_vol[rect_owners[0]] += sub_v
                else:
                    key = frozenset(rect_owners)
                    shared_buckets[key] = shared_buckets.get(key, 0.0) + sub_v
                    if key not in shared_bucket_xyz:
                        shared_bucket_xyz[key] = pt_xyz.copy()
            elif corner_owners:
                cov_w_sum += dw
                expanded = set()
                for c_idx in corner_owners:
                    expanded.update(corner_members_list[c_idx])
                if len(expanded) == 1:
                    excl_vol[next(iter(expanded))] += sub_v
                else:
                    key = frozenset(expanded)
                    shared_buckets[key] = shared_buckets.get(key, 0.0) + sub_v
                    if key not in shared_bucket_xyz:
                        shared_bucket_xyz[key] = pt_xyz.copy()
            else:
                uncovered_total += sub_v
        eta_out = cov_w_sum * inv_fiber_w
        if eta_out > 1.0:
            return 1.0
        if eta_out < 0.0:
            return 0.0
        return eta_out

    def _eta_of_hit_map(hit_map: dict[int, list[tuple[float, float]]]) -> float:
        n_hit = len(hit_map)
        if n_hit == 0:
            return 0.0
        if n_hit == 1:
            ivs = next(iter(hit_map.values()))
            w_cov = (ivs[0][1] - ivs[0][0]) if len(ivs) == 1 else sum(hi - lo for lo, hi in ivs)
            eta = w_cov * inv_fiber_w
            return 1.0 if eta > 1.0 else (0.0 if eta < 0.0 else eta)
        all_ivs = [iv for ivs in hit_map.values() for iv in ivs]
        eta = _union_1d_interval_length(all_ivs) * inv_fiber_w
        return 1.0 if eta > 1.0 else (0.0 if eta < 0.0 else eta)

    gl3_w0 = float(_GL3_W[0])
    gl3_w1 = float(_GL3_W[1])
    gl3_w2 = float(_GL3_W[2])

    def _refine_transition_spans(
        fa_sub: np.ndarray,
        fb_sub: np.ndarray,
        fu_sub: np.ndarray,
        flen_sub: np.ndarray,
        fvol_sub: np.ndarray,
        depth: int,
    ) -> None:
        """Symmetrically bisect fiber spans where coverage or hit resin set varies across GL-3 nodes."""
        nonlocal uncovered_total
        m_sub = len(flen_sub)
        if m_sub == 0:
            return
        # Evaluate 3 GL nodes for all spans in one vectorized batch.
        pts_3 = fa_sub[:, None, :] + _GL3_T[None, :, None] * (fb_sub - fa_sub)[:, None, :]
        flat_pts = pts_3.reshape(m_sub * 3, 3)
        flat_u = np.repeat(fu_sub, 3, axis=0)
        hits_3 = _eval_sample_points_batch(flat_pts, flat_u)

        flen_list = flen_sub.tolist()
        fvol_list = fvol_sub.tolist()
        can_depth = depth < 3
        split_indices: list[int] = []

        for s_i in range(m_sub):
            base_i = 3 * s_i
            h0 = hits_3[base_i]
            h1 = hits_3[base_i + 1]
            h2 = hits_3[base_i + 2]
            need_split = False
            if can_depth and flen_list[s_i] > 0.08:
                k0 = h0.keys()
                if k0 != h2.keys() or k0 != h1.keys():
                    need_split = True
                else:
                    e0 = _eta_of_hit_map(h0)
                    e1 = _eta_of_hit_map(h1)
                    e2 = _eta_of_hit_map(h2)
                    emax = e0 if e0 >= e1 else e1
                    if e2 > emax:
                        emax = e2
                    emin = e0 if e0 <= e1 else e1
                    if e2 < emin:
                        emin = e2
                    if emax - emin > 0.01:
                        need_split = True
            if need_split:
                split_indices.append(s_i)
            else:
                vv = fvol_list[s_i]
                n0 = len(h0)
                if n0 == 0 and not h1 and not h2:
                    uncovered_total += vv
                elif n0 == 1 and len(h1) == 1 and len(h2) == 1:
                    e0_id, iv0 = next(iter(h0.items()))
                    e1_id, iv1 = next(iter(h1.items()))
                    e2_id, iv2 = next(iter(h2.items()))
                    if (
                        e0_id == e1_id == e2_id
                        and e0_id < n_resin
                        and len(iv0) == 1
                        and len(iv1) == 1
                        and len(iv2) == 1
                    ):
                        eta0 = (iv0[0][1] - iv0[0][0]) * inv_fiber_w
                        eta1 = (iv1[0][1] - iv1[0][0]) * inv_fiber_w
                        eta2 = (iv2[0][1] - iv2[0][0]) * inv_fiber_w
                        if eta0 > 1.0:
                            eta0 = 1.0
                        elif eta0 < 0.0:
                            eta0 = 0.0
                        if eta1 > 1.0:
                            eta1 = 1.0
                        elif eta1 < 0.0:
                            eta1 = 0.0
                        if eta2 > 1.0:
                            eta2 = 1.0
                        elif eta2 < 0.0:
                            eta2 = 0.0
                        eta_avg = eta0 * gl3_w0 + eta1 * gl3_w1 + eta2 * gl3_w2
                        excl_vol[e0_id] += eta_avg * vv
                        if eta_avg < 1.0:
                            uncovered_total += (1.0 - eta_avg) * vv
                    else:
                        _accumulate_point_partition(h0, vv * gl3_w0, pts_3[s_i, 0])
                        _accumulate_point_partition(h1, vv * gl3_w1, pts_3[s_i, 1])
                        _accumulate_point_partition(h2, vv * gl3_w2, pts_3[s_i, 2])
                else:
                    # Fast path: when all 3 GL-3 nodes have identical entity sets and every
                    # hit interval spans the full fiber width [-half_wf, +half_wf], the
                    # elementary partition is identical across all 3 nodes.
                    if (
                        h0.keys() == h1.keys() == h2.keys()
                        and all(
                            len(ivs) == 1
                            and ivs[0][0] <= lo_interior_cut
                            and ivs[0][1] >= hi_interior_cut
                            for hm in (h0, h1, h2)
                            for ivs in hm.values()
                        )
                    ):
                        _accumulate_point_partition(h1, vv, pts_3[s_i, 1])
                    else:
                        _accumulate_point_partition(h0, vv * gl3_w0, pts_3[s_i, 0])
                        _accumulate_point_partition(h1, vv * gl3_w1, pts_3[s_i, 1])
                        _accumulate_point_partition(h2, vv * gl3_w2, pts_3[s_i, 2])

        if split_indices:
            si = np.asarray(split_indices, dtype=np.int64)
            fa_s = fa_sub[si]
            fb_s = fb_sub[si]
            mid_s = 0.5 * (fa_s + fb_s)
            n_sp = si.size
            next_fa = np.empty((n_sp * 2, 3), dtype=np.float64)
            next_fb = np.empty((n_sp * 2, 3), dtype=np.float64)
            next_fa[0::2] = fa_s
            next_fa[1::2] = mid_s
            next_fb[0::2] = mid_s
            next_fb[1::2] = fb_s
            next_fu = np.repeat(fu_sub[si], 2, axis=0)
            next_fl = np.repeat(0.5 * flen_sub[si], 2)
            next_fv = np.repeat(0.5 * fvol_sub[si], 2)
            _refine_transition_spans(
                next_fa,
                next_fb,
                next_fu,
                next_fl,
                next_fv,
                depth + 1,
            )

    # 2. Process all fiber spans in spatially tight vectorized chunks.
    chunk_size = 48
    for offset in range(0, n_spans, chunk_size):
        sl = slice(offset, min(n_spans, offset + chunk_size))
        _refine_transition_spans(
            f_a_all[sl],
            f_b_all[sl],
            f_u_all[sl],
            f_len_all[sl],
            f_vol_all[sl],
            depth=0,
        )

    # 3. Layer 1: apply hard exclusive ownership directly (never transferred across neighbors).
    alloc_shared = np.zeros(n_resin, dtype=np.float64)
    cap_rem = np.maximum(0.0, r_gross - excl_vol - 1e-9 * r_ds)
    capacity_shortfall_events: list[dict[str, object]] = []
    exclusive_shortfall_total = 0.0
    excl_shortfall_idx = np.flatnonzero(r_gross - excl_vol <= 0.0)
    for r_i in excl_shortfall_idx.tolist():
        cid = int(r_cid[r_i])
        lidx = int(r_lidx[r_i])
        ctx = contexts[cid]
        assert ctx is not None
        excl_sf = max(0.0, float(excl_vol[r_i] - r_gross[r_i]))
        exclusive_shortfall_total += excl_sf
        capacity_shortfall_events.append(
            {
                "layer_index": int(layer_index),
                "reason": "exclusive_capacity_shortfall",
                "xyz_mm": ctx.sample_xyz[lidx].tolist(),
                "gross_volume_mm3": float(r_gross[r_i]),
                "exclusive_fiber_volume_mm3": float(excl_vol[r_i]),
                "shortfall_mm3": excl_sf,
                "member_count": 1,
                "members": [
                    {
                        "path_index": cid,
                        "micro_index": lidx,
                        "role": str(ctx.role),
                        "gross_volume_mm3": float(r_gross[r_i]),
                    }
                ],
            }
        )

    # 4. Layer 2: allocate shared overlap buckets symmetrically strictly inside each S_q.
    unallocated_total = 0.0
    maxflow_invoked_count = 0
    maxflow_augmented_mm3 = 0.0
    shared_total_target = float(sum(shared_buckets.values()))
    if shared_buckets:
        bucket_keys = sorted(shared_buckets.keys(), key=lambda fs: tuple(sorted(fs)))
        bucket_members = [tuple(sorted(k)) for k in bucket_keys]
        bucket_rem = np.asarray([shared_buckets[k] for k in bucket_keys], dtype=np.float64)
        alloc_by_bucket: list[dict[int, float]] = [{} for _ in bucket_keys]
        # Fixed pure-geometric static weights (gross resin volume) — strictly order-invariant.
        static_w = np.maximum(r_gross, 1e-12)

        def _run_symmetric_proportional_rounds(max_rounds: int) -> None:
            for _ in range(max_rounds):
                active_b = np.flatnonzero(bucket_rem > 1e-12)
                if active_b.size == 0:
                    break
                req_by_resin: dict[int, float] = {}
                proposals: list[tuple[int, list[tuple[int, float]]]] = []
                for b_i in active_b.tolist():
                    avail_m = [r_i for r_i in bucket_members[b_i] if float(cap_rem[r_i]) > 1e-15]
                    if not avail_m:
                        continue
                    w_sum = sum(float(static_w[r_i]) for r_i in avail_m)
                    if w_sum <= 1e-18:
                        continue
                    db = float(bucket_rem[b_i])
                    prop_list: list[tuple[int, float]] = []
                    for r_i in avail_m:
                        q_val = db * (float(static_w[r_i]) / w_sum)
                        prop_list.append((r_i, q_val))
                        req_by_resin[r_i] = req_by_resin.get(r_i, 0.0) + q_val
                    proposals.append((b_i, prop_list))
                if not proposals:
                    break
                scale_by_resin = {
                    r_i: min(1.0, float(cap_rem[r_i]) / req_tot)
                    for r_i, req_tot in req_by_resin.items()
                    if req_tot > 1e-18
                }
                progressed = 0.0
                for b_i, prop_list in proposals:
                    taken_b = 0.0
                    b_alloc = alloc_by_bucket[b_i]
                    for r_i, q_val in prop_list:
                        take = q_val * scale_by_resin.get(r_i, 0.0)
                        if take <= 0.0:
                            continue
                        alloc_shared[r_i] += take
                        b_alloc[r_i] = b_alloc.get(r_i, 0.0) + take
                        cap_rem[r_i] = max(0.0, float(cap_rem[r_i]) - take)
                        taken_b += take
                    bucket_rem[b_i] = max(0.0, float(bucket_rem[b_i]) - taken_b)
                    progressed += taken_b
                if progressed <= 1e-13:
                    break

        _run_symmetric_proportional_rounds(16)

        # Order-invariant layered bipartite rebalancing: if a narrow shared bucket
        # was starved solely because a wider overlapping bucket (e.g. a corner disk)
        # consumed shared member capacity while still having spare capacity on its
        # own other members, symmetrically shift that wider bucket's load strictly
        # within its own S_q (never touches exclusive ownership or leaves S_q).
        if bool(np.any(bucket_rem > 1e-12)):
            holders_by_resin: dict[int, list[int]] = {}
            for b_i, members in enumerate(bucket_members):
                for r_i in members:
                    holders_by_resin.setdefault(r_i, []).append(b_i)

            for _ in range(24):
                unsat = np.flatnonzero(bucket_rem > 1e-12)
                if unsat.size == 0:
                    break
                # BFS layers in residual bipartite graph starting from unsatisfied buckets' members.
                dist: dict[int, int] = {}
                frontier: set[int] = set()
                for b_i in unsat.tolist():
                    for r_i in bucket_members[b_i]:
                        if r_i not in dist:
                            dist[r_i] = 0
                            frontier.add(r_i)
                found_sink = any(float(cap_rem[r_i]) > 1e-15 for r_i in frontier)
                layer_d = 0
                while frontier and not found_sink:
                    next_frontier: set[int] = set()
                    for r_i in frontier:
                        for b_h in holders_by_resin.get(r_i, ()):
                            if alloc_by_bucket[b_h].get(r_i, 0.0) <= 1e-15:
                                continue
                            for r_alt in bucket_members[b_h]:
                                if r_alt not in dist:
                                    dist[r_alt] = layer_d + 1
                                    next_frontier.add(r_alt)
                                    if float(cap_rem[r_alt]) > 1e-15:
                                        found_sink = True
                    frontier = next_frontier
                    layer_d += 1
                if not found_sink:
                    # Hall cut reached: genuine joint capacity shortfall inside S_q.
                    break

                # Symmetrically push flow backwards from outer layers toward sinks.
                max_d = max(dist.values())
                total_shifted = 0.0
                for d_cur in range(max_d - 1, -1, -1):
                    src_nodes = [r_i for r_i, d_v in dist.items() if d_v == d_cur]
                    req_alt: dict[int, float] = {}
                    shift_props: list[tuple[int, int, list[tuple[int, float]]]] = []
                    for r_src in src_nodes:
                        for b_h in holders_by_resin.get(r_src, ()):
                            held = alloc_by_bucket[b_h].get(r_src, 0.0)
                            if held <= 1e-15:
                                continue
                            alts = [
                                r_alt
                                for r_alt in bucket_members[b_h]
                                if dist.get(r_alt, -1) == d_cur + 1 and float(cap_rem[r_alt]) > 1e-15
                            ]
                            if not alts:
                                continue
                            w_sum = sum(float(static_w[r_alt]) for r_alt in alts)
                            if w_sum <= 1e-18:
                                continue
                            p_list: list[tuple[int, float]] = []
                            for r_alt in alts:
                                q_v = held * (float(static_w[r_alt]) / w_sum)
                                p_list.append((r_alt, q_v))
                                req_alt[r_alt] = req_alt.get(r_alt, 0.0) + q_v
                            shift_props.append((b_h, r_src, p_list))
                    if not shift_props:
                        continue
                    alt_scale = {
                        r_alt: min(1.0, float(cap_rem[r_alt]) / req_v)
                        for r_alt, req_v in req_alt.items()
                        if req_v > 1e-18
                    }
                    for b_h, r_src, p_list in shift_props:
                        b_alloc = alloc_by_bucket[b_h]
                        moved_src = 0.0
                        for r_alt, q_v in p_list:
                            mv = q_v * alt_scale.get(r_alt, 0.0)
                            if mv <= 0.0:
                                continue
                            b_alloc[r_alt] = b_alloc.get(r_alt, 0.0) + mv
                            alloc_shared[r_alt] += mv
                            cap_rem[r_alt] = max(0.0, float(cap_rem[r_alt]) - mv)
                            moved_src += mv
                        if moved_src > 0.0:
                            rem_held = max(0.0, b_alloc.get(r_src, 0.0) - moved_src)
                            if rem_held <= 1e-15:
                                b_alloc.pop(r_src, None)
                            else:
                                b_alloc[r_src] = rem_held
                            alloc_shared[r_src] = max(0.0, float(alloc_shared[r_src]) - moved_src)
                            cap_rem[r_src] += moved_src
                            total_shifted += moved_src

                _run_symmetric_proportional_rounds(8)
                if total_shifted <= 1e-13:
                    break

            # Exact Edmonds-Karp feasibility check on any connected component
            # that still has residual demand after layered rebalancing.
            # Expands the FULL connected component (including already-satisfied
            # buckets connected via shared resin members) with reverse residual
            # edges for existing allocations so true feasibility vs Hall cut is
            # decided rigorously.
            if bool(np.any(bucket_rem > 1e-12)):
                unsat_seeds = [int(b_i) for b_i in np.flatnonzero(bucket_rem > 1e-12).tolist()]
                visited_b: set[int] = set()
                for seed_b in unsat_seeds:
                    if seed_b in visited_b or float(bucket_rem[seed_b]) <= 1e-12:
                        continue
                    comp_b_set: set[int] = {seed_b}
                    comp_r_set: set[int] = set()
                    q_b: deque[int] = deque([seed_b])
                    while q_b:
                        cur_b = q_b.popleft()
                        for r_i in bucket_members[cur_b]:
                            if r_i not in comp_r_set:
                                comp_r_set.add(r_i)
                                for nb_b in holders_by_resin.get(r_i, ()):
                                    if nb_b not in comp_b_set:
                                        comp_b_set.add(nb_b)
                                        q_b.append(nb_b)
                    visited_b.update(comp_b_set)

                    comp_b = sorted(comp_b_set)
                    comp_r = sorted(comp_r_set)
                    nb = len(comp_b)
                    nr = len(comp_r)
                    b_to_node = {b_i: 1 + idx for idx, b_i in enumerate(comp_b)}
                    r_to_node = {r_i: 1 + nb + idx for idx, r_i in enumerate(comp_r)}
                    src_node = 0
                    sink_node = 1 + nb + nr
                    n_nodes = sink_node + 1
                    adj: list[list[list]] = [[] for _ in range(n_nodes)]

                    def _add_mf_edge(u: int, v: int, cap_fwd: float, cap_rev: float = 0.0) -> None:
                        iu = len(adj[u])
                        iv = len(adj[v])
                        adj[u].append([v, iv, float(cap_fwd)])
                        adj[v].append([u, iu, float(cap_rev)])

                    src_edge_by_b: dict[int, int] = {}
                    for b_i in comp_b:
                        rem_b = float(bucket_rem[b_i])
                        if rem_b > 1e-15:
                            src_edge_by_b[b_i] = len(adj[src_node])
                            _add_mf_edge(src_node, b_to_node[b_i], rem_b, 0.0)

                    br_edges: list[tuple[int, int, int, int]] = []
                    for b_i in comp_b:
                        bn = b_to_node[b_i]
                        b_alloc = alloc_by_bucket[b_i]
                        for r_i in bucket_members[b_i]:
                            rn = r_to_node[r_i]
                            existing = float(b_alloc.get(r_i, 0.0))
                            e_idx = len(adj[bn])
                            _add_mf_edge(bn, rn, 1e18, existing)
                            br_edges.append((b_i, r_i, bn, e_idx))

                    rs_edges: dict[int, tuple[int, int]] = {}
                    for r_i in comp_r:
                        rn = r_to_node[r_i]
                        rs_edges[r_i] = (rn, len(adj[rn]))
                        _add_mf_edge(rn, sink_node, max(0.0, float(cap_rem[r_i])), 0.0)

                    maxflow_invoked_count += 1
                    pushed_any = False
                    while True:
                        parent_n = [-1] * n_nodes
                        parent_e = [-1] * n_nodes
                        parent_n[src_node] = src_node
                        dq: deque[int] = deque([src_node])
                        while dq and parent_n[sink_node] == -1:
                            u = dq.popleft()
                            for ei, edge in enumerate(adj[u]):
                                v = edge[0]
                                if parent_n[v] == -1 and edge[2] > 1e-15:
                                    parent_n[v] = u
                                    parent_e[v] = ei
                                    if v == sink_node:
                                        break
                                    dq.append(v)
                        if parent_n[sink_node] == -1:
                            break
                        flow = float("inf")
                        v = sink_node
                        while v != src_node:
                            u = parent_n[v]
                            ei = parent_e[v]
                            if adj[u][ei][2] < flow:
                                flow = adj[u][ei][2]
                            v = u
                        if flow <= 1e-15:
                            break
                        pushed_any = True
                        maxflow_augmented_mm3 += float(flow)
                        v = sink_node
                        while v != src_node:
                            u = parent_n[v]
                            ei = parent_e[v]
                            rev = adj[u][ei][1]
                            adj[u][ei][2] -= flow
                            adj[v][rev][2] += flow
                            v = u

                    if pushed_any:
                        for b_i, e_idx in src_edge_by_b.items():
                            bucket_rem[b_i] = max(0.0, float(adj[src_node][e_idx][2]))
                        for b_i in comp_b:
                            alloc_by_bucket[b_i].clear()
                        for r_i in comp_r:
                            alloc_shared[r_i] = 0.0
                        for b_i, r_i, bn, e_idx in br_edges:
                            rn = adj[bn][e_idx][0]
                            rev_idx = adj[bn][e_idx][1]
                            new_flow = float(adj[rn][rev_idx][2])
                            if new_flow > 1e-15:
                                alloc_by_bucket[b_i][r_i] = new_flow
                                alloc_shared[r_i] += new_flow
                        for r_i, (rn, e_idx) in rs_edges.items():
                            cap_rem[r_i] = max(0.0, float(adj[rn][e_idx][2]))

        # Record genuine Hall-cut unallocated shared shortfall WITHOUT double-counting
        # it into alloc_shared; callers fail-closed via FiberCapacityShortfallError.
        for b_i, rem_v in enumerate(bucket_rem.tolist()):
            if rem_v <= 1e-9:
                continue
            members = bucket_members[b_i]
            unallocated_total += rem_v
            rep_xyz = shared_bucket_xyz[bucket_keys[b_i]]
            member_details: list[dict[str, object]] = []
            for r_i in members:
                cid = int(r_cid[r_i])
                lidx = int(r_lidx[r_i])
                ctx = contexts[cid]
                assert ctx is not None
                member_details.append(
                    {
                        "path_index": cid,
                        "micro_index": lidx,
                        "role": str(ctx.role),
                        "gross_volume_mm3": float(r_gross[r_i]),
                    }
                )
            capacity_shortfall_events.append(
                {
                    "layer_index": int(layer_index),
                    "reason": "shared_overlap_capacity_shortfall",
                    "xyz_mm": rep_xyz.tolist(),
                    "shortfall_mm3": float(rem_v),
                    "member_count": len(members),
                    "members": member_details,
                }
            )

    # 5. Write final feasible fiber deductions back to resin micro-segment contexts.
    total_deducted_r = excl_vol + alloc_shared
    for r_i in range(n_resin):
        dv_f = float(total_deducted_r[r_i])
        if dv_f <= 0.0:
            continue
        cid = int(r_cid[r_i])
        lidx = int(r_lidx[r_i])
        ctx = contexts[cid]
        assert ctx is not None
        ctx.dv_fiber_s[lidx] = dv_f
        denom = float(fiber_solid_area) * float(ctx.sample_ds_3d[lidx])
        ctx.fiber_frac_s[lidx] = (dv_f / denom) if denom > 1e-12 else 0.0

    excl_total = float(np.sum(excl_vol))
    shared_feasible_total = float(np.sum(alloc_shared))
    return {
        "uncovered_mm3": float(uncovered_total),
        "exclusive_mm3": excl_total,
        "shared_demand_mm3": shared_total_target,
        "shared_mm3": shared_feasible_total,
        "unallocated_mm3": float(unallocated_total),
        "exclusive_shortfall_mm3": float(exclusive_shortfall_total),
        "shared_unallocated_mm3": float(unallocated_total),
        "total_shortfall_mm3": float(exclusive_shortfall_total + unallocated_total),
        "maxflow_invoked_count": int(maxflow_invoked_count),
        "maxflow_augmented_mm3": float(maxflow_augmented_mm3),
        "refunded_mm3": 0.0,
        "allocated_mm3": shared_feasible_total,
        "capacity_shortfall_events": capacity_shortfall_events,
    }


def _allocate_nonparallel_fiber_residuals(
    contexts: list[_MicroEvalContext | None],
    *,
    prev_fiber_table: _SegmentTable,
    config: DynamicResinExtrusionConfig,
    fiber_ledger: _FiberSubsegmentLedger | None = None,
    surface: HeightField | None = None,
    alpha_prev: float = 0.0,
    layer_index: int = 0,
) -> tuple[float, float, float]:
    """Compatibility wrapper forwarding to the unified elementary-interval fiber allocator."""

    audit = _allocate_fiber_volumes_by_elementary_intervals(
        contexts,
        prev_fiber_table=prev_fiber_table,
        config=config,
        surface=surface,
        alpha_prev=alpha_prev,
        layer_index=layer_index,
    )
    return (
        float(audit["uncovered_mm3"]),
        float(audit["refunded_mm3"]),
        float(audit["allocated_mm3"]),
    )


def _finalize_path_from_micro_context(
    ctx: _MicroEvalContext,
    *,
    layer_index: int,
    surface: HeightField,
    alpha_by_layer: np.ndarray,
    base_z_by_layer_mm: np.ndarray,
    config: DynamicResinExtrusionConfig,
    allow_subdivide: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, object]]:
    """Stage 2: micro-segment hard rejection, clamping, adaptive subdivision, and stats."""

    pts = ctx.pts
    seg_count = len(pts) - 1
    h_nom = float(config.nominal_resin_layer_height_mm)
    w_r = float(config.nominal_resin_line_width_mm)
    nominal_area = w_r * h_nom
    e_nom = float(config.nominal_resin_e_per_mm)
    kappa_r = e_nom / nominal_area
    a_k = float(alpha_by_layer[layer_index])
    base_z_k = float(base_z_by_layer_mm[layer_index])

    dv_net_s = ctx.dv_gross_s - ctx.dv_fiber_s

    # Micro-segment-level hard rejection BEFORE any segment aggregation so a
    # positive and negative sub-segment inside one long segment can never cancel.
    active_s = ctx.depositing[ctx.seg_owner] & (ctx.sample_ds_3d > _LENGTH_EPSILON_MM)
    safe_sample_ds = np.where(ctx.sample_ds_3d > _LENGTH_EPSILON_MM, ctx.sample_ds_3d, 1.0)
    raw_area_s = np.where(ctx.sample_ds_3d > _LENGTH_EPSILON_MM, dv_net_s / safe_sample_ds, 0.0)
    invalid_s = active_s & (
        (ctx.h_perp_s <= 0.0) | (ctx.w_eff_s <= 0.0) | (dv_net_s <= 0.0) | (raw_area_s <= 0.0)
    )
    if np.any(invalid_s):
        bad_s = int(np.flatnonzero(invalid_s)[0])
        bad_x, bad_y = float(ctx.sample_xyz[bad_s, 0]), float(ctx.sample_xyz[bad_s, 1])
        bad_fiber_a = float(ctx.dv_fiber_s[bad_s] / safe_sample_ds[bad_s])
        bad_gross_a = float(ctx.dv_gross_s[bad_s] / safe_sample_ds[bad_s])
        raise ValueError(
            f"第 {layer_index} 层（物理第 {layer_index + 1} 层，角色={ctx.role}）在 "
            f"({bad_x:.2f}, {bad_y:.2f}) mm 处局部净树脂截面积 <= 0 "
            f"(Δz={float(ctx.dz_s[bad_s]):.4f} mm, h_perp={float(ctx.h_perp_s[bad_s]):.4f} mm, "
            f"W_eff={float(ctx.w_eff_s[bad_s]):.3f} mm, 毛截面={bad_gross_a:.4f} mm^2, "
            f"下方纤维扣减={bad_fiber_a:.4f} mm^2)。"
            "请改用线性渐变(transition=linear)、增大起始过渡步数、减小曲面幅值或增大零件总高。"
        )

    raw_ratio_s = raw_area_s / nominal_area
    min_r = float(config.min_extrusion_ratio)
    max_r = float(config.max_extrusion_ratio)
    oob_s = active_s & ((raw_ratio_s < min_r - 1e-12) | (raw_ratio_s > max_r + 1e-12))
    if config.strict_bounds and np.any(oob_s):
        bad_s = int(np.flatnonzero(oob_s)[0])
        raise ValueError(
            f"第 {layer_index} 层（角色={ctx.role}）在 ({float(ctx.sample_xyz[bad_s, 0]):.2f}, "
            f"{float(ctx.sample_xyz[bad_s, 1]):.2f}) mm 处局部树脂挤出比 {float(raw_ratio_s[bad_s]):.4f} "
            f"超出安全区间 [{min_r:.3f}, {max_r:.3f}]"
        )
    clamped_ratio_s = np.clip(raw_ratio_s, min_r, max_r)
    clamped_area_s = clamped_ratio_s * nominal_area
    sample_de_s = np.where(active_s, kappa_r * clamped_area_s * ctx.sample_ds_3d, 0.0)

    abs_tol = float(config.adaptive_area_abs_tol_mm2)
    rel_tol = float(config.adaptive_area_rel_tol)
    # Enforce strict relative-error cap on every active depositing micro-segment
    # (using a tiny 0.98 safety factor so curved surface Z re-evaluation stays
    # strictly within rel_tol); fall back to noise floor only for near-zero area.
    eff_rel_tol = 0.98 * rel_tol
    near_zero_area_floor = min(abs_tol, 1e-3)

    seg_offsets = np.zeros(seg_count + 1, dtype=np.int64)
    seg_offsets[1:] = np.cumsum(ctx.sub_counts)

    out_pts_list: list[np.ndarray] = [pts[0]]
    geom_vertex_indices: list[int] = [0]
    interp_out_indices: list[int] = []
    out_de_list: list[float] = []
    out_ds_list: list[float] = []
    out_dep_list: list[bool] = []
    out_wf_list: list[bool] = []
    out_clamped_list: list[bool] = []
    out_w_scales_list: list[float] = []
    run_residual_slices: list[tuple[int, int, float]] = []
    max_area_residual = 0.0
    max_area_rel_residual = 0.0
    max_area_rel_xyz: list[float] | None = None
    rel_over_tol_count = 0
    weighted_rel_errs: list[tuple[float, float]] = []
    subdivided_seg_count = 0
    inserted_pt_count = 0

    def _record_run_residuals(sl_start: int, sl_end: int, seg_area: float) -> None:
        nonlocal max_area_residual, max_area_rel_residual, max_area_rel_xyz, rel_over_tol_count
        sub_areas = clamped_area_s[sl_start:sl_end]
        sub_lens = ctx.sample_ds_3d[sl_start:sl_end]
        abs_errs = np.abs(sub_areas - seg_area)
        rel_errs = abs_errs / np.maximum(sub_areas, 1e-6)
        local_abs = float(np.max(abs_errs))
        if local_abs > max_area_residual:
            max_area_residual = local_abs
        worst_i = int(np.argmax(rel_errs))
        local_rel = float(rel_errs[worst_i])
        if local_rel > max_area_rel_residual:
            max_area_rel_residual = local_rel
            max_area_rel_xyz = ctx.sample_xyz[sl_start + worst_i].tolist()
        rel_over_tol_count += int(np.sum(rel_errs > rel_tol + 1e-9))
        for re_v, ds_v in zip(rel_errs.tolist(), sub_lens.tolist()):
            if ds_v > _LENGTH_EPSILON_MM:
                weighted_rel_errs.append((float(re_v), float(ds_v)))

    for s in range(seg_count):
        i0 = int(seg_offsets[s])
        i1 = int(seg_offsets[s + 1])
        is_dep = bool(ctx.depositing[s])
        if (not is_dep) or (not allow_subdivide) or (i1 - i0 <= 1):
            out_pts_list.append(pts[s + 1])
            geom_vertex_indices.append(len(out_pts_list) - 1)
            seg_len_s = float(ctx.ds_3d[s])
            out_ds_list.append(seg_len_s)
            out_dep_list.append(is_dep)
            if is_dep:
                seg_de = float(np.sum(sample_de_s[i0:i1]))
                out_de_list.append(seg_de)
                out_wf_list.append(bool(np.any(ctx.fiber_frac_s[i0:i1] > 1e-6)))
                out_clamped_list.append(bool(np.any(oob_s[i0:i1])))
                if seg_len_s > _LENGTH_EPSILON_MM:
                    seg_area = seg_de / (kappa_r * seg_len_s)
                    _record_run_residuals(i0, i1, seg_area)
            else:
                non_dep_de = float(ctx.orig_de[s]) if (ctx.orig_de is not None and ctx.orig_de[s] <= 0.0) else 0.0
                out_de_list.append(non_dep_de)
                out_wf_list.append(False)
                out_clamped_list.append(False)
            if ctx.has_width_scales:
                out_w_scales_list.append(float(ctx.w_scales[s]))
            continue

        areas = clamped_area_s[i0:i1]
        d_lens = ctx.sample_ds_3d[i0:i1]
        d_es = sample_de_s[i0:i1]
        ts_seg = ctx.t_starts[i0:i1]
        ff_seg = ctx.fiber_frac_s[i0:i1]
        oob_seg = oob_s[i0:i1]
        k_len = i1 - i0

        runs: list[tuple[int, int]] = []
        r_start = 0
        areas_list = areas.tolist()
        dlens_list = d_lens.tolist()
        des_list = d_es.tolist()
        run_ds = dlens_list[0]
        run_de = des_list[0]
        run_a_min = areas_list[0]
        run_a_max = areas_list[0]
        for m in range(1, k_len):
            am = areas_list[m]
            cand_ds = run_ds + dlens_list[m]
            cand_de = run_de + des_list[m]
            cand_min = run_a_min if run_a_min <= am else am
            cand_max = run_a_max if run_a_max >= am else am
            denom = kappa_r * cand_ds
            cand_avg = cand_de / (denom if denom > 1e-18 else 1e-18)
            err_lo = abs(cand_avg - cand_min)
            err_hi = abs(cand_max - cand_avg)
            max_err = err_lo if err_lo >= err_hi else err_hi
            rel_lo = err_lo / (cand_min if cand_min > 1e-6 else 1e-6)
            rel_hi = err_hi / (cand_max if cand_max > 1e-6 else 1e-6)
            rel_err = rel_lo if rel_lo >= rel_hi else rel_hi
            if rel_err <= eff_rel_tol or (cand_min < near_zero_area_floor and max_err <= 1e-5):
                run_ds = cand_ds
                run_de = cand_de
                run_a_min = cand_min
                run_a_max = cand_max
            else:
                runs.append((r_start, m))
                r_start = m
                run_ds = dlens_list[m]
                run_de = des_list[m]
                run_a_min = am
                run_a_max = am
        runs.append((r_start, k_len))

        if len(runs) > 1:
            subdivided_seg_count += 1
            inserted_pt_count += len(runs) - 1

        p_s0 = pts[s]
        p_s1 = pts[s + 1]
        for r_idx, (rs, re) in enumerate(runs):
            if r_idx + 1 < len(runs):
                t_split = float(ts_seg[re])
                end_pt = (1.0 - t_split) * p_s0 + t_split * p_s1
                interp_out_indices.append(len(out_pts_list))
            else:
                end_pt = p_s1
            out_pts_list.append(end_pt)
            if r_idx + 1 == len(runs):
                geom_vertex_indices.append(len(out_pts_list) - 1)
            sub_de = float(np.sum(d_es[rs:re]))
            seg_out_idx = len(out_de_list)
            out_ds_list.append(-1.0)  # filled after batched surface re-projection
            out_de_list.append(sub_de)
            out_dep_list.append(True)
            out_wf_list.append(bool(np.any(ff_seg[rs:re] > 1e-6)))
            out_clamped_list.append(bool(np.any(oob_seg[rs:re])))
            run_residual_slices.append((seg_out_idx, i0 + rs, i0 + re))
            if ctx.has_width_scales:
                out_w_scales_list.append(float(ctx.w_scales[s]))

    out_pts = np.asarray(out_pts_list, dtype=np.float64)
    if interp_out_indices and abs(a_k) > 1e-12:
        idx_arr = np.asarray(interp_out_indices, dtype=np.int64)
        xs_i = out_pts[idx_arr, 0]
        ys_i = out_pts[idx_arr, 1]
        h_vals = np.asarray(surface.height(xs_i, ys_i), dtype=np.float64)
        out_pts[idx_arr, 2] = base_z_k + a_k * (h_vals - float(surface.z_reference_mm))
        if out_pts.shape[1] >= 6:
            hx_i, hy_i = surface.gradient(xs_i, ys_i)
            a_d, b_d, c_d = kuka_abc_for_surface(
                a_k * np.asarray(hx_i, dtype=np.float64),
                a_k * np.asarray(hy_i, dtype=np.float64),
            )
            out_pts[idx_arr, 3] = a_d
            out_pts[idx_arr, 4] = b_d
            out_pts[idx_arr, 5] = c_d

    out_de = np.asarray(out_de_list, dtype=np.float64)
    out_ds = np.asarray(out_ds_list, dtype=np.float64)
    if run_residual_slices:
        sub_idxs = np.asarray([item[0] for item in run_residual_slices], dtype=np.int64)
        d_sub = out_pts[sub_idxs + 1, :3] - out_pts[sub_idxs, :3]
        sub_lens_arr = np.sqrt(d_sub[:, 0] * d_sub[:, 0] + d_sub[:, 1] * d_sub[:, 1] + d_sub[:, 2] * d_sub[:, 2])
        out_ds[sub_idxs] = sub_lens_arr
        for k_r, (seg_out_idx, sl_s, sl_e) in enumerate(run_residual_slices):
            sub_len_3d = float(sub_lens_arr[k_r])
            if sub_len_3d > _LENGTH_EPSILON_MM:
                sub_area = float(out_de[seg_out_idx]) / (kappa_r * sub_len_3d)
                _record_run_residuals(sl_s, sl_e, sub_area)
    out_dep = np.asarray(out_dep_list, dtype=bool)
    out_wf = np.asarray(out_wf_list, dtype=bool)
    out_clamped = np.asarray(out_clamped_list, dtype=bool)
    out_w_scales = np.asarray(out_w_scales_list, dtype=np.float64) if ctx.has_width_scales else None

    profile = np.empty(len(out_pts), dtype=np.float64)
    profile[0] = ctx.start_e
    profile[1:] = ctx.start_e + np.cumsum(out_de)

    act = active_s
    dv_applied_s = clamped_area_s * ctx.sample_ds_3d
    dv_clamp_diff_s = dv_applied_s - dv_net_s
    clamp_pos_vol = float(np.sum(np.maximum(0.0, dv_clamp_diff_s[act])))
    clamp_neg_vol = float(np.sum(np.maximum(0.0, -dv_clamp_diff_s[act])))
    clamp_net_vol = clamp_pos_vol - clamp_neg_vol
    if np.any(act):
        theo_rel_diff_arr = np.abs(clamped_area_s[act] - raw_area_s[act]) / np.maximum(raw_area_s[act], 1e-12)
        max_theo_net_area_rel_diff = float(np.max(theo_rel_diff_arr))
    else:
        max_theo_net_area_rel_diff = 0.0
    dep_with_fiber = out_dep & out_wf
    dep_without_fiber = out_dep & (~out_wf)
    act_net_h = raw_area_s[act] / np.maximum(ctx.w_eff_s[act], 1e-6) if np.any(act) else np.zeros(0, dtype=np.float64)
    stats = {
        "depositing_segments": int(np.sum(out_dep)),
        "with_fiber_segments": int(np.sum(dep_with_fiber)),
        "without_fiber_segments": int(np.sum(dep_without_fiber)),
        "clamped_segments": int(np.sum(out_clamped)),
        "clamped_micro_segments": int(np.sum(oob_s)),
        "adaptive_subdivided_segments": int(subdivided_seg_count),
        "adaptive_inserted_points": int(inserted_pt_count),
        "geometry_skeleton_vertex_indices": geom_vertex_indices,
        "max_sample_area_residual_mm2": float(max_area_residual),
        "max_sample_area_rel_residual": float(max_area_rel_residual),
        "max_sample_area_rel_residual_xyz": max_area_rel_xyz,
        "max_theoretical_net_area_rel_diff": max_theo_net_area_rel_diff,
        "rel_residual_over_tol_micro_segments": int(rel_over_tol_count),
        "_weighted_rel_residuals": weighted_rel_errs,
        "min_sample_net_area_mm2": float(np.min(raw_area_s[act])) if np.any(act) else None,
        "max_normal_ray_residual_mm": float(np.max(ctx.ray_res_s[act])) if np.any(act) else 0.0,
        "length_with_fiber_mm": float(np.sum(out_ds[dep_with_fiber])),
        "length_without_fiber_mm": float(np.sum(out_ds[dep_without_fiber])),
        "e_with_fiber_mm": float(np.sum(out_de[dep_with_fiber])),
        "e_without_fiber_mm": float(np.sum(out_de[dep_without_fiber])),
        "gross_volume_mm3": float(np.sum(ctx.dv_gross_s[act])),
        "fiber_deducted_volume_mm3": float(np.sum(ctx.dv_fiber_s[act])),
        "net_volume_mm3": float(np.sum(dv_net_s[act])),
        "applied_volume_mm3": float(np.sum(dv_applied_s[act])),
        "clamp_positive_volume_mm3": clamp_pos_vol,
        "clamp_negative_volume_mm3": clamp_neg_vol,
        "clamp_net_volume_mm3": clamp_net_vol,
        "clamp_positive_e_mm": clamp_pos_vol * kappa_r,
        "clamp_negative_e_mm": clamp_neg_vol * kappa_r,
        "clamp_net_e_mm": clamp_net_vol * kappa_r,
        "min_dz_mm": float(np.min(ctx.dz_s[act])) if np.any(act) else None,
        "max_dz_mm": float(np.max(ctx.dz_s[act])) if np.any(act) else None,
        "min_h_eff_mm": float(np.min(ctx.h_perp_s[act])) if np.any(act) else None,
        "max_h_eff_mm": float(np.max(ctx.h_perp_s[act])) if np.any(act) else None,
        "min_w_eff_mm": float(np.min(ctx.w_eff_s[act])) if np.any(act) else None,
        "max_w_eff_mm": float(np.max(ctx.w_eff_s[act])) if np.any(act) else None,
        "min_curvature_factor": float(np.min(ctx.curv_factor_s[act])) if np.any(act) else None,
        "max_curvature_factor": float(np.max(ctx.curv_factor_s[act])) if np.any(act) else None,
        "min_raw_ratio": float(np.min(raw_ratio_s[act])) if np.any(act) else None,
        "max_raw_ratio": float(np.max(raw_ratio_s[act])) if np.any(act) else None,
        "min_applied_ratio": float(np.min(clamped_ratio_s[act])) if np.any(act) else None,
        "max_applied_ratio": float(np.max(clamped_ratio_s[act])) if np.any(act) else None,
        "min_net_height_mm": float(np.min(act_net_h)) if len(act_net_h) else None,
        "max_net_height_mm": float(np.max(act_net_h)) if len(act_net_h) else None,
    }
    return out_pts, profile, out_w_scales, stats


def _compute_dynamic_resin_core(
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
    allow_subdivide: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, object]]:
    """Shared micro-segment dynamic resin solver with optional adaptive E-point insertion."""

    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("resin path must be an Nx3+ coordinate array")
    if len(pts) == 0:
        w_out = None if segment_width_scales is None else np.zeros(0, dtype=np.float64)
        return pts.copy(), np.zeros(0, dtype=np.float64), w_out, _empty_path_stats()
    if len(pts) == 1:
        start_e = 0.0 if existing_profile is None else float(existing_profile[0])
        w_out = None if segment_width_scales is None else np.zeros(0, dtype=np.float64)
        return pts.copy(), np.asarray([start_e], dtype=np.float64), w_out, _empty_path_stats()

    resolved_fiber_table = prev_fiber_table
    if (
        resolved_fiber_table is None
        and prev_fiber_paths_xy is not None
        and config.fiber_enabled
        and layer_index > 0
        and (layer_index - 1) in set(config.fiber_layer_indices)
        and role != "brim"
    ):
        resolved_fiber_table = _build_segment_table(
            _canonicalize_fiber_coverage_paths(prev_fiber_paths_xy),
            default_width_mm=float(config.fiber_line_width_mm),
        )

    ctx = _evaluate_path_micro_segments(
        pts,
        layer_index=layer_index,
        role=role,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
        existing_profile=existing_profile,
        prev_fiber_paths_xy=prev_fiber_paths_xy,
        segment_width_scales=segment_width_scales,
        same_layer_resin_table=same_layer_resin_table,
        self_path_id=self_path_id,
        prev_fiber_table=resolved_fiber_table,
    )
    assert ctx is not None
    if resolved_fiber_table is not None and config.fiber_solid_area_mm2 > 0.0:
        alpha_prev = float(alpha_by_layer[layer_index - 1]) if layer_index > 0 else 0.0
        fiber_alloc_audit = _allocate_fiber_volumes_by_elementary_intervals(
            [ctx],
            prev_fiber_table=resolved_fiber_table,
            config=config,
            surface=surface,
            alpha_prev=alpha_prev,
            layer_index=layer_index,
        )
        shortfall_events = list(fiber_alloc_audit["capacity_shortfall_events"])  # type: ignore[arg-type]
        if shortfall_events:
            first_ev = shortfall_events[0]
            ex_xyz = first_ev.get("xyz_mm", [0.0, 0.0, 0.0])
            reason = str(first_ev.get("reason", "capacity_shortfall"))
            sf_mm3 = float(first_ev.get("shortfall_mm3", 0.0))
            mem_count = int(first_ev.get("member_count", 0))
            excl_sf_tot = float(fiber_alloc_audit.get("exclusive_shortfall_mm3", 0.0))
            shared_unalloc_tot = float(fiber_alloc_audit.get("shared_unallocated_mm3", fiber_alloc_audit["unallocated_mm3"]))
            total_sf_tot = float(fiber_alloc_audit.get("total_shortfall_mm3", excl_sf_tot + shared_unalloc_tot))
            raise FiberCapacityShortfallError(
                f"第 {layer_index} 层（物理第 {layer_index + 1} 层）纤维扣减容量不足"
                f"（局部净树脂截面积 <= 0，reason={reason}，位置=({float(ex_xyz[0]):.2f}, {float(ex_xyz[1]):.2f}) mm，"
                f"首事件缺口={sf_mm3:.6f} mm^3，涉及微段数={mem_count}，"
                f"独占缺口={excl_sf_tot:.6f} mm^3，共享未分配={shared_unalloc_tot:.6f} mm^3，总缺口={total_sf_tot:.6f} mm^3）。"
                "请改用线性渐变(transition=linear)、增大起始过渡步数、减小曲面幅值或增大零件总高。",
                layer_index=layer_index,
                unallocated_mm3=shared_unalloc_tot,
                exclusive_shortfall_mm3=excl_sf_tot,
                shared_unallocated_mm3=shared_unalloc_tot,
                events=shortfall_events,
            )
    return _finalize_path_from_micro_context(
        ctx,
        layer_index=layer_index,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
        allow_subdivide=allow_subdivide,
    )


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
    """Compute a monotone cumulative resin ``E`` profile preserving input vertex count."""

    _pts, profile, _w_scales, stats = _compute_dynamic_resin_core(
        points_xyz,
        layer_index=layer_index,
        role=role,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
        existing_profile=existing_profile,
        prev_fiber_paths_xy=prev_fiber_paths_xy,
        segment_width_scales=segment_width_scales,
        same_layer_resin_table=same_layer_resin_table,
        self_path_id=self_path_id,
        prev_fiber_table=prev_fiber_table,
        allow_subdivide=False,
    )
    return profile, stats


def compute_dynamic_resin_profile_with_subdivision(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, object]]:
    """Compute cumulative resin ``E`` and adaptively insert E control points on sharp transitions."""

    return _compute_dynamic_resin_core(
        points_xyz,
        layer_index=layer_index,
        role=role,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
        existing_profile=existing_profile,
        prev_fiber_paths_xy=prev_fiber_paths_xy,
        segment_width_scales=segment_width_scales,
        same_layer_resin_table=same_layer_resin_table,
        self_path_id=self_path_id,
        prev_fiber_table=prev_fiber_table,
        allow_subdivide=bool(config.adaptive_subdivide_e_points),
    )


def _build_layer_tables(
    layer_paths: Sequence[np.ndarray],
    roles: Sequence[str],
    existing_list: Sequence[np.ndarray | None],
    width_scales_list: Sequence[Sequence[float] | np.ndarray | None],
    *,
    layer_index: int,
    config: DynamicResinExtrusionConfig,
    prev_fiber_paths: Sequence[np.ndarray] | None,
) -> tuple[_SegmentTable | None, dict[int, int], _SegmentTable | None]:
    w_r = float(config.nominal_resin_line_width_mm)
    same_layer_table: _SegmentTable | None = None
    part_path_id_by_idx: dict[int, int] = {}
    if config.deduct_adjacent_resin_overlap:
        part_paths: list[np.ndarray] = []
        part_widths: list[np.ndarray | float] = []
        part_dep_masks: list[np.ndarray | None] = []
        for idx, (path, role, existing, w_sc) in enumerate(
            zip(layer_paths, roles, existing_list, width_scales_list)
        ):
            if str(role) == "brim":
                continue
            arr = np.asarray(path, dtype=np.float64)
            part_path_id_by_idx[idx] = len(part_paths)
            part_paths.append(arr)
            if w_sc is None:
                part_widths.append(w_r)
            else:
                part_widths.append(np.asarray(w_sc, dtype=np.float64) * w_r)
            if existing is not None:
                ex = np.asarray(existing, dtype=np.float64)
                part_dep_masks.append(np.diff(ex) > 0.0 if ex.shape == (len(arr),) else None)
            else:
                part_dep_masks.append(None)
        same_layer_table = _build_segment_table(
            part_paths,
            part_widths,
            default_width_mm=w_r,
            depositing_masks_per_path=part_dep_masks,
        )

    prev_fiber_table: _SegmentTable | None = None
    if (
        config.fiber_enabled
        and layer_index > 0
        and (layer_index - 1) in set(config.fiber_layer_indices)
        and prev_fiber_paths
    ):
        prev_fiber_table = _build_segment_table(
            _canonicalize_fiber_coverage_paths(prev_fiber_paths),
            default_width_mm=float(config.fiber_line_width_mm),
        )
    return same_layer_table, part_path_id_by_idx, prev_fiber_table


def compute_layer_dynamic_resin_paths_and_profiles(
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
    allow_subdivide: bool | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray | None], list[dict[str, object]]]:
    """Compute coupled 3-D volume-conserving paths and E profiles for one resin layer."""

    n_paths = len(layer_paths)
    existing_list: list[np.ndarray | None] = (
        [None] * n_paths if existing_profiles is None else list(existing_profiles)
    )
    width_scales_list: list[Sequence[float] | np.ndarray | None] = (
        [None] * n_paths
        if segment_width_scales_per_path is None
        else list(segment_width_scales_per_path)
    )
    do_subdivide = bool(config.adaptive_subdivide_e_points) if allow_subdivide is None else bool(allow_subdivide)

    same_layer_table, part_path_id_by_idx, prev_fiber_table = _build_layer_tables(
        layer_paths,
        roles,
        existing_list,
        width_scales_list,
        layer_index=layer_index,
        config=config,
        prev_fiber_paths=prev_fiber_paths,
    )

    # Stage 1: evaluate micro-segments (thickness, owned widths, gross resin volume) for every resin path.
    contexts: list[_MicroEvalContext | None] = []
    for idx, (path, role, existing, w_sc) in enumerate(
        zip(layer_paths, roles, existing_list, width_scales_list)
    ):
        ctx = _evaluate_path_micro_segments(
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
            ctx_id=idx,
        )
        contexts.append(ctx)

    # Stage 1.5 (unified): reconcile all previous-layer fiber volumes in the local
    # surface tangent plane via order-invariant elementary interval partitioning.
    fiber_alloc_audit: dict[str, object] = {
        "uncovered_mm3": 0.0,
        "exclusive_mm3": 0.0,
        "shared_demand_mm3": 0.0,
        "shared_mm3": 0.0,
        "unallocated_mm3": 0.0,
        "exclusive_shortfall_mm3": 0.0,
        "shared_unallocated_mm3": 0.0,
        "total_shortfall_mm3": 0.0,
        "maxflow_invoked_count": 0,
        "maxflow_augmented_mm3": 0.0,
        "refunded_mm3": 0.0,
        "allocated_mm3": 0.0,
        "capacity_shortfall_events": [],
    }
    if prev_fiber_table is not None:
        alpha_prev = float(alpha_by_layer[layer_index - 1]) if layer_index > 0 else 0.0
        fiber_alloc_audit = _allocate_fiber_volumes_by_elementary_intervals(
            contexts,
            prev_fiber_table=prev_fiber_table,
            config=config,
            surface=surface,
            alpha_prev=alpha_prev,
            layer_index=layer_index,
        )
        shortfall_events = list(fiber_alloc_audit["capacity_shortfall_events"])  # type: ignore[arg-type]
        if shortfall_events:
            first_ev = shortfall_events[0]
            ex_xyz = first_ev.get("xyz_mm", [0.0, 0.0, 0.0])
            reason = str(first_ev.get("reason", "capacity_shortfall"))
            sf_mm3 = float(first_ev.get("shortfall_mm3", 0.0))
            mem_count = int(first_ev.get("member_count", 0))
            excl_sf_tot = float(fiber_alloc_audit.get("exclusive_shortfall_mm3", 0.0))
            shared_unalloc_tot = float(
                fiber_alloc_audit.get("shared_unallocated_mm3", fiber_alloc_audit["unallocated_mm3"])
            )
            total_sf_tot = float(
                fiber_alloc_audit.get("total_shortfall_mm3", excl_sf_tot + shared_unalloc_tot)
            )
            raise FiberCapacityShortfallError(
                f"第 {layer_index} 层（物理第 {layer_index + 1} 层）纤维扣减容量不足"
                f"（局部净树脂截面积 <= 0，reason={reason}，位置=({float(ex_xyz[0]):.2f}, {float(ex_xyz[1]):.2f}) mm，"
                f"首事件缺口={sf_mm3:.6f} mm^3，涉及微段数={mem_count}，"
                f"独占缺口={excl_sf_tot:.6f} mm^3，共享未分配={shared_unalloc_tot:.6f} mm^3，总缺口={total_sf_tot:.6f} mm^3）。"
                "请改用线性渐变(transition=linear)、增大起始过渡步数、减小曲面幅值或增大零件总高。",
                layer_index=layer_index,
                unallocated_mm3=shared_unalloc_tot,
                exclusive_shortfall_mm3=excl_sf_tot,
                shared_unallocated_mm3=shared_unalloc_tot,
                events=shortfall_events,
            )

    # Stage 2: micro-segment hard rejection, clamping, adaptive E subdivision, and stats.
    out_paths: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    out_scales: list[np.ndarray | None] = []
    stats_list: list[dict[str, object]] = []
    for path, existing, w_sc, ctx in zip(layer_paths, existing_list, width_scales_list, contexts):
        if ctx is None:
            pts_arr = np.asarray(path, dtype=np.float64)
            w_out = None if w_sc is None else np.zeros(0, dtype=np.float64)
            if len(pts_arr) == 0:
                out_paths.append(pts_arr.copy())
                profiles.append(np.zeros(0, dtype=np.float64))
            else:
                start_e = 0.0 if existing is None else float(existing[0])
                out_paths.append(pts_arr.copy())
                profiles.append(np.asarray([start_e], dtype=np.float64))
            out_scales.append(w_out)
            st_empty = _empty_path_stats()
            st_empty["geometry_skeleton_vertex_indices"] = list(range(len(pts_arr)))
            stats_list.append(st_empty)
        else:
            new_pts, prof, new_w_sc, st = _finalize_path_from_micro_context(
                ctx,
                layer_index=layer_index,
                surface=surface,
                alpha_by_layer=alpha_by_layer,
                base_z_by_layer_mm=base_z_by_layer_mm,
                config=config,
                allow_subdivide=do_subdivide,
            )
            out_paths.append(new_pts)
            profiles.append(prof)
            out_scales.append(new_w_sc)
            stats_list.append(st)
    if stats_list:
        stats_list[0]["layer_uncovered_fiber_volume_mm3"] = float(fiber_alloc_audit["uncovered_mm3"])
        stats_list[0]["layer_refunded_fiber_volume_mm3"] = float(fiber_alloc_audit["refunded_mm3"])
        stats_list[0]["layer_allocated_fiber_volume_mm3"] = float(fiber_alloc_audit["allocated_mm3"])
        stats_list[0]["layer_exclusive_fiber_volume_mm3"] = float(fiber_alloc_audit["exclusive_mm3"])
        stats_list[0]["layer_shared_demand_fiber_volume_mm3"] = float(fiber_alloc_audit["shared_demand_mm3"])
        stats_list[0]["layer_shared_fiber_volume_mm3"] = float(fiber_alloc_audit["shared_mm3"])
        stats_list[0]["layer_unallocated_fiber_volume_mm3"] = float(fiber_alloc_audit["unallocated_mm3"])
        stats_list[0]["layer_exclusive_shortfall_volume_mm3"] = float(
            fiber_alloc_audit.get("exclusive_shortfall_mm3", 0.0)
        )
        stats_list[0]["layer_shared_unallocated_volume_mm3"] = float(
            fiber_alloc_audit.get("shared_unallocated_mm3", fiber_alloc_audit["unallocated_mm3"])
        )
        stats_list[0]["layer_total_shortfall_volume_mm3"] = float(
            fiber_alloc_audit.get("total_shortfall_mm3", fiber_alloc_audit["unallocated_mm3"])
        )
        stats_list[0]["layer_maxflow_invoked_count"] = int(fiber_alloc_audit.get("maxflow_invoked_count", 0))
        stats_list[0]["layer_maxflow_augmented_mm3"] = float(fiber_alloc_audit.get("maxflow_augmented_mm3", 0.0))
        stats_list[0]["layer_capacity_shortfall_events"] = list(fiber_alloc_audit["capacity_shortfall_events"])  # type: ignore[arg-type]
    return out_paths, profiles, out_scales, stats_list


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
    """Compute coupled 3-D volume-conserving E profiles preserving input vertex counts."""

    _paths, profiles, _scales, stats_list = compute_layer_dynamic_resin_paths_and_profiles(
        layer_paths,
        layer_index=layer_index,
        roles=roles,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
        existing_profiles=existing_profiles,
        prev_fiber_paths=prev_fiber_paths,
        segment_width_scales_per_path=segment_width_scales_per_path,
        allow_subdivide=False,
    )
    return profiles, stats_list


def _polyline_3d_length(path: np.ndarray) -> float:
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 2:
        return 0.0
    cols = min(arr.shape[1], 3)
    return float(np.linalg.norm(np.diff(arr[:, :cols], axis=0), axis=1).sum())


_DYN_POOL_LOCK = threading.Lock()
_DYN_POOL: ProcessPoolExecutor | None = None
_DYN_POOL_WORKERS = 0
_DYN_NUMERIC_ENVS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@contextmanager
def _single_thread_dyn_worker_env():
    previous = {name: os.environ.get(name) for name in _DYN_NUMERIC_ENVS}
    try:
        for name in _DYN_NUMERIC_ENVS:
            os.environ[name] = "1"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def shutdown_dynamic_extrusion_worker_pool(*, wait: bool = True) -> None:
    """Release the persistent dynamic-extrusion worker pool cleanly."""

    global _DYN_POOL, _DYN_POOL_WORKERS
    with _DYN_POOL_LOCK:
        if _DYN_POOL is not None:
            try:
                _DYN_POOL.shutdown(wait=bool(wait), cancel_futures=True)
            except Exception:
                pass
            _DYN_POOL = None
            _DYN_POOL_WORKERS = 0


def _shutdown_dyn_pool() -> None:
    shutdown_dynamic_extrusion_worker_pool(wait=False)


atexit.register(_shutdown_dyn_pool)


def _get_dyn_worker_pool(requested_workers: int) -> ProcessPoolExecutor:
    global _DYN_POOL, _DYN_POOL_WORKERS
    target = max(2, int(requested_workers))
    with _DYN_POOL_LOCK:
        if _DYN_POOL is None or _DYN_POOL_WORKERS < target:
            if _DYN_POOL is not None:
                _DYN_POOL.shutdown(wait=True, cancel_futures=True)
            with _single_thread_dyn_worker_env():
                _DYN_POOL = ProcessPoolExecutor(max_workers=target)
            _DYN_POOL_WORKERS = target
        return _DYN_POOL


def _compute_single_layer_dynamic_worker(payload: tuple):
    (
        paths,
        layer_index,
        roles,
        surface,
        alpha_by_layer,
        base_z_by_layer_mm,
        config,
        existing_profiles,
        prev_fiber_paths,
        segment_width_scales_per_path,
        allow_subdivide,
    ) = payload
    return compute_layer_dynamic_resin_paths_and_profiles(
        paths,
        layer_index=layer_index,
        roles=roles,
        surface=surface,
        alpha_by_layer=alpha_by_layer,
        base_z_by_layer_mm=base_z_by_layer_mm,
        config=config,
        existing_profiles=existing_profiles,
        prev_fiber_paths=prev_fiber_paths,
        segment_width_scales_per_path=segment_width_scales_per_path,
        allow_subdivide=allow_subdivide,
    )


def compute_layers_dynamic_resin_paths_and_profiles(
    layer_tasks: Sequence[tuple],
    *,
    surface: HeightField,
    alpha_by_layer: np.ndarray,
    base_z_by_layer_mm: np.ndarray,
    config: DynamicResinExtrusionConfig,
    allow_subdivide: bool = False,
) -> list[tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray | None], list[dict[str, object]]]]:
    """Compute independent dynamic resin layers serially or across a persistent process pool.

    Each item in ``layer_tasks`` is ``(layer_idx, paths, roles, existing_profiles,
    prev_fiber_paths, segment_width_scales_per_path)``. Output order and exception
    ordering strictly match serial layer-index execution.
    """
    n_tasks = len(layer_tasks)
    if n_tasks == 0:
        return []

    heavy_layers = 0
    total_fiber_pts = 0
    for item in layer_tasks:
        prev_f = item[4]
        if prev_f:
            heavy_layers += 1
            for fp in prev_f:
                total_fiber_pts += len(fp)

    cpu_count = os.cpu_count() or 1
    can_parallel = (
        heavy_layers >= 4
        and total_fiber_pts >= 1500
        and cpu_count >= 4
        and multiprocessing.current_process().name == "MainProcess"
        and type(surface).__module__.startswith("kuka_slicer.")
    )

    if can_parallel:
        worker_budget = max(2, min(n_tasks, min(12, cpu_count * 85 // 100)))
        payloads = [
            (
                item[1],
                int(item[0]),
                item[2],
                surface,
                alpha_by_layer,
                base_z_by_layer_mm,
                config,
                item[3],
                item[4],
                item[5],
                bool(allow_subdivide),
            )
            for item in layer_tasks
        ]
        try:
            pool = _get_dyn_worker_pool(worker_budget)
            futures = [pool.submit(_compute_single_layer_dynamic_worker, p) for p in payloads]
            return [fut.result() for fut in futures]
        except Exception as exc:
            # Never mask process-physics validation errors raised by workers.
            if isinstance(exc, ValueError):
                raise
            # Fall back to deterministic serial execution if multiprocessing is unavailable.

    return [
        compute_layer_dynamic_resin_paths_and_profiles(
            item[1],
            layer_index=int(item[0]),
            roles=item[2],
            surface=surface,
            alpha_by_layer=alpha_by_layer,
            base_z_by_layer_mm=base_z_by_layer_mm,
            config=config,
            existing_profiles=item[3],
            prev_fiber_paths=item[4],
            segment_width_scales_per_path=item[5],
            allow_subdivide=bool(allow_subdivide),
        )
        for item in layer_tasks
    ]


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
    if not isinstance(seg_width_scales_map, dict):
        seg_width_scales_map = {}

    # Always resolve explicit per-layer fiber geometry (empty sequence when none
    # exists) so production jobs never silently assume center-aligned coverage.
    resolved_fiber_by_layer: dict[int, Sequence[np.ndarray]] = {}
    if fiber_paths_by_layer is not None:
        resolved_fiber_by_layer = {int(k): v for k, v in fiber_paths_by_layer.items()}
    else:
        for group in source_job.material_paths:
            if group.material == "F" and group.paths:
                resolved_fiber_by_layer.setdefault(int(group.layer_index), []).extend(group.paths)

    agg_dep_segs = 0
    agg_wf_segs = 0
    agg_wof_segs = 0
    agg_clamped = 0
    agg_clamped_micro = 0
    agg_subdivided_segs = 0
    agg_inserted_pts = 0
    agg_len_wf = 0.0
    agg_len_wof = 0.0
    agg_e_wf = 0.0
    agg_e_wof = 0.0
    agg_gross_vol = 0.0
    agg_fiber_vol = 0.0
    agg_net_vol = 0.0
    agg_applied_vol = 0.0
    agg_clamp_pos_vol = 0.0
    agg_clamp_neg_vol = 0.0
    agg_clamp_pos_e = 0.0
    agg_clamp_neg_e = 0.0
    max_theo_net_area_rel_diff = 0.0
    agg_theoretical_fiber_vol = 0.0
    agg_uncovered_fiber_vol = 0.0
    agg_refunded_fiber_vol = 0.0
    agg_allocated_fiber_vol = 0.0
    agg_exclusive_fiber_vol = 0.0
    agg_shared_demand_fiber_vol = 0.0
    agg_shared_fiber_vol = 0.0
    agg_unallocated_fiber_vol = 0.0
    agg_exclusive_shortfall_vol = 0.0
    agg_shared_unallocated_vol = 0.0
    agg_total_shortfall_vol = 0.0
    agg_maxflow_invoked = 0
    agg_maxflow_augmented = 0.0
    agg_shortfall_events: list[dict[str, object]] = []
    skeleton_masks_by_layer: dict[str, list[list[int]]] = {}
    max_area_residual = 0.0
    max_area_rel_residual = 0.0
    max_area_rel_xyz: list[float] | None = None
    agg_rel_over_tol = 0
    all_weighted_rel: list[tuple[float, float]] = []
    min_sample_net_area: float | None = None
    max_normal_ray_residual = 0.0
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
    fiber_audit_by_layer: list[dict[str, object]] = []

    fiber_layer_set = set(config.fiber_layer_indices)
    fiber_solid_area = config.fiber_solid_area_mm2

    resin_layer_entries: list[tuple[object, int, bool, Sequence[np.ndarray]]] = []
    layer_tasks: list[tuple] = []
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
        has_width_scales = isinstance(layer_width_scales, Sequence) and len(layer_width_scales) == len(group.paths)
        if not has_width_scales:
            layer_width_scales = [None] * len(group.paths)

        prev_fibers: Sequence[np.ndarray] = (
            resolved_fiber_by_layer.get(layer_idx - 1, ()) if layer_idx > 0 else ()
        )
        resin_layer_entries.append((group, layer_idx, has_width_scales, prev_fibers))
        layer_tasks.append(
            (layer_idx, group.paths, roles, existing_list, prev_fibers, layer_width_scales)
        )

    layer_results = compute_layers_dynamic_resin_paths_and_profiles(
        layer_tasks,
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=config,
        allow_subdivide=bool(config.adaptive_subdivide_e_points),
    )

    for (group, layer_idx, has_width_scales, prev_fibers), (
        new_paths,
        new_profiles,
        new_scales,
        stats_list,
    ) in zip(resin_layer_entries, layer_results):
        layer_deducted_fiber = 0.0
        for stats in stats_list:
            agg_dep_segs += int(stats["depositing_segments"])
            agg_wf_segs += int(stats["with_fiber_segments"])
            agg_wof_segs += int(stats["without_fiber_segments"])
            agg_clamped += int(stats["clamped_segments"])
            agg_clamped_micro += int(stats["clamped_micro_segments"])
            agg_subdivided_segs += int(stats["adaptive_subdivided_segments"])
            agg_inserted_pts += int(stats["adaptive_inserted_points"])
            max_area_residual = max(max_area_residual, float(stats["max_sample_area_residual_mm2"]))
            cand_rel = float(stats.get("max_sample_area_rel_residual", 0.0))
            if cand_rel > max_area_rel_residual:
                max_area_rel_residual = cand_rel
                max_area_rel_xyz = stats.get("max_sample_area_rel_residual_xyz")
            agg_rel_over_tol += int(stats.get("rel_residual_over_tol_micro_segments", 0))
            w_rels = stats.pop("_weighted_rel_residuals", None)
            if w_rels:
                all_weighted_rel.extend(w_rels)
            min_sample_net_area = _opt_min(min_sample_net_area, stats["min_sample_net_area_mm2"])
            max_normal_ray_residual = max(max_normal_ray_residual, float(stats["max_normal_ray_residual_mm"]))
            agg_len_wf += float(stats["length_with_fiber_mm"])
            agg_len_wof += float(stats["length_without_fiber_mm"])
            agg_e_wf += float(stats["e_with_fiber_mm"])
            agg_e_wof += float(stats["e_without_fiber_mm"])
            agg_gross_vol += float(stats["gross_volume_mm3"])
            f_vol = float(stats["fiber_deducted_volume_mm3"])
            agg_fiber_vol += f_vol
            layer_deducted_fiber += f_vol
            agg_net_vol += float(stats["net_volume_mm3"])
            agg_applied_vol += float(stats.get("applied_volume_mm3", stats["net_volume_mm3"]))
            agg_clamp_pos_vol += float(stats.get("clamp_positive_volume_mm3", 0.0))
            agg_clamp_neg_vol += float(stats.get("clamp_negative_volume_mm3", 0.0))
            agg_clamp_pos_e += float(stats.get("clamp_positive_e_mm", 0.0))
            agg_clamp_neg_e += float(stats.get("clamp_negative_e_mm", 0.0))
            max_theo_net_area_rel_diff = max(
                max_theo_net_area_rel_diff,
                float(stats.get("max_theoretical_net_area_rel_diff", 0.0)),
            )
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

        if config.fiber_enabled and layer_idx > 0 and (layer_idx - 1) in fiber_layer_set:
            prev_f_len = sum(_polyline_3d_length(fp) for fp in prev_fibers)
            prev_f_vol = prev_f_len * fiber_solid_area
            layer_uncov = float(stats_list[0].get("layer_uncovered_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_ref = float(stats_list[0].get("layer_refunded_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_alloc = float(stats_list[0].get("layer_allocated_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_excl = float(stats_list[0].get("layer_exclusive_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_shared_demand = float(stats_list[0].get("layer_shared_demand_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_shared = float(stats_list[0].get("layer_shared_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_unalloc = float(stats_list[0].get("layer_unallocated_fiber_volume_mm3", 0.0)) if stats_list else 0.0
            layer_excl_sf = float(stats_list[0].get("layer_exclusive_shortfall_volume_mm3", 0.0)) if stats_list else 0.0
            layer_shared_unalloc = (
                float(stats_list[0].get("layer_shared_unallocated_volume_mm3", layer_unalloc))
                if stats_list
                else 0.0
            )
            layer_total_sf = (
                float(stats_list[0].get("layer_total_shortfall_volume_mm3", layer_excl_sf + layer_shared_unalloc))
                if stats_list
                else 0.0
            )
            layer_mf_invoked = int(stats_list[0].get("layer_maxflow_invoked_count", 0)) if stats_list else 0
            layer_mf_aug = float(stats_list[0].get("layer_maxflow_augmented_mm3", 0.0)) if stats_list else 0.0
            layer_shortfalls = list(stats_list[0].get("layer_capacity_shortfall_events", [])) if stats_list else []
            agg_theoretical_fiber_vol += prev_f_vol
            agg_uncovered_fiber_vol += layer_uncov
            agg_refunded_fiber_vol += layer_ref
            agg_allocated_fiber_vol += layer_alloc
            agg_exclusive_fiber_vol += layer_excl
            agg_shared_demand_fiber_vol += layer_shared_demand
            agg_shared_fiber_vol += layer_shared
            agg_unallocated_fiber_vol += layer_unalloc
            agg_exclusive_shortfall_vol += layer_excl_sf
            agg_shared_unallocated_vol += layer_shared_unalloc
            agg_total_shortfall_vol += layer_total_sf
            agg_maxflow_invoked += layer_mf_invoked
            agg_maxflow_augmented += layer_mf_aug
            agg_shortfall_events.extend(layer_shortfalls)
            fiber_audit_by_layer.append(
                {
                    "resin_layer_index": layer_idx,
                    "prev_fiber_layer_index": layer_idx - 1,
                    "prev_fiber_length_mm": prev_f_len,
                    "theoretical_fiber_volume_mm3": prev_f_vol,
                    "deducted_fiber_volume_mm3": layer_deducted_fiber,
                    "exclusive_fiber_volume_mm3": layer_excl,
                    "shared_demand_fiber_volume_mm3": layer_shared_demand,
                    "shared_overlap_fiber_volume_mm3": layer_shared,
                    "unallocated_fiber_volume_mm3": layer_unalloc,
                    "exclusive_shortfall_fiber_volume_mm3": layer_excl_sf,
                    "shared_unallocated_fiber_volume_mm3": layer_shared_unalloc,
                    "total_shortfall_fiber_volume_mm3": layer_total_sf,
                    "maxflow_invoked_count": layer_mf_invoked,
                    "maxflow_augmented_mm3": layer_mf_aug,
                    "true_uncovered_fiber_volume_mm3": layer_uncov,
                    "stage1_overdeduction_refunded_mm3": layer_ref,
                    "stage1_5_oblique_allocated_mm3": layer_alloc,
                    "balance_residual_mm3": prev_f_vol - (layer_deducted_fiber + layer_uncov),
                    "uncovered_or_residual_volume_mm3": prev_f_vol - layer_deducted_fiber,
                    "conservation_ratio": (layer_deducted_fiber / prev_f_vol) if prev_f_vol > 0.0 else 1.0,
                }
            )

        if config.adaptive_subdivide_e_points:
            group.paths = new_paths
            if has_width_scales:
                seg_width_scales_map[str(layer_idx)] = [
                    (sc.tolist() if sc is not None else None) for sc in new_scales
                ]
        skeleton_masks_by_layer[str(layer_idx)] = [
            list(st.get("geometry_skeleton_vertex_indices", list(range(len(p_out)))))
            for st, p_out in zip(stats_list, new_paths)
        ]
        group.extrusion = new_profiles

    total_len = agg_len_wf + agg_len_wof
    total_e = agg_e_wf + agg_e_wof
    fiber_conservation_ratio = (
        agg_fiber_vol / agg_theoretical_fiber_vol
        if agg_theoretical_fiber_vol > 0.0
        else None
    )
    rel_p95 = 0.0
    rel_p99 = 0.0
    if all_weighted_rel:
        arr_wr = np.asarray(all_weighted_rel, dtype=np.float64)
        ord_w = np.argsort(arr_wr[:, 0])
        vals_w = arr_wr[ord_w, 0]
        wts_w = arr_wr[ord_w, 1]
        tot_w = float(np.sum(wts_w))
        if tot_w > 0.0:
            cdf = np.cumsum(wts_w) / tot_w
            rel_p95 = float(vals_w[min(len(vals_w) - 1, int(np.searchsorted(cdf, 0.95)))])
            rel_p99 = float(vals_w[min(len(vals_w) - 1, int(np.searchsorted(cdf, 0.99)))])
    report: dict[str, object] = {
        "enabled": True,
        "format": "conformal_dynamic_resin_true_volume_v3",
        "thickness_mode": "surface_normal_ray_h_perp" if config.use_surface_normal_thickness else "xy_projected_vertical",
        "bead_cross_section_model": "stadium_owned_interval" if config.use_stadium_cross_section else "rectangular_owned_interval",
        "curvature_volume_correction": bool(config.use_curvature_volume_correction),
        "adjacent_resin_overlap_deduction": bool(config.deduct_adjacent_resin_overlap),
        "adaptive_e_subdivision": bool(config.adaptive_subdivide_e_points),
        "formula": (
            "dV_gross = A_stadium(W_eff, h_perp, n_round) * C_curv(kappa_t, kappa_b, K, h_perp) * ds_R; "
            "dV_F = sum_cluster(ov_w_c / W_F) * (pi * (d_F / 2)^2 * s_F * eta_F) * ds_{F,k-1}; "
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
        "clamped_micro_segment_count": agg_clamped_micro,
        "adaptive_subdivided_segment_count": agg_subdivided_segs,
        "adaptive_inserted_point_count": agg_inserted_pts,
        "max_sample_area_residual_mm2": max_area_residual,
        "max_sample_area_rel_residual": max_area_rel_residual,
        "max_sample_area_rel_residual_xyz": max_area_rel_xyz,
        "max_theoretical_net_area_rel_diff": max_theo_net_area_rel_diff,
        "sample_area_rel_residual_p95": rel_p95,
        "sample_area_rel_residual_p99": rel_p99,
        "rel_residual_over_tol_micro_segment_count": agg_rel_over_tol,
        "min_sample_net_area_mm2": min_sample_net_area,
        "max_normal_ray_residual_mm": max_normal_ray_residual,
        "total_resin_length_mm": total_len,
        "total_resin_e_mm": total_e,
        "total_gross_resin_volume_mm3": agg_gross_vol,
        "total_deducted_fiber_volume_mm3": agg_fiber_vol,
        "total_theoretical_fiber_volume_mm3": agg_theoretical_fiber_vol,
        "total_uncovered_fiber_volume_mm3": agg_uncovered_fiber_vol,
        "exclusive_fiber_volume_mm3": agg_exclusive_fiber_vol,
        "shared_demand_fiber_volume_mm3": agg_shared_demand_fiber_vol,
        "shared_overlap_fiber_volume_mm3": agg_shared_fiber_vol,
        "unallocated_fiber_volume_mm3": agg_unallocated_fiber_vol,
        "exclusive_shortfall_fiber_volume_mm3": agg_exclusive_shortfall_vol,
        "shared_unallocated_fiber_volume_mm3": agg_shared_unallocated_vol,
        "total_shortfall_fiber_volume_mm3": agg_total_shortfall_vol,
        "maxflow_invoked_count": agg_maxflow_invoked,
        "maxflow_augmented_mm3": agg_maxflow_augmented,
        "capacity_shortfall_event_count": len(agg_shortfall_events),
        "capacity_shortfall_events": agg_shortfall_events[:32],
        "stage1_overdeduction_refunded_mm3": agg_refunded_fiber_vol,
        "stage1_5_oblique_allocated_mm3": agg_allocated_fiber_vol,
        "fiber_balance_residual_mm3": agg_theoretical_fiber_vol - (agg_fiber_vol + agg_uncovered_fiber_vol),
        "fiber_volume_conservation_ratio": fiber_conservation_ratio,
        "fiber_volume_audit_by_layer": fiber_audit_by_layer,
        "total_net_resin_volume_mm3": agg_net_vol,
        "total_applied_resin_volume_mm3": agg_applied_vol,
        "clamp_positive_volume_mm3": agg_clamp_pos_vol,
        "clamp_negative_volume_mm3": agg_clamp_neg_vol,
        "clamp_net_volume_mm3": agg_clamp_pos_vol - agg_clamp_neg_vol,
        "clamp_positive_e_mm": agg_clamp_pos_e,
        "clamp_negative_e_mm": agg_clamp_neg_e,
        "clamp_net_e_mm": agg_clamp_pos_e - agg_clamp_neg_e,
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
    source_job.meta["dynamic_resin_geometry_skeleton_schema"] = "explicit_skeleton_v1"
    source_job.meta["dynamic_resin_geometry_skeleton_masks"] = skeleton_masks_by_layer
    source_job.meta["extrusion_compensation"] = {
        **report,
        "scope": (
            "micro-segment 3-D numerical volume estimation & adaptive E control points: "
            "exact surface-normal thickness, Gaussian curvature shell factor, "
            "tangent-plane adjacent overlap partitioning, and prepreg fiber solid volume deduction"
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
        "clamped_micro_segments": 0,
        "adaptive_subdivided_segments": 0,
        "adaptive_inserted_points": 0,
        "max_sample_area_residual_mm2": 0.0,
        "max_sample_area_rel_residual": 0.0,
        "max_sample_area_rel_residual_xyz": None,
        "max_theoretical_net_area_rel_diff": 0.0,
        "rel_residual_over_tol_micro_segments": 0,
        "min_sample_net_area_mm2": None,
        "max_normal_ray_residual_mm": 0.0,
        "length_with_fiber_mm": 0.0,
        "length_without_fiber_mm": 0.0,
        "e_with_fiber_mm": 0.0,
        "e_without_fiber_mm": 0.0,
        "gross_volume_mm3": 0.0,
        "fiber_deducted_volume_mm3": 0.0,
        "net_volume_mm3": 0.0,
        "applied_volume_mm3": 0.0,
        "clamp_positive_volume_mm3": 0.0,
        "clamp_negative_volume_mm3": 0.0,
        "clamp_net_volume_mm3": 0.0,
        "clamp_positive_e_mm": 0.0,
        "clamp_negative_e_mm": 0.0,
        "clamp_net_e_mm": 0.0,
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
