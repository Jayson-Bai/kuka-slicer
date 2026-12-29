"""Curvature-gated outer-arc extrusion compensation for continuous fiber paths.

Straight and near-straight sections (local geodesic curvature radius >=
``straight_radius_mm``) keep the exact legacy 1.0x centerline extrusion model.
Tighter corners smoothly ramp via a C1 smoothstep gate toward the parallel
outer-arc length multiplier ``1 + kappa_g * effective_half_width_mm``, capped
at ``max_extrusion_scale`` to avoid over-feeding / buckling inside tight bends.

When ``cap_extrusion_rate`` is enabled, the local path timing stretches through
a forward/backward reachable-speed envelope so TCP slows smoothly into corners
and the corner extrusion rate ``dE/dt`` never exceeds the nominal cruise rate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np


_EPS = 1e-12
_MIN_STEP_MM = 0.05
_MAX_STEP_MM = 0.25


@dataclass(frozen=True)
class FiberCornerCompensationConfig:
    """Configuration for fiber corner outer-arc extrusion compensation."""

    enabled: bool = False
    effective_half_width_mm: float = 0.5
    straight_radius_mm: float = 15.0
    corner_radius_mm: float = 8.0
    max_extrusion_scale: float = 1.25
    window_length_mm: float = 1.5
    cap_extrusion_rate: bool = True

    def __post_init__(self) -> None:
        half_w = float(self.effective_half_width_mm)
        straight_r = float(self.straight_radius_mm)
        corner_r = float(self.corner_radius_mm)
        max_scale = float(self.max_extrusion_scale)
        window_mm = float(self.window_length_mm)

        if not math.isfinite(half_w) or half_w < 0.0:
            raise ValueError("effective_half_width_mm must be finite and >= 0")
        if not math.isfinite(straight_r) or straight_r <= 0.0:
            raise ValueError("straight_radius_mm must be finite and > 0")
        if not math.isfinite(corner_r) or corner_r <= 0.0:
            raise ValueError("corner_radius_mm must be finite and > 0")
        if corner_r > straight_r + 1e-12:
            raise ValueError("corner_radius_mm must be <= straight_radius_mm")
        if not math.isfinite(max_scale) or max_scale < 1.0:
            raise ValueError("max_extrusion_scale must be finite and >= 1.0")
        if not math.isfinite(window_mm) or window_mm <= 0.0:
            raise ValueError("window_length_mm must be finite and > 0")

    def is_active(self) -> bool:
        """Return True only when compensation can change extrusion (> 1.0x)."""
        return (
            bool(self.enabled)
            and float(self.effective_half_width_mm) > 0.0
            and float(self.max_extrusion_scale) > 1.0
        )

    def analysis_step_mm(self) -> float:
        """Target maximum arc-length spacing for local curvature estimation."""
        return max(_MIN_STEP_MM, min(_MAX_STEP_MM, float(self.window_length_mm) / 6.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "effective_half_width_mm": float(self.effective_half_width_mm),
            "straight_radius_mm": float(self.straight_radius_mm),
            "corner_radius_mm": float(self.corner_radius_mm),
            "max_extrusion_scale": float(self.max_extrusion_scale),
            "window_length_mm": float(self.window_length_mm),
            "cap_extrusion_rate": bool(self.cap_extrusion_rate),
        }


def parse_fiber_corner_config(
    value: FiberCornerCompensationConfig | Mapping[str, Any] | None,
) -> Optional[FiberCornerCompensationConfig]:
    """Validate and convert an optional config object or dict."""
    if value is None:
        return None
    if isinstance(value, FiberCornerCompensationConfig):
        return value
    if isinstance(value, Mapping):
        defaults = FiberCornerCompensationConfig()
        return FiberCornerCompensationConfig(
            enabled=bool(value.get("enabled", defaults.enabled)),
            effective_half_width_mm=float(
                value.get("effective_half_width_mm", defaults.effective_half_width_mm)
            ),
            straight_radius_mm=float(
                value.get("straight_radius_mm", defaults.straight_radius_mm)
            ),
            corner_radius_mm=float(
                value.get("corner_radius_mm", defaults.corner_radius_mm)
            ),
            max_extrusion_scale=float(
                value.get("max_extrusion_scale", defaults.max_extrusion_scale)
            ),
            window_length_mm=float(
                value.get("window_length_mm", defaults.window_length_mm)
            ),
            cap_extrusion_rate=bool(
                value.get("cap_extrusion_rate", defaults.cap_extrusion_rate)
            ),
        )
    raise TypeError(
        "fiber_corner_compensation must be FiberCornerCompensationConfig, mapping, or None"
    )


def active_fiber_corner_config(
    value: FiberCornerCompensationConfig | Mapping[str, Any] | None,
) -> Optional[FiberCornerCompensationConfig]:
    """Return a validated config when active, or None when disabled/no-op."""
    parsed = parse_fiber_corner_config(value)
    if parsed is None or not parsed.is_active():
        return None
    return parsed


def kuka_abc_tool_normals(
    a_deg: np.ndarray,
    b_deg: np.ndarray,
    c_deg: np.ndarray,
) -> np.ndarray:
    """Compute unit tool-Z normals for KUKA A(Z)-B(Y)-C(X) angles in degrees.

    Matches ``kuka_orientation.kuka_abc_to_quaternion`` (``Rz(A) @ Ry(B) @ Rx(C)``)
    applied to the flat reference normal ``(0, 0, 1)``.
    """
    a_arr = np.asarray(a_deg, dtype=np.float64)
    b_arr = np.asarray(b_deg, dtype=np.float64)
    c_arr = np.asarray(c_deg, dtype=np.float64)
    n = a_arr.shape[0]
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    if np.all(np.abs(b_arr) <= _EPS) and np.all(np.abs(c_arr) <= _EPS):
        out = np.zeros((n, 3), dtype=np.float64)
        out[:, 2] = 1.0
        return out
    ar = np.deg2rad(a_arr)
    br = np.deg2rad(b_arr)
    cr = np.deg2rad(c_arr)
    ca, sa = np.cos(ar), np.sin(ar)
    cb, sb = np.cos(br), np.sin(br)
    cc, sc = np.cos(cr), np.sin(cr)
    nx = ca * sb * cc + sa * sc
    ny = sa * sb * cc - ca * sc
    nz = cb * cc
    normals = np.column_stack((nx, ny, nz))
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(norms > _EPS, normals / np.where(norms > _EPS, norms, 1.0), np.array([[0.0, 0.0, 1.0]]))


def quaternion_tool_normals(quaternions: Sequence[Tuple[float, float, float, float]]) -> np.ndarray:
    """Compute unit tool-Z normals ``R(q) @ [0, 0, 1]`` for ``(w, x, y, z)`` quaternions."""
    n = len(quaternions)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    q_arr = np.asarray(quaternions, dtype=np.float64)
    w = q_arr[:, 0]
    x = q_arr[:, 1]
    y = q_arr[:, 2]
    z = q_arr[:, 3]
    nx = 2.0 * (x * z + w * y)
    ny = 2.0 * (y * z - w * x)
    nz = 1.0 - 2.0 * (x * x + y * y)
    normals = np.column_stack((nx, ny, nz))
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(norms > _EPS, normals / np.where(norms > _EPS, norms, 1.0), np.array([[0.0, 0.0, 1.0]]))


def compute_geodesic_window_curvature(
    points_xyz: np.ndarray,
    arc_s: np.ndarray,
    normals: Optional[np.ndarray],
    window_length_mm: float,
) -> np.ndarray:
    """Estimate per-segment geodesic curvature ``kappa_g`` (1/mm) on an arc-length grid.

    For each segment ``[s[j], s[j+1]]`` with midpoint ``sm``, we evaluate the
    two half-window chords ``P(sm) - P(sm - h)`` and ``P(sm + h) - P(sm)``
    (clamped to ``[0, L]``), project both onto the tangent plane orthogonal to
    the local tool normal, and divide their turning angle by the exact chord
    midpoint separation ``0.5 * (s_right - s_left)``.

    On any circular arc of radius ``R`` (even near arc endpoints), this yields
    exact ``1 / R`` independent of input point spacing; on pure Z slopes whose
    bending lies in the normal plane, the geodesic projection yields ``0``.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    s_arr = np.asarray(arc_s, dtype=np.float64)
    n_pts = pts.shape[0]
    if n_pts < 2:
        return np.empty((0,), dtype=np.float64)
    n_segs = n_pts - 1
    total_len = float(s_arr[-1])
    if total_len <= _EPS:
        return np.zeros((n_segs,), dtype=np.float64)

    # Deduplicate zero-length steps for strictly increasing interpolation knots.
    keep = np.empty(n_pts, dtype=bool)
    keep[0] = True
    keep[1:] = np.diff(s_arr) > _EPS
    s_u = s_arr[keep]
    pts_u = pts[keep]
    if s_u.shape[0] < 3:
        return np.zeros((n_segs,), dtype=np.float64)

    half_win = 0.5 * float(window_length_mm)
    seg_ds = np.diff(s_arr)
    sm = 0.5 * (s_arr[:-1] + s_arr[1:])
    s_left = np.maximum(0.0, sm - half_win)
    s_right = np.minimum(total_len, sm + half_win)
    left_span = sm - s_left
    right_span = s_right - sm
    denom = 0.5 * (s_right - s_left)

    p_left = np.column_stack((
        np.interp(s_left, s_u, pts_u[:, 0]),
        np.interp(s_left, s_u, pts_u[:, 1]),
        np.interp(s_left, s_u, pts_u[:, 2]),
    ))
    p_mid = np.column_stack((
        np.interp(sm, s_u, pts_u[:, 0]),
        np.interp(sm, s_u, pts_u[:, 1]),
        np.interp(sm, s_u, pts_u[:, 2]),
    ))
    p_right = np.column_stack((
        np.interp(s_right, s_u, pts_u[:, 0]),
        np.interp(s_right, s_u, pts_u[:, 1]),
        np.interp(s_right, s_u, pts_u[:, 2]),
    ))

    v_prev = p_mid - p_left
    v_next = p_right - p_mid

    if normals is None:
        # Fast planar path: project onto XY plane (tool normal = +Z).
        u_prev_x = v_prev[:, 0]
        u_prev_y = v_prev[:, 1]
        u_next_x = v_next[:, 0]
        u_next_y = v_next[:, 1]
        norm_prev = np.hypot(u_prev_x, u_prev_y)
        norm_next = np.hypot(u_next_x, u_next_y)
        sin_mag = np.abs(u_prev_x * u_next_y - u_prev_y * u_next_x)
        cos_val = u_prev_x * u_next_x + u_prev_y * u_next_y
    else:
        norm_arr = np.asarray(normals, dtype=np.float64)
        n_mid = 0.5 * (norm_arr[:-1] + norm_arr[1:])
        n_len = np.linalg.norm(n_mid, axis=1, keepdims=True)
        n_mid = np.where(
            n_len > _EPS,
            n_mid / np.where(n_len > _EPS, n_len, 1.0),
            np.array([[0.0, 0.0, 1.0]]),
        )
        u_prev = v_prev - np.sum(v_prev * n_mid, axis=1, keepdims=True) * n_mid
        u_next = v_next - np.sum(v_next * n_mid, axis=1, keepdims=True) * n_mid
        norm_prev = np.linalg.norm(u_prev, axis=1)
        norm_next = np.linalg.norm(u_next, axis=1)
        cross = np.cross(u_prev, u_next)
        sin_mag = np.linalg.norm(cross, axis=1)
        cos_val = np.sum(u_prev * u_next, axis=1)

    valid = (
        (seg_ds > _EPS)
        & (left_span > 1e-9)
        & (right_span > 1e-9)
        & (denom > 1e-9)
        & (norm_prev > _EPS)
        & (norm_next > _EPS)
    )
    angle = np.where(valid, np.arctan2(sin_mag, cos_val), 0.0)
    return np.where(valid, angle / np.where(valid, denom, 1.0), 0.0)


def _eval_three_point_spatial_curvature(
    s_u: np.ndarray,
    pts_u: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    s_c: np.ndarray,
    seg_ds: np.ndarray,
) -> np.ndarray:
    """Evaluate 3D turning-angle spatial curvature at ordered arc triplets ``(s_a, s_b, s_c)``."""
    left_span = s_b - s_a
    right_span = s_c - s_b
    denom = 0.5 * (s_c - s_a)

    p_a = np.column_stack((
        np.interp(s_a, s_u, pts_u[:, 0]),
        np.interp(s_a, s_u, pts_u[:, 1]),
        np.interp(s_a, s_u, pts_u[:, 2]),
    ))
    p_b = np.column_stack((
        np.interp(s_b, s_u, pts_u[:, 0]),
        np.interp(s_b, s_u, pts_u[:, 1]),
        np.interp(s_b, s_u, pts_u[:, 2]),
    ))
    p_c = np.column_stack((
        np.interp(s_c, s_u, pts_u[:, 0]),
        np.interp(s_c, s_u, pts_u[:, 1]),
        np.interp(s_c, s_u, pts_u[:, 2]),
    ))

    v_prev = p_b - p_a
    v_next = p_c - p_b
    norm_prev = np.linalg.norm(v_prev, axis=1)
    norm_next = np.linalg.norm(v_next, axis=1)
    sin_mag = np.linalg.norm(np.cross(v_prev, v_next), axis=1)
    cos_val = np.sum(v_prev * v_next, axis=1)

    valid = (
        (seg_ds > _EPS)
        & (left_span > 1e-9)
        & (right_span > 1e-9)
        & (denom > 1e-9)
        & (norm_prev > _EPS)
        & (norm_next > _EPS)
    )
    angle = np.where(valid, np.arctan2(sin_mag, cos_val), 0.0)
    return np.where(valid, angle / np.where(valid, denom, 1.0), 0.0)


def compute_spatial_window_curvature(
    points_xyz: np.ndarray,
    arc_s: np.ndarray,
    window_length_mm: float,
) -> np.ndarray:
    """Estimate per-segment full 3D spatial curvature ``kappa_3d`` (1/mm) on an arc-length grid.

    Unlike ``compute_geodesic_window_curvature``, this keeps the out-of-plane
    surface normal bending component so ``kappa_3d = sqrt(kappa_g^2 + kappa_n^2)``
    accurately bounds 3D centripetal acceleration ``v^2 * kappa_3d <= a_n_max``.

    To prevent line-to-arc tangent dilution (where a wide symmetric window
    straddles the tangent point and reports ``~0.5 / R`` right after arc entry),
    smoothly curved segments also evaluate chord-matched local symmetric,
    inward-forward, and inward-backward 3-point windows whose half-span never
    drops below the local true polyline chord length or ``0.05 mm`` (preventing
    artificial vertex spikes on coarse polylines or sharp corners).
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    s_arr = np.asarray(arc_s, dtype=np.float64)
    n_pts = pts.shape[0]
    if n_pts < 2:
        return np.empty((0,), dtype=np.float64)
    n_segs = n_pts - 1
    total_len = float(s_arr[-1])
    if total_len <= _EPS:
        return np.zeros((n_segs,), dtype=np.float64)

    keep = np.empty(n_pts, dtype=bool)
    keep[0] = True
    keep[1:] = np.diff(s_arr) > _EPS
    s_u = s_arr[keep]
    pts_u = pts[keep]
    if s_u.shape[0] < 3:
        return np.zeros((n_segs,), dtype=np.float64)

    half_win = 0.5 * float(window_length_mm)
    seg_ds = np.diff(s_arr)
    sm = 0.5 * (s_arr[:-1] + s_arr[1:])

    # 1. Baseline symmetric window curvature (matches window_length_mm).
    s_left = np.maximum(0.0, sm - half_win)
    s_right = np.minimum(total_len, sm + half_win)
    kappa = _eval_three_point_spatial_curvature(s_u, pts_u, s_left, sm, s_right, seg_ds)

    # 2. Identify true non-collinear geometric chords along the deduplicated curve.
    du_xyz = np.diff(pts_u, axis=0)
    du_len = np.linalg.norm(du_xyz, axis=1)
    t_u = du_xyz / np.where(du_len[:, None] > _EPS, du_len[:, None], 1.0)
    n_u = s_u.shape[0]
    is_bend = np.zeros(n_u, dtype=bool)
    is_bend[0] = True
    is_bend[-1] = True
    if n_u > 2:
        cos_turn = np.sum(t_u[:-1] * t_u[1:], axis=1)
        is_bend[1:-1] = cos_turn < (1.0 - 1e-8)
    bend_s = s_u[is_bend]
    if bend_s.shape[0] >= 3 and half_win > 0.05:
        chord_lens = np.diff(bend_s)
        n_chords = chord_lens.shape[0]
        chord_idx = np.clip(
            np.searchsorted(bend_s[1:], sm, side="right"),
            0,
            n_chords - 1,
        )
        c_curr = chord_lens[chord_idx]
        c_prev = np.where(chord_idx > 0, chord_lens[np.maximum(0, chord_idx - 1)], half_win * 2.0)
        c_next = np.where(
            chord_idx + 1 < n_chords,
            chord_lens[np.minimum(n_chords - 1, chord_idx + 1)],
            half_win * 2.0,
        )
        short_thresh = 0.8 * half_win
        min_local_h = 0.05

        # Local chord-matched symmetric window (active only on multi-chord curved arcs).
        c_sym_neighbor = np.minimum(c_prev, c_next)
        h_sym = np.minimum(half_win, np.maximum(min_local_h, np.maximum(c_curr, c_sym_neighbor)))
        use_sym = (c_curr < short_thresh) & (c_sym_neighbor < short_thresh) & (h_sym < half_win - 1e-9)
        if np.any(use_sym):
            k_sym = _eval_three_point_spatial_curvature(
                s_u,
                pts_u,
                np.maximum(0.0, sm - h_sym),
                sm,
                np.minimum(total_len, sm + h_sym),
                seg_ds,
            )
            kappa = np.where(use_sym, np.maximum(kappa, k_sym), kappa)

        # Inward-forward window [sm, sm + h, sm + 2h] eliminates entry-tangent dilution.
        h_fwd = np.minimum(half_win, np.maximum(min_local_h, np.maximum(c_curr, c_next)))
        use_fwd = (
            (c_curr < short_thresh)
            & (c_next < short_thresh)
            & (sm + 2.0 * h_fwd <= total_len + 1e-9)
        )
        if np.any(use_fwd):
            k_fwd = _eval_three_point_spatial_curvature(
                s_u,
                pts_u,
                sm,
                np.minimum(total_len, sm + h_fwd),
                np.minimum(total_len, sm + 2.0 * h_fwd),
                seg_ds,
            )
            kappa = np.where(use_fwd, np.maximum(kappa, k_fwd), kappa)

        # Inward-backward window [sm - 2h, sm - h, sm] eliminates exit-tangent dilution.
        h_bwd = np.minimum(half_win, np.maximum(min_local_h, np.maximum(c_curr, c_prev)))
        use_bwd = (
            (c_curr < short_thresh)
            & (c_prev < short_thresh)
            & (sm - 2.0 * h_bwd >= -1e-9)
        )
        if np.any(use_bwd):
            k_bwd = _eval_three_point_spatial_curvature(
                s_u,
                pts_u,
                np.maximum(0.0, sm - 2.0 * h_bwd),
                np.maximum(0.0, sm - h_bwd),
                sm,
                seg_ds,
            )
            kappa = np.where(use_bwd, np.maximum(kappa, k_bwd), kappa)

    return kappa


def compute_corner_extrusion_multipliers(
    curvature: np.ndarray,
    config: FiberCornerCompensationConfig,
) -> np.ndarray:
    """Map geodesic curvature ``kappa_g`` (1/mm) to outer-arc multipliers."""
    kappa = np.maximum(0.0, np.asarray(curvature, dtype=np.float64))
    if not config.is_active() or kappa.size == 0:
        return np.ones_like(kappa, dtype=np.float64)

    k_low = 1.0 / float(config.straight_radius_mm)
    k_high = 1.0 / float(config.corner_radius_mm)
    if abs(k_high - k_low) <= _EPS:
        gate = np.where(kappa >= k_high - _EPS, 1.0, 0.0)
    else:
        t = np.clip((kappa - k_low) / (k_high - k_low), 0.0, 1.0)
        gate = t * t * (3.0 - 2.0 * t)

    raw_scale = 1.0 + gate * kappa * float(config.effective_half_width_mm)
    return np.clip(raw_scale, 1.0, float(config.max_extrusion_scale))


def apply_corner_extrusion_profile(
    points_xyz: np.ndarray,
    arc_s: np.ndarray,
    normals: Optional[np.ndarray],
    base_e: np.ndarray,
    config: FiberCornerCompensationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute compensated cumulative E and per-segment speed-cap scales.

    Only positive-extrusion micro-segments (``delta_e > 0``) are amplified by
    the outer-arc multiplier; zero-E connectors and negative increments are
    preserved untouched.

    Returns ``(compensated_e, multipliers, timing_scales)`` where
    ``compensated_e`` has shape ``(N,)`` and ``multipliers`` / ``timing_scales``
    have shape ``(N - 1,)``.
    """
    e_base = np.asarray(base_e, dtype=np.float64)
    n_pts = e_base.shape[0]
    if n_pts < 2:
        return e_base.copy(), np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    if not config.is_active():
        ones = np.ones((n_pts - 1,), dtype=np.float64)
        return e_base.copy(), ones, ones.copy()

    curvature = compute_geodesic_window_curvature(
        points_xyz,
        arc_s,
        normals,
        config.window_length_mm,
    )
    multipliers = compute_corner_extrusion_multipliers(curvature, config)
    base_de = np.diff(e_base)
    positive = base_de > _EPS
    applied_scale = np.where(positive, multipliers, 1.0)
    comp_de = base_de * applied_scale
    comp_e = np.empty(n_pts, dtype=np.float64)
    comp_e[0] = e_base[0]
    comp_e[1:] = e_base[0] + np.cumsum(comp_de)

    timing_scales = (
        applied_scale.copy()
        if config.cap_extrusion_rate
        else np.ones((n_pts - 1,), dtype=np.float64)
    )
    return comp_e, applied_scale, timing_scales


def subdivide_polyline_for_corner_analysis(
    points_xyz: np.ndarray,
    seg_lengths: Sequence[float],
    base_e_vertices: np.ndarray,
    max_step_mm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide only segments longer than ``max_step_mm`` while keeping all vertices.

    This prevents a long straight edge adjacent to a tight arc (e.g. a 50 mm
    straight leading into an R=5 mm bubble turn) from smearing corner curvature
    across the entire straight segment.

    Returns ``(grid_xyz, grid_s, grid_base_e, grid_seg_idx, grid_local_t)``
    where ``grid_seg_idx[k]`` and ``grid_local_t[k]`` map each grid point back
    to its original polyline edge ``[orig_idx, orig_idx + 1]`` for exact pose
    SLERP interpolation.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    e_v = np.asarray(base_e_vertices, dtype=np.float64)
    seg_len_arr = np.asarray(seg_lengths, dtype=np.float64)
    n_segs = seg_len_arr.shape[0]
    if n_segs == 0:
        return (
            pts.copy(),
            np.zeros((pts.shape[0],), dtype=np.float64),
            e_v.copy(),
            np.zeros((pts.shape[0],), dtype=np.int64),
            np.zeros((pts.shape[0],), dtype=np.float64),
        )

    step_cap = max(_MIN_STEP_MM, float(max_step_mm))
    counts = np.maximum(1, np.ceil(seg_len_arr / step_cap).astype(np.int64))
    total_sub = int(counts.sum())
    n_grid = total_sub + 1

    grid_xyz = np.empty((n_grid, 3), dtype=np.float64)
    grid_s = np.empty((n_grid,), dtype=np.float64)
    grid_e = np.empty((n_grid,), dtype=np.float64)
    grid_seg_idx = np.empty((n_grid,), dtype=np.int64)
    grid_local_t = np.empty((n_grid,), dtype=np.float64)

    grid_xyz[0] = pts[0]
    grid_s[0] = 0.0
    grid_e[0] = e_v[0]
    grid_seg_idx[0] = 0
    grid_local_t[0] = 0.0

    cursor = 1
    cum_s = 0.0
    for seg_i in range(n_segs):
        n_sub = int(counts[seg_i])
        seg_len = float(seg_len_arr[seg_i])
        p0 = pts[seg_i]
        dp = pts[seg_i + 1] - p0
        e0 = float(e_v[seg_i])
        de = float(e_v[seg_i + 1] - e0)
        if n_sub == 1:
            cum_s += seg_len
            grid_xyz[cursor] = pts[seg_i + 1]
            grid_s[cursor] = cum_s
            grid_e[cursor] = e_v[seg_i + 1]
            grid_seg_idx[cursor] = seg_i
            grid_local_t[cursor] = 1.0
            cursor += 1
        else:
            fracs = np.arange(1, n_sub + 1, dtype=np.float64) / float(n_sub)
            end = cursor + n_sub
            grid_xyz[cursor:end] = p0[None, :] + fracs[:, None] * dp[None, :]
            grid_s[cursor:end] = cum_s + fracs * seg_len
            grid_e[cursor:end] = e0 + fracs * de
            grid_seg_idx[cursor:end] = seg_i
            grid_local_t[cursor:end] = fracs
            grid_xyz[end - 1] = pts[seg_i + 1]
            grid_e[end - 1] = e_v[seg_i + 1]
            grid_local_t[end - 1] = 1.0
            cum_s += seg_len
            grid_s[end - 1] = cum_s
            cursor = end

    return grid_xyz, grid_s, grid_e, grid_seg_idx, grid_local_t


def compute_smoothed_timing_increments(
    distances_mm: Sequence[float] | np.ndarray,
    *,
    target_velocity: float,
    t_acc: float,
    t_dec: float,
    angles_deg: Optional[Sequence[float] | np.ndarray] = None,
    max_angular_speed_deg_s: Optional[float] = None,
    timing_scales: Optional[Sequence[float] | np.ndarray] = None,
) -> list[float]:
    """Build look-ahead timing increments combining orientation and extrusion caps.

    Matches the reachable-speed forward/backward envelope of Core's pose
    retimer: when ``timing_scales[i] > 1.0`` (from corner outer-arc extrusion),
    local TCP speed is capped at ``target_velocity / timing_scales[i]`` so that
    corner extrusion speed ``dE/dt`` stays <= nominal cruise extrusion speed,
    with smooth acceleration/deceleration ramps governed by ``t_acc``/``t_dec``.
    """
    distances = [max(0.0, float(v)) for v in distances_mm]
    n = len(distances)
    if n == 0:
        return []

    has_angles = angles_deg is not None and max_angular_speed_deg_s is not None
    if has_angles:
        angles = [max(0.0, float(v)) for v in angles_deg]  # type: ignore[union-attr]
        if len(angles) != n:
            raise ValueError("timing distances and angles must have equal lengths")
    else:
        angles = [0.0] * n

    has_scales = timing_scales is not None
    if has_scales:
        scales = [max(1.0, float(v)) for v in timing_scales]  # type: ignore[union-attr]
        if len(scales) != n:
            raise ValueError("timing distances and timing_scales must have equal lengths")
    else:
        scales = [1.0] * n

    if not has_angles and all(scale <= 1.0 + _EPS for scale in scales):
        return distances

    v_target = float(target_velocity)
    caps = []
    for distance, angle, scale in zip(distances, angles, scales):
        cap = v_target
        if distance > _EPS:
            if has_angles and angle > 0.0:
                equivalent = v_target * angle / float(max_angular_speed_deg_s)  # type: ignore[arg-type]
                cap = min(cap, v_target * distance / math.hypot(distance, equivalent))
            if scale > 1.0 + _EPS:
                cap = min(cap, v_target / scale)
        caps.append(cap)

    if t_dec > 0.0:
        deceleration = v_target / float(t_dec)
        for index in range(n - 2, -1, -1):
            reachable = math.sqrt(
                caps[index + 1] ** 2 + 2.0 * deceleration * distances[index]
            )
            if reachable < caps[index]:
                caps[index] = reachable
    if t_acc > 0.0:
        acceleration = v_target / float(t_acc)
        for index in range(1, n):
            reachable = math.sqrt(
                caps[index - 1] ** 2 + 2.0 * acceleration * distances[index - 1]
            )
            if reachable < caps[index]:
                caps[index] = reachable

    increments = []
    for distance, angle, cap in zip(distances, angles, caps):
        required_time = 0.0
        if distance > _EPS:
            required_time = distance / max(cap, _EPS)
        if has_angles and angle > _EPS:
            required_time = max(
                required_time, angle / float(max_angular_speed_deg_s)  # type: ignore[arg-type]
            )
        increments.append(v_target * required_time)
    return increments


def map_timing_fraction_to_arc_fraction(
    r: float | np.ndarray,
    v0: float | np.ndarray,
    v1: float | np.ndarray,
    *,
    a0: float | np.ndarray | None = None,
    a1: float | np.ndarray | None = None,
    dt_seg: float | np.ndarray | None = None,
) -> float | np.ndarray:
    """Exact C1-speed / C0-accel map from normalized timing progress ``r in [0, 1]``
    to normalized arc-length fraction ``local in [0, 1]``.

    When nodal accelerations ``(a0, a1)`` and segment duration ``dt_seg`` are provided,
    evaluates the closed-form quartic integral of the cubic Hermite velocity profile
    matching ``v(0)=v0, v(1)=v1, a(0)=a0, a(1)=a1`` across every segment boundary.
    Otherwise reduces to the exact constant-acceleration quadratic map.
    """
    use_hermite = a0 is not None and a1 is not None and dt_seg is not None
    if (
        isinstance(r, np.ndarray)
        or isinstance(v0, np.ndarray)
        or isinstance(v1, np.ndarray)
        or (use_hermite and (isinstance(a0, np.ndarray) or isinstance(a1, np.ndarray) or isinstance(dt_seg, np.ndarray)))
    ):
        r_arr = np.clip(np.asarray(r, dtype=np.float64), 0.0, 1.0)
        v0_arr = np.asarray(v0, dtype=np.float64)
        v1_arr = np.asarray(v1, dtype=np.float64)
        if use_hermite:
            a0_arr = np.asarray(a0, dtype=np.float64)
            a1_arr = np.asarray(a1, dtype=np.float64)
            dt_arr = np.asarray(dt_seg, dtype=np.float64)
            m0 = dt_arr * a0_arr
            m1 = dt_arr * a1_arr
            dv = v1_arr - v0_arr
            total = 0.5 * (v0_arr + v1_arr) + (m0 - m1) / 12.0
            safe_tot = np.where(total > _EPS, total, 1.0)
            r2 = r_arr * r_arr
            r3 = r2 * r_arr
            r4 = r3 * r_arr
            num = (
                v0_arr * r_arr
                + 0.5 * m0 * r2
                + ((3.0 * dv - 2.0 * m0 - m1) / 3.0) * r3
                + ((m0 + m1 - 2.0 * dv) / 4.0) * r4
            )
            return np.clip(np.where(total > _EPS, num / safe_tot, r_arr), 0.0, 1.0)
        denom = v0_arr + v1_arr
        safe_denom = np.where(denom > _EPS, denom, 1.0)
        mapped = (2.0 * v0_arr * r_arr + (v1_arr - v0_arr) * (r_arr * r_arr)) / safe_denom
        return np.clip(np.where(denom > _EPS, mapped, r_arr), 0.0, 1.0)
    r_f = max(0.0, min(1.0, float(r)))
    v0_f = float(v0)
    v1_f = float(v1)
    if use_hermite:
        dt_f = float(dt_seg)  # type: ignore[arg-type]
        m0_f = dt_f * float(a0)  # type: ignore[arg-type]
        m1_f = dt_f * float(a1)  # type: ignore[arg-type]
        dv_f = v1_f - v0_f
        tot_f = 0.5 * (v0_f + v1_f) + (m0_f - m1_f) / 12.0
        if tot_f <= _EPS:
            return r_f
        r2 = r_f * r_f
        r3 = r2 * r_f
        r4 = r3 * r_f
        num_f = (
            v0_f * r_f
            + 0.5 * m0_f * r2
            + ((3.0 * dv_f - 2.0 * m0_f - m1_f) / 3.0) * r3
            + ((m0_f + m1_f - 2.0 * dv_f) / 4.0) * r4
        )
        return max(0.0, min(1.0, num_f / tot_f))
    denom_f = v0_f + v1_f
    if denom_f <= _EPS:
        return r_f
    val = (2.0 * v0_f * r_f + (v1_f - v0_f) * r_f * r_f) / denom_f
    return max(0.0, min(1.0, val))


@dataclass(frozen=True)
class ContinuousSpeedMapping:
    """Nodal speed & acceleration state driving C0-continuous speed and accel arc lookup."""

    node_speeds: np.ndarray
    node_accels: np.ndarray
    seg_dts: np.ndarray


def compute_continuous_speed_timing_profile(
    distances_mm: Sequence[float] | np.ndarray,
    *,
    target_velocity: float,
    t_acc: float,
    t_dec: float,
    angles_deg: Optional[Sequence[float] | np.ndarray] = None,
    max_angular_speed_deg_s: Optional[float] = None,
    timing_scales: Optional[Sequence[float] | np.ndarray] = None,
    geodesic_curvatures: Optional[Sequence[float] | np.ndarray] = None,
    spatial_curvatures: Optional[Sequence[float] | np.ndarray] = None,
    max_tangential_accel_mm_s2: Optional[float] = None,
    max_tangential_decel_mm_s2: Optional[float] = None,
    max_normal_accel_mm_s2: Optional[float] = None,
    max_jerk_mm_s3: Optional[float] = None,
) -> tuple[np.ndarray, ContinuousSpeedMapping]:
    """Compute C0-continuous nodal speeds ``v_0..v_n``, nodal accels ``a_0..a_n``,
    and exact cubic-Hermite velocity timing increments.

    Combines five independent physical speed limits at every segment before lifting to nodes:
    1. Nominal feedrate ``v_target``
    2. Curvature / outer-arc extrusion timing scale ``v_target / timing_scales[k]``
    3. Tool-axis orientation speed ``max_angular_speed_deg_s``
    4. Optional normal acceleration ceiling ``sqrt(max_normal_accel_mm_s2 / kappa_g)``
    5. Forward/backward nodal tangential acceleration/deceleration limits
       ``(a_acc, a_dec)`` plus shape-preserving Hermite nodal accelerations so both
       speed and acceleration remain C0-continuous across every segment boundary.

    Returns ``(timing_increments[n], ContinuousSpeedMapping)``.
    """
    ds = np.maximum(0.0, np.asarray(distances_mm, dtype=np.float64))
    n = int(ds.size)
    v_target = max(_EPS, float(target_velocity))
    if n == 0:
        empty_map = ContinuousSpeedMapping(
            node_speeds=np.array([v_target], dtype=np.float64),
            node_accels=np.zeros(1, dtype=np.float64),
            seg_dts=np.zeros(0, dtype=np.float64),
        )
        return np.zeros(0, dtype=np.float64), empty_map

    has_angles = angles_deg is not None and max_angular_speed_deg_s is not None and float(max_angular_speed_deg_s) > 0.0
    if has_angles:
        ang = np.maximum(0.0, np.asarray(angles_deg, dtype=np.float64))
        if ang.size != n:
            raise ValueError("timing distances and angles must have equal lengths")
    else:
        ang = np.zeros(n, dtype=np.float64)

    if timing_scales is not None:
        scales = np.maximum(1.0, np.asarray(timing_scales, dtype=np.float64))
        if scales.size != n:
            raise ValueError("timing distances and timing_scales must have equal lengths")
    else:
        scales = np.ones(n, dtype=np.float64)

    has_normal_cap = (
        max_normal_accel_mm_s2 is not None
        and float(max_normal_accel_mm_s2) > 0.0
        and (geodesic_curvatures is not None or spatial_curvatures is not None)
    )
    if has_normal_cap:
        kappa = np.zeros(n, dtype=np.float64)
        if geodesic_curvatures is not None:
            g_kappa = np.maximum(0.0, np.asarray(geodesic_curvatures, dtype=np.float64))
            if g_kappa.size != n:
                raise ValueError("timing distances and geodesic_curvatures must have equal lengths")
            kappa = np.maximum(kappa, g_kappa)
        if spatial_curvatures is not None:
            s_kappa = np.maximum(0.0, np.asarray(spatial_curvatures, dtype=np.float64))
            if s_kappa.size != n:
                raise ValueError("timing distances and spatial_curvatures must have equal lengths")
            kappa = np.maximum(kappa, s_kappa)
    else:
        kappa = np.zeros(n, dtype=np.float64)

    # 1. Unified per-segment speed upper bound.
    seg_caps = np.full(n, v_target, dtype=np.float64)
    pos_ds = ds > _EPS
    if has_angles:
        w_max = float(max_angular_speed_deg_s)  # type: ignore[arg-type]
        ang_pos = pos_ds & (ang > 0.0)
        if np.any(ang_pos):
            equiv = v_target * ang[ang_pos] / w_max
            v_orient = v_target * ds[ang_pos] / np.hypot(ds[ang_pos], equiv)
            seg_caps[ang_pos] = np.minimum(seg_caps[ang_pos], v_orient)
    scaled_pos = pos_ds & (scales > 1.0 + _EPS)
    if np.any(scaled_pos):
        seg_caps[scaled_pos] = np.minimum(seg_caps[scaled_pos], v_target / scales[scaled_pos])
    if has_normal_cap:
        a_n_max = float(max_normal_accel_mm_s2)  # type: ignore[arg-type]
        k_pos = pos_ds & (kappa > 1e-9)
        if np.any(k_pos):
            seg_caps[k_pos] = np.minimum(seg_caps[k_pos], np.sqrt(a_n_max / kappa[k_pos]))

    # Fast identity path when no segment is capped (straight / gentle arcs).
    if not has_angles and bool(np.all(seg_caps >= v_target - 1e-9)):
        ident_map = ContinuousSpeedMapping(
            node_speeds=np.full(n + 1, v_target, dtype=np.float64),
            node_accels=np.zeros(n + 1, dtype=np.float64),
            seg_dts=ds / v_target,
        )
        return ds.copy(), ident_map

    min_v_floor = max(1e-4, 0.02 * v_target)
    seg_caps = np.maximum(seg_caps, min_v_floor)

    # 2. Lift segment caps conservatively to nodal caps v_cap[0..n].
    v_cap = np.empty(n + 1, dtype=np.float64)
    v_cap[0] = seg_caps[0]
    v_cap[n] = seg_caps[n - 1]
    if n > 1:
        v_cap[1:n] = np.minimum(seg_caps[:-1], seg_caps[1:])

    # 3. Resolve independent tangential acceleration / deceleration bounds.
    # Leave a small 4% headroom for Hermite cubic shoulder rounding so sampled 4 ms
    # peak acceleration never exceeds the configured ceiling.
    a_acc_raw = (
        float(max_tangential_accel_mm_s2)
        if (max_tangential_accel_mm_s2 is not None and float(max_tangential_accel_mm_s2) > 0.0)
        else (v_target / float(t_acc) if t_acc > 0.0 else 0.0)
    )
    a_dec_raw = (
        float(max_tangential_decel_mm_s2)
        if (max_tangential_decel_mm_s2 is not None and float(max_tangential_decel_mm_s2) > 0.0)
        else (v_target / float(t_dec) if t_dec > 0.0 else 0.0)
    )
    a_acc = 0.95 * a_acc_raw
    a_dec = 0.95 * a_dec_raw

    j_env = (
        0.48 * float(max_jerk_mm_s3)
        if (max_jerk_mm_s3 is not None and float(max_jerk_mm_s3) > 0.0)
        else 0.0
    )

    def _apply_accel_passes(v_in: np.ndarray) -> np.ndarray:
        v_out = v_in.copy()
        if a_dec > 0.0:
            dec_cur = 0.0
            for k in range(n - 1, -1, -1):
                ds_k = float(ds[k])
                if ds_k <= _EPS:
                    continue
                v_next = float(v_out[k + 1])
                v_curr = float(v_out[k])
                if v_curr <= v_next + 1e-12:
                    dec_cur = 0.0
                    continue
                if j_env > 0.0:
                    dt_est = ds_k / max(v_next, min_v_floor)
                    dec_next = min(a_dec, dec_cur + j_env * dt_est)
                    dec_mid = 0.5 * (dec_cur + dec_next)
                else:
                    dec_next = a_dec
                    dec_mid = a_dec
                reach = math.sqrt(v_next * v_next + 2.0 * dec_mid * ds_k)
                if reach < v_curr:
                    v_out[k] = reach
                    dec_cur = dec_next
                else:
                    dec_act = (v_curr * v_curr - v_next * v_next) / (2.0 * ds_k)
                    dec_cur = min(dec_next, max(0.0, dec_act))
        if a_acc > 0.0:
            acc_cur = 0.0
            for k in range(n):
                ds_k = float(ds[k])
                if ds_k <= _EPS:
                    continue
                v_prev = float(v_out[k])
                v_curr = float(v_out[k + 1])
                if v_curr <= v_prev + 1e-12:
                    acc_cur = 0.0
                    continue
                if j_env > 0.0:
                    dt_est = ds_k / max(v_prev, min_v_floor)
                    acc_next = min(a_acc, acc_cur + j_env * dt_est)
                    acc_mid = 0.5 * (acc_cur + acc_next)
                else:
                    acc_next = a_acc
                    acc_mid = a_acc
                reach = math.sqrt(v_prev * v_prev + 2.0 * acc_mid * ds_k)
                if reach < v_curr:
                    v_out[k + 1] = reach
                    acc_cur = acc_next
                else:
                    acc_act = (v_curr * v_curr - v_prev * v_prev) / (2.0 * ds_k)
                    acc_cur = min(acc_next, max(0.0, acc_act))
        return np.maximum(v_out, min_v_floor)

    v_nodes = _apply_accel_passes(v_cap)

    # 4. Safe cap-respecting non-uniform Laplacian shoulder smoothing (exact on linear ramps
    # across unequal segment lengths) so speed & acceleration stay smooth without grid artifacts.
    if n >= 3 and float(np.max(v_nodes) - np.min(v_nodes)) > 1e-6:
        med_ds = float(np.median(ds[pos_ds])) if np.any(pos_ds) else 0.25
        ds_l = ds[:-1]
        ds_r = ds[1:]
        ds_sum = ds_l + ds_r
        safe_dsum = np.where(ds_sum > _EPS, ds_sum, 1.0)
        w_l = np.where(ds_sum > _EPS, ds_r / safe_dsum, 0.5)
        w_r = np.where(ds_sum > _EPS, ds_l / safe_dsum, 0.5)

        def _nonuniform_smooth_step(v_cur: np.ndarray) -> np.ndarray:
            v_lin = w_l * v_cur[:-2] + w_r * v_cur[2:]
            v_next = v_cur.copy()
            v_next[1:-1] = np.minimum(v_cap[1:-1], 0.5 * v_cur[1:-1] + 0.5 * v_lin)
            return v_next

        def _nonuniform_concave_only_smooth_step(v_cur: np.ndarray) -> np.ndarray:
            """Downward-only Laplacian smoothing: rounds convex speed peaks without lifting concave S-curve troughs."""
            v_lin = w_l * v_cur[:-2] + w_r * v_cur[2:]
            v_next = v_cur.copy()
            v_next[1:-1] = np.minimum(v_cur[1:-1], 0.5 * v_cur[1:-1] + 0.5 * v_lin)
            return v_next

        if max_jerk_mm_s3 is not None and float(max_jerk_mm_s3) > 0.0:
            j_lim = float(max_jerk_mm_s3)
            for _ in range(360):
                dt_seg = np.where(pos_ds, 2.0 * ds / np.maximum(v_nodes[:-1] + v_nodes[1:], _EPS), 0.0)
                a_seg_chk = np.where(
                    dt_seg > _EPS,
                    (v_nodes[1:] - v_nodes[:-1]) / np.where(dt_seg > _EPS, dt_seg, 1.0),
                    0.0,
                )
                dt_mid = 0.5 * (dt_seg[:-1] + dt_seg[1:])
                j_arr = np.where(
                    dt_mid > _EPS,
                    np.abs(a_seg_chk[1:] - a_seg_chk[:-1]) / np.where(dt_mid > _EPS, dt_mid, 1.0),
                    0.0,
                )
                if float(np.max(j_arr)) <= 0.50 * j_lim:
                    break
                v_nodes = _nonuniform_concave_only_smooth_step(v_nodes)
            for _ in range(6):
                v_nodes = _nonuniform_concave_only_smooth_step(v_nodes)
        else:
            n_passes = max(8, min(48, int(round(2.0 * (0.90 / max(med_ds, 0.15)) ** 2))))
            for _ in range(n_passes):
                v_nodes = _nonuniform_smooth_step(v_nodes)
            v_nodes = _apply_accel_passes(v_nodes)
            for _ in range(4):
                v_nodes = _nonuniform_smooth_step(v_nodes)

    # 5. Shape-preserving Fritsch-Carlson nodal accelerations so both velocity and
    # tangential acceleration are C0-continuous across every segment boundary without overshoot.
    v_avg = 0.5 * (v_nodes[:-1] + v_nodes[1:])
    dt_base = np.where(pos_ds, ds / np.maximum(v_avg, _EPS), 0.0)
    a_seg = np.where(dt_base > _EPS, (v_nodes[1:] - v_nodes[:-1]) / np.where(dt_base > _EPS, dt_base, 1.0), 0.0)
    a_nodes = np.zeros(n + 1, dtype=np.float64)
    if n >= 2:
        a_l = a_seg[:-1]
        a_r = a_seg[1:]
        same_sign = (a_l * a_r) > 1e-12
        denom_h = a_l + a_r
        safe_dh = np.where(same_sign & (np.abs(denom_h) > 1e-12), denom_h, 1.0)
        a_harm = np.where(same_sign, (2.0 * a_l * a_r) / safe_dh, 0.0)
        if a_acc_raw > 0.0:
            a_harm = np.minimum(a_harm, a_acc_raw)
        if a_dec_raw > 0.0:
            a_harm = np.maximum(a_harm, -a_dec_raw)
        a_nodes[1:n] = a_harm

    # Exact closed-form segment durations satisfying:
    #   ds_k = dt_k * (0.5*(v_k + v_{k+1}) + dt_k * (a_k - a_{k+1}) / 12)
    c1 = v_avg
    c2 = (a_nodes[:-1] - a_nodes[1:]) / 12.0
    disc = c1 * c1 + 4.0 * c2 * ds
    safe_hermite = pos_ds & (disc > 0.25 * c1 * c1)
    dt_segs = np.where(
        safe_hermite,
        (2.0 * ds) / np.maximum(c1 + np.sqrt(np.maximum(disc, 0.0)), _EPS),
        dt_base,
    )
    # If any segment failed the discriminant safety margin, fall back cleanly to a=0 on its endpoints.
    if not bool(np.all(safe_hermite | (~pos_ds))):
        bad = pos_ds & (~safe_hermite)
        a_nodes[:-1] = np.where(bad, 0.0, a_nodes[:-1])
        a_nodes[1:] = np.where(bad, 0.0, a_nodes[1:])
        dt_segs = np.where(bad, dt_base, dt_segs)

    if has_angles:
        w_max = float(max_angular_speed_deg_s)  # type: ignore[arg-type]
        ang_dt = np.where(ang > _EPS, ang / w_max, 0.0)
        ang_dom = ang_dt > dt_segs + 1e-12
        if np.any(ang_dom):
            dt_segs = np.maximum(dt_segs, ang_dt)
            a_nodes[:-1] = np.where(ang_dom, 0.0, a_nodes[:-1])
            a_nodes[1:] = np.where(ang_dom, 0.0, a_nodes[1:])

    timing_increments = v_target * dt_segs
    mapping = ContinuousSpeedMapping(
        node_speeds=v_nodes,
        node_accels=a_nodes,
        seg_dts=dt_segs,
    )
    return timing_increments, mapping


@dataclass(frozen=True)
class CornerSpeedSlowdownConfig:
    """Curvature-gated smooth corner deceleration profile (preserves exact dE/ds)."""

    enabled: bool = False
    min_speed_ratio: float = 0.35
    straight_radius_mm: float = 12.0
    corner_radius_mm: float = 4.0
    window_length_mm: float = 2.5
    corner_ramp_s: float = 0.5
    max_tangential_accel_mm_s2: Optional[float] = None
    max_tangential_decel_mm_s2: Optional[float] = None
    max_normal_accel_mm_s2: Optional[float] = None
    max_jerk_mm_s3: Optional[float] = None

    def __post_init__(self) -> None:
        ratio = float(self.min_speed_ratio)
        if not math.isfinite(ratio) or not (0.1 <= ratio <= 1.0):
            raise ValueError("min_speed_ratio must be finite and in [0.1, 1.0]")
        sr = float(self.straight_radius_mm)
        cr = float(self.corner_radius_mm)
        if not math.isfinite(sr) or sr <= 0.0:
            raise ValueError("straight_radius_mm must be finite and > 0")
        if not math.isfinite(cr) or cr <= 0.0 or cr > sr + 1e-12:
            raise ValueError("corner_radius_mm must be finite, > 0, and <= straight_radius_mm")
        wl = float(self.window_length_mm)
        if not math.isfinite(wl) or wl <= 0.0:
            raise ValueError("window_length_mm must be finite and > 0")
        rs = float(self.corner_ramp_s)
        if not math.isfinite(rs) or rs < 0.0:
            raise ValueError("corner_ramp_s must be finite and >= 0")
        for attr in (
            "max_tangential_accel_mm_s2",
            "max_tangential_decel_mm_s2",
            "max_normal_accel_mm_s2",
            "max_jerk_mm_s3",
        ):
            val = getattr(self, attr)
            if val is not None:
                fv = float(val)
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(f"{attr} must be finite and > 0 when set")

    def analysis_step_mm(self) -> float:
        return max(0.15, min(0.25, float(self.window_length_mm) / 8.0))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "enabled": bool(self.enabled),
            "min_speed_ratio": float(self.min_speed_ratio),
            "straight_radius_mm": float(self.straight_radius_mm),
            "corner_radius_mm": float(self.corner_radius_mm),
            "window_length_mm": float(self.window_length_mm),
            "corner_ramp_s": float(self.corner_ramp_s),
        }
        for attr in (
            "max_tangential_accel_mm_s2",
            "max_tangential_decel_mm_s2",
            "max_normal_accel_mm_s2",
            "max_jerk_mm_s3",
        ):
            val = getattr(self, attr)
            if val is not None:
                out[attr] = float(val)
        return out


def active_corner_speed_slowdown(
    value: Optional[CornerSpeedSlowdownConfig | Mapping[str, object]],
) -> Optional[CornerSpeedSlowdownConfig]:
    if value is None:
        return None
    if isinstance(value, CornerSpeedSlowdownConfig):
        cfg = value
    elif isinstance(value, Mapping):
        defaults = CornerSpeedSlowdownConfig()

        def _opt_f(key: str) -> Optional[float]:
            v = value.get(key)
            return None if v is None else float(v)

        cfg = CornerSpeedSlowdownConfig(
            enabled=bool(value.get("enabled", defaults.enabled)),
            min_speed_ratio=float(value.get("min_speed_ratio", defaults.min_speed_ratio)),
            straight_radius_mm=float(value.get("straight_radius_mm", defaults.straight_radius_mm)),
            corner_radius_mm=float(value.get("corner_radius_mm", defaults.corner_radius_mm)),
            window_length_mm=float(value.get("window_length_mm", defaults.window_length_mm)),
            corner_ramp_s=float(value.get("corner_ramp_s", defaults.corner_ramp_s)),
            max_tangential_accel_mm_s2=_opt_f("max_tangential_accel_mm_s2"),
            max_tangential_decel_mm_s2=_opt_f("max_tangential_decel_mm_s2"),
            max_normal_accel_mm_s2=_opt_f("max_normal_accel_mm_s2"),
            max_jerk_mm_s3=_opt_f("max_jerk_mm_s3"),
        )
    else:
        raise TypeError("corner_speed_slowdown must be CornerSpeedSlowdownConfig, mapping, or None")
    if not cfg.enabled or (cfg.min_speed_ratio >= 1.0 - 1e-6 and cfg.max_normal_accel_mm_s2 is None):
        return None
    return cfg


def compute_corner_slowdown_timing_scales(
    points_xyz: np.ndarray,
    arc_s: np.ndarray,
    tool_normals: Optional[np.ndarray],
    config: CornerSpeedSlowdownConfig,
    *,
    precomputed_kappa: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return per-segment timing scales ``>= 1.0`` that smoothly decelerate TCP into corners."""

    n_segs = max(0, len(arc_s) - 1)
    if n_segs == 0 or not config.enabled or config.min_speed_ratio >= 1.0 - 1e-6:
        return np.ones(n_segs, dtype=np.float64)

    kappa = (
        np.asarray(precomputed_kappa, dtype=np.float64)
        if precomputed_kappa is not None
        else compute_geodesic_window_curvature(
            points_xyz,
            arc_s,
            tool_normals,
            window_length_mm=config.window_length_mm,
        )
    )
    k_low = 1.0 / float(config.straight_radius_mm)
    k_high = 1.0 / float(config.corner_radius_mm)
    if k_high <= k_low + _EPS:
        gate = (kappa >= k_high).astype(np.float64)
    else:
        u = np.clip((kappa - k_low) / (k_high - k_low), 0.0, 1.0)
        gate = u * u * (3.0 - 2.0 * u)
    max_scale = 1.0 / float(config.min_speed_ratio)
    return 1.0 + gate * (max_scale - 1.0)


__all__ = [
    "ContinuousSpeedMapping",
    "CornerSpeedSlowdownConfig",
    "FiberCornerCompensationConfig",
    "active_corner_speed_slowdown",
    "active_fiber_corner_config",
    "apply_corner_extrusion_profile",
    "compute_continuous_speed_timing_profile",
    "compute_corner_extrusion_multipliers",
    "compute_corner_slowdown_timing_scales",
    "compute_geodesic_window_curvature",
    "compute_smoothed_timing_increments",
    "compute_spatial_window_curvature",
    "kuka_abc_tool_normals",
    "map_timing_fraction_to_arc_fraction",
    "parse_fiber_corner_config",
    "quaternion_tool_normals",
    "subdivide_polyline_for_corner_analysis",
]
