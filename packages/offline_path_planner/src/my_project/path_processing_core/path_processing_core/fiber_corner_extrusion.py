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


@dataclass(frozen=True)
class CornerSpeedSlowdownConfig:
    """Curvature-gated smooth corner deceleration profile (preserves exact dE/ds)."""

    enabled: bool = False
    min_speed_ratio: float = 0.35
    straight_radius_mm: float = 12.0
    corner_radius_mm: float = 4.0
    window_length_mm: float = 2.5
    corner_ramp_s: float = 0.5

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

    def analysis_step_mm(self) -> float:
        return max(0.2, min(0.5, float(self.window_length_mm) / 4.0))


def active_corner_speed_slowdown(
    value: Optional[CornerSpeedSlowdownConfig | Mapping[str, object]],
) -> Optional[CornerSpeedSlowdownConfig]:
    if value is None:
        return None
    if isinstance(value, CornerSpeedSlowdownConfig):
        cfg = value
    elif isinstance(value, Mapping):
        defaults = CornerSpeedSlowdownConfig()
        cfg = CornerSpeedSlowdownConfig(
            enabled=bool(value.get("enabled", defaults.enabled)),
            min_speed_ratio=float(value.get("min_speed_ratio", defaults.min_speed_ratio)),
            straight_radius_mm=float(value.get("straight_radius_mm", defaults.straight_radius_mm)),
            corner_radius_mm=float(value.get("corner_radius_mm", defaults.corner_radius_mm)),
            window_length_mm=float(value.get("window_length_mm", defaults.window_length_mm)),
            corner_ramp_s=float(value.get("corner_ramp_s", defaults.corner_ramp_s)),
        )
    else:
        raise TypeError("corner_speed_slowdown must be CornerSpeedSlowdownConfig, mapping, or None")
    if not cfg.enabled or cfg.min_speed_ratio >= 1.0 - 1e-6:
        return None
    return cfg


def compute_corner_slowdown_timing_scales(
    points_xyz: np.ndarray,
    arc_s: np.ndarray,
    tool_normals: Optional[np.ndarray],
    config: CornerSpeedSlowdownConfig,
) -> np.ndarray:
    """Return per-segment timing scales ``>= 1.0`` that smoothly decelerate TCP into corners."""

    n_segs = max(0, len(arc_s) - 1)
    if n_segs == 0 or not config.enabled or config.min_speed_ratio >= 1.0 - 1e-6:
        return np.ones(n_segs, dtype=np.float64)

    kappa = compute_geodesic_window_curvature(
        points_xyz,
        arc_s,
        tool_normals,
        window_length_mm=config.window_length_mm,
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
    "CornerSpeedSlowdownConfig",
    "FiberCornerCompensationConfig",
    "active_corner_speed_slowdown",
    "active_fiber_corner_config",
    "apply_corner_extrusion_profile",
    "compute_corner_extrusion_multipliers",
    "compute_corner_slowdown_timing_scales",
    "compute_geodesic_window_curvature",
    "compute_smoothed_timing_increments",
    "kuka_abc_tool_normals",
    "parse_fiber_corner_config",
    "quaternion_tool_normals",
    "subdivide_polyline_for_corner_analysis",
]
