"""
时间参数化器（七阶 S 曲线 + 球面插值）.

- 几何由 bspline_approximation 生成的 GlobalCurveCommand 提供，只负责沿弧长采样。
- 目标匀速暂写死为 10 mm/s，入口/出口速度、加速度、jerk 全 0，对称加速/减速时间固定 2 s。
- 若弧长太短无法形成匀速段，则自动降低峰值速度（等价于把位移缩放进同样的时间，保证不超速且 jerk 连续）。
- 挤出量 E 按 4 ms 采样的路程比例分配，保持绝对挤出。
"""

from dataclasses import dataclass
from typing import List, Optional
import bisect
import math
import time

import numpy as np

from .types import Position, GlobalCurveCommand, validate_source_e_profile
from .fiber_corner_extrusion import (
    ContinuousSpeedMapping,
    CornerSpeedSlowdownConfig,
    FiberCornerCompensationConfig,
    active_corner_speed_slowdown,
    active_fiber_corner_config,
    apply_corner_extrusion_profile,
    compute_continuous_speed_timing_profile,
    compute_corner_slowdown_timing_scales,
    compute_geodesic_window_curvature,
    compute_smoothed_timing_increments,
    compute_spatial_window_curvature,
    kuka_abc_tool_normals,
    map_timing_fraction_to_arc_fraction,
    quaternion_tool_normals,
    subdivide_polyline_for_corner_analysis,
)
from .kuka_orientation import (
    _exp_rotvec_1d,
    _mul_quat_1d_exact,
    kuka_abc_to_quaternion,
    kuka_abc_to_quaternion_batch,
    quaternion_angle_deg_batch,
    quaternion_from_rotation_vector,
    quaternion_from_rotation_vector_batch,
    quaternion_inverse,
    quaternion_multiply,
    quaternion_multiply_batch,
    rotation_vector_from_quaternion,
    rotation_vector_from_quaternion_batch,
    quaternion_slerp,
    quaternion_slerp_normalized,
    quaternion_slerp_normalized_batch,
    normalize_quaternion,
    normalize_quaternions_batch,
    quaternion_to_kuka_abc,
    quaternion_to_kuka_abc_batch,
)


_MAX_ORIENTATION_STEP_DEG = 0.1
# A density-6 fit can contain more than one thousand control points.  Ten
# uniform parameter samples per point were insufficient around tight fitted
# turns: the arc map understated local Cartesian distance, so a nominal
# 20 mm/s sample could exceed the RSI step limit.  This refines the *internal*
# arc-length estimate only; it neither inserts trajectory rows nor changes the
# user-selected feedrate/time profile.
_ARC_LENGTH_MAP_SAMPLES_PER_CONTROL_POINT = 24
_ARC_LENGTH_MAP_MIN_SAMPLES = 800
_TRAVEL_WAYPOINT_MIN_RAMP_S = 0.08


# -------------------------- 基础工具 --------------------------

@dataclass
class InterpolatedPoint:
    t: float
    pos: Position
    e: float               # 绝对挤出量
    extrude_speed: float   # dE/dt (mm/s) 供调试
    feedrate_mm_min: float
    cmd_type: str
    line: Optional[int]
    raw: Optional[str]


# -------------------------- B 样条评估（仅用于已生成的控制点） --------------------------

def _make_open_uniform_knots(n_ctrl: int, degree: int = 3) -> List[float]:
    knots: List[float] = []
    for i in range(n_ctrl + degree + 1):
        if i <= degree:
            knots.append(0.0)
        elif i >= n_ctrl:
            knots.append(n_ctrl - degree)
        else:
            knots.append(i - degree)
    return knots


def _find_span(u: float, knots: List[float], degree: int, n_ctrl: int) -> int:
    if abs(u - knots[n_ctrl]) < 1e-9:
        return n_ctrl - 1
    low = degree
    high = n_ctrl
    mid = (low + high) // 2
    while not (knots[mid] <= u < knots[mid + 1]):
        if u < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def _find_span_monotonic(
    u: float,
    knots: List[float],
    degree: int,
    n_ctrl: int,
        start_span: int) -> int:
    if abs(u - knots[n_ctrl]) < 1e-9:
        return n_ctrl - 1
    span = max(degree, min(start_span, n_ctrl - 1))
    while span + 1 < n_ctrl and u >= knots[span + 1]:
        span += 1
    while span > degree and u < knots[span]:
        span -= 1
    return span


def _basis_funs(span: int, u: float, degree: int, knots: List[float]) -> List[float]:
    if degree == 3:
        return _basis_funs_cubic(span, u, knots)

    values = [0.0] * (degree + 1)
    values[0] = 1.0
    left = [0.0] * (degree + 1)
    right = [0.0] * (degree + 1)

    for j in range(1, degree + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if abs(denom) < 1e-12 else values[r] / denom
            values[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        values[j] = saved
    return values


def _basis_funs_cubic(span: int, u: float, knots: List[float]) -> List[float]:
    """Unrolled cubic Cox-de Boor basis with the generic operation order."""

    values = [1.0, 0.0, 0.0, 0.0]
    left1 = u - knots[span]
    right1 = knots[span + 1] - u

    denominator = right1 + left1
    temporary = 0.0 if abs(denominator) < 1e-12 else values[0] / denominator
    values[0] = 0.0 + right1 * temporary
    saved = left1 * temporary
    values[1] = saved

    left2 = u - knots[span - 1]
    right2 = knots[span + 2] - u
    saved = 0.0
    denominator = right1 + left2
    temporary = 0.0 if abs(denominator) < 1e-12 else values[0] / denominator
    values[0] = saved + right1 * temporary
    saved = left2 * temporary
    denominator = right2 + left1
    temporary = 0.0 if abs(denominator) < 1e-12 else values[1] / denominator
    values[1] = saved + right2 * temporary
    saved = left1 * temporary
    values[2] = saved

    left3 = u - knots[span - 2]
    right3 = knots[span + 3] - u
    saved = 0.0
    denominator = right1 + left3
    temporary = 0.0 if abs(denominator) < 1e-12 else values[0] / denominator
    values[0] = saved + right1 * temporary
    saved = left3 * temporary
    denominator = right2 + left2
    temporary = 0.0 if abs(denominator) < 1e-12 else values[1] / denominator
    values[1] = saved + right2 * temporary
    saved = left2 * temporary
    denominator = right3 + left1
    temporary = 0.0 if abs(denominator) < 1e-12 else values[2] / denominator
    values[2] = saved + right3 * temporary
    saved = left1 * temporary
    values[3] = saved
    return values


def _split_ctrl_components(ctrl: List[Position]):
    return (
        [p.x for p in ctrl],
        [p.y for p in ctrl],
        [p.z for p in ctrl],
        [p.a for p in ctrl],
        [p.b for p in ctrl],
        [p.c for p in ctrl],
    )


def _eval_bspline_point(
    u: float,
    degree: int,
    knots: List[float],
    ctrl_xyzabc,
    n_ctrl: int,
    start_span: int,
):
    span = _find_span_monotonic(u, knots, degree, n_ctrl, start_span)
    coeffs = _basis_funs(span, u, degree, knots)
    start = span - degree
    xs, ys, zs, aa, bb, cc = ctrl_xyzabc

    x = y = z = a = b = c = 0.0
    for offset, coeff in enumerate(coeffs):
        idx = start + offset
        x += coeff * xs[idx]
        y += coeff * ys[idx]
        z += coeff * zs[idx]
        a += coeff * aa[idx]
        b += coeff * bb[idx]
        c += coeff * cc[idx]

    return Position(x=x, y=y, z=z, a=a, b=b, c=c), span


def _eval_bspline_cubic_batch(
    u_arr: np.ndarray,
    knots_arr: np.ndarray,
    ctrl_x: np.ndarray,
    ctrl_y: np.ndarray,
    ctrl_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a cubic B-spline at ``u_arr`` using exact Cox-de Boor arithmetic order."""
    n_ctrl = len(ctrl_x)
    span = np.searchsorted(knots_arr[3:n_ctrl], u_arr, side="right") + 2
    span = np.clip(span, 3, n_ctrl - 1)
    span = np.where(np.abs(u_arr - knots_arr[n_ctrl]) < 1e-9, n_ctrl - 1, span)

    v0 = np.ones_like(u_arr, dtype=np.float64)
    left1 = u_arr - knots_arr[span]
    right1 = knots_arr[span + 1] - u_arr
    denom = right1 + left1
    small = np.abs(denom) < 1e-12
    temp = np.where(small, 0.0, v0 / np.where(small, 1.0, denom))
    v0 = right1 * temp
    v1 = left1 * temp

    left2 = u_arr - knots_arr[span - 1]
    right2 = knots_arr[span + 2] - u_arr
    denom = right1 + left2
    small = np.abs(denom) < 1e-12
    temp = np.where(small, 0.0, v0 / np.where(small, 1.0, denom))
    v0 = right1 * temp
    saved = left2 * temp
    denom = right2 + left1
    small = np.abs(denom) < 1e-12
    temp = np.where(small, 0.0, v1 / np.where(small, 1.0, denom))
    v1 = saved + right2 * temp
    v2 = left1 * temp

    left3 = u_arr - knots_arr[span - 2]
    right3 = knots_arr[span + 3] - u_arr
    denom = right1 + left3
    small = np.abs(denom) < 1e-12
    temp = np.where(small, 0.0, v0 / np.where(small, 1.0, denom))
    v0 = right1 * temp
    saved = left3 * temp
    denom = right2 + left2
    small = np.abs(denom) < 1e-12
    temp = np.where(small, 0.0, v1 / np.where(small, 1.0, denom))
    v1 = saved + right2 * temp
    saved = left2 * temp
    denom = right3 + left1
    small = np.abs(denom) < 1e-12
    temp = np.where(small, 0.0, v2 / np.where(small, 1.0, denom))
    v2 = saved + right3 * temp
    v3 = left1 * temp

    i0 = span - 3
    i1 = span - 2
    i2 = span - 1
    i3 = span
    x = (((v0 * ctrl_x[i0]) + (v1 * ctrl_x[i1])) + (v2 * ctrl_x[i2])) + (v3 * ctrl_x[i3])
    y = (((v0 * ctrl_y[i0]) + (v1 * ctrl_y[i1])) + (v2 * ctrl_y[i2])) + (v3 * ctrl_y[i3])
    z = (((v0 * ctrl_z[i0]) + (v1 * ctrl_z[i1])) + (v2 * ctrl_z[i2])) + (v3 * ctrl_z[i3])
    return x, y, z


def _three_stage_sept_poly_batch(
    t_arr: np.ndarray, total: float, t_acc: float, t_dec: float
) -> np.ndarray:
    """Vectorized 7th-order S-curve matching ``_three_stage_sept_poly``."""
    out = np.empty_like(t_arr, dtype=np.float64)
    t_flat = total - t_acc - t_dec
    k = 2.1875
    denom = t_flat + (t_acc + t_dec) / k
    if t_flat < 0.0 or denom <= 0.0:
        out[:] = t_arr / total
    else:
        v_flat = 1.0 / denom
        acc_mask = t_arr < t_acc
        dec_mask = t_arr >= (total - t_dec)
        flat_mask = (~acc_mask) & (~dec_mask)

        if np.any(acc_mask):
            tau = 0.5 * (t_arr[acc_mask] / t_acc)
            base = (
                (35.0 * (tau ** 4))
                - (84.0 * (tau ** 5))
                + (70.0 * (tau ** 6))
                - (20.0 * (tau ** 7))
            )
            out[acc_mask] = (2.0 * v_flat * t_acc / k) * base
        if np.any(flat_mask):
            s_acc = v_flat * t_acc / k
            out[flat_mask] = s_acc + v_flat * (t_arr[flat_mask] - t_acc)
        if np.any(dec_mask):
            t_rem = total - t_arr[dec_mask]
            tau = 0.5 * (t_rem / t_dec)
            base = (
                (35.0 * (tau ** 4))
                - (84.0 * (tau ** 5))
                + (70.0 * (tau ** 6))
                - (20.0 * (tau ** 7))
            )
            out[dec_mask] = 1.0 - (2.0 * v_flat * t_dec / k) * base
    out = np.where(t_arr <= 0.0, 0.0, out)
    out = np.where(t_arr >= total, 1.0, out)
    return out


class _OrientationCubicSegments:
    """Precomputed non-uniform monotone cubic Bezier quaternion segments (Kim-Kim-Shin).

    Stores per-interval aligned start quaternions and Lie-algebra rotation vectors
    ``(w1, w2, w3)`` built from non-uniform Fritsch-Carlson / Brodlie harmonic
    tangents so global angular velocity is strictly C^1 continuous across arbitrary
    knot spacing without overshoot or reverse ringing at corners / tilt plateaus.
    """

    __slots__ = (
        "q_starts", "w1s", "w2s", "w3s",
        "_q_arr", "_w1_arr", "_w2_arr", "_w3_arr", "_cols1d",
    )

    def __init__(self, q_starts, w1s, w2s, w3s) -> None:
        self.q_starts = q_starts
        self.w1s = w1s
        self.w2s = w2s
        self.w3s = w3s
        self._q_arr = None
        self._w1_arr = None
        self._w2_arr = None
        self._w3_arr = None
        self._cols1d = None

    def arrays(self):
        if self._q_arr is None:
            self._q_arr = np.asarray(self.q_starts, dtype=np.float64)
            self._w1_arr = np.asarray(self.w1s, dtype=np.float64)
            self._w2_arr = np.asarray(self.w2s, dtype=np.float64)
            self._w3_arr = np.asarray(self.w3s, dtype=np.float64)
        return self._q_arr, self._w1_arr, self._w2_arr, self._w3_arr

    def cols1d(self):
        if self._cols1d is None:
            q_a, w1_a, w2_a, w3_a = self.arrays()
            self._cols1d = (
                np.ascontiguousarray(q_a[:, 0]),
                np.ascontiguousarray(q_a[:, 1]),
                np.ascontiguousarray(q_a[:, 2]),
                np.ascontiguousarray(q_a[:, 3]),
                np.ascontiguousarray(w1_a[:, 0]),
                np.ascontiguousarray(w1_a[:, 1]),
                np.ascontiguousarray(w1_a[:, 2]),
                np.ascontiguousarray(w2_a[:, 0]),
                np.ascontiguousarray(w2_a[:, 1]),
                np.ascontiguousarray(w2_a[:, 2]),
                np.ascontiguousarray(w3_a[:, 0]),
                np.ascontiguousarray(w3_a[:, 1]),
                np.ascontiguousarray(w3_a[:, 2]),
            )
        return self._cols1d


def _sample_kuka_orientation_batch(
    normalized_u_arr: np.ndarray,
    parameters,
    quaternions,
    tangents=None,
    *,
    normalized_inputs: bool = False,
) -> np.ndarray:
    """Vectorized evaluation of a local KUKA quaternion curve at ``(M,)`` u values."""
    u = np.asarray(normalized_u_arr, dtype=np.float64)
    m = u.shape[0]
    if m == 0:
        return np.empty((0, 4), dtype=np.float64)
    p_arr = np.asarray(parameters, dtype=np.float64)
    q_raw = np.asarray(quaternions, dtype=np.float64)
    q_arr = q_raw if normalized_inputs else normalize_quaternions_batch(q_raw)
    n_p = p_arr.shape[0]
    if n_p == 1:
        return np.broadcast_to(q_arr[0:1], (m, 4)).copy()

    right = np.searchsorted(p_arr, u, side="right")
    left = np.clip(right - 1, 0, n_p - 2)
    right = np.clip(right, 0, n_p - 1)
    span = p_arr[right] - p_arr[left]
    small = span <= 1e-12
    local = np.where(small, 0.0, (u - p_arr[left]) / np.where(small, 1.0, span))
    low_m = u <= p_arr[0]
    high_m = u >= p_arr[-1]

    if isinstance(tangents, _OrientationCubicSegments):
        qw, qx, qy, qz, w1x, w1y, w1z, w2x, w2y, w2z, w3x, w3y, w3z = tangents.cols1d()
        n_seg = qw.shape[0]
        seg_idx_all = np.clip(left, 0, n_seg - 1)
        t_all = np.where(low_m, 0.0, np.where(high_m, 1.0, local))
        q_out = np.empty((m, 4), dtype=np.float64)
        # Process in L2-resident contiguous 1-D chunks so multi-process Core workers
        # keep all intermediate quaternion vectors in per-core cache with full AVX2 SIMD.
        chunk_sz = 4096
        for start_c in range(0, m, chunk_sz):
            end_c = start_c + chunk_sz
            if end_c > m:
                end_c = m
            si = seg_idx_all[start_c:end_c]
            tc = t_all[start_c:end_c]
            om = 1.0 - tc
            t2 = tc * tc
            t3 = t2 * tc
            b1 = 1.0 - om * om * om
            b2 = (3.0 - 2.0 * tc) * t2
            b3 = t3
            cw = qw[si]
            cx = qx[si]
            cy = qy[si]
            cz = qz[si]
            v1x = b1 * w1x[si]
            v1y = b1 * w1y[si]
            v1z = b1 * w1z[si]
            if v1x.any() or v1y.any() or v1z.any():
                ew, ex, ey, ez = _exp_rotvec_1d(v1x, v1y, v1z)
                cw, cx, cy, cz = _mul_quat_1d_exact(cw, cx, cy, cz, ew, ex, ey, ez)
            v2x = b2 * w2x[si]
            v2y = b2 * w2y[si]
            v2z = b2 * w2z[si]
            if v2x.any() or v2y.any() or v2z.any():
                ew, ex, ey, ez = _exp_rotvec_1d(v2x, v2y, v2z)
                cw, cx, cy, cz = _mul_quat_1d_exact(cw, cx, cy, cz, ew, ex, ey, ez)
            v3x = b3 * w3x[si]
            v3y = b3 * w3y[si]
            v3z = b3 * w3z[si]
            if v3x.any() or v3y.any() or v3z.any():
                ew, ex, ey, ez = _exp_rotvec_1d(v3x, v3y, v3z)
                cw, cx, cy, cz = _mul_quat_1d_exact(cw, cx, cy, cz, ew, ex, ey, ez)
            q_out[start_c:end_c, 0] = cw
            q_out[start_c:end_c, 1] = cx
            q_out[start_c:end_c, 2] = cy
            q_out[start_c:end_c, 3] = cz
    elif tangents is None or len(tangents) == 0:
        q_out = quaternion_slerp_normalized_batch(q_arr[left], q_arr[right], local)
    else:
        t_raw = np.asarray(tangents, dtype=np.float64)
        t_arr = t_raw if normalized_inputs else normalize_quaternions_batch(t_raw)
        endpoints = quaternion_slerp_normalized_batch(q_arr[left], q_arr[right], local)
        controls = quaternion_slerp_normalized_batch(t_arr[left], t_arr[right], local)
        q_out = quaternion_slerp_normalized_batch(endpoints, controls, 2.0 * local * (1.0 - local))

    if np.any(low_m):
        q_out = np.where(low_m[:, None], q_arr[0:1], q_out)
    if np.any(high_m):
        q_out = np.where(high_m[:, None], q_arr[-1:], q_out)
    return q_out


def _sample_kuka_orientation(
    normalized_u: float,
    parameters,
    quaternions,
    tangents=None,
    *,
    normalized_inputs: bool = False,
):
    """Evaluate a local, interpolating KUKA quaternion curve."""

    if normalized_u <= parameters[0]:
        return quaternions[0]
    if normalized_u >= parameters[-1]:
        return quaternions[-1]
    right = bisect.bisect_right(parameters, normalized_u)
    left = max(0, right - 1)
    right = min(len(parameters) - 1, right)
    span = parameters[right] - parameters[left]
    local = 0.0 if span <= 1e-12 else (normalized_u - parameters[left]) / span
    if isinstance(tangents, _OrientationCubicSegments):
        return _eval_cubic_quaternion_segment(tangents, left, local)
    if not tangents:
        slerp = quaternion_slerp_normalized if normalized_inputs else quaternion_slerp
        return slerp(quaternions[left], quaternions[right], local)
    return _quaternion_squad(
        quaternions[left], quaternions[right],
        tangents[left], tangents[right], local,
        normalized_inputs=normalized_inputs,
    )


def _eval_cubic_quaternion_segment(
    segments: _OrientationCubicSegments, index: int, t: float
):
    if index >= len(segments.q_starts):
        index = len(segments.q_starts) - 1
    om = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    b1 = 1.0 - om * om * om
    b2 = (3.0 - 2.0 * t) * t2
    b3 = t3
    w1 = segments.w1s[index]
    w2 = segments.w2s[index]
    w3 = segments.w3s[index]
    q = segments.q_starts[index]
    if b1 > 0.0 and (w1[0] or w1[1] or w1[2]):
        q = quaternion_multiply(
            q, quaternion_from_rotation_vector((b1 * w1[0], b1 * w1[1], b1 * w1[2]))
        )
    if b2 > 0.0 and (w2[0] or w2[1] or w2[2]):
        q = quaternion_multiply(
            q, quaternion_from_rotation_vector((b2 * w2[0], b2 * w2[1], b2 * w2[2]))
        )
    if b3 > 0.0 and (w3[0] or w3[1] or w3[2]):
        q = quaternion_multiply(
            q, quaternion_from_rotation_vector((b3 * w3[0], b3 * w3[1], b3 * w3[2]))
        )
    return q


def _quaternion_squad(
    start,
    end,
    start_tangent,
    end_tangent,
    ratio,
    *,
    normalized_inputs: bool = False,
):
    input_slerp = quaternion_slerp_normalized if normalized_inputs else quaternion_slerp
    endpoints = input_slerp(start, end, ratio)
    controls = input_slerp(start_tangent, end_tangent, ratio)
    return quaternion_slerp(
        endpoints, controls, 2.0 * ratio * (1.0 - ratio)
    )


def _pchip_endpoint_slope(h0: float, h1: float, m0: float, m1: float) -> float:
    """Monotone shape-preserving endpoint slope (Fritsch-Butland / PCHIP)."""
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if d * m0 <= 0.0:
        return 0.0
    if m0 * m1 <= 0.0 and abs(d) > 3.0 * abs(m0):
        return 3.0 * m0
    if abs(d) > 3.0 * abs(m0):
        return 3.0 * m0 if d > 0.0 else -3.0 * m0
    return d


def _build_orientation_tangents(quaternions, parameters=None):
    """Build local orientation spline controls so angular velocity stays smooth.

    When ``parameters`` are supplied, builds non-uniform shape-preserving
    Kim-Kim-Shin cumulative cubic Bezier quaternion segments using Brodlie /
    Fritsch-Carlson harmonic slopes, preventing overshoot and angular-acceleration
    spikes across uneven knot spacings and tilt plateaus.  When ``parameters`` is
    omitted, preserves legacy uniform SQUAD tangents for direct unit-test callers.
    """
    n = len(quaternions)
    if parameters is not None and len(parameters) == n and n >= 2:
        q_arr = normalize_quaternions_batch(np.asarray(quaternions, dtype=np.float64))
        dots = (
            q_arr[:-1, 0] * q_arr[1:, 0]
            + q_arr[:-1, 1] * q_arr[1:, 1]
            + q_arr[:-1, 2] * q_arr[1:, 2]
            + q_arr[:-1, 3] * q_arr[1:, 3]
        )
        flips = np.cumsum(dots < 0.0) & 1
        if np.any(flips):
            q_arr = q_arr.copy()
            q_arr[1:][flips != 0] *= -1.0

        p_arr = np.asarray(parameters, dtype=np.float64)
        hs_arr = np.maximum(1e-12, np.diff(p_arr))
        q_inv_prev = q_arr[:-1].copy()
        q_inv_prev[:, 1:] *= -1.0
        rel_qs_arr = quaternion_multiply_batch(q_inv_prev, q_arr[1:])
        d_vecs = rotation_vector_from_quaternion_batch(rel_qs_arr)
        slopes_arr = d_vecs * (1.0 / hs_arr)[:, None]

        vel_arr = np.zeros((n, 3), dtype=np.float64)
        if n == 2:
            vel_arr[0] = slopes_arr[0]
            vel_arr[1] = slopes_arr[0]
        else:
            h0, h1 = float(hs_arr[0]), float(hs_arr[1])
            hn1, hn2 = float(hs_arr[-1]), float(hs_arr[-2])
            for c_i in range(3):
                vel_arr[0, c_i] = _pchip_endpoint_slope(h0, h1, float(slopes_arr[0, c_i]), float(slopes_arr[1, c_i]))
                vel_arr[-1, c_i] = _pchip_endpoint_slope(hn1, hn2, float(slopes_arr[-1, c_i]), float(slopes_arr[-2, c_i]))
            if n > 2:
                hp = hs_arr[:-1, None]
                hn = hs_arr[1:, None]
                wp = 2.0 * hn + hp
                wn = hn + 2.0 * hp
                a_s = slopes_arr[:-1]
                b_s = slopes_arr[1:]
                same_s = (a_s * b_s) > 0.0
                safe_a = np.where(same_s, a_s, 1.0)
                safe_b = np.where(same_s, b_s, 1.0)
                vel_arr[1:-1] = np.where(same_s, (wp + wn) / (wp / safe_a + wn / safe_b), 0.0)

        h3 = (hs_arr / 3.0)[:, None]
        w1_arr = h3 * vel_arr[:-1]
        w3_arr = h3 * vel_arr[1:]
        q_mid_arr = quaternion_multiply_batch(
            quaternion_from_rotation_vector_batch(-w1_arr),
            quaternion_multiply_batch(
                rel_qs_arr,
                quaternion_from_rotation_vector_batch(-w3_arr),
            ),
        )
        w2_arr = rotation_vector_from_quaternion_batch(q_mid_arr)
        segs = _OrientationCubicSegments(
            [tuple(row) for row in q_arr[:-1].tolist()],
            [tuple(row) for row in w1_arr.tolist()],
            [tuple(row) for row in w2_arr.tolist()],
            [tuple(row) for row in w3_arr.tolist()],
        )
        segs._q_arr = np.ascontiguousarray(q_arr[:-1])
        segs._w1_arr = np.ascontiguousarray(w1_arr)
        segs._w2_arr = np.ascontiguousarray(w2_arr)
        segs._w3_arr = np.ascontiguousarray(w3_arr)
        return segs

    if n < 3:
        return list(quaternions)
    tangents = [quaternions[0]]
    for previous, current, following in zip(
        quaternions, quaternions[1:], quaternions[2:]
    ):
        inverse = quaternion_inverse(current)
        before = rotation_vector_from_quaternion(
            quaternion_multiply(inverse, previous)
        )
        after = rotation_vector_from_quaternion(
            quaternion_multiply(inverse, following)
        )
        tangent_delta = tuple(
            -0.25 * (left + right) for left, right in zip(before, after)
        )
        tangents.append(
            quaternion_multiply(
                current, quaternion_from_rotation_vector(tangent_delta)
            )
        )
    tangents.append(quaternions[-1])
    return tangents


def _smooth_orientation_abc_series(
    aa: np.ndarray,
    bb: np.ndarray,
    cc: np.ndarray,
    dt: float,
    *,
    sigma_s: float = 0.016,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-phase point-symmetric Gaussian smoothing for dense 4 ms KUKA ABC series.

    Eliminates sharp wrist angular-acceleration spikes at tight direction reversals
    while keeping start/end orientations exact (0.0 deg endpoint error via odd-reflection
    padding), preserving linear ramps exactly, and never exceeding the input peak angular
    speed.  No-op for coarse ``dt`` (> 20 ms) or very short strokes (< 16 samples).
    """
    n = len(aa)
    if dt <= 0.0 or dt > 0.02 or n < 16 or sigma_s <= 0.0:
        return aa, bb, cc
    sigma_frames = sigma_s / dt
    if sigma_frames < 0.75:
        return aa, bb, cc
    radius = min(n - 2, max(2, int(round(3.0 * sigma_frames))))
    if radius < 1:
        return aa, bb, cc
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    kernel /= float(np.sum(kernel))

    def _filter_one(arr: np.ndarray) -> np.ndarray:
        if float(np.max(arr) - np.min(arr)) <= 1e-9:
            return arr
        left_pad = 2.0 * arr[0] - arr[radius:0:-1]
        right_pad = 2.0 * arr[-1] - arr[-2 : n - radius - 2 : -1]
        padded = np.concatenate((left_pad, arr, right_pad))
        out = np.convolve(padded, kernel, mode="valid")
        out[0] = arr[0]
        out[-1] = arr[-1]
        return out

    return _filter_one(aa), _filter_one(bb), _filter_one(cc)


def _orientation_refinement_parameters(parameters):
    if parameters is None or len(parameters) == 0:
        return None
    p = np.asarray(parameters, dtype=np.float64)
    if p.size < 2:
        return p.tolist()
    left = p[:-1]
    span = np.diff(p)
    combined = np.concatenate(
        (p, left + span * 0.25, left + span * 0.5, left + span * 0.75)
    )
    return np.unique(combined).tolist()


def _sample_source_e_profile(normalized_u: float, parameters, values) -> float:
    """Evaluate the opt-in source E profile with monotonic linear segments."""
    if normalized_u <= parameters[0]:
        return values[0]
    if normalized_u >= parameters[-1]:
        return values[-1]
    right = bisect.bisect_right(parameters, normalized_u)
    left = max(0, right - 1)
    right = min(len(parameters) - 1, right)
    span = parameters[right] - parameters[left]
    local = 0.0 if span <= 1e-12 else (normalized_u - parameters[left]) / span
    return values[left] + (values[right] - values[left]) * local


def _build_arc_length_map(
    ctrl: List[Position],
    degree: int = 3,
    samples: int = 400,
    extra_normalized_parameters=None,
):
    knots = _make_open_uniform_knots(len(ctrl), degree)
    u_min = knots[degree]
    u_max = knots[len(ctrl)]
    ctrl_xyzabc = _split_ctrl_components(ctrl)
    n_ctrl = len(ctrl)

    base_norm = np.arange(samples + 1, dtype=np.float64) / float(samples)
    if extra_normalized_parameters is not None and len(extra_normalized_parameters) > 0:
        extra_arr = np.clip(
            np.asarray(extra_normalized_parameters, dtype=np.float64), 0.0, 1.0
        )
        norm_arr = np.unique(np.concatenate((base_norm, extra_arr)))
    else:
        norm_arr = base_norm

    if degree == 3 and n_ctrl >= 4:
        u_arr = u_min + (u_max - u_min) * norm_arr
        u_arr[0] = u_min
        knots_arr = np.asarray(knots, dtype=np.float64)
        cx = np.asarray(ctrl_xyzabc[0], dtype=np.float64)
        cy = np.asarray(ctrl_xyzabc[1], dtype=np.float64)
        cz = np.asarray(ctrl_xyzabc[2], dtype=np.float64)
        xs, ys, zs = _eval_bspline_cubic_batch(u_arr, knots_arr, cx, cy, cz)
        dx = np.diff(xs)
        dy = np.diff(ys)
        dz = np.diff(zs)
        seg_dists = np.sqrt((dx * dx + dy * dy) + dz * dz)
        len_arr = np.empty(len(u_arr), dtype=np.float64)
        len_arr[0] = 0.0
        len_arr[1:] = np.cumsum(seg_dists)
        return u_arr.tolist(), len_arr.tolist(), float(len_arr[-1]), knots

    sorted_norm = norm_arr.tolist()

    u_list: List[float] = []
    len_list: List[float] = []

    prev_pos, span = _eval_bspline_point(u_min, degree, knots, ctrl_xyzabc, n_ctrl, degree)
    u_list.append(u_min)
    len_list.append(0.0)

    current_len = 0.0
    for normalized_u in sorted_norm[1:]:
        u = u_min + (u_max - u_min) * normalized_u
        curr_pos, span = _eval_bspline_point(u, degree, knots, ctrl_xyzabc, n_ctrl, span)
        dist = math.sqrt(
            (curr_pos.x - prev_pos.x) ** 2
            + (curr_pos.y - prev_pos.y) ** 2
            + (curr_pos.z - prev_pos.z) ** 2
        )
        current_len += dist
        u_list.append(u)
        len_list.append(current_len)
        prev_pos = curr_pos

    total_length = len_list[-1]
    return u_list, len_list, total_length, knots


def _arc_length_map_sample_count(control_point_count: int) -> int:
    """Return a conservative uniform budget for a fitted spline's arc map."""

    return max(
        _ARC_LENGTH_MAP_MIN_SAMPLES,
        max(2, int(control_point_count)) * _ARC_LENGTH_MAP_SAMPLES_PER_CONTROL_POINT,
    )


def _quaternion_angle_deg(left, right) -> float:
    w0, x0, y0, z0 = left
    w1, x1, y1, z1 = right
    dot = abs(sum((w0 * w1, x0 * x1, y0 * y1, z0 * z1)))
    if dot > 1.0:
        dot = 1.0
    return math.degrees(2.0 * math.acos(dot))


def _validate_max_angular_speed(max_angular_speed_deg_s: Optional[float]) -> Optional[float]:
    if max_angular_speed_deg_s is None:
        return None
    value = float(max_angular_speed_deg_s)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("max_angular_speed_deg_s must be finite and > 0")
    return value


def _pose_timing_increment(
    distance_mm: float,
    angle_deg: float,
    target_velocity: float,
    max_angular_speed_deg_s: Optional[float],
) -> float:
    """Return a smooth combined XYZ/orientation timing metric in millimetres."""
    if max_angular_speed_deg_s is None or angle_deg <= 0.0:
        return float(distance_mm)
    rotation_equivalent_mm = (
        float(target_velocity) * float(angle_deg) / max_angular_speed_deg_s
    )
    return math.hypot(float(distance_mm), rotation_equivalent_mm)


def _smoothed_pose_timing_increments(
    distances_mm,
    angles_deg,
    target_velocity: float,
    max_angular_speed_deg_s: Optional[float],
    t_acc: float,
    t_dec: float,
):
    """Build a look-ahead timing metric without local feedrate jumps.

    The raw orientation limit can rise sharply where surface curvature tends
    to zero.  A forward/backward reachable-speed envelope prevents Core from
    immediately accelerating back to the requested XYZ feedrate at that
    point.  The acceleration scale is derived from the curve's existing
    seventh-order ramp times, so no second UI motion model is introduced.
    """
    d_arr = np.maximum(0.0, np.asarray(distances_mm, dtype=np.float64))
    a_arr = np.maximum(0.0, np.asarray(angles_deg, dtype=np.float64))
    if d_arr.shape[0] != a_arr.shape[0]:
        raise ValueError("pose timing distances and angles must have equal lengths")
    if max_angular_speed_deg_s is None:
        return d_arr.tolist()
    n = d_arr.shape[0]
    if n == 0:
        return []

    v_t = float(target_velocity)
    w_max = float(max_angular_speed_deg_s)
    pos_d = d_arr > 1e-12
    equiv = (v_t * a_arr) / w_max
    hypot_val = np.hypot(d_arr, equiv)
    safe_h = np.where(pos_d & (hypot_val > 1e-18), hypot_val, 1.0)
    caps_arr = np.where(pos_d, (v_t * d_arr) / safe_h, v_t)

    if (t_dec > 0.0 or t_acc > 0.0) and n > 1 and float(np.min(caps_arr)) < v_t:
        caps = caps_arr.tolist()
        distances = d_arr.tolist()
        if t_dec > 0.0:
            two_dec = 2.0 * (v_t / float(t_dec))
            c_next = caps[n - 1]
            c_next_sq = c_next * c_next
            for index in range(n - 2, -1, -1):
                c_curr = caps[index]
                if c_next < c_curr:
                    cand_sq = c_next_sq + two_dec * distances[index]
                    if cand_sq < c_curr * c_curr:
                        c_curr = math.sqrt(cand_sq)
                        caps[index] = c_curr
                        c_next = c_curr
                        c_next_sq = cand_sq
                        continue
                c_next = c_curr
                c_next_sq = c_curr * c_curr
        if t_acc > 0.0:
            two_acc = 2.0 * (v_t / float(t_acc))
            c_prev = caps[0]
            c_prev_sq = c_prev * c_prev
            for index in range(1, n):
                c_curr = caps[index]
                if c_prev < c_curr:
                    cand_sq = c_prev_sq + two_acc * distances[index - 1]
                    if cand_sq < c_curr * c_curr:
                        c_curr = math.sqrt(cand_sq)
                        caps[index] = c_curr
                        c_prev = c_curr
                        c_prev_sq = cand_sq
                        continue
                c_prev = c_curr
                c_prev_sq = c_curr * c_curr
        caps_arr = np.asarray(caps, dtype=np.float64)

    req_t = np.where(pos_d, d_arr / np.maximum(caps_arr, 1e-12), 0.0)
    pos_a = a_arr > 1e-12
    if pos_a.any():
        req_t = np.maximum(req_t, np.where(pos_a, a_arr / w_max, 0.0))
    return (v_t * req_t).tolist()


def _interpolate_mapped_value(
    u: float,
    u_list: List[float],
    values: List[float],
    index: int,
) -> float:
    index = max(0, min(index, len(u_list) - 2))
    u0 = u_list[index]
    u1 = u_list[index + 1]
    if abs(u1 - u0) <= 1e-12:
        return float(values[index])
    ratio = max(0.0, min(1.0, (u - u0) / (u1 - u0)))
    return float(values[index]) + (float(values[index + 1]) - float(values[index])) * ratio


def _is_linear_fallback_curve(curve: GlobalCurveCommand) -> bool:
    if curve.raw != "fallback_linear":
        return False
    if len(curve.control_points) != 3:
        return False
    p0 = curve.control_points[0]
    return all(
        abs(cp.x - p0.x) < 1e-12
        and abs(cp.y - p0.y) < 1e-12
        and abs(cp.z - p0.z) < 1e-12
        and abs(cp.a - p0.a) < 1e-12
        and abs(cp.b - p0.b) < 1e-12
        and abs(cp.c - p0.c) < 1e-12
        for cp in curve.control_points[1:]
    )


def _lookup_u_from_s(
        s_norm: float,
        u_list: List[float],
        len_list: List[float],
        total_length: float) -> float:
    """给定归一化弧长 s_norm (0~1)，返回对应的 B 样条参数 u."""
    target_len = s_norm * total_length
    if target_len <= 1e-9:
        return u_list[0]
    if target_len >= total_length - 1e-9:
        return u_list[-1]

    idx = bisect.bisect_right(len_list, target_len)
    if idx == 0:
        return u_list[0]
    if idx >= len(len_list):
        return u_list[-1]

    l0 = len_list[idx - 1]
    l1 = len_list[idx]
    u0 = u_list[idx - 1]
    u1 = u_list[idx]
    if abs(l1 - l0) < 1e-12:
        return u0
    ratio = (target_len - l0) / (l1 - l0)
    return u0 + ratio * (u1 - u0)


def _lookup_u_from_target_len_monotonic(
    target_len: float,
    u_list: List[float],
    len_list: List[float],
    total_length: float,
    start_idx: int,
    node_speeds: Optional[ContinuousSpeedMapping] = None,
):
    """单调递增弧长的快速查找，返回 (u, idx)."""
    if target_len <= 1e-9:
        return u_list[0], 0
    if target_len >= total_length - 1e-9:
        return u_list[-1], max(0, len(len_list) - 2)

    idx = max(0, min(start_idx, len(len_list) - 2))
    while idx + 1 < len(len_list) and len_list[idx + 1] < target_len:
        idx += 1
    while idx > 0 and len_list[idx] > target_len:
        idx -= 1

    l0 = len_list[idx]
    l1 = len_list[idx + 1]
    u0 = u_list[idx]
    u1 = u_list[idx + 1]
    if abs(l1 - l0) < 1e-12:
        return u0, idx
    ratio = (target_len - l0) / (l1 - l0)
    if node_speeds is not None:
        ratio = float(
            map_timing_fraction_to_arc_fraction(
                ratio,
                float(node_speeds.node_speeds[idx]),
                float(node_speeds.node_speeds[idx + 1]),
                a0=float(node_speeds.node_accels[idx]),
                a1=float(node_speeds.node_accels[idx + 1]),
                dt_seg=float(node_speeds.seg_dts[idx]),
            )
        )
    return u0 + ratio * (u1 - u0), idx


# -------------------------- 七阶 S 曲线剖面 --------------------------

def _sept_poly_base(tau: float) -> float:
    """归一化 0->1 七阶位置曲线，v/a/jerk 在两端为 0."""
    return (35.0 * tau**4) - (84.0 * tau**5) + (70.0 * tau**6) - (20.0 * tau**7)


def _three_stage_sept_poly(t: float, total: float, t_acc: float, t_dec: float) -> float:
    """
    三段式七阶 S 曲线：加速-匀速-减速，输出归一化路程 s(t)∈[0,1].

    若无匀速段，则退化为对称 S 曲线（总时长 t_acc+t_dec）。
    """
    if t <= 0.0:
        return 0.0
    if t >= total:
        return 1.0

    t_flat = total - t_acc - t_dec
    if t_flat < 0:
        # 时间不足形成匀速段，保持对称 S 曲线
        return t / total

    k = 2.1875  # 基函数导数峰值
    denom = t_flat + (t_acc + t_dec) / k
    if denom <= 0:
        return t / total
    v_flat = 1.0 / denom  # 归一化匀速速度

    if t < t_acc:
        tau = 0.5 * (t / t_acc)
        return (2.0 * v_flat * t_acc / k) * _sept_poly_base(tau)
    elif t < (total - t_dec):
        s_acc = v_flat * t_acc / k
        return s_acc + v_flat * (t - t_acc)
    else:
        t_rem = total - t
        tau = 0.5 * (t_rem / t_dec)
        s_rem = (2.0 * v_flat * t_dec / k) * _sept_poly_base(tau)
        return 1.0 - s_rem


_SEPT_HALF_RAMP_ACCEL_COEFF = 96.0 / (25.0 * math.sqrt(5.0))
_SEPT_HALF_RAMP_JERK_COEFF = 6.0


def _enforce_ramp_kinematic_lower_bounds(
    t_acc: float,
    t_dec: float,
    target_v: float,
    slowdown_config,
) -> tuple[float, float]:
    """Extend outer seventh-order start/stop ramp durations to respect explicit a/j limits.

    For the half-range seventh-order S-curve P(tau) with tau = t / (2 * t_ramp)
    on [0, 0.5], the exact peak tangential acceleration and jerk are
    c_a * v / t_ramp (c_a = 96 / (25 * sqrt(5)) ~= 1.71730) and
    6 * v / t_ramp^2 respectively. When no explicit acceleration/jerk limit is
    configured on slowdown_config, (t_acc, t_dec) are returned unchanged.
    """
    if slowdown_config is None or target_v <= 0.0:
        return float(t_acc), float(t_dec)
    a_acc = getattr(slowdown_config, "max_tangential_accel_mm_s2", None)
    a_dec = getattr(slowdown_config, "max_tangential_decel_mm_s2", None)
    j_max = getattr(slowdown_config, "max_jerk_mm_s3", None)
    out_acc = float(t_acc)
    out_dec = float(t_dec)
    v = float(target_v)
    if a_acc is not None and float(a_acc) > 0.0:
        out_acc = max(out_acc, _SEPT_HALF_RAMP_ACCEL_COEFF * v / float(a_acc))
    if a_dec is not None and float(a_dec) > 0.0:
        out_dec = max(out_dec, _SEPT_HALF_RAMP_ACCEL_COEFF * v / float(a_dec))
    if j_max is not None and float(j_max) > 0.0:
        t_j = math.sqrt(_SEPT_HALF_RAMP_JERK_COEFF * v / float(j_max))
        out_acc = max(out_acc, t_j)
        out_dec = max(out_dec, t_j)
    return out_acc, out_dec

def _compute_time_profile(length: float, target_v: float, t_acc: float, t_dec: float):
    """
    根据弧长和目标匀速计算总时间与匀速时间.

    若长度过短，则匀速段为 0，总时间=t_acc+t_dec。
    """
    if length <= 0.0 or target_v <= 0.0:
        return 0.0, 0.0
    k = 2.1875
    nominal_time = length / target_v
    effective_acc_dec = (t_acc + t_dec) / k
    t_flat = nominal_time - effective_acc_dec
    if t_flat < 0:
        t_flat = 0.0
    total_time = t_acc + t_flat + t_dec
    return total_time, t_flat


def _orientation_only_samples(
    curve: GlobalCurveCommand,
    ctrl: List[Position],
    dt: float,
    max_angular_speed_deg_s: Optional[float],
):
    """Sample an in-place KUKA rotation with the seventh-order S curve.

    Core previously collapsed a zero-XYZ move to a single row even when its
    ABC changed.  That makes a layer-dependent surface normal an RSI jump.
    """

    start = curve.start_pos
    end = ctrl[-1]
    start_q = kuka_abc_to_quaternion(start.a, start.b, start.c)
    end_q = kuka_abc_to_quaternion(end.a, end.b, end.c)
    angle_deg = _quaternion_angle_deg(start_q, end_q)
    if angle_deg <= 1e-9:
        yield InterpolatedPoint(
            t=0.0, pos=start, e=curve.e_val, extrude_speed=0.0,
            feedrate_mm_min=curve.feedrate, cmd_type=curve.type,
            line=curve.line, raw=curve.raw,
        )
        return

    # The largest derivative of the seventh-order base curve is 2.1875.
    # Account for it so every emitted RSI frame remains below the angle step.
    max_step_deg = (
        _MAX_ORIENTATION_STEP_DEG
        if max_angular_speed_deg_s is None
        else max_angular_speed_deg_s * dt
    )
    steps = max(1, int(math.ceil(angle_deg * 2.1875 / max_step_deg)))
    start_e = curve.e_val - curve.delta_e
    previous_e = start_e
    previous_abc = (start.a, start.b, start.c)
    for index in range(steps + 1):
        ratio = _sept_poly_base(index / steps)
        q = quaternion_slerp(start_q, end_q, ratio)
        a, b, c = quaternion_to_kuka_abc(q, near_deg=previous_abc)
        current_e = start_e + curve.delta_e * ratio
        delta_e = current_e - previous_e
        yield InterpolatedPoint(
            t=index * dt,
            pos=Position(start.x, start.y, start.z, a, b, c),
            e=current_e,
            extrude_speed=delta_e / dt if dt > 0.0 else 0.0,
            feedrate_mm_min=0.0,
            cmd_type=curve.type,
            line=curve.line,
            raw=curve.raw,
        )
        previous_e = current_e
        previous_abc = (a, b, c)


def _travel_waypoint_ramp_s(
    ramp_limit_s: float,
    timing_length: float,
    target_velocity: float,
) -> float:
    """Return a bounded per-edge ramp for an exact waypoint stop."""
    if ramp_limit_s <= 0.0 or target_velocity <= 0.0:
        return 0.0
    proportional_ramp = 0.5 * timing_length / target_velocity
    return min(
        float(ramp_limit_s),
        max(_TRAVEL_WAYPOINT_MIN_RAMP_S, proportional_ramp),
    )


def _sample_travel_polyline_with_waypoint_stops(
    curve: GlobalCurveCommand,
    points: List[Position],
    seg_lengths: List[float],
    seg_angles: List[float],
    e_profile: Optional[List[float]],
    *,
    dt: float,
    target_velocity: float,
    t_acc: float,
    t_dec: float,
    max_angular_speed_deg_s: Optional[float],
):
    """Sample every preserved travel edge with a zero-speed waypoint stop.

    Each edge gets an independent seventh-order start/stop profile. Repeating
    the shared waypoint as the next edge's first frame creates one explicit
    stationary RSI frame, so XYZ and KUKA ABC both restart from zero discrete
    velocity without changing the obstacle-avoiding polyline geometry.
    """
    total_length = sum(seg_lengths)
    curve_start_e = curve.e_val - curve.delta_e
    current_e = curve_start_e
    cumulative_length = 0.0
    elapsed_t = 0.0
    previous_abc = (points[0].a, points[0].b, points[0].c)

    for seg_idx, (start, end, seg_len, seg_angle) in enumerate(
        zip(points, points[1:], seg_lengths, seg_angles)
    ):
        timing_length = _pose_timing_increment(
            seg_len,
            seg_angle,
            target_velocity,
            max_angular_speed_deg_s,
        )
        if timing_length <= 1e-12:
            cumulative_length += seg_len
            continue

        seg_t_acc = _travel_waypoint_ramp_s(
            t_acc, timing_length, target_velocity
        )
        seg_t_dec = _travel_waypoint_ramp_s(
            t_dec, timing_length, target_velocity
        )
        total_time, _ = _compute_time_profile(
            timing_length, target_velocity, seg_t_acc, seg_t_dec
        )
        if total_time <= 0.0:
            cumulative_length += seg_len
            continue
        num_steps = int(math.ceil(total_time / dt))
        corrected_total_time = num_steps * dt

        if e_profile is None:
            segment_start_e = (
                curve_start_e
                if total_length <= 1e-12
                else curve_start_e
                + curve.delta_e * (cumulative_length / total_length)
            )
            segment_end_e = (
                curve.e_val
                if total_length <= 1e-12
                else curve_start_e
                + curve.delta_e * ((cumulative_length + seg_len) / total_length)
            )
        else:
            segment_start_e = e_profile[seg_idx]
            segment_end_e = e_profile[seg_idx + 1]

        start_q = kuka_abc_to_quaternion(start.a, start.b, start.c)
        end_q = kuka_abc_to_quaternion(end.a, end.b, end.c)
        previous_local = 0.0

        for step in range(num_steps + 1):
            local_t = step * dt
            local = _three_stage_sept_poly(
                local_t, corrected_total_time, seg_t_acc, seg_t_dec
            )
            local = max(0.0, min(1.0, local))
            if step == num_steps:
                local = 1.0

            pos = Position(
                x=start.x + (end.x - start.x) * local,
                y=start.y + (end.y - start.y) * local,
                z=start.z + (end.z - start.z) * local,
                a=start.a,
                b=start.b,
                c=start.c,
            )
            q = quaternion_slerp(start_q, end_q, local)
            pos.a, pos.b, pos.c = quaternion_to_kuka_abc(
                q, near_deg=previous_abc
            )
            previous_abc = (pos.a, pos.b, pos.c)

            target_e = segment_start_e + (
                segment_end_e - segment_start_e
            ) * local
            delta_e = target_e - current_e
            current_e = target_e
            delta_s = (local - previous_local) * seg_len
            previous_local = local

            yield InterpolatedPoint(
                t=elapsed_t + local_t,
                pos=pos,
                e=current_e,
                extrude_speed=delta_e / dt if dt > 0.0 else 0.0,
                feedrate_mm_min=(delta_s / dt * 60.0) if dt > 0.0 else 0.0,
                cmd_type=curve.type,
                line=curve.line,
                raw=curve.raw,
            )

        cumulative_length += seg_len
        # The next edge starts with the same pose on the following RSI frame.
        elapsed_t += corrected_total_time + dt


# -------------------------- 采样主逻辑 --------------------------

def sample_global_curve_iter(
    curve: GlobalCurveCommand,
    dt: float = 0.004,
    target_velocity: float = 10.0,  # mm/s
    t_acc: float = 2.0,
    t_dec: float = 2.0,
    max_angular_speed_deg_s: Optional[float] = None,
    profile: Optional[dict] = None,
    fiber_corner_compensation=None,
    corner_speed_slowdown=None,
):
    """
    对一条全局 B 样条进行时间参数化并采样（生成器）.

    - 入口/出口 v/a/jerk 均为 0，对称加/减速时间固定。
    - 匀速段无法满足时自动退化为对称 S 曲线（速度整体下降，不超速）。
    - 挤出按弧长比例分配，保持绝对挤出量不变；启用拐角外圈补偿时在弯曲处按测地曲率平滑提升，
      启用拐角降速（如 PVA 支撑）时按曲率平滑降低进给速度并保持 dE/ds 精确守恒。
    """
    if curve is None:
        return

    max_angular_speed_deg_s = _validate_max_angular_speed(
        max_angular_speed_deg_s
    )
    corner_config = active_fiber_corner_config(fiber_corner_compensation)
    slowdown_config = active_corner_speed_slowdown(corner_speed_slowdown)
    apply_corner_comp = (
        (corner_config is not None or slowdown_config is not None)
        and curve.type != "TRAVEL"
        and float(curve.delta_e) > 0.0
    )
    if apply_corner_comp and slowdown_config is not None:
        t_acc, t_dec = _enforce_ramp_kinematic_lower_bounds(
            t_acc, t_dec, target_velocity, slowdown_config
        )

    ctrl = [curve.start_pos] + curve.control_points
    degree = 3
    n_ctrl = len(ctrl)
    ctrl_xyzabc = _split_ctrl_components(ctrl)

    if profile is not None:
        profile.setdefault("sample_arc_map_s", 0.0)
        profile.setdefault("sample_lookup_s", 0.0)
        profile.setdefault("sample_deboor_s", 0.0)
        profile.setdefault("sample_pose_s", 0.0)
        profile.setdefault("sample_extrude_s", 0.0)

    if all(
        abs(point.x - curve.start_pos.x) <= 1e-9
        and abs(point.y - curve.start_pos.y) <= 1e-9
        and abs(point.z - curve.start_pos.z) <= 1e-9
        for point in ctrl[1:]
    ):
        yield from _orientation_only_samples(
            curve, ctrl, dt, max_angular_speed_deg_s
        )
        return

    if (curve.cmd or "").upper() == "POLYLINE":
        points = [curve.start_pos] + list(curve.control_points)
        e_profile = _polyline_e_profile(curve, len(points))
        point_qs = [kuka_abc_to_quaternion(p.a, p.b, p.c) for p in points]
        seg_lengths = []
        seg_angles = []
        total_length = 0.0
        for index, (start, end) in enumerate(zip(points, points[1:])):
            length = math.sqrt(
                (end.x - start.x) ** 2
                + (end.y - start.y) ** 2
                + (end.z - start.z) ** 2
            )
            seg_lengths.append(length)
            seg_angles.append(
                _quaternion_angle_deg(point_qs[index], point_qs[index + 1])
            )
            total_length += length
        if total_length <= 1e-9:
            yield InterpolatedPoint(
                t=0.0,
                pos=curve.start_pos,
                e=curve.e_val,
                extrude_speed=0.0,
                feedrate_mm_min=curve.feedrate,
                cmd_type=curve.type,
                line=curve.line,
                raw=curve.raw,
            )
            return

        if curve.type == "TRAVEL" and len(points) > 2:
            yield from _sample_travel_polyline_with_waypoint_stops(
                curve,
                points,
                seg_lengths,
                seg_angles,
                e_profile,
                dt=dt,
                target_velocity=target_velocity,
                t_acc=t_acc,
                t_dec=t_dec,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
            )
            return

        start_e = curve.e_val - curve.delta_e
        node_speeds = None
        if apply_corner_comp:
            (
                points,
                point_qs,
                seg_lengths,
                timing_seg_lengths,
                e_profile,
                node_speeds,
            ) = _prepare_polyline_corner_compensation(
                points,
                point_qs,
                seg_lengths,
                total_length,
                e_profile,
                start_e=start_e,
                delta_e=curve.delta_e,
                target_velocity=target_velocity,
                t_acc=t_acc,
                t_dec=t_dec,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                corner_config=corner_config,
                slowdown_config=slowdown_config,
            )
        else:
            timing_seg_lengths = _smoothed_pose_timing_increments(
                seg_lengths,
                seg_angles,
                target_velocity,
                max_angular_speed_deg_s,
                t_acc,
                t_dec,
            )
        total_timing_length = sum(timing_seg_lengths)
        total_time, _ = _compute_time_profile(
            total_timing_length, target_velocity, t_acc, t_dec
        )
        if total_time <= 0.0:
            return
        num_steps = int(math.ceil(total_time / dt))
        corrected_total_time = num_steps * dt
        current_e = start_e
        prev_s = 0.0
        seg_idx = 0
        seg_start_s = 0.0
        seg_start_timing = 0.0
        previous_abc = (points[0].a, points[0].b, points[0].c)
        all_const_orient = all(
            p.a == points[0].a and p.b == points[0].b and p.c == points[0].c
            for p in points[1:]
        )
        const_abc = (
            quaternion_to_kuka_abc(
                quaternion_slerp_normalized(point_qs[0], point_qs[0], 0.0),
                near_deg=previous_abc,
            )
            if all_const_orient
            else None
        )

        for i in range(num_steps + 1):
            t = i * dt
            s_norm = _three_stage_sept_poly(t, corrected_total_time, t_acc, t_dec)
            s_norm_clamped = max(0.0, min(1.0, s_norm))
            if i == num_steps:
                s_norm_clamped = 1.0

            curr_timing = s_norm_clamped * total_timing_length
            while (
                seg_idx < len(timing_seg_lengths) - 1
                and curr_timing > seg_start_timing + timing_seg_lengths[seg_idx]
            ):
                seg_start_s += seg_lengths[seg_idx]
                seg_start_timing += timing_seg_lengths[seg_idx]
                seg_idx += 1

            seg_len = seg_lengths[seg_idx]
            timing_seg_len = timing_seg_lengths[seg_idx]
            local = (
                0.0
                if timing_seg_len <= 1e-12
                else (curr_timing - seg_start_timing) / timing_seg_len
            )
            local = max(0.0, min(1.0, local))
            if node_speeds is not None:
                local = float(
                    map_timing_fraction_to_arc_fraction(
                        local,
                        float(node_speeds.node_speeds[seg_idx]),
                        float(node_speeds.node_speeds[seg_idx + 1]),
                        a0=float(node_speeds.node_accels[seg_idx]),
                        a1=float(node_speeds.node_accels[seg_idx + 1]),
                        dt_seg=float(node_speeds.seg_dts[seg_idx]),
                    )
                )
            curr_s = seg_start_s + local * seg_len
            start = points[seg_idx]
            end = points[seg_idx + 1]
            if const_abc is not None:
                pos = Position(
                    x=start.x + (end.x - start.x) * local,
                    y=start.y + (end.y - start.y) * local,
                    z=start.z + (end.z - start.z) * local,
                    a=const_abc[0],
                    b=const_abc[1],
                    c=const_abc[2],
                )
            else:
                q = quaternion_slerp_normalized(
                    point_qs[seg_idx], point_qs[seg_idx + 1], local
                )
                pa, pb, pc = quaternion_to_kuka_abc(q, near_deg=previous_abc)
                previous_abc = (pa, pb, pc)
                pos = Position(
                    x=start.x + (end.x - start.x) * local,
                    y=start.y + (end.y - start.y) * local,
                    z=start.z + (end.z - start.z) * local,
                    a=pa,
                    b=pb,
                    c=pc,
                )

            delta_s = curr_s - prev_s
            if e_profile is None:
                delta_e = curve.delta_e * (delta_s / total_length)
                current_e += delta_e
            else:
                target_e = e_profile[seg_idx] + (
                    e_profile[seg_idx + 1] - e_profile[seg_idx]
                ) * local
                delta_e = target_e - current_e
                current_e = target_e
            prev_s = curr_s
            feed_mm_s = delta_s / dt if dt > 0 else 0.0
            feed_mm_min = feed_mm_s * 60.0
            extrude_speed = delta_e / dt if dt > 0 else 0.0

            yield InterpolatedPoint(
                t=t,
                pos=pos,
                e=current_e,
                extrude_speed=extrude_speed,
                feedrate_mm_min=feed_mm_min,
                cmd_type=curve.type,
                line=curve.line,
                raw=curve.raw,
            )
        return

    if _is_linear_fallback_curve(curve):
        end_pos = curve.control_points[-1]
        dx = end_pos.x - curve.start_pos.x
        dy = end_pos.y - curve.start_pos.y
        dz = end_pos.z - curve.start_pos.z
        total_length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if total_length <= 1e-9:
            yield InterpolatedPoint(
                t=0.0,
                pos=curve.start_pos,
                e=curve.e_val,
                extrude_speed=0.0,
                feedrate_mm_min=curve.feedrate,
                cmd_type=curve.type,
                line=curve.line,
                raw=curve.raw,
            )
            return

        angle_deg = _quaternion_angle_deg(
            kuka_abc_to_quaternion(
                curve.start_pos.a, curve.start_pos.b, curve.start_pos.c
            ),
            kuka_abc_to_quaternion(end_pos.a, end_pos.b, end_pos.c),
        )
        timing_length = _pose_timing_increment(
            total_length,
            angle_deg,
            target_velocity,
            max_angular_speed_deg_s,
        )
        total_time, _ = _compute_time_profile(
            timing_length, target_velocity, t_acc, t_dec
        )
        if total_time <= 0.0:
            return
        num_steps = int(math.ceil(total_time / dt))
        corrected_total_time = num_steps * dt
        start_e = curve.e_val - curve.delta_e
        current_e = start_e
        prev_s = 0.0

        same_orientation = (
            abs(curve.start_pos.a - end_pos.a) < 1e-9
            and abs(curve.start_pos.b - end_pos.b) < 1e-9
            and abs(curve.start_pos.c - end_pos.c) < 1e-9
        )

        start_q = end_q = None
        previous_abc = (curve.start_pos.a, curve.start_pos.b, curve.start_pos.c)
        if not same_orientation:
            start_q = kuka_abc_to_quaternion(
                curve.start_pos.a, curve.start_pos.b, curve.start_pos.c,
            )
            end_q = kuka_abc_to_quaternion(end_pos.a, end_pos.b, end_pos.c)

        for i in range(num_steps + 1):
            t = i * dt
            s_norm = _three_stage_sept_poly(t, corrected_total_time, t_acc, t_dec)
            s_norm_clamped = max(0.0, min(1.0, s_norm))
            if i == num_steps:
                s_norm_clamped = 1.0

            pos = Position(
                x=curve.start_pos.x + dx * s_norm_clamped,
                y=curve.start_pos.y + dy * s_norm_clamped,
                z=curve.start_pos.z + dz * s_norm_clamped,
                a=curve.start_pos.a,
                b=curve.start_pos.b,
                c=curve.start_pos.c,
            )

            if same_orientation:
                pos.a = curve.start_pos.a
                pos.b = curve.start_pos.b
                pos.c = curve.start_pos.c
            else:
                q = quaternion_slerp(start_q, end_q, s_norm_clamped)
                pos.a, pos.b, pos.c = quaternion_to_kuka_abc(q, near_deg=previous_abc)
            previous_abc = (pos.a, pos.b, pos.c)

            curr_s = s_norm_clamped * total_length
            delta_s = curr_s - prev_s
            delta_e = curve.delta_e * (delta_s / total_length)
            current_e += delta_e
            prev_s = curr_s
            feed_mm_s = delta_s / dt if dt > 0 else 0.0
            feed_mm_min = feed_mm_s * 60.0
            extrude_speed = delta_e / dt if dt > 0 else 0.0

            yield InterpolatedPoint(
                t=t,
                pos=pos,
                e=current_e,
                extrude_speed=extrude_speed,
                feedrate_mm_min=feed_mm_min,
                cmd_type=curve.type,
                line=curve.line,
                raw=curve.raw,
            )
        return

    # 构建弧长映射
    t0 = time.perf_counter()
    u_list, len_list, total_length, knots = _build_arc_length_map(
        ctrl,
        degree=degree,
        samples=_arc_length_map_sample_count(len(ctrl)),
        extra_normalized_parameters=_orientation_refinement_parameters(
            curve.orientation_parameters
        ),
    )
    if profile is not None:
        profile["sample_arc_map_s"] += time.perf_counter() - t0
    if total_length <= 1e-9:
        # 退化：零长度，直接返回终点
        yield InterpolatedPoint(
            t=0.0,
            pos=curve.start_pos,
            e=curve.e_val,
            extrude_speed=0.0,
            feedrate_mm_min=curve.feedrate,
            cmd_type=curve.type,
            line=curve.line,
            raw=curve.raw,
        )
        return

    # 时间规划：在 XYZ 弧长之外加入四元数角距离。高曲率区域因此自动
    # 获得更多时间，同时仍由同一条七阶进度曲线驱动 XYZ、ABC 与 E。
    orientation_parameters = curve.orientation_parameters
    orientation_quaternions = curve.orientation_quaternions
    orientation_tangents = (
        _build_orientation_tangents(orientation_quaternions, orientation_parameters)
        if orientation_parameters and orientation_quaternions
        else None
    )
    sampling_orientation_quaternions = (
        [normalize_quaternion(value) for value in orientation_quaternions]
        if orientation_parameters and orientation_quaternions
        else None
    )
    sampling_orientation_tangents = (
        orientation_tangents
        if isinstance(orientation_tangents, _OrientationCubicSegments)
        else (
            [normalize_quaternion(value) for value in orientation_tangents]
            if orientation_tangents
            else None
        )
    )
    end_pos = ctrl[-1]
    start_q = kuka_abc_to_quaternion(
        curve.start_pos.a, curve.start_pos.b, curve.start_pos.c,
    )
    end_q = kuka_abc_to_quaternion(end_pos.a, end_pos.b, end_pos.c)
    constant_orientation = (
        abs(curve.start_pos.a - end_pos.a) < 1e-9
        and abs(curve.start_pos.b - end_pos.b) < 1e-9
        and abs(curve.start_pos.c - end_pos.c) < 1e-9
        and not (orientation_parameters and orientation_quaternions)
    )
    u_min = knots[degree]
    u_max = knots[n_ctrl]
    u_span = u_max - u_min
    start_e = curve.e_val - curve.delta_e
    source_e_profile = validate_source_e_profile(
        curve.source_e_parameters,
        curve.source_e_values,
        start_e=start_e,
        end_e=curve.e_val,
    )
    source_e_parameter_mode = str(
        getattr(curve, "source_e_parameter_mode", "curve_u") or "curve_u"
    )
    fixed_a = curve.start_pos.a
    fixed_b = curve.start_pos.b
    fixed_c = curve.start_pos.c

    comp_e_list = None
    spline_node_speeds = None
    if apply_corner_comp:
        (
            u_list,
            len_list,
            total_length,
            knots,
            timing_len_arr,
            total_timing_length,
            comp_e_arr,
            spline_node_speeds,
        ) = _prepare_spline_corner_compensation(
            ctrl,
            degree,
            u_list,
            len_list,
            total_length,
            knots,
            extra_normalized_parameters=_orientation_refinement_parameters(
                curve.orientation_parameters
            ),
            orientation_parameters=orientation_parameters,
            sampling_orientation_quaternions=sampling_orientation_quaternions,
            sampling_orientation_tangents=sampling_orientation_tangents,
            constant_orientation=constant_orientation,
            start_q=start_q,
            end_q=end_q,
            fixed_abc=(fixed_a, fixed_b, fixed_c),
            source_e_profile=source_e_profile,
            source_e_parameter_mode=source_e_parameter_mode,
            start_e=start_e,
            delta_e=curve.delta_e,
            target_velocity=target_velocity,
            t_acc=t_acc,
            t_dec=t_dec,
            max_angular_speed_deg_s=max_angular_speed_deg_s,
            corner_config=corner_config,
            slowdown_config=slowdown_config,
        )
        u_min = knots[degree]
        u_max = knots[n_ctrl]
        u_span = u_max - u_min
        timing_len_list = timing_len_arr.tolist()
        comp_e_list = comp_e_arr.tolist()
    else:
        timing_distances = []
        timing_angles = []
        previous_q = None
        for index, u_value in enumerate(u_list):
            normalized_u = (u_value - u_min) / u_span if u_span > 1e-12 else 0.0
            normalized_s = len_list[index] / total_length
            if orientation_parameters and orientation_quaternions:
                current_q = _sample_kuka_orientation(
                    normalized_u,
                    orientation_parameters,
                    sampling_orientation_quaternions,
                    sampling_orientation_tangents,
                    normalized_inputs=True,
                )
            elif constant_orientation:
                current_q = start_q
            else:
                current_q = quaternion_slerp(start_q, end_q, normalized_s)
            if previous_q is not None:
                timing_distances.append(
                    len_list[index] - len_list[index - 1]
                )
                timing_angles.append(
                    _quaternion_angle_deg(previous_q, current_q)
                )
            previous_q = current_q

        timing_increments = _smoothed_pose_timing_increments(
            timing_distances,
            timing_angles,
            target_velocity,
            max_angular_speed_deg_s,
            t_acc,
            t_dec,
        )
        timing_len_list = [0.0]
        for increment in timing_increments:
            timing_len_list.append(timing_len_list[-1] + increment)
        total_timing_length = timing_len_list[-1]
    total_time, t_flat = _compute_time_profile(
        total_timing_length, target_velocity, t_acc, t_dec
    )
    if total_time <= 0.0:
        return

    num_steps = int(math.ceil(total_time / dt))
    corrected_total_time = num_steps * dt
    current_e = start_e

    # 姿态：Planner 曲线使用位置参数轴上的 KUKA 四元数样本；旧调用者
    # 保留端点 SLERP 回退。
    previous_abc = (fixed_a, fixed_b, fixed_c)

    prev_s = 0.0
    lookup_idx = 0
    span = degree
    precomputed_abc = None
    if orientation_parameters and orientation_quaternions and dt > 0.0 and dt <= 0.02 and (num_steps + 1) >= 16:
        _t_pose_pre0 = time.perf_counter()
        _count = num_steps + 1
        _aa = np.empty(_count, dtype=np.float64)
        _bb = np.empty(_count, dtype=np.float64)
        _cc = np.empty(_count, dtype=np.float64)
        _prev_abc = (fixed_a, fixed_b, fixed_c)
        _l_idx = 0
        for _i in range(_count):
            _t = _i * dt
            _s_val = _three_stage_sept_poly(_t, corrected_total_time, t_acc, t_dec)
            _s_clamped = 1.0 if _i == num_steps else max(0.0, min(1.0, _s_val))
            _u, _l_idx = _lookup_u_from_target_len_monotonic(
                _s_clamped * total_timing_length,
                u_list,
                timing_len_list,
                total_timing_length,
                _l_idx,
                node_speeds=spline_node_speeds,
            )
            _nu = (_u - u_min) / u_span if u_span > 1e-12 else 0.0
            _nu = max(0.0, min(1.0, _nu))
            _q = _sample_kuka_orientation(
                _nu,
                orientation_parameters,
                sampling_orientation_quaternions,
                sampling_orientation_tangents,
                normalized_inputs=True,
            )
            _pa, _pb, _pc = quaternion_to_kuka_abc(_q, near_deg=_prev_abc)
            _prev_abc = (_pa, _pb, _pc)
            _aa[_i] = _pa
            _bb[_i] = _pb
            _cc[_i] = _pc
        _aa, _bb, _cc = _smooth_orientation_abc_series(_aa, _bb, _cc, dt)
        precomputed_abc = (_aa, _bb, _cc)
        if profile is not None:
            profile["sample_pose_s"] += time.perf_counter() - _t_pose_pre0

    for i in range(num_steps + 1):
        t = i * dt
        s_norm = _three_stage_sept_poly(t, corrected_total_time, t_acc, t_dec)
        s_norm_clamped = max(0.0, min(1.0, s_norm))
        if i == num_steps:
            s_norm_clamped = 1.0  # 确保最后一点落在终点

        curr_timing_length = s_norm_clamped * total_timing_length
        t_lookup0 = time.perf_counter()
        u, lookup_idx = _lookup_u_from_target_len_monotonic(
            curr_timing_length,
            u_list,
            timing_len_list,
            total_timing_length,
            lookup_idx,
            node_speeds=spline_node_speeds,
        )
        curr_s = _interpolate_mapped_value(
            u, u_list, len_list, lookup_idx
        )
        if profile is not None:
            profile["sample_lookup_s"] += time.perf_counter() - t_lookup0

        t_deboor0 = time.perf_counter()
        p, span = _eval_bspline_point(u, degree, knots, ctrl_xyzabc, n_ctrl, span)
        if profile is not None:
            profile["sample_deboor_s"] += time.perf_counter() - t_deboor0

        # 姿态插值
        t_pose0 = time.perf_counter()
        normalized_u = (u - u_min) / u_span if u_span > 1e-12 else 0.0
        normalized_u = max(0.0, min(1.0, normalized_u))
        if precomputed_abc is not None:
            p.a = float(precomputed_abc[0][i])
            p.b = float(precomputed_abc[1][i])
            p.c = float(precomputed_abc[2][i])
        elif orientation_parameters and orientation_quaternions:
            q = _sample_kuka_orientation(
                normalized_u,
                orientation_parameters,
                sampling_orientation_quaternions,
                sampling_orientation_tangents,
                normalized_inputs=True,
            )
            p.a, p.b, p.c = quaternion_to_kuka_abc(q, near_deg=previous_abc)
        elif constant_orientation:
            p.a = fixed_a
            p.b = fixed_b
            p.c = fixed_c
        else:
            spatial_ratio = curr_s / total_length
            q = quaternion_slerp(start_q, end_q, spatial_ratio)
            p.a, p.b, p.c = quaternion_to_kuka_abc(q, near_deg=previous_abc)
        previous_abc = (p.a, p.b, p.c)
        if profile is not None:
            profile["sample_pose_s"] += time.perf_counter() - t_pose0

        # 挤出分配：拐角外圈补偿优先；否则显式源 E 走参数化分段线性；缺失时保留旧弧长比例。
        t_extrude0 = time.perf_counter()
        delta_s = curr_s - prev_s
        if comp_e_list is not None:
            if i == 0:
                target_e = comp_e_list[0]
            elif i == num_steps:
                target_e = comp_e_list[-1]
            else:
                target_e = _interpolate_mapped_value(
                    u, u_list, comp_e_list, lookup_idx
                )
            delta_e = target_e - current_e
            if delta_e < 0.0:
                delta_e = 0.0
                target_e = current_e
            current_e = target_e
        elif source_e_profile is None:
            delta_e = curve.delta_e * (delta_s / total_length)
            current_e += delta_e
        else:
            if i == 0:
                target_e = source_e_profile[1][0]
            elif i == num_steps:
                target_e = source_e_profile[1][-1]
            else:
                if source_e_parameter_mode == "fit_arc_fraction":
                    e_query_param = (
                        min(1.0, max(0.0, curr_s / total_length))
                        if total_length > 1e-12
                        else 0.0
                    )
                else:
                    e_query_param = normalized_u
                target_e = _sample_source_e_profile(
                    e_query_param,
                    source_e_profile[0],
                    source_e_profile[1],
                )
            delta_e = target_e - current_e
            if delta_e < -1e-9:
                raise ValueError("source E profile produced a negative sampled extrusion increment")
            if delta_e < 0.0:
                delta_e = 0.0
                target_e = current_e
            current_e = target_e
        prev_s = curr_s

        # 速度估计：用前一帧差分
        feed_mm_s = delta_s / dt if dt > 0 else 0.0
        feed_mm_min = feed_mm_s * 60.0
        extrude_speed = delta_e / dt if dt > 0 else 0.0
        if profile is not None:
            profile["sample_extrude_s"] += time.perf_counter() - t_extrude0

        yield InterpolatedPoint(
            t=t,
            pos=p,
            e=current_e,
            extrude_speed=extrude_speed,
            feedrate_mm_min=feed_mm_min,
            cmd_type=curve.type,
            line=curve.line,
            raw=curve.raw,
        )


def _polyline_e_profile(
    curve: GlobalCurveCommand,
    point_count: int,
) -> Optional[List[float]]:
    profile = getattr(curve, "e_profile", None)
    if profile is None:
        return None
    values = [float(value) for value in profile]
    if len(values) != point_count:
        raise ValueError(
            "polyline E profile must contain one absolute E value per control point"
        )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("polyline E profile must contain only finite values")
    if any(right < left - 1e-6 for left, right in zip(values, values[1:])):
        raise ValueError("polyline E profile must be non-decreasing")
    start_e = float(curve.e_val - curve.delta_e)
    if abs(values[0] - start_e) > 1e-5 or abs(values[-1] - float(curve.e_val)) > 1e-5:
        raise ValueError("polyline E profile endpoints must match curve E state")
    return values


def _eval_spline_map_xyz(
    ctrl: List[Position],
    u_arr: np.ndarray,
    knots: List[float],
    degree: int,
) -> np.ndarray:
    """Evaluate XYZ coordinates on an arc-length map parameter array."""
    n_ctrl = len(ctrl)
    if degree == 3 and n_ctrl >= 4:
        knots_arr = np.asarray(knots, dtype=np.float64)
        cx = np.array([p.x for p in ctrl], dtype=np.float64)
        cy = np.array([p.y for p in ctrl], dtype=np.float64)
        cz = np.array([p.z for p in ctrl], dtype=np.float64)
        xs, ys, zs = _eval_bspline_cubic_batch(u_arr, knots_arr, cx, cy, cz)
        return np.column_stack((xs, ys, zs))
    ctrl_xyzabc = _split_ctrl_components(ctrl)
    pts = np.empty((len(u_arr), 3), dtype=np.float64)
    span = degree
    for idx_i, u_val in enumerate(u_arr.tolist()):
        pos, span = _eval_bspline_point(
            u_val, degree, knots, ctrl_xyzabc, n_ctrl, span
        )
        pts[idx_i, 0] = pos.x
        pts[idx_i, 1] = pos.y
        pts[idx_i, 2] = pos.z
    return pts


def _prepare_polyline_corner_compensation(
    points: List[Position],
    point_qs,
    seg_lengths: List[float],
    total_length: float,
    e_profile: Optional[List[float]],
    *,
    start_e: float,
    delta_e: float,
    target_velocity: float,
    t_acc: float,
    t_dec: float,
    max_angular_speed_deg_s: Optional[float],
    corner_config: Optional[FiberCornerCompensationConfig] = None,
    slowdown_config: Optional[CornerSpeedSlowdownConfig] = None,
):
    """Build a subdivided polyline grid with corner outer-arc E and/or smooth corner slowdown."""
    n_pts = len(points)
    pts_xyz = np.array([(p.x, p.y, p.z) for p in points], dtype=np.float64)
    if e_profile is not None:
        base_e_vertices = np.asarray(e_profile, dtype=np.float64)
    else:
        cum_s = np.empty(n_pts, dtype=np.float64)
        cum_s[0] = 0.0
        if n_pts > 1:
            cum_s[1:] = np.cumsum(np.asarray(seg_lengths, dtype=np.float64))
        base_e_vertices = start_e + float(delta_e) * (cum_s / float(total_length))

    analysis_step = min(
        cfg.analysis_step_mm()
        for cfg in (corner_config, slowdown_config)
        if cfg is not None
    )
    grid_xyz, grid_s, grid_base_e, grid_seg_idx, grid_local_t = (
        subdivide_polyline_for_corner_analysis(
            pts_xyz,
            seg_lengths,
            base_e_vertices,
            analysis_step,
        )
    )
    all_const_orient = all(
        p.a == points[0].a and p.b == points[0].b and p.c == points[0].c
        for p in points[1:]
    )
    n_grid = len(grid_s)
    if all_const_orient:
        p0 = points[0]
        grid_points = [
            Position(x, y, z, p0.a, p0.b, p0.c)
            for x, y, z in grid_xyz.tolist()
        ]
        grid_qs = [point_qs[0]] * n_grid
        if abs(p0.b) <= 1e-12 and abs(p0.c) <= 1e-12:
            grid_normals = None
        else:
            n0 = kuka_abc_tool_normals(
                np.array([p0.a], dtype=np.float64),
                np.array([p0.b], dtype=np.float64),
                np.array([p0.c], dtype=np.float64),
            )[0]
            grid_normals = np.broadcast_to(n0, (n_grid, 3))
        grid_angles = None
    else:
        grid_points = []
        grid_qs = []
        previous_abc = (points[0].a, points[0].b, points[0].c)
        for xyz_row, seg_i, loc_t in zip(
            grid_xyz.tolist(), grid_seg_idx.tolist(), grid_local_t.tolist()
        ):
            q = quaternion_slerp_normalized(
                point_qs[seg_i], point_qs[seg_i + 1], loc_t
            )
            pa, pb, pc = quaternion_to_kuka_abc(q, near_deg=previous_abc)
            previous_abc = (pa, pb, pc)
            grid_qs.append(q)
            grid_points.append(Position(xyz_row[0], xyz_row[1], xyz_row[2], pa, pb, pc))
        grid_normals = quaternion_tool_normals(grid_qs)
        grid_angles = [
            _quaternion_angle_deg(grid_qs[i], grid_qs[i + 1])
            for i in range(n_grid - 1)
        ]

    if corner_config is not None:
        comp_e, _, timing_scales = apply_corner_extrusion_profile(
            grid_xyz,
            grid_s,
            grid_normals,
            grid_base_e,
            corner_config,
        )
    else:
        comp_e = grid_base_e
        timing_scales = np.ones(max(0, n_grid - 1), dtype=np.float64)

    eff_t_acc = float(t_acc)
    eff_t_dec = float(t_dec)
    geodesic_kappa = None
    spatial_kappa = None
    max_t_acc = None
    max_t_dec = None
    max_n_acc = None
    max_jerk = None
    if slowdown_config is not None:
        geodesic_kappa = compute_geodesic_window_curvature(
            grid_xyz,
            grid_s,
            grid_normals,
            window_length_mm=slowdown_config.window_length_mm,
        )
        slow_scales = compute_corner_slowdown_timing_scales(
            grid_xyz,
            grid_s,
            grid_normals,
            slowdown_config,
            precomputed_kappa=geodesic_kappa,
        )
        timing_scales = np.maximum(timing_scales, slow_scales)
        if slowdown_config.corner_ramp_s > 0.0:
            eff_t_acc = min(eff_t_acc, float(slowdown_config.corner_ramp_s))
            eff_t_dec = min(eff_t_dec, float(slowdown_config.corner_ramp_s))
        max_t_acc = slowdown_config.max_tangential_accel_mm_s2
        max_t_dec = slowdown_config.max_tangential_decel_mm_s2
        max_n_acc = slowdown_config.max_normal_accel_mm_s2
        max_jerk = slowdown_config.max_jerk_mm_s3
        if max_n_acc is not None and float(max_n_acc) > 0.0:
            spatial_kappa = compute_spatial_window_curvature(
                grid_xyz,
                grid_s,
                window_length_mm=slowdown_config.window_length_mm,
            )

    grid_seg_lengths_arr = np.diff(grid_s)
    timing_inc_arr, node_speeds = compute_continuous_speed_timing_profile(
        grid_seg_lengths_arr,
        target_velocity=target_velocity,
        t_acc=eff_t_acc,
        t_dec=eff_t_dec,
        angles_deg=grid_angles,
        max_angular_speed_deg_s=max_angular_speed_deg_s,
        timing_scales=timing_scales,
        geodesic_curvatures=geodesic_kappa,
        spatial_curvatures=spatial_kappa,
        max_tangential_accel_mm_s2=max_t_acc,
        max_tangential_decel_mm_s2=max_t_dec,
        max_normal_accel_mm_s2=max_n_acc,
        max_jerk_mm_s3=max_jerk,
    )
    return (
        grid_points,
        grid_qs,
        grid_seg_lengths_arr.tolist(),
        timing_inc_arr.tolist(),
        comp_e.tolist(),
        node_speeds,
    )


def _prepare_spline_corner_compensation(
    ctrl: List[Position],
    degree: int,
    u_list: List[float],
    len_list: List[float],
    total_length: float,
    knots: List[float],
    *,
    extra_normalized_parameters,
    orientation_parameters,
    sampling_orientation_quaternions,
    sampling_orientation_tangents,
    constant_orientation: bool,
    start_q,
    end_q,
    fixed_abc: tuple[float, float, float],
    source_e_profile,
    source_e_parameter_mode: str = "curve_u",
    start_e: float,
    delta_e: float,
    target_velocity: float,
    t_acc: float,
    t_dec: float,
    max_angular_speed_deg_s: Optional[float],
    corner_config: Optional[FiberCornerCompensationConfig] = None,
    slowdown_config: Optional[CornerSpeedSlowdownConfig] = None,
):
    """Build fine arc map, optional outer-arc E, and look-ahead corner timing for a B-spline."""
    step_cap = min(
        cfg.analysis_step_mm()
        for cfg in (corner_config, slowdown_config)
        if cfg is not None
    )
    len_arr = np.asarray(len_list, dtype=np.float64)
    if len_arr.size >= 2 and float(np.max(np.diff(len_arr))) > step_cap * 1.25:
        needed_samples = min(
            200_000,
            max(len(u_list) - 1, int(math.ceil(total_length / step_cap))),
        )
        if needed_samples > len(u_list) - 1:
            u_list, len_list, total_length, knots = _build_arc_length_map(
                ctrl,
                degree=degree,
                samples=needed_samples,
                extra_normalized_parameters=extra_normalized_parameters,
            )
            len_arr = np.asarray(len_list, dtype=np.float64)

    u_arr = np.asarray(u_list, dtype=np.float64)
    map_xyz = _eval_spline_map_xyz(ctrl, u_arr, knots, degree)
    u_min = knots[degree]
    u_max = knots[len(ctrl)]
    u_span = u_max - u_min
    norm_u_arr = (
        np.clip((u_arr - u_min) / u_span, 0.0, 1.0)
        if u_span > 1e-12
        else np.zeros(len(u_list), dtype=np.float64)
    )

    if constant_orientation:
        fixed_a, fixed_b, fixed_c = fixed_abc
        if abs(fixed_b) <= 1e-12 and abs(fixed_c) <= 1e-12:
            map_normals = None
        else:
            n0 = kuka_abc_tool_normals(
                np.array([fixed_a], dtype=np.float64),
                np.array([fixed_b], dtype=np.float64),
                np.array([fixed_c], dtype=np.float64),
            )[0]
            map_normals = np.broadcast_to(n0, (len(u_list), 3))
        timing_angles = None
    else:
        if (
            orientation_parameters is not None
            and len(orientation_parameters) > 0
            and sampling_orientation_quaternions is not None
            and len(sampling_orientation_quaternions) > 0
        ):
            qs_map = _sample_kuka_orientation_batch(
                norm_u_arr,
                orientation_parameters,
                sampling_orientation_quaternions,
                sampling_orientation_tangents,
                normalized_inputs=True,
            )
        else:
            sq_b = np.broadcast_to(np.asarray(start_q, dtype=np.float64), (len(u_list), 4))
            eq_b = np.broadcast_to(np.asarray(end_q, dtype=np.float64), (len(u_list), 4))
            qs_map = quaternion_slerp_normalized_batch(
                sq_b, eq_b, len_arr / total_length
            )
        timing_angles = quaternion_angle_deg_batch(qs_map[:-1], qs_map[1:]).tolist()
        map_normals = quaternion_tool_normals(qs_map)

    if source_e_profile is None:
        map_base_e = start_e + float(delta_e) * (len_arr / float(total_length))
    else:
        ep_params = np.asarray(source_e_profile[0], dtype=np.float64)
        ep_vals = np.asarray(source_e_profile[1], dtype=np.float64)
        if source_e_parameter_mode == "fit_arc_fraction":
            e_query_arr = (
                np.clip(len_arr / float(total_length), 0.0, 1.0)
                if float(total_length) > 1e-12
                else np.zeros(len(u_list), dtype=np.float64)
            )
        else:
            e_query_arr = norm_u_arr
        map_base_e = np.interp(e_query_arr, ep_params, ep_vals)
        map_base_e[0] = ep_vals[0]
        map_base_e[-1] = ep_vals[-1]

    if corner_config is not None:
        comp_e_arr, _, timing_scales = apply_corner_extrusion_profile(
            map_xyz,
            len_arr,
            map_normals,
            map_base_e,
            corner_config,
        )
    else:
        comp_e_arr = map_base_e
        timing_scales = np.ones(max(0, len(len_arr) - 1), dtype=np.float64)

    eff_t_acc = float(t_acc)
    eff_t_dec = float(t_dec)
    geodesic_kappa = None
    spatial_kappa = None
    max_t_acc = None
    max_t_dec = None
    max_n_acc = None
    max_jerk = None
    if slowdown_config is not None:
        geodesic_kappa = compute_geodesic_window_curvature(
            map_xyz,
            len_arr,
            map_normals,
            window_length_mm=slowdown_config.window_length_mm,
        )
        slow_scales = compute_corner_slowdown_timing_scales(
            map_xyz,
            len_arr,
            map_normals,
            slowdown_config,
            precomputed_kappa=geodesic_kappa,
        )
        timing_scales = np.maximum(timing_scales, slow_scales)
        if slowdown_config.corner_ramp_s > 0.0:
            eff_t_acc = min(eff_t_acc, float(slowdown_config.corner_ramp_s))
            eff_t_dec = min(eff_t_dec, float(slowdown_config.corner_ramp_s))
        max_t_acc = slowdown_config.max_tangential_accel_mm_s2
        max_t_dec = slowdown_config.max_tangential_decel_mm_s2
        max_n_acc = slowdown_config.max_normal_accel_mm_s2
        max_jerk = slowdown_config.max_jerk_mm_s3
        if max_n_acc is not None and float(max_n_acc) > 0.0:
            spatial_kappa = compute_spatial_window_curvature(
                map_xyz,
                len_arr,
                window_length_mm=slowdown_config.window_length_mm,
            )

    timing_increments, node_speeds = compute_continuous_speed_timing_profile(
        np.diff(len_arr),
        target_velocity=target_velocity,
        t_acc=eff_t_acc,
        t_dec=eff_t_dec,
        angles_deg=timing_angles,
        max_angular_speed_deg_s=max_angular_speed_deg_s,
        timing_scales=timing_scales,
        geodesic_curvatures=geodesic_kappa,
        spatial_curvatures=spatial_kappa,
        max_tangential_accel_mm_s2=max_t_acc,
        max_tangential_decel_mm_s2=max_t_dec,
        max_normal_accel_mm_s2=max_n_acc,
        max_jerk_mm_s3=max_jerk,
    )
    timing_len_arr = np.empty(len(u_list), dtype=np.float64)
    timing_len_arr[0] = 0.0
    timing_len_arr[1:] = np.cumsum(timing_increments)
    total_timing_length = float(timing_len_arr[-1])
    return (
        u_list,
        len_list,
        total_length,
        knots,
        timing_len_arr,
        total_timing_length,
        comp_e_arr,
        node_speeds,
    )


def sample_global_curve_columns(
    curve: GlobalCurveCommand,
    dt: float = 0.004,
    target_velocity: float = 10.0,
    t_acc: float = 2.0,
    t_dec: float = 2.0,
    max_angular_speed_deg_s: Optional[float] = None,
    profile: Optional[dict] = None,
    fiber_corner_compensation=None,
    corner_speed_slowdown=None,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Columnar bit-exact sampler returning ``(x, y, z, a, b, c, e)`` float64 arrays.

    Avoids per-frame Python ``Position``/``InterpolatedPoint`` object churn
    while preserving exact numerical equivalence with ``sample_global_curve_iter``.
    """
    if curve is None:
        return None

    max_angular_speed_deg_s = _validate_max_angular_speed(max_angular_speed_deg_s)
    corner_config = active_fiber_corner_config(fiber_corner_compensation)
    slowdown_config = active_corner_speed_slowdown(corner_speed_slowdown)
    apply_corner_comp = (
        (corner_config is not None or slowdown_config is not None)
        and curve.type != "TRAVEL"
        and float(curve.delta_e) > 0.0
    )
    if apply_corner_comp and slowdown_config is not None:
        t_acc, t_dec = _enforce_ramp_kinematic_lower_bounds(
            t_acc, t_dec, target_velocity, slowdown_config
        )
    ctrl = [curve.start_pos] + curve.control_points
    degree = 3
    n_ctrl = len(ctrl)

    if profile is not None:
        profile.setdefault("sample_arc_map_s", 0.0)
        profile.setdefault("sample_lookup_s", 0.0)
        profile.setdefault("sample_deboor_s", 0.0)
        profile.setdefault("sample_pose_s", 0.0)
        profile.setdefault("sample_extrude_s", 0.0)

    if all(
        abs(point.x - curve.start_pos.x) <= 1e-9
        and abs(point.y - curve.start_pos.y) <= 1e-9
        and abs(point.z - curve.start_pos.z) <= 1e-9
        for point in ctrl[1:]
    ):
        pts = list(_orientation_only_samples(curve, ctrl, dt, max_angular_speed_deg_s))
        if not pts:
            return None
        return (
            np.array([p.pos.x for p in pts], dtype=np.float64),
            np.array([p.pos.y for p in pts], dtype=np.float64),
            np.array([p.pos.z for p in pts], dtype=np.float64),
            np.array([p.pos.a for p in pts], dtype=np.float64),
            np.array([p.pos.b for p in pts], dtype=np.float64),
            np.array([p.pos.c for p in pts], dtype=np.float64),
            np.array([p.e for p in pts], dtype=np.float64),
        )

    if (curve.cmd or "").upper() == "POLYLINE":
        points = [curve.start_pos] + list(curve.control_points)
        e_profile = _polyline_e_profile(curve, len(points))
        point_qs = [kuka_abc_to_quaternion(p.a, p.b, p.c) for p in points]
        seg_lengths = []
        seg_angles = []
        total_length = 0.0
        for index, (start, end) in enumerate(zip(points, points[1:])):
            length = math.sqrt(
                (end.x - start.x) ** 2
                + (end.y - start.y) ** 2
                + (end.z - start.z) ** 2
            )
            seg_lengths.append(length)
            seg_angles.append(
                _quaternion_angle_deg(point_qs[index], point_qs[index + 1])
            )
            total_length += length
        if total_length <= 1e-9:
            sp = curve.start_pos
            return (
                np.array([sp.x], dtype=np.float64),
                np.array([sp.y], dtype=np.float64),
                np.array([sp.z], dtype=np.float64),
                np.array([sp.a], dtype=np.float64),
                np.array([sp.b], dtype=np.float64),
                np.array([sp.c], dtype=np.float64),
                np.array([curve.e_val], dtype=np.float64),
            )
        if curve.type == "TRAVEL" and len(points) > 2:
            pts = list(
                _sample_travel_polyline_with_waypoint_stops(
                    curve,
                    points,
                    seg_lengths,
                    seg_angles,
                    e_profile,
                    dt=dt,
                    target_velocity=target_velocity,
                    t_acc=t_acc,
                    t_dec=t_dec,
                    max_angular_speed_deg_s=max_angular_speed_deg_s,
                )
            )
            if not pts:
                return None
            return (
                np.array([p.pos.x for p in pts], dtype=np.float64),
                np.array([p.pos.y for p in pts], dtype=np.float64),
                np.array([p.pos.z for p in pts], dtype=np.float64),
                np.array([p.pos.a for p in pts], dtype=np.float64),
                np.array([p.pos.b for p in pts], dtype=np.float64),
                np.array([p.pos.c for p in pts], dtype=np.float64),
                np.array([p.e for p in pts], dtype=np.float64),
            )

        start_e = curve.e_val - curve.delta_e
        node_speeds = None
        if apply_corner_comp:
            (
                points,
                point_qs,
                seg_lengths,
                timing_seg_lengths,
                e_profile,
                node_speeds,
            ) = _prepare_polyline_corner_compensation(
                points,
                point_qs,
                seg_lengths,
                total_length,
                e_profile,
                start_e=start_e,
                delta_e=curve.delta_e,
                target_velocity=target_velocity,
                t_acc=t_acc,
                t_dec=t_dec,
                max_angular_speed_deg_s=max_angular_speed_deg_s,
                corner_config=corner_config,
                slowdown_config=slowdown_config,
            )
        else:
            timing_seg_lengths = _smoothed_pose_timing_increments(
                seg_lengths,
                seg_angles,
                target_velocity,
                max_angular_speed_deg_s,
                t_acc,
                t_dec,
            )
        total_timing_length = sum(timing_seg_lengths)
        total_time, _ = _compute_time_profile(
            total_timing_length, target_velocity, t_acc, t_dec
        )
        if total_time <= 0.0:
            return None
        num_steps = int(math.ceil(total_time / dt))
        corrected_total_time = num_steps * dt
        count = num_steps + 1
        t_arr = np.arange(count, dtype=np.float64) * dt
        s_norm = np.clip(
            _three_stage_sept_poly_batch(t_arr, corrected_total_time, t_acc, t_dec),
            0.0,
            1.0,
        )
        s_norm[-1] = 1.0
        curr_timing = s_norm * total_timing_length

        n_segs = len(timing_seg_lengths)
        timing_seg_arr = np.asarray(timing_seg_lengths, dtype=np.float64)
        seg_len_arr = np.asarray(seg_lengths, dtype=np.float64)
        seg_start_timing = np.empty(n_segs, dtype=np.float64)
        seg_start_timing[0] = 0.0
        if n_segs > 1:
            seg_start_timing[1:] = np.cumsum(timing_seg_arr[:-1])
        seg_end_timing = seg_start_timing + timing_seg_arr
        seg_start_s = np.empty(n_segs, dtype=np.float64)
        seg_start_s[0] = 0.0
        if n_segs > 1:
            seg_start_s[1:] = np.cumsum(seg_len_arr[:-1])

        seg_idx = np.searchsorted(seg_end_timing, curr_timing, side="left")
        seg_idx = np.clip(seg_idx, 0, n_segs - 1)
        t_seg = timing_seg_arr[seg_idx]
        local = np.where(
            t_seg <= 1e-12,
            0.0,
            (curr_timing - seg_start_timing[seg_idx])
            / np.where(t_seg <= 1e-12, 1.0, t_seg),
        )
        local = np.clip(local, 0.0, 1.0)
        if node_speeds is not None:
            local = map_timing_fraction_to_arc_fraction(
                local,
                node_speeds.node_speeds[seg_idx],
                node_speeds.node_speeds[seg_idx + 1],
                a0=node_speeds.node_accels[seg_idx],
                a1=node_speeds.node_accels[seg_idx + 1],
                dt_seg=node_speeds.seg_dts[seg_idx],
            )
        curr_s = seg_start_s[seg_idx] + local * seg_len_arr[seg_idx]

        px = np.array([p.x for p in points], dtype=np.float64)
        py = np.array([p.y for p in points], dtype=np.float64)
        pz = np.array([p.z for p in points], dtype=np.float64)
        xs = px[seg_idx] + (px[seg_idx + 1] - px[seg_idx]) * local
        ys = py[seg_idx] + (py[seg_idx + 1] - py[seg_idx]) * local
        zs = pz[seg_idx] + (pz[seg_idx + 1] - pz[seg_idx]) * local

        previous_abc = (points[0].a, points[0].b, points[0].c)
        all_const_orient = all(
            p.a == points[0].a and p.b == points[0].b and p.c == points[0].c
            for p in points[1:]
        )
        if all_const_orient:
            ca, cb, cc_val = quaternion_to_kuka_abc(
                quaternion_slerp_normalized(point_qs[0], point_qs[0], 0.0),
                near_deg=previous_abc,
            )
            aa = np.full(count, ca, dtype=np.float64)
            bb = np.full(count, cb, dtype=np.float64)
            cc = np.full(count, cc_val, dtype=np.float64)
        else:
            pqs_arr = np.asarray(point_qs, dtype=np.float64)
            q_sampled = quaternion_slerp_normalized_batch(
                pqs_arr[seg_idx], pqs_arr[seg_idx + 1], local
            )
            aa, bb, cc = quaternion_to_kuka_abc_batch(
                q_sampled, near_deg=previous_abc, sequential_unwrap=True
            )

        start_e = curve.e_val - curve.delta_e
        if e_profile is None:
            delta_s = np.empty(count, dtype=np.float64)
            delta_s[0] = curr_s[0]
            if count > 1:
                delta_s[1:] = curr_s[1:] - curr_s[:-1]
            delta_e = curve.delta_e * (delta_s / total_length)
            delta_e[0] += start_e
            es = np.cumsum(delta_e)
        else:
            e_arr = np.asarray(e_profile, dtype=np.float64)
            es = e_arr[seg_idx] + (e_arr[seg_idx + 1] - e_arr[seg_idx]) * local
        return xs, ys, zs, aa, bb, cc, es

    if _is_linear_fallback_curve(curve):
        end_pos = curve.control_points[-1]
        dx = end_pos.x - curve.start_pos.x
        dy = end_pos.y - curve.start_pos.y
        dz = end_pos.z - curve.start_pos.z
        total_length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if total_length <= 1e-9:
            sp = curve.start_pos
            return (
                np.array([sp.x], dtype=np.float64),
                np.array([sp.y], dtype=np.float64),
                np.array([sp.z], dtype=np.float64),
                np.array([sp.a], dtype=np.float64),
                np.array([sp.b], dtype=np.float64),
                np.array([sp.c], dtype=np.float64),
                np.array([curve.e_val], dtype=np.float64),
            )
        angle_deg = _quaternion_angle_deg(
            kuka_abc_to_quaternion(
                curve.start_pos.a, curve.start_pos.b, curve.start_pos.c
            ),
            kuka_abc_to_quaternion(end_pos.a, end_pos.b, end_pos.c),
        )
        timing_length = _pose_timing_increment(
            total_length, angle_deg, target_velocity, max_angular_speed_deg_s
        )
        total_time, _ = _compute_time_profile(
            timing_length, target_velocity, t_acc, t_dec
        )
        if total_time <= 0.0:
            return None
        num_steps = int(math.ceil(total_time / dt))
        corrected_total_time = num_steps * dt
        count = num_steps + 1
        t_arr = np.arange(count, dtype=np.float64) * dt
        s_norm = np.clip(
            _three_stage_sept_poly_batch(t_arr, corrected_total_time, t_acc, t_dec),
            0.0,
            1.0,
        )
        s_norm[-1] = 1.0
        xs = curve.start_pos.x + dx * s_norm
        ys = curve.start_pos.y + dy * s_norm
        zs = curve.start_pos.z + dz * s_norm

        same_orientation = (
            abs(curve.start_pos.a - end_pos.a) < 1e-9
            and abs(curve.start_pos.b - end_pos.b) < 1e-9
            and abs(curve.start_pos.c - end_pos.c) < 1e-9
        )
        if same_orientation:
            aa = np.full(count, curve.start_pos.a, dtype=np.float64)
            bb = np.full(count, curve.start_pos.b, dtype=np.float64)
            cc = np.full(count, curve.start_pos.c, dtype=np.float64)
        else:
            start_q = kuka_abc_to_quaternion(
                curve.start_pos.a, curve.start_pos.b, curve.start_pos.c
            )
            end_q = kuka_abc_to_quaternion(end_pos.a, end_pos.b, end_pos.c)
            previous_abc = (curve.start_pos.a, curve.start_pos.b, curve.start_pos.c)
            sq_arr = np.broadcast_to(np.asarray(start_q, dtype=np.float64), (count, 4))
            eq_arr = np.broadcast_to(np.asarray(end_q, dtype=np.float64), (count, 4))
            q_sampled = quaternion_slerp_normalized_batch(sq_arr, eq_arr, s_norm)
            aa, bb, cc = quaternion_to_kuka_abc_batch(
                q_sampled, near_deg=previous_abc, sequential_unwrap=True
            )

        start_e = curve.e_val - curve.delta_e
        curr_s = s_norm * total_length
        delta_s = np.empty(count, dtype=np.float64)
        delta_s[0] = curr_s[0]
        if count > 1:
            delta_s[1:] = curr_s[1:] - curr_s[:-1]
        delta_e = curve.delta_e * (delta_s / total_length)
        delta_e[0] += start_e
        es = np.cumsum(delta_e)
        return xs, ys, zs, aa, bb, cc, es

    t0 = time.perf_counter()
    u_list, len_list, total_length, knots = _build_arc_length_map(
        ctrl,
        degree=degree,
        samples=_arc_length_map_sample_count(len(ctrl)),
        extra_normalized_parameters=_orientation_refinement_parameters(
            curve.orientation_parameters
        ),
    )
    if profile is not None:
        profile["sample_arc_map_s"] += time.perf_counter() - t0
    if total_length <= 1e-9:
        sp = curve.start_pos
        return (
            np.array([sp.x], dtype=np.float64),
            np.array([sp.y], dtype=np.float64),
            np.array([sp.z], dtype=np.float64),
            np.array([sp.a], dtype=np.float64),
            np.array([sp.b], dtype=np.float64),
            np.array([sp.c], dtype=np.float64),
            np.array([curve.e_val], dtype=np.float64),
        )

    orientation_parameters = curve.orientation_parameters
    orientation_quaternions = curve.orientation_quaternions
    has_orientation_curve = bool(orientation_parameters and orientation_quaternions)
    orientation_parameters_arr = (
        np.asarray(orientation_parameters, dtype=np.float64)
        if has_orientation_curve
        else None
    )
    sampling_orientation_quaternions = (
        normalize_quaternions_batch(np.asarray(orientation_quaternions, dtype=np.float64))
        if has_orientation_curve
        else None
    )
    orientation_tangents = (
        _build_orientation_tangents(
            sampling_orientation_quaternions, orientation_parameters_arr
        )
        if has_orientation_curve
        else None
    )
    sampling_orientation_tangents = (
        orientation_tangents
        if isinstance(orientation_tangents, _OrientationCubicSegments)
        else (
            normalize_quaternions_batch(np.asarray(orientation_tangents, dtype=np.float64))
            if orientation_tangents
            else None
        )
    )
    end_pos = ctrl[-1]
    start_q = kuka_abc_to_quaternion(
        curve.start_pos.a, curve.start_pos.b, curve.start_pos.c
    )
    end_q = kuka_abc_to_quaternion(end_pos.a, end_pos.b, end_pos.c)
    constant_orientation = (
        abs(curve.start_pos.a - end_pos.a) < 1e-9
        and abs(curve.start_pos.b - end_pos.b) < 1e-9
        and abs(curve.start_pos.c - end_pos.c) < 1e-9
        and not (orientation_parameters and orientation_quaternions)
    )
    u_min = knots[degree]
    u_max = knots[n_ctrl]
    u_span = u_max - u_min
    start_e = curve.e_val - curve.delta_e
    source_e_profile = validate_source_e_profile(
        curve.source_e_parameters,
        curve.source_e_values,
        start_e=start_e,
        end_e=curve.e_val,
    )
    source_e_parameter_mode = str(
        getattr(curve, "source_e_parameter_mode", "curve_u") or "curve_u"
    )
    fixed_a = curve.start_pos.a
    fixed_b = curve.start_pos.b
    fixed_c = curve.start_pos.c

    comp_e_arr = None
    spline_node_speeds = None
    if apply_corner_comp:
        (
            u_list,
            len_list,
            total_length,
            knots,
            timing_len_arr,
            total_timing_length,
            comp_e_arr,
            spline_node_speeds,
        ) = _prepare_spline_corner_compensation(
            ctrl,
            degree,
            u_list,
            len_list,
            total_length,
            knots,
            extra_normalized_parameters=_orientation_refinement_parameters(
                curve.orientation_parameters
            ),
            orientation_parameters=orientation_parameters_arr,
            sampling_orientation_quaternions=sampling_orientation_quaternions,
            sampling_orientation_tangents=sampling_orientation_tangents,
            constant_orientation=constant_orientation,
            start_q=start_q,
            end_q=end_q,
            fixed_abc=(fixed_a, fixed_b, fixed_c),
            source_e_profile=source_e_profile,
            source_e_parameter_mode=source_e_parameter_mode,
            start_e=start_e,
            delta_e=curve.delta_e,
            target_velocity=target_velocity,
            t_acc=t_acc,
            t_dec=t_dec,
            max_angular_speed_deg_s=max_angular_speed_deg_s,
            corner_config=corner_config,
            slowdown_config=slowdown_config,
        )
        u_min = knots[degree]
        u_max = knots[n_ctrl]
        u_span = u_max - u_min
        u_arr = np.asarray(u_list, dtype=np.float64)
        len_arr = np.asarray(len_list, dtype=np.float64)
    else:
        u_arr = np.asarray(u_list, dtype=np.float64)
        len_arr = np.asarray(len_list, dtype=np.float64)

        if constant_orientation:
            timing_len_arr = len_arr
            total_timing_length = total_length
        else:
            norm_u_map = (
                (u_arr - u_min) / u_span
                if u_span > 1e-12
                else np.zeros_like(u_arr)
            )
            if has_orientation_curve:
                qs_map = _sample_kuka_orientation_batch(
                    norm_u_map,
                    orientation_parameters_arr,
                    sampling_orientation_quaternions,
                    sampling_orientation_tangents,
                    normalized_inputs=True,
                )
            else:
                norm_s_map = len_arr / total_length
                sq_b = np.broadcast_to(np.asarray(start_q, dtype=np.float64), (len(u_arr), 4))
                eq_b = np.broadcast_to(np.asarray(end_q, dtype=np.float64), (len(u_arr), 4))
                qs_map = quaternion_slerp_normalized_batch(sq_b, eq_b, norm_s_map)
            timing_distances = np.diff(len_arr)
            timing_angles = quaternion_angle_deg_batch(qs_map[:-1], qs_map[1:])

            timing_increments = _smoothed_pose_timing_increments(
                timing_distances,
                timing_angles,
                target_velocity,
                max_angular_speed_deg_s,
                t_acc,
                t_dec,
            )
            timing_len_arr = np.empty(len(u_list), dtype=np.float64)
            timing_len_arr[0] = 0.0
            timing_len_arr[1:] = np.cumsum(np.asarray(timing_increments, dtype=np.float64))
            total_timing_length = float(timing_len_arr[-1])

    total_time, _ = _compute_time_profile(
        total_timing_length, target_velocity, t_acc, t_dec
    )
    if total_time <= 0.0:
        return None

    num_steps = int(math.ceil(total_time / dt))
    corrected_total_time = num_steps * dt

    count = num_steps + 1
    t_arr = np.arange(count, dtype=np.float64) * dt
    s_norm = np.clip(
        _three_stage_sept_poly_batch(t_arr, corrected_total_time, t_acc, t_dec),
        0.0,
        1.0,
    )
    s_norm[-1] = 1.0
    curr_timing_length = s_norm * total_timing_length

    t_lookup0 = time.perf_counter()
    max_idx = max(0, len(timing_len_arr) - 2)
    idx = np.searchsorted(timing_len_arr, curr_timing_length, side="left") - 1
    idx = np.clip(idx, 0, max_idx)
    low_mask = curr_timing_length <= 1e-9
    high_mask = curr_timing_length >= total_timing_length - 1e-9
    idx = np.where(low_mask, 0, np.where(high_mask, max_idx, idx))

    l0 = timing_len_arr[idx]
    l1 = timing_len_arr[idx + 1]
    u0 = u_arr[idx]
    u1 = u_arr[idx + 1]
    dl = l1 - l0
    small_dl = np.abs(dl) < 1e-12
    ratio_l = np.where(
        small_dl, 0.0, (curr_timing_length - l0) / np.where(small_dl, 1.0, dl)
    )
    if spline_node_speeds is not None:
        ratio_l = map_timing_fraction_to_arc_fraction(
            ratio_l,
            spline_node_speeds.node_speeds[idx],
            spline_node_speeds.node_speeds[idx + 1],
            a0=spline_node_speeds.node_accels[idx],
            a1=spline_node_speeds.node_accels[idx + 1],
            dt_seg=spline_node_speeds.seg_dts[idx],
        )
    u_eval = u0 + ratio_l * (u1 - u0)
    u_eval = np.where(low_mask, u_arr[0], np.where(high_mask, u_arr[-1], u_eval))

    du = u1 - u0
    small_du = np.abs(du) <= 1e-12
    ratio_u = np.clip(
        np.where(small_du, 0.0, (u_eval - u0) / np.where(small_du, 1.0, du)),
        0.0,
        1.0,
    )
    curr_s = len_arr[idx] + (len_arr[idx + 1] - len_arr[idx]) * ratio_u
    if profile is not None:
        profile["sample_lookup_s"] += time.perf_counter() - t_lookup0

    t_deboor0 = time.perf_counter()
    knots_arr = np.asarray(knots, dtype=np.float64)
    cx = np.array([p.x for p in ctrl], dtype=np.float64)
    cy = np.array([p.y for p in ctrl], dtype=np.float64)
    cz = np.array([p.z for p in ctrl], dtype=np.float64)
    xs, ys, zs = _eval_bspline_cubic_batch(u_eval, knots_arr, cx, cy, cz)
    if profile is not None:
        profile["sample_deboor_s"] += time.perf_counter() - t_deboor0

    t_pose0 = time.perf_counter()
    normalized_u_arr = (
        np.clip((u_eval - u_min) / u_span, 0.0, 1.0)
        if u_span > 1e-12
        else np.zeros(count, dtype=np.float64)
    )
    fixed_a = curve.start_pos.a
    fixed_b = curve.start_pos.b
    fixed_c = curve.start_pos.c
    if constant_orientation:
        aa = np.full(count, fixed_a, dtype=np.float64)
        bb = np.full(count, fixed_b, dtype=np.float64)
        cc = np.full(count, fixed_c, dtype=np.float64)
    elif has_orientation_curve:
        previous_abc = (fixed_a, fixed_b, fixed_c)
        q_sampled = _sample_kuka_orientation_batch(
            normalized_u_arr,
            orientation_parameters_arr,
            sampling_orientation_quaternions,
            sampling_orientation_tangents,
            normalized_inputs=True,
        )
        aa, bb, cc = quaternion_to_kuka_abc_batch(
            q_sampled, near_deg=previous_abc, sequential_unwrap=True
        )
        aa, bb, cc = _smooth_orientation_abc_series(aa, bb, cc, dt)
    else:
        previous_abc = (fixed_a, fixed_b, fixed_c)
        sq_b = np.broadcast_to(np.asarray(start_q, dtype=np.float64), (count, 4))
        eq_b = np.broadcast_to(np.asarray(end_q, dtype=np.float64), (count, 4))
        q_sampled = quaternion_slerp_normalized_batch(sq_b, eq_b, curr_s / total_length)
        aa, bb, cc = quaternion_to_kuka_abc_batch(
            q_sampled, near_deg=previous_abc, sequential_unwrap=True
        )
    if profile is not None:
        profile["sample_pose_s"] += time.perf_counter() - t_pose0

    t_extrude0 = time.perf_counter()
    if comp_e_arr is not None:
        raw_e = comp_e_arr[idx] + (comp_e_arr[idx + 1] - comp_e_arr[idx]) * ratio_u
        raw_e[0] = comp_e_arr[0]
        raw_e[-1] = comp_e_arr[-1]
        es = np.maximum.accumulate(np.maximum(raw_e, comp_e_arr[0]))
    elif source_e_profile is None:
        delta_s = np.empty(count, dtype=np.float64)
        delta_s[0] = curr_s[0]
        if count > 1:
            delta_s[1:] = curr_s[1:] - curr_s[:-1]
        delta_e = curve.delta_e * (delta_s / total_length)
        delta_e[0] += start_e
        es = np.cumsum(delta_e)
    else:
        ep_params = np.asarray(source_e_profile[0], dtype=np.float64)
        ep_vals = np.asarray(source_e_profile[1], dtype=np.float64)
        if source_e_parameter_mode == "fit_arc_fraction":
            e_query_arr = (
                np.clip(curr_s / float(total_length), 0.0, 1.0)
                if float(total_length) > 1e-12
                else np.zeros(count, dtype=np.float64)
            )
        else:
            e_query_arr = normalized_u_arr
        right_idx = np.searchsorted(ep_params, e_query_arr, side="right")
        left_idx = np.clip(right_idx - 1, 0, len(ep_params) - 1)
        right_idx = np.clip(right_idx, 0, len(ep_params) - 1)
        span_ep = ep_params[right_idx] - ep_params[left_idx]
        small_ep = span_ep <= 1e-12
        loc_ep = np.where(
            small_ep,
            0.0,
            (e_query_arr - ep_params[left_idx])
            / np.where(small_ep, 1.0, span_ep),
        )
        raw_e = ep_vals[left_idx] + (ep_vals[right_idx] - ep_vals[left_idx]) * loc_ep
        raw_e = np.where(e_query_arr <= ep_params[0], ep_vals[0], raw_e)
        raw_e = np.where(e_query_arr >= ep_params[-1], ep_vals[-1], raw_e)
        raw_e[0] = ep_vals[0]
        raw_e[-1] = ep_vals[-1]
        diffs_e = np.diff(raw_e, prepend=start_e)
        if np.any(diffs_e < -1e-9):
            raise ValueError(
                "source E profile produced a negative sampled extrusion increment"
            )
        es = np.maximum.accumulate(np.maximum(raw_e, start_e))
    if profile is not None:
        profile["sample_extrude_s"] += time.perf_counter() - t_extrude0

    return xs, ys, zs, aa, bb, cc, es


def sample_global_curve(
    curve: GlobalCurveCommand,
    dt: float = 0.004,
    target_velocity: float = 10.0,  # mm/s
    t_acc: float = 2.0,
    t_dec: float = 2.0,
    max_angular_speed_deg_s: Optional[float] = None,
    profile: Optional[dict] = None,
    fiber_corner_compensation=None,
    corner_speed_slowdown=None,
) -> List[InterpolatedPoint]:
    """对一条全局 B 样条进行时间参数化并采样（列表版，兼容旧调用）."""
    return list(
        sample_global_curve_iter(
            curve,
            dt=dt,
            target_velocity=target_velocity,
            t_acc=t_acc,
            t_dec=t_dec,
            max_angular_speed_deg_s=max_angular_speed_deg_s,
            profile=profile,
            fiber_corner_compensation=fiber_corner_compensation,
            corner_speed_slowdown=corner_speed_slowdown))


__all__ = [
    "InterpolatedPoint",
    "sample_global_curve",
    "sample_global_curve_columns",
    "sample_global_curve_iter",
]
