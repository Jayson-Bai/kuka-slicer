"""Quaternion helpers for KUKA's A(Z)-B(Y)-C(X) orientation convention."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import numpy as np


Quaternion = Tuple[float, float, float, float]


def kuka_abc_to_quaternion(a_deg: float, b_deg: float, c_deg: float) -> Quaternion:
    """Convert KUKA ABC degrees (Rz(A) @ Ry(B) @ Rx(C)) to a quaternion."""

    a = math.radians(a_deg) * 0.5
    b = math.radians(b_deg) * 0.5
    c = math.radians(c_deg) * 0.5
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    return _normalize((ca * cb * cc + sa * sb * sc,
                       ca * cb * sc - sa * sb * cc,
                       ca * sb * cc + sa * cb * sc,
                       sa * cb * cc - ca * sb * sc))


def quaternion_to_kuka_abc(
    q: Quaternion, near_deg: Optional[Tuple[float, float, float]] = None
) -> Tuple[float, float, float]:
    """Convert a quaternion to KUKA ABC and unwrap A/C near the prior sample."""

    w, x, y, z = _normalize(q)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    b = math.asin(max(-1.0, min(1.0, -r20)))
    a = math.atan2(r10, r00)
    c = math.atan2(r21, r22)
    a_d = math.degrees(a)
    b_d = math.degrees(b)
    c_d = math.degrees(c)
    if near_deg is None:
        return a_d, b_d, c_d
    return (_nearest_equivalent(a_d, near_deg[0]), b_d, _nearest_equivalent(c_d, near_deg[2]))


def quaternion_multiply(lhs: Quaternion, rhs: Quaternion) -> Quaternion:
    w0, x0, y0, z0 = lhs
    w1, x1, y1, z1 = rhs
    return _normalize((
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ))


def quaternion_inverse(q: Quaternion) -> Quaternion:
    w, x, y, z = _normalize(q)
    return w, -x, -y, -z


def quaternion_slerp(q0: Quaternion, q1: Quaternion, t: float) -> Quaternion:
    return quaternion_slerp_normalized(_normalize(q0), _normalize(q1), t)


def quaternion_slerp_normalized(
    q0: Quaternion, q1: Quaternion, t: float
) -> Quaternion:
    """SLERP for inputs already normalized with this module's contract."""

    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    if dot < 0.0:
        w1, x1, y1, z1, dot = -w1, -x1, -y1, -z1, -dot
    if dot > 0.9995:
        return _normalize((w0 + t * (w1 - w0), x0 + t * (x1 - x0), y0 + t * (y1 - y0), z0 + t * (z1 - z0)))
    theta = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta = math.sin(theta)
    s0 = math.sin((1.0 - t) * theta) / sin_theta
    s1 = math.sin(t * theta) / sin_theta
    return _normalize((s0 * w0 + s1 * w1, s0 * x0 + s1 * x1, s0 * y0 + s1 * y1, s0 * z0 + s1 * z1))


def normalize_quaternion(q: Quaternion) -> Quaternion:
    """Normalize once for repeated internal interpolation."""

    return _normalize(q)


def rotation_vector_from_quaternion(q: Quaternion) -> Tuple[float, float, float]:
    """Quaternion logarithm as a radians rotation vector in the shortest branch."""

    w, x, y, z = _normalize(q)
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-12:
        return 0.0, 0.0, 0.0
    angle = 2.0 * math.atan2(sin_half, w)
    factor = angle / sin_half
    return x * factor, y * factor, z * factor


def quaternion_from_rotation_vector(vector: Iterable[float]) -> Quaternion:
    vx, vy, vz = vector
    x = float(vx)
    y = float(vy)
    z = float(vz)
    angle = math.sqrt(x * x + y * y + z * z)
    if angle < 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    half = angle * 0.5
    factor = math.sin(half) / angle
    return math.cos(half), x * factor, y * factor, z * factor


def _normalize(q: Quaternion) -> Quaternion:
    # This function is on the 4 ms orientation sampling hot path. Explicit
    # component access avoids generator allocations while preserving the same
    # component order and normalization contract.
    w, x, y, z = q
    # Keep Python 3.13's improved ``sum`` rounding path exactly: changing it
    # to chained addition can perturb the angular-speed retiming boundary and
    # therefore the number of 4 ms frames. A fixed tuple still removes the
    # hot-path generator allocation without changing numerical results.
    norm = math.sqrt(sum((w * w, x * x, y * y, z * z)))
    if norm < 1e-15:
        raise ValueError("zero-length quaternion is not a valid KUKA orientation")
    return w / norm, x / norm, y / norm, z / norm


def _nearest_equivalent(value: float, near: float) -> float:
    return value + 360.0 * round((near - value) / 360.0)


def _two_sum(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Error-free Knuth TwoSum: ``a + b == s + e`` exactly in IEEE-754."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _sum4_exact(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """Vectorized 4-term compensated sum matching Python 3.13 ``sum`` rounding."""
    s1 = a + b
    v1 = s1 - a
    e1 = (a - (s1 - v1)) + (b - v1)
    s2 = c + d
    v2 = s2 - c
    e2 = (c - (s2 - v2)) + (d - v2)
    s = s1 + s2
    v3 = s - s1
    e3 = (s1 - (s - v3)) + (s2 - v3)
    return s + ((e1 + e2) + e3)


def _mul_quat_1d_exact(
    w0: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    z0: np.ndarray,
    w1: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    z1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous 1-D SIMD normalized quaternion multiply with exact 4-term norm."""
    rw = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
    rx = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
    ry = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
    rz = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1
    norm = np.sqrt(_sum4_exact(rw * rw, rx * rx, ry * ry, rz * rz))
    if np.any(norm < 1e-15):
        raise ValueError("zero-length quaternion is not a valid KUKA orientation")
    return rw / norm, rx / norm, ry / norm, rz / norm


def _exp_rotvec_1d(
    vx: np.ndarray, vy: np.ndarray, vz: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous 1-D SIMD exponential map from rotation vector components."""
    angle = np.sqrt(vx * vx + vy * vy + vz * vz)
    half = 0.5 * angle
    small = angle < 1e-12
    if not small.any():
        factor = np.sin(half) / angle
        return np.cos(half), vx * factor, vy * factor, vz * factor
    safe_angle = np.where(small, 1.0, angle)
    factor = np.where(small, 0.0, np.sin(half) / safe_angle)
    return np.where(small, 1.0, np.cos(half)), vx * factor, vy * factor, vz * factor


def normalize_quaternions_batch(qs: np.ndarray) -> np.ndarray:
    """Vectorized unit normalization for ``(N, 4)`` float64 quaternions."""
    arr = np.asarray(qs, dtype=np.float64)
    w, x, y, z = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    norm = np.sqrt(_sum4_exact(w * w, x * x, y * y, z * z))
    if np.any(norm < 1e-15):
        raise ValueError("zero-length quaternion is not a valid KUKA orientation")
    return arr / norm[:, None]


def kuka_abc_to_quaternion_batch(
    a_deg: np.ndarray,
    b_deg: np.ndarray,
    c_deg: np.ndarray,
) -> np.ndarray:
    """Vectorized KUKA ABC degrees (Rz(A) @ Ry(B) @ Rx(C)) to ``(N, 4)`` quaternions."""
    a = np.deg2rad(np.asarray(a_deg, dtype=np.float64)) * 0.5
    b = np.deg2rad(np.asarray(b_deg, dtype=np.float64)) * 0.5
    c = np.deg2rad(np.asarray(c_deg, dtype=np.float64)) * 0.5
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cc, sc = np.cos(c), np.sin(c)
    out = np.empty((a.shape[0], 4), dtype=np.float64)
    out[:, 0] = ca * cb * cc + sa * sb * sc
    out[:, 1] = ca * cb * sc - sa * sb * cc
    out[:, 2] = ca * sb * cc + sa * cb * sc
    out[:, 3] = sa * cb * cc - ca * sb * sc
    return normalize_quaternions_batch(out)


def quaternion_to_kuka_abc_batch(
    qs: np.ndarray,
    near_deg: Optional[Tuple[float, float, float]] = None,
    *,
    near_a_arr: Optional[np.ndarray] = None,
    near_c_arr: Optional[np.ndarray] = None,
    sequential_unwrap: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized quaternion ``(N, 4)`` -> KUKA ABC degrees with exact 360-deg unwrap."""
    arr = normalize_quaternions_batch(qs)
    n = arr.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    w = arr[:, 0]
    x = arr[:, 1]
    y = arr[:, 2]
    z = arr[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    b_deg = np.rad2deg(np.arcsin(np.clip(-r20, -1.0, 1.0)))
    a_deg = np.rad2deg(np.arctan2(r10, r00))
    c_deg = np.rad2deg(np.arctan2(r21, r22))

    if near_a_arr is not None and near_c_arr is not None:
        a_ref = np.asarray(near_a_arr, dtype=np.float64)
        c_ref = np.asarray(near_c_arr, dtype=np.float64)
        a_deg = a_deg + 360.0 * np.round((a_ref - a_deg) / 360.0)
        c_deg = c_deg + 360.0 * np.round((c_ref - c_deg) / 360.0)
        return a_deg, b_deg, c_deg

    if near_deg is not None and sequential_unwrap:
        a0 = float(a_deg[0]) + 360.0 * round((float(near_deg[0]) - float(a_deg[0])) / 360.0)
        c0 = float(c_deg[0]) + 360.0 * round((float(near_deg[2]) - float(c_deg[0])) / 360.0)
        if n == 1:
            a_deg[0] = a0
            c_deg[0] = c0
            return a_deg, b_deg, c_deg
        da = np.diff(a_deg)
        dc = np.diff(c_deg)
        a_out = np.empty(n, dtype=np.float64)
        c_out = np.empty(n, dtype=np.float64)
        a_out[0] = a0
        c_out[0] = c0
        a_out[1:] = a_deg[1:] + (a0 - float(a_deg[0])) - 360.0 * np.cumsum(np.round(da / 360.0))
        c_out[1:] = c_deg[1:] + (c0 - float(c_deg[0])) - 360.0 * np.cumsum(np.round(dc / 360.0))
        return a_out, b_deg, c_out
    if near_deg is not None:
        a_deg = a_deg + 360.0 * np.round((float(near_deg[0]) - a_deg) / 360.0)
        c_deg = c_deg + 360.0 * np.round((float(near_deg[2]) - c_deg) / 360.0)
    return a_deg, b_deg, c_deg


def quaternion_multiply_batch(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Vectorized normalized quaternion product for ``(N, 4)`` arrays."""
    w0, x0, y0, z0 = lhs[:, 0], lhs[:, 1], lhs[:, 2], lhs[:, 3]
    w1, x1, y1, z1 = rhs[:, 0], rhs[:, 1], rhs[:, 2], rhs[:, 3]
    out = np.empty_like(lhs, dtype=np.float64)
    out[:, 0] = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
    out[:, 1] = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
    out[:, 2] = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
    out[:, 3] = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1
    return normalize_quaternions_batch(out)


def quaternion_from_rotation_vector_batch(vecs: np.ndarray) -> np.ndarray:
    """Vectorized exponential map from ``(N, 3)`` rotation vectors to ``(N, 4)`` quaternions."""
    v = np.asarray(vecs, dtype=np.float64)
    w, x, y, z = _exp_rotvec_1d(v[:, 0], v[:, 1], v[:, 2])
    out = np.empty((v.shape[0], 4), dtype=np.float64)
    out[:, 0] = w
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = z
    return out


def rotation_vector_from_quaternion_batch(qs: np.ndarray) -> np.ndarray:
    """Vectorized shortest-branch logarithm from ``(N, 4)`` quaternions to ``(N, 3)`` vectors."""
    arr = normalize_quaternions_batch(qs)
    flip = arr[:, 0] < 0.0
    if np.any(flip):
        arr = np.where(flip[:, None], -arr, arr)
    w = arr[:, 0]
    x = arr[:, 1]
    y = arr[:, 2]
    z = arr[:, 3]
    sin_half = np.sqrt(x * x + y * y + z * z)
    small = sin_half < 1e-12
    safe_sh = np.where(small, 1.0, sin_half)
    factor = np.where(small, 0.0, (2.0 * np.arctan2(sin_half, w)) / safe_sh)
    out = np.empty((arr.shape[0], 3), dtype=np.float64)
    out[:, 0] = x * factor
    out[:, 1] = y * factor
    out[:, 2] = z * factor
    return out


def quaternion_slerp_normalized_batch(
    q0: np.ndarray,
    q1: np.ndarray,
    t: np.ndarray | float,
) -> np.ndarray:
    """Vectorized SLERP for pre-normalized ``(N, 4)`` quaternion arrays."""
    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim == 0:
        t_col = float(t_arr)
    else:
        t_col = t_arr[:, None]
    dot = (
        q0[:, 0] * q1[:, 0]
        + q0[:, 1] * q1[:, 1]
        + q0[:, 2] * q1[:, 2]
        + q0[:, 3] * q1[:, 3]
    )
    neg = dot < 0.0
    if np.any(neg):
        q1_use = np.where(neg[:, None], -q1, q1)
        dot = np.where(neg, -dot, dot)
    else:
        q1_use = q1
    linear_mask = dot > 0.9995
    if np.all(linear_mask):
        return normalize_quaternions_batch(q0 + t_col * (q1_use - q0))
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    safe_sin = np.where(linear_mask | (np.abs(sin_theta) < 1e-15), 1.0, sin_theta)
    t_1d = t_arr if t_arr.ndim > 0 else np.full(q0.shape[0], float(t_arr), dtype=np.float64)
    s0 = np.where(linear_mask, 1.0 - t_1d, np.sin((1.0 - t_1d) * theta) / safe_sin)
    s1 = np.where(linear_mask, t_1d, np.sin(t_1d * theta) / safe_sin)
    out = s0[:, None] * q0 + s1[:, None] * q1_use
    return normalize_quaternions_batch(out)


def quaternion_angle_deg_batch(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Vectorized shortest angular separation in degrees between ``(N, 4)`` quaternions."""
    dot = np.abs(
        _sum4_exact(
            q0[:, 0] * q1[:, 0],
            q0[:, 1] * q1[:, 1],
            q0[:, 2] * q1[:, 2],
            q0[:, 3] * q1[:, 3],
        )
    )
    return np.rad2deg(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))
