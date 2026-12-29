"""
全局 B 样条拟合规划器 (Global B-Spline Planner):.

- 接收连续的 MoveCommand 序列。
- 使用 BSpline 外部库进行向心参数化与最小二乘拟合。
- 结合了回退点/加密逻辑（提供数据约束）和 B 样条逼近（提供平滑性）。
"""

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .bspline import parameter_selection as ps
from .bspline import bspline_curve as bc

from .types import (
    MoveCommand,
    Position,
    GlobalCurveCommand,
    validate_source_e_profile,
)
from .kuka_orientation import (
    kuka_abc_to_quaternion,
    kuka_abc_to_quaternion_batch,
    quaternion_slerp,
    quaternion_slerp_normalized_batch,
    quaternion_to_kuka_abc,
    quaternion_to_kuka_abc_batch,
)


def compute_angle_deg(v1: tuple, v2: tuple) -> float:
    """返回 v1 与 v2 的夹角（度），向量长度过短时返回 0."""
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_theta = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_theta))


def _distance_xyz(p1: Position, p2: Position) -> float:
    """欧氏距离，仅使用 XYZ 分量."""
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    dz = p2.z - p1.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _interpolate_kuka_abc(p1: Position, p2: Position, ratio: float) -> tuple[float, float, float]:
    if p1.a == p2.a and p1.b == p2.b and p1.c == p2.c:
        return p1.a, p1.b, p1.c
    q = quaternion_slerp(
        kuka_abc_to_quaternion(p1.a, p1.b, p1.c),
        kuka_abc_to_quaternion(p2.a, p2.b, p2.c),
        max(0.0, min(1.0, ratio)),
    )
    return quaternion_to_kuka_abc(q, near_deg=(p1.a, p1.b, p1.c))


def _generate_fitting_points(
    moves: List[MoveCommand],
    angle_threshold_deg: float,
    corner_retreat_ratio: float,
) -> List[Position]:
    """
    基于原始折线顶点生成拟合点序列.

    - 首/尾点保留
    - 对夹角超过阈值的顶点，在两侧按比例回退插入两个点
    - 直线处不额外加点
    """
    if not moves:
        return []

    # 去除首尾重合的重复点（相邻零长度）
    pts: List[Position] = [moves[0].start_pos]
    for m in moves:
        pts.append(m.pos)
    unique_pts: List[Position] = [pts[0]]
    for p in pts[1:]:
        if _distance_xyz(unique_pts[-1], p) < 1e-9:
            continue
        unique_pts.append(p)

    if len(unique_pts) <= 2:
        return unique_pts

    densified: List[Position] = [unique_pts[0]]

    # 限制回退比例，避免跨越整个线段
    retreat_ratio = max(0.0, min(corner_retreat_ratio, 0.49))

    for i in range(1, len(unique_pts) - 1):
        prev_pt = unique_pts[i - 1]
        curr_pt = unique_pts[i]
        next_pt = unique_pts[i + 1]

        v0 = (curr_pt.x - prev_pt.x, curr_pt.y - prev_pt.y, curr_pt.z - prev_pt.z)
        v1 = (next_pt.x - curr_pt.x, next_pt.y - curr_pt.y, next_pt.z - curr_pt.z)

        len0 = math.sqrt(sum(c * c for c in v0))
        len1 = math.sqrt(sum(c * c for c in v1))

        if len0 < 1e-9 or len1 < 1e-9:
            densified.append(curr_pt)
            continue

        # compute_angle_deg 可接受 3 维向量
        ang = compute_angle_deg(v0, v1)

        if ang >= angle_threshold_deg:
            retreat0 = len0 * retreat_ratio
            retreat1 = len1 * retreat_ratio

            u0 = (v0[0] / len0, v0[1] / len0, v0[2] / len0)
            u1 = (v1[0] / len1, v1[1] / len1, v1[2] / len1)

            # 前侧回退点
            before_a, before_b, before_c = _interpolate_kuka_abc(
                prev_pt, curr_pt, 1.0 - retreat_ratio
            )
            densified.append(Position(
                x=curr_pt.x - u0[0] * retreat0,
                y=curr_pt.y - u0[1] * retreat0,
                z=curr_pt.z - u0[2] * retreat0,
                a=before_a,
                b=before_b,
                c=before_c,
            ))

            densified.append(curr_pt)

            # 后侧回退点
            after_a, after_b, after_c = _interpolate_kuka_abc(
                curr_pt, next_pt, retreat_ratio
            )
            densified.append(Position(
                x=curr_pt.x + u1[0] * retreat1,
                y=curr_pt.y + u1[1] * retreat1,
                z=curr_pt.z + u1[2] * retreat1,
                a=after_a,
                b=after_b,
                c=after_c,
            ))
        else:
            densified.append(curr_pt)

    densified.append(unique_pts[-1])
    return densified


@dataclass(frozen=True)
class _FitSample:
    position: Position
    absolute_e: float


def _generate_fitting_samples(
    moves: List[MoveCommand],
    angle_threshold_deg: float,
    corner_retreat_ratio: float,
) -> List[_FitSample]:
    """Generate position/E samples without changing the legacy point path.

    This path is deliberately opt-in.  It mirrors the corner-retreat logic
    while preserving the absolute E paired with each source position.
    """
    if not moves:
        return []

    samples = [_FitSample(moves[0].start_pos, moves[0].e_val - moves[0].delta_e)]
    for move in moves:
        samples.append(_FitSample(move.pos, move.e_val))

    unique_samples = [samples[0]]
    for sample in samples[1:]:
        previous = unique_samples[-1]
        if _distance_xyz(previous.position, sample.position) < 1e-9:
            if abs(previous.absolute_e - sample.absolute_e) > 1e-9:
                raise ValueError("cannot fit non-zero E change across a zero-XYZ source segment")
            continue
        unique_samples.append(sample)

    if len(unique_samples) <= 2:
        return unique_samples

    densified = [unique_samples[0]]
    retreat_ratio = max(0.0, min(corner_retreat_ratio, 0.49))
    for index in range(1, len(unique_samples) - 1):
        previous = unique_samples[index - 1]
        current = unique_samples[index]
        following = unique_samples[index + 1]
        prev_pt = previous.position
        curr_pt = current.position
        next_pt = following.position
        v0 = (curr_pt.x - prev_pt.x, curr_pt.y - prev_pt.y, curr_pt.z - prev_pt.z)
        v1 = (next_pt.x - curr_pt.x, next_pt.y - curr_pt.y, next_pt.z - curr_pt.z)
        len0 = math.sqrt(sum(component * component for component in v0))
        len1 = math.sqrt(sum(component * component for component in v1))
        if len0 < 1e-9 or len1 < 1e-9:
            densified.append(current)
            continue

        if compute_angle_deg(v0, v1) >= angle_threshold_deg:
            u0 = tuple(component / len0 for component in v0)
            u1 = tuple(component / len1 for component in v1)
            before_a, before_b, before_c = _interpolate_kuka_abc(prev_pt, curr_pt, 1.0 - retreat_ratio)
            densified.append(_FitSample(
                Position(
                    curr_pt.x - u0[0] * len0 * retreat_ratio,
                    curr_pt.y - u0[1] * len0 * retreat_ratio,
                    curr_pt.z - u0[2] * len0 * retreat_ratio,
                    before_a,
                    before_b,
                    before_c,
                ),
                previous.absolute_e + (current.absolute_e - previous.absolute_e) * (1.0 - retreat_ratio),
            ))
            densified.append(current)
            after_a, after_b, after_c = _interpolate_kuka_abc(curr_pt, next_pt, retreat_ratio)
            densified.append(_FitSample(
                Position(
                    curr_pt.x + u1[0] * len1 * retreat_ratio,
                    curr_pt.y + u1[1] * len1 * retreat_ratio,
                    curr_pt.z + u1[2] * len1 * retreat_ratio,
                    after_a,
                    after_b,
                    after_c,
                ),
                current.absolute_e + (following.absolute_e - current.absolute_e) * retreat_ratio,
            ))
        else:
            densified.append(current)
    densified.append(unique_samples[-1])
    return densified


def _subdivide_points(points: List[Position]) -> List[Position]:
    """
    对点序列进行一次中点加密.

    在每两个相邻点之间插入它们的中点（线性插值）。
    """
    n_pts = len(points)
    if n_pts < 2:
        return points

    a_arr = np.fromiter((p.a for p in points), dtype=np.float64, count=n_pts)
    b_arr = np.fromiter((p.b for p in points), dtype=np.float64, count=n_pts)
    c_arr = np.fromiter((p.c for p in points), dtype=np.float64, count=n_pts)
    changed = (a_arr[:-1] != a_arr[1:]) | (b_arr[:-1] != b_arr[1:]) | (c_arr[:-1] != c_arr[1:])
    mid_a = a_arr[:-1].copy()
    mid_b = b_arr[:-1].copy()
    mid_c = c_arr[:-1].copy()
    if changed.any():
        idx = np.flatnonzero(changed)
        q0 = kuka_abc_to_quaternion_batch(a_arr[idx], b_arr[idx], c_arr[idx])
        q1 = kuka_abc_to_quaternion_batch(a_arr[idx + 1], b_arr[idx + 1], c_arr[idx + 1])
        qm = quaternion_slerp_normalized_batch(q0, q1, 0.5)
        ma, mb, mc = quaternion_to_kuka_abc_batch(
            qm, near_a_arr=a_arr[idx], near_c_arr=c_arr[idx], sequential_unwrap=False
        )
        mid_a[idx] = ma
        mid_b[idx] = mb
        mid_c[idx] = mc

    ma_list = mid_a.tolist()
    mb_list = mid_b.tolist()
    mc_list = mid_c.tolist()
    new_points: List[Position] = [points[0]] * (2 * n_pts - 1)
    for i in range(n_pts - 1):
        p1 = points[i]
        p2 = points[i + 1]
        new_points[2 * i] = p1
        new_points[2 * i + 1] = Position(
            x=(p1.x + p2.x) * 0.5,
            y=(p1.y + p2.y) * 0.5,
            z=(p1.z + p2.z) * 0.5,
            a=ma_list[i],
            b=mb_list[i],
            c=mc_list[i],
        )
    new_points[-1] = points[-1]
    return new_points


def _subdivide_samples(samples: List[_FitSample]) -> List[_FitSample]:
    n_pts = len(samples)
    if n_pts < 2:
        return samples
    a_arr = np.fromiter((s.position.a for s in samples), dtype=np.float64, count=n_pts)
    b_arr = np.fromiter((s.position.b for s in samples), dtype=np.float64, count=n_pts)
    c_arr = np.fromiter((s.position.c for s in samples), dtype=np.float64, count=n_pts)
    changed = (a_arr[:-1] != a_arr[1:]) | (b_arr[:-1] != b_arr[1:]) | (c_arr[:-1] != c_arr[1:])
    mid_a = a_arr[:-1].copy()
    mid_b = b_arr[:-1].copy()
    mid_c = c_arr[:-1].copy()
    if changed.any():
        idx = np.flatnonzero(changed)
        q0 = kuka_abc_to_quaternion_batch(a_arr[idx], b_arr[idx], c_arr[idx])
        q1 = kuka_abc_to_quaternion_batch(a_arr[idx + 1], b_arr[idx + 1], c_arr[idx + 1])
        qm = quaternion_slerp_normalized_batch(q0, q1, 0.5)
        ma, mb, mc = quaternion_to_kuka_abc_batch(
            qm, near_a_arr=a_arr[idx], near_c_arr=c_arr[idx], sequential_unwrap=False
        )
        mid_a[idx] = ma
        mid_b[idx] = mb
        mid_c[idx] = mc

    ma_list = mid_a.tolist()
    mb_list = mid_b.tolist()
    mc_list = mid_c.tolist()
    densified: List[_FitSample] = [samples[0]] * (2 * n_pts - 1)
    for i in range(n_pts - 1):
        first = samples[i]
        second = samples[i + 1]
        p1 = first.position
        p2 = second.position
        densified[2 * i] = first
        densified[2 * i + 1] = _FitSample(
            Position(
                (p1.x + p2.x) * 0.5,
                (p1.y + p2.y) * 0.5,
                (p1.z + p2.z) * 0.5,
                ma_list[i],
                mb_list[i],
                mc_list[i],
            ),
            (first.absolute_e + second.absolute_e) * 0.5,
        )
    densified[-1] = samples[-1]
    return densified


def _subdivide_long_positions(
    points: List[Position],
    max_chord: float,
) -> List[Position]:
    """Subdivide only segments longer than ``max_chord`` with collinear interpolation."""
    if len(points) < 2 or max_chord <= 0.0:
        return points
    out: List[Position] = [points[0]]
    for first, second in zip(points, points[1:]):
        dist = _distance_xyz(first, second)
        if dist > max_chord:
            n_sub = int(math.ceil(dist / max_chord))
            for step_i in range(1, n_sub):
                t = step_i / n_sub
                a, b, c = _interpolate_kuka_abc(first, second, t)
                out.append(Position(
                    x=first.x + (second.x - first.x) * t,
                    y=first.y + (second.y - first.y) * t,
                    z=first.z + (second.z - first.z) * t,
                    a=a,
                    b=b,
                    c=c,
                ))
        out.append(second)
    return out


def _subdivide_long_samples(
    samples: List[_FitSample],
    max_chord: float,
) -> List[_FitSample]:
    """Subdivide long segments while preserving XYZ, KUKA ABC SLERP, and source E."""
    if len(samples) < 2 or max_chord <= 0.0:
        return samples
    out: List[_FitSample] = [samples[0]]
    for first, second in zip(samples, samples[1:]):
        dist = _distance_xyz(first.position, second.position)
        if dist > max_chord:
            n_sub = int(math.ceil(dist / max_chord))
            for step_i in range(1, n_sub):
                t = step_i / n_sub
                a, b, c = _interpolate_kuka_abc(first.position, second.position, t)
                out.append(_FitSample(
                    Position(
                        x=first.position.x + (second.position.x - first.position.x) * t,
                        y=first.position.y + (second.position.y - first.position.y) * t,
                        z=first.position.z + (second.position.z - first.position.z) * t,
                        a=a,
                        b=b,
                        c=c,
                    ),
                    first.absolute_e + (second.absolute_e - first.absolute_e) * t,
                ))
        out.append(second)
    return out


def _calc_ctrl_count(n_points: int, degree: int) -> int:
    calc_n_ctrl = math.ceil(n_points / 5)
    calc_n_ctrl = max(degree + 1, calc_n_ctrl)
    if calc_n_ctrl >= n_points:
        calc_n_ctrl = n_points - 1
    return calc_n_ctrl


def _uniform_knot_span_stats(
    param,
    n_ctrl: int,
    degree: int,
) -> Tuple[int, int, float]:
    """Return ``(empty_spans, min_span_count, max_du_ratio)`` on uniform knots."""
    num_spans = n_ctrl - degree
    if num_spans <= 1:
        return 0, len(param), 0.0
    p_arr = np.asarray(param, dtype=np.float64)
    step = 1.0 / num_spans
    idx = np.clip(np.floor(p_arr / step).astype(np.int64), 0, num_spans - 1)
    counts = np.bincount(idx, minlength=num_spans)
    max_du_ratio = (
        float(np.max(np.diff(p_arr)) / step) if p_arr.size >= 2 else 0.0
    )
    return int(np.count_nonzero(counts == 0)), int(counts.min()), max_du_ratio


def _find_balanced_max_chord(
    base_points: List[Position],
    *,
    density: int,
    degree: int,
    max_fit_points: int,
    current_empty: int,
    current_min_count: int,
    current_du_ratio: float,
) -> Optional[float]:
    """Find a long-chord cap that eliminates empty uniform-knot spans.

    Uses exact 1-D centripetal arithmetic on segment lengths so searching takes
    <1 ms before materializing any subdivided ``Position``/``_FitSample`` list.
    """
    n_base = len(base_points)
    if n_base < 2 or n_base >= max_fit_points:
        return None
    seg_lens = np.fromiter(
        (_distance_xyz(a, b) for a, b in zip(base_points, base_points[1:])),
        dtype=np.float64,
        count=n_base - 1,
    )
    max_len = float(seg_lens.max())
    total_len = float(seg_lens.sum())
    if max_len <= 1e-9 or total_len <= 1e-9:
        return None

    max_extra = max_fit_points - n_base
    if max_extra <= 0:
        return None

    def _evaluate(max_chord: float) -> Optional[Tuple[int, int, float, int]]:
        n_sub = np.maximum(1, np.ceil(seg_lens / max_chord).astype(np.int64))
        bal_n = 1 + int(n_sub.sum())
        if bal_n > max_fit_points:
            return None
        cand_n = bal_n
        mult = 1
        for _ in range(max(0, int(density))):
            if cand_n * 2 - 1 > max_fit_points:
                break
            cand_n = cand_n * 2 - 1
            mult *= 2
        c_ctrl = _calc_ctrl_count(cand_n, degree)
        if c_ctrl <= degree:
            return None
        counts_per_seg = n_sub * mult
        sub_sqrt = np.sqrt(seg_lens / counts_per_seg)
        total_sqrt = float(np.dot(counts_per_seg, sub_sqrt))
        if total_sqrt <= 1e-12:
            return None
        du_all = np.repeat(sub_sqrt / total_sqrt, counts_per_seg)
        u_vals = np.empty(cand_n, dtype=np.float64)
        u_vals[0] = 0.0
        np.cumsum(du_all, out=u_vals[1:])
        u_vals[-1] = 1.0
        e_cnt, min_c, du_r = _uniform_knot_span_stats(u_vals, c_ctrl, degree)
        return e_cnt, min_c, du_r, bal_n

    best_score = (current_empty, -current_min_count, current_du_ratio)
    best_chord: Optional[float] = None
    chord = max_len * 0.5
    min_feasible = total_len / max_extra
    for _ in range(24):
        eff_chord = max(chord, min_feasible)
        res = _evaluate(eff_chord)
        if res is None:
            n_sub_over = np.maximum(1, np.ceil(seg_lens / eff_chord).astype(np.int64))
            over_extra = max(1, int(n_sub_over.sum()) - (n_base - 1))
            tightened = eff_chord * (over_extra / max_extra) * 1.05
            res = _evaluate(tightened)
            if res is not None:
                e_cnt, min_c, du_r, _ = res
                score = (e_cnt, -min_c, du_r)
                if score < best_score:
                    best_score = score
                    best_chord = tightened
            break

        e_cnt, min_c, du_r, _ = res
        score = (e_cnt, -min_c, du_r)
        if score < best_score:
            best_score = score
            best_chord = eff_chord
        if e_cnt == 0 and min_c >= 3 and du_r <= 0.5:
            break
        if eff_chord <= min_feasible * 1.01:
            break
        chord *= 0.5

    return best_chord


def _build_kuka_orientation_samples(
    points: List[Position], param
) -> Optional[Tuple[List[float], List[Tuple[float, float, float, float]]]]:
    """Keep attitude samples on the same B-spline parameter axis as XYZ.

    A global least-squares B-spline in quaternion-log space can overshoot
    between closely spaced surface-normal samples.  Local quaternion SLERP
    preserves the supplied normal field while sharing position's parameter u
    and downstream seventh-order time law.
    """
    n_pts = len(points)
    if n_pts == 0:
        return None
    a_arr = np.fromiter((p.a for p in points), dtype=np.float64, count=n_pts)
    b_arr = np.fromiter((p.b for p in points), dtype=np.float64, count=n_pts)
    c_arr = np.fromiter((p.c for p in points), dtype=np.float64, count=n_pts)
    q_arr = kuka_abc_to_quaternion_batch(a_arr, b_arr, c_arr)
    if n_pts > 1:
        dots_adj = (
            q_arr[:-1, 0] * q_arr[1:, 0]
            + q_arr[:-1, 1] * q_arr[1:, 1]
            + q_arr[:-1, 2] * q_arr[1:, 2]
            + q_arr[:-1, 3] * q_arr[1:, 3]
        )
        flips = np.cumsum(dots_adj < 0.0) & 1
        if flips.any():
            q_arr = q_arr.copy()
            q_arr[1:][flips != 0] *= -1.0
        dots_0 = np.abs(
            q_arr[0, 0] * q_arr[1:, 0]
            + q_arr[0, 1] * q_arr[1:, 1]
            + q_arr[0, 2] * q_arr[1:, 2]
            + q_arr[0, 3] * q_arr[1:, 3]
        )
        if bool(np.all(dots_0 > 1.0 - 1e-10)):
            return None
    quaternions = [tuple(row) for row in q_arr.tolist()]
    return [float(value) for value in param], quaternions




def _extract_source_samples_and_skeleton(
    moves: List[MoveCommand],
) -> Tuple[List[_FitSample], List[int]]:
    """Extract deduplicated source (position, E) samples and explicit geometry skeleton indices.

    Each move's endpoint belongs to the original geometry skeleton unless
    ``move.end_is_e_breakpoint_only`` is explicitly ``True``.  The first and
    last vertices are always forced into the skeleton.
    """
    if not moves:
        return [], []

    raw_items: List[Tuple[Position, float, bool]] = [
        (moves[0].start_pos, float(moves[0].e_val - moves[0].delta_e), True)
    ]
    for move in moves:
        is_geom = not bool(getattr(move, "end_is_e_breakpoint_only", False))
        raw_items.append((move.pos, float(move.e_val), is_geom))
    raw_items[-1] = (raw_items[-1][0], raw_items[-1][1], True)

    unique_samples: List[_FitSample] = [_FitSample(raw_items[0][0], raw_items[0][1])]
    unique_is_geom: List[bool] = [True]
    for pos, abs_e, is_geom in raw_items[1:]:
        previous = unique_samples[-1]
        if _distance_xyz(previous.position, pos) < 1e-9:
            if abs(previous.absolute_e - abs_e) > 1e-9:
                raise ValueError("cannot fit non-zero E change across a zero-XYZ source segment")
            if is_geom:
                unique_is_geom[-1] = True
            continue
        unique_samples.append(_FitSample(pos, abs_e))
        unique_is_geom.append(is_geom)
    unique_is_geom[-1] = True

    geom_indices = [idx for idx, flag in enumerate(unique_is_geom) if flag]
    return unique_samples, geom_indices


def _generate_fitting_points_from_positions(
    positions: List[Position],
    angle_threshold_deg: float,
    corner_retreat_ratio: float,
) -> Tuple[List[Position], List[int]]:
    """Apply corner retreat on deduplicated skeleton positions and track each skeleton index."""
    if len(positions) <= 2:
        return list(positions), list(range(len(positions)))

    densified: List[Position] = [positions[0]]
    tracked: List[int] = [0]
    retreat_ratio = max(0.0, min(corner_retreat_ratio, 0.49))

    for i in range(1, len(positions) - 1):
        prev_pt = positions[i - 1]
        curr_pt = positions[i]
        next_pt = positions[i + 1]

        v0 = (curr_pt.x - prev_pt.x, curr_pt.y - prev_pt.y, curr_pt.z - prev_pt.z)
        v1 = (next_pt.x - curr_pt.x, next_pt.y - curr_pt.y, next_pt.z - curr_pt.z)
        len0 = math.sqrt(sum(c * c for c in v0))
        len1 = math.sqrt(sum(c * c for c in v1))

        if len0 < 1e-9 or len1 < 1e-9:
            tracked.append(len(densified))
            densified.append(curr_pt)
            continue

        if compute_angle_deg(v0, v1) >= angle_threshold_deg:
            retreat0 = len0 * retreat_ratio
            retreat1 = len1 * retreat_ratio
            u0 = (v0[0] / len0, v0[1] / len0, v0[2] / len0)
            u1 = (v1[0] / len1, v1[1] / len1, v1[2] / len1)

            before_a, before_b, before_c = _interpolate_kuka_abc(
                prev_pt, curr_pt, 1.0 - retreat_ratio
            )
            densified.append(Position(
                x=curr_pt.x - u0[0] * retreat0,
                y=curr_pt.y - u0[1] * retreat0,
                z=curr_pt.z - u0[2] * retreat0,
                a=before_a,
                b=before_b,
                c=before_c,
            ))

            tracked.append(len(densified))
            densified.append(curr_pt)

            after_a, after_b, after_c = _interpolate_kuka_abc(
                curr_pt, next_pt, retreat_ratio
            )
            densified.append(Position(
                x=curr_pt.x + u1[0] * retreat1,
                y=curr_pt.y + u1[1] * retreat1,
                z=curr_pt.z + u1[2] * retreat1,
                a=after_a,
                b=after_b,
                c=after_c,
            ))
        else:
            tracked.append(len(densified))
            densified.append(curr_pt)

    tracked.append(len(densified))
    densified.append(positions[-1])
    return densified, tracked


def _subdivide_long_positions_with_map(
    points: List[Position],
    max_chord: float,
    tracked_indices: List[int],
) -> Tuple[List[Position], List[int]]:
    """Subdivide segments longer than ``max_chord`` while remapping tracked vertex indices."""
    if len(points) < 2 or max_chord <= 0.0:
        return list(points), list(tracked_indices)
    out: List[Position] = [points[0]]
    old_to_new: List[int] = [0] * len(points)
    old_to_new[0] = 0
    for seg_i in range(len(points) - 1):
        first = points[seg_i]
        second = points[seg_i + 1]
        dist = _distance_xyz(first, second)
        if dist > max_chord:
            n_sub = int(math.ceil(dist / max_chord))
            for step_i in range(1, n_sub):
                t = step_i / n_sub
                a, b, c = _interpolate_kuka_abc(first, second, t)
                out.append(Position(
                    x=first.x + (second.x - first.x) * t,
                    y=first.y + (second.y - first.y) * t,
                    z=first.z + (second.z - first.z) * t,
                    a=a,
                    b=b,
                    c=c,
                ))
        old_to_new[seg_i + 1] = len(out)
        out.append(second)
    return out, [old_to_new[idx] for idx in tracked_indices]


def _eval_bspline_xyz_batch(
    ctrl_xyz: np.ndarray,
    knots: np.ndarray,
    degree: int,
    u_vals: np.ndarray,
) -> np.ndarray:
    """Vectorized Cox-de Boor evaluation of a clamped B-spline curve."""
    n_ctrl = int(ctrl_xyz.shape[0])
    u = np.clip(
        np.asarray(u_vals, dtype=np.float64),
        float(knots[degree]),
        float(knots[n_ctrl]),
    )
    m = int(u.shape[0])
    span = np.searchsorted(knots[degree:n_ctrl], u, side="right") + degree - 1
    span = np.clip(span, degree, n_ctrl - 1)
    at_end = np.abs(u - knots[n_ctrl]) <= 1e-12
    span = np.where(at_end, n_ctrl - 1, span)

    if degree == 3:
        b0 = np.ones(m, dtype=np.float64)
        l1 = u - knots[span]
        r1 = knots[span + 1] - u
        d1 = r1 + l1
        t1 = np.where(np.abs(d1) > 1e-15, b0 / np.where(np.abs(d1) > 1e-15, d1, 1.0), 0.0)
        b0 = r1 * t1
        b1 = l1 * t1

        l2 = u - knots[span - 1]
        r2 = knots[span + 2] - u
        d20 = r1 + l2
        t20 = np.where(np.abs(d20) > 1e-15, b0 / np.where(np.abs(d20) > 1e-15, d20, 1.0), 0.0)
        b0 = r1 * t20
        s2 = l2 * t20
        d21 = r2 + l1
        t21 = np.where(np.abs(d21) > 1e-15, b1 / np.where(np.abs(d21) > 1e-15, d21, 1.0), 0.0)
        b1 = s2 + r2 * t21
        b2 = l1 * t21

        l3 = u - knots[span - 2]
        r3 = knots[span + 3] - u
        d30 = r1 + l3
        t30 = np.where(np.abs(d30) > 1e-15, b0 / np.where(np.abs(d30) > 1e-15, d30, 1.0), 0.0)
        b0 = r1 * t30
        s3 = l3 * t30
        d31 = r2 + l2
        t31 = np.where(np.abs(d31) > 1e-15, b1 / np.where(np.abs(d31) > 1e-15, d31, 1.0), 0.0)
        b1 = s3 + r2 * t31
        s3 = l2 * t31
        d32 = r3 + l1
        t32 = np.where(np.abs(d32) > 1e-15, b2 / np.where(np.abs(d32) > 1e-15, d32, 1.0), 0.0)
        b2 = s3 + r3 * t32
        b3 = l1 * t32

        i0 = span - 3
        i1 = span - 2
        i2 = span - 1
        cx = ctrl_xyz[:, 0]
        cy = ctrl_xyz[:, 1]
        cz = ctrl_xyz[:, 2]
        out = np.empty((m, 3), dtype=np.float64)
        out[:, 0] = b0 * cx[i0] + b1 * cx[i1] + b2 * cx[i2] + b3 * cx[span]
        out[:, 1] = b0 * cy[i0] + b1 * cy[i1] + b2 * cy[i2] + b3 * cy[span]
        out[:, 2] = b0 * cz[i0] + b1 * cz[i1] + b2 * cz[i2] + b3 * cz[span]
        return out

    basis = np.zeros((m, degree + 1), dtype=np.float64)
    basis[:, 0] = 1.0
    left = np.zeros((m, degree + 1), dtype=np.float64)
    right = np.zeros((m, degree + 1), dtype=np.float64)

    for j in range(1, degree + 1):
        left[:, j] = u - knots[span + 1 - j]
        right[:, j] = knots[span + j] - u
        saved = np.zeros(m, dtype=np.float64)
        for r in range(j):
            denom = right[:, r + 1] + left[:, j - r]
            safe = np.abs(denom) > 1e-15
            temp = np.where(safe, basis[:, r] / np.where(safe, denom, 1.0), 0.0)
            basis[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        basis[:, j] = saved

    ctrl_idx = span[:, None] - degree + np.arange(degree + 1, dtype=np.int64)[None, :]
    return np.einsum("ij,ijk->ik", basis, ctrl_xyz[ctrl_idx])


def _project_point_onto_polyline_window_precomp(
    px: float,
    py: float,
    pz: float,
    fit_x: np.ndarray,
    fit_y: np.ndarray,
    fit_z: np.ndarray,
    ab_x: np.ndarray,
    ab_y: np.ndarray,
    ab_z: np.ndarray,
    inv_ab2: np.ndarray,
    fit_s: np.ndarray,
    fit_ds: np.ndarray,
    idx_lo: int,
    idx_hi: int,
    *,
    fit_x_l: list[float] | None = None,
    fit_y_l: list[float] | None = None,
    fit_z_l: list[float] | None = None,
    ab_x_l: list[float] | None = None,
    ab_y_l: list[float] | None = None,
    ab_z_l: list[float] | None = None,
    inv_ab2_l: list[float] | None = None,
    fit_s_l: list[float] | None = None,
    fit_ds_l: list[float] | None = None,
) -> float:
    """Fast continuous projection onto precomputed polyline segments ``[idx_lo, idx_hi]``."""
    span = idx_hi - idx_lo
    if span <= 0:
        return float(fit_s_l[idx_lo] if fit_s_l is not None else fit_s[idx_lo])
    if span <= 24 and fit_x_l is not None:
        best_d2 = float("inf")
        best_seg = idx_lo
        best_t = 0.0
        for idx in range(idx_lo, idx_hi):
            apx = px - fit_x_l[idx]
            apy = py - fit_y_l[idx]
            apz = pz - fit_z_l[idx]
            bx = ab_x_l[idx]
            by = ab_y_l[idx]
            bz = ab_z_l[idx]
            t_val = (apx * bx + apy * by + apz * bz) * inv_ab2_l[idx]
            if t_val < 0.0:
                t_val = 0.0
            elif t_val > 1.0:
                t_val = 1.0
            dx = t_val * bx - apx
            dy = t_val * by - apy
            dz = t_val * bz - apz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < best_d2:
                best_d2 = d2
                best_seg = idx
                best_t = t_val
        return fit_s_l[best_seg] + best_t * fit_ds_l[best_seg]
    ax = fit_x[idx_lo:idx_hi]
    ay = fit_y[idx_lo:idx_hi]
    az = fit_z[idx_lo:idx_hi]
    bx = ab_x[idx_lo:idx_hi]
    by = ab_y[idx_lo:idx_hi]
    bz = ab_z[idx_lo:idx_hi]
    apx = px - ax
    apy = py - ay
    apz = pz - az
    t = (apx * bx + apy * by + apz * bz) * inv_ab2[idx_lo:idx_hi]
    np.clip(t, 0.0, 1.0, out=t)
    dx = t * bx - apx
    dy = t * by - apy
    dz = t * bz - apz
    d2 = dx * dx + dy * dy + dz * dz
    best = int(np.argmin(d2))
    seg_idx = idx_lo + best
    return float(fit_s[seg_idx] + float(t[best]) * fit_ds[seg_idx])


def _project_point_onto_polyline_window(
    point_xyz: np.ndarray,
    fit_xyz: np.ndarray,
    fit_s: np.ndarray,
    idx_lo: int,
    idx_hi: int,
) -> float:
    """Project a 3D point continuously onto fitted polyline segments ``[idx_lo, idx_hi]``."""
    if idx_hi <= idx_lo:
        return float(fit_s[idx_lo])
    a = fit_xyz[idx_lo:idx_hi]
    b = fit_xyz[idx_lo + 1 : idx_hi + 1]
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    ap = point_xyz[None, :] - a
    safe = ab2 > 1e-18
    t = np.where(safe, np.sum(ap * ab, axis=1) / np.where(safe, ab2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d2 = np.sum((proj - point_xyz[None, :]) ** 2, axis=1)
    best = int(np.argmin(d2))
    seg_idx = idx_lo + best
    return float(fit_s[seg_idx] + float(t[best]) * (fit_s[seg_idx + 1] - fit_s[seg_idx]))


@dataclass(frozen=True)
class _ExplicitSkeletonProjectionResult:
    profile: Optional[Tuple[List[float], List[float]]]
    max_anchor_dev_mm: float
    max_mid_chord_dev_mm: float
    max_edge_len_rel_diff: float
    arc_len_rel_diff: float
    worst_edge_index: int
    collapsed_redundant_points: int


def _point_to_segment_distances_3d(
    pts: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
) -> np.ndarray:
    """Vectorized 3D Euclidean distance from each point ``pts[i]`` to segment ``[seg_a[i], seg_b[i]]``."""
    ab = seg_b - seg_a
    ab2 = np.sum(ab * ab, axis=1)
    ap = pts - seg_a
    safe = ab2 > 1e-18
    t = np.where(safe, np.sum(ap * ab, axis=1) / np.where(safe, ab2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = seg_a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def _collapse_collinear_constant_rate_interior_points(
    src_xyz: np.ndarray,
    abs_e: np.ndarray,
    idx0: int,
    idx1: int,
    *,
    collinear_tol_mm: float = 1e-3,
    rate_rel_tol: float = 1e-4,
    rate_abs_tol: float = 1e-6,
) -> Tuple[List[int], int]:
    """Collapse redundant 3D-collinear constant-dE/ds interior breakpoints inside one skeleton edge.

    Real process breakpoints (zero-E transitions, extrusion-rate steps/ramps,
    or surface-reprojected micro-arches deviating > ``collinear_tol_mm`` from
    the chord) are strictly preserved.
    """
    if idx1 <= idx0 + 1:
        return [idx0, idx1], 0

    seg_vecs = src_xyz[idx0 + 1 : idx1 + 1] - src_xyz[idx0:idx1]
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    seg_des = abs_e[idx0 + 1 : idx1 + 1] - abs_e[idx0:idx1]
    seg_is_zero = np.abs(seg_des) <= 1e-12
    seg_rates = np.where(
        seg_lens > 1e-12,
        seg_des / np.where(seg_lens > 1e-12, seg_lens, 1.0),
        0.0,
    )

    kept: List[int] = [idx0]
    run_start = idx0
    run_end = idx0 + 1
    while run_end < idx1:
        first_seg = run_start - idx0
        cand_seg = run_end - idx0  # segment (run_end -> run_end + 1)
        prev_seg = cand_seg - 1
        cand_end = run_end + 1

        can_merge = True
        if bool(seg_is_zero[cand_seg]) != bool(seg_is_zero[first_seg]):
            can_merge = False
        elif not bool(seg_is_zero[first_seg]):
            r0 = float(seg_rates[first_seg])
            rp = float(seg_rates[prev_seg])
            rc = float(seg_rates[cand_seg])
            tol0 = max(rate_abs_tol, rate_rel_tol * max(abs(r0), abs(rc)))
            tolp = max(rate_abs_tol, rate_rel_tol * max(abs(rp), abs(rc)))
            if abs(rc - r0) > tol0 or abs(rc - rp) > tolp:
                can_merge = False

        if can_merge:
            p_start = src_xyz[run_start]
            p_end = src_xyz[cand_end]
            chord = p_end - p_start
            chord_len2 = float(np.dot(chord, chord))
            if chord_len2 <= 1e-18:
                can_merge = False
            else:
                step_vec = src_xyz[cand_end] - src_xyz[run_end]
                if float(np.dot(step_vec, chord)) <= 0.0:
                    can_merge = False
                else:
                    interior = src_xyz[run_start + 1 : cand_end]
                    rel = interior - p_start[None, :]
                    proj_t = (rel @ chord) / chord_len2
                    if np.any(proj_t < -1e-6) or np.any(proj_t > 1.0 + 1e-6):
                        can_merge = False
                    else:
                        proj_pts = (
                            p_start[None, :]
                            + np.clip(proj_t, 0.0, 1.0)[:, None] * chord[None, :]
                        )
                        max_dev = float(np.max(np.linalg.norm(interior - proj_pts, axis=1)))
                        if max_dev > collinear_tol_mm:
                            can_merge = False

        if can_merge:
            run_end = cand_end
        else:
            kept.append(run_end)
            run_start = run_end
            run_end = run_start + 1

    if kept[-1] != idx1:
        kept.append(idx1)
    collapsed = (idx1 - idx0 + 1) - len(kept)
    return kept, max(0, collapsed)


def _project_source_e_breakpoints_by_edge(
    unique_samples: List[_FitSample],
    geom_indices: List[int],
    ctrl_xyz: np.ndarray,
    knots_arr: np.ndarray,
    degree: int,
    geom_u_params: List[float],
    *,
    start_e: float,
    final_e: float,
) -> _ExplicitSkeletonProjectionResult:
    """Map real source E breakpoints onto the fitted B-spline physical arc-length axis [0, 1].

    Each original geometry edge locks its search window to the corresponding
    monotonic sub-span on the fitted curve, collapses redundant 3D-collinear
    constant-dE/ds interior points for representation invariance, preserves
    zero-E boundaries and real extrusion steps/pulses, and evaluates four
    geometry/E fidelity guards:
    - ``max_anchor_dev_mm``: worst skeleton-vertex deviation;
    - ``max_mid_chord_dev_mm``: worst curve-interior distance to its skeleton edge;
    - ``max_edge_len_rel_diff``: worst per-edge / per-process-interval length change;
    - ``arc_len_rel_diff``: global fitted vs source arc-length change.
    """
    n_ctrl = int(ctrl_xyz.shape[0])
    n_base_samples = min(60000, max(1600, n_ctrl * 24))
    u_base = np.linspace(0.0, 1.0, n_base_samples, dtype=np.float64)
    u_anchors = np.clip(np.asarray(geom_u_params, dtype=np.float64), 0.0, 1.0)
    u_grid = np.unique(np.concatenate((u_base, u_anchors)))
    fit_xyz = _eval_bspline_xyz_batch(ctrl_xyz, knots_arr, degree, u_grid)
    seg_ds = np.linalg.norm(np.diff(fit_xyz, axis=0), axis=1)
    fit_s = np.empty(u_grid.shape[0], dtype=np.float64)
    fit_s[0] = 0.0
    fit_s[1:] = np.cumsum(seg_ds)
    total_fit_len = float(fit_s[-1])
    if not math.isfinite(total_fit_len) or total_fit_len <= 1e-9:
        return _ExplicitSkeletonProjectionResult(
            profile=None,
            max_anchor_dev_mm=float("inf"),
            max_mid_chord_dev_mm=float("inf"),
            max_edge_len_rel_diff=float("inf"),
            arc_len_rel_diff=float("inf"),
            worst_edge_index=-1,
            collapsed_redundant_points=0,
        )

    src_xyz = np.array(
        [[s.position.x, s.position.y, s.position.z] for s in unique_samples],
        dtype=np.float64,
    )
    src_abs_e = np.array([float(s.absolute_e) for s in unique_samples], dtype=np.float64)
    src_seg_ds = np.linalg.norm(np.diff(src_xyz, axis=0), axis=1)
    src_cum_s = np.empty(src_xyz.shape[0], dtype=np.float64)
    src_cum_s[0] = 0.0
    src_cum_s[1:] = np.cumsum(src_seg_ds)
    total_src_len = float(src_cum_s[-1])
    arc_len_rel_diff = abs(total_fit_len - total_src_len) / max(total_src_len, 1e-9)

    geom_xyz = src_xyz[geom_indices]
    anchor_grid_idx = np.clip(
        np.searchsorted(u_grid, u_anchors, side="left"),
        0,
        u_grid.shape[0] - 1,
    )
    anchor_devs = np.linalg.norm(fit_xyz[anchor_grid_idx] - geom_xyz, axis=1)
    max_anchor_dev = float(np.max(anchor_devs)) if anchor_devs.size > 0 else 0.0

    # Monotonic continuous spatial anchors for each geometry skeleton vertex.
    fit_x = np.ascontiguousarray(fit_xyz[:, 0])
    fit_y = np.ascontiguousarray(fit_xyz[:, 1])
    fit_z = np.ascontiguousarray(fit_xyz[:, 2])
    ab_x = np.diff(fit_x)
    ab_y = np.diff(fit_y)
    ab_z = np.diff(fit_z)
    ab2 = ab_x * ab_x + ab_y * ab_y + ab_z * ab_z
    safe_ab2 = ab2 > 1e-18
    inv_ab2 = np.where(safe_ab2, 1.0 / np.where(safe_ab2, ab2, 1.0), 0.0)
    fit_ds = np.diff(fit_s)
    fit_x_l = fit_x.tolist()
    fit_y_l = fit_y.tolist()
    fit_z_l = fit_z.tolist()
    ab_x_l = ab_x.tolist()
    ab_y_l = ab_y.tolist()
    ab_z_l = ab_z.tolist()
    inv_ab2_l = inv_ab2.tolist()
    fit_s_l = fit_s.tolist()
    fit_ds_l = fit_ds.tolist()
    precomp_lists = {
        "fit_x_l": fit_x_l, "fit_y_l": fit_y_l, "fit_z_l": fit_z_l,
        "ab_x_l": ab_x_l, "ab_y_l": ab_y_l, "ab_z_l": ab_z_l,
        "inv_ab2_l": inv_ab2_l, "fit_s_l": fit_s_l, "fit_ds_l": fit_ds_l,
    }

    n_geom = len(geom_indices)
    s_anchors = np.empty(n_geom, dtype=np.float64)
    s_anchors[0] = 0.0
    s_anchors[-1] = total_fit_len
    n_grid_last = u_grid.shape[0] - 1
    for g in range(1, n_geom - 1):
        a_prev = int(anchor_grid_idx[g - 1])
        a_curr = int(anchor_grid_idx[g])
        a_next = int(anchor_grid_idx[g + 1])
        win_lo = max(0, (a_prev + a_curr) // 2)
        win_hi = min(n_grid_last, (a_curr + a_next + 1) // 2)
        if win_hi <= win_lo:
            win_lo = max(0, a_curr - 1)
            win_hi = min(n_grid_last, a_curr + 1)
        gp = geom_xyz[g]
        s_val = _project_point_onto_polyline_window_precomp(
            float(gp[0]), float(gp[1]), float(gp[2]),
            fit_x, fit_y, fit_z, ab_x, ab_y, ab_z, inv_ab2, fit_s, fit_ds,
            win_lo, win_hi, **precomp_lists,
        )
        s_anchors[g] = min(total_fit_len, max(float(s_anchors[g - 1]), s_val))

    # Mid-edge chord deviation guard across the full sampled B-spline curve.
    edge_of_grid = np.clip(
        np.searchsorted(s_anchors[1:], fit_s, side="right"),
        0,
        max(0, n_geom - 2),
    )
    mid_chord_devs = _point_to_segment_distances_3d(
        fit_xyz,
        geom_xyz[edge_of_grid],
        geom_xyz[edge_of_grid + 1],
    )
    max_mid_chord_dev = float(np.max(mid_chord_devs)) if mid_chord_devs.size > 0 else 0.0

    # Project retained real process E breakpoints strictly inside their parent geometry edge window.
    raw_params: List[float] = [0.0]
    raw_values: List[float] = [float(start_e)]
    prev_s = 0.0
    max_edge_len_rel_diff = 0.0
    worst_edge_index = -1
    total_collapsed = 0

    for g in range(n_geom - 1):
        idx0 = geom_indices[g]
        idx1 = geom_indices[g + 1]
        s_lo = float(s_anchors[g])
        s_hi = float(s_anchors[g + 1])
        src_edge_len = float(src_cum_s[idx1] - src_cum_s[idx0])
        fit_edge_len = max(0.0, s_hi - s_lo)
        if src_edge_len > 1e-9:
            edge_rel = abs(fit_edge_len - src_edge_len) / max(src_edge_len, 0.25)
            if edge_rel > max_edge_len_rel_diff:
                max_edge_len_rel_diff = edge_rel
                worst_edge_index = g

        kept_indices, n_collapsed = _collapse_collinear_constant_rate_interior_points(
            src_xyz, src_abs_e, idx0, idx1
        )
        total_collapsed += n_collapsed

        grid_lo = max(0, int(np.searchsorted(fit_s, s_lo, side="right")) - 1)
        grid_hi = min(n_grid_last, int(np.searchsorted(fit_s, s_hi, side="left")))
        if grid_hi <= grid_lo:
            grid_hi = min(n_grid_last, grid_lo + 1)
            if grid_hi <= grid_lo and grid_lo > 0:
                grid_lo -= 1

        prev_k = idx0
        prev_interval_s = max(prev_s, s_lo)
        for k in kept_indices[1:-1]:
            kp = src_xyz[k]
            s_proj = _project_point_onto_polyline_window_precomp(
                float(kp[0]), float(kp[1]), float(kp[2]),
                fit_x, fit_y, fit_z, ab_x, ab_y, ab_z, inv_ab2, fit_s, fit_ds,
                grid_lo, grid_hi, **precomp_lists,
            )
            s_proj = min(s_hi, max(prev_s, s_proj))
            src_int_len = float(src_cum_s[k] - src_cum_s[prev_k])
            fit_int_len = max(0.0, s_proj - prev_interval_s)
            int_de = float(src_abs_e[k] - src_abs_e[prev_k])
            if src_int_len > 1e-9 and int_de > 1e-9:
                int_rel = abs(fit_int_len - src_int_len) / max(src_int_len, 0.25)
                if fit_int_len <= 1e-9 and src_int_len > 0.05:
                    int_rel = float("inf")
                if int_rel > max_edge_len_rel_diff:
                    max_edge_len_rel_diff = int_rel
                    worst_edge_index = g
            raw_params.append(s_proj / total_fit_len)
            raw_values.append(float(src_abs_e[k]))
            prev_s = s_proj
            prev_interval_s = s_proj
            prev_k = k

        end_s = max(prev_s, s_hi)
        if prev_k != idx0:
            src_tail_len = float(src_cum_s[idx1] - src_cum_s[prev_k])
            fit_tail_len = max(0.0, end_s - prev_interval_s)
            tail_de = float(src_abs_e[idx1] - src_abs_e[prev_k])
            if src_tail_len > 1e-9 and tail_de > 1e-9:
                tail_rel = abs(fit_tail_len - src_tail_len) / max(src_tail_len, 0.25)
                if fit_tail_len <= 1e-9 and src_tail_len > 0.05:
                    tail_rel = float("inf")
                if tail_rel > max_edge_len_rel_diff:
                    max_edge_len_rel_diff = tail_rel
                    worst_edge_index = g

        raw_params.append(1.0 if g == n_geom - 2 else (end_s / total_fit_len))
        raw_values.append(
            float(final_e if g == n_geom - 2 else src_abs_e[idx1])
        )
        prev_s = end_s

    # Clean into strictly increasing parameter axis [0.0, ..., 1.0] without losing E steps.
    clean_p: List[float] = [0.0]
    clean_v: List[float] = [float(start_e)]
    for p_raw, v_raw in zip(raw_params[1:-1], raw_values[1:-1]):
        p = min(1.0 - 1e-12, max(0.0, float(p_raw)))
        v = max(clean_v[-1], min(float(final_e), float(v_raw)))
        if p > clean_p[-1] + 1e-12:
            clean_p.append(p)
            clean_v.append(v)
        elif v > clean_v[-1] + 1e-12:
            p_nudged = clean_p[-1] + 1e-9
            if p_nudged < 1.0 - 1e-12:
                clean_p.append(p_nudged)
                clean_v.append(v)
    while len(clean_p) > 1 and clean_p[-1] >= 1.0 - 1e-12:
        clean_p.pop()
        clean_v.pop()
    clean_p.append(1.0)
    clean_v.append(float(final_e))

    validated = validate_source_e_profile(
        clean_p,
        clean_v,
        start_e=float(start_e),
        end_e=float(final_e),
    )
    return _ExplicitSkeletonProjectionResult(
        profile=validated,
        max_anchor_dev_mm=max_anchor_dev,
        max_mid_chord_dev_mm=max_mid_chord_dev,
        max_edge_len_rel_diff=max_edge_len_rel_diff,
        arc_len_rel_diff=arc_len_rel_diff,
        worst_edge_index=worst_edge_index,
        collapsed_redundant_points=total_collapsed,
    )


class GlobalSplinePlanner:
    def __init__(self):
        self.last_fit_profile = self._new_fit_profile()

    @staticmethod
    def _new_fit_profile():
        return {
            "fit_gen_points_s": 0.0,
            "fit_density_s": 0.0,
            "fit_prepare_data_s": 0.0,
            "fit_param_s": 0.0,
            "fit_knot_s": 0.0,
            "fit_lsq_s": 0.0,
            "fit_post_ctrl_s": 0.0,
            "fit_lsq_basis_build_s": 0.0,
            "fit_lsq_qk_build_s": 0.0,
            "fit_lsq_normal_mat_s": 0.0,
            "fit_lsq_solve_s": 0.0,
            "fit_lsq_total_s": 0.0,
            "fit_orientation_s": 0.0,
            "explicit_skeleton_mode": False,
            "explicit_skeleton_retries": 0,
            "explicit_skeleton_fallback_reason": "",
            "explicit_skeleton_max_anchor_dev_mm": 0.0,
            "explicit_skeleton_max_mid_chord_dev_mm": 0.0,
            "explicit_skeleton_max_edge_len_rel_diff": 0.0,
            "explicit_skeleton_arc_len_rel_diff": 0.0,
            "explicit_skeleton_worst_edge_index": -1,
            "explicit_skeleton_collapsed_redundant_points": 0,
        }

    def fit_global_curve(
        self,
        moves: List[MoveCommand],
        corner_angle_deg: float = 10.0,     # 添加控制点的夹角阈值
        corner_retreat_ratio: float = 0.2,  # 角点处添加的控制点位置回退比例
        density: int = 0,  # 数据点加密密度
        degree: int = 3,  # B 样条阶次
        max_fit_points: int = 20000,  # 单段拟合点数上限，防止密度放大拖垮内存/CPU
        preserve_source_e: bool = False,
        explicit_geometry_skeleton: bool = False,
    ) -> Optional[GlobalCurveCommand]:
        """
        - 对给定的同类型 MoveCommand 序列进行处理.

        - 生成拟合数据点（包含回退点和加密点）。
        - 使用 BSpline 库进行 Centripetal 参数化和 Averaging Knots 生成。
        - 执行最小二乘逼近。
        - 当 ``preserve_source_e=True`` 且显式启用骨架契约
          （``explicit_geometry_skeleton=True``、``MoveCommand.has_explicit_geometry_skeleton``
          或存在 ``MoveCommand.end_is_e_breakpoint_only`` 点）时，无论路径是否
          额外插入 E 断点，均仅使用原始几何骨架拟合 B 样条，在边内等价化三维共线
          等斜率冗余 E 断点，并配合四重几何/局部 E 守卫与边锁定连续单调空间投影将
          真实工艺断点映射到拟合曲线物理弧长轴（``fit_arc_fraction``）。
        """
        self.last_fit_profile = self._new_fit_profile()
        profile = self.last_fit_profile

        if not moves:
            return None

        total_delta_e = sum(m.delta_e for m in moves)
        final_e = moves[-1].e_val
        start_e = final_e - total_delta_e
        max_fit_points = max(2, int(max_fit_points))

        # 1. 生成拟合点（包含回退点逻辑）
        t0 = time.perf_counter()
        unique_source_samples: Optional[List[_FitSample]] = None
        geom_indices: Optional[List[int]] = None
        use_explicit_skeleton = False
        base_samples: Optional[List[_FitSample]] = None
        base_tracked_indices: Optional[List[int]] = None

        if preserve_source_e:
            unique_source_samples, geom_indices = _extract_source_samples_and_skeleton(moves)
            has_explicit_skeleton_flag = bool(explicit_geometry_skeleton) or any(
                bool(getattr(m, "has_explicit_geometry_skeleton", False)) for m in moves
            )
            use_explicit_skeleton = len(geom_indices) >= 2 and (
                has_explicit_skeleton_flag
                or len(geom_indices) < len(unique_source_samples)
            )
            profile["explicit_skeleton_mode"] = bool(use_explicit_skeleton)
            if use_explicit_skeleton:
                geom_positions = [unique_source_samples[i].position for i in geom_indices]
                base_points, base_tracked_indices = _generate_fitting_points_from_positions(
                    positions=geom_positions,
                    angle_threshold_deg=corner_angle_deg,
                    corner_retreat_ratio=corner_retreat_ratio,
                )
            else:
                base_samples = _generate_fitting_samples(
                    moves=moves,
                    angle_threshold_deg=corner_angle_deg,
                    corner_retreat_ratio=corner_retreat_ratio,
                )
                base_points = [sample.position for sample in base_samples]
        else:
            base_points = _generate_fitting_points(
                moves=moves,
                angle_threshold_deg=corner_angle_deg,
                corner_retreat_ratio=corner_retreat_ratio,
            )
        profile["fit_gen_points_s"] += time.perf_counter() - t0

        def _run_bspline_attempt(eff_density: int):
            # 2. 根据密度参数递归加密数据点
            t_d0 = time.perf_counter()
            fit_samples = base_samples
            fit_points = list(base_points)
            tracked = list(base_tracked_indices) if base_tracked_indices is not None else None
            for _ in range(max(0, int(eff_density))):
                projected_points = len(fit_points) * 2 - 1
                if projected_points > max_fit_points:
                    break
                if fit_samples is not None:
                    fit_samples = _subdivide_samples(fit_samples)
                    fit_points = [sample.position for sample in fit_samples]
                else:
                    fit_points = _subdivide_points(fit_points)
                    if tracked is not None:
                        tracked = [idx * 2 for idx in tracked]
            profile["fit_density_s"] += time.perf_counter() - t_d0

            n_points = len(fit_points)
            if n_points < 2:
                return None

            # 3. 控制点数量设为数据点数量的 1/5（向上取整），保持逼近（H < N, H > degree）
            calc_n_ctrl = _calc_ctrl_count(n_points, degree)
            if calc_n_ctrl <= degree:
                return None

            # 4. 准备 BSpline 库所需的数据格式 (3, N) float64 数组（零拷贝传参）
            t_p0 = time.perf_counter()
            D = np.empty((3, n_points), dtype=np.float64)
            D[0] = np.fromiter((p.x for p in fit_points), dtype=np.float64, count=n_points)
            D[1] = np.fromiter((p.y for p in fit_points), dtype=np.float64, count=n_points)
            D[2] = np.fromiter((p.z for p in fit_points), dtype=np.float64, count=n_points)
            D_N = n_points
            profile["fit_prepare_data_s"] += time.perf_counter() - t_p0

            # 5. 调用 BSpline 库算法
            t_par0 = time.perf_counter()
            param = ps.centripetal(D_N, D)
            profile["fit_param_s"] += time.perf_counter() - t_par0

            # Guard uniform-knot least-squares fitting against empty knot spans.
            empty_spans, min_span_count, max_du_ratio = _uniform_knot_span_stats(
                param, calc_n_ctrl, degree
            )
            if empty_spans > 0:
                t_rebal = time.perf_counter()
                balanced_chord = _find_balanced_max_chord(
                    base_points,
                    density=eff_density,
                    degree=degree,
                    max_fit_points=max_fit_points,
                    current_empty=empty_spans,
                    current_min_count=min_span_count,
                    current_du_ratio=max_du_ratio,
                )
                if balanced_chord is not None:
                    if base_samples is not None:
                        fit_samples = _subdivide_long_samples(base_samples, balanced_chord)
                        fit_points = [sample.position for sample in fit_samples]
                    elif base_tracked_indices is not None:
                        fit_samples = None
                        fit_points, tracked = _subdivide_long_positions_with_map(
                            base_points, balanced_chord, base_tracked_indices
                        )
                    else:
                        fit_samples = None
                        fit_points = _subdivide_long_positions(base_points, balanced_chord)
                    for _ in range(max(0, int(eff_density))):
                        projected_points = len(fit_points) * 2 - 1
                        if projected_points > max_fit_points:
                            break
                        if fit_samples is not None:
                            fit_samples = _subdivide_samples(fit_samples)
                            fit_points = [sample.position for sample in fit_samples]
                        else:
                            fit_points = _subdivide_points(fit_points)
                            if tracked is not None:
                                tracked = [idx * 2 for idx in tracked]
                    n_points = len(fit_points)
                    calc_n_ctrl = _calc_ctrl_count(n_points, degree)
                    if calc_n_ctrl <= degree:
                        return None
                    D = np.empty((3, n_points), dtype=np.float64)
                    D[0] = np.fromiter((p.x for p in fit_points), dtype=np.float64, count=n_points)
                    D[1] = np.fromiter((p.y for p in fit_points), dtype=np.float64, count=n_points)
                    D[2] = np.fromiter((p.z for p in fit_points), dtype=np.float64, count=n_points)
                    D_N = n_points
                    param = ps.centripetal(D_N, D)
                profile["fit_density_s"] += time.perf_counter() - t_rebal

            t_k0 = time.perf_counter()
            knot = [0.0] * (degree + 1)
            if calc_n_ctrl > degree + 1:
                num_internal = calc_n_ctrl - (degree + 1)
                step = 1.0 / (num_internal + 1)
                for i in range(num_internal):
                    knot.append(step * (i + 1))
            knot.extend([1.0] * (degree + 1))
            profile["fit_knot_s"] += time.perf_counter() - t_k0

            lsq_profile = {
                "lsq_basis_build_s": 0.0,
                "lsq_qk_build_s": 0.0,
                "lsq_normal_mat_s": 0.0,
                "lsq_solve_s": 0.0,
                "lsq_total_s": 0.0,
            }
            t_l0 = time.perf_counter()
            ctrl_raw = bc.curve_approximation(
                D, D_N, calc_n_ctrl, degree, param, knot, profile=lsq_profile
            )
            profile["fit_lsq_s"] += time.perf_counter() - t_l0
            profile["fit_lsq_basis_build_s"] += lsq_profile["lsq_basis_build_s"]
            profile["fit_lsq_qk_build_s"] += lsq_profile["lsq_qk_build_s"]
            profile["fit_lsq_normal_mat_s"] += lsq_profile["lsq_normal_mat_s"]
            profile["fit_lsq_solve_s"] += lsq_profile["lsq_solve_s"]
            profile["fit_lsq_total_s"] += lsq_profile["lsq_total_s"]

            if not ctrl_raw or len(ctrl_raw[0]) == 0:
                return None

            t_orientation = time.perf_counter()
            orientation_samples = _build_kuka_orientation_samples(fit_points, param)
            profile["fit_orientation_s"] += time.perf_counter() - t_orientation

            t_c0 = time.perf_counter()
            n_res = len(ctrl_raw[0])
            res_ctrl_points = [
                Position(
                    x=ctrl_raw[0][i],
                    y=ctrl_raw[1][i],
                    z=ctrl_raw[2][i],
                    a=fit_points[0].a,
                    b=fit_points[0].b,
                    c=fit_points[0].c,
                )
                for i in range(n_res)
            ]
            profile["fit_post_ctrl_s"] += time.perf_counter() - t_c0

            return (
                fit_points,
                fit_samples,
                param,
                knot,
                res_ctrl_points,
                orientation_samples,
                tracked,
            )

        try:
            eff_density = max(0, int(density))
            attempt_result = None
            source_e_profile = None
            source_e_parameter_mode = "curve_u"

            if use_explicit_skeleton:
                assert unique_source_samples is not None and geom_indices is not None
                proj_res: Optional[_ExplicitSkeletonProjectionResult] = None
                for retry_i in range(3):
                    profile["explicit_skeleton_retries"] = retry_i
                    attempt_result = _run_bspline_attempt(eff_density)
                    if attempt_result is None:
                        if (
                            eff_density < 6
                            and len(base_points) * 2 - 1 <= max_fit_points
                            and retry_i < 2
                        ):
                            eff_density = min(6, max(eff_density + 2, 3))
                            continue
                        profile["explicit_skeleton_fallback_reason"] = "bspline_attempt_none"
                        return None
                    (
                        fit_points,
                        _fit_samples,
                        param,
                        knot,
                        res_ctrl_points,
                        orientation_samples,
                        tracked,
                    ) = attempt_result
                    assert tracked is not None
                    ctrl_xyz = np.array(
                        [[p.x, p.y, p.z] for p in res_ctrl_points],
                        dtype=np.float64,
                    )
                    geom_u_params = [float(param[idx]) for idx in tracked]
                    proj_res = _project_source_e_breakpoints_by_edge(
                        unique_source_samples,
                        geom_indices,
                        ctrl_xyz,
                        np.asarray(knot, dtype=np.float64),
                        degree,
                        geom_u_params,
                        start_e=start_e,
                        final_e=final_e,
                    )
                    source_e_profile = proj_res.profile
                    profile["explicit_skeleton_max_anchor_dev_mm"] = proj_res.max_anchor_dev_mm
                    profile["explicit_skeleton_max_mid_chord_dev_mm"] = proj_res.max_mid_chord_dev_mm
                    profile["explicit_skeleton_max_edge_len_rel_diff"] = proj_res.max_edge_len_rel_diff
                    profile["explicit_skeleton_arc_len_rel_diff"] = proj_res.arc_len_rel_diff
                    profile["explicit_skeleton_worst_edge_index"] = proj_res.worst_edge_index
                    profile["explicit_skeleton_collapsed_redundant_points"] = proj_res.collapsed_redundant_points

                    if (
                        proj_res.profile is not None
                        and proj_res.max_anchor_dev_mm <= 0.15
                        and proj_res.max_mid_chord_dev_mm <= 0.15
                        and proj_res.max_edge_len_rel_diff <= 0.012
                        and proj_res.arc_len_rel_diff <= 0.012
                    ):
                        break
                    if (
                        eff_density < 6
                        and len(fit_points) * 2 - 1 <= max_fit_points
                        and retry_i < 2
                    ):
                        eff_density = min(6, max(eff_density + 2, 3))
                        continue
                    break

                # Hard geometry & local-E guard: fall back cleanly to exact polyline instead of shrinking E.
                fallback_reasons: List[str] = []
                if attempt_result is None or proj_res is None or proj_res.profile is None:
                    fallback_reasons.append("projection_none")
                else:
                    if proj_res.max_anchor_dev_mm > 0.25:
                        fallback_reasons.append(f"anchor_dev={proj_res.max_anchor_dev_mm:.4f}mm")
                    if proj_res.max_mid_chord_dev_mm > 0.25:
                        fallback_reasons.append(f"mid_chord_dev={proj_res.max_mid_chord_dev_mm:.4f}mm")
                    if proj_res.max_edge_len_rel_diff > 0.02:
                        fallback_reasons.append(f"edge_len_rel={proj_res.max_edge_len_rel_diff:.4f}")
                    if proj_res.arc_len_rel_diff > 0.025:
                        fallback_reasons.append(f"arc_len_rel={proj_res.arc_len_rel_diff:.4f}")
                if fallback_reasons:
                    profile["explicit_skeleton_fallback_reason"] = ";".join(fallback_reasons)
                    return None
                profile["explicit_skeleton_fallback_reason"] = "ok"
                source_e_parameter_mode = "fit_arc_fraction"
            else:
                attempt_result = _run_bspline_attempt(eff_density)
                if attempt_result is None:
                    return None
                (
                    fit_points,
                    fit_samples,
                    param,
                    knot,
                    res_ctrl_points,
                    orientation_samples,
                    _tracked,
                ) = attempt_result
                if fit_samples is not None:
                    source_e_profile = validate_source_e_profile(
                        [float(value) for value in param],
                        [sample.absolute_e for sample in fit_samples],
                        start_e=start_e,
                        end_e=final_e,
                    )

        except Exception as e:
            if preserve_source_e:
                raise ValueError(f"B样条共形源 E 拟合失败：{e}") from e
            print(f"B样条拟合失败：{e}")
            return None

        (
            _fit_points,
            _fit_samples,
            _param,
            _knot,
            res_ctrl_points,
            orientation_samples,
            _tracked,
        ) = attempt_result
        constraints: List[Tuple[float, float]] = []

        return GlobalCurveCommand(
            # 保留原始段类型并标注拟合
            type=f"{moves[0].type}_FIT",
            cmd="SPLINE",
            start_pos=res_ctrl_points[0],
            control_points=res_ctrl_points[1:],
            e_val=final_e,
            delta_e=total_delta_e,
            feedrate=moves[0].feedrate,
            line=moves[0].line,
            raw="GLOBAL_BSPLINE_LIB",
            constraints=constraints,
            original_moves=moves,
            source_e_parameters=(source_e_profile[0] if source_e_profile else None),
            source_e_values=(source_e_profile[1] if source_e_profile else None),
            source_e_parameter_mode=source_e_parameter_mode,
            orientation_parameters=(orientation_samples[0] if orientation_samples else None),
            orientation_quaternions=(orientation_samples[1] if orientation_samples else None),
        )
