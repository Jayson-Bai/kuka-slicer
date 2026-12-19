"""Hole-safe travel planning for externally supplied fiber paths.

The fiber JSON is deliberately kept as a deposition-only input format.  This
module adds only the non-depositing connectors required between consecutive
fiber paths, after their final UI placement has been resolved.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math

import numpy as np
from shapely.geometry import LineString

from .fiber_interlayers import plan_flat_resin_interlayers
from .honeycomb_pathing import HoleSafeTravelRouter, solid_geometry_at_z
from .slicer import SliceConfig, orient_mesh_for_build_axis
from .stl_io import Mesh


_RESIN_LAYER_END_WIPE_MM = 5.0
_EXACT_DP_MAX_PATHS = 10
_TIE_EPS_MM = 1e-6


def predict_resin_layer_end_wipe_xy(
    last_resin_end_xy: tuple[float, float] | np.ndarray,
    layer_y_bounds: tuple[float, float] | None = None,
    *,
    wipe_mm: float = _RESIN_LAYER_END_WIPE_MM,
) -> tuple[float, float]:
    """Match Core's 5 mm resin layer-end wipe before switching to fiber.

    Keep this identical to ``converter._resin_layer_end_wipe_targets`` so
    minimum-travel fiber entry selection anchors to the actual post-wipe pose.
    """

    end_x = float(last_resin_end_xy[0])
    end_y = float(last_resin_end_xy[1])
    if layer_y_bounds is None:
        return (end_x, end_y)
    low, high = float(layer_y_bounds[0]), float(layer_y_bounds[1])
    direction = -1.0 if abs(end_y - low) < abs(high - end_y) else 1.0
    return (end_x, end_y + direction * float(wipe_mm))


def _is_closed_fiber_path(path: np.ndarray, tolerance: float) -> bool:
    if path.ndim != 2 or path.shape[0] < 4:
        return False
    close_tol = max(float(tolerance) * 10.0, 1e-4)
    return float(math.hypot(path[0, 0] - path[-1, 0], path[0, 1] - path[-1, 1])) <= close_tol


def _rotate_closed_fiber_path(
    path: np.ndarray,
    target_xy: tuple[float, float],
    tolerance: float,
    *,
    allow_edge_split: bool = True,
) -> tuple[np.ndarray, float]:
    """Rotate a closed fiber ring to the closest point on the ring to ``target_xy``.

    Projects onto every ring segment so rectangular or sparse closed fiber loops
    do not detour to a distant corner vertex.
    """

    ring = path[:-1]
    if ring.shape[0] < 3:
        dist = float(math.hypot(path[0, 0] - target_xy[0], path[0, 1] - target_xy[1]))
        return path.copy(), dist
    tx, ty = float(target_xy[0]), float(target_xy[1])
    v_dists = np.hypot(ring[:, 0] - tx, ring[:, 1] - ty)
    best_v_idx = int(np.argmin(v_dists))
    best_v_dist = float(v_dists[best_v_idx])
    orig_dist = float(v_dists[0])
    min_gain = max(float(tolerance) * 10.0, 0.01)

    if not allow_edge_split:
        if best_v_idx == 0 or best_v_dist >= orig_dist - min_gain:
            return path.copy(), orig_dist
        rotated = np.vstack((ring[best_v_idx:], ring[:best_v_idx], ring[best_v_idx : best_v_idx + 1])).copy()
        return rotated, best_v_dist

    m = int(ring.shape[0])
    a = ring[:, :2]
    b = np.roll(a, -1, axis=0)
    ab = b - a
    ab2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    t_arr = np.clip(
        ((tx - a[:, 0]) * ab[:, 0] + (ty - a[:, 1]) * ab[:, 1]) / np.maximum(ab2, 1e-18),
        0.0,
        1.0,
    )
    proj_x = a[:, 0] + t_arr * ab[:, 0]
    proj_y = a[:, 1] + t_arr * ab[:, 1]
    e_dists = np.hypot(proj_x - tx, proj_y - ty)
    best_e_idx = int(np.argmin(e_dists))
    best_e_dist = float(e_dists[best_e_idx])
    best_t = float(t_arr[best_e_idx])
    edge_len = float(math.sqrt(float(ab2[best_e_idx])))
    end_margin = max(float(tolerance) * 10.0, 0.01)

    if best_v_dist <= best_e_dist + 1e-9:
        if best_v_idx == 0 or best_v_dist >= orig_dist - min_gain:
            return path.copy(), orig_dist
        rotated = np.vstack((ring[best_v_idx:], ring[:best_v_idx], ring[best_v_idx : best_v_idx + 1])).copy()
        return rotated, best_v_dist

    if best_t * edge_len <= end_margin:
        chosen_idx = best_e_idx
        chosen_dist = float(v_dists[chosen_idx])
        if chosen_idx == 0 or chosen_dist >= orig_dist - min_gain:
            return path.copy(), orig_dist
        rotated = np.vstack((ring[chosen_idx:], ring[:chosen_idx], ring[chosen_idx : chosen_idx + 1])).copy()
        return rotated, chosen_dist
    if (1.0 - best_t) * edge_len <= end_margin:
        chosen_idx = (best_e_idx + 1) % m
        chosen_dist = float(v_dists[chosen_idx])
        if chosen_idx == 0 or chosen_dist >= orig_dist - min_gain:
            return path.copy(), orig_dist
        rotated = np.vstack((ring[chosen_idx:], ring[:chosen_idx], ring[chosen_idx : chosen_idx + 1])).copy()
        return rotated, chosen_dist

    if best_e_dist >= orig_dist - min_gain:
        return path.copy(), orig_dist
    nxt = (best_e_idx + 1) % m
    q_row = (1.0 - best_t) * ring[best_e_idx] + best_t * ring[nxt]
    order = list(range(nxt, m)) + list(range(0, nxt))
    rotated = np.vstack((q_row[None, :], ring[order], q_row[None, :])).copy()
    return rotated, best_e_dist


def _order_open_paths_exact_dp(
    arrays: list[np.ndarray],
    start_xy: tuple[float, float] | None,
    *,
    distance_fn: Callable[[tuple[float, float], tuple[float, float]], float] | None = None,
) -> list[tuple[int, bool]]:
    """Return globally minimum-travel ``[(path_idx, reversed), ...]`` via Held-Karp DP."""

    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return distance_fn(a, b) if distance_fn is not None else math.hypot(b[0] - a[0], b[1] - a[1])

    n = len(arrays)
    if n == 0:
        return []
    if n == 1:
        if start_xy is None:
            return [(0, False)]
        d_fwd = _dist(start_xy, (float(arrays[0][0, 0]), float(arrays[0][0, 1])))
        d_rev = _dist(start_xy, (float(arrays[0][-1, 0]), float(arrays[0][-1, 1])))
        return [(0, d_rev + _TIE_EPS_MM < d_fwd)]

    entries = [
        (
            (float(p[0, 0]), float(p[0, 1])),
            (float(p[-1, 0]), float(p[-1, 1])),
        )
        for p in arrays
    ]
    exits = [
        (
            (float(p[-1, 0]), float(p[-1, 1])),
            (float(p[0, 0]), float(p[0, 1])),
        )
        for p in arrays
    ]

    # Precompute pairwise transition lengths between (i, dir_i) exit and (j, dir_j) entry.
    trans = [[[[0.0, 0.0], [0.0, 0.0]] for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for di in (0, 1):
            for j in range(n):
                if i == j:
                    continue
                for dj in (0, 1):
                    trans[i][j][di][dj] = _dist(exits[i][di], entries[j][dj])

    full_mask = (1 << n) - 1
    inf = float("inf")
    dp: list[list[list[float]]] = [[[inf, inf] for _ in range(n)] for _ in range(1 << n)]
    parent: list[list[list[tuple[int, int] | None]]] = [
        [[None, None] for _ in range(n)] for _ in range(1 << n)
    ]

    for i in range(n):
        mask = 1 << i
        for di in (0, 1):
            if start_xy is None:
                dp[mask][i][di] = 0.0
            else:
                dp[mask][i][di] = _dist(start_xy, entries[i][di])

    for mask in range(1, full_mask + 1):
        for i in range(n):
            if not (mask & (1 << i)):
                continue
            for di in (0, 1):
                cur_cost = dp[mask][i][di]
                if cur_cost == inf:
                    continue
                rem = full_mask ^ mask
                bit = rem
                while bit:
                    lsb = bit & -bit
                    j = lsb.bit_length() - 1
                    bit ^= lsb
                    nxt_mask = mask | lsb
                    for dj in (0, 1):
                        cand = cur_cost + trans[i][j][di][dj]
                        if cand + _TIE_EPS_MM < dp[nxt_mask][j][dj]:
                            dp[nxt_mask][j][dj] = cand
                            parent[nxt_mask][j][dj] = (i, di)

    best_cost = inf
    best_end = (0, 0)
    for i in range(n):
        for di in (0, 1):
            cost = dp[full_mask][i][di]
            if cost + _TIE_EPS_MM < best_cost:
                best_cost = cost
                best_end = (i, di)

    seq: list[tuple[int, bool]] = []
    mask = full_mask
    cur_i, cur_d = best_end
    while True:
        seq.append((cur_i, bool(cur_d)))
        prev = parent[mask][cur_i][cur_d]
        if prev is None:
            break
        mask ^= 1 << cur_i
        cur_i, cur_d = prev
    seq.reverse()
    return seq


def order_fiber_paths_min_travel(
    paths: Sequence[Sequence[Sequence[float]] | np.ndarray],
    *,
    start_xy: tuple[float, float] | np.ndarray | None = None,
    tolerance: float = 1e-5,
    distance_fn: Callable[[tuple[float, float], tuple[float, float]], float] | None = None,
    allow_edge_split: bool = True,
) -> list[np.ndarray]:
    """Order and orient fiber paths for minimum travel without altering geometry.

    Open paths may be traversed forward or reversed; closed rings keep their
    winding and rotate their start to the closest projected point on the ring.
    """

    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return distance_fn(a, b) if distance_fn is not None else math.hypot(b[0] - a[0], b[1] - a[1])

    arrays = [np.asarray(path, dtype=np.float64) for path in paths]
    if not arrays:
        return []
    anchor = (
        None
        if start_xy is None
        else (float(start_xy[0]), float(start_xy[1]))
    )
    closed_flags = [_is_closed_fiber_path(p, tolerance) for p in arrays]
    if len(arrays) == 1:
        p = arrays[0]
        if anchor is None:
            return [p.copy()]
        if closed_flags[0]:
            rotated, _ = _rotate_closed_fiber_path(
                p, anchor, tolerance, allow_edge_split=allow_edge_split
            )
            return [rotated]
        d_fwd = _dist(anchor, (float(p[0, 0]), float(p[0, 1])))
        d_rev = _dist(anchor, (float(p[-1, 0]), float(p[-1, 1])))
        return [p[::-1].copy() if d_rev + _TIE_EPS_MM < d_fwd else p.copy()]

    if not any(closed_flags) and len(arrays) <= _EXACT_DP_MAX_PATHS:
        plan = _order_open_paths_exact_dp(arrays, anchor, distance_fn=distance_fn)
        return [
            arrays[idx][::-1].copy() if rev else arrays[idx].copy()
            for idx, rev in plan
        ]

    # Greedy nearest-neighbor + bounded 2-opt refinement for >10 or mixed rings.
    def _eval_order(order_indices: list[int]) -> tuple[list[np.ndarray], float]:
        built: list[np.ndarray] = []
        cur = anchor
        total = 0.0
        for idx in order_indices:
            p = arrays[idx]
            if cur is None:
                chosen = p.copy()
            elif closed_flags[idx]:
                chosen, _ = _rotate_closed_fiber_path(
                    p, cur, tolerance, allow_edge_split=allow_edge_split
                )
                total += _dist(cur, (float(chosen[0, 0]), float(chosen[0, 1])))
            else:
                d_fwd = _dist(cur, (float(p[0, 0]), float(p[0, 1])))
                d_rev = _dist(cur, (float(p[-1, 0]), float(p[-1, 1])))
                if d_rev + _TIE_EPS_MM < d_fwd:
                    chosen = p[::-1].copy()
                    total += d_rev
                else:
                    chosen = p.copy()
                    total += d_fwd
            built.append(chosen)
            cur = (float(chosen[-1, 0]), float(chosen[-1, 1]))
        return built, total

    remaining = list(range(len(arrays)))
    order_seq: list[int] = []
    cur_xy = anchor
    while remaining:
        if cur_xy is None:
            chosen_idx = remaining.pop(0)
            chosen_path = arrays[chosen_idx].copy()
        else:
            best_pos = 0
            best_path: np.ndarray | None = None
            best_dist = float("inf")
            for pos, idx in enumerate(remaining):
                p = arrays[idx]
                if closed_flags[idx]:
                    cand, _ = _rotate_closed_fiber_path(
                        p, cur_xy, tolerance, allow_edge_split=allow_edge_split
                    )
                    dist = _dist(cur_xy, (float(cand[0, 0]), float(cand[0, 1])))
                    if dist + _TIE_EPS_MM < best_dist:
                        best_dist = dist
                        best_pos = pos
                        best_path = cand
                else:
                    d_fwd = _dist(cur_xy, (float(p[0, 0]), float(p[0, 1])))
                    d_rev = _dist(cur_xy, (float(p[-1, 0]), float(p[-1, 1])))
                    if d_rev + _TIE_EPS_MM < d_fwd:
                        dist = d_rev
                        cand = p[::-1].copy()
                    else:
                        dist = d_fwd
                        cand = p.copy()
                    if dist + _TIE_EPS_MM < best_dist:
                        best_dist = dist
                        best_pos = pos
                        best_path = cand
            chosen_idx = remaining.pop(best_pos)
            assert best_path is not None
            chosen_path = best_path
        order_seq.append(chosen_idx)
        cur_xy = (float(chosen_path[-1, 0]), float(chosen_path[-1, 1]))

    best_ordered, best_total = _eval_order(order_seq)
    if len(order_seq) <= 64:
        improved = True
        passes = 0
        while improved and passes < 3:
            improved = False
            passes += 1
            n_seq = len(order_seq)
            for i in range(n_seq - 1):
                for j in range(i + 2, n_seq + 1):
                    trial_seq = order_seq[:i] + list(reversed(order_seq[i:j])) + order_seq[j:]
                    cand_ordered, cand_total = _eval_order(trial_seq)
                    if cand_total + 1e-4 < best_total:
                        order_seq = trial_seq
                        best_ordered = cand_ordered
                        best_total = cand_total
                        improved = True
    return best_ordered


def _selected_fiber_layer_indices(
    part_layer_indices: Sequence[int],
    *,
    skip_initial_interfaces: int,
    layer_placement: str | None = None,
) -> set[int]:
    if not part_layer_indices:
        return set()
    ordered_part = tuple(sorted(int(idx) for idx in part_layer_indices))
    if layer_placement == "top_layer_only":
        return {ordered_part[-1]}
    schedule = plan_flat_resin_interlayers(
        ordered_part,
        skip_initial_interfaces=int(skip_initial_interfaces),
    )
    return set(schedule.after_resin_layer_indices)


def make_fiber_entry_candidates_hook(
    template_paths: Sequence[Sequence[Sequence[float]] | np.ndarray],
    *,
    skip_initial_interfaces: int,
    layer_placement: str | None = None,
    tolerance: float = 1e-5,
) -> Callable[[int, Sequence[int]], list[tuple[float, float]] | None]:
    """Return feasible XY entry points for fiber deposition after ``layer_index``."""

    template_arrays = [np.asarray(path, dtype=np.float64) for path in template_paths]
    candidates: list[tuple[float, float]] = []
    for arr in template_arrays:
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
            continue
        if _is_closed_fiber_path(arr, tolerance):
            ring = arr[:-1, :2]
            step = max(1, len(ring) // 16)
            for pt in ring[::step]:
                candidates.append((float(pt[0]), float(pt[1])))
        else:
            candidates.append((float(arr[0, 0]), float(arr[0, 1])))
            candidates.append((float(arr[-1, 0]), float(arr[-1, 1])))

    def _entry_candidates(
        layer_index: int,
        part_layer_indices: Sequence[int],
    ) -> list[tuple[float, float]] | None:
        if not candidates:
            return None
        selected = _selected_fiber_layer_indices(
            part_layer_indices,
            skip_initial_interfaces=skip_initial_interfaces,
            layer_placement=layer_placement,
        )
        if int(layer_index) not in selected:
            return None
        return list(candidates)

    return _entry_candidates


def make_fiber_after_resin_layer_hook(
    template_paths: Sequence[Sequence[Sequence[float]] | np.ndarray],
    *,
    skip_initial_interfaces: int,
    layer_placement: str | None = None,
    tolerance: float = 1e-5,
) -> Callable[
    [int, np.ndarray | None, tuple[float, float] | None, Sequence[int]],
    np.ndarray | None,
]:
    """Return a per-layer callback reporting the true post-fiber endpoint XY.

    Used by Prusa minimum-travel planning so layer ``k+1`` resin paths anchor
    to the actual end of layer ``k`` fiber deposition rather than the stale
    layer ``k`` resin endpoint.
    """

    template_arrays = [np.asarray(path, dtype=np.float64) for path in template_paths]

    def _after_resin_layer(
        layer_index: int,
        resin_end_xy: np.ndarray | None,
        layer_y_bounds: tuple[float, float] | None,
        part_layer_indices: Sequence[int],
    ) -> np.ndarray | None:
        if resin_end_xy is None or not template_arrays or not part_layer_indices:
            return resin_end_xy
        selected = _selected_fiber_layer_indices(
            part_layer_indices,
            skip_initial_interfaces=skip_initial_interfaces,
            layer_placement=layer_placement,
        )
        if int(layer_index) not in selected:
            return resin_end_xy
        fiber_start_xy = predict_resin_layer_end_wipe_xy(resin_end_xy, layer_y_bounds)
        ordered_fiber = order_fiber_paths_min_travel(
            template_arrays,
            start_xy=fiber_start_xy,
            tolerance=tolerance,
        )
        if not ordered_fiber:
            return resin_end_xy
        return np.asarray(ordered_fiber[-1][-1, :2], dtype=np.float64).copy()

    return _after_resin_layer


def plan_fiber_interpath_travels(
    mesh: Mesh,
    config: SliceConfig,
    fiber_paths_by_layer: Mapping[int, Sequence[Sequence[Sequence[float]]]],
    *,
    reference_z_by_layer: Mapping[int | str, float] | None = None,
) -> dict[int, list[np.ndarray]]:
    """Return shortest no-hole connectors between consecutive fiber paths.

    A direct segment is retained whenever it is clear of internal holes.  For
    blocked endpoints, :class:`HoleSafeTravelRouter` supplies a polyline that
    stays outside those holes.  Routes are evaluated at every fiber layer so
    tapered models cannot accidentally reuse a path through a later void.  A
    fiber course can be physically raised by previously inserted fiber; the
    optional reference map keeps the hole check at its original STL section.
    """

    planned: dict[int, list[np.ndarray]] = {}
    oriented_mesh = orient_mesh_for_build_axis(mesh, config.build_axis)
    for layer_index in sorted(fiber_paths_by_layer):
        paths = [np.asarray(path, dtype=np.float64) for path in fiber_paths_by_layer[layer_index]]
        if len(paths) < 2:
            continue
        if any(path.ndim != 2 or path.shape[0] < 1 or path.shape[1] < 3 for path in paths):
            raise ValueError(f"fiber layer {layer_index} contains an invalid path")
        z = float(paths[0][0, 2])
        references = reference_z_by_layer or {}
        section_z = float(references.get(layer_index, references.get(str(layer_index), z)))
        solid = solid_geometry_at_z(oriented_mesh, section_z, float(config.tolerance))
        router = HoleSafeTravelRouter(
            solid,
            {},
            spacing_mm=max(0.5, min(2.0, float(config.line_width))),
        )
        connectors: list[np.ndarray] = []
        for path_before, path_after in zip(paths, paths[1:]):
            route = router.route(
                (float(path_before[-1, 0]), float(path_before[-1, 1])),
                (float(path_after[0, 0]), float(path_after[0, 1])),
            )
            if route is None:
                raise ValueError(
                    f"cannot find a hole-safe fiber travel on layer {layer_index}"
                )
            if not router.allows(LineString(route)):
                raise RuntimeError("fiber travel router returned a route through a hole")
            connector = np.asarray(
                [[x, y, z] for x, y in route],
                dtype=np.float64,
            )
            connectors.append(connector)
        planned[int(layer_index)] = connectors
    return planned
