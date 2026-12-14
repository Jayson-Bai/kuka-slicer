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
) -> tuple[np.ndarray, float]:
    """Rotate a closed fiber ring to the vertex nearest ``target_xy``."""

    ring = path[:-1]
    if ring.shape[0] < 3:
        dist = float(math.hypot(path[0, 0] - target_xy[0], path[0, 1] - target_xy[1]))
        return path.copy(), dist
    dists = np.hypot(ring[:, 0] - float(target_xy[0]), ring[:, 1] - float(target_xy[1]))
    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])
    orig_dist = float(dists[0])
    if best_idx == 0 or best_dist >= orig_dist - max(float(tolerance) * 10.0, 1e-4):
        return path.copy(), orig_dist
    rotated = np.vstack((ring[best_idx:], ring[:best_idx], ring[best_idx : best_idx + 1])).copy()
    return rotated, best_dist


def _order_open_paths_exact_dp(
    arrays: list[np.ndarray],
    start_xy: tuple[float, float] | None,
) -> list[tuple[int, bool]]:
    """Return globally minimum-travel ``[(path_idx, reversed), ...]`` via Held-Karp DP."""

    n = len(arrays)
    if n == 0:
        return []
    if n == 1:
        if start_xy is None:
            return [(0, False)]
        d_fwd = math.hypot(float(arrays[0][0, 0]) - start_xy[0], float(arrays[0][0, 1]) - start_xy[1])
        d_rev = math.hypot(float(arrays[0][-1, 0]) - start_xy[0], float(arrays[0][-1, 1]) - start_xy[1])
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
            ex_x, ex_y = exits[i][di]
            for j in range(n):
                if i == j:
                    continue
                for dj in (0, 1):
                    en_x, en_y = entries[j][dj]
                    trans[i][j][di][dj] = math.hypot(en_x - ex_x, en_y - ex_y)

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
                en_x, en_y = entries[i][di]
                dp[mask][i][di] = math.hypot(en_x - start_xy[0], en_y - start_xy[1])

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
) -> list[np.ndarray]:
    """Order and orient fiber paths for minimum travel without altering geometry.

    Open paths may be traversed forward or reversed; closed rings keep their
    winding and rotate only their start vertex to the point nearest the active
    nozzle position.
    """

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
            rotated, _ = _rotate_closed_fiber_path(p, anchor, tolerance)
            return [rotated]
        d_fwd = math.hypot(float(p[0, 0]) - anchor[0], float(p[0, 1]) - anchor[1])
        d_rev = math.hypot(float(p[-1, 0]) - anchor[0], float(p[-1, 1]) - anchor[1])
        return [p[::-1].copy() if d_rev + _TIE_EPS_MM < d_fwd else p.copy()]

    if not any(closed_flags) and len(arrays) <= _EXACT_DP_MAX_PATHS:
        plan = _order_open_paths_exact_dp(arrays, anchor)
        return [
            arrays[idx][::-1].copy() if rev else arrays[idx].copy()
            for idx, rev in plan
        ]

    # Greedy nearest-neighbor fallback for >10 segments or mixed closed rings.
    remaining = list(range(len(arrays)))
    ordered: list[np.ndarray] = []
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
                    cand, dist = _rotate_closed_fiber_path(p, cur_xy, tolerance)
                    if dist + _TIE_EPS_MM < best_dist:
                        best_dist = dist
                        best_pos = pos
                        best_path = cand
                else:
                    d_fwd = math.hypot(float(p[0, 0]) - cur_xy[0], float(p[0, 1]) - cur_xy[1])
                    d_rev = math.hypot(float(p[-1, 0]) - cur_xy[0], float(p[-1, 1]) - cur_xy[1])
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
            remaining.pop(best_pos)
            assert best_path is not None
            chosen_path = best_path
        ordered.append(chosen_path)
        cur_xy = (float(chosen_path[-1, 0]), float(chosen_path[-1, 1]))
    return ordered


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
        ordered_part = tuple(sorted(int(idx) for idx in part_layer_indices))
        if layer_placement == "top_layer_only":
            selected = {ordered_part[-1]}
        else:
            schedule = plan_flat_resin_interlayers(
                ordered_part,
                skip_initial_interfaces=int(skip_initial_interfaces),
            )
            selected = set(schedule.after_resin_layer_indices)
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
