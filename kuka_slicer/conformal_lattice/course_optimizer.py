"""Private course ordering and travel on the established safe boundary network.

No new deposited geometry or Core commands are created here. Production
blocks enter at the nearest corner-adjacent course endpoint, then optimize
the remaining visits including the connection to the next process record.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


_EPS = 1e-7
_MAX_FREE_COURSES = 18
_MAX_FREE_START_COURSES = 15


class BoundaryRouter:
    """Shortest 3-D perimeter arc, retaining authored surface waypoints.

The open working rectangle is excluded: its pores must never be shortcut.
Approach segments are permitted only outside it (the solid grip regions).
"""

    def __init__(self, bounds, boundary_sources, pose_at, *, footprint_xy=None):
        self.bounds = tuple(float(v) for v in bounds)
        left, lower, right, upper = self.bounds
        self.width, self.height = right - left, upper - lower
        if self.width <= 0 or self.height <= 0:
            raise ValueError("continuous-course travel requires positive work bounds")
        self.perimeter = 2 * (self.width + self.height)
        self.pose_at = pose_at
        self._footprint_xy = (lambda pose: np.asarray(pose[:2], dtype=float)) if footprint_xy is None else footprint_xy
        parameters = [0., self.width, self.width + self.height, 2 * self.width + self.height]
        for path in boundary_sources:
            for point in path:
                parameter = self.parameter(point[:2])
                if parameter is not None:
                    parameters.append(parameter)
        self.parameters = np.asarray(sorted(set(parameters)), dtype=float)
        batch_pose_fn = getattr(pose_at, "poses_at", None)
        if callable(batch_pose_fn):
            pts_xy = np.asarray([self.point(t) for t in self.parameters], dtype=float)
            self.poses = np.asarray(batch_pose_fn(pts_xy), dtype=float)
        else:
            self.poses = np.asarray([pose_at(self.point(t)) for t in self.parameters])
        # Precompute cumulative 3-D arc length around the closed perimeter so
        # pairwise boundary distances in optimize_block run in O(log M) instead
        # of materializing full polyline arrays for every endpoint pair.
        ring_xyz = self.poses[:, :3]
        next_xyz = np.roll(ring_xyz, -1, axis=0)
        self._seg_lengths = np.linalg.norm(next_xyz - ring_xyz, axis=1)
        self._cum_len = np.concatenate(([0.0], np.cumsum(self._seg_lengths)))
        self._ring_total_len = float(self._cum_len[-1])
        self._param_list = self.parameters.tolist()
        self._xyz_list = ring_xyz.tolist()
        self._cum_list = self._cum_len.tolist()

    def point(self, t):
        left, lower, right, upper = self.bounds
        t %= self.perimeter
        if t <= self.width:
            return np.array([left + t, lower])
        if t <= self.width + self.height:
            return np.array([right, lower + t - self.width])
        if t <= 2 * self.width + self.height:
            return np.array([right - (t - self.width - self.height), upper])
        return np.array([left, upper - (t - 2 * self.width - self.height)])

    def parameter(self, xy):
        x, y = map(float, xy)
        left, lower, right, upper = self.bounds
        if not left - _EPS <= x <= right + _EPS or not lower - _EPS <= y <= upper + _EPS:
            return None
        if abs(y - lower) <= _EPS:
            return min(self.width, max(0., x - left))
        if abs(x - right) <= _EPS:
            return self.width + min(self.height, max(0., y - lower))
        if abs(y - upper) <= _EPS:
            return self.width + self.height + min(self.width, max(0., right - x))
        if abs(x - left) <= _EPS:
            return (2 * self.width + self.height + min(self.height, max(0., upper - y))) % self.perimeter
        return None

    def crosses_interior(self, first, second):
        """Segment/open-rectangle intersection, including interior endpoints."""
        left, lower, right, upper = self.bounds
        lo, hi = 0., 1.
        for a, b, minimum, maximum in zip(first[:2], second[:2], (left, lower), (right, upper)):
            minimum += _EPS
            maximum -= _EPS
            delta = float(b - a)
            if abs(delta) <= 1e-14:
                if not minimum < a < maximum:
                    return False
            else:
                t0, t1 = sorted(((minimum - a) / delta, (maximum - a) / delta))
                lo, hi = max(lo, t0), min(hi, t1)
                if lo >= hi:
                    return False
        return lo < hi

    def candidates(self, pose):
        foot = self._footprint_xy(pose)
        parameter = self.parameter(foot)
        if parameter is not None:
            return [(parameter, pose)]
        left, lower, right, upper = self.bounds
        x, y = np.clip(foot, [left, lower], [right, upper])
        candidates = []
        for xy in ([x, lower], [right, y], [x, upper], [left, y]):
            if not self.crosses_interior(foot, xy):
                candidates.append((self.parameter(xy), self.pose_at(np.asarray(xy))))
        if not candidates:
            raise ValueError("continuous-course endpoint has no hole-safe boundary approach")
        return candidates

    def arc(self, start_t, start_pose, end_t, end_pose):
        span = (end_t - start_t) % self.perimeter
        distances = (self.parameters - start_t) % self.perimeter
        indexes = np.flatnonzero((distances > _EPS) & (distances < span - _EPS))
        indexes = indexes[np.argsort(distances[indexes], kind="stable")]
        return [start_pose, *self.poses[indexes], end_pose]

    def _forward_arc_length(self, start_t, start_xyz, end_t, end_xyz):
        """Exact 3-D length of ``arc(start_t, start_pose, end_t, end_pose)``."""
        span = (end_t - start_t) % self.perimeter
        if span <= _EPS:
            return math.dist(start_xyz, end_xyz)
        params = self._param_list
        n = len(params)
        xyz = self._xyz_list
        cum = self._cum_list
        # First sample strictly after start_t (modulo perimeter).
        i0 = int(np.searchsorted(self.parameters, start_t + _EPS, side="right"))
        if i0 >= n:
            i0 = 0
        d0 = (params[i0] - start_t) % self.perimeter
        if d0 <= _EPS or d0 >= span - _EPS:
            return math.dist(start_xyz, end_xyz)
        # Last sample strictly before end_t (modulo perimeter).
        if end_t > _EPS:
            i1 = int(np.searchsorted(self.parameters, end_t - _EPS, side="left")) - 1
            if i1 < 0:
                i1 = n - 1
        else:
            i1 = n - 1
        # Arc sum from index i0 forward to i1 along the closed ring.
        if i0 <= i1:
            mid = cum[i1] - cum[i0]
        else:
            mid = (self._ring_total_len - cum[i0]) + cum[i1]
        return math.dist(start_xyz, xyz[i0]) + mid + math.dist(xyz[i1], end_xyz)

    def distance(self, start, end):
        """Exact shortest safe 3-D perimeter length between ``start`` and ``end``."""
        start_arr = np.asarray(start, dtype=float)
        end_arr = np.asarray(end, dtype=float)
        a = self.parameter(self._footprint_xy(start_arr))
        b = self.parameter(self._footprint_xy(end_arr))
        if a is not None and b is not None:
            s_xyz = (float(start_arr[0]), float(start_arr[1]), float(start_arr[2]))
            e_xyz = (float(end_arr[0]), float(end_arr[1]), float(end_arr[2]))
            d_fwd = self._forward_arc_length(a, s_xyz, b, e_xyz)
            d_rev = self._forward_arc_length(b, e_xyz, a, s_xyz)
            return d_fwd if d_fwd <= d_rev else d_rev
        return route_length(self.route(start_arr, end_arr))

    def route(self, start, end):
        start, end = np.asarray(start), np.asarray(end)
        if start.shape != (6,) or end.shape != (6,) or not np.isfinite([start, end]).all():
            raise ValueError("continuous-course travel requires finite XYZABC endpoints")
        best = None
        for a, pa in self.candidates(start):
            for b, pb in self.candidates(end):
                for arc in (self.arc(a, pa, b, pb), list(reversed(self.arc(b, pb, a, pa)))):
                    points = [start]
                    for pose in [*arc, end]:
                        # Preserve orientation-only changes as well as motion.
                        if not np.array_equal(pose, points[-1]):
                            points.append(pose)
                    if len(points) == 1:
                        points.append(end)
                    route = np.asarray(points, dtype=float)
                    if any(
                        self.crosses_interior(self._footprint_xy(p), self._footprint_xy(q))
                        for p, q in zip(route, route[1:])
                    ):
                        continue
                    length = float(np.linalg.norm(np.diff(route[:, :3], axis=0), axis=1).sum())
                    if best is None or length < best[0] - 1e-10:
                        best = length, route
        if best is None:
            raise ValueError("cannot connect continuous courses without crossing the working-region pores")
        return best[1]


def route_length(route):
    return float(np.linalg.norm(np.diff(route[:, :3], axis=0), axis=1).sum())


def _cost(order, costs):
    return sum(costs[a, b] for a, b in zip(order, order[1:]))


@lru_cache(maxsize=16)
def _solve_cached(count, cost_bytes, first_state=0, exit_bytes=None, fixed_last=True):
    costs = np.frombuffer(cost_bytes, dtype=np.float64).reshape(2 * count, 2 * count)
    exits = np.zeros(2 * count) if exit_bytes is None else np.frombuffer(exit_bytes, dtype=np.float64)
    last = (2 * (count - 1),) if fixed_last and count > 1 else ()
    free_indices = [i for i in range(count) if i != first_state // 2 and 2 * i not in last]
    baseline = (first_state, *(2 * i for i in free_indices), *last)
    free = len(free_indices)
    def total(order):
        return _cost(order, costs) + exits[order[-1]]
    if free == 0:
        return baseline, True
    if free > _MAX_FREE_COURSES:
        # A bounded fallback must not claim proof of optimality. Preserve the
        # original route unless an actual-cost nearest-neighbour tour improves it.
        order, remaining = [first_state], set(free_indices)
        while remaining:
            next_state = min((2 * i + d for i in remaining for d in (0, 1)), key=lambda s: (costs[order[-1], s], s))
            order.append(next_state)
            remaining.remove(next_state // 2)
        order.extend(last)
        return (tuple(order) if total(order) < total(baseline) - 1e-9 else baseline), False
    # Held-Karp over (visited courses, last course, last direction). A reversed
    # state changes endpoints only; the deposited stroke is never re-sampled.
    states = np.asarray([2 * i + d for i in free_indices for d in (0, 1)])
    size = 1 << free
    dp = np.full((size, 2 * free), math.inf)
    parent = np.full((size, 2 * free), -1, dtype=np.int16)
    for i in range(free):
        dp[1 << i, 2 * i:2 * i + 2] = costs[first_state, states[2 * i:2 * i + 2]]
    for mask in range(1, size):
        remaining = (size - 1) ^ mask
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            i = bit.bit_length() - 1
            destinations = [2 * i, 2 * i + 1]
            values = dp[mask, :, None] + costs[states[:, None], states[destinations]]
            predecessors = np.argmin(values, axis=0)
            candidate = values[predecessors, np.arange(2)]
            next_mask = mask | bit
            for direction, destination in enumerate(destinations):
                if candidate[direction] < dp[next_mask, destination]:
                    dp[next_mask, destination] = candidate[direction]
                    parent[next_mask, destination] = predecessors[direction]
    final = dp[-1] + (costs[states, last[0]] + exits[last[0]] if last else exits[states])
    state, mask = int(np.argmin(final)), size - 1
    order = list(last)
    while mask:
        order.append(int(states[state]))
        previous = int(parent[mask, state])
        mask ^= 1 << (state // 2)
        state = previous
    order.append(first_state)
    order.reverse()
    # Retain established tie ordering and avoid floating-point-only changes.
    return (tuple(order) if total(order) < total(baseline) - 1e-9 else baseline), True


def _optimal_directions_for_sequence(sequence, costs_list, entries_list, exits_list):
    """Exact O(n) DP for the optimal forward/reverse orientation of a fixed path order."""
    n = len(sequence)
    if n == 0:
        return (), 0.0
    s0 = sequence[0] * 2
    dp0 = entries_list[s0]
    dp1 = entries_list[s0 + 1]
    p0 = [0] * n
    p1 = [0] * n
    prev_u = s0
    for pos in range(1, n):
        v = sequence[pos] * 2
        row0 = costs_list[prev_u]
        row1 = costs_list[prev_u + 1]
        c00 = dp0 + row0[v]
        c10 = dp1 + row1[v]
        if c10 + 1e-12 < c00:
            ndp0 = c10
            p0[pos] = 1
        else:
            ndp0 = c00
            p0[pos] = 0
        c01 = dp0 + row0[v + 1]
        c11 = dp1 + row1[v + 1]
        if c11 + 1e-12 < c01:
            ndp1 = c11
            p1[pos] = 1
        else:
            ndp1 = c01
            p1[pos] = 0
        dp0 = ndp0
        dp1 = ndp1
        prev_u = v
    e0 = dp0 + exits_list[prev_u]
    e1 = dp1 + exits_list[prev_u + 1]
    if e1 + 1e-12 < e0:
        best_d = 1
        total_cost = e1
    else:
        best_d = 0
        total_cost = e0
    dirs = [0] * n
    dirs[-1] = best_d
    for pos in range(n - 1, 0, -1):
        best_d = p1[pos] if best_d else p0[pos]
        dirs[pos - 1] = best_d
    return tuple(sequence[i] * 2 + dirs[i] for i in range(n)), float(total_cost)


@lru_cache(maxsize=32)
def _solve_free_start_cached(count, cost_bytes, entry_bytes, exit_bytes):
    """Globally optimal open TSP over all start paths and orientations."""
    costs = np.frombuffer(cost_bytes, dtype=np.float64).reshape(2 * count, 2 * count)
    entries = np.frombuffer(entry_bytes, dtype=np.float64)
    exits = np.frombuffer(exit_bytes, dtype=np.float64)
    baseline = tuple(2 * i for i in range(count))

    def total(order):
        return float(entries[order[0]] + _cost(order, costs) + exits[order[-1]])

    if count == 0:
        return (), True
    if count == 1:
        c0 = float(entries[0] + exits[0])
        c1 = float(entries[1] + exits[1])
        return ((1,) if c1 + 1e-9 < c0 else (0,)), True

    if count <= _MAX_FREE_START_COURSES:
        size = 1 << count
        dp = np.full((size, 2 * count), math.inf, dtype=np.float64)
        parent = np.full((size, 2 * count), -1, dtype=np.int16)
        states = np.arange(2 * count, dtype=np.int32)
        for i in range(count):
            dp[1 << i, 2 * i : 2 * i + 2] = entries[2 * i : 2 * i + 2]
        for mask in range(1, size):
            remaining = (size - 1) ^ mask
            while remaining:
                bit = remaining & -remaining
                remaining ^= bit
                j = bit.bit_length() - 1
                destinations = (2 * j, 2 * j + 1)
                values = dp[mask, :, None] + costs[:, destinations]
                predecessors = np.argmin(values, axis=0)
                candidate = values[predecessors, (0, 1)]
                next_mask = mask | bit
                for direction, destination in enumerate(destinations):
                    if candidate[direction] < dp[next_mask, destination]:
                        dp[next_mask, destination] = candidate[direction]
                        parent[next_mask, destination] = predecessors[direction]
        final = dp[-1] + exits[states]
        state = int(np.argmin(final))
        mask = size - 1
        order = []
        while mask:
            order.append(state)
            previous = int(parent[mask, state])
            mask ^= 1 << (state // 2)
            state = previous
        order.reverse()
        best_order = tuple(order)
        return (best_order if total(best_order) < total(baseline) - 1e-9 else baseline), True

    # Fast pure-Python multi-start nearest-neighbour + 2-opt on the best seed.
    costs_list = costs.tolist()
    entries_list = entries.tolist()
    exits_list = exits.tolist()
    best_seq = list(range(count))
    best_order, best_cost = _optimal_directions_for_sequence(best_seq, costs_list, entries_list, exits_list)
    base_cost = total(baseline)
    if base_cost <= best_cost:
        best_order, best_cost = baseline, base_cost

    start_candidates = sorted(range(2 * count), key=lambda s: (entries_list[s], s))[: min(6, 2 * count)]
    for first_state in start_candidates:
        seq = [first_state // 2]
        last_state = first_state
        remaining = set(range(count)) - {first_state // 2}
        while remaining:
            row = costs_list[last_state]
            best_ns = -1
            best_d = math.inf
            for i in remaining:
                s0 = i * 2
                d0 = row[s0]
                if d0 < best_d:
                    best_d = d0
                    best_ns = s0
                d1 = row[s0 + 1]
                if d1 < best_d:
                    best_d = d1
                    best_ns = s0 + 1
            seq.append(best_ns // 2)
            remaining.remove(best_ns // 2)
            last_state = best_ns
        cand_order, cand_cost = _optimal_directions_for_sequence(seq, costs_list, entries_list, exits_list)
        if cand_cost + 1e-9 < best_cost:
            best_seq = seq
            best_order = cand_order
            best_cost = cand_cost

    if count <= 64:
        improved = True
        passes = 0
        seq = list(best_seq)
        while improved and passes < 3:
            improved = False
            passes += 1
            for i in range(count - 1):
                for j in range(i + 2, count + 1):
                    trial = seq[:i] + seq[i:j][::-1] + seq[j:]
                    t_order, t_cost = _optimal_directions_for_sequence(trial, costs_list, entries_list, exits_list)
                    if t_cost + 1e-6 < best_cost:
                        seq = trial
                        best_order = t_order
                        best_cost = t_cost
                        improved = True
                        break
                if improved:
                    break
    return (best_order if best_cost < base_cost - 1e-9 else baseline), False


def optimize_block(
    paths,
    router,
    *,
    entry=None,
    exit=None,
    allow_any_start=False,
    entry_costs=None,
):
    """Optimize safe travel; an explicit entry enables side-boundary starts.

    When ``allow_any_start`` is False (legacy contract), the entry requirement
    precedes travel minimization: find the endpoints nearest the four boundary
    corners, then choose the one nearest the actual entry by safe 3-D route
    length.  When ``allow_any_start`` is True (minimum-travel mode), all
    2 * count start states participate directly in the global Held-Karp DP
    (or multi-start 2-opt for large blocks) so inter-layer and resin-to-fiber
    transitions enter at the truly closest endpoint.
    """
    count = len(paths)
    if count == 0:
        return [(i, False) for i in range(count)], {"optimal": True, "before_mm": 0., "after_mm": 0., "entry_mm": 0., "exit_mm": 0.}
    costs = np.full((2 * count, 2 * count), math.inf)
    for i, first in enumerate(paths):
        f_end = first[-1]
        f_start = first[0]
        for j, second in enumerate(paths):
            if i == j:
                continue
            s_start = second[0]
            s_end = second[-1]
            costs[2 * i, 2 * j] = router.distance(f_end, s_start)
            costs[2 * i, 2 * j + 1] = router.distance(f_end, s_end)
            costs[2 * i + 1, 2 * j] = router.distance(f_start, s_start)
            costs[2 * i + 1, 2 * j + 1] = router.distance(f_start, s_end)
    if entry_costs is not None:
        entries = np.asarray(entry_costs, dtype=np.float64)
        if entries.shape != (2 * count,) or not np.all(np.isfinite(entries)):
            raise ValueError("entry_costs must be a finite array of length 2 * len(paths)")
    else:
        entries = np.zeros(2 * count, dtype=np.float64)
        if entry is not None:
            for i, path in enumerate(paths):
                entries[2 * i] = router.distance(entry, path[0])
                entries[2 * i + 1] = router.distance(entry, path[-1])
    exits = np.zeros(2 * count, dtype=np.float64)
    if exit is not None:
        for i, path in enumerate(paths):
            exits[2 * i] = router.distance(path[-1], exit)
            exits[2 * i + 1] = router.distance(path[0], exit)

    if allow_any_start:
        order, exact = _solve_free_start_cached(
            count,
            costs.tobytes(),
            entries.tobytes(),
            exits.tobytes(),
        )
        constraints = "unrestricted minimum-travel entry; safe boundary network; process exit included"
    else:
        first_state = 0
        if entry is not None:
            left, lower, right, upper = router.bounds
            candidates = set()
            for corner_xy in ((left, lower), (right, lower), (right, upper), (left, upper)):
                corner = router.pose_at(np.asarray(corner_xy))
                distances = np.asarray([
                    router.distance(corner, p[-1 if d else 0])
                    for p in paths for d in (0, 1)
                ])
                candidates.update(np.flatnonzero(distances <= distances.min() + _EPS).tolist())
            first_state = min(candidates, key=lambda state: (entries[state], state))
        order, exact = _solve_cached(count, costs.tobytes(), first_state, exits.tobytes(), entry is None)
        constraints = (
            "nearest reachable corner-adjacent endpoint; safe boundary network; process exit included"
            if entry is not None
            else "fixed first/last course and direction; safe boundary network"
        )

    def total(visits):
        return entries[visits[0]] + _cost(visits, costs) + exits[visits[-1]]

    return [(state // 2, bool(state % 2)) for state in order], {
        "optimal": exact,
        "method": "exact_dynamic_programming" if exact else "bounded_nearest_neighbour",
        "constraints": constraints,
        "course_count": count,
        "before_mm": float(total(tuple(2 * i for i in range(count)))),
        "after_mm": float(total(order)),
        "entry_mm": float(entries[order[0]]),
        "exit_mm": float(exits[order[-1]]),
    }
