"""Distance-based resin coasting on final samples, independent of motion planning.

Keep only a trailing window so a stroke may span several fitted curves without
coasting at their internal boundaries. Coordinates, clocks and row schema are
never changed. The exporter carries removed E forward until the next E reset.
"""

from collections import deque
import math


def validate_coasting_distance(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("resin_coast_distance_mm must be finite and >= 0")
    return value


class ResinCoasting:
    """Hold the last L mm; paths <= 2L retain their original extrusion."""

    def __init__(self, distance_mm: float):
        self.distance_mm = validate_coasting_distance(distance_mm)
        self.removed_e = 0.0
        self._tail = deque()
        self._length = 0.0
        self._previous_xyz = None
        self._last_e = None
        self._batch_tail = None  # tuple(cum_s64, x64, y64, z64, e64, cols_dict)

    def push_batch(self, cols: dict, x64, y64, z64, e64):
        """Columnar equivalent of ``push`` yielding ready ``(cols_dict, last_xyzabce)`` chunks."""
        import numpy as np

        n = len(x64)
        if n == 0:
            return
        if self._last_e is not None and float(e64[0]) < self._last_e - 1e-8:
            raise ValueError("resin coasting requires nondecreasing print E")
        if n > 1 and np.any(np.diff(e64) < -1e-8):
            raise ValueError("resin coasting requires nondecreasing print E")

        seg_dists = np.empty(n, dtype=np.float64)
        if self._previous_xyz is None:
            seg_dists[0] = 0.0
        else:
            px, py, pz = self._previous_xyz
            seg_dists[0] = math.dist((px, py, pz), (float(x64[0]), float(y64[0]), float(z64[0])))
        if n > 1:
            dx = np.diff(x64)
            dy = np.diff(y64)
            dz = np.diff(z64)
            seg_dists[1:] = np.sqrt((dx * dx + dy * dy) + dz * dz)
        seg_dists[0] += self._length
        cum_s = np.cumsum(seg_dists)
        self._length = float(cum_s[-1])
        self._previous_xyz = (float(x64[-1]), float(y64[-1]), float(z64[-1]))
        self._last_e = float(e64[-1])

        if self._batch_tail is None:
            t_s, t_x, t_y, t_z, t_e, t_cols = cum_s, x64, y64, z64, e64, cols
        else:
            p_s, p_x, p_y, p_z, p_e, p_cols = self._batch_tail
            t_s = np.concatenate((p_s, cum_s))
            t_x = np.concatenate((p_x, x64))
            t_y = np.concatenate((p_y, y64))
            t_z = np.concatenate((p_z, z64))
            t_e = np.concatenate((p_e, e64))
            t_cols = {k: np.concatenate((p_cols[k], cols[k])) for k in cols}

        if self._length > 2.0 * self.distance_mm and len(t_s) > 1:
            cutoff = self._length - self.distance_mm
            # Keep the last index whose s <= cutoff as tail[0], matching
            # ``while len(tail) > 1 and tail[1][0] <= cutoff``.
            first_gt = int(np.searchsorted(t_s, cutoff, side="right"))
            keep_from = max(0, min(first_gt - 1, len(t_s) - 1))
            if keep_from > 0:
                ready_cols = {k: v[:keep_from] for k, v in t_cols.items()}
                yield ready_cols, (
                    float(t_x[keep_from - 1]),
                    float(t_y[keep_from - 1]),
                    float(t_z[keep_from - 1]),
                    float(t_e[keep_from - 1]),
                )
                t_s = t_s[keep_from:]
                t_x = t_x[keep_from:]
                t_y = t_y[keep_from:]
                t_z = t_z[keep_from:]
                t_e = t_e[keep_from:]
                t_cols = {k: v[keep_from:] for k, v in t_cols.items()}

        self._batch_tail = (t_s, t_x, t_y, t_z, t_e, t_cols)

    def finish_batch(self):
        """Columnar equivalent of ``finish`` yielding remaining ``(cols_dict, last_xyzabce)``."""
        import numpy as np

        if self._batch_tail is None:
            return
        t_s, t_x, t_y, t_z, t_e, t_cols = self._batch_tail
        self._batch_tail = None
        if len(t_s) == 0:
            return
        if self._length <= 2.0 * self.distance_mm or self.distance_mm == 0.0:
            yield t_cols, (
                float(t_x[-1]),
                float(t_y[-1]),
                float(t_z[-1]),
                float(t_e[-1]),
            )
            return
        cutoff = self._length - self.distance_mm
        first_gt = int(np.searchsorted(t_s, cutoff, side="right"))
        left_idx = max(0, min(first_gt - 1, len(t_s) - 2))
        left_s = float(t_s[left_idx])
        right_s = float(t_s[left_idx + 1])
        ratio = (cutoff - left_s) / (right_s - left_s)
        stop_e = float(t_e[left_idx]) + (float(t_e[left_idx + 1]) - float(t_e[left_idx])) * ratio
        self.removed_e = max(0.0, self._last_e - stop_e)
        clamped_e = t_e.copy()
        clamped_e[left_idx:] = np.minimum(clamped_e[left_idx:], stop_e)
        out_cols = dict(t_cols)
        out_cols["e"] = clamped_e.astype(np.float32)
        yield out_cols, (
            float(t_x[-1]),
            float(t_y[-1]),
            float(t_z[-1]),
            float(clamped_e[-1]),
        )

    def push(self, row):
        xyz = (row.x, row.y, row.z)
        if self._previous_xyz is not None:
            self._length += math.dist(self._previous_xyz, xyz)
        if self._last_e is not None and row.e < self._last_e - 1e-8:
            raise ValueError("resin coasting requires nondecreasing print E")
        self._previous_xyz = xyz
        self._last_e = row.e
        self._tail.append((self._length, row))
        if self._length > 2.0 * self.distance_mm:
            cutoff = self._length - self.distance_mm
            # Keep the left interpolation anchor until the true end is known.
            while len(self._tail) > 1 and self._tail[1][0] <= cutoff:
                yield self._tail.popleft()[1]

    def finish(self):
        if self._length <= 2.0 * self.distance_mm or self.distance_mm == 0.0:
            while self._tail:
                yield self._tail.popleft()[1]
            return
        cutoff = self._length - self.distance_mm
        while len(self._tail) > 1 and self._tail[1][0] <= cutoff:
            yield self._tail.popleft()[1]
        left_s, left = self._tail[0]
        right_s, right = self._tail[1]
        ratio = (cutoff - left_s) / (right_s - left_s)
        stop_e = left.e + (right.e - left.e) * ratio
        self.removed_e = max(0.0, self._last_e - stop_e)
        while self._tail:
            _, row = self._tail.popleft()
            row.e = min(row.e, stop_e)
            yield row
