"""Lightweight timing metadata for the RSI trajectory stream.

The accumulator models only rows consumed by RSI. Event rows are retained in
the NPZ for control semantics, but do not advance the planned motion clock.
"""

from __future__ import annotations


class RsiTimingAccumulator:
    """Accumulate the planned time represented by exported trajectory rows."""

    _CATEGORIES = ("print", "travel", "wait", "cut")

    def __init__(self, dt: float):
        if dt <= 0.0:
            raise ValueError("dt must be > 0")
        self.dt = float(dt)
        self._time_s = 0.0
        self.trajectory_rows = 0
        self.event_rows_ignored = 0
        self.event_counts = {}
        self.event_records = []
        self._category_time_s = {name: 0.0 for name in self._CATEGORIES}
        self.segments = []
        self._open_segment = None

    def append_trajectory_time(self, category: str = "print") -> float:
        """Record one RSI trajectory row and return its cumulative timestamp."""
        if category not in self._category_time_s:
            raise ValueError(f"unsupported timing category: {category}")
        value = self._time_s
        if self.trajectory_rows:
            self._time_s += self.dt
            self._category_time_s[category] += self.dt
            value = self._time_s
        self.trajectory_rows += 1
        return value

    def append_trajectory_time_batch(self, category: str, count: int):
        """Record ``count`` consecutive RSI trajectory rows with exact float64 stepping."""
        import numpy as np

        if category not in self._category_time_s:
            raise ValueError(f"unsupported timing category: {category}")
        if count <= 0:
            return np.empty(0, dtype=np.float32)
        dt = self.dt
        steps = np.full(count, dt, dtype=np.float64)
        if self.trajectory_rows == 0:
            steps[0] = self._time_s
            advancing = count - 1
        else:
            steps[0] = self._time_s + dt
            advancing = count
        times64 = np.cumsum(steps)
        self._time_s = float(times64[-1])
        if advancing > 0:
            cat_steps = np.full(advancing, dt, dtype=np.float64)
            cat_steps[0] = self._category_time_s[category] + dt
            self._category_time_s[category] = float(np.cumsum(cat_steps)[-1])
        self.trajectory_rows += count
        return times64.astype(np.float32)

    def append_event_time(
        self, event_type: str = "", payload: str = "", trigger_seq: int = -1,
    ) -> float:
        """Return the current timestamp for a non-time-consuming event row."""
        self.event_rows_ignored += 1
        if event_type:
            self.event_counts[event_type] = self.event_counts.get(event_type, 0) + 1
            self.event_records.append(
                (event_type, str(payload), int(trigger_seq), self._time_s)
            )
        return self._time_s

    def cut_sync_waits(self, firmware_time_s: float) -> list[dict]:
        """Budget only the CUT time remaining at its first blocking sync."""
        pending_cut = None
        waits = []
        for event_type, payload, trigger_seq, event_time_s in self.event_records:
            if event_type == "cut" and "sync_v1:2" in payload.split():
                if pending_cut is not None:
                    raise ValueError("CUT is missing its first extrude_sync")
                pending_cut = event_time_s
            elif event_type == "extrude_sync" and pending_cut is not None:
                overlap_s = max(0.0, event_time_s - pending_cut)
                waits.append({
                    "trigger_seq": trigger_seq,
                    "overlap_s": overlap_s,
                    "planned_wait_s": max(0.0, float(firmware_time_s) - overlap_s),
                })
                pending_cut = None
        if pending_cut is not None:
            raise ValueError("CUT is missing its first extrude_sync")
        return waits

    def trajectory_time(self) -> float:
        return self._time_s

    def start_segment(self, *, path_id: int, move_type: str, start_seq: int) -> None:
        if self._open_segment is not None:
            raise ValueError("cannot start a nested timing segment")
        self._open_segment = {
            "path_id": int(path_id),
            "move_type": str(move_type),
            "start_seq": int(start_seq),
            "start_time_s": self._time_s,
        }

    def finish_segment(
        self,
        *,
        t_acc_s: float,
        t_flat_s: float,
        t_dec_s: float,
        end_seq: int,
    ) -> None:
        if self._open_segment is None:
            raise ValueError("cannot finish a timing segment that is not open")
        segment = self._open_segment
        duration_s = max(0.0, self._time_s - segment.pop("start_time_s"))
        self.segments.append({
            "path_id": segment["path_id"],
            "move_type": segment["move_type"],
            "start_seq": segment["start_seq"],
            "end_seq": int(end_seq),
            "duration_s": duration_s,
            "t_acc_s": float(t_acc_s),
            "t_flat_s": float(t_flat_s),
            "t_dec_s": float(t_dec_s),
        })
        self._open_segment = None

    def summary(self) -> dict:
        """Return JSON-ready timing metadata for the exported NPZ."""
        tool_changes = (
            self.event_counts.get("tool_change_cf", 0)
            + self.event_counts.get("tool_change_resin", 0)
        )
        unquantified = sum(
            self.event_counts.get(name, 0)
            for name in (
                "heat_cf",
                "heat_resin",
                "pause_material_change",
            )
        )
        return {
            "format": "rsi_print_timing",
            "version": 2,
            "sample_period_s": self.dt,
            "total_planned_time_s": self._time_s,
            "trajectory_rows": self.trajectory_rows,
            "event_rows_ignored": self.event_rows_ignored,
            "trajectory_time_breakdown_s": dict(self._category_time_s),
            "event_counts": dict(self.event_counts),
            "planned_print_motion_time_s": self._category_time_s["print"],
            "planned_travel_time_s": self._category_time_s["travel"],
            "planned_wait_time_s": self._category_time_s["wait"],
            "planned_cut_time_s": self._category_time_s["cut"],
            "planned_cut_count": self.event_counts.get("cut", 0),
            "planned_tool_change_count": tool_changes,
            "planned_unquantified_event_count": unquantified,
            "segments": list(self.segments),
        }
