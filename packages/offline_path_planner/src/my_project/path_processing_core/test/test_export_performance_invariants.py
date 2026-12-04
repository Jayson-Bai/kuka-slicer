from __future__ import annotations

import json
import math

import numpy as np

from path_processing_core.npz_exporter import export_npz
from path_processing_core.kuka_orientation import _normalize
from path_processing_core.polynomial_interpolator import (
    _arc_length_map_sample_count,
    _basis_funs,
    _make_open_uniform_knots,
)
from path_processing_core.types import MoveCommand, Position


def test_default_export_keeps_one_final_marker_per_path(tmp_path) -> None:
    """The O(1) marker index must preserve the consumer-visible path contract."""

    p0 = Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    p1 = Position(4.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    p2 = Position(4.0, 3.0, 0.5, 0.0, 0.0, 0.0)
    p3 = Position(0.0, 3.0, 0.5, 0.0, 0.0, 0.0)
    commands = [
        MoveCommand("PRINT", "G1", p0, p1, 4.0, 4.0, 600.0, 1, layer=0, subtype="RESIN"),
        MoveCommand("TRAVEL", "G0", p1, p2, 0.0, 0.0, 600.0, 2, layer=0, subtype="TRAVEL"),
        MoveCommand("PRINT", "G1", p2, p3, 8.0, 4.0, 600.0, 3, layer=0, subtype="RESIN"),
    ]
    output = tmp_path / "marker.npz"

    stats = export_npz(commands, str(output), dt=0.1, chunk_size=1_000)

    assert stats["detailed_sampling_timing"] is False
    with np.load(output, allow_pickle=False) as data:
        path_ids = data["path_id"]
        end_flags = data["path_end_flag"]
        for path_id in np.unique(path_ids[path_ids > 0]):
            indices = np.flatnonzero(path_ids == path_id)
            assert indices.size > 0
            assert end_flags[indices].sum() == 1
            assert end_flags[indices[-1]] == 1


def test_detailed_sampling_timing_remains_available_on_request(tmp_path) -> None:
    p0 = Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    p1 = Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    command = MoveCommand("PRINT", "G1", p0, p1, 1.0, 1.0, 600.0, 1)

    fast_output = tmp_path / "fast.npz"
    timed_output = tmp_path / "timed.npz"
    fast_stats = export_npz([command], str(fast_output), dt=0.1)
    stats = export_npz(
        [command],
        str(timed_output),
        dt=0.1,
        collect_detailed_timing=True,
    )

    assert fast_stats["detailed_sampling_timing"] is False
    assert stats["detailed_sampling_timing"] is True
    with np.load(fast_output, allow_pickle=False) as fast, np.load(
        timed_output, allow_pickle=False
    ) as timed:
        assert set(fast.files) == set(timed.files)
        for key in fast.files:
            assert np.array_equal(fast[key], timed[key])


def test_dense_spline_uses_refined_arc_length_map_budget() -> None:
    """High-density fitted curves need a sufficiently fine physical arc map."""

    assert _arc_length_map_sample_count(19) == 800
    assert _arc_length_map_sample_count(1_191) == 28_584


def test_quaternion_hot_path_keeps_legacy_float_results_exact() -> None:
    quaternion = (
        2.098788675049369,
        2.073554763941045,
        2.972451657445239,
        -2.6559677859980146,
    )
    legacy_norm = math.sqrt(sum(value * value for value in quaternion))
    legacy = tuple(value / legacy_norm for value in quaternion)
    assert _normalize(quaternion) == legacy


def test_unrolled_cubic_basis_matches_generic_operation_order_exactly() -> None:
    knots = _make_open_uniform_knots(11, degree=3)

    def generic(span: int, u: float) -> list[float]:
        values = [0.0] * 4
        values[0] = 1.0
        left = [0.0] * 4
        right = [0.0] * 4
        for degree_step in range(1, 4):
            left[degree_step] = u - knots[span + 1 - degree_step]
            right[degree_step] = knots[span + degree_step] - u
            saved = 0.0
            for basis_index in range(degree_step):
                denominator = (
                    right[basis_index + 1]
                    + left[degree_step - basis_index]
                )
                temporary = (
                    0.0
                    if abs(denominator) < 1e-12
                    else values[basis_index] / denominator
                )
                values[basis_index] = (
                    saved + right[basis_index + 1] * temporary
                )
                saved = left[degree_step - basis_index] * temporary
            values[degree_step] = saved
        return values

    for u in (0.0, 0.125, 0.5, 1.0, 2.75, 5.5, 7.999999999999):
        span = 10 if u == knots[11] else next(
            index for index in range(3, 11) if knots[index] <= u < knots[index + 1]
        )
        assert _basis_funs(span, u, 3, knots) == generic(span, u)


def test_travel_polyline_stops_at_preserved_interior_waypoints(tmp_path) -> None:
    """Every hard detour vertex gets an explicit stationary RSI frame."""

    p0 = Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    p1 = Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    p2 = Position(1.0, 1.0, 0.5, 0.0, 0.0, 0.0)
    p3 = Position(2.0, 1.0, 0.5, 0.0, 0.0, 0.0)
    commands = [
        MoveCommand("TRAVEL", "G0", p0, p1, 0.0, 0.0, 1200.0, 1, layer=0, subtype="TRAVEL"),
        MoveCommand("TRAVEL", "G0", p1, p2, 0.0, 0.0, 1200.0, 2, layer=0, subtype="TRAVEL"),
        MoveCommand("TRAVEL", "G0", p2, p3, 0.0, 0.0, 1200.0, 3, layer=0, subtype="TRAVEL"),
    ]
    output = tmp_path / "travel_polyline.npz"

    export_npz(commands, str(output), dt=0.004, chunk_size=1_000)

    with np.load(output, allow_pickle=False) as data:
        path_ids = data["path_id"]
        end_flags = data["path_end_flag"]
        points = np.column_stack((data["x"], data["y"], data["z"]))
    assert np.unique(path_ids[path_ids > 0]).tolist() == [1]
    assert end_flags.sum() == 1
    # Samples stay on the original L-shaped polyline, not a spline shortcut.
    assert np.all(
        np.isclose(points[:, 1], 0.0)
        | np.isclose(points[:, 0], 1.0)
        | np.isclose(points[:, 1], 1.0)
    )
    # At the UI-selected 20 mm/s travel feed and 4 ms RSI period, each step
    # remains below the upper-computer 0.100020 mm limit without post-sampling
    # subdivision.
    assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) <= 0.10002

    for waypoint in (np.array([1.0, 0.0, 0.5]), np.array([1.0, 1.0, 0.5])):
        matches = np.linalg.norm(points - waypoint, axis=1) < 1e-12
        duplicate_starts = np.flatnonzero(matches[:-1] & matches[1:])
        assert duplicate_starts.size == 1
        assert np.linalg.norm(
            points[duplicate_starts[0] + 1] - points[duplicate_starts[0]]
        ) == 0.0

    timing = json.loads(output.with_suffix(".timing.json").read_text(encoding="utf-8"))
    segment = timing["segments"][0]
    assert segment["duration_s"] < 1.0
    assert segment["t_acc_s"] == segment["t_dec_s"]
    assert segment["t_acc_s"] < 2.0


def test_columnar_sampler_matches_iter_sampler_bit_for_bit() -> None:
    from path_processing_core.polynomial_interpolator import (
        sample_global_curve_columns,
        sample_global_curve_iter,
    )
    from path_processing_core.types import GlobalCurveCommand

    cases = [
        GlobalCurveCommand(
            type="PRINT",
            cmd="POLYLINE",
            start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            control_points=[
                Position(4.0, 0.0, 0.5, 0.0, 0.0, 0.0),
                Position(4.0, 3.0, 0.5, 0.0, 0.0, 0.0),
            ],
            e_val=3.5,
            delta_e=3.5,
            feedrate=900.0,
            line=1,
            e_profile=[0.0, 2.0, 3.5],
        ),
        GlobalCurveCommand(
            type="PRINT",
            cmd="POLYLINE",
            start_pos=Position(0.0, 0.0, 0.5, 0.0, 1.5, -1.0),
            control_points=[
                Position(2.0, 1.0, 0.7, 3.0, 4.0, -2.5),
                Position(5.0, 1.5, 1.0, 6.0, 6.0, -4.0),
            ],
            e_val=2.5,
            delta_e=2.5,
            feedrate=900.0,
            line=2,
            e_profile=[0.0, 1.0, 2.5],
        ),
        GlobalCurveCommand(
            type="PRINT",
            cmd="CURVE",
            start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            control_points=[
                Position(3.0, 1.0, 0.5, 0.0, 0.0, 0.0),
            ],
            e_val=1.5,
            delta_e=1.5,
            feedrate=900.0,
            line=3,
        ),
        GlobalCurveCommand(
            type="PRINT",
            cmd="CURVE",
            start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            control_points=[
                Position(
                    float(i * 2.0),
                    math.sin(i * 0.5),
                    0.5 + 0.08 * i,
                    1.2 * i,
                    -0.8 * i,
                    0.5 * i,
                )
                for i in range(1, 8)
            ],
            e_val=8.2,
            delta_e=8.2,
            feedrate=900.0,
            line=4,
        ),
    ]

    for curve in cases:
        pts = list(
            sample_global_curve_iter(
                curve,
                dt=0.02,
                target_velocity=15.0,
                t_acc=0.2,
                t_dec=0.2,
            )
        )
        cols = sample_global_curve_columns(
            curve,
            dt=0.02,
            target_velocity=15.0,
            t_acc=0.2,
            t_dec=0.2,
        )
        assert cols is not None
        xs, ys, zs, aa, bb, cc, es = cols
        assert len(xs) == len(pts)
        np.testing.assert_array_equal(xs, np.array([p.pos.x for p in pts], dtype=np.float64))
        np.testing.assert_array_equal(ys, np.array([p.pos.y for p in pts], dtype=np.float64))
        np.testing.assert_array_equal(zs, np.array([p.pos.z for p in pts], dtype=np.float64))
        np.testing.assert_array_equal(aa, np.array([p.pos.a for p in pts], dtype=np.float64))
        np.testing.assert_array_equal(bb, np.array([p.pos.b for p in pts], dtype=np.float64))
        np.testing.assert_array_equal(cc, np.array([p.pos.c for p in pts], dtype=np.float64))
        np.testing.assert_array_equal(es, np.array([p.e for p in pts], dtype=np.float64))


def test_fast_compressed_npz_writer_is_deterministic_valid_zip_and_bit_exact(tmp_path) -> None:
    import zipfile
    from path_processing_core.npz_exporter import _save_npz_compressed_fast

    rng = np.random.default_rng(12345)
    payload = {
        "x": rng.normal(size=120_000).astype(np.float32),
        "y": rng.normal(size=120_000).astype(np.float32),
        "z": rng.normal(size=120_000).astype(np.float32),
        "seq": np.arange(120_000, dtype=np.int64),
        "meta_label": np.array("deterministic_check"),
    }
    out1 = tmp_path / "fast1.npz"
    out2 = tmp_path / "fast2.npz"
    _save_npz_compressed_fast(str(out1), payload)
    _save_npz_compressed_fast(str(out2), payload)

    assert out1.read_bytes() == out2.read_bytes()
    with zipfile.ZipFile(out1, "r") as zf:
        assert zf.testzip() is None
        assert zf.namelist() == [f"{k}.npy" for k in payload.keys()]
    with np.load(out1, allow_pickle=False) as loaded:
        assert loaded.files == list(payload.keys())
        for k, arr in payload.items():
            assert loaded[k].dtype == arr.dtype
            np.testing.assert_array_equal(loaded[k], arr)


def test_rsi_timing_batch_matches_scalar_clock_bit_for_bit() -> None:
    from path_processing_core.rsi_timing import RsiTimingAccumulator

    scalar = RsiTimingAccumulator(dt=0.004)
    batch = RsiTimingAccumulator(dt=0.004)

    n = 10_000
    scalar_time = np.array(
        [scalar.append_trajectory_time("print") for _ in range(n)],
        dtype=np.float32,
    )
    batch_time = batch.append_trajectory_time_batch("print", n)
    np.testing.assert_array_equal(batch_time, scalar_time)
    assert batch.trajectory_time() == scalar.trajectory_time()
    assert batch.summary() == scalar.summary()

    # Continue with a second category to verify non-zero initial state stepping.
    scalar_travel = np.array(
        [scalar.append_trajectory_time("travel") for _ in range(500)],
        dtype=np.float32,
    )
    batch_travel = batch.append_trajectory_time_batch("travel", 500)
    np.testing.assert_array_equal(batch_travel, scalar_travel)
    assert batch.trajectory_time() == scalar.trajectory_time()
    assert batch.summary() == scalar.summary()
