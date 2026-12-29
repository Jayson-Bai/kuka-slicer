import math

import numpy as np
import pytest

from path_processing_core.bspline_approximation import GlobalSplinePlanner, _generate_fitting_points
from path_processing_core.polynomial_interpolator import (
    _build_orientation_tangents,
    _sample_kuka_orientation,
    sample_global_curve_iter,
)
from path_processing_core.types import MoveCommand, Position


def _move(index, start, end):
    return MoveCommand(
        type="PRINT",
        cmd="G1",
        start_pos=start,
        pos=end,
        e_val=float(index + 1),
        delta_e=1.0,
        feedrate=600.0,
        line=index + 1,
    )


def _max_quaternion_angular_speed(samples, dt):
    from path_processing_core.kuka_orientation import kuka_abc_to_quaternion

    quaternions = [
        kuka_abc_to_quaternion(sample.pos.a, sample.pos.b, sample.pos.c)
        for sample in samples
    ]
    steps = []
    for left, right in zip(quaternions, quaternions[1:]):
        dot = min(1.0, max(-1.0, abs(sum(a * b for a, b in zip(left, right)))))
        steps.append(math.degrees(2.0 * math.acos(dot)) / dt)
    return max(steps, default=0.0)


def _max_angular_speed_change(samples, dt):
    from path_processing_core.kuka_orientation import kuka_abc_to_quaternion

    quaternions = [
        kuka_abc_to_quaternion(sample.pos.a, sample.pos.b, sample.pos.c)
        for sample in samples
    ]
    speeds = [
        _quaternion_distance_deg(left, right) / dt
        for left, right in zip(quaternions, quaternions[1:])
    ]
    return max(
        (abs(right - left) for left, right in zip(speeds, speeds[1:])),
        default=0.0,
    )


def _quaternion_distance_deg(left, right):
    dot = min(1.0, max(-1.0, abs(sum(a * b for a, b in zip(left, right)))))
    return math.degrees(2.0 * math.acos(dot))


def test_global_bspline_keeps_middle_kuka_orientation_when_endpoints_match():
    points = [
        Position(float(index), 0.0, 0.5, 0.0, 20.0 * math.sin(math.pi * index / 8.0), 0.0)
        for index in range(9)
    ]
    curve = GlobalSplinePlanner().fit_global_curve(
        [_move(index, points[index], points[index + 1]) for index in range(8)],
        density=1,
    )

    assert curve is not None
    assert curve.orientation_parameters is not None
    assert curve.orientation_quaternions is not None

    samples = list(sample_global_curve_iter(curve, dt=0.1, target_velocity=10.0, t_acc=0.0, t_dec=0.0))

    assert max(sample.pos.b for sample in samples) > 12.0
    assert samples[0].pos.b == pytest.approx(0.0, abs=1e-8)
    assert samples[-1].pos.b == pytest.approx(0.0, abs=1e-8)


def test_local_quaternion_curve_has_continuous_speed_at_orientation_knots():
    from path_processing_core.kuka_orientation import kuka_abc_to_quaternion

    parameters = [0.0, 0.5, 1.0]
    quaternions = [
        kuka_abc_to_quaternion(0.0, value, 0.0)
        for value in (0.0, 30.0, 10.0)
    ]
    tangents = _build_orientation_tangents(quaternions)
    epsilon = 1e-5
    center = _sample_kuka_orientation(
        0.5, parameters, quaternions, tangents
    )
    before = _sample_kuka_orientation(
        0.5 - epsilon, parameters, quaternions, tangents
    )
    after = _sample_kuka_orientation(
        0.5 + epsilon, parameters, quaternions, tangents
    )

    left_speed = _quaternion_distance_deg(before, center) / epsilon
    right_speed = _quaternion_distance_deg(center, after) / epsilon
    assert left_speed == pytest.approx(right_speed, rel=2e-3)


def test_corner_retreat_points_slerp_kuka_orientation_instead_of_copying_the_corner():
    points = [
        Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        Position(10.0, 0.0, 0.5, 0.0, 20.0, 0.0),
        Position(10.0, 10.0, 0.5, 0.0, 0.0, 0.0),
    ]
    fitted = _generate_fitting_points(
        [_move(index, points[index], points[index + 1]) for index in range(2)],
        angle_threshold_deg=10.0,
        corner_retreat_ratio=0.2,
    )

    assert fitted[1].b == pytest.approx(16.0)
    assert fitted[3].b == pytest.approx(16.0)


def test_zero_xyz_kuka_orientation_change_is_expanded_to_continuous_rsi_samples():
    start = Position(10.0, 20.0, 0.5, 0.0, 0.0, 0.0)
    end = Position(10.0, 20.0, 0.5, 0.0, 2.0, 0.0)
    # A two-point move cannot be globally fitted, so exercise Core's existing
    # linear fallback representation of this in-place rotation.
    from path_processing_core.types import GlobalCurveCommand
    curve = GlobalCurveCommand(
        type="TRAVEL", cmd="SPLINE", start_pos=start,
        control_points=[end, end, end], e_val=0.0, delta_e=0.0,
        feedrate=600.0, line=1,
    )
    samples = list(sample_global_curve_iter(curve, dt=0.004))

    assert len(samples) > 2
    assert samples[0].pos.b == pytest.approx(0.0)
    assert samples[-1].pos.b == pytest.approx(2.0)
    assert max(abs(right.pos.b - left.pos.b) for left, right in zip(samples, samples[1:])) < 0.101


def test_orientation_only_move_obeys_requested_tcp_orientation_speed():
    from path_processing_core.types import GlobalCurveCommand

    start = Position(10.0, 20.0, 0.5, 179.0, 0.0, 0.0)
    end = Position(10.0, 20.0, 0.5, -179.0, 0.0, 0.0)
    curve = GlobalCurveCommand(
        type="TRAVEL", cmd="SPLINE", start_pos=start,
        control_points=[end, end, end], e_val=0.0, delta_e=0.0,
        feedrate=600.0, line=1,
    )

    samples = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            max_angular_speed_deg_s=10.0,
        )
    )

    assert _max_quaternion_angular_speed(samples, 0.004) <= 10.0 + 1e-5
    assert len(samples) < 200


def test_polyline_curvature_retimes_xyz_abc_and_e_together():
    from path_processing_core.types import GlobalCurveCommand

    curve = GlobalCurveCommand(
        type="PRINT",
        cmd="POLYLINE",
        start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        control_points=[
            Position(5.0, 0.0, 0.5, 0.0, 45.0, 0.0),
            Position(10.0, 0.0, 0.5, 0.0, 90.0, 0.0),
        ],
        e_val=10.0,
        delta_e=10.0,
        feedrate=1200.0,
        line=1,
        e_profile=[0.0, 5.0, 10.0],
    )

    unrestricted = list(
        sample_global_curve_iter(
            curve, dt=0.004, target_velocity=20.0, t_acc=0.0, t_dec=0.0,
        )
    )
    limited = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            target_velocity=20.0,
            t_acc=0.0,
            t_dec=0.0,
            max_angular_speed_deg_s=25.0,
        )
    )

    assert len(limited) > len(unrestricted)
    assert _max_quaternion_angular_speed(limited, 0.004) <= 25.0 + 1e-4
    assert limited[-1].pos.x == pytest.approx(10.0)
    assert limited[-1].pos.b == pytest.approx(90.0)
    assert limited[-1].e == pytest.approx(10.0)


def test_travel_polyline_restarts_xyz_and_orientation_from_zero_at_waypoint():
    from path_processing_core.types import GlobalCurveCommand

    waypoint = Position(5.0, 0.0, 0.5, 0.0, 15.0, 0.0)
    curve = GlobalCurveCommand(
        type="TRAVEL",
        cmd="POLYLINE",
        start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        control_points=[
            waypoint,
            Position(5.0, 5.0, 0.5, 0.0, -20.0, 0.0),
        ],
        e_val=0.0,
        delta_e=0.0,
        feedrate=1200.0,
        line=1,
    )

    samples = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            target_velocity=20.0,
            t_acc=0.25,
            t_dec=0.25,
            max_angular_speed_deg_s=25.0,
        )
    )
    xyz = np.array(
        [[sample.pos.x, sample.pos.y, sample.pos.z] for sample in samples]
    )
    waypoint_rows = np.flatnonzero(
        np.linalg.norm(xyz - np.array([5.0, 0.0, 0.5]), axis=1) < 1e-12
    )

    assert waypoint_rows.size == 2
    assert waypoint_rows[1] == waypoint_rows[0] + 1
    left, right = waypoint_rows
    assert xyz[right].tolist() == pytest.approx(xyz[left].tolist())
    assert samples[right].pos.b == pytest.approx(samples[left].pos.b)
    assert _max_quaternion_angular_speed(samples, 0.004) <= 25.0 + 1e-4


def test_bspline_surface_orientation_retimes_only_when_limit_requires_it():
    points = [
        Position(float(index), 0.0, 0.5, 0.0, 30.0 * math.sin(math.pi * index / 8.0), 0.0)
        for index in range(9)
    ]
    curve = GlobalSplinePlanner().fit_global_curve(
        [_move(index, points[index], points[index + 1]) for index in range(8)],
        density=1,
    )

    limited = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            target_velocity=20.0,
            t_acc=0.2,
            t_dec=0.2,
            max_angular_speed_deg_s=30.0,
        )
    )

    assert _max_quaternion_angular_speed(limited, 0.004) <= 30.0 + 0.05
    assert limited[-1].e == pytest.approx(curve.e_val)


def test_curvature_speed_limit_uses_existing_ramp_as_lookahead_envelope():
    points = [
        Position(float(index), 0.0, 0.5, 0.0, 30.0 * math.sin(math.pi * index / 8.0), 0.0)
        for index in range(9)
    ]
    curve = GlobalSplinePlanner().fit_global_curve(
        [_move(index, points[index], points[index + 1]) for index in range(8)],
        density=1,
    )
    abrupt = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            target_velocity=20.0,
            t_acc=0.0,
            t_dec=0.0,
            max_angular_speed_deg_s=25.0,
        )
    )
    smoothed = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            target_velocity=20.0,
            t_acc=0.2,
            t_dec=0.2,
            max_angular_speed_deg_s=25.0,
        )
    )

    assert _max_angular_speed_change(smoothed, 0.004) < _max_angular_speed_change(
        abrupt, 0.004
    )
    assert _max_quaternion_angular_speed(smoothed, 0.004) <= 25.0 + 0.05


def test_exporter_aligns_abc_between_adjacent_moves_in_the_same_buffer(tmp_path):
    from path_processing_core.npz_exporter import export_npz

    p0 = Position(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    p1 = Position(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    discontinuous_start = Position(0.0, 0.0, 1.0, 0.0, 10.0, 0.0)
    p2 = Position(5.0, 0.0, 1.0, 0.0, 10.0, 0.0)
    output = tmp_path / "core.npz"

    export_npz(
        [_move(0, p0, p1), _move(1, discontinuous_start, p2)],
        str(output), dt=0.02,
    )

    with np.load(output, allow_pickle=False) as data:
        b = data["b"]
    assert np.max(np.abs(np.diff(b))) < 1.0


def test_exporter_rejects_pose_unaware_tool_offset_for_xyzabc_path(tmp_path):
    from path_processing_core.npz_exporter import export_npz

    output = tmp_path / "forbidden_direct_offset.npz"
    command = _move(
        0,
        Position(0.0, 0.0, 1.0, 0.0, 12.0, -8.0),
        Position(5.0, 0.0, 1.0, 0.0, 12.0, -8.0),
    )

    with pytest.raises(ValueError, match="zero-offset base NPZ"):
        export_npz(
            [command],
            str(output),
            dt=0.004,
            tool_offset=(-0.34, -1.24, 3.2),
        )

    assert not output.exists()


def test_nonuniform_knots_and_tilt_plateau_have_no_overshoot_or_spike():
    from path_processing_core.kuka_orientation import kuka_abc_to_quaternion, quaternion_to_kuka_abc
    from path_processing_core.polynomial_interpolator import sample_global_curve_columns

    # Uneven knot spacing (2.0 mm -> 0.1 mm -> 2.0 mm) entering a flat 24-deg tilt plateau.
    parameters = [0.0, 0.45, 0.48, 0.75, 1.0]
    b_targets = [0.0, 22.0, 24.0, 24.0, 24.0]
    quaternions = [kuka_abc_to_quaternion(0.0, val, 0.0) for val in b_targets]
    tangents = _build_orientation_tangents(quaternions, parameters)

    # Monotone shape preservation: B must NEVER overshoot above 24.0 deg or dip backward.
    sampled_b = []
    for u in np.linspace(0.0, 1.0, 401):
        q = _sample_kuka_orientation(float(u), parameters, quaternions, tangents, normalized_inputs=True)
        _, b_val, _ = quaternion_to_kuka_abc(q)
        sampled_b.append(b_val)
    sampled_b_arr = np.asarray(sampled_b, dtype=np.float64)
    assert float(np.max(sampled_b_arr)) <= 24.0 + 1e-6
    assert float(np.min(np.diff(sampled_b_arr))) >= -1e-6

    # Dense 4 ms B-spline sampling must preserve exact endpoints and stay free of > 500 deg/s^2 spikes
    # while keeping iter and columns outputs bit-for-bit identical.
    pts = [
        Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        Position(4.0, 0.0, 1.5, 0.0, 12.0, 0.0),
        Position(8.0, 0.0, 2.8, 0.0, 24.0, 0.0),
        Position(8.2, 0.2, 2.8, 0.0, 24.0, 0.0),
        Position(8.2, 5.0, 2.8, 0.0, 24.0, 0.0),
        Position(8.2, 10.0, 2.8, 0.0, 24.0, 0.0),
    ]
    curve = GlobalSplinePlanner().fit_global_curve(
        [_move(idx, pts[idx], pts[idx + 1]) for idx in range(len(pts) - 1)],
        density=2,
    )
    assert curve is not None
    cols = sample_global_curve_columns(
        curve, dt=0.004, target_velocity=10.0, t_acc=0.2, t_dec=0.2, max_angular_speed_deg_s=25.0
    )
    iter_samples = list(
        sample_global_curve_iter(
            curve, dt=0.004, target_velocity=10.0, t_acc=0.2, t_dec=0.2, max_angular_speed_deg_s=25.0
        )
    )
    b_col = cols[4]
    b_iter = np.array([s.pos.b for s in iter_samples], dtype=np.float64)
    np.testing.assert_allclose(b_col, b_iter, atol=1e-9)
    assert b_col[0] == pytest.approx(0.0, abs=1e-9)
    assert b_col[-1] == pytest.approx(24.0, abs=1e-9)
    assert float(np.max(b_col)) <= 24.05
    wb = np.diff(b_col) / 0.004
    ab = np.diff(wb) / 0.004
    assert float(np.max(np.abs(ab))) < 650.0


def test_batch_quaternion_helpers_match_scalar_reference_including_360_unwrap():
    from path_processing_core.kuka_orientation import (
        kuka_abc_to_quaternion,
        kuka_abc_to_quaternion_batch,
        normalize_quaternions_batch,
        quaternion_angle_deg_batch,
        quaternion_from_rotation_vector,
        quaternion_from_rotation_vector_batch,
        quaternion_multiply,
        quaternion_multiply_batch,
        quaternion_slerp_normalized,
        quaternion_slerp_normalized_batch,
        quaternion_to_kuka_abc,
        quaternion_to_kuka_abc_batch,
        rotation_vector_from_quaternion,
        rotation_vector_from_quaternion_batch,
    )
    from path_processing_core.polynomial_interpolator import _quaternion_angle_deg

    rng = np.random.default_rng(2026)
    # Include smooth crossings across A = +/-180 deg and C = +/-180 deg.
    n = 120
    a_seq = np.linspace(170.0, 195.0, n)
    b_seq = 25.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, n))
    c_seq = np.linspace(-172.0, -192.0, n)

    q_batch = kuka_abc_to_quaternion_batch(a_seq, b_seq, c_seq)
    q_scalar = np.array(
        [kuka_abc_to_quaternion(float(a), float(b), float(c)) for a, b, c in zip(a_seq, b_seq, c_seq)],
        dtype=np.float64,
    )
    np.testing.assert_allclose(q_batch, q_scalar, rtol=0.0, atol=1e-15)

    # Exact 4-term compensated angle match even for tiny near-zero steps (dot ~ 1 - eps).
    q_tiny = normalize_quaternions_batch(q_batch + rng.normal(0.0, 1e-7, q_batch.shape))
    ang_batch = quaternion_angle_deg_batch(q_batch, q_tiny)
    ang_scalar = np.array(
        [_quaternion_angle_deg(tuple(l), tuple(r)) for l, r in zip(q_batch.tolist(), q_tiny.tolist())],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(ang_batch, ang_scalar)

    # Sequential unwrap across +/-180 deg matches scalar loop.
    near0 = (float(a_seq[0]), float(b_seq[0]), float(c_seq[0]))
    a_b, b_b, c_b = quaternion_to_kuka_abc_batch(q_batch, near_deg=near0, sequential_unwrap=True)
    prev = near0
    a_s, b_s, c_s = [], [], []
    for row in q_scalar.tolist():
        pa, pb, pc = quaternion_to_kuka_abc(tuple(row), near_deg=prev)
        prev = (pa, pb, pc)
        a_s.append(pa)
        b_s.append(pb)
        c_s.append(pc)
    np.testing.assert_allclose(a_b, a_s, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(b_b, b_s, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(c_b, c_s, rtol=0.0, atol=1e-12)

    # Multiply, exp/log, and SLERP batch vs scalar equivalence.
    q_rhs = kuka_abc_to_quaternion_batch(a_seq[::-1], -b_seq, c_seq[::-1])
    mul_b = quaternion_multiply_batch(q_batch, q_rhs)
    mul_s = np.array(
        [quaternion_multiply(tuple(l), tuple(r)) for l, r in zip(q_batch.tolist(), q_rhs.tolist())],
        dtype=np.float64,
    )
    np.testing.assert_allclose(mul_b, mul_s, rtol=0.0, atol=1e-15)

    rvec_b = rotation_vector_from_quaternion_batch(mul_b)
    rvec_s = np.array([rotation_vector_from_quaternion(tuple(r)) for r in mul_s.tolist()], dtype=np.float64)
    np.testing.assert_allclose(rvec_b, rvec_s, rtol=0.0, atol=1e-14)

    qexp_b = quaternion_from_rotation_vector_batch(rvec_b)
    qexp_s = np.array([quaternion_from_rotation_vector(tuple(v)) for v in rvec_s.tolist()], dtype=np.float64)
    np.testing.assert_allclose(qexp_b, qexp_s, rtol=0.0, atol=1e-15)

    ts = np.linspace(0.0, 1.0, n)
    sl_b = quaternion_slerp_normalized_batch(q_batch, q_rhs, ts)
    sl_s = np.array(
        [quaternion_slerp_normalized(tuple(l), tuple(r), float(t)) for l, r, t in zip(q_batch.tolist(), q_rhs.tolist(), ts)],
        dtype=np.float64,
    )
    np.testing.assert_allclose(sl_b, sl_s, rtol=0.0, atol=1e-14)


def test_sparse_bspline_approximation_and_centripetal_match_dense_reference():
    from path_processing_core.bspline import bspline_curve as bc
    from path_processing_core.bspline import parameter_selection as ps

    t = np.linspace(0.0, 2.0 * math.pi, 180)
    D = np.vstack((20.0 * t, 8.0 * np.sin(t), 1.5 * np.cos(2.0 * t)))
    N = D.shape[1]
    H = 36
    k = 3

    param = ps.centripetal(N, D)
    # Independent scalar centripetal reference
    ref_p = np.zeros(N, dtype=np.float64)
    for i in range(1, N):
        d = math.sqrt(sum((float(D[j, i]) - float(D[j, i - 1])) ** 2 for j in range(3)))
        ref_p[i] = ref_p[i - 1] + d ** 0.5
    ref_p[1:] /= ref_p[-1]
    np.testing.assert_allclose(param, ref_p, rtol=0.0, atol=1e-14)

    chord = ps.chord_length(N, D)
    ref_c = np.zeros(N, dtype=np.float64)
    for i in range(1, N):
        ref_c[i] = ref_c[i - 1] + math.sqrt(sum((float(D[j, i]) - float(D[j, i - 1])) ** 2 for j in range(3)))
    ref_c[1:] /= ref_c[-1]
    np.testing.assert_allclose(chord, ref_c, rtol=0.0, atol=1e-14)

    # Open uniform knot vector matching GlobalSplinePlanner
    num_int = H - (k + 1)
    knot = [0.0] * (k + 1) + [(i + 1) / (num_int + 1) for i in range(num_int)] + [1.0] * (k + 1)
    ctrl_sparse = np.asarray(bc.curve_approximation(D, N, H, k, param, knot), dtype=np.float64)

    # Dense least-squares reference via numpy.linalg.lstsq
    from scipy.interpolate import BSpline

    basis = BSpline.design_matrix(param[1:-1], np.asarray(knot, dtype=np.float64), k).toarray()
    A_dense = basis[:, 1:-1]
    B_dense = D[:, 1:-1].T - basis[:, 0:1] * D[:, 0:1].T - basis[:, -1:] * D[:, -1:].T
    inner_ref = np.linalg.lstsq(A_dense, B_dense, rcond=None)[0].T
    ctrl_ref = np.hstack((D[:, 0:1], inner_ref, D[:, -1:]))
    np.testing.assert_allclose(ctrl_sparse, ctrl_ref, rtol=0.0, atol=1e-10)


