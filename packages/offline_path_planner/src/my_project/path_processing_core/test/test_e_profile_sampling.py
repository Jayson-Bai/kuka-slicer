import pytest

from path_processing_core.bspline_approximation import GlobalSplinePlanner
from path_processing_core.polynomial_interpolator import sample_global_curve_iter
from path_processing_core.types import (
    GlobalCurveCommand,
    MoveCommand,
    Position,
    validate_source_e_profile,
)


def test_polyline_sampler_follows_piecewise_e_profile_instead_of_total_arc_length():
    curve = GlobalCurveCommand(
        type="PRINT",
        cmd="POLYLINE",
        start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        control_points=[
            Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            Position(2.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        ],
        e_val=10.0,
        delta_e=10.0,
        feedrate=60.0,
        line=1,
        e_profile=[0.0, 2.0, 10.0],
    )

    samples = list(
        sample_global_curve_iter(
            curve,
            dt=1.0,
            target_velocity=1.0,
            t_acc=0.0,
            t_dec=0.0,
        )
    )

    assert [sample.e for sample in samples] == pytest.approx([0.0, 2.0, 10.0])


def test_polyline_sampler_preserves_source_e_at_four_ms_distance_samples():
    curve = GlobalCurveCommand(
        type="PRINT",
        cmd="POLYLINE",
        start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        control_points=[
            Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            Position(3.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        ],
        e_val=5.0,
        delta_e=5.0,
        feedrate=45_000.0,
        line=1,
        e_profile=[0.0, 1.0, 5.0],
    )

    samples = list(
        sample_global_curve_iter(
            curve,
            dt=0.004,
            target_velocity=250.0,
            t_acc=0.0,
            t_dec=0.0,
        )
    )

    assert [sample.e for sample in samples] == pytest.approx([0.0, 1.0, 3.0, 5.0])
    assert [sample.extrude_speed for sample in samples] == pytest.approx(
        [0.0, 250.0, 500.0, 500.0]
    )


def test_absent_source_e_profile_keeps_the_legacy_arc_length_distribution():
    curve = GlobalCurveCommand(
        type="PRINT_FIT",
        cmd="SPLINE",
        start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        control_points=[
            Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            Position(2.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            Position(3.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        ],
        e_val=6.0,
        delta_e=6.0,
        feedrate=60.0,
        line=1,
    )

    samples = list(sample_global_curve_iter(curve, dt=0.05, target_velocity=20.0, t_acc=0.0, t_dec=0.0))

    assert samples[0].e == pytest.approx(0.0)
    assert samples[-1].e == pytest.approx(6.0)
    assert any(0.0 < sample.e < 6.0 for sample in samples[1:-1])


@pytest.mark.parametrize(
    ("parameters", "values", "message"),
    [
        ([0.0], [0.0], "at least 2"),
        ([0.0, 0.0, 1.0], [0.0, 1.0, 2.0], "strictly increasing"),
        ([0.0, 0.5, 1.0], [0.0, 2.0, 1.0], "monotonic"),
        ([0.1, 1.0], [0.0, 2.0], "start at 0"),
    ],
)
def test_source_e_profile_contract_rejects_invalid_samples(parameters, values, message):
    with pytest.raises(ValueError, match=message):
        validate_source_e_profile(parameters, values, start_e=0.0, end_e=2.0)


def test_opted_in_fit_preserves_zero_e_connector_samples_on_the_shared_parameter_axis():
    positions = [
        Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        Position(1.0, 1.0, 0.5, 0.0, 0.0, 0.0),
        Position(2.0, 1.0, 0.5, 0.0, 0.0, 0.0),
        Position(2.0, 2.0, 0.5, 0.0, 0.0, 0.0),
    ]
    e_values = [0.0, 3.0, 3.0, 7.0, 9.0]
    moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=start,
            pos=end,
            e_val=e_end,
            delta_e=e_end - e_start,
            feedrate=60.0,
            line=index,
        )
        for index, (start, end, e_start, e_end) in enumerate(
            zip(positions, positions[1:], e_values, e_values[1:])
        )
    ]

    curve = GlobalSplinePlanner().fit_global_curve(
        moves,
        density=1,
        preserve_source_e=True,
    )

    assert curve is not None
    assert curve.source_e_parameters is not None
    assert curve.source_e_values is not None
    assert curve.source_e_parameters[0] == pytest.approx(0.0)
    assert curve.source_e_parameters[-1] == pytest.approx(1.0)
    assert curve.source_e_values[0] == pytest.approx(0.0)
    assert curve.source_e_values[-1] == pytest.approx(9.0)
    assert any(
        first == pytest.approx(3.0) and second == pytest.approx(3.0)
        for first, second in zip(curve.source_e_values, curve.source_e_values[1:])
    )


def test_bspline_sampler_keeps_a_zero_e_connector_as_a_constant_e_platform():
    """锁定宏路径 [正 E, 零 E, 正 E] 进入 B 样条后的当前缺陷。"""
    curve = GlobalCurveCommand(
        type="PRINT_FIT",
        cmd="SPLINE",
        start_pos=Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        control_points=[
            Position(1.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            Position(2.0, 0.0, 0.5, 0.0, 0.0, 0.0),
            Position(3.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        ],
        e_val=7.0,
        delta_e=7.0,
        feedrate=60.0,
        line=1,
        source_e_parameters=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        source_e_values=[0.0, 3.0, 3.0, 7.0],
    )

    samples = list(
        sample_global_curve_iter(
            curve,
            dt=0.05,
            target_velocity=20.0,
            t_acc=0.0,
            t_dec=0.0,
        )
    )

    platform_samples = [
        sample.e
        for sample in samples
        if 1.0 / 3.0 <= sample.t / samples[-1].t <= 2.0 / 3.0
    ]
    assert len(platform_samples) >= 2
    assert platform_samples == pytest.approx([3.0] * len(platform_samples), abs=1e-9)



def test_explicit_skeleton_bspline_preserves_zero_e_pulse_u_turn_and_density_guard():
    """V6: Explicit geometry skeleton B-spline + edge-locked continuous projection + geometry guard."""
    import numpy as np
    from path_processing_core.polynomial_interpolator import sample_global_curve_columns

    # 1. 4 corners + 40 mm straight leg with [40, 50] zero-E window and [50, 50.02] short pulse.
    raw_pts = [
        (0.0, 0.0, 0.5, 0.0, False),
        (10.0, 0.0, 0.5, 4.0, False),
        (10.0, 10.0, 0.5, 8.0, False),
        (20.0, 10.0, 0.5, 12.0, False),
        (20.0, 0.0, 0.5, 16.0, False),
        (40.0, 0.0, 0.5, 24.0, True),
        (50.0, 0.0, 0.5, 24.0, True),       # [40, 50] strictly zero-E window
        (50.02, 0.0, 0.5, 24.01, True),    # 0.02 mm short extrusion pulse (+0.01 E)
        (65.0, 0.0, 0.5, 30.01, False),
    ]
    moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(a[0], a[1], a[2], 0.0, 0.0, 0.0),
            pos=Position(b[0], b[1], b[2], 0.0, 0.0, 0.0),
            e_val=b[3],
            delta_e=b[3] - a[3],
            feedrate=900.0,
            line=i + 1,
            end_is_e_breakpoint_only=b[4],
        )
        for i, (a, b) in enumerate(zip(raw_pts, raw_pts[1:]))
    ]

    curve = GlobalSplinePlanner().fit_global_curve(
        moves,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.25,
        density=5,
        preserve_source_e=True,
    )
    assert curve is not None
    assert curve.source_e_parameter_mode == "fit_arc_fraction"

    cols = sample_global_curve_columns(curve, dt=0.004, target_velocity=15.0, t_acc=0.2, t_dec=0.2)
    iters = list(sample_global_curve_iter(curve, dt=0.004, target_velocity=15.0, t_acc=0.2, t_dec=0.2))
    assert cols is not None
    xs, ys, zs, _, _, _, es = cols
    assert len(iters) == len(xs)
    np.testing.assert_allclose(xs, [p.pos.x for p in iters], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(ys, [p.pos.y for p in iters], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(zs, [p.pos.z for p in iters], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(es, [p.e for p in iters], rtol=0.0, atol=1e-11)

    # Layer 1 (continuous source_e_profile): verify 0.02 mm pulse position and exact increment.
    p_arr = np.asarray(curve.source_e_parameters, dtype=np.float64)
    v_arr = np.asarray(curve.source_e_values, dtype=np.float64)
    fit_xyz = np.column_stack((xs, ys, zs))
    total_fit_len = float(np.sum(np.linalg.norm(np.diff(fit_xyz, axis=0), axis=1)))
    s_prof = p_arr * total_fit_len
    zero_plat_idx = np.flatnonzero(np.abs(v_arr - 24.0) <= 1e-9)
    assert len(zero_plat_idx) >= 2
    assert float(s_prof[zero_plat_idx[-1]] - s_prof[zero_plat_idx[0]]) == pytest.approx(10.0, abs=0.05)
    pulse_end_idx = int(zero_plat_idx[-1]) + 1
    assert pulse_end_idx < len(v_arr)
    assert float(s_prof[pulse_end_idx] - s_prof[zero_plat_idx[-1]]) == pytest.approx(0.02, abs=1e-3)
    assert float(v_arr[pulse_end_idx] - v_arr[zero_plat_idx[-1]]) == pytest.approx(0.01, abs=1e-9)

    # Layer 2 (multi-phase 4 ms sampling + float32 storage ULP budget):
    for v_test in (12.0, 15.0, 17.3, 21.0):
        c_ph = sample_global_curve_columns(curve, dt=0.004, target_velocity=v_test, t_acc=0.2, t_dec=0.2)
        assert c_ph is not None
        xp, yp, _, _, _, _, ep = c_ph
        z_mask = (np.abs(yp) < 0.05) & (xp >= 40.05) & (xp <= 49.95)
        assert np.count_nonzero(z_mask) > 30
        np.testing.assert_allclose(ep[z_mask], 24.0, rtol=0.0, atol=1e-9)
        after_p = (np.abs(yp) < 0.05) & (xp >= 50.08) & (xp <= 50.25)
        assert np.any(after_p)
        assert float(ep[after_p][0]) >= 24.01 - 1e-9
        assert float(ep[-1]) == pytest.approx(30.01, abs=1e-11)
        # Explicit float32 storage quantization budget (~0.5 ULP around cumulative E).
        ep32 = ep.astype(np.float32).astype(np.float64)
        max_f32_err = float(np.max(np.abs(ep32 - ep)))
        ulp_budget = float(np.spacing(np.float32(max(1.0, float(np.max(np.abs(ep)))))))
        assert max_f32_err <= ulp_budget + 1e-12

    # 2. U-turn with 1.0 mm parallel return spacing: edge-locked projection must never cross-jump legs.
    u_pts = [
        (0.0, 0.0, 0.5, 0.0, False),
        (10.0, 0.0, 0.5, 1.0, True),
        (20.0, 0.0, 0.5, 2.0, True),
        (30.0, 0.0, 0.5, 3.0, False),
        (30.0, 1.0, 0.5, 3.2, False),
        (20.0, 1.0, 0.5, 7.2, True),
        (10.0, 1.0, 0.5, 11.2, True),
        (0.0, 1.0, 0.5, 15.2, False),
    ]
    u_moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(a[0], a[1], a[2], 0.0, 0.0, 0.0),
            pos=Position(b[0], b[1], b[2], 0.0, 0.0, 0.0),
            e_val=b[3],
            delta_e=b[3] - a[3],
            feedrate=900.0,
            line=i + 1,
            end_is_e_breakpoint_only=b[4],
        )
        for i, (a, b) in enumerate(zip(u_pts, u_pts[1:]))
    ]
    u_curve = GlobalSplinePlanner().fit_global_curve(
        u_moves,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.25,
        density=5,
        preserve_source_e=True,
    )
    assert u_curve is not None
    u_cols = sample_global_curve_columns(u_curve, dt=0.004, target_velocity=15.0, t_acc=0.2, t_dec=0.2)
    assert u_cols is not None
    ux, uy, _, _, _, _, ue = u_cols
    out_leg = (uy < 0.25) & (ux >= 5.0) & (ux <= 25.0)
    ret_leg = (uy > 0.75) & (ux >= 5.0) & (ux <= 25.0)
    out_rate = float(ue[out_leg][-1] - ue[out_leg][0]) / float(ux[out_leg][-1] - ux[out_leg][0])
    ret_rate = float(ue[ret_leg][-1] - ue[ret_leg][0]) / float(ux[ret_leg][0] - ux[ret_leg][-1])
    assert out_rate == pytest.approx(0.1, rel=2e-2)
    assert ret_rate == pytest.approx(0.4, rel=2e-2)

    # 3. Low density=0 geometry guard: auto-raises density or falls back to None (never >2.5% shrunk).
    z_pts = [(0.0, 0.0, 0.5, 0.0, False)]
    cur_e = 0.0
    for seg in range(12):
        x0, y0 = z_pts[-1][0], z_pts[-1][1]
        x1 = x0 + 5.0
        y1 = 4.0 if (seg % 2 == 0) else 0.0
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        seg_len = float(np.hypot(x1 - x0, y1 - y0))
        z_pts.append((xm, ym, 0.5, cur_e + 0.5 * seg_len * 0.3, True))
        z_pts.append((x1, y1, 0.5, cur_e + seg_len * 0.3, False))
        cur_e += seg_len * 0.3
    z_moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(a[0], a[1], a[2], 0.0, 0.0, 0.0),
            pos=Position(b[0], b[1], b[2], 0.0, 0.0, 0.0),
            e_val=b[3],
            delta_e=b[3] - a[3],
            feedrate=900.0,
            line=i + 1,
            end_is_e_breakpoint_only=b[4],
        )
        for i, (a, b) in enumerate(zip(z_pts, z_pts[1:]))
    ]
    z_src_len = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(z_pts, z_pts[1:]))
    z_curve = GlobalSplinePlanner().fit_global_curve(
        z_moves,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.25,
        density=0,
        preserve_source_e=True,
    )
    if z_curve is not None:
        z_cols = sample_global_curve_columns(z_curve, dt=0.004, target_velocity=15.0, t_acc=0.2, t_dec=0.2)
        assert z_cols is not None
        z_fit_len = float(np.sum(np.linalg.norm(np.diff(np.column_stack(z_cols[:3]), axis=0), axis=1)))
        assert abs(z_fit_len - z_src_len) / z_src_len <= 0.025


def test_v6_explicit_skeleton_60deg_representation_invariance_and_mid_edge_guards():
    """V6 (Review §3.1 Repro B): 60-degree polyline across 5 equivalent representations
    (3-pt skeleton without inserted E points vs 5/1/0.5/0.25 mm collinear constant-rate
    breakpoints) must all use fit_arc_fraction, produce identical sampled trajectories,
    and keep 0.5 mm sliding-window local dE/ds deviation < 0.5%."""
    import math
    import numpy as np
    from path_processing_core.polynomial_interpolator import sample_global_curve_columns

    p0 = np.array([0.0, 0.0, 0.5], dtype=np.float64)
    p1 = np.array([10.0, 0.0, 0.5], dtype=np.float64)
    p2 = np.array([15.0, 10.0 * math.sin(math.radians(60.0)), 0.5], dtype=np.float64)
    arm_len = 10.0

    sampled_by_rep = {}
    for label, spacing in [
        ("3pt", None),
        ("5mm", 5.0),
        ("1mm", 1.0),
        ("0.5mm", 0.5),
        ("0.25mm", 0.25),
    ]:
        pts = [(p0, 0.0, False)]
        for arm_i, (a, b) in enumerate([(p0, p1), (p1, p2)]):
            base_e = arm_i * arm_len
            if spacing is not None:
                n_sub = int(round(arm_len / spacing))
                for k in range(1, n_sub):
                    t = k / n_sub
                    pts.append((a + t * (b - a), base_e + t * arm_len, True))
            pts.append((b, base_e + arm_len, False))
        moves = [
            MoveCommand(
                type="PRINT",
                cmd="G1",
                start_pos=Position(float(a[0][0]), float(a[0][1]), float(a[0][2]), 0.0, 0.0, 0.0),
                pos=Position(float(b[0][0]), float(b[0][1]), float(b[0][2]), 0.0, 0.0, 0.0),
                e_val=float(b[1]),
                delta_e=float(b[1] - a[1]),
                feedrate=900.0,
                line=i + 1,
                end_is_e_breakpoint_only=b[2],
                has_explicit_geometry_skeleton=True,
            )
            for i, (a, b) in enumerate(zip(pts, pts[1:]))
        ]
        planner = GlobalSplinePlanner()
        gc = planner.fit_global_curve(
            moves,
            corner_angle_deg=45.0,
            corner_retreat_ratio=0.25,
            density=5,
            preserve_source_e=True,
        )
        assert gc is not None
        assert gc.source_e_parameter_mode == "fit_arc_fraction"
        prof = planner.last_fit_profile
        assert prof["explicit_skeleton_mode"] is True
        assert prof["explicit_skeleton_fallback_reason"] == "ok"
        assert prof["explicit_skeleton_max_mid_chord_dev_mm"] <= 0.15
        assert prof["explicit_skeleton_max_edge_len_rel_diff"] <= 0.012

        cols = sample_global_curve_columns(gc, dt=0.004, target_velocity=15.0, t_acc=0.2, t_dec=0.2)
        assert cols is not None
        sampled_by_rep[label] = cols

        xyz = np.column_stack(cols[:3])
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))
        qs = np.linspace(0.0, float(s[-1]) - 0.5, 400)
        rates = (np.interp(qs + 0.5, s, cols[6]) - np.interp(qs, s, cols[6])) / 0.5
        assert float(np.max(np.abs(rates - 1.0))) < 0.005

    base = sampled_by_rep["3pt"]
    for label, cols in sampled_by_rep.items():
        for ch_idx in (0, 1, 2, 6):
            np.testing.assert_allclose(cols[ch_idx], base[ch_idx], rtol=0.0, atol=1e-12)

