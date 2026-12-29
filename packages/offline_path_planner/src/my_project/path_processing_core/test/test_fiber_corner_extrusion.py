import json
import math
from pathlib import Path

import numpy as np
import pytest

from path_processing_core.bspline_approximation import GlobalSplinePlanner
from path_processing_core.fiber_corner_extrusion import (
    CornerSpeedSlowdownConfig,
    FiberCornerCompensationConfig,
    active_corner_speed_slowdown,
    active_fiber_corner_config,
    apply_corner_extrusion_profile,
    compute_continuous_speed_timing_profile,
    compute_geodesic_window_curvature,
    kuka_abc_tool_normals,
    map_timing_fraction_to_arc_fraction,
    parse_fiber_corner_config,
)
from path_processing_core.npz_exporter import export_npz
from path_processing_core.parallel_npz_exporter import export_npz_parallel_by_layer
from path_processing_core.polynomial_interpolator import (
    sample_global_curve,
    sample_global_curve_columns,
    sample_global_curve_iter,
)
from path_processing_core.types import (
    GlobalCurveCommand,
    MCommand,
    MoveCommand,
    Position,
    ResetECommand,
    ToolChangeCommand,
)


def _pos(x: float, y: float, z: float = 0.6, a: float = 0.0, b: float = 0.0, c: float = 0.0) -> Position:
    return Position(x=x, y=y, z=z, a=a, b=b, c=c)


def _u_turn_points(
    straight_len: float = 40.0,
    radius: float = 5.0,
    arc_steps: int = 90,
    z: float = 0.6,
) -> list[Position]:
    """Long straight -> 180 deg semicircular corner -> long return straight."""
    pts = [_pos(0.0, 0.0, z), _pos(straight_len, 0.0, z)]
    cx, cy = straight_len, radius
    for i in range(1, arc_steps + 1):
        theta = -0.5 * math.pi + math.pi * (i / arc_steps)
        pts.append(_pos(cx + radius * math.cos(theta), cy + radius * math.sin(theta), z))
    pts.append(_pos(0.0, 2.0 * radius, z))
    return pts


def _bubble_turn_points(
    straight_len: float = 35.0,
    radius: float = 5.0,
    pitch: float = 4.0,
    z: float = 0.6,
) -> list[Position]:
    """G1 tangent three-arc bubble turn matching the benchmark fiber JSON."""
    half_p = 0.5 * pitch
    # Entry/exit tangent fillet of radius R transitioning to main circle of radius R
    # Center of entry fillet: (x_tan, +R), center of main bubble: (x_main, half_p)
    # Distance between centers = 2R, vertical offset = R - half_p.
    dy = radius - half_p
    dx = math.sqrt(max(0.0, (2.0 * radius) ** 2 - dy * dy))
    x_tan = straight_len
    x_main = x_tan + dx
    cy_main = half_p
    alpha = math.atan2(dy, dx)

    pts = [_pos(0.0, 0.0, z), _pos(x_tan, 0.0, z)]
    # 1. Entry fillet: center (x_tan, -R), angle from +pi/2 down to alpha (Wait: bends downward first)
    # Entry fillet bends away from midline (-Y), center at (x_tan, -R):
    # Wait: dy from (x_tan, -R) to (x_main, half_p) is R + half_p.
    dy_out = radius + half_p
    dx_out = math.sqrt((2.0 * radius) ** 2 - dy_out * dy_out)
    x_main = x_tan + dx_out
    ang_contact = math.atan2(dy_out, dx_out)
    # Entry arc (clockwise from pi/2 to ang_contact around (x_tan, -R))
    for i in range(1, 25):
        ang = 0.5 * math.pi + (ang_contact - 0.5 * math.pi) * (i / 24)
        pts.append(_pos(x_tan + radius * math.cos(ang), -radius + radius * math.sin(ang), z))
    # Main bubble arc (counter-clockwise from ang_contact - pi to pi - ang_contact around (x_main, half_p))
    a_start = ang_contact - math.pi
    a_end = math.pi - ang_contact
    for i in range(1, 91):
        ang = a_start + (a_end - a_start) * (i / 90)
        pts.append(_pos(x_main + radius * math.cos(ang), cy_main + radius * math.sin(ang), z))
    # Exit fillet (clockwise around (x_tan, pitch + R) from -ang_contact to -pi/2)
    for i in range(1, 25):
        ang = -ang_contact + (-0.5 * math.pi - (-ang_contact)) * (i / 24)
        pts.append(_pos(x_tan + radius * math.cos(ang), pitch + radius + radius * math.sin(ang), z))
    pts.append(_pos(0.0, pitch, z))
    return pts


def _polyline_curve(
    points: list[Position],
    *,
    e_per_mm: float = 1.0,
    start_e: float = 0.0,
    feedrate_mm_min: float = 600.0,
    e_profile: list[float] | None = None,
) -> GlobalCurveCommand:
    total_len = sum(
        math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
        for a, b in zip(points, points[1:])
    )
    delta_e = (e_profile[-1] - e_profile[0]) if e_profile is not None else total_len * e_per_mm
    return GlobalCurveCommand(
        type="PRINT",
        cmd="POLYLINE",
        start_pos=points[0],
        control_points=points[1:],
        e_val=start_e + delta_e,
        delta_e=delta_e,
        feedrate=feedrate_mm_min,
        line=1,
        raw="test_fiber | fiber_source_polyline",
        e_profile=e_profile,
    )


def _moves_from_points(
    points: list[Position],
    *,
    e_per_mm: float = 1.0,
    feedrate_mm_min: float = 600.0,
    layer: int = 0,
    subtype: str = "FIBER_PRINT",
    source_path_id: str | None = None,
    start_e: float = 0.0,
) -> list[MoveCommand]:
    moves = []
    curr_e = start_e
    for idx, (p0, p1) in enumerate(zip(points, points[1:]), start=1):
        dist = math.dist((p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z))
        de = dist * e_per_mm
        curr_e += de
        moves.append(
            MoveCommand(
                type="PRINT",
                cmd="G1",
                start_pos=p0,
                pos=p1,
                e_val=curr_e,
                delta_e=de,
                feedrate=feedrate_mm_min,
                line=idx,
                layer=layer,
                subtype=subtype,
                raw="external_npz_print_source",
                source_path_id=source_path_id,
            )
        )
    return moves


def test_config_validation_and_coercion():
    default_cfg = FiberCornerCompensationConfig()
    assert default_cfg.enabled is False
    assert default_cfg.is_active() is False
    assert active_fiber_corner_config(default_cfg) is None
    assert active_fiber_corner_config(None) is None

    parsed = parse_fiber_corner_config(
        {
            "enabled": True,
            "effective_half_width_mm": 0.6,
            "straight_radius_mm": 18.0,
            "corner_radius_mm": 6.0,
            "max_extrusion_scale": 1.3,
            "window_length_mm": 1.2,
            "cap_extrusion_rate": False,
        }
    )
    assert parsed is not None and parsed.is_active() is True
    assert parsed.to_dict()["effective_half_width_mm"] == pytest.approx(0.6)

    with pytest.raises(ValueError, match="effective_half_width_mm"):
        FiberCornerCompensationConfig(enabled=True, effective_half_width_mm=-0.1)
    with pytest.raises(ValueError, match="straight_radius_mm"):
        FiberCornerCompensationConfig(enabled=True, straight_radius_mm=0.0)
    with pytest.raises(ValueError, match="corner_radius_mm"):
        FiberCornerCompensationConfig(
            enabled=True, straight_radius_mm=10.0, corner_radius_mm=12.0
        )
    with pytest.raises(ValueError, match="max_extrusion_scale"):
        FiberCornerCompensationConfig(enabled=True, max_extrusion_scale=0.95)
    with pytest.raises(ValueError, match="window_length_mm"):
        FiberCornerCompensationConfig(enabled=True, window_length_mm=0.0)


def test_straight_and_near_straight_stay_exact_1x():
    cfg = FiberCornerCompensationConfig(
        enabled=True,
        effective_half_width_mm=0.8,
        straight_radius_mm=15.0,
        corner_radius_mm=8.0,
        max_extrusion_scale=1.4,
        window_length_mm=1.5,
        cap_extrusion_rate=True,
    )

    # 1. Pure straight polyline with uneven segment lengths
    straight_pts = [_pos(0.0, 0.0), _pos(1.0, 0.0), _pos(51.0, 0.0), _pos(60.0, 0.0)]
    straight_curve = _polyline_curve(straight_pts)
    base_cols = sample_global_curve_columns(straight_curve, dt=0.004, target_velocity=10.0)
    comp_cols = sample_global_curve_columns(
        straight_curve, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
    )
    assert base_cols is not None and comp_cols is not None
    assert len(base_cols[0]) == len(comp_cols[0])
    np.testing.assert_allclose(comp_cols[6], base_cols[6], atol=1e-9)

    # 2. Gentle arc (R = 25 mm > straight_radius_mm = 15 mm) -> near-straight, strictly 1.0x
    gentle_pts = _u_turn_points(straight_len=20.0, radius=25.0, arc_steps=180)
    gentle_curve = _polyline_curve(gentle_pts)
    base_g = sample_global_curve_columns(gentle_curve, dt=0.004, target_velocity=10.0)
    comp_g = sample_global_curve_columns(
        gentle_curve, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
    )
    assert base_g is not None and comp_g is not None
    assert len(base_g[0]) == len(comp_g[0])
    np.testing.assert_allclose(comp_g[6], base_g[6], atol=1e-9)


def test_semicircle_u_turn_matches_outer_arc_length_and_caps_extrusion_rate():
    radius = 5.0
    r_eff = 0.5
    cfg = FiberCornerCompensationConfig(
        enabled=True,
        effective_half_width_mm=r_eff,
        straight_radius_mm=15.0,
        corner_radius_mm=8.0,
        max_extrusion_scale=1.4,
        window_length_mm=1.5,
        cap_extrusion_rate=True,
    )
    pts = _u_turn_points(straight_len=40.0, radius=radius, arc_steps=120)
    curve = _polyline_curve(pts, e_per_mm=1.0)

    base = sample_global_curve_columns(curve, dt=0.004, target_velocity=10.0)
    comp = sample_global_curve_columns(
        curve, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
    )
    comp_iter = sample_global_curve(
        curve, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
    )
    assert base is not None and comp is not None
    xs, ys, zs, aa, bb, cc, es = comp
    assert len(comp_iter) == len(xs)
    np.testing.assert_allclose(xs, [p.pos.x for p in comp_iter], atol=1e-9)
    np.testing.assert_allclose(ys, [p.pos.y for p in comp_iter], atol=1e-9)
    np.testing.assert_allclose(es, [p.e for p in comp_iter], atol=1e-9)

    ds = np.hypot(np.diff(xs), np.diff(ys))
    de = np.diff(es)
    mid_x = 0.5 * (xs[:-1] + xs[1:])
    valid = ds > 1e-5
    ratio = de[valid] / ds[valid]
    mx = mid_x[valid]

    # Interior straight section (x in [5, 35], far from tangent at x=40): strictly 1.0x
    straight_mask = (mx > 5.0) & (mx < 35.0)
    assert np.any(straight_mask)
    np.testing.assert_allclose(ratio[straight_mask], 1.0, atol=1e-6)

    # Interior semicircular arc (x > 42): exact outer-arc multiplier 1 + r_eff / R = 1.10
    arc_mask = mx > 42.0
    assert np.any(arc_mask)
    expected_arc_ratio = 1.0 + r_eff / radius
    np.testing.assert_allclose(ratio[arc_mask], expected_arc_ratio, atol=2e-3)

    # Total extra extrusion matches outer arc minus centerline arc: r_eff * pi
    extra_e = float(es[-1] - base[6][-1])
    assert extra_e == pytest.approx(r_eff * math.pi, rel=0.04)

    # Extrusion rate dE/dt stays capped at nominal cruise rate (10 mm/s)
    de_dt = de / 0.004
    assert float(np.max(de_dt)) <= 10.05
    # Corner TCP speed slows down smoothly below 10 mm/s
    v_tcp = ds[valid] / 0.004
    assert float(np.median(v_tcp[arc_mask])) == pytest.approx(10.0 / expected_arc_ratio, rel=0.02)
    assert float(np.median(v_tcp[straight_mask])) == pytest.approx(10.0, rel=0.02)
    # Total duration increased slightly because corner slowed down
    assert len(xs) > len(base[0])


def test_bubble_turn_inflection_points_have_no_spike_and_clamp_holds():
    pts = _bubble_turn_points(straight_len=35.0, radius=3.0, pitch=4.0)
    curve = _polyline_curve(pts, e_per_mm=1.0)
    cfg = FiberCornerCompensationConfig(
        enabled=True,
        effective_half_width_mm=1.1,
        straight_radius_mm=15.0,
        corner_radius_mm=8.0,
        max_extrusion_scale=1.25,
        window_length_mm=1.5,
        cap_extrusion_rate=True,
    )
    cols = sample_global_curve_columns(
        curve, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
    )
    assert cols is not None
    xs, ys, _, _, _, _, es = cols
    ds = np.hypot(np.diff(xs), np.diff(ys))
    de = np.diff(es)
    assert np.all(de >= -1e-12)
    valid = ds > 1e-5
    ratio = de[valid] / ds[valid]
    assert float(np.min(ratio)) >= 1.0 - 1e-6
    # Raw 1 + 1.1/3 = 1.367 must be clamped to 1.25 with no inflection jump spike
    # (chord distance across a curved 4 ms step is ~0.04% shorter than polyline arc)
    assert float(np.max(ratio)) <= 1.25 + 1e-3
    assert float(np.max(de / 0.004)) <= 10.05


def test_geodesic_curvature_ignores_out_of_plane_z_slope_and_detects_tilted_plane_turn():
    # 1. Straight in XY with sinusoidal Z hills + matching KUKA B tilt normals:
    #    bending is purely in the normal plane -> geodesic curvature == 0.
    n = 300
    xs = np.linspace(0.0, 60.0, n)
    ys = np.zeros(n)
    zs = 3.0 * np.sin(2.0 * math.pi * xs / 20.0)
    dz_dx = 3.0 * (2.0 * math.pi / 20.0) * np.cos(2.0 * math.pi * xs / 20.0)
    # Surface normal in XZ plane: (-dz_dx, 0, 1) normalized -> KUKA B = atan2(-dz_dx, 1)
    b_deg = np.rad2deg(np.arctan2(-dz_dx, 1.0))
    normals = kuka_abc_tool_normals(np.zeros(n), b_deg, np.zeros(n))
    pts = np.column_stack((xs, ys, zs))
    arc_s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    kappa_g = compute_geodesic_window_curvature(pts, arc_s, normals, window_length_mm=1.5)
    assert float(np.max(kappa_g)) < 1e-6

    # 2. Circular turn of R = 5 mm lying on a 25 deg tilted plane (rotated around Y)
    tilt = math.radians(25.0)
    r = 5.0
    ang = np.linspace(0.0, math.pi, 180)
    lx = r * np.cos(ang)
    ly = r * np.sin(ang)
    tx = lx * math.cos(tilt)
    ty = ly
    tz = -lx * math.sin(tilt)
    t_pts = np.column_stack((tx, ty, tz))
    t_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(t_pts, axis=0), axis=1))))
    t_normals = kuka_abc_tool_normals(
        np.zeros(len(ang)), np.full(len(ang), 25.0), np.zeros(len(ang))
    )
    t_kappa = compute_geodesic_window_curvature(t_pts, t_arc, t_normals, window_length_mm=1.5)
    assert float(np.median(t_kappa)) == pytest.approx(1.0 / r, rel=5e-3)


def test_bspline_branch_iter_columns_parity_and_zero_e_connector_preserved():
    pts = [_pos(0.0, 0.0), _pos(5.0, 0.0), _pos(10.0, 0.0)] + _u_turn_points(
        straight_len=30.0, radius=5.0, arc_steps=80
    )[1:]
    moves = _moves_from_points(pts, e_per_mm=1.0, subtype="CONTINUOUS_SOURCE_PRINT")
    # Make first 10 mm a zero-E connector to verify zero-E segments stay zero
    zero_len_moves = []
    running_e = 0.0
    for m in moves:
        is_conn = m.pos.x <= 10.0 + 1e-6 and m.pos.y <= 1e-6
        de = 0.0 if is_conn else m.delta_e
        running_e += de
        zero_len_moves.append(
            MoveCommand(
                type=m.type,
                cmd=m.cmd,
                start_pos=m.start_pos,
                pos=m.pos,
                e_val=running_e,
                delta_e=de,
                feedrate=m.feedrate,
                line=m.line,
                layer=m.layer,
                subtype=m.subtype,
                raw=m.raw,
                source_path_id="spline-1",
            )
        )

    planner = GlobalSplinePlanner()
    gc = planner.fit_global_curve(
        zero_len_moves,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.65,
        density=0,
        degree=3,
        preserve_source_e=True,
    )
    assert gc is not None and gc.cmd == "SPLINE"

    cfg = FiberCornerCompensationConfig(
        enabled=True,
        effective_half_width_mm=0.5,
        straight_radius_mm=15.0,
        corner_radius_mm=8.0,
        max_extrusion_scale=1.35,
        window_length_mm=1.5,
        cap_extrusion_rate=True,
    )
    cols = sample_global_curve_columns(
        gc, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
    )
    iter_pts = list(
        sample_global_curve_iter(
            gc, dt=0.004, target_velocity=10.0, fiber_corner_compensation=cfg
        )
    )
    assert cols is not None
    xs, ys, zs, aa, bb, cc, es = cols
    assert len(iter_pts) == len(xs)
    np.testing.assert_allclose(xs, [p.pos.x for p in iter_pts], atol=1e-9)
    np.testing.assert_allclose(ys, [p.pos.y for p in iter_pts], atol=1e-9)
    np.testing.assert_allclose(es, [p.e for p in iter_pts], atol=1e-9)

    # Zero-E connector (x < 9.0, y < 1.0) remains strictly zero E
    conn_mask = (xs < 9.0) & (ys < 1.0)
    assert np.any(conn_mask)
    assert float(np.max(es[conn_mask])) <= 1e-6

    # Corner region got amplified outer-arc extrusion
    assert float(es[-1]) > float(gc.e_val) + 1.0


def test_export_npz_isolates_fiber_from_resin_cut_and_matches_parallel(tmp_path: Path):
    def _build_two_layer_commands():
        cmds = []
        line = 1
        for layer in (0, 1):
            z_r = 0.5 * (layer + 1)
            z_f = z_r + 0.1
            resin_pts = _u_turn_points(straight_len=25.0, radius=4.0, arc_steps=60, z=z_r)
            fiber_pts = _u_turn_points(straight_len=30.0, radius=5.0, arc_steps=80, z=z_f)

            # Resin (tool 2 -> gcode T1)
            cmds.append(ToolChangeCommand(type="TOOL_CHANGE", tool=1, line=line, layer=layer, subtype="RESIN_PRINT", raw="T1"))
            line += 1
            cmds.append(ResetECommand(type="RESET_E", val=0.0, line=line, layer=layer, subtype="RESIN_PRINT", raw="G92 E0", pose=resin_pts[0]))
            line += 1
            r_moves = _moves_from_points(resin_pts, e_per_mm=0.4, layer=layer, subtype="RESIN_PRINT", source_path_id=f"r:{layer}")
            for m in r_moves:
                m.line = line
                line += 1
            cmds.extend(r_moves)
            cmds.append(ResetECommand(type="RESET_E", val=0.0, line=line, layer=layer, subtype="RESIN_PRINT", raw="external_npz_path_reset", pose=resin_pts[-1]))
            line += 1

            # Fiber (tool 1 -> gcode T0) + CUT
            cmds.append(ToolChangeCommand(type="TOOL_CHANGE", tool=0, line=line, layer=layer, subtype="FIBER_PRINT", raw="T0"))
            line += 1
            cmds.append(ResetECommand(type="RESET_E", val=0.0, line=line, layer=layer, subtype="FIBER_PRINT", raw="G92 E0", pose=resin_pts[-1]))
            line += 1
            cmds.append(MoveCommand(type="TRAVEL", cmd="G0", start_pos=resin_pts[-1], pos=fiber_pts[0], e_val=0.0, delta_e=0.0, feedrate=1200.0, line=line, layer=layer, subtype="TRAVEL", raw="external_npz_travel"))
            line += 1
            f_moves = _moves_from_points(fiber_pts, e_per_mm=1.0, layer=layer, subtype="FIBER_PRINT", source_path_id=f"f:{layer}")
            for m in f_moves:
                m.line = line
                line += 1
            cmds.extend(f_moves)
            cmds.append(MCommand(type="M_COMMAND", code="CUT", params={"P": 1.0}, line=line, layer=layer, subtype="FIBER_PRINT", raw="external_npz_cut", tool=0))
            line += 1
            cmds.append(ResetECommand(type="RESET_E", val=0.0, line=line, layer=layer, subtype="FIBER_PRINT", raw="external_npz_path_reset", pose=fiber_pts[-1]))
            line += 1
        return cmds

    cfg = FiberCornerCompensationConfig(
        enabled=True,
        effective_half_width_mm=0.5,
        straight_radius_mm=15.0,
        corner_radius_mm=8.0,
        max_extrusion_scale=1.3,
        window_length_mm=1.5,
        cap_extrusion_rate=True,
    )

    off_path = tmp_path / "off.npz"
    on_path = tmp_path / "on.npz"
    par_path = tmp_path / "par.npz"
    common = dict(
        dt=0.004,
        default_feed_mm_s=15.0,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
        cut_lift_mm=20.0,
        cut_retract_ratio=0.5,
    )
    export_npz(_build_two_layer_commands(), str(off_path), **common)
    export_npz(_build_two_layer_commands(), str(on_path), fiber_corner_compensation=cfg, **common)
    export_npz_parallel_by_layer(
        _build_two_layer_commands(),
        str(par_path),
        max_workers=2,
        fiber_corner_compensation=cfg,
        **common,
    )

    with (
        np.load(off_path, allow_pickle=False) as off_d,
        np.load(on_path, allow_pickle=False) as on_d,
        np.load(par_path, allow_pickle=False) as par_d,
    ):
        # 1. Manifest records config only when active
        m_off = json.loads(str(off_d["core_injection_manifest"].item()))
        m_on = json.loads(str(on_d["core_injection_manifest"].item()))
        assert "fiber_corner_compensation" not in m_off["base_parameters"]
        assert m_on["base_parameters"]["fiber_corner_compensation"] == cfg.to_dict()
        assert m_on["base_parameters"]["outer_arc_compensation_resin_deduction_mode"] == "not_deducted_uncalibrated"

        # 2. Resin trajectories (tool_id == 2) are unchanged
        r_off = off_d["tool_id"] == 2
        r_on = on_d["tool_id"] == 2
        np.testing.assert_allclose(off_d["x"][r_off], on_d["x"][r_on], atol=1e-6)
        np.testing.assert_allclose(off_d["y"][r_off], on_d["y"][r_on], atol=1e-6)
        np.testing.assert_array_equal(off_d["e"][r_off], on_d["e"][r_on])

        # 3. Fiber print E increased at corners while CUT sync payloads stayed identical
        mt_vocab = {
            int(v): k.decode()
            for k, v in zip(on_d["move_type_vocab_keys"].tolist(), on_d["move_type_vocab_vals"].tolist())
        }
        ev_vocab = {
            int(v): k.decode()
            for k, v in zip(on_d["event_type_vocab_keys"].tolist(), on_d["event_type_vocab_vals"].tolist())
        }
        f_print_off = (off_d["tool_id"] == 1) & (off_d["move_type"] == 1) & (off_d["z"] < 5.0)
        f_print_on = (on_d["tool_id"] == 1) & (on_d["move_type"] == 1) & (on_d["z"] < 5.0)
        assert float(on_d["e"][f_print_on].max()) > float(off_d["e"][f_print_off].max()) + 1.0

        sync_off = [
            str(on_p)
            for et, on_p in zip(off_d["event_type"].tolist(), off_d["payload"].tolist())
            if ev_vocab.get(int(et)) == "extrude_sync"
        ]
        sync_on = [
            str(on_p)
            for et, on_p in zip(on_d["event_type"].tolist(), on_d["payload"].tolist())
            if ev_vocab.get(int(et)) == "extrude_sync"
        ]
        assert sync_off == sync_on and len(sync_on) == 4

        # 4. Serial and parallel exports match identically
        for field in ("x", "y", "z", "a", "b", "c", "e", "tool_id", "move_type", "event_flag"):
            np.testing.assert_allclose(on_d[field], par_d[field], atol=1e-6)


def test_continuous_speed_profile_eliminates_4ms_velocity_jumps_and_obeys_kinematic_limits():
    """T11/T12/T13/T14: C0-continuous 4ms speed, bounded tangential/normal accel, jerk, and dual-enable parity."""
    # Dense smooth U-turn (radius 3.5 mm) so discrete chord ripple is negligible.
    pts = _u_turn_points(straight_len=30.0, radius=3.5, arc_steps=180)
    curve = _polyline_curve(pts, e_per_mm=1.0)
    dt = 0.004

    # 1. Standard slowdown with corner_ramp_s=0.5 (target_v=10 -> a_max=20 mm/s^2).
    sd = CornerSpeedSlowdownConfig(enabled=True, min_speed_ratio=0.35, corner_ramp_s=0.5)
    cols = sample_global_curve_columns(curve, dt=dt, target_velocity=10.0, t_acc=2.0, t_dec=2.0, corner_speed_slowdown=sd)
    iters = sample_global_curve(curve, dt=dt, target_velocity=10.0, t_acc=2.0, t_dec=2.0, corner_speed_slowdown=sd)
    assert cols is not None
    xs, ys, zs, aa, bb, cc, es = cols
    assert len(iters) == len(xs)
    np.testing.assert_allclose(xs, [p.pos.x for p in iters], atol=1e-11)
    np.testing.assert_allclose(ys, [p.pos.y for p in iters], atol=1e-11)
    np.testing.assert_allclose(es, [p.e for p in iters], atol=1e-11)

    ds = np.linalg.norm(np.diff(np.column_stack((xs, ys, zs)), axis=0), axis=1)
    v = ds / dt
    dv = np.abs(np.diff(v))
    acc = np.diff(v) / dt
    jerk = np.abs(np.diff(acc)) / dt
    # Previously stepped by ~1.54 mm/s (~384 mm/s^2); now strictly <= 20 mm/s^2 (<= 0.08 mm/s per frame).
    assert float(np.max(dv)) <= 0.082
    assert float(np.max(np.abs(acc))) <= 20.5
    assert float(np.max(jerk)) < 500.0
    assert float(np.min(v[550:-550])) == pytest.approx(3.5, abs=0.05)
    assert float(np.max(v[550:-550])) == pytest.approx(10.0, abs=0.05)
    # Unit arc-length E remains exact.
    de = np.diff(es)
    valid = ds > 1e-6
    np.testing.assert_allclose(de[valid] / ds[valid], 1.0, atol=2e-4)

    # 2. Explicit tangential accel, normal accel, and jerk limits (T12/T13).
    # Note: float64 sampler trajectory obeys the exact configured kinematic limits;
    # when exported to float32 NPZ, quantization at dt=4ms adds ~0.2-0.5 mm/s^2
    # discrete differentiation noise, so float64 checks below enforce tight bounds.
    sd_kin = CornerSpeedSlowdownConfig(
        enabled=True,
        min_speed_ratio=0.80,  # would allow 8 mm/s on its own
        max_tangential_accel_mm_s2=12.0,
        max_tangential_decel_mm_s2=12.0,
        max_normal_accel_mm_s2=8.75,  # on R=3.5 mm -> sqrt(8.75 * 3.5) = 5.534 mm/s
        max_jerk_mm_s3=120.0,
    )
    cols_k = sample_global_curve_columns(
        curve, dt=dt, target_velocity=10.0, t_acc=2.0, t_dec=2.0, corner_speed_slowdown=sd_kin
    )
    assert cols_k is not None
    ds_k = np.linalg.norm(np.diff(np.column_stack(cols_k[:3]), axis=0), axis=1)
    v_k = ds_k / dt
    acc_k = np.diff(v_k) / dt
    jerk_k = np.abs(np.diff(acc_k)) / dt
    assert float(np.max(np.abs(acc_k))) <= 12.5
    assert float(np.min(v_k[550:-550])) == pytest.approx(math.sqrt(8.75 * 3.5), abs=0.15)
    assert float(np.max(jerk_k)) <= 135.0
    assert float(np.max(jerk_k)) < 0.35 * float(np.max(jerk))

    # 3. T14: Simultaneous outer-arc compensation + corner slowdown keeps corner_ramp_s active and smooth.
    comp_cfg = FiberCornerCompensationConfig(enabled=True, effective_half_width_mm=0.5)
    cols_both = sample_global_curve_columns(
        curve,
        dt=dt,
        target_velocity=10.0,
        t_acc=2.0,
        t_dec=2.0,
        fiber_corner_compensation=comp_cfg,
        corner_speed_slowdown=sd,
    )
    assert cols_both is not None
    ds_b = np.linalg.norm(np.diff(np.column_stack(cols_both[:3]), axis=0), axis=1)
    v_b = ds_b / dt
    acc_b = np.diff(v_b) / dt
    assert float(np.max(np.abs(acc_b))) <= 20.5
    assert float(np.min(v_b[550:-550])) == pytest.approx(3.5, abs=0.05)
    assert float(cols_both[6][-1]) > float(cols[6][-1]) + 1.0
    # Dual-enable duration must never be shorter than slowdown-only duration.
    assert len(cols_both[0]) >= len(cols[0])

    # 4. B-spline path also maintains C0-continuous speed and columns/iter bit-equivalence.
    planner = GlobalSplinePlanner()
    sp_curve = planner.fit_global_curve(
        _moves_from_points(pts),
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.65,
        density=4,
        degree=3,
        preserve_source_e=True,
    )
    assert sp_curve is not None and sp_curve.cmd == "SPLINE"
    sp_cols = sample_global_curve_columns(
        sp_curve, dt=dt, target_velocity=10.0, t_acc=2.0, t_dec=2.0, corner_speed_slowdown=sd
    )
    sp_iters = sample_global_curve(
        sp_curve, dt=dt, target_velocity=10.0, t_acc=2.0, t_dec=2.0, corner_speed_slowdown=sd
    )
    assert sp_cols is not None
    assert len(sp_iters) == len(sp_cols[0])
    np.testing.assert_allclose(sp_cols[0], [p.pos.x for p in sp_iters], atol=1e-9)
    np.testing.assert_allclose(sp_cols[6], [p.e for p in sp_iters], atol=1e-9)
    sp_ds = np.linalg.norm(np.diff(np.column_stack(sp_cols[:3]), axis=0), axis=1)
    sp_acc = np.diff(sp_ds / dt) / dt
    assert float(np.max(np.abs(sp_acc))) <= 21.0



def test_3d_spatial_curvature_bounds_normal_acceleration_on_steep_surface_bend():
    """Stage 4: Pure out-of-plane surface normal bending is bounded by max_normal_accel_mm_s2
    using full 3D spatial curvature while geodesic-only corner slowdown ignores pure normal slopes."""
    r_mm = 5.0
    angles = np.linspace(-math.pi / 3.0, math.pi / 3.0, 81)
    arc = []
    x_center = 25.0 + r_mm * math.sin(math.pi / 3.0)
    z_center = -r_mm * math.cos(math.pi / 3.0)
    for theta in angles:
        x = x_center + r_mm * math.sin(theta)
        z = z_center + r_mm * math.cos(theta)
        b_deg = math.degrees(theta)
        arc.append((x, 0.0, z, 0.0, b_deg, 0.0))
    # C1-tangent entry and exit leads in the XZ normal plane (zero geodesic turn everywhere).
    x_start_arc, _, z_start_arc, _, b_start, _ = arc[0]
    tx0, tz0 = math.cos(-math.pi / 3.0), -math.sin(-math.pi / 3.0)
    lead1 = [
        (x_start_arc - s * tx0, 0.0, z_start_arc - s * tz0, 0.0, b_start, 0.0)
        for s in np.linspace(25.0, 0.0, 51)[:-1]
    ]
    x_end_arc, _, z_end_arc, _, b_end, _ = arc[-1]
    tx1, tz1 = math.cos(math.pi / 3.0), -math.sin(math.pi / 3.0)
    lead2 = [
        (x_end_arc + s * tx1, 0.0, z_end_arc + s * tz1, 0.0, b_end, 0.0)
        for s in np.linspace(0.0, 25.0, 51)[1:]
    ]
    pts = [Position(*row) for row in (lead1 + arc + lead2)]
    curve = _polyline_curve(pts, e_per_mm=1.0)
    dt = 0.004

    # Without max_normal_accel_mm_s2, geodesic-only slowdown ignores pure normal-plane bending.
    sd_geo_only = CornerSpeedSlowdownConfig(enabled=True, min_speed_ratio=0.35)
    cols_geo = sample_global_curve_columns(
        curve, dt=dt, target_velocity=15.0, t_acc=0.3, t_dec=0.3, corner_speed_slowdown=sd_geo_only
    )
    assert cols_geo is not None
    v_geo = np.linalg.norm(np.diff(np.column_stack(cols_geo[:3]), axis=0), axis=1) / dt
    assert float(np.min(v_geo[150:-150])) > 14.0

    # With max_normal_accel_mm_s2=10.0 on R=5.0 mm -> v_cap = sqrt(10 * 5) = 7.071 mm/s.
    sd_3d = CornerSpeedSlowdownConfig(
        enabled=True,
        min_speed_ratio=0.90,
        max_normal_accel_mm_s2=10.0,
        max_tangential_accel_mm_s2=30.0,
        max_tangential_decel_mm_s2=30.0,
    )
    cols_3d = sample_global_curve_columns(
        curve, dt=dt, target_velocity=15.0, t_acc=0.3, t_dec=0.3, corner_speed_slowdown=sd_3d
    )
    assert cols_3d is not None
    v_3d = np.linalg.norm(np.diff(np.column_stack(cols_3d[:3]), axis=0), axis=1) / dt
    assert float(np.min(v_3d[150:-150])) == pytest.approx(math.sqrt(10.0 * r_mm), abs=0.4)
    assert float(np.min(v_3d[150:-150])) < 7.6


def test_3d_normal_accel_entry_exit_no_window_dilution_three_metrics():
    """V7 (Review §2): Separate window-curvature estimate, ideal analytic v^2/R (including arc entry/exit),
    and discrete 4ms vector normal accel (float64 & float32) on both coarse (81-pt) and fine (0.01 mm) arcs."""
    from path_processing_core.fiber_corner_extrusion import compute_spatial_window_curvature

    r_mm = 5.0
    a_n_max = 10.0
    dt = 0.004
    arc_len = r_mm * (2.0 * math.pi / 3.0)

    def _build_xz_arc_curve(n_arc: int):
        angles = np.linspace(-math.pi / 3.0, math.pi / 3.0, n_arc)
        x_center = 25.0 + r_mm * math.sin(math.pi / 3.0)
        z_center = -r_mm * math.cos(math.pi / 3.0)
        arc = [
            (
                x_center + r_mm * math.sin(theta),
                0.0,
                z_center + r_mm * math.cos(theta),
                0.0,
                math.degrees(theta),
                0.0,
            )
            for theta in angles
        ]
        x0, _, z0, _, b0, _ = arc[0]
        tx0, tz0 = math.cos(-math.pi / 3.0), -math.sin(-math.pi / 3.0)
        lead1 = [(x0 - s * tx0, 0.0, z0 - s * tz0, 0.0, b0, 0.0) for s in np.linspace(25.0, 0.0, 51)[:-1]]
        x1, _, z1, _, b1, _ = arc[-1]
        tx1, tz1 = math.cos(math.pi / 3.0), -math.sin(math.pi / 3.0)
        lead2 = [(x1 + s * tx1, 0.0, z1 + s * tz1, 0.0, b1, 0.0) for s in np.linspace(0.0, 25.0, 51)[1:]]
        return _polyline_curve([Position(*row) for row in (lead1 + arc + lead2)], e_per_mm=1.0)

    sd = CornerSpeedSlowdownConfig(
        enabled=True,
        min_speed_ratio=0.25,
        straight_radius_mm=12.0,
        corner_radius_mm=4.0,
        window_length_mm=2.5,
        corner_ramp_s=0.5,
        max_tangential_accel_mm_s2=20.0,
        max_tangential_decel_mm_s2=20.0,
        max_normal_accel_mm_s2=a_n_max,
    )

    def _discrete_normal_accel(p_arr: np.ndarray) -> np.ndarray:
        v = np.diff(p_arr, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        v_m = 0.5 * (v[:-1] + v[1:])
        vn = np.linalg.norm(v_m, axis=1, keepdims=True)
        u_t = np.where(vn > 1e-9, v_m / np.where(vn > 1e-9, vn, 1.0), 0.0)
        a_t = np.sum(a * u_t, axis=1, keepdims=True) * u_t
        return np.linalg.norm(a - a_t, axis=1)

    for n_arc, is_fine in ((81, False), (1048, True)):
        cols = sample_global_curve_columns(
            _build_xz_arc_curve(n_arc),
            dt=dt,
            target_velocity=10.0,
            t_acc=0.5,
            t_dec=0.5,
            corner_speed_slowdown=sd,
        )
        assert cols is not None
        p = np.column_stack(cols[:3])
        ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
        v_mag = ds / dt
        s_cum = np.concatenate(([0.0], np.cumsum(ds)))
        s_mid = 0.5 * (s_cum[:-1] + s_cum[1:])

        # Metric 2 (analytic ideal v^2 / R): no entry/exit window dilution anywhere inside arc.
        in_arc_full = (s_mid >= 25.0) & (s_mid <= 25.0 + arc_len)
        in_arc_trim = (s_mid >= 25.1) & (s_mid <= 25.0 + arc_len - 0.1)
        assert float(np.max((v_mag[in_arc_full] ** 2) / r_mm)) <= a_n_max + 0.15
        assert float(np.max((v_mag[in_arc_trim] ** 2) / r_mm)) <= a_n_max + 0.05

        if is_fine:
            # Metric 1 (window curvature estimate) on fine smooth arc.
            k_win = compute_spatial_window_curvature(p, s_cum, window_length_mm=2.5)
            assert float(np.max((v_mag ** 2) * k_win)) <= a_n_max + 0.05
            # Metric 3 (discrete 4ms vector normal accel, float64 & float32 storage budget).
            an64 = _discrete_normal_accel(p)
            an32 = _discrete_normal_accel(p.astype(np.float32).astype(np.float64))
            in_arc_acc = (s_cum[1:-1] >= 25.1) & (s_cum[1:-1] <= 25.0 + arc_len - 0.1)
            assert float(np.max(an64[in_arc_acc])) <= a_n_max + 0.5
            assert float(np.max(an32[in_arc_acc])) <= a_n_max + 1.0


def test_outer_ramp_kinematic_lower_bounds_u_turn_and_straight_fallback():
    """Review §4: Outer seventh-order start/stop ramp extends to honor explicit
    tangential acceleration and jerk limits across U-turn POLYLINE, SPLINE, and
    fallback_linear paths with columns/iter bit-equivalence."""
    dt = 0.004
    pts = _u_turn_points(straight_len=40.0, radius=3.5, arc_steps=160)
    curve = _polyline_curve(pts, e_per_mm=1.0)

    def _kinematics(cols):
        ds = np.linalg.norm(np.diff(np.column_stack(cols[:3]), axis=0), axis=1)
        v = ds / dt
        acc = np.diff(v) / dt
        jerk = np.abs(np.diff(acc)) / dt
        return float(np.max(v)), float(np.max(acc)), float(np.min(acc)), float(np.max(jerk))

    # 4 review parameter combinations: (v_target, t_acc, t_dec, a_lim, j_lim)
    cases = [
        (10.0, 2.0, 2.0, 12.0, 120.0),
        (15.0, 2.0, 2.0, 12.0, 120.0),
        (10.0, 2.0, 2.0, 5.0, 120.0),
        (10.0, 0.5, 0.5, 12.0, 120.0),
    ]
    for v_t, t_acc, t_dec, a_lim, j_lim in cases:
        sd = CornerSpeedSlowdownConfig(
            enabled=True,
            min_speed_ratio=0.80,
            max_tangential_accel_mm_s2=a_lim,
            max_tangential_decel_mm_s2=a_lim,
            max_normal_accel_mm_s2=8.75,
            max_jerk_mm_s3=j_lim,
        )
        cols = sample_global_curve_columns(
            curve, dt=dt, target_velocity=v_t, t_acc=t_acc, t_dec=t_dec, corner_speed_slowdown=sd
        )
        iters = sample_global_curve(
            curve, dt=dt, target_velocity=v_t, t_acc=t_acc, t_dec=t_dec, corner_speed_slowdown=sd
        )
        assert cols is not None and len(iters) == len(cols[0])
        np.testing.assert_allclose(cols[0], [p.pos.x for p in iters], atol=1e-11)
        np.testing.assert_allclose(cols[1], [p.pos.y for p in iters], atol=1e-11)
        np.testing.assert_allclose(cols[6], [p.e for p in iters], atol=1e-11)

        _vmax, amax, amin, jpeak = _kinematics(cols)
        assert amax <= a_lim + 0.15
        assert abs(amin) <= a_lim + 0.15
        assert jpeak <= j_lim + 2.0

    # Pure straight fallback_linear fast path obeys the same lower bounds and iter/columns parity.
    end_p = _pos(30.0, 0.0)
    lin = GlobalCurveCommand(
        type="FIBER_PRINT",
        cmd="SPLINE",
        start_pos=_pos(0.0, 0.0),
        control_points=[end_p, end_p, end_p],
        e_val=30.0,
        delta_e=30.0,
        feedrate=600.0,
        line=10,
        layer=0,
        subtype="fiber",
        raw="fallback_linear",
    )
    sd_lin = CornerSpeedSlowdownConfig(
        enabled=True,
        min_speed_ratio=0.5,
        max_tangential_accel_mm_s2=5.0,
        max_tangential_decel_mm_s2=5.0,
        max_jerk_mm_s3=120.0,
    )
    lin_cols = sample_global_curve_columns(
        lin, dt=dt, target_velocity=10.0, t_acc=0.5, t_dec=0.5, corner_speed_slowdown=sd_lin
    )
    lin_iters = sample_global_curve(
        lin, dt=dt, target_velocity=10.0, t_acc=0.5, t_dec=0.5, corner_speed_slowdown=sd_lin
    )
    assert lin_cols is not None and len(lin_iters) == len(lin_cols[0])
    np.testing.assert_allclose(lin_cols[0], [p.pos.x for p in lin_iters], atol=1e-11)
    np.testing.assert_allclose(lin_cols[6], [p.e for p in lin_iters], atol=1e-11)
    _vmax, amax, amin, jpeak = _kinematics(lin_cols)
    assert amax <= 5.05 and abs(amin) <= 5.05 and jpeak <= 121.0


