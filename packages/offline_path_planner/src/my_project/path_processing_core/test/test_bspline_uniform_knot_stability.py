from __future__ import annotations

import math
import numpy as np
import pytest

from path_processing_core.bspline import bspline_curve as bc
from path_processing_core.bspline_approximation import (
    GlobalSplinePlanner,
    _generate_fitting_points,
    _subdivide_points,
    _uniform_knot_span_stats,
)
from path_processing_core.npz_exporter import export_npz
from path_processing_core.polynomial_interpolator import _eval_bspline_cubic_batch
from path_processing_core.types import GlobalCurveCommand, MoveCommand, Position


def _rounded_rect_moves(
    length_mm: float = 200.0,
    width_mm: float = 140.0,
    radius_mm: float = 8.0,
    corner_pts: int = 12,
    *,
    z_slope: float = 0.0,
    tilt_deg: float = 0.0,
) -> list[MoveCommand]:
    """Build a rounded rectangle with long straight sides and dense corner arcs."""
    pts_xy: list[tuple[float, float]] = []
    corners = [
        (radius_mm, radius_mm, math.pi, 1.5 * math.pi),
        (length_mm - radius_mm, radius_mm, 1.5 * math.pi, 2.0 * math.pi),
        (length_mm - radius_mm, width_mm - radius_mm, 0.0, 0.5 * math.pi),
        (radius_mm, width_mm - radius_mm, 0.5 * math.pi, math.pi),
    ]
    for cx, cy, a0, a1 in corners:
        for angle in np.linspace(a0, a1, corner_pts):
            pts_xy.append((cx + radius_mm * math.cos(angle), cy + radius_mm * math.sin(angle)))
    pts_xy.append(pts_xy[0])

    moves: list[MoveCommand] = []
    cum_e = 0.0
    for i in range(len(pts_xy) - 1):
        x0, y0 = pts_xy[i]
        x1, y1 = pts_xy[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg <= 1e-9:
            continue
        z0 = 0.5 + z_slope * (x0 / length_mm)
        z1 = 0.5 + z_slope * (x1 / length_mm)
        b0 = tilt_deg * math.sin(math.pi * x0 / length_mm)
        b1 = tilt_deg * math.sin(math.pi * x1 / length_mm)
        de = seg * 0.4
        cum_e += de
        moves.append(
            MoveCommand(
                type="PRINT",
                cmd="G1",
                start_pos=Position(x0, y0, z0, 0.0, b0, 0.0),
                pos=Position(x1, y1, z1, 0.0, b1, 0.0),
                e_val=cum_e,
                delta_e=de,
                feedrate=900.0,
                line=i + 1,
                layer=0,
                subtype="RESIN",
                source_path_id="external-source:0:R:0",
            )
        )
    return moves


def _count_sharp_reversals(xs: np.ndarray, ys: np.ndarray, threshold: float = -0.5) -> int:
    dx, dy = np.diff(xs), np.diff(ys)
    seg = np.hypot(dx, dy)
    nz = seg > 1e-5
    if int(nz.sum()) < 2:
        return 0
    ux = dx[nz] / seg[nz]
    uy = dy[nz] / seg[nz]
    dots = ux[:-1] * ux[1:] + uy[:-1] * uy[1:]
    return int(np.count_nonzero(dots < threshold))


@pytest.mark.parametrize("preserve_source_e", [False, True])
def test_global_spline_rebalances_mixed_long_straight_and_dense_corner_chords(
    preserve_source_e: bool,
) -> None:
    moves = _rounded_rect_moves(
        length_mm=200.0,
        width_mm=140.0,
        radius_mm=8.0,
        corner_pts=14,
        z_slope=1.5 if preserve_source_e else 0.0,
        tilt_deg=6.0 if preserve_source_e else 0.0,
    )
    planner = GlobalSplinePlanner()
    gc = planner.fit_global_curve(
        moves,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.65,
        density=6,
        degree=3,
        max_fit_points=20000,
        preserve_source_e=preserve_source_e,
    )
    assert gc is not None
    assert gc.cmd == "SPLINE"
    assert gc.type == "PRINT_FIT"
    if preserve_source_e:
        assert gc.source_e_parameters is not None
        assert gc.source_e_values is not None
        assert gc.orientation_parameters is not None
        assert gc.orientation_quaternions is not None

    ctrl = [gc.start_pos] + gc.control_points
    H = len(ctrl)
    k = 3
    knots = np.array(
        [0.0] * (k + 1) + [(i + 1) / (H - k) for i in range(H - k - 1)] + [1.0] * (k + 1),
        dtype=np.float64,
    )
    u = np.linspace(0.0, 1.0, max(20000, H * 16))
    ex, ey, _ = _eval_bspline_cubic_batch(
        u,
        knots,
        np.array([p.x for p in ctrl], dtype=np.float64),
        np.array([p.y for p in ctrl], dtype=np.float64),
        np.array([p.z for p in ctrl], dtype=np.float64),
    )

    assert _count_sharp_reversals(ex, ey) == 0
    # Top straight edge (x in [40, 160], y ~ 140) must remain straight without waviness.
    top_edge = (ex >= 40.0) & (ex <= 160.0) & (ey > 135.0)
    assert int(top_edge.sum()) > 100
    assert float(np.max(np.abs(ey[top_edge] - 140.0))) < 0.01


def test_global_spline_keeps_well_conditioned_curves_without_rebalancing() -> None:
    # Evenly spaced polyline has zero empty knot spans and must follow the exact baseline path.
    moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(float(i * 4.0), math.sin(i * 0.4), 0.5, 0.0, 0.0, 0.0),
            pos=Position(float((i + 1) * 4.0), math.sin((i + 1) * 0.4), 0.5, 0.0, 0.0, 0.0),
            e_val=float(i + 1),
            delta_e=1.0,
            feedrate=900.0,
            line=i + 1,
        )
        for i in range(12)
    ]
    base = _generate_fitting_points(moves, 45.0, 0.65)
    sub = base
    for _ in range(3):
        sub = _subdivide_points(sub)
    expected_ctrl = math.ceil(len(sub) / 5)

    gc = GlobalSplinePlanner().fit_global_curve(
        moves, corner_angle_deg=45.0, corner_retreat_ratio=0.65, density=3, degree=3
    )
    assert gc is not None
    assert len(gc.control_points) + 1 == expected_ctrl


def test_bspline_curve_singular_fallback_interpolates_smoothly_without_origin_pull() -> None:
    # Construct a strictly collinear dataset with an intentional huge empty gap in param
    # so the normal matrix A^T A is singular and triggers the smoothness fallback.
    u_left = np.linspace(0.0, 0.15, 20)
    u_right = np.linspace(0.85, 1.0, 20)
    param = np.concatenate((u_left, u_right))
    xs = 100.0 + 200.0 * param
    ys = np.full_like(xs, 150.0)
    zs = np.full_like(xs, 0.5)
    H = 20
    k = 3
    knot = [0.0] * (k + 1) + [(i + 1) / (H - k) for i in range(H - k - 1)] + [1.0] * (k + 1)
    empty_spans, _, _ = _uniform_knot_span_stats(param, H, k)
    assert empty_spans > 5

    ctrl = bc.curve_approximation([xs.tolist(), ys.tolist(), zs.tolist()], len(param), H, k, param.tolist(), knot)
    cx = np.asarray(ctrl[0], dtype=np.float64)
    cy = np.asarray(ctrl[1], dtype=np.float64)

    # Control points must stay monotonically increasing along X and flat along Y=150
    # without collapsing toward the start-point origin (100, 150) or oscillating.
    assert np.all(np.diff(cx) > 0.0)
    assert float(np.max(np.abs(cy - 150.0))) < 1e-6


def test_export_npz_keeps_long_rounded_stroke_single_print_fit_with_zero_reversals(tmp_path) -> None:
    moves = _rounded_rect_moves(length_mm=200.0, width_mm=140.0, radius_mm=8.0, corner_pts=14)
    out_npz = tmp_path / "rounded_brim_core.npz"
    export_npz(
        moves,
        str(out_npz),
        dt=0.004,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.65,
        density=6,
        degree=3,
        max_fit_points_per_segment=20000,
        preserve_source_e_profile=True,
    )
    with np.load(out_npz, allow_pickle=False) as data:
        mt = data["move_type"]
        # move_type 3 == PRINT_FIT
        print_mask = (mt == 1) | (mt == 3)
        assert int(np.count_nonzero(mt == 3)) > 1000
        assert np.unique(data["path_id"][print_mask]).tolist() == [1]
        assert int(data["path_end_flag"].sum()) == 1
        assert _count_sharp_reversals(data["x"][print_mask], data["y"][print_mask]) == 0
        # Top straight edge stays flat
        xs, ys = data["x"][print_mask], data["y"][print_mask]
        top_edge = (xs >= 40.0) & (xs <= 160.0) & (ys > 135.0)
        assert float(np.max(np.abs(ys[top_edge] - 140.0))) < 0.01


def test_export_npz_pathological_guard_rejects_spurious_foldback_curve(tmp_path, monkeypatch) -> None:
    from path_processing_core import npz_exporter

    moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(float(i * 10.0), 0.0, 0.5, 0.0, 0.0, 0.0),
            pos=Position(float((i + 1) * 10.0), 0.0, 0.5, 0.0, 0.0, 0.0),
            e_val=float(i + 1),
            delta_e=1.0,
            feedrate=900.0,
            line=i + 1,
            layer=0,
            subtype="RESIN",
            source_path_id="external-source:0:R:0",
        )
        for i in range(6)
    ]

    # Inject a pathological oscillating control polygon whose bbox is still inside the loose margin.
    bad_ctrl = [
        Position(15.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        Position(5.0, 0.1, 0.5, 0.0, 0.0, 0.0),
        Position(35.0, -0.1, 0.5, 0.0, 0.0, 0.0),
        Position(20.0, 0.1, 0.5, 0.0, 0.0, 0.0),
        Position(50.0, -0.1, 0.5, 0.0, 0.0, 0.0),
        Position(35.0, 0.1, 0.5, 0.0, 0.0, 0.0),
        Position(60.0, 0.0, 0.5, 0.0, 0.0, 0.0),
    ]

    def fake_bad_fit(self, seg_moves, **_kwargs):
        return GlobalCurveCommand(
            type="PRINT_FIT",
            cmd="SPLINE",
            start_pos=seg_moves[0].start_pos,
            control_points=bad_ctrl,
            e_val=seg_moves[-1].e_val,
            delta_e=sum(m.delta_e for m in seg_moves),
            feedrate=seg_moves[0].feedrate,
            line=seg_moves[0].line,
            raw="FAKE_BAD_FIT",
            original_moves=list(seg_moves),
        )

    monkeypatch.setattr(npz_exporter.GlobalSplinePlanner, "fit_global_curve", fake_bad_fit)
    out_npz = tmp_path / "guarded.npz"
    export_npz(moves, str(out_npz), dt=0.01)

    with np.load(out_npz, allow_pickle=False) as data:
        mt = data["move_type"]
        print_mask = (mt == 1) | (mt == 3)
        # Pathological spline was rejected and safely fell back to one continuous polyline (mt==1).
        assert int(np.count_nonzero(mt == 3)) == 0
        assert np.unique(data["path_id"][print_mask]).tolist() == [1]
        assert _count_sharp_reversals(data["x"][print_mask], data["y"][print_mask]) == 0
