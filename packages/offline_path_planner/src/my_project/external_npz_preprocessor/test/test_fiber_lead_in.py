"""Tests for optional fiber quarter-circle lead-in planning, Core export, and RSI safety."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from external_npz_preprocessor.converter import source_job_to_parsed_commands
from external_npz_preprocessor.fiber_lead_in import (
    FIBER_LEAD_IN_APPROACH_RAW,
    FIBER_LEAD_IN_ARC_RAW,
    build_part_footprint_from_xy_paths,
    plan_fiber_lead_in,
)
from external_npz_preprocessor.param_config import (
    load_print_params,
    process_params_from_dict,
    save_print_params,
)
from external_npz_preprocessor.process_params import (
    CoreExportParams,
    FiberProcessParams,
    ProcessParams,
)
from external_npz_preprocessor.source_npz import (
    LayerPaths,
    MaterialPath,
    SourceJob,
    TravelPath,
)
from path_processing_core.npz_exporter import export_npz
from path_processing_core.parallel_npz_exporter import (
    export_npz_parallel_by_layer,
    shutdown_parallel_worker_pool,
)
from path_processing_core.types import GlobalCurveCommand, MoveCommand, Position
from path_processing_core.z_safety import validate_z_safety_npz


def _decode_vocab(data: dict[str, np.ndarray], name: str) -> dict[int, str]:
    return {
        int(v): k.decode("utf-8").rstrip("\x00")
        for k, v in zip(data[f"{name}_vocab_keys"], data[f"{name}_vocab_vals"])
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def _rect_ring(x0: float, y0: float, x1: float, y1: float, z: float) -> np.ndarray:
    return np.asarray(
        [
            [x0, y0, z, 0.0, 0.0, 0.0],
            [x1, y0, z, 0.0, 0.0, 0.0],
            [x1, y1, z, 0.0, 0.0, 0.0],
            [x0, y1, z, 0.0, 0.0, 0.0],
            [x0, y0, z, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


def _dual_material_multi_fiber_job(*, curved: bool = False) -> SourceJob:
    """Build a 2-layer dual-material job with 2 fiber strokes per layer."""
    b_ang = 8.0 if curved else 0.0
    c_ang = -5.0 if curved else 0.0

    def _pts(coords: list[tuple[float, float, float]]) -> np.ndarray:
        return np.asarray(
            [[x, y, z, 0.0, b_ang, c_ang] for x, y, z in coords],
            dtype=np.float64,
        )

    l0_resin = MaterialPath("R", 0, _pts([(0, 0, 0.5), (30, 0, 0.5), (30, 20, 0.5), (0, 20, 0.5), (0, 0, 0.5)]))
    # Fiber 0 starts at left edge (x=0, y=5) going +X -> reverse tangent (-1, 0) points outside!
    # Fiber 1 starts at right edge (x=30, y=15) going -X -> reverse tangent (+1, 0) points outside!
    l0_fiber_0 = MaterialPath("F", 0, _pts([(0.0, 5.0, 0.6), (25.0, 5.0, 0.6)]))
    l0_fiber_1 = MaterialPath("F", 1, _pts([(30.0, 15.0, 0.6), (5.0, 15.0, 0.6)]))
    l0_fiber_travel = TravelPath(0, _pts([(25.0, 5.0, 0.6), (30.0, 15.0, 0.6)]))

    l1_resin = MaterialPath("R", 0, _pts([(0, 0, 1.0), (30, 0, 1.0), (30, 20, 1.0), (0, 20, 1.0), (0, 0, 1.0)]))
    # Closed loop fiber hugging bottom edge: -t0 points along boundary / inside -> deflects outside (-Y).
    l1_fiber_0 = MaterialPath(
        "F",
        0,
        _pts([(10.0, 1.0, 1.1), (26.0, 1.0, 1.1), (26.0, 19.0, 1.1), (4.0, 19.0, 1.1), (4.0, 1.0, 1.1), (10.0, 1.0, 1.1)]),
    )
    # Interior fiber deep inside part (distance to edge > 3 mm) -> falls back to -t0.
    l1_fiber_1 = MaterialPath("F", 1, _pts([(10.0, 10.0, 1.1), (20.0, 10.0, 1.1)]))

    return SourceJob(
        meta={
            "path_roles": {
                "R": {
                    "0": ["outer_contour"],
                    "1": ["outer_contour"],
                }
            },
            "fiber_travel_path_indexes": {
                "0": [0],
            },
        },
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[l0_resin],
                fiber_paths=[l0_fiber_0, l0_fiber_1],
                travel_paths=[l0_fiber_travel],
            ),
            LayerPaths(
                index=1,
                resin_paths=[l1_resin],
                fiber_paths=[l1_fiber_0, l1_fiber_1],
            ),
        ],
    )


def test_fiber_lead_in_params_validation_and_persistence(tmp_path: Path):
    defaults = FiberProcessParams()
    assert defaults.lead_in_enabled is False
    assert defaults.lead_in_distance_mm == pytest.approx(3.0)
    assert defaults.lead_in_feed_mm_s == pytest.approx(5.0)

    with pytest.raises(ValueError, match="lead_in_distance_mm"):
        FiberProcessParams(lead_in_enabled=True, lead_in_distance_mm=-1.0)
    with pytest.raises(ValueError, match="lead_in_distance_mm"):
        FiberProcessParams(lead_in_enabled=True, lead_in_distance_mm=float("nan"))
    with pytest.raises(ValueError, match="lead_in_feed_mm_s"):
        FiberProcessParams(lead_in_enabled=True, lead_in_feed_mm_s=0.0)
    with pytest.raises(ValueError, match="lead_in_feed_mm_s"):
        FiberProcessParams(lead_in_enabled=True, lead_in_feed_mm_s=-2.0)
    with pytest.raises(ValueError, match="lead_in_feed_mm_s"):
        FiberProcessParams(lead_in_enabled=True, lead_in_feed_mm_s=float("nan"))

    # Legacy JSON without lead_in fields loads cleanly: explicit fiber feed
    # derives half speed as lead-in default, empty dict keeps dataclass default.
    legacy_empty = process_params_from_dict({})
    assert legacy_empty.fiber.lead_in_feed_mm_s == pytest.approx(5.0)

    legacy = process_params_from_dict({"fiber": {"feed_mm_s": 12.0}})
    assert legacy.fiber.lead_in_enabled is False
    assert legacy.fiber.lead_in_distance_mm == pytest.approx(3.0)
    assert legacy.fiber.lead_in_feed_mm_s == pytest.approx(6.0)

    # Round-trip save/load preserves enabled state, distance, and lead-in feed.
    configured = ProcessParams(
        fiber=FiberProcessParams(
            lead_in_enabled=True,
            lead_in_distance_mm=4.5,
            lead_in_feed_mm_s=3.5,
        )
    )
    cfg_path = tmp_path / "print_params.json"
    save_print_params(configured, cfg_path)
    loaded = load_print_params(cfg_path)
    assert loaded.fiber.lead_in_enabled is True
    assert loaded.fiber.lead_in_distance_mm == pytest.approx(4.5)
    assert loaded.fiber.lead_in_feed_mm_s == pytest.approx(3.5)


def test_outward_direction_and_quarter_arc_geometry_cases():
    outer = _rect_ring(0.0, 0.0, 30.0, 20.0, 0.5)
    footprint = build_part_footprint_from_xy_paths([outer], ["outer_contour"])

    # Case 1: Start near left edge going +X -> -t0 = (-1, 0) lands outside.
    plan_edge = plan_fiber_lead_in(
        [Position(1.0, 10.0, 0.6, 0, 0, 0), Position(20.0, 10.0, 0.6, 0, 0, 0)],
        distance_mm=3.0,
        footprint=footprint,
    )
    assert plan_edge is not None
    assert plan_edge.used_tangent_direction is True
    assert plan_edge.start_pose.x == pytest.approx(-2.0)
    assert plan_edge.start_pose.y == pytest.approx(10.0)
    assert plan_edge.start_pose.z == pytest.approx(3.6)

    # Verify Bezier quarter-circle radial accuracy (< 0.002 mm at R=3 mm) and z >= z0.
    b0 = np.array([plan_edge.start_pose.x, plan_edge.start_pose.y, plan_edge.start_pose.z])
    b1, b2, b3 = [np.array([p.x, p.y, p.z]) for p in plan_edge.control_points]
    center = b3 + np.array([0.0, 0.0, 3.0])
    for u in np.linspace(0.0, 1.0, 41):
        om = 1.0 - u
        pt = (om**3) * b0 + 3 * (om**2) * u * b1 + 3 * om * (u**2) * b2 + (u**3) * b3
        assert abs(float(np.linalg.norm(pt - center)) - 3.0) < 0.002
        assert pt[2] >= 0.6 - 1e-9

    # Case 2: Start near bottom edge moving +X -> -t0 stays inside, must deflect toward -Y outside.
    plan_boundary = plan_fiber_lead_in(
        [Position(15.0, 1.0, 0.6, 0, 0, 0), Position(25.0, 1.0, 0.6, 0, 0, 0)],
        distance_mm=3.0,
        footprint=footprint,
    )
    assert plan_boundary is not None
    assert plan_boundary.used_tangent_direction is False
    assert not footprint.contains_xy(plan_boundary.start_pose.x, plan_boundary.start_pose.y)
    assert plan_boundary.start_pose.y < 0.0
    assert plan_boundary.start_pose.x < 15.0  # stays biased toward -t0 (-X)
    assert plan_boundary.start_pose.z == pytest.approx(3.6)

    # Case 3: Deep interior start (> 3 mm from all edges) -> falls back to -t0.
    plan_interior = plan_fiber_lead_in(
        [Position(15.0, 10.0, 0.6, 0, 0, 0), Position(22.0, 10.0, 0.6, 0, 0, 0)],
        distance_mm=3.0,
        footprint=footprint,
    )
    assert plan_interior is not None
    assert plan_interior.used_tangent_direction is True
    assert plan_interior.start_pose.x == pytest.approx(12.0)
    assert plan_interior.start_pose.y == pytest.approx(10.0)
    assert plan_interior.start_pose.z == pytest.approx(3.6)

    # Case 4: Curved surface uphill vs downhill never dips below start z0.
    for b_deg in (15.0, -15.0):
        plan_curved = plan_fiber_lead_in(
            [Position(1.0, 10.0, 2.0, 0.0, b_deg, 0.0), Position(20.0, 10.0, 2.0, 0.0, b_deg, 0.0)],
            distance_mm=3.0,
            footprint=footprint,
        )
        assert plan_curved is not None
        all_pts = [plan_curved.start_pose, *plan_curved.control_points]
        assert min(p.z for p in all_pts) >= 2.0 - 1e-9
        assert all(p.b == pytest.approx(b_deg) for p in all_pts)


def test_disabled_lead_in_is_byte_identical_to_default(tmp_path: Path):
    job = _dual_material_multi_fiber_job()
    p_default = ProcessParams(primeline_enabled=False, start_x_mm=10.0, start_y_mm=10.0)
    p_explicit_off = ProcessParams(
        primeline_enabled=False,
        start_x_mm=10.0,
        start_y_mm=10.0,
        fiber=FiberProcessParams(lead_in_enabled=False, lead_in_distance_mm=5.0),
    )
    cmds_a = source_job_to_parsed_commands(job, p_default)
    cmds_b = source_job_to_parsed_commands(job, p_explicit_off)
    assert len(cmds_a) == len(cmds_b)
    assert not any(
        isinstance(c, GlobalCurveCommand) and c.raw == FIBER_LEAD_IN_ARC_RAW
        for c in cmds_b
    )
    out_a = tmp_path / "a.npz"
    out_b = tmp_path / "b.npz"
    export_npz(cmds_a, str(out_a), dt=0.004, enable_extrude_wait=True, external_npz_cut_absolute_e=True)
    export_npz(cmds_b, str(out_b), dt=0.004, enable_extrude_wait=True, external_npz_cut_absolute_e=True)
    assert out_a.read_bytes() == out_b.read_bytes()


def test_enabled_lead_in_uses_fiber_feed_and_matches_serial_parallel_bytes(tmp_path: Path):
    job = _dual_material_multi_fiber_job(curved=False)
    params = ProcessParams(
        primeline_enabled=False,
        start_x_mm=10.0,
        start_y_mm=10.0,
        travel_feed_mm_s=15.0,
        first_layer_travel_feed_mm_s=15.0,
        fiber=FiberProcessParams(
            feed_mm_s=8.0,
            first_layer_feed_mm_s=6.0,
            lead_in_enabled=True,
            lead_in_distance_mm=3.0,
            lead_in_feed_mm_s=4.0,
        ),
        export=CoreExportParams(
            cut_lift_mm=20.0,
            cut_retract_ratio=0.5,
            tool_change_safe_lift_mm=20.0,
            external_npz_cut_absolute_e=True,
        ),
    )
    commands = source_job_to_parsed_commands(job, params)
    arc_cmds = [c for c in commands if isinstance(c, GlobalCurveCommand) and c.raw == FIBER_LEAD_IN_ARC_RAW]
    assert len(arc_cmds) == 4  # 2 fiber strokes on layer 0 + 2 on layer 1
    # All lead-in arcs use the dedicated lead_in_feed_mm_s (4 mm/s = 240 mm/min),
    # independent of first-layer/regular fiber print feeds (6 / 8 mm/s).
    for arc in arc_cmds:
        assert arc.feedrate == pytest.approx(240.0)
    assert all(c.delta_e == 0.0 and c.e_val == 0.0 for c in arc_cmds)
    # Old low-altitude fiber_travel must not be emitted when lead-in is active.
    assert not any(isinstance(c, MoveCommand) and c.raw == "external_npz_fiber_travel" for c in commands)
    assert sum(1 for c in commands if isinstance(c, MoveCommand) and c.raw == FIBER_LEAD_IN_APPROACH_RAW) == 4

    serial = tmp_path / "serial.npz"
    parallel = tmp_path / "parallel.npz"
    kwargs = dict(
        dt=0.004,
        chunk_size=1_000_000,
        default_feed_mm_s=params.travel_feed_mm_s,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
        cut_lift_mm=20.0,
        cut_retract_ratio=0.5,
        tool_change_safe_lift_mm=20.0,
    )
    export_npz(commands, str(serial), **kwargs)
    try:
        export_npz_parallel_by_layer(
            commands, str(parallel), max_workers=2, reuse_workers=False, **kwargs
        )
    finally:
        shutdown_parallel_worker_pool()

    assert serial.read_bytes() == parallel.read_bytes()
    assert validate_z_safety_npz(serial)["ok"] is True

    # Verify each lead-in arc is continuous, zero-extrusion, and has independent path_id.
    data = _load_npz(serial)
    roles = _decode_vocab(data, "core_injection_role")
    lead_code = next(code for code, name in roles.items() if name == "fiber_lead_in_arc")
    lead_mask = (data["event_flag"] == 0) & (data["core_injection_role"] == lead_code)
    lead_pids = np.unique(data["path_id"][lead_mask])
    assert len(lead_pids) == 4
    for pid in lead_pids:
        seg_idx = np.flatnonzero((data["event_flag"] == 0) & (data["path_id"] == pid))
        assert len(seg_idx) > 10
        assert np.allclose(data["e"][seg_idx], 0.0, atol=1e-9)
        # First point is P_lead (lifted by 3 mm), last point is P0 (at fiber z).
        assert float(data["z"][seg_idx[0]] - data["z"][seg_idx[-1]]) == pytest.approx(3.0, abs=1e-3)
        # Z descends monotonically along the quarter-circle arc.
        assert np.all(np.diff(data["z"][seg_idx]) <= 1e-5)
        # Sampled 4 ms step speed along the arc stays bounded by lead_in_feed_mm_s (4 mm/s).
        arc_xyz = np.column_stack([data["x"][seg_idx], data["y"][seg_idx], data["z"][seg_idx]]).astype(np.float64)
        arc_speeds = np.linalg.norm(np.diff(arc_xyz, axis=0), axis=1) / 0.004
        assert float(np.max(arc_speeds)) <= 4.0 + 0.15

    # Check global 4 ms RSI step continuity (<= 25 mm/s * 0.004 s = 0.1 mm).
    rsi = data["event_flag"] == 0
    xyz = np.column_stack([data["x"][rsi], data["y"][rsi], data["z"][rsi]]).astype(np.float64)
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    assert float(np.max(steps)) <= 25.0 * 0.004 + 2e-5
