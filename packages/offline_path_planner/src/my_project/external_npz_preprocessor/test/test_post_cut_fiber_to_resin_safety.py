"""Regression tests for fiber CUT -> resin tool-change safety and Z boundary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from external_npz_preprocessor.converter import (
    _source_travel_for_resin_path,
    source_job_to_parsed_commands,
)
from external_npz_preprocessor.process_params import ProcessParams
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
from path_processing_core.types import MCommand, MoveCommand, ToolChangeCommand
from path_processing_core.z_safety import (
    ZSafetyViolationError,
    validate_z_safety_arrays,
    validate_z_safety_npz,
)


def _decode_vocab(data: dict[str, np.ndarray], name: str) -> dict[int, str]:
    return {
        int(v): k.decode("utf-8").rstrip("\x00")
        for k, v in zip(data[f"{name}_vocab_keys"], data[f"{name}_vocab_vals"])
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def _two_layer_prusa_like_job(*, include_multi_segment_travel: bool = True) -> SourceJob:
    """Build a 2-layer dual-material job with Prusa-style resin source travels.

    Layer 1's resin source travel intentionally starts at Layer 0's old resin
    endpoint and detours through an intermediate waypoint (matching Prusa
    min_travel=False / avoid-crossing routes).
    """
    layer0_resin = MaterialPath(
        material="R",
        order=0,
        points=np.asarray(
            [
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                [20.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                [20.0, 10.0, 0.5, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    layer0_fiber = MaterialPath(
        material="F",
        order=0,
        points=np.asarray(
            [
                [5.0, 2.0, 0.6, 0.0, 0.0, 0.0],
                [15.0, 8.0, 0.6, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    layer1_resin = MaterialPath(
        material="R",
        order=0,
        points=np.asarray(
            [
                [0.0, 10.0, 1.0, 0.0, 0.0, 0.0],
                [20.0, 10.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    travel_pts = (
        [
            [20.0, 10.0, 1.0, 0.0, 0.0, 0.0],
            [10.0, 15.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 1.0, 0.0, 0.0, 0.0],
        ]
        if include_multi_segment_travel
        else [
            [20.0, 10.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )
    layer1_travel = TravelPath(
        order=0,
        points=np.asarray(travel_pts, dtype=np.float64),
    )
    return SourceJob(
        meta={
            "motion_order": {
                "0": [{"kind": "deposit", "index": 0}],
                "1": [
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 0},
                ],
            }
        },
        layers=[
            LayerPaths(index=0, resin_paths=[layer0_resin], fiber_paths=[layer0_fiber]),
            LayerPaths(
                index=1,
                resin_paths=[layer1_resin],
                travel_paths=[layer1_travel],
            ),
        ],
    )


def test_converter_emits_no_pre_tool_change_lift_and_no_source_travel_after_fiber_cut():
    job = _two_layer_prusa_like_job(include_multi_segment_travel=True)
    params = ProcessParams(primeline_enabled=False, start_x_mm=0.0, start_y_mm=0.0)
    commands = source_job_to_parsed_commands(job, params)

    cut_idx = next(
        i for i, c in enumerate(commands) if isinstance(c, MCommand) and c.code.upper() == "CUT"
    )
    tc_resin_idx = next(
        i
        for i, c in enumerate(commands)
        if i > cut_idx and isinstance(c, ToolChangeCommand) and c.tool == 1
    )
    between_cut_and_tc = commands[cut_idx + 1 : tc_resin_idx]
    assert not any(
        isinstance(c, MoveCommand) and not c.is_pure_state_change
        for c in between_cut_and_tc
    ), "CUT -> tool_change_resin must not emit any spatial travel (such as layer_lift)"

    next_print_idx = next(
        i
        for i, c in enumerate(commands)
        if i > tc_resin_idx and isinstance(c, MoveCommand) and c.type == "PRINT"
    )
    post_tc_moves = [
        c
        for c in commands[tc_resin_idx + 1 : next_print_idx]
        if isinstance(c, MoveCommand) and not c.is_pure_state_change
    ]
    assert len(post_tc_moves) == 1
    assert post_tc_moves[0].raw == "external_npz_travel"
    assert post_tc_moves[0].pos.x == pytest.approx(0.0)
    assert post_tc_moves[0].pos.y == pytest.approx(10.0)
    assert post_tc_moves[0].pos.z == pytest.approx(1.0)


def test_source_travel_for_resin_path_respects_explicit_motion_order_without_fallback():
    layer = LayerPaths(
        index=1,
        resin_paths=[
            MaterialPath(
                "R",
                0,
                np.asarray([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0]], dtype=np.float64),
            ),
            MaterialPath(
                "R",
                1,
                np.asarray([[20.0, 0.0, 1.0], [30.0, 0.0, 1.0]], dtype=np.float64),
            ),
        ],
        travel_paths=[
            TravelPath(
                0,
                np.asarray([[10.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64),
            )
        ],
    )
    job = SourceJob(
        meta={
            "motion_order": {
                "1": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                ]
            }
        },
        layers=[layer],
    )
    assert _source_travel_for_resin_path(job, layer, 0) is None
    assert _source_travel_for_resin_path(job, layer, 1) is layer.travel_paths[0]


@pytest.mark.parametrize(
    ("cut_lift", "safe_lift", "expected_event_z", "expect_pre_rows"),
    [
        (20.0, 20.0, 20.6, False),  # equal: deduplicated, zero redundant lift
        (10.0, 20.0, 20.6, True),   # cut < safe: top up exact 10 mm shortfall
        (25.0, 20.0, 25.6, False),  # cut > safe: keep 25.6 mm high pose, never descend
    ],
)
def test_plan_b_post_cut_dedup_and_direct_bridge(
    tmp_path: Path,
    cut_lift: float,
    safe_lift: float,
    expected_event_z: float,
    expect_pre_rows: bool,
):
    job = _two_layer_prusa_like_job(include_multi_segment_travel=True)
    params = ProcessParams(primeline_enabled=False, start_x_mm=0.0, start_y_mm=0.0)
    commands = source_job_to_parsed_commands(job, params)
    out = tmp_path / f"plan_b_{cut_lift}_{safe_lift}.npz"
    export_npz(
        commands,
        str(out),
        dt=0.02,
        default_feed_mm_s=params.travel_feed_mm_s,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
        cut_lift_mm=cut_lift,
        tool_change_safe_lift_mm=safe_lift,
    )

    safety = validate_z_safety_npz(out)
    assert safety["ok"] is True
    assert safety["planar_monotonic"] is True

    data = _load_npz(out)
    events = _decode_vocab(data, "event_type")
    roles = _decode_vocab(data, "core_injection_role")
    role_names = np.asarray([roles[int(v)] for v in data["core_injection_role"]])
    event_names = np.asarray([
        events[int(v)] if int(data["event_flag"][i]) else ""
        for i, v in enumerate(data["event_type"])
    ])

    cut_ev = int(np.flatnonzero(event_names == "cut")[0])
    tc_ev = int(np.flatnonzero(event_names == "tool_change_resin")[0])
    tc_bid = int(data["core_injection_block_id"][tc_ev])

    # Monotonic non-decreasing from CUT peak to tool_change_resin.
    cut_peak_z = float(np.max(data["z"][cut_ev:tc_ev]))
    assert float(data["z"][tc_ev]) == pytest.approx(expected_event_z, abs=1e-4)
    assert float(data["z"][tc_ev]) >= cut_peak_z - 1e-4

    # Pre-lift exists if and only if cut_lift < safe_lift.
    pre_idx = np.flatnonzero(
        (data["core_injection_block_id"] == tc_bid) & (role_names == "tool_change_pre")
    )
    assert (pre_idx.size > 0) == expect_pre_rows

    # Single direct bridge from high pose straight to Layer 1 resin start (0, 10, 1.0).
    br_idx = np.flatnonzero(
        (data["core_injection_block_id"] == tc_bid)
        & (role_names == "tool_change_bridge")
    )
    assert br_idx.size > 0
    assert float(data["z"][br_idx[0]]) == pytest.approx(expected_event_z, abs=1e-4)
    assert np.allclose(
        [data["x"][br_idx[-1]], data["y"][br_idx[-1]], data["z"][br_idx[-1]]],
        [0.0, 10.0, 1.0],
        atol=1e-4,
    )
    # No lingering low-altitude tool_change_post travel after bridge.
    post_idx = np.flatnonzero(
        (data["core_injection_block_id"] == tc_bid)
        & (role_names == "tool_change_post")
        & (data["event_flag"] == 0)
    )
    assert post_idx.size == 0

    manifest = json.loads(str(data["core_injection_manifest"].item()))
    tc_block = next(b for b in manifest["blocks"] if int(b["id"]) == tc_bid)
    assert tc_block.get("after_fiber_cut") is True
    assert tc_block.get("printed_max_ref_z") == pytest.approx(0.6)


def test_curved_valley_tops_up_to_peak_plus_safe_lift_and_matches_parallel_bytes(
    tmp_path: Path,
):
    # Layer 0 has a resin crest at z=3.0 and a fiber stroke ending in a curved
    # valley at z=1.0 with tilt B=15 deg. With cut_lift=20, CUT reaches z=21.0,
    # which is 2.0 mm shy of crest(3.0)+safe_lift(20.0)=23.0 -> Plan B tops up 2 mm.
    layer0_resin = MaterialPath(
        "R",
        0,
        np.asarray(
            [
                [0.0, 0.0, 1.0, 0.0, 10.0, 0.0],
                [10.0, 0.0, 3.0, 0.0, 0.0, 0.0],
                [20.0, 0.0, 1.0, 0.0, -10.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    layer0_fiber = MaterialPath(
        "F",
        0,
        np.asarray(
            [
                [10.0, 2.0, 2.8, 0.0, 0.0, 0.0],
                [20.0, 2.0, 1.0, 0.0, 15.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    layer1_resin = MaterialPath(
        "R",
        0,
        np.asarray(
            [
                [0.0, 0.0, 1.5, 0.0, 10.0, 0.0],
                [10.0, 0.0, 3.5, 0.0, 0.0, 0.0],
                [20.0, 0.0, 1.5, 0.0, -10.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    layer1_inner_travel = TravelPath(
        0,
        np.asarray(
            [[20.0, 0.0, 1.5, 0.0, -10.0, 0.0], [20.0, 5.0, 1.5, 0.0, -10.0, 0.0]],
            dtype=np.float64,
        ),
    )
    layer1_resin_2 = MaterialPath(
        "R",
        1,
        np.asarray(
            [
                [20.0, 5.0, 1.5, 0.0, -10.0, 0.0],
                [10.0, 5.0, 3.5, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    job = SourceJob(
        meta={
            "motion_order": {
                "0": [{"kind": "deposit", "index": 0}],
                "1": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                ],
            }
        },
        layers=[
            LayerPaths(index=0, resin_paths=[layer0_resin], fiber_paths=[layer0_fiber]),
            LayerPaths(
                index=1,
                resin_paths=[layer1_resin, layer1_resin_2],
                travel_paths=[layer1_inner_travel],
            ),
        ],
    )
    params = ProcessParams(primeline_enabled=False)
    commands = source_job_to_parsed_commands(job, params)
    serial = tmp_path / "curved_serial.npz"
    parallel = tmp_path / "curved_parallel.npz"
    kwargs = dict(
        dt=0.02,
        chunk_size=1_000_000,
        default_feed_mm_s=params.travel_feed_mm_s,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
        cut_lift_mm=20.0,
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

    data = _load_npz(serial)
    events = _decode_vocab(data, "event_type")
    event_names = np.asarray([
        events[int(v)] if int(data["event_flag"][i]) else ""
        for i, v in enumerate(data["event_type"])
    ])
    cut_ev = int(np.flatnonzero(event_names == "cut")[0])
    tc_ev = int(np.flatnonzero(event_names == "tool_change_resin")[0])
    # Must top up from CUT 21.0 mm to crest(3.0) + safe_lift(20.0) = 23.0 mm
    # while keeping ABC flattened at (0, 0, 0).
    assert float(data["z"][tc_ev]) == pytest.approx(23.0, abs=1e-4)
    assert np.allclose(
        [data["a"][tc_ev], data["b"][tc_ev], data["c"][tc_ev]],
        [0.0, 0.0, 0.0],
        atol=1e-4,
    )
    cut_peak = cut_ev + int(np.argmax(data["z"][cut_ev:tc_ev]))
    assert np.all(np.diff(data["z"][cut_peak : tc_ev + 1]) >= -1e-4)


def test_resin_only_layer_transition_keeps_upward_layer_lift_and_never_drops():
    upward_job = SourceJob(
        meta={
            "motion_order": {
                "0": [{"kind": "deposit", "index": 0}],
                "1": [{"kind": "travel", "index": 0}, {"kind": "deposit", "index": 0}],
            }
        },
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray([[0, 0, 0.5, 0, 0, 0], [10, 0, 0.5, 0, 0, 0]], float),
                    )
                ],
            ),
            LayerPaths(
                index=1,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray([[0, 5, 1.0, 0, 0, 0], [10, 5, 1.0, 0, 0, 0]], float),
                    )
                ],
                travel_paths=[
                    TravelPath(
                        0,
                        np.asarray([[10, 0, 1.0, 0, 0, 0], [0, 5, 1.0, 0, 0, 0]], float),
                    )
                ],
            ),
        ],
    )
    params = ProcessParams(primeline_enabled=False, start_x_mm=0.0, start_y_mm=0.0)
    cmds_up = source_job_to_parsed_commands(upward_job, params)
    assert any(
        isinstance(c, MoveCommand) and c.raw == "external_npz_layer_lift"
        for c in cmds_up
    )

    downward_start_job = SourceJob(
        meta={
            "motion_order": {
                "0": [{"kind": "deposit", "index": 0}],
                "1": [{"kind": "travel", "index": 0}, {"kind": "deposit", "index": 0}],
            }
        },
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray([[0, 0, 2.0, 0, 0, 0], [10, 0, 2.0, 0, 0, 0]], float),
                    )
                ],
            ),
            LayerPaths(
                index=1,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray([[0, 5, 1.5, 0, 0, 0], [10, 5, 1.5, 0, 0, 0]], float),
                    )
                ],
                travel_paths=[
                    TravelPath(
                        0,
                        np.asarray([[10, 0, 1.5, 0, 0, 0], [0, 5, 1.5, 0, 0, 0]], float),
                    )
                ],
            ),
        ],
    )
    cmds_down = source_job_to_parsed_commands(downward_start_job, params)
    assert not any(
        isinstance(c, MoveCommand) and c.raw == "external_npz_layer_lift"
        for c in cmds_down
    )


def test_z_safety_validator_rejects_violations(tmp_path: Path):
    job = _two_layer_prusa_like_job(include_multi_segment_travel=False)
    params = ProcessParams(primeline_enabled=False)
    commands = source_job_to_parsed_commands(job, params)
    out = tmp_path / "valid.npz"
    export_npz(
        commands,
        str(out),
        dt=0.02,
        default_feed_mm_s=params.travel_feed_mm_s,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
        cut_lift_mm=20.0,
        tool_change_safe_lift_mm=20.0,
    )
    base = _load_npz(out)
    mt_vocab = _decode_vocab(base, "move_type")
    ev_vocab = _decode_vocab(base, "event_type")
    role_vocab = _decode_vocab(base, "core_injection_role")
    manifest = json.loads(str(base["core_injection_manifest"].item()))

    event_names = np.asarray([
        ev_vocab[int(v)] if int(base["event_flag"][i]) else ""
        for i, v in enumerate(base["event_type"])
    ])
    role_names = np.asarray([role_vocab[int(v)] for v in base["core_injection_role"]])
    tc_ev = int(np.flatnonzero(event_names == "tool_change_resin")[0])
    br_idx = np.flatnonzero(role_names == "tool_change_bridge")

    # 1) Planar floor dip below already-printed layer height (0.6 mm).
    bad_floor = {k: v.copy() for k, v in base.items()}
    bad_floor["z"][int(br_idx[-1])] = 0.2
    with pytest.raises(ZSafetyViolationError, match="dipped below printed height"):
        validate_z_safety_arrays(
            bad_floor,
            move_type_vocab=mt_vocab,
            event_type_vocab=ev_vocab,
            role_vocab=role_vocab,
            manifest=manifest,
            tool_change_safe_lift_mm=20.0,
        )

    # 2) Post-CUT descent before tool_change_resin (simulating Bug 1).
    bad_descent = {k: v.copy() for k, v in base.items()}
    bad_descent["z"][tc_ev - 1] = 1.0
    with pytest.raises(ZSafetyViolationError, match="post-CUT motion descended"):
        validate_z_safety_arrays(
            bad_descent,
            move_type_vocab=mt_vocab,
            event_type_vocab=ev_vocab,
            role_vocab=role_vocab,
            manifest=manifest,
            tool_change_safe_lift_mm=20.0,
        )

    # 3) Post-CUT tool_change_resin height below printed_max + safe_lift.
    bad_tc_height = {k: v.copy() for k, v in base.items()}
    cut_ev = int(np.flatnonzero(event_names == "cut")[0])
    bad_tc_height["z"][cut_ev : tc_ev + 1] = np.minimum(
        bad_tc_height["z"][cut_ev : tc_ev + 1], 10.0
    )
    with pytest.raises(ZSafetyViolationError, match="below printed_max_z"):
        validate_z_safety_arrays(
            bad_tc_height,
            move_type_vocab=mt_vocab,
            event_type_vocab=ev_vocab,
            role_vocab=role_vocab,
            manifest=manifest,
            tool_change_safe_lift_mm=20.0,
        )
