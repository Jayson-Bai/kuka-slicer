import numpy as np
import pytest

from external_npz_preprocessor.converter import source_job_to_parsed_commands
from external_npz_preprocessor.process_params import (
    FiberProcessParams,
    ProcessParams,
    ResinProcessParams,
)
from external_npz_preprocessor.source_npz import (
    LayerPaths,
    MaterialPath,
    SourceJob,
    TravelPath,
)
from path_processing_core.types import (
    ExtrudeWait,
    GlobalCurveCommand,
    MCommand,
    MoveCommand,
    ResetECommand,
    ToolChangeCommand,
)


def _path(material: str, points, extrusion=None) -> MaterialPath:
    points = np.asarray(points, dtype=np.float32)
    if points.shape[1] == 3:
        points = np.hstack((points, np.zeros((len(points), 3), dtype=np.float32)))
    return MaterialPath(
        material=material,
        order=0,
        points=points,
        extrusion=(None if extrusion is None else np.asarray(extrusion, dtype=np.float32)),
    )


def _job(*, resin_paths=(), fiber_paths=(), travel_paths=()) -> SourceJob:
    return SourceJob(
        meta={},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=list(resin_paths),
                fiber_paths=list(fiber_paths),
                travel_paths=list(travel_paths),
            )
        ],
    )


def _print_moves(commands):
    return [
        command
        for command in commands
        if isinstance(command, MoveCommand) and command.type == "PRINT"
    ]


def _travel_moves(commands):
    return [
        command
        for command in commands
        if isinstance(command, MoveCommand) and command.type == "TRAVEL"
    ]


@pytest.mark.parametrize("with_source_travel", [False, True])
def test_resin_layer_end_wipe_moves_five_mm_toward_nearest_y_boundary_after_retract(with_source_travel):
    source_travels = (
        [TravelPath(order=0, points=_path("R", [[0, 0, 0.5], [1, 0, 0.5]]).points)]
        if with_source_travel else []
    )
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[0, 0, 0.5], [4, 0, 0.5], [4, 3, 0.5]])],
            fiber_paths=[_path("F", [[8, 1, 0.6], [9, 1, 0.6]])],
            travel_paths=source_travels,
        ),
        ProcessParams(primeline_enabled=False, start_x_mm=0.0, start_y_mm=0.0),
    )
    wipes = [
        cmd for cmd in commands
        if isinstance(cmd, MoveCommand)
        and cmd.raw == "external_npz_resin_layer_end_wipe"
    ]
    assert [(cmd.start_pos.x, cmd.start_pos.y, cmd.pos.x, cmd.pos.y) for cmd in wipes] == [
        (pytest.approx(4.0), pytest.approx(3.0), pytest.approx(4.0), pytest.approx(8.0)),
    ]
    assert all(cmd.delta_e == 0.0 for cmd in wipes)
    retract_index = max(
        index for index, cmd in enumerate(commands[:commands.index(wipes[0])])
        if isinstance(cmd, ExtrudeWait) and cmd.raw == "external_npz_retract"
    )
    assert retract_index < commands.index(wipes[0])
    next_move = next(
        cmd for cmd in commands[commands.index(wipes[-1]) + 1:]
        if isinstance(cmd, MoveCommand)
    )
    assert next_move.start_pos == wipes[-1].pos


def test_short_resin_stroke_still_wipes_full_five_mm_in_y():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[0, 0, 0.5], [0, 0, 0.5], [3, 0, 0.5]])],
            fiber_paths=[_path("F", [[8, 1, 0.6], [9, 1, 0.6]])],
        ),
        ProcessParams(primeline_enabled=False, start_x_mm=0.0, start_y_mm=0.0),
    )
    wipes = [
        cmd for cmd in commands
        if isinstance(cmd, MoveCommand)
        and cmd.raw == "external_npz_resin_layer_end_wipe"
    ]
    assert len(wipes) == 1
    assert wipes[0].start_pos.x == pytest.approx(3.0)
    assert wipes[0].pos.x == pytest.approx(3.0)
    assert wipes[0].pos.y - wipes[0].start_pos.y == pytest.approx(5.0)


@pytest.mark.parametrize("end_y,expected_delta", [(0, -5), (20, 5), (10, 5)])
def test_y_wipe_uses_whole_layer_bounds_and_preserves_endpoint_z_and_abc(end_y, expected_delta):
    commands = source_job_to_parsed_commands(
        _job(resin_paths=[
            _path("R", [[0, 0, 0.5, 0, 0, 0], [2, 20, 0.5, 0, 0, 0]]),
            _path("R", [[4, 11, 0.6, 1, 2, 3], [6, end_y, 0.9, 4, 5, 6]]),
        ], fiber_paths=[_path("F", [[8, 1, 1], [9, 1, 1]])]),
        ProcessParams(primeline_enabled=True),
    )
    wipe = next(cmd for cmd in commands if getattr(cmd, "raw", "") == "external_npz_resin_layer_end_wipe")
    assert wipe.pos.y - wipe.start_pos.y == pytest.approx(expected_delta)
    for name in ("x", "z", "a", "b", "c"):
        assert getattr(wipe.pos, name) == getattr(wipe.start_pos, name)


@pytest.mark.parametrize("feed", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_travel_feed(feed):
    with pytest.raises(ValueError, match="travel_feed_mm_s"):
        source_job_to_parsed_commands(
            _job(resin_paths=[_path("R", [[0, 0, 0.5], [1, 0, 0.5]])]),
            ProcessParams(travel_feed_mm_s=feed),
        )


def test_print_paths_remain_moves_with_source_xyz_and_material_metadata():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[0, 0, 2.5], [10, 0, 2.6]])],
            fiber_paths=[_path("F", [[10, 0, 3.1], [10, 4, 3.3]])],
        ),
        ProcessParams(primeline_enabled=False),
    )

    moves = _print_moves(commands)

    assert [(move.subtype, move.start_pos.z, move.pos.z) for move in moves] == [
        ("RESIN_PRINT", pytest.approx(2.5), pytest.approx(2.6)),
        ("FIBER_PRINT", pytest.approx(3.1), pytest.approx(3.3)),
    ]
    assert [move.feedrate for move in moves] == [600.0, 900.0]
    assert not any(isinstance(command, GlobalCurveCommand) for command in commands)


def test_declared_continuous_source_path_keeps_a_distinct_core_subtype():
    continuous = _path(
        "R",
        [[0, 0, 0.5], [0.1, 0, 0.5], [0.2, 0.02, 0.5], [10, 0.02, 0.5]],
        extrusion=[0.0, 0.1, 0.2, 10.0],
    )
    generic = MaterialPath(
        material="R",
        order=1,
        points=np.asarray([[10, 0.02, 0.5, 0, 0, 0], [11, 0.02, 0.5, 0, 0, 0]], dtype=np.float32),
        extrusion=np.asarray([0.0, 1.0], dtype=np.float32),
    )
    job = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["brim", "generic"]}},
            "continuous_deposition_roles": {"R": ["brim"]},
        },
        layers=[LayerPaths(index=0, resin_paths=[continuous, generic])],
    )

    moves = _print_moves(source_job_to_parsed_commands(job, ProcessParams(primeline_enabled=False)))

    assert [move.subtype for move in moves] == [
        "CONTINUOUS_SOURCE_PRINT",
        "CONTINUOUS_SOURCE_PRINT",
        "CONTINUOUS_SOURCE_PRINT",
        "RESIN_PRINT",
    ]
    assert [move.source_path_id for move in moves] == [
        "external-source:0:R:0",
        "external-source:0:R:0",
        "external-source:0:R:0",
        "external-source:0:R:1",
    ]


def test_fiber_paths_do_not_redefine_resin_start_xy_origin():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[20, 30, 0.5], [25, 30, 0.5]])],
            fiber_paths=[_path("F", [[-100, -100, 0.6], [-99, -100, 0.6]])],
        ),
        ProcessParams(primeline_enabled=False, start_x_mm=10.0, start_y_mm=15.0),
    )

    resin_move = next(move for move in _print_moves(commands) if move.subtype == "RESIN_PRINT")

    assert (resin_move.start_pos.x, resin_move.start_pos.y) == pytest.approx((10.0, 15.0))


def test_prusa_source_e_profile_is_preserved_per_move_before_core_fitting():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[
                _path(
                    "R",
                    [[0, 0, 0.5], [5, 0, 0.5], [10, 0, 0.5]],
                    extrusion=[100.0, 103.0, 111.0],
                )
            ]
        ),
        ProcessParams(primeline_enabled=False),
    )

    moves = _print_moves(commands)

    assert [move.delta_e for move in moves] == pytest.approx([3.0, 8.0])
    assert moves[-1].e_val - moves[0].e_val == pytest.approx(8.0)


def test_zero_e_segment_inside_material_path_stays_a_print_move():
    """Macro-partition connectors are print-context motion, never Travel."""

    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[
                _path(
                    "R",
                    [[0, 0, 0.5], [5, 0, 0.5], [5, 5, 0.5], [10, 5, 0.5]],
                    extrusion=[40.0, 43.0, 43.0, 47.0],
                )
            ]
        ),
        ProcessParams(primeline_enabled=False),
    )

    moves = _print_moves(commands)

    assert [move.delta_e for move in moves] == pytest.approx([3.0, 0.0, 4.0])
    assert moves[1].type == "PRINT"
    assert moves[1].cmd == "G1"
    assert not any(
        isinstance(command, MoveCommand)
        and command.type == "TRAVEL"
        and command.start_pos == moves[1].start_pos
        and command.pos == moves[1].pos
        for command in commands
    )


def test_collinear_source_travel_is_collapsed_before_core_handoff():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[4, 0, 0.5], [6, 0, 0.5]])],
            travel_paths=[
                TravelPath(
                    order=0,
                    points=np.asarray(
                        [
                            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                            [1.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                            [2.5, 0.0, 0.5, 0.0, 0.0, 0.0],
                            [4.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                        ],
                        dtype=np.float64,
                    ),
                )
            ],
        ),
        ProcessParams(primeline_enabled=False),
    )

    travels = _travel_moves(commands)

    assert len(travels) == 1
    assert travels[0].raw == "external_npz_prusa_travel"
    assert (travels[0].start_pos.x, travels[0].start_pos.y) == pytest.approx((6.0, 10.0))
    assert (travels[0].pos.x, travels[0].pos.y) == pytest.approx((10.0, 10.0))


def test_later_source_travels_do_not_suppress_origin_to_primeline_travel():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[20, 30, 0.5], [25, 30, 0.5]])],
            # This travel belongs to the following resin path.  Its presence
            # must not make the converter pretend the startup pose is already
            # at Primeline.
            travel_paths=[
                TravelPath(
                    order=0,
                    points=np.asarray(
                        [
                            [20.0, 30.0, 0.5, 0.0, 0.0, 0.0],
                            [21.0, 30.0, 0.5, 0.0, 0.0, 0.0],
                        ],
                        dtype=np.float64,
                    ),
                )
            ],
        ),
        ProcessParams(
            start_x_mm=10.0,
            start_y_mm=10.0,
            primeline_enabled=True,
            primeline_x_mm=0.0,
            primeline_y_mm=-5.0,
            primeline_length_mm=80.0,
        ),
    )

    primeline = next(
        command
        for command in commands
        if isinstance(command, MoveCommand)
        and command.raw == "external_npz_primeline"
    )
    startup = next(
        command
        for command in commands
        if isinstance(command, MoveCommand)
        and command.raw == "external_npz_start_xy_travel"
    )

    assert startup.type == "TRAVEL"
    assert (startup.start_pos.x, startup.start_pos.y) == pytest.approx((0.0, 0.0))
    assert (startup.pos.x, startup.pos.y) == pytest.approx((10.0, 5.0))
    assert startup.pos == primeline.start_pos


def test_turning_source_travel_keeps_hole_avoidance_waypoints():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[4, 2, 0.5], [6, 2, 0.5]])],
            travel_paths=[
                TravelPath(
                    order=0,
                    points=np.asarray(
                        [
                            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                            [0.0, 2.0, 0.5, 0.0, 0.0, 0.0],
                            [4.0, 2.0, 0.5, 0.0, 0.0, 0.0],
                        ],
                        dtype=np.float64,
                    ),
                )
            ],
        ),
        ProcessParams(primeline_enabled=False),
    )

    travels = _travel_moves(commands)

    assert len(travels) == 2
    np.testing.assert_allclose(
        [
            (move.start_pos.x, move.start_pos.y, move.pos.x, move.pos.y)
            for move in travels
        ],
        [
            (6.0, 8.0, 6.0, 10.0),
            (6.0, 10.0, 10.0, 10.0),
        ],
    )


def test_path_events_and_reset_boundaries_remain_outside_core_spline_input():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[0, 0, 0.5], [10, 0, 0.5]])],
            fiber_paths=[_path("F", [[10, 0, 0.6], [20, 0, 0.6]])],
        ),
        ProcessParams(primeline_enabled=False),
    )

    assert [command.tool for command in commands if isinstance(command, ToolChangeCommand)] == [1, 0]
    assert len(_print_moves(commands)) == 2
    assert any(
        isinstance(command, ResetECommand)
        and command.raw == "external_npz_path_reset"
        for command in commands
    )
    assert any(
        isinstance(command, MCommand) and command.code == "CUT"
        for command in commands
    )
    assert any(
        isinstance(command, ExtrudeWait) and command.raw == "external_npz_prime"
        for command in commands
    )


def test_logical_layers_stay_in_source_order_without_regrouping_by_z():
    job = SourceJob(
        meta={
            "layer_semantics": {
                "format": "logical_layer_v1",
                "layer_key": "logical_deposition_layer",
                "z_coordinate": "per_point_trajectory",
                "ordering": "ascending_layer_key_then_source_path_order",
                "reconstruct_layers_from_z": False,
            }
        },
        layers=[
            LayerPaths(index=0, resin_paths=[_path("R", [[0, 0, 1.4], [5, 0, 0.9]])]),
            LayerPaths(index=1, resin_paths=[_path("R", [[5, 0, 0.6], [10, 0, 1.8]])]),
        ],
    )

    moves = _print_moves(source_job_to_parsed_commands(job, ProcessParams(primeline_enabled=False)))

    assert [move.layer for move in moves] == [0, 1]
    assert [move.start_pos.z for move in moves] == pytest.approx([1.4, 0.6])


def test_first_layer_material_speeds_are_applied_to_move_commands():
    commands = source_job_to_parsed_commands(
        _job(
            resin_paths=[_path("R", [[0, 0, 0.5], [10, 0, 0.5]])],
            fiber_paths=[_path("F", [[10, 0, 0.6], [20, 0, 0.6]])],
        ),
        ProcessParams(
            primeline_enabled=False,
            resin=ResinProcessParams(feed_mm_s=11.0, first_layer_feed_mm_s=2.0),
            fiber=FiberProcessParams(feed_mm_s=12.0, first_layer_feed_mm_s=3.0),
        ),
    )

    assert [move.feedrate for move in _print_moves(commands)] == [120.0, 180.0]


def test_fiber_retract_and_prime_precede_approach_travel_while_resin_stays_after_travel():
    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[_path("R", [[0, 0, 0.5], [10, 0, 0.5]])],
                fiber_paths=[
                    _path("F", [[20, 5, 0.6], [30, 5, 0.6]]),
                    _path("F", [[40, 5, 0.6], [50, 5, 0.6]]),
                ],
            ),
            LayerPaths(
                index=1,
                resin_paths=[_path("R", [[0, 0, 1.0], [10, 0, 1.0]])],
                fiber_paths=[_path("F", [[25, 8, 1.1], [35, 8, 1.1]])],
            ),
        ],
    )
    params = ProcessParams(
        primeline_enabled=False,
        start_x_mm=0.0,
        start_y_mm=0.0,
        prime_settle_s=0.5,
        resin=ResinProcessParams(prime_length_mm=5.0, retract_length_mm=4.0),
        fiber=FiberProcessParams(prime_length_mm=12.0, retract_length_mm=10.0),
    )
    commands = source_job_to_parsed_commands(job, params)

    print_indices = [
        index
        for index, cmd in enumerate(commands)
        if isinstance(cmd, MoveCommand) and cmd.type == "PRINT"
    ]
    assert [commands[idx].subtype for idx in print_indices] == [
        "RESIN_PRINT",
        "FIBER_PRINT",
        "FIBER_PRINT",
        "RESIN_PRINT",
        "FIBER_PRINT",
    ]

    # Resin on layer 1 keeps travel -> prime -> prime_settle -> RESIN_PRINT.
    r1_slice = commands[print_indices[2] + 1 : print_indices[3]]
    r1_travel = max(
        i for i, cmd in enumerate(r1_slice)
        if isinstance(cmd, MoveCommand) and cmd.type == "TRAVEL"
    )
    r1_prime = next(
        i for i, cmd in enumerate(r1_slice)
        if isinstance(cmd, ExtrudeWait) and cmd.raw == "external_npz_prime"
    )
    assert r1_travel < r1_prime

    # Layer 0 first fiber: T0 -> G92 E0 -> prepare/initial_retract -> prime ->
    # prime_settle -> print_reset -> anchor -> TRAVEL(E=0) -> FIBER_PRINT.
    f0_wipe = next(
        index
        for index, cmd in enumerate(commands[: print_indices[1]])
        if isinstance(cmd, MoveCommand) and cmd.raw == "external_npz_resin_layer_end_wipe"
    )
    f0_slice = commands[f0_wipe + 1 : print_indices[1]]
    assert [cmd.raw for cmd in f0_slice] == [
        "T0",
        "G92 E0",
        "external_npz_fiber_prepare_reset",
        "external_npz_reset_anchor",
        "external_npz_fiber_initial_retract",
        "external_npz_fiber_prime_reset",
        "external_npz_reset_anchor",
        "external_npz_prime",
        "external_npz_prime_settle",
        "external_npz_fiber_print_reset",
        "external_npz_reset_anchor",
        "external_npz_travel",
    ]
    assert f0_slice[-1].type == "TRAVEL"
    assert f0_slice[-1].e_val == pytest.approx(0.0)
    assert f0_slice[-1].delta_e == pytest.approx(0.0)
    for cmd in f0_slice:
        if isinstance(cmd, ResetECommand):
            assert cmd.pose == commands[f0_wipe].pos

    # Layer 0 second fiber: TRAVEL goes straight into FIBER_PRINT with no extra UI prime/retract.
    assert commands[print_indices[2] - 1].type == "TRAVEL"
    assert not any(
        isinstance(cmd, ExtrudeWait)
        and cmd.raw in ("external_npz_prime", "external_npz_fiber_initial_retract")
        for cmd in commands[print_indices[1] + 1 : print_indices[2]]
    )

    # Layer 1 first fiber: prime executes before travel, with no second initial retract.
    f2_wipe = next(
        index
        for index in range(print_indices[3] + 1, print_indices[4])
        if isinstance(commands[index], MoveCommand)
        and commands[index].raw == "external_npz_resin_layer_end_wipe"
    )
    f2_slice = commands[f2_wipe + 1 : print_indices[4]]
    assert [cmd.raw for cmd in f2_slice] == [
        "T0",
        "G92 E0",
        "external_npz_fiber_prime_reset",
        "external_npz_reset_anchor",
        "external_npz_prime",
        "external_npz_prime_settle",
        "external_npz_fiber_print_reset",
        "external_npz_reset_anchor",
        "external_npz_travel",
    ]
    assert f2_slice[-1].e_val == pytest.approx(0.0)


def test_consecutive_fiber_only_layers_prepare_and_prime_before_travel():
    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(index=0, fiber_paths=[_path("F", [[10, 0, 0.6], [20, 0, 0.6]])]),
            LayerPaths(index=1, fiber_paths=[_path("F", [[30, 5, 0.8], [40, 5, 0.8]])]),
        ],
    )
    params = ProcessParams(
        primeline_enabled=False,
        start_x_mm=10.0,
        start_y_mm=10.0,
        prime_settle_s=0.2,
        fiber=FiberProcessParams(prime_length_mm=12.0, retract_length_mm=10.0),
    )
    commands = source_job_to_parsed_commands(job, params)
    print_indices = [
        index
        for index, cmd in enumerate(commands)
        if isinstance(cmd, MoveCommand) and cmd.type == "PRINT"
    ]
    assert len(print_indices) == 2

    # First fiber in a fiber-only job: T0, initial retract, prepare retract, prime,
    # settle, and print reset all complete before external_npz_start_xy_travel.
    t0_index = next(i for i, cmd in enumerate(commands) if isinstance(cmd, ToolChangeCommand))
    f0_slice = commands[t0_index : print_indices[0]]
    assert [cmd.raw for cmd in f0_slice] == [
        "T0",
        "G92 E0",
        "external_npz_retract",
        "external_npz_fiber_prepare_reset",
        "external_npz_reset_anchor",
        "external_npz_fiber_initial_retract",
        "external_npz_fiber_prime_reset",
        "external_npz_reset_anchor",
        "external_npz_prime",
        "external_npz_prime_settle",
        "external_npz_fiber_print_reset",
        "external_npz_reset_anchor",
        "external_npz_start_xy_travel",
    ]
    for cmd in f0_slice:
        if isinstance(cmd, ResetECommand):
            assert (cmd.pose.x, cmd.pose.y, cmd.pose.z) == pytest.approx((0.0, 0.0, 0.6))

    # Second fiber-only layer (no tool change): prime completes before external_npz_travel.
    f0_end_reset = max(
        index
        for index in range(print_indices[0] + 1, print_indices[1])
        if isinstance(commands[index], ResetECommand)
        and commands[index].raw == "external_npz_path_reset"
    )
    f1_slice = commands[f0_end_reset + 2 : print_indices[1]]
    assert [cmd.raw for cmd in f1_slice] == [
        "external_npz_fiber_prime_reset",
        "external_npz_reset_anchor",
        "external_npz_prime",
        "external_npz_prime_settle",
        "external_npz_fiber_print_reset",
        "external_npz_reset_anchor",
        "external_npz_travel",
    ]


def test_fiber_first_job_defers_explicit_startup_travel_and_keeps_layers_monotonic():
    startup = TravelPath(
        order=0,
        points=np.asarray(
            [
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                [15.0, 20.0, 0.5, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    job = SourceJob(
        meta={
            "startup_travel_count": 1,
            "startup_travel_source_frame": "normalized_prusa",
        },
        layers=[
            LayerPaths(index=0, travel_paths=[startup]),
            LayerPaths(index=1, fiber_paths=[_path("F", [[15, 20, 0.5], [25, 20, 0.5]])]),
        ],
    )
    params = ProcessParams(
        primeline_enabled=False,
        start_x_mm=15.0,
        start_y_mm=20.0,
        prime_settle_s=0.0,
        fiber=FiberProcessParams(prime_length_mm=8.0, retract_length_mm=6.0),
    )
    commands = source_job_to_parsed_commands(job, params)

    startup_idx = next(
        i for i, cmd in enumerate(commands)
        if isinstance(cmd, MoveCommand) and cmd.raw == "external_npz_start_xy_travel"
    )
    print_idx = next(
        i for i, cmd in enumerate(commands)
        if isinstance(cmd, MoveCommand) and cmd.type == "PRINT"
    )
    prime_idx = next(
        i for i, cmd in enumerate(commands)
        if isinstance(cmd, ExtrudeWait) and cmd.raw == "external_npz_prime"
    )
    assert prime_idx < startup_idx == print_idx - 1
    layers = [int(getattr(cmd, "layer", 0) or 0) for cmd in commands]
    assert layers == sorted(layers)


def test_resin_extrusion_scale_and_override_apply_to_prusa_source_e_without_double_scaling_conformal():
    prusa_job = SourceJob(
        meta={"slicing": {"slicing_kernel": "prusa", "line_width": 2.0, "layer_height": 0.5}},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    _path(
                        "R",
                        [[0, 0, 0.5], [10, 0, 0.5], [10, 2, 0.5], [0, 2, 0.5]],
                        extrusion=[10.0, 14.0, 14.0, 20.0],
                    )
                ],
            )
        ],
    )
    scaled_cmds = source_job_to_parsed_commands(
        prusa_job,
        ProcessParams(
            primeline_enabled=False,
            resin=ResinProcessParams(extrusion_scale=1.25),
        ),
    )
    assert [m.delta_e for m in _print_moves(scaled_cmds)] == pytest.approx([5.0, 0.0, 7.5])

    prusa_nom = ((2.0 - 0.5) * 0.5 + np.pi * 0.25**2) / (np.pi * (1.75 / 2.0) ** 2)
    override_cmds = source_job_to_parsed_commands(
        prusa_job,
        ProcessParams(
            primeline_enabled=False,
            resin=ResinProcessParams(e_per_mm_override=prusa_nom * 1.5),
        ),
    )
    assert [m.delta_e for m in _print_moves(override_cmds)] == pytest.approx([6.0, 0.0, 9.0])

    conformal_job = SourceJob(
        meta={"conformal_lattice_path_bridge": {"job_kind": "conformal_honeycomb"}},
        layers=prusa_job.layers,
    )
    conformal_cmds = source_job_to_parsed_commands(
        conformal_job,
        ProcessParams(
            primeline_enabled=False,
            resin=ResinProcessParams(extrusion_scale=1.25),
        ),
    )
    assert [m.delta_e for m in _print_moves(conformal_cmds)] == pytest.approx([4.0, 0.0, 6.0])
