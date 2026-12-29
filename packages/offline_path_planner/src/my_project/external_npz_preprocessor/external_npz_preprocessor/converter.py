"""Convert external source paths into gcode_planner parsed commands."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from path_processing_core.types import (
    ExtrudeWait,
    MCommand,
    MoveCommand,
    ParsedCommandList,
    Position,
    ResetECommand,
    ToolChangeCommand,
)

from .dense_fiber_detection import (
    DenseFiberDetectionReport,
    detect_dense_fiber_covered_resin_layers,
)
from .fiber_lead_in import (
    FIBER_LEAD_IN_APPROACH_RAW,
    PartFootprint2D,
    build_fiber_lead_in_arc_command,
    build_part_footprint_from_xy_paths,
    plan_fiber_lead_in,
)
from .process_params import (
    ProcessParams,
    RESIN_FILAMENT_LENGTH_PER_MM3,
    RESIN_FIXED_BEAD_WIDTH_MM,
)
from .source_npz import (
    LayerPaths,
    MaterialPath,
    SourceJob,
    TravelPath,
    validate_layer_semantics,
)


_RESIN_GCODE_TOOL = 1
_FIBER_GCODE_TOOL = 0
_EPS = 1e-9
_PRIMELINE_ORDER = -1000000
_RESIN_LAYER_END_WIPE_MM = 5.0
_RESIN_LAYER_END_WIPE_RAW = "external_npz_resin_layer_end_wipe"
_SUPPORTED_GEOMETRY_SKELETON_SCHEMA = "explicit_skeleton_v1"


def source_job_to_parsed_commands(job: SourceJob, params: ProcessParams) -> ParsedCommandList:
    travel_feed_mm_s = float(params.travel_feed_mm_s)
    if not math.isfinite(travel_feed_mm_s) or travel_feed_mm_s <= 0.0:
        raise ValueError("travel_feed_mm_s must be finite and > 0")
    _validate_logical_layer_sequence(job)
    _validate_job_geometry_skeleton_contract(job)

    # Brim continuity is decided before the source job reaches Core.  When the
    # optional Prusa adapter pass cannot form one safe deposited chain, retain
    # the native paths and travels; do not silently replace them with Core
    # travel bridges.
    commands: ParsedCommandList = []
    current_pose: Position | None = None
    current_tool: int | None = None
    current_e = 0.0
    line = 0

    line = _append_startup_head_events(commands, params, line, job)
    source_min_x, source_min_y = _job_source_xy_min(job)
    if job.meta.get("core_input_frame") == "print_plane":
        # The integrated UI has already translated the part center and the
        # startup/Primeline coordinates into print-plane coordinates.  Keep
        # those coordinates unchanged while retaining the converter's
        # existing source-frame formulas for external NPZ callers.
        source_min_x = float(params.start_x_mm)
        source_min_y = float(params.start_y_mm)
        params = replace(
            params,
            primeline_x_mm=float(params.primeline_x_mm) - source_min_x,
            primeline_y_mm=float(params.primeline_y_mm) - source_min_y,
        )
    first_layer_indexes = _first_material_layer_indexes(job)
    dense_fiber_report = detect_dense_fiber_covered_resin_layers(job, params)
    dense_fiber_resin_layers = set(dense_fiber_report.triggered_resin_layers)
    fiber_lead_in_active = (
        bool(params.fiber.lead_in_enabled)
        and float(params.fiber.lead_in_distance_mm) > 1e-6
    )
    fiber_lead_in_distance_mm = float(params.fiber.lead_in_distance_mm)
    layer_footprint_cache: dict[int, PartFootprint2D] = {}
    source_travel_mode = any(layer.travel_paths for layer in job.layers)
    startup_travel_count = _startup_travel_count(job)

    initial_travel_added = False
    initial_print_prepare_done = False
    previous_was_fiber_cut = False

    primeline_inserted = False

    deferred_startup_travels: list[TravelPath] = []
    startup_source_min = (
        (source_min_x, source_min_y)
        if job.meta.get("startup_travel_source_frame") == "normalized_prusa"
        else (float(params.start_x_mm), float(params.start_y_mm))
    )
    if source_travel_mode and startup_travel_count:
        first_layer = job.layers[0] if job.layers else None
        if first_layer is not None:
            startup_travels = list(first_layer.travel_paths[:startup_travel_count])
            if _first_material_in_job(job, params) == "F" and startup_travels:
                # Defer fiber-first startup travel until after tool selection
                # and pre-travel fiber retract/prime finish at the origin pose.
                deferred_startup_travels = startup_travels
            else:
                for travel_path in startup_travels:
                    line, current_pose = _append_source_travel_path(
                        commands,
                        travel_path,
                        current_pose,
                        params,
                        line,
                        first_layer.index,
                        raw="external_npz_start_xy_travel",
                        # The UI inserts this startup path after normalizing the
                        # Prusa job into the final machine frame.  Unlike source
                        # material/travel paths, it already contains the desired
                        # (0, 0) origin and must not receive the normal
                        # source-minimum -> start-XY transform a second time.
                        source_min_x=startup_source_min[0],
                        source_min_y=startup_source_min[1],
                    )
                initial_travel_added = True

    stage_transitions_by_after_layer: dict[int, dict[str, object]] = {}
    stage_first_layers: set[int] = set()
    soluble_support_layers: set[int] = set()
    raw_stages = job.meta.get("material_stages")
    if isinstance(raw_stages, list):
        for stage in raw_stages:
            if not isinstance(stage, dict) or stage.get("role") != "support_pva":
                continue
            lrange = stage.get("layer_range")
            if isinstance(lrange, (list, tuple)) and len(lrange) == 2:
                soluble_support_layers.update(range(int(lrange[0]), int(lrange[1]) + 1))
    raw_transitions = job.meta.get("stage_transitions")
    if isinstance(raw_transitions, list):
        for transition in raw_transitions:
            if not isinstance(transition, dict):
                continue
            after_layer = transition.get("after_layer")
            if isinstance(after_layer, int):
                stage_transitions_by_after_layer[after_layer] = transition
            next_layer = transition.get("next_layer")
            if isinstance(next_layer, int):
                stage_first_layers.add(next_layer)
    pending_stage_resume_approach = False

    # Layer iteration is intentionally driven only by the source logical key;
    # curved per-point Z is geometry, not a basis for regrouping or sorting.
    for layer in job.layers:
        resin_path_count = len(layer.resin_paths)
        resin_path_number = 0
        fiber_path_count = len(layer.fiber_paths)
        fiber_path_number = 0

        if (
            source_travel_mode
            and layer.resin_paths
            and current_pose is not None
            and current_tool == _RESIN_GCODE_TOOL
            and layer.index != first_layer_indexes.get("R")
        ):
            first_source_travel = _source_travel_for_resin_path(job, layer, 0)
            if first_source_travel is not None:
                first_source_point = _offset_source_position(
                    _position_from_row(first_source_travel.points[0]),
                    params,
                    source_min_x=source_min_x,
                    source_min_y=source_min_y,
                )
                if first_source_point.z > current_pose.z + _EPS:
                    lift_target = Position(
                        x=current_pose.x,
                        y=current_pose.y,
                        z=first_source_point.z,
                        a=current_pose.a,
                        b=current_pose.b,
                        c=current_pose.c,
                    )
                    line = _append_linear_travel(
                        commands,
                        current_pose,
                        lift_target,
                        params,
                        line,
                        layer.index,
                        raw="external_npz_layer_lift",
                    )
                    current_pose = lift_target
                # Only emit the pre-layer resin lift when the active head is
                # already the resin head.  When returning from fiber after CUT,
                # the tool change must occur directly from the CUT-lifted pose
                # and bridge straight to the next resin path start.
        ordered_paths: list[MaterialPath] = []
        ordered_paths.extend(layer.resin_paths)
        ordered_paths.extend(layer.fiber_paths)
        if ordered_paths and params.primeline_enabled and not primeline_inserted:
            ordered_paths.insert(
                0,
                _make_resin_primeline_path(
                    source_min_x=source_min_x,
                    source_min_y=source_min_y,
                    params=params,
                ),
            )
            primeline_inserted = True
        for source_path_index, material_path in enumerate(ordered_paths):
            is_primeline = _is_primeline_path(material_path)
            is_resin_source_path = material_path.material == "R" and not is_primeline
            is_last_resin_in_layer = (
                is_resin_source_path
                and resin_path_number == resin_path_count - 1
            )
            is_first_material_layer = (
                is_primeline
                or layer.index == first_layer_indexes.get(material_path.material)
                or (
                    material_path.material == "R"
                    and layer.index in stage_first_layers
                )
            )
            destination_travel_feed_mm_s = _travel_feed_mm_s_for_destination(
                params, first_layer=is_first_material_layer
            )
            is_fiber = material_path.material == "F"
            tool = _tool_for_material(material_path.material)
            subtype = _subtype_for_source_path(job, layer.index, material_path)
            # Each MaterialPath is one authored deposition stroke.  Preserve
            # that semantic boundary for every external source path (not just
            # Brim): a disabled prime/retract wait must not merge adjacent
            # strokes, and a source sampling point must not become an internal
            # Core start/stop boundary.
            source_path_id = (
                f"external-source:{layer.index}:{material_path.material}:{source_path_index}"
            )
            source_positions = [
                _offset_source_position(
                    _position_from_row(row),
                    params,
                    source_min_x=source_min_x,
                    source_min_y=source_min_y,
                )
                for row in material_path.points
            ]
            first_pose = source_positions[0]
            lead_in_plan = None
            if is_fiber and fiber_lead_in_active:
                footprint = _layer_part_footprint_for_fiber_lead_in(
                    job,
                    layer,
                    params,
                    source_min_x=source_min_x,
                    source_min_y=source_min_y,
                    cache=layer_footprint_cache,
                )
                lead_in_plan = plan_fiber_lead_in(
                    source_positions,
                    distance_mm=fiber_lead_in_distance_mm,
                    footprint=footprint,
                )
            approach_pose = (
                lead_in_plan.start_pose if lead_in_plan is not None else first_pose
            )
            skip_prusa_initial_travel = (
                is_resin_source_path
                and source_travel_mode
                and params.primeline_enabled
                and layer.index == first_layer_indexes.get("R")
                and resin_path_number == 0
            )
            switching_from_other_tool = (
                current_tool is not None and current_tool != tool
            )
            source_travel = (
                _source_travel_for_resin_path(job, layer, resin_path_number)
                if is_resin_source_path
                and source_travel_mode
                and not skip_prusa_initial_travel
                and not switching_from_other_tool
                else None
            )
            if is_fiber:
                if current_pose is not None:
                    fiber_prepare_pose = current_pose
                elif deferred_startup_travels:
                    fiber_prepare_pose = _offset_source_position(
                        _position_from_row(deferred_startup_travels[0].points[0]),
                        params,
                        source_min_x=startup_source_min[0],
                        source_min_y=startup_source_min[1],
                    )
                else:
                    fiber_prepare_pose = Position(
                        x=0.0,
                        y=0.0,
                        z=approach_pose.z,
                        a=float(params.default_a),
                        b=float(params.default_b),
                        c=float(params.default_c),
                    )
            else:
                fiber_prepare_pose = first_pose
            # Emit the tool change before the approach travel so Core lifts at
            # the previous path end, switches heads at the safe height, then
            # replaces the first post-change travel with one high bridge.  The
            # source travel below only supplies the bridge destination.
            if current_tool != tool:
                commands.append(
                    ToolChangeCommand(
                        type="TOOL_CHANGE",
                        tool=tool,
                        line=line,
                        layer=layer.index,
                        subtype=subtype,
                        raw=f"T{tool}",
                    )
                )
                line += 1
                commands.append(
                    ResetECommand(
                        type="RESET_E",
                        val=0.0,
                        line=line,
                        layer=layer.index,
                        subtype=subtype,
                        raw="G92 E0",
                        pose=fiber_prepare_pose if is_fiber else first_pose,
                    )
                )
                line += 1
                current_tool = tool
                current_e = 0.0
            # Fiber paths do not emit pre-path prime or retract; extrusion only
            # happens during printing and CUT lift/retract sequences.
            if pending_stage_resume_approach and current_pose is not None:
                # After resuming from material-change park at safe high Z, move
                # horizontally above the Stage-2 start point first, then descend
                # vertically onto the first PLA deposition start (no second primeline).
                high_above = Position(
                    x=approach_pose.x,
                    y=approach_pose.y,
                    z=max(current_pose.z, approach_pose.z),
                    a=approach_pose.a,
                    b=approach_pose.b,
                    c=approach_pose.c,
                )
                line = _append_linear_travel(
                    commands,
                    current_pose,
                    high_above,
                    params,
                    line,
                    layer.index,
                    raw="external_npz_stage_resume_bridge",
                )
                current_pose = high_above
                line = _append_linear_travel(
                    commands,
                    current_pose,
                    approach_pose,
                    params,
                    line,
                    layer.index,
                    raw="external_npz_stage_resume_descend",
                )
                current_pose = approach_pose
                pending_stage_resume_approach = False
                initial_travel_added = True
            elif deferred_startup_travels:
                if lead_in_plan is not None:
                    start_pose = (
                        current_pose
                        if current_pose is not None
                        else _offset_source_position(
                            _position_from_row(deferred_startup_travels[0].points[0]),
                            params,
                            source_min_x=startup_source_min[0],
                            source_min_y=startup_source_min[1],
                        )
                    )
                    if _distance(start_pose, approach_pose) > _EPS:
                        commands.append(
                            MoveCommand(
                                type="TRAVEL",
                                cmd="G0",
                                start_pos=start_pose,
                                pos=approach_pose,
                                e_val=current_e,
                                delta_e=0.0,
                                feedrate=destination_travel_feed_mm_s * 60.0,
                                line=line,
                                layer=layer.index,
                                subtype="TRAVEL",
                                raw="external_npz_start_xy_travel",
                            )
                        )
                        line += 1
                    current_pose = approach_pose
                else:
                    for travel_path in deferred_startup_travels:
                        line, current_pose = _append_source_travel_path(
                            commands,
                            travel_path,
                            current_pose,
                            params,
                            line,
                            layer.index,
                            raw="external_npz_start_xy_travel",
                            source_min_x=startup_source_min[0],
                            source_min_y=startup_source_min[1],
                        )
                deferred_startup_travels.clear()
                initial_travel_added = True
            elif source_travel is not None:
                line, current_pose = _append_source_travel_path(
                    commands,
                    source_travel,
                    current_pose,
                    params,
                    line,
                    layer.index,
                    raw="external_npz_prusa_travel",
                    source_min_x=source_min_x,
                    source_min_y=source_min_y,
                )
                initial_travel_added = True
            elif not initial_travel_added:
                # A SourceJob can contain later Prusa/fiber travels without an
                # explicit startup path.  The old source_travel_mode guard then
                # skipped the machine-origin move before Primeline and merely
                # changed the in-memory pose.  Core consequently joined its
                # last stationary process row at (0, 0) directly to the end of
                # Primeline as one deposited diagonal.  Always emit the missing
                # startup move when no source travel has established a pose.
                line = _append_initial_start_xy_travel(
                    commands,
                    params,
                    approach_pose,
                    line,
                    layer.index,
                    feed_mm_s=destination_travel_feed_mm_s,
                )
                initial_travel_added = True
                current_pose = approach_pose

            if lead_in_plan is not None:
                # When fiber lead-in is enabled, travel directly from the active
                # high pose (tool-change safe lift or previous fiber CUT lift)
                # to the outward/lifted lead-in start, then sweep along the
                # quarter-circle arc onto the fiber print start.
                if current_pose is not None and (
                    switching_from_other_tool
                    or previous_was_fiber_cut
                    or _distance(current_pose, approach_pose) > _EPS
                ):
                    commands.append(
                        MoveCommand(
                            type="TRAVEL",
                            cmd="G0",
                            start_pos=current_pose,
                            pos=approach_pose,
                            e_val=current_e,
                            delta_e=0.0,
                            feedrate=destination_travel_feed_mm_s * 60.0,
                            line=line,
                            layer=layer.index,
                            subtype="TRAVEL",
                            raw=FIBER_LEAD_IN_APPROACH_RAW,
                        )
                    )
                    line += 1
                    current_pose = approach_pose
                fiber_lead_in_feed_mm_s = float(params.fiber.lead_in_feed_mm_s)
                commands.append(
                    build_fiber_lead_in_arc_command(
                        lead_in_plan,
                        feed_mm_s=fiber_lead_in_feed_mm_s,
                        line=line,
                        layer=layer.index,
                    )
                )
                line += 1
                current_pose = first_pose
            else:
                fiber_travel = (
                    _source_travel_for_fiber_path(job, layer, fiber_path_number)
                    if is_fiber and fiber_path_number > 0
                    else None
                )
                if fiber_travel is not None:
                    line, current_pose = _append_source_travel_path(
                        commands,
                        fiber_travel,
                        current_pose,
                        params,
                        line,
                        layer.index,
                        raw="external_npz_fiber_travel",
                        source_min_x=source_min_x,
                        source_min_y=source_min_y,
                    )
                elif (
                    current_pose is not None
                    and _distance(current_pose, first_pose) > _EPS
                ):
                    # Prusa owns only the source travel geometry it emitted.  If
                    # that travel ends away from the deposited path start (for
                    # example after an inserted fiber-layer Z offset), no source
                    # motion covers the residual distance.  Make that missing
                    # segment an explicit Core travel so it follows the same
                    # seven-order, fixed-acceleration sampling path as every
                    # other spatial motion rather than becoming a 4 ms pose jump.
                    commands.append(
                        MoveCommand(
                            type="TRAVEL",
                            cmd="G0",
                            start_pos=current_pose,
                            pos=first_pose,
                            e_val=current_e,
                            delta_e=0.0,
                            feedrate=destination_travel_feed_mm_s * 60.0,
                            line=line,
                            layer=layer.index,
                            subtype="TRAVEL",
                            raw="external_npz_travel",
                        )
                    )
                    line += 1
                    current_pose = first_pose

            path_role = _source_path_role(
                job, material_path.material, layer.index, int(material_path.order)
            )
            is_pva_support_path = is_resin_source_path and (
                layer.index in soluble_support_layers
                or path_role in ("support", "support_interface")
            )
            is_dense_fiber_covered_resin = (
                is_resin_source_path
                and not is_pva_support_path
                and not is_first_material_layer
                and path_role != "brim"
                and layer.index in dense_fiber_resin_layers
            )
            e_per_mm = _e_per_mm_for_material(
                material_path.material,
                params,
                is_pva_support=is_pva_support_path,
                is_dense_fiber_covered=is_dense_fiber_covered_resin,
            )
            feedrate = _feed_mm_s_for_material(
                material_path.material,
                params,
                first_layer=is_first_material_layer,
                is_pva_support=is_pva_support_path,
            ) * 60.0
            source_e_profile = _normalize_source_e_profile(
                material_path.extrusion,
                len(source_positions),
            )
            if source_e_profile is not None:
                source_e_scale = _source_e_scale_factor(
                    job,
                    material_path.material,
                    params,
                    is_pva_support=is_pva_support_path,
                    is_dense_fiber_covered=is_dense_fiber_covered_resin,
                )
                if source_e_scale != 1.0:
                    source_e_profile = source_e_profile * source_e_scale
            previous_pose = source_positions[-1]

            if not is_fiber:
                if not initial_print_prepare_done:
                    for wait in _path_retract_waits(material_path.material, params, line, layer.index, subtype):
                        commands.append(wait)
                        current_e += wait.delta_e
                        line += 1
                    initial_print_prepare_done = True
                for wait in _path_prime_waits(
                    material_path.material,
                    params,
                    line,
                    layer.index,
                    subtype,
                    length_mm=(params.resin.layer_start_prime_mm
                               if is_resin_source_path and resin_path_number == 0 else None),
                ):
                    commands.append(wait)
                    current_e += wait.delta_e
                    line += 1

            geom_skeleton_indices = (
                _source_path_geometry_skeleton_indices(
                    job,
                    material_path.material,
                    layer.index,
                    int(material_path.order),
                    len(source_positions),
                )
                if is_resin_source_path
                else None
            )
            print_moves, current_e = _print_moves_from_positions(
                source_positions=source_positions,
                e_start=current_e,
                e_per_mm=e_per_mm,
                source_e_profile=source_e_profile,
                feedrate=feedrate,
                line=line,
                layer=layer.index,
                subtype=subtype,
                source_path_id=source_path_id,
                geometry_skeleton_indices=geom_skeleton_indices,
            )
            if is_last_resin_in_layer:
                for move in print_moves:
                    move.raw = "external_npz_resin_layer_last_print"
            # Print paths deliberately remain MoveCommand sequences.  Core is
            # the sole owner of corner handling, density refinement and global
            # B-spline fitting; wrapping them as an upstream POLYLINE would
            # bypass that shared planner.
            if is_primeline:
                for move in print_moves:
                    move.raw = "external_npz_primeline"
            commands.extend(print_moves)
            line += len(print_moves)

            if material_path.material == "F":
                commands.append(
                    MCommand(
                        type="M_COMMAND",
                        code="CUT",
                        params={"P": 1.0},
                        line=line,
                        layer=layer.index,
                        subtype=subtype,
                        raw="external_npz_cut",
                        tool=tool,
                    )
                )
                line += 1

            if material_path.material != "F":
                for wait in _path_retract_waits(
                    material_path.material, params, line, layer.index, subtype,
                    length_mm=params.resin.layer_end_retract_mm if is_last_resin_in_layer else None,
                ):
                    commands.append(wait)
                    current_e += wait.delta_e
                    line += 1

            current_pose = previous_pose
            for boundary in _path_reset_commands(
                params,
                line,
                layer.index,
                subtype,
                current_pose,
            ):
                commands.append(boundary)
                line += 1
            current_e = 0.0
            if is_last_resin_in_layer and fiber_path_count:
                layer_y = np.concatenate([path.points[:, 1] for path in layer.resin_paths])
                y_offset = float(params.start_y_mm) - source_min_y
                y_bounds = (float(layer_y.min()) + y_offset, float(layer_y.max()) + y_offset)
                for wipe_target in _resin_layer_end_wipe_targets(source_positions, y_bounds):
                    start_pose = current_pose
                    assert start_pose is not None
                    commands.append(
                        MoveCommand(
                            type="TRAVEL",
                            cmd="G0",
                            start_pos=start_pose,
                            pos=wipe_target,
                            e_val=0.0,
                            delta_e=0.0,
                            feedrate=destination_travel_feed_mm_s * 60.0,
                            line=line,
                            layer=layer.index,
                            subtype="TRAVEL",
                            raw=_RESIN_LAYER_END_WIPE_RAW,
                        )
                    )
                    line += 1
                    current_pose = wipe_target
            if is_resin_source_path:
                resin_path_number += 1
            if is_fiber:
                fiber_path_number += 1
                previous_was_fiber_cut = True
            else:
                previous_was_fiber_cut = False

        transition = stage_transitions_by_after_layer.get(layer.index)
        if transition is not None and current_pose is not None:
            safe_lift = max(5.0, float(transition.get("safe_lift_mm", 25.0)))
            pva_max_z = float(transition.get("pva_max_z_mm", current_pose.z))
            safe_z = max(current_pose.z + safe_lift, pva_max_z + safe_lift)
            park_offset = transition.get("park_offset_xy_mm", [-35.0, 0.0])
            park_dx = float(park_offset[0]) if isinstance(park_offset, (list, tuple)) and len(park_offset) >= 1 else -35.0
            park_dy = float(park_offset[1]) if isinstance(park_offset, (list, tuple)) and len(park_offset) >= 2 else 0.0

            # Return nozzle orientation to calibrated flat ABC=(default_a, default_b, default_c)
            # during the high-altitude material-change lift/park so curved-surface prints
            # level out cleanly for manual PVA -> PLA swap before re-aligning on resume.
            flat_a = float(params.default_a)
            flat_b = float(params.default_b)
            flat_c = float(params.default_c)
            lift_pose = Position(
                x=current_pose.x,
                y=current_pose.y,
                z=safe_z,
                a=flat_a,
                b=flat_b,
                c=flat_c,
            )
            line = _append_linear_travel(
                commands,
                current_pose,
                lift_pose,
                params,
                line,
                layer.index,
                raw="external_npz_stage_pause_lift",
            )
            current_pose = lift_pose

            park_pose = Position(
                x=current_pose.x + park_dx,
                y=current_pose.y + park_dy,
                z=safe_z,
                a=flat_a,
                b=flat_b,
                c=flat_c,
            )
            line = _append_linear_travel(
                commands,
                current_pose,
                park_pose,
                params,
                line,
                layer.index,
                raw="external_npz_stage_pause_park",
            )
            current_pose = park_pose

            # Reset resin extruder before pause so ESP32 clears host_hold_active
            # and releases MOTOR4 EN for effortless manual PVA -> PLA swap.
            for boundary in _path_reset_commands(
                params,
                line,
                layer.index,
                "RESIN_PRINT",
                current_pose,
            ):
                commands.append(boundary)
                line += 1

            payload_text = str(transition.get("payload", "PLA") or "PLA").strip()[:32]
            commands.append(
                MCommand(
                    type="M_CMD",
                    code="PAUSE_MATERIAL_CHANGE",
                    params={},
                    line=line,
                    layer=layer.index,
                    subtype="EVENT",
                    raw=payload_text,
                    tool=_RESIN_GCODE_TOOL,
                )
            )
            line += 1

            # Immediately after operator resumes in RQT, reset resin extruder
            # again to zero any manual/touchscreen filament motion during swap.
            for boundary in _path_reset_commands(
                params,
                line,
                layer.index,
                "RESIN_PRINT",
                current_pose,
            ):
                commands.append(boundary)
                line += 1
            current_e = 0.0
            pending_stage_resume_approach = True

    return commands


def _prepare_brim_one_stroke(job: SourceJob) -> SourceJob:
    """Order and orient Brim strokes for a continuous Core print sequence.

    Prusa emits Brim as several independent deposited strokes.  They must not
    be concatenated with extrusion: that would draw unwanted material across
    the Brim separation gap and would also break the per-path E reset contract.
    Instead, this stage greedily chooses the next nearest endpoint, reverses a
    stroke when that is shorter, and removes only the source travel events that
    belonged to the old Brim ordering.  The converter then emits its ordinary
    Core travel bridge between each retained stroke.
    """

    roles_root = job.meta.get("path_roles")
    if not isinstance(roles_root, dict):
        return job
    resin_roles = roles_root.get("R")
    motion_root = job.meta.get("motion_order")
    if not isinstance(resin_roles, dict) or not isinstance(motion_root, dict):
        return job

    changed = False
    new_layers: list[LayerPaths] = []
    new_motion = dict(motion_root)

    for layer in job.layers:
        roles = resin_roles.get(str(layer.index))
        if not isinstance(roles, list):
            new_layers.append(layer)
            continue
        brim_indices = [
            index
            for index, role in enumerate(roles)
            if role == "brim" and 0 <= index < len(layer.resin_paths)
        ]
        if len(brim_indices) < 2:
            new_layers.append(layer)
            continue

        selected = _nearest_brim_sequence(layer.resin_paths, brim_indices)
        reordered_paths = list(layer.resin_paths)
        old_to_new: dict[int, int] = {}
        for destination_index, (old_index, reverse) in zip(brim_indices, selected):
            reordered_paths[destination_index] = _orient_material_path(
                layer.resin_paths[old_index], reverse
            )
            old_to_new[old_index] = destination_index
        if any(old_index != destination for old_index, destination in old_to_new.items()):
            changed = True

        records = motion_root.get(str(layer.index))
        if isinstance(records, list):
            rewritten: list[dict[str, object]] = []
            for record_index, record in enumerate(records):
                if not isinstance(record, dict):
                    continue
                kind = record.get("kind")
                index = record.get("index")
                if kind == "travel":
                    next_deposit = next(
                        (
                            candidate.get("index")
                            for candidate in records[record_index + 1 :]
                            if isinstance(candidate, dict)
                            and candidate.get("kind") == "deposit"
                            and isinstance(candidate.get("index"), int)
                        ),
                        None,
                    )
                    if isinstance(next_deposit, int) and next_deposit in brim_indices:
                        # Let Core generate a bridge from the actual current
                        # pose to the reordered Brim stroke.
                        continue
                    rewritten.append(record)
                elif kind == "deposit" and isinstance(index, int):
                    rewritten.append(
                        {**record, "index": old_to_new.get(index, index)}
                    )
                else:
                    rewritten.append(record)
            new_motion[str(layer.index)] = rewritten
            changed = True

        new_layers.append(
            LayerPaths(
                index=layer.index,
                resin_paths=reordered_paths,
                fiber_paths=layer.fiber_paths,
                travel_paths=layer.travel_paths,
            )
        )

    if not changed:
        return job
    meta = dict(job.meta)
    meta["motion_order"] = new_motion
    meta["brim_path_strategy"] = "nearest_endpoint_order_reverse_with_core_bridges"
    return SourceJob(meta=meta, layers=new_layers)


def _nearest_brim_sequence(
    paths: list[MaterialPath], indices: list[int]
) -> list[tuple[int, bool]]:
    remaining = set(indices)
    sequence: list[tuple[int, bool]] = []
    current: np.ndarray | None = None
    while remaining:
        if current is None:
            chosen = min(remaining)
            reverse = False
        else:
            candidates = [
                (
                    float(
                        np.linalg.norm(
                            current
                            - np.asarray(
                                paths[index].points[
                                    -1 if reverse_candidate else 0, :3
                                ],
                                dtype=np.float64,
                            )
                        )
                    ),
                    index,
                    reverse_candidate,
                )
                for index in remaining
                for reverse_candidate in (False, True)
            ]
            _, chosen, reverse = min(candidates, key=lambda item: item[0])
        sequence.append((chosen, reverse))
        remaining.remove(chosen)
        current = np.asarray(paths[chosen].points[0 if reverse else -1, :3], dtype=np.float64)
    return sequence


def _orient_material_path(path: MaterialPath, reverse: bool) -> MaterialPath:
    if not reverse:
        return path
    extrusion = None
    if path.extrusion is not None:
        values = np.asarray(path.extrusion, dtype=np.float64)
        normalized = values - values[0]
        extrusion = normalized[-1] - normalized[::-1]
    return MaterialPath(
        material=path.material,
        order=path.order,
        points=np.asarray(path.points)[::-1].copy(),
        extrusion=extrusion,
    )


def _make_resin_primeline_path(
    *,
    source_min_x: float,
    source_min_y: float,
    params: ProcessParams,
) -> MaterialPath:
    z = float(params.resin.layer_height_mm)
    a, b, c = params.default_abc
    x = float(source_min_x) + float(params.primeline_x_mm)
    y = float(source_min_y) + float(params.primeline_y_mm)
    length = max(0.0, float(params.primeline_length_mm))
    points = np.array(
        [
            [x, y, z, a, b, c],
            [x + length, y, z, a, b, c],
        ],
        dtype=np.float32,
    )
    return MaterialPath(material="R", order=_PRIMELINE_ORDER, points=points)


def _is_primeline_path(material_path: MaterialPath) -> bool:
    return material_path.material == "R" and int(material_path.order) == _PRIMELINE_ORDER


def _process_params_for_material(material: str, params: ProcessParams):
    if material == "R":
        return params.resin
    if material == "F":
        return params.fiber
    raise ValueError(f"unknown material: {material}")


def _path_prime_waits(
    material: str,
    params: ProcessParams,
    line: int,
    layer: int,
    subtype: str,
    *,
    length_mm: float | None = None,
) -> list[ExtrudeWait]:
    process = _process_params_for_material(material, params)
    prime = _make_extrude_wait(
        delta_e=float(process.prime_length_mm if length_mm is None else length_mm),
        speed_mm_s=float(process.prime_speed_mm_s),
        line=line,
        layer=layer,
        subtype=subtype,
        raw="external_npz_prime",
    )
    if prime is None and (length_mm is None or process.prime_length_mm <= 0.0):
        return []

    waits = [prime] if prime is not None else []
    settle_s = float(params.prime_settle_s)
    if settle_s > 0.0:
        waits.append(
            ExtrudeWait(
                type="EXTRUDE_WAIT",
                wait_sec=settle_s,
                delta_e=0.0,
                feedrate=float(process.prime_speed_mm_s) * 60.0,
                line=line + 1,
                layer=layer,
                subtype=subtype,
                raw="external_npz_prime_settle",
            )
        )
    return waits


def _reset_boundary_commands(
    params: ProcessParams,
    line: int,
    layer: int,
    subtype: str,
    pose: Position,
    *,
    reset_raw: str,
) -> list[ResetECommand | ExtrudeWait]:
    reset = ResetECommand(
        type="RESET_E",
        val=0.0,
        line=line,
        layer=layer,
        subtype=subtype,
        raw=reset_raw,
        pose=pose,
    )
    anchor = ExtrudeWait(
        type="EXTRUDE_WAIT",
        wait_sec=float(params.dt),
        delta_e=0.0,
        feedrate=float(params.travel_feed_mm_s) * 60.0,
        line=line + 1,
        layer=layer,
        subtype=subtype,
        raw="external_npz_reset_anchor",
    )
    return [reset, anchor]


def _path_reset_commands(
    params: ProcessParams,
    line: int,
    layer: int,
    subtype: str,
    pose: Position,
) -> list[ResetECommand | ExtrudeWait]:
    return _reset_boundary_commands(
        params,
        line,
        layer,
        subtype,
        pose,
        reset_raw="external_npz_path_reset",
    )


def _path_retract_waits(
    material: str,
    params: ProcessParams,
    line: int,
    layer: int,
    subtype: str,
    *,
    raw: str = "external_npz_retract",
    length_mm: float | None = None,
) -> list[ExtrudeWait]:
    process = _process_params_for_material(material, params)
    retract = _make_extrude_wait(
        delta_e=-float(process.retract_length_mm if length_mm is None else length_mm),
        speed_mm_s=float(process.retract_speed_mm_s),
        line=line,
        layer=layer,
        subtype=subtype,
        raw=raw,
    )
    return [retract] if retract is not None else []


def _make_extrude_wait(
    *,
    delta_e: float,
    speed_mm_s: float,
    line: int,
    layer: int,
    subtype: str,
    raw: str,
) -> ExtrudeWait | None:
    if abs(delta_e) <= _EPS:
        return None
    if speed_mm_s <= 0.0:
        raise ValueError("extrude wait speed must be > 0")
    return ExtrudeWait(
        type="EXTRUDE_WAIT",
        wait_sec=abs(delta_e) / speed_mm_s,
        delta_e=delta_e,
        feedrate=speed_mm_s * 60.0,
        line=line,
        layer=layer,
        subtype=subtype,
        raw=raw,
    )


def _job_requires_explicit_geometry_skeleton(job: SourceJob) -> bool:
    """Return True when job.meta explicitly declares the v1 explicit-skeleton contract."""

    core_proc = job.meta.get("core_processing")
    declares_v1_cap = False
    if isinstance(core_proc, dict):
        caps = core_proc.get("required_core_capabilities")
        if isinstance(caps, (list, tuple, set)):
            declares_v1_cap = "explicit_skeleton_arc_e_v1" in caps
    has_schema = "dynamic_resin_geometry_skeleton_schema" in job.meta
    return declares_v1_cap or has_schema


def _validate_job_geometry_skeleton_contract(job: SourceJob) -> None:
    """Enforce three-state explicit geometry-skeleton contract at converter entry.

    State 1 (declared v1 capability or schema):
        - schema (if present) must equal ``"explicit_skeleton_v1"``;
        - ``dynamic_resin_geometry_skeleton_masks`` must exist, be a non-null dict,
          and provide exact path-count lists for every layer with non-primeline resin paths.
    State 2 (legacy transitional bundle without capability/schema, e.g. b37c695):
        - non-null ``dynamic_resin_geometry_skeleton_masks`` is still validated and used.
    State 3 (legacy/Prusa bundle without capability, schema, or masks):
        - allowed; resin paths fall back to legacy semantics.
    """

    if "dynamic_resin_geometry_skeleton_schema" in job.meta:
        schema = job.meta.get("dynamic_resin_geometry_skeleton_schema")
        if schema != _SUPPORTED_GEOMETRY_SKELETON_SCHEMA:
            raise ValueError(
                f"unsupported dynamic_resin_geometry_skeleton_schema: {schema!r} "
                f"(expected {_SUPPORTED_GEOMETRY_SKELETON_SCHEMA!r})"
            )

    requires_explicit = _job_requires_explicit_geometry_skeleton(job)
    has_masks_key = "dynamic_resin_geometry_skeleton_masks" in job.meta
    masks_root = job.meta.get("dynamic_resin_geometry_skeleton_masks") if has_masks_key else None

    if requires_explicit:
        if not has_masks_key or masks_root is None:
            raise ValueError(
                "dynamic_resin_geometry_skeleton_masks is required (non-null dict) when "
                "explicit_skeleton_arc_e_v1 or dynamic_resin_geometry_skeleton_schema is declared"
            )
    elif masks_root is None:
        return

    if not isinstance(masks_root, dict):
        raise ValueError(
            "dynamic_resin_geometry_skeleton_masks must be a dict mapping layer_index -> list[list[int]]"
        )
    for layer in job.layers:
        real_resin_paths = [p for p in layer.resin_paths if not _is_primeline_path(p)]
        if not real_resin_paths:
            continue
        layer_masks = masks_root.get(str(layer.index))
        if not isinstance(layer_masks, list):
            raise ValueError(
                f"dynamic_resin_geometry_skeleton_masks is missing valid list entry for resin layer {layer.index}"
            )
        if len(layer_masks) != len(real_resin_paths):
            raise ValueError(
                f"dynamic_resin_geometry_skeleton_masks path count mismatch for resin layer {layer.index}: "
                f"expected {len(real_resin_paths)}, got {len(layer_masks)}"
            )


def _source_path_geometry_skeleton_indices(
    job: SourceJob,
    material: str,
    layer_index: int,
    order: int,
    point_count: int,
) -> set[int] | None:
    """Return explicit original geometry-vertex indices for a dynamically subdivided resin path.

    Enforces three-state contract:
    1. If ``explicit_skeleton_arc_e_v1`` capability or ``dynamic_resin_geometry_skeleton_schema``
       is declared, missing/null masks or unsupported schema fail closed with ``ValueError``.
    2. If neither is declared but non-null ``dynamic_resin_geometry_skeleton_masks`` exists
       (transitional bundles), masks are validated and applied.
    3. If none are declared, returns ``None`` for legacy compatibility.
    """

    if material != "R" or point_count < 2:
        return None
    if "dynamic_resin_geometry_skeleton_schema" in job.meta:
        schema = job.meta.get("dynamic_resin_geometry_skeleton_schema")
        if schema != _SUPPORTED_GEOMETRY_SKELETON_SCHEMA:
            raise ValueError(
                f"unsupported dynamic_resin_geometry_skeleton_schema: {schema!r} "
                f"(expected {_SUPPORTED_GEOMETRY_SKELETON_SCHEMA!r})"
            )
    requires_explicit = _job_requires_explicit_geometry_skeleton(job)
    masks_root = job.meta.get("dynamic_resin_geometry_skeleton_masks")
    if masks_root is None:
        if requires_explicit:
            raise ValueError(
                "dynamic_resin_geometry_skeleton_masks is required (non-null dict) when "
                "explicit_skeleton_arc_e_v1 or dynamic_resin_geometry_skeleton_schema is declared"
            )
        return None
    if not isinstance(masks_root, dict):
        raise ValueError(
            "dynamic_resin_geometry_skeleton_masks must be a dict mapping layer_index -> list[list[int]]"
        )
    layer_masks = masks_root.get(str(layer_index))
    if not isinstance(layer_masks, list):
        raise ValueError(
            f"dynamic_resin_geometry_skeleton_masks is missing valid list entry for resin layer {layer_index}"
        )
    if order < 0 or order >= len(layer_masks):
        raise ValueError(
            f"dynamic_resin_geometry_skeleton_masks order {order} out of range for resin layer {layer_index} "
            f"(count={len(layer_masks)})"
        )
    raw_indices = layer_masks[order]
    if not isinstance(raw_indices, (list, tuple)) or len(raw_indices) < 2:
        raise ValueError(
            f"invalid geometry skeleton mask for layer={layer_index}, path={order}: "
            f"expected sequence of >=2 indices"
        )
    parsed: list[int] = []
    prev_val = -1
    for raw_v in raw_indices:
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, np.integer)):
            raise ValueError(
                f"invalid non-integer skeleton index {raw_v!r} for layer={layer_index}, path={order}"
            )
        idx = int(raw_v)
        if idx < 0 or idx >= point_count:
            raise ValueError(
                f"geometry skeleton index {idx} out of range [0, {point_count - 1}] "
                f"for layer={layer_index}, path={order}"
            )
        if idx <= prev_val:
            raise ValueError(
                f"geometry skeleton indices must be strictly increasing for layer={layer_index}, path={order}"
            )
        parsed.append(idx)
        prev_val = idx
    if parsed[0] != 0 or parsed[-1] != point_count - 1:
        raise ValueError(
            f"geometry skeleton mask for layer={layer_index}, path={order} must start at 0 "
            f"and end at {point_count - 1} (got [{parsed[0]}..{parsed[-1]}])"
        )
    return set(parsed)


def _print_moves_from_positions(
    *,
    source_positions: list[Position],
    e_start: float,
    e_per_mm: float,
    feedrate: float,
    line: int,
    layer: int,
    subtype: str,
    source_path_id: str | None = None,
    source_e_profile: np.ndarray | None = None,
    geometry_skeleton_indices: set[int] | None = None,
) -> tuple[list[MoveCommand], float]:
    if source_e_profile is not None:
        source_e_profile = _normalize_source_e_profile(
            source_e_profile,
            len(source_positions),
        )

    moves: list[MoveCommand] = []
    current_e = e_start
    previous = source_positions[0]
    for offset, next_pos in enumerate(source_positions[1:]):
        if source_e_profile is None:
            # Paths without a source E profile use the legacy uniform resin
            # model.  Once Prusa has supplied E, its cumulative profile is the
            # authority and e_per_mm must not regenerate or overwrite it.
            delta_e = _distance(previous, next_pos) * e_per_mm
            current_e += delta_e
        else:
            # Preserve the source E density on every geometric segment.  The
            # Core sampler later evaluates this profile at each 4 ms distance
            # sample and derives dE/dt from the actual sampled motion.
            target_e = e_start + float(source_e_profile[offset + 1])
            delta_e = target_e - current_e
            current_e = target_e
        end_vertex_idx = offset + 1
        end_is_bp_only = (
            geometry_skeleton_indices is not None
            and end_vertex_idx not in geometry_skeleton_indices
        )
        moves.append(
            MoveCommand(
                type="PRINT",
                cmd="G1",
                start_pos=previous,
                pos=next_pos,
                e_val=current_e,
                delta_e=delta_e,
                feedrate=feedrate,
                line=line + offset,
                layer=layer,
                subtype=subtype,
                raw="external_npz_print_source",
                source_path_id=source_path_id,
                end_is_e_breakpoint_only=end_is_bp_only,
                has_explicit_geometry_skeleton=(geometry_skeleton_indices is not None),
            )
        )
        previous = next_pos
    return moves, current_e


def _normalize_source_e_profile(
    source_e_profile: np.ndarray | None,
    point_count: int,
) -> np.ndarray | None:
    if source_e_profile is None:
        return None
    profile = np.asarray(source_e_profile, dtype=np.float64)
    if profile.ndim != 1 or profile.shape[0] != point_count:
        raise ValueError(
            "source E profile must contain one value per source path point"
        )
    if not np.isfinite(profile).all():
        raise ValueError("source E profile must contain only finite values")
    if profile.shape[0] > 1 and np.any(np.diff(profile) < -1e-6):
        raise ValueError("source E profile must be cumulative and non-decreasing")
    # Prusa exports cumulative E across the entire job.  The runtime's path
    # reset makes the only meaningful source quantity the per-path profile.
    return (profile - profile[0]).astype(np.float64, copy=False)


def _job_source_xy_min(job: SourceJob) -> tuple[float, float]:
    min_x: float | None = None
    min_y: float | None = None
    for layer in job.layers:
        # The UI start position is the placement of the STL/resin job.  Fiber
        # geometry must never redefine that origin, even if an imported path
        # reaches beyond the resin footprint.
        material_paths = layer.resin_paths
        for material_path in material_paths:
            points = np.asarray(material_path.points)
            if points.size == 0:
                continue
            path_min_x = float(np.min(points[:, 0]))
            path_min_y = float(np.min(points[:, 1]))
            min_x = path_min_x if min_x is None else min(min_x, path_min_x)
            min_y = path_min_y if min_y is None else min(min_y, path_min_y)
    if min_x is None or min_y is None:
        for layer in job.layers:
            for material_path in layer.fiber_paths:
                points = np.asarray(material_path.points)
                if points.size == 0:
                    continue
                path_min_x = float(np.min(points[:, 0]))
                path_min_y = float(np.min(points[:, 1]))
                min_x = path_min_x if min_x is None else min(min_x, path_min_x)
                min_y = path_min_y if min_y is None else min(min_y, path_min_y)
    return (0.0 if min_x is None else min_x, 0.0 if min_y is None else min_y)


def _resin_layer_end_wipe_targets(
    source_positions: list[Position], y_bounds: tuple[float, float],
) -> list[Position]:
    """Move exactly 5 mm toward the nearer layer Y boundary; a tie uses +Y."""
    end = source_positions[-1]
    low, high = y_bounds
    direction = -1.0 if abs(end.y - low) < abs(high - end.y) else 1.0
    return [replace(end, y=end.y + direction * _RESIN_LAYER_END_WIPE_MM)]


def _offset_source_position(
    position: Position,
    params: ProcessParams,
    *,
    source_min_x: float,
    source_min_y: float,
) -> Position:
    return Position(
        x=position.x - source_min_x + float(params.start_x_mm),
        y=position.y - source_min_y + float(params.start_y_mm),
        z=position.z,
        a=position.a,
        b=position.b,
        c=position.c,
    )


def _append_initial_start_xy_travel(
    commands: ParsedCommandList,
    params: ProcessParams,
    first_pose: Position,
    line: int,
    layer: int,
    *,
    feed_mm_s: float,
) -> int:
    start_pose = Position(
        x=0.0,
        y=0.0,
        z=0.0,
        a=float(params.default_a),
        b=float(params.default_b),
        c=float(params.default_c),
    )
    if _distance(start_pose, first_pose) <= _EPS:
        return line
    commands.append(
        MoveCommand(
            type="TRAVEL",
            cmd="G0",
            start_pos=start_pose,
            pos=first_pose,
            e_val=0.0,
            delta_e=0.0,
            feedrate=float(feed_mm_s) * 60.0,
            line=line,
            layer=layer,
            subtype="TRAVEL",
            raw="external_npz_start_xy_travel",
        )
    )
    return line + 1


def _startup_travel_count(job: SourceJob) -> int:
    value = job.meta.get("startup_travel_count", 0)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _source_travel_for_resin_path(
    job: SourceJob,
    layer: LayerPaths,
    deposit_index: int,
) -> TravelPath | None:
    if not layer.travel_paths:
        return None
    motion_order = job.meta.get("motion_order", {})
    records = motion_order.get(str(layer.index)) if isinstance(motion_order, dict) else None
    if isinstance(records, list) and records:
        pending_travel: int | None = None
        for record in records:
            if not isinstance(record, dict):
                continue
            kind = record.get("kind")
            index = record.get("index")
            if kind == "travel" and isinstance(index, int):
                pending_travel = index
            elif kind == "deposit":
                if index == deposit_index:
                    if (
                        pending_travel is not None
                        and 0 <= pending_travel < len(layer.travel_paths)
                    ):
                        return layer.travel_paths[pending_travel]
                    return None
                pending_travel = None
        return None
    startup_count = _startup_travel_count(job) if layer.index == job.layers[0].index else 0
    fallback_index = deposit_index + startup_count
    if 0 <= fallback_index < len(layer.travel_paths):
        return layer.travel_paths[fallback_index]
    return None


def _source_travel_for_fiber_path(
    job: SourceJob,
    layer: LayerPaths,
    fiber_index: int,
) -> TravelPath | None:
    """Return the explicit connector immediately before a fiber path.

    Native Prusa travel records remain associated only with resin deposition.
    The UI attaches these routes after the native list and records their exact
    indexes here, preventing a fiber connector from being mistaken for a
    Prusa travel on a later resin path.
    """

    root = job.meta.get("fiber_travel_path_indexes")
    if not isinstance(root, dict):
        return None
    indexes = root.get(str(layer.index))
    if not isinstance(indexes, list):
        return None
    connector_index = fiber_index - 1
    if not 0 <= connector_index < len(indexes):
        return None
    path_index = indexes[connector_index]
    if not isinstance(path_index, int) or not 0 <= path_index < len(layer.travel_paths):
        return None
    return layer.travel_paths[path_index]


def _append_linear_travel(
    commands: ParsedCommandList,
    start: Position,
    end: Position,
    params: ProcessParams,
    line: int,
    layer: int,
    *,
    raw: str,
) -> int:
    if _distance(start, end) <= _EPS:
        return line
    commands.append(
        MoveCommand(
            type="TRAVEL",
            cmd="G0",
            start_pos=start,
            pos=end,
            e_val=0.0,
            delta_e=0.0,
            feedrate=float(params.travel_feed_mm_s) * 60.0,
            line=line,
            layer=layer,
            subtype="TRAVEL",
            raw=raw,
        )
    )
    return line + 1


def _append_source_travel_path(
    commands: ParsedCommandList,
    travel_path: TravelPath,
    current_pose: Position | None,
    params: ProcessParams,
    line: int,
    layer: int,
    *,
    raw: str,
    source_min_x: float = 0.0,
    source_min_y: float = 0.0,
) -> tuple[int, Position]:
    points = [
        _offset_source_position(
            _position_from_row(row),
            params,
            source_min_x=source_min_x,
            source_min_y=source_min_y,
        )
        for row in travel_path.points
    ]
    if len(points) < 2:
        raise ValueError("source travel path must contain at least two points")
    if current_pose is None:
        current_pose = points[0]
    else:
        line = _append_linear_travel(
            commands,
            current_pose,
            points[0],
            params,
            line,
            layer,
            raw="external_npz_travel" if raw != "external_npz_start_xy_travel" else raw,
        )
        current_pose = points[0]

    # Prusa represents an uninterrupted G0 route as one source travel path.
    # Most such routes are a single straight move, but a path can also contain
    # deliberate detour waypoints added to avoid a perimeter or an internal
    # hole.  Only collapse a route when removing its interior vertices leaves
    # the exact same monotonic line.  A turn, a backtrack, or an ABC change is
    # therefore preserved as individual MoveCommands and cannot be shortened
    # through an obstacle by this pre-Core optimization.
    if len(points) >= 2 and _is_direct_source_travel(points):
        line = _append_linear_travel(
            commands,
            current_pose,
            points[-1],
            params,
            line,
            layer,
            raw=raw,
        )
        return line, points[-1]

    for point in points[1:]:
        line = _append_linear_travel(
            commands,
            current_pose,
            point,
            params,
            line,
            layer,
            raw=raw,
        )
        current_pose = point
    return line, current_pose


def _is_direct_source_travel(points: list[Position]) -> bool:
    """Return whether a source travel may safely lose its interior points.

    The source adapter coalesces consecutive G0 lines.  Multi-point paths are
    not automatically straight: Prusa's avoid-crossing route can use those
    points to go around a hole.  Directly joining only an ordered collinear
    sequence is geometry-preserving; every other route must retain its
    waypoints.
    """

    if len(points) <= 2:
        return True
    start = points[0]
    end = points[-1]
    direction = (
        end.x - start.x,
        end.y - start.y,
        end.z - start.z,
    )
    length_squared = sum(value * value for value in direction)
    if length_squared <= _EPS * _EPS:
        return False

    # Source coordinates are float64 but may have travelled through one
    # float32 NPZ round-trip.  This tolerance admits numerical noise only; it
    # is intentionally far below any meaningful detour clearance.
    tolerance = 1e-6
    previous_projection = 0.0
    for point in points:
        if (
            abs(point.a - start.a) > tolerance
            or abs(point.b - start.b) > tolerance
            or abs(point.c - start.c) > tolerance
        ):
            return False
        relative = (
            point.x - start.x,
            point.y - start.y,
            point.z - start.z,
        )
        projection = sum(a * b for a, b in zip(relative, direction)) / length_squared
        if projection < -tolerance or projection > 1.0 + tolerance:
            return False
        if projection + tolerance < previous_projection:
            return False
        nearest = tuple(start_value + projection * vector for start_value, vector in zip(
            (start.x, start.y, start.z), direction
        ))
        deviation = math.sqrt(sum(
            (actual - expected) ** 2
            for actual, expected in zip((point.x, point.y, point.z), nearest)
        ))
        if deviation > tolerance:
            return False
        previous_projection = max(previous_projection, projection)
    return True


def _position_from_row(row: np.ndarray) -> Position:
    return Position(
        x=float(row[0]),
        y=float(row[1]),
        z=float(row[2]),
        a=float(row[3]),
        b=float(row[4]),
        c=float(row[5]),
    )


def _distance(a: Position, b: Position) -> float:
    return math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)


def _tool_for_material(material: str) -> int:
    if material == "R":
        return _RESIN_GCODE_TOOL
    if material == "F":
        return _FIBER_GCODE_TOOL
    raise ValueError(f"unknown material: {material}")


def _subtype_for_material(material: str) -> str:
    if material == "R":
        return "RESIN_PRINT"
    if material == "F":
        return "FIBER_PRINT"
    raise ValueError(f"unknown material: {material}")


def _subtype_for_source_path(
    job: SourceJob,
    layer_index: int,
    material_path: MaterialPath,
) -> str:
    """Resolve an authored continuous-stroke declaration for one source path.

    Point arrays are necessarily polygonal even when their operation is one
    continuous deposition stroke (for example, a sampled conformal brim arc).
    The declaration is deliberately metadata-driven so legacy and Prusa source
    jobs retain their existing generic Core fitting behaviour.
    """

    material = material_path.material
    fallback = _subtype_for_material(material)
    declared_roles = _continuous_deposition_roles(job, material)
    if not declared_roles:
        return fallback
    role = _source_path_role(job, material, layer_index, int(material_path.order))
    if role in declared_roles:
        return "CONTINUOUS_SOURCE_PRINT"
    return fallback


def _continuous_deposition_roles(job: SourceJob, material: str) -> frozenset[str]:
    contract = job.meta.get("continuous_deposition_roles")
    if contract is None:
        return frozenset()
    if not isinstance(contract, dict):
        raise ValueError("continuous_deposition_roles must be an object when supplied")
    raw_roles = contract.get(material, ())
    if not isinstance(raw_roles, (list, tuple)) or not all(isinstance(role, str) for role in raw_roles):
        raise ValueError("continuous_deposition_roles material entries must be string lists")
    return frozenset(raw_roles)


def _source_path_role(
    job: SourceJob,
    material: str,
    layer_index: int,
    order: int,
) -> str | None:
    roles_root = job.meta.get("path_roles")
    if not isinstance(roles_root, dict):
        return None
    material_roles = roles_root.get(material)
    if not isinstance(material_roles, dict):
        return None
    layer_roles = material_roles.get(str(layer_index))
    if not isinstance(layer_roles, list) or order < 0 or order >= len(layer_roles):
        return None
    role = layer_roles[order]
    return role if isinstance(role, str) else None


def _source_resin_baseline_e_per_mm(job: SourceJob, params: ProcessParams) -> float:
    """Return unscaled nominal resin E/mm corresponding to an authored source E profile."""

    slicing = job.meta.get("slicing")
    if isinstance(slicing, dict):
        raw_w = slicing.get("line_width")
        raw_h = slicing.get("layer_height")
        try:
            width = float(raw_w) if raw_w is not None else 0.0
            height = float(raw_h) if raw_h is not None else 0.0
        except (TypeError, ValueError):
            width = height = 0.0
        if (
            math.isfinite(width)
            and math.isfinite(height)
            and width > 0.0
            and height > 0.0
            and slicing.get("slicing_kernel") == "prusa"
        ):
            w_eff = max(width, height)
            area = (w_eff - height) * height + math.pi * (0.5 * height) ** 2
            return float(area * RESIN_FILAMENT_LENGTH_PER_MM3)
    return float(
        RESIN_FIXED_BEAD_WIDTH_MM
        * float(params.resin.layer_height_mm)
        * RESIN_FILAMENT_LENGTH_PER_MM3
    )


def _source_e_scale_factor(
    job: SourceJob,
    material: str,
    params: ProcessParams,
    *,
    is_pva_support: bool = False,
    is_dense_fiber_covered: bool = False,
) -> float:
    """Scale factor applying Core resin/PVA extrusion controls to external source E profiles.

    Conformal lattice and solid double-sine bridge jobs already bake
    ``params.resin.e_per_mm()`` into their authored ``_E`` arrays upstream, so
    they must not be scaled a second time here.
    """

    if material != "R":
        return 1.0
    if isinstance(job.meta.get("conformal_lattice_path_bridge"), dict):
        return 1.0
    if params.resin.e_per_mm_override is not None:
        override = float(params.resin.e_per_mm_override)
        if not math.isfinite(override) or override < 0.0:
            raise ValueError("resin.e_per_mm_override must be finite and >= 0")
        baseline = _source_resin_baseline_e_per_mm(job, params)
        if not math.isfinite(baseline) or baseline <= 0.0:
            raise ValueError("resin baseline e_per_mm must be finite and > 0")
        return override / baseline
    if is_pva_support:
        scale = float(params.resin.pva_extrusion_scale)
    elif is_dense_fiber_covered:
        scale = float(params.resin.dense_fiber_extrusion_scale)
    else:
        scale = float(params.resin.extrusion_scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("resin extrusion scale must be finite and >= 0")
    return scale


def _e_per_mm_for_material(
    material: str,
    params: ProcessParams,
    *,
    is_pva_support: bool = False,
    is_dense_fiber_covered: bool = False,
) -> float:
    if material == "R":
        if is_pva_support:
            return params.resin.pva_e_per_mm()
        if is_dense_fiber_covered:
            return params.resin.dense_fiber_e_per_mm()
        return params.resin.e_per_mm()
    if material == "F":
        return params.fiber.e_per_mm()
    raise ValueError(f"unknown material: {material}")


def _feed_mm_s_for_material(
    material: str,
    params: ProcessParams,
    *,
    first_layer: bool,
    is_pva_support: bool = False,
) -> float:
    if material == "R" and is_pva_support:
        pva_feed = float(params.resin.pva_feed_mm_s)
        if first_layer:
            return min(float(params.resin.first_layer_feed_mm_s), pva_feed)
        return pva_feed
    process = _process_params_for_material(material, params)
    if first_layer:
        return float(process.first_layer_feed_mm_s)
    return float(process.feed_mm_s)


def _validate_logical_layer_sequence(job: SourceJob) -> None:
    """Keep curved jobs in explicit source-layer order before entering Core."""

    if job.meta.get("layer_semantics") is None:
        return
    validate_layer_semantics(job.meta)
    indexes = [layer.logical_layer_index for layer in job.layers]
    if indexes != sorted(indexes) or len(indexes) != len(set(indexes)):
        raise ValueError(
            "logical-layer source jobs must contain unique layer indexes in ascending order"
        )


def _travel_feed_mm_s_for_destination(
    params: ProcessParams,
    *,
    first_layer: bool,
) -> float:
    if first_layer:
        return float(params.first_layer_travel_feed_mm_s)
    return float(params.travel_feed_mm_s)


def _first_material_layer_indexes(job: SourceJob) -> dict[str, int]:
    indexes: dict[str, int] = {}
    for layer in job.layers:
        if layer.resin_paths and "R" not in indexes:
            indexes["R"] = layer.index
        if layer.fiber_paths and "F" not in indexes:
            indexes["F"] = layer.index
    return indexes


def _first_material_in_job(job: SourceJob, params: ProcessParams) -> str | None:
    for layer in job.layers:
        if layer.resin_paths or layer.fiber_paths:
            if params.primeline_enabled:
                return "R"
            return "R" if layer.resin_paths else "F"
    return None


def _job_materials(job: SourceJob) -> set[str]:
    materials: set[str] = set()
    for layer in job.layers:
        if layer.resin_paths:
            materials.add("R")
        if layer.fiber_paths:
            materials.add("F")
    return materials


def _append_startup_head_events(
    commands: ParsedCommandList,
    params: ProcessParams,
    line: int,
    job: SourceJob,
) -> int:
    active_materials = _job_materials(job)
    for material, code in (("R", "M106"), ("F", "M106"), ("R", "M104"), ("F", "M104")):
        if material not in active_materials:
            continue
        process = params.resin if material == "R" else params.fiber
        gcode_tool = _tool_for_material(material)
        subtype = _subtype_for_material(material)
        if code == "M104":
            if process.temperature_c <= 0:
                continue
            commands.append(
                MCommand(
                    type="M_COMMAND",
                    code="M104",
                    params={"S": float(process.temperature_c), "T": float(gcode_tool)},
                    line=line,
                    layer=0,
                    subtype=subtype,
                    raw=f"M104 T{gcode_tool} S{process.temperature_c}",
                    tool=gcode_tool,
                )
            )
        else:
            commands.append(
                MCommand(
                    type="M_COMMAND",
                    code="M106" if process.fan_enabled else "M107",
                    params={"T": float(gcode_tool)},
                    line=line,
                    layer=0,
                    subtype=subtype,
                    raw=("M106" if process.fan_enabled else "M107") + f" T{gcode_tool}",
                    tool=gcode_tool,
                )
            )
        line += 1
    return line


def _layer_part_footprint_for_fiber_lead_in(
    job: SourceJob,
    layer: LayerPaths,
    params: ProcessParams,
    *,
    source_min_x: float,
    source_min_y: float,
    cache: dict[int, PartFootprint2D],
) -> PartFootprint2D:
    """Resolve and cache the 2D part footprint used for fiber lead-in direction."""
    cached = cache.get(layer.index)
    if cached is not None:
        return cached

    dx = float(params.start_x_mm) - float(source_min_x)
    dy = float(params.start_y_mm) - float(source_min_y)

    def _footprint_for_resin_layer(target_layer: LayerPaths) -> PartFootprint2D:
        if not target_layer.resin_paths:
            return PartFootprint2D()
        xy_paths: list[np.ndarray] = []
        roles: list[str | None] = []
        for mp in target_layer.resin_paths:
            if _is_primeline_path(mp):
                continue
            pts = np.asarray(mp.points, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
                continue
            shifted = pts[:, :2].copy()
            shifted[:, 0] += dx
            shifted[:, 1] += dy
            xy_paths.append(shifted)
            roles.append(_source_path_role(job, "R", target_layer.index, int(mp.order)))
        return build_part_footprint_from_xy_paths(xy_paths, roles)

    footprint = _footprint_for_resin_layer(layer)
    if footprint.is_empty:
        # Prefer the nearest preceding resin layer (or nearest overall) when a
        # fiber layer has no co-located resin paths.
        candidates = sorted(
            (cand for cand in job.layers if cand.resin_paths and cand.index != layer.index),
            key=lambda cand: (0 if cand.index < layer.index else 1, abs(cand.index - layer.index)),
        )
        for cand in candidates:
            footprint = _footprint_for_resin_layer(cand)
            if not footprint.is_empty:
                break
    if footprint.is_empty and layer.fiber_paths:
        fiber_xy: list[np.ndarray] = []
        for mp in layer.fiber_paths:
            pts = np.asarray(mp.points, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
                continue
            shifted = pts[:, :2].copy()
            shifted[:, 0] += dx
            shifted[:, 1] += dy
            fiber_xy.append(shifted)
        footprint = build_part_footprint_from_xy_paths(fiber_xy)

    cache[layer.index] = footprint
    return footprint
