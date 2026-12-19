from pathlib import Path

import pytest

from external_npz_preprocessor.export_runner import (
    default_output_npz_dir,
    default_output_path_for_source,
    default_source_npz_template_dir,
    resolve_output_path,
)


def test_empty_output_path_defaults_to_named_data_output_directory(tmp_path):
    source = Path("/tmp/example/source_file.npz")

    assert resolve_output_path(source, "", data_root=tmp_path) == (
        tmp_path / "output_npz" / "source_file" / "source_file.npz"
    )


def test_default_preprocessor_data_directories_are_under_data_root(tmp_path):
    assert default_source_npz_template_dir(tmp_path) == (
        tmp_path / "external_npz_preprocessor" / "source_npz_templates"
    )
    assert default_output_npz_dir(tmp_path) == tmp_path / "output_npz"
    assert default_output_path_for_source("part_a.npz", data_root=tmp_path) == (
        tmp_path / "output_npz" / "part_a" / "part_a.npz"
    )


def test_convert_uses_shared_head_calibration_offsets(tmp_path, monkeypatch):
    import json
    import numpy as np

    import external_npz_preprocessor.export_runner as runner
    from external_npz_preprocessor.process_params import ProcessParams

    source = tmp_path / "source.npz"
    resin_paths = np.array([[[0.0, 0.0, 0.5], [2.0, 0.0, 0.5]]], dtype=np.float32)
    np.savez(source, meta=np.array(json.dumps({"format": "external_layer_paths_v1"})), layer_0000_R=resin_paths)
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps(
            {
                "resin": {"z_print_compensation_mm": 1.25},
                "fiber": {
                    "x_print_compensation_mm": 2.0,
                    "y_print_compensation_mm": -3.0,
                    "z_offset_mm": 4.0,
                },
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def fake_export_npz(commands, output_path, **kwargs):
        captured["kwargs"] = kwargs
        return {"rows": 0, "parts": 0, "total_s": 0.0}

    monkeypatch.setattr(runner, "export_npz", fake_export_npz)

    runner.convert_external_npz(
        source,
        tmp_path / "out.npz",
        ProcessParams(
            travel_feed_mm_s=7.0,
            first_layer_travel_feed_mm_s=2.0,
        ),
        calibration_path=calibration_path,
        cut_lift_mm=22.0,
        cut_travel_delay_s=11.0,
        cut_retract_delay_s=2.5,
    )

    assert captured["kwargs"]["tool_offset"] == (2.0, -3.0, 4.0)
    assert captured["kwargs"]["resin_z_print_compensation_mm"] == 1.25
    assert captured["kwargs"]["cut_lift_mm"] == 22.0
    assert captured["kwargs"]["cut_travel_delay_s"] == 11.0
    assert captured["kwargs"]["cut_retract_delay_s"] == 2.5
    assert captured["kwargs"]["default_feed_mm_s"] == 7.0
    assert captured["kwargs"]["max_angular_speed_deg_s"] == 25.0
    assert "fiber_retract_length_mm" not in captured["kwargs"]
    assert captured["kwargs"]["external_npz_cut_absolute_e"] is True


def test_convert_passes_curved_source_in_logical_layer_order_to_core(tmp_path, monkeypatch):
    import json
    import numpy as np

    import external_npz_preprocessor.export_runner as runner
    from external_npz_preprocessor.process_params import ProcessParams
    from path_processing_core.types import MoveCommand

    source = tmp_path / "curved_layers.npz"
    semantics = {
        "format": "logical_layer_v1",
        "layer_key": "logical_deposition_layer",
        "z_coordinate": "per_point_trajectory",
        "ordering": "ascending_layer_key_then_source_path_order",
        "reconstruct_layers_from_z": False,
    }
    np.savez(
        source,
        meta=np.array(json.dumps({"format": "external_layer_paths_v1", "layer_semantics": semantics})),
        layer_0000_R=np.asarray([[[0.0, 0.0, 1.4], [2.0, 0.0, 0.9]]], dtype=np.float64),
        layer_0001_R=np.asarray([[[2.0, 1.0, 0.6], [4.0, 1.0, 1.8]]], dtype=np.float64),
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps({"resin": {}, "fiber": {}}), encoding="utf-8"
    )
    captured = {}

    def fake_export_npz(commands, output_path, **kwargs):
        captured["commands"] = commands
        return {"rows": 0, "parts": 0, "total_s": 0.0}

    monkeypatch.setattr(runner, "export_npz", fake_export_npz)

    runner.convert_external_npz(
        source,
        tmp_path / "out.npz",
        ProcessParams(primeline_enabled=False),
        calibration_path=calibration_path,
    )

    moves = [
        command
        for command in captured["commands"]
        if isinstance(command, MoveCommand) and command.type == "PRINT"
    ]
    assert [move.layer for move in moves] == [0, 1]
    assert [move.start_pos.z for move in moves] == [1.4, 0.6]


def test_surface_mapped_job_uses_density_four_when_the_saved_value_is_zero(tmp_path, monkeypatch):
    import external_npz_preprocessor.export_runner as runner
    import numpy as np

    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob

    captured = {}

    def fake_export_npz(commands, output_path, **kwargs):
        captured["density"] = kwargs["density"]
        return {"rows": 0, "parts": 0, "total_s": 0.0}

    calibration = tmp_path / "head_offsets.json"
    calibration.write_text('{"resin": {}, "fiber": {}}', encoding="utf-8")
    job = SourceJob(
        meta={"surface_mapping": {"format": "surface_mapping_v1"}},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray(
                            [
                                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.6, 0.0, 0.0, 0.0],
                            ],
                            dtype=np.float64,
                        ),
                    )
                ],
            )
        ],
    )
    monkeypatch.setattr(runner, "export_npz", fake_export_npz)

    runner.convert_source_job(
        job,
        source_path=tmp_path / "mapped.npz",
        output_path=tmp_path / "core.npz",
        params=ProcessParams(density=0),
        calibration_path=calibration,
    )

    assert captured["density"] == 4


def test_surface_mapped_job_preserves_nonzero_density(tmp_path, monkeypatch):
    import external_npz_preprocessor.export_runner as runner
    import numpy as np

    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob

    captured = {}

    def fake_export_npz(commands, output_path, **kwargs):
        captured["density"] = kwargs["density"]
        return {"rows": 0, "parts": 0, "total_s": 0.0}

    calibration = tmp_path / "head_offsets.json"
    calibration.write_text('{"resin": {}, "fiber": {}}', encoding="utf-8")
    job = SourceJob(
        meta={"surface_mapping": {"format": "surface_mapping_v1"}},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray(
                            [
                                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.6, 0.0, 0.0, 0.0],
                            ],
                            dtype=np.float64,
                        ),
                    )
                ],
            )
        ],
    )
    monkeypatch.setattr(runner, "export_npz", fake_export_npz)

    runner.convert_source_job(
        job,
        source_path=tmp_path / "mapped.npz",
        output_path=tmp_path / "core.npz",
        params=ProcessParams(density=3),
        calibration_path=calibration,
    )

    assert captured["density"] == 3


def test_conformal_source_e_metadata_enables_only_the_explicit_core_mode(tmp_path, monkeypatch):
    import external_npz_preprocessor.export_runner as runner
    import numpy as np

    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob

    captured = {}

    def fake_export_npz(commands, output_path, **kwargs):
        captured["preserve_source_e_profile"] = kwargs["preserve_source_e_profile"]
        return {"rows": 0, "parts": 0, "total_s": 0.0}

    calibration = tmp_path / "head_offsets.json"
    calibration.write_text('{"resin": {}, "fiber": {}}', encoding="utf-8")
    job = SourceJob(
        meta={
            "core_processing": {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            }
        },
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                            np.asarray(
                                [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0], [1.0, 0.0, 0.5, 0.0, 0.0, 0.0]],
                                dtype=np.float64,
                            ),
                        extrusion=np.asarray([0.0, 1.0], dtype=np.float64),
                    )
                ],
            )
        ],
    )
    monkeypatch.setattr(runner, "export_npz", fake_export_npz)

    runner.convert_source_job(
        job,
        source_path=tmp_path / "conformal.npz",
        output_path=tmp_path / "core.npz",
        params=ProcessParams(),
        calibration_path=calibration,
    )

    assert captured["preserve_source_e_profile"] is True


def test_unknown_conformal_source_e_mode_fails_before_core_export(tmp_path):
    import numpy as np

    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob
    from external_npz_preprocessor.export_runner import convert_source_job

    job = SourceJob(
        meta={"core_processing": {"source_e_profile_mode": "unexpected"}},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R", 0,
                            np.asarray(
                                [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0], [1.0, 0.0, 0.5, 0.0, 0.0, 0.0]],
                                dtype=np.float64,
                            ),
                        extrusion=np.asarray([0.0, 1.0], dtype=np.float64),
                    )
                ],
            )
        ],
    )

    with pytest.raises(ValueError, match="unsupported core source_e_profile_mode"):
        convert_source_job(
            job,
            source_path=tmp_path / "bad.npz",
            output_path=tmp_path / "core.npz",
            params=ProcessParams(),
        )


def test_exporter_uses_curve_start_acceleration_without_changing_default(tmp_path, monkeypatch):
    import path_processing_core.npz_exporter as exporter
    from path_processing_core.polynomial_interpolator import InterpolatedPoint
    from path_processing_core.types import GlobalCurveCommand, Position

    captured = []

    def fake_sample_global_curve_iter(curve, **kwargs):
        captured.append((curve.raw, kwargs.get("t_acc")))
        yield InterpolatedPoint(
            t=0.0,
            pos=curve.start_pos,
            e=curve.e_val,
            extrude_speed=0.0,
            feedrate_mm_min=curve.feedrate,
            cmd_type=curve.type,
            line=curve.line,
            raw=curve.raw,
        )

    monkeypatch.setattr(
        exporter,
        "sample_global_curve_iter",
        fake_sample_global_curve_iter,
    )
    start = Position(0.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    end = Position(10.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    commands = [
        GlobalCurveCommand(
            type="PRINT",
            cmd="POLYLINE",
            start_pos=start,
            control_points=[end],
            e_val=1.0,
            delta_e=1.0,
            feedrate=600.0,
            line=1,
            raw="default_curve",
        ),
        GlobalCurveCommand(
            type="PRINT",
            cmd="POLYLINE",
            start_pos=start,
            control_points=[end],
            e_val=2.0,
            delta_e=1.0,
            feedrate=600.0,
            line=2,
            raw="fiber_curve",
            time_acc_s=4.5,
        ),
    ]

    exporter.export_npz(commands, str(tmp_path / "out.npz"), dt=0.004)

    assert captured == [("default_curve", None), ("fiber_curve", 4.5)]


def _decoded_src_lines(data):
    return [raw.decode("utf-8").rstrip("\x00") for raw in data["src_line"]]


def _decoded_event_types(data):
    vocab = {
        int(value): key.decode("utf-8").rstrip("\x00")
        for key, value in zip(data["event_type_vocab_keys"], data["event_type_vocab_vals"])
    }
    return [vocab[int(value)] for value in data["event_type"]]


def _next_src_line_group(src_lines, after_index):
    start = next(
        idx
        for idx in range(after_index + 1, len(src_lines))
        if src_lines[idx] != src_lines[after_index]
    )
    source = src_lines[start]
    end = next(
        (
            idx
            for idx in range(start + 1, len(src_lines))
            if src_lines[idx] != source
        ),
        len(src_lines),
    )
    return list(range(start, end))


def test_final_resin_only_layer_has_no_unneeded_end_travel(
    tmp_path,
):
    import json
    import numpy as np

    from external_npz_preprocessor.converter import source_job_to_parsed_commands
    from external_npz_preprocessor.export_runner import convert_external_npz
    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import load_source_npz
    from path_processing_core.types import MoveCommand

    source = tmp_path / "final_resin_layer.npz"
    np.savez(
        source,
        meta=np.array(json.dumps({"format": "external_layer_paths_v1"})),
        layer_0000_R=np.array(
            [[[0.0, 0.0, 0.5], [10.0, 0.0, 0.5]]],
            dtype=np.float32,
        ),
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps(
            {
                "resin": {"z_print_compensation_mm": 0.0},
                "fiber": {
                    "x_print_compensation_mm": 0.0,
                    "y_print_compensation_mm": 0.0,
                    "z_offset_mm": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    params = ProcessParams()
    commands = source_job_to_parsed_commands(
        load_source_npz(source, default_abc=params.default_abc),
        params,
    )
    assert not any(
        isinstance(cmd, MoveCommand)
        and cmd.raw == "external_npz_resin_layer_end_wipe"
        for cmd in commands
    )

    output = tmp_path / "out.npz"
    convert_external_npz(
        source,
        output,
        params,
        calibration_path=calibration_path,
    )

    with np.load(output) as data:
        src_lines = _decoded_src_lines(data)
        assert src_lines
        assert np.isclose(data["x"][-1], 20.0)
        assert np.isclose(data["y"][-1], 10.0)


def test_resin_layer_end_wipe_follows_retract_before_tool_change_safe_lift(tmp_path):
    import json
    import numpy as np

    from external_npz_preprocessor.converter import source_job_to_parsed_commands
    from external_npz_preprocessor.export_runner import convert_external_npz
    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import load_source_npz
    from path_processing_core.types import ExtrudeWait, MoveCommand, ToolChangeCommand

    source = tmp_path / "source.npz"
    np.savez(
        source,
        meta=np.array(json.dumps({"format": "external_layer_paths_v1"})),
        layer_0000_R=np.array(
            [[[0.0, 0.0, 0.5], [10.0, 0.0, 0.5]]],
            dtype=np.float32,
        ),
        layer_0000_F=np.array(
            [[[2.0, 1.0, 0.6], [8.0, 1.0, 0.6]]],
            dtype=np.float32,
        ),
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps(
            {
                "resin": {"z_print_compensation_mm": 0.0},
                "fiber": {
                    "x_print_compensation_mm": 1.0,
                    "y_print_compensation_mm": 0.0,
                    "z_offset_mm": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    params = ProcessParams()
    commands = source_job_to_parsed_commands(
        load_source_npz(source, default_abc=params.default_abc),
        params,
    )
    layer_end_wipe = next(
        cmd
        for cmd in commands
        if isinstance(cmd, MoveCommand)
        and cmd.raw == "external_npz_resin_layer_end_wipe"
    )
    wipe_command_index = commands.index(layer_end_wipe)
    retract_index = max(
        index for index, cmd in enumerate(commands[:wipe_command_index])
        if isinstance(cmd, ExtrudeWait) and cmd.raw == "external_npz_retract"
    )
    fiber_tool_change = next(
        cmd
        for cmd in commands[wipe_command_index + 1:]
        if isinstance(cmd, ToolChangeCommand) and cmd.tool == 0
    )
    assert retract_index < wipe_command_index
    assert np.isclose(layer_end_wipe.start_pos.x, 20.0)
    assert np.isclose(layer_end_wipe.pos.x, 20.0)
    assert np.isclose(layer_end_wipe.pos.y - layer_end_wipe.start_pos.y, 5.0)
    assert np.isclose(layer_end_wipe.delta_e, 0.0)

    output = tmp_path / "out.npz"
    convert_external_npz(
        source,
        output,
        params,
        calibration_path=calibration_path,
    )

    with np.load(output) as data:
        src_lines = _decoded_src_lines(data)
        events = _decoded_event_types(data)
        travel_rows = [
            index
            for index, src_line in enumerate(src_lines)
            if src_line == str(layer_end_wipe.line)
        ]
        tool_change_rows = [
            index
            for index, src_line in enumerate(src_lines)
            if src_line == str(fiber_tool_change.line)
        ]

        assert travel_rows
        assert tool_change_rows
        assert max(travel_rows) < min(tool_change_rows)
        assert np.isclose(data["x"][travel_rows[-1]], layer_end_wipe.pos.x)
        assert np.isclose(data["y"][travel_rows[-1]], layer_end_wipe.pos.y)
        assert np.allclose(data["z"][travel_rows], 0.5)
        assert np.allclose(data["e"][travel_rows], 0.0)
        assert np.isclose(np.max(data["z"][tool_change_rows]), 20.5)
        assert events.index("tool_change_cf") in tool_change_rows


def test_external_npz_reset_anchor_starts_at_zero_without_changing_ordinary_holds(
    tmp_path,
):
    import numpy as np

    from path_processing_core.npz_exporter import export_npz
    from path_processing_core.types import (
        ExtrudeWait,
        MoveCommand,
        Position,
        ResetECommand,
    )

    dt = 0.004
    hold_position = Position(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

    def export_after_reset(raw, filename):
        commands = [
            MoveCommand(
                type="TRAVEL",
                cmd="G0",
                start_pos=hold_position,
                pos=hold_position,
                e_val=0.0,
                delta_e=0.0,
                feedrate=600.0,
                line=1,
                layer=0,
                subtype="TRAVEL",
                raw="establish_hold_position",
                is_pure_state_change=False,
            ),
            ExtrudeWait(
                type="EXTRUDE_WAIT",
                wait_sec=dt,
                delta_e=5.0,
                feedrate=600.0,
                line=2,
                layer=0,
                subtype="TRAVEL",
                raw="accumulate_e",
            ),
            ResetECommand(
                type="RESET_E",
                val=0.0,
                line=3,
                layer=0,
                subtype="TRAVEL",
                raw="external_npz_path_reset",
            ),
            ExtrudeWait(
                type="EXTRUDE_WAIT",
                wait_sec=dt,
                delta_e=0.0,
                feedrate=600.0,
                line=4,
                layer=0,
                subtype="TRAVEL",
                raw=raw,
            ),
        ]
        output = tmp_path / filename
        export_npz(commands, str(output), dt=dt, enable_extrude_wait=True)
        return output

    anchor_output = export_after_reset("external_npz_reset_anchor", "anchor.npz")
    with np.load(anchor_output) as anchor_data:
        anchor_src_lines = _decoded_src_lines(anchor_data)
        anchor_event_types = _decoded_event_types(anchor_data)
        reset_idx = anchor_event_types.index("extrude_reset")
        anchor_idx = [
            idx for idx, source in enumerate(anchor_src_lines) if source == "4"
        ]

        assert np.isclose(anchor_data["e"][reset_idx], 5.0)
        assert len(anchor_idx) == 1
        assert np.isclose(anchor_data["e"][anchor_idx[0]], 0.0)
        for field in ("x", "y", "z", "a", "b", "c"):
            assert np.isclose(
                anchor_data[field][anchor_idx[0]],
                anchor_data[field][reset_idx],
            )

    near_match_output = export_after_reset(
        "external_npz_reset_anchor_suffix",
        "near_match.npz",
    )
    with np.load(near_match_output) as near_match_data:
        near_match_src_lines = _decoded_src_lines(near_match_data)
        near_match_idx = [
            idx for idx, source in enumerate(near_match_src_lines) if source == "4"
        ]

        assert len(near_match_idx) == 1
        assert np.isclose(near_match_data["e"][near_match_idx[0]], 5.0)


def test_external_npz_prime_settle_exports_125_stationary_rows(tmp_path):
    import numpy as np

    from path_processing_core.npz_exporter import export_npz
    from path_processing_core.types import ExtrudeWait, MoveCommand, Position

    dt = 0.004
    hold_position = Position(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    commands = [
        MoveCommand(
            type="TRAVEL",
            cmd="G0",
            start_pos=hold_position,
            pos=hold_position,
            e_val=0.0,
            delta_e=0.0,
            feedrate=600.0,
            line=10,
            layer=0,
            subtype="TRAVEL",
            raw="establish_hold_position",
            is_pure_state_change=False,
        ),
        ExtrudeWait(
            type="EXTRUDE_WAIT",
            wait_sec=dt,
            delta_e=2.0,
            feedrate=600.0,
            line=11,
            layer=0,
            subtype="TRAVEL",
            raw="external_npz_prime",
        ),
        ExtrudeWait(
            type="EXTRUDE_WAIT",
            wait_sec=0.5,
            delta_e=0.0,
            feedrate=600.0,
            line=12,
            layer=0,
            subtype="TRAVEL",
            raw="external_npz_prime_settle",
        ),
    ]
    output = tmp_path / "prime_settle.npz"

    export_npz(commands, str(output), dt=dt, enable_extrude_wait=True)

    with np.load(output) as data:
        settle_idx = [
            idx for idx, source in enumerate(_decoded_src_lines(data)) if source == "12"
        ]
        assert len(settle_idx) == 125
        for field, expected in zip(
            ("x", "y", "z"),
            (hold_position.x, hold_position.y, hold_position.z),
        ):
            assert np.allclose(data[field][settle_idx], expected)
        assert np.allclose(data["e"][settle_idx], 2.0)


def test_external_cut_uses_timed_resets_to_isolate_lift_and_retract(tmp_path):
    import numpy as np

    from path_processing_core.npz_exporter import export_npz
    from path_processing_core.types import (
        MCommand,
        MoveCommand,
        Position,
        ResetECommand,
    )

    commands = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            pos=Position(10.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            e_val=5.0,
            delta_e=5.0,
            feedrate=600.0,
            line=1,
            layer=0,
            subtype="FIBER",
            raw="fiber_print",
        ),
        MCommand(
            type="M_COMMAND",
            code="CUT",
            params={"P": 1.0},
            line=2,
            layer=0,
            subtype="FIBER",
            raw="external_npz_cut",
            tool=1,
        ),
        ResetECommand(
            type="RESET_E",
            val=0.0,
            line=3,
            layer=0,
            subtype="FIBER",
            raw="external_npz_path_reset",
        ),
    ]
    output = tmp_path / "timed_cut_resets.npz"

    export_npz(
        commands,
        str(output),
        dt=1.0,
        default_feed_mm_s=10.0,
        enable_extrude_wait=True,
        cut_lift_mm=12.5,
        cut_travel_delay_s=15.0,
        initial_tool_id=1,
        external_npz_cut_absolute_e=True,
    )

    with np.load(output) as data:
        events = _decoded_event_types(data)
        cut_idx = events.index("cut")
        reset_idx = [idx for idx, event in enumerate(events) if event == "extrude_reset"]
        assert len(reset_idx) == 4

        pre_cut_reset, high_reset, final_cut_reset, path_reset = reset_idx
        assert pre_cut_reset < cut_idx < high_reset < final_cut_reset < path_reset
        assert np.isclose(data["e"][pre_cut_reset], 5.0)
        assert np.isclose(data["e"][cut_idx - 1], 0.0)
        assert np.isclose(data["e"][cut_idx], 0.0)

        lift_and_settle = list(range(cut_idx + 1, high_reset))
        assert np.isclose(np.max(data["z"][lift_and_settle]), 12.5)
        assert np.isclose(np.max(data["e"][lift_and_settle]), 12.5)
        assert np.isclose(data["e"][lift_and_settle[-1]], 12.5)
        assert sum(np.isclose(data["e"][idx], 12.5) for idx in lift_and_settle) >= 3

        high_anchor = high_reset + 1
        assert np.isclose(data["e"][high_reset], 12.5)
        assert np.isclose(data["e"][high_anchor], 0.0)
        retract_and_settle = list(range(high_anchor + 1, final_cut_reset))
        assert np.allclose(data["z"][retract_and_settle], 12.5)
        assert np.isclose(np.min(data["e"][retract_and_settle]), -6.25)
        assert np.isclose(data["e"][retract_and_settle[-1]], -6.25)
        assert sum(np.isclose(data["e"][idx], -6.25) for idx in retract_and_settle) >= 3

        final_anchor = final_cut_reset + 1
        assert np.isclose(data["e"][final_cut_reset], -6.25)
        assert np.isclose(data["e"][final_anchor], 0.0)
        # Delays are anchored between sync barriers and their resets; no
        # trailing high-hold rows remain after the last reset.


def test_fiber_cut_and_ui_actions_use_independent_absolute_e_boundaries(tmp_path):
    import json
    import numpy as np

    from external_npz_preprocessor.export_runner import convert_external_npz
    from external_npz_preprocessor.process_params import FiberProcessParams, ProcessParams

    source = tmp_path / "two_fiber_paths.npz"
    fiber_paths = np.array(
        [
            [[0.0, 0.0, 0.6], [10.0, 0.0, 0.6]],
            [[30.0, 0.0, 0.6], [40.0, 0.0, 0.6]],
        ],
        dtype=np.float32,
    )
    np.savez(
        source,
        meta=np.array(json.dumps({"format": "external_layer_paths_v1"})),
        layer_0000_F=fiber_paths,
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps(
            {
                "resin": {"z_print_compensation_mm": 0.0},
                "fiber": {
                    "x_print_compensation_mm": 0.0,
                    "y_print_compensation_mm": 0.0,
                    "z_offset_mm": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out.npz"
    params = ProcessParams(
        dt=1.0,
        fiber=FiberProcessParams(
            extrusion_scale=1.0,
            feed_mm_s=10.0,
            retract_length_mm=4.0,
            prime_length_mm=6.0,
            retract_speed_mm_s=4.0,
            prime_speed_mm_s=6.0,
        ),
        travel_feed_mm_s=10.0,
    )

    convert_external_npz(
        source,
        out,
        params,
        calibration_path=calibration_path,
        cut_lift_mm=20.0,
        cut_travel_delay_s=0.0,
    )

    data = np.load(out)
    src_lines = _decoded_src_lines(data)
    event_types = _decoded_event_types(data)
    cut_idx = event_types.index("cut")
    cut_e = float(data["e"][cut_idx])
    cut_z = float(data["z"][cut_idx])

    pre_cut_reset_idx = cut_idx - 2
    pre_cut_anchor_idx = cut_idx - 1
    assert event_types[pre_cut_reset_idx] == "extrude_reset"
    assert data["e"][pre_cut_reset_idx] > 0.0
    assert event_types[pre_cut_anchor_idx] == ""
    assert np.isclose(data["e"][pre_cut_anchor_idx], 0.0)
    assert np.isclose(cut_e, 0.0)
    for field in ("x", "y", "z", "a", "b", "c"):
        assert np.isclose(data[field][pre_cut_anchor_idx], data[field][cut_idx])

    high_reset_idx = next(
        idx
        for idx in range(cut_idx + 1, len(event_types))
        if event_types[idx] == "extrude_reset"
    )
    lift_idx = list(range(cut_idx + 1, high_reset_idx))
    assert lift_idx
    assert np.isclose(np.max(data["z"][lift_idx]), cut_z + 20.0)
    assert np.isclose(np.max(data["e"][lift_idx]), 20.0)
    assert np.isclose(data["z"][lift_idx[-1]], cut_z + 20.0)
    assert np.isclose(data["e"][lift_idx[-1]], 20.0)
    assert np.isclose(data["e"][high_reset_idx], 20.0)
    assert np.isclose(data["z"][high_reset_idx], cut_z + 20.0)

    high_anchor_idx = high_reset_idx + 1
    assert np.isclose(data["e"][high_anchor_idx], 0.0)
    for field in ("x", "y", "z", "a", "b", "c"):
        assert np.isclose(data[field][high_anchor_idx], data[field][high_reset_idx])

    final_cut_reset_idx = next(
        idx
        for idx in range(high_anchor_idx + 1, len(event_types))
        if event_types[idx] == "extrude_reset"
    )
    retract_idx = list(range(high_anchor_idx + 1, final_cut_reset_idx))
    assert retract_idx
    assert np.allclose(data["z"][retract_idx], cut_z + 20.0)
    assert np.isclose(np.min(data["e"][retract_idx]), -10.0)
    assert np.isclose(data["e"][retract_idx[-1]], -10.0)
    assert np.isclose(data["e"][final_cut_reset_idx], -10.0)

    final_cut_anchor_idx = final_cut_reset_idx + 1
    assert np.isclose(data["e"][final_cut_anchor_idx], 0.0)
    path_reset_idx = next(
        idx
        for idx in range(final_cut_anchor_idx + 1, len(event_types))
        if event_types[idx] == "extrude_reset"
    )
    assert np.isclose(data["e"][path_reset_idx], 0.0)
    path_anchor_idx = path_reset_idx + 1
    assert np.isclose(data["e"][path_anchor_idx], 0.0)

    travel_idx = _next_src_line_group(src_lines, path_anchor_idx)
    assert travel_idx
    assert np.allclose(data["e"][travel_idx], 0.0)
    assert np.isclose(data["z"][travel_idx[0]], cut_z + 20.0)
    assert np.isclose(data["z"][travel_idx[-1]], cut_z)
    assert np.isclose(data["x"][travel_idx[0]], 20.0)
    assert np.isclose(data["x"][travel_idx[-1]], 40.0)
    assert np.allclose(data["y"][travel_idx], 10.0)

    second_cut_idx = event_types.index("cut", cut_idx + 1)
    second_pre_cut_reset_idx = second_cut_idx - 2
    second_pre_cut_anchor_idx = second_cut_idx - 1
    second_print_idx = list(range(travel_idx[-1] + 1, second_pre_cut_reset_idx))
    assert second_print_idx
    assert not any(event_types[idx] for idx in second_print_idx)
    assert np.min(data["e"][second_print_idx]) >= 0.0
    assert np.max(data["e"][second_print_idx]) > 0.0
    assert event_types[second_pre_cut_reset_idx] == "extrude_reset"
    assert data["e"][second_pre_cut_reset_idx] > 0.0
    assert np.isclose(data["e"][second_pre_cut_anchor_idx], 0.0)

    second_cut_z = float(data["z"][second_cut_idx])
    second_high_reset_idx = next(
        idx
        for idx in range(second_cut_idx + 1, len(event_types))
        if event_types[idx] == "extrude_reset"
    )
    second_lift_idx = list(range(second_cut_idx + 1, second_high_reset_idx))
    assert second_lift_idx
    assert np.isclose(
        np.max(data["z"][second_lift_idx]),
        second_cut_z + 20.0,
    )
    assert np.isclose(np.max(data["e"][second_lift_idx]), 20.0)
    assert np.isclose(data["e"][second_high_reset_idx], 20.0)

    second_high_anchor_idx = second_high_reset_idx + 1
    assert np.isclose(data["e"][second_high_anchor_idx], 0.0)
    second_final_cut_reset_idx = next(
        idx
        for idx in range(second_high_anchor_idx + 1, len(event_types))
        if event_types[idx] == "extrude_reset"
    )
    second_retract_idx = list(
        range(second_high_anchor_idx + 1, second_final_cut_reset_idx)
    )
    assert second_retract_idx
    assert np.allclose(data["z"][second_retract_idx], second_cut_z + 20.0)
    assert np.isclose(np.min(data["e"][second_retract_idx]), -10.0)
    assert np.isclose(data["e"][second_final_cut_reset_idx], -10.0)

    second_final_cut_anchor_idx = second_final_cut_reset_idx + 1
    assert np.isclose(data["e"][second_final_cut_anchor_idx], 0.0)
    path_reset_idx = next(
        idx
        for idx in range(second_final_cut_anchor_idx + 1, len(event_types))
        if event_types[idx] == "extrude_reset"
    )
    assert np.isclose(data["e"][path_reset_idx], 0.0)
    path_anchor_idx = _next_src_line_group(src_lines, path_reset_idx)
    assert len(path_anchor_idx) == 1
    assert np.isclose(data["e"][path_anchor_idx[0]], 0.0)


def test_convert_writes_startup_events_and_tool_reset_order_to_npz(tmp_path):
    import json
    import numpy as np

    from external_npz_preprocessor.process_params import ProcessParams

    source = tmp_path / "source.npz"
    resin_paths = np.array([[[0.0, 0.0, 0.5], [2.0, 0.0, 0.5]]], dtype=np.float32)
    fiber_paths = np.array([[[2.0, 0.0, 0.6], [4.0, 0.0, 0.6]]], dtype=np.float32)
    np.savez(
        source,
        meta=np.array(json.dumps({"format": "external_layer_paths_v1"})),
        layer_0000_R=resin_paths,
        layer_0000_F=fiber_paths,
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps(
            {
                "resin": {"z_print_compensation_mm": 0.0},
                "fiber": {
                    "x_print_compensation_mm": 0.0,
                    "y_print_compensation_mm": 0.0,
                    "z_offset_mm": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out.npz"

    from external_npz_preprocessor.export_runner import convert_external_npz

    convert_external_npz(source, out, ProcessParams(), calibration_path=calibration_path)

    with np.load(out) as data:
        events = _decoded_event_types(data)
        non_empty_events = [event for event in events if event]

        assert non_empty_events == [
            "fan_resin",
            "fan_cf",
            "heat_resin",
            "heat_cf",
            "extrude_reset",
            "extrude_reset",
            "extrude_reset",
            "tool_change_cf",
            "extrude_reset",
            "extrude_reset",
            "cut",
            "extrude_sync",
            "extrude_reset",
            "extrude_sync",
            "extrude_reset",
            "extrude_reset",
        ]

        cut_row_idx = events.index("cut")
        assert data["payload"][cut_row_idx].decode("utf-8").rstrip("\x00") == "1 sync_v1:2"

def test_convert_skips_fiber_startup_events_when_source_has_no_fiber_paths(tmp_path):
    import json
    import numpy as np

    from external_npz_preprocessor.export_runner import convert_external_npz
    from external_npz_preprocessor.process_params import ProcessParams

    source = tmp_path / "resin_only_source.npz"
    resin_paths = np.array(
        [[[0.0, 0.0, 0.5], [10.0, 0.0, 0.5]]],
        dtype=np.float32,
    )
    np.savez(
        source,
        meta=np.array(json.dumps({"format": "external_layer_paths_v1"})),
        layer_0000_R=resin_paths,
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(
        json.dumps(
            {
                "resin": {"z_print_compensation_mm": 0.0},
                "fiber": {
                    "x_print_compensation_mm": 0.0,
                    "y_print_compensation_mm": 0.0,
                    "z_offset_mm": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out.npz"

    convert_external_npz(source, out, ProcessParams(), calibration_path=calibration_path)

    data = np.load(out)
    event_vocab = {
        int(value): key.decode("utf-8").rstrip("\x00")
        for key, value in zip(data["event_type_vocab_keys"], data["event_type_vocab_vals"])
    }
    events = [event_vocab[int(value)] for value in data["event_type"]]
    non_empty_events = [event for event in events if event]

    assert "fan_resin" in non_empty_events
    assert "heat_resin" in non_empty_events
    assert "fan_cf" not in non_empty_events
    assert "heat_cf" not in non_empty_events


def test_system_npz_embeds_local_injection_catalog_and_row_markers(tmp_path):
    import json
    import numpy as np

    from path_processing_core.npz_exporter import export_npz
    from path_processing_core.types import MCommand, MoveCommand, Position, ToolChangeCommand

    p0 = Position(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    p1 = Position(5.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    p2 = Position(5.0, 5.0, 0.0, 0.0, 0.0, 0.0)
    commands = [
        MoveCommand(
            type="PRINT", cmd="G1", start_pos=p0, pos=p1,
            e_val=5.0, delta_e=5.0, feedrate=600.0, line=1,
            layer=0, subtype="RESIN", raw="resin_print",
        ),
        ToolChangeCommand(
            type="TOOL_CHANGE", tool=0, line=2, layer=0,
            subtype="TRAVEL", raw="tool_change_to_fiber",
        ),
        MoveCommand(
            type="PRINT", cmd="G1", start_pos=p1, pos=p2,
            e_val=5.0, delta_e=5.0, feedrate=600.0, line=3,
            layer=0, subtype="FIBER", raw="fiber_print",
        ),
        MCommand(
            type="M_COMMAND", code="CUT", params={"P": 1.0}, line=4,
            layer=0, subtype="FIBER", raw="external_npz_cut", tool=1,
        ),
        MoveCommand(
            type="TRAVEL", cmd="G0", start_pos=p2, pos=p0,
            e_val=0.0, delta_e=0.0, feedrate=600.0, line=5,
            layer=0, subtype="TRAVEL", raw="after_cut_travel",
        ),
    ]
    output = tmp_path / "marked.npz"

    export_npz(
        commands,
        str(output),
        dt=0.1,
        chunk_size=8,
        default_feed_mm_s=10.0,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
        tool_offset=(1.0, 2.0, 3.0),
        tool_change_safe_lift_mm=4.0,
        cut_lift_mm=1.0,
        cut_travel_delay_s=3.0,
    )

    parts = sorted(output.parent.glob("marked_part*.npz"))
    assert len(parts) > 1
    seq_parts = []
    block_parts = []
    role_parts = []
    for part in parts:
        with np.load(part, allow_pickle=False) as data:
            manifest = json.loads(str(data["core_injection_manifest"].item()))
            assert manifest["format"] == "core_npz_local_injection_v1"
            assert manifest["schema_version"] == 1
            assert manifest["sample_period_s"] == 0.1
            assert manifest["base_parameters"]["tool_offset"] == [1.0, 2.0, 3.0]
            assert {"tool_change", "cut", "resin_z_compensation"}.issubset(
                block["kind"] for block in manifest["blocks"]
            )
            assert len(data["core_injection_block_id"]) == len(data["seq"])
            seq_parts.append(data["seq"].copy())
            block_parts.append(data["core_injection_block_id"].copy())
            role_parts.append(data["core_injection_role"].copy())

    seq = np.concatenate(seq_parts)
    block_ids = np.concatenate(block_parts)
    roles = np.concatenate(role_parts)
    assert np.all(np.diff(seq) == 1)
    marked = block_ids > 0
    assert np.any(marked)
    marked_roles = set(int(value) for value in roles[marked])
    assert {1, 2, 4, 5, 6, 7}.issubset(marked_roles)


@pytest.mark.parametrize("tool_offset", [(0.0, 0.0, 0.0), (3.0, -4.0, 2.0)])
def test_fiber_prepare_executes_at_lifted_pose_before_bridge_and_cut_travel(
    tmp_path, tool_offset
):
    import json
    import numpy as np

    from external_npz_preprocessor.export_runner import convert_source_job
    from external_npz_preprocessor.process_params import (
        CoreExportParams,
        FiberProcessParams,
        ProcessParams,
        ResinProcessParams,
    )
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob
    from path_processing_core.npz_exporter import export_npz
    from path_processing_core.parallel_npz_exporter import export_npz_parallel_by_layer
    from path_processing_core.types import ExtrudeWait, MoveCommand

    def _mat(material, pts):
        arr = np.asarray(pts, dtype=np.float64)
        return MaterialPath(
            material=material,
            order=0,
            points=np.hstack((arr, np.zeros((len(arr), 3), dtype=np.float64))),
        )

    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[_mat("R", [[0.0, 0.0, 0.5], [10.0, 0.0, 0.5]])],
                fiber_paths=[_mat("F", [[20.0, 6.0, 0.6], [30.0, 6.0, 0.6]])],
            ),
            LayerPaths(
                index=1,
                fiber_paths=[_mat("F", [[40.0, 12.0, 0.8], [50.0, 12.0, 0.8]])],
            ),
        ],
    )
    calibration = tmp_path / "head_offsets.json"
    calibration.write_text(json.dumps({"resin": {}, "fiber": {}}), encoding="utf-8")
    params = ProcessParams(
        primeline_enabled=False,
        start_x_mm=0.0,
        start_y_mm=0.0,
        dt=0.004,
        prime_settle_s=0.04,
        travel_feed_mm_s=20.0,
        first_layer_travel_feed_mm_s=20.0,
        resin=ResinProcessParams(prime_length_mm=1.0, retract_length_mm=1.0),
        fiber=FiberProcessParams(
            prime_length_mm=0.6,
            prime_speed_mm_s=10.0,
            retract_length_mm=0.4,
            retract_speed_mm_s=10.0,
            feed_mm_s=10.0,
            first_layer_feed_mm_s=10.0,
        ),
        export=CoreExportParams(
            fiber_x_print_compensation_mm=tool_offset[0],
            fiber_y_print_compensation_mm=tool_offset[1],
            fiber_z_print_compensation_mm=tool_offset[2],
            resin_z_print_compensation_mm=0.0,
            tool_change_safe_lift_mm=10.0,
            cut_lift_mm=6.0,
            cut_retract_delay_s=0.04,
            cut_travel_delay_s=0.04,
        ),
    )
    captured = {}
    output = tmp_path / "fiber_pre_travel.npz"
    convert_source_job(
        job,
        source_path=tmp_path / "source.npz",
        output_path=output,
        params=params,
        calibration_path=calibration,
        commands_callback=lambda cmds: captured.setdefault("commands", list(cmds)),
    )

    commands = captured["commands"]
    ox, oy, oz = tool_offset
    with np.load(output, allow_pickle=False) as data:
        src_lines = _decoded_src_lines(data)
        events = _decoded_event_types(data)
        role_vocab = {
            int(v): k.decode("utf-8").rstrip("\x00")
            for k, v in zip(
                data["core_injection_role_vocab_keys"],
                data["core_injection_role_vocab_vals"],
            )
        }
        roles = [role_vocab[int(v)] for v in data["core_injection_role"]]
        xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)

        # Entire sampled trajectory remains continuous without step jumps.
        assert float(np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1))) < 0.15

        tc_idx = events.index("tool_change_cf")
        tc_block = int(data["core_injection_block_id"][tc_idx])
        bridge_rows = [
            i for i, r in enumerate(roles)
            if r == "tool_change_bridge" and int(data["core_injection_block_id"][i]) == tc_block
        ]
        assert bridge_rows

        lifted_pose = np.array([10.0 + ox, 5.0 + oy, 10.5])
        assert not any(
            isinstance(c, ExtrudeWait)
            and c.subtype == "FIBER_PRINT"
            and abs(c.delta_e) > 1e-9
            for c in commands
        )
        f0_print_cmd = next(
            c for c in commands
            if isinstance(c, MoveCommand) and c.subtype == "FIBER_PRINT" and c.layer == 0
        )

        # Bridge runs at E=0 from lifted pose straight to layer-0 fiber start.
        assert tc_idx < bridge_rows[0]
        assert np.allclose(xyz[bridge_rows[0]], lifted_pose, atol=1e-5)
        assert np.allclose(xyz[bridge_rows[-1]], [20.0 + ox, 6.0 + oy, 0.6 + oz], atol=1e-5)
        assert np.allclose(data["e"][bridge_rows], 0.0, atol=1e-6)
        f0_print_rows = [
            i for i, s in enumerate(src_lines)
            if s == str(f0_print_cmd.line) and int(data["event_flag"][i]) == 0
        ]
        assert f0_print_rows[0] == bridge_rows[-1] + 1

        # Layer 1 consecutive fiber-only layer travels directly from layer 0 CUT lifted pose without prime.
        f1_travel_cmd = next(
            c for c in commands
            if isinstance(c, MoveCommand) and c.type == "TRAVEL" and c.layer == 1
        )
        f1_print_cmd = next(
            c for c in commands
            if isinstance(c, MoveCommand) and c.subtype == "FIBER_PRINT" and c.layer == 1
        )
        f1_travel_rows = [
            i for i, s in enumerate(src_lines)
            if s == str(f1_travel_cmd.line) and int(data["event_flag"][i]) == 0
        ]
        f1_print_rows = [
            i for i, s in enumerate(src_lines)
            if s == str(f1_print_cmd.line) and int(data["event_flag"][i]) == 0
        ]
        assert f1_print_rows[0] == f1_travel_rows[-1] + 1
        assert np.allclose(
            xyz[f1_travel_rows[0]], [30.0 + ox, 6.0 + oy, 6.6 + oz], atol=1e-5
        )
        assert np.allclose(data["e"][f1_travel_rows], 0.0, atol=1e-6)

        if tool_offset == (0.0, 0.0, 0.0):
            serial_out = tmp_path / "serial.npz"
            parallel_out = tmp_path / "parallel.npz"
            kwargs = dict(
                dt=0.004,
                default_feed_mm_s=20.0,
                enable_extrude_wait=True,
                tool_offset=(0.0, 0.0, 0.0),
                resin_z_print_compensation_mm=0.0,
                tool_change_safe_lift_mm=10.0,
                cut_lift_mm=6.0,
                cut_retract_delay_s=0.04,
                cut_travel_delay_s=0.04,
                external_npz_cut_absolute_e=True,
            )
            export_npz(commands, str(serial_out), **kwargs)
            export_npz_parallel_by_layer(commands, str(parallel_out), max_workers=2, **kwargs)
            with np.load(serial_out, allow_pickle=False) as s_data, np.load(
                parallel_out, allow_pickle=False
            ) as p_data:
                assert s_data.files == p_data.files
                for key in s_data.files:
                    assert np.array_equal(s_data[key], p_data[key]), key


def test_piecewise_preserve_v1_allows_external_fiber_without_e_for_surface_mapping(
    tmp_path, monkeypatch
):
    import numpy as np

    import external_npz_preprocessor.export_runner as runner
    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob

    captured = {}

    def fake_export_npz(commands, output_path, **kwargs):
        captured["preserve_source_e_profile"] = kwargs["preserve_source_e_profile"]
        return {"rows": 0, "parts": 0, "total_s": 0.0}

    monkeypatch.setattr(runner, "export_npz", fake_export_npz)
    calibration = tmp_path / "head_offsets.json"
    calibration.write_text('{"resin": {}, "fiber": {}}', encoding="utf-8")

    layers = [
        LayerPaths(
            index=0,
            resin_paths=[
                MaterialPath(
                    "R",
                    0,
                    np.asarray([[0, 0, 0.5, 0, 0, 0], [5, 0, 0.5, 0, 0, 0]], dtype=np.float64),
                    extrusion=np.asarray([0.0, 2.0], dtype=np.float64),
                )
            ],
            fiber_paths=[
                MaterialPath(
                    "F",
                    0,
                    np.asarray([[0, 0, 0.6, 0, 0, 0], [5, 0, 0.6, 0, 0, 0]], dtype=np.float64),
                    extrusion=None,
                )
            ],
        )
    ]
    surface_job = SourceJob(
        meta={
            "surface_mapping": {"format": "surface_mapping_v1"},
            "core_processing": {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            },
        },
        layers=layers,
    )
    runner.convert_source_job(
        surface_job,
        source_path=tmp_path / "curved.npz",
        output_path=tmp_path / "core.npz",
        params=ProcessParams(),
        calibration_path=calibration,
    )
    assert captured["preserve_source_e_profile"] is True

    conformal_job = SourceJob(
        meta={
            "conformal_lattice_path_bridge": {
                "job_kind": "conformal_honeycomb",
                "source_surface_sha256": "a" * 64,
            },
            "core_processing": {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            },
        },
        layers=layers,
    )
    with pytest.raises(ValueError, match="explicit E array"):
        runner.convert_source_job(
            conformal_job,
            source_path=tmp_path / "conformal.npz",
            output_path=tmp_path / "core2.npz",
            params=ProcessParams(),
            calibration_path=calibration,
        )


def test_export_runner_and_cli_propagate_fiber_corner_outer_arc_compensation(tmp_path):
    import json
    import math
    import numpy as np

    import external_npz_preprocessor.cli as cli
    import external_npz_preprocessor.export_runner as runner
    from external_npz_preprocessor.process_params import CoreExportParams, FiberProcessParams, ProcessParams
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob

    args = cli.build_parser().parse_args(
        [
            "--source",
            "in.npz",
            "--fiber-corner-outer-arc-compensation",
            "--fiber-corner-effective-half-width-mm",
            "0.6",
            "--fiber-corner-straight-radius-mm",
            "16.0",
            "--fiber-corner-full-radius-mm",
            "7.0",
            "--fiber-corner-max-extrusion-scale",
            "1.3",
            "--fiber-corner-curvature-window-mm",
            "1.2",
            "--no-fiber-corner-cap-extrusion-rate",
        ]
    )
    cli_params = cli.params_from_args(args)
    assert cli_params.fiber.corner_outer_arc_compensation_enabled is True
    assert cli_params.fiber.corner_effective_half_width_mm == pytest.approx(0.6)
    assert cli_params.fiber.corner_straight_radius_mm == pytest.approx(16.0)
    assert cli_params.fiber.corner_full_radius_mm == pytest.approx(7.0)
    assert cli_params.fiber.corner_max_extrusion_scale == pytest.approx(1.3)
    assert cli_params.fiber.corner_curvature_window_mm == pytest.approx(1.2)
    assert cli_params.fiber.corner_cap_extrusion_rate is False

    # End-to-end convert_source_job with a straight -> R=5 mm semicircle -> straight fiber path
    arc_pts = [[0.0, 0.0, 0.6, 0.0, 0.0, 0.0], [35.0, 0.0, 0.6, 0.0, 0.0, 0.0]]
    for i in range(1, 91):
        th = -0.5 * math.pi + math.pi * (i / 90)
        arc_pts.append([35.0 + 5.0 * math.cos(th), 5.0 + 5.0 * math.sin(th), 0.6, 0.0, 0.0, 0.0])
    arc_pts.append([0.0, 10.0, 0.6, 0.0, 0.0, 0.0])

    job = SourceJob(
        meta={"format": "external_layer_paths_v1"},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[
                    MaterialPath(
                        "R",
                        0,
                        np.asarray([[0, 0, 0.5, 0, 0, 0], [35, 0, 0.5, 0, 0, 0]], dtype=np.float64),
                    )
                ],
                fiber_paths=[
                    MaterialPath("F", 0, np.asarray(arc_pts, dtype=np.float64))
                ],
            )
        ],
    )
    calibration = tmp_path / "head_offsets.json"
    calibration.write_text('{"resin": {}, "fiber": {}}', encoding="utf-8")

    common_export = CoreExportParams(
        fiber_x_print_compensation_mm=0.0,
        fiber_y_print_compensation_mm=0.0,
        fiber_z_print_compensation_mm=0.0,
        resin_z_print_compensation_mm=0.0,
    )
    base_out = tmp_path / "base.npz"
    comp_out = tmp_path / "comp.npz"
    runner.convert_source_job(
        job,
        source_path=tmp_path / "src.npz",
        output_path=base_out,
        params=ProcessParams(
            fiber=FiberProcessParams(feed_mm_s=10.0, first_layer_feed_mm_s=10.0),
            primeline_enabled=False,
            export=common_export,
        ),
        calibration_path=calibration,
    )
    runner.convert_source_job(
        job,
        source_path=tmp_path / "src.npz",
        output_path=comp_out,
        params=ProcessParams(
            fiber=FiberProcessParams(
                feed_mm_s=10.0,
                first_layer_feed_mm_s=10.0,
                corner_outer_arc_compensation_enabled=True,
                corner_effective_half_width_mm=0.5,
                corner_straight_radius_mm=15.0,
                corner_full_radius_mm=8.0,
                corner_max_extrusion_scale=1.25,
                corner_curvature_window_mm=1.5,
                corner_cap_extrusion_rate=True,
            ),
            primeline_enabled=False,
            export=common_export,
        ),
        calibration_path=calibration,
    )
    with np.load(base_out, allow_pickle=False) as b, np.load(comp_out, allow_pickle=False) as c:
        f_b = (b["tool_id"] == 1) & (b["move_type"] == 1) & (b["z"] < 5.0)
        f_c = (c["tool_id"] == 1) & (c["move_type"] == 1) & (c["z"] < 5.0)
        assert float(c["e"][f_c].max()) > float(b["e"][f_b].max()) + 1.0
        manifest = json.loads(str(c["core_injection_manifest"].item()))
        assert manifest["base_parameters"]["fiber_corner_compensation"]["enabled"] is True
