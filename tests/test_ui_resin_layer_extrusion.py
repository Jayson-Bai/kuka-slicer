"""The slicer's Core dialog controls only body resin layer boundary E lengths."""
from dataclasses import replace
import importlib

import numpy as np
import pytest

from kuka_slicer.ui_server import (
    _ensure_offline_planner_import_paths,
    _index_html,
    _parse_core_process_params,
    _preview_payload_from_final_core_npz,
    _core_preview_overlay_from_commands,
)
from kuka_slicer.slicer import SliceConfig


_ensure_offline_planner_import_paths()
process = importlib.import_module("external_npz_preprocessor.process_params")
source = importlib.import_module("external_npz_preprocessor.source_npz")
converter = importlib.import_module("external_npz_preprocessor.converter")
types = importlib.import_module("path_processing_core.types")


def _params(start="3", end="0.5", **extra):
    return _parse_core_process_params({
        "core_resin_prime_length": ["2"],
        "core_resin_prime_speed": ["10"],
        "core_resin_retract_length": ["1"],
        "core_resin_retract_speed": ["5"],
        "core_resin_layer_start_prime": [start],
        "core_resin_layer_end_retract": [end],
        "core_primeline_length": ["5"],
        "core_prime_settle": ["0.04"],
        "core_tool_safe_lift": ["2"],
        "core_cut_lift": ["1"],
        "core_cut_wait": ["0.004"],
        **extra,
    }, process, defaults=process.ProcessParams())


def _job(path_count):
    def path(material, order, layer):
        return source.MaterialPath(material, order, np.array([
            [0, order * 2, 0.5 + layer, 0, 0, 0],
            [4, order * 2, 0.5 + layer, 0, 0, 0],
        ], dtype=np.float32))
    return source.SourceJob(meta={}, layers=[source.LayerPaths(
        index=layer, resin_paths=[path("R", index, layer) for index in range(path_count)],
        fiber_paths=[path("F", 0, layer)],
    ) for layer in range(2)])


def _print_phases(commands):
    curves = [i for i, command in enumerate(commands)
              if isinstance(command, types.MoveCommand) and command.type == "PRINT"]
    for position, index in enumerate(curves):
        previous = curves[position - 1] + 1 if position else 0
        following = curves[position + 1] if position + 1 < len(curves) else len(commands)
        before = [cmd for cmd in commands[previous:index]
                  if isinstance(cmd, types.ExtrudeWait) and cmd.raw == "external_npz_prime"]
        after = [cmd for cmd in commands[index + 1:following]
                 if isinstance(cmd, types.ExtrudeWait) and cmd.raw == "external_npz_retract"]
        yield commands[index], before, after


def test_dialog_fields_are_visible_in_resin_section_and_all_submission_routes():
    html = _index_html()
    resin_section = html.split("<h4>树脂</h4>", 1)[1].split("<h4>纤维</h4>", 1)[0]
    for element, key, field in (
        ("coreResinLayerStartPrime", "core_resin_layer_start_prime", "layer_start_prime_mm"),
        ("coreResinLayerEndRetract", "core_resin_layer_end_retract", "layer_end_retract_mm"),
    ):
        assert f'id="{element}" type="number" min="0"' in resin_section
        assert f"['{element}', '{key}', 'resin', '{field}']" in html
        # Settings persistence and both slice/preview FormData builders include the new controls.
        assert html.count(f"'{element}',") == 3
    assert "不含 Primeline" in resin_section


def test_blank_zero_saved_defaults_and_configuration_round_trip(tmp_path):
    blank = _params("", "")
    assert blank.resin.layer_start_prime_mm is None
    assert blank.resin.layer_end_retract_mm is None
    explicit = _params("0", "4.125")
    assert explicit.resin.layer_start_prime_mm == 0
    assert explicit.resin.layer_end_retract_mm == 4.125
    parsed = _parse_core_process_params({}, process, defaults=explicit)
    assert parsed.resin.layer_start_prime_mm == 0
    assert parsed.resin.layer_end_retract_mm == 4.125
    config = importlib.import_module("external_npz_preprocessor.param_config")
    path = tmp_path / "params.json"
    config.save_print_params(explicit, path)
    assert config.load_print_params(path) == explicit
    path.write_text('{"params":{"resin":{"prime_length_mm":2}}}', encoding="utf-8")
    legacy = config.load_print_params(path)
    assert legacy.resin.layer_start_prime_mm is None and legacy.resin.layer_end_retract_mm is None


@pytest.mark.parametrize("path_count", [1, 3])
@pytest.mark.parametrize("primeline", [False, True])
@pytest.mark.parametrize("start,end", [("3", "0.5"), ("0", "0"), ("", "")])
def test_only_entity_first_prime_and_last_retract_change(path_count, primeline, start, end):
    params = _params(start, end, core_primeline_enabled=[str(primeline).lower()])
    job = _job(path_count)
    commands = converter.source_job_to_parsed_commands(job, params)
    resin_counts = {}
    for curve, before, after in _print_phases(commands):
        if curve.subtype == "FIBER_PRINT":
            continue
        is_primeline = curve.raw == "external_npz_primeline"
        ordinal = resin_counts.get(curve.layer, 0)
        expected_prime = 2 if is_primeline or ordinal != 0 or start == "" else float(start)
        expected_retract = 1 if is_primeline or ordinal != path_count - 1 or end == "" else float(end)
        assert sum(cmd.delta_e for cmd in before) == pytest.approx(expected_prime)
        assert sum(cmd.delta_e for cmd in after) == pytest.approx(-expected_retract)
        assert all(cmd.wait_sec == pytest.approx(cmd.delta_e / 10) for cmd in before)
        assert all(cmd.wait_sec == pytest.approx(-cmd.delta_e / 5) for cmd in after)
        if not is_primeline:
            resin_counts[curve.layer] = ordinal + 1
    assert resin_counts == {0: path_count, 1: path_count}
    # No geometric, tool-change, reset, or fiber E changes accompany these overrides.
    baseline = converter.source_job_to_parsed_commands(job, replace(
        params, resin=replace(params.resin, layer_start_prime_mm=None, layer_end_retract_mm=None),
    ))
    for cls in (types.ToolChangeCommand, types.ResetECommand):
        assert [(cmd.type, cmd.layer) for cmd in commands if isinstance(cmd, cls)] == [
            (cmd.type, cmd.layer) for cmd in baseline if isinstance(cmd, cls)]
    old_curves = [cmd for cmd in baseline if isinstance(cmd, types.MoveCommand) and cmd.type == "PRINT"]
    new_curves = [cmd for cmd in commands if isinstance(cmd, types.MoveCommand) and cmd.type == "PRINT"]
    for old, new in zip(old_curves, new_curves, strict=True):
        assert old.start_pos == new.start_pos and old.pos == new.pos
        assert old.delta_e == new.delta_e and old.feedrate == new.feedrate
    # A zero override removes only feed, preserving the original settle pause.
    assert [cmd.wait_sec for cmd in commands if getattr(cmd, "raw", "") == "external_npz_prime_settle"] == [
        cmd.wait_sec for cmd in baseline if getattr(cmd, "raw", "") == "external_npz_prime_settle"]


def test_final_npz_contains_requested_entity_boundary_e_distances(tmp_path):
    params, job = _params(), _job(3)
    commands = converter.source_job_to_parsed_commands(job, params)
    runner = importlib.import_module("external_npz_preprocessor.export_runner")
    path = tmp_path / "core.npz"
    runner.convert_source_job(job, source_path="source.npz", output_path=path, params=params)
    with np.load(path, allow_pickle=False) as data:
        for command in commands:
            if not isinstance(command, types.ExtrudeWait) or command.delta_e == 0:
                continue
            if command.raw not in ("external_npz_prime", "external_npz_retract"):
                continue
            rows = np.flatnonzero((data["src_line"] == str(command.line).encode()) & (data["event_flag"] == 0))
            assert len(rows) and rows[0] > 0
            delta = float(data["e"][rows[-1]] - data["e"][rows[0] - 1])
            assert delta == pytest.approx(command.delta_e, abs=1e-5)


@pytest.mark.parametrize("name", ["core_resin_layer_start_prime", "core_resin_layer_end_retract"])
@pytest.mark.parametrize("value", ["-1", "nan", "inf", "invalid"])
def test_invalid_new_lengths_are_rejected(name, value):
    with pytest.raises(ValueError):
        _params(**{name: [value]})


@pytest.mark.parametrize("curved", [False, True])
def test_wipe_is_separate_in_final_npz_and_main_preview(tmp_path, curved):
    params, job = _params(), _job(3)
    if curved:
        for layer in job.layers:
            layer.resin_paths[-1].points[-1, 2:] += np.array([0.2, 4, 5, 6])
    commands = converter.source_job_to_parsed_commands(job, params)
    wipes = [cmd for cmd in commands if getattr(cmd, "raw", "") == "external_npz_resin_layer_end_wipe"]
    assert len(wipes) == 2
    runner = importlib.import_module("external_npz_preprocessor.export_runner")
    path = tmp_path / "wipe_preview.npz"
    runner.convert_source_job(job, source_path="source.npz", output_path=path, params=params)
    preview = _preview_payload_from_final_core_npz(path, SliceConfig())
    visible = [entry for layer in preview["layers"] for entry in layer["motion_paths"]
               if entry["role"] == "resin_wipe"]
    assert len(visible) == len(wipes)
    with np.load(path, allow_pickle=False) as data:
        for command, entry in zip(wipes, visible, strict=True):
            assert entry["kind"] == "travel"
            points = np.asarray(entry["points"])
            assert points[-1, 1] - points[0, 1] == pytest.approx(5, abs=1e-5)
            assert np.allclose(points[:, 0], command.start_pos.x)
            assert np.allclose(points[:, 2], command.start_pos.z)
            rows = np.flatnonzero((data["src_line"] == str(command.line).encode()) & (data["event_flag"] == 0))
            assert np.all(data["core_injection_role"][rows] == 12)
            assert np.ptp(data["e"][rows]) == 0
            assert np.all(data["tool_id"][rows] == 2)
            for key in ("x", "z", "a", "b", "c"):
                assert np.ptp(data[key][rows]) == 0
            # Preceding retraction/reset has finished; switch-head event comes afterwards.
            following_events = np.flatnonzero(data["event_flag"][rows[-1] + 1:] != 0)
            assert len(following_events)
            assert data["event_type"][rows[-1] + 1 + following_events[0]] == 6
    source_overlay = _core_preview_overlay_from_commands(commands)
    assert len([entry for entry in source_overlay["sequence"] if entry["role"] == "resin_wipe"]) == 2
