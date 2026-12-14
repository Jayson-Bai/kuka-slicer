"""Coasting changes final resin E only, across UI, Core, preview and NPZ."""

from copy import deepcopy
from dataclasses import replace
import importlib

import numpy as np
import pytest

from kuka_slicer.ui_server import (
    _ensure_offline_planner_import_paths, _index_html, _parse_core_process_params,
    _preview_payload_from_final_core_npz,
)
from kuka_slicer.slicer import SliceConfig

_ensure_offline_planner_import_paths()
from external_npz_preprocessor import param_config
from external_npz_preprocessor.converter import source_job_to_parsed_commands
from external_npz_preprocessor.export_runner import convert_source_job
from external_npz_preprocessor.process_params import ProcessParams
from external_npz_preprocessor.source_npz import SourceJob, LayerPaths, MaterialPath
from path_processing_core.npz_contract import validate_system_npz_contract
from path_processing_core.npz_exporter import export_npz, CsvRow
from path_processing_core.parallel_npz_exporter import export_npz_parallel_by_layer
from path_processing_core.resin_coasting import ResinCoasting
from path_processing_core.types import Position, MoveCommand, ExtrudeWait


def _params(distance=0):
    process = importlib.import_module("external_npz_preprocessor.process_params")
    return _parse_core_process_params({
        "core_resin_prime_length": ["2"], "core_resin_prime_speed": ["10"],
        "core_resin_retract_length": ["1"], "core_resin_retract_speed": ["5"],
        "core_resin_layer_start_prime": ["3"], "core_resin_layer_end_retract": ["1.5"],
        "core_resin_coast_distance": [str(distance)],
        "core_primeline_length": ["5"], "core_prime_settle": ["0.004"],
        "core_tool_safe_lift": ["1"], "core_cut_lift": ["1"], "core_cut_wait": ["0.004"],
    }, process, defaults=ProcessParams())


def _job(curved=False):
    def path(material, order, layer):
        points = np.array([[0, order * 3, layer + .5, 0, 0, 0],
                           [2, order * 3 + (1 if curved else 0), layer + .5, 0, 0, 0],
                           [4, order * 3, layer + (.8 if curved else .5), 0, 0, 0]], float)
        return MaterialPath(material, order, points, np.array([0., .2, 2.]) if material == "R" else None)
    return SourceJob(meta={}, layers=[LayerPaths(
        index=i, resin_paths=[path("R", j, i) for j in range(3)],
        fiber_paths=[path("F", 0, i)],
    ) for i in range(2)])


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _row(x, y, z, e, seq):
    return CsvRow(seq, x, y, z, 0, 0, 0, e, 2, "PRINT", "1", 0, "", "", None)


def test_coasting_uses_3d_length_and_piecewise_e_without_mutating_other_fields():
    rows = [_row(0, 0, 0, 2, 0), _row(3, 0, 0, 3, 1),
            _row(3, 0, 4, 7, 2), _row(3, 2, 4, 9, 3)]
    before = deepcopy(rows)
    coast = ResinCoasting(3)
    output = [ready for row in rows for ready in coast.push(row)] + list(coast.finish())
    assert output == rows
    assert [row.e for row in output] == pytest.approx([2, 3, 6, 6])
    assert coast.removed_e == pytest.approx(3)
    for old, new in zip(before, output):
        assert replace(new, e=old.e) == old


@pytest.mark.parametrize("length", [0, 1, 2])
def test_short_or_stationary_strokes_keep_their_e(length):
    rows = [_row(0, 0, 0, 2, 0), _row(length, 0, 0, 3, 1)]
    coast = ResinCoasting(1)
    output = [ready for row in rows for ready in coast.push(row)] + list(coast.finish())
    assert [row.e for row in output] == [2, 3]
    assert coast.removed_e == 0


def test_ui_submission_persistence_and_legacy_disabled_default(tmp_path):
    html = _index_html()
    section = html.split("<h4>Core 导出控制</h4>", 1)[1].split("</section>", 1)[0]
    assert 'id="coreResinCoastDistance"' in section
    assert 'aria-describedby="coreResinCoastHelp"' in section
    assert html.count("'coreResinCoastDistance',") == 3
    assert "['coreResinCoastDistance', 'core_resin_coast_distance', 'resin', 'coast_distance_mm']" in html
    params = _params(1.25)
    target = tmp_path / "settings.json"
    param_config.save_print_params(params, target)
    assert param_config.load_print_params(target) == params
    target.write_text('{"params":{"resin":{"layer_height_mm":0.5}}}')
    assert param_config.load_print_params(target).resin.coast_distance_mm == 0


@pytest.mark.parametrize("value", [-1, "nan", "inf", "invalid"])
def test_invalid_distance_rejected(value):
    with pytest.raises(ValueError):
        _params(value)


@pytest.mark.parametrize("curved", [False, True])
def test_final_npz_all_resin_strokes_keep_motion_timing_schema_and_wait_lengths(tmp_path, curved):
    job, baseline_params, coast_params = _job(curved), _params(0), _params(1)
    original = tmp_path / "original.npz"
    output = tmp_path / "coast.npz"
    convert_source_job(job, source_path="source.npz", output_path=original, params=baseline_params)
    convert_source_job(job, source_path="source.npz", output_path=output, params=coast_params)
    before, after = _read(original), _read(output)
    assert before.keys() == after.keys()
    for key in before:
        assert before[key].dtype == after[key].dtype
        if key != "e":
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)
    validate_system_npz_contract(output)
    fiber = after["tool_id"] == 1
    np.testing.assert_array_equal(before["e"][fiber], after["e"][fiber])
    commands = source_job_to_parsed_commands(job, coast_params)
    first_lines = {}
    for command in commands:
        if isinstance(command, MoveCommand) and command.type == "PRINT" and command.subtype != "FIBER_PRINT":
            first_lines.setdefault(command.source_path_id, []).append(command.line)
        if isinstance(command, ExtrudeWait) and command.delta_e != 0:
            if command.raw not in ("external_npz_prime", "external_npz_retract"):
                continue
            rows = np.flatnonzero((after["src_line"] == str(command.line).encode()) & (after["event_flag"] == 0))
            assert after["e"][rows[-1]] - after["e"][rows[0] - 1] == pytest.approx(command.delta_e, abs=2e-5)
    assert len(first_lines) == 7  # six entity strokes and the resin primeline
    for lines in first_lines.values():
        label = str(lines[0]) if len(lines) == 1 else f"{lines[0]}-{lines[-1]}"
        rows = np.flatnonzero((after["src_line"] == label.encode()) & (after["event_flag"] == 0))
        xyz = np.column_stack([after[key][rows] for key in ("x", "y", "z")])
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        stop_e = np.interp(distance[-1] - 1, distance, before["e"][rows])
        np.testing.assert_allclose(after["e"][rows], np.minimum(before["e"][rows], stop_e), atol=2e-5)
        assert np.count_nonzero(np.diff(after["e"][rows]) == 0) > 2
    preview = _preview_payload_from_final_core_npz(output, SliceConfig())
    resin_entries = [entry for layer in preview["layers"] for entry in layer["motion_paths"]
                     if entry["role"] == "final_resin"]
    assert resin_entries
    assert any(np.any(np.diff(entry["extrusion"]) == 0) for entry in resin_entries)


def test_e_rebase_survives_following_travel_wait_and_next_path_without_reset(tmp_path):
    pos = lambda x: Position(x, 0, .5, 0, 0, 0)
    commands = [
        MoveCommand("TRAVEL", "G0", pos(0), pos(0), 0, 0, 600, 1),
        MoveCommand("PRINT", "G1", pos(0), pos(10), 4, 4, 600, 2, source_path_id="a"),
        MoveCommand("TRAVEL", "G0", pos(10), pos(12), 4, 0, 600, 3),
        ExtrudeWait("EXTRUDE_WAIT", .2, -1, 300, 4),
        MoveCommand("TRAVEL", "G0", pos(12), pos(14), 3, 0, 600, 5),
        MoveCommand("PRINT", "G1", pos(14), pos(24), 7, 4, 600, 6, source_path_id="b"),
    ]
    target = tmp_path / "rebase.npz"
    export_npz(commands, str(target), enable_extrude_wait=True, enable_travel_extrude_overlap=False,
               resin_coast_distance_mm=1)
    arrays = _read(target)
    expected = {2: 3.6, 3: 3.6, 4: 2.6, 5: 2.6, 6: 6.2}
    for line, e in expected.items():
        rows = np.flatnonzero(arrays["src_line"] == str(line).encode())
        assert arrays["e"][rows[-1]] == pytest.approx(e, abs=1e-5)


def test_layer_parallel_coasting_matches_serial_and_chunk_boundaries(tmp_path):
    commands = source_job_to_parsed_commands(_job(True), _params(1))
    kwargs = dict(dt=.004, enable_extrude_wait=True, enable_travel_extrude_overlap=False,
                  preserve_source_e_profile=True, resin_coast_distance_mm=1,
                  cut_lift_mm=1, cut_wait_s=.004, external_npz_cut_absolute_e=True)
    serial, parallel = tmp_path / "serial.npz", tmp_path / "parallel.npz"
    export_npz(deepcopy(commands), str(serial), **kwargs)
    export_npz_parallel_by_layer(deepcopy(commands), str(parallel), max_workers=2, **kwargs)
    left, right = _read(serial), _read(parallel)
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test_one_stroke_coasts_only_once_across_multiple_fallback_curves(tmp_path, monkeypatch):
    from path_processing_core.bspline_approximation import GlobalSplinePlanner
    monkeypatch.setattr(GlobalSplinePlanner, "fit_global_curve", lambda *args, **kwargs: None)
    positions = [Position(i * 2, i % 2, .5, 0, 0, 0) for i in range(5)]
    commands = [MoveCommand("PRINT", "G1", a, b, i, 1, 600, i,
                            subtype="solid infill")
                for i, (a, b) in enumerate(zip(positions, positions[1:]), 1)]
    baseline, coast = tmp_path / "base.npz", tmp_path / "coast.npz"
    export_npz(deepcopy(commands), str(baseline))
    export_npz(deepcopy(commands), str(coast), resin_coast_distance_mm=1)
    before, after = _read(baseline), _read(coast)
    xyz = np.column_stack([after[k] for k in ("x", "y", "z")])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    cap = np.interp(s[-1] - 1, s, before["e"])
    np.testing.assert_allclose(after["e"], np.minimum(before["e"], cap), atol=2e-5)
    np.testing.assert_array_equal(after["e"][s < s[-1] - 1.1], before["e"][s < s[-1] - 1.1])


def test_coasting_is_identical_when_npz_chunks_split_inside_strokes(tmp_path):
    from kuka_slicer.ui_server import _final_core_npz_parts
    from path_processing_core.npz_contract import SYSTEM_NPZ_ROW_FIELDS
    commands = source_job_to_parsed_commands(_job(True), _params(1))
    kwargs = dict(enable_extrude_wait=True, preserve_source_e_profile=True,
                  resin_coast_distance_mm=1, cut_lift_mm=1, cut_wait_s=.004,
                  external_npz_cut_absolute_e=True)
    whole, split, baseline_split = tmp_path / "whole.npz", tmp_path / "split.npz", tmp_path / "baseline_split.npz"
    export_npz(deepcopy(commands), str(whole), **kwargs)
    export_npz(deepcopy(commands), str(split), chunk_size=511, **kwargs)
    export_npz(deepcopy(commands), str(baseline_split), chunk_size=511,
               **dict(kwargs, resin_coast_distance_mm=0))
    expected = _read(whole)
    parts = [_read(p) for p in _final_core_npz_parts(split)]
    baseline = [_read(p) for p in _final_core_npz_parts(baseline_split)]
    assert len(parts) > 2
    for key in (*SYSTEM_NPZ_ROW_FIELDS, "core_injection_role", "core_injection_block_id"):
        actual = np.concatenate([p[key] for p in parts])
        # Existing writer end markers depend on process rows sharing a chunk.
        # Coasting must preserve that behavior exactly, as well as all other
        # metadata, against the disabled feature with the same chunk size.
        if key != "e":
            np.testing.assert_array_equal(actual, np.concatenate([p[key] for p in baseline]), err_msg=key)
        if key != "path_end_flag":
            np.testing.assert_array_equal(actual, expected[key], err_msg=key)
