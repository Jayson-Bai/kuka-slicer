"""Integrated UI dispatch for the fixed solid double-sine experiment."""

from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest

from kuka_slicer.conformal_lattice.contracts import double_sine_source_sha256
from kuka_slicer.conformal_lattice.solid_experiment import SOLID_EXPERIMENT_FORMAT
from kuka_slicer.ui_server import _SlicerUiHandler, _conformal_spec_ui_summary


def _solid_spec_bytes() -> bytes:
    source = {
        "provider": "double_sine",
        "source_file": "generated://double-sine-rectangular-part",
        "domain": "outer_boundary_only",
        "double_sine": {
            "type": "double_sine_product",
            "amplitude_mm": 0.2,
            "wavelength_x_mm": 12.0,
            "wavelength_y_mm": 10.0,
            "phase_x_rad": 0.0,
            "phase_y_rad": 0.0,
            "z_reference_mm": 0.0,
            "curvature_x_enabled": True,
            "curvature_y_enabled": True,
            "xy_bounds_mm": [0.0, 0.0, 16.0, 12.0],
            "samples": [8, 8],
        },
    }
    source["sha256"] = double_sine_source_sha256(source)
    return json.dumps({
        "format": SOLID_EXPERIMENT_FORMAT,
        "units": "mm",
        "source_surface": source,
        "part": {"boundary": "rectangle", "length_mm": 16.0, "width_mm": 12.0},
        "manufacturing": {"nominal_bead_width_mm": 2.0},
        "toolpath": {"mode": "solid_zigzag_experiment_v1", "resin_layer_count": 10},
    }).encode("utf-8")


def _request_data(payload: bytes):
    return ({}, {"conformal_spec": ("solid-experiment.json", payload)})


def test_inspect_and_queue_solid_experiment_using_existing_ui_endpoints():
    payload = _solid_spec_bytes()
    summary = _conformal_spec_ui_summary(payload, "solid-experiment.json")
    assert summary["format"] == SOLID_EXPERIMENT_FORMAT
    assert summary["design_label"] == "双正弦实体实验"
    assert summary["part"] == {
        "length_mm": 16.0, "width_mm": 12.0, "resin_layer_count": 10,
    }
    assert summary["fiber_reinforcement"]["total_fiber_path_count"] == 2
    assert "lattice" not in summary
    assert "final_height_mm" not in summary["part"]

    handler = object.__new__(_SlicerUiHandler)
    handler.path = "/inspect-conformal-spec"
    handler._read_slice_request = lambda _query: _request_data(payload)
    responses = []
    handler._send_json = lambda data, status=HTTPStatus.OK: responses.append((data, status))
    handler.do_POST()
    assert responses == [({"ok": True, "summary": summary}, HTTPStatus.OK)]

    handler.path = "/conformal-slice"
    dispatched = []

    def enqueue(query, request_data, *, is_solid):
        dispatched.append((query, request_data, is_solid))
        return "queued-experiment"

    handler._start_conformal_slice_job = enqueue
    handler.do_POST()
    assert dispatched == [("", _request_data(payload), True)]
    assert responses[-1][0] == {
        "ok": True,
        "job_id": "queued-experiment",
        "state": "queued",
        "progress": 0,
        "message": "已接收双正弦实体实验任务，等待处理",
    }


def test_inspect_rejects_invalid_solid_experiment_as_user_error():
    spec = json.loads(_solid_spec_bytes())
    spec["source_surface"]["sha256"] = "0" * 64
    handler = object.__new__(_SlicerUiHandler)
    handler.path = "/inspect-conformal-spec"
    handler._read_slice_request = lambda _query: _request_data(json.dumps(spec).encode("utf-8"))
    responses = []
    handler._send_json = lambda data, status=HTTPStatus.OK: responses.append((data, status))
    handler.do_POST()
    assert responses[0][1] == HTTPStatus.BAD_REQUEST
    assert responses[0][0]["ok"] is False
    assert "sha256" in responses[0][0]["error"]


def test_solid_experiment_ui_exports_core_and_ignores_honeycomb_options(tmp_path: Path):
    payload = _solid_spec_bytes()
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    progress = []
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "core_fiber_layer_height": ["0.1"],
                "core_primeline_enabled": ["false"],
                "core_part_position_x": ["60"],
                "core_part_position_y": ["85"],
                "conformal_fiber_enabled": ["false"],
                "conformal_debug_export": ["true"],
                # Brim off: the invalid width is never parsed, mirroring how
                # the honeycomb Brim switch is ignored for this experiment.
                "prusa_brim_enabled": ["false"],
                "prusa_brim_width": ["not-a-number"],
            },
            {"conformal_spec": ("solid-experiment.json", payload)},
        ),
        progress_callback=lambda value, _message: progress.append(value),
    )

    assert result["design_kind"] == "solid_double_sine_experiment"
    assert result["effective_infill_pattern"] == "双正弦实体实验连续路径"
    assert result["layers"] == 11
    assert result["paths"] == 24  # 11 perimeters + 11 resin zigzags + 2 fiber strokes
    assert result["fiber_reinforcement"] == {
        "enabled": True, "mode": "double_final_fiber_path_v1", "total_fiber_path_count": 2,
    }
    assert result["infill_pattern_execution"] == {
        "applied": True, "mode": "solid_zigzag_experiment_v1",
    }
    assert "height_plan" not in result
    assert "nominal_final_height_mm" not in result
    # Brim control is honored but disabled here, so no brim paths were added.
    assert result["brim"]["enabled"] is False
    assert result["brim"]["path_count"] == 0
    assert "debug_download_url" not in result
    assert result["filename"].endswith("-双正弦实体实验-树脂纤维.npz")
    assert progress[-1] == 97
    assert result["preview"]["preview_source"] == "final_core_npz"
    assert result["preview"]["part_origin"] == pytest.approx([60.0, 85.0])
    assert sum(len(layer["fiber_paths"]) for layer in result["preview"]["layers"]) == 2
    assert len(result["preview"]["layers"][-1]["fiber_paths"]) == 1
    assert len(result["preview"]["layers"][-2]["fiber_paths"]) == 1

    job_dir = tmp_path / result["download_url"].split("/")[-2]
    assert (job_dir / unquote(result["download_url"].split("/")[-1])).is_file()
    assert not (job_dir / "external_layer_paths_v1.npz").exists()
    assert not (job_dir / "conformal_lattice_debug.zip").exists()
    with np.load(job_dir / "solid_double_sine_experiment_core.npz", allow_pickle=False) as core:
        manifest = json.loads(str(core["print_job_manifest"].item()))
        assert manifest["job_kind"] == "solid_double_sine"
        assert manifest["pose_mode"] == "surface_normal_xyzabc"
        assert manifest["source_surface_sha256"] == json.loads(payload)["source_surface"]["sha256"]
        assert set(np.unique(core["layer_index"])) == set(range(11))
        depositing = (core["event_flag"] == 0) & np.isin(core["move_type"], [1, 3])
        fiber = depositing & (core["tool_id"] == 1)
        assert set(np.unique(core["layer_index"][fiber])) == {9, 10}
        # Core adds its own stationary fiber priming PRINT. The two authored
        # strokes are the only fiber depositions that travel across XY.
        fiber_strokes = [
            int(path_id)
            for path_id in np.unique(core["path_id"][fiber])
            if np.ptp(core["x"][fiber & (core["path_id"] == path_id)]) > 1.0
        ]
        assert len(fiber_strokes) == 2
        for path_id in fiber_strokes:
            stroke = fiber & (core["path_id"] == path_id)
            assert np.any(np.abs(core["b"][stroke]) > 1e-3)
        for layer_index in range(11):
            assert np.any(depositing & (core["tool_id"] == 2) & (core["layer_index"] == layer_index))


def test_solid_experiment_ui_applies_honeycomb_brim_when_enabled(tmp_path: Path):
    payload = _solid_spec_bytes()
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "core_fiber_layer_height": ["0.1"],
                "core_primeline_enabled": ["false"],
                "core_part_position_x": ["60"],
                "core_part_position_y": ["85"],
                "prusa_brim_enabled": ["true"],
                "prusa_brim_width": ["4.0"],
                "prusa_brim_type": ["outer_only"],
                "prusa_brim_separation": ["0.0"],
                "prusa_brim_one_stroke": ["false"],
            },
            {"conformal_spec": ("solid-experiment.json", payload)},
        ),
    )

    assert result["brim"]["enabled"] is True
    assert result["brim"]["path_count"] >= 2  # 4 mm / 2 mm lane -> 2 offset rings
    assert result["brim"]["source_layer"] == 0
    # Brim adds extra resin paths on layer 0 beyond the 24 base paths.
    assert result["paths"] == 24 + result["brim"]["path_count"]
    with np.load(tmp_path / result["download_url"].split("/")[-2] / "solid_double_sine_experiment_core.npz", allow_pickle=False) as core:
        depositing = (core["event_flag"] == 0) & np.isin(core["move_type"], [1, 3])
        layer0 = depositing & (core["layer_index"] == 0) & (core["tool_id"] == 2)
        # The brim extends the footprint past the 16 mm x 12 mm part.
        assert core["x"][layer0].min() < 60.0 or core["x"][layer0].max() > 76.0
