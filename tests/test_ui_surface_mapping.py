"""Integrated main-UI tests for STL + graded_surface_v1 and curved-NPZ Core export."""

from __future__ import annotations

import hashlib
from http import HTTPStatus
import json
from pathlib import Path
import struct
from urllib.parse import unquote

import numpy as np
import pytest

from kuka_slicer.surface_peak_collision import check_peak_surface_collision
from kuka_slicer.ui_server import (
    _SlicerUiHandler,
    _conformal_spec_ui_summary,
    _index_html,
)


def _binary_box_stl(width_mm: float, height_mm: float, thickness_mm: float) -> bytes:
    """Build a watertight binary STL box occupying [0, W] x [0, H] x [0, T]."""

    x0, y0, z0 = 0.0, 0.0, 0.0
    x1, y1, z1 = float(width_mm), float(height_mm), float(thickness_mm)
    v = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    tris = [
        # Bottom (-Z)
        (0, 2, 1),
        (0, 3, 2),
        # Top (+Z)
        (4, 5, 6),
        (4, 6, 7),
        # Front (-Y)
        (0, 1, 5),
        (0, 5, 4),
        # Back (+Y)
        (2, 3, 7),
        (2, 7, 6),
        # Left (-X)
        (0, 4, 7),
        (0, 7, 3),
        # Right (+X)
        (1, 2, 6),
        (1, 6, 5),
    ]
    chunks = [b"box_stl_fixture".ljust(80, b"\x00"), struct.pack("<I", len(tris))]
    for i0, i1, i2 in tris:
        p0, p1, p2 = (np.asarray(v[i], dtype=np.float64) for i in (i0, i1, i2))
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        normal = normal / norm if norm > 0 else np.zeros(3)
        chunks.append(
            struct.pack(
                "<12fH",
                *(float(c) for c in normal),
                *(float(c) for c in p0),
                *(float(c) for c in p1),
                *(float(c) for c in p2),
                0,
            )
        )
    return b"".join(chunks)


def _graded_surface_json_bytes(
    stl_bytes: bytes,
    *,
    width_mm: float,
    height_mm: float,
    amplitude_mm: float = 0.6,
    wavelength_x_mm: float = 20.0,
    wavelength_y_mm: float = 20.0,
    file_name: str = "box.stl",
) -> bytes:
    payload = {
        "format": "graded_surface_v1",
        "units": "mm",
        "coordinate_system": {"plane": "XY", "origin": "stl_xy_min"},
        "domain": {
            "kind": "stl_xy_projection",
            "source": {
                "file_name": file_name,
                "sha256": hashlib.sha256(stl_bytes).hexdigest(),
                "triangle_count": 12,
                "xy_bounds_mm": [0.0, 0.0, float(width_mm), float(height_mm)],
            },
        },
        "surface": {
            "type": "double_sine_product",
            "amplitude_mm": float(amplitude_mm),
            "wavelength_x_mm": float(wavelength_x_mm),
            "wavelength_y_mm": float(wavelength_y_mm),
            "phase_x_rad": 0.0,
            "phase_y_rad": 0.0,
            "z_reference_mm": 0.0,
            "curvature_x_enabled": True,
            "curvature_y_enabled": True,
        },
        "layer_progression": {
            "mode": "symmetric_flat_curved_flat",
            "basis": "logical_layer_index",
            "surface_start_layer": 0,
        },
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_main_ui_html_exposes_stl_surface_mapping_and_curved_npz_core_export():
    html = _index_html()

    assert 'id="surfaceJsonFile" name="surfaceJsonFile" type="file" accept=".json,application/json"' in html
    assert 'id="surfaceStartLayer" name="surfaceStartLayer" type="number"' in html
    assert 'id="surfaceNpzExportCoreButton"' not in html
    assert "fetch('/export-surface-npz-core'" in html
    assert "formData.append('surface_json', surfaceFile, surfaceFile.name)" in html


def test_inspect_conformal_spec_guides_graded_surface_json_to_stl_slicer():
    stl_bytes = _binary_box_stl(24.0, 16.0, 2.5)
    surface_bytes = _graded_surface_json_bytes(stl_bytes, width_mm=24.0, height_mm=16.0)

    with pytest.raises(ValueError, match="graded_surface_v1"):
        _conformal_spec_ui_summary(surface_bytes, "graded_surface_v1.json")

    handler = object.__new__(_SlicerUiHandler)
    handler.path = "/inspect-conformal-spec"
    handler._read_slice_request = lambda _query: (
        {},
        {"conformal_spec": ("graded_surface_v1.json", surface_bytes)},
    )
    responses = []
    handler._send_json = lambda data, status=HTTPStatus.OK: responses.append((data, status))
    handler.do_POST()
    assert responses[0][1] == HTTPStatus.BAD_REQUEST
    assert responses[0][0]["ok"] is False
    assert "graded_surface_v1" in responses[0][0]["error"]
    assert "共形曲面 JSON" in responses[0][0]["error"]


def test_slice_with_graded_surface_json_exports_conformal_core_and_supports_collision_check(
    tmp_path: Path,
):
    stl_bytes = _binary_box_stl(24.0, 16.0, 2.5)
    surface_bytes = _graded_surface_json_bytes(
        stl_bytes,
        width_mm=24.0,
        height_mm=16.0,
        amplitude_mm=0.45,
        wavelength_x_mm=24.0,
        wavelength_y_mm=16.0,
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path

    base_params = {
        "filename": ["box.stl"],
        "slicing_kernel": ["prusa"],
        "layer_height": ["0.5"],
        "first_layer_height": ["0.5"],
        "line_width": ["2.0"],
        "build_axis": ["z"],
        "prusa_perimeter_count": ["1"],
        "prusa_infill_density": ["50"],
        "prusa_infill_pattern": ["zigzag_horizontal"],
        "core_resin_layer_height": ["0.5"],
        "core_default_a": ["71"],
        "core_default_b": ["72"],
        "core_default_c": ["73"],
        "core_part_position_x": ["120"],
        "core_part_position_y": ["90"],
        "core_center_part_on_build_plate": ["false"],
        "core_primeline_enabled": ["true"],
        "core_primeline_position_x": ["0"],
        "core_primeline_position_y": ["5"],
        "core_primeline_length": ["40"],
        "surface_start_layer": ["0"],
    }
    files = {
        "stl_file": ("box.stl", stl_bytes),
        "surface_json": ("box_surface.json", surface_bytes),
    }

    progress: list[int] = []
    result = handler._handle_slice(
        "",
        request_data=(base_params, files),
        progress_callback=lambda value, _msg: progress.append(value),
    )

    assert result["surface_json"] == "box_surface.json"
    assert result["collision_check_available"] is True
    assert result["surface_mapping"]["format"] == "surface_mapping_v1"
    assert result["surface_mapping"]["surface_start_layer"] == 0
    assert result["surface_mapping"]["peak_layers"] == [2]
    assert result["preview"]["preview_source"] == "final_core_npz"
    assert result["preview"]["geometry_mode"] == "surface_3d"
    assert result["preview"]["tool_orientation"]["available"] is True
    assert result["preview"]["part_origin"] == pytest.approx([120.0, 90.0], abs=0.5)
    assert "曲面" in result["filename"]
    assert progress and progress[-1] == 97

    job_dir = tmp_path / result["download_url"].split("/")[-2]
    download_file = job_dir / unquote(result["download_url"].split("/")[-1])
    assert download_file.is_file()
    curved_npz_path = job_dir / "mapped_surface" / unquote(
        result["mapped_surface_npz_download_url"].split("/")[-1]
    )
    assert curved_npz_path.is_file()
    assert type(handler).surface_preview_selected_path == curved_npz_path

    with np.load(download_file, allow_pickle=False) as core:
        for required_key in ("x", "y", "z", "a", "b", "c", "e", "tool_id", "move_type", "event_flag", "path_id", "layer_index"):
            assert required_key in core.files
        injection_manifest = json.loads(str(core["core_injection_manifest"].item()))
        assert injection_manifest["format"] == "core_npz_local_injection_v2"
        assert injection_manifest["injection_state"] == "base"
        assert injection_manifest["offset_application"] == "per_sample_pose_rotated"
        assert float(np.min(core["z"])) >= 0.0
        positive_path_ids = core["path_id"][core["path_id"] > 0]
        primeline_id = int(np.min(positive_path_ids))
        primeline = core["path_id"] == primeline_id
        np.testing.assert_array_equal(core["a"][primeline], 0.0)
        np.testing.assert_array_equal(core["b"][primeline], 0.0)
        np.testing.assert_array_equal(core["c"][primeline], 0.0)
        curved_rows = (core["path_id"] > primeline_id) & (core["event_flag"] == 0)
        abc = np.column_stack((core["a"][curved_rows], core["b"][curved_rows], core["c"][curved_rows]))
        assert float(np.max(np.abs(abc))) > 1e-2
        assert not np.any(np.all(np.isclose(abc, (71.0, 72.0, 73.0)), axis=1))

    # Run a second job with the same STL into the same server_output_dir and
    # confirm peak collision check still resolves the unique STL/JSON pair.
    no_primeline_params = {**base_params, "core_primeline_enabled": ["false"]}
    second = handler._handle_slice("", request_data=(no_primeline_params, files))
    second_job_dir = tmp_path / second["download_url"].split("/")[-2]
    second_curved_npz = second_job_dir / "mapped_surface" / unquote(
        second["mapped_surface_npz_download_url"].split("/")[-1]
    )
    collision_report = check_peak_surface_collision(second_curved_npz)
    assert collision_report["ok"] is True
    assert collision_report["peak_layers"] == [2]

    # Workflow 2: export the saved curved.npz directly to Core via the new route
    # both by selected server path and by uploaded source_npz payload.
    exported_from_path = handler._handle_surface_npz_core_export(
        "",
        request_data=(
            {
                "core_part_position_x": ["110"],
                "core_part_position_y": ["80"],
                "core_center_part_on_build_plate": ["false"],
                "core_primeline_enabled": ["false"],
            },
            {},
        ),
        selected_path=curved_npz_path,
    )
    assert exported_from_path["preview"]["geometry_mode"] == "surface_3d"
    assert exported_from_path["preview"]["tool_orientation"]["available"] is True
    exported_path_file = (
        tmp_path
        / exported_from_path["download_url"].split("/")[-2]
        / unquote(exported_from_path["download_url"].split("/")[-1])
    )
    with np.load(exported_path_file, allow_pickle=False) as core2:
        assert "core_injection_manifest" in core2.files
        depositing = (core2["event_flag"] == 0) & np.isin(core2["move_type"], [1, 3])
        assert float(np.max(np.abs(np.column_stack((core2["b"][depositing], core2["c"][depositing]))))) > 1e-2

    exported_from_upload = handler._handle_surface_npz_core_export(
        "",
        request_data=(
            {
                "core_primeline_enabled": ["true"],
                "core_part_position_x": ["125"],
                "core_part_position_y": ["95"],
                "core_center_part_on_build_plate": ["false"],
            },
            {"source_npz": ("uploaded_curved.npz", curved_npz_path.read_bytes())},
        ),
    )
    assert exported_from_upload["source_npz_filename"] == "uploaded_curved.npz"
    assert exported_from_upload["preview"]["geometry_mode"] == "surface_3d"


def test_slice_rejects_mismatched_surface_json_and_non_flat_legacy_curve(tmp_path: Path):
    stl_bytes = _binary_box_stl(24.0, 16.0, 2.5)
    other_stl = _binary_box_stl(20.0, 16.0, 2.5)
    wrong_surface = _graded_surface_json_bytes(other_stl, width_mm=20.0, height_mm=16.0)
    right_surface = _graded_surface_json_bytes(stl_bytes, width_mm=24.0, height_mm=16.0)

    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path

    with pytest.raises(ValueError, match="校验和"):
        handler._handle_slice(
            "",
            request_data=(
                {"slicing_kernel": ["prusa"], "filename": ["box.stl"]},
                {"stl_file": ("box.stl", stl_bytes), "surface_json": ("wrong.json", wrong_surface)},
            ),
        )

    with pytest.raises(ValueError, match="平面层"):
        handler._handle_slice(
            "",
            request_data=(
                {
                    "slicing_kernel": ["legacy"],
                    "filename": ["box.stl"],
                    "curve_mode": ["sinusoidal"],
                    "curve_amplitude": ["1.0"],
                    "curve_period": ["20.0"],
                },
                {"stl_file": ("box.stl", stl_bytes), "surface_json": ("right.json", right_surface)},
            ),
        )


def test_export_surface_npz_core_endpoint_validates_and_queues(tmp_path: Path):
    handler = object.__new__(_SlicerUiHandler)
    handler.path = "/export-surface-npz-core"
    type(handler).surface_preview_selected_path = None
    handler._read_slice_request = lambda _query: ({}, {})
    responses = []
    handler._send_json = lambda data, status=HTTPStatus.OK: responses.append((data, status))

    handler.do_POST()
    assert responses[-1][1] == HTTPStatus.BAD_REQUEST
    assert responses[-1][0]["ok"] is False

    dummy_npz = tmp_path / "curved.npz"
    dummy_npz.write_bytes(b"placeholder")
    type(handler).surface_preview_selected_path = dummy_npz
    dispatched = []
    handler._start_surface_npz_core_job = (
        lambda query, request_data, *, selected_path: (
            dispatched.append((query, request_data, selected_path)) or "surface-core-job"
        )
    )
    handler.do_POST()
    assert dispatched == [("", ({}, {}), dummy_npz)]
    assert responses[-1] == (
        {
            "ok": True,
            "job_id": "surface-core-job",
            "state": "queued",
            "progress": 0,
            "message": "已接收映射曲面 NPZ 导出 Core 任务，等待处理",
        },
        HTTPStatus.OK,
    )
    type(handler).surface_preview_selected_path = None


def test_experiment3_curved_prusa_e2e_preserves_local_thickness_e_overlap_and_scale(
    tmp_path: Path,
):
    """End-to-end check for Experiment 3 single-sine pure resin Prusa pipeline."""

    stl_bytes = _binary_box_stl(30.0, 130.0, 5.5)
    surface_payload = {
        "format": "graded_surface_v1",
        "units": "mm",
        "coordinate_system": {"plane": "XY", "build_axis": "Z", "origin": "stl_xy_min"},
        "domain": {
            "kind": "stl_xy_projection",
            "source": {
                "file_name": "exp3_beam.stl",
                "sha256": hashlib.sha256(stl_bytes).hexdigest(),
                "triangle_count": 12,
                "xy_bounds_mm": [0.0, 0.0, 30.0, 130.0],
            },
        },
        "surface": {
            "type": "double_sine_product",
            "curvature_x_enabled": False,
            "curvature_y_enabled": True,
            "amplitude_mm": 1.2,
            "wavelength_x_mm": 60.0,
            "wavelength_y_mm": 86.666667,
            "phase_x_rad": 0.0,
            "phase_y_rad": float(np.pi),
            "z_reference_mm": 0.0,
        },
        "layer_progression": {
            "mode": "symmetric_flat_curved_flat",
            "basis": "logical_layer_index",
            "surface_start_layer": 0,
        },
    }
    surface_bytes = json.dumps(surface_payload).encode("utf-8")
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    base_params = {
        "filename": ["exp3_beam.stl"],
        "slicing_kernel": ["prusa"],
        "layer_height": ["0.5"],
        "first_layer_height": ["0.5"],
        "line_width": ["2.0"],
        "build_axis": ["z"],
        "prusa_perimeter_count": ["1"],
        "prusa_print_perimeters": ["true"],
        "prusa_infill_pattern": ["zigzag_vertical"],
        "prusa_infill_density": ["100"],
        "prusa_contour_infill_overlap": ["10"],
        "prusa_perimeter_generator": ["classic"],
        "prusa_gap_fill_enabled": ["false"],
        "prusa_stl_brim_enabled": ["false"],
        "prusa_match_first_layer_fill": ["false"],
        "prusa_infill_zigzag_one_stroke": ["true"],
        "core_primeline_enabled": ["false"],
        "core_resin_extrusion_scale": ["1.0"],
        "core_resin_coast_distance": ["0.0"],
        "core_resin_layer_last_coast_distance": ["0.0"],
        "core_resin_prime_length": ["0.0"],
        "core_resin_retract_length": ["0.0"],
        "core_resin_layer_start_prime": ["0.0"],
        "core_resin_layer_end_retract": ["0.0"],
        "surface_start_layer": ["0"],
    }
    files = {
        "stl_file": ("exp3_beam.stl", stl_bytes),
        "surface_json": ("exp3_surface.json", surface_bytes),
    }

    res_10 = handler._handle_slice("", request_data=(base_params, files))
    assert res_10["surface_mapping"]["extrusion_compensation_format"] == "local_layer_thickness_v1"
    assert res_10["surface_mapping"]["clamped_extrusion_segment_count"] == 0
    assert res_10["surface_mapping"]["min_local_layer_height_mm"] == pytest.approx(0.145, abs=0.005)
    assert res_10["surface_mapping"]["max_local_layer_height_mm"] == pytest.approx(0.855, abs=0.005)

    core_10_path = (
        tmp_path
        / res_10["download_url"].split("/")[-2]
        / unquote(res_10["download_url"].split("/")[-1])
    )
    with np.load(core_10_path, allow_pickle=False) as core:
        x = core["x"].astype(float)
        y = core["y"].astype(float)
        z = core["z"].astype(float)
        e = core["e"].astype(float)
        li = core["layer_index"]
        mt = core["move_type"]
        pid = core["path_id"]

        def _layer_rates_and_gap(layer_idx: int) -> tuple[float, float, float, float]:
            lm = (li == layer_idx) & (mt == 3)
            pids = [int(p) for p in np.unique(pid[lm]) if np.ptp(y[lm & (pid == p)]) > 1.0]
            p_perim, p_inf = pids[-2], pids[-1]
            part_y0 = float(y[lm & (pid == p_perim)].min()) - 1.0
            mp = lm & (pid == p_perim) & (y > part_y0 + 20.0) & (y < part_y0 + 110.0)
            mi = lm & (pid == p_inf) & (y > part_y0 + 20.0) & (y < part_y0 + 110.0)
            c2c = float(x[mi].min() - x[mp].min())
            mf = lm & (pid == p_inf)
            ds = np.sqrt(np.diff(x[mf]) ** 2 + np.diff(y[mf]) ** 2 + np.diff(z[mf]) ** 2)
            de = np.diff(e[mf])
            assert np.all(de >= -1e-5)
            ym = 0.5 * (y[mf][:-1] + y[mf][1:]) - part_y0
            def _med(lo: float, hi: float) -> float:
                sel = (ym >= lo) & (ym <= hi) & (ds > 1e-4) & (de > 1e-6)
                return float(np.median(de[sel] / ds[sel]))
            return _med(19.0, 24.0), _med(41.0, 46.0), _med(62.0, 68.0), c2c

        # Layer 0 uses full ~2.0 mm width (not ~1.0 mm / 0.186 E/mm).
        r0_t, r0_m, r0_c, c2c_0 = _layer_rates_and_gap(0)
        assert r0_m > 0.38
        assert c2c_0 < 1.9
        # Layer 3 (ascending): crest (y~65) is 1.71x thick, trough (y~21.7) is 0.29x thick.
        r3_t, r3_m, r3_c, c2c_3 = _layer_rates_and_gap(3)
        assert r3_t == pytest.approx(0.3933 * 0.290, rel=0.05)
        assert r3_m == pytest.approx(0.3933, rel=0.03)
        assert r3_c == pytest.approx(0.3933 * 1.710, rel=0.05)
        assert c2c_3 == pytest.approx(1.708, abs=0.02)
        # Layer 8 (descending): symmetric inversion (trough 1.71x, crest 0.29x).
        r8_t, r8_m, r8_c, c2c_8 = _layer_rates_and_gap(8)
        assert r8_t == pytest.approx(0.3933 * 1.710, rel=0.05)
        assert r8_c == pytest.approx(0.3933 * 0.290, rel=0.05)
        assert c2c_8 == pytest.approx(1.708, abs=0.02)
        l3_max_10 = float(e[li == 3].max())

    # Extrusion scale must scale Prusa curved E profiles in the final Core NPZ.
    res_12 = handler._handle_slice(
        "",
        request_data=({**base_params, "core_resin_extrusion_scale": ["1.2"]}, files),
    )
    core_12_path = (
        tmp_path
        / res_12["download_url"].split("/")[-2]
        / unquote(res_12["download_url"].split("/")[-1])
    )
    with np.load(core_12_path, allow_pickle=False) as core12:
        assert float(core12["e"][core12["layer_index"] == 3].max()) == pytest.approx(
            l3_max_10 * 1.2, rel=1e-4
        )
