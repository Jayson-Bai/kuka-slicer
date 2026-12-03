"""Build-plate size, yellow preview boundary, and auto-centering contract."""

from __future__ import annotations

import importlib
import struct
from pathlib import Path

import numpy as np
import pytest

from kuka_slicer.ui_server import (
    _SlicerUiHandler,
    _ensure_offline_planner_import_paths,
    _index_html,
    _parse_core_process_params,
)


def _box_stl_bytes(width: float = 50.0, depth: float = 50.0, height: float = 1.0) -> bytes:
    x0, y0, z0 = 0.0, 0.0, 0.0
    x1, y1, z1 = float(width), float(depth), float(height)
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    tris = [
        ((0, 0, -1), v[0], v[2], v[1]), ((0, 0, -1), v[0], v[3], v[2]),
        ((0, 0, 1), v[4], v[5], v[6]), ((0, 0, 1), v[4], v[6], v[7]),
        ((0, -1, 0), v[0], v[1], v[5]), ((0, -1, 0), v[0], v[5], v[4]),
        ((0, 1, 0), v[3], v[7], v[6]), ((0, 1, 0), v[3], v[6], v[2]),
        ((-1, 0, 0), v[0], v[4], v[7]), ((-1, 0, 0), v[0], v[7], v[3]),
        ((1, 0, 0), v[1], v[2], v[6]), ((1, 0, 0), v[1], v[6], v[5]),
    ]
    buf = bytearray(80)
    buf += struct.pack("<I", len(tris))
    for n, a, b, c in tris:
        buf += struct.pack("<3f3f3f3fH", *n, *a, *b, *c, 0)
    return bytes(buf)


def test_process_params_build_plate_defaults_validation_and_persistence(tmp_path: Path):
    _ensure_offline_planner_import_paths()
    process_params_mod = importlib.import_module("external_npz_preprocessor.process_params")
    param_config_mod = importlib.import_module("external_npz_preprocessor.param_config")

    defaults = process_params_mod.ProcessParams()
    assert defaults.build_plate_x_mm == 250.0
    assert defaults.build_plate_y_mm == 250.0
    assert defaults.center_part_on_build_plate is True
    assert defaults.effective_part_center_xy == (125.0, 125.0)

    with pytest.raises(ValueError, match="build_plate_x_mm"):
        process_params_mod.ProcessParams(build_plate_x_mm=0.0)
    with pytest.raises(ValueError, match="build_plate_y_mm"):
        process_params_mod.ProcessParams(build_plate_y_mm=-10.0)

    custom = process_params_mod.ProcessParams(
        start_x_mm=40.0,
        start_y_mm=55.0,
        build_plate_x_mm=300.0,
        build_plate_y_mm=220.0,
        center_part_on_build_plate=False,
    )
    assert custom.effective_part_center_xy == (40.0, 55.0)

    saved_path = tmp_path / "print_params.json"
    param_config_mod.save_print_params(custom, saved_path)
    reloaded = param_config_mod.load_print_params(saved_path)
    assert reloaded.build_plate_x_mm == 300.0
    assert reloaded.build_plate_y_mm == 220.0
    assert reloaded.center_part_on_build_plate is False
    assert reloaded.start_x_mm == 40.0
    assert reloaded.start_y_mm == 55.0


def test_core_parse_centers_part_on_build_plate_without_touching_primeline():
    _ensure_offline_planner_import_paths()
    process_params_mod = importlib.import_module("external_npz_preprocessor.process_params")

    centered = _parse_core_process_params(
        {
            "core_build_plate_x": ["260"],
            "core_build_plate_y": ["200"],
            "core_center_part_on_build_plate": ["true"],
            "core_part_position_x": ["33"],
            "core_part_position_y": ["44"],
            "core_primeline_position_x": ["5"],
            "core_primeline_position_y": ["-12"],
            "core_primeline_length": ["75"],
        },
        process_params_mod,
    )
    assert centered.build_plate_x_mm == 260.0
    assert centered.build_plate_y_mm == 200.0
    assert centered.center_part_on_build_plate is True
    assert centered.start_x_mm == 130.0
    assert centered.start_y_mm == 100.0
    assert centered.primeline_x_mm == 5.0
    assert centered.primeline_y_mm == -12.0
    assert centered.primeline_length_mm == 75.0

    manual = _parse_core_process_params(
        {
            "core_build_plate_x": ["260"],
            "core_build_plate_y": ["200"],
            "core_center_part_on_build_plate": ["false"],
            "core_part_position_x": ["33"],
            "core_part_position_y": ["44"],
            "core_primeline_position_x": ["5"],
            "core_primeline_position_y": ["-12"],
        },
        process_params_mod,
    )
    assert manual.center_part_on_build_plate is False
    assert manual.start_x_mm == 33.0
    assert manual.start_y_mm == 44.0
    assert manual.primeline_x_mm == 5.0
    assert manual.primeline_y_mm == -12.0


def test_slice_auto_centers_stl_on_build_plate_and_expands_preview_bounds(tmp_path: Path):
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path

    params = {
        "filename": ["box.stl"],
        "slicing_kernel": ["legacy"],
        "layer_height": ["0.5"],
        "first_layer_height": ["0.5"],
        "line_width": ["2.0"],
        "build_axis": ["z"],
        "infill_pattern": ["zigzag_horizontal"],
        "infill_density": ["100"],
        "perimeter_count": ["1"],
        "core_build_plate_x": ["250"],
        "core_build_plate_y": ["200"],
        "core_center_part_on_build_plate": ["true"],
        "core_part_position_x": ["10"],
        "core_part_position_y": ["10"],
        "core_primeline_enabled": ["true"],
        "core_primeline_position_x": ["0"],
        "core_primeline_position_y": ["-10"],
        "core_primeline_length": ["80"],
    }
    files = {"stl_file": ("box.stl", _box_stl_bytes(50.0, 50.0, 1.0))}
    result = handler._handle_slice("", request_data=(params, files))

    preview = result["preview"]
    assert preview["part_origin"] == pytest.approx([125.0, 100.0])
    assert preview["primeline_origin"] == pytest.approx([0.0, -10.0])
    assert preview["build_plate"] == {"width_mm": 250.0, "depth_mm": 200.0}
    assert preview["bounds"]["min_x"] <= 0.0
    assert preview["bounds"]["max_x"] >= 250.0
    assert preview["bounds"]["min_y"] <= -10.0
    assert preview["bounds"]["max_y"] >= 200.0

    # Verify resin deposition points on layer 1 (no primeline) are centered on (125, 100).
    layer1_resin = preview["layers"][1]["resin_paths"]
    all_xy = np.vstack([np.asarray(entry["points"])[:, :2] for entry in layer1_resin])
    center_x = 0.5 * (float(all_xy[:, 0].min()) + float(all_xy[:, 0].max()))
    center_y = 0.5 * (float(all_xy[:, 1].min()) + float(all_xy[:, 1].max()))
    assert center_x == pytest.approx(125.0, abs=0.5)
    assert center_y == pytest.approx(100.0, abs=0.5)


def test_ui_html_exposes_build_plate_controls_centering_and_yellow_border():
    html = _index_html()
    assert 'id="coreBuildPlateX"' in html
    assert 'id="coreBuildPlateY"' in html
    assert 'id="coreCenterPartOnBuildPlate"' in html
    assert "零件相对打印平面置中" in html
    assert "syncBuildPlateCenteringControls" in html
    assert "drawBuildPlateBoundary" in html
    assert "#eab308" in html
    assert "打印平面边界" in html
