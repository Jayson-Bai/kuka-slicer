"""Tests for Prusa 2.9.6 PVA water-soluble support kernel, staging, Core export, and UI preview."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from kuka_slicer.external_npz import write_external_source_npz
from kuka_slicer.prusa_bridge import bridge_info
from kuka_slicer.slicer import PrusaSupportConfig, SliceConfig, slice_mesh_to_job
from kuka_slicer.stl_io import Mesh
from kuka_slicer.ui_server import (
    _index_html,
    _parse_prusa_slice_config,
    _preview_payload_from_final_core_npz,
    _use_native_prusa_gcode_for_core,
)


def _make_arch_bridge_mesh(
    *,
    length_x: float = 120.0,
    width_y: float = 56.0,
    top_z: float = 14.0,
    arch_z: float = 4.5,
    foot_len: float = 22.0,
    ramp_len: float = 24.0,
) -> Mesh:
    """Create a watertight arch bridge STL matching the Ø2.0 mm PVA test specimen."""

    x_foot_l = foot_len
    x_arch_l = foot_len + ramp_len
    x_arch_r = length_x - foot_len - ramp_len
    x_foot_r = length_x - foot_len
    xs = [
        0.0,
        x_foot_l,
        *(x_foot_l + ramp_len * k / 4.0 for k in range(1, 4)),
        x_arch_l,
        x_arch_r,
        *(x_arch_r + ramp_len * k / 4.0 for k in range(1, 4)),
        x_foot_r,
        length_x,
    ]

    def z_bot(x: float) -> float:
        if x <= x_foot_l or x >= x_foot_r:
            return 0.0
        if x < x_arch_l:
            return arch_z * (x - x_foot_l) / ramp_len
        if x <= x_arch_r:
            return arch_z
        return arch_z * (x_foot_r - x) / ramp_len

    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []

    def add_quad(p0, p1, p2, p3) -> None:
        tris.append((p0, p1, p2))
        tris.append((p0, p2, p3))

    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        zb0, zb1 = z_bot(x0), z_bot(x1)
        add_quad((x0, 0.0, zb0), (x1, 0.0, zb1), (x1, 0.0, top_z), (x0, 0.0, top_z))
        add_quad((x0, width_y, zb0), (x0, width_y, top_z), (x1, width_y, top_z), (x1, width_y, zb1))
        add_quad((x0, 0.0, zb0), (x0, width_y, zb0), (x1, width_y, zb1), (x1, 0.0, zb1))
        add_quad((x0, 0.0, top_z), (x1, 0.0, top_z), (x1, width_y, top_z), (x0, width_y, top_z))
    add_quad((0.0, 0.0, 0.0), (0.0, 0.0, top_z), (0.0, width_y, top_z), (0.0, width_y, 0.0))
    add_quad((length_x, 0.0, 0.0), (length_x, width_y, 0.0), (length_x, width_y, top_z), (length_x, 0.0, top_z))
    return Mesh(triangles=np.asarray(tris, dtype=np.float32))


def _ensure_offline_planner_paths() -> None:
    root = Path(__file__).resolve().parent.parent / "packages" / "offline_path_planner" / "src" / "my_project"
    for sub in ("external_npz_preprocessor", "path_processing_core", "gcode_planner"):
        path_str = str(root / sub)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


@pytest.mark.skipif(not bridge_info()["available"], reason="Prusa native bridge not compiled")
def test_prusa_soluble_support_stages_and_core_preview(tmp_path: Path) -> None:
    mesh = _make_arch_bridge_mesh()
    cfg = SliceConfig(
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        slicing_kernel="prusa",
        infill_pattern="zigzag_horizontal",
        infill_density=100.0,
        perimeter_count=2,
        prusa_support=PrusaSupportConfig(enabled=True),
    )
    assert not _use_native_prusa_gcode_for_core(cfg, b"G1 X0 Y0")

    job = slice_mesh_to_job(mesh, cfg)
    sol = job.meta["soluble_support"]
    assert sol["enabled"] is True
    assert sol["has_support"] is True
    assert sol["staged"] is True
    assert sol["pva_layer_count"] == 9
    assert sol["part_layer_count"] == 28
    assert sol["pva_max_z_mm"] == pytest.approx(4.5, abs=0.05)
    assert sol["collision_status"] == "ok"
    assert sol["heater_block_collision_count"] == 0
    assert sol["zhop_travel_count"] >= 1

    # Roles in Stage 0 must be support/support_interface, never mislabeled as raft.
    roles_r = job.meta["path_roles"]["R"]
    stage0_roles = {role for idx in range(9) for role in roles_r[str(idx)]}
    assert "raft" not in stage0_roles
    assert "support" in stage0_roles
    assert "support_interface" in stage0_roles

    # Export through Core and inspect final NPZ + browser preview payload.
    _ensure_offline_planner_paths()
    from external_npz_preprocessor.export_runner import convert_external_npz
    from external_npz_preprocessor.process_params import CoreExportParams, ProcessParams
    from path_processing_core.npz_contract import validate_system_npz_contract

    src_npz = tmp_path / "arch_src.npz"
    core_npz = tmp_path / "arch_core.npz"
    write_external_source_npz(job, src_npz)
    params = ProcessParams(
        export=CoreExportParams(
            resin_z_print_compensation_mm=0.0,
            fiber_x_print_compensation_mm=0.0,
            fiber_y_print_compensation_mm=0.0,
            fiber_z_print_compensation_mm=0.0,
        )
    )
    convert_external_npz(src_npz, core_npz, params, chunk_size=5_000_000)
    assert validate_system_npz_contract(core_npz) == 1

    with np.load(core_npz, allow_pickle=False) as archive:
        ev_keys = [k.decode() if isinstance(k, bytes) else str(k) for k in archive["event_type_vocab_keys"]]
        ev_vals = archive["event_type_vocab_vals"].tolist()
        ev_map = dict(zip(ev_vals, ev_keys))
        ev_rows = np.flatnonzero(archive["event_flag"] == 1)
        pause_rows = [i for i in ev_rows if ev_map.get(int(archive["event_type"][i])) == "pause_material_change"]
        assert len(pause_rows) == 1
        pause_idx = pause_rows[0]
        assert int(archive["layer_index"][pause_idx]) == 8
        assert float(archive["z"][pause_idx]) == pytest.approx(29.5, abs=0.1)
        manifest = json.loads(str(archive["core_injection_manifest"].item()))
        assert manifest["material_stages_manifest"]["soluble_support_layers"] == list(range(9))

    preview = _preview_payload_from_final_core_npz(core_npz, cfg)
    assert len(preview["layers"]) == 37
    assert preview["layers"][0]["stage_role"] == "support_pva"
    assert any(p["role"] == "soluble_support" for p in preview["layers"][0]["resin_paths"])
    assert len(preview["layers"][8]["material_change_events"]) == 1
    assert preview["layers"][9]["stage_role"] == "part_pla"
    assert all(p["role"] == "final_resin" for p in preview["layers"][9]["resin_paths"])
    assert preview["material_usage"]["soluble_support"]["path_length_mm"] > 0.0


@pytest.mark.skipif(not bridge_info()["available"], reason="Prusa native bridge not compiled")
def test_prusa_soluble_support_detects_tall_vertical_heater_collision() -> None:
    # A tall vertical step cavity (arch_z = 9.0 mm > 5.0 mm heater block clearance,
    # vertical wall ramp_len = 0.5 mm) must trigger heater-block collision warning.
    mesh = _make_arch_bridge_mesh(arch_z=9.0, top_z=16.0, foot_len=25.0, ramp_len=0.5)
    cfg = SliceConfig(
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        slicing_kernel="prusa",
        infill_pattern="zigzag_horizontal",
        infill_density=100.0,
        perimeter_count=2,
        prusa_support=PrusaSupportConfig(enabled=True),
    )
    job = slice_mesh_to_job(mesh, cfg)
    sol = job.meta["soluble_support"]
    assert sol["has_support"] is True
    assert sol["collision_status"] == "collision"
    assert sol["part_class"] == "C"
    assert sol["heater_block_collision_count"] > 0


def test_ui_html_and_prusa_support_param_parsing() -> None:
    html = _index_html()
    assert "prusaSupportEnabled" in html
    assert "showSolubleSupport" in html
    assert "solubleSupportSwatch" in html
    assert "#9aa5b1" in html
    assert "水溶支撑（PVA）" in html

    parsed = _parse_prusa_slice_config(
        {
            "layer_height": ["0.5"],
            "first_layer_height": ["0.5"],
            "line_width": ["2.0"],
            "prusa_support_enabled": ["true"],
            "prusa_support_style": ["grid"],
            "prusa_support_spacing": ["10.0"],
            "prusa_support_interface_layers": ["2"],
            "prusa_support_interface_spacing": ["0.35"],
            "prusa_support_xy_spacing": ["1.3"],
            "prusa_support_with_sheath": ["false"],
        },
        shared={
            "layer_height": 0.5,
            "first_layer_height": 0.5,
            "line_width": 2.0,
            "z_min": None,
            "z_max": None,
            "tolerance": 1e-5,
            "material": "R",
        },
        build_axis="z",
    )
    assert parsed.prusa_support.enabled is True
    assert parsed.prusa_support.style == "grid"
    assert parsed.prusa_support.spacing_mm == pytest.approx(10.0)
    assert parsed.prusa_support.xy_spacing_mm == pytest.approx(1.3)
    assert parsed.prusa_support.with_sheath is False
