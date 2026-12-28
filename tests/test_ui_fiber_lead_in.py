"""UI parameter wiring and final-Core 3D preview tests for fiber lead-in."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from kuka_slicer.slicer import SliceConfig
from kuka_slicer.ui_server import (
    _ensure_offline_planner_import_paths,
    _index_html,
    _parse_core_process_params,
    _preview_payload_from_final_core_npz,
)


def test_ui_exposes_fiber_lead_in_controls_and_preview_legend():
    html = _index_html()
    assert 'id="coreFiberLeadInEnabled"' in html
    assert 'id="coreFiberLeadInDistance"' in html
    assert 'id="coreFiberLeadInFeed"' in html
    assert "启用纤维起始切入" in html
    assert "纤维起始切入距离 mm" in html
    assert "纤维起始切入速度 mm/s" in html
    assert 'id="showFiberLeadInPaths"' in html
    assert "fiberLeadInSwatch" in html
    assert "core_fiber_lead_in_enabled" in html
    assert "core_fiber_lead_in_distance" in html
    assert "core_fiber_lead_in_feed" in html


def test_parse_core_process_params_reads_fiber_lead_in():
    _ensure_offline_planner_import_paths()
    process_params_module = importlib.import_module("external_npz_preprocessor.process_params")

    parsed_default = _parse_core_process_params(
        {},
        process_params_module,
        defaults=process_params_module.ProcessParams(),
    )
    assert parsed_default.fiber.lead_in_enabled is False
    assert parsed_default.fiber.lead_in_distance_mm == pytest.approx(3.0)
    assert parsed_default.fiber.lead_in_feed_mm_s == pytest.approx(5.0)

    parsed_enabled = _parse_core_process_params(
        {
            "core_fiber_lead_in_enabled": ["true"],
            "core_fiber_lead_in_distance": ["4.25"],
            "core_fiber_lead_in_feed": ["3.75"],
        },
        process_params_module,
        defaults=process_params_module.ProcessParams(),
    )
    assert parsed_enabled.fiber.lead_in_enabled is True
    assert parsed_enabled.fiber.lead_in_distance_mm == pytest.approx(4.25)
    assert parsed_enabled.fiber.lead_in_feed_mm_s == pytest.approx(3.75)


def test_final_core_preview_highlights_fiber_lead_in_arcs(tmp_path: Path):
    _ensure_offline_planner_import_paths()
    converter = importlib.import_module("external_npz_preprocessor.converter")
    process_params_module = importlib.import_module("external_npz_preprocessor.process_params")
    source_npz = importlib.import_module("external_npz_preprocessor.source_npz")
    exporter = importlib.import_module("path_processing_core.npz_exporter")

    resin = source_npz.MaterialPath(
        "R",
        0,
        np.asarray(
            [
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                [20.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                [20.0, 20.0, 0.5, 0.0, 0.0, 0.0],
                [0.0, 20.0, 0.5, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    fiber_0 = source_npz.MaterialPath(
        "F",
        0,
        np.asarray([[0.0, 5.0, 0.6, 0.0, 0.0, 0.0], [15.0, 5.0, 0.6, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    fiber_1 = source_npz.MaterialPath(
        "F",
        1,
        np.asarray([[20.0, 15.0, 0.6, 0.0, 0.0, 0.0], [5.0, 15.0, 0.6, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    job = source_npz.SourceJob(
        meta={"path_roles": {"R": {"0": ["outer_contour"]}}},
        layers=[source_npz.LayerPaths(index=0, resin_paths=[resin], fiber_paths=[fiber_0, fiber_1])],
    )
    params = process_params_module.ProcessParams(
        primeline_enabled=False,
        start_x_mm=10.0,
        start_y_mm=10.0,
        fiber=process_params_module.FiberProcessParams(
            feed_mm_s=10.0,
            first_layer_feed_mm_s=10.0,
            lead_in_enabled=True,
            lead_in_distance_mm=3.0,
        ),
    )
    commands = converter.source_job_to_parsed_commands(job, params)
    npz_path = tmp_path / "lead_in_preview.npz"
    exporter.export_npz(
        commands,
        str(npz_path),
        dt=0.004,
        default_feed_mm_s=10.0,
        enable_extrude_wait=True,
        external_npz_cut_absolute_e=True,
    )

    preview = _preview_payload_from_final_core_npz(npz_path, SliceConfig(start_x_mm=10.0, start_y_mm=10.0))
    assert len(preview["layers"]) == 1
    layer = preview["layers"][0]
    assert len(layer["fiber_lead_in_paths"]) == 2
    lead_in_motions = [
        entry for entry in layer["motion_paths"]
        if entry.get("kind") == "travel" and entry.get("role") == "fiber_lead_in"
    ]
    assert len(lead_in_motions) == 2
    for arc in layer["fiber_lead_in_paths"]:
        assert len(arc) >= 3
        # Arc descends from z = 3.6 down to z = 0.6.
        assert arc[0][2] == pytest.approx(3.6, abs=0.02)
        assert arc[-1][2] == pytest.approx(0.6, abs=0.02)
