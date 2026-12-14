"""Tests for Experiment-1 style one-way flat_to_curved progression and top_layer_only fiber."""

from __future__ import annotations

import json
from pathlib import Path

from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths
from kuka_slicer.surface_mapper.contracts import load_surface_target
from kuka_slicer.surface_mapper.progression import LayerProgression
from kuka_slicer.ui_server import (
    expand_fiber_template_for_resin_layers,
    load_fiber_template_json,
)


def test_flat_to_curved_progression_stops_at_max_curvature():
    cfg = {
        "format": "graded_surface_v1",
        "units": "mm",
        "coordinate_system": {"plane": "XY", "origin": "stl_xy_min"},
        "domain": {
            "mode": "stl_projection",
            "source": {
                "file_name": "x_plate.stl",
                "sha256": "0" * 64,
                "triangle_count": 100,
                "xy_bounds_mm": [0.0, 0.0, 100.0, 100.0],
            },
        },
        "surface": {
            "type": "double_sine_product",
            "amplitude_mm": 1.5,
            "wavelength_x_mm": 66.666667,
            "wavelength_y_mm": 66.666667,
            "phase_x_rad": 3.141592653589793,
            "phase_y_rad": 3.141592653589793,
            "z_reference_mm": 0.0,
            "curvature_x_enabled": True,
            "curvature_y_enabled": True,
        },
        "layer_progression": {
            "mode": "flat_to_curved",
            "basis": "logical_layer_index",
            "surface_start_layer": 0,
            "flat_layers": 2,
            "full_curvature_layers": 3,
        },
    }
    target = load_surface_target(cfg)
    assert target.progression_mode == "flat_to_curved"
    assert target.flat_layers == 2
    assert target.full_curvature_layers == 3

    prog = LayerProgression(
        0,
        11,
        mode=target.progression_mode,
        flat_layers=target.flat_layers,
        full_curvature_layers=target.full_curvature_layers,
    )
    assert prog.surface_return_layer == 11
    assert prog.peak_layers == (9, 10, 11)
    assert prog.alpha(0) == 0.0
    assert prog.alpha(1) == 0.0
    assert 0.0 < prog.alpha(5) < 1.0
    assert prog.alpha(9) == 1.0
    assert prog.alpha(10) == 1.0
    assert prog.alpha(11) == 1.0


def test_top_layer_only_fiber_template_places_fiber_only_on_last_resin_layer(tmp_path: Path):
    fiber_json = tmp_path / "top_only.json"
    fiber_json.write_text(
        json.dumps(
            {
                "format": "kuka_fiber_template_v1",
                "coordinate_system": "slicer_xy",
                "layer_placement": "top_layer_only",
                "paths": [
                    {"name": "s1", "points": [[10.0, 20.0], [50.0, 20.0]]},
                    {"name": "s2", "points": [[10.0, 40.0], [50.0, 40.0]]},
                ],
            }
        ),
        encoding="utf-8",
    )
    tpl = load_fiber_template_json(fiber_json)
    assert tpl.layer_placement == "top_layer_only"
    assert len(tpl) == 2

    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(
                layer_index=i,
                material="R",
                paths=[[[0.0, 0.0, (i + 1) * 0.5], [60.0, 0.0, (i + 1) * 0.5]]],
            )
            for i in range(6)
        ],
        meta={"slicing": {}},
    )
    by_layer = expand_fiber_template_for_resin_layers(job, tpl)
    assert list(by_layer.keys()) == [5]
    assert len(by_layer[5]) == 2
    assert job.meta["slicing"]["fiber_layer_interface_policy"] == "top_layer_only_v1"
