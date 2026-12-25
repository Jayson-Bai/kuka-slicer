"""Regression checks confirming outer-contour fiber removal across UI and kernel."""

import copy
import json

import numpy as np
import pytest

from kuka_slicer.conformal_lattice.contracts import load_conformal_lattice_spec
from kuka_slicer.conformal_lattice.fiber_reinforcement import (
    ContinuousCourseFiberSettings,
    apply_continuous_course_fiber_strategy,
)
from kuka_slicer.conformal_lattice.path_bridge import ExtrusionVolumeModel
from kuka_slicer.conformal_lattice.pipeline import run_conformal_lattice_pipeline
from kuka_slicer.surface_preview.server import (
    conformal_lattice_config_payload,
    planar_lattice_config_payload,
    surface_preview_html,
)
from kuka_slicer.ui_server import (
    _SlicerUiHandler,
    _conformal_spec_ui_summary,
    _index_html,
)


def _config(planar: bool = False):
    factory = planar_lattice_config_payload if planar else conformal_lattice_config_payload
    params = {
        "part_length_mm": ["30"],
        "part_width_mm": ["20"],
        "part_height_mm": ["3"],
        "wall_width_mm": ["2"],
        "base_cell_size_mm": ["4"],
        "surface_start_layer": ["1"],
        "amplitude_mm": ["0.4"],
        "samples_x": ["12"],
        "samples_y": ["8"],
    }
    return factory(params)


@pytest.mark.parametrize("planar", [False, True])
def test_outer_contour_fiber_flag_is_omitted_and_true_is_rejected(planar: bool):
    default = _config(planar)
    assert "print_outer_contour_fiber" not in default["lattice"]
    encoded = json.dumps(default).encode("utf-8")
    assert "print_outer_contour_fiber" not in _conformal_spec_ui_summary(encoded, "design.json")["lattice"]

    legacy_false = copy.deepcopy(default)
    legacy_false["lattice"]["print_outer_contour_fiber"] = False
    assert load_conformal_lattice_spec(legacy_false).source_provider == ("planar" if planar else "double_sine")

    legacy_true = copy.deepcopy(default)
    legacy_true["lattice"]["print_outer_contour_fiber"] = True
    with pytest.raises(ValueError, match="print_outer_contour_fiber has been removed"):
        load_conformal_lattice_spec(legacy_true)

    for invalid in ("false", "true", 0, 1, None, []):
        bad = copy.deepcopy(default)
        bad["lattice"]["print_outer_contour_fiber"] = invalid
        with pytest.raises(ValueError, match="print_outer_contour_fiber must be a boolean"):
            load_conformal_lattice_spec(bad)


def test_outer_contour_fiber_control_removed_from_main_and_standalone_ui():
    for html in (_index_html(), surface_preview_html()):
        assert 'id="print_outer_contour_fiber"' not in html
        assert "print_outer_contour_fiber" not in html


@pytest.mark.parametrize("planar", [False, True])
def test_fiber_strategy_never_emits_outer_contour_fiber_paths(planar: bool):
    run = run_conformal_lattice_pipeline(
        _config(planar),
        physical_layer_height_mm=0.5,
        fiber_layer_height_mm=0.1,
        plan_for_continuous_fiber=True,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
        validate_fill_ratio=False,
    )
    plan = run.layer_embedding.report["physical_stack_plan"]
    selected = tuple(plan["fiber_layer_indices"])
    job = run.path_graph.to_external_base_source_job()
    job.meta["physical_stack_plan"] = plan
    result = apply_continuous_course_fiber_strategy(
        source_job=job,
        graph=run.path_graph,
        course_paths_by_layer=run.continuous_course_paths_by_layer,
        settings=ContinuousCourseFiberSettings(
            True,
            selected[0] + 1,
            selected[-1] + 1,
            resin_z_preplanned_for_fiber=True,
            planned_resin_layer_indices=selected,
        ),
        fiber_layer_height_mm=0.1,
        fiber_e_per_mm=1.7,
    )
    assert result.paths_per_layer == result.report["resin_honeycomb_paths_per_layer"]
    assert "print_outer_contour_fiber" not in result.report
    assert "outer_contour_fiber_path_count" not in result.report
    for layer_idx in selected:
        fiber_roles = job.meta["path_roles"]["F"][str(layer_idx)]
        assert "conformal_outer_boundary" not in fiber_roles
        assert all(role == "conformal_continuous_course_fragment" for role in fiber_roles)


def test_conformal_slice_exports_without_outer_contour_fiber(tmp_path):
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {"core_resin_layer_height": ["0.5"], "conformal_fiber_enabled": ["true"]},
            {"conformal_spec": ("bending.json", json.dumps(_config(planar=False)).encode("utf-8"))},
        ),
    )
    report = result["fiber_reinforcement"]
    assert report["paths_per_fiber_layer"] == report["resin_honeycomb_paths_per_layer"]
    assert "（含外轮廓）" not in result["filename"]
    job_dir = tmp_path / result["download_url"].split("/")[-2]
    with np.load(job_dir / "conformal_lattice_core.npz", allow_pickle=False) as core:
        assert core["x"].size > 0
        assert np.any(core["tool_id"] == 1)
