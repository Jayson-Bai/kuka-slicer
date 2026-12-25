"""End-to-end tests for bending-only honeycomb UI, planar toggle, and span guide overlay."""

from __future__ import annotations

import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from kuka_slicer.surface_preview.server import conformal_lattice_config_payload
from kuka_slicer.ui_server import (
    _SlicerUiHandler,
    _build_conformal_design_preview_payload,
    _index_html,
)


def test_main_ui_removes_outer_fiber_and_variant_selector_and_adds_planar_toggle():
    html = _index_html()
    assert 'id="print_outer_contour_fiber"' not in html
    assert "外轮廓纤维" not in html
    assert 'id="specimen_variant"' not in html
    assert "试件版本" not in html
    assert 'id="grip_end_length_mm"' not in html
    assert 'id="planar_part_enabled"' in html
    assert "平面件" in html
    assert 'id="bending_span_preview_mm"' in html
    assert "function drawBendingFixtureOverlay(" in html
    assert "previewData?.preview_source !== 'conformal_design_live_preview'" in html


def test_planar_part_flag_forces_planar_spec_even_if_axes_were_true():
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["150"],
            "part_width_mm": ["60"],
            "part_height_mm": ["7"],
            "base_cell_size_mm": ["9"],
            "planar_part": ["true"],
            "curvature_x_enabled": ["true"],
            "curvature_y_enabled": ["true"],
            "amplitude_mm": ["1.5"],
            "bending_span_mm": ["70"],
        }
    )
    assert config["source_surface"]["provider"] == "planar"
    assert config["layer_embedding"] == {"mode": "planar_stack"}
    assert "double_sine" not in config["source_surface"]
    assert config["part"]["specimen_variant"] == "bending"
    assert config["part"]["bending_fixture"]["span_mm"] == pytest.approx(70.0)


@pytest.mark.parametrize(
    ("planar", "length_mm", "width_mm", "span_mm"),
    [
        (False, 150.0, 60.0, 70.0),
        (True, 150.0, 60.0, 70.0),
        (False, 180.0, 50.0, 80.0),
    ],
)
def test_design_preview_emits_centered_load_and_support_lines(
    planar: bool, length_mm: float, width_mm: float, span_mm: float
):
    params = {
        "part_length_mm": [str(length_mm)],
        "part_width_mm": [str(width_mm)],
        "part_height_mm": ["7"],
        "base_cell_size_mm": ["9"],
        "planar_part": ["true" if planar else "false"],
        "curvature_x_enabled": ["false" if planar else "true"],
        "curvature_y_enabled": ["false" if planar else "true"],
        "surface_parameter_mode": ["tensile_centered_wave_count"],
        "amplitude_mm": ["1.5"],
        "wave_count_x": ["2.5"],
        "wave_count_y": ["0.5"],
        "surface_start_layer": ["2"],
        "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
        "layer_transition": ["linear"],
        "bending_span_mm": [str(span_mm)],
    }
    payload = _build_conformal_design_preview_payload(params, fiber_enabled=True)
    preview = payload["preview"]
    assert preview["preview_source"] == "conformal_design_live_preview"
    assert preview["geometry_mode"] == ("planar_2d" if planar else "surface_3d")

    # Fiber paths exist (planar fiber-reinforced or curved fiber-reinforced) and never include perimeter fiber.
    fiber_layers = [layer for layer in preview["layers"] if layer["fiber_paths"]]
    assert fiber_layers
    for layer in fiber_layers:
        infill_count = sum(1 for rp in layer["resin_paths"] if rp["role"] == "infill")
        assert len(layer["fiber_paths"]) == infill_count

    overlay = preview["bending_fixture_overlay"]
    assert overlay is not None
    expected_load = length_mm * 0.5
    expected_left = expected_load - span_mm * 0.5
    expected_right = expected_load + span_mm * 0.5
    assert overlay["span_mm"] == pytest.approx(span_mm)
    assert overlay["load_x_mm"] == pytest.approx(expected_load)
    assert overlay["left_support_x_mm"] == pytest.approx(expected_left)
    assert overlay["right_support_x_mm"] == pytest.approx(expected_right)
    assert len(overlay["lines_by_layer"]) == len(preview["layers"])

    mid_layer = overlay["lines_by_layer"][len(overlay["lines_by_layer"]) // 2]
    for key, expected_x in (
        ("load", expected_load),
        ("left_support", expected_left),
        ("right_support", expected_right),
    ):
        pts = np.asarray(mid_layer[key], dtype=float)
        assert pts.ndim == 2 and pts.shape[1] == 3
        np.testing.assert_allclose(pts[:, 0], expected_x, atol=1e-9)
        assert pts[0, 1] == pytest.approx(0.0)
        assert pts[-1, 1] == pytest.approx(width_mm)
        if planar:
            assert np.ptp(pts[:, 2]) == pytest.approx(0.0)
        else:
            assert len(pts) == 49
            assert np.ptp(pts[:, 2]) > 0.1


@pytest.mark.parametrize("planar", [False, True])
def test_sliced_core_preview_hides_bending_fixture_overlay(tmp_path, planar: bool):
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["3"],
            "base_cell_size_mm": ["5"],
            "planar_part": ["true" if planar else "false"],
            "curvature_x_enabled": ["false" if planar else "true"],
            "curvature_y_enabled": ["false" if planar else "true"],
            "amplitude_mm": ["0.4"],
            "surface_start_layer": ["1"],
            "samples_x": ["12"],
            "samples_y": ["8"],
            "bending_span_mm": ["24"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {"core_resin_layer_height": ["0.5"], "conformal_fiber_enabled": ["true"]},
            {"conformal_spec": ("specimen.json", json.dumps(config).encode("utf-8"))},
        ),
    )
    assert result["design_kind"] == ("planar_honeycomb" if planar else "conformal_honeycomb")
    assert result["preview"]["preview_source"] == "final_core_npz"
    assert "bending_fixture_overlay" not in result["preview"]
    assert any(layer["fiber_paths"] for layer in result["preview"]["layers"])


def test_main_ui_planar_toggle_and_curvature_sync_in_js():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to verify main-UI JS control linkage")

    html = _index_html()
    begin = html.index("    const hcPersistedIds = [")
    end = html.index("    function saveHoneycombState()", begin)
    snippet = html[begin:end]
    driver = f"""
    const elements = {{}};
    const mk = (id, type, init) => ({{
      id,
      type,
      checked: type === 'checkbox' ? Boolean(init) : false,
      value: type === 'checkbox' ? '' : String(init),
      disabled: false,
      hidden: false,
      textContent: '',
      classList: {{ active: false, toggle(name, flag) {{ this.active = Boolean(flag); }} }},
    }});
    elements.part_length_mm = mk('part_length_mm', 'number', '150');
    elements.part_width_mm = mk('part_width_mm', 'number', '60');
    elements.part_height_mm = mk('part_height_mm', 'number', '7');
    elements.base_cell_size_mm = mk('base_cell_size_mm', 'number', '9');
    elements.continuous_course_phase = mk('continuous_course_phase', 'select', 'centered');
    elements.bending_span_preview_mm = mk('bending_span_preview_mm', 'number', '70');
    elements.planar_part_enabled = mk('planar_part_enabled', 'checkbox', false);
    elements.planarPartPill = mk('planarPartPill', 'div', '');
    elements.curvature_x_enabled = mk('curvature_x_enabled', 'checkbox', true);
    elements.curvature_y_enabled = mk('curvature_y_enabled', 'checkbox', true);
    elements.surface_parameter_mode = mk('surface_parameter_mode', 'select', 'tensile_centered_wave_count');
    elements.amplitude_mm = mk('amplitude_mm', 'number', '1.5');
    elements.z_reference_mm = mk('z_reference_mm', 'number', '0');
    elements.wave_count_x = mk('wave_count_x', 'number', '2.5');
    elements.wave_count_y = mk('wave_count_y', 'number', '0.5');
    elements.wavelength_x_mm = mk('wavelength_x_mm', 'number', '60');
    elements.wavelength_y_mm = mk('wavelength_y_mm', 'number', '120');
    elements.phase_x_pi = mk('phase_x_pi', 'number', '0');
    elements.phase_y_pi = mk('phase_y_pi', 'number', '0');
    elements.surface_start_layer = mk('surface_start_layer', 'number', '2');
    elements.transition_step_count = mk('transition_step_count', 'number', '6');
    elements.transition_step_policy = mk('transition_step_policy', 'hidden', 'auto_to_midplane');
    elements.layer_transition = mk('layer_transition', 'select', 'linear');
    elements.restoreAutomaticTransition = mk('restoreAutomaticTransition', 'button', '');
    elements.hcTransitionSection = mk('hcTransitionSection', 'div', '');
    elements.hcPreviewDesignBtn = mk('hcPreviewDesignBtn', 'button', '');
    elements.manualSurfaceFields = mk('manualSurfaceFields', 'div', '');
    const hcBadgeEl = mk('honeycombDesignBadge', 'span', '');
    const hcSurfaceHintEl = mk('hcSurfaceHint', 'div', '');
    const hcTransitionHintEl = mk('hcTransitionHint', 'div', '');
    const document = {{
      getElementById: (id) => elements[id] || null,
      querySelectorAll: () => [],
    }};
    {snippet}

    syncHoneycombControls();
    const initial = {{
      label: hcBadgeEl.textContent,
      planar: elements.planar_part_enabled.checked,
      params: collectHoneycombDesignerParams(),
    }};

    // Enable planar toggle -> disables curvature and transition controls.
    elements.planar_part_enabled.checked = true;
    syncHoneycombControls({{ sourceId: 'planar_part_enabled' }});
    const planarOn = {{
      label: hcBadgeEl.textContent,
      x: elements.curvature_x_enabled.checked,
      y: elements.curvature_y_enabled.checked,
      ampDisabled: elements.amplitude_mm.disabled,
      startDisabled: elements.surface_start_layer.disabled,
      btnText: elements.hcPreviewDesignBtn.textContent,
      params: collectHoneycombDesignerParams(),
    }};

    // Re-enable X curvature directly -> automatically exits planar mode.
    elements.curvature_x_enabled.checked = true;
    syncHoneycombControls({{ sourceId: 'curvature_x_enabled' }});
    const reCurved = {{
      label: hcBadgeEl.textContent,
      planar: elements.planar_part_enabled.checked,
      ampDisabled: elements.amplitude_mm.disabled,
      btnText: elements.hcPreviewDesignBtn.textContent,
    }};

    console.log(JSON.stringify({{ initial, planarOn, reCurved }}));
    """
    proc = subprocess.run(
        [node, "-e", driver],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["initial"]["label"] == "双正弦曲面"
    assert out["initial"]["planar"] is False
    assert out["initial"]["params"]["planar_part"] == "false"
    assert out["initial"]["params"]["bending_span_mm"] == "70"

    assert out["planarOn"]["label"] == "平面件"
    assert out["planarOn"]["x"] is False and out["planarOn"]["y"] is False
    assert out["planarOn"]["ampDisabled"] is True
    assert out["planarOn"]["startDisabled"] is True
    assert out["planarOn"]["btnText"] == "预览当前平面蜂窝"
    assert out["planarOn"]["params"]["planar_part"] == "true"
    assert out["planarOn"]["params"]["curvature_x_enabled"] == "false"
    assert out["planarOn"]["params"]["curvature_y_enabled"] == "false"

    assert out["reCurved"]["label"] == "X 单正弦曲面"
    assert out["reCurved"]["planar"] is False
    assert out["reCurved"]["ampDisabled"] is False
    assert out["reCurved"]["btnText"] == "预览当前蜂窝曲面"
