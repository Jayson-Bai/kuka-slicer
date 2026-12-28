"""Tests for opt-in double-wall overlap and outer-frame interlocking (Golden Plan A)."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from kuka_slicer.conformal_lattice.continuous_course import (
    build_continuous_course_plan,
    build_resin_staggered_course_xy,
)
from kuka_slicer.conformal_lattice.contracts import load_conformal_lattice_spec
from kuka_slicer.conformal_lattice.material_estimate import estimate_material
from kuka_slicer.conformal_lattice.material_source import prepare_material_source
from kuka_slicer.conformal_lattice.pipeline import run_conformal_lattice_pipeline
from kuka_slicer.surface_preview.server import (
    conformal_lattice_config_payload,
    planar_lattice_config_payload,
    surface_preview_html,
)
from kuka_slicer.ui_server import (
    _build_conformal_design_preview_payload,
    _index_html,
    _load_core_print_params,
)


def _base_params(**overrides) -> dict[str, list[str]]:
    values = dict(
        part_length_mm=150,
        part_width_mm=60,
        part_height_mm=7,
        base_cell_size_mm=9,
        continuous_course_phase="centered",
        planar_part="true",
        curvature_x_enabled="false",
        curvature_y_enabled="false",
    )
    values.update(overrides)
    return {k: [str(v)] for k, v in values.items()}


def test_default_off_keeps_legacy_geometry_bit_for_bit():
    cfg_default = planar_lattice_config_payload(_base_params())
    assert "double_wall_overlap_enabled" not in cfg_default["lattice"]
    plan = build_continuous_course_plan(load_conformal_lattice_spec(cfg_default))
    assert plan.double_wall_overlap_enabled is False
    assert plan.course_pitch_width_mm == pytest.approx(2.0)
    assert plan.edge_length_mm == pytest.approx(9.0)
    assert len(plan.paths_xy) == 6
    assert plan.actual_outer_frame_overlap_mm == pytest.approx(0.3827, abs=1e-3)


@pytest.mark.parametrize("phase", ["centered", "bending_zigzag_midline"])
def test_golden_plan_a_overlap_interlocks_double_walls_and_outer_frame_with_zero_fragments(phase):
    cfg = planar_lattice_config_payload(
        _base_params(
            continuous_course_phase=phase,
            double_wall_overlap_enabled="true",
            double_wall_overlap_mm="0.20",
            outer_frame_overlap_auto_fit="true",
            outer_frame_overlap_mm="1.00",
        )
    )
    spec = load_conformal_lattice_spec(cfg)
    plan = build_continuous_course_plan(spec)

    assert plan.double_wall_overlap_enabled is True
    assert plan.course_pitch_width_mm == pytest.approx(1.80)
    assert plan.double_wall_overlap_mm == pytest.approx(0.20)
    assert plan.outer_frame_overlap_auto_fit is True
    assert plan.edge_length_mm == pytest.approx(9.4299, abs=1e-3)
    # Strictly 6 full-length continuous courses, 0 short boundary fragments.
    assert len(plan.paths_xy) == 6
    lengths = [float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))) for p in plan.paths_xy]
    assert min(lengths) > 190.0
    # Outer horizontal walls land at y = 1.000 and 59.000 -> 1.000 mm overlap with outer contour.
    assert plan.actual_outer_frame_overlap_mm == pytest.approx(1.00, abs=1e-6)
    # Adjacent paired horizontal walls inside the core are spaced by 1.80 mm (0.20 mm overlap).
    horiz_ys = sorted(
        {
            round(float(p[i, 1]), 4)
            for p in plan.paths_xy
            for i in range(len(p) - 1)
            if abs(p[i + 1, 1] - p[i, 1]) < 1e-6 and abs(p[i + 1, 0] - p[i, 0]) > 1.0
        }
    )
    assert horiz_ys[0] == pytest.approx(1.0, abs=1e-4)
    assert horiz_ys[-1] == pytest.approx(59.0, abs=1e-4)
    paired_gaps = [round(b - a, 4) for a, b in zip(horiz_ys, horiz_ys[1:]) if b - a < 3.0]
    assert paired_gaps == [pytest.approx(1.80, abs=1e-4)] * 5


def test_golden_plan_a_works_on_curved_double_sine_pipeline_and_main_ui_preview():
    params = _base_params(
        planar_part="false",
        curvature_x_enabled="true",
        curvature_y_enabled="true",
        amplitude_mm="1.5",
        wave_count_x="2.5",
        wave_count_y="0.5",
        surface_start_layer="2",
        surface_start_layer_semantics="first_nonzero_curvature_physical",
        double_wall_overlap_enabled="true",
        double_wall_overlap_mm="0.20",
        outer_frame_overlap_auto_fit="true",
        outer_frame_overlap_mm="1.00",
    )
    cfg = conformal_lattice_config_payload(params)
    spec = load_conformal_lattice_spec(cfg)
    run = run_conformal_lattice_pipeline(spec, physical_layer_height_mm=0.5)
    assert run.continuous_course_plan is not None
    assert len(run.continuous_course_plan.paths_xy) == 6
    assert run.continuous_course_plan.actual_outer_frame_overlap_mm == pytest.approx(1.00, abs=1e-6)

    preview_payload = _build_conformal_design_preview_payload(params, fiber_enabled=True)
    summary = preview_payload["summary"]
    assert summary["double_wall_overlap_enabled"] is True
    assert summary["course_count"] == 6
    assert summary["course_pitch_width_mm"] == pytest.approx(1.80)
    assert summary["actual_outer_frame_overlap_mm"] == pytest.approx(1.00, abs=1e-6)


def test_manual_overlap_without_auto_fit_preserves_input_edge():
    cfg = planar_lattice_config_payload(
        _base_params(
            part_width_mm="58",
            base_cell_size_mm="9",
            double_wall_overlap_enabled="true",
            double_wall_overlap_mm="0.20",
            outer_frame_overlap_auto_fit="false",
        )
    )
    plan = build_continuous_course_plan(load_conformal_lattice_spec(cfg))
    assert plan.edge_length_mm == pytest.approx(9.0)
    assert plan.course_pitch_width_mm == pytest.approx(1.80)
    assert len(plan.paths_xy) == 6
    assert plan.actual_outer_frame_overlap_mm == pytest.approx(0.8827, abs=1e-3)


def test_main_ui_html_exposes_opt_in_default_off_overlap_controls():
    html = _index_html()
    assert "{{" not in html and "}}" not in html
    assert 'id="double_wall_overlap_enabled" type="checkbox"' in html
    assert 'id="double_wall_overlap_mm"' in html
    assert 'id="outer_frame_overlap_mm"' in html
    assert 'id="outer_frame_overlap_auto_fit" type="checkbox" checked' in html


@pytest.mark.parametrize("phase", ["centered", "bending_zigzag_midline"])
def test_surface_preview_js_matches_backend_when_overlap_enabled(phase):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to run preview parity check")
    script = f"""
    const source = require('fs').readFileSync(0, 'utf8');
    const begin = source.indexOf('    function continuousCoursePreview()');
    const end = source.indexOf('    function offsetContinuousCourse', begin);
    const elems = {{
      continuous_course_phase: {{ value: {json.dumps(phase)} }},
      double_wall_overlap_enabled: {{ checked: true }},
      double_wall_overlap_mm: {{ value: '0.20' }},
      outer_frame_overlap_auto_fit: {{ checked: true }},
      outer_frame_overlap_mm: {{ value: '1.00' }},
    }};
    const document = {{ getElementById: (id) => elems[id] || {{ value: '' }} }};
    const values = {{ base_cell_size_mm: 9, wall_width_mm: 2 }};
    const positiveNumber = (id) => values[id] ?? null;
    const honeycombActiveXBounds = () => [0, 150];
    const payload = {{ coordinate_system: {{ xy_bounds_mm: [0, 0, 150, 60] }} }};
    let continuousCoursePreviewCache = null;
    eval(source.slice(begin, end));
    const plan = continuousCoursePreview();
    console.log(JSON.stringify({{
      edgeLength: plan.edgeLength,
      paths: plan.courses.flatMap((c) => c.fragments),
    }}));
    """
    result = subprocess.run(
        [node, "-e", script],
        input=surface_preview_html(),
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    js_out = json.loads(result.stdout)
    py_plan = build_continuous_course_plan(
        load_conformal_lattice_spec(
            planar_lattice_config_payload(
                _base_params(
                    continuous_course_phase=phase,
                    double_wall_overlap_enabled="true",
                    double_wall_overlap_mm="0.20",
                    outer_frame_overlap_auto_fit="true",
                    outer_frame_overlap_mm="1.00",
                )
            )
        )
    )
    assert js_out["edgeLength"] == pytest.approx(py_plan.edge_length_mm, abs=1e-6)
    assert len(js_out["paths"]) == len(py_plan.paths_xy) == 6
    for js_path, py_path in zip(js_out["paths"], py_plan.paths_xy, strict=True):
        np.testing.assert_allclose(js_path, py_path, atol=1e-7)


def test_plan_3b_default_off_and_ui_checkbox_exposed():
    cfg = planar_lattice_config_payload(_base_params())
    assert "resin_staggered_seam_enabled" not in cfg["lattice"]
    run = run_conformal_lattice_pipeline(load_conformal_lattice_spec(cfg), physical_layer_height_mm=0.5)
    assert run.resin_course_paths_by_layer == ()
    assert run.resin_course_segment_width_scales_by_layer == ()

    html = _index_html()
    assert "{{" not in html and "}}" not in html
    assert 'id="resin_staggered_seam_enabled" type="checkbox"' in html
    assert 'id="resin_staggered_seam_offset_mm"' in html


def test_plan_3b_staggered_seam_geometry_preserves_outer_walls_and_diagonals():
    cfg = planar_lattice_config_payload(
        _base_params(
            double_wall_overlap_enabled="true",
            double_wall_overlap_mm="0.20",
            outer_frame_overlap_auto_fit="true",
            outer_frame_overlap_mm="1.00",
            resin_staggered_seam_enabled="true",
            resin_staggered_seam_offset_mm="0.40",
        )
    )
    spec = load_conformal_lattice_spec(cfg)
    plan = build_continuous_course_plan(spec)

    odd_items = build_resin_staggered_course_xy(plan, layer_index=0, seam_offset_mm=0.40)
    even_items = build_resin_staggered_course_xy(plan, layer_index=1, seam_offset_mm=0.40)
    assert len(odd_items) == len(even_items) == 6

    for base_xy, (odd_xy, odd_sc), (even_xy, even_sc) in zip(plan.paths_xy, odd_items, even_items, strict=True):
        assert len(odd_xy) == len(even_xy) == len(base_xy)
        for i in range(len(base_xy) - 1):
            is_horiz = abs(base_xy[i + 1, 1] - base_xy[i, 1]) < 1e-6 and abs(base_xy[i + 1, 0] - base_xy[i, 0]) > 1.0
            if not is_horiz:
                # Diagonal segments stay strictly on the original diagonal line with 1.0 width scale.
                assert odd_sc[i] == pytest.approx(1.0)
                assert even_sc[i] == pytest.approx(1.0)
                v = base_xy[i + 1] - base_xy[i]
                v_len = float(np.linalg.norm(v))
                for pt in (odd_xy[i], odd_xy[i + 1], even_xy[i], even_xy[i + 1]):
                    cross = abs(float((pt[0] - base_xy[i, 0]) * v[1] - (pt[1] - base_xy[i, 1]) * v[0]))
                    assert cross / v_len < 1e-6
            else:
                y_base = float(base_xy[i, 1])
                if abs(y_base - 1.0) < 1e-3 or abs(y_base - 59.0) < 1e-3:
                    # Outer unpaired horizontal walls stay unshifted at y=1.0 / 59.0 with 1.0 scale.
                    assert odd_xy[i, 1] == pytest.approx(y_base, abs=1e-6)
                    assert even_xy[i, 1] == pytest.approx(y_base, abs=1e-6)
                    assert odd_sc[i] == pytest.approx(1.0)
                    assert even_sc[i] == pytest.approx(1.0)
                else:
                    # Paired internal double walls shift -0.20 mm on odd layers and +0.20 mm on even layers.
                    assert odd_xy[i, 1] == pytest.approx(y_base - 0.20, abs=1e-6)
                    assert even_xy[i, 1] == pytest.approx(y_base + 0.20, abs=1e-6)
                    assert odd_sc[i] + even_sc[i] == pytest.approx(2.0, abs=1e-9)
                    assert {round(float(odd_sc[i]), 3), round(float(even_sc[i]), 3)} == {0.8, 1.2}


@pytest.mark.parametrize("curved", [False, True])
def test_plan_3b_full_source_preparation_conserves_resin_and_keeps_fiber_centered(curved):
    core = _load_core_print_params()
    base_ov = dict(
        part_length_mm="90",
        part_width_mm="60",
        part_height_mm="4",
        base_cell_size_mm="9",
        double_wall_overlap_enabled="true",
        double_wall_overlap_mm="0.20",
        outer_frame_overlap_auto_fit="true",
        outer_frame_overlap_mm="1.00",
    )
    if curved:
        base_ov.update(
            planar_part="false",
            curvature_x_enabled="true",
            curvature_y_enabled="true",
            amplitude_mm="1.0",
            wave_count_x="1.5",
            wave_count_y="0.5",
            surface_start_layer="2",
            surface_start_layer_semantics="first_nonzero_curvature_physical",
        )
    params_off = _base_params(**base_ov)
    params_on = _base_params(
        **base_ov,
        resin_staggered_seam_enabled="true",
        resin_staggered_seam_offset_mm="0.40",
    )
    cfg_off = conformal_lattice_config_payload(params_off)
    cfg_on = conformal_lattice_config_payload(params_on)

    job_off, _r_off, _b_off, rep_off = prepare_material_source(
        load_conformal_lattice_spec(cfg_off), core, {"conformal_fiber_enabled": ["true"]}
    )
    job_on, _r_on, _b_on, rep_on = prepare_material_source(
        load_conformal_lattice_spec(cfg_on), core, {"conformal_fiber_enabled": ["true"]}
    )

    # Fiber paths remain strictly identical in count and centered XY geometry (0 overhang, 0 extra cuts).
    f_off = [g for g in job_off.material_paths if g.material == "F"]
    f_on = [g for g in job_on.material_paths if g.material == "F"]
    assert len(f_off) == len(f_on) > 0
    for g0, g1 in zip(f_off, f_on, strict=True):
        assert len(g0.paths) == len(g1.paths) == 6
        ys0 = sorted(round(float(np.mean(p[:, 1])), 4) for p in g0.paths)
        ys1 = sorted(round(float(np.mean(p[:, 1])), 4) for p in g1.paths)
        assert ys0 == pytest.approx(ys1, abs=1e-4)

    # Total resin extrusion volume stays conserved within 0.5% (1.2x + 0.8x = 2.0x).
    e_off = float(rep_off.report["dynamic_resin_extrusion"]["total_resin_e_mm"])
    e_on = float(rep_on.report["dynamic_resin_extrusion"]["total_resin_e_mm"])
    assert e_on == pytest.approx(e_off, rel=5e-3)

    # Verify odd/even planar layer actual dE/ds carries distinct narrow/wide 3B
    # bands after exact owned-interval partitioning and real prepreg deduction.
    if not curved:
        layer2 = next(g for g in job_on.material_paths if g.material == "R" and g.layer_index == 2)
        roles2 = job_on.meta["path_roles"]["R"]["2"]
        rates = []
        for path, prof, role in zip(layer2.paths, layer2.extrusion, roles2):
            if role != "conformal_continuous_course_fragment":
                continue
            ds = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
            de = np.diff(prof)
            # Compare interior double-wall spans (ds >= 2.0 mm); adaptive E
            # control points also isolate shorter corner transition micro-spans.
            long_mask = ds >= 2.0
            rates.extend((de[long_mask] / ds[long_mask]).tolist())
        r_min, r_max = min(rates), max(rates)
        # Narrow owned width 1.50 mm vs wide owned width 2.30 mm with exact
        # per-interval Ø0.6 mm / 1.5 mm prepreg deduction yields > 1.5x spread.
        h = float(core.resin.layer_height_mm)
        c_def = 0.5 * (1.0 - np.pi / 4.0) * h * h
        af = np.pi * (0.3 ** 2)
        a_narrow = 1.50 * h - c_def - (1.25 / 1.50) * af
        a_wide = 2.30 * h - c_def - ((0.25 + 1.50) / 1.50) * af
        assert r_max / r_min == pytest.approx(a_wide / a_narrow, rel=2e-2)

    # Fast UI estimate matches exact preparation for Plan 3B.
    fast = estimate_material(cfg_on, fiber_enabled=True, core_params=core, exact=False)
    exact = estimate_material(cfg_on, fiber_enabled=True, core_params=core, exact=True)
    assert fast["R"]["feed_mm"] == pytest.approx(exact["R"]["feed_mm"], rel=5e-3)
    assert fast["F"]["feed_mm"] == pytest.approx(exact["F"]["feed_mm"], rel=5e-3)

    # Main UI live preview reports staggered seam metadata and alternates odd/even resin layers.
    prev = _build_conformal_design_preview_payload(params_on, core_params=core, fiber_enabled=True)
    assert prev["summary"]["resin_staggered_seam_enabled"] is True
    assert prev["summary"]["resin_staggered_seam_offset_mm"] == pytest.approx(0.40)
    l0_infill = [rp["points"] for rp in prev["preview"]["layers"][0]["resin_paths"] if rp["role"] == "infill"]
    l1_infill = [rp["points"] for rp in prev["preview"]["layers"][1]["resin_paths"] if rp["role"] == "infill"]
    assert len(l0_infill) == len(l1_infill) == 6
    # Odd layer interior horizontal lines differ from even layer by 0.40 mm (+0.20 vs -0.20).
    l0_ys = sorted({round(float(pt[1]), 3) for pts in l0_infill for pt in pts})
    l1_ys = sorted({round(float(pt[1]), 3) for pts in l1_infill for pt in pts})
    assert l0_ys != l1_ys
    assert l0_ys[0] == pytest.approx(1.0, abs=1e-3)
    assert l1_ys[0] == pytest.approx(1.0, abs=1e-3)

