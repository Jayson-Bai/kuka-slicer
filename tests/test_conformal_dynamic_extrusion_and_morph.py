"""Regression tests for unified dynamic resin extrusion and linear shape morphing."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kuka_slicer.conformal_lattice.contracts import load_conformal_lattice_spec
from kuka_slicer.conformal_lattice.continuous_course import (
    DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
    subdivide_polyline_xy,
)
from kuka_slicer.conformal_lattice.dynamic_extrusion import (
    DEFAULT_FIBER_FILAMENT_DIAMETER_MM,
    DEFAULT_FIBER_LINE_WIDTH_MM,
    DEFAULT_FIBER_OCCUPANCY_FACTOR,
    DEFAULT_MIN_EXTRUSION_RATIO,
    DynamicResinExtrusionConfig,
    apply_dynamic_resin_extrusion_to_job,
    compute_dynamic_resin_profile,
    compute_layer_dynamic_resin_profiles,
    evaluate_segment_fiber_coverage_mask,
)
from kuka_slicer.surface_mapper.orientation import upward_normal_from_kuka_abc
from kuka_slicer.conformal_lattice.material_estimate import estimate_material
from kuka_slicer.conformal_lattice.material_source import prepare_material_source
from kuka_slicer.conformal_lattice.pipeline import run_conformal_lattice_pipeline
from kuka_slicer.conformal_lattice.surface_field import PlanarSurface, height_field_from_spec
from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths, external_source_job_to_core_source_job
from kuka_slicer.surface_preview.server import (
    conformal_lattice_config_payload,
    planar_lattice_config_payload,
    surface_preview_html,
)
from kuka_slicer.ui_server import _ensure_offline_planner_import_paths


def _make_core_params(*, resin_h: float = 0.5, fiber_h: float = 0.1):
    _ensure_offline_planner_import_paths()
    from external_npz_preprocessor.process_params import FiberProcessParams, ProcessParams, ResinProcessParams

    return ProcessParams(
        primeline_enabled=False,
        resin=ResinProcessParams(layer_height_mm=resin_h),
        fiber=FiberProcessParams(layer_height_mm=fiber_h),
    )


def _planar_config(
    *,
    length: str = "60",
    width: str = "30",
    height: str = "7",
    cell: str = "6",
):
    return planar_lattice_config_payload(
        {
            "part_length_mm": [length],
            "part_width_mm": [width],
            "part_height_mm": [height],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": [cell],
        }
    )


def _conformal_config(
    *,
    length: str = "60",
    width: str = "30",
    height: str = "7",
    cell: str = "6",
    amplitude: str = "1.5",
    surface_start_layer: str = "0",
    transition: str = "linear",
):
    return conformal_lattice_config_payload(
        {
            "part_length_mm": [length],
            "part_width_mm": [width],
            "part_height_mm": [height],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": [cell],
            "amplitude_mm": [amplitude],
            "surface_start_layer": [surface_start_layer],
            "layer_transition": [transition],
            "samples_x": ["24"],
            "samples_y": ["12"],
        }
    )


def test_planar_pure_resin_and_fiber_dynamic_deduction_exact():
    core = _make_core_params(resin_h=0.5, fiber_h=0.1)
    e_nom = float(core.resin.e_per_mm())
    fiber_e_nom = float(core.fiber.e_per_mm())
    stadium_single = (2.0 - 0.5) * 0.5 + 0.25 * np.pi * (0.5 ** 2)
    fiber_solid_area = np.pi * (DEFAULT_FIBER_FILAMENT_DIAMETER_MM / 2.0) ** 2

    spec = load_conformal_lattice_spec(_planar_config())
    job_pr, _run_pr, _brim_pr, rep_pr = prepare_material_source(
        spec, core, {"conformal_fiber_enabled": ["false"]}
    )
    dyn_pr = rep_pr.report["dynamic_resin_extrusion"]
    assert dyn_pr["enabled"] is True
    assert dyn_pr["format"] == "conformal_dynamic_resin_true_volume_v3"
    assert dyn_pr["fiber_enabled"] is False
    assert dyn_pr["with_fiber_segment_count"] == 0
    assert dyn_pr["max_applied_extrusion_ratio"] == pytest.approx(stadium_single, rel=1e-6)
    assert dyn_pr["min_applied_extrusion_ratio"] <= stadium_single + 1e-6
    assert dyn_pr["min_applied_extrusion_ratio"] > 0.70

    job_pf, _run_pf, _brim_pf, rep_pf = prepare_material_source(
        spec, core, {"conformal_fiber_enabled": ["true"]}
    )
    selected = set(rep_pf.resin_layer_indices)
    assert selected == set(range(1, 13))
    assert DEFAULT_FIBER_FILAMENT_DIAMETER_MM == pytest.approx(0.6)
    assert DEFAULT_FIBER_LINE_WIDTH_MM == pytest.approx(1.5)
    assert DEFAULT_FIBER_OCCUPANCY_FACTOR == pytest.approx(1.0)
    dyn_pf = rep_pf.report["dynamic_resin_extrusion"]
    assert dyn_pf["fiber_solid_area_mm2"] == pytest.approx(fiber_solid_area, rel=1e-9)
    # Fiber layers strictly use 3-D arc length * fiber_e_nom (never volume-based).
    total_f_len = 0.0
    for group in job_pf.material_paths:
        if group.material == "F":
            for path, prof in zip(group.paths, group.extrusion):
                seg_len = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
                total_f_len += float(np.sum(seg_len))
                np.testing.assert_allclose(np.diff(prof), seg_len * fiber_e_nom, rtol=1e-9, atol=1e-9)
    # Total deducted fiber volume across resin layers matches total solid prepreg volume.
    expected_total_f_vol = total_f_len * fiber_solid_area
    assert dyn_pf["total_deducted_fiber_volume_mm3"] == pytest.approx(expected_total_f_vol, rel=0.02)
    # Unoverlapped interior inclined wall above fiber matches (stadium_single - fiber_solid_area).
    expected_single_ratio = stadium_single - fiber_solid_area
    assert dyn_pf["min_applied_extrusion_ratio"] <= expected_single_ratio + 1e-5
    assert dyn_pf["max_applied_extrusion_ratio"] == pytest.approx(stadium_single, rel=1e-6)

    # Outer contour fiber has been removed and must be rejected.
    with pytest.raises(ValueError, match="print_outer_contour_fiber"):
        planar_lattice_config_payload(
            {
                "part_length_mm": ["60"],
                "part_width_mm": ["30"],
                "part_height_mm": ["7"],
                "wall_width_mm": ["2"],
                "base_cell_size_mm": ["6"],
                "print_outer_contour_fiber": ["true"],
            }
        )


def test_unequal_widths_occupancy_factor_and_partial_spatial_fiber_coverage():
    surface = PlanarSurface()
    alphas = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    base_zs = np.asarray([0.25, 0.75, 1.25], dtype=np.float64)
    pts = np.asarray([[float(x), 5.0, 1.25] for x in range(0, 22, 2)], dtype=np.float64)

    # Legacy rectangular / width*height deduction mode remains supported when explicitly requested.
    cfg_narrow_fiber = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=True,
        fiber_layer_indices=(1,),
        fiber_filament_diameter_mm=None,
        fiber_line_width_mm=1.0,
        fiber_layer_height_mm=0.1,
        fiber_occupancy_factor=1.0,
        use_stadium_cross_section=False,
    )
    prof_nf, _ = compute_dynamic_resin_profile(
        pts,
        layer_index=2,
        role="conformal_continuous_course_fragment",
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg_narrow_fiber,
    )
    np.testing.assert_allclose(np.diff(prof_nf), 2.0 * 0.9, rtol=1e-12, atol=1e-12)

    # Narrow previous resin bead (W_R_prev=1.2) + occupancy factor 0.5 -> overlap=1.2, deduct=0.06 -> 0.94x.
    cfg_prev_width = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=1.2,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=True,
        fiber_layer_indices=(1,),
        fiber_filament_diameter_mm=None,
        fiber_line_width_mm=2.0,
        fiber_layer_height_mm=0.1,
        fiber_occupancy_factor=0.5,
        use_stadium_cross_section=False,
    )
    prof_pw, _ = compute_dynamic_resin_profile(
        pts,
        layer_index=2,
        role="conformal_continuous_course_fragment",
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg_prev_width,
    )
    np.testing.assert_allclose(np.diff(prof_pw), 2.0 * 0.94, rtol=1e-12, atol=1e-12)

    # Partial spatial fiber coverage with true prepreg solid volume (d_F=0.6 mm, W_F=1.5 mm):
    # fiber lies along x in [0, 10], absent on x in [10, 20].
    prev_fiber = [np.asarray([[0.0, 5.0, 0.85], [10.0, 5.0, 0.85]], dtype=np.float64)]
    mask = evaluate_segment_fiber_coverage_mask(pts[:, :2], prev_fiber, tolerance_mm=0.25)
    assert mask.tolist() == [True] * 5 + [False] * 5
    cfg_partial = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=True,
        fiber_layer_indices=(1,),
        fiber_filament_diameter_mm=0.6,
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_occupancy_factor=1.0,
    )
    prof_partial, stats_partial = compute_dynamic_resin_profile(
        pts,
        layer_index=2,
        role="conformal_continuous_course_fragment",
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg_partial,
        prev_fiber_paths_xy=prev_fiber,
    )
    stadium_05 = (2.0 - 0.5) * 0.5 + 0.25 * np.pi * (0.5 ** 2)
    af_solid = np.pi * (0.3 ** 2)
    expected_de = np.asarray(
        [2.0 * (stadium_05 - af_solid)] * 5 + [2.0 * stadium_05] * 5,
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.diff(prof_partial), expected_de, rtol=1e-12, atol=1e-12)
    assert stats_partial["with_fiber_segments"] == 5
    assert stats_partial["without_fiber_segments"] == 5


def test_linear_morphing_uniform_layer_height_and_smoothstep_backwards_compatibility():
    # Designer default payload now uses linear transition + surface_start_layer=0 (physical layer 2).
    html = surface_preview_html()
    assert 'id="layer_transition"' in html
    assert 'id="surface_start_layer" type="number" min="2" step="1" value="2"' in html
    default_cfg = conformal_lattice_config_payload(
        {
            "part_length_mm": ["150"],
            "part_width_mm": ["60"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["9"],
            "amplitude_mm": ["1.5"],
            "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
            "samples_x": ["30"],
            "samples_y": ["12"],
        }
    )
    assert default_cfg["layer_embedding"]["transition"] == "linear"
    assert default_cfg["layer_embedding"]["surface_start_layer"] == 0

    run_lin = run_conformal_lattice_pipeline(
        default_cfg,
        physical_layer_height_mm=0.5,
        fiber_layer_height_mm=0.1,
        plan_for_continuous_fiber=True,
    )
    alphas_lin = np.asarray(run_lin.layer_embedding.report["alpha_by_layer"], dtype=np.float64)
    assert len(alphas_lin) == 14
    assert alphas_lin[0] == pytest.approx(0.0)
    assert alphas_lin[-1] == pytest.approx(0.0)
    assert np.max(np.abs(np.diff(alphas_lin))) == pytest.approx(1.0 / 6.0, rel=1e-6)
    diag = run_lin.layer_embedding.report["local_layer_height_diagnostics"]
    assert diag["transition"] == "linear"
    assert diag["min_vertical_layer_height_mm"] == pytest.approx(0.25, abs=1e-6)
    assert diag["max_vertical_layer_height_mm"] == pytest.approx(0.75, abs=1e-6)
    assert diag["min_net_resin_height_after_fiber_mm"] == pytest.approx(0.15, abs=1e-6)
    assert run_lin.layer_embedding.report["physical_stack_plan"]["fiber_layer_count"] == 12

    # Legacy smoothstep JSON remains supported and produces the expected S-curve schedule.
    legacy_cfg = _conformal_config(
        length="60",
        width="30",
        height="7",
        cell="6",
        amplitude="0.8",
        surface_start_layer="1",
        transition="smoothstep",
    )
    run_ss = run_conformal_lattice_pipeline(
        legacy_cfg,
        physical_layer_height_mm=0.5,
        fiber_layer_height_mm=0.1,
        plan_for_continuous_fiber=True,
    )
    assert run_ss.layer_embedding.report["transition"] == "smoothstep"
    alphas_ss = np.asarray(run_ss.layer_embedding.report["alpha_by_layer"], dtype=np.float64)
    assert alphas_ss[0] == pytest.approx(0.0)
    assert alphas_ss[1] == pytest.approx(0.0)
    assert alphas_ss[-1] == pytest.approx(0.0)
    assert np.max(np.abs(np.diff(alphas_ss))) > 1.0 / 6.0

    # Invalid transition values are rejected by contract validation.
    bad_cfg = copy.deepcopy(default_cfg)
    bad_cfg["layer_embedding"]["transition"] = "cubic_magic"
    with pytest.raises(ValueError, match="linear.*smoothstep"):
        load_conformal_lattice_spec(bad_cfg)


def test_conformal_dynamic_extrusion_eliminates_120_bug_and_tracks_local_curvature():
    core = _make_core_params(resin_h=0.5, fiber_h=0.1)
    planar_spec = load_conformal_lattice_spec(_planar_config(length="60", width="30", height="7", cell="6"))
    conf_spec = load_conformal_lattice_spec(
        _conformal_config(
            length="60",
            width="30",
            height="7",
            cell="6",
            amplitude="1.5",
            surface_start_layer="0",
            transition="linear",
        )
    )

    _job_pr, _r1, _b1, rep_pr = prepare_material_source(planar_spec, core, {"conformal_fiber_enabled": ["false"]})
    _job_pf, _r2, _b2, rep_pf = prepare_material_source(planar_spec, core, {"conformal_fiber_enabled": ["true"]})
    job_cr, run_cr, _b3, rep_cr = prepare_material_source(conf_spec, core, {"conformal_fiber_enabled": ["false"]})
    job_cf, _r4, _b4, rep_cf = prepare_material_source(conf_spec, core, {"conformal_fiber_enabled": ["true"]})

    e_pr = float(rep_pr.report["dynamic_resin_extrusion"]["total_resin_e_mm"])
    e_pf = float(rep_pf.report["dynamic_resin_extrusion"]["total_resin_e_mm"])
    e_cr = float(rep_cr.report["dynamic_resin_extrusion"]["total_resin_e_mm"])
    e_cf = float(rep_cf.report["dynamic_resin_extrusion"]["total_resin_e_mm"])

    # Fiber always reduces total resin deposition compared to resin-only for both planar and conformal.
    assert e_pf < e_pr
    assert e_cf < e_cr
    # Conformal with fiber now stays closely aligned with planar with fiber (no +14.7% 1.20x inflation).
    assert abs(e_cf - e_pf) / e_pf < 0.03

    # Verify curved subdivision respects max_segment_length_mm=1.5 while preserving corners.
    for path in run_cr.continuous_course_paths_by_layer[6]:
        xy = path[0][:, :2]
        seg_xy = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        assert float(np.max(seg_xy)) <= DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM + 1e-6

    # Verify local variation across crest vs trough on a morphing transition layer (layer 3).
    surface = height_field_from_spec(conf_spec)
    layer3 = next(g for g in job_cr.material_paths if g.material == "R" and g.layer_index == 3)
    crest_rates = []
    trough_rates = []
    for path, prof in zip(layer3.paths, layer3.extrusion):
        mids = 0.5 * (path[:-1, :2] + path[1:, :2])
        h = np.asarray(surface.height(mids[:, 0], mids[:, 1]), dtype=np.float64) - surface.z_reference_mm
        ds = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
        rates = np.diff(prof) / np.maximum(ds, 1e-12)
        crest_rates.extend(rates[h > 0.7].tolist())
        trough_rates.extend(rates[h < -0.7].tolist())
    assert crest_rates and trough_rates
    # On ascending morphing layers (d_alpha > 0), crest gets thicker (higher rate) than trough.
    assert float(np.mean(crest_rates)) > float(np.mean(trough_rates)) * 1.15


def test_negative_net_area_hard_rejection_and_ratio_clamping_bounds():
    surface = PlanarSurface()
    # Force dz = 0.08 mm < fiber_layer_height_mm = 0.10 mm -> A_net < 0 -> must raise ValueError.
    alphas = np.asarray([0.0, 0.0], dtype=np.float64)
    base_zs = np.asarray([0.25, 0.33], dtype=np.float64)
    pts = np.asarray([[0.0, 0.0, 0.33], [10.0, 0.0, 0.33]], dtype=np.float64)
    cfg = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=2.0,
        fiber_layer_height_mm=0.1,
        fiber_occupancy_factor=1.0,
    )
    with pytest.raises(ValueError, match="局部净树脂截面积 <= 0"):
        compute_dynamic_resin_profile(
            pts,
            layer_index=1,
            role="conformal_continuous_course_fragment",
            surface=surface,
            alpha_by_layer=alphas,
            base_z_by_layer_mm=base_zs,
            config=cfg,
        )

    # Positive but below min_extrusion_ratio (default 0.05): dz=0.15, stadium=0.2952, prepreg=0.2827 -> raw_ratio≈0.0124 -> clamped to 0.05.
    base_zs_low = np.asarray([0.25, 0.40], dtype=np.float64)
    prof_low, stats_low = compute_dynamic_resin_profile(
        np.asarray([[0.0, 0.0, 0.40], [10.0, 0.0, 0.40]], dtype=np.float64),
        layer_index=1,
        role="conformal_continuous_course_fragment",
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs_low,
        config=cfg,
    )
    assert stats_low["clamped_segments"] == 1
    assert float(prof_low[-1] - prof_low[0]) == pytest.approx(10.0 * DEFAULT_MIN_EXTRUSION_RATIO)

    # Positive but above max_extrusion_ratio (1.80): dz=1.20, no fiber -> raw_ratio=2.40 -> clamped to 1.80.
    base_zs_high = np.asarray([0.25, 1.45], dtype=np.float64)
    prof_high, stats_high = compute_dynamic_resin_profile(
        np.asarray([[0.0, 0.0, 1.45], [10.0, 0.0, 1.45]], dtype=np.float64),
        layer_index=1,
        role="conformal_outer_boundary",
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs_high,
        config=cfg,
    )
    assert stats_high["clamped_segments"] == 1
    assert float(prof_high[-1] - prof_high[0]) == pytest.approx(10.0 * 1.80)

    # Strict bounds mode raises instead of clamping.
    cfg_strict = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=False,
        strict_bounds=True,
    )
    with pytest.raises(ValueError, match="超出安全区间"):
        compute_dynamic_resin_profile(
            np.asarray([[0.0, 0.0, 1.45], [10.0, 0.0, 1.45]], dtype=np.float64),
            layer_index=1,
            role="conformal_outer_boundary",
            surface=surface,
            alpha_by_layer=alphas,
            base_z_by_layer_mm=base_zs_high,
            config=cfg_strict,
        )


def test_fast_material_estimate_matches_exact_dynamic_preparation():
    core = _make_core_params(resin_h=0.5, fiber_h=0.1)
    for cfg in (
        _planar_config(length="60", width="30", height="7", cell="6"),
        _conformal_config(length="60", width="30", height="7", cell="6", amplitude="1.2"),
    ):
        fast = estimate_material(cfg, fiber_enabled=True, core_params=core, exact=False)
        exact = estimate_material(cfg, fiber_enabled=True, core_params=core, exact=True)
        assert fast["basis"] == "dynamic_local_layer_thickness_curvature_and_prepreg_volume_v3"
        assert exact["basis"] == "authoritative_source_paths_before_core_fitting"
        assert fast["R"]["feed_mm"] == pytest.approx(exact["R"]["feed_mm"], rel=5e-3)
        assert fast["F"]["feed_mm"] == pytest.approx(exact["F"]["feed_mm"], rel=5e-3)


def test_double_wall_3b_staggered_prepreg_volume_and_curvature_conservation():
    """Verify exact 3-D volume conservation across 3B staggered seams, double-wall overlap, and curvature."""

    surface = PlanarSurface()
    alphas = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    base_zs = np.asarray([0.25, 0.75, 1.25], dtype=np.float64)
    # Paired double wall (pitch=1.80, overlap=0.20) with 3B offset=0.50 (narrow 1.50, wide 2.50, shifted -0.25):
    # Fibers sit centered at y=-0.90 and y=+0.90 (width 1.50 mm, diameter 0.60 mm).
    r_narrow = np.asarray([[0.0, -1.15, 1.25], [20.0, -1.15, 1.25]], dtype=np.float64)
    r_wide = np.asarray([[0.0, 0.65, 1.25], [20.0, 0.65, 1.25]], dtype=np.float64)
    f_low = np.asarray([[0.0, -0.90, 0.85], [20.0, -0.90, 0.85]], dtype=np.float64)
    f_high = np.asarray([[0.0, 0.90, 0.85], [20.0, 0.90, 0.85]], dtype=np.float64)

    cfg = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=True,
        fiber_layer_indices=(1,),
        fiber_filament_diameter_mm=0.6,
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_occupancy_factor=1.0,
    )
    profiles, stats = compute_layer_dynamic_resin_profiles(
        [r_narrow, r_wide],
        layer_index=2,
        roles=["conformal_continuous_course_fragment", "conformal_continuous_course_fragment"],
        surface=surface,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=[f_low, f_high],
        segment_width_scales_per_path=[np.asarray([0.75]), np.asarray([1.25])],
    )
    # Owned widths must sum strictly to 3.80 mm (1.40 + 2.40).
    assert stats[0]["min_w_eff_mm"] == pytest.approx(1.40, abs=1e-9)
    assert stats[1]["min_w_eff_mm"] == pytest.approx(2.40, abs=1e-9)
    # Total deducted fiber volume across narrow + wide tracks must equal exact 2 * A_F * L.
    af = np.pi * (0.3 ** 2)
    expected_f_vol = 2.0 * af * 20.0
    assert stats[0]["fiber_deducted_volume_mm3"] + stats[1]["fiber_deducted_volume_mm3"] == pytest.approx(
        expected_f_vol, rel=1e-12
    )
    # Total gross volume equals exact single fused 3.80 mm stadium cross-section * 20 mm.
    expected_gross_vol = ((3.80 - 0.5) * 0.5 + 0.25 * np.pi * (0.5 ** 2)) * 20.0
    assert stats[0]["gross_volume_mm3"] + stats[1]["gross_volume_mm3"] == pytest.approx(
        expected_gross_vol, rel=1e-12
    )
    assert float((profiles[0][-1] - profiles[0][0]) + (profiles[1][-1] - profiles[1][0])) == pytest.approx(
        expected_gross_vol - expected_f_vol, rel=1e-12
    )

    # Verify curvature shell factor: convex crest (< 1) vs concave trough (> 1) on full-curvature layer 7.
    conf_cfg = conformal_lattice_config_payload(
        {
            "part_length_mm": ["150"],
            "part_width_mm": ["60"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["9"],
            "amplitude_mm": ["1.5"],
            "surface_parameter_mode": ["tensile_centered_wave_count"],
            "wave_count_x": ["2.5"],
            "wave_count_y": ["0.5"],
            "surface_start_layer": ["2"],
            "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
            "layer_transition": ["linear"],
            "double_wall_overlap_enabled": ["true"],
            "double_wall_overlap_mm": ["0.20"],
            "outer_frame_overlap_auto_fit": ["true"],
            "outer_frame_overlap_mm": ["1.00"],
            "resin_staggered_seam_enabled": ["true"],
            "resin_staggered_seam_offset_mm": ["0.50"],
            "samples_x": ["24"],
            "samples_y": ["12"],
        }
    )
    core = _make_core_params(resin_h=0.5, fiber_h=0.1)
    spec = load_conformal_lattice_spec(conf_cfg)
    job, run, _brim, rep = prepare_material_source(spec, core, {"conformal_fiber_enabled": ["true"]})
    dyn = rep.report["dynamic_resin_extrusion"]
    assert dyn["clamped_segment_count"] == 0
    assert dyn["min_curvature_factor"] < 1.0
    assert dyn["max_curvature_factor"] > 1.0
    # Verify fiber is strictly offset along unit surface normal by 0.1 mm and E equals 3-D arc length.
    surf = height_field_from_spec(spec)
    emb_alphas = run.layer_embedding.report["alpha_by_layer"]
    emb_zs = run.layer_embedding.report["base_z_by_layer_mm"]
    for group in job.material_paths:
        if group.material != "F":
            continue
        a_l = float(emb_alphas[group.layer_index])
        bz_l = float(emb_zs[group.layer_index])
        for path, prof in zip(group.paths, group.extrusion):
            ds = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
            np.testing.assert_allclose(np.diff(prof), ds * float(core.fiber.e_per_mm()), rtol=1e-10, atol=1e-10)
            n_abc = upward_normal_from_kuka_abc(path[:, 3], path[:, 4], path[:, 5])
            foot = path[:, :3] - 0.1 * n_abc
            z_expected = bz_l + a_l * (np.asarray(surf.height(foot[:, 0], foot[:, 1])) - surf.z_reference_mm)
            np.testing.assert_allclose(foot[:, 2], z_expected, atol=1e-9)


def test_npz_exporter_preserves_varying_collinear_e_rate_and_runtime_4ms_frames(tmp_path: Path):
    _ensure_offline_planner_import_paths()
    from external_npz_preprocessor.export_runner import convert_source_job
    from path_processing_core.types import MoveCommand, Position
    from path_processing_core.npz_exporter import export_npz

    # 1) Direct guard test: two collinear wall moves with different dE/ds MUST NOT merge when preserving source E.
    e_rate_1 = 0.30
    e_rate_2 = 0.60
    moves = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(0.0, 0.0, 0.25, 0.0, 0.0, 0.0),
            pos=Position(10.0, 0.0, 0.25, 0.0, 0.0, 0.0),
            feedrate=1200.0,
            e_val=10.0 * e_rate_1,
            delta_e=10.0 * e_rate_1,
            line=1,
            layer=0,
            subtype="External perimeter",
            source_path_id="L0:R:0",
        ),
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=Position(10.0, 0.0, 0.25, 0.0, 0.0, 0.0),
            pos=Position(20.0, 0.0, 0.25, 0.0, 0.0, 0.0),
            feedrate=1200.0,
            e_val=10.0 * e_rate_1 + 10.0 * e_rate_2,
            delta_e=10.0 * e_rate_2,
            line=2,
            layer=0,
            subtype="External perimeter",
            source_path_id="L0:R:0",
        ),
    ]
    collinear_out = tmp_path / "collinear_guard.npz"
    export_npz(
        moves,
        str(collinear_out),
        chunk_size=5_000_000,
        preserve_source_e_profile=True,
    )
    with np.load(collinear_out, allow_pickle=False) as data:
        mask = (data["event_flag"] == 0) & (data["move_type"] == 1)
        x = data["x"][mask].astype(np.float64)
        e = data["e"][mask].astype(np.float64)
        dx = np.diff(x)
        de = np.diff(e)
        valid = dx > 1e-4
        mid_x = 0.5 * (x[:-1] + x[1:])[valid]
        rates = de[valid] / dx[valid]
        first_half = rates[(mid_x > 1.0) & (mid_x < 9.0)]
        second_half = rates[(mid_x > 11.0) & (mid_x < 19.0)]
        assert len(first_half) > 5 and len(second_half) > 5
        assert float(np.median(first_half)) == pytest.approx(e_rate_1, rel=0.05)
        assert float(np.median(second_half)) == pytest.approx(e_rate_2, rel=0.05)

    # 2) Full conformal pipeline -> Core 4 ms Runtime NPZ verification.
    core = _make_core_params(resin_h=0.5, fiber_h=0.1)
    spec = load_conformal_lattice_spec(
        _conformal_config(
            length="40",
            width="20",
            height="4",
            cell="6",
            amplitude="0.8",
            surface_start_layer="0",
            transition="linear",
        )
    )
    source_job, _run, _brim, _rep = prepare_material_source(spec, core, {"conformal_fiber_enabled": ["true"]})
    core_job = external_source_job_to_core_source_job(source_job)
    runtime_out = tmp_path / "conformal_runtime_4ms.npz"
    convert_source_job(
        core_job,
        source_path=tmp_path / "conformal_source.json",
        output_path=runtime_out,
        params=core,
        chunk_size=5_000_000,
    )

    with np.load(runtime_out, allow_pickle=False) as rt:
        # Check resin print frames preserve spatially varying dE/ds and monotone positive increments.
        resin_mask = (rt["event_flag"] == 0) & (rt["tool_id"] == 2) & np.isin(rt["move_type"], [1, 3])
        assert np.count_nonzero(resin_mask) > 50
        resin_rates: list[float] = []
        # Compute per-path rates so jumps between distinct paths/layers are excluded.
        resin_pids = np.unique(rt["path_id"][resin_mask])
        for pid in resin_pids:
            sel = resin_mask & (rt["path_id"] == pid)
            pts = np.column_stack((rt["x"][sel], rt["y"][sel], rt["z"][sel])).astype(np.float64)
            ee = rt["e"][sel].astype(np.float64)
            if len(pts) < 4:
                continue
            ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            de = np.diff(ee)
            # Exclude zero-E coasting tail frames when measuring active deposition rate.
            active = (ds > 0.02) & (de > 1e-6)
            assert np.all(de[ds > 0.02] >= -1e-5)
            if np.any(active):
                resin_rates.extend((de[active] / ds[active]).tolist())
        assert len(resin_rates) > 20
        # Real conformal dynamic variation must span well beyond constant nominal E/mm.
        assert float(np.percentile(resin_rates, 95)) > float(np.percentile(resin_rates, 5)) * 1.35

        # Check fiber shape-preserving PRINT polyline frames conserve the exact total fiber feed
        # from source_job (conformal fiber stays POLYLINE even when smoothing is disabled).
        expected_fiber_e = sum(
            float(prof[-1] - prof[0])
            for g in source_job.material_paths
            if g.material == "F"
            for prof in g.extrusion
        )
        fiber_fit_mask = (rt["event_flag"] == 0) & (rt["tool_id"] == 1) & (rt["move_type"] == 3)
        assert np.count_nonzero(fiber_fit_mask) == 0
        fiber_mask = (rt["event_flag"] == 0) & (rt["tool_id"] == 1) & (rt["move_type"] == 1)
        assert np.count_nonzero(fiber_mask) > 20
        runtime_fiber_e = 0.0
        for pid in np.unique(rt["path_id"][fiber_mask]):
            idx_all = np.flatnonzero(fiber_mask & (rt["path_id"] == pid))
            # Split at event rows (e.g. post-print RESET_E / CUT anchors sharing path_id)
            # and inspect the contiguous fiber deposition stroke.
            gaps = np.flatnonzero(np.diff(idx_all) > 1)
            stroke_idx = np.split(idx_all, gaps + 1)[0]
            ee = rt["e"][stroke_idx].astype(np.float64)
            if len(ee) >= 2:
                de = np.diff(ee)
                assert np.all(de >= -1e-5)
                runtime_fiber_e += float(ee[-1] - ee[0])
        assert runtime_fiber_e == pytest.approx(expected_fiber_e, rel=1e-3)
