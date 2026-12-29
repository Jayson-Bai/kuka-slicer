from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString

from kuka_slicer.conformal_lattice.continuous_course import (
    DEFAULT_FIBER_CORNER_DIAGONAL_OUTWARD_OFFSET_MM,
    DEFAULT_FIBER_CORNER_HORIZONTAL_OUTWARD_OFFSET_MM,
    DEFAULT_FIBER_CORNER_OUTWARD_OFFSET_MM,
    DEFAULT_FIBER_CORNER_RADIUS_MM,
    DEFAULT_FIBER_DEPOSITED_WIDTH_MM,
    DEFAULT_FIBER_PAIR_CLEARANCE_MM,
    ContinuousCoursePlan,
    build_continuous_course_plan,
    build_fiber_smoothed_course_plan,
    build_resin_staggered_course_xy,
    evaluate_fiber_band_geometry_diagnostics,
)
from kuka_slicer.conformal_lattice.contracts import load_conformal_lattice_spec
from kuka_slicer.conformal_lattice.dynamic_extrusion import (
    DynamicResinExtrusionConfig,
    compute_layer_dynamic_resin_profiles,
)
from kuka_slicer.conformal_lattice.material_estimate import estimate_material
from kuka_slicer.conformal_lattice.material_source import prepare_material_source
from kuka_slicer.conformal_lattice.pipeline import run_conformal_lattice_pipeline
from kuka_slicer.conformal_lattice.surface_field import height_field_from_spec
from kuka_slicer.surface_preview.server import (
    conformal_lattice_config_payload,
    planar_lattice_config_payload,
)
from kuka_slicer.ui_server import (
    _build_conformal_design_preview_payload,
    _index_html,
    _load_core_print_params,
    _parse_core_process_params,
)


def _ensure_offline_planner_on_path() -> None:
    root = Path(__file__).resolve().parents[1] / "packages" / "offline_path_planner" / "src" / "my_project"
    for pkg in ("path_processing_core", "external_npz_preprocessor"):
        path_str = str(root / pkg)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _base_params(**overrides: str) -> dict[str, list[str]]:
    params: dict[str, list[str]] = {
        "part_length_mm": ["150"],
        "part_width_mm": ["60"],
        "part_height_mm": ["7.0"],
        "base_cell_size_mm": ["10"],
        "wall_width_mm": ["2"],
        "continuous_course_phase": ["centered"],
        "double_wall_overlap_enabled": ["true"],
        "double_wall_overlap_mm": ["0.20"],
        "outer_frame_overlap_auto_fit": ["true"],
        "outer_frame_overlap_mm": ["1.00"],
        "resin_staggered_seam_enabled": ["true"],
        "resin_staggered_seam_offset_mm": ["0.25"],
        "fiber_corner_smoothing_enabled": ["true"],
        "fiber_corner_horizontal_outward_offset_mm": ["0.10"],
        "fiber_corner_diagonal_outward_offset_mm": ["0.25"],
        "fiber_corner_radius_mm": ["3.00"],
        "surface_parameter_mode": ["tensile_centered_wave_count"],
        "amplitude_mm": ["1.5"],
        "wave_count_x": ["2.5"],
        "wave_count_y": ["0.5"],
        "surface_start_layer": ["2"],
        "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
    }
    for key, val in overrides.items():
        params[key] = [val]
    return params


def _max_turn_angle_deg(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return 0.0
    vecs = np.diff(xy, axis=0)
    lens = np.linalg.norm(vecs, axis=1)
    keep = lens > 1e-7
    vecs = vecs[keep]
    lens = lens[keep]
    if len(vecs) < 2:
        return 0.0
    units = vecs / lens[:, None]
    dots = np.clip(np.sum(units[:-1] * units[1:], axis=1), -1.0, 1.0)
    return float(np.max(np.degrees(np.arccos(dots))))


def _min_distance_between_polylines(a: np.ndarray, b: np.ndarray) -> float:
    return float(LineString(a).distance(LineString(b)))


@pytest.mark.parametrize("cell_size", ["10", "5"])
@pytest.mark.parametrize("phase", ["centered", "bending_zigzag_midline"])
def test_plan_a_fiber_smoothing_geometry_is_smooth_simple_bounded_and_outward_biased(cell_size, phase):
    cfg = planar_lattice_config_payload(
        _base_params(
            base_cell_size_mm=cell_size,
            continuous_course_phase=phase,
        )
    )
    spec = load_conformal_lattice_spec(cfg)
    plan = build_continuous_course_plan(spec)

    raw_max_turn = max(_max_turn_angle_deg(p) for p in plan.paths_xy)
    assert raw_max_turn == pytest.approx(60.0, abs=1e-3)

    smoothed = build_fiber_smoothed_course_plan(
        plan,
        horizontal_outward_offset_mm=DEFAULT_FIBER_CORNER_HORIZONTAL_OUTWARD_OFFSET_MM,
        diagonal_outward_offset_mm=DEFAULT_FIBER_CORNER_DIAGONAL_OUTWARD_OFFSET_MM,
        corner_radius_mm=DEFAULT_FIBER_CORNER_RADIUS_MM,
        resin_staggered_seam_enabled=True,
        resin_staggered_seam_offset_mm=0.25,
        part_size_mm=(150.0, 60.0),
    )
    inscribed_only = build_fiber_smoothed_course_plan(
        plan,
        outward_offset_mm=0.0,
        corner_radius_mm=DEFAULT_FIBER_CORNER_RADIUS_MM,
        resin_staggered_seam_enabled=True,
        resin_staggered_seam_offset_mm=0.25,
        part_size_mm=(150.0, 60.0),
    )

    assert smoothed.corner_count > 0
    assert smoothed.min_applied_radius_mm >= 1.0 - 1e-6
    assert smoothed.min_pair_center_spacing_mm >= DEFAULT_FIBER_DEPOSITED_WIDTH_MM + DEFAULT_FIBER_PAIR_CLEARANCE_MM - 1e-9
    assert smoothed.fiber_pair_overlap_area_mm2 == pytest.approx(0.0, abs=1e-6)
    assert smoothed.max_fiber_overlap_width_mm == pytest.approx(0.0, abs=1e-6)
    # Outward-biased skeleton pushes corner arc apex further out than pure inscribed fillet.
    min_apex_gain = 0.12 if cell_size == "10" else 0.08
    assert smoothed.nominal_corner_apex_shift_mm > inscribed_only.nominal_corner_apex_shift_mm + min_apex_gain
    assert smoothed.nominal_inner_void_clearance_mm > inscribed_only.nominal_inner_void_clearance_mm + min_apex_gain
    if cell_size == "10":
        assert smoothed.unsupported_fiber_area_mm2 == pytest.approx(0.0, abs=1e-6)
        assert smoothed.min_fiber_edge_support_margin_mm is not None
        assert smoothed.min_fiber_edge_support_margin_mm > 0.0

    min_x, min_y, max_x, max_y = plan.course_bounds_mm
    for path in smoothed.paths_xy:
        assert np.all(np.isfinite(path))
        assert float(np.min(path[:, 0])) >= min_x - 1e-6
        assert float(np.max(path[:, 0])) <= max_x + 1e-6
        assert float(np.min(path[:, 1])) >= min_y - 1e-6
        assert float(np.max(path[:, 1])) <= max_y + 1e-6
        assert LineString(path).is_simple
        # Sharp 60 deg corner replaced by smooth circular arc samples.
        assert _max_turn_angle_deg(path) < 6.0

    # No two distinct fiber courses may come closer than the physical deposited fiber width (1.5 mm).
    for i in range(len(smoothed.paths_xy)):
        for j in range(i + 1, len(smoothed.paths_xy)):
            dist = _min_distance_between_polylines(smoothed.paths_xy[i], smoothed.paths_xy[j])
            assert dist >= DEFAULT_FIBER_DEPOSITED_WIDTH_MM + DEFAULT_FIBER_PAIR_CLEARANCE_MM - 0.01, (
                f"courses {i} and {j} came too close: {dist:.4f} mm"
            )


def test_plan_a_clamps_horizontal_offset_to_preserve_pair_spacing():
    cfg = planar_lattice_config_payload(
        _base_params(
            double_wall_overlap_enabled="true",
            double_wall_overlap_mm="0.20",
            fiber_corner_outward_offset_mm="0.65",
        )
    )
    spec = load_conformal_lattice_spec(cfg)
    plan = build_continuous_course_plan(spec)
    smoothed = build_fiber_smoothed_course_plan(
        plan,
        horizontal_outward_offset_mm=0.65,
        diagonal_outward_offset_mm=0.25,
        corner_radius_mm=3.0,
    )

    # course_pitch_width = 1.80 mm, W_F = 1.50 mm, clearance = 0.10 mm
    # -> max safe h_h = (1.80 - 1.60) / 2 = 0.10 mm, while diagonal offset keeps 0.25 mm.
    assert smoothed.effective_horizontal_offset_mm == pytest.approx(0.10, abs=1e-6)
    assert smoothed.effective_diagonal_offset_mm == pytest.approx(0.25, abs=1e-6)
    assert smoothed.min_pair_center_spacing_mm == pytest.approx(1.60, abs=1e-6)
    assert smoothed.fiber_pair_overlap_area_mm2 == pytest.approx(0.0, abs=1e-6)
    assert smoothed.max_fiber_overlap_width_mm == pytest.approx(0.0, abs=1e-6)
    for i in range(len(smoothed.paths_xy)):
        for j in range(i + 1, len(smoothed.paths_xy)):
            assert _min_distance_between_polylines(smoothed.paths_xy[i], smoothed.paths_xy[j]) >= 1.59


def test_contracts_reject_invalid_fiber_corner_smoothing_values():
    cfg = planar_lattice_config_payload(_base_params())
    bad_offset = json.loads(json.dumps(cfg))
    bad_offset["lattice"]["fiber_corner_outward_offset_mm"] = 0.8
    with pytest.raises(ValueError, match="fiber_corner_outward_offset_mm"):
        load_conformal_lattice_spec(bad_offset)

    bad_radius = json.loads(json.dumps(cfg))
    bad_radius["lattice"]["fiber_corner_radius_mm"] = 10.0
    with pytest.raises(ValueError, match="fiber_corner_radius_mm"):
        load_conformal_lattice_spec(bad_radius)

    # P2-13.1: smoothing enabled with zero radius must be rejected (would sharpen corners to >60 deg).
    zero_radius = json.loads(json.dumps(cfg))
    zero_radius["lattice"]["fiber_corner_smoothing_enabled"] = True
    zero_radius["lattice"]["fiber_corner_radius_mm"] = 0.0
    with pytest.raises(ValueError, match="fiber_corner_radius_mm"):
        load_conformal_lattice_spec(zero_radius)

    # Minimum bending radius must exceed half deposited width (0.75 mm for W_F=1.5 mm).
    bad_min_r = json.loads(json.dumps(cfg))
    bad_min_r["lattice"]["fiber_corner_min_radius_mm"] = 0.70
    with pytest.raises(ValueError, match="fiber_corner_min_radius_mm"):
        load_conformal_lattice_spec(bad_min_r)


def test_stage1_reversal_symmetry_and_min_bending_radius_violation_reporting():
    """T06/T07/T08: reversal invariance (Hausdorff == 0) + boundary short-edge min radius diagnostics."""
    # T08: Reversing every input polyline must yield identical geometry even under tight small-cell / large-R budgets.
    for cell_size, radius in [("10", 8.0), ("5", 3.5), ("5", 8.0)]:
        cfg = planar_lattice_config_payload(_base_params(base_cell_size_mm=cell_size))
        spec = load_conformal_lattice_spec(cfg)
        plan = build_continuous_course_plan(spec)
        rev_plan = ContinuousCoursePlan(
            paths_xy=tuple(p[::-1].copy() for p in plan.paths_xy),
            course_bounds_mm=plan.course_bounds_mm,
            pore_clip_bounds_mm=plan.pore_clip_bounds_mm,
            parent_bounds_mm=plan.parent_bounds_mm,
            lattice_anchor_mm=plan.lattice_anchor_mm,
            edge_length_mm=plan.edge_length_mm,
            row_pitch_mm=plan.row_pitch_mm,
            column_pitch_mm=plan.column_pitch_mm,
            course_pitch_width_mm=plan.course_pitch_width_mm,
            double_wall_overlap_enabled=plan.double_wall_overlap_enabled,
            double_wall_overlap_mm=plan.double_wall_overlap_mm,
            outer_frame_overlap_auto_fit=plan.outer_frame_overlap_auto_fit,
            outer_frame_overlap_mm=plan.outer_frame_overlap_mm,
            actual_outer_frame_overlap_mm=plan.actual_outer_frame_overlap_mm,
        )
        fwd = build_fiber_smoothed_course_plan(
            plan,
            horizontal_outward_offset_mm=0.10,
            diagonal_outward_offset_mm=0.25,
            corner_radius_mm=radius,
            compute_band_diagnostics=False,
        )
        rev = build_fiber_smoothed_course_plan(
            rev_plan,
            horizontal_outward_offset_mm=0.10,
            diagonal_outward_offset_mm=0.25,
            corner_radius_mm=radius,
            compute_band_diagnostics=False,
        )
        max_hausdorff = max(
            float(LineString(a).hausdorff_distance(LineString(b)))
            for a, b in zip(fwd.paths_xy, rev.paths_xy, strict=True)
        )
        assert max_hausdorff < 1e-7, f"direction bias detected for cell={cell_size}, R={radius}: {max_hausdorff}"

    # T07: Boundary truncation producing sub-R_min corners is explicitly reported (and fails in strict mode).
    cfg_trunc = planar_lattice_config_payload(
        _base_params(part_length_mm="111.25", continuous_course_phase="centered")
    )
    spec_trunc = load_conformal_lattice_spec(cfg_trunc)
    plan_trunc = build_continuous_course_plan(spec_trunc)
    sm_trunc = build_fiber_smoothed_course_plan(
        plan_trunc,
        horizontal_outward_offset_mm=0.10,
        diagonal_outward_offset_mm=0.25,
        corner_radius_mm=3.0,
        min_bending_radius_mm=1.0,
        compute_band_diagnostics=False,
    )
    assert len(sm_trunc.min_radius_violations) > 0
    assert all(v["actual_radius_mm"] < 1.0 for v in sm_trunc.min_radius_violations)
    assert all(len(v["xy_mm"]) == 2 and v["reason"] for v in sm_trunc.min_radius_violations)
    with pytest.raises(ValueError, match="最小弯曲半径"):
        build_fiber_smoothed_course_plan(
            plan_trunc,
            horizontal_outward_offset_mm=0.10,
            diagonal_outward_offset_mm=0.25,
            corner_radius_mm=3.0,
            min_bending_radius_mm=1.0,
            strict_min_radius=True,
            compute_band_diagnostics=False,
        )

    # P2-13.5: Extreme double_wall_overlap_mm (1.2 -> pitch 0.8 < W_F=1.5) flags pair_spacing_feasible=False.
    cfg_tight = planar_lattice_config_payload(_base_params(double_wall_overlap_mm="1.20"))
    spec_tight = load_conformal_lattice_spec(cfg_tight)
    plan_tight = build_continuous_course_plan(spec_tight)
    sm_tight = build_fiber_smoothed_course_plan(plan_tight, corner_radius_mm=3.0, compute_band_diagnostics=True)
    assert sm_tight.pair_spacing_feasible is False
    assert sm_tight.effective_horizontal_offset_mm == pytest.approx(0.0)
    assert sm_tight.fiber_pair_overlap_area_mm2 > 50.0
    assert sm_tight.max_fiber_overlap_width_mm == pytest.approx(0.70, abs=0.02)
    with pytest.raises(ValueError, match="双壁原始中心距"):
        build_fiber_smoothed_course_plan(plan_tight, corner_radius_mm=3.0, strict_pair_spacing=True)


def test_stage1_dynamic_extrusion_volume_conservation_uncovered_split_and_step_convergence(monkeypatch):
    """T01/T02/T03/T09/T15/T17/T18: exact fiber volume conservation, true uncovered split, and step convergence."""
    import kuka_slicer.conformal_lattice.dynamic_extrusion as dyn_mod
    cfg = planar_lattice_config_payload(
        _base_params(
            resin_staggered_seam_enabled="true",
            resin_staggered_seam_offset_mm="0.25",
        )
    )
    spec = load_conformal_lattice_spec(cfg)
    plan = build_continuous_course_plan(spec)
    surface = height_field_from_spec(spec)
    alpha = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    base_z = np.array([0.5, 1.0, 1.5], dtype=np.float64)
    L, W = 150.0, 60.0
    perim = np.array([[2.0, 2.0], [L - 2.0, 2.0], [L - 2.0, W - 2.0], [2.0, W - 2.0], [2.0, 2.0]], dtype=np.float64)

    # Verify both odd and even 3B staggered resin layers over smoothed Plan A v2 fibers (T09).
    sm_safe = build_fiber_smoothed_course_plan(
        plan,
        horizontal_outward_offset_mm=0.10,
        diagonal_outward_offset_mm=0.25,
        corner_radius_mm=3.0,
        resin_staggered_seam_enabled=True,
        resin_staggered_seam_offset_mm=0.25,
        part_size_mm=(L, W),
    )
    assert sm_safe.even_layer_unsupported_area_mm2 == pytest.approx(0.0, abs=1e-6)
    assert sm_safe.odd_layer_unsupported_area_mm2 == pytest.approx(0.0, abs=1e-6)
    assert sm_safe.support_coverage_ratio == pytest.approx(1.0, abs=1e-6)
    f_safe_3d = [np.column_stack((p, np.full(len(p), 1.2))) for p in sm_safe.paths_xy]
    f_safe_len = sum(float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) for p in f_safe_3d)

    for layer_parity in (0, 1):
        items = build_resin_staggered_course_xy(plan, layer_index=layer_parity, seam_offset_mm=0.25)
        r_paths = [np.column_stack((perim, np.full(len(perim), 1.5)))] + [
            np.column_stack((pts, np.full(len(pts), 1.5))) for pts, _ in items
        ]
        r_roles = ["outer_contour"] + ["infill"] * len(items)
        r_scales = [None] + [sc for _, sc in items]

        # T17/T18: test multiple resin integration step sizes for convergence & zero double-deduction.
        ded_by_step = []
        for step_mm in (1.0, 0.5, 0.25):
            monkeypatch.setattr(dyn_mod, "_MAX_INTEGRATION_STEP_MM", step_mm)
            dyn_cfg = DynamicResinExtrusionConfig(
                nominal_resin_layer_height_mm=0.5,
                nominal_resin_line_width_mm=2.0,
                previous_resin_line_width_mm=2.0,
                nominal_resin_e_per_mm=1.0 / (math.pi * 0.875**2),
                fiber_enabled=True,
                fiber_layer_indices=(1,),
                fiber_line_width_mm=1.5,
                fiber_layer_height_mm=0.2,
                fiber_filament_diameter_mm=0.6,
                fiber_extrusion_scale=1.0,
            )
            _, stats = compute_layer_dynamic_resin_profiles(
                r_paths,
                layer_index=2,
                roles=r_roles,
                surface=surface,
                alpha_by_layer=alpha,
                base_z_by_layer_mm=base_z,
                config=dyn_cfg,
                prev_fiber_paths=f_safe_3d,
                segment_width_scales_per_path=r_scales,
            )
            theo_v = dyn_cfg.fiber_solid_area_mm2 * f_safe_len
            ded_v = sum(float(s["fiber_deducted_volume_mm3"]) for s in stats)
            uncov_v = float(stats[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
            ratio = ded_v / theo_v
            assert 0.995 <= ratio <= 1.0005, f"parity={layer_parity}, step={step_mm}, ratio={ratio}"
            assert uncov_v < 1e-3
            ded_by_step.append(ded_v)
        assert max(ded_by_step) - min(ded_by_step) < 0.15
    monkeypatch.setattr(dyn_mod, "_MAX_INTEGRATION_STEP_MM", 1.0)

    # T03: Extreme R=8.0 creates genuinely hanging fiber over pores -> must NOT be fictitiously deducted.
    sm_hang = build_fiber_smoothed_course_plan(
        plan,
        horizontal_outward_offset_mm=0.10,
        diagonal_outward_offset_mm=0.25,
        corner_radius_mm=8.0,
        resin_staggered_seam_enabled=True,
        resin_staggered_seam_offset_mm=0.25,
        part_size_mm=(L, W),
    )
    assert sm_hang.unsupported_fiber_area_mm2 > 20.0
    assert sm_hang.unsupported_fiber_length_mm > 50.0
    assert sm_hang.min_fiber_edge_support_margin_mm is not None and sm_hang.min_fiber_edge_support_margin_mm < -0.2
    f_hang_3d = [np.column_stack((p, np.full(len(p), 1.2))) for p in sm_hang.paths_xy]
    f_hang_len = sum(float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) for p in f_hang_3d)
    odd_items = build_resin_staggered_course_xy(plan, layer_index=1, seam_offset_mm=0.25)
    r_paths_o = [np.column_stack((perim, np.full(len(perim), 1.5)))] + [
        np.column_stack((pts, np.full(len(pts), 1.5))) for pts, _ in odd_items
    ]
    r_roles_o = ["outer_contour"] + ["infill"] * len(odd_items)
    r_scales_o = [None] + [sc for _, sc in odd_items]
    dyn_cfg_h = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0 / (math.pi * 0.875**2),
        fiber_enabled=True,
        fiber_layer_indices=(1,),
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.2,
        fiber_filament_diameter_mm=0.6,
        fiber_extrusion_scale=1.0,
    )
    _, stats_h = compute_layer_dynamic_resin_profiles(
        r_paths_o,
        layer_index=2,
        roles=r_roles_o,
        surface=surface,
        alpha_by_layer=alpha,
        base_z_by_layer_mm=base_z,
        config=dyn_cfg_h,
        prev_fiber_paths=f_hang_3d,
        segment_width_scales_per_path=r_scales_o,
    )
    theo_h = dyn_cfg_h.fiber_solid_area_mm2 * f_hang_len
    ded_h = sum(float(s["fiber_deducted_volume_mm3"]) for s in stats_h)
    uncov_h = float(stats_h[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
    assert uncov_h > 4.0
    assert (ded_h + uncov_h) == pytest.approx(theo_h, rel=2e-3)
    assert ded_h / theo_h < 0.985

    # T15: Changing fiber_line_width_mm propagates to both geometric pair-spacing clamp and dynamic volume model.
    _ensure_offline_planner_on_path()
    from external_npz_preprocessor.process_params import FiberProcessParams, ProcessParams, ResinProcessParams

    cfg_sm = planar_lattice_config_payload(
        _base_params(
            part_height_mm="2.5",
            fiber_corner_smoothing_enabled="true",
            fiber_corner_horizontal_outward_offset_mm="0.25",
            fiber_corner_diagonal_outward_offset_mm="0.25",
            fiber_corner_radius_mm="3.0",
        )
    )
    spec_sm = load_conformal_lattice_spec(cfg_sm)
    core_base = ProcessParams(
        resin=ResinProcessParams(layer_height_mm=0.5),
        fiber=FiberProcessParams(layer_height_mm=0.1),
    )
    job_15, run_15, _, _ = prepare_material_source(
        spec_sm,
        core_base,
        {"conformal_fiber_enabled": ["true"], "conformal_fiber_line_width_mm": ["1.5"]},
    )
    job_12, run_12, _, _ = prepare_material_source(
        spec_sm,
        core_base,
        {"conformal_fiber_enabled": ["true"], "conformal_fiber_line_width_mm": ["1.2"]},
    )
    assert run_15.fiber_smoothed_course_plan is not None and run_12.fiber_smoothed_course_plan is not None
    # W_F=1.5 + 0.1 -> max h_h = 0.10; W_F=1.2 + 0.1 -> max h_h = 0.25.
    assert run_15.fiber_smoothed_course_plan.effective_horizontal_offset_mm == pytest.approx(0.10, abs=1e-6)
    assert run_12.fiber_smoothed_course_plan.effective_horizontal_offset_mm == pytest.approx(0.25, abs=1e-6)
    assert job_15.meta["extrusion_compensation"]["fiber_line_width_mm"] == pytest.approx(1.5)
    assert job_12.meta["extrusion_compensation"]["fiber_line_width_mm"] == pytest.approx(1.2)
    # T01: Smoothing ON vs OFF total resin E delta matches theoretical fiber volume change.
    cfg_off = planar_lattice_config_payload(
        _base_params(part_height_mm="2.5", fiber_corner_smoothing_enabled="false")
    )
    spec_off = load_conformal_lattice_spec(cfg_off)
    job_off, _, _, _ = prepare_material_source(
        spec_off,
        core_base,
        {"conformal_fiber_enabled": ["true"], "conformal_fiber_line_width_mm": ["1.5"]},
    )
    dyn_on = job_15.meta["extrusion_compensation"]
    dyn_off = job_off.meta["extrusion_compensation"]
    assert 0.995 <= float(dyn_on["fiber_volume_conservation_ratio"]) <= 1.0005
    assert 0.995 <= float(dyn_off["fiber_volume_conservation_ratio"]) <= 1.0005
    theo_f_vol_delta = float(dyn_off["total_theoretical_fiber_volume_mm3"]) - float(
        dyn_on["total_theoretical_fiber_volume_mm3"]
    )
    expected_e_delta = theo_f_vol_delta / (math.pi * 0.875**2)
    actual_e_delta = float(dyn_on["total_resin_e_mm"]) - float(dyn_off["total_resin_e_mm"])
    assert abs(actual_e_delta - expected_e_delta) < 1.5


def test_resin_paths_stay_unchanged_and_fiber_uses_shape_preserving_polyline_with_corner_slowdown(tmp_path):
    _ensure_offline_planner_on_path()
    from external_npz_preprocessor.export_runner import convert_source_job
    from external_npz_preprocessor.process_params import (
        CoreExportParams,
        FiberProcessParams,
        ProcessParams,
        ResinProcessParams,
    )
    from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob, TravelPath

    params_on = _base_params(
        part_height_mm="2.5",
        resin_staggered_seam_enabled="false",
        fiber_corner_smoothing_enabled="true",
        fiber_corner_outward_offset_mm="0.35",
        fiber_corner_radius_mm="3.50",
    )
    params_off = _base_params(
        part_height_mm="2.5",
        resin_staggered_seam_enabled="false",
        fiber_corner_smoothing_enabled="false",
    )
    cfg_on = planar_lattice_config_payload(params_on)
    cfg_off = planar_lattice_config_payload(params_off)
    spec_on = load_conformal_lattice_spec(cfg_on)
    spec_off = load_conformal_lattice_spec(cfg_off)

    core_slow_on = ProcessParams(
        resin=ResinProcessParams(layer_height_mm=0.5, feed_mm_s=10.0, first_layer_feed_mm_s=10.0),
        fiber=FiberProcessParams(
            layer_height_mm=0.1,
            feed_mm_s=10.0,
            first_layer_feed_mm_s=10.0,
            corner_slowdown_enabled=True,
            corner_min_speed_ratio=0.35,
            lead_in_enabled=False,
        ),
        primeline_enabled=False,
        export=CoreExportParams(
            fiber_x_print_compensation_mm=0.0,
            fiber_y_print_compensation_mm=0.0,
            fiber_z_print_compensation_mm=0.0,
            resin_z_print_compensation_mm=0.0,
        ),
    )
    core_slow_off = ProcessParams(
        resin=core_slow_on.resin,
        fiber=FiberProcessParams(
            layer_height_mm=0.1,
            feed_mm_s=10.0,
            first_layer_feed_mm_s=10.0,
            corner_slowdown_enabled=False,
            corner_min_speed_ratio=0.35,
            lead_in_enabled=False,
        ),
        primeline_enabled=False,
        export=core_slow_on.export,
    )

    job_on, run_on, _, fr_on = prepare_material_source(spec_on, core_slow_on, {"conformal_fiber_enabled": ["true"]})
    job_off, run_off, _, _ = prepare_material_source(spec_off, core_slow_on, {"conformal_fiber_enabled": ["true"]})

    assert run_on.fiber_smoothed_course_plan is not None
    assert fr_on.report["fiber_corner_smoothing"]["enabled"] is True
    # Fiber role stays invariant for downstream consumers while Core B-spline override is bypassed.
    assert job_on.meta["continuous_deposition_roles"]["F"] == []
    assert all(
        role == "conformal_continuous_course_fragment"
        for roles in job_on.meta["path_roles"]["F"].values()
        for role in roles
    )

    # Resin paths remain bit-exact when only fiber corner smoothing toggles.
    resin_on_l0 = next(g for g in job_on.material_paths if g.material == "R" and g.layer_index == 0)
    resin_off_l0 = next(g for g in job_off.material_paths if g.material == "R" and g.layer_index == 0)
    assert len(resin_on_l0.paths) == len(resin_off_l0.paths)
    for p_on, p_off in zip(resin_on_l0.paths, resin_off_l0.paths, strict=True):
        np.testing.assert_allclose(p_on, p_off, atol=1e-9)

    # Material estimate stays consistent with smoothed fiber plan.
    est_on = estimate_material(cfg_on, fiber_enabled=True, core_params=core_slow_on)
    assert est_on["F"]["path_length_mm"] == pytest.approx(fr_on.report["total_fiber_length_mm"], rel=1e-3)

    # Convert ExternalSourceJob -> preprocessor SourceJob and run Core export with slowdown on vs off.
    def _to_preproc_job(ext_job) -> SourceJob:
        by_layer: dict[int, dict[str, list]] = {}
        for group in ext_job.material_paths:
            slot = by_layer.setdefault(int(group.layer_index), {"R": [], "F": [], "T": []})
            profiles = group.extrusion or [None] * len(group.paths)
            for order, (pts, prof) in enumerate(zip(group.paths, profiles)):
                slot[group.material].append(MaterialPath(group.material, order, pts, extrusion=prof))
        for group in ext_job.travel_paths:
            slot = by_layer.setdefault(int(group.layer_index), {"R": [], "F": [], "T": []})
            for order, pts in enumerate(group.paths):
                slot["T"].append(TravelPath(order, pts))
        layers = [
            LayerPaths(idx, slot["R"], slot["F"], slot["T"])
            for idx, slot in sorted(by_layer.items())
        ]
        return SourceJob(meta=dict(ext_job.meta), layers=layers)

    preproc_job = _to_preproc_job(job_on)
    cal = tmp_path / "head_offsets.json"
    cal.write_text('{"resin": {}, "fiber": {}}', encoding="utf-8")

    out_slow = tmp_path / "planar_slow_on.npz"
    out_noslow = tmp_path / "planar_slow_off.npz"
    convert_source_job(
        preproc_job,
        source_path=tmp_path / "src.npz",
        output_path=out_slow,
        params=core_slow_on,
        calibration_path=cal,
    )
    convert_source_job(
        preproc_job,
        source_path=tmp_path / "src.npz",
        output_path=out_noslow,
        params=core_slow_off,
        calibration_path=cal,
    )

    def _fiber_cruise_and_corner_speeds(npz_path: Path) -> tuple[float, float, float, float, dict]:
        with np.load(npz_path, allow_pickle=False) as d:
            manifest = json.loads(str(d["core_injection_manifest"].item()))
            keys = [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in d["move_type_vocab_keys"]]
            vals = [int(v) for v in d["move_type_vocab_vals"]]
            vocab = dict(zip(keys, vals))
            # Core routes smoothed FIBER_PRINT through shape-preserving POLYLINE (move_type == "PRINT").
            print_code = vocab["PRINT"]
            assert "PRINT_FIT" not in {
                k for k, v in vocab.items()
                if np.any((d["tool_id"] == 1) & (d["move_type"] == v) & (d["event_flag"] == 0))
            }
            mask = (d["tool_id"] == 1) & (d["move_type"] == print_code) & (d["event_flag"] == 0)
            all_pids = np.unique(d["path_id"][mask])
            assert len(all_pids) >= 2
            dt = 0.004
            # T11/T12: Verify EVERY fiber path's contiguous print stroke has smooth 4 ms speed & bounded accel.
            max_dv_all = 0.0
            max_acc_all = 0.0
            for apid in all_pids:
                a_idx = np.flatnonzero(mask & (d["path_id"] == apid))
                gaps = np.flatnonzero(np.diff(a_idx) > 1)
                main_sg = max(np.split(a_idx, gaps + 1), key=len)
                a_xyz = np.column_stack((d["x"][main_sg], d["y"][main_sg], d["z"][main_sg])).astype(np.float64)
                a_ds = np.linalg.norm(np.diff(a_xyz, axis=0), axis=1)
                a_mv = np.flatnonzero(a_ds > 1e-6)
                if len(a_mv) < 20:
                    continue
                a_v = a_ds[a_mv[0] : a_mv[-1] + 1] / dt
                a_dv = float(np.max(np.abs(np.diff(a_v))))
                a_acc = a_dv / dt
                max_dv_all = max(max_dv_all, a_dv)
                max_acc_all = max(max_acc_all, a_acc)

            # Inspect the first continuous fiber path (interior away from start/end 2 s ramps).
            pid = int(all_pids[0])
            pm = mask & (d["path_id"] == pid)
            xyz = np.column_stack((d["x"][pm], d["y"][pm], d["z"][pm]))
            e = np.asarray(d["e"][pm], dtype=np.float64)
            ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            de = np.diff(e)
            speeds = ds / dt
            # Isolate active motion frames (excluding stationary CUT hold rows)
            # and trim 2.4 s (600 frames) from both ends to skip start/stop ramps.
            moving_idx = np.flatnonzero(ds > 1e-6)
            assert len(moving_idx) > 1500
            m_start = int(moving_idx[0]) + 600
            m_end = int(moving_idx[-1]) - 600
            interior = speeds[m_start:m_end]
            assert len(interior) > 200
            interior_de = de[m_start:m_end]
            interior_ds = ds[m_start:m_end]
            step_de_ds_err = float(np.max(np.abs(interior_de / interior_ds - 1.0)))
            cum_de_ds_err = abs(float(np.sum(interior_de)) / float(np.sum(interior_ds)) - 1.0)
            de_ds_err = (step_de_ds_err, cum_de_ds_err)
            # Measure max XY geometric deviation from the authored smoothed fiber polyline.
            src_fiber_l1 = next(g for g in job_on.material_paths if g.material == "F").paths[0][:, :2]
            shift_xy = np.array([core_slow_on.start_x_mm, core_slow_on.start_y_mm], dtype=np.float64)
            # job_on resin min XY is (0, 0), so Core translates by (+start_x, +start_y).
            authored_line = LineString(src_fiber_l1 + shift_xy)
            from shapely.geometry import Point as _Pt

            sample_stride = max(1, len(xyz) // 200)
            max_xy_dev = max(authored_line.distance(_Pt(float(p[0]), float(p[1]))) for p in xyz[::sample_stride])
            return (
                float(np.percentile(interior, 95)),
                float(np.min(interior)),
                de_ds_err,
                max_xy_dev,
                manifest,
                max_dv_all,
                max_acc_all,
            )

    cruise_slow, min_slow, de_ds_err_slow, max_xy_dev_slow, manifest_slow, max_dv_slow, max_acc_slow = (
        _fiber_cruise_and_corner_speeds(out_slow)
    )
    cruise_noslow, min_noslow, de_ds_err_noslow, max_xy_dev_noslow, manifest_noslow, _, _ = (
        _fiber_cruise_and_corner_speeds(out_noslow)
    )

    # T11/T12: Continuous nodal speed planning keeps 4 ms frame jumps bounded across ALL fiber paths.
    assert max_dv_slow <= 0.088, f"4 ms velocity step jump too large: {max_dv_slow:.4f} mm/s"
    assert max_acc_slow <= 22.0, f"4 ms discrete acceleration too large: {max_acc_slow:.2f} mm/s^2"

    # Core shape-preserving POLYLINE keeps 4 ms sampled trajectory faithful to upstream smoothed arcs.
    assert max_xy_dev_slow < 0.02
    assert max_xy_dev_noslow < 0.02

    # Planar honeycomb corners (constant ABC=0) genuinely decelerate near 3.5 mm/s when slowdown is on.
    assert cruise_slow > 9.0
    assert min_slow < 4.5
    # Without slowdown, planar honeycomb stays at constant ~10 mm/s through corners.
    assert cruise_noslow > 9.5
    assert min_noslow > 9.0
    # Unit arc-length fiber extrusion dE/ds stays strictly conserved at 1.0
    # (allow float32 XYZ quantization over 0.014 mm slowed steps; cumulative exact).
    assert de_ds_err_slow[0] < 5e-3
    assert de_ds_err_slow[1] < 5e-4
    assert de_ds_err_noslow[0] < 5e-3
    assert de_ds_err_noslow[1] < 5e-4
    assert manifest_slow["base_parameters"]["fiber_corner_slowdown"]["enabled"] is True
    assert manifest_slow["base_parameters"]["fiber_corner_slowdown"]["min_speed_ratio"] == pytest.approx(0.35)
    assert "fiber_corner_slowdown" not in manifest_noslow["base_parameters"]


def test_ui_html_preview_and_core_params_default_on_for_fiber_smoothing_and_slowdown():
    _ensure_offline_planner_on_path()
    import external_npz_preprocessor.cli as cli
    import external_npz_preprocessor.param_config as param_config
    import external_npz_preprocessor.process_params as pp_mod

    html = _index_html()
    assert "{{" not in html and "}}" not in html
    assert 'id="fiber_corner_smoothing_enabled" type="checkbox" checked' in html
    assert 'id="fiber_corner_horizontal_outward_offset_mm"' in html
    assert 'id="fiber_corner_diagonal_outward_offset_mm"' in html
    assert 'id="fiber_corner_outward_offset_mm"' in html
    assert 'id="fiber_corner_radius_mm" type="number" min="1.0"' in html
    assert "fiber_corner_smoothing_enabled: true" in html
    assert "外偏圆弧平滑：" in html
    assert "Core 几何保形：" in html
    assert "Core 曲率降速：" in html
    assert "外圈送丝补偿：" in html
    assert 'id="coreFiberCornerSlowdown" type="checkbox" checked' in html
    assert 'id="coreFiberCornerMinSpeedRatio"' in html

    # Default persisted print_params.json enables fiber corner slowdown.
    saved = _load_core_print_params()
    assert saved.fiber.corner_slowdown_enabled is True
    assert saved.fiber.corner_min_speed_ratio == pytest.approx(0.35)

    # WebUI parser + CLI + legacy JSON fallback.
    parsed = _parse_core_process_params(
        {
            "core_fiber_corner_slowdown": ["false"],
            "core_fiber_corner_min_speed_ratio": ["0.45"],
        },
        pp_mod,
    )
    assert parsed.fiber.corner_slowdown_enabled is False
    assert parsed.fiber.corner_min_speed_ratio == pytest.approx(0.45)

    cli_default = cli.params_from_args(cli.build_parser().parse_args(["--source", "in.npz"]))
    assert cli_default.fiber.corner_slowdown_enabled is True
    assert cli_default.fiber.corner_min_speed_ratio == pytest.approx(0.35)

    cli_custom = cli.params_from_args(
        cli.build_parser().parse_args(
            ["--source", "in.npz", "--no-fiber-corner-slowdown", "--fiber-corner-min-speed-ratio", "0.5"]
        )
    )
    assert cli_custom.fiber.corner_slowdown_enabled is False
    assert cli_custom.fiber.corner_min_speed_ratio == pytest.approx(0.5)

    legacy = param_config.process_params_from_dict({"fiber": {"feed_mm_s": 12.0}})
    assert legacy.fiber.corner_slowdown_enabled is True
    assert legacy.fiber.corner_min_speed_ratio == pytest.approx(0.35)

    # Live honeycomb design preview renders smoothed arcs on fiber while preserving resin paths.
    preview_payload = _build_conformal_design_preview_payload(_base_params(), fiber_enabled=True)
    summary = preview_payload["summary"]
    assert summary["fiber_corner_smoothing_enabled"] is True
    assert summary["fiber_corner_smoothing"]["corner_count"] > 0
    assert summary["fiber_corner_smoothing"]["min_applied_radius_mm"] > 1.0
    fiber_layer = next(layer for layer in preview_payload["preview"]["layers"] if layer["fiber_paths"])
    # Smoothed fiber arcs contain substantially more points than raw corner polylines.
    first_fiber = np.asarray(fiber_layer["fiber_paths"][0], dtype=np.float64)
    assert len(first_fiber) > 40
    assert _max_turn_angle_deg(first_fiber[:, :2]) < 6.0


def test_curved_double_sine_pipeline_embeds_smoothed_fiber_smoothly():
    """T10: 3-D curved embedding + normal offset spatial curvature diagnostics."""
    cfg = conformal_lattice_config_payload(_base_params())
    spec = load_conformal_lattice_spec(cfg)
    run = run_conformal_lattice_pipeline(
        spec,
        physical_layer_height_mm=0.5,
        fiber_layer_height_mm=0.2,
    )
    assert run.fiber_smoothed_course_plan is not None
    assert len(run.fiber_course_paths_by_layer) == len(run.continuous_course_paths_by_layer)
    mid_layer = run.fiber_course_paths_by_layer[len(run.fiber_course_paths_by_layer) // 2]
    for xyz, normals in mid_layer:
        assert xyz.shape[1] == 3
        assert normals.shape == xyz.shape
        assert np.all(np.isfinite(xyz))
        assert np.all(np.isfinite(normals))
        assert _max_turn_angle_deg(xyz[:, :2]) < 6.0

    # T10: Verify 3-D spatial curvature diagnostics distinguish normal & geodesic components and satisfy R_min.
    sp = run.fiber_smoothed_course_plan.spatial_curvature_diagnostics
    assert sp is not None
    assert sp["fiber_normal_offset_mm"] == pytest.approx(0.2)
    assert sp["min_xy_radius_mm"] == pytest.approx(3.0, abs=0.05)
    assert sp["min_geodesic_radius_mm"] is not None and sp["min_geodesic_radius_mm"] > 1.5
    assert sp["min_spatial_radius_mm"] is not None and sp["min_spatial_radius_mm"] > 1.5
    assert sp["max_normal_curvature_inv_mm"] > 1e-4
    assert sp["max_geodesic_curvature_inv_mm"] > 0.1
    assert sp["max_spatial_curvature_inv_mm"] >= sp["max_geodesic_curvature_inv_mm"] - 1e-9
    assert sp["spatial_min_radius_satisfied"] is True
    assert sp["worst_spatial_curvature_xyz"] is not None and len(sp["worst_spatial_curvature_xyz"]) == 3


def test_stage3_design_preview_fiber_normal_offset_matches_source_job():
    """T16: Design preview applies P_F = P_R + h_F * n matching the authoritative source job."""
    _ensure_offline_planner_on_path()
    from external_npz_preprocessor.process_params import FiberProcessParams, ProcessParams, ResinProcessParams

    params = _base_params(part_height_mm="7.0", amplitude_mm="1.5")
    core = ProcessParams(
        resin=ResinProcessParams(layer_height_mm=0.5),
        fiber=FiberProcessParams(layer_height_mm=0.25),
    )
    preview_payload = _build_conformal_design_preview_payload(params, core_params=core, fiber_enabled=True)
    spec = load_conformal_lattice_spec(conformal_lattice_config_payload(params))
    source_job, _, _, _ = prepare_material_source(spec, core, {"conformal_fiber_enabled": ["true"]})

    # Compare the highest-curvature curved fiber layer (alpha > 0) where surface normal is tilted.
    src_fiber_groups = {int(g.layer_index): g for g in source_job.material_paths if g.material == "F"}
    curved_preview_layers = [
        layer
        for layer in preview_payload["preview"]["layers"]
        if layer["fiber_paths"] and float(layer["alpha"]) > 0.5 and int(layer["index"]) in src_fiber_groups
    ]
    assert curved_preview_layers, "expected at least one curved fiber layer in design preview"
    target_layer = curved_preview_layers[0]
    layer_idx = int(target_layer["index"])
    a_val = float(target_layer["alpha"])
    surface = height_field_from_spec(spec)

    # Check that preview fiber points are lifted along surface normal (including non-zero lateral XY shift
    # on sloped regions AND Z > resin surface Z by h_F * n_z), matching source_job fiber points closely.
    prev_pts = np.vstack([np.asarray(fp, dtype=np.float64) for fp in target_layer["fiber_paths"]])
    src_pts = np.vstack([np.asarray(p, dtype=np.float64)[:, :3] for p in src_fiber_groups[layer_idx].paths])
    # Preview uses coarser curved subdivision (4.0 mm) than source (1.5 mm), so verify both:
    # 1. Exact normal lift over the resin surface (no longer sitting on raw resin Z).
    # 2. Nearest-point 3D distance from source fiber points to preview fiber segments is tiny (< 0.08 mm).
    resin_pts = np.vstack(
        [np.asarray(rp["points"], dtype=np.float64) for rp in target_layer["resin_paths"] if rp["role"] == "infill"]
    )
    # Estimate base_z from resin surface at preview fiber XY.
    h_r = np.asarray(surface.height(resin_pts[:, 0], resin_pts[:, 1]), dtype=np.float64)
    bz_est = float(np.median(resin_pts[:, 2] - a_val * (h_r - surface.z_reference_mm)))
    h_f_xy = np.asarray(surface.height(prev_pts[:, 0], prev_pts[:, 1]), dtype=np.float64)
    resin_z_at_f_xy = bz_est + a_val * (h_f_xy - surface.z_reference_mm)
    dz_above_resin = prev_pts[:, 2] - resin_z_at_f_xy
    # Every preview fiber point must sit genuinely above the resin surface (~0.25 mm), never at 0.0 mm.
    assert float(np.median(dz_above_resin)) == pytest.approx(0.25, abs=0.02)
    assert float(np.min(dz_above_resin)) > 0.20

    # Verify mean Z and bounding box match authoritative source_job fiber layer (normal-offset parity).
    assert float(np.mean(prev_pts[:, 2])) == pytest.approx(float(np.mean(src_pts[:, 2])), abs=0.03)
    assert float(np.max(prev_pts[:, 2])) == pytest.approx(float(np.max(src_pts[:, 2])), abs=0.04)
    assert float(np.min(prev_pts[:, 2])) == pytest.approx(float(np.min(src_pts[:, 2])), abs=0.04)

    # Also confirm summary carries 3D spatial curvature diagnostics & full band metrics.
    sm_summary = preview_payload["summary"]["fiber_corner_smoothing"]
    assert sm_summary["fiber_pair_overlap_area_mm2"] == pytest.approx(0.0, abs=1e-6)
    assert sm_summary["unsupported_fiber_area_mm2"] == pytest.approx(0.0, abs=1e-6)
    assert sm_summary["spatial_curvature_diagnostics"]["min_spatial_radius_mm"] > 1.5


def test_v7_fiber_polyline_preserved_when_smoothing_off_and_resin_unaffected_by_slowdown(tmp_path: Path):
    """V7: Disabling fiber corner smoothing still keeps Core FIBER_PRINT in shape-preserving POLYLINE
    (zero PRINT_FIT on tool 1), and toggling fiber corner slowdown leaves resin frames bit-identical."""
    _ensure_offline_planner_on_path()
    from external_npz_preprocessor.export_runner import convert_source_job
    from external_npz_preprocessor.process_params import FiberProcessParams, ProcessParams, ResinProcessParams
    from external_npz_preprocessor.source_npz import load_source_npz

    params_off = _base_params(
        part_length_mm="60",
        part_width_mm="30",
        part_height_mm="2.5",
        base_cell_size_mm="10",
        planar_part_enabled="true",
        curvature_x_enabled="false",
        curvature_y_enabled="false",
        fiber_corner_smoothing_enabled="false",
    )
    spec_off = load_conformal_lattice_spec(conformal_lattice_config_payload(params_off))
    core_base = ProcessParams(
        resin=ResinProcessParams(layer_height_mm=0.5, feed_mm_s=15.0, first_layer_feed_mm_s=10.0),
        fiber=FiberProcessParams(layer_height_mm=0.1, feed_mm_s=10.0, first_layer_feed_mm_s=10.0),
        primeline_enabled=False,
    )
    job_off, _, _, _ = prepare_material_source(spec_off, core_base, {"conformal_fiber_enabled": ["true"]})
    assert job_off.meta["continuous_deposition_roles"]["F"] == []
    assert job_off.meta["core_processing"]["fiber_geometry_policy"] == "preserve_polyline"
    assert "fiber_preserve_polyline" in job_off.meta["core_processing"]["required_core_capabilities"]

    from kuka_slicer.external_npz import write_external_source_npz

    src_path = tmp_path / "src_smooth_off.npz"
    write_external_source_npz(job_off, src_path)
    preproc_job = load_source_npz(src_path)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tool_offset": [0.0, 0.0, 0.0]}), encoding="utf-8")

    out_slow_on = tmp_path / "out_slow_on.npz"
    out_slow_off = tmp_path / "out_slow_off.npz"
    convert_source_job(
        preproc_job,
        source_path=src_path,
        output_path=out_slow_on,
        params=ProcessParams(
            resin=core_base.resin,
            fiber=FiberProcessParams(
                layer_height_mm=0.1,
                feed_mm_s=10.0,
                first_layer_feed_mm_s=10.0,
                corner_slowdown_enabled=True,
                corner_min_speed_ratio=0.35,
            ),
            primeline_enabled=False,
        ),
        calibration_path=cal,
    )
    convert_source_job(
        preproc_job,
        source_path=src_path,
        output_path=out_slow_off,
        params=ProcessParams(
            resin=core_base.resin,
            fiber=FiberProcessParams(
                layer_height_mm=0.1,
                feed_mm_s=10.0,
                first_layer_feed_mm_s=10.0,
                corner_slowdown_enabled=False,
                corner_min_speed_ratio=0.35,
            ),
            primeline_enabled=False,
        ),
        calibration_path=cal,
    )

    with np.load(out_slow_on, allow_pickle=False) as d_on, np.load(out_slow_off, allow_pickle=False) as d_off:
        for d in (d_on, d_off):
            keys = [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in d["move_type_vocab_keys"]]
            vals = [int(v) for v in d["move_type_vocab_vals"]]
            vocab = dict(zip(keys, vals))
            fiber_types = {
                k for k, v in vocab.items()
                if np.any((d["tool_id"] == 1) & (d["move_type"] == v) & (d["event_flag"] == 0))
            }
            assert "PRINT_FIT" not in fiber_types
            assert "PRINT" in fiber_types

        # Resin print frames must be unaffected by toggling fiber corner slowdown (X, Y, Z, and E).
        r_on = (d_on["tool_id"] == 2) & (d_on["event_flag"] == 0) & np.isin(d_on["move_type"], [1, 3])
        r_off = (d_off["tool_id"] == 2) & (d_off["event_flag"] == 0) & np.isin(d_off["move_type"], [1, 3])
        assert int(np.count_nonzero(r_on)) == int(np.count_nonzero(r_off))
        np.testing.assert_allclose(d_on["x"][r_on], d_off["x"][r_off], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(d_on["y"][r_on], d_off["y"][r_off], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(d_on["z"][r_on], d_off["z"][r_off], rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(d_on["e"][r_on], d_off["e"][r_off], rtol=0.0, atol=1e-6)

        # Fiber per-stroke E(s) conservation: split strictly into contiguous printing runs
        # (cutting on any event, non-print row, injection-role row, or path_id transition).
        def _extract_fiber_print_strokes(d_npz):
            is_fp = (
                (d_npz["tool_id"] == 1)
                & (d_npz["event_flag"] == 0)
                & (d_npz["move_type"] == 1)
                & (d_npz["core_injection_role"] == 0)
            )
            idx = np.flatnonzero(is_fp)
            if idx.size == 0:
                return []
            pids = d_npz["path_id"][idx]
            splits = np.flatnonzero((np.diff(idx) != 1) | (np.diff(pids) != 0)) + 1
            strokes = []
            for seg in np.split(idx, splits):
                if seg.size < 3:
                    continue
                xyz = np.column_stack((d_npz["x"][seg], d_npz["y"][seg], d_npz["z"][seg])).astype(np.float64)
                s_arr = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))
                e_arr = d_npz["e"][seg].astype(np.float64)
                if float(s_arr[-1]) > 1.0 and float(e_arr[-1] - e_arr[0]) > 0.1:
                    strokes.append((s_arr, e_arr - e_arr[0]))
            return strokes

        strokes_on = _extract_fiber_print_strokes(d_on)
        strokes_off = _extract_fiber_print_strokes(d_off)
        assert len(strokes_on) == len(strokes_off) and len(strokes_on) > 0
        for (s1, e1), (s2, e2) in zip(strokes_on, strokes_off):
            assert float(s1[-1]) == pytest.approx(float(s2[-1]), rel=5e-4, abs=0.05)
            assert float(e1[-1]) == pytest.approx(float(e2[-1]), rel=1e-4, abs=1e-4)
            qs = np.linspace(0.0, min(float(s1[-1]), float(s2[-1])), 50)
            np.testing.assert_allclose(
                np.interp(qs, s1, e1),
                np.interp(qs, s2, e2),
                rtol=1e-3,
                atol=1e-3,
            )


def test_v7_curved_double_sine_slowdown_toggle_preserves_resin_xyze_and_fiber_es(tmp_path: Path):
    """V7 (Review §3.2): On a curved double-sine specimen, toggling fiber corner slowdown leaves
    all resin R frames (X/Y/Z/E) identical and preserves fiber F E(s) on every continuous stroke."""
    _ensure_offline_planner_on_path()
    from external_npz_preprocessor.export_runner import convert_source_job
    from external_npz_preprocessor.process_params import FiberProcessParams, ProcessParams, ResinProcessParams
    from external_npz_preprocessor.source_npz import load_source_npz
    from kuka_slicer.external_npz import write_external_source_npz

    params_curved = _base_params(
        part_length_mm="60",
        part_width_mm="30",
        part_height_mm="5.0",
        base_cell_size_mm="10",
        planar_part_enabled="false",
        curvature_x_enabled="true",
        curvature_y_enabled="true",
        amplitude_mm="0.8",
        surface_start_layer="2",
        fiber_corner_smoothing_enabled="true",
    )
    spec_c = load_conformal_lattice_spec(conformal_lattice_config_payload(params_curved))
    core_base = ProcessParams(
        resin=ResinProcessParams(layer_height_mm=0.5, feed_mm_s=15.0, first_layer_feed_mm_s=10.0),
        fiber=FiberProcessParams(layer_height_mm=0.1, feed_mm_s=10.0, first_layer_feed_mm_s=10.0),
        primeline_enabled=False,
    )
    job_c, _, _, _ = prepare_material_source(spec_c, core_base, {"conformal_fiber_enabled": ["true"]})
    src_path = tmp_path / "curved_src.npz"
    write_external_source_npz(job_c, src_path)
    preproc_job = load_source_npz(src_path)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"tool_offset": [0.0, 0.0, 0.0]}), encoding="utf-8")

    out_on = tmp_path / "curved_on.npz"
    out_off = tmp_path / "curved_off.npz"
    for out_p, slow_on in ((out_on, True), (out_off, False)):
        convert_source_job(
            preproc_job,
            source_path=src_path,
            output_path=out_p,
            params=ProcessParams(
                resin=core_base.resin,
                fiber=FiberProcessParams(
                    layer_height_mm=0.1,
                    feed_mm_s=10.0,
                    first_layer_feed_mm_s=10.0,
                    corner_slowdown_enabled=slow_on,
                    corner_min_speed_ratio=0.35,
                    corner_max_normal_accel_mm_s2=10.0,
                ),
                primeline_enabled=False,
            ),
            calibration_path=cal,
        )

    with np.load(out_on, allow_pickle=False) as d_on, np.load(out_off, allow_pickle=False) as d_off:
        r_on = (d_on["tool_id"] == 2) & (d_on["event_flag"] == 0) & np.isin(d_on["move_type"], [1, 3])
        r_off = (d_off["tool_id"] == 2) & (d_off["event_flag"] == 0) & np.isin(d_off["move_type"], [1, 3])
        assert int(np.count_nonzero(r_on)) == int(np.count_nonzero(r_off))
        for ch in ("x", "y", "z", "e"):
            np.testing.assert_allclose(d_on[ch][r_on], d_off[ch][r_off], rtol=0.0, atol=1e-6)

        # Curved specimen must have non-trivial Z curvature on fiber paths, and E(s) must match per stroke.
        def _extract_curved_strokes(d_npz):
            is_fp = (
                (d_npz["tool_id"] == 1)
                & (d_npz["event_flag"] == 0)
                & (d_npz["move_type"] == 1)
                & (d_npz["core_injection_role"] == 0)
            )
            idx = np.flatnonzero(is_fp)
            if idx.size == 0:
                return [], 0.0
            pids = d_npz["path_id"][idx]
            splits = np.flatnonzero((np.diff(idx) != 1) | (np.diff(pids) != 0)) + 1
            strokes = []
            z_all = []
            for seg in np.split(idx, splits):
                if seg.size < 3:
                    continue
                xyz = np.column_stack((d_npz["x"][seg], d_npz["y"][seg], d_npz["z"][seg])).astype(np.float64)
                s_arr = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))
                e_arr = d_npz["e"][seg].astype(np.float64)
                if float(s_arr[-1]) > 1.0 and float(e_arr[-1] - e_arr[0]) > 0.1:
                    strokes.append((s_arr, e_arr - e_arr[0]))
                    z_all.append(xyz[:, 2])
            z_ptp = float(np.ptp(np.concatenate(z_all))) if z_all else 0.0
            return strokes, z_ptp

        strokes_on, z_ptp_on = _extract_curved_strokes(d_on)
        strokes_off, _ = _extract_curved_strokes(d_off)
        assert z_ptp_on > 0.2
        assert len(strokes_on) == len(strokes_off) and len(strokes_on) > 0
        for (s1, e1), (s2, e2) in zip(strokes_on, strokes_off):
            assert float(s1[-1]) == pytest.approx(float(s2[-1]), rel=5e-4, abs=0.05)
            assert float(e1[-1]) == pytest.approx(float(e2[-1]), rel=1e-4, abs=1e-4)
            qs = np.linspace(0.0, min(float(s1[-1]), float(s2[-1])), 40)
            np.testing.assert_allclose(np.interp(qs, s1, e1), np.interp(qs, s2, e2), rtol=1e-3, atol=1e-3)

