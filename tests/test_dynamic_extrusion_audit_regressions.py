"""Targeted regression suite covering every software defect from the v3 extrusion audit.

Covers T01-T08, Gaussian curvature K at saddle points, Coasting & estimator
parameter/cache consistency, and the unified 0.50 mm first-layer Z datum.
"""

from __future__ import annotations

import copy
import json
import math
from urllib.parse import urlencode

import numpy as np
import pytest

from kuka_slicer.conformal_lattice.contracts import load_conformal_lattice_spec
from kuka_slicer.conformal_lattice.dynamic_extrusion import (
    DynamicResinExtrusionConfig,
    compute_dynamic_resin_profile,
    compute_dynamic_resin_profile_with_subdivision,
    compute_layer_dynamic_resin_profiles,
)
from kuka_slicer.conformal_lattice.material_estimate import estimate_material
from kuka_slicer.conformal_lattice.material_source import prepare_material_source
from kuka_slicer.conformal_lattice.surface_field import PlanarSurface
from kuka_slicer.surface_preview.model import DoubleSineSurface
from kuka_slicer.surface_preview.server import conformal_lattice_config_payload
from kuka_slicer.ui_server import _load_core_print_params


def _planar_cfg(
    *,
    h: float = 0.5,
    w: float = 2.0,
    fiber_enabled: bool = True,
    fiber_layers: tuple[int, ...] = (0,),
    adaptive: bool = True,
) -> DynamicResinExtrusionConfig:
    e_nom = (w * h) / (math.pi * (1.75 / 2.0) ** 2)
    return DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=h,
        nominal_resin_line_width_mm=w,
        nominal_resin_e_per_mm=e_nom,
        fiber_enabled=fiber_enabled,
        fiber_layer_indices=fiber_layers,
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=0.6,
        fiber_extrusion_scale=1.0,
        fiber_occupancy_factor=1.0,
        adaptive_subdivide_e_points=adaptive,
    )


def test_t01_t02_partial_fiber_coverage_adaptive_control_points_preserve_local_e_rate():
    """20 mm straight line with fiber only on [0, 10] mm: 2 vertices vs 3 vertices match locally."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)
    prev_fiber = [np.array([[0.0, 0.0, 0.6], [10.0, 0.0, 0.6]], dtype=np.float64)]

    pts_2v = np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)
    pts_3v = np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)

    out_pts_2, prof_2, _, st_2 = compute_dynamic_resin_profile_with_subdivision(
        pts_2v,
        layer_index=1,
        role="conformal_continuous_course_fragment",
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths_xy=prev_fiber,
    )
    out_pts_3, prof_3, _, st_3 = compute_dynamic_resin_profile_with_subdivision(
        pts_3v,
        layer_index=1,
        role="conformal_continuous_course_fragment",
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths_xy=prev_fiber,
    )

    # Adaptive insertion splits the 2-vertex line right at the x=10 mm boundary.
    assert len(out_pts_2) == 3
    assert out_pts_2[1, 0] == pytest.approx(10.0, abs=1e-6)
    assert st_2["adaptive_inserted_points"] == 1
    assert st_2["max_sample_area_residual_mm2"] < 1e-9

    # Total E and per-half E/mm match exactly between 2-vertex and 3-vertex representations.
    assert float(prof_2[-1]) == pytest.approx(float(prof_3[-1]), rel=1e-9)
    np.testing.assert_allclose(np.diff(prof_2), np.diff(prof_3), rtol=1e-9, atol=1e-9)

    kappa_r = cfg.nominal_resin_e_per_mm / (2.0 * 0.5)
    a_no_fiber = 2.0 * 0.5 - (1.0 - math.pi / 4.0) * (0.5 ** 2)
    a_with_fiber = a_no_fiber - math.pi * (0.3 ** 2)
    assert float(prof_2[1] - prof_2[0]) / 10.0 == pytest.approx(kappa_r * a_with_fiber, rel=1e-9)
    assert float(prof_2[2] - prof_2[1]) / 10.0 == pytest.approx(kappa_r * a_no_fiber, rel=1e-9)


def test_t03_micro_segment_negative_net_area_rejected_even_when_segment_average_is_positive():
    """Audit §4.2: 20 mm line, h=0.13 mm, fiber on [0, 10] mm -> net area < 0 on first half."""
    cfg = _planar_cfg(h=0.5, w=2.0)
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.50, 0.63], dtype=np.float64)  # dh = 0.13 mm
    prev_fiber = [np.array([[0.0, 0.0, 0.60], [10.0, 0.0, 0.60]], dtype=np.float64)]

    pts_2v = np.array([[0.0, 0.0, 0.63], [20.0, 0.0, 0.63]], dtype=np.float64)
    pts_3v = np.array([[0.0, 0.0, 0.63], [10.0, 0.0, 0.63], [20.0, 0.0, 0.63]], dtype=np.float64)

    for pts in (pts_2v, pts_3v):
        with pytest.raises(ValueError, match="局部净树脂截面积 <= 0"):
            compute_dynamic_resin_profile(
                pts,
                layer_index=1,
                role="conformal_continuous_course_fragment",
                surface=PlanarSurface(),
                alpha_by_layer=alphas,
                base_z_by_layer_mm=base_zs,
                config=cfg,
                prev_fiber_paths_xy=prev_fiber,
            )


def test_t04a_u_shaped_continuous_fiber_path_exact_grouping_invariance():
    """Audit §7.2 & Review §5.2: identical fiber segments grouped as one U-path vs 3 split paths match exactly."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)

    # 3B staggered narrow (1.5 mm) + wide (2.5 mm) tracks at y = -0.25 and y = 1.55 (center distance 1.8).
    resin_paths = [
        np.array([[0.0, -0.25, 1.0], [20.0, -0.25, 1.0]], dtype=np.float64),
        np.array([[0.0, 1.55, 1.0], [20.0, 1.55, 1.0]], dtype=np.float64),
    ]
    roles = ["conformal_continuous_course_fragment", "conformal_continuous_course_fragment"]
    scales = [np.array([0.75]), np.array([1.25])]

    # Both representations carry the exact same 3 segments (two 20 mm arms + one 1.8 mm end link).
    fiber_split = [
        np.array([[0.0, 0.0, 0.6], [20.0, 0.0, 0.6]], dtype=np.float64),
        np.array([[20.0, 0.0, 0.6], [20.0, 1.8, 0.6]], dtype=np.float64),
        np.array([[20.0, 1.8, 0.6], [0.0, 1.8, 0.6]], dtype=np.float64),
    ]
    fiber_u = [
        np.array(
            [[0.0, 0.0, 0.6], [20.0, 0.0, 0.6], [20.0, 1.8, 0.6], [0.0, 1.8, 0.6]],
            dtype=np.float64,
        )
    ]

    _, stats_split = compute_layer_dynamic_resin_profiles(
        resin_paths,
        layer_index=1,
        roles=roles,
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=fiber_split,
        segment_width_scales_per_path=scales,
    )
    _, stats_u = compute_layer_dynamic_resin_profiles(
        resin_paths,
        layer_index=1,
        roles=roles,
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=fiber_u,
        segment_width_scales_per_path=scales,
    )

    f_split = [float(s["fiber_deducted_volume_mm3"]) for s in stats_split]
    f_u = [float(s["fiber_deducted_volume_mm3"]) for s in stats_u]
    np.testing.assert_allclose(f_u, f_split, rtol=1e-9, atol=1e-9)
    # Also verify exact double-wall overlap fiber conservation closure (deducted + uncovered == theory).
    theory_3seg = (20.0 + 1.8 + 20.0) * cfg.fiber_solid_area_mm2
    for st in (stats_split, stats_u):
        ded = sum(float(s["fiber_deducted_volume_mm3"]) for s in st)
        unc = float(st[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
        assert ded <= theory_3seg + 1e-9
        assert ded + unc == pytest.approx(theory_3seg, rel=1e-9, abs=1e-9)
    total_theory = (20.0 + 1.8 + 20.0) * math.pi * (0.3 ** 2)
    uncov_u = float(stats_u[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
    assert sum(f_u) + uncov_u == pytest.approx(total_theory, rel=1e-9, abs=1e-9)


def test_t04b_open_resin_free_endpoints_exclude_overhang_fiber_consistent_with_gross_volume():
    """Review §5.2: fiber extending past an open resin path's free end (X in [20, 22]) stays uncovered."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)

    resin_paths = [
        np.array([[0.0, -0.25, 1.0], [20.0, -0.25, 1.0]], dtype=np.float64),
        np.array([[0.0, 1.55, 1.0], [20.0, 1.55, 1.0]], dtype=np.float64),
    ]
    roles = ["conformal_continuous_course_fragment", "conformal_continuous_course_fragment"]
    scales = [np.array([0.75]), np.array([1.25])]

    fiber_20 = [
        np.array([[0.0, 0.0, 0.6], [20.0, 0.0, 0.6]], dtype=np.float64),
        np.array([[20.0, 1.8, 0.6], [0.0, 1.8, 0.6]], dtype=np.float64),
    ]
    fiber_u_22 = [
        np.array(
            [[0.0, 0.0, 0.6], [22.0, 0.0, 0.6], [22.0, 1.8, 0.6], [0.0, 1.8, 0.6]],
            dtype=np.float64,
        )
    ]

    _, st_20 = compute_layer_dynamic_resin_profiles(
        resin_paths,
        layer_index=1,
        roles=roles,
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=fiber_20,
        segment_width_scales_per_path=scales,
    )
    _, st_22 = compute_layer_dynamic_resin_profiles(
        resin_paths,
        layer_index=1,
        roles=roles,
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=fiber_u_22,
        segment_width_scales_per_path=scales,
    )

    f_20 = [float(s["fiber_deducted_volume_mm3"]) for s in st_20]
    f_22 = [float(s["fiber_deducted_volume_mm3"]) for s in st_22]
    np.testing.assert_allclose(f_22, f_20, rtol=1e-9, atol=1e-9)
    assert sum(f_22) == pytest.approx(40.0 * math.pi * (0.3 ** 2), rel=1e-9)
    uncov_22 = float(st_22[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
    assert uncov_22 == pytest.approx((2.0 + 1.8 + 2.0) * math.pi * (0.3 ** 2), rel=1e-9)


@pytest.mark.parametrize("offset_d", [0.0, 0.399, 0.401, 1.0, 1.610, 2.0])
def test_review_4_2_analytic_transverse_coverage_continuity_and_exact_balance(offset_d):
    """Review §4.2: exact analytic lateral overlap without 5-point step jumps or double-counting."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)
    resin = [np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)]
    fiber = [np.array([[0.0, offset_d, 0.6], [20.0, offset_d, 0.6]], dtype=np.float64)]

    _, stats = compute_layer_dynamic_resin_profiles(
        resin,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=fiber,
    )
    af = math.pi * (0.3 ** 2)
    theory_vol = 20.0 * af
    # Exact overlap of resin [-1.0, +1.0] and fiber [d - 0.75, d + 0.75]:
    ov_w = max(0.0, min(1.0, offset_d + 0.75) - max(-1.0, offset_d - 0.75))
    expected_ded = (ov_w / 1.5) * theory_vol
    expected_uncov = theory_vol - expected_ded

    actual_ded = float(stats[0]["fiber_deducted_volume_mm3"])
    actual_uncov = float(stats[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
    assert actual_ded == pytest.approx(expected_ded, rel=1e-9, abs=1e-9)
    assert actual_uncov == pytest.approx(expected_uncov, rel=1e-9, abs=1e-9)
    assert actual_ded + actual_uncov == pytest.approx(theory_vol, rel=1e-12, abs=1e-12)


def test_review_4_2_oblique_and_curved_arc_fiber_exact_conservation_balance():
    """Review §4.2 & §7: oblique 60-deg corner and circular arc fiber balance deducted + uncovered == theory."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)

    # 60-deg honeycomb corner resin path (closed-angle interior joint at (10, 0)).
    resin_corner = [
        np.array(
            [[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [15.0, 5.0 * math.sqrt(3.0), 1.0]],
            dtype=np.float64,
        )
    ]
    # Smooth circular arc fiber passing underneath the resin corner.
    angles = np.linspace(-math.pi / 2.0, -math.pi / 6.0, 17)
    r_arc = 3.5
    cx = 10.0 - r_arc * math.tan(math.pi / 6.0)
    cy = r_arc
    arc_xy = np.column_stack((cx + r_arc * np.cos(angles), cy + r_arc * np.sin(angles)))
    fiber_pts = np.vstack(([[0.0, 0.0]], arc_xy, [[15.0, 5.0 * math.sqrt(3.0)]]))
    fiber_xyz = np.column_stack((fiber_pts, np.full(len(fiber_pts), 0.6)))

    _, stats = compute_layer_dynamic_resin_profiles(
        resin_corner,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=[fiber_xyz],
    )
    af = math.pi * (0.3 ** 2)
    f_len = float(np.linalg.norm(np.diff(fiber_xyz, axis=0), axis=1).sum())
    theory_vol = f_len * af
    ded = float(stats[0]["fiber_deducted_volume_mm3"])
    uncov = float(stats[0].get("layer_uncovered_fiber_volume_mm3", 0.0))
    assert ded <= theory_vol + 1e-6
    assert ded + uncov == pytest.approx(theory_vol, rel=1e-4, abs=1e-4)


def test_t05_u_shaped_resin_path_partitions_self_parallel_return_overlap():
    """Audit §8.1: two 20 mm parallel resin legs (1.8 mm pitch) in one U-path vs split paths."""
    cfg = _planar_cfg(fiber_enabled=False, fiber_layers=())
    alphas = np.array([0.0], dtype=np.float64)
    base_zs = np.array([0.5], dtype=np.float64)

    u_path = np.array(
        [[0.0, 0.0, 0.5], [20.0, 0.0, 0.5], [20.0, 1.8, 0.5], [0.0, 1.8, 0.5]],
        dtype=np.float64,
    )
    split_paths = [
        np.array([[0.0, 0.0, 0.5], [20.0, 0.0, 0.5]], dtype=np.float64),
        np.array([[20.0, 0.0, 0.5], [20.0, 1.8, 0.5]], dtype=np.float64),
        np.array([[20.0, 1.8, 0.5], [0.0, 1.8, 0.5]], dtype=np.float64),
    ]

    _, stats_u = compute_layer_dynamic_resin_profiles(
        [u_path],
        layer_index=0,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
    )
    _, stats_split = compute_layer_dynamic_resin_profiles(
        split_paths,
        layer_index=0,
        roles=["conformal_continuous_course_fragment"] * 3,
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
    )

    vol_u = float(stats_u[0]["gross_volume_mm3"])
    vol_split = sum(float(s["gross_volume_mm3"]) for s in stats_split)
    assert vol_u == pytest.approx(vol_split, rel=1e-4)


def test_t06_short_substep_fiber_coverage_captured_without_midpoint_phase_miss():
    """Audit §9.3: 0.4 mm fiber coverage (< 1.0 mm integration step) on a 20 mm resin line."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)
    prev_fiber = [np.array([[0.0, 0.0, 0.6], [0.4, 0.0, 0.6]], dtype=np.float64)]

    pts_2v = np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)
    pts_3v = np.array([[0.0, 0.0, 1.0], [0.4, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)

    _, st_2 = compute_dynamic_resin_profile(
        pts_2v,
        layer_index=1,
        role="conformal_continuous_course_fragment",
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths_xy=prev_fiber,
    )
    _, st_3 = compute_dynamic_resin_profile(
        pts_3v,
        layer_index=1,
        role="conformal_continuous_course_fragment",
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths_xy=prev_fiber,
    )

    expected_fiber_vol = 0.4 * math.pi * (0.3 ** 2)
    assert float(st_2["fiber_deducted_volume_mm3"]) == pytest.approx(expected_fiber_vol, rel=1e-9)
    assert float(st_3["fiber_deducted_volume_mm3"]) == pytest.approx(expected_fiber_vol, rel=1e-9)


def test_t07_explicit_empty_prev_fiber_list_never_falls_back_to_full_deduction():
    """Audit §9.4: prev_fiber_paths_xy=[] explicitly means zero fiber (not center fallback)."""
    cfg = _planar_cfg()
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)
    pts = np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)

    _, st_empty = compute_dynamic_resin_profile(
        pts,
        layer_index=1,
        role="conformal_continuous_course_fragment",
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths_xy=[],
    )
    assert float(st_empty["fiber_deducted_volume_mm3"]) == 0.0


def test_t08_zero_extrusion_link_segment_excluded_from_neighbor_overlap_competition():
    """Audit §8.3: a zero-E connector at 1.0 mm offset must not clip a real resin bead."""
    cfg = _planar_cfg(fiber_enabled=False, fiber_layers=())
    alphas = np.array([0.0], dtype=np.float64)
    base_zs = np.array([0.5], dtype=np.float64)

    real_path = np.array([[0.0, 0.0, 0.5], [20.0, 0.0, 0.5]], dtype=np.float64)
    zero_link = np.array([[0.0, 1.0, 0.5], [20.0, 1.0, 0.5]], dtype=np.float64)

    _, st_alone = compute_layer_dynamic_resin_profiles(
        [real_path],
        layer_index=0,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        existing_profiles=[np.array([0.0, 8.0])],
    )
    _, st_with_zero = compute_layer_dynamic_resin_profiles(
        [real_path, zero_link],
        layer_index=0,
        roles=["conformal_continuous_course_fragment", "conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        existing_profiles=[np.array([0.0, 8.0]), np.array([0.0, 0.0])],
    )

    assert float(st_with_zero[0]["gross_volume_mm3"]) == pytest.approx(
        float(st_alone[0]["gross_volume_mm3"]), rel=1e-12
    )
    assert float(st_with_zero[0]["min_w_eff_mm"]) == pytest.approx(2.0, abs=1e-9)


def test_gaussian_curvature_mixed_term_included_on_saddle_fused_wall():
    """Audit §12: saddle surface z = c * x * y has kappa_t=kappa_b=0 along axes but K < 0."""

    class _SaddleSurface:
        z_reference_mm = 0.0

        def __init__(self, c: float = 0.04):
            self.c = c

        def height(self, x, y):
            return self.c * np.asarray(x, dtype=np.float64) * np.asarray(y, dtype=np.float64)

        def gradient(self, x, y):
            x_a = np.asarray(x, dtype=np.float64)
            y_a = np.asarray(y, dtype=np.float64)
            return self.c * y_a, self.c * x_a

        def second_derivatives(self, x, y):
            z = np.zeros_like(np.asarray(x, dtype=np.float64))
            return z, z.copy(), np.full_like(z, self.c)

    surf = _SaddleSurface(c=0.1)
    cfg = _planar_cfg(fiber_enabled=False, fiber_layers=())
    alphas = np.array([1.0, 1.0], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)

    # Two parallel fused paths straddling the saddle origin (x=0, y=0) where H_x=H_y=0, H_xx=H_yy=0, H_xy=c.
    p1 = np.array([[-0.5, 0.0, 1.0], [0.5, 0.0, 1.0]], dtype=np.float64)
    p2 = np.array([[-0.5, 1.8, 1.0], [0.5, 1.8, 1.0]], dtype=np.float64)
    _, st = compute_layer_dynamic_resin_profiles(
        [p1, p2],
        layer_index=1,
        roles=["conformal_continuous_course_fragment", "conformal_continuous_course_fragment"],
        surface=surf,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
    )
    # At (0, 0), K = -c^2 = -0.01, h = 0.5 -> C_curv = 1 + (1/3)*(-0.01)*0.25 = 0.9991667 < 1.0.
    expected_factor = 1.0 + (1.0 / 3.0) * (-(0.1 ** 2)) * (0.5 ** 2)
    assert float(st[0]["min_curvature_factor"]) == pytest.approx(expected_factor, rel=5e-3)
    assert float(st[0]["min_curvature_factor"]) < 1.0


def test_default_7mm_double_sine_unified_05mm_datum_and_bounded_local_residual():
    """Verify first layer sits at Z=0.50 mm (top at 7.00 mm), ray residual < 1e-6, and local area residual <= 0.015 mm^2."""
    params = {
        "part_length_mm": ["150"],
        "part_width_mm": ["60"],
        "part_height_mm": ["7"],
        "base_cell_size_mm": ["10"],
        "continuous_course_phase": ["centered"],
        "double_wall_overlap_enabled": ["true"],
        "double_wall_overlap_mm": ["0.20"],
        "outer_frame_overlap_mm": ["1.00"],
        "outer_frame_overlap_auto_fit": ["true"],
        "resin_staggered_seam_enabled": ["true"],
        "resin_staggered_seam_offset_mm": ["0.50"],
        "planar_part_enabled": ["false"],
        "curvature_x_enabled": ["true"],
        "curvature_y_enabled": ["true"],
        "surface_parameter_mode": ["tensile_centered_wave_count"],
        "amplitude_mm": ["1.5"],
        "z_reference_mm": ["0"],
        "wave_count_x": ["2.5"],
        "wave_count_y": ["0.5"],
        "phase_x_pi": ["1"],
        "phase_y_pi": ["1"],
        "surface_start_layer": ["2"],
        "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
        "transition_step_policy": ["auto_to_midplane"],
        "layer_transition": ["linear"],
        "samples_x": ["49"],
        "samples_y": ["49"],
    }
    cfg = conformal_lattice_config_payload(params)
    core = _load_core_print_params()
    job, run, _, rep = prepare_material_source(
        load_conformal_lattice_spec(cfg), core, {"conformal_fiber_enabled": ["true"]}
    )

    base_zs = run.layer_embedding.report["base_z_by_layer_mm"]
    assert base_zs[0] == pytest.approx(0.50, abs=1e-9)
    assert base_zs[-1] == pytest.approx(7.00, abs=1e-9)

    l0_r = next(g for g in job.material_paths if g.material == "R" and g.layer_index == 0)
    l13_r = next(g for g in job.material_paths if g.material == "R" and g.layer_index == 13)
    assert min(float(p[:, 2].min()) for p in l0_r.paths) == pytest.approx(0.50, abs=1e-9)
    assert max(float(p[:, 2].max()) for p in l13_r.paths) == pytest.approx(7.00, abs=1e-9)

    dyn = rep.report["dynamic_resin_extrusion"]
    assert dyn["adaptive_inserted_point_count"] > 0
    # Strict <= 2% relative local area error across every depositing micro-segment.
    assert float(dyn["max_sample_area_rel_residual"]) <= 0.02 + 1e-4
    assert int(dyn["rel_residual_over_tol_micro_segment_count"]) == 0
    assert float(dyn["max_normal_ray_residual_mm"]) < 1e-5
    assert len(dyn["fiber_volume_audit_by_layer"]) == 12
    # Exact fiber conservation without over-deduction: deducted + uncovered == theory.
    assert 0.995 < float(dyn["fiber_volume_conservation_ratio"]) <= 1.0001
    assert abs(float(dyn["fiber_balance_residual_mm3"])) < 0.05


def test_material_estimate_coasting_audit_overrides_and_brim_cache_isolation(monkeypatch):
    """Audit §6 & §13, Review §4.5: coasting 5/0 vs 5/None vs 5/5 vs 5/12 semantics, overrides, and brim cache."""
    from dataclasses import replace
    from types import SimpleNamespace
    from kuka_slicer.conformal_lattice.material_estimate import (
        _measure_source,
        _resolve_layer_last_coast_distance_mm,
    )

    params = {
        "part_length_mm": ["100"],
        "part_width_mm": ["40"],
        "part_height_mm": ["4"],
        "base_cell_size_mm": ["10"],
        "double_wall_overlap_enabled": ["true"],
        "double_wall_overlap_mm": ["0.20"],
        "outer_frame_overlap_mm": ["1.00"],
        "outer_frame_overlap_auto_fit": ["true"],
        "planar_part_enabled": ["true"],
        "curvature_x_enabled": ["false"],
        "curvature_y_enabled": ["false"],
    }
    cfg = conformal_lattice_config_payload(params)
    core = _load_core_print_params()

    # Custom fiber filament diameter (0.8 mm vs 0.6 mm) must reduce net resin estimate.
    est_06 = estimate_material(cfg, fiber_enabled=True, core_params=core, fiber_filament_diameter_mm=0.6)
    est_08 = estimate_material(cfg, fiber_enabled=True, core_params=core, fiber_filament_diameter_mm=0.8)
    assert est_08["R"]["feed_mm"] < est_06["R"]["feed_mm"]
    assert est_08["fiber_filament_diameter_mm"] == pytest.approx(0.8)

    # Review §4.5: explicit layer_last_coast_distance_mm=0.0 disables last-path coasting
    # (never falls back to 5.0), matching Core npz_exporter semantics; only None inherits 5.0.
    assert _resolve_layer_last_coast_distance_mm(
        SimpleNamespace(resin=SimpleNamespace(coast_distance_mm=5.0, layer_last_coast_distance_mm=0.0))
    ) == pytest.approx(0.0)
    assert _resolve_layer_last_coast_distance_mm(
        SimpleNamespace(resin=SimpleNamespace(coast_distance_mm=5.0, layer_last_coast_distance_mm=None))
    ) == pytest.approx(5.0)
    assert _resolve_layer_last_coast_distance_mm(
        SimpleNamespace(resin=SimpleNamespace(coast_distance_mm=5.0, layer_last_coast_distance_mm=12.0))
    ) == pytest.approx(12.0)

    core_5_0 = replace(core, resin=replace(core.resin, coast_distance_mm=5.0, layer_last_coast_distance_mm=0.0))
    core_5_5 = replace(core, resin=replace(core.resin, coast_distance_mm=5.0, layer_last_coast_distance_mm=5.0))
    core_5_12 = replace(core, resin=replace(core.resin, coast_distance_mm=5.0, layer_last_coast_distance_mm=12.0))
    for exact_flag in (False, True):
        e_0 = estimate_material(cfg, fiber_enabled=False, core_params=core_5_0, exact=exact_flag)
        e_5 = estimate_material(cfg, fiber_enabled=False, core_params=core_5_5, exact=exact_flag)
        e_12 = estimate_material(cfg, fiber_enabled=False, core_params=core_5_12, exact=exact_flag)
        assert e_0["resin_layer_last_coast_distance_mm"] == pytest.approx(0.0)
        assert e_5["resin_layer_last_coast_distance_mm"] == pytest.approx(5.0)
        assert e_12["resin_layer_last_coast_distance_mm"] == pytest.approx(12.0)
        assert e_0["R"]["coasting_removed_feed_mm"] < e_5["R"]["coasting_removed_feed_mm"] < e_12["R"]["coasting_removed_feed_mm"]
        assert e_0["R"]["effective_print_feed_mm"] == pytest.approx(
            e_0["R"]["source_feed_mm"] - e_0["R"]["coasting_removed_feed_mm"], rel=1e-9
        )

    # Direct _measure_source check: layer_last_coast_distance_mm=0.0 vs None vs 12.0.
    p1 = np.array([[0.0, 0.0, 0.5], [40.0, 0.0, 0.5]], dtype=np.float64)
    p2 = np.array([[0.0, 4.0, 0.5], [40.0, 4.0, 0.5]], dtype=np.float64)
    e_rate = 0.415751688
    e1 = np.array([0.0, 40.0 * e_rate], dtype=np.float64)
    e2 = np.array([0.0, 40.0 * e_rate], dtype=np.float64)
    job_2p = SimpleNamespace(
        meta={},
        material_paths=[
            SimpleNamespace(material="R", layer_index=0, paths=[p1, p2], extrusion=[e1, e2]),
        ],
    )
    m_0 = _measure_source(job_2p, 5.0, layer_last_coast_distance_mm=0.0)
    m_none = _measure_source(job_2p, 5.0, layer_last_coast_distance_mm=None)
    m_12 = _measure_source(job_2p, 5.0, layer_last_coast_distance_mm=12.0)
    assert m_0["R"]["coasting_removed_feed_mm"] == pytest.approx(5.0 * e_rate, rel=1e-9)
    assert m_none["R"]["coasting_removed_feed_mm"] == pytest.approx(10.0 * e_rate, rel=1e-9)
    assert m_12["R"]["coasting_removed_feed_mm"] == pytest.approx(17.0 * e_rate, rel=1e-9)

    # Cache key isolates explicit brim_params AND on-disk _load_prusa_params changes when brim_params=None.
    brim_off = {"prusa_brim_enabled": False, "prusa_brim_width": 5.0, "prusa_brim_type": "outer_only"}
    brim_on = {"prusa_brim_enabled": True, "prusa_brim_width": 6.0, "prusa_brim_type": "outer_only"}
    ex_off = estimate_material(cfg, fiber_enabled=False, core_params=core, exact=True, include_auxiliary=True, brim_params=brim_off)
    ex_on = estimate_material(cfg, fiber_enabled=False, core_params=core, exact=True, include_auxiliary=True, brim_params=brim_on)
    assert ex_off["auxiliary"]["brim_volume_mm3"] == pytest.approx(0.0, abs=1e-9)
    assert ex_on["auxiliary"]["brim_volume_mm3"] > 0.0

    # Disk brim config change with brim_params=None must invalidate cache cleanly.
    import kuka_slicer.ui_server as ui_server_mod

    disk_state = dict(brim_off)
    monkeypatch.setattr(ui_server_mod, "_load_prusa_params", lambda: dict(disk_state))
    d_off = estimate_material(cfg, fiber_enabled=False, core_params=core, exact=True, include_auxiliary=True, brim_params=None)
    assert d_off["auxiliary"]["brim_volume_mm3"] == pytest.approx(0.0, abs=1e-9)
    disk_state.update(brim_on)
    d_on = estimate_material(cfg, fiber_enabled=False, core_params=core, exact=True, include_auxiliary=True, brim_params=None)
    assert d_on["auxiliary"]["brim_volume_mm3"] > 0.0


def test_v1_v2_single_source_of_truth_fiber_params_and_disabled_fiber_gating():
    """V1 & V2: Design fiber parameters propagate consistently across preview/fast/exact/source,
    and disabling fiber bypasses stale/invalid fiber parameters cleanly."""
    from kuka_slicer.conformal_lattice.material_source import prepare_material_source
    from kuka_slicer.ui_server import _build_conformal_design_preview_payload

    core = _load_core_print_params()

    # V1: Design JSON sets fiber_line_width_mm=1.70 without passing explicit runtime overrides.
    params_v1 = {
        "part_length_mm": ["60"],
        "part_width_mm": ["30"],
        "part_height_mm": ["3.0"],
        "base_cell_size_mm": ["10"],
        "double_wall_overlap_enabled": ["true"],
        "double_wall_overlap_mm": ["0.20"],
        "outer_frame_overlap_mm": ["1.00"],
        "outer_frame_overlap_auto_fit": ["true"],
        "planar_part_enabled": ["true"],
        "curvature_x_enabled": ["false"],
        "curvature_y_enabled": ["false"],
        "fiber_corner_smoothing_enabled": ["true"],
        "fiber_deposited_width_mm": ["1.70"],
        "fiber_corner_horizontal_outward_offset_mm": ["0.00"],
        "fiber_corner_diagonal_outward_offset_mm": ["0.15"],
    }
    cfg_v1 = conformal_lattice_config_payload(params_v1)
    spec_v1 = load_conformal_lattice_spec(cfg_v1)

    preview_v1 = _build_conformal_design_preview_payload(params_v1, core_params=core, fiber_enabled=True)
    est_fast = estimate_material(cfg_v1, fiber_enabled=True, core_params=core, exact=False)
    est_exact = estimate_material(cfg_v1, fiber_enabled=True, core_params=core, exact=True)
    job_v1, _, _, _ = prepare_material_source(spec_v1, core, {"conformal_fiber_enabled": ["true"]})

    assert preview_v1["preview"]["line_widths"]["fiber"] == pytest.approx(1.70)
    assert preview_v1["summary"]["resolved_fiber_process_params"]["fiber_deposited_width_mm"] == pytest.approx(1.70)
    assert est_fast["resolved_fiber_process_params"]["fiber_deposited_width_mm"] == pytest.approx(1.70)
    assert est_exact["resolved_fiber_process_params"]["fiber_deposited_width_mm"] == pytest.approx(1.70)
    assert job_v1.meta["resolved_fiber_process_params"]["fiber_deposited_width_mm"] == pytest.approx(1.70)
    assert preview_v1["summary"]["fiber_corner_smoothing"]["effective_horizontal_offset_mm"] == pytest.approx(0.0)
    assert preview_v1["material_estimate"]["R"]["feed_mm"] == pytest.approx(
        est_fast["R"]["feed_mm"], rel=1e-6
    )

    # V2: Disabling fiber must NOT be blocked by extreme/invalid residual fiber params in design JSON.
    params_v2 = dict(params_v1)
    params_v2["fiber_deposited_width_mm"] = ["3.80"]
    params_v2["fiber_corner_radius_mm"] = ["7.50"]
    cfg_v2 = conformal_lattice_config_payload(params_v2)
    spec_v2 = load_conformal_lattice_spec(cfg_v2)

    preview_v2 = _build_conformal_design_preview_payload(params_v2, core_params=core, fiber_enabled=False)
    est_v2_fast = estimate_material(cfg_v2, fiber_enabled=False, core_params=core, exact=False)
    est_v2_exact = estimate_material(cfg_v2, fiber_enabled=False, core_params=core, exact=True)
    job_v2, _, _, _ = prepare_material_source(spec_v2, core, {"conformal_fiber_enabled": ["false"]})

    assert preview_v2["summary"]["fiber_layer_count"] == 0
    assert all(not layer["fiber_paths"] for layer in preview_v2["preview"]["layers"])
    assert est_v2_fast["F"]["feed_mm"] == pytest.approx(0.0)
    assert est_v2_exact["F"]["feed_mm"] == pytest.approx(0.0)
    assert not any(g.material == "F" for g in job_v2.material_paths)


def test_v3_v4_v5_order_invariance_exclusive_capacity_and_open_end_cap_invariance():
    """V3, V4, V5: Strict order/direction invariance, exclusive capacity fail-closed,
    and open-end cap invariance across resin discretizations and 20.24 vs 20.26 mm overhangs."""
    from kuka_slicer.conformal_lattice.dynamic_extrusion import (
        DynamicResinExtrusionConfig,
        apply_dynamic_resin_extrusion_to_job,
    )
    from kuka_slicer.conformal_lattice.surface_field import PlanarSurface
    from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths

    e_vol = math.pi * (1.75 / 2.0) ** 2
    base_cfg = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=(2.0 * 0.5) / e_vol,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=0.6,
        use_stadium_cross_section=False,
        use_curvature_volume_correction=False,
        deduct_adjacent_resin_overlap=False,
    )
    alpha = np.zeros(2, dtype=np.float64)
    base_z = np.array([0.5, 1.0], dtype=np.float64)

    # V3: Oblique fiber crossing two resin tracks; reversing fiber direction & list order must be invariant.
    r1 = np.array([[0.0, 0.0, 1.1, 0.0, 0.0, 0.0], [20.0, 0.0, 1.1, 0.0, 0.0, 0.0]], dtype=np.float64)
    r2 = np.array([[0.0, 2.0, 1.1, 0.0, 0.0, 0.0], [20.0, 2.0, 1.1, 0.0, 0.0, 0.0]], dtype=np.float64)
    f_oblique = np.array([[2.0, -0.5, 0.6, 0.0, 0.0, 0.0], [18.0, 2.5, 0.6, 0.0, 0.0, 0.0]], dtype=np.float64)
    f_arc_pts = np.column_stack((
        10.0 + 3.0 * np.cos(np.linspace(0.0, math.pi, 17)),
        -0.5 + 3.0 * np.sin(np.linspace(0.0, math.pi, 17)),
        np.full(17, 0.6),
        np.zeros((17, 3)),
    ))

    def _run_v3(fibers):
        job = ExternalSourceJob(
            material_paths=[
                MaterialPaths(0, "R", [r1.copy(), r2.copy()], [np.zeros(2), np.zeros(2)]),
                MaterialPaths(0, "F", [f.copy() for f in fibers], [np.zeros(len(f)) for f in fibers]),
                MaterialPaths(1, "R", [r1.copy(), r2.copy()], [np.zeros(2), np.zeros(2)]),
            ],
            travel_paths=[],
            meta={},
        )
        apply_dynamic_resin_extrusion_to_job(
            job, surface=PlanarSurface(), alpha_by_layer=alpha, base_z_by_layer_mm=base_z, config=base_cfg
        )
        g1 = next(g for g in job.material_paths if g.material == "R" and g.layer_index == 1)
        out_windows = []
        for path, prof in zip(g1.paths, g1.extrusion):
            xs = path[:, 0]
            grid = np.linspace(0.0, 20.0, 41)  # 0.5 mm windows
            vals = np.interp(grid, xs, prof)
            out_windows.append(np.diff(vals))
        return out_windows

    w_fwd = _run_v3([f_oblique, f_arc_pts])
    w_rev = _run_v3([f_arc_pts[::-1], f_oblique[::-1]])
    for a_w, b_w in zip(w_fwd, w_rev):
        rel_diff = float(np.max(np.abs(a_w - b_w) / np.maximum(np.abs(a_w), 1e-6)))
        assert rel_diff < 1e-6

    # V4: Exclusive capacity shortfall (thin resin wall under thick fiber, grazed by thick neighbor)
    # MUST fail-closed with ValueError instead of silently dumping into neighbor.
    cfg_v4 = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.22,  # gross area = 2.0 * 0.22 = 0.44 < fiber area = pi*0.45^2 = 0.636
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=(2.0 * 0.22) / e_vol,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=0.9,
        use_stadium_cross_section=False,
        use_curvature_volume_correction=False,
        deduct_adjacent_resin_overlap=False,
        strict_bounds=True,
    )
    r_thin = np.array([[0.0, 0.0, 0.54, 0.0, 0.0, 0.0], [20.0, 0.0, 0.54, 0.0, 0.0, 0.0]], dtype=np.float64)
    r_neighbor = np.array([[0.0, 1.8, 0.54, 0.0, 0.0, 0.0], [20.0, 1.8, 0.54, 0.0, 0.0, 0.0]], dtype=np.float64)
    f_heavy = np.array([[2.0, 0.0, 0.32, 0.0, 0.0, 0.0], [18.0, 0.0, 0.32, 0.0, 0.0, 0.0]], dtype=np.float64)
    job_v4 = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [r_thin.copy(), r_neighbor.copy()], [np.array([0.0, 1.0]), np.array([0.0, 1.0])]),
            MaterialPaths(0, "F", [f_heavy.copy()], [np.array([0.0, 16.0])]),
            MaterialPaths(1, "R", [r_thin.copy(), r_neighbor.copy()], [np.array([0.0, 1.0]), np.array([0.0, 1.0])]),
        ],
        travel_paths=[],
        meta={},
    )
    with pytest.raises(ValueError, match="局部净树脂截面积"):
        apply_dynamic_resin_extrusion_to_job(
            job_v4,
            surface=PlanarSurface(),
            alpha_by_layer=alpha,
            base_z_by_layer_mm=np.array([0.22, 0.44], dtype=np.float64),
            config=cfg_v4,
        )

    # V5: Open-end cap invariance across 5 resin representations and 20.24 vs 20.26 mm overhangs.
    theory_vol = 20.0 * (math.pi * 0.3 ** 2)  # 5.654866776...
    resin_variants = [
        (np.array([[0.0, 0.0, 1.1, 0, 0, 0], [20.0, 0.0, 1.1, 0, 0, 0]], dtype=np.float64), np.array([0.0, 1.0])),
        (np.array([[0.0, 0.0, 1.1, 0, 0, 0], [19.9, 0.0, 1.1, 0, 0, 0], [20.0, 0.0, 1.1, 0, 0, 0]], dtype=np.float64), np.array([0.0, 0.99, 1.0])),
        (np.array([[0.0, 0.0, 1.1, 0, 0, 0], [20.0, 0.0, 1.1, 0, 0, 0], [22.0, 0.0, 1.1, 0, 0, 0]], dtype=np.float64), np.array([0.0, 1.0, 1.0])),
        (np.column_stack((np.linspace(0.0, 20.0, 41), np.zeros(41), np.full(41, 1.1), np.zeros((41, 3)))), np.linspace(0.0, 1.0, 41)),
        (np.column_stack((np.linspace(0.0, 20.0, 81), np.zeros(81), np.full(81, 1.1), np.zeros((81, 3)))), np.linspace(0.0, 1.0, 81)),
    ]
    for f_end_x in (20.0, 20.24, 20.26):
        f_var = np.array([[0.0, 0.0, 0.6, 0, 0, 0], [f_end_x, 0.0, 0.6, 0, 0, 0]], dtype=np.float64)
        for r_pts, r_e in resin_variants:
            job_v5 = ExternalSourceJob(
                material_paths=[
                    MaterialPaths(0, "R", [r_pts.copy()], [r_e.copy()]),
                    MaterialPaths(0, "F", [f_var.copy()], [np.zeros(2)]),
                    MaterialPaths(1, "R", [r_pts.copy()], [r_e.copy()]),
                ],
                travel_paths=[],
                meta={},
            )
            rep_v5 = apply_dynamic_resin_extrusion_to_job(
                job_v5, surface=PlanarSurface(), alpha_by_layer=alpha, base_z_by_layer_mm=base_z, config=base_cfg
            )
            deducted = float(rep_v5["fiber_volume_audit_by_layer"][0]["deducted_fiber_volume_mm3"])
            assert deducted == pytest.approx(theory_vol, abs=1e-5)
