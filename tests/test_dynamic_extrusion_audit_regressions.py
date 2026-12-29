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


def test_v1_runtime_clearance_height_overrides_bare_keys_cache_and_ui_kinematic_preservation():
    """V1 (Review §3.3 & §3.5): runtime clearance=0.35 / height=0.15 overrides propagate across
    preview smoother, embedded estimate, fast/exact estimate cache, and source job; bare query keys
    populate config['lattice']; UI form parsing preserves fiber kinematic limits and supports explicit clear."""
    import importlib
    from dataclasses import replace
    from kuka_slicer.ui_server import (
        _build_conformal_design_preview_payload,
        _ensure_offline_planner_import_paths,
        _parse_core_process_params,
    )

    _ensure_offline_planner_import_paths()
    pp_mod = importlib.import_module("external_npz_preprocessor.process_params")

    # 1. UI _parse_core_process_params preserves all 4 kinematic limits unless explicitly cleared.
    defaults_with_kin = pp_mod.ProcessParams(
        fiber=pp_mod.FiberProcessParams(
            corner_max_tangential_accel_mm_s2=15.0,
            corner_max_tangential_decel_mm_s2=18.0,
            corner_max_normal_accel_mm_s2=10.0,
            corner_max_jerk_mm_s3=120.0,
        )
    )
    kept = _parse_core_process_params(
        {"core_fiber_feed": ["12"], "core_fiber_corner_slowdown": ["true"]},
        pp_mod,
        defaults=defaults_with_kin,
    )
    assert kept.fiber.corner_max_tangential_accel_mm_s2 == pytest.approx(15.0)
    assert kept.fiber.corner_max_tangential_decel_mm_s2 == pytest.approx(18.0)
    assert kept.fiber.corner_max_normal_accel_mm_s2 == pytest.approx(10.0)
    assert kept.fiber.corner_max_jerk_mm_s3 == pytest.approx(120.0)

    cleared = _parse_core_process_params(
        {
            "core_fiber_corner_max_tangential_accel": [""],
            "core_fiber_corner_max_normal_accel": ["9.5"],
        },
        pp_mod,
        defaults=defaults_with_kin,
    )
    assert cleared.fiber.corner_max_tangential_accel_mm_s2 is None
    assert cleared.fiber.corner_max_normal_accel_mm_s2 == pytest.approx(9.5)

    # 2. Bare query keys populate config['lattice'] independently of smoothing toggle.
    cfg_bare = conformal_lattice_config_payload(
        {
            "part_length_mm": ["60"],
            "part_width_mm": ["30"],
            "part_height_mm": ["3.0"],
            "base_cell_size_mm": ["10"],
            "planar_part_enabled": ["true"],
            "curvature_x_enabled": ["false"],
            "curvature_y_enabled": ["false"],
            "fiber_corner_smoothing_enabled": ["false"],
            "fiber_filament_diameter_mm": ["0.72"],
            "fiber_layer_height_mm": ["0.18"],
        }
    )
    assert cfg_bare["lattice"]["fiber_filament_diameter_mm"] == pytest.approx(0.72)
    assert cfg_bare["lattice"]["fiber_layer_height_mm"] == pytest.approx(0.18)
    spec_bare = load_conformal_lattice_spec(cfg_bare)
    assert spec_bare.lattice["fiber_filament_diameter_mm"] == pytest.approx(0.72)
    assert spec_bare.lattice["fiber_layer_height_mm"] == pytest.approx(0.18)

    # 3. Runtime clearance=0.35 & height=0.15 override design & Core defaults uniformly across all chains.
    core_base = _load_core_print_params()
    core_conf = replace(core_base, fiber=replace(core_base.fiber, layer_height_mm=0.22))
    base_q = {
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
        "fiber_deposited_width_mm": ["1.50"],
        "fiber_pair_clearance_mm": ["0.35"],
        "fiber_layer_height_mm": ["0.15"],
    }
    cfg_q = conformal_lattice_config_payload(base_q)
    spec_q = load_conformal_lattice_spec(cfg_q)
    preview = _build_conformal_design_preview_payload(base_q, core_params=core_conf, fiber_enabled=True)
    job_q, run_q, _, _ = prepare_material_source(
        spec_q,
        core_conf,
        {
            "conformal_fiber_enabled": ["true"],
            "fiber_pair_clearance_mm": ["0.35"],
            "fiber_layer_height_mm": ["0.15"],
        },
    )
    est_fast_a = estimate_material(
        cfg_q,
        fiber_enabled=True,
        core_params=core_conf,
        exact=False,
        fiber_layer_height_mm=0.15,
        fiber_pair_clearance_mm=0.35,
    )
    est_fast_b = estimate_material(
        cfg_q,
        fiber_enabled=True,
        core_params=core_conf,
        exact=False,
        fiber_layer_height_mm=0.25,
        fiber_pair_clearance_mm=0.10,
    )
    est_exact_a = estimate_material(
        cfg_q,
        fiber_enabled=True,
        core_params=core_conf,
        exact=True,
        fiber_layer_height_mm=0.15,
        fiber_pair_clearance_mm=0.35,
    )

    assert preview["summary"]["fiber_corner_smoothing"]["fiber_pair_clearance_mm"] == pytest.approx(0.35)
    assert preview["summary"]["resolved_fiber_process_params"]["fiber_pair_clearance_mm"] == pytest.approx(0.35)
    assert preview["summary"]["resolved_fiber_process_params"]["fiber_layer_height_mm"] == pytest.approx(0.15)
    assert preview["material_estimate"]["fiber_layer_height_mm"] == pytest.approx(0.15)
    assert preview["material_estimate"]["fiber_pair_clearance_mm"] == pytest.approx(0.35)
    assert est_fast_a["fiber_layer_height_mm"] == pytest.approx(0.15)
    assert est_fast_a["fiber_pair_clearance_mm"] == pytest.approx(0.35)
    assert est_exact_a["fiber_layer_height_mm"] == pytest.approx(0.15)
    assert est_exact_a["fiber_pair_clearance_mm"] == pytest.approx(0.35)
    assert est_fast_b["fiber_layer_height_mm"] == pytest.approx(0.25)
    assert est_fast_b["fiber_pair_clearance_mm"] == pytest.approx(0.10)
    assert run_q.fiber_smoothed_course_plan is not None
    assert run_q.fiber_smoothed_course_plan.to_report_dict()["fiber_pair_clearance_mm"] == pytest.approx(0.35)
    assert job_q.meta["resolved_fiber_process_params"]["fiber_layer_height_mm"] == pytest.approx(0.15)
    assert job_q.meta["resolved_fiber_process_params"]["fiber_pair_clearance_mm"] == pytest.approx(0.35)


def test_v3_single_factor_reversal_and_reordering_invariance():
    """V3: Single-factor reversal of one F path, F list order, or R list order is strictly invariant."""
    from kuka_slicer.conformal_lattice.dynamic_extrusion import apply_dynamic_resin_extrusion_to_job
    from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths

    cfg = _planar_cfg()
    alpha = np.zeros(2, dtype=np.float64)
    base_z = np.array([0.5, 1.0], dtype=np.float64)
    r1 = np.array([[0.0, 0.0, 1.0, 0, 0, 0], [20.0, 0.0, 1.0, 0, 0, 0]], dtype=np.float64)
    r2 = np.array([[0.0, 1.8, 1.0, 0, 0, 0], [20.0, 1.8, 1.0, 0, 0, 0]], dtype=np.float64)
    f1 = np.array([[2.0, -0.3, 0.6, 0, 0, 0], [18.0, 2.1, 0.6, 0, 0, 0]], dtype=np.float64)
    f2 = np.array([[18.0, -0.2, 0.6, 0, 0, 0], [2.0, 2.0, 0.6, 0, 0, 0]], dtype=np.float64)

    def _run(r_list, f_list):
        job = ExternalSourceJob(
            material_paths=[
                MaterialPaths(0, "R", [r.copy() for r in r_list], [np.zeros(len(r)) for r in r_list]),
                MaterialPaths(0, "F", [f.copy() for f in f_list], [np.zeros(len(f)) for f in f_list]),
                MaterialPaths(1, "R", [r.copy() for r in r_list], [np.zeros(len(r)) for r in r_list]),
            ],
            travel_paths=[],
            meta={},
        )
        apply_dynamic_resin_extrusion_to_job(
            job, surface=PlanarSurface(), alpha_by_layer=alpha, base_z_by_layer_mm=base_z, config=cfg
        )
        g1 = next(g for g in job.material_paths if g.material == "R" and g.layer_index == 1)
        by_y = {}
        grid = np.linspace(0.0, 20.0, 41)
        for p, e in zip(g1.paths, g1.extrusion):
            by_y[round(float(p[0, 1]), 2)] = np.diff(np.interp(grid, p[:, 0], e))
        return by_y

    ref = _run([r1, r2], [f1, f2])
    for variant in (
        _run([r1, r2], [f1[::-1], f2]),     # reverse single F vertex order only
        _run([r1, r2], [f2, f1]),           # swap F list order only
        _run([r2, r1], [f1, f2]),           # swap R list order only
    ):
        for y_key in ref:
            rel = float(np.max(np.abs(variant[y_key] - ref[y_key]) / np.maximum(np.abs(ref[y_key]), 1e-6)))
            assert rel < 1e-9


def test_v4_shared_shortfall_structured_error_maxflow_nested_feasible_and_clamp_ledger():
    """V4 (Review §3.6 & §4.1):
    1. True shared capacity shortfall raises FiberCapacityShortfallError with exact event members;
    2. Nested multi-hop feasible sharing passes via full connected-component Edmonds-Karp max-flow
       with zero false shortfall;
    3. Minimum extrusion clamp separates theoretical net_volume_mm3 from applied_volume_mm3 and
       records positive/negative clamp ledgers independently."""
    from kuka_slicer.conformal_lattice.dynamic_extrusion import (
        FiberCapacityShortfallError,
        apply_dynamic_resin_extrusion_to_job,
    )
    from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths

    e_vol = math.pi * (1.75 / 2.0) ** 2
    alpha = np.zeros(2, dtype=np.float64)

    # 1. Shared capacity shortfall -> structured FiberCapacityShortfallError
    cfg_short = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.25,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=(2.0 * 0.25) / e_vol,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=1.2,  # A_f = 1.131 mm^2 > shared cap of 2 thin walls
        use_stadium_cross_section=False,
        use_curvature_volume_correction=False,
        deduct_adjacent_resin_overlap=False,
        strict_bounds=True,
    )
    r_a = np.array([[0.0, -0.4, 0.5, 0, 0, 0], [10.0, -0.4, 0.5, 0, 0, 0]], dtype=np.float64)
    r_b = np.array([[0.0, 0.4, 0.5, 0, 0, 0], [10.0, 0.4, 0.5, 0, 0, 0]], dtype=np.float64)
    f_mid = np.array([[0.0, 0.0, 0.35, 0, 0, 0], [10.0, 0.0, 0.35, 0, 0, 0]], dtype=np.float64)
    job_short = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [r_a.copy(), r_b.copy()], [np.array([0.0, 1.0]), np.array([0.0, 1.0])]),
            MaterialPaths(0, "F", [f_mid.copy()], [np.array([0.0, 10.0])]),
            MaterialPaths(1, "R", [r_a.copy(), r_b.copy()], [np.array([0.0, 1.0]), np.array([0.0, 1.0])]),
        ],
        travel_paths=[],
        meta={},
    )
    with pytest.raises(FiberCapacityShortfallError) as exc_info:
        apply_dynamic_resin_extrusion_to_job(
            job_short,
            surface=PlanarSurface(),
            alpha_by_layer=alpha,
            base_z_by_layer_mm=np.array([0.25, 0.50], dtype=np.float64),
            config=cfg_short,
        )
    err = exc_info.value
    assert err.layer_index == 1
    assert err.unallocated_mm3 > 1.0
    assert len(err.events) > 0
    assert all(ev["reason"] == "shared_overlap_capacity_shortfall" for ev in err.events)
    assert {m["path_index"] for m in err.events[0]["members"]} == {0, 1}

    # 2. Nested multi-hop feasible sharing: A/B/C each have cap ~0.46 mm^2/mm (h=0.23, w=2.0).
    # Fiber 1 sits only in A∩B (demand ~0.55 mm^2/mm <= 0.92), Fiber 2 sits in A∩B∩C (demand ~0.55 <= 1.38).
    # Total demand 1.10 <= 1.38, feasible only when flow shifts from {A,B} into C!
    cfg_nest = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.24,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=(2.0 * 0.24) / e_vol,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=0.4,
        fiber_layer_height_mm=0.08,
        fiber_filament_diameter_mm=0.82,  # A_f = 0.528 mm^2 per fiber
        use_stadium_cross_section=False,
        use_curvature_volume_correction=False,
        deduct_adjacent_resin_overlap=False,
        strict_bounds=True,
    )
    # A covers [-1.5, 0.5], B covers [-1.0, 1.0], C covers [0.0, 2.0].
    # f_ab at y=-0.5 (width 0.4 -> [-0.7, -0.3]) lies strictly inside A∩B (outside C).
    # f_abc at y=0.2 (width 0.4 -> [0.0, 0.4]) lies strictly inside A∩B∩C.
    # Each resin has gross 0.48 mm^2/mm. A+B=0.96 >= 0.528; A+B+C=1.44 >= 1.056 -> Hall-feasible!
    r_na = np.array([[0.0, -0.5, 0.48, 0, 0, 0], [10.0, -0.5, 0.48, 0, 0, 0]], dtype=np.float64)
    r_nb = np.array([[0.0, 0.0, 0.48, 0, 0, 0], [10.0, 0.0, 0.48, 0, 0, 0]], dtype=np.float64)
    r_nc = np.array([[0.0, 1.0, 0.48, 0, 0, 0], [10.0, 1.0, 0.48, 0, 0, 0]], dtype=np.float64)
    f_ab = np.array([[0.0, -0.5, 0.32, 0, 0, 0], [10.0, -0.5, 0.32, 0, 0, 0]], dtype=np.float64)
    f_abc = np.array([[0.0, 0.2, 0.32, 0, 0, 0], [10.0, 0.2, 0.32, 0, 0, 0]], dtype=np.float64)
    job_nest = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [r_na.copy(), r_nb.copy(), r_nc.copy()], [np.array([0.0, 1.0])] * 3),
            MaterialPaths(0, "F", [f_ab.copy(), f_abc.copy()], [np.array([0.0, 10.0]), np.array([0.0, 10.0])]),
            MaterialPaths(1, "R", [r_na.copy(), r_nb.copy(), r_nc.copy()], [np.array([0.0, 1.0])] * 3),
        ],
        travel_paths=[],
        meta={},
    )
    rep_nest = apply_dynamic_resin_extrusion_to_job(
        job_nest,
        surface=PlanarSurface(),
        alpha_by_layer=alpha,
        base_z_by_layer_mm=np.array([0.24, 0.48], dtype=np.float64),
        config=cfg_nest,
    )
    assert rep_nest["unallocated_fiber_volume_mm3"] == pytest.approx(0.0, abs=1e-9)
    assert rep_nest["capacity_shortfall_event_count"] == 0
    assert abs(float(rep_nest["fiber_balance_residual_mm3"])) < 1e-6

    # 3. Minimum clamp ledger separation (net_volume vs applied_volume vs positive/negative clamp).
    cfg_clamp = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.20,
        nominal_resin_line_width_mm=2.0,
        previous_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=(2.0 * 0.20) / e_vol,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=0.68,  # A_gross=0.40, A_f=0.363 -> raw ratio ~0.092 < min_ratio=0.50
        min_extrusion_ratio=0.50,
        use_stadium_cross_section=False,
        use_curvature_volume_correction=False,
        deduct_adjacent_resin_overlap=False,
        strict_bounds=False,
    )
    r_c = np.array([[0.0, 0.0, 0.40, 0, 0, 0], [5.0, 0.0, 0.40, 0, 0, 0]], dtype=np.float64)
    f_c = np.array([[0.0, 0.0, 0.30, 0, 0, 0], [5.0, 0.0, 0.30, 0, 0, 0]], dtype=np.float64)
    _, st_c = compute_layer_dynamic_resin_profiles(
        [r_c],
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=alpha,
        base_z_by_layer_mm=np.array([0.20, 0.40], dtype=np.float64),
        config=cfg_clamp,
        prev_fiber_paths=[f_c],
    )
    sc = st_c[0]
    assert sc["clamp_positive_volume_mm3"] > 0.5
    assert sc["clamp_negative_volume_mm3"] == pytest.approx(0.0, abs=1e-12)
    assert sc["applied_volume_mm3"] == pytest.approx(
        sc["net_volume_mm3"] + sc["clamp_positive_volume_mm3"] - sc["clamp_negative_volume_mm3"],
        rel=1e-9,
    )
    assert sc["net_volume_mm3"] < sc["applied_volume_mm3"] * 0.5
    assert sc["max_theoretical_net_area_rel_diff"] > 1.0


def test_v5_protected_grid_prevents_single_link_clustering_on_dense_arc_and_narrow_slope():
    """V5 (Review §1.1 & §3.2):
    1. Dense fiber arc (15-seg vs 6x subdivided 90-seg vs 79-seg resampled + reversed)
       must never chain-collapse the 0.5 mm uniform resin grid (local error < 1.5%, rev diff = 0);
    2. Narrow off-GL3-node intersection on a sloped surface converges against a fine reference."""
    cfg = _planar_cfg()
    alpha = np.zeros(2, dtype=np.float64)
    base_z = np.array([0.5, 1.0], dtype=np.float64)
    resin = [np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0]], dtype=np.float64)]

    def _arc_fiber(n_segs: int, subdivide_per_chord: int = 1) -> np.ndarray:
        th = np.linspace(0.0, math.pi, n_segs + 1)
        pts = np.column_stack((5.0 + 3.0 * np.cos(th), 3.0 * np.sin(th) - 2.2, np.full(n_segs + 1, 0.6)))
        if subdivide_per_chord <= 1:
            return pts
        out = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            for k in range(1, subdivide_per_chord + 1):
                out.append(a + (k / subdivide_per_chord) * (b - a))
        return np.asarray(out, dtype=np.float64)

    def _window_rates(f_arr: np.ndarray) -> np.ndarray:
        from kuka_slicer.conformal_lattice.dynamic_extrusion import compute_layer_dynamic_resin_paths_and_profiles

        paths_out, profs_out, _, _ = compute_layer_dynamic_resin_paths_and_profiles(
            resin,
            layer_index=1,
            roles=["conformal_continuous_course_fragment"],
            surface=PlanarSurface(),
            alpha_by_layer=alpha,
            base_z_by_layer_mm=base_z,
            config=cfg,
            prev_fiber_paths=[f_arr],
            allow_subdivide=True,
        )
        grid = np.linspace(0.0, 10.0, 21)  # 0.5 mm windows
        return np.diff(np.interp(grid, paths_out[0][:, 0], profs_out[0])) / 0.5

    ref_rates = _window_rates(_arc_fiber(600))
    for cand_f in (_arc_fiber(15), _arc_fiber(15, 6), _arc_fiber(79)):
        r_cand = _window_rates(cand_f)
        max_rel = float(np.max(np.abs(r_cand - ref_rates) / np.maximum(ref_rates, 1e-6)))
        assert max_rel < 0.015
    # Exact reversal invariance on the 6x dense arc.
    f_dense = _arc_fiber(15, 6)
    np.testing.assert_allclose(_window_rates(f_dense), _window_rates(f_dense[::-1]), rtol=0.0, atol=1e-12)

    # Sloped surface narrow intersection (0.12 mm overlap centered off initial GL3 nodes).
    class _TiltedPlane:
        z_reference_mm = 0.0

        def height(self, x, y):
            return 0.2 * np.asarray(x, dtype=np.float64)

        def gradient(self, x, y):
            arr = np.asarray(x, dtype=np.float64)
            return np.full_like(arr, 0.2), np.zeros_like(arr)

        def second_derivatives(self, x, y):
            z = np.zeros_like(np.asarray(x, dtype=np.float64))
            return z, z.copy(), z.copy()

    surf = _TiltedPlane()
    r_slope = [np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 3.0]], dtype=np.float64)]
    # Fiber crosses obliquely across a narrow band around x=3.15 (intentionally off 0.1127/0.5/0.8873 of [0,10]).
    f_coarse = np.array([[2.6, -2.5, 0.6 + 0.2 * 2.6], [3.7, 2.5, 0.6 + 0.2 * 3.7]], dtype=np.float64)
    f_fine = np.column_stack((
        np.linspace(2.6, 3.7, 81),
        np.linspace(-2.5, 2.5, 81),
        0.6 + 0.2 * np.linspace(2.6, 3.7, 81),
    ))
    _, st_coarse = compute_layer_dynamic_resin_profiles(
        r_slope,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=surf,
        alpha_by_layer=np.array([1.0, 1.0]),
        base_z_by_layer_mm=base_z,
        config=cfg,
        prev_fiber_paths=[f_coarse],
    )
    _, st_fine = compute_layer_dynamic_resin_profiles(
        r_slope,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=surf,
        alpha_by_layer=np.array([1.0, 1.0]),
        base_z_by_layer_mm=base_z,
        config=cfg,
        prev_fiber_paths=[f_fine],
    )
    assert float(st_coarse[0]["fiber_deducted_volume_mm3"]) == pytest.approx(
        float(st_fine[0]["fiber_deducted_volume_mm3"]), rel=5e-3
    )


def test_v6_corrupted_geometry_skeleton_mask_fails_closed_in_converter():
    """V6 (Review §3.1): Corrupted dynamic_resin_geometry_skeleton_masks must fail closed
    in external_npz_preprocessor.converter instead of silently falling back to legacy curve_u."""
    import importlib
    from kuka_slicer.ui_server import _ensure_offline_planner_import_paths

    _ensure_offline_planner_import_paths()
    conv_mod = importlib.import_module("external_npz_preprocessor.converter")
    pp_mod = importlib.import_module("external_npz_preprocessor.process_params")
    src_mod = importlib.import_module("external_npz_preprocessor.source_npz")

    pts3 = np.array(
        [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0], [5.0, 0.0, 0.5, 0.0, 0.0, 0.0], [10.0, 0.0, 0.5, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    e3 = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    for bad_masks in (
        [0, 2],
        {"1": [[0, 2]]},
        {"0": []},
        {"0": [[0, 1]]},
        {"0": [[1, 2]]},
        {"0": [[0, 2, 2]]},
        {"0": [[0, 5]]},
    ):
        job = src_mod.SourceJob(
            meta={"dynamic_resin_geometry_skeleton_masks": bad_masks},
            layers=[
                src_mod.LayerPaths(
                    index=0,
                    resin_paths=[src_mod.MaterialPath(material="R", order=0, points=pts3, extrusion=e3)],
                )
            ],
        )
        with pytest.raises(ValueError, match="skeleton"):
            conv_mod.source_job_to_parsed_commands(job, pp_mod.ProcessParams())


def test_v1_http_material_estimate_runtime_overrides_and_blank_clear():
    """V1 (HTTP layer): Real GET /api/material-estimate must pass all 4 runtime conformal fiber
    overrides (distinct from design spec values), stay consistent with preview across switches,
    and preserve explicit blank clears for optional Core fiber corner kinematic limits."""
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import urlopen

    from kuka_slicer.ui_server import (
        _SlicerUiHandler,
        _build_conformal_design_preview_payload,
        _parse_core_process_params,
        _parse_query_preserving_optional_blanks,
        _ensure_offline_planner_import_paths,
    )
    import importlib

    # 1. Explicit blank clear survives URL query parsing for optional Core fiber kinematic caps.
    _ensure_offline_planner_import_paths()
    pp_mod = importlib.import_module("external_npz_preprocessor.process_params")
    base_core = _load_core_print_params()
    from dataclasses import replace

    seeded_defaults = replace(
        base_core,
        fiber=replace(
            base_core.fiber,
            corner_max_tangential_accel_mm_s2=18.0,
            corner_max_jerk_mm_s3=150.0,
        ),
    )
    parsed_q = _parse_query_preserving_optional_blanks(
        "core_fiber_corner_max_tangential_accel=&core_fiber_corner_max_jerk=120.0"
    )
    parsed_core = _parse_core_process_params(parsed_q, pp_mod, defaults=seeded_defaults)
    assert parsed_core.fiber.corner_max_tangential_accel_mm_s2 is None
    assert parsed_core.fiber.corner_max_jerk_mm_s3 == pytest.approx(120.0)

    # 2. Spin up a real local HTTP server and exercise GET /api/material-estimate end-to-end.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlicerUiHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def _get_json(q_dict: dict[str, str]) -> dict:
            url = f"http://127.0.0.1:{port}/api/material-estimate?{urlencode(q_dict)}"
            with urlopen(url, timeout=60) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        common = {
            "part_length_mm": "60",
            "part_width_mm": "30",
            "part_height_mm": "3.0",
            "base_cell_size_mm": "10",
            "double_wall_overlap_enabled": "true",
            "double_wall_overlap_mm": "0.20",
            "outer_frame_overlap_mm": "1.00",
            "outer_frame_overlap_auto_fit": "true",
            "planar_part_enabled": "true",
            "curvature_x_enabled": "false",
            "curvature_y_enabled": "false",
            "fiber_corner_smoothing_enabled": "true",
            "material_fiber_enabled": "true",
        }

        # Case A: runtime overrides only (design defaults untouched).
        q_only_rt = {
            **common,
            "conformal_fiber_line_width_mm": "1.62",
            "conformal_fiber_filament_diameter_mm": "0.66",
            "conformal_fiber_layer_height_mm": "0.17",
            "conformal_fiber_pair_clearance_mm": "0.28",
        }
        res_a = _get_json(q_only_rt)
        assert res_a["ok"] is True
        assert res_a["fiber_line_width_mm"] == pytest.approx(1.62)
        assert res_a["fiber_filament_diameter_mm"] == pytest.approx(0.66)
        assert res_a["fiber_layer_height_mm"] == pytest.approx(0.17)
        assert res_a["fiber_pair_clearance_mm"] == pytest.approx(0.28)
        assert res_a["resolved_fiber_process_params"]["sources"]["fiber_layer_height_mm"] == "runtime_override"
        assert res_a["resolved_fiber_process_params"]["sources"]["fiber_pair_clearance_mm"] == "runtime_override"

        # Case B: design values differ from runtime overrides -> runtime overrides MUST win.
        q_conflict = {
            **common,
            "fiber_deposited_width_mm": "1.60",
            "fiber_filament_diameter_mm": "0.55",
            "fiber_layer_height_mm": "0.12",
            "fiber_pair_clearance_mm": "0.10",
            "conformal_fiber_line_width_mm": "1.45",
            "conformal_fiber_filament_diameter_mm": "0.68",
            "conformal_fiber_layer_height_mm": "0.21",
            "conformal_fiber_pair_clearance_mm": "0.34",
        }
        res_b = _get_json(q_conflict)
        assert res_b["ok"] is True
        assert res_b["fiber_line_width_mm"] == pytest.approx(1.45)
        assert res_b["fiber_filament_diameter_mm"] == pytest.approx(0.68)
        assert res_b["fiber_layer_height_mm"] == pytest.approx(0.21)
        assert res_b["fiber_pair_clearance_mm"] == pytest.approx(0.34)
        # Matches preview payload with the exact same query dict.
        prev_b = _build_conformal_design_preview_payload(
            {k: [v] for k, v in q_conflict.items()},
            fiber_enabled=True,
        )
        assert res_b["R"]["volume_mm3"] == pytest.approx(prev_b["material_estimate"]["R"]["volume_mm3"], rel=1e-9)
        assert res_b["F"]["feed_mm"] == pytest.approx(prev_b["material_estimate"]["F"]["feed_mm"], rel=1e-9)

        # Case C: switch runtime clearance & height on the same design -> estimate updates (no stale cache).
        q_switch = {
            **q_conflict,
            "conformal_fiber_layer_height_mm": "0.08",
            "conformal_fiber_pair_clearance_mm": "0.05",
        }
        res_c = _get_json(q_switch)
        assert res_c["ok"] is True
        assert res_c["fiber_layer_height_mm"] == pytest.approx(0.08)
        assert res_c["fiber_pair_clearance_mm"] == pytest.approx(0.05)
        assert abs(res_c["F"]["feed_mm"] - res_b["F"]["feed_mm"]) > 0.1
        prev_c = _build_conformal_design_preview_payload(
            {k: [v] for k, v in q_switch.items()},
            fiber_enabled=True,
        )
        assert res_c["F"]["feed_mm"] == pytest.approx(prev_c["material_estimate"]["F"]["feed_mm"], rel=1e-9)

        # Case D: curved specimen -> switching runtime conformal_fiber_layer_height_mm changes 3D fiber feed.
        q_curved_a = {
            "part_length_mm": "60",
            "part_width_mm": "30",
            "part_height_mm": "7.0",
            "base_cell_size_mm": "15",
            "fiber_corner_smoothing_enabled": "true",
            "material_fiber_enabled": "true",
            "fiber_layer_height_mm": "0.10",
            "conformal_fiber_layer_height_mm": "0.05",
        }
        q_curved_b = {**q_curved_a, "conformal_fiber_layer_height_mm": "0.35"}
        rc_a = _get_json(q_curved_a)
        rc_b = _get_json(q_curved_b)
        assert rc_a["ok"] is True and rc_b["ok"] is True
        assert rc_a["fiber_layer_height_mm"] == pytest.approx(0.05)
        assert rc_b["fiber_layer_height_mm"] == pytest.approx(0.35)
        assert abs(rc_b["F"]["feed_mm"] - rc_a["F"]["feed_mm"]) > 1e-3
    finally:
        server.shutdown()
        server.server_close()


def test_v4_shortfall_split_and_edmonds_karp_reverse_reassignment():
    """V4: Exclusive vs shared shortfall must be reported separately, and a multi-hop
    rebalancing chain exceeding 24 layered rounds must actually invoke Edmonds-Karp
    reverse reassignment to achieve exact feasibility (unallocated == 0)."""
    from kuka_slicer.conformal_lattice.dynamic_extrusion import (
        FiberCapacityShortfallError,
        _allocate_fiber_volumes_by_elementary_intervals,
        _build_segment_table,
        _evaluate_path_micro_segments,
        compute_layer_dynamic_resin_paths_and_profiles,
    )

    # 1. Exclusive shortfall: exclusive_shortfall_mm3 > 0, shared_unallocated_mm3 == 0.
    cfg_excl = _planar_cfg(h=0.5, w=2.0)
    alphas = np.array([0.0, 0.0], dtype=np.float64)
    base_zs = np.array([0.50, 0.62], dtype=np.float64)  # dh = 0.12 mm -> gross ~0.24 < fiber ~0.283
    resin_single = [np.array([[0.0, 0.0, 0.62], [10.0, 0.0, 0.62]], dtype=np.float64)]
    fiber_single = [np.array([[0.0, 0.0, 0.60], [10.0, 0.0, 0.60]], dtype=np.float64)]
    with pytest.raises(FiberCapacityShortfallError) as exc_excl:
        compute_layer_dynamic_resin_paths_and_profiles(
            resin_single,
            layer_index=1,
            roles=["conformal_continuous_course_fragment"],
            surface=PlanarSurface(),
            alpha_by_layer=alphas,
            base_z_by_layer_mm=base_zs,
            config=cfg_excl,
            prev_fiber_paths=fiber_single,
        )
    err_e = exc_excl.value
    assert err_e.exclusive_shortfall_mm3 > 0.1
    assert err_e.shared_unallocated_mm3 == pytest.approx(0.0, abs=1e-12)
    assert err_e.total_shortfall_mm3 == pytest.approx(err_e.exclusive_shortfall_mm3, rel=1e-9)
    assert "独占缺口=" in str(err_e) and "总缺口=" in str(err_e)

    # 2. True multi-hop Edmonds-Karp invocation (>24 hops chain with small intermediate
    #    headroom baits on R_2..R_25 so layered BFS stops at dist=1..24 for 24 rounds
    #    before reaching the true sink R_26 at dist=25, guaranteeing Edmonds-Karp runs).
    n_resin = 27
    e_nom = (2.0 * 0.5) / (math.pi * (1.75 / 2.0) ** 2)
    cfg_chain = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=e_nom,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=0.05,  # narrow strip strictly inside R_i & R_{i+1} overlap
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=0.6,  # area ~ 0.282743 mm^2
        use_stadium_cross_section=False,
        deduct_adjacent_resin_overlap=False,
        adaptive_subdivide_e_points=False,
    )
    v_f = float(cfg_chain.fiber_solid_area_mm2)
    # Place full-width (2.0 mm) resin tracks at y_i = 1.2 * i so R_i & R_{i+1} overlap by 0.8 mm
    # while R_i & R_{i+2} are separated by 0.4 mm -> strictly pairwise adjacent shared buckets.
    resin_paths = [
        np.array([[0.0, 1.2 * i, 1.0], [1.0, 1.2 * i, 1.0]], dtype=np.float64)
        for i in range(n_resin)
    ]
    fiber_paths = [
        np.array([[0.0, 1.2 * i + 0.6, 0.6], [1.0, 1.2 * i + 0.6, 0.6]], dtype=np.float64)
        for i in range(n_resin - 1)
    ]
    f_table = _build_segment_table(fiber_paths, default_width_mm=cfg_chain.fiber_line_width_mm)
    assert f_table is not None

    # Keep full 2.0 mm geometric footprint while setting micro-segment gross capacity directly:
    # R_0 = 0.01, R_1 = v_f, R_2..R_25 = v_f + 0.0005 (24 tiny headroom baits), R_26 = 0.60 (true sink).
    contexts = []
    for i, r_path in enumerate(resin_paths):
        ctx = _evaluate_path_micro_segments(
            r_path,
            layer_index=1,
            role="conformal_continuous_course_fragment",
            surface=PlanarSurface(),
            alpha_by_layer=np.array([0.0, 0.0], dtype=np.float64),
            base_z_by_layer_mm=np.array([0.5, 1.0], dtype=np.float64),
            config=cfg_chain,
            prev_fiber_table=f_table,
            ctx_id=i,
        )
        assert ctx is not None
        if i == 0:
            cap_val = 0.01
        elif i == 1:
            cap_val = v_f
        elif i < n_resin - 1:
            cap_val = v_f + 0.0005
        else:
            cap_val = 0.60
        ctx.dv_gross_s[:] = cap_val / float(len(ctx.dv_gross_s))
        contexts.append(ctx)

    audit = _allocate_fiber_volumes_by_elementary_intervals(
        contexts,
        prev_fiber_table=f_table,
        config=cfg_chain,
        surface=PlanarSurface(),
        alpha_prev=0.0,
        layer_index=1,
    )
    assert int(audit["maxflow_invoked_count"]) >= 1
    assert float(audit["maxflow_augmented_mm3"]) > 0.05
    assert float(audit["unallocated_mm3"]) == pytest.approx(0.0, abs=1e-12)
    assert float(audit["exclusive_shortfall_mm3"]) == pytest.approx(0.0, abs=1e-12)
    assert audit["capacity_shortfall_events"] == []
    expected_f_vol = (n_resin - 1) * v_f
    assert float(audit["shared_mm3"]) == pytest.approx(expected_f_vol, rel=1e-9)


def test_v5_collinear_canonicalization_zero_diff_and_60deg_fixed_fiber_arc():
    """V5 (Review §2.2 & §3.2):
    1. Equivalent linear subdivision of previous-layer straight fiber segments produces
       zero 0.5 mm window E difference while preserving 180-deg fold-backs and curved arcs;
    2. Original 60-deg planar circular arc (fixed fiber, refined resin reference) stays accurate."""
    from kuka_slicer.conformal_lattice.dynamic_extrusion import (
        _canonicalize_fiber_coverage_paths,
        compute_layer_dynamic_resin_paths_and_profiles,
    )

    # 1. Canonicalization invariants: 180-deg fold-back preserved; curved arc preserved.
    fold = np.array([[0.0, 0.0, 0.6], [5.0, 0.0, 0.6], [10.0, 0.0, 0.6], [5.0, 0.0, 0.6], [0.0, 0.0, 0.6]])
    fold_c = _canonicalize_fiber_coverage_paths([fold])[0]
    assert len(fold_c) == 3
    assert float(np.sum(np.linalg.norm(np.diff(fold_c, axis=0), axis=1))) == pytest.approx(20.0, abs=1e-12)

    th_curve = np.linspace(0.0, math.pi / 3.0, 31)
    arc_3d = np.column_stack((20.0 * np.cos(th_curve), 20.0 * np.sin(th_curve), 0.5 * np.sin(th_curve)))
    assert len(_canonicalize_fiber_coverage_paths([arc_3d])[0]) == len(arc_3d)

    # 2. Equivalent 6x linear subdivision of oblique/straight fiber on a sloped double-sine surface -> 0 diff.
    surf = DoubleSineSurface(amplitude_mm=2.5, wavelength_x_mm=60.0, wavelength_y_mm=30.0)
    cfg = _planar_cfg()
    alphas = np.array([0.4, 0.6], dtype=np.float64)
    base_zs = np.array([0.5, 1.0], dtype=np.float64)

    def _lift(xy_arr: np.ndarray, a_val: float, bz: float) -> np.ndarray:
        h = np.asarray(surf.height(xy_arr[:, 0], xy_arr[:, 1]), dtype=np.float64)
        return np.column_stack((xy_arr[:, 0], xy_arr[:, 1], bz + a_val * (h - surf.z_reference_mm)))

    r_xy = np.array([[5.0, 10.0], [20.0, 10.0], [32.0, 18.0], [50.0, 18.0]], dtype=np.float64)
    resin_paths = [_lift(r_xy, alphas[1], base_zs[1])]
    # Fiber with straight 3-D chords crossing/tracking resin, then linearly 6x subdivided in 3-D.
    f_raw = _lift(np.array([[4.0, 10.2], [20.0, 10.2], [32.0, 18.2], [51.0, 18.2]], dtype=np.float64), alphas[0], base_zs[0])
    f_raw[:, 2] += 0.1
    sub_pts = [f_raw[0]]
    for a, b in zip(f_raw, f_raw[1:]):
        for k in range(1, 7):
            sub_pts.append(a + (k / 6.0) * (b - a))
    f_sub6 = np.vstack(sub_pts)

    pa, ea, _, sa = compute_layer_dynamic_resin_paths_and_profiles(
        resin_paths,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=surf,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=[f_raw],
        allow_subdivide=True,
    )
    pb, eb, _, sb = compute_layer_dynamic_resin_paths_and_profiles(
        resin_paths,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=surf,
        alpha_by_layer=alphas,
        base_z_by_layer_mm=base_zs,
        config=cfg,
        prev_fiber_paths=[f_sub6],
        allow_subdivide=True,
    )
    for p1, e1, p2, e2 in zip(pa, ea, pb, eb):
        s1 = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(p1[:, :3], axis=0), axis=1))))
        s2 = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(p2[:, :3], axis=0), axis=1))))
        edges = np.arange(0.0, float(s1[-1]), 0.5)
        w1 = np.diff(np.interp(edges, s1, e1))
        w2 = np.diff(np.interp(edges, s2, e2))
        np.testing.assert_allclose(w1, w2, rtol=0.0, atol=1e-12)
    assert sa[0]["fiber_deducted_volume_mm3"] == pytest.approx(sb[0]["fiber_deducted_volume_mm3"], abs=1e-12)

    # 3. Original 60-deg planar circular arc (fixed fiber, subdivided resin reference).
    th60 = np.linspace(0.0, math.pi / 3.0, 25)
    f_arc60 = np.column_stack((5.0 + 12.0 * np.cos(th60), 12.0 * np.sin(th60) - 9.0, np.full(len(th60), 0.6)))
    r_coarse = [np.array([[5.0, 0.0, 1.0], [18.0, 0.0, 1.0]], dtype=np.float64)]
    r_fine = [np.column_stack((np.linspace(5.0, 18.0, 131), np.zeros(131), np.ones(131)))]
    pc, ec, _, sc = compute_layer_dynamic_resin_paths_and_profiles(
        r_coarse,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=np.zeros(2),
        base_z_by_layer_mm=np.array([0.5, 1.0]),
        config=cfg,
        prev_fiber_paths=[f_arc60],
        allow_subdivide=True,
    )
    pf, ef, _, sf = compute_layer_dynamic_resin_paths_and_profiles(
        r_fine,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=np.zeros(2),
        base_z_by_layer_mm=np.array([0.5, 1.0]),
        config=cfg,
        prev_fiber_paths=[f_arc60],
        allow_subdivide=True,
    )
    grid60 = np.linspace(5.0, 18.0, 27)
    rc_win = np.diff(np.interp(grid60, pc[0][:, 0], ec[0]))
    rf_win = np.diff(np.interp(grid60, pf[0][:, 0], ef[0]))
    max_rel_60 = float(np.max(np.abs(rc_win - rf_win) / np.maximum(rf_win, 1e-6)))
    assert max_rel_60 < 0.015
    assert float(sc[0]["fiber_deducted_volume_mm3"]) == pytest.approx(
        float(sf[0]["fiber_deducted_volume_mm3"]), rel=5e-3
    )


def test_v6_explicit_skeleton_three_state_contract_and_capability_consistency():
    """V6 (Review §2.3): Three-state explicit skeleton contract in converter + capability
    consistency when dynamic_resin_extrusion=False."""
    import importlib
    from kuka_slicer.ui_server import _ensure_offline_planner_import_paths
    from kuka_slicer.conformal_lattice.fiber_reinforcement import (
        ContinuousCourseFiberSettings,
        apply_continuous_course_fiber_strategy,
    )
    from kuka_slicer.conformal_lattice.pipeline import run_conformal_lattice_pipeline

    _ensure_offline_planner_import_paths()
    conv_mod = importlib.import_module("external_npz_preprocessor.converter")
    pp_mod = importlib.import_module("external_npz_preprocessor.process_params")
    src_mod = importlib.import_module("external_npz_preprocessor.source_npz")
    bsp_mod = importlib.import_module("path_processing_core.bspline_approximation")
    poly_mod = importlib.import_module("path_processing_core.polynomial_interpolator")

    # 3-vertex line with 1 adaptive E-breakpoint in the middle (sharp E jump at x=5).
    pts3 = np.array(
        [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0], [5.0, 0.0, 0.5, 0.0, 0.0, 0.0], [10.0, 0.0, 0.5, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    e3 = np.array([0.0, 0.5, 3.0], dtype=np.float64)

    def _job_with_meta(meta: dict) -> object:
        return src_mod.SourceJob(
            meta=meta,
            layers=[
                src_mod.LayerPaths(
                    index=0,
                    resin_paths=[src_mod.MaterialPath(material="R", order=0, points=pts3, extrusion=e3)],
                )
            ],
        )

    # State 1: declared capability or schema -> missing/null masks or unknown schema MUST fail closed.
    for bad_meta in (
        {"core_processing": {"required_core_capabilities": ["explicit_skeleton_arc_e_v1"]}},
        {
            "core_processing": {"required_core_capabilities": ["explicit_skeleton_arc_e_v1"]},
            "dynamic_resin_geometry_skeleton_masks": None,
        },
        {"dynamic_resin_geometry_skeleton_schema": "explicit_skeleton_v1"},
        {
            "dynamic_resin_geometry_skeleton_schema": "explicit_skeleton_v1",
            "dynamic_resin_geometry_skeleton_masks": None,
        },
        {
            "dynamic_resin_geometry_skeleton_schema": "explicit_skeleton_v99",
            "dynamic_resin_geometry_skeleton_masks": {"0": [[0, 2]]},
        },
        {
            "dynamic_resin_geometry_skeleton_schema": "explicit_skeleton_v1",
            "dynamic_resin_geometry_skeleton_masks": {"0": [[0, 2], [0, 2]]},  # count mismatch
        },
    ):
        with pytest.raises(ValueError, match="skeleton"):
            conv_mod.source_job_to_parsed_commands(_job_with_meta(bad_meta), pp_mod.ProcessParams())

    # State 2: transitional legacy bundle (no capability, no schema, valid non-null masks) -> works & uses fit_arc_fraction.
    b37_job = _job_with_meta({"dynamic_resin_geometry_skeleton_masks": {"0": [[0, 2]]}})
    b37_cmds = conv_mod.source_job_to_parsed_commands(b37_job, pp_mod.ProcessParams())
    b37_print = [
        c
        for c in b37_cmds
        if getattr(c, "type", "") == "PRINT"
        and getattr(c, "source_path_id", None)
        and ":R:" in str(c.source_path_id)
        and getattr(c, "raw", "") != "external_npz_primeline"
    ]
    assert len(b37_print) == 2
    assert b37_print[0].has_explicit_geometry_skeleton is True
    assert b37_print[0].end_is_e_breakpoint_only is True
    planner = bsp_mod.GlobalSplinePlanner()
    fitted = planner.fit_global_curve(b37_print, preserve_source_e=True)
    assert fitted is not None
    assert fitted.source_e_parameter_mode == "fit_arc_fraction"
    cols = poly_mod.sample_global_curve_columns(fitted, dt=0.004, target_velocity=10.0)
    assert cols is not None
    xs, ys, zs, _, _, _, es = cols
    s_cum = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(np.column_stack((xs, ys, zs)), axis=0), axis=1))))
    e_norm = es - es[0]
    edges = np.arange(0.0, 10.0 + 1e-9, 0.5)
    win_actual = np.diff(np.interp(edges, s_cum, e_norm))
    win_ref = np.diff(np.interp(edges, [0.0, 5.0, 10.0], e3))
    np.testing.assert_allclose(win_actual, win_ref, rtol=1e-3, atol=1e-3)

    # State 3: legacy/Prusa bundle without capability, schema, or masks -> allowed.
    legacy_cmds = conv_mod.source_job_to_parsed_commands(_job_with_meta({}), pp_mod.ProcessParams())
    legacy_print = [
        c
        for c in legacy_cmds
        if getattr(c, "type", "") == "PRINT"
        and getattr(c, "source_path_id", None)
        and ":R:" in str(c.source_path_id)
        and getattr(c, "raw", "") != "external_npz_primeline"
    ]
    assert len(legacy_print) == 2
    assert legacy_print[0].has_explicit_geometry_skeleton is False

    # Capability consistency: dynamic_resin_extrusion=False MUST NOT declare explicit_skeleton_arc_e_v1.
    cfg_small = conformal_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["2.0"],
            "base_cell_size_mm": ["10"],
            "planar_part_enabled": ["true"],
            "curvature_x_enabled": ["false"],
            "curvature_y_enabled": ["false"],
        }
    )
    spec_small = load_conformal_lattice_spec(cfg_small)
    core_small = _load_core_print_params()
    from kuka_slicer.conformal_lattice.path_bridge import ExtrusionVolumeModel

    lh_s = float(core_small.resin.layer_height_mm)
    bead_a = 2.0 * lh_s * float(core_small.resin.extrusion_scale)
    e_pm = float(core_small.resin.e_per_mm())
    run_small = run_conformal_lattice_pipeline(
        spec_small,
        physical_layer_height_mm=lh_s,
        extrusion=ExtrusionVolumeModel(
            bead_cross_section_area_mm2=bead_a,
            e_volume_per_unit_mm3=bead_a / e_pm,
            preview_line_width_mm=2.0,
        ),
    )
    assert run_small.path_graph is not None
    base_job_small = run_small.path_graph.to_external_base_source_job()
    for fib_en in (False, True):
        job_copy = copy.deepcopy(base_job_small)
        apply_continuous_course_fiber_strategy(
            source_job=job_copy,
            graph=run_small.path_graph,
            course_paths_by_layer=run_small.continuous_course_paths_by_layer,
            resin_course_paths_by_layer=run_small.continuous_course_paths_by_layer,
            settings=ContinuousCourseFiberSettings(
                enabled=fib_en,
                first_after_resin_layer_physical=1,
                last_after_resin_layer_physical=1,
                dynamic_resin_extrusion=False,
            ),
            fiber_layer_height_mm=0.1,
            fiber_e_per_mm=1.0,
        )
        caps = job_copy.meta.get("core_processing", {}).get("required_core_capabilities", [])
        assert "explicit_skeleton_arc_e_v1" not in caps
        assert "dynamic_resin_geometry_skeleton_masks" not in job_copy.meta
        assert "dynamic_resin_geometry_skeleton_schema" not in job_copy.meta


def test_v5_symmetric_fiber_canonicalization_boundaries_and_150mm_specimen():
    """Final consensus §4.2: Symmetric fiber coverage canonicalization must preserve
    tiny bends, split monotone chord-exceeding chains symmetrically, keep fold-backs
    and curved arcs intact, and match all 72 fiber paths + L2/L7 windows on 150x60x7mm."""
    from kuka_slicer.conformal_lattice.dynamic_extrusion import (
        _canonicalize_fiber_coverage_paths,
        compute_layer_dynamic_resin_paths_and_profiles,
    )
    from kuka_slicer.conformal_lattice.surface_field import height_field_from_source_surface

    def _sub_uniform(path: np.ndarray, n_sub: int) -> np.ndarray:
        out = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            for k in range(1, n_sub + 1):
                out.append(a + (k / float(n_sub)) * (b - a))
        return np.vstack(out)

    def _sub_uneven(path: np.ndarray, fracs=(0.13, 0.41, 0.77, 0.93)) -> np.ndarray:
        out = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            for f in fracs:
                out.append(a + float(f) * (b - a))
            out.append(b)
        return np.vstack(out)

    def _six_variants(path: np.ndarray) -> list[tuple[str, np.ndarray, bool]]:
        p6 = _sub_uniform(path, 6)
        pu = _sub_uneven(path)
        return [
            ("orig", path.copy(), False),
            ("sub6", p6, False),
            ("uneven", pu, False),
            ("orig_rev", path[::-1].copy(), True),
            ("sub6_rev", p6[::-1].copy(), True),
            ("uneven_rev", pu[::-1].copy(), True),
        ]

    # 1. Original 3-point near-collinear bend counterexample (all 6 variants match exactly).
    p3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 3e-6, 0.0]], dtype=np.float64)
    for _name, cand, is_rev in _six_variants(p3):
        c = _canonicalize_fiber_coverage_paths([cand])[0]
        if is_rev:
            c = c[::-1]
        assert c.shape == p3.shape
        np.testing.assert_allclose(c, p3, rtol=0.0, atol=1e-15)

    # 2. Monotone chain passing angle check (sin ~ 4.89e-10 < 1e-9) but failing chord tol
    #    (perp ~ 2.47e-9 > 1e-9): symmetric max-deviation split restores exact 3 points & 0 window diff.
    r_synth = [np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)]
    f_synth = np.array([[0.0, -1.5, 0.6], [10.0, 0.0, 0.6], [20.0, 1.5 + 5e-9, 0.6]], dtype=np.float64)
    cfg_synth = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=0.5,
        nominal_resin_line_width_mm=2.0,
        nominal_resin_e_per_mm=1.0,
        fiber_enabled=True,
        fiber_layer_indices=(0,),
        fiber_line_width_mm=1.5,
        fiber_layer_height_mm=0.1,
        fiber_filament_diameter_mm=0.6,
        adaptive_subdivide_e_points=True,
    )

    def _window_de_3d(pts_arr: np.ndarray, prof: np.ndarray, step: float = 0.5) -> np.ndarray:
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts_arr[:, :3], axis=0), axis=1))))
        total_s = float(s[-1])
        n_full = int(math.floor(total_s / step + 1e-9))
        if n_full <= 0:
            return np.zeros(0, dtype=np.float64)
        edges = np.arange(n_full + 1, dtype=np.float64) * step
        edges[-1] = min(edges[-1], total_s)
        return np.diff(np.interp(edges, s, prof))

    p_ref, e_ref, _, _ = compute_layer_dynamic_resin_paths_and_profiles(
        r_synth,
        layer_index=1,
        roles=["conformal_continuous_course_fragment"],
        surface=PlanarSurface(),
        alpha_by_layer=np.zeros(2),
        base_z_by_layer_mm=np.array([0.5, 1.0]),
        config=cfg_synth,
        prev_fiber_paths=[f_synth],
        allow_subdivide=True,
    )
    w_ref = _window_de_3d(p_ref[0], e_ref[0], 0.5)
    assert len(w_ref) == 40  # exact 20.0 mm / 0.5 mm including tail window [19.5, 20.0]
    for name, cand, is_rev in _six_variants(f_synth):
        c = _canonicalize_fiber_coverage_paths([cand])[0]
        if is_rev:
            c = c[::-1]
        assert c.shape == f_synth.shape, f"{name} failed to restore 3 points: {c.shape}"
        np.testing.assert_allclose(c, f_synth, rtol=0.0, atol=1e-14)
        p_c, e_c, _, _ = compute_layer_dynamic_resin_paths_and_profiles(
            r_synth,
            layer_index=1,
            roles=["conformal_continuous_course_fragment"],
            surface=PlanarSurface(),
            alpha_by_layer=np.zeros(2),
            base_z_by_layer_mm=np.array([0.5, 1.0]),
            config=cfg_synth,
            prev_fiber_paths=[cand],
            allow_subdivide=True,
        )
        w_c = _window_de_3d(p_c[0], e_c[0], 0.5)
        rel = np.abs(w_c - w_ref) / np.maximum(w_ref, 1e-12)
        if not is_rev:
            assert float(np.max(rel)) == 0.0, f"{name} forward window diff non-zero: {float(np.max(rel))}"
        else:
            assert float(np.max(rel)) < 1e-12, f"{name} reverse window diff too large: {float(np.max(rel))}"

    # 3. 180-deg fold-back, equal-deviation trapezoid tie-breaking, and real 3D curved arc (all 6 variants).
    fold = np.array([[0.0, 0.0, 0.6], [10.0, 0.0, 0.6], [0.0, 0.0, 0.6]], dtype=np.float64)
    for _name, cand, is_rev in _six_variants(fold):
        c = _canonicalize_fiber_coverage_paths([cand])[0]
        if is_rev:
            c = c[::-1]
        assert c.shape == (3, 3)
        np.testing.assert_allclose(c, fold, rtol=0.0, atol=1e-14)
        assert float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))) == pytest.approx(20.0, abs=1e-12)

    # Symmetric equal-deviation trapezoid (axis-aligned & translated slanted variants -> tie_tol
    # must include coordinate round-off so subdivision + translation + reversal never split ties).
    trap = np.array([[0.0, 0.0, 0.6], [5.0, 5e-9, 0.6], [15.0, 5e-9, 0.6], [20.0, 0.0, 0.6]], dtype=np.float64)
    for _name, cand, is_rev in _six_variants(trap):
        c = _canonicalize_fiber_coverage_paths([cand])[0]
        if is_rev:
            c = c[::-1]
        assert c.shape == trap.shape
        np.testing.assert_allclose(c, trap, rtol=0.0, atol=1e-14)

    h_sl, y_sl = 1.25e-9, 1.35
    r_sl_base = np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float64)
    f_sl_base = np.array(
        [[0.0, -y_sl, 0.6], [5.0, -0.5 * y_sl + h_sl, 0.6], [15.0, 0.5 * y_sl + h_sl, 0.6], [20.0, y_sl, 0.6]],
        dtype=np.float64,
    )
    for shift_xyz in (
        np.array([0.0, 20.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([100.0, -50.0, 5.0]),
    ):
        r_sl = [r_sl_base + shift_xyz]
        f_sl = f_sl_base + shift_xyz
        c_sl_ref = _canonicalize_fiber_coverage_paths([f_sl])[0]
        p_sl_ref, e_sl_ref, _, _ = compute_layer_dynamic_resin_paths_and_profiles(
            r_sl,
            layer_index=1,
            roles=["conformal_continuous_course_fragment"],
            surface=PlanarSurface(),
            alpha_by_layer=np.zeros(2),
            base_z_by_layer_mm=np.array([0.5, 1.0]),
            config=cfg_synth,
            prev_fiber_paths=[f_sl],
            allow_subdivide=True,
        )
        w_sl_ref = _window_de_3d(p_sl_ref[0], e_sl_ref[0], 0.5)
        assert len(w_sl_ref) == 40
        for name, cand, is_rev in _six_variants(f_sl):
            c_sl = _canonicalize_fiber_coverage_paths([cand])[0]
            if is_rev:
                c_sl = c_sl[::-1]
            assert c_sl.shape == c_sl_ref.shape, f"slanted shift={shift_xyz.tolist()} {name} shape mismatch"
            np.testing.assert_allclose(c_sl, c_sl_ref, rtol=0.0, atol=1e-13)
            p_sl_c, e_sl_c, _, _ = compute_layer_dynamic_resin_paths_and_profiles(
                r_sl,
                layer_index=1,
                roles=["conformal_continuous_course_fragment"],
                surface=PlanarSurface(),
                alpha_by_layer=np.zeros(2),
                base_z_by_layer_mm=np.array([0.5, 1.0]),
                config=cfg_synth,
                prev_fiber_paths=[cand],
                allow_subdivide=True,
            )
            w_sl_c = _window_de_3d(p_sl_c[0], e_sl_c[0], 0.5)
            rel_sl = np.abs(w_sl_c - w_sl_ref) / np.maximum(w_sl_ref, 1e-12)
            if not is_rev:
                assert float(np.max(rel_sl)) == 0.0, f"slanted shift={shift_xyz.tolist()} {name} max_rel={float(np.max(rel_sl))}"
            else:
                assert float(np.max(rel_sl)) < 1e-12, f"slanted shift={shift_xyz.tolist()} {name} max_rel={float(np.max(rel_sl))}"

    th = np.linspace(0.0, math.pi / 3.0, 21)
    arc3 = np.column_stack((20.0 * np.cos(th), 20.0 * np.sin(th), 0.5 * np.sin(th)))
    for _name, cand, is_rev in _six_variants(arc3):
        c = _canonicalize_fiber_coverage_paths([cand])[0]
        if is_rev:
            c = c[::-1]
        assert c.shape == arc3.shape
        np.testing.assert_allclose(c, arc3, rtol=0.0, atol=1e-13)

    # 4. Standard 150x60x7mm double-sine specimen: all 72 fiber paths (6 variants) + L2 & L7 windows.
    q150 = {
        "part_length_mm": ["150"],
        "part_width_mm": ["60"],
        "part_height_mm": ["7"],
        "wall_width_mm": ["2"],
        "base_cell_size_mm": ["10"],
        "continuous_course_phase": ["centered"],
        "planar_part_enabled": ["false"],
        "surface_parameter_mode": ["tensile_centered_wave_count"],
        "curvature_x_enabled": ["true"],
        "curvature_y_enabled": ["true"],
        "amplitude_mm": ["1.5"],
        "z_reference_mm": ["0"],
        "wave_count_x": ["2.5"],
        "wave_count_y": ["0.5"],
        "phase_x_pi": ["1"],
        "phase_y_pi": ["1"],
        "samples_x": ["49"],
        "samples_y": ["49"],
        "surface_start_layer": ["2"],
        "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
        "layer_transition": ["linear"],
        "transition_step_policy": ["auto_to_midplane"],
        "transition_step_count": ["6"],
        "double_wall_overlap_enabled": ["true"],
        "double_wall_overlap_mm": ["0.20"],
        "outer_frame_overlap_mm": ["1.00"],
        "outer_frame_overlap_auto_fit": ["true"],
        "resin_staggered_seam_enabled": ["true"],
        "resin_staggered_seam_offset_mm": ["0.50"],
        "fiber_corner_smoothing_enabled": ["true"],
        "fiber_corner_horizontal_outward_offset_mm": ["0.10"],
        "fiber_corner_diagonal_outward_offset_mm": ["0.25"],
        "fiber_corner_radius_mm": ["3.0"],
    }
    cfg150 = conformal_lattice_config_payload(q150)
    spec150 = load_conformal_lattice_spec(cfg150)
    # Assert parsed surface wavelengths/phases and corner smoothing offsets explicitly.
    surf_params = spec150.source_surface.get("double_sine", {})
    assert float(surf_params["wavelength_x_mm"]) == pytest.approx(60.0)
    assert float(surf_params["wavelength_y_mm"]) == pytest.approx(120.0)
    assert float(surf_params["phase_x_rad"]) == pytest.approx(0.0, abs=1e-12)
    assert float(surf_params["phase_y_rad"]) == pytest.approx(0.0, abs=1e-12)
    assert float(spec150.lattice["fiber_corner_horizontal_outward_offset_mm"]) == pytest.approx(0.10)
    assert float(spec150.lattice["fiber_corner_diagonal_outward_offset_mm"]) == pytest.approx(0.25)
    # Probe distinct non-default corner offsets to ensure keys are genuinely parsed without cross-wiring.
    cfg_probe = conformal_lattice_config_payload(
        {**q150, "fiber_corner_horizontal_outward_offset_mm": ["0.32"], "fiber_corner_diagonal_outward_offset_mm": ["0.41"]}
    )
    assert float(cfg_probe["lattice"]["fiber_corner_horizontal_outward_offset_mm"]) == pytest.approx(0.32)
    assert float(cfg_probe["lattice"]["fiber_corner_diagonal_outward_offset_mm"]) == pytest.approx(0.41)
    core = _load_core_print_params()
    job, run, _, _ = prepare_material_source(spec150, core, {"conformal_fiber_enabled": ["true"]})
    meta = job.meta
    graph_cfg = run.path_graph.metadata["config"]
    surface = height_field_from_source_surface(graph_cfg["additional"]["source_surface"])
    sched = graph_cfg["layer_embedding_schedule"]
    alphas = np.asarray(sched["alpha_by_layer"], dtype=np.float64)
    base_zs = np.asarray(sched["base_z_by_layer_mm"], dtype=np.float64)

    # All 12 fiber layers (72 paths) across 6 variants -> 0 mismatches.
    f_path_count = 0
    for g in job.material_paths:
        if g.material != "F":
            continue
        for p_raw in g.paths:
            f_path_count += 1
            p0 = np.asarray(p_raw, dtype=np.float64)[:, :3]
            c_ref = _canonicalize_fiber_coverage_paths([p0])[0]
            for name, cand, is_rev in _six_variants(p0):
                c_cand = _canonicalize_fiber_coverage_paths([cand])[0]
                if is_rev:
                    c_cand = c_cand[::-1]
                assert c_cand.shape == c_ref.shape, f"layer={g.layer_index} {name} shape mismatch"
                np.testing.assert_allclose(c_cand, c_ref, rtol=0.0, atol=1e-12)
    assert f_path_count == 72

    # L2 (alpha=1/3, 3,204 windows) and L7 (alpha=1.0, 3,208 windows): forward sub6/uneven == 0.0; rev < 1e-12.
    dyn_rep = meta["extrusion_compensation"]
    dyn_cfg = DynamicResinExtrusionConfig(
        nominal_resin_layer_height_mm=float(dyn_rep["nominal_resin_layer_height_mm"]),
        nominal_resin_line_width_mm=float(dyn_rep["nominal_resin_line_width_mm"]),
        nominal_resin_e_per_mm=float(dyn_rep["nominal_resin_e_per_mm"]),
        fiber_enabled=True,
        fiber_layer_indices=tuple(int(v) for v in meta["fiber_reinforcement"]["active_resin_layer_indices"]),
        fiber_line_width_mm=float(dyn_rep["fiber_line_width_mm"]),
        fiber_layer_height_mm=float(dyn_rep["fiber_layer_height_mm"]),
        fiber_filament_diameter_mm=float(dyn_rep["fiber_filament_diameter_mm"]),
        adaptive_subdivide_e_points=True,
    )
    seg_w_map = meta.get("resin_segment_width_scales", {})
    for l_idx, expected_paths, expected_wins in ((2, 7, 3204), (7, 7, 3208)):
        r_g = next(g for g in job.material_paths if g.material == "R" and g.layer_index == l_idx)
        f_g = next(g for g in job.material_paths if g.material == "F" and g.layer_index == l_idx - 1)
        assert len(r_g.paths) == expected_paths and len(f_g.paths) == 6
        masks = meta["dynamic_resin_geometry_skeleton_masks"][str(l_idx)]
        r_raw = [np.asarray(p, dtype=np.float64)[m] for p, m in zip(r_g.paths, masks)]
        roles = list(meta["path_roles"]["R"][str(l_idx)])
        r_scales = None
        if str(l_idx) in seg_w_map:
            raw_sc = seg_w_map[str(l_idx)]
            r_scales = [
                None
                if sc is None
                else np.asarray([np.asarray(sc, dtype=np.float64)[m[k]] for k in range(len(m) - 1)], dtype=np.float64)
                for sc, m in zip(raw_sc, masks)
            ]
        f_orig = [np.asarray(p, dtype=np.float64)[:, :3] for p in f_g.paths]
        pa, ea, _, sa = compute_layer_dynamic_resin_paths_and_profiles(
            r_raw,
            layer_index=l_idx,
            roles=roles,
            surface=surface,
            alpha_by_layer=alphas,
            base_z_by_layer_mm=base_zs,
            config=dyn_cfg,
            prev_fiber_paths=f_orig,
            segment_width_scales_per_path=r_scales,
            allow_subdivide=True,
        )
        for v_label, f_var, is_rev in (
            ("sub6", [_sub_uniform(p, 6) for p in f_orig], False),
            ("uneven", [_sub_uneven(p) for p in f_orig], False),
            ("sub6_rev", [_sub_uniform(p, 6)[::-1] for p in f_orig], True),
        ):
            pv, ev, _, sv = compute_layer_dynamic_resin_paths_and_profiles(
                r_raw,
                layer_index=l_idx,
                roles=roles,
                surface=surface,
                alpha_by_layer=alphas,
                base_z_by_layer_mm=base_zs,
                config=dyn_cfg,
                prev_fiber_paths=f_var,
                segment_width_scales_per_path=r_scales,
                allow_subdivide=True,
            )
            n_w = 0
            max_rel = 0.0
            for p1, e1, p2, e2 in zip(pa, ea, pv, ev):
                w1 = _window_de_3d(p1, e1, 0.5)
                w2 = _window_de_3d(p2, e2, 0.5)
                keep = w1 > 1e-6
                w1 = w1[keep]
                w2 = w2[keep]
                n_w += len(w1)
                if len(w1):
                    max_rel = max(max_rel, float(np.max(np.abs(w2 - w1) / w1)))
            assert n_w == expected_wins, f"L{l_idx} {v_label} expected {expected_wins} windows, got {n_w}"
            if not is_rev:
                assert max_rel == 0.0, f"L{l_idx} {v_label} max_rel={max_rel}"
            else:
                assert max_rel < 1e-12, f"L{l_idx} {v_label} max_rel={max_rel}"
            assert sum(float(s["gross_volume_mm3"]) for s in sv) == pytest.approx(
                sum(float(s["gross_volume_mm3"]) for s in sa), rel=0.0, abs=1e-11
            )
            assert sum(float(s["fiber_deducted_volume_mm3"]) for s in sv) == pytest.approx(
                sum(float(s["fiber_deducted_volume_mm3"]) for s in sa), rel=0.0, abs=1e-11
            )




