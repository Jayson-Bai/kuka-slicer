"""Regression tests for Prusa cross-layer seam, island, and travel continuity."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from kuka_slicer import ui_server

ui_server._ensure_offline_planner_import_paths()
from external_npz_preprocessor.source_gcode import source_job_from_gcode_lines, translate_source_job
from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob, TravelPath

from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from kuka_slicer.gcode_legacy_postprocess import apply_legacy_resin_optimization
from kuka_slicer.honeycomb_pathing import solid_geometry_at_z
from kuka_slicer.prusa_backend import slice_mesh_to_job_with_prusa
from kuka_slicer.prusa_bridge import PrusaBridgeUnavailable, require_native
from kuka_slicer.prusa_contour_travel import (
    optimize_prusa_layer_continuity_external_job,
    optimize_prusa_layer_continuity_source_job,
    reverse_open_path_with_extrusion,
    rotate_contour_loop_near_xy,
)
from kuka_slicer.slicer import PrusaGeometryConfig, SliceConfig
from kuka_slicer.stl_io import Mesh, load_stl


def _prusa_native_available() -> bool:
    try:
        require_native()
    except PrusaBridgeUnavailable:
        return False
    return True


def _box_mesh(x0: float, y0: float, x1: float, y1: float, height: float) -> Mesh:
    verts = np.asarray(
        [
            [x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0],
            [x0, y0, height], [x1, y0, height], [x1, y1, height], [x0, y1, height],
        ],
        dtype=np.float32,
    )
    faces = np.asarray(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return Mesh(verts[faces])


def _extrude_polygon_mesh(poly: Polygon, height: float) -> Mesh:
    from shapely import constrained_delaunay_triangles

    def _ring_tris(coords: np.ndarray, *, ccw: bool) -> list[list[list[float]]]:
        ring = np.asarray(coords, dtype=np.float64)[:-1, :2]
        area2 = float(
            np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
        )
        if (ccw and area2 < 0.0) or ((not ccw) and area2 > 0.0):
            ring = ring[::-1].copy()
        out: list[list[list[float]]] = []
        n = len(ring)
        for i in range(n):
            x0, y0 = float(ring[i, 0]), float(ring[i, 1])
            x1, y1 = float(ring[(i + 1) % n, 0]), float(ring[(i + 1) % n, 1])
            out.append([[x0, y0, 0.0], [x1, y1, 0.0], [x1, y1, height]])
            out.append([[x0, y0, 0.0], [x1, y1, height], [x0, y0, height]])
        return out

    tris = _ring_tris(np.asarray(poly.exterior.coords), ccw=True)
    for interior in poly.interiors:
        tris.extend(_ring_tris(np.asarray(interior.coords), ccw=False))

    for tri in constrained_delaunay_triangles(poly).geoms:
        if not poly.covers(tri.representative_point()):
            continue
        tc = np.asarray(tri.exterior.coords, dtype=np.float64)[:3, :2]
        cross = (tc[1, 0] - tc[0, 0]) * (tc[2, 1] - tc[0, 1]) - (tc[1, 1] - tc[0, 1]) * (
            tc[2, 0] - tc[0, 0]
        )
        if abs(cross) <= 1e-12:
            continue
        if cross < 0.0:
            tc = tc[[0, 2, 1]]
        a, b, c = tc
        tris.append([[a[0], a[1], height], [b[0], b[1], height], [c[0], c[1], height]])
        tris.append([[a[0], a[1], 0.0], [c[0], c[1], 0.0], [b[0], b[1], 0.0]])
    return Mesh(np.asarray(tris, dtype=np.float32))


def _concave_cross_polygon() -> Polygon:
    center = unary_union([box(22.0, 0.0, 58.0, 80.0), box(0.0, 22.0, 80.0, 58.0)])
    bays = [
        Polygon([(12.0, 12.0), (26.0, 12.0), (26.0, 27.0), (12.0, 27.0)]).buffer(6.0, quad_segs=8),
        Polygon([(54.0, 12.0), (68.0, 12.0), (68.0, 27.0), (54.0, 27.0)]).buffer(6.0, quad_segs=8),
        Polygon([(12.0, 53.0), (26.0, 53.0), (26.0, 68.0), (12.0, 68.0)]).buffer(6.0, quad_segs=8),
        Polygon([(54.0, 53.0), (68.0, 53.0), (68.0, 68.0), (54.0, 68.0)]).buffer(6.0, quad_segs=8),
    ]
    result = center.difference(unary_union(bays))
    assert result.geom_type == "Polygon"
    return result


def _rect_loop(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z: float,
    *,
    seam_gap: float = 0.0,
    rate: float = 0.4,
    start_e: float = 10.0,
    with_abc: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(
        [
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
            [x0, y0 + seam_gap],
        ],
        dtype=np.float64,
    )
    if with_abc:
        pts = np.column_stack((xy, np.full(len(xy), z), np.zeros((len(xy), 3))))
    else:
        pts = np.column_stack((xy, np.full(len(xy), z)))
    ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    ext = start_e + np.concatenate(([0.0], np.cumsum(ds * rate)))
    return pts, ext


def _assert_valid_external_job_continuity(job: ExternalSourceJob) -> list[float]:
    travel_map = {group.layer_index: group.paths for group in job.travel_paths}
    prev_end: np.ndarray | None = None
    inter_jumps: list[float] = []
    for group in sorted(job.material_paths, key=lambda g: g.layer_index):
        if group.material != "R" or not group.paths:
            continue
        key = str(group.layer_index)
        motions = job.meta["motion_order"][key]
        travels = travel_map.get(group.layer_index, [])
        dep_indices = [m["index"] for m in motions if m.get("kind") == "deposit"]
        assert dep_indices == list(range(len(group.paths)))
        assert len(job.meta["path_roles"]["R"][key]) == len(group.paths)
        for idx, pts in enumerate(group.paths):
            ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
            assert np.all(ds > 1e-6)
            if group.extrusion is not None:
                ext = group.extrusion[idx]
                assert len(ext) == len(pts)
                assert np.all(np.diff(ext) >= -1e-12)
        cur = prev_end
        for m in motions:
            if m["kind"] == "travel":
                tp = travels[m["index"]]
                assert len(tp) >= 2
                if cur is not None:
                    assert float(np.linalg.norm(tp[0, :2] - cur)) <= 1e-3
                cur = tp[-1, :2]
            elif m["kind"] == "deposit":
                dp = group.paths[m["index"]]
                if cur is not None:
                    assert float(np.linalg.norm(dp[0, :2] - cur)) <= 1e-3
                cur = dp[-1, :2]
        if prev_end is not None:
            inter_jumps.append(float(np.linalg.norm(group.paths[0][0, :2] - prev_end)))
        prev_end = group.paths[-1][-1, :2]
    return inter_jumps


def test_rotate_contour_loop_handles_closed_seam_gap_edge_split_and_open_paths():
    # 1. Exact closed 6-column loop projects strictly onto the nearest edge point
    # (no ~1 mm corner-snap detour under minimum-travel default).
    pts_c, ext_c = _rect_loop(0.0, 0.0, 30.0, 120.0, 1.0, seam_gap=0.0, with_abc=True)
    rot_c, rot_ec, changed = rotate_contour_loop_near_xy(
        pts_c, ext_c, (29.2, 119.5), line_width=2.0, tolerance=1e-4
    )
    assert changed is True
    assert rot_c.shape[1] == 6
    assert np.allclose(rot_c[0, :2], [29.2, 120.0])
    assert np.allclose(rot_c[-1, :2], [29.2, 120.0])
    assert rot_ec is not None
    assert rot_ec[0] == pytest.approx(ext_c[0])
    assert (rot_ec[-1] - rot_ec[0]) == pytest.approx(ext_c[-1] - ext_c[0], rel=1e-12)

    # Legacy explicit corner snap remains opt-in only.
    rot_snap, _, changed_snap = rotate_contour_loop_near_xy(
        pts_c, ext_c, (29.2, 119.5), line_width=2.0, tolerance=1e-4, snap_to_vertex=True
    )
    assert changed_snap is True
    assert np.allclose(rot_snap[0, :2], [30.0, 120.0])

    # 2. Prusa 0.30 mm collinear seam-gap loop rotates to true edge projection and preserves exact gap & E.
    pts_g, ext_g = _rect_loop(1.0, 1.0, 29.0, 129.0, 1.0, seam_gap=0.30, rate=0.3934)
    orig_len = float(np.hypot(np.diff(pts_g[:, 0]), np.diff(pts_g[:, 1])).sum())
    rot_g, rot_eg, changed_g = rotate_contour_loop_near_xy(
        pts_g, ext_g, (28.0, 128.5), line_width=2.0, tolerance=1e-4
    )
    assert changed_g is True
    assert np.allclose(rot_g[0, :2], [28.0, 129.0])
    new_gap = float(np.hypot(*(rot_g[-1, :2] - rot_g[0, :2])))
    new_len = float(np.hypot(np.diff(rot_g[:, 0]), np.diff(rot_g[:, 1])).sum())
    assert new_gap == pytest.approx(0.30, abs=1e-9)
    assert new_len == pytest.approx(orig_len, abs=1e-9)
    assert rot_eg is not None
    assert (rot_eg[-1] - rot_eg[0]) == pytest.approx(ext_g[-1] - ext_g[0], rel=1e-12)
    rates = np.diff(rot_eg) / np.hypot(np.diff(rot_g[:, 0]), np.diff(rot_g[:, 1]))
    assert np.allclose(rates, 0.3934, rtol=1e-9)

    # 2b. Explicit corner snap removes old 0.30 mm collinear stub vertex cleanly.
    rot_gs, rot_egs, changed_gs = rotate_contour_loop_near_xy(
        pts_g, ext_g, (28.0, 128.5), line_width=2.0, tolerance=1e-4, snap_to_vertex=True
    )
    assert changed_gs is True
    assert np.allclose(rot_gs[0, :2], [29.0, 129.0])
    assert len(rot_gs) == 5
    assert rot_egs is not None
    assert (rot_egs[-1] - rot_egs[0]) == pytest.approx(ext_g[-1] - ext_g[0], rel=1e-12)

    # 3. Mid-wall target on wrap-around closing edge (k == M - 1) splits the edge cleanly.
    rot_m, rot_em, changed_m = rotate_contour_loop_near_xy(
        pts_g, ext_g, (2.5, 65.0), line_width=2.0, tolerance=1e-4
    )
    assert changed_m is True
    assert np.allclose(rot_m[0, :2], [1.0, 65.0], atol=1e-6)
    assert float(np.hypot(*(rot_m[-1, :2] - rot_m[0, :2]))) == pytest.approx(0.30, abs=1e-9)
    assert float(np.hypot(np.diff(rot_m[:, 0]), np.diff(rot_m[:, 1])).sum()) == pytest.approx(orig_len, abs=1e-9)
    assert rot_em is not None
    assert (rot_em[-1] - rot_em[0]) == pytest.approx(ext_g[-1] - ext_g[0], rel=1e-12)
    assert np.all(np.diff(rot_em) > 0.0)

    # 4. Target close to bottom edge (1.2, 1.1) projects strictly to (1.2, 1.0);
    # an already-optimal target right at the start vertex returns untouched.
    rot_opt, _, changed_opt = rotate_contour_loop_near_xy(
        pts_g, ext_g, (1.2, 1.1), line_width=2.0, tolerance=1e-4
    )
    assert changed_opt is True
    assert np.allclose(rot_opt[0, :2], [1.2, 1.0])
    same_p, same_e, changed_s = rotate_contour_loop_near_xy(
        pts_g, ext_g, (1.0, 1.0), line_width=2.0, tolerance=1e-4
    )
    assert changed_s is False
    assert same_p is pts_g and same_e is ext_g

    # 5. Open loop (gap > 0.30 * line_width) is rejected untouched.
    pts_open, ext_open = _rect_loop(0.0, 0.0, 20.0, 20.0, 1.0, seam_gap=2.0)
    _, _, changed_o = rotate_contour_loop_near_xy(
        pts_open, ext_open, (20.0, 20.0), line_width=2.0, tolerance=1e-4
    )
    assert changed_o is False

    # 6. Extrusion=None works and reverse_open_path_with_extrusion preserves local rates.
    rot_ne, ext_ne, changed_ne = rotate_contour_loop_near_xy(
        pts_c, None, (30.0, 0.0), line_width=2.0, tolerance=1e-4
    )
    assert changed_ne is True and ext_ne is None
    assert np.allclose(rot_ne[0, :2], [30.0, 0.0])

    open_p = np.asarray([[0.0, 0.0, 0.5], [2.0, 0.0, 0.5], [10.0, 0.0, 0.5]])
    open_e = np.asarray([5.0, 5.2, 9.2])
    rv_p, rv_e = reverse_open_path_with_extrusion(open_p, open_e)
    assert np.allclose(rv_p, open_p[::-1])
    assert np.allclose(rv_e, [5.0, 9.0, 9.2])


def test_perimeter_stack_ordering_keeps_inner_before_outer_and_inserts_missing_lead_travel():
    # Layer 0 ends near Hole 2 (y=80..90); Layer 1 lists Hole 1 (y=10..20) before Hole 2,
    # with NO original leading travel on Layer 1.
    h1_in, h1_in_e = _rect_loop(8.0, 8.0, 22.0, 22.0, 1.0, seam_gap=0.30, start_e=10.0)
    h1_out, h1_out_e = _rect_loop(10.0, 10.0, 20.0, 20.0, 1.0, seam_gap=0.30, start_e=30.0)
    h2_in, h2_in_e = _rect_loop(8.0, 78.0, 22.0, 92.0, 1.0, seam_gap=0.30, start_e=50.0)
    h2_out, h2_out_e = _rect_loop(10.0, 80.0, 20.0, 90.0, 1.0, seam_gap=0.30, start_e=70.0)
    l0_p = np.asarray([[10.0, 10.0, 0.5], [21.5, 92.5, 0.5]], dtype=np.float64)
    l0_e = np.asarray([0.0, 10.0], dtype=np.float64)
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [l0_p], [l0_e]),
            MaterialPaths(1, "R", [h1_in, h1_out, h2_in, h2_out], [h1_in_e, h1_out_e, h2_in_e, h2_out_e]),
        ],
        travel_paths=[],
        meta={
            "path_roles": {
                "R": {
                    "0": ["infill"],
                    "1": ["inner_contour", "outer_contour", "inner_contour", "outer_contour"],
                }
            },
            "motion_order": {
                "0": [{"kind": "deposit", "index": 0}],
                "1": [{"kind": "deposit", "index": i} for i in range(4)],
            },
        },
    )
    cfg = SliceConfig(slicing_kernel="prusa", line_width=2.0, perimeter_count=2)
    out = optimize_prusa_layer_continuity_external_job(job, None, cfg)

    # Layer 0 has no prior layer and must not invent a ghost startup travel.
    l0_travels = [g for g in out.travel_paths if g.layer_index == 0]
    assert l0_travels == []

    # Layer 1 starts with Hole 2's inner_contour rotated near (22, 92), then Hole 2's outer_contour.
    l1 = out.material_paths[1]
    assert out.meta["path_roles"]["R"]["1"] == [
        "inner_contour", "outer_contour", "inner_contour", "outer_contour"
    ]
    assert np.allclose(l1.paths[0][0, :2], [21.5, 92.0])
    assert np.allclose(l1.paths[1][0, :2], [20.0, 90.0])
    assert l1.paths[2][:, 1].max() <= 23.0
    assert l1.paths[3][:, 1].max() <= 21.0
    jumps = _assert_valid_external_job_continuity(out)
    assert jumps[0] == pytest.approx(0.5, abs=1e-6)


def test_zigzag_sealed_infill_not_reversed_and_startup_travel_preserved():
    # Single-stroke sealed infill is listed in prusa_infill_zigzag_one_stroke.changed_layers;
    # even though its tail (10, 0) is closer to (10, 1) than its head (0, 0), it must stay forward.
    startup = TravelPath(0, np.asarray([[-20.0, -20.0, 0.5, 0, 0, 0], [0.0, 0.0, 0.5, 0, 0, 0]]))
    l0 = LayerPaths(
        0,
        resin_paths=[
            MaterialPath(
                "R", 0,
                np.asarray([[0.0, 0.0, 0.5, 0, 0, 0], [10.0, 1.0, 0.5, 0, 0, 0]]),
                np.asarray([0.0, 2.0]),
            )
        ],
        travel_paths=[startup],
    )
    l1_infill = np.asarray([[0.0, 0.0, 1.0, 0, 0, 0], [10.0, 0.0, 1.0, 0, 0, 0]])
    l1 = LayerPaths(
        1,
        resin_paths=[MaterialPath("R", 0, l1_infill, np.asarray([2.0, 4.0]))],
        travel_paths=[TravelPath(0, np.asarray([[10.0, 1.0, 1.0, 0, 0, 0], [0.0, 0.0, 1.0, 0, 0, 0]]))],
    )
    src = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill"], "1": ["infill"]}},
            "motion_order": {
                "0": [{"kind": "travel", "index": 0}, {"kind": "deposit", "index": 0}],
                "1": [{"kind": "travel", "index": 0}, {"kind": "deposit", "index": 0}],
            },
            "prusa_infill_zigzag_one_stroke": {"changed_layers": [0, 1]},
        },
        layers=[l0, l1],
    )
    out = optimize_prusa_layer_continuity_source_job(
        src,
        _box_mesh(0.0, 0.0, 10.0, 10.0, 2.0),
        SliceConfig(slicing_kernel="prusa", line_width=2.0),
    )
    # External startup travel from (-20, -20) stayed untouched (2 points).
    assert np.allclose(out.layers[0].travel_paths[0].points, startup.points)
    # Sealed zigzag infill on layer 1 was NOT reversed.
    assert np.allclose(out.layers[1].resin_paths[0].points, l1_infill)


@pytest.mark.skipif(not _prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_native_bar_and_concave_cross_eliminate_interlayer_crossings_with_planar_parity():
    # 1. Long rectangular bar (previously had 126-129 mm diagonal layer-start jumps).
    bar = _box_mesh(0.0, 0.0, 30.0, 130.0, 3.0)
    bar_cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=1,
        infill_pattern="zigzag_vertical",
        infill_density=100.0,
        contour_infill_overlap=10.0,
        brim_enabled=False,
        prusa_geometry=PrusaGeometryConfig(
            perimeter_generator="classic",
            gap_fill_enabled=False,
            match_first_layer_fill=True,
            infill_zigzag_one_stroke=True,
            seam_position="nearest",
        ),
    )
    bar_job = slice_mesh_to_job_with_prusa(bar, bar_cfg)
    bar_jumps = _assert_valid_external_job_continuity(bar_job)
    assert len(bar_jumps) == 5
    assert max(bar_jumps) <= 4.0

    # 2. Concave cross with 2 perimeters, Brim one-stroke, and isotropic_from_first angles.
    cross_mesh = _extrude_polygon_mesh(_concave_cross_polygon(), height=2.5)
    cross_cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=2,
        infill_pattern="isotropic_from_first",
        infill_density=100.0,
        contour_infill_overlap=10.0,
        brim_enabled=True,
        brim_width_mm=6.0,
        brim_one_stroke=True,
        prusa_geometry=PrusaGeometryConfig(
            perimeter_generator="classic",
            gap_fill_enabled=False,
            match_first_layer_fill=True,
            infill_zigzag_one_stroke=True,
            seam_position="nearest",
        ),
    )
    ext_job = slice_mesh_to_job_with_prusa(cross_mesh, cross_cfg)
    ext_jumps = _assert_valid_external_job_continuity(ext_job)
    # Layer 0 uses 2x 1.0 mm smoothing perimeters (2.0 mm total wall) so its infill
    # reaches into the 6 mm concave bay tip; Layer 1 switches to 2x 2.0 mm perimeters
    # (4.0 mm wall) whose nearest inner_contour point is ~6.18 mm away. Subsequent
    # steady-state layers share identical perimeter widths and stay <= 4.0 mm.
    assert ext_jumps[0] <= 7.0
    assert max(ext_jumps[1:]) <= 4.0
    # Intra-layer perimeter->infill steps stay local to the same arm and inside the solid.
    cross_safe = _concave_cross_polygon().buffer(0.15)
    tmap = {tg.layer_index: tg.paths for tg in ext_job.travel_paths}
    for g in ext_job.material_paths[1:]:
        for i in range(1, len(g.paths)):
            assert float(np.linalg.norm(g.paths[i][0, :2] - g.paths[i - 1][-1, :2])) <= 18.0
        for tp in tmap.get(g.layer_index, []):
            assert cross_safe.covers(LineString(tp[:, :2]))

    # Planar G-code SourceJob path achieves the exact same low inter-layer jumps.
    gcode_lines = ext_job.native_gcode.decode("latin-1").splitlines()
    src_job = translate_source_job(
        source_job_from_gcode_lines(gcode_lines),
        ext_job.native_gcode_translation_mm or (0.0, 0.0, 0.0),
    )
    planar_job = apply_legacy_resin_optimization(
        src_job,
        cross_mesh,
        cross_cfg,
        native_gcode=ext_job.native_gcode,
        gcode_z_translation_mm=float((ext_job.native_gcode_translation_mm or (0.0, 0.0, 0.0))[2]),
    )
    prev_xy = None
    planar_jumps: list[float] = []
    for layer in planar_job.layers:
        if prev_xy is not None:
            planar_jumps.append(float(np.linalg.norm(layer.resin_paths[0].points[0, :2] - prev_xy)))
        prev_xy = layer.resin_paths[-1].points[-1, :2]
    assert planar_jumps[0] <= 7.0
    assert max(planar_jumps[1:]) <= 4.0
    assert np.allclose(planar_jumps, ext_jumps, atol=0.5)


@pytest.mark.skipif(not _prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_native_aligned_seam_keeps_alignment_when_min_travel_disabled():
    poly = _concave_cross_polygon()
    mesh = _extrude_polygon_mesh(poly, height=2.0)
    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=1,
        infill_pattern="zigzag_vertical",
        infill_density=100.0,
        contour_infill_overlap=10.0,
        brim_enabled=False,
        prusa_geometry=PrusaGeometryConfig(
            perimeter_generator="classic",
            gap_fill_enabled=False,
            match_first_layer_fill=True,
            infill_zigzag_one_stroke=True,
            seam_position="aligned",
            min_travel=False,
        ),
    )
    job = slice_mesh_to_job_with_prusa(mesh, cfg)
    _assert_valid_external_job_continuity(job)
    # When min_travel is explicitly disabled, aligned seam stays aligned across upper layers.
    starts = [g.paths[0][0, :2] for g in job.material_paths[1:]]
    for st in starts[1:]:
        assert float(np.linalg.norm(st - starts[0])) <= 2.0
    # Any non-local travel on L1+ stays inside the concave solid polygon (boundary-routed).
    safe = poly.buffer(0.15)
    saw_routed = False
    for t_group in job.travel_paths:
        if t_group.layer_index == 0:
            continue
        for tp in t_group.paths:
            assert safe.covers(LineString(tp[:, :2]))
            if len(tp) > 2:
                saw_routed = True
    assert saw_routed


@pytest.mark.skipif(not _prusa_native_available(), reason="native Prusa bridge unavailable")
@pytest.mark.parametrize("one_stroke", [False, True])
def test_prusa_native_two_islands_alternates_start_island_and_keeps_perims_before_infill(
    one_stroke: bool,
):
    m1 = _box_mesh(0.0, 0.0, 25.0, 25.0, 2.0)
    m2 = _box_mesh(60.0, 0.0, 85.0, 25.0, 2.0)
    combined = Mesh(np.concatenate((m1.triangles, m2.triangles), axis=0))
    job = slice_mesh_to_job_with_prusa(
        combined,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=2,
            infill_pattern="zigzag_horizontal",
            infill_density=100.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(
                gap_fill_enabled=False,
                infill_zigzag_one_stroke=one_stroke,
                seam_position="nearest",
            ),
        ),
    )
    jumps = _assert_valid_external_job_continuity(job)
    assert len(jumps) == 3
    # No layer jumps back across the 35 mm empty gap at layer start.
    assert max(jumps) <= 4.0
    if one_stroke:
        for g in job.material_paths:
            roles = job.meta["path_roles"]["R"][str(g.layer_index)]
            assert roles == [
                "inner_contour", "outer_contour", "infill",
                "inner_contour", "outer_contour", "infill",
            ]
            # First three paths sit on one island; last three on the other.
            first_side = g.paths[0][:, 0].mean() > 40.0
            assert all((p[:, 0].mean() > 40.0) == first_side for p in g.paths[:3])
            assert all((p[:, 0].mean() > 40.0) != first_side for p in g.paths[3:])


@pytest.mark.skipif(not _prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_native_two_holes_keeps_low_interlayer_jumps_and_hole_safe_travels():
    hole1 = box(16.0, 14.0, 30.0, 36.0)
    hole2 = box(50.0, 14.0, 64.0, 36.0)
    plate = box(0.0, 0.0, 80.0, 50.0).difference(unary_union([hole1, hole2]))
    mesh = _extrude_polygon_mesh(plate, height=2.0)
    job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=2,
            infill_pattern="zigzag_vertical",
            infill_density=100.0,
            contour_infill_overlap=10.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=True,
                infill_zigzag_one_stroke=True,
                seam_position="nearest",
            ),
        ),
    )
    jumps = _assert_valid_external_job_continuity(job)
    assert max(jumps) <= 4.0
    forbidden = unary_union([hole1, hole2]).buffer(-0.05)
    for t_group in job.travel_paths:
        if t_group.layer_index == 0:
            continue
        for tp in t_group.paths:
            intr = LineString(tp[:, :2]).intersection(forbidden)
            assert intr.is_empty or float(intr.length) <= 1e-4


@pytest.mark.skipif(not _prusa_native_available(), reason="native Prusa bridge unavailable")
def test_experiment2_x_specimen_if_present_has_no_long_crossings():
    candidates = [
        Path("outputs/20261209_095225_715497/__03_X__140x140x5.0mm.stl"),
        Path("outputs/20261206_191546_108189/__03_X__140x140x5.0mm.stl"),
    ]
    stl_path = next((p for p in candidates if p.exists()), None)
    if stl_path is None:
        pytest.skip("Experiment 2 STL snapshot not present")
    mesh = load_stl(stl_path)
    job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=1,
            infill_pattern="zigzag_vertical",
            infill_density=100.0,
            contour_infill_overlap=10.0,
            brim_enabled=True,
            brim_width_mm=15.0,
            brim_type="outer_only",
            brim_separation_mm=0.0,
            brim_one_stroke=True,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=True,
                infill_zigzag_one_stroke=True,
                seam_position="nearest",
            ),
        ),
    )
    jumps = _assert_valid_external_job_continuity(job)
    assert len(jumps) == 9
    assert max(jumps) <= 3.0
    for g in job.material_paths[1:]:
        for i in range(1, len(g.paths)):
            assert float(np.linalg.norm(g.paths[i][0, :2] - g.paths[i - 1][-1, :2])) <= 3.0
    by_layer = job.meta["prusa_infill_zigzag_one_stroke"]["by_layer"]
    # Layer 1 transitions from the Layer 0 smoothing-width exit into the steady-state
    # arm alternation; steady-state layers 2..8 stay tightly under 120 mm.
    assert float(by_layer["1"]["zero_e_length_mm"]) < 220.0
    for idx in range(2, 9):
        assert float(by_layer[str(idx)]["zero_e_length_mm"]) < 120.0
    solid = solid_geometry_at_z(mesh, 0.75, 0.001)
    assert solid is not None and not solid.is_empty


def test_fiber_order_min_travel_anchors_to_resin_end_and_preserves_geometry():
    from kuka_slicer.fiber_travel import order_fiber_paths_min_travel

    segs = [
        np.asarray([[100.0, 80.0, 0.6], [10.0, 80.0, 0.6], [10.0, 70.0, 0.6], [100.0, 70.0, 0.6]]),
        np.asarray([[100.0, 65.0, 0.6], [10.0, 65.0, 0.6], [10.0, 55.0, 0.6], [100.0, 55.0, 0.6]]),
        np.asarray([[100.0, 50.0, 0.6], [10.0, 50.0, 0.6], [10.0, 40.0, 0.6], [100.0, 40.0, 0.6]]),
        np.asarray([[100.0, 35.0, 0.6], [10.0, 35.0, 0.6], [10.0, 25.0, 0.6], [100.0, 25.0, 0.6]]),
    ]
    # Starting near bottom-right selects seg[3] reversed -> seg[2] reversed -> ... -> seg[0] reversed.
    rev_order = order_fiber_paths_min_travel(segs, start_xy=(100.0, 24.0))
    assert np.allclose(rev_order[0][0, :2], [100.0, 25.0])
    assert np.allclose(rev_order[-1][-1, :2], [100.0, 80.0])
    for orig, candidate in zip(reversed(segs), rev_order):
        assert np.allclose(candidate, orig[::-1])

    # Starting near top-right preserves forward order seg[0] -> seg[3].
    fwd_order = order_fiber_paths_min_travel(segs, start_xy=(100.0, 81.0))
    assert np.allclose(fwd_order[0][0, :2], [100.0, 80.0])
    assert np.allclose(fwd_order[-1][-1, :2], [100.0, 25.0])
    for orig, candidate in zip(segs, fwd_order):
        assert np.allclose(candidate, orig)

    # Closed fiber loop projects onto the true closest edge point without detouring to a corner.
    ring = np.asarray([
        [0.0, 0.0, 0.6], [20.0, 0.0, 0.6], [20.0, 20.0, 0.6], [0.0, 20.0, 0.6], [0.0, 0.0, 0.6]
    ])
    rotated = order_fiber_paths_min_travel([ring], start_xy=(19.5, 20.2))[0]
    assert np.allclose(rotated[0, :2], [19.5, 20.0])
    assert np.allclose(rotated[-1, :2], [19.5, 20.0])
    assert float(np.hypot(np.diff(rotated[:, 0]), np.diff(rotated[:, 1])).sum()) == pytest.approx(80.0, abs=1e-9)
    # Opting out of edge splitting retains vertex-only rotation.
    rotated_v = order_fiber_paths_min_travel([ring], start_xy=(19.5, 20.2), allow_edge_split=False)[0]
    assert np.allclose(rotated_v[0, :2], [20.0, 20.0])
    assert np.allclose(rotated_v[-1, :2], [20.0, 20.0])
    assert len(rotated_v) == len(ring)


def test_prusa_min_travel_straightens_safe_interior_travel_while_preserving_safety():
    from kuka_slicer.prusa_contour_travel import LayerTravelContext

    # Convex solid with no holes: shortest_safe=True takes the direct chord (no wall detour).
    rect = box(0.0, 0.0, 100.0, 60.0)
    ctx_min = LayerTravelContext(rect, line_width=2.0, tolerance=1e-4, shortest_safe=True)
    xy_min, used_b = ctx_min.route_xy((5.0, 5.0), (95.0, 55.0))
    assert len(xy_min) == 2
    assert used_b is False

    # Legacy prefer-boundary mode still detours along the exterior wall when shortest_safe=False.
    ctx_legacy = LayerTravelContext(rect, line_width=2.0, tolerance=1e-4, shortest_safe=False)
    xy_legacy, used_b_legacy = ctx_legacy.route_xy((5.0, 5.0), (95.0, 55.0))
    assert len(xy_legacy) > 2 and used_b_legacy is True

    # Plate with internal hole: shortest_safe=True still avoids the hole cleanly.
    hole = box(35.0, 15.0, 65.0, 45.0)
    holed = rect.difference(hole)
    ctx_hole = LayerTravelContext(holed, line_width=2.0, tolerance=1e-4, shortest_safe=True)
    xy_hole, _ = ctx_hole.route_xy((10.0, 30.0), (90.0, 30.0))
    assert len(xy_hole) > 2
    assert LineString(xy_hole).intersection(hole.buffer(-0.05)).is_empty

    # Concave polygon: shortest_safe=True keeps travel inside the concave solid.
    cross = _concave_cross_polygon()
    ctx_cross = LayerTravelContext(cross, line_width=2.0, tolerance=1e-4, shortest_safe=True)
    xy_cross, _ = ctx_cross.route_xy((6.0, 40.0), (40.0, 6.0))
    assert len(xy_cross) > 2
    assert cross.buffer(0.15).covers(LineString(xy_cross))


@pytest.mark.skipif(not _prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_min_travel_coordinates_first_layer_fiber_and_interlayer_transitions(tmp_path):
    import json

    mesh = _box_mesh(0.0, 0.0, 80.0, 60.0, 2.0)
    stl_path = tmp_path / "plate.stl"
    lines = ["solid plate"]
    for tri in mesh.triangles:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for v in tri:
            lines.append(f"      vertex {v[0]} {v[1]} {v[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid plate")
    stl_path.write_text("\n".join(lines), encoding="utf-8")

    fiber_json = {
        "format": "external_fiber_paths_v1",
        "unit": "mm",
        "coordinate_system": "project_default",
        "point_columns": ["x", "y"],
        "path_order": "sequence",
        "paths": [
            {"path_id": "seg-1", "closed": False, "points": [[77.0, 57.0], [3.0, 57.0], [3.0, 47.0], [77.0, 47.0]]},
            {"path_id": "seg-2", "closed": False, "points": [[77.0, 43.0], [3.0, 43.0], [3.0, 33.0], [77.0, 33.0]]},
            {"path_id": "seg-3", "closed": False, "points": [[77.0, 29.0], [3.0, 29.0], [3.0, 19.0], [77.0, 19.0]]},
            {"path_id": "seg-4", "closed": False, "points": [[77.0, 15.0], [3.0, 15.0], [3.0, 5.0], [77.0, 5.0]]},
        ],
    }
    fiber_bytes = json.dumps(fiber_json).encode("utf-8")
    stl_bytes = stl_path.read_bytes()

    def _run(min_travel_flag: bool):
        run_dir = tmp_path / ("on" if min_travel_flag else "off")
        run_dir.mkdir()
        handler = object.__new__(ui_server._SlicerUiHandler)
        handler.server_output_dir = run_dir
        res = handler._handle_slice(
            "",
            request_data=(
                {
                    "slicing_kernel": ["prusa"],
                    "layer_height": ["0.5"],
                    "first_layer_height": ["0.5"],
                    "line_width": ["2.0"],
                    "core_resin_layer_height": ["0.5"],
                    "prusa_perimeter_count": ["1"],
                    "prusa_print_perimeters": ["true"],
                    "prusa_infill_pattern": ["zigzag_vertical"],
                    "prusa_infill_density": ["100.0"],
                    "prusa_contour_infill_overlap": ["10.0"],
                    "prusa_perimeter_generator": ["classic"],
                    "prusa_gap_fill_enabled": ["false"],
                    "prusa_match_first_layer_fill": ["true"],
                    "prusa_fiber_on_first_resin_layer": ["true"],
                    "prusa_infill_zigzag_one_stroke": ["true"],
                    "prusa_stl_brim_enabled": ["false"],
                    "prusa_min_travel": ["true" if min_travel_flag else "false"],
                    "core_primeline_enabled": ["true"],
                    "core_cut_lift": ["1.0"],
                    "core_tool_safe_lift": ["1.0"],
                    "core_cut_retract_delay_s": ["0.01"],
                    "core_cut_travel_delay_s": ["0.01"],
                },
                {
                    "stl_file": ("plate.stl", stl_bytes),
                    "fiber_json": ("fiber.json", fiber_bytes),
                },
            ),
        )
        return res, sorted(next(run_dir.iterdir()).glob("*core*.npz"))[0]

    res_on, npz_on = _run(True)
    res_off, npz_off = _run(False)

    # First layer has 4 intact fiber strokes & 4 cut events (startup travel index bug fixed).
    l0 = next(layer for layer in res_on["preview"]["layers"] if layer["index"] == 0)
    assert len(l0["fiber_paths"]) == 4
    assert len(l0["fiber_cut_events"]) == 4
    # Every fiber stroke length on layer 0 matches the authored geometry (~158 mm, no cross-part glitch).
    for fp in l0["fiber_paths"]:
        arr = np.asarray(fp, dtype=np.float64)
        seg_len = float(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])).sum())
        assert seg_len == pytest.approx(158.0, abs=1.0)

    def _total_xy_travel(npz_path: Path) -> float:
        with np.load(npz_path, allow_pickle=False) as d:
            mv_map = dict(zip(
                [int(v) for v in d["move_type_vocab_vals"]],
                [k.decode() if isinstance(k, bytes) else str(k) for k in d["move_type_vocab_keys"]],
            ))
            travel_codes = [c for c, name in mv_map.items() if name.startswith("TRAVEL")]
            mask = (d["event_flag"] == 0) & np.isin(d["move_type"], travel_codes)
            x, y = d["x"], d["y"]
            pid = d["path_id"]
            idxs = np.flatnonzero(mask)
            total = 0.0
            for a, b in zip(idxs[:-1], idxs[1:]):
                if b == a + 1 and pid[a] == pid[b]:
                    total += math.hypot(float(x[b] - x[a]), float(y[b] - y[a]))
            return total

    # Minimum-travel mode materially lowers total XY travel versus disabled mode.
    assert _total_xy_travel(npz_on) + 50.0 < _total_xy_travel(npz_off)

    # Verify default-checked UI checkbox rendered with label "最小travel" and seam defaults to nearest.
    html = ui_server._index_html()
    assert 'id="prusaMinTravel" type="checkbox" checked' in html
    assert "最小travel" in html
    assert '<option value="nearest" selected>最近</option>' in html


@pytest.mark.parametrize("seam_setting", ["random", "aligned", "rear", "nearest"])
def test_prusa_min_travel_cannot_be_overridden_by_seam_position(seam_setting: str):
    # Layer 0 ends near top-right (30, 120); Layer 1's loop starts at (0, 0).
    # Even when seam_position is random/aligned/rear, min_travel=True must rotate
    # Layer 1's seam to (30, 120).
    l0 = np.asarray([[0.0, 0.0, 0.5], [29.5, 119.5, 0.5]], dtype=np.float64)
    l0_e = np.asarray([0.0, 20.0], dtype=np.float64)
    l1, l1_e = _rect_loop(0.0, 0.0, 30.0, 120.0, 1.0, seam_gap=0.30, start_e=20.0)
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [l0], [l0_e]),
            MaterialPaths(1, "R", [l1], [l1_e]),
        ],
        travel_paths=[],
        meta={
            "path_roles": {"R": {"0": ["infill"], "1": ["outer_contour"]}},
            "motion_order": {
                "0": [{"kind": "deposit", "index": 0}],
                "1": [{"kind": "deposit", "index": 0}],
            },
        },
    )
    cfg = SliceConfig(
        slicing_kernel="prusa",
        line_width=2.0,
        perimeter_count=1,
        prusa_geometry=PrusaGeometryConfig(seam_position=seam_setting, min_travel=True),
    )
    out = optimize_prusa_layer_continuity_external_job(job, None, cfg)
    start_l1 = out.material_paths[1].paths[0][0, :2]
    assert float(np.hypot(start_l1[0] - 29.5, start_l1[1] - 119.5)) <= 0.6


def test_fiber_closed_loop_projects_onto_edge_and_supports_distance_fn():
    from kuka_slicer.fiber_travel import order_fiber_paths_min_travel

    # Target sits near the midpoint of the bottom edge (50, 0), far from all 4 corners.
    rect_ring = np.asarray([
        [0.0, 0.0, 0.6], [100.0, 0.0, 0.6], [100.0, 60.0, 0.6], [0.0, 60.0, 0.6], [0.0, 0.0, 0.6]
    ])
    rotated = order_fiber_paths_min_travel([rect_ring], start_xy=(50.0, 1.0))[0]
    assert np.allclose(rotated[0, :2], [50.0, 0.0])
    assert np.allclose(rotated[-1, :2], [50.0, 0.0])
    # Winding and total perimeter length are preserved verbatim.
    orig_len = float(np.hypot(np.diff(rect_ring[:, 0]), np.diff(rect_ring[:, 1])).sum())
    new_len = float(np.hypot(np.diff(rotated[:, 0]), np.diff(rotated[:, 1])).sum())
    assert new_len == pytest.approx(orig_len, abs=1e-9)

    # Custom distance_fn overrides straight-line cost (e.g. blocked by an internal hole).
    seg_a = np.asarray([[10.0, 0.0, 0.6], [10.0, 10.0, 0.6]])
    seg_b = np.asarray([[30.0, 0.0, 0.6], [30.0, 10.0, 0.6]])
    def _detour_dist(a, b):
        if a == (0.0, 0.0) and abs(b[0] - 10.0) < 1e-6:
            return 999.0
        return math.hypot(b[0] - a[0], b[1] - a[1])
    ordered = order_fiber_paths_min_travel([seg_a, seg_b], start_xy=(0.0, 0.0), distance_fn=_detour_dist)
    assert np.allclose(ordered[0][0, :2], [30.0, 0.0])


def test_rotate_closed_loop_for_between_never_exceeds_greedy_nearest():
    from kuka_slicer.prusa_contour_travel import rotate_closed_loop_for_between, rotate_contour_loop_near_xy

    pts, ext = _rect_loop(10.0, 10.0, 90.0, 60.0, 1.0, seam_gap=0.30, start_e=5.0)
    prev_xy = (0.0, 0.0)
    next_xy = (90.0, 12.0)
    p_greedy, _, _ = rotate_contour_loop_near_xy(pts, ext, prev_xy, line_width=2.0, tolerance=1e-4)
    p_between, e_between, _ = rotate_closed_loop_for_between(
        pts, ext, prev_xy, next_xy, line_width=2.0, tolerance=1e-4
    )
    def _cost(arr):
        return (
            math.hypot(float(arr[0, 0]) - prev_xy[0], float(arr[0, 1]) - prev_xy[1])
            + math.hypot(float(arr[-1, 0]) - next_xy[0], float(arr[-1, 1]) - next_xy[1])
        )
    assert _cost(p_between) <= _cost(p_greedy) + 1e-6
    assert e_between is not None
    assert (e_between[-1] - e_between[0]) == pytest.approx(ext[-1] - ext[0], rel=1e-9)


def test_zigzag_45deg_splits_for_interior_corner_entry_when_strictly_shorter():
    from kuka_slicer.prusa_zigzag_one_stroke import build_polygon_one_stroke_zigzag

    rect = box(0.0, 0.0, 80.0, 140.0)
    infill = rect.buffer(-1.75, join_style="mitre")
    # Anchor at bottom-left corner (where 45° scanlines do NOT place extreme rows).
    anchor = (0.5, 0.5)
    # Without splitting (min_travel=False), entry jumps ~77 mm to the bottom-right corner.
    res_nosplit = build_polygon_one_stroke_zigzag(
        infill,
        angle_deg=45.0,
        spacing_mm=0.9,
        e_per_mm=0.185,
        anchor_start_xy=anchor,
        min_travel=False,
        fit_solid_spacing=True,
        fill_width_mm=1.0,
        seal_boundary=True,
        solid_mask=rect,
    )
    assert res_nosplit is not None
    xy_ns, e_ns, _, ze_cnt_ns, ze_len_ns = res_nosplit
    entry_ns = math.hypot(float(xy_ns[0, 0]) - anchor[0], float(xy_ns[0, 1]) - anchor[1])
    assert entry_ns > 50.0

    # With min_travel=True, either splits to enter near bottom-left OR strictly beats no-split cost.
    res_min = build_polygon_one_stroke_zigzag(
        infill,
        angle_deg=45.0,
        spacing_mm=0.9,
        e_per_mm=0.185,
        anchor_start_xy=anchor,
        min_travel=True,
        fit_solid_spacing=True,
        fill_width_mm=1.0,
        seal_boundary=True,
        solid_mask=rect,
    )
    assert res_min is not None
    xy_m, e_m, _, _, ze_len_m = res_min
    assert e_m is not None
    assert np.all(np.diff(e_m) >= -1e-12)
    entry_m = math.hypot(float(xy_m[0, 0]) - anchor[0], float(xy_m[0, 1]) - anchor[1])
    assert entry_m + ze_len_m <= entry_ns + ze_len_ns + 1e-6
