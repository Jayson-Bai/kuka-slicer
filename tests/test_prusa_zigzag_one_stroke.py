from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from kuka_slicer import ui_server
from kuka_slicer.extrusion_compensator import compensate_extrusion
from kuka_slicer.external_npz import write_external_source_npz
from kuka_slicer.prusa_backend import slice_mesh_to_job_with_prusa
from kuka_slicer.prusa_bridge import PrusaBridgeUnavailable, require_native


def prusa_native_available() -> bool:
    try:
        require_native()
    except PrusaBridgeUnavailable:
        return False
    return True
from kuka_slicer.prusa_zigzag_one_stroke import (
    DEFAULT_PRUSA_INFILL_ZIGZAG_ONE_STROKE,
    apply_prusa_infill_zigzag_one_stroke_source_job,
    build_polygon_one_stroke_zigzag,
    is_zigzag_one_stroke_eligible_pattern,
    resolve_prusa_layer_angle_deg,
)
from kuka_slicer.slicer import PrusaGeometryConfig, SliceConfig
from kuka_slicer.stl_io import Mesh, load_stl
from kuka_slicer.surface_mapper.contracts import load_surface_target, read_source_npz
from kuka_slicer.surface_mapper.mapper import SurfaceMappingPlan, map_source_job


def _extrude_polygon_mesh(poly: Polygon, height: float) -> Mesh:
    """Build a watertight prism triangle mesh from a simple 2D polygon."""

    ring = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1, :2]
    # Ensure CCW exterior orientation.
    area2 = float(
        np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    )
    if area2 < 0.0:
        ring = ring[::-1].copy()

    tris: list[list[list[float]]] = []
    # Side walls
    n = len(ring)
    for i in range(n):
        x0, y0 = float(ring[i, 0]), float(ring[i, 1])
        x1, y1 = float(ring[(i + 1) % n, 0]), float(ring[(i + 1) % n, 1])
        tris.append([[x0, y0, 0.0], [x1, y1, 0.0], [x1, y1, height]])
        tris.append([[x0, y0, 0.0], [x1, y1, height], [x0, y0, height]])

    # Constrained-by-point-in-polygon ear triangulation via shapely.ops.triangulate
    # (works reliably when boundary is convex or dense; use mapbox/simple fan fallback).
    from shapely import constrained_delaunay_triangles

    cdt = constrained_delaunay_triangles(poly)
    for tri in cdt.geoms:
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
        # Top cap (+Z)
        tris.append([[a[0], a[1], height], [b[0], b[1], height], [c[0], c[1], height]])
        # Bottom cap (-Z)
        tris.append([[a[0], a[1], 0.0], [c[0], c[1], 0.0], [b[0], b[1], 0.0]])
    return Mesh(np.asarray(tris, dtype=np.float32))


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


def _concave_cross_polygon() -> Polygon:
    """Symmetric non-convex '+' cross with flared arm ears like Experiment 2."""

    center = unary_union([box(22.0, 0.0, 58.0, 80.0), box(0.0, 22.0, 80.0, 58.0)])
    # Carve four concave corner bays deeper than the arm ends to force 3-segment rows.
    bays = [
        Polygon([(12.0, 12.0), (26.0, 12.0), (26.0, 27.0), (12.0, 27.0)]).buffer(6.0, quad_segs=8),
        Polygon([(54.0, 12.0), (68.0, 12.0), (68.0, 27.0), (54.0, 27.0)]).buffer(6.0, quad_segs=8),
        Polygon([(12.0, 53.0), (26.0, 53.0), (26.0, 68.0), (12.0, 68.0)]).buffer(6.0, quad_segs=8),
        Polygon([(54.0, 53.0), (68.0, 53.0), (68.0, 68.0), (54.0, 68.0)]).buffer(6.0, quad_segs=8),
    ]
    result = center.difference(unary_union(bays))
    assert result.geom_type == "Polygon"
    return result


def test_pattern_eligibility_and_angle_resolution():
    for eligible in (
        "zigzag_horizontal",
        "zigzag_vertical",
        "zigzag_plus45",
        "zigzag_minus45",
        "zigzag",
        "isotropic",
        "isotropic_from_first",
        "rectilinear",
        "aligned_rectilinear",
        "line",
    ):
        assert is_zigzag_one_stroke_eligible_pattern(eligible)
    for ineligible in ("none", "concentric", "triangles", "grid", "gyroid"):
        assert not is_zigzag_one_stroke_eligible_pattern(ineligible)

    assert resolve_prusa_layer_angle_deg("zigzag_horizontal", 3) == 0.0
    assert resolve_prusa_layer_angle_deg("zigzag_vertical", 2) == 90.0
    assert resolve_prusa_layer_angle_deg("zigzag_plus45", 1) == 45.0
    assert resolve_prusa_layer_angle_deg("zigzag_minus45", 1) == -45.0
    assert [resolve_prusa_layer_angle_deg("isotropic_from_first", i) for i in range(5)] == [
        90.0, 45.0, -45.0, 0.0, 90.0,
    ]
    assert [resolve_prusa_layer_angle_deg("isotropic", i) for i in range(5)] == [
        90.0, 45.0, -45.0, 0.0, 90.0,
    ]
    assert [resolve_prusa_layer_angle_deg("rectilinear", i) for i in range(3)] == [
        45.0, 135.0, 45.0,
    ]


def test_convex_rectangle_builds_pure_single_pocket_zigzag():
    rect = box(0.0, 0.0, 40.0, 20.0)
    built = build_polygon_one_stroke_zigzag(
        rect, angle_deg=0.0, spacing_mm=2.0, e_per_mm=0.25, start_e=10.0
    )
    assert built is not None
    xy, ext, n_pockets, n_conns, zero_len = built
    assert n_pockets == 1
    assert n_conns == 0
    assert zero_len == 0.0
    assert ext is not None
    seg_lens = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    seg_de = np.diff(ext)
    assert np.all(seg_lens > 1e-6)
    assert np.allclose(seg_de, seg_lens * 0.25, rtol=1e-6, atol=1e-9)
    assert ext[0] == pytest.approx(10.0)
    assert rect.buffer(1e-4).covers(LineString(xy))


@pytest.mark.parametrize("angle", [0.0, 45.0, 90.0, -45.0])
def test_concave_cross_builds_single_stroke_with_boundary_zero_e_connectors(angle: float):
    poly = _concave_cross_polygon()
    built = build_polygon_one_stroke_zigzag(
        poly, angle_deg=angle, spacing_mm=1.8, e_per_mm=0.2, start_e=5.0
    )
    assert built is not None
    xy, ext, n_pockets, n_conns, zero_len = built
    assert ext is not None
    assert n_pockets > 1
    assert n_conns >= 1
    assert zero_len > 0.0
    seg_lens = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    seg_de = np.diff(ext)
    assert np.all(seg_lens > 1e-6)
    assert np.all(seg_de >= -1e-12)
    # Path starts and ends on real depositing zigzag segments.
    assert seg_de[0] > 0.0
    assert seg_de[-1] > 0.0
    # Entire path stays inside the infill polygon.
    assert poly.buffer(2e-3).covers(LineString(xy))
    # Every zero-E connector segment hugs the exterior boundary ring.
    ext_ring = poly.exterior
    zero_mask = seg_de == 0.0
    assert np.any(zero_mask)
    for idx in np.flatnonzero(zero_mask):
        seg = LineString((tuple(xy[idx]), tuple(xy[idx + 1])))
        assert ext_ring.distance(seg.interpolate(0.5, normalized=True)) <= 0.05


def test_polygon_with_multiple_holes_stays_hole_safe_and_single_stroke():
    outer = box(0.0, 0.0, 80.0, 50.0)
    hole1 = box(18.0, 14.0, 32.0, 36.0)
    hole2 = box(48.0, 14.0, 62.0, 36.0)
    poly = outer.difference(unary_union([hole1, hole2]))
    assert poly.geom_type == "Polygon"
    assert len(poly.interiors) == 2

    built = build_polygon_one_stroke_zigzag(
        poly, angle_deg=0.0, spacing_mm=2.0, e_per_mm=0.18
    )
    assert built is not None
    xy, ext, n_pockets, n_conns, zero_len = built
    assert ext is not None
    assert n_pockets >= 4
    assert n_conns >= 3
    assert zero_len > 0.0
    line = LineString(xy)
    assert poly.buffer(2e-3).covers(line)
    for hole in (hole1, hole2):
        intr = line.intersection(hole.buffer(-1e-3))
        assert intr.is_empty or intr.length <= 1e-6
    assert np.all(np.diff(ext) >= -1e-12)


def test_comb_with_many_pockets_uses_heuristic_and_stays_single_stroke():
    # 10 protruding teeth -> > 8 pockets (exercises heuristic + 2-opt path).
    parts = [box(0.0, 0.0, 100.0, 10.0)]
    for i in range(10):
        x0 = i * 10.0 + 1.0
        parts.append(box(x0, 10.0, x0 + 6.0, 26.0))
    comb = unary_union(parts)
    assert comb.geom_type == "Polygon"

    built = build_polygon_one_stroke_zigzag(
        comb, angle_deg=0.0, spacing_mm=2.0, e_per_mm=0.2
    )
    assert built is not None
    xy, ext, n_pockets, n_conns, _ = built
    assert n_pockets >= 11
    assert n_conns >= 10
    assert ext is not None
    assert comb.buffer(2e-3).covers(LineString(xy))
    assert np.all(np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6)
    assert np.all(np.diff(ext) >= -1e-12)


def test_none_extrusion_profile_and_mixed_subregions():
    rect = box(0.0, 0.0, 40.0, 20.0)
    built_none = build_polygon_one_stroke_zigzag(
        rect, angle_deg=0.0, spacing_mm=2.0, e_per_mm=None
    )
    assert built_none is not None
    assert built_none[1] is None

    left_solid = box(0.0, 0.0, 20.0, 20.0)
    right_sparse = box(20.0, 0.0, 40.0, 20.0)
    built_mixed = build_polygon_one_stroke_zigzag(
        rect,
        angle_deg=0.0,
        spacing_mm=2.0,
        e_per_mm=0.2,
        sub_regions=[(left_solid, 1.0), (right_sparse, 4.0)],
    )
    assert built_mixed is not None
    xy, ext, n_pockets, n_conns, _ = built_mixed
    assert ext is not None
    assert n_pockets >= 2
    assert n_conns >= 0
    assert rect.buffer(2e-3).covers(LineString(xy))
    assert np.all(np.diff(ext) >= -1e-12)
    # Offset sub-region spacing so scanlines do not share an exact endpoint.
    built_mixed_gap = build_polygon_one_stroke_zigzag(
        rect,
        angle_deg=0.0,
        spacing_mm=2.0,
        e_per_mm=0.2,
        sub_regions=[(box(0.0, 0.0, 16.0, 20.0), 1.3), (box(22.0, 0.0, 40.0, 20.0), 3.7)],
    )
    assert built_mixed_gap is not None
    assert built_mixed_gap[3] >= 1
    assert rect.buffer(2e-3).covers(LineString(built_mixed_gap[0]))


def test_ui_exposes_parses_and_persists_prusa_infill_zigzag_one_stroke(monkeypatch):
    monkeypatch.setattr(ui_server, "_load_prusa_params", lambda: {})
    html = ui_server._index_html()
    assert 'id="prusaInfillZigzagOneStroke" type="checkbox" checked' in html
    assert "['prusaInfillZigzagOneStroke', 'prusa_infill_zigzag_one_stroke']" in html
    assert "formData.append('prusa_infill_zigzag_one_stroke'" in html

    monkeypatch.setattr(
        ui_server, "_load_prusa_params", lambda: {"prusa_infill_zigzag_one_stroke": False}
    )
    html_off = ui_server._index_html()
    assert 'id="prusaInfillZigzagOneStroke" type="checkbox">' in html_off

    shared = {
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
    }
    monkeypatch.setattr(ui_server, "_load_prusa_params", lambda: {})
    default_cfg = ui_server._parse_prusa_slice_config({}, shared, "z")
    assert default_cfg.prusa_geometry.infill_zigzag_one_stroke is DEFAULT_PRUSA_INFILL_ZIGZAG_ONE_STROKE
    assert default_cfg.prusa_geometry.infill_zigzag_one_stroke is True
    assert default_cfg.prusa_geometry.to_metadata()["infill_zigzag_one_stroke"] is True

    monkeypatch.setattr(
        ui_server, "_load_prusa_params", lambda: {"prusa_infill_zigzag_one_stroke": False}
    )
    saved_off_cfg = ui_server._parse_prusa_slice_config({}, shared, "z")
    assert saved_off_cfg.prusa_geometry.infill_zigzag_one_stroke is False
    monkeypatch.setattr(ui_server, "_load_prusa_params", lambda: {})

    off_cfg = ui_server._parse_prusa_slice_config(
        {"prusa_infill_zigzag_one_stroke": ["false"]}, shared, "z"
    )
    assert off_cfg.prusa_geometry.infill_zigzag_one_stroke is False
    assert off_cfg.prusa_geometry.to_metadata()["infill_zigzag_one_stroke"] is False

    assert ui_server._normalize_prusa_params({"prusa_infill_zigzag_one_stroke": "false"}) == {
        "prusa_infill_zigzag_one_stroke": False
    }
    assert ui_server._normalize_prusa_params({"prusa_infill_zigzag_one_stroke": "true"}) == {
        "prusa_infill_zigzag_one_stroke": True
    }

    params_path = Path(
        "packages/offline_path_planner/data/external_npz_preprocessor/prusa_params.json"
    )
    saved = json.loads(params_path.read_text(encoding="utf-8"))["params"]
    assert saved["prusa_infill_zigzag_one_stroke"] is True


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_native_concave_cross_is_one_stroke_per_layer_and_toggleable():
    poly = _concave_cross_polygon()
    mesh = _extrude_polygon_mesh(poly, height=5.0)
    base_kwargs = dict(
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        build_axis="z",
        perimeter_count=1,
        print_perimeters=True,
        infill_pattern="zigzag_horizontal",
        infill_density=100.0,
        contour_infill_overlap=10.0,
        slicing_kernel="prusa",
        brim_enabled=False,
    )
    native_job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            **base_kwargs,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=True,
                infill_zigzag_one_stroke=False,
            ),
        ),
    )
    one_stroke_job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            **base_kwargs,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=True,
                infill_zigzag_one_stroke=True,
            ),
        ),
    )

    assert "prusa_infill_zigzag_one_stroke" not in native_job.meta
    native_counts = [
        sum(1 for r in native_job.meta["path_roles"]["R"][str(mp.layer_index)] if r == "infill")
        for mp in native_job.material_paths
    ]
    assert max(native_counts) > 5

    zz_meta = one_stroke_job.meta["prusa_infill_zigzag_one_stroke"]
    assert zz_meta["enabled"] is True
    assert zz_meta["connector_mode"] == "boundary_zero_e"
    assert zz_meta["resulting_infill_count_total"] == len(one_stroke_job.material_paths)
    assert zz_meta["zero_e_connector_count_total"] > 0

    travel_map = {tp.layer_index: tp.paths for tp in one_stroke_job.travel_paths}
    prev_xy = None
    for mp in one_stroke_job.material_paths:
        key = str(mp.layer_index)
        roles = one_stroke_job.meta["path_roles"]["R"][key]
        assert sum(1 for r in roles if r == "infill") == 1
        for m in one_stroke_job.meta["motion_order"][key]:
            pts = mp.paths[m["index"]] if m["kind"] == "deposit" else travel_map[mp.layer_index][m["index"]]
            if prev_xy is not None:
                assert float(np.linalg.norm(pts[0, :2] - prev_xy)) <= 1e-3
            prev_xy = pts[-1, :2]
        inf_idx = roles.index("infill")
        inf_pts = mp.paths[inf_idx]
        inf_e = mp.extrusion[inf_idx]
        assert np.all(np.linalg.norm(np.diff(inf_pts[:, :2], axis=0), axis=1) > 1e-6)
        assert np.all(np.diff(inf_e) >= -1e-12)
        assert poly.buffer(2e-3).covers(LineString(inf_pts[:, :2]))

    # Total deposited infill extrusion stays close to native Prusa.
    def total_infill_e(job):
        tot = 0.0
        for mp in job.material_paths:
            roles = job.meta["path_roles"]["R"][str(mp.layer_index)]
            for i, r in enumerate(roles):
                if r == "infill":
                    tot += float(mp.extrusion[i][-1] - mp.extrusion[i][0])
        return tot

    # Total deposited infill extrusion stays close to native Prusa.  At full
    # 2.0 mm width (matching first_layer_extrusion_width = line_width), two rows
    # next to the concave bay walls (y = 33 + 2.71 = 35.71) split in one-stroke
    # instead of extending inside the bay perimeter wall (~7% infill diff), while
    # whole-layer perimeter+infill E stays within 3% of theoretical solid volume.
    assert total_infill_e(one_stroke_job) == pytest.approx(total_infill_e(native_job), rel=0.08)
    total_e = sum(
        float(ext[-1] - ext[0])
        for mp in one_stroke_job.material_paths
        for ext in (mp.extrusion or [])
    )
    ideal_e = (poly.area * 5.0) / (math.pi * (1.75 / 2.0) ** 2)
    assert total_e == pytest.approx(ideal_e, rel=0.04)


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_disconnected_islands_produce_one_stroke_per_island():
    m1 = _box_mesh(0.0, 0.0, 25.0, 25.0, 2.0)
    m2 = _box_mesh(45.0, 0.0, 70.0, 25.0, 2.0)
    combined = Mesh(np.concatenate((m1.triangles, m2.triangles), axis=0))
    job = slice_mesh_to_job_with_prusa(
        combined,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=1,
            infill_pattern="zigzag_horizontal",
            infill_density=100.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(infill_zigzag_one_stroke=True),
        ),
    )
    for mp in job.material_paths:
        roles = job.meta["path_roles"]["R"][str(mp.layer_index)]
        assert sum(1 for r in roles if r == "infill") == 2


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_non_zigzag_pattern_is_untouched():
    mesh = _box_mesh(0.0, 0.0, 30.0, 30.0, 1.5)
    job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=1,
            infill_pattern="concentric",
            infill_density=100.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(infill_zigzag_one_stroke=True),
        ),
    )
    assert "prusa_infill_zigzag_one_stroke" not in job.meta


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_source_job_and_surface_mapper_preserve_zero_e_connectors(tmp_path: Path):
    ui_server._ensure_offline_planner_import_paths()
    from external_npz_preprocessor.source_gcode import load_source_gcode, translate_source_job
    from kuka_slicer.gcode_legacy_postprocess import apply_legacy_resin_optimization

    poly = _concave_cross_polygon()
    mesh = _extrude_polygon_mesh(poly, height=2.0)
    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=1,
        infill_pattern="zigzag_horizontal",
        infill_density=100.0,
        contour_infill_overlap=10.0,
        brim_enabled=False,
        prusa_geometry=PrusaGeometryConfig(
            perimeter_generator="classic",
            gap_fill_enabled=False,
            match_first_layer_fill=True,
            infill_zigzag_one_stroke=True,
        ),
    )
    ext_job = slice_mesh_to_job_with_prusa(mesh, cfg)

    # 1) Planar G-code SourceJob path via apply_legacy_resin_optimization
    gcode_path = tmp_path / "part.gcode"
    gcode_path.write_bytes(
        ext_job.native_gcode
        if isinstance(ext_job.native_gcode, bytes)
        else str(ext_job.native_gcode).encode("utf-8")
    )
    src_job = translate_source_job(
        load_source_gcode(gcode_path),
        ext_job.native_gcode_translation_mm or (0.0, 0.0, 0.0),
    )
    opt_job = apply_legacy_resin_optimization(
        src_job,
        mesh,
        cfg,
        native_gcode=ext_job.native_gcode,
        gcode_z_translation_mm=float((ext_job.native_gcode_translation_mm or (0.0, 0.0, 0.0))[2]),
    )
    for layer in opt_job.layers:
        roles = opt_job.meta["path_roles"]["R"][str(layer.index)]
        assert sum(1 for r in roles if r == "infill") == 1
        inf_path = layer.resin_paths[roles.index("infill")]
        assert inf_path.points.shape[1] == 6
        assert np.any(np.diff(inf_path.extrusion) == 0.0)
        assert np.all(np.diff(inf_path.extrusion) >= -1e-12)

    # 2) Surface mapper + extrusion compensator preserves zero-E connectors
    ext_job.meta["source_model"] = {"file_name": "cross.stl", "sha256": "test-cross-sha256"}
    src_npz_path = tmp_path / "source.npz"
    write_external_source_npz(ext_job, src_npz_path)
    source = read_source_npz(src_npz_path.read_bytes())
    target_cfg = {
        "format": "graded_surface_v1",
        "units": "mm",
        "coordinate_system": {"plane": "XY", "build_axis": "Z", "origin": "stl_xy_min", "source_build_axis": "z"},
        "domain": {
            "mode": "stl_projection",
            "boundary": "stl_outer_contour",
            "edge_policy": "closed_perimeter",
            "source": {
                "file_name": "cross.stl",
                "sha256": "test-cross-sha256",
                "xy_bounds_mm": [0.0, 0.0, 80.0, 80.0],
                "projection_layer_height_mm": 0.5,
            },
        },
        "surface": {
            "type": "double_sine_product",
            "curvature_x_enabled": True,
            "curvature_y_enabled": True,
            "amplitude_mm": 1.0,
            "wavelength_x_mm": 80.0,
            "wavelength_y_mm": 80.0,
            "phase_x_rad": math.pi,
            "phase_y_rad": math.pi,
            "z_reference_mm": 0.0,
        },
    }
    target = load_surface_target(json.dumps(target_cfg).encode("utf-8"))
    mapped = map_source_job(source, target, SurfaceMappingPlan.default_for(source))
    compensated = compensate_extrusion(mapped.flat_source, mapped.source)
    comp_e = compensated.source.arrays["layer_0001_R_E"][1]
    valid = np.isfinite(comp_e)
    de = np.diff(comp_e[valid])
    assert np.any(de == 0.0)
    assert np.all(de >= 0.0)


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_experiment2_stl_if_present_has_exact_one_stroke_per_layer():
    stl_path = Path("outputs/20261206_191546_108189/__03_X__140x140x5.0mm.stl")
    if not stl_path.exists():
        pytest.skip("Experiment 2 STL snapshot not present")
    mesh = load_stl(stl_path)
    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        build_axis="z",
        perimeter_count=1,
        print_perimeters=True,
        infill_pattern="zigzag_horizontal",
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
            min_infill_path_length_mm=3.0,
            seam_position="nearest",
        ),
    )
    job = slice_mesh_to_job_with_prusa(mesh, cfg)
    assert len(job.material_paths) == 10
    for mp in job.material_paths:
        roles = job.meta["path_roles"]["R"][str(mp.layer_index)]
        assert sum(1 for r in roles if r == "infill") == 1
    assert job.meta["prusa_infill_zigzag_one_stroke"]["original_infill_count_total"] >= 82
    assert job.meta["prusa_infill_zigzag_one_stroke"]["resulting_infill_count_total"] == 10
    for layer_report in job.meta["prusa_infill_zigzag_one_stroke"]["by_layer"].values():
        assert layer_report["fill_width_mm"] == pytest.approx(1.0, abs=0.05)


def test_gcode_layer_hints_uses_stateful_length_weighted_width():
    from kuka_slicer.prusa_zigzag_one_stroke import _parse_gcode_layer_hints

    gcode = "\n".join(
        [
            "G90",
            "M83",
            ";Z:1.0",
            ";TYPE:External perimeter",
            ";WIDTH:2.0",
            "G1 X0 Y0 E0",
            "G1 X30 Y0 E11.8",
            ";TYPE:Solid infill",
            ";WIDTH:2.0",
            "G1 X2 Y2 E0",
            "G1 X2 Y122 E47.2",
            ";WIDTH:1.8073",
            "G1 X4 Y122 E0.7",
            ";Z:1.5",
            ";TYPE:External perimeter",
            ";WIDTH:2.0",
            "G1 X0 Y0 E0",
            "G1 X30 Y0 E11.8",
            ";TYPE:Internal infill",
            "G1 X2 Y2 E0",
            "G1 X2 Y122 E47.2",
        ]
    )
    hints = _parse_gcode_layer_hints(gcode)
    assert hints[1000].ext_perimeter_width_mm == pytest.approx(2.0)
    assert hints[1000].nominal_width_mm == pytest.approx(2.0)
    assert hints[1500].has_internal_infill is True
    assert hints[1500].nominal_width_mm == pytest.approx(2.0)


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
@pytest.mark.parametrize("width_mm", [29.0, 30.0, 31.0])
def test_solid_one_stroke_eliminates_perimeter_side_gaps_and_balances_layer_e(width_mm: float):
    """Regression for Experiment 3 (30x130x5.5, span/spacing=12.9937) and nearby widths."""

    mesh = _box_mesh(0.0, 0.0, width_mm, 60.0, 5.5)
    job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            build_axis="z",
            perimeter_count=1,
            print_perimeters=True,
            infill_pattern="zigzag_vertical",
            infill_density=100.0,
            contour_infill_overlap=10.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=False,
                infill_zigzag_one_stroke=True,
            ),
        ),
    )
    ideal_layer_e = (width_mm * 60.0 * 0.5) / (math.pi * (1.75 / 2.0) ** 2)
    by_layer = job.meta["prusa_infill_zigzag_one_stroke"]["by_layer"]
    for mp in job.material_paths:
        roles = job.meta["path_roles"]["R"][str(mp.layer_index)]
        perim = mp.paths[roles.index("outer_contour")]
        infill = mp.paths[roles.index("infill")]
        fw = float(by_layer[str(mp.layer_index)]["fill_width_mm"])
        c2c_left = float(infill[:, 0].min() - perim[:, 0].min())
        c2c_right = float(perim[:, 0].max() - infill[:, 0].max())
        gap_left = c2c_left - 0.5 * (2.0 + fw)
        gap_right = c2c_right - 0.5 * (2.0 + fw)
        # Positive overlap (negative edge-to-edge gap) on BOTH side walls of every layer.
        assert gap_left < -0.1, f"L{mp.layer_index} W={width_mm} left gap={gap_left}"
        assert gap_right < -0.1, f"L{mp.layer_index} W={width_mm} right gap={gap_right}"
        layer_e = sum(float(e[-1] - e[0]) for e in (mp.extrusion or []))
        assert layer_e == pytest.approx(ideal_layer_e, rel=0.03)


def _extrude_polygon_with_holes_mesh(poly: Polygon, height: float) -> Mesh:
    """Build a watertight prism mesh from a polygon that may contain interior holes."""

    from shapely import constrained_delaunay_triangles

    tris: list[list[list[float]]] = []

    def add_ring(coords, want_ccw: bool) -> None:
        ring = np.asarray(coords, dtype=np.float64)[:-1, :2]
        area2 = float(
            np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
        )
        if (area2 < 0.0) == want_ccw:
            ring = ring[::-1].copy()
        n = len(ring)
        for i in range(n):
            x0, y0 = float(ring[i, 0]), float(ring[i, 1])
            x1, y1 = float(ring[(i + 1) % n, 0]), float(ring[(i + 1) % n, 1])
            tris.append([[x0, y0, 0.0], [x1, y1, 0.0], [x1, y1, height]])
            tris.append([[x0, y0, 0.0], [x1, y1, height], [x0, y0, height]])

    add_ring(poly.exterior.coords, True)
    for hole in poly.interiors:
        add_ring(hole.coords, False)

    cdt = constrained_delaunay_triangles(poly)
    for tri in cdt.geoms:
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


def _interior_gap_area_mm2(
    solid: Polygon,
    paths: list[np.ndarray],
    extrusions: list[np.ndarray],
    roles: list[str],
    *,
    line_width: float,
    safe_inset: float,
    fill_width: float | None = None,
) -> float:
    perim_half_w = 0.5 * float(line_width)
    fill_half_w = 0.5 * float(line_width if fill_width is None else fill_width)
    bufs = []
    for pts, ext, role in zip(paths, extrusions, roles):
        if role in ("brim", "raft", "skirt"):
            continue
        half_w = fill_half_w if role == "infill" else perim_half_w
        for k in range(len(pts) - 1):
            if float(ext[k + 1] - ext[k]) > 1e-9:
                seg = LineString((tuple(pts[k, :2]), tuple(pts[k + 1, :2])))
                if seg.length > 1e-6:
                    bufs.append(seg.buffer(half_w, cap_style="round", join_style="round"))
    cov = unary_union(bufs) if bufs else Polygon()
    safe_solid = solid.buffer(-float(safe_inset))
    return float(solid.difference(cov).intersection(safe_solid).area)


def test_solid_scanline_y_levels_never_exceed_nominal_spacing():
    from kuka_slicer.prusa_zigzag_one_stroke import _solid_scanline_y_levels

    spacing = 1.892699
    for mult in (0.55, 0.99, 1.05, 1.45, 2.49, 5.49, 12.465, 12.9937):
        ys, eff_sp = _solid_scanline_y_levels(0.0, mult * spacing, spacing)
        assert len(ys) >= 2
        assert eff_sp <= spacing * 1.001 + 1e-9


def test_build_polygon_one_stroke_boundary_seal_fills_circle_without_over_extrusion():
    from shapely.geometry import Point

    w = 2.0
    h = 0.5
    s = w - h * (1.0 - math.pi * 0.25)
    e_per_mm2 = h / (math.pi * (1.75 * 0.5) ** 2)
    e_nom = s * e_per_mm2
    solid = Point(25.0, 25.0).buffer(20.0, quad_segs=32)
    perim_ring = LineString(solid.buffer(-0.5 * w).exterior.coords)
    inset = 0.5 * w + s - 0.1 * s
    infill_dom = solid.buffer(-inset)

    stats: dict[str, float | int] = {}
    built = build_polygon_one_stroke_zigzag(
        infill_dom,
        angle_deg=0.0,
        spacing_mm=s,
        e_per_mm=e_nom,
        fit_solid_spacing=True,
        fill_width_mm=w,
        seal_boundary=True,
        solid_mask=solid,
        perimeter_vol_coverage=perim_ring.buffer(0.5 * s),
        perimeter_vis_coverage=perim_ring.buffer(0.5 * w),
        safe_zone=solid.buffer(-(0.5 * w + 0.05)),
        seal_stats=stats,
    )
    assert built is not None
    xy, ext, n_pockets, _, zero_len = built
    assert n_pockets == 1
    assert ext is not None
    assert stats["boundary_seal_length_mm"] > 0.0
    assert stats["boundary_seal_e"] > 0.0
    # Must never sweep the closing ring multiple times.
    assert zero_len < infill_dom.exterior.length * 0.25
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    de = np.diff(ext)
    assert np.all(ds > 1e-6)
    assert np.all(de >= -1e-12)
    # Local dE/ds never exceeds nominal flow rate (allowing tiny rounding tolerance).
    assert float(np.max(de / ds)) <= e_nom * 1.02
    # Reduced-flow ironing segments are present (strictly below nominal rate).
    pos_rates = (de / ds)[de > 1e-9]
    assert np.any(pos_rates < 0.7 * e_nom)
    # Exact theoretical coverage inside perimeter and total E close to solid volume.
    cov = unary_union(
        [perim_ring.buffer(0.5 * w)]
        + [
            LineString((tuple(xy[i]), tuple(xy[i + 1]))).buffer(0.5 * w)
            for i in range(len(xy) - 1)
            if de[i] > 1e-9
        ]
    )
    assert solid.difference(cov).intersection(solid.buffer(-0.5 * w)).area <= 0.02
    total_e = perim_ring.length * e_nom + float(ext[-1] - ext[0])
    assert total_e == pytest.approx(solid.area * e_per_mm2, rel=0.015)


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_solid_ironing_seal_covers_holes_acute_wedges_thin_tabs_and_skips_sparse():
    h = 0.5
    w = 2.0
    e_per_mm2 = h / (math.pi * (1.75 * 0.5) ** 2)
    s = w - h * (1.0 - math.pi * 0.25)
    e_nom = s * e_per_mm2

    shapes = [
        ("concave_cross", _concave_cross_polygon(), "zigzag_horizontal", 0.05, False),
        (
            "plate_2holes",
            box(0.0, 0.0, 80.0, 50.0).difference(
                unary_union([box(18.0, 14.0, 32.0, 36.0), box(48.0, 14.0, 62.0, 36.0)])
            ),
            "zigzag_horizontal",
            0.05,
            False,
        ),
        ("tri_30deg", Polygon([(0.0, 0.0), (60.0, 0.0), (60.0, 34.64)]), "zigzag_horizontal", 0.30, True),
        (
            "thin_tab_4.9",
            unary_union([box(0.0, 0.0, 24.0, 24.0), box(24.0, 9.55, 34.0, 14.45)]),
            "zigzag_vertical",
            0.05,
            True,
        ),
    ]
    for match_first_layer_fill in (False, True):
        expected_fill_w = 2.0 * h if match_first_layer_fill else w
        expected_fill_s = expected_fill_w - h * (1.0 - math.pi * 0.25)
        expected_fill_e_nom = expected_fill_s * e_per_mm2
        for label, poly, pattern, max_gap_mm2, expect_spur in shapes:
            mesh = _extrude_polygon_with_holes_mesh(poly, height=1.5)
            job = slice_mesh_to_job_with_prusa(
                mesh,
                SliceConfig(
                    slicing_kernel="prusa",
                    layer_height=h,
                    first_layer_height=h,
                    line_width=w,
                    perimeter_count=1,
                    print_perimeters=True,
                    infill_pattern=pattern,
                    infill_density=100.0,
                    contour_infill_overlap=10.0,
                    brim_enabled=False,
                    prusa_geometry=PrusaGeometryConfig(
                        perimeter_generator="classic",
                        gap_fill_enabled=False,
                        match_first_layer_fill=match_first_layer_fill,
                        infill_zigzag_one_stroke=True,
                    ),
                ),
            )
            assert job.meta.get("core_processing") == {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            }
            zz_meta = job.meta["prusa_infill_zigzag_one_stroke"]
            assert zz_meta["boundary_seal_mode"] == "void_ironing_v1"
            mp = job.material_paths[1]
            roles = job.meta["path_roles"]["R"]["1"]
            assert sum(1 for r in roles if r == "infill") == 1, label
            assert zz_meta["by_layer"]["1"]["fill_width_mm"] == pytest.approx(expected_fill_w, abs=0.10), label
            gap = _interior_gap_area_mm2(
                poly,
                mp.paths,
                mp.extrusion,
                roles,
                line_width=w,
                fill_width=expected_fill_w,
                safe_inset=0.5 * w,
            )
            assert gap <= max_gap_mm2, f"{label} (match={match_first_layer_fill}): interior gap {gap:.3f} > {max_gap_mm2}"
            total_e = sum(float(e[-1] - e[0]) for e in (mp.extrusion or []))
            assert total_e == pytest.approx(poly.area * e_per_mm2, rel=0.02), label
            inf_idx = roles.index("infill")
            inf_pts = mp.paths[inf_idx]
            inf_ext = mp.extrusion[inf_idx]
            ds = np.linalg.norm(np.diff(inf_pts[:, :2], axis=0), axis=1)
            de = np.diff(inf_ext)
            assert float(np.max(de / ds)) <= expected_fill_e_nom * 1.05, label
            if expect_spur and not match_first_layer_fill:
                assert zz_meta["by_layer"]["1"]["residual_spurs"] >= 1, label

    # Sparse internal layer (25% density) must NOT receive a closing boundary seal pass.
    sparse_mesh = _box_mesh(0.0, 0.0, 50.0, 50.0, 4.0)
    sparse_job = slice_mesh_to_job_with_prusa(
        sparse_mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=h,
            first_layer_height=h,
            line_width=w,
            perimeter_count=1,
            infill_pattern="zigzag_horizontal",
            infill_density=25.0,
            contour_infill_overlap=10.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=True,
                infill_zigzag_one_stroke=True,
            ),
        ),
    )
    by_layer = sparse_job.meta["prusa_infill_zigzag_one_stroke"]["by_layer"]
    assert by_layer["0"]["boundary_seal_length_mm"] > 0.0
    assert by_layer["3"]["boundary_seal_length_mm"] == 0.0
    assert by_layer["3"]["boundary_seal_e"] == 0.0


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_prusa_solid_ironing_seal_preserves_piecewise_e_and_spline_fit_in_core(tmp_path: Path):
    ui_server._ensure_offline_planner_import_paths()
    from external_npz_preprocessor.export_runner import convert_external_npz
    from external_npz_preprocessor.process_params import ProcessParams, ResinProcessParams

    poly = _concave_cross_polygon()
    mesh = _extrude_polygon_mesh(poly, height=0.5)
    job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=1,
            infill_pattern="zigzag_horizontal",
            infill_density=100.0,
            contour_infill_overlap=10.0,
            brim_enabled=False,
            prusa_geometry=PrusaGeometryConfig(
                perimeter_generator="classic",
                gap_fill_enabled=False,
                match_first_layer_fill=True,
                infill_zigzag_one_stroke=True,
            ),
        ),
    )
    src_path = tmp_path / "src.npz"
    core_path = tmp_path / "core.npz"
    write_external_source_npz(job, src_path)
    params = ProcessParams(
        resin=ResinProcessParams(
            layer_height_mm=0.5,
            extrusion_scale=0.95,
            feed_mm_s=15.0,
            first_layer_feed_mm_s=15.0,
        ),
        density=6,
        corner_retreat_ratio=0.65,
        corner_retreat_max_mm=0.4,
        source_merge_distance_mm=0.04,
        spline_max_error_mm=0.1,
    )
    convert_external_npz(src_path, core_path, params)
    part_files = sorted(tmp_path.glob("core*.npz"))
    assert part_files
    with np.load(part_files[0], allow_pickle=False) as cz:
        keys = [
            k.decode() if isinstance(k, bytes) else str(k)
            for k in cz["move_type_vocab_keys"].tolist()
        ]
        vocab = dict(zip(keys, cz["move_type_vocab_vals"].tolist()))
        mt = cz["move_type"]
        de = np.diff(cz["e"], prepend=cz["e"][0])
        ds = np.hypot(np.diff(cz["x"], prepend=cz["x"][0]), np.diff(cz["y"], prepend=cz["y"][0]))
        pf = (mt == vocab["PRINT_FIT"]) & (ds > 1e-4)
        # Must remain a true fitted B-spline (not linear fallback).
        assert int(pf.sum()) > 10000
        rates = de[pf] / ds[pf]
        # Distinct zero-E connectors, reduced-flow ironing seal, and nominal 1.0 mm smoothing scanlines
        # (0.1856 mm/mm * 0.95 extrusion_scale ≈ 0.1763 mm/mm).
        assert float(ds[pf][de[pf] <= 1e-12].sum()) > 10.0
        assert float(ds[pf][(de[pf] > 1e-12) & (rates < 0.14)].sum()) > 50.0
        assert 0.15 <= float(np.median(rates)) <= 0.21


@pytest.mark.skipif(not prusa_native_available(), reason="native Prusa bridge unavailable")
def test_experiment2_stl_if_present_achieves_near_complete_interior_coverage():
    stl_path = Path("outputs/20261206_191546_108189/__03_X__140x140x5.0mm.stl")
    if not stl_path.exists():
        pytest.skip("Experiment 2 STL snapshot not present")
    from kuka_slicer.honeycomb_pathing import solid_geometry_at_z

    mesh = load_stl(stl_path)
    solid = solid_geometry_at_z(mesh, 0.25, 0.001)
    ideal_e = (solid.area * 0.5) / (math.pi * (1.75 * 0.5) ** 2)
    job = slice_mesh_to_job_with_prusa(
        mesh,
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            z_max=1.0,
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
            ),
        ),
    )
    mp = job.material_paths[1]
    roles = job.meta["path_roles"]["R"]["1"]
    gap = _interior_gap_area_mm2(
        solid, mp.paths, mp.extrusion, roles, line_width=2.0, fill_width=1.0, safe_inset=1.0
    )
    # Previously ~92.2 mm^2 interior gap; ironing seal reduces it below 0.5 mm^2 (>99.99% coverage).
    assert gap < 0.5
    total_e = sum(float(e[-1] - e[0]) for e in (mp.extrusion or []))
    assert total_e == pytest.approx(ideal_e, rel=0.015)
    # Guard against redundant multi-lap closing ring loops.
    assert job.meta["prusa_infill_zigzag_one_stroke"]["by_layer"]["1"]["zero_e_length_mm"] < 250.0
