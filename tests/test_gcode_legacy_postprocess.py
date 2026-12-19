from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, box

from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob, TravelPath
from kuka_slicer.gcode_legacy_postprocess import apply_legacy_resin_optimization
from kuka_slicer.slicer import SliceConfig
from kuka_slicer.stl_io import Mesh


def _mesh() -> Mesh:
    return Mesh(np.asarray([[[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 8.0, 0.0]]]))


def _path(first, last, start_e):
    return MaterialPath(
        "R",
        0,
        np.asarray([first, last], dtype=np.float64),
        np.asarray([start_e, start_e + 1.0], dtype=np.float64),
    )


def _terminal_loop_path() -> MaterialPath:
    """A 0.213-mm-radius, 300-degree terminal Prusa-like loop."""

    xy = np.asarray([
        [0.0, 0.0], [3.0, 0.0], [3.1845, 0.1065], [3.1845, 0.3195],
        [3.0, 0.426], [2.8155, 0.3195], [2.8155, 0.1065],
    ])
    points = np.column_stack((xy, np.full(len(xy), 0.5), np.zeros((len(xy), 3))))
    return MaterialPath("R", 0, points, np.linspace(0.0, 6.0, len(points)))


def test_gcode_source_keeps_normal_infill_unchanged_after_parse(monkeypatch):
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill", "infill", "infill"]}},
            "motion_order": {"0": [
                {"kind": "deposit", "index": 0},
                {"kind": "travel", "index": 0},
                {"kind": "deposit", "index": 1},
                {"kind": "travel", "index": 1},
                {"kind": "deposit", "index": 2},
            ]},
        },
        layers=[LayerPaths(0, [
            _path([0, 0, 0.5, 0, 0, 0], [4, 0, 0.5, 0, 0, 0], 0.0),
            _path([4, 1, 0.5, 0, 0, 0], [0, 1, 0.5, 0, 0, 0], 1.0),
            _path([0, 2, 0.5, 0, 0, 0], [4, 2, 0.5, 0, 0, 0], 2.0),
        ])],
    )
    optimized = apply_legacy_resin_optimization(
        source,
        _mesh(),
        SliceConfig(slicing_kernel="prusa", infill_pattern="zigzag_horizontal", infill_density=100.0),
    )

    layer = optimized.layers[0]
    assert len(layer.resin_paths) == 3
    assert optimized is source
    assert np.all(np.diff(layer.resin_paths[0].extrusion) >= 0.0)


def test_gcode_source_trims_only_infill_terminal_loop_and_rebuilds_travel(monkeypatch):
    loop_path = _terminal_loop_path()
    next_path = _path([8, 0, 0.5, 0, 0, 0], [9, 0, 0.5, 0, 0, 0], 7.0)
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill", "outer_contour"]}},
            "motion_order": {"0": [
                {"kind": "deposit", "index": 0},
                {"kind": "travel", "index": 0},
                {"kind": "deposit", "index": 1},
            ]},
        },
        layers=[LayerPaths(0, [loop_path, next_path], [], [
            TravelPath(0, np.asarray([
                [2.8155, 0.1065, 0.5, 0, 0, 0], [8.0, 0.0, 0.5, 0, 0, 0],
            ])),
        ])],
    )
    monkeypatch.setattr(
        "kuka_slicer.gcode_legacy_postprocess.solid_geometry_at_z",
        lambda *_args: box(-1, -1, 10, 2),
    )

    optimized = apply_legacy_resin_optimization(
        source, _mesh(), SliceConfig(slicing_kernel="prusa", infill_pattern="triangles")
    )

    layer = optimized.layers[0]
    trimmed = layer.resin_paths[0]
    assert np.array_equal(trimmed.points, loop_path.points[:2])
    assert np.array_equal(trimmed.extrusion, loop_path.extrusion[:2])
    assert np.array_equal(layer.resin_paths[1].points, next_path.points)
    assert optimized.meta["path_roles"]["R"]["0"] == ["infill", "outer_contour"]
    assert optimized.meta["prusa_terminal_infill_loop_trim_layers"] == [0]
    assert optimized.meta["motion_order"]["0"] == [
        {"kind": "deposit", "index": 0},
        {"kind": "travel", "index": 0},
        {"kind": "deposit", "index": 1},
    ]
    route = layer.travel_paths[0].points
    assert np.allclose(route[0, :3], trimmed.points[-1, :3])
    assert np.allclose(route[-1, :3], next_path.points[0, :3])
    assert np.all(np.diff(trimmed.extrusion) >= 0.0)


def test_gcode_source_terminal_loop_travel_routes_around_hole(monkeypatch):
    loop_path = _terminal_loop_path()
    next_path = _path([7, 0, 0.5, 0, 0, 0], [8, 0, 0.5, 0, 0, 0], 7.0)
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill", "outer_contour"]}},
            "motion_order": {"0": [
                {"kind": "deposit", "index": 0},
                {"kind": "travel", "index": 0},
                {"kind": "deposit", "index": 1},
            ]},
        },
        layers=[LayerPaths(0, [loop_path, next_path], [], [
            TravelPath(0, np.asarray([
                [2.8155, 0.1065, 0.5, 0, 0, 0], [7.0, 0.0, 0.5, 0, 0, 0],
            ])),
        ])],
    )
    solid = box(-1, -2, 10, 2).difference(box(4, -1, 6, 1))
    monkeypatch.setattr(
        "kuka_slicer.gcode_legacy_postprocess.solid_geometry_at_z",
        lambda *_args: solid,
    )

    optimized = apply_legacy_resin_optimization(
        source, _mesh(), SliceConfig(slicing_kernel="prusa", infill_pattern="triangles")
    )

    route = optimized.layers[0].travel_paths[0].points
    assert len(route) > 2
    assert solid.covers(LineString(route[:, :2]))


def test_gcode_source_applies_brim_one_stroke_after_parse(monkeypatch):
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["brim", "brim"]}},
            "motion_order": {"0": [
                {"kind": "deposit", "index": 0},
                {"kind": "travel", "index": 0},
                {"kind": "deposit", "index": 1},
            ]},
        },
        layers=[LayerPaths(0, [
            _path([0, 0, 0.5, 0, 0, 0], [2, 0, 0.5, 0, 0, 0], 0.0),
            _path([2, 1, 0.5, 0, 0, 0], [0, 1, 0.5, 0, 0, 0], 1.0),
        ])],
    )
    monkeypatch.setattr(
        "kuka_slicer.gcode_legacy_postprocess._connect_brim_paths_one_stroke",
        lambda *_args: [np.asarray([[0, 0], [2, 0], [2, 1], [0, 1]], dtype=np.float64)],
    )

    optimized = apply_legacy_resin_optimization(
        source,
        _mesh(),
        SliceConfig(slicing_kernel="prusa", brim_one_stroke=True),
    )

    layer = optimized.layers[0]
    assert len(layer.resin_paths) == 1
    assert optimized.meta["path_roles"]["R"]["0"] == ["brim"]
    assert optimized.meta["motion_order"]["0"] == [{"kind": "deposit", "index": 0}]
    assert not layer.travel_paths
    assert np.all(np.diff(layer.resin_paths[0].extrusion) >= 0.0)


def test_connect_brim_paths_one_stroke_balances_long_chords_and_handles_closed_rings():
    from shapely.geometry import Polygon
    from kuka_slicer.slicer import _connect_brim_paths_one_stroke

    base = Polygon([(0.0, 0.0), (160.0, 0.0), (160.0, 80.0), (0.0, 80.0)])
    closed_rings = [
        np.asarray(base.buffer(offset, join_style="round").exterior.coords, dtype=np.float64)
        for offset in (1.0, 3.0, 5.0, 7.0)
    ]

    connected = _connect_brim_paths_one_stroke(closed_rings, line_width=2.0, tolerance=1e-4)

    assert len(connected) == 1
    xy = np.asarray(connected[0], dtype=np.float64)
    deltas = np.diff(xy, axis=0)
    seg_lens = np.hypot(deltas[:, 0], deltas[:, 1])
    assert float(seg_lens.max()) <= 8.05
    nz = seg_lens > 1e-6
    u = deltas[nz] / seg_lens[nz, None]
    dots = (u[:-1] * u[1:]).sum(axis=1)
    assert int(np.count_nonzero(dots < -0.5)) == 0
    for ring in closed_rings:
        assert float(np.linalg.norm(xy - ring[0], axis=1).min()) <= 1e-4


def test_prusa_wide_brim_one_stroke_core_export_has_zero_foldbacks(tmp_path):
    import pytest
    from external_npz_preprocessor.export_runner import convert_source_job
    from external_npz_preprocessor.process_params import ProcessParams
    from external_npz_preprocessor.source_gcode import load_source_gcode, translate_source_job
    from kuka_slicer.prusa_backend import require_native, slice_mesh_to_job_with_prusa
    from kuka_slicer.stl_io import Mesh

    try:
        require_native()
    except Exception:
        pytest.skip("native Prusa bridge unavailable")

    def _box(x0, y0, x1, y1, z0, z1):
        v = [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ]
        faces = [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
        ]
        return Mesh(np.asarray([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float64))

    mesh = _box(0.0, 0.0, 200.0, 140.0, 0.0, 0.5)
    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        brim_enabled=True,
        brim_width_mm=15.0,
        brim_type="outer_only",
        brim_separation_mm=0.0,
        brim_one_stroke=True,
    )
    job = slice_mesh_to_job_with_prusa(mesh, cfg)
    gcode_path = tmp_path / "rect_brim.gcode"
    gcode_path.write_bytes(
        job.native_gcode if isinstance(job.native_gcode, bytes) else job.native_gcode.encode("utf-8")
    )
    src_job = translate_source_job(
        load_source_gcode(gcode_path),
        job.native_gcode_translation_mm or (0.0, 0.0, 0.0),
    )
    optimized = apply_legacy_resin_optimization(
        src_job,
        mesh,
        cfg,
        native_gcode=job.native_gcode,
        gcode_z_translation_mm=float((job.native_gcode_translation_mm or (0.0, 0.0, 0.0))[2]),
    )
    roles0 = optimized.meta["path_roles"]["R"]["0"]
    assert sum(1 for r in roles0 if r == "brim") == 1

    core_npz = tmp_path / "rect_brim_core.npz"
    params = ProcessParams(
        primeline_enabled=False,
        corner_angle_deg=45.0,
        corner_retreat_ratio=0.65,
        density=6,
        degree=3,
        max_fit_points_per_segment=20000,
    )
    convert_source_job(
        optimized,
        source_path=gcode_path,
        output_path=core_npz,
        params=params,
        chunk_size=5_000_000,
    )

    with np.load(core_npz, allow_pickle=False) as data:
        layer0 = data["layer_index"] == 0
        mt = data["move_type"]
        brim_pids = []
        for pid in np.unique(data["path_id"][layer0]):
            m = layer0 & (data["path_id"] == pid) & ((mt == 1) | (mt == 3))
            if int(m.sum()) < 10:
                continue
            xs, ys = data["x"][m], data["y"][m]
            if float(xs.max() - xs.min()) > 210.0 and float(ys.max() - ys.min()) > 150.0:
                brim_pids.append(int(pid))
        assert len(brim_pids) == 1
        m_brim = layer0 & (data["path_id"] == brim_pids[0])
        m_fit = m_brim & (mt == 3)
        m_travel = m_brim & ((mt == 0) | (mt == 2))
        assert int(m_travel.sum()) == 0
        assert int(data["path_end_flag"][m_brim].sum()) == 1
        assert int(m_fit.sum()) > 1000
        xs, ys = data["x"][m_fit], data["y"][m_fit]
        dx, dy = np.diff(xs), np.diff(ys)
        seg = np.hypot(dx, dy)
        nz = seg > 1e-5
        ux, uy = dx[nz] / seg[nz], dy[nz] / seg[nz]
        revs = int(np.count_nonzero((ux[:-1] * ux[1:] + uy[:-1] * uy[1:]) < -0.5))
        assert revs == 0
        # Top straight edge of the outermost Brim ring must remain straight.
        y_top = float(ys.max())
        top_mask = (xs >= float(xs.min()) + 30.0) & (xs <= float(xs.max()) - 30.0) & (ys > y_top - 0.5)
        assert int(top_mask.sum()) > 100
        assert float(ys[top_mask].max() - ys[top_mask].min()) < 0.01
