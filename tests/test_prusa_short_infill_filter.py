"""Tests for Prusa-only short resin infill dropping and travel/print continuity."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString, box

from kuka_slicer import ui_server

ui_server._ensure_offline_planner_import_paths()
from external_npz_preprocessor.converter import source_job_to_parsed_commands
from external_npz_preprocessor.export_runner import convert_source_job
from external_npz_preprocessor.process_params import ProcessParams
from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob, TravelPath

from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from kuka_slicer.gcode_legacy_postprocess import apply_legacy_resin_optimization
from kuka_slicer.prusa_backend import slice_mesh_to_job_with_prusa
from kuka_slicer.prusa_short_infill import (
    DEFAULT_PRUSA_MIN_INFILL_PATH_LENGTH_MM,
    filter_short_prusa_infill_external_job,
    filter_short_prusa_infill_source_job,
    path_nominal_length_mm,
)
from kuka_slicer.slicer import PrusaGeometryConfig, SliceConfig
from kuka_slicer.stl_io import Mesh


def _flat_mesh() -> Mesh:
    return Mesh(np.asarray([[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]]], dtype=np.float32))


def _mat_path(start, end, e0, e1=None, order=0) -> MaterialPath:
    pts = np.asarray([start, end], dtype=np.float64)
    if e1 is None:
        e1 = e0 + 1.0
    return MaterialPath("R", order, pts, np.asarray([e0, e1], dtype=np.float64))


def _travel_path(start, end, order=0) -> TravelPath:
    return TravelPath(order, np.asarray([start, end], dtype=np.float64))


def _xyz(x, y, z):
    return [float(x), float(y), float(z), 0.0, 0.0, 0.0]


def test_only_infill_below_threshold_is_dropped_and_exact_boundary_kept():
    source = SourceJob(
        meta={
            "path_roles": {
                "R": {"0": ["brim", "outer_contour", "infill", "infill", "infill", "raft"]}
            },
            "motion_order": {
                "0": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 2},
                    {"kind": "travel", "index": 2},
                    {"kind": "deposit", "index": 3},
                    {"kind": "travel", "index": 3},
                    {"kind": "deposit", "index": 4},
                    {"kind": "travel", "index": 4},
                    {"kind": "deposit", "index": 5},
                ]
            },
        },
        layers=[
            LayerPaths(
                0,
                resin_paths=[
                    _mat_path(_xyz(0, 0, 0.5), _xyz(1.0, 0, 0.5), 0.0, 0.2, 0),   # brim 1.0mm -> keep
                    _mat_path(_xyz(2, 0, 0.5), _xyz(3.5, 0, 0.5), 0.2, 0.5, 1),   # outer 1.5mm -> keep
                    _mat_path(_xyz(4, 0, 0.5), _xyz(6.99, 0, 0.5), 0.5, 1.0, 2),  # infill 2.99mm -> drop
                    _mat_path(_xyz(7, 0, 0.5), _xyz(10.0, 0, 0.5), 1.0, 1.6, 3),  # infill 3.00mm -> keep
                    _mat_path(_xyz(11, 0, 0.5), _xyz(12.2, 0, 0.5), 1.6, 1.9, 4), # infill 1.20mm -> drop
                    _mat_path(_xyz(13, 0, 0.5), _xyz(14.0, 0, 0.5), 1.9, 2.1, 5), # raft 1.0mm -> keep
                ],
                travel_paths=[
                    _travel_path(_xyz(1.0, 0, 0.5), _xyz(2.0, 0, 0.5), 0),
                    _travel_path(_xyz(3.5, 0, 0.5), _xyz(4.0, 0, 0.5), 1),
                    _travel_path(_xyz(6.99, 0, 0.5), _xyz(7.0, 0, 0.5), 2),
                    _travel_path(_xyz(10.0, 0, 0.5), _xyz(11.0, 0, 0.5), 3),
                    _travel_path(_xyz(12.2, 0, 0.5), _xyz(13.0, 0, 0.5), 4),
                ],
            )
        ],
    )

    filtered = filter_short_prusa_infill_source_job(
        source,
        None,
        min_length_mm=3.0,
        line_width=2.0,
        tolerance=1e-4,
    )

    layer = filtered.layers[0]
    assert filtered.meta["path_roles"]["R"]["0"] == ["brim", "outer_contour", "infill", "raft"]
    assert len(layer.resin_paths) == 4
    assert [path_nominal_length_mm(p.points) for p in layer.resin_paths] == pytest.approx(
        [1.0, 1.5, 3.0, 1.0]
    )
    assert filtered.meta["prusa_short_infill_filter"]["dropped_count_total"] == 2
    assert filtered.meta["prusa_short_infill_filter"]["dropped_by_layer"] == {"0": 2}
    # Check travel continuity across every deposit->travel->deposit boundary
    assert len(layer.travel_paths) == 3
    assert np.allclose(layer.travel_paths[0].points[0, :3], [1.0, 0.0, 0.5])
    assert np.allclose(layer.travel_paths[0].points[-1, :3], [2.0, 0.0, 0.5])
    assert np.allclose(layer.travel_paths[1].points[0, :3], [3.5, 0.0, 0.5])
    assert np.allclose(layer.travel_paths[1].points[-1, :3], [7.0, 0.0, 0.5])
    assert np.allclose(layer.travel_paths[2].points[0, :3], [10.0, 0.0, 0.5])
    assert np.allclose(layer.travel_paths[2].points[-1, :3], [13.0, 0.0, 0.5])
    assert filtered.meta["motion_order"]["0"] == [
        {"kind": "deposit", "index": 0},
        {"kind": "travel", "index": 0},
        {"kind": "deposit", "index": 1},
        {"kind": "travel", "index": 1},
        {"kind": "deposit", "index": 2},
        {"kind": "travel", "index": 2},
        {"kind": "deposit", "index": 3},
    ]


def test_consecutive_short_infill_and_hole_safe_travel_rebuild(monkeypatch):
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill", "infill", "infill", "infill"]}},
            "motion_order": {
                "0": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 2},
                    {"kind": "travel", "index": 2},
                    {"kind": "deposit", "index": 3},
                ]
            },
        },
        layers=[
            LayerPaths(
                0,
                resin_paths=[
                    _mat_path(_xyz(0, 0, 0.5), _xyz(3.5, 0, 0.5), 0.0, 1.0, 0),    # keep
                    _mat_path(_xyz(4.0, 2, 0.5), _xyz(5.0, 2, 0.5), 1.0, 1.2, 1),  # 1.0mm drop
                    _mat_path(_xyz(6.0, 2, 0.5), _xyz(7.5, 2, 0.5), 1.2, 1.5, 2),  # 1.5mm drop
                    _mat_path(_xyz(8.0, 0, 0.5), _xyz(12.0, 0, 0.5), 1.5, 2.5, 3), # keep
                ],
                travel_paths=[
                    _travel_path(_xyz(3.5, 0, 0.5), _xyz(4.0, 2, 0.5), 0),
                    _travel_path(_xyz(5.0, 2, 0.5), _xyz(6.0, 2, 0.5), 1),
                    _travel_path(_xyz(7.5, 2, 0.5), _xyz(8.0, 0, 0.5), 2),
                ],
            )
        ],
    )
    solid = box(-1, -3, 13, 3).difference(box(5, -1, 7, 1))
    monkeypatch.setattr(
        "kuka_slicer.prusa_short_infill.solid_geometry_at_z",
        lambda *_args: solid,
    )

    filtered = filter_short_prusa_infill_source_job(
        source,
        _flat_mesh(),
        min_length_mm=3.0,
        line_width=1.0,
        tolerance=1e-4,
    )

    layer = filtered.layers[0]
    assert len(layer.resin_paths) == 2
    assert len(layer.travel_paths) == 1
    route = layer.travel_paths[0].points
    assert len(route) > 2
    assert np.allclose(route[0, :3], [3.5, 0.0, 0.5])
    assert np.allclose(route[-1, :3], [8.0, 0.0, 0.5])
    assert solid.covers(LineString(route[:, :2]))


def test_layer_end_and_layer_start_drops_maintain_cross_layer_continuity():
    # Layer 0 ends with a short infill (dropped); Layer 1 starts with a short infill (dropped).
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(
                0,
                "R",
                [
                    np.asarray([[0, 0, 0.5], [10, 0, 0.5]], dtype=np.float64),     # outer_contour
                    np.asarray([[10, 2, 0.5], [11.5, 2, 0.5]], dtype=np.float64),  # 1.5mm infill -> drop
                ],
                [
                    np.asarray([0.0, 2.0], dtype=np.float64),
                    np.asarray([2.0, 2.3], dtype=np.float64),
                ],
            ),
            MaterialPaths(
                1,
                "R",
                [
                    np.asarray([[12, 3, 1.0], [13.0, 3, 1.0]], dtype=np.float64),  # 1.0mm infill -> drop
                    np.asarray([[2, 5, 1.0], [8, 5, 1.0]], dtype=np.float64),      # 6.0mm infill -> keep
                ],
                [
                    np.asarray([2.3, 2.5], dtype=np.float64),
                    np.asarray([2.5, 3.7], dtype=np.float64),
                ],
            ),
        ],
        travel_paths=[
            TravelPaths(
                0,
                [
                    np.asarray([[-5, -5, 0.5], [0, 0, 0.5]], dtype=np.float64),
                    np.asarray([[10, 0, 0.5], [10, 2, 0.5]], dtype=np.float64),
                ],
            ),
            TravelPaths(
                1,
                [
                    np.asarray([[11.5, 2, 1.0], [12, 3, 1.0]], dtype=np.float64),
                    np.asarray([[13.0, 3, 1.0], [2, 5, 1.0]], dtype=np.float64),
                ],
            ),
        ],
        meta={
            "path_roles": {
                "R": {
                    "0": ["outer_contour", "infill"],
                    "1": ["infill", "infill"],
                }
            },
            "motion_order": {
                "0": [
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 1},
                ],
                "1": [
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 1},
                ],
            },
        },
    )

    filtered = filter_short_prusa_infill_external_job(
        job,
        None,
        min_length_mm=3.0,
        line_width=2.0,
        tolerance=1e-4,
    )

    # Layer 0: trailing ghost travel removed; only startup travel + outer_contour remain.
    l0_r = filtered.material_paths[0]
    l0_t = filtered.travel_paths[0]
    assert len(l0_r.paths) == 1
    assert len(l0_t.paths) == 1
    assert np.allclose(l0_t.paths[0][-1], [0, 0, 0.5])
    assert filtered.meta["motion_order"]["0"] == [
        {"kind": "travel", "index": 0},
        {"kind": "deposit", "index": 0},
    ]

    # Layer 1: leading travel now starts directly from Layer 0's new end (10, 0) at z=1.0
    # and goes straight to Layer 1's first kept deposit start (2, 5, 1.0).
    l1_r = filtered.material_paths[1]
    l1_t = filtered.travel_paths[1]
    assert len(l1_r.paths) == 1
    assert len(l1_t.paths) == 1
    assert np.allclose(l1_t.paths[0][0], [10.0, 0.0, 1.0])
    assert np.allclose(l1_t.paths[0][-1], [2.0, 5.0, 1.0])
    assert filtered.meta["motion_order"]["1"] == [
        {"kind": "travel", "index": 0},
        {"kind": "deposit", "index": 0},
    ]


def test_layer0_drop_without_leading_travel_does_not_invent_ghost_travel():
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill", "infill"]}},
            "motion_order": {
                "0": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                ]
            },
        },
        layers=[
            LayerPaths(
                0,
                resin_paths=[
                    _mat_path(_xyz(0, 0, 0.5), _xyz(1.0, 0, 0.5), 0.0, 0.2, 0),
                    _mat_path(_xyz(5, 5, 0.5), _xyz(10.0, 5, 0.5), 0.2, 1.2, 1),
                ],
                travel_paths=[_travel_path(_xyz(1.0, 0, 0.5), _xyz(5, 5, 0.5), 0)],
            )
        ],
    )

    filtered = filter_short_prusa_infill_source_job(
        source,
        None,
        min_length_mm=3.0,
        line_width=2.0,
        tolerance=1e-4,
    )

    layer = filtered.layers[0]
    assert len(layer.resin_paths) == 1
    assert layer.travel_paths == []
    assert filtered.meta["motion_order"]["0"] == [{"kind": "deposit", "index": 0}]


def test_empty_layer_floor_guard_retains_longest_short_infill():
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["infill", "infill", "infill"]}},
            "motion_order": {
                "0": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 2},
                ]
            },
        },
        layers=[
            LayerPaths(
                0,
                resin_paths=[
                    _mat_path(_xyz(0, 0, 0.5), _xyz(0.8, 0, 0.5), 0.0, 0.2, 0),
                    _mat_path(_xyz(2, 0, 0.5), _xyz(4.4, 0, 0.5), 0.2, 0.7, 1),  # longest (2.4mm)
                    _mat_path(_xyz(6, 0, 0.5), _xyz(7.5, 0, 0.5), 0.7, 1.0, 2),
                ],
                travel_paths=[
                    _travel_path(_xyz(0.8, 0, 0.5), _xyz(2.0, 0, 0.5), 0),
                    _travel_path(_xyz(4.4, 0, 0.5), _xyz(6.0, 0, 0.5), 1),
                ],
            )
        ],
    )

    filtered = filter_short_prusa_infill_source_job(
        source,
        None,
        min_length_mm=3.0,
        line_width=2.0,
        tolerance=1e-4,
    )

    layer = filtered.layers[0]
    assert len(layer.resin_paths) == 1
    assert path_nominal_length_mm(layer.resin_paths[0].points) == pytest.approx(2.4)
    assert filtered.meta["prusa_short_infill_filter"]["floor_guarded_layers"] == [0]
    assert filtered.meta["prusa_short_infill_filter"]["dropped_count_total"] == 2


def test_gcode_postprocess_drops_infill_that_becomes_short_after_terminal_loop_trim(monkeypatch):
    # Stem is 2.5 mm + small terminal hexagon loop (~1.1 mm) => 3.6 mm before trim, 2.5 mm after trim.
    xy = np.asarray([
        [0.0, 0.0], [2.5, 0.0], [2.6845, 0.1065], [2.6845, 0.3195],
        [2.5, 0.426], [2.3155, 0.3195], [2.3155, 0.1065],
    ])
    pts = np.column_stack((xy, np.full(len(xy), 0.5), np.zeros((len(xy), 3))))
    short_after_trim = MaterialPath("R", 1, pts, np.linspace(1.0, 2.0, len(pts)))
    source = SourceJob(
        meta={
            "path_roles": {"R": {"0": ["outer_contour", "infill", "infill"]}},
            "motion_order": {
                "0": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 2},
                ]
            },
        },
        layers=[
            LayerPaths(
                0,
                resin_paths=[
                    _mat_path(_xyz(-2, 0, 0.5), _xyz(-1, 0, 0.5), 0.0, 1.0, 0),
                    short_after_trim,
                    _mat_path(_xyz(8, 0, 0.5), _xyz(14, 0, 0.5), 2.0, 4.0, 2),
                ],
                travel_paths=[
                    _travel_path(_xyz(-1, 0, 0.5), _xyz(0, 0, 0.5), 0),
                    _travel_path(_xyz(2.3155, 0.1065, 0.5), _xyz(8, 0, 0.5), 1),
                ],
            )
        ],
    )
    solid = box(-3, -2, 16, 2)
    monkeypatch.setattr("kuka_slicer.gcode_legacy_postprocess.solid_geometry_at_z", lambda *_args: solid)
    monkeypatch.setattr("kuka_slicer.prusa_short_infill.solid_geometry_at_z", lambda *_args: solid)
    monkeypatch.setattr("kuka_slicer.honeycomb_pathing.solid_geometry_at_z", lambda *_args: solid)

    optimized = apply_legacy_resin_optimization(
        source,
        _flat_mesh(),
        SliceConfig(slicing_kernel="prusa", infill_pattern="zigzag_horizontal"),
    )

    layer = optimized.layers[0]
    assert len(layer.resin_paths) == 2
    assert optimized.meta["path_roles"]["R"]["0"] == ["outer_contour", "infill"]
    assert len(layer.travel_paths) == 1
    assert np.allclose(layer.travel_paths[0].points[0, :3], [-1.0, 0.0, 0.5])
    assert np.allclose(layer.travel_paths[0].points[-1, :3], [8.0, 0.0, 0.5])


def test_filtered_source_job_converts_cleanly_to_valid_core_npz(tmp_path):
    # Verify downstream converter + Core NPZ contract with dropped middle & end strokes.
    def _poly3(a, b, c, e0, e2, order):
        pts = np.asarray([a, b, c], dtype=np.float64)
        return MaterialPath("R", order, pts, np.asarray([e0, 0.5 * (e0 + e2), e2], dtype=np.float64))

    source = SourceJob(
        meta={
            "path_roles": {
                "R": {
                    "0": ["outer_contour", "infill", "infill", "infill"],
                    "1": ["outer_contour", "infill"],
                }
            },
            "motion_order": {
                "0": [
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 1},
                    {"kind": "travel", "index": 2},
                    {"kind": "deposit", "index": 2},
                    {"kind": "travel", "index": 3},
                    {"kind": "deposit", "index": 3},
                ],
                "1": [
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 1},
                    {"kind": "deposit", "index": 1},
                ],
            },
        },
        layers=[
            LayerPaths(
                0,
                resin_paths=[
                    _poly3(_xyz(0, 0, 0.5), _xyz(5, 0.8, 0.5), _xyz(10, 0, 0.5), 0.0, 2.0, 0),
                    _mat_path(_xyz(10, 2, 0.5), _xyz(11.2, 2, 0.5), 2.0, 2.2, 1),  # drop
                    _poly3(_xyz(2, 4, 0.5), _xyz(5.5, 4.8, 0.5), _xyz(9, 4, 0.5), 2.2, 3.6, 2),  # keep
                    _mat_path(_xyz(9, 6, 0.5), _xyz(10.0, 6, 0.5), 3.6, 3.8, 3),   # drop (layer end)
                ],
                travel_paths=[
                    _travel_path(_xyz(0, 0, 0.5), _xyz(0, 0, 0.5), 0),
                    _travel_path(_xyz(10, 0, 0.5), _xyz(10, 2, 0.5), 1),
                    _travel_path(_xyz(11.2, 2, 0.5), _xyz(2, 4, 0.5), 2),
                    _travel_path(_xyz(9, 4, 0.5), _xyz(9, 6, 0.5), 3),
                ],
            ),
            LayerPaths(
                1,
                resin_paths=[
                    _poly3(_xyz(0, 0, 1.0), _xyz(5, 0.8, 1.0), _xyz(10, 0, 1.0), 3.8, 5.8, 0),
                    _poly3(_xyz(2, 4, 1.0), _xyz(5.5, 4.8, 1.0), _xyz(9, 4, 1.0), 5.8, 7.2, 1),
                ],
                travel_paths=[
                    _travel_path(_xyz(10.0, 6, 1.0), _xyz(0, 0, 1.0), 0),
                    _travel_path(_xyz(10, 0, 1.0), _xyz(2, 4, 1.0), 1),
                ],
            ),
        ],
    )

    filtered = filter_short_prusa_infill_source_job(
        source, None, min_length_mm=3.0, line_width=2.0, tolerance=1e-4
    )
    params = ProcessParams()
    commands = source_job_to_parsed_commands(filtered, params)
    assert commands
    out_npz = tmp_path / "filtered_core.npz"
    convert_source_job(filtered, source_path="synthetic.npz", output_path=out_npz, params=params)

    with np.load(out_npz, allow_pickle=False) as data:
        for required_key in (
            "seq", "x", "y", "z", "a", "b", "c", "e",
            "tool_id", "move_type", "event_flag", "path_id", "layer_index",
        ):
            assert required_key in data.files
        # 1 primeline + 2 layers x 2 kept strokes = 5 spatially moving print path_ids (2 dropped strokes absent).
        mt_keys = [k.decode() for k in data["move_type_vocab_keys"]]
        mt_vals = data["move_type_vocab_vals"]
        print_codes = {
            int(mt_vals[mt_keys.index(name)])
            for name in ("PRINT", "PRINT_FIT")
            if name in mt_keys
        }
        motion = data["event_flag"] == 0
        xyz = np.column_stack((data["x"][motion], data["y"][motion], data["z"][motion]))
        step_dist = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        assert float(step_dist.max()) < 0.2
        mt_motion = data["move_type"][motion]
        pid_motion = data["path_id"][motion]
        moving_print = np.isin(mt_motion[1:], list(print_codes)) & (step_dist > 1e-6)
        assert len(np.unique(pid_motion[1:][moving_print])) == 5


def test_ui_exposes_parses_and_persists_prusa_min_infill_length(monkeypatch):
    monkeypatch.setattr(ui_server, "_load_prusa_params", lambda: {})
    html = ui_server._index_html()
    assert 'id="prusaMinInfillLength"' in html
    assert "['prusaMinInfillLength', 'prusa_min_infill_length']" in html
    assert "formData.append('prusa_min_infill_length'" in html

    shared = {
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
    }
    default_cfg = ui_server._parse_prusa_slice_config({}, shared, "z")
    assert default_cfg.prusa_geometry.min_infill_path_length_mm == DEFAULT_PRUSA_MIN_INFILL_PATH_LENGTH_MM

    custom_cfg = ui_server._parse_prusa_slice_config(
        {"prusa_min_infill_length": ["4.5"]}, shared, "z"
    )
    assert custom_cfg.prusa_geometry.min_infill_path_length_mm == 4.5

    disabled_cfg = ui_server._parse_prusa_slice_config(
        {"prusa_min_infill_length": ["0"]}, shared, "z"
    )
    assert disabled_cfg.prusa_geometry.min_infill_path_length_mm == 0.0

    with pytest.raises(ValueError):
        ui_server._parse_prusa_slice_config({"prusa_min_infill_length": ["-1"]}, shared, "z")

    normalized = ui_server._normalize_prusa_params({"prusa_min_infill_length": "3.5"})
    assert normalized["prusa_min_infill_length"] == 3.5


def test_prusa_backend_skips_short_infill_filter_when_zero(monkeypatch):
    class Native:
        def slice_print_paths(self, vertices, faces, **kwargs):
            return {
                "layers": [
                    {
                        "z": 10.5,
                        "paths": [
                            [[10.0, 10.0, 10.5], [15.0, 10.0, 10.5]],
                            [[16.0, 10.0, 10.5], [17.0, 10.0, 10.5]],
                        ],
                        "extrusion": [[0.0, 1.0], [1.0, 1.2]],
                        "roles": ["outer_contour", "infill"],
                        "travel": [[[15.0, 10.0, 10.5], [16.0, 10.0, 10.5]]],
                        "motions": [
                            {"kind": "deposit", "index": 0},
                            {"kind": "travel", "index": 0},
                            {"kind": "deposit", "index": 1},
                        ],
                    }
                ]
            }

    monkeypatch.setattr("kuka_slicer.prusa_backend.require_native", lambda: Native())
    verts = np.asarray(
        [[[0, 0, 0], [10, 0, 0], [0, 10, 0]], [[0, 0, 1], [10, 0, 1], [0, 10, 1]]],
        dtype=np.float32,
    )
    filtered_job = slice_mesh_to_job_with_prusa(
        Mesh(verts),
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            prusa_geometry=PrusaGeometryConfig(min_infill_path_length_mm=3.0),
        ),
    )
    assert len(filtered_job.material_paths[0].paths) == 1
    assert filtered_job.travel_paths == []

    kept_job = slice_mesh_to_job_with_prusa(
        Mesh(verts),
        SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            prusa_geometry=PrusaGeometryConfig(min_infill_path_length_mm=0.0),
        ),
    )
    assert len(kept_job.material_paths[0].paths) == 2
    assert len(kept_job.travel_paths[0].paths) == 1
