import math

import inspect
import json

import numpy as np
import pytest
from shapely import maximum_inscribed_circle
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

import kuka_slicer.slicer as slicer_module
from kuka_slicer.external_npz import (
    ExternalSourceJob,
    MaterialPaths,
    TravelPaths,
    write_external_source_npz,
)
from kuka_slicer.slicer import (
    DEFAULT_FIBER_LAYER_HEIGHT_MM,
    DEFAULT_FIBER_LINE_WIDTH_MM,
    DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT,
    DEFAULT_RESIN_INFILL_OVERLAP_PERCENT,
    DEFAULT_RESIN_LAYER_HEIGHT_MM,
    DEFAULT_RESIN_LINE_WIDTH_MM,
    DEFAULT_RESIN_PLANNING_LINE_WIDTH_MM,
    DEFAULT_PRUSA_RAFT_CONTACT_DISTANCE_MM,
    DEFAULT_PRUSA_RAFT_EXPANSION_MM,
    DEFAULT_PRUSA_RAFT_FIRST_LAYER_DENSITY_PERCENT,
    DEFAULT_PRUSA_RAFT_FIRST_LAYER_EXPANSION_MM,
    DEFAULT_PRUSA_RAFT_LAYER_COUNT,
    PrusaGeometryConfig,
    PrusaRaftConfig,
    RaftLayerConfig,
    SliceConfig,
    _build_resin_paths,
    _centerline_connector_is_clear,
    _concentric_infill_geometry,
    _connect_resin_infill_paths,
    _filter_concentric_paths_by_spacing,
    _filter_paths_covered_by_geometry,
    _finish_solid_fill_paths,
    _libslic3r_fill_surface_overlap_offset,
    _perimeter_paths_from_geometry,
    _raft_geometry_for_layer,
    _raft_lattice_infill_paths,
    _raft_reserved_void_geometry,
    _raft_zigzag_infill_paths,
    _resin_infill_surface_geometry,
    _residual_correction_has_sufficient_novel_area,
    _smooth_path_corners_into_paths,
    _smooth_path_corners,
    _solid_spacing_adjustment_limit,
    _uniform_concentric_offsets,
    add_raft_to_job,
    merge_adjacent_connected_paths,
    normalize_job_xy_origin,
    optimize_triangle_infill_travel,
    recommended_geometry_tolerance,
    recommended_pyslm_strategy_defaults,
    slice_mesh_to_job,
)
from kuka_slicer.stl_io import Mesh
from kuka_slicer.ui_server import (
    DEFAULT_UI_RESIN_INFILL_OVERLAP_PERCENT,
    _conformal_spec_ui_summary,
    _choose_mapped_surface_npz_file,
    _load_surface_preview_last_directory,
    _index_html,
    _parse_prusa_slice_config,
    _resolved_slice_config,
    _preview_payload,
    _preview_payload_from_source_npz,
    _raft_layers_from_params,
    _simplify_preview_path,
    _save_surface_preview_last_directory,
    align_fiber_template_paths_to_resin,
    expand_fiber_template_for_resin_layers,
    load_fiber_template_json,
)
from kuka_slicer.surface_preview.server import conformal_lattice_config_payload


def test_cube_slice_produces_closed_square_path():
    mesh = Mesh(_cube_triangles(size=10.0))

    job = slice_mesh_to_job(mesh, SliceConfig(layer_height=5.0, infill_pattern="none"))

    assert len(job.material_paths) == 2
    group = job.material_paths[0]
    assert group.layer_index == 0
    assert group.material == "R"
    assert len(group.paths) >= 2
    path = group.paths[0]
    assert path.shape[1] == 3
    assert np.allclose(path[:, 2], 5.0)
    assert path.shape[0] >= 4


def test_geometry_filter_discards_single_point_paths():
    paths = [
        np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
    ]

    filtered = _filter_paths_covered_by_geometry(
        paths,
        Polygon([(-1.0, -1.0), (2.0, -1.0), (2.0, 1.0), (-1.0, 1.0)]),
        1e-5,
    )

    assert len(filtered) == 1
    assert filtered[0].shape == (2, 3)


def test_layer_generation_includes_top_z_layer():
    mesh = Mesh(_cube_triangles(size=5.0))

    job = slice_mesh_to_job(mesh, SliceConfig(layer_height=0.5, infill_pattern="none"))

    assert len(job.material_paths) == 10
    assert np.allclose([group.paths[0][0, 2] for group in job.material_paths], np.arange(0.5, 5.5, 0.5))


def test_first_layer_height_changes_only_the_initial_resin_z():
    mesh = Mesh(_cube_triangles(size=2.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=0.5,
            first_layer_height=0.3,
            line_width=0.1,
            infill_pattern="none",
        ),
    )

    assert np.allclose(
        [group.paths[0][0, 2] for group in job.material_paths],
        [0.3, 0.8, 1.3, 1.8],
    )
    assert job.meta["slicing"]["first_layer_height"] == 0.3


def test_fiber_template_z_is_offset_from_resin_layer_z():
    mesh = Mesh(_cube_triangles(size=1.5))
    job = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=0.5, line_width=0.1, infill_pattern="none"),
    )
    template_paths = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]

    fiber_paths_by_layer = expand_fiber_template_for_resin_layers(job, template_paths)

    resin_z_values = [group.paths[0][0, 2] for group in job.material_paths]
    assert np.allclose(resin_z_values, [0.5, 1.0, 1.5])
    assert sorted(fiber_paths_by_layer) == [1]
    assert np.allclose(
        [fiber_paths_by_layer[layer_index][0][0][2] for layer_index in sorted(fiber_paths_by_layer)],
        [1.1],
    )


def test_brim_layer_skips_fiber_and_keeps_following_resin_fiber_schedule():
    resin_paths = [
        MaterialPaths(
            index,
            "R",
            [np.asarray([[0.0, 0.0, z], [1.0, 0.0, z]], dtype=np.float64)],
        )
        for index, z in enumerate((0.4, 0.9, 1.4, 1.9))
    ]
    job = ExternalSourceJob(
        material_paths=resin_paths,
        meta={
            "slicing": {
                "prusa_brim": {"enabled": True},
                "z_max": 1.9,
            },
            "path_roles": {"R": {"0": ["brim"], "1": ["infill"]}},
        },
    )
    template_paths = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]

    fiber_paths_by_layer = expand_fiber_template_for_resin_layers(job, template_paths)

    assert np.allclose(
        [group.paths[0][0, 2] for group in job.material_paths],
        [0.4, 0.9, 1.4, 1.9],
    )
    assert sorted(fiber_paths_by_layer) == [1, 2]
    assert np.allclose(
        [fiber_paths_by_layer[index][0][0][2] for index in (1, 2)],
        [1.0, 1.5],
    )
    assert job.meta["slicing"]["fiber_initial_resin_only_layer_count"] == 1
    assert job.meta["slicing"]["fiber_first_part_layer_has_brim"] is True


def test_fiber_z_offset_keeps_prusa_travel_aligned_with_resin_layer():
    resin_paths = [
        MaterialPaths(
            index,
            "R",
            [np.asarray([[0.0, 0.0, z], [1.0, 0.0, z]], dtype=np.float64)],
        )
        for index, z in enumerate((0.4, 0.9, 1.4, 1.9))
    ]
    travel_paths = [
        TravelPaths(
            index,
            [np.asarray([[1.0, 0.0, z], [2.0, 0.0, z]], dtype=np.float64)],
        )
        for index, z in enumerate((0.4, 0.9, 1.4, 1.9))
    ]
    job = ExternalSourceJob(
        material_paths=resin_paths,
        travel_paths=travel_paths,
        meta={
            "slicing": {"prusa_brim": {"enabled": True}},
            "path_roles": {"R": {"0": ["brim"], "1": ["infill"]}},
        },
    )
    template_paths = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]

    expand_fiber_template_for_resin_layers(job, template_paths)

    assert np.allclose(
        [group.paths[0][0, 2] for group in job.material_paths if group.material == "R"],
        [0.4, 0.9, 1.4, 1.9],
    )
    assert np.allclose(
        [group.paths[0][0, 2] for group in job.travel_paths],
        [0.4, 0.9, 1.4, 1.9],
    )


def test_first_layer_height_carries_into_the_fiber_resin_schedule():
    mesh = Mesh(_cube_triangles(size=1.5))
    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=0.5,
            first_layer_height=0.3,
            line_width=0.1,
            infill_pattern="none",
        ),
    )
    template_paths = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]

    fiber_paths_by_layer = expand_fiber_template_for_resin_layers(job, template_paths)

    resin_z_values = [group.paths[0][0, 2] for group in job.material_paths]
    assert np.allclose(resin_z_values, [0.3, 0.8, 1.3])
    assert np.allclose(
        [fiber_paths_by_layer[layer_index][0][0][2] for layer_index in sorted(fiber_paths_by_layer)],
        [0.9],
    )


def test_fiber_template_skips_prusa_raft_layers():
    raft = np.asarray([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]], dtype=np.float32)
    first_part = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32)
    second_part = np.asarray([[0.0, 0.0, 1.5], [1.0, 0.0, 1.5]], dtype=np.float32)
    final_part = np.asarray([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]], dtype=np.float32)
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [raft]),
            MaterialPaths(1, "R", [first_part]),
            MaterialPaths(2, "R", [second_part]),
            MaterialPaths(3, "R", [final_part]),
        ],
        meta={"slicing": {"prusa_raft": {"layer_count": 1}}},
    )
    template_paths = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]

    fiber_paths_by_layer = expand_fiber_template_for_resin_layers(job, template_paths)

    assert np.allclose(job.material_paths[0].paths[0][:, 2], 0.5)
    assert np.allclose(job.material_paths[1].paths[0][:, 2], 1.0)
    assert np.allclose(job.material_paths[2].paths[0][:, 2], 1.5)
    assert np.allclose(job.material_paths[3].paths[0][:, 2], 2.0)
    assert sorted(fiber_paths_by_layer) == [2]
    assert np.allclose(fiber_paths_by_layer[2][0][0][2], 1.6)


def test_fiber_json_merges_multiple_path_families_at_the_same_layer_height(
    tmp_path,
):
    json_path = tmp_path / "two_families.json"
    json_path.write_text(
        """
        {
          "S+-family": [
            [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0}]
          ],
          "S--family": [
            [[2.0, 0.0], [3.0, 0.0]]
          ]
        }
        """,
        encoding="utf-8",
    )

    template_paths = load_fiber_template_json(json_path)

    assert template_paths == [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    ]

    mesh = Mesh(_cube_triangles(size=1.5))
    job = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=0.5, line_width=0.1, infill_pattern="none"),
    )
    fiber_paths_by_layer = expand_fiber_template_for_resin_layers(
        job,
        template_paths,
    )

    assert sorted(fiber_paths_by_layer) == [1]
    assert len(fiber_paths_by_layer[1]) == 2
    assert all(
        np.allclose(np.asarray(path)[:, 2], 1.1)
        for path in fiber_paths_by_layer[1]
    )


def test_fiber_json_loads_optimized_final_paths_with_top_level_metadata(tmp_path):
    json_path = tmp_path / "optimized_result.json"
    json_path.write_text(
        """
        {
          "contour_count": 25,
          "contour_offset_mm": 1.5,
          "domain": {"outer": [], "holes": []},
          "accepted_connectors": [],
          "final_paths": [
            {
              "path_id": "optimized-0000",
              "source_family": "optimized",
              "source_index": 0,
              "closed": false,
              "points": [
                {"x": 1.25, "y": 2.5},
                {"x": 3.75, "y": 4.0}
              ]
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    assert load_fiber_template_json(json_path) == [
        [[1.25, 2.5, 0.0], [3.75, 4.0, 0.0]]
    ]


def test_fiber_json_loads_canonical_one_record_per_path_format(tmp_path):
    json_path = tmp_path / "canonical_fiber_paths.json"
    json_path.write_text(
        """
        {
          "format": "external_fiber_paths_v1",
          "unit": "mm",
          "coordinate_system": "project_default",
          "point_columns": ["x", "y"],
          "path_order": "sequence",
          "paths": [
            {
              "path_id": "S+-0000",
              "family": "S+-family",
              "source_index": 0,
              "sequence": 0,
              "closed": false,
              "points": [
                {"x": 1.0, "y": 2.0},
                {"x": 3.0, "y": 4.0}
              ]
            },
            {
              "path_id": "T-0000",
              "family": "T-family",
              "source_index": 0,
              "sequence": 1,
              "closed": false,
              "points": [[5.0, 6.0], [7.0, 8.0]]
            }
          ],
          "connectors": []
        }
        """,
        encoding="utf-8",
    )

    assert load_fiber_template_json(json_path) == [
        [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]],
        [[5.0, 6.0, 0.0], [7.0, 8.0, 0.0]],
    ]


def test_centered_fiber_json_uses_explicit_stl_center_before_ui_placement(tmp_path):
    json_path = tmp_path / "project_default_fiber.json"
    json_path.write_text(
        """
        {
          "coordinate_system": "part_center_xy",
          "paths": [[[-2.0, -1.0], [2.0, 1.0]]]
        }
        """,
        encoding="utf-8",
    )
    template_paths = load_fiber_template_json(json_path)
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(
                0,
                "R",
                [np.asarray([[20.0, 30.0, 0.5], [30.0, 50.0, 0.5]])],
            )
        ]
    )

    aligned = align_fiber_template_paths_to_resin(job, template_paths, part_center_xy=(25.0, 40.0))

    assert aligned == [[[23.0, 39.0, 0.0], [27.0, 41.0, 0.0]]]
    assert job.meta["fiber_coordinate_alignment"] == {
        "source_coordinate_system": "part_center_xy",
        "reference": "oriented_stl_xy_bounds_center",
        "translation_x_mm": 25.0,
        "translation_y_mm": 40.0,
    }


def test_fiber_paths_do_not_change_resin_ui_origin_normalization():
    resin_path = np.asarray([[20.0, 30.0, 0.5], [30.0, 50.0, 0.5]])
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [resin_path.copy()]),
            MaterialPaths(0, "F", [np.asarray([[-100.0, -100.0, 0.6], [0.0, 0.0, 0.6]])]),
        ]
    )

    translation = normalize_job_xy_origin(
        job,
        target_xy=(10.0, 15.0),
        reference_material="R",
    )

    assert translation == pytest.approx((-10.0, -15.0))
    assert np.min(job.material_paths[0].paths[0][:, :2], axis=0) == pytest.approx((10.0, 15.0))
    assert job.material_paths[1].paths[0][0, :2] == pytest.approx((-110.0, -115.0))


def test_fiber_template_paths_preserve_input_vertices_before_export():
    mesh = Mesh(_cube_triangles(size=1.5))
    job = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=0.5, line_width=0.1, infill_pattern="none"),
    )
    template_paths = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]

    fiber_paths_by_layer = expand_fiber_template_for_resin_layers(job, template_paths)
    exported_path = np.asarray(fiber_paths_by_layer[1][0], dtype=np.float32)

    assert exported_path.shape[0] == len(template_paths[0])
    assert np.allclose(exported_path[:, :2], np.asarray(template_paths[0])[:, :2])
    assert np.allclose(exported_path[:, 2], 1.1)


def test_resin_line_infill_uses_default_run_overlap_inside_fixed_contour_seam():
    mesh = Mesh(_cube_triangles(size=20.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="aligned_rectilinear"),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    contour_paths = [
        path for path, role in zip(job.material_paths[1].paths, roles) if role != "infill"
    ]
    assert len(contour_paths) == 2
    assert len(infill_paths) == 1
    assert infill_paths[0].shape[0] > 8
    scan_ys = _horizontal_scan_ys_for_paths(infill_paths)
    expected_seam_level = 1.0 + 1.8 + 2.0 * 0.98
    assert scan_ys[0] == pytest.approx(expected_seam_level, abs=0.002)
    assert scan_ys[-1] == pytest.approx(20.0 - expected_seam_level, abs=0.002)
    assert np.ptp(np.diff(scan_ys)) <= 1e-4
    expected_run_pitch = 1.8
    adjustment = _solid_spacing_adjustment_limit(expected_run_pitch, 2.0)
    assert min(np.diff(scan_ys)) >= expected_run_pitch - adjustment - 0.002


def test_resin_line_infill_can_disable_overlap_for_legacy_spacing():
    mesh = Mesh(_cube_triangles(size=20.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="aligned_rectilinear", infill_overlap=0.0),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    assert len(infill_paths) == 1
    scan_ys = _horizontal_scan_ys_for_paths(infill_paths)
    assert np.allclose(scan_ys, [5.0, 7.0, 9.0, 11.0, 13.0, 15.0])
    assert np.allclose(np.diff(scan_ys), 2.0)


def test_resin_perimeters_use_overlap_spacing():
    contour = np.asarray(
        [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]],
        dtype=np.float32,
    )

    paths, roles = _build_resin_paths(
        [contour],
        SliceConfig(layer_height=1.0, line_width=2.0, infill_pattern="none"),
    )

    outer = _paths_with_role(paths, roles, "outer_contour")[0]
    inner = _paths_with_role(paths, roles, "inner_contour")[0]
    assert np.isclose(float(outer[:, 0].min()), 1.0, atol=0.05)
    assert np.isclose(float(inner[:, 0].min()), 2.8, atol=0.05)


def test_libslic3r_fill_surface_overlap_offset_uses_physical_line_width():
    offset = _libslic3r_fill_surface_overlap_offset(
        line_width=2.0,
        overlap_percent=10.0,
    )

    assert np.isclose(offset, -0.8)


def test_resin_infill_surface_uses_default_two_percent_contour_seam():
    geometry = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    config = SliceConfig(layer_height=1.0, line_width=2.0, infill_overlap=10.0)

    infill_surface = _resin_infill_surface_geometry(geometry, config)

    min_x, min_y, max_x, max_y = infill_surface.bounds
    expected_inset = 1.0 + 1.8 + 2.0 * 0.98
    assert np.isclose(min_x, expected_inset, atol=0.05)
    assert np.isclose(min_y, expected_inset, atol=0.05)
    assert np.isclose(max_x, 20.0 - expected_inset, atol=0.05)
    assert np.isclose(max_y, 20.0 - expected_inset, atol=0.05)


def test_measured_planning_width_sets_default_two_percent_contour_seam():
    geometry = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        planning_line_width=2.2,
        infill_overlap=10.0,
        infill_pattern="none",
    )

    perimeters, roles = _build_resin_paths(
        [
            np.asarray(
                [[0, 0], [30, 0], [30, 30], [0, 30], [0, 0]],
                dtype=np.float32,
            )
        ],
        config,
    )
    outer = _paths_with_role(perimeters, roles, "outer_contour")[0]
    inner = _paths_with_role(perimeters, roles, "inner_contour")[0]
    infill_surface = _resin_infill_surface_geometry(geometry, config)

    assert float(outer[:, 0].min()) == pytest.approx(1.0, abs=0.05)
    assert float(inner[:, 0].min()) == pytest.approx(2.8, abs=0.05)
    requested_pitch = 2.2 * 0.98
    actual_pitch = infill_surface.bounds[0] - float(inner[:, 0].min())
    assert actual_pitch >= requested_pitch
    assert actual_pitch - requested_pitch < 0.01


@pytest.mark.parametrize("contour_overlap", [0.0, 2.0, 12.5])
def test_contour_infill_overlap_is_configurable_independently_of_run_overlap(
    contour_overlap: float,
):
    geometry = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_overlap=25.0,
        contour_infill_overlap=contour_overlap,
        infill_pattern="none",
    )
    perimeters, roles = _build_resin_paths([_square_contour(30.0)], config)
    inner = _paths_with_role(perimeters, roles, "inner_contour")[0]
    actual_pitch = (
        _resin_infill_surface_geometry(geometry, config).bounds[0]
        - float(inner[:, 0].min())
    )
    expected_pitch = config.line_width * (1.0 - contour_overlap / 100.0)

    assert actual_pitch == pytest.approx(expected_pitch, abs=0.002)


def test_resin_infill_surface_respects_configured_perimeter_count():
    geometry = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])
    one_wall = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_overlap=10.0,
        perimeter_count=1,
    )
    three_walls = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_overlap=10.0,
        perimeter_count=3,
    )

    one_wall_min_x = _resin_infill_surface_geometry(geometry, one_wall).bounds[0]
    three_wall_min_x = _resin_infill_surface_geometry(geometry, three_walls).bounds[0]

    assert three_wall_min_x > one_wall_min_x


def test_disabling_perimeter_output_uses_a_safe_inner_fill_boundary():
    geometry = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])
    with_perimeters = _resin_infill_surface_geometry(
        geometry,
        SliceConfig(layer_height=1.0, line_width=2.0),
    )
    without_perimeters = _resin_infill_surface_geometry(
        geometry,
        SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            print_perimeters=False,
        ),
    )

    assert with_perimeters.bounds[0] == pytest.approx(4.76, abs=0.05)
    assert without_perimeters.bounds[0] == pytest.approx(2.8, abs=0.05)
    assert without_perimeters.bounds[2] == pytest.approx(27.2, abs=0.05)


def test_disabling_perimeter_output_keeps_infill_only_roles():
    mesh = Mesh(_cube_triangles(size=20.0))
    with_perimeters = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="aligned_rectilinear",
            infill_density=50.0,
            perimeter_count=2,
        ),
    )
    without_perimeters = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="aligned_rectilinear",
            infill_density=50.0,
            perimeter_count=2,
            print_perimeters=False,
        ),
    )

    roles = without_perimeters.meta["path_roles"]["R"]["1"]
    assert roles
    assert set(roles) == {"infill"}
    default_roles = with_perimeters.meta["path_roles"]["R"]["1"]
    assert len(roles) >= default_roles.count("infill")


def test_contour_free_fill_uses_safe_boundary_without_filling_holes():
    outer = np.asarray(
        [[0, 0], [60, 0], [60, 40], [0, 40], [0, 0]],
        dtype=np.float32,
    )
    hole_geometry = Point(30, 20).buffer(7.0, resolution=32)
    hole = np.asarray(hole_geometry.exterior.coords, dtype=np.float32)
    geometry = Polygon(outer[:-1], holes=[hole[:-1]])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="aligned_rectilinear",
        infill_density=100.0,
        print_perimeters=False,
    )

    paths, roles = _build_resin_paths([outer, hole], config)
    stroke = unary_union(
        [
            LineString(path[:, :2]).buffer(
                config.line_width * 0.5,
                cap_style=2,
                join_style=2,
            )
            for path in paths
        ]
    )

    assert paths
    assert set(roles) == {"infill"}
    # The replacement fill remains a continuous Zigzag chain rather than a
    # list of disconnected scan segments.
    assert max(path.shape[0] for path in paths) > 10
    # Rounded bead caps can exceed a polygon edge by a few hundredths of a
    # millimetre; they must not bridge the actual hole by a visible amount.
    assert geometry.buffer(0.1).covers(stroke)
    assert not stroke.intersects(hole_geometry.buffer(-0.1))
    assert stroke.intersection(geometry).area / geometry.area > 0.7


def test_resin_infill_density_changes_path_spacing():
    mesh = Mesh(_cube_triangles(size=20.0))

    dense = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="aligned_rectilinear", infill_density=100),
    )
    sparse = slice_mesh_to_job(
        mesh,
        SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="aligned_rectilinear", infill_density=50),
    )

    dense_roles = dense.meta["path_roles"]["R"]["1"]
    sparse_roles = sparse.meta["path_roles"]["R"]["1"]
    dense_infill = _paths_with_role(dense.material_paths[1].paths, dense_roles, "infill")
    sparse_infill = _paths_with_role(sparse.material_paths[1].paths, sparse_roles, "infill")
    roi = Polygon([(6, 6), (14, 6), (14, 14), (6, 14)])
    dense_length = unary_union([LineString(path[:, :2]) for path in dense_infill]).intersection(roi).length
    sparse_length = unary_union([LineString(path[:, :2]) for path in sparse_infill]).intersection(roi).length
    assert dense_infill
    assert sparse_infill
    assert dense_length > sparse_length * 1.7
    assert dense.meta["slicing"]["infill_density"] == 100
    assert dense.meta["slicing"]["infill_overlap"] == DEFAULT_RESIN_INFILL_OVERLAP_PERCENT


def test_part_bottom_and_top_layers_force_zigzag_full_density():
    mesh = Mesh(_cube_triangles(size=20.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="gyroid",
            infill_density=0,
        ),
    )

    bottom_roles = job.meta["path_roles"]["R"]["0"]
    middle_roles = job.meta["path_roles"]["R"]["1"]
    top_index = len(job.material_paths) - 1
    top_roles = job.meta["path_roles"]["R"][str(top_index)]
    bottom_infill = _paths_with_role(job.material_paths[0].paths, bottom_roles, "infill")
    middle_infill = _paths_with_role(job.material_paths[1].paths, middle_roles, "infill")
    top_infill = _paths_with_role(job.material_paths[top_index].paths, top_roles, "infill")

    assert bottom_infill
    assert not middle_infill
    assert top_infill
    assert _has_infill_direction(bottom_infill, 0.0)
    assert _has_infill_direction(top_infill, 45.0)
    assert job.meta["slicing"]["infill_density"] == 0
    cap_layers = job.meta["slicing"]["part_cap_layers"]
    assert cap_layers["bottom"] == 0
    assert cap_layers["top"] == top_index
    assert cap_layers["infill_pattern"] == "zigzag"
    assert cap_layers["infill_density"] == 100.0
    assert cap_layers["bottom_angle_degrees"] == 0.0
    assert cap_layers["top_angle_degrees"] == 45.0


def test_isotropic_infill_repeats_four_direction_zigzag_schedule():
    triangles = _cube_triangles(size=20.0)
    triangles[:, :, 2] *= 0.25
    mesh = Mesh(triangles)
    config = SliceConfig(
        layer_height=0.5,
        line_width=2.0,
        infill_pattern="isotropic",
        infill_density=60.0,
    )

    job = slice_mesh_to_job(mesh, config)

    expected_angles = [0.0, 45.0, 0.0, 135.0, 90.0, 45.0, 0.0, 135.0, 90.0, 45.0]
    assert [group.layer_index for group in job.material_paths] == list(range(10))
    for group, expected_angle in zip(job.material_paths, expected_angles):
        roles = job.meta["path_roles"]["R"][str(group.layer_index)]
        infill = _paths_with_role(group.paths, roles, "infill")
        assert infill
        assert _has_infill_direction(infill, expected_angle)

    schedule = job.meta["slicing"]["isotropic_schedule"]
    assert schedule["repeat_count"] == 2
    assert schedule["repeat_angles_degrees"] == [45.0, 0.0, -45.0, 90.0]
    assert schedule["layer_angles_degrees"] == [
        0.0,
        45.0,
        0.0,
        -45.0,
        90.0,
        45.0,
        0.0,
        -45.0,
        90.0,
        45.0,
    ]


def test_constant_section_isotropic_plans_each_effective_angle_once_and_copies_layers(
    monkeypatch,
):
    triangles = _cube_triangles(size=20.0)
    triangles[:, :, 2] *= 0.25
    mesh = Mesh(triangles)
    planned_angles: list[float | None] = []
    original_build_resin_paths = slicer_module._build_resin_paths

    def counting_build_resin_paths(*args, **kwargs):
        planned_angles.append(kwargs.get("forced_zigzag_angle"))
        return original_build_resin_paths(*args, **kwargs)

    monkeypatch.setattr(
        slicer_module,
        "_build_resin_paths",
        counting_build_resin_paths,
    )

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=0.5,
            line_width=2.0,
            infill_pattern="isotropic",
            infill_density=100.0,
        ),
    )

    assert len(planned_angles) == 4
    assert set(planned_angles) == {0.0, 45.0, -45.0, 90.0}
    assert len(job.material_paths) == 10

    first_zero_degree_layer = job.material_paths[0]
    repeated_zero_degree_layer = job.material_paths[2]
    assert len(first_zero_degree_layer.paths) == len(repeated_zero_degree_layer.paths)
    for first_path, repeated_path in zip(
        first_zero_degree_layer.paths,
        repeated_zero_degree_layer.paths,
    ):
        assert np.allclose(first_path[:, :2], repeated_path[:, :2])
        assert not np.shares_memory(first_path, repeated_path)

    repeated_snapshot = repeated_zero_degree_layer.paths[0].copy()
    first_zero_degree_layer.paths[0][0, 0] += 123.0
    assert np.array_equal(repeated_zero_degree_layer.paths[0], repeated_snapshot)


def test_two_plane_frustum_does_not_reuse_first_layer_geometry():
    triangles = _cube_triangles(size=10.0)
    vertices = triangles.reshape(-1, 3)
    top_vertices = np.isclose(vertices[:, 2], 10.0)
    vertices[top_vertices, :2] = (
        vertices[top_vertices, :2] - np.asarray([5.0, 5.0], dtype=np.float32)
    ) * 0.5 + np.asarray([5.0, 5.0], dtype=np.float32)
    mesh = Mesh(triangles)

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            infill_pattern="none",
        ),
    )

    layer_widths = []
    for group in job.material_paths:
        coordinates = np.vstack(group.paths)
        layer_widths.append(
            float(coordinates[:, 0].max() - coordinates[:, 0].min())
        )
    assert layer_widths[0] > layer_widths[len(layer_widths) // 2] > layer_widths[-1]


def test_preview_payload_uses_slim_role_aware_layer_schema_and_complete_bounds():
    resin_outer = np.asarray(
        [[0, 0, 0.5], [10, 0, 0.5], [10, 10, 0.5], [0, 10, 0.5], [0, 0, 0.5]],
        dtype=np.float32,
    )
    resin_inner = np.asarray(
        [[3, 3, 0.5], [7, 3, 0.5], [7, 7, 0.5], [3, 7, 0.5], [3, 3, 0.5]],
        dtype=np.float32,
    )
    resin_infill = np.asarray(
        [[1, 5, 0.5], [9, 5, 0.5]],
        dtype=np.float32,
    )
    fiber = np.asarray(
        [[-2, 2, 0.6], [12, 2, 0.6]],
        dtype=np.float32,
    )
    travel = np.asarray(
        [[0, 1, 0.5], [10, 1, 0.5]],
        dtype=np.float32,
    )
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [resin_outer, resin_inner, resin_infill]),
            MaterialPaths(0, "F", [fiber]),
        ],
        travel_paths=[TravelPaths(0, [travel])],
        meta={
            "path_roles": {
                "R": {"0": ["outer_contour", "inner_contour", "infill"]}
            },
            "motion_order": {
                "0": [
                    {"kind": "deposit", "index": 0},
                    {"kind": "travel", "index": 0},
                    {"kind": "deposit", "index": 1},
                    {"kind": "deposit", "index": 2},
                ]
            },
        },
    )

    preview = _preview_payload(
        Mesh(_cube_triangles(size=10.0)),
        SliceConfig(line_width=2.0, planning_line_width=2.2),
        job,
    )

    assert set(preview) == {
        "bounds",
        "geometry_mode",
        "line_widths",
        "layers",
        "origin",
        "part_origin",
        "preview_source",
        "tool_orientation",
    }
    assert preview["part_origin"] == [0.0, 0.0]
    assert preview["preview_source"] == "pre_core_source_npz"
    assert preview["geometry_mode"] == "planar_2d"
    assert preview["tool_orientation"] == {
        "available": False,
        "fallback": "calibrated_flat_downward",
    }
    assert preview["line_widths"] == {
        "resin": 2.2,
        "resin_nominal": 2.0,
        "fiber": DEFAULT_FIBER_LINE_WIDTH_MM,
    }
    assert len(preview["layers"]) == 1
    layer = preview["layers"][0]
    assert set(layer) == {
        "index", "resin_paths", "fiber_paths", "travel_paths", "motion_paths"
    }
    assert layer["index"] == 0
    assert [entry["role"] for entry in layer["resin_paths"]] == [
        "outer_contour",
        "inner_contour",
        "infill",
    ]
    assert layer["resin_paths"][2]["points"] == resin_infill.tolist()
    assert layer["fiber_paths"] == [fiber.tolist()]
    assert layer["travel_paths"] == [travel.tolist()]
    assert [entry["kind"] for entry in layer["motion_paths"]] == [
        "deposit", "travel", "deposit", "deposit"
    ]
    assert layer["motion_paths"][1]["points"] == travel.tolist()
    assert preview["bounds"] == {
        "min_x": -2.0,
        "max_x": 12.0,
        "min_y": 0.0,
        "max_y": 10.0,
        "min_z": 0.5,
        "max_z": pytest.approx(0.6),
    }


def test_preview_keeps_prusa_extrusion_values_aligned_with_resin_paths():
    resin_path = np.asarray(
        [[0, 0, 0.5], [4, 0, 0.5], [4, 3, 0.5]],
        dtype=np.float32,
    )
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(
                0,
                "R",
                [resin_path],
                extrusion=[np.asarray([10.0, 11.0, 12.5], dtype=np.float64)],
            )
        ]
    )

    preview = _preview_payload(
        Mesh(_cube_triangles(size=10.0)),
        SliceConfig(line_width=2.0),
        job,
    )

    entry = preview["layers"][0]["resin_paths"][0]
    assert entry["points"] == resin_path.tolist()
    assert entry["extrusion"] == [10.0, 11.0, 12.5]


def test_preview_marks_mapped_xyzabc_paths_as_a_surface_and_preserves_orientation():
    mapped_path = np.asarray(
        [
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
            [4.0, 0.0, 1.0, 10.0, -5.0, 2.0],
            [4.0, 3.0, 1.4, 12.0, -7.0, 3.0],
        ],
        dtype=np.float64,
    )
    job = ExternalSourceJob(material_paths=[MaterialPaths(0, "R", [mapped_path])])

    preview = _preview_payload(
        Mesh(_cube_triangles(size=10.0)),
        SliceConfig(line_width=2.0),
        job,
    )

    assert preview["geometry_mode"] == "surface_3d"
    assert preview["tool_orientation"]["available"] is True
    assert preview["layers"][0]["resin_paths"][0]["points"] == mapped_path.tolist()


def test_preview_keeps_a_long_honeycomb_macro_partition_as_one_path():
    frame = np.asarray(
        [[0.0, 0.0, 0.5], [10.0, 0.0, 0.5], [10.0, 8.0, 0.5], [0.0, 0.0, 0.5]],
        dtype=np.float64,
    )
    x = np.linspace(0.0, 10.0, 7_201)
    macro = np.column_stack((x, np.sin(x), np.full_like(x, 0.5)))
    macro_e = np.concatenate(([0.0], np.cumsum(np.where(np.arange(7_200) % 7 == 0, 0.0, 1.0))))
    job = ExternalSourceJob(
        material_paths=[MaterialPaths(0, "R", [frame, macro], extrusion=[np.arange(4.0), macro_e])],
        meta={
            "path_roles": {"R": {"0": ["outer_contour", "honeycomb_wall"]}},
            "motion_order": {"0": [{"kind": "deposit", "index": 0}, {"kind": "deposit", "index": 1}]},
        },
    )

    preview = _preview_payload(Mesh(_cube_triangles(size=10.0)), SliceConfig(line_width=2.0), job)
    layer = preview["layers"][0]

    assert len(layer["resin_paths"]) == 2
    assert len(layer["motion_paths"]) == 2
    assert len(layer["resin_paths"][1]["points"]) == 7_201
    assert layer["resin_paths"][1]["extrusion"] == macro_e.tolist()


def test_preview_import_adapter_reads_mapped_external_npz(tmp_path):
    mapped_path = np.asarray(
        [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0], [3.0, 1.0, 1.2, 8.0, -4.0, 2.0]],
        dtype=np.float64,
    )
    source_path = tmp_path / "curved.npz"
    write_external_source_npz(
        ExternalSourceJob(material_paths=[MaterialPaths(0, "R", [mapped_path])]),
        source_path,
    )

    preview = _preview_payload_from_source_npz(source_path.read_bytes(), source_path.name)

    assert preview["geometry_mode"] == "surface_3d"
    assert preview["tool_orientation"]["available"] is True
    assert preview["layers"][0]["resin_paths"][0]["points"] == mapped_path.tolist()


def test_isotropic_infill_explicit_z_bounds_keep_four_direction_schedule():
    triangles = _cube_triangles(size=20.0)
    triangles[:, :, 2] *= 0.25
    job = slice_mesh_to_job(
        Mesh(triangles),
        SliceConfig(
            layer_height=0.5,
            line_width=2.0,
            infill_pattern="isotropic",
            infill_density=60.0,
            z_min=0.0,
            z_max=5.0,
        ),
    )

    assert [group.layer_index for group in job.material_paths] == list(range(10))
    assert np.allclose(
        [group.paths[0][0, 2] for group in job.material_paths],
        np.arange(0.5, 5.5, 0.5),
    )
    assert job.meta["slicing"]["isotropic_schedule"]["repeat_count"] == 2


def test_isotropic_infill_with_raft_has_complete_fixed_layer_sequence():
    triangles = _cube_triangles(size=20.0)
    triangles[:, :, 2] *= 0.25
    mesh = Mesh(triangles)
    config = SliceConfig(
        layer_height=0.5,
        line_width=2.0,
        infill_pattern="isotropic",
        infill_density=60.0,
    )
    job = slice_mesh_to_job(mesh, config)

    add_raft_to_job(
        job,
        mesh,
        config,
        [
            RaftLayerConfig(outward_offset=2.0, infill_density=60.0),
            RaftLayerConfig(outward_offset=1.0, infill_density=60.0),
        ],
        top_gap=0.0,
    )

    expected_angles = [90.0, 135.0, 0.0, 45.0, 0.0, 135.0, 90.0, 45.0, 0.0, 135.0, 90.0, 45.0]
    assert [group.layer_index for group in job.material_paths] == list(range(12))
    for group, expected_angle in zip(job.material_paths, expected_angles):
        roles = job.meta["path_roles"]["R"][str(group.layer_index)]
        infill = _paths_with_role(group.paths, roles, "infill")
        assert infill
        assert _has_infill_direction(infill, expected_angle)


def test_isotropic_infill_rejects_incomplete_height_cycle():
    triangles = _cube_triangles(size=20.0)
    triangles[:, :, 2] *= 0.2
    mesh = Mesh(triangles)

    try:
        slice_mesh_to_job(
            mesh,
            SliceConfig(layer_height=0.5, infill_pattern="isotropic"),
        )
    except ValueError as exc:
        assert "2N+1 mm" in str(exc)
        assert "拒绝切片" in str(exc)
    else:
        raise AssertionError("expected incomplete isotropic height cycle to fail")


def test_isotropic_infill_rejects_non_default_layer_height():
    triangles = _cube_triangles(size=20.0)
    triangles[:, :, 2] *= 0.25
    mesh = Mesh(triangles)

    try:
        slice_mesh_to_job(
            mesh,
            SliceConfig(layer_height=0.4, infill_pattern="isotropic"),
        )
    except ValueError as exc:
        assert "0.5 mm" in str(exc)
        assert "拒绝切片" in str(exc)
    else:
        raise AssertionError("expected isotropic layer height validation to fail")


def test_part_caps_do_not_reclassify_raft_layers():
    mesh = Mesh(_cube_triangles(size=20.0))
    config = SliceConfig(
        layer_height=5.0,
        line_width=2.0,
        infill_pattern="gyroid",
        infill_density=0,
    )
    job = slice_mesh_to_job(mesh, config)

    add_raft_to_job(
        job,
        mesh,
        config,
        [
            RaftLayerConfig(outward_offset=2.0, layer_height=0.5, infill_density=10),
            RaftLayerConfig(outward_offset=1.0, layer_height=0.5, infill_density=50),
        ],
        top_gap=0.2,
    )

    raft_roles = job.meta["path_roles"]["R"]["0"]
    part_bottom_roles = job.meta["path_roles"]["R"]["2"]
    raft_infill = _paths_with_role(job.material_paths[0].paths, raft_roles, "infill")
    part_bottom_infill = _paths_with_role(
        job.material_paths[2].paths,
        part_bottom_roles,
        "infill",
    )

    assert raft_infill
    assert part_bottom_infill
    assert _has_infill_direction(raft_infill, 90.0)
    assert _has_infill_direction(part_bottom_infill, 0.0)
    assert job.meta["raft"]["layers"][0]["infill_density"] == 100.0
    assert job.meta["raft"]["top_gap"] == 0.0


def test_raft_ignores_user_patterns_and_uses_fixed_zigzag_directions():
    mesh = Mesh(_cube_triangles(size=20.0))
    config = SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="gyroid")
    job = slice_mesh_to_job(mesh, config)

    add_raft_to_job(
        job,
        mesh,
        config,
        [
            RaftLayerConfig(
                outward_offset=2.0,
                layer_height=0.5,
                infill_density=100,
                infill_pattern="zigzag",
            ),
            RaftLayerConfig(
                outward_offset=1.0,
                layer_height=0.5,
                infill_density=70,
                infill_pattern="zigzag",
            ),
        ],
        top_gap=0.0,
    )

    first_roles = job.meta["path_roles"]["R"]["0"]
    second_roles = job.meta["path_roles"]["R"]["1"]
    first_infill = _paths_with_role(job.material_paths[0].paths, first_roles, "infill")
    second_infill = _paths_with_role(job.material_paths[1].paths, second_roles, "infill")

    assert first_infill
    assert second_infill
    assert _has_infill_direction(first_infill, 90.0)
    assert _dominant_infill_angle(second_infill) == -45
    assert job.meta["raft"]["top_gap"] == 0.0
    assert job.meta["raft"]["layers"] == [
        {
            "outward_offset": 2.0,
            "layer_height": 0.5,
            "infill_density": 100.0,
            "infill_pattern": "zigzag",
            "angle_degrees": 90.0,
        },
        {
            "outward_offset": 1.0,
            "layer_height": 0.5,
            "infill_density": 100.0,
            "infill_pattern": "zigzag",
            "angle_degrees": -45.0,
        },
    ]


def test_ui_raft_params_only_accept_offsets():
    layers = _raft_layers_from_params({"raft_offsets": ["2,1"]})

    assert [layer.outward_offset for layer in layers] == [2.0, 1.0]
    assert [layer.infill_pattern for layer in layers] == [None, None]
    assert [layer.infill_density for layer in layers] == [100.0, 100.0]


def test_ui_can_disable_raft_generation():
    assert _raft_layers_from_params(
        {"print_raft": ["false"], "raft_offsets": ["2,1"]}
    ) == []


def test_concentric_infill_keeps_all_rings_as_independent_closed_paths():
    contour = np.asarray(
        [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]],
        dtype=np.float32,
    )
    config = SliceConfig(
        layer_height=5.0,
        line_width=2.0,
        infill_pattern="concentric",
        smoothing_radius_factor=0.0,
    )
    surface = _resin_infill_surface_geometry(Polygon(contour[:-1]), config)
    raw_rings = slicer_module._fast_concentric_infill_geometry(
        surface,
        config.line_width,
        config.tolerance,
    )

    paths, roles = _build_resin_paths([contour], config)

    infill = _paths_with_role(paths, roles, "infill")
    raw_linework = unary_union([LineString(path) for path in raw_rings])
    assert len(raw_rings) >= 2
    assert len(infill) == len(raw_rings)
    assert all(np.allclose(path[0], path[-1]) for path in infill)
    planned_linework = unary_union([LineString(path) for path in infill])
    assert raw_linework.difference(planned_linework.buffer(1e-4)).length <= 1e-3


def test_concentric_keeps_printable_residual_ring_centered():
    contour = np.asarray(
        [[0, 0], [21, 0], [21, 21], [0, 21], [0, 0]],
        dtype=np.float32,
    )

    paths, roles = _build_resin_paths(
        [contour],
        SliceConfig(layer_height=1.0, line_width=2.0, infill_pattern="concentric"),
    )
    infill = _paths_with_role(paths, roles, "infill")
    last = infill[-1]
    center_x = (float(last[:, 0].min()) + float(last[:, 0].max())) * 0.5
    center_y = (float(last[:, 1].min()) + float(last[:, 1].max())) * 0.5

    assert np.isclose(center_x, 10.5, atol=0.05)
    assert np.isclose(center_y, 10.5, atol=0.05)


def test_concentric_supplements_a_narrow_core_without_connecting_offset_rings():
    contour = np.asarray(
        [[0, 0], [21, 0], [21, 21], [0, 21], [0, 0]],
        dtype=np.float32,
    )
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="concentric",
    )

    paths, roles = _build_resin_paths(
        [contour],
        config,
    )
    infill = _paths_with_role(paths, roles, "infill")

    assert len(infill) >= 1
    assert any(np.allclose(path[0], path[-1]) for path in infill)
    assert all(LineString(path).is_simple for path in infill)
    assert all(
        LineString(path).length + config.tolerance
        >= slicer_module.CONCENTRIC_MINIMUM_PATH_LENGTH_MM
        for path in infill
    )


def test_concentric_keeps_fixed_spacing_before_residual_ring():
    offsets = _uniform_concentric_offsets(9.5, line_width=2.0, path_spacing=1.8)

    assert offsets[0] == 0.0
    assert np.allclose(np.diff(offsets[:-1]), [1.8, 1.8, 1.8, 1.8, 1.8])
    assert offsets[-1] == 9.5


def test_concentric_filters_paths_closer_than_line_width():
    outer = np.asarray([[0, 0], [20, 0]], dtype=np.float32)
    too_close = np.asarray([[0, 1.7], [20, 1.7]], dtype=np.float32)
    far_enough = np.asarray([[0, 1.8], [20, 1.8]], dtype=np.float32)

    filtered = _filter_concentric_paths_by_spacing([outer, too_close, far_enough], 1.8, 1e-5)

    assert len(filtered) == 2
    assert filtered[0] is outer
    assert filtered[1] is far_enough


def test_strict_concentric_filter_drops_under_spaced_residual_ring():
    geometry = Polygon(
        [(-5.91, -5.91), (5.91, -5.91), (5.91, 5.91), (-5.91, 5.91)]
    )
    requested_pitch = 2.2 * 0.9
    planned_pitch = requested_pitch + 0.008

    rings = _concentric_infill_geometry(
        geometry,
        line_width=2.2,
        path_spacing=planned_pitch,
        tolerance=0.0005,
        minimum_spacing=requested_pitch,
    )
    linework = [LineString(ring) for ring in rings]

    assert len(linework) >= 2
    assert min(
        first.distance(second)
        for index, first in enumerate(linework)
        for second in linework[index + 1 :]
    ) >= requested_pitch - 1e-6


def test_strict_concentric_filter_drops_a_ring_folded_through_narrow_neck():
    folded_ring = np.asarray(
        [[0.0, 0.0], [20.0, 0.0], [20.0, 1.5], [0.0, 1.5], [0.0, 0.0]],
        dtype=np.float32,
    )

    filtered = _filter_concentric_paths_by_spacing(
        [folded_ring],
        path_spacing=1.988,
        tolerance=0.0005,
        minimum_spacing=1.98,
    )

    assert filtered == []


def test_fast_concentric_ignores_density_and_run_overlap_on_a_fixed_surface():
    surface = Polygon(
        [(0.0, 0.0), (60.0, 0.0), (60.0, 40.0), (0.0, 40.0)]
    )
    outputs: list[list[np.ndarray]] = []

    for density, overlap in ((20.0, 0.0), (50.0, 10.0), (100.0, 35.0)):
        config = SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            planning_line_width=2.2,
            infill_pattern="concentric",
            infill_density=density,
            infill_overlap=overlap,
            tolerance=0.0005,
        )
        outputs.append(
            slicer_module._infill_paths_for_geometry(
                surface,
                config,
                layer_index=1,
                infill_density=density,
            )
        )

    assert outputs[0]
    assert [path.shape for path in outputs[0]] == [path.shape for path in outputs[1]]
    assert [path.shape for path in outputs[0]] == [path.shape for path in outputs[2]]
    for baseline, candidate in zip(outputs[0], outputs[1]):
        assert np.allclose(baseline, candidate)
    for baseline, candidate in zip(outputs[0], outputs[2]):
        assert np.allclose(baseline, candidate)

    residual = surface.difference(
        slicer_module._round_bead_coverage(outputs[0], 1.1)
    )
    assert slicer_module._maximum_inscribed_diameter(residual, 0.0005) <= 0.5


def test_fast_concentric_fills_keyhole_surface_without_crossing_hole_or_boundary():
    surface = unary_union(
        [
            Polygon([(0.0, 0.0), (55.0, 0.0), (55.0, 28.0), (0.0, 28.0)]),
            Point(55.0, 14.0).buffer(22.0, quad_segs=64),
        ]
    ).difference(Point(55.0, 14.0).buffer(7.0, quad_segs=64))

    paths = slicer_module._fast_concentric_infill_geometry(
        surface,
        line_width=2.3,
        tolerance=0.0005,
    )

    assert paths
    assert all(surface.buffer(0.0015).covers(LineString(path)) for path in paths)
    assert all(
        LineString(path).length + 0.0005
        >= slicer_module.CONCENTRIC_MINIMUM_PATH_LENGTH_MM
        for path in paths
    )


def test_concentric_concave_offsets_keep_pitch_as_independent_rings():
    geometry = Polygon(
        [
            (0, 0),
            (50, 0),
            (50, 10),
            (20, 10),
            (20, 40),
            (50, 40),
            (50, 50),
            (0, 50),
        ]
    )

    rings = _concentric_infill_geometry(
        geometry,
        line_width=2.0,
        path_spacing=1.8,
        tolerance=1e-5,
    )
    paths, roles = _build_resin_paths(
        [np.asarray(geometry.exterior.coords, dtype=np.float32)],
        SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            infill_pattern="concentric",
            smoothing_radius_factor=0.0,
        ),
    )
    infill = _paths_with_role(paths, roles, "infill")

    assert np.allclose([float(path[:, 0].min()) for path in rings], np.arange(0.0, 10.8, 1.8))
    assert len(infill) > 1
    assert all(LineString(path[:, :2]).is_simple for path in infill)


def test_concentric_centers_residual_ring_per_local_region():
    contour = np.asarray(
        [[0, 0], [41, 0], [41, 13], [0, 13], [0, 0]],
        dtype=np.float32,
    )

    paths, roles = _build_resin_paths(
        [contour],
        SliceConfig(layer_height=1.0, line_width=2.0, infill_pattern="concentric"),
    )
    infill = _paths_with_role(paths, roles, "infill")
    last = infill[-1]
    center_y = (float(last[:, 1].min()) + float(last[:, 1].max())) * 0.5

    assert np.isclose(center_y, 6.5, atol=0.05)


def test_resin_infill_respects_inner_holes():
    outer = np.asarray(
        [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]],
        dtype=np.float32,
    )
    hole = np.asarray(
        [[8, 8], [12, 8], [12, 12], [8, 12], [8, 8]],
        dtype=np.float32,
    )

    paths, roles = _build_resin_paths(
        [outer, hole],
        SliceConfig(layer_height=1.0, line_width=0.5, infill_pattern="aligned_rectilinear"),
    )

    assert roles.count("outer_contour") == 2
    assert roles.count("inner_contour") == 2
    hole_polygon = Polygon(hole[:-1])
    for path, role in zip(paths, roles):
        if role == "infill":
            assert not LineString(path).crosses(hole_polygon)
            assert not LineString(path).within(hole_polygon)


def test_resin_infill_smoothing_rounds_sharp_corners():
    path = np.asarray([[0, 0], [10, 0], [10, 10]], dtype=np.float32)

    smoothed = _smooth_path_corners(path, max_radius=2.0, angle_threshold_degrees=150.0, tolerance=1e-5)

    assert smoothed.shape[0] > path.shape[0]
    assert np.allclose(smoothed[0], path[0])
    assert np.allclose(smoothed[-1], path[-1])
    assert not any(np.allclose(point, [10, 0]) for point in smoothed[1:-1])


def test_zigzag_infill_does_not_self_cross_in_concave_region():
    contour = np.asarray(
        [[0, 0], [20, 0], [20, 8], [12, 8], [12, 14], [20, 14], [20, 20], [0, 20], [0, 0]],
        dtype=np.float32,
    )

    paths, roles = _build_resin_paths(
        [contour],
        SliceConfig(layer_height=1.0, line_width=0.5, infill_pattern="aligned_rectilinear"),
    )

    for path, role in zip(paths, roles):
        if role == "infill":
            assert not _path_has_non_adjacent_crossing(path)


def test_zigzag_post_optimization_stays_in_bead_aware_concave_corridor():
    contour = np.asarray(
        [[0, 0], [20, 0], [20, 8], [12, 8], [12, 14], [20, 14], [20, 20], [0, 20], [0, 0]],
        dtype=np.float32,
    )
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        zigzag_path_optimization=True,
    )
    safe_corridor = _resin_infill_surface_geometry(Polygon(contour[:-1]), config)

    paths, roles = _build_resin_paths([contour], config, layer_index=1)

    for path, role in zip(paths, roles):
        if role == "infill":
            assert safe_corridor.buffer(1e-5).covers(LineString(path[:, :2]))


def test_zigzag_infill_connects_annulus_segments_without_crossing_hole():
    outer = _circle_path((0.0, 0.0), 20.0, 128)
    hole = _circle_path((0.0, 0.0), 10.0, 96)

    paths, roles = _build_resin_paths(
        [outer, hole],
        SliceConfig(layer_height=1.0, line_width=1.0, infill_pattern="aligned_rectilinear"),
    )
    infill = _paths_with_role(paths, roles, "infill")

    assert infill
    assert any(path.shape[0] > 2 for path in infill)
    for path in infill:
        assert not _path_has_non_adjacent_crossing(path)


def test_perimeter_roles_mark_outer_and_inner_wall_pairs():
    outer = np.asarray(
        [[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]],
        dtype=np.float32,
    )
    hole = np.asarray(
        [[8, 8], [12, 8], [12, 12], [8, 12], [8, 8]],
        dtype=np.float32,
    )

    _, roles = _build_resin_paths(
        [outer, hole],
        SliceConfig(layer_height=1.0, line_width=0.5, infill_pattern="none"),
    )

    assert roles == ["outer_contour", "outer_contour", "inner_contour", "inner_contour"]


def test_rectilinear_infill_flips_angle_by_layer():
    mesh = Mesh(_cube_triangles(size=20.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="rectilinear",
        ),
    )

    first_roles = job.meta["path_roles"]["R"]["1"]
    second_roles = job.meta["path_roles"]["R"]["2"]
    first_layer_paths = _paths_with_role(job.material_paths[1].paths, first_roles, "infill")
    second_layer_paths = _paths_with_role(job.material_paths[2].paths, second_roles, "infill")
    assert _diagonal_segment_sign(first_layer_paths) < 0
    assert _diagonal_segment_sign(second_layer_paths) > 0


def test_triangular_infill_generates_single_layer_lattice_without_edge_overlaps():
    mesh = Mesh(_cube_triangles(size=30.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=50,
        ),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    directions, overlap_length, longest_segment = _infill_direction_overlap_stats(infill_paths)
    assert infill_paths
    assert len(infill_paths) <= 6
    assert all(path.shape[0] >= 2 for path in infill_paths)
    assert any(path.shape[0] > 2 for path in infill_paths)
    assert directions == {0, 60, 120}
    assert overlap_length < 1e-5
    assert longest_segment > 6.0


def test_legacy_triangle_path_optimization_reduces_open_travel():
    mesh = Mesh(_cube_triangles(size=30.0))

    def travel_for(config: SliceConfig) -> tuple[float, list[np.ndarray]]:
        job = slice_mesh_to_job(mesh, config)
        roles = job.meta["path_roles"]["R"]["0"]
        paths = [
            path
            for path, role in zip(job.material_paths[0].paths, roles)
            if role == "infill"
        ]
        travel = sum(
            float(np.linalg.norm(paths[index][0, :2] - paths[index - 1][-1, :2]))
            for index in range(1, len(paths))
        )
        return travel, paths

    disabled_travel, disabled_paths = travel_for(
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=70.0,
            triangle_path_optimization=False,
        )
    )
    enabled_travel, enabled_paths = travel_for(
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=70.0,
            triangle_path_optimization=True,
        )
    )

    assert disabled_paths
    assert len(enabled_paths) <= len(disabled_paths)
    assert enabled_travel <= disabled_travel


def test_legacy_zigzag_path_optimization_keeps_part_cap_paths_continuous():
    mesh = Mesh(_cube_triangles(size=30.0))

    def job_for(optimized: bool):
        return slice_mesh_to_job(
            mesh,
            SliceConfig(
                layer_height=5.0,
                line_width=2.0,
                infill_pattern="zigzag",
                infill_density=70.0,
                zigzag_path_optimization=optimized,
            ),
        )

    def infill_counts(optimized: bool) -> list[int]:
        job = job_for(optimized)
        return [
            sum(role == "infill" for role in job.meta["path_roles"]["R"][str(group.layer_index)])
            for group in job.material_paths
        ]

    def first_layer_travel(optimized: bool) -> float:
        job = job_for(optimized)
        group = job.material_paths[0]
        roles = job.meta["path_roles"]["R"][str(group.layer_index)]
        paths = [path for path, role in zip(group.paths, roles) if role == "infill"]
        return sum(
            float(np.linalg.norm(paths[index][0, :2] - paths[index - 1][-1, :2]))
            for index in range(1, len(paths))
        )

    disabled = infill_counts(False)
    enabled = infill_counts(True)

    assert enabled[0] <= disabled[0]
    assert enabled[-1] <= disabled[-1]
    assert all(current <= original for current, original in zip(enabled, disabled))
    assert first_layer_travel(True) <= first_layer_travel(False)

def test_triangle_path_optimizer_reorders_and_reverses_open_paths():
    paths = [
        np.asarray([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[10.0, 0.0, 0.5], [11.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[2.0, 0.0, 0.5], [3.0, 0.0, 0.5]], dtype=np.float32),
    ]
    optimized = optimize_triangle_infill_travel(paths)

    def travel(paths: list[np.ndarray]) -> float:
        return sum(
            float(np.linalg.norm(paths[index][0, :2] - paths[index - 1][-1, :2]))
            for index in range(1, len(paths))
        )

    assert travel(optimized) < travel(paths)
    assert sum(len(path) for path in optimized) == sum(len(path) for path in paths)


def test_triangle_path_optimizer_merges_only_sequentially_connected_paths():
    paths = [
        np.asarray([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[1.0, 0.0, 0.5], [2.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[4.0, 0.0, 0.5], [5.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[5.0, 0.0, 0.5], [6.0, 0.0, 0.5]], dtype=np.float32),
    ]

    merged = merge_adjacent_connected_paths(paths)

    assert len(merged) == 2
    assert np.allclose(merged[0][:, :2], [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert np.allclose(merged[1][:, :2], [[4.0, 0.0], [5.0, 0.0], [6.0, 0.0]])


def test_triangle_path_optimizer_merges_small_endpoint_gaps_within_tolerance():
    paths = [
        np.asarray([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[1.08, 0.0, 0.5], [2.0, 0.0, 0.5]], dtype=np.float32),
        np.asarray([[2.08, 0.0, 0.5], [3.0, 0.0, 0.5]], dtype=np.float32),
    ]

    merged = merge_adjacent_connected_paths(paths, tolerance=0.1)

    assert len(merged) == 1
    assert np.allclose(
        merged[0][:, :2],
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.08, 0.0],
            [2.0, 0.0],
            [2.08, 0.0],
            [3.0, 0.0],
        ],
    )


def test_legacy_triangle_path_optimization_preserves_planned_linework():
    contour = _square_contour(40.0)

    def infill_linework(optimized: bool):
        paths, roles = _build_resin_paths(
            [contour],
            SliceConfig(
                layer_height=1.0,
                line_width=2.0,
                infill_pattern="triangles",
                infill_density=70.0,
                triangle_path_optimization=optimized,
                smoothing_radius_factor=0.0,
            ),
            layer_index=1,
        )
        return unary_union(
            [
                LineString(path[:, :2])
                for path, role in zip(paths, roles)
                if role == "infill"
            ]
        )

    original = infill_linework(False)
    optimized = infill_linework(True)

    assert original.difference(optimized.buffer(1e-5)).length <= 1e-4
    assert optimized.difference(original.buffer(1e-5)).length <= 1e-4


def test_zero_smoothing_radius_keeps_zigzag_turns_sharp():
    paths, roles = _build_resin_paths(
        [_square_contour(20.0)],
        SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            infill_pattern="aligned_rectilinear",
            infill_density=50.0,
            smoothing_radius_factor=0.0,
        ),
        layer_index=1,
    )
    infill = _paths_with_role(paths, roles, "infill")

    assert infill
    deltas = np.vstack([np.diff(path[:, :2], axis=0) for path in infill])
    assert all(abs(float(delta[0])) <= 1e-6 or abs(float(delta[1])) <= 1e-6 for delta in deltas)
    assert any(
        abs(float(np.dot(first, second))) <= 1e-6
        for path in infill
        for first, second in zip(np.diff(path[:, :2], axis=0), np.diff(path[:, :2], axis=0)[1:])
    )


def test_triangular_infill_supports_zero_density_without_infill_paths():
    mesh = Mesh(_cube_triangles(size=30.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=0,
        ),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    assert not _paths_with_role(job.material_paths[1].paths, roles, "infill")


def test_triangular_infill_keeps_lattice_shape_at_low_density():
    mesh = Mesh(_cube_triangles(size=30.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=10,
        ),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    directions, overlap_length, longest_segment = _infill_direction_overlap_stats(infill_paths)
    assert infill_paths
    assert directions == {0, 60, 120}
    assert overlap_length < 1e-5
    assert longest_segment > 10.0


def test_triangular_infill_has_no_edge_overlaps_at_full_density():
    mesh = Mesh(_cube_triangles(size=30.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=100,
        ),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    directions, overlap_length, _ = _infill_direction_overlap_stats(infill_paths)
    assert infill_paths
    assert directions == {0, 60, 120}
    assert overlap_length < 1e-5


def test_triangular_infill_filters_sub_line_width_boundary_features():
    mesh = Mesh(_cube_triangles(size=30.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="triangles",
            infill_density=50,
            triangle_path_optimization=False,
        ),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    lengths = [
        float(np.linalg.norm(end[:2] - start[:2]))
        for path in infill_paths
        for start, end in zip(path, path[1:])
        if np.linalg.norm(end[:2] - start[:2]) > 1e-5
    ]
    assert lengths
    assert min(lengths) >= 2.0


def test_gyroid_infill_generates_continuous_curves_at_high_density():
    mesh = Mesh(_cube_triangles(size=30.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="gyroid",
            infill_density=85,
        ),
    )

    roles = job.meta["path_roles"]["R"]["1"]
    infill_paths = _paths_with_role(job.material_paths[1].paths, roles, "infill")
    overlap_length = _infill_path_overlap_length(infill_paths)
    assert infill_paths
    assert len(infill_paths) <= 35
    assert max(len(path) for path in infill_paths) >= 20
    assert overlap_length < 1e-5


def test_gyroid_infill_supports_zero_and_full_density():
    mesh = Mesh(_cube_triangles(size=30.0))

    empty_job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="gyroid",
            infill_density=0,
        ),
    )
    full_job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=2.0,
            infill_pattern="gyroid",
            infill_density=100,
        ),
    )

    empty_roles = empty_job.meta["path_roles"]["R"]["1"]
    full_roles = full_job.meta["path_roles"]["R"]["1"]
    assert not _paths_with_role(empty_job.material_paths[1].paths, empty_roles, "infill")
    assert _paths_with_role(full_job.material_paths[1].paths, full_roles, "infill")


def test_measured_width_overlap_conflict_returns_coverage_candidate_instead_of_rejecting():
    config = SliceConfig(
        line_width=2.0,
        planning_line_width=2.3,
        infill_pattern="zigzag_vertical",
        infill_density=100.0,
        infill_overlap=0.0,
        tolerance=0.0005,
    )
    conflicting = [
        np.asarray([[0.0, 0.0], [20.0, 0.0]], dtype=np.float32),
        np.asarray([[0.0, 1.5], [20.0, 1.5]], dtype=np.float32),
    ]

    returned = slicer_module._require_measured_width_infill(
        conflicting,
        Polygon(),
        config,
    )

    assert returned
    assert all(LineString(path).is_simple for path in returned)


@pytest.mark.parametrize(
    ("pattern", "max_path_count"),
    [
        ("rectilinear", 1),
        ("aligned_rectilinear", 1),
        ("line", 1),
        ("grid", 2),
        ("triangles", 8),
        ("gyroid", 30),
        ("zigzag", 1),
    ],
)
def test_prusa_infill_patterns_bound_interruptions_without_retracing(
    pattern: str,
    max_path_count: int,
):
    contour = _square_contour(40.0)

    paths, roles = _build_resin_paths(
        [contour],
        SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            infill_pattern=pattern,
            infill_density=100.0,
        ),
        layer_index=1,
    )
    infill = _paths_with_role(paths, roles, "infill")

    assert infill
    assert len(infill) <= max_path_count
    assert all(path.shape[0] >= 2 for path in infill)


@pytest.mark.parametrize("angle", [0.0, 45.0, -45.0, 90.0])
def test_measured_width_caps_solid_infill_overlap_in_every_direction(angle: float):
    outer = np.asarray(
        [[0, 0], [60, 0], [60, 40], [0, 40], [0, 0]],
        dtype=np.float32,
    )
    hole = np.asarray(
        [[25, 15], [35, 15], [35, 25], [25, 25], [25, 15]],
        dtype=np.float32,
    )
    planning_width = 2.2
    overlap_percent = 10.0
    requested_pitch = planning_width * (1.0 - overlap_percent / 100.0)
    contour_pitch = planning_width * (
        1.0 - DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT / 100.0
    )
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        planning_line_width=planning_width,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=overlap_percent,
    )

    paths, roles = _build_resin_paths(
        [outer, hole],
        config,
        layer_index=1,
        forced_zigzag_angle=angle,
    )
    infill = _paths_with_role(paths, roles, "infill")
    inner_walls = _paths_with_role(paths, roles, "inner_contour")
    scan_gaps = _hatch_scan_level_gaps(infill, angle, planning_width)
    infill_linework = unary_union([LineString(path[:, :2]) for path in infill])
    wall_linework = unary_union([LineString(path[:, :2]) for path in inner_walls])

    assert scan_gaps
    assert min(scan_gaps) >= requested_pitch - 0.002
    assert max(
        0.0,
        (planning_width - min(scan_gaps)) / planning_width,
    ) <= overlap_percent / 100.0 + 0.001
    assert infill_linework.distance(wall_linework) >= contour_pitch - 0.002
    # Strict measured-width planning may drop an unsafe boundary connector,
    # but it must keep the remaining safe hatches in long continuous trails.
    assert len(infill) <= 4
    assert slicer_module._solid_fill_spacing_postcondition(
        infill,
        wall_linework,
        minimum_spacing=requested_pitch,
        minimum_wall_spacing=contour_pitch,
        tolerance=config.tolerance,
        bead_width=planning_width,
    )


@pytest.mark.parametrize("angle", [0.0, -45.0, 90.0])
def test_measured_width_caps_raft_parallel_overlap(angle: float):
    geometry = Polygon([(0, 0), (60, 0), (60, 40), (0, 40)])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        planning_line_width=2.2,
        infill_overlap=10.0,
    )

    paths = _raft_zigzag_infill_paths(
        geometry,
        config,
        infill_density=100.0,
        angle_degrees=angle,
    )
    scan_gaps = _hatch_scan_level_gaps(paths, angle, 2.2)

    assert scan_gaps
    assert min(scan_gaps) >= 2.2 * 0.9 - 0.002


def test_zero_overlap_raft_succeeds_with_fixed_contour_seam():
    footprint = unary_union(
        [
            Polygon([(-45, -14), (3.0294, -14), (3.0294, 14), (-45, 14)]),
            Point(20, 0).buffer(22, quad_segs=32),
        ]
    ).difference(Point(20, 0).buffer(7, quad_segs=16))
    config = SliceConfig(
        layer_height=0.5,
        line_width=2.0,
        planning_line_width=2.2,
        infill_pattern="zigzag_plus45",
        infill_density=100.0,
        infill_overlap=0.0,
        tolerance=0.0005,
        smoothing_angle=120.0,
        smoothing_radius_factor=0.35,
        perimeter_count=2,
    )
    reserved_voids = _raft_reserved_void_geometry(footprint, config.tolerance)
    paths, roles = slicer_module._raft_paths_for_layer(
        footprint,
        reserved_voids,
        config,
        RaftLayerConfig(outward_offset=10.0, infill_density=100.0),
        layer_index=1,
    )
    infill = _paths_with_role(paths, roles, "infill")
    raft_geometry = _raft_geometry_for_layer(
        footprint,
        reserved_voids,
        10.0,
        config.tolerance,
    )

    assert infill
    assert len(infill) <= 18
    assert min(slicer_module._open_path_length(path) for path in infill) >= 4.5
    assert all(LineString(path).is_simple for path in infill)
    deposited = _round_bead_union(paths, config.planning_line_width)
    assert _maximum_uncovered_void_diameter(
        raft_geometry,
        deposited,
        edge_inset=config.planning_line_width * 0.15,
    ) <= config.planning_line_width
    assert _infill_extra_dose_ratio(
        infill,
        raft_geometry,
        config.planning_line_width,
    ) <= 0.002


def test_strict_solid_boundary_chaining_starts_from_far_scan_side():
    paths = [
        np.asarray([[1.0, 1.0], [9.0, 1.0]], dtype=np.float32),
        np.asarray([[1.0, 3.0], [9.0, 3.0]], dtype=np.float32),
    ]
    geometry = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (0.0, 4.0)])

    connected = slicer_module._connect_boundary_infill_paths(
        paths,
        geometry,
        spacing=2.0,
        minimum_clearance=0.0,
        tolerance=0.0005,
        adjacent_scanlines_only=True,
        maximum_scan_spacing=2.0,
        solid_bead_width=2.2,
        wall_seam_clearance=1.98,
        solid_smoothing_angle_degrees=120.0,
        solid_smoothing_corner_cut=0.4,
        maximum_connector_overlap_spacing=1.98,
    )

    assert len(connected) == 1
    assert connected[0][0, 1] == pytest.approx(3.0)
    assert connected[0][-1, 1] == pytest.approx(1.0)


def test_finished_solid_fill_reconnects_parallel_trails_with_trimmed_tangent_return():
    planning_width = 2.2
    requested_pitch = planning_width * 0.9
    config = SliceConfig(
        line_width=2.0,
        planning_line_width=planning_width,
        infill_overlap=10.0,
        tolerance=0.0005,
        smoothing_angle=150.0,
    )
    first = np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    second = np.asarray([[10.0, 2.0], [0.0, 2.0]], dtype=np.float32)
    safe_geometry = Polygon([(-2, -2), (12, -2), (12, 4), (-2, 4)])

    reconnected = slicer_module._reconnect_finished_solid_fill_paths(
        [],
        [first, second],
        Polygon(),
        config,
        direct_allowed=safe_geometry,
    )

    assert len(reconnected) == 1
    assert LineString(reconnected[0]).is_simple
    assert not slicer_module._effective_path_corner_candidates(
        reconnected[0],
        minimum_span=0.01,
        angle_threshold_degrees=config.smoothing_angle,
        tolerance=config.tolerance,
    )
    assert slicer_module._solid_fill_spacing_postcondition(
        reconnected,
        Polygon(),
        minimum_spacing=requested_pitch,
        tolerance=config.tolerance,
        bead_width=planning_width,
    )


def test_finished_solid_fill_reconnects_distant_perpendicular_trails():
    config = SliceConfig(
        line_width=2.0,
        planning_line_width=2.2,
        infill_overlap=10.0,
        tolerance=0.0005,
        smoothing_angle=120.0,
    )
    first = np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    second = np.asarray([[14.0, 4.0], [14.0, 14.0]], dtype=np.float32)
    safe_geometry = Polygon([(-5, -5), (25, -5), (25, 25), (-5, 25)])

    reconnected = slicer_module._reconnect_finished_solid_fill_paths(
        [],
        [first, second],
        Polygon(),
        config,
        direct_allowed=safe_geometry,
    )

    assert len(reconnected) == 1
    assert LineString(reconnected[0]).is_simple
    assert not slicer_module._effective_path_corner_candidates(
        reconnected[0],
        minimum_span=0.01,
        angle_threshold_degrees=config.smoothing_angle,
        tolerance=config.tolerance,
    )


def test_measured_width_reconnect_runs_on_all_dense_prusa_layers(monkeypatch):
    calls: list[int] = []

    def record_reconnect(*args, **kwargs):
        calls.append(len(args[1]))
        return args[1]

    monkeypatch.setattr(
        slicer_module,
        "_reconnect_finished_solid_fill_paths",
        record_reconnect,
    )
    footprint = Polygon([(0, 0), (40, 0), (40, 30), (0, 30)])
    config = SliceConfig(
        line_width=2.0,
        planning_line_width=2.2,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
        tolerance=0.0005,
    )

    for layer_index in (0, 1):
        slicer_module._raft_paths_for_layer(
            footprint,
            Polygon(),
            config,
            slicer_module.RaftLayerConfig(0.0),
            layer_index=layer_index,
        )
    contour = np.asarray(
        [[0, 0], [40, 0], [40, 30], [0, 30], [0, 0]],
        dtype=np.float32,
    )
    _build_resin_paths([contour], config, layer_index=0)

    assert len(calls) == 3
    assert all(path_count >= 1 for path_count in calls)


@pytest.mark.parametrize("density", [20.0, 50.0, 99.0])
def test_measured_width_validates_sparse_raft_endcaps(density: float):
    footprint = Polygon([(0, 0), (60, 0), (60, 40), (0, 40)])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        planning_line_width=2.2,
        infill_density=density,
        infill_overlap=10.0,
        tolerance=0.0005,
    )

    paths, roles = slicer_module._raft_paths_for_layer(
        footprint,
        Polygon(),
        config,
        slicer_module.RaftLayerConfig(0.0, infill_density=density),
        layer_index=1,
    )

    assert paths
    assert "infill" in roles


def test_final_spacing_postcondition_rejects_long_parallel_return_below_pitch():
    def return_path(gap: float) -> np.ndarray:
        radius = gap * 0.5
        center = np.asarray([20.0, radius], dtype=np.float64)
        angles = np.linspace(-math.pi * 0.5, math.pi * 0.5, 19)
        turn = np.column_stack(
            (center[0] + np.cos(angles) * radius, center[1] + np.sin(angles) * radius)
        )
        return np.vstack(([[0.0, 0.0]], turn, [[0.0, gap]])).astype(np.float32)

    assert not slicer_module._solid_fill_spacing_postcondition(
        [return_path(1.90)],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
    )
    assert slicer_module._solid_fill_spacing_postcondition(
        [return_path(1.99)],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
    )


def test_final_spacing_postcondition_rejects_slightly_skewed_long_return():
    radius = 0.95
    center = np.asarray([5.0, radius], dtype=np.float64)
    angles = np.linspace(-math.pi * 0.5, math.pi * 0.5, 37)
    turn = np.column_stack(
        (center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles))
    )
    path = np.vstack(
        (
            [[0.0, 0.0]],
            turn,
            [[0.0, 2.0746038]],
        )
    ).astype(np.float32)

    assert not slicer_module._solid_fill_spacing_postcondition(
        [path],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )


def test_final_spacing_postcondition_rejects_shallow_long_return_corridor():
    radius = 0.5
    turn_angle = math.radians(160.0)
    center = np.asarray([5.0, radius], dtype=np.float64)
    arc_angles = np.linspace(-math.pi * 0.5, -math.pi * 0.5 + turn_angle, 65)
    arc = np.column_stack(
        (
            center[0] + radius * np.cos(arc_angles),
            center[1] + radius * np.sin(arc_angles),
        )
    )
    return_direction = np.asarray(
        [math.cos(turn_angle), math.sin(turn_angle)], dtype=np.float64
    )
    path = np.vstack(
        (
            [[0.0, 0.0]],
            arc,
            arc[-1] + return_direction * 5.0,
        )
    ).astype(np.float32)

    assert not slicer_module._solid_fill_spacing_postcondition(
        [path],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )


@pytest.mark.parametrize("gap", [0.1, 0.2, 0.5, 1.5])
@pytest.mark.parametrize("split_at_turn", [False, True])
def test_final_spacing_postcondition_rejects_short_deep_return_arms(
    gap: float,
    split_at_turn: bool,
):
    radius = gap * 0.5
    turn_angle = math.radians(169.9)
    center = np.asarray([5.0, radius], dtype=np.float64)
    arc_angles = np.linspace(
        -math.pi * 0.5,
        -math.pi * 0.5 + turn_angle,
        101,
    )
    arc = np.column_stack(
        (
            center[0] + radius * np.cos(arc_angles),
            center[1] + radius * np.sin(arc_angles),
        )
    )
    return_direction = np.asarray(
        [math.cos(turn_angle), math.sin(turn_angle)],
        dtype=np.float64,
    )
    path = np.vstack(
        (
            [[0.0, 0.0]],
            arc,
            arc[-1] + return_direction * 1.9,
        )
    ).astype(np.float32)
    paths = [path]
    if split_at_turn:
        split_index = 1 + arc.shape[0] // 2
        paths = [path[: split_index + 1], path[split_index:]]

    assert not slicer_module._solid_fill_spacing_postcondition(
        paths,
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )


@pytest.mark.parametrize(
    ("radius", "turn_degrees", "return_length", "expected"),
    [
        (0.7, 90.0, 5.0, True),
        (0.7, 135.0, 5.0, True),
        (0.994, 180.0, 5.0, True),
        (0.5, 160.0, 5.0, False),
        (0.95, 180.0, 1.87, False),
        (0.25, 169.9, 1.9, False),
        (0.05, 135.0, 1.9, False),
        (0.05, 145.0, 1.9, False),
        (0.05, 149.0, 1.9, False),
        (0.05, 149.9, 1.9, False),
        (0.05, 150.0, 1.9, False),
    ],
)
def test_final_spacing_postcondition_is_sampling_and_partition_invariant(
    radius: float,
    turn_degrees: float,
    return_length: float,
    expected: bool,
):
    turn_angle = math.radians(turn_degrees)
    center = np.asarray([5.0, radius], dtype=np.float64)
    return_direction = np.asarray(
        [math.cos(turn_angle), math.sin(turn_angle)],
        dtype=np.float64,
    )

    for sample_count in (3, 5, 9, 19, 101):
        arc_angles = np.linspace(
            -math.pi * 0.5,
            -math.pi * 0.5 + turn_angle,
            sample_count,
        )
        arc = np.column_stack(
            (
                center[0] + radius * np.cos(arc_angles),
                center[1] + radius * np.sin(arc_angles),
            )
        )
        path = np.vstack(
            (
                [[0.0, 0.0]],
                arc,
                arc[-1] + return_direction * return_length,
            )
        ).astype(np.float32)
        midpoint = path.shape[0] // 2
        partition_variants = (
            [path],
            [path[: midpoint + 1], path[midpoint:]],
            [path[index : index + 2] for index in range(path.shape[0] - 1)],
        )

        for partitioned_paths in partition_variants:
            assert (
                slicer_module._solid_fill_spacing_postcondition(
                    partitioned_paths,
                    Polygon(),
                    minimum_spacing=1.98,
                    tolerance=0.0005,
                    bead_width=2.2,
                )
                is expected
            ), (
                f"radius={radius}, turn={turn_degrees}, samples={sample_count}, "
                f"parts={len(partitioned_paths)}"
            )


def test_measured_width_retracts_independent_facing_endcaps_to_safe_pitch():
    paths = [
        np.asarray([[-8.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.asarray([[1.618, 0.0], [9.0, 0.0]], dtype=np.float32),
    ]

    repaired = slicer_module._trim_close_collinear_solid_fill_endcaps(
        paths,
        target_spacing=1.988,
        tolerance=0.0005,
    )

    endcap_gap = float(np.linalg.norm(repaired[1][0] - repaired[0][-1]))
    assert endcap_gap >= 1.988
    assert repaired[0][0].tolist() == paths[0][0].tolist()
    assert repaired[1][-1].tolist() == paths[1][-1].tolist()
    assert slicer_module._solid_fill_spacing_postcondition(
        repaired,
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
    )


def test_measured_width_does_not_retract_exact_corner_split_components():
    paths = [
        np.asarray([[-8.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.asarray([[0.0, 0.0], [0.0, 8.0]], dtype=np.float32),
    ]

    repaired = slicer_module._trim_close_collinear_solid_fill_endcaps(
        paths,
        target_spacing=1.988,
        tolerance=0.0005,
    )

    assert all(np.array_equal(before, after) for before, after in zip(paths, repaired))


def test_measured_width_postcondition_still_runs_when_smoothing_is_disabled():
    paths = [
        np.asarray([[-8.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.asarray([[1.618, 0.0], [9.0, 0.0]], dtype=np.float32),
    ]
    config = SliceConfig(
        line_width=2.0,
        planning_line_width=2.2,
        infill_overlap=10.0,
        smoothing_radius_factor=0.0,
        tolerance=0.0005,
    )

    finished = _finish_solid_fill_paths(
        Polygon(),
        Polygon(),
        [],
        paths,
        Polygon(),
        config,
    )

    assert float(np.linalg.norm(finished[1][0] - finished[0][-1])) >= 1.988


def test_final_spacing_postcondition_rejects_infill_too_close_to_wall():
    wall = LineString([(0.0, 0.0), (20.0, 0.0)])
    too_close = np.asarray([[0.0, 1.97], [20.0, 1.97]], dtype=np.float32)
    safe = np.asarray([[0.0, 1.99], [20.0, 1.99]], dtype=np.float32)

    assert not slicer_module._solid_fill_spacing_postcondition(
        [too_close], wall, minimum_spacing=1.98, tolerance=0.0005
    )
    assert slicer_module._solid_fill_spacing_postcondition(
        [safe], wall, minimum_spacing=1.98, tolerance=0.0005
    )


def test_final_spacing_postcondition_rejects_nonlocal_geometry_regressions():
    empty_wall = Polygon()
    segmented_lower = np.column_stack(
        (np.arange(0.0, 10.5, 0.5), np.zeros(21))
    ).astype(np.float32)
    segmented_upper = segmented_lower + np.asarray([0.0, 1.9], dtype=np.float32)
    cases = [
        [
            np.asarray(
                [[0.0, 0.0], [2.0, 2.0], [0.0, 2.0], [2.0, 0.0]],
                dtype=np.float32,
            )
        ],
        [segmented_lower, segmented_upper],
        [
            np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32),
            np.asarray([[5.0, 0.5], [5.0, 10.0]], dtype=np.float32),
        ],
        [
            np.asarray(
                [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [10.0, 10.0],
                    [5.0, 10.0],
                    [5.0, 0.5],
                ],
                dtype=np.float32,
            )
        ],
        [
            np.asarray([[0.0, 0.0], [5.0, 0.0]], dtype=np.float32),
            np.asarray([[0.0, 0.0], [5.0, 0.0]], dtype=np.float32),
        ],
        [
            np.asarray([[0.0, 0.0], [5.0, 0.0]], dtype=np.float32),
            np.asarray([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32),
        ],
        [
            np.asarray(
                [
                    [0.9, 0.0],
                    [1.8, 0.0],
                    [1.8, 0.9],
                    [0.0, 0.9],
                    [0.0, 0.0],
                    [0.9, 0.0],
                ],
                dtype=np.float32,
            )
        ],
        [
            np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32),
            np.asarray([[0.0, 0.4], [0.0, 10.0]], dtype=np.float32),
            np.asarray([[10.0, 0.0], [0.0, 10.0]], dtype=np.float32),
        ],
        [
            np.asarray(
                [
                    [0.0, 0.0],
                    [3.2, 0.0],
                    [3.2, 2.4],
                    [1.0, 2.4],
                    [1.0, 0.5],
                ],
                dtype=np.float32,
            )
        ],
    ]

    for paths in cases:
        assert not slicer_module._solid_fill_spacing_postcondition(
            paths,
            empty_wall,
            minimum_spacing=1.98,
            tolerance=0.0005,
        )


def test_final_spacing_postcondition_rejects_short_segment_curve_gaps():
    angles = np.linspace(0.0, math.pi, 91)
    outer_arc = np.column_stack((10.0 * np.cos(angles), 10.0 * np.sin(angles)))
    inner_arc = np.column_stack((8.1 * np.cos(angles), 8.1 * np.sin(angles)))

    spiral_angles = np.linspace(0.0, math.pi * 4.0, 721)
    spiral_radii = 10.0 - 0.15 * spiral_angles
    spiral = np.column_stack(
        (
            spiral_radii * np.cos(spiral_angles),
            spiral_radii * np.sin(spiral_angles),
        )
    )
    almost_loops = []
    for turn_degrees in (200.0, 300.0):
        almost_loop_angles = np.linspace(
            0.0, math.radians(turn_degrees), 151
        )
        almost_loops.append(
            np.column_stack(
                (
                    0.75 * np.cos(almost_loop_angles),
                    0.75 * np.sin(almost_loop_angles),
                )
            ).astype(np.float32)
        )

    for paths in (
        [outer_arc.astype(np.float32), inner_arc.astype(np.float32)],
        [spiral.astype(np.float32)],
        *([almost_loop] for almost_loop in almost_loops),
    ):
        assert not slicer_module._solid_fill_spacing_postcondition(
            paths,
            Polygon(),
            minimum_spacing=1.98,
            tolerance=0.0005,
            bead_width=2.2,
        )


@pytest.mark.parametrize(
    ("radius", "turn_degrees"),
    [(0.5, 200.0), (0.3, 300.0), (0.4, 270.0), (0.3, 350.0)],
)
def test_final_spacing_postcondition_rejects_short_tight_almost_loops(
    radius: float,
    turn_degrees: float,
):
    angles = np.linspace(0.0, math.radians(turn_degrees), 181)
    path = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles))
    ).astype(np.float32)

    assert not slicer_module._solid_fill_spacing_postcondition(
        [path],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )


def test_final_spacing_postcondition_allows_point_only_split_continuation():
    horizontal = np.asarray([[0.0, 0.0], [5.0, 0.0]], dtype=np.float32)
    vertical = np.asarray([[5.0, 0.0], [5.0, 5.0]], dtype=np.float32)

    assert slicer_module._solid_fill_spacing_postcondition(
        [horizontal, vertical],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
    )


def test_final_spacing_postcondition_allows_compact_turn_across_exact_split():
    incoming = np.asarray(
        [[0.0, 10.0], [0.0, 0.01], [0.01, 0.0]],
        dtype=np.float32,
    )
    outgoing = np.asarray(
        [
            [0.01, 0.0],
            [0.2, 0.02],
            [0.35, 0.08],
            [0.5, 0.17],
            [0.65, 0.28],
            [0.8, 0.4],
            [1.0, 0.5],
            [5.0, 0.5],
        ],
        dtype=np.float32,
    )

    assert slicer_module._solid_fill_spacing_postcondition(
        [incoming, outgoing],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )


def test_final_spacing_postcondition_rejects_sub_pitch_closed_ring():
    tiny_ring = np.asarray(
        Point(0.0, 0.0).buffer(0.5, quad_segs=64).exterior.coords,
        dtype=np.float32,
    )
    safe_ring = np.asarray(
        Point(0.0, 0.0).buffer(2.0, quad_segs=64).exterior.coords,
        dtype=np.float32,
    )

    assert not slicer_module._solid_fill_spacing_postcondition(
        [tiny_ring],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )
    assert slicer_module._solid_fill_spacing_postcondition(
        [safe_ring],
        Polygon(),
        minimum_spacing=1.98,
        tolerance=0.0005,
        bead_width=2.2,
    )


def test_measured_width_concentric_filters_a_subthreshold_center_deposit():
    contour = np.asarray(
        Point(0.0, 0.0).buffer(5.0, quad_segs=64).exterior.coords,
        dtype=np.float32,
    )
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        planning_line_width=2.2,
        infill_pattern="concentric",
        infill_density=100.0,
        infill_overlap=10.0,
        tolerance=0.0005,
    )

    paths, roles = _build_resin_paths([contour], config)
    infill = _paths_with_role(paths, roles, "infill")

    assert infill == []

    safe_contour = np.asarray(
        Point(0.0, 0.0).buffer(6.2, quad_segs=64).exterior.coords,
        dtype=np.float32,
    )
    safe_paths, safe_roles = _build_resin_paths([safe_contour], config)
    safe_infill = _paths_with_role(safe_paths, safe_roles, "infill")
    assert safe_infill
    assert all(
        LineString(path).length + config.tolerance
        >= slicer_module.CONCENTRIC_MINIMUM_PATH_LENGTH_MM
        for path in safe_infill
    )


@pytest.mark.parametrize(
    (
        "angle",
        "minimum_coverage",
        "maximum_void_diameter",
        "maximum_path_count",
    ),
    [
        (0.0, 0.997, 0.50, 2),
        (45.0, 0.9965, 0.90, 4),
        (-45.0, 0.9965, 0.90, 4),
        (90.0, 0.997, 0.50, 2),
    ],
)
def test_prusa_full_density_round_beads_cover_wall_transition_without_piling(
    angle: float,
    minimum_coverage: float,
    maximum_void_diameter: float,
    maximum_path_count: int,
):
    outer = np.asarray(
        [[0, 0], [60, 0], [60, 40], [0, 40], [0, 0]],
        dtype=np.float32,
    )
    hole = np.asarray(
        [[25, 15], [35, 15], [35, 25], [25, 25], [25, 15]],
        dtype=np.float32,
    )
    solid = Polygon(outer[:-1], holes=[hole[:-1]])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
    )

    paths, roles = _build_resin_paths(
        [outer, hole],
        config,
        layer_index=1,
        forced_zigzag_angle=angle,
    )
    infill = _paths_with_role(paths, roles, "infill")
    last_walls = _paths_with_role(paths, roles, "inner_contour")
    full_width_stroke = _round_bead_union(paths, config.line_width)
    infill_linework = unary_union([LineString(path[:, :2]) for path in infill])
    repeated_length = sum(LineString(path[:, :2]).length for path in infill) - infill_linework.length
    expected_pitch = config.line_width * (1.0 - config.infill_overlap / 100.0)
    contour_pitch = config.line_width * (
        1.0 - DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT / 100.0
    )
    pitch_adjustment = _solid_spacing_adjustment_limit(
        expected_pitch,
        config.line_width,
    )
    wall_clearance = infill_linework.distance(
        unary_union([LineString(path[:, :2]) for path in last_walls])
    )
    physical_centerline_region = solid.buffer(
        -(config.line_width * 0.5 - config.tolerance * 2.0),
        join_style="round",
    )
    coverage = solid.intersection(full_width_stroke).area / solid.area
    scan_gaps = _hatch_scan_level_gaps(infill, angle, config.line_width)

    assert coverage >= minimum_coverage
    assert _maximum_uncovered_void_diameter(
        solid,
        full_width_stroke,
        edge_inset=0.3,
    ) <= maximum_void_diameter
    assert _infill_extra_dose_ratio(infill, solid, config.line_width) <= 0.012
    assert _segment_bead_overlap_ratio(infill, config.line_width) <= 0.23
    assert scan_gaps
    assert min(scan_gaps) >= expected_pitch - pitch_adjustment - 0.02
    assert max(scan_gaps) <= expected_pitch + pitch_adjustment + 0.02
    assert abs(repeated_length) <= 1e-4
    assert wall_clearance == pytest.approx(contour_pitch, abs=0.02)
    assert len(infill) <= maximum_path_count
    assert all(LineString(path[:, :2]).is_simple for path in infill)
    assert all(
        physical_centerline_region.covers(LineString(path[:, :2]))
        for path in infill
    )


def _scalar_effective_path_corner_candidates(
    path: np.ndarray,
    minimum_span: float,
    angle_threshold_degrees: float,
    tolerance: float,
) -> list[tuple[float, int, int, int]]:
    """Reference implementation retained to guard vectorized equivalence."""

    points = np.asarray(path[:, :2], dtype=np.float64)
    candidates: list[tuple[float, int, int, int]] = []
    for index in range(1, points.shape[0] - 1):
        previous_index = index - 1
        while (
            previous_index >= 0
            and float(np.linalg.norm(points[index] - points[previous_index]))
            < minimum_span
        ):
            previous_index -= 1
        next_index = index + 1
        while (
            next_index < points.shape[0]
            and float(np.linalg.norm(points[next_index] - points[index]))
            < minimum_span
        ):
            next_index += 1
        if previous_index < 0 or next_index >= points.shape[0]:
            continue
        incoming = points[previous_index] - points[index]
        outgoing = points[next_index] - points[index]
        incoming_length = float(np.linalg.norm(incoming))
        outgoing_length = float(np.linalg.norm(outgoing))
        if min(incoming_length, outgoing_length) <= tolerance:
            continue
        cosine = float(
            np.clip(
                np.dot(incoming, outgoing)
                / (incoming_length * outgoing_length),
                -1.0,
                1.0,
            )
        )
        angle = math.degrees(math.acos(cosine))
        if angle < angle_threshold_degrees - 1e-6:
            candidates.append((angle, index, previous_index, next_index))
    candidates.sort(key=lambda item: item[0])
    return candidates


@pytest.mark.parametrize(
    ("path", "minimum_span", "angle_threshold_degrees", "tolerance"),
    [
        pytest.param(
            np.asarray(
                [
                    [0.0, 0.0],
                    [10.0, 0.0],
                    [10.002, 0.0],
                    [10.004, 0.0],
                    [10.006, 0.0],
                    [10.006, 10.0],
                    [20.0, 10.0],
                ],
                dtype=np.float32,
            ),
            0.01,
            150.0,
            5e-4,
            id="micro-segment-chain",
        ),
        pytest.param(
            np.asarray(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 1.0],
                    [1.0, 1.0],
                ],
                dtype=np.float64,
            ),
            0.01,
            120.0,
            1e-6,
            id="duplicate-degenerate-points",
        ),
        pytest.param(
            np.empty((0, 2), dtype=np.float32),
            0.01,
            150.0,
            5e-4,
            id="empty-path",
        ),
        pytest.param(
            np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            0.01,
            150.0,
            5e-4,
            id="two-point-path",
        ),
    ],
)
def test_effective_corner_candidates_vectorized_matches_scalar_edge_cases(
    path: np.ndarray,
    minimum_span: float,
    angle_threshold_degrees: float,
    tolerance: float,
):
    assert slicer_module._effective_path_corner_candidates(
        path,
        minimum_span,
        angle_threshold_degrees,
        tolerance,
    ) == _scalar_effective_path_corner_candidates(
        path,
        minimum_span,
        angle_threshold_degrees,
        tolerance,
    )


def test_effective_corner_candidates_preserve_exact_minimum_span_boundary():
    delta = np.asarray([0.90535587, 0.44637457], dtype=np.float64)
    path = np.asarray(
        [
            [0.0, 0.0],
            delta,
            delta + np.asarray([0.25, 1.0]),
            delta + np.asarray([1.25, 1.2]),
        ],
        dtype=np.float64,
    )
    exact_span = float(np.linalg.norm(delta))

    for minimum_span in (
        np.nextafter(exact_span, -math.inf),
        exact_span,
        np.nextafter(exact_span, math.inf),
    ):
        assert slicer_module._effective_path_corner_candidates(
            path,
            minimum_span,
            150.0,
            1e-9,
        ) == _scalar_effective_path_corner_candidates(
            path,
            minimum_span,
            150.0,
            1e-9,
        )


def test_effective_corner_candidates_vectorized_matches_scalar_randomized():
    rng = np.random.default_rng(492910)
    for case_index in range(250):
        point_count = int(rng.integers(0, 96))
        steps = rng.normal(size=(point_count, 2))
        steps[rng.random(point_count) < 0.18] *= 1e-4
        steps[rng.random(point_count) < 0.08] = 0.0
        path = np.cumsum(steps, axis=0)
        path = path.astype(np.float32 if case_index % 2 else np.float64)
        minimum_span = float(10 ** rng.uniform(-4.0, 0.3))
        if point_count > 1 and case_index % 5 == 0:
            boundary_index = int(rng.integers(1, point_count))
            minimum_span = float(
                np.linalg.norm(path[boundary_index] - path[boundary_index - 1])
            )
        angle_threshold_degrees = float(rng.uniform(1.0, 179.0))
        tolerance = float(10 ** rng.uniform(-8.0, -3.0))

        expected = _scalar_effective_path_corner_candidates(
            path,
            minimum_span,
            angle_threshold_degrees,
            tolerance,
        )
        actual = slicer_module._effective_path_corner_candidates(
            path,
            minimum_span,
            angle_threshold_degrees,
            tolerance,
        )
        assert actual == expected, f"vectorized mismatch in random case {case_index}"


def test_solid_fill_finisher_preserves_a_sharp_continuous_path():
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
        smoothing_angle=150.0,
        smoothing_radius_factor=0.35,
    )
    allowed = Polygon([(-5, -5), (20, -5), (20, 20), (-5, 20)])
    micro_segment_then_hard_turn = np.asarray(
        [[0, 0], [10, 0], [10.005, 0], [10.005, 10]],
        dtype=np.float32,
    )
    assert float(
        np.linalg.norm(
            micro_segment_then_hard_turn[2] - micro_segment_then_hard_turn[1]
        )
    ) < 0.01
    assert _minimum_nondegenerate_vertex_angle(
        micro_segment_then_hard_turn,
        minimum_segment_length=0.01,
    ) < config.smoothing_angle

    finished = _finish_solid_fill_paths(
        allowed,
        allowed,
        [],
        [micro_segment_then_hard_turn],
        LineString(),
        config,
        centerline_regions=(0.1, allowed, allowed, 1.7, LineString()),
    )

    assert len(finished) == 1
    assert LineString(finished[0]).is_simple
    assert np.array_equal(finished[0], micro_segment_then_hard_turn)


def test_solid_fill_finisher_does_not_split_a_simple_path_at_sharp_turns():
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
        smoothing_angle=150.0,
        smoothing_radius_factor=0.35,
    )
    allowed = Polygon([(-100, -100), (100, -100), (100, 100), (-100, 100)])
    simple_close_turns = np.asarray(
        [
            [1.0110112, -1.6085931],
            [0.9906273, 0.0302924],
            [1.0160627, -1.0956739],
            [1.7129788, -1.0671705],
            [2.0806093, -0.4887412],
            [1.6354822, -1.0645614],
        ],
        dtype=np.float32,
    )
    assert LineString(simple_close_turns).is_simple

    finished = _finish_solid_fill_paths(
        allowed,
        allowed,
        [],
        [simple_close_turns],
        LineString(),
        config,
        centerline_regions=(0.1, allowed, allowed, 1.7, LineString()),
    )

    assert finished
    assert len(finished) == 1
    assert all(LineString(path).is_simple for path in finished)
    assert np.array_equal(finished[0], simple_close_turns)


def test_solid_fill_finisher_rolls_back_non_simple_rounding_candidate(monkeypatch):
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
        smoothing_angle=150.0,
        smoothing_radius_factor=0.35,
    )
    allowed = Polygon([(-10, -10), (10, -10), (10, 10), (-10, 10)])
    baseline = np.asarray([[0, 0], [6, 0]], dtype=np.float32)
    crossing_candidate = np.asarray(
        [[0, 0], [4, 4], [0, 4], [4, 0], [6, 0]],
        dtype=np.float32,
    )
    assert LineString(baseline).is_simple
    assert not LineString(crossing_candidate).is_simple

    with pytest.raises(ValueError, match="simple baseline"):
        slicer_module._split_path_at_unresolved_effective_corners(
            crossing_candidate,
            config.line_width * 0.005,
            config.smoothing_angle,
            config.tolerance,
        )

    monkeypatch.setattr(
        slicer_module,
        "_smooth_resin_infill_paths",
        lambda *args, **kwargs: [crossing_candidate],
    )
    finished = _finish_solid_fill_paths(
        allowed,
        allowed,
        [],
        [baseline],
        LineString(),
        config,
        centerline_regions=(0.1, allowed, allowed, 1.7, LineString()),
    )

    assert len(finished) == 1
    assert LineString(finished[0]).is_simple
    assert np.array_equal(finished[0], baseline)


def test_corner_smoothing_radius_is_a_physical_radius_not_a_tangent_cut():
    previous = np.asarray([0.0, 0.0], dtype=np.float32)
    corner = np.asarray([1.0, 0.0], dtype=np.float32)
    following = np.asarray(
        [1.0 - math.sqrt(0.5), math.sqrt(0.5)],
        dtype=np.float32,
    )

    rounded = slicer_module._rounded_corner_points(
        previous,
        corner,
        following,
        max_radius=0.2,
        angle_threshold_degrees=150.0,
        tolerance=1e-5,
        cut_fraction=0.8,
    )

    assert rounded is not None
    first, middle, last = (
        np.asarray(rounded[index], dtype=np.float64)
        for index in (0, len(rounded) // 2, -1)
    )
    first_leg = middle - first
    second_leg = last - middle
    twice_area = abs(
        first_leg[0] * second_leg[1] - first_leg[1] * second_leg[0]
    )
    circumradius = (
        np.linalg.norm(first_leg)
        * np.linalg.norm(second_leg)
        * np.linalg.norm(last - first)
        / (2.0 * twice_area)
    )

    assert circumradius == pytest.approx(0.2, abs=1e-4)


def test_wall_seam_dogleg_trial_rejects_hook_but_keeps_tangent_turn():
    tolerance = 5e-4
    safe_geometry = Polygon([(80, 60), (100, 60), (100, 75), (80, 75)])
    assembled = np.asarray(
        [
            [90.5353, 66.0996],
            [90.6594, 64.5229],
            [86.7823, 68.4],
            [89.3279, 68.4],
        ],
        dtype=np.float32,
    )
    hooked_bridge = np.asarray(
        [
            [89.3279, 68.4],
            [90.3834, 68.0302],
            [90.5660, 65.7093],
            [89.6064, 68.1215],
        ],
        dtype=np.float32,
    )
    trimmed = np.asarray(
        [[89.6064, 68.1215], [90.4420, 67.2860]],
        dtype=np.float32,
    )
    hooked_candidate = np.vstack(
        (assembled, hooked_bridge[1:], trimmed[1:])
    ).astype(np.float32)

    assert not slicer_module._solid_wall_seam_dogleg_is_finishable(
        hooked_candidate,
        hooked_bridge,
        assembled,
        trimmed,
        safe_geometry,
        2.0,
        150.0,
        0.3,
        tolerance,
    )

    angles = np.linspace(-np.pi * 0.5, np.pi * 0.5, 19)
    tangent_bridge = np.column_stack(
        (np.cos(angles), 1.0 + np.sin(angles))
    ).astype(np.float32)
    tangent_assembled = np.asarray([[-2, 0], [0, 0]], dtype=np.float32)
    tangent_trimmed = np.asarray([[0, 2], [-2, 2]], dtype=np.float32)
    tangent_candidate = np.vstack(
        (tangent_assembled, tangent_bridge[1:], tangent_trimmed[1:])
    ).astype(np.float32)

    assert slicer_module._solid_wall_seam_dogleg_is_finishable(
        tangent_candidate,
        tangent_bridge,
        tangent_assembled,
        tangent_trimmed,
        Polygon([(-3, -1), (2, -1), (2, 3), (-3, 3)]),
        2.0,
        150.0,
        0.3,
        tolerance,
    )


def test_residual_correction_rejects_stroke_stacked_inside_two_mm_bead():
    existing = LineString([(0.0, 0.0), (10.0, 0.0)]).buffer(
        1.0,
        cap_style="round",
        join_style="round",
    )
    stacked = LineString([(0.0, 0.1), (10.0, 0.1)]).buffer(
        1.0,
        cap_style="round",
        join_style="round",
    )
    uncovered = LineString([(0.0, 3.0), (10.0, 3.0)]).buffer(
        1.0,
        cap_style="round",
        join_style="round",
    )

    assert not _residual_correction_has_sufficient_novel_area(
        stacked.difference(existing).area,
        added_length=10.0,
        line_width=2.0,
    )
    assert _residual_correction_has_sufficient_novel_area(
        uncovered.difference(existing).area,
        added_length=10.0,
        line_width=2.0,
    )


@pytest.mark.parametrize(
    ("height", "expected_scan_ys"),
    [
        (9.3, []),
        (10.0, [5.0]),
        (11.2, [5.6]),
        (14.5, [5.45, 7.25, 9.05]),
        (14.59, [5.495, 7.295, 9.095]),
    ],
)
def test_prusa_full_density_narrow_corridors_do_not_add_boundary_pileup(
    height: float,
    expected_scan_ys: list[float],
):
    contour = np.asarray(
        [[0, 0], [40, 0], [40, height], [0, height], [0, 0]],
        dtype=np.float32,
    )
    solid = Polygon(contour[:-1])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
    )

    paths, roles = _build_resin_paths(
        [contour],
        config,
        layer_index=1,
        forced_zigzag_angle=0.0,
    )
    infill = _paths_with_role(paths, roles, "infill")
    scan_ys = _horizontal_scan_ys_for_paths(infill)

    assert len(infill) == (1 if expected_scan_ys else 0)
    assert np.allclose(scan_ys, expected_scan_ys, atol=0.02)
    assert _infill_extra_dose_ratio(infill, solid, config.line_width) <= 1e-6
    if len(scan_ys) > 1:
        expected_pitch = config.line_width * (1.0 - config.infill_overlap / 100.0)
        adjustment = _solid_spacing_adjustment_limit(
            expected_pitch,
            config.line_width,
        )
        assert min(np.diff(scan_ys)) >= expected_pitch - adjustment - 0.02


@pytest.mark.parametrize("angle", [0.0, 90.0])
def test_prusa_full_density_anchor_levels_snap_to_large_square_boundary(angle: float):
    contour = _square_contour(100.0)
    solid = Polygon(contour[:-1])
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=100.0,
        infill_overlap=10.0,
    )

    paths, roles = _build_resin_paths(
        [contour],
        config,
        layer_index=1,
        forced_zigzag_angle=angle,
    )
    infill = _paths_with_role(paths, roles, "infill")
    deposited = _round_bead_union(paths, config.line_width)

    assert len(infill) == 1
    assert solid.intersection(deposited).area / solid.area >= 0.998
    expected_pitch = config.line_width * (1.0 - config.infill_overlap / 100.0)
    adjustment = _solid_spacing_adjustment_limit(expected_pitch, config.line_width)
    assert max(_hatch_scan_level_gaps(infill, angle, config.line_width)) <= (
        expected_pitch + adjustment + 0.02
    )


@pytest.mark.parametrize("overlap_percent", [0.0, 10.0, 25.0])
@pytest.mark.parametrize(
    "pattern",
    [
        "rectilinear",
        "aligned_rectilinear",
        "line",
        "grid",
        "triangles",
        "gyroid",
        "concentric",
        "zigzag",
    ],
)
def test_prusa_infill_keeps_configured_contour_seam_independent_of_run_overlap(
    pattern: str,
    overlap_percent: float,
):
    contour = _square_contour(40.0)
    line_width = 2.0
    config = SliceConfig(
        layer_height=1.0,
        line_width=line_width,
        infill_pattern=pattern,
        infill_density=100.0,
        infill_overlap=overlap_percent,
        smoothing_radius_factor=0.0,
    )

    paths, roles = _build_resin_paths([contour], config, layer_index=1)
    infill = _paths_with_role(paths, roles, "infill")
    last_walls = _paths_with_role(paths, roles, "inner_contour")
    expected_pitch = line_width * (
        1.0 - DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT / 100.0
    )
    clearance = unary_union([LineString(path) for path in infill]).distance(
        unary_union([LineString(path) for path in last_walls])
    )

    assert clearance >= expected_pitch - 0.02
    if pattern == "aligned_rectilinear":
        assert np.isclose(clearance, expected_pitch, atol=0.02)


@pytest.mark.parametrize("density", [50.0, 100.0])
@pytest.mark.parametrize(
    "pattern",
    ["aligned_rectilinear", "grid", "triangles", "gyroid"],
)
def test_prusa_infill_material_length_budget_matches_density(pattern: str, density: float):
    contour = _square_contour(100.0)
    roi = Polygon([(20, 20), (80, 20), (80, 80), (20, 80)])
    line_width = 2.0
    overlap_percent = 10.0
    config = SliceConfig(
        layer_height=1.0,
        line_width=line_width,
        infill_pattern=pattern,
        infill_density=density,
        infill_overlap=overlap_percent,
        smoothing_radius_factor=0.0,
    )

    paths, roles = _build_resin_paths([contour], config, layer_index=1)
    infill = _paths_with_role(paths, roles, "infill")
    roi_length = sum(LineString(path).intersection(roi).length for path in infill)
    path_pitch = line_width * (1.0 - overlap_percent / 100.0)
    material_ratio = roi_length * path_pitch / roi.area

    assert material_ratio == pytest.approx(density / 100.0, abs=0.08)


@pytest.mark.parametrize(
    "pattern",
    [
        "rectilinear",
        "aligned_rectilinear",
        "line",
        "grid",
        "triangles",
        "gyroid",
        "concentric",
        "zigzag",
    ],
)
def test_prusa_infill_does_not_connect_separate_islands(pattern: str):
    left = _square_contour(24.0)
    right = left + np.asarray([36.0, 0.0], dtype=np.float32)
    islands = [Polygon(left[:-1]), Polygon(right[:-1])]

    paths, roles = _build_resin_paths(
        [left, right],
        SliceConfig(
            layer_height=1.0,
            line_width=2.0,
            infill_pattern=pattern,
            infill_density=100.0,
            smoothing_radius_factor=0.0,
        ),
        layer_index=1,
    )
    infill = _paths_with_role(paths, roles, "infill")
    owners: set[int] = set()
    for path in infill:
        line = LineString(path)
        containing_islands = [
            index for index, island in enumerate(islands) if island.buffer(1e-4).covers(line)
        ]
        assert len(containing_islands) == 1
        owners.add(containing_islands[0])

    assert owners == {0, 1}


def _infill_direction_overlap_stats(
    infill_paths: list[np.ndarray],
) -> tuple[set[int], float, float]:
    directions: set[int] = set()
    segments: list[LineString] = []
    longest_segment = 0.0
    for path in infill_paths:
        deltas = np.diff(path[:, :2], axis=0)
        for index, delta in enumerate(deltas):
            length = float(np.linalg.norm(delta))
            if length <= 1.0:
                continue
            longest_segment = max(longest_segment, length)
            segments.append(
                LineString(
                    [
                        tuple(float(value) for value in path[index, :2]),
                        tuple(float(value) for value in path[index + 1, :2]),
                    ]
                )
            )
            angle = math.degrees(math.atan2(float(delta[1]), float(delta[0]))) % 180.0
            for expected in (0.0, 60.0, 120.0):
                if abs(angle - expected) < 2.0:
                    directions.add(int(expected))

    overlap_length = 0.0
    for first_index, first_segment in enumerate(segments):
        for second_segment in segments[first_index + 1 :]:
            intersection = first_segment.intersection(second_segment)
            if not intersection.is_empty:
                overlap_length += float(intersection.length)
    return directions, overlap_length, longest_segment


def _infill_path_overlap_length(infill_paths: list[np.ndarray]) -> float:
    segments: list[LineString] = []
    for path in infill_paths:
        for start, end in zip(path, path[1:]):
            if np.linalg.norm(end[:2] - start[:2]) <= 1e-5:
                continue
            segments.append(
                LineString(
                    [
                        tuple(float(value) for value in start[:2]),
                        tuple(float(value) for value in end[:2]),
                    ]
                )
            )

    overlap_length = 0.0
    for first_index, first_segment in enumerate(segments):
        for second_segment in segments[first_index + 1 :]:
            intersection = first_segment.intersection(second_segment)
            if not intersection.is_empty:
                overlap_length += float(intersection.length)
    return overlap_length


def _infill_total_length(infill_paths: list[np.ndarray]) -> float:
    total = 0.0
    for path in infill_paths:
        total += float(np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)))
    return total


def test_material_defaults_are_hard_coded():
    resin = SliceConfig(material="R")
    fiber = SliceConfig(material="F")

    assert resin.layer_height == DEFAULT_RESIN_LAYER_HEIGHT_MM
    assert resin.first_layer_height == DEFAULT_RESIN_LAYER_HEIGHT_MM
    assert resin.line_width == DEFAULT_RESIN_LINE_WIDTH_MM
    assert resin.planning_line_width is None
    assert DEFAULT_RESIN_PLANNING_LINE_WIDTH_MM == 2.3
    assert resin.infill_overlap == DEFAULT_RESIN_INFILL_OVERLAP_PERCENT
    assert (
        resin.contour_infill_overlap
        == DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT
    )
    assert fiber.layer_height == DEFAULT_FIBER_LAYER_HEIGHT_MM
    assert fiber.line_width == DEFAULT_FIBER_LINE_WIDTH_MM


def test_slice_config_keeps_existing_positional_argument_order():
    config = SliceConfig(0.5, 2.0, "R")

    assert config.layer_height == 0.5
    assert config.line_width == 2.0
    assert config.material == "R"
    assert config.planning_line_width is None


def test_slice_config_exposes_ui_tunable_path_parameters_in_meta():
    mesh = Mesh(_cube_triangles(size=10.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            line_width=1.0,
            planning_line_width=1.1,
            infill_pattern="aligned_rectilinear",
            perimeter_count=3,
            smoothing_angle=120.0,
            smoothing_radius_factor=0.25,
        ),
    )

    slicing = job.meta["slicing"]
    assert slicing["line_width"] == 1.0
    assert slicing["planning_line_width"] == 1.1
    assert slicing["planning_line_width_applied"] is True
    assert slicing["planning_line_width_changes_extrusion"] is False
    assert slicing["maximum_overlap_spacing"] == pytest.approx(0.99)
    assert slicing["planning_spacing_safety_margin"] == pytest.approx(0.00016)
    assert slicing["planning_path_spacing"] == pytest.approx(0.99016)
    assert slicing["contour_infill_overlap_percent"] == 2.0
    assert slicing["contour_infill_spacing"] == pytest.approx(1.07832)
    assert slicing["contour_infill_maximum_overlap_spacing"] == pytest.approx(
        1.078
    )
    assert slicing["contour_infill_overlap_uses_ui"] is True
    assert slicing["maximum_overlap_enforced"] is True
    assert (
        slicing["maximum_overlap_scope"]
        == "infill_nonlocal_runs_endcaps_and_closed_ring_footprints_with_independent_contour_infill_seam"
    )
    assert slicing["perimeter_spacing_uses_nominal_line_width"] is True
    assert slicing["perimeter_count"] == 3
    assert "smoothing_angle" not in slicing
    assert "smoothing_radius_factor" not in slicing
    assert slicing["slicing_kernel"] == "legacy"
    assert "forced_part_cap_layers" not in slicing


@pytest.mark.parametrize("planning_width", [0.0, -1.0, math.nan, math.inf])
def test_planning_line_width_must_be_finite_and_positive(planning_width: float):
    with pytest.raises(ValueError, match="planning_line_width"):
        SliceConfig(planning_line_width=planning_width)


@pytest.mark.parametrize("overlap", [-1.0, 100.0, math.nan, math.inf])
def test_contour_infill_overlap_must_be_a_finite_percentage(overlap: float):
    with pytest.raises(ValueError, match="contour_infill_overlap"):
        SliceConfig(contour_infill_overlap=overlap)


@pytest.mark.parametrize("pattern", ["grid", "triangles", "gyroid"])
@pytest.mark.parametrize("density", [50.0, 100.0])
def test_strict_measured_width_safely_layers_crossing_patterns(
    pattern: str,
    density: float,
):
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        planning_line_width=2.2,
        infill_pattern=pattern,
        infill_density=density,
        infill_overlap=10.0,
        smoothing_radius_factor=0.0,
    )
    expected_angles = {
        "grid": 90.0,
        "triangles": 60.0,
        "gyroid": -45.0,
    }

    paths, roles = _build_resin_paths(
        [_square_contour(30.0)],
        config,
        layer_index=1,
    )
    infill = _paths_with_role(paths, roles, "infill")
    inner_walls = _paths_with_role(paths, roles, "inner_contour")
    wall_linework = unary_union([LineString(path) for path in inner_walls])

    assert slicer_module._strict_measured_pattern_angle(config, 1) == expected_angles[pattern]
    assert infill
    # Oblique 60-degree clipping can require two conservative endpoint splits
    # at opposite boundaries; the long hatches still remain a small trail set.
    assert len(infill) <= 7
    if density < 100.0:
        assert all(
            slicer_module._open_path_length(path) >= 1.98 * 0.25
            for path in infill
        )
    assert slicer_module._solid_fill_spacing_postcondition(
        infill,
        wall_linework,
        minimum_spacing=1.98,
        minimum_wall_spacing=(
            config.planning_line_width
            * (1.0 - DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT / 100.0)
        ),
        tolerance=config.tolerance,
        bead_width=2.2,
    )


@pytest.mark.parametrize(
    ("contour", "density", "angle"),
    [
        (
            np.asarray(
                [[0, 0], [40, 0], [40, 30], [0, 30], [0, 0]],
                dtype=np.float32,
            ),
            100.0,
            -45.0,
        ),
        (
            np.asarray(
                [[0, 0], [40, 0], [40, 30], [0, 30], [0, 0]],
                dtype=np.float32,
            ),
            100.0,
            135.0,
        ),
        (
            np.asarray(
                [[0, 0], [60, 0], [53, 40], [8, 40], [0, 0]],
                dtype=np.float32,
            ),
            50.0,
            -45.0,
        ),
        (
            np.asarray(
                [[0, 0], [60, 0], [53, 40], [8, 40], [0, 0]],
                dtype=np.float32,
            ),
            100.0,
            -45.0,
        ),
    ],
    ids=("rectangle-minus-45", "rectangle-135", "sparse-trapezoid", "solid-trapezoid"),
)
def test_strict_measured_oblique_non_square_infill_drops_only_unsafe_connectors(
    contour: np.ndarray,
    density: float,
    angle: float,
):
    config = SliceConfig(
        line_width=2.0,
        planning_line_width=2.2,
        infill_pattern="zigzag",
        infill_density=density,
        infill_overlap=10.0,
        smoothing_angle=150.0,
        smoothing_radius_factor=0.35,
        tolerance=0.0005,
    )

    paths, roles = _build_resin_paths(
        [contour],
        config,
        layer_index=1,
        forced_zigzag_angle=angle,
    )
    infill = _paths_with_role(paths, roles, "infill")
    wall_linework = unary_union(
        [LineString(path) for path in _paths_with_role(paths, roles, "inner_contour")]
    )

    assert infill
    assert all(LineString(path).is_simple for path in infill)
    assert slicer_module._solid_fill_spacing_postcondition(
        infill,
        wall_linework,
        minimum_spacing=1.98,
        minimum_wall_spacing=(
            config.planning_line_width
            * (1.0 - DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT / 100.0)
        ),
        tolerance=config.tolerance,
        bead_width=2.2,
    )


@pytest.mark.parametrize(
    ("pattern", "maximum_void_diameter", "maximum_path_count"),
    [
        ("zigzag_plus45", 1.80, 8),
        ("zigzag_vertical", 1.50, 8),
    ],
)
def test_measured_lug_fill_prioritizes_coverage_without_piling_or_fragmenting(
    pattern: str,
    maximum_void_diameter: float,
    maximum_path_count: int,
):
    lug = unary_union(
        [
            Polygon([(-45, -14), (3.0294, -14), (3.0294, 14), (-45, 14)]),
            Point(20, 0).buffer(22, quad_segs=32),
        ]
    ).difference(Point(20, 0).buffer(7, quad_segs=16))
    contours = [np.asarray(lug.exterior.coords, dtype=np.float32)] + [
        np.asarray(ring.coords, dtype=np.float32) for ring in lug.interiors
    ]
    config = SliceConfig(
        layer_height=0.5,
        line_width=2.0,
        planning_line_width=2.3,
        infill_pattern=pattern,
        infill_density=100.0,
        infill_overlap=0.0,
        tolerance=0.0005,
        smoothing_angle=120.0,
        smoothing_radius_factor=0.35,
        perimeter_count=2,
    )

    paths, roles = _build_resin_paths(contours, config)
    infill = _paths_with_role(paths, roles, "infill")
    contour_linework = unary_union(
        [
            LineString(path)
            for path, role in zip(paths, roles)
            if role in ("outer_contour", "inner_contour")
        ]
    )
    assert len(infill) <= maximum_path_count
    assert min(slicer_module._open_path_length(path) for path in infill) >= 5.0
    assert all(LineString(path).is_simple for path in infill)
    assert all(
        LineString(path).disjoint(
            contour_linework.buffer(config.tolerance * 5.0)
        )
        for path in infill
    )
    if pattern == "zigzag_plus45":
        connected_endpoints = sum(
            Point(float(endpoint[0]), float(endpoint[1])).distance(
                unary_union(
                    [
                        LineString(other)
                        for other_index, other in enumerate(infill)
                        if other_index != path_index
                    ]
                )
            )
            <= config.tolerance * 5.0
            for path_index, path in enumerate(infill)
            for endpoint in (path[0, :2], path[-1, :2])
        )
        assert connected_endpoints >= 2
    deposited = _round_bead_union(paths, config.planning_line_width)
    assert _maximum_uncovered_void_diameter(
        lug,
        deposited,
        edge_inset=config.planning_line_width * 0.15,
    ) <= maximum_void_diameter
    assert (
        _infill_extra_dose_ratio(
            infill,
            lug,
            config.planning_line_width,
        )
        <= 0.0115
    )


@pytest.mark.parametrize(
    ("pattern", "schedule"),
    [
        ("grid", [0.0, 90.0]),
        ("triangles", [0.0, 60.0, 120.0]),
        ("gyroid", [45.0, -45.0]),
    ],
)
def test_strict_pattern_fallback_is_explicit_in_export_metadata(
    pattern: str,
    schedule: list[float],
):
    job = slice_mesh_to_job(
        Mesh(_cube_triangles(size=10.0)),
        SliceConfig(
            layer_height=2.5,
            line_width=2.0,
            planning_line_width=2.2,
            infill_pattern=pattern,
            infill_density=100.0,
        ),
    )

    slicing = job.meta["slicing"]
    execution = slicing["infill_pattern_execution"]
    assert slicing["infill_pattern"] == pattern
    assert slicing["effective_infill_pattern"] == "zigzag"
    assert execution == {
        "applied": True,
        "requested_pattern": pattern,
        "effective_pattern": "zigzag",
        "strategy": "single_axis_per_layer",
        "angle_schedule_degrees": schedule,
        "same_layer_crossings_disabled": True,
        "reason": "measured_width_maximum_overlap_contract",
    }


@pytest.mark.parametrize("pattern", ["grid", "triangles", "gyroid"])
def test_crossing_patterns_keep_legacy_compatibility_without_strict_width(pattern: str):
    config = SliceConfig(
        planning_line_width=None,
        infill_pattern=pattern,
        infill_density=100.0,
    )

    assert config.infill_pattern == pattern


def test_pyslm_backend_never_receives_prusa_planning_width(monkeypatch):
    import kuka_slicer.pyslm_backend as pyslm_backend

    received: list[SliceConfig] = []

    def fake_backend(mesh: Mesh, config: SliceConfig) -> ExternalSourceJob:
        received.append(config)
        return ExternalSourceJob(material_paths=[], meta={"slicing": {}})

    monkeypatch.setattr(pyslm_backend, "slice_mesh_to_job_with_pyslm", fake_backend)
    job = slice_mesh_to_job(
        Mesh(_cube_triangles(size=10.0)),
        SliceConfig(
            slicing_kernel="pyslm",
            planning_line_width=2.2,
            infill_pattern="none",
        ),
    )

    assert received[0].planning_line_width is None
    slicing = job.meta["slicing"]
    assert slicing["planning_line_width"] == 2.0
    assert slicing["planning_line_width_applied"] is False
    assert slicing["planning_spacing_safety_margin"] == 0.0
    assert slicing["maximum_overlap_enforced"] is False
    assert slicing["maximum_overlap_scope"] is None
    assert slicing["perimeter_spacing_uses_nominal_line_width"] is False


def test_prusa_kernel_uses_full_native_path_backend(monkeypatch):
    import kuka_slicer.prusa_backend as prusa_backend

    received: list[SliceConfig] = []
    deposited = np.asarray([[1.0, 2.0, 0.5], [3.0, 2.0, 0.5]], dtype=np.float32)
    travel = np.asarray([[3.0, 2.0, 0.5], [4.0, 2.0, 0.5]], dtype=np.float32)

    def fake_backend(mesh: Mesh, config: SliceConfig) -> ExternalSourceJob:
        received.append(config)
        return ExternalSourceJob(
            material_paths=[MaterialPaths(0, "R", [deposited], [np.asarray([0.0, 1.0])])],
            travel_paths=[TravelPaths(0, [travel])],
            meta={"slicing": {"slicing_kernel": "prusa", "path_planner": "prusa_fff"}},
        )

    monkeypatch.setattr(prusa_backend, "slice_mesh_to_job_with_prusa", fake_backend)
    job = slice_mesh_to_job(
        Mesh(_cube_triangles(size=10.0)),
        SliceConfig(slicing_kernel="prusa", planning_line_width=2.3),
    )

    assert received and received[0].planning_line_width == 2.3
    assert job.material_paths[0].extrusion is not None
    assert np.array_equal(job.material_paths[0].extrusion[0], [0.0, 1.0])
    assert np.array_equal(job.travel_paths[0].paths[0], travel)


def test_slice_config_defaults_to_legacy_kernel():
    assert SliceConfig().slicing_kernel == "legacy"


def test_explicit_legacy_kernel_matches_default_kernel():
    mesh = Mesh(_cube_triangles(size=10.0))
    base_config = SliceConfig(layer_height=5.0, infill_pattern="aligned_rectilinear")

    default_job = slice_mesh_to_job(mesh, base_config)
    explicit_legacy_job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            infill_pattern="aligned_rectilinear",
            slicing_kernel="legacy",
        ),
    )

    assert default_job.meta == explicit_legacy_job.meta
    assert len(default_job.material_paths) == len(explicit_legacy_job.material_paths)
    for default_group, explicit_group in zip(
        default_job.material_paths,
        explicit_legacy_job.material_paths,
    ):
        assert default_group.layer_index == explicit_group.layer_index
        assert default_group.material == explicit_group.material
        assert len(default_group.paths) == len(explicit_group.paths)
        for default_path, explicit_path in zip(default_group.paths, explicit_group.paths):
            np.testing.assert_allclose(default_path, explicit_path)


def test_slice_config_rejects_unknown_kernel():
    try:
        SliceConfig(slicing_kernel="unknown")  # type: ignore[arg-type]
    except ValueError as exc:
        assert "slicing_kernel" in str(exc)
    else:
        raise AssertionError("expected invalid slicing kernel to fail")


def test_pyslm_kernel_rejects_non_native_infill_patterns():
    from kuka_slicer.pyslm_backend import _validate_pyslm_config

    fallback_patterns = ("grid", "triangles", "gyroid", "concentric")
    for pattern in fallback_patterns:
        config = SliceConfig(
            layer_height=5.0,
            slicing_kernel="pyslm",
            infill_pattern=pattern,
        )
        try:
            _validate_pyslm_config(config)
        except ValueError as exc:
            assert "PySLM kernel currently supports" in str(exc)
        else:
            raise AssertionError(f"expected PySLM to reject {pattern}")

    _validate_pyslm_config(
        SliceConfig(
            layer_height=0.5,
            slicing_kernel="pyslm",
            infill_pattern="isotropic",
        )
    )


def test_pyslm_config_exposes_native_defaults():
    config = SliceConfig().pyslm

    assert SliceConfig().triangle_path_optimization is True
    assert SliceConfig().zigzag_path_optimization is True
    assert config.hatcher == "basic"
    assert config.hatch_sort == "none"
    assert config.scan_contour_first is True
    assert config.fix_polygons is True


def test_recommended_geometry_tolerance_tracks_print_scale():
    assert recommended_geometry_tolerance(layer_height=0.5, line_width=2.0) == 0.0005
    assert recommended_geometry_tolerance(layer_height=0.001, line_width=2.0) == 1e-5
    assert recommended_geometry_tolerance(layer_height=50.0, line_width=20.0) == 0.01


def test_recommended_pyslm_strategy_defaults_follow_resin_scale():
    defaults = recommended_pyslm_strategy_defaults(layer_height=0.5, line_width=2.0)

    assert defaults.width == 10.0
    assert defaults.overlap == 0.1
    assert defaults.offset == 0.5

    smaller = recommended_pyslm_strategy_defaults(layer_height=0.1, line_width=1.0)
    assert smaller.width == 5.0
    assert math.isclose(smaller.overlap, 0.02)


def test_ui_uses_prusaslicer_style_infill_pattern_names():
    html = _index_html()

    for pattern in (
        "zigzag_horizontal",
        "zigzag_vertical",
        "zigzag_plus45",
        "zigzag_minus45",
        "isotropic",
        "triangles",
        "concentric",
    ):
        assert f'value="{pattern}"' in html
    for removed_pattern in (
        "rectilinear",
        "aligned_rectilinear",
        "line",
        "grid",
        "gyroid",
        "zigzag",
    ):
        assert f'value="{removed_pattern}"' not in html
    for legacy_pattern in (
        "lines_x",
        "lines_y",
        "alternating_diagonal",
    ):
        assert legacy_pattern not in html

    for translated_label in (
        "横向 Zigzag",
        "竖向 Zigzag",
        "+45° Zigzag",
        "-45° Zigzag",
        "各向同性填充",
        "三角填充",
        "同心轮廓填充",
    ):
        assert translated_label in html

    for untranslated_label in (
        "None (perimeter only)",
        "Rectilinear",
        "Aligned Rectilinear",
        "Triangles",
        "Gyroid",
        "Concentric",
        "Zig Zag",
    ):
        assert untranslated_label not in html


def test_ui_exposes_slicing_kernel_input():
    html = _index_html()

    for panel_id in (
        "prusaNativeSettings",
        "legacyNativeSettings",
        "pyslmNativeSettings",
    ):
        assert f'id="{panel_id}"' in html
    assert 'value="prusa" selected>Prusa（推荐）<' in html
    assert 'value="legacy">Legacy（兼容 / 实验）<' in html
    assert 'value="pyslm">PySLM（实验）<' in html
    assert 'id="prusaPerimeterCount"' in html
    assert 'id="prusaInfillPattern"' in html
    assert 'id="prusaBrimEnabled"' in html
    assert 'id="prusaBrimOneStroke"' in html
    assert '启用蜂窝 Brim' in html
    assert 'honeycombStrategyControls' in html
    assert 'honeycombBrimSettings' in html
    assert html.index('id="conformalFiberEnabled"') < html.index('id="prusaBrimEnabled"')
    assert html.index('id="prusaBrimEnabled"') < html.index('id="prusaNativeSettings"')
    assert html.index('id="prusaNativeSettings"') < html.index('id="prusaStlBrimEnabled"')
    assert '<div class="sectionTitleRow">' in html
    assert '<div id="fiberNotice" class="notice fiberNotice"></div>' in html
    assert '.inputBand .bandGrid {' in html
    assert 'grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 94px 94px 140px;' in html
    assert html.index('id="slicingKernel"') < html.index('id="prusaInfillPattern"')
    assert html.index('id="slicingKernel"') < html.index('id="prusaPrintPerimeters"')
    assert 'class="fieldGroup compactDimensionField"' in html
    assert 'id="prusaEffectiveConfig"' not in html
    assert 'id="prusaRaftEnabled"' in html
    assert 'id="prusaRaftEnabled" type="checkbox" checked' not in html
    assert 'id="prusaRaftLayers"' in html
    assert f'id="prusaRaftLayers" type="number" min="1" step="1" value="{DEFAULT_PRUSA_RAFT_LAYER_COUNT}"' in html
    assert f'id="prusaRaftExpansion" type="number" min="0" step="0.1" value="{DEFAULT_PRUSA_RAFT_EXPANSION_MM:g}"' in html
    assert f'id="prusaRaftFirstLayerExpansion" type="number" min="0" step="0.1" value="{DEFAULT_PRUSA_RAFT_FIRST_LAYER_EXPANSION_MM:g}"' in html
    assert f'id="prusaRaftFirstLayerDensity" type="number" min="10" max="100" step="1" value="{DEFAULT_PRUSA_RAFT_FIRST_LAYER_DENSITY_PERCENT:g}"' in html
    assert f'id="prusaRaftContactDistance" type="number" min="0" step="0.01" value="{DEFAULT_PRUSA_RAFT_CONTACT_DISTANCE_MM:g}"' in html
    assert 'id="prusaRaftContactDistance"' in html
    assert 'id="prusaAdvancedSettings"' in html
    assert 'id="prusaPerimeterGenerator"' in html
    assert 'id="prusaGapFillEnabled"' in html
    assert 'id="prusaInfillAnchor"' in html
    assert 'id="prusaExternalPerimeterWidth"' in html
    assert 'id="prusaXySizeCompensation"' in html
    assert 'id="prusaAvoidCrossingMaxDetour"' in html
    assert 'id="prusaSeamPosition"' in html
    assert ".span-6 { grid-column: span 6; }" in html
    assert 'id="planningLineWidth"' in html
    assert 'id="trianglePathOptimization"' in html
    assert 'id="pyslmHatcher"' in html
    assert 'id="pyslmInfillPattern"' in html
    assert 'id="legacyProcessSettings"' in html
    assert "setPanelState(prusaNativeSettings, !isPyslm && !isLegacy)" in html
    assert "setPanelState(legacyNativeSettings, isLegacy)" in html
    assert "setPanelState(pyslmNativeSettings, isPyslm)" in html
    assert "formData.append('prusa_infill_pattern'" in html
    assert "formData.append('prusa_raft_enabled'" in html
    assert "formData.append('prusa_perimeter_generator'" in html
    assert "formData.append('prusa_gap_fill_enabled'" in html
    assert "formData.append('planning_line_width'" in html
    assert "formData.append('pyslm_hatcher'" in html
    assert "formData.append('pyslm_hatcher'" in html
    assert 'id="smoothingAngle"' not in html
    assert 'id="smoothingRadiusFactor"' not in html


def test_prusa_ui_uses_dense_grouped_settings_layout():
    html = _index_html()

    assert '.prusaSettingsGrid {' in html
    assert 'repeat(auto-fit, minmax(148px, 1fr))' in html
    assert 'id="prusaRaftSettings"' in html
    assert 'prusaRaftSettings.hidden = !prusaRaftEnabled;' in html
    assert '<h4>轮廓与尺寸</h4>' in html
    assert '<h4>填充连接</h4>' in html
    assert '<h4>空移与接缝</h4>' in html
    assert 'id="prusaEffectiveConfig"' not in html


def test_ui_offers_large_advanced_settings_as_draggable_resizable_popups():
    html = _index_html()

    assert "installAdvancedPopups" in html
    assert "advancedIds = ['prusaAdvancedSettings', 'coreProcessSettings']" in html
    assert 'id="coreProcessSettingsTopButton"' in html
    assert "document.getElementById('coreProcessSettingsTopButton')" in html
    assert html.index('id="coreProcessSettingsTopButton"') < html.index('id="conformalSliceButton"')
    assert "width: min(1540px, calc(100% - 40px));" in html
    assert "grid-template-columns: minmax(560px, 1.55fr) minmax(340px, 1fr);" in html
    assert 'id="zMin"' not in html
    assert 'id="zMax"' not in html
    assert 'id="tolerance"' not in html
    assert "advancedPopupTrigger" in html
    assert "summary.hidden = true" in html
    assert "const isCorePopup = popup.dataset.coreAdvanced === 'true';" in html
    assert "const widthLimit = isCorePopup ? 1180 : 900;" in html
    assert "const heightLimit = isCorePopup ? 960 : 680;" in html
    assert ".advancedPopup.coreAdvancedPopup {" in html
    assert "height: auto;" in html
    assert "overflow: visible;" in html
    assert "popup.style.height = isCorePopup ? 'auto'" in html
    assert ".advancedPopupBody {" in html
    assert "overflow: auto;" in html
    assert ".coreAdvancedPopup .coreParameterSubgroup {" in html
    assert ".coreAdvancedPopup input:not([type=\"checkbox\"]):not([type=\"range\"])," in html
    assert "height: 34px;" in html
    assert ".advancedPopup {" in html
    assert "resize: both;" in html
    assert "advancedPopupHeader" in html
    assert "advancedPopupClose" in html
    assert "pointerdown" in html


def test_prusa_parameter_labels_offer_hover_help():
    html = _index_html()

    assert '.tooltipLabel[data-tooltip]::after {' in html
    for control_id in (
        "prusaPerimeterCount",
        "prusaRaftEnabled",
        "prusaPerimeterGenerator",
        "prusaExternalPerimeterWidth",
        "prusaInfillAnchor",
        "prusaAvoidCrossingMaxDetour",
    ):
        label_start = html.index(f'for="{control_id}"')
        label_end = html.index(">", label_start)
        label_markup = html[label_start:label_end]
        assert "tooltipLabel" in label_markup
        assert "data-tooltip=" in label_markup


def test_prusa_config_ignores_legacy_path_parameters_and_reports_effective_values(monkeypatch):
    monkeypatch.setattr("kuka_slicer.ui_server._load_prusa_params", lambda: {})
    shared = {
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
    }
    config = _parse_prusa_slice_config(
        {
            "prusa_perimeter_count": ["3"],
            "prusa_infill_density": ["62"],
            "prusa_infill_pattern": ["isotropic"],
            "prusa_contour_infill_overlap": ["8"],
            "planning_line_width": ["99"],
            "infill_overlap": ["77"],
            "triangle_path_optimization": ["false"],
        },
        shared,
        "z",
    )

    assert config.slicing_kernel == "prusa"
    assert config.planning_line_width is None
    assert config.infill_overlap == DEFAULT_RESIN_INFILL_OVERLAP_PERCENT
    assert config.triangle_path_optimization is True
    assert _resolved_slice_config(config) == {
        "kernel": "prusa",
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "build_axis": "z",
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
        "perimeter_count": 3,
        "print_perimeters": True,
        "infill_pattern": "isotropic",
        "infill_density": 62.0,
        "contour_infill_overlap": 8.0,
        "path_backend": "prusa_fff",
        "prusa_perimeter_infill_overlap": 8.0,
        "start_x_mm": 0.0,
        "start_y_mm": 0.0,
        "prusa_raft": {
            "layer_count": 0,
            "expansion": 3.0,
            "first_layer_density": 80.0,
            "first_layer_expansion": 3.0,
            "contact_distance": 0.25,
            "contact_auto": True,
            "contact_layer_height": 0.75,
            "contact_density": 100.0,
            "contact_extrusion_width": 1.5,
        },
        "prusa_brim": {
            "enabled": False,
            "width": 5.0,
            "type": "outer_only",
            "separation": 0.0,
            "one_stroke": False,
        },
        "prusa_geometry": PrusaGeometryConfig().to_metadata(),
    }


def test_prusa_config_reads_detachable_native_raft_settings(monkeypatch):
    monkeypatch.setattr("kuka_slicer.ui_server._load_prusa_params", lambda: {})
    shared = {
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
    }

    config = _parse_prusa_slice_config(
        {
            "prusa_raft_enabled": ["true"],
            "prusa_raft_layers": ["3"],
            "prusa_raft_expansion": ["3"],
            "prusa_raft_first_layer_density": ["80"],
            "prusa_raft_first_layer_expansion": ["3"],
            "prusa_raft_contact_distance": ["0.25"],
        },
        shared,
        "z",
    )

    assert config.prusa_raft == PrusaRaftConfig(
        layer_count=3,
        expansion=3.0,
        first_layer_density=80.0,
        first_layer_expansion=3.0,
        contact_distance=0.25,
    )
    assert _resolved_slice_config(config)["prusa_raft"] == {
        "layer_count": 3,
        "expansion": 3.0,
        "first_layer_density": 80.0,
        "first_layer_expansion": 3.0,
        "contact_distance": 0.25,
        "contact_auto": True,
        "contact_layer_height": 0.75,
        "contact_density": 100.0,
        "contact_extrusion_width": 1.5,
    }


def test_prusa_stl_brim_uses_its_own_saved_and_submitted_settings(monkeypatch):
    monkeypatch.setattr(
        "kuka_slicer.ui_server._load_prusa_params", lambda: {"prusa_brim_enabled": True}
    )
    html = _index_html()
    assert 'id="prusaBrimEnabled" type="checkbox" checked' in html
    assert 'id="prusaStlBrimEnabled" type="checkbox" checked' not in html

    shared = {
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
    }
    legacy_fields = {
        "prusa_brim_enabled": ["true"],
        "prusa_brim_width": ["15"],
        "prusa_brim_type": ["no_brim"],
        "prusa_brim_separation": ["0.4"],
        "prusa_brim_one_stroke": ["true"],
    }
    legacy = _parse_prusa_slice_config(legacy_fields, shared, "z")
    assert legacy.brim_enabled is True
    assert legacy.brim_width_mm == 15.0

    disabled = _parse_prusa_slice_config(
        {**legacy_fields, "prusa_stl_brim_enabled": ["false"]}, shared, "z"
    )
    assert disabled.brim_enabled is False
    assert disabled.brim_width_mm == 5.0
    assert disabled.brim_type == "outer_only"
    assert disabled.brim_separation_mm == 0.0
    assert disabled.brim_one_stroke is False

    enabled = _parse_prusa_slice_config(
        {
            "prusa_brim_enabled": ["false"],
            "prusa_stl_brim_enabled": ["true"],
            "prusa_stl_brim_width": ["7.5"],
            "prusa_stl_brim_type": ["outer_and_inner"],
            "prusa_stl_brim_separation": ["0.2"],
            "prusa_stl_brim_one_stroke": ["true"],
        },
        shared,
        "z",
    )
    assert enabled.brim_enabled is True
    assert enabled.brim_width_mm == 7.5
    assert enabled.brim_type == "outer_and_inner"
    assert enabled.brim_separation_mm == 0.2
    assert enabled.brim_one_stroke is True


def test_prusa_config_reads_advanced_native_geometry_and_path_settings():
    shared = {
        "layer_height": 0.5,
        "first_layer_height": 0.5,
        "line_width": 2.0,
        "z_min": None,
        "z_max": None,
        "tolerance": 0.001,
    }
    config = _parse_prusa_slice_config(
        {
            "prusa_perimeter_generator": ["classic"],
            "prusa_gap_fill_enabled": ["false"],
            "prusa_infill_anchor": ["2"],
            "prusa_infill_anchor_max": ["6"],
            "prusa_external_perimeter_width": ["1.8"],
            "prusa_perimeter_width": ["1.9"],
            "prusa_infill_width": ["2.1"],
            "prusa_xy_size_compensation": ["0.15"],
            "prusa_elephant_foot_compensation": ["0.05"],
            "prusa_avoid_crossing_max_detour": ["12"],
            "prusa_seam_position": ["rear"],
        },
        shared,
        "z",
    )

    assert config.prusa_geometry == PrusaGeometryConfig(
        perimeter_generator="classic",
        gap_fill_enabled=False,
        infill_anchor=2.0,
        infill_anchor_max=6.0,
        external_perimeter_width=1.8,
        perimeter_width=1.9,
        infill_width=2.1,
        xy_size_compensation=0.15,
        elephant_foot_compensation=0.05,
        avoid_crossing_max_detour=12.0,
        seam_position="rear",
    )
    assert _resolved_slice_config(config)["prusa_geometry"] == config.prusa_geometry.to_metadata()


def test_ui_uses_compact_portrait_band_layout():
    html = _index_html()

    for band in (
        'data-layout-band="input-layer"',
        'data-layout-band="kernel"',
        'data-layout-band="process-action"',
    ):
        assert band in html
    assert "grid-template-columns: repeat(12, minmax(0, 1fr))" in html
    assert '<div class="fieldGroup compactDimensionField">' in html
    assert '<div class="fieldGroup span-3">' in html
    assert '<div class="fieldGroup span-4">' in html
    assert '<div id="legacyInfillControl" class="bandGrid compactGrid">' in html
    assert '<div class="compactOptions span-8">' in html
    assert '<div class="processGroup span-4">' in html
    assert '<div class="processGroup span-5">' in html
    assert '<div class="actions span-3">' in html
    assert "--control-height: 40px" in html
    assert 'input:not([type="checkbox"]):not([type="range"]), select' in html
    assert '.inputBand input[type="file"]' in html
    assert "align-self: end" in html
    assert 'input[type="checkbox"]' in html
    assert '<label for="raftSecondOffset" title="第 2 层筏板打印外扩距离 mm">第 2 层外扩 mm</label>' in html
    assert ".processBand .status:empty" in html
    assert html.index('<section class="resultsColumn">') < html.index('<section class="panel">')
    assert "min-height: 74px" not in html


def test_ui_result_summary_reports_current_execution_summary():
    html = _index_html()

    assert '<span>层数</span><strong id="layers">-</strong>' in html
    assert '<span>输出</span><strong id="outputName">-</strong>' in html
    assert '<span>实际填充策略</span><strong id="executedInfillPattern">-</strong>' in html
    assert "const patternExecution = result.infill_pattern_execution" in html
    assert "安全分层单向之字形" in html


def test_ui_preview_labels_the_exact_planning_width_used_for_rendering():
    html = _index_html()

    assert "按实际规划线宽显示（当前" in html
    assert "仅改变预览笔触宽度，不改变轨迹中心线或挤出倍率" in html
    assert "previewData?.line_widths?.resin" in html
    assert "planningLineWidthInput.addEventListener('input'" in html
    assert "updatePreviewLineWidthValue();" in html


def test_ui_offers_an_optional_extrusion_color_mapping():
    html = _index_html()

    assert 'id="showExtrusion" type="checkbox"' in html
    assert 'id="extrusionColorLegend"' in html
    assert "showExtrusionInput.checked" in html
    assert "extrusionColorForSegment" in html
    assert "绝对挤出量（E/mm）" in html
    assert "ABSOLUTE_EXTRUSION_COLOR_RANGE" in html
    assert "extrusionDensityRange(entries)" in html
    assert "extrusionDensityRange(entries.slice(0, visibleCount))" not in html


def test_ui_offers_a_visible_gray_blue_dashed_travel_layer():
    html = _index_html()

    assert 'id="showTravelPaths" type="checkbox" checked' in html
    assert "空移 Travel" in html
    assert "layer.travel_paths" in html
    assert "dash: [7, 5]" in html
    assert "ctx.setLineDash(batch.dash)" in html


def test_ui_preserves_prusa_raft_as_a_separate_preview_role():
    html = _index_html()

    assert 'id="showRaftPaths" type="checkbox" checked' in html
    assert "Prusa 筏层" in html
    assert "role === 'raft'" in html
    assert "if (role === 'raft') return '#7f5539';" in html


def test_ui_path_progress_uses_the_unified_motion_timeline():
    html = _index_html()

    assert "layer.motion_paths" in html
    assert "entry.kind === 'travel'" in html


def test_ui_preview_supports_filtered_ordered_progress_pan_zoom_and_rulers():
    html = _index_html()

    for label in (
        "所选路径进度",
        "外轮廓",
        "内轮廓",
        "树脂填充",
        "纤维路径",
        "打印范围",
        "X (mm)",
        "Y (mm)",
    ):
        assert label in html
    for interaction in (
        "selectedPrintEntries",
        "drawMeasurementGrid",
        "drawSurfaceMeasurementGrid",
        "drawSurfacePrintCenter",
        "打印平面网格",
        "打印中心",
        "niceGridStep",
        "addEventListener('wheel'",
        "addEventListener('pointerdown'",
        "addEventListener('pointermove'",
        "addEventListener('contextmenu'",
        "event.button",
        "viewerState.centerX",
        "viewerState.centerY",
    ):
        assert interaction in html
    assert "const isContour" not in html
    assert "pathIndex >= visiblePaths" not in html


def test_ui_preview_reuses_canvas_for_surface_3d_tool_direction():
    html = _index_html()

    for feature in (
        "geometry_mode === 'surface_3d'",
        "buildSurfaceViewport",
        "drawSurfaceReference",
        "drawPrintHeadModel",
        "kukaToolDirection",
        "kukaToolFrame",
        "/assets/printhead/printhead_interference_check.preview.json",
        "showDirectionLabel",
        "Math.min(window.devicePixelRatio || 1, 2)",
        "左键旋转；右键或中键平移",
    ):
        assert feature in html
    for removed_collision_feature in (
        "printHeadInterferenceAt",
        "segmentIntersectsBox",
        "drawPrintHeadBoxes",
        "collision_boxes",
        "printHeadClearanceAt",
        "clearance_cone",
    ):
        assert removed_collision_feature not in html

    assert "safety_clearance_mm" not in html
    assert "drawPrintHeadModel(ctx, point, viewport)" in html
    assert 'id="surfaceNpzCollisionButton"' not in html
    assert 'id="surfaceNpzCollisionResult"' in html
    assert "/check-surface-npz-collision" in html
    assert "minimum_sampled_clearance_mm" in html
    assert "coarse_sampling_pitch_mm" in html
    assert "refinement_sampling_pitch_mm" in html
    assert "conformal_lattice_external_source_npz" in html
    assert "共形格栅结构边预览不适用旧版峰值曲率碰撞检查" in html
    assert "导入曲面/共形 NPZ 预览" in html


def test_ui_surface_preview_can_overlay_prior_layers_and_always_labels_curvature():
    html = _index_html()

    assert 'id="showLayerOverlay" type="checkbox"' in html
    assert 'id="showLayerOverlay" type="checkbox" checked' not in html
    assert "showLayerOverlayInput.checked" in html
    assert "historicalOverlayEntries" in html
    assert "drawHistoricalOverlay(historicalOverlayEntries())" in html
    assert "const batches = new Map()" in html
    assert "requestAnimationFrame" in html
    assert "drawPreviewNow" in html
    assert "historicalPathStride" in html
    assert "Math.ceil(path.length / 240)" in html
    assert "the complete E-aware view is restored on release" in html
    assert "surfaceLayerCurvatureText" in html
    assert "drawSurfaceLayerCurvature(ctx, viewport, layer)" in html
    assert "κ min/avg/max" in html


def test_ui_can_play_the_selected_print_path_with_direction_markers():
    html = _index_html()

    assert 'id="playCurrentPath" type="button"' in html
    assert "播放当前路径" in html
    assert 'id="pathPlaybackRate" type="range" min="0" max="10"' in html
    assert 'value="1" aria-label="当前路径播放速率"' in html
    assert "PLAYBACK_MAX_SPEED_MM_PER_S = 8" in html
    assert "buildPathPlaybackTimeline" in html
    assert "drawPlaybackPathArrow" in html
    assert "buildPathPlaybackTimeline(entry.points, entry.extrusion)" in html
    assert "deltaE <= 1e-9 ? '#2563eb' : '#dc2626'" in html
    assert "drawPathDirectionMarkers" not in html
    assert "pathPlayback.running && pathPlayback.timeline" in html
    assert "stopPathPlayback();" in html
    # Travel is a physical nozzle motion: the selected Travel must be playable
    # and its final point must own the static surface print-head position.
    assert "if (entry.points?.length >= 2) return entry;" in html
    assert "const currentMotion = entries" in html
    assert "currentMotion.points[currentMotion.points.length - 1]" in html


def test_ui_remembers_the_last_surface_npz_preview_directory_when_supported():
    html = _index_html()

    assert "fetch('/choose-surface-npz-preview'" in html
    assert "applyMappedSurfacePreview(result.preview, result.file_name, result.collision_check_available === true)" in html
    assert "window.showOpenFilePicker" not in html


def test_main_ui_recognizes_rectangular_conformal_design_json_before_slicing():
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["150"],
            "part_width_mm": ["100"],
            "part_height_mm": ["10"],
            "layer_height_mm": ["0.5"],
            "wall_width_mm": ["4"],
            "base_cell_size_mm": ["8"],
            "surface_start_layer": ["3"],
        }
    )

    summary = _conformal_spec_ui_summary(
        json.dumps(config).encode("utf-8"), "design.json"
    )

    assert summary["file_name"] == "design.json"
    assert summary["part"]["mapping_reference_layer_count"] == 20
    assert summary["lattice"] == {
        "wall_width_mm": 4.0,
        "wall_bead_count": 2,
        "base_cell_size_mm": 8.0,
    }
    assert summary["fiber_reinforcement"] == {
        "enabled": False,
        "reserved": False,
        "path_generation": "not_configured",
        "after_resin_physical_layers": [],
    }
    html = _index_html()
    assert 'id="conformalSpecButton"' not in html
    assert 'id="conformalSpecInput"' in html
    assert 'id="conformalSliceButton"' in html
    assert "fetch('/inspect-conformal-spec'" in html
    assert "fetch('/conformal-slice'" in html
    assert 'id="conformalFiberFirstAfterResinLayer"' not in html
    assert 'id="conformalFiberLastAfterResinLayer"' not in html
    assert "曲面模式与平面模式采用统一的连续纤维铺设规则：首层仅打印树脂，从第 2 层树脂之后开始至倒数第 2 层树脂之后打印连续纤维，顶层仅打印树脂封顶" in html
    assert 'id="fiberJsonFile" name="fiberJsonFile" type="file" accept=".json,application/json">' in html
    assert "旧版纤维路径已停用" not in html


def test_surface_npz_picker_directory_is_persisted_in_local_ui_state(tmp_path):
    selected_directory = tmp_path / "mapped"
    selected_directory.mkdir()
    state_path = tmp_path / ".surface_preview_picker.json"

    _save_surface_preview_last_directory(state_path, selected_directory)

    assert _load_surface_preview_last_directory(state_path) == selected_directory


def test_surface_npz_picker_uses_a_native_dialog_without_launching_powershell():
    picker_source = inspect.getsource(_choose_mapped_surface_npz_file)

    assert "filedialog.askopenfilename" in picker_source
    assert '"powershell"' not in picker_source


def test_preview_simplification_keeps_contour_corners():
    points = [[0.0, 0.0, 0.5], [0.0, 20.0, 0.5]]
    points.extend([[float(x), 20.0, 0.5] for x in range(1, 202)])
    points.append([0.0, 0.0, 0.5])

    simplified = _simplify_preview_path(points, max_points=2000)

    assert [0.0, 20.0, 0.5] in simplified


def test_raft_infill_paths_are_clipped_to_geometry():
    geometry = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    config = SliceConfig(layer_height=1.0, line_width=1.0, infill_pattern="aligned_rectilinear")

    paths = _raft_zigzag_infill_paths(geometry, config, infill_density=100.0)

    assert len(paths) == 1
    assert paths[0].shape[0] > 2
    assert abs(_repeated_centerline_length(paths)) <= 1e-4
    assert all(geometry.buffer(0.2).covers(LineString(path[:, :2])) for path in paths)


def test_resin_path_connector_keeps_closed_paths_separate():
    geometry = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    closed = np.asarray(
        [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]],
        dtype=np.float32,
    )
    paths = _connect_resin_infill_paths(
        [
            closed,
            np.asarray([[1, 8], [19, 8]], dtype=np.float32),
            np.asarray([[19, 9], [1, 9]], dtype=np.float32),
        ],
        geometry,
        spacing=1.0,
        tolerance=1e-5,
    )

    assert any(np.array_equal(path, closed) for path in paths)
    assert any(path.shape[0] > 2 for path in paths if not np.array_equal(path, closed))


@pytest.mark.parametrize(("obstacle_distance", "expected_clear"), [(1.7, False), (1.8, True)])
def test_resin_connector_rejects_two_mm_near_miss(
    obstacle_distance: float,
    expected_clear: bool,
):
    connector = LineString([(0.0, 0.0), (2.0, 0.0)])
    path_lines = {
        0: LineString([(-1.0, 0.0), (0.0, 0.0)]),
        1: LineString([(2.0, 0.0), (3.0, 0.0)]),
        2: LineString([(0.5, obstacle_distance), (1.5, obstacle_distance)]),
    }

    is_clear = _centerline_connector_is_clear(
        connector,
        path_lines,
        {0: Point(0.0, 0.0), 1: Point(2.0, 0.0)},
        accepted=[],
        tolerance=1e-5,
        minimum_clearance=1.8,
    )

    assert is_clear is expected_clear


def test_smoothing_keeps_an_unsafe_fillet_as_one_continuous_path():
    path = np.asarray([[0, 0], [5, 0], [5, 5]], dtype=np.float32)
    narrow_safe_corridor = LineString(path).buffer(0.02, join_style="mitre")

    smoothed = _smooth_path_corners_into_paths(
        path,
        max_radius=2.0,
        angle_threshold_degrees=150.0,
        tolerance=1e-5,
        safe_geometry=narrow_safe_corridor,
        cut_fraction=0.35,
    )

    assert len(smoothed) == 1
    assert np.allclose(smoothed[0][0], path[0])
    assert np.allclose(smoothed[0][-1], path[-1])


def test_raft_layers_shift_part_layers_and_z():
    mesh = Mesh(_cube_triangles(size=10.0))
    config = SliceConfig(layer_height=5.0, line_width=1.0, infill_pattern="aligned_rectilinear")
    job = slice_mesh_to_job(mesh, config)

    z_shift = add_raft_to_job(
        job,
        mesh,
        config,
        [
            RaftLayerConfig(outward_offset=2.0, layer_height=0.3, infill_density=80),
            RaftLayerConfig(outward_offset=1.0, layer_height=0.2, infill_density=60),
        ],
        top_gap=0.4,
    )

    resin_groups = [group for group in job.material_paths if group.material == "R"]
    assert np.isclose(z_shift, 1.0)
    assert [group.layer_index for group in resin_groups[:4]] == [0, 1, 2, 3]
    assert np.isclose(resin_groups[0].paths[0][0, 2], 0.5)
    assert np.isclose(resin_groups[1].paths[0][0, 2], 1.0)
    assert np.isclose(resin_groups[2].paths[0][0, 2], 6.0)
    assert job.meta["raft"]["layer_count"] == 2
    assert job.meta["raft"]["top_gap"] == 0.0


def test_add_raft_rejects_non_two_layer_raft():
    mesh = Mesh(_cube_triangles(size=20.0))
    config = SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="concentric")
    job = slice_mesh_to_job(mesh, config)

    try:
        add_raft_to_job(
            job,
            mesh,
            config,
            [RaftLayerConfig(outward_offset=2.0)],
        )
    except ValueError as exc:
        assert "fixed at 2" in str(exc)
    else:
        raise AssertionError("expected non-two-layer raft to fail")


def test_two_raft_layers_use_fixed_zigzag_angles():
    mesh = Mesh(_cube_triangles(size=20.0))
    config = SliceConfig(layer_height=5.0, line_width=2.0, infill_pattern="concentric")
    job = slice_mesh_to_job(mesh, config)

    add_raft_to_job(
        job,
        mesh,
        config,
        [
            RaftLayerConfig(outward_offset=2.0, layer_height=0.5, infill_density=100),
            RaftLayerConfig(outward_offset=1.0, layer_height=0.5, infill_density=50),
        ],
        top_gap=0.2,
    )

    bottom_roles = job.meta["path_roles"]["R"]["0"]
    top_roles = job.meta["path_roles"]["R"]["1"]
    bottom_infill = _paths_with_role(job.material_paths[0].paths, bottom_roles, "infill")
    top_infill = _paths_with_role(job.material_paths[1].paths, top_roles, "infill")

    assert bottom_infill
    assert top_infill
    assert _has_infill_direction(bottom_infill, 90.0)
    assert _has_infill_direction(top_infill, 135.0)
    assert job.meta["raft"]["layers"][0]["infill_density"] == 100.0
    assert job.meta["raft"]["layers"][1]["infill_density"] == 100.0
    assert job.meta["raft"]["fixed_patterns"][0]["angle_degrees"] == 90.0
    assert job.meta["raft"]["fixed_patterns"][1]["angle_degrees"] == -45.0


def test_raft_infill_density_follows_part_infill_density():
    mesh = Mesh(_cube_triangles(size=20.0))
    config = SliceConfig(
        layer_height=5.0,
        line_width=2.0,
        infill_pattern="zigzag",
        infill_density=40.0,
    )
    job = slice_mesh_to_job(mesh, config)

    add_raft_to_job(
        job,
        mesh,
        config,
        [
            RaftLayerConfig(outward_offset=2.0, infill_density=100.0),
            RaftLayerConfig(outward_offset=1.0, infill_density=80.0),
        ],
    )

    assert job.meta["raft"]["layers"][0]["infill_density"] == 40.0
    assert job.meta["raft"]["layers"][1]["infill_density"] == 40.0


def test_raft_outward_offset_preserves_part_holes():
    outer = [(0, 0), (40, 0), (40, 30), (0, 30)]
    hole = list(Point(20, 15).buffer(4.0, resolution=32).exterior.coords)
    footprint = Polygon(outer, holes=[hole])
    reserved_voids = _raft_reserved_void_geometry(footprint, tolerance=1e-5)

    raft_geometry = _raft_geometry_for_layer(
        footprint,
        reserved_voids,
        outward_offset=5.0,
        tolerance=1e-5,
    )
    hole_polygon = Polygon(hole)

    assert not raft_geometry.intersects(hole_polygon.buffer(-0.05))


def test_raft_boundary_paths_respect_nozzle_width_at_true_voids():
    hole = list(Point(20, 15).buffer(4.0, resolution=32).exterior.coords)
    geometry = Polygon([(0, 0), (40, 0), (40, 30), (0, 30)], holes=[hole])

    paths, roles = _perimeter_paths_from_geometry(
        geometry,
        line_width=2.0,
        path_spacing=1.8,
        perimeter_count=2,
        tolerance=1e-5,
    )
    inner_paths = _paths_with_role(paths, roles, "inner_contour")
    hole_boundary = LineString(hole)

    assert len(inner_paths) >= 2
    assert np.isclose(min(LineString(path).distance(hole_boundary) for path in paths), 1.0, atol=0.05)


def test_raft_infill_does_not_cross_true_void_boundaries():
    hole = list(Point(20, 15).buffer(4.0, resolution=32).exterior.coords)
    geometry = Polygon([(0, 0), (40, 0), (40, 30), (0, 30)], holes=[hole])
    config = SliceConfig(layer_height=1.0, line_width=2.0, infill_overlap=10.0)

    hole_polygon = Polygon(hole)
    safe_geometry = _resin_infill_surface_geometry(geometry, config)

    paths = _raft_zigzag_infill_paths(
        safe_geometry,
        config,
        infill_density=100.0,
        angle_degrees=45.0,
    )

    assert paths
    for path in paths:
        line = LineString(path)
        assert (
            line.difference(
                safe_geometry.buffer(config.tolerance * 10.0, join_style="round")
            ).length
            <= 1e-4
        )
        assert not line.intersects(hole_polygon.buffer(config.line_width * 0.5))


def test_raft_zigzag_full_density_covers_boundary_without_retrace():
    geometry = Polygon([(0, 0), (30, 0), (30, 20), (0, 20)])
    config = SliceConfig(layer_height=1.0, line_width=2.0, infill_overlap=10.0)

    paths = _raft_zigzag_infill_paths(
        geometry.buffer(-config.line_width * 0.5, join_style="round"),
        config,
        infill_density=100.0,
        angle_degrees=45.0,
    )

    full_width_stroke = _round_bead_union(paths, config.line_width)

    assert 1 <= len(paths) <= 4
    assert all(LineString(path).is_simple for path in paths)
    assert full_width_stroke.intersection(geometry).area / geometry.area > 0.97
    assert _maximum_uncovered_void_diameter(
        geometry,
        full_width_stroke,
        edge_inset=0.3,
    ) <= 0.6
    assert abs(_repeated_centerline_length(paths)) <= 1e-4


def test_raft_zigzag_follows_hole_boundary_with_few_full_width_strokes():
    hole_polygon = Point(30, 20).buffer(7.0, resolution=32)
    geometry = Polygon(
        [(0, 0), (60, 0), (60, 40), (0, 40)],
        holes=[list(hole_polygon.exterior.coords)],
    )
    config = SliceConfig(
        layer_height=1.0,
        line_width=2.0,
        perimeter_count=2,
        infill_overlap=10.0,
    )
    safe_geometry = _resin_infill_surface_geometry(geometry, config)

    paths = _raft_zigzag_infill_paths(
        safe_geometry,
        config,
        infill_density=100.0,
        angle_degrees=0.0,
    )
    full_width_stroke = unary_union(
        [
            LineString(path).buffer(
                config.line_width * 0.5,
                cap_style="round",
                join_style="round",
            )
            for path in paths
        ]
    )

    assert 1 <= len(paths) <= 4
    assert all(LineString(path).is_simple for path in paths)
    assert abs(_repeated_centerline_length(paths)) <= 1e-4
    assert all(safe_geometry.buffer(1e-5).covers(LineString(path)) for path in paths)
    assert geometry.buffer(1e-5).covers(full_width_stroke)
    assert not full_width_stroke.intersects(hole_polygon)
    assert full_width_stroke.intersection(safe_geometry).area / safe_geometry.area > 0.995


def test_raft_zigzag_full_density_covers_printable_surface():
    hole = list(Point(28, 16).buffer(3.0, resolution=32).exterior.coords)
    geometry = Polygon([(0, 0), (60, 0), (60, 40), (0, 40)], holes=[hole])
    config = SliceConfig(layer_height=1.0, line_width=2.0, infill_overlap=10.0)
    safe_geometry = _resin_infill_surface_geometry(geometry, config)

    paths = _raft_zigzag_infill_paths(
        safe_geometry,
        config,
        infill_density=100.0,
        angle_degrees=45.0,
    )
    stroke_area = unary_union(
        [
            LineString(path[:, :2]).buffer(
                config.line_width * 0.5,
                cap_style="round",
                join_style="round",
            )
            for path in paths
        ]
    )

    assert paths
    assert stroke_area.intersection(safe_geometry).area / safe_geometry.area > 0.995


def test_raft_voids_include_openings_from_later_part_sections():
    part_projection = Polygon(
        [
            (0, 0),
            (50, 0),
            (50, 30),
            (34, 30),
            (34, 18),
            (16, 18),
            (16, 30),
            (0, 30),
        ]
    )
    opening = Polygon([(16, 18), (34, 18), (34, 35), (16, 35)])

    reserved_voids = _raft_reserved_void_geometry(part_projection, tolerance=1e-5)
    raft_geometry = _raft_geometry_for_layer(
        part_projection,
        reserved_voids,
        outward_offset=5.0,
        tolerance=1e-5,
    )

    assert reserved_voids.covers(
        Polygon([(16, 18), (34, 18), (34, 30), (16, 30)]).buffer(-0.05)
    )
    assert not raft_geometry.intersects(opening.buffer(-0.05))


def test_raft_opening_perimeters_keep_configured_spacing_through_outward_band():
    part_projection = Polygon(
        [
            (0, 0),
            (40, 0),
            (40, 30),
            (0, 30),
            (0, 20),
            (20, 20),
            (20, 10),
            (0, 10),
        ]
    )
    reserved_voids = _raft_reserved_void_geometry(part_projection, tolerance=1e-5)
    raft_geometry = _raft_geometry_for_layer(
        part_projection,
        reserved_voids,
        outward_offset=5.0,
        tolerance=1e-5,
    )

    paths, roles = _perimeter_paths_from_geometry(
        raft_geometry,
        line_width=2.0,
        path_spacing=1.8,
        perimeter_count=2,
        tolerance=1e-5,
    )
    outer_contour = LineString(_paths_with_role(paths, roles, "outer_contour")[0])
    inner_contour = LineString(_paths_with_role(paths, roles, "inner_contour")[0])

    assert not raft_geometry.intersects(
        Polygon([(-4.9, 10.05), (19.9, 10.05), (19.9, 19.95), (-4.9, 19.95)])
    )
    assert np.isclose(
        outer_contour.distance(Point(-2.0, 7.2)),
        1.8,
        atol=0.05,
    )
    assert inner_contour.distance(Point(-2.0, 7.2)) <= 0.05


def test_raft_reserved_voids_filter_degenerate_projection_fragments():
    part_projection = Polygon(
        [(0, 0), (30, 0), (30, 30), (0, 30)],
        holes=[
            [(10, 10), (10.2, 10), (10.2, 10.001), (10, 10.001)],
            [(14, 14), (18, 14), (18, 18), (14, 18)],
        ],
    )

    reserved_voids = _raft_reserved_void_geometry(part_projection, tolerance=1e-5)

    assert reserved_voids.area > 15.0
    assert reserved_voids.area < 17.0


def test_raft_lattice_density_changes_spacing():
    geometry = Polygon([(0, 0), (40, 0), (40, 40), (0, 40)])
    config = SliceConfig(layer_height=1.0, line_width=2.0, infill_overlap=10.0)

    dense = _raft_lattice_infill_paths(geometry, config, infill_density=100.0)
    sparse = _raft_lattice_infill_paths(geometry, config, infill_density=50.0)

    assert dense
    assert sparse
    assert _infill_total_length(dense) > _infill_total_length(sparse)


def test_raft_zigzag_infill_connectors_stay_inside_printable_geometry():
    outer = [(0, 0), (42, 0), (42, 20), (0, 20)]
    hole = list(Point(30, 10).buffer(3.0, quad_segs=32).exterior.coords)
    geometry = Polygon(outer, holes=[hole])
    config = SliceConfig(layer_height=1.0, line_width=2.0, infill_overlap=10.0)

    paths = _raft_zigzag_infill_paths(geometry, config, infill_density=100.0)

    assert paths
    safe_geometry = geometry.buffer(1e-4, join_style="round")
    for path in paths:
        for start, end in zip(path[:-1], path[1:]):
            segment = LineString([tuple(start[:2]), tuple(end[:2])])
            assert safe_geometry.covers(segment)


def test_normalize_job_xy_origin_moves_lower_left_to_zero():
    mesh = Mesh(_cube_triangles(size=10.0) - np.asarray([5.0, 2.0, 0.0], dtype=np.float32))
    job = slice_mesh_to_job(mesh, SliceConfig(layer_height=5.0, infill_pattern="none"))

    translation = normalize_job_xy_origin(job)
    all_points = np.vstack([path for group in job.material_paths for path in group.paths])

    assert np.allclose(all_points[:, :2].min(axis=0), [0.0, 0.0])
    assert np.isclose(all_points[:, 2].min(), 5.0)
    assert np.allclose(
        translation,
        [
            -job.meta["xy_origin_normalization"]["source_min_x"],
            -job.meta["xy_origin_normalization"]["source_min_y"],
        ],
    )
    assert job.meta["xy_origin_normalization"]["applied"] is True


def test_sinusoidal_curve_changes_path_z():
    mesh = Mesh(_cube_triangles(size=20.0))

    job = slice_mesh_to_job(
        mesh,
        SliceConfig(
            layer_height=5.0,
            curve_mode="sinusoidal",
            curve_amplitude=1.0,
            curve_period=20.0,
        ),
    )

    assert max(np.ptp(path[:, 2]) for path in job.material_paths[0].paths) > 0.5


def _square_contour(size: float, origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    x, y = origin
    return np.asarray(
        [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]],
        dtype=np.float32,
    )


def _cube_triangles(size: float) -> np.ndarray:
    v = np.asarray(
        [
            [0, 0, 0],
            [size, 0, 0],
            [size, size, 0],
            [0, size, 0],
            [0, 0, size],
            [size, 0, size],
            [size, size, size],
            [0, size, size],
        ],
        dtype=np.float32,
    )
    faces = [
        (0, 1, 2), (0, 2, 3),
        (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1),
        (1, 5, 6), (1, 6, 2),
        (2, 6, 7), (2, 7, 3),
        (3, 7, 4), (3, 4, 0),
    ]
    return np.asarray([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float32)


def _paths_with_role(paths: list[np.ndarray], roles: list[str], role: str) -> list[np.ndarray]:
    return [path for path, path_role in zip(paths, roles) if path_role == role]


def _round_bead_union(paths: list[np.ndarray], line_width: float):
    return unary_union(
        [
            LineString(path[:, :2]).buffer(
                line_width * 0.5,
                cap_style="round",
                join_style="round",
                quad_segs=32,
            )
            for path in paths
            if path.shape[0] >= 2
        ]
    )


def _maximum_uncovered_void_diameter(
    solid: Polygon,
    deposited,
    *,
    edge_inset: float,
) -> float:
    region = solid.buffer(-edge_inset, join_style="mitre")
    uncovered = region.difference(deposited)
    if uncovered.is_empty:
        return 0.0
    return float(maximum_inscribed_circle(uncovered, tolerance=0.01).length * 2.0)


def _infill_extra_dose_ratio(
    paths: list[np.ndarray],
    solid: Polygon,
    line_width: float,
) -> float:
    region = solid.buffer(-0.3, join_style="mitre")
    beads = [
        LineString(path[:, :2])
        .buffer(
            line_width * 0.5,
            cap_style="round",
            join_style="round",
            quad_segs=32,
        )
        .intersection(region)
        for path in paths
        if path.shape[0] >= 2
    ]
    if not beads:
        return 0.0
    return (sum(bead.area for bead in beads) - unary_union(beads).area) / solid.area


def _segment_bead_overlap_ratio(
    paths: list[np.ndarray],
    line_width: float,
) -> float:
    """Measure overlap per printed segment, including within one continuous path."""

    segment_beads = [
        LineString([start[:2], end[:2]]).buffer(
            line_width * 0.5,
            cap_style="flat",
            join_style="mitre",
            quad_segs=8,
        )
        for path in paths
        for start, end in zip(path[:-1], path[1:])
        if float(np.linalg.norm(end[:2] - start[:2])) > 1e-6
    ]
    total_area = sum(bead.area for bead in segment_beads)
    if total_area <= 0:
        return 0.0
    return (total_area - unary_union(segment_beads).area) / total_area


def _hatch_scan_level_gaps(
    paths: list[np.ndarray],
    angle_degrees: float,
    line_width: float,
) -> list[float]:
    radians = math.radians(angle_degrees)
    direction = np.asarray([math.cos(radians), math.sin(radians)], dtype=np.float64)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    minimum_segment_length = line_width * 1.5
    minimum_parallel_cosine = math.cos(math.radians(1.0))
    levels: list[float] = []
    for path in paths:
        for start, end in zip(path[:-1, :2], path[1:, :2]):
            delta = np.asarray(end - start, dtype=np.float64)
            length = float(np.linalg.norm(delta))
            if length < minimum_segment_length:
                continue
            if abs(float(np.dot(delta / length, direction))) < minimum_parallel_cosine:
                continue
            midpoint = (np.asarray(start, dtype=np.float64) + end) * 0.5
            levels.append(float(np.dot(midpoint, normal)))

    clustered: list[float] = []
    for level in sorted(levels):
        if not clustered or level - clustered[-1] > 0.02:
            clustered.append(level)
    return [
        upper - lower
        for lower, upper in zip(clustered[:-1], clustered[1:])
    ]


def _repeated_centerline_length(paths: list[np.ndarray]) -> float:
    lines = [LineString(path[:, :2]) for path in paths if path.shape[0] >= 2]
    return sum(line.length for line in lines) - unary_union(lines).length


def _minimum_nondegenerate_vertex_angle(
    path: np.ndarray,
    minimum_segment_length: float,
) -> float:
    """Return the sharpest continuous turn, looking across numerical micro-segments."""

    points = np.asarray(path[:, :2], dtype=np.float64)
    angles: list[float] = []
    for index in range(1, points.shape[0] - 1):
        previous_index = index - 1
        while (
            previous_index >= 0
            and float(np.linalg.norm(points[index] - points[previous_index]))
            < minimum_segment_length
        ):
            previous_index -= 1

        next_index = index + 1
        while (
            next_index < points.shape[0]
            and float(np.linalg.norm(points[next_index] - points[index]))
            < minimum_segment_length
        ):
            next_index += 1

        if previous_index < 0 or next_index >= points.shape[0]:
            continue
        incoming = points[previous_index] - points[index]
        outgoing = points[next_index] - points[index]
        incoming_length = float(np.linalg.norm(incoming))
        outgoing_length = float(np.linalg.norm(outgoing))
        if (
            incoming_length < minimum_segment_length
            or outgoing_length < minimum_segment_length
        ):
            continue
        cosine = float(
            np.clip(
                np.dot(incoming, outgoing) / (incoming_length * outgoing_length),
                -1.0,
                1.0,
            )
        )
        angles.append(math.degrees(math.acos(cosine)))
    return min(angles, default=180.0)


def _horizontal_scan_ys_for_paths(paths: list[np.ndarray]) -> list[float]:
    values = {
        round(y, 5)
        for path in paths
        for y in _horizontal_scan_ys(path)
    }
    return sorted(values)


def _diagonal_segment_sign(paths: list[np.ndarray]) -> float:
    products = [
        float(delta[0] * delta[1])
        for path in paths
        for delta in np.diff(path[:, :2], axis=0)
        if abs(float(delta[0])) > 1e-4 and abs(float(delta[1])) > 1e-4
    ]
    assert products
    return float(np.median(products))


def _horizontal_scan_ys(path: np.ndarray) -> list[float]:
    ys = []
    for index in range(path.shape[0] - 1):
        if np.isclose(path[index, 1], path[index + 1, 1]):
            ys.append(round(float(path[index, 1]), 6))
    return sorted(set(ys))


def _dominant_infill_angle(paths: list[np.ndarray]) -> int:
    counts: dict[int, int] = {}
    for path in paths:
        for delta in np.diff(path[:, :2], axis=0):
            length = float(np.linalg.norm(delta))
            if length <= 0.4:
                continue
            angle = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
            normalized = ((angle + 90.0) % 180.0) - 90.0
            if abs(normalized - 45.0) < 2.0:
                counts[45] = counts.get(45, 0) + 1
            elif abs(normalized + 45.0) < 2.0:
                counts[-45] = counts.get(-45, 0) + 1
    return max(counts, key=counts.get)


def _has_infill_direction(paths: list[np.ndarray], expected_angle: float) -> bool:
    for path in paths:
        for delta in np.diff(path[:, :2], axis=0):
            angle = math.degrees(math.atan2(float(delta[1]), float(delta[0]))) % 180.0
            if abs(angle - expected_angle) < 2.0:
                return True
    return False


def _path_has_non_adjacent_crossing(path: np.ndarray) -> bool:
    segments = [
        LineString([tuple(path[index, :2]), tuple(path[index + 1, :2])])
        for index in range(path.shape[0] - 1)
    ]
    for index, segment in enumerate(segments):
        for other_index, other in enumerate(segments[index + 1 :], start=index + 1):
            if abs(index - other_index) <= 1:
                continue
            intersection = segment.intersection(other)
            if intersection.is_empty:
                continue
            endpoint_union = (
                Point(tuple(path[index, :2])).buffer(1e-5)
                .union(Point(tuple(path[index + 1, :2])).buffer(1e-5))
                .union(Point(tuple(path[other_index, :2])).buffer(1e-5))
                .union(Point(tuple(path[other_index + 1, :2])).buffer(1e-5))
            )
            if not endpoint_union.covers(intersection):
                return True
    return False


def _circle_path(center: tuple[float, float], radius: float, point_count: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, point_count, endpoint=False)
    points = np.asarray(
        [
            [center[0] + np.cos(angle) * radius, center[1] + np.sin(angle) * radius]
            for angle in angles
        ],
        dtype=np.float32,
    )
    return np.vstack([points, points[0]])
