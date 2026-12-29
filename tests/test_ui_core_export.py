from pathlib import Path
from types import SimpleNamespace
import importlib
import io
import inspect
import json
import math
import zipfile

import numpy as np
import pytest

from kuka_slicer.slicer import SliceConfig
from kuka_slicer.ui_server import (
    _FINAL_CORE_PREVIEW_XYZ_TOLERANCE_MM,
    _SlicerUiHandler,
    _core_output_download_path,
    _core_preview_overlay_from_commands,
    _core_preview_xy_offset,
    _ensure_offline_planner_import_paths,
    _index_html,
    _load_core_print_params,
    _parse_core_process_params,
    _planning_mesh_for_gcode_source,
    _preview_payload_from_final_core_npz,
    _use_native_prusa_gcode_for_core,
    merge_fiber_paths_into_job,
)
from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths
from kuka_slicer.conformal_lattice.fiber_reinforcement import (
    ContinuousCourseFiberSettings,
    MixedWallFiberSettings,
    _primary_wall_mask,
    apply_continuous_course_fiber_strategy,
    apply_mixed_wall_fiber_strategy,
    derive_symmetric_curvature_fiber_interfaces,
)
import kuka_slicer.ui_server as ui_server
from kuka_slicer.conformal_lattice.path_bridge import ExtrusionVolumeModel
from kuka_slicer.conformal_lattice.pipeline import run_conformal_lattice_pipeline
from kuka_slicer.surface_preview.server import conformal_lattice_config_payload, planar_lattice_config_payload


def test_conformal_design_json_generates_core_output_without_source_npz_round_trip(tmp_path: Path):
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["10"],
            "part_width_mm": ["8"],
            "part_height_mm": ["1"],
            "layer_height_mm": ["0.5"],
            # Keep Δz_min >= 0.19 mm under 0.25 mm layer height so the 0.6 mm prepreg
            # fiber fits with positive net resin cross-section on all micro-segments.
            "amplitude_mm": ["0.06"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["3"],
            "surface_start_layer": ["0"],
            "samples_x": ["8"],
            "samples_y": ["8"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    progress: list[int] = []

    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.25"],
                "core_default_a": ["71"],
                "core_default_b": ["72"],
                "core_default_c": ["73"],
                "core_part_position_x": ["60"],
                "core_part_position_y": ["85"],
                "core_primeline_position_x": ["0"],
                "core_primeline_position_y": ["5"],
                "core_primeline_length": ["80"],
            },
            {"conformal_spec": ("small_design.json", json.dumps(config).encode("utf-8"))},
        ),
        progress_callback=lambda value, _message: progress.append(value),
    )

    # Fiber does not consume the 1 mm resin height budget.
    assert result["layers"] == 4
    assert result["effective_infill_pattern"] == "共形蜂窝连续路径"
    assert result["infill_pattern_execution"] == {"applied": True, "mode": "continuous_course_network_v1"}
    assert result["fiber_reinforcement"]["enabled"] is True
    assert result["fiber_reinforcement"]["reserved"] is False
    assert result["fiber_reinforcement"]["total_fiber_path_count"] > 0
    assert result["fiber_reinforcement"]["automatic_resin_z_raise"] is False
    assert result["nominal_final_height_mm"] == pytest.approx(1.0)
    assert any(layer["fiber_paths"] for layer in result["preview"]["layers"])
    assert result["preview"]["preview_source"] == "final_core_npz"
    assert result["preview"]["part_origin"] == pytest.approx([60.0, 85.0], abs=0.02)
    assert result["preview"]["primeline_origin"] == pytest.approx([0.0, 5.0])
    primeline_preview_paths = [
        entry["points"]
        for layer in result["preview"]["layers"]
        for entry in layer["motion_paths"]
        if entry.get("role") == "final_resin"
        and np.allclose(entry["points"][0][:2], [0.0, 5.0], atol=0.02)
        and np.allclose(entry["points"][-1][:2], [80.0, 5.0], atol=0.02)
    ]
    assert primeline_preview_paths
    primeline_points = np.asarray(primeline_preview_paths[0], dtype=float)
    np.testing.assert_allclose(
        primeline_points[[0, -1], :3],
        [[0.0, 5.0, primeline_points[0, 2]], [80.0, 5.0, primeline_points[0, 2]]],
        atol=0.02,
    )
    np.testing.assert_allclose(primeline_points[:, 1], 5.0, atol=0.02)
    preview_travels = [
        entry["points"]
        for layer in result["preview"]["layers"]
        for entry in layer["motion_paths"]
        if entry.get("role") == "travel" and len(entry.get("points", [])) >= 2
    ]
    assert any(
        np.allclose(path[0][:2], [0.0, 0.0], atol=0.02)
        and np.allclose(path[-1][:2], [0.0, 5.0], atol=0.02)
        for path in preview_travels
    )
    assert any(np.allclose(path[0][:2], [80.0, 5.0], atol=0.25) for path in preview_travels)
    assert result["preview"]["tool_orientation"]["available"] is True
    assert result["core_runtime"]["source"] == "workspace"
    assert result["core_runtime"]["cubic_sampler_fast_path"] is True
    assert result["workflow_timing"]["core_export_s"] >= 0.0
    assert result["workflow_timing"]["preview_s"] >= 0.0
    assert result["workflow_timing"]["total_s"] >= result["workflow_timing"]["core_export_s"]
    job_dir = tmp_path / result["download_url"].split("/")[-2]
    assert not (job_dir / "external_layer_paths_v1.npz").exists()
    assert not (job_dir / "conformal_lattice_geometry_v1.npz").exists()
    with np.load(job_dir / "conformal_lattice_core.npz", allow_pickle=False) as core:
        assert np.linalg.norm(np.column_stack((core["a"], core["b"], core["c"]))) > 1e-3
        assert "max_tcp_orientation_speed_deg_s" not in core.files
        manifest = json.loads(str(core["core_injection_manifest"].item()))
        assert manifest["format"] == "core_npz_local_injection_v2"
        assert manifest["injection_state"] == "base"
        assert manifest["offset_frame"] == "calibrated_flat_print_reference"
        assert manifest["offset_application"] == "per_sample_pose_rotated"
        assert manifest["base_parameters"]["tool_offset"] == [0.0, 0.0, 0.0]
        assert manifest["base_parameters"]["resin_z_print_compensation_mm"] == 0.0
        assert "max_tcp_orientation_speed_deg_s" not in json.dumps(manifest)
        print_job_manifest = json.loads(str(core["print_job_manifest"].item()))
        assert print_job_manifest == {
            "abc_convention": "KUKA_AZ_BY_CX",
            "abc_semantics": "relative_to_calibrated_flat_printing_pose",
            "cut_lift_frame": "world_z",
            "default_abc_policy": "fallback_only_never_override_xyzabc",
            "format": "kuka_print_job_v1",
            "global_z_compensation_frame": "world_z",
            "job_kind": "conformal_honeycomb",
            "pause_lift_frame": "world_z",
            "pose_mode": "surface_normal_xyzabc",
            "primeline_pose_mode": "flat_reference_abc_zero",
            "source_surface_sha256": config["source_surface"]["sha256"],
            "tool_change_safe_lift_frame": "world_z",
        }
        positive_path_ids = core["path_id"][core["path_id"] > 0]
        primeline_path_id = int(np.min(positive_path_ids))
        primeline = core["path_id"] == primeline_path_id
        np.testing.assert_array_equal(core["a"][primeline], 0.0)
        np.testing.assert_array_equal(core["b"][primeline], 0.0)
        np.testing.assert_array_equal(core["c"][primeline], 0.0)
        surface_rows = (core["path_id"] > primeline_path_id) & (core["event_flag"] == 0)
        surface_abc = np.column_stack(
            (core["a"][surface_rows], core["b"][surface_rows], core["c"][surface_rows])
        )
        assert np.max(np.abs(surface_abc)) > 1e-3
        assert not np.any(np.all(np.isclose(surface_abc, (71.0, 72.0, 73.0)), axis=1))
        primeline_rows = (
            (core["event_flag"] == 0)
            & (core["move_type"] == 1)
            & (np.abs(core["y"] - 5.0) < 0.02)
            & (core["x"] >= -0.02)
            & (core["x"] <= 80.02)
        )
        assert np.count_nonzero(primeline_rows) >= 2
        # Core may merge the Primeline with the following source path and
        # apply its cubic sampling at the junction.  The final NPZ therefore
        # need not contain an isolated row at x=0; verify the actual endpoint
        # and print-plane offset without imposing a synthetic straight line.
        assert float(np.max(core["y"][primeline_rows])) == pytest.approx(5.0, abs=0.02)
        assert float(np.max(core["x"][primeline_rows])) == pytest.approx(80.0, abs=0.25)
        # Authored conformal continuous paths preserve their exact source
        # polyline and therefore use PRINT rather than the generic spline-fit
        # representation. Both encodings are deposited motion.
        deposited = (
            (core["event_flag"] == 0)
            & np.isin(core["move_type"], [1, 3])
            & (core["path_id"] > primeline_path_id)
            & (core["tool_id"] == 2)
        )
        conformal_deposited = deposited & np.any(
            np.abs(np.column_stack((core["a"], core["b"], core["c"]))) > 1e-3,
            axis=1,
        )
        assert np.any(conformal_deposited)
    assert progress[-1] == 97


def test_main_ui_continuous_course_fiber_strategy_reaches_final_core_output(tmp_path: Path):
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["30"],
            "part_width_mm": ["20"],
            "part_height_mm": ["2"],
            "amplitude_mm": ["0.25"],
            "grip_end_length_mm": ["5"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["6"],
            "orientation_angle_deg": ["90"],
            "honeycomb_align_x": ["false"],
            "honeycomb_align_y": ["false"],
            "surface_start_layer": ["1"],
            "samples_x": ["12"],
            "samples_y": ["12"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path

    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "conformal_fiber_enabled": ["true"],
            },
            {"conformal_spec": ("mixed_wall.json", json.dumps(config).encode("utf-8"))},
        ),
    )

    report = result["fiber_reinforcement"]
    assert report["enabled"] is True
    assert report["mode"] == "continuous_course_network_v1"
    assert report["course_semantics"] == "every rectangle-clipped continuous-course fragment is an independent resin/F path with normal Core travel/cut boundaries"
    assert report["layer_interface_source"] == "flat_resin_interlayer_policy_v2"
    assert report["after_resin_physical_layers"] == [2, 3]
    assert report["resin_layer_indices"] == [1, 2]
    assert report["total_fiber_path_count"] > 0
    assert report["automatic_resin_z_raise"] is False
    assert result["nominal_final_height_mm"] == pytest.approx(2.0)
    job_dir = tmp_path / result["download_url"].split("/")[-2]
    with np.load(job_dir / "conformal_lattice_core.npz", allow_pickle=False) as core:
        assert core["x"].size > 0
    assert any(layer["fiber_paths"] for layer in result["preview"]["layers"])
    first_layer = next(layer for layer in result["preview"]["layers"] if layer["index"] == 0)
    second_layer = next(layer for layer in result["preview"]["layers"] if layer["index"] == 1)
    assert first_layer["fiber_paths"] == []
    deposit_roles = [
        path["role"]
        for path in second_layer["motion_paths"]
        if path["kind"] == "deposit"
    ]
    assert deposit_roles.index("final_resin") < deposit_roles.index("fiber")
    assert sum(
        len(layer["fiber_cut_events"])
        for layer in result["preview"]["layers"]
    ) == report["total_fiber_path_count"]


def test_production_continuous_courses_replace_only_legacy_honeycomb_on_full_rectangle():
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["150"],
            "part_width_mm": ["50"],
            "part_height_mm": ["10"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["6"],
            "surface_start_layer": ["1"],
            "samples_x": ["48"],
            "samples_y": ["24"],
        }
    )
    run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert run.path_graph is not None
    assert run.continuous_course_plan is not None
    assert len(run.continuous_course_plan.paths_xy) == 22
    assert run.continuous_course_plan.course_bounds_mm == pytest.approx((0.0, 0.0, 150.0, 50.0))
    assert run.continuous_course_plan.row_pitch_mm - np.sqrt(3.0) * 6.0 == pytest.approx(4.0)
    assert all(np.all(np.diff(path[:, 0]) >= -1e-9) for path in run.continuous_course_plan.paths_xy)
    source_job = run.path_graph.to_external_base_source_job()
    first, last = derive_symmetric_curvature_fiber_interfaces(run.layer_embedding)
    result = apply_continuous_course_fiber_strategy(
        source_job=source_job,
        graph=run.path_graph,
        course_paths_by_layer=run.continuous_course_paths_by_layer,
        settings=ContinuousCourseFiberSettings(True, first, last),
        fiber_layer_height_mm=0.2,
        fiber_e_per_mm=1.0,
    )

    assert result.paths_per_layer == 22
    first_layer_travel = next(group for group in source_job.travel_paths if group.layer_index == 0)
    resin = next(group for group in source_job.material_paths if group.material == "R" and group.layer_index == 0)
    assert len(first_layer_travel.paths) == len(resin.paths) - 1
    for route in first_layer_travel.paths:
        for start, end in zip(route, route[1:]):
            midpoint = (start[:2] + end[:2]) * 0.5
            assert not (1e-7 < midpoint[0] < 150.0 - 1e-7 and 1e-7 < midpoint[1] < 50.0 - 1e-7)
    roles = source_job.meta["path_roles"]["R"]["0"]
    assert "conformal_honeycomb_macro_partition" not in roles
    assert roles.count("conformal_continuous_course_fragment") == 22
    assert roles.count("conformal_outer_boundary") == 1
    assert "conformal_partition_wall" not in roles
    assert "conformal_grip_zigzag_x_one_stroke" not in roles
    resin = next(group for group in source_job.material_paths if group.material == "R" and group.layer_index == 0)
    courses = [path for path, role in zip(resin.paths, roles) if role == "conformal_continuous_course_fragment"]
    assert len(courses) == 22
    assert sum({round(float(path[0, 0]), 6), round(float(path[-1, 0]), 6)} == {0.0, 150.0} for path in courses) == 6
    assert all(any(np.isclose(point[0], x) for x in (0.0, 150.0))
               or any(np.isclose(point[1], y) for y in (0.0, 50.0))
               for path in courses for point in path[[0, -1]])
    assert all(abs(np.diff(path[:, 0])).max() > 0.0 for path in courses)
    selected_layer = result.resin_layer_indices[0]
    selected_roles = source_job.meta["path_roles"]["R"][str(selected_layer)]
    selected_resin = next(group for group in source_job.material_paths if group.material == "R" and group.layer_index == selected_layer)
    selected_courses = [path for path, role in zip(selected_resin.paths, selected_roles) if role == "conformal_continuous_course_fragment"]
    fiber = next(group for group in source_job.material_paths if group.material == "F" and group.layer_index == selected_layer)
    assert len(fiber.paths) == len(selected_courses) == 22
    resin_xy_keys = sorted(min(p[:, :2].tobytes(), p[::-1, :2].tobytes()) for p in selected_courses)
    fiber_xy_keys = sorted(min(p[:, :2].tobytes(), p[::-1, :2].tobytes()) for p in fiber.paths)
    assert fiber_xy_keys == resin_xy_keys


def test_height_guided_conformal_stack_hits_designer_height_with_and_without_fiber():
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["5"],
            "surface_start_layer": ["3"],
            "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
            "samples_x": ["21"],
            "samples_y": ["11"],
        }
    )
    fiber_run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        fiber_layer_height_mm=0.1,
        plan_for_continuous_fiber=True,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert fiber_run.path_graph is not None
    fiber_plan = fiber_run.layer_embedding.report["physical_stack_plan"]
    assert fiber_plan["resin_layer_count"] == 14
    assert fiber_plan["fiber_layer_count"] == 12
    assert fiber_plan["planned_final_height_mm"] == pytest.approx(7.0)
    assert fiber_plan["height_error_mm"] == pytest.approx(0.0)
    assert fiber_run.layer_embedding.report["surface_progress_basis"] == "physical_stack_z_mm"

    source_job = fiber_run.path_graph.to_external_base_source_job()
    source_job.meta["physical_stack_plan"] = dict(fiber_plan)
    first, last = derive_symmetric_curvature_fiber_interfaces(fiber_run.layer_embedding)
    result = apply_continuous_course_fiber_strategy(
        source_job=source_job,
        graph=fiber_run.path_graph,
        course_paths_by_layer=fiber_run.continuous_course_paths_by_layer,
        settings=ContinuousCourseFiberSettings(
            True,
            first,
            last,
            resin_z_preplanned_for_fiber=True,
            planned_resin_layer_indices=tuple(fiber_plan["fiber_layer_indices"]),
        ),
        fiber_layer_height_mm=0.1,
        fiber_e_per_mm=1.0,
    )
    assert result.nominal_final_height_mm == pytest.approx(7.0)
    assert result.report["automatic_resin_z_raise"] is False
    dynamic_report = result.report["dynamic_resin_extrusion"]
    assert dynamic_report["enabled"] is True
    assert dynamic_report["format"] == "conformal_dynamic_resin_true_volume_v3"
    assert dynamic_report["fiber_enabled"] is True
    assert dynamic_report["with_fiber_segment_count"] > 0
    assert dynamic_report["min_net_resin_height_mm"] > 0.0
    post_fiber = result.report["post_fiber_resin_extrusion_height"]
    assert post_fiber["enabled"] is True
    assert post_fiber["policy"] == "dynamic_local_layer_thickness_curvature_and_prepreg_volume_v3"
    assert post_fiber["affected_resin_layer_indices"] == list(range(2, 14))
    layer1_group = next(
        group for group in source_job.material_paths
        if group.material == "R" and group.layer_index == 1
    )
    assert layer1_group.extrusion is not None
    stadium_free_ratio = 1.0 - (1.0 - 0.25 * math.pi) * 0.5 / 2.0
    for path, profile in zip(layer1_group.paths, layer1_group.extrusion):
        length_mm = float(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).sum())
        total_e = float(profile[-1] - profile[0])
        assert stadium_free_ratio * length_mm - 1e-5 <= total_e <= length_mm + 1e-5
    for layer_index in (2, 11):
        resin_group = next(
            group for group in source_job.material_paths
            if group.material == "R" and group.layer_index == layer_index
        )
        roles = source_job.meta["path_roles"]["R"][str(layer_index)]
        assert resin_group.extrusion is not None
        for path, profile, role in zip(resin_group.paths, resin_group.extrusion, roles):
            length_mm = float(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).sum())
            total_e = float(profile[-1] - profile[0])
            assert total_e > 0.0
            if role == "conformal_continuous_course_fragment":
                # Fiber deduction lowers net resin extrusion relative to the old broken 1.2x boost.
                assert total_e < length_mm * 1.15
    # The job uses nozzle-exit/top-surface Z datum (layer 0 = 0.50 mm, layer 13 = 7.00 mm).
    assert max(float(path[:, 2].max()) for group in source_job.material_paths for path in group.paths) == pytest.approx(7.0)

    resin_only_run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        fiber_layer_height_mm=0.1,
        plan_for_continuous_fiber=False,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert resin_only_run.path_graph is not None
    resin_plan = resin_only_run.layer_embedding.report["physical_stack_plan"]
    assert resin_plan["fiber_layer_count"] == 0
    assert resin_plan["planned_final_height_mm"] == pytest.approx(7.0)
    resin_source_job = resin_only_run.path_graph.to_external_base_source_job()
    assert max(float(path[:, 2].max()) for group in resin_source_job.material_paths for path in group.paths) == pytest.approx(7.0)


def test_main_ui_height_guided_conformal_export_keeps_7mm_physical_extent(tmp_path: Path):
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["5"],
            "surface_start_layer": ["3"],
            "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
            "samples_x": ["21"],
            "samples_y": ["11"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "core_fiber_layer_height": ["0.1"],
                "conformal_fiber_enabled": ["true"],
            },
            {"conformal_spec": ("height_7mm.json", json.dumps(config).encode("utf-8"))},
        ),
    )

    assert result["layers"] == 14
    assert result["nominal_final_height_mm"] == pytest.approx(7.0)
    assert result["height_plan"]["fiber_layer_count"] == 12
    assert result["height_plan"]["planned_final_height_mm"] == pytest.approx(7.0)
    assert result["fiber_reinforcement"]["automatic_resin_z_raise"] is False
    job_dir = tmp_path / result["download_url"].split("/")[-2]
    with np.load(job_dir / "conformal_lattice_core.npz", allow_pickle=False) as core:
        resin_print = (
            (core["event_flag"] == 0)
            & (core["tool_id"] == 2)
            & (core["move_type"] == 1)
        )
        assert float(np.max(core["z"][resin_print])) == pytest.approx(7.0, abs=2e-3)


def test_main_ui_double_sine_without_fiber_ignores_old_height_override(tmp_path: Path):
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["5"],
            "surface_start_layer": ["3"],
            "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
            "samples_x": ["21"],
            "samples_y": ["11"],
        }
    )
    # An old saved export must not silently change the user's 7 mm target.
    reference_height = 7.95
    config["fiber_aware_resin_only_height_plan"] = {
        "format": "fiber_aware_resin_only_height_plan_v1",
        "fiber_enabled_reference_height_mm": reference_height,
    }
    run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        resin_only_reference_height_mm=float(reference_height),
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert len(run.layer_embedding.node_positions_xyz) == 14
    assert run.layer_embedding.report["physical_stack_plan"]["planned_final_height_mm"] == pytest.approx(7.0)
    # The authored JSON still defines where curvature starts: physical layers
    # one and two remain flat, and the third is the first curved layer.
    alpha = run.layer_embedding.report["alpha_by_layer"]
    assert alpha[1] == pytest.approx(0.0)
    assert alpha[2] > 0.0

    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "core_fiber_layer_height": ["0.1"],
                "conformal_fiber_enabled": ["false"],
            },
            {"conformal_spec": ("double_sine_height_7mm.json", json.dumps(config).encode("utf-8"))},
        ),
    )

    assert result["layers"] == 14
    assert result["nominal_final_height_mm"] == pytest.approx(7.0)
    assert result["height_plan"]["target_final_height_mm"] == pytest.approx(7.0)
    assert result["height_plan"]["planned_final_height_mm"] == pytest.approx(7.0)


def test_main_ui_planar_fiber_disabled_uses_requested_final_height(tmp_path: Path):
    config = planar_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["5"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "core_fiber_layer_height": ["0.1"],
                "conformal_fiber_enabled": ["false"],
            },
            {"conformal_spec": ("planar_height_7mm.json", json.dumps(config).encode("utf-8"))},
        ),
    )

    assert result["layers"] == 14
    assert result["nominal_final_height_mm"] == pytest.approx(7.0)
    assert result["fiber_reinforcement"]["enabled"] is False
    assert result["height_plan"] == {
        "target_final_height_mm": pytest.approx(7.0),
        "planned_final_height_mm": pytest.approx(7.0),
        "height_error_mm": pytest.approx(0.0),
        "resin_layer_count": 14,
        "resin_layer_height_mm": pytest.approx(0.5),
        "fiber_enabled": False,
        "fiber_layer_count": 0,
        "fiber_layer_indices": [],
        "resin_z_preplanned_for_fiber": False,
    }
    job_dir = tmp_path / result["download_url"].split("/")[-2]
    with np.load(job_dir / "planar_honeycomb_core.npz", allow_pickle=False) as core:
        resin_print = (
            (core["event_flag"] == 0)
            & (core["tool_id"] == 2)
            & (core["move_type"] == 1)
        )
        assert float(np.max(core["z"][resin_print])) == pytest.approx(7.0, abs=2e-3)


def test_main_ui_planar_fiber_enabled_keeps_resin_only_height_grid(tmp_path: Path):
    config = planar_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["7"],
            "specimen_variant": ["bending"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["5"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {
                "core_resin_layer_height": ["0.5"],
                "core_fiber_layer_height": ["0.1"],
                "conformal_fiber_enabled": ["true"],
            },
            {"conformal_spec": ("planar_height_7mm.json", json.dumps(config).encode("utf-8"))},
        ),
    )

    assert result["layers"] == 14
    assert result["nominal_final_height_mm"] == pytest.approx(7.0)
    assert result["height_plan"]["fiber_layer_count"] == 12
    assert result["fiber_reinforcement"]["automatic_resin_z_raise"] is False
    dyn = result["fiber_reinforcement"]["dynamic_resin_extrusion"]
    assert dyn["enabled"] is True
    assert dyn["format"] == "conformal_dynamic_resin_true_volume_v3"
    assert dyn["with_fiber_segment_count"] > 0
    expected_free_fiber_ratio = (
        2.0 * 0.5 - (1.0 - 0.25 * math.pi) * 0.5 * 0.5 - math.pi * 0.3 * 0.3
    ) / (2.0 * 0.5)
    assert dyn["min_applied_extrusion_ratio"] == pytest.approx(expected_free_fiber_ratio, abs=0.05)
    assert 0.90 < dyn["max_applied_extrusion_ratio"] <= 1.0


def test_bending_continuous_courses_and_fiber_use_the_full_rectangle_without_grips():
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["40"],
            "part_width_mm": ["20"],
            "part_height_mm": ["4"],
            "amplitude_mm": ["0.6"],
            "specimen_variant": ["bending"],
            # The bending export must ignore any stale tensile control value.
            "grip_end_length_mm": ["8"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["5"],
            "surface_start_layer": ["1"],
            "samples_x": ["21"],
            "samples_y": ["11"],
        }
    )
    run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert run.path_graph is not None
    assert run.continuous_course_plan is not None
    assert run.continuous_course_plan.course_bounds_mm == pytest.approx((0.0, 0.0, 40.0, 20.0))

    source_job = run.path_graph.to_external_base_source_job()
    first, last = derive_symmetric_curvature_fiber_interfaces(run.layer_embedding)
    result = apply_continuous_course_fiber_strategy(
        source_job=source_job,
        graph=run.path_graph,
        course_paths_by_layer=run.continuous_course_paths_by_layer,
        settings=ContinuousCourseFiberSettings(True, first, last),
        fiber_layer_height_mm=0.2,
        fiber_e_per_mm=1.0,
    )

    roles = source_job.meta["path_roles"]["R"]["0"]
    assert roles.count("conformal_outer_boundary") == 1
    assert "conformal_partition_wall" not in roles
    assert "conformal_grip_zigzag_x_one_stroke" not in roles
    resin = next(group for group in source_job.material_paths if group.material == "R" and group.layer_index == 0)
    resin_courses = [path for path, role in zip(resin.paths, roles) if role == "conformal_continuous_course_fragment"]
    assert resin_courses
    course_x = np.concatenate([path[:, 0] for path in resin_courses])
    assert np.min(course_x) == pytest.approx(0.0)
    assert np.max(course_x) == pytest.approx(40.0)
    selected_layer = result.resin_layer_indices[0]
    fiber = next(group for group in source_job.material_paths if group.material == "F" and group.layer_index == selected_layer)
    selected_resin = next(group for group in source_job.material_paths if group.material == "R" and group.layer_index == selected_layer)
    selected_roles = source_job.meta["path_roles"]["R"][str(selected_layer)]
    selected_courses = [path for path, role in zip(selected_resin.paths, selected_roles) if role == "conformal_continuous_course_fragment"]
    assert len(fiber.paths) == len(selected_courses)
    resin_xy_keys = sorted(min(p[:, :2].tobytes(), p[::-1, :2].tobytes()) for p in selected_courses)
    fiber_xy_keys = sorted(min(p[:, :2].tobytes(), p[::-1, :2].tobytes()) for p in fiber.paths)
    assert fiber_xy_keys == resin_xy_keys


def test_boundary_clipped_continuous_courses_are_retained_as_independent_paths():
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["160"],
            "part_width_mm": ["60"],
            "part_height_mm": ["10"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["10"],
            "surface_start_layer": ["1"],
            "samples_x": ["48"],
            "samples_y": ["24"],
        }
    )
    run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert run.path_graph is not None
    assert run.continuous_course_plan is not None
    assert len(run.continuous_course_plan.paths_xy) == 14
    assert all(np.all(path[:, 0] >= 0.0 - 1e-9) and np.all(path[:, 0] <= 160.0 + 1e-9) for path in run.continuous_course_plan.paths_xy)
    assert sum(np.isclose(path[:, 1], 0.0).any() for path in run.continuous_course_plan.paths_xy) == 5
    assert sum(np.isclose(path[:, 1], 60.0).any() for path in run.continuous_course_plan.paths_xy) == 5

    source_job = run.path_graph.to_external_base_source_job()
    first, last = derive_symmetric_curvature_fiber_interfaces(run.layer_embedding)
    result = apply_continuous_course_fiber_strategy(
        source_job=source_job,
        graph=run.path_graph,
        course_paths_by_layer=run.continuous_course_paths_by_layer,
        settings=ContinuousCourseFiberSettings(True, first, last),
        fiber_layer_height_mm=0.2,
        fiber_e_per_mm=1.0,
    )
    assert result.paths_per_layer == 14
    roles = source_job.meta["path_roles"]["R"]["0"]
    assert roles.count("conformal_continuous_course_fragment") == 14
    resin = next(group for group in source_job.material_paths if group.material == "R" and group.layer_index == 0)
    fiber = next(group for group in source_job.material_paths if group.material == "F" and group.layer_index == result.resin_layer_indices[0])
    resin_fragments = [path for path, role in zip(resin.paths, roles) if role == "conformal_continuous_course_fragment"]
    assert len(resin_fragments) == len(fiber.paths) == 14
    resin_xy_keys = sorted(min(p[:, :2].tobytes(), p[::-1, :2].tobytes()) for p in resin_fragments)
    fiber_xy_keys = sorted(min(p[:, :2].tobytes(), p[::-1, :2].tobytes()) for p in fiber.paths)
    assert fiber_xy_keys == resin_xy_keys


def test_x_fiber_strategy_accepts_default_vertical_wall_honeycomb():
    """Default 0° honeycomb uses inclined X-progressing zigzag chains."""

    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["30"],
            "part_width_mm": ["20"],
            "part_height_mm": ["2"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["6"],
            "orientation_angle_deg": ["0"],
            "honeycomb_align_x": ["false"],
            "honeycomb_align_y": ["false"],
            "surface_start_layer": ["1"],
            "samples_x": ["12"],
            "samples_y": ["12"],
        }
    )
    run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert run.path_graph is not None
    mask, selection = _primary_wall_mask(
        np.asarray(run.path_graph.layer_node_positions_xyz[0]),
        np.asarray(run.path_graph.edge_node_ids),
        0,
    )

    assert selection == "axis_progressing_zigzag_wall_chain"
    assert int(np.count_nonzero(mask)) > 0


def test_mixed_wall_chain_strategy_shares_complete_courses_between_resin_and_fiber():
    """Mapped triangle segments must never become independent F/R courses."""

    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["150"],
            "part_width_mm": ["50"],
            "part_height_mm": ["10"],
            "grip_end_length_mm": ["25"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["6"],
            "orientation_angle_deg": ["0"],
            "surface_start_layer": ["1"],
            "samples_x": ["48"],
            "samples_y": ["24"],
        }
    )
    run = run_conformal_lattice_pipeline(
        config,
        physical_layer_height_mm=0.5,
        extrusion=ExtrusionVolumeModel(1.0, 1.0),
    )
    assert run.path_graph is not None
    source_job = run.path_graph.to_external_source_job()
    first, last = derive_symmetric_curvature_fiber_interfaces(run.layer_embedding)
    result = apply_mixed_wall_fiber_strategy(
        source_job=source_job,
        graph=run.path_graph,
        settings=MixedWallFiberSettings(True, first, last),
        fiber_layer_height_mm=0.2,
        fiber_e_per_mm=1.0,
    )

    report = result.report
    assert report["mode"] == "uniform_mixed_wall_chain_v2"
    assert report["paths_per_fiber_layer"] < len(run.path_graph.edge_node_ids)
    assert report["resin_honeycomb_paths_per_layer"] == report["paths_per_fiber_layer"]
    selected_layer = result.resin_layer_indices[0]
    resin_group = next(group for group in source_job.material_paths if group.layer_index == selected_layer and group.material == "R")
    fiber_group = next(group for group in source_job.material_paths if group.layer_index == selected_layer and group.material == "F")
    resin_chain_paths = resin_group.paths[-len(fiber_group.paths):]
    assert len(fiber_group.paths) == report["paths_per_fiber_layer"]
    assert max(len(path) for path in fiber_group.paths) > 2
    for resin_path, fiber_path in zip(resin_chain_paths, fiber_group.paths):
        np.testing.assert_allclose(resin_path[:, :2], fiber_path[:, :2])
    assert source_job.travel_paths == []


def test_conformal_debug_export_is_opt_in_and_never_becomes_core_input(tmp_path: Path):
    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["10"],
            "part_width_mm": ["8"],
            "part_height_mm": ["1"],
            "layer_height_mm": ["0.5"],
            # Keep Δz_min >= 0.19 mm under 0.25 mm layer height so the 0.6 mm prepreg
            # fiber fits with positive net resin cross-section on all micro-segments.
            "amplitude_mm": ["0.06"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["3"],
            "surface_start_layer": ["0"],
            "samples_x": ["8"],
            "samples_y": ["8"],
        }
    )
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path

    result = handler._handle_conformal_slice(
        "",
        request_data=(
            {"core_resin_layer_height": ["0.25"], "conformal_debug_export": ["true"]},
            {"conformal_spec": ("small_design.json", json.dumps(config).encode("utf-8"))},
        ),
    )

    job_dir = tmp_path / result["download_url"].split("/")[-2]
    assert result["debug_filename"] == "conformal_lattice_debug.zip"
    assert result["debug_download_url"].endswith("/conformal_lattice_debug.zip")
    with zipfile.ZipFile(job_dir / result["debug_filename"]) as archive:
        assert set(archive.namelist()) == {
            "conformal_lattice_geometry_v1.npz",
            "external_layer_paths_v1.npz",
        }

    # The debug source NPZ remains a reference artifact only.  Its legacy
    # serialized route must nevertheless produce byte-identical trajectory
    # arrays to the production in-memory SourceJob route.
    _ensure_offline_planner_import_paths()
    process_params_module = importlib.import_module("external_npz_preprocessor.process_params")
    export_runner = importlib.import_module("external_npz_preprocessor.export_runner")
    legacy_core = job_dir / "legacy_debug_reference_core.npz"
    export_runner.convert_external_npz(
        job_dir / "external_layer_paths_v1.npz",
        legacy_core,
        _parse_core_process_params(
            {"core_resin_layer_height": ["0.25"], "conformal_debug_export": ["true"]},
            process_params_module,
        ),
        chunk_size=5_000_000,
    )
    with (
        np.load(job_dir / "conformal_lattice_core.npz", allow_pickle=False) as direct,
        np.load(legacy_core, allow_pickle=False) as serialized,
    ):
        assert direct.files == serialized.files
        for key in direct.files:
            assert direct[key].dtype == serialized[key].dtype
            assert direct[key].shape == serialized[key].shape
            assert direct[key].tobytes() == serialized[key].tobytes()


def test_core_download_keeps_single_part_npz_as_npz(tmp_path: Path):
    output = tmp_path / "part_core.npz"
    output.write_bytes(b"npz")

    assert _core_output_download_path(output) == output


def test_prusa_brim_one_stroke_uses_native_gcode_for_final_core_input():
    native_gcode = b"G1 X1 Y1 E1"
    standard_prusa = SliceConfig(slicing_kernel="prusa")
    one_stroke_prusa = SliceConfig(slicing_kernel="prusa", brim_one_stroke=True)

    assert _use_native_prusa_gcode_for_core(standard_prusa, native_gcode)
    assert _use_native_prusa_gcode_for_core(one_stroke_prusa, native_gcode)


def test_gcode_planning_mesh_uses_the_resolved_build_axis():
    from kuka_slicer.stl_io import Mesh

    raw = Mesh(np.asarray([[
        [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0],
    ]]))
    planning = _planning_mesh_for_gcode_source(raw, SliceConfig(build_axis="y"))

    np.testing.assert_array_equal(planning.triangles, raw.triangles[:, :, [0, 2, 1]])


def test_fiber_interpath_travels_are_included_in_the_source_preview_timeline():
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(0, "R", [np.asarray([[0.0, 0.0, 0.2], [1.0, 0.0, 0.2]])])
        ],
        meta={"motion_order": {"0": [{"kind": "deposit", "index": 0}]}},
    )
    fibers = {
        0: [
            [[0.0, 2.0, 0.3], [1.0, 2.0, 0.3]],
            [[3.0, 2.0, 0.3], [4.0, 2.0, 0.3]],
        ]
    }
    connector = np.asarray([[1.0, 2.0, 0.3], [1.0, 1.0, 0.3], [3.0, 2.0, 0.3]])

    merge_fiber_paths_into_job(job, fibers, {0: [connector]})

    assert job.travel_paths[0].paths == [connector]
    assert job.meta["motion_order"]["0"][-3:] == [
        {"kind": "fiber_deposit", "index": 0},
        {"kind": "fiber_travel", "index": 0},
        {"kind": "fiber_deposit", "index": 1},
    ]


def test_core_download_merges_split_parts_into_one_injectable_npz(tmp_path: Path):
    output = tmp_path / "part_core.npz"
    manifest = np.asarray('{"format":"core_npz_local_injection_v2"}')
    vocab = np.asarray([b"PRINT"])
    for index, values in enumerate((np.arange(2), np.arange(2, 4))):
        np.savez_compressed(
            tmp_path / f"part_core_part{index:04d}.npz",
            seq=values.astype(np.uint32),
            x=values.astype(np.float32),
            core_injection_manifest=manifest,
            move_type_vocab_keys=vocab,
        )

    merged = _core_output_download_path(output)

    assert merged == output
    with np.load(merged, allow_pickle=False) as data:
        assert "core_injection_manifest" in data.files
        assert data["seq"].tolist() == [0, 1, 2, 3]
        assert data["x"].tolist() == [0, 1, 2, 3]
        assert data["core_injection_manifest"].item() == manifest.item()
        assert data["move_type_vocab_keys"].tobytes() == vocab.tobytes()


def test_ui_uses_final_core_preview_and_exposes_core_export_progress():
    html = _index_html()
    handler_source = inspect.getsource(importlib.import_module("kuka_slicer.ui_server")._SlicerUiHandler._handle_slice)
    core_defaults = _load_core_print_params()

    assert "previewData = result.preview" in html
    assert "hasOrderedFiber" in html
    assert "points.length >= 1" in html
    assert "path.length === 1" in html
    assert "预览：最终导出 NPZ" in html
    assert "_preview_payload_from_core_source_job" not in handler_source
    assert "_planning_mesh_for_gcode_source(mesh, config)" in handler_source
    assert "_preview_payload_from_final_core_npz(" in handler_source
    assert "_core_preview_overlay_from_commands" not in handler_source
    assert "commands_callback=capture_core_preview" not in handler_source
    assert 'id="exportProgressBar"' in html
    assert '<div class="exportActionRow">' in html
    assert 'id="exportProgress" class="exportProgress"' in html
    assert '.exportProgress.visible { display: grid; }' in html
    assert html.index('id="exportProgress"') < html.index("<main>")
    assert 'id="exportProgressState"' in html
    assert "String(job.message || '等待处理任务')" in html
    assert "阶段进度不等同于剩余时间估算" in html
    assert "exportElapsedEl.textContent = '总用时 '" in html
    assert 'Core：仓库源码' not in html
    assert 'id="surfacePreviewButton"' not in html
    assert (
        html.index('id="coreProcessSettingsTopButton"')
        < html.index('id="sliceButton"')
        < html.index('id="conformalSliceButton"')
    )
    assert "slice-status?job_id=" in html
    assert 'id="coreDt" type="number" min="0.0001" step="0.0001" value="0.004"' in html
    assert 'id="coreMaxTcpOrientationSpeed"' in html
    assert "core_max_tcp_orientation_speed" in html
    assert "25 °/s 是离线 Core 的工程默认值" in html
    assert 'id="conformalFiberEnabled" type="checkbox" checked' in html
    assert '启用连续纤维路径' in html
    assert 'id="conformalFiberDoubleWallAxis"' not in html
    assert "conformal_fiber_double_wall_axis" not in html
    assert 'id="showFiberCutEvents" type="checkbox" checked' in html
    assert '纤维剪切点（CUT）' in html
    assert "path_id: rawEntry.path_id" in html
    assert "kuka.conformalContinuousCourseFiber.v2" in html
    assert "const firstFiberLayerPosition = layers.findIndex" in html
    assert "const hasPrimeline = Boolean(" in html
    assert "layerSlider.value = hasPrimeline" in html
    assert "containsFiber ? ' · 含纤维' : ''" in html
    assert 'id="showCoreTravelPaths"' in html
    assert 'id="showPrimeline"' not in html
    assert 'id="prusaRaftAutoContact"' in html
    assert 'id="prusaRaftContactLayerHeight"' in html
    assert 'id="prusaRaftContactLayerHeight" type="number" min="0.1" max="2" step="0.05" value="0.75"' in html
    assert 'id="prusaRaftContactDensity"' in html
    assert 'id="prusaRaftContactExtrusionWidth"' in html
    assert "drawOriginMarker" in html
    assert "打印平面 XY 网格 · mm" in html
    assert "previewData?.core_overlay?.sequence" in html
    assert ".filter((entry) => entry.role !== 'layer_lift')" in html
    assert 'id="coreResinFan"' not in html
    assert 'id="coreFiberFan"' not in html
    assert "coreMaterialColumns" in html
    assert "coreTravelPanel" in html
    assert 'id="coreNpzPreviewButton"' in html
    assert 'id="conformalDebugExportButton"' in html
    assert 'aria-pressed="false">调试导出：关' in html
    assert "formData.append('conformal_debug_export'" in html
    assert "'corePartPositionX', 'corePartPositionY'," in html
    assert "function coreFieldParamName(id)" in html
    assert "core_primeline_position_y" in html
    assert html.count("const name = coreFieldParamName(id);") == 2
    assert "drawPrimelineOffsetLabel" not in html
    assert "setInitialValue('corePartPositionX', core.start_x_mm ?? initialPrusaParams.prusa_start_x_mm)" in html
    assert "setInitialValue('corePartPositionY', core.start_y_mm ?? initialPrusaParams.prusa_start_y_mm)" in html
    assert 'id="conformalDebugDownload"' in html
    assert "/choose-core-npz-preview" in html
    assert "applyFinalCorePreview" in html
    assert 'id="paths"' not in html
    assert 'id="executedKernel"' not in html
    assert 'id="executedPlanningLineWidth"' not in html
    fiber_start = html.index('id="coreFiberStartAccel"')
    fiber_speed = html.index("<h5>打印速度</h5>", html.index("<h4>纤维</h4>"))
    assert fiber_start < fiber_speed
    assert f'"feed_mm_s": {core_defaults.fiber.feed_mm_s}' in html
    assert f'"temperature_c": {core_defaults.resin.temperature_c}' in html
    assert f'"prime_length_mm": {core_defaults.resin.prime_length_mm}' in html
    # The page reflects the active checked-in process preset rather than a
    # stale hard-coded placement.
    assert f'"start_x_mm": {_load_core_print_params().start_x_mm}' in html
    assert 'fetch(\'/ui-settings\'' in html
    assert "const adjustValue = (targetInput, direction) =>" in html
    assert 'className = \'magnitudeInputWrap\'' in html
    assert 'className = \'magnitudeSpinButton\'' in html
    assert "targetInput.dispatchEvent(new Event('input'" in html
    assert '.processBand .actions {\n      display: flex;' in html
    assert 'grid-column: 1 / -1;' in html
    assert 'flex-wrap: nowrap;' in html


def test_ui_exposes_live_core_worker_warmup_progress():
    html = _index_html()

    assert 'id="coreWarmup"' in html
    assert 'id="coreWarmupBar"' in html
    assert 'aria-label="Core worker 预热进度"' in html
    assert "fetch('/core-warmup-status'" in html
    assert "window.setTimeout(pollCoreWarmup, 250)" in html


def test_ui_local_core_preview_uses_final_npz_trajectory(tmp_path: Path, monkeypatch):
    output = tmp_path / "ordinary_core.npz"
    np.savez_compressed(
        output,
        x=np.asarray([1.0, 2.0]),
        y=np.asarray([3.0, 4.0]),
        z=np.asarray([0.5, 0.5]),
        tool_id=np.asarray([2, 2]),
        move_type=np.asarray([1, 1]),
        event_flag=np.asarray([0, 0]),
        layer_index=np.asarray([0, 0]),
        path_id=np.asarray([1, 1]),
        path_end_flag=np.asarray([0, 1]),
        move_type_vocab_keys=np.asarray(["PRINT"]),
        move_type_vocab_vals=np.asarray([1]),
    )
    monkeypatch.setattr("kuka_slicer.ui_server._choose_final_core_npz_file", lambda _: output)
    handler = object.__new__(_SlicerUiHandler)
    captured: dict[str, object] = {}
    handler._send_json = captured.update
    _SlicerUiHandler.core_preview_last_directory = None
    _SlicerUiHandler.core_preview_picker_state_path = None

    handler._choose_core_npz_preview()

    assert captured["ok"] is True
    assert captured["file_name"] == output.name
    assert captured["preview"]["preview_source"] == "final_core_npz"
    assert captured["preview"]["layers"][0]["resin_paths"][0]["points"] == [
        [1.0, 3.0, 0.5],
        [2.0, 4.0, 0.5],
    ]


def test_final_core_preview_loads_all_parts_when_selecting_one_part(tmp_path: Path):
    for index, x in enumerate((1.0, 2.0)):
        np.savez_compressed(
            tmp_path / f"ordinary_core_part{index:03d}.npz",
            x=np.asarray([x, x + 0.1]),
            y=np.asarray([0.0, 0.0]),
            z=np.asarray([0.5, 0.5]),
            tool_id=np.asarray([2, 2]),
            move_type=np.asarray([1, 1]),
            event_flag=np.asarray([0, 0]),
            layer_index=np.asarray([index, index]),
            path_id=np.asarray([1, 1]),
            path_end_flag=np.asarray([0, 1]),
            move_type_vocab_keys=np.asarray(["PRINT"]),
            move_type_vocab_vals=np.asarray([1]),
        )

    preview = _preview_payload_from_final_core_npz(
        tmp_path / "ordinary_core_part000.npz",
        SliceConfig(line_width=2.0),
    )

    assert [layer["index"] for layer in preview["layers"]] == [0, 1]


def test_final_core_preview_uses_final_rows_and_bounds_each_path(tmp_path: Path):
    output = tmp_path / "final_core.npz"
    dense_resin = np.column_stack((
        np.linspace(10.0, 20.0, 2_000),
        np.sin(np.linspace(0.0, 2.0, 2_000)),
        np.full(2_000, 0.4),
    ))
    travel = np.asarray([[20.0, 0.0, 0.4], [22.0, 2.0, 0.4]])
    event = np.asarray([[999.0, 999.0, 99.0]])
    points = np.vstack((dense_resin, travel, event))
    np.savez_compressed(
        output,
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        tool_id=np.asarray([2] * len(dense_resin) + [2, 2, 2]),
        move_type=np.asarray([1] * len(dense_resin) + [0, 0, 0]),
        event_flag=np.asarray([0] * (len(dense_resin) + 2) + [1]),
        layer_index=np.zeros(len(points), dtype=np.uint32),
        path_id=np.asarray([7] * len(dense_resin) + [8, 8, 0]),
        path_end_flag=np.asarray([0] * (len(dense_resin) - 1) + [1, 0, 1, 0]),
        move_type_vocab_keys=np.asarray(["TRAVEL", "PRINT"]),
        move_type_vocab_vals=np.asarray([0, 1]),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))
    layer = preview["layers"][0]
    resin = layer["resin_paths"][0]["points"]

    assert preview["preview_source"] == "final_core_npz"
    assert 2 < len(resin) < len(dense_resin)
    assert resin[0] == dense_resin[0].tolist()
    assert resin[-1] == dense_resin[-1].tolist()
    final_resin_points = {tuple(point) for point in dense_resin.tolist()}
    assert all(tuple(point) in final_resin_points for point in resin)
    simplified = np.asarray(resin)
    distances = []
    for point in dense_resin:
        segment_distances = []
        for start, end in zip(simplified, simplified[1:]):
            chord = end - start
            denominator = float(np.dot(chord, chord))
            fraction = 0.0 if denominator <= 1e-24 else float(
                np.clip(np.dot(point - start, chord) / denominator, 0.0, 1.0)
            )
            segment_distances.append(np.linalg.norm(point - (start + fraction * chord)))
        distances.append(min(segment_distances))
    assert max(distances) <= _FINAL_CORE_PREVIEW_XYZ_TOLERANCE_MM + 1e-12
    assert layer["travel_paths"] == [travel.tolist()]
    assert preview["bounds"]["max_x"] == 22.0
    assert preview["bounds"]["max_y"] == pytest.approx(2.0)


def test_final_core_preview_exposes_real_fiber_cut_event_coordinates(tmp_path: Path):
    output = tmp_path / "fiber_cut_core.npz"
    points = np.asarray([
        [1.0, 2.0, 0.6],
        [3.0, 4.0, 0.7],
        [3.0, 4.0, 0.7],
    ])
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        tool_id=np.asarray([1, 1, 1]),
        move_type=np.asarray([1, 1, 0]),
        event_flag=np.asarray([0, 0, 1], dtype=np.uint8),
        event_type=np.asarray([0, 0, 8], dtype=np.uint8),
        preview_layer_index=np.asarray([2, 2, 2], dtype=np.uint32),
        path_id=np.asarray([17, 17, 17], dtype=np.uint32),
        path_end_flag=np.asarray([0, 1, 0], dtype=np.uint8),
        move_type_vocab_keys=np.asarray(["TRAVEL", "PRINT"]),
        move_type_vocab_vals=np.asarray([0, 1], dtype=np.uint8),
        event_type_vocab_keys=np.asarray(["", "cut"]),
        event_type_vocab_vals=np.asarray([0, 8], dtype=np.uint8),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))
    layer = preview["layers"][0]

    assert layer["motion_paths"][0]["path_id"] == 17
    assert layer["fiber_cut_events"] == [{"point": [3.0, 4.0, 0.7], "path_id": 17}]
    assert preview["bounds"]["max_x"] == 3.0
    assert preview["bounds"]["max_y"] == 4.0


def test_final_core_preview_decimates_dense_resin_without_changing_npz(tmp_path: Path):
    output = tmp_path / "dense_final_core.npz"
    count = 16_003
    points = np.column_stack((
        np.arange(count, dtype=np.float64),
        np.zeros(count, dtype=np.float64),
        np.full(count, 0.5),
    ))
    extrusion = np.linspace(2.0, 4.0, count)
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2], e=extrusion,
        tool_id=np.full(count, 2),
        move_type=np.full(count, 1),
        event_flag=np.zeros(count, dtype=np.uint8),
        layer_index=np.zeros(count, dtype=np.uint32),
        path_id=np.full(count, 7),
        path_end_flag=np.r_[np.zeros(count - 1, dtype=np.uint8), 1],
        move_type_vocab_keys=np.asarray(["PRINT"]),
        move_type_vocab_vals=np.asarray([1]),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))

    resin_paths = preview["layers"][0]["resin_paths"]
    assert [len(path["points"]) for path in resin_paths] == [2]
    assert resin_paths[0]["points"] == points[[0, -1]].tolist()
    assert resin_paths[0]["extrusion"] == extrusion[[0, -1]].tolist()
    assert preview["preview_sampling"]["source_npz_row_count"] == count
    assert preview["preview_sampling"]["source_displayable_point_count"] == count
    assert preview["preview_sampling"]["display_point_count"] == 2
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["x"], points[:, 0])
        np.testing.assert_array_equal(data["e"], extrusion)


def test_final_core_preview_joins_adjacent_travel_paths_without_rewriting_points(tmp_path: Path):
    output = tmp_path / "adjacent_travel.npz"
    points = np.asarray([
        [0.0, 0.0, 0.5], [1.0, 0.0, 0.5],
        [1.0, 0.0, 0.5], [1.25, 0.5, 0.5], [2.0, 1.0, 0.5],
    ])
    a = np.asarray([0.0, 0.0, 5.0, 10.0, 15.0])
    b = np.asarray([0.0, 0.0, 1.0, 2.0, 3.0])
    c = np.asarray([0.0, 0.0, -1.0, -2.0, -3.0])
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        a=a, b=b, c=c,
        tool_id=np.asarray([2, 2, 2, 2, 2]),
        move_type=np.asarray([1, 1, 0, 0, 0]),
        event_flag=np.zeros(len(points), dtype=np.uint8),
        layer_index=np.zeros(len(points), dtype=np.uint32),
        path_id=np.asarray([1, 1, 2, 2, 3]),
        path_end_flag=np.asarray([0, 1, 0, 1, 1]),
        move_type_vocab_keys=np.asarray(["TRAVEL", "PRINT"]),
        move_type_vocab_vals=np.asarray([0, 1]),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))
    layer = preview["layers"][0]
    expected_travel = np.column_stack((points[2:], a[2:], b[2:], c[2:])).tolist()

    assert layer["travel_paths"] == [expected_travel]
    assert layer["motion_paths"][1]["points"] == expected_travel
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["x"], points[:, 0])
        np.testing.assert_array_equal(data["y"], points[:, 1])
        np.testing.assert_array_equal(data["z"], points[:, 2])
        np.testing.assert_array_equal(data["a"], a)
        np.testing.assert_array_equal(data["b"], b)
        np.testing.assert_array_equal(data["c"], c)


def test_final_core_preview_preserves_a_sharp_orientation_transition(tmp_path: Path):
    output = tmp_path / "orientation_corner.npz"
    points = np.column_stack((
        np.arange(6, dtype=np.float64),
        np.zeros(6, dtype=np.float64),
        np.full(6, 0.5),
    ))
    b = np.asarray([0.0, 0.0, 0.0, 30.0, 30.0, 30.0])
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        a=np.zeros(6), b=b, c=np.zeros(6),
        tool_id=np.full(6, 1),
        move_type=np.full(6, 1),
        event_flag=np.zeros(6, dtype=np.uint8),
        layer_index=np.zeros(6, dtype=np.uint32),
        path_id=np.full(6, 7),
        path_end_flag=np.r_[np.zeros(5, dtype=np.uint8), 1],
        move_type_vocab_keys=np.asarray(["PRINT"]),
        move_type_vocab_vals=np.asarray([1]),
    )

    preview = _preview_payload_from_final_core_npz(
        output, SliceConfig(line_width=2.0)
    )

    fiber = preview["layers"][0]["fiber_paths"][0]
    assert [2.0, 0.0, 0.5, 0.0, 0.0, 0.0] in fiber
    assert [3.0, 0.0, 0.5, 0.0, 30.0, 0.0] in fiber
    assert len(fiber) < len(points)
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["b"], b)


def test_final_core_preview_omits_stationary_print_process_rows_only(tmp_path: Path):
    output = tmp_path / "stationary_process.npz"
    spatial_points = np.asarray([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]])
    stationary_process_points = np.asarray([
        [1.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
    ])
    points = np.vstack((spatial_points, stationary_process_points))
    process_e = np.asarray([0.0, 0.5, 0.5, 10.0, 20.0])
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        e=process_e,
        seq=np.arange(len(points), dtype=np.int64),
        tool_id=np.full(len(points), 2),
        move_type=np.full(len(points), 1),
        event_flag=np.zeros(len(points), dtype=np.uint8),
        layer_index=np.zeros(len(points), dtype=np.uint32),
        path_id=np.asarray([1, 1, 2, 2, 2]),
        path_end_flag=np.asarray([0, 1, 0, 0, 1]),
        move_type_vocab_keys=np.asarray(["TRAVEL", "PRINT"]),
        move_type_vocab_vals=np.asarray([0, 1]),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))

    layer = preview["layers"][0]
    assert layer["resin_paths"] == [{
        "role": "final_resin",
        "points": spatial_points.tolist(),
        "extrusion": [0.0, 0.5],
    }]
    assert layer["motion_paths"][0]["extrusion"] == [0.0, 0.5]
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["e"], process_e)
        np.testing.assert_array_equal(data["seq"], np.arange(len(points)))


def test_final_core_preview_preserves_zero_e_connector_profile(tmp_path: Path):
    output = tmp_path / "zero_e_connector.npz"
    points = np.asarray([
        [0.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [2.0, 0.0, 0.5],
    ])
    extrusion = np.asarray([5.0, 5.0, 5.4])
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2], e=extrusion,
        tool_id=np.full(len(points), 2),
        move_type=np.full(len(points), 1),
        event_flag=np.zeros(len(points), dtype=np.uint8),
        layer_index=np.zeros(len(points), dtype=np.uint32),
        path_id=np.full(len(points), 1),
        path_end_flag=np.asarray([0, 0, 1]),
        move_type_vocab_keys=np.asarray(["PRINT"]),
        move_type_vocab_vals=np.asarray([1]),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))

    resin = preview["layers"][0]["resin_paths"][0]
    assert resin["points"] == points.tolist()
    assert resin["extrusion"] == extrusion.tolist()
    # The browser uses the equal first two E values to render this segment as
    # the gray-blue dashed, zero-extrusion connector rather than deposition.
    assert resin["extrusion"][1] - resin["extrusion"][0] == 0.0


def test_final_core_preview_preserves_fiber_zero_e_connector_profile(tmp_path: Path):
    output = tmp_path / "fiber_zero_e_connector.npz"
    points = np.asarray([
        [0.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [20.0, 10.0, 0.5],
        [21.0, 10.0, 0.5],
    ])
    extrusion = np.asarray([2.0, 2.4, 2.4, 2.8])
    np.savez_compressed(
        output,
        x=points[:, 0], y=points[:, 1], z=points[:, 2], e=extrusion,
        tool_id=np.full(len(points), 1),
        move_type=np.full(len(points), 1),
        event_flag=np.zeros(len(points), dtype=np.uint8),
        layer_index=np.zeros(len(points), dtype=np.uint32),
        path_id=np.full(len(points), 1),
        path_end_flag=np.asarray([0, 0, 0, 1]),
        move_type_vocab_keys=np.asarray(["PRINT"]),
        move_type_vocab_vals=np.asarray([1]),
    )

    preview = _preview_payload_from_final_core_npz(output, SliceConfig(line_width=2.0))

    fiber = preview["layers"][0]["motion_paths"][0]
    assert fiber["role"] == "fiber"
    assert fiber["points"] == points.tolist()
    assert fiber["extrusion"] == extrusion.tolist()
    assert fiber["extrusion"][2] - fiber["extrusion"][1] == 0.0


def test_core_cooling_is_always_enabled_without_ui_switches():
    _ensure_offline_planner_import_paths()
    module = importlib.import_module("external_npz_preprocessor.process_params")

    params = _parse_core_process_params(
        {"core_resin_fan": ["false"], "core_fiber_fan": ["false"]},
        module,
    )

    assert params.resin.fan_enabled is True
    assert params.fiber.fan_enabled is True


def test_main_ui_parses_tcp_orientation_speed_into_core_params():
    _ensure_offline_planner_import_paths()
    module = importlib.import_module("external_npz_preprocessor.process_params")

    params = _parse_core_process_params(
        {"core_max_tcp_orientation_speed": ["37.5"]},
        module,
    )

    assert params.max_tcp_orientation_speed_deg_s == pytest.approx(37.5)


def test_main_ui_parses_cut_delays_into_core_export_params():
    _ensure_offline_planner_import_paths()
    module = importlib.import_module("external_npz_preprocessor.process_params")

    params = _parse_core_process_params(
        {
            "core_cut_retract_delay": ["0.5"],
            "core_cut_travel_delay": ["1.25"],
        },
        module,
    )

    assert params.export.cut_retract_delay_s == pytest.approx(0.5)
    assert params.export.cut_travel_delay_s == pytest.approx(1.25)
    html = _index_html()
    assert 'id="coreCutRetractDelay"' in html
    assert 'id="coreCutTravelDelay"' in html
    assert "剪切完成到回抽延时" in html
    assert "回抽完成到横移延时" in html


def test_offline_slicer_always_exports_a_zero_offset_base_contract():
    _ensure_offline_planner_import_paths()
    module = importlib.import_module("external_npz_preprocessor.process_params")

    params = _parse_core_process_params(
        {
            "core_fiber_offset_x": ["9.0"],
            "core_fiber_offset_y": ["8.0"],
            "core_fiber_offset_z": ["7.0"],
            "core_resin_z_comp": ["-30.5"],
        },
        module,
    )

    assert params.export.fiber_x_print_compensation_mm == 0.0
    assert params.export.fiber_y_print_compensation_mm == 0.0
    assert params.export.fiber_z_print_compensation_mm == 0.0
    assert params.export.resin_z_print_compensation_mm == 0.0

    html = _index_html()
    assert "机器喷头偏置由上位机现场注入" in html
    assert 'id="coreFiberOffsetX"' not in html
    assert 'id="coreFiberOffsetY"' not in html
    assert 'id="coreFiberOffsetZ"' not in html
    assert 'id="coreResinZComp"' not in html


def test_core_placement_uses_integrated_prusa_start_xy():
    _ensure_offline_planner_import_paths()
    module = importlib.import_module("external_npz_preprocessor.process_params")

    params = _parse_core_process_params(
        {
            "prusa_start_x_mm": ["10"],
            "prusa_start_y_mm": ["10"],
        },
        module,
    )

    assert params.start_x_mm == 10.0
    assert params.start_y_mm == 10.0


def test_ui_settings_keep_new_core_part_position_over_stale_prusa_aliases(tmp_path, monkeypatch):
    _ensure_offline_planner_import_paths()
    import external_npz_preprocessor.param_config as param_config

    params_path = tmp_path / "print_params.json"
    prusa_path = tmp_path / "prusa_params.json"
    monkeypatch.setattr(ui_server, "_core_print_params_path", lambda: params_path)
    monkeypatch.setattr(ui_server, "_prusa_params_path", lambda: prusa_path)
    payload = json.dumps(
        {
            "core": {
                "core_part_position_x": "60",
                "core_part_position_y": "85",
            },
            # A stale hidden legacy Prusa form may still contain 10/10.
            "prusa": {"prusa_start_x_mm": "10", "prusa_start_y_mm": "10"},
        }
    ).encode("utf-8")
    handler = object.__new__(_SlicerUiHandler)
    handler.headers = {"Content-Length": str(len(payload))}
    handler.rfile = io.BytesIO(payload)
    handler._save_ui_settings()

    saved = param_config.load_print_params(params_path)
    assert saved.start_x_mm == pytest.approx(60.0)
    assert saved.start_y_mm == pytest.approx(85.0)


def test_core_preview_overlay_collapses_multi_segment_prusa_travel_for_ordering():
    point = lambda x: SimpleNamespace(x=x, y=0.0, z=0.5)
    commands = [
        SimpleNamespace(raw="external_npz_prusa_travel", type="TRAVEL", layer=0),
        SimpleNamespace(raw="external_npz_prusa_travel", type="TRAVEL", layer=0),
        SimpleNamespace(raw="external_npz_polyline", type="PRINT", subtype="RESIN_PRINT", layer=0),
        SimpleNamespace(
            raw="external_npz_travel",
            type="TRAVEL",
            layer=0,
            start_pos=point(10.0),
            pos=point(20.0),
        ),
        SimpleNamespace(raw="external_npz_polyline", type="PRINT", subtype="FIBER_PRINT", layer=0),
        SimpleNamespace(
            raw="external_npz_travel",
            type="TRAVEL",
            layer=0,
            start_pos=point(30.0),
            pos=point(40.0),
        ),
    ]

    sequence = _core_preview_overlay_from_commands(commands)["sequence"]

    assert [(item["role"], item["anchor"]) for item in sequence] == [
        ("core_travel", 2),
        ("core_travel", 3),
    ]


def test_core_preview_overlay_maps_core_coordinates_back_to_prusa_frame():
    point = lambda x, y: SimpleNamespace(x=x, y=y, z=0.5)
    commands = [
        SimpleNamespace(
            raw="external_npz_layer_lift",
            type="TRAVEL",
            layer=2,
            start_pos=point(92.605, 178.221),
            pos=point(92.605, 178.221),
        )
    ]

    overlay = _core_preview_overlay_from_commands(commands, xy_offset=(30.0, 10.0))

    assert overlay["layer_lift_paths"][0]["points"] == [
        [122.605, 188.221, 0.5],
        [122.605, 188.221, 0.5],
    ]


def test_core_preview_overlay_exposes_primeline_print_plane_offset():
    point = lambda x, y: SimpleNamespace(x=x, y=y, z=0.5)
    overlay = _core_preview_overlay_from_commands(
        [
            SimpleNamespace(
                raw="external_npz_primeline",
                type="PRINT",
                layer=0,
                start_pos=point(12.0, -7.0),
                pos=point(92.0, -7.0),
                control_points=[],
            )
        ]
    )

    assert overlay["primeline_origin"] == [12.0, -7.0]
    assert overlay["primeline_paths"][0]["points"] == [
        [12.0, -7.0, 0.5],
        [92.0, -7.0, 0.5],
    ]


def test_core_preview_xy_offset_uses_material_frame_minimum():
    job = SimpleNamespace(
        material_paths=[
            SimpleNamespace(paths=[[[30.0, 10.0, 0.5], [40.0, 20.0, 0.5]]])
        ]
    )
    core_params = SimpleNamespace(start_x_mm=0.0, start_y_mm=0.0)

    assert _core_preview_xy_offset(job, core_params) == (30.0, 10.0)


@pytest.mark.parametrize("with_extrusion", [False, True])
def test_final_preview_material_heights_use_raw_npz_and_exclude_nonprinting_moves(tmp_path, monkeypatch, with_extrusion):
    output = tmp_path / "heights.npz"
    # Six independent paths: resin, fiber, travel, zero-E connector,
    # stationary resin process, and a resin-only layer below the plane.
    heights = [.4, .404, .4, .5, .51, .5, 10., 20., 10.,
               30., 31., 30., 40., 40., 40., -2., -2., -2.]
    x = np.tile([0., 1., 2.], 6)
    x[12:15] = 0.
    fields = dict(
        x=x, y=np.zeros(18), z=heights,
        tool_id=np.repeat([2, 1, 2, 1, 2, 2], 3),
        move_type=np.repeat([1, 1, 0, 1 if with_extrusion else 0, 1, 1], 3),
        path_id=np.repeat(np.arange(6), 3),
        layer_index=np.repeat([0, 0, 0, 0, 0, 1], 3),
    )
    if with_extrusion:
        fields["e"] = [0., 1., 2., 0., 1., 2., 2., 2., 2.,
                       2., 2., 2., 0., 1., 2., 0., 1., 2.]
    np.savez(output, **fields)
    # Force display simplification to drop the interior extrema. Height
    # statistics must still use the final NPZ samples, not the displayed ones.
    monkeypatch.setattr(ui_server, "_error_bounded_preview_indices",
                        lambda points, **kwargs: np.array([0, len(points)-1]))
    preview = _preview_payload_from_final_core_npz(output, SliceConfig())
    assert preview["layers"][0]["material_z_bounds_mm"] == {
        "resin": [.4, .404], "fiber": [.5, .51],
    }
    assert preview["layers"][1]["material_z_bounds_mm"] == {"resin": [-2., -2.]}


def test_fast_error_bounded_preview_indices_respects_tolerance_and_anchors():
    # Build a dense 4,800-point curve with straight segments, sinusoidal arcs,
    # and sharp direction reversals.
    t = np.linspace(0.0, 20.0, 4800, dtype=np.float64)
    x = np.where(t < 10.0, t * 10.0, 200.0 - t * 10.0)
    y = np.where((t >= 4.0) & (t <= 16.0), 3.0 * np.sin((t - 4.0) * 1.5), 0.0)
    z = 0.5 + 0.02 * t
    pts = np.column_stack((x, y, z))

    tol = 0.05
    mandatory = [0, 1200, 2400, 4799]
    kept = ui_server._error_bounded_preview_indices(
        pts,
        xyz_tolerance_mm=tol,
        mandatory_indices=mandatory,
    )

    assert kept[0] == 0
    assert kept[-1] == len(pts) - 1
    assert np.all(np.diff(kept) > 0)
    for m in mandatory:
        assert m in kept
    assert len(kept) < len(pts) // 4

    # Verify strict Euclidean deviation bound for EVERY original point.
    max_err = 0.0
    for a, b in zip(kept[:-1], kept[1:]):
        if b - a <= 1:
            continue
        p0 = pts[a]
        p1 = pts[b]
        v = p1 - p0
        seg_len_sq = float(np.dot(v, v))
        mid = pts[a + 1 : b]
        w = mid - p0
        if seg_len_sq <= 1e-18:
            d = np.linalg.norm(w, axis=1)
        else:
            proj = np.clip((w @ v) / seg_len_sq, 0.0, 1.0)
            closest = p0 + np.outer(proj, v)
            d = np.linalg.norm(mid - closest, axis=1)
        max_err = max(max_err, float(np.max(d)))
    assert max_err <= tol + 1e-12


def test_core_ui_exposes_cut_retract_ratio_and_hides_non_cut_fiber_prime_retract():
    html = _index_html()
    assert 'id="coreCutRetractRatio"' in html
    assert 'id="coreFiberPrimeLength"' not in html
    assert 'id="coreFiberRetractLength"' not in html
    assert 'id="coreFiberRetractOverride"' not in html

    _ensure_offline_planner_import_paths()
    process_params_mod = importlib.import_module("external_npz_preprocessor.process_params")
    default_params = _parse_core_process_params({}, process_params_mod)
    assert default_params.export.cut_retract_ratio == pytest.approx(0.5)
    custom_params = _parse_core_process_params(
        {"core_cut_retract_ratio": ["0.35"]}, process_params_mod
    )
    assert custom_params.export.cut_retract_ratio == pytest.approx(0.35)
    with pytest.raises(ValueError):
        _parse_core_process_params({"core_cut_retract_ratio": ["-0.1"]}, process_params_mod)


def test_preview_npz_rejects_non_core_npz_with_chinese_prompt(tmp_path: Path, monkeypatch):
    bad_npz = tmp_path / "source_only.npz"
    np.savez_compressed(
        bad_npz,
        points=np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
    )
    monkeypatch.setattr("kuka_slicer.ui_server._choose_final_core_npz_file", lambda _: bad_npz)
    handler = object.__new__(_SlicerUiHandler)
    _SlicerUiHandler.core_preview_last_directory = None
    _SlicerUiHandler.core_preview_picker_state_path = None
    with pytest.raises(ValueError, match="请导入core处理后的npz"):
        handler._choose_core_npz_preview()


def test_header_compact_status_single_preview_download_and_endpoints():
    html = _index_html()
    assert 'id="surfaceNpzPreviewButton"' not in html
    assert 'id="coreNpzPreviewButton" class="surfaceToolButton" type="button"' in html
    assert ">导入NPZ进行预览</button>" in html
    assert "文件与检查" not in html
    assert 'id="download" class="download downloadTopBtn" aria-disabled="true" tabindex="-1"' in html
    assert html.index('id="coreProcessSettingsTopButton"') < html.index('id="download"')
    assert 'id="showPathEndpoints" type="checkbox" checked' in html
    assert "--header-title-size" in html
    assert "function drawPathEndpoints(" in html
    assert html.index('id="coreWarmup"') < html.index('id="coreNpzPreviewButton"')


def test_core_ui_exposes_and_parses_fiber_corner_outer_arc_compensation():
    html = _index_html()
    for field_id in (
        "coreFiberCornerOuterArcCompensation",
        "coreFiberCornerCapExtrusionRate",
        "coreFiberCornerEffectiveHalfWidth",
        "coreFiberCornerStraightRadius",
        "coreFiberCornerFullRadius",
        "coreFiberCornerMaxExtrusionScale",
        "coreFiberCornerCurvatureWindow",
    ):
        assert f'id="{field_id}"' in html

    _ensure_offline_planner_import_paths()
    process_params_mod = importlib.import_module("external_npz_preprocessor.process_params")
    default_params = _parse_core_process_params({}, process_params_mod)
    assert default_params.fiber.corner_outer_arc_compensation_enabled is False
    assert default_params.fiber.corner_effective_half_width_mm == pytest.approx(0.5)
    assert default_params.fiber.corner_straight_radius_mm == pytest.approx(15.0)
    assert default_params.fiber.corner_full_radius_mm == pytest.approx(8.0)
    assert default_params.fiber.corner_max_extrusion_scale == pytest.approx(1.25)
    assert default_params.fiber.corner_curvature_window_mm == pytest.approx(1.5)
    assert default_params.fiber.corner_cap_extrusion_rate is True

    custom_params = _parse_core_process_params(
        {
            "core_fiber_corner_outer_arc_compensation": ["true"],
            "core_fiber_corner_effective_half_width": ["0.75"],
            "core_fiber_corner_straight_radius": ["18"],
            "core_fiber_corner_full_radius": ["7"],
            "core_fiber_corner_max_extrusion_scale": ["1.3"],
            "core_fiber_corner_curvature_window": ["1.4"],
            "core_fiber_corner_cap_extrusion_rate": ["false"],
        },
        process_params_mod,
    )
    assert custom_params.fiber.corner_outer_arc_compensation_enabled is True
    assert custom_params.fiber.corner_effective_half_width_mm == pytest.approx(0.75)
    assert custom_params.fiber.corner_straight_radius_mm == pytest.approx(18.0)
    assert custom_params.fiber.corner_full_radius_mm == pytest.approx(7.0)
    assert custom_params.fiber.corner_max_extrusion_scale == pytest.approx(1.3)
    assert custom_params.fiber.corner_curvature_window_mm == pytest.approx(1.4)
    assert custom_params.fiber.corner_cap_extrusion_rate is False

    with pytest.raises(ValueError, match="corner_radius_mm"):
        _parse_core_process_params(
            {
                "core_fiber_corner_outer_arc_compensation": ["true"],
                "core_fiber_corner_straight_radius": ["5"],
                "core_fiber_corner_full_radius": ["10"],
            },
            process_params_mod,
        )


def test_main_ui_honeycomb_defaults_and_physical_start_layer_semantics():
    from kuka_slicer.conformal_lattice.material_estimate import estimate_material
    from kuka_slicer.ui_server import _build_conformal_design_preview_payload

    html = _index_html()
    assert "out.surface_start_layer_semantics = 'first_nonzero_curvature_physical';" in html
    assert "part_height_mm: '7'" in html
    assert "base_cell_size_mm: '10'" in html
    assert "continuous_course_phase: 'centered'" in html
    assert "bending_span_preview_mm: '70'" in html
    assert "double_wall_overlap_enabled: true" in html
    assert "resin_staggered_seam_enabled: true, resin_staggered_seam_offset_mm: '0.50'" in html
    assert "已回退为默认可用参数" not in html

    default_params = {
        "part_length_mm": ["150"],
        "part_width_mm": ["60"],
        "part_height_mm": ["7"],
        "base_cell_size_mm": ["10"],
        "continuous_course_phase": ["centered"],
        "bending_span_preview_mm": ["70"],
        "bending_span_mm": ["70"],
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
        "surface_start_layer": ["2"],
        "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
        "transition_step_count": ["6"],
        "transition_step_policy": ["auto_to_midplane"],
        "layer_transition": ["linear"],
        "samples_x": ["49"],
        "samples_y": ["49"],
        "boundary_mode": ["clip"],
        "wall_width_mm": ["2"],
        "specimen_variant": ["bending"],
    }
    config = conformal_lattice_config_payload(default_params)
    est = estimate_material(config, fiber_enabled=True)
    assert est["R"]["layer_count"] == 14
    assert est["F"]["layer_count"] == 12
    assert est["R"]["volume_mm3"] > 0.0
    assert est["F"]["feed_mm"] > 0.0

    preview = _build_conformal_design_preview_payload(default_params, fiber_enabled=True)
    assert preview["summary"]["final_height_mm"] == pytest.approx(7.0)
    assert preview["summary"]["double_wall_overlap_enabled"] is True
    assert preview["summary"]["resin_staggered_seam_enabled"] is True
    assert preview["summary"]["resin_staggered_seam_offset_mm"] == pytest.approx(0.5)


def test_v8_tilted_surface_fiber_cut_lifts_strictly_along_world_plus_z(tmp_path: Path):
    """V8: On a tilted curved surface (non-zero B/C angles at fiber end), actual exported CUT
    lift rows keep X/Y constant, raise world Z by exact cut_lift_mm, and return attitude to flat."""
    _ensure_offline_planner_import_paths()
    from path_processing_core.npz_exporter import export_npz
    from path_processing_core.types import MCommand, MoveCommand, Position

    cut_lift_mm = 12.0
    # Tilted fiber print stroke ending at (10, 5, 4.0) with tilted B=18 deg, C=-12 deg.
    p0 = Position(0.0, 5.0, 2.0, 0.0, 18.0, -12.0)
    p1 = Position(10.0, 5.0, 4.0, 0.0, 18.0, -12.0)
    cmds = [
        MoveCommand(
            type="PRINT",
            cmd="G1",
            start_pos=p0,
            pos=p1,
            e_val=1.0,
            delta_e=1.0,
            feedrate=600.0,
            line=1,
            layer=1,
            subtype="FIBER_PRINT",
            raw="external_npz_print_source",
        ),
        MCommand(
            type="M_COMMAND",
            code="CUT",
            params={"P": 1.0},
            line=2,
            layer=1,
            subtype="FIBER_PRINT",
            raw="external_npz_cut",
            tool=0,
        ),
    ]
    out_npz = tmp_path / "tilted_cut.npz"
    export_npz(
        cmds,
        str(out_npz),
        dt=0.004,
        initial_tool_id=1,
        cut_lift_mm=cut_lift_mm,
        cut_retract_ratio=0.5,
        cut_retract_delay_s=0.0,
        cut_travel_delay_s=0.0,
        external_npz_cut_absolute_e=True,
    )
    with np.load(out_npz, allow_pickle=False) as d:
        role_keys = [k.decode("utf-8") if isinstance(k, (bytes, bytearray)) else str(k) for k in d["core_injection_role_vocab_keys"]]
        role_vals = [int(v) for v in d["core_injection_role_vocab_vals"]]
        role_map = dict(zip(role_keys, role_vals))
        cut_action_mask = (d["core_injection_role"] == role_map["cut_action"]) & (d["event_flag"] == 0) & (d["move_type"] == 0)
        assert int(np.count_nonzero(cut_action_mask)) > 10
        cx = d["x"][cut_action_mask].astype(np.float64)
        cy = d["y"][cut_action_mask].astype(np.float64)
        cz = d["z"][cut_action_mask].astype(np.float64)
        cb = d["b"][cut_action_mask].astype(np.float64)
        cc = d["c"][cut_action_mask].astype(np.float64)

        # World +Z vertical lift: X and Y remain fixed at (10.0, 5.0) throughout the lift!
        np.testing.assert_allclose(cx, 10.0, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(cy, 5.0, rtol=0.0, atol=1e-4)
        assert float(cz[0]) == pytest.approx(4.0, abs=1e-3)
        assert float(cz[-1]) == pytest.approx(4.0 + cut_lift_mm, abs=1e-3)
        assert np.all(np.diff(cz) >= -1e-5)
        # Attitude transitions from tilted (18, -12) back to flat (0, 0).
        assert abs(float(cb[0]) - 18.0) < 0.5
        assert abs(float(cc[0]) - (-12.0)) < 0.5
        assert abs(float(cb[-1])) < 1e-3
        assert abs(float(cc[-1])) < 1e-3


def test_material_estimate_cache_normalizes_fiber_defaults_and_coalesces_inflight(monkeypatch):
    """Cache key normalizes omitted vs explicit default fiber dimensions and coalesces
    concurrent identical calls via single-flight without recomputing dynamic extrusion."""
    import threading
    import time
    import kuka_slicer.conformal_lattice.material_estimate as me

    with me._estimate_cache_lock:
        me._estimate_cache.clear()

    config = conformal_lattice_config_payload(
        {
            "part_length_mm": ["24"],
            "part_width_mm": ["18"],
            "part_height_mm": ["2"],
            "layer_height_mm": ["0.5"],
            "amplitude_mm": ["0.15"],
            "wall_width_mm": ["2"],
            "base_cell_size_mm": ["6"],
            "surface_start_layer": ["0"],
            "samples_x": ["10"],
            "samples_y": ["8"],
        }
    )
    call_count = 0
    orig_compute = me._compute_fast_estimate

    def _counting_compute(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        time.sleep(0.08)
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(me, "_compute_fast_estimate", _counting_compute)

    # Concurrent calls: one omits fiber dims (None), the other supplies explicit defaults.
    results: list[dict | None] = [None, None]
    errors: list[BaseException] = []

    def _worker_a():
        try:
            results[0] = me.estimate_material(config, fiber_enabled=True)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _worker_b():
        try:
            results[1] = me.estimate_material(
                config,
                fiber_enabled=True,
                fiber_line_width_mm=1.5,
                fiber_filament_diameter_mm=0.6,
                fiber_layer_height_mm=0.1,
                fiber_pair_clearance_mm=0.1,
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_worker_a)
    t2 = threading.Thread(target=_worker_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors
    assert call_count == 1
    assert results[0] == results[1]
    assert me.get_cached_material_estimate(config, fiber_enabled=True) == results[0]


def test_conformal_design_preview_defer_estimate_returns_geometry_without_blocking(monkeypatch):
    """defer_estimate=True skips cold dynamic extrusion, hydrates immediately when warm,
    and still renders 3D preview geometry on extreme overcapacity parameters."""
    import kuka_slicer.conformal_lattice.material_estimate as me
    from kuka_slicer.ui_server import _build_conformal_design_preview_payload

    with me._estimate_cache_lock:
        me._estimate_cache.clear()

    params = {
        "part_length_mm": ["24"],
        "part_width_mm": ["18"],
        "part_height_mm": ["2"],
        "layer_height_mm": ["0.5"],
        "amplitude_mm": ["0.15"],
        "wall_width_mm": ["2"],
        "base_cell_size_mm": ["6"],
        "surface_start_layer": ["0"],
        "samples_x": ["10"],
        "samples_y": ["8"],
    }

    def _forbid_cold_estimate(*args, **kwargs):
        raise AssertionError("defer_estimate=True must not block on cold estimate_material")

    monkeypatch.setattr(me, "estimate_material", _forbid_cold_estimate)
    cold_preview = _build_conformal_design_preview_payload(
        params, fiber_enabled=True, defer_estimate=True
    )
    assert cold_preview["material_estimate_deferred"] is True
    assert cold_preview["material_estimate"] is None
    assert cold_preview["summary"]["design_kind"] == "conformal"
    assert cold_preview["summary"]["final_height_mm"] == pytest.approx(2.0)
    assert len(cold_preview["preview"]["layers"]) > 0

    # Once warm in cache, defer_estimate=True returns the cached estimate immediately.
    monkeypatch.undo()
    config = conformal_lattice_config_payload(params)
    warm_est = me.estimate_material(config, fiber_enabled=True)
    monkeypatch.setattr(me, "estimate_material", _forbid_cold_estimate)
    warm_preview = _build_conformal_design_preview_payload(
        params, fiber_enabled=True, defer_estimate=True
    )
    assert warm_preview["material_estimate_deferred"] is False
    assert warm_preview["material_estimate"] == warm_est

    # Extreme thin/steep parameters that would raise overcapacity during dynamic extrusion
    # still render 3D preview cleanly when defer_estimate=True.
    overcap_params = {
        **params,
        "layer_height_mm": ["0.25"],
        "amplitude_mm": ["0.45"],
        "wall_width_mm": ["2"],
    }
    overcap_preview = _build_conformal_design_preview_payload(
        overcap_params, fiber_enabled=True, defer_estimate=True
    )
    assert overcap_preview["material_estimate_deferred"] is True
    assert len(overcap_preview["preview"]["layers"]) > 0


