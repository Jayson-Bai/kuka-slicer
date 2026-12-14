import numpy as np
import pytest

from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths, write_external_source_npz
from kuka_slicer.extrusion_compensator import compensate_extrusion
from kuka_slicer.surface_mapper.contracts import read_source_npz


def _source(tmp_path):
    output = tmp_path / "flat.npz"
    write_external_source_npz(
        ExternalSourceJob(
            material_paths=[
                MaterialPaths(
                    0,
                    "R",
                    [
                        np.asarray(
                            [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [2.0, 0.0, 0.5]],
                            dtype=np.float64,
                        ),
                        np.asarray(
                            [[4.0, 0.0, 0.5], [5.0, 0.0, 0.5]],
                            dtype=np.float64,
                        ),
                    ],
                    extrusion=[
                        np.asarray([4.0, 5.0, 7.0]),
                        np.asarray([10.0, 10.0]),
                    ],
                )
            ]
        ),
        output,
    )
    return read_source_npz(output.read_bytes())


def _curved_from(flat):
    arrays = {key: value.copy() for key, value in flat.arrays.items()}
    path = arrays["layer_0000_R"]
    for path_index in range(path.shape[0]):
        point_count = int(np.isfinite(path[path_index, :, 0]).sum())
        path[path_index, :point_count, 2] += np.arange(point_count, dtype=np.float64)
    return type(flat)(arrays=arrays, meta={"surface_mapping": {}}, source_name="curved.npz")


def test_compensator_replaces_existing_cumulative_e_by_3d_arc_length(tmp_path):
    flat = _source(tmp_path)
    result = compensate_extrusion(flat, _curved_from(flat))

    compensated = result.source.arrays["layer_0000_R_E"]
    assert compensated.shape == flat.arrays["layer_0000_R_E"].shape
    assert compensated[0, :3] == pytest.approx([4.0, 4.0 + np.sqrt(2.0), 4.0 + 3.0 * np.sqrt(2.0)])
    # The second path has a zero E increment and is intentionally not scaled.
    assert compensated[1, :2] == pytest.approx([10.0, 10.0])
    assert np.isnan(compensated[1, 2])
    assert result.replaced_arrays == ("layer_0000_R_E",)
    assert result.positive_segment_count == 2
    assert result.source.meta["surface_mapping"]["extrusion"] == "arc_length_ratio_compensated"
    assert result.source.meta["extrusion_compensation"]["format"] == "arc_length_ratio_v1"


def test_compensator_keeps_no_e_inputs_without_creating_an_e_array(tmp_path):
    output = tmp_path / "without_e.npz"
    write_external_source_npz(
        ExternalSourceJob(
            material_paths=[
                MaterialPaths(0, "R", [np.asarray([[0, 0, 0.5], [1, 0, 0.5]])])
            ]
        ),
        output,
    )
    flat = read_source_npz(output.read_bytes())
    result = compensate_extrusion(flat, _curved_from(flat))

    assert not any(key.endswith("_E") for key in result.source.arrays)
    assert result.replaced_arrays == ()


def test_compensator_rejects_a_pair_with_changed_xy_or_padding(tmp_path):
    flat = _source(tmp_path)
    curved = _curved_from(flat)
    curved.arrays["layer_0000_R"][0, 1, 0] += 0.1

    with pytest.raises(ValueError, match="differ in XY"):
        compensate_extrusion(flat, curved)


def test_compensator_rejects_a_pair_with_different_e_array_keys(tmp_path):
    flat = _source(tmp_path)
    curved = _curved_from(flat)
    del curved.arrays["layer_0000_R_E"]

    with pytest.raises(ValueError, match="same extrusion array keys"):
        compensate_extrusion(flat, curved)


def test_local_thickness_compensation_scales_resin_conserves_volume_and_keeps_fiber_arc_length(
    tmp_path,
):
    from kuka_slicer.surface_mapper import (
        LayerProgression,
        SurfaceMappingPlan,
        load_surface_target,
        map_source_job,
    )

    target = load_surface_target(
        {
            "format": "graded_surface_v1",
            "units": "mm",
            "coordinate_system": {"plane": "XY", "build_axis": "Z", "origin": "stl_xy_min"},
            "domain": {"source": {"file_name": "beam.stl", "sha256": "s", "xy_bounds_mm": [0, 0, 30, 130]}},
            "surface": {
                "type": "double_sine_product",
                "curvature_x_enabled": False,
                "curvature_y_enabled": True,
                "amplitude_mm": 1.2,
                "wavelength_x_mm": 60.0,
                "wavelength_y_mm": 86.666667,
                "phase_x_rad": 0.0,
                "phase_y_rad": float(np.pi),
                "z_reference_mm": 0.0,
            },
        }
    )
    # 11 layers like Experiment 3; each resin layer has 2 segments: trough (y~21.67) and crest (y~65.0),
    # separated by a zero-E connector that must remain strictly zero.
    y_trough = 86.666667 * 0.25
    y_crest = 86.666667 * 0.75
    material_paths = []
    for layer in range(11):
        z = (layer + 1) * 0.5
        material_paths.append(
            MaterialPaths(
                layer,
                "R",
                [
                    np.asarray(
                        [
                            [15.0, y_trough - 0.5, z],
                            [15.0, y_trough + 0.5, z],
                            [15.0, y_crest - 0.5, z],
                            [15.0, y_crest + 0.5, z],
                        ],
                        dtype=np.float64,
                    )
                ],
                extrusion=[np.asarray([0.0, 1.0, 1.0, 2.0], dtype=np.float64)],
            )
        )
    # Add one fiber path on layer 3 to confirm fiber stays on 3-D arc length (not dz/h_flat).
    material_paths.append(
        MaterialPaths(
            3,
            "F",
            [np.asarray([[15.0, y_crest - 0.5, 2.1], [15.0, y_crest + 0.5, 2.1]], dtype=np.float64)],
            extrusion=[np.asarray([0.0, 1.0], dtype=np.float64)],
        )
    )
    src_path = tmp_path / "flat_beam.npz"
    write_external_source_npz(
        ExternalSourceJob(material_paths=material_paths, meta={"source_model": {"sha256": "s"}}),
        src_path,
    )
    flat = read_source_npz(src_path.read_bytes())
    plan = SurfaceMappingPlan(LayerProgression(0, 10))
    from kuka_slicer.surface_mapper.sampling import SurfaceSamplingConfig

    plan = SurfaceMappingPlan(LayerProgression(0, 10), sampling=SurfaceSamplingConfig(None))
    mapped = map_source_job(flat, target, plan)
    res = compensate_extrusion(
        mapped.flat_source,
        mapped.source,
        target=target,
        alpha_by_layer=mapped.alpha_by_layer,
    )

    assert res.mode == "local_layer_thickness_v1"
    assert res.clamped_segment_count == 0
    assert res.source.meta["surface_mapping"]["extrusion"] == "local_layer_thickness_compensated"
    assert res.source.meta["core_processing"] == {
        "source_e_profile_mode": "piecewise_preserve_v1",
        "zero_e_connector_semantics": "print_context_constant_e",
    }
    # Layer 3 (alpha 0.352 -> 0.648, d_alpha = 0.296): trough dz = 0.1448 (0.2896x), crest dz = 0.8552 (1.7104x).
    l3_e = res.source.arrays["layer_0003_R_E"][0]
    assert (l3_e[1] - l3_e[0]) == pytest.approx(0.2896, rel=1e-3)
    assert (l3_e[2] - l3_e[1]) == pytest.approx(0.0, abs=1e-12)  # zero-E connector preserved
    assert (l3_e[3] - l3_e[2]) == pytest.approx(1.7104, rel=1e-3)
    # Fiber on layer 3 at crest has slope ~0, so arc-length ratio is ~1.0 (NOT 1.7104!).
    f3_e = res.source.arrays["layer_0003_F_E"][0]
    assert (f3_e[1] - f3_e[0]) == pytest.approx(1.0, abs=1e-3)
    # Exact column-wise volume conservation across all 11 layers at both trough and crest.
    trough_sum = sum(
        float(res.source.arrays[f"layer_{l:04d}_R_E"][0, 1] - res.source.arrays[f"layer_{l:04d}_R_E"][0, 0])
        for l in range(11)
    )
    crest_sum = sum(
        float(res.source.arrays[f"layer_{l:04d}_R_E"][0, 3] - res.source.arrays[f"layer_{l:04d}_R_E"][0, 2])
        for l in range(11)
    )
    assert trough_sum == pytest.approx(11.0, rel=1e-6)
    assert crest_sum == pytest.approx(11.0, rel=1e-6)


def test_local_thickness_compensation_clamps_extreme_ratios_and_reports_count(tmp_path):
    from kuka_slicer.surface_mapper import (
        LayerProgression,
        SurfaceMappingPlan,
        SurfaceSamplingConfig,
        load_surface_target,
        map_source_job,
    )

    target = load_surface_target(
        {
            "format": "graded_surface_v1",
            "units": "mm",
            "coordinate_system": {"plane": "XY", "build_axis": "Z", "origin": "stl_xy_min"},
            "domain": {"source": {"file_name": "p.stl", "sha256": "p", "xy_bounds_mm": [0, 0, 10, 10]}},
            "surface": {
                "type": "double_sine_product",
                "amplitude_mm": 1.0,
                "wavelength_x_mm": 20.0,
                "wavelength_y_mm": 20.0,
                "phase_x_rad": 0.0,
                "phase_y_rad": 0.0,
                "z_reference_mm": 0.0,
            },
        }
    )
    src_path = tmp_path / "steep.npz"
    write_external_source_npz(
        ExternalSourceJob(
            material_paths=[
                MaterialPaths(0, "R", [np.asarray([[4.5, 5.0, 0.5], [5.5, 5.0, 0.5]])], extrusion=[np.asarray([0.0, 1.0])]),
                MaterialPaths(1, "R", [np.asarray([[4.5, 5.0, 1.0], [5.5, 5.0, 1.0]])], extrusion=[np.asarray([0.0, 1.0])]),
                MaterialPaths(2, "R", [np.asarray([[4.5, 5.0, 1.5], [5.5, 5.0, 1.5]])], extrusion=[np.asarray([0.0, 1.0])]),
            ],
            meta={"source_model": {"sha256": "p"}},
        ),
        src_path,
    )
    flat = read_source_npz(src_path.read_bytes())
    mapped = map_source_job(flat, target, SurfaceMappingPlan(LayerProgression(0, 2), SurfaceSamplingConfig(None)))
    # L1 raw ratio = (0.5 + 1.0) / 0.5 = 3.0 -> clamped to 2.0; L2 raw ratio = (0.5 - 1.0) / 0.5 = -1.0 -> clamped to 0.25.
    res = compensate_extrusion(
        mapped.flat_source,
        mapped.source,
        target=target,
        alpha_by_layer=mapped.alpha_by_layer,
        min_thickness_ratio=0.25,
        max_thickness_ratio=2.0,
    )
    assert res.clamped_segment_count == 2
    assert res.source.arrays["layer_0001_R_E"][0, 1] == pytest.approx(2.0)
    assert res.source.arrays["layer_0002_R_E"][0, 1] == pytest.approx(0.25)
