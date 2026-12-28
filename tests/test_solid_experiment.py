"""Solid double-sine experiment geometry, source-job, and Core handoff contract."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kuka_slicer.conformal_lattice.contracts import double_sine_source_sha256
from kuka_slicer.conformal_lattice.solid_experiment import (
    SOLID_EXPERIMENT_FORMAT,
    build_solid_experiment_source_job,
    load_solid_experiment_spec,
    resin_layer_alphas,
)
from kuka_slicer.external_npz import external_source_job_to_core_source_job
from kuka_slicer.surface_preview.model import DoubleSineSurface
from kuka_slicer.ui_server import _ensure_offline_planner_import_paths


@pytest.fixture
def design() -> dict[str, object]:
    source: dict[str, object] = {
        "provider": "double_sine",
        "source_file": "generated://double-sine-rectangular-part",
        "domain": "outer_boundary_only",
        "double_sine": {
            "type": "double_sine_product",
            "amplitude_mm": 0.2,
            "wavelength_x_mm": 12.0,
            "wavelength_y_mm": 10.0,
            "phase_x_rad": 0.0,
            "phase_y_rad": 0.0,
            "z_reference_mm": 0.0,
            "curvature_x_enabled": True,
            "curvature_y_enabled": True,
            "xy_bounds_mm": [0.0, 0.0, 16.0, 12.0],
            "samples": [8, 8],
        },
    }
    source["sha256"] = double_sine_source_sha256(source)
    return {
        "format": SOLID_EXPERIMENT_FORMAT,
        "units": "mm",
        "source_surface": source,
        "part": {"boundary": "rectangle", "length_mm": 16.0, "width_mm": 12.0},
        "manufacturing": {"nominal_bead_width_mm": 2.0},
        "toolpath": {"mode": "solid_zigzag_experiment_v1", "resin_layer_count": 10},
    }


def _core_params(**kwargs):
    _ensure_offline_planner_import_paths()
    from external_npz_preprocessor.process_params import (
        FiberProcessParams,
        ProcessParams,
        ResinProcessParams,
    )

    return ProcessParams(
        resin=ResinProcessParams(
            layer_height_mm=kwargs.get("resin_height", 0.5),
            e_per_mm_override=kwargs.get("resin_e", 0.12),
        ),
        fiber=FiberProcessParams(
            layer_height_mm=kwargs.get("fiber_height", 0.1),
            extrusion_scale=kwargs.get("fiber_e", 1.25),
        ),
        primeline_enabled=False,
    )


def test_default_and_variable_monotone_alpha_schedule():
    np.testing.assert_allclose(
        resin_layer_alphas(10),
        [0, 0, 2 / 27, 7 / 27, 0.5, 20 / 27, 25 / 27, 1, 1, 1],
        atol=1e-14,
    )
    for count in (6, 7, 12):
        alphas = resin_layer_alphas(count)
        assert len(alphas) == count
        np.testing.assert_array_equal(alphas[:2], [0, 0])
        np.testing.assert_array_equal(alphas[-3:], [1, 1, 1])
        assert np.all(np.diff(alphas) >= 0)
        assert np.all((alphas[2:-3] > 0) & (alphas[2:-3] < 1))


@pytest.mark.parametrize("invalid", [5, 0, True, 6.0, "10"])
def test_invalid_total_resin_layer_count_is_rejected(design, invalid):
    design["toolpath"]["resin_layer_count"] = invalid
    with pytest.raises(ValueError, match="resin_layer_count"):
        load_solid_experiment_spec(design)


def test_single_axis_and_tampered_surface_hash_are_rejected(design):
    source = design["source_surface"]
    surface = source["double_sine"]
    surface["curvature_y_enabled"] = False
    source["sha256"] = double_sine_source_sha256(source)
    with pytest.raises(ValueError, match="both X and Y"):
        load_solid_experiment_spec(design)
    surface["curvature_y_enabled"] = True
    surface["amplitude_mm"] = 3.0
    with pytest.raises(ValueError, match="sha256"):
        load_solid_experiment_spec(json.dumps(design).encode("utf-8"))


@pytest.mark.parametrize("field,value,match", [
    ("manufacturing", {"nominal_bead_width_mm": 1.9}, "exactly 2.0"),
    ("toolpath", {"mode": "conformal_honeycomb", "resin_layer_count": 10}, "toolpath.mode"),
    ("part", {"boundary": "rectangle", "length_mm": 17, "width_mm": 12}, "xy_bounds_mm"),
])
def test_mismatched_contract_is_rejected(design, field, value, match):
    design[field] = value
    with pytest.raises(ValueError, match=match):
        load_solid_experiment_spec(design)


def test_source_paths_carry_two_fiber_strokes_and_real_curve_e(design):
    spec = load_solid_experiment_spec(design)
    process = _core_params(resin_height=0.45, fiber_height=0.18, resin_e=0.14, fiber_e=1.3)
    job = build_solid_experiment_source_job(spec, core_params=process)
    assert len(job.material_paths) == 13
    resin_groups = [group for group in job.material_paths if group.material == "R"]
    fiber_groups = [group for group in job.material_paths if group.material == "F"]
    assert len(resin_groups) == 11
    assert all(group.layer_index == index and len(group.paths) == 2 for index, group in enumerate(resin_groups))
    assert len(fiber_groups) == 2
    assert [group.layer_index for group in fiber_groups] == [9, 10]
    assert all(len(group.paths) == 1 for group in fiber_groups)
    assert all(group.paths[0].shape[1] == 6 for group in resin_groups)
    assert all(np.array_equal(group.paths[0][0], group.paths[0][-1]) for group in resin_groups)
    np.testing.assert_allclose(resin_groups[0].paths[1][:, 2], 1.0 * process.resin.layer_height_mm)
    for group in resin_groups:
        for path, profile in zip(group.paths, group.extrusion):
            assert len(path) == len(profile)
            assert profile[0] == 0.0
            np.testing.assert_allclose(np.diff(profile), np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1) * 0.14)

    # Fibers 1 and 2 share one sparse XY route whose Y pitch is double the
    # dense resin zigzag's. Each sits on its own resin surface + fiber lift.
    layer9_zigzag = resin_groups[9].paths[1]
    fiber1 = fiber_groups[0].paths[0]
    fiber2 = fiber_groups[1].paths[0]
    np.testing.assert_array_equal(fiber1[:, :2], fiber2[:, :2])
    np.testing.assert_array_equal(fiber1[:, 3:], fiber2[:, 3:])
    np.testing.assert_allclose(fiber2[:, 2] - fiber1[:, 2], 0.45)

    def scan_ys(path: np.ndarray) -> np.ndarray:
        # Split the one-stroke at X direction reversals; each X-monotonic run
        # spanning most of the part width is one horizontal scan line.
        x = path[:, 0]
        dx = np.diff(x)
        sign = np.zeros(len(dx))
        sign[dx > 1e-9] = 1.0
        sign[dx < -1e-9] = -1.0
        for i in range(1, len(sign)):
            if sign[i] == 0.0:
                sign[i] = sign[i - 1]
        change = np.flatnonzero(np.diff(sign) != 0) + 1
        return np.array([
            np.median(path[group, 1])
            for group in np.split(np.arange(len(path)), change)
            if path[group, 0].max() - path[group, 0].min() > 6.0
        ])

    resin_scan_levels = scan_ys(layer9_zigzag)
    fiber_scan_levels = scan_ys(fiber1)
    assert len(fiber_scan_levels) < len(resin_scan_levels)
    resin_pitch = np.median(np.diff(resin_scan_levels))
    fiber_pitch = np.median(np.diff(fiber_scan_levels))
    assert resin_pitch == pytest.approx(2.0, rel=1e-2)
    assert fiber_pitch == pytest.approx(2.0 * resin_pitch, rel=1e-2)

    # Fiber 1 rides on the last planned resin surface; fiber 2 on the cover.
    cover_zigzag = resin_groups[10].paths[1]
    np.testing.assert_allclose(cover_zigzag[:, 2] - layer9_zigzag[:, 2], 0.45)

    surface = DoubleSineSurface(**{
        "amplitude_mm": 0.2,
        "wavelength_x_mm": 12.0,
        "wavelength_y_mm": 10.0,
        "phase_x_rad": 0.0,
        "phase_y_rad": 0.0,
    })
    # Verify each fiber's absolute Z = its resin base + alpha·H + fiber lift.
    fiber1_expected = (
        10.0 * process.resin.layer_height_mm
        + surface.height(fiber1[:, 0], fiber1[:, 1])
        + 0.18
    )
    fiber2_expected = (
        11.0 * process.resin.layer_height_mm
        + surface.height(fiber2[:, 0], fiber2[:, 1])
        + 0.18
    )
    np.testing.assert_allclose(fiber1[:, 2], fiber1_expected, atol=1e-9)
    np.testing.assert_allclose(fiber2[:, 2], fiber2_expected, atol=1e-9)

    for group in fiber_groups:
        np.testing.assert_allclose(
            np.diff(group.extrusion[0]),
            np.linalg.norm(np.diff(group.paths[0][:, :3], axis=0), axis=1) * 1.3,
        )
    assert job.meta["path_roles"]["R"]["9"] == ["conformal_outer_boundary", "solid_zigzag_x_one_stroke"]
    assert job.meta["path_roles"]["R"]["10"] == ["conformal_outer_boundary", "solid_zigzag_x_one_stroke"]
    assert job.meta["path_roles"]["F"] == {
        "9": ["solid_zigzag_x_one_stroke"], "10": ["solid_zigzag_x_one_stroke"],
    }
    assert job.meta["continuous_deposition_roles"]["F"] == ["solid_zigzag_x_one_stroke"]
    assert job.meta["conformal_lattice_path_bridge"]["job_kind"] == "solid_double_sine"

    assert len(cover_zigzag) > 20  # Long hatch lines are subdivided before embedding.
    sample = cover_zigzag[len(cover_zigzag) // 3]
    expected_z = 11.0 * process.resin.layer_height_mm + surface.height(sample[0], sample[1])
    assert sample[2] == pytest.approx(expected_z, abs=1e-10)
    from kuka_slicer.surface_mapper.orientation import kuka_abc_for_surface

    slope_x, slope_y = surface.gradient(sample[0], sample[1])
    a, b, c = kuka_abc_for_surface(slope_x, slope_y)
    np.testing.assert_allclose(sample[3:6], [a, b, c], atol=1e-10)
    all_layers_z = np.stack([group.paths[1][:, 2] for group in resin_groups])
    assert np.all(np.diff(all_layers_z, axis=0) > 0)


def test_core_converter_generates_exactly_two_cuts(design):
    _ensure_offline_planner_import_paths()
    from external_npz_preprocessor.converter import source_job_to_parsed_commands

    process = _core_params()
    job = build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=process)
    core = external_source_job_to_core_source_job(job)
    assert len(core.layers) == 11
    assert [len(layer.fiber_paths) for layer in core.layers] == [0] * 9 + [1, 1]
    assert sum(getattr(cmd, "code", None) == "CUT" for cmd in source_job_to_parsed_commands(core, process)) == 2


def test_core_manifest_distinguishes_solid_experiment_and_existing_honeycomb(design):
    _ensure_offline_planner_import_paths()
    from external_npz_preprocessor.export_runner import _print_job_manifest

    job = build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=_core_params())
    core = external_source_job_to_core_source_job(job)
    manifest = _print_job_manifest(core)
    assert manifest["job_kind"] == "solid_double_sine"
    assert manifest["source_surface_sha256"] == design["source_surface"]["sha256"]
    assert manifest["pose_mode"] == "surface_normal_xyzabc"
    del core.meta["conformal_lattice_path_bridge"]["job_kind"]
    assert _print_job_manifest(core)["job_kind"] == "conformal_honeycomb"


def test_conformal_brim_prepends_outer_offset_rings_to_first_resin_layer(design):
    from kuka_slicer.conformal_lattice.brim import ConformalBrimSettings, apply_conformal_brim

    job = build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=_core_params())
    first = next(group for group in job.material_paths if group.material == "R" and group.layer_index == 0)
    base_paths = len(first.paths)
    report = apply_conformal_brim(
        job,
        ConformalBrimSettings(
            enabled=True, width_mm=5.0, brim_type="outer_only",
            separation_mm=0.0, one_stroke=False, line_width_mm=2.0,
        ),
    )
    assert report["enabled"] is True
    assert report["path_count"] >= 3  # 5 mm / 2 mm lane width -> 3 offset rings
    assert report["source_layer"] == 0
    assert len(first.paths) == base_paths + report["path_count"]
    roles = job.meta["path_roles"]["R"]["0"]
    assert roles[: report["path_count"]] == ["brim"] * report["path_count"]
    assert roles[report["path_count"]] == "conformal_outer_boundary"
    # Brim rings are wider than the 16 mm x 12 mm part footprint.
    brim = np.asarray(first.paths[0])
    assert brim[:, 0].min() < 0.0 and brim[:, 0].max() > 16.0
    assert brim[:, 1].min() < 0.0 and brim[:, 1].max() > 12.0
    # Each brim path carries an XYZABC pose field and a positive E profile.
    assert brim.shape[1] == 6
    extrusion = np.asarray(first.extrusion[0])
    assert len(extrusion) == len(brim) and extrusion[-1] > 0.0
    # Later resin layers and the two fibers are untouched.
    assert job.meta["path_roles"]["R"]["10"] == ["conformal_outer_boundary", "solid_zigzag_x_one_stroke"]
    assert sum(len(g.paths) for g in job.material_paths if g.material == "F") == 2


def test_conformal_brim_disabled_or_no_brim_leaves_experiment_unchanged(design):
    from kuka_slicer.conformal_lattice.brim import ConformalBrimSettings, apply_conformal_brim

    job = build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=_core_params())
    first = next(group for group in job.material_paths if group.material == "R" and group.layer_index == 0)
    base_paths = len(first.paths)
    for enabled, brim_type in ((False, "outer_only"), (True, "no_brim")):
        report = apply_conformal_brim(
            job,
            ConformalBrimSettings(
                enabled=enabled, width_mm=5.0, brim_type=brim_type,
                separation_mm=0.0, one_stroke=False, line_width_mm=2.0,
            ),
        )
        assert report["enabled"] is False and report["path_count"] == 0
        assert len(first.paths) == base_paths


def test_rectangle_without_one_safe_infill_path_fails(design, monkeypatch):
    from kuka_slicer import slicer

    def two_paths(*_args, **_kwargs):
        return [np.array([[2.0, 2.0], [3.0, 2.0]]), np.array([[2.0, 4.0], [3.0, 4.0]])]

    monkeypatch.setattr(slicer, "_solid_zigzag_infill_paths", two_paths)
    with pytest.raises(ValueError, match="exactly one continuous path"):
        build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=_core_params())
    design["part"]["length_mm"] = 4.0
    design["source_surface"]["double_sine"]["xy_bounds_mm"][2] = 4.0
    design["source_surface"]["sha256"] = double_sine_source_sha256(design["source_surface"])
    with pytest.raises(ValueError, match="too narrow"):
        build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=_core_params())


@pytest.mark.parametrize("amplitude,match", [(2.7, "touch or invert"), (12.0, "below the print plane")])
def test_analytical_extrema_enforce_layer_clearance_and_nonnegative_z(design, amplitude, match):
    surface = design["source_surface"]
    surface["double_sine"]["amplitude_mm"] = amplitude
    surface["sha256"] = double_sine_source_sha256(surface)
    with pytest.raises(ValueError, match=match):
        build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=_core_params())


def test_variable_layer_count_and_core_height_and_default_part_size(design):
    design["toolpath"]["resin_layer_count"] = 6
    design["part"].update(length_mm=150.0, width_mm=60.0)
    design["source_surface"]["double_sine"]["xy_bounds_mm"] = [0.0, 0.0, 150.0, 60.0]
    design["source_surface"]["sha256"] = double_sine_source_sha256(design["source_surface"])
    process = _core_params(resin_height=0.3)
    job = build_solid_experiment_source_job(load_solid_experiment_spec(design), core_params=process)
    resin_groups = [group for group in job.material_paths if group.material == "R"]
    assert len(resin_groups) == 7  # 6 planned resin layers + 1 cover layer above the first fiber
    assert np.ptp(resin_groups[1].paths[0][:, 2]) == 0.0
    assert np.ptp(resin_groups[2].paths[1][:, 2]) > 0.0
    np.testing.assert_allclose(resin_groups[-1].paths[1][:, 2], resin_groups[-2].paths[1][:, 2] + 0.3, atol=1e-12)
    assert len([group for group in job.material_paths if group.material == "F"]) == 2
