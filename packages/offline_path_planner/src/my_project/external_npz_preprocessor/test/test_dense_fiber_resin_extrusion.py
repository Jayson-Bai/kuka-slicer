"""Tests for automatic full-layer dense-fiber detection and Core resin 0.8 scaling."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from external_npz_preprocessor.converter import source_job_to_parsed_commands
from external_npz_preprocessor.dense_fiber_detection import (
    detect_dense_fiber_covered_resin_layers,
)
from external_npz_preprocessor.param_config import load_print_params, save_print_params
from external_npz_preprocessor.process_params import (
    ProcessParams,
    RESIN_FILAMENT_LENGTH_PER_MM3,
    RESIN_FIXED_BEAD_WIDTH_MM,
    ResinProcessParams,
)
from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob
from path_processing_core.types import MoveCommand


def _path(material: str, pts_xyz, order: int = 0, extrusion=None) -> MaterialPath:
    arr = np.asarray(pts_xyz, dtype=np.float64)
    if arr.shape[1] == 3:
        arr = np.hstack((arr, np.zeros((len(arr), 3), dtype=np.float64)))
    return MaterialPath(
        material=material,
        order=order,
        points=arr,
        extrusion=(None if extrusion is None else np.asarray(extrusion, dtype=np.float64)),
    )


def _rect_resin_zigzag(
    lx: float,
    ly: float,
    z: float,
    pitch: float = 2.0,
    with_source_e: bool = False,
    base_e_per_mm: float | None = None,
) -> MaterialPath:
    pts: list[list[float]] = []
    ys = np.arange(pitch * 0.5, ly - pitch * 0.5 + 1e-6, pitch)
    for i, y in enumerate(ys):
        if i % 2 == 0:
            pts.append([0.0, float(y), z])
            pts.append([lx, float(y), z])
        else:
            pts.append([lx, float(y), z])
            pts.append([0.0, float(y), z])
    arr = np.asarray(pts, dtype=np.float64)
    extrusion = None
    if with_source_e:
        if base_e_per_mm is None:
            base_e_per_mm = RESIN_FIXED_BEAD_WIDTH_MM * 0.5 * RESIN_FILAMENT_LENGTH_PER_MM3
        diffs = np.diff(arr[:, :3], axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        extrusion = np.concatenate(([0.0], np.cumsum(seg_lens * base_e_per_mm)))
    return _path("R", arr, order=0, extrusion=extrusion)


def _rect_fiber_zigzag(
    lx: float,
    ly: float,
    z: float,
    *,
    direction: str = "x",
    pitch: float = 1.9,
    overhang_mm: float = 13.0,
    margin: float = 1.0,
) -> MaterialPath:
    pts: list[list[float]] = []
    if direction == "x":
        ys = np.arange(margin, ly - margin + 1e-6, pitch)
        for i, y in enumerate(ys):
            if i % 2 == 0:
                pts.append([0.0, float(y), z])
                pts.append([lx, float(y), z])
                if i + 1 < len(ys):
                    ym = 0.5 * (float(y) + float(ys[i + 1]))
                    pts.append([lx + overhang_mm, ym, z])
            else:
                pts.append([lx, float(y), z])
                pts.append([0.0, float(y), z])
                if i + 1 < len(ys):
                    ym = 0.5 * (float(y) + float(ys[i + 1]))
                    pts.append([-overhang_mm, ym, z])
    else:
        xs = np.arange(margin, lx - margin + 1e-6, pitch)
        for i, x in enumerate(xs):
            if i % 2 == 0:
                pts.append([float(x), 0.0, z])
                pts.append([float(x), ly, z])
                if i + 1 < len(xs):
                    xm = 0.5 * (float(x) + float(xs[i + 1]))
                    pts.append([xm, ly + overhang_mm, z])
            else:
                pts.append([float(x), ly, z])
                pts.append([float(x), 0.0, z])
                if i + 1 < len(xs):
                    xm = 0.5 * (float(x) + float(xs[i + 1]))
                    pts.append([xm, -overhang_mm, z])
    return _path("F", pts, order=0)


def _resin_e_per_mm_by_layer(commands) -> dict[int, float]:
    """Compute average dE/ds for non-primeline resin PRINT moves per layer."""
    totals: dict[int, list[float]] = {}
    for cmd in commands:
        if (
            isinstance(cmd, MoveCommand)
            and cmd.type == "PRINT"
            and ":R:" in str(getattr(cmd, "source_path_id", "") or "")
            and cmd.raw != "external_npz_primeline"
        ):
            ds = math.sqrt(
                (cmd.pos.x - cmd.start_pos.x) ** 2
                + (cmd.pos.y - cmd.start_pos.y) ** 2
                + (cmd.pos.z - cmd.start_pos.z) ** 2
            )
            if ds > 1e-6:
                bucket = totals.setdefault(int(cmd.layer), [0.0, 0.0])
                bucket[0] += float(cmd.delta_e)
                bucket[1] += ds
    return {layer: de / ds for layer, (de, ds) in totals.items()}


@pytest.mark.parametrize("direction", ["x", "y"])
@pytest.mark.parametrize("with_source_e", [False, True])
def test_full_layer_dense_fiber_sets_following_resin_layers_to_0_8_and_keeps_first_layer(
    direction: str,
    with_source_e: bool,
):
    lx, ly = 200.0, 25.0
    # 5 resin layers (L0..L4) + 4 dense fiber layers (L0..L3, first-layer fiber enabled)
    layers = []
    for idx in range(5):
        z_r = (idx + 1) * 0.5
        r_path = _rect_resin_zigzag(lx, ly, z_r, with_source_e=with_source_e)
        f_paths = (
            [_rect_fiber_zigzag(lx, ly, z_r + 0.1, direction=direction, pitch=1.9, overhang_mm=13.0)]
            if idx < 4
            else []
        )
        layers.append(LayerPaths(index=idx, resin_paths=[r_path], fiber_paths=f_paths))

    job = SourceJob(meta={}, layers=layers)
    params = ProcessParams(
        primeline_enabled=True,
        resin=ResinProcessParams(extrusion_scale=1.0),
    )

    report = detect_dense_fiber_covered_resin_layers(job, params)
    assert report.triggered_resin_layers == (1, 2, 3, 4)
    for layer_idx in (1, 2, 3, 4):
        assert report.layer_coverages[layer_idx] >= 0.90

    commands = source_job_to_parsed_commands(job, params)
    rates = _resin_e_per_mm_by_layer(commands)
    nom_rate = params.resin.e_per_mm()
    dense_rate = params.resin.dense_fiber_e_per_mm()
    assert dense_rate == pytest.approx(nom_rate * 0.8)

    # First layer (L0) is completely unaffected; L1..L4 directly above dense fiber use 0.8.
    assert rates[0] == pytest.approx(nom_rate, rel=1e-4)
    for layer_idx in (1, 2, 3, 4):
        assert rates[layer_idx] == pytest.approx(dense_rate, rel=1e-4)

    # Primeline also keeps nominal 1.0 extrusion scale.
    primeline_moves = [
        c for c in commands
        if isinstance(c, MoveCommand) and c.raw == "external_npz_primeline"
    ]
    assert primeline_moves
    pl_ds = sum(
        math.hypot(c.pos.x - c.start_pos.x, c.pos.y - c.start_pos.y)
        for c in primeline_moves
    )
    pl_de = sum(c.delta_e for c in primeline_moves)
    assert pl_de / pl_ds == pytest.approx(nom_rate, rel=1e-4)


def test_default_skip_first_layer_fiber_keeps_layer0_and_layer1_unaffected():
    lx, ly = 100.0, 25.0
    # L0: R only; L1: R + dense F; L2: R + dense F; L3: R only (top cap)
    layers = [
        LayerPaths(index=0, resin_paths=[_rect_resin_zigzag(lx, ly, 0.5)], fiber_paths=[]),
        LayerPaths(
            index=1,
            resin_paths=[_rect_resin_zigzag(lx, ly, 1.0)],
            fiber_paths=[_rect_fiber_zigzag(lx, ly, 1.1, direction="x", pitch=1.9)],
        ),
        LayerPaths(
            index=2,
            resin_paths=[_rect_resin_zigzag(lx, ly, 1.5)],
            fiber_paths=[_rect_fiber_zigzag(lx, ly, 1.6, direction="x", pitch=1.9)],
        ),
        LayerPaths(index=3, resin_paths=[_rect_resin_zigzag(lx, ly, 2.0)], fiber_paths=[]),
    ]
    job = SourceJob(meta={}, layers=layers)
    params = ProcessParams(
        primeline_enabled=False,
        resin=ResinProcessParams(extrusion_scale=0.95),
    )

    report = detect_dense_fiber_covered_resin_layers(job, params)
    assert report.triggered_resin_layers == (2, 3)

    commands = source_job_to_parsed_commands(job, params)
    rates = _resin_e_per_mm_by_layer(commands)
    assert rates[0] == pytest.approx(params.resin.e_per_mm(), rel=1e-4)
    assert rates[1] == pytest.approx(params.resin.e_per_mm(), rel=1e-4)
    assert rates[2] == pytest.approx(params.resin.dense_fiber_e_per_mm(), rel=1e-4)
    assert rates[3] == pytest.approx(params.resin.dense_fiber_e_per_mm(), rel=1e-4)


def test_sparse_4mm_pitch_fiber_does_not_trigger():
    lx, ly = 108.0, 30.0
    layers = [
        LayerPaths(
            index=0,
            resin_paths=[_rect_resin_zigzag(lx, ly, 0.5)],
            fiber_paths=[_rect_fiber_zigzag(lx, ly, 0.6, direction="x", pitch=4.0, overhang_mm=0.0, margin=5.0)],
        ),
        LayerPaths(index=1, resin_paths=[_rect_resin_zigzag(lx, ly, 1.0)], fiber_paths=[]),
    ]
    job = SourceJob(meta={}, layers=layers)
    params = ProcessParams(primeline_enabled=False)

    report = detect_dense_fiber_covered_resin_layers(job, params)
    assert report.triggered_resin_layers == ()
    assert report.layer_coverages[1] < 0.65

    rates = _resin_e_per_mm_by_layer(source_job_to_parsed_commands(job, params))
    assert rates[1] == pytest.approx(params.resin.e_per_mm(), rel=1e-4)


def test_partial_half_layer_dense_fiber_and_single_fiber_do_not_trigger():
    lx, ly = 120.0, 25.0
    # Dense only on left half [0, 55]
    half_dense = _rect_fiber_zigzag(55.0, ly, 0.6, direction="x", pitch=1.9, overhang_mm=13.0)
    job_half = SourceJob(
        meta={},
        layers=[
            LayerPaths(index=0, resin_paths=[_rect_resin_zigzag(lx, ly, 0.5)], fiber_paths=[half_dense]),
            LayerPaths(index=1, resin_paths=[_rect_resin_zigzag(lx, ly, 1.0)], fiber_paths=[]),
        ],
    )
    params = ProcessParams(primeline_enabled=False)
    report_half = detect_dense_fiber_covered_resin_layers(job_half, params)
    assert report_half.triggered_resin_layers == ()

    # Single centered fiber line
    single_fiber = _path("F", [[10.0, 12.5, 0.6], [90.0, 12.5, 0.6]])
    job_single = SourceJob(
        meta={},
        layers=[
            LayerPaths(index=0, resin_paths=[_rect_resin_zigzag(lx, ly, 0.5)], fiber_paths=[single_fiber]),
            LayerPaths(index=1, resin_paths=[_rect_resin_zigzag(lx, ly, 1.0)], fiber_paths=[]),
        ],
    )
    report_single = detect_dense_fiber_covered_resin_layers(job_single, params)
    assert report_single.triggered_resin_layers == ()


def test_hollow_single_wall_frame_with_coincident_fiber_does_not_trigger():
    # Single 2 mm perimeter box (100% overlap along walls, but not a filled sheet!)
    box_pts = [[0, 0, 0.5], [100, 0, 0.5], [100, 50, 0.5], [0, 50, 0.5], [0, 0, 0.5]]
    box_pts_l1 = [[x, y, 1.0] for x, y, _ in box_pts]
    box_pts_f = [[x, y, 0.6] for x, y, _ in box_pts]
    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(index=0, resin_paths=[_path("R", box_pts)], fiber_paths=[_path("F", box_pts_f)]),
            LayerPaths(index=1, resin_paths=[_path("R", box_pts_l1)], fiber_paths=[]),
        ],
    )
    params = ProcessParams(primeline_enabled=False)
    report = detect_dense_fiber_covered_resin_layers(job, params)
    assert report.triggered_resin_layers == ()
    assert report.layer_solid_core_ratios[1] < 0.05


def test_conformal_bridge_and_disabled_flag_and_e_override_are_respected():
    lx, ly = 100.0, 25.0
    layers = [
        LayerPaths(
            index=0,
            resin_paths=[_rect_resin_zigzag(lx, ly, 0.5, with_source_e=True)],
            fiber_paths=[_rect_fiber_zigzag(lx, ly, 0.6, direction="x", pitch=1.9)],
        ),
        LayerPaths(
            index=1,
            resin_paths=[_rect_resin_zigzag(lx, ly, 1.0, with_source_e=True)],
            fiber_paths=[],
        ),
    ]
    # Conformal bridge must skip auto dense scaling
    conformal_job = SourceJob(
        meta={"conformal_lattice_path_bridge": {"job_kind": "conformal_honeycomb"}},
        layers=layers,
    )
    params = ProcessParams(primeline_enabled=False)
    assert detect_dense_fiber_covered_resin_layers(conformal_job, params).triggered_resin_layers == ()

    # Explicitly disabled mode must skip
    plain_job = SourceJob(meta={}, layers=layers)
    disabled_params = ProcessParams(
        primeline_enabled=False,
        resin=ResinProcessParams(auto_dense_fiber_extrusion_enabled=False),
    )
    assert detect_dense_fiber_covered_resin_layers(plain_job, disabled_params).triggered_resin_layers == ()
    rates_disabled = _resin_e_per_mm_by_layer(source_job_to_parsed_commands(plain_job, disabled_params))
    assert rates_disabled[1] == pytest.approx(disabled_params.resin.e_per_mm(), rel=1e-4)

    # Explicit e_per_mm_override takes precedence
    override_params = ProcessParams(
        primeline_enabled=False,
        resin=ResinProcessParams(e_per_mm_override=0.33),
    )
    rates_override = _resin_e_per_mm_by_layer(source_job_to_parsed_commands(plain_job, override_params))
    assert rates_override[0] == pytest.approx(0.33, rel=1e-4)
    assert rates_override[1] == pytest.approx(0.33, rel=1e-4)


def test_convert_source_job_reports_dense_fiber_override_summary(tmp_path, monkeypatch):
    import external_npz_preprocessor.export_runner as runner

    lx, ly = 100.0, 25.0
    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(
                index=0,
                resin_paths=[_rect_resin_zigzag(lx, ly, 0.5)],
                fiber_paths=[_rect_fiber_zigzag(lx, ly, 0.6, direction="x", pitch=1.9)],
            ),
            LayerPaths(index=1, resin_paths=[_rect_resin_zigzag(lx, ly, 1.0)], fiber_paths=[]),
        ],
    )
    calibration_path = tmp_path / "head_offsets.json"
    calibration_path.write_text(json.dumps({"resin": {}, "fiber": {}}), encoding="utf-8")

    monkeypatch.setattr(runner, "export_npz", lambda *args, **kwargs: {"rows": 10, "parts": 1, "total_s": 1.0})
    monkeypatch.setattr(
        runner,
        "export_npz_parallel_by_layer",
        lambda *args, **kwargs: {"rows": 10, "parts": 1, "total_s": 1.0},
    )

    stats = runner.convert_source_job(
        job,
        source_path=tmp_path / "src.npz",
        output_path=tmp_path / "out.npz",
        params=ProcessParams(primeline_enabled=False),
        calibration_path=calibration_path,
    )
    summary = stats["dense_fiber_resin_override"]
    assert summary["enabled"] is True
    assert summary["target_extrusion_scale"] == pytest.approx(0.8)
    assert summary["triggered_resin_layers"] == [1]
    assert summary["layer_coverages"][1] >= 0.90


def test_param_config_defaults_and_round_trip_for_dense_fiber_fields(tmp_path: Path):
    legacy = tmp_path / "legacy.json"
    legacy.write_text('{"params":{"resin":{"extrusion_scale":1.0}}}', encoding="utf-8")
    loaded_legacy = load_print_params(legacy)
    assert loaded_legacy.resin.auto_dense_fiber_extrusion_enabled is True
    assert loaded_legacy.resin.dense_fiber_extrusion_scale == pytest.approx(0.8)

    custom_path = tmp_path / "custom.json"
    custom = ProcessParams(
        resin=ResinProcessParams(
            auto_dense_fiber_extrusion_enabled=False,
            dense_fiber_extrusion_scale=0.75,
            dense_fiber_coverage_threshold=0.80,
            dense_fiber_bead_width_mm=2.1,
        )
    )
    save_print_params(custom, custom_path)
    assert load_print_params(custom_path) == custom
