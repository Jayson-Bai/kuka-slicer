"""Route-B freeform curved soluble-support (PVA) tests and Core NPZ verification."""

from __future__ import annotations

from collections import Counter
import io
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from kuka_slicer.curved_soluble_support import build_freeform_curved_soluble_support_job
from kuka_slicer.extrusion_compensator import compensate_extrusion
from kuka_slicer.prusa_bridge import require_native
from kuka_slicer.slicer import PrusaGeometryConfig, PrusaSupportConfig, SliceConfig
from kuka_slicer.stl_io import Mesh
from kuka_slicer.surface_mapper.contracts import SourceNPZ, SurfaceTarget
from kuka_slicer.surface_mapper.mesh_heightfield import (
    extract_mesh_bottom_heightfield,
    extrude_footprint_prism_mesh,
    unwarp_mesh_by_heightfield,
)
from kuka_slicer.surface_mapper.progression import LayerProgression


def _make_pitched_airfoil_wing_mesh(
    chord_mm: float = 55.0,
    span_mm: float = 80.0,
    thickness_ratio: float = 0.14,
    pitch_deg: float = 8.0,
    n_chord: int = 28,
) -> Mesh:
    """Build a watertight 3-D pitched NACA-like cambered wing mesh for tests."""

    # Cosine spacing along chord for smooth leading edge.
    beta = np.linspace(0.0, np.pi, n_chord)
    xc = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * thickness_ratio * (
        0.2969 * np.sqrt(np.maximum(xc, 0.0))
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    # Mild camber + nose-up pitch gives a realistic curved bottom airfoil surface.
    yc = 0.03 * np.sin(np.pi * xc)
    zu = (yc + yt) * chord_mm
    zl = (yc - yt) * chord_mm
    x_pts = xc * chord_mm

    # Rotate around leading edge by -pitch_deg so trailing edge sits lower.
    rad = np.radians(pitch_deg)
    ca, sa = np.cos(rad), np.sin(rad)

    # Build closed 2-D profile loop (upper LE->TE, then lower TE->LE excluding duplicates).
    upper = np.column_stack((x_pts, zu))
    lower = np.column_stack((x_pts[-2:0:-1], zl[-2:0:-1]))
    loop_2d = np.vstack((upper, lower))
    rx = loop_2d[:, 0] * ca + loop_2d[:, 1] * sa
    rz = -loop_2d[:, 0] * sa + loop_2d[:, 1] * ca
    rx -= rx.min()
    rz -= rz.min()
    n = len(rx)

    tris: list[list[list[float]]] = []
    # Side skin along Y in [0, span_mm].
    for i in range(n):
        j = (i + 1) % n
        p00 = [float(rx[i]), 0.0, float(rz[i])]
        p10 = [float(rx[j]), 0.0, float(rz[j])]
        p01 = [float(rx[i]), span_mm, float(rz[i])]
        p11 = [float(rx[j]), span_mm, float(rz[j])]
        tris.append([p00, p10, p11])
        tris.append([p00, p11, p01])

    # End caps at y=0 and y=span_mm (fan from interior centroid).
    cx = float(np.mean(rx))
    cz = float(np.mean(rz))
    for i in range(n):
        j = (i + 1) % n
        tris.append([[cx, 0.0, cz], [float(rx[j]), 0.0, float(rz[j])], [float(rx[i]), 0.0, float(rz[i])]])
        tris.append([[cx, span_mm, cz], [float(rx[i]), span_mm, float(rz[i])], [float(rx[j]), span_mm, float(rz[j])]])

    return Mesh(triangles=np.asarray(tris, dtype=np.float32))


def _edge_degree_counts(triangles: np.ndarray) -> dict[int, int]:
    v = np.round(triangles, 4)
    edges: Counter[tuple[tuple[float, float, float], tuple[float, float, float]]] = Counter()
    for tri in v:
        pts = [tuple(tri[0]), tuple(tri[1]), tuple(tri[2])]
        for a, b in ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])):
            edges[tuple(sorted((a, b)))] += 1
    return dict(Counter(edges.values()))


def _mesh_to_binary_stl_bytes(mesh: Mesh) -> bytes:
    buf = io.BytesIO()
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    buf.write(b"Test pitched wing STL".ljust(80, b" "))
    buf.write(struct.pack("<I", len(tris)))
    for tri in tris:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        n = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(n)
        n = n / norm if norm > 1e-12 else np.zeros(3)
        buf.write(
            struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(v0[0]), float(v0[1]), float(v0[2]),
                float(v1[0]), float(v1[1]), float(v1[2]),
                float(v2[0]), float(v2[1]), float(v2[2]),
                0,
            )
        )
    return buf.getvalue()


def test_mesh_heightfield_extraction_unwarp_and_prism_watertight() -> None:
    wing = _make_pitched_airfoil_wing_mesh()
    assert _edge_degree_counts(wing.triangles) == {2: len(wing.triangles) * 3 // 2}

    extracted = extract_mesh_bottom_heightfield(
        wing.triangles,
        grid_step_mm=1.0,
        smooth_sigma_mm=2.0,
        max_slope_deg=25.0,
    )
    surface = extracted.surface
    assert surface.max_height_mm > 3.0
    assert surface.max_slope_deg <= 25.0 + 1e-6
    assert surface.cavity_fraction == pytest.approx(0.0)
    assert surface.rms_smoothing_residual_mm < 0.5

    # Continuous bilinear height & gradient evaluation on arrays and scalars.
    xs = np.linspace(0.0, extracted.size_xyz_mm[0], 15)
    ys = np.full_like(xs, 0.5 * extracted.size_xyz_mm[1])
    h = surface.height(xs, ys)
    gx, gy = surface.gradient(xs, ys)
    assert np.all(np.isfinite(h))
    assert np.all(h >= -1e-9)
    assert np.all(np.degrees(np.arctan(np.hypot(gx, gy))) <= 25.0 + 1e-5)

    unwarped, dipped = unwarp_mesh_by_heightfield(extracted.normalized_triangles, surface)
    assert dipped >= 0.0
    assert float(np.min(unwarped[..., 2])) == pytest.approx(0.0, abs=1e-6)
    assert _edge_degree_counts(unwarped) == {2: len(unwarped) * 3 // 2}

    prism = extrude_footprint_prism_mesh(extracted.footprint_polygon, height_mm=6.0, xy_expansion_mm=1.0)
    assert _edge_degree_counts(prism) == {2: len(prism) * 3 // 2}


def test_staged_soluble_base_conformal_progression() -> None:
    prog = LayerProgression(
        0,
        15,
        mode="staged_soluble_base_conformal",
        flat_layers=1,
        full_curvature_layers=2,
        support_layer_end=7,
    )
    # Stage 0: layer 0 flat (0.0), layers 1..5 linearly increasing, layers 6..7 full (1.0).
    assert prog.alpha(0) == 0.0
    ramps = [prog.alpha(idx) for idx in range(1, 6)]
    assert ramps == pytest.approx([1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6])
    assert prog.alpha(6) == 1.0
    assert prog.alpha(7) == 1.0
    # Stage 1: every part layer stays at constant alpha = 1.0.
    for idx in range(8, 16):
        assert prog.alpha(idx) == 1.0
    assert prog.peak_layers == tuple(range(6, 16))


def test_compensate_extrusion_handles_multi_stage_boundaries() -> None:
    wing = _make_pitched_airfoil_wing_mesh()
    extracted = extract_mesh_bottom_heightfield(wing.triangles, grid_step_mm=1.5)
    target = SurfaceTarget(
        surface=extracted.surface,
        width_mm=extracted.size_xyz_mm[0],
        height_mm=extracted.size_xyz_mm[1],
        source_file_name="wing.stl",
        source_sha256="",
        raw_config={"format": "mesh_heightfield_v1"},
        domain_margin_mm=4.0,
    )
    # Construct a minimal 2-stage flat NPZ where Stage 1 resets Z back to 0.5 mm.
    pts0 = np.array([[[5.0, 10.0, 0.5], [25.0, 10.0, 0.5]]], dtype=np.float64)
    pts1 = np.array([[[5.0, 10.0, 1.0], [25.0, 10.0, 1.0]]], dtype=np.float64)
    pts2 = np.array([[[5.0, 10.0, 0.5], [25.0, 10.0, 0.5]]], dtype=np.float64)
    e_arr = np.array([[0.0, 4.0]], dtype=np.float64)
    meta = {
        "format": "external_layer_paths_v1",
        "material_stages": [
            {"stage_index": 0, "name": "pva_support", "layer_range": [0, 1]},
            {"stage_index": 1, "name": "part_pla", "layer_range": [2, 2]},
        ],
    }
    flat = SourceNPZ(
        arrays={
            "layer_0000_R": pts0, "layer_0000_R_E": e_arr,
            "layer_0001_R": pts1, "layer_0001_R_E": e_arr,
            "layer_0002_R": pts2, "layer_0002_R_E": e_arr,
        },
        meta=meta,
    )
    curved = SourceNPZ(
        arrays={
            "layer_0000_R": pts0.copy(), "layer_0000_R_E": e_arr.copy(),
            "layer_0001_R": pts1.copy(), "layer_0001_R_E": e_arr.copy(),
            "layer_0002_R": pts2.copy(), "layer_0002_R_E": e_arr.copy(),
        },
        meta=dict(meta),
    )
    comp = compensate_extrusion(
        flat,
        curved,
        target=target,
        alpha_by_layer={0: 0.0, 1: 1.0, 2: 1.0},
    )
    assert comp.mode == "local_layer_thickness_v1"
    # Stage 1 layer 2 reset Z cleanly -> delta_alpha=0 -> scale=1.0 -> E preserved.
    assert comp.source.arrays["layer_0002_R_E"][0, 1] == pytest.approx(4.0)


def test_route_b_wing_end_to_end_core_npz_and_ui_preview(tmp_path: Path) -> None:
    require_native()
    from kuka_slicer.ui_server import _SlicerUiHandler, _ensure_offline_planner_import_paths
    import importlib

    wing = _make_pitched_airfoil_wing_mesh()
    stl_bytes = _mesh_to_binary_stl_bytes(wing)

    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=2,
        infill_pattern="rectilinear",
        infill_density=0.35,
        prusa_geometry=PrusaGeometryConfig(min_travel=True),
        prusa_support=PrusaSupportConfig(
            enabled=True,
            stage_before_part=True,
            curved_mode="freeform_conformal",
        ),
    )
    res = build_freeform_curved_soluble_support_job(wing, cfg, source_file_name="test_wing.stl")
    summary = res.soluble_support_summary
    assert summary["mode"] == "freeform_conformal"
    assert summary["planner_version"] == "adaptive_nested_graded_v2"
    assert summary["pva_flat_base_layers"] == 0
    assert summary["pva_layer_count"] >= 4
    assert summary["part_layer_count"] >= 4
    assert summary["pva_min_top_z_mm"] == pytest.approx(1.0, abs=1e-3)
    assert summary["clamped_extrusion_segment_count"] == 0
    assert summary["overhang_audit"]["passed"] is True
    assert summary["overhang_audit"]["unsupported_body_points"] == 0
    assert summary["overlap_audit"]["passed"] is True
    assert summary["overlap_audit"]["self_crossing_count"] == 0
    assert summary["overlap_audit"]["overlapping_segment_count"] == 0
    assert float(summary["overlap_audit"]["body_retrace_length_mm"]) == pytest.approx(0.0, abs=1e-6)
    assert res.collision_audit["status"] in ("ok", "caution")
    assert float(res.collision_audit["min_bed_clearance_mm"]) > 0.5
    assert set(res.collision_audit["components"].keys()) == {"nozzle", "heater_block", "upper_housing"}

    # Full UI handler round-trip through Core NPZ export and 3-D preview generation.
    handler = _SlicerUiHandler.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path
    payload = handler._handle_slice(
        "",
        request_data=(
            {
                "filename": ["test_wing.stl"],
                "slicing_kernel": ["prusa"],
                "layer_height": ["0.5"],
                "first_layer_height": ["0.5"],
                "line_width": ["2.0"],
                "prusa_perimeter_count": ["2"],
                "prusa_infill_pattern": ["rectilinear"],
                "prusa_infill_density": ["0.35"],
                "prusa_support_enabled": ["true"],
                "prusa_support_stage_before_part": ["true"],
                "prusa_support_curved_mode": ["freeform_conformal"],
                "prusa_support_curved_flat_base_layers": ["0"],
                "prusa_support_curved_max_slope_deg": ["25"],
                "prusa_support_curved_max_thickness_ratio": ["2.0"],
                "core_primeline_enabled": ["true"],
            },
            {"stl_file": ("test_wing.stl", stl_bytes)},
        ),
        progress_callback=None,
    )

    preview = payload["preview"]
    assert preview["geometry_mode"] == "surface_3d"
    assert payload["soluble_support"]["mode"] == "freeform_conformal"

    # Locate exported system Core NPZ and validate contract + pause ABC leveling.
    core_files = list(tmp_path.rglob("*_core.npz"))
    assert len(core_files) == 1
    core_npz_path = core_files[0]

    _ensure_offline_planner_import_paths()
    npz_contract = importlib.import_module("path_processing_core.npz_contract")
    assert npz_contract.validate_system_npz_contract(str(core_npz_path)) == 1

    with np.load(core_npz_path, allow_pickle=False) as data:
        ev_keys = [
            k.decode("utf-8") if isinstance(k, (bytes, np.bytes_)) else str(k)
            for k in data["event_type_vocab_keys"]
        ]
        ev_map = dict(zip(ev_keys, data["event_type_vocab_vals"].tolist()))
        pause_code = ev_map["pause_material_change"]
        pause_rows = np.flatnonzero((data["event_flag"] != 0) & (data["event_type"] == pause_code))
        assert len(pause_rows) == 1
        p_idx = int(pause_rows[0])
        # Verify nozzle orientation leveled to flat ABC=(0, 0, 0) at material-change pause.
        assert abs(float(data["a"][p_idx])) < 1e-3
        assert abs(float(data["b"][p_idx])) < 1e-3
        assert abs(float(data["c"][p_idx])) < 1e-3
        # Verify curved non-zero B/C orientation exists in both Stage 0 top and Stage 1.
        assert float(np.max(np.abs(data["b"][:p_idx]))) > 3.0
        assert float(np.max(np.abs(data["b"][p_idx + 1 :]))) > 3.0
        # Verify manifest carries soluble_support_layers for shallow-gray 3-D preview.
        manifest = json.loads(str(data["core_injection_manifest"]))
        stages_manifest = manifest.get("material_stages_manifest", {})
        assert len(stages_manifest.get("soluble_support_layers", [])) == summary["pva_layer_count"]

    # Verify the 3-D preview payload labels PVA paths with soluble_support role & pause markers.
    sol_entries = sum(
        1
        for lyr in preview["layers"]
        for entry in lyr.get("motion_paths", [])
        if entry.get("role") in ("soluble_support", "soluble_support_interface")
    )
    part_entries = sum(
        1
        for lyr in preview["layers"]
        for entry in lyr.get("motion_paths", [])
        if entry.get("role") == "final_resin"
    )
    pause_markers = sum(
        len(lyr.get("material_change_events", [])) for lyr in preview["layers"]
    )
    assert sol_entries > 0
    assert part_entries > 0
    assert pause_markers == 1


def test_adaptive_nested_support_zero_overhang_curvature_ramp_and_patterns() -> None:
    require_native()
    wing = _make_pitched_airfoil_wing_mesh()

    # Check default rectilinear-grid, material-minimal rectilinear, honeycomb, and 1-layer interface.
    volumes: dict[str, float] = {}
    for key, sup_kwargs in (
        ("grid_i2", {"pattern": "rectilinear-grid", "interface_layers": 2}),
        ("grid_i1", {"pattern": "rectilinear-grid", "interface_layers": 1, "curved_max_thickness_ratio": 2.0}),
        ("rect_i2", {"pattern": "rectilinear", "interface_layers": 2}),
        ("honey_i2", {"pattern": "honeycomb", "interface_layers": 2}),
    ):
        cfg = SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=2,
            infill_pattern="rectilinear",
            infill_density=0.35,
            prusa_geometry=PrusaGeometryConfig(min_travel=True),
            prusa_support=PrusaSupportConfig(
                enabled=True,
                stage_before_part=True,
                curved_mode="freeform_conformal",
                **sup_kwargs,
            ),
        )
        res = build_freeform_curved_soluble_support_job(wing, cfg, source_file_name="wing.stl")
        s = res.soluble_support_summary
        volumes[key] = float(s["pva_volume_mm3"])
        assert s["overhang_audit"]["passed"] is True
        assert s["overhang_audit"]["unsupported_body_points"] == 0
        assert s["overlap_audit"]["passed"] is True
        assert s["overlap_audit"]["self_crossing_count"] == 0
        assert s["overlap_audit"]["overlapping_segment_count"] == 0
        assert float(s["overlap_audit"]["body_retrace_length_mm"]) == pytest.approx(0.0, abs=1e-6)
        assert s["clamped_extrusion_segment_count"] == 0
        assert res.collision_audit["passed"] is True
        assert float(res.collision_audit["min_bed_clearance_mm"]) > 0.5

        body_layers = int(s["pva_body_layer_count"])
        pva_layers = int(s["pva_layer_count"])
        assert body_layers >= 4
        # First build-plate layer (L00) must be strictly flat at exact first_layer_height (0 deg tilt,
        # zero curvature), then smoothly ramp curvature through mid layers to full target tilt at top.
        l0 = res.curved_source.arrays["layer_0000_R"]
        l0_pts = l0[np.isfinite(l0[..., 0])]
        lmid = res.curved_source.arrays[f"layer_{body_layers // 2:04d}_R"]
        lmid_pts = lmid[np.isfinite(lmid[..., 0])]
        lt = res.curved_source.arrays[f"layer_{pva_layers - 1:04d}_R"]
        lt_pts = lt[np.isfinite(lt[..., 0])]
        tilt_l0 = float(np.max(np.hypot(l0_pts[:, 4], l0_pts[:, 5])))
        tilt_mid = float(np.max(np.hypot(lmid_pts[:, 4], lmid_pts[:, 5])))
        tilt_top = float(np.max(np.hypot(lt_pts[:, 4], lt_pts[:, 5])))
        assert float(l0_pts[:, 2].min()) == pytest.approx(cfg.first_layer_height, abs=1e-3)
        assert float(l0_pts[:, 2].max()) == pytest.approx(cfg.first_layer_height, abs=1e-3)
        assert tilt_l0 < 1e-3
        assert tilt_l0 + 0.5 < tilt_mid < tilt_top - 2.0
        assert tilt_top > tilt_l0 + 5.0

        # Nested footprints shrink monotonically along X toward the elevated leading edge (no mid-air waist),
        # and gentle thickness schedule prevents abrupt layer-to-layer thickness jumps on PVA support body.
        prev_x_span = float("inf")
        prev_z_peak = 0.0
        prev_dz = None
        for idx in range(body_layers):
            arr = res.curved_source.arrays[f"layer_{idx:04d}_R"]
            pts = arr[np.isfinite(arr[..., 0])]
            x_span = float(pts[:, 0].max() - pts[:, 0].min())
            assert x_span <= prev_x_span + 1e-3
            prev_x_span = x_span
            # Full span coverage along Y (no middle contraction / side overhang).
            assert float(pts[:, 1].max() - pts[:, 1].min()) >= 75.0
            z_peak = float(pts[:, 2].max())
            dz = z_peak - prev_z_peak
            assert dz <= 1.45 * cfg.layer_height + 1e-3
            if prev_dz is not None:
                assert abs(dz - prev_dz) <= 0.12
            prev_z_peak = z_peak
            prev_dz = dz

        # Verify minimal low-end Z elevation (no wasted 10 mm flat base).
        expected_min_top = 0.5 * sup_kwargs["interface_layers"]
        assert float(s["pva_min_top_z_mm"]) == pytest.approx(expected_min_top, abs=1e-3)

        assert float(s["pva_body_spacing_mm"]) <= 2.0 * cfg.line_width + 1e-6
        assert float(s["overhang_audit"]["max_interface_bridge_span_mm"]) <= cfg.line_width + 1e-6
        assert float(s["pva_to_part_volume_ratio"]) < 0.85

    # Single interface layer strictly saves substantial PVA material vs 2-layer interface.
    assert volumes["grid_i1"] < volumes["grid_i2"] * 0.88


def test_pva_non_overlapping_serpentine_one_stroke_and_zero_retrace() -> None:
    require_native()
    wing = _make_pitched_airfoil_wing_mesh()

    for pattern in ("rectilinear-grid", "rectilinear", "honeycomb"):
        cfg_multi = SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=2,
            infill_pattern="rectilinear",
            infill_density=0.35,
            prusa_geometry=PrusaGeometryConfig(min_travel=False, infill_zigzag_one_stroke=False),
            prusa_support=PrusaSupportConfig(
                enabled=True,
                stage_before_part=True,
                curved_mode="freeform_conformal",
                pattern=pattern,
            ),
        )
        cfg_one = SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=2,
            infill_pattern="rectilinear",
            infill_density=0.35,
            prusa_geometry=PrusaGeometryConfig(min_travel=True, infill_zigzag_one_stroke=True),
            prusa_support=PrusaSupportConfig(
                enabled=True,
                stage_before_part=True,
                curved_mode="freeform_conformal",
                pattern=pattern,
            ),
        )
        res_multi = build_freeform_curved_soluble_support_job(wing, cfg_multi)
        res_one = build_freeform_curved_soluble_support_job(wing, cfg_one)
        s_multi = res_multi.soluble_support_summary
        s_one = res_one.soluble_support_summary

        assert s_one["pva_one_stroke_enabled"] is True
        assert s_one["overhang_audit"]["passed"] is True
        assert s_one["overhang_audit"]["unsupported_body_points"] == 0
        assert s_one["overlap_audit"]["passed"] is True
        assert s_one["overlap_audit"]["self_crossing_count"] == 0
        assert s_one["overlap_audit"]["overlapping_segment_count"] == 0
        assert float(s_one["overlap_audit"]["body_retrace_length_mm"]) == pytest.approx(0.0, abs=1e-6)
        # Every single connected PVA layer collapses to strictly 1 stroke and 0 intra-layer travels.
        assert s_one["pva_stroke_count"] == s_one["pva_layer_count"]
        assert s_one["pva_intralayer_travel_count"] == 0
        assert float(s_one["pva_travel_length_mm"]) == pytest.approx(0.0, abs=1e-6)
        assert s_one["pva_stroke_count"] < s_multi["pva_stroke_count"] // 2

        # Cumulative E inside every one-stroke PVA path must remain monotonic non-decreasing,
        # and support body layers deposit continuously with strictly positive dE (zero retracing).
        body_layers = int(s_one["pva_body_layer_count"])
        for idx in range(int(s_one["pva_layer_count"])):
            e_arr = res_one.curved_source.arrays[f"layer_{idx:04d}_R_E"]
            for pi in range(e_arr.shape[0]):
                valid = np.isfinite(e_arr[pi])
                prof = e_arr[pi, valid]
                if len(prof) >= 2:
                    de = np.diff(prof)
                    assert np.all(de >= -1e-9)
                    if idx < body_layers:
                        assert np.all(de > 0.0)


def test_rotate_ring_closest_to_last_edge_does_not_duplicate_loop() -> None:
    from kuka_slicer.soluble_support_one_stroke import (
        _rotate_ring_closest_to,
        audit_layer_non_overlapping,
    )

    rect = np.array(
        [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    # Target projects onto the final closing edge (0, 10) -> (0, 0).
    rot, dist = _rotate_ring_closest_to(rect, np.array([1.0, 4.0], dtype=np.float64))
    assert dist == pytest.approx(1.0, abs=1e-6)
    perimeter = float(np.sum(np.hypot(np.diff(rot[:, 0]), np.diff(rot[:, 1]))))
    assert perimeter == pytest.approx(60.0, abs=1e-6)
    crossings, overlaps = audit_layer_non_overlapping([rot])
    assert crossings == 0
    assert overlaps == 0


def test_bottom_support_spacing_capped_at_two_line_widths() -> None:
    from shapely.geometry import box

    from kuka_slicer.slicer import effective_support_body_spacing_mm
    from kuka_slicer.soluble_support_one_stroke import build_non_overlapping_wall_blueprint

    # Cap scales strictly with line width regardless of large user-configured spacing.
    assert effective_support_body_spacing_mm(10.0, 2.0) == pytest.approx(4.0)
    assert effective_support_body_spacing_mm(8.0, 1.0) == pytest.approx(2.0)
    assert effective_support_body_spacing_mm(6.0, 0.4) == pytest.approx(0.8)
    # Denser user requests remain respected above non-overlapping minimum.
    assert effective_support_body_spacing_mm(3.0, 2.0) == pytest.approx(3.0)

    # Wall blueprint actual center-to-center pitch must never exceed 2 * line_width.
    poly = box(0.0, 0.0, 69.23, 140.0)
    for lw in (1.0, 2.0):
        sp = effective_support_body_spacing_mm(10.0, lw)
        for pat in ("rectilinear-grid", "rectilinear", "honeycomb"):
            bp = build_non_overlapping_wall_blueprint(
                poly, gx_rms=1.0, gy_rms=0.0, pattern=pat, spacing_mm=sp, line_width=lw
            )
            # All freeform support body walls must be strictly straight (no sawtooth oscillation).
            assert bp.wave_amplitude_mm == pytest.approx(0.0, abs=1e-9)
            for wall_curve in bp.wall_curves_uv:
                assert len(wall_curve) == 2
                assert float(wall_curve[0, 0]) == pytest.approx(float(wall_curve[1, 0]), abs=1e-9)
            diffs = np.diff(np.asarray(bp.wall_u_centers, dtype=np.float64))
            assert len(diffs) >= 1
            assert float(np.max(diffs)) <= 2.0 * lw + 1e-6
            assert float(np.min(diffs)) >= lw + min(0.5, 0.25 * lw) - 1e-6


def test_flat_bottom_box_skips_graded_support_body() -> None:
    require_native()
    # Build a simple flat-bottom box (40 x 30 x 4 mm): H(x, y) == 0 everywhere.
    x0, x1, y0, y1, z0, z1 = 0.0, 40.0, 0.0, 30.0, 0.0, 4.0
    p = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    tris = np.asarray([
        [p[0], p[2], p[1]], [p[0], p[3], p[2]],
        [p[4], p[5], p[6]], [p[4], p[6], p[7]],
        [p[0], p[1], p[5]], [p[0], p[5], p[4]],
        [p[2], p[3], p[7]], [p[2], p[7], p[6]],
        [p[1], p[2], p[6]], [p[1], p[6], p[5]],
        [p[3], p[0], p[4]], [p[3], p[4], p[7]],
    ], dtype=np.float32)
    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=2,
        infill_pattern="rectilinear",
        infill_density=0.35,
        prusa_support=PrusaSupportConfig(
            enabled=True,
            stage_before_part=True,
            curved_mode="freeform_conformal",
            interface_layers=1,
        ),
    )
    res = build_freeform_curved_soluble_support_job(Mesh(triangles=tris), cfg)
    s = res.soluble_support_summary
    assert s["pva_flat_base_layers"] == 0
    assert s["pva_graded_layers"] == 0
    assert s["pva_interface_layer_count"] == 1
    assert s["pva_layer_count"] == 1
    assert s["pva_max_z_mm"] == pytest.approx(0.5, abs=1e-3)


def test_pva_independent_core_extrusion_feed_and_corner_slowdown(tmp_path) -> None:
    import importlib

    from kuka_slicer.external_npz import external_source_job_to_core_source_job
    from kuka_slicer.ui_server import (
        _ensure_offline_planner_import_paths,
        _index_html,
        _parse_core_process_params,
        _source_npz_to_external_source_job,
    )

    require_native()
    _ensure_offline_planner_import_paths()
    param_config = importlib.import_module("external_npz_preprocessor.param_config")
    pp_mod = importlib.import_module("external_npz_preprocessor.process_params")
    export_runner = importlib.import_module("external_npz_preprocessor.export_runner")
    npz_contract = importlib.import_module("path_processing_core.npz_contract")
    SourceJob = importlib.import_module("external_npz_preprocessor.source_npz").SourceJob

    # 1. UI HTML 控件与默认 print_params.json 校验（原有树脂参数保持不变，PVA 独立默认值生效）
    html = _index_html()
    for elem_id in (
        "coreResinPvaExtrusionScale",
        "coreResinPvaFeed",
        "coreResinPvaCornerMinSpeedRatio",
        "coreResinPvaCornerSlowdown",
    ):
        assert elem_id in html
    assert "{{" not in html and "}}" not in html

    default_params = param_config.load_print_params()
    assert default_params.resin.extrusion_scale == pytest.approx(1.0, abs=1e-9)
    assert default_params.resin.feed_mm_s == pytest.approx(10.0, abs=1e-9)
    assert default_params.resin.first_layer_feed_mm_s == pytest.approx(10.0, abs=1e-9)
    assert default_params.resin.temperature_c == pytest.approx(240.0, abs=1e-9)
    assert default_params.fiber.temperature_c == pytest.approx(260.0, abs=1e-9)
    assert default_params.resin.pva_extrusion_scale == pytest.approx(1.08, abs=1e-9)
    assert default_params.resin.pva_feed_mm_s == pytest.approx(10.0, abs=1e-9)
    assert default_params.resin.pva_corner_slowdown_enabled is True
    assert default_params.resin.pva_corner_min_speed_ratio == pytest.approx(0.35, abs=1e-9)

    parsed_custom = _parse_core_process_params(
        {
            "core_resin_extrusion_scale": ["0.95"],
            "core_resin_feed": ["15.0"],
            "core_resin_first_layer_feed": ["7.5"],
            "core_resin_pva_extrusion_scale": ["1.12"],
            "core_resin_pva_feed": ["9.0"],
            "core_resin_pva_corner_slowdown": ["true"],
            "core_resin_pva_corner_min_speed_ratio": ["0.30"],
        },
        pp_mod,
    )
    assert parsed_custom.resin.pva_extrusion_scale == pytest.approx(1.12, abs=1e-9)
    assert parsed_custom.resin.pva_feed_mm_s == pytest.approx(9.0, abs=1e-9)
    assert parsed_custom.resin.pva_corner_slowdown_enabled is True
    assert parsed_custom.resin.pva_corner_min_speed_ratio == pytest.approx(0.30, abs=1e-9)
    assert parsed_custom.resin.first_layer_feed_mm_s == pytest.approx(7.5, abs=1e-9)

    # 2. 构造自由曲面支撑 + 本体抽样任务（2 层 PVA + 2 层 PLA）
    wing = _make_pitched_airfoil_wing_mesh()
    cfg = SliceConfig(
        slicing_kernel="prusa",
        layer_height=0.5,
        first_layer_height=0.5,
        line_width=2.0,
        perimeter_count=2,
        infill_pattern="rectilinear",
        infill_density=0.35,
        prusa_geometry=PrusaGeometryConfig(min_travel=True, infill_zigzag_one_stroke=True),
        prusa_support=PrusaSupportConfig(
            enabled=True,
            stage_before_part=True,
            curved_mode="freeform_conformal",
            pattern="rectilinear-grid",
            interface_layers=2,
        ),
    )
    res = build_freeform_curved_soluble_support_job(wing, cfg)
    pva_n = int(res.soluble_support_summary["pva_layer_count"])
    assert pva_n >= 2
    mapped_job = _source_npz_to_external_source_job(res.curved_source)
    core_job = external_source_job_to_core_source_job(mapped_job, default_abc=(0.0, 0.0, 0.0))
    sample_layers = [
        core_job.layers[0],
        core_job.layers[1],
        core_job.layers[pva_n],
        core_job.layers[pva_n + 1],
    ]
    sample_job = SourceJob(layers=sample_layers, meta=core_job.meta)

    def _export_layer_metrics(tag: str, params) -> dict[int, dict[str, float]]:
        out_dir = tmp_path / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f"{tag}_core.npz"
        export_runner.convert_source_job(
            sample_job,
            source_path=out_dir / "source.npz",
            output_path=out_p,
            params=params,
            reuse_parallel_workers=False,
        )
        files = sorted(out_dir.glob(f"{tag}_core*.npz"))
        assert files
        xs, ys, zs, es, layers, roles = [], [], [], [], [], []
        for f in files:
            assert npz_contract.validate_system_npz_contract(str(f)) == 1
            with np.load(f, allow_pickle=True) as d:
                inv_role = {
                    int(v): str(k)
                    for k, v in zip(
                        d["core_injection_role_vocab_keys"],
                        d["core_injection_role_vocab_vals"],
                    )
                }
                xs.append(np.asarray(d["x"], dtype=float))
                ys.append(np.asarray(d["y"], dtype=float))
                zs.append(np.asarray(d["z"], dtype=float))
                es.append(np.asarray(d["e"], dtype=float))
                layers.append(np.asarray(d["layer_index"], dtype=int))
                roles.extend(inv_role.get(int(rv), str(rv)) for rv in d["core_injection_role"])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        z = np.concatenate(zs)
        e = np.concatenate(es)
        layer = np.concatenate(layers)
        role_arr = np.asarray(roles)
        dt = float(params.dt)
        ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)
        de = np.diff(e)
        v = ds / dt
        de_ds = np.divide(de, ds, out=np.zeros_like(de), where=ds > 1e-6)
        is_print = (de > 1e-7) & (ds > 1e-5) & (role_arr[:-1] != "external_npz_primeline")
        metrics: dict[int, dict[str, float]] = {}
        for li in (0, 1, pva_n, pva_n + 1):
            idx = np.flatnonzero(is_print & (layer[:-1] == li))
            assert len(idx) > 100
            inner = idx[200:-200] if len(idx) > 500 else idx[20:-20]
            iv = v[inner]
            id_ds = de_ds[inner]
            cruise = float(np.percentile(iv, 90))
            low = float(np.percentile(iv, 2))
            fast_mask = iv >= 0.95 * cruise
            slow_mask = iv <= 0.55 * cruise
            metrics[li] = {
                "count": float(len(idx)),
                "cruise": cruise,
                "low": low,
                "deds_fast": float(np.median(id_ds[fast_mask])),
                "deds_slow": float(np.median(id_ds[slow_mask])) if np.any(slow_mask) else float("nan"),
            }
        return metrics

    m_def = _export_layer_metrics("default", default_params)
    # PVA L00/L01 巡航 10.0 mm/s，拐角平滑降速至 ~3.5 mm/s，且直道与拐角 dE/ds 严格体积守恒
    assert m_def[0]["cruise"] == pytest.approx(10.0, abs=0.25)
    assert m_def[0]["low"] == pytest.approx(3.5, abs=0.35)
    assert m_def[0]["deds_slow"] == pytest.approx(m_def[0]["deds_fast"], rel=0.02)
    assert m_def[1]["cruise"] == pytest.approx(10.0, abs=0.25)
    assert m_def[1]["low"] == pytest.approx(3.5, abs=0.35)
    # PLA 本体层保持 15.0 mm/s 巡航，且 PVA 相对 PLA 挤出倍率按 1.08 / 0.95 独立放大
    assert m_def[pva_n]["cruise"] == pytest.approx(15.0, abs=0.25)
    assert m_def[pva_n + 1]["cruise"] == pytest.approx(15.0, abs=0.25)
    ratio_pva_to_pla = m_def[0]["deds_fast"] / m_def[pva_n]["deds_fast"]
    assert ratio_pva_to_pla == pytest.approx(1.08 / 0.95, rel=0.04)

    # 首层速度调为 7.5 mm/s 时：PVA L00 巡航降为 7.5 mm/s（拐角同步按 0.35x 降到 2.625 mm/s），L01 保持 10.0 mm/s
    p_first = _parse_core_process_params({"core_resin_first_layer_feed": ["7.5"]}, pp_mod)
    m_first = _export_layer_metrics("first75", p_first)
    assert m_first[0]["cruise"] == pytest.approx(7.5, abs=0.25)
    assert m_first[0]["low"] == pytest.approx(7.5 * 0.35, abs=0.35)
    assert m_first[1]["cruise"] == pytest.approx(10.0, abs=0.25)

    # 关闭 PVA 拐角降速对照组：PVA 拐角维持 ~10 mm/s，且 PLA 本体点数与速度零变动
    p_noslow = _parse_core_process_params({"core_resin_pva_corner_slowdown": ["false"]}, pp_mod)
    m_noslow = _export_layer_metrics("noslow", p_noslow)
    assert m_noslow[0]["low"] >= 9.5
    assert m_noslow[1]["low"] >= 9.5
    assert m_noslow[pva_n]["count"] == m_def[pva_n]["count"]
    assert m_noslow[pva_n + 1]["count"] == m_def[pva_n + 1]["count"]
    assert m_noslow[pva_n]["cruise"] == pytest.approx(m_def[pva_n]["cruise"], abs=1e-6)


def test_pva_interface_layers_eliminate_sharp_turns_and_hairpins() -> None:
    from shapely.geometry import Point, Polygon, box

    from kuka_slicer.soluble_support_one_stroke import (
        audit_layer_non_overlapping,
        plan_smooth_conformal_interface_layer,
    )

    require_native()
    wing = _make_pitched_airfoil_wing_mesh()
    for iface_n in (2, 1):
        cfg = SliceConfig(
            slicing_kernel="prusa",
            layer_height=0.5,
            first_layer_height=0.5,
            line_width=2.0,
            perimeter_count=2,
            infill_pattern="rectilinear",
            infill_density=0.35,
            prusa_geometry=PrusaGeometryConfig(min_travel=True, infill_zigzag_one_stroke=True),
            prusa_support=PrusaSupportConfig(
                enabled=True,
                stage_before_part=True,
                curved_mode="freeform_conformal",
                pattern="rectilinear-grid",
                interface_layers=iface_n,
            ),
        )
        res = build_freeform_curved_soluble_support_job(wing, cfg)
        s = res.soluble_support_summary
        assert s["overlap_audit"]["self_crossing_count"] == 0
        assert s["overlap_audit"]["overlapping_segment_count"] == 0
        assert s["overhang_audit"]["unsupported_body_points"] == 0
        pva_n = int(s["pva_layer_count"])
        body_n = int(s["pva_body_layer_count"])
        for li in range(body_n, pva_n):
            arr = res.curved_source.arrays[f"layer_{li:04d}_R"]
            e_arr = res.curved_source.arrays[f"layer_{li:04d}_R_E"]
            assert arr.shape[0] == 1
            m = np.isfinite(arr[0, :, 0])
            pts = arr[0, m, :2]
            es = e_arr[0, m]
            assert np.all(np.diff(es) > 0.0)
            v = np.diff(pts, axis=0)
            lens = np.hypot(v[:, 0], v[:, 1])
            keep = lens > 1e-4
            v, lens = v[keep], lens[keep]
            u = v / lens[:, None]
            ang = np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0)))
            u_turns = sum(
                1 for k in range(1, len(u) - 1) if lens[k] < 5.0 and np.dot(u[k - 1], u[k + 1]) < -0.7
            )
            assert int(np.sum(ang >= 115.0)) == 0
            assert u_turns == 0
            assert float(np.max(ang)) <= 25.0
            # Interface tool orientation must follow the smooth conformal surface cleanly
            # with zero terraced-cliff negative B flips and zero zigzag sign reversals.
            xyz3 = arr[0, m, :3]
            abc = arr[0, m, 3:6]
            ds3 = np.linalg.norm(np.diff(xyz3, axis=0), axis=1)
            v3 = ds3 > 1e-4
            slope_b = np.diff(abc[:, 1])[v3] / ds3[v3]
            flips_b = int(
                np.sum((slope_b[:-1] * slope_b[1:] < 0.0) & (np.abs(slope_b[:-1]) > 0.25) & (np.abs(slope_b[1:]) > 0.25))
            )
            assert flips_b == 0
            assert float(np.min(abc[:, 1])) >= -0.5
            assert float(np.max(np.abs(abc[:, 2]))) <= 3.0

    # Verify arbitrary polygon robustness (circle, trapezoid, L-shape, narrow strip).
    shapes = (
        box(0.0, 0.0, 69.23, 140.0),
        box(0.0, 0.0, 120.0, 50.0),
        Point(35.0, 35.0).buffer(35.0, quad_segs=24),
        Polygon([(0.0, 0.0), (70.0, 0.0), (55.0, 110.0), (15.0, 110.0)]),
        box(0.0, 0.0, 80.0, 30.0).union(box(0.0, 0.0, 30.0, 90.0)),
        box(0.0, 0.0, 12.0, 80.0),
    )
    for poly in shapes:
        for mode in ("cross_fermat", "concentric_spiral"):
            for swap_xy in (False, True):
                runs, _ = plan_smooth_conformal_interface_layer(
                    poly,
                    pitch_mm=2.35 if mode == "concentric_spiral" else 2.80,
                    line_width=2.0,
                    swap_xy=swap_xy,
                    mode=mode,
                )
                paths = [r.points_xy for r in runs]
                assert len(paths) >= 1
                c, o = audit_layer_non_overlapping(paths)
                assert c == 0 and o == 0
                for pts in paths:
                    v = np.diff(pts, axis=0)
                    lens = np.hypot(v[:, 0], v[:, 1])
                    keep = lens > 1e-4
                    v, lens = v[keep], lens[keep]
                    if len(v) >= 2:
                        u = v / lens[:, None]
                        ang = np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0)))
                        assert int(np.sum(ang >= 115.0)) == 0


