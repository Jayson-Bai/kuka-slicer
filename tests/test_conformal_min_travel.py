"""Regression tests for default minimum-travel optimization in conformal honeycombs."""

from __future__ import annotations

from itertools import permutations, product
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, box

from kuka_slicer.conformal_lattice.continuous_course import build_continuous_course_plan
from kuka_slicer.conformal_lattice.contracts import load_conformal_lattice_spec
from kuka_slicer.conformal_lattice.course_optimizer import optimize_block, route_length
from kuka_slicer.conformal_lattice.fiber_reinforcement import _continuous_boundary_router
from kuka_slicer.conformal_lattice.material_source import prepare_material_source
from kuka_slicer.fiber_travel import predict_resin_layer_end_wipe_xy
from kuka_slicer.surface_preview.server import conformal_lattice_config_payload
from kuka_slicer.ui_server import _SlicerUiHandler, _load_core_print_params


def _sample_params(*, planar: bool = False, phase: str = "centered", length: str = "150", width: str = "60", height: str = "7", cell: str = "9"):
    return {
        "part_length_mm": [length],
        "part_width_mm": [width],
        "part_height_mm": [height],
        "base_cell_size_mm": [cell],
        "continuous_course_phase": [phase],
        "planar_part": ["true" if planar else "false"],
        "curvature_x_enabled": ["false" if planar else "true"],
        "curvature_y_enabled": ["false" if planar else "true"],
        "surface_parameter_mode": ["tensile_centered_wave_count"],
        "amplitude_mm": ["1.5"],
        "wave_count_x": ["2.5"],
        "wave_count_y": ["0.5"],
        "surface_start_layer": ["2"],
        "surface_start_layer_semantics": ["first_nonzero_curvature_physical"],
        "layer_transition": ["linear"],
        "samples_x": ["25"],
        "samples_y": ["15"],
    }


def _travel_metrics(job):
    prev_end = None
    r_to_f_jumps: list[float] = []
    interlayer_jumps: list[float] = []
    intra_r = 0.0
    intra_f = 0.0
    for layer_idx in sorted({g.layer_index for g in job.material_paths}):
        rg = next(g for g in job.material_paths if g.layer_index == layer_idx and g.material == "R")
        fg = next((g for g in job.material_paths if g.layer_index == layer_idx and g.material == "F"), None)
        tg = next((g for g in job.travel_paths if g.layer_index == layer_idx), None)
        if prev_end is not None:
            interlayer_jumps.append(float(np.linalg.norm(rg.paths[0][0, :2] - prev_end)))
        r_end = rg.paths[-1][-1, :2]
        if tg is not None:
            fib_idx = set(job.meta.get("fiber_travel_path_indexes", {}).get(str(layer_idx), []))
            for ti, tp in enumerate(tg.paths):
                tlen = float(np.linalg.norm(np.diff(tp[:, :3], axis=0), axis=1).sum())
                if ti in fib_idx:
                    intra_f += tlen
                else:
                    intra_r += tlen
        if fg is not None:
            y_vals = np.concatenate([p[:, 1] for p in rg.paths])
            wipe = np.asarray(predict_resin_layer_end_wipe_xy(r_end, (float(y_vals.min()), float(y_vals.max()))))
            r_to_f_jumps.append(float(np.linalg.norm(fg.paths[0][0, :2] - wipe)))
            prev_end = fg.paths[-1][-1, :2]
        else:
            prev_end = r_end
    return {
        "intra_r": intra_r,
        "intra_f": intra_f,
        "r_to_f_total": sum(r_to_f_jumps),
        "r_to_f_max": max(r_to_f_jumps) if r_to_f_jumps else 0.0,
        "interlayer_total": sum(interlayer_jumps),
        "interlayer_max": max(interlayer_jumps) if interlayer_jumps else 0.0,
        "total": intra_r + intra_f + sum(r_to_f_jumps) + sum(interlayer_jumps),
    }


def _total_material_extrusion(job, material: str) -> float:
    total = 0.0
    for g in job.material_paths:
        if g.material != material:
            continue
        assert g.extrusion is not None
        for prof in g.extrusion:
            total += float(prof[-1] - prof[0])
    return total


def test_free_start_optimizer_matches_exhaustive_search_with_arbitrary_entry_costs():
    spec = SimpleNamespace(
        part={"length_mm": 150.0, "width_mm": 60.0},
        lattice={"base_cell_size_mm": 12.0, "wall_width_mm": 2.0},
    )
    plan = build_continuous_course_plan(spec)
    paths = [np.c_[p, np.ones(len(p)), np.zeros((len(p), 3))] for p in plan.paths_xy[:6]]
    ring = np.c_[
        np.array([[0, 0], [150, 0], [150, 60], [0, 60], [0, 0]], float),
        np.ones(5),
        np.zeros((5, 3)),
    ]
    router = _continuous_boundary_router((0, 0, 150, 60), [ring])
    wipe_xy = np.array([75.0, 65.0])
    entry_costs = np.array(
        [
            math.hypot(float(p[-1 if d else 0, 0]) - wipe_xy[0], float(p[-1 if d else 0, 1]) - wipe_xy[1])
            for p in paths
            for d in (0, 1)
        ],
        dtype=np.float64,
    )
    visits, report = optimize_block(paths, router, allow_any_start=True, entry_costs=entry_costs)

    states = list(product(range(len(paths)), (False, True)))
    first_pts = {s: paths[s[0]][-1 if s[1] else 0] for s in states}
    last_pts = {s: paths[s[0]][0 if s[1] else -1] for s in states}
    dist = lambda a, b: route_length(router.route(a, b))
    costs = {(a, b): dist(last_pts[a], first_pts[b]) for a in states for b in states if a[0] != b[0]}
    best = float("inf")
    for order in permutations(range(len(paths))):
        for dirs in product((False, True), repeat=len(paths)):
            tour = list(zip(order, dirs))
            first = tour[0]
            e_cost = float(entry_costs[2 * first[0] + int(first[1])])
            cand = e_cost + sum(costs[a, b] for a, b in zip(tour, tour[1:]))
            if cand < best:
                best = cand
    assert report["optimal"] is True
    assert report["after_mm"] == pytest.approx(best, abs=1e-9)
    assert len(visits) == len(paths)


@pytest.mark.parametrize("planar", [False, True])
def test_conformal_pipeline_enables_min_travel_by_default_and_slashes_interlayer_and_fiber_jumps(planar: bool):
    core = _load_core_print_params()
    cfg = conformal_lattice_config_payload(_sample_params(planar=planar))
    spec = load_conformal_lattice_spec(json.dumps(cfg).encode("utf-8"))

    # Default call: conformal_min_travel is not passed, must be enabled automatically.
    job_opt, _run_opt, _brim_opt, fib_opt = prepare_material_source(
        spec,
        core,
        {"conformal_fiber_enabled": ["true"], "prusa_brim_enabled": ["true"], "prusa_brim_width": ["8"], "prusa_brim_one_stroke": ["true"]},
    )
    job_off, _run_off, _brim_off, _fib_off = prepare_material_source(
        spec,
        core,
        {"conformal_fiber_enabled": ["true"], "conformal_min_travel": ["false"], "prusa_brim_enabled": ["true"], "prusa_brim_width": ["8"], "prusa_brim_one_stroke": ["true"]},
    )

    assert fib_opt.report["min_travel"]["enabled"] is True
    assert job_opt.meta["path_roles"]["R"]["0"][:2] == ["brim", "conformal_outer_boundary"]

    m_opt = _travel_metrics(job_opt)
    m_off = _travel_metrics(job_off)
    assert m_opt["interlayer_max"] < 2.0
    assert m_opt["interlayer_total"] < m_off["interlayer_total"] * 0.05
    assert m_opt["r_to_f_max"] <= 10.0
    assert m_opt["r_to_f_total"] < m_off["r_to_f_total"] * 0.2
    assert m_opt["total"] < m_off["total"] * 0.65

    # Exact material conservation: total resin & fiber extrusion must remain invariant.
    assert _total_material_extrusion(job_opt, "R") == pytest.approx(_total_material_extrusion(job_off, "R"), rel=1e-6, abs=1e-4)
    assert _total_material_extrusion(job_opt, "F") == pytest.approx(_total_material_extrusion(job_off, "F"), rel=1e-6, abs=1e-4)

    # All intra-layer resin and fiber travels stay strictly hole-safe (never cross interior pores).
    interior = box(1e-5, 1e-5, 150.0 - 1e-5, 60.0 - 1e-5)
    for tg in job_opt.travel_paths:
        for tp in tg.paths:
            assert not LineString(tp[:, :2]).intersects(interior)


def test_min_travel_penetrates_final_core_npz_export(tmp_path):
    params = _sample_params(planar=False, length="40", width="20", height="3", cell="5")
    params["amplitude_mm"] = ["0.4"]
    params["samples_x"] = ["12"]
    params["samples_y"] = ["8"]
    cfg = conformal_lattice_config_payload(params)
    handler = object.__new__(_SlicerUiHandler)
    handler.server_output_dir = tmp_path

    def _run_and_measure_core_travel(min_travel_flag: str | None) -> float:
        params = {"core_resin_layer_height": ["0.5"], "conformal_fiber_enabled": ["true"]}
        if min_travel_flag is not None:
            params["conformal_min_travel"] = [min_travel_flag]
        res = handler._handle_conformal_slice(
            "",
            request_data=(
                params,
                {"conformal_spec": ("curved.json", json.dumps(cfg).encode("utf-8"))},
            ),
        )
        assert res["fiber_reinforcement"]["min_travel"]["enabled"] is (min_travel_flag != "false")
        job_dir = tmp_path / res["download_url"].split("/")[-2]
        with np.load(job_dir / "conformal_lattice_core.npz", allow_pickle=False) as core:
            pts = np.column_stack((core["x"], core["y"], core["z"]))
            travel_mask = (core["move_type"] == 0) & (core["event_flag"] == 0)
            seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            return float(seg_len[travel_mask[1:]].sum())

    default_travel_mm = _run_and_measure_core_travel(None)
    off_travel_mm = _run_and_measure_core_travel("false")
    assert default_travel_mm < off_travel_mm
