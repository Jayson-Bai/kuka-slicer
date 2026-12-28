"""Tests for main-UI estimated print time KPI across all preview paths."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kuka_slicer.external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from kuka_slicer.slicer import SliceConfig
from kuka_slicer.ui_server import (
    _build_conformal_design_preview_payload,
    _index_html,
    _load_core_print_params,
    _preview_payload,
    _preview_payload_from_final_core_npz,
)


def _write_core_npz(
    path: Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    tool_id: np.ndarray,
    move_type: np.ndarray,
    event_flag: np.ndarray,
    event_type: np.ndarray,
    payload: np.ndarray,
    planned_time_s: np.ndarray | None = None,
) -> None:
    count = len(x)
    fields: dict[str, np.ndarray] = {
        "seq": np.arange(count, dtype=np.uint32),
        "x": np.asarray(x, dtype=np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "z": np.asarray(z, dtype=np.float32),
        "e": np.linspace(0.0, 5.0, count, dtype=np.float32),
        "tool_id": np.asarray(tool_id, dtype=np.uint8),
        "move_type": np.asarray(move_type, dtype=np.uint8),
        "event_flag": np.asarray(event_flag, dtype=np.uint8),
        "event_type": np.asarray(event_type, dtype=np.uint8),
        "payload": np.asarray(payload, dtype="S32"),
        "layer_index": np.zeros(count, dtype=np.uint32),
        "path_id": np.ones(count, dtype=np.uint32),
        "path_end_flag": np.zeros(count, dtype=np.uint8),
        "move_type_vocab_keys": np.array([b"TRAVEL", b"PRINT", b"EVENT"], dtype="S32"),
        "move_type_vocab_vals": np.array([0, 1, 4], dtype=np.uint8),
        "event_type_vocab_keys": np.array(
            [b"", b"tool_change_cf", b"tool_change_resin", b"cut", b"extrude_sync"],
            dtype="S32",
        ),
        "event_type_vocab_vals": np.array([0, 6, 7, 8, 9], dtype=np.uint8),
    }
    if planned_time_s is not None:
        fields["planned_time_s"] = np.asarray(planned_time_s, dtype=np.float32)
    np.savez_compressed(path, **fields)


def test_main_ui_includes_print_time_kpi_at_end_of_summary():
    html = _index_html()

    assert 'id="printTimeCard"' in html
    assert '<span id="printTimeLabel">预计打印时间</span>' in html
    assert '<strong id="printTime">-</strong>' in html
    assert (
        html.index('id="layers"')
        < html.index('id="outputName"')
        < html.index('id="executedInfillPattern"')
        < html.index('id="resinUsageCard"')
        < html.index('id="fiberUsageCard"')
        < html.index('id="printTimeCard"')
    )
    assert (
        "grid-template-columns: 64px minmax(0, 1.15fr) minmax(0, 0.9fr) minmax(0, 1.15fr) minmax(0, 0.78fr) minmax(0, 0.85fr);"
        in html
    )


def test_final_core_preview_print_time_matches_between_sidecar_and_standalone_npz(tmp_path: Path):
    npz_path = tmp_path / "sample_core.npz"
    # Trajectory rows + 2 tool changes + 2 sync_v1:2 cuts:
    # - cut #1 at t=20.0 -> extrude_sync at t=22.0 => overlap=2.0s => blocking=9.3s
    # - cut #2 at t=50.0 -> extrude_sync at t=63.0 => overlap=13.0s => blocking=0.0s
    # Total trajectory=120.0s, tool_changes=2*15=30.0s, blocking=9.3s => 159.3s.
    rows = [
        (0.0, 0.0, 0.5, 2, 1, 0, 0, b"", 0.0),
        (10.0, 0.0, 0.5, 2, 1, 0, 0, b"", 10.0),
        (10.0, 0.0, 0.5, 1, 4, 1, 6, b"1", 10.0),  # tool_change_cf
        (20.0, 0.0, 0.6, 1, 1, 0, 0, b"", 20.0),
        (20.0, 0.0, 0.6, 1, 4, 1, 8, b"1 sync_v1:2", 20.0),  # cut #1
        (20.0, 0.0, 20.6, 1, 0, 0, 0, b"", 22.0),
        (20.0, 0.0, 20.6, 1, 4, 1, 9, b"1 2 30000", 22.0),  # extrude_sync #1
        (30.0, 0.0, 0.6, 1, 1, 0, 0, b"", 50.0),
        (30.0, 0.0, 0.6, 1, 4, 1, 8, b"1 sync_v1:2", 50.0),  # cut #2
        (30.0, 0.0, 20.6, 1, 0, 0, 0, b"", 63.0),
        (30.0, 0.0, 20.6, 1, 4, 1, 9, b"1 2 30000", 63.0),  # extrude_sync #2
        (30.0, 0.0, 20.6, 2, 4, 1, 7, b"2", 63.0),  # tool_change_resin
        (40.0, 0.0, 1.0, 2, 1, 0, 0, b"", 120.0),
    ]
    _write_core_npz(
        npz_path,
        x=np.array([r[0] for r in rows]),
        y=np.array([r[1] for r in rows]),
        z=np.array([r[2] for r in rows]),
        tool_id=np.array([r[3] for r in rows]),
        move_type=np.array([r[4] for r in rows]),
        event_flag=np.array([r[5] for r in rows]),
        event_type=np.array([r[6] for r in rows]),
        payload=np.array([r[7] for r in rows]),
        planned_time_s=np.array([r[8] for r in rows]),
    )
    sidecar_path = tmp_path / "sample_core.timing.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "format": "rsi_print_timing",
                "version": 3,
                "total_planned_time_s": 120.0,
                "planned_cut_blocking_wait_time_s": 9.3,
                "planned_tool_change_count": 2,
                "planned_cut_count": 2,
                "cut_firmware_time_s": 11.3,
            }
        ),
        encoding="utf-8",
    )

    with_sidecar = _preview_payload_from_final_core_npz(npz_path, SliceConfig(line_width=2.0))
    pt_sidecar = with_sidecar["print_time"]
    assert pt_sidecar["source"] == "final"
    assert pt_sidecar["basis"] == "final_core_timing_sidecar"
    assert pt_sidecar["trajectory_seconds"] == pytest.approx(120.0)
    assert pt_sidecar["cut_blocking_wait_seconds"] == pytest.approx(9.3)
    assert pt_sidecar["tool_change_seconds"] == pytest.approx(30.0)
    assert pt_sidecar["total_seconds"] == pytest.approx(159.3)

    sidecar_path.unlink()
    standalone = _preview_payload_from_final_core_npz(npz_path, SliceConfig(line_width=2.0))
    pt_standalone = standalone["print_time"]
    assert pt_standalone["source"] == "final"
    assert pt_standalone["basis"] == "final_core_npz_planned_time"
    assert pt_standalone["total_seconds"] == pytest.approx(pt_sidecar["total_seconds"], abs=1e-3)
    assert pt_standalone["cut_blocking_wait_seconds"] == pytest.approx(9.3, abs=1e-3)
    assert pt_standalone["tool_change_count"] == 2
    assert pt_standalone["cut_count"] == 2


def test_final_core_preview_print_time_tracks_multipart_cut_sync_across_parts(tmp_path: Path):
    part0 = tmp_path / "multi_part0000.npz"
    part1 = tmp_path / "multi_part0001.npz"
    _write_core_npz(
        part0,
        x=np.array([0.0, 10.0, 10.0]),
        y=np.array([0.0, 0.0, 0.0]),
        z=np.array([0.6, 0.6, 0.6]),
        tool_id=np.array([1, 1, 1]),
        move_type=np.array([1, 1, 4]),
        event_flag=np.array([0, 0, 1]),
        event_type=np.array([0, 0, 8]),
        payload=np.array([b"", b"", b"1 sync_v1:2"]),
        planned_time_s=np.array([0.0, 30.0, 30.0]),
    )
    _write_core_npz(
        part1,
        x=np.array([10.0, 10.0, 20.0]),
        y=np.array([0.0, 0.0, 0.0]),
        z=np.array([20.6, 20.6, 0.6]),
        tool_id=np.array([1, 1, 1]),
        move_type=np.array([0, 4, 1]),
        event_flag=np.array([0, 1, 0]),
        event_type=np.array([0, 9, 0]),
        payload=np.array([b"", b"1 2 30000", b""]),
        planned_time_s=np.array([33.3, 33.3, 60.0]),
    )

    preview = _preview_payload_from_final_core_npz(part0, SliceConfig(line_width=2.0))
    pt = preview["print_time"]
    assert pt["basis"] == "final_core_npz_planned_time"
    assert pt["trajectory_seconds"] == pytest.approx(60.0, abs=1e-3)
    assert pt["cut_blocking_wait_seconds"] == pytest.approx(8.0, abs=1e-3)
    assert pt["total_seconds"] == pytest.approx(68.0, abs=1e-3)


def test_final_core_preview_print_time_falls_back_to_row_count_when_planned_time_absent(tmp_path: Path):
    npz_path = tmp_path / "legacy_core.npz"
    count = 1003
    event_flag = np.zeros(count, dtype=np.uint8)
    event_flag[[0, 500]] = 1  # 2 event rows => 1001 trajectory rows => 1000 * 0.004 = 4.0s
    _write_core_npz(
        npz_path,
        x=np.linspace(0.0, 50.0, count),
        y=np.zeros(count),
        z=np.full(count, 0.5),
        tool_id=np.full(count, 2),
        move_type=np.ones(count),
        event_flag=event_flag,
        event_type=np.zeros(count),
        payload=np.full(count, b""),
        planned_time_s=None,
    )

    preview = _preview_payload_from_final_core_npz(npz_path, SliceConfig(line_width=2.0))
    pt = preview["print_time"]
    assert pt["basis"] == "final_core_npz_row_count_fallback"
    assert pt["trajectory_seconds"] == pytest.approx(4.0)
    assert pt["total_seconds"] == pytest.approx(4.0)


def test_conformal_design_live_preview_emits_estimated_print_time_and_tracks_speed():
    params = {
        "part_length_mm": ["150"],
        "part_width_mm": ["60"],
        "part_height_mm": ["7"],
        "base_cell_size_mm": ["9"],
        "planar_part": ["true"],
        "curvature_x_enabled": ["false"],
        "curvature_y_enabled": ["false"],
        "bending_span_mm": ["70"],
    }
    defaults = _load_core_print_params()
    with_fiber = _build_conformal_design_preview_payload(params, core_params=defaults, fiber_enabled=True)
    resin_only = _build_conformal_design_preview_payload(params, core_params=defaults, fiber_enabled=False)

    pt_fiber = with_fiber["preview"]["print_time"]
    pt_resin = resin_only["preview"]["print_time"]
    assert pt_fiber is not None and pt_resin is not None
    assert pt_fiber["source"] == "estimate"
    assert pt_resin["source"] == "estimate"
    assert pt_fiber["total_seconds"] > pt_resin["total_seconds"] > 0.0
    assert pt_fiber["cut_count"] > 0
    assert pt_fiber["tool_change_count"] > 0
    assert pt_resin["cut_count"] == 0
    assert pt_resin["tool_change_count"] == 0

    from dataclasses import replace

    slower_core = replace(
        defaults,
        resin=replace(
            defaults.resin,
            feed_mm_s=defaults.resin.feed_mm_s * 0.5,
            first_layer_feed_mm_s=defaults.resin.first_layer_feed_mm_s * 0.5,
        ),
    )
    slower_resin = _build_conformal_design_preview_payload(params, core_params=slower_core, fiber_enabled=False)
    assert slower_resin["preview"]["print_time"]["total_seconds"] > pt_resin["total_seconds"]


def test_pre_core_source_preview_emits_estimated_print_time():
    job = ExternalSourceJob(
        material_paths=[
            MaterialPaths(
                0,
                "R",
                [np.array([[0.0, 0.0, 0.5], [100.0, 0.0, 0.5]], dtype=np.float64)],
            ),
            MaterialPaths(
                0,
                "F",
                [np.array([[0.0, 5.0, 0.6], [100.0, 5.0, 0.6]], dtype=np.float64)],
            ),
        ],
        travel_paths=[
            TravelPaths(
                0,
                [np.array([[100.0, 0.0, 0.5], [0.0, 5.0, 0.6]], dtype=np.float64)],
            )
        ],
        meta={},
    )
    preview = _preview_payload(None, SliceConfig(line_width=2.0), job)
    pt = preview["print_time"]
    assert pt is not None
    assert pt["source"] == "estimate"
    assert pt["basis"] == "pre_core_path_speed_estimate"
    assert pt["total_seconds"] > 0.0
    assert pt["cut_count"] == 1
    assert pt["tool_change_count"] == 1


def test_main_ui_print_time_js_formatting_and_kpi_updates():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute main-UI KPI JS")

    html = _index_html()
    begin = html.index("    function formatVolumeUsage(usage) {")
    end = html.index("    if (surfaceToolButtons['surface-preview'])", begin)
    snippet = html[begin:end]

    driver = f"""
    const mk = () => ({{ textContent: '', title: '', dataset: {{}} }});
    const resinUsageEl = mk();
    const fiberUsageEl = mk();
    const resinUsageCard = mk();
    const fiberUsageCard = mk();
    const resinUsageLabel = mk();
    const fiberUsageLabel = mk();
    const printTimeEl = mk();
    const printTimeCard = mk();
    const printTimeLabel = mk();
    {snippet}

    const formatted = {{
      zero: formatPrintDuration(0),
      sec45: formatPrintDuration(45),
      min18: formatPrintDuration(18 * 60 + 42),
      hr1: formatPrintDuration(3600 + 25 * 60 + 6),
      invalid: formatPrintDuration(NaN),
      negative: formatPrintDuration(-5),
    }};

    updateMaterialUsageKPI({{
      material_usage: {{
        source: 'final',
        resin: {{ volume_mm3: 28170, feed_mm: 11710, path_length_mm: 11710 }},
        fiber: {{ feed_mm: 14200, path_length_mm: 14200 }},
      }},
      print_time: {{
        source: 'final',
        basis: 'final_core_timing_sidecar',
        total_seconds: 1122.4,
      }},
    }});
    const finalState = {{
      text: printTimeEl.textContent,
      label: printTimeLabel.textContent,
      source: printTimeCard.dataset.source,
      title: printTimeCard.title,
    }};

    updateMaterialUsageKPI({{
      print_time: {{
        source: 'estimate',
        basis: 'pre_core_path_speed_estimate',
        total_seconds: 330,
      }},
    }});
    const preCoreState = {{
      text: printTimeEl.textContent,
      source: printTimeCard.dataset.source,
      resin: resinUsageEl.textContent,
      fiber: fiberUsageEl.textContent,
    }};

    updateMaterialUsageKPI({{}});
    const emptyState = {{
      text: printTimeEl.textContent,
      source: printTimeCard.dataset.source,
    }};

    console.log(JSON.stringify({{ formatted, finalState, preCoreState, emptyState }}));
    """
    proc = subprocess.run(
        [node, "-e", driver],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["formatted"] == {
        "zero": "00:00:00",
        "sec45": "00:00:45",
        "min18": "00:18:42",
        "hr1": "01:25:06",
        "invalid": "-",
        "negative": "-",
    }
    assert out["finalState"]["text"] == "00:18:42"
    assert out["finalState"]["label"] == "预计打印时间"
    assert out["finalState"]["source"] == "final"
    assert "00:18:42" in out["finalState"]["title"]
    assert out["preCoreState"] == {
        "text": "约 00:05:30",
        "source": "estimate",
        "resin": "-",
        "fiber": "-",
    }
    assert out["emptyState"] == {"text": "-", "source": "none"}


def test_golden_core_npz_preview_reports_consistent_print_time():
    golden_npz = Path("packages/offline_path_planner/handoff/golden/external-template-system.npz")
    if not golden_npz.is_file():
        pytest.skip("golden NPZ fixture not available")

    preview = _preview_payload_from_final_core_npz(golden_npz, SliceConfig(line_width=2.0))
    pt = preview["print_time"]
    assert pt["source"] == "final"
    assert pt["basis"] == "final_core_timing_sidecar"
    assert pt["trajectory_seconds"] == pytest.approx(172.772, abs=0.01)
    assert pt["tool_change_count"] == 3
    assert pt["tool_change_seconds"] == pytest.approx(45.0)
    assert pt["total_seconds"] == pytest.approx(217.772, abs=0.01)

