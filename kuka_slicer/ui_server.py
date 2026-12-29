from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import asdict, replace
from email import policy
from email.parser import BytesParser
import hashlib
import html
import importlib
import json
import math
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse
from uuid import uuid4
import zipfile

import numpy as np

from .external_npz import (
    ExternalSourceJob,
    MaterialPaths,
    TravelPaths,
    external_source_job_to_core_source_job,
    write_external_source_npz,
)
from .cpu_limiter import limit_slicer_task
from .download_naming import honeycomb_download_filename
from .conformal_lattice.contracts import load_conformal_lattice_spec
from .conformal_lattice.solid_experiment import (
    SOLID_EXPERIMENT_FORMAT,
    build_solid_experiment_source_job,
    load_solid_experiment_spec,
)
from .fiber_interlayers import (
    DEFAULT_INITIAL_RESIN_ONLY_LAYERS,
    plan_flat_resin_interlayers,
)
from .fiber_travel import (
    make_fiber_after_resin_layer_hook,
    make_fiber_entry_candidates_hook,
    order_fiber_paths_min_travel,
    plan_fiber_interpath_travels,
    predict_resin_layer_end_wipe_xy,
)
from .gcode_legacy_postprocess import apply_legacy_resin_optimization
from .honeycomb_pathing import HoneycombPathingConfig

from .slicer import (
    DEFAULT_FIBER_LINE_WIDTH_MM,
    DEFAULT_FIBER_LAYER_HEIGHT_MM,
    DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT,
    DEFAULT_RESIN_INFILL_DENSITY_PERCENT,
    DEFAULT_RESIN_LAYER_HEIGHT_MM,
    DEFAULT_RESIN_LINE_WIDTH_MM,
    DEFAULT_RESIN_PLANNING_LINE_WIDTH_MM,
    DEFAULT_PRUSA_INFILL_ZIGZAG_ONE_STROKE,
    DEFAULT_PRUSA_MIN_INFILL_PATH_LENGTH_MM,
    DEFAULT_PRUSA_MIN_TRAVEL,
    DEFAULT_PRUSA_RAFT_CONTACT_DISTANCE_MM,
    DEFAULT_PRUSA_RAFT_EXPANSION_MM,
    DEFAULT_PRUSA_RAFT_FIRST_LAYER_DENSITY_PERCENT,
    DEFAULT_PRUSA_RAFT_FIRST_LAYER_EXPANSION_MM,
    DEFAULT_PRUSA_RAFT_LAYER_COUNT,
    DEFAULT_PRUSA_SUPPORT_CLOSING_RADIUS_MM,
    DEFAULT_PRUSA_SUPPORT_CONTACT_DISTANCE_MM,
    DEFAULT_PRUSA_SUPPORT_CURVED_FLAT_BASE_LAYERS,
    DEFAULT_PRUSA_SUPPORT_CURVED_GRID_STEP_MM,
    DEFAULT_PRUSA_SUPPORT_CURVED_MAX_SLOPE_DEG,
    DEFAULT_PRUSA_SUPPORT_CURVED_MAX_THICKNESS_RATIO,
    DEFAULT_PRUSA_SUPPORT_CURVED_MODE,
    DEFAULT_PRUSA_SUPPORT_CURVED_SMOOTH_SIGMA_MM,
    DEFAULT_PRUSA_SUPPORT_CURVED_XY_EXPANSION_MM,
    DEFAULT_PRUSA_SUPPORT_INTERFACE_LAYERS,
    DEFAULT_PRUSA_SUPPORT_INTERFACE_PATTERN,
    DEFAULT_PRUSA_SUPPORT_INTERFACE_SPACING_MM,
    DEFAULT_PRUSA_SUPPORT_PATTERN,
    DEFAULT_PRUSA_SUPPORT_PAUSE_PARK_OFFSET_X_MM,
    DEFAULT_PRUSA_SUPPORT_PAUSE_PARK_OFFSET_Y_MM,
    DEFAULT_PRUSA_SUPPORT_PAUSE_SAFE_LIFT_MM,
    DEFAULT_PRUSA_SUPPORT_SPACING_MM,
    DEFAULT_PRUSA_SUPPORT_STYLE,
    DEFAULT_PRUSA_SUPPORT_THRESHOLD_DEG,
    DEFAULT_PRUSA_SUPPORT_XY_SPACING_MM,
    DEFAULT_RAFT_LAYER_COUNT,
    DEFAULT_RAFT_OUTWARD_OFFSETS_MM,
    DEFAULT_RAFT_TOP_GAP_MM,
    PySLMConfig,
    PrusaGeometryConfig,
    PrusaRaftConfig,
    PrusaSupportConfig,
    RaftLayerConfig,
    SliceConfig,
    _intersect_mesh_at_z,
    _layer_z_values,
    _stitch_segments,
    add_raft_to_job,
    normalize_job_xy_origin,
    optimize_open_path_travel,
    orient_mesh_for_build_axis,
    recommended_geometry_tolerance,
    recommended_pyslm_strategy_defaults,
    slice_mesh_to_job,
)
from .stl_io import load_stl
from .surface_peak_collision import check_peak_surface_collision


MAX_SURFACE_PREVIEW_NPZ_BYTES = 256 * 1024 * 1024
PRINTHEAD_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "printhead"

DEFAULT_UI_RESIN_INFILL_OVERLAP_PERCENT = 0.0


def _solid_experiment_payload(payload: bytes) -> bool:
    """Select the solid experiment by its explicit format tag."""

    raw = json.loads(payload.decode("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("设计 JSON 必须是对象")
    return raw.get("format") == SOLID_EXPERIMENT_FORMAT


def _conformal_spec_ui_summary(payload: bytes, filename: str) -> dict[str, object]:
    """Validate a design-file selection before any geometry or Core work starts."""

    if _solid_experiment_payload(payload):
        spec = load_solid_experiment_spec(payload)
        return {
            "format": SOLID_EXPERIMENT_FORMAT,
            "source_provider": "double_sine",
            "design_kind": "solid_double_sine_experiment",
            "design_label": "双正弦实体实验",
            "file_name": _safe_filename(filename or "solid_double_sine_spec_v1.json"),
            "part": {
                "length_mm": float(spec.part["length_mm"]),
                "width_mm": float(spec.part["width_mm"]),
                "resin_layer_count": spec.resin_layer_count,
            },
            "fiber_reinforcement": {
                "enabled": True,
                "mode": "double_final_fiber_path_v1",
                "total_fiber_path_count": 2,
            },
            "source_surface_sha256": spec.source_sha256,
        }

    raw_header = json.loads(payload.decode("utf-8"))
    if isinstance(raw_header, dict) and raw_header.get("format") == "graded_surface_v1":
        raise ValueError(
            "该 JSON 是 STL 共形曲面映射配置（graded_surface_v1），不属于矩形蜂窝/双正弦实体设计文件。"
            "请查看右侧「Prusa 平面切片与导出」，在「共形曲面 JSON（可选）」中与对应 STL 一同上传并导出 Core NPZ。"
        )

    spec = load_conformal_lattice_spec(payload)
    if not spec.part or not spec.manufacturing:
        raise ValueError("请选择由蜂窝网格共形设计器导出的矩形实体 JSON")
    part = spec.part
    manufacturing = spec.manufacturing
    layer_height = float(manufacturing["layer_height_mm"])
    final_height = float(part["final_height_mm"])
    raw_fiber = spec.raw_config.get("fiber_reinforcement")
    fiber = raw_fiber if isinstance(raw_fiber, dict) else {}
    fiber_interfaces_reserved = (
        fiber.get("path_generation") == "disabled_pending_replacement"
        and "first_after_resin_layer_physical" in fiber
        and "last_after_resin_layer_physical" in fiber
    )
    is_planar = spec.source_provider == "planar"
    return {
        "format": "conformal_lattice_spec_v1",
        "source_provider": spec.source_provider,
        "design_kind": "planar_honeycomb" if is_planar else "conformal_honeycomb",
        "design_label": "平面蜂窝" if is_planar else "共形蜂窝",
        "file_name": _safe_filename(filename or "conformal_lattice_spec_v1.json"),
        "part": {
            "length_mm": float(part["length_mm"]),
            "width_mm": float(part["width_mm"]),
            "final_height_mm": final_height,
            "mapping_reference_layer_count": int(np.ceil(final_height / layer_height)),
        },
        "mapping_reference": {
            "layer_height_mm": layer_height,
            "nominal_bead_width_mm": float(manufacturing["nominal_bead_width_mm"]),
        },
        "lattice": {
            "wall_width_mm": float(spec.lattice["wall_width_mm"]),
            "wall_bead_count": int(spec.lattice["wall_bead_count"]),
            "base_cell_size_mm": float(spec.lattice["base_cell_size_mm"]),
        },
        "fiber_reinforcement": {
            "enabled": False,
            "reserved": fiber_interfaces_reserved,
            "path_generation": "disabled_pending_replacement" if fiber_interfaces_reserved else "not_configured",
            "after_resin_physical_layers": (
                [
                    int(fiber["first_after_resin_layer_physical"]),
                    int(fiber["last_after_resin_layer_physical"]),
                ]
                if fiber_interfaces_reserved
                else []
            ),
        },
        "source_surface_sha256": spec.source_sha256,
    }


class FiberTemplatePaths(list[list[list[float]]]):
    """Fiber geometry together with the declared XY coordinate and layer semantics."""

    def __init__(
        self,
        paths: list[list[list[float]]],
        *,
        coordinate_system: str | None,
        layer_placement: str | None = None,
    ) -> None:
        super().__init__(paths)
        self.coordinate_system = coordinate_system
        self.layer_placement = layer_placement


def _surface_preview_picker_state_path(output_dir: Path) -> Path:
    return output_dir / ".surface_preview_picker.json"


def _core_preview_picker_state_path(output_dir: Path) -> Path:
    return output_dir / ".core_preview_picker.json"


def _load_surface_preview_last_directory(state_path: Path) -> Path | None:
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        directory = raw.get("last_directory") if isinstance(raw, dict) else None
        candidate = Path(directory) if isinstance(directory, str) else None
        return candidate if candidate is not None and candidate.is_dir() else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _save_surface_preview_last_directory(state_path: Path, directory: Path) -> None:
    try:
        state_path.write_text(
            json.dumps({"last_directory": str(directory)}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        # Directory recall improves this local UI command but must never make
        # an otherwise valid NPZ preview fail to load.
        pass


def _choose_mapped_surface_npz_file(initial_directory: Path | None) -> Path | None:
    """Open the Windows picker for legacy mapped or conformal-path NPZ files."""

    if sys.platform != "win32":
        raise RuntimeError("native surface/conformal-NPZ picker is available only on Windows")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("无法加载 Windows 原生文件选择组件") from exc

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        selected = filedialog.askopenfilename(
            parent=root,
            title="选择映射曲面或共形格栅 NPZ",
            initialdir=(
                str(initial_directory)
                if initial_directory is not None and initial_directory.is_dir()
                else None
            ),
            filetypes=[("映射曲面或共形格栅 NPZ", "*.npz"), ("所有文件", "*.*")],
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def _choose_final_core_npz_file(initial_directory: Path | None) -> Path | None:
    """Open the Windows picker for a regular final Core trajectory NPZ."""

    if sys.platform != "win32":
        raise RuntimeError("native Core-NPZ picker is available only on Windows")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("无法加载 Windows 原生文件选择组件") from exc

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        selected = filedialog.askopenfilename(
            parent=root,
            title="选择 Core 导出 NPZ",
            initialdir=(
                str(initial_directory)
                if initial_directory is not None and initial_directory.is_dir()
                else None
            ),
            filetypes=[("Core 导出 NPZ", "*.npz"), ("所有文件", "*.*")],
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def _offline_planner_data_root() -> Path:
    return (
        Path(__file__).resolve().parent.parent
        / "packages"
        / "offline_path_planner"
        / "data"
    )


def _core_print_params_path() -> Path:
    return _offline_planner_data_root() / "external_npz_preprocessor" / "print_params.json"


def _prusa_params_path() -> Path:
    return _offline_planner_data_root() / "external_npz_preprocessor" / "prusa_params.json"


def _core_output_download_path(core_npz_path: Path) -> Path:
    """Return one real Core NPZ that the upper computer can inject.

    The core writer renames a one-part export to the requested NPZ path.  A
    split export keeps that same layout across ``*_partNNNN.npz`` files.  The
    upper computer only injects a file whose top level contains
    ``core_injection_manifest``, and a non-part filename does not pull in
    sibling parts.  Concatenate the split in part order instead of packaging
    it as a ZIP with an NPZ name.
    """

    if core_npz_path.is_file():
        return core_npz_path

    parts = sorted(core_npz_path.parent.glob(f"{core_npz_path.stem}_part*.npz"))
    if not parts:
        raise FileNotFoundError(f"core NPZ output was not written: {core_npz_path}")
    _merge_split_core_npz(parts, core_npz_path)
    return core_npz_path


def _load_core_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _merge_split_core_npz(parts: list[Path], destination: Path) -> None:
    """Write the split using the upper computer's part-reading rule.

    Row arrays are one-dimensional fields with the same length as ``seq``.
    Every other field is static metadata and must already be identical in
    every part; the injector rejects a split that violates either rule.
    """

    chunks = [_load_core_npz_arrays(path) for path in parts]
    first = chunks[0]
    keys = list(first)
    if "seq" not in first:
        raise ValueError(f"split Core NPZ is missing seq: {parts[0]}")
    row_count = len(first["seq"])
    row_keys = [
        key
        for key, value in first.items()
        if value.ndim == 1 and len(value) == row_count
    ]
    for index, chunk in enumerate(chunks):
        if set(chunk) != set(keys):
            raise ValueError(f"split Core NPZ part {index} schema differs")
        part_count = len(chunk["seq"])
        for key in row_keys:
            value = chunk[key]
            if value.ndim != 1 or len(value) != part_count:
                raise ValueError(
                    f"split Core NPZ part {index} field length mismatch: {key}"
                )
    static_keys = [key for key in keys if key not in set(row_keys)]
    for index, chunk in enumerate(chunks[1:], start=1):
        for key in static_keys:
            if not np.array_equal(first[key], chunk[key]):
                raise ValueError(
                    f"split Core NPZ part {index} static field differs: {key}"
                )
    merged = {
        key: (
            np.concatenate([chunk[key] for chunk in chunks])
            if key in set(row_keys)
            else first[key]
        )
        for key in keys
    }
    temporary = destination.with_name(f".{destination.name}.partial")
    try:
        _ensure_offline_planner_import_paths()
        npz_exporter_module = importlib.import_module("path_processing_core.npz_exporter")
        with temporary.open("wb") as handle:
            npz_exporter_module._save_npz_compressed_fast(handle, merged)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _core_download_filename(*, is_surface: bool, honeycomb_cell_size_mm: float | None) -> str:
    """Build the user-facing Core download name.

    Windows does not allow ``/`` in filenames, so the requested month/day
    portion uses a hyphen separator.  ``无蜂窝`` is explicit for ordinary
    planar exports that do not carry a conformal honeycomb cell size.
    """

    date_part = datetime.now().strftime("%m-%d")
    surface_part = "曲面" if is_surface else "平面"
    if honeycomb_cell_size_mm is not None and math.isfinite(float(honeycomb_cell_size_mm)):
        cell_part = f"{float(honeycomb_cell_size_mm):g}mm"
    else:
        cell_part = "无蜂窝"
    return f"{date_part}-{surface_part}-{cell_part}.npz"


def _materialize_core_download(
    download_path: Path,
    job_dir: Path,
    *,
    is_surface: bool,
    honeycomb_cell_size_mm: float | None,
    filename: str | None = None,
) -> Path:
    """Expose the Core artifact under the stable, user-facing filename."""

    target = job_dir / (
        filename or _core_download_filename(
            is_surface=is_surface,
            honeycomb_cell_size_mm=honeycomb_cell_size_mm,
        )
    )
    if target != download_path:
        shutil.copyfile(download_path, target)
    return target


def _conformal_debug_download_path(outputs: dict[str, Path], job_dir: Path) -> Path:
    """Package optional conformal intermediates without making them Core input.

    The source-path NPZ is useful for offline inspection, but the production
    conformal route deliberately adapts its in-memory path job directly to
    Core's ``SourceJob``.  Keeping this package opt-in avoids both the I/O
    cost and accidental reliance on a serialized source artifact.
    """

    expected = ("geometry", "paths")
    missing = [key for key in expected if not outputs.get(key, Path()).is_file()]
    if missing:
        raise FileNotFoundError(f"conformal debug intermediates were not written: {', '.join(missing)}")
    package_path = job_dir / "conformal_lattice_debug.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for key in expected:
            candidate = outputs[key]
            archive.write(candidate, arcname=candidate.name)
    return package_path


def _final_core_npz_parts(core_npz_path: Path) -> list[Path]:
    """Return the exact final Core files that the runtime would load."""

    if core_npz_path.is_file():
        part_match = re.fullmatch(r"(.+)_part\d+", core_npz_path.stem)
        if part_match is not None:
            parts = sorted(core_npz_path.parent.glob(f"{part_match.group(1)}_part*.npz"))
            if parts:
                return parts
        return [core_npz_path]
    parts = sorted(core_npz_path.parent.glob(f"{core_npz_path.stem}_part*.npz"))
    if not parts:
        raise FileNotFoundError(f"final Core NPZ was not written: {core_npz_path}")
    return parts


_PRINT_TIME_CUT_FIRMWARE_S = 11.3
_PRINT_TIME_TOOL_CHANGE_FIXED_S = 15.0
_PRINT_TIME_FALLBACK_DT_S = 0.004


def _timing_sidecar_path_for_core_npz(core_npz_path: Path) -> Path:
    """Resolve the sibling ``.timing.json`` path matching Core/C++ loader rules."""

    stem = core_npz_path.stem
    part_match = re.fullmatch(r"(.+)_part\d+", stem)
    if part_match is not None:
        stem = part_match.group(1)
    return core_npz_path.parent / f"{stem}.timing.json"


def _load_timing_sidecar_summary(core_npz_path: Path) -> dict[str, object] | None:
    """Load and validate an optional Core ``.timing.json`` sidecar."""

    sidecar = _timing_sidecar_path_for_core_npz(core_npz_path)
    if not sidecar.is_file():
        return None
    try:
        parsed = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    total = parsed.get("total_planned_time_s")
    if (
        not isinstance(total, (int, float))
        or isinstance(total, bool)
        or not math.isfinite(float(total))
        or float(total) < 0.0
    ):
        return None
    return parsed


def _polyline_3d_length_mm(points: object) -> float:
    """Return 3-D polyline length in millimeters for preview point lists."""

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 3:
        return 0.0
    xyz = arr[:, :3]
    if not np.all(np.isfinite(xyz)):
        return 0.0
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())


def _safe_positive_speed(value: object, fallback: float) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return fallback
    return speed if math.isfinite(speed) and speed > 0.0 else fallback


def _estimate_print_time_from_preview_layers(
    layers: list[dict[str, object]],
    *,
    core_params=None,
    basis: str = "path_speed_estimate",
) -> dict[str, object] | None:
    """Estimate total print duration (seconds) for pre-Core and live-design previews."""

    if not layers:
        return None
    core = core_params
    if core is None:
        try:
            core = _load_core_print_params()
        except Exception:  # noqa: BLE001
            core = None

    resin_cfg = getattr(core, "resin", None)
    fiber_cfg = getattr(core, "fiber", None)
    export_cfg = getattr(core, "export", None)

    resin_v = _safe_positive_speed(getattr(resin_cfg, "feed_mm_s", None), 15.0)
    resin_first_v = _safe_positive_speed(getattr(resin_cfg, "first_layer_feed_mm_s", None), 10.0)
    pva_v = _safe_positive_speed(getattr(resin_cfg, "pva_feed_mm_s", None), 10.0)
    fiber_v = _safe_positive_speed(getattr(fiber_cfg, "feed_mm_s", None), 15.0)
    fiber_first_v = _safe_positive_speed(getattr(fiber_cfg, "first_layer_feed_mm_s", None), fiber_v)
    travel_v = _safe_positive_speed(getattr(core, "travel_feed_mm_s", None), 20.0)
    travel_first_v = _safe_positive_speed(getattr(core, "first_layer_travel_feed_mm_s", None), 15.0)

    try:
        initial_tool_id = int(getattr(export_cfg, "initial_tool_id", 2))
    except (TypeError, ValueError):
        initial_tool_id = 2
    try:
        cut_lift_mm = max(0.0, float(getattr(export_cfg, "cut_lift_mm", 20.0)))
    except (TypeError, ValueError):
        cut_lift_mm = 20.0
    try:
        cut_retract_delay_s = max(0.0, float(getattr(export_cfg, "cut_retract_delay_s", 0.5)))
    except (TypeError, ValueError):
        cut_retract_delay_s = 0.5
    try:
        cut_travel_delay_s = max(0.0, float(getattr(export_cfg, "cut_travel_delay_s", 1.0)))
    except (TypeError, ValueError):
        cut_travel_delay_s = 1.0

    active_tool = initial_tool_id if initial_tool_id in (1, 2) else 2
    last_xyz: np.ndarray | None = None
    print_motion_s = 0.0
    travel_motion_s = 0.0
    total_path_length_mm = 0.0
    tool_change_count = 0
    cut_count = 0

    for layer_pos, layer in enumerate(layers):
        is_first_layer = layer_pos == 0
        layer_travel_v = travel_first_v if is_first_layer else travel_v
        explicit_travels = layer.get("travel_paths") or []
        has_explicit_travel = bool(explicit_travels)
        motion_paths = layer.get("motion_paths") or []

        def _account_segment(points: object, *, is_fiber: bool, role: str | None) -> None:
            nonlocal active_tool, last_xyz, print_motion_s, travel_motion_s
            nonlocal total_path_length_mm, tool_change_count, cut_count

            seg_len = _polyline_3d_length_mm(points)
            if seg_len <= 0.0:
                return
            arr = np.asarray(points, dtype=np.float64)
            start_xyz = arr[0, :3]
            end_xyz = arr[-1, :3]
            target_tool = 1 if is_fiber else 2
            if active_tool != target_tool:
                tool_change_count += 1
                active_tool = target_tool
            if not has_explicit_travel and last_xyz is not None:
                gap_mm = float(np.linalg.norm(start_xyz - last_xyz))
                if gap_mm > 1e-6:
                    travel_motion_s += gap_mm / layer_travel_v
            if is_fiber:
                speed = fiber_first_v if is_first_layer else fiber_v
                cut_count += 1
            elif role in {"soluble_support", "soluble_support_interface"}:
                speed = pva_v
            else:
                speed = resin_first_v if is_first_layer else resin_v
            print_motion_s += seg_len / speed
            total_path_length_mm += seg_len
            last_xyz = end_xyz

        if motion_paths:
            motion_has_fiber = False
            for entry in motion_paths:
                if not isinstance(entry, dict):
                    continue
                kind = entry.get("kind")
                pts = entry.get("points")
                if kind == "travel":
                    t_len = _polyline_3d_length_mm(pts)
                    if t_len > 0.0:
                        travel_motion_s += t_len / layer_travel_v
                        total_path_length_mm += t_len
                        arr = np.asarray(pts, dtype=np.float64)
                        last_xyz = arr[-1, :3]
                elif kind == "deposit":
                    role = str(entry.get("role") or "")
                    if role == "fiber":
                        motion_has_fiber = True
                    _account_segment(pts, is_fiber=(role == "fiber"), role=role)
            if not motion_has_fiber:
                for fp in layer.get("fiber_paths") or []:
                    _account_segment(fp, is_fiber=True, role="fiber")
        else:
            for rp in layer.get("resin_paths") or []:
                if isinstance(rp, dict):
                    _account_segment(rp.get("points"), is_fiber=False, role=str(rp.get("role") or ""))
                else:
                    _account_segment(rp, is_fiber=False, role=None)
            for fp in layer.get("fiber_paths") or []:
                _account_segment(fp, is_fiber=True, role="fiber")
            for tp in explicit_travels:
                t_len = _polyline_3d_length_mm(tp)
                if t_len > 0.0:
                    travel_motion_s += t_len / layer_travel_v
                    total_path_length_mm += t_len

    if total_path_length_mm <= 0.0:
        return None

    lift_time_s = cut_lift_mm / travel_v
    cut_per_event_s = max(_PRINT_TIME_CUT_FIRMWARE_S, lift_time_s) + cut_retract_delay_s + cut_travel_delay_s
    cut_total_s = float(cut_count) * cut_per_event_s
    tool_change_time_s = float(tool_change_count) * _PRINT_TIME_TOOL_CHANGE_FIXED_S
    trajectory_s = print_motion_s + travel_motion_s
    total_s = trajectory_s + cut_total_s + tool_change_time_s

    return {
        "source": "estimate",
        "basis": basis,
        "total_seconds": float(total_s),
        "trajectory_seconds": float(trajectory_s),
        "cut_blocking_wait_seconds": float(cut_total_s),
        "tool_change_seconds": float(tool_change_time_s),
        "cut_count": int(cut_count),
        "tool_change_count": int(tool_change_count),
        "cut_firmware_seconds": float(_PRINT_TIME_CUT_FIRMWARE_S),
        "tool_change_fixed_seconds": float(_PRINT_TIME_TOOL_CHANGE_FIXED_S),
    }


def _core_vocab_codes(data, keys_name: str, values_name: str, names: set[str]) -> set[int]:
    """Resolve named Core vocabulary entries without assuming numeric codes."""

    if keys_name in data.files and values_name in data.files:
        def _name(value) -> str:
            raw = value.item() if hasattr(value, "item") else value
            return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)

        return {
            int(value)
            for key, value in zip(data[keys_name], data[values_name])
            if _name(key).upper() in names
        }
    return set()


def _core_move_type_codes(data) -> set[int]:
    """Return vocabulary codes that represent deposited Core trajectory rows."""

    codes = _core_vocab_codes(
        data,
        "move_type_vocab_keys",
        "move_type_vocab_vals",
        {"PRINT", "PRINT_FIT"},
    )
    if codes:
        return codes
    # Legacy Core files use these stable numeric values when no vocabulary is
    # present.  Keep the fallback local to preview decoding.
    return {1, 3}


_FINAL_CORE_PREVIEW_MAX_POINTS = 16_000
_FINAL_CORE_PREVIEW_XYZ_TOLERANCE_MM = 0.02
_FINAL_CORE_PREVIEW_ORIENTATION_TOLERANCE_DEG = 0.25


def _kuka_abc_quaternion_rows(abc: np.ndarray) -> np.ndarray:
    """Vectorize KUKA ``Rz(A) @ Ry(B) @ Rx(C)`` for preview QA."""

    half = np.radians(np.asarray(abc, dtype=np.float64)) * 0.5
    ca, cb, cc = np.cos(half).T
    sa, sb, sc = np.sin(half).T
    quaternions = np.column_stack((
        ca * cb * cc + sa * sb * sc,
        ca * cb * sc - sa * sb * cc,
        ca * sb * cc + sa * cb * sc,
        sa * cb * cc - ca * sb * sc,
    ))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    return quaternions


def _preview_slerp_rows(
    start: np.ndarray,
    end: np.ndarray,
    fractions: np.ndarray,
) -> np.ndarray:
    """Return quaternion SLERP rows for error-bounded display sampling."""

    w0, x0, y0, z0 = float(start[0]), float(start[1]), float(start[2]), float(start[3])
    w1, x1, y1, z1 = float(end[0]), float(end[1]), float(end[2]), float(end[3])
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    if dot < 0.0:
        w1, x1, y1, z1, dot = -w1, -x1, -y1, -z1, -dot
    if dot > 1.0:
        dot = 1.0
    if dot > 1.0 - 1e-12:
        out = np.empty((fractions.shape[0], 4), dtype=np.float64)
        out[:, 0] = w0
        out[:, 1] = x0
        out[:, 2] = y0
        out[:, 3] = z0
        return out
    if dot > 1.0 - 1e-10:
        om = 1.0 - fractions
        rw = om * w0 + fractions * w1
        rx = om * x0 + fractions * x1
        ry = om * y0 + fractions * y1
        rz = om * z0 + fractions * z1
        inv_n = 1.0 / np.sqrt(rw * rw + rx * rx + ry * ry + rz * rz)
        out = np.empty((fractions.shape[0], 4), dtype=np.float64)
        out[:, 0] = rw * inv_n
        out[:, 1] = rx * inv_n
        out[:, 2] = ry * inv_n
        out[:, 3] = rz * inv_n
        return out
    angle = math.acos(dot)
    inv_sin = 1.0 / math.sin(angle)
    s0 = np.sin((1.0 - fractions) * angle) * inv_sin
    s1 = np.sin(fractions * angle) * inv_sin
    out = np.empty((fractions.shape[0], 4), dtype=np.float64)
    out[:, 0] = s0 * w0 + s1 * w1
    out[:, 1] = s0 * x0 + s1 * x1
    out[:, 2] = s0 * y0 + s1 * y1
    out[:, 3] = s0 * z0 + s1 * z1
    return out


def _collapse_preview_blocks_with_quaternions(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    qs: np.ndarray,
    anchor_mask: np.ndarray,
    block_size: int,
    pre_tol_sq: float,
    pre_orient_cos_min: float,
) -> np.ndarray:
    """Vectorized block pre-filter bounding BOTH XYZ chord error and quaternion SLERP error.

    Each collapsed block satisfies ``max_xyz_err <= sqrt(pre_tol_sq)`` AND
    ``min |dot(q_interp, q_actual)| >= pre_orient_cos_min`` (= ``cos(pre_orient_rad / 2)``).
    """
    count = len(px)
    n_blocks = (count - 1) // block_size
    if n_blocks < 2:
        return np.arange(count, dtype=np.int64)
    starts_b = np.arange(n_blocks, dtype=np.int64) * block_size
    ends_b = starts_b + block_size
    offsets = np.arange(1, block_size, dtype=np.int64)[None, :]
    idx_2d = starts_b[:, None] + offsets
    bx0 = px[starts_b][:, None]
    by0 = py[starts_b][:, None]
    bz0 = pz[starts_b][:, None]
    bcx = (px[ends_b] - px[starts_b])[:, None]
    bcy = (py[ends_b] - py[starts_b])[:, None]
    bcz = (pz[ends_b] - pz[starts_b])[:, None]
    csq = bcx * bcx + bcy * bcy + bcz * bcz
    bdx = px[idx_2d] - bx0
    bdy = py[idx_2d] - by0
    bdz = pz[idx_2d] - bz0
    pos_c = csq > 1e-24
    safe_csq = np.where(pos_c, csq, 1.0)
    bt = np.clip((bdx * bcx + bdy * bcy + bdz * bcz) / safe_csq, 0.0, 1.0)
    bt = np.where(pos_c, bt, offsets / float(block_size))
    bex = bdx - np.where(pos_c, bt * bcx, 0.0)
    bey = bdy - np.where(pos_c, bt * bcy, 0.0)
    bez = bdz - np.where(pos_c, bt * bcz, 0.0)
    max_err_sq = np.max(bex * bex + bey * bey + bez * bez, axis=1)
    has_anchor = np.any(anchor_mask[idx_2d], axis=1)
    xyz_ok = (max_err_sq <= pre_tol_sq) & (~has_anchor)
    if not np.any(xyz_ok):
        return np.arange(count, dtype=np.int64)

    # Check quaternion SLERP error only on blocks that already passed XYZ & anchor checks.
    cand_blocks = np.flatnonzero(xyz_ok)
    cb_starts = starts_b[cand_blocks]
    cb_ends = ends_b[cand_blocks]
    cb_idx = idx_2d[cand_blocks]
    cb_t = bt[cand_blocks]

    q0 = qs[cb_starts]  # (K, 4)
    q1 = qs[cb_ends]    # (K, 4)
    dot_e = (
        q0[:, 0] * q1[:, 0]
        + q0[:, 1] * q1[:, 1]
        + q0[:, 2] * q1[:, 2]
        + q0[:, 3] * q1[:, 3]
    )
    neg = dot_e < 0.0
    if np.any(neg):
        q1 = np.where(neg[:, None], -q1, q1)
        dot_e = np.where(neg, -dot_e, dot_e)
    dot_e = np.clip(dot_e, 0.0, 1.0)
    linear = dot_e > 1.0 - 1e-10
    ang = np.arccos(np.where(linear, 1.0, dot_e))[:, None]
    sin_ang = np.sin(ang)
    safe_sin = np.where(linear[:, None] | (np.abs(sin_ang) < 1e-15), 1.0, sin_ang)
    s0 = np.where(linear[:, None], 1.0 - cb_t, np.sin((1.0 - cb_t) * ang) / safe_sin)
    s1 = np.where(linear[:, None], cb_t, np.sin(cb_t * ang) / safe_sin)
    iw = s0 * q0[:, 0:1] + s1 * q1[:, 0:1]
    ix = s0 * q0[:, 1:2] + s1 * q1[:, 1:2]
    iy = s0 * q0[:, 2:3] + s1 * q1[:, 2:3]
    iz = s0 * q0[:, 3:4] + s1 * q1[:, 3:4]
    inorm = np.sqrt(iw * iw + ix * ix + iy * iy + iz * iz)
    qa = qs[cb_idx]  # (K, B-1, 4)
    dots = np.abs(iw * qa[:, :, 0] + ix * qa[:, :, 1] + iy * qa[:, :, 2] + iz * qa[:, :, 3]) / np.maximum(inorm, 1e-15)
    orient_ok = np.min(dots, axis=1) >= pre_orient_cos_min
    if not np.any(orient_ok):
        return np.arange(count, dtype=np.int64)
    keep_mask = np.ones(count, dtype=bool)
    keep_mask[cb_idx[orient_ok]] = False
    return np.flatnonzero(keep_mask)


def _collapse_preview_blocks(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    anchor_mask: np.ndarray,
    block_size: int,
    pre_tol_sq: float,
) -> np.ndarray:
    """Vectorized block pre-filter whose max chord error is bounded by ``sqrt(pre_tol_sq)``."""

    count = len(px)
    n_blocks = (count - 1) // block_size
    if n_blocks < 2:
        return np.arange(count, dtype=np.int64)
    starts_b = np.arange(n_blocks, dtype=np.int64) * block_size
    ends_b = starts_b + block_size
    offsets = np.arange(1, block_size, dtype=np.int64)[None, :]
    idx_2d = starts_b[:, None] + offsets
    bx0 = px[starts_b][:, None]
    by0 = py[starts_b][:, None]
    bz0 = pz[starts_b][:, None]
    bcx = (px[ends_b] - px[starts_b])[:, None]
    bcy = (py[ends_b] - py[starts_b])[:, None]
    bcz = (pz[ends_b] - pz[starts_b])[:, None]
    csq = bcx * bcx + bcy * bcy + bcz * bcz
    bdx = px[idx_2d] - bx0
    bdy = py[idx_2d] - by0
    bdz = pz[idx_2d] - bz0
    safe_csq = np.where(csq > 1e-24, csq, 1.0)
    bt = np.clip((bdx * bcx + bdy * bcy + bdz * bcz) / safe_csq, 0.0, 1.0)
    bt = np.where(csq > 1e-24, bt, 0.0)
    bex = bdx - bt * bcx
    bey = bdy - bt * bcy
    bez = bdz - bt * bcz
    max_err_sq = np.max(bex * bex + bey * bey + bez * bez, axis=1)
    has_anchor = np.any(anchor_mask[idx_2d], axis=1)
    collapsible = (max_err_sq <= pre_tol_sq) & (~has_anchor)
    if not np.any(collapsible):
        return np.arange(count, dtype=np.int64)
    keep_mask = np.ones(count, dtype=bool)
    keep_mask[idx_2d[collapsible]] = False
    return np.flatnonzero(keep_mask)


def _error_bounded_preview_indices(
    points: np.ndarray,
    *,
    mandatory_indices: np.ndarray | list[int] | tuple[int, ...] = (),
    xyz_tolerance_mm: float = _FINAL_CORE_PREVIEW_XYZ_TOLERANCE_MM,
    orientation_tolerance_deg: float = _FINAL_CORE_PREVIEW_ORIENTATION_TOLERANCE_DEG,
) -> np.ndarray:
    """Select source rows with bounded XYZ and quaternion interpolation error."""

    values = np.asarray(points, dtype=np.float64)
    count = len(values)
    if count <= 2:
        return np.arange(count, dtype=np.int64)
    px = np.ascontiguousarray(values[:, 0])
    py = np.ascontiguousarray(values[:, 1])
    pz = np.ascontiguousarray(values[:, 2])

    mandatory = np.asarray(mandatory_indices, dtype=np.int64)
    mandatory = mandatory[(mandatory >= 0) & (mandatory < count)]
    anchor_mask = np.zeros(count, dtype=bool)
    anchor_mask[0] = True
    anchor_mask[count - 1] = True
    if mandatory.size:
        anchor_mask[mandatory] = True

    # A distance-only simplifier can erase collinear backtracking entirely.
    # Preserve reversals from the final NPZ even when they fit inside the
    # display tolerance, including turns separated by stationary rows.
    edx = np.diff(px)
    edy = np.diff(py)
    edz = np.diff(pz)
    moving = np.flatnonzero((edx * edx + edy * edy + edz * edz) > 1e-18)
    if len(moving) > 1:
        m0 = moving[:-1]
        m1 = moving[1:]
        reversals = np.flatnonzero(
            (edx[m0] * edx[m1] + edy[m0] * edy[m1] + edz[m0] * edz[m1]) < 0.0
        )
        if reversals.size:
            anchor_mask[moving[reversals] + 1] = True
            anchor_mask[moving[reversals + 1]] = True

    tol = max(float(xyz_tolerance_mm), 1e-12)
    quaternions = (
        _kuka_abc_quaternion_rows(values[:, 3:6])
        if values.shape[1] >= 6
        else None
    )

    if quaternions is None:
        idx_map = np.arange(count, dtype=np.int64)
        cur_px, cur_py, cur_pz, cur_mask = px, py, pz, anchor_mask
        used_tol = 0.0
        # Multi-scale triangle-inequality-safe pre-filter: each collapsed block
        # stays within ``tol * frac``, leaving ``tol - used_tol`` for exact DP
        # so every original NPZ row remains strictly within ``xyz_tolerance_mm``.
        for block_size, frac in ((256, 0.05), (32, 0.05), (8, 0.05)):
            if len(cur_px) <= block_size * 2:
                continue
            sub = _collapse_preview_blocks(
                cur_px, cur_py, cur_pz, cur_mask, block_size, (tol * frac) ** 2
            )
            if len(sub) < len(cur_px):
                idx_map = idx_map[sub]
                cur_px = cur_px[sub]
                cur_py = cur_py[sub]
                cur_pz = cur_pz[sub]
                cur_mask = cur_mask[sub]
                used_tol += tol * frac
        dp_tol_sq = max(tol - used_tol, tol * 0.5) ** 2
        sub_anchors = np.flatnonzero(cur_mask).tolist()
        sub_selected = set(sub_anchors)
        stack = [(left, right) for left, right in zip(sub_anchors, sub_anchors[1:])]
        while stack:
            start, end = stack.pop()
            if end - start <= 1:
                continue
            x0 = float(cur_px[start])
            y0 = float(cur_py[start])
            z0 = float(cur_pz[start])
            cx = float(cur_px[end]) - x0
            cy = float(cur_py[end]) - y0
            cz = float(cur_pz[end]) - z0
            chord_sq = cx * cx + cy * cy + cz * cz
            s1 = start + 1
            dx = cur_px[s1:end] - x0
            dy = cur_py[s1:end] - y0
            dz = cur_pz[s1:end] - z0
            if chord_sq > 1e-24:
                t = (dx * cx + dy * cy + dz * cz) * (1.0 / chord_sq)
                np.clip(t, 0.0, 1.0, out=t)
                ex = dx - t * cx
                ey = dy - t * cy
                ez = dz - t * cz
                err_sq = ex * ex + ey * ey + ez * ez
            else:
                err_sq = dx * dx + dy * dy + dz * dz
            worst_offset = int(np.argmax(err_sq))
            if float(err_sq[worst_offset]) <= dp_tol_sq:
                continue
            split = s1 + worst_offset
            sub_selected.add(split)
            stack.append((start, split))
            stack.append((split, end))
        return idx_map[np.asarray(sorted(sub_selected), dtype=np.int64)]

    orient_tol = max(float(orientation_tolerance_deg), 1e-12)
    idx_map = np.arange(count, dtype=np.int64)
    cur_px, cur_py, cur_pz, cur_qs, cur_mask = px, py, pz, quaternions, anchor_mask
    used_tol = 0.0
    used_orient_tol = 0.0
    # Multi-scale triangle-inequality-safe pre-filter bounding both XYZ chord
    # error and quaternion SLERP angular error simultaneously.
    for block_size, frac in ((256, 0.05), (32, 0.05), (8, 0.05)):
        if len(cur_px) <= block_size * 2:
            continue
        pre_orient_cos = math.cos(math.radians(orient_tol * frac) * 0.5)
        sub = _collapse_preview_blocks_with_quaternions(
            cur_px,
            cur_py,
            cur_pz,
            cur_qs,
            cur_mask,
            block_size,
            (tol * frac) ** 2,
            pre_orient_cos,
        )
        if len(sub) < len(cur_px):
            idx_map = idx_map[sub]
            cur_px = cur_px[sub]
            cur_py = cur_py[sub]
            cur_pz = cur_pz[sub]
            cur_qs = cur_qs[sub]
            cur_mask = cur_mask[sub]
            used_tol += tol * frac
            used_orient_tol += orient_tol * frac

    dp_tol = max(tol - used_tol, tol * 0.5)
    dp_tol_sq = dp_tol * dp_tol
    dp_orient_tol = max(orient_tol - used_orient_tol, orient_tol * 0.5)
    anchors = np.flatnonzero(cur_mask).tolist()
    selected = set(anchors)

    # Phase 1: Pure-XYZ exact RDP pass first (zero SLERP/arccos work while breaking
    # large geometric corners, typically eliminating >85% of expensive SLERP calls).
    xyz_stack = [(left, right) for left, right in zip(anchors, anchors[1:])]
    while xyz_stack:
        start, end = xyz_stack.pop()
        if end - start <= 1:
            continue
        s1 = start + 1
        x0 = float(cur_px[start])
        y0 = float(cur_py[start])
        z0 = float(cur_pz[start])
        cx = float(cur_px[end]) - x0
        cy = float(cur_py[end]) - y0
        cz = float(cur_pz[end]) - z0
        chord_sq = cx * cx + cy * cy + cz * cz
        dx = cur_px[s1:end] - x0
        dy = cur_py[s1:end] - y0
        dz = cur_pz[s1:end] - z0
        if chord_sq > 1e-24:
            fractions = (dx * cx + dy * cy + dz * cz) * (1.0 / chord_sq)
            np.clip(fractions, 0.0, 1.0, out=fractions)
            ex = dx - fractions * cx
            ey = dy - fractions * cy
            ez = dz - fractions * cz
            err_sq = ex * ex + ey * ey + ez * ez
        else:
            err_sq = dx * dx + dy * dy + dz * dz
        worst_offset = int(np.argmax(err_sq))
        if float(err_sq[worst_offset]) <= dp_tol_sq:
            continue
        split = s1 + worst_offset
        selected.add(split)
        xyz_stack.append((start, split))
        xyz_stack.append((split, end))

    # Phase 2: One vectorized pass across all Phase-1 spans to check quaternion SLERP
    # error in bulk; only the rare spans exceeding ``dp_orient_tol`` enter the split stack.
    xyz_kept = np.asarray(sorted(selected), dtype=np.int64)
    orient_cos_ok = math.cos(math.radians(dp_orient_tol) * 0.5)
    stack: list[tuple[int, int]] = []
    if len(xyz_kept) >= 2:
        k_starts = xyz_kept[:-1]
        k_ends = xyz_kept[1:]
        k_lens = k_ends - k_starts - 1
        has_mid = k_lens > 0
        if has_mid.any():
            m_starts = k_starts[has_mid]
            m_ends = k_ends[has_mid]
            m_lens = k_lens[has_mid]
            total_mid = int(m_lens.sum())
            span_id = np.repeat(np.arange(len(m_starts), dtype=np.int64), m_lens)
            # Offsets 1..m_len inside each span
            cum_m = np.cumsum(m_lens)
            local_off = np.arange(total_mid, dtype=np.int64) - np.repeat(cum_m - m_lens, m_lens) + 1
            pt_idx = m_starts[span_id] + local_off

            x0_v = cur_px[m_starts[span_id]]
            y0_v = cur_py[m_starts[span_id]]
            z0_v = cur_pz[m_starts[span_id]]
            cx_v = cur_px[m_ends[span_id]] - x0_v
            cy_v = cur_py[m_ends[span_id]] - y0_v
            cz_v = cur_pz[m_ends[span_id]] - z0_v
            csq_v = cx_v * cx_v + cy_v * cy_v + cz_v * cz_v
            pos_v = csq_v > 1e-24
            dx_v = cur_px[pt_idx] - x0_v
            dy_v = cur_py[pt_idx] - y0_v
            dz_v = cur_pz[pt_idx] - z0_v
            safe_csq_v = np.where(pos_v, csq_v, 1.0)
            frac_v = np.where(
                pos_v,
                np.clip((dx_v * cx_v + dy_v * cy_v + dz_v * cz_v) / safe_csq_v, 0.0, 1.0),
                local_off / (m_lens[span_id] + 1.0),
            )

            # Vectorized SLERP per span endpoint pair
            q0_s = cur_qs[m_starts]
            q1_s = cur_qs[m_ends]
            dot_s = (
                q0_s[:, 0] * q1_s[:, 0]
                + q0_s[:, 1] * q1_s[:, 1]
                + q0_s[:, 2] * q1_s[:, 2]
                + q0_s[:, 3] * q1_s[:, 3]
            )
            neg_s = dot_s < 0.0
            if neg_s.any():
                q1_s = np.where(neg_s[:, None], -q1_s, q1_s)
                dot_s = np.where(neg_s, -dot_s, dot_s)
            np.clip(dot_s, 0.0, 1.0, out=dot_s)
            lin_s = dot_s > 1.0 - 1e-10
            ang_s = np.arccos(np.where(lin_s, 1.0, dot_s))
            sin_s = np.sin(ang_s)
            inv_sin_s = np.where(lin_s | (np.abs(sin_s) < 1e-15), 1.0, 1.0 / np.where(lin_s | (np.abs(sin_s) < 1e-15), 1.0, sin_s))

            lin_v = lin_s[span_id]
            ang_v = ang_s[span_id]
            inv_sin_v = inv_sin_s[span_id]
            s0_v = np.where(lin_v, 1.0 - frac_v, np.sin((1.0 - frac_v) * ang_v) * inv_sin_v)
            s1_v = np.where(lin_v, frac_v, np.sin(frac_v * ang_v) * inv_sin_v)
            iw_v = s0_v * q0_s[span_id, 0] + s1_v * q1_s[span_id, 0]
            ix_v = s0_v * q0_s[span_id, 1] + s1_v * q1_s[span_id, 1]
            iy_v = s0_v * q0_s[span_id, 2] + s1_v * q1_s[span_id, 2]
            iz_v = s0_v * q0_s[span_id, 3] + s1_v * q1_s[span_id, 3]
            inorm_v = np.sqrt(iw_v * iw_v + ix_v * ix_v + iy_v * iy_v + iz_v * iz_v)
            qa_v = cur_qs[pt_idx]
            dots_v = np.abs(
                iw_v * qa_v[:, 0] + ix_v * qa_v[:, 1] + iy_v * qa_v[:, 2] + iz_v * qa_v[:, 3]
            ) / np.maximum(inorm_v, 1e-15)
            bad_pts = dots_v < orient_cos_ok
            if bad_pts.any():
                bad_span_ids = np.unique(span_id[bad_pts])
                for b_id in bad_span_ids.tolist():
                    stack.append((int(m_starts[b_id]), int(m_ends[b_id])))

    inv_tol = 1.0 / dp_tol
    inv_orient_tol = 1.0 / dp_orient_tol
    while stack:
        start, end = stack.pop()
        if end - start <= 1:
            continue
        s1 = start + 1
        x0 = float(cur_px[start])
        y0 = float(cur_py[start])
        z0 = float(cur_pz[start])
        cx = float(cur_px[end]) - x0
        cy = float(cur_py[end]) - y0
        cz = float(cur_pz[end]) - z0
        chord_sq = cx * cx + cy * cy + cz * cz
        dx = cur_px[s1:end] - x0
        dy = cur_py[s1:end] - y0
        dz = cur_pz[s1:end] - z0
        if chord_sq > 1e-24:
            fractions = (dx * cx + dy * cy + dz * cz) * (1.0 / chord_sq)
            np.clip(fractions, 0.0, 1.0, out=fractions)
            ex = dx - fractions * cx
            ey = dy - fractions * cy
            ez = dz - fractions * cz
            xyz_err_sq = ex * ex + ey * ey + ez * ez
        else:
            fractions = np.arange(1, end - start, dtype=np.float64) / float(end - start)
            xyz_err_sq = dx * dx + dy * dy + dz * dz

        interpolated = _preview_slerp_rows(
            cur_qs[start], cur_qs[end], fractions
        )
        qs_mid = cur_qs[s1:end]
        orientation_dots = np.abs(
            interpolated[:, 0] * qs_mid[:, 0]
            + interpolated[:, 1] * qs_mid[:, 1]
            + interpolated[:, 2] * qs_mid[:, 2]
            + interpolated[:, 3] * qs_mid[:, 3]
        )
        min_dot = float(np.min(orientation_dots))
        max_xyz_sq = float(np.max(xyz_err_sq))
        if min_dot >= orient_cos_ok and max_xyz_sq <= dp_tol_sq:
            continue
        np.clip(orientation_dots, 0.0, 1.0, out=orientation_dots)
        orientation_errors = np.rad2deg(2.0 * np.arccos(orientation_dots))
        score = np.maximum(np.sqrt(xyz_err_sq) * inv_tol, orientation_errors * inv_orient_tol)
        worst_offset = int(np.argmax(score))
        if float(score[worst_offset]) <= 1.0:
            continue
        split = s1 + worst_offset
        selected.add(split)
        stack.append((start, split))
        stack.append((split, end))

    return idx_map[np.asarray(sorted(selected), dtype=np.int64)]


def _preview_mandatory_indices(
    path_ids: np.ndarray,
    path_end_flags: np.ndarray,
    extrusion: np.ndarray | None,
) -> np.ndarray:
    """Keep path boundaries and zero-E connector boundaries in the preview."""

    count = len(path_ids)
    mandatory: set[int] = {0, max(0, count - 1)}
    mandatory.update(np.flatnonzero(path_end_flags).tolist())
    changes = np.flatnonzero(path_ids[1:] != path_ids[:-1]) + 1
    for index in changes.tolist():
        mandatory.update((index - 1, index))
    if extrusion is not None and len(extrusion) == count and count > 1:
        zero_edges = np.abs(np.diff(extrusion)) <= 1e-9
        starts = np.flatnonzero(zero_edges & np.r_[True, ~zero_edges[:-1]])
        ends = np.flatnonzero(zero_edges & np.r_[~zero_edges[1:], True]) + 1
        mandatory.update(starts.tolist())
        mandatory.update(ends.tolist())
    return np.asarray(sorted(mandatory), dtype=np.int64)


def _use_native_prusa_gcode_for_core(
    config: SliceConfig,
    native_gcode: bytes | str | None,
) -> bool:
    """Return whether Core may consume the native Prusa G-code chain.

    The project-owned G-code postprocess applies Legacy infill continuity and,
    when selected, Brim one-stroke continuity to the parsed ``SourceJob``.
    Therefore ordinary Prusa jobs, including Brim jobs, retain G-code as the
    sole Core input representation.  Honeycomb remains a separate planner.
    """

    return (
        config.slicing_kernel == "prusa"
        and not config.honeycomb_pathing.enabled
        and not config.prusa_support.enabled
        and isinstance(native_gcode, (bytes, str))
    )


def _planning_mesh_for_gcode_source(mesh, config: SliceConfig):
    """Return geometry in the same frame as translated native Prusa G-code.

    The Prusa backend slices an oriented mesh and exposes the inverse of its
    temporary bed placement as ``native_gcode_translation_mm``.  Once that
    translation has been applied, SourceJob coordinates are in the oriented
    model frame.  Legacy avoidance geometry must use that frame as well.
    """

    return orient_mesh_for_build_axis(mesh, config.build_axis)


def _part_xy_center(mesh, build_axis: str) -> tuple[float, float]:
    """Use the oriented STL bounds, independent of generated print paths."""
    points = orient_mesh_for_build_axis(mesh, build_axis).triangles.reshape(-1, 3)
    center = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) * 0.5
    return float(center[0]), float(center[1])


def _part_xy_min(mesh, build_axis: str) -> tuple[float, float]:
    """Return the oriented STL minimum XY corner for stl_xy_min surface alignment."""
    points = orient_mesh_for_build_axis(mesh, build_axis).triangles.reshape(-1, 3)
    minimum = points[:, :2].min(axis=0)
    return float(minimum[0]), float(minimum[1])


def _preview_payload_from_core_source_job(
    mesh,
    config: SliceConfig,
    source_job,
    *,
    hide_startup_source_travel: bool = False,
    hide_initial_prusa_travel: bool = False,
) -> dict[str, object]:
    """Render the exact G-code SourceJob that is handed to Core."""

    material_paths = []
    travel_paths = []
    for layer in source_job.layers:
        if layer.resin_paths:
            material_paths.append(
                MaterialPaths(
                    layer.index,
                    "R",
                    [path.points for path in layer.resin_paths],
                    [path.extrusion for path in layer.resin_paths],
                )
            )
        if layer.fiber_paths:
            material_paths.append(
                MaterialPaths(
                    layer.index,
                    "F",
                    [path.points for path in layer.fiber_paths],
                    [path.extrusion for path in layer.fiber_paths],
                )
            )
        if layer.travel_paths:
            travel_paths.append(TravelPaths(layer.index, [path.points for path in layer.travel_paths]))
    return _preview_payload(
        mesh,
        config,
        ExternalSourceJob(material_paths=material_paths, travel_paths=travel_paths, meta=source_job.meta),
        hide_startup_source_travel=hide_startup_source_travel,
        hide_initial_prusa_travel=hide_initial_prusa_travel,
    )


def _preview_payload_from_final_core_npz(
    core_npz_path: Path,
    config: SliceConfig,
    *,
    primeline_enabled: bool = False,
    primeline_origin: tuple[float, float] | None = None,
    primeline_length_mm: float = 0.0,
    build_plate_size_mm: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Build the browser payload from the final Core NPZ, never from its source.

    Only non-event rows are considered because the runtime queue likewise does
    not emit trajectory points for event rows.  The browser receives direct
    samples of those final rows; it performs no Core-like fitting, smoothing,
    offsetting, or interpolation.  Stationary process rows (prime/retract/
    reset at a fixed XYZ) remain in the NPZ for runtime timing, but are not
    spatial paths and therefore are not rendered as deposition points.
    Display paths are an error-bounded subset of original NPZ rows; selected
    coordinates are never moved or regenerated, and the NPZ is never changed.
    """

    entries_by_layer: dict[int, list[dict[str, object]]] = {}
    material_z_bounds_by_layer: dict[int, dict[str, list[float]]] = {}
    fiber_cut_events_by_layer: dict[int, list[dict[str, object]]] = {}
    material_change_events_by_layer: dict[int, list[dict[str, object]]] = {}
    soluble_support_layer_set: set[int] = set()
    material_stages_payload: list[dict[str, object]] = []
    soluble_support_summary: dict[str, object] | None = None
    bounds = {
        "min_x": None,
        "max_x": None,
        "min_y": None,
        "max_y": None,
        "min_z": None,
        "max_z": None,
    }
    has_curved_deposition = False
    has_tool_orientation = False
    has_extrusion_e = False
    resin_feed_mm = 0.0
    resin_path_length_mm = 0.0
    soluble_feed_mm = 0.0
    soluble_path_length_mm = 0.0
    fiber_feed_mm = 0.0
    fiber_path_length_mm = 0.0
    source_npz_rows = 0
    non_event_row_count = 0
    npz_planned_time_max_s: float | None = None
    npz_tool_change_count = 0
    npz_cut_count = 0
    npz_cut_blocking_wait_s = 0.0
    pending_cut_time_s: float | None = None
    source_preview_points = 0
    display_preview_points = 0
    order = 0
    for path in _final_core_npz_parts(core_npz_path):
        with np.load(path, allow_pickle=False) as data:
            required = {"x", "y", "z", "tool_id", "move_type"}
            missing = sorted(required.difference(data.files))
            if missing:
                raise ValueError(f"final Core NPZ is missing fields: {', '.join(missing)}")

            x = np.asarray(data["x"], dtype=np.float64)
            y = np.asarray(data["y"], dtype=np.float64)
            z = np.asarray(data["z"], dtype=np.float64)
            count = len(x)
            source_npz_rows += count
            if count == 0:
                continue
            # The final-Core preview must carry the exported cumulative E
            # profile when it is available.  The browser derives both the
            # E/mm heat map and zero-extrusion connector styling from adjacent
            # values; its role alone cannot distinguish deposited PRINT rows
            # from a print-context connector with constant E.
            extrusion = None
            if "e" in data.files:
                candidate_extrusion = np.asarray(data["e"], dtype=np.float64)
                if candidate_extrusion.ndim == 1 and len(candidate_extrusion) == count:
                    extrusion = candidate_extrusion
            planned_time_arr = None
            if "planned_time_s" in data.files:
                candidate_pt = np.asarray(data["planned_time_s"], dtype=np.float64)
                if candidate_pt.ndim == 1 and len(candidate_pt) == count:
                    planned_time_arr = candidate_pt
                    finite_pt = candidate_pt[np.isfinite(candidate_pt) & (candidate_pt >= 0.0)]
                    if finite_pt.size:
                        part_max_pt = float(finite_pt.max())
                        npz_planned_time_max_s = (
                            part_max_pt
                            if npz_planned_time_max_s is None
                            else max(npz_planned_time_max_s, part_max_pt)
                        )
            tool_id = np.asarray(data["tool_id"], dtype=np.int64)
            move_type = np.asarray(data["move_type"], dtype=np.int64)
            event_flag = (
                np.asarray(data["event_flag"], dtype=np.int64)
                if "event_flag" in data.files
                else np.zeros(count, dtype=np.int64)
            )
            non_event_row_count += int(np.count_nonzero(event_flag != 1))
            if "event_type" in data.files:
                event_indices = np.flatnonzero(event_flag == 1)
                if event_indices.size:
                    ev_type_arr = np.asarray(data["event_type"], dtype=np.int64)
                    ev_payload_arr = data["payload"] if "payload" in data.files else None
                    tc_codes = _core_vocab_codes(
                        data,
                        "event_type_vocab_keys",
                        "event_type_vocab_vals",
                        {"TOOL_CHANGE_CF", "TOOL_CHANGE_RESIN"},
                    )
                    ev_cut_codes = _core_vocab_codes(
                        data,
                        "event_type_vocab_keys",
                        "event_type_vocab_vals",
                        {"CUT"},
                    )
                    sync_codes = _core_vocab_codes(
                        data,
                        "event_type_vocab_keys",
                        "event_type_vocab_vals",
                        {"EXTRUDE_SYNC"},
                    )
                    if tc_codes:
                        npz_tool_change_count += int(
                            np.count_nonzero(np.isin(ev_type_arr[event_indices], list(tc_codes)))
                        )
                    if ev_cut_codes:
                        npz_cut_count += int(
                            np.count_nonzero(np.isin(ev_type_arr[event_indices], list(ev_cut_codes)))
                        )
                    if (ev_cut_codes or sync_codes) and planned_time_arr is not None:
                        for ev_idx in event_indices.tolist():
                            code = int(ev_type_arr[ev_idx])
                            ev_time = float(planned_time_arr[ev_idx])
                            if not math.isfinite(ev_time):
                                continue
                            if code in ev_cut_codes:
                                raw_pl = ""
                                if ev_payload_arr is not None:
                                    item_pl = ev_payload_arr[ev_idx]
                                    raw_pl = (
                                        item_pl.decode("utf-8", errors="ignore")
                                        if isinstance(item_pl, bytes)
                                        else str(item_pl)
                                    )
                                if "sync_v1:2" in raw_pl.split():
                                    pending_cut_time_s = ev_time
                            elif code in sync_codes and pending_cut_time_s is not None:
                                overlap_s = max(0.0, ev_time - pending_cut_time_s)
                                npz_cut_blocking_wait_s += max(
                                    0.0,
                                    _PRINT_TIME_CUT_FIRMWARE_S - overlap_s,
                                )
                                pending_cut_time_s = None
            layer = np.asarray(
                data["preview_layer_index"]
                if "preview_layer_index" in data.files
                else data["layer_index"]
                if "layer_index" in data.files
                else np.zeros(count, dtype=np.int64),
                dtype=np.int64,
            )
            path_id = (
                np.asarray(data["path_id"], dtype=np.int64)
                if "path_id" in data.files
                else np.zeros(count, dtype=np.int64)
            )
            path_end = (
                np.asarray(data["path_end_flag"], dtype=np.int64)
                if "path_end_flag" in data.files
                else np.zeros(count, dtype=np.int64)
            )
            a = np.asarray(data["a"], dtype=np.float64) if "a" in data.files else None
            b = np.asarray(data["b"], dtype=np.float64) if "b" in data.files else None
            c = np.asarray(data["c"], dtype=np.float64) if "c" in data.files else None

            if "core_injection_manifest" in data.files and not soluble_support_layer_set:
                try:
                    raw_manifest = data["core_injection_manifest"]
                    manifest_text = (
                        raw_manifest.item()
                        if hasattr(raw_manifest, "item")
                        else str(raw_manifest)
                    )
                    if isinstance(manifest_text, bytes):
                        manifest_text = manifest_text.decode("utf-8", errors="ignore")
                    parsed_manifest = json.loads(str(manifest_text))
                    stages_info = (
                        parsed_manifest.get("material_stages_manifest")
                        if isinstance(parsed_manifest, dict)
                        else None
                    )
                    if isinstance(stages_info, dict):
                        raw_sol_layers = stages_info.get("soluble_support_layers", [])
                        if isinstance(raw_sol_layers, list):
                            soluble_support_layer_set.update(int(v) for v in raw_sol_layers)
                        if isinstance(stages_info.get("stages"), list):
                            material_stages_payload = list(stages_info["stages"])
                        if isinstance(stages_info.get("soluble_support"), dict):
                            soluble_support_summary = dict(stages_info["soluble_support"])
                except Exception:
                    pass

            cut_codes = _core_vocab_codes(
                data,
                "event_type_vocab_keys",
                "event_type_vocab_vals",
                {"CUT"},
            )
            if cut_codes and "event_type" in data.files:
                event_type = np.asarray(data["event_type"], dtype=np.int64)
                cut_mask = (
                    (event_flag == 1)
                    & np.isin(event_type, list(cut_codes))
                    & (tool_id == 1)
                    & np.isfinite(x)
                    & np.isfinite(y)
                    & np.isfinite(z)
                )
                for cut_index in np.flatnonzero(cut_mask):
                    fiber_cut_events_by_layer.setdefault(int(layer[cut_index]), []).append(
                        {
                            "point": [
                                float(x[cut_index]),
                                float(y[cut_index]),
                                float(z[cut_index]),
                            ],
                            "path_id": int(path_id[cut_index]),
                        }
                    )
            pause_mc_codes = _core_vocab_codes(
                data,
                "event_type_vocab_keys",
                "event_type_vocab_vals",
                {"PAUSE_MATERIAL_CHANGE"},
            )
            if pause_mc_codes and "event_type" in data.files:
                event_type_arr = np.asarray(data["event_type"], dtype=np.int64)
                pause_mask = (
                    (event_flag == 1)
                    & np.isin(event_type_arr, list(pause_mc_codes))
                    & np.isfinite(x)
                    & np.isfinite(y)
                    & np.isfinite(z)
                )
                payload_arr = data["payload"] if "payload" in data.files else None
                for pause_index in np.flatnonzero(pause_mask):
                    raw_pl = ""
                    if payload_arr is not None:
                        item_pl = payload_arr[pause_index]
                        raw_pl = (
                            item_pl.decode("utf-8", errors="ignore")
                            if isinstance(item_pl, bytes)
                            else str(item_pl)
                        ).strip()
                    material_change_events_by_layer.setdefault(int(layer[pause_index]), []).append(
                        {
                            "point": [
                                float(x[pause_index]),
                                float(y[pause_index]),
                                float(z[pause_index]),
                            ],
                            "payload": raw_pl or "PLA",
                        }
                    )

            valid = (
                (event_flag != 1)
                & np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
            )
            if not np.any(valid):
                continue

            valid_x, valid_y, valid_z = x[valid], y[valid], z[valid]
            for key, value in (
                ("min_x", valid_x.min()), ("max_x", valid_x.max()),
                ("min_y", valid_y.min()), ("max_y", valid_y.max()),
                ("min_z", valid_z.min()), ("max_z", valid_z.max()),
            ):
                bounds[key] = float(value) if bounds[key] is None else (
                    min(float(bounds[key]), float(value)) if key.startswith("min")
                    else max(float(bounds[key]), float(value))
                )

            include_abc = (
                a is not None
                and b is not None
                and c is not None
                and bool(np.any(np.abs(a[valid]) > 1e-9)
                         or np.any(np.abs(b[valid]) > 1e-9)
                         or np.any(np.abs(c[valid]) > 1e-9))
            )
            has_tool_orientation = has_tool_orientation or include_abc
            print_codes = _core_move_type_codes(data)
            is_print = np.isin(move_type, list(print_codes))
            wipe_codes = {
                int(value) for key, value in zip(
                    data["core_injection_role_vocab_keys"], data["core_injection_role_vocab_vals"],
                ) if (key.decode() if isinstance(key, bytes) else str(key)) == "resin_layer_end_wipe"
            } if "core_injection_role_vocab_keys" in data.files else set()
            is_wipe = (np.isin(data["core_injection_role"], list(wipe_codes)) & ~is_print
                       if wipe_codes and "core_injection_role" in data.files else np.zeros(count, dtype=bool))
            lead_in_codes = {
                int(value) for key, value in zip(
                    data["core_injection_role_vocab_keys"], data["core_injection_role_vocab_vals"],
                ) if (key.decode() if isinstance(key, bytes) else str(key)) == "fiber_lead_in_arc"
            } if "core_injection_role_vocab_keys" in data.files else set()
            if lead_in_codes and "core_injection_role" in data.files:
                lead_in_rows = np.isin(data["core_injection_role"], list(lead_in_codes)) & (~is_print) & (event_flag != 1)
                if np.any(lead_in_rows):
                    # Include row 0 (post_anchor) of the same dedicated arc path_id
                    # so the rendered quarter-circle arc starts right at P_lead.
                    lead_in_path_ids = np.unique(path_id[lead_in_rows])
                    is_fiber_lead_in = (~is_print) & (event_flag != 1) & np.isin(path_id, lead_in_path_ids)
                else:
                    is_fiber_lead_in = np.zeros(count, dtype=bool)
            else:
                is_fiber_lead_in = np.zeros(count, dtype=bool)
            indices = np.flatnonzero(valid)
            role_names = ("travel", "resin_wipe", "final_resin", "fiber", "soluble_support", "fiber_lead_in")
            is_soluble_layer = (
                np.isin(layer, list(soluble_support_layer_set))
                if soluble_support_layer_set
                else np.zeros(count, dtype=bool)
            )
            role_code = np.where(
                is_print & (tool_id == 1),
                3,
                np.where(
                    is_print & is_soluble_layer,
                    4,
                    np.where(
                        is_print,
                        2,
                        np.where(is_fiber_lead_in, 5, np.where(is_wipe, 1, 0)),
                    ),
                ),
            )
            v_layer = layer[indices]
            v_role = role_code[indices]
            v_tool = tool_id[indices]
            v_pid = path_id[indices]
            v_pend = path_end[indices]
            if len(indices) > 1:
                # Final NPZ path IDs describe Core command boundaries,
                # not a discontinuity in the RSI point sequence.  For
                # adjacent non-event Travel rows, join the browser path
                # across those metadata boundaries while retaining every
                # final XYZABC point.  This is intentionally display-only:
                # no avoidance waypoint, sequence value, or exported NPZ
                # row is changed.
                adj_travel = (v_role[:-1] == 0) & (v_role[1:] == 0)
                breaks = np.flatnonzero(
                    (indices[1:] != indices[:-1] + 1)
                    | (v_layer[1:] != v_layer[:-1])
                    | (v_role[1:] != v_role[:-1])
                    | (v_tool[1:] != v_tool[:-1])
                    | ((~adj_travel) & ((v_pid[1:] != v_pid[:-1]) | (v_pend[:-1] == 1)))
                ) + 1
                seg_starts = np.r_[0, breaks]
                seg_ends = np.r_[breaks, len(indices)]
            else:
                seg_starts = np.array([0], dtype=np.int64)
                seg_ends = np.array([len(indices)], dtype=np.int64)

            # Because ``indices[k] != indices[k-1] + 1`` always starts a new
            # segment, every segment is a contiguous slice ``[first:last)``.
            seg_specs: list[tuple[int, int, int, int]] = []
            for s_i, e_i in zip(seg_starts.tolist(), seg_ends.tolist()):
                first = int(indices[s_i])
                last = int(indices[e_i - 1]) + 1
                seg_specs.append((first, last, int(v_role[s_i]), int(v_layer[s_i])))

            def _decimate_segment(spec: tuple[int, int, int, int]):
                first, last, r_code, lay_idx = spec
                role = role_names[r_code]
                is_fiber = r_code == 3
                is_soluble = r_code == 4
                is_travel = r_code in (0, 1, 5)
                sx = x[first:last]
                sy = y[first:last]
                sz = z[first:last]
                seg_resin_feed = 0.0
                seg_resin_len = 0.0
                seg_soluble_feed = 0.0
                seg_soluble_len = 0.0
                seg_fiber_feed = 0.0
                seg_fiber_len = 0.0
                seg_has_e = False
                if not is_travel and (last - first) >= 2:
                    seg_ds = np.linalg.norm(
                        np.diff(np.column_stack((sx, sy, sz)), axis=0), axis=1
                    )
                    seg_e_raw = extrusion[first:last] if extrusion is not None else None
                    if seg_e_raw is not None:
                        seg_has_e = True
                        seg_de = np.diff(seg_e_raw)
                        pos = seg_de > 1e-12
                        if is_fiber:
                            seg_fiber_feed = float(seg_de[pos].sum())
                            seg_fiber_len = float(seg_ds[pos].sum())
                        elif is_soluble:
                            seg_soluble_feed = float(seg_de[pos].sum())
                            seg_soluble_len = float(seg_ds[pos].sum())
                        else:
                            seg_resin_feed = float(seg_de[pos].sum())
                            seg_resin_len = float(seg_ds[pos].sum())
                    else:
                        if is_fiber:
                            seg_fiber_len = float(seg_ds.sum())
                        elif is_soluble:
                            seg_soluble_len = float(seg_ds.sum())
                        else:
                            seg_resin_len = float(seg_ds.sum())
                if not is_travel and (
                    float(sx.max() - sx.min()) <= 1e-9
                    and float(sy.max() - sy.min()) <= 1e-9
                    and float(sz.max() - sz.min()) <= 1e-9
                ):
                    return (
                        None,
                        seg_has_e,
                        seg_resin_feed,
                        seg_resin_len,
                        seg_soluble_feed,
                        seg_soluble_len,
                        seg_fiber_feed,
                        seg_fiber_len,
                    )
                seg_curved = bool(not is_travel and float(sz.max() - sz.min()) > 1e-7)
                segment_extrusion = (
                    extrusion[first:last]
                    if not is_travel and extrusion is not None
                    else None
                )
                seg_z_bounds = None
                z_mat_key = "fiber" if is_fiber else ("soluble_support" if is_soluble else "resin")
                if not is_travel:
                    if segment_extrusion is not None:
                        depositing_edges = np.flatnonzero(
                            np.diff(segment_extrusion) > 1e-12
                        )
                        if depositing_edges.size:
                            dep_mask = np.zeros(last - first, dtype=bool)
                            dep_mask[depositing_edges] = True
                            dep_mask[depositing_edges + 1] = True
                            heights = sz[dep_mask]
                            seg_z_bounds = (
                                z_mat_key,
                                float(heights.min()),
                                float(heights.max()),
                            )
                    elif last > first:
                        seg_z_bounds = (
                            z_mat_key,
                            float(sz.min()),
                            float(sz.max()),
                        )

                point_columns = [sx, sy, sz]
                if include_abc:
                    point_columns.extend((a[first:last], b[first:last], c[first:last]))
                point_array = np.column_stack(point_columns)
                mandatory = _preview_mandatory_indices(
                    path_id[first:last],
                    path_end[first:last],
                    segment_extrusion,
                )
                display_indices = _error_bounded_preview_indices(
                    point_array,
                    mandatory_indices=mandatory,
                )
                points = point_array[display_indices].tolist()
                source_extrusion = (
                    segment_extrusion[display_indices].tolist()
                    if segment_extrusion is not None
                    else None
                )
                return (
                    (
                        lay_idx,
                        role,
                        is_travel,
                        int(path_id[first]),
                        len(point_array),
                        seg_curved,
                        seg_z_bounds,
                        points,
                        source_extrusion,
                    ),
                    seg_has_e,
                    seg_resin_feed,
                    seg_resin_len,
                    seg_soluble_feed,
                    seg_soluble_len,
                    seg_fiber_feed,
                    seg_fiber_len,
                )

            # Decimate sequentially: Python-heavy RDP loops contend on the GIL under
            # ThreadPoolExecutor and run faster without cross-thread lock overhead.
            decimated_segments = [_decimate_segment(spec) for spec in seg_specs]

            for item in decimated_segments:
                seg_result, seg_has_e, s_rf, s_rl, s_sf, s_sl, s_ff, s_fl = item
                if seg_has_e:
                    has_extrusion_e = True
                resin_feed_mm += s_rf
                resin_path_length_mm += s_rl
                soluble_feed_mm += s_sf
                soluble_path_length_mm += s_sl
                fiber_feed_mm += s_ff
                fiber_path_length_mm += s_fl
                if seg_result is None:
                    continue
                (
                    lay_idx,
                    role,
                    is_travel,
                    seg_path_id,
                    src_len,
                    seg_curved,
                    seg_z_bounds,
                    points,
                    source_extrusion,
                ) = seg_result
                if seg_curved:
                    has_curved_deposition = True
                if seg_z_bounds is not None:
                    material, z_lo, z_hi = seg_z_bounds
                    layer_bounds = material_z_bounds_by_layer.setdefault(lay_idx, {})
                    previous_bounds = layer_bounds.get(
                        material, [float("inf"), float("-inf")]
                    )
                    layer_bounds[material] = [
                        min(previous_bounds[0], z_lo),
                        max(previous_bounds[1], z_hi),
                    ]
                source_preview_points += src_len
                display_preview_points += len(points)
                chunks = (
                    _preview_path_chunks(
                        points,
                        source_extrusion,
                        max_points=_FINAL_CORE_PREVIEW_MAX_POINTS,
                    )
                    if not is_travel
                    else [(points, None)]
                )
                for chunk_points, chunk_extrusion in chunks:
                    entry: dict[str, object] = {
                        "kind": "travel" if is_travel else "deposit",
                        "role": role,
                        "points": chunk_points,
                        "path_id": seg_path_id,
                        "order": order,
                    }
                    if chunk_extrusion is not None:
                        entry["extrusion"] = chunk_extrusion
                    entries_by_layer.setdefault(lay_idx, []).append(entry)
                    order += 1

    all_entries = [entry for entries in entries_by_layer.values() for entry in entries]
    if not all_entries:
        raise ValueError("final Core NPZ contains no displayable trajectory rows")
    layers = []
    for layer_index in sorted(entries_by_layer):
        entries = entries_by_layer[layer_index]
        resin_paths = []
        for entry in entries:
            if entry["role"] not in {"final_resin", "soluble_support"}:
                continue
            resin_path = {"role": entry["role"], "points": entry["points"]}
            if "extrusion" in entry:
                resin_path["extrusion"] = entry["extrusion"]
            resin_paths.append(resin_path)
        fiber_paths = [
            entry["points"] for entry in entries if entry["role"] == "fiber"
        ]
        fiber_lead_in_paths = [
            entry["points"] for entry in entries if entry["role"] == "fiber_lead_in"
        ]
        travel_paths = [
            entry["points"] for entry in entries if entry["role"] in {"travel", "resin_wipe"}
        ]
        layer_stage_role = (
            "support_pva"
            if layer_index in soluble_support_layer_set
            else ("part_pla" if soluble_support_layer_set else None)
        )
        layers.append(
            {
                "index": layer_index,
                "stage_role": layer_stage_role,
                "resin_paths": resin_paths,
                "fiber_paths": fiber_paths,
                "fiber_lead_in_paths": fiber_lead_in_paths,
                "fiber_cut_events": fiber_cut_events_by_layer.get(layer_index, []),
                "material_change_events": material_change_events_by_layer.get(layer_index, []),
                "travel_paths": travel_paths,
                "motion_paths": entries,
                "material_z_bounds_mm": material_z_bounds_by_layer.get(layer_index, {}),
            }
        )

    planning_line_width = (
        config.line_width
        if config.slicing_kernel != "legacy" or config.planning_line_width is None
        else config.planning_line_width
    )
    # The part origin is an explicit Core parameter: it is the geometric
    # center of the part in print-plane coordinates.  Do not infer it from
    # final PRINT rows because the same NPZ also contains Primeline and other
    # startup paths, which would shift the marker away from the requested
    # part placement.
    part_origin = [float(config.start_x_mm), float(config.start_y_mm)]
    build_plate_payload: dict[str, float] | None = None
    if build_plate_size_mm is not None:
        plate_x = float(build_plate_size_mm[0])
        plate_y = float(build_plate_size_mm[1])
        if math.isfinite(plate_x) and math.isfinite(plate_y) and plate_x > 0.0 and plate_y > 0.0:
            build_plate_payload = {"width_mm": plate_x, "depth_mm": plate_y}
    if bounds["min_x"] is not None:
        min_z = float(bounds["min_z"] or 0.0)
        _expand_bounds(bounds, part_origin[0], part_origin[1], min_z)
        bounds["min_x"] = min(float(bounds["min_x"]), 0.0)
        bounds["max_x"] = max(float(bounds["max_x"]), 0.0)
        bounds["min_y"] = min(float(bounds["min_y"]), 0.0)
        bounds["max_y"] = max(float(bounds["max_y"]), 0.0)
        if build_plate_payload is not None:
            _expand_bounds(bounds, 0.0, 0.0, min_z)
            _expand_bounds(
                bounds,
                build_plate_payload["width_mm"],
                build_plate_payload["depth_mm"],
                min_z,
            )
    from .conformal_lattice.material_estimate import (
        RESIN_FILAMENT_AREA_MM2,
        RESIN_FILAMENT_DIAMETER_MM,
    )

    material_usage = {
        "source": "final",
        "basis": (
            "final_core_npz_print_positive_delta_e"
            if has_extrusion_e
            else "final_core_npz_path_length_only"
        ),
        "filament_diameter_mm": float(RESIN_FILAMENT_DIAMETER_MM),
        "resin": {
            "feed_mm": float(resin_feed_mm) if has_extrusion_e else None,
            "volume_mm3": (
                float(resin_feed_mm * RESIN_FILAMENT_AREA_MM2) if has_extrusion_e else None
            ),
            "path_length_mm": float(resin_path_length_mm),
        },
        "soluble_support": {
            "feed_mm": float(soluble_feed_mm) if has_extrusion_e else None,
            "volume_mm3": (
                float(soluble_feed_mm * RESIN_FILAMENT_AREA_MM2) if has_extrusion_e else None
            ),
            "path_length_mm": float(soluble_path_length_mm),
        },
        "fiber": {
            "feed_mm": float(fiber_feed_mm) if has_extrusion_e else None,
            "path_length_mm": float(fiber_path_length_mm),
        },
    }
    timing_sidecar = _load_timing_sidecar_summary(core_npz_path)
    cut_firmware_s = _PRINT_TIME_CUT_FIRMWARE_S
    if timing_sidecar is not None:
        trajectory_time_s = max(0.0, float(timing_sidecar["total_planned_time_s"]))
        raw_fw = timing_sidecar.get("cut_firmware_time_s")
        if (
            isinstance(raw_fw, (int, float))
            and not isinstance(raw_fw, bool)
            and math.isfinite(float(raw_fw))
            and float(raw_fw) >= 0.0
        ):
            cut_firmware_s = float(raw_fw)
        raw_cut_blocking = timing_sidecar.get("planned_cut_blocking_wait_time_s")
        if (
            isinstance(raw_cut_blocking, (int, float))
            and not isinstance(raw_cut_blocking, bool)
            and math.isfinite(float(raw_cut_blocking))
            and float(raw_cut_blocking) >= 0.0
        ):
            cut_blocking_wait_s = float(raw_cut_blocking)
        else:
            cut_blocking_wait_s = float(npz_cut_blocking_wait_s)
        raw_tc = timing_sidecar.get("planned_tool_change_count")
        if (
            isinstance(raw_tc, (int, float))
            and not isinstance(raw_tc, bool)
            and math.isfinite(float(raw_tc))
            and int(raw_tc) >= 0
        ):
            tool_change_count = int(raw_tc)
        else:
            tool_change_count = int(npz_tool_change_count)
        raw_cut = timing_sidecar.get("planned_cut_count")
        if (
            isinstance(raw_cut, (int, float))
            and not isinstance(raw_cut, bool)
            and math.isfinite(float(raw_cut))
            and int(raw_cut) >= 0
        ):
            cut_count = int(raw_cut)
        else:
            cut_count = int(npz_cut_count)
        print_time_basis = "final_core_timing_sidecar"
    elif npz_planned_time_max_s is not None:
        trajectory_time_s = max(0.0, float(npz_planned_time_max_s))
        cut_blocking_wait_s = float(npz_cut_blocking_wait_s)
        tool_change_count = int(npz_tool_change_count)
        cut_count = int(npz_cut_count)
        print_time_basis = "final_core_npz_planned_time"
    else:
        trajectory_time_s = max(0, non_event_row_count - 1) * _PRINT_TIME_FALLBACK_DT_S
        cut_blocking_wait_s = float(npz_cut_blocking_wait_s)
        tool_change_count = int(npz_tool_change_count)
        cut_count = int(npz_cut_count)
        print_time_basis = "final_core_npz_row_count_fallback"

    tool_change_time_s = float(tool_change_count) * _PRINT_TIME_TOOL_CHANGE_FIXED_S
    total_print_time_s = trajectory_time_s + cut_blocking_wait_s + tool_change_time_s
    print_time = {
        "source": "final",
        "basis": print_time_basis,
        "total_seconds": float(total_print_time_s),
        "trajectory_seconds": float(trajectory_time_s),
        "cut_blocking_wait_seconds": float(cut_blocking_wait_s),
        "tool_change_seconds": float(tool_change_time_s),
        "cut_count": int(cut_count),
        "tool_change_count": int(tool_change_count),
        "cut_firmware_seconds": float(cut_firmware_s),
        "tool_change_fixed_seconds": float(_PRINT_TIME_TOOL_CHANGE_FIXED_S),
    }
    return {
        "bounds": bounds,
        "material_usage": material_usage,
        "print_time": print_time,
        "material_stages": material_stages_payload,
        "soluble_support": soluble_support_summary,
        "origin": [0.0, 0.0],
        "part_origin": part_origin,
        "build_plate": build_plate_payload,
        "primeline_origin": (
            [float(primeline_origin[0]), float(primeline_origin[1])]
            if primeline_enabled and primeline_origin is not None
            else None
        ),
        "geometry_mode": "surface_3d" if has_curved_deposition else "planar_2d",
        "tool_orientation": {
            "available": has_tool_orientation,
            "fallback": "calibrated_flat_downward",
        },
        "line_widths": {
            "resin": float(planning_line_width),
            "resin_nominal": float(config.line_width),
            "fiber": DEFAULT_FIBER_LINE_WIDTH_MM,
        },
        "preview_source": "final_core_npz",
        "preview_sampling": {
            "mode": "error_bounded_source_rows",
            "xyz_tolerance_mm": _FINAL_CORE_PREVIEW_XYZ_TOLERANCE_MM,
            "orientation_tolerance_deg": _FINAL_CORE_PREVIEW_ORIENTATION_TOLERANCE_DEG,
            "source_npz_row_count": source_npz_rows,
            "source_displayable_point_count": source_preview_points,
            "display_point_count": display_preview_points,
            "preserves": [
                "path_endpoints",
                "path_boundaries",
                "fiber_cut_events",
                "zero_e_connector_boundaries",
                "orientation_corners",
            ],
        },
        "layers": layers,
    }


def _preview_position(point, xy_offset: tuple[float, float] = (0.0, 0.0)) -> list[float]:
    return [
        float(point.x) + float(xy_offset[0]),
        float(point.y) + float(xy_offset[1]),
        float(point.z),
    ]


def _core_preview_overlay_from_commands(
    commands,
    *,
    xy_offset: tuple[float, float] = (0.0, 0.0),
) -> dict[str, object]:
    """Collect Core-only geometry that is absent from the Prusa preview."""

    overlay: dict[str, object] = {
        "origin": [0.0, 0.0],
        "primeline_paths": [],
        "core_travel_paths": [],
        "layer_lift_paths": [],
        "primeline_origin": None,
        "sequence": [],
    }
    primeline_paths = overlay["primeline_paths"]
    core_travel_paths = overlay["core_travel_paths"]
    layer_lift_paths = overlay["layer_lift_paths"]
    sequence = overlay["sequence"]

    resin_base_counts: dict[int, int] = {}
    previous_prusa_travel_layer: int | None = None
    for command in commands:
        layer = int(getattr(command, "layer", 0))
        raw = getattr(command, "raw", None)
        subtype = getattr(command, "subtype", None)
        if raw == "external_npz_start_xy_travel":
            previous_prusa_travel_layer = None
        elif raw == "external_npz_prusa_travel":
            if previous_prusa_travel_layer != layer:
                resin_base_counts[layer] = resin_base_counts.get(layer, 0) + 1
            previous_prusa_travel_layer = layer
        elif getattr(command, "type", None) == "PRINT":
            previous_prusa_travel_layer = None
            if subtype != "FIBER_PRINT" and raw != "external_npz_primeline":
                resin_base_counts[layer] = resin_base_counts.get(layer, 0) + 1
        else:
            previous_prusa_travel_layer = None

    source_index: dict[int, int] = {}
    fiber_index: dict[int, int] = {}
    previous_prusa_travel_layer: int | None = None
    sequence_order = 0

    def display_index(layer: int) -> int:
        if fiber_index.get(layer, 0) > 0:
            return resin_base_counts.get(layer, 0) + fiber_index[layer]
        return source_index.get(layer, 0)

    for command in commands:
        raw = getattr(command, "raw", None)
        layer = int(getattr(command, "layer", 0))
        subtype = getattr(command, "subtype", None)
        if raw == "external_npz_start_xy_travel":
            points = [
                _preview_position(getattr(command, "start_pos"), xy_offset),
                _preview_position(getattr(command, "pos"), xy_offset),
            ]
            core_travel_paths.append({"layer": layer, "points": points})
            sequence.append(
                {
                    "layer": layer,
                    "kind": "travel",
                    "role": "core_travel",
                    "points": points,
                    "anchor": display_index(layer),
                    "order": sequence_order,
                }
            )
            previous_prusa_travel_layer = None
        elif raw == "external_npz_primeline":
            end_point = getattr(command, "pos", None)
            control_points = getattr(command, "control_points", None)
            points = [
                _preview_position(getattr(command, "start_pos"), xy_offset),
                *[_preview_position(point, xy_offset) for point in (control_points or [])],
            ]
            # The source converter represents a Primeline as ordinary
            # MoveCommands (Core owns the later spline fitting), so those
            # commands do not have ``control_points``.  Keep their endpoint
            # visible in the source preview as a straight Primeline segment.
            if len(points) == 1 and end_point is not None:
                points.append(_preview_position(end_point, xy_offset))
            if len(points) >= 2:
                item = {"layer": layer, "points": points}
                primeline_paths.append(item)
                if overlay["primeline_origin"] is None:
                    overlay["primeline_origin"] = [points[0][0], points[0][1]]
                sequence.append(
                    {
                        "layer": layer,
                        "kind": "deposit",
                        "role": "primeline",
                        "points": points,
                        "anchor": display_index(layer),
                        "order": sequence_order,
                    }
                )
        elif raw in {"external_npz_travel", "external_npz_layer_lift", "external_npz_resin_layer_end_wipe"}:
            points = [
                _preview_position(getattr(command, "start_pos"), xy_offset),
                _preview_position(getattr(command, "pos"), xy_offset),
            ]
            if raw == "external_npz_layer_lift":
                layer_lift_paths.append({"layer": layer, "points": points})
                role = "layer_lift"
            else:
                core_travel_paths.append({"layer": layer, "points": points})
                role = "resin_wipe" if raw == "external_npz_resin_layer_end_wipe" else "core_travel"
            sequence.append(
                {
                    "layer": layer,
                    "kind": "travel",
                    "role": role,
                    "points": points,
                    "anchor": display_index(layer),
                    "order": sequence_order,
                }
            )
        elif raw == "external_npz_prusa_travel":
            if previous_prusa_travel_layer != layer:
                source_index[layer] = source_index.get(layer, 0) + 1
            previous_prusa_travel_layer = layer
        elif getattr(command, "type", None) == "PRINT":
            previous_prusa_travel_layer = None
            if subtype == "FIBER_PRINT":
                fiber_index[layer] = fiber_index.get(layer, 0) + 1
            elif raw != "external_npz_primeline":
                source_index[layer] = source_index.get(layer, 0) + 1
        else:
            previous_prusa_travel_layer = None
        sequence_order += 1
    return overlay


def _core_preview_xy_offset(job, core_params) -> tuple[float, float]:
    """Map Core command coordinates back into the Prusa preview frame.

    The external converter normalizes material coordinates by the minimum XY
    of all material paths before generating Core commands.  The browser keeps
    showing the Prusa/source frame, so Core-only overlay geometry needs the
    inverse translation for display.
    """

    min_x = float("inf")
    min_y = float("inf")
    for group in getattr(job, "material_paths", []):
        for path in getattr(group, "paths", []):
            points = np.asarray(path, dtype=np.float32)
            if points.size == 0:
                continue
            finite = points[np.isfinite(points[:, :2]).all(axis=1)]
            if finite.size == 0:
                continue
            min_x = min(min_x, float(np.min(finite[:, 0])))
            min_y = min(min_y, float(np.min(finite[:, 1])))

    if not np.isfinite(min_x) or not np.isfinite(min_y):
        return (0.0, 0.0)
    return (
        min_x - float(getattr(core_params, "start_x_mm", 0.0)),
        min_y - float(getattr(core_params, "start_y_mm", 0.0)),
    )


def _ensure_offline_planner_import_paths() -> None:
    """Make the checked-out offline planner packages available to the UI.

    The standalone slicer package intentionally does not statically import the
    offline planner package.  The UI still needs the repository checkout when
    both projects are run directly without installing the ROS-style packages.
    """

    package_root = (
        Path(__file__).resolve().parent.parent
        / "packages"
        / "offline_path_planner"
        / "src"
        / "my_project"
    )
    for package_name in (
        "external_npz_preprocessor",
        "path_processing_core",
        "gcode_planner",
    ):
        package_path = package_root / package_name
        if package_path.is_dir() and str(package_path) not in sys.path:
            sys.path.insert(0, str(package_path))


def _core_runtime_info() -> dict[str, object]:
    """Describe the exact Core sampler imported by the integrated UI."""

    _ensure_offline_planner_import_paths()
    module = importlib.import_module("path_processing_core.polynomial_interpolator")
    module_path = Path(module.__file__).resolve()
    expected_root = (
        Path(__file__).resolve().parent.parent
        / "packages"
        / "offline_path_planner"
        / "src"
        / "my_project"
        / "path_processing_core"
    ).resolve()
    try:
        module_path.relative_to(expected_root)
        source = "workspace"
    except ValueError:
        source = "external"
    return {
        "module_path": str(module_path),
        "source": source,
        "cubic_sampler_fast_path": hasattr(module, "_basis_funs_cubic"),
    }


def _load_core_print_params():
    """Load the persisted process_core defaults used by the integrated UI."""

    _ensure_offline_planner_import_paths()
    module = importlib.import_module("external_npz_preprocessor.param_config")
    return module.load_print_params(_core_print_params_path())


def _load_prusa_params() -> dict[str, object]:
    """Load the integrated Prusa UI defaults, tolerating an absent/old file."""

    path = _prusa_params_path()
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    values = raw.get("params", raw) if isinstance(raw, dict) else {}
    return values if isinstance(values, dict) else {}


def _save_prusa_params(values: dict[str, object]) -> Path:
    path = _prusa_params_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "kuka_slicer_prusa_params",
        "version": 1,
        "params": values,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _coerce_form_params(values: dict[str, object]) -> dict[str, list[str]]:
    """Convert JSON scalar values into the parser's form-style mapping."""

    return {key: [str(value).lower() if isinstance(value, bool) else str(value)] for key, value in values.items()}


_PRUSA_FLOAT_KEYS = {
    "layer_height", "first_layer_height", "line_width", "prusa_start_x_mm",
    "prusa_start_y_mm", "prusa_infill_density", "prusa_contour_infill_overlap",
    "prusa_raft_expansion", "prusa_raft_first_layer_density",
    "prusa_raft_first_layer_expansion", "prusa_raft_contact_distance",
    "prusa_raft_contact_layer_height", "prusa_raft_contact_density",
    "prusa_raft_contact_extrusion_width",
    "prusa_brim_width", "prusa_brim_separation",
    "prusa_stl_brim_width", "prusa_stl_brim_separation",
    "prusa_external_perimeter_width", "prusa_perimeter_width", "prusa_infill_width",
    "prusa_xy_size_compensation", "prusa_elephant_foot_compensation",
    "prusa_infill_anchor", "prusa_infill_anchor_max", "prusa_avoid_crossing_max_detour",
    "prusa_min_infill_length",
    "prusa_support_contact_distance", "prusa_support_spacing",
    "prusa_support_interface_spacing", "prusa_support_xy_spacing",
    "prusa_support_closing_radius", "prusa_support_extrusion_width",
    "prusa_support_pause_safe_lift", "prusa_support_pause_park_offset_x",
    "prusa_support_pause_park_offset_y",
    "prusa_support_curved_grid_step", "prusa_support_curved_smooth_sigma",
    "prusa_support_curved_max_slope_deg", "prusa_support_curved_max_thickness_ratio",
    "prusa_support_curved_xy_expansion",
}
_PRUSA_INT_KEYS = {
    "prusa_perimeter_count", "prusa_raft_layers",
    "prusa_support_threshold", "prusa_support_interface_layers",
    "prusa_support_curved_flat_base_layers",
}
_PRUSA_BOOL_KEYS = {
    "prusa_print_perimeters", "prusa_raft_enabled", "prusa_raft_auto_contact",
    "prusa_support_enabled", "prusa_support_stage_before_part",
    "prusa_support_buildplate_only", "prusa_support_synchronize_layers",
    "prusa_support_with_sheath",
    "prusa_match_first_layer_fill",
    "prusa_infill_zigzag_one_stroke",
    "prusa_min_travel",
    "prusa_gap_fill_enabled", "prusa_brim_enabled", "prusa_brim_one_stroke",
    "prusa_stl_brim_enabled", "prusa_stl_brim_one_stroke",
    "prusa_fiber_on_first_resin_layer",
    "honeycomb_centerline_enabled",
}
_PRUSA_NULLABLE_FLOAT_KEYS = {
    "prusa_external_perimeter_width", "prusa_perimeter_width", "prusa_infill_width",
    "prusa_infill_anchor", "prusa_infill_anchor_max",
}


def _normalize_prusa_params(values: dict[str, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in values.items():
        if key in _PRUSA_NULLABLE_FLOAT_KEYS and value in (None, ""):
            normalized[key] = None
        elif key in _PRUSA_FLOAT_KEYS:
            normalized[key] = float(value)
        elif key in _PRUSA_INT_KEYS:
            normalized[key] = int(float(value))
        elif key in _PRUSA_BOOL_KEYS:
            normalized[key] = (
                value if isinstance(value, bool) else str(value).strip().lower() in {"1", "true", "yes", "on"}
            )
        else:
            normalized[key] = value
    return normalized


def run_ui_server(host: str, port: int, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    class SlicerUiHandler(_SlicerUiHandler):
        server_output_dir = output_dir.resolve()
        slice_jobs: dict[str, dict[str, object]] = {}
        slice_jobs_lock = threading.Lock()
        tool_launchers: dict[str, subprocess.Popen[bytes]] = {}
        tool_launchers_lock = threading.Lock()
        surface_preview_picker_lock = threading.Lock()
        surface_preview_picker_state_path = _surface_preview_picker_state_path(server_output_dir)
        surface_preview_last_directory = _load_surface_preview_last_directory(
            surface_preview_picker_state_path
        )
        core_preview_picker_state_path = _core_preview_picker_state_path(server_output_dir)
        core_preview_last_directory = _load_surface_preview_last_directory(
            core_preview_picker_state_path
        )
        core_warmup_lock = threading.Lock()
        core_warmup_status: dict[str, object] = {
            "state": "starting",
            "ready_workers": 0,
            "total_workers": 0,
            "message": "正在启动 Core 预热",
        }

    server = ThreadingHTTPServer((host, port), SlicerUiHandler)

    def warm_core_workers() -> None:
        try:
            _ensure_offline_planner_import_paths()
            export_runner = importlib.import_module("external_npz_preprocessor.export_runner")
            parallel_exporter = importlib.import_module("path_processing_core.parallel_npz_exporter")
            worker_count = export_runner._parallel_worker_budget()
            with SlicerUiHandler.core_warmup_lock:
                SlicerUiHandler.core_warmup_status.update(
                    state="warming",
                    ready_workers=0,
                    total_workers=worker_count,
                    message=f"正在预热 Core worker：0/{worker_count}",
                )

            def report_warmup(ready_workers: int, total_workers: int) -> None:
                with SlicerUiHandler.core_warmup_lock:
                    SlicerUiHandler.core_warmup_status.update(
                        state="warming" if ready_workers < total_workers else "ready",
                        ready_workers=int(ready_workers),
                        total_workers=int(total_workers),
                        message=(
                            f"正在预热 Core worker：{ready_workers}/{total_workers}"
                            if ready_workers < total_workers
                            else f"Core worker 已就绪：{ready_workers}/{total_workers}"
                        ),
                    )

            parallel_exporter.warm_parallel_worker_pool(
                worker_count,
                progress_callback=report_warmup,
            )
        except Exception as exc:
            # Warming is an optimisation only. A later export keeps the
            # existing on-demand worker creation and reports its own failure.
            with SlicerUiHandler.core_warmup_lock:
                SlicerUiHandler.core_warmup_status.update(
                    state="error",
                    message=f"Core 预热失败，将在任务开始时重试：{exc}",
                )

    threading.Thread(
        target=warm_core_workers,
        daemon=True,
        name="core-worker-warmup",
    ).start()
    print(f"KUKA slicer UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
        try:
            from .conformal_lattice.dynamic_extrusion import (
                shutdown_dynamic_extrusion_worker_pool,
            )

            shutdown_dynamic_extrusion_worker_pool(wait=True)
        except Exception:
            pass
        try:
            _ensure_offline_planner_import_paths()
            importlib.import_module(
                "path_processing_core.parallel_npz_exporter"
            ).shutdown_parallel_worker_pool()
        except Exception:
            pass


def _build_conformal_design_preview_payload(
    params: dict[str, list[str]],
    *,
    core_params=None,
    fiber_enabled: bool = True,
    defer_estimate: bool = False,
) -> dict[str, object]:
    """Build a main-UI-compatible 3D/2D preview payload directly from designer params."""
    from .conformal_lattice.contracts import load_conformal_lattice_spec
    from .conformal_lattice.continuous_course import (
        DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
        DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM,
        build_continuous_course_plan,
        build_fiber_smoothed_course_plan,
        build_resin_staggered_course_xy,
        compute_3d_fiber_curvature_diagnostics,
        resolve_fiber_corner_smoothing_params,
        subdivide_polyline_xy,
    )
    from .conformal_lattice.fiber_params import resolve_conformal_fiber_process_params
    from .conformal_lattice.material_estimate import (
        _fiber_interface_indices,
        _layer_schedule,
        _perimeter_xy,
        estimate_material,
        get_cached_material_estimate,
    )
    from .conformal_lattice.surface_field import has_nonzero_surface_curvature, height_field_from_spec
    from .surface_preview.server import conformal_lattice_config_payload

    core = core_params if core_params is not None else _load_core_print_params()
    config = conformal_lattice_config_payload(params)
    spec = load_conformal_lattice_spec(json.dumps(config).encode("utf-8"))
    is_curved = has_nonzero_surface_curvature(spec.source_surface)
    surface = height_field_from_spec(spec)
    alpha, base_z, layer_count = _layer_schedule(spec, core)
    plan = build_continuous_course_plan(spec)
    fiber_indices = set(_fiber_interface_indices(spec, alpha)) if fiber_enabled else set()

    max_seg = 4.0 if is_curved else 50.0
    perim_xy = _perimeter_xy(spec, is_curved)
    if is_curved:
        perim_xy = subdivide_polyline_xy(perim_xy, max_seg)
    staggered_resin = bool(spec.lattice.get("resin_staggered_seam_enabled", False))
    seam_offset_mm = float(
        spec.lattice.get("resin_staggered_seam_offset_mm", DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM)
    )
    fiber_corner_smoothing = bool(spec.lattice.get("fiber_corner_smoothing_enabled", False))
    courses_xy = [
        subdivide_polyline_xy(xy, max_seg) if is_curved else np.asarray(xy, dtype=np.float64)
        for xy in plan.paths_xy
    ]
    resolved_fiber = resolve_conformal_fiber_process_params(
        spec,
        core_params=core,
        runtime_params=params,
    )
    fiber_h_mm = float(resolved_fiber.fiber_layer_height_mm) if fiber_enabled else 0.0
    fiber_dep_w_mm = float(resolved_fiber.fiber_deposited_width_mm)
    fiber_diam_mm = float(resolved_fiber.fiber_filament_diameter_mm)
    fiber_clr_mm = float(resolved_fiber.fiber_pair_clearance_mm)
    smoothed_fiber_plan = None
    if fiber_enabled and fiber_indices and fiber_corner_smoothing:
        resolved_sm = resolve_fiber_corner_smoothing_params(
            spec,
            fiber_deposited_width_mm=fiber_dep_w_mm,
            fiber_pair_clearance_mm=fiber_clr_mm,
        )
        smoothed_fiber_plan = build_fiber_smoothed_course_plan(
            plan,
            horizontal_outward_offset_mm=float(resolved_sm["horizontal_outward_offset_mm"]),
            diagonal_outward_offset_mm=float(resolved_sm["diagonal_outward_offset_mm"]),
            corner_radius_mm=float(resolved_sm["corner_radius_mm"]),
            min_bending_radius_mm=float(resolved_sm["min_bending_radius_mm"]),
            fiber_deposited_width_mm=float(resolved_sm["fiber_deposited_width_mm"]),
            fiber_pair_clearance_mm=float(resolved_sm["fiber_pair_clearance_mm"]),
            nominal_tow_width_mm=float(resolved_sm["nominal_tow_width_mm"]),
            resin_staggered_seam_enabled=bool(resolved_sm["resin_staggered_seam_enabled"]),
            resin_staggered_seam_offset_mm=float(resolved_sm["resin_staggered_seam_offset_mm"]),
            part_size_mm=resolved_sm["part_size_mm"],  # type: ignore[arg-type]
            outer_contour_width_mm=float(resolved_sm["outer_contour_width_mm"]),
        )
        fiber_courses_xy = [
            subdivide_polyline_xy(xy, max_seg) if is_curved else np.asarray(xy, dtype=np.float64)
            for xy in smoothed_fiber_plan.paths_xy
        ]
        fiber_diag_courses_xy = [
            subdivide_polyline_xy(xy, DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM)
            if is_curved
            else np.asarray(xy, dtype=np.float64)
            for xy in smoothed_fiber_plan.paths_xy
        ]
    else:
        fiber_courses_xy = courses_xy
        fiber_diag_courses_xy = courses_xy

    def _lift_xyz(xy: np.ndarray, a_val: float, bz_val: float) -> list[list[float]]:
        h = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
        z = bz_val + a_val * (h - surface.z_reference_mm)
        return np.column_stack((xy[:, 0], xy[:, 1], z)).tolist()

    def _lift_fiber_xyz_and_normals(
        xy: np.ndarray, a_val: float, bz_val: float
    ) -> tuple[np.ndarray, np.ndarray]:
        h = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
        xyz_base = np.column_stack((xy[:, 0], xy[:, 1], bz_val + a_val * (h - surface.z_reference_mm)))
        if abs(a_val) <= 1e-12:
            normals = np.zeros_like(xyz_base)
            normals[:, 2] = 1.0
        else:
            gx, gy = surface.gradient(xy[:, 0], xy[:, 1])
            normals = np.column_stack(
                (
                    -a_val * np.asarray(gx, dtype=np.float64),
                    -a_val * np.asarray(gy, dtype=np.float64),
                    np.ones(len(xy), dtype=np.float64),
                )
            )
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        return xyz_base, normals

    embedded_fiber_layers_for_diag: list[list[tuple[np.ndarray, np.ndarray]]] = []
    layers: list[dict[str, object]] = []
    min_z = float("inf")
    max_z = float("-inf")
    for idx in range(layer_count):
        a_val = float(alpha[idx])
        bz_val = float(base_z[idx])
        resin_paths: list[dict[str, object]] = []
        fiber_paths: list[list[list[float]]] = []
        perim_xyz = _lift_xyz(perim_xy, a_val, bz_val)
        resin_paths.append({"role": "outer_contour", "points": perim_xyz})
        has_fiber = idx in fiber_indices
        if staggered_resin:
            resin_layer_xy = [
                subdivide_polyline_xy(xy, max_seg) if is_curved else np.asarray(xy, dtype=np.float64)
                for xy, _scales in build_resin_staggered_course_xy(
                    plan, layer_index=idx, seam_offset_mm=seam_offset_mm
                )
            ]
            for xy in resin_layer_xy:
                resin_paths.append({"role": "infill", "points": _lift_xyz(xy, a_val, bz_val)})
        else:
            for xy in courses_xy:
                resin_paths.append({"role": "infill", "points": _lift_xyz(xy, a_val, bz_val)})
        if has_fiber:
            for xy in fiber_courses_xy:
                xyz_base, normals = _lift_fiber_xyz_and_normals(xy, a_val, bz_val)
                xyz_lifted = xyz_base + fiber_h_mm * normals if abs(fiber_h_mm) > 1e-12 else xyz_base
                fiber_paths.append(xyz_lifted.tolist())
            if smoothed_fiber_plan is not None:
                layer_diag_pairs: list[tuple[np.ndarray, np.ndarray]] = []
                for xy_diag in fiber_diag_courses_xy:
                    layer_diag_pairs.append(_lift_fiber_xyz_and_normals(xy_diag, a_val, bz_val))
                embedded_fiber_layers_for_diag.append(layer_diag_pairs)
        layer_resin_min_z = float("inf")
        layer_resin_max_z = float("-inf")
        for rp in resin_paths:
            for pt in rp["points"]:
                z_val = float(pt[2])
                if z_val < layer_resin_min_z:
                    layer_resin_min_z = z_val
                if z_val > layer_resin_max_z:
                    layer_resin_max_z = z_val
                if z_val < min_z:
                    min_z = z_val
                if z_val > max_z:
                    max_z = z_val
        material_z_bounds_mm: dict[str, list[float]] = {}
        if math.isfinite(layer_resin_min_z) and math.isfinite(layer_resin_max_z):
            material_z_bounds_mm["resin"] = [layer_resin_min_z, layer_resin_max_z]
        if fiber_paths:
            layer_fiber_min_z = min(float(pt[2]) for fp in fiber_paths for pt in fp)
            layer_fiber_max_z = max(float(pt[2]) for fp in fiber_paths for pt in fp)
            material_z_bounds_mm["fiber"] = [layer_fiber_min_z, layer_fiber_max_z]
        layers.append(
            {
                "index": idx,
                "alpha": a_val,
                "resin_paths": resin_paths,
                "fiber_paths": fiber_paths,
                "travel_paths": [],
                "material_z_bounds_mm": material_z_bounds_mm,
            }
        )

    length_mm = float(spec.part["length_mm"])
    width_mm = float(spec.part["width_mm"])
    if not math.isfinite(min_z):
        min_z = 0.0
        max_z = float(spec.part.get("final_height_mm", 0.0))

    # Build three-point bending guide lines for design preview only (never
    # present in final sliced Core NPZ previews).
    bending_fixture_overlay: dict[str, object] | None = None
    fixture_cfg = spec.part.get("bending_fixture")
    span_candidate: float | None = None
    if isinstance(fixture_cfg, dict) and fixture_cfg.get("span_mm") is not None:
        span_candidate = float(fixture_cfg["span_mm"])
    else:
        raw_span = (
            params.get("bending_span_mm", [None])[0]
            or params.get("bending_span_preview_mm", [None])[0]
        )
        if raw_span is not None:
            try:
                span_candidate = float(raw_span)
            except (TypeError, ValueError):
                span_candidate = None
    if (
        span_candidate is not None
        and math.isfinite(span_candidate)
        and 0.0 < span_candidate < length_mm
    ):
        load_x = length_mm * 0.5
        half_span = span_candidate * 0.5
        left_support_x = load_x - half_span
        right_support_x = load_x + half_span
        y_samples = np.linspace(0.0, width_mm, 49 if is_curved else 2, dtype=np.float64)
        load_xy = np.column_stack((np.full_like(y_samples, load_x), y_samples))
        left_xy = np.column_stack((np.full_like(y_samples, left_support_x), y_samples))
        right_xy = np.column_stack((np.full_like(y_samples, right_support_x), y_samples))
        lines_by_layer: list[dict[str, object]] = []
        for idx in range(layer_count):
            a_val = float(alpha[idx])
            bz_val = float(base_z[idx])
            lines_by_layer.append(
                {
                    "layer_index": idx,
                    "load": _lift_xyz(load_xy, a_val, bz_val),
                    "left_support": _lift_xyz(left_xy, a_val, bz_val),
                    "right_support": _lift_xyz(right_xy, a_val, bz_val),
                }
            )
        bending_fixture_overlay = {
            "span_mm": float(span_candidate),
            "load_x_mm": float(load_x),
            "left_support_x_mm": float(left_support_x),
            "right_support_x_mm": float(right_support_x),
            "width_mm": float(width_mm),
            "lines_by_layer": lines_by_layer,
        }

    if defer_estimate:
        estimate = get_cached_material_estimate(
            config,
            fiber_enabled=fiber_enabled,
            core_params=core,
            fiber_line_width_mm=fiber_dep_w_mm,
            fiber_filament_diameter_mm=fiber_diam_mm,
            fiber_layer_height_mm=float(resolved_fiber.fiber_layer_height_mm),
            fiber_pair_clearance_mm=fiber_clr_mm,
        )
    else:
        estimate = estimate_material(
            config,
            fiber_enabled=fiber_enabled,
            core_params=core,
            fiber_line_width_mm=fiber_dep_w_mm,
            fiber_filament_diameter_mm=fiber_diam_mm,
            fiber_layer_height_mm=float(resolved_fiber.fiber_layer_height_mm),
            fiber_pair_clearance_mm=fiber_clr_mm,
        )
    estimate_deferred = estimate is None
    material_usage = (
        {
            "source": "estimate",
            "basis": estimate.get("basis", "dynamic_local_layer_thickness_and_fiber_deduction_v2"),
            "filament_diameter_mm": float(estimate["filament_diameter_mm"]),
            "resin": {
                "feed_mm": float(estimate["R"]["feed_mm"]),
                "volume_mm3": float(estimate["R"]["volume_mm3"]),
                "path_length_mm": float(estimate["R"]["path_length_mm"]),
            },
            "fiber": {
                "feed_mm": float(estimate["F"]["feed_mm"]),
                "path_length_mm": float(estimate["F"]["path_length_mm"]),
            },
        }
        if estimate is not None
        else None
    )
    print_time = _estimate_print_time_from_preview_layers(
        layers,
        core_params=core,
        basis="conformal_design_path_speed_estimate",
    )
    preview = {
        "bounds": {
            "min_x": 0.0,
            "max_x": length_mm,
            "min_y": 0.0,
            "max_y": width_mm,
            "min_z": min_z,
            "max_z": max_z,
        },
        "origin": [0.0, 0.0],
        "part_origin": [length_mm * 0.5, width_mm * 0.5],
        "build_plate": None,
        "primeline_origin": None,
        "geometry_mode": "surface_3d" if is_curved else "planar_2d",
        "tool_orientation": {"available": False, "fallback": "calibrated_flat_downward"},
        "line_widths": {
            "resin": float(spec.manufacturing.get("nominal_bead_width_mm", 2.0)),
            "resin_nominal": float(spec.manufacturing.get("nominal_bead_width_mm", 2.0)),
            "fiber": fiber_dep_w_mm,
        },
        "preview_source": "conformal_design_live_preview",
        "bending_fixture_overlay": bending_fixture_overlay,
        "material_usage": material_usage,
        "print_time": print_time,
        "layers": layers,
    }
    is_planar_design = spec.source_provider == "planar"
    return {
        "preview": preview,
        "material_estimate": estimate,
        "material_estimate_deferred": bool(estimate_deferred),
        "summary": {
            "design_kind": estimate.get("design_kind") if estimate is not None else ("planar" if is_planar_design else "conformal"),
            "design_label": estimate.get("design_label") if estimate is not None else ("平面件" if is_planar_design else "曲面件"),
            "layer_count": layer_count,
            "fiber_layer_count": len(fiber_indices),
            "course_count": len(courses_xy),
            "effective_edge_mm": float(plan.edge_length_mm),
            "course_pitch_width_mm": float(plan.course_pitch_width_mm),
            "double_wall_overlap_enabled": bool(plan.double_wall_overlap_enabled),
            "double_wall_overlap_mm": float(plan.double_wall_overlap_mm),
            "outer_frame_overlap_auto_fit": bool(plan.outer_frame_overlap_auto_fit),
            "actual_outer_frame_overlap_mm": float(plan.actual_outer_frame_overlap_mm),
            "resin_staggered_seam_enabled": bool(staggered_resin),
            "resin_staggered_seam_offset_mm": float(seam_offset_mm) if staggered_resin else 0.0,
            "resolved_fiber_process_params": resolved_fiber.to_report_dict(),
            "fiber_corner_smoothing_enabled": bool(fiber_corner_smoothing and fiber_enabled and bool(fiber_indices)),
            "fiber_corner_smoothing": (
                {
                    **smoothed_fiber_plan.to_report_dict(),
                    "spatial_curvature_diagnostics": compute_3d_fiber_curvature_diagnostics(
                        embedded_fiber_layers_for_diag,
                        fiber_layer_height_mm=fiber_h_mm,
                        min_xy_radius_mm=float(smoothed_fiber_plan.min_applied_radius_mm),
                        min_bending_radius_mm=float(smoothed_fiber_plan.min_bending_radius_mm),
                    ),
                }
                if smoothed_fiber_plan is not None
                else None
            ),
            "length_mm": length_mm,
            "width_mm": width_mm,
            "final_height_mm": float(spec.part["final_height_mm"]),
        },
    }


class _SlicerUiHandler(BaseHTTPRequestHandler):
    server_output_dir: Path
    slice_jobs: dict[str, dict[str, object]] = {}
    slice_jobs_lock = threading.Lock()
    tool_launchers: dict[str, subprocess.Popen[bytes]] = {}
    tool_launchers_lock = threading.Lock()
    surface_preview_picker_lock = threading.Lock()
    surface_preview_last_directory: Path | None = None
    surface_preview_picker_state_path: Path | None = None
    surface_preview_selected_path: Path | None = None
    core_preview_last_directory: Path | None = None
    core_preview_picker_state_path: Path | None = None
    core_warmup_lock = threading.Lock()
    core_warmup_status: dict[str, object] = {
        "state": "idle",
        "ready_workers": 0,
        "total_workers": 0,
        "message": "Core 预热尚未开始",
    }

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(_index_html())
            return
        if parsed.path == "/slice-status":
            self._send_slice_status(parse_qs(parsed.query))
            return
        if parsed.path == "/core-warmup-status":
            self._send_core_warmup_status()
            return
        if parsed.path == "/api/designer-state":
            from .surface_preview.server import _designer_state_path, _load_designer_state

            self._send_json({"ok": True, "state": _load_designer_state(_designer_state_path())})
            return
        if parsed.path == "/api/material-estimate":
            try:
                from .conformal_lattice.material_estimate import estimate_material
                from .surface_preview.server import _query_bool, conformal_lattice_config_payload

                params = _parse_query_preserving_optional_blanks(parsed.query)
                config = conformal_lattice_config_payload(params)
                parsed_core = None
                if any(k.startswith("core_") for k in params):
                    _ensure_offline_planner_import_paths()
                    process_params_mod = importlib.import_module("external_npz_preprocessor.process_params")
                    parsed_core = _parse_core_process_params(params, process_params_mod)
                runtime_fiber_overrides = _extract_runtime_conformal_fiber_overrides(params)
                result = estimate_material(
                    config,
                    fiber_enabled=_query_bool(params, "material_fiber_enabled", True),
                    core_params=parsed_core,
                    **runtime_fiber_overrides,
                )
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, **result})
            return
        if parsed.path == "/api/export-conformal-lattice-config":
            try:
                from .surface_preview.server import conformal_lattice_config_payload

                config = conformal_lattice_config_payload(parse_qs(parsed.query))
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                config,
                attachment_name=honeycomb_download_filename(
                    config["source_surface"],
                    config["lattice"],
                    extension=".json",
                ),
            )
            return
        if parsed.path == "/api/export-planar-lattice-config":
            try:
                from .surface_preview.server import planar_lattice_config_payload

                config = planar_lattice_config_payload(parse_qs(parsed.query))
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                config,
                attachment_name=honeycomb_download_filename(
                    config["source_surface"],
                    config["lattice"],
                    extension=".json",
                ),
            )
            return
        if parsed.path == "/api/export-solid-double-sine-config":
            try:
                from .surface_preview.server import solid_double_sine_config_payload

                config = solid_double_sine_config_payload(parse_qs(parsed.query, keep_blank_values=True))
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(config, attachment_name="solid_double_sine_experiment.json")
            return
        if parsed.path.startswith("/outputs/"):
            self._send_output_file(parsed.path.removeprefix("/outputs/"))
            return
        if parsed.path.startswith("/assets/printhead/"):
            self._send_printhead_asset(parsed.path.removeprefix("/assets/printhead/"))
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/launch-tool":
            self._launch_tool(parse_qs(parsed.query))
            return
        if parsed.path == "/api/designer-state":
            try:
                from .surface_preview.server import (
                    MAX_DESIGNER_STATE_BYTES,
                    _designer_state_path,
                    _save_designer_state,
                )

                raw_length = self.headers.get("Content-Length")
                if raw_length is None:
                    raise ValueError("designer state requires Content-Length")
                content_length = int(raw_length)
                if not 0 < content_length <= MAX_DESIGNER_STATE_BYTES:
                    raise ValueError("designer state must be between 1 byte and 32 KB")
                raw_state = json.loads(self.rfile.read(content_length).decode("utf-8"))
                if not isinstance(raw_state, dict):
                    raise ValueError("designer state must be an object")
                _save_designer_state(_designer_state_path(), dict(raw_state))
            except (UnicodeDecodeError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True})
            return
        if parsed.path == "/api/conformal-design-preview":
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 1024 * 1024:
                    raise ValueError("invalid conformal preview request body")
                raw = json.loads(self.rfile.read(content_length).decode("utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("conformal preview request must be a JSON object")
                raw_params = raw.get("params", {})
                if not isinstance(raw_params, dict):
                    raise ValueError("params must be an object")
                params = {
                    str(k): [str(v)] if not isinstance(v, list) else [str(item) for item in v]
                    for k, v in raw_params.items()
                }
                fiber_enabled = bool(raw.get("fiber_enabled", True))
                defer_estimate = bool(raw.get("defer_estimate", False))
                parsed_core_params = None
                raw_core_params = raw.get("core_params")
                if isinstance(raw_core_params, dict) and raw_core_params:
                    try:
                        _ensure_offline_planner_import_paths()
                        process_params_mod = importlib.import_module("external_npz_preprocessor.process_params")
                        core_param_map = {
                            str(k): [str(v)] if not isinstance(v, list) else [str(item) for item in v]
                            for k, v in raw_core_params.items()
                        }
                        parsed_core_params = _parse_core_process_params(core_param_map, process_params_mod)
                    except Exception:  # noqa: BLE001
                        parsed_core_params = None
                result = _build_conformal_design_preview_payload(
                    params,
                    core_params=parsed_core_params,
                    fiber_enabled=fiber_enabled,
                    defer_estimate=defer_estimate,
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, **result})
            return
        if parsed.path == "/ui-settings":
            try:
                self._save_ui_settings()
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True})
            return
        if parsed.path == "/choose-surface-npz-preview":
            try:
                self._choose_surface_npz_preview()
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/choose-core-npz-preview":
            try:
                self._choose_core_npz_preview()
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/check-surface-npz-collision":
            try:
                selected = type(self).surface_preview_selected_path
                if selected is None:
                    raise ValueError("请选择本地映射 NPZ 后再执行碰撞检查")
                self._send_json(check_peak_surface_collision(selected))
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/preview-source-npz":
            try:
                _, files = self._read_slice_request(parsed.query)
                source_upload = files.get("source_npz")
                if source_upload is None:
                    raise ValueError("missing mapped source NPZ payload")
                source_name, source_bytes = source_upload
                if len(source_bytes) > MAX_SURFACE_PREVIEW_NPZ_BYTES:
                    raise ValueError("mapped source NPZ exceeds the 256 MB preview limit")
                self._send_json(
                    {
                        "ok": True,
                        "preview": _preview_payload_from_source_npz(
                            source_bytes,
                            _safe_filename(source_name or "curved.npz"),
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/inspect-conformal-spec":
            try:
                _, files = self._read_slice_request(parsed.query)
                uploaded = files.get("conformal_spec")
                if uploaded is None:
                    raise ValueError("请选择蜂窝结构或双正弦实体实验设计 JSON")
                name, payload = uploaded
                self._send_json(
                    {
                        "ok": True,
                        "summary": _conformal_spec_ui_summary(
                            payload,
                            name or "conformal_lattice_spec_v1.json",
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/conformal-slice":
            try:
                request_data = self._read_slice_request(parsed.query)
                params, files = request_data
                uploaded = files.get("conformal_spec")
                if uploaded is None and _bool_param(params, "use_designer_params", False):
                    from .surface_preview.server import (
                        conformal_lattice_config_payload,
                        solid_double_sine_config_payload,
                    )

                    design_kind = str(params.get("design_export_kind", ["conformal"])[0]).strip()
                    if design_kind == "solid":
                        config = solid_double_sine_config_payload(params)
                        spec_name = "solid_double_sine_experiment.json"
                    else:
                        config = conformal_lattice_config_payload(params)
                        spec_name = honeycomb_download_filename(
                            config["source_surface"],
                            config["lattice"],
                            extension=".json",
                        )
                    encoded_spec = json.dumps(config, ensure_ascii=False).encode("utf-8")
                    files = {**files, "conformal_spec": (spec_name, encoded_spec)}
                    request_data = (params, files)
                    uploaded = files["conformal_spec"]
                is_solid = uploaded is not None and _solid_experiment_payload(uploaded[1])
                job_id = self._start_conformal_slice_job(parsed.query, request_data, is_solid=is_solid)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            message = "已接收双正弦实体实验任务，等待处理" if is_solid else "已接收共形蜂窝任务，等待处理"
            self._send_json(
                {"ok": True, "job_id": job_id, "state": "queued", "progress": 0, "message": message}
            )
            return
        if parsed.path == "/export-surface-npz-core":
            try:
                request_data = self._read_slice_request(parsed.query)
                selected_path = type(self).surface_preview_selected_path
                if "source_npz" not in request_data[1] and (
                    selected_path is None or not selected_path.is_file()
                ):
                    raise ValueError(
                        "请先通过「导入曲面 NPZ」选择映射后的曲面 NPZ，或在切片时上传共形曲面 JSON。"
                    )
                job_id = self._start_surface_npz_core_job(
                    parsed.query,
                    request_data,
                    selected_path=selected_path,
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                {
                    "ok": True,
                    "job_id": job_id,
                    "state": "queued",
                    "progress": 0,
                    "message": "已接收映射曲面 NPZ 导出 Core 任务，等待处理",
                }
            )
            return
        if parsed.path != "/slice":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        try:
            request_data = self._read_slice_request(parsed.query)
            job_id = self._start_slice_job(parsed.query, request_data)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json(
            {
                "ok": True,
                "job_id": job_id,
                "state": "queued",
                "progress": 0,
                "message": "已接收任务，等待处理",
            }
        )

    def _choose_surface_npz_preview(self) -> None:
        """Choose and load a legacy mapped or conformal-path NPZ."""

        handler_type = type(self)
        with handler_type.surface_preview_picker_lock:
            selected = _choose_mapped_surface_npz_file(handler_type.surface_preview_last_directory)
        if selected is None:
            self._send_json({"ok": True, "cancelled": True})
            return
        selected = selected.resolve()
        if selected.suffix.lower() != ".npz":
            raise ValueError("请选择 .npz 映射曲面或共形格栅文件")
        if not selected.is_file():
            raise ValueError("所选曲面或共形格栅 NPZ 不存在")
        if selected.stat().st_size > MAX_SURFACE_PREVIEW_NPZ_BYTES:
            raise ValueError("mapped source NPZ exceeds the 256 MB preview limit")
        handler_type.surface_preview_last_directory = selected.parent
        handler_type.surface_preview_selected_path = selected
        state_path = handler_type.surface_preview_picker_state_path
        if state_path is not None:
            _save_surface_preview_last_directory(state_path, selected.parent)
        preview = _preview_payload_from_source_npz(selected.read_bytes(), selected.name)
        self._send_json(
            {
                "ok": True,
                "file_name": selected.name,
                "collision_check_available": preview.get("preview_source") != "conformal_lattice_external_source_npz",
                "preview": preview,
            }
        )

    def _choose_core_npz_preview(self) -> None:
        """Choose any final Core NPZ (Prusa, honeycomb, planar, or solid) and preview it."""

        handler_type = type(self)
        with handler_type.surface_preview_picker_lock:
            selected = _choose_final_core_npz_file(handler_type.core_preview_last_directory)
        if selected is None:
            self._send_json({"ok": True, "cancelled": True})
            return
        selected = selected.resolve()
        invalid_msg = "请导入core处理后的npz"
        if selected.suffix.lower() != ".npz" or not selected.is_file():
            raise ValueError(invalid_msg)
        try:
            core_parts = _final_core_npz_parts(selected)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(invalid_msg) from exc
        total_size = sum(part.stat().st_size for part in core_parts)
        if total_size > MAX_SURFACE_PREVIEW_NPZ_BYTES:
            raise ValueError("Core NPZ exceeds the 256 MB preview limit")
        required_core_fields = {
            "x",
            "y",
            "z",
            "tool_id",
            "move_type",
            "move_type_vocab_keys",
            "move_type_vocab_vals",
        }
        try:
            for part in core_parts:
                with np.load(part, allow_pickle=False) as data:
                    if not required_core_fields.issubset(data.files):
                        raise ValueError(invalid_msg)
            preview = _preview_payload_from_final_core_npz(
                selected,
                SliceConfig(line_width=2.0),
            )
        except ValueError as exc:
            if "exceeds" in str(exc):
                raise
            raise ValueError(invalid_msg) from exc
        except Exception as exc:  # noqa: BLE001
            raise ValueError(invalid_msg) from exc
        handler_type.core_preview_last_directory = selected.parent
        state_path = handler_type.core_preview_picker_state_path
        if state_path is not None:
            _save_surface_preview_last_directory(state_path, selected.parent)
        self._send_json(
            {
                "ok": True,
                "file_name": selected.name,
                "preview": preview,
            }
        )

    def _launch_tool(self, params: dict[str, list[str]]) -> None:
        tool = params.get("tool", [""])[0]
        if tool not in {"surface-preview", "surface-map"}:
            self._send_json({"ok": False, "error": "unknown local tool"}, HTTPStatus.BAD_REQUEST)
            return
        with self.tool_launchers_lock:
            existing = self.tool_launchers.get(tool)
            if existing is not None and existing.poll() is None:
                self._send_json({"ok": True, "already_running": True})
                return
            from .app_session import spawn_app_session

            process = spawn_app_session(tool)
            self.tool_launchers[tool] = process
        watcher = threading.Thread(
            target=self._clear_finished_tool,
            args=(tool, process),
            daemon=True,
            name=f"slicer-tool-{tool}",
        )
        watcher.start()
        self._send_json({"ok": True, "already_running": False})

    def _clear_finished_tool(self, tool: str, process: subprocess.Popen[bytes]) -> None:
        process.wait()
        with self.tool_launchers_lock:
            if self.tool_launchers.get(tool) is process:
                self.tool_launchers.pop(tool, None)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")

    def _start_slice_job(
        self,
        query: str,
        request_data: tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]],
    ) -> str:
        job_id = uuid4().hex
        self._update_slice_job(
            job_id,
            state="queued",
            progress=0,
            message="已接收任务，等待处理",
            elapsed_s=0.0,
        )
        worker = threading.Thread(
            target=self._run_slice_job,
            args=(job_id, query, request_data),
            daemon=True,
            name=f"slicer-ui-{job_id[:8]}",
        )
        worker.start()
        return job_id

    def _start_conformal_slice_job(
        self,
        query: str,
        request_data: tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]],
        *,
        is_solid: bool = False,
    ) -> str:
        job_id = uuid4().hex
        message = "已接收双正弦实体实验任务，等待处理" if is_solid else "已接收共形蜂窝任务，等待处理"
        self._update_slice_job(job_id, state="queued", progress=0, message=message, elapsed_s=0.0)
        worker = threading.Thread(
            target=self._run_conformal_slice_job,
            args=(job_id, query, request_data, is_solid),
            daemon=True,
            name=f"slicer-conformal-{job_id[:8]}",
        )
        worker.start()
        return job_id

    def _start_surface_npz_core_job(
        self,
        query: str,
        request_data: tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]],
        *,
        selected_path: Path | None = None,
    ) -> str:
        job_id = uuid4().hex
        self._update_slice_job(
            job_id,
            state="queued",
            progress=0,
            message="已接收映射曲面 NPZ 导出 Core 任务，等待处理",
            elapsed_s=0.0,
        )
        worker = threading.Thread(
            target=self._run_surface_npz_core_job,
            args=(job_id, query, request_data, selected_path),
            daemon=True,
            name=f"slicer-surface-core-{job_id[:8]}",
        )
        worker.start()
        return job_id

    def _run_slice_job(
        self,
        job_id: str,
        query: str,
        request_data: tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]],
    ) -> None:
        started_at = time.perf_counter()
        started_cpu_at = time.process_time()

        def runtime_metrics() -> dict[str, float]:
            elapsed_s = time.perf_counter() - started_at
            cpu_time_s = time.process_time() - started_cpu_at
            return {
                "elapsed_s": elapsed_s,
                "cpu_time_s": cpu_time_s,
                "cpu_execution_rate_percent": (
                    cpu_time_s / elapsed_s * 100.0 if elapsed_s > 0.0 else 0.0
                ),
            }

        def update_progress(progress: int, message: str) -> None:
            self._update_slice_job(
                job_id,
                state="running",
                progress=max(0, min(99, int(progress))),
                message=message,
                **runtime_metrics(),
            )

        try:
            # Core itself owns this workflow's CPU budget through a bounded
            # per-layer process pool. Avoid constraining the parent process
            # affinity too: Windows children otherwise inherit a scheduling
            # restriction that can serialize the intended parallel export.
            with limit_slicer_task(apply_affinity=False) as cpu_limit:
                result = self._handle_slice(
                    query,
                    request_data=request_data,
                    progress_callback=update_progress,
                )
            result["cpu_limit"] = cpu_limit.to_metadata()
            self._update_slice_job(
                job_id,
                state="complete",
                progress=100,
                message="导出完成",
                result=result,
                **runtime_metrics(),
            )
        except Exception as exc:  # noqa: BLE001
            self._update_slice_job(
                job_id,
                state="error",
                progress=0,
                message="导出失败",
                error=str(exc),
                **runtime_metrics(),
            )

    def _run_conformal_slice_job(
        self,
        job_id: str,
        query: str,
        request_data: tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]],
        is_solid: bool = False,
    ) -> None:
        started_at = time.perf_counter()
        started_cpu_at = time.process_time()

        def runtime_metrics() -> dict[str, float]:
            elapsed_s = time.perf_counter() - started_at
            cpu_time_s = time.process_time() - started_cpu_at
            return {
                "elapsed_s": elapsed_s,
                "cpu_time_s": cpu_time_s,
                "cpu_execution_rate_percent": (
                    cpu_time_s / elapsed_s * 100.0 if elapsed_s > 0.0 else 0.0
                ),
            }

        def update_progress(progress: int, message: str) -> None:
            self._update_slice_job(
                job_id,
                state="running",
                progress=max(0, min(99, int(progress))),
                message=message,
                **runtime_metrics(),
            )

        try:
            # Core itself owns this workflow's CPU budget through a bounded
            # per-layer process pool. Avoid constraining the parent process
            # affinity too: Windows children otherwise inherit a scheduling
            # restriction that can serialize the intended parallel export.
            with limit_slicer_task(apply_affinity=False) as cpu_limit:
                result = self._handle_conformal_slice(
                    query,
                    request_data=request_data,
                    progress_callback=update_progress,
                )
            result["cpu_limit"] = cpu_limit.to_metadata()
            self._update_slice_job(
                job_id,
                state="complete",
                progress=100,
                message="双正弦实体实验已生成并送入 Core" if is_solid else "共形蜂窝已生成并送入 Core",
                result=result,
                **runtime_metrics(),
            )
        except Exception as exc:  # noqa: BLE001
            self._update_slice_job(
                job_id,
                state="error",
                progress=0,
                message="双正弦实体实验导出失败" if is_solid else "共形蜂窝导出失败",
                error=str(exc),
                **runtime_metrics(),
            )

    def _run_surface_npz_core_job(
        self,
        job_id: str,
        query: str,
        request_data: tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]],
        selected_path: Path | None = None,
    ) -> None:
        started_at = time.perf_counter()
        started_cpu_at = time.process_time()

        def runtime_metrics() -> dict[str, float]:
            elapsed_s = time.perf_counter() - started_at
            cpu_time_s = time.process_time() - started_cpu_at
            return {
                "elapsed_s": elapsed_s,
                "cpu_time_s": cpu_time_s,
                "cpu_execution_rate_percent": (
                    cpu_time_s / elapsed_s * 100.0 if elapsed_s > 0.0 else 0.0
                ),
            }

        def update_progress(progress: int, message: str) -> None:
            self._update_slice_job(
                job_id,
                state="running",
                progress=max(0, min(99, int(progress))),
                message=message,
                **runtime_metrics(),
            )

        try:
            with limit_slicer_task(apply_affinity=False) as cpu_limit:
                result = self._handle_surface_npz_core_export(
                    query,
                    request_data=request_data,
                    selected_path=selected_path,
                    progress_callback=update_progress,
                )
            result["cpu_limit"] = cpu_limit.to_metadata()
            self._update_slice_job(
                job_id,
                state="complete",
                progress=100,
                message="映射曲面 NPZ 已导出为 Core NPZ",
                result=result,
                **runtime_metrics(),
            )
        except Exception as exc:  # noqa: BLE001
            self._update_slice_job(
                job_id,
                state="error",
                progress=0,
                message="映射曲面 NPZ 导出 Core 失败",
                error=str(exc),
                **runtime_metrics(),
            )

    def _update_slice_job(self, job_id: str, **updates: object) -> None:
        cls = type(self)
        with cls.slice_jobs_lock:
            job = cls.slice_jobs.setdefault(job_id, {})
            job.update(updates)

    def _send_slice_status(self, query: dict[str, list[str]]) -> None:
        job_id = query.get("job_id", [""])[0].strip()
        if not job_id:
            self._send_json(
                {"ok": False, "error": "missing job_id"},
                HTTPStatus.BAD_REQUEST,
            )
            return
        cls = type(self)
        with cls.slice_jobs_lock:
            job = dict(cls.slice_jobs.get(job_id, {}))
        if not job:
            self._send_json(
                {"ok": False, "error": "slice job not found"},
                HTTPStatus.NOT_FOUND,
            )
            return
        self._send_json({"ok": True, "job_id": job_id, **job})

    def _send_core_warmup_status(self) -> None:
        cls = type(self)
        with cls.core_warmup_lock:
            status = dict(cls.core_warmup_status)
        total_workers = int(status.get("total_workers", 0) or 0)
        ready_workers = int(status.get("ready_workers", 0) or 0)
        progress = (
            round(100.0 * ready_workers / total_workers, 1)
            if total_workers > 0
            else 0.0
        )
        self._send_json({"ok": True, "progress": progress, **status})

    def _handle_slice(
        self,
        query: str,
        *,
        request_data=None,
        progress_callback=None,
    ) -> dict[str, object]:
        params, files = request_data or self._read_slice_request(query)

        def progress(value: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(value, message)

        progress(2, "正在读取模型和切片参数")
        filename = _safe_filename(params.get("filename", ["input.stl"])[0])
        slicing_kernel = params.get("slicing_kernel", ["prusa"])[0]
        if slicing_kernel not in {"prusa", "legacy", "pyslm"}:
            raise ValueError("slicing_kernel must be prusa, legacy, or pyslm")
        shared = _parse_shared_slice_config(params, slicing_kernel)

        stl_upload = files.get("stl_file")
        if stl_upload is None:
            raise ValueError("missing STL payload")
        stl_filename, stl_bytes = stl_upload
        filename = _safe_filename(stl_filename or filename)
        stl_sha256 = hashlib.sha256(stl_bytes).hexdigest()

        surface_json_name = None
        surface_bytes = None
        surface_target = None
        surface_start_layer = None
        if "surface_json" in files:
            from .surface_mapper.contracts import load_surface_target

            surface_filename, surface_bytes = files["surface_json"]
            surface_json_name = _safe_filename(surface_filename or "graded_surface_v1.json")
            surface_target = load_surface_target(surface_bytes)
            if surface_target.source_sha256 and surface_target.source_sha256 != stl_sha256:
                raise ValueError(
                    "共形曲面 JSON 绑定的 STL 校验和与当前上传的 STL 不一致，请确认二者来自同一平面 STL。"
                )
            surface_start_layer = _optional_int_param(params, "surface_start_layer")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        job_dir = self.server_output_dir / stamp
        job_dir.mkdir(parents=True, exist_ok=True)
        stl_path = job_dir / filename
        npz_path = job_dir / f"{Path(filename).stem}_source.npz"
        stl_path.write_bytes(stl_bytes)

        fiber_json_name = None
        fiber_template_paths: list[list[list[float]]] = []
        if "fiber_json" in files:
            fiber_filename, fiber_bytes = files["fiber_json"]
            fiber_json_name = _safe_filename(fiber_filename or "fiber_paths.json")
            fiber_json_path = job_dir / fiber_json_name
            fiber_json_path.write_bytes(fiber_bytes)
            fiber_template_paths = load_fiber_template_json(fiber_json_path)

        mesh = load_stl(stl_path)
        progress(8, "正在准备 Prusa 路径")
        build_axis = resolve_build_axis(mesh, shared["requested_build_axis"])
        part_center_xy = _part_xy_center(mesh, build_axis)
        if slicing_kernel == "prusa":
            config = _parse_prusa_slice_config(params, shared, build_axis)
            raft_layers: list[RaftLayerConfig] = []
        elif slicing_kernel == "legacy":
            config = _parse_legacy_slice_config(params, shared, build_axis)
            raft_layers = _raft_layers_from_params(params)
        else:
            config = _parse_pyslm_slice_config(params, shared, build_axis)
            raft_layers = []
        if surface_target is not None and getattr(config, "curve_mode", "flat") != "flat":
            raise ValueError("启用共形曲面 JSON（graded_surface_v1）映射时，请将 Z 模式保持为平面层。")
        if (
            slicing_kernel == "prusa"
            and config.prusa_support.enabled
            and config.prusa_support.curved_mode == "freeform_conformal"
        ):
            if surface_target is not None:
                raise ValueError(
                    "自由曲面光滑水溶支撑模式会自动从当前 STL 提取底面自由曲面，请勿同时上传外部 graded_surface_v1 曲面 JSON。"
                )
            if fiber_template_paths:
                raise ValueError(
                    "自由曲面光滑水溶支撑当前首版请先不附加平面纤维 JSON（先验证水溶曲面支撑与共形 PLA 主体）。"
                )
            from .curved_soluble_support import build_freeform_curved_soluble_support_job

            progress(12, "正在提取自由曲面 STL 底面高度场并规划水溶曲面支撑")
            freeform_res = build_freeform_curved_soluble_support_job(
                mesh,
                config,
                source_file_name=filename,
                source_sha256=stl_sha256,
            )
            curved_source = freeform_res.curved_source
            resolved_config = _resolved_slice_config(config)
            slicing_meta = curved_source.meta.get("slicing")
            if isinstance(slicing_meta, dict):
                slicing_meta["resolved_config"] = resolved_config

            mapped_dir = job_dir / "mapped_surface"
            mapped_dir.mkdir(parents=True, exist_ok=True)
            curved_npz_path = mapped_dir / f"{Path(filename).stem}_freeform_curved_support.npz"
            curved_npz_path.write_bytes(curved_source.to_bytes())
            type(self).surface_preview_selected_path = curved_npz_path

            progress(46, "自由曲面水溶支撑与共形主体映射完成，正在交给 path_processing_core")
            _ensure_offline_planner_import_paths()
            process_params_module = importlib.import_module(
                "external_npz_preprocessor.process_params"
            )
            core_params = _parse_core_process_params(params, process_params_module)
            core_npz_path = job_dir / f"{Path(filename).stem}_freeform_support_core.npz"
            core_stats, preview, download_path, path_count = _export_mapped_source_npz_to_core(
                curved_source,
                source_path=curved_npz_path,
                core_npz_path=core_npz_path,
                job_dir=job_dir,
                core_params=core_params,
                preview_config=config,
                reference_xy=freeform_res.part_center_in_normalized_xy,
                progress=progress,
            )
            preview["soluble_support"] = freeform_res.soluble_support_summary
            prog = freeform_res.mapping_result.source.meta.get("surface_mapping", {}).get(
                "progression", {}
            )
            return {
                "download_url": f"/outputs/{quote(stamp)}/{quote(download_path.name)}",
                "filename": download_path.name,
                "layers": len(preview["layers"]),
                "paths": path_count,
                "preview": preview,
                "recommendation": None,
                "fiber_json": None,
                "surface_json": None,
                "mapped_surface_npz_download_url": (
                    f"/outputs/{quote(stamp)}/mapped_surface/{quote(curved_npz_path.name)}"
                ),
                "mapped_surface_npz_filename": curved_npz_path.name,
                "collision_check_available": False,
                "soluble_support": freeform_res.soluble_support_summary,
                "surface_mapping": {
                    "format": "surface_mapping_v1",
                    "target_surface_format": "mesh_heightfield_v1",
                    "mode": prog.get("mode", "staged_soluble_base_conformal"),
                    "surface_start_layer": prog.get("surface_start_layer", 0),
                    "surface_return_layer": prog.get("surface_return_layer", 0),
                    "peak_layers": list(prog.get("peak_layers", [])),
                    "source_z_bounds_mm": list(freeform_res.mapping_result.source_z_bounds_mm),
                    "mapped_z_bounds_mm": list(freeform_res.mapping_result.mapped_z_bounds_mm),
                    "mean_extrusion_length_ratio": freeform_res.compensation.mean_length_ratio,
                    "max_extrusion_length_ratio": freeform_res.compensation.max_length_ratio,
                    "extrusion_compensation_format": freeform_res.compensation.mode,
                    "min_extrusion_thickness_ratio": freeform_res.compensation.min_thickness_ratio,
                    "mean_extrusion_thickness_ratio": freeform_res.compensation.mean_thickness_ratio,
                    "max_extrusion_thickness_ratio": freeform_res.compensation.max_thickness_ratio,
                    "min_local_layer_height_mm": freeform_res.compensation.min_local_layer_height_mm,
                    "max_local_layer_height_mm": freeform_res.compensation.max_local_layer_height_mm,
                    "clamped_extrusion_segment_count": freeform_res.compensation.clamped_segment_count,
                    "heightfield": freeform_res.extracted.surface.to_metadata(),
                },
                "build_axis": build_axis,
                "slicing_kernel": config.slicing_kernel,
                "resolved_config": resolved_config,
                "effective_infill_pattern": f"{config.infill_pattern}（自由曲面水溶共形）",
                "infill_pattern_execution": None,
                "planning_line_width": float(config.line_width),
                "core_export_seconds": float(core_stats.get("total_s", 0.0)),
                "core_rows": int(core_stats.get("rows", 0)),
                "core_parts": int(core_stats.get("parts", 0)),
                "core_runtime": _core_runtime_info(),
            }
        skip_initial_fiber_interfaces = DEFAULT_INITIAL_RESIN_ONLY_LAYERS
        if (
            slicing_kernel == "prusa"
            and _bool_param(params, "prusa_fiber_on_first_resin_layer", False)
        ):
            skip_initial_fiber_interfaces = 0
        after_resin_layer_end_xy = None
        next_layer_exit_candidates = None
        initial_start_xy = None
        primeline_enabled_req = _bool_param(params, "core_primeline_enabled", True)
        if slicing_kernel == "prusa" and config.prusa_geometry.min_travel:
            if surface_target is None and primeline_enabled_req:
                # Transform the Primeline exit pose back into the pre-normalized
                # slicing frame so Layer 0 starts nearest the actual nozzle pose.
                pl_x = _core_xy_param(params, "core_primeline_position_x", 0.0)
                pl_y = _core_xy_param(params, "core_primeline_position_y", -10.0)
                pl_len = _float_param(params, "core_primeline_length", 80.0)
                pl_end_x = pl_x + pl_len
                pl_end_y = pl_y
                shift_x = float(config.start_x_mm) - float(part_center_xy[0])
                shift_y = float(config.start_y_mm) - float(part_center_xy[1])
                initial_start_xy = (pl_end_x - shift_x, pl_end_y - shift_y)
            if fiber_template_paths:
                coord_sys = getattr(fiber_template_paths, "coordinate_system", None)
                if coord_sys == "part_center_xy":
                    tx, ty = map(float, part_center_xy)
                    planning_fiber_paths = [
                        [[float(x) + tx, float(y) + ty, float(z)] for x, y, z in path]
                        for path in fiber_template_paths
                    ]
                else:
                    planning_fiber_paths = fiber_template_paths
                after_resin_layer_end_xy = make_fiber_after_resin_layer_hook(
                    planning_fiber_paths,
                    skip_initial_interfaces=skip_initial_fiber_interfaces,
                    layer_placement=getattr(fiber_template_paths, "layer_placement", None),
                    tolerance=float(config.tolerance),
                )
                next_layer_exit_candidates = make_fiber_entry_candidates_hook(
                    planning_fiber_paths,
                    skip_initial_interfaces=skip_initial_fiber_interfaces,
                    layer_placement=getattr(fiber_template_paths, "layer_placement", None),
                    tolerance=float(config.tolerance),
                )
        job = slice_mesh_to_job(
            mesh,
            config,
            initial_start_xy=initial_start_xy,
            after_resin_layer_end_xy=after_resin_layer_end_xy,
            next_layer_exit_candidates=next_layer_exit_candidates,
        )
        core_source_job = None
        native_gcode_path = None
        source_gcode_module = None
        if surface_target is None and _use_native_prusa_gcode_for_core(config, job.native_gcode):
            _ensure_offline_planner_import_paths()
            source_gcode_module = importlib.import_module(
                "external_npz_preprocessor.source_gcode"
            )
            native_gcode_path = job_dir / f"{Path(filename).stem}_prusa.gcode"
            native_gcode_path.write_bytes(
                job.native_gcode
                if isinstance(job.native_gcode, bytes)
                else job.native_gcode.encode("utf-8")
            )
            core_source_job = source_gcode_module.translate_source_job(
                source_gcode_module.load_source_gcode(native_gcode_path),
                job.native_gcode_translation_mm or (0.0, 0.0, 0.0),
            )
            core_source_job = apply_legacy_resin_optimization(
                core_source_job,
                _planning_mesh_for_gcode_source(mesh, config),
                config,
                native_gcode=job.native_gcode,
                gcode_z_translation_mm=float(
                    (job.native_gcode_translation_mm or (0.0, 0.0, 0.0))[2]
                ),
                initial_start_xy=initial_start_xy,
                after_resin_layer_end_xy=after_resin_layer_end_xy,
                next_layer_exit_candidates=next_layer_exit_candidates,
            )
        progress(35, "Prusa 路径生成完成，正在保留原始预览")
        resolved_config = _resolved_slice_config(config)
        slicing_meta = job.meta.get("slicing")
        if isinstance(slicing_meta, dict):
            slicing_meta["resolved_config"] = resolved_config
        fiber_preview_paths = {}
        fiber_travel_paths = {}
        if fiber_template_paths:
            # Keep the historical ordinary-slicer contract: align the JSON
            # in the unnormalized resin frame, expand one course between
            # resin layers, route only its inter-path travels, then attach
            # the same geometry to both preview and Core SourceJob.
            fiber_template_paths = align_fiber_template_paths_to_resin(
                job,
                fiber_template_paths,
                part_center_xy=part_center_xy,
            )
            fiber_preview_paths = expand_fiber_template_for_resin_layers(
                job,
                fiber_template_paths,
                skip_initial_interfaces=skip_initial_fiber_interfaces,
                min_travel=(
                    bool(config.prusa_geometry.min_travel)
                    if slicing_kernel == "prusa"
                    else None
                ),
                anchor_source_job=core_source_job,
            )
            fiber_travel_paths = plan_fiber_interpath_travels(
                mesh,
                config,
                fiber_preview_paths,
                reference_z_by_layer=job.meta.get("fiber_interpath_reference_z_mm"),
            )
            merge_fiber_paths_into_job(
                job,
                fiber_preview_paths,
                fiber_travel_paths,
            )
            if core_source_job is not None and source_gcode_module is not None:
                core_source_job = source_gcode_module.with_fiber_paths(
                    core_source_job,
                    fiber_preview_paths,
                    fiber_travel_paths_by_layer=fiber_travel_paths,
                )
        if raft_layers:
            z_shift = add_raft_to_job(job, mesh, config, raft_layers, DEFAULT_RAFT_TOP_GAP_MM)
            fiber_preview_paths = _shift_fiber_preview_paths(
                fiber_preview_paths,
                len(raft_layers),
                z_shift,
            )
        recommendation = _triangle_infill_recommendation(mesh, config, job)
        slicing_metadata = job.meta.get("slicing", {})
        if not isinstance(slicing_metadata, dict):
            slicing_metadata = {}

        if surface_target is not None:
            assert surface_bytes is not None and surface_json_name is not None
            from .extrusion_compensator import compensate_extrusion
            from .surface_mapper.contracts import read_source_npz
            from .surface_mapper.mapper import SurfaceMappingPlan, map_source_job
            from .surface_mapper.progression import LayerProgression

            stl_min_xy = _part_xy_min(mesh, build_axis)
            normalize_job_xy_origin(
                job,
                target_xy=(0.0, 0.0),
                reference_material="R",
                reference_xy=stl_min_xy,
            )
            part_center_in_stl_min = (
                part_center_xy[0] - stl_min_xy[0],
                part_center_xy[1] - stl_min_xy[1],
            )
            job.meta["source_model"] = {
                "file_name": filename,
                "sha256": stl_sha256,
            }
            write_external_source_npz(job, npz_path)
            progress(38, "平面切片完成，正在执行共形曲面映射与挤出补偿")

            flat_source = read_source_npz(npz_path.read_bytes(), source_name=npz_path.name)
            layer_indices = flat_source.layer_indices
            resolved_start_layer = (
                (
                    surface_target.surface_start_layer
                    if surface_target.surface_start_layer is not None
                    else layer_indices[0]
                )
                if surface_start_layer is None
                else int(surface_start_layer)
            )
            plan = SurfaceMappingPlan(
                progression=LayerProgression(
                    resolved_start_layer,
                    layer_indices[-1],
                    mode=surface_target.progression_mode,
                    flat_layers=surface_target.flat_layers,
                    full_curvature_layers=surface_target.full_curvature_layers,
                )
            )
            mapped_result = map_source_job(flat_source, surface_target, plan)
            compensation = compensate_extrusion(
                mapped_result.flat_source,
                mapped_result.source,
                target=surface_target,
                alpha_by_layer=mapped_result.alpha_by_layer,
            )
            curved_source = compensation.source

            # Keep the mapped NPZ and matching surface JSON in a dedicated child
            # directory beneath job_dir so resolve_surface_collision_inputs()
            # unambiguously resolves both the JSON (parent) and STL (parent.parent).
            mapped_dir = job_dir / "mapped_surface"
            mapped_dir.mkdir(parents=True, exist_ok=True)
            (mapped_dir / surface_json_name).write_bytes(surface_bytes)
            curved_npz_path = mapped_dir / f"{Path(filename).stem}_curved.npz"
            curved_npz_path.write_bytes(curved_source.to_bytes())
            type(self).surface_preview_selected_path = curved_npz_path

            progress(46, "共形曲面映射完成，正在交给 path_processing_core")
            _ensure_offline_planner_import_paths()
            process_params_module = importlib.import_module(
                "external_npz_preprocessor.process_params"
            )
            core_params = _parse_core_process_params(params, process_params_module)
            core_npz_path = job_dir / f"{Path(filename).stem}_surface_core.npz"
            core_stats, preview, download_path, path_count = _export_mapped_source_npz_to_core(
                curved_source,
                source_path=curved_npz_path,
                core_npz_path=core_npz_path,
                job_dir=job_dir,
                core_params=core_params,
                preview_config=config,
                reference_xy=part_center_in_stl_min,
                progress=progress,
            )
            return {
                "download_url": f"/outputs/{quote(stamp)}/{quote(download_path.name)}",
                "filename": download_path.name,
                "layers": len(preview["layers"]),
                "paths": path_count,
                "preview": preview,
                "recommendation": recommendation,
                "fiber_json": fiber_json_name,
                "surface_json": surface_json_name,
                "mapped_surface_npz_download_url": (
                    f"/outputs/{quote(stamp)}/mapped_surface/{quote(curved_npz_path.name)}"
                ),
                "mapped_surface_npz_filename": curved_npz_path.name,
                "collision_check_available": True,
                "surface_mapping": {
                    "format": "surface_mapping_v1",
                    "mode": plan.progression.mode,
                    "surface_start_layer": plan.progression.surface_start_layer,
                    "surface_return_layer": plan.progression.surface_return_layer,
                    "peak_layers": list(plan.progression.peak_layers),
                    "source_z_bounds_mm": list(mapped_result.source_z_bounds_mm),
                    "mapped_z_bounds_mm": list(mapped_result.mapped_z_bounds_mm),
                    "mean_extrusion_length_ratio": compensation.mean_length_ratio,
                    "max_extrusion_length_ratio": compensation.max_length_ratio,
                    "extrusion_compensation_format": compensation.mode,
                    "min_extrusion_thickness_ratio": compensation.min_thickness_ratio,
                    "mean_extrusion_thickness_ratio": compensation.mean_thickness_ratio,
                    "max_extrusion_thickness_ratio": compensation.max_thickness_ratio,
                    "min_local_layer_height_mm": compensation.min_local_layer_height_mm,
                    "max_local_layer_height_mm": compensation.max_local_layer_height_mm,
                    "clamped_extrusion_segment_count": compensation.clamped_segment_count,
                },
                "build_axis": build_axis,
                "slicing_kernel": config.slicing_kernel,
                "resolved_config": resolved_config,
                "effective_infill_pattern": (
                    f"{slicing_metadata.get('effective_infill_pattern', config.infill_pattern)}（共形曲面映射）"
                ),
                "infill_pattern_execution": slicing_metadata.get(
                    "infill_pattern_execution"
                ),
                "planning_line_width": float(
                    config.line_width
                    if (
                        config.slicing_kernel != "legacy"
                        or config.planning_line_width is None
                    )
                    else config.planning_line_width
                ),
                "core_export_seconds": float(core_stats.get("total_s", 0.0)),
                "core_rows": int(core_stats.get("rows", 0)),
                "core_parts": int(core_stats.get("parts", 0)),
                "core_runtime": _core_runtime_info(),
            }

        xy_translation = normalize_job_xy_origin(
            job,
            target_xy=(float(config.start_x_mm), float(config.start_y_mm)),
            reference_material="R",
            reference_point="center",
            reference_xy=part_center_xy,
        )
        # The Core converter must preserve this already translated print-plane
        # frame.  It is not a source-NPZ frame whose lower-left is remapped.
        job.meta["core_input_frame"] = "print_plane"
        if core_source_job is not None:
            _translate_source_gcode_job_xy(core_source_job, xy_translation)
            core_source_job.meta["core_input_frame"] = "print_plane"
            if isinstance(slicing_metadata, dict) and "slicing" not in core_source_job.meta:
                core_source_job.meta["slicing"] = dict(slicing_metadata)
        primeline_enabled = _bool_param(params, "core_primeline_enabled", True)
        if slicing_kernel == "prusa":
            _prepend_prusa_startup_travel(
                job,
                start_xy=(float(config.start_x_mm), float(config.start_y_mm)),
                primeline_enabled=primeline_enabled,
                primeline_xy=(
                    _core_xy_param(params, "core_primeline_position_x", 0.0),
                    _core_xy_param(params, "core_primeline_position_y", -10.0),
                ),
                return_xy=(float(config.start_x_mm), float(config.start_y_mm)),
            )
            if core_source_job is not None and source_gcode_module is not None:
                core_source_job = source_gcode_module.prepend_prusa_startup_travel(
                    core_source_job,
                    start_xy=(float(config.start_x_mm), float(config.start_y_mm)),
                    primeline_enabled=primeline_enabled,
                    primeline_xy=(
                        _core_xy_param(params, "core_primeline_position_x", 0.0),
                        _core_xy_param(params, "core_primeline_position_y", -10.0),
                    ),
                    return_xy=(float(config.start_x_mm), float(config.start_y_mm)),
                )
        fiber_preview_paths = _fiber_preview_paths_from_job(job)
        if core_source_job is None:
            write_external_source_npz(job, npz_path)
        progress(45, "Prusa 路径生成完成，正在交给 path_processing_core")

        path_count = sum(len(group.paths) for group in job.material_paths)

        _ensure_offline_planner_import_paths()
        export_runner = importlib.import_module(
            "external_npz_preprocessor.export_runner"
        )
        process_params_module = importlib.import_module(
            "external_npz_preprocessor.process_params"
        )
        core_params = _parse_core_process_params(params, process_params_module)

        core_npz_path = job_dir / f"{Path(filename).stem}_core.npz"

        def core_progress(ratio: float) -> None:
            bounded = max(0.0, min(1.0, float(ratio)))
            progress(
                50 + int(bounded * 45),
                "正在执行 path_processing_core 并写出系统 NPZ",
            )

        if core_source_job is None:
            core_stats = export_runner.convert_external_npz(
                npz_path,
                core_npz_path,
                core_params,
                progress_callback=core_progress,
                chunk_size=5_000_000,
                reuse_parallel_workers=True,
            )
        else:
            core_stats = export_runner.convert_source_job(
                core_source_job,
                source_path=native_gcode_path,
                output_path=core_npz_path,
                params=core_params,
                progress_callback=core_progress,
                chunk_size=5_000_000,
                reuse_parallel_workers=True,
            )
        progress(98, "正在完成系统 NPZ 和时间元数据写入")
        # Display the exported execution geometry for every slicing branch.
        # Never overlay source commands on the final sampled trajectory.
        preview = _preview_payload_from_final_core_npz(
            core_npz_path,
            config,
            primeline_enabled=bool(core_params.primeline_enabled),
            primeline_origin=(
                float(core_params.primeline_x_mm),
                float(core_params.primeline_y_mm),
            ),
            primeline_length_mm=float(core_params.primeline_length_mm),
            build_plate_size_mm=(
                float(core_params.build_plate_x_mm),
                float(core_params.build_plate_y_mm),
            ),
        )
        download_path = _core_output_download_path(core_npz_path)
        download_path = _materialize_core_download(
            download_path,
            job_dir,
            is_surface=getattr(config, "curve_mode", "flat") == "sinusoidal",
            honeycomb_cell_size_mm=None,
        )
        return {
            "download_url": f"/outputs/{quote(stamp)}/{quote(download_path.name)}",
            "filename": download_path.name,
            "layers": len(preview["layers"]),
            "paths": path_count,
            "preview": preview,
            "recommendation": recommendation,
            "fiber_json": fiber_json_name,
            "build_axis": build_axis,
            "slicing_kernel": config.slicing_kernel,
            "resolved_config": resolved_config,
            "effective_infill_pattern": slicing_metadata.get(
                "effective_infill_pattern",
                "各向同性填充"
                if config.infill_pattern == "isotropic_from_first"
                else config.infill_pattern,
            ),
            "infill_pattern_execution": slicing_metadata.get(
                "infill_pattern_execution"
            ),
            "planning_line_width": float(
                config.line_width
                if (
                    config.slicing_kernel != "legacy"
                    or config.planning_line_width is None
                )
                else config.planning_line_width
            ),
            "core_export_seconds": float(core_stats.get("total_s", 0.0)),
            "core_rows": int(core_stats.get("rows", 0)),
            "core_parts": int(core_stats.get("parts", 0)),
            "dense_fiber_resin_override": core_stats.get(
                "dense_fiber_resin_override"
            ),
            "soluble_support": job.meta.get("soluble_support"),
        }

    def _handle_surface_npz_core_export(
        self,
        query: str,
        *,
        request_data=None,
        selected_path: Path | None = None,
        progress_callback=None,
    ) -> dict[str, object]:
        """Export an imported or recently mapped surface SourceNPZ directly to Core."""

        started_at = time.perf_counter()
        params, files = request_data or self._read_slice_request(query)

        def progress(value: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(value, message)

        progress(5, "正在读取映射曲面 NPZ")
        source_upload = files.get("source_npz")
        if source_upload is not None:
            source_name, source_bytes = source_upload
            source_filename = _safe_filename(source_name or "curved.npz")
        else:
            candidate = selected_path or type(self).surface_preview_selected_path
            if candidate is None or not candidate.is_file():
                raise ValueError(
                    "请先通过「导入曲面 NPZ」选择映射后的曲面 NPZ，或在切片时上传共形曲面 JSON。"
                )
            source_filename = _safe_filename(candidate.name)
            source_bytes = candidate.read_bytes()
        if len(source_bytes) > MAX_SURFACE_PREVIEW_NPZ_BYTES:
            raise ValueError("mapped source NPZ exceeds the 256 MB preview limit")

        from .surface_mapper.contracts import read_source_npz

        curved_source = read_source_npz(source_bytes, source_name=source_filename)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        job_dir = self.server_output_dir / stamp
        job_dir.mkdir(parents=True, exist_ok=True)
        persisted_source_path = job_dir / source_filename
        persisted_source_path.write_bytes(source_bytes)

        _ensure_offline_planner_import_paths()
        process_params_module = importlib.import_module(
            "external_npz_preprocessor.process_params"
        )
        core_params = _parse_core_process_params(params, process_params_module)
        slicing_meta = curved_source.meta.get("slicing")
        resolved_config = (
            slicing_meta.get("resolved_config", {})
            if isinstance(slicing_meta, dict)
            else {}
        )
        try:
            line_width = float(resolved_config.get("line_width", DEFAULT_RESIN_LINE_WIDTH_MM))
        except (TypeError, ValueError):
            line_width = float(DEFAULT_RESIN_LINE_WIDTH_MM)
        preview_config = SliceConfig(
            line_width=line_width,
            start_x_mm=float(core_params.start_x_mm),
            start_y_mm=float(core_params.start_y_mm),
        )
        core_npz_path = job_dir / f"{Path(source_filename).stem}_core.npz"
        progress(25, "映射曲面 NPZ 校验通过，正在交给 path_processing_core")
        core_stats, preview, download_path, path_count = _export_mapped_source_npz_to_core(
            curved_source,
            source_path=persisted_source_path,
            core_npz_path=core_npz_path,
            job_dir=job_dir,
            core_params=core_params,
            preview_config=preview_config,
            reference_xy=None,
            progress=progress,
        )
        surface_mapping = curved_source.meta.get("surface_mapping")
        return {
            "download_url": f"/outputs/{quote(stamp)}/{quote(download_path.name)}",
            "filename": download_path.name,
            "layers": len(preview["layers"]),
            "paths": path_count,
            "preview": preview,
            "effective_infill_pattern": "映射曲面 NPZ 轨迹",
            "source_npz_filename": source_filename,
            "surface_mapping": surface_mapping if isinstance(surface_mapping, dict) else None,
            "core_export_seconds": float(core_stats.get("total_s", 0.0)),
            "core_rows": int(core_stats.get("rows", 0)),
            "core_parts": int(core_stats.get("parts", 0)),
            "core_runtime": _core_runtime_info(),
            "workflow_timing": {"total_s": time.perf_counter() - started_at},
        }

    def _handle_conformal_slice(
        self,
        query: str,
        *,
        request_data=None,
        progress_callback=None,
    ) -> dict[str, object]:
        """Generate the STL-free rectangular conformal workflow and run Core."""

        workflow_started_at = time.perf_counter()
        phase_started_at = workflow_started_at
        phase_timings: dict[str, float] = {}
        params, files = request_data or self._read_slice_request(query)

        def progress(value: int, message: str) -> None:
            if progress_callback is not None:
                progress_callback(value, message)

        uploaded = files.get("conformal_spec")
        if uploaded is None:
            raise ValueError("请选择曲面或平面蜂窝结构 JSON")
        source_name, source_bytes = uploaded
        if _solid_experiment_payload(source_bytes):
            return self._handle_solid_experiment_slice(
                params,
                source_name,
                source_bytes,
                progress=progress,
            )
        source_filename = _safe_filename(source_name or "conformal_lattice_spec_v1.json")
        progress(3, "正在校验蜂窝结构设计 JSON")
        spec = load_conformal_lattice_spec(source_bytes)
        if not spec.part or not spec.manufacturing:
            raise ValueError("蜂窝结构路径仅支持矩形实体设计 JSON")
        is_planar = spec.source_provider == "planar"
        design_label = "平面蜂窝" if is_planar else "共形蜂窝"
        phase_timings["spec_validation_s"] = time.perf_counter() - phase_started_at

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        job_dir = self.server_output_dir / stamp
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / source_filename).write_bytes(source_bytes)

        _ensure_offline_planner_import_paths()
        process_params_module = importlib.import_module("external_npz_preprocessor.process_params")
        core_params = _parse_core_process_params(params, process_params_module)
        conformal_fiber_enabled = _bool_param(params, "conformal_fiber_enabled", True)
        from .conformal_lattice.material_source import prepare_material_source

        phase_started_at = time.perf_counter()
        conformal_source_job, run, brim_report, fiber_reinforcement = prepare_material_source(
            spec,
            core_params,
            params,
            progress=progress,
            phase_timings=phase_timings,
        )
        stack_plan = conformal_source_job.meta.get("physical_stack_plan")
        if not isinstance(stack_plan, dict):
            stack_plan = {}
        phase_started_at = time.perf_counter()
        normalize_job_xy_origin(
            conformal_source_job,
            target_xy=(float(core_params.start_x_mm), float(core_params.start_y_mm)),
            reference_material="R",
            reference_point="center",
        )
        conformal_source_job.meta["core_input_frame"] = "print_plane"
        # Conformal XYZABC paths already carry their real per-point surface
        # orientation.  The fallback ABC is therefore reserved for generated
        # flat-reference moves (notably the first-layer primeline), which must
        # remain at the calibrated flat pose regardless of the main-UI default.
        conformal_core_params = replace(
            core_params,
            default_a=0.0,
            default_b=0.0,
            default_c=0.0,
        )
        core_source_job = external_source_job_to_core_source_job(
            conformal_source_job,
            default_abc=conformal_core_params.default_abc,
        )
        core_source_job.meta["core_input_frame"] = "print_plane"
        phase_timings["core_source_preparation_s"] = time.perf_counter() - phase_started_at

        export_runner = importlib.import_module("external_npz_preprocessor.export_runner")
        core_npz_path = job_dir / ("planar_honeycomb_core.npz" if is_planar else "conformal_lattice_core.npz")

        def core_progress(ratio: float) -> None:
            progress(60 + int(max(0.0, min(1.0, float(ratio))) * 35), "正在执行 path_processing_core 并写出系统 NPZ")

        phase_started_at = time.perf_counter()
        core_stats = export_runner.convert_source_job(
            core_source_job,
            source_path=job_dir / source_filename,
            output_path=core_npz_path,
            params=conformal_core_params,
            progress_callback=core_progress,
            chunk_size=5_000_000,
            reuse_parallel_workers=True,
        )
        phase_timings["core_export_s"] = time.perf_counter() - phase_started_at
        progress(97, "正在生成主界面三维预览")
        # This branch has already passed through Core.  Use the final NPZ for
        # the visible result so the browser never presents the pre-Core source
        # graph as if it were the exported trajectory.
        phase_started_at = time.perf_counter()
        preview = _preview_payload_from_final_core_npz(
            core_npz_path,
            SliceConfig(
                line_width=2.0,
                start_x_mm=float(core_params.start_x_mm),
                start_y_mm=float(core_params.start_y_mm),
            ),
            primeline_enabled=bool(core_params.primeline_enabled),
            primeline_origin=(
                float(core_params.primeline_x_mm),
                float(core_params.primeline_y_mm),
            ),
            primeline_length_mm=float(core_params.primeline_length_mm),
            build_plate_size_mm=(
                float(core_params.build_plate_x_mm),
                float(core_params.build_plate_y_mm),
            ),
        )
        if preview.get("primeline_origin") is not None:
            preview["core_overlay"] = {
                "primeline_origin": preview["primeline_origin"],
            }
        phase_timings["preview_s"] = time.perf_counter() - phase_started_at
        download_path = _core_output_download_path(core_npz_path)
        download_path = _materialize_core_download(
            download_path,
            job_dir,
            is_surface=not is_planar,
            honeycomb_cell_size_mm=float(spec.lattice["base_cell_size_mm"]),
            filename=honeycomb_download_filename(
                spec.source_surface,
                spec.lattice,
                material="纤维" if conformal_fiber_enabled else "树脂",
                extension=download_path.suffix,
            ),
        )
        path_count = sum(len(group.paths) for group in conformal_source_job.material_paths)
        result: dict[str, object] = {
            "download_url": f"/outputs/{quote(stamp)}/{quote(download_path.name)}",
            "filename": download_path.name,
            "layers": len(preview["layers"]),
            "paths": path_count,
            "preview": preview,
            "effective_infill_pattern": f"{design_label}连续路径",
            "design_kind": "planar_honeycomb" if is_planar else "conformal_honeycomb",
            "design_label": design_label,
            "infill_pattern_execution": {"applied": True, "mode": "continuous_course_network_v1"},
            "conformal_lattice": run.report,
            "fiber_reinforcement": fiber_reinforcement.report,
            "dynamic_resin_extrusion": fiber_reinforcement.report.get("dynamic_resin_extrusion", {}),
            "height_plan": stack_plan,
            "brim": brim_report,
            "nominal_final_height_mm": fiber_reinforcement.nominal_final_height_mm,
            "core_export_seconds": float(core_stats.get("total_s", 0.0)),
            "core_rows": int(core_stats.get("rows", 0)),
            "core_parts": int(core_stats.get("parts", 0)),
            "core_parallel_timing": {
                key: core_stats[key]
                for key in (
                    "parallel_workers",
                    "parallel_layers",
                    "parallel_worker_pool_s",
                    "parallel_worker_sum_s",
                    "parallel_worker_max_s",
                    "parallel_worker_floor_s",
                    "parallel_schedule_gap_s",
                    "parallel_worker_utilization",
                    "parallel_full_execution_speed_workers",
                    "parallel_first_wave_start_span_s",
                    "parallel_max_queue_delay_s",
                    "parallel_layer_timings",
                    "parallel_merge_s",
                )
                if key in core_stats
            },
            "core_profile_timing": {
                key: float(core_stats[key])
                for key in (
                    "fit_s",
                    "fit_lsq_total_s",
                    "sample_s",
                    "sample_arc_map_s",
                    "sample_lookup_s",
                    "sample_deboor_s",
                    "sample_pose_s",
                    "sample_extrude_s",
                    "write_s",
                )
                if key in core_stats
            },
            "core_runtime": _core_runtime_info(),
        }
        if _bool_param(params, "conformal_debug_export", False):
            from .conformal_lattice.pipeline import write_conformal_lattice_outputs

            progress(98, "正在导出共形调试中间结果")
            debug_outputs = write_conformal_lattice_outputs(run, job_dir)
            # Keep the optional source NPZ inspectable, but make it describe
            # the same post-replacement R/F paths passed to Core rather than
            # the superseded structural honeycomb macro partitions.
            production_source_path = debug_outputs["paths"]
            write_external_source_npz(conformal_source_job, production_source_path)
            debug_path = _conformal_debug_download_path(debug_outputs, job_dir)
            result.update(
                {
                    "debug_download_url": f"/outputs/{quote(stamp)}/{quote(debug_path.name)}",
                    "debug_filename": debug_path.name,
                }
            )
        phase_timings["total_s"] = time.perf_counter() - workflow_started_at
        result["workflow_timing"] = phase_timings
        return result

    def _handle_solid_experiment_slice(
        self,
        params: dict[str, list[str]],
        source_name: str | None,
        source_bytes: bytes,
        *,
        progress,
    ) -> dict[str, object]:
        """Send the fixed ten-layer solid experiment directly to Core."""

        started_at = time.perf_counter()
        phase_started_at = started_at
        phase_timings: dict[str, float] = {}
        progress(3, "正在校验双正弦实体实验设计 JSON")
        spec = load_solid_experiment_spec(source_bytes)
        phase_timings["spec_validation_s"] = time.perf_counter() - phase_started_at

        _ensure_offline_planner_import_paths()
        process_params_module = importlib.import_module("external_npz_preprocessor.process_params")
        core_params = _parse_core_process_params(params, process_params_module)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        job_dir = self.server_output_dir / stamp
        job_dir.mkdir(parents=True, exist_ok=True)
        source_filename = _safe_filename(source_name or "solid_double_sine_spec_v1.json")
        (job_dir / source_filename).write_bytes(source_bytes)

        progress(12, "正在生成双正弦实体树脂层和末层连续纤维路径")
        phase_started_at = time.perf_counter()
        source_job = build_solid_experiment_source_job(spec, core_params=core_params)
        phase_timings["geometry_and_pathing_s"] = time.perf_counter() - phase_started_at

        from .conformal_lattice.brim import ConformalBrimSettings, apply_conformal_brim

        # Brim is opt-in. When it is off, skip parsing the numeric fields so a
        # stale/invalid honeycomb Brim value cannot fail an experiment export.
        brim_enabled = _bool_param(params, "prusa_brim_enabled", False)
        if brim_enabled:
            brim_settings = ConformalBrimSettings(
                enabled=True,
                width_mm=_float_param(params, "prusa_brim_width", 5.0),
                brim_type=params.get("prusa_brim_type", ["outer_only"])[0],  # type: ignore[arg-type]
                separation_mm=_float_param(params, "prusa_brim_separation", 0.0),
                one_stroke=_bool_param(params, "prusa_brim_one_stroke", False),
                # Same calibrated two-millimetre bead centreline as the
                # honeycomb route; the experiment perimeter is the footprint.
                line_width_mm=2.0,
            )
        else:
            brim_settings = ConformalBrimSettings(
                enabled=False, width_mm=0.0, brim_type="outer_only",
                separation_mm=0.0, one_stroke=False, line_width_mm=2.0,
            )
        brim_report = apply_conformal_brim(source_job, brim_settings)
        progress(55, "正在将双正弦实体连续路径适配为 Core SourceJob")
        phase_started_at = time.perf_counter()
        normalize_job_xy_origin(
            source_job,
            target_xy=(float(core_params.start_x_mm), float(core_params.start_y_mm)),
            reference_material="R",
            reference_point="center",
        )
        source_job.meta["core_input_frame"] = "print_plane"
        # XYZABC is authored on the surface. Core's fallback pose is for
        # generated flat moves such as the primeline, just as in the honeycomb route.
        experiment_core_params = replace(core_params, default_a=0.0, default_b=0.0, default_c=0.0)
        core_source_job = external_source_job_to_core_source_job(
            source_job,
            default_abc=experiment_core_params.default_abc,
        )
        core_source_job.meta["core_input_frame"] = "print_plane"
        phase_timings["core_source_preparation_s"] = time.perf_counter() - phase_started_at

        export_runner = importlib.import_module("external_npz_preprocessor.export_runner")
        core_npz_path = job_dir / "solid_double_sine_experiment_core.npz"

        def core_progress(ratio: float) -> None:
            progress(60 + int(max(0.0, min(1.0, float(ratio))) * 35), "正在执行 path_processing_core 并写出系统 NPZ")

        phase_started_at = time.perf_counter()
        core_stats = export_runner.convert_source_job(
            core_source_job,
            source_path=job_dir / source_filename,
            output_path=core_npz_path,
            params=experiment_core_params,
            progress_callback=core_progress,
            chunk_size=5_000_000,
            reuse_parallel_workers=True,
        )
        phase_timings["core_export_s"] = time.perf_counter() - phase_started_at
        progress(97, "正在生成双正弦实体的最终 Core 轨迹预览")
        phase_started_at = time.perf_counter()
        preview = _preview_payload_from_final_core_npz(
            core_npz_path,
            SliceConfig(
                line_width=2.0,
                start_x_mm=float(core_params.start_x_mm),
                start_y_mm=float(core_params.start_y_mm),
            ),
            primeline_enabled=bool(core_params.primeline_enabled),
            primeline_origin=(float(core_params.primeline_x_mm), float(core_params.primeline_y_mm)),
            primeline_length_mm=float(core_params.primeline_length_mm),
            build_plate_size_mm=(
                float(core_params.build_plate_x_mm),
                float(core_params.build_plate_y_mm),
            ),
        )
        if preview.get("primeline_origin") is not None:
            preview["core_overlay"] = {"primeline_origin": preview["primeline_origin"]}
        phase_timings["preview_s"] = time.perf_counter() - phase_started_at
        download_path = _core_output_download_path(core_npz_path)
        download_path = _materialize_core_download(
            download_path,
            job_dir,
            is_surface=True,
            honeycomb_cell_size_mm=None,
            filename=f"{datetime.now():%m-%d}-双正弦实体实验-树脂纤维{download_path.suffix}",
        )
        phase_timings["total_s"] = time.perf_counter() - started_at
        return {
            "download_url": f"/outputs/{quote(stamp)}/{quote(download_path.name)}",
            "filename": download_path.name,
            "layers": len(preview["layers"]),
            "paths": sum(len(group.paths) for group in source_job.material_paths),
            "preview": preview,
            "effective_infill_pattern": "双正弦实体实验连续路径",
            "design_kind": "solid_double_sine_experiment",
            "design_label": "双正弦实体实验",
            "infill_pattern_execution": {"applied": True, "mode": "solid_zigzag_experiment_v1"},
            "solid_experiment": {
                "format": SOLID_EXPERIMENT_FORMAT,
                "source_surface_sha256": spec.source_sha256,
                "resin_layer_count": spec.resin_layer_count,
            },
            "fiber_reinforcement": {
                "enabled": True,
                "mode": "double_final_fiber_path_v1",
                "total_fiber_path_count": 2,
            },
            "brim": brim_report,
            "core_export_seconds": float(core_stats.get("total_s", 0.0)),
            "core_rows": int(core_stats.get("rows", 0)),
            "core_parts": int(core_stats.get("parts", 0)),
            "core_parallel_timing": {
                key: core_stats[key]
                for key in (
                    "parallel_workers", "parallel_layers", "parallel_worker_pool_s",
                    "parallel_worker_sum_s", "parallel_worker_max_s", "parallel_worker_floor_s",
                    "parallel_schedule_gap_s", "parallel_worker_utilization",
                    "parallel_full_execution_speed_workers", "parallel_first_wave_start_span_s",
                    "parallel_max_queue_delay_s", "parallel_layer_timings", "parallel_merge_s",
                )
                if key in core_stats
            },
            "core_profile_timing": {
                key: float(core_stats[key])
                for key in (
                    "fit_s", "fit_lsq_total_s", "sample_s", "sample_arc_map_s",
                    "sample_lookup_s", "sample_deboor_s", "sample_pose_s",
                    "sample_extrude_s", "write_s",
                )
                if key in core_stats
            },
            "core_runtime": _core_runtime_info(),
            "workflow_timing": phase_timings,
        }

    def _read_slice_request(
        self, query: str
    ) -> tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise ValueError("missing request body")
        body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")
        if content_type.startswith("multipart/form-data"):
            return _parse_multipart_form(content_type, body)

        params = _parse_query_preserving_optional_blanks(query)
        filename = params.get("filename", ["input.stl"])[0]
        return params, {"stl_file": (filename, body)}

    def _send_html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_json(
        self,
        payload: dict[str, object],
        status: HTTPStatus = HTTPStatus.OK,
        *,
        attachment_name: str | None = None,
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if attachment_name:
            encoded_name = quote(attachment_name, safe="")
            fallback_name = attachment_name if attachment_name.isascii() else "honeycomb.json"
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{fallback_name}"; filename*=UTF-8\'\'{encoded_name}',
            )
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _save_ui_settings(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise ValueError("missing settings payload")
        raw = json.loads(self.rfile.read(content_length).decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("settings payload must be an object")

        core_values = raw.get("core", {})
        if isinstance(core_values, dict):
            _ensure_offline_planner_import_paths()
            process_module = importlib.import_module(
                "external_npz_preprocessor.process_params"
            )
            param_config = importlib.import_module(
                "external_npz_preprocessor.param_config"
            )
            core_form_values = _coerce_form_params(core_values)
            params = _parse_core_process_params(core_form_values, process_module)
            prusa_values = raw.get("prusa", {})
            # ``start_x_mm``/``start_y_mm`` now belong to the Core part-origin
            # fields.  Older browsers still submit the retired Prusa aliases;
            # only use those aliases when the new Core fields are absent, so
            # a stale hidden Prusa value cannot overwrite the user's 60/85
            # placement while settings are being persisted.
            has_core_part_position = (
                "core_part_position_x" in core_form_values
                or "core_part_position_y" in core_form_values
            )
            if isinstance(prusa_values, dict) and not has_core_part_position:
                existing = _load_core_print_params()
                start_x = prusa_values.get("prusa_start_x_mm", existing.start_x_mm)
                start_y = prusa_values.get("prusa_start_y_mm", existing.start_y_mm)
                if start_x not in (None, "") and start_y not in (None, ""):
                    params = replace(
                        params,
                        start_x_mm=float(start_x),
                        start_y_mm=float(start_y),
                    )
            param_config.save_print_params(params, _core_print_params_path())

        prusa_values = raw.get("prusa", {})
        if isinstance(prusa_values, dict):
            current = _load_prusa_params()
            current.update(_normalize_prusa_params(prusa_values))
            _save_prusa_params(current)

    def _send_output_file(self, relative_url_path: str) -> None:
        parts = [unquote(part) for part in relative_url_path.split("/") if part]
        target = self.server_output_dir.joinpath(*parts).resolve()
        if not str(target).startswith(str(self.server_output_dir)) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        # ``send_header`` writes Latin-1 bytes.  Keep an ASCII fallback for
        # legacy clients and carry the real Chinese filename via RFC 5987;
        # putting the Unicode name directly in ``filename`` closes the local
        # connection with ``ERR_EMPTY_RESPONSE`` on Windows.
        fallback_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", target.name) or "download.npz"
        encoded_name = quote(target.name, safe="")
        self.send_header(
            "Content-Disposition",
            f"attachment; filename=\"{fallback_name}\"; filename*=UTF-8''{encoded_name}",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_printhead_asset(self, asset_name: str) -> None:
        allowed_types = {
            ".glb": "model/gltf-binary",
            ".json": "application/json; charset=utf-8",
        }
        target = (PRINTHEAD_ASSET_DIR / unquote(asset_name)).resolve()
        if (
            target.parent != PRINTHEAD_ASSET_DIR.resolve()
            or target.suffix.lower() not in allowed_types
            or not target.is_file()
        ):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", allowed_types[target.suffix.lower()])
        cache_control = "no-cache" if target.suffix.lower() == ".json" else "public, max-age=3600"
        self.send_header("Cache-Control", cache_control)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


_OPTIONAL_BLANKABLE_QUERY_KEYS = frozenset(
    {
        "core_resin_layer_start_prime",
        "core_resin_layer_end_retract",
        "core_resin_e_override",
        "core_fiber_corner_max_tangential_accel",
        "core_fiber_corner_max_tangential_decel",
        "core_fiber_corner_max_normal_accel",
        "core_fiber_corner_max_jerk",
        "conformal_fiber_line_width_mm",
        "conformal_fiber_filament_diameter_mm",
        "conformal_fiber_layer_height_mm",
        "conformal_fiber_pair_clearance_mm",
    }
)


def _parse_query_preserving_optional_blanks(query: str) -> dict[str, list[str]]:
    """Parse URL query preserving explicit blank values for clearable optional overrides."""

    raw = parse_qs(query, keep_blank_values=True)
    out: dict[str, list[str]] = {}
    for key, vals in raw.items():
        non_empty = [v for v in vals if v != ""]
        if non_empty:
            out[key] = non_empty
        elif key in _OPTIONAL_BLANKABLE_QUERY_KEYS:
            out[key] = [""]
    return out


def _extract_runtime_conformal_fiber_overrides(
    params: dict[str, list[str]],
) -> dict[str, float | None]:
    """Extract explicit runtime conformal fiber overrides shared by estimate and preview."""

    return {
        "fiber_line_width_mm": (
            _optional_float_param(params, "conformal_fiber_line_width_mm")
            if "conformal_fiber_line_width_mm" in params
            else None
        ),
        "fiber_filament_diameter_mm": (
            _optional_float_param(params, "conformal_fiber_filament_diameter_mm")
            if "conformal_fiber_filament_diameter_mm" in params
            else None
        ),
        "fiber_layer_height_mm": (
            _optional_float_param(params, "conformal_fiber_layer_height_mm")
            if "conformal_fiber_layer_height_mm" in params
            else None
        ),
        "fiber_pair_clearance_mm": (
            _optional_float_param(params, "conformal_fiber_pair_clearance_mm")
            if "conformal_fiber_pair_clearance_mm" in params
            else None
        ),
    }


def _float_param(params: dict[str, list[str]], name: str, default: float) -> float:
    raw = params.get(name, [str(default)])[0]
    return float(raw if raw != "" else default)


def _core_xy_param(params: dict[str, list[str]], name: str, default: float) -> float:
    """Read a Core XY field while preserving both historical coordinate contracts.

    Current ``*_position_[xy]`` values are absolute print-plane coordinates.
    The older ``core_primeline_[xy]_mm`` fields were offsets from the selected
    part position, so translate those aliases before passing them to Core.
    """

    if name in params:
        return _float_param(params, name, default)
    millimetre_alias = f"{name}_mm"
    if millimetre_alias in params:
        return _float_param(params, millimetre_alias, default)
    prefix = "core_primeline_position_"
    if name.startswith(prefix):
        axis = name.removeprefix(prefix)
        legacy_name = f"core_primeline_{axis}_mm"
        if legacy_name in params:
            part_default = _float_param(params, f"prusa_start_{axis}_mm", 0.0)
            part_position = _core_xy_param(
                params,
                f"core_part_position_{axis}",
                part_default,
            )
            return part_position + _float_param(params, legacy_name, 0.0)
    return float(default)


def _optional_float_param(params: dict[str, list[str]], name: str) -> float | None:
    raw = params.get(name, [""])[0].strip()
    return None if raw == "" else float(raw)


def _int_param(params: dict[str, list[str]], name: str, default: int) -> int:
    raw = params.get(name, [str(default)])[0]
    return int(raw if raw != "" else default)


def _optional_int_param(params: dict[str, list[str]], name: str) -> int | None:
    raw = params.get(name, [""])[0].strip()
    return None if raw == "" else int(raw)


def _bool_param(params: dict[str, list[str]], name: str, default: bool) -> bool:
    raw = params.get(name, [str(default).lower()])[0].strip().lower()
    return raw in ("1", "true", "yes", "on")


def _parse_shared_slice_config(
    params: dict[str, list[str]],
    slicing_kernel: str,
) -> dict[str, Any]:
    """Read only inputs shared by every supported slicing backend."""

    prusa_defaults = _load_prusa_params()
    layer_height = _float_param(
        params,
        "layer_height",
        float(prusa_defaults.get("layer_height", DEFAULT_RESIN_LAYER_HEIGHT_MM)),
    )
    line_width = _float_param(
        params,
        "line_width",
        float(prusa_defaults.get("line_width", DEFAULT_RESIN_LINE_WIDTH_MM)),
    )
    tolerance = _optional_float_param(params, "tolerance")
    return {
        "slicing_kernel": slicing_kernel,
        "layer_height": layer_height,
        "first_layer_height": _float_param(
            params,
            "first_layer_height",
            float(prusa_defaults.get("first_layer_height", layer_height)),
        ),
        "line_width": line_width,
        "requested_build_axis": params.get(
            "build_axis", [str(prusa_defaults.get("build_axis", "auto"))]
        )[0],
        "z_min": _optional_float_param(params, "z_min"),
        "z_max": _optional_float_param(params, "z_max"),
        "tolerance": (
            tolerance
            if tolerance is not None
            else recommended_geometry_tolerance(layer_height, line_width)
        ),
    }


def _resolve_core_build_plate_and_part_center(
    params: dict[str, list[str]],
    *,
    default_start_x: float,
    default_start_y: float,
    default_plate_x: float = 250.0,
    default_plate_y: float = 250.0,
    default_center_on_plate: bool = True,
) -> tuple[float, float, bool, float, float]:
    """Return ``(plate_x, plate_y, center_on_plate, effective_start_x, effective_start_y)``.

    When ``core_center_part_on_build_plate`` is enabled, the part's geometric
    center is placed at the build-plate center ``(plate_x / 2, plate_y / 2)``.
    Primeline coordinates remain completely independent.
    """

    plate_x = _float_param(params, "core_build_plate_x", default_plate_x)
    plate_y = _float_param(params, "core_build_plate_y", default_plate_y)
    if not math.isfinite(plate_x) or plate_x <= 0.0:
        raise ValueError("打印平板 X 尺寸必须大于 0")
    if not math.isfinite(plate_y) or plate_y <= 0.0:
        raise ValueError("打印平板 Y 尺寸必须大于 0")

    has_explicit_center = "core_center_part_on_build_plate" in params
    has_explicit_manual_xy = any(
        key in params and params[key] and str(params[key][0]).strip() != ""
        for key in (
            "core_part_position_x",
            "core_part_position_y",
            "prusa_start_x_mm",
            "prusa_start_y_mm",
        )
    )
    if has_explicit_center:
        center_on_plate = _bool_param(
            params, "core_center_part_on_build_plate", default_center_on_plate
        )
    elif has_explicit_manual_xy:
        center_on_plate = False
    else:
        center_on_plate = bool(default_center_on_plate)

    manual_start_x = _core_xy_param(
        params,
        "core_part_position_x",
        _float_param(params, "prusa_start_x_mm", default_start_x),
    )
    manual_start_y = _core_xy_param(
        params,
        "core_part_position_y",
        _float_param(params, "prusa_start_y_mm", default_start_y),
    )
    if center_on_plate:
        return (plate_x, plate_y, True, plate_x * 0.5, plate_y * 0.5)
    return (plate_x, plate_y, False, manual_start_x, manual_start_y)


def _base_slice_config_fields(
    shared: dict[str, Any],
    build_axis: str,
) -> dict[str, Any]:
    return {
        "material": "R",
        "layer_height": shared["layer_height"],
        "first_layer_height": shared["first_layer_height"],
        "line_width": shared["line_width"],
        "z_min": shared["z_min"],
        "z_max": shared["z_max"],
        "tolerance": shared["tolerance"],
        "build_axis": build_axis,
    }


def _parse_core_process_params(
    params: dict[str, list[str]], module, defaults=None
) -> object:
    """Build process_core parameters from the dedicated KUKA settings panel."""

    defaults = defaults or _load_core_print_params()
    resin_defaults = defaults.resin
    fiber_defaults = defaults.fiber
    export_defaults = defaults.export
    resin = module.ResinProcessParams(
        layer_height_mm=_float_param(params, "core_resin_layer_height", resin_defaults.layer_height_mm),
        extrusion_scale=_float_param(params, "core_resin_extrusion_scale", resin_defaults.extrusion_scale),
        feed_mm_s=_float_param(params, "core_resin_feed", resin_defaults.feed_mm_s),
        first_layer_feed_mm_s=_float_param(params, "core_resin_first_layer_feed", resin_defaults.first_layer_feed_mm_s),
        temperature_c=_float_param(params, "core_resin_temp", resin_defaults.temperature_c),
        # Cooling is a fixed process requirement; it is intentionally not a UI option.
        fan_enabled=True,
        prime_length_mm=_float_param(params, "core_resin_prime_length", resin_defaults.prime_length_mm),
        prime_speed_mm_s=_float_param(params, "core_resin_prime_speed", resin_defaults.prime_speed_mm_s),
        retract_length_mm=_float_param(params, "core_resin_retract_length", resin_defaults.retract_length_mm),
        retract_speed_mm_s=_float_param(params, "core_resin_retract_speed", resin_defaults.retract_speed_mm_s),
        layer_start_prime_mm=(
            _optional_float_param(params, "core_resin_layer_start_prime")
            if "core_resin_layer_start_prime" in params else resin_defaults.layer_start_prime_mm
        ),
        layer_end_retract_mm=(
            _optional_float_param(params, "core_resin_layer_end_retract")
            if "core_resin_layer_end_retract" in params else resin_defaults.layer_end_retract_mm
        ),
        coast_distance_mm=_float_param(params, "core_resin_coast_distance", resin_defaults.coast_distance_mm),
        layer_last_coast_distance_mm=_float_param(params, "core_resin_layer_last_coast_distance", resin_defaults.layer_last_coast_distance_mm),
        e_per_mm_override=(
            _optional_float_param(params, "core_resin_e_override")
            if "core_resin_e_override" in params
            else resin_defaults.e_per_mm_override
        ),
        pva_extrusion_scale=_float_param(
            params, "core_resin_pva_extrusion_scale", resin_defaults.pva_extrusion_scale
        ),
        pva_feed_mm_s=_float_param(
            params, "core_resin_pva_feed", resin_defaults.pva_feed_mm_s
        ),
        pva_corner_slowdown_enabled=_bool_param(
            params,
            "core_resin_pva_corner_slowdown",
            resin_defaults.pva_corner_slowdown_enabled,
        ),
        pva_corner_min_speed_ratio=_float_param(
            params,
            "core_resin_pva_corner_min_speed_ratio",
            resin_defaults.pva_corner_min_speed_ratio,
        ),
        auto_dense_fiber_extrusion_enabled=_bool_param(
            params,
            "core_resin_auto_dense_fiber_extrusion",
            getattr(resin_defaults, "auto_dense_fiber_extrusion_enabled", True),
        ),
        dense_fiber_extrusion_scale=_float_param(
            params,
            "core_resin_dense_fiber_extrusion_scale",
            getattr(resin_defaults, "dense_fiber_extrusion_scale", 0.8),
        ),
    )
    fiber = module.FiberProcessParams(
        layer_height_mm=_float_param(params, "core_fiber_layer_height", fiber_defaults.layer_height_mm),
        extrusion_scale=_float_param(params, "core_fiber_extrusion_scale", fiber_defaults.extrusion_scale),
        feed_mm_s=_float_param(params, "core_fiber_feed", fiber_defaults.feed_mm_s),
        first_layer_feed_mm_s=_float_param(params, "core_fiber_first_layer_feed", fiber_defaults.first_layer_feed_mm_s),
        temperature_c=_float_param(params, "core_fiber_temp", fiber_defaults.temperature_c),
        fan_enabled=True,
        prime_length_mm=_float_param(params, "core_fiber_prime_length", fiber_defaults.prime_length_mm),
        prime_speed_mm_s=_float_param(params, "core_fiber_prime_speed", fiber_defaults.prime_speed_mm_s),
        retract_length_mm=_float_param(params, "core_fiber_retract_length", fiber_defaults.retract_length_mm),
        retract_speed_mm_s=_float_param(params, "core_fiber_retract_speed", fiber_defaults.retract_speed_mm_s),
        start_accel_s=_float_param(params, "core_fiber_start_accel", fiber_defaults.start_accel_s),
        corner_outer_arc_compensation_enabled=_bool_param(
            params,
            "core_fiber_corner_outer_arc_compensation",
            fiber_defaults.corner_outer_arc_compensation_enabled,
        ),
        corner_effective_half_width_mm=_float_param(
            params,
            "core_fiber_corner_effective_half_width",
            fiber_defaults.corner_effective_half_width_mm,
        ),
        corner_straight_radius_mm=_float_param(
            params,
            "core_fiber_corner_straight_radius",
            fiber_defaults.corner_straight_radius_mm,
        ),
        corner_full_radius_mm=_float_param(
            params,
            "core_fiber_corner_full_radius",
            fiber_defaults.corner_full_radius_mm,
        ),
        corner_max_extrusion_scale=_float_param(
            params,
            "core_fiber_corner_max_extrusion_scale",
            fiber_defaults.corner_max_extrusion_scale,
        ),
        corner_curvature_window_mm=_float_param(
            params,
            "core_fiber_corner_curvature_window",
            fiber_defaults.corner_curvature_window_mm,
        ),
        corner_cap_extrusion_rate=_bool_param(
            params,
            "core_fiber_corner_cap_extrusion_rate",
            fiber_defaults.corner_cap_extrusion_rate,
        ),
        corner_slowdown_enabled=_bool_param(
            params,
            "core_fiber_corner_slowdown",
            fiber_defaults.corner_slowdown_enabled,
        ),
        corner_min_speed_ratio=_float_param(
            params,
            "core_fiber_corner_min_speed_ratio",
            fiber_defaults.corner_min_speed_ratio,
        ),
        corner_max_tangential_accel_mm_s2=(
            _optional_float_param(params, "core_fiber_corner_max_tangential_accel")
            if "core_fiber_corner_max_tangential_accel" in params
            else getattr(fiber_defaults, "corner_max_tangential_accel_mm_s2", None)
        ),
        corner_max_tangential_decel_mm_s2=(
            _optional_float_param(params, "core_fiber_corner_max_tangential_decel")
            if "core_fiber_corner_max_tangential_decel" in params
            else getattr(fiber_defaults, "corner_max_tangential_decel_mm_s2", None)
        ),
        corner_max_normal_accel_mm_s2=(
            _optional_float_param(params, "core_fiber_corner_max_normal_accel")
            if "core_fiber_corner_max_normal_accel" in params
            else getattr(fiber_defaults, "corner_max_normal_accel_mm_s2", None)
        ),
        corner_max_jerk_mm_s3=(
            _optional_float_param(params, "core_fiber_corner_max_jerk")
            if "core_fiber_corner_max_jerk" in params
            else getattr(fiber_defaults, "corner_max_jerk_mm_s3", None)
        ),
        lead_in_enabled=_bool_param(
            params,
            "core_fiber_lead_in_enabled",
            fiber_defaults.lead_in_enabled,
        ),
        lead_in_distance_mm=_float_param(
            params,
            "core_fiber_lead_in_distance",
            fiber_defaults.lead_in_distance_mm,
        ),
        lead_in_feed_mm_s=_float_param(
            params,
            "core_fiber_lead_in_feed",
            fiber_defaults.lead_in_feed_mm_s,
        ),
    )
    export = module.CoreExportParams(
        # Machine calibration is injected only by the live upper computer.
        # The offline slicer always emits a reusable, zero-offset base NPZ.
        fiber_x_print_compensation_mm=0.0,
        fiber_y_print_compensation_mm=0.0,
        fiber_z_print_compensation_mm=0.0,
        resin_z_print_compensation_mm=0.0,
        enable_extrude_wait=_bool_param(params, "core_enable_extrude_wait", export_defaults.enable_extrude_wait),
        enable_travel_extrude_overlap=_bool_param(
            params, "core_enable_travel_extrude_overlap", export_defaults.enable_travel_extrude_overlap
        ),
        initial_tool_id=_int_param(params, "core_initial_tool", export_defaults.initial_tool_id),
        tool_change_safe_lift_mm=_float_param(params, "core_tool_safe_lift", export_defaults.tool_change_safe_lift_mm),
        cut_lift_mm=_float_param(params, "core_cut_lift", export_defaults.cut_lift_mm),
        cut_retract_ratio=_float_param(params, "core_cut_retract_ratio", export_defaults.cut_retract_ratio),
        cut_retract_delay_s=_float_param(params, "core_cut_retract_delay", export_defaults.cut_retract_delay_s),
        cut_travel_delay_s=_float_param(params, "core_cut_travel_delay", export_defaults.cut_travel_delay_s),
        fiber_retract_length_mm=_optional_float_param(params, "core_fiber_retract_override") if "core_fiber_retract_override" in params else export_defaults.fiber_retract_length_mm,
        external_npz_cut_absolute_e=_bool_param(
            params, "core_external_npz_cut_absolute_e", export_defaults.external_npz_cut_absolute_e
        ),
    )
    (
        build_plate_x_mm,
        build_plate_y_mm,
        center_part_on_build_plate,
        effective_start_x_mm,
        effective_start_y_mm,
    ) = _resolve_core_build_plate_and_part_center(
        params,
        default_start_x=defaults.start_x_mm,
        default_start_y=defaults.start_y_mm,
        default_plate_x=getattr(defaults, "build_plate_x_mm", 250.0),
        default_plate_y=getattr(defaults, "build_plate_y_mm", 250.0),
        default_center_on_plate=getattr(defaults, "center_part_on_build_plate", True),
    )
    return module.ProcessParams(
        resin=resin,
        fiber=fiber,
        travel_feed_mm_s=_float_param(params, "core_travel_feed", defaults.travel_feed_mm_s),
        first_layer_travel_feed_mm_s=_float_param(
            params, "core_first_layer_travel_feed", defaults.first_layer_travel_feed_mm_s
        ),
        default_a=_float_param(params, "core_default_a", defaults.default_a),
        default_b=_float_param(params, "core_default_b", defaults.default_b),
        default_c=_float_param(params, "core_default_c", defaults.default_c),
        # The Prusa UI normalizes the source job to this placement before it
        # is written. Pass the same placement into Core so the converter's
        # source-minimum normalization preserves the requested machine frame
        # instead of translating the material paths back to (0, 0).
        start_x_mm=effective_start_x_mm,
        start_y_mm=effective_start_y_mm,
        build_plate_x_mm=build_plate_x_mm,
        build_plate_y_mm=build_plate_y_mm,
        center_part_on_build_plate=center_part_on_build_plate,
        primeline_enabled=_bool_param(params, "core_primeline_enabled", defaults.primeline_enabled),
        primeline_x_mm=_core_xy_param(params, "core_primeline_position_x", 0.0),
        primeline_y_mm=_core_xy_param(params, "core_primeline_position_y", -10.0),
        primeline_length_mm=_float_param(params, "core_primeline_length", defaults.primeline_length_mm),
        prime_settle_s=_float_param(params, "core_prime_settle", defaults.prime_settle_s),
        dt=_float_param(params, "core_dt", defaults.dt),
        max_tcp_orientation_speed_deg_s=_float_param(
            params,
            "core_max_tcp_orientation_speed",
            defaults.max_tcp_orientation_speed_deg_s,
        ),
        corner_angle_deg=_float_param(params, "core_corner_angle", defaults.corner_angle_deg),
        corner_retreat_ratio=_float_param(params, "core_corner_retreat_ratio", defaults.corner_retreat_ratio),
        spline_max_error_mm=_float_param(params, "core_spline_max_error", defaults.spline_max_error_mm),
        spline_max_angle_deg=_float_param(params, "core_spline_max_angle", defaults.spline_max_angle_deg),
        source_merge_distance_mm=_float_param(
            params, "core_source_merge_distance", defaults.source_merge_distance_mm
        ),
        corner_retreat_max_mm=_float_param(params, "core_corner_retreat_max", defaults.corner_retreat_max_mm),
        corner_blend_segments=_int_param(params, "core_corner_blend_segments", defaults.corner_blend_segments),
        density=_int_param(params, "core_density", defaults.density),
        degree=_int_param(params, "core_degree", defaults.degree),
        max_fit_points_per_segment=_int_param(params, "core_max_fit_points", defaults.max_fit_points_per_segment),
        export=export,
    )


def _translate_source_gcode_job_xy(source_job, translation: tuple[float, float]) -> None:
    """Apply the slicer's part placement to the native-G-code SourceJob.

    The Prusa preview job and the native G-code bridge are two representations
    of the same paths.  They must remain in the same print-plane frame before
    the Core startup/Primeline commands are added.
    """

    dx, dy = (float(translation[0]), float(translation[1]))
    if abs(dx) <= 1e-12 and abs(dy) <= 1e-12:
        return
    for layer in getattr(source_job, "layers", []):
        for path_group in (
            getattr(layer, "resin_paths", []),
            getattr(layer, "fiber_paths", []),
            getattr(layer, "travel_paths", []),
        ):
            for path in path_group:
                points = getattr(path, "points", None)
                if points is None:
                    continue
                points[:, 0] += dx
                points[:, 1] += dy


def _prepend_prusa_startup_travel(
    job,
    *,
    start_xy: tuple[float, float],
    primeline_enabled: bool,
    primeline_xy: tuple[float, float],
    return_xy: tuple[float, float],
) -> None:
    """Add the user-visible origin-to-first-motion travel to the Prusa source job."""

    if not job.material_paths:
        return
    first_layer_index = min(group.layer_index for group in job.material_paths)
    first_layer_travel = next(
        (group for group in job.travel_paths if group.layer_index == first_layer_index),
        None,
    )
    first_material = next(
        (group for group in job.material_paths if group.layer_index == first_layer_index),
        None,
    )
    if first_material is None or not first_material.paths:
        return
    first_z = float(first_material.paths[0][0, 2])
    if primeline_enabled:
        target = np.array(
            [
                float(primeline_xy[0]),
                float(primeline_xy[1]),
                first_z,
            ],
            dtype=np.float64,
        )
    elif first_layer_travel is not None and first_layer_travel.paths:
        target = np.asarray(first_layer_travel.paths[0][0, :3], dtype=np.float64)
    else:
        target = np.asarray(first_material.paths[0][0, :3], dtype=np.float64)
    start = np.array([0.0, 0.0, target[2]], dtype=np.float64)
    return_target = (
        np.array([float(return_xy[0]), float(return_xy[1]), first_z], dtype=np.float64)
        if primeline_enabled
        else None
    )
    if (
        float(np.linalg.norm(target - start)) <= 1e-7
        and (return_target is None or float(np.linalg.norm(return_target - target)) <= 1e-7)
    ):
        return
    startup = np.vstack((start, target))
    injected_travels = [startup]
    if return_target is not None:
        injected_travels.append(np.vstack((target, return_target)))
    if first_layer_travel is None:
        first_layer_travel = TravelPaths(first_layer_index, [])
        job.travel_paths.insert(0, first_layer_travel)
    first_layer_travel.paths[0:0] = injected_travels
    job.meta["startup_travel_count"] = 1
    job.meta["preview_startup_travel_count"] = len(injected_travels)
    job.meta["startup_travel_source_frame"] = "normalized_prusa"
    first_key = str(first_layer_index)
    motion_order = job.meta.get("motion_order")
    if isinstance(motion_order, dict):
        records = motion_order.get(first_key, [])
        if isinstance(records, list):
            shifted = []
            for record in records:
                if isinstance(record, dict) and record.get("kind") in ("travel", "fiber_travel"):
                    shifted.append(
                        {
                            **record,
                            "index": int(record.get("index", 0)) + len(injected_travels),
                        }
                    )
                else:
                    shifted.append(record)
            motion_order[first_key] = [
                *(
                    {"kind": "travel", "index": index}
                    for index in range(len(injected_travels))
                ),
                *shifted,
            ]
    fiber_travel_indexes = job.meta.get("fiber_travel_path_indexes")
    if isinstance(fiber_travel_indexes, dict) and first_key in fiber_travel_indexes:
        raw_indexes = fiber_travel_indexes.get(first_key)
        if isinstance(raw_indexes, list):
            fiber_travel_indexes[first_key] = [
                int(idx) + len(injected_travels) if isinstance(idx, int) else idx
                for idx in raw_indexes
            ]


def _parse_prusa_slice_config(
    params: dict[str, list[str]],
    shared: dict[str, Any],
    build_axis: str,
) -> SliceConfig:
    """Build Prusa configuration without reading Legacy or PySLM fields."""

    saved = _load_prusa_params()
    saved_params = {
        key: [
            ""
            if value is None
            else str(value).lower()
            if isinstance(value, bool)
            else str(value)
        ]
        for key, value in saved.items()
    }
    saved_params.update(params)
    params = saved_params
    raft_enabled = _bool_param(params, "prusa_raft_enabled", False)
    raft_contact_auto = _bool_param(params, "prusa_raft_auto_contact", True)
    prusa_raft = (
        PrusaRaftConfig(
            layer_count=_int_param(
                params, "prusa_raft_layers", DEFAULT_PRUSA_RAFT_LAYER_COUNT
            ),
            expansion=_float_param(
                params, "prusa_raft_expansion", DEFAULT_PRUSA_RAFT_EXPANSION_MM
            ),
            first_layer_density=_float_param(
                params,
                "prusa_raft_first_layer_density",
                DEFAULT_PRUSA_RAFT_FIRST_LAYER_DENSITY_PERCENT,
            ),
            first_layer_expansion=_float_param(
                params,
                "prusa_raft_first_layer_expansion",
                DEFAULT_PRUSA_RAFT_FIRST_LAYER_EXPANSION_MM,
            ),
            contact_distance=_float_param(
                params,
                "prusa_raft_contact_distance",
                DEFAULT_PRUSA_RAFT_CONTACT_DISTANCE_MM,
            ),
            contact_auto=raft_contact_auto,
            contact_layer_height=_float_param(
                params, "prusa_raft_contact_layer_height", 0.75
            ),
            contact_density=_float_param(
                params, "prusa_raft_contact_density", 100.0
            ),
            contact_extrusion_width=_float_param(
                params, "prusa_raft_contact_extrusion_width", 1.5
            ),
        )
        if raft_enabled
        else PrusaRaftConfig()
    )
    support_enabled = _bool_param(params, "prusa_support_enabled", False)
    prusa_support = (
        PrusaSupportConfig(
            enabled=True,
            stage_before_part=_bool_param(params, "prusa_support_stage_before_part", True),
            style=params.get("prusa_support_style", [DEFAULT_PRUSA_SUPPORT_STYLE])[0],  # type: ignore[arg-type]
            buildplate_only=_bool_param(params, "prusa_support_buildplate_only", True),
            threshold_deg=_int_param(
                params, "prusa_support_threshold", DEFAULT_PRUSA_SUPPORT_THRESHOLD_DEG
            ),
            contact_distance_mm=_float_param(
                params,
                "prusa_support_contact_distance",
                DEFAULT_PRUSA_SUPPORT_CONTACT_DISTANCE_MM,
            ),
            synchronize_layers=_bool_param(params, "prusa_support_synchronize_layers", True),
            pattern=params.get("prusa_support_pattern", [DEFAULT_PRUSA_SUPPORT_PATTERN])[0],  # type: ignore[arg-type]
            spacing_mm=_float_param(
                params, "prusa_support_spacing", DEFAULT_PRUSA_SUPPORT_SPACING_MM
            ),
            with_sheath=_bool_param(params, "prusa_support_with_sheath", False),
            interface_layers=_int_param(
                params,
                "prusa_support_interface_layers",
                DEFAULT_PRUSA_SUPPORT_INTERFACE_LAYERS,
            ),
            interface_pattern=params.get(
                "prusa_support_interface_pattern",
                [DEFAULT_PRUSA_SUPPORT_INTERFACE_PATTERN],
            )[0],  # type: ignore[arg-type]
            interface_spacing_mm=_float_param(
                params,
                "prusa_support_interface_spacing",
                DEFAULT_PRUSA_SUPPORT_INTERFACE_SPACING_MM,
            ),
            xy_spacing_mm=_float_param(
                params, "prusa_support_xy_spacing", DEFAULT_PRUSA_SUPPORT_XY_SPACING_MM
            ),
            closing_radius_mm=_float_param(
                params,
                "prusa_support_closing_radius",
                DEFAULT_PRUSA_SUPPORT_CLOSING_RADIUS_MM,
            ),
            extrusion_width_mm=_float_param(params, "prusa_support_extrusion_width", 0.0),
            pause_safe_lift_mm=_float_param(
                params,
                "prusa_support_pause_safe_lift",
                DEFAULT_PRUSA_SUPPORT_PAUSE_SAFE_LIFT_MM,
            ),
            pause_park_offset_x_mm=_float_param(
                params,
                "prusa_support_pause_park_offset_x",
                DEFAULT_PRUSA_SUPPORT_PAUSE_PARK_OFFSET_X_MM,
            ),
            pause_park_offset_y_mm=_float_param(
                params,
                "prusa_support_pause_park_offset_y",
                DEFAULT_PRUSA_SUPPORT_PAUSE_PARK_OFFSET_Y_MM,
            ),
            curved_mode=params.get(
                "prusa_support_curved_mode", [DEFAULT_PRUSA_SUPPORT_CURVED_MODE]
            )[0],  # type: ignore[arg-type]
            curved_grid_step_mm=_float_param(
                params,
                "prusa_support_curved_grid_step",
                DEFAULT_PRUSA_SUPPORT_CURVED_GRID_STEP_MM,
            ),
            curved_smooth_sigma_mm=_float_param(
                params,
                "prusa_support_curved_smooth_sigma",
                DEFAULT_PRUSA_SUPPORT_CURVED_SMOOTH_SIGMA_MM,
            ),
            curved_max_slope_deg=_float_param(
                params,
                "prusa_support_curved_max_slope_deg",
                DEFAULT_PRUSA_SUPPORT_CURVED_MAX_SLOPE_DEG,
            ),
            curved_max_thickness_ratio=_float_param(
                params,
                "prusa_support_curved_max_thickness_ratio",
                DEFAULT_PRUSA_SUPPORT_CURVED_MAX_THICKNESS_RATIO,
            ),
            curved_xy_expansion_mm=_float_param(
                params,
                "prusa_support_curved_xy_expansion",
                DEFAULT_PRUSA_SUPPORT_CURVED_XY_EXPANSION_MM,
            ),
            curved_flat_base_layers=_int_param(
                params,
                "prusa_support_curved_flat_base_layers",
                DEFAULT_PRUSA_SUPPORT_CURVED_FLAT_BASE_LAYERS,
            ),
        )
        if support_enabled
        else PrusaSupportConfig()
    )
    prusa_geometry = PrusaGeometryConfig(
        perimeter_generator=params.get("prusa_perimeter_generator", ["arachne"])[0],  # type: ignore[arg-type]
        gap_fill_enabled=_bool_param(params, "prusa_gap_fill_enabled", True),
        infill_anchor=_optional_float_param(params, "prusa_infill_anchor"),
        infill_anchor_max=_optional_float_param(params, "prusa_infill_anchor_max"),
        external_perimeter_width=_optional_float_param(
            params, "prusa_external_perimeter_width"
        ),
        perimeter_width=_optional_float_param(params, "prusa_perimeter_width"),
        infill_width=_optional_float_param(params, "prusa_infill_width"),
        xy_size_compensation=_float_param(params, "prusa_xy_size_compensation", 0.0),
        elephant_foot_compensation=_float_param(
            params, "prusa_elephant_foot_compensation", 0.0
        ),
        avoid_crossing_max_detour=_float_param(
            params, "prusa_avoid_crossing_max_detour", 0.0
        ),
        seam_position=params.get("prusa_seam_position", ["nearest"])[0],  # type: ignore[arg-type]
        match_first_layer_fill=_bool_param(params, "prusa_match_first_layer_fill", False),
        min_infill_path_length_mm=_float_param(
            params,
            "prusa_min_infill_length",
            DEFAULT_PRUSA_MIN_INFILL_PATH_LENGTH_MM,
        ),
        infill_zigzag_one_stroke=_bool_param(
            params,
            "prusa_infill_zigzag_one_stroke",
            DEFAULT_PRUSA_INFILL_ZIGZAG_ONE_STROKE,
        ),
        min_travel=_bool_param(
            params,
            "prusa_min_travel",
            DEFAULT_PRUSA_MIN_TRAVEL,
        ),
    )
    # Older STL clients sent the same field names as the honeycomb form.
    # If STL-specific fields are present, use only that set for this request.
    brim_prefix = (
        "prusa_stl_brim"
        if any(key.startswith("prusa_stl_brim_") for key in params)
        else "prusa_brim"
    )
    return SliceConfig(
        **_base_slice_config_fields(shared, build_axis),
        slicing_kernel="prusa",
        curve_mode="flat",
        infill_pattern=params.get("prusa_infill_pattern", ["zigzag_horizontal"])[0],  # type: ignore[arg-type]
        infill_density=_float_param(
            params,
            "prusa_infill_density",
            DEFAULT_RESIN_INFILL_DENSITY_PERCENT,
        ),
        contour_infill_overlap=_float_param(
            params,
            "prusa_contour_infill_overlap",
            DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT,
        ),
        perimeter_count=_int_param(params, "prusa_perimeter_count", 2),
        print_perimeters=_bool_param(params, "prusa_print_perimeters", True),
        prusa_raft=prusa_raft,
        prusa_support=prusa_support,
        prusa_geometry=prusa_geometry,
        honeycomb_pathing=HoneycombPathingConfig(
            enabled=_bool_param(params, "honeycomb_centerline_enabled", False),
            # Saved UI states may still contain one of the removed topology
            # names.  The only supported mode is deliberately selected here
            # instead of allowing an old setting to make slicing fail.
            topology="macro_partition_zero_e",
        ),
        brim_enabled=_bool_param(params, f"{brim_prefix}_enabled", False),
        brim_width_mm=_float_param(params, f"{brim_prefix}_width", 5.0),
        brim_type=params.get(f"{brim_prefix}_type", ["outer_only"])[0],  # type: ignore[arg-type]
        brim_separation_mm=_float_param(params, f"{brim_prefix}_separation", 0.0),
        brim_one_stroke=_bool_param(params, f"{brim_prefix}_one_stroke", False),
        start_x_mm=_resolve_core_build_plate_and_part_center(
            params,
            default_start_x=0.0,
            default_start_y=0.0,
            default_center_on_plate=False,
        )[3],
        start_y_mm=_resolve_core_build_plate_and_part_center(
            params,
            default_start_x=0.0,
            default_start_y=0.0,
            default_center_on_plate=False,
        )[4],
    )


def _parse_legacy_slice_config(
    params: dict[str, list[str]],
    shared: dict[str, Any],
    build_axis: str,
) -> SliceConfig:
    """Build the existing project-native configuration from Legacy fields."""

    _, _, _, effective_start_x_mm, effective_start_y_mm = (
        _resolve_core_build_plate_and_part_center(
            params,
            default_start_x=0.0,
            default_start_y=0.0,
            default_center_on_plate=False,
        )
    )
    return SliceConfig(
        **_base_slice_config_fields(shared, build_axis),
        slicing_kernel="legacy",
        planning_line_width=_float_param(
            params,
            "planning_line_width",
            DEFAULT_RESIN_PLANNING_LINE_WIDTH_MM,
        ),
        curve_mode=params.get("curve_mode", ["flat"])[0],  # type: ignore[arg-type]
        curve_amplitude=_float_param(params, "curve_amplitude", 0.0),
        curve_period=_float_param(params, "curve_period", 50.0),
        infill_pattern=params.get("infill_pattern", ["zigzag_horizontal"])[0],  # type: ignore[arg-type]
        infill_density=_float_param(
            params,
            "infill_density",
            DEFAULT_RESIN_INFILL_DENSITY_PERCENT,
        ),
        infill_overlap=_float_param(
            params,
            "infill_overlap",
            DEFAULT_UI_RESIN_INFILL_OVERLAP_PERCENT,
        ),
        contour_infill_overlap=_float_param(
            params,
            "contour_infill_overlap",
            DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT,
        ),
        triangle_path_optimization=_bool_param(
            params,
            "triangle_path_optimization",
            True,
        ),
        zigzag_path_optimization=_bool_param(
            params,
            "zigzag_path_optimization",
            True,
        ),
        perimeter_count=_int_param(params, "perimeter_count", 2),
        print_perimeters=_bool_param(params, "print_perimeters", True),
        start_x_mm=effective_start_x_mm,
        start_y_mm=effective_start_y_mm,
    )


def _parse_pyslm_slice_config(
    params: dict[str, list[str]],
    shared: dict[str, Any],
    build_axis: str,
) -> SliceConfig:
    """Build PySLM configuration without accepting Legacy path-planner fields."""

    strategy_defaults = recommended_pyslm_strategy_defaults(
        shared["layer_height"],
        shared["line_width"],
    )
    pyslm_config = PySLMConfig(
        hatcher=params.get("pyslm_hatcher", ["basic"])[0],  # type: ignore[arg-type]
        hatch_angle=_optional_float_param(params, "pyslm_hatch_angle"),
        layer_angle_increment=_float_param(params, "pyslm_layer_angle_increment", 0.0),
        hatch_distance=_optional_float_param(params, "pyslm_hatch_distance"),
        contour_offset=_optional_float_param(params, "pyslm_contour_offset"),
        spot_compensation=_optional_float_param(params, "pyslm_spot_compensation"),
        volume_offset_hatch=_optional_float_param(params, "pyslm_volume_offset_hatch"),
        num_outer_contours=_optional_int_param(params, "pyslm_num_outer_contours"),
        num_inner_contours=_optional_int_param(params, "pyslm_num_inner_contours"),
        scan_contour_first=_bool_param(params, "pyslm_scan_contour_first", True),
        hatch_sort=params.get("pyslm_hatch_sort", ["none"])[0],  # type: ignore[arg-type]
        stripe_width=_float_param(params, "pyslm_stripe_width", strategy_defaults.width),
        stripe_overlap=_float_param(params, "pyslm_stripe_overlap", strategy_defaults.overlap),
        stripe_offset=_float_param(params, "pyslm_stripe_offset", strategy_defaults.offset),
        island_width=_float_param(params, "pyslm_island_width", strategy_defaults.width),
        island_overlap=_float_param(params, "pyslm_island_overlap", strategy_defaults.overlap),
        island_offset=_float_param(params, "pyslm_island_offset", strategy_defaults.offset),
        fix_polygons=_bool_param(params, "pyslm_fix_polygons", True),
        simplification_factor=_optional_float_param(params, "pyslm_simplification_factor"),
        simplification_preserve_topology=_bool_param(
            params,
            "pyslm_simplification_preserve_topology",
            True,
        ),
        simplification_mode=params.get("pyslm_simplification_mode", ["absolute"])[0],  # type: ignore[arg-type]
    )
    return SliceConfig(
        **_base_slice_config_fields(shared, build_axis),
        slicing_kernel="pyslm",
        curve_mode="flat",
        infill_pattern=params.get("pyslm_infill_pattern", ["zigzag_horizontal"])[0],  # type: ignore[arg-type]
        infill_density=_float_param(
            params,
            "pyslm_infill_density",
            DEFAULT_RESIN_INFILL_DENSITY_PERCENT,
        ),
        infill_overlap=_float_param(
            params,
            "pyslm_infill_overlap",
            DEFAULT_UI_RESIN_INFILL_OVERLAP_PERCENT,
        ),
        contour_infill_overlap=_float_param(
            params,
            "pyslm_contour_infill_overlap",
            DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT,
        ),
        perimeter_count=_int_param(params, "pyslm_perimeter_count", 2),
        print_perimeters=_bool_param(params, "pyslm_print_perimeters", True),
        pyslm=pyslm_config,
    )


def _resolved_slice_config(config: SliceConfig) -> dict[str, object]:
    """Small auditable record of exactly the settings passed to one backend."""

    resolved: dict[str, object] = {
        "kernel": config.slicing_kernel,
        "layer_height": config.layer_height,
        "first_layer_height": config.first_layer_height,
        "line_width": config.line_width,
        "build_axis": config.build_axis,
        "z_min": config.z_min,
        "z_max": config.z_max,
        "start_x_mm": config.start_x_mm,
        "start_y_mm": config.start_y_mm,
        "tolerance": config.tolerance,
        "perimeter_count": config.perimeter_count,
        "print_perimeters": config.print_perimeters,
        "infill_pattern": config.infill_pattern,
        "infill_density": config.infill_density,
        "contour_infill_overlap": config.contour_infill_overlap,
    }
    if config.slicing_kernel == "prusa":
        resolved.update(
            path_backend="prusa_fff",
            prusa_perimeter_infill_overlap=config.contour_infill_overlap,
            prusa_raft=config.prusa_raft.to_metadata(),
            prusa_support=config.prusa_support.to_metadata(),
            prusa_brim={
                "enabled": config.brim_enabled,
                "width": config.brim_width_mm,
                "type": config.brim_type,
                "separation": config.brim_separation_mm,
                "one_stroke": config.brim_one_stroke,
            },
            prusa_geometry=config.prusa_geometry.to_metadata(),
        )
    elif config.slicing_kernel == "legacy":
        resolved.update(
            path_backend="legacy",
            planning_line_width=config.planning_line_width,
            infill_overlap=config.infill_overlap,
            triangle_path_optimization=config.triangle_path_optimization,
            zigzag_path_optimization=config.zigzag_path_optimization,
            curve_mode=config.curve_mode,
        )
    else:
        resolved.update(
            path_backend="pyslm",
            infill_overlap=config.infill_overlap,
            pyslm_hatcher=config.pyslm.hatcher,
            pyslm_hatch_sort=config.pyslm.hatch_sort,
        )
    return resolved


def _raft_layers_from_params(params: dict[str, list[str]]) -> list[RaftLayerConfig]:
    if not _bool_param(params, "print_raft", True):
        return []
    layer_count = DEFAULT_RAFT_LAYER_COUNT
    default_offsets = ",".join(f"{offset:g}" for offset in DEFAULT_RAFT_OUTWARD_OFFSETS_MM)
    offsets = _float_list_param(params, "raft_offsets", default_offsets, layer_count)
    return [
        RaftLayerConfig(
            outward_offset=offsets[index],
            layer_height=DEFAULT_RESIN_LAYER_HEIGHT_MM,
            infill_density=DEFAULT_RESIN_INFILL_DENSITY_PERCENT,
        )
        for index in range(layer_count)
    ]


def _float_list_param(
    params: dict[str, list[str]],
    name: str,
    default: float | str,
    layer_count: int,
) -> list[float]:
    raw = params.get(name, [str(default)])[0].strip()
    fallback = float(default) if isinstance(default, (float, int)) else 0.0
    values = [float(part.strip()) for part in raw.split(",") if part.strip()] if raw else [fallback]
    if len(values) == 1:
        return values * layer_count
    if len(values) != layer_count:
        raise ValueError(f"{name} must contain either 1 value or {layer_count} comma-separated values")
    return values


def _string_list_param(
    params: dict[str, list[str]],
    name: str,
    default: str,
    layer_count: int,
) -> list[str]:
    raw = params.get(name, [default])[0].strip()
    values = [part.strip() for part in raw.split(",") if part.strip()] if raw else []
    aliases = {
        "concentric": "concentric",
        "zigzag": "zigzag",
        "同心轮廓": "concentric",
        "同心轮廓填充": "concentric",
        "之字形": "zigzag",
        "之字形填充": "zigzag",
    }
    values = [aliases.get(value, value) for value in values]
    if len(values) == 1:
        values *= layer_count
    if len(values) != layer_count:
        raise ValueError(f"{name} must contain either 1 value or {layer_count} comma-separated values")
    unsupported = [value for value in values if value not in ("concentric", "zigzag")]
    if unsupported:
        raise ValueError(f"{name} contains unsupported pattern: {unsupported[0]}")
    return values


def _safe_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).name)
    return cleaned or "input.stl"


def _parse_multipart_form(
    content_type: str, body: bytes
) -> tuple[dict[str, list[str]], dict[str, tuple[str | None, bytes]]]:
    message_bytes = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        + body
    )
    message = BytesParser(policy=policy.default).parsebytes(message_bytes)
    params: dict[str, list[str]] = {}
    files: dict[str, tuple[str | None, bytes]] = {}

    for part in message.iter_parts():
        disposition = part.get("Content-Disposition", "")
        if "form-data" not in disposition:
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_param("filename", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if filename:
            if payload:
                files[name] = (filename, payload)
        else:
            params.setdefault(name, []).append(payload.decode("utf-8"))

    return params, files


def resolve_build_axis(mesh, requested_axis: str) -> str:
    if requested_axis in ("x", "y", "z"):
        return requested_axis
    if requested_axis != "auto":
        raise ValueError("build_axis must be auto, x, y, or z")

    points = mesh.triangles.reshape(-1, 3)
    size = points.max(axis=0) - points.min(axis=0)
    axis_index = int(np.argmin(size))
    return ("x", "y", "z")[axis_index]


def load_fiber_template_json(json_path: Path) -> list[list[list[float]]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    coordinate_system: str | None = None
    layer_placement: str | None = None
    if isinstance(data, dict):
        raw_coordinate_system = data.get("coordinate_system")
        if raw_coordinate_system is not None:
            if not isinstance(raw_coordinate_system, str):
                raise ValueError("fiber JSON coordinate_system must be a string")
            coordinate_system = raw_coordinate_system
        raw_layer_placement = data.get("layer_placement")
        if raw_layer_placement is not None:
            if raw_layer_placement not in ("interlayers", "top_layer_only"):
                raise ValueError(
                    "fiber JSON layer_placement must be 'interlayers' or 'top_layer_only'"
                )
            layer_placement = raw_layer_placement
        # Canonical fiber paths use one record per trajectory under ``paths``.
        if "paths" in data:
            data = data["paths"]
        # Optimized results contain metadata and merged final paths.  They are
        # kept compatible as geometry-only input.
        elif "final_paths" in data:
            data = data["final_paths"]
        else:
            # Keep accepting the original compact path-family format, where
            # every top-level key is a family and its value is a path list.
            merged_paths: list[object] = []
            for family_name, family_paths in data.items():
                if not isinstance(family_paths, list):
                    raise ValueError(
                        f"fiber JSON path family {family_name!r} must be a list"
                    )
                merged_paths.extend(family_paths)
            data = merged_paths
    if not isinstance(data, list):
        raise ValueError("fiber JSON paths/final_paths must be a list")

    paths: list[list[list[float]]] = []
    for path_index, raw_path in enumerate(data):
        if isinstance(raw_path, dict):
            raw_path = raw_path.get("points")
            if raw_path is None:
                raise ValueError(
                    f"fiber JSON path {path_index} must contain a points list"
                )
        if not isinstance(raw_path, list):
            raise ValueError(f"fiber JSON path {path_index} must be a list")
        path: list[list[float]] = []
        for point_index, raw_point in enumerate(raw_path):
            if isinstance(raw_point, dict):
                if "x" not in raw_point or "y" not in raw_point:
                    raise ValueError(f"fiber JSON path {path_index} point {point_index} must contain x and y")
                x = float(raw_point["x"])
                y = float(raw_point["y"])
            elif isinstance(raw_point, list | tuple) and len(raw_point) >= 2:
                x = float(raw_point[0])
                y = float(raw_point[1])
            else:
                raise ValueError(f"fiber JSON path {path_index} point {point_index} has unsupported format")
            path.append([x, y, 0.0])
        if len(path) >= 2:
            paths.append(path)

    if not paths:
        raise ValueError("fiber JSON contains no valid paths")
    return FiberTemplatePaths(
        paths,
        coordinate_system=coordinate_system,
        layer_placement=layer_placement,
    )


def align_fiber_template_paths_to_resin(
    job,
    template_paths: list[list[list[float]]],
    *,
    part_center_xy: tuple[float, float] | None = None,
) -> list[list[list[float]]]:
    """Map declared fiber XY coordinates into the unnormalized resin frame.

    ``project_default`` and ``slicer_xy`` preserve the oriented STL coordinates.
    Only an explicitly centered ``part_center_xy`` template needs translation
    into that frame.  UI placement subsequently translates both materials once.
    """

    coordinate_system = getattr(template_paths, "coordinate_system", None)
    if coordinate_system in (None, "project_default", "slicer_xy"):
        return template_paths
    if coordinate_system != "part_center_xy":
        raise ValueError(
            "fiber JSON coordinate_system must be project_default, slicer_xy, or part_center_xy"
        )
    if part_center_xy is None or not np.isfinite(part_center_xy).all():
        raise ValueError("part_center_xy fiber JSON requires the oriented STL center")
    translation_x, translation_y = map(float, part_center_xy)
    aligned_paths = [
        [[float(x) + translation_x, float(y) + translation_y, float(z)] for x, y, z in path]
        for path in template_paths
    ]
    job.meta["fiber_coordinate_alignment"] = {
        "source_coordinate_system": coordinate_system,
        "reference": "oriented_stl_xy_bounds_center",
        "translation_x_mm": translation_x,
        "translation_y_mm": translation_y,
    }
    return FiberTemplatePaths(
        aligned_paths,
        coordinate_system="slicer_xy",
        layer_placement=getattr(template_paths, "layer_placement", None),
    )


def expand_fiber_template_for_resin_layers(
    job,
    template_paths: list[list[list[float]]],
    *,
    skip_initial_interfaces: int = DEFAULT_INITIAL_RESIN_ONLY_LAYERS,
    min_travel: bool | None = None,
    anchor_source_job=None,
) -> dict[int, list[list[list[float]]]]:
    resin_groups = [group for group in job.material_paths if group.material == "R"]
    resin_groups.sort(key=lambda group: group.layer_index)
    paths_by_layer: dict[int, list[list[list[float]]]] = {}

    slicing_metadata = job.meta.get("slicing")
    raft_layer_count = 0
    if isinstance(slicing_metadata, dict):
        prusa_raft = slicing_metadata.get("prusa_raft")
        if isinstance(prusa_raft, dict):
            raw_count = prusa_raft.get("layer_count", 0)
            if isinstance(raw_count, int) and raw_count > 0:
                raft_layer_count = raw_count
    soluble_support_layer_indices: set[int] = set()
    raw_stages = job.meta.get("material_stages")
    if isinstance(raw_stages, list):
        for stage in raw_stages:
            if not isinstance(stage, dict) or stage.get("role") != "support_pva":
                continue
            lrange = stage.get("layer_range")
            if isinstance(lrange, (list, tuple)) and len(lrange) == 2:
                soluble_support_layer_indices.update(range(int(lrange[0]), int(lrange[1]) + 1))
    part_resin_groups = [
        group
        for group in resin_groups[raft_layer_count:]
        if int(group.layer_index) not in soluble_support_layer_indices
    ]
    fiber_reference_z_by_layer = {
        int(group.layer_index): _group_layer_z(group)
        for group in part_resin_groups
    }

    # The shared schedule is resin-only on physical layer 1 by default, so
    # the first fiber follows physical resin layer 2.  A zero skip includes
    # that first interface.  The final resin layer remains a cap, and a Brim
    # never changes the schedule.
    first_part_has_brim = False
    if part_resin_groups:
        roles_by_layer = job.meta.get("path_roles", {}).get("R", {})
        if isinstance(roles_by_layer, dict):
            roles = roles_by_layer.get(str(part_resin_groups[0].layer_index), [])
            first_part_has_brim = isinstance(roles, list) and "brim" in roles
    if skip_initial_interfaces < 0:
        raise ValueError("skip_initial_interfaces must be non-negative")
    skipped_fiber_layers = int(skip_initial_interfaces)
    interlayer_schedule = plan_flat_resin_interlayers(
        (group.layer_index for group in part_resin_groups),
        skip_initial_interfaces=skipped_fiber_layers,
    )

    # Resin owns the layer grid. Fiber is a local lift above its matching
    # resin layer, never extra thickness accumulated into later layer Z.
    fiber_layer_height = DEFAULT_FIBER_LAYER_HEIGHT_MM
    if isinstance(slicing_metadata, dict) and part_resin_groups:
        slicing_metadata["fiber_layer_height_applied_mm"] = fiber_layer_height
        slicing_metadata["fiber_initial_resin_only_layer_count"] = skipped_fiber_layers
        slicing_metadata["fiber_first_part_layer_has_brim"] = first_part_has_brim
        slicing_metadata["fiber_layer_interface_policy"] = interlayer_schedule.source

    # Routing uses the resin STL section; fiber connectors retain the local
    # lift above that section.
    job.meta["fiber_interpath_reference_z_mm"] = {
        str(layer_index): float(z)
        for layer_index, z in fiber_reference_z_by_layer.items()
    }

    layer_placement = getattr(template_paths, "layer_placement", None)
    if layer_placement == "top_layer_only":
        selected_interfaces = {part_resin_groups[-1].layer_index} if part_resin_groups else set()
        if isinstance(slicing_metadata, dict) and part_resin_groups:
            slicing_metadata["fiber_layer_interface_policy"] = "top_layer_only_v1"
    else:
        # Fiber is printed between resin layers; the final resin layer is a cap.
        selected_interfaces = set(interlayer_schedule.after_resin_layer_indices)
    for group in part_resin_groups:
        if group.layer_index not in selected_interfaces:
            continue
        z = _group_layer_z(group) + fiber_layer_height
        layer_paths = []
        for template_path in template_paths:
            layer_paths.append(_fiber_template_path_at_z(template_path, z))
        if min_travel is True:
            resin_end_xy = None
            layer_y_bounds = None
            # Anchor fiber sorting to the actual Core SourceJob resin end when
            # present so planar G-code export and preview share the exact pose;
            # always resolve the final deposit using motion_order.
            anchor_paths: list[np.ndarray] = []
            anchor_motions = None
            if anchor_source_job is not None:
                src_layer = next(
                    (lyr for lyr in anchor_source_job.layers if lyr.index == group.layer_index),
                    None,
                )
                if src_layer is not None and src_layer.resin_paths:
                    anchor_paths = [
                        np.asarray(mp.points, dtype=np.float64)
                        for mp in src_layer.resin_paths
                    ]
                    mo_root = anchor_source_job.meta.get("motion_order")
                    if isinstance(mo_root, dict):
                        anchor_motions = mo_root.get(str(group.layer_index))
            if not anchor_paths and group.paths:
                anchor_paths = [np.asarray(p, dtype=np.float64) for p in group.paths]
                mo_root = job.meta.get("motion_order")
                if isinstance(mo_root, dict):
                    anchor_motions = mo_root.get(str(group.layer_index))
            if anchor_paths:
                last_dep_idx = len(anchor_paths) - 1
                if isinstance(anchor_motions, list):
                    for m in reversed(anchor_motions):
                        if (
                            isinstance(m, dict)
                            and m.get("kind") == "deposit"
                            and isinstance(m.get("index"), int)
                            and 0 <= m["index"] < len(anchor_paths)
                        ):
                            last_dep_idx = m["index"]
                            break
                last_resin = anchor_paths[last_dep_idx]
                if last_resin.ndim == 2 and last_resin.shape[0] > 0:
                    resin_end_xy = (float(last_resin[-1, 0]), float(last_resin[-1, 1]))
                y_parts = [
                    arr[:, 1]
                    for arr in anchor_paths
                    if arr.ndim == 2 and arr.shape[0] > 0
                ]
                if y_parts:
                    layer_y_bounds = (
                        float(min(arr.min() for arr in y_parts)),
                        float(max(arr.max() for arr in y_parts)),
                    )
            fiber_start_xy = (
                predict_resin_layer_end_wipe_xy(resin_end_xy, layer_y_bounds)
                if resin_end_xy is not None
                else None
            )
            layer_paths = [
                path.tolist()
                for path in order_fiber_paths_min_travel(
                    layer_paths,
                    start_xy=fiber_start_xy,
                )
            ]
        elif min_travel is None:
            layer_paths = [
                path.tolist()
                for path in optimize_open_path_travel(
                    [np.asarray(path, dtype=np.float64) for path in layer_paths]
                )
            ]
        paths_by_layer[group.layer_index] = layer_paths
    return paths_by_layer


def _fiber_template_path_at_z(
    template_path: list[list[float]],
    z: float,
) -> list[list[float]]:
    return [[float(x), float(y), z] for x, y, _ in template_path]


def _shift_fiber_preview_paths(
    paths_by_layer: dict[int, list[list[list[float]]]],
    layer_offset: int,
    z_shift: float,
) -> dict[int, list[list[list[float]]]]:
    shifted: dict[int, list[list[list[float]]]] = {}
    for layer_index, paths in paths_by_layer.items():
        shifted[layer_index + layer_offset] = [
            [[float(x), float(y), float(z) + z_shift] for x, y, z in path]
            for path in paths
        ]
    return shifted


def _group_layer_z(group) -> float:
    for path in group.paths:
        if len(path) > 0:
            return float(path[0][2])
    return float(group.layer_index)


def merge_fiber_paths_into_job(
    job,
    fiber_paths_by_layer: dict[int, list[list[list[float]]]],
    fiber_travel_paths_by_layer: dict[int, list[np.ndarray]] | None = None,
) -> None:
    """Attach fiber deposition and only its explicit interpath travels.

    Native resin paths and their Prusa travel order are copied verbatim.  The
    appended records describe the UI-planned fiber sequence exclusively, so
    the pre-Core source NPZ and the native-G-code Core adapter share identical
    fiber travel geometry without changing any resin motion.
    """

    fiber_travel_paths_by_layer = fiber_travel_paths_by_layer or {}
    existing = {(group.layer_index, group.material) for group in job.material_paths}
    for layer_index in sorted(fiber_paths_by_layer):
        if (layer_index, "F") in existing:
            continue
        paths = [np.asarray(path, dtype=np.float64) for path in fiber_paths_by_layer[layer_index]]
        connector_paths = [
            np.asarray(path, dtype=np.float64)
            for path in fiber_travel_paths_by_layer.get(layer_index, [])
        ]
        if len(connector_paths) != max(0, len(paths) - 1):
            raise ValueError(
                f"fiber layer {layer_index} needs {max(0, len(paths) - 1)} interpath travels, "
                f"received {len(connector_paths)}"
            )
        if paths:
            job.material_paths.append(MaterialPaths(layer_index, "F", paths))
            travel_group = next(
                (group for group in job.travel_paths if group.layer_index == layer_index),
                None,
            )
            if travel_group is None:
                travel_group = TravelPaths(layer_index, [])
                job.travel_paths.append(travel_group)
            first_travel_index = len(travel_group.paths)
            travel_group.paths.extend(connector_paths)
            motion_root = job.meta.get("motion_order")
            if isinstance(motion_root, dict):
                records = motion_root.setdefault(str(layer_index), [])
                if isinstance(records, list):
                    for fiber_index in range(len(paths)):
                        if fiber_index:
                            records.append(
                                {
                                    "kind": "fiber_travel",
                                    "index": first_travel_index + fiber_index - 1,
                                }
                            )
                        records.append({"kind": "fiber_deposit", "index": fiber_index})
    job.material_paths.sort(key=lambda group: (group.layer_index, 0 if group.material == "R" else 1))
    job.travel_paths.sort(key=lambda group: group.layer_index)


def _fiber_preview_paths_from_job(job) -> dict[int, list[list[list[float]]]]:
    paths_by_layer: dict[int, list[list[list[float]]]] = {}
    for group in job.material_paths:
        if group.material != "F":
            continue
        paths_by_layer.setdefault(group.layer_index, []).extend(
            [
                [[float(point[0]), float(point[1]), float(point[2])] for point in path]
                for path in group.paths
            ]
        )
    return paths_by_layer


def _preview_payload(
    mesh,
    config: SliceConfig,
    job,
    fiber_paths_by_layer: dict[int, list[list[list[float]]]] | None = None,
    *,
    hide_startup_source_travel: bool = False,
    hide_initial_prusa_travel: bool = False,
) -> dict[str, object]:
    layers_by_index: dict[int, dict[str, object]] = {}
    bounds = {
        "min_x": None,
        "max_x": None,
        "min_y": None,
        "max_y": None,
        "min_z": None,
        "max_z": None,
    }
    fiber_paths_by_layer = fiber_paths_by_layer or {}
    has_curved_deposition = False
    has_tool_orientation = False
    resin_roles_by_layer = (
        job.meta.get("path_roles", {}).get("R", {})
        if isinstance(job.meta.get("path_roles", {}), dict)
        else {}
    )
    motion_order_by_layer = (
        job.meta.get("motion_order", {})
        if isinstance(job.meta.get("motion_order", {}), dict)
        else {}
    )
    groups_by_layer: dict[int, dict[str, list]] = {}
    for group in job.material_paths:
        groups_by_layer.setdefault(group.layer_index, {}).setdefault(group.material, []).append(group)
    travel_groups_by_layer: dict[int, list] = {}
    for group in job.travel_paths:
        travel_groups_by_layer.setdefault(group.layer_index, []).append(group)

    layer_indices = {
        group.layer_index for group in job.material_paths
    } | set(fiber_paths_by_layer) | set(travel_groups_by_layer)
    first_material_layer = min(layer_indices) if layer_indices else None
    startup_travel_count = 0
    try:
        startup_travel_count = max(0, int(job.meta.get("startup_travel_count", 0)))
    except (TypeError, ValueError):
        startup_travel_count = 0
    try:
        preview_startup_travel_count = max(
            startup_travel_count,
            int(job.meta.get("preview_startup_travel_count", startup_travel_count)),
        )
    except (TypeError, ValueError):
        preview_startup_travel_count = startup_travel_count

    for layer_index in sorted(layer_indices):
        resin_paths: list[dict[str, object]] = []
        preview_resin_indices: dict[int, list[int]] = {}
        group_resin_index = 0
        for group in groups_by_layer.get(layer_index, {}).get("R", []):
            layer_roles = resin_roles_by_layer.get(str(layer_index), [])
            for path_index, path in enumerate(group.paths):
                raw_points = [_serialize_preview_point(point) for point in path]
                has_curved_deposition = has_curved_deposition or _preview_path_varies_in_z(raw_points)
                has_tool_orientation = has_tool_orientation or _preview_path_has_orientation(raw_points)
                raw_extrusion = (
                    group.extrusion[path_index]
                    if group.extrusion is not None and path_index < len(group.extrusion)
                    else None
                )
                source_resin_index = group_resin_index
                role = (
                    layer_roles[source_resin_index]
                    if isinstance(layer_roles, list) and source_resin_index < len(layer_roles)
                    else None
                )
                group_resin_index += 1
                if role == "support":
                    preview_role = "soluble_support"
                elif role == "support_interface":
                    preview_role = "soluble_support_interface"
                elif role in ("outer_contour", "inner_contour", "infill", "raft", "brim"):
                    preview_role = role
                else:
                    preview_role = "outer_contour" if path.shape[0] > 2 else "infill"
                # Rendering must never uniformly decimate a long polyline:
                # that joins unrelated honeycomb nodes with false chords.
                # Honeycomb macro partitions must remain one logical preview
                # path so the slider and playback show the actual full
                # execution flow.  Other very long paths keep their bounded
                # transport chunks to protect general preview responsiveness.
                preview_chunk_size = 16_000 if role == "honeycomb_wall" else 2_000
                chunk_indices: list[int] = []
                for points, extrusion in _preview_path_chunks(
                    raw_points,
                    raw_extrusion,
                    max_points=preview_chunk_size,
                ):
                    entry: dict[str, object] = {"role": preview_role, "points": points}
                    if extrusion is not None:
                        entry["extrusion"] = extrusion
                    chunk_indices.append(len(resin_paths))
                    resin_paths.append(entry)
                    for point in points:
                        _expand_bounds(bounds, point[0], point[1], point[2])
                preview_resin_indices[source_resin_index] = chunk_indices

        # The preview is a source-NPZ geometry inspector.  Never decimate a
        # deposited or travel route: a skipped point can turn a hole-avoiding
        # path into a false chord on the Canvas.
        serialized_fiber_paths = [
            [list(point) for point in path]
            for path in fiber_paths_by_layer.get(layer_index, [])
        ]
        if not serialized_fiber_paths:
            for group in groups_by_layer.get(layer_index, {}).get("F", []):
                serialized_fiber_paths.extend(
                    [_serialize_preview_point(point) for point in path]
                    for path in group.paths
                )
        for fiber_path in serialized_fiber_paths:
            has_curved_deposition = has_curved_deposition or _preview_path_varies_in_z(fiber_path)
            has_tool_orientation = has_tool_orientation or _preview_path_has_orientation(fiber_path)
            for point in fiber_path:
                _expand_bounds(bounds, point[0], point[1], point[2])

        serialized_travel_paths: list[list[list[float]]] = []
        for group in travel_groups_by_layer.get(layer_index, []):
            serialized_travel_paths.extend(
                [_serialize_preview_point(point) for point in path]
                for path in group.paths
            )
        hidden_travel_indices: set[int] = set()
        if layer_index == first_material_layer and preview_startup_travel_count > 0:
            if hide_startup_source_travel:
                hidden_travel_indices.update(range(preview_startup_travel_count))
            if hide_initial_prusa_travel:
                hidden_travel_indices.add(preview_startup_travel_count)
        for travel_index, travel_path in enumerate(serialized_travel_paths):
            if travel_index in hidden_travel_indices:
                continue
            for point in travel_path:
                _expand_bounds(bounds, point[0], point[1], point[2])

        motion_paths: list[dict[str, object]] = []
        motion_order = motion_order_by_layer.get(str(layer_index), [])
        if isinstance(motion_order, list):
            for motion in motion_order:
                if not isinstance(motion, dict):
                    continue
                kind = motion.get("kind")
                index = motion.get("index")
                if not isinstance(index, int):
                    continue
                if kind == "deposit" and index in preview_resin_indices:
                    for preview_index in preview_resin_indices[index]:
                        source = resin_paths[preview_index]
                        motion_paths.append(
                            {
                                "kind": "deposit",
                                "role": source["role"],
                                "points": source["points"],
                                "extrusion": source.get("extrusion"),
                            }
                        )
                elif kind == "fiber_deposit" and 0 <= index < len(serialized_fiber_paths):
                    motion_paths.append(
                        {
                            "kind": "deposit",
                            "role": "fiber",
                            "points": serialized_fiber_paths[index],
                        }
                    )
                elif kind == "travel" and 0 <= index < len(serialized_travel_paths):
                    if index in hidden_travel_indices:
                        continue
                    motion_paths.append(
                        {"kind": "travel", "points": serialized_travel_paths[index]}
                    )
                elif kind == "fiber_travel" and 0 <= index < len(serialized_travel_paths):
                    motion_paths.append(
                        {
                            "kind": "travel",
                            "role": "travel",
                            "points": serialized_travel_paths[index],
                        }
                    )
        if not motion_paths:
            motion_paths.extend(
                {
                    "kind": "deposit",
                    "role": path["role"],
                    "points": path["points"],
                    "extrusion": path.get("extrusion"),
                }
                for path in resin_paths
            )
            for travel_index, path in enumerate(serialized_travel_paths):
                if travel_index in hidden_travel_indices:
                    continue
                motion_paths.append({"kind": "travel", "points": path})

        layers_by_index[layer_index] = {
            "index": layer_index,
            "resin_paths": resin_paths,
            "fiber_paths": serialized_fiber_paths,
            "travel_paths": [
                path
                for travel_index, path in enumerate(serialized_travel_paths)
                if travel_index not in hidden_travel_indices
            ],
            "motion_paths": motion_paths,
        }

    planning_line_width = (
        config.line_width
        if config.slicing_kernel != "legacy" or config.planning_line_width is None
        else config.planning_line_width
    )
    if bounds["min_x"] is not None:
        bounds["min_x"] = min(float(bounds["min_x"]), 0.0)
        bounds["max_x"] = max(float(bounds["max_x"]), 0.0)
        bounds["min_y"] = min(float(bounds["min_y"]), 0.0)
        bounds["max_y"] = max(float(bounds["max_y"]), 0.0)
    part_origin = [float(config.start_x_mm), float(config.start_y_mm)]
    if bounds["min_x"] is not None:
        _expand_bounds(bounds, part_origin[0], part_origin[1], float(bounds["min_z"] or 0.0))
    layers_list = list(layers_by_index.values())
    print_time = _estimate_print_time_from_preview_layers(
        layers_list,
        basis="pre_core_path_speed_estimate",
    )
    return {
        "bounds": bounds,
        "origin": [0.0, 0.0],
        "part_origin": part_origin,
        # A flat job may span many layers in Z.  The view changes only when a
        # depositing path itself varies in Z, which is the signature of a
        # mapped surface rather than ordinary planar slicing.
        "geometry_mode": "surface_3d" if has_curved_deposition else "planar_2d",
        "tool_orientation": {
            "available": has_tool_orientation,
            "fallback": "calibrated_flat_downward",
        },
        "line_widths": {
            "resin": float(planning_line_width),
            "resin_nominal": float(config.line_width),
            "fiber": DEFAULT_FIBER_LINE_WIDTH_MM,
        },
        "preview_source": "pre_core_source_npz",
        "print_time": print_time,
        "layers": layers_list,
    }


def _source_npz_to_external_source_job(source) -> ExternalSourceJob:
    """Convert a validated surface-mapper ``SourceNPZ`` into an ``ExternalSourceJob``."""

    material_paths: list[MaterialPaths] = []
    travel_paths: list[TravelPaths] = []
    key_pattern = re.compile(r"^layer_(\d{4,})_([RFT])$")
    for key in source.path_keys:
        match = key_pattern.match(key)
        if match is None:
            continue
        layer_index = int(match.group(1))
        material = match.group(2)
        raw_paths = np.asarray(source.arrays[key])
        paths = [
            np.asarray(path[np.isfinite(path[:, 0])], dtype=np.float64).copy()
            for path in raw_paths
            if np.isfinite(path[:, 0]).any()
        ]
        if material == "T":
            if paths:
                travel_paths.append(TravelPaths(layer_index, paths))
            continue
        extrusion_key = f"{key}_E"
        extrusion = None
        if extrusion_key in source.arrays:
            raw_extrusion = np.asarray(source.arrays[extrusion_key])
            extrusion = [
                np.asarray(values[np.isfinite(path[:, 0])], dtype=np.float64).copy()
                for path, values in zip(raw_paths, raw_extrusion)
                if np.isfinite(path[:, 0]).any()
            ]
        if paths:
            material_paths.append(MaterialPaths(layer_index, material, paths, extrusion))
    return ExternalSourceJob(
        material_paths=material_paths,
        travel_paths=travel_paths,
        meta=dict(source.meta),
    )


def _prepend_surface_startup_travel_if_needed(
    job: ExternalSourceJob,
    *,
    primeline_enabled: bool,
) -> None:
    """Ensure a travel-bearing mapped job starts from (0, 0) when Primeline is disabled."""

    if primeline_enabled or not job.material_paths or not job.travel_paths:
        return
    try:
        existing_startup = int(job.meta.get("startup_travel_count", 0) or 0)
    except (TypeError, ValueError):
        existing_startup = 0
    if existing_startup > 0:
        return

    first_layer_index = min(group.layer_index for group in job.material_paths)
    first_layer_travel = next(
        (group for group in job.travel_paths if group.layer_index == first_layer_index),
        None,
    )
    if first_layer_travel is None or not first_layer_travel.paths:
        return
    target = np.asarray(first_layer_travel.paths[0][0], dtype=np.float64)
    if target.shape[0] == 6:
        start = np.array([0.0, 0.0, target[2], 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        start = np.array([0.0, 0.0, target[2]], dtype=np.float64)
    if float(np.linalg.norm(target[:3] - start[:3])) <= 1e-7:
        return

    first_layer_travel.paths.insert(0, np.vstack((start, target)))
    job.meta["startup_travel_count"] = 1
    job.meta["preview_startup_travel_count"] = 1
    job.meta["startup_travel_source_frame"] = "normalized_prusa"
    motion_order = job.meta.get("motion_order")
    if isinstance(motion_order, dict):
        records = motion_order.get(str(first_layer_index), [])
        if isinstance(records, list):
            shifted = []
            for record in records:
                if isinstance(record, dict) and record.get("kind") == "travel":
                    shifted.append(
                        {
                            **record,
                            "index": int(record.get("index", 0)) + 1,
                        }
                    )
                else:
                    shifted.append(record)
            motion_order[str(first_layer_index)] = shifted


def _export_mapped_source_npz_to_core(
    curved_source,
    *,
    source_path: Path,
    core_npz_path: Path,
    job_dir: Path,
    core_params,
    preview_config: SliceConfig,
    reference_xy: tuple[float, float] | None,
    progress,
) -> tuple[dict[str, object], dict[str, object], Path, int]:
    """Center a mapped ``SourceNPZ`` onto the print plane and export it through Core."""

    mapped_job = _source_npz_to_external_source_job(curved_source)
    if mapped_job.meta.get("core_input_frame") != "print_plane":
        reference_material = (
            "R"
            if any(group.material == "R" and group.paths for group in mapped_job.material_paths)
            else None
        )
        normalize_job_xy_origin(
            mapped_job,
            target_xy=(float(core_params.start_x_mm), float(core_params.start_y_mm)),
            reference_material=reference_material,
            reference_point="center",
            reference_xy=reference_xy,
        )
        mapped_job.meta["core_input_frame"] = "print_plane"
    _prepend_surface_startup_travel_if_needed(
        mapped_job,
        primeline_enabled=bool(core_params.primeline_enabled),
    )

    # Surface XYZABC paths already carry their per-point surface orientation.
    # Keep the Core fallback pose at calibrated flat (0, 0, 0) for Primeline
    # and startup flat travels, matching the conformal honeycomb and solid routes.
    surface_core_params = replace(
        core_params,
        default_a=0.0,
        default_b=0.0,
        default_c=0.0,
    )
    _ensure_offline_planner_import_paths()
    core_source_job = external_source_job_to_core_source_job(
        mapped_job,
        default_abc=surface_core_params.default_abc,
    )
    core_source_job.meta["core_input_frame"] = "print_plane"
    export_runner = importlib.import_module("external_npz_preprocessor.export_runner")

    def core_progress(ratio: float) -> None:
        bounded = max(0.0, min(1.0, float(ratio)))
        progress(
            50 + int(bounded * 45),
            "正在执行 path_processing_core 并写出系统 NPZ",
        )

    core_stats = export_runner.convert_source_job(
        core_source_job,
        source_path=source_path,
        output_path=core_npz_path,
        params=surface_core_params,
        progress_callback=core_progress,
        chunk_size=5_000_000,
        reuse_parallel_workers=True,
    )
    progress(97, "正在生成共形轨迹的最终 Core 预览")
    preview = _preview_payload_from_final_core_npz(
        core_npz_path,
        preview_config,
        primeline_enabled=bool(surface_core_params.primeline_enabled),
        primeline_origin=(
            float(surface_core_params.primeline_x_mm),
            float(surface_core_params.primeline_y_mm),
        ),
        primeline_length_mm=float(surface_core_params.primeline_length_mm),
        build_plate_size_mm=(
            float(surface_core_params.build_plate_x_mm),
            float(surface_core_params.build_plate_y_mm),
        ),
    )
    if preview.get("primeline_origin") is not None:
        preview["core_overlay"] = {
            "primeline_origin": preview["primeline_origin"],
        }
    is_surface = bool(
        curved_source.meta.get("surface_mapping") is not None
        or curved_source.meta.get("conformal_lattice_path_bridge") is not None
        or any(
            path.shape[1] == 6 and float(np.max(np.abs(path[:, 3:6]))) > 1e-6
            for group in mapped_job.material_paths
            for path in group.paths
        )
    )
    download_path = _core_output_download_path(core_npz_path)
    download_path = _materialize_core_download(
        download_path,
        job_dir,
        is_surface=is_surface,
        honeycomb_cell_size_mm=None,
    )
    path_count = sum(len(group.paths) for group in mapped_job.material_paths)
    return core_stats, preview, download_path, path_count


def _preview_payload_from_source_npz(source_bytes: bytes, source_name: str) -> dict[str, object]:
    """Adapt a legacy mapped or conformal external NPZ to the main preview schema."""

    # The mapper contract remains the authority for validation.  This adapter
    # only removes NaN padding and forwards XYZABC to the shared Canvas view;
    # it does not perform mapping, interpolation, or any Core processing.
    from .surface_mapper.contracts import read_source_npz

    source = read_source_npz(source_bytes, source_name=source_name)
    source_job = _source_npz_to_external_source_job(source)
    material_paths = source_job.material_paths

    slicing_meta = source.meta.get("slicing")
    resolved_config = slicing_meta.get("resolved_config", {}) if isinstance(slicing_meta, dict) else {}
    line_width = resolved_config.get("line_width", DEFAULT_RESIN_LINE_WIDTH_MM)
    try:
        config = SliceConfig(line_width=float(line_width))
    except (TypeError, ValueError):
        config = SliceConfig(line_width=DEFAULT_RESIN_LINE_WIDTH_MM)
    preview = _preview_payload(
        None,
        config,
        source_job,
    )
    bridge = source.meta.get("conformal_lattice_path_bridge")
    if isinstance(bridge, dict):
        preview["preview_source"] = "conformal_lattice_external_source_npz"
        preview["conformal_lattice"] = {
            "edge_count_per_layer": int(bridge.get("edge_count_per_layer", len(material_paths[0].paths) if material_paths else 0)),
            "path_order": bridge.get("path_order"),
            "uses_existing_main_canvas": True,
            "planning_line_width_mm": float(config.line_width),
        }
    return preview


def _triangle_infill_recommendation(mesh, config: SliceConfig, current_job) -> dict[str, object] | None:
    if config.infill_pattern != "triangles":
        return None

    current_density = float(config.infill_density)
    current_max_paths = _max_resin_infill_paths_per_layer(current_job)
    if current_density < 40.0:
        message = (
            "当前三角填充率偏低，三角形容易不成形。建议优先尝试 50%-70%。"
        )
        recommended_density = 50.0
    elif current_density > 75.0:
        message = "当前三角填充率较高，路径会明显增多。若允许更大间隙，可尝试 70%。"
        recommended_density = 70.0
    else:
        message = f"当前三角填充率可用；当前每层最多 {current_max_paths} 条填充路径。"
        recommended_density = current_density
    return {
        "recommended_density": recommended_density,
        "current_density": current_density,
        "current_max_infill_paths": current_max_paths,
        "recommended_max_infill_paths": current_max_paths,
        "message": message,
    }


def _max_resin_infill_paths_per_layer(job) -> int:
    roles_by_layer = job.meta.get("path_roles", {}).get("R", {})
    max_count = 0
    for group in job.material_paths:
        if group.material != "R":
            continue
        roles = roles_by_layer.get(str(group.layer_index), [])
        if isinstance(roles, list):
            max_count = max(max_count, sum(1 for role in roles if role == "infill"))
    return max_count


def _classify_contours(contours: list[np.ndarray]) -> list[str]:
    roles: list[str] = []
    for index, contour in enumerate(contours):
        if contour.shape[0] < 3:
            roles.append("outer_contour")
            continue
        centroid = np.mean(contour[:, :2], axis=0)
        containing_count = 0
        for other_index, other in enumerate(contours):
            if other_index == index or other.shape[0] < 3:
                continue
            if _point_in_polygon(float(centroid[0]), float(centroid[1]), other):
                containing_count += 1
        roles.append("inner_contour" if containing_count % 2 == 1 else "outer_contour")
    return roles


def _point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    inside = False
    points = polygon[:, :2]
    point_count = points.shape[0]
    for index in range(point_count):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % point_count]
        if (float(y0) > y) == (float(y1) > y):
            continue
        crossing_x = float(x0) + (float(x1) - float(x0)) * (y - float(y0)) / (float(y1) - float(y0))
        if x < crossing_x:
            inside = not inside
    return inside


def _simplify_preview_path(
    points: list[list[float]], max_points: int
) -> list[list[float]]:
    if len(points) <= max_points:
        return points
    if max_points < 2:
        return points[:max_points]
    step = (len(points) - 1) / (max_points - 1)
    simplified = [points[round(index * step)] for index in range(max_points)]
    simplified[-1] = points[-1]
    return simplified


def _preview_path_chunks(
    points: list[list[float]],
    extrusion_values,
    *,
    max_points: int,
) -> list[tuple[list[list[float]], list[float] | None]]:
    """Split a display-only path without dropping or reordering source points."""

    if max_points < 2:
        raise ValueError("preview chunk size must be at least two")
    values = (
        [float(value) for value in extrusion_values]
        if extrusion_values is not None and len(extrusion_values) == len(points)
        else None
    )
    chunks = []
    start = 0
    while start < len(points):
        end = min(start + max_points, len(points))
        chunks.append((points[start:end], None if values is None else values[start:end]))
        if end == len(points):
            break
        start = end - 1
    return chunks


def _serialize_preview_point(point: object) -> list[float]:
    """Keep XYZABC when a mapped source path supplies a KUKA orientation."""

    values = [float(point[index]) for index in range(3)]
    try:
        orientation = [float(point[index]) for index in range(3, 6)]
    except (IndexError, TypeError):
        return values
    if all(np.isfinite(value) for value in orientation):
        values.extend(orientation)
    return values


def _preview_path_varies_in_z(points: list[list[float]]) -> bool:
    if len(points) < 2:
        return False
    z_values = [point[2] for point in points]
    return max(z_values) - min(z_values) > 1e-5


def _preview_path_has_orientation(points: list[list[float]]) -> bool:
    return any(len(point) >= 6 for point in points)


def _load_fiber_preview_paths(npz_path: Path) -> dict[int, list[list[list[float]]]]:
    paths_by_layer: dict[int, list[list[list[float]]]] = {}
    key_pattern = re.compile(r"^layer_(\d{4})_F$")
    with np.load(npz_path, allow_pickle=False) as archive:
        for key in archive.files:
            match = key_pattern.match(key)
            if not match:
                continue
            layer_index = int(match.group(1))
            array = np.asarray(archive[key])
            if array.ndim != 3 or array.shape[2] not in (3, 6):
                raise ValueError(f"fiber NPZ key {key} must be a 3D array with 3 or 6 columns")
            layer_paths: list[list[list[float]]] = []
            for raw_path in array:
                valid_rows = []
                for row in raw_path:
                    nan_mask = np.isnan(row)
                    if nan_mask.all():
                        continue
                    if nan_mask.any():
                        raise ValueError(f"fiber NPZ key {key} contains partial-NaN padding")
                    valid_rows.append(row[:3])
                if len(valid_rows) >= 2:
                    layer_paths.append(
                        [[float(point[0]), float(point[1]), float(point[2])] for point in valid_rows]
                    )
            if layer_paths:
                paths_by_layer[layer_index] = layer_paths
    return paths_by_layer


def _slice_contours_for_preview(mesh, config: SliceConfig) -> dict[int, list]:
    contours_by_layer = {}
    z_values = _layer_z_values(mesh, config)
    for layer_index, base_z in enumerate(z_values):
        segments = _intersect_mesh_at_z(mesh.triangles, float(base_z), config.tolerance)
        contours_2d = _stitch_segments(segments, config.tolerance)
        contours_3d = []
        for contour in contours_2d:
            if contour.shape[0] < 2:
                continue
            points = []
            for x, y in contour:
                points.append([float(x), float(y), float(base_z)])
            contours_3d.append(points)
        if contours_3d:
            contours_by_layer[layer_index] = contours_3d
    return contours_by_layer


def _expand_bounds(bounds: dict[str, float | None], x: float, y: float, z: float) -> None:
    values = {
        "min_x": x,
        "max_x": x,
        "min_y": y,
        "max_y": y,
        "min_z": z,
        "max_z": z,
    }
    for key, value in values.items():
        if bounds[key] is None:
            bounds[key] = value
    bounds["min_x"] = min(bounds["min_x"], x)
    bounds["max_x"] = max(bounds["max_x"], x)
    bounds["min_y"] = min(bounds["min_y"], y)
    bounds["max_y"] = max(bounds["max_y"], y)
    bounds["min_z"] = min(bounds["min_z"], z)
    bounds["max_z"] = max(bounds["max_z"], z)


def _index_html() -> str:
    core_defaults = _load_core_print_params()
    core_runtime = _core_runtime_info()
    prusa_saved = _load_prusa_params()

    def prusa_value(name: str, fallback: object) -> object:
        return prusa_saved.get(name, fallback)

    def prusa_num(name: str, fallback: float) -> str:
        value = prusa_value(name, fallback)
        return "" if value is None or value == "" else f"{float(value):g}"

    def prusa_checked(name: str, fallback: bool) -> str:
        return " checked" if bool(prusa_value(name, fallback)) else ""

    def prusa_selected(name: str, fallback: str, option: str) -> str:
        return " selected" if str(prusa_value(name, fallback)) == option else ""

    pyslm_defaults = PySLMConfig()
    pyslm_strategy_defaults = recommended_pyslm_strategy_defaults(
        DEFAULT_RESIN_LAYER_HEIGHT_MM,
        DEFAULT_RESIN_LINE_WIDTH_MM,
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>机械臂空间复合材料增材制造系统切片器</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #172026;
      --muted: #5c6972;
      --line: #d8dde2;
      --panel: #f7f9fb;
      --accent: #0b6bcb;
      --accent-dark: #084f96;
      --ok: #16754c;
      --error: #b42318;
      --space-1: 4px;
      --space-2: 8px;
      --space-3: 12px;
      --space-4: 16px;
      --space-5: 20px;
      --space-6: 24px;
      --radius-sm: 6px;
      --radius-md: 8px;
      --control-height: 40px;
      --z-tooltip: 10;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Segoe UI, Arial, sans-serif;
      color: var(--ink);
      background: #f5f7f9;
      line-height: 1.5;
    }}
    .appHeader {{
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }}
    .appHeaderInner {{
      width: min(1540px, calc(100% - 40px));
      margin: 0 auto;
      padding: var(--space-4) 0;
      display: grid;
      grid-template-columns: minmax(260px, 340px) minmax(0, 1fr);
      gap: var(--space-5);
      align-items: start;
    }}
    .brandBlock {{
      min-width: 0;
      padding-top: 2px;
    }}
    .brandEyebrow {{
      display: block;
      margin-bottom: var(--space-1);
      color: var(--accent-dark);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
    }}
    h1 {{
      margin: 0;
      font-size: 20px;
      font-weight: 650;
      line-height: 1.35;
      letter-spacing: 0;
    }}
    .coreRuntime {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      margin-top: var(--space-2);
      color: var(--muted);
      font-size: 12px;
    }}
    .coreRuntime::before {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--ok);
      content: "";
    }}
    main {{
      max-width: 960px;
      margin: 0 auto;
      padding: 28px 20px 36px;
      display: grid;
      grid-template-columns: 1fr;
      gap: 24px;
      align-items: start;
    }}
    section {{
      min-width: 0;
    }}
    .resultsColumn {{
      min-width: 0;
      position: static;
    }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      background: #ffffff;
      padding: var(--space-5);
      box-shadow: 0 2px 8px rgba(23, 32, 38, 0.04);
    }}
    h2 {{
      margin: 0 0 var(--space-5);
      font-size: 16px;
      font-weight: 650;
      letter-spacing: 0;
      line-height: 1.35;
      text-wrap: balance;
    }}
    .subhead {{
      margin-top: var(--space-5);
      padding-top: var(--space-4);
      border-top: 1px solid var(--line);
    }}
    .formSection {{
      margin-top: 0;
      padding: var(--space-2);
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      background: #fbfcfd;
    }}
    .formSection:first-of-type {{
      margin-top: 0;
      padding-top: var(--space-2);
    }}
    #sliceForm {{
      display: grid;
      grid-template-columns: 1fr;
      gap: var(--space-1);
      align-items: start;
    }}
    #sliceForm > .formSection {{
      grid-column: 1 / -1;
    }}
    .formSection h3 {{
      margin: 0;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0;
      color: var(--ink);
      line-height: 1.4;
      text-wrap: balance;
    }}
    label {{
      display: block;
      margin: var(--space-3) 0 var(--space-1);
      font-size: 13px;
      color: var(--muted);
      line-height: 1.35;
      text-wrap: pretty;
    }}
    .inputBand label,
    .kernelBand label,
    .processBand label {{
      margin-top: var(--space-1);
    }}
    .labelWithHelp {{
      display: flex;
      align-items: center;
      gap: var(--space-2);
    }}
    .helpTip {{
      position: relative;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 16px;
      height: 16px;
      border: 1px solid #8aa0b8;
      border-radius: 50%;
      color: #47627e;
      font-size: 11px;
      font-weight: 700;
      cursor: help;
      outline: none;
    }}
    .helpTip::after {{
      content: attr(data-tooltip);
      position: absolute;
      left: 50%;
      bottom: calc(100% + 8px);
      z-index: var(--z-tooltip);
      width: min(360px, 75vw);
      padding: 9px 11px;
      border-radius: 6px;
      background: #243447;
      color: #fff;
      font-size: 12px;
      font-weight: 400;
      line-height: 1.5;
      white-space: normal;
      box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
      opacity: 0;
      visibility: hidden;
      transform: translate(-50%, 3px);
      transition: opacity 0.12s ease-out, transform 0.12s ease-out;
      pointer-events: none;
    }}
    .helpTip:hover::after,
    .helpTip:focus::after {{
      opacity: 1;
      visibility: visible;
      transform: translate(-50%, 0);
    }}
    .tooltipLabel[data-tooltip] {{
      position: relative;
      width: fit-content;
      max-width: 100%;
      cursor: help;
      text-decoration: underline dotted rgba(92, 105, 114, 0.7);
      text-underline-offset: 3px;
    }}
    .tooltipLabel[data-tooltip]::after {{
      content: attr(data-tooltip);
      position: absolute;
      z-index: var(--z-tooltip);
      top: calc(100% + 6px);
      left: 0;
      width: max-content;
      max-width: min(340px, calc(100vw - 48px));
      padding: 8px 10px;
      border: 1px solid #27313a;
      background: #ffffff;
      color: var(--ink);
      box-shadow: 0 4px 12px rgba(23, 32, 38, 0.16);
      font-size: 13px;
      font-weight: 400;
      line-height: 1.45;
      text-decoration: none;
      white-space: normal;
      pointer-events: none;
      visibility: hidden;
      opacity: 0;
      transform: translateY(-2px);
      transition: opacity 120ms ease, transform 120ms ease, visibility 120ms ease;
    }}
    .tooltipLabel[data-tooltip]:hover::after,
    .tooltipLabel[data-tooltip]:focus-within::after {{
      visibility: visible;
      opacity: 1;
      transform: translateY(0);
    }}
    input:not([type="checkbox"]):not([type="range"]), select {{
      width: 100%;
      height: var(--control-height);
      min-height: var(--control-height);
      border: 1px solid #bcc5cd;
      border-radius: var(--radius-sm);
      padding: 7px 10px;
      font: inherit;
      background: #ffffff;
      color: var(--ink);
    }}
    input:focus-visible, select:focus-visible, button:focus-visible, a:focus-visible, summary:focus-visible {{
      outline: 3px solid rgba(11, 107, 203, 0.24);
      outline-offset: 2px;
      border-color: var(--accent);
    }}
    .surfaceWorkspace {{
      min-width: 0;
      display: grid;
      gap: var(--space-3);
    }}
    .surfaceToolGroups {{
      display: grid;
      grid-template-columns: minmax(560px, 1.55fr) minmax(340px, 1fr);
      gap: var(--space-3);
      align-items: start;
    }}
    .surfaceToolGroup {{
      min-width: 0;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }}
    .surfaceToolGroup[aria-label="共形蜂窝流程"] {{
      display: grid;
      grid-template-columns: repeat(4, max-content);
      flex-wrap: nowrap;
      overflow: visible;
      align-items: center;
    }}
    .surfaceToolGroup[aria-label="共形蜂窝流程"] .surfaceToolGroupLabel {{
      grid-column: 1 / -1;
    }}
    .surfaceToolGroupLabel {{
      flex: 1 0 100%;
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .surfaceToolButton {{
      min-height: 34px;
      height: 34px;
      box-sizing: border-box;
      padding: 6px 10px;
      border: 1px solid #8aa0b8;
      border-radius: var(--radius-sm);
      color: #084f96;
      background: #ffffff;
      font: inherit;
      font-size: 13px;
      line-height: 20px;
      white-space: nowrap;
      cursor: pointer;
    }}
    .surfaceToolButton:hover {{ background: #eef6ff; }}
    .surfaceToolButton:disabled {{ cursor: not-allowed; opacity: 0.55; }}
    .surfaceToolButton.primary {{
      border-color: var(--accent);
      background: var(--accent);
      color: #ffffff;
      font-weight: 650;
    }}
    .surfaceToolButton.primary:hover {{ background: var(--accent-dark); }}
    .surfaceToolButton.quiet {{ border-color: var(--line); color: var(--muted); }}
    .surfaceToolButton[hidden], .honeycombStrategyControls[hidden] {{ display: none; }}
    .surfaceContext {{
      width: min(1540px, calc(100% - 40px));
      margin: 0 auto;
      padding: 0 0 var(--space-3);
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: var(--space-3);
      align-items: center;
    }}
    .surfaceContextText {{ min-width: 0; }}
    .surfaceCollisionResult {{
      display: block;
      min-height: 18px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }}
    .surfaceCollisionResult.ok {{ color: var(--ok); }}
    .surfaceCollisionResult.error {{ color: var(--error); }}
    .surfaceCollisionResult.secondary {{ margin-top: 2px; }}
    .fiberStrategyToggle {{
      margin: 0;
      padding: 0;
      border: 0;
      white-space: nowrap;
    }}
    .fiberStrategyToggle legend {{
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip: rect(0 0 0 0);
    }}
    .fiberStrategyToggle label {{
      display: inline-flex;
      gap: 6px;
      align-items: center;
      margin: 0;
      color: var(--ink);
      font-size: 12px;
      font-weight: 650;
    }}
    .honeycombStrategyControls {{
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: var(--space-3);
      flex-wrap: nowrap;
    }}
    .honeycombBrimControl {{
      display: flex;
      flex: 0 0 auto;
      align-items: center;
      gap: var(--space-2);
    }}
    .honeycombBrimControl .honeycombBrimSettings {{
      width: auto;
      margin: 0;
      padding: 0;
      border: 0;
      grid-template-columns: repeat(4, max-content);
      gap: var(--space-2);
      align-items: center;
      background: transparent;
    }}
    .honeycombBrimSettings .fieldGroup {{
      display: flex;
      align-items: center;
      gap: 5px;
    }}
    .honeycombBrimSettings .fieldGroup > label {{
      display: block;
      margin: 0;
      color: var(--muted);
      font-size: 11px;
      font-weight: 600;
      line-height: 1;
      white-space: nowrap;
    }}
    .honeycombBrimSettings input:not([type="checkbox"]),
    .honeycombBrimSettings select {{
      width: 68px;
      min-height: 32px;
      height: 32px;
      padding: 4px 7px;
      font-size: 12px;
    }}
    .honeycombBrimSettings .fieldGroup:nth-child(2) select {{ width: 98px; }}
    .honeycombBrimSettings .checkboxLabel {{
      font-size: 11px;
      white-space: nowrap;
    }}
    .inputBand input[type="file"] {{
      padding: 0;
      line-height: calc(var(--control-height) - 2px);
    }}
    input[type="file"]::file-selector-button {{
      box-sizing: border-box;
      height: 100%;
      margin: 0 10px 0 0;
      border: 0;
      border-right: 1px solid #bcc5cd;
      border-radius: 0;
      padding: 0 12px;
      font: inherit;
      background: var(--panel);
      color: var(--ink);
      cursor: pointer;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: var(--space-2);
    }}
    .bandGrid {{
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: var(--space-2);
      align-items: start;
    }}
    .inputBand .bandGrid {{
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 94px 94px 140px;
    }}
    .inputBand .surfaceMappingRow {{
      margin-top: var(--space-2);
      padding-top: var(--space-2);
      border-top: 1px dashed var(--line);
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) 120px minmax(0, 1.65fr);
      gap: var(--space-2);
      align-items: end;
    }}
    .inputBand .surfaceMappingHint {{
      margin: 0;
      font-size: 12px;
      line-height: 1.45;
      color: var(--muted);
    }}
    .sectionTitleRow {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: var(--space-3);
    }}
    .sectionTitleRow .fiberNotice {{
      flex: 1 1 auto;
      min-width: 0;
      margin: 0;
      text-align: right;
    }}
    .prusaSettingsGrid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(148px, 1fr));
      gap: var(--space-2);
      align-items: end;
    }}
    .prusaSettingsGrid > * {{ grid-column: auto; }}
    .prusaFeatureToggle {{
      display: flex;
      align-items: center;
      min-height: var(--control-height);
      margin-top: var(--space-2);
    }}
    .prusaSubSettings {{
      margin-top: var(--space-2);
      padding: var(--space-2);
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: #fbfcfd;
    }}
    .prusaAdvancedGroup + .prusaAdvancedGroup {{
      margin-top: var(--space-3);
      padding-top: var(--space-3);
      border-top: 1px solid var(--line);
    }}
    .prusaAdvancedGroup h4 {{
      margin: 0 0 var(--space-2);
      font-size: 13px;
      color: var(--ink);
    }}
    input[type="number"] {{
      appearance: auto;
      -moz-appearance: auto;
    }}
    input[type="number"]::-webkit-inner-spin-button,
    input[type="number"]::-webkit-outer-spin-button {{
      margin: 0;
      -webkit-appearance: auto;
    }}
    .magnitudeInputWrap {{
      display: block;
      width: 100%;
      min-width: 0;
    }}
    .magnitudeInputWrap > input[type="number"] {{
      padding-right: 8px;
    }}
    .magnitudeSpinButtons {{
      display: none;
    }}
    .coreParameterSubgroup {{
      margin-top: var(--space-2);
    }}
    .coreParameterSubgroup:first-of-type {{
      margin-top: 0;
    }}
    .coreParameterSubgroup h5 {{
      margin: 0 0 var(--space-1);
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
    }}
    .processCoreSettings .prusaSettingsGrid {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }}
    .coreMaterialColumns {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: var(--space-3);
      align-items: start;
    }}
    .coreMaterialColumns > .prusaAdvancedGroup + .prusaAdvancedGroup {{
      margin-top: 0;
      padding-top: 0;
      padding-left: var(--space-3);
      border-top: 0;
      border-left: 1px solid var(--line);
    }}
    .coreMaterialColumns > .prusaAdvancedGroup {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      column-gap: var(--space-3);
      align-items: start;
    }}
    .coreMaterialColumns > .prusaAdvancedGroup > h4 {{
      grid-column: 1 / -1;
    }}
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(1),
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(4),
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(5) {{
      grid-column: 1 / -1;
    }}
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(1) .prusaSettingsGrid,
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(4) .prusaSettingsGrid,
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(5) .prusaSettingsGrid {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(2) .prusaSettingsGrid,
    .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(3) .prusaSettingsGrid {{
      grid-template-columns: 1fr;
    }}
    .coreTravelPanel {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      column-gap: var(--space-3);
      align-items: start;
    }}
    .coreTravelPanel > h4 {{
      grid-column: 1 / -1;
    }}
    .coreTravelPanel > .coreParameterSubgroup:nth-of-type(3) {{
      grid-column: 1 / -1;
    }}
    .coreTravelPanel > .coreParameterSubgroup:nth-of-type(1) .prusaSettingsGrid,
    .coreTravelPanel > .coreParameterSubgroup:nth-of-type(2) .prusaSettingsGrid {{
      grid-template-columns: 1fr;
    }}
    .coreTravelPanel > .coreParameterSubgroup:nth-of-type(3) .prusaSettingsGrid {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .fieldGroup {{ min-width: 0; }}
    .inputBand .bandGrid > .fieldGroup {{ grid-column: auto; }}
    .inputBand .bandGrid > .layerAdvanced {{ grid-column: 1 / -1; }}
    .compactDimensionField > label {{ white-space: nowrap; }}
    .prusaQuickField {{ min-width: 0; }}
    .prusaQuickField[hidden] {{ display: none; }}
    .prusaQuickField .checkboxLabel {{ margin: 0; min-height: var(--control-height); display: flex; align-items: center; }}
    .span-1 {{ grid-column: span 1; }}
    .span-2 {{ grid-column: span 2; }}
    .span-3 {{ grid-column: span 3; }}
    .span-4 {{ grid-column: span 4; }}
    .span-5 {{ grid-column: span 5; }}
    .span-6 {{ grid-column: span 6; }}
    .span-8 {{ grid-column: span 8; }}
    .span-9 {{ grid-column: span 9; }}
    .span-12 {{ grid-column: 1 / -1; }}
    .compactGrid {{
      gap: var(--space-2);
    }}
    .compactOptions {{
      display: flex;
      flex-wrap: wrap;
      gap: var(--space-2) var(--space-4);
      align-items: center;
      align-content: center;
      align-self: end;
      height: var(--control-height);
      min-height: var(--control-height);
      padding-top: 0;
    }}
    .compactOptions .checkboxLabel {{
      margin: 0;
    }}
    .formSection > .grid,
    .formSection > .advancedSettings {{
      margin-top: var(--space-2);
    }}
    .bandGrid > .advancedSettings {{
      margin-top: var(--space-3);
    }}
    .kernelBand > .bandGrid:not(:first-of-type),
    .kernelBand > #prusaNativeSettings:not([hidden]),
    .kernelBand > #legacyNativeSettings:not([hidden]),
    .kernelBand > #pyslmNativeSettings:not([hidden]) {{
      margin-top: var(--space-2);
    }}
    .readOnlySummary {{
      display: block;
      min-height: var(--control-height);
      padding: 9px 11px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: #f6f8fb;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }}
    .processGroup {{
      min-width: 0;
      align-self: stretch;
    }}
    .processGroup + .processGroup {{
      padding-left: var(--space-3);
      border-left: 1px solid var(--line);
    }}
    .processGroup h3 {{
      margin: 0;
    }}
    .processTitleRow {{
      min-height: 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: var(--space-2);
      margin-bottom: var(--space-1);
    }}
    .processTitleRow .checkboxLabel {{
      margin: 0;
    }}
    .curveFields {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: var(--space-2);
    }}
    .processBand .actions {{
      display: flex;
      flex-direction: row;
      align-items: center;
      align-self: stretch;
      justify-content: flex-end;
      gap: var(--space-2);
      margin: 0;
      min-height: 0;
      grid-column: 1 / -1;
    }}
    .processBand > .bandGrid {{
      align-items: stretch;
    }}
    .processBand .actions button {{
      width: auto;
      flex: 0 0 auto;
    }}
    .processBand .status:empty {{
      display: none;
    }}
    .actions {{
      display: flex;
      align-items: center;
      gap: var(--space-3);
      margin-top: var(--space-6);
      flex-wrap: wrap;
    }}
    .exportActionRow {{
      display: flex;
      align-items: center;
      gap: var(--space-3);
      width: auto;
      flex: 1 1 auto;
      min-width: 0;
      flex-wrap: nowrap;
    }}
    button {{
      min-height: var(--control-height);
      height: var(--control-height);
      border: 0;
      border-radius: var(--radius-sm);
      padding: 0 16px;
      font: inherit;
      font-weight: 650;
      color: #ffffff;
      background: var(--accent);
      cursor: pointer;
    }}
    button:hover {{ background: var(--accent-dark); }}
    button:disabled {{ opacity: 0.55; cursor: wait; }}
    .status {{
      min-height: 20px;
      font-size: 13px;
      color: var(--muted);
      white-space: nowrap;
    }}
    .status.ok {{ color: var(--ok); }}
    .status.error {{ color: var(--error); }}
    .notice {{
      margin-top: 8px;
      min-height: 18px;
      font-size: 13px;
      color: var(--muted);
    }}
    .notice.warning {{ color: #9a5b00; }}
    .notice:empty {{ display: none; }}
    .advancedSettings {{
      margin-top: var(--space-4);
      padding-top: var(--space-3);
      border-top: 1px solid var(--line);
    }}
    .advancedSettings summary {{
      color: var(--muted);
      cursor: pointer;
      font-size: 13px;
      font-weight: 650;
      user-select: none;
    }}
    .advancedSettings[open] summary {{
      margin-bottom: var(--space-3);
    }}
    .advancedSettings:not([open]) {{
      padding-top: var(--space-2);
    }}
    .advancedPopupHost {{
      position: relative;
    }}
    .advancedPopupHost#coreProcessSettings {{
      position: static;
    }}
    .advancedPopupTrigger {{
      display: inline-flex;
      align-items: center;
      gap: var(--space-2);
      min-height: 32px;
      height: auto;
      padding: 5px 9px;
      border: 1px solid #c5d5e1;
      border-radius: var(--radius-sm);
      color: var(--accent-dark);
      background: #f1f7fb;
      font-size: 13px;
      font-weight: 650;
      text-align: left;
    }}
    .advancedPopupTrigger::after {{
      content: none;
    }}
    .advancedPopupTrigger:hover {{
      color: var(--accent-dark);
      background: #e7f2fb;
    }}
    .advancedPopupHost > summary {{
      display: inline-flex;
      align-items: center;
      gap: var(--space-2);
      min-height: 32px;
      padding: 5px 9px;
      border: 1px solid #c5d5e1;
      border-radius: var(--radius-sm);
      color: var(--accent-dark);
      background: #f1f7fb;
    }}
    .advancedPopupHost > summary::marker {{
      content: '';
    }}
    .advancedPopupHost > summary::after {{
      content: '打开设置';
      font-size: 11px;
      font-weight: 600;
    }}
    .advancedPopupHost > summary:hover {{
      background: #e7f2fb;
    }}
    .advancedPopup {{
      position: fixed;
      z-index: 1100;
      left: 50%;
      top: 50%;
      display: none;
      flex-direction: column;
      width: min(900px, calc(100vw - 24px));
      min-width: min(320px, calc(100vw - 24px));
      height: min(72vh, 680px);
      min-height: 180px;
      max-width: calc(100vw - 24px);
      max-height: calc(100vh - 24px);
      resize: both;
      overflow: hidden;
      transform: translate(-50%, -50%);
      border: 1px solid #8fa0ad;
      border-radius: var(--radius-md);
      background: #ffffff;
      box-shadow: 0 14px 36px rgba(23, 32, 38, 0.24);
    }}
    .advancedPopup.visible {{
      display: flex;
    }}
    .advancedPopup.coreAdvancedPopup {{
      position: absolute;
      height: auto;
      max-height: calc(100vh - 24px);
      overflow: hidden;
      transform: none;
    }}
    .advancedPopupHeader {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: var(--space-3);
      flex: 0 0 auto;
      min-height: 42px;
      padding: 8px 12px;
      border-bottom: 1px solid var(--line);
      background: #f7fafc;
      cursor: move;
      user-select: none;
    }}
    .advancedPopupTitle {{
      min-width: 0;
      overflow: hidden;
      color: var(--ink);
      font-size: 14px;
      font-weight: 700;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .advancedPopupClose {{
      width: 30px;
      min-width: 30px;
      height: 30px;
      min-height: 30px;
      padding: 0;
      border: 1px solid #bcc5cd;
      border-radius: 5px;
      color: var(--ink);
      background: #ffffff;
      font-size: 18px;
      line-height: 1;
    }}
    .advancedPopupClose:hover {{
      color: var(--ink);
      background: #edf3f7;
    }}
    .advancedPopupBody {{
      min-height: 0;
      overflow: auto;
      padding: var(--space-4);
    }}
    .coreAdvancedPopup .advancedPopupBody {{
      max-height: calc(100vh - 110px);
      overflow: auto;
      padding: 10px 12px;
    }}
    .coreAdvancedPopup .coreMaterialColumns {{
      gap: 8px;
    }}
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup {{
      column-gap: 8px;
    }}
    .coreAdvancedPopup .coreTravelPanel {{
      column-gap: 8px;
    }}
    .coreAdvancedPopup .prusaAdvancedGroup h4 {{
      margin-bottom: 4px;
    }}
    .coreAdvancedPopup .coreParameterSubgroup {{
      margin-top: 5px;
    }}
    .coreAdvancedPopup .coreParameterSubgroup h5 {{
      margin-bottom: 2px;
    }}
    .coreAdvancedPopup .prusaSettingsGrid {{
      gap: 4px;
    }}
    .coreAdvancedPopup label {{
      margin-top: 2px;
      margin-bottom: 2px;
      line-height: 1.2;
    }}
    .coreAdvancedPopup input:not([type="checkbox"]):not([type="range"]),
    .coreAdvancedPopup select {{
      height: 34px;
      min-height: 34px;
      padding: 5px 8px;
    }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: var(--space-3);
    }}
    .metric {{
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      padding: var(--space-4);
      background: #ffffff;
      min-width: 0;
    }}
    .metric span {{
      display: block;
      font-size: 12px;
      color: var(--muted);
    }}
    .metric strong {{
      display: block;
      margin-top: var(--space-2);
      font-size: 21px;
      line-height: 1.1;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    .download {{
      margin-top: var(--space-2);
      display: none;
      align-items: center;
      justify-content: center;
      min-height: 38px;
      padding: 8px 14px;
      border: 1px solid var(--accent);
      border-radius: var(--radius-sm);
      background: var(--accent);
      color: #fff;
      font-weight: 700;
      text-decoration: none;
    }}
    .download.visible {{ display: inline-flex; }}
    .download:hover {{ background: var(--accent-dark); color: #fff; }}
    .downloadActions {{
      display: flex;
      flex-wrap: wrap;
      gap: var(--space-2);
      margin-top: var(--space-3);
    }}
    .slicerDisclosure > summary {{
      font-size: 18px;
      font-weight: 750;
    }}
    .slicerDisclosure[open] > summary {{ margin-bottom: var(--space-4); }}
    .exportProgress {{
      display: none;
      grid-template-columns: auto minmax(160px, 1fr) auto;
      grid-template-areas:
        "state bar elapsed"
        "detail detail detail";
      align-items: center;
      gap: 4px var(--space-3);
      min-width: 0;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: var(--panel);
      color: var(--muted);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    .exportProgress.visible {{ display: grid; }}
    .coreWarmup {{
      display: grid;
      grid-template-columns: auto minmax(120px, 1fr) auto;
      align-items: center;
      gap: var(--space-2);
      min-width: 0;
      padding: 6px 10px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: var(--panel);
      color: var(--muted);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    .coreWarmup[data-state="ready"] {{ color: var(--success); }}
    .coreWarmup[data-state="error"] {{ color: var(--danger); }}
    .coreWarmup progress {{
      width: 100%;
      height: 7px;
      accent-color: var(--accent);
    }}
    .coreWarmupState {{ color: var(--ink); font-weight: 650; white-space: nowrap; }}
    .coreWarmupValue {{ white-space: nowrap; }}
    .exportProgressHeader {{
      grid-area: state;
      display: flex;
      align-items: baseline;
      gap: 6px;
      white-space: nowrap;
    }}
    .exportProgressState {{ color: var(--ink); font-weight: 650; }}
    .exportProgressValue {{ color: var(--accent-dark); }}
    .exportProgress progress {{
      grid-area: bar;
      width: 100%;
      height: 8px;
      accent-color: var(--accent);
    }}
    .exportElapsed {{
      grid-area: elapsed;
      white-space: nowrap;
      color: var(--muted);
    }}
    .exportProgressDetail {{
      grid-area: detail;
      min-width: 0;
      overflow: hidden;
      color: var(--muted);
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .viewerControls {{
      margin-top: var(--space-5);
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: var(--space-4);
      align-items: stretch;
    }}
    .viewerStack {{
      display: grid;
      grid-template-rows: repeat(2, minmax(0, 1fr));
      gap: var(--space-4);
      min-width: 0;
    }}
    .viewerStack > div {{
      min-height: 38px;
    }}
    .viewerControls label {{
      margin-top: 0;
    }}
    .rangeRow {{
      display: grid;
      grid-template-columns: 1fr auto;
      gap: var(--space-3);
      align-items: center;
    }}
    .rangeRow input {{
      padding: 0;
    }}
    .rangeRow output {{
      min-width: 48px;
      text-align: right;
      font-size: 13px;
      color: var(--muted);
    }}
    .layerHeights {{
      display: flex;
      flex-wrap: wrap;
      gap: var(--space-2) var(--space-4);
      margin-top: var(--space-2);
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }}
    .layerHeights[hidden], .layerHeights [hidden] {{ display: none; }}
    .layerHeightReference {{ color: var(--muted); }}
    .pathPlaybackControls {{
      min-height: 100%;
      height: 100%;
      box-sizing: border-box;
      display: grid;
      grid-template-columns: auto auto minmax(110px, 1fr) auto;
      gap: var(--space-2);
      align-items: center;
      align-content: center;
      padding: 0 var(--space-3);
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: var(--panel);
    }}
    .pathPlaybackControls button {{
      min-height: 30px;
      height: 30px;
      padding: 0 10px;
      font-size: 13px;
    }}
    .pathPlaybackControls label {{
      margin: 0;
      font-size: 13px;
      color: var(--muted);
      white-space: nowrap;
    }}
    .pathPlaybackControls input {{
      min-width: 0;
      padding: 0;
    }}
    .legend {{
      margin-top: var(--space-4);
      display: flex;
      flex-wrap: wrap;
      gap: var(--space-3) var(--space-5);
      align-items: center;
      font-size: 13px;
      color: var(--muted);
    }}
    .legendItem {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
      margin: 0;
      color: var(--muted);
      cursor: pointer;
    }}
    .legendItem input {{
      width: auto;
      min-height: 0;
      padding: 0;
    }}
    .swatch {{
      width: 18px;
      height: 3px;
      border-radius: 999px;
      display: inline-block;
    }}
    .outerSwatch {{ background: #146c43; }}
    .innerSwatch {{ background: #7b2cbf; }}
    .infillSwatch {{ background: #0b6bcb; }}
    .solubleSupportSwatch {{
      background: #9aa5b1;
      border: 1px solid #7b8794;
      height: 5px;
    }}
    .raftSwatch {{ background: #7f5539; }}
    .fiberSwatch {{ background: #e66f00; }}
    .solubleSupportSummary {{
      margin-top: 8px;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid #cbd5e1;
      background: #f8fafc;
      color: #334155;
      font-size: 12px;
      line-height: 1.45;
      grid-column: 1 / -1;
    }}
    .solubleSupportSummary.ok {{
      border-color: #bbf7d0;
      background: #f0fdf4;
      color: #166534;
    }}
    .solubleSupportSummary.caution {{
      border-color: #fde68a;
      background: #fffbeb;
      color: #92400e;
    }}
    .solubleSupportSummary.collision {{
      border-color: #fecaca;
      background: #fef2f2;
      color: #991b1b;
    }}
    .fiberCutSwatch {{
      width: 11px;
      height: 11px;
      border-radius: 50%;
      border: 2px solid #713f12;
      background: #ffd400;
      box-shadow: 0 0 0 2px rgba(255, 212, 0, .3);
    }}
    .fiberLeadInSwatch {{
      height: 3.5px;
      background: #00a8b5;
    }}
    .travelSwatch {{
      height: 4px;
      background: repeating-linear-gradient(90deg, #526f8c 0 7px, transparent 7px 12px);
    }}
    .coreTravelSwatch {{
      height: 4px;
      background: repeating-linear-gradient(90deg, #c2410c 0 5px, transparent 5px 9px);
    }}
    .buildPlateSwatch {{
      height: 2px;
      background: #eab308;
    }}
    input:disabled {{
      background: #eef1f4;
      color: #7a8694;
      cursor: not-allowed;
    }}
    .originSwatch {{
      width: 10px;
      height: 10px;
      border: 2px solid #b91c1c;
      background: #ffffff;
      transform: rotate(45deg);
    }}
    .partOriginSwatch {{
      width: 10px;
      height: 10px;
      border: 2px solid #047857;
      border-radius: 50%;
      background: #ecfdf5;
    }}
    .viewOptions {{
      margin-top: var(--space-3);
      display: flex;
      flex-wrap: wrap;
      gap: var(--space-2) var(--space-4);
      align-items: center;
      font-size: 13px;
      color: var(--muted);
    }}
    .viewOptions label {{
      margin: 0;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
    }}
    .viewOptions input {{
      width: auto;
      min-height: 0;
      padding: 0;
    }}
    .extrusionColorLegend {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
      font-size: 12px;
    }}
    .extrusionColorRamp {{
      width: 82px;
      height: 8px;
      border: 1px solid rgba(23, 32, 38, 0.18);
      border-radius: 999px;
      background: linear-gradient(90deg, #1e40af, #0f96a0, #f59e0b, #dc2626);
    }}
    .checkboxLabel {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .checkboxLabel input {{
      width: auto;
      min-height: 0;
      padding: 0;
    }}
    input[type="checkbox"] {{
      width: 14px;
      height: 14px;
      min-height: 14px;
      margin: 0;
      padding: 0;
      flex: 0 0 auto;
      accent-color: var(--accent);
    }}
    .preview {{
      margin-top: var(--space-5);
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      height: min(58vh, 560px);
      min-height: 420px;
      background: #ffffff;
      position: relative;
      overflow: hidden;
      cursor: grab;
      user-select: none;
      touch-action: none;
      box-shadow: 0 2px 8px rgba(23, 32, 38, 0.04);
    }}
    .preview.dragging {{
      cursor: grabbing;
    }}
    .preview canvas {{
      width: 100%;
      height: 100%;
      display: block;
    }}
    @media (max-width: 1180px) {{
      .appHeaderInner {{
        grid-template-columns: 1fr;
      }}
      .appHeader .surfaceToolGroups {{
        grid-template-columns: 1fr;
      }}
    }}
    @media (max-width: 820px) {{
      main {{ padding: 24px 18px 32px; }}
      .appHeaderInner {{
        width: calc(100% - 36px);
        gap: var(--space-3);
      }}
      .surfaceToolGroups {{ grid-template-columns: 1fr; }}
      .surfaceContext {{ width: calc(100% - 36px); }}
      .bandGrid {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
      .inputBand .bandGrid {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
      .inputBand .bandGrid > .fieldGroup {{ grid-column: span 3; }}
      .inputBand .surfaceMappingRow {{ grid-template-columns: 1fr 120px; }}
      .inputBand .surfaceMappingHint {{ grid-column: 1 / -1; }}
      .inputBand .fiberNotice,
      .inputBand .layerAdvanced {{ grid-column: 1 / -1; }}
      .kernelBand > .bandGrid > .span-3 {{ grid-column: span 3; }}
      .kernelBand > .bandGrid > .span-4 {{ grid-column: span 2; }}
      .kernelBand > .bandGrid > .span-12,
      .kernelBand .span-8 {{ grid-column: 1 / -1; }}
      .processBand > .bandGrid > .span-9 {{ grid-column: 1 / -1; }}
      .processBand .processGroup {{ grid-column: 1 / -1; }}
      .processCoreSettings .prusaSettingsGrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .coreMaterialColumns {{
        grid-template-columns: 1fr;
      }}
      .coreMaterialColumns > .prusaAdvancedGroup + .prusaAdvancedGroup {{
        margin-top: var(--space-3);
        padding-top: var(--space-3);
        padding-left: 0;
        border-top: 1px solid var(--line);
        border-left: 0;
      }}
      .coreMaterialColumns > .prusaAdvancedGroup {{
        display: block;
      }}
      .coreTravelPanel {{
        display: block;
      }}
      .processGroup + .processGroup {{
        padding-top: var(--space-3);
        padding-left: 0;
        border-top: 1px solid var(--line);
        border-left: 0;
      }}
      .summary {{ grid-template-columns: 1fr; }}
      .viewerControls {{ grid-template-columns: 1fr; }}
      .viewerStack {{ gap: var(--space-3); }}
      .pathPlaybackControls {{ min-height: 70px; }}
      .preview {{ height: 460px; min-height: 420px; }}
    }}
    @media (max-width: 520px) {{
      main {{ padding: 20px 12px 28px; }}
      .appHeaderInner,
      .surfaceContext {{ width: calc(100% - 24px); }}
      .surfaceToolGroups,
      .surfaceContext {{ grid-template-columns: 1fr; }}
      .surfaceToolGroup {{ align-items: stretch; }}
      .surfaceToolButton {{ flex: 1 1 100%; }}
      .exportProgress {{
        grid-template-columns: 1fr auto;
        grid-template-areas:
          "state elapsed"
          "bar bar"
          "detail detail";
      }}
      .fiberStrategyToggle {{ white-space: normal; }}
      .honeycombStrategyControls {{ flex-wrap: wrap; }}
      .honeycombBrimControl {{ flex-wrap: wrap; }}
      .honeycombBrimControl .honeycombBrimSettings {{ grid-template-columns: repeat(2, max-content); }}
      .panel {{ padding: var(--space-4); }}
      .bandGrid {{ grid-template-columns: 1fr; }}
      .inputBand .bandGrid {{ grid-template-columns: 1fr; }}
      .inputBand .surfaceMappingRow {{ grid-template-columns: 1fr; }}
      .span-2, .span-3, .span-4, .span-5, .span-6, .span-8, .span-9, .span-12,
      .inputBand .bandGrid > .fieldGroup,
      .inputBand .fiberNotice,
      .inputBand .layerAdvanced,
      .kernelBand > .bandGrid > .span-3,
      .kernelBand > .bandGrid > .span-4 {{ grid-column: auto; }}
      .sectionTitleRow {{ align-items: flex-start; flex-direction: column; gap: var(--space-1); }}
      .sectionTitleRow .fiberNotice {{ text-align: left; }}
      .grid {{ grid-template-columns: 1fr; }}
      .curveFields {{ grid-template-columns: 1fr; }}
      .processCoreSettings .prusaSettingsGrid {{
        grid-template-columns: 1fr;
      }}
      h1 {{ font-size: 18px; }}
      .preview {{ height: 380px; min-height: 340px; }}
    }}

    /* ===== 主工作站现代布局优化层 ===== */
    html, body {{
      overflow-x: clip;
      background: #f1f5f9;
    }}
    .appHeader {{
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }}
    .appHeaderInner {{
      width: min(1540px, calc(100% - 40px));
      padding: 12px 0 10px;
      grid-template-columns: minmax(215px, 260px) minmax(0, 1fr);
      gap: 16px;
      align-items: center;
    }}
    .brandBlock {{
      padding-top: 0;
    }}
    h1 {{
      font-size: 18px;
      letter-spacing: -0.01em;
    }}
    .coreRuntime {{
      margin-top: 4px;
      font-size: 11.5px;
    }}
    .downloadActions {{
      display: inline-flex;
      flex-wrap: wrap;
      margin-top: 0;
      gap: 6px;
    }}
    .brandActions {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin-top: 8px;
    }}
    .download {{
      margin-top: 0;
      min-height: 31px;
      padding: 4px 10px;
      font-size: 12px;
    }}
    .appHeader .surfaceWorkspace {{
      gap: 8px;
    }}
    .appHeader .surfaceToolGroups {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      align-items: stretch;
      gap: 8px 10px;
    }}
    .appHeader .surfaceToolGroup {{
      min-width: 0;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      padding: 6px 10px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #f8fafc;
    }}
    .appHeader .surfaceToolGroup[aria-label="文件预览与检查"] {{
      min-width: 0;
    }}
    .appHeader .surfaceToolGroupLabel {{
      margin-bottom: 1px;
      font-size: 11px;
      color: #475569;
    }}
    .appHeader .surfaceToolButton {{
      min-height: 31px;
      height: 31px;
      padding: 4px 10px;
      font-size: 12.5px;
      line-height: 21px;
      transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
    }}
    .coreWarmup {{
      padding: 5px 10px;
      border-radius: 6px;
      border-color: #e2e8f0;
      background: #f8fafc;
      font-size: 12px;
    }}
    .coreWarmup[data-state="ready"] {{
      color: var(--ok);
      border-color: #cbe7d7;
      background: #f2fbf6;
    }}
    .coreWarmup[data-state="error"] {{
      color: var(--error);
      border-color: #f4c7c3;
      background: #fef3f2;
    }}
    .surfaceContext {{
      width: min(1540px, calc(100% - 40px));
      margin: 0 auto 10px;
      padding: 7px 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #f8fafc;
      grid-template-columns: minmax(200px, 1fr) auto;
      gap: 8px 14px;
    }}
    .honeycombStrategyControls {{
      flex-wrap: wrap;
      gap: 8px 12px;
      justify-content: flex-end;
    }}
    .honeycombBrimControl {{
      flex-wrap: wrap;
      gap: 6px 10px;
    }}
    .honeycombBrimSettings {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px 10px;
    }}
    .honeycombBrimSettings input:not([type="checkbox"]),
    .honeycombBrimSettings select {{
      width: 60px;
      min-height: 28px;
      height: 28px;
      padding: 2px 6px;
      font-size: 12px;
    }}
    .honeycombBrimSettings .fieldGroup:nth-child(2) select {{
      width: 92px;
    }}
    main {{
      width: min(1540px, calc(100% - 40px));
      max-width: none;
      margin: 0 auto;
      padding: 14px 0 28px;
      gap: 14px;
    }}
    .resultsColumn {{
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #ffffff;
      padding: 14px 16px 16px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }}
    .resultsColumn .summary {{
      gap: 10px;
    }}
    .resultsColumn .metric {{
      padding: 9px 14px;
      border-color: #e2e8f0;
      border-radius: 8px;
      background: #f8fafc;
    }}
    .resultsColumn .metric span {{
      font-size: 11.5px;
      font-weight: 600;
    }}
    .resultsColumn .metric strong {{
      margin-top: 4px;
      font-size: 18px;
      line-height: 1.25;
    }}
    .resultsColumn .viewerControls {{
      margin-top: 10px;
      padding: 10px 14px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #f8fafc;
      grid-template-columns: minmax(0, 1fr) minmax(300px, 370px);
      gap: 14px;
      align-items: center;
    }}
    .resultsColumn .viewerStack {{
      grid-template-rows: auto;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      align-items: center;
    }}
    .resultsColumn .viewerStack > div {{
      min-height: 0;
    }}
    .resultsColumn .viewerControls label {{
      margin: 0 0 3px;
      font-size: 12px;
      font-weight: 600;
      color: #475569;
    }}
    .resultsColumn .rangeRow {{
      gap: 8px;
    }}
    .resultsColumn .rangeRow output {{
      min-width: 42px;
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    .resultsColumn .pathPlaybackControls {{
      min-height: 44px;
      height: auto;
      padding: 7px 10px;
      border-color: #dce3ea;
      background: #ffffff;
    }}
    .resultsColumn .legend {{
      margin-top: 10px;
      padding: 7px 10px;
      border: 1px solid #e8edf3;
      border-radius: 8px;
      background: #fbfcfd;
      gap: 5px 10px;
      font-size: 12px;
    }}
    .resultsColumn .legendItem {{
      padding: 2px 6px;
      border-radius: 5px;
      transition: background-color 120ms ease;
    }}
    .resultsColumn .legendItem:hover {{
      background: #eef4fa;
    }}
    .resultsColumn .viewOptions {{
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid #e8edf3;
      gap: 6px 14px;
      font-size: 12px;
    }}
    #printSizeLabel {{
      margin-left: auto;
      padding: 2px 10px;
      border: 1px solid #e2e8f0;
      border-radius: 999px;
      background: #f8fafc;
      color: var(--ink);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    .resultsColumn .preview {{
      margin-top: 10px;
      height: min(44vh, 395px);
      min-height: 310px;
      border-color: #dce3ea;
      border-radius: 8px;
      background-color: #fafcfe;
      background-image: radial-gradient(#dbe3ec 1px, transparent 1px);
      background-size: 20px 20px;
      box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.03);
    }}
    .resultsColumn .preview.hasPreview {{
      background-color: #ffffff;
      background-image: none;
    }}
    .previewEmptyHint {{
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 24px;
      text-align: center;
      color: #64748b;
      font-size: 13px;
      pointer-events: none;
    }}
    .previewEmptyHint strong {{
      color: #334155;
      font-size: 14px;
      font-weight: 650;
    }}
    .preview.hasPreview .previewEmptyHint {{
      display: none;
    }}
    .panel {{
      padding: 14px 18px;
      border-radius: 10px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }}
    .slicerDisclosure {{
      margin-top: 0;
      padding-top: 0;
      border-top: 0;
    }}
    .slicerDisclosure > summary {{
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 4px 2px;
      font-size: 15px;
      font-weight: 700;
      color: var(--ink);
      list-style: none;
    }}
    .slicerDisclosure > summary::-webkit-details-marker {{
      display: none;
    }}
    .slicerDisclosure > summary::before {{
      content: "▸";
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 20px;
      height: 20px;
      border-radius: 5px;
      background: #eef4fa;
      color: var(--accent-dark);
      font-size: 12px;
      transition: transform 140ms ease;
    }}
    .slicerDisclosure[open] > summary::before {{
      transform: rotate(90deg);
    }}
    .slicerDisclosure[open] > summary {{
      margin-bottom: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid #e8edf3;
    }}
    .slicerKernelBadge {{
      margin-left: auto;
      padding: 2px 9px;
      border: 1px solid #d4e3f3;
      border-radius: 999px;
      background: #f0f7ff;
      color: var(--accent-dark);
      font-size: 11.5px;
      font-weight: 600;
    }}
    .slicerDisclosure > h2 {{
      display: none;
    }}
    #sliceForm {{
      gap: 12px;
    }}
    .formSection {{
      padding: 12px 14px;
      border-color: #e2e8f0;
      background: #f8fafc;
    }}
    .formSection h3 {{
      margin: 0 0 8px;
      padding-bottom: 6px;
      border-bottom: 1px solid #e8edf3;
      font-size: 13px;
      color: #1e293b;
    }}
    .sectionTitleRow {{
      margin-bottom: 8px;
      padding-bottom: 6px;
      border-bottom: 1px solid #e8edf3;
    }}
    .sectionTitleRow h3 {{
      margin: 0;
      padding: 0;
      border: 0;
    }}
    select {{
      text-overflow: ellipsis;
      white-space: nowrap;
      overflow: hidden;
    }}
    .inputBand .surfaceMappingRow {{
      grid-template-columns: minmax(260px, 1.5fr) 160px;
      gap: 10px;
      align-items: end;
    }}
    .prusaToggleStrip {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 18px;
      margin-top: 10px;
      padding: 8px 12px;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      background: #ffffff;
    }}
    .prusaToggleStrip .prusaFeatureToggle {{
      min-height: 26px;
      margin-top: 0;
    }}
    .prusaToggleStrip > .checkboxLabel {{
      margin: 0;
    }}
    .prusaFeatureToggle {{
      min-height: 30px;
      margin-top: 8px;
    }}
    .prusaSubSettings {{
      margin-top: 6px;
      padding: 10px 12px;
      border-color: #dfe6ed;
      background: #ffffff;
    }}
    .prusaSubSettings .fieldGroupWide {{
      grid-column: 1 / -1;
    }}
    #prusaRaftSettings {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 12px;
    }}
    #prusaNativeSettings > .prusaSettingsGrid,
    #prusaStlBrimSettings,
    #prusaSkirtSettings {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 12px;
    }}
    #pyslmNativeSettings:not([hidden]) {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px 14px;
      align-items: end;
    }}
    #pyslmNativeSettings > h3,
    #pyslmNativeSettings > details,
    #pyslmNativeSettings > .prusaToggleStrip {{
      grid-column: 1 / -1;
    }}
    #pyslmNativeSettings > .grid {{
      margin-top: 0;
      align-items: end;
    }}
    #pyslmPatternSettings .grid {{
      margin-top: 6px;
    }}
    /* 弹窗统一治理：零横向滚动、均匀分栏、无裁切 */
    .advancedPopup {{
      border-color: #cbd5e1;
      border-radius: 10px;
      box-shadow: 0 18px 44px rgba(15, 23, 42, 0.22);
    }}
    .advancedPopup:not(.coreAdvancedPopup) {{
      height: auto !important;
      max-height: min(84vh, 720px);
    }}
    .advancedPopupHeader {{
      padding: 10px 16px;
      border-bottom-color: #e2e8f0;
      background: #f8fafc;
    }}
    .advancedPopupBody {{
      overflow-x: hidden;
      overflow-y: auto;
      padding: 14px 16px;
    }}
    .advancedPopup:not(.coreAdvancedPopup) .prusaSettingsGrid {{
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px 14px;
      align-items: end;
    }}
    .advancedPopup:not(.coreAdvancedPopup) .compactOptions {{
      height: var(--control-height);
      min-height: var(--control-height);
      align-self: end;
    }}
    .advancedPopup.coreAdvancedPopup {{
      max-height: calc(100vh - 28px);
      overflow: hidden;
    }}
    .coreAdvancedPopup .advancedPopupBody {{
      max-height: calc(100vh - 88px);
      overflow-x: hidden;
      overflow-y: auto;
      padding: 12px 16px 16px;
    }}
    .coreAdvancedPopup .notice {{
      margin: 0 0 8px;
      font-size: 12px;
      line-height: 1.45;
    }}
    .coreAdvancedPopup .prusaSettingsGrid {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 12px;
      align-items: end;
    }}
    .coreAdvancedPopup .coreMaterialColumns {{
      grid-template-columns: 1fr;
      gap: 10px;
      align-items: start;
    }}
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      padding: 10px 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #f8fafc;
      column-gap: 12px;
      row-gap: 8px;
    }}
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup + .prusaAdvancedGroup {{
      padding-left: 12px;
      border-left: 1px solid #e2e8f0;
    }}
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(1) .prusaSettingsGrid,
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(4) .prusaSettingsGrid,
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(5) .prusaSettingsGrid {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }}
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(2) .prusaSettingsGrid,
    .coreAdvancedPopup .coreMaterialColumns > .prusaAdvancedGroup > .coreParameterSubgroup:nth-of-type(3) .prusaSettingsGrid {{
      grid-template-columns: 1fr;
    }}
    .coreAdvancedPopup .advancedPopupBody > .prusaAdvancedGroup {{
      margin-top: 10px;
      padding: 10px 12px;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      background: #fbfcfd;
    }}
    .coreAdvancedPopup .prusaAdvancedGroup h4 {{
      margin: 0 0 6px;
      font-size: 13px;
      color: #0f172a;
    }}
    .coreAdvancedPopup .coreTravelPanel {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px 12px;
    }}
    .coreAdvancedPopup .coreTravelPanel > .coreParameterSubgroup:nth-of-type(3) .prusaSettingsGrid {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }}
    .coreAdvancedPopup .fieldGroup label {{
      font-size: 12px;
      white-space: normal;
      overflow-wrap: anywhere;
      line-height: 1.3;
    }}
    .coreAdvancedPopup .compactOptions {{
      height: auto;
      min-height: 34px;
      align-self: end;
      padding: 4px 0;
    }}
    .fieldHint {{
      display: flex;
      align-items: center;
      height: 34px;
      padding: 0 10px;
      border: 1px dashed #cbd5e1;
      border-radius: var(--radius-sm);
      background: #f1f5f9;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }}
    @media (max-width: 1180px) {{
      .appHeaderInner {{
        grid-template-columns: 1fr;
      }}
      .appHeader .surfaceToolGroups {{
        grid-template-columns: 1fr;
      }}
      .resultsColumn .viewerControls {{
        grid-template-columns: 1fr;
      }}
      #pyslmNativeSettings:not([hidden]) {{
        grid-template-columns: 1fr;
      }}
      .coreAdvancedPopup .prusaSettingsGrid,
      .coreAdvancedPopup .coreTravelPanel > .coreParameterSubgroup:nth-of-type(3) .prusaSettingsGrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}
    @media (max-width: 820px) {{
      main {{
        width: calc(100% - 28px);
        padding: 12px 0 24px;
      }}
      .resultsColumn .viewerStack {{
        grid-template-columns: 1fr;
      }}
      #prusaRaftSettings,
      #prusaNativeSettings > .prusaSettingsGrid,
      #prusaStlBrimSettings,
      #prusaSkirtSettings,
      .advancedPopup:not(.coreAdvancedPopup) .prusaSettingsGrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .coreAdvancedPopup .coreMaterialColumns {{
        grid-template-columns: 1fr;
      }}
      .coreAdvancedPopup .coreTravelPanel {{
        grid-template-columns: 1fr;
      }}
    }}

    /* ===== 主界面双栏方形预览与强迫症对齐精修层 ===== */
    [hidden],
    [data-raft-hidden="true"],
    #prusaRaftSettings,
    #coreProcessSettings {{
      display: none !important;
    }}
    :root {{
      --workspace-width: calc(100% - 32px);
      --header-title-size: clamp(18px, 1.18vw, 22px);
      --card-border: #d5dde6;
      --subcard-border: #e2e8f0;
      --card-radius: 10px;
      --subcard-radius: 8px;
      --card-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.02);
      --input-height: clamp(32px, 3.1vh, 42px);
    }}
    body {{
      background: #eef2f6;
      color: var(--ink);
    }}
    @media (min-width: 1025px) and (min-height: 920px) {{
      html, body {{
        height: 100vh;
        margin: 0;
        overflow: hidden;
      }}
      body {{
        display: flex;
        flex-direction: column;
      }}
      .appHeader {{
        flex: 0 0 auto;
      }}
      main {{
        flex: 1 1 auto;
        min-height: 0;
        overflow: hidden;
      }}
    }}
    .appHeader {{
      border-bottom: 1px solid var(--card-border);
      background: #ffffff;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    .appHeaderInner {{
      width: var(--workspace-width);
      padding: clamp(9px, 1vh, 13px) 0;
      display: flex;
      flex-direction: row;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 18px;
    }}
    .brandBlock {{
      display: flex;
      flex-direction: row;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px 14px;
      padding: 0;
      flex: 0 1 auto;
      min-width: 0;
    }}
    .brandBlock h1 {{
      margin: 0;
      font-size: var(--header-title-size);
      font-weight: 700;
      line-height: 1.25;
      letter-spacing: -0.01em;
      color: #0f172a;
      white-space: nowrap;
    }}
    .downloadActions {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-top: 0;
    }}
    .downloadActions .download {{
      min-height: 30px;
      padding: 0 11px;
      font-size: 12.5px;
    }}
    .headerRightCluster {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: flex-end;
      gap: 8px 12px;
      flex: 0 1 auto;
      min-width: 0;
      margin-left: auto;
    }}
    .headerRuntime {{
      min-width: 0;
      flex: 0 0 auto;
      display: flex;
      flex-direction: row;
      align-items: center;
      gap: 8px;
    }}
    .headerToolbar {{
      display: inline-flex;
      flex-wrap: nowrap;
      align-items: center;
      gap: 8px 10px;
      width: auto;
    }}
    .appHeader .surfaceToolGroups {{
      display: inline-flex;
      flex-wrap: nowrap;
      align-items: center;
      justify-content: flex-start;
      gap: 8px;
      flex: 0 0 auto;
      min-width: 0;
    }}
    .appHeader .surfaceToolGroup {{
      flex: 0 0 auto;
      display: inline-flex;
      flex-wrap: nowrap;
      align-items: center;
      gap: 6px;
      padding: 0;
      border: 0;
      background: transparent;
    }}
    .appHeader .surfaceToolButton {{
      min-height: 40px;
      height: 40px;
      padding: 0 16px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: var(--header-title-size);
      font-weight: 700;
      line-height: 1;
      letter-spacing: -0.01em;
      white-space: nowrap;
      border-radius: 7px;
    }}
    .topPrimaryActions {{
      flex: 0 0 auto;
      margin-left: 0;
      padding-bottom: 0;
    }}
    .topPrimaryActions .exportActionRow {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: nowrap;
      width: auto;
    }}
    .topPrimaryActions .surfaceToolButton,
    .topPrimaryActions .downloadTopBtn {{
      min-height: 40px;
      height: 40px;
      padding: 0 16px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: var(--header-title-size);
      font-weight: 700;
      line-height: 1;
      letter-spacing: -0.01em;
      border-radius: 7px;
      white-space: nowrap;
      text-decoration: none;
    }}
    .topPrimaryActions #coreProcessSettingsTopButton {{
      border: 1px solid #9db4ca;
      background: #ffffff;
      color: #1e293b;
    }}
    .topPrimaryActions #coreProcessSettingsTopButton:hover {{
      border-color: var(--accent);
      background: #f0f6fc;
      color: var(--accent-dark);
    }}
    .topPrimaryActions .downloadTopBtn {{
      border: 1px solid #cbd5e1;
      background: #f1f5f9;
      color: #94a3b8;
      cursor: not-allowed;
      pointer-events: none;
      transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease, box-shadow 120ms ease;
    }}
    .topPrimaryActions .downloadTopBtn.isReady {{
      border-color: var(--accent);
      background: var(--accent);
      color: #ffffff;
      cursor: pointer;
      pointer-events: auto;
      box-shadow: 0 1px 2px rgba(11, 107, 203, 0.22);
    }}
    .topPrimaryActions .downloadTopBtn.isReady:hover {{
      border-color: var(--accent-dark);
      background: var(--accent-dark);
      color: #ffffff;
      box-shadow: 0 2px 6px rgba(8, 79, 150, 0.28);
    }}
    .appHeader input[type="checkbox"] {{
      width: 15px;
      height: 15px;
      min-height: 15px;
    }}
    .coreWarmup {{
      flex: 0 0 auto;
      width: auto;
      min-height: 28px;
      height: 28px;
      margin-left: 4px;
      padding: 0 10px;
      gap: 7px;
      border: 1px solid #e2e8f0;
      border-radius: 999px;
      background: #f8fafc;
      font-size: 12.5px;
      font-weight: 600;
      line-height: 1;
      display: inline-flex;
      align-items: center;
      white-space: nowrap;
      color: #334155;
    }}
    .coreWarmup::before {{
      content: "";
      flex: 0 0 9px;
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #dc2626;
      box-shadow: 0 0 0 2px rgba(220, 38, 38, 0.16);
    }}
    .coreWarmup[data-state="ready"] {{
      border-color: #bbf7d0;
      background: #f0fdf4;
      color: #15803d;
    }}
    .coreWarmup[data-state="ready"]::before {{
      background: #16a34a;
      box-shadow: 0 0 0 2px rgba(22, 163, 74, 0.18);
    }}
    .coreWarmup[data-state="starting"],
    .coreWarmup[data-state="warming"],
    .coreWarmup[data-state="idle"],
    .coreWarmup[data-state="error"] {{
      border-color: #fecaca;
      background: #fef2f2;
      color: #b91c1c;
    }}
    .coreWarmup progress,
    .coreWarmupValue {{
      display: none !important;
    }}
    .exportProgressWrap {{
      width: var(--workspace-width);
      margin: 0 auto;
    }}
    .exportProgressWrap .exportProgress {{
      margin: 0 0 8px;
      padding: 8px 14px;
      font-size: 12.5px;
      border-radius: 8px;
    }}
    .surfaceContext {{
      width: var(--workspace-width);
      margin: 0 auto 8px;
      padding: 6px 14px;
      border: 1px solid var(--subcard-border);
      border-radius: var(--subcard-radius);
      background: #f8fafc;
      display: flex;
      align-items: center;
      gap: 8px 14px;
      min-height: 0;
    }}
    .surfaceContext:not(:has(.headerStatus:not(:empty))):not(:has(.surfaceCollisionResult:not(:empty))):not(:has(#clearConformalSpecButton:not([hidden]))) {{
      display: none;
    }}
    .surfaceContextText {{
      display: flex;
      flex-direction: row;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px 14px;
      width: 100%;
    }}
    .headerStatus {{
      min-height: 0;
      font-size: clamp(12.5px, 1.08vh, 14px);
      line-height: 1.35;
      white-space: normal;
      overflow-wrap: anywhere;
    }}
    .headerStatus:empty {{
      display: none;
    }}
    .surfaceCollisionResult {{
      min-height: 0;
      font-size: clamp(12.5px, 1.08vh, 14px);
      line-height: 1.35;
    }}
    .surfaceCollisionResult:empty {{
      display: none;
    }}
    .honeycombStrategyControls {{
      display: flex;
      align-items: center;
      justify-content: flex-end;
      flex-wrap: wrap;
      gap: 8px 16px;
    }}
    .fiberStrategyToggle {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
      min-height: clamp(32px, 3vh, 38px);
      height: clamp(32px, 3vh, 38px);
      margin: 0;
      padding: 0;
      border: 0;
    }}
    .fiberStrategyToggle label {{
      min-height: clamp(32px, 3vh, 38px);
      height: clamp(32px, 3vh, 38px);
      display: inline-flex;
      align-items: center;
      gap: 7px;
      margin: 0;
      padding: 0;
      line-height: 1;
      font-size: clamp(12.5px, 1.08vh, 14px);
      vertical-align: middle;
    }}
    .honeycombBrimControl {{
      padding-left: 16px;
      border-left: 1px solid #cbd5e1;
      gap: 10px 12px;
    }}
    .honeycombBrimSettings {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 12px;
      height: auto;
    }}
    .honeycombBrimSettings .fieldGroup {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      min-height: clamp(32px, 3vh, 38px);
      height: clamp(32px, 3vh, 38px);
    }}
    .honeycombBrimSettings .fieldGroup > label {{
      display: inline-flex;
      align-items: center;
      height: clamp(32px, 3vh, 38px);
      margin: 0;
      padding: 0;
      font-size: clamp(12.5px, 1.05vh, 13.5px);
      font-weight: 600;
      line-height: 1;
      color: #475569;
      white-space: nowrap;
    }}
    .honeycombBrimSettings input:not([type="checkbox"]),
    .honeycombBrimSettings select {{
      width: 72px;
      height: clamp(30px, 2.9vh, 36px);
      min-height: clamp(30px, 2.9vh, 36px);
      padding: 0 8px;
      font-size: clamp(12.5px, 1.08vh, 14px);
      line-height: normal;
      vertical-align: middle;
    }}
    .honeycombBrimSettings .fieldGroup:nth-child(2) select {{
      width: 112px;
    }}
    .honeycombBrimSettings .checkboxLabel {{
      min-height: clamp(32px, 3vh, 38px);
      height: clamp(32px, 3vh, 38px);
      margin: 0;
      font-size: clamp(12.5px, 1.08vh, 14px);
      font-weight: 600;
      line-height: 1;
    }}
    .tooltipLabel[data-tooltip] {{
      text-decoration-color: rgba(100, 116, 139, 0.45);
      text-underline-offset: 3px;
    }}

    /* 主工作区：全屏自适应铺满，左侧预览占约 2/3 横宽，右侧 Prusa 占约 1/3 */
    main {{
      width: var(--workspace-width);
      max-width: none;
      margin: 0 auto;
      padding: 12px 0 14px;
      display: grid;
      grid-template-columns: minmax(0, 1fr) clamp(680px, 34%, 860px);
      gap: 14px;
      align-items: stretch;
    }}
    .resultsColumn {{
      display: flex;
      flex-direction: column;
      gap: clamp(8px, 1vh, 11px);
      min-width: 0;
      min-height: 0;
      padding: clamp(12px, 1.3vh, 16px) clamp(14px, 1.2vw, 18px);
      border: 1px solid var(--card-border);
      border-radius: var(--card-radius);
      background: #ffffff;
      box-shadow: var(--card-shadow);
      overflow: hidden;
    }}
    .resultsColumn .summary {{
      display: grid;
      grid-template-columns: 64px minmax(0, 1.15fr) minmax(0, 0.9fr) minmax(0, 1.15fr) minmax(0, 0.78fr) minmax(0, 0.85fr);
      gap: 9px;
    }}
    .resultsColumn .metric.usageMetric {{
      border-color: #d6e4f2;
      background: #f4f8fc;
    }}
    .resultsColumn .metric.usageMetric span {{
      color: #0b5cad;
    }}
    .resultsColumn .metric.usageMetric[data-source="estimate"] {{
      border-color: #e6dfd1;
      background: #fcfaf5;
    }}
    .resultsColumn .metric.usageMetric[data-source="estimate"] span {{
      color: #9a5b00;
    }}
    .resultsColumn .metric {{
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      justify-content: center;
      gap: 2px;
      min-height: 46px;
      padding: 6px 11px;
      border: 1px solid var(--subcard-border);
      border-radius: 7px;
      background: #f8fafc;
      min-width: 0;
    }}
    .resultsColumn .metric span {{
      flex: 0 0 auto;
      display: block;
      font-size: clamp(11px, 0.98vh, 12.5px);
      font-weight: 600;
      line-height: 1.2;
      color: #64748b;
    }}
    .resultsColumn .metric strong {{
      flex: 0 0 auto;
      width: 100%;
      min-width: 0;
      display: block;
      margin-top: 0;
      text-align: left;
      font-size: clamp(13.5px, 1.2vh, 15.5px);
      font-weight: 700;
      line-height: 1.25;
      color: #0f172a;
    }}
    .resultsColumn .viewerControls {{
      margin-top: 0;
      padding: 8px 13px;
      border: 1px solid var(--subcard-border);
      border-radius: 7px;
      background: #f8fafc;
      display: grid;
      grid-template-columns: 1fr;
      gap: 7px;
      align-items: center;
    }}
    .resultsColumn .viewerStack {{
      display: grid;
      grid-template-columns: minmax(0, 1.28fr) minmax(0, 0.92fr);
      gap: 16px;
      align-items: start;
    }}
    .resultsColumn .viewerControls label {{
      margin: 0 0 3px;
      font-size: clamp(11.5px, 1vh, 12.5px);
      font-weight: 600;
      line-height: 1.2;
      color: #475569;
    }}
    .resultsColumn .rangeRow {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 8px;
      align-items: center;
      min-height: 18px;
    }}
    .resultsColumn .rangeRow input {{
      width: 100%;
      height: 16px;
      margin: 0;
      accent-color: var(--accent);
    }}
    .resultsColumn .rangeRow output {{
      min-width: 24px;
      text-align: right;
      font-size: clamp(11.5px, 1vh, 12.5px);
      line-height: 1.2;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
      color: #475569;
    }}
    .resultsColumn .layerHeights {{
      margin-top: 4px;
      font-size: 11.5px;
      line-height: 1.3;
      gap: 2px 10px;
    }}
    .resultsColumn .pathPlaybackControls {{
      grid-column: 1 / -1;
      min-height: 38px;
      height: 38px;
      padding: 0 12px;
      border: 1px solid #dce3ea;
      border-radius: 6px;
      background: #ffffff;
    }}
    .resultsColumn .pathPlaybackControls button {{
      min-height: 28px;
      height: 28px;
      padding: 0 12px;
      font-size: 12.5px;
    }}
    .resultsColumn .pathPlaybackControls label,
    .resultsColumn .pathPlaybackControls output {{
      font-size: 12px;
    }}
    .resultsColumn .legend {{
      margin-top: 0;
      padding: 7px 11px;
      border: 1px solid #e6ebf1;
      border-radius: 7px;
      background: #fbfcfd;
      display: flex;
      flex-wrap: wrap;
      gap: 4px 12px;
      align-items: center;
      font-size: clamp(11.5px, 1vh, 12.5px);
      line-height: 1.25;
    }}
    .resultsColumn .legendRefRow {{
      flex: 1 0 100%;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px 12px;
      padding-top: 4px;
      border-top: 1px dashed #e2e8f0;
    }}
    @media (min-width: 1700px) {{
      .resultsColumn .legendRefRow {{
        flex: 0 0 auto;
        padding-top: 0;
        padding-left: 12px;
        border-top: 0;
        border-left: 1px dashed #cbd5e1;
      }}
    }}
    .resultsColumn .legendItem {{
      padding: 1px 2px;
      gap: 5px;
      border-radius: 4px;
      color: #475569;
    }}
    .resultsColumn .swatch {{
      width: 14px;
      height: 3px;
    }}
    .resultsColumn .fiberCutSwatch {{
      width: 10px;
      height: 10px;
    }}
    .resultsColumn .originSwatch,
    .resultsColumn .partOriginSwatch {{
      width: 9px;
      height: 9px;
    }}
    .endpointSwatchPair {{
      display: inline-flex;
      align-items: center;
      gap: 3px;
    }}
    .endpointStartSwatch,
    .endpointEndSwatch {{
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      border: 1px solid #ffffff;
      box-shadow: 0 0 0 1px rgba(15, 23, 42, 0.16);
    }}
    .endpointStartSwatch {{
      background: #16a34a;
    }}
    .endpointEndSwatch {{
      background: #dc2626;
    }}
    .resultsColumn .viewOptions {{
      margin-top: 0;
      padding: 1px 2px 0;
      border-top: 0;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px 12px;
      font-size: clamp(11.5px, 1vh, 12.5px);
      line-height: 1.25;
      color: #475569;
    }}
    .resultsColumn .viewOptions label {{
      gap: 5px;
      color: #475569;
      white-space: nowrap;
    }}
    .resultsColumn .extrusionColorLegend {{
      font-size: 11.5px;
      gap: 5px;
    }}
    .resultsColumn .extrusionColorRamp {{
      width: 68px;
      height: 7px;
    }}
    #printSizeLabel {{
      margin-left: auto;
      padding: 3px 10px;
      border: 1px solid var(--subcard-border);
      border-radius: 999px;
      background: #f8fafc;
      color: #334155;
      font-size: clamp(11.5px, 1vh, 12.5px);
      font-weight: 600;
      line-height: 1.35;
    }}
    .resultsColumn .preview {{
      margin: 0;
      width: 100%;
      flex: 1 1 auto;
      height: auto;
      min-height: 440px;
      max-width: none;
      max-height: none;
      aspect-ratio: auto;
      border: 1px solid #d8e0e8;
      border-radius: var(--subcard-radius);
      background-color: #fafcfe;
      background-image: radial-gradient(#d8e0e8 1px, transparent 1px);
      background-size: 20px 20px;
      box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.03);
    }}
    .previewEmptyHint {{
      gap: 5px;
      padding: 20px;
      font-size: 12.5px;
    }}
    .previewEmptyHint strong {{
      font-size: 13.5px;
      color: #334155;
    }}
    .previewEmptyHint span {{
      color: #64748b;
    }}

    /* 右侧列：严格与左侧预览列等高，容纳双下拉卡片（Prusa + 蜂窝共形设计） */
    .slicerColumn {{
      position: relative;
      min-width: 0;
      min-height: 0;
    }}
    .slicerColumnInner {{
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      gap: 12px;
      min-width: 0;
      min-height: 0;
      overflow-y: auto;
      overflow-x: hidden;
      padding-right: 1px;
      scrollbar-width: thin;
      scrollbar-color: #cbd5e1 transparent;
    }}
    .slicerColumnInner::-webkit-scrollbar {{
      width: 6px;
    }}
    .slicerColumnInner::-webkit-scrollbar-thumb {{
      border-radius: 999px;
      background: #cbd5e1;
    }}
    .slicerCard {{
      flex: 0 0 auto;
      min-height: 0;
      display: flex;
      flex-direction: column;
      padding: clamp(12px, 1.4vh, 18px) clamp(15px, 1.4vw, 22px);
      border: 1px solid var(--card-border);
      border-radius: var(--card-radius);
      background: #ffffff;
      box-shadow: var(--card-shadow);
      overflow: hidden;
    }}
    .slicerCard:has(.slicerDisclosure[open]) {{
      flex: 0 0 auto;
    }}
    .slicerCard .slicerDisclosure[open]::details-content {{
      flex: 1 1 auto;
      display: flex;
      flex-direction: column;
      min-height: 0;
    }}
    /* 仅展开 Prusa（蜂窝收起）时按等比例调整控件高度与内距，严丝合缝填满而不制造块间大空白 */
    @media (min-width: 1025px) and (min-height: 920px) {{
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) > .slicerCard:has(#slicerDisclosure[open]) {{
        flex: 1 0 auto;
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm {{
        flex: 1 0 auto;
        gap: clamp(10px, 1.1vh, 16px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm > .inputBand {{
        flex: 0.38 0 auto;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: clamp(12px, 1.35vh, 20px) clamp(15px, 1.4vw, 22px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm > .kernelBand {{
        flex: 0.62 0 auto;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        padding: clamp(12px, 1.35vh, 20px) clamp(15px, 1.4vw, 22px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .formSection h3 {{
        margin-bottom: clamp(8px, 1vh, 14px);
        padding-bottom: clamp(6px, 0.7vh, 10px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm label {{
        margin-bottom: clamp(4px, 0.55vh, 7px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm input:not([type="checkbox"]):not([type="range"]),
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm select {{
        height: clamp(32px, 2.95vh, 42px);
        min-height: clamp(32px, 2.95vh, 42px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm input[type="file"] {{
        line-height: calc(clamp(32px, 2.95vh, 42px) - 2px) !important;
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .kernelBand .kernelTopGrid .compactOptions {{
        height: clamp(32px, 2.95vh, 42px);
        min-height: clamp(32px, 2.95vh, 42px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .inputBand .fileRowGrid,
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .inputBand .paramRowGrid,
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .kernelBand .kernelTopGrid,
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm #prusaNativeSettings > .prusaSettingsGrid {{
        gap: clamp(9px, 1.05vh, 16px) clamp(11px, 1vw, 18px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .inputBand .paramRowGrid {{
        margin-top: clamp(10px, 1.2vh, 17px);
        padding-top: clamp(10px, 1.2vh, 17px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .kernelBand > #prusaNativeSettings:not([hidden]) {{
        margin-top: clamp(9px, 1.1vh, 16px);
        flex: 1 0 auto;
        display: flex;
        flex-direction: column;
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .prusaToggleStrip {{
        flex: 1 0 auto;
        gap: clamp(8px, 0.95vh, 14px) clamp(11px, 1vw, 18px);
        margin-top: clamp(9px, 1.1vh, 16px);
        margin-bottom: clamp(9px, 1.1vh, 16px);
        align-content: stretch;
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .prusaToggleStrip .prusaFeatureToggle {{
        min-height: clamp(50px, 4.9vh, 76px);
        padding: clamp(9px, 1.05vh, 15px) clamp(12px, 1.05vw, 18px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .prusaUtilityRow {{
        margin-top: 0;
        padding-top: clamp(9px, 1.05vh, 14px);
        gap: clamp(8px, 0.95vh, 12px) 12px;
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .prusaUtilityRow > #prusaStlBrimSettings,
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .prusaUtilityRow > #prusaSupportSettings {{
        padding: clamp(10px, 1.1vh, 14px) 14px;
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .drawerFooterActions {{
        flex: 0 0 auto;
        padding-top: clamp(10px, 1.15vh, 15px);
      }}
      .slicerColumnInner:has(#slicerDisclosure[open]):not(:has(#honeycombDisclosure[open])) #sliceForm .drawerFooterActions .drawerPrimaryBtn {{
        min-width: 170px;
        height: clamp(40px, 3.15vh, 46px);
        min-height: clamp(40px, 3.15vh, 46px);
        font-size: 14.5px;
      }}
    }}
    .slicerCard .slicerDisclosure {{
      display: flex;
      flex-direction: column;
      flex: 1 1 auto;
      min-height: 0;
      margin-top: 0;
      padding-top: 0;
      border-top: 0;
    }}
    .slicerCard .slicerDisclosure > summary {{
      flex: 0 0 auto;
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 0;
      min-height: 28px;
      font-size: clamp(15px, 1.4vh, 17px);
      font-weight: 700;
      line-height: 1.3;
      color: #0f172a;
      cursor: pointer;
    }}
    .slicerCard .slicerDisclosure[open] > summary {{
      margin-bottom: clamp(10px, 1.2vh, 14px);
      padding-bottom: clamp(8px, 0.95vh, 11px);
      border-bottom: 1px solid #e6ebf1;
    }}
    .honeycombHeadingActions {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }}
    .sectionMiniBtn {{
      min-height: 26px;
      height: 26px;
      padding: 0 10px;
      border: 1px solid #c5d5e4;
      border-radius: 5px;
      background: #ffffff;
      color: #0b5cad;
      font-size: 11.5px;
      font-weight: 600;
      line-height: 1;
      white-space: nowrap;
      cursor: pointer;
    }}
    .sectionMiniBtn:hover {{
      border-color: var(--accent);
      background: #eef6ff;
    }}
    .honeycombGrid3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: clamp(9px, 1.1vh, 13px) clamp(10px, 0.9vw, 14px);
      align-items: end;
    }}
    .honeycombGrid4 {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: clamp(9px, 1.1vh, 13px) clamp(10px, 0.9vw, 14px);
      align-items: end;
    }}
    .honeycombGrid4 > .span2 {{
      grid-column: span 2;
    }}
    .honeycombCheckPill {{
      display: flex;
      align-items: center;
      height: var(--input-height);
      min-height: var(--input-height);
      padding: 0 11px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #ffffff;
      transition: border-color 0.14s ease, background-color 0.14s ease;
    }}
    .honeycombCheckPill.isActive {{
      border-color: #0b6bcb;
      background: #e8f3ff;
    }}
    .honeycombCheckPill.isActive .checkboxLabel {{
      color: #074a8c;
    }}
    .honeycombCheckPill .checkboxLabel {{
      margin: 0;
      font-size: clamp(12px, 1.08vh, 13px);
      font-weight: 600;
      color: #1e293b;
      white-space: nowrap;
    }}
    .honeycombSwitchRow {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr)) minmax(136px, 1.45fr);
      gap: clamp(9px, 1.1vh, 13px) clamp(10px, 0.9vw, 14px);
      align-items: end;
    }}
    .honeycombSectionDisabled {{
      opacity: 0.56;
    }}
    .honeycombSubRow {{
      margin-top: clamp(9px, 1.1vh, 13px);
    }}
    .honeycombAdvanced {{
      margin-top: clamp(9px, 1.1vh, 12px);
      padding-top: 8px;
      border-top: 1px dashed #d8e0e8;
    }}
    .honeycombAdvanced > summary {{
      cursor: pointer;
      font-size: 12px;
      font-weight: 650;
      color: #475569;
      user-select: none;
    }}
    .honeycombAdvanced[open] > summary {{
      margin-bottom: 8px;
    }}
    .honeycombEstimateBar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 12px;
      padding: 9px 12px;
      border: 1px solid #d6e4f2;
      border-radius: 7px;
      background: #f4f8fc;
      font-size: 12px;
      color: #1e293b;
    }}
    .honeycombEstimateValue {{
      font-variant-numeric: tabular-nums;
      font-weight: 650;
      color: #0f172a;
    }}
    .honeycombEstimateValue.error {{
      color: var(--error);
      font-weight: 600;
    }}
    .honeycombEstimateValue.warn {{
      color: #9a5b00;
      font-weight: 600;
    }}
    .honeycombEstimateBar.isWarn {{
      border-color: #e6dfd1;
      background: #fcfaf5;
    }}
    .honeycombOptionStack {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .honeycombOptionRow {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 10px;
    }}
    .honeycombOptionRow .honeycombCheckPill {{
      flex: 0 0 auto;
      height: 32px;
      min-height: 32px;
      padding: 0 11px;
    }}
    .honeycombOptionRow .fiberStrategyToggle {{
      display: inline-flex;
      align-items: center;
      height: 32px;
      min-height: 32px;
      margin: 0;
      padding: 0 11px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #ffffff;
    }}
    .honeycombOptionRow .fiberStrategyToggle label {{
      height: auto;
      min-height: 0;
      margin: 0;
      font-size: 12.5px;
      font-weight: 600;
      color: #1e293b;
      white-space: nowrap;
    }}
    .honeycombOptionRow .honeycombDebugBtn {{
      margin-left: auto;
      min-height: 32px;
      height: 32px;
      padding: 0 11px;
      font-size: 12px;
      border-radius: 6px;
    }}
    .honeycombOptionRow .honeycombDebugBtn[aria-pressed="true"] {{
      border-color: #93b8dc;
      background: #eff6ff;
      color: #0b5cad;
    }}
    .honeycombBrimInline {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 10px;
      align-items: end;
      padding: 9px 10px;
      border: 1px solid #dce4ec;
      border-radius: 6px;
      background: #ffffff;
    }}
    .honeycombBrimInline .fieldGroup {{
      display: flex;
      flex-direction: column;
      gap: 4px;
      min-height: 0;
      height: auto;
    }}
    .honeycombBrimInline .fieldGroup > label {{
      height: auto;
      margin: 0;
      font-size: 11.5px;
      font-weight: 600;
      color: #475569;
    }}
    .honeycombBrimInline input:not([type="checkbox"]),
    .honeycombBrimInline select {{
      width: 100%;
      height: 32px;
      min-height: 32px;
      padding: 0 8px;
      font-size: 12.5px;
    }}
    .honeycombBrimInline .checkboxLabel {{
      height: 32px;
      min-height: 32px;
      margin: 0;
      padding: 0 8px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #f8fafc;
      font-size: 12px;
      font-weight: 600;
      white-space: nowrap;
    }}
    .drawerFooterActions {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 14px;
      padding-top: clamp(9px, 1.1vh, 13px);
      border-top: 1px solid #e6ebf1;
    }}
    .drawerFooterActions .drawerPrimaryBtn {{
      flex: 0 0 auto;
      min-width: 154px;
      height: 40px;
      min-height: 40px;
      padding: 0 22px;
      border: 1px solid var(--accent);
      border-radius: 7px;
      background: var(--accent);
      color: #ffffff;
      font-size: 13.5px;
      font-weight: 700;
      letter-spacing: 0.01em;
      cursor: pointer;
      box-shadow: 0 1px 2px rgba(11, 107, 203, 0.22);
      transition: background-color 120ms ease, box-shadow 120ms ease;
    }}
    .drawerFooterActions .drawerPrimaryBtn:hover:not(:disabled) {{
      border-color: var(--accent-dark);
      background: var(--accent-dark);
      box-shadow: 0 2px 6px rgba(8, 79, 150, 0.28);
    }}
    .drawerFooterActions .drawerPrimaryBtn:disabled {{
      opacity: 0.5;
      cursor: not-allowed;
      box-shadow: none;
    }}
    .drawerFooterHint {{
      font-size: 12px;
      color: #64748b;
      line-height: 1.35;
    }}
    .honeycombJsonExports {{
      margin-left: auto;
      min-width: 0;
    }}
    .honeycombJsonExports > summary {{
      cursor: pointer;
      font-size: 12px;
      font-weight: 600;
      color: #475569;
      padding: 6px 10px;
      border: 1px solid #d5dde6;
      border-radius: 6px;
      background: #f8fafc;
      user-select: none;
      white-space: nowrap;
      list-style: none;
    }}
    .honeycombJsonExports > summary::-webkit-details-marker {{
      display: none;
    }}
    .honeycombJsonExports > summary::before {{
      content: "▸ ";
      color: #64748b;
    }}
    .honeycombJsonExports[open] > summary::before {{
      content: "▾ ";
    }}
    .honeycombJsonExports[open] {{
      flex: 1 0 100%;
      margin-left: 0;
    }}
    .honeycombJsonExports .honeycombActionRow {{
      margin-top: 8px;
      padding: 9px 10px;
      border: 1px solid var(--subcard-border);
      border-radius: 7px;
      background: #f8fafc;
    }}
    .honeycombActionRow {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
    }}
    .honeycombActionRow .surfaceToolButton {{
      min-height: 32px;
      height: 32px;
      padding: 0 12px;
      font-size: 12px;
    }}
    .honeycombSolidRow {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-left: auto;
    }}
    .honeycombSolidRow label {{
      margin: 0;
      font-size: 12px;
      white-space: nowrap;
    }}
    .honeycombSolidRow input {{
      width: 68px !important;
      height: 32px !important;
      min-height: 32px !important;
      padding: 0 8px !important;
    }}
    .clearSpecBtn {{
      min-height: 24px;
      height: 24px;
      padding: 0 9px;
      border: 1px solid #cbd5e1;
      border-radius: 5px;
      background: #ffffff;
      color: #475569;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
    }}
    .clearSpecBtn:hover {{
      border-color: var(--accent);
      color: var(--accent-dark);
    }}
    .transitionAutoBtn {{
      width: 100%;
      height: var(--input-height);
      min-height: var(--input-height);
      padding: 0 10px;
      border: 1px solid #c5d5e4;
      border-radius: 6px;
      background: #f0f6fc;
      color: #0b5cad;
      font-size: 12.5px;
      font-weight: 600;
      white-space: nowrap;
      cursor: pointer;
    }}
    .transitionAutoBtn:hover {{
      background: #e1effb;
      border-color: #93b8dc;
    }}
    #honeycombForm {{
      display: flex;
      flex-direction: column;
      align-items: stretch;
      gap: clamp(9px, 1.1vh, 14px);
      width: 100%;
    }}
    #honeycombForm > .formSection {{
      width: 100%;
      min-width: 0;
    }}
    .honeycombCard .formSection .sectionTitleRow {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .honeycombDesignSummary {{
      margin-top: 7px;
      font-size: 11.5px;
      line-height: 1.4;
      color: #64748b;
    }}
    .honeycombDesignSummary.error {{
      color: var(--error);
      font-weight: 600;
    }}
    .slicerKernelBadge {{
      margin-left: auto;
      padding: 3px 11px;
      border: 1px solid #cde0f5;
      border-radius: 999px;
      background: #eff6ff;
      color: #0b5cad;
      font-size: clamp(11.5px, 1.05vh, 12.5px);
      font-weight: 650;
      line-height: 1.25;
    }}
    /* 未悬停时彻底不参与滚动高度计算，避免底部 tooltip 撑出幽灵滚动条 */
    .tooltipLabel[data-tooltip]:not(:hover):not(:focus-within)::after {{
      display: none;
    }}
    .prusaUtilityRow .tooltipLabel[data-tooltip]::after {{
      top: auto;
      bottom: calc(100% + 6px);
    }}
    .slicerFormScroll {{
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      overflow-x: hidden;
      padding-right: 2px;
      padding-bottom: 2px;
      scrollbar-width: thin;
      scrollbar-color: #cbd5e1 transparent;
    }}
    .slicerFormScroll::-webkit-scrollbar {{
      width: 6px;
    }}
    .slicerFormScroll::-webkit-scrollbar-thumb {{
      border-radius: 999px;
      background: #cbd5e1;
    }}
    .slicerFormScroll::-webkit-scrollbar-thumb:hover {{
      background: #94a3b8;
    }}
    #sliceForm {{
      flex: 1 0 auto;
      display: flex;
      flex-direction: column;
      align-items: stretch;
      gap: clamp(10px, 1.4vh, 18px);
      width: 100%;
    }}
    #sliceForm > .formSection {{
      width: 100%;
      min-width: 0;
      box-sizing: border-box;
    }}
    .slicerCard .formSection {{
      margin: 0;
      padding: clamp(12px, 1.6vh, 20px) clamp(14px, 1.4vw, 22px) clamp(12px, 1.7vh, 22px);
      border: 1px solid var(--subcard-border);
      border-radius: var(--subcard-radius);
      background: #f8fafc;
    }}
    .slicerCard .formSection:first-of-type {{
      padding-top: clamp(12px, 1.6vh, 20px);
    }}
    .slicerCard .formSection h3 {{
      margin: 0 0 clamp(9px, 1.2vh, 15px);
      padding-bottom: clamp(6px, 0.8vh, 10px);
      border-bottom: 1px solid #e6ebf1;
      font-size: clamp(13px, 1.25vh, 15px);
      font-weight: 700;
      line-height: 1.3;
      color: #1e293b;
    }}
    .slicerCard .sectionTitleRow {{
      margin-bottom: clamp(9px, 1.2vh, 15px);
      padding-bottom: clamp(6px, 0.8vh, 10px);
      border-bottom: 1px solid #e6ebf1;
    }}
    .slicerCard .sectionTitleRow h3 {{
      margin: 0;
      padding: 0;
      border: 0;
    }}
    .slicerCard label {{
      margin: 0 0 clamp(4px, 0.65vh, 7px);
      font-size: clamp(12px, 1.08vh, 13.5px);
      font-weight: 600;
      line-height: 1.25;
      color: #475569;
    }}
    .slicerCard input:not([type="checkbox"]):not([type="range"]),
    .slicerCard select {{
      height: var(--input-height);
      min-height: var(--input-height);
      padding: 0 11px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #ffffff;
      color: #0f172a;
      font-size: clamp(13px, 1.15vh, 14px);
      line-height: normal;
      transition: border-color 120ms ease, box-shadow 120ms ease;
    }}
    .slicerCard input:not([type="checkbox"]):not([type="range"]):hover:not(:disabled),
    .slicerCard select:hover:not(:disabled) {{
      border-color: #94a3b8;
    }}
    .slicerCard input[type="file"] {{
      padding: 0 !important;
      line-height: calc(var(--input-height) - 2px) !important;
      font-size: clamp(12px, 1.1vh, 13.5px);
      color: #475569;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      cursor: pointer;
    }}
    .slicerCard input[type="file"]::file-selector-button {{
      height: 100%;
      margin: 0 10px 0 0;
      padding: 0 14px;
      border: 0;
      border-right: 1px solid #cbd5e1;
      background: #eef2f6;
      color: #1e293b;
      font-size: clamp(12px, 1.08vh, 13px);
      font-weight: 600;
      transition: background-color 120ms ease;
    }}
    .slicerCard input[type="file"]:hover::file-selector-button {{
      background: #e2e8f0;
    }}

    /* 输入与分层：宽敞 3 行网格（长文件名不截断，垂直基准线齐整） */
    .inputBand .fileRowGrid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: clamp(9px, 1.3vh, 16px) clamp(12px, 1vw, 18px);
      align-items: end;
    }}
    .inputBand .fileRowGrid > .fieldGroup:nth-child(1),
    .inputBand .fileRowGrid > .fieldGroup:nth-child(2) {{
      grid-column: span 2;
    }}
    .inputBand .fileRowGrid > .fieldGroup:nth-child(3) {{
      grid-column: span 3;
    }}
    .inputBand .fileRowGrid > .fieldGroup:nth-child(4) {{
      grid-column: span 1;
    }}
    .inputBand .paramRowGrid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: clamp(9px, 1.3vh, 16px) clamp(12px, 1vw, 18px);
      align-items: end;
      margin-top: clamp(10px, 1.4vh, 18px);
      padding-top: clamp(10px, 1.4vh, 18px);
      border-top: 1px dashed #d8e0e8;
    }}

    /* 树脂路径内核：紧凑自然高度，消除底部多余空白 */
    .kernelBand {{
      flex: 0 0 auto;
      display: flex;
      flex-direction: column;
    }}
    .kernelBand .kernelTopGrid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: clamp(9px, 1.3vh, 16px) clamp(12px, 1vw, 18px);
      align-items: end;
    }}
    .kernelBand .kernelTopGrid .prusaQuickField {{
      grid-column: auto;
    }}
    .kernelBand .kernelTopGrid .compactOptions {{
      grid-column: auto;
      display: flex;
      align-items: center;
      justify-content: flex-start;
      height: var(--input-height);
      min-height: var(--input-height);
      padding: 0 12px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #ffffff;
    }}
    .kernelBand .kernelTopGrid .compactOptions .checkboxLabel {{
      margin: 0;
      min-height: 0;
      width: 100%;
      font-size: clamp(12.5px, 1.12vh, 13.5px);
      font-weight: 600;
      color: #1e293b;
      white-space: nowrap;
    }}
    .kernelBand > #prusaNativeSettings:not([hidden]) {{
      margin-top: clamp(10px, 1.4vh, 16px);
      flex: 0 0 auto;
      display: flex;
      flex-direction: column;
    }}
    .kernelBand > #legacyNativeSettings:not([hidden]),
    .kernelBand > #pyslmNativeSettings:not([hidden]) {{
      margin-top: clamp(10px, 1.4vh, 18px);
    }}
    #prusaNativeSettings > .prusaSettingsGrid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: clamp(9px, 1.3vh, 16px) clamp(12px, 1vw, 18px);
      align-items: end;
    }}
    .prusaToggleStrip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 6px 12px;
      margin-top: clamp(10px, 1.6vh, 20px);
      padding: 9px 12px;
      border: 1px solid var(--subcard-border);
      border-radius: 6px;
      background: #ffffff;
    }}
    .prusaToggleStrip .prusaFeatureToggle {{
      min-height: 24px;
      margin: 0;
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      justify-content: center;
      gap: 4px;
    }}
    .prusaToggleStrip .checkboxLabel {{
      margin: 0;
      font-size: clamp(12.5px, 1.15vh, 13.5px);
      font-weight: 600;
      color: #1e293b;
      white-space: nowrap;
    }}
    .toggleCardDesc {{
      display: none;
      margin: 0;
      padding-left: 20px;
      font-size: 11.5px;
      line-height: 1.35;
      color: #64748b;
      font-weight: 400;
    }}
    @media (min-width: 1025px) and (min-height: 1020px) {{
      .prusaToggleStrip {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: clamp(8px, 1vh, 16px) clamp(12px, 1.1vw, 18px);
        margin-top: clamp(8px, 1vh, 18px);
        margin-bottom: clamp(8px, 1vh, 16px);
        padding: 0;
        border: 0;
        background: transparent;
      }}
      .prusaToggleStrip .prusaFeatureToggle {{
        min-height: clamp(52px, 5.2vh, 84px);
        padding: clamp(9px, 1.1vh, 16px) clamp(12px, 1vw, 18px);
        border: 1px solid var(--subcard-border);
        border-radius: 8px;
        background: #ffffff;
        transition: border-color 120ms ease, background-color 120ms ease;
      }}
      .prusaToggleStrip .prusaFeatureToggle:hover {{
        border-color: #cbd5e1;
        background: #fcfdff;
      }}
      .prusaToggleStrip .prusaFeatureToggle:has(input:checked) {{
        border-color: #bfdbfe;
        background: #f5f9ff;
      }}
      .toggleCardDesc {{
        display: block;
      }}
    }}
    .prusaUtilityRow {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 12px;
      margin-top: clamp(10px, 1.2vh, 14px);
      padding-top: clamp(8px, 1vh, 12px);
      border-top: 1px dashed #d8e0e8;
    }}
    .prusaUtilityRow > .prusaFeatureToggle {{
      order: 1;
      min-height: clamp(32px, 3.2vh, 38px);
      margin: 0;
      padding: 0 14px;
      border: 1px solid var(--subcard-border);
      border-radius: 6px;
      background: #ffffff;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      transition: border-color 120ms ease, background-color 120ms ease;
    }}
    .prusaUtilityRow > .prusaFeatureToggle:hover {{
      border-color: #cbd5e1;
      background: #fcfdff;
    }}
    .prusaUtilityRow > .prusaFeatureToggle:has(input:checked) {{
      border-color: #93c5fd;
      background: #f0f7ff;
    }}
    .prusaUtilityRow > .prusaFeatureToggle .toggleCardDesc {{
      display: none;
    }}
    .prusaUtilityRow > .prusaFeatureToggle .checkboxLabel {{
      margin: 0;
      font-size: clamp(12.5px, 1.12vh, 13.5px);
      font-weight: 600;
      color: #1e293b;
      white-space: nowrap;
    }}
    .prusaUtilityRow > #prusaAdvancedSettings {{
      order: 2;
      margin: 0 0 0 auto;
      padding: 0;
      border: 0;
    }}
    .prusaUtilityRow > #prusaAdvancedSettings .advancedPopupTrigger {{
      min-height: clamp(32px, 3.2vh, 38px);
      height: clamp(32px, 3.2vh, 38px);
      padding: 0 15px;
      font-size: clamp(12.5px, 1.12vh, 13.5px);
      border-color: #c1d4e6;
      background: #f0f6fc;
      color: #0b5cad;
    }}
    .prusaUtilityRow > #prusaAdvancedSettings .advancedPopupTrigger:hover {{
      background: #e1effb;
      border-color: #93b8dc;
    }}
    .prusaUtilityRow > #prusaStlBrimSettings {{
      order: 3;
      flex: 1 0 100%;
      width: 100%;
      margin-top: 4px;
      padding: clamp(9px, 1.3vh, 14px) 14px;
      border: 1px solid var(--subcard-border);
      border-radius: 6px;
      background: #ffffff;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 12px;
      align-items: end;
    }}
    .prusaUtilityRow > #prusaStlBrimSettings .checkboxLabel {{
      margin: 0;
      min-height: var(--input-height);
      display: flex;
      align-items: center;
      font-size: clamp(12.5px, 1.12vh, 13.5px);
      font-weight: 600;
      color: #1e293b;
    }}
    .prusaUtilityRow > #prusaSupportSettings {{
      order: 4;
      flex: 1 0 100%;
      width: 100%;
      box-sizing: border-box;
      margin-top: 4px;
      padding: 12px 14px;
      border: 1px solid #cbd9e8;
      border-radius: 8px;
      background: #fbfdff;
    }}
    .prusaUtilityRow > #prusaSupportSettings:not([hidden]) {{
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .supportPanelHeader {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 4px 12px;
      padding-bottom: 8px;
      border-bottom: 1px solid #e2ebf4;
    }}
    .supportPanelTitle {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12.5px;
      font-weight: 700;
      color: #0f172a;
      letter-spacing: 0.01em;
    }}
    .supportPanelTitle::before {{
      content: "";
      width: 8px;
      height: 8px;
      border-radius: 2px;
      background: #64748b;
      flex: 0 0 auto;
    }}
    .supportPanelSubtitle {{
      font-size: 11.5px;
      color: #64748b;
      line-height: 1.3;
    }}
    .supportTopGrid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 10px;
      align-items: end;
    }}
    .supportTopGrid > .supportModeField {{
      grid-column: span 2;
    }}
    .supportCurvedCard {{
      margin: 0;
      padding: 9px 11px 10px;
      border: 1px solid #d4e4f4;
      border-radius: 6px;
      background: #f3f8fe;
    }}
    .supportCurvedCard:not([hidden]) {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .supportCurvedHeader {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 11.5px;
      font-weight: 600;
      color: #1e40af;
    }}
    .supportCurvedHint {{
      font-weight: 400;
      color: #475569;
    }}
    .supportCurvedGrid {{
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 8px 10px;
      align-items: end;
    }}
    .supportParamsGrid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px 10px;
      align-items: end;
    }}
    .supportFlagsGrid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 6px 10px;
      padding-top: 8px;
      border-top: 1px dashed #dce6f0;
    }}
    .supportFlagsGrid .checkboxLabel {{
      margin: 0;
      padding: 6px 10px;
      min-height: 32px;
      box-sizing: border-box;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      background: #ffffff;
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      font-weight: 600;
      color: #1e293b;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      transition: border-color 120ms ease, background-color 120ms ease;
    }}
    .supportFlagsGrid .checkboxLabel:hover {{
      border-color: #cbd5e1;
      background: #f8fafc;
    }}
    .supportFlagsGrid .checkboxLabel:has(input:checked) {{
      border-color: #bfdbfe;
      background: #f5f9ff;
    }}
    #prusaSupportSettings .fieldGroup label {{
      font-size: 11.5px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    #prusaSupportSettings input,
    #prusaSupportSettings select {{
      min-height: 32px;
      height: 32px;
      padding: 4px 8px;
      font-size: 12.5px;
    }}
    #prusaSupportSettings .solubleSupportSummary {{
      margin-top: 0;
    }}
    .slicerCard .processBand {{
      margin-top: 0;
    }}
    .slicerCard .processBand .processGroup + .processGroup {{
      padding-left: 0;
      border-left: 0;
    }}
    .slicerCard .processBand .bandGrid {{
      grid-template-columns: 1fr;
    }}

    /* 右侧最底部独立导出栏：位于 Prusa 下拉卡片之外 */
    .sliceExportBar {{
      flex: 0 0 auto;
      margin-top: auto;
      padding: clamp(10px, 1.2vh, 14px) clamp(16px, 1.4vw, 22px);
      border: 1px solid var(--card-border);
      border-radius: var(--card-radius);
      background: #ffffff;
      box-shadow: var(--card-shadow);
      display: flex;
      align-items: center;
      gap: 16px;
      min-height: clamp(62px, 6.2vh, 74px);
    }}
    .sliceExportBar .exportActionRow {{
      display: flex;
      align-items: center;
      gap: 16px;
      width: 100%;
      flex-wrap: nowrap;
    }}
    .sliceExportBar #sliceButton {{
      flex: 0 0 auto;
      min-width: clamp(212px, 15vw, 260px);
      height: clamp(40px, 4.1vh, 46px);
      min-height: clamp(40px, 4.1vh, 46px);
      padding: 0 24px;
      border-radius: 7px;
      font-size: clamp(14px, 1.28vh, 15.5px);
      font-weight: 700;
      letter-spacing: 0.01em;
      box-shadow: 0 1px 2px rgba(11, 107, 203, 0.22);
      transition: background-color 120ms ease, box-shadow 120ms ease, transform 80ms ease;
    }}
    .sliceExportBar #sliceButton:hover:not(:disabled) {{
      box-shadow: 0 2px 6px rgba(8, 79, 150, 0.28);
    }}
    .sliceExportBar #sliceButton:active:not(:disabled) {{
      transform: translateY(0.5px);
    }}
    .sliceExportBar .status {{
      flex: 1 1 auto;
      min-width: 0;
      min-height: 20px;
      font-size: 12.5px;
      line-height: 1.4;
      white-space: normal;
      overflow-wrap: anywhere;
      color: #475569;
    }}
    .sliceExportBar .status.ok {{
      color: var(--ok);
      font-weight: 600;
    }}
    .sliceExportBar .status.error {{
      color: var(--error);
      font-weight: 600;
    }}
    .sliceExportBar .status:empty::before {{
      content: "上传 STL 后点击生成 Core 轨迹 NPZ";
      color: #94a3b8;
      font-weight: 400;
    }}

    /* 响应式回落：窄屏和平板优雅切换为单列且保持预览比例舒适 */
    @media (max-width: 1580px) {{
      main {{
        grid-template-columns: minmax(0, 1fr) minmax(560px, 38%);
      }}
    }}
    @media (max-width: 1400px) {{
      .inputBand .fileRowGrid > .fieldGroup:nth-child(1),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(2),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(3),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(4) {{
        grid-column: span 2;
      }}
      .inputBand .paramRowGrid,
      .kernelBand .kernelTopGrid,
      #prusaNativeSettings > .prusaSettingsGrid,
      .prusaUtilityRow > #prusaStlBrimSettings {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .prusaToggleStrip {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .supportCurvedGrid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }}
      .supportFlagsGrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}
    @media (max-width: 1180px) {{
      .supportTopGrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .supportParamsGrid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }}
      .appHeaderInner {{
        align-items: flex-start;
      }}
      .headerRightCluster {{
        margin-left: 0;
        justify-content: flex-start;
      }}
      .honeycombBrimInline {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}
    @media (max-width: 1024px) {{
      main {{
        grid-template-columns: 1fr;
        align-items: start;
      }}
      .resultsColumn .preview {{
        aspect-ratio: 1 / 1;
        min-height: 0;
        max-width: 560px;
        margin-left: auto;
        margin-right: auto;
      }}
      .slicerColumnInner {{
        position: static;
      }}
      .slicerFormScroll {{
        overflow: visible;
      }}
      .sliceExportBar {{
        margin-top: 0;
      }}
      .inputBand .fileRowGrid > .fieldGroup:nth-child(1),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(2) {{
        grid-column: span 2;
      }}
      .inputBand .fileRowGrid > .fieldGroup:nth-child(3) {{
        grid-column: span 3;
      }}
      .inputBand .fileRowGrid > .fieldGroup:nth-child(4) {{
        grid-column: span 1;
      }}
      .inputBand .paramRowGrid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }}
      .kernelBand .kernelTopGrid,
      #prusaNativeSettings > .prusaSettingsGrid,
      .prusaUtilityRow > #prusaStlBrimSettings,
      .prusaToggleStrip,
      .supportTopGrid,
      .supportParamsGrid,
      .supportFlagsGrid {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
      }}
      .supportCurvedGrid {{
        grid-template-columns: repeat(6, minmax(0, 1fr));
      }}
    }}
    @media (max-width: 760px) {{
      .supportCurvedGrid,
      .supportParamsGrid,
      .supportTopGrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .supportTopGrid > .supportModeField {{
        grid-column: 1 / -1;
      }}
      .supportFlagsGrid {{
        grid-template-columns: 1fr;
      }}
      :root {{
        --workspace-width: calc(100% - 24px);
      }}
      .appHeaderInner {{
        grid-template-columns: 1fr;
      }}
      .honeycombBrimControl {{
        padding-left: 0;
        border-left: 0;
      }}
      .resultsColumn .summary {{
        grid-template-columns: 1fr;
      }}
      .resultsColumn .viewerStack {{
        grid-template-columns: 1fr;
      }}
      .inputBand .fileRowGrid,
      .inputBand .paramRowGrid,
      .kernelBand .kernelTopGrid,
      #prusaNativeSettings > .prusaSettingsGrid,
      .prusaUtilityRow > #prusaStlBrimSettings,
      .prusaToggleStrip {{
        grid-template-columns: 1fr;
      }}
      .inputBand .fileRowGrid > .fieldGroup:nth-child(1),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(2),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(3),
      .inputBand .fileRowGrid > .fieldGroup:nth-child(4) {{
        grid-column: auto;
      }}
      .sliceExportBar,
      .sliceExportBar .exportActionRow {{
        flex-direction: column;
        align-items: stretch;
        gap: 8px;
      }}
      .sliceExportBar #sliceButton {{
        width: 100%;
      }}
    }}
  </style>
</head>
<body>
  <header class="appHeader">
    <div class="appHeaderInner">
      <div class="brandBlock">
        <h1>空间复合材料增材制造切片器</h1>
        <div id="coreWarmup" class="coreWarmup" data-state="starting" aria-live="polite" title="Core 预热状态检查中…">
          <span id="coreWarmupState" class="coreWarmupState">Core 未就绪</span>
          <progress id="coreWarmupBar" max="100" value="0" aria-label="Core worker 预热进度" hidden></progress>
          <output id="coreWarmupValue" class="coreWarmupValue" hidden>正在启动…</output>
        </div>
        <div class="downloadActions" aria-label="调试导出文件">
          <a id="conformalDebugDownload" class="download" href="#">下载调试包</a>
        </div>
      </div>
      <div class="headerRightCluster">
        <div class="headerToolbar">
          <div class="surfaceToolGroups">
            <button id="coreNpzPreviewButton" class="surfaceToolButton" type="button" title="自动识别并预览 Core 处理后的 NPZ（Prusa / 蜂窝共形 / 平面蜂窝 / 实体共形等）">导入NPZ进行预览</button>
          </div>
          <div class="topPrimaryActions" aria-label="Core 参数与下载">
            <div class="exportActionRow">
              <button id="coreProcessSettingsTopButton" class="surfaceToolButton" type="button" title="{html.escape(str(core_runtime['module_path']), quote=True)}">Core 导出参数</button>
              <a id="download" class="download downloadTopBtn" aria-disabled="true" tabindex="-1" title="导出完成后可点击下载 NPZ">下载 NPZ</a>
            </div>
          </div>
        </div>
      </div>
    </div>
    <div class="exportProgressWrap">
      <div id="exportProgress" class="exportProgress" aria-live="polite">
        <div class="exportProgressHeader">
          <span id="exportProgressState" class="exportProgressState">准备中</span>
          <strong id="exportProgressValue" class="exportProgressValue">0%</strong>
        </div>
        <progress id="exportProgressBar" max="100" value="0" aria-label="任务阶段进度"></progress>
        <span id="exportElapsed" class="exportElapsed">已用时 0.0 秒</span>
        <span id="exportProgressMessage" class="exportProgressDetail">等待处理任务</span>
      </div>
    </div>
    <div class="surfaceContext">
      <div class="surfaceContextText">
        <output id="conformalSpecResult" class="surfaceCollisionResult" aria-live="polite"></output>
        <button id="clearConformalSpecButton" class="clearSpecBtn" type="button" hidden>切回面板参数</button>
        <output id="surfaceNpzCollisionResult" class="surfaceCollisionResult secondary" aria-live="polite"></output>
        <span id="status" class="status headerStatus" aria-live="polite"></span>
      </div>
    </div>
    <input id="surfaceNpzInput" type="file" accept=".npz,application/octet-stream" hidden>
    <input id="conformalSpecInput" type="file" accept=".json,application/json" hidden>
  </header>
  <main>
    <section class="resultsColumn">
      <div class="summary">
        <div class="metric"><span>层数</span><strong id="layers">-</strong></div>
        <div class="metric"><span>输出</span><strong id="outputName">-</strong></div>
        <div class="metric"><span>实际填充策略</span><strong id="executedInfillPattern">-</strong></div>
        <div class="metric usageMetric" id="resinUsageCard" data-source="none" title="切片完成后基于最终 Core NPZ 全部 PRINT 段正向累计 ΔE 换算（丝材 Ø1.75 mm；不含静止预挤出、回抽与切丝损耗）。">
          <span id="resinUsageLabel">理论树脂用量</span>
          <strong id="resinUsage">-</strong>
        </div>
        <div class="metric usageMetric" id="fiberUsageCard" data-source="none" title="切片完成后基于最终 Core NPZ 纤维 PRINT 段正向累计送丝长度计算（无纤维时显示 -）。">
          <span id="fiberUsageLabel">理论纤维用量</span>
          <strong id="fiberUsage">-</strong>
        </div>
        <div class="metric usageMetric" id="printTimeCard" data-source="none" title="预览时显示当前轨迹的预计总计打印耗时。">
          <span id="printTimeLabel">预计打印时间</span>
          <strong id="printTime">-</strong>
        </div>
      </div>
      <div class="viewerControls">
        <div class="viewerStack">
          <div>
            <label for="layerSlider">层</label>
            <div class="rangeRow">
              <input id="layerSlider" type="range" min="0" max="0" value="0" disabled>
              <output id="layerLabel">-</output>
            </div>
            <output id="layerHeights" class="layerHeights" for="layerSlider" aria-live="polite" hidden title="相对于打印平面 Z=0 的最终打印路径高度。共形或同层存在多个高度时显示范围；不含空移、剪切抬升和零挤出连接。">
              <span class="layerHeightReference">绝对高度 · 打印平面 Z=0</span>
              <span id="resinLayerHeight">树脂 —</span>
              <span id="fiberLayerHeight" hidden></span>
            </output>
          </div>
          <div id="pathProgressControl">
            <label for="pathProgressSlider">所选路径进度</label>
            <div class="rangeRow">
              <input id="pathProgressSlider" type="range" min="0" max="0" value="0" disabled>
              <output id="pathProgressLabel">-</output>
            </div>
          </div>
        </div>
        <div id="pathPlaybackControl" class="pathPlaybackControls" hidden>
          <button id="playCurrentPath" type="button" disabled aria-pressed="false">播放当前路径</button>
          <label for="pathPlaybackRate">播放速率</label>
          <input id="pathPlaybackRate" type="range" min="0" max="10" step="0.05" value="1" aria-label="当前路径播放速率">
          <output id="pathPlaybackRateLabel">1.00</output>
        </div>
      </div>
      <div class="legend" aria-label="预览图例">
        <label class="legendItem"><input id="showOuterContour" type="checkbox" checked><span class="swatch outerSwatch"></span>外轮廓</label>
        <label class="legendItem"><input id="showInnerContour" type="checkbox" checked><span class="swatch innerSwatch"></span>内轮廓</label>
        <label class="legendItem"><input id="showResinInfill" type="checkbox" checked><span class="swatch infillSwatch"></span>树脂填充</label>
        <label class="legendItem"><input id="showSolubleSupport" type="checkbox" checked><span class="swatch solubleSupportSwatch"></span>水溶支撑（PVA）</label>
        <label class="legendItem" hidden data-raft-hidden="true"><input id="showRaftPaths" type="checkbox" checked><span class="swatch raftSwatch"></span>Prusa 筏层</label>
        <label class="legendItem"><input id="showFiberPaths" type="checkbox" checked><span class="swatch fiberSwatch"></span>纤维路径</label>
        <label class="legendItem"><input id="showFiberLeadInPaths" type="checkbox" checked><span class="swatch fiberLeadInSwatch"></span>纤维起始切入</label>
        <label class="legendItem"><input id="showFiberCutEvents" type="checkbox" checked><span class="swatch fiberCutSwatch"></span>纤维剪切点（CUT）</label>
        <label class="legendItem"><input id="showTravelPaths" type="checkbox" checked><span class="swatch travelSwatch"></span>空移 Travel</label>
        <label class="legendItem"><input id="showCoreTravelPaths" type="checkbox" checked><span class="swatch coreTravelSwatch"></span>Core 转场 / 回擦</label>
        <span class="legendRefRow">
          <span class="legendItem"><span class="swatch originSwatch"></span>平面原点</span>
          <span class="legendItem"><span class="swatch partOriginSwatch"></span>零件原点</span>
          <span class="legendItem"><span class="swatch buildPlateSwatch"></span>打印平面边界</span>
        </span>
      </div>
      <div class="viewOptions" aria-label="显示选项">
        <label title="开启后同时绘制当前层及此前各层的完整路径；每层保留自身实际 Z 高度。"><input id="showLayerOverlay" type="checkbox">叠加层</label>
        <label title="仅改变预览笔触宽度，不改变轨迹中心线或挤出倍率"><input id="showLineWidth" type="checkbox">按实际规划线宽显示（当前 <span id="previewLineWidthValue">2.2 mm</span>）</label>
        <label title="仅对包含 Prusa E 数据的树脂路径按绝对单位长度挤出量着色；关闭时保持轮廓/填充原有配色。"><input id="showExtrusion" type="checkbox">绝对挤出量（E/mm）</label>
        <span id="extrusionColorLegend" class="extrusionColorLegend" hidden>0.00 E/mm <span class="extrusionColorRamp"></span> 0.50 E/mm</span>
        <label title="仅显示当前层当前路径的起始点（绿色实心圆）与结束点（红色实心圆）。"><input id="showPathEndpoints" type="checkbox" checked><span class="endpointSwatchPair" aria-hidden="true"><span class="endpointStartSwatch"></span><span class="endpointEndSwatch"></span></span>起终点</label>
        <label><input id="showPathPoints" type="checkbox">路径点</label>
        <label><input id="showDirection" type="checkbox" checked><span id="showDirectionLabel">打印方向</span></label>
        <span id="printSizeLabel">打印范围 -</span>
      </div>
      <div id="previewSurface" class="preview">
        <canvas id="previewCanvas" title="滚轮缩放；鼠标左键、右键或中键拖动视图"></canvas>
        <div class="previewEmptyHint" aria-hidden="true">
          <strong>暂未载入轨迹预览</strong>
          <span>在右侧上传 STL 切片，或点击顶部「导入NPZ进行预览」查看</span>
        </div>
      </div>
    </section>

    <section class="slicerColumn" aria-label="Prusa 切片参数与导出">
      <div class="slicerColumnInner">
      <div class="panel slicerCard">
      <details id="slicerDisclosure" class="advancedSettings slicerDisclosure" open>
        <summary><span>Prusa 平面切片与导出</span><span id="slicerKernelBadge" class="slicerKernelBadge">当前内核：Prusa</span></summary>
        <h2>模型切片</h2>
        <div class="slicerFormScroll">
        <form id="sliceForm">
        <div class="formSection inputBand" data-layout-band="input-layer">
          <div class="sectionTitleRow">
            <h3>输入与分层</h3>
            <div id="fiberNotice" class="notice fiberNotice"></div>
          </div>
          <div class="fileRowGrid">
            <div class="fieldGroup">
              <label for="stlFile">STL 文件</label>
              <input id="stlFile" name="stlFile" type="file" accept=".stl" required>
            </div>
            <div class="fieldGroup">
              <label for="fiberJsonFile" class="tooltipLabel" data-tooltip="JSON 中的单层纤维路径会复制到每个树脂层，纤维层高 0.1 mm 会计入后续树脂层 Z 位置，最后一层树脂封顶不打印纤维。">纤维路径 JSON</label>
              <input id="fiberJsonFile" name="fiberJsonFile" type="file" accept=".json,application/json">
            </div>
            <div class="fieldGroup">
              <label for="surfaceJsonFile" class="tooltipLabel" data-tooltip="可选。上传 graded_surface_v1.json 后，自动将当前 STL 平面切片映射到双正弦共形曲面，计算逐点 KUKA XYZABC 法向姿态并补偿 3D 挤出量，然后直接导出 Core NPZ。">共形曲面 JSON</label>
              <input id="surfaceJsonFile" name="surfaceJsonFile" type="file" accept=".json,application/json">
            </div>
            <div class="fieldGroup compactDimensionField">
              <label for="surfaceStartLayer" class="tooltipLabel" data-tooltip="开始引入曲面变形的逻辑层号（默认 0，即首层平底、中层满曲率、顶层回平的对称过渡）。">曲面起始层</label>
              <input id="surfaceStartLayer" name="surfaceStartLayer" type="number" min="0" step="1" placeholder="自动 (0)">
            </div>
          </div>
          <div class="paramRowGrid">
            <div class="fieldGroup compactDimensionField">
              <label for="layerHeight">树脂层高 mm</label>
              <input id="layerHeight" name="layerHeight" type="number" min="0.001" step="0.001" value="{prusa_num('layer_height', core_defaults.resin.layer_height_mm)}">
            </div>
            <div class="fieldGroup compactDimensionField">
              <label for="firstLayerHeight">首层层高 mm</label>
              <input id="firstLayerHeight" name="firstLayerHeight" type="number" min="0.001" step="0.001" value="{prusa_num('first_layer_height', core_defaults.resin.layer_height_mm)}">
            </div>
            <div class="fieldGroup compactDimensionField">
              <label for="buildAxis">层高方向</label>
              <select id="buildAxis" name="buildAxis">
                <option value="auto" selected>自动</option>
                <option value="y">Y 轴</option>
                <option value="z">Z 轴</option>
                <option value="x">X 轴</option>
              </select>
            </div>
          </div>
        </div>

        <div class="formSection kernelBand" data-layout-band="kernel">
          <h3>树脂路径内核</h3>
          <div class="kernelTopGrid">
            <div class="fieldGroup">
              <label for="lineWidth">名义树脂线宽 mm</label>
              <input id="lineWidth" name="lineWidth" type="number" min="0.001" step="0.001" value="{prusa_num('line_width', DEFAULT_RESIN_LINE_WIDTH_MM)}">
            </div>
            <div class="fieldGroup">
              <label for="slicingKernel">切片内核</label>
              <select id="slicingKernel" name="slicingKernel">
                <option value="prusa" selected>Prusa（推荐）</option>
                <option value="legacy">Legacy（兼容 / 实验）</option>
                <option value="pyslm">PySLM（实验）</option>
              </select>
            </div>
            <div class="fieldGroup prusaQuickField">
              <label for="prusaInfillPattern" class="tooltipLabel" data-tooltip="各向同性填充从首层开始按 90°、45°、-45°、0° 循环四个方向。2N+1 校验选项沿用原有的高度和层数要求。">Prusa 填充图案</label>
              <select id="prusaInfillPattern">
                <option value="zigzag_horizontal" selected>横向 Zigzag</option>
                <option value="zigzag_vertical">竖向 Zigzag</option>
                <option value="zigzag_plus45">+45° Zigzag</option>
                <option value="zigzag_minus45">-45° Zigzag</option>
                <option value="isotropic_from_first">各向同性填充</option>
                <option value="isotropic">各向同性填充（2N+1 校验）</option>
                <option value="triangles">三角填充</option>
                <option value="concentric">同心轮廓填充</option>
              </select>
            </div>
            <div class="compactOptions prusaQuickField">
              <label for="prusaPrintPerimeters" class="tooltipLabel checkboxLabel" data-tooltip="生成模型的外轮廓与内轮廓。"><input id="prusaPrintPerimeters" type="checkbox" checked> 打印内外轮廓</label>
            </div>
          </div>

          <div id="prusaNativeSettings">
            <div class="prusaSettingsGrid">
              <div class="fieldGroup">
                <label for="prusaPerimeterCount" class="tooltipLabel" data-tooltip="零件外轮廓和内轮廓的总圈数。更多圈数会提升边缘强度与尺寸稳定性，但会增加打印时间。">边界圈数</label>
                <input id="prusaPerimeterCount" type="number" min="1" step="1" value="{prusa_num('prusa_perimeter_count', 2)}">
              </div>
              <div class="fieldGroup">
                <label for="prusaInfillDensity" class="tooltipLabel" data-tooltip="模型内部由填充覆盖的比例。100% 为实心；较低数值可缩短时间并降低材料用量。">填充率 %</label>
                <input id="prusaInfillDensity" type="number" min="0" max="100" step="1" value="{prusa_num('prusa_infill_density', DEFAULT_RESIN_INFILL_DENSITY_PERCENT)}">
              </div>
              <div class="fieldGroup">
                <label for="prusaContourInfillOverlap" class="tooltipLabel" data-tooltip="填充与最内侧轮廓的重叠比例。适当搭边能避免两者之间留缝；过大可能造成局部过挤。">轮廓搭边 %</label>
                <input id="prusaContourInfillOverlap" type="number" min="0" max="99" step="0.1" value="{prusa_num('prusa_contour_infill_overlap', DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT)}">
              </div>
              <div class="fieldGroup">
                <label for="prusaMinInfillLength" class="tooltipLabel" data-tooltip="仅作用于 Prusa 链路：直接舍弃名义长度小于该阈值的树脂内部填充路径并重建连续空移。设为 0 表示不舍弃。">最短填充 mm</label>
                <input id="prusaMinInfillLength" type="number" min="0" step="0.1" value="{prusa_num('prusa_min_infill_length', DEFAULT_PRUSA_MIN_INFILL_PATH_LENGTH_MM)}">
              </div>
            </div>
            <div class="prusaToggleStrip">
              <div class="prusaFeatureToggle">
                <label for="prusaFiberOnFirstResinLayer" class="tooltipLabel checkboxLabel" data-tooltip="默认关闭：第一层只打树脂，纤维从第二层树脂之后开始，最顶层仍只打树脂。勾选后第一层树脂也铺同一条纤维路径。"><input id="prusaFiberOnFirstResinLayer" type="checkbox"{prusa_checked('prusa_fiber_on_first_resin_layer', False)}> 首层打印纤维</label>
                <small class="toggleCardDesc">第一层树脂后同步铺设纤维路径</small>
              </div>
              <div class="prusaFeatureToggle">
                <label for="prusaMatchFirstLayerFill" class="tooltipLabel checkboxLabel" data-tooltip="用首层层高切分零件，并让各层树脂填充采用首层的填充线宽。图案和填充率按所选设置执行。"><input id="prusaMatchFirstLayerFill" type="checkbox"{prusa_checked('prusa_match_first_layer_fill', False)}> 按首层参数打印</label>
                <small class="toggleCardDesc">各层沿用首层层高与填充线宽</small>
              </div>
              <div class="prusaFeatureToggle">
                <label for="prusaInfillZigzagOneStroke" class="tooltipLabel checkboxLabel" data-tooltip="作用于 Prusa 树脂 Zigzag/直线填充与 PVA 水溶支撑：每个连通区域用零挤出（dE=0）贴边/贴骨架路径连接成连续一笔画，大幅减少空走、抬起与停顿回抽。"><input id="prusaInfillZigzagOneStroke" type="checkbox"{prusa_checked('prusa_infill_zigzag_one_stroke', DEFAULT_PRUSA_INFILL_ZIGZAG_ONE_STROKE)}> Zigzag 一笔画</label>
                <small class="toggleCardDesc">凹弧、内孔与 PVA 支撑零挤出连通成一笔画</small>
              </div>
              <div class="prusaFeatureToggle">
                <label for="prusaMinTravel" class="tooltipLabel checkboxLabel" data-tooltip="作用于 Prusa 链路（默认开启）：在不改变打印几何的前提下，统筹规划树脂路径、PVA 水溶支撑、纤维路径与层间/段间衔接顺序，最小化空移与抬起。"><input id="prusaMinTravel" type="checkbox"{prusa_checked('prusa_min_travel', DEFAULT_PRUSA_MIN_TRAVEL)}> 最小travel</label>
                <small class="toggleCardDesc">统筹规划树脂、PVA 与纤维的最短衔接顺序</small>
              </div>
            </div>
            <div class="prusaUtilityRow">
            <div class="prusaFeatureToggle">
              <label for="prusaStlBrimEnabled" class="tooltipLabel checkboxLabel" data-tooltip="为普通 STL 的 Prusa 切片在首层生成 Brim。"><input id="prusaStlBrimEnabled" type="checkbox"{prusa_checked('prusa_stl_brim_enabled', False)}> Prusa Brim</label>
            </div>
            <div id="prusaStlBrimSettings" class="prusaSettingsGrid prusaSubSettings" hidden>
              <div class="fieldGroup">
                <label for="prusaStlBrimWidth">Brim 宽度 mm</label>
                <input id="prusaStlBrimWidth" type="number" min="0" step="0.1" value="{prusa_num('prusa_stl_brim_width', 5.0)}">
              </div>
              <div class="fieldGroup">
                <label for="prusaStlBrimType">Brim 类型</label>
                <select id="prusaStlBrimType">
                  <option value="outer_only"{prusa_selected('prusa_stl_brim_type', 'outer_only', 'outer_only')}>仅外侧</option>
                  <option value="outer_and_inner"{prusa_selected('prusa_stl_brim_type', 'outer_only', 'outer_and_inner')}>外侧和内侧</option>
                </select>
              </div>
              <div class="fieldGroup">
                <label for="prusaStlBrimSeparation">Brim 分离间隙 mm</label>
                <input id="prusaStlBrimSeparation" type="number" min="0" step="0.1" value="{prusa_num('prusa_stl_brim_separation', 0.0)}">
              </div>
              <label for="prusaStlBrimOneStroke" class="tooltipLabel checkboxLabel" data-tooltip="尝试将 Brim 连接为一条连续挤出路径。"><input id="prusaStlBrimOneStroke" type="checkbox"{prusa_checked('prusa_stl_brim_one_stroke', False)}> Brim 一笔画</label>
            </div>
            <div class="prusaFeatureToggle">
              <label for="prusaSupportEnabled" class="tooltipLabel checkboxLabel" data-tooltip="开启 Prusa 水溶支撑（PVA）策略：面向 Ø2.0 mm 喷嘴与 0.5 mm 层高，采用零 Z 接触间距 + 稀疏开放正交通水网格 + 2 层准密实界面层，支持先一次性打完 PVA 支撑再暂停换料打印 PLA 主体。"><input id="prusaSupportEnabled" type="checkbox"{prusa_checked('prusa_support_enabled', False)}> Prusa 水溶支撑（PVA）</label>
              <small class="toggleCardDesc">复用树脂通道先打 PVA 支撑（浅灰预览），完成后暂停换料打 PLA</small>
            </div>
            <div id="prusaSupportSettings" class="prusaSubSettings" hidden>
              <div class="supportPanelHeader">
                <span class="supportPanelTitle">水溶支撑（PVA）参数配置</span>
                <span class="supportPanelSubtitle">复用树脂通道先打 PVA 支撑（浅灰预览），完成后暂停换料打 PLA</span>
              </div>
              <div class="supportTopGrid">
                <div class="fieldGroup supportModeField">
                  <label for="prusaSupportCurvedMode" class="tooltipLabel" data-tooltip="2.5D 平面台阶支撑适用于常规悬垂/桥接件；自由曲面光滑共形底座会自动提取任意 STL 底面高度场，先用 PVA 渐变打印出光滑无台阶的曲面托架，换料后再让 PLA 沿真实底面等厚共形打印。">支撑形态模式</label>
                  <select id="prusaSupportCurvedMode">
                    <option value="planar_2_5d"{prusa_selected('prusa_support_curved_mode', DEFAULT_PRUSA_SUPPORT_CURVED_MODE, 'planar_2_5d')}>2.5D 平面台阶支撑（Prusa 原生）</option>
                    <option value="freeform_conformal"{prusa_selected('prusa_support_curved_mode', DEFAULT_PRUSA_SUPPORT_CURVED_MODE, 'freeform_conformal')}>自由曲面光滑共形底座（自动提取任意 STL 曲面）</option>
                  </select>
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportPattern" class="tooltipLabel" data-tooltip="2.5D 平面模式按所选 Prusa 图案生成；自由曲面共形底座模式统一采用无锯齿纯直蛇形一笔画支撑墙，确保高层变姿态打印时层间精准粘接、零交叉且零重叠。">主干网格图案</label>
                  <select id="prusaSupportPattern">
                    <option value="rectilinear-grid"{prusa_selected('prusa_support_pattern', DEFAULT_PRUSA_SUPPORT_PATTERN, 'rectilinear-grid')}>正交网格（推荐）</option>
                    <option value="rectilinear"{prusa_selected('prusa_support_pattern', DEFAULT_PRUSA_SUPPORT_PATTERN, 'rectilinear')}>平行直线</option>
                    <option value="honeycomb"{prusa_selected('prusa_support_pattern', DEFAULT_PRUSA_SUPPORT_PATTERN, 'honeycomb')}>蜂窝网格</option>
                  </select>
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportStyle" class="tooltipLabel" data-tooltip="Snug 紧贴悬垂轮廓最省空间利于避碰；Grid 为规则大跨度高刚度网格。">支撑样式</label>
                  <select id="prusaSupportStyle">
                    <option value="snug"{prusa_selected('prusa_support_style', DEFAULT_PRUSA_SUPPORT_STYLE, 'snug')}>Snug 紧凑柱（推荐）</option>
                    <option value="grid"{prusa_selected('prusa_support_style', DEFAULT_PRUSA_SUPPORT_STYLE, 'grid')}>Grid 规则网格</option>
                  </select>
                </div>
              </div>
              <div id="prusaCurvedSupportFields" class="supportCurvedCard" hidden>
                <div class="supportCurvedHeader">
                  <span>自由曲面共形底座参数</span>
                  <span class="supportCurvedHint">默认无多余平底 · 零悬空零重叠渐变</span>
                </div>
                <div class="supportCurvedGrid">
                  <div class="fieldGroup">
                    <label for="prusaSupportCurvedGridStep" class="tooltipLabel" data-tooltip="底面高度场采样网格步长（mm）。默认 1.0 mm，兼顾精度与速度。">高度场步长 mm</label>
                    <input id="prusaSupportCurvedGridStep" type="number" min="0.2" max="5" step="0.1" value="{prusa_num('prusa_support_curved_grid_step', DEFAULT_PRUSA_SUPPORT_CURVED_GRID_STEP_MM)}">
                  </div>
                  <div class="fieldGroup">
                    <label for="prusaSupportCurvedSmoothSigma" class="tooltipLabel" data-tooltip="底面高度场高斯平滑半径（mm），消除三角面离散阶跃使机械臂 ABC 姿态顺滑。">曲面平滑半径 mm</label>
                    <input id="prusaSupportCurvedSmoothSigma" type="number" min="0" max="10" step="0.2" value="{prusa_num('prusa_support_curved_smooth_sigma', DEFAULT_PRUSA_SUPPORT_CURVED_SMOOTH_SIGMA_MM)}">
                  </div>
                  <div class="fieldGroup">
                    <label for="prusaSupportCurvedMaxSlopeDeg" class="tooltipLabel" data-tooltip="底面参考曲面的最大坡角限幅（°），防止极陡前缘导致机械臂急转或喷头侧壁碰撞。">最大坡角限幅 °</label>
                    <input id="prusaSupportCurvedMaxSlopeDeg" type="number" min="5" max="45" step="1" value="{prusa_num('prusa_support_curved_max_slope_deg', DEFAULT_PRUSA_SUPPORT_CURVED_MAX_SLOPE_DEG)}">
                  </div>
                  <div class="fieldGroup">
                    <label for="prusaSupportCurvedMaxThicknessRatio" class="tooltipLabel" data-tooltip="PVA 渐变底座允许的最大单层局部厚度比（默认 1.5×，支撑体按缓慢软起步曲线渐进变厚至 ≤0.68 mm，保证高粘弹 PVA 每层被充分压扁粘牢；调低更柔和保守，调高更少层数）。">最大变厚挤出比</label>
                    <input id="prusaSupportCurvedMaxThicknessRatio" type="number" min="1.15" max="2.45" step="0.05" value="{prusa_num('prusa_support_curved_max_thickness_ratio', DEFAULT_PRUSA_SUPPORT_CURVED_MAX_THICKNESS_RATIO)}">
                  </div>
                  <div class="fieldGroup">
                    <label for="prusaSupportCurvedXyExpansion" class="tooltipLabel" data-tooltip="PVA 曲面底座相对零件 XY 投影的外扩余量（mm），为曲面边缘提供稳固托底。">曲面底座外扩 mm</label>
                    <input id="prusaSupportCurvedXyExpansion" type="number" min="0" max="10" step="0.5" value="{prusa_num('prusa_support_curved_xy_expansion', DEFAULT_PRUSA_SUPPORT_CURVED_XY_EXPANSION_MM)}">
                  </div>
                  <div class="fieldGroup">
                    <label for="prusaSupportCurvedFlatBaseLayers" class="tooltipLabel" data-tooltip="额外增加的纯平底层稀疏支撑层数。默认 0（推荐最省料）：无多余平底垫板，直接从热床平面曲率渐变过渡到目标自由曲面；仅在底面附着极弱时可按需加垫 1~2 层。">额外平底层数</label>
                    <input id="prusaSupportCurvedFlatBaseLayers" type="number" min="0" max="6" step="1" value="{prusa_num('prusa_support_curved_flat_base_layers', DEFAULT_PRUSA_SUPPORT_CURVED_FLAT_BASE_LAYERS)}">
                  </div>
                </div>
              </div>
              <div class="supportParamsGrid">
                <div class="fieldGroup">
                  <label for="prusaSupportThreshold" class="tooltipLabel" data-tooltip="超过该悬垂角度的底面自动生成水溶支撑（0 表示由 Prusa 自动判定，2.0 mm 喷嘴推荐 45°）。">悬垂阈值 °</label>
                  <input id="prusaSupportThreshold" type="number" min="0" max="90" step="1" value="{prusa_num('prusa_support_threshold', DEFAULT_PRUSA_SUPPORT_THRESHOLD_DEG)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportSpacing" class="tooltipLabel" data-tooltip="底部支撑主干线中心距（mm）。按最大 2 倍线宽自动封顶防上层界面层下垂（2.0 mm 线宽默认与上限均为 4.0 mm，净通水缝 2.0 mm）。">主干间距 mm</label>
                  <input id="prusaSupportSpacing" type="number" min="0" step="0.5" value="{prusa_num('prusa_support_spacing', DEFAULT_PRUSA_SUPPORT_SPACING_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportInterfaceLayers" class="tooltipLabel" data-tooltip="支撑顶部托住主体 PLA 的密实界面层数。0.5 mm 层高推荐 2 层（总厚 1.0 mm），追求极致省料可设为 1 层。">界面层数</label>
                  <input id="prusaSupportInterfaceLayers" type="number" min="0" max="10" step="1" value="{prusa_num('prusa_support_interface_layers', DEFAULT_PRUSA_SUPPORT_INTERFACE_LAYERS)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportInterfacePattern" class="tooltipLabel" data-tooltip="界面层路径样式：正交双层或同心圆均可平稳托起 2.0 mm 宽 PLA。">界面层图案</label>
                  <select id="prusaSupportInterfacePattern">
                    <option value="rectilinear"{prusa_selected('prusa_support_interface_pattern', DEFAULT_PRUSA_SUPPORT_INTERFACE_PATTERN, 'rectilinear')}>正交直线（推荐）</option>
                    <option value="concentric"{prusa_selected('prusa_support_interface_pattern', DEFAULT_PRUSA_SUPPORT_INTERFACE_PATTERN, 'concentric')}>同心轮廓</option>
                    <option value="auto"{prusa_selected('prusa_support_interface_pattern', DEFAULT_PRUSA_SUPPORT_INTERFACE_PATTERN, 'auto')}>自动</option>
                  </select>
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportInterfaceSpacing" class="tooltipLabel" data-tooltip="界面层线间微缝（mm）。推荐 0.35 mm：2.0 mm PLA 零塌陷，同时充当水流直达接触面的毛细剥离通道。">界面微缝 mm</label>
                  <input id="prusaSupportInterfaceSpacing" type="number" min="0" step="0.05" value="{prusa_num('prusa_support_interface_spacing', DEFAULT_PRUSA_SUPPORT_INTERFACE_SPACING_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportXySpacing" class="tooltipLabel" data-tooltip="支撑与主体侧壁的水平间隙（mm）。先打完的 PVA 已冷却硬化无让位，2.0 mm 喷嘴推荐 1.2 mm。">XY 邻近间距 mm</label>
                  <input id="prusaSupportXySpacing" type="number" min="0" step="0.1" value="{prusa_num('prusa_support_xy_spacing', DEFAULT_PRUSA_SUPPORT_XY_SPACING_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportContactDistance" class="tooltipLabel" data-tooltip="水溶支撑无需机械剥离，设为 0.0 mm 既可直接贴托主体，又自动激活 Prusa 层高同步。">Z 接触间隙 mm</label>
                  <input id="prusaSupportContactDistance" type="number" min="0" step="0.05" value="{prusa_num('prusa_support_contact_distance', DEFAULT_PRUSA_SUPPORT_CONTACT_DISTANCE_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportExtrusionWidth" class="tooltipLabel" data-tooltip="水溶支撑挤出线宽（mm）。设为 0 表示跟随名义树脂线宽（2.0 mm）。">支撑线宽 mm</label>
                  <input id="prusaSupportExtrusionWidth" type="number" min="0" step="0.1" value="{prusa_num('prusa_support_extrusion_width', 0.0)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportClosingRadius" class="tooltipLabel" data-tooltip="合并过近的细碎支撑区域（mm），减少 PVA 拉丝空走。">区域闭合半径 mm</label>
                  <input id="prusaSupportClosingRadius" type="number" min="0" step="0.1" value="{prusa_num('prusa_support_closing_radius', DEFAULT_PRUSA_SUPPORT_CLOSING_RADIUS_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportPauseSafeLift" class="tooltipLabel" data-tooltip="PVA 支撑打完后，抬升至高于 PVA 顶面该高度再移至侧方换料位。">换料安全抬升 mm</label>
                  <input id="prusaSupportPauseSafeLift" type="number" min="5" step="1" value="{prusa_num('prusa_support_pause_safe_lift', DEFAULT_PRUSA_SUPPORT_PAUSE_SAFE_LIFT_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportPauseParkOffsetX" class="tooltipLabel" data-tooltip="换料暂停停靠点相对 PVA 末点的 X 偏移（mm），移出工件正上方方便手动换料。">换料停靠 ΔX mm</label>
                  <input id="prusaSupportPauseParkOffsetX" type="number" step="1" value="{prusa_num('prusa_support_pause_park_offset_x', DEFAULT_PRUSA_SUPPORT_PAUSE_PARK_OFFSET_X_MM)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaSupportPauseParkOffsetY" class="tooltipLabel" data-tooltip="换料暂停停靠点相对 PVA 末点的 Y 偏移（mm）。">换料停靠 ΔY mm</label>
                  <input id="prusaSupportPauseParkOffsetY" type="number" step="1" value="{prusa_num('prusa_support_pause_park_offset_y', DEFAULT_PRUSA_SUPPORT_PAUSE_PARK_OFFSET_Y_MM)}">
                </div>
              </div>
              <div class="supportFlagsGrid">
                <label for="prusaSupportStageBeforePart" class="tooltipLabel checkboxLabel" data-tooltip="先一次性打印全部 PVA 水溶支撑并插入换料暂停事件，换装 PLA 后再打印主体（无二次 Primeline）。"><input id="prusaSupportStageBeforePart" type="checkbox"{prusa_checked('prusa_support_stage_before_part', True)}> 先打完支撑后暂停换料</label>
                <label for="prusaSupportBuildplateOnly" class="tooltipLabel checkboxLabel" data-tooltip="仅生成直接从打印平台生长的支撑，确保阶段 1 可物理前置打印。"><input id="prusaSupportBuildplateOnly" type="checkbox"{prusa_checked('prusa_support_buildplate_only', True)}> 仅从打印平台生长</label>
                <label for="prusaSupportSynchronizeLayers" class="tooltipLabel checkboxLabel" data-tooltip="与 Z=0 零间距配合，强制支撑层严格对齐主体 0.5 mm 整数层网格。"><input id="prusaSupportSynchronizeLayers" type="checkbox"{prusa_checked('prusa_support_synchronize_layers', True)}> 同步主体层高</label>
                <label for="prusaSupportWithSheath" class="tooltipLabel checkboxLabel" data-tooltip="大口径（2.0 mm）强烈建议关闭外鞘：1 圈 2 mm 实心外墙会封死内部通水孔道导致极难溶解。"><input id="prusaSupportWithSheath" type="checkbox"{prusa_checked('prusa_support_with_sheath', False)}> 封闭外鞘（不推荐）</label>
              </div>
              <div id="prusaSupportSummary" class="solubleSupportSummary" hidden></div>
            </div>
            <div class="prusaFeatureToggle" hidden data-raft-hidden="true">
              <label for="prusaRaftEnabled" class="tooltipLabel checkboxLabel" data-tooltip="在零件底部生成可剥离的 Prusa 筏层，以改善首层附着与底面稳定性；不会额外生成悬垂支撑。"><input id="prusaRaftEnabled" type="checkbox"> Prusa 筏层</label>
            </div>
            <div id="prusaRaftSettings" class="prusaSettingsGrid prusaSubSettings" hidden data-raft-hidden="true">
              <div class="fieldGroup fieldGroupWide">
                <label for="prusaRaftAutoContact" class="tooltipLabel checkboxLabel" data-tooltip="勾选时由 Prusa 自动计算接触筏层的层高、填充和线宽；取消后使用下面的手动测试参数。"><input id="prusaRaftAutoContact" type="checkbox" checked> 自动计算接触筏层</label>
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftLayers" class="tooltipLabel" data-tooltip="筏层的打印层数。层数越多，筏层越稳固，但材料和时间也会增加。">筏层数</label>
                <input id="prusaRaftLayers" type="number" min="1" step="1" value="{DEFAULT_PRUSA_RAFT_LAYER_COUNT}">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftExpansion" class="tooltipLabel" data-tooltip="筏层相对模型轮廓向外扩展的距离，用于增加与打印平台的接触面积。">筏层外扩 mm</label>
                <input id="prusaRaftExpansion" type="number" min="0" step="0.1" value="{DEFAULT_PRUSA_RAFT_EXPANSION_MM:g}">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftFirstLayerDensity" class="tooltipLabel" data-tooltip="筏层第一层的填充密度。较高密度通常能提升与打印平台的附着。">首层密度 %</label>
                <input id="prusaRaftFirstLayerDensity" type="number" min="10" max="100" step="1" value="{DEFAULT_PRUSA_RAFT_FIRST_LAYER_DENSITY_PERCENT:g}">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftFirstLayerExpansion" class="tooltipLabel" data-tooltip="仅对筏层第一层增加的额外外扩距离，可进一步提高底部附着面积。">首层额外外扩 mm</label>
                <input id="prusaRaftFirstLayerExpansion" type="number" min="0" step="0.1" value="{DEFAULT_PRUSA_RAFT_FIRST_LAYER_EXPANSION_MM:g}">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftContactDistance" class="tooltipLabel" data-tooltip="零件与筏层之间的 Z 向间隙。数值越大越易剥离，但底面支撑越弱；建议从 0.25 mm 开始实测。">可剥离间隙 mm</label>
                <input id="prusaRaftContactDistance" type="number" min="0" step="0.01" value="{DEFAULT_PRUSA_RAFT_CONTACT_DISTANCE_MM:g}">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftContactLayerHeight" class="tooltipLabel" data-tooltip="仅在取消自动计算时生效。接触筏层是靠近零件的一层，建议先测试 0.5、0.75 和 1.0 mm。">接触层高度 mm</label>
                <input id="prusaRaftContactLayerHeight" type="number" min="0.1" max="2" step="0.05" value="0.75">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftContactDensity" class="tooltipLabel" data-tooltip="仅在取消自动计算时生效。接触层填充密度，建议保持 100% 以优先保证与下层筏层的接触。">接触层密度 %</label>
                <input id="prusaRaftContactDensity" type="number" min="10" max="100" step="1" value="100">
              </div>
              <div class="fieldGroup">
                <label for="prusaRaftContactExtrusionWidth" class="tooltipLabel" data-tooltip="仅在取消自动计算时生效。只改变接触筏层线宽，不改变零件打印线宽；建议先测试 1.0~1.5 mm。">接触层线宽 mm</label>
                <input id="prusaRaftContactExtrusionWidth" type="number" min="0.1" max="4" step="0.1" value="1.5">
              </div>
            </div>
            <div class="prusaFeatureToggle">
              <label for="prusaSkirtEnabled" class="tooltipLabel checkboxLabel" data-tooltip="在打印开始时生成 Prusa 裙边。开启后可直接调整裙边圈数、距离、高度和最小长度；默认关闭。"><input id="prusaSkirtEnabled" type="checkbox"> Prusa 裙边</label>
            </div>
            <div id="prusaSkirtSettings" class="prusaSettingsGrid prusaSubSettings" hidden>
              <div class="fieldGroup">
                <label for="prusaSkirtLoops">裙边圈数</label>
                <input id="prusaSkirtLoops" type="number" min="0" step="1" value="1">
              </div>
              <div class="fieldGroup">
                <label for="prusaSkirtDistance">裙边距离 mm</label>
                <input id="prusaSkirtDistance" type="number" min="0" step="0.1" value="6">
              </div>
              <div class="fieldGroup">
                <label for="prusaSkirtHeight">裙边高度 层</label>
                <input id="prusaSkirtHeight" type="number" min="0" step="1" value="1">
              </div>
              <div class="fieldGroup">
                <label for="prusaMinSkirtLength">最小裙边长度 mm</label>
                <input id="prusaMinSkirtLength" type="number" min="0" step="1" value="10">
              </div>
            </div>
            <details id="prusaAdvancedSettings" class="advancedSettings">
              <summary>Prusa 高级几何与路径设置</summary>
              <section class="prusaAdvancedGroup">
                <h4>轮廓与尺寸</h4>
                <div class="prusaSettingsGrid">
                  <div class="fieldGroup">
                  <label for="prusaPerimeterGenerator" class="tooltipLabel" data-tooltip="Arachne 会通过变线宽填补薄壁和窄区；Classic 保持更固定的线宽，结果更可预测。">轮廓生成器</label>
                  <select id="prusaPerimeterGenerator">
                    <option value="arachne" selected>Arachne（变线宽）</option>
                    <option value="classic">Classic（固定线宽）</option>
                  </select>
                  </div>
                  <div class="compactOptions">
                    <label for="prusaGapFillEnabled" class="tooltipLabel checkboxLabel" data-tooltip="让 Prusa 在常规轮廓无法覆盖的窄缝中生成额外填充路径。关闭可减少细小短路径。"><input id="prusaGapFillEnabled" type="checkbox" checked> 启用 Gap fill</label>
                  </div>
                  <div class="fieldGroup">
                  <label for="prusaExternalPerimeterWidth" class="tooltipLabel" data-tooltip="最外侧轮廓的目标线宽，直接影响外观、尺寸精度与边缘强度。留空使用 Prusa 默认。">外轮廓线宽 mm</label>
                  <input id="prusaExternalPerimeterWidth" type="number" min="0.001" step="0.001" placeholder="Prusa 默认">
                  </div>
                  <div class="fieldGroup">
                  <label for="prusaPerimeterWidth" class="tooltipLabel" data-tooltip="内侧轮廓的目标线宽。留空时由 Prusa 根据名义线宽和层高自动计算。">内轮廓线宽 mm</label>
                  <input id="prusaPerimeterWidth" type="number" min="0.001" step="0.001" placeholder="Prusa 默认">
                  </div>
                  <div class="fieldGroup">
                  <label for="prusaInfillWidth" class="tooltipLabel" data-tooltip="内部填充的目标线宽。可单独调整填充效率与实体内部的覆盖效果；留空使用 Prusa 默认。">填充线宽 mm</label>
                  <input id="prusaInfillWidth" type="number" min="0.001" step="0.001" placeholder="Prusa 默认">
                  </div>
                  <div class="fieldGroup">
                  <label for="prusaXySizeCompensation" class="tooltipLabel" data-tooltip="整体补偿模型的 XY 尺寸：正值向外扩张，负值向内收缩。用于校准材料收缩或实际线宽偏差。">XY 尺寸补偿 mm</label>
                  <input id="prusaXySizeCompensation" type="number" step="0.01" value="0">
                  </div>
                  <div class="fieldGroup">
                  <label for="prusaElephantFootCompensation" class="tooltipLabel" data-tooltip="削减首层外缘因挤压变宽产生的象脚。只在首层尺寸偏大或边缘鼓起时增加。">象脚补偿 mm</label>
                  <input id="prusaElephantFootCompensation" type="number" min="0" step="0.01" value="0">
                  </div>
                </div>
              </section>
              <section class="prusaAdvancedGroup">
                <h4>填充连接</h4>
                <div class="prusaSettingsGrid">
                  <div class="fieldGroup">
                    <label for="prusaInfillAnchor" class="tooltipLabel" data-tooltip="填充连接到轮廓时采用的目标锚定长度。较大可提高连接可靠性，但会让轮廓附近堆料更多；留空使用 Prusa 默认。">填充锚定长度 mm</label>
                    <input id="prusaInfillAnchor" type="number" min="0" step="0.1" placeholder="Prusa 默认">
                  </div>
                  <div class="fieldGroup">
                    <label for="prusaInfillAnchorMax" class="tooltipLabel" data-tooltip="限制填充连接轮廓时允许使用的最大锚定长度，避免为连接而沿轮廓走得过远；留空使用 Prusa 默认。">最大锚定长度 mm</label>
                    <input id="prusaInfillAnchorMax" type="number" min="0" step="0.1" placeholder="Prusa 默认">
                  </div>
                </div>
              </section>
              <section class="prusaAdvancedGroup">
                <h4>空移与接缝</h4>
                <div class="prusaSettingsGrid">
                  <div class="fieldGroup">
                  <label for="prusaAvoidCrossingMaxDetour" class="tooltipLabel" data-tooltip="Prusa 为避免空移跨越轮廓时允许的最大绕行距离。0 表示不限制；较小值可减少绕行，但可能更常跨越轮廓。">空移最大绕行 mm</label>
                  <input id="prusaAvoidCrossingMaxDetour" type="number" min="0" step="0.1" value="0">
                  </div>
                  <div class="fieldGroup">
                  <label for="prusaSeamPosition" class="tooltipLabel" data-tooltip="每层轮廓起止点的布置策略。启用「最小travel」时，底层规划强制按最小空移就近切入，覆盖此处设置；仅在关闭「最小travel」时按此选项生效。">Z 接缝位置</label>
                  <select id="prusaSeamPosition">
                    <option value="aligned">对齐</option>
                    <option value="nearest" selected>最近</option>
                    <option value="rear">后侧</option>
                    <option value="random">随机</option>
                  </select>
                  </div>
                </div>
              </section>
            </details>
            </div>
          </div>

          <div id="pyslmNativeSettings" hidden>
            <h3>PySLM 原生扫描参数</h3>
            <div class="grid">
              <div>
                <label for="pyslmInfillPattern">基础填充方向</label>
                <select id="pyslmInfillPattern">
                  <option value="zigzag_horizontal" selected>横向 Zigzag</option>
                  <option value="zigzag_vertical">竖向 Zigzag</option>
                  <option value="zigzag_plus45">+45° Zigzag</option>
                  <option value="zigzag_minus45">-45° Zigzag</option>
                  <option value="isotropic">各向同性填充</option>
                </select>
              </div>
              <div>
                <label for="pyslmInfillDensity">填充率 %</label>
                <input id="pyslmInfillDensity" type="number" min="0" max="100" step="1" value="{DEFAULT_RESIN_INFILL_DENSITY_PERCENT:g}">
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmPerimeterCount">边界圈数</label>
                <input id="pyslmPerimeterCount" type="number" min="1" step="1" value="2">
              </div>
              <div>
                <label for="pyslmContourInfillOverlap">轮廓与填充搭边 %</label>
                <input id="pyslmContourInfillOverlap" type="number" min="0" max="99" step="0.1" value="{DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT:g}">
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmInfillOverlap">填充线间搭边 %</label>
                <input id="pyslmInfillOverlap" type="number" min="0" max="99" step="0.1" value="{DEFAULT_UI_RESIN_INFILL_OVERLAP_PERCENT:g}">
              </div>
              <div class="compactOptions">
                <label class="checkboxLabel"><input id="pyslmPrintPerimeters" type="checkbox" checked> 打印内外轮廓</label>
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmHatcher" title="决定 PySLM 使用基础、条带或岛状扫描组织方式。">PySLM 填充策略</label>
                <select id="pyslmHatcher" name="pyslmHatcher">
                  <option value="basic" selected>基础直线填充</option>
                  <option value="stripe">条带填充</option>
                  <option value="island">岛状填充</option>
                  <option value="basic_island">基础岛状填充</option>
                </select>
              </div>
              <div>
                <label for="pyslmHatchSort">扫描线排序</label>
                <select id="pyslmHatchSort" name="pyslmHatchSort">
                  <option value="none" selected>PySLM 默认</option>
                  <option value="alternate">交替方向</option>
                  <option value="unidirectional">单向扫描</option>
                  <option value="linear">线性排序</option>
                  <option value="directional">方向交替</option>
                </select>
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmHatchAngle">填充角度 °</label>
                <input id="pyslmHatchAngle" name="pyslmHatchAngle" type="number" min="-180" max="180" step="0.1" placeholder="自动">
              </div>
              <div>
                <label for="pyslmLayerAngleIncrement">层间角度增量 °</label>
                <input id="pyslmLayerAngleIncrement" name="pyslmLayerAngleIncrement" type="number" step="0.1" value="{pyslm_defaults.layer_angle_increment:g}">
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmHatchDistance">填充线间距 mm</label>
                <input id="pyslmHatchDistance" name="pyslmHatchDistance" type="number" min="0" step="0.001" placeholder="自动">
              </div>
              <div>
                <label for="pyslmContourOffset">轮廓偏移 mm</label>
                <input id="pyslmContourOffset" name="pyslmContourOffset" type="number" min="0" step="0.001" placeholder="自动">
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmSpotCompensation">光斑补偿 mm</label>
                <input id="pyslmSpotCompensation" name="pyslmSpotCompensation" type="number" min="0" step="0.001" placeholder="自动">
              </div>
              <div>
                <label for="pyslmVolumeOffset">体积填充偏移 mm</label>
                <input id="pyslmVolumeOffset" name="pyslmVolumeOffset" type="number" step="0.001" placeholder="自动">
              </div>
            </div>
            <div class="grid">
              <div>
                <label for="pyslmOuterContours">外轮廓数量</label>
                <input id="pyslmOuterContours" name="pyslmOuterContours" type="number" min="0" step="1" placeholder="自动">
              </div>
              <div>
                <label for="pyslmInnerContours">内轮廓数量</label>
                <input id="pyslmInnerContours" name="pyslmInnerContours" type="number" min="0" step="1" placeholder="自动">
              </div>
            </div>
            <details id="pyslmPatternSettings" class="advancedSettings">
              <summary>条带/岛状参数（自动）</summary>
              <label class="checkboxLabel" title="启用后根据树脂层高和线宽重新计算下面的推荐值。"><input id="pyslmPatternAuto" type="checkbox" checked> 自动设置条带/岛状参数</label>
              <div class="grid">
              <div>
                <label for="pyslmStripeWidth">条带宽度 mm</label>
                <input id="pyslmStripeWidth" name="pyslmStripeWidth" type="number" min="0.001" step="0.1" value="{pyslm_strategy_defaults.width:g}">
              </div>
              <div>
                <label for="pyslmStripeOverlap">条带重叠 mm</label>
                <input id="pyslmStripeOverlap" name="pyslmStripeOverlap" type="number" min="0" step="0.1" value="{pyslm_strategy_defaults.overlap:g}">
              </div>
              </div>
              <div class="grid">
              <div>
                <label for="pyslmStripeOffset">条带平移系数</label>
                <input id="pyslmStripeOffset" name="pyslmStripeOffset" type="number" min="0" step="0.05" value="{pyslm_strategy_defaults.offset:g}">
              </div>
              <div>
                <label for="pyslmIslandWidth">岛状宽度 mm</label>
                <input id="pyslmIslandWidth" name="pyslmIslandWidth" type="number" min="0.001" step="0.1" value="{pyslm_strategy_defaults.width:g}">
              </div>
              </div>
              <div class="grid">
              <div>
                <label for="pyslmIslandOverlap">岛状重叠 mm</label>
                <input id="pyslmIslandOverlap" name="pyslmIslandOverlap" type="number" min="0" step="0.1" value="{pyslm_strategy_defaults.overlap:g}">
              </div>
              <div>
                <label for="pyslmIslandOffset">岛状平移系数</label>
                <input id="pyslmIslandOffset" name="pyslmIslandOffset" type="number" min="0" step="0.05" value="{pyslm_strategy_defaults.offset:g}">
              </div>
              </div>
            </details>
            <div class="grid">
              <div>
                <label for="pyslmSimplificationFactor">切层边界简化 mm</label>
                <input id="pyslmSimplificationFactor" name="pyslmSimplificationFactor" type="number" min="0" step="0.001" placeholder="关闭">
              </div>
              <div>
                <label for="pyslmSimplificationMode">简化模式</label>
                <select id="pyslmSimplificationMode" name="pyslmSimplificationMode">
                  <option value="absolute" selected>绝对距离</option>
                  <option value="bound">按边界尺度</option>
                </select>
              </div>
            </div>
            <div class="prusaToggleStrip">
              <label class="checkboxLabel"><input id="pyslmScanContourFirst" type="checkbox" checked> 轮廓优先扫描</label>
              <label class="checkboxLabel"><input id="pyslmFixPolygons" type="checkbox" checked> 修复切层多边形</label>
              <label class="checkboxLabel"><input id="pyslmSimplificationPreserveTopology" type="checkbox" checked> 保持拓扑结构</label>
            </div>
          </div>

          <div id="legacyNativeSettings" hidden>
          <h3>Legacy 兼容 / 实验参数</h3>
          <div class="bandGrid compactGrid">
            <div class="fieldGroup span-4">
              <label class="labelWithHelp" for="planningLineWidth">实测压平线宽 mm
                <span class="helpTip" tabindex="0" data-tooltip="仅项目原生内核使用：用于树脂轨迹间距、搭边计算和实际铺展预览；不会修改 NPZ 中的名义线宽，也不会改变挤出倍率。">?</span>
              </label>
              <input id="planningLineWidth" name="planningLineWidth" type="number" min="0.001" step="0.001" value="{DEFAULT_RESIN_PLANNING_LINE_WIDTH_MM}">
            </div>
            <div class="fieldGroup span-4">
              <label for="perimeterCount">边界圈数</label>
              <input id="perimeterCount" name="perimeterCount" type="number" min="1" step="1" value="2">
            </div>
          </div>
          <div id="legacyInfillControl" class="bandGrid compactGrid">
            <div class="fieldGroup span-4">
              <label for="infillPattern" title="各向同性填充在 Legacy/PySLM 中使用固定的 45°、0°、-45°、90° 循环；Prusa 链路使用 90°、45°、-45°、0° 循环。">树脂填充路径</label>
              <select id="infillPattern" name="infillPattern">
                <option value="zigzag_horizontal" selected>横向 Zigzag</option>
                <option value="zigzag_vertical">竖向 Zigzag</option>
                <option value="zigzag_plus45">+45° Zigzag</option>
                <option value="zigzag_minus45">-45° Zigzag</option>
                <option value="isotropic">各向同性填充</option>
                <option value="triangles">三角填充</option>
                <option value="concentric">同心轮廓填充</option>
              </select>
              <div id="infillSafetyNote" class="notice warning"></div>
            </div>
            <div class="compactOptions span-8">
              <label class="checkboxLabel" title="关闭时保留现有填充几何与路径规划，仅不输出内外轮廓路径"><input id="printPerimeters" type="checkbox" checked> 打印内外轮廓</label>
              <label class="checkboxLabel" title="仅项目原生内核使用；Prusa 使用自身的路径排序与连接策略。"><input id="trianglePathOptimization" type="checkbox" checked> 三角形填充路径优化</label>
              <label class="checkboxLabel" title="仅项目原生内核使用；Prusa 使用自身的路径排序与连接策略。"><input id="zigzagPathOptimization" type="checkbox" checked> 之字形填充路径优化</label>
            </div>
          </div>

          <div class="bandGrid">
            <div class="fieldGroup span-4">
              <label for="infillDensity">填充率 %</label>
              <input id="infillDensity" name="infillDensity" type="number" min="0" max="100" step="1" value="{DEFAULT_RESIN_INFILL_DENSITY_PERCENT:g}">
            </div>
            <div class="fieldGroup span-4">
              <label class="labelWithHelp" for="infillOverlap">填充线间搭边 %
                <span class="helpTip" tabindex="0" data-tooltip="仅项目原生与 PySLM 使用。Prusa 的实体填充线距由线宽和填充率决定，没有相同的独立参数。">?</span>
              </label>
              <input id="infillOverlap" name="infillOverlap" type="number" min="0" max="99" step="0.1" value="{DEFAULT_UI_RESIN_INFILL_OVERLAP_PERCENT:g}">
            </div>
            <div class="fieldGroup span-4">
              <label class="labelWithHelp" for="contourInfillOverlap">轮廓与填充搭边 %
                <span class="helpTip" tabindex="0" data-tooltip="Prusa 会映射为原生 infill_overlap（填充与最内层轮廓的搭边）；不改变填充线之间的线距。">?</span>
              </label>
              <input id="contourInfillOverlap" name="contourInfillOverlap" type="number" min="0" max="99" step="0.1" value="{DEFAULT_RESIN_CONTOUR_INFILL_OVERLAP_PERCENT:g}">
            </div>
          </div>
          </div>

        </div>

        <details id="coreProcessSettings" class="advancedSettings processCoreSettings">
          <summary>Core 导出参数</summary>

          <div class="coreMaterialColumns">
          <section class="prusaAdvancedGroup">
            <h4>树脂</h4>
            <div class="coreParameterSubgroup">
              <h5>基础参数</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreResinLayerHeight">层高 mm</label><input id="coreResinLayerHeight" type="number" min="0.001" step="0.001" value="0.5"></div>
                <div class="fieldGroup"><label for="coreResinExtrusionScale">挤出倍率</label><input id="coreResinExtrusionScale" type="number" min="0" step="0.001" value="1"></div>
                <div class="fieldGroup"><label for="coreResinTemp">温度 °C</label><input id="coreResinTemp" type="number" min="0" max="500" step="1" value="240"></div>
                <div class="fieldGroup"><label for="coreResinEOverride">E/mm 覆盖</label><input id="coreResinEOverride" type="number" min="0" step="0.001" placeholder="默认"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5>打印速度</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreResinFeed">常规速度 mm/s</label><input id="coreResinFeed" type="number" min="0.001" step="0.001" value="10"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5>首层参数</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreResinFirstLayerFeed">首层速度 mm/s</label><input id="coreResinFirstLayerFeed" type="number" min="0.001" step="0.001" value="10"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5 title="层首预挤出与层末回抽仅覆盖每层实体首尾路径（不含 Primeline），留空沿用常规值，0 取消。">预挤出 / 回抽</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreResinPrimeLength">预挤出长度 mm</label><input id="coreResinPrimeLength" type="number" min="0" step="0.001" value="18"></div>
                <div class="fieldGroup"><label for="coreResinPrimeSpeed">预挤出速度 mm/s</label><input id="coreResinPrimeSpeed" type="number" min="0.001" step="0.001" value="15"></div>
                <div class="fieldGroup"><label for="coreResinRetractLength">回抽长度 mm</label><input id="coreResinRetractLength" type="number" min="0" step="0.001" value="15"></div>
                <div class="fieldGroup"><label for="coreResinRetractSpeed">回抽速度 mm/s</label><input id="coreResinRetractSpeed" type="number" min="0.001" step="0.001" value="30"></div>
                <div class="fieldGroup"><label for="coreResinLayerStartPrime" title="每层实体第一条树脂路径前的预挤出量，留空沿用常规长度，0 取消">层首预挤出 mm</label><input id="coreResinLayerStartPrime" type="number" min="0" step="0.001" placeholder="沿用常规"></div>
                <div class="fieldGroup"><label for="coreResinLayerEndRetract" title="每层实体最后一条树脂路径后的回抽量，留空沿用常规长度，0 取消">层末回抽 mm</label><input id="coreResinLayerEndRetract" type="number" min="0" step="0.001" placeholder="沿用常规"></div>
                <div class="fieldGroup"><label for="coreResinCoastDistance">末端停料 mm</label><input id="coreResinCoastDistance" type="number" min="0" step="0.001" value="5"></div>
                <div class="fieldGroup"><label for="coreResinLayerLastCoastDistance">层末停料 mm</label><input id="coreResinLayerLastCoastDistance" type="number" min="0" step="0.001" value="7"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5 title="仅作用于 PVA 水溶支撑阶段（Stage 0）导出的 Core NPZ 数值，普通树脂（PLA）本体层沿用上方常规参数，不改变任何接口。">水溶支撑（PVA）独立参数</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreResinPvaExtrusionScale" title="PVA 支撑层独立挤出倍率（推荐 1.08 增强压实防拐角拉脱），不影响普通树脂。">PVA 挤出倍率</label><input id="coreResinPvaExtrusionScale" type="number" min="0" step="0.01" value="1.08"></div>
                <div class="fieldGroup"><label for="coreResinPvaFeed" title="PVA 支撑层常规打印速率（参考树脂速度，推荐 10 mm/s；首层自动取首层速度与该值的较小值）。">PVA 速率 mm/s</label><input id="coreResinPvaFeed" type="number" min="0.5" step="0.5" value="10"></div>
                <div class="fieldGroup"><label for="coreResinPvaCornerMinSpeedRatio" title="PVA 拐角处按曲率自动平滑降速的最低速度比例（默认 0.35，即 10 mm/s 拐角降至 3.5 mm/s）。">PVA 拐角速比</label><input id="coreResinPvaCornerMinSpeedRatio" type="number" min="0.1" max="1" step="0.05" value="0.35"></div>
                <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreResinPvaCornerSlowdown" title="仅在 PVA 支撑拐角处按曲率自动平滑降速并保持单位弧长挤出守恒，防止粘弹回缩翘角。"><input id="coreResinPvaCornerSlowdown" type="checkbox" checked> PVA 拐角降速</label></div>
              </div>
            </div>
          </section>

          <section class="prusaAdvancedGroup">
            <h4>纤维</h4>
            <div class="coreParameterSubgroup">
              <h5>基础参数</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreFiberLayerHeight">层高 mm</label><input id="coreFiberLayerHeight" type="number" min="0.001" step="0.001" value="0.1"></div>
                <div class="fieldGroup"><label for="coreFiberExtrusionScale">挤出倍率</label><input id="coreFiberExtrusionScale" type="number" min="0" step="0.001" value="1"></div>
                <div class="fieldGroup"><label for="coreFiberTemp">温度 °C</label><input id="coreFiberTemp" type="number" min="0" max="500" step="1" value="260"></div>
                <div class="fieldGroup"><label for="coreFiberStartAccel">起步加速 s</label><input id="coreFiberStartAccel" type="number" min="0.001" step="0.001" value="2"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5>打印速度</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreFiberFeed">常规速度 mm/s</label><input id="coreFiberFeed" type="number" min="0.001" step="0.001" value="10"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5>首层参数</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreFiberFirstLayerFeed">首层速度 mm/s</label><input id="coreFiberFirstLayerFeed" type="number" min="0.001" step="0.001" value="10"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5 title="在平面与曲面 XY 拐角按切平面曲率自动前瞻平滑降速并保持单位弧长送丝守恒，防止纤维拐角拉直悬空；可与下方外圈补偿叠加。">拐角曲率降速</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreFiberCornerSlowdown" title="在连续纤维路径拐角按切平面曲率自动平滑降速（默认开启），不改变单位弧长送丝。"><input id="coreFiberCornerSlowdown" type="checkbox" checked> 纤维拐角降速</label></div>
                <div class="fieldGroup"><label for="coreFiberCornerMinSpeedRatio" title="纤维拐角处按曲率自动平滑降速的最低速度比例（默认 0.35，即 10 mm/s 弯道降至 3.5 mm/s）。">纤维拐角速比</label><input id="coreFiberCornerMinSpeedRatio" type="number" min="0.1" max="1" step="0.05" value="0.35"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5 title="仅在弯曲半径小于直道判定半径的拐角平滑提升至外圈弧长挤出，直线/近似直线保持原挤出倍率。">拐角外圈挤出补偿</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreFiberCornerOuterArcCompensation"><input id="coreFiberCornerOuterArcCompensation" type="checkbox"> 启用拐角外圈补偿</label></div>
                <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreFiberCornerCapExtrusionRate"><input id="coreFiberCornerCapExtrusionRate" type="checkbox" checked> 拐角送丝速率封顶</label></div>
                <div class="fieldGroup"><label for="coreFiberCornerEffectiveHalfWidth">有效半宽 mm</label><input id="coreFiberCornerEffectiveHalfWidth" type="number" min="0" max="50" step="0.05" value="0.5"></div>
                <div class="fieldGroup"><label for="coreFiberCornerStraightRadius">直道判定半径 mm</label><input id="coreFiberCornerStraightRadius" type="number" min="0.1" max="1000" step="0.5" value="15"></div>
                <div class="fieldGroup"><label for="coreFiberCornerFullRadius">满补偿半径 mm</label><input id="coreFiberCornerFullRadius" type="number" min="0.1" max="1000" step="0.5" value="8"></div>
                <div class="fieldGroup"><label for="coreFiberCornerMaxExtrusionScale">最大挤出倍率</label><input id="coreFiberCornerMaxExtrusionScale" type="number" min="1" max="5" step="0.05" value="1.25"></div>
                <div class="fieldGroup"><label for="coreFiberCornerCurvatureWindow">曲率滑窗 mm</label><input id="coreFiberCornerCurvatureWindow" type="number" min="0.1" max="50" step="0.1" value="1.5"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5 title="每条纤维路径开始前，先空移至从起点向零件外延外扩 X 且抬高 X 的切入点，再沿 1/4 圆弧以纤维起始切入速度零挤出切入起点，避免预留纤维丝堆叠。">起始切入（1/4 圆弧）</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreFiberLeadInEnabled"><input id="coreFiberLeadInEnabled" type="checkbox"> 启用纤维起始切入</label></div>
                <div class="fieldGroup"><label for="coreFiberLeadInDistance">纤维起始切入距离 mm</label><input id="coreFiberLeadInDistance" type="number" min="0" max="50" step="0.5" value="3"></div>
                <div class="fieldGroup"><label for="coreFiberLeadInFeed">纤维起始切入速度 mm/s</label><input id="coreFiberLeadInFeed" type="number" min="0.001" max="100" step="0.5" value="5"></div>
              </div>
            </div>
          </section>
          </div>

          <section class="prusaAdvancedGroup coreTravelPanel">
            <h4>空走与起始姿态</h4>
            <div class="coreParameterSubgroup">
              <h5>空走速度</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreTravelFeed">常规空走 mm/s</label><input id="coreTravelFeed" type="number" min="0.001" step="0.001" value="10"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5>首层参数</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="coreFirstLayerTravelFeed">首层空走 mm/s</label><input id="coreFirstLayerTravelFeed" type="number" min="0.001" step="0.001" value="10"></div>
              </div>
            </div>
            <div class="coreParameterSubgroup">
              <h5>起始姿态与等待</h5>
              <div class="prusaSettingsGrid">
                <div class="fieldGroup"><label for="corePrimeSettle">预挤出稳定等待 s</label><input id="corePrimeSettle" type="number" min="0" step="0.001" value="0.5"></div>
                <div class="fieldGroup"><label for="coreDefaultA">默认 A °</label><input id="coreDefaultA" type="number" min="-360" max="360" step="0.001" value="0"></div>
                <div class="fieldGroup"><label for="coreDefaultB">默认 B °</label><input id="coreDefaultB" type="number" min="-360" max="360" step="0.001" value="0"></div>
                <div class="fieldGroup"><label for="coreDefaultC">默认 C °</label><input id="coreDefaultC" type="number" min="-360" max="360" step="0.001" value="0"></div>
              </div>
            </div>
          </section>

          <section class="prusaAdvancedGroup">
            <h4 title="X/Y 均相对于打印平面原点 (0, 0)；勾选置中后将自动把零件几何中心对齐到打印平板中心。">打印平面与 Primeline</h4>
            <div class="prusaSettingsGrid">
              <div class="fieldGroup"><label for="coreBuildPlateX">打印平板 X mm</label><input id="coreBuildPlateX" type="number" min="1" step="0.1" value="250"></div>
              <div class="fieldGroup"><label for="coreBuildPlateY">打印平板 Y mm</label><input id="coreBuildPlateY" type="number" min="1" step="0.1" value="250"></div>
              <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreCenterPartOnBuildPlate"><input id="coreCenterPartOnBuildPlate" type="checkbox" checked> 零件相对打印平面置中</label></div>
              <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="corePrimelineEnabled"><input id="corePrimelineEnabled" type="checkbox" checked> 打印 Primeline</label></div>
              <div class="fieldGroup"><label for="corePartPositionX">零件原点 X mm</label><input id="corePartPositionX" type="number" step="0.001" value="125"></div>
              <div class="fieldGroup"><label for="corePartPositionY">零件原点 Y mm</label><input id="corePartPositionY" type="number" step="0.001" value="125"></div>
              <div class="fieldGroup"><label for="corePrimelinePositionX">Primeline X mm</label><input id="corePrimelinePositionX" type="number" step="0.001" value="0"></div>
              <div class="fieldGroup"><label for="corePrimelinePositionY">Primeline Y mm</label><input id="corePrimelinePositionY" type="number" step="0.001" value="-10"></div>
            </div>
          </section>

          <section class="prusaAdvancedGroup">
            <h4 title="TCP 姿态角速度按 KUKA A-Z / B-Y / C-X 对应四元数最短转角计算；25 °/s 是离线 Core 的工程默认值。">姿态与路径平滑</h4>
            <div class="prusaSettingsGrid">
              <div class="fieldGroup"><label for="coreDt">采样周期 dt s</label><input id="coreDt" type="number" min="0.0001" step="0.0001" value="0.004"></div>
              <div class="fieldGroup"><label for="coreMaxTcpOrientationSpeed">TCP 姿态最大角速度 °/s</label><input id="coreMaxTcpOrientationSpeed" type="number" min="0.001" step="0.1" value="25"></div>
              <div class="fieldGroup"><label for="coreCornerAngle">拐角角度阈值 °</label><input id="coreCornerAngle" type="number" min="0" step="0.1" value="45"></div>
              <div class="fieldGroup"><label for="coreCornerRetreatRatio">拐角回退比例</label><input id="coreCornerRetreatRatio" type="number" min="0" max="1" step="0.001" value="0.65"></div>
              <div class="fieldGroup"><label for="coreSplineMaxError">Spline 最大误差 mm</label><input id="coreSplineMaxError" type="number" min="0" step="0.001" value="0.1"></div>
              <div class="fieldGroup"><label for="coreSplineMaxAngle">Spline 最大转角 °</label><input id="coreSplineMaxAngle" type="number" min="0" step="0.1" value="45"></div>
              <div class="fieldGroup"><label for="coreSourceMergeDistance">源段合并距离 mm</label><input id="coreSourceMergeDistance" type="number" min="0" step="0.001" value="0.04"></div>
              <div class="fieldGroup"><label for="coreCornerRetreatMax">拐角最大回退 mm</label><input id="coreCornerRetreatMax" type="number" min="0" step="0.001" value="0.4"></div>
              <div class="fieldGroup"><label for="coreCornerBlendSegments">拐角平滑段数</label><input id="coreCornerBlendSegments" type="number" min="2" step="1" value="8"></div>
              <div class="fieldGroup"><label for="coreDensity">Spline 密度</label><input id="coreDensity" type="number" min="0" step="1" value="0"></div>
              <div class="fieldGroup"><label for="coreDegree">Spline 阶数</label><input id="coreDegree" type="number" min="1" step="1" value="3"></div>
              <div class="fieldGroup"><label for="coreMaxFitPoints">单段最大拟合点数</label><input id="coreMaxFitPoints" type="number" min="2" step="1" value="20000"></div>
            </div>
          </section>

          <section class="prusaAdvancedGroup">
            <h4 title="机器喷头偏置由上位机现场注入；离线切片器固定输出零偏置基础轨迹。">现场动作与导出注入</h4>
            <div class="prusaSettingsGrid">
              <div class="fieldGroup"><label for="coreToolSafeLift">换头安全抬升 mm</label><input id="coreToolSafeLift" type="number" min="0" step="0.001" value="20"></div>
              <div class="fieldGroup"><label for="coreCutLift">CUT 抬升 mm</label><input id="coreCutLift" type="number" min="0" step="0.001" value="20"></div>
              <div class="fieldGroup"><label for="coreCutRetractRatio">CUT 回抽比例</label><input id="coreCutRetractRatio" type="number" min="0" step="0.05" value="0.5"></div>
              <div class="fieldGroup"><label for="coreCutRetractDelay">剪切完成到回抽延时 s</label><input id="coreCutRetractDelay" type="number" min="0" step="0.001" value="0.5"></div>
              <div class="fieldGroup"><label for="coreCutTravelDelay">回抽完成到横移延时 s</label><input id="coreCutTravelDelay" type="number" min="0" step="0.001" value="1"></div>
              <div class="fieldGroup"><label for="coreInitialTool">初始工具 ID</label><input id="coreInitialTool" type="number" min="0" step="1" value="2"></div>
              <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreEnableExtrudeWait"><input id="coreEnableExtrudeWait" type="checkbox" checked> 启用挤出等待</label></div>
              <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreTravelExtrudeOverlap"><input id="coreTravelExtrudeOverlap" type="checkbox" checked> 允许等待叠加到空走</label></div>
              <div class="fieldGroup compactOptions"><label class="checkboxLabel" for="coreCutAbsoluteE"><input id="coreCutAbsoluteE" type="checkbox" checked> CUT 使用绝对 E</label></div>
            </div>
          </section>
        </details>

        <div id="legacyProcessBand" class="formSection processBand" data-layout-band="process-action" hidden>
          <div class="bandGrid">
            <div id="legacyProcessSettings" class="span-12" hidden>
            <div class="bandGrid">
            <div class="processGroup span-4" hidden data-raft-hidden="true">
              <div class="processTitleRow">
                <h3>筏板</h3>
                <label class="checkboxLabel" title="关闭后不生成筏板层，零件层也不会为筏板向上平移"><input id="printRaft" type="checkbox" checked> 打印筏板</label>
              </div>
              <div class="grid">
                <div>
                  <label for="raftBottomOffset" title="底层筏板外扩距离 mm">底层外扩 mm</label>
                  <input id="raftBottomOffset" name="raftBottomOffset" type="number" min="0" step="0.1" value="{DEFAULT_RAFT_OUTWARD_OFFSETS_MM[0]:g}">
                </div>
                <div>
                  <label for="raftSecondOffset" title="第 2 层筏板打印外扩距离 mm">第 2 层外扩 mm</label>
                  <input id="raftSecondOffset" name="raftSecondOffset" type="number" min="0" step="0.1" value="{DEFAULT_RAFT_OUTWARD_OFFSETS_MM[1]:g}">
                </div>
              </div>
            </div>
            <div class="processGroup span-12">
              <div class="processTitleRow"><h3>曲面 Z</h3></div>
              <div class="curveFields">
                <div class="fieldGroup">
                  <label for="curveMode">Z 模式</label>
                  <select id="curveMode" name="curveMode">
                    <option value="flat">平面层</option>
                    <option value="sinusoidal">正弦曲面</option>
                  </select>
                </div>
                <div class="fieldGroup">
                  <label for="curveAmplitude" title="曲面幅值 mm">幅值 mm</label>
                  <input id="curveAmplitude" name="curveAmplitude" type="number" step="0.001" value="0">
                </div>
                <div class="fieldGroup">
                  <label for="curvePeriod" title="曲面周期 mm">周期 mm</label>
                  <input id="curvePeriod" name="curvePeriod" type="number" min="0.001" step="0.001" value="50">
                </div>
              </div>
            </div>
            </div>
            </div>
          </div>
        </div>
        <div class="drawerFooterActions">
          <button id="sliceButton" class="drawerPrimaryBtn" type="submit">导出 Prusa NPZ</button>
          <span class="drawerFooterHint">上传 STL 后点击切片并导出 Core 轨迹 NPZ</span>
        </div>
        </form>
        </div>
      </details>
      </div>

      <div class="panel slicerCard honeycombCard">
      <details id="honeycombDisclosure" class="advancedSettings slicerDisclosure">
        <summary><span>蜂窝共形设计</span><span id="honeycombDesignBadge" class="slicerKernelBadge">双正弦曲面</span></summary>
        <div class="slicerFormScroll">
        <form id="honeycombForm" onsubmit="return false;">
          <div class="formSection">
            <h3>矩形实体</h3>
            <div class="honeycombGrid3">
              <div class="fieldGroup">
                <label for="part_length_mm" class="tooltipLabel" data-tooltip="零件沿 X 方向总长度（mm），曲面波长与波数按完整 X 长度计算。">长度 X mm</label>
                <input id="part_length_mm" type="number" min="0.001" step="1" value="150">
              </div>
              <div class="fieldGroup">
                <label for="part_width_mm" class="tooltipLabel" data-tooltip="零件沿 Y 方向总宽度（mm），曲面波长与波数按完整 Y 宽度计算。">宽度 Y mm</label>
                <input id="part_width_mm" type="number" min="0.001" step="1" value="60">
              </div>
              <div class="fieldGroup">
                <label for="part_height_mm" class="tooltipLabel" data-tooltip="期望最终物理厚度（mm）。最终按当前 Core 实际树脂层高取最近整层数。">厚度 mm</label>
                <input id="part_height_mm" type="number" min="0.001" step="0.1" value="7">
              </div>
              <div class="fieldGroup">
                <label for="base_cell_size_mm" class="tooltipLabel" data-tooltip="正六边形孔洞参考边长 a（mm），连续纤维丝束按 2 mm 宽度贴壁生成。">六边形边长 mm</label>
                <input id="base_cell_size_mm" type="number" min="0.001" step="0.01" value="10">
              </div>
              <div class="fieldGroup" id="bendingPhaseField">
                <label for="continuous_course_phase" class="tooltipLabel" data-tooltip="控制蜂窝胞元相对跨中加载线的相位；斜边中点使跨中落在斜壁中点，曲面相位不变。">蜂窝相位</label>
                <select id="continuous_course_phase">
                  <option value="bending_zigzag_midline">斜边中点</option>
                  <option value="centered" selected>居中相位</option>
                </select>
              </div>
              <div class="fieldGroup" id="bendingSpanField">
                <label for="bending_span_preview_mm" class="tooltipLabel" data-tooltip="三点弯曲下支承跨度（mm）。曲面预览中以零件长度中心线为加载线、向两侧各偏置半跨度展示支撑线；切片后不展示，不改变打印路径。">弯曲跨度 mm</label>
                <input id="bending_span_preview_mm" type="number" min="0.001" step="any" value="70">
              </div>
            </div>
            <div class="honeycombSubRow">
              <div class="fieldGroup honeycombCheckPill isActive" id="doubleWallOverlapPill">
                <label for="double_wall_overlap_enabled" class="tooltipLabel checkboxLabel" data-tooltip="黄金方案 A（默认启用）：将共享水平双壁中心距由 2.0 mm 缩减为 2.0 - 搭接量以增强道间热熔合；配合「自动微调边长」可在不改外形宽度且零新增剪纤（0 碎段）的前提下使最外水平壁牢固咬入长边外框。"><input id="double_wall_overlap_enabled" type="checkbox" checked> 启用双壁搭接与外框咬合（防拉脱）</label>
              </div>
              <div id="doubleWallOverlapSettings" class="honeycombBrimInline">
                <div class="fieldGroup">
                  <label for="double_wall_overlap_mm" class="tooltipLabel" data-tooltip="内部相邻共享水平双壁的横向搭接量（mm），默认 0.20 mm（10% 道宽，对应排布距 1.80 mm）。">双壁搭接 mm</label>
                  <input id="double_wall_overlap_mm" type="number" min="0" max="0.6" step="0.05" value="0.20">
                </div>
                <div class="fieldGroup">
                  <label for="outer_frame_overlap_mm" class="tooltipLabel" data-tooltip="最外侧水平壁与矩形长边外轮廓中心线的实际重叠宽度（mm），默认 1.00 mm（50% 道宽，刚好贴合外框内沿不溢料）。">外框搭接 mm</label>
                  <input id="outer_frame_overlap_mm" type="number" min="0.25" max="1.5" step="0.05" value="1.00">
                </div>
                <label for="outer_frame_overlap_auto_fit" class="tooltipLabel checkboxLabel" data-tooltip="开启后按目标外框搭接量自动微调等效蜂窝边长（如 60 mm 宽下 9.0 -> 9.43 mm），保证整行排布、严格 0 边缘碎段与 0 新增剪纤。"><input id="outer_frame_overlap_auto_fit" type="checkbox" checked> 自动微调边长（0 碎段）</label>
              </div>
              <div id="hcOverlapHint" class="honeycombDesignSummary"></div>
              <div class="fieldGroup honeycombCheckPill isActive" id="resinStaggeredSeamPill">
                <label for="resin_staggered_seam_enabled" class="tooltipLabel checkboxLabel" data-tooltip="方案 3B（默认启用）：仅在内部共享水平双壁的树脂层按奇偶层交替变宽偏缝（如 1.5/2.5 mm 交替），使接缝每层错开 2×偏移量且总壁宽恒定、总树脂量守恒；连续纤维保持对称居中、0 悬空、0 新增剪纤。"><input id="resin_staggered_seam_enabled" type="checkbox" checked> 启用树脂奇偶层变宽偏缝（3B 错缝防撕裂）</label>
              </div>
              <div id="resinStaggeredSeamSettings" class="honeycombBrimInline">
                <div class="fieldGroup">
                  <label for="resin_staggered_seam_offset_mm" class="tooltipLabel" data-tooltip="每层树脂接缝相对双壁中线的偏移量（mm），默认 0.50 mm（奇偶层接缝总错距 1.00 mm，对应双壁丝宽 1.50 / 2.50 mm 交替）。">偏缝偏移 mm</label>
                  <input id="resin_staggered_seam_offset_mm" type="number" min="0.1" max="0.7" step="0.05" value="0.50">
                </div>
              </div>
              <div id="hcStaggeredSeamHint" class="honeycombDesignSummary"></div>
              <div class="fieldGroup honeycombCheckPill isActive" id="fiberCornerSmoothingPill">
                <label for="fiber_corner_smoothing_enabled" class="tooltipLabel checkboxLabel" data-tooltip="方案 A v2（默认启用）：按 1.5 mm 压扁纤维真实带宽解耦水平/斜壁外偏并在外偏骨架拐角生成方向无关相切圆弧（全线零 S 弯），保证双壁零重叠、完整带宽全支撑及最小弯曲半径安全，同时 Core 侧走保形采样。"><input id="fiber_corner_smoothing_enabled" type="checkbox" checked> 启用纤维拐角外偏圆弧平滑（防悬空）</label>
              </div>
              <div id="fiberCornerSmoothingSettings" class="honeycombBrimInline">
                <div class="fieldGroup">
                  <label for="fiber_corner_horizontal_outward_offset_mm" class="tooltipLabel" data-tooltip="水平双壁纤维向拐角外侧的偏移量（mm），默认 0.10 mm；按 1.50 mm 压扁带宽 + 0.10 mm 制造间隙自动限幅，确保双壁纤维零重叠。">水平外偏 mm</label>
                  <input id="fiber_corner_horizontal_outward_offset_mm" type="number" min="0" max="0.65" step="0.05" value="0.10">
                </div>
                <div class="fieldGroup">
                  <label for="fiber_corner_diagonal_outward_offset_mm" class="tooltipLabel" data-tooltip="斜壁单壁纤维向拐角外侧的旋转偏移量（mm），默认 0.25 mm；不受双壁间距制约，可独立外推圆弧并保持完整 1.5 mm 纤维带全支撑。">斜壁外偏 mm</label>
                  <input id="fiber_corner_diagonal_outward_offset_mm" type="number" min="0" max="0.65" step="0.05" value="0.25">
                </div>
                <div class="fieldGroup">
                  <label for="fiber_corner_radius_mm" class="tooltipLabel" data-tooltip="在外偏骨架拐角处拟合的目标相切圆弧半径 R（mm），默认 3.00 mm（最小弯曲半径硬下限 1.00 mm > 半带宽 0.75 mm）；遇到短边时采用方向无关对称二次规划联合分配。">圆弧半径 mm</label>
                  <input id="fiber_corner_radius_mm" type="number" min="1.0" max="8.0" step="0.25" value="3.00">
                </div>
                <input id="fiber_corner_outward_offset_mm" type="hidden" value="0.10">
              </div>
              <div id="hcFiberCornerHint" class="honeycombDesignSummary"></div>
            </div>
            <div hidden aria-hidden="true">
              <input id="wall_width_mm" value="2">
              <input id="orientation_angle_deg" value="0">
              <input id="align_load_line" type="checkbox">
              <input id="honeycomb_align_x" type="checkbox">
              <input id="honeycomb_align_x_mm" value="75">
              <input id="honeycomb_align_y" type="checkbox">
              <input id="honeycomb_align_y_mm" value="25">
            </div>
          </div>

          <div class="formSection">
            <div class="sectionTitleRow">
              <h3>曲面参数</h3>
              <div class="honeycombHeadingActions">
                <button type="button" class="sectionMiniBtn" id="applyTensilePreset">应用预设</button>
              </div>
            </div>
            <div class="honeycombSwitchRow">
              <div class="fieldGroup honeycombCheckPill" id="planarPartPill">
                <label for="planar_part_enabled" class="tooltipLabel checkboxLabel" data-tooltip="开启后切换为平面蜂窝件（planar_stack），可直接配合下方「启用连续纤维路径」打印平面含纤维或平面纯树脂样件。"><input id="planar_part_enabled" type="checkbox"> 平面件</label>
              </div>
              <div class="fieldGroup honeycombCheckPill">
                <label for="curvature_x_enabled" class="tooltipLabel checkboxLabel" data-tooltip="启用沿 X 方向的正弦起伏；X/Y 均关闭时自动切换为平面件模式。"><input id="curvature_x_enabled" type="checkbox" checked> X 曲率</label>
              </div>
              <div class="fieldGroup honeycombCheckPill">
                <label for="curvature_y_enabled" class="tooltipLabel checkboxLabel" data-tooltip="启用沿 Y 方向的正弦起伏；仅开单向为单正弦曲面，双开为双正弦曲面。"><input id="curvature_y_enabled" type="checkbox" checked> Y 曲率</label>
              </div>
              <div class="fieldGroup">
                <label for="surface_parameter_mode" class="tooltipLabel" data-tooltip="中心对称波数：自动换算波长与相位使中心正峰、边界归零；手动波长/相位：直接指定 λ 与 φ。">参数策略</label>
                <select id="surface_parameter_mode">
                  <option value="tensile_centered_wave_count" selected>中心对称波数</option>
                  <option value="manual_wavelength_phase">手动波长/相位</option>
                </select>
              </div>
            </div>
            <div class="honeycombGrid4 honeycombSubRow">
              <div class="fieldGroup">
                <label for="amplitude_mm" class="tooltipLabel" data-tooltip="正弦曲面半波幅值 A（mm），完整波峰到波谷总落差为 2A。">幅值 A mm</label>
                <input id="amplitude_mm" type="number" step="0.01" value="1.5">
              </div>
              <div class="fieldGroup">
                <label for="z_reference_mm" class="tooltipLabel" data-tooltip="曲面高度场基准偏移 Z_ref（mm），通常保持 0。">Z 基准 mm</label>
                <input id="z_reference_mm" type="number" step="0.01" value="0">
              </div>
              <div class="fieldGroup hcTensileField">
                <label for="wave_count_x" class="tooltipLabel" data-tooltip="沿 X 全长的半整数波数（如 0.5、1.5、2.5）。">X 波数 nx</label>
                <input id="wave_count_x" type="number" min="0.5" step="1" value="2.5">
              </div>
              <div class="fieldGroup hcTensileField">
                <label for="wave_count_y" class="tooltipLabel" data-tooltip="沿 Y 全宽的半整数波数（如 0.5、1.5）。">Y 波数 ny</label>
                <input id="wave_count_y" type="number" min="0.5" step="1" value="0.5">
              </div>
            </div>
            <div class="honeycombGrid4 honeycombSubRow" id="manualSurfaceFields" hidden>
              <div class="fieldGroup">
                <label for="wavelength_x_mm">X 波长 λx mm</label>
                <input id="wavelength_x_mm" type="number" min="0.001" step="0.1" value="100">
              </div>
              <div class="fieldGroup">
                <label for="wavelength_y_mm">Y 波长 λy mm</label>
                <input id="wavelength_y_mm" type="number" min="0.001" step="0.1" value="66.667">
              </div>
              <div class="fieldGroup">
                <label for="phase_x_pi">X 相位 (π)</label>
                <input id="phase_x_pi" type="number" step="0.25" value="1">
              </div>
              <div class="fieldGroup">
                <label for="phase_y_pi">Y 相位 (π)</label>
                <input id="phase_y_pi" type="number" step="0.25" value="1">
              </div>
            </div>
            <div id="hcSurfaceHint" class="honeycombDesignSummary"></div>
          </div>

          <div class="formSection" id="hcTransitionSection">
            <h3>对称层间渐变</h3>
            <div class="honeycombGrid4">
              <div class="fieldGroup">
                <label for="surface_start_layer" class="tooltipLabel" data-tooltip="首个出现非零曲率的物理层号（从 1 起算）。填 2 表示底面第 1 层与顶层全平。">起始曲率层</label>
                <input id="surface_start_layer" type="number" min="2" step="1" value="2">
              </div>
              <div class="fieldGroup">
                <label for="transition_step_count" class="tooltipLabel" data-tooltip="从 α=0 平层过渡到 α=1 满曲率层所用的层间步数。">完整曲率步数</label>
                <input id="transition_step_count" type="number" min="1" step="1" value="6">
              </div>
              <div class="fieldGroup">
                <label for="layer_transition" class="tooltipLabel" data-tooltip="线性等步长：过渡区每层增量 Δα 恒定（推荐）；Smoothstep 平滑：S 型缓入缓出。">渐变曲线</label>
                <select id="layer_transition">
                  <option value="linear" selected>线性等步长</option>
                  <option value="smoothstep">Smoothstep 平滑</option>
                </select>
              </div>
              <div class="fieldGroup">
                <label>&nbsp;</label>
                <button type="button" class="transitionAutoBtn" id="restoreAutomaticTransition">恢复自动步数</button>
              </div>
            </div>
            <input id="transition_step_policy" type="hidden" value="auto_to_midplane">
            <div id="hcTransitionHint" class="honeycombDesignSummary"></div>
            <details class="honeycombAdvanced">
              <summary>高级采样与边界参数</summary>
              <div class="honeycombGrid4">
                <div class="fieldGroup">
                  <label for="samples_x">曲面采样 X</label>
                  <input id="samples_x" type="number" min="2" max="512" step="1" value="49">
                </div>
                <div class="fieldGroup">
                  <label for="samples_y">曲面采样 Y</label>
                  <input id="samples_y" type="number" min="2" max="512" step="1" value="49">
                </div>
                <div class="fieldGroup">
                  <label for="boundary_mode">边界策略</label>
                  <select id="boundary_mode">
                    <option value="clip" selected>裁剪至矩形</option>
                    <option value="inset">向内缩进</option>
                  </select>
                </div>
                <div class="fieldGroup">
                  <label for="random_seed">随机种子</label>
                  <input id="random_seed" type="number" min="0" step="1" value="0">
                </div>
              </div>
            </details>
          </div>

          <div class="formSection">
            <h3>纤维、Brim 与导出选项</h3>
            <div class="honeycombOptionStack" id="honeycombStrategyControls">
              <div class="honeycombOptionRow">
                <fieldset class="fiberStrategyToggle" id="honeycombFiberStrategy" aria-label="蜂窝结构连续纤维策略" title="曲面模式与平面模式采用统一的连续纤维铺设规则：首层仅打印树脂，从第 2 层树脂之后开始至倒数第 2 层树脂之后打印连续纤维，顶层仅打印树脂封顶；两者复用同一连续路径拓扑。">
                  <legend>连续纤维策略</legend>
                  <label><input id="conformalFiberEnabled" type="checkbox" checked> 启用连续纤维路径</label>
                </fieldset>
                <div class="fieldGroup honeycombCheckPill">
                  <label for="prusaBrimEnabled" class="tooltipLabel checkboxLabel" data-tooltip="在首层生成 Brim，用于增加平面、双正弦蜂窝或双正弦实体实验的底部附着面积；默认关闭。"><input id="prusaBrimEnabled" type="checkbox"{prusa_checked('prusa_brim_enabled', False)}> 启用蜂窝 Brim</label>
                </div>
                <button id="conformalDebugExportButton" class="surfaceToolButton quiet honeycombDebugBtn" type="button" aria-pressed="false">调试导出：关</button>
              </div>
              <div id="prusaBrimSettings" class="honeycombBrimInline" hidden>
                <div class="fieldGroup">
                  <label for="prusaBrimWidth">Brim 宽度 mm</label>
                  <input id="prusaBrimWidth" type="number" min="0" step="0.1" value="{prusa_num('prusa_brim_width', 5.0)}">
                </div>
                <div class="fieldGroup">
                  <label for="prusaBrimType">Brim 类型</label>
                  <select id="prusaBrimType">
                    <option value="outer_only"{prusa_selected('prusa_brim_type', 'outer_only', 'outer_only')}>仅外侧</option>
                    <option value="outer_and_inner"{prusa_selected('prusa_brim_type', 'outer_only', 'outer_and_inner')}>外侧和内侧</option>
                    <option value="no_brim"{prusa_selected('prusa_brim_type', 'outer_only', 'no_brim')}>不生成</option>
                  </select>
                </div>
                <div class="fieldGroup">
                  <label for="prusaBrimSeparation">分离间隙 mm</label>
                  <input id="prusaBrimSeparation" type="number" min="0" step="0.1" value="{prusa_num('prusa_brim_separation', 0.0)}">
                </div>
                <label for="prusaBrimOneStroke" class="tooltipLabel checkboxLabel" data-tooltip="尝试将 Brim 连接为一条连续挤出路径；无法安全连接时保留原生多路径。"><input id="prusaBrimOneStroke" type="checkbox"{prusa_checked('prusa_brim_one_stroke', False)}> Brim 一笔画</label>
              </div>
            </div>
          </div>

          <div class="honeycombEstimateBar" id="hcMaterialEstimateBar">
            <span id="hcMaterialEstimate" class="honeycombEstimateValue">设计预估：展开后自动计算</span>
            <button type="button" class="sectionMiniBtn" id="hcPreviewDesignBtn">预览当前蜂窝曲面</button>
          </div>

          <div class="drawerFooterActions">
            <button id="conformalSliceButton" class="drawerPrimaryBtn" type="button">导出蜂窝 NPZ</button>
            <details class="honeycombJsonExports">
              <summary>导出 JSON / 恢复默认</summary>
              <div class="honeycombActionRow">
                <button type="button" class="surfaceToolButton" id="hcExportConformalJson">导出曲面 JSON</button>
                <button type="button" class="surfaceToolButton" id="hcExportPlanarJson">导出平面 JSON</button>
                <button type="button" class="surfaceToolButton quiet" id="hcResetDefaults">恢复默认</button>
                <div class="honeycombSolidRow">
                  <label for="resin_layer_count">实心层数</label>
                  <input id="resin_layer_count" type="number" min="6" step="1" value="10">
                  <button type="button" class="surfaceToolButton" id="hcExportSolidJson">导出实心 JSON</button>
                </div>
              </div>
            </details>
          </div>
        </form>
        </div>
      </details>
      </div>
      </div>
    </section>

  </main>

  <script>
    const form = document.getElementById('sliceForm');
    const button = document.getElementById('sliceButton');
    const surfaceToolButtons = {{
      'surface-preview': document.getElementById('surfacePreviewButton')
    }};
    const surfaceNpzPreviewButton = document.getElementById('surfaceNpzPreviewButton');
    const coreNpzPreviewButton = document.getElementById('coreNpzPreviewButton');
    const conformalSpecButton = document.getElementById('conformalSpecButton');
    const conformalSliceButton = document.getElementById('conformalSliceButton');
    const conformalDebugExportButton = document.getElementById('conformalDebugExportButton');
    const honeycombStrategyControls = document.getElementById('honeycombStrategyControls');
    const conformalSpecInput = document.getElementById('conformalSpecInput');
    const conformalSpecResult = document.getElementById('conformalSpecResult');
    const conformalDebugDownload = document.getElementById('conformalDebugDownload');
    const surfaceNpzCollisionButton = document.getElementById('surfaceNpzCollisionButton');
    const surfaceNpzExportCoreButton = document.getElementById('surfaceNpzExportCoreButton');
    const clearConformalSpecButton = document.getElementById('clearConformalSpecButton');
    const slicerDisclosure = document.getElementById('slicerDisclosure');
    const honeycombDisclosure = document.getElementById('honeycombDisclosure');
    const resinUsageEl = document.getElementById('resinUsage');
    const fiberUsageEl = document.getElementById('fiberUsage');
    const resinUsageCard = document.getElementById('resinUsageCard');
    const fiberUsageCard = document.getElementById('fiberUsageCard');
    const resinUsageLabel = document.getElementById('resinUsageLabel');
    const fiberUsageLabel = document.getElementById('fiberUsageLabel');
    const printTimeEl = document.getElementById('printTime');
    const printTimeCard = document.getElementById('printTimeCard');
    const printTimeLabel = document.getElementById('printTimeLabel');
    const surfaceNpzCollisionResult = document.getElementById('surfaceNpzCollisionResult');
    const surfaceNpzInput = document.getElementById('surfaceNpzInput');
    const statusEl = document.getElementById('status');
    const conformalFiberEnabled = document.getElementById('conformalFiberEnabled');
    let selectedConformalSpec = null;
    let selectedSurfaceNpzUploadFile = null;
    let selectedLatticeDesignLabel = '蜂窝结构';
    let selectedSolidExperiment = false;
    let conformalDebugExportEnabled = false;
    // v2 intentionally starts conformal jobs with continuous fiber enabled.
    // Do not restore the retired v1 default-off mixed-wall state.
    const conformalFiberSettingsStorageKey = 'kuka.conformalContinuousCourseFiber.v2';
    function restoreConformalFiberSettings() {{
      try {{
        const saved = JSON.parse(window.localStorage.getItem(conformalFiberSettingsStorageKey) || 'null');
        if (!saved || typeof saved !== 'object') return;
        if (typeof saved.enabled === 'boolean') conformalFiberEnabled.checked = saved.enabled;
      }} catch (_) {{}}
    }}
    function saveConformalFiberSettings() {{
      window.localStorage.setItem(conformalFiberSettingsStorageKey, JSON.stringify({{
        enabled: conformalFiberEnabled.checked
      }}));
    }}
    restoreConformalFiberSettings();
    conformalFiberEnabled.addEventListener('change', saveConformalFiberSettings);
    async function launchSurfaceTool(tool) {{
      const toolButton = surfaceToolButtons[tool];
      const originalLabel = toolButton.textContent;
      toolButton.disabled = true;
      toolButton.textContent = '正在启动…';
      try {{
        const response = await fetch('/launch-tool?tool=' + encodeURIComponent(tool), {{ method: 'POST' }});
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '启动失败');
        statusEl.className = 'status ok';
        statusEl.textContent = result.already_running
          ? '该曲面工具窗口已打开。'
          : '曲面工具已在独立窗口打开；关闭该窗口后服务会自动停止。';
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = '无法启动曲面工具：' + error.message;
      }} finally {{
        toolButton.disabled = false;
        toolButton.textContent = originalLabel;
      }}
    }}
    function formatVolumeUsage(usage) {{
      const vol = Number(usage?.resin?.volume_mm3);
      const feed = Number(usage?.resin?.feed_mm);
      if (Number.isFinite(vol) && vol > 0) {{
        const volText = vol >= 1000 ? `${{(vol / 1000).toFixed(2)}} cm³` : `${{vol.toFixed(1)}} mm³`;
        const feedText = Number.isFinite(feed) && feed > 0
          ? (feed >= 1000 ? ` · ${{(feed / 1000).toFixed(2)}} m` : ` · ${{feed.toFixed(0)}} mm`)
          : '';
        return volText + feedText;
      }}
      const pathLen = Number(usage?.resin?.path_length_mm);
      if (Number.isFinite(pathLen) && pathLen > 0) {{
        return pathLen >= 1000 ? `路径 ${{(pathLen / 1000).toFixed(2)}} m` : `路径 ${{pathLen.toFixed(0)}} mm`;
      }}
      return '-';
    }}
    function formatFiberUsage(usage) {{
      const feed = Number(usage?.fiber?.feed_mm);
      if (Number.isFinite(feed) && feed > 0) {{
        return feed >= 1000 ? `${{(feed / 1000).toFixed(2)}} m` : `${{feed.toFixed(0)}} mm`;
      }}
      const pathLen = Number(usage?.fiber?.path_length_mm);
      if (Number.isFinite(pathLen) && pathLen > 0 && usage?.basis === 'final_core_npz_path_length_only') {{
        return pathLen >= 1000 ? `路径 ${{(pathLen / 1000).toFixed(2)}} m` : `路径 ${{pathLen.toFixed(0)}} mm`;
      }}
      return '-';
    }}
    function formatPrintDuration(seconds) {{
      const value = Number(seconds);
      if (!Number.isFinite(value) || value < 0) return '-';
      const total = Math.round(value);
      const hours = Math.floor(total / 3600);
      const minutes = Math.floor((total % 3600) / 60);
      const secs = total % 60;
      const pad2 = (n) => String(n).padStart(2, '0');
      return `${{pad2(hours)}}:${{pad2(minutes)}}:${{pad2(secs)}}`;
    }}
    function updatePrintTimeKPI(preview) {{
      const pt = preview?.print_time;
      const source = pt?.source || 'none';
      const totalSeconds = Number(pt?.total_seconds);
      if (printTimeLabel) {{
        printTimeLabel.textContent = '预计打印时间';
      }}
      if (!pt || !Number.isFinite(totalSeconds) || totalSeconds < 0) {{
        if (printTimeCard) {{
          printTimeCard.dataset.source = 'none';
          printTimeCard.title = '预览时显示当前轨迹的预计总计打印耗时。';
        }}
        if (printTimeEl) printTimeEl.textContent = '-';
        return;
      }}
      if (printTimeCard) printTimeCard.dataset.source = source;
      const formatted = formatPrintDuration(totalSeconds);
      if (printTimeEl) {{
        printTimeEl.textContent = source === 'estimate' ? `约 ${{formatted}}` : formatted;
      }}
      if (printTimeCard) {{
        const minutesText = (totalSeconds / 60).toFixed(1);
        const basisText = source === 'estimate'
          ? '口径：按当前路径长度、进给速度与估算切丝/换头耗时预估（不含加热与暂停等待）'
          : (pt.basis === 'final_core_timing_sidecar'
            ? '口径：最终 Core 轨迹规划耗时 + 切丝同步阻塞等待 + 换头固定耗时（与上位机一致，不含加热与暂停等待）'
            : (pt.basis === 'final_core_npz_planned_time'
              ? '口径：基于 Core NPZ planned_time_s + 切丝同步阻塞等待 + 换头固定耗时（不含加热与暂停等待）'
              : '口径：基于 Core NPZ 轨迹采样行数估算（不含加热与暂停等待）'));
        printTimeCard.title = `总计预计耗时 ${{formatted}}（约 ${{minutesText}} 分钟）；${{basisText}}`;
      }}
    }}
    function updateMaterialUsageKPI(preview) {{
      updatePrintTimeKPI(preview);
      const usage = preview?.material_usage;
      const source = usage?.source || 'none';
      const prefix = source === 'estimate' ? '预估 ' : '';
      if (resinUsageCard) resinUsageCard.dataset.source = source;
      if (fiberUsageCard) fiberUsageCard.dataset.source = source;
      if (resinUsageLabel) {{
        resinUsageLabel.textContent = source === 'estimate' ? '树脂用量（设计预估）' : '理论树脂用量';
      }}
      if (fiberUsageLabel) {{
        fiberUsageLabel.textContent = source === 'estimate' ? '纤维用量（设计预估）' : '理论纤维用量';
      }}
      if (!usage) {{
        if (resinUsageEl) resinUsageEl.textContent = '-';
        if (fiberUsageEl) fiberUsageEl.textContent = '-';
        return;
      }}
      const rVol = Number(usage?.resin?.volume_mm3);
      const rFeed = Number(usage?.resin?.feed_mm);
      const rLen = Number(usage?.resin?.path_length_mm);
      const sVol = Number(usage?.soluble_support?.volume_mm3);
      const sFeed = Number(usage?.soluble_support?.feed_mm);
      const sLen = Number(usage?.soluble_support?.path_length_mm);
      const fFeed = Number(usage?.fiber?.feed_mm);
      const fLen = Number(usage?.fiber?.path_length_mm);
      const dia = Number(usage?.filament_diameter_mm || 1.75);
      if (resinUsageEl) resinUsageEl.textContent = prefix + formatVolumeUsage(usage);
      if (fiberUsageEl) fiberUsageEl.textContent = (formatFiberUsage(usage) === '-' ? '-' : prefix + formatFiberUsage(usage));
      if (resinUsageCard) {{
        const parts = [];
        if (Number.isFinite(rVol) && rVol > 0) parts.push(`主体树脂体积 ${{rVol.toFixed(1)}} mm³`);
        if (Number.isFinite(rFeed) && rFeed > 0) parts.push(`主体丝材 Ø${{dia}}mm 进给 ${{rFeed.toFixed(1)}} mm`);
        if (Number.isFinite(rLen) && rLen > 0) parts.push(`主体打印路径 ${{rLen.toFixed(1)}} mm`);
        if (Number.isFinite(sVol) && sVol > 0) parts.push(`水溶 PVA 体积 ${{sVol.toFixed(1)}} mm³`);
        if (Number.isFinite(sFeed) && sFeed > 0) parts.push(`水溶 PVA 进给 ${{sFeed.toFixed(1)}} mm`);
        if (Number.isFinite(sLen) && sLen > 0) parts.push(`水溶 PVA 路径 ${{sLen.toFixed(1)}} mm`);
        parts.push(source === 'estimate'
          ? '口径：设计器动态局部层厚理论预估（不含裙边/预挤出/回抽/切丝）'
          : (usage.basis === 'final_core_npz_path_length_only'
            ? '口径：该 NPZ 无 E 字段，仅统计 PRINT 路径总长'
            : '口径：最终 Core NPZ 全部 PRINT 段正向累计 ΔE（不含静止预挤出/回抽/切丝）'));
        resinUsageCard.title = parts.join('；');
      }}
      if (fiberUsageCard) {{
        const parts = [];
        if (Number.isFinite(fFeed) && fFeed > 0) parts.push(`送丝长度 ${{fFeed.toFixed(1)}} mm`);
        if (Number.isFinite(fLen) && fLen > 0) parts.push(`纤维路径 ${{fLen.toFixed(1)}} mm`);
        fiberUsageCard.title = parts.length ? parts.join('；') : '当前切片无纤维打印路径';
      }}
    }}
    if (surfaceToolButtons['surface-preview']) surfaceToolButtons['surface-preview'].addEventListener('click', () => {{
      if (slicerDisclosure) slicerDisclosure.open = false;
      if (honeycombDisclosure) {{
        honeycombDisclosure.open = true;
        honeycombDisclosure.scrollIntoView({{ block: 'nearest', behavior: 'smooth' }});
      }}
      requestConformalDesignPreview();
    }});
    function resetDownloadButton(tooltip = '导出完成后可点击下载 NPZ') {{
      downloadEl.removeAttribute('href');
      downloadEl.setAttribute('aria-disabled', 'true');
      downloadEl.setAttribute('tabindex', '-1');
      downloadEl.className = 'download downloadTopBtn';
      downloadEl.textContent = '下载 NPZ';
      downloadEl.title = tooltip;
    }}
    function setDownloadReady(url, filename) {{
      if (!url) {{
        resetDownloadButton();
        return;
      }}
      downloadEl.href = url;
      downloadEl.removeAttribute('aria-disabled');
      downloadEl.removeAttribute('tabindex');
      downloadEl.className = 'download downloadTopBtn isReady';
      downloadEl.textContent = '下载 NPZ';
      downloadEl.title = filename ? '点击下载 ' + filename : '点击下载 NPZ';
    }}
    function applyMappedSurfacePreview(preview, fileName, collisionCheckAvailable = false) {{
      const isConformalLattice = preview?.preview_source === 'conformal_lattice_external_source_npz';
      previewData = preview;
      configureViewer();
      layersEl.textContent = String(previewData.layers?.length || 0);
      outputNameEl.textContent = fileName;
      resetDownloadButton('当前为外部预览文件（未执行本次导出）');
      statusEl.className = 'status ok';
      statusEl.textContent = isConformalLattice
        ? '已载入共形格栅 NPZ：复用主三维预览的图层、路径播放和打印头显示。'
        : '已载入映射曲面 NPZ：左键旋转，箭头尖端为当前打印点。';
      if (surfaceNpzCollisionButton) surfaceNpzCollisionButton.disabled = !collisionCheckAvailable;
      if (surfaceNpzExportCoreButton) surfaceNpzExportCoreButton.disabled = false;
      updateMaterialUsageKPI(preview);
      surfaceNpzCollisionResult.className = 'surfaceCollisionResult';
      surfaceNpzCollisionResult.textContent = isConformalLattice
        ? '共形格栅结构边预览不适用旧版峰值曲率碰撞检查。'
        : collisionCheckAvailable
        ? '已就绪：可检查峰值曲率层的加热块实体碰撞，或点击「曲面 NPZ 导出 Core」。'
        : '浏览器上传的 NPZ 仅供预览；请通过“导入曲面/共形 NPZ 预览”选择本地文件后检查。';
      drawPreview();
    }}
    function applyFinalCorePreview(preview, fileName) {{
      previewData = preview;
      configureViewer();
      layersEl.textContent = String(previewData.layers?.length || 0);
      outputNameEl.textContent = fileName;
      executedInfillPatternEl.textContent = '最终 Core 轨迹';
      resetDownloadButton('当前为本地导入的 Core NPZ 预览');
      statusEl.className = 'status ok';
      statusEl.textContent = '已载入 Core NPZ：预览显示最终导出的 print 与 travel 实际采样轨迹。';
      if (surfaceNpzCollisionButton) surfaceNpzCollisionButton.disabled = true;
      if (surfaceNpzExportCoreButton) surfaceNpzExportCoreButton.disabled = true;
      updateMaterialUsageKPI(preview);
      selectedSurfaceNpzUploadFile = null;
      surfaceNpzCollisionResult.className = 'surfaceCollisionResult';
      surfaceNpzCollisionResult.textContent = '';
      drawPreview();
    }}
    async function loadMappedSurfaceNpz(file) {{
      if (!file) return;
      try {{
        const payload = new FormData();
        payload.append('source_npz', file, file.name);
        const response = await fetch('/preview-source-npz', {{ method: 'POST', body: payload }});
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '曲面 NPZ 预览载入失败');
        selectedSurfaceNpzUploadFile = file;
        applyMappedSurfacePreview(result.preview, file.name, false);
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = '无法载入曲面 NPZ：' + error.message;
      }} finally {{
        surfaceNpzInput.value = '';
      }}
    }}
    if (surfaceNpzPreviewButton) surfaceNpzPreviewButton.addEventListener('click', async () => {{
      const originalLabel = surfaceNpzPreviewButton.textContent;
      surfaceNpzPreviewButton.disabled = true;
      surfaceNpzPreviewButton.textContent = '正在选择文件…';
      try {{
        const response = await fetch('/choose-surface-npz-preview', {{ method: 'POST' }});
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '曲面 NPZ 选择失败');
        if (!result.cancelled) {{
          selectedSurfaceNpzUploadFile = null;
          applyMappedSurfacePreview(result.preview, result.file_name, result.collision_check_available === true);
        }}
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = '无法选择曲面 NPZ：' + error.message;
      }} finally {{
        surfaceNpzPreviewButton.disabled = false;
        surfaceNpzPreviewButton.textContent = originalLabel;
      }}
    }});
    if (surfaceNpzExportCoreButton) surfaceNpzExportCoreButton.addEventListener('click', async () => {{
      const originalLabel = surfaceNpzExportCoreButton.textContent;
      if (surfaceNpzExportCoreButton) surfaceNpzExportCoreButton.disabled = true;
      surfaceNpzExportCoreButton.textContent = '正在导出 Core…';
      statusEl.className = 'status';
      statusEl.textContent = '正在将当前映射曲面 NPZ 送入 Core 导出…';
      resetDownloadButton();
      updateExportProgress({{ progress: 0, message: '正在提交映射曲面 NPZ 导出 Core 任务', elapsed_s: 0 }});
      try {{
        const formData = new FormData();
        if (selectedSurfaceNpzUploadFile) {{
          formData.append('source_npz', selectedSurfaceNpzUploadFile, selectedSurfaceNpzUploadFile.name);
        }}
        appendCurrentCoreSettings(formData);
        const response = await fetch('/export-surface-npz-core', {{ method: 'POST', body: formData }});
        const queued = await response.json();
        if (!response.ok || !queued.ok) throw new Error(queued.error || '映射曲面 NPZ 导出提交失败');
        const result = await waitForSliceJob(queued.job_id);
        layersEl.textContent = result.layers;
        outputNameEl.textContent = result.filename;
        executedInfillPatternEl.textContent = result.effective_infill_pattern || '映射曲面 NPZ 轨迹';
        previewData = result.preview;
        updateMaterialUsageKPI(previewData);
        updatePreviewLineWidthValue();
        configureViewer();
        drawPreview();
        setDownloadReady(result.download_url, result.filename);
        statusEl.className = 'status ok';
        statusEl.textContent = '完成：映射曲面 NPZ 已按当前 Core 工艺参数导出（预览：最终导出 NPZ）。';
        const coreSeconds = Number(result.core_export_seconds);
        if (Number.isFinite(coreSeconds)) {{
          exportElapsedEl.textContent = 'core 最终 NPZ 处理耗时 ' + coreSeconds.toFixed(1) + ' 秒';
        }}
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = '映射曲面 NPZ 导出 Core 失败：' + error.message;
      }} finally {{
        if (surfaceNpzExportCoreButton) {{
          surfaceNpzExportCoreButton.disabled = false;
          surfaceNpzExportCoreButton.textContent = originalLabel;
        }}
      }}
    }});
    async function inspectConformalSpec(file) {{
      if (!file) return;
      const originalLabel = conformalSpecButton ? conformalSpecButton.textContent : '';
      if (conformalSpecButton) {{
        conformalSpecButton.disabled = true;
        conformalSpecButton.textContent = '正在识别…';
      }}
      conformalSpecResult.className = 'surfaceCollisionResult';
      conformalSpecResult.textContent = '正在检查设计 JSON 参数…';
      try {{
        const payload = new FormData();
        payload.append('conformal_spec', file, file.name);
        const response = await fetch('/inspect-conformal-spec', {{ method: 'POST', body: payload }});
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '无法识别蜂窝结构 JSON');
        const summary = result.summary;
        const part = summary.part;
        const lattice = summary.lattice;
        selectedLatticeDesignLabel = summary.design_label || '蜂窝结构';
        selectedSolidExperiment = summary.format === 'solid_double_sine_spec_v1';
        // The experiment has its own fixed fiber schedule, so only the
        // honeycomb fiber-strategy fieldset is hidden; the Brim control stays
        // available because the experiment route honors it.
        const fiberFieldset = document.getElementById('honeycombFiberStrategy');
        if (fiberFieldset) fiberFieldset.hidden = selectedSolidExperiment;
        if (conformalDebugExportButton) conformalDebugExportButton.hidden = selectedSolidExperiment;
        conformalSpecResult.className = 'surfaceCollisionResult ok';
        if (selectedSolidExperiment) {{
          conformalSpecResult.textContent = `已识别${{selectedLatticeDesignLabel}}：${{part.length_mm}} × ${{part.width_mm}} mm；固定 ${{part.resin_layer_count}} 层实体树脂曲面 ZigZag，末层纤维、之上再覆一层满曲率树脂和第二条纤维路径。层高及工艺参数由当前 Core 设置决定；蜂窝纤维策略不适用，Brim 可用于首层附着。`;
        }} else {{
          let fiberText = '；启用纤维时默认从第 2 层至倒数第 2 层树脂之后铺设连续纤维（首层与顶层仅树脂）';
          conformalSpecResult.textContent = `已识别${{selectedLatticeDesignLabel}}模式：${{part.length_mm}} × ${{part.width_mm}} × ${{part.final_height_mm}} mm；${{lattice.wall_width_mm}} mm 墙体（${{lattice.wall_bead_count}} 条 2 mm 沉积道），单元边长 ${{lattice.base_cell_size_mm}} mm${{fiberText}}。实际树脂/纤维层高由当前 Core 工艺参数决定。`;
        }}
        selectedConformalSpec = file;
        if (clearConformalSpecButton) clearConformalSpecButton.hidden = false;
        conformalSliceButton.disabled = false;
        statusEl.className = 'status ok';
        statusEl.textContent = selectedLatticeDesignLabel + '设计已载入。可直接导出蜂窝 NPZ。';
      }} catch (error) {{
        selectedConformalSpec = null;
        selectedSolidExperiment = false;
        if (clearConformalSpecButton) clearConformalSpecButton.hidden = true;
        const fiberFieldset = document.getElementById('honeycombFiberStrategy');
        if (fiberFieldset) fiberFieldset.hidden = false;
        if (conformalDebugExportButton) conformalDebugExportButton.hidden = false;
        conformalSliceButton.disabled = false;
        conformalSpecResult.className = 'surfaceCollisionResult error';
        conformalSpecResult.textContent = '设计 JSON 无法使用：' + error.message;
        statusEl.className = 'status error';
        statusEl.textContent = conformalSpecResult.textContent;
      }} finally {{
        if (conformalSpecButton) {{
          conformalSpecButton.disabled = false;
          conformalSpecButton.textContent = originalLabel;
        }}
        conformalSpecInput.value = '';
      }}
    }}
    if (conformalSpecButton) conformalSpecButton.addEventListener('click', () => conformalSpecInput.click());
    conformalSpecInput.addEventListener('change', async () => {{
      await inspectConformalSpec(conformalSpecInput.files?.[0]);
    }});
    if (conformalDebugExportButton) conformalDebugExportButton.addEventListener('click', () => {{
      conformalDebugExportEnabled = !conformalDebugExportEnabled;
      conformalDebugExportButton.setAttribute('aria-pressed', String(conformalDebugExportEnabled));
      conformalDebugExportButton.textContent = conformalDebugExportEnabled
        ? '调试导出：开'
        : '调试导出：关';
    }});
    function appendCurrentCoreSettings(formData) {{
      const coreFieldIds = [
        'coreResinLayerHeight', 'coreResinExtrusionScale', 'coreResinFeed',
        'coreResinFirstLayerFeed', 'coreResinTemp', 'coreResinPrimeLength',
        'coreResinPrimeSpeed', 'coreResinRetractLength', 'coreResinRetractSpeed',
        'coreResinLayerStartPrime', 'coreResinLayerEndRetract', 'coreResinCoastDistance',
        'coreResinLayerLastCoastDistance',
        'coreResinPvaExtrusionScale', 'coreResinPvaFeed', 'coreResinPvaCornerMinSpeedRatio',
        'coreResinEOverride', 'coreFiberLayerHeight', 'coreFiberExtrusionScale',
        'coreFiberFeed', 'coreFiberFirstLayerFeed', 'coreFiberTemp',
        'coreFiberStartAccel',
        'coreFiberCornerEffectiveHalfWidth', 'coreFiberCornerStraightRadius',
        'coreFiberCornerFullRadius', 'coreFiberCornerMaxExtrusionScale',
        'coreFiberCornerCurvatureWindow', 'coreFiberCornerMinSpeedRatio',
        'coreFiberLeadInDistance', 'coreFiberLeadInFeed', 'coreTravelFeed',
        'coreFirstLayerTravelFeed', 'corePrimeSettle', 'coreDefaultA',
        'coreDefaultB', 'coreDefaultC', 'coreBuildPlateX', 'coreBuildPlateY',
        'corePartPositionX', 'corePartPositionY',
        'corePrimelinePositionX', 'corePrimelinePositionY',
        'coreDt', 'coreMaxTcpOrientationSpeed', 'coreCornerAngle',
        'coreCornerRetreatRatio', 'coreSplineMaxError', 'coreSplineMaxAngle',
        'coreSourceMergeDistance', 'coreCornerRetreatMax', 'coreCornerBlendSegments',
        'coreDensity', 'coreDegree', 'coreMaxFitPoints',
        'coreToolSafeLift', 'coreCutLift', 'coreCutRetractRatio', 'coreCutRetractDelay', 'coreCutTravelDelay',
        'coreInitialTool'
      ];
      for (const id of coreFieldIds) {{
        const input = document.getElementById(id);
        const name = coreFieldParamName(id);
        formData.append(name, input.value);
      }}
      formData.append('core_primeline_enabled', corePrimelineEnabledInput.checked ? 'true' : 'false');
      formData.append('core_center_part_on_build_plate', coreCenterPartOnBuildPlateInput.checked ? 'true' : 'false');
      for (const [id, name] of [
        ['coreEnableExtrudeWait', 'core_enable_extrude_wait'],
        ['coreTravelExtrudeOverlap', 'core_enable_travel_extrude_overlap'],
        ['coreCutAbsoluteE', 'core_external_npz_cut_absolute_e'],
        ['coreFiberCornerOuterArcCompensation', 'core_fiber_corner_outer_arc_compensation'],
        ['coreFiberCornerCapExtrusionRate', 'core_fiber_corner_cap_extrusion_rate'],
        ['coreFiberCornerSlowdown', 'core_fiber_corner_slowdown'],
        ['coreFiberLeadInEnabled', 'core_fiber_lead_in_enabled'],
        ['coreResinPvaCornerSlowdown', 'core_resin_pva_corner_slowdown']
      ]) {{
        formData.append(name, document.getElementById(id).checked ? 'true' : 'false');
      }}
    }}
    function collectCurrentCoreSettingsObject() {{
      try {{
        const formData = new FormData();
        appendCurrentCoreSettings(formData);
        const out = {{}};
        for (const [key, value] of formData.entries()) out[key] = String(value);
        return out;
      }} catch (_) {{
        return null;
      }}
    }}
    conformalSliceButton.addEventListener('click', async () => {{
      const useDesignerParams = selectedConformalSpec === null;
      const runLabel = useDesignerParams
        ? (typeof honeycombDesignLabel === 'function' ? honeycombDesignLabel() : '蜂窝设计')
        : selectedLatticeDesignLabel;
      const originalLabel = conformalSliceButton.textContent;
      conformalSliceButton.disabled = true;
      conformalSliceButton.textContent = '处理中…';
      statusEl.className = 'status';
      statusEl.textContent = '正在生成' + runLabel + '路径并送入 Core…';
      resetDownloadButton();
      conformalDebugDownload.className = 'download';
      updateExportProgress({{ progress: 0, message: '正在提交' + runLabel + '任务', elapsed_s: 0 }});
      try {{
        const formData = new FormData();
        if (useDesignerParams) {{
          formData.append('use_designer_params', 'true');
          formData.append('design_export_kind', 'conformal');
          const hcParams = collectHoneycombDesignerParams();
          for (const [k, v] of Object.entries(hcParams)) formData.append(k, String(v));
        }} else {{
          formData.append('conformal_spec', selectedConformalSpec, selectedConformalSpec.name);
        }}
        if (useDesignerParams || !selectedSolidExperiment) {{
          formData.append('conformal_debug_export', conformalDebugExportEnabled ? 'true' : 'false');
          formData.append('conformal_fiber_enabled', conformalFiberEnabled.checked ? 'true' : 'false');
        }}
        // Brim is shared by the honeycomb and the solid-experiment routes, so
        // it is sent in both modes.  Only the honeycomb fiber strategy stays
        // gated above.
        formData.append('prusa_brim_enabled', prusaBrimEnabledInput.checked ? 'true' : 'false');
        formData.append('prusa_brim_width', document.getElementById('prusaBrimWidth').value);
        formData.append('prusa_brim_type', document.getElementById('prusaBrimType').value);
        formData.append('prusa_brim_separation', document.getElementById('prusaBrimSeparation').value);
        formData.append('prusa_brim_one_stroke', document.getElementById('prusaBrimOneStroke').checked ? 'true' : 'false');
        // The conformal source job follows the same Core placement contract as
        // a Prusa job.  Without these values it falls back to the local Core
        // print_params.json, which moves the primeline away from the visible
        // design placement (and differs between development machines).
        formData.append('prusa_start_x_mm', document.getElementById('corePartPositionX').value);
        formData.append('prusa_start_y_mm', document.getElementById('corePartPositionY').value);
        appendCurrentCoreSettings(formData);
        const response = await fetch('/conformal-slice', {{ method: 'POST', body: formData }});
        const queued = await response.json();
        if (!response.ok || !queued.ok) throw new Error(queued.error || '蜂窝结构任务提交失败');
        const result = await waitForSliceJob(queued.job_id);
        layersEl.textContent = result.layers;
        outputNameEl.textContent = result.filename;
        executedInfillPatternEl.textContent = result.effective_infill_pattern || (selectedLatticeDesignLabel + '连续路径');
        previewData = result.preview;
        updateMaterialUsageKPI(previewData);
        updatePreviewLineWidthValue();
        configureViewer();
        drawPreview();
        setDownloadReady(result.download_url, result.filename);
        if (result.debug_download_url && result.debug_filename) {{
          conformalDebugDownload.href = result.debug_download_url;
          conformalDebugDownload.textContent = '下载 ' + result.debug_filename;
          conformalDebugDownload.className = 'download visible';
        }}
        statusEl.className = 'status ok';
        const fiberReport = result.fiber_reinforcement;
        const fiberInterfaceText = result.design_kind === 'solid_double_sine_experiment'
          ? '；末层纤维、覆盖树脂层和第二条纤维路径已写入 Core（共 2 次 CUT）'
          : fiberReport?.enabled
            ? `；已生成与树脂连续路径同拓扑的 F 路径，共 ${{fiberReport.total_fiber_path_count}} 条，并已纳入最终高度层程`
            : '；本次未启用连续纤维策略';
        const extrusionHeight = fiberReport?.post_fiber_resin_extrusion_height;
        const effectiveResinHeight = Number(extrusionHeight?.effective_resin_extrusion_height_mm);
        const extrusionHeightText = extrusionHeight?.enabled && Number.isFinite(effectiveResinHeight)
          ? `；纤维后树脂按 ${{effectiveResinHeight.toFixed(3)}} mm 基础挤出量计算`
          : '';
        const heightPlan = result.height_plan || {{}};
        const plannedHeight = Number(heightPlan.planned_final_height_mm);
        const targetHeight = Number(heightPlan.target_final_height_mm);
        const heightText = Number.isFinite(plannedHeight) && Number.isFinite(targetHeight)
          ? `；目标最终高度 ${{targetHeight.toFixed(3)}} mm，本次层程 ${{plannedHeight.toFixed(3)}} mm`
          : '';
        statusEl.textContent = '完成：' + (result.design_label || selectedLatticeDesignLabel) + '连续路径已生成，并已写出 Core NPZ。' + fiberInterfaceText + extrusionHeightText + (result.design_kind === 'solid_double_sine_experiment' ? '' : heightText);
        const workflowTiming = result.workflow_timing || {{}};
        const totalSeconds = Number(workflowTiming.total_s);
        const coreSeconds = Number(workflowTiming.core_export_s ?? result.core_export_seconds);
        const previewSeconds = Number(workflowTiming.preview_s);
        if (Number.isFinite(totalSeconds)) {{
          exportElapsedEl.textContent = '总用时 ' + totalSeconds.toFixed(1) + ' 秒';
        }}
        if (Number.isFinite(coreSeconds)) {{
          const previewText = Number.isFinite(previewSeconds) ? '，预览 ' + previewSeconds.toFixed(1) + ' 秒' : '';
          const parallel = result.core_parallel_timing || {{}};
          const poolSeconds = Number(parallel.parallel_worker_pool_s);
          const longestWorkerSeconds = Number(parallel.parallel_worker_max_s);
          const workerFloorSeconds = Number(parallel.parallel_worker_floor_s);
          const scheduleGapSeconds = Number(parallel.parallel_schedule_gap_s);
          const workerUtilization = Number(parallel.parallel_worker_utilization);
          const mergeSeconds = Number(parallel.parallel_merge_s);
          const parallelText = Number.isFinite(poolSeconds) && Number.isFinite(longestWorkerSeconds) && Number.isFinite(mergeSeconds)
            ? '；worker 池 ' + poolSeconds.toFixed(1) + ' 秒，最慢层 ' + longestWorkerSeconds.toFixed(1) + ' 秒'
              + (Number.isFinite(workerFloorSeconds) ? '，调度下限 ' + workerFloorSeconds.toFixed(1) + ' 秒' : '')
              + (Number.isFinite(scheduleGapSeconds) ? '，调度损失 ' + scheduleGapSeconds.toFixed(1) + ' 秒' : '')
              + (Number.isFinite(workerUtilization) ? '，并行利用率 ' + (workerUtilization * 100).toFixed(0) + '%' : '')
              + '，合并 ' + mergeSeconds.toFixed(1) + ' 秒'
            : '';
          exportProgressMessageEl.textContent = 'Core ' + coreSeconds.toFixed(1) + ' 秒' + previewText + parallelText + '；阶段进度不等同于剩余时间估算';
        }}
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = error.message;
      }} finally {{
        conformalSliceButton.disabled = false;
        conformalSliceButton.textContent = originalLabel;
      }}
    }});
    coreNpzPreviewButton.addEventListener('click', async () => {{
      const originalLabel = coreNpzPreviewButton.textContent;
      coreNpzPreviewButton.disabled = true;
      coreNpzPreviewButton.textContent = '正在选择文件…';
      try {{
        const response = await fetch('/choose-core-npz-preview', {{ method: 'POST' }});
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '请导入core处理后的npz');
        if (!result.cancelled) applyFinalCorePreview(result.preview, result.file_name);
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = error.message || '请导入core处理后的npz';
      }} finally {{
        coreNpzPreviewButton.disabled = false;
        coreNpzPreviewButton.textContent = originalLabel;
      }}
    }});
    if (surfaceNpzCollisionButton) surfaceNpzCollisionButton.addEventListener('click', async () => {{
      const originalLabel = surfaceNpzCollisionButton.textContent;
      if (surfaceNpzCollisionButton) surfaceNpzCollisionButton.disabled = true;
      surfaceNpzCollisionButton.textContent = '正在检查峰值层…';
      surfaceNpzCollisionResult.className = 'surfaceCollisionResult';
      surfaceNpzCollisionResult.textContent = '正在检查峰值曲率层，请稍候…';
      statusEl.className = 'status';
      statusEl.textContent = '正在以加热块实体和蜂窝 STL 孔洞截面检查最大曲率打印层…';
      try {{
        const response = await fetch('/check-surface-npz-collision', {{ method: 'POST' }});
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '碰撞检查失败');
        if (result.passed) {{
          statusEl.className = 'status ok';
          const clearance = Number(result.minimum_sampled_clearance_mm);
          const clearanceText = Number.isFinite(clearance) ? clearance.toFixed(3) + ' mm' : '无有效候选点';
          const coarsePitch = Number(result.coarse_sampling_pitch_mm);
          const finePitch = Number(result.refinement_sampling_pitch_mm);
          const refinedPoses = Number(result.refinement?.tested_pose_count);
          const refinementText = Number.isFinite(finePitch) && Number.isFinite(refinedPoses)
            ? `；${{coarsePitch.toFixed(1)}} mm 全路径初筛后，以 ${{finePitch.toFixed(1)}} mm 复核最小净空附近 ${{refinedPoses}} 个姿态`
            : '';
          const message = `通过：峰值层 ${{result.peak_layers.join('、')}} 未发现加热块实体相交；最小采样净空 ${{clearanceText}}（最终采样 ${{result.sampling_pitch_mm}} mm）${{refinementText}}。`;
          statusEl.textContent = message;
          surfaceNpzCollisionResult.className = 'surfaceCollisionResult ok';
          surfaceNpzCollisionResult.textContent = message;
        }} else {{
          const hit = result.collision;
          statusEl.className = 'status error';
          statusEl.textContent = `检测到碰撞：第 ${{hit.layer}} 层，峰值层路径姿态 #${{hit.pose_index + 1}}。已停止检查；加热块实体与蜂窝材料区域相交。`;
          surfaceNpzCollisionResult.className = 'surfaceCollisionResult error';
          surfaceNpzCollisionResult.textContent = statusEl.textContent;
        }}
      }} catch (error) {{
        statusEl.className = 'status error';
        statusEl.textContent = '碰撞检查无法完成：' + error.message;
        surfaceNpzCollisionResult.className = 'surfaceCollisionResult error';
        surfaceNpzCollisionResult.textContent = statusEl.textContent;
      }} finally {{
        surfaceNpzCollisionButton.disabled = false;
        surfaceNpzCollisionButton.textContent = originalLabel;
      }}
    }});
    surfaceNpzInput.addEventListener('change', async () => {{
      await loadMappedSurfaceNpz(surfaceNpzInput.files?.[0]);
    }});
    const exportProgressEl = document.getElementById('exportProgress');
    const exportProgressBarEl = document.getElementById('exportProgressBar');
    const exportProgressStateEl = document.getElementById('exportProgressState');
    const exportProgressMessageEl = document.getElementById('exportProgressMessage');
    const exportProgressValueEl = document.getElementById('exportProgressValue');
    const exportElapsedEl = document.getElementById('exportElapsed');
    const coreWarmupEl = document.getElementById('coreWarmup');
    const coreWarmupBarEl = document.getElementById('coreWarmupBar');
    const coreWarmupStateEl = document.getElementById('coreWarmupState');
    const coreWarmupValueEl = document.getElementById('coreWarmupValue');
    const downloadEl = document.getElementById('download');
    const layersEl = document.getElementById('layers');
    const outputNameEl = document.getElementById('outputName');
    const executedInfillPatternEl = document.getElementById('executedInfillPattern');
    const previewSurface = document.getElementById('previewSurface');
    const previewCanvas = document.getElementById('previewCanvas');
    const layerSlider = document.getElementById('layerSlider');
    const pathProgressControl = document.getElementById('pathProgressControl');
    const pathProgressSlider = document.getElementById('pathProgressSlider');
    const layerLabel = document.getElementById('layerLabel');
    const layerHeights = document.getElementById('layerHeights');
    const resinLayerHeight = document.getElementById('resinLayerHeight');
    const fiberLayerHeight = document.getElementById('fiberLayerHeight');
    const pathProgressLabel = document.getElementById('pathProgressLabel');
    const pathPlaybackControl = document.getElementById('pathPlaybackControl');
    const playCurrentPathButton = document.getElementById('playCurrentPath');
    const pathPlaybackRateInput = document.getElementById('pathPlaybackRate');
    const pathPlaybackRateLabel = document.getElementById('pathPlaybackRateLabel');
    const printSizeLabel = document.getElementById('printSizeLabel');
    const stlFileInput = document.getElementById('stlFile');
    const fiberJsonInput = document.getElementById('fiberJsonFile');
    const surfaceJsonInput = document.getElementById('surfaceJsonFile');
    const surfaceStartLayerInput = document.getElementById('surfaceStartLayer');
    const fiberNotice = document.getElementById('fiberNotice');
    const showLayerOverlayInput = document.getElementById('showLayerOverlay');
    const surfaceCurvatureTextCache = new WeakMap();
    let historicalOverlayCache = {{ preview: null, key: '', entries: [] }};
    let pendingPreviewFrame = null;
    const pathPlayback = {{
      entry: null,
      timeline: null,
      distanceMm: 0,
      running: false,
      frame: null,
      previousTimestamp: null,
    }};
    const PLAYBACK_MAX_SPEED_MM_PER_S = 8;
    const showLineWidthInput = document.getElementById('showLineWidth');
    const showExtrusionInput = document.getElementById('showExtrusion');
    const extrusionColorLegend = document.getElementById('extrusionColorLegend');
    const previewLineWidthValueEl = document.getElementById('previewLineWidthValue');
    const showPathEndpointsInput = document.getElementById('showPathEndpoints');
    const showPathPointsInput = document.getElementById('showPathPoints');
    const showDirectionInput = document.getElementById('showDirection');
    const showDirectionLabel = document.getElementById('showDirectionLabel');
    const showOuterContourInput = document.getElementById('showOuterContour');
    const showInnerContourInput = document.getElementById('showInnerContour');
    const showResinInfillInput = document.getElementById('showResinInfill');
    const showSolubleSupportInput = document.getElementById('showSolubleSupport');
    const showRaftPathsInput = document.getElementById('showRaftPaths');
    const showFiberPathsInput = document.getElementById('showFiberPaths');
    const showFiberLeadInPathsInput = document.getElementById('showFiberLeadInPaths');
    const showFiberCutEventsInput = document.getElementById('showFiberCutEvents');
    const showTravelPathsInput = document.getElementById('showTravelPaths');
    const showCoreTravelPathsInput = document.getElementById('showCoreTravelPaths');
    const slicingKernelInput = document.getElementById('slicingKernel');
    const layerHeightInput = document.getElementById('layerHeight');
    const firstLayerHeightInput = document.getElementById('firstLayerHeight');
    const lineWidthInput = document.getElementById('lineWidth');
    const planningLineWidthInput = document.getElementById('planningLineWidth');
    const infillOverlapInput = document.getElementById('infillOverlap');
    const trianglePathOptimizationInput = document.getElementById('trianglePathOptimization');
    const zigzagPathOptimizationInput = document.getElementById('zigzagPathOptimization');
    const printRaftInput = document.getElementById('printRaft');
    const raftBottomOffsetInput = document.getElementById('raftBottomOffset');
    const raftSecondOffsetInput = document.getElementById('raftSecondOffset');
    const prusaNativeSettings = document.getElementById('prusaNativeSettings');
    const prusaMatchFirstLayerFillInput = document.getElementById('prusaMatchFirstLayerFill');
    const prusaInfillWidthInput = document.getElementById('prusaInfillWidth');
    document.getElementById('prusaSkirtEnabled')?.closest('.prusaFeatureToggle')?.remove();
    document.getElementById('prusaSkirtSettings')?.remove();
    const prusaQuickFields = document.querySelectorAll('.prusaQuickField');
    const corePrimelineEnabledInput = document.getElementById('corePrimelineEnabled');
    const coreBuildPlateXInput = document.getElementById('coreBuildPlateX');
    const coreBuildPlateYInput = document.getElementById('coreBuildPlateY');
    const coreCenterPartOnBuildPlateInput = document.getElementById('coreCenterPartOnBuildPlate');
    const corePartPositionXInput = document.getElementById('corePartPositionX');
    const corePartPositionYInput = document.getElementById('corePartPositionY');
    const prusaRaftEnabledInput = document.getElementById('prusaRaftEnabled');
    const prusaRaftAutoContactInput = document.getElementById('prusaRaftAutoContact');
    const prusaRaftSettings = document.getElementById('prusaRaftSettings');
    const prusaRaftSettingIds = [
      'prusaRaftLayers', 'prusaRaftExpansion', 'prusaRaftFirstLayerDensity',
      'prusaRaftFirstLayerExpansion', 'prusaRaftContactDistance',
      'prusaRaftContactLayerHeight', 'prusaRaftContactDensity',
      'prusaRaftContactExtrusionWidth'
    ];
    const prusaBrimEnabledInput = document.getElementById('prusaBrimEnabled');
    const prusaBrimSettings = document.getElementById('prusaBrimSettings');
    const prusaStlBrimEnabledInput = document.getElementById('prusaStlBrimEnabled');
    const prusaStlBrimSettings = document.getElementById('prusaStlBrimSettings');
    const prusaSupportEnabledInput = document.getElementById('prusaSupportEnabled');
    const prusaSupportSettings = document.getElementById('prusaSupportSettings');
    const prusaSupportCurvedModeInput = document.getElementById('prusaSupportCurvedMode');
    const prusaCurvedSupportFields = document.getElementById('prusaCurvedSupportFields');
    const prusaSupportSummaryEl = document.getElementById('prusaSupportSummary');
    const prusaBrimSettingIds = [
      'prusaBrimWidth', 'prusaBrimType', 'prusaBrimSeparation', 'prusaBrimOneStroke'
    ];
    const legacyNativeSettings = document.getElementById('legacyNativeSettings');
    const legacyProcessSettings = document.getElementById('legacyProcessSettings');
    const legacyProcessBand = document.getElementById('legacyProcessBand');
    const legacyInfillControl = document.getElementById('legacyInfillControl');
    const infillPatternInput = document.getElementById('infillPattern');
    const infillSafetyNote = document.getElementById('infillSafetyNote');
    const pyslmNativeSettings = document.getElementById('pyslmNativeSettings');
    const pyslmHatcherInput = document.getElementById('pyslmHatcher');
    const pyslmPatternAutoInput = document.getElementById('pyslmPatternAuto');
    const stripeParameterIds = ['pyslmStripeWidth', 'pyslmStripeOverlap', 'pyslmStripeOffset'];
    const islandParameterIds = ['pyslmIslandWidth', 'pyslmIslandOverlap', 'pyslmIslandOffset'];
    const pyslmSupportedPatterns = new Set(['zigzag_horizontal', 'zigzag_vertical', 'zigzag_plus45', 'zigzag_minus45', 'isotropic']);
    const strictLayeredFallbackPatterns = {{
      grid: '严格实测线宽模式下，同层交叉会改为按层 0°/90° 单向之字形。',
      triangles: '严格实测线宽模式下，同层交叉会改为按层 0°/60°/120° 单向之字形。',
      gyroid: '严格实测线宽模式下，曲线局部近接会改为按层 45°/-45° 单向之字形。'
    }};
    const pyslmSettingsIds = [
      'pyslmHatcher', 'pyslmHatchSort', 'pyslmHatchAngle', 'pyslmLayerAngleIncrement',
      'pyslmHatchDistance', 'pyslmContourOffset', 'pyslmSpotCompensation',
      'pyslmVolumeOffset', 'pyslmOuterContours', 'pyslmInnerContours',
      'pyslmStripeWidth', 'pyslmStripeOverlap', 'pyslmStripeOffset',
      'pyslmIslandWidth', 'pyslmIslandOverlap', 'pyslmIslandOffset',
      'pyslmSimplificationFactor', 'pyslmSimplificationMode',
      'pyslmScanContourFirst', 'pyslmFixPolygons', 'pyslmSimplificationPreserveTopology'
    ];
    const initialCoreParams = {json.dumps(asdict(core_defaults), ensure_ascii=False)};
    const initialPrusaParams = {json.dumps(prusa_saved, ensure_ascii=False)};
    let previewData = null;
    let settingsSaveTimer = null;
    const coreNumberSettings = [
      ['coreResinLayerHeight', 'core_resin_layer_height', 'resin', 'layer_height_mm'],
      ['coreResinExtrusionScale', 'core_resin_extrusion_scale', 'resin', 'extrusion_scale'],
      ['coreResinFeed', 'core_resin_feed', 'resin', 'feed_mm_s'],
      ['coreResinFirstLayerFeed', 'core_resin_first_layer_feed', 'resin', 'first_layer_feed_mm_s'],
      ['coreResinTemp', 'core_resin_temp', 'resin', 'temperature_c'],
      ['coreResinPrimeLength', 'core_resin_prime_length', 'resin', 'prime_length_mm'],
      ['coreResinPrimeSpeed', 'core_resin_prime_speed', 'resin', 'prime_speed_mm_s'],
      ['coreResinRetractLength', 'core_resin_retract_length', 'resin', 'retract_length_mm'],
      ['coreResinRetractSpeed', 'core_resin_retract_speed', 'resin', 'retract_speed_mm_s'],
      ['coreResinLayerStartPrime', 'core_resin_layer_start_prime', 'resin', 'layer_start_prime_mm'],
      ['coreResinLayerEndRetract', 'core_resin_layer_end_retract', 'resin', 'layer_end_retract_mm'],
      ['coreResinCoastDistance', 'core_resin_coast_distance', 'resin', 'coast_distance_mm'],
      ['coreResinLayerLastCoastDistance', 'core_resin_layer_last_coast_distance', 'resin', 'layer_last_coast_distance_mm'],
      ['coreResinPvaExtrusionScale', 'core_resin_pva_extrusion_scale', 'resin', 'pva_extrusion_scale'],
      ['coreResinPvaFeed', 'core_resin_pva_feed', 'resin', 'pva_feed_mm_s'],
      ['coreResinPvaCornerMinSpeedRatio', 'core_resin_pva_corner_min_speed_ratio', 'resin', 'pva_corner_min_speed_ratio'],
      ['coreResinEOverride', 'core_resin_e_override', 'resin', 'e_per_mm_override'],
      ['coreFiberLayerHeight', 'core_fiber_layer_height', 'fiber', 'layer_height_mm'],
      ['coreFiberExtrusionScale', 'core_fiber_extrusion_scale', 'fiber', 'extrusion_scale'],
      ['coreFiberFeed', 'core_fiber_feed', 'fiber', 'feed_mm_s'],
      ['coreFiberFirstLayerFeed', 'core_fiber_first_layer_feed', 'fiber', 'first_layer_feed_mm_s'],
      ['coreFiberTemp', 'core_fiber_temp', 'fiber', 'temperature_c'],
      ['coreFiberStartAccel', 'core_fiber_start_accel', 'fiber', 'start_accel_s'],
      ['coreFiberCornerEffectiveHalfWidth', 'core_fiber_corner_effective_half_width', 'fiber', 'corner_effective_half_width_mm'],
      ['coreFiberCornerStraightRadius', 'core_fiber_corner_straight_radius', 'fiber', 'corner_straight_radius_mm'],
      ['coreFiberCornerFullRadius', 'core_fiber_corner_full_radius', 'fiber', 'corner_full_radius_mm'],
      ['coreFiberCornerMaxExtrusionScale', 'core_fiber_corner_max_extrusion_scale', 'fiber', 'corner_max_extrusion_scale'],
      ['coreFiberCornerCurvatureWindow', 'core_fiber_corner_curvature_window', 'fiber', 'corner_curvature_window_mm'],
      ['coreFiberCornerMinSpeedRatio', 'core_fiber_corner_min_speed_ratio', 'fiber', 'corner_min_speed_ratio'],
      ['coreFiberLeadInDistance', 'core_fiber_lead_in_distance', 'fiber', 'lead_in_distance_mm'],
      ['coreFiberLeadInFeed', 'core_fiber_lead_in_feed', 'fiber', 'lead_in_feed_mm_s'],
      ['coreTravelFeed', 'core_travel_feed', 'root', 'travel_feed_mm_s'],
      ['coreFirstLayerTravelFeed', 'core_first_layer_travel_feed', 'root', 'first_layer_travel_feed_mm_s'],
      ['corePrimeSettle', 'core_prime_settle', 'root', 'prime_settle_s'],
      ['coreDefaultA', 'core_default_a', 'root', 'default_a'],
      ['coreDefaultB', 'core_default_b', 'root', 'default_b'],
      ['coreDefaultC', 'core_default_c', 'root', 'default_c'],
      ['coreBuildPlateX', 'core_build_plate_x', 'root', 'build_plate_x_mm'],
      ['coreBuildPlateY', 'core_build_plate_y', 'root', 'build_plate_y_mm'],
      ['corePartPositionX', 'core_part_position_x', 'root', 'start_x_mm'],
      ['corePartPositionY', 'core_part_position_y', 'root', 'start_y_mm'],
      ['corePrimelinePositionX', 'core_primeline_position_x', 'root', 'primeline_x_mm'],
      ['corePrimelinePositionY', 'core_primeline_position_y', 'root', 'primeline_y_mm'],
      ['coreDt', 'core_dt', 'root', 'dt'],
      ['coreMaxTcpOrientationSpeed', 'core_max_tcp_orientation_speed', 'root', 'max_tcp_orientation_speed_deg_s'],
      ['coreCornerAngle', 'core_corner_angle', 'root', 'corner_angle_deg'],
      ['coreCornerRetreatRatio', 'core_corner_retreat_ratio', 'root', 'corner_retreat_ratio'],
      ['coreSplineMaxError', 'core_spline_max_error', 'root', 'spline_max_error_mm'],
      ['coreSplineMaxAngle', 'core_spline_max_angle', 'root', 'spline_max_angle_deg'],
      ['coreSourceMergeDistance', 'core_source_merge_distance', 'root', 'source_merge_distance_mm'],
      ['coreCornerRetreatMax', 'core_corner_retreat_max', 'root', 'corner_retreat_max_mm'],
      ['coreCornerBlendSegments', 'core_corner_blend_segments', 'root', 'corner_blend_segments'],
      ['coreDensity', 'core_density', 'root', 'density'],
      ['coreDegree', 'core_degree', 'root', 'degree'],
      ['coreMaxFitPoints', 'core_max_fit_points', 'root', 'max_fit_points_per_segment'],
      ['coreToolSafeLift', 'core_tool_safe_lift', 'export', 'tool_change_safe_lift_mm'],
      ['coreCutLift', 'core_cut_lift', 'export', 'cut_lift_mm'],
      ['coreCutRetractRatio', 'core_cut_retract_ratio', 'export', 'cut_retract_ratio'],
      ['coreCutRetractDelay', 'core_cut_retract_delay', 'export', 'cut_retract_delay_s'],
      ['coreCutTravelDelay', 'core_cut_travel_delay', 'export', 'cut_travel_delay_s'],
      ['coreInitialTool', 'core_initial_tool', 'export', 'initial_tool_id']
    ];
    const coreBooleanSettings = [
      ['coreCenterPartOnBuildPlate', 'core_center_part_on_build_plate', 'root', 'center_part_on_build_plate'],
      ['corePrimelineEnabled', 'core_primeline_enabled', 'root', 'primeline_enabled'],
      ['coreEnableExtrudeWait', 'core_enable_extrude_wait', 'export', 'enable_extrude_wait'],
      ['coreTravelExtrudeOverlap', 'core_enable_travel_extrude_overlap', 'export', 'enable_travel_extrude_overlap'],
      ['coreCutAbsoluteE', 'core_external_npz_cut_absolute_e', 'export', 'external_npz_cut_absolute_e'],
      ['coreFiberCornerOuterArcCompensation', 'core_fiber_corner_outer_arc_compensation', 'fiber', 'corner_outer_arc_compensation_enabled'],
      ['coreFiberCornerCapExtrusionRate', 'core_fiber_corner_cap_extrusion_rate', 'fiber', 'corner_cap_extrusion_rate'],
      ['coreFiberCornerSlowdown', 'core_fiber_corner_slowdown', 'fiber', 'corner_slowdown_enabled'],
      ['coreFiberLeadInEnabled', 'core_fiber_lead_in_enabled', 'fiber', 'lead_in_enabled'],
      ['coreResinPvaCornerSlowdown', 'core_resin_pva_corner_slowdown', 'resin', 'pva_corner_slowdown_enabled']
    ];
    const prusaNumberSettings = [
      ['layerHeight', 'layer_height'], ['firstLayerHeight', 'first_layer_height'],
      ['lineWidth', 'line_width'], ['prusaPerimeterCount', 'prusa_perimeter_count'],
      ['prusaInfillDensity', 'prusa_infill_density'], ['prusaContourInfillOverlap', 'prusa_contour_infill_overlap'],
      ['prusaRaftLayers', 'prusa_raft_layers'], ['prusaRaftExpansion', 'prusa_raft_expansion'],
      ['prusaRaftFirstLayerDensity', 'prusa_raft_first_layer_density'],
      ['prusaRaftFirstLayerExpansion', 'prusa_raft_first_layer_expansion'],
      ['prusaRaftContactDistance', 'prusa_raft_contact_distance'],
      ['prusaRaftContactLayerHeight', 'prusa_raft_contact_layer_height'],
      ['prusaRaftContactDensity', 'prusa_raft_contact_density'],
      ['prusaRaftContactExtrusionWidth', 'prusa_raft_contact_extrusion_width'],
      ['prusaBrimWidth', 'prusa_brim_width'], ['prusaBrimSeparation', 'prusa_brim_separation'],
      ['prusaStlBrimWidth', 'prusa_stl_brim_width'], ['prusaStlBrimSeparation', 'prusa_stl_brim_separation'],
      ['prusaExternalPerimeterWidth', 'prusa_external_perimeter_width'],
      ['prusaPerimeterWidth', 'prusa_perimeter_width'], ['prusaInfillWidth', 'prusa_infill_width'],
      ['prusaXySizeCompensation', 'prusa_xy_size_compensation'],
      ['prusaElephantFootCompensation', 'prusa_elephant_foot_compensation'],
      ['prusaInfillAnchor', 'prusa_infill_anchor'], ['prusaInfillAnchorMax', 'prusa_infill_anchor_max'],
      ['prusaAvoidCrossingMaxDetour', 'prusa_avoid_crossing_max_detour'],
      ['prusaMinInfillLength', 'prusa_min_infill_length'],
      ['prusaSupportThreshold', 'prusa_support_threshold'],
      ['prusaSupportSpacing', 'prusa_support_spacing'],
      ['prusaSupportInterfaceLayers', 'prusa_support_interface_layers'],
      ['prusaSupportInterfaceSpacing', 'prusa_support_interface_spacing'],
      ['prusaSupportXySpacing', 'prusa_support_xy_spacing'],
      ['prusaSupportContactDistance', 'prusa_support_contact_distance'],
      ['prusaSupportClosingRadius', 'prusa_support_closing_radius'],
      ['prusaSupportExtrusionWidth', 'prusa_support_extrusion_width'],
      ['prusaSupportPauseSafeLift', 'prusa_support_pause_safe_lift'],
      ['prusaSupportPauseParkOffsetX', 'prusa_support_pause_park_offset_x'],
      ['prusaSupportPauseParkOffsetY', 'prusa_support_pause_park_offset_y'],
      ['prusaSupportCurvedGridStep', 'prusa_support_curved_grid_step'],
      ['prusaSupportCurvedSmoothSigma', 'prusa_support_curved_smooth_sigma'],
      ['prusaSupportCurvedMaxSlopeDeg', 'prusa_support_curved_max_slope_deg'],
      ['prusaSupportCurvedMaxThicknessRatio', 'prusa_support_curved_max_thickness_ratio'],
      ['prusaSupportCurvedXyExpansion', 'prusa_support_curved_xy_expansion'],
      ['prusaSupportCurvedFlatBaseLayers', 'prusa_support_curved_flat_base_layers']
    ];
    const prusaBooleanSettings = [
      ['prusaPrintPerimeters', 'prusa_print_perimeters'], ['prusaRaftEnabled', 'prusa_raft_enabled'],
      ['prusaMatchFirstLayerFill', 'prusa_match_first_layer_fill'],
      ['prusaInfillZigzagOneStroke', 'prusa_infill_zigzag_one_stroke'],
      ['prusaMinTravel', 'prusa_min_travel'],
      ['prusaRaftAutoContact', 'prusa_raft_auto_contact'],
      ['prusaGapFillEnabled', 'prusa_gap_fill_enabled'],
      ['prusaBrimEnabled', 'prusa_brim_enabled'], ['prusaBrimOneStroke', 'prusa_brim_one_stroke'],
      ['prusaStlBrimEnabled', 'prusa_stl_brim_enabled'], ['prusaStlBrimOneStroke', 'prusa_stl_brim_one_stroke'],
      ['prusaSupportEnabled', 'prusa_support_enabled'],
      ['prusaSupportStageBeforePart', 'prusa_support_stage_before_part'],
      ['prusaSupportBuildplateOnly', 'prusa_support_buildplate_only'],
      ['prusaSupportSynchronizeLayers', 'prusa_support_synchronize_layers'],
      ['prusaSupportWithSheath', 'prusa_support_with_sheath'],
      ['prusaFiberOnFirstResinLayer', 'prusa_fiber_on_first_resin_layer']
    ];
    const prusaSelectSettings = [
      ['slicingKernel', 'slicing_kernel'], ['buildAxis', 'build_axis'],
      ['prusaInfillPattern', 'prusa_infill_pattern'], ['prusaPerimeterGenerator', 'prusa_perimeter_generator'],
      ['prusaSeamPosition', 'prusa_seam_position'], ['prusaBrimType', 'prusa_brim_type'],
      ['prusaStlBrimType', 'prusa_stl_brim_type'],
      ['prusaSupportStyle', 'prusa_support_style'],
      ['prusaSupportPattern', 'prusa_support_pattern'],
      ['prusaSupportInterfacePattern', 'prusa_support_interface_pattern'],
      ['prusaSupportCurvedMode', 'prusa_support_curved_mode']
    ];
    function setInitialValue(id, value) {{
      const input = document.getElementById(id);
      if (!input || value === null || value === undefined || value === '') return;
      const normalized = String(value);
      if (input instanceof HTMLSelectElement && !Array.from(input.options).some((option) => option.value === normalized)) return;
      input.value = normalized;
    }}
    function applyInitialSavedSettings() {{
      const core = initialCoreParams || {{}};
      for (const [id, unused, group, key] of coreNumberSettings) {{
        const source = group === 'root' ? core : core[group];
        if (source) setInitialValue(id, source[key]);
      }}
      for (const [id, unused, group, key] of coreBooleanSettings) {{
        const input = document.getElementById(id);
        const source = group === 'root' ? core : core[group];
        if (input && source && source[key] !== undefined) input.checked = Boolean(source[key]);
      }}
      // Core owns the part origin now.  Prefer its persisted value over the
      // retired Prusa aliases, which may remain at their old 10/10 defaults.
      setInitialValue('corePartPositionX', core.start_x_mm ?? initialPrusaParams.prusa_start_x_mm);
      setInitialValue('corePartPositionY', core.start_y_mm ?? initialPrusaParams.prusa_start_y_mm);
      setInitialValue('corePrimelinePositionX', core.primeline_x_mm ?? 0);
      setInitialValue('corePrimelinePositionY', core.primeline_y_mm ?? -10);
      setInitialValue('layerHeight', initialPrusaParams.layer_height ?? core.resin?.layer_height_mm);
      setInitialValue('firstLayerHeight', initialPrusaParams.first_layer_height ?? core.resin?.layer_height_mm);
      for (const [id, key] of prusaNumberSettings) setInitialValue(id, initialPrusaParams[key]);
      for (const [id, key] of prusaSelectSettings) setInitialValue(id, initialPrusaParams[key]);
      for (const [id, key] of prusaBooleanSettings) {{
        const input = document.getElementById(id);
        if (input && initialPrusaParams[key] !== undefined) input.checked = Boolean(initialPrusaParams[key]);
      }}
    }}
    function collectPersistentSettings() {{
      const core = {{}};
      for (const [id, name] of coreNumberSettings) {{
        const input = document.getElementById(id);
        if (input) core[name] = input.value;
      }}
      for (const [id, name] of coreBooleanSettings) {{
        const input = document.getElementById(id);
        if (input) core[name] = input.checked;
      }}
      const prusa = {{}};
      for (const [id, name] of prusaNumberSettings) {{
        const input = document.getElementById(id);
        if (input) prusa[name] = input.value;
      }}
      for (const [id, name] of prusaBooleanSettings) {{
        const input = document.getElementById(id);
        if (input) prusa[name] = input.checked;
      }}
      for (const [id, name] of prusaSelectSettings) {{
        const input = document.getElementById(id);
        if (input) prusa[name] = input.value;
      }}
      return {{ core, prusa }};
    }}

    function coreFieldParamName(id) {{
      // ``corePrimelinePositionY`` must become
      // ``core_primeline_position_y``.  Removing five fixed characters loses
      // the first field letter, while replacing capitals before normalizing
      // the first one produces a double underscore.
      const field = String(id || '').replace(/^core/, '');
      const normalized = field
        .replace(/^[A-Z]/, letter => letter.toLowerCase())
        .replace(/[A-Z]/g, letter => '_' + letter.toLowerCase());
      return 'core_' + normalized;
    }}

    function scheduleSettingsSave() {{
      window.clearTimeout(settingsSaveTimer);
      settingsSaveTimer = window.setTimeout(() => {{
        fetch('/ui-settings', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(collectPersistentSettings())
        }}).catch(() => {{}});
      }}, 120);
    }}
    function installSettingsPersistence() {{
      const coreIds = new Set([
        ...coreNumberSettings.map(([id]) => id), ...coreBooleanSettings.map(([id]) => id),
      ]);
      const ids = [
        ...coreNumberSettings.map(([id]) => id), ...coreBooleanSettings.map(([id]) => id),
        ...prusaNumberSettings.map(([id]) => id), ...prusaBooleanSettings.map(([id]) => id),
        ...prusaSelectSettings.map(([id]) => id)
      ];
      for (const id of ids) {{
        const input = document.getElementById(id);
        if (input) {{
          const onChange = () => {{
            scheduleSettingsSave();
            if (coreIds.has(id) && typeof scheduleHoneycombEstimate === 'function') {{
              scheduleHoneycombEstimate();
            }}
          }};
          input.addEventListener('input', onChange);
          input.addEventListener('change', onChange);
        }}
      }}
    }}
    function magnitudeStepForValue(value) {{
      const magnitude = Math.abs(Number(value));
      if (!Number.isFinite(magnitude) || magnitude === 0) return null;
      return magnitude < 1 ? 10 ** Math.floor(Math.log10(magnitude)) : 1;
    }}
    function decimalPlaces(valueText) {{
      const text = String(valueText ?? '').trim().toLowerCase();
      if (!text || !Number.isFinite(Number(text))) return 0;
      const [coefficient, exponentText] = text.split('e');
      const coefficientPlaces = (coefficient.split('.')[1] || '').length;
      const exponent = Number(exponentText || 0);
      return Math.max(0, coefficientPlaces - exponent);
    }}
    function installMagnitudeNumberStepping() {{
      for (const input of document.querySelectorAll('input[type="number"]')) {{
        if (input.dataset.magnitudeSpinnerInstalled === 'true') continue;
        input.dataset.magnitudeSpinnerInstalled = 'true';
        input.dataset.magnitudeLastValue = input.value;
        const adjustValue = (targetInput, direction) => {{
          const current = Number.parseFloat(targetInput.value);
          const step = magnitudeStepForValue(current);
          if (!Number.isFinite(current) || step === null || !Number.isFinite(direction)) return;
          const requested = current + (direction > 0 ? step : -step);
          let next = requested;
          const min = targetInput.min.trim() === '' ? null : Number(targetInput.min);
          const max = targetInput.max.trim() === '' ? null : Number(targetInput.max);
          if (min !== null && Number.isFinite(min)) next = Math.max(min, next);
          if (max !== null && Number.isFinite(max)) next = Math.min(max, next);
          const clamped = next !== requested;
          const places = Math.max(
            decimalPlaces(String(current)),
            decimalPlaces(String(step)),
            clamped ? decimalPlaces(String(next)) : 0,
          );
          targetInput.value = String(Number(next.toFixed(places)));
          targetInput.dataset.magnitudeLastValue = targetInput.value;
          targetInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
          targetInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
        }};
        const wrapper = document.createElement('span');
        wrapper.className = 'magnitudeInputWrap';
        input.parentNode.insertBefore(wrapper, input);
        wrapper.appendChild(input);
        const buttons = document.createElement('span');
        buttons.className = 'magnitudeSpinButtons';
        const makeButton = (symbol, direction, label) => {{
          const button = document.createElement('button');
          button.type = 'button';
          button.className = 'magnitudeSpinButton';
          button.textContent = symbol;
          button.dataset.magnitudeDirection = String(direction);
          button.setAttribute('aria-label', label);
          button.addEventListener('pointerdown', (event) => event.preventDefault());
          button.addEventListener('click', (event) => {{
            event.preventDefault();
            event.stopPropagation();
            const targetInput = event.currentTarget.closest('.magnitudeInputWrap')?.querySelector('input[type="number"]');
            if (!targetInput || targetInput.disabled) return;
            adjustValue(targetInput, Number(event.currentTarget.dataset.magnitudeDirection));
          }});
          buttons.appendChild(button);
        }};
        makeButton('▲', 1, '增加当前数量级');
        makeButton('▼', -1, '减少当前数量级');
        wrapper.appendChild(buttons);
        // Keep the native spinner appearance while preserving the existing
        // magnitude-based increment/decrement behavior.
        input.addEventListener('pointerdown', (event) => {{
          if (input.disabled || event.button !== 0) return;
          const rect = input.getBoundingClientRect();
          const localX = event.clientX - rect.left;
          const localY = event.clientY - rect.top;
          const spinnerWidth = Math.min(24, Math.max(16, rect.height * 0.9));
          if (
            !Number.isFinite(localX) || !Number.isFinite(localY)
            || localX < rect.width - spinnerWidth
            || localY < 0 || localY > rect.height
          ) return;
          event.preventDefault();
          event.stopPropagation();
          adjustValue(input, localY < rect.height / 2 ? 1 : -1);
        }});
        input.addEventListener('keydown', (event) => {{
          if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
          event.preventDefault();
          adjustValue(input, event.key === 'ArrowUp' ? 1 : -1);
        }});
        input.addEventListener('input', () => {{
          input.dataset.magnitudeLastValue = input.value;
        }});
        input.addEventListener('change', () => {{
          input.dataset.magnitudeLastValue = input.value;
        }});
      }}
    }}
    function installAdvancedPopups() {{
      const advancedIds = ['prusaAdvancedSettings', 'coreProcessSettings'];
      let activePopup = null;
      let activeSummary = null;
      let dragState = null;

      const clampPopup = (popup) => {{
        const rect = popup.getBoundingClientRect();
        const left = Math.max(12, Math.min(popup.offsetLeft, window.innerWidth - rect.width - 12));
        const isCorePopup = popup.classList.contains('coreAdvancedPopup');
        const top = isCorePopup
          ? Math.max(12, popup.offsetTop)
          : Math.max(12, Math.min(popup.offsetTop, window.innerHeight - rect.height - 12));
        popup.style.left = left + 'px';
        popup.style.top = top + 'px';
      }};
      const closePopup = (popup, trigger) => {{
        popup.classList.remove('visible');
        popup.setAttribute('aria-hidden', 'true');
        trigger.setAttribute('aria-expanded', 'false');
        if (activePopup === popup) {{
          activePopup = null;
          activeSummary = null;
        }}
      }};
      const openPopup = (popup, trigger) => {{
        if (activePopup && activePopup !== popup && activeSummary) closePopup(activePopup, activeSummary);
        activePopup = popup;
        activeSummary = trigger;
        const isCorePopup = popup.dataset.coreAdvanced === 'true';
        const widthLimit = isCorePopup ? 1180 : 900;
        const heightLimit = isCorePopup ? 960 : 680;
        const width = Math.min(widthLimit, window.innerWidth - 24);
        const height = Math.min(heightLimit, window.innerHeight - 24);
        popup.classList.toggle('coreAdvancedPopup', isCorePopup);
        popup.style.width = Math.max(320, width) + 'px';
        popup.style.height = isCorePopup ? 'auto' : Math.max(180, height) + 'px';
        popup.style.maxHeight = isCorePopup ? 'none' : '';
        popup.style.left = isCorePopup
          ? Math.max(12, window.scrollX + (window.innerWidth - width) / 2) + 'px'
          : Math.max(12, (window.innerWidth - width) / 2) + 'px';
        popup.style.top = isCorePopup
          ? Math.max(12, window.scrollY + 12) + 'px'
          : Math.max(12, (window.innerHeight - height) / 2) + 'px';
        popup.style.transform = 'none';
        popup.classList.add('visible');
        popup.setAttribute('aria-hidden', 'false');
        trigger.setAttribute('aria-expanded', 'true');
        clampPopup(popup);
      }};

      for (const id of advancedIds) {{
        const host = document.getElementById(id);
        if (!host) continue;
        const summary = host.querySelector(':scope > summary');
        if (!summary) continue;
        const providedTrigger = id === 'coreProcessSettings'
          ? document.getElementById('coreProcessSettingsTopButton')
          : null;
        const trigger = providedTrigger || document.createElement('button');
        trigger.type = 'button';
        if (!providedTrigger) {{
          trigger.className = 'advancedPopupTrigger';
          trigger.textContent = summary.textContent.trim();
          host.insertBefore(trigger, summary);
        }} else {{
          trigger.title = summary.textContent.trim();
        }}
        trigger.setAttribute('aria-haspopup', 'dialog');
        trigger.setAttribute('aria-expanded', 'false');
        summary.hidden = true;
        const body = document.createElement('div');
        body.className = 'advancedPopupBody';
        while (summary.nextSibling) body.appendChild(summary.nextSibling);
        const popup = document.createElement('div');
        popup.className = 'advancedPopup';
        popup.dataset.coreAdvanced = String(id === 'coreProcessSettings');
        popup.setAttribute('role', 'dialog');
        popup.setAttribute('aria-modal', 'false');
        popup.setAttribute('aria-hidden', 'true');
        const header = document.createElement('div');
        header.className = 'advancedPopupHeader';
        const title = document.createElement('span');
        title.className = 'advancedPopupTitle';
        title.textContent = summary.textContent.trim();
        const closeButton = document.createElement('button');
        closeButton.type = 'button';
        closeButton.className = 'advancedPopupClose';
        closeButton.setAttribute('aria-label', '关闭');
        closeButton.textContent = '×';
        header.append(title, closeButton);
        popup.append(header, body);
        document.body.appendChild(popup);
        host.open = true;
        trigger.addEventListener('click', () => {{
          if (popup.classList.contains('visible')) closePopup(popup, trigger);
          else openPopup(popup, trigger);
        }});
        closeButton.addEventListener('click', () => closePopup(popup, trigger));
        header.addEventListener('pointerdown', (event) => {{
          if (event.target === closeButton) return;
          dragState = {{
            popup,
            pointerId: event.pointerId,
            startX: event.clientX,
            startY: event.clientY,
            left: popup.offsetLeft,
            top: popup.offsetTop
          }};
          header.setPointerCapture(event.pointerId);
        }});
        header.addEventListener('pointermove', (event) => {{
          if (!dragState || dragState.popup !== popup || dragState.pointerId !== event.pointerId) return;
          popup.style.left = dragState.left + event.clientX - dragState.startX + 'px';
          popup.style.top = dragState.top + event.clientY - dragState.startY + 'px';
          clampPopup(popup);
        }});
        const finishDrag = (event) => {{
          if (dragState?.popup === popup && dragState.pointerId === event.pointerId) dragState = null;
        }};
        header.addEventListener('pointerup', finishDrag);
        header.addEventListener('pointercancel', finishDrag);
      }}
      document.addEventListener('pointerdown', (event) => {{
        if (activePopup && !activePopup.contains(event.target) && event.target !== activeSummary) {{
          closePopup(activePopup, activeSummary);
        }}
      }});
      document.addEventListener('keydown', (event) => {{
        if (event.key === 'Escape' && activePopup && activeSummary) {{
          event.preventDefault();
          const summaryToFocus = activeSummary;
          closePopup(activePopup, activeSummary);
          summaryToFocus.focus();
        }}
      }});
      window.addEventListener('resize', () => {{
        if (activePopup) clampPopup(activePopup);
      }});
    }}
    function installPopupSelects() {{
      const selects = Array.from(document.querySelectorAll('select'));
      if (!selects.length) return;

      const layer = document.createElement('div');
      layer.className = 'selectPopupLayer';
      layer.hidden = true;
      layer.innerHTML = `
        <div id="selectPopup" class="selectPopup" role="dialog" aria-modal="true" hidden>
          <div class="selectPopupHeader">
            <span class="selectPopupTitle"></span>
            <button type="button" class="selectPopupClose" aria-label="关闭">×</button>
          </div>
          <div class="selectPopupOptions" role="listbox"></div>
        </div>`;
      document.body.appendChild(layer);

      const popup = layer.querySelector('.selectPopup');
      const title = layer.querySelector('.selectPopupTitle');
      const closeButton = layer.querySelector('.selectPopupClose');
      const optionsPanel = layer.querySelector('.selectPopupOptions');
      let activeSelect = null;
      let activeTrigger = null;
      let dragState = null;

      const close = () => {{
        if (activeTrigger) activeTrigger.setAttribute('aria-expanded', 'false');
        activeSelect = null;
        activeTrigger = null;
        popup.hidden = true;
        layer.hidden = true;
        layer.style.pointerEvents = 'none';
      }};
      const updateTrigger = (select, trigger) => {{
        const selected = select.options[select.selectedIndex];
        trigger.querySelector('.popupSelectLabel').textContent = selected?.textContent || '';
        trigger.disabled = select.disabled;
      }};
      const clampPopup = () => {{
        if (popup.hidden) return;
        const width = popup.getBoundingClientRect().width;
        const height = popup.getBoundingClientRect().height;
        const left = Math.max(12, Math.min(Number.parseFloat(popup.style.left) || 12, window.innerWidth - width - 12));
        const top = Math.max(12, Math.min(Number.parseFloat(popup.style.top) || 12, window.innerHeight - height - 12));
        popup.style.left = left + 'px';
        popup.style.top = top + 'px';
      }};
      const open = (select, trigger) => {{
        if (select.disabled) return;
        if (activeSelect === select) {{
          close();
          return;
        }}
        activeSelect = select;
        activeTrigger = trigger;
        title.textContent = select.dataset.popupTitle || select.id || '选择';
        optionsPanel.innerHTML = '';
        for (const option of select.options) {{
          const optionButton = document.createElement('button');
          optionButton.type = 'button';
          optionButton.className = 'selectPopupOption';
          optionButton.textContent = option.textContent;
          optionButton.disabled = option.disabled;
          optionButton.setAttribute('role', 'option');
          optionButton.setAttribute('aria-selected', option.value === select.value ? 'true' : 'false');
          optionButton.addEventListener('click', () => {{
            select.value = option.value;
            select.dispatchEvent(new Event('change', {{ bubbles: true }}));
            updateTrigger(select, trigger);
            close();
            trigger.focus();
          }});
          optionsPanel.appendChild(optionButton);
        }}
        const triggerRect = trigger.getBoundingClientRect();
        const width = Math.min(Math.max(triggerRect.width, 240), Math.max(240, window.innerWidth - 24));
        popup.style.width = width + 'px';
        popup.style.left = Math.max(12, Math.min(triggerRect.left, window.innerWidth - width - 12)) + 'px';
        popup.style.top = Math.max(12, Math.min(triggerRect.bottom + 8, window.innerHeight - 220)) + 'px';
        layer.hidden = false;
        layer.style.pointerEvents = 'auto';
        popup.hidden = false;
        clampPopup();
        optionsPanel.querySelector('[aria-selected="true"]')?.focus();
      }};

      closeButton.addEventListener('click', close);
      layer.addEventListener('pointerdown', (event) => {{
        if (event.target === layer) close();
      }});
      document.addEventListener('keydown', (event) => {{
        if (event.key === 'Escape' && !popup.hidden) {{
          event.preventDefault();
          close();
        }}
      }});
      window.addEventListener('resize', clampPopup);
      const header = layer.querySelector('.selectPopupHeader');
      header.addEventListener('pointerdown', (event) => {{
        if (event.target === closeButton || popup.hidden) return;
        dragState = {{
          pointerId: event.pointerId,
          startX: event.clientX,
          startY: event.clientY,
          left: popup.offsetLeft,
          top: popup.offsetTop
        }};
        header.setPointerCapture(event.pointerId);
      }});
      header.addEventListener('pointermove', (event) => {{
        if (!dragState || dragState.pointerId !== event.pointerId) return;
        popup.style.left = dragState.left + event.clientX - dragState.startX + 'px';
        popup.style.top = dragState.top + event.clientY - dragState.startY + 'px';
        clampPopup();
      }});
      const finishDrag = (event) => {{
        if (dragState?.pointerId === event.pointerId) dragState = null;
      }};
      header.addEventListener('pointerup', finishDrag);
      header.addEventListener('pointercancel', finishDrag);

      for (const select of selects) {{
        const wrapper = document.createElement('div');
        wrapper.className = 'popupSelect';
        const trigger = document.createElement('button');
        trigger.type = 'button';
        trigger.className = 'popupSelectTrigger';
        trigger.setAttribute('aria-haspopup', 'dialog');
        trigger.setAttribute('aria-expanded', 'false');
        trigger.setAttribute('aria-controls', 'selectPopup');
        const label = document.createElement('span');
        label.className = 'popupSelectLabel';
        trigger.appendChild(label);
        select.classList.add('popupSelectNative');
        select.setAttribute('aria-hidden', 'true');
        select.tabIndex = -1;
        const labelElement = document.querySelector('label[for="' + select.id + '"]');
        select.dataset.popupTitle = labelElement?.textContent?.trim() || select.id || '选择';
        select.parentNode.insertBefore(wrapper, select);
        wrapper.appendChild(select);
        wrapper.appendChild(trigger);
        updateTrigger(select, trigger);
        select.addEventListener('change', () => updateTrigger(select, trigger));
        const observer = new MutationObserver(() => updateTrigger(select, trigger));
        observer.observe(select, {{ attributes: true, attributeFilter: ['disabled'] }});
        trigger.addEventListener('click', () => open(select, trigger));
        trigger.addEventListener('keydown', (event) => {{
          if (event.key === 'Enter' || event.key === ' ' || event.key === 'ArrowDown') {{
            event.preventDefault();
            open(select, trigger);
          }}
        }});
      }}
    }}
    const viewerState = {{
      zoom: 1.0,
      centerX: null,
      centerY: null,
      centerZ: null,
      surfaceYaw: -0.72,
      surfacePitch: -0.58,
      surfacePanX: 0,
      surfacePanY: 0,
      dragging: false,
      dragMode: null,
      pointerId: null,
      lastX: 0,
      lastY: 0
    }};
    const printHeadAsset = {{ data: null, error: null }};
    fetch('/assets/printhead/printhead_interference_check.preview.json?v=mesh-preflight-v6')
      .then((response) => {{
        if (!response.ok) throw new Error(`HTTP ${{response.status}}`);
        return response.json();
      }})
      .then((data) => {{
        printHeadAsset.data = data;
        drawPreview();
      }})
      .catch((error) => {{
        printHeadAsset.error = error;
        console.warn('Printhead preview asset unavailable:', error);
      }});
    function updatePyslmStrategyDefaults() {{
      if (!pyslmPatternAutoInput.checked) return;
      const layerHeight = Number(layerHeightInput.value);
      const lineWidth = Number(lineWidthInput.value);
      if (!(layerHeight > 0) || !(lineWidth > 0)) return;
      const width = Math.max(lineWidth * 5.0, layerHeight * 10.0);
      const overlap = Math.min(0.1, lineWidth * 0.05, layerHeight * 0.2);
      for (const id of ['pyslmStripeWidth', 'pyslmIslandWidth']) {{
        document.getElementById(id).value = width.toFixed(3).replace(/\\.0+$/, '').replace(/(\\.\\d*?)0+$/, '$1');
      }}
      for (const id of ['pyslmStripeOverlap', 'pyslmIslandOverlap']) {{
        document.getElementById(id).value = overlap.toFixed(3).replace(/\\.0+$/, '').replace(/(\\.\\d*?)0+$/, '$1');
      }}
      for (const id of ['pyslmStripeOffset', 'pyslmIslandOffset']) {{
        document.getElementById(id).value = '0.5';
      }}
    }}
    function syncKernelControls() {{
      const isPyslm = slicingKernelInput.value === 'pyslm';
      const isLegacy = slicingKernelInput.value === 'legacy';
      const setPanelState = (panel, active) => {{
        panel.hidden = !active;
        for (const control of panel.querySelectorAll('input, select, textarea')) {{
          control.disabled = !active;
        }}
      }};
      setPanelState(prusaNativeSettings, !isPyslm && !isLegacy);
      const kernelBadgeEl = document.getElementById('slicerKernelBadge');
      if (kernelBadgeEl) {{
        kernelBadgeEl.textContent = isPyslm ? '当前内核：PySLM' : (isLegacy ? '当前内核：Legacy' : '当前内核：Prusa');
      }}
      const isPrusa = !isPyslm && !isLegacy;
      const matchFirstLayerFill = isPrusa && prusaMatchFirstLayerFillInput.checked;
      layerHeightInput.disabled = matchFirstLayerFill;
      prusaInfillWidthInput.disabled = !isPrusa || matchFirstLayerFill;
      setPanelState(prusaStlBrimSettings, !isPyslm && !isLegacy && prusaStlBrimEnabledInput.checked);
      const prusaSupportVisible = !isPyslm && !isLegacy && prusaSupportEnabledInput.checked;
      setPanelState(prusaSupportSettings, prusaSupportVisible);
      if (prusaCurvedSupportFields) {{
        setPanelState(
          prusaCurvedSupportFields,
          prusaSupportVisible && prusaSupportCurvedModeInput?.value === 'freeform_conformal',
        );
      }}
      for (const field of prusaQuickFields) {{
        field.hidden = isPyslm || isLegacy;
        for (const control of field.querySelectorAll('input, select, textarea')) {{
          control.disabled = isPyslm || isLegacy;
        }}
      }}
      setPanelState(legacyNativeSettings, isLegacy);
      setPanelState(legacyProcessSettings, isLegacy);
      if (legacyProcessBand) legacyProcessBand.hidden = !isLegacy;
      setPanelState(pyslmNativeSettings, isPyslm);
      raftBottomOffsetInput.disabled = !isLegacy || !printRaftInput.checked;
      raftSecondOffsetInput.disabled = !isLegacy || !printRaftInput.checked;
      const prusaRaftEnabled = !isPyslm && !isLegacy && prusaRaftEnabledInput.checked;
      // 筏层相关 UI 已按需求隐藏，即使旧配置中为 true 也不再显示。
      prusaRaftSettings.hidden = true;
      for (const id of prusaRaftSettingIds) {{
        document.getElementById(id).disabled = !prusaRaftEnabled;
      }}
      prusaRaftAutoContactInput.disabled = !prusaRaftEnabled;
      const manualContactEnabled = prusaRaftEnabled && !prusaRaftAutoContactInput.checked;
      for (const id of ['prusaRaftContactLayerHeight', 'prusaRaftContactDensity', 'prusaRaftContactExtrusionWidth']) {{
        document.getElementById(id).disabled = !manualContactEnabled;
      }}
      const prusaBrimEnabled = prusaBrimEnabledInput.checked;
      prusaBrimSettings.hidden = !prusaBrimEnabled;
      for (const id of prusaBrimSettingIds) {{
        document.getElementById(id).disabled = !prusaBrimEnabled;
      }}
      infillSafetyNote.textContent = isLegacy
        ? (strictLayeredFallbackPatterns[infillPatternInput.value] || '')
        : '';
      updatePyslmStrategyDefaults();
      const strategy = pyslmHatcherInput.value;
      const stripeEnabled = isPyslm && strategy === 'stripe';
      const islandEnabled = isPyslm && (strategy === 'island' || strategy === 'basic_island');
      for (const id of stripeParameterIds) {{
        document.getElementById(id).disabled = !stripeEnabled || pyslmPatternAutoInput.checked;
      }}
      for (const id of islandParameterIds) {{
        document.getElementById(id).disabled = !islandEnabled || pyslmPatternAutoInput.checked;
      }}
      updatePreviewLineWidthValue();
      syncBuildPlateCenteringControls();
    }}
    function syncBuildPlateCenteringControls() {{
      const centered = Boolean(coreCenterPartOnBuildPlateInput?.checked);
      if (corePartPositionXInput) corePartPositionXInput.disabled = centered;
      if (corePartPositionYInput) corePartPositionYInput.disabled = centered;
      if (centered) {{
        const plateX = Number(coreBuildPlateXInput?.value);
        const plateY = Number(coreBuildPlateYInput?.value);
        if (Number.isFinite(plateX) && plateX > 0 && corePartPositionXInput) {{
          corePartPositionXInput.value = String(Number((plateX * 0.5).toFixed(3)));
        }}
        if (Number.isFinite(plateY) && plateY > 0 && corePartPositionYInput) {{
          corePartPositionYInput.value = String(Number((plateY * 0.5).toFixed(3)));
        }}
      }}
    }}
    function updatePreviewLineWidthValue() {{
      const previewWidth = Number(previewData?.line_widths?.resin);
      const configuredWidth = slicingKernelInput.value === 'legacy'
        ? Number(planningLineWidthInput.value)
        : Number(lineWidthInput.value);
      const width = Number.isFinite(previewWidth) && previewWidth > 0
        ? previewWidth
        : configuredWidth;
      previewLineWidthValueEl.textContent = Number.isFinite(width) && width > 0
        ? String(Number(width.toFixed(3))) + ' mm'
        : '-';
    }}
    slicingKernelInput.addEventListener('change', syncKernelControls);
    infillPatternInput.addEventListener('change', syncKernelControls);
    pyslmHatcherInput.addEventListener('change', syncKernelControls);
    pyslmPatternAutoInput.addEventListener('change', syncKernelControls);
    layerHeightInput.addEventListener('input', syncKernelControls);
    lineWidthInput.addEventListener('input', syncKernelControls);
    planningLineWidthInput.addEventListener('input', updatePreviewLineWidthValue);
    printRaftInput.addEventListener('change', () => {{
      const disabled = !printRaftInput.checked || slicingKernelInput.value !== 'legacy';
      raftBottomOffsetInput.disabled = disabled;
      raftSecondOffsetInput.disabled = disabled;
    }});
    prusaRaftEnabledInput.addEventListener('change', syncKernelControls);
    prusaRaftAutoContactInput.addEventListener('change', syncKernelControls);
    prusaBrimEnabledInput.addEventListener('change', syncKernelControls);
    prusaStlBrimEnabledInput.addEventListener('change', syncKernelControls);
    prusaSupportEnabledInput.addEventListener('change', syncKernelControls);
    if (prusaSupportCurvedModeInput) {{
      prusaSupportCurvedModeInput.addEventListener('change', syncKernelControls);
    }}
    prusaMatchFirstLayerFillInput.addEventListener('change', syncKernelControls);
    corePrimelineEnabledInput.addEventListener('change', syncKernelControls);
    coreCenterPartOnBuildPlateInput.addEventListener('change', () => {{
      syncBuildPlateCenteringControls();
      if (previewData) drawPreview();
    }});
    for (const plateInput of [coreBuildPlateXInput, coreBuildPlateYInput]) {{
      plateInput.addEventListener('input', () => {{
        syncBuildPlateCenteringControls();
        if (previewData) drawPreview();
      }});
      plateInput.addEventListener('change', () => {{
        syncBuildPlateCenteringControls();
        if (previewData) drawPreview();
      }});
    }}
    applyInitialSavedSettings();
    installAdvancedPopups();
    syncKernelControls();
    installMagnitudeNumberStepping();
    installSettingsPersistence();
    fiberNotice.textContent = '';

    function updateExportProgress(job) {{
      const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
      exportProgressEl.classList.add('visible');
      exportProgressBarEl.value = progress;
      exportProgressValueEl.textContent = progress + '%';
      exportProgressStateEl.textContent = job.state === 'complete'
        ? '完成'
        : job.state === 'error'
          ? '失败'
          : progress > 0
            ? '处理中'
            : '准备中';
      exportProgressMessageEl.textContent = String(job.message || '等待处理任务');
      const elapsed = Number(job.elapsed_s);
      exportElapsedEl.textContent = '已用时 ' + (Number.isFinite(elapsed) ? elapsed.toFixed(1) : '0.0') + ' 秒';
    }}

    async function pollCoreWarmup() {{
      try {{
        const response = await fetch('/core-warmup-status', {{ cache: 'no-store' }});
        const status = await response.json();
        if (!response.ok || !status.ok) throw new Error(status.error || '无法读取预热状态');
        const progress = Math.max(0, Math.min(100, Number(status.progress) || 0));
        const state = String(status.state || 'starting');
        coreWarmupEl.dataset.state = state;
        coreWarmupBarEl.value = progress;
        const isReady = state === 'ready';
        coreWarmupStateEl.textContent = isReady ? 'Core 已就绪' : 'Core 未就绪';
        const detail = String(status.message || `${{progress.toFixed(0)}}%`);
        coreWarmupValueEl.textContent = detail;
        coreWarmupEl.title = isReady ? `Core 已就绪（${{detail}}）` : `Core 未就绪：${{detail}}`;
        if (state === 'starting' || state === 'warming') {{
          window.setTimeout(pollCoreWarmup, 250);
        }}
      }} catch (error) {{
        coreWarmupEl.dataset.state = 'error';
        coreWarmupStateEl.textContent = 'Core 未就绪';
        coreWarmupValueEl.textContent = error.message;
        coreWarmupEl.title = 'Core 未就绪：' + error.message;
      }}
    }}

    pollCoreWarmup();

    async function waitForSliceJob(jobId) {{
      while (true) {{
        const response = await fetch('/slice-status?job_id=' + encodeURIComponent(jobId), {{
          cache: 'no-store'
        }});
        const job = await response.json();
        if (!response.ok || !job.ok) throw new Error(job.error || '无法读取导出进度');
        updateExportProgress(job);
        if (job.state === 'complete') return job.result;
        if (job.state === 'error') throw new Error(job.error || '导出失败');
        await new Promise(resolve => setTimeout(resolve, 250));
      }}
    }}

    form.addEventListener('submit', async (event) => {{
      event.preventDefault();
      const file = stlFileInput.files[0];
      const fiberFile = fiberJsonInput.files[0];
      const surfaceFile = surfaceJsonInput.files[0];
      if (!file) return;

      button.disabled = true;
      button.textContent = '处理中…';
      statusEl.textContent = '处理中';
      statusEl.className = 'status';
      resetDownloadButton();
      updateExportProgress({{ progress: 0, message: '正在提交任务', elapsed_s: 0 }});

      const formData = new FormData();
      formData.append('stl_file', file, file.name);
      if (fiberFile) formData.append('fiber_json', fiberFile, fiberFile.name);
      if (surfaceFile) {{
        formData.append('surface_json', surfaceFile, surfaceFile.name);
        const startLayerRaw = surfaceStartLayerInput.value.trim();
        if (startLayerRaw !== '') formData.append('surface_start_layer', startLayerRaw);
      }}
      formData.append('filename', file.name);
      formData.append('layer_height', document.getElementById('layerHeight').value);
      formData.append('first_layer_height', document.getElementById('firstLayerHeight').value);
      formData.append('line_width', document.getElementById('lineWidth').value);
      formData.append('build_axis', document.getElementById('buildAxis').value);
       formData.append('prusa_start_x_mm', document.getElementById('corePartPositionX').value);
       formData.append('prusa_start_y_mm', document.getElementById('corePartPositionY').value);
       const coreFieldIds = [
         'coreResinLayerHeight', 'coreResinExtrusionScale', 'coreResinFeed',
         'coreResinFirstLayerFeed', 'coreResinTemp', 'coreResinPrimeLength',
         'coreResinPrimeSpeed', 'coreResinRetractLength', 'coreResinRetractSpeed',
         'coreResinLayerStartPrime', 'coreResinLayerEndRetract', 'coreResinCoastDistance',
         'coreResinLayerLastCoastDistance',
         'coreResinPvaExtrusionScale', 'coreResinPvaFeed', 'coreResinPvaCornerMinSpeedRatio',
         'coreResinEOverride', 'coreFiberLayerHeight', 'coreFiberExtrusionScale',
         'coreFiberFeed', 'coreFiberFirstLayerFeed', 'coreFiberTemp',
         'coreFiberStartAccel',
         'coreFiberCornerEffectiveHalfWidth', 'coreFiberCornerStraightRadius',
         'coreFiberCornerFullRadius', 'coreFiberCornerMaxExtrusionScale',
         'coreFiberCornerCurvatureWindow', 'coreFiberCornerMinSpeedRatio',
         'coreFiberLeadInDistance', 'coreFiberLeadInFeed', 'coreTravelFeed',
         'coreFirstLayerTravelFeed', 'corePrimeSettle', 'coreDefaultA',
         'coreDefaultB', 'coreDefaultC', 'coreBuildPlateX', 'coreBuildPlateY',
         'corePartPositionX', 'corePartPositionY',
         'corePrimelinePositionX', 'corePrimelinePositionY',
         'coreDt', 'coreMaxTcpOrientationSpeed', 'coreCornerAngle',
         'coreCornerRetreatRatio', 'coreSplineMaxError', 'coreSplineMaxAngle',
         'coreSourceMergeDistance', 'coreCornerRetreatMax', 'coreCornerBlendSegments',
         'coreDensity', 'coreDegree', 'coreMaxFitPoints',
         'coreToolSafeLift', 'coreCutLift', 'coreCutRetractRatio', 'coreCutRetractDelay', 'coreCutTravelDelay',
         'coreInitialTool'
       ];
       for (const id of coreFieldIds) {{
         const input = document.getElementById(id);
         const name = coreFieldParamName(id);
         formData.append(name, input.value);
       }}
       formData.append('core_primeline_enabled', corePrimelineEnabledInput.checked ? 'true' : 'false');
      formData.append('core_center_part_on_build_plate', coreCenterPartOnBuildPlateInput.checked ? 'true' : 'false');
       for (const [id, name] of [
         ['coreEnableExtrudeWait', 'core_enable_extrude_wait'],
         ['coreTravelExtrudeOverlap', 'core_enable_travel_extrude_overlap'],
         ['coreCutAbsoluteE', 'core_external_npz_cut_absolute_e'],
         ['coreFiberCornerOuterArcCompensation', 'core_fiber_corner_outer_arc_compensation'],
         ['coreFiberCornerCapExtrusionRate', 'core_fiber_corner_cap_extrusion_rate'],
         ['coreFiberCornerSlowdown', 'core_fiber_corner_slowdown'],
         ['coreFiberLeadInEnabled', 'core_fiber_lead_in_enabled'],
         ['coreResinPvaCornerSlowdown', 'core_resin_pva_corner_slowdown']
       ]) {{
         formData.append(name, document.getElementById(id).checked ? 'true' : 'false');
       }}
      formData.append('slicing_kernel', slicingKernelInput.value);
      if (slicingKernelInput.value === 'prusa') {{
        formData.append('prusa_perimeter_count', document.getElementById('prusaPerimeterCount').value);
        formData.append('prusa_print_perimeters', document.getElementById('prusaPrintPerimeters').checked ? 'true' : 'false');
        formData.append('prusa_fiber_on_first_resin_layer', document.getElementById('prusaFiberOnFirstResinLayer').checked ? 'true' : 'false');
        formData.append('prusa_match_first_layer_fill', String(
          prusaMatchFirstLayerFillInput.checked && !prusaMatchFirstLayerFillInput.disabled
        ));
        formData.append('prusa_infill_zigzag_one_stroke', document.getElementById('prusaInfillZigzagOneStroke').checked ? 'true' : 'false');
        formData.append('prusa_min_travel', document.getElementById('prusaMinTravel').checked ? 'true' : 'false');
        formData.append('prusa_infill_pattern', document.getElementById('prusaInfillPattern').value);
        formData.append('prusa_infill_density', document.getElementById('prusaInfillDensity').value);
        formData.append('prusa_contour_infill_overlap', document.getElementById('prusaContourInfillOverlap').value);
        formData.append('prusa_min_infill_length', document.getElementById('prusaMinInfillLength').value);
        formData.append('prusa_raft_enabled', prusaRaftEnabledInput.checked ? 'true' : 'false');
        formData.append('prusa_raft_layers', document.getElementById('prusaRaftLayers').value);
        formData.append('prusa_raft_expansion', document.getElementById('prusaRaftExpansion').value);
        formData.append('prusa_raft_first_layer_density', document.getElementById('prusaRaftFirstLayerDensity').value);
        formData.append('prusa_raft_first_layer_expansion', document.getElementById('prusaRaftFirstLayerExpansion').value);
        formData.append('prusa_raft_contact_distance', document.getElementById('prusaRaftContactDistance').value);
        formData.append('prusa_raft_auto_contact', prusaRaftAutoContactInput.checked ? 'true' : 'false');
        formData.append('prusa_raft_contact_layer_height', document.getElementById('prusaRaftContactLayerHeight').value);
        formData.append('prusa_raft_contact_density', document.getElementById('prusaRaftContactDensity').value);
        formData.append('prusa_raft_contact_extrusion_width', document.getElementById('prusaRaftContactExtrusionWidth').value);
        formData.append('prusa_stl_brim_enabled', prusaStlBrimEnabledInput.checked ? 'true' : 'false');
        formData.append('prusa_stl_brim_width', document.getElementById('prusaStlBrimWidth').value);
        formData.append('prusa_stl_brim_type', document.getElementById('prusaStlBrimType').value);
        formData.append('prusa_stl_brim_separation', document.getElementById('prusaStlBrimSeparation').value);
        formData.append('prusa_stl_brim_one_stroke', document.getElementById('prusaStlBrimOneStroke').checked ? 'true' : 'false');
        formData.append('prusa_support_enabled', prusaSupportEnabledInput.checked ? 'true' : 'false');
        formData.append('prusa_support_stage_before_part', document.getElementById('prusaSupportStageBeforePart').checked ? 'true' : 'false');
        formData.append('prusa_support_style', document.getElementById('prusaSupportStyle').value);
        formData.append('prusa_support_buildplate_only', document.getElementById('prusaSupportBuildplateOnly').checked ? 'true' : 'false');
        formData.append('prusa_support_threshold', document.getElementById('prusaSupportThreshold').value);
        formData.append('prusa_support_contact_distance', document.getElementById('prusaSupportContactDistance').value);
        formData.append('prusa_support_synchronize_layers', document.getElementById('prusaSupportSynchronizeLayers').checked ? 'true' : 'false');
        formData.append('prusa_support_pattern', document.getElementById('prusaSupportPattern').value);
        formData.append('prusa_support_spacing', document.getElementById('prusaSupportSpacing').value);
        formData.append('prusa_support_with_sheath', document.getElementById('prusaSupportWithSheath').checked ? 'true' : 'false');
        formData.append('prusa_support_interface_layers', document.getElementById('prusaSupportInterfaceLayers').value);
        formData.append('prusa_support_interface_pattern', document.getElementById('prusaSupportInterfacePattern').value);
        formData.append('prusa_support_interface_spacing', document.getElementById('prusaSupportInterfaceSpacing').value);
        formData.append('prusa_support_xy_spacing', document.getElementById('prusaSupportXySpacing').value);
        formData.append('prusa_support_closing_radius', document.getElementById('prusaSupportClosingRadius').value);
        formData.append('prusa_support_extrusion_width', document.getElementById('prusaSupportExtrusionWidth').value);
        formData.append('prusa_support_pause_safe_lift', document.getElementById('prusaSupportPauseSafeLift').value);
        formData.append('prusa_support_pause_park_offset_x', document.getElementById('prusaSupportPauseParkOffsetX').value);
        formData.append('prusa_support_pause_park_offset_y', document.getElementById('prusaSupportPauseParkOffsetY').value);
        formData.append('prusa_support_curved_mode', prusaSupportCurvedModeInput ? prusaSupportCurvedModeInput.value : 'planar_2_5d');
        formData.append('prusa_support_curved_grid_step', document.getElementById('prusaSupportCurvedGridStep').value);
        formData.append('prusa_support_curved_smooth_sigma', document.getElementById('prusaSupportCurvedSmoothSigma').value);
        formData.append('prusa_support_curved_max_slope_deg', document.getElementById('prusaSupportCurvedMaxSlopeDeg').value);
        formData.append('prusa_support_curved_max_thickness_ratio', document.getElementById('prusaSupportCurvedMaxThicknessRatio').value);
        formData.append('prusa_support_curved_xy_expansion', document.getElementById('prusaSupportCurvedXyExpansion').value);
        formData.append('prusa_support_curved_flat_base_layers', document.getElementById('prusaSupportCurvedFlatBaseLayers').value);
        formData.append('prusa_perimeter_generator', document.getElementById('prusaPerimeterGenerator').value);
        formData.append('prusa_gap_fill_enabled', document.getElementById('prusaGapFillEnabled').checked ? 'true' : 'false');
        formData.append('prusa_infill_anchor', document.getElementById('prusaInfillAnchor').value);
        formData.append('prusa_infill_anchor_max', document.getElementById('prusaInfillAnchorMax').value);
        formData.append('prusa_external_perimeter_width', document.getElementById('prusaExternalPerimeterWidth').value);
        formData.append('prusa_perimeter_width', document.getElementById('prusaPerimeterWidth').value);
        formData.append('prusa_infill_width', document.getElementById('prusaInfillWidth').value);
        formData.append('prusa_xy_size_compensation', document.getElementById('prusaXySizeCompensation').value);
        formData.append('prusa_elephant_foot_compensation', document.getElementById('prusaElephantFootCompensation').value);
        formData.append('prusa_avoid_crossing_max_detour', document.getElementById('prusaAvoidCrossingMaxDetour').value);
        formData.append('prusa_seam_position', document.getElementById('prusaSeamPosition').value);
      }} else if (slicingKernelInput.value === 'legacy') {{
        formData.append('planning_line_width', document.getElementById('planningLineWidth').value);
        formData.append('perimeter_count', document.getElementById('perimeterCount').value);
        formData.append('print_perimeters', document.getElementById('printPerimeters').checked ? 'true' : 'false');
        formData.append('infill_pattern', document.getElementById('infillPattern').value);
        formData.append('infill_density', document.getElementById('infillDensity').value);
        formData.append('infill_overlap', document.getElementById('infillOverlap').value);
        formData.append('contour_infill_overlap', document.getElementById('contourInfillOverlap').value);
        formData.append('triangle_path_optimization', trianglePathOptimizationInput.checked ? 'true' : 'false');
        formData.append('zigzag_path_optimization', zigzagPathOptimizationInput.checked ? 'true' : 'false');
        formData.append('print_raft', printRaftInput.checked ? 'true' : 'false');
        formData.append('raft_offsets', raftBottomOffsetInput.value + ',' + raftSecondOffsetInput.value);
        formData.append('curve_mode', document.getElementById('curveMode').value);
        formData.append('curve_amplitude', document.getElementById('curveAmplitude').value);
        formData.append('curve_period', document.getElementById('curvePeriod').value);
      }} else {{
        formData.append('pyslm_infill_pattern', document.getElementById('pyslmInfillPattern').value);
        formData.append('pyslm_infill_density', document.getElementById('pyslmInfillDensity').value);
        formData.append('pyslm_perimeter_count', document.getElementById('pyslmPerimeterCount').value);
        formData.append('pyslm_print_perimeters', document.getElementById('pyslmPrintPerimeters').checked ? 'true' : 'false');
        formData.append('pyslm_infill_overlap', document.getElementById('pyslmInfillOverlap').value);
        formData.append('pyslm_contour_infill_overlap', document.getElementById('pyslmContourInfillOverlap').value);
        formData.append('pyslm_hatcher', document.getElementById('pyslmHatcher').value);
        formData.append('pyslm_hatch_sort', document.getElementById('pyslmHatchSort').value);
        formData.append('pyslm_hatch_angle', document.getElementById('pyslmHatchAngle').value);
        formData.append('pyslm_layer_angle_increment', document.getElementById('pyslmLayerAngleIncrement').value);
        formData.append('pyslm_hatch_distance', document.getElementById('pyslmHatchDistance').value);
        formData.append('pyslm_contour_offset', document.getElementById('pyslmContourOffset').value);
        formData.append('pyslm_spot_compensation', document.getElementById('pyslmSpotCompensation').value);
        formData.append('pyslm_volume_offset_hatch', document.getElementById('pyslmVolumeOffset').value);
        formData.append('pyslm_num_outer_contours', document.getElementById('pyslmOuterContours').value);
        formData.append('pyslm_num_inner_contours', document.getElementById('pyslmInnerContours').value);
        formData.append('pyslm_stripe_width', document.getElementById('pyslmStripeWidth').value);
        formData.append('pyslm_stripe_overlap', document.getElementById('pyslmStripeOverlap').value);
        formData.append('pyslm_stripe_offset', document.getElementById('pyslmStripeOffset').value);
        formData.append('pyslm_island_width', document.getElementById('pyslmIslandWidth').value);
        formData.append('pyslm_island_overlap', document.getElementById('pyslmIslandOverlap').value);
        formData.append('pyslm_island_offset', document.getElementById('pyslmIslandOffset').value);
        formData.append('pyslm_fix_polygons', document.getElementById('pyslmFixPolygons').checked ? 'true' : 'false');
        formData.append('pyslm_scan_contour_first', document.getElementById('pyslmScanContourFirst').checked ? 'true' : 'false');
        formData.append('pyslm_simplification_factor', document.getElementById('pyslmSimplificationFactor').value);
        formData.append('pyslm_simplification_mode', document.getElementById('pyslmSimplificationMode').value);
        formData.append('pyslm_simplification_preserve_topology', document.getElementById('pyslmSimplificationPreserveTopology').checked ? 'true' : 'false');
      }}

      try {{
        const response = await fetch('/slice', {{
          method: 'POST',
          body: formData
        }});
        const queued = await response.json();
        if (!response.ok || !queued.ok) throw new Error(queued.error || 'export job submission failed');
        const result = await waitForSliceJob(queued.job_id);

        layersEl.textContent = result.layers;
        outputNameEl.textContent = result.filename;
        const patternExecution = result.infill_pattern_execution;
        if (patternExecution?.applied) {{
          const angles = (patternExecution.angle_schedule_degrees || []).join('° / ');
          executedInfillPatternEl.textContent = '安全分层单向之字形'
            + (angles ? '（' + angles + '°）' : '');
        }} else {{
          executedInfillPatternEl.textContent = String(result.effective_infill_pattern || '-');
        }}
        previewData = result.preview;
        updateMaterialUsageKPI(previewData);
        updatePreviewLineWidthValue();
        configureViewer();
        drawPreview();
        setDownloadReady(result.download_url, result.filename);
        const previewLabel = result.preview?.preview_source === 'final_core_npz'
          ? '完成（预览：最终导出 NPZ）。'
          : '完成。';
        const mappingInfo = result.surface_mapping;
        if (mappingInfo) {{
          selectedSurfaceNpzUploadFile = null;
          if (surfaceNpzCollisionButton) surfaceNpzCollisionButton.disabled = !result.collision_check_available;
          if (surfaceNpzExportCoreButton) surfaceNpzExportCoreButton.disabled = false;
          const zBounds = Array.isArray(mappingInfo.mapped_z_bounds_mm) ? mappingInfo.mapped_z_bounds_mm : null;
          const zText = zBounds && zBounds.length === 2
            ? `Z 范围 ${{Number(zBounds[0]).toFixed(2)}}–${{Number(zBounds[1]).toFixed(2)}} mm`
            : '';
          const peaks = Array.isArray(mappingInfo.peak_layers) && mappingInfo.peak_layers.length
            ? `峰值层 ${{mappingInfo.peak_layers.join('、')}}`
            : '';
          const details = [peaks, zText].filter(Boolean).join('，');
          surfaceNpzCollisionResult.className = 'surfaceCollisionResult ok';
          surfaceNpzCollisionResult.textContent = `已完成共形曲面映射（${{details || 'surface_mapping_v1'}}）；已保存 ${{result.mapped_surface_npz_filename || 'curved.npz'}}，可直接点击「碰撞检查」。`;
        }}
        const solubleInfo = result.soluble_support || result.preview?.soluble_support || null;
        if (prusaSupportSummaryEl) {{
          if (solubleInfo && solubleInfo.enabled) {{
            const cStatus = String(solubleInfo.collision_status || 'ok');
            prusaSupportSummaryEl.hidden = false;
            prusaSupportSummaryEl.className = 'solubleSupportSummary ' + (
              cStatus === 'collision' ? 'collision' : (cStatus === 'caution' ? 'caution' : 'ok')
            );
            const pvaLayers = Number(solubleInfo.pva_layer_count || 0);
            const partLayers = Number(solubleInfo.part_layer_count || 0);
            const pvaMaxZ = Number(solubleInfo.pva_max_z_mm || 0);
            const zhopCount = Number(solubleInfo.zhop_travel_count || 0);
            let header = '未生成水溶支撑';
            if (solubleInfo.has_support) {{
              if (solubleInfo.mode === 'freeform_conformal') {{
                const hf = solubleInfo.heightfield || {{}};
                const dh = Number(hf.max_height_mm || 0);
                const maxSlope = Number(hf.max_slope_deg || 0);
                const ratioRange = Array.isArray(solubleInfo.extrusion_thickness_ratio_range)
                  ? solubleInfo.extrusion_thickness_ratio_range
                  : null;
                const ratioText = ratioRange && ratioRange[0] !== null && ratioRange[1] !== null
                  ? `，变厚挤出比 ${{Number(ratioRange[0]).toFixed(2)}}–${{Number(ratioRange[1]).toFixed(2)}}×`
                  : '';
                const volVal = Number(solubleInfo.pva_volume_mm3 || 0);
                const volText = volVal > 0 ? `，PVA 体积 ${{(volVal / 1000).toFixed(2)}} cm³` : '';
                const strokes = Number(solubleInfo.pva_stroke_count || 0);
                const intraTravels = Number(solubleInfo.pva_intralayer_travel_count || 0);
                const strokeText = strokes > 0 ? `，无重叠一笔画 ${{strokes}} 段 / 层内空走 ${{intraTravels}} 次` : '';
                const ohMsg = solubleInfo.overhang_audit?.message ? ` ${{solubleInfo.overhang_audit.message}}` : '';
                const ovMsg = solubleInfo.overlap_audit?.message ? ` ${{solubleInfo.overlap_audit.message}}` : '';
                header = `自由曲面 PVA 支撑：${{pvaLayers}} 层（底面高差 ${{dh.toFixed(2)}} mm，最大坡角 ${{maxSlope.toFixed(1)}}°，最高 Z ${{pvaMaxZ.toFixed(2)}} mm${{ratioText}}${{volText}}${{strokeText}}）→ 回平暂停换料 → 共形主体 PLA：${{partLayers}} 层${{ohMsg}}${{ovMsg}}`;
              }} else {{
                header = `水溶 PVA：${{pvaLayers}} 层（最高 Z ${{pvaMaxZ.toFixed(2)}} mm）→ 暂停换料 → 主体 PLA：${{partLayers}} 层（跨支撑 3D Z-Hop ${{zhopCount}} 次）`;
              }}
            }}
            prusaSupportSummaryEl.textContent = `${{header}}。${{solubleInfo.collision_message || ''}}`;
          }} else {{
            prusaSupportSummaryEl.hidden = true;
            prusaSupportSummaryEl.textContent = '';
          }}
        }}
        statusEl.textContent = result.recommendation?.message
          ? previewLabel + result.recommendation.message
          : previewLabel;
        statusEl.className = 'status ok';
        const coreSeconds = Number(result.core_export_seconds);
        if (Number.isFinite(coreSeconds)) {{
          exportElapsedEl.textContent = 'core 最终 NPZ 处理耗时 ' + coreSeconds.toFixed(1) + ' 秒';
        }}
      }} catch (error) {{
        statusEl.textContent = error.message;
        statusEl.className = 'status error';
      }} finally {{
        button.disabled = false;
        button.textContent = '生成并导出 Core NPZ';
      }}
    }});

    function configureViewer() {{
      const layers = previewData?.layers || [];
      stopPathPlayback();
      layerSlider.disabled = layers.length === 0;
      layerSlider.max = Math.max(0, layers.length - 1);
      // A conformal fiber course is inserted after a resin layer, so the
      // first displayed layer is normally a resin-only base layer.  Starting
      // every preview at index 0 made a valid F trajectory look absent.  When
      // the final Core payload contains fiber, open the first such layer;
      // resin-only jobs retain the established first-layer default.
      const firstFiberLayerPosition = layers.findIndex((layer) =>
        (Array.isArray(layer?.fiber_paths) && layer.fiber_paths.length > 0)
        || (Array.isArray(layer?.motion_paths) && layer.motion_paths.some(
          (entry) => entry?.kind !== 'travel' && entry?.role === 'fiber'
        ))
      );
      const hasPrimeline = Boolean(previewData?.primeline_origin || previewData?.core_overlay?.primeline_origin);
      layerSlider.value = hasPrimeline
        ? 0
        : firstFiberLayerPosition >= 0 ? firstFiberLayerPosition : 0;
      resetPreviewView();
      const isSurface = isSurfacePreview();
      showDirectionLabel.textContent = isSurface ? '显示路径方向/打印头' : '显示打印方向';
      previewCanvas.title = isSurface
        ? '滚轮缩放；左键旋转；右键或中键平移；双击复位'
        : '滚轮缩放；鼠标左键、右键或中键拖动视图；双击复位';
      updatePrintSizeLabel();
      updatePathPlaybackRateLabel();
      updatePathSlider(true);
    }}

    function resetPreviewView() {{
      viewerState.zoom = 1.0;
      viewerState.centerX = null;
      viewerState.centerY = null;
      viewerState.centerZ = null;
      viewerState.surfaceYaw = -0.72;
      viewerState.surfacePitch = -0.58;
      viewerState.surfacePanX = 0;
      viewerState.surfacePanY = 0;
    }}

    function currentLayer() {{
      const layers = previewData?.layers || [];
      return layers[Number(layerSlider.value)] || null;
    }}

    function isSurfacePreview() {{
      return previewData?.geometry_mode === 'surface_3d';
    }}

    function roleIsSelected(role) {{
      if (role === 'outer_contour') return showOuterContourInput.checked;
      if (role === 'inner_contour') return showInnerContourInput.checked;
      if (role === 'soluble_support' || role === 'soluble_support_interface') return showSolubleSupportInput.checked;
      if (role === 'raft') return showRaftPathsInput.checked;
      if (role === 'fiber') return showFiberPathsInput.checked;
      if (role === 'fiber_lead_in') return showFiberLeadInPathsInput.checked;
      if (role === 'travel') return showTravelPathsInput.checked;
      if (role === 'core_travel' || role === 'layer_lift') return showCoreTravelPathsInput.checked;
      return showResinInfillInput.checked;
    }}

    function selectedPrintEntries(layer) {{
      if (!layer) return [];
      const entries = [];
      const motionEntries = Array.isArray(layer.motion_paths)
        ? layer.motion_paths
        : [
          ...(layer.resin_paths || (layer.paths || []).map((points) => ({{ role: 'infill', points }})))
            .map((entry) => ({{ ...entry, kind: 'deposit' }})),
          ...(layer.travel_paths || []).map((points) => ({{ kind: 'travel', points }}))
        ];
      const orderedMotionEntries = [...motionEntries].sort((left, right) =>
        Number(left?.order ?? 0) - Number(right?.order ?? 0)
      );
      for (const rawEntry of orderedMotionEntries) {{
        const kind = rawEntry.kind === 'travel' ? 'travel' : 'deposit';
        const role = kind === 'travel'
          ? (rawEntry.role === 'fiber_lead_in' ? 'fiber_lead_in' : 'travel')
          : (rawEntry.role || 'infill');
        const points = rawEntry.points || rawEntry;
        if (points && points.length >= 1) {{
          // Keep the Core path identity on the normalized display entry.
          // Fiber CUT markers are associated with their deposited course by
          // path_id; dropping it here made every marker fail the visibility
          // filter even though the final NPZ and preview payload contained
          // the correct CUT coordinates.
          entries.push({{
            kind,
            role,
            points,
            extrusion: rawEntry.extrusion || null,
            path_id: rawEntry.path_id,
          }});
        }}
      }}
      const hasOrderedFiber = orderedMotionEntries.some((entry) =>
        entry?.kind !== 'travel' && entry?.role === 'fiber'
      );
      if (!hasOrderedFiber) {{
        for (const points of layer.fiber_paths || []) {{
          if (points && points.length >= 1) entries.push({{ kind: 'deposit', role: 'fiber', points }});
        }}
      }}
      const additions = (previewData?.core_overlay?.sequence || [])
        .filter((entry) => Number(entry.layer) === Number(layer.index))
        // A layer lift is a Z-only move.  In this top-view preview its two
        // endpoints have the same XY and therefore collapse to a misleading
        // one-point "path".  Keep it in the Core NPZ/overlay metadata, but do
        // not put it into the selectable 2D path sequence.
        .filter((entry) => entry.role !== 'layer_lift')
        .sort((left, right) => Number(left.order) - Number(right.order));
      if (!additions.length) {{
        return entries.filter((entry) => roleIsSelected(entry.role));
      }}
      const orderedEntries = [];
      let baseIndex = 0;
      for (const addition of additions) {{
        const anchor = Math.max(
          0,
          Math.min(entries.length, Number.isFinite(Number(addition.anchor))
            ? Number(addition.anchor)
            : entries.length)
        );
        while (baseIndex < anchor && baseIndex < entries.length) {{
          orderedEntries.push(entries[baseIndex++]);
        }}
        const points = addition.points;
        if (points && points.length >= 1) {{
          orderedEntries.push({{
            kind: addition.kind === 'travel' ? 'travel' : 'deposit',
            role: addition.role || 'travel',
            points,
            extrusion: null,
          }});
        }}
      }}
      while (baseIndex < entries.length) orderedEntries.push(entries[baseIndex++]);
      return orderedEntries.filter((entry) => roleIsSelected(entry.role));
    }}

    function historicalOverlayEntries() {{
      const layers = previewData?.layers || [];
      const currentLayerPosition = Number(layerSlider.value);
      const visibilityKey = [
        showOuterContourInput,
        showInnerContourInput,
        showResinInfillInput,
        showSolubleSupportInput,
        showRaftPathsInput,
        showFiberPathsInput,
        showFiberLeadInPathsInput,
        showTravelPathsInput,
        showCoreTravelPathsInput,
      ].map((input) => input.checked ? '1' : '0').join('');
      const key = `${{currentLayerPosition}}:${{visibilityKey}}`;
      if (historicalOverlayCache.preview === previewData && historicalOverlayCache.key === key) {{
        return historicalOverlayCache.entries;
      }}
      const entries = [];
      for (let layerPosition = 0; layerPosition < currentLayerPosition; layerPosition++) {{
        entries.push(...selectedPrintEntries(layers[layerPosition]));
      }}
      historicalOverlayCache = {{ preview: previewData, key, entries }};
      return entries;
    }}

    function currentPlaybackEntry() {{
      const entries = selectedPrintEntries(currentLayer());
      const visibleCount = Math.min(Number(pathProgressSlider.value), entries.length);
      for (let index = visibleCount - 1; index >= 0; index--) {{
        const entry = entries[index];
        // A Travel is a real nozzle motion, not merely a display connector.
        // Selecting it must animate the nozzle to its own final XYZ point;
        // skipping it here used to replay the preceding deposition instead.
        if (entry.points?.length >= 2) return entry;
      }}
      return null;
    }}

    function buildPathPlaybackTimeline(path, extrusion) {{
      const cumulative = [0];
      for (let index = 1; index < path.length; index++) {{
        const previous = path[index - 1];
        const point = path[index];
        cumulative.push(cumulative[index - 1] + Math.hypot(
          Number(point[0]) - Number(previous[0]),
          Number(point[1]) - Number(previous[1]),
          Number(point[2]) - Number(previous[2]),
        ));
      }}
      const eProfile = Array.isArray(extrusion) && extrusion.length === path.length
        ? extrusion.map(Number)
        : null;
      return {{ path, eProfile, cumulative, totalMm: cumulative[cumulative.length - 1] }};
    }}

    function stopPathPlayback({{ keepArrow = false }} = {{}}) {{
      if (pathPlayback.frame !== null) cancelAnimationFrame(pathPlayback.frame);
      pathPlayback.frame = null;
      pathPlayback.running = false;
      pathPlayback.previousTimestamp = null;
      if (!keepArrow) {{
        pathPlayback.entry = null;
        pathPlayback.timeline = null;
        pathPlayback.distanceMm = 0;
      }}
      playCurrentPathButton.textContent = '播放当前路径';
      playCurrentPathButton.setAttribute('aria-pressed', 'false');
    }}

    function updatePathPlaybackControl() {{
      const entry = currentPlaybackEntry();
      const selectedEntryChanged = pathPlayback.entry && (
        !entry
        || pathPlayback.entry.points !== entry.points
        || pathPlayback.entry.role !== entry.role
      );
      if (selectedEntryChanged) stopPathPlayback();
      const wasHidden = pathPlaybackControl.hidden;
      pathPlaybackControl.hidden = !entry;
      playCurrentPathButton.disabled = !entry;
      pathPlaybackRateInput.disabled = !entry;
      if (!entry) stopPathPlayback();
      if (wasHidden !== pathPlaybackControl.hidden) syncFullViewportLayout();
    }}

    function updatePathPlaybackRateLabel() {{
      pathPlaybackRateLabel.textContent = Number(pathPlaybackRateInput.value).toFixed(2);
    }}

    function updatePathSlider(resetToEnd = false) {{
      const pathCount = selectedPrintEntries(currentLayer()).length;
      const previousValue = Number(pathProgressSlider.value);
      const previousMax = Number(pathProgressSlider.max);
      const wasAtEnd = previousValue >= previousMax;
      pathProgressSlider.disabled = pathCount === 0;
      pathProgressControl.hidden = pathCount === 0;
      pathProgressSlider.max = pathCount;
      pathProgressSlider.value = resetToEnd || wasAtEnd
        ? pathCount
        : Math.min(previousValue, pathCount);
      updatePathPlaybackControl();
      updateViewerLabels();
    }}

    function formatMaterialHeight(bounds) {{
      if (!Array.isArray(bounds) || bounds.length !== 2 || !bounds.every(Number.isFinite)) return '—';
      const low = (Math.abs(bounds[0]) < 0.0005 ? 0 : bounds[0]).toFixed(3);
      const high = (Math.abs(bounds[1]) < 0.0005 ? 0 : bounds[1]).toFixed(3);
      return low === high ? `${{low}} mm` : `${{low}} – ${{high}} mm`;
    }}

    function updateViewerLabels() {{
      const layer = currentLayer();
      const layerCount = previewData?.layers?.length || 0;
      const pathCount = selectedPrintEntries(layer).length;
      const containsFiber = Boolean(
        (Array.isArray(layer?.fiber_paths) && layer.fiber_paths.length > 0)
        || (Array.isArray(layer?.motion_paths) && layer.motion_paths.some(
          (entry) => entry?.kind !== 'travel' && entry?.role === 'fiber'
        ))
      );
      const containsSoluble = Boolean(
        layer?.stage_role === 'support_pva'
        || (Array.isArray(layer?.motion_paths) && layer.motion_paths.some(
          (entry) => entry?.kind !== 'travel' && (entry?.role === 'soluble_support' || entry?.role === 'soluble_support_interface')
        ))
      );
      const stageBadge = containsSoluble
        ? ' · 水溶支撑 PVA'
        : (layer?.stage_role === 'part_pla' ? ' · 主体树脂 PLA' : '');
      layerLabel.textContent = layer
        ? `${{Number(layerSlider.value) + 1}} / ${{layerCount}}${{stageBadge}}${{containsFiber ? ' · 含纤维' : ''}}`
        : '-';
      layerHeights.hidden = !layer;
      resinLayerHeight.textContent = containsSoluble && layer?.material_z_bounds_mm?.soluble_support
        ? `水溶 PVA ${{formatMaterialHeight(layer?.material_z_bounds_mm?.soluble_support)}}`
        : `树脂 ${{formatMaterialHeight(layer?.material_z_bounds_mm?.resin)}}`;
      fiberLayerHeight.hidden = !containsFiber;
      fiberLayerHeight.textContent = containsFiber
        ? `纤维 ${{formatMaterialHeight(layer?.material_z_bounds_mm?.fiber)}}`
        : '';
      pathProgressLabel.textContent = pathCount
        ? `${{pathProgressSlider.value}} / ${{pathCount}}`
        : '-';
      updatePathPlaybackControl();
    }}

    function updatePrintSizeLabel() {{
      const bounds = previewData?.bounds;
      if (!bounds || [bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y]
        .some((value) => value === null || value === undefined)) {{
        printSizeLabel.textContent = '打印范围 -';
        return;
      }}
      const width = Math.max(0, Number(bounds.max_x) - Number(bounds.min_x));
      const height = Math.max(0, Number(bounds.max_y) - Number(bounds.min_y));
      printSizeLabel.textContent = `打印范围 X ${{formatDimension(width)}} mm × Y ${{formatDimension(height)}} mm`;
    }}

    function formatDimension(value) {{
      const decimals = value >= 100 ? 1 : 2;
      return Number(value.toFixed(decimals)).toString();
    }}

    function buildViewport(rect, bounds) {{
      const plot = {{
        left: 56,
        top: 18,
        right: Math.max(80, rect.width - 18),
        bottom: Math.max(80, rect.height - 38)
      }};
      plot.width = Math.max(1, plot.right - plot.left);
      plot.height = Math.max(1, plot.bottom - plot.top);
      const spanX = Math.max(0.001, Number(bounds.max_x) - Number(bounds.min_x));
      const spanY = Math.max(0.001, Number(bounds.max_y) - Number(bounds.min_y));
      const baseScale = Math.max(
        1e-6,
        Math.min(
          Math.max(1, plot.width - 24) / spanX,
          Math.max(1, plot.height - 24) / spanY
        )
      );
      if (viewerState.centerX === null || viewerState.centerY === null) {{
        viewerState.centerX = (Number(bounds.min_x) + Number(bounds.max_x)) * 0.5;
        viewerState.centerY = (Number(bounds.min_y) + Number(bounds.max_y)) * 0.5;
      }}
      const pixelsPerMm = baseScale * viewerState.zoom;
      const plotCenterX = (plot.left + plot.right) * 0.5;
      const plotCenterY = (plot.top + plot.bottom) * 0.5;
      const project = (point) => [
        plotCenterX + (Number(point[0]) - viewerState.centerX) * pixelsPerMm,
        plotCenterY - (Number(point[1]) - viewerState.centerY) * pixelsPerMm
      ];
      const unproject = (x, y) => [
        viewerState.centerX + (x - plotCenterX) / pixelsPerMm,
        viewerState.centerY - (y - plotCenterY) / pixelsPerMm
      ];
      return {{ plot, baseScale, pixelsPerMm, plotCenterX, plotCenterY, project, unproject }};
    }}

    function buildSurfaceViewport(rect, bounds) {{
      const plot = {{
        left: 40,
        top: 18,
        right: Math.max(80, rect.width - 18),
        bottom: Math.max(80, rect.height - 28)
      }};
      plot.width = Math.max(1, plot.right - plot.left);
      plot.height = Math.max(1, plot.bottom - plot.top);
      const minimum = [Number(bounds.min_x), Number(bounds.min_y), Number(bounds.min_z)];
      const maximum = [Number(bounds.max_x), Number(bounds.max_y), Number(bounds.max_z)];
      if (viewerState.centerX === null || viewerState.centerY === null || viewerState.centerZ === null) {{
        viewerState.centerX = (minimum[0] + maximum[0]) * 0.5;
        viewerState.centerY = (minimum[1] + maximum[1]) * 0.5;
        viewerState.centerZ = (minimum[2] + maximum[2]) * 0.5;
      }}
      const yaw = viewerState.surfaceYaw;
      const pitch = viewerState.surfacePitch;
      const cosYaw = Math.cos(yaw);
      const sinYaw = Math.sin(yaw);
      const cosPitch = Math.cos(pitch);
      const sinPitch = Math.sin(pitch);
      const rotate = (point) => {{
        const x = Number(point[0]) - viewerState.centerX;
        const y = Number(point[1]) - viewerState.centerY;
        const z = Number(point[2]) - viewerState.centerZ;
        const yawX = cosYaw * x - sinYaw * y;
        const yawY = sinYaw * x + cosYaw * y;
        return [
          yawX,
          cosPitch * yawY - sinPitch * z,
          sinPitch * yawY + cosPitch * z,
        ];
      }};
      // Keep the camera distance independent of yaw and pitch.  Fitting the
      // rotated bounding box here made the preview appear to zoom in or out
      // whenever the user turned the model.  The unrotated 3D bounding-sphere
      // diameter safely contains every orientation while leaving zoom solely
      // under explicit user control.
      const partSpan = Math.max(
        0.001,
        Math.hypot(
          maximum[0] - minimum[0],
          maximum[1] - minimum[1],
          maximum[2] - minimum[2]
        )
      );
      const headBoxSize = printHeadAsset.data?.model_bounds?.size_mm || [0, 0, 0];
      const headReach = Math.max(0, ...headBoxSize.map(Number));
      const modelSpan = partSpan + headReach;
      const baseScale = Math.max(
        1e-6,
        Math.min(
          Math.max(1, plot.width - 36) / modelSpan,
          Math.max(1, plot.height - 36) / modelSpan
        )
      );
      const pixelsPerMm = baseScale * viewerState.zoom;
      const plotCenterX = (plot.left + plot.right) * 0.5;
      const plotCenterY = (plot.top + plot.bottom) * 0.5;
      const project = (point) => {{
        const rotated = rotate(point);
        return [
          plotCenterX + rotated[0] * pixelsPerMm + viewerState.surfacePanX,
          plotCenterY - rotated[1] * pixelsPerMm + viewerState.surfacePanY,
          rotated[2],
        ];
      }};
      return {{ plot, baseScale, pixelsPerMm, plotCenterX, plotCenterY, project, minimum, maximum, isSurface: true }};
    }}

    function drawSurfaceMeasurementGrid(ctx, viewport) {{
      const {{ plot, minimum, maximum, project, pixelsPerMm }} = viewport;
      const z = minimum[2];
      const majorStep = niceGridStep(pixelsPerMm);
      const minorStep = majorStep / 5;
      const corners = [
        [minimum[0], minimum[1], z],
        [maximum[0], minimum[1], z],
        [maximum[0], maximum[1], z],
        [minimum[0], maximum[1], z],
      ].map(project);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(corners[0][0], corners[0][1]);
      for (let index = 1; index < corners.length; index++) ctx.lineTo(corners[index][0], corners[index][1]);
      ctx.closePath();
      ctx.clip();
      const drawLines = (step, color, width) => {{
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        forEachGridValue(minimum[0], maximum[0], step, (value) => {{
          const start = project([value, minimum[1], z]);
          const end = project([value, maximum[1], z]);
          ctx.beginPath();
          ctx.moveTo(start[0], start[1]);
          ctx.lineTo(end[0], end[1]);
          ctx.stroke();
        }});
        forEachGridValue(minimum[1], maximum[1], step, (value) => {{
          const start = project([minimum[0], value, z]);
          const end = project([maximum[0], value, z]);
          ctx.beginPath();
          ctx.moveTo(start[0], start[1]);
          ctx.lineTo(end[0], end[1]);
          ctx.stroke();
        }});
      }};
      drawLines(minorStep, 'rgba(174, 184, 192, 0.22)', 0.7);
      drawLines(majorStep, 'rgba(117, 139, 156, 0.50)', 1.0);
      ctx.restore();

      // Project ruler labels on the two near print-plane edges.  Values are
      // world millimetres, so zooming or rotating never changes the scale.
      ctx.save();
      ctx.fillStyle = '#5c6972';
      ctx.font = '11px Segoe UI, Arial, sans-serif';
      ctx.textBaseline = 'top';
      ctx.textAlign = 'center';
      forEachGridValue(minimum[0], maximum[0], majorStep, (value) => {{
        const point = project([value, minimum[1], z]);
        if (point[0] > plot.left + 12 && point[0] < plot.right - 12) {{
          ctx.fillText(formatRulerValue(value, majorStep), point[0], point[1] + 5);
        }}
      }});
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      forEachGridValue(minimum[1], maximum[1], majorStep, (value) => {{
        const point = project([minimum[0], value, z]);
        if (point[1] > plot.top + 9 && point[1] < plot.bottom - 9) {{
          ctx.fillText(formatRulerValue(value, majorStep), point[0] - 6, point[1]);
        }}
      }});
      ctx.restore();
    }}

    function drawSurfacePrintCenter(ctx, viewport) {{
      const {{ minimum, maximum, project }} = viewport;
      const center = [
        (minimum[0] + maximum[0]) * 0.5,
        (minimum[1] + maximum[1]) * 0.5,
        minimum[2],
      ];
      const point = project(center);
      ctx.save();
      ctx.strokeStyle = '#b91c1c';
      ctx.fillStyle = '#b91c1c';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(point[0] - 7, point[1]);
      ctx.lineTo(point[0] + 7, point[1]);
      ctx.moveTo(point[0], point[1] - 7);
      ctx.lineTo(point[0], point[1] + 7);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(point[0], point[1], 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '600 11px Segoe UI, Arial, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText(
        `打印中心 (${{formatDimension(center[0])}}, ${{formatDimension(center[1])}})`,
        point[0] + 9,
        point[1] - 7,
      );
      ctx.restore();
    }}

    function drawSurfaceReference(ctx, viewport) {{
      const {{ plot, minimum, maximum, project }} = viewport;
      const z = minimum[2];
      const corners = [
        [minimum[0], minimum[1], z],
        [maximum[0], minimum[1], z],
        [maximum[0], maximum[1], z],
        [minimum[0], maximum[1], z],
      ].map(project);
      ctx.fillStyle = 'rgba(232, 239, 244, 0.64)';
      ctx.beginPath();
      ctx.moveTo(corners[0][0], corners[0][1]);
      for (let index = 1; index < corners.length; index++) ctx.lineTo(corners[index][0], corners[index][1]);
      ctx.closePath();
      ctx.fill();
      drawSurfaceMeasurementGrid(ctx, viewport);
      ctx.strokeStyle = '#d5dbe0';
      ctx.lineWidth = 1;
      ctx.stroke();
      // The print plane is part of the 3-D reference frame, not merely a
      // translucent rectangle.  Draw an XY measurement grid on its actual
      // Z plane so the spacing and labels remain meaningful while rotating.
      const gridStep = niceGridStep(viewport.pixelsPerMm);
      const minorStep = gridStep / 5;
      const drawGridLine = (start, end, color, width) => {{
        const a = project(start);
        const b = project(end);
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      }};
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(corners[0][0], corners[0][1]);
      for (let index = 1; index < corners.length; index++) ctx.lineTo(corners[index][0], corners[index][1]);
      ctx.closePath();
      ctx.clip();
      forEachGridValue(minimum[0], maximum[0], minorStep, (value) =>
        drawGridLine([value, minimum[1], z], [value, maximum[1], z], '#e5ebef', 0.7)
      );
      forEachGridValue(minimum[1], maximum[1], minorStep, (value) =>
        drawGridLine([minimum[0], value, z], [maximum[0], value, z], '#e5ebef', 0.7)
      );
      forEachGridValue(minimum[0], maximum[0], gridStep, (value) =>
        drawGridLine([value, minimum[1], z], [value, maximum[1], z], '#cbd5dc', 1.0)
      );
      forEachGridValue(minimum[1], maximum[1], gridStep, (value) =>
        drawGridLine([minimum[0], value, z], [maximum[0], value, z], '#cbd5dc', 1.0)
      );
      ctx.restore();
      ctx.fillStyle = '#5c6972';
      ctx.font = '11px Segoe UI, Arial, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'center';
      forEachGridValue(minimum[0], maximum[0], gridStep, (value) => {{
        const point = project([value, minimum[1], z]);
        ctx.fillText(formatRulerValue(value, gridStep), point[0], point[1] + 14);
      }});
      ctx.textAlign = 'right';
      forEachGridValue(minimum[1], maximum[1], gridStep, (value) => {{
        const point = project([minimum[0], value, z]);
        ctx.fillText(formatRulerValue(value, gridStep), point[0] - 7, point[1]);
      }});
      ctx.fillStyle = '#172026';
      ctx.font = '600 11px Segoe UI, Arial, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText('打印平面 XY 网格 · mm', plot.left + 8, plot.bottom - 8);
      const printOrigin = previewData?.origin || [0, 0];
      const axisOrigin = [Number(printOrigin[0]) || 0, Number(printOrigin[1]) || 0, z];
      const axisLength = Math.max(8, Math.min(30, Math.max(
        maximum[0] - minimum[0],
        maximum[1] - minimum[1],
        maximum[2] - minimum[2]
      ) * 0.18));
      const axes = [
        {{ end: [axisOrigin[0] + axisLength, axisOrigin[1], axisOrigin[2]], color: '#b91c1c', label: 'X' }},
        {{ end: [axisOrigin[0], axisOrigin[1] + axisLength, axisOrigin[2]], color: '#0f766e', label: 'Y' }},
        {{ end: [axisOrigin[0], axisOrigin[1], axisOrigin[2] + axisLength], color: '#1d4ed8', label: 'Z' }},
      ];
      const start = project(axisOrigin);
      ctx.font = '600 11px Segoe UI, Arial, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (const axis of axes) {{
        const end = project(axis.end);
        ctx.strokeStyle = axis.color;
        ctx.fillStyle = axis.color;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(start[0], start[1]);
        ctx.lineTo(end[0], end[1]);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(end[0], end[1], 2.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillText(axis.label, end[0] + 9, end[1] - 6);
      }}
      drawSurfacePrintCenter(ctx, viewport);
      ctx.strokeStyle = '#aeb8c0';
      ctx.lineWidth = 1;
      ctx.strokeRect(plot.left + 0.5, plot.top + 0.5, plot.width - 1, plot.height - 1);
      ctx.fillStyle = '#5c6972';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'top';
      ctx.fillText('三维曲面预览 · 左键旋转 · 打印平面网格', plot.right - 7, plot.top + 7);
      ctx.fillStyle = '#b91c1c';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('(0, 0) 打印平面原点', start[0] + 8, start[1] - 8);
    }}

    function surfaceLayerCurvatureText(layer) {{
      // This is the geometric curvature of the deposited 3D centerlines, not
      // a fit or a remapping result.  It intentionally reads the raw preview
      // layer, so visibility and path-progress controls cannot change it.
      if (layer && surfaceCurvatureTextCache.has(layer)) {{
        return surfaceCurvatureTextCache.get(layer);
      }}
      const paths = [
        ...(layer?.resin_paths || []).map((entry) => entry.points),
        ...(layer?.fiber_paths || []),
      ].filter((path) => Array.isArray(path) && path.length >= 3);
      let curvatureCount = 0;
      let curvatureTotal = 0;
      let minimumCurvature = Infinity;
      let maximumCurvature = -Infinity;
      for (const path of paths) {{
        for (let index = 1; index < path.length - 1; index++) {{
          const a = path[index - 1];
          const b = path[index];
          const c = path[index + 1];
          const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
          const bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
          const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
          const abLength = Math.hypot(...ab);
          const bcLength = Math.hypot(...bc);
          const acLength = Math.hypot(...ac);
          if (abLength <= 1e-9 || bcLength <= 1e-9 || acLength <= 1e-9) continue;
          const crossLength = Math.hypot(
            ab[1] * bc[2] - ab[2] * bc[1],
            ab[2] * bc[0] - ab[0] * bc[2],
            ab[0] * bc[1] - ab[1] * bc[0],
          );
          const curvature = 2 * crossLength / (abLength * bcLength * acLength);
          if (Number.isFinite(curvature)) {{
            curvatureCount += 1;
            curvatureTotal += curvature;
            minimumCurvature = Math.min(minimumCurvature, curvature);
            maximumCurvature = Math.max(maximumCurvature, curvature);
          }}
        }}
      }}
      const displayLayer = Number(layerSlider.value) + 1;
      const text = curvatureCount
        ? `第${{displayLayer}}层 · κ min/avg/max: ${{minimumCurvature.toFixed(4)}} / ${{(curvatureTotal / curvatureCount).toFixed(4)}} / ${{maximumCurvature.toFixed(4)}} mm⁻¹`
        : `第${{displayLayer}}层 · κ = 0.0000 mm⁻¹（直线段/采样不足）`;
      if (layer) surfaceCurvatureTextCache.set(layer, text);
      return text;
    }}

    function drawSurfaceLayerCurvature(ctx, viewport, layer) {{
      const text = surfaceLayerCurvatureText(layer);
      const {{ plot }} = viewport;
      ctx.save();
      ctx.font = '600 11px Segoe UI, Arial, sans-serif';
      const x = plot.left + 8;
      const y = plot.top + 8;
      const width = Math.min(plot.width - 16, ctx.measureText(text).width + 16);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
      ctx.fillRect(x - 5, y - 4, width, 21);
      ctx.strokeStyle = 'rgba(174, 184, 192, 0.88)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x - 4.5, y - 3.5, width - 1, 20);
      ctx.fillStyle = '#31414d';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, x, y + 6);
      ctx.restore();
    }}

    function niceGridStep(pixelsPerMm) {{
      const targetWorldStep = 72 / Math.max(pixelsPerMm, 1e-9);
      const exponent = Math.floor(Math.log10(targetWorldStep));
      const magnitude = 10 ** exponent;
      const normalized = targetWorldStep / magnitude;
      const factor = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
      return factor * magnitude;
    }}

    function forEachGridValue(minimum, maximum, step, callback) {{
      const first = Math.ceil((minimum - step * 1e-8) / step);
      const last = Math.floor((maximum + step * 1e-8) / step);
      for (let index = first; index <= last && index - first < 1200; index++) {{
        callback(index * step);
      }}
    }}

    function formatRulerValue(value, step) {{
      const decimals = step < 0.1 ? 2 : step < 1 ? 1 : 0;
      const normalized = Math.abs(value) < step * 1e-6 ? 0 : value;
      return normalized.toFixed(decimals);
    }}

    function drawMeasurementGrid(ctx, viewport, rect) {{
      const {{ plot, project, unproject, pixelsPerMm }} = viewport;
      const topLeft = unproject(plot.left, plot.top);
      const bottomRight = unproject(plot.right, plot.bottom);
      const minVisibleX = Math.min(topLeft[0], bottomRight[0]);
      const maxVisibleX = Math.max(topLeft[0], bottomRight[0]);
      const minVisibleY = Math.min(topLeft[1], bottomRight[1]);
      const maxVisibleY = Math.max(topLeft[1], bottomRight[1]);
      const majorStep = niceGridStep(pixelsPerMm);
      const minorStep = majorStep / 5;

      ctx.fillStyle = '#ffffff';
      ctx.fillRect(plot.left, plot.top, plot.width, plot.height);
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.left, plot.top, plot.width, plot.height);
      ctx.clip();

      ctx.strokeStyle = '#edf0f2';
      ctx.lineWidth = 1;
      forEachGridValue(minVisibleX, maxVisibleX, minorStep, (value) => {{
        const x = project([value, 0])[0];
        ctx.beginPath();
        ctx.moveTo(x, plot.top);
        ctx.lineTo(x, plot.bottom);
        ctx.stroke();
      }});
      forEachGridValue(minVisibleY, maxVisibleY, minorStep, (value) => {{
        const y = project([0, value])[1];
        ctx.beginPath();
        ctx.moveTo(plot.left, y);
        ctx.lineTo(plot.right, y);
        ctx.stroke();
      }});

      ctx.strokeStyle = '#d5dbe0';
      forEachGridValue(minVisibleX, maxVisibleX, majorStep, (value) => {{
        const x = project([value, 0])[0];
        ctx.beginPath();
        ctx.moveTo(x, plot.top);
        ctx.lineTo(x, plot.bottom);
        ctx.stroke();
      }});
      forEachGridValue(minVisibleY, maxVisibleY, majorStep, (value) => {{
        const y = project([0, value])[1];
        ctx.beginPath();
        ctx.moveTo(plot.left, y);
        ctx.lineTo(plot.right, y);
        ctx.stroke();
      }});
      ctx.restore();

      ctx.strokeStyle = '#aeb8c0';
      ctx.lineWidth = 1;
      ctx.strokeRect(plot.left + 0.5, plot.top + 0.5, plot.width - 1, plot.height - 1);
      ctx.fillStyle = '#5c6972';
      ctx.font = '11px Segoe UI, Arial, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'center';
      forEachGridValue(minVisibleX, maxVisibleX, majorStep, (value) => {{
        const x = project([value, 0])[0];
        if (x > plot.left + 16 && x < plot.right - 58) {{
          ctx.fillText(formatRulerValue(value, majorStep), x, plot.bottom + 18);
        }}
      }});
      ctx.textAlign = 'right';
      forEachGridValue(minVisibleY, maxVisibleY, majorStep, (value) => {{
        const y = project([0, value])[1];
        if (y > plot.top + 8 && y < plot.bottom - 8) {{
          ctx.fillText(formatRulerValue(value, majorStep), plot.left - 8, y);
        }}
      }});
      ctx.fillStyle = '#172026';
      ctx.font = '600 11px Segoe UI, Arial, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText('X (mm)', plot.right, plot.bottom + 18);
      ctx.save();
      ctx.translate(12, (plot.top + plot.bottom) * 0.5);
      ctx.rotate(-Math.PI * 0.5);
      ctx.textAlign = 'center';
      ctx.fillText('Y (mm)', 0, 0);
      ctx.restore();
    }}

    function pathColor(role) {{
      if (role === 'outer_contour') return '#146c43';
      if (role === 'inner_contour') return '#7b2cbf';
      if (role === 'soluble_support') return '#9aa5b1';
      if (role === 'soluble_support_interface') return '#b4bec8';
      if (role === 'raft') return '#7f5539';
      if (role === 'fiber') return '#e66f00';
      if (role === 'travel') return '#526f8c';
      return '#0b6bcb';
    }}

    function coreOverlayPaths(key, layer) {{
      const layerIndex = Number(layer?.index);
      return (previewData?.core_overlay?.[key] || [])
        .filter((entry) => Number(entry.layer) === layerIndex)
        .map((entry) => entry.points)
        .filter((points) => Array.isArray(points) && points.length >= 2);
    }}

    function drawOverlayPath(ctx, path, project) {{
      const first = project(path[0]);
      ctx.beginPath();
      ctx.moveTo(first[0], first[1]);
      for (let index = 1; index < path.length; index++) {{
        const point = project(path[index]);
        ctx.lineTo(point[0], point[1]);
      }}
      ctx.stroke();
    }}

    function resolvePreviewBuildPlate() {{
      const inputW = Number(coreBuildPlateXInput?.value);
      const inputD = Number(coreBuildPlateYInput?.value);
      if (Number.isFinite(inputW) && inputW > 0 && Number.isFinite(inputD) && inputD > 0) {{
        return {{ width_mm: inputW, depth_mm: inputD }};
      }}
      const fromPreview = previewData?.build_plate;
      const width = Number(fromPreview?.width_mm);
      const depth = Number(fromPreview?.depth_mm);
      if (Number.isFinite(width) && width > 0 && Number.isFinite(depth) && depth > 0) {{
        return {{ width_mm: width, depth_mm: depth }};
      }}
      return null;
    }}

    function drawBuildPlateBoundary(ctx, viewport) {{
      const plate = resolvePreviewBuildPlate();
      if (!plate) return;
      const width = plate.width_mm;
      const depth = plate.depth_mm;
      const z0 = viewport.isSurface ? 0.0 : 0.0;
      const corners = viewport.isSurface
        ? [
          [0, 0, z0],
          [width, 0, z0],
          [width, depth, z0],
          [0, depth, z0],
        ]
        : [
          [0, 0],
          [width, 0],
          [width, depth],
          [0, depth],
        ];
      const projected = corners.map((corner) => viewport.project(corner));
      const {{ plot }} = viewport;
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.left, plot.top, plot.width, plot.height);
      ctx.clip();
      ctx.strokeStyle = '#eab308';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(projected[0][0], projected[0][1]);
      for (let index = 1; index < projected.length; index += 1) {{
        ctx.lineTo(projected[index][0], projected[index][1]);
      }}
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }}

    function drawOriginMarker(ctx, viewport) {{
      const origin = previewData?.origin || [0, 0];
      const projectOrigin = viewport.isSurface
        ? [Number(origin[0]) || 0, Number(origin[1]) || 0, viewport.minimum[2]]
        : origin;
      const point = viewport.project(projectOrigin);
      const {{ plot }} = viewport;
      if (
        point[0] < plot.left - 10 || point[0] > plot.right + 10
        || point[1] < plot.top - 10 || point[1] > plot.bottom + 10
      ) return;
      ctx.save();
      ctx.strokeStyle = '#b91c1c';
      ctx.fillStyle = '#b91c1c';
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(point[0] - 7, point[1]);
      ctx.lineTo(point[0] + 7, point[1]);
      ctx.moveTo(point[0], point[1] - 7);
      ctx.lineTo(point[0], point[1] + 7);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(point[0], point[1], 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }}

    function drawPartOriginMarker(ctx, viewport) {{
      const origin = previewData?.part_origin;
      if (!Array.isArray(origin) || origin.length < 2) return;
      const projectOrigin = viewport.isSurface
        ? [Number(origin[0]) || 0, Number(origin[1]) || 0, viewport.minimum[2]]
        : origin;
      const point = viewport.project(projectOrigin);
      const {{ plot }} = viewport;
      if (
        point[0] < plot.left - 18 || point[0] > plot.right + 18
        || point[1] < plot.top - 18 || point[1] > plot.bottom + 18
      ) return;
      ctx.save();
      ctx.strokeStyle = '#047857';
      ctx.fillStyle = '#047857';
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(point[0] - 7, point[1]);
      ctx.lineTo(point[0] + 7, point[1]);
      ctx.moveTo(point[0], point[1] - 7);
      ctx.lineTo(point[0], point[1] + 7);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(point[0], point[1], 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }}

    function extrusionDensity(path, extrusion, segmentIndex) {{
      if (!Array.isArray(extrusion) || extrusion.length !== path.length) return null;
      const deltaE = Number(extrusion[segmentIndex + 1]) - Number(extrusion[segmentIndex]);
      const dx = Number(path[segmentIndex + 1][0]) - Number(path[segmentIndex][0]);
      const dy = Number(path[segmentIndex + 1][1]) - Number(path[segmentIndex][1]);
      const dz = Number(path[segmentIndex + 1][2]) - Number(path[segmentIndex][2]);
      const distance = Math.hypot(dx, dy, dz);
      if (!Number.isFinite(deltaE) || !Number.isFinite(distance) || distance <= 1e-9) return null;
      return Math.max(0, deltaE) / distance;
    }}

    // Use one physical E/mm domain for every layer and path.  A percentile
    // range derived from the current layer makes a tiny difference between
    // Brim/contour/infill look like a large flow change.
    const ABSOLUTE_EXTRUSION_COLOR_RANGE = Object.freeze({{ low: 0.0, high: 0.5 }});

    function extrusionDensityRange(entries) {{
      for (const entry of entries) {{
        for (let index = 0; index < entry.points.length - 1; index++) {{
          const density = extrusionDensity(entry.points, entry.extrusion, index);
          if (density !== null && density >= 0) return ABSOLUTE_EXTRUSION_COLOR_RANGE;
        }}
      }}
      return null;
    }}

    function extrusionColorForSegment(density, range) {{
      const t = Math.max(0, Math.min(1, (density - range.low) / (range.high - range.low)));
      const stops = [
        [30, 64, 175],
        [15, 150, 160],
        [245, 158, 11],
        [220, 38, 38]
      ];
      const scaled = t * (stops.length - 1);
      const lower = Math.min(stops.length - 2, Math.floor(scaled));
      const fraction = scaled - lower;
      const start = stops[lower];
      const end = stops[lower + 1];
      const channel = (index) => Math.round(start[index] + (end[index] - start[index]) * fraction);
      return `rgb(${{channel(0)}}, ${{channel(1)}}, ${{channel(2)}})`;
    }}

    function drawPreviewNow() {{
      const canvas = previewCanvas;
      const rect = canvas.getBoundingClientRect();
      const deviceScale = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * deviceScale));
      canvas.height = Math.max(1, Math.floor(rect.height * deviceScale));
      const ctx = canvas.getContext('2d');
      ctx.setTransform(deviceScale, 0, 0, deviceScale, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      const layer = currentLayer();
      const bounds = previewData?.bounds;
      if (!layer || !bounds || [bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y]
        .some((value) => value === null || value === undefined)) {{
        previewSurface.classList.remove('hasPreview');
        extrusionColorLegend.hidden = true;
        drawEmptyPreview(ctx, rect.width, rect.height);
        updateViewerLabels();
        return;
      }}
      previewSurface.classList.add('hasPreview');

      const surfacePreview = isSurfacePreview();
      const viewport = surfacePreview
        ? buildSurfaceViewport(rect, bounds)
        : buildViewport(rect, bounds);
      if (surfacePreview) {{
        drawSurfaceReference(ctx, viewport);
      }} else {{
        drawMeasurementGrid(ctx, viewport, rect);
      }}
      const entries = selectedPrintEntries(layer);
      const visibleCount = Math.min(Number(pathProgressSlider.value), entries.length);
      const currentEntry = visibleCount > 0 ? entries[visibleCount - 1] : null;
      const lineWidths = previewData.line_widths || {{ resin: 2.0, fiber: 1.0 }};
      const usePhysicalWidth = showLineWidthInput.checked;
    // Keep the color scale stable while the path-progress slider reveals more
    // paths.  Deriving it from only the visible prefix would recolor every
    // previously drawn path whenever a new path changes the min/max range.
    const extrusionRange = showExtrusionInput.checked && visibleCount > 0
      ? extrusionDensityRange(entries)
      : null;
      extrusionColorLegend.hidden = extrusionRange === null;

      function drawPath(path) {{
        const first = viewport.project(path[0]);
        if (path.length === 1) {{
          ctx.beginPath();
          ctx.arc(first[0], first[1], Math.max(1.2, ctx.lineWidth * 0.5), 0, Math.PI * 2);
          ctx.fillStyle = ctx.strokeStyle;
          ctx.fill();
          return;
        }}
        ctx.beginPath();
        ctx.moveTo(first[0], first[1]);
        for (let pointIndex = 1; pointIndex < path.length; pointIndex++) {{
          const point = viewport.project(path[pointIndex]);
          ctx.lineTo(point[0], point[1]);
        }}
        const last = path[path.length - 1];
        if (path.length > 2
          && Math.abs(last[0] - path[0][0]) < 0.001
          && Math.abs(last[1] - path[0][1]) < 0.001) {{
          ctx.closePath();
        }}
        ctx.stroke();
      }}

      function drawExtrusionPath(path, extrusion, fallbackColor, allowHeatmap = true) {{
        // Core records one 4 ms sample per row.  Stroking every edge
        // separately makes a large conformal job unresponsive, even with the
        // E heat map disabled.  Batch disconnected segments by their complete
        // Canvas style, as the historical-layer renderer does, while retaining
        // every original segment and its zero-E connector semantics.
        const batches = new Map();
        const activeAlpha = ctx.globalAlpha;
        const activeLineWidth = ctx.lineWidth;
        const addSegment = (key, style, first, last) => {{
          let batch = batches.get(key);
          if (!batch) {{
            batch = {{ ...style, segments: [] }};
            batches.set(key, batch);
          }}
          batch.segments.push([first, last]);
        }};
        for (let pointIndex = 0; pointIndex < path.length - 1; pointIndex++) {{
          const deltaE = Number(extrusion[pointIndex + 1]) - Number(extrusion[pointIndex]);
          const zeroExtrusion = Number.isFinite(deltaE) && Math.abs(deltaE) <= 1e-9;
          const density = extrusionDensity(path, extrusion, pointIndex);
          if (zeroExtrusion) {{
            // A continuous honeycomb motion has connector segments with
            // exactly constant E.  Draw them distinctly even when the
            // extrusion heat map is disabled, so they cannot be mistaken for
            // deposited walls in the preview.
            addSegment(
              'connector',
              {{ color: '#526f8c', width: Math.min(activeLineWidth, 1.5), dash: [7, 5], alpha: 0.95 }},
              path[pointIndex], path[pointIndex + 1],
            );
          }} else if (!allowHeatmap || density === null || extrusionRange === null) {{
            addSegment(
              `deposit:${{fallbackColor}}`,
              {{ color: fallbackColor, width: activeLineWidth, dash: [], alpha: 1 }},
              path[pointIndex], path[pointIndex + 1],
            );
          }} else {{
            const color = extrusionColorForSegment(density, extrusionRange);
            addSegment(
              `deposit:${{color}}`,
              {{ color, width: activeLineWidth, dash: [], alpha: 1 }},
              path[pointIndex], path[pointIndex + 1],
            );
          }}
        }}
        for (const batch of batches.values()) {{
          ctx.strokeStyle = batch.color;
          ctx.globalAlpha = activeAlpha * batch.alpha;
          ctx.lineWidth = batch.width;
          ctx.setLineDash(batch.dash);
          ctx.beginPath();
          for (const [first, last] of batch.segments) {{
            const projectedFirst = viewport.project(first);
            const projectedLast = viewport.project(last);
            ctx.moveTo(projectedFirst[0], projectedFirst[1]);
            ctx.lineTo(projectedLast[0], projectedLast[1]);
          }}
          ctx.stroke();
        }}
        ctx.setLineDash([]);
        ctx.globalAlpha = activeAlpha;
        ctx.lineWidth = activeLineWidth;
      }}

      function drawEntry(entry, opacity = 1) {{
        ctx.save();
        ctx.globalAlpha = opacity;
        if (entry.kind === 'travel') {{
          if (entry.role === 'fiber_lead_in') {{
            ctx.strokeStyle = '#00a8b5';
            ctx.globalAlpha = opacity;
            ctx.lineWidth = 2.4;
            ctx.setLineDash([]);
            drawPath(entry.points);
            ctx.restore();
            return;
          }}
          ctx.strokeStyle = entry.role === 'core_travel'
            ? '#c2410c'
            : entry.role === 'layer_lift'
              ? '#f59e0b'
              : '#526f8c';
          ctx.globalAlpha = opacity * 0.95;
          ctx.lineWidth = entry.role === 'layer_lift' ? 2.2 : entry.role === 'core_travel' ? 2.0 : 1.5;
          ctx.setLineDash(
            entry.role === 'layer_lift' ? [2, 3]
              : entry.role === 'core_travel' ? [5, 4]
              : [7, 5]
          );
          drawPath(entry.points);
          ctx.restore();
          return;
        }}
        const physicalWidth = entry.role === 'fiber'
          ? Number(lineWidths.fiber || 1.0)
          : Number(lineWidths.resin || 2.0);
        ctx.lineWidth = usePhysicalWidth
          ? Math.max(1.0, physicalWidth * viewport.pixelsPerMm)
          : entry.role === 'fiber' ? 2.0 : 1.7;
        if (
          Array.isArray(entry.extrusion)
          && entry.extrusion.length === entry.points.length
        ) {{
          drawExtrusionPath(
            entry.points,
            entry.extrusion,
            pathColor(entry.role),
            entry.role !== 'fiber'
              && entry.role !== 'soluble_support'
              && entry.role !== 'soluble_support_interface',
          );
        }} else {{
          ctx.strokeStyle = pathColor(entry.role);
          drawPath(entry.points);
        }}
        ctx.restore();
      }}

      function drawFiberCutEvents(events, opacity = 1) {{
        if (!showFiberPathsInput.checked || !showFiberCutEventsInput.checked) return;
        ctx.save();
        ctx.globalAlpha = opacity;
        ctx.fillStyle = '#ffd400';
        ctx.strokeStyle = '#713f12';
        ctx.lineWidth = 1.8;
        ctx.shadowColor = 'rgba(255, 212, 0, .78)';
        ctx.shadowBlur = 7;
        for (const event of events || []) {{
          if (!Array.isArray(event?.point) || event.point.length < 3) continue;
          const point = viewport.project(event.point);
          ctx.beginPath();
          ctx.arc(point[0], point[1], 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }}
        ctx.restore();
      }}

      function visibleFiberCutEvents(targetLayer, visibleEntries) {{
        const visibleFiberPathIds = new Set(
          visibleEntries
            .filter((entry) => entry.role === 'fiber')
            .map((entry) => Number(entry.path_id))
            .filter(Number.isFinite)
        );
        return (targetLayer?.fiber_cut_events || []).filter((event) =>
          visibleFiberPathIds.has(Number(event.path_id))
        );
      }}

      function drawMaterialChangeEvents(events, opacity = 1) {{
        if (!events || !events.length) return;
        ctx.save();
        ctx.globalAlpha = opacity;
        for (const event of events) {{
          if (!Array.isArray(event?.point) || event.point.length < 3) continue;
          const pt = viewport.project(event.point);
          ctx.fillStyle = '#e2e8f0';
          ctx.strokeStyle = '#334155';
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 6.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = '#0b6bcb';
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 2.6, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = '600 11px Segoe UI, Arial, sans-serif';
          ctx.fillStyle = '#334155';
          ctx.textAlign = 'left';
          ctx.fillText(`换料暂停 (PVA→${{event.payload || 'PLA'}})`, pt[0] + 9, pt[1] + 4);
        }}
        ctx.restore();
      }}

      function drawHistoricalOverlay(entries) {{
        // Historical layers share one opacity and are immutable until the
        // layer or role filters change.  Batch their Canvas strokes by style
        // to avoid a beginPath/stroke pair for every individual path.
        const batches = new Map();
        const historicalPathStride = (path) => viewerState.dragging
          ? Math.max(1, Math.ceil(path.length / 240))
          : 1;
        const addToBatch = (key, style, path = null, segment = null) => {{
          let batch = batches.get(key);
          if (!batch) {{
            batch = {{ ...style, paths: [], segments: [] }};
            batches.set(key, batch);
          }}
          if (path) batch.paths.push({{ points: path, stride: historicalPathStride(path) }});
          if (segment) batch.segments.push(segment);
        }};
        const depositionStyle = (role) => {{
          const physicalWidth = role === 'fiber'
            ? Number(lineWidths.fiber || 1.0)
            : Number(lineWidths.resin || 2.0);
          const isSolubleRole = role === 'soluble_support' || role === 'soluble_support_interface';
          return {{
            color: pathColor(role),
            width: usePhysicalWidth
              ? Math.max(1.0, physicalWidth * viewport.pixelsPerMm)
              : role === 'fiber' ? 2.0 : 1.7,
            dash: [],
            alpha: isSolubleRole ? 1.72 : 1.0,
          }};
        }};
        for (const entry of entries) {{
          if (entry.kind === 'travel') {{
            const style = entry.role === 'fiber_lead_in'
              ? {{ color: '#00a8b5', width: 2.4, dash: [], alpha: 1.0 }}
              : entry.role === 'core_travel'
              ? {{ color: '#c2410c', width: 2.0, dash: [5, 4], alpha: 0.95 }}
              : entry.role === 'layer_lift'
                ? {{ color: '#f59e0b', width: 2.2, dash: [2, 3], alpha: 0.95 }}
                : {{ color: '#526f8c', width: 1.5, dash: [7, 5], alpha: 0.95 }};
            addToBatch(`travel:${{entry.role}}`, style, entry.points);
            continue;
          }}
          const fallback = depositionStyle(entry.role);
          const extrusion = entry.extrusion;
          // Rotating a dense overlay is projection-bound, not data-bound.
          // During the gesture, sample only historical paths and use their
          // role color; the complete E-aware view is restored on release.
          if (viewerState.dragging) {{
            addToBatch(`deposit:${{entry.role}}`, fallback, entry.points);
            continue;
          }}
          if (!Array.isArray(extrusion) || extrusion.length !== entry.points.length) {{
            addToBatch(`deposit:${{entry.role}}`, fallback, entry.points);
            continue;
          }}
          for (let pointIndex = 0; pointIndex < entry.points.length - 1; pointIndex++) {{
            const deltaE = Number(extrusion[pointIndex + 1]) - Number(extrusion[pointIndex]);
            const zeroExtrusion = Number.isFinite(deltaE) && Math.abs(deltaE) <= 1e-9;
            if (zeroExtrusion) {{
              const connectorStyle = {{
                color: '#526f8c',
                width: Math.min(fallback.width, 1.5),
                dash: [7, 5],
                alpha: 0.95,
              }};
              addToBatch('connector', connectorStyle, null, [entry.points[pointIndex], entry.points[pointIndex + 1]]);
              continue;
            }}
            const isSolubleEntry = entry.role === 'soluble_support' || entry.role === 'soluble_support_interface';
            const density = extrusionDensity(entry.points, extrusion, pointIndex);
            const color = entry.role !== 'fiber' && !isSolubleEntry && showExtrusionInput.checked && density !== null && extrusionRange !== null
              ? extrusionColorForSegment(density, extrusionRange)
              : fallback.color;
            addToBatch(
              `deposit-segment:${{fallback.width}}:${{fallback.alpha ?? 1}}:${{color}}`,
              {{ color, width: fallback.width, dash: [], alpha: fallback.alpha ?? 1 }},
              null,
              [entry.points[pointIndex], entry.points[pointIndex + 1]],
            );
          }}
        }}
        ctx.save();
        for (const batch of batches.values()) {{
          ctx.globalAlpha = 0.32 * (batch.alpha ?? 1);
          ctx.strokeStyle = batch.color;
          ctx.lineWidth = batch.width;
          ctx.setLineDash(batch.dash);
          ctx.beginPath();
          for (const {{ points: path, stride }} of batch.paths) {{
            const first = viewport.project(path[0]);
            ctx.moveTo(first[0], first[1]);
            for (let pointIndex = stride; pointIndex < path.length - 1; pointIndex += stride) {{
              const point = viewport.project(path[pointIndex]);
              ctx.lineTo(point[0], point[1]);
            }}
            if (path.length > 1) {{
              const last = viewport.project(path[path.length - 1]);
              ctx.lineTo(last[0], last[1]);
            }}
          }}
          for (const [start, end] of batch.segments) {{
            const projectedStart = viewport.project(start);
            const projectedEnd = viewport.project(end);
            ctx.moveTo(projectedStart[0], projectedStart[1]);
            ctx.lineTo(projectedEnd[0], projectedEnd[1]);
          }}
          ctx.stroke();
        }}
        ctx.restore();
      }}

      ctx.save();
      ctx.beginPath();
      ctx.rect(
        viewport.plot.left,
        viewport.plot.top,
        viewport.plot.width,
        viewport.plot.height
      );
      ctx.clip();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      if (showLayerOverlayInput.checked) {{
        drawHistoricalOverlay(historicalOverlayEntries());
      }}
      for (let index = 0; index < visibleCount; index++) {{
        drawEntry(entries[index]);
      }}
      if (showLayerOverlayInput.checked && showFiberPathsInput.checked && showFiberCutEventsInput.checked) {{
        const layers = previewData?.layers || [];
        const currentLayerPosition = Number(layerSlider.value);
        for (let layerPosition = 0; layerPosition < currentLayerPosition; layerPosition++) {{
          const historicalLayer = layers[layerPosition];
          drawFiberCutEvents(
            visibleFiberCutEvents(historicalLayer, selectedPrintEntries(historicalLayer)),
            0.48,
          );
        }}
      }}
      if (currentEntry && showPathPointsInput.checked) {{
        drawPathPoints(ctx, currentEntry.points, pathColor(currentEntry.role), viewport.project);
      }}
      if (surfacePreview && showDirectionInput.checked && !pathPlayback.running) {{
        // The selected final motion owns the displayed nozzle location.  In
        // particular, do not freeze the model on the preceding deposited
        // stroke when the final visible item is a Travel.
        const currentMotion = entries
          .slice(0, visibleCount)
          .reverse()
          .find((entry) => entry.points?.length);
        if (currentMotion) {{
          drawPrintHeadModel(
            ctx,
            currentMotion.points[currentMotion.points.length - 1],
            viewport,
          );
        }}
      }} else if (!surfacePreview && currentEntry && showDirectionInput.checked) {{
        drawDirection(ctx, currentEntry.points, pathColor(currentEntry.role), viewport.project);
      }}
      if (showPathEndpointsInput && showPathEndpointsInput.checked) {{
        const endpointEntry = resolveEndpointDisplayEntry(entries, visibleCount);
        if (endpointEntry) {{
          drawPathEndpoints(ctx, endpointEntry, viewport.project);
        }}
      }}
      // 黄色纤维剪切点与水溶换料暂停点放在打印头和起终点标记之上。
      drawFiberCutEvents(
        visibleFiberCutEvents(layer, entries.slice(0, visibleCount)),
      );
      function drawBendingFixtureOverlay(targetLayer) {{
        // 仅在蜂窝设计曲面/平面预览中显示加载与支撑辅助线，切片导出后的轨迹预览不显示。
        if (previewData?.preview_source !== 'conformal_design_live_preview') return;
        const overlay = previewData?.bending_fixture_overlay;
        if (!overlay || !Array.isArray(overlay.lines_by_layer) || !overlay.lines_by_layer.length) return;
        const layerIdx = Number(targetLayer?.index ?? 0);
        const layerLines = overlay.lines_by_layer.find((item) => Number(item.layer_index) === layerIdx)
          || overlay.lines_by_layer[Math.min(layerIdx, overlay.lines_by_layer.length - 1)]
          || overlay.lines_by_layer[0];
        if (!layerLines) return;
        const drawGuide = (pts, {{ color, dash, width, label }}) => {{
          if (!Array.isArray(pts) || pts.length < 2) return;
          const projected = pts.map((pt) => viewport.project(pt));
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(projected[0][0], projected[0][1]);
          for (let i = 1; i < projected.length; i++) {{
            ctx.lineTo(projected[i][0], projected[i][1]);
          }}
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          // 柔和白底描边，确保标线压在密集蜂窝路径上依然醒目清晰。
          ctx.setLineDash([]);
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
          ctx.lineWidth = width + 2.4;
          ctx.stroke();
          ctx.setLineDash(dash);
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.stroke();
          ctx.setLineDash([]);
          const endPt = projected[projected.length - 1];
          ctx.font = '600 11px Segoe UI, Microsoft YaHei, sans-serif';
          const textW = ctx.measureText(label).width;
          const padX = 5;
          const boxW = textW + padX * 2;
          const boxH = 18;
          const labelX = Math.max(viewport.plot.left + 4, Math.min(viewport.plot.right - boxW - 4, endPt[0] - boxW * 0.5));
          const labelY = Math.max(viewport.plot.top + 4, Math.min(viewport.plot.bottom - boxH - 4, endPt[1] - boxH - 6));
          ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.rect(labelX, labelY, boxW, boxH);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = color;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(label, labelX + boxW * 0.5, labelY + boxH * 0.5 + 0.5);
          ctx.restore();
        }};
        const leftX = Number(overlay.left_support_x_mm);
        const rightX = Number(overlay.right_support_x_mm);
        const loadX = Number(overlay.load_x_mm);
        drawGuide(layerLines.left_support, {{
          color: '#7c3aed',
          dash: [7, 4],
          width: 2.3,
          label: `左支撑 ${{leftX.toFixed(1)}}`,
        }});
        drawGuide(layerLines.right_support, {{
          color: '#7c3aed',
          dash: [7, 4],
          width: 2.3,
          label: `右支撑 ${{rightX.toFixed(1)}}`,
        }});
        drawGuide(layerLines.load, {{
          color: '#0284c7',
          dash: [],
          width: 2.6,
          label: `加载线 ${{loadX.toFixed(1)}}`,
        }});
      }}

      if (visibleCount >= entries.length) {{
        drawMaterialChangeEvents(layer?.material_change_events || []);
      }}
      drawBendingFixtureOverlay(layer);
      if (pathPlayback.running && pathPlayback.timeline) {{
        drawPlaybackPathArrow(
          ctx,
          pathPlayback.timeline,
          pathPlayback.distanceMm,
          viewport,
        );
      }}
      ctx.restore();
      if (surfacePreview) drawSurfaceLayerCurvature(ctx, viewport, layer);
      drawBuildPlateBoundary(ctx, viewport);
      drawOriginMarker(ctx, viewport);
      drawPartOriginMarker(ctx, viewport);
      updateViewerLabels();
    }}

    function drawPreview() {{
      if (pendingPreviewFrame !== null) return;
      pendingPreviewFrame = requestAnimationFrame(() => {{
        pendingPreviewFrame = null;
        drawPreviewNow();
      }});
    }}

    function playCurrentPath(timestamp) {{
      if (!pathPlayback.running || !pathPlayback.timeline) return;
      if (pathPlayback.previousTimestamp === null) pathPlayback.previousTimestamp = timestamp;
      const elapsedSeconds = Math.min(0.1, (timestamp - pathPlayback.previousTimestamp) / 1000);
      pathPlayback.previousTimestamp = timestamp;
      const rate = Math.max(0, Number(pathPlaybackRateInput.value));
      pathPlayback.distanceMm = Math.min(
        pathPlayback.timeline.totalMm,
        pathPlayback.distanceMm + elapsedSeconds * PLAYBACK_MAX_SPEED_MM_PER_S * rate,
      );
      drawPreviewNow();
      if (pathPlayback.distanceMm >= pathPlayback.timeline.totalMm || rate <= 0) {{
        stopPathPlayback();
        drawPreview();
        return;
      }}
      pathPlayback.frame = requestAnimationFrame(playCurrentPath);
    }}

    function startPathPlayback() {{
      const entry = currentPlaybackEntry();
      if (!entry) return;
      if (pathPlayback.running) {{
        stopPathPlayback();
        drawPreview();
        return;
      }}
      pathPlayback.entry = entry;
      pathPlayback.timeline = buildPathPlaybackTimeline(entry.points, entry.extrusion);
      pathPlayback.distanceMm = 0;
      pathPlayback.previousTimestamp = null;
      if (pathPlayback.timeline.totalMm <= 1e-9 || Number(pathPlaybackRateInput.value) <= 0) {{
        drawPreview();
        return;
      }}
      pathPlayback.running = true;
      playCurrentPathButton.textContent = '停止播放';
      playCurrentPathButton.setAttribute('aria-pressed', 'true');
      pathPlayback.frame = requestAnimationFrame(playCurrentPath);
    }}

    function isVerticalOnlyTravel(entry) {{
      if (!entry || entry.kind !== 'travel' || !Array.isArray(entry.points) || entry.points.length < 1) {{
        return false;
      }}
      const first = entry.points[0];
      return entry.points.every((pt) => Math.hypot(Number(pt[0]) - Number(first[0]), Number(pt[1]) - Number(first[1])) < 0.5);
    }}

    function resolveEndpointDisplayEntry(entries, visibleCount) {{
      // 当前滑块若落在 CUT 后的纯垂直抬升/原地等待 travel 上，回溯到最近一条真实水平路径，
      // 避免把原地抬升的两个重合 XYZ 误画成“绿红两点挤在纤维终点/CUT 上”。
      for (let idx = visibleCount - 1; idx >= 0; idx--) {{
        const candidate = entries[idx];
        if (!Array.isArray(candidate?.points) || candidate.points.length < 1) continue;
        if (isVerticalOnlyTravel(candidate)) continue;
        return candidate;
      }}
      return null;
    }}

    function drawPathEndpoints(ctx, entry, project) {{
      const path = entry?.points;
      if (!Array.isArray(path) || path.length < 1) return;
      const isFiber = entry?.role === 'fiber';
      const startPt = project(path[0]);
      ctx.save();
      ctx.lineWidth = 2.0;
      ctx.strokeStyle = '#ffffff';
      ctx.shadowColor = 'rgba(15, 23, 42, 0.28)';
      ctx.shadowBlur = 4;
      ctx.fillStyle = '#16a34a';
      ctx.beginPath();
      ctx.arc(startPt[0], startPt[1], 6.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      // 纤维路径终点与黄色剪切点（CUT）重合，故纤维路径仅绘制绿色起点。
      if (!isFiber) {{
        const endPt = project(path[path.length - 1]);
        const samePoint = Math.hypot(endPt[0] - startPt[0], endPt[1] - startPt[1]) < 3.0;
        ctx.fillStyle = '#dc2626';
        ctx.beginPath();
        ctx.arc(endPt[0] + (samePoint ? 7.0 : 0), endPt[1], samePoint ? 5.2 : 6.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }}
      ctx.restore();
    }}

    function drawPathPoints(ctx, path, color, project) {{
      if (!path || path.length < 1) return;
      ctx.save();
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      const sampleSpacing = 12;
      let lastDrawn = null;

      function drawPoint(point, radius) {{
        if (lastDrawn && Math.hypot(point[0] - lastDrawn[0], point[1] - lastDrawn[1]) < 4) return;
        ctx.beginPath();
        ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        lastDrawn = point;
      }}

      const first = project(path[0]);
      drawPoint(first, 4.5);
      for (let index = 0; index < path.length - 1; index++) {{
        const a = project(path[index]);
        const b = project(path[index + 1]);
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
        const sampleCount = Math.max(1, Math.floor(length / sampleSpacing));
        for (let sampleIndex = 1; sampleIndex <= sampleCount; sampleIndex++) {{
          const t = sampleIndex / sampleCount;
          drawPoint([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t
          ], 3.0);
        }}
      }}
      ctx.restore();
    }}

    function drawDirection(ctx, path, color, project) {{
      if (!path || path.length < 2) return;
      let totalLength = 0;
      const segments = [];
      for (let index = 0; index < path.length - 1; index++) {{
        const a = project(path[index]);
        const b = project(path[index + 1]);
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
        if (length > 0.5) segments.push({{ a, b, length, startLength: totalLength }});
        totalLength += length;
      }}
      if (!segments.length || totalLength <= 0) return;
      const target = totalLength * 0.5;
      const segment = segments.find((item) => item.startLength + item.length >= target) || segments[0];
      const angle = Math.atan2(segment.b[1] - segment.a[1], segment.b[0] - segment.a[0]);
      const arrowLength = Math.min(56, Math.max(28, segment.length * 0.8));
      const centerOffset = Math.min(Math.max(target - segment.startLength, 0), segment.length);
      const center = [
        segment.a[0] + Math.cos(angle) * centerOffset,
        segment.a[1] + Math.sin(angle) * centerOffset
      ];
      const start = [
        center[0] - Math.cos(angle) * arrowLength * 0.45,
        center[1] - Math.sin(angle) * arrowLength * 0.45
      ];
      const tip = [
        start[0] + Math.cos(angle) * arrowLength,
        start[1] + Math.sin(angle) * arrowLength
      ];
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(start[0], start[1]);
      ctx.lineTo(tip[0], tip[1]);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(tip[0], tip[1]);
      ctx.lineTo(tip[0] - Math.cos(angle - 0.58) * 14, tip[1] - Math.sin(angle - 0.58) * 14);
      ctx.lineTo(tip[0] - Math.cos(angle + 0.58) * 14, tip[1] - Math.sin(angle + 0.58) * 14);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }}

    function pathPointAtDistance(timeline, distanceMm) {{
      const distance = Math.max(0, Math.min(distanceMm, timeline.totalMm));
      const cumulative = timeline.cumulative;
      let index = 1;
      while (index < cumulative.length && cumulative[index] < distance) index++;
      const endIndex = Math.min(index, timeline.path.length - 1);
      const startIndex = Math.max(0, endIndex - 1);
      const startDistance = cumulative[startIndex];
      const endDistance = cumulative[endIndex];
      const segmentLength = endDistance - startDistance;
      const t = segmentLength > 1e-9 ? (distance - startDistance) / segmentLength : 0;
      const start = timeline.path[startIndex];
      const end = timeline.path[endIndex];
      return {{
        point: start.map((value, axis) => Number(value) + (Number(end[axis]) - Number(value)) * t),
        previous: start,
        ahead: end,
        segmentIndex: startIndex,
        atEnd: distance >= timeline.totalMm,
      }};
    }}

    function drawPlaybackPathArrow(
      ctx,
      timeline,
      distanceMm,
      viewport,
    ) {{
      const {{ point, previous, ahead, segmentIndex, atEnd }} = pathPointAtDistance(timeline, distanceMm);
      if (viewport?.isSurface) {{
        drawPrintHeadModel(ctx, point, viewport);
        return;
      }}
      const current = viewport.project(point);
      const neighboringPoint = viewport.project(atEnd ? previous : ahead);
      const angle = atEnd
        ? Math.atan2(current[1] - neighboringPoint[1], current[0] - neighboringPoint[0])
        : Math.atan2(neighboringPoint[1] - current[1], neighboringPoint[0] - current[0]);
      const arrowLength = 22;
      const tip = [
        current[0] + Math.cos(angle) * arrowLength * 0.55,
        current[1] + Math.sin(angle) * arrowLength * 0.55,
      ];
      const tail = [
        current[0] - Math.cos(angle) * arrowLength * 0.45,
        current[1] - Math.sin(angle) * arrowLength * 0.45,
      ];
      const deltaE = timeline.eProfile
        ? Number(timeline.eProfile[segmentIndex + 1]) - Number(timeline.eProfile[segmentIndex])
        : Number.NaN;
      const color = Number.isFinite(deltaE) && deltaE <= 1e-9 ? '#2563eb' : '#dc2626';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(tail[0], tail[1]);
      ctx.lineTo(tip[0], tip[1]);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(tip[0], tip[1]);
      ctx.lineTo(tip[0] - Math.cos(angle - 0.58) * 11, tip[1] - Math.sin(angle - 0.58) * 11);
      ctx.lineTo(tip[0] - Math.cos(angle + 0.58) * 11, tip[1] - Math.sin(angle + 0.58) * 11);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }}

    function normalizeVector(vector) {{
      const length = Math.hypot(vector[0], vector[1], vector[2]);
      return length > 1e-9 ? vector.map((value) => value / length) : [0, 0, -1];
    }}

    function crossVector(left, right) {{
      return [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
      ];
    }}

    function kukaToolDirection(point) {{
      if (!Array.isArray(point) || point.length < 6) {{
        return {{ direction: [0, 0, -1], exact: false }};
      }}
      const [a, b, c] = point.slice(3, 6).map(Number);
      if (![a, b, c].every(Number.isFinite)) {{
        return {{ direction: [0, 0, -1], exact: false }};
      }}
      // Surface mapping defines ABC as Rz(A) * Ry(B) * Rx(C), relative to
      // the calibrated flat pose whose +X_TOOL work axis is -Z_BASE.
      const radians = Math.PI / 180;
      const cosA = Math.cos(a * radians);
      const sinA = Math.sin(a * radians);
      const cosB = Math.cos(b * radians);
      const sinB = Math.sin(b * radians);
      const cosC = Math.cos(c * radians);
      const sinC = Math.sin(c * radians);
      const afterX = [0, sinC, -cosC];
      const afterY = [
        cosB * afterX[0] + sinB * afterX[2],
        afterX[1],
        -sinB * afterX[0] + cosB * afterX[2],
      ];
      return {{
        direction: normalizeVector([
          cosA * afterY[0] - sinA * afterY[1],
          sinA * afterY[0] + cosA * afterY[1],
          afterY[2],
        ]),
        exact: true,
      }};
    }}

    function kukaToolFrame(point) {{
      const flatFrame = {{
        xAxis: [0, 0, -1],
        yAxis: [0, 1, 0],
        zAxis: [1, 0, 0],
        exact: false,
      }};
      if (!Array.isArray(point) || point.length < 6) return flatFrame;
      const [a, b, c] = point.slice(3, 6).map(Number);
      if (![a, b, c].every(Number.isFinite)) return flatFrame;
      const radians = Math.PI / 180;
      const cosA = Math.cos(a * radians);
      const sinA = Math.sin(a * radians);
      const cosB = Math.cos(b * radians);
      const sinB = Math.sin(b * radians);
      const cosC = Math.cos(c * radians);
      const sinC = Math.sin(c * radians);
      const rotate = (vector) => {{
        const afterX = [
          vector[0],
          cosC * vector[1] - sinC * vector[2],
          sinC * vector[1] + cosC * vector[2],
        ];
        const afterY = [
          cosB * afterX[0] + sinB * afterX[2],
          afterX[1],
          -sinB * afterX[0] + cosB * afterX[2],
        ];
        return normalizeVector([
          cosA * afterY[0] - sinA * afterY[1],
          sinA * afterY[0] + cosA * afterY[1],
          afterY[2],
        ]);
      }};
      return {{
        xAxis: rotate(flatFrame.xAxis),
        yAxis: rotate(flatFrame.yAxis),
        zAxis: rotate(flatFrame.zAxis),
        exact: true,
      }};
    }}

    function toolPointToBase(toolPoint, tcpPoint, frame) {{
      return [0, 1, 2].map((axis) => Number(tcpPoint[axis])
        + Number(toolPoint[0]) * frame.xAxis[axis]
        + Number(toolPoint[1]) * frame.yAxis[axis]
        + Number(toolPoint[2]) * frame.zAxis[axis]);
    }}

    function drawPrintHeadModel(ctx, point, viewport) {{
      const asset = printHeadAsset.data;
      if (!point || !viewport?.isSurface) return;
      if (!asset?.positions?.length || !asset?.triangles?.length) {{
        drawPrintHeadArrow(ctx, point, viewport);
        return;
      }}
      const frame = kukaToolFrame(point);
      const projected = asset.positions.map((toolPoint) =>
        viewport.project(toolPointToBase(toolPoint, point, frame))
      );
      const faces = [];
      for (let index = 0; index < asset.triangles.length; index++) {{
        const triangle = asset.triangles[index];
        const vertices = triangle.map((vertexIndex) => projected[vertexIndex]);
        const screenArea = (vertices[1][0] - vertices[0][0]) * (vertices[2][1] - vertices[0][1])
          - (vertices[1][1] - vertices[0][1]) * (vertices[2][0] - vertices[0][0]);
        if (Math.abs(screenArea) < 0.035) continue;
        faces.push({{
          vertices,
          depth: (vertices[0][2] + vertices[1][2] + vertices[2][2]) / 3,
          facing: screenArea,
        }});
      }}
      faces.sort((left, right) => left.depth - right.depth);
      ctx.save();
      ctx.lineJoin = 'round';
      for (const face of faces) {{
        const front = face.facing < 0;
        ctx.fillStyle = front ? 'rgba(91, 111, 124, 0.88)' : 'rgba(149, 163, 173, 0.62)';
        ctx.beginPath();
        ctx.moveTo(face.vertices[0][0], face.vertices[0][1]);
        ctx.lineTo(face.vertices[1][0], face.vertices[1][1]);
        ctx.lineTo(face.vertices[2][0], face.vertices[2][1]);
        ctx.closePath();
        ctx.fill();
      }}
      ctx.restore();
    }}

    function drawPrintHeadArrow(ctx, point, viewport) {{
      if (!point || !viewport?.isSurface) return;
      const {{ direction, exact }} = kukaToolDirection(point);
      const sceneSpan = Math.max(
        viewport.maximum[0] - viewport.minimum[0],
        viewport.maximum[1] - viewport.minimum[1],
        viewport.maximum[2] - viewport.minimum[2]
      );
      const length = Math.max(8, Math.min(28, sceneSpan * 0.16));
      const coneLength = length * 0.30;
      const shaftBase = point.slice(0, 3).map((value, index) => value - direction[index] * length);
      const coneBase = point.slice(0, 3).map((value, index) => value - direction[index] * coneLength);
      const side = normalizeVector(crossVector(
        direction,
        Math.abs(direction[2]) < 0.85 ? [0, 0, 1] : [0, 1, 0]
      ));
      const up = normalizeVector(crossVector(side, direction));
      const radius = Math.max(1.5, length * 0.12);
      const coneRing = Array.from({{ length: 6 }}, (_, index) => {{
        const angle = index * Math.PI * 2 / 6;
        return coneBase.map((value, axis) => value + radius * (
          side[axis] * Math.cos(angle) + up[axis] * Math.sin(angle)
        ));
      }});
      const faces = coneRing.map((vertex, index) => {{
        const next = coneRing[(index + 1) % coneRing.length];
        const projected = [viewport.project(point), viewport.project(vertex), viewport.project(next)];
        return {{ projected, depth: (projected[0][2] + projected[1][2] + projected[2][2]) / 3 }};
      }}).sort((left, right) => left.depth - right.depth);
      const projectedBase = viewport.project(shaftBase);
      const projectedConeBase = viewport.project(coneBase);
      const projectedTip = viewport.project(point);
      const color = exact ? '#0f4c81' : '#4b6475';
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = color;
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.moveTo(projectedBase[0], projectedBase[1]);
      ctx.lineTo(projectedConeBase[0], projectedConeBase[1]);
      ctx.stroke();
      for (const face of faces) {{
        ctx.fillStyle = exact ? 'rgba(15, 76, 129, 0.86)' : 'rgba(75, 100, 117, 0.82)';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(face.projected[0][0], face.projected[0][1]);
        ctx.lineTo(face.projected[1][0], face.projected[1][1]);
        ctx.lineTo(face.projected[2][0], face.projected[2][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }}
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(projectedTip[0], projectedTip[1], 3.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = '600 11px Segoe UI, Arial, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillStyle = color;
      ctx.fillText(exact ? '打印头 +X_TOOL' : '打印头（默认朝下）', projectedBase[0] + 7, projectedBase[1] - 6);
      ctx.restore();
    }}

    function drawEmptyPreview(ctx, width, height) {{
      ctx.clearRect(0, 0, width, height);
    }}

    function currentViewportForInteraction() {{
      const bounds = previewData?.bounds;
      if (!currentLayer() || !bounds
        || [bounds.min_x, bounds.max_x, bounds.min_y, bounds.max_y]
          .some((value) => value === null || value === undefined)) {{
        return null;
      }}
      const rect = previewCanvas.getBoundingClientRect();
      return {{
        rect,
        viewport: isSurfacePreview()
          ? buildSurfaceViewport(rect, bounds)
          : buildViewport(rect, bounds),
      }};
    }}

    previewCanvas.addEventListener('wheel', (event) => {{
      const current = currentViewportForInteraction();
      if (!current) return;
      event.preventDefault();
      const x = event.clientX - current.rect.left;
      const y = event.clientY - current.rect.top;
      const {{ plot }} = current.viewport;
      if (x < plot.left || x > plot.right || y < plot.top || y > plot.bottom) return;
      const zoomFactor = Math.exp(-event.deltaY * 0.0015);
      const nextZoom = Math.min(40.0, Math.max(0.2, viewerState.zoom * zoomFactor));
      if (Math.abs(nextZoom - viewerState.zoom) < 1e-9) return;
      if (isSurfacePreview()) {{
        viewerState.zoom = nextZoom;
        drawPreview();
        return;
      }}
      const worldPoint = current.viewport.unproject(x, y);
      viewerState.zoom = nextZoom;
      const nextScale = current.viewport.baseScale * nextZoom;
      viewerState.centerX = worldPoint[0]
        - (x - current.viewport.plotCenterX) / nextScale;
      viewerState.centerY = worldPoint[1]
        + (y - current.viewport.plotCenterY) / nextScale;
      drawPreview();
    }}, {{ passive: false }});

    previewCanvas.addEventListener('pointerdown', (event) => {{
      if (![0, 1, 2].includes(event.button) || !currentViewportForInteraction()) return;
      event.preventDefault();
      viewerState.dragging = true;
      viewerState.dragMode = isSurfacePreview() && event.button === 0 ? 'rotate' : 'pan';
      viewerState.pointerId = event.pointerId;
      viewerState.lastX = event.clientX;
      viewerState.lastY = event.clientY;
      previewCanvas.setPointerCapture(event.pointerId);
      previewSurface.classList.add('dragging');
    }});

    previewCanvas.addEventListener('pointermove', (event) => {{
      if (!viewerState.dragging || viewerState.pointerId !== event.pointerId) return;
      const current = currentViewportForInteraction();
      if (!current) return;
      const deltaX = event.clientX - viewerState.lastX;
      const deltaY = event.clientY - viewerState.lastY;
      viewerState.lastX = event.clientX;
      viewerState.lastY = event.clientY;
      if (isSurfacePreview()) {{
        if (viewerState.dragMode === 'rotate') {{
          viewerState.surfaceYaw += deltaX * 0.009;
          // Allow a complete 360° pitch rotation.  The previous ±1.35 rad
          // clamp made the model stop responding once dragged near vertical.
          const fullTurn = Math.PI * 2;
          viewerState.surfacePitch = (
            viewerState.surfacePitch + deltaY * 0.009 + Math.PI
          ) % fullTurn - Math.PI;
        }} else {{
          viewerState.surfacePanX += deltaX;
          viewerState.surfacePanY += deltaY;
        }}
      }} else {{
        viewerState.centerX -= deltaX / current.viewport.pixelsPerMm;
        viewerState.centerY += deltaY / current.viewport.pixelsPerMm;
      }}
      drawPreview();
    }});

    function finishPreviewDrag(event) {{
      if (!viewerState.dragging || viewerState.pointerId !== event.pointerId) return;
      viewerState.dragging = false;
      viewerState.dragMode = null;
      viewerState.pointerId = null;
      previewSurface.classList.remove('dragging');
      if (previewCanvas.hasPointerCapture(event.pointerId)) {{
        previewCanvas.releasePointerCapture(event.pointerId);
      }}
      drawPreview();
    }}

    previewCanvas.addEventListener('pointerup', finishPreviewDrag);
    previewCanvas.addEventListener('pointercancel', finishPreviewDrag);
    previewCanvas.addEventListener('contextmenu', (event) => event.preventDefault());
    previewCanvas.addEventListener('dblclick', () => {{
      resetPreviewView();
      drawPreview();
    }});

    layerSlider.addEventListener('input', () => {{
      updatePathSlider(true);
      drawPreview();
    }});
    pathProgressSlider.addEventListener('input', () => {{
      updatePathPlaybackControl();
      drawPreview();
    }});
    playCurrentPathButton.addEventListener('click', startPathPlayback);
    pathPlaybackRateInput.addEventListener('input', () => {{
      updatePathPlaybackRateLabel();
      if (pathPlayback.running && Number(pathPlaybackRateInput.value) <= 0) {{
        stopPathPlayback();
        drawPreview();
      }}
    }});
    for (const input of [
      showOuterContourInput,
      showInnerContourInput,
      showResinInfillInput,
      showSolubleSupportInput,
      showRaftPathsInput,
      showFiberPathsInput,
      showFiberLeadInPathsInput,
      showFiberCutEventsInput,
      showTravelPathsInput
    ]) {{
      input.addEventListener('change', () => {{
        updatePathSlider();
        drawPreview();
      }});
    }}
    showCoreTravelPathsInput.addEventListener('change', drawPreview);
    showLayerOverlayInput.addEventListener('change', drawPreview);
    showLineWidthInput.addEventListener('change', drawPreview);
    showExtrusionInput.addEventListener('change', drawPreview);
    if (showPathEndpointsInput) showPathEndpointsInput.addEventListener('change', drawPreview);
    showPathPointsInput.addEventListener('change', drawPreview);
    showDirectionInput.addEventListener('change', drawPreview);
    // ===== 内嵌「蜂窝共形设计」控制器（直接复用主服务器 /api/* 与主预览窗格） =====
    const hcForm = document.getElementById('honeycombForm');
    const hcBadgeEl = document.getElementById('honeycombDesignBadge');
    const hcEstimateEl = document.getElementById('hcMaterialEstimate');
    const hcSurfaceHintEl = document.getElementById('hcSurfaceHint');
    const hcTransitionHintEl = document.getElementById('hcTransitionHint');
    const hcPersistedIds = [
      'part_length_mm', 'part_width_mm', 'part_height_mm',
      'base_cell_size_mm', 'continuous_course_phase', 'bending_span_preview_mm',
      'double_wall_overlap_enabled', 'double_wall_overlap_mm', 'outer_frame_overlap_mm', 'outer_frame_overlap_auto_fit',
      'resin_staggered_seam_enabled', 'resin_staggered_seam_offset_mm',
      'fiber_corner_smoothing_enabled', 'fiber_corner_horizontal_outward_offset_mm', 'fiber_corner_diagonal_outward_offset_mm', 'fiber_corner_outward_offset_mm', 'fiber_corner_radius_mm',
      'planar_part_enabled', 'curvature_x_enabled', 'curvature_y_enabled', 'surface_parameter_mode',
      'amplitude_mm', 'z_reference_mm', 'wave_count_x', 'wave_count_y',
      'wavelength_x_mm', 'wavelength_y_mm', 'phase_x_pi', 'phase_y_pi',
      'surface_start_layer', 'transition_step_count', 'transition_step_policy',
      'layer_transition', 'samples_x', 'samples_y', 'boundary_mode',
      'random_seed', 'resin_layer_count',
      'wall_width_mm', 'orientation_angle_deg', 'align_load_line',
      'honeycomb_align_x', 'honeycomb_align_x_mm', 'honeycomb_align_y', 'honeycomb_align_y_mm',
    ];
    const hcDefaults = {{
      part_length_mm: '150', part_width_mm: '60', part_height_mm: '7',
      base_cell_size_mm: '10', continuous_course_phase: 'centered',
      bending_span_preview_mm: '70',
      double_wall_overlap_enabled: true, double_wall_overlap_mm: '0.20',
      outer_frame_overlap_mm: '1.00', outer_frame_overlap_auto_fit: true,
      resin_staggered_seam_enabled: true, resin_staggered_seam_offset_mm: '0.50',
      fiber_corner_smoothing_enabled: true, fiber_corner_horizontal_outward_offset_mm: '0.10', fiber_corner_diagonal_outward_offset_mm: '0.25', fiber_corner_outward_offset_mm: '0.10', fiber_corner_radius_mm: '3.00',
      planar_part_enabled: false, curvature_x_enabled: true, curvature_y_enabled: true,
      surface_parameter_mode: 'tensile_centered_wave_count',
      amplitude_mm: '1.5', z_reference_mm: '0', wave_count_x: '2.5', wave_count_y: '0.5',
      wavelength_x_mm: '100', wavelength_y_mm: '66.667', phase_x_pi: '1', phase_y_pi: '1',
      surface_start_layer: '2', transition_step_count: '6',
      transition_step_policy: 'auto_to_midplane', layer_transition: 'linear',
      samples_x: '49', samples_y: '49', boundary_mode: 'clip', random_seed: '0',
      resin_layer_count: '10',
      wall_width_mm: '2', orientation_angle_deg: '0', align_load_line: false,
      honeycomb_align_x: false, honeycomb_align_x_mm: '75', honeycomb_align_y: false, honeycomb_align_y_mm: '25',
    }};
    let hcLastCurvatureAxes = {{ x: true, y: true }};
    let hcStateDirty = false;
    let hcSaveTimer = null;
    let hcEstimateTimer = null;
    let hcLivePreviewTimer = null;
    let hcEstimateSeq = 0;
    let hcPreviewSeq = 0;
    let hcEstimateAbort = null;
    let hcPreviewAbort = null;
    const hcReferenceLayerHeightMm = 0.5;

    function collectHoneycombDesignerParams() {{
      const out = {{}};
      for (const id of hcPersistedIds) {{
        const el = document.getElementById(id);
        if (!el) continue;
        if (el.type === 'checkbox') out[id] = el.checked ? 'true' : 'false';
        else out[id] = el.value;
      }}
      const isPlanar = Boolean(document.getElementById('planar_part_enabled')?.checked)
        || (!document.getElementById('curvature_x_enabled')?.checked && !document.getElementById('curvature_y_enabled')?.checked);
      out.planar_part = isPlanar ? 'true' : 'false';
      if (isPlanar) {{
        out.curvature_x_enabled = 'false';
        out.curvature_y_enabled = 'false';
      }}
      out.surface_start_layer_semantics = 'first_nonzero_curvature_physical';
      out.specimen_variant = 'bending';
      out.bending_span_mm = document.getElementById('bending_span_preview_mm')?.value || '70';
      return out;
    }}
    function collectHoneycombStateObj() {{
      const out = {{}};
      for (const id of hcPersistedIds) {{
        const el = document.getElementById(id);
        if (!el) continue;
        out[id] = el.type === 'checkbox' ? el.checked : el.value;
      }}
      return out;
    }}
    function applyHoneycombStateObj(state) {{
      if (!state || typeof state !== 'object') return;
      for (const id of hcPersistedIds) {{
        const el = document.getElementById(id);
        if (!el || !Object.prototype.hasOwnProperty.call(state, id)) continue;
        if (el.type === 'checkbox' && typeof state[id] === 'boolean') el.checked = state[id];
        else if (typeof state[id] === 'string' || typeof state[id] === 'number') el.value = String(state[id]);
      }}
      const xEl = document.getElementById('curvature_x_enabled');
      const yEl = document.getElementById('curvature_y_enabled');
      const planarEl = document.getElementById('planar_part_enabled');
      if (planarEl) {{
        if (!Object.prototype.hasOwnProperty.call(state, 'planar_part_enabled')) {{
          planarEl.checked = !(xEl?.checked) && !(yEl?.checked);
        }}
        if (planarEl.checked) {{
          if (xEl) xEl.checked = false;
          if (yEl) yEl.checked = false;
        }} else if (xEl?.checked || yEl?.checked) {{
          hcLastCurvatureAxes = {{ x: Boolean(xEl?.checked), y: Boolean(yEl?.checked) }};
        }}
      }}
    }}
    function honeycombDesignLabel() {{
      const planarOn = Boolean(document.getElementById('planar_part_enabled')?.checked);
      const xOn = !planarOn && Boolean(document.getElementById('curvature_x_enabled')?.checked);
      const yOn = !planarOn && Boolean(document.getElementById('curvature_y_enabled')?.checked);
      if (!xOn && !yOn) return '平面件';
      if (xOn && yOn) return '双正弦曲面';
      return `${{xOn ? 'X ' : 'Y '}}单正弦曲面`;
    }}
    function hcMaximumTransitionSteps() {{
      const firstLayer = Number(document.getElementById('surface_start_layer')?.value);
      const heightMm = Number(document.getElementById('part_height_mm')?.value);
      if (!Number.isInteger(firstLayer) || firstLayer < 2 || !Number.isFinite(heightMm) || heightMm <= 0) return null;
      const layerCount = Math.max(1, Math.ceil(heightMm / hcReferenceLayerHeightMm - 0.5 - 1e-12));
      const legacyStart = firstLayer - 2;
      const maxSteps = Math.floor((layerCount - 2 * legacyStart - 1) / 2);
      return maxSteps >= 1 ? maxSteps : null;
    }}
    function syncHoneycombControls({{ restoreAuto = false, sourceId = null }} = {{}}) {{
      const planarEl = document.getElementById('planar_part_enabled');
      const planarPill = document.getElementById('planarPartPill');
      const xEl = document.getElementById('curvature_x_enabled');
      const yEl = document.getElementById('curvature_y_enabled');

      if (sourceId === 'planar_part_enabled' && planarEl) {{
        if (planarEl.checked) {{
          if (xEl?.checked || yEl?.checked) {{
            hcLastCurvatureAxes = {{ x: Boolean(xEl?.checked), y: Boolean(yEl?.checked) }};
          }}
          if (xEl) xEl.checked = false;
          if (yEl) yEl.checked = false;
        }} else {{
          const rx = hcLastCurvatureAxes.x || !hcLastCurvatureAxes.y;
          const ry = hcLastCurvatureAxes.y || !hcLastCurvatureAxes.x;
          if (xEl) xEl.checked = rx;
          if (yEl) yEl.checked = ry;
        }}
      }} else if ((sourceId === 'curvature_x_enabled' || sourceId === 'curvature_y_enabled') && planarEl) {{
        const anyCurvature = Boolean(xEl?.checked) || Boolean(yEl?.checked);
        planarEl.checked = !anyCurvature;
        if (anyCurvature) {{
          hcLastCurvatureAxes = {{ x: Boolean(xEl?.checked), y: Boolean(yEl?.checked) }};
        }}
      }} else if (planarEl) {{
        const anyCurvature = Boolean(xEl?.checked) || Boolean(yEl?.checked);
        if (planarEl.checked && anyCurvature) {{
          if (xEl) xEl.checked = false;
          if (yEl) yEl.checked = false;
        }} else if (!anyCurvature) {{
          planarEl.checked = true;
        }}
      }}

      const isPlanar = Boolean(planarEl?.checked);
      if (planarPill) planarPill.classList.toggle('isActive', isPlanar);
      const xOn = !isPlanar && Boolean(xEl?.checked);
      const yOn = !isPlanar && Boolean(yEl?.checked);
      const modeEl = document.getElementById('surface_parameter_mode');
      const tensileMode = modeEl?.value === 'tensile_centered_wave_count';
      if (modeEl) modeEl.disabled = isPlanar;
      for (const node of document.querySelectorAll('.hcTensileField')) node.hidden = !tensileMode;
      const manualBox = document.getElementById('manualSurfaceFields');
      if (manualBox) manualBox.hidden = tensileMode;
      const wx = document.getElementById('wave_count_x');
      const wy = document.getElementById('wave_count_y');
      if (wx) wx.disabled = isPlanar || !tensileMode || !xOn;
      if (wy) wy.disabled = isPlanar || !tensileMode || !yOn;
      for (const id of ['wavelength_x_mm', 'phase_x_pi']) {{
        const el = document.getElementById(id); if (el) el.disabled = isPlanar || tensileMode || !xOn;
      }}
      for (const id of ['wavelength_y_mm', 'phase_y_pi']) {{
        const el = document.getElementById(id); if (el) el.disabled = isPlanar || tensileMode || !yOn;
      }}
      const amp = document.getElementById('amplitude_mm');
      const zRef = document.getElementById('z_reference_mm');
      if (amp) amp.disabled = isPlanar;
      if (zRef) zRef.disabled = isPlanar;

      const transSection = document.getElementById('hcTransitionSection');
      if (transSection) transSection.classList.toggle('honeycombSectionDisabled', isPlanar);
      for (const id of ['surface_start_layer', 'transition_step_count', 'layer_transition', 'restoreAutomaticTransition']) {{
        const el = document.getElementById(id);
        if (el) el.disabled = isPlanar;
      }}

      if (hcBadgeEl) hcBadgeEl.textContent = honeycombDesignLabel();
      const previewBtn = document.getElementById('hcPreviewDesignBtn');
      if (previewBtn && !previewBtn.disabled) {{
        previewBtn.textContent = isPlanar ? '预览当前平面蜂窝' : '预览当前蜂窝曲面';
      }}

      const L = Number(document.getElementById('part_length_mm')?.value);
      const W = Number(document.getElementById('part_width_mm')?.value);
      const span = Number(document.getElementById('bending_span_preview_mm')?.value);
      const overlapEnabled = Boolean(document.getElementById('double_wall_overlap_enabled')?.checked);
      const overlapPill = document.getElementById('doubleWallOverlapPill');
      const overlapBox = document.getElementById('doubleWallOverlapSettings');
      const overlapHint = document.getElementById('hcOverlapHint');
      const seamEnabled = Boolean(document.getElementById('resin_staggered_seam_enabled')?.checked);
      const seamPill = document.getElementById('resinStaggeredSeamPill');
      const seamBox = document.getElementById('resinStaggeredSeamSettings');
      const seamHint = document.getElementById('hcStaggeredSeamHint');
      const seamOffsetInput = document.getElementById('resin_staggered_seam_offset_mm');
      if (seamPill) seamPill.classList.toggle('isActive', seamEnabled);
      if (seamBox) seamBox.hidden = !seamEnabled;
      if (seamHint) {{
        seamHint.hidden = !seamEnabled;
        if (seamEnabled) {{
          const sOff = Number(seamOffsetInput?.value);
          if (Number.isFinite(sOff) && sOff > 0 && sOff <= 0.75) {{
            const wNarrow = (2.0 - sOff).toFixed(2);
            const wWide = (2.0 + sOff).toFixed(2);
            const totalStagger = (2.0 * sOff).toFixed(2);
            seamHint.textContent = `方案 3B 已启用：奇偶层树脂接缝交替错开 ${{totalStagger}} mm（水平双壁丝宽 ${{wNarrow}} / ${{wWide}} mm 等面积动态变宽）；纤维保持对称居中、0 悬空、0 新增剪纤。`;
          }} else {{
            seamHint.textContent = '偏缝偏移量需在 0.10–0.70 mm 范围内。';
          }}
        }}
      }}
      const fiberSmoothEnabled = Boolean(document.getElementById('fiber_corner_smoothing_enabled')?.checked);
      const fiberSmoothPill = document.getElementById('fiberCornerSmoothingPill');
      const fiberSmoothBox = document.getElementById('fiberCornerSmoothingSettings');
      const fiberSmoothHint = document.getElementById('hcFiberCornerHint');
      const hOffEl = document.getElementById('fiber_corner_horizontal_outward_offset_mm');
      const dOffEl = document.getElementById('fiber_corner_diagonal_outward_offset_mm');
      const legacyOffEl = document.getElementById('fiber_corner_outward_offset_mm');
      if (legacyOffEl && hOffEl) legacyOffEl.value = hOffEl.value;
      if (fiberSmoothPill) fiberSmoothPill.classList.toggle('isActive', fiberSmoothEnabled);
      if (fiberSmoothBox) fiberSmoothBox.hidden = !fiberSmoothEnabled;
      if (fiberSmoothHint) {{
        const coreSlowdownOn = Boolean(document.getElementById('coreFiberCornerSlowdown')?.checked);
        const coreOuterCompOn = Boolean(document.getElementById('coreFiberCornerOuterArcCompensation')?.checked);
        const statusParts = [
          `外偏圆弧平滑：${{fiberSmoothEnabled ? '开启' : '关闭'}}`,
          `Core 几何保形：${{fiberSmoothEnabled ? '开启' : '关闭'}}`,
          `Core 曲率降速：${{coreSlowdownOn ? '开启' : '关闭'}}`,
          `外圈送丝补偿：${{coreOuterCompOn ? '开启' : '关闭'}}`,
        ].join('｜');
        fiberSmoothHint.hidden = false;
        if (fiberSmoothEnabled) {{
          const reqH = Number(hOffEl?.value);
          const reqD = Number(dOffEl?.value);
          const reqRad = Number(document.getElementById('fiber_corner_radius_mm')?.value);
          const dwOvNow = overlapEnabled ? Number(document.getElementById('double_wall_overlap_mm')?.value) : 0;
          const pitchW = Number.isFinite(dwOvNow) ? (2.0 - dwOvNow) : 2.0;
          const resolvedFiberMeta = window.__hcResolvedFiberParams || null;
          const fiberW = Number.isFinite(Number(resolvedFiberMeta?.fiber_deposited_width_mm))
            ? Number(resolvedFiberMeta.fiber_deposited_width_mm)
            : 1.50;
          const pairClr = Number.isFinite(Number(resolvedFiberMeta?.fiber_pair_clearance_mm))
            ? Number(resolvedFiberMeta.fiber_pair_clearance_mm)
            : 0.10;
          const pairMinTarget = fiberW + pairClr;
          if (Number.isFinite(reqH) && reqH >= 0 && reqH <= 0.65 && Number.isFinite(reqD) && reqD >= 0 && reqD <= 0.65 && Number.isFinite(reqRad) && reqRad >= 1.0 && reqRad <= 8.0) {{
            const hHoriz = Math.min(reqH, Math.max(0, 0.5 * (pitchW - pairMinTarget)), 0.65);
            const pairSpacing = Math.max(0, pitchW - 2.0 * hHoriz);
            const gapNote = pairSpacing >= fiberW - 1e-6
              ? `净间隙 +${{(pairSpacing - fiberW).toFixed(2)}} mm`
              : `重叠 ${{(fiberW - pairSpacing).toFixed(2)}} mm`;
            fiberSmoothHint.textContent = `${{statusParts}} · 水平 ${{hHoriz.toFixed(2)}} / 斜壁 ${{reqD.toFixed(2)}} mm（双壁中心距 ${{pairSpacing.toFixed(2)}} mm，相对 ${{fiberW.toFixed(2)}} mm 纤维带宽 ${{gapNote}}）· R=${{reqRad.toFixed(2)}} mm。`;
          }} else {{
            fiberSmoothHint.textContent = `${{statusParts}} · 水平/斜壁外偏需在 0–0.65 mm、圆弧半径需在 1.0–8.0 mm 范围内。`;
          }}
        }} else {{
          fiberSmoothHint.textContent = statusParts;
        }}
      }}
      const outerAutoFitEl = document.getElementById('outer_frame_overlap_auto_fit');
      const outerOverlapInput = document.getElementById('outer_frame_overlap_mm');
      if (overlapPill) overlapPill.classList.toggle('isActive', overlapEnabled);
      if (overlapBox) overlapBox.hidden = !overlapEnabled;
      const autoFitOn = Boolean(outerAutoFitEl ? outerAutoFitEl.checked : true);
      if (outerOverlapInput) outerOverlapInput.disabled = !overlapEnabled || !autoFitOn;
      if (overlapHint) {{
        overlapHint.hidden = !overlapEnabled;
        if (overlapEnabled) {{
          const baseEdge = Number(document.getElementById('base_cell_size_mm')?.value);
          const wallW = Number(document.getElementById('wall_width_mm')?.value) || 2.0;
          const dwOv = Number(document.getElementById('double_wall_overlap_mm')?.value);
          const outOv = Number(outerOverlapInput?.value);
          const towW = 2.0;
          const pw = Number.isFinite(dwOv) ? (towW - dwOv) : 1.8;
          if (autoFitOn && Number.isFinite(W) && W > 0 && Number.isFinite(baseEdge) && baseEdge > 0 && Number.isFinite(outOv) && pw > 0.5) {{
            const yTgt = (wallW * 0.5 + towW * 0.5) - outOv;
            const estRp = Math.sqrt(3) * baseEdge + 2 * pw;
            const targetSpan = W - 2 * yTgt + pw;
            const nRows = Math.max(1, Math.round(targetSpan / estRp));
            const effEdge = ((targetSpan / nRows) - 2 * pw) / Math.sqrt(3);
            overlapHint.textContent = effEdge > 0.5
              ? `黄金方案 A 已启用：双壁搭接 ${{dwOv.toFixed(2)}} mm（排布距 ${{pw.toFixed(2)}} mm）· 外框搭接 ${{outOv.toFixed(2)}} mm · 等效胞元边长 ${{effEdge.toFixed(2)}} mm（${{nRows * 2}} 条整通路径，0 碎段）。`
              : '当前宽度/搭接组合无法自动适配整行，请增大宽度或减小外框搭接量。';
          }} else if (Number.isFinite(dwOv) && pw > 0.5) {{
            overlapHint.textContent = `双壁搭接已启用（手动边长）：双壁搭接 ${{dwOv.toFixed(2)}} mm（排布距 ${{pw.toFixed(2)}} mm），保持输入边长不变。`;
          }}
        }}
      }}
      let spanNote = '';
      if (Number.isFinite(L) && L > 0 && Number.isFinite(span) && span > 0 && span < L) {{
        const loadX = L * 0.5;
        const leftX = loadX - span * 0.5;
        const rightX = loadX + span * 0.5;
        spanNote = ` 弯曲预览线：加载 x=${{loadX.toFixed(1)}} mm，支撑 x=${{leftX.toFixed(1)}} / ${{rightX.toFixed(1)}} mm。`;
      }} else if (Number.isFinite(L) && L > 0) {{
        spanNote = ' 弯曲跨度需大于 0 且小于零件长度 X，方可在预览中显示加载与支撑线。';
      }}

      if (hcSurfaceHintEl) {{
        if (isPlanar) {{
          hcSurfaceHintEl.textContent = '当前为平面件模式：将按平面蜂窝（planar_stack）预览与导出，可搭配下方「启用连续纤维路径」打印平面含纤维或纯树脂样件。' + spanNote;
        }} else if (tensileMode) {{
          const nx = Number(document.getElementById('wave_count_x')?.value);
          const ny = Number(document.getElementById('wave_count_y')?.value);
          const phasePi = (w) => (((0.5 - w) % 2 + 2) % 2).toFixed(3);
          const parts = [];
          if (xOn && L > 0 && nx > 0) parts.push(`λx=${{(L / nx).toFixed(2)}} mm, φx=${{phasePi(nx)}}π`);
          if (yOn && W > 0 && ny > 0) parts.push(`λy=${{(W / ny).toFixed(2)}} mm, φy=${{phasePi(ny)}}π`);
          hcSurfaceHintEl.textContent = (parts.length ? `中心对称换算：${{parts.join('；')}}（中心正峰、边界 H=0）。` : '') + spanNote;
        }} else {{
          hcSurfaceHintEl.textContent = '手动波长与相位模式（相位单位为 π）。' + spanNote;
        }}
      }}

      const policyEl = document.getElementById('transition_step_policy');
      const stepsEl = document.getElementById('transition_step_count');
      if (restoreAuto && policyEl) policyEl.value = 'auto_to_midplane';
      const maxSteps = hcMaximumTransitionSteps();
      if (policyEl?.value === 'auto_to_midplane' && stepsEl && maxSteps !== null) {{
        stepsEl.value = String(maxSteps);
      }}
      if (hcTransitionHintEl) {{
        if (isPlanar) {{
          hcTransitionHintEl.textContent = '平面件模式按平面层叠（planar_stack）生成，不启用对称层间曲率渐变。';
        }} else {{
          const modeTxt = policyEl?.value === 'manual' ? '手动步数' : '自动对称步数';
          hcTransitionHintEl.textContent = maxSteps !== null
            ? `${{modeTxt}}（按 0.5 mm 参考层高估算上限 ${{maxSteps}} 步；导出时按当前 Core 实际层高重算）。`
            : '请检查厚度与起始曲率层设置。';
        }}
      }}
    }}
    function saveHoneycombState() {{
      hcStateDirty = true;
      window.clearTimeout(hcSaveTimer);
      const state = collectHoneycombStateObj();
      hcSaveTimer = window.setTimeout(() => {{
        fetch('/api/designer-state', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(state),
        }}).catch(() => {{}});
      }}, 260);
    }}
    function appendCurrentCoreParamsToQuery(searchParams) {{
      if (typeof collectPersistentSettings !== 'function') return;
      const core = collectPersistentSettings().core || {{}};
      for (const [k, v] of Object.entries(core)) {{
        if (v === '' || v === null || v === undefined) continue;
        searchParams.set(k, typeof v === 'boolean' ? (v ? 'true' : 'false') : String(v));
      }}
    }}
    function applyHoneycombEstimateResult(data) {{
      if (!data) return;
      const bar = document.getElementById('hcMaterialEstimateBar');
      const volCm3 = Number(data.R?.volume_mm3 || 0) / 1000;
      const rFeedM = Number(data.R?.feed_mm || 0) / 1000;
      const fFeedM = Number(data.F?.feed_mm || 0) / 1000;
      if (hcEstimateEl) {{
        if (bar) bar.classList.remove('isWarn');
        hcEstimateEl.title = '';
        hcEstimateEl.className = 'honeycombEstimateValue';
        hcEstimateEl.textContent = conformalFiberEnabled.checked
          ? `设计预估：树脂 ${{volCm3.toFixed(2)}} cm³（${{rFeedM.toFixed(2)}} m）· 纤维 ${{fFeedM.toFixed(2)}} m`
          : `设计预估：树脂 ${{volCm3.toFixed(2)}} cm³（${{rFeedM.toFixed(2)}} m）· 不含纤维`;
      }}
      if (previewData && previewData.preview_source === 'conformal_design_live_preview') {{
        previewData.material_usage = {{
          source: 'estimate',
          basis: data.basis || 'dynamic_local_layer_thickness_and_fiber_deduction_v2',
          filament_diameter_mm: Number(data.filament_diameter_mm || 1.75),
          resin: {{
            feed_mm: Number(data.R?.feed_mm || 0),
            volume_mm3: Number(data.R?.volume_mm3 || 0),
            path_length_mm: Number(data.R?.path_length_mm || 0),
          }},
          fiber: {{
            feed_mm: Number(data.F?.feed_mm || 0),
            path_length_mm: Number(data.F?.path_length_mm || 0),
          }},
        }};
        updateMaterialUsageKPI(previewData);
      }}
    }}
    async function validateInitialHoneycombState() {{
      const seq = ++hcEstimateSeq;
      if (hcEstimateAbort) {{ try {{ hcEstimateAbort.abort(); }} catch (_) {{}} }}
      hcEstimateAbort = typeof AbortController === 'function' ? new AbortController() : null;
      const params = new URLSearchParams(collectHoneycombDesignerParams());
      params.set('material_fiber_enabled', conformalFiberEnabled.checked ? 'true' : 'false');
      appendCurrentCoreParamsToQuery(params);
      const bar = document.getElementById('hcMaterialEstimateBar');
      try {{
        const res = await fetch('/api/material-estimate?' + params.toString(), hcEstimateAbort ? {{ signal: hcEstimateAbort.signal }} : undefined);
        const data = await res.json();
        if (seq !== hcEstimateSeq) return false;
        if (res.ok && data.ok) {{
          applyHoneycombEstimateResult(data);
          return true;
        }}
        throw new Error(data.error || '计算失败');
      }} catch (err) {{
        if (err && err.name === 'AbortError') return false;
        if (seq !== hcEstimateSeq) return false;
        // 保留用户已保存的界面参数，绝不自动覆盖，仅在预估栏提示当前错误原因。
        if (hcEstimateEl) {{
          if (bar) bar.classList.remove('isWarn');
          hcEstimateEl.title = '';
          hcEstimateEl.className = 'honeycombEstimateValue error';
          hcEstimateEl.textContent = '预估失败：' + err.message;
        }}
        return false;
      }}
    }}
    async function restoreHoneycombState() {{
      try {{
        const res = await fetch('/api/designer-state');
        const data = await res.json();
        if (!hcStateDirty && res.ok && data.ok && data.state) {{
          applyHoneycombStateObj(data.state);
          syncHoneycombControls();
        }}
      }} catch (_) {{}}
      if (!hcStateDirty) {{
        await validateInitialHoneycombState();
      }}
    }}
    function scheduleHoneycombEstimate(delayMs = 480) {{
      if (!hcEstimateEl) return;
      if (delayMs > 0 && !honeycombDisclosure?.open) return;
      window.clearTimeout(hcEstimateTimer);
      hcEstimateTimer = window.setTimeout(async () => {{
        const seq = ++hcEstimateSeq;
        if (hcEstimateAbort) {{ try {{ hcEstimateAbort.abort(); }} catch (_) {{}} }}
        hcEstimateAbort = typeof AbortController === 'function' ? new AbortController() : null;
        const bar = document.getElementById('hcMaterialEstimateBar');
        const params = new URLSearchParams(collectHoneycombDesignerParams());
        params.set('material_fiber_enabled', conformalFiberEnabled.checked ? 'true' : 'false');
        appendCurrentCoreParamsToQuery(params);
        try {{
          const res = await fetch('/api/material-estimate?' + params.toString(), hcEstimateAbort ? {{ signal: hcEstimateAbort.signal }} : undefined);
          const data = await res.json();
          if (seq !== hcEstimateSeq) return;
          if (!res.ok || !data.ok) throw new Error(data.error || '计算失败');
          applyHoneycombEstimateResult(data);
        }} catch (err) {{
          if (err && err.name === 'AbortError') return;
          if (seq !== hcEstimateSeq) return;
          if (bar) bar.classList.remove('isWarn');
          hcEstimateEl.title = '';
          hcEstimateEl.className = 'honeycombEstimateValue error';
          hcEstimateEl.textContent = '预估失败：' + err.message;
        }}
      }}, Math.max(0, Number(delayMs) || 0));
    }}
    async function requestConformalDesignPreview() {{
      const seq = ++hcPreviewSeq;
      if (hcPreviewAbort) {{ try {{ hcPreviewAbort.abort(); }} catch (_) {{}} }}
      hcPreviewAbort = typeof AbortController === 'function' ? new AbortController() : null;
      const btn = document.getElementById('hcPreviewDesignBtn');
      const oldLabel = btn ? btn.textContent : '';
      if (btn) {{ btn.disabled = true; btn.textContent = '生成预览…'; }}
      try {{
        const res = await fetch('/api/conformal-design-preview', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          signal: hcPreviewAbort ? hcPreviewAbort.signal : undefined,
          body: JSON.stringify({{
            params: collectHoneycombDesignerParams(),
            fiber_enabled: conformalFiberEnabled.checked,
            core_params: collectCurrentCoreSettingsObject(),
            defer_estimate: true,
          }}),
        }});
        const data = await res.json();
        if (seq !== hcPreviewSeq) return;
        if (!res.ok || !data.ok) throw new Error(data.error || '设计预览失败');
        previewData = data.preview;
        layersEl.textContent = String(data.summary?.layer_count || previewData.layers?.length || 0);
        outputNameEl.textContent = '蜂窝设计实时预览';
        executedInfillPatternEl.textContent = honeycombDesignLabel();
        updateMaterialUsageKPI(previewData);
        updatePreviewLineWidthValue();
        configureViewer();
        drawPreview();
        if (data.material_estimate) {{
          applyHoneycombEstimateResult(data.material_estimate);
        }} else if (data.material_estimate_deferred) {{
          if (hcEstimateEl) {{
            hcEstimateEl.className = 'honeycombEstimateValue';
            hcEstimateEl.textContent = '设计预估：动态挤出计算中…';
          }}
          scheduleHoneycombEstimate(0);
        }}
        statusEl.className = 'status ok';
        const overlapSummary = data.summary?.double_wall_overlap_enabled
          ? `｜双壁搭接 ${{Number(data.summary.double_wall_overlap_mm || 0).toFixed(2)}} mm，外框搭接 ${{Number(data.summary.actual_outer_frame_overlap_mm || 0).toFixed(2)}} mm，等效边长 ${{Number(data.summary.effective_edge_mm || 0).toFixed(2)}} mm，每层 ${{data.summary.course_count}} 条路径`
          : `｜每层 ${{data.summary?.course_count ?? '-'}} 条路径`;
        const seamSummary = data.summary?.resin_staggered_seam_enabled
          ? `｜3B 奇偶错缝 ±${{Number(data.summary.resin_staggered_seam_offset_mm || 0).toFixed(2)}} mm`
          : '';
        const fiberSmoothInfo = data.summary?.fiber_corner_smoothing;
        if (data.summary?.resolved_fiber_process_params) {{
          window.__hcResolvedFiberParams = data.summary.resolved_fiber_process_params;
          syncHoneycombFormState();
        }}
        let fiberSmoothSummary = '';
        if (data.summary?.fiber_corner_smoothing_enabled && fiberSmoothInfo) {{
          const rMin = Number(fiberSmoothInfo.min_applied_radius_mm || 0).toFixed(2);
          const rMax = Number(fiberSmoothInfo.max_applied_radius_mm || 0).toFixed(2);
          const hEff = Number(fiberSmoothInfo.effective_horizontal_offset_mm || 0).toFixed(2);
          const dEff = Number(fiberSmoothInfo.effective_diagonal_offset_mm || 0).toFixed(2);
          const ovArea = Number(fiberSmoothInfo.fiber_pair_overlap_area_mm2 || 0).toFixed(2);
          const edgeM = fiberSmoothInfo.min_fiber_edge_support_margin_mm;
          const edgeTxt = edgeM === null || edgeM === undefined ? '-' : `${{Number(edgeM) >= 0 ? '+' : ''}}${{Number(edgeM).toFixed(3)}} mm`;
          const spR = fiberSmoothInfo.spatial_curvature_diagnostics?.min_spatial_radius_mm;
          const spTxt = spR ? `，3D Rmin=${{Number(spR).toFixed(2)}} mm` : '';
          const warnCnt = Array.isArray(fiberSmoothInfo.constraint_warnings) ? fiberSmoothInfo.constraint_warnings.length : 0;
          const warnTxt = warnCnt > 0 ? `，⚠ ${{warnCnt}} 项几何约束告警` : '';
          fiberSmoothSummary = `｜纤维圆弧 R=${{rMin}}~${{rMax}} mm（水平 ${{hEff}} / 斜壁 ${{dEff}} mm，双壁重叠 ${{ovArea}} mm²，支撑边距 ${{edgeTxt}}${{spTxt}}${{warnTxt}}）`;
        }}
        statusEl.textContent = '已更新主预览窗格：' + honeycombDesignLabel() + overlapSummary + seamSummary + fiberSmoothSummary + '（可直接左键旋转、滚轮缩放、切换层）。';
      }} catch (err) {{
        if (err && err.name === 'AbortError') return;
        if (seq !== hcPreviewSeq) return;
        statusEl.className = 'status error';
        statusEl.textContent = '蜂窝设计预览失败：' + err.message;
      }} finally {{
        if (btn && seq === hcPreviewSeq) {{
          btn.disabled = false;
          const planarNow = Boolean(document.getElementById('planar_part_enabled')?.checked);
          btn.textContent = planarNow ? '预览当前平面蜂窝' : '预览当前蜂窝曲面';
        }}
      }}
    }}
    function triggerHoneycombJsonDownload(endpoint) {{
      const params = new URLSearchParams(collectHoneycombDesignerParams());
      window.location.href = endpoint + '?' + params.toString();
    }}
    function scheduleLiveDesignPreviewIfActive() {{
      if (previewData?.preview_source !== 'conformal_design_live_preview') return;
      const L = Number(document.getElementById('part_length_mm')?.value);
      const span = Number(document.getElementById('bending_span_preview_mm')?.value);
      if (!Number.isFinite(L) || L <= 0 || !Number.isFinite(span) || span <= 0 || span >= L) return;
      window.clearTimeout(hcLivePreviewTimer);
      hcLivePreviewTimer = window.setTimeout(() => {{
        requestConformalDesignPreview();
      }}, 260);
    }}
    if (hcForm) {{
      syncHoneycombControls();
      restoreHoneycombState();
      hcForm.addEventListener('input', (event) => {{
        if (event.target?.id === 'transition_step_count') {{
          const p = document.getElementById('transition_step_policy');
          if (p) p.value = 'manual';
        }}
        syncHoneycombControls({{ sourceId: event.target?.id || null }});
        saveHoneycombState();
        scheduleHoneycombEstimate();
        if (['bending_span_preview_mm', 'double_wall_overlap_mm', 'outer_frame_overlap_mm', 'resin_staggered_seam_offset_mm', 'fiber_corner_horizontal_outward_offset_mm', 'fiber_corner_diagonal_outward_offset_mm', 'fiber_corner_outward_offset_mm', 'fiber_corner_radius_mm', 'base_cell_size_mm'].includes(event.target?.id)) {{
          scheduleLiveDesignPreviewIfActive();
        }}
      }});
      hcForm.addEventListener('change', (event) => {{
        if (event.target?.id === 'transition_step_count') {{
          const p = document.getElementById('transition_step_policy');
          if (p) p.value = 'manual';
        }}
        syncHoneycombControls({{ sourceId: event.target?.id || null }});
        saveHoneycombState();
        scheduleHoneycombEstimate();
        if (event.target?.id === 'double_wall_overlap_enabled' || event.target?.id === 'resin_staggered_seam_enabled' || event.target?.id === 'fiber_corner_smoothing_enabled') {{
          requestConformalDesignPreview();
        }} else if (['planar_part_enabled', 'curvature_x_enabled', 'curvature_y_enabled', 'bending_span_preview_mm', 'continuous_course_phase', 'double_wall_overlap_mm', 'outer_frame_overlap_mm', 'outer_frame_overlap_auto_fit', 'resin_staggered_seam_offset_mm', 'fiber_corner_horizontal_outward_offset_mm', 'fiber_corner_diagonal_outward_offset_mm', 'fiber_corner_outward_offset_mm', 'fiber_corner_radius_mm'].includes(event.target?.id)) {{
          scheduleLiveDesignPreviewIfActive();
        }}
      }});
    }}
    if (honeycombDisclosure) {{
      honeycombDisclosure.addEventListener('toggle', () => {{
        if (honeycombDisclosure.open) scheduleHoneycombEstimate();
      }});
    }}
    conformalFiberEnabled.addEventListener('change', () => scheduleHoneycombEstimate());
    document.getElementById('coreFiberCornerSlowdown')?.addEventListener('change', () => syncHoneycombControls());
    document.getElementById('coreFiberCornerOuterArcCompensation')?.addEventListener('change', () => syncHoneycombControls());
    document.getElementById('restoreAutomaticTransition')?.addEventListener('click', () => {{
      syncHoneycombControls({{ restoreAuto: true }});
      saveHoneycombState();
      scheduleHoneycombEstimate();
    }});
    document.getElementById('applyTensilePreset')?.addEventListener('click', () => {{
      const planarEl = document.getElementById('planar_part_enabled');
      if (planarEl) planarEl.checked = false;
      hcLastCurvatureAxes = {{ x: true, y: true }};
      document.getElementById('surface_parameter_mode').value = 'tensile_centered_wave_count';
      document.getElementById('curvature_x_enabled').checked = true;
      document.getElementById('curvature_y_enabled').checked = true;
      document.getElementById('amplitude_mm').value = '1.5';
      document.getElementById('wave_count_x').value = '2.5';
      document.getElementById('wave_count_y').value = '0.5';
      syncHoneycombControls();
      saveHoneycombState();
      scheduleHoneycombEstimate();
      scheduleLiveDesignPreviewIfActive();
    }});
    document.getElementById('hcPreviewDesignBtn')?.addEventListener('click', requestConformalDesignPreview);
    document.getElementById('hcExportConformalJson')?.addEventListener('click', () => triggerHoneycombJsonDownload('/api/export-conformal-lattice-config'));
    document.getElementById('hcExportPlanarJson')?.addEventListener('click', () => triggerHoneycombJsonDownload('/api/export-planar-lattice-config'));
    document.getElementById('hcExportSolidJson')?.addEventListener('click', () => triggerHoneycombJsonDownload('/api/export-solid-double-sine-config'));
    document.getElementById('hcResetDefaults')?.addEventListener('click', () => {{
      applyHoneycombStateObj(hcDefaults);
      syncHoneycombControls({{ restoreAuto: true }});
      saveHoneycombState();
      scheduleHoneycombEstimate();
    }});
    if (clearConformalSpecButton) {{
      clearConformalSpecButton.addEventListener('click', () => {{
        selectedConformalSpec = null;
        selectedSolidExperiment = false;
        clearConformalSpecButton.hidden = true;
        const fiberFieldset = document.getElementById('honeycombFiberStrategy');
        if (fiberFieldset) fiberFieldset.hidden = false;
        if (conformalDebugExportButton) conformalDebugExportButton.hidden = false;
        conformalSpecResult.className = 'surfaceCollisionResult';
        conformalSpecResult.textContent = '';
        statusEl.className = 'status';
        statusEl.textContent = '已切回右侧「蜂窝共形设计」参数。';
      }});
    }}

    function syncFullViewportLayout() {{
      requestAnimationFrame(() => drawPreview());
    }}
    window.addEventListener('resize', syncFullViewportLayout);
    if (document.fonts && document.fonts.ready) {{
      document.fonts.ready.then(syncFullViewportLayout);
    }}
    syncFullViewportLayout();
  </script>
</body>
</html>"""
