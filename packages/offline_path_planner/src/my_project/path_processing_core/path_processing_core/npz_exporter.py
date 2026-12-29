"""
gcode_planner 的 npz 导出器（分片）.

- 解析后的指令 + 插值采样点，输出 npz 分片（二进制列存），与 RSI/uart 消费逻辑对齐。
- 事件来自 ToolChangeCommand、指定的 MCommand，以及 G92 重置挤出（ResetECommand）。
- 事件行复用事件发生前的上一帧位姿（保持不动），event_flag=1。
"""

from __future__ import annotations

from .cut_sync import cut_sync_payload, sync_payload

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import List, Mapping, Optional
import io
import os
import struct
import time
import json
import re
import math
import zlib

from .types import (
    ParsedCommandList,
    MoveCommand,
    GlobalCurveCommand,
    ToolChangeCommand,
    MCommand,
    ResetECommand,
    ExtrudeWait,
    Position,
)
from .bspline_approximation import GlobalSplinePlanner
from .polynomial_interpolator import (
    sample_global_curve_columns,
    sample_global_curve_iter,
)
_DEFAULT_SAMPLE_GLOBAL_CURVE_ITER = sample_global_curve_iter
from .rsi_timing import RsiTimingAccumulator
from .resin_coasting import ResinCoasting, validate_coasting_distance
from .fiber_corner_extrusion import (
    active_corner_speed_slowdown,
    active_fiber_corner_config,
    parse_fiber_corner_config,
)
from .z_safety import validate_z_safety_arrays, validate_z_safety_npz


def _command_print_max_z(cmd) -> Optional[float]:
    """Return the maximum raw Z of a spatial PRINT/PRINT_FIT command, or None."""
    if isinstance(cmd, MoveCommand):
        if cmd.is_pure_state_change or cmd.type not in ("PRINT", "PRINT_FIT"):
            return None
        return max(float(cmd.start_pos.z), float(cmd.pos.z))
    if isinstance(cmd, GlobalCurveCommand):
        if cmd.type not in ("PRINT", "PRINT_FIT"):
            return None
        zs = [float(cmd.start_pos.z)]
        zs.extend(float(cp.z) for cp in cmd.control_points)
        return max(zs)
    return None


def _compute_post_cut_tool_change_safe_lift(
    start_z: float,
    printed_max_ref_z: Optional[float],
    resin_z_offset: float,
    tool_offset_z: float,
    safe_lift_mm: float,
) -> float:
    """Compute extra Z lift when switching fiber -> resin directly after CUT.

    Preserves the CUT high pose without stacking a redundant second lift when it
    already clears the highest printed surface by ``safe_lift_mm`` for both the
    departing fiber head and incoming resin head, while topping up the exact
    shortfall on curved valleys, smaller ``cut_lift_mm``, or negative Z offsets.
    """
    safe_lift = max(0.0, float(safe_lift_mm))
    ref_max_z = (
        float(start_z) - float(tool_offset_z)
        if printed_max_ref_z is None
        else float(printed_max_ref_z) + float(resin_z_offset)
    )
    target_z = max(
        float(start_z),
        ref_max_z + safe_lift,
        ref_max_z + float(tool_offset_z) + safe_lift,
    )
    return max(0.0, target_z - float(start_z))


@dataclass(slots=True)
class CsvRow:
    seq: int
    x: float
    y: float
    z: float
    a: float
    b: float
    c: float
    e: float
    tool_id: int
    move_type: str
    src_line: str
    event_flag: int
    event_type: str
    payload: str
    trigger_seq: Optional[int]
    layer_index: int = 0
    total_layers: int = 0
    preview_layer_index: int = 0
    path_id: int = 0
    path_end_flag: int = 0
    planned_time_s: float = 0.0
    # Optional local-injection markers.  These are metadata only and do not
    # participate in trajectory generation or RSI timing.
    injection_block_id: int = -1
    injection_role: int = 0


def _cut_lift_end_position(
    hold_row: CsvRow,
    lift_mm: float,
    *,
    align_flat_reference: bool,
) -> Position:
    """Lift at fixed X/Y while the fiber pose returns to the flat reference."""

    return Position(
        hold_row.x,
        hold_row.y,
        hold_row.z + lift_mm,
        0.0 if align_flat_reference else hold_row.a,
        0.0 if align_flat_reference else hold_row.b,
        0.0 if align_flat_reference else hold_row.c,
    )


@dataclass
class _PendingEvent:
    event_type: str
    payload: str
    src_line: int
    tool_id: int


def _validated_direct_tool_offset(
    parsed_commands: ParsedCommandList,
    tool_offset,
    *,
    print_job_manifest: Mapping[str, object] | None = None,
    material_stages_manifest: Mapping[str, object] | None = None,
) -> tuple[float, float, float]:
    try:
        offset = tuple(float(value) for value in tool_offset)
    except (TypeError, ValueError) as exc:
        raise ValueError("tool_offset must contain three finite XYZ values") from exc
    if len(offset) != 3 or not all(math.isfinite(value) for value in offset):
        raise ValueError("tool_offset must contain three finite XYZ values")
    if not any(abs(value) > 1e-12 for value in offset):
        return offset

    is_conformal_job = bool(
        print_job_manifest is not None
        and str(print_job_manifest.get("job_kind", "")) == "conformal_honeycomb"
    )
    has_surface_orientation = False
    for command in parsed_commands:
        poses = [getattr(command, "start_pos", None), getattr(command, "pos", None)]
        poses.extend(getattr(command, "control_points", ()) or ())
        if any(
            pose is not None
            and any(
                abs(float(getattr(pose, axis, 0.0))) > 1e-12
                for axis in ("a", "b", "c")
            )
            for pose in poses
        ):
            has_surface_orientation = True
            break
    if is_conformal_job or has_surface_orientation:
        raise ValueError(
            "direct tool_offset export is disabled for conformal/XYZABC paths; "
            "export a zero-offset base NPZ and apply the calibrated offset with "
            "path_processing_core.local_injector.inject_npz()"
        )
    return offset


# Firmware CUT physical sequence duration (seconds): K1 descent 7.0,
# MOS pulse1 1.0, rebound 0.3, MOS pulse2 1.0, K2 rise ~2.0.
_CUT_FIRMWARE_TIME_S = 11.3

_PARALLEL_ZIP_THRESHOLD_BYTES = 1_000_000
_ZIP_DEFAULT_DOS_DATE = 0x0021  # 1980-01-01 (matches NumPy zipfile_factory)
_ZIP_DEFAULT_DOS_TIME = 0x0000
_ZIP64_LIMIT = 0xFFFFFFFF


def _serialize_and_compress_npy_member(
    item: tuple[str, object],
    compresslevel: int,
) -> tuple[bytes, int, int, bytes]:
    import numpy as np

    key, value = item
    array = np.asanyarray(value)
    buf = io.BytesIO()
    np.lib.format.write_array(buf, array, allow_pickle=False)
    raw = buf.getvalue()
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    compressor = zlib.compressobj(
        level=compresslevel,
        method=zlib.DEFLATED,
        wbits=-15,
    )
    compressed = compressor.compress(raw) + compressor.flush()
    return f"{key}.npy".encode("utf-8"), len(raw), crc, compressed


def _save_npz_compressed_fast(
    file,
    arrays: Mapping[str, object],
    *,
    compresslevel: int = 1,
    max_workers: int | None = None,
) -> None:
    """Write a deterministic, standard ZIP/NPZ archive using parallel stdlib zlib.

    Every member is an exact ``np.lib.format`` ``.npy`` stream compressed with
    standard raw DEFLATE and fixed DOS timestamps (1980-01-01 00:00:00), so
    ``np.load(..., allow_pickle=False)`` and ``zipfile.ZipFile`` read it
    identically to ``np.savez_compressed`` while scaling across CPU cores.
    """
    import numpy as np

    items = list(arrays.items())
    total_bytes = sum(
        int(np.asanyarray(value).nbytes) for _, value in items
    )
    worker_budget = (
        max_workers
        if max_workers is not None
        else min(12, max(1, os.cpu_count() or 1))
    )
    use_threads = (
        total_bytes >= _PARALLEL_ZIP_THRESHOLD_BYTES
        and len(items) > 1
        and worker_budget > 1
    )
    if use_threads:
        with ThreadPoolExecutor(max_workers=min(worker_budget, len(items))) as pool:
            entries = list(
                pool.map(
                    lambda item: _serialize_and_compress_npy_member(
                        item, compresslevel
                    ),
                    items,
                )
            )
    else:
        entries = [
            _serialize_and_compress_npy_member(item, compresslevel)
            for item in items
        ]

    owns_handle = isinstance(file, (str, os.PathLike))
    handle = open(file, "wb") if owns_handle else file
    try:
        central: list[tuple[bytes, int, int, int, int]] = []
        offset = 0
        for name_b, raw_len, crc, cdata in entries:
            comp_len = len(cdata)
            need_zip64_local = (
                raw_len >= _ZIP64_LIMIT or comp_len >= _ZIP64_LIMIT
            )
            if need_zip64_local:
                lf_comp = _ZIP64_LIMIT
                lf_raw = _ZIP64_LIMIT
                extra = struct.pack("<HHQQ", 0x0001, 16, raw_len, comp_len)
                version_needed = 45
            else:
                lf_comp = comp_len
                lf_raw = raw_len
                extra = b""
                version_needed = 20
            local_header = struct.pack(
                "<IHHHHHIIIHH",
                0x04034B50,
                version_needed,
                0,
                8,
                _ZIP_DEFAULT_DOS_TIME,
                _ZIP_DEFAULT_DOS_DATE,
                crc,
                lf_comp,
                lf_raw,
                len(name_b),
                len(extra),
            )
            handle.write(local_header)
            handle.write(name_b)
            if extra:
                handle.write(extra)
            handle.write(cdata)
            central.append((name_b, raw_len, comp_len, crc, offset))
            offset += len(local_header) + len(name_b) + len(extra) + comp_len

        cd_offset = offset
        cd_size = 0
        for name_b, raw_len, comp_len, crc, loc_off in central:
            extra_values: list[int] = []
            cf_raw = raw_len
            cf_comp = comp_len
            cf_off = loc_off
            if raw_len >= _ZIP64_LIMIT:
                cf_raw = _ZIP64_LIMIT
                extra_values.append(raw_len)
            if comp_len >= _ZIP64_LIMIT:
                cf_comp = _ZIP64_LIMIT
                extra_values.append(comp_len)
            if loc_off >= _ZIP64_LIMIT:
                cf_off = _ZIP64_LIMIT
                extra_values.append(loc_off)
            if extra_values:
                extra = struct.pack(
                    "<HH" + "Q" * len(extra_values),
                    0x0001,
                    8 * len(extra_values),
                    *extra_values,
                )
                version_needed = 45
            else:
                extra = b""
                version_needed = 20
            central_header = struct.pack(
                "<IHHHHHHIIIHHHHHII",
                0x02014B50,
                version_needed,
                version_needed,
                0,
                8,
                _ZIP_DEFAULT_DOS_TIME,
                _ZIP_DEFAULT_DOS_DATE,
                crc,
                cf_comp,
                cf_raw,
                len(name_b),
                len(extra),
                0,
                0,
                0,
                0,
                cf_off,
            )
            handle.write(central_header)
            handle.write(name_b)
            if extra:
                handle.write(extra)
            cd_size += len(central_header) + len(name_b) + len(extra)

        entry_count = len(central)
        need_zip64_eocd = (
            entry_count >= 0xFFFF
            or cd_size >= _ZIP64_LIMIT
            or cd_offset >= _ZIP64_LIMIT
        )
        if need_zip64_eocd:
            zip64_eocd_offset = cd_offset + cd_size
            zip64_eocd = struct.pack(
                "<IQHHIIQQQQ",
                0x06064B50,
                44,
                45,
                45,
                0,
                0,
                entry_count,
                entry_count,
                cd_size,
                cd_offset,
            )
            zip64_locator = struct.pack(
                "<IIQI",
                0x07064B50,
                0,
                zip64_eocd_offset,
                1,
            )
            handle.write(zip64_eocd)
            handle.write(zip64_locator)
            eocd_entries = min(entry_count, 0xFFFF)
            eocd_cd_size = min(cd_size, _ZIP64_LIMIT)
            eocd_cd_offset = min(cd_offset, _ZIP64_LIMIT)
        else:
            eocd_entries = entry_count
            eocd_cd_size = cd_size
            eocd_cd_offset = cd_offset

        eocd = struct.pack(
            "<IHHHHIIH",
            0x06054B50,
            0,
            0,
            eocd_entries,
            eocd_entries,
            eocd_cd_size,
            eocd_cd_offset,
            0,
        )
        handle.write(eocd)
    finally:
        if owns_handle:
            handle.close()


def export_npz(
    parsed_commands: ParsedCommandList,
    output_path: str,
    dt: float = 0.004,
    chunk_size: int = 100000,
    corner_angle_deg: float = 10.0,
    corner_retreat_ratio: float = 0.2,
    density: int = 0,
    degree: int = 3,
    max_fit_points_per_segment: int = 20000,
    default_feed_mm_s: float = 10.0,
    max_angular_speed_deg_s: float | None = None,
    export_sleep_ms: int = 0,
    export_yield_every: int = 0,
    split_by_layer_type: bool = False,
    plot_layer_xy: bool = False,
    plot_stride: int = 5,
    tool_offset: tuple = (0.0, 0.0, 0.0),
    progress_callback=None,
    enable_extrude_wait: bool = False,
    enable_travel_extrude_overlap: bool = True,
    resin_z_print_compensation_mm: float = 0.0,
    initial_tool_id: int = 2,
    tool_change_safe_lift_mm: float = 20.0,
    cut_lift_mm: float = 20.0,
    cut_retract_ratio: float = 0.5,
    cut_retract_delay_s: float = 0.5,
    cut_travel_delay_s: float = 1.0,
    fiber_retract_length_mm: float | None = None,
    external_npz_cut_absolute_e: bool = False,
    preserve_source_e_profile: bool = False,
    collect_detailed_timing: bool = False,
    print_job_manifest: Mapping[str, object] | None = None,
    material_stages_manifest: Mapping[str, object] | None = None,
    resin_coast_distance_mm: float = 0.0,
    resin_layer_last_coast_distance_mm: float | None = None,
    fiber_corner_compensation=None,
    fiber_corner_slowdown=None,
    pva_corner_slowdown=None,
    _compress_npz: bool = True,
    _timing_target_layer: int | None = None,
    _initial_printed_max_z: float | None = None,
    _initial_at_cut_lifted: bool = False,
    _validate_z_safety: bool = True,
) -> dict:
    """
    导出 npz（分片）.

    - 按 4ms 采样（要求上游或本函数已将运动转换为 GlobalCurveCommand）。
    - 事件对齐：事件指令出现后，标记落在随后的第一个采样点行。
    - 速度规划由 sample_global_curve 内部的七阶多项式完成，此处不做额外处理。
    返回耗时统计字典（秒），用于 CLI 打印。
    """
    resin_coast_distance_mm = validate_coasting_distance(resin_coast_distance_mm)
    cut_retract_ratio = float(cut_retract_ratio)
    if not math.isfinite(cut_retract_ratio) or cut_retract_ratio < 0.0:
        raise ValueError("cut_retract_ratio must be finite and >= 0")
    resin_layer_last_coast_distance_mm = (
        resin_coast_distance_mm
        if resin_layer_last_coast_distance_mm is None
        else validate_coasting_distance(resin_layer_last_coast_distance_mm)
    )
    parsed_fiber_corner_comp = parse_fiber_corner_config(fiber_corner_compensation)
    active_fiber_corner_comp = active_fiber_corner_config(parsed_fiber_corner_comp)
    active_fiber_corner_slowdown = active_corner_speed_slowdown(fiber_corner_slowdown)
    active_pva_corner_slowdown = active_corner_speed_slowdown(pva_corner_slowdown)
    soluble_support_layer_set: set[int] = set()
    if isinstance(material_stages_manifest, Mapping):
        raw_sol_layers = material_stages_manifest.get("soluble_support_layers")
        if isinstance(raw_sol_layers, (list, tuple, set)):
            for l_val in raw_sol_layers:
                try:
                    soluble_support_layer_set.add(int(l_val))
                except (TypeError, ValueError):
                    pass
    coasting_e_offsets: dict[int, float] = {}
    tool_offset = _validated_direct_tool_offset(
        parsed_commands,
        tool_offset,
        print_job_manifest=print_job_manifest,
    )
    t_total_start = time.perf_counter()
    timing = RsiTimingAccumulator(dt)
    target_layer_category_rows = (
        {"print": 0, "travel": 0, "wait": 0, "cut": 0}
        if _timing_target_layer is not None
        else None
    )
    target_layer_first_traj_category: Optional[str] = None
    target_layer_events: list[tuple[str, str, int]] | None = (
        [] if _timing_target_layer is not None else None
    )
    timings = {
        "total_s": 0.0,
        "fit_s": 0.0,
        "fit_gen_points_s": 0.0,
        "fit_density_s": 0.0,
        "fit_prepare_data_s": 0.0,
        "fit_param_s": 0.0,
        "fit_knot_s": 0.0,
        "fit_lsq_s": 0.0,
        "fit_post_ctrl_s": 0.0,
        "fit_lsq_basis_build_s": 0.0,
        "fit_lsq_qk_build_s": 0.0,
        "fit_lsq_normal_mat_s": 0.0,
        "fit_lsq_solve_s": 0.0,
        "fit_lsq_total_s": 0.0,
        "sample_s": 0.0,
        "sample_arc_map_s": 0.0,
        "sample_lookup_s": 0.0,
        "sample_deboor_s": 0.0,
        "sample_pose_s": 0.0,
        "sample_extrude_s": 0.0,
        "write_s": 0.0,
        "manifest_s": 0.0,
        "plot_s": 0.0,
        "rows": 0,
        "parts": 0,
        "detailed_sampling_timing": bool(collect_detailed_timing),
    }

    last_pose_map = {}
    current_tool = int(initial_tool_id)  # 1=纤维(T0), 2=树脂(T1)
    seq = 0
    planner = GlobalSplinePlanner()

    buffer: List[MoveCommand] = []
    current_type: Optional[str] = None
    current_layer: Optional[int] = None
    current_subtype: Optional[str] = None
    current_source_path_id: Optional[str] = None
    last_pose: Optional[CsvRow] = None
    last_feedrate_mm_min: Optional[float] = None
    resin_z_offset: float = 0.0
    # The tool-change event is a handshake row, not a Cartesian destination.
    # Keep the lifted event pose until the first post-change motion and turn
    # that motion into one continuous bridge to the target tool's path pose.
    pending_tool_change_bridge = None
    short_travel_min_ramp_s = 0.08

    def _command_layer(cmd) -> int:
        try:
            return max(0, int(getattr(cmd, "layer", 0) or 0))
        except (TypeError, ValueError):
            return 0

    total_layers = (
        max((_command_layer(cmd) for cmd in parsed_commands), default=0) + 1
        if parsed_commands else 0
    )

    # 预先定义 vocab，确保分片一致
    import numpy as np
    static_job_fields = {}
    if print_job_manifest is not None:
        if not isinstance(print_job_manifest, Mapping):
            raise ValueError("print_job_manifest must be an object")
        static_job_fields["print_job_manifest"] = np.asarray(
            json.dumps(
                dict(print_job_manifest),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
            dtype="U",
        )
    move_type_map = {
        "TRAVEL": 0,
        "PRINT": 1,
        "TRAVEL_FIT": 2,
        "PRINT_FIT": 3,
        "EVENT": 4,
    }
    event_type_map = {
        "": 0,
        "heat_cf": 1,
        "heat_resin": 2,
        "fan_cf": 3,
        "fan_resin": 4,
        "extrude_reset": 5,
        "tool_change_cf": 6,
        "tool_change_resin": 7,
        "cut": 8,
        "extrude_sync": 9,
        "pause_material_change": 10,
    }
    injection_role_map = {
        "none": 0,
        "tool_change_pre": 1,
        "tool_change_event": 2,
        "tool_change_post": 3,
        "cut_event": 4,
        "cut_action": 5,
        "cut_post": 6,
        "post_anchor": 7,
        "resin_z_compensation": 8,
        "tool_change_bridge": 9,
        "resin_layer_end_wipe": 12,
        "fiber_lead_in_arc": 13,
    }
    move_type_keys = np.array(list(move_type_map.keys()), dtype="S32")
    move_type_vals = np.array(list(move_type_map.values()), dtype=np.uint8)
    event_type_keys = np.array(list(event_type_map.keys()), dtype="S32")
    event_type_vals = np.array(list(event_type_map.values()), dtype=np.uint8)
    injection_role_keys = np.array(list(injection_role_map.keys()), dtype="S32")
    injection_role_vals = np.array(list(injection_role_map.values()), dtype=np.uint8)

    # Build the complete block catalog before any writer can flush.  The
    # sampled row markers then remain valid even when export is split into
    # multiple NPZ parts.
    injection_blocks = [{
        "id": 1,
        "kind": "resin_z_compensation",
        "command_index": None,
        "source_line": -1,
        "layer": 0,
        "subtype": "TRAVEL",
        "roles": ["resin_z_compensation", "post_anchor"],
        "anchor": "before_first_effective_print_path",
        "injectable_parameters": ["resin_z_print_compensation_mm"],
    }]
    injection_block_by_command_index = {}
    scan_tool = int(initial_tool_id)
    scan_printed_max_z: Optional[float] = (
        None if _initial_printed_max_z is None else float(_initial_printed_max_z)
    )
    scan_at_cut_lifted = bool(_initial_at_cut_lifted)
    for command_index, command in enumerate(parsed_commands):
        if isinstance(command, ToolChangeCommand):
            mapped_tool = _map_gcode_tool(command.tool)
            if mapped_tool != scan_tool:
                block_id = len(injection_blocks) + 1
                after_fiber_cut = (
                    scan_tool == 1 and mapped_tool == 2 and scan_at_cut_lifted
                )
                block_entry = {
                    "id": block_id,
                    "kind": "tool_change",
                    "command_index": command_index,
                    "source_line": int(command.line or -1),
                    "layer": _command_layer(command),
                    "subtype": str(getattr(command, "subtype", "UNKNOWN") or "UNKNOWN"),
                    "from_tool": scan_tool,
                    "to_tool": mapped_tool,
                    "roles": [
                        "tool_change_pre",
                        "tool_change_event",
                        "tool_change_bridge",
                        "tool_change_post",
                        "post_anchor",
                    ],
                    "injectable_parameters": [
                        "tool_offset",
                        "tool_change_safe_lift_mm",
                    ],
                }
                if after_fiber_cut:
                    block_entry["after_fiber_cut"] = True
                    if scan_printed_max_z is not None:
                        block_entry["printed_max_ref_z"] = float(scan_printed_max_z)
                injection_blocks.append(block_entry)
                injection_block_by_command_index[command_index] = block_id
                scan_tool = mapped_tool
                scan_at_cut_lifted = False
            continue
        if isinstance(command, MCommand) and command.code.upper() == "CUT":
            if _mcommand_to_event(command, scan_tool) is not None:
                block_id = len(injection_blocks) + 1
                injection_blocks.append({
                    "id": block_id,
                    "kind": "cut",
                    "command_index": command_index,
                    "source_line": int(command.line or -1),
                    "layer": _command_layer(command),
                    "subtype": str(getattr(command, "subtype", "UNKNOWN") or "UNKNOWN"),
                    "tool_id": scan_tool,
                    "roles": ["cut_event", "cut_action", "cut_post", "post_anchor"],
                    "injectable_parameters": [
                        "cut_lift_mm",
                        "cut_retract_ratio",
                        "cut_retract_delay_s", "cut_travel_delay_s",
                    ],
                })
                injection_block_by_command_index[command_index] = block_id
                if scan_tool == 1:
                    scan_at_cut_lifted = True
            continue
        cmd_print_z = _command_print_max_z(command)
        if cmd_print_z is not None:
            scan_printed_max_z = (
                cmd_print_z
                if scan_printed_max_z is None
                else max(scan_printed_max_z, cmd_print_z)
            )
            scan_at_cut_lifted = False
        elif (
            (isinstance(command, MoveCommand) and not command.is_pure_state_change)
            or isinstance(command, GlobalCurveCommand)
        ):
            scan_at_cut_lifted = False

    zero_machine_calibration = (
        all(abs(float(value)) <= 1e-12 for value in tool_offset)
        and abs(float(resin_z_print_compensation_mm)) <= 1e-12
    )
    core_injection_manifest = {
        "format": (
            "core_npz_local_injection_v2"
            if zero_machine_calibration
            else "core_npz_local_injection_v1"
        ),
        "schema_version": 2 if zero_machine_calibration else 1,
        "description": (
            "Embedded local-injection catalog. Row markers are metadata only; "
            "they do not change motion, E, seq, or RSI timing."
        ),
        "sample_period_s": float(dt),
        "replacement_policy": "atomic_region_rebuild_same_npz_path",
        "base_parameters": {
            "tool_offset": [float(v) for v in tool_offset],
            "resin_z_print_compensation_mm": float(resin_z_print_compensation_mm),
            "tool_change_safe_lift_mm": float(tool_change_safe_lift_mm),
            "cut_lift_mm": float(cut_lift_mm),
            "cut_retract_ratio": float(cut_retract_ratio),
            "cut_retract_delay_s": float(cut_retract_delay_s),
            "cut_travel_delay_s": float(cut_travel_delay_s),
            "cut_sync_version": 1,
            "fiber_retract_length_mm": (
                None if fiber_retract_length_mm is None else float(fiber_retract_length_mm)
            ),
            "resin_coast_distance_mm": float(resin_coast_distance_mm),
            "resin_layer_last_coast_distance_mm": float(resin_layer_last_coast_distance_mm),
            "default_feed_mm_s": float(default_feed_mm_s),
            **(
                {
                    "fiber_corner_compensation": active_fiber_corner_comp.to_dict(),
                    "outer_arc_compensation_resin_deduction_mode": "not_deducted_uncalibrated",
                }
                if active_fiber_corner_comp is not None
                else {}
            ),
            **(
                {"fiber_corner_slowdown": active_fiber_corner_slowdown.to_dict()}
                if active_fiber_corner_slowdown is not None
                else {}
            ),
        },
        "overrideable_parameters": [
            "tool_offset",
            "resin_z_print_compensation_mm",
            "tool_change_safe_lift_mm",
            "cut_lift_mm",
            "cut_retract_ratio",
            "cut_retract_delay_s", "cut_travel_delay_s",
        ],
        "row_marker_fields": {
            "block_id": "core_injection_block_id",
            "role": "core_injection_role",
            "role_vocab_keys": "core_injection_role_vocab_keys",
            "role_vocab_vals": "core_injection_role_vocab_vals",
        },
        "global_transform_rules": [
            {
                "parameter": "tool_offset",
                "selection": "tool_id == 1",
                "operation": "translate_xyz_by_delta_from_base",
                "exclude_role": "tool_change_pre",
            },
            {
                "parameter": "resin_z_print_compensation_mm",
                "selection": "all trajectory rows after resin_z_compensation anchor",
                "operation": "translate_z_by_delta_from_base",
                "exclude_role": "resin_z_compensation",
            },
        ],
        "blocks": injection_blocks,
    }
    if zero_machine_calibration:
        core_injection_manifest.update({
            "offset_kind": "command_compensation",
            "offset_frame": "calibrated_flat_print_reference",
            "abc_convention": "KUKA_AZ_BY_CX",
            "abc_semantics": "relative_to_calibrated_flat_printing_pose",
            "offset_application": "per_sample_pose_rotated",
            "injection_state": "base",
            "calibration_id": None,
            "injected_at": None,
        })
    if material_stages_manifest is not None:
        if not isinstance(material_stages_manifest, Mapping):
            raise ValueError("material_stages_manifest must be an object")
        core_injection_manifest["material_stages_manifest"] = dict(material_stages_manifest)
    core_injection_manifest_json = json.dumps(
        core_injection_manifest,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    def _sanitize(s: str) -> str:
        out = []
        for ch in s.strip():
            if ch.isalnum():
                out.append(ch)
            elif ch in (" ", "-", "_"):
                out.append("_" if ch == " " else ch)
            elif ch == "/":
                out.append("-")
        return "".join(out) or "UNKNOWN"

    def _normalize_subtype(s: str) -> str:
        return "TRAVEL" if (not s or s == "UNKNOWN") else s

    base, ext = os.path.splitext(output_path)
    base_no_ext = base if ext.lower() == ".npz" else output_path
    base_dir = os.path.dirname(base_no_ext)
    base_name = os.path.basename(base_no_ext)
    base_name = re.sub(r"_layer_\\d{4}$", "", base_name)
    if base_dir and os.path.basename(os.path.normpath(base_dir)) == base_name:
        base_root = base_dir
    else:
        base_root = os.path.join(base_dir, base_name) if base_dir else base_name
    timing_sidecar_path = (
        os.path.join(base_root, f"{base_name}_timing.json")
        if split_by_layer_type else f"{base_no_ext}.timing.json"
    )

    class _Writer:
        _ROW_COL_KEYS = (
            "seq", "x", "y", "z", "a", "b", "c", "e",
            "tool_id", "move_type", "src_line", "event_flag", "event_type",
            "payload", "trigger_seq", "layer_index", "total_layers",
            "preview_layer_index", "path_id", "path_end_flag",
            "planned_time_s", "core_injection_block_id", "core_injection_role",
        )

        def __init__(self, base_path: str):
            self.base_path = base_path
            self.part = 0
            self.wrote_any = False
            self._chunks: list[dict[str, np.ndarray]] = []
            self._pending_rows: List[CsvRow] = []
            self._row_count: int = 0
            # Track the latest buffered row per path in O(1), whether in
            # ``_pending_rows`` or inside a columnar ``_chunks`` entry.
            self._last_row_ref_by_path: dict[int, tuple[bool, int, int]] = {}
            self.last_seq: Optional[int] = None

        def _clear_path_end(self, path_id: int) -> None:
            ref = self._last_row_ref_by_path.get(path_id)
            if ref is None:
                return
            is_pending, container_idx, offset = ref
            if is_pending:
                self._pending_rows[container_idx].path_end_flag = 0
            else:
                self._chunks[container_idx]["path_end_flag"][offset] = 0

        def _promote_pending_rows(self) -> None:
            if not self._pending_rows:
                return
            chunk = self._pending_rows
            self._pending_rows = []
            chunk_idx = len(self._chunks)
            cols = {
                "seq": np.array([r.seq for r in chunk], dtype=np.uint32),
                "x": np.array([r.x for r in chunk], dtype=np.float32),
                "y": np.array([r.y for r in chunk], dtype=np.float32),
                "z": np.array([r.z for r in chunk], dtype=np.float32),
                "a": np.array([r.a for r in chunk], dtype=np.float32),
                "b": np.array([r.b for r in chunk], dtype=np.float32),
                "c": np.array([r.c for r in chunk], dtype=np.float32),
                "e": np.array([r.e for r in chunk], dtype=np.float32),
                "tool_id": np.array([r.tool_id for r in chunk], dtype=np.uint8),
                "move_type": np.array(
                    [move_type_map.get(r.move_type, 255) for r in chunk],
                    dtype=np.uint8,
                ),
                "src_line": np.array([r.src_line for r in chunk], dtype="S32"),
                "event_flag": np.array([r.event_flag for r in chunk], dtype=np.uint8),
                "event_type": np.array(
                    [event_type_map.get(r.event_type, 255) for r in chunk],
                    dtype=np.uint8,
                ),
                "payload": np.array([str(r.payload) for r in chunk], dtype="S32"),
                "trigger_seq": np.array(
                    [r.trigger_seq if r.trigger_seq is not None else -1 for r in chunk],
                    dtype=np.int32,
                ),
                "layer_index": np.array([r.layer_index for r in chunk], dtype=np.uint32),
                "total_layers": np.array([r.total_layers for r in chunk], dtype=np.uint32),
                "preview_layer_index": np.array(
                    [r.preview_layer_index for r in chunk], dtype=np.int32
                ),
                "path_id": np.array([r.path_id for r in chunk], dtype=np.uint32),
                "path_end_flag": np.array([r.path_end_flag for r in chunk], dtype=np.uint8),
                "planned_time_s": np.array(
                    [r.planned_time_s for r in chunk], dtype=np.float32
                ),
                "core_injection_block_id": np.array(
                    [r.injection_block_id for r in chunk], dtype=np.int32
                ),
                "core_injection_role": np.array(
                    [r.injection_role for r in chunk], dtype=np.uint8
                ),
            }
            self._chunks.append(cols)
            for pid, (is_pending, container_idx, _offset) in list(
                self._last_row_ref_by_path.items()
            ):
                if is_pending:
                    self._last_row_ref_by_path[pid] = (False, chunk_idx, container_idx)

        def add(self, row: CsvRow):
            self._clear_path_end(row.path_id)
            self._pending_rows.append(row)
            self._last_row_ref_by_path[row.path_id] = (
                True, len(self._pending_rows) - 1, 0
            )
            self._row_count += 1
            self.last_seq = row.seq
            if self._row_count >= chunk_size:
                self.flush()

        def add_batch(self, cols: dict[str, np.ndarray], path_id_val: int):
            count = len(cols["seq"])
            if count == 0:
                return
            self._promote_pending_rows()
            offset = 0
            while offset < count:
                remaining_space = chunk_size - self._row_count
                if remaining_space <= 0:
                    self.flush()
                    remaining_space = chunk_size
                take = min(count - offset, remaining_space)
                part = (
                    cols
                    if offset == 0 and take == count
                    else {k: v[offset:offset + take] for k, v in cols.items()}
                )
                self._clear_path_end(path_id_val)
                chunk_idx = len(self._chunks)
                self._chunks.append(part)
                self._last_row_ref_by_path[path_id_val] = (False, chunk_idx, take - 1)
                self._row_count += take
                self.last_seq = int(part["seq"][-1])
                offset += take
                if self._row_count >= chunk_size:
                    self.flush()

        def mark_path_end(self, path_id: int):
            ref = self._last_row_ref_by_path.get(path_id)
            if ref is None:
                return
            is_pending, container_idx, offset = ref
            if is_pending:
                self._pending_rows[container_idx].path_end_flag = 1
            else:
                self._chunks[container_idx]["path_end_flag"][offset] = 1

        def flush(self, *, is_final_flush: bool = False):
            if self._row_count == 0:
                return
            t0 = time.perf_counter()
            self._promote_pending_rows()
            out_dir = os.path.dirname(self.base_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            out_path = f"{self.base_path}_part{self.part:04d}.npz"
            chunks = self._chunks
            self._chunks = []
            self._row_count = 0
            self._last_row_ref_by_path.clear()

            if len(chunks) == 1:
                merged = chunks[0]
            else:
                merged = {
                    key: np.concatenate([chunk[key] for chunk in chunks])
                    for key in self._ROW_COL_KEYS
                }

            if (
                _validate_z_safety
                and not split_by_layer_type
                and is_final_flush
                and self.part == 0
            ):
                validate_z_safety_arrays(
                    merged,
                    move_type_vocab={v: k for k, v in move_type_map.items()},
                    event_type_vocab={v: k for k, v in event_type_map.items()},
                    role_vocab={v: k for k, v in injection_role_map.items()},
                    manifest=core_injection_manifest,
                    tool_offset=tool_offset,
                    resin_z_print_compensation_mm=resin_z_print_compensation_mm,
                    tool_change_safe_lift_mm=tool_change_safe_lift_mm,
                )

            archive_payload = {
                "seq": merged["seq"],
                "x": merged["x"],
                "y": merged["y"],
                "z": merged["z"],
                "a": merged["a"],
                "b": merged["b"],
                "c": merged["c"],
                "e": merged["e"],
                "tool_id": merged["tool_id"],
                "move_type": merged["move_type"],
                "src_line": merged["src_line"],
                "event_flag": merged["event_flag"],
                "event_type": merged["event_type"],
                "payload": merged["payload"],
                "trigger_seq": merged["trigger_seq"],
                "layer_index": merged["layer_index"],
                "total_layers": merged["total_layers"],
                "preview_layer_index": merged["preview_layer_index"],
                "path_id": merged["path_id"],
                "path_end_flag": merged["path_end_flag"],
                "planned_time_s": merged["planned_time_s"],
                "move_type_vocab_keys": move_type_keys,
                "move_type_vocab_vals": move_type_vals,
                "event_type_vocab_keys": event_type_keys,
                "event_type_vocab_vals": event_type_vals,
                "core_injection_manifest": np.asarray(
                    core_injection_manifest_json, dtype="U"
                ),
                "core_injection_block_id": merged["core_injection_block_id"],
                "core_injection_role": merged["core_injection_role"],
                "core_injection_role_vocab_keys": injection_role_keys,
                "core_injection_role_vocab_vals": injection_role_vals,
                **static_job_fields,
            }
            if _compress_npz:
                _save_npz_compressed_fast(out_path, archive_payload)
            else:
                np.savez(out_path, **archive_payload)
            self.part += 1
            self.wrote_any = True
            timings["parts"] += 1
            timings["write_s"] += time.perf_counter() - t0

        def finalize(self):
            self.flush(is_final_flush=True)
            if (
                _validate_z_safety
                and not split_by_layer_type
                and self.wrote_any
                and self.part > 1
            ):
                part_paths = [
                    f"{self.base_path}_part{part_idx:04d}.npz"
                    for part_idx in range(self.part)
                ]
                merged_parts: dict[str, list[np.ndarray]] = {
                    key: [] for key in self._ROW_COL_KEYS
                }
                for part_path in part_paths:
                    with np.load(part_path, allow_pickle=False) as part_data:
                        for key in self._ROW_COL_KEYS:
                            merged_parts[key].append(part_data[key].copy())
                combined = {
                    key: np.concatenate(vals)
                    for key, vals in merged_parts.items()
                }
                try:
                    validate_z_safety_arrays(
                        combined,
                        move_type_vocab={v: k for k, v in move_type_map.items()},
                        event_type_vocab={v: k for k, v in event_type_map.items()},
                        role_vocab={v: k for k, v in injection_role_map.items()},
                        manifest=core_injection_manifest,
                        tool_offset=tool_offset,
                        resin_z_print_compensation_mm=resin_z_print_compensation_mm,
                        tool_change_safe_lift_mm=tool_change_safe_lift_mm,
                    )
                except Exception:
                    for part_path in part_paths:
                        if os.path.exists(part_path):
                            os.remove(part_path)
                    raise
            if self.wrote_any and self.part == 1:
                only_part = f"{self.base_path}_part0000.npz"
                final_path = f"{self.base_path}.npz"
                if os.path.exists(only_part):
                    os.replace(only_part, final_path)

    writers = {}
    manifest = []
    manifest_by_key = {}
    occ_counters = {}
    path_id_by_segment = {}
    next_path_id = 1
    finalized_keys = set()
    plotted_layers = set()
    flat_preview_points = {}
    flat_preview_counts = {}
    flat_preview_last_e = {}
    flat_preview_needs_break = {}
    flat_preview_stride = max(1, int(plot_stride))

    def _writer_for(layer: int, subtype: str, occ: int) -> _Writer:
        if not split_by_layer_type:
            key = ("_all_", "_all_")
            if key not in writers:
                writers[key] = _Writer(base_no_ext)
            return writers[key]
        subtype = _normalize_subtype(subtype)
        key = (layer, subtype, occ)
        if key not in writers:
            safe_subtype = _sanitize(subtype)
            layer_dir = os.path.join(base_root, f"layer_{layer:04d}")
            base_path = os.path.join(
                layer_dir, f"{base_name}_layer_{layer:04d}_type_{safe_subtype}_occ_{occ:04d}")
            writers[key] = _Writer(base_path)
            entry = {
                "layer": layer,
                "type": subtype,
                "occ": occ,
                "base_path": base_path,
                "start_seq": seq,
                "end_seq": None,
            }
            manifest.append(entry)
            manifest_by_key[key] = entry
        return writers[key]

    def _ensure_segment(layer: int, subtype: str) -> int:
        nonlocal next_path_id
        key = (layer, subtype)
        occ = occ_counters.get(key, 0) + 1
        occ_counters[key] = occ
        _writer_for(layer, subtype, occ)
        path_id_by_segment[(layer, _normalize_subtype(subtype), occ)] = next_path_id
        next_path_id += 1
        return occ

    def _path_id_for(layer: int, subtype: str, occ: int) -> int:
        return path_id_by_segment.get((layer, _normalize_subtype(subtype), occ), 0)

    def _mark_path_end(layer: int, subtype: str, occ: int):
        path_id = _path_id_for(layer, subtype, occ)
        if path_id <= 0:
            return
        writer = _writer_for(layer, subtype, occ)
        writer.mark_path_end(path_id)

    processed_rows = 0
    active_injection_block_id = -1
    active_injection_role = 0
    pending_injection_block_id = -1
    pending_injection_role = 0
    in_cut_sequence = False

    def _finalize_writer(key):
        writer = writers.get(key)
        if writer is None or key in finalized_keys:
            return
        writer.finalize()
        finalized_keys.add(key)
        entry = manifest_by_key.get(key)
        if entry is not None and writer.last_seq is not None:
            entry["end_seq"] = writer.last_seq

    def _cleanup_state_before(layer_limit: int):
        for dct in (last_pose_map, occ_counters):
            stale = [k for k in dct.keys() if isinstance(k, tuple) and k and k[0] < layer_limit]
            for key in stale:
                dct.pop(key, None)

    def _finalize_layers_before(layer_limit: int):
        if not split_by_layer_type:
            return
        target_keys = sorted([key for key in writers.keys() if isinstance(key, tuple) and len(
            key) == 3 and key[0] < layer_limit], key=lambda item: (item[0], item[1], item[2]), )
        for key in target_keys:
            _finalize_writer(key)

        if plot_layer_xy:
            completed_layers = sorted({key[0] for key in target_keys})
            for layer in completed_layers:
                if layer in plotted_layers:
                    continue
                entries = [entry for entry in manifest if int(entry.get("layer", 0)) == layer]
                if entries:
                    t0_plot = time.perf_counter()
                    _plot_single_layer(entries, base_root, stride=max(1, int(plot_stride)))
                    timings["plot_s"] += time.perf_counter() - t0_plot
                    plotted_layers.add(layer)

        _cleanup_state_before(layer_limit)

    def _accumulate_fit_profile(profile: dict):
        for key in (
            "fit_gen_points_s",
            "fit_density_s",
            "fit_prepare_data_s",
            "fit_param_s",
            "fit_knot_s",
            "fit_lsq_s",
            "fit_post_ctrl_s",
            "fit_lsq_basis_build_s",
            "fit_lsq_qk_build_s",
            "fit_lsq_normal_mat_s",
            "fit_lsq_solve_s",
            "fit_lsq_total_s",
        ):
            timings[key] += float(profile.get(key, 0.0))

    def _maybe_yield():
        nonlocal processed_rows
        if export_yield_every <= 0 or export_sleep_ms <= 0:
            return
        if processed_rows % export_yield_every == 0:
            time.sleep(export_sleep_ms / 1000.0)

    def _with_layer_progress(row: CsvRow, layer: int) -> CsvRow:
        try:
            preview_layer = int(layer)
        except (TypeError, ValueError):
            preview_layer = 0
        row.preview_layer_index = preview_layer
        row.layer_index = max(0, preview_layer)
        row.total_layers = total_layers
        return row

    def _record_flat_preview_point(layer: int, row: CsvRow):
        if split_by_layer_type or not plot_layer_xy:
            return

        last_e = flat_preview_last_e.get(layer, row.e)
        flat_preview_last_e[layer] = row.e
        is_print = row.move_type in ("PRINT", "PRINT_FIT")
        is_deposit = is_print and (row.e - last_e) > 1e-6

        if not is_deposit:
            xs_ys = flat_preview_points.get(layer)
            if xs_ys is not None and xs_ys[0]:
                flat_preview_needs_break[layer] = True
            return

        count = flat_preview_counts.get(layer, 0)
        flat_preview_counts[layer] = count + 1
        if count % flat_preview_stride != 0:
            return

        xs, ys = flat_preview_points.setdefault(layer, ([], []))
        if flat_preview_needs_break.pop(layer, False):
            if xs and not (math.isnan(xs[-1]) and math.isnan(ys[-1])):
                xs.append(float("nan"))
                ys.append(float("nan"))
        xs.append(row.x)
        ys.append(row.y)

    def _write_sampled_rows(rows, layer, subtype, occ):
        nonlocal processed_rows, last_pose
        writer = _writer_for(layer, subtype, occ)
        for row in rows:
            writer.add(row)
            _record_flat_preview_point(layer, row)
            processed_rows += 1
            _maybe_yield()
            last_pose_map[(layer, subtype)] = row
            last_pose = row

    use_columnar_batch = (
        sample_global_curve_iter is _DEFAULT_SAMPLE_GLOBAL_CURVE_ITER
        and not (not split_by_layer_type and plot_layer_xy)
        and (export_yield_every <= 0 or export_sleep_ms <= 0)
    )

    def _write_sampled_batch(
        cols: dict[str, np.ndarray],
        layer: int,
        subtype: str,
        occ: int,
        last_xyze: tuple[float, float, float, float],
        last_abc: tuple[float, float, float],
        move_type_str: str,
        src_lines_str: str,
    ):
        nonlocal processed_rows, last_pose
        count = len(cols["seq"])
        if count == 0:
            return
        pid = int(cols["path_id"][-1])
        writer = _writer_for(layer, subtype, occ)
        writer.add_batch(cols, pid)
        processed_rows += count
        lx, ly, lz, le = last_xyze
        la, lb, lc = last_abc
        tail_row = CsvRow(
            seq=int(cols["seq"][-1]),
            x=lx,
            y=ly,
            z=lz,
            a=la,
            b=lb,
            c=lc,
            e=le,
            tool_id=int(cols["tool_id"][-1]),
            move_type=move_type_str,
            src_line=src_lines_str,
            event_flag=0,
            event_type="",
            payload="",
            trigger_seq=None,
            layer_index=int(cols["layer_index"][-1]),
            total_layers=int(cols["total_layers"][-1]),
            preview_layer_index=int(cols["preview_layer_index"][-1]),
            path_id=pid,
            path_end_flag=int(cols["path_end_flag"][-1]),
            planned_time_s=float(cols["planned_time_s"][-1]),
            injection_block_id=int(cols["core_injection_block_id"][-1]),
            injection_role=int(cols["core_injection_role"][-1]),
        )
        last_pose_map[(layer, subtype)] = tail_row
        last_pose = tail_row

    def _finish_coasting(coasting, layer, subtype, occ):
        if use_columnar_batch:
            move_type_str = getattr(coasting, "_last_move_type", "PRINT")
            src_lines_str = getattr(coasting, "_last_src_lines", "0")
            last_abc = getattr(coasting, "_last_abc", (0.0, 0.0, 0.0))
            for ready_cols, ready_xyze in coasting.finish_batch():
                _write_sampled_batch(
                    ready_cols,
                    layer,
                    subtype,
                    occ,
                    ready_xyze,
                    last_abc,
                    move_type_str,
                    src_lines_str,
                )
        else:
            _write_sampled_rows(coasting.finish(), layer, subtype, occ)
        coasting_e_offsets[current_tool] = (
            coasting_e_offsets.get(current_tool, 0.0) + coasting.removed_e
        )
        _mark_path_end(layer, subtype, occ)

    def _append_sample(
            gc: GlobalCurveCommand, layer: int, subtype: str, occ: int, mark_path_end: bool = True,
            injection_block_id: int = -1, injection_role: int = 0,
            coasting=None, nominal_e_offset: float = 0.0):
        nonlocal seq, last_feedrate_mm_min, target_layer_first_traj_category
        nonlocal pending_injection_block_id, pending_injection_role
        t0 = time.perf_counter()
        sample_profile = (
            {
                "sample_arc_map_s": 0.0,
                "sample_lookup_s": 0.0,
                "sample_deboor_s": 0.0,
                "sample_pose_s": 0.0,
                "sample_extrude_s": 0.0,
            }
            if collect_detailed_timing
            else None
        )
        feed_mm_min = gc.feedrate if (
            gc.feedrate is not None and gc.feedrate > 0) else last_feedrate_mm_min
        if feed_mm_min is None or feed_mm_min <= 0:
            target_velocity = default_feed_mm_s
        else:
            target_velocity = feed_mm_min / 60.0
        is_waypoint_preserving_travel = (
            gc.type == "TRAVEL" and (gc.cmd or "").upper() == "POLYLINE"
        )
        if gc.feedrate is not None and gc.feedrate > 0:
            last_feedrate_mm_min = gc.feedrate
        has_any = False
        move_lines: List[int] = [
            m.line for m in gc.original_moves] if gc.original_moves else [
            gc.line]
        if len(move_lines) > 1:
            src_lines = f"{move_lines[0]}-{move_lines[-1]}"
        else:
            src_lines = str(move_lines[0])
        sampled_rows: List[CsvRow] = []
        path_id = _path_id_for(layer, subtype, occ)
        sample_kwargs = {
            "dt": dt,
            "target_velocity": target_velocity,
            "max_angular_speed_deg_s": max_angular_speed_deg_s,
        }
        if sample_profile is not None:
            sample_kwargs["profile"] = sample_profile
        if (
            active_fiber_corner_comp is not None
            and current_tool == 1
            and not in_cut_sequence
            and gc.type in ("PRINT", "PRINT_FIT")
            and float(gc.delta_e) > 0.0
        ):
            sample_kwargs["fiber_corner_compensation"] = active_fiber_corner_comp
        if (
            active_fiber_corner_slowdown is not None
            and current_tool == 1
            and not in_cut_sequence
            and gc.type in ("PRINT", "PRINT_FIT")
            and float(gc.delta_e) > 0.0
        ):
            sample_kwargs["corner_speed_slowdown"] = active_fiber_corner_slowdown
        if (
            active_pva_corner_slowdown is not None
            and current_tool == 2
            and not in_cut_sequence
            and gc.type in ("PRINT", "PRINT_FIT")
            and float(gc.delta_e) > 0.0
            and int(layer) in soluble_support_layer_set
            and str(getattr(gc, "raw", "") or "") != "external_npz_primeline"
        ):
            sample_kwargs["corner_speed_slowdown"] = active_pva_corner_slowdown
        time_acc_s = getattr(gc, "time_acc_s", None)
        time_dec_s = getattr(gc, "time_dec_s", None)
        if is_waypoint_preserving_travel:
            points = [gc.start_pos, *gc.control_points]
            travel_length = sum(
                math.dist(
                    (start.x, start.y, start.z),
                    (end.x, end.y, end.z),
                )
                for start, end in zip(points, points[1:])
            )
            # Short routes keep the same seventh-order zero-speed endpoints,
            # but use a ramp proportional to their own length rather than an
            # unconditional 2 s + 2 s hold.  The route feedrate remains the
            # value selected in the UI.
            adaptive_ramp_s = min(
                2.0,
                max(short_travel_min_ramp_s, 0.5 * travel_length / target_velocity),
            )
            t_acc_value = adaptive_ramp_s
            t_dec_value = adaptive_ramp_s
        else:
            t_acc_value = (
                float(time_acc_s)
                if time_acc_s is not None and float(time_acc_s) > 0.0
                else 2.0
            )
            t_dec_value = (
                float(time_dec_s)
                if time_dec_s is not None and float(time_dec_s) > 0.0
                else 2.0
            )
        if is_waypoint_preserving_travel:
            sample_kwargs["t_acc"] = t_acc_value
            sample_kwargs["t_dec"] = t_dec_value
        else:
            if time_acc_s is not None and float(time_acc_s) > 0.0:
                sample_kwargs["t_acc"] = t_acc_value
            if time_dec_s is not None and float(time_dec_s) > 0.0:
                sample_kwargs["t_dec"] = t_dec_value
        if use_columnar_batch:
            columns = sample_global_curve_columns(gc, **sample_kwargs)
            if columns is not None and len(columns[0]) > 0:
                xs64, ys64, zs64, aa64, bb64, cc64, es64 = columns
                count = len(xs64)
                has_any = True
                if nominal_e_offset != 0.0:
                    es64 = es64 - nominal_e_offset
                start_seq_val = seq
                timing.start_segment(
                    path_id=path_id, move_type=gc.type, start_seq=start_seq_val
                )
                timing_category = (
                    "cut" if in_cut_sequence
                    else "print" if gc.type in ("PRINT", "PRINT_FIT")
                    else "travel"
                )
                planned_arr = timing.append_trajectory_time_batch(
                    timing_category, count
                )
                seq_arr = np.arange(
                    start_seq_val, start_seq_val + count, dtype=np.uint32
                )
                seq += count

                if (
                    target_layer_category_rows is not None
                    and int(layer) == _timing_target_layer
                ):
                    if target_layer_first_traj_category is None:
                        target_layer_first_traj_category = timing_category
                    target_layer_category_rows[timing_category] += count

                try:
                    preview_layer_val = int(layer)
                except (TypeError, ValueError):
                    preview_layer_val = 0
                layer_index_val = max(0, preview_layer_val)

                block_id_arr = np.full(count, -1, dtype=np.int32)
                role_arr = np.zeros(count, dtype=np.uint8)
                is_fiber_lead_in_arc = (
                    gc.type.startswith("TRAVEL")
                    and (gc.raw or "").split(" |", 1)[0] == "external_npz_fiber_lead_in_arc"
                )
                marker_block_id = injection_block_id
                marker_role = injection_role
                if marker_block_id < 0 and active_injection_block_id > 0:
                    marker_block_id = active_injection_block_id
                    marker_role = active_injection_role
                if marker_block_id < 0 and pending_injection_block_id > 0:
                    marker_block_id = pending_injection_block_id
                    if gc.type.startswith("TRAVEL") and not is_fiber_lead_in_arc:
                        marker_role = pending_injection_role
                    else:
                        block_id_arr[0] = marker_block_id
                        role_arr[0] = injection_role_map["post_anchor"]
                        if is_fiber_lead_in_arc and count > 1:
                            role_arr[1:] = injection_role_map["fiber_lead_in_arc"]
                        pending_injection_block_id = -1
                        pending_injection_role = 0
                        marker_block_id = -1
                        marker_role = 0
                elif is_fiber_lead_in_arc and marker_block_id < 0:
                    role_arr[:] = injection_role_map["fiber_lead_in_arc"]
                if marker_block_id > 0:
                    block_id_arr[:] = marker_block_id
                    role_arr[:] = marker_role
                original_moves = gc.original_moves or []
                if gc.type.startswith("TRAVEL") and (
                    (original_moves and all(
                        move.raw == "external_npz_resin_layer_end_wipe"
                        for move in original_moves
                    ))
                    or (gc.raw or "").split(" |", 1)[0] == "external_npz_resin_layer_end_wipe"
                ):
                    role_arr[:] = injection_role_map["resin_layer_end_wipe"]

                timing.finish_segment(
                    t_acc_s=t_acc_value,
                    t_flat_s=max(
                        0.0,
                        (count - 1) * dt - t_acc_value - t_dec_value,
                    ),
                    t_dec_s=t_dec_value,
                    end_seq=start_seq_val + count - 1,
                )

                cols = {
                    "seq": seq_arr,
                    "x": xs64.astype(np.float32),
                    "y": ys64.astype(np.float32),
                    "z": zs64.astype(np.float32),
                    "a": aa64.astype(np.float32),
                    "b": bb64.astype(np.float32),
                    "c": cc64.astype(np.float32),
                    "e": es64.astype(np.float32),
                    "tool_id": np.full(count, current_tool, dtype=np.uint8),
                    "move_type": np.full(
                        count, move_type_map.get(gc.type, 255), dtype=np.uint8
                    ),
                    "src_line": np.full(count, src_lines.encode("utf-8")[:32], dtype="S32"),
                    "event_flag": np.zeros(count, dtype=np.uint8),
                    "event_type": np.zeros(count, dtype=np.uint8),
                    "payload": np.full(count, b"", dtype="S32"),
                    "trigger_seq": np.full(count, -1, dtype=np.int32),
                    "layer_index": np.full(count, layer_index_val, dtype=np.uint32),
                    "total_layers": np.full(count, total_layers, dtype=np.uint32),
                    "preview_layer_index": np.full(count, preview_layer_val, dtype=np.int32),
                    "path_id": np.full(count, path_id, dtype=np.uint32),
                    "path_end_flag": np.zeros(count, dtype=np.uint8),
                    "planned_time_s": planned_arr,
                    "core_injection_block_id": block_id_arr,
                    "core_injection_role": role_arr,
                }
                last_abc_val = (float(aa64[-1]), float(bb64[-1]), float(cc64[-1]))
                if coasting is None:
                    _write_sampled_batch(
                        cols,
                        layer,
                        subtype,
                        occ,
                        (float(xs64[-1]), float(ys64[-1]), float(zs64[-1]), float(es64[-1])),
                        last_abc_val,
                        gc.type,
                        src_lines,
                    )
                    if mark_path_end:
                        _mark_path_end(layer, subtype, occ)
                else:
                    coasting._last_move_type = gc.type
                    coasting._last_src_lines = src_lines
                    coasting._last_abc = last_abc_val
                    for ready_cols, ready_xyze in coasting.push_batch(
                        cols, xs64, ys64, zs64, es64
                    ):
                        _write_sampled_batch(
                            ready_cols,
                            layer,
                            subtype,
                            occ,
                            ready_xyze,
                            last_abc_val,
                            gc.type,
                            src_lines,
                        )
        else:
            for pt in sample_global_curve_iter(gc, **sample_kwargs):
                if not has_any:
                    timing.start_segment(path_id=path_id, move_type=gc.type, start_seq=seq)
                has_any = True
                timing_category = (
                    "cut" if in_cut_sequence
                    else "print" if gc.type in ("PRINT", "PRINT_FIT")
                    else "travel"
                )
                planned_time_s = timing.append_trajectory_time(timing_category)
                row = CsvRow(
                    seq=seq,
                    x=pt.pos.x,
                    y=pt.pos.y,
                    z=pt.pos.z,
                    a=pt.pos.a,
                    b=pt.pos.b,
                    c=pt.pos.c,
                    e=pt.e - nominal_e_offset,
                    tool_id=current_tool,
                    move_type=gc.type,
                    src_line=src_lines,
                    event_flag=0,
                    event_type="",
                    payload="",
                    trigger_seq=None,
                    path_id=path_id,
                    planned_time_s=planned_time_s,
                )
                sampled_rows.append(_with_layer_progress(row, layer))
                seq += 1

            if sampled_rows:
                if (
                    target_layer_category_rows is not None
                    and int(layer) == _timing_target_layer
                ):
                    seg_category = (
                        "cut" if in_cut_sequence
                        else "print" if gc.type in ("PRINT", "PRINT_FIT")
                        else "travel"
                    )
                    if target_layer_first_traj_category is None:
                        target_layer_first_traj_category = seg_category
                    target_layer_category_rows[seg_category] += len(sampled_rows)
                is_fiber_lead_in_arc = (
                    gc.type.startswith("TRAVEL")
                    and (gc.raw or "").split(" |", 1)[0] == "external_npz_fiber_lead_in_arc"
                )
                marker_block_id = injection_block_id
                marker_role = injection_role
                if marker_block_id < 0 and active_injection_block_id > 0:
                    marker_block_id = active_injection_block_id
                    marker_role = active_injection_role
                if marker_block_id < 0 and pending_injection_block_id > 0:
                    marker_block_id = pending_injection_block_id
                    if gc.type.startswith("TRAVEL") and not is_fiber_lead_in_arc:
                        marker_role = pending_injection_role
                    else:
                        # Keep the first post-transition row as an explicit anchor,
                        # then close the pending transition marker so local injection
                        # preserves the quarter-circle lead-in arc verbatim.
                        sampled_rows[0].injection_block_id = marker_block_id
                        sampled_rows[0].injection_role = injection_role_map["post_anchor"]
                        if is_fiber_lead_in_arc:
                            for row in sampled_rows[1:]:
                                row.injection_role = injection_role_map["fiber_lead_in_arc"]
                        pending_injection_block_id = -1
                        pending_injection_role = 0
                        marker_block_id = -1
                        marker_role = 0
                elif is_fiber_lead_in_arc and marker_block_id < 0:
                    for row in sampled_rows:
                        row.injection_role = injection_role_map["fiber_lead_in_arc"]
                if marker_block_id > 0:
                    for row in sampled_rows:
                        row.injection_block_id = marker_block_id
                        row.injection_role = marker_role
                original_moves = gc.original_moves or []
                # Preserve this process boundary in the final-row preview without
                # changing its geometry, timing, or extrusion sampling.
                if gc.type.startswith("TRAVEL") and (
                    (original_moves and all(move.raw == "external_npz_resin_layer_end_wipe"
                                            for move in original_moves))
                    or (gc.raw or "").split(" |", 1)[0] == "external_npz_resin_layer_end_wipe"
                ):
                    for row in sampled_rows:
                        row.injection_role = injection_role_map["resin_layer_end_wipe"]
                timing.finish_segment(
                    t_acc_s=t_acc_value,
                    t_flat_s=max(
                        0.0,
                        (len(sampled_rows) - 1) * dt - t_acc_value - t_dec_value,
                    ),
                    t_dec_s=t_dec_value,
                    end_seq=sampled_rows[-1].seq,
                )
                if coasting is None:
                    _write_sampled_rows(sampled_rows, layer, subtype, occ)
                else:
                    _write_sampled_rows(
                        (ready for row in sampled_rows for ready in coasting.push(row)),
                        layer, subtype, occ,
                    )
                if mark_path_end and coasting is None:
                    _mark_path_end(layer, subtype, occ)
        timings["sample_s"] += time.perf_counter() - t0
        if sample_profile is not None:
            timings["sample_arc_map_s"] += sample_profile["sample_arc_map_s"]
            timings["sample_lookup_s"] += sample_profile["sample_lookup_s"]
            timings["sample_deboor_s"] += sample_profile["sample_deboor_s"]
            timings["sample_pose_s"] += sample_profile["sample_pose_s"]
            timings["sample_extrude_s"] += sample_profile["sample_extrude_s"]
        if not has_any:
            return

    current_occ: Optional[int] = None
    resin_z_compensation_appended = False

    def _move_length(move: MoveCommand) -> float:
        dx = move.pos.x - move.start_pos.x
        dy = move.pos.y - move.start_pos.y
        dz = move.pos.z - move.start_pos.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _can_overlap_on_travel(cmd) -> bool:
        return (
            isinstance(cmd, MoveCommand)
            and cmd.type == "TRAVEL"
            and not cmd.is_pure_state_change
            and _move_length(cmd) > 1e-9
        )

    def _add_extrude_overlap_to_travel(
            move: MoveCommand, delta_e: float, label: str) -> MoveCommand:
        return replace(
            move,
            e_val=move.e_val + delta_e,
            delta_e=move.delta_e + delta_e,
            raw=(move.raw or "") + f" | overlap_{label}",
        )

    def _overlap_extrude_waits_on_travel(commands: ParsedCommandList) -> ParsedCommandList:
        out: ParsedCommandList = []
        total = len(commands)
        for idx, cmd in enumerate(commands):
            if not isinstance(cmd, ExtrudeWait) or abs(cmd.delta_e) <= 1e-9:
                out.append(cmd)
                continue

            prev = out[-1] if out else None
            next_cmd = commands[idx + 1] if idx + 1 < total else None
            if (
                cmd.delta_e < 0.0
                and _can_overlap_on_travel(prev)
                and isinstance(next_cmd, ResetECommand)
            ):
                out[-1] = _add_extrude_overlap_to_travel(prev, cmd.delta_e, "retract")
                continue

            out.append(cmd)
        return out

    def _collapse_moves_to_single(moves: List[MoveCommand]) -> MoveCommand:
        first = moves[0]
        last = moves[-1]
        return MoveCommand(
            type=first.type,
            cmd=first.cmd,
            start_pos=first.start_pos,
            pos=last.pos,
            e_val=last.e_val,
            delta_e=sum(
                m.delta_e for m in moves),
            feedrate=first.feedrate if (
                first.feedrate is not None and first.feedrate > 0) else last.feedrate,
            line=first.line,
            layer=first.layer,
            subtype=first.subtype,
            raw=(
                first.raw or "") +
            " | compact_endpoint_comp",
            target_v_in=first.target_v_in,
            target_v_out=last.target_v_out,
            is_pure_state_change=False,
        )

    def _make_linear_move_like(
            start_pos,
            end_pos,
            template: MoveCommand,
            delta_e: float,
            e_val: float,
            raw_suffix: str) -> MoveCommand:
        return MoveCommand(
            type=template.type,
            cmd=template.cmd,
            start_pos=start_pos,
            pos=end_pos,
            e_val=e_val,
            delta_e=delta_e,
            feedrate=template.feedrate,
            line=template.line,
            layer=template.layer,
            subtype=template.subtype,
            raw=(template.raw or "") + raw_suffix,
            target_v_in=template.target_v_in,
            target_v_out=template.target_v_out,
            is_pure_state_change=False,
        )

    def _moves_bbox_diag(moves: List[MoveCommand]) -> float:
        pts = [moves[0].start_pos] + [m.pos for m in moves]
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        dz = max(zs) - min(zs)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _short_move_threshold(lengths: List[float]) -> float:
        positive = sorted(v for v in lengths if v > 1e-9)
        if not positive:
            return 0.8
        mid = len(positive) // 2
        median = positive[mid] if len(positive) % 2 == 1 else 0.5 * \
            (positive[mid - 1] + positive[mid])
        return min(2.5, max(0.8, median * 0.05))

    def _should_force_linear_segment(moves: List[MoveCommand], short_threshold: float) -> bool:
        if len(moves) > 8:
            return False
        lengths = [_move_length(m) for m in moves]
        positive = [v for v in lengths if v > 1e-9]
        if len(positive) < 2:
            return True
        min_len = min(positive)
        max_len = max(positive)
        return min_len <= short_threshold and max_len >= min_len * 8.0

    def _partition_moves_for_export(moves: List[MoveCommand]):
        overlap_indices = [
            idx for idx, move in enumerate(moves)
            if move.type == "TRAVEL" and abs(move.delta_e) > 1e-9
        ]
        if overlap_indices:
            parts = []
            start = 0
            for idx in overlap_indices:
                if start < idx:
                    parts.extend(_partition_moves_for_export(moves[start:idx]))
                parts.append(([moves[idx]], True))
                start = idx + 1
            if start < len(moves):
                parts.extend(_partition_moves_for_export(moves[start:]))
            return parts

        if len(moves) <= 2:
            return [(moves, True)]

        lengths = [_move_length(m) for m in moves]
        short_threshold = _short_move_threshold(lengths)
        start_idx = 0
        end_idx = len(moves)
        parts = []

        start_short = 0
        while start_short < len(lengths) and lengths[start_short] <= short_threshold:
            start_short += 1
        if start_short >= 3:
            cluster = moves[:start_short]
            if _moves_bbox_diag(cluster) <= short_threshold * 4.0:
                parts.append((cluster, True))
                start_idx = start_short

        end_short = 0
        while end_short < (end_idx -
                           start_idx) and lengths[end_idx -
                                                  end_short -
                                                  1] <= short_threshold:
            end_short += 1
        tail_part = None
        if end_short >= 3:
            cluster = moves[end_idx - end_short:end_idx]
            if _moves_bbox_diag(cluster) <= short_threshold * 4.0:
                tail_part = (cluster, True)
                end_idx -= end_short

        if start_idx < end_idx:
            if start_idx < len(lengths) - 1:
                first_len = lengths[start_idx]
                next_len = lengths[start_idx + 1]
                if first_len <= short_threshold and next_len >= max(
                        first_len * 8.0, short_threshold * 3.0):
                    parts.append((moves[start_idx:start_idx + 1], True))
                    start_idx += 1

        if start_idx < end_idx:
            if end_idx - 1 > start_idx:
                last_len = lengths[end_idx - 1]
                prev_len = lengths[end_idx - 2]
                if last_len <= short_threshold and prev_len >= max(
                        last_len * 8.0, short_threshold * 3.0):
                    tail_part = (moves[end_idx - 1:end_idx],
                                 True) if tail_part is None else tail_part
                    end_idx -= 1

        middle = moves[start_idx:end_idx]
        if middle:
            parts.append((middle, _should_force_linear_segment(middle, short_threshold)))
        if tail_part is not None:
            parts.append(tail_part)
        return [part for part in parts if part[0]]

    def _sanitize_solid_infill_endpoints(moves: List[MoveCommand]) -> List[MoveCommand]:
        if not moves:
            return moves
        subtype = (moves[0].subtype or "").strip().lower()
        if subtype != "solid infill" or len(moves) < 6:
            return moves

        lengths = [_move_length(m) for m in moves]
        short_limit = 0.6
        long_limit = 2.5
        max_cluster = 6
        min_cluster = 3

        def _prefix_cluster_end(seq_lengths):
            idx = 0
            while idx < min(len(seq_lengths), max_cluster) and seq_lengths[idx] <= short_limit:
                idx += 1
            if idx < min_cluster or idx >= len(seq_lengths):
                return 0
            if seq_lengths[idx] < long_limit:
                return 0
            return idx

        def _suffix_cluster_start(seq_lengths):
            idx = len(seq_lengths) - 1
            count = 0
            while idx >= 0 and count < max_cluster and seq_lengths[idx] <= short_limit:
                idx -= 1
                count += 1
            if count < min_cluster or idx < 0:
                return len(seq_lengths)
            if seq_lengths[idx] < long_limit:
                return len(seq_lengths)
            return idx + 1

        prefix_end = _prefix_cluster_end(lengths)
        suffix_start = _suffix_cluster_start(lengths)
        if prefix_end == 0 and suffix_start == len(moves):
            return moves

        out: List[MoveCommand] = []
        left = 0
        right = len(moves)
        if prefix_end > 0:
            out.append(_collapse_moves_to_single(moves[:prefix_end]))
            left = prefix_end
        if suffix_start < len(moves) and suffix_start > left:
            right = suffix_start
        out.extend(moves[left:right])
        if suffix_start < len(moves) and suffix_start >= left:
            out.append(_collapse_moves_to_single(moves[suffix_start:]))
        return out

    def _is_wall_outline_subtype(subtype: str) -> bool:
        normalized = (subtype or "").strip().lower().replace("_", "-")
        return normalized in {
            "wall",
            "wall-outer",
            "wall-inner",
            "outer wall",
            "inner wall",
            "perimeter",
            "external perimeter",
            "internal perimeter",
        }

    def _should_disable_spline_for_subtype(subtype: str) -> bool:
        return (subtype or "").strip().lower() == "solid infill"

    def _can_merge_collinear_moves(
            moves: List[MoveCommand],
            candidate: MoveCommand,
            tolerance: float = 0.05,
            min_cos: float = math.cos(math.radians(5.0)),
            preserve_e_rate: bool = False,
            e_rate_rel_tol: float = 1e-4) -> bool:
        if not moves:
            return False
        first = moves[0]
        if (
            candidate.type != first.type
            or candidate.layer != first.layer
            or candidate.subtype != first.subtype
        ):
            return False
        if math.dist((moves[-1].pos.x, moves[-1].pos.y, moves[-1].pos.z),
                     (candidate.start_pos.x, candidate.start_pos.y, candidate.start_pos.z)) > 1e-6:
            return False

        prev = moves[-1]
        prev_vec = (
            prev.pos.x - prev.start_pos.x,
            prev.pos.y - prev.start_pos.y,
            prev.pos.z - prev.start_pos.z,
        )
        cand_vec = (
            candidate.pos.x - candidate.start_pos.x,
            candidate.pos.y - candidate.start_pos.y,
            candidate.pos.z - candidate.start_pos.z,
        )
        prev_len = math.sqrt(sum(v * v for v in prev_vec))
        cand_len = math.sqrt(sum(v * v for v in cand_vec))
        if prev_len <= 1e-9 or cand_len <= 1e-9:
            return True
        if preserve_e_rate and first.type == "PRINT":
            prev_rate = prev.delta_e / prev_len
            cand_rate = candidate.delta_e / cand_len
            scale = max(abs(prev_rate), abs(cand_rate), 1e-9)
            if abs(cand_rate - prev_rate) > e_rate_rel_tol * scale:
                return False
        dot = sum(a * b for a, b in zip(prev_vec, cand_vec)) / (prev_len * cand_len)
        if dot < min_cos:
            return False

        start = first.start_pos
        end = candidate.pos
        axis = (end.x - start.x, end.y - start.y, end.z - start.z)
        axis_len = math.sqrt(sum(v * v for v in axis))
        if axis_len <= 1e-9:
            return False

        for point in [m.pos for m in moves] + [candidate.pos]:
            rel = (point.x - start.x, point.y - start.y, point.z - start.z)
            projection = sum(a * b for a, b in zip(rel, axis)) / axis_len
            if projection < -tolerance or projection > axis_len + tolerance:
                return False
            cross = (
                rel[1] * axis[2] - rel[2] * axis[1],
                rel[2] * axis[0] - rel[0] * axis[2],
                rel[0] * axis[1] - rel[1] * axis[0],
            )
            distance = math.sqrt(sum(v * v for v in cross)) / axis_len
            if distance > tolerance:
                return False
        return True

    def _merge_collinear_wall_moves(
            moves: List[MoveCommand],
            *,
            preserve_e_rate: bool = False) -> List[MoveCommand]:
        if not moves or not _is_wall_outline_subtype(moves[0].subtype):
            return moves
        merged: List[MoveCommand] = []
        group: List[MoveCommand] = []

        def flush_group():
            nonlocal group
            if not group:
                return
            merged.append(_collapse_moves_to_single(group) if len(group) > 1 else group[0])
            group = []

        for move in moves:
            if not group:
                group = [move]
                continue
            if _can_merge_collinear_moves(group, move, preserve_e_rate=preserve_e_rate):
                group.append(move)
            else:
                flush_group()
                group = [move]
        flush_group()
        return merged

    def _rebuild_solid_infill_core(moves: List[MoveCommand]) -> List[MoveCommand]:
        if not moves:
            return moves
        subtype = (moves[0].subtype or "").strip().lower()
        if subtype != "solid infill":
            return moves

        def _is_main_diag(move: MoveCommand) -> bool:
            dx = move.pos.x - move.start_pos.x
            dy = move.pos.y - move.start_pos.y
            length = math.hypot(dx, dy)
            if length < 5.0:
                return False
            return abs(abs(dx) - abs(dy)) <= max(0.8, length * 0.18)

        diag_idx = [i for i, m in enumerate(moves) if _is_main_diag(m)]
        if len(diag_idx) < 4:
            return moves

        rebuilt: List[MoveCommand] = []
        carry_delta = sum(m.delta_e for m in moves[:diag_idx[0]])
        prev_diag = None

        for idx_pos, idx in enumerate(diag_idx):
            diag = moves[idx]
            if prev_diag is None:
                first_delta = diag.delta_e + carry_delta
                rebuilt.append(
                    _make_linear_move_like(
                        diag.start_pos,
                        diag.pos,
                        diag,
                        first_delta,
                        diag.e_val + carry_delta,
                        " | rebuilt_infill_diag",
                    )
                )
                prev_diag = diag
                carry_delta = 0.0
                continue

            between = moves[diag_idx[idx_pos - 1] + 1:idx]
            bridge_delta = sum(m.delta_e for m in between)
            if between:
                bridge_template = between[0]
                bridge_start = rebuilt[-1].pos
                bridge_end = diag.start_pos
                if math.hypot(bridge_end.x - bridge_start.x, bridge_end.y - bridge_start.y) > 1e-9:
                    rebuilt.append(
                        _make_linear_move_like(
                            bridge_start,
                            bridge_end,
                            bridge_template,
                            bridge_delta,
                            rebuilt[-1].e_val + bridge_delta,
                            " | rebuilt_infill_bridge",
                        )
                    )
                else:
                    rebuilt[-1].delta_e += bridge_delta
                    rebuilt[-1].e_val += bridge_delta

            rebuilt.append(
                _make_linear_move_like(
                    diag.start_pos,
                    diag.pos,
                    diag,
                    diag.delta_e,
                    (rebuilt[-1].e_val if rebuilt else 0.0) + diag.delta_e,
                    " | rebuilt_infill_diag",
                )
            )
            prev_diag = diag

        tail_moves = moves[diag_idx[-1] + 1:]
        tail_delta = sum(m.delta_e for m in tail_moves)
        if rebuilt and tail_delta:
            rebuilt[-1].delta_e += tail_delta
            rebuilt[-1].e_val += tail_delta
        return rebuilt if len(rebuilt) >= 2 else moves

    def _curve_is_pathological(gc: GlobalCurveCommand, moves: List[MoveCommand]) -> bool:
        ctrl = [gc.start_pos] + gc.control_points
        if len(ctrl) < 2 or not moves:
            return False

        orig_pts = [moves[0].start_pos] + [m.pos for m in moves]
        orig_x = [p.x for p in orig_pts]
        orig_y = [p.y for p in orig_pts]
        orig_z = [p.z for p in orig_pts]
        ctrl_x = [p.x for p in ctrl]
        ctrl_y = [p.y for p in ctrl]
        ctrl_z = [p.z for p in ctrl]

        span_x = max(orig_x) - min(orig_x)
        span_y = max(orig_y) - min(orig_y)
        span_z = max(orig_z) - min(orig_z)
        margin = max(5.0, 0.5 * max(span_x, span_y, span_z, 1.0))

        bbox_bad = (
            min(ctrl_x) < min(orig_x) - margin or
            max(ctrl_x) > max(orig_x) + margin or
            min(ctrl_y) < min(orig_y) - margin or
            max(ctrl_y) > max(orig_y) + margin or
            min(ctrl_z) < min(orig_z) - margin or
            max(ctrl_z) > max(orig_z) + margin
        )
        if bbox_bad:
            return True

        orig_len = 0.0
        for a, b in zip(orig_pts, orig_pts[1:]):
            orig_len += math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)
        if orig_len <= 1e-9:
            return False

        ctrl_len = 0.0
        for a, b in zip(ctrl, ctrl[1:]):
            ctrl_len += math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)
        if ctrl_len > orig_len * 4.0:
            return True

        # Guard against spurious local foldback oscillation in the fitted
        # control polygon (e.g. near-180 deg zig-zags introduced by a singular
        # B-spline solve on a smooth input path).
        if len(ctrl) >= 4 and orig_len > 10.0:
            def _count_reversals(points, cos_thresh: float, min_seg_len: float) -> int:
                count = 0
                prev_v = None
                prev_l = 0.0
                for p0, p1 in zip(points, points[1:]):
                    vx = p1.x - p0.x
                    vy = p1.y - p0.y
                    vz = p1.z - p0.z
                    seg_l = math.sqrt(vx * vx + vy * vy + vz * vz)
                    if seg_l <= 1e-9:
                        continue
                    if prev_v is not None and prev_l >= min_seg_len and seg_l >= min_seg_len:
                        dot = (prev_v[0] * vx + prev_v[1] * vy + prev_v[2] * vz) / (prev_l * seg_l)
                        if dot < cos_thresh:
                            count += 1
                    prev_v = (vx, vy, vz)
                    prev_l = seg_l
                return count

            ctrl_reversals = _count_reversals(ctrl, -0.9, 0.5)
            if ctrl_reversals >= 3:
                orig_reversals = _count_reversals(orig_pts, -0.7, 1e-4)
                if ctrl_reversals > orig_reversals + 2:
                    return True
        return False

    def flush_moves():
        nonlocal buffer, current_type, current_layer, current_subtype, current_source_path_id, current_occ
        if not buffer:
            return

        def _make_gc(move):
            return GlobalCurveCommand(
                type=move.type,
                cmd="SPLINE",
                start_pos=move.start_pos,
                control_points=[move.pos, move.pos, move.pos],  # 起点+重复终点，表示直线
                e_val=move.e_val,
                delta_e=move.delta_e,
                feedrate=move.feedrate,
                line=move.line,
                raw=move.raw or "fallback_linear",
                constraints=[],
                original_moves=[move],
            )

        def _make_polyline_gc(moves, raw_suffix):
            first = moves[0]
            last = moves[-1]
            curve = GlobalCurveCommand(
                type=first.type,
                cmd="POLYLINE",
                start_pos=first.start_pos,
                control_points=[move.pos for move in moves],
                e_val=last.e_val,
                delta_e=sum(move.delta_e for move in moves),
                feedrate=first.feedrate,
                line=first.line,
                raw=(first.raw or "") + raw_suffix,
                constraints=[],
                original_moves=list(moves),
            )
            if preserve_source_e_profile and first.type == "PRINT":
                curve.e_profile = [first.e_val - first.delta_e, *(move.e_val for move in moves)]
            return curve

        work_buffer = _merge_collinear_wall_moves(
            _rebuild_solid_infill_core(_sanitize_solid_infill_endpoints(buffer)),
            preserve_e_rate=preserve_source_e_profile,
        )
        if work_buffer and work_buffer[0].type == "TRAVEL":
            # A travel route may deliberately turn around perimeters or holes.
            # Its source waypoints are therefore a safety contract: emit one
            # exact polyline and give the sampler one continuous time profile
            # instead of independently stopping on every short source edge.
            gc_list = [_make_polyline_gc(work_buffer, " | travel_polyline")]
        elif work_buffer and work_buffer[0].subtype == "FIBER_PRINT":
            # Fiber geometry is authored by the input path (including JSON).
            # Preserve every source vertex and its order. Core owns the
            # continuous timing and 4 ms sampling, but must not fit or blend
            # the fiber stroke, regardless of resin spline settings.
            gc_list = [_make_polyline_gc(work_buffer, " | fiber_source_polyline")]
        elif work_buffer and work_buffer[0].source_path_id is not None:
            # Every externally imported MaterialPath is an authored continuous
            # deposition stroke.  Its interior is still Core geometry.  Do not
            # pass it through the generic short-segment partitioner: that
            # would turn source sampling points into several independently
            # accelerated curves.  Fit the whole source stroke once, retaining
            # corner retreat, B-spline approximation and the shared 4 ms
            # sampler.  A one/two-point path has no B-spline solution; its
            # exact polyline is the only safe single-stroke fallback and still
            # receives one timing law.
            t0 = time.perf_counter()
            gc = planner.fit_global_curve(
                work_buffer,
                corner_angle_deg=corner_angle_deg,
                corner_retreat_ratio=corner_retreat_ratio,
                density=density,
                degree=degree,
                max_fit_points=max_fit_points_per_segment,
                preserve_source_e=preserve_source_e_profile,
            )
            timings["fit_s"] += time.perf_counter() - t0
            _accumulate_fit_profile(planner.last_fit_profile)
            gc_list = [_make_polyline_gc(work_buffer, " | source_continuous_linear_fallback")] if (
                gc is None or _curve_is_pathological(gc, work_buffer)) else [gc]
        elif work_buffer and _is_wall_outline_subtype(work_buffer[0].subtype):
            gc_list = [_make_polyline_gc(work_buffer, " | wall_polyline")]
        elif work_buffer and _should_disable_spline_for_subtype(work_buffer[0].subtype):
            t0 = time.perf_counter()
            gc = planner.fit_global_curve(
                work_buffer,
                corner_angle_deg=corner_angle_deg,
                corner_retreat_ratio=corner_retreat_ratio,
                density=density,
                degree=degree,
                max_fit_points=max_fit_points_per_segment,
                preserve_source_e=preserve_source_e_profile,
            )
            timings["fit_s"] += time.perf_counter() - t0
            _accumulate_fit_profile(planner.last_fit_profile)
            gc_list = [_make_gc(move) for move in work_buffer] if (
                gc is None or _curve_is_pathological(gc, work_buffer)) else [gc]
        else:
            gc_list = []
            for segment_moves, force_linear in _partition_moves_for_export(work_buffer):
                if force_linear and len(segment_moves) >= 3:
                    gc_list.append(
                        _make_polyline_gc(segment_moves, " | short_cluster_polyline")
                    )
                    continue
                if force_linear or len(segment_moves) <= 2:
                    gc_list.extend(_make_gc(move) for move in segment_moves)
                    continue

                t0 = time.perf_counter()
                gc = planner.fit_global_curve(
                    segment_moves,
                    corner_angle_deg=corner_angle_deg,
                    corner_retreat_ratio=corner_retreat_ratio,
                    density=density,
                    degree=degree,
                    max_fit_points=max_fit_points_per_segment,
                    preserve_source_e=preserve_source_e_profile,
                )
                timings["fit_s"] += time.perf_counter() - t0
                _accumulate_fit_profile(planner.last_fit_profile)
                if gc is None or _curve_is_pathological(gc, segment_moves):
                    gc_list.extend(_make_gc(move) for move in segment_moves)
                else:
                    gc_list.append(gc)

        layer = buffer[0].layer if buffer else 0
        subtype = buffer[0].subtype if buffer else "UNKNOWN"
        occ = current_occ if current_occ is not None else _ensure_segment(layer, subtype)
        coast_distance = (
            resin_layer_last_coast_distance_mm
            if buffer[0].raw == "external_npz_resin_layer_last_print"
            else resin_coast_distance_mm
        )
        coasting = ResinCoasting(coast_distance) if (
            coast_distance > 0.0 and current_tool == 2
            and buffer[0].type in ("PRINT", "PRINT_FIT")
            and all(move.delta_e >= 0.0 for move in buffer)
        ) else None
        for idx, gc in enumerate(gc_list):
            _append_sample(
                gc, layer, subtype, occ, mark_path_end=(idx == len(gc_list) - 1),
                coasting=coasting, nominal_e_offset=coasting_e_offsets.get(current_tool, 0.0),
            )
        if coasting is not None:
            _finish_coasting(coasting, layer, subtype, occ)
        buffer = []
        current_type = None
        current_layer = None
        current_subtype = None
        current_source_path_id = None
        current_occ = None

    def _append_resin_z_print_compensation(layer: int, line: int):
        nonlocal resin_z_compensation_appended, resin_z_offset
        if resin_z_compensation_appended:
            return
        resin_z_compensation_appended = True
        if abs(resin_z_print_compensation_mm) <= 1e-9:
            return
        base = last_pose
        if base is None:
            base = CsvRow(seq=0, x=0.0, y=0.0, z=0.0, a=0.0, b=0.0, c=0.0,
                          e=0.0, tool_id=0, move_type="TRAVEL", src_line="0",
                          event_flag=0, event_type="", payload="", trigger_seq=None)
        start_p = Position(base.x, base.y, base.z, base.a, base.b, base.c)
        end_p = Position(base.x, base.y, base.z + resin_z_print_compensation_mm,
                         base.a, base.b, base.c)
        occ = _ensure_segment(layer, "TRAVEL")
        gc = GlobalCurveCommand(
            type="TRAVEL",
            cmd="SPLINE",
            start_pos=start_p,
            control_points=[end_p, end_p, end_p],
            e_val=0.0,
            delta_e=0.0,
            feedrate=600.0,
            line=line,
            raw="resin_z_print_compensation",
            constraints=[],
            original_moves=[],
        )
        _append_sample(
            gc,
            layer,
            "TRAVEL",
            occ,
            injection_block_id=1,
            injection_role=injection_role_map["resin_z_compensation"],
        )
        resin_z_offset = resin_z_print_compensation_mm

    def _append_extrude_wait(
            cmd: ExtrudeWait, layer: int, subtype: str, occ: int, mark_path_end: bool = True,
            injection_block_id: int = -1, injection_role: int = 0,
            timing_category: Optional[str] = None):
        nonlocal seq, processed_rows, last_pose, last_feedrate_mm_min, target_layer_first_traj_category
        if timing_category is None:
            timing_category = "cut" if in_cut_sequence else "wait"
        hold_row = last_pose or CsvRow(
            seq=seq,
            x=0.0,
            y=0.0,
            z=0.0,
            a=0.0,
            b=0.0,
            c=0.0,
            e=0.0,
            tool_id=current_tool,
            move_type="PRINT",
            src_line=str(cmd.line),
            event_flag=0,
            event_type="",
            payload="",
            trigger_seq=None,
        )
        start_e = 0.0 if (cmd.raw or "") == "external_npz_reset_anchor" else hold_row.e
        steps = max(1, int(math.ceil(max(float(cmd.wait_sec), dt) / dt)))
        marker_block_id = injection_block_id
        marker_role = injection_role
        if marker_block_id < 0 and active_injection_block_id > 0:
            marker_block_id = active_injection_block_id
            marker_role = active_injection_role
        elif (
            marker_block_id < 0
            and current_tool == 1
            and pending_tool_change_bridge is not None
            and pending_injection_block_id > 0
        ):
            # Keep stationary fiber waits executed at the lifted tool-change
            # pose before the bridge in tool_change_post so downstream local
            # tool_offset injection does not shift them off the lifted pose.
            marker_block_id = pending_injection_block_id
            marker_role = pending_injection_role
        writer = _writer_for(layer, subtype, occ)
        timing.start_segment(
            path_id=_path_id_for(layer, subtype, occ),
            move_type="PRINT",
            start_seq=seq,
        )
        for i in range(1, steps + 1):
            ratio = i / steps
            planned_time_s = timing.append_trajectory_time(timing_category)
            row = CsvRow(
                seq=seq,
                x=hold_row.x,
                y=hold_row.y,
                z=hold_row.z,
                a=hold_row.a,
                b=hold_row.b,
                c=hold_row.c,
                e=start_e + cmd.delta_e * ratio,
                tool_id=current_tool,
                move_type="PRINT",
                src_line=str(cmd.line),
                event_flag=0,
                event_type="",
                payload="",
                trigger_seq=None,
                path_id=_path_id_for(layer, subtype, occ),
                planned_time_s=planned_time_s,
                injection_block_id=marker_block_id,
                injection_role=marker_role,
            )
            row = _with_layer_progress(row, layer)
            writer.add(row)
            processed_rows += 1
            _maybe_yield()
            seq += 1
            last_pose = row
        timing.finish_segment(
            t_acc_s=0.0,
            t_flat_s=steps * dt,
            t_dec_s=0.0,
            end_seq=seq - 1,
        )
        if (
            target_layer_category_rows is not None
            and int(layer) == _timing_target_layer
        ):
            if target_layer_first_traj_category is None:
                target_layer_first_traj_category = timing_category
            target_layer_category_rows[timing_category] += steps
        if mark_path_end:
            _mark_path_end(layer, subtype, occ)
        if cmd.feedrate > 0:
            last_feedrate_mm_min = cmd.feedrate

    def _feed_mm_s_from_feedrate(feedrate_mm_min: Optional[float]) -> float:
        if feedrate_mm_min is not None and feedrate_mm_min > 0:
            return feedrate_mm_min / 60.0
        if last_feedrate_mm_min is not None and last_feedrate_mm_min > 0:
            return last_feedrate_mm_min / 60.0
        return float(default_feed_mm_s)

    def _next_retract_feedrate(start_idx: int) -> float:
        for next_cmd in parsed_commands[start_idx + 1:]:
            if isinstance(next_cmd, ExtrudeWait) and next_cmd.delta_e < 0.0 and next_cmd.feedrate > 0:
                return next_cmd.feedrate
            if isinstance(next_cmd, MoveCommand) and not next_cmd.is_pure_state_change:
                break
            if isinstance(next_cmd, (ToolChangeCommand, MCommand, ResetECommand)):
                break
        return max(float(default_feed_mm_s), 1e-9) * 60.0

    def _append_cut_sequence(cmd: MCommand, layer: int, subtype: str, occ: int, command_index: int):
        nonlocal last_pose, active_injection_block_id, active_injection_role
        nonlocal pending_injection_block_id, pending_injection_role
        ev = _mcommand_to_event(cmd, current_tool)
        if ev is None:
            return

        injection_block_id = injection_block_by_command_index.get(command_index, -1)
        if injection_block_id > 0:
            active_injection_block_id = injection_block_id
            active_injection_role = injection_role_map["cut_action"]

        is_external_npz_fiber_cut = (
            current_tool == 1
            and external_npz_cut_absolute_e
            and (cmd.raw or "") == "external_npz_cut"
        )
        if is_external_npz_fiber_cut:
            # Keep converter-generated fiber CUT extrusion phases independent
            # from path E and from each other:
            # reset -> CUT -> lift 0..L -> sync -> delay -> reset ->
            # retract 0..-(ratio*L) -> sync -> delay -> reset.
            # CUT stays nonblocking; putting the first reset before it prevents
            # RSI from advancing to an E=0 anchor before the reset handshake.
            lift_mm = max(0.0, float(cut_lift_mm))
            retract_mm = lift_mm * float(cut_retract_ratio)
            lift_feedrate = max(float(default_feed_mm_s), 1e-9) * 60.0
            lift_speed = max(_feed_mm_s_from_feedrate(lift_feedrate), 1e-9)
            retract_feedrate = lift_feedrate
            retract_speed = lift_speed

            def _append_cut_reset_anchor(*, mark_path_end: bool = False):
                _emit_event(_PendingEvent(
                    event_type="extrude_reset",
                    payload=str(current_tool),
                    src_line=cmd.line or 0,
                    tool_id=current_tool,
                ), layer, subtype, occ)
                _append_extrude_wait(ExtrudeWait(
                    type="EXTRUDE_WAIT",
                    wait_sec=dt,
                    delta_e=0.0,
                    feedrate=lift_feedrate,
                    line=cmd.line or 0,
                    layer=layer,
                    subtype=subtype,
                    raw="external_npz_reset_anchor",
                ), layer, subtype, occ, mark_path_end=mark_path_end,
                timing_category="cut")

            _append_cut_reset_anchor()
            active_injection_role = injection_role_map["cut_event"]
            _emit_event(
                replace(
                    ev, payload=cut_sync_payload(ev.payload, expected_syncs=2)),
                layer, subtype, occ)
            active_injection_role = injection_role_map["cut_action"]

            if lift_mm > 1e-9:
                hold_row = last_pose or CsvRow(
                    seq=seq,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    a=0.0,
                    b=0.0,
                    c=0.0,
                    e=0.0,
                    tool_id=current_tool,
                    move_type="TRAVEL",
                    src_line=str(cmd.line),
                    event_flag=0,
                    event_type="",
                    payload="",
                    trigger_seq=None,
                    path_id=_path_id_for(layer, subtype, occ),
                )
                start_p = Position(
                    hold_row.x, hold_row.y, hold_row.z,
                    hold_row.a, hold_row.b, hold_row.c,
                )
                end_p = _cut_lift_end_position(
                    hold_row,
                    lift_mm,
                    align_flat_reference=True,
                )
                lift_gc = GlobalCurveCommand(
                    type="TRAVEL",
                    cmd="SPLINE",
                    start_pos=start_p,
                    control_points=[end_p, end_p, end_p],
                    e_val=lift_mm,
                    delta_e=lift_mm,
                    feedrate=lift_feedrate,
                    line=cmd.line or 0,
                    raw="cut_lift_feed",
                    constraints=[],
                    original_moves=[],
                )
                _append_sample(
                    lift_gc, layer, subtype, occ, mark_path_end=False
                )

            _emit_event(_PendingEvent(
                event_type="extrude_sync",
                payload=sync_payload(current_tool, lift_mm, 30.0),
                src_line=cmd.line or 0,
                tool_id=current_tool,
            ), layer, subtype, occ)

            # retract_delay_s anchors to firmware CUT+lift completion: the
            # sync above is the hard barrier, this hold only starts after the
            # firmware reports both done.
            if cut_retract_delay_s > 1e-9:
                _append_extrude_wait(ExtrudeWait(
                    type="EXTRUDE_WAIT",
                    wait_sec=cut_retract_delay_s,
                    delta_e=0.0,
                    feedrate=lift_feedrate,
                    line=cmd.line or 0,
                    layer=layer,
                    subtype=subtype,
                    raw="external_npz_cut_retract_delay",
                ), layer, subtype, occ, mark_path_end=False, timing_category="cut")


            # The reset at +L makes the proportional retract a separate absolute
            # interval 0..-(ratio*L) instead of allowing it to inherit lift E.
            _append_cut_reset_anchor()
            if retract_mm > 1e-9:
                _append_extrude_wait(ExtrudeWait(
                    type="EXTRUDE_WAIT",
                    wait_sec=retract_mm / retract_speed,
                    delta_e=-retract_mm,
                    feedrate=retract_feedrate,
                    line=cmd.line or 0,
                    layer=layer,
                    subtype=subtype,
                    raw="cut_safety_retract",
                ), layer, subtype, occ, mark_path_end=False, timing_category="cut")

            retract_target_e = 0.0 if retract_mm <= 1e-9 else -retract_mm
            _emit_event(_PendingEvent(
                event_type="extrude_sync",
                payload=sync_payload(current_tool, retract_target_e, 30.0),
                src_line=cmd.line or 0,
                tool_id=current_tool,
            ), layer, subtype, occ)

            # travel_delay_s anchors to firmware retract completion, gating
            # the move to the next path start.
            if cut_travel_delay_s > 1e-9:
                _append_extrude_wait(ExtrudeWait(
                    type="EXTRUDE_WAIT",
                    wait_sec=cut_travel_delay_s,
                    delta_e=0.0,
                    feedrate=retract_feedrate,
                    line=cmd.line or 0,
                    layer=layer,
                    subtype=subtype,
                    raw="external_npz_cut_travel_delay",
                ), layer, subtype, occ, mark_path_end=False, timing_category="cut")

            _append_cut_reset_anchor(mark_path_end=True)
            if injection_block_id > 0:
                active_injection_block_id = -1
                active_injection_role = 0
                pending_injection_block_id = injection_block_id
                pending_injection_role = injection_role_map["cut_post"]
            return

        # Generic GCode keeps its existing E/timing behavior. Fiber CUT lifts
        # return to the flat pose while moving in world +Z.
        active_injection_role = injection_role_map["cut_event"]
        _emit_event(ev, layer, subtype, occ)
        active_injection_role = injection_role_map["cut_action"]

        lift_mm = max(0.0, float(cut_lift_mm))
        # Generic GCode CUT has no sync handshake; the lifted high-hold uses
        # the travel delay as its pause duration.
        wait_s = max(0.0, float(cut_travel_delay_s))
        if current_tool == 1:
            total_retract_mm = lift_mm * float(cut_retract_ratio)
        else:
            total_retract_mm = lift_mm
        if lift_mm <= 1e-9:
            if wait_s > 1e-9:
                _append_extrude_wait(ExtrudeWait(
                    type="EXTRUDE_WAIT",
                    wait_sec=wait_s,
                    delta_e=0.0,
                    feedrate=max(float(default_feed_mm_s), 1e-9) * 60.0,
                    line=cmd.line or 0,
                    layer=layer,
                    subtype=subtype,
                    raw="cut_wait",
                ), layer, subtype, occ, mark_path_end=(total_retract_mm <= 1e-9), timing_category="cut")
            if total_retract_mm > 1e-9:
                retract_feedrate = _next_retract_feedrate(command_index)
                retract_speed = max(_feed_mm_s_from_feedrate(retract_feedrate), 1e-9)
                _append_extrude_wait(ExtrudeWait(
                    type="EXTRUDE_WAIT",
                    wait_sec=total_retract_mm / retract_speed,
                    delta_e=-total_retract_mm,
                    feedrate=retract_feedrate,
                    line=cmd.line or 0,
                    layer=layer,
                    subtype=subtype,
                    raw="cut_safety_retract",
                ), layer, subtype, occ, mark_path_end=True, timing_category="cut")
            if injection_block_id > 0:
                active_injection_block_id = -1
                active_injection_role = 0
                pending_injection_block_id = injection_block_id
                pending_injection_role = injection_role_map["cut_post"]
            return

        hold_row = last_pose or CsvRow(
            seq=seq,
            x=0.0,
            y=0.0,
            z=0.0,
            a=0.0,
            b=0.0,
            c=0.0,
            e=0.0,
            tool_id=current_tool,
            move_type="TRAVEL",
            src_line=str(cmd.line),
            event_flag=0,
            event_type="",
            payload="",
            trigger_seq=None,
            path_id=_path_id_for(layer, subtype, occ),
        )
        start_p = Position(hold_row.x, hold_row.y, hold_row.z, hold_row.a, hold_row.b, hold_row.c)
        end_p = _cut_lift_end_position(
            hold_row,
            lift_mm,
            align_flat_reference=current_tool == 1,
        )
        lift_feedrate = max(float(default_feed_mm_s), 1e-9) * 60.0
        lift_gc = GlobalCurveCommand(
            type="TRAVEL",
            cmd="SPLINE",
            start_pos=start_p,
            control_points=[end_p, end_p, end_p],
            e_val=hold_row.e + lift_mm,
            delta_e=lift_mm,
            feedrate=lift_feedrate,
            line=cmd.line or 0,
            raw="cut_lift_feed",
            constraints=[],
            original_moves=[],
        )
        lift_duration_s = lift_mm / max(_feed_mm_s_from_feedrate(lift_feedrate), 1e-9)
        remaining_wait_s = max(0.0, wait_s - lift_duration_s)
        _append_sample(
            lift_gc,
            layer,
            subtype,
            occ,
            mark_path_end=(remaining_wait_s <= 1e-9 and total_retract_mm <= 1e-9),
        )

        if remaining_wait_s > 1e-9:
            _append_extrude_wait(ExtrudeWait(
                type="EXTRUDE_WAIT",
                wait_sec=remaining_wait_s,
                delta_e=0.0,
                feedrate=lift_feedrate,
                line=cmd.line or 0,
                layer=layer,
                subtype=subtype,
                raw="cut_wait_remaining",
            ), layer, subtype, occ, mark_path_end=(total_retract_mm <= 1e-9), timing_category="cut")

        if total_retract_mm > 1e-9:
            retract_feedrate = _next_retract_feedrate(command_index)
            retract_speed = max(_feed_mm_s_from_feedrate(retract_feedrate), 1e-9)
            _append_extrude_wait(ExtrudeWait(
                type="EXTRUDE_WAIT",
                wait_sec=total_retract_mm / retract_speed,
                delta_e=-total_retract_mm,
                feedrate=retract_feedrate,
                line=cmd.line or 0,
                layer=layer,
                subtype=subtype,
                raw="cut_safety_retract",
            ), layer, subtype, occ, mark_path_end=True, timing_category="cut")
        if injection_block_id > 0:
            active_injection_block_id = -1
            active_injection_role = 0
            pending_injection_block_id = injection_block_id
            pending_injection_role = injection_role_map["cut_post"]

    def _emit_event(
            ev: _PendingEvent, layer: int, subtype: str, occ: int,
            injection_block_id: int = -1, injection_role: int = 0):
        nonlocal seq, processed_rows, last_pose_map, last_pose
        hold_row = last_pose or CsvRow(
            seq=seq,
            x=0.0,
            y=0.0,
            z=0.0,
            a=0.0,
            b=0.0,
            c=0.0,
            e=0.0,
            tool_id=ev.tool_id,
            move_type="TRAVEL",
            src_line=str(ev.src_line),
            event_flag=0,
            event_type="",
            payload="",
            trigger_seq=None,
            path_id=_path_id_for(layer, subtype, occ),
        )
        planned_time_s = timing.append_event_time(ev.event_type, ev.payload, seq)
        if (
            target_layer_events is not None
            and int(layer) == _timing_target_layer
            and ev.event_type
        ):
            target_layer_events.append((ev.event_type, str(ev.payload), seq))
        marker_block_id = injection_block_id
        marker_role = injection_role
        if marker_block_id < 0 and active_injection_block_id > 0:
            marker_block_id = active_injection_block_id
            marker_role = active_injection_role
        row = CsvRow(
            seq=seq,
            x=hold_row.x,
            y=hold_row.y,
            z=hold_row.z,
            a=hold_row.a,
            b=hold_row.b,
            c=hold_row.c,
            e=hold_row.e,
            tool_id=ev.tool_id,
            move_type="EVENT",
            src_line=str(ev.src_line),
            event_flag=1,
            event_type=ev.event_type,
            payload=ev.payload,
            trigger_seq=seq,
            path_id=_path_id_for(layer, subtype, occ),
            planned_time_s=planned_time_s,
            injection_block_id=marker_block_id,
            injection_role=marker_role,
        )
        _writer_for(layer, subtype, occ).add(_with_layer_progress(row, layer))
        processed_rows += 1
        _maybe_yield()
        seq += 1
        last_pose_map[(layer, subtype)] = hold_row
        last_pose = hold_row

    if enable_extrude_wait and enable_travel_extrude_overlap:
        parsed_commands = _overlap_extrude_waits_on_travel(parsed_commands)

    def _append_pending_tool_change_bridge(
            next_pose, layer: int, subtype: str, occ: int, line: int,
            *, mark_path_end: bool = False):
        nonlocal pending_tool_change_bridge, last_pose
        pending = pending_tool_change_bridge
        if pending is None:
            return
        pending_tool_change_bridge = None
        if last_pose is None:
            return
        start_p = Position(
            last_pose.x, last_pose.y, last_pose.z,
            last_pose.a, last_pose.b, last_pose.c,
        )
        end_p = Position(
            next_pose.x, next_pose.y, next_pose.z,
            next_pose.a, next_pose.b, next_pose.c,
        )
        if all(abs(a - b) <= 1e-9 for a, b in zip(
                (start_p.x, start_p.y, start_p.z, start_p.a, start_p.b, start_p.c),
                (end_p.x, end_p.y, end_p.z, end_p.a, end_p.b, end_p.c))):
            return
        bridge_gc = GlobalCurveCommand(
            type="TRAVEL",
            cmd="SPLINE",
            start_pos=start_p,
            control_points=[end_p, end_p, end_p],
            e_val=last_pose.e,
            delta_e=0.0,
            feedrate=default_feed_mm_s * 60.0,
            line=line,
            raw="tool_change_post_bridge",
            constraints=[],
            original_moves=[],
        )
        _append_sample(
            bridge_gc,
            layer,
            subtype,
            occ,
            mark_path_end=mark_path_end,
            injection_block_id=int(pending["block_id"]),
            injection_role=injection_role_map["tool_change_bridge"],
        )

    total_cmds = len(parsed_commands)

    def _is_external_npz_start_xy_travel(cmd) -> bool:
        return (
            isinstance(cmd, MoveCommand)
            and cmd.type == "TRAVEL"
            and not cmd.is_pure_state_change
            and (cmd.raw or "") == "external_npz_start_xy_travel"
        )

    delay_resin_z_compensation = any(
        _is_external_npz_start_xy_travel(cmd)
        for cmd in parsed_commands
    )

    if not delay_resin_z_compensation:
        _append_resin_z_print_compensation(0, 0)

    printed_max_ref_z: Optional[float] = (
        None if _initial_printed_max_z is None else float(_initial_printed_max_z)
    )
    at_cut_lifted_pose: bool = bool(_initial_at_cut_lifted)

    for idx, cmd in enumerate(parsed_commands):
        if progress_callback and total_cmds > 0 and idx % 200 == 0:
            progress_callback(idx / total_cmds)

        raw_print_max_z = _command_print_max_z(cmd)

        # ---- 偏置补偿：对 Tool 1 的所有轨迹应用坐标偏置 ----
        ox = oy = oz = 0.0
        if current_tool == 1 and (
                abs(tool_offset[0]) > 1e-9
                or abs(tool_offset[1]) > 1e-9
                or abs(tool_offset[2]) > 1e-9
        ):
            ox, oy, oz = tool_offset
        if abs(resin_z_offset) > 1e-9:
            oz += resin_z_offset
        if abs(ox) > 1e-9 or abs(oy) > 1e-9 or abs(oz) > 1e-9:
            from .types import Position as _Pos
            if isinstance(cmd, MoveCommand):
                cmd.start_pos = _Pos(
                    cmd.start_pos.x + ox,
                    cmd.start_pos.y + oy,
                    cmd.start_pos.z + oz,
                    cmd.start_pos.a,
                    cmd.start_pos.b,
                    cmd.start_pos.c)
                cmd.pos = _Pos(cmd.pos.x + ox, cmd.pos.y + oy, cmd.pos.z + oz,
                               cmd.pos.a, cmd.pos.b, cmd.pos.c)
            elif isinstance(cmd, GlobalCurveCommand):
                cmd.start_pos = _Pos(
                    cmd.start_pos.x + ox,
                    cmd.start_pos.y + oy,
                    cmd.start_pos.z + oz,
                    cmd.start_pos.a,
                    cmd.start_pos.b,
                    cmd.start_pos.c)
                cmd.control_points = [
                    _Pos(cp.x + ox, cp.y + oy, cp.z + oz, cp.a, cp.b, cp.c)
                    for cp in cmd.control_points
                ]
        # ---- 偏置补偿结束 ----

        cmd_layer = getattr(cmd, "layer", None)
        if split_by_layer_type and isinstance(cmd_layer, int):
            if current_layer is not None and cmd_layer > current_layer:
                flush_moves()
            _finalize_layers_before(cmd_layer)

        # 事件收集：遇到事件前先冲掉当前轨迹段，保证事件贴在后续采样点
        if isinstance(cmd, (ToolChangeCommand, MCommand, ResetECommand)):
            flush_moves()
            if isinstance(cmd, ToolChangeCommand):
                mapped_tool = _map_gcode_tool(cmd.tool)
                injection_block_id = injection_block_by_command_index.get(idx, -1)
                occ = occ_counters.get((cmd.layer, cmd.subtype), 0)
                if occ == 0:
                    occ = _ensure_segment(cmd.layer, cmd.subtype)

                if mapped_tool != current_tool:
                    # Move horizontally into the target head frame before
                    # lifting.  The post-event bridge then starts from this
                    # high pose and ends directly at the next path start.
                    last_row = last_pose
                    if last_row is not None:
                        start_p = Position(
                            last_row.x, last_row.y, last_row.z,
                            last_row.a, last_row.b, last_row.c,
                        )
                        safe_lift = max(0.0, float(tool_change_safe_lift_mm))
                        effective_safe_lift = safe_lift
                        if current_tool == 1 and mapped_tool == 2 and at_cut_lifted_pose:
                            effective_safe_lift = _compute_post_cut_tool_change_safe_lift(
                                start_p.z,
                                printed_max_ref_z,
                                resin_z_offset,
                                float(tool_offset[2]),
                                safe_lift,
                            )
                        sign = 1.0 if mapped_tool == 1 else -1.0
                        horizontal_p = Position(
                            last_row.x + sign * float(tool_offset[0]),
                            last_row.y + sign * float(tool_offset[1]),
                            last_row.z,
                            last_row.a,
                            last_row.b,
                            last_row.c,
                        )
                        if any(
                            abs(a - b) > 1e-9
                            for a, b in zip(
                                (start_p.x, start_p.y, start_p.z),
                                (horizontal_p.x, horizontal_p.y, horizontal_p.z),
                            )
                        ):
                            horizontal_gc = GlobalCurveCommand(
                                type="TRAVEL",
                                cmd="SPLINE",
                                start_pos=start_p,
                                control_points=[
                                    horizontal_p,
                                    horizontal_p,
                                    horizontal_p,
                                ],
                                e_val=last_row.e,
                                delta_e=0.0,
                                feedrate=default_feed_mm_s * 60.0,
                                line=cmd.line,
                                raw="tool_change_pre_offset",
                                constraints=[],
                                original_moves=[],
                            )
                            _append_sample(
                                horizontal_gc,
                                cmd.layer,
                                cmd.subtype,
                                occ,
                                mark_path_end=False,
                                injection_block_id=injection_block_id,
                                injection_role=injection_role_map["tool_change_pre"],
                            )
                        if effective_safe_lift > 1e-9:
                            lifted_p = Position(
                                horizontal_p.x,
                                horizontal_p.y,
                                horizontal_p.z + effective_safe_lift,
                                horizontal_p.a,
                                horizontal_p.b,
                                horizontal_p.c,
                            )
                            lift_gc = GlobalCurveCommand(
                                type="TRAVEL",
                                cmd="SPLINE",
                                start_pos=horizontal_p,
                                control_points=[lifted_p, lifted_p, lifted_p],
                                e_val=last_row.e,
                                delta_e=0.0,
                                feedrate=default_feed_mm_s * 60.0,
                                line=cmd.line,
                                raw="tool_change_safe_lift",
                                constraints=[],
                                original_moves=[],
                            )
                            _append_sample(
                                lift_gc,
                                cmd.layer,
                                cmd.subtype,
                                occ,
                                mark_path_end=False,
                                injection_block_id=injection_block_id,
                                injection_role=injection_role_map["tool_change_pre"],
                            )

                    current_tool = mapped_tool
                    at_cut_lifted_pose = False
                    _emit_event(_PendingEvent(
                        event_type="tool_change_cf" if mapped_tool == 1 else "tool_change_resin",
                        payload=str(mapped_tool),
                        src_line=cmd.line,
                        tool_id=mapped_tool,
                    ), cmd.layer, cmd.subtype, occ,
                        injection_block_id=injection_block_id,
                        injection_role=injection_role_map["tool_change_event"])
                    if injection_block_id > 0:
                        pending_injection_block_id = injection_block_id
                        pending_injection_role = injection_role_map["tool_change_post"]
                        pending_tool_change_bridge = {
                            "block_id": injection_block_id,
                        }
            elif isinstance(cmd, ResetECommand):
                coasting_e_offsets[current_tool] = 0.0
                if last_pose is None and cmd.pose is not None:
                    last_pose = CsvRow(
                        seq=seq,
                        x=cmd.pose.x,
                        y=cmd.pose.y,
                        z=cmd.pose.z,
                        a=cmd.pose.a,
                        b=cmd.pose.b,
                        c=cmd.pose.c,
                        e=cmd.val,
                        tool_id=current_tool,
                        move_type="TRAVEL",
                        src_line=str(cmd.line),
                        event_flag=0,
                        event_type="",
                        payload="",
                        trigger_seq=None,
                    )
                occ = occ_counters.get((cmd.layer, cmd.subtype), 0)
                if occ == 0:
                    occ = _ensure_segment(cmd.layer, cmd.subtype)
                _emit_event(_PendingEvent(
                    event_type="extrude_reset",
                    payload=str(current_tool),
                    src_line=cmd.line,
                    tool_id=current_tool,
                ), cmd.layer, cmd.subtype, occ)
            else:
                occ = occ_counters.get((cmd.layer, cmd.subtype), 0)
                if occ == 0:
                    occ = _ensure_segment(cmd.layer, cmd.subtype)
                if isinstance(cmd, MCommand) and cmd.code.upper() == "CUT":
                    in_cut_sequence = True
                    try:
                        _append_cut_sequence(cmd, cmd.layer, cmd.subtype, occ, idx)
                    finally:
                        in_cut_sequence = False
                    if current_tool == 1 and _mcommand_to_event(cmd, current_tool) is not None:
                        at_cut_lifted_pose = True
                else:
                    ev = _mcommand_to_event(cmd, current_tool)
                    if ev:
                        _emit_event(ev, cmd.layer, cmd.subtype, occ)
            continue

        if isinstance(cmd, ExtrudeWait):
            if not enable_extrude_wait:
                continue
            flush_moves()
            layer = getattr(cmd, "layer", 0)
            subtype = getattr(cmd, "subtype", "UNKNOWN") or "UNKNOWN"
            occ = occ_counters.get((layer, subtype), 0)
            if occ == 0:
                occ = _ensure_segment(layer, subtype)
            _append_extrude_wait(cmd, layer, subtype, occ)
            continue

        # 轨迹分段收集
        if isinstance(cmd, MoveCommand):
            if cmd.is_pure_state_change:
                continue
            at_cut_lifted_pose = False
            if raw_print_max_z is not None:
                printed_max_ref_z = (
                    raw_print_max_z
                    if printed_max_ref_z is None
                    else max(printed_max_ref_z, raw_print_max_z)
                )
            if (
                pending_tool_change_bridge is not None
                and last_pose is not None
                and cmd.type == "TRAVEL"
                and abs(float(cmd.delta_e)) <= 1e-12
            ):
                # Consume the first post-change travel.  Its destination is
                # already expressed in the new tool's frame by the global
                # transform above, so one bridge can go directly there.
                flush_moves()
                occ = _ensure_segment(cmd.layer, cmd.subtype)
                target_pos = cmd.pos
                if (
                    delay_resin_z_compensation
                    and not resin_z_compensation_appended
                    and _is_external_npz_start_xy_travel(cmd)
                ):
                    _append_resin_z_print_compensation(cmd.layer, cmd.line)
                    if abs(float(resin_z_print_compensation_mm)) > 1e-9:
                        target_pos = Position(
                            target_pos.x,
                            target_pos.y,
                            target_pos.z + float(resin_z_print_compensation_mm),
                            target_pos.a,
                            target_pos.b,
                            target_pos.c,
                        )
                _append_pending_tool_change_bridge(
                    target_pos,
                    cmd.layer,
                    cmd.subtype,
                    occ,
                    cmd.line,
                    mark_path_end=True,
                )
                continue
            if pending_tool_change_bridge is not None and last_pose is not None:
                # If a non-travel is the first post-change motion, finish at
                # its start and let the original command continue from there.
                flush_moves()
                occ = _ensure_segment(cmd.layer, cmd.subtype)
                _append_pending_tool_change_bridge(
                    cmd.start_pos,
                    cmd.layer,
                    cmd.subtype,
                    occ,
                    cmd.line,
                )
            if buffer:
                previous = buffer[-1].pos
                if (
                    abs(cmd.start_pos.x - previous.x) > 1e-9
                    or abs(cmd.start_pos.y - previous.y) > 1e-9
                    or abs(cmd.start_pos.z - previous.z) > 1e-9
                    or abs(cmd.start_pos.a - previous.a) > 1e-9
                    or abs(cmd.start_pos.b - previous.b) > 1e-9
                    or abs(cmd.start_pos.c - previous.c) > 1e-9
                ):
                    from .types import Position as _Pos
                    cmd.start_pos = _Pos(
                        previous.x, previous.y, previous.z,
                        previous.a, previous.b, previous.c,
                    )
            if current_type is None and last_pose is not None:
                from .types import Position as _Pos
                if (
                    abs(cmd.start_pos.x - last_pose.x) > 1e-9
                    or abs(cmd.start_pos.y - last_pose.y) > 1e-9
                    or abs(cmd.start_pos.z - last_pose.z) > 1e-9
                    or abs(cmd.start_pos.a - last_pose.a) > 1e-9
                    or abs(cmd.start_pos.b - last_pose.b) > 1e-9
                    or abs(cmd.start_pos.c - last_pose.c) > 1e-9
                ):
                    cmd.start_pos = _Pos(last_pose.x, last_pose.y, last_pose.z,
                                         last_pose.a, last_pose.b, last_pose.c)
            if current_type is None:
                current_type = cmd.type
                current_layer = cmd.layer
                current_subtype = cmd.subtype
                current_source_path_id = cmd.source_path_id
                current_occ = _ensure_segment(cmd.layer, cmd.subtype)
            if (cmd.type != current_type) or (cmd.layer !=
                                              current_layer) or (cmd.subtype != current_subtype) or (
                                                  cmd.source_path_id != current_source_path_id):
                flush_moves()
                current_type = cmd.type
                current_layer = cmd.layer
                current_subtype = cmd.subtype
                current_source_path_id = cmd.source_path_id
                current_occ = _ensure_segment(cmd.layer, cmd.subtype)
            buffer.append(cmd)
            if (
                delay_resin_z_compensation
                and not resin_z_compensation_appended
                and _is_external_npz_start_xy_travel(cmd)
            ):
                flush_moves()
                _append_resin_z_print_compensation(cmd.layer, cmd.line)
            continue

        if isinstance(cmd, GlobalCurveCommand):
            # 如果上游已提供曲线，先冲掉当前 Move 段，再直接采样
            at_cut_lifted_pose = False
            if raw_print_max_z is not None:
                printed_max_ref_z = (
                    raw_print_max_z
                    if printed_max_ref_z is None
                    else max(printed_max_ref_z, raw_print_max_z)
                )
            flush_moves()
            layer = getattr(cmd, "layer", 0)
            subtype = getattr(cmd, "subtype", "UNKNOWN")
            is_lead_in_arc_cmd = (
                cmd.type.startswith("TRAVEL")
                and (cmd.raw or "").split(" |", 1)[0] == "external_npz_fiber_lead_in_arc"
            )
            if is_lead_in_arc_cmd:
                if pending_tool_change_bridge is not None and last_pose is not None:
                    bridge_occ = _ensure_segment(layer, subtype)
                    _append_pending_tool_change_bridge(
                        cmd.start_pos,
                        layer,
                        subtype,
                        bridge_occ,
                        cmd.line,
                        mark_path_end=True,
                    )
                elif last_pose is not None and any(
                    abs(a - b) > 1e-6
                    for a, b in zip(
                        (last_pose.x, last_pose.y, last_pose.z, last_pose.a, last_pose.b, last_pose.c),
                        (cmd.start_pos.x, cmd.start_pos.y, cmd.start_pos.z, cmd.start_pos.a, cmd.start_pos.b, cmd.start_pos.c),
                    )
                ):
                    connector_occ = _ensure_segment(layer, subtype)
                    connector_gc = GlobalCurveCommand(
                        type="TRAVEL",
                        cmd="SPLINE",
                        start_pos=Position(
                            last_pose.x, last_pose.y, last_pose.z,
                            last_pose.a, last_pose.b, last_pose.c,
                        ),
                        control_points=[cmd.start_pos, cmd.start_pos, cmd.start_pos],
                        e_val=last_pose.e,
                        delta_e=0.0,
                        feedrate=default_feed_mm_s * 60.0,
                        line=cmd.line,
                        layer=layer,
                        subtype=subtype,
                        raw="external_npz_fiber_lead_in_connector",
                        constraints=[],
                        original_moves=[],
                    )
                    _append_sample(connector_gc, layer, subtype, connector_occ, mark_path_end=True)
                occ = _ensure_segment(layer, subtype)
            else:
                occ = occ_counters.get((layer, subtype), 0)
                if occ == 0:
                    occ = _ensure_segment(layer, subtype)
                if pending_tool_change_bridge is not None and last_pose is not None:
                    _append_pending_tool_change_bridge(
                        cmd.start_pos,
                        layer,
                        subtype,
                        occ,
                        cmd.line,
                    )
            coast_distance = (
                resin_layer_last_coast_distance_mm
                if cmd.raw == "external_npz_resin_layer_last_print"
                else resin_coast_distance_mm
            )
            coasting = ResinCoasting(coast_distance) if (
                coast_distance > 0.0 and current_tool == 2
                and cmd.type in ("PRINT", "PRINT_FIT") and cmd.delta_e >= 0.0
            ) else None
            _append_sample(
                cmd, layer, subtype, occ, coasting=coasting,
                nominal_e_offset=coasting_e_offsets.get(current_tool, 0.0),
            )
            if coasting is not None:
                _finish_coasting(coasting, layer, subtype, occ)
            continue

    # 文件末尾冲掉残余 Move 段
    flush_moves()

    if split_by_layer_type:
        remaining_layers = sorted(
            {key[0] for key in writers.keys() if isinstance(key, tuple) and len(key) == 3},
        )
        if remaining_layers:
            _finalize_layers_before(max(remaining_layers) + 1)
    else:
        for key in list(writers.keys()):
            _finalize_writer(key)

    if plot_layer_xy and not split_by_layer_type and flat_preview_points:
        t0_plot = time.perf_counter()
        _plot_flat_layer_previews(flat_preview_points, base_root)
        timings["plot_s"] += time.perf_counter() - t0_plot

    if split_by_layer_type and manifest:
        t0 = time.perf_counter()
        manifest_path = os.path.join(base_root, f"{base_name}_manifest.json")
        manifest.sort(
            key=lambda item: (
                int(item.get("start_seq", -1) if item.get("start_seq") is not None else -1),
                int(item.get("end_seq", -1) if item.get("end_seq") is not None else -1),
                int(item.get("layer", 0)),
                str(item.get("type", "")),
                int(item.get("occ", 0)),
            )
        )
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        timings["manifest_s"] += time.perf_counter() - t0

    # Write tool_offset sidecar JSON file
    try:
        offset_file = base_no_ext + ".offset.json"
        with open(offset_file, "w", encoding="utf-8") as f:
            sidecar = {
                "format": core_injection_manifest["format"],
                "schema_version": core_injection_manifest["schema_version"],
                "tool_offset": list(tool_offset),
                "resin_z_print_compensation_mm": float(
                    resin_z_print_compensation_mm
                ),
            }
            if zero_machine_calibration:
                sidecar.update({
                    "injection_state": "base",
                    "offset_kind": "command_compensation",
                    "offset_frame": "calibrated_flat_print_reference",
                    "abc_convention": "KUKA_AZ_BY_CX",
                    "abc_semantics": "relative_to_calibrated_flat_printing_pose",
                    "offset_application": "per_sample_pose_rotated",
                    "calibration_id": None,
                    "injected_at": None,
                })
            json.dump(sidecar, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"[Warning] Failed to write offset sidecar json: {exc}")

    try:
        timing_parent = os.path.dirname(timing_sidecar_path)
        if timing_parent:
            os.makedirs(timing_parent, exist_ok=True)
        timing_summary = timing.summary()
        timing_summary["version"] = 3
        cut_sync_waits = timing.cut_sync_waits(_CUT_FIRMWARE_TIME_S)
        timing_summary["cut_sync_trigger_seqs"] = [
            item["trigger_seq"] for item in cut_sync_waits
        ]
        timing_summary["cut_sync_waits_s"] = [
            item["planned_wait_s"] for item in cut_sync_waits
        ]
        timing_summary["planned_cut_blocking_wait_time_s"] = sum(
            timing_summary["cut_sync_waits_s"]
        )
        timing_summary["planned_cut_overlap_time_s"] = sum(
            min(_CUT_FIRMWARE_TIME_S, item["overlap_s"])
            for item in cut_sync_waits
        )
        timing_summary["cut_retract_delay_s"] = cut_retract_delay_s
        timing_summary["cut_travel_delay_s"] = cut_travel_delay_s
        timing_summary["planned_cut_delay_time_s"] = (
            (cut_retract_delay_s + cut_travel_delay_s)
            * int(timing_summary.get("planned_cut_count", 0))
        )
        # Firmware physical CUT duration per event (K1 7s + dual MOS
        # 2.3s + K2 ~2s). Only the part after the concurrent lift is
        # blocking; the full firmware duration remains diagnostic metadata.
        timing_summary["cut_firmware_time_s"] = _CUT_FIRMWARE_TIME_S
        timing_summary["planned_cut_firmware_time_s"] = (
            _CUT_FIRMWARE_TIME_S
            * int(timing_summary.get("planned_cut_count", 0))
        )
        # Legacy PrintTimingPlan/UiStatus fields: keep the same keys but
        # report the firmware execution time so the displayed/injected
        # totals match the new anchored-delay semantics.
        timing_summary["cut_injected_wait_s"] = _CUT_FIRMWARE_TIME_S
        timing_summary["planned_cut_injected_wait_time_s"] = (
            timing_summary["planned_cut_firmware_time_s"])
        with open(timing_sidecar_path, "w", encoding="utf-8") as f:
            json.dump(timing_summary, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"[Warning] Failed to write timing sidecar json: {exc}")

    timings["timing_sidecar"] = timing_sidecar_path
    timings["planned_total_time_s"] = timing.trajectory_time()
    timings["rows"] = processed_rows
    timings["total_s"] = time.perf_counter() - t_total_start
    if target_layer_category_rows is not None:
        timings["_target_layer_category_rows"] = target_layer_category_rows
        timings["_target_layer_first_traj_category"] = target_layer_first_traj_category
        timings["_target_layer_events"] = target_layer_events
    return timings


def _plot_flat_layer_previews(layer_points: dict, base_root: str) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return

    from pathlib import Path

    out_dir = Path(base_root) / "layer_previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    for layer, points in sorted(layer_points.items()):
        xs, ys = points
        if not xs:
            continue
        layer_num = int(layer)
        fig, ax = plt.subplots(figsize=(12, 12), dpi=300)
        ax.plot(xs, ys, linewidth=0.8, color="#2b2b2b")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_title(f"Layer {layer_num:04d} XY Path")
        ax.grid(True, linewidth=0.3, alpha=0.5)
        fig.savefig(str(out_dir / f"layer_{layer_num:04d}.png"), bbox_inches="tight")
        plt.close(fig)


def _plot_single_layer(entries, base_root: str, stride: int = 5) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return

    import numpy as np
    from pathlib import Path

    if not entries:
        return

    def _resolve_npz_files(base_path: Path):
        if base_path.suffix != ".npz":
            base_path = base_path.with_suffix(".npz")
        if base_path.exists():
            return [base_path]
        prefix = base_path.stem + "_part"
        return sorted([p for p in base_path.parent.glob("*.npz") if p.stem.startswith(prefix)])

    layer = int(entries[0].get("layer", 0))
    xs_all = []
    ys_all = []
    first_seg = True
    for seg in entries:
        base = Path(seg["base_path"]).expanduser().resolve()
        files = _resolve_npz_files(base)
        if not files:
            continue
        for f in files:
            z = np.load(str(f))
            if "x" not in z or "y" not in z or "e" not in z or "move_type" not in z:
                continue
            x = z["x"]
            y = z["y"]
            e = z["e"]
            mt = z["move_type"]
            is_print = (mt == 1) | (mt == 3)
            de = np.diff(e, prepend=e[0])
            is_deposit = is_print & (de > 1e-6)
            x = np.where(is_deposit, x, np.nan)
            y = np.where(is_deposit, y, np.nan)
            if stride > 1:
                x = x[::stride]
                y = y[::stride]
            if not first_seg:
                xs_all.append(np.array([np.nan], dtype=np.float32))
                ys_all.append(np.array([np.nan], dtype=np.float32))
            first_seg = False
            xs_all.append(x)
            ys_all.append(y)

    if not xs_all:
        return

    x = np.concatenate(xs_all)
    y = np.concatenate(ys_all)
    fig, ax = plt.subplots(figsize=(12, 12), dpi=300)
    ax.plot(x, y, linewidth=0.8, color="#2b2b2b")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(f"Layer {layer:04d} XY Path")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    out_dir = Path(base_root) / "layer_previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"layer_{layer:04d}.png"
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def _npz_exporter(output_path: str, rows: List[CsvRow], chunk_size: int) -> None:
    import numpy as np
    base, ext = os.path.splitext(output_path)
    single_path = output_path if ext.lower() == ".npz" else base + ".npz"
    part_base = base if ext.lower() == ".npz" else output_path

    move_type_map = {
        "TRAVEL": 0,
        "PRINT": 1,
        "TRAVEL_FIT": 2,
        "PRINT_FIT": 3,
        "EVENT": 4,
    }
    event_type_map = {
        "": 0,
        "heat_cf": 1,
        "heat_resin": 2,
        "fan_cf": 3,
        "fan_resin": 4,
        "extrude_reset": 5,
        "tool_change_cf": 6,
        "tool_change_resin": 7,
        "cut": 8,
        "extrude_sync": 9,
        "pause_material_change": 10,
    }
    # 使用定长字节串，便于 C++ 侧 cnpy 读取
    move_type_keys = np.array(list(move_type_map.keys()), dtype="S32")
    move_type_vals = np.array(list(move_type_map.values()), dtype=np.uint8)
    event_type_keys = np.array(list(event_type_map.keys()), dtype="S32")
    event_type_vals = np.array(list(event_type_map.values()), dtype=np.uint8)

    n = len(rows)
    start = 0
    part = 0
    while start < n:
        end = min(start + chunk_size, n)
        chunk = rows[start:end]
        seq = np.array([r.seq for r in chunk], dtype=np.uint32)
        x = np.array([r.x for r in chunk], dtype=np.float32)
        y = np.array([r.y for r in chunk], dtype=np.float32)
        z = np.array([r.z for r in chunk], dtype=np.float32)
        a = np.array([r.a for r in chunk], dtype=np.float32)
        b = np.array([r.b for r in chunk], dtype=np.float32)
        c = np.array([r.c for r in chunk], dtype=np.float32)
        e = np.array([r.e for r in chunk], dtype=np.float32)
        tool_id = np.array([r.tool_id for r in chunk], dtype=np.uint8)
        move_type = np.array([move_type_map.get(r.move_type, 255) for r in chunk], dtype=np.uint8)
        src_line = np.array([r.src_line for r in chunk], dtype="S32")
        event_flag = np.array([r.event_flag for r in chunk], dtype=np.uint8)
        event_type = np.array([event_type_map.get(r.event_type, 255)
                              for r in chunk], dtype=np.uint8)
        payload = np.array([str(r.payload) for r in chunk], dtype="S32")
        trigger_seq = np.array(
            [r.trigger_seq if r.trigger_seq is not None else -1 for r in chunk],
            dtype=np.int32,
        )
        layer_index = np.array([r.layer_index for r in chunk], dtype=np.uint32)
        total_layers_arr = np.array([r.total_layers for r in chunk], dtype=np.uint32)
        preview_layer_index = np.array(
            [r.preview_layer_index for r in chunk],
            dtype=np.int32,
        )

        out_path = (
            f"{part_base}_part{part:04d}.npz"
            if n > chunk_size
            else single_path
        )
        np.savez_compressed(
            out_path,
            seq=seq,
            x=x,
            y=y,
            z=z,
            a=a,
            b=b,
            c=c,
            e=e,
            tool_id=tool_id,
            move_type=move_type,
            src_line=src_line,
            event_flag=event_flag,
            event_type=event_type,
            payload=payload,
            trigger_seq=trigger_seq,
            layer_index=layer_index,
            total_layers=total_layers_arr,
            preview_layer_index=preview_layer_index,
            move_type_vocab_keys=move_type_keys,
            move_type_vocab_vals=move_type_vals,
            event_type_vocab_keys=event_type_keys,
            event_type_vocab_vals=event_type_vals,
        )
        start = end
        part += 1


def _map_gcode_tool(gcode_tool: int) -> int:
    """将 GCode 中的 T0/T1 映射到内部工具号：1=纤维(T0)，2=树脂(T1)."""
    if gcode_tool == 0:
        return 1
    if gcode_tool == 1:
        return 2
    return gcode_tool


def _mcommand_to_event(cmd: MCommand, current_tool: int) -> Optional[_PendingEvent]:
    """M 指令映射到事件名/负载；未覆盖的返回 None."""
    code = cmd.code.upper()
    params = cmd.params or {}

    def _get_tool_from_params():
        if "T" in params:
            try:
                return _map_gcode_tool(int(params["T"]))
            except Exception:
                return current_tool
        return current_tool

    tool_id = _get_tool_from_params()
    src_line = cmd.line if cmd.line is not None else -1

    if code in ("M104", "M109"):  # 加热
        if "S" not in params:
            return None
        temp_val = params["S"]
        ev_type = "heat_cf" if tool_id == 1 else "heat_resin"
        return _PendingEvent(ev_type, str(temp_val), src_line, tool_id)

    if code == "M106":  # 风扇
        ev_type = "fan_cf" if tool_id == 1 else "fan_resin"
        return _PendingEvent(ev_type, "1", src_line, tool_id)

    if code == "M107":  # 关风扇
        ev_type = "fan_cf" if tool_id == 1 else "fan_resin"
        return _PendingEvent(ev_type, "0", src_line, tool_id)

    if code == "CUT":
        payload = str(int(params.get("P", 1)))
        return _PendingEvent("cut", payload, src_line, tool_id)

    if code == "PAUSE_MATERIAL_CHANGE":
        raw_payload = str(params.get("P", cmd.raw or "PLA")).strip()[:32]
        return _PendingEvent("pause_material_change", raw_payload or "PLA", src_line, tool_id)

    # 其他 M 指令：忽略（热床等）
    return None
