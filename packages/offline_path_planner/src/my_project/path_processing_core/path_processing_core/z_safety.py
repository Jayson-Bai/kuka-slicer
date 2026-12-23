"""Core NPZ export Z-safety boundary verification.

Verifies before writing final Core NPZ outputs that no active tool motion
(including CUT, tool-change pre-lift, bridge travel, and post-change moves)
drops below the already-printed part surface under the existing head-offset
and resin Z compensation contracts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class ZSafetyViolationError(ValueError):
    """Raised when an exported Core trajectory violates the Z safety boundary."""


def _decode_vocab(keys: np.ndarray, vals: np.ndarray) -> dict[int, str]:
    out: dict[int, str] = {}
    for key, val in zip(keys, vals):
        if isinstance(key, (bytes, np.bytes_)):
            text = key.decode("utf-8", errors="replace").rstrip("\x00")
        else:
            text = str(key).rstrip("\x00")
        out[int(val)] = text
    return out


def _code_of(vocab: Mapping[int, str], name: str) -> int | None:
    for code, text in vocab.items():
        if text == name:
            return int(code)
    return None


def _rotated_offset_z(
    b_deg: np.ndarray,
    c_deg: np.ndarray,
    tool_offset: tuple[float, float, float],
) -> np.ndarray:
    """Compute the Z component of KUKA Rz(A)Ry(B)Rx(C) @ tool_offset."""
    ox, oy, oz = (float(tool_offset[0]), float(tool_offset[1]), float(tool_offset[2]))
    if abs(ox) <= 1e-12 and abs(oy) <= 1e-12 and abs(oz) <= 1e-12:
        return np.zeros_like(b_deg, dtype=np.float64)
    b = np.radians(np.asarray(b_deg, dtype=np.float64))
    c = np.radians(np.asarray(c_deg, dtype=np.float64))
    cb = np.cos(b)
    sb = np.sin(b)
    cc = np.cos(c)
    sc = np.sin(c)
    return -sb * ox + cb * sc * oy + cb * cc * oz


def compute_active_part_z(
    z: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    tool_id: np.ndarray,
    event_flag: np.ndarray,
    move_type: np.ndarray,
    role: np.ndarray,
    *,
    move_type_vocab: Mapping[int, str],
    role_vocab: Mapping[int, str],
    tool_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    resin_z_print_compensation_mm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map commanded machine Z back to physical part-reference Z for active tool.

    Returns ``(part_z, effective_resin_z)``. Does not alter any offset rules;
    it applies the inverse of the existing resin Z compensation and pose-rotated
    fiber head offset contracts so both tools are measured in one part Z frame.
    """
    n = len(z)
    z64 = np.asarray(z, dtype=np.float64)
    eff_rz = np.zeros(n, dtype=np.float64)
    rz = float(resin_z_print_compensation_mm)
    comp_code = _code_of(role_vocab, "resin_z_compensation")

    if abs(rz) > 1e-12 and n > 0:
        if comp_code is not None:
            comp_idx = np.flatnonzero(role == comp_code)
        else:
            comp_idx = np.empty(0, dtype=np.int64)
        if comp_idx.size > 0:
            eff_rz[int(comp_idx[-1]) + 1 :] = rz
        else:
            print_codes = [
                code
                for name in ("PRINT", "PRINT_FIT")
                if (code := _code_of(move_type_vocab, name)) is not None
            ]
            if print_codes:
                first_print = np.flatnonzero(
                    (event_flag == 0) & np.isin(move_type, print_codes)
                )
                if first_print.size > 0:
                    eff_rz[int(first_print[0]) :] = rz

    part_z = z64 - eff_rz
    if any(abs(float(v)) > 1e-12 for v in tool_offset):
        fiber_mask = np.asarray(tool_id) == 1
        if np.any(fiber_mask):
            rot_z = _rotated_offset_z(b[fiber_mask], c[fiber_mask], tool_offset)
            part_z[fiber_mask] -= rot_z
    return part_z, eff_rz


def find_spatial_print_mask(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    event_flag: np.ndarray,
    move_type: np.ndarray,
    path_id: np.ndarray,
    role: np.ndarray,
    *,
    move_type_vocab: Mapping[int, str],
    role_vocab: Mapping[int, str],
    motion_eps: float = 1e-6,
) -> np.ndarray:
    """Return a boolean mask of true spatial deposition rows.

    Excludes stationary ExtrudeWait rows (which also carry move_type='PRINT'
    during high-altitude CUT holds, resets, and prime/retract waits) and
    synthetic process/tool-change/CUT roles.
    """
    n = len(z)
    if n == 0:
        return np.zeros(0, dtype=bool)
    print_codes = [
        code
        for name in ("PRINT", "PRINT_FIT")
        if (code := _code_of(move_type_vocab, name)) is not None
    ]
    if not print_codes:
        return np.zeros(n, dtype=bool)

    excluded_roles = [
        code
        for name in (
            "cut_event",
            "cut_action",
            "cut_post",
            "tool_change_pre",
            "tool_change_event",
            "tool_change_bridge",
            "tool_change_post",
            "resin_z_compensation",
        )
        if (code := _code_of(role_vocab, name)) is not None
    ]
    candidate = (event_flag == 0) & np.isin(move_type, print_codes)
    if excluded_roles:
        candidate &= ~np.isin(role, excluded_roles)
    if not np.any(candidate):
        return candidate

    # Keep only rows that belong to a spatial movement step (> motion_eps)
    # within the same path_id so zero-motion ExtrudeWait holds are never
    # mistaken for deposited geometry.
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    z64 = np.asarray(z, dtype=np.float64)
    moving = np.zeros(n, dtype=bool)
    if n >= 2:
        dx = np.diff(x64)
        dy = np.diff(y64)
        dz = np.diff(z64)
        step = np.sqrt(dx * dx + dy * dy + dz * dz)
        same_print_seg = (
            candidate[:-1]
            & candidate[1:]
            & (path_id[:-1] == path_id[1:])
            & (step > motion_eps)
        )
        moving[:-1] |= same_print_seg
        moving[1:] |= same_print_seg
    return candidate & moving


def validate_z_safety_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    move_type_vocab: Mapping[int, str],
    event_type_vocab: Mapping[int, str],
    role_vocab: Mapping[int, str],
    manifest: Mapping[str, Any] | None = None,
    tool_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    resin_z_print_compensation_mm: float = 0.0,
    tool_change_safe_lift_mm: float = 0.0,
    tol_mm: float = 1e-3,
) -> dict[str, Any]:
    """Validate exported Core trajectory arrays against the Z safety boundary.

    Raises ``ZSafetyViolationError`` on any violation.
    """
    n = len(arrays["z"])
    if n == 0:
        return {"ok": True, "rows": 0, "planar_monotonic": True}

    x = np.asarray(arrays["x64"] if "x64" in arrays else arrays["x"], dtype=np.float64)
    y = np.asarray(arrays["y64"] if "y64" in arrays else arrays["y"], dtype=np.float64)
    z = np.asarray(arrays["z64"] if "z64" in arrays else arrays["z"], dtype=np.float64)
    b = np.asarray(arrays["b64"] if "b64" in arrays else arrays["b"], dtype=np.float64)
    c = np.asarray(arrays["c64"] if "c64" in arrays else arrays["c"], dtype=np.float64)
    tool_id = np.asarray(arrays["tool_id"], dtype=np.int32)
    move_type = np.asarray(arrays["move_type"], dtype=np.int32)
    event_flag = np.asarray(arrays["event_flag"], dtype=np.int32)
    event_type = np.asarray(arrays["event_type"], dtype=np.int32)
    path_id = np.asarray(arrays["path_id"], dtype=np.int64)
    layer_index = np.asarray(arrays["layer_index"], dtype=np.int64)
    block_id = np.asarray(arrays["core_injection_block_id"], dtype=np.int32)
    role = np.asarray(arrays["core_injection_role"], dtype=np.int32)
    seq = (
        np.asarray(arrays["seq"], dtype=np.int64)
        if "seq" in arrays
        else np.arange(n, dtype=np.int64)
    )

    part_z, eff_rz = compute_active_part_z(
        z,
        b,
        c,
        tool_id,
        event_flag,
        move_type,
        role,
        move_type_vocab=move_type_vocab,
        role_vocab=role_vocab,
        tool_offset=tool_offset,
        resin_z_print_compensation_mm=resin_z_print_compensation_mm,
    )
    spatial_print = find_spatial_print_mask(
        x,
        y,
        z,
        event_flag,
        move_type,
        path_id,
        role,
        move_type_vocab=move_type_vocab,
        role_vocab=role_vocab,
    )
    has_print = bool(np.any(spatial_print))
    printed_signal = np.where(spatial_print, part_z, -np.inf)
    running_printed_max = np.maximum.accumulate(printed_signal)

    comp_code = _code_of(role_vocab, "resin_z_compensation")
    pre_code = _code_of(role_vocab, "tool_change_pre")
    tc_event_code = _code_of(role_vocab, "tool_change_event")
    bridge_code = _code_of(role_vocab, "tool_change_bridge")
    tc_post_code = _code_of(role_vocab, "tool_change_post")
    cut_event_role_code = _code_of(role_vocab, "cut_event")
    cut_action_role_code = _code_of(role_vocab, "cut_action")
    cut_post_role_code = _code_of(role_vocab, "cut_post")

    tc_resin_ev = _code_of(event_type_vocab, "tool_change_resin")
    tc_cf_ev = _code_of(event_type_vocab, "tool_change_cf")
    cut_ev = _code_of(event_type_vocab, "cut")
    pause_mc_ev = _code_of(event_type_vocab, "pause_material_change")

    # 1. Planar monotonic floor check: when pause_material_change splits a
    # multi-stage job (e.g. Stage 0 PVA support followed by Stage 1 PLA part),
    # validate monotonicity independently inside each stage so intentional
    # cross-stage descent back to Stage 1 Layer 0 is allowed while intra-stage
    # dips remain strictly blocked.
    stage_bounds: list[tuple[int, int]] = []
    if pause_mc_ev is not None:
        pause_indices = np.flatnonzero((event_flag != 0) & (event_type == pause_mc_ev))
        prev_start = 0
        for pause_idx in pause_indices.tolist():
            stage_bounds.append((prev_start, int(pause_idx)))
            prev_start = int(pause_idx) + 1
        stage_bounds.append((prev_start, n))
    else:
        stage_bounds.append((0, n))

    planar_monotonic = False
    stage_monotonic_flags: list[bool] = []
    for stage_start, stage_end in stage_bounds:
        if stage_end <= stage_start:
            continue
        stage_spatial_print = np.zeros(n, dtype=bool)
        stage_spatial_print[stage_start:stage_end] = spatial_print[stage_start:stage_end]
        if not np.any(stage_spatial_print):
            continue
        stage_signal = np.where(stage_spatial_print, part_z, -np.inf)
        stage_running_max = np.maximum.accumulate(stage_signal)
        print_idx = np.flatnonzero(stage_spatial_print)
        print_diffs = part_z[print_idx] - stage_running_max[print_idx]
        stage_planar_monotonic = bool(np.all(print_diffs >= -tol_mm))
        check_start_idx: int | None = int(print_idx[0]) if stage_planar_monotonic else None
        if not stage_planar_monotonic:
            first_pid = int(path_id[int(print_idx[0])])
            part_print_idx = print_idx[path_id[print_idx] != first_pid]
            if part_print_idx.size > 0:
                sub_printed = np.where(
                    stage_spatial_print & (path_id != first_pid), part_z, -np.inf
                )
                sub_running_max = np.maximum.accumulate(sub_printed)
                if bool(
                    np.all(part_z[part_print_idx] - sub_running_max[part_print_idx] >= -tol_mm)
                ):
                    stage_planar_monotonic = True
                    check_start_idx = int(part_print_idx[0])
                    stage_running_max = sub_running_max
        stage_monotonic_flags.append(stage_planar_monotonic)
        if stage_planar_monotonic and check_start_idx is not None:
            check_mask = np.zeros(n, dtype=bool)
            check_mask[check_start_idx:stage_end] = True
            if comp_code is not None:
                check_mask &= role != comp_code
            below = np.flatnonzero(
                check_mask & (part_z < stage_running_max - tol_mm)
            )
            if below.size > 0:
                idx = int(below[0])
                raise ZSafetyViolationError(
                    "Core Z safety boundary violated: active tool dipped below "
                    f"printed height at seq={int(seq[idx])}, layer={int(layer_index[idx])}, "
                    f"tool_id={int(tool_id[idx])}, part_z={part_z[idx]:.4f}mm < "
                    f"printed_max_z={stage_running_max[idx]:.4f}mm"
                )
    if stage_monotonic_flags:
        planar_monotonic = all(stage_monotonic_flags)

    # 2. Universal (planar + curved) fiber CUT -> tool_change_resin checks:
    #    - Never descend between CUT peak and tool_change_resin event;
    #    - Event height must clear printed_max_z + safe_lift for both heads;
    #    - No stray low-altitude tool_change_post spatial travel after bridge.
    safe_lift = max(0.0, float(tool_change_safe_lift_mm))
    cut_event_indices = (
        np.flatnonzero((event_flag != 0) & (event_type == cut_ev))
        if cut_ev is not None
        else np.empty(0, dtype=np.int64)
    )
    tc_resin_indices = (
        np.flatnonzero((event_flag != 0) & (event_type == tc_resin_ev))
        if tc_resin_ev is not None
        else np.empty(0, dtype=np.int64)
    )
    tc_cf_indices = (
        np.flatnonzero((event_flag != 0) & (event_type == tc_cf_ev))
        if tc_cf_ev is not None
        else np.empty(0, dtype=np.int64)
    )

    cut_after_resin_blocks: set[int] = set()
    for ev_idx_raw in tc_resin_indices:
        ev_idx = int(ev_idx_raw)
        prior_cuts = cut_event_indices[cut_event_indices < ev_idx]
        if prior_cuts.size == 0:
            continue
        last_cut_ev = int(prior_cuts[-1])
        # Only check CUT -> tool_change_resin pairs with no intervening print.
        if np.any(spatial_print[last_cut_ev:ev_idx]):
            continue
        cut_bid = int(block_id[last_cut_ev])
        cut_roles = [
            c_code
            for c_code in (cut_event_role_code, cut_action_role_code, cut_post_role_code)
            if c_code is not None
        ]
        if cut_bid > 0 and cut_roles:
            cut_rows = np.flatnonzero(
                (block_id == cut_bid) & np.isin(role, cut_roles)
            )
            cut_rows = cut_rows[(cut_rows >= last_cut_ev) & (cut_rows < ev_idx)]
        else:
            cut_rows = np.arange(last_cut_ev, ev_idx, dtype=np.int64)
        if cut_rows.size == 0:
            continue
        peak_pos = int(cut_rows[int(np.argmax(z[cut_rows]))])
        if peak_pos < ev_idx:
            seg_z = z[peak_pos : ev_idx + 1]
            drops = np.flatnonzero(np.diff(seg_z) < -tol_mm)
            if drops.size > 0:
                bad = peak_pos + int(drops[0]) + 1
                raise ZSafetyViolationError(
                    "Core Z safety boundary violated: post-CUT motion descended "
                    f"before tool_change_resin at seq={int(seq[bad])}, "
                    f"layer={int(layer_index[bad])}, z={z[bad]:.4f}mm < "
                    f"prev_z={z[bad - 1]:.4f}mm (CUT peak z={z[peak_pos]:.4f}mm)"
                )
        tc_bid = int(block_id[ev_idx])
        if tc_bid > 0:
            cut_after_resin_blocks.add(tc_bid)

        if np.isfinite(running_printed_max[ev_idx]):
            printed_ref = float(running_printed_max[ev_idx])
            resin_part_z = float(z[ev_idx] - eff_rz[ev_idx])
            fiber_rot_z = float(
                _rotated_offset_z(
                    np.asarray([b[ev_idx]]),
                    np.asarray([c[ev_idx]]),
                    tool_offset,
                )[0]
            )
            fiber_part_z = resin_part_z - fiber_rot_z
            required = printed_ref + safe_lift
            if resin_part_z < required - tol_mm or fiber_part_z < required - tol_mm:
                raise ZSafetyViolationError(
                    "Core Z safety boundary violated: post-CUT tool_change_resin "
                    f"below printed_max_z + safe_lift at seq={int(seq[ev_idx])}, "
                    f"layer={int(layer_index[ev_idx])}, resin_part_z={resin_part_z:.4f}mm, "
                    f"fiber_part_z={fiber_part_z:.4f}mm, required>={required:.4f}mm"
                )

    # 3. Universal tool-change pre-lift monotonicity & bridge containment checks.
    all_tc_events = sorted(
        int(i) for i in np.concatenate([tc_cf_indices, tc_resin_indices])
    )
    for ev_idx in all_tc_events:
        tc_bid = int(block_id[ev_idx])
        if tc_bid > 0 and pre_code is not None:
            pre_idx = np.flatnonzero((block_id == tc_bid) & (role == pre_code))
        else:
            pre_idx = np.empty(0, dtype=np.int64)
        if pre_idx.size > 0:
            pre_start = int(pre_idx[0])
            origin_idx = pre_start - 1
            while origin_idx >= 0 and int(event_flag[origin_idx]) != 0:
                origin_idx -= 1
            span_start = origin_idx if origin_idx >= 0 else pre_start
            span_z = z[span_start : ev_idx + 1]
            drops = np.flatnonzero(np.diff(span_z) < -tol_mm)
            if drops.size > 0:
                bad = span_start + int(drops[0]) + 1
                raise ZSafetyViolationError(
                    "Core Z safety boundary violated: tool_change_pre descended "
                    f"at seq={int(seq[bad])}, layer={int(layer_index[bad])}, "
                    f"z={z[bad]:.4f}mm < prev_z={z[bad - 1]:.4f}mm"
                )
        if tc_bid > 0 and bridge_code is not None:
            br_idx = np.flatnonzero((block_id == tc_bid) & (role == bridge_code))
            if br_idx.size > 0:
                br_part_z = part_z[br_idx]
                br_floor = min(float(br_part_z[0]), float(br_part_z[-1]))
                br_bad = np.flatnonzero(br_part_z < br_floor - tol_mm)
                if br_bad.size > 0:
                    bad = int(br_idx[int(br_bad[0])])
                    raise ZSafetyViolationError(
                        "Core Z safety boundary violated: tool_change_bridge dipped "
                        f"below endpoint floor at seq={int(seq[bad])}, "
                        f"layer={int(layer_index[bad])}, part_z={part_z[bad]:.4f}mm < "
                        f"floor={br_floor:.4f}mm"
                    )
                if tc_bid in cut_after_resin_blocks and tc_post_code is not None:
                    post_idx = np.flatnonzero(
                        (block_id == tc_bid)
                        & (role == tc_post_code)
                        & (event_flag == 0)
                    )
                    if post_idx.size >= 2:
                        px = x[post_idx]
                        py = y[post_idx]
                        pz = z[post_idx]
                        post_travel = float(
                            np.sum(
                                np.sqrt(
                                    np.diff(px) ** 2
                                    + np.diff(py) ** 2
                                    + np.diff(pz) ** 2
                                )
                            )
                        )
                        if post_travel > 1e-3:
                            bad = int(post_idx[0])
                            raise ZSafetyViolationError(
                                "Core Z safety boundary violated: unexpected spatial "
                                f"tool_change_post travel ({post_travel:.3f}mm) after "
                                f"post-CUT bridge at seq={int(seq[bad])}, "
                                f"layer={int(layer_index[bad])}"
                            )

    return {
        "ok": True,
        "rows": n,
        "planar_monotonic": planar_monotonic,
        "has_print": has_print,
        "printed_max_part_z": (
            float(running_printed_max[-1]) if has_print else None
        ),
    }


def validate_z_safety_npz(
    npz_path: str | Path,
    *,
    tool_offset: tuple[float, float, float] | None = None,
    resin_z_print_compensation_mm: float | None = None,
    tool_change_safe_lift_mm: float | None = None,
    tol_mm: float = 1e-3,
) -> dict[str, Any]:
    """Load an exported Core NPZ archive and validate its Z safety boundary."""
    path = Path(npz_path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    move_type_vocab = _decode_vocab(
        arrays["move_type_vocab_keys"], arrays["move_type_vocab_vals"]
    )
    event_type_vocab = _decode_vocab(
        arrays["event_type_vocab_keys"], arrays["event_type_vocab_vals"]
    )
    role_vocab = _decode_vocab(
        arrays["core_injection_role_vocab_keys"],
        arrays["core_injection_role_vocab_vals"],
    )
    manifest: dict[str, Any] = {}
    if "core_injection_manifest" in arrays:
        manifest = json.loads(str(arrays["core_injection_manifest"].item()))
    base_params = manifest.get("base_parameters", {}) if isinstance(manifest, dict) else {}
    if tool_offset is None:
        raw_offset = base_params.get("tool_offset", (0.0, 0.0, 0.0))
        tool_offset = (
            float(raw_offset[0]),
            float(raw_offset[1]),
            float(raw_offset[2]),
        )
    if resin_z_print_compensation_mm is None:
        resin_z_print_compensation_mm = float(
            base_params.get("resin_z_print_compensation_mm", 0.0)
        )
    if tool_change_safe_lift_mm is None:
        tool_change_safe_lift_mm = float(
            base_params.get("tool_change_safe_lift_mm", 0.0)
        )
    return validate_z_safety_arrays(
        arrays,
        move_type_vocab=move_type_vocab,
        event_type_vocab=event_type_vocab,
        role_vocab=role_vocab,
        manifest=manifest,
        tool_offset=tool_offset,
        resin_z_print_compensation_mm=resin_z_print_compensation_mm,
        tool_change_safe_lift_mm=tool_change_safe_lift_mm,
        tol_mm=tol_mm,
    )
