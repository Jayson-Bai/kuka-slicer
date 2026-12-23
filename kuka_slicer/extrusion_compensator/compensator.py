"""Replace existing cumulative E arrays after a Z-only surface mapping.

The source NPZ contract stores cumulative E values on the same padded
``(path, point)`` grid as each material path.

Two modes are supported:
- When ``target`` (an analytical ``SurfaceTarget``) is provided, resin (``R``)
  positive E increments are scaled by the exact local vertical layer-thickness
  ratio ``dh_z(x_mid, y_mid) / h_flat`` between adjacent mapped logical resin
  layers (exact 3-D volume conservation under XY-preserving Z mapping, where
  ``dA_surface * dn = (dA_xy / cos θ) * (dh_z * cos θ) = dA_xy * dh_z``),
  bounded to ``[min_thickness_ratio, max_thickness_ratio]``.  Continuous fiber
  (``F``) is inextensible and always uses the 3-D segment arc-length ratio.
  ``core_processing.source_e_profile_mode = "piecewise_preserve_v1"`` is also
  attached so Core's B-spline fitter preserves variable local ``dE/ds``.
- When ``target`` is omitted, legacy ``arc_length_ratio_v1`` scaling is used
  for backward compatibility with two-argument callers.

Zero/negative increments (such as zero-E boundary connectors and retractions)
are always preserved verbatim, and missing ``_E`` arrays are never invented.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..surface_mapper.contracts import SourceNPZ, SurfaceTarget


_EXTRUSION_KEY = re.compile(r"^(layer_(\d{4,})_([RF]))_E$")
_RESIN_PATH_KEY = re.compile(r"^layer_(\d{4,})_R$")
_LENGTH_TOLERANCE_MM = 1e-12
DEFAULT_MIN_THICKNESS_RATIO = 0.2
DEFAULT_MAX_THICKNESS_RATIO = 2.5


@dataclass(frozen=True, slots=True)
class ExtrusionCompensationResult:
    """A compensated NPZ job and compact diagnostics for callers/UI."""

    source: "SourceNPZ"
    replaced_arrays: tuple[str, ...]
    positive_segment_count: int
    mean_length_ratio: float | None
    max_length_ratio: float | None
    mode: str = "arc_length_ratio_v1"
    min_thickness_ratio: float | None = None
    mean_thickness_ratio: float | None = None
    max_thickness_ratio: float | None = None
    min_local_layer_height_mm: float | None = None
    max_local_layer_height_mm: float | None = None
    clamped_segment_count: int = 0


def compensate_extrusion(
    flat_source: "SourceNPZ",
    curved_source: "SourceNPZ",
    *,
    target: "SurfaceTarget | None" = None,
    alpha_by_layer: Mapping[int, float] | None = None,
    min_thickness_ratio: float = DEFAULT_MIN_THICKNESS_RATIO,
    max_thickness_ratio: float = DEFAULT_MAX_THICKNESS_RATIO,
) -> ExtrusionCompensationResult:
    """Return ``curved_source`` with every existing material E array replaced.

    The two jobs must be the same path job before/after geometry mapping: path
    keys, padded shapes, XY values, and finite-row layout must agree.  Only Z
    is allowed to differ.  This makes a same-name E replacement unambiguous.
    """

    min_bound = float(min_thickness_ratio)
    max_bound = float(max_thickness_ratio)
    if (
        not math.isfinite(min_bound)
        or not math.isfinite(max_bound)
        or min_bound <= 0.0
        or min_bound > max_bound
    ):
        raise ValueError(
            "thickness ratio bounds must satisfy 0 < min_thickness_ratio <= max_thickness_ratio"
        )

    use_local_thickness = target is not None
    resolved_alphas: dict[int, float] = {}
    resin_layer_step: dict[int, tuple[float, float]] = {}
    if use_local_thickness:
        resolved_alphas = _resolve_alpha_by_layer(curved_source, alpha_by_layer)
        resin_layer_step = _resin_layer_thickness_steps(flat_source, resolved_alphas)

    arrays = {key: value.copy() for key, value in curved_source.arrays.items()}
    replaced: list[str] = []
    length_ratios: list[float] = []
    thickness_ratios: list[float] = []
    raw_thickness_ratios: list[float] = []
    local_heights_mm: list[float] = []
    clamped_segment_count = 0
    positive_segment_count = 0
    flat_e_keys = {key for key in flat_source.arrays if _EXTRUSION_KEY.match(key)}
    curved_e_keys = {key for key in curved_source.arrays if _EXTRUSION_KEY.match(key)}
    if flat_e_keys != curved_e_keys:
        raise ValueError("flat and curved NPZ must contain the same extrusion array keys")

    for key in sorted(flat_e_keys):
        match = _EXTRUSION_KEY.match(key)
        assert match is not None
        path_key = match.group(1)
        layer_index = int(match.group(2))
        material = match.group(3)
        flat_path = _paired_path_array(flat_source, curved_source, path_key)
        curved_path = curved_source.arrays[path_key]
        flat_e = flat_source.arrays[key]
        curved_e = curved_source.arrays[key]
        _validate_extrusion_grid(key, flat_e, flat_path)
        _validate_extrusion_grid(key, curved_e, curved_path)
        _validate_same_extrusion_layout(key, flat_e, curved_e)

        layer_thickness_params = (
            resin_layer_step.get(layer_index)
            if (use_local_thickness and material == "R")
            else None
        )

        compensated = np.array(curved_e, dtype=np.float64, copy=True)
        for path_index in range(flat_path.shape[0]):
            point_count = _point_count(flat_path[path_index])
            if point_count == 0:
                continue
            flat_points = flat_path[path_index, :point_count, :3]
            curved_points = curved_path[path_index, :point_count, :3]
            original_e = flat_e[path_index, :point_count]
            new_e = compensated[path_index, :point_count]
            new_e[0] = original_e[0]
            if point_count == 1:
                continue

            delta_e_arr = np.diff(original_e)
            flat_lengths = np.linalg.norm(np.diff(flat_points, axis=0), axis=1)
            curved_lengths = np.linalg.norm(np.diff(curved_points, axis=0), axis=1)

            local_dz_arr: np.ndarray | None = None
            raw_thick_arr: np.ndarray | None = None
            applied_thick_arr: np.ndarray | None = None
            if layer_thickness_params is not None:
                assert target is not None
                h_flat, delta_alpha = layer_thickness_params
                mid_xy = 0.5 * (flat_points[:-1, :2] + flat_points[1:, :2])
                surface_h = np.asarray(
                    target.surface.height(mid_xy[:, 0], mid_xy[:, 1]),
                    dtype=np.float64,
                )
                local_dz_arr = h_flat + delta_alpha * surface_h
                raw_thick_arr = local_dz_arr / h_flat
                applied_thick_arr = np.clip(raw_thick_arr, min_bound, max_bound)

            for seg_index in range(point_count - 1):
                point_index = seg_index + 1
                delta_e = float(delta_e_arr[seg_index])
                if delta_e <= 0.0:
                    new_e[point_index] = new_e[point_index - 1] + delta_e
                    continue
                flat_length = float(flat_lengths[seg_index])
                curved_length = float(curved_lengths[seg_index])
                if flat_length <= _LENGTH_TOLERANCE_MM:
                    if curved_length > _LENGTH_TOLERANCE_MM:
                        raise ValueError(
                            f"{key} path {path_index} segment {point_index} has positive E but zero flat length"
                        )
                    length_ratio = 1.0
                else:
                    length_ratio = curved_length / flat_length
                length_ratios.append(length_ratio)

                if applied_thick_arr is not None:
                    assert raw_thick_arr is not None and local_dz_arr is not None
                    raw_ratio = float(raw_thick_arr[seg_index])
                    applied_ratio = float(applied_thick_arr[seg_index])
                    local_dz = float(local_dz_arr[seg_index])
                    raw_thickness_ratios.append(raw_ratio)
                    thickness_ratios.append(applied_ratio)
                    local_heights_mm.append(local_dz)
                    if raw_ratio < min_bound - 1e-12 or raw_ratio > max_bound + 1e-12:
                        clamped_segment_count += 1
                    scale = applied_ratio
                else:
                    scale = length_ratio

                new_e[point_index] = new_e[point_index - 1] + delta_e * scale
                positive_segment_count += 1
        arrays[key] = compensated
        replaced.append(key)

    meta = dict(curved_source.meta)
    mapping = meta.get("surface_mapping")
    if use_local_thickness:
        mode = "local_layer_thickness_v1"
        if isinstance(mapping, dict):
            mapping = dict(mapping)
            mapping["extrusion"] = "local_layer_thickness_compensated"
            meta["surface_mapping"] = mapping
        min_thick = float(np.min(thickness_ratios)) if thickness_ratios else None
        mean_thick = float(np.mean(thickness_ratios)) if thickness_ratios else None
        max_thick = float(np.max(thickness_ratios)) if thickness_ratios else None
        min_raw_thick = float(np.min(raw_thickness_ratios)) if raw_thickness_ratios else None
        max_raw_thick = float(np.max(raw_thickness_ratios)) if raw_thickness_ratios else None
        min_h = float(np.min(local_heights_mm)) if local_heights_mm else None
        max_h = float(np.max(local_heights_mm)) if local_heights_mm else None
        meta["extrusion_compensation"] = {
            "format": mode,
            "formula": (
                "resin: positive_delta_E_curved = positive_delta_E_flat * "
                "clip((h_flat + (alpha_l - alpha_prev) * H(x_mid, y_mid)) / h_flat, "
                "min_thickness_ratio_bound, max_thickness_ratio_bound); "
                "fiber: positive_delta_E_curved = positive_delta_E_flat * "
                "(segment_length_curved_mm / segment_length_flat_mm)"
            ),
            "replaced_arrays": replaced,
            "zero_or_negative_delta_E": "preserved",
            "does_not_create_missing_E_arrays": True,
            "min_thickness_ratio_bound": min_bound,
            "max_thickness_ratio_bound": max_bound,
            "min_raw_thickness_ratio": min_raw_thick,
            "max_raw_thickness_ratio": max_raw_thick,
            "min_thickness_ratio": min_thick,
            "mean_thickness_ratio": mean_thick,
            "max_thickness_ratio": max_thick,
            "min_local_layer_height_mm": min_h,
            "max_local_layer_height_mm": max_h,
            "clamped_segment_count": clamped_segment_count,
            "scope": "exact_height_field_volume_for_resin_and_3d_arc_length_for_fiber",
        }
        if any(key.endswith("_R_E") for key in replaced) and "core_processing" not in meta:
            # Ensure Core B-spline fitting preserves the spatially varying dE/ds
            # profile instead of averaging total delta_E uniformly across a curve.
            meta["core_processing"] = {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            }
    else:
        mode = "arc_length_ratio_v1"
        min_thick = mean_thick = max_thick = min_h = max_h = None
        if isinstance(mapping, dict):
            mapping = dict(mapping)
            mapping["extrusion"] = "arc_length_ratio_compensated"
            meta["surface_mapping"] = mapping
        meta["extrusion_compensation"] = {
            "format": mode,
            "formula": "positive_delta_E_curved = positive_delta_E_flat * (segment_length_curved_mm / segment_length_flat_mm)",
            "replaced_arrays": replaced,
            "zero_or_negative_delta_E": "preserved",
            "does_not_create_missing_E_arrays": True,
            "scope": "path_length_only; bead_cross_section_and_orientation_are_not_compensated",
        }
    compensated_source = type(curved_source)(
        arrays=arrays,
        meta=meta,
        source_name=curved_source.source_name,
    )
    return ExtrusionCompensationResult(
        source=compensated_source,
        replaced_arrays=tuple(replaced),
        positive_segment_count=positive_segment_count,
        mean_length_ratio=float(np.mean(length_ratios)) if length_ratios else None,
        max_length_ratio=float(np.max(length_ratios)) if length_ratios else None,
        mode=mode,
        min_thickness_ratio=min_thick,
        mean_thickness_ratio=mean_thick,
        max_thickness_ratio=max_thick,
        min_local_layer_height_mm=min_h,
        max_local_layer_height_mm=max_h,
        clamped_segment_count=clamped_segment_count,
    )


def _resolve_alpha_by_layer(
    curved_source: "SourceNPZ",
    explicit: Mapping[int, float] | None,
) -> dict[int, float]:
    if explicit is not None:
        return {int(layer): float(alpha) for layer, alpha in explicit.items()}
    mapping = curved_source.meta.get("surface_mapping")
    progression = mapping.get("progression") if isinstance(mapping, dict) else None
    raw = progression.get("alpha_by_layer") if isinstance(progression, dict) else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            "local layer-thickness compensation requires alpha_by_layer "
            "(passed explicitly or in curved_source.meta['surface_mapping']['progression'])"
        )
    return {int(layer): float(alpha) for layer, alpha in raw.items()}


def _stage_first_layers(meta: Mapping[str, object]) -> set[int]:
    """Return logical layer indices that begin a new material stage."""

    first_layers: set[int] = set()
    stages = meta.get("material_stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, Mapping):
                continue
            lrange = stage.get("layer_range")
            if isinstance(lrange, (list, tuple)) and len(lrange) == 2:
                try:
                    first_layers.add(int(lrange[0]))
                except (TypeError, ValueError):
                    pass
    transitions = meta.get("stage_transitions")
    if isinstance(transitions, list):
        for transition in transitions:
            if isinstance(transition, Mapping) and isinstance(transition.get("next_layer"), int):
                first_layers.add(int(transition["next_layer"]))
    return first_layers


def _resin_layer_thickness_steps(
    flat_source: "SourceNPZ",
    alpha_by_layer: Mapping[int, float],
) -> dict[int, tuple[float, float]]:
    """Return ``{layer_index: (h_flat_mm, delta_alpha)}`` for resin layers.

    Respects multi-stage material boundaries recorded in ``meta["material_stages"]``
    and ``meta["stage_transitions"]``: when a new stage continues stacked above the
    previous stage (e.g. Route B conformal PLA on top of a curved PVA base), the
    inter-stage Z delta is used directly; when a new stage resets Z back down to
    the build plate, thickness calculation restarts cleanly at the stage boundary.
    """

    ref_z: dict[int, float] = {}
    for key, value in flat_source.arrays.items():
        match = _RESIN_PATH_KEY.match(key)
        if not match:
            continue
        arr = np.asarray(value, dtype=np.float64)
        valid = np.isfinite(arr[..., 2])
        if np.any(valid):
            ref_z[int(match.group(1))] = float(np.median(arr[..., 2][valid]))

    stage_starts = _stage_first_layers(flat_source.meta)
    ordered = sorted(ref_z)
    steps: dict[int, tuple[float, float]] = {}
    for pos, layer in enumerate(ordered):
        if layer not in alpha_by_layer:
            raise ValueError(f"missing alpha_by_layer entry for resin layer {layer}")
        curr_z = ref_z[layer]
        curr_alpha = float(alpha_by_layer[layer])
        if pos == 0:
            prev_z = 0.0
            prev_alpha = 0.0
        else:
            prev_layer = ordered[pos - 1]
            prev_z = ref_z[prev_layer]
            prev_alpha = float(alpha_by_layer[prev_layer])
            if layer in stage_starts and curr_z <= prev_z + _LENGTH_TOLERANCE_MM:
                prev_z = 0.0
                prev_alpha = curr_alpha
        h_flat = curr_z - prev_z
        if not math.isfinite(h_flat) or h_flat <= _LENGTH_TOLERANCE_MM:
            raise ValueError(
                f"resin layer {layer} has non-positive flat thickness ({h_flat:.6f} mm)"
            )
        steps[layer] = (h_flat, curr_alpha - prev_alpha)
    return steps


def _paired_path_array(
    flat_source: "SourceNPZ", curved_source: "SourceNPZ", key: str
) -> np.ndarray:
    flat_path = flat_source.arrays.get(key)
    curved_path = curved_source.arrays.get(key)
    if flat_path is None or curved_path is None:
        raise ValueError(f"flat and curved NPZ must both contain path array {key}")
    if flat_path.shape[:2] != curved_path.shape[:2]:
        raise ValueError(f"flat and curved path array shapes differ for {key}")
    flat_valid = np.isfinite(flat_path[..., 0])
    curved_valid = np.isfinite(curved_path[..., 0])
    if not np.array_equal(flat_valid, curved_valid):
        raise ValueError(f"flat and curved NPZ use different padding for {key}")
    if not np.array_equal(flat_path[..., :2], curved_path[..., :2], equal_nan=True):
        raise ValueError(f"flat and curved NPZ differ in XY for {key}")
    return flat_path


def _validate_extrusion_grid(key: str, extrusion: np.ndarray, path: np.ndarray) -> None:
    expected = path.shape[:2]
    if extrusion.shape != expected:
        raise ValueError(f"{key} shape must match {key[:-2]} path and point dimensions")
    valid = np.isfinite(path[..., 0])
    if not np.array_equal(np.isfinite(extrusion), valid):
        raise ValueError(f"{key} finite values must match its path-point padding")


def _validate_same_extrusion_layout(key: str, flat_e: np.ndarray, curved_e: np.ndarray) -> None:
    if flat_e.shape != curved_e.shape:
        raise ValueError(f"flat and curved extrusion array shapes differ for {key}")
    if not np.array_equal(np.isfinite(flat_e), np.isfinite(curved_e)):
        raise ValueError(f"flat and curved NPZ use different extrusion padding for {key}")


def _point_count(path: np.ndarray) -> int:
    return int(np.isfinite(path[:, 0]).sum())
