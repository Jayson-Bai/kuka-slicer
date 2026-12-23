"""Map planar source paths onto a graded surface with KUKA tool orientation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

import numpy as np

from .contracts import SourceNPZ, SurfaceTarget, _PATH_KEY
from .orientation import kuka_abc_for_surface
from .progression import LayerProgression
from .sampling import (
    SurfaceSamplingConfig,
    SurfaceSamplingResult,
    resample_material_paths,
)


@dataclass(frozen=True, slots=True)
class SurfaceMappingPlan:
    """Mapper-owned process choices, separate from the target geometry JSON."""

    progression: LayerProgression
    sampling: SurfaceSamplingConfig = field(default_factory=SurfaceSamplingConfig)

    @classmethod
    def default_for(cls, source: SourceNPZ) -> "SurfaceMappingPlan":
        layers = source.layer_indices
        return cls(LayerProgression(layers[0], layers[-1]))


@dataclass(frozen=True, slots=True)
class MappingResult:
    source: SourceNPZ
    flat_source: SourceNPZ
    alpha_by_layer: dict[int, float]
    source_z_bounds_mm: tuple[float, float]
    mapped_z_bounds_mm: tuple[float, float]
    xy_bounds_mm: tuple[float, float, float, float]
    sampling: SurfaceSamplingResult


def map_source_job(source: SourceNPZ, target: SurfaceTarget, plan: SurfaceMappingPlan) -> MappingResult:
    """Resample deposited paths, then map all R/F/T paths to XYZABC."""

    _validate_domain(source, target)
    sampling = resample_material_paths(source, plan.sampling)
    flat_source = sampling.source
    alpha_by_layer = {layer: plan.progression.alpha(layer) for layer in source.layer_indices}
    source_z_bounds = source.z_bounds_mm
    arrays = {key: value.copy() for key, value in flat_source.arrays.items()}
    for key, original in tuple(arrays.items()):
        match = _PATH_KEY.match(key)
        if not match:
            continue
        array = _with_kuka_orientation_columns(original)
        arrays[key] = array
        alpha = alpha_by_layer[int(match.group(1))]
        valid = np.isfinite(array[..., 0])
        if not np.any(valid):
            continue
        x = array[..., 0][valid]
        y = array[..., 1][valid]
        mapped_height = target.surface.height(x, y)
        array[..., 2][valid] += alpha * mapped_height
        dz_dx, dz_dy = _surface_gradient(target, x, y, alpha)
        a, b, c = kuka_abc_for_surface(dz_dx, dz_dy)
        array[..., 3][valid] = a
        array[..., 4][valid] = b
        array[..., 5][valid] = c
    mapped = SourceNPZ(arrays=arrays, meta=dict(source.meta), source_name=source.source_name)
    mapped_z_bounds = mapped.z_bounds_mm
    if mapped_z_bounds[0] < 0.0:
        raise ValueError(
            "surface mapping would produce negative Z "
            f"(minimum {mapped_z_bounds[0]:.3f} mm); adjust the curve or its surface start layer"
        )
    meta = dict(source.meta)
    _refresh_staged_transition_z_bounds(meta, arrays)
    target_format = str(target.raw_config.get("format", "graded_surface_v1"))
    progression_meta: dict[str, object] = {
        "basis": "logical_layer_index",
        "mode": plan.progression.mode,
        "surface_start_layer": plan.progression.surface_start_layer,
        "surface_return_layer": plan.progression.surface_return_layer,
        "peak_layers": list(plan.progression.peak_layers),
        "alpha_by_layer": {str(key): value for key, value in alpha_by_layer.items()},
    }
    if plan.progression.mode in ("flat_to_curved", "staged_soluble_base_conformal"):
        progression_meta["flat_layers"] = plan.progression.flat_layers
        progression_meta["full_curvature_layers"] = plan.progression.full_curvature_layers
    if plan.progression.support_layer_end is not None:
        progression_meta["support_layer_end"] = plan.progression.support_layer_end
    meta["surface_mapping"] = {
        "format": "surface_mapping_v1",
        "formula": "z_mapped = z_flat + alpha(logical_layer) * H(x,y)",
        "target_surface_format": target_format,
        "target_surface_sha256": _target_digest(target),
        "target_source_file_name": target.source_file_name,
        "target_source_sha256": target.source_sha256,
        "progression": progression_meta,
        "z_validation": "all mapped points must be greater than or equal to 0 mm",
        "xy": "R/F paths resampled in planar XY before analytical surface mapping; T paths preserved",
        "sampling": {
            "format": "surface_material_resampling_v1",
            "scope": "R/F only; T paths are preserved",
            "max_segment_length_mm": plan.sampling.max_segment_length_mm,
            "material_point_count_before": sampling.material_point_count_before,
            "material_point_count_after": sampling.material_point_count_after,
            "resampled_path_count": sampling.resampled_path_count,
            "new_points": "XYZ is sampled on the planar source segment; Z and ABC are recomputed from the analytical surface",
        },
        "extrusion": "preserved_unrecalculated",
        "orientation": {
            "mode": "surface_normal_kuka_zyx",
            "kuka_abc_order": "A=Z,B=Y,C=X",
            "frame": "relative_to_calibrated_flat_printing_pose",
            "tool_work_axis": "+X_TOOL",
            "tool_work_axis_direction": "opposite_upward_surface_normal",
            "roll_reference": "projected_workpiece_+Y_minimum_twist",
            "flat_reference": "+X_TOOL=-Z_BASE,+Y_TOOL=+Y_BASE,+Z_TOOL=+X_BASE",
        },
    }
    mapped = SourceNPZ(arrays=arrays, meta=meta, source_name=source.source_name)
    return MappingResult(
        source=mapped,
        flat_source=flat_source,
        alpha_by_layer=alpha_by_layer,
        source_z_bounds_mm=source_z_bounds,
        mapped_z_bounds_mm=mapped_z_bounds,
        xy_bounds_mm=mapped.xy_bounds_mm,
        sampling=sampling,
    )


def _with_kuka_orientation_columns(array: np.ndarray) -> np.ndarray:
    """Preserve padding and XYZ while normalising mapped path arrays to XYZABC."""

    if array.shape[-1] == 6:
        return np.asarray(array, dtype=np.float64).copy()
    expanded = np.full((*array.shape[:2], 6), np.nan, dtype=np.float64)
    expanded[..., :3] = array
    return expanded


def _surface_gradient(
    target: SurfaceTarget, x: np.ndarray, y: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    dz_dx, dz_dy = target.surface.gradient(x, y)
    return alpha * dz_dx, alpha * dz_dy


def _validate_domain(source: SourceNPZ, target: SurfaceTarget) -> None:
    x_min, y_min, x_max, y_max = source.xy_bounds_mm
    tolerance = 1e-6
    source_model = source.meta.get("source_model")
    source_hash = source_model.get("sha256") if isinstance(source_model, dict) else None
    target_hash = target.source_sha256 or None
    if source_hash and target_hash and source_hash != target_hash:
        raise ValueError("source NPZ was sliced from a different STL than the target surface config")
    # Native Prusa output can intentionally include a skirt, brim, or startup
    # path outside the part projection.  A matching source-model hash is a
    # stronger identity check than those process-path bounds, so keep those
    # paths valid and map them with the same analytical H(x, y) field.
    if source_hash and target_hash and source_hash == target_hash:
        return
    margin = max(0.0, float(target.domain_margin_mm))
    if (
        x_min < -margin - tolerance
        or y_min < -margin - tolerance
        or x_max > target.width_mm + margin + tolerance
        or y_max > target.height_mm + margin + tolerance
    ):
        raise ValueError(
            "source NPZ XY bounds do not fit inside the target surface STL projection "
            f"(source={source.xy_bounds_mm}, target=(0, 0, {target.width_mm}, {target.height_mm}))"
        )


def _refresh_staged_transition_z_bounds(
    meta: dict[str, object],
    arrays: dict[str, np.ndarray],
) -> None:
    """Update PVA max-Z metadata after curved Z mapping so pause lift clears curved peaks."""

    transitions = meta.get("stage_transitions")
    if not isinstance(transitions, list) or not transitions:
        return

    updated_transitions: list[object] = []
    max_pva_z_overall: float | None = None
    for item in transitions:
        if not isinstance(item, dict):
            updated_transitions.append(item)
            continue
        after_layer = item.get("after_layer")
        if not isinstance(after_layer, int):
            updated_transitions.append(dict(item))
            continue
        stage0_z_max = -np.inf
        for key, arr in arrays.items():
            match = _PATH_KEY.match(key)
            if not match:
                continue
            layer_idx = int(match.group(1))
            if layer_idx > after_layer:
                continue
            valid = np.isfinite(arr[..., 2])
            if np.any(valid):
                stage0_z_max = max(stage0_z_max, float(np.max(arr[..., 2][valid])))
        copied = dict(item)
        if np.isfinite(stage0_z_max):
            copied["pva_max_z_mm"] = round(float(stage0_z_max), 4)
            max_pva_z_overall = (
                float(stage0_z_max)
                if max_pva_z_overall is None
                else max(max_pva_z_overall, float(stage0_z_max))
            )
        updated_transitions.append(copied)
    meta["stage_transitions"] = updated_transitions

    if max_pva_z_overall is not None:
        soluble = meta.get("soluble_support")
        if isinstance(soluble, dict):
            soluble = dict(soluble)
            soluble["pva_max_z_mm"] = round(max_pva_z_overall, 4)
            meta["soluble_support"] = soluble


def _target_digest(target: SurfaceTarget) -> str:
    payload = json.dumps(target.raw_config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
