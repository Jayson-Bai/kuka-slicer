"""Run the full external NPZ to system NPZ conversion."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

import numpy as np

from path_processing_core.head_calibration import (
    DEFAULT_DATA_ROOT,
    DEFAULT_HEAD_CALIBRATION_PATH,
    load_head_calibration,
)
from path_processing_core.npz_exporter import export_npz
from path_processing_core.parallel_npz_exporter import export_npz_parallel_by_layer

from .converter import source_job_to_parsed_commands
from .dense_fiber_detection import detect_dense_fiber_covered_resin_layers
from .process_params import ProcessParams
from .source_gcode import load_source_gcode, with_fiber_paths
from .source_npz import SourceJob, load_source_npz


_SURFACE_MAPPED_DEFAULT_DENSITY = 4
_SOURCE_E_PROFILE_MODE = "piecewise_preserve_v1"
_ZERO_E_CONNECTOR_SEMANTICS = "print_context_constant_e"
_PRINT_JOB_FORMAT = "kuka_print_job_v1"
_CONFORMAL_JOB_KIND = "conformal_honeycomb"
_SOLID_EXPERIMENT_JOB_KIND = "solid_double_sine"


def _commands_support_parallel_layers(commands) -> bool:
    """Return whether parsed commands form >= 2 non-decreasing logical layers."""
    previous_layer: int | None = None
    distinct_layers = 0
    for command in commands:
        layer = int(getattr(command, "layer", 0) or 0)
        if previous_layer is not None and layer < previous_layer:
            return False
        if layer != previous_layer:
            distinct_layers += 1
            previous_layer = layer
    return distinct_layers >= 2


def _parallel_worker_budget() -> int:
    """Use at most the CPU allowance configured by the desktop launcher."""

    available = max(1, os.cpu_count() or 1)
    requested = os.environ.get("KUKA_SLICER_MAX_CPU_CORES", "").strip()
    if requested:
        try:
            return max(1, min(available, int(requested)))
        except ValueError:
            pass
    return max(1, available * 85 // 100)


def _uses_preserved_source_e_profile(job: SourceJob) -> bool:
    """Resolve the explicit conformal-only Core E preservation contract."""
    core_processing = job.meta.get("core_processing")
    if core_processing is None:
        return False
    if not isinstance(core_processing, dict):
        raise ValueError("core_processing metadata must be an object")
    mode = core_processing.get("source_e_profile_mode")
    if mode != _SOURCE_E_PROFILE_MODE:
        raise ValueError(
            "unsupported core source_e_profile_mode "
            f"{mode!r}; expected {_SOURCE_E_PROFILE_MODE!r}"
        )
    if core_processing.get("zero_e_connector_semantics") != _ZERO_E_CONNECTOR_SEMANTICS:
        raise ValueError(
            "piecewise_preserve_v1 requires "
            f"zero_e_connector_semantics={_ZERO_E_CONNECTOR_SEMANTICS!r}"
        )

    require_all_materials = job.meta.get("conformal_lattice_path_bridge") is not None
    has_resin_paths = any(layer.resin_paths for layer in job.layers)
    for layer in job.layers:
        required_paths = (
            (*layer.resin_paths, *layer.fiber_paths)
            if (require_all_materials or not has_resin_paths)
            else tuple(layer.resin_paths)
        )
        for material_path in required_paths:
            extrusion = material_path.extrusion
            if extrusion is None or np.asarray(extrusion).ndim != 1:
                raise ValueError("piecewise_preserve_v1 requires an explicit E array for every material path")
            if len(extrusion) != len(material_path.points):
                raise ValueError("piecewise_preserve_v1 E array length must match its path point count")
        if not require_all_materials and has_resin_paths:
            for material_path in layer.fiber_paths:
                extrusion = material_path.extrusion
                if extrusion is None:
                    continue
                if np.asarray(extrusion).ndim != 1:
                    raise ValueError("piecewise_preserve_v1 fiber E array must be one-dimensional")
                if len(extrusion) != len(material_path.points):
                    raise ValueError("piecewise_preserve_v1 E array length must match its path point count")
    return True


def _print_job_manifest(job: SourceJob) -> dict[str, object] | None:
    """Build the runtime contract for validated surface-oriented Core NPZs."""

    bridge = job.meta.get("conformal_lattice_path_bridge")
    if bridge is None:
        return None
    if not isinstance(bridge, dict):
        raise ValueError("conformal_lattice_path_bridge metadata must be an object")
    source_surface_sha256 = bridge.get("source_surface_sha256")
    if not isinstance(source_surface_sha256, str) or len(source_surface_sha256) != 64:
        raise ValueError("conformal Core export requires source_surface_sha256 provenance")
    job_kind = bridge.get("job_kind", _CONFORMAL_JOB_KIND)
    if job_kind not in {_CONFORMAL_JOB_KIND, _SOLID_EXPERIMENT_JOB_KIND}:
        raise ValueError(f"unsupported conformal Core job_kind {job_kind!r}")
    return {
        "format": _PRINT_JOB_FORMAT,
        "job_kind": job_kind,
        "pose_mode": "surface_normal_xyzabc",
        "abc_convention": "KUKA_AZ_BY_CX",
        "abc_semantics": "relative_to_calibrated_flat_printing_pose",
        "default_abc_policy": "fallback_only_never_override_xyzabc",
        "primeline_pose_mode": "flat_reference_abc_zero",
        "cut_lift_frame": "world_z",
        "global_z_compensation_frame": "world_z",
        "pause_lift_frame": "world_z",
        "tool_change_safe_lift_frame": "world_z",
        "source_surface_sha256": source_surface_sha256,
    }


def default_source_npz_template_dir(data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    return root / "external_npz_preprocessor" / "source_npz_templates"


def default_output_npz_dir(data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    return root / "output_npz"


def default_output_path_for_source(
    source_path: str | Path, data_root: str | Path | None = None
) -> Path:
    source = Path(source_path).expanduser()
    return default_output_npz_dir(data_root) / source.stem / f"{source.stem}.npz"


def ensure_default_data_dirs(data_root: str | Path | None = None) -> None:
    default_source_npz_template_dir(data_root).mkdir(parents=True, exist_ok=True)
    default_output_npz_dir(data_root).mkdir(parents=True, exist_ok=True)


def resolve_output_path(
    source_path: str | Path, output_path: str | Path | None, data_root: str | Path | None = None
) -> Path:
    if output_path is None or not str(output_path).strip():
        return default_output_path_for_source(source_path, data_root=data_root)
    return Path(output_path).expanduser()


def load_shared_export_offsets(
    calibration_path: str | Path = DEFAULT_HEAD_CALIBRATION_PATH,
) -> tuple[tuple[float, float, float], float]:
    calibration = load_head_calibration(calibration_path)
    tool_offset = (
        float(calibration.fiber_x_print_compensation_mm),
        float(calibration.fiber_y_print_compensation_mm),
        float(calibration.fiber_z_print_compensation_mm),
    )
    resin_z = float(calibration.resin_z_print_compensation_mm)
    return tool_offset, resin_z


def convert_external_npz(
    source_path: str | Path,
    output_path: str | Path | None,
    params: ProcessParams,
    progress_callback=None,
    calibration_path: str | Path = DEFAULT_HEAD_CALIBRATION_PATH,
    cut_lift_mm: float | None = None,
    cut_retract_ratio: float | None = None,
    cut_retract_delay_s: float | None = None,
    cut_travel_delay_s: float | None = None,
    chunk_size: int = 100000,
    commands_callback=None,
    reuse_parallel_workers: bool = False,
) -> dict:
    job = load_source_npz(source_path, default_abc=params.default_abc)
    return convert_source_job(
        job,
        source_path=source_path,
        output_path=output_path,
        params=params,
        progress_callback=progress_callback,
        calibration_path=calibration_path,
        cut_lift_mm=cut_lift_mm,
        cut_retract_ratio=cut_retract_ratio,
        cut_retract_delay_s=cut_retract_delay_s,
        cut_travel_delay_s=cut_travel_delay_s,
        chunk_size=chunk_size,
        commands_callback=commands_callback,
        reuse_parallel_workers=reuse_parallel_workers,
    )


def convert_gcode(
    source_path: str | Path,
    output_path: str | Path | None,
    params: ProcessParams,
    progress_callback=None,
    calibration_path: str | Path = DEFAULT_HEAD_CALIBRATION_PATH,
    cut_lift_mm: float | None = None,
    cut_retract_ratio: float | None = None,
    cut_retract_delay_s: float | None = None,
    cut_travel_delay_s: float | None = None,
    chunk_size: int = 100000,
    commands_callback=None,
    fiber_paths_by_layer=None,
) -> dict:
    """Convert native Prusa G-code through the external-NPZ Core pipeline."""

    job = load_source_gcode(source_path, default_abc=params.default_abc)
    if fiber_paths_by_layer:
        job = with_fiber_paths(
            job,
            fiber_paths_by_layer,
            default_abc=params.default_abc,
        )
    return convert_source_job(
        job,
        source_path=source_path,
        output_path=output_path,
        params=params,
        progress_callback=progress_callback,
        calibration_path=calibration_path,
        cut_lift_mm=cut_lift_mm,
        cut_retract_ratio=cut_retract_ratio,
        cut_retract_delay_s=cut_retract_delay_s,
        cut_travel_delay_s=cut_travel_delay_s,
        chunk_size=chunk_size,
        commands_callback=commands_callback,
    )


def convert_source_job(
    job: SourceJob,
    *,
    source_path: str | Path,
    output_path: str | Path | None,
    params: ProcessParams,
    progress_callback=None,
    calibration_path: str | Path = DEFAULT_HEAD_CALIBRATION_PATH,
    cut_lift_mm: float | None = None,
    cut_retract_ratio: float | None = None,
    cut_retract_delay_s: float | None = None,
    cut_travel_delay_s: float | None = None,
    chunk_size: int = 100000,
    commands_callback=None,
    reuse_parallel_workers: bool = False,
) -> dict:
    """Export one normalized source job through the sole Core consumer path."""

    preserve_source_e_profile = _uses_preserved_source_e_profile(job)
    if job.meta.get("surface_mapping") is not None and int(params.density) == 0:
        # A mapped path needs enough fitting samples to follow its Z curvature.
        # A non-zero caller value is deliberate and always takes precedence.
        params = replace(params, density=_SURFACE_MAPPED_DEFAULT_DENSITY)
    resolved_output = resolve_output_path(source_path, output_path)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    dense_fiber_report = detect_dense_fiber_covered_resin_layers(job, params)
    commands = source_job_to_parsed_commands(job, params)
    if commands_callback is not None:
        commands_callback(commands)
    export_params = params.export
    file_tool_offset, file_resin_z = load_shared_export_offsets(calibration_path)
    tool_offset = (
        (
            float(export_params.fiber_x_print_compensation_mm),
            float(export_params.fiber_y_print_compensation_mm),
            float(export_params.fiber_z_print_compensation_mm),
        )
        if all(
            value is not None
            for value in (
                export_params.fiber_x_print_compensation_mm,
                export_params.fiber_y_print_compensation_mm,
                export_params.fiber_z_print_compensation_mm,
            )
        )
        else file_tool_offset
    )
    resin_z_print_compensation_mm = (
        float(export_params.resin_z_print_compensation_mm)
        if export_params.resin_z_print_compensation_mm is not None
        else file_resin_z
    )
    export_kwargs = {
        "dt": params.dt,
        "chunk_size": chunk_size,
        "default_feed_mm_s": params.travel_feed_mm_s,
        "max_angular_speed_deg_s": params.max_tcp_orientation_speed_deg_s,
        "corner_angle_deg": params.corner_angle_deg,
        "corner_retreat_ratio": params.corner_retreat_ratio,
        "density": params.density,
        "degree": params.degree,
        "max_fit_points_per_segment": params.max_fit_points_per_segment,
        "progress_callback": progress_callback,
        "enable_extrude_wait": export_params.enable_extrude_wait,
        "enable_travel_extrude_overlap": export_params.enable_travel_extrude_overlap,
        "tool_offset": tool_offset,
        "resin_z_print_compensation_mm": resin_z_print_compensation_mm,
        "initial_tool_id": export_params.initial_tool_id,
        "tool_change_safe_lift_mm": export_params.tool_change_safe_lift_mm,
        "cut_lift_mm": (
            export_params.cut_lift_mm if cut_lift_mm is None else float(cut_lift_mm)
        ),
        "cut_retract_ratio": (
            export_params.cut_retract_ratio
            if cut_retract_ratio is None else float(cut_retract_ratio)
        ),
        "cut_retract_delay_s": (
            export_params.cut_retract_delay_s
            if cut_retract_delay_s is None else float(cut_retract_delay_s)
        ),
        "cut_travel_delay_s": (
            export_params.cut_travel_delay_s
            if cut_travel_delay_s is None else float(cut_travel_delay_s)
        ),
        "external_npz_cut_absolute_e": export_params.external_npz_cut_absolute_e,
        "preserve_source_e_profile": preserve_source_e_profile,
        "resin_coast_distance_mm": params.resin.coast_distance_mm,
        "resin_layer_last_coast_distance_mm": params.resin.layer_last_coast_distance_mm,
        "fiber_corner_compensation": params.fiber.corner_compensation_config(),
        "fiber_corner_slowdown": params.fiber.corner_slowdown_config(),
        "collect_detailed_timing": os.environ.get(
            "KUKA_CORE_DETAILED_TIMING", ""
        ).strip().lower() in {"1", "true", "yes", "on"},
    }
    print_job_manifest = _print_job_manifest(job)
    if print_job_manifest is not None:
        export_kwargs["print_job_manifest"] = print_job_manifest
    material_stages = job.meta.get("material_stages")
    stage_transitions = job.meta.get("stage_transitions")
    soluble_support_meta = job.meta.get("soluble_support")
    has_material_stages = isinstance(material_stages, list) and len(material_stages) > 0
    if has_material_stages:
        soluble_layers: list[int] = []
        for stage in material_stages:
            if not isinstance(stage, dict) or stage.get("role") != "support_pva":
                continue
            lrange = stage.get("layer_range")
            if isinstance(lrange, (list, tuple)) and len(lrange) == 2:
                soluble_layers.extend(range(int(lrange[0]), int(lrange[1]) + 1))
        soluble_layers_sorted = sorted(set(soluble_layers))
        export_kwargs["material_stages_manifest"] = {
            "stages": list(material_stages),
            "transitions": list(stage_transitions) if isinstance(stage_transitions, list) else [],
            "soluble_support_layers": soluble_layers_sorted,
            "soluble_support": dict(soluble_support_meta) if isinstance(soluble_support_meta, dict) else {},
        }
        if soluble_layers_sorted and bool(params.resin.pva_corner_slowdown_enabled):
            export_kwargs["pva_corner_slowdown"] = {
                "enabled": True,
                "min_speed_ratio": float(params.resin.pva_corner_min_speed_ratio),
            }
    if export_params.fiber_retract_length_mm is not None:
        export_kwargs["fiber_retract_length_mm"] = export_params.fiber_retract_length_mm
    use_parallel_layers = (
        len(job.layers) > 1
        and not has_material_stages
        and not any(abs(float(value)) > 1e-12 for value in tool_offset)
        and abs(float(resin_z_print_compensation_mm)) <= 1e-12
        and (
            job.meta.get("conformal_lattice_path_bridge") is not None
            or len(commands) >= 200
        )
        and _commands_support_parallel_layers(commands)
    )
    if use_parallel_layers:
        stats = export_npz_parallel_by_layer(
            commands,
            str(resolved_output),
            max_workers=_parallel_worker_budget(),
            reuse_workers=reuse_parallel_workers,
            **export_kwargs,
        )
    else:
        stats = export_npz(commands, str(resolved_output), **export_kwargs)
    if isinstance(stats, dict):
        stats["dense_fiber_resin_override"] = dense_fiber_report.to_summary_dict()
    return stats
