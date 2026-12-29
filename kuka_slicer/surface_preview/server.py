"""A small local web server for interactively inspecting surface equations."""

from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np

from ..conformal_lattice.contracts import (
    CONFORMAL_LATTICE_SPEC_V1,
    double_sine_source_sha256,
    generated_surface_source_sha256,
    load_conformal_lattice_spec,
)
from ..download_naming import honeycomb_download_filename
from .model import DoubleSineSurface
from .stl_domain import STLProjectionDomain, stl_projection_domain_from_bytes


DEFAULT_PREVIEW_WIDTH_MM = 120.0
DEFAULT_PREVIEW_HEIGHT_MM = 100.0
DEFAULT_PREVIEW_SAMPLES = 49
MAX_PREVIEW_SAMPLES = 120
MAX_CONFORMAL_SAMPLES = 512
MAX_STL_BYTES = 64 * 1024 * 1024
MAX_DESIGNER_STATE_BYTES = 32 * 1024
DESIGNER_STATE_SCHEMA_VERSION = 2
CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM = 0.5
CONFORMAL_MAPPING_REFERENCE_FIBER_LAYER_HEIGHT_MM = 0.1
SURFACE_PREVIEW_API_VERSION = "surface_preview_v2"


def _designer_state_path() -> Path:
    """Return the per-user, persistent design-state location."""

    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    return root / "KukaSlicer" / f"conformal_designer_state_v{DESIGNER_STATE_SCHEMA_VERSION}.json"


def _load_designer_state(state_path: Path) -> dict[str, str | bool]:
    """Load one small, user-editable designer state without trusting its shape."""

    try:
        if not state_path.is_file() or state_path.stat().st_size > MAX_DESIGNER_STATE_BYTES:
            return {}
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict) or len(raw) > 64:
        return {}
    state: dict[str, str | bool] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.replace("_", "").isalnum() or len(key) > 80:
            return {}
        if isinstance(value, (str, bool)):
            state[key] = value
        else:
            return {}
    return state


def _save_designer_state(state_path: Path, state: dict[str, str | bool]) -> None:
    """Persist a validated small state atomically for the next server launch."""

    if len(state) > 64:
        raise ValueError("designer state has too many fields")
    for key, value in state.items():
        if not key.replace("_", "").isalnum() or len(key) > 80 or not isinstance(value, (str, bool)):
            raise ValueError("designer state contains an invalid field")
    encoded = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_DESIGNER_STATE_BYTES:
        raise ValueError("designer state is too large")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = state_path.with_suffix(".tmp")
    temporary_path.write_text(encoded, encoding="utf-8")
    temporary_path.replace(state_path)


def _read_git_revision_from_disk(repo_root: Path, *, short_len: int = 7) -> str | None:
    """Read HEAD short SHA directly from .git files without spawning a console process."""

    git_entry = repo_root / ".git"
    try:
        if git_entry.is_dir():
            git_dir = git_entry
        elif git_entry.is_file():
            pointer = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
            if not pointer.lower().startswith("gitdir:"):
                return None
            raw_dir = pointer.split(":", 1)[1].strip()
            git_dir = Path(raw_dir)
            if not git_dir.is_absolute():
                git_dir = (repo_root / git_dir).resolve()
        else:
            return None

        common_dir = git_dir
        common_file = git_dir / "commondir"
        if common_file.is_file():
            raw_common = common_file.read_text(encoding="utf-8", errors="ignore").strip()
            if raw_common:
                candidate = Path(raw_common)
                common_dir = candidate if candidate.is_absolute() else (git_dir / candidate).resolve()

        head_text = (git_dir / "HEAD").read_text(encoding="utf-8", errors="ignore").strip()
        if not head_text:
            return None

        sha: str | None = None
        if head_text.startswith("ref:"):
            ref_name = head_text.split(":", 1)[1].strip()
            for base_dir in (git_dir, common_dir):
                ref_file = base_dir / ref_name
                if ref_file.is_file():
                    sha = ref_file.read_text(encoding="utf-8", errors="ignore").strip()
                    break
            if not sha:
                packed = common_dir / "packed-refs"
                if packed.is_file():
                    for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                        line = line.strip()
                        if not line or line.startswith(("#", "^")):
                            continue
                        parts = line.split(" ", 1)
                        if len(parts) == 2 and parts[1].strip() == ref_name:
                            sha = parts[0].strip()
                            break
        else:
            sha = head_text

        if sha and len(sha) >= short_len and all(ch in "0123456789abcdefABCDEF" for ch in sha[:short_len]):
            return sha[:short_len].lower()
    except OSError:
        return None
    return None


def _git_revision() -> str:
    """Return a local revision label without spawning visible console windows."""

    repo_root = Path(__file__).resolve().parents[2]
    from_disk = _read_git_revision_from_disk(repo_root)
    if from_disk:
        return from_disk
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            text=True,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            timeout=1,
        ).strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


SURFACE_PREVIEW_GIT_REVISION = _git_revision()


def _query_float(
    params: dict[str, list[str]],
    name: str,
    default: float,
    *,
    positive: bool = False,
) -> float:
    raw = params.get(name, [str(default)])[0]
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def _query_bool(params: dict[str, list[str]], name: str, default: bool) -> bool:
    raw = params.get(name, ["true" if default else "false"])[0]
    if isinstance(raw, bool):
        return raw
    normalized = str(raw).strip().lower()
    if normalized in {"1", "true", "on", "yes"}:
        return True
    if normalized in {"0", "false", "off", "no"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _query_phase_radians(
    params: dict[str, list[str]],
    *,
    pi_multiple_name: str,
    legacy_radians_name: str,
) -> float:
    """Read a designer-facing π multiple while preserving the rad contract.

    The current designer submits the short, human-friendly multiple of π.
    Existing query clients and all exported JSON remain in radians, so a
    legacy ``*_rad`` value is still accepted when the new UI value is absent.
    """

    if pi_multiple_name in params:
        return math.pi * _query_float(params, pi_multiple_name, 0.0)
    return _query_float(params, legacy_radians_name, 0.0)


def _query_samples(params: dict[str, list[str]]) -> int:
    raw = params.get("samples", [str(DEFAULT_PREVIEW_SAMPLES)])[0]
    try:
        samples = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("samples must be an integer") from exc
    if not 8 <= samples <= MAX_PREVIEW_SAMPLES:
        raise ValueError(f"samples must be in the range [8, {MAX_PREVIEW_SAMPLES}]")
    return samples


def _normalized_positive_phase(phase_rad: float) -> float:
    """Express an analytically equivalent phase in [0, 2π)."""

    return phase_rad % (2.0 * math.pi)


def _query_positive_half_integer(params: dict[str, list[str]], name: str, default: float) -> float:
    """Read a positive half-integer wave count for the tensile phase rule."""

    value = _query_float(params, name, default, positive=True)
    if not math.isclose(value - 0.5, round(value - 0.5), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{name} must be a positive half-integer (0.5, 1.5, 2.5, ...)")
    return value


def _surface_from_query(
    params: dict[str, list[str]], *, x_extent_mm: float, y_extent_mm: float
) -> tuple[DoubleSineSurface, dict[str, object]]:
    """Resolve either manual parameters or the tensile, size-normalised rule.

    The tensile rule uses wave counts rather than fixed wavelengths.  It keeps
    the double-sine geometry comparable when a specimen's gauge dimensions
    change, while placing a positive stationary peak at the gauge centre and
    a zero-height contour at each gauge boundary.  It is a geometry rule, not
    an inspection-point or bending-load alignment rule.
    """

    mode = params.get("surface_parameter_mode", ["manual_wavelength_phase"])[0]
    amplitude_mm = _query_float(params, "amplitude_mm", 0.8)
    z_reference_mm = _query_float(params, "z_reference_mm", 0.0)
    curvature_x_enabled = _query_bool(params, "curvature_x_enabled", True)
    curvature_y_enabled = _query_bool(params, "curvature_y_enabled", True)
    if mode == "tensile_centered_wave_count":
        wave_count_x = _query_positive_half_integer(params, "wave_count_x", 1.5)
        wave_count_y = _query_positive_half_integer(params, "wave_count_y", 1.5)
        wavelength_x_mm = x_extent_mm / wave_count_x
        wavelength_y_mm = y_extent_mm / wave_count_y
        phase_x_rad = _normalized_positive_phase(math.pi / 2.0 - math.pi * wave_count_x)
        phase_y_rad = _normalized_positive_phase(math.pi / 2.0 - math.pi * wave_count_y)
        return (
            DoubleSineSurface(
                amplitude_mm=amplitude_mm,
                wavelength_x_mm=wavelength_x_mm,
                wavelength_y_mm=wavelength_y_mm,
                phase_x_rad=phase_x_rad,
                phase_y_rad=phase_y_rad,
                z_reference_mm=z_reference_mm,
                x_enabled=curvature_x_enabled,
                y_enabled=curvature_y_enabled,
            ),
            {
                "mode": mode,
                "wave_count_x": wave_count_x,
                "wave_count_y": wave_count_y,
                "phase_policy": "gauge_center_positive_peak_and_boundary_zero",
            },
        )
    if mode != "manual_wavelength_phase":
        raise ValueError("surface_parameter_mode must be tensile_centered_wave_count or manual_wavelength_phase")
    return (
        DoubleSineSurface(
            amplitude_mm=amplitude_mm,
            wavelength_x_mm=_query_float(params, "wavelength_x_mm", 40.0, positive=True),
            wavelength_y_mm=_query_float(params, "wavelength_y_mm", 50.0, positive=True),
            phase_x_rad=_query_phase_radians(
                params,
                pi_multiple_name="phase_x_pi",
                legacy_radians_name="phase_x_rad",
            ),
            phase_y_rad=_query_phase_radians(
                params,
                pi_multiple_name="phase_y_pi",
                legacy_radians_name="phase_y_rad",
            ),
            z_reference_mm=z_reference_mm,
            x_enabled=curvature_x_enabled,
            y_enabled=curvature_y_enabled,
        ),
        {"mode": mode, "phase_policy": "manual"},
    )


def _query_nonnegative_int(
    params: dict[str, list[str]], name: str, default: int, *, minimum: int = 0, maximum: int | None = None
) -> int:
    raw = params.get(name, [str(default)])[0]
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum or (maximum is not None and value > maximum):
        upper = f", {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be in the range [{minimum}{upper}]")
    return value


def _resolve_surface_progression_start(
    params: dict[str, list[str]], *, logical_layer_count: int
) -> tuple[int, int]:
    """Resolve the UI's physical first-curved-layer wording to legacy indices.

    The shared mapper contract continues to use ``surface_start_layer`` as a
    zero-based, zero-alpha boundary layer.  The design UI submits an explicit
    semantic marker, under which the same numeric input means the one-based
    physical layer that first has ``alpha > 0``.  Keeping the conversion here
    prevents the user-facing wording from leaking into mapper/Core contracts.
    """

    if logical_layer_count < 1:
        raise ValueError("logical_layer_count must be positive")
    semantics = params.get("surface_start_layer_semantics", ["legacy_zero_alpha_zero_based"])[0]
    if semantics == "first_nonzero_curvature_physical":
        first_curved_layer = _query_nonnegative_int(
            params, "surface_start_layer", 2, minimum=2
        )
        legacy_start_layer = first_curved_layer - 2
    elif semantics == "legacy_zero_alpha_zero_based":
        legacy_start_layer = _query_nonnegative_int(params, "surface_start_layer", 3)
        first_curved_layer = legacy_start_layer + 2
    else:
        raise ValueError("surface_start_layer_semantics is unsupported")

    if legacy_start_layer > (logical_layer_count - 1) // 2:
        raise ValueError("surface_start_layer must leave a symmetric curved region inside the final physical height")
    return legacy_start_layer, first_curved_layer


def _inspection_point(
    params: dict[str, list[str]],
    surface: DoubleSineSurface,
    *,
    x_bounds_mm: tuple[float, float],
    y_bounds_mm: tuple[float, float],
) -> dict[str, float]:
    """Return one inspectable target-surface point in the exported XY frame."""

    x_min_mm, x_max_mm = x_bounds_mm
    y_min_mm, y_max_mm = y_bounds_mm
    x_mm = _query_float(params, "check_x_mm", (x_min_mm + x_max_mm) / 2.0)
    y_mm = _query_float(params, "check_y_mm", (y_min_mm + y_max_mm) / 2.0)
    if not x_min_mm <= x_mm <= x_max_mm or not y_min_mm <= y_mm <= y_max_mm:
        raise ValueError("check point must lie inside the preview XY bounds")
    fx_value, fy_value = surface.gradient(x_mm, y_mm)
    fxx_value, fyy_value, fxy_value = surface.second_derivatives(x_mm, y_mm)
    fx, fy = float(fx_value), float(fy_value)
    fxx, fyy, fxy = float(fxx_value), float(fyy_value), float(fxy_value)
    denominator = 2.0 * (1.0 + fx * fx + fy * fy) ** 1.5
    mean_curvature = (
        (1.0 + fy * fy) * fxx - 2.0 * fx * fy * fxy + (1.0 + fx * fx) * fyy
    ) / denominator
    return {
        "x_mm": x_mm,
        "y_mm": y_mm,
        "height_mm": float(surface.height(x_mm, y_mm)),
        "slope": math.hypot(fx, fy),
        "mean_curvature_per_mm": mean_curvature,
    }


def _resolve_layer_transition(params: dict[str, list[str]]) -> str:
    value = params.get("layer_transition", ["linear"])[0].strip().lower()
    if value not in {"linear", "smoothstep"}:
        raise ValueError("layer_transition must be linear or smoothstep")
    return value


def _conformal_solid_stack_payload(
    params: dict[str, list[str]],
    surface: DoubleSineSurface,
    *,
    x_samples_mm: list[float],
    section_y_mm: float,
) -> dict[str, object] | None:
    """Sample the existing smoothstep stack on a selected XZ cut."""

    if "part_height_mm" not in params and "surface_start_layer" not in params:
        return None
    final_height_mm = _query_float(params, "part_height_mm", 10.0, positive=True)
    # Import lazily: mesh_domain imports surface_preview.model while the
    # conformal package is initialising.
    from ..conformal_lattice.layer_embedding import (
        _maximum_symmetric_transition_steps,
        _symmetric_alphas,
    )

    from ..conformal_lattice.height_planning import nearest_resin_layer_count

    layer_count = nearest_resin_layer_count(final_height_mm, CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM)
    start_layer, first_curved_layer = _resolve_surface_progression_start(
        params, logical_layer_count=layer_count
    )
    transition_policy = params.get("transition_step_policy", ["auto_to_midplane"])[0]
    if transition_policy not in {"auto_to_midplane", "manual"}:
        raise ValueError("transition_step_policy must be auto_to_midplane or manual")
    transition = _resolve_layer_transition(params)
    maximum_transition_steps = _maximum_symmetric_transition_steps(
        layer_count, surface_start_layer=start_layer
    )
    requested_transition_steps = (
        _query_nonnegative_int(params, "transition_step_count", maximum_transition_steps, minimum=1)
        if transition_policy == "manual"
        else None
    )
    alphas = _symmetric_alphas(
        layer_count,
        surface_start_layer=start_layer,
        transition_step_count=requested_transition_steps,
        transition=transition,  # type: ignore[arg-type]
    )
    resolved_transition_steps = maximum_transition_steps if requested_transition_steps is None else requested_transition_steps
    layer_thicknesses = [CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM] * layer_count
    base_z_by_layer: list[float] = []
    accumulated = 0.0
    for thickness in layer_thicknesses:
        accumulated += thickness
        base_z_by_layer.append(accumulated)
    y_mm = section_y_mm
    target_displacements = [
        float(surface.height(x_mm, y_mm)) - surface.z_reference_mm
        for x_mm in x_samples_mm
    ]
    layers = []
    for index, base_z_mm in enumerate(base_z_by_layer):
        alpha = float(alphas[index])
        layers.append(
            {
                "index": index,
                "alpha": alpha,
                "base_z_mm": base_z_mm,
                "xz_points": [
                    [x_mm, base_z_mm + surface.z_reference_mm + alpha * height_mm]
                    for x_mm, height_mm in zip(x_samples_mm, target_displacements, strict=True)
                ],
            }
        )
    max_delta_alpha = float(np.max(np.abs(np.diff(alphas)))) if len(alphas) > 1 else 0.0
    amplitude_mm = abs(float(surface.amplitude_mm))
    min_vertical_dz = float(CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM - max_delta_alpha * amplitude_mm)
    max_vertical_dz = float(CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM + max_delta_alpha * amplitude_mm)
    return {
        "format": "conformal_solid_stack_preview_v1",
        "reference_layer_height_mm": CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM,
        "final_height_mm": layer_count * CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM,
        "target_final_height_mm": final_height_mm,
        "section_y_mm": y_mm,
        "transition": transition,
        "max_delta_alpha": max_delta_alpha,
        "min_vertical_layer_height_mm": min_vertical_dz,
        "max_vertical_layer_height_mm": max_vertical_dz,
        "surface_start_layer": start_layer,
        "first_nonzero_curvature_layer_physical": first_curved_layer,
        "surface_start_layer_semantics": "first_nonzero_curvature_physical",
        "surface_return_layer": layer_count - 1 - start_layer,
        "transition_step_policy": transition_policy,
        "transition_step_count": resolved_transition_steps,
        "maximum_transition_step_count": maximum_transition_steps,
        "peak_layer_indices": np.flatnonzero(np.isclose(alphas, 1.0)).tolist(),
        # The lower of the one/two complete-curvature layers is the stable
        # three-dimensional representative.  It is a physical layer centre,
        # not the Z=0 surface-definition reference plane.
        "representative_peak_layer_index": int(np.flatnonzero(np.isclose(alphas, 1.0))[0]),
        "layers": layers,
    }


def surface_payload(
    params: dict[str, list[str]],
    domain: STLProjectionDomain | None = None,
    *,
    include_projection_geometry: bool = True,
    rectangle_origin_lower_left: bool = False,
) -> dict[str, object]:
    """Create browser-safe sampled geometry from URL query parameters.

    ``rectangle_origin_lower_left`` is specific to the STL-free conformal
    designer.  Its exported part contract fixes the rectangle at
    ``[0, 0] → [length, width]``; the preview must evaluate the same points
    rather than the legacy centered demonstration grid.
    """

    width_mm = domain.width_mm if domain else _query_float(
        params, "width_mm", DEFAULT_PREVIEW_WIDTH_MM, positive=True
    )
    height_mm = domain.height_mm if domain else _query_float(
        params, "height_mm", DEFAULT_PREVIEW_HEIGHT_MM, positive=True
    )
    surface, surface_parameterization = _surface_from_query(
        params,
        x_extent_mm=width_mm,
        y_extent_mm=height_mm,
    )
    samples = _query_samples(params)
    grid = surface.sample_grid(
        width_mm=width_mm,
        height_mm=height_mm,
        samples=samples,
        x_min_mm=0.0 if domain or rectangle_origin_lower_left else None,
        y_min_mm=0.0 if domain or rectangle_origin_lower_left else None,
    )
    grid_payload: dict[str, object] = {"x": grid.x.tolist(), "y": grid.y.tolist(), "z": grid.z.tolist()}
    if domain:
        center_x = (grid.x[:-1, :-1] + grid.x[:-1, 1:] + grid.x[1:, 1:] + grid.x[1:, :-1]) / 4.0
        center_y = (grid.y[:-1, :-1] + grid.y[:-1, 1:] + grid.y[1:, 1:] + grid.y[1:, :-1]) / 4.0
        grid_payload["material_mask"] = domain.material_mask(center_x, center_y).tolist()
    lower_left_origin = domain is not None or rectangle_origin_lower_left
    origin_label = (
        "stl_projection_lower_left"
        if domain is not None
        else "rectangle_lower_left"
        if lower_left_origin
        else "centered_preview"
    )
    xy_bounds_mm = (
        [0.0, 0.0, width_mm, height_mm]
        if lower_left_origin
        else [-width_mm / 2.0, -height_mm / 2.0, width_mm / 2.0, height_mm / 2.0]
    )
    x_bounds = (0.0, width_mm) if lower_left_origin else (-width_mm / 2.0, width_mm / 2.0)
    y_bounds = (0.0, height_mm) if lower_left_origin else (-height_mm / 2.0, height_mm / 2.0)
    inspection_enabled = _query_bool(params, "inspection_enabled", True)
    inspection = (
        _inspection_point(
            params,
            surface,
            x_bounds_mm=x_bounds,
            y_bounds_mm=y_bounds,
        )
        if inspection_enabled
        else None
    )
    section_y_mm = inspection["y_mm"] if inspection is not None else (y_bounds[0] + y_bounds[1]) / 2.0
    return {
        "preview_version": SURFACE_PREVIEW_API_VERSION,
        "export_version": CONFORMAL_LATTICE_SPEC_V1,
        "git_revision": SURFACE_PREVIEW_GIT_REVISION,
        "coordinate_system": {
            "origin_label": origin_label,
            "xy_bounds_mm": xy_bounds_mm,
        },
        "surface": {
            "type": "double_sine_product",
            "curvature_x_enabled": surface.x_enabled,
            "curvature_y_enabled": surface.y_enabled,
            "amplitude_mm": surface.amplitude_mm,
            "wavelength_x_mm": surface.wavelength_x_mm,
            "wavelength_y_mm": surface.wavelength_y_mm,
            "phase_x_rad": surface.phase_x_rad,
            "phase_y_rad": surface.phase_y_rad,
            "z_reference_mm": surface.z_reference_mm,
        },
        "surface_parameterization": surface_parameterization,
        "domain": {
            "width_mm": width_mm,
            "height_mm": height_mm,
            "samples": samples,
            "mode": "stl_projection" if domain else "rectangle",
            "projection": domain.preview_payload(include_polygons=include_projection_geometry) if domain else None,
        },
        "statistics": grid.summary(),
        "grid": grid_payload,
        "inspection_point": inspection,
        "solid_stack": _conformal_solid_stack_payload(
            params,
            surface,
            x_samples_mm=[float(value) for value in grid.x[0]],
            section_y_mm=section_y_mm,
        ),
    }


def graded_surface_config_payload(
    params: dict[str, list[str]], domain: STLProjectionDomain
) -> dict[str, object]:
    """Build the portable geometry-only sidecar consumed by the mapper."""

    surface = surface_payload(params, domain)["surface"]
    projection = domain.preview_payload()
    return {
        "format": "graded_surface_v1",
        "units": "mm",
        "coordinate_system": {
            "plane": "XY",
            "build_axis": "Z",
            "origin": "stl_xy_min",
            "source_build_axis": domain.build_axis,
        },
        "domain": {
            "mode": "stl_projection",
            "boundary": "stl_outer_contour",
            "edge_policy": "closed_perimeter",
            "source": {
                "file_name": projection["file_name"],
                "sha256": projection["sha256"],
                "triangle_count": projection["triangle_count"],
                "xy_bounds_mm": projection["source_xy_bounds_mm"],
                "projection_layer_height_mm": projection["projection_layer_height_mm"],
            },
        },
        "surface": surface,
    }


def conformal_lattice_config_payload(params: dict[str, list[str]]) -> dict[str, object]:
    """Build the STL-free rectangular conformal-design contract."""

    if _query_bool(params, "planar_part", False) or (
        not _query_bool(params, "curvature_x_enabled", True)
        and not _query_bool(params, "curvature_y_enabled", True)
    ):
        return _rectangular_lattice_config_payload(params, source_provider="planar")
    return _rectangular_lattice_config_payload(params, source_provider="double_sine")


def planar_lattice_config_payload(params: dict[str, list[str]]) -> dict[str, object]:
    """Build the flat-print contract without retaining double-sine parameters."""

    return _rectangular_lattice_config_payload(params, source_provider="planar")


def solid_double_sine_config_payload(params: dict[str, list[str]]) -> dict[str, object]:
    """Export a solid resin experiment without honeycomb or target-height settings."""

    length_mm = _query_float(params, "part_length_mm", 150.0, positive=True)
    width_mm = _query_float(params, "part_width_mm", 60.0, positive=True)
    if not _query_bool(params, "curvature_x_enabled", True) or not _query_bool(
        params, "curvature_y_enabled", True
    ):
        raise ValueError("solid double-sine experiment requires both X and Y surface axes enabled")
    # The physical stack is fixed as 2 flat + graded + 3 full-curvature resin
    # layers, so fewer than six layers can never pass the importer.
    resin_layer_count = _query_nonnegative_int(params, "resin_layer_count", 10, minimum=6)
    samples_x = _query_nonnegative_int(
        params, "samples_x", DEFAULT_PREVIEW_SAMPLES, minimum=2, maximum=MAX_CONFORMAL_SAMPLES
    )
    samples_y = _query_nonnegative_int(
        params, "samples_y", DEFAULT_PREVIEW_SAMPLES, minimum=2, maximum=MAX_CONFORMAL_SAMPLES
    )
    # Reuse the existing conformal export's surface declaration, but do not
    # validate or sample its unrelated target-height, inspection, or honeycomb
    # controls. The source is still evaluated in the same lower-left XY frame.
    surface_params = {
        **params,
        "width_mm": [str(length_mm)],
        "height_mm": [str(width_mm)],
        "inspection_enabled": ["false"],
    }
    for preview_only_key in ("samples", "part_height_mm", "surface_start_layer"):
        surface_params.pop(preview_only_key, None)
    surface = surface_payload(
        surface_params,
        include_projection_geometry=False,
        rectangle_origin_lower_left=True,
    )["surface"]
    source_surface: dict[str, object] = {
        "provider": "double_sine",
        "source_file": "generated://double-sine-rectangular-part",
        "domain": "outer_boundary_only",
        "double_sine": {
            **surface,
            "xy_bounds_mm": [0.0, 0.0, length_mm, width_mm],
            "samples": [samples_x, samples_y],
        },
    }
    source_surface["sha256"] = double_sine_source_sha256(source_surface)
    return {
        "format": "solid_double_sine_spec_v1",
        "units": "mm",
        "source_surface": source_surface,
        "part": {"boundary": "rectangle", "length_mm": length_mm, "width_mm": width_mm},
        "manufacturing": {"nominal_bead_width_mm": 2.0},
        "toolpath": {"mode": "solid_zigzag_experiment_v1", "resin_layer_count": resin_layer_count},
    }


def _rectangular_lattice_config_payload(
    params: dict[str, list[str]],
    *,
    source_provider: str,
) -> dict[str, object]:
    if source_provider not in {"double_sine", "planar"}:
        raise ValueError("source_provider must be double_sine or planar")
    length_mm = _query_float(params, "part_length_mm", 150.0, positive=True)
    width_mm = _query_float(params, "part_width_mm", 50.0, positive=True)
    final_height_mm = _query_float(params, "part_height_mm", 10.0, positive=True)
    # Only bending specimens are supported (no tensile grip partition).
    specimen_variant = params.get("specimen_variant", [None])[0]
    if specimen_variant is not None and specimen_variant != "bending":
        raise ValueError("specimen_variant only supports bending")
    if _query_bool(params, "print_outer_contour_fiber", False):
        raise ValueError("print_outer_contour_fiber has been removed and is no longer supported")
    # The design page describes surface morphology, not process settings.
    # Keep one stable reference for validating a layer-index start value; the
    # actual physical layer height is supplied later by the slicer/Core UI.
    layer_height_mm = CONFORMAL_MAPPING_REFERENCE_LAYER_HEIGHT_MM
    wall_width_mm = _query_float(params, "wall_width_mm", 2.0, positive=True)
    wall_bead_count = round(wall_width_mm / 2.0)
    if wall_bead_count < 1 or not math.isclose(wall_width_mm, 2.0 * wall_bead_count, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("wall_width_mm must be a positive integer multiple of the fixed 2 mm resin nozzle width")
    base_cell_size_mm = _query_float(params, "base_cell_size_mm", 5.0, positive=True)
    nominal_fill = (2.0 * wall_width_mm) / (math.sqrt(3.0) * base_cell_size_mm)
    if nominal_fill >= 1.0:
        raise ValueError(
            "wall_width_mm and base_cell_size_mm produce a nominal fill ratio of at least 1; "
            "reduce wall_width_mm or increase base_cell_size_mm"
        )
    boundary_mode = params.get("boundary_mode", ["clip"])[0]
    if boundary_mode not in {"clip", "inset"}:
        raise ValueError("boundary_mode must be clip or inset")
    phase_origin = [
        _query_float(params, "phase_origin_x_mm", 0.0),
        _query_float(params, "phase_origin_y_mm", 0.0),
    ]
    load_line_alignment_enabled = _query_bool(params, "align_load_line", False)
    honeycomb_align_x = _query_bool(params, "honeycomb_align_x", False)
    honeycomb_align_y = _query_bool(params, "honeycomb_align_y", False)
    honeycomb_align_x_mm = _query_float(
        params, "honeycomb_align_x_mm", length_mm / 2.0
    )
    honeycomb_align_y_mm = _query_float(
        params, "honeycomb_align_y_mm", width_mm / 2.0
    )
    if not 0.0 <= honeycomb_align_x_mm <= length_mm:
        raise ValueError("honeycomb_align_x_mm must lie within the part X range")
    if not 0.0 <= honeycomb_align_y_mm <= width_mm:
        raise ValueError("honeycomb_align_y_mm must lie within the part Y range")
    if load_line_alignment_enabled and (honeycomb_align_x or honeycomb_align_y):
        raise ValueError("three-point-bending load-line alignment and honeycomb X/Y alignment cannot be enabled together")
    orientation_angle_deg = 0.0 if (load_line_alignment_enabled or honeycomb_align_x or honeycomb_align_y) else _query_float(
        params, "orientation_angle_deg", 0.0
    )
    random_seed = _query_nonnegative_int(params, "random_seed", 0)
    if source_provider == "double_sine":
        from ..conformal_lattice.layer_embedding import _maximum_symmetric_transition_steps

        surface_params = {**params, "width_mm": [str(length_mm)], "height_mm": [str(width_mm)]}
        surface = surface_payload(
            surface_params,
            include_projection_geometry=False,
            rectangle_origin_lower_left=True,
        )["surface"]
        from ..conformal_lattice.height_planning import nearest_resin_layer_count

        logical_layer_count = nearest_resin_layer_count(final_height_mm, layer_height_mm)
        surface_start_layer, first_curved_layer = _resolve_surface_progression_start(
            params, logical_layer_count=logical_layer_count
        )
        samples_x = _query_nonnegative_int(
            params, "samples_x", DEFAULT_PREVIEW_SAMPLES, minimum=2, maximum=MAX_CONFORMAL_SAMPLES
        )
        samples_y = _query_nonnegative_int(
            params, "samples_y", DEFAULT_PREVIEW_SAMPLES, minimum=2, maximum=MAX_CONFORMAL_SAMPLES
        )
        source_surface: dict[str, object] = {
            "provider": "double_sine",
            "source_file": "generated://double-sine-rectangular-part",
            "domain": "outer_boundary_only",
            "double_sine": {
                **surface,
                "xy_bounds_mm": [0.0, 0.0, length_mm, width_mm],
                "samples": [samples_x, samples_y],
            },
        }
        source_surface["sha256"] = double_sine_source_sha256(source_surface)
        transition = _resolve_layer_transition(params)
        layer_embedding: dict[str, object] = {
            "mode": "symmetric_shape_morphing",
            "transition": transition,
            "surface_start_layer": surface_start_layer,
            "surface_start_layer_semantics": "legacy_zero_alpha_zero_based",
            "first_nonzero_curvature_layer_physical": first_curved_layer,
        }
        maximum_transition_steps = _maximum_symmetric_transition_steps(
            logical_layer_count, surface_start_layer=surface_start_layer
        )
        transition_policy = params.get("transition_step_policy", ["auto_to_midplane"])[0]
        if transition_policy not in {"auto_to_midplane", "manual"}:
            raise ValueError("transition_step_policy must be auto_to_midplane or manual")
        layer_embedding["transition_step_policy"] = transition_policy
        if transition_policy == "manual":
            transition_step_count = _query_nonnegative_int(
                params,
                "transition_step_count",
                maximum_transition_steps,
                minimum=1,
            )
            if transition_step_count > maximum_transition_steps:
                raise ValueError(
                    f"transition_step_count must not exceed {maximum_transition_steps} for the design reference stack"
                )
            layer_embedding["transition_step_count"] = transition_step_count
        elif maximum_transition_steps >= 1:
            layer_embedding["transition_step_count"] = maximum_transition_steps
    else:
        source_surface = {
            "provider": "planar",
            "source_file": "generated://planar-rectangular-part",
            "domain": "outer_boundary_only",
            "xy_bounds_mm": [0.0, 0.0, length_mm, width_mm],
        }
        source_surface["sha256"] = generated_surface_source_sha256(source_surface)
        layer_embedding = {"mode": "planar_stack"}
    config: dict[str, object] = {
        "format": CONFORMAL_LATTICE_SPEC_V1,
        "units": "mm",
        "source_surface": source_surface,
        "part": {
            "boundary": "rectangle",
            "length_mm": length_mm,
            "width_mm": width_mm,
            "final_height_mm": final_height_mm,
        },
        "manufacturing": {
            "layer_height_mm": layer_height_mm,
            "nominal_bead_width_mm": 2.0,
        },
        "parameterization": {
            "method": "lscm",
            "anchor_strategy": "farthest_boundary_pair",
            "seam_strategy": "none",
        },
        "lattice": {
            "family": "triangular_dual_hex",
            "wall_width_mm": wall_width_mm,
            "wall_bead_count": wall_bead_count,
            "base_cell_size_mm": base_cell_size_mm,
            "boundary_mode": boundary_mode,
            "phase_origin": phase_origin,
            "boundary_phase_policy": "auto_avoid_outer_boundary_coincidence",
            "load_line_alignment": {
                "enabled": load_line_alignment_enabled,
                "axis": "x",
                "position": "part_length_midplane",
                "feature": "wall",
            },
            "honeycomb_feature_alignment": {
                "align_x": honeycomb_align_x,
                "align_y": honeycomb_align_y,
                "target_x_mm": honeycomb_align_x_mm,
                "target_y_mm": honeycomb_align_y_mm,
                "x_feature": "y_directed_wall",
                "y_feature": "inclined_edge_zigzag_centerline",
                "scope": "center_features_only",
            },
        },
        "fill_field": {"mode": "fixed_cell_size", "drivers": []},
        "orientation_field": {"mode": "global_axis", "angle_deg": orientation_angle_deg, "constraints": []},
        "layer_embedding": layer_embedding,
        "quality_limits": {},
        "random_seed": random_seed,
    }
    config["part"]["specimen_variant"] = "bending"  # type: ignore[index]
    course_phase = params.get("continuous_course_phase", ["centered"])[0]
    config["lattice"]["continuous_course_phase"] = course_phase  # type: ignore[index]
    overlap_enabled = _query_bool(params, "double_wall_overlap_enabled", False)
    if overlap_enabled:
        overlap_mm = _query_float(params, "double_wall_overlap_mm", 0.20, positive=False)
        outer_auto_fit = _query_bool(params, "outer_frame_overlap_auto_fit", True)
        outer_overlap_mm = _query_float(params, "outer_frame_overlap_mm", 1.00, positive=False)
        config["lattice"]["double_wall_overlap_enabled"] = True  # type: ignore[index]
        config["lattice"]["double_wall_overlap_mm"] = overlap_mm  # type: ignore[index]
        config["lattice"]["outer_frame_overlap_auto_fit"] = outer_auto_fit  # type: ignore[index]
        config["lattice"]["outer_frame_overlap_mm"] = outer_overlap_mm  # type: ignore[index]
    staggered_seam_enabled = _query_bool(params, "resin_staggered_seam_enabled", False)
    if staggered_seam_enabled:
        seam_offset_mm = _query_float(params, "resin_staggered_seam_offset_mm", 0.40, positive=False)
        config["lattice"]["resin_staggered_seam_enabled"] = True  # type: ignore[index]
        config["lattice"]["resin_staggered_seam_offset_mm"] = seam_offset_mm  # type: ignore[index]
    fiber_corner_smoothing_enabled = _query_bool(params, "fiber_corner_smoothing_enabled", False)
    if fiber_corner_smoothing_enabled:
        has_legacy_offset = "fiber_corner_outward_offset_mm" in params
        legacy_offset_mm = _query_float(params, "fiber_corner_outward_offset_mm", 0.10, positive=False)
        h_offset_mm = _query_float(
            params,
            "fiber_corner_horizontal_outward_offset_mm",
            legacy_offset_mm if has_legacy_offset else 0.10,
            positive=False,
        )
        d_offset_mm = _query_float(
            params,
            "fiber_corner_diagonal_outward_offset_mm",
            legacy_offset_mm if has_legacy_offset else 0.25,
            positive=False,
        )
        corner_radius_mm = _query_float(params, "fiber_corner_radius_mm", 3.0, positive=True)
        config["lattice"]["fiber_corner_smoothing_enabled"] = True  # type: ignore[index]
        config["lattice"]["fiber_corner_outward_offset_mm"] = h_offset_mm  # type: ignore[index]
        config["lattice"]["fiber_corner_horizontal_outward_offset_mm"] = h_offset_mm  # type: ignore[index]
        config["lattice"]["fiber_corner_diagonal_outward_offset_mm"] = d_offset_mm  # type: ignore[index]
        config["lattice"]["fiber_corner_radius_mm"] = corner_radius_mm  # type: ignore[index]
        if "fiber_corner_min_radius_mm" in params:
            config["lattice"]["fiber_corner_min_radius_mm"] = _query_float(  # type: ignore[index]
                params, "fiber_corner_min_radius_mm", 1.0, positive=True
            )
    if "fiber_deposited_width_mm" in params or "fiber_line_width_mm" in params:
        width_key = (
            "fiber_deposited_width_mm"
            if "fiber_deposited_width_mm" in params
            else "fiber_line_width_mm"
        )
        config["lattice"]["fiber_deposited_width_mm"] = _query_float(  # type: ignore[index]
            params, width_key, 1.5, positive=True
        )
    if "fiber_pair_clearance_mm" in params:
        config["lattice"]["fiber_pair_clearance_mm"] = _query_float(  # type: ignore[index]
            params, "fiber_pair_clearance_mm", 0.10, positive=False
        )
    if "fiber_filament_diameter_mm" in params:
        config["lattice"]["fiber_filament_diameter_mm"] = _query_float(  # type: ignore[index]
            params, "fiber_filament_diameter_mm", 0.60, positive=True
        )
    if "fiber_layer_height_mm" in params:
        config["lattice"]["fiber_layer_height_mm"] = _query_float(  # type: ignore[index]
            params, "fiber_layer_height_mm", 0.10, positive=False
        )
    if "bending_span_mm" in params:
        config["part"]["bending_fixture"] = {  # type: ignore[index]
            "mode": "symmetric_three_point_y_lines",
            "span_mm": _query_float(params, "bending_span_mm", 96.92820323027551, positive=True),
        }
    spec = load_conformal_lattice_spec(config)
    # Informational estimates for both material options, sharing the same
    # requested top extent. Runtime always recomputes with its active presets.
    # Import lazily: the surface-domain model is also an input of the lattice
    # pipeline, so importing the full pipeline while this web module loads
    # would create a package-initialisation cycle.
    from ..conformal_lattice.pipeline import target_height_reference_plan

    config["target_height_reference_plan"] = target_height_reference_plan(
        spec,
        resin_layer_height_mm=layer_height_mm,
        fiber_layer_height_mm=CONFORMAL_MAPPING_REFERENCE_FIBER_LAYER_HEIGHT_MM,
    )
    return config


def run_surface_preview_server(host: str, port: int) -> None:
    """Start the independent local surface-preview server."""

    server = ThreadingHTTPServer((host, port), SurfacePreviewHandler)
    server.preview_domains = {}
    server.designer_state_path = _designer_state_path()

    print(f"KUKA surface preview running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()


class SurfacePreviewHandler(BaseHTTPRequestHandler):
    """Serve the future-embeddable web shell and sampled surface data."""

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(surface_preview_html())
            return
        if parsed.path == "/api/surface":
            try:
                params = parse_qs(parsed.query)
                domain = self._domain_from_params(params)
                payload = surface_payload(
                    params,
                    domain,
                    include_projection_geometry=params.get("compact", [""])[0] != "1",
                    rectangle_origin_lower_left=domain is None,
                )
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, **payload})
            return
        if parsed.path == "/api/material-estimate":
            try:
                from ..conformal_lattice.material_estimate import estimate_material
                params = parse_qs(parsed.query)
                config = conformal_lattice_config_payload(params)
                result = estimate_material(
                    config,
                    fiber_enabled=_query_bool(params, "material_fiber_enabled", True),
                )
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, **result})
            return
        if parsed.path == "/api/designer-state":
            self._send_json({"ok": True, "state": _load_designer_state(self.server.designer_state_path)})
            return
        if parsed.path == "/api/export-surface-config":
            try:
                params = parse_qs(parsed.query)
                config = graded_surface_config_payload(
                    params, self._domain_from_params(params, required=True)
                )
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                config,
                attachment_name="graded_surface_v1.json",
            )
            return
        if parsed.path == "/api/export-conformal-lattice-config":
            try:
                params = parse_qs(parsed.query)
                config = conformal_lattice_config_payload(params)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                config,
                attachment_name=honeycomb_download_filename(
                    config["source_surface"], config["lattice"],
                    extension=".json",
                ),
            )
            return
        if parsed.path == "/api/export-planar-lattice-config":
            try:
                params = parse_qs(parsed.query)
                config = planar_lattice_config_payload(params)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                config,
                attachment_name=honeycomb_download_filename(
                    config["source_surface"], config["lattice"],
                    extension=".json",
                ),
            )
            return
        if parsed.path == "/api/export-solid-double-sine-config":
            try:
                config = solid_double_sine_config_payload(parse_qs(parsed.query, keep_blank_values=True))
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json(config, attachment_name="solid_double_sine_experiment.json")
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/designer-state":
            try:
                raw_length = self.headers.get("Content-Length")
                if raw_length is None:
                    raise ValueError("designer state requires Content-Length")
                content_length = int(raw_length)
                if not 0 < content_length <= MAX_DESIGNER_STATE_BYTES:
                    raise ValueError("designer state must be between 1 byte and 32 KB")
                raw_state = json.loads(self.rfile.read(content_length).decode("utf-8"))
                if not isinstance(raw_state, dict):
                    raise ValueError("designer state must be an object")
                state = dict(raw_state)
                _save_designer_state(self.server.designer_state_path, state)
            except (UnicodeDecodeError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True})
            return
        if parsed.path != "/api/stl-domain":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            params = parse_qs(parsed.query)
            build_axis = params.get("build_axis", ["z"])[0]
            if build_axis not in ("x", "y", "z"):
                raise ValueError("build_axis must be x, y, or z")
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise ValueError("STL upload requires Content-Length")
            content_length = int(raw_length)
            if not 0 < content_length <= MAX_STL_BYTES:
                raise ValueError(f"STL must be between 1 byte and {MAX_STL_BYTES // 1024 // 1024} MB")
            data = self.rfile.read(content_length)
            file_name = unquote(self.headers.get("X-STL-File-Name", "model.stl"))
            domain = stl_projection_domain_from_bytes(
                data,
                file_name=file_name,
                build_axis=build_axis,
            )
        except (TypeError, ValueError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        domain_id = secrets.token_urlsafe(18)
        self.server.preview_domains[domain_id] = domain
        self._send_json({"ok": True, "domain_id": domain_id, "projection": domain.preview_payload()})

    def _domain_from_params(
        self, params: dict[str, list[str]], *, required: bool = False
    ) -> STLProjectionDomain | None:
        domain_id = params.get("domain_id", [""])[0]
        if not domain_id:
            if required:
                raise ValueError("import an STL before exporting a surface configuration")
            return None
        domain = self.server.preview_domains.get(domain_id)
        if domain is None:
            raise ValueError("the imported STL is no longer available; import it again")
        return domain

    def _send_html(self, content: str) -> None:
        encoded = content.encode("utf-8")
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
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if attachment_name:
            # HTTP headers use Latin-1; RFC 5987 carries the Chinese name.
            encoded_name = quote(attachment_name, safe="")
            fallback_name = attachment_name if attachment_name.isascii() else "honeycomb.json"
            self.send_header(
                "Content-Disposition",
                f"attachment; filename=\"{fallback_name}\"; filename*=UTF-8''{encoded_name}",
            )
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def surface_preview_html() -> str:
    """Return the self-contained browser shell without third-party dependencies."""

    return r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>KUKA 曲面预览器</title>
  <style>
    :root { color-scheme: light; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; color: #152033; background: #f4f7fb; }
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    body { margin: 0; min-width: 320px; }
    main { max-width: 1600px; margin: 0 auto; padding: 14px clamp(12px, 1.5vw, 22px) 20px; }
    header { margin-bottom: 12px; }
    h1 { margin: 0; font-size: clamp(23px, 2.4vw, 30px); line-height: 1.18; letter-spacing: -.02em; }
    header p { color: #526074; margin: 5px 0 0; font-size: 14px; line-height: 1.4; }
    .workspace { display: flex; flex-direction: column; gap: 10px; }
    .panel { background: #fff; border: 1px solid #dbe3ef; border-radius: 12px; box-shadow: 0 6px 20px rgba(32, 52, 82, .06); }
    .controls { margin: 0; }
    .controlGrid { display: grid; grid-template-columns: minmax(260px, .95fr) minmax(360px, 1.3fr) minmax(250px, .9fr) minmax(290px, 1fr); gap: 10px; align-items: stretch; }
    .controlGroup { position: relative; min-width: 0; height: 100%; padding: 12px 13px; display: flex; flex-direction: column; }
    .groupHeading { display: flex; align-items: center; justify-content: space-between; gap: 8px; min-height: 24px; margin-bottom: 8px; }
    .groupHeadingActions { display: flex; align-items: center; gap: 6px; }
    .controlGroup h2, .preview h2 { margin: 0; font-size: 15px; line-height: 1.25; }
    .parameterGrid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px 10px; align-items: end; }
    .partParameterGrid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .surfaceParameterGrid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .bendingParameterGrid { grid-template-columns: repeat(3, minmax(0, 1fr)); flex: 1; align-content: center; }
    .transitionParameterGrid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .partParameterGrid .variantField { grid-column: span 1; }
    .partParameterGrid .baseCellField { grid-column: span 2; }
    #tensileWaveFields, #manualSurfaceFields, #bendingFixtureFields, #inspectionPointFields { display: contents; }
    .surfaceParameterGrid .surfaceModeField { grid-column: span 2; }
    .bendingParameterGrid .inspectionToggle { grid-column: span 1; min-height: 34px; grid-template-columns: auto 17px; align-content: center; justify-content: center; gap: 8px; padding: 5px 8px; border: 1px solid #d9e5f4; border-radius: 8px; background: #f5f9fd; }
    .bendingParameterGrid .inspectionToggle label { white-space: nowrap; }
    .bendingParameterGrid .inspectionToggle input { justify-self: center; }
    .bendingParameterGrid #inspectionPointFields > .field { grid-column: span 1; }
    .compactAction { align-self: end; margin: 0; }
    .parameterGrid + button, .parameterGrid + .parameterGrid, .controlGroup > button { margin-top: 8px; }
    .field { display: grid; grid-template-columns: 1fr 104px; align-items: center; gap: 8px; margin: 5px 0; }
    .parameterGrid .field { grid-template-columns: 1fr; align-content: end; gap: 4px; margin: 0; }
    label { font-size: 12.5px; line-height: 1.25; color: #38475d; }
    input { width: 100%; min-height: 34px; border: 1px solid #bdcadb; border-radius: 7px; padding: 5px 7px; color: #142238; font: inherit; font-variant-numeric: tabular-nums; }
    input[type="checkbox"] { width: 17px; height: 17px; min-height: 0; justify-self: start; padding: 0; }
    input:disabled { background: #f0f4f8; color: #7b8798; cursor: not-allowed; }
    input:focus { outline: 3px solid rgba(36, 122, 207, .18); border-color: #247acf; }
    .divider { height: 1px; background: #e6ecf4; margin: 12px 0; }
    button { width: 100%; min-height: 34px; border: 0; border-radius: 8px; padding: 7px 10px; background: #126fd1; color: white; font: 600 13px inherit; cursor: pointer; }
    button:hover { background: #075eaf; }
    button:disabled { background: #9ba9ba; cursor: not-allowed; }
    button.secondary { background: #eaf2fb; color: #0b5da9; margin-top: 6px; }
    button.secondary:hover { background: #dcebf9; }
    button.headingAction { width: auto; min-height: 24px; padding: 3px 8px; border: 1px solid #d2e1f2; border-radius: 7px; background: #eaf2fb; color: #0b5da9; font-size: 12px; white-space: nowrap; }
    button.headingAction:hover { background: #dcebf9; }
    select { width: 100%; min-height: 34px; border: 1px solid #bdcadb; border-radius: 7px; padding: 5px 7px; color: #142238; font: inherit; background: #fff; }
    .fileInput { margin: 6px 0 0; font-size: 12px; }
    .modelMeta { min-height: 17px; margin: 6px 0 0; color: #526074; font-size: 12px; line-height: 1.4; word-break: break-word; }
    .hint { margin: 8px 0 0; color: #66758b; font-size: 12px; line-height: 1.45; }
    .designSummary { margin: 7px 0 0; padding: 7px 8px; border: 1px solid #d9e5f4; border-radius: 8px; background: #f5f9fd; color: #40516a; font-size: 12px; line-height: 1.45; }
    .designSummary.error { border-color: #f0c5c2; background: #fff7f6; color: #a52a21; }
    .helpTipWrap { position: relative; flex: 0 0 auto; }
    button.helpTip { width: 24px; height: 24px; min-height: 24px; padding: 0; border: 1px solid #c9d7e8; border-radius: 50%; background: #f3f7fc; color: #35618f; font-size: 12px; line-height: 1; }
    button.helpTip:hover, button.helpTip:focus-visible { background: #e5effa; color: #0b5da9; }
    button.helpTip:focus-visible { outline: 3px solid rgba(36, 122, 207, .2); outline-offset: 2px; }
    .tipBubble { position: absolute; top: calc(100% + 8px); right: 0; z-index: 20; visibility: hidden; width: min(390px, calc(100vw - 44px)); max-height: min(62vh, 520px); overflow: auto; padding: 12px 13px; border: 1px solid #cbd9e9; border-radius: 10px; background: #fff; box-shadow: 0 14px 32px rgba(32, 52, 82, .16); color: #40516a; font-size: 12px; line-height: 1.6; text-align: left; }
    .helpTipWrap:hover .tipBubble, .helpTipWrap:focus-within .tipBubble { visibility: visible; }
    .tipBubble strong { display: block; margin-bottom: 5px; color: #23364f; font-size: 12px; }
    .tipText { display: block; }
    .tipText + .tipText, .tipText + .designSummary, .designSummary + .designSummary { margin-top: 8px; }
    .tipText + strong { display: block; margin-top: 10px; }
    .tipBubble .designSummary { margin-bottom: 0; box-shadow: none; }
    .subsectionLabel { margin: 9px 0 6px; padding-top: 8px; border-top: 1px solid #e6ecf4; color: #526074; font-size: 12px; font-weight: 600; }
    .materialBar { margin-top: 10px; padding: 12px 14px; background: linear-gradient(120deg, #f2f8ff 0%, #eef3fb 100%); border-color: #cfe0f2; }
    .materialHeading { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
    .materialHeading h2 { margin: 0; font-size: 14px; letter-spacing: .01em; }
    .materialToggle { display: flex; align-items: center; gap: 7px; color: #40516a; font-size: 12px; white-space: nowrap; }
    .materialToggle input { margin: 0; }
    .materialSegmented { display: inline-flex; border: 1px solid #bdcadb; border-radius: 8px; overflow: hidden; background: #fff; }
    .materialSegmented button { width: auto; min-width: 64px; min-height: 28px; margin: 0; padding: 3px 10px; border-radius: 0; background: #fff; color: #40516a; font: 600 12px inherit; }
    .materialSegmented button + button { border-left: 1px solid #dbe3ef; }
    .materialSegmented button.active { background: #126fd1; color: #fff; }
    .materialValue { margin-top: 9px; font-size: 15px; line-height: 1.5; color: #142238; font-weight: 600; font-variant-numeric: tabular-nums; }
    .materialValue.error { color: #b42318; font-weight: 500; }
    .materialNote { margin: 7px 0 0; color: #66758b; font-size: 11.5px; line-height: 1.45; }
    .actionBar { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; padding: 8px 10px; }
    .actionHeading { display: flex; align-items: center; gap: 8px; min-width: max-content; }
    .actionHeading h2 { margin: 0; font-size: 14px; }
    .exportActions { display: flex; justify-content: flex-end; gap: 7px; margin-left: auto; }
    .exportActions button { width: auto; min-width: 176px; margin: 0; }
    .solidExperimentExport { display: flex; flex: 1 0 100%; flex-wrap: wrap; align-items: center; gap: 8px; padding-top: 8px; border-top: 1px solid #e6ecf4; }
    .solidExperimentExport .field { grid-template-columns: auto 76px; margin: 0; }
    .solidExperimentExport button { width: auto; min-width: 176px; }
    .solidExperimentExport .designSummary { flex: 1 1 320px; margin: 0; }
    details.advanced { margin-top: 8px; color: #40516a; font-size: 12.5px; }
    .transitionParameterGrid details.advanced { grid-column: span 1; align-self: center; margin-top: 0; padding-top: 1px; }
    .transitionParameterGrid details.advanced[open] { grid-column: 1 / -1; }
    details.advanced summary { cursor: pointer; color: #2e405a; font-weight: 600; }
    .advancedBody { padding-top: 4px; }
    .preview { position: relative; overflow: visible; }
    .previewChrome { display: grid; grid-template-columns: minmax(210px, .7fr) minmax(0, 3fr); gap: 14px; align-items: center; padding: 9px 12px; }
    .previewHead { min-width: 0; display: flex; justify-content: space-between; gap: 8px; align-items: center; }
    .previewToolbar { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
    .previewToolbar .field { grid-template-columns: minmax(96px, 1fr) minmax(128px, 1.35fr); gap: 7px; margin: 0; }
    .stats { display: flex; flex-wrap: wrap; gap: 7px; justify-content: end; }
    .tipBubble .stats { justify-content: start; }
    .stat { border: 1px solid #dae4f1; border-radius: 999px; padding: 4px 8px; color: #40516a; font-size: 12px; white-space: nowrap; }
    canvas { display: block; width: 100%; height: clamp(340px, 46vh, 560px); border-top: 1px solid #edf1f6; background: linear-gradient(180deg, #fbfdff 0%, #eef4fa 100%); touch-action: none; cursor: grab; }
    canvas.isDragging { cursor: grabbing; }
    .status { display: none; margin: 0; padding: 8px 12px 9px; color: #68778c; font-size: 12px; border-top: 1px solid #edf1f6; }
    .status.error { display: block; color: #b42318; }
    @media (max-width: 1180px) { .controlGrid { grid-template-columns: repeat(2, minmax(0, 1fr)); } .partParameterGrid, .surfaceParameterGrid { grid-template-columns: repeat(3, minmax(0, 1fr)); } .bendingParameterGrid, .transitionParameterGrid { grid-template-columns: repeat(2, minmax(0, 1fr)); } .surfaceParameterGrid .surfaceModeField { grid-column: span 2; } .bendingParameterGrid .inspectionToggle { grid-column: span 2; } .previewChrome { grid-template-columns: 1fr; gap: 8px; } .actionBar { align-items: stretch; flex-direction: column; } .actionHeading { justify-content: space-between; width: 100%; } .exportActions { width: 100%; margin-left: 0; } .exportActions button { flex: 1; min-width: 0; } }
    @media (max-width: 760px) { main { padding: 12px; } header { margin-bottom: 10px; } .controlGrid, .previewToolbar { grid-template-columns: 1fr; } .exportActions { flex-direction: column; } .exportActions button, .solidExperimentExport button { width: 100%; } .previewToolbar .field { grid-template-columns: minmax(110px, 1fr) minmax(150px, 1.4fr); } canvas { height: 360px; } }
    @media (max-width: 480px) { .field, .previewToolbar .field, .parameterGrid { grid-template-columns: 1fr; } .partParameterGrid .variantField, .surfaceParameterGrid .surfaceModeField, .bendingParameterGrid .inspectionToggle, .transitionParameterGrid details.advanced { grid-column: 1 / -1 !important; } input[type="checkbox"] { justify-self: start; } canvas { height: 340px; } }

    /* ===== 蜂窝设计器极简美学与悬停提示优化层 ===== */
    html, body { overflow-x: clip; background: #f1f5f9; }
    main { max-width: 1560px; padding: 10px clamp(14px, 1.5vw, 22px) 16px; }
    header { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 8px; }
    h1 { font-size: 19px; font-weight: 700; color: #0f172a; letter-spacing: -0.015em; }
    .headerMetaChip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border: 1px solid #dbe4f0; border-radius: 999px; background: #ffffff; color: #64748b; font-size: 11.5px; white-space: nowrap; }
    .workspace { gap: 8px; }
    .panel { border-color: #e2e8f0; border-radius: 10px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); }
    .controls { display: flex; flex-direction: column; gap: 8px; }
    .controls .controlGrid { grid-template-columns: minmax(270px, 1.05fr) minmax(350px, 1.32fr) minmax(265px, .95fr) minmax(280px, 1.02fr); gap: 8px; }
    .controls .controlGroup { padding: 10px 12px; }
    .groupHeading { min-height: 22px; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #edf2f7; }
    .controlGroup h2, .preview h2 { font-size: 13.5px; font-weight: 700; color: #0f172a; }
    .controls .parameterGrid { gap: 6px 8px; }
    .controls .bendingParameterGrid { grid-template-columns: repeat(2, minmax(0, 1fr)); align-content: start; flex: 0 1 auto; }
    .controls .transitionParameterGrid { grid-template-columns: repeat(2, minmax(0, 1fr)); align-content: start; }
    .controls .partParameterGrid { grid-template-columns: repeat(3, minmax(0, 1fr)); align-content: start; }
    .controls .surfaceParameterGrid { grid-template-columns: repeat(4, minmax(0, 1fr)); align-content: start; }
    .controls label { font-size: 11.5px; font-weight: 600; color: #475569; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .controls label[data-tip] { cursor: help; text-decoration: underline dotted rgba(100, 116, 139, 0.55); text-underline-offset: 2px; }
    .controls input:not([type="checkbox"]), .controls select, .previewToolbar select {
      height: 31px;
      min-height: 31px;
      padding: 4px 8px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      font-size: 12.5px;
      background: #ffffff;
      color: #0f172a;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .controls input:not([type="checkbox"]):hover, .controls select:hover, .previewToolbar select:hover { border-color: #94a3b8; }
    .controls input[type="checkbox"] { accent-color: #126fd1; cursor: pointer; }
    .inlineSwitchField {
      grid-column: 1 / -1;
      display: flex !important;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      min-height: 30px;
      margin-top: 2px !important;
      padding: 4px 9px;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      background: #f8fafc;
    }
    .inlineSwitchField label { margin: 0; font-size: 12px; color: #334155; cursor: pointer; }
    .axisCheckField {
      display: flex !important;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      height: 31px;
      padding: 0 8px;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      background: #f8fafc;
    }
    .axisCheckField label { margin: 0; font-size: 11.5px; color: #334155; cursor: pointer; }
    .controls .bendingParameterGrid .inspectionToggle {
      grid-column: span 1;
      min-height: 31px;
      height: 31px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 9px;
      border-radius: 6px;
      border-color: #dbe4f0;
      background: #f8fafc;
    }
    .controls button { min-height: 31px; height: 31px; padding: 4px 10px; border-radius: 6px; font-size: 12.5px; white-space: nowrap; }
    .controls button.secondary { margin-top: 0; border: 1px solid #cfe0f3; background: #f0f7ff; color: #0b5da9; }
    .controls button.secondary:hover { background: #e1effe; }
    .controls button.headingAction { min-height: 22px; height: 22px; padding: 0 8px; font-size: 11.5px; }
    .controls button.helpTip, .previewHead button.helpTip { width: 22px; height: 22px; min-height: 22px; font-size: 11.5px; font-weight: 700; border-color: #cbd9e9; background: #f8fafc; color: #3b6998; }
    .controls .transitionParameterGrid details.advanced { grid-column: 1 / -1; margin-top: 2px; padding-top: 4px; border-top: 1px dashed #e2e8f0; font-size: 12px; }
    .controls .transitionParameterGrid details.advanced summary { font-size: 12px; color: #475569; }
    .controls .transitionParameterGrid details.advanced .advancedBody { padding-top: 6px; grid-template-columns: repeat(3, minmax(0, 1fr)); }
    /* 精简单行导出条 */
    .controls .actionBar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 12px;
      padding: 7px 12px;
      background: #ffffff;
    }
    .controls .actionHeading { gap: 6px; }
    .controls .actionHeading h2 { font-size: 13px; color: #0f172a; }
    .controls .exportActions { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-left: 0; }
    .controls .exportActions button { min-width: 0; padding: 4px 12px; }
    .controls .solidExperimentExport {
      display: flex;
      flex: 0 1 auto;
      flex-wrap: nowrap;
      align-items: center;
      gap: 7px;
      margin-left: auto;
      padding-top: 0;
      padding-left: 12px;
      border-top: 0;
      border-left: 1px solid #e2e8f0;
    }
    .controls .solidExperimentExport .field { display: flex; align-items: center; gap: 6px; margin: 0; }
    .controls .solidExperimentExport .field input { width: 58px; }
    .controls .solidExperimentExport button { min-width: 0; padding: 4px 11px; }
    /* 精简单行材料用量仪表条（悬停显示理论说明） */
    .controls .materialBar {
      position: relative;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 14px;
      margin-top: 0;
      padding: 7px 12px;
      background: linear-gradient(90deg, #f4f9ff 0%, #f8fafc 100%);
      border-color: #d6e4f3;
    }
    .controls .materialHeading { display: flex; align-items: center; gap: 10px; flex: 0 0 auto; }
    .controls .materialHeading h2 { font-size: 13px; color: #0f172a; }
    .controls .materialSegmented { border-color: #cbd5e1; border-radius: 6px; }
    .controls .materialSegmented button { min-width: 58px; min-height: 26px; height: 26px; padding: 2px 10px; font-size: 12px; }
    .controls .materialToggle { font-size: 12px; font-weight: 600; color: #334155; cursor: pointer; }
    .controls .materialValue { margin-top: 0; margin-left: auto; font-size: 13px; line-height: 1.35; color: #0f172a; text-align: right; cursor: help; }
    .controls .materialNote { display: none; }
    /* 预览面板与单行工具栏 */
    .preview .previewChrome {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 14px;
      padding: 7px 12px;
    }
    .preview .previewHead { gap: 7px; }
    .preview .previewToolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 12px;
      margin-left: auto;
    }
    .preview .previewToolbar .field { display: flex; align-items: center; gap: 6px; margin: 0; }
    .preview .previewToolbar label { font-size: 11.5px; font-weight: 600; color: #475569; white-space: nowrap; }
    .preview .previewToolbar select { width: auto; min-width: 126px; }
    #previewMode { min-width: 190px; }
    .preview canvas { height: clamp(390px, 50vh, 560px); border-radius: 0 0 10px 10px; }
    /* 智能定位悬浮气泡（永不溢出视口） */
    .tipBubble {
      width: min(350px, calc(100vw - 24px));
      max-height: min(64vh, 460px);
      padding: 11px 13px;
      border-color: #cbd5e1;
      border-radius: 10px;
      background: rgba(255, 255, 255, 0.98);
      backdrop-filter: blur(8px);
      box-shadow: 0 14px 34px rgba(15, 23, 42, 0.18);
      font-size: 12px;
      line-height: 1.55;
      overflow-x: hidden;
      pointer-events: auto;
    }
    .tipBubble .stat {
      white-space: normal;
      overflow-wrap: anywhere;
      border-radius: 8px;
      line-height: 1.4;
    }
    .floatingFieldTip {
      position: fixed;
      z-index: 90;
      max-width: min(320px, calc(100vw - 24px));
      padding: 7px 10px;
      border-radius: 7px;
      background: rgba(15, 23, 42, 0.94);
      color: #f8fafc;
      font-size: 12px;
      line-height: 1.5;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);
      pointer-events: none;
      opacity: 0;
      transform: translateY(3px);
      transition: opacity 110ms ease, transform 110ms ease;
    }
    .floatingFieldTip.visible {
      opacity: 1;
      transform: translateY(0);
    }
    @media (max-width: 1260px) {
      .controls .controlGrid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .controls .solidExperimentExport { margin-left: 0; padding-left: 0; border-left: 0; padding-top: 6px; border-top: 1px solid #e2e8f0; width: 100%; }
      .controls .materialValue { margin-left: 0; text-align: left; }
    }
    @media (max-width: 760px) {
      .controls .controlGrid { grid-template-columns: 1fr; }
      .preview .previewToolbar { margin-left: 0; }
    }
  </style>
</head>
<body>
  <main>
    <header title="在矩形实体上定义双正弦共形曲面与六边形格栅；可独立选择拉伸或弯曲试件版本，导出 JSON 后回到主切片器生成路径与送入 Core。">
      <h1>蜂窝网格共形设计器</h1>
      <span class="headerMetaChip" data-tip="所有参数说明与实时统计均已收纳：将鼠标悬停在参数名称或卡片右上角 i 图标上即可查看详情。">悬停参数或 i 查看详情</span>
    </header>
    <section class="workspace">
      <form class="controls" id="surfaceForm">
        <div class="controlGrid">
        <section class="panel controlGroup">
          <div class="groupHeading">
            <h2>矩形实体</h2>
            <div class="helpTipWrap">
              <button type="button" class="helpTip" aria-label="查看矩形实体说明" aria-describedby="partGroupHelp"><span aria-hidden="true">i</span></button>
              <div class="tipBubble" id="partGroupHelp" role="tooltip">
                <strong>零件与弯曲工作段</strong>
                <span class="tipText" id="fiberAwareHeightHint">高度是最终期望厚度。无纤维按树脂层高取最近完整层数；有纤维把界面抬高计入总厚度，再选最近完整层栈。等距时取较薄值；最终按主界面的实际层高重新计算。</span>
                <span class="tipText" id="modelMeta">外边界固定为矩形，全长均为连续蜂窝工作段；新共形流程不读取 STL，也不继承 STL 中的蜂窝孔壁。</span>
                <strong>蜂窝与连续路径</strong>
                <span class="tipText">连续路径蜂窝：边长控制孔洞尺寸，蜂窝相位控制孔洞相对加载线的位置。弯曲基准将母板沿 X 平移 −Px/4，使跨中加载线穿过斜边中点；Px=3a+4/√3 mm。300 × 300 mm 母板先移相，再按工作区裁剪。</span>
                <span class="tipText">红线为 2 mm 连续纤维的中心线预览；黄色为孔洞参考，绿色点为起点、深红点为终点。边界允许出现截断六边形，但路径不会穿入外轮廓。</span>
                <div class="designSummary" id="latticeDesignSummary" aria-live="polite"></div>
                <div class="designSummary" id="latticeLengthSummary" aria-live="polite">连续路径总长将在曲面预览更新后显示。</div>
              </div>
            </div>
          </div>
          <div class="parameterGrid partParameterGrid">
            <div class="field"><label for="part_length_mm" data-tip="零件沿 X 方向总长度（mm），曲面波长与波数按完整 X 长度计算。">长度 X (mm)</label><input id="part_length_mm" type="number" min="0.001" step="1" value="150"></div>
            <div class="field"><label for="part_width_mm" data-tip="零件沿 Y 方向总宽度（mm），曲面波长与波数按完整 Y 宽度计算。">宽度 Y (mm)</label><input id="part_width_mm" type="number" min="0.001" step="1" value="60"></div>
            <div class="field"><label for="part_height_mm" data-tip="期望最终物理厚度（mm）。固定树脂层栈，最终按主界面的实际树脂层高取最近整层数。">厚度 (mm)</label><input id="part_height_mm" type="number" min="0.001" step="0.1" value="7" aria-describedby="fiberAwareHeightHint"></div>
            <div class="field baseCellField"><label for="base_cell_size_mm" data-tip="正六边形孔洞参考边长 a（mm），连续纤维丝束按 2 mm 宽度贴壁生成。">六边形边长 (mm)</label><input id="base_cell_size_mm" type="number" min="0.001" step="0.01" value="10"></div>
          </div>
          <!-- Kept only so the still-supported legacy JSON form remains readable while
               the new continuous-course topology is preview-only. -->
          <div hidden aria-hidden="true">
            <input id="wall_width_mm" value="2">
            <input id="orientation_angle_deg" value="0">
            <input id="align_load_line" type="checkbox">
            <input id="honeycomb_align_x" type="checkbox">
            <input id="honeycomb_align_x_mm" value="75">
            <input id="honeycomb_align_y" type="checkbox">
            <input id="honeycomb_align_y_mm" value="25">
            <button type="button" id="centreHoneycombAlignment"></button>
            <span id="loadLineAlignmentHint"></span><span id="honeycombAlignmentHint"></span>
          </div>
        </section>
        <section class="panel controlGroup">
          <div class="groupHeading">
            <h2>曲面参数</h2>
            <div class="groupHeadingActions">
              <button type="button" class="headingAction" id="applyTensilePreset">应用预设</button>
              <div class="helpTipWrap">
                <button type="button" class="helpTip" aria-label="查看曲面参数说明" aria-describedby="surfaceGroupHelp"><span aria-hidden="true">i</span></button>
                <div class="tipBubble" id="surfaceGroupHelp" role="tooltip">
                  <strong>曲面定义</strong>
                  <span class="tipText" id="curvatureAxesHint">X、Y 同时启用为双正弦曲面；只启用一个方向为单正弦曲面；全部关闭时预览和“连续路径 JSON”导出均自动使用现有平面蜂窝合同。</span>
                  <span class="tipText" id="tensileWaveHint">仅允许 0.5、1.5、2.5… 等半整数波数。波数按完整试样 X/Y 尺寸归一化：自动计算 λx、λy 与相位，使试样中心为正峰，四周边界回到 H=0；改变矩形尺寸不会改变无量纲曲面构型。</span>
                  <span class="tipText" id="phasePiHint">输入 π 的倍数：1 表示 π，0.5 表示 π/2，1.5 表示 3π/2；导出的设计 JSON 仍以 rad 保存。</span>
                </div>
              </div>
            </div>
          </div>
          <div class="parameterGrid surfaceParameterGrid">
            <div class="field axisCheckField"><label for="curvature_x_enabled" data-tip="启用沿 X 方向的正弦起伏；X/Y 均关闭时自动切换为平面蜂窝模式。">X 曲率</label><input id="curvature_x_enabled" type="checkbox" checked></div>
            <div class="field axisCheckField"><label for="curvature_y_enabled" data-tip="启用沿 Y 方向的正弦起伏；仅开单向为单正弦曲面，双开为双正弦曲面。">Y 曲率</label><input id="curvature_y_enabled" type="checkbox" checked></div>
            <div class="field surfaceModeField"><label for="surface_parameter_mode" data-tip="中心对称波数：自动换算波长与相位使中心正峰、边界归零；手动波长/相位：直接指定 λ 与 φ。">参数策略</label><select id="surface_parameter_mode"><option value="tensile_centered_wave_count" selected>中心对称波数</option><option value="manual_wavelength_phase">手动波长/相位</option></select></div>
            <div class="field"><label for="amplitude_mm" data-tip="正弦曲面半波幅值 A（mm），完整波峰到波谷总落差为 2A。">幅值 A</label><input id="amplitude_mm" type="number" step="0.01" value="1.5"></div>
            <div class="field"><label for="z_reference_mm" data-tip="曲面高度场基准偏移 Z_ref（mm），通常保持 0。">Z 基准</label><input id="z_reference_mm" type="number" step="0.01" value="0"></div>
          <div id="tensileWaveFields">
            <div class="field"><label for="wave_count_x" data-tip="沿 X 全长的半整数波数（如 0.5、1.5、2.5），自动保证中心为波峰、边界归零。">X 波数 nx</label><input id="wave_count_x" type="number" min="0.5" step="1" value="2.5"></div>
            <div class="field"><label for="wave_count_y" data-tip="沿 Y 全宽的半整数波数（如 0.5、1.5），自动保证中心为波峰、边界归零。">Y 波数 ny</label><input id="wave_count_y" type="number" min="0.5" step="1" value="0.5"></div>
          </div>
          <div id="manualSurfaceFields" hidden>
            <div class="field"><label for="wavelength_x_mm" data-tip="X 向空间波长 λx（mm）。">X 波长 λx</label><input id="wavelength_x_mm" type="number" min="0.001" step="0.1" value="100"></div>
            <div class="field"><label for="wavelength_y_mm" data-tip="Y 向空间波长 λy（mm）。">Y 波长 λy</label><input id="wavelength_y_mm" type="number" min="0.001" step="0.1" value="66.667"></div>
            <div class="field"><label for="phase_x_pi" data-tip="X 相位 φx（以 π 为单位，1 表示 π，0.5 表示 π/2）。">X 相位 (π)</label><input id="phase_x_pi" type="number" step="0.25" value="1" aria-describedby="phasePiHint"></div>
            <div class="field"><label for="phase_y_pi" data-tip="Y 相位 φy（以 π 为单位，1 表示 π，0.5 表示 π/2）。">Y 相位 (π)</label><input id="phase_y_pi" type="number" step="0.25" value="1" aria-describedby="phasePiHint"></div>
          </div>
          </div>
        </section>
        <section class="panel controlGroup">
          <div class="groupHeading">
            <h2>弯曲检验</h2>
            <div class="helpTipWrap">
              <button type="button" class="helpTip" aria-label="查看弯曲检验说明与摘要" aria-describedby="bendingGroupHelp"><span aria-hidden="true">i</span></button>
              <div class="tipBubble" id="bendingGroupHelp" role="tooltip">
                <strong>三点弯曲预览</strong>
                <span class="tipText" id="bendingFixtureHint">蜂窝相位会改变预览及实际连续路径，曲面相位不变。跨度仅记录夹具布置并绘制三条 Y 向标线，不改变打印路径。基准跨度为 3Px，使左右支承处蜂窝接触分布一致；这是结构对比方案，不是标准材料弯曲试样认证。</span>
                <span class="tipText" id="checkPointHint">启用后可查看任意点的 H、坡度和平均曲率；尺寸变化时，超出矩形范围的坐标会自动收回到范围内。</span>
                <div class="designSummary" id="bendingFixtureSummary" aria-live="polite"></div>
              </div>
            </div>
          </div>
        <div class="parameterGrid bendingParameterGrid">
          <div id="bendingFixtureFields">
            <div class="field"><label for="continuous_course_phase" data-tip="控制蜂窝胞元相对跨中加载线的相位；斜边中点加载使跨中落在斜壁中点，曲面相位保持不变。">蜂窝相位</label><select id="continuous_course_phase" aria-describedby="bendingFixtureHint"><option value="bending_zigzag_midline">斜边中点</option><option value="centered" selected>居中相位</option></select></div>
            <div class="field"><label for="double_wall_overlap_enabled" data-tip="黄金方案 A（默认启用）：缩小共享双壁排布距并可选自动微调边长与外框强咬合，零新增剪纤。">双壁搭接防拉脱</label><input id="double_wall_overlap_enabled" type="checkbox" checked></div>
            <div class="field" id="doubleWallOverlapMmField"><label for="double_wall_overlap_mm" data-tip="共享水平双壁搭接量（mm），默认 0.20 mm。">双壁搭接 (mm)</label><input id="double_wall_overlap_mm" type="number" min="0" max="0.6" step="0.05" value="0.20"></div>
            <div class="field" id="outerFrameOverlapMmField"><label for="outer_frame_overlap_mm" data-tip="最外水平壁与长边外框重叠量（mm），默认 1.00 mm。">外框搭接 (mm)</label><input id="outer_frame_overlap_mm" type="number" min="0.25" max="1.5" step="0.05" value="1.00"></div>
            <div class="field" id="outerFrameAutoFitField"><label for="outer_frame_overlap_auto_fit" data-tip="按目标外框搭接量自动微调等效边长，保证整行排布、0 边缘碎段。">自动微调边长</label><input id="outer_frame_overlap_auto_fit" type="checkbox" checked></div>
            <div class="field bendingSpanField"><label for="bending_span_preview_mm" data-tip="三点弯曲下支承跨度预览线（mm），仅作夹具参考，不改变打印路径。">跨度 (mm)</label><input id="bending_span_preview_mm" type="number" min="0.001" step="any" value="70" aria-describedby="bendingFixtureHint bendingFixtureSummary"></div>
            <button type="button" class="secondary compactAction" id="restoreBendingSpanPreview" data-tip="将弯曲支承跨度重置为当前蜂窝周期 3Px，使左右支点接触对称。">匹配 3Px</button>
          </div>
          <div class="field inspectionToggle"><label for="inspection_enabled" data-tip="勾选后可在画布与统计气泡中检查任意 (X, Y) 点的高度 H、坡度与平均曲率。">检验点</label><input id="inspection_enabled" type="checkbox"></div>
          <div id="inspectionPointFields" hidden>
            <div class="field"><label for="check_x_mm" data-tip="曲面局部检验点 X 坐标（mm）。">检验 X (mm)</label><input id="check_x_mm" type="number" min="0" step="0.1" value="75" aria-describedby="checkPointHint"></div>
            <div class="field"><label for="check_y_mm" data-tip="曲面局部检验点 Y 坐标（mm）。">检验 Y (mm)</label><input id="check_y_mm" type="number" min="0" step="0.1" value="30" aria-describedby="checkPointHint"></div>
          </div>
        </div>
        </section>
        <section class="panel controlGroup">
          <div class="groupHeading">
            <h2>对称层间渐变</h2>
            <div class="helpTipWrap">
              <button type="button" class="helpTip" aria-label="查看层间渐变说明与摘要" aria-describedby="transitionGroupHelp"><span aria-hidden="true">i</span></button>
              <div class="tipBubble" id="transitionGroupHelp" role="tooltip">
                <strong>层间过渡规则</strong>
                <span class="tipText" id="transitionStepHint">步数是从 α=0 边界层到首次 α=1 层经历的层间间隔数。默认根据设计器参考层数自动计算；手动修改后保留该值，并在最终实际层栈上重新核验。</span>
                <span class="tipText">层号自下而上从 1 开始。填 2 表示第 1 层为平面、第 2 层首次出现非零曲率；导出仍保留旧映射器所需的零基边界层索引。</span>
                <span class="tipText">曲面采样 X/Y 参与共形计算；预览网格密度只影响本页显示。格栅相位由导出流程在实际曲面相位域自动避让，避免蜂窝墙与矩形外边界重合；参数化固定使用 LSCM、最远边界锚点和无切缝。</span>
                <div class="designSummary" id="layerProgressionSummary" aria-live="polite"></div>
              </div>
            </div>
          </div>
        <div class="parameterGrid transitionParameterGrid">
          <div class="field"><label for="surface_start_layer" data-tip="首个出现非零曲率的物理层号（从 1 起算）。填 2 表示底面第 1 层与顶层全平，第 2 层起均匀过渡。">起始曲率层</label><input id="surface_start_layer" type="number" min="2" step="1" value="2"></div>
          <div class="field"><label for="transition_step_count" data-tip="从 α=0 平层过渡到 α=1 满曲率层所用的层间步数；步数越多，过渡区局部层高越均匀。">完整曲率步数</label><input id="transition_step_count" type="number" min="1" step="1" value="6" aria-describedby="transitionStepHint"></div>
          <div class="field"><label for="layer_transition" data-tip="线性等步长：过渡区每层增量 Δα 恒定，局部层高最均匀（推荐）；Smoothstep 平滑：S 型缓入缓出（兼容旧配置）。">渐变曲线</label><select id="layer_transition"><option value="linear" selected>线性等步长</option><option value="smoothstep">Smoothstep 平滑</option></select></div>
          <input id="transition_step_policy" type="hidden" value="auto_to_midplane">
          <button type="button" class="secondary compactAction" id="restoreAutomaticTransition" data-tip="恢复按总层数与起始曲率层自动计算对称中面过渡步数。">恢复自动步数</button>
          <details class="advanced">
            <summary>高级参数</summary>
            <div class="advancedBody parameterGrid">
              <div class="field"><label for="samples_x">曲面采样 X</label><input id="samples_x" type="number" min="2" max="512" step="1" value="49"></div>
              <div class="field"><label for="samples_y">曲面采样 Y</label><input id="samples_y" type="number" min="2" max="512" step="1" value="49"></div>
              <div class="field"><label for="boundary_mode">边界策略</label><select id="boundary_mode"><option value="clip" selected>裁剪至矩形</option><option value="inset">向内缩进</option></select></div>
              <div class="field"><label for="random_seed">随机种子</label><input id="random_seed" type="number" min="0" step="1" value="0"></div>
              <div class="field"><label for="samples">预览网格密度</label><input id="samples" type="number" min="8" max="120" step="1" value="49"></div>
            </div>
          </details>
        </div>
        </section>
        </div>
        <section class="panel actionBar">
          <div class="actionHeading">
            <h2>导出与重置</h2>
            <div class="helpTipWrap">
              <button type="button" class="helpTip" aria-label="查看导出说明" aria-describedby="exportGroupHelp"><span aria-hidden="true">i</span></button>
              <div class="tipBubble" id="exportGroupHelp" role="tooltip">
                <strong>导出用途</strong>
                <span class="tipText">曲面 JSON 包含双正弦参数；平面 JSON 只保留当前零件尺寸、分区和蜂窝路径/形状样式。两者都可直接导入主切片器，并复用同一套树脂、可选纤维及 Core 工艺参数。</span>
                <strong>实心双正弦实验说明</strong>
                <div class="designSummary" id="solidExperimentHint" role="status" aria-live="polite">仅使用当前 X/Y 矩形尺寸、双向曲面参数和树脂总层数；必须同时启用 X/Y 曲率。无蜂窝、夹持区、目标厚度或设计器参考层高。层序为 N 层树脂 → 纤维 → 一层满曲率覆盖树脂 → 第二条纤维（两次 CUT）。导入主界面后按 Core 工艺层高生成实心往返路径；本页画布仍为蜂窝/曲面参考，实际路径请在主界面查看最终 Core NPZ 预览。</div>
              </div>
            </div>
          </div>
          <div class="exportActions">
            <button type="button" data-tip="导出包含双正弦曲面与蜂窝参数的连续路径设计 JSON，供主切片器导入。" id="exportConformalConfig">导出连续路径 JSON</button>
            <button type="button" class="secondary" data-tip="导出同尺寸平面蜂窝对照件 JSON（不含曲面变形），供主切片器导入。" id="exportPlanarConfig">导出平面蜂窝结构 JSON</button>
            <button type="button" class="secondary" data-tip="将本页全部几何、曲面与层间过渡参数恢复为弯曲基准默认值。" id="reset">恢复示例参数</button>
          </div>
          <div class="solidExperimentExport">
            <div class="field"><label for="resin_layer_count" data-tip="实心双正弦单向验证件的树脂总层数（需同时开启 X/Y 曲率；详细层序见左侧导出说明 i）。">实心层数</label><input id="resin_layer_count" type="number" min="6" step="1" value="10" aria-describedby="solidExperimentHint"></div>
            <button type="button" class="secondary" data-tip="仅使用 X/Y 尺寸、双向曲面参数与实心层数导出双正弦实心实验 JSON（悬停左侧 i 查看层序细则）。" id="exportSolidDoubleSine">导出实心双正弦实验 JSON</button>
          </div>
        </section>
        <section class="panel materialBar" id="materialBar">
          <div class="materialHeading">
            <h2 data-tip="按动态局部层厚与纤维占位扣减实时估算本体理论耗材（不含裙边、预挤出、回抽及切丝损耗）。">材料用量</h2>
            <div class="materialSegmented" role="group" aria-label="材料计算构型">
              <button type="button" id="materialKindPlanar">平面件</button>
              <button type="button" id="materialKindConformal" class="active">曲面件</button>
            </div>
            <label class="materialToggle" data-tip="切换是否包含连续纤维层及对应树脂占位扣减。"><input id="material_fiber_enabled" type="checkbox" checked> 含纤维</label>
          </div>
          <div id="materialEstimate" class="materialValue" role="status" aria-live="polite" aria-atomic="true" data-tip="按动态局部层厚与纤维占位扣减实时理论估算（仅零件本体，不含裙边、预挤出、回抽及切丝损耗）。">用料计算准备中…</div>
          <p class="materialNote">按路径长度实时理论计算（树脂=长度×2 mm 宽×层高×倍率；纤维=长度×倍率），不对齐 NPZ。仅零件本体，不含裙边、预挤出、回抽及切丝损耗。</p>
        </section>
      </form>
      <section class="panel preview">
        <div class="previewChrome">
          <div class="previewHead">
            <h2 id="previewTitle">α=1 完整曲率层（物理 Z）</h2>
            <div class="helpTipWrap">
              <button type="button" class="helpTip" aria-label="查看预览统计与操作说明" aria-describedby="previewGroupHelp"><span aria-hidden="true">i</span></button>
              <div class="tipBubble" id="previewGroupHelp" role="tooltip">
                <strong>预览统计</strong>
                <div class="stats" id="stats"></div>
                <span class="tipText">视觉 Z 放大只影响画布，不改变参数、检验值、导出的 JSON 或实际零件尺寸。XZ 剖面采用统一 X/Z 比例后再按所选倍率放大 Z。</span>
                <span class="tipText">X/Y 单位为 mm，矩形原点为矩形左下角 (0, 0)，Z=0 为零件底面。</span>
                <span class="tipText">左键拖拽旋转；中键拖拽平移；右键上下拖拽缩放；滚轮缩放；双击恢复视角。</span>
              </div>
            </div>
          </div>
          <div class="previewToolbar">
            <div class="field"><label for="previewMode" data-tip="切换完整曲率层三维蜂窝预览与 XZ 对称层叠剖面预览。">模式</label><select id="previewMode"><option value="surface" selected>α=1 完整曲率层（物理 Z）</option><option value="solid_xz">实体层叠 / XZ 剖面</option></select></div>
            <div class="field"><label for="surfaceZScale" data-tip="仅放大画布三维 Z 视觉比例便于观察起伏形态，不影响实际导出尺寸。">3D Z 放大</label><select id="surfaceZScale"><option value="1">真实 ×1</option><option value="3">观察 ×3</option><option value="5" selected>观察 ×5</option><option value="10">观察 ×10</option></select></div>
            <div class="field"><label for="sectionZScale" data-tip="仅放大 XZ 剖面图的 Z 视觉比例便于观察层间过渡，不影响实际导出尺寸。">剖面 Z 放大</label><select id="sectionZScale"><option value="1">真实 ×1</option><option value="3" selected>观察 ×3</option><option value="5">观察 ×5</option></select></div>
          </div>
        </div>
        <canvas id="canvas" aria-label="蜂窝承载曲面预览"></canvas>
        <div class="status" id="status" aria-live="polite">正在生成曲面…</div>
      </section>
    </section>
  </main>
  <script>
    const surfaceIds = ['curvature_x_enabled', 'curvature_y_enabled', 'surface_parameter_mode', 'amplitude_mm', 'wave_count_x', 'wave_count_y', 'wavelength_x_mm', 'wavelength_y_mm', 'phase_x_pi', 'phase_y_pi', 'z_reference_mm', 'inspection_enabled', 'check_x_mm', 'check_y_mm', 'samples'];
    const mappingReferenceLayerHeightMm = 0.5;
    const conformalDesignIds = ['part_length_mm', 'part_width_mm', 'part_height_mm', 'wall_width_mm', 'base_cell_size_mm', 'orientation_angle_deg', 'surface_start_layer', 'transition_step_count', 'transition_step_policy', 'layer_transition', 'samples_x', 'samples_y', 'boundary_mode', 'random_seed'];
    const canvas = document.getElementById('canvas');
    const statusEl = document.getElementById('status');
    const statsEl = document.getElementById('stats');
    const exportConformalConfigButton = document.getElementById('exportConformalConfig');
    const exportPlanarConfigButton = document.getElementById('exportPlanarConfig');
    const exportSolidDoubleSineButton = document.getElementById('exportSolidDoubleSine');
    const previewMode = document.getElementById('previewMode');
    const surfaceZScale = document.getElementById('surfaceZScale');
    const sectionZScale = document.getElementById('sectionZScale');
    const previewTitle = document.getElementById('previewTitle');
    // Version this key with the per-user state file.  The v2 reference
    // defaults intentionally select the bending specimen and its authored
    // honeycomb phase; an older machine-local v1 state must not silently
    // restore the former tensile defaults over them after a Git update.
    const designerStateKey = 'kuka-slicer.conformal-designer-state.v2';
    const latticePreviewLimit = 1600;
    const persistedInputIds = [...new Set([
      ...surfaceIds,
      ...conformalDesignIds,
      'continuous_course_phase',
      'bending_span_preview_mm',
      'resin_layer_count',
      'double_wall_overlap_enabled',
      'double_wall_overlap_mm',
      'outer_frame_overlap_mm',
      'outer_frame_overlap_auto_fit',
      'surfaceZScale',
      'sectionZScale',
      'previewMode',
    ])];
    let payload = null;
    let queued = 0;
    let latticePreviewCache = null;
    let continuousCoursePreviewCache = null;
    let designerStateDirty = false;
    let persistentStateSaveTimer = null;
    const initialView = { yaw: -42 * Math.PI / 180, pitch: 54 * Math.PI / 180, zoom: 1, panX: 0, panY: 0 };
    const view = { ...initialView };
    let drag = null;

    function positiveNumber(id) {
      const value = Number(document.getElementById(id).value);
      return Number.isFinite(value) && value > 0 ? value : null;
    }

    function nonNegativeNumber(id) {
      const value = Number(document.getElementById(id).value);
      return Number.isFinite(value) && value >= 0 ? value : null;
    }

    function honeycombActiveXBounds() {
      const length = positiveNumber('part_length_mm');
      return length === null ? null : [0, length];
    }

    function nonNegativeInteger(id) {
      const value = Number(document.getElementById(id).value);
      return Number.isInteger(value) && value >= 0 ? value : null;
    }

    function currentDesignerState() {
      return Object.fromEntries(persistedInputIds.map((id) => {
        const element = document.getElementById(id);
        return [id, element.type === 'checkbox' ? element.checked : element.value];
      }));
    }

    function applyDesignerState(state) {
      if (!state || typeof state !== 'object') return false;
      // Loading an old saved design must not silently move its honeycomb.
      document.getElementById('continuous_course_phase').value = state.continuous_course_phase ?? 'centered';
      document.getElementById('bending_span_preview_mm').value = state.bending_span_preview_mm ?? '100';
      const needsTensileMigration = !Object.prototype.hasOwnProperty.call(state, 'surface_parameter_mode');
      persistedInputIds.forEach((id) => {
        const element = document.getElementById(id);
        if (element.type === 'checkbox' && typeof state[id] === 'boolean') element.checked = state[id];
        else if (typeof state[id] === 'string') element.value = state[id];
      });
      if (needsTensileMigration) {
        document.getElementById('surface_parameter_mode').value = 'tensile_centered_wave_count';
        document.getElementById('wave_count_x').value = 1.5;
        document.getElementById('wave_count_y').value = 1.5;
        document.getElementById('inspection_enabled').checked = false;
        document.getElementById('align_load_line').checked = false;
      }
      return true;
    }

    function saveDesignerState() {
      scheduleMaterialEstimate();
      const state = currentDesignerState();
      designerStateDirty = true;
      try {
        localStorage.setItem(designerStateKey, JSON.stringify(state));
      } catch (_) {
        // The per-user state file below remains available when browser storage is not.
      }
      clearTimeout(persistentStateSaveTimer);
      persistentStateSaveTimer = setTimeout(() => {
        fetch('/api/designer-state', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(state),
        }).catch(() => {});
      }, 250);
    }

    function restoreDesignerState() {
      try {
        applyDesignerState(JSON.parse(localStorage.getItem(designerStateKey) || 'null'));
      } catch (_) {
        // Ignore malformed or unavailable browser-local state.
      }
    }

    async function restorePersistentDesignerState() {
      try {
        const response = await fetch('/api/designer-state');
        const result = await response.json();
        if (!designerStateDirty && response.ok && result.ok) applyDesignerState(result.state);
      } catch (_) {
        // Browser-local state remains available when the local state file cannot be read.
      }
    }

    function syncSurfaceParameterControls() {
      const tensileMode = document.getElementById('surface_parameter_mode').value === 'tensile_centered_wave_count';
      const xEnabled = document.getElementById('curvature_x_enabled').checked;
      const yEnabled = document.getElementById('curvature_y_enabled').checked;
      document.getElementById('tensileWaveFields').hidden = !tensileMode;
      document.getElementById('manualSurfaceFields').hidden = tensileMode;
      document.getElementById('wave_count_x').disabled = !tensileMode || !xEnabled;
      document.getElementById('wave_count_y').disabled = !tensileMode || !yEnabled;
      ['wavelength_x_mm', 'phase_x_pi'].forEach((id) => { document.getElementById(id).disabled = tensileMode || !xEnabled; });
      ['wavelength_y_mm', 'phase_y_pi'].forEach((id) => { document.getElementById(id).disabled = tensileMode || !yEnabled; });
      document.getElementById('amplitude_mm').disabled = !xEnabled && !yEnabled;
      document.getElementById('curvatureAxesHint').textContent = xEnabled && yEnabled
        ? '当前为 XY 双正弦乘积曲面。两个方向参数分别控制对应正弦因子。'
        : xEnabled
          ? '当前为 X 向单正弦曲面；Y 向波长和相位保留但不参与几何。'
          : yEnabled
            ? '当前为 Y 向单正弦曲面；X 向波长和相位保留但不参与几何。'
            : '当前为平面蜂窝。预览保持平面，“连续路径 JSON”也走现有平面合同，不携带曲面或渐变参数。';
      updateTensileWaveHint();
    }

    function bendingFixturePreview() {
      const length = positiveNumber('part_length_mm');
      const height = positiveNumber('part_height_mm');
      const span = positiveNumber('bending_span_preview_mm');
      if (length === null || height === null || span === null || span >= length) return null;
      return {
        span,
        loadX: length / 2,
        leftSupportX: (length - span) / 2,
        rightSupportX: (length + span) / 2,
        spanToHeight: span / height,
      };
    }

    function updateBendingFixtureSummary() {
      const summary = document.getElementById('bendingFixtureSummary');
      const fixture = bendingFixturePreview();
      if (!fixture) {
        summary.className = 'designSummary error';
        summary.textContent = '跨度必须为正数并小于零件长度；请修正后导出弯曲设计。';
        document.getElementById('bending_span_preview_mm').setAttribute('aria-invalid', 'true');
        return;
      }
      summary.className = 'designSummary';
      document.getElementById('bending_span_preview_mm').setAttribute('aria-invalid', 'false');
      const pitch = 3 * positiveNumber('base_cell_size_mm') + 4 / Math.sqrt(3);
      const matched = Math.abs(fixture.span / pitch - Math.round(fixture.span / pitch)) < 1e-3;
      summary.textContent = `加载 x=${fixture.loadX.toFixed(2)} mm；支承 x=${fixture.leftSupportX.toFixed(2)}、${fixture.rightSupportX.toFixed(2)} mm；跨度/输入高度=${fixture.spanToHeight.toFixed(2)}（实测厚度另核）。${matched ? '跨度为整周期，左右支承相位匹配。' : '跨度不是整周期，左右支承接触分布需复核。'}夹具布置随 JSON 保存，不参与路径计算。`;
    }

    function updateTensileWaveHint() {
      const hint = document.getElementById('tensileWaveHint');
      const length = positiveNumber('part_length_mm');
      const width = positiveNumber('part_width_mm');
      const nx = positiveNumber('wave_count_x');
      const ny = positiveNumber('wave_count_y');
      const xEnabled = document.getElementById('curvature_x_enabled').checked;
      const yEnabled = document.getElementById('curvature_y_enabled').checked;
      const isHalfInteger = (waves) => Math.abs((waves - 0.5) - Math.round(waves - 0.5)) < 1e-9;
      if (length === null || width === null || (xEnabled && (nx === null || !isHalfInteger(nx))) || (yEnabled && (ny === null || !isHalfInteger(ny)))) {
        hint.textContent = '请输入正的试样尺寸，以及 0.5、1.5、2.5… 等半整数 X/Y 波数，以自动换算波长和相位。';
        return;
      }
      if (!xEnabled && !yEnabled) {
        hint.textContent = 'X、Y 曲率均关闭；波数参数已保留，但不会参与平面预览或平面 JSON。';
        return;
      }
      const phasePi = (waves) => ((0.5 - waves) % 2 + 2) % 2;
      const descriptions = [];
      if (xEnabled) descriptions.push(`λx=${(length / nx).toFixed(3)} mm，φx=${phasePi(nx).toFixed(3)}π`);
      if (yEnabled) descriptions.push(`λy=${(width / ny).toFixed(3)} mm，φy=${phasePi(ny).toFixed(3)}π`);
      hint.textContent = `当前启用方向换算：${descriptions.join('；')}。启用方向的中心为正峰、对应两端边界 H=0；关闭方向不参与几何。`;
    }

    function maximumTransitionStepCount() {
      const firstCurvedLayer = nonNegativeInteger('surface_start_layer');
      const partHeight = positiveNumber('part_height_mm');
      if (firstCurvedLayer === null || firstCurvedLayer < 2 || partHeight === null) return null;
      const layerCount = Math.max(1, Math.ceil(partHeight / mappingReferenceLayerHeightMm - 0.5 - 1e-12));
      const legacyStartLayer = firstCurvedLayer - 2;
      const maximum = Math.floor((layerCount - 2 * legacyStartLayer - 1) / 2);
      return maximum >= 1 ? maximum : null;
    }

    function syncTransitionStepInput({ restoreAutomatic = false } = {}) {
      const policy = document.getElementById('transition_step_policy');
      const input = document.getElementById('transition_step_count');
      if (restoreAutomatic) policy.value = 'auto_to_midplane';
      const maximum = maximumTransitionStepCount();
      if (policy.value === 'auto_to_midplane' && maximum !== null) input.value = maximum;
      document.getElementById('transitionStepHint').textContent = policy.value === 'manual'
        ? `当前为手动值；零件高度或起始层改变时不会覆盖。最终切片将按真实层栈重新核验${maximum === null ? '' : `（设计器参考上限 ${maximum}）`}。`
        : `当前为自动值${maximum === null ? '' : ` ${maximum}`}；按设计器 0.5 mm 参考层高填入，最终切片会根据真实层栈重新计算。`;
    }

    function clampInspectionPointToPartBounds() {
      if (!document.getElementById('inspection_enabled').checked) return;
      const length = positiveNumber('part_length_mm');
      const width = positiveNumber('part_width_mm');
      if (length === null || width === null) return;
      const xInput = document.getElementById('check_x_mm');
      const yInput = document.getElementById('check_y_mm');
      const x = Number(xInput.value);
      const y = Number(yInput.value);
      xInput.value = Number.isFinite(x) ? Math.min(length, Math.max(0, x)) : length / 2;
      yInput.value = Number.isFinite(y) ? Math.min(width, Math.max(0, y)) : width / 2;
    }

    function syncInspectionPointControls() {
      const enabled = document.getElementById('inspection_enabled').checked;
      const fields = document.getElementById('inspectionPointFields');
      fields.hidden = !enabled;
      ['check_x_mm', 'check_y_mm'].forEach((id) => { document.getElementById(id).disabled = !enabled; });
      if (enabled) clampInspectionPointToPartBounds();
    }

    function updateConformalDesignSummary() {
      const cellSize = positiveNumber('base_cell_size_mm');
      const activeXBounds = honeycombActiveXBounds();
      const latticeSummary = document.getElementById('latticeDesignSummary');
      if (activeXBounds === null) {
        latticeSummary.className = 'designSummary error';
        latticeSummary.textContent = '零件长度必须为正数。';
      } else if (cellSize === null) {
        latticeSummary.className = 'designSummary error';
        latticeSummary.textContent = '目标六边形边长必须为正数。';
      } else {
        latticeSummary.className = 'designSummary';
        const workingLength = activeXBounds[1] - activeXBounds[0];
        const width = positiveNumber('part_width_mm');
        const estimatedCourses = width === null ? '?' : Math.max(1, Math.floor(width / (Math.sqrt(3) * cellSize)));
        latticeSummary.textContent = `全长蜂窝工作段：X=${activeXBounds[0].toFixed(2)}–${activeXBounds[1].toFixed(2)} mm（长 ${workingLength.toFixed(2)} mm）；目标边长 ${cellSize.toFixed(2)} mm；预计约 ${estimatedCourses} 条 X 向长路径。路径数由完整单元能否落入矩形决定，不以蜂窝边数计。`;
      }

      const firstCurvedLayer = nonNegativeInteger('surface_start_layer');
      const transitionSteps = nonNegativeInteger('transition_step_count');
      const samplesX = nonNegativeInteger('samples_x');
      const samplesY = nonNegativeInteger('samples_y');
      const partHeight = positiveNumber('part_height_mm');
      const progressionSummary = document.getElementById('layerProgressionSummary');
      const fiberAwareHeightHint = document.getElementById('fiberAwareHeightHint');
      if (partHeight !== null) {
        fiberAwareHeightHint.textContent = `输入值是最终期望厚度。无纤维取最近完整树脂层数；有纤维按“树脂层数×层高＋纤维界面数×层高”选最近层栈，等距取较薄值。参考树脂 ${mappingReferenceLayerHeightMm.toFixed(3)} mm、纤维 0.100 mm；主切片器按实际工艺重新计算并报告误差。此处层叠预览为无纤维参考。`;
      }
      if (firstCurvedLayer === null || firstCurvedLayer < 2) {
        progressionSummary.className = 'designSummary error';
        progressionSummary.textContent = '首个非零曲率层必须是大于等于 2 的物理层号。';
      } else if (partHeight === null) {
        progressionSummary.className = 'designSummary error';
        progressionSummary.textContent = '最终物理高度必须是正数。';
      } else if (transitionSteps === null || transitionSteps < 1) {
        progressionSummary.className = 'designSummary error';
        progressionSummary.textContent = '达到完整曲率的层间步数必须是不小于 1 的整数。';
      } else if (samplesX === null || samplesX < 2 || samplesY === null || samplesY < 2) {
        progressionSummary.className = 'designSummary error';
        progressionSummary.textContent = '曲面采样 X 和 Y 都必须是不小于 2 的整数。';
      } else {
        const layerCount = Math.max(1, Math.ceil(partHeight / mappingReferenceLayerHeightMm - 0.5 - 1e-12));
        const maximumTransitionSteps = maximumTransitionStepCount();
        if (maximumTransitionSteps === null) {
          progressionSummary.className = 'designSummary error';
          progressionSummary.textContent = `当前高度与参考层高共得到 ${layerCount} 个物理层；起始层没有留下至少一个对称过渡步。`;
        } else if (transitionSteps > maximumTransitionSteps) {
          progressionSummary.className = 'designSummary error';
          progressionSummary.textContent = `当前参考层栈最多允许 ${maximumTransitionSteps} 个过渡步；手动值 ${transitionSteps} 不可行。请减小步数或恢复自动。`;
        } else {
          const legacyStartLayer = firstCurvedLayer - 2;
          const returnLayerPhysical = layerCount - legacyStartLayer;
          const firstPeakLayer = firstCurvedLayer - 1 + transitionSteps;
          const lastPeakLayer = returnLayerPhysical - transitionSteps;
          const peakLayers = firstPeakLayer === lastPeakLayer ? `第 ${firstPeakLayer} 层` : `第 ${firstPeakLayer}–${lastPeakLayer} 层`;
          const transitionEl = document.getElementById('layer_transition');
          const transitionKind = transitionEl ? transitionEl.value : 'linear';
          const ampVal = Math.abs(Number(document.getElementById('amplitude_mm').value) || 0);
          let maxDeltaAlpha = transitionSteps > 0 ? 1 / transitionSteps : 0;
          if (transitionKind === 'smoothstep' && transitionSteps > 0) {
            let best = 0;
            let prev = 0;
            for (let s = 1; s <= transitionSteps; s++) {
              const t = s / transitionSteps;
              const cur = t * t * (3 - 2 * t);
              best = Math.max(best, Math.abs(cur - prev));
              prev = cur;
            }
            maxDeltaAlpha = best;
          }
          const minDz = mappingReferenceLayerHeightMm - maxDeltaAlpha * ampVal;
          const maxDz = mappingReferenceLayerHeightMm + maxDeltaAlpha * ampVal;
          const dzText = `；理论局部层高：${minDz.toFixed(3)}–${maxDz.toFixed(3)} mm`;
          const warnMin = minDz <= 0.12;
          progressionSummary.className = warnMin ? 'designSummary error' : 'designSummary';
          progressionSummary.textContent = `映射参考层数：${layerCount}；首个非零曲率层：第 ${firstCurvedLayer} 层；过渡步数：${transitionSteps}（${document.getElementById('transition_step_policy').value === 'manual' ? '手动' : '自动'}，${transitionKind === 'linear' ? '线性等步长' : 'Smoothstep'}）；对称回落至平面：第 ${returnLayerPhysical} 层；完整曲率保持：${peakLayers}${dzText}；共形采样：${samplesX} × ${samplesY}。实际切片会按 Core 真实层栈重新核验。`;
        }
      }
    }

    function parameters() {
      const query = new URLSearchParams();
      surfaceIds.forEach((id) => {
        const element = document.getElementById(id);
        query.set(id, element.type === 'checkbox' ? String(element.checked) : element.value);
      });
      query.set('width_mm', document.getElementById('part_length_mm').value);
      query.set('height_mm', document.getElementById('part_width_mm').value);
      query.set('part_height_mm', document.getElementById('part_height_mm').value);
      query.set('surface_start_layer', document.getElementById('surface_start_layer').value);
      query.set('surface_start_layer_semantics', 'first_nonzero_curvature_physical');
      query.set('layer_transition', document.getElementById('layer_transition').value);
      return query;
    }

    function conformalParameters() {
      const query = parameters();
      conformalDesignIds.forEach((id) => {
        const element = document.getElementById(id);
        query.set(id, element.type === 'checkbox' ? String(element.checked) : element.value);
      });
      query.set('continuous_course_phase', document.getElementById('continuous_course_phase').value);
      query.set('bending_span_mm', document.getElementById('bending_span_preview_mm').value);
      const overlapToggle = document.getElementById('double_wall_overlap_enabled');
      if (overlapToggle && overlapToggle.checked) {
        query.set('double_wall_overlap_enabled', 'true');
        query.set('double_wall_overlap_mm', document.getElementById('double_wall_overlap_mm').value);
        query.set('outer_frame_overlap_mm', document.getElementById('outer_frame_overlap_mm').value);
        query.set('outer_frame_overlap_auto_fit', String(Boolean(document.getElementById('outer_frame_overlap_auto_fit').checked)));
      }
      return query;
    }

    function solidDoubleSineParameters() {
      const query = new URLSearchParams();
      ['part_length_mm', 'part_width_mm', 'curvature_x_enabled', 'curvature_y_enabled',
        'surface_parameter_mode', 'amplitude_mm', 'z_reference_mm', 'wave_count_x',
        'wave_count_y', 'wavelength_x_mm', 'wavelength_y_mm', 'phase_x_pi',
        'phase_y_pi', 'samples_x', 'samples_y', 'resin_layer_count'].forEach((id) => {
        const element = document.getElementById(id);
        query.set(id, element.type === 'checkbox' ? String(element.checked) : element.value);
      });
      return query;
    }

    function syncLoadLineAlignmentControls() {
      const enabled = document.getElementById('align_load_line').checked;
      const orientation = document.getElementById('orientation_angle_deg');
      const hint = document.getElementById('loadLineAlignmentHint');
      if (enabled) {
        document.getElementById('honeycomb_align_x').checked = false;
        document.getElementById('honeycomb_align_y').checked = false;
      }
      syncHoneycombAlignmentControls();
      const honeycombAligned = document.getElementById('honeycomb_align_x').checked || document.getElementById('honeycomb_align_y').checked;
      if (enabled || honeycombAligned) orientation.value = 0;
      orientation.disabled = enabled || honeycombAligned;
      hint.textContent = enabled
        ? '已开启：自动在零件长度中面定位一条沿 Y 的蜂窝壁；该选项只服务于第三章三点弯曲，不改变双正弦曲面参数。'
        : '默认关闭：使用全局格栅方向角；拉伸试验不需要加载线蜂窝壁对齐。';
    }

    function syncHoneycombAlignmentControls() {
      const alignX = document.getElementById('honeycomb_align_x').checked;
      const alignY = document.getElementById('honeycomb_align_y').checked;
      document.getElementById('honeycomb_align_x_mm').disabled = !alignX;
      document.getElementById('honeycomb_align_y_mm').disabled = !alignY;
      const hint = document.getElementById('honeycombAlignmentHint');
      hint.textContent = alignX || alignY
        ? '已开启中心特征对齐：X 放置沿 Y 蜂窝壁，Y 放置纤维所用斜边锯齿链的几何中线；链会在目标 Y 上下交替，并非水平墙。格栅方向固定为 0°；这不代表裁切后的整张网格严格镜像对称。'
        : '已关闭中心特征对齐：使用手动/自动避边相位。可保留任意格栅方向，但连续纤维路径不再保证围绕零件中线布置。';
    }

    function colour(fraction, lighting = 1) {
      const value = Math.max(0, Math.min(1, fraction));
      const luminance = Math.max(28, Math.min(91, (88 - value * 38) * lighting));
      return `hsl(204, 68%, ${luminance}%)`;
    }

    function surfaceLighting(x, y) {
      const surface = payload.surface;
      const xPhase = (2 * Math.PI * x) / surface.wavelength_x_mm + surface.phase_x_rad;
      const yPhase = (2 * Math.PI * y) / surface.wavelength_y_mm + surface.phase_y_rad;
      const xFactor = surface.curvature_x_enabled ? Math.sin(xPhase) : 1;
      const yFactor = surface.curvature_y_enabled ? Math.sin(yPhase) : 1;
      const dx = surface.curvature_x_enabled
        ? surface.amplitude_mm * (2 * Math.PI / surface.wavelength_x_mm) * Math.cos(xPhase) * yFactor
        : 0;
      const dy = surface.curvature_y_enabled
        ? surface.amplitude_mm * (2 * Math.PI / surface.wavelength_y_mm) * xFactor * Math.cos(yPhase)
        : 0;
      const normalLength = Math.hypot(dx, dy, 1);
      const normal = [-dx / normalLength, -dy / normalLength, 1 / normalLength];
      const light = [-0.38, -0.46, 0.8];
      const diffuse = Math.max(0, normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2]);
      return 0.62 + 0.48 * diffuse;
    }

    function rotateVector(x, y, angle) {
      return [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle)];
    }

    function clipSegmentToBounds(start, end, bounds) {
      const [xMin, yMin, xMax, yMax] = bounds;
      const dx = end[0] - start[0];
      const dy = end[1] - start[1];
      const limits = [
        [-dx, start[0] - xMin], [dx, xMax - start[0]],
        [-dy, start[1] - yMin], [dy, yMax - start[1]],
      ];
      let lower = 0;
      let upper = 1;
      for (const [p, q] of limits) {
        if (Math.abs(p) < 1e-12) {
          if (q < 0) return null;
          continue;
        }
        const ratio = q / p;
        if (p < 0) lower = Math.max(lower, ratio);
        else upper = Math.min(upper, ratio);
        if (lower > upper) return null;
      }
      return [
        [start[0] + lower * dx, start[1] + lower * dy],
        [start[0] + upper * dx, start[1] + upper * dy],
      ];
    }

    function latticePreviewParameters() {
      const edgeLength = positiveNumber('base_cell_size_mm');
      const wallWidth = positiveNumber('wall_width_mm');
      if (edgeLength === null || wallWidth === null || !payload) return null;
      const partBounds = payload.coordinate_system.xy_bounds_mm;
      const activeXBounds = honeycombActiveXBounds();
      if (activeXBounds === null) return null;
      const bounds = [activeXBounds[0], partBounds[1], activeXBounds[1], partBounds[3]];
      const loadAligned = document.getElementById('align_load_line').checked;
      const alignX = document.getElementById('honeycomb_align_x').checked;
      const alignY = document.getElementById('honeycomb_align_y').checked;
      const aligned = loadAligned || alignX || alignY;
      const angle = aligned ? 0 : Number(document.getElementById('orientation_angle_deg').value) * Math.PI / 180;
      if (!Number.isFinite(angle)) return null;
      if (loadAligned || alignX || alignY) {
        const loadCenter = [(partBounds[0] + partBounds[2]) * 0.5, (partBounds[1] + partBounds[3]) * 0.5];
        // In the preview's pointy-top hex lattice, a right vertical wall is
        // sqrt(3)/2 * a from its cell centre.  Put its midpoint at the part
        // centre so the visible guide and exported semantic request agree.
        const targetX = loadAligned ? loadCenter[0] : Number(document.getElementById('honeycomb_align_x_mm').value);
        const targetY = loadAligned ? loadCenter[1] : Number(document.getElementById('honeycomb_align_y_mm').value);
        const phaseSeed = [0.37, 0.23];
        const fallbackOrigin = [
          bounds[0] + Math.sqrt(3.0) * edgeLength * (phaseSeed[0] + 0.5 * phaseSeed[1]),
          bounds[1] + 1.5 * edgeLength * phaseSeed[1],
        ];
        const origin = [
          (loadAligned || alignX) ? targetX - Math.sqrt(3.0) * edgeLength * 0.5 : fallbackOrigin[0],
          // A left-to-right honeycomb course is an inclined-edge zigzag. Its
          // two vertex rows sit at centre-line ±a/4, so the underlying cell
          // centre must be 3a/4 below the requested course centre-line.
          (loadAligned || alignY) ? targetY - 0.75 * edgeLength : fallbackOrigin[1],
        ];
        const boundaryMode = document.getElementById('boundary_mode').value;
        return { edgeLength, wallWidth, angle, origin, bounds, partBounds, boundaryMode, aligned };
      }
      // The production pipeline chooses the final offset in the solved phase
      // domain.  This inexpensive canvas equivalent keeps the initial lattice
      // away from the rectangular axes as the requested cell size changes.
      const phaseSeed = [0.37, 0.23];
      const localOrigin = [
        Math.sqrt(3.0) * edgeLength * (phaseSeed[0] + 0.5 * phaseSeed[1]),
        1.5 * edgeLength * phaseSeed[1],
      ];
      const rotatedOrigin = rotateVector(localOrigin[0], localOrigin[1], angle);
      const origin = [bounds[0] + rotatedOrigin[0], bounds[1] + rotatedOrigin[1]];
      const boundaryMode = document.getElementById('boundary_mode').value;
      return { edgeLength, wallWidth, angle, origin, bounds, partBounds, boundaryMode, aligned };
    }

    function latticePreviewSegments() {
      const settings = latticePreviewParameters();
      if (!settings) return { segments: [], sampled: false, edgeLength: 0, wallWidth: 0 };
      const { edgeLength, wallWidth, angle, origin, bounds, partBounds, boundaryMode } = settings;
      const key = JSON.stringify({ edgeLength, wallWidth, angle, origin, bounds, partBounds, boundaryMode });
      if (latticePreviewCache?.key === key) return latticePreviewCache.value;
      const area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);
      const exactCellEstimate = area / (1.5 * Math.sqrt(3.0) * edgeLength * edgeLength);
      const previewEdgeLength = exactCellEstimate > latticePreviewLimit
        ? edgeLength * Math.sqrt(exactCellEstimate / latticePreviewLimit)
        : edgeLength;
      const sampled = previewEdgeLength > edgeLength * (1 + 1e-9);
      const inverseAngle = -angle;
      const localCorners = [
        [bounds[0], bounds[1]], [bounds[0], bounds[3]], [bounds[2], bounds[1]], [bounds[2], bounds[3]],
      ].map(([x, y]) => rotateVector(x - origin[0], y - origin[1], inverseAngle));
      const localX = localCorners.map((point) => point[0]);
      const localY = localCorners.map((point) => point[1]);
      const radius = previewEdgeLength;
      const centerStepX = Math.sqrt(3.0) * radius;
      const centerStepY = 1.5 * radius;
      const jMin = Math.floor(Math.min(...localY) / centerStepY) - 3;
      const jMax = Math.ceil(Math.max(...localY) / centerStepY) + 3;
      const segments = [];
      const seen = new Set();
      for (let j = jMin; j <= jMax; j += 1) {
        const iMin = Math.floor(Math.min(...localX) / centerStepX - 0.5 * j) - 3;
        const iMax = Math.ceil(Math.max(...localX) / centerStepX - 0.5 * j) + 3;
        for (let i = iMin; i <= iMax; i += 1) {
          const localCenter = [centerStepX * (i + 0.5 * j), centerStepY * j];
          const rotatedCenter = rotateVector(localCenter[0], localCenter[1], angle);
          const center = [origin[0] + rotatedCenter[0], origin[1] + rotatedCenter[1]];
          const vertices = Array.from({ length: 6 }, (_, index) => {
            const vertex = rotateVector(radius * Math.cos(Math.PI / 6 + index * Math.PI / 3), radius * Math.sin(Math.PI / 6 + index * Math.PI / 3), angle);
            return [center[0] + vertex[0], center[1] + vertex[1]];
          });
          if (boundaryMode === 'inset' && !vertices.every(([x, y]) => x >= bounds[0] && x <= bounds[2] && y >= bounds[1] && y <= bounds[3])) continue;
          vertices.forEach((start, index) => {
            const clipped = clipSegmentToBounds(start, vertices[(index + 1) % vertices.length], bounds);
            if (!clipped) return;
            const keyPart = (point) => `${point[0].toFixed(4)},${point[1].toFixed(4)}`;
            const first = keyPart(clipped[0]);
            const second = keyPart(clipped[1]);
            const edgeKey = first < second ? `${first}|${second}` : `${second}|${first}`;
            if (seen.has(edgeKey)) return;
            seen.add(edgeKey);
            segments.push(clipped);
          });
        }
      }
      const totalWallLengthMm = segments.reduce(
        (total, [start, end]) => total + Math.hypot(end[0] - start[0], end[1] - start[1]), 0
      );
      const value = { segments, sampled, edgeLength, previewEdgeLength, wallWidth, totalWallLengthMm, activeXBounds: [bounds[0], bounds[2]] };
      latticePreviewCache = { key, value };
      return value;
    }

    function continuousCoursePreview() {
      const nominalTowWidthMm = 2.0;
      const baseEdgeLength = positiveNumber('base_cell_size_mm');
      const activeXBounds = honeycombActiveXBounds();
      if (!payload || baseEdgeLength === null || activeXBounds === null) {
        return { courses: [], pores: [], edgeLength: 0, fiberTowWidthMm: nominalTowWidthMm, totalLengthMm: 0, activeXBounds: [0, 0] };
      }
      const partBounds = payload.coordinate_system.xy_bounds_mm;
      const bounds = [activeXBounds[0], partBounds[1], activeXBounds[1], partBounds[3]];
      // Both the global rectangular perimeter and the two grip separators are
      // planned on their nominal resin-bead centre lines.  A pore may reach
      // only the material's *inner* edge, hence the half-bead inset here.
      const resinContourWidthMm = positiveNumber('wall_width_mm') ?? 2.0;
      const overlapToggleEl = document.getElementById('double_wall_overlap_enabled');
      const overlapEnabled = Boolean(overlapToggleEl && overlapToggleEl.checked);
      const overlapMmRaw = overlapEnabled ? Number(document.getElementById('double_wall_overlap_mm')?.value) : 0.0;
      const doubleWallOverlapMm = overlapEnabled && Number.isFinite(overlapMmRaw) && overlapMmRaw >= 0 && overlapMmRaw < 1.5
        ? overlapMmRaw : 0.0;
      const fiberTowWidthMm = overlapEnabled ? (nominalTowWidthMm - doubleWallOverlapMm) : nominalTowWidthMm;
      const autoFitEl = document.getElementById('outer_frame_overlap_auto_fit');
      const outerAutoFit = overlapEnabled && (autoFitEl ? Boolean(autoFitEl.checked) : true);
      const outerOvRaw = overlapEnabled ? Number(document.getElementById('outer_frame_overlap_mm')?.value) : 0.0;
      const outerFrameOverlapMm = outerAutoFit && Number.isFinite(outerOvRaw) && outerOvRaw >= 0 && outerOvRaw <= 1.8
        ? outerOvRaw : 1.0;
      let edgeLength = baseEdgeLength;
      if (outerAutoFit) {
        const partWidthMm = bounds[3] - bounds[1];
        const yTarget = (resinContourWidthMm * 0.5 + nominalTowWidthMm * 0.5) - outerFrameOverlapMm;
        if (yTarget >= 0 && 2.0 * yTarget < partWidthMm) {
          const estRowPitch = Math.sqrt(3.0) * baseEdgeLength + 2.0 * fiberTowWidthMm;
          const targetSpan = partWidthMm - 2.0 * yTarget + fiberTowWidthMm;
          let nRows = Math.max(1, Math.round(targetSpan / estRowPitch));
          while (nRows >= 1) {
            const candidateEdge = ((targetSpan / nRows) - 2.0 * fiberTowWidthMm) / Math.sqrt(3.0);
            if (candidateEdge > 0.5) {
              edgeLength = candidateEdge;
              break;
            }
            nRows -= 1;
          }
        }
      }
      const contourInnerInsetMm = resinContourWidthMm * 0.5;
      const poreClipBounds = [
        bounds[0] + contourInnerInsetMm,
        bounds[1] + contourInnerInsetMm,
        bounds[2] - contourInnerInsetMm,
        bounds[3] - contourInnerInsetMm,
      ];
      const phaseMode = document.getElementById('continuous_course_phase').value;
      const key = JSON.stringify({
        edgeLength,
        bounds,
        resinContourWidthMm,
        phaseMode,
        overlapEnabled,
        doubleWallOverlapMm,
        outerAutoFit,
        outerFrameOverlapMm,
      });
      if (continuousCoursePreviewCache?.key === key) return continuousCoursePreviewCache.value;
      if (poreClipBounds[0] >= poreClipBounds[2] || poreClipBounds[1] >= poreClipBounds[3]) {
        return { courses: [], pores: [], poreClipBounds, resinContourWidthMm, edgeLength, fiberTowWidthMm, totalLengthMm: 0, activeXBounds };
      }

      // The yellow geometry is primary: it is a regular, two-phase pore
      // lattice.  Main rows have a 4 mm horizontal opening; the void between
      // adjacent main cells is occupied by a same-size interleaved pore.  Its
      // facing inclined sides are exactly 2 mm apart, so they carry one tow.
      const singleWallMm = fiberTowWidthMm;
      const doubleWallMm = fiberTowWidthMm * 2.0;
      const phaseShiftX = phaseMode === 'bending_zigzag_midline'
        ? -(3 * edgeLength + 2 * fiberTowWidthMm / Math.sqrt(3)) / 4 : 0;
      const xMid = (bounds[0] + bounds[2]) * 0.5 + phaseShiftX;
      const yMid = (bounds[1] + bounds[3]) * 0.5;
      // The oversized parent is phase-registered before clipping. The legacy
      // phase is unchanged; bending can explicitly shift it by -Px/4.
      const parentHalfSpanMm = 150.0;
      const parentBounds = [
        xMid - parentHalfSpanMm,
        yMid - parentHalfSpanMm,
        xMid + parentHalfSpanMm,
        yMid + parentHalfSpanMm,
      ];
      const parentXMid = xMid;
      const parentYMid = yMid;
      const hexHalfHeight = Math.sqrt(3.0) * edgeLength * 0.5;
      const rowPitch = hexHalfHeight * 2.0 + doubleWallMm;
      const referenceHexagon = (centerX, centerY) => [
        [centerX - edgeLength, centerY],
        [centerX - edgeLength * 0.5, centerY + hexHalfHeight],
        [centerX + edgeLength * 0.5, centerY + hexHalfHeight],
        [centerX + edgeLength, centerY],
        [centerX + edgeLength * 0.5, centerY - hexHalfHeight],
        [centerX - edgeLength * 0.5, centerY - hexHalfHeight],
      ];
      const signedArea = (start, end, point) => (
        (end[0] - start[0]) * (point[1] - start[1])
        - (end[1] - start[1]) * (point[0] - start[0])
      );
      // Build the parent as horizontal main rows.  Consecutive main rows
      // leave an exact 2w opening.  The half-row is filled with interleaved
      // pores, producing the single-width inclined channels requested by the
      // fibre topology.
      const sidePortInsetX = fiberTowWidthMm / (2.0 * Math.sqrt(3.0));
      // The interleaved centre lies halfway through a 2w horizontal opening.
      // The face-normal projection of the 2 mm diagonal channel is w, hence
      // its X phase is 1.5s + w/sqrt(3), not 1.5s + sqrt(3)w (the latter
      // would make the apparent diagonal opening 4 mm wide).
      const diagonalColumnOffset = edgeLength * 1.5 + fiberTowWidthMm / Math.sqrt(3.0);
      const diagonalRowOffset = hexHalfHeight + fiberTowWidthMm;
      // A main row and its interleaved row are separated by a single 2 mm
      // diagonal channel.  Doubling the X offset leaves a same-size hexagon
      // in every alternating void, including the one marked in the review.
      const columnPitch = diagonalColumnOffset * 2.0;
      const pores = [];
      const poreRecords = [];
      const columnMinimum = Math.ceil((parentBounds[0] - edgeLength - parentXMid) / columnPitch);
      const columnMaximum = Math.floor((parentBounds[2] + edgeLength - parentXMid) / columnPitch);
      const parentRowOriginY = parentYMid - rowPitch * 0.5;
      const parentRowMinimum = Math.ceil((parentBounds[1] - hexHalfHeight - parentRowOriginY) / rowPitch);
      const parentRowMaximum = Math.floor((parentBounds[3] + hexHalfHeight - parentRowOriginY) / rowPitch);
      for (let row = parentRowMinimum; row <= parentRowMaximum; row += 1) {
        const centerY = parentRowOriginY + row * rowPitch;
        for (let column = columnMinimum - 1; column <= columnMaximum + 1; column += 1) {
          // Every row uses the same X phase.  Thus the upper/lower yellow
          // horizontal sides of a pore column have identical endpoints: the
          // corresponding cells remain the same size instead of forming the
          // stagger-induced oversized voids visible in the previous preview.
          const centerX = parentXMid + column * columnPitch;
          const vertices = referenceHexagon(centerX, centerY);
          const record = { id: `${row}:${column}`, row, column, center: [centerX, centerY], vertices };
          poreRecords.push(record);
          pores.push(vertices);
        }
        // Fill every alternating void in the parent lattice.  Do not make a
        // boundary exception here: both yellow pores and fibre centre-lines
        // are generated on this full parent and clipped only afterwards.
        const interleavedCenterY = centerY + diagonalRowOffset;
        for (let column = columnMinimum - 1; column <= columnMaximum + 1; column += 1) {
          const centerX = parentXMid + column * columnPitch + diagonalColumnOffset;
          const vertices = referenceHexagon(centerX, interleavedCenterY);
          const record = {
            id: `${row + 0.5}:${column}`,
            row: row + 0.5,
            column,
            center: [centerX, interleavedCenterY],
            vertices,
          };
          poreRecords.push(record);
          pores.push(vertices);
        }
      }

      // Superseded experimental analytic-offset implementation follows in a
      // disabled block; it is retained only so this rollback stays local.
      // The red paths are derived directly from the yellow pores.  Offset a
      // pore edge by one half tow width: two pores separated by 4 mm leave two
      // distinct 2 mm centreline rails, whereas pores separated by 2 mm
      // produce the same (single) offset rail.  This is the uniform
      // mixed-wall construction; it deliberately contains no raster search.
      /* Prior free-space corridor search retained only for comparison during
         this replacement; it is intentionally not called.
      const courses = [];
      const fiberRadiusMm = fiberTowWidthMm * 0.5;
      const courseBounds = [
        activeXBounds[0],
        partBounds[1] + fiberRadiusMm,
        activeXBounds[1],
        partBounds[3] - fiberRadiusMm,
      ];
      const clipCourseSegment = (start, end, clipBounds) => {
        const dx = end[0] - start[0];
        const dy = end[1] - start[1];
        let lower = 0.0;
        let upper = 1.0;
        const tests = [
          [-dx, start[0] - clipBounds[0]], [dx, clipBounds[2] - start[0]],
          [-dy, start[1] - clipBounds[1]], [dy, clipBounds[3] - start[1]],
        ];
        for (const [p, q] of tests) {
          if (Math.abs(p) < 1e-12) {
            if (q < 0) return null;
            continue;
          }
          const ratio = q / p;
          if (p < 0) lower = Math.max(lower, ratio);
          else upper = Math.min(upper, ratio);
          if (lower > upper) return null;
        }
        return [
          [start[0] + lower * dx, start[1] + lower * dy],
          [start[0] + upper * dx, start[1] + upper * dy],
        ];
      };
      const cross = (first, second) => first[0] * second[1] - first[1] * second[0];
      const lineIntersection = (firstStart, firstEnd, secondStart, secondEnd) => {
        const firstVector = [firstEnd[0] - firstStart[0], firstEnd[1] - firstStart[1]];
        const secondVector = [secondEnd[0] - secondStart[0], secondEnd[1] - secondStart[1]];
        const denominator = cross(firstVector, secondVector);
        if (Math.abs(denominator) < 1e-9) return null;
        const delta = [secondStart[0] - firstStart[0], secondStart[1] - firstStart[1]];
        const t = cross(delta, secondVector) / denominator;
        return [firstStart[0] + firstVector[0] * t, firstStart[1] + firstVector[1] * t];
      };
      const outwardOffsetPolygon = (polygon, offsetMm) => {
        const shiftedEdges = polygon.map((start, index) => {
          const end = polygon[(index + 1) % polygon.length];
          const dx = end[0] - start[0];
          const dy = end[1] - start[1];
          const length = Math.hypot(dx, dy);
          // referenceHexagon is clockwise, hence its left normal is outward.
          const normal = [-dy / length, dx / length];
          return [
            [start[0] + normal[0] * offsetMm, start[1] + normal[1] * offsetMm],
            [end[0] + normal[0] * offsetMm, end[1] + normal[1] * offsetMm],
          ];
        });
        return shiftedEdges.map((edge, index) => (
          lineIntersection(shiftedEdges[(index + shiftedEdges.length - 1) % shiftedEdges.length][0], shiftedEdges[(index + shiftedEdges.length - 1) % shiftedEdges.length][1], edge[0], edge[1]) || edge[0]
        ));
      };
      const pointKey = (point) => `${point[0].toFixed(6)},${point[1].toFixed(6)}`;
      const edgeKey = (start, end) => {
        const first = pointKey(start);
        const second = pointKey(end);
        return first < second ? `${first}|${second}` : `${second}|${first}`;
      };
      const nodes = new Map();
      const edges = [];
      const uniqueEdges = new Set();
      const addNode = (point) => {
        const key = pointKey(point);
        if (!nodes.has(key)) nodes.set(key, { point, edgeIds: [] });
        return key;
      };
      pores.forEach((pore) => {
        const offsetPore = outwardOffsetPolygon(pore, fiberRadiusMm);
        offsetPore.forEach((start, index) => {
          const clipped = clipCourseSegment(start, offsetPore[(index + 1) % offsetPore.length], courseBounds);
          if (!clipped || Math.hypot(clipped[1][0] - clipped[0][0], clipped[1][1] - clipped[0][1]) < 1e-7) return;
          const key = edgeKey(clipped[0], clipped[1]);
          if (uniqueEdges.has(key)) return;
          uniqueEdges.add(key);
          const startKey = addNode(clipped[0]);
          const endKey = addNode(clipped[1]);
          const id = edges.length;
          edges.push({ startKey, endKey });
          nodes.get(startKey).edgeIds.push(id);
          nodes.get(endKey).edgeIds.push(id);
        });
      });
      const otherKey = (edge, nodeKey) => edge.startKey === nodeKey ? edge.endKey : edge.startKey;
      const simplifyExactCourse = (points) => points.filter((point, index) => {
        if (index === 0 || index === points.length - 1) return true;
        const previous = points[index - 1];
        const next = points[index + 1];
        return Math.abs(signedArea(previous, point, next)) > 1e-7;
      });
      const unusedEdges = new Set(edges.map((_, index) => index));
      const traceForwardCourse = (startKey, firstEdge) => {
        const points = [nodes.get(startKey).point];
        let currentKey = startKey;
        let edgeId = firstEdge;
        const usedByCourse = [];
        while (edgeId !== undefined && !usedByCourse.includes(edgeId)) {
          usedByCourse.push(edgeId);
          const nextKey = otherKey(edges[edgeId], currentKey);
          points.push(nodes.get(nextKey).point);
          currentKey = nextKey;
          if (reachesRight(nodes.get(currentKey).point)) break;
          const current = nodes.get(currentKey).point;
          const candidates = nodes.get(currentKey).edgeIds
            .filter((candidate) => candidate !== edgeId && unusedEdges.has(candidate) && !usedByCourse.includes(candidate))
            .map((candidate) => {
              const next = nodes.get(otherKey(edges[candidate], currentKey)).point;
              const dx = next[0] - current[0];
              const dy = next[1] - current[1];
              return { candidate, dx, directionX: dx / Math.hypot(dx, dy) };
            })
            .filter(({ dx }) => dx > 1e-7)
            .sort((first, second) => second.directionX - first.directionX || second.dx - first.dx);
          edgeId = candidates[0]?.candidate;
        }
        return { points: simplifyExactCourse(points), edgeIds: usedByCourse };
      };
      const reachesLeft = (point) => Math.abs(point[0] - activeXBounds[0]) < 1e-6;
      const reachesRight = (point) => Math.abs(point[0] - activeXBounds[1]) < 1e-6;
      const addThroughGripCourse = (corePoints) => {
        if (corePoints.length < 2) return;
        let points = corePoints;
        if (reachesRight(points[0]) && reachesLeft(points[points.length - 1])) points = points.slice().reverse();
        if (!reachesLeft(points[0]) || !reachesRight(points[points.length - 1])) return;
        courses.push({
          points: [[partBounds[0], points[0][1]], ...points, [partBounds[2], points[points.length - 1][1]]],
          railOffsetsMm: [0],
        });
      };
      // Begin at clipped left ports and follow only the next analytic segment
      // with a positive X component.  At a mixed-wall junction this pairs
      // each rail with its forward diagonal continuation, so distinct fibres
      // never merge.  A completed route then claims its own segments.
      [...nodes.entries()]
        .filter(([nodeKey]) => reachesLeft(nodes.get(nodeKey).point))
        .sort(([, first], [, second]) => first.point[1] - second.point[1])
        .forEach(([nodeKey, node]) => {
          node.edgeIds.forEach((edgeId) => {
            if (!unusedEdges.has(edgeId)) return;
            const trace = traceForwardCourse(nodeKey, edgeId);
            if (!reachesRight(trace.points.at(-1))) return;
            trace.edgeIds.forEach((usedEdgeId) => unusedEdges.delete(usedEdgeId));
            addThroughGripCourse(trace.points);
          });
        });
      */
      // Roll back to the prior corridor-course preview.  Its source points
      // are sampled in the actual pore gaps, then simplified to long courses;
      // it retains all viable X-through channels instead of discarding them
      // while trying to resolve mixed-wall graph branches.
      /*
      const courses = [];
      const extendThroughGripRegions = (corePoints) => {
        if (corePoints.length < 2) return [];
        const first = corePoints[0];
        const last = corePoints[corePoints.length - 1];
        return [[partBounds[0], first[1]], ...corePoints, [partBounds[2], last[1]]];
      };
      const fiberRadiusMm = fiberTowWidthMm * 0.5;
      const routeClearanceMm = fiberRadiusMm - 1e-6;
      const gridStepMm = 0.5;
      const routePores = pores.filter((pore) => {
        const xs = pore.map((point) => point[0]);
        const ys = pore.map((point) => point[1]);
        return Math.max(...xs) >= activeXBounds[0] - fiberRadiusMm
          && Math.min(...xs) <= activeXBounds[1] + fiberRadiusMm
          && Math.max(...ys) >= poreClipBounds[1] - fiberRadiusMm
          && Math.min(...ys) <= poreClipBounds[3] + fiberRadiusMm;
      });
      const pointToSegmentDistance = (point, start, end) => {
        const dx = end[0] - start[0];
        const dy = end[1] - start[1];
        const lengthSquared = dx * dx + dy * dy;
        if (lengthSquared <= 1e-12) return Math.hypot(point[0] - start[0], point[1] - start[1]);
        const t = Math.max(0, Math.min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / lengthSquared));
        return Math.hypot(point[0] - (start[0] + dx * t), point[1] - (start[1] + dy * t));
      };
      const pointOnSegment = (point, start, end) => {
        if (Math.abs(signedArea(start, end, point)) > 1e-9) return false;
        return point[0] >= Math.min(start[0], end[0]) - 1e-9
          && point[0] <= Math.max(start[0], end[0]) + 1e-9
          && point[1] >= Math.min(start[1], end[1]) - 1e-9
          && point[1] <= Math.max(start[1], end[1]) + 1e-9;
      };
      const pointInsidePolygon = (point, polygon) => {
        let inside = false;
        polygon.forEach((start, index) => {
          const end = polygon[(index + 1) % polygon.length];
          if (pointOnSegment(point, start, end)) inside = true;
          if ((start[1] > point[1]) !== (end[1] > point[1])) {
            const crossingX = (end[0] - start[0]) * (point[1] - start[1]) / (end[1] - start[1]) + start[0];
            if (point[0] < crossingX) inside = !inside;
          }
        });
        return inside;
      };
      const poreClearance = (point) => {
        let clearance = Number.POSITIVE_INFINITY;
        for (const pore of routePores) {
          if (pointInsidePolygon(point, pore)) return -Number.POSITIVE_INFINITY;
          pore.forEach((start, index) => {
            clearance = Math.min(clearance, pointToSegmentDistance(point, start, pore[(index + 1) % pore.length]));
          });
        }
        return clearance;
      };
      const segmentsIntersect = (firstStart, firstEnd, secondStart, secondEnd) => {
        const firstSecondStart = signedArea(firstStart, firstEnd, secondStart);
        const firstSecondEnd = signedArea(firstStart, firstEnd, secondEnd);
        const secondFirstStart = signedArea(secondStart, secondEnd, firstStart);
        const secondFirstEnd = signedArea(secondStart, secondEnd, firstEnd);
        if ((firstSecondStart > 1e-9 && firstSecondEnd < -1e-9 || firstSecondStart < -1e-9 && firstSecondEnd > 1e-9)
          && (secondFirstStart > 1e-9 && secondFirstEnd < -1e-9 || secondFirstStart < -1e-9 && secondFirstEnd > 1e-9)) return true;
        return pointOnSegment(secondStart, firstStart, firstEnd)
          || pointOnSegment(secondEnd, firstStart, firstEnd)
          || pointOnSegment(firstStart, secondStart, secondEnd)
          || pointOnSegment(firstEnd, secondStart, secondEnd);
      };
      const segmentClearance = (start, end) => {
        let clearance = Number.POSITIVE_INFINITY;
        for (const pore of routePores) {
          if (pointInsidePolygon(start, pore) || pointInsidePolygon(end, pore)) return -Number.POSITIVE_INFINITY;
          pore.forEach((edgeStart, index) => {
            const edgeEnd = pore[(index + 1) % pore.length];
            if (segmentsIntersect(start, end, edgeStart, edgeEnd)) {
              clearance = 0.0;
              return;
            }
            clearance = Math.min(
              clearance,
              pointToSegmentDistance(start, edgeStart, edgeEnd),
              pointToSegmentDistance(end, edgeStart, edgeEnd),
              pointToSegmentDistance(edgeStart, start, end),
              pointToSegmentDistance(edgeEnd, start, end),
            );
          });
          if (clearance < routeClearanceMm) return clearance;
        }
        return clearance;
      };
      const simplifyCorridorCourse = (points) => {
        if (points.length < 3) return points;
        const simplified = [points[0]];
        let current = 0;
        while (current < points.length - 1) {
          let next = points.length - 1;
          while (next > current + 1 && segmentClearance(points[current], points[next]) < routeClearanceMm) next -= 1;
          simplified.push(points[next]);
          current = next;
        }
        return simplified;
      };
      const xCount = Math.max(2, Math.round((activeXBounds[1] - activeXBounds[0]) / gridStepMm) + 1);
      const yCount = Math.max(2, Math.round((poreClipBounds[3] - poreClipBounds[1]) / gridStepMm) + 1);
      const xCoordinates = Array.from({ length: xCount }, (_, index) => (
        activeXBounds[0] + (activeXBounds[1] - activeXBounds[0]) * index / (xCount - 1)
      ));
      const yCoordinates = Array.from({ length: yCount }, (_, index) => (
        poreClipBounds[1] + (poreClipBounds[3] - poreClipBounds[1]) * index / (yCount - 1)
      ));
      const clearanceGrid = xCoordinates.map((xCoordinate) => yCoordinates.map((yCoordinate) => poreClearance([xCoordinate, yCoordinate])));
      const middleXIndex = xCoordinates.reduce((bestIndex, xCoordinate, index) => (
        Math.abs(xCoordinate - xMid) < Math.abs(xCoordinates[bestIndex] - xMid) ? index : bestIndex
      ), 0);
      const freeAtMiddle = clearanceGrid[middleXIndex].map((clearance) => clearance >= routeClearanceMm);
      const seedRows = [];
      for (let first = 0; first < yCount;) {
        if (!freeAtMiddle[first]) { first += 1; continue; }
        let last = first;
        while (last + 1 < yCount && freeAtMiddle[last + 1]) last += 1;
        if (yCoordinates[last] - yCoordinates[first] >= fiberTowWidthMm - 1e-9) {
          seedRows.push(first, last);
        } else {
          seedRows.push(Math.round((first + last) * 0.5));
        }
        first = last + 1;
      }
      const traceCorridorToSide = (seedRow, direction) => {
        const xIndices = [];
        for (let index = middleXIndex; index >= 0 && index < xCount; index += direction) xIndices.push(index);
        let previousCosts = new Float64Array(yCount);
        previousCosts.fill(Number.POSITIVE_INFINITY);
        previousCosts[seedRow] = 0.0;
        const parents = [];
        for (let step = 1; step < xIndices.length; step += 1) {
          const currentCosts = new Float64Array(yCount);
          currentCosts.fill(Number.POSITIVE_INFINITY);
          const parent = new Int16Array(yCount);
          parent.fill(-1);
          for (let row = 0; row < yCount; row += 1) {
            const clearance = clearanceGrid[xIndices[step]][row];
            if (clearance < routeClearanceMm) continue;
            for (let previousRow = Math.max(0, row - 3); previousRow <= Math.min(yCount - 1, row + 3); previousRow += 1) {
              if (!Number.isFinite(previousCosts[previousRow])) continue;
              const rowChange = row - previousRow;
              const centreBias = (yCoordinates[row] - yCoordinates[seedRow]) / fiberTowWidthMm;
              const cost = previousCosts[previousRow] + rowChange * rowChange * 0.09 + centreBias * centreBias * 0.002 - Math.min(clearance, fiberTowWidthMm * 2.0) * 0.02;
              if (cost < currentCosts[row]) { currentCosts[row] = cost; parent[row] = previousRow; }
            }
          }
          if (![...currentCosts].some(Number.isFinite)) return null;
          parents.push(parent);
          previousCosts = currentCosts;
        }
        let finalRow = 0;
        for (let row = 1; row < yCount; row += 1) if (previousCosts[row] < previousCosts[finalRow]) finalRow = row;
        if (!Number.isFinite(previousCosts[finalRow])) return null;
        const rows = Array(xIndices.length);
        rows[rows.length - 1] = finalRow;
        for (let step = parents.length - 1; step >= 0; step -= 1) rows[step] = parents[step][rows[step + 1]];
        return xIndices.map((xIndex, step) => [xCoordinates[xIndex], yCoordinates[rows[step]]]);
      };
      [...new Set(seedRows)].filter((row) => clearanceGrid[middleXIndex][row] >= routeClearanceMm).forEach((seedRow) => {
        const left = traceCorridorToSide(seedRow, -1);
        const right = traceCorridorToSide(seedRow, 1);
        if (!left || !right) return;
        const points = extendThroughGripRegions(simplifyCorridorCourse([...left.slice().reverse(), ...right.slice(1)]));
        if (points.length >= 2) courses.push({ points, railOffsetsMm: [0] });
      });
      */
      // Build the requested paths directly from the yellow parent lattice.
      // Each 4 mm horizontal opening starts two lanes.  Those lanes travel on
      // opposite sides of the interleaved pore in that opening: each inclined
      // 2 mm channel therefore has capacity one, and no route search or
      // nearest-edge snapping is involved.
      const courses = [];
      const fiberRadiusMm = fiberTowWidthMm * 0.5;
      const appendDistinctPoint = (points, point) => {
        const previous = points.at(-1);
        if (!previous || Math.hypot(point[0] - previous[0], point[1] - previous[1]) > 1e-7) points.push(point);
      };
      const simplifyMonotoneCourse = (points) => points.filter((point, index) => {
        if (index === 0 || index === points.length - 1) return true;
        const previous = points[index - 1];
        const next = points[index + 1];
        return Math.abs(signedArea(previous, point, next)) > 1e-7;
      });
      // Build the directed
      // opening topology.  Each complete 2w horizontal opening owns exactly
      // two lanes: the upper offset of its lower pore row and the lower offset
      // of its upper pore row.  Their corners are intersections of the
      // analytic side-offset supports, not sampled or snapped points.
      const recordsByRow = new Map();
      poreRecords.forEach((record) => {
        if (!recordsByRow.has(record.row)) recordsByRow.set(record.row, []);
        recordsByRow.get(record.row).push(record);
      });
      recordsByRow.forEach((records) => records.sort((first, second) => first.center[0] - second.center[0]));
      const offsetHalfPore = (record, side) => {
        const [centerX, centerY] = record.center;
        const verticalSign = side === 'upper' ? 1.0 : -1.0;
        const portY = centerY + verticalSign * fiberRadiusMm;
        const flatY = centerY + verticalSign * (hexHalfHeight + fiberRadiusMm);
        return [
          [centerX - edgeLength - sidePortInsetX, portY],
          [centerX - edgeLength * 0.5 - sidePortInsetX, flatY],
          [centerX + edgeLength * 0.5 + sidePortInsetX, flatY],
          [centerX + edgeLength + sidePortInsetX, portY],
        ];
      };
      const analyticRowCourse = (row, side) => {
        const records = recordsByRow.get(row) ?? [];
        const sidePaths = records.map((record) => offsetHalfPore(record, side));
        if (!sidePaths.length) return [];
        // Keep the complete parent track.  The renderer clips each resulting
        // segment to the real rectangular part, so no boundary repair segment
        // is invented after a pore has been cut.
        const sourcePoints = [sidePaths[0][0]];
        sidePaths.forEach((path) => {
          appendDistinctPoint(sourcePoints, path[0]);
          appendDistinctPoint(sourcePoints, path[1]);
          appendDistinctPoint(sourcePoints, path[2]);
          appendDistinctPoint(sourcePoints, path[3]);
        });
        return simplifyMonotoneCourse(sourcePoints);
      };
      // The parent route remains one analytical line for design purposes, but
      // every rectangle-clipped run is one manufacturing path.  Keeping this
      // split here makes the designer use the same endpoint semantics as the
      // Core SourceJob: no invisible connector is invented across a cut.
      const clippedCourseFragments = (points) => {
        const clipSegment = (start, end) => {
          const dx = end[0] - start[0];
          const dy = end[1] - start[1];
          let lower = 0.0;
          let upper = 1.0;
          for (const [p, q] of [
            [-dx, start[0] - bounds[0]], [dx, bounds[2] - start[0]],
            [-dy, start[1] - bounds[1]], [dy, bounds[3] - start[1]],
          ]) {
            if (Math.abs(p) < 1e-12) {
              if (q < 0) return null;
              continue;
            }
            const ratio = q / p;
            if (p < 0) lower = Math.max(lower, ratio);
            else upper = Math.min(upper, ratio);
            if (lower > upper) return null;
          }
          return [[start[0] + lower * dx, start[1] + lower * dy], [start[0] + upper * dx, start[1] + upper * dy]];
        };
        const fragments = [];
        let fragment = [];
        points.slice(1).forEach((end, index) => {
          const segment = clipSegment(points[index], end);
          if (!segment) {
            if (fragment.length > 1) fragments.push(fragment);
            fragment = [];
            return;
          }
          if (!fragment.length || Math.hypot(fragment.at(-1)[0] - segment[0][0], fragment.at(-1)[1] - segment[0][1]) > 1e-7) {
            if (fragment.length > 1) fragments.push(fragment);
            fragment = [segment[0]];
          }
          if (Math.hypot(fragment.at(-1)[0] - segment[1][0], fragment.at(-1)[1] - segment[1][1]) > 1e-7) fragment.push(segment[1]);
        });
        if (fragment.length > 1) fragments.push(fragment);
        // A corner-only diagonal tip is not a usable pore-to-pore channel.
        // A printable boundary fragment must retain a finite horizontal
        // support.  This is intentionally the same filter as Core's
        // continuous_course planner, so the displayed red paths are exactly
        // the independent manufacturing paths handed to Core.
        return fragments.filter((fragment) => fragment.slice(1).some((point, index) => (
          Math.abs(point[1] - fragment[index][1]) <= 1e-7
          && point[0] - fragment[index][0] > 1e-7
        )));
      };
      const mainRows = [...recordsByRow.keys()]
        .filter((row) => Math.abs(row - Math.round(row)) < 1e-7)
        .sort((first, second) => first - second);
      mainRows.slice(1).forEach((upperRow, index) => {
        const lowerRow = mainRows[index];
        // Clip first: an opening outside the contour inset may still own
        // supported boundary fragments. Match the manufacturing planner.
        const lowerPoints = analyticRowCourse(lowerRow + 0.5, 'lower');
        const upperPoints = analyticRowCourse(lowerRow + 0.5, 'upper');
        const lowerFragments = clippedCourseFragments(lowerPoints);
        const upperFragments = clippedCourseFragments(upperPoints);
        if (lowerFragments.length) courses.push({
          points: lowerPoints,
          fragments: lowerFragments,
          railOffsetsMm: [0],
          opening: { lowerRow, upperRow, lane: 'lower', capacity: 2 },
        });
        if (upperFragments.length) courses.push({
          points: upperPoints,
          fragments: upperFragments,
          railOffsetsMm: [0],
          opening: { lowerRow, upperRow, lane: 'upper', capacity: 2 },
        });
      });
      const courseLength = (course) => course.fragments.flatMap((fragment) => fragment.slice(1).map((point, index) => [fragment[index], point])).reduce(
        (length, [start, end]) => length + Math.hypot(end[0] - start[0], end[1] - start[1]), 0
      );
      const totalLengthMm = courses.reduce((total, course) => total + courseLength(course) * course.railOffsetsMm.length, 0);
      const value = {
        courses,
        pores,
        poreClipBounds,
        resinContourWidthMm,
        fiberTowWidthMm,
        edgeLength,
        totalLengthMm,
        activeXBounds,
        courseClipBounds: bounds,
        latticeAnchorMm: [xMid, yMid],
        parentBounds,
        parentRowOriginY,
        rowPitch,
        columnPitch,
      };
      continuousCoursePreviewCache = { key, value };
      return value;
    }

    function offsetContinuousCourse(course, offsetMm) {
      if (course.length < 2 || Math.abs(offsetMm) < 1e-9) return course.map((point) => [...point]);
      const unitNormal = (start, end) => {
        const dx = end[0] - start[0];
        const dy = end[1] - start[1];
        const length = Math.hypot(dx, dy);
        return length <= 1e-9 ? [0, 0] : [-dy / length, dx / length];
      };
      const result = [];
      course.forEach((point, index) => {
        const previousNormal = index === 0
          ? unitNormal(course[0], course[1])
          : unitNormal(course[index - 1], point);
        const nextNormal = index === course.length - 1
          ? previousNormal
          : unitNormal(point, course[index + 1]);
        const miterX = previousNormal[0] + nextNormal[0];
        const miterY = previousNormal[1] + nextNormal[1];
        const miterLength = Math.hypot(miterX, miterY);
        if (miterLength <= 1e-8) {
          // A reference-course U-turn has no finite miter.  Keep its two
          // sharp rail endpoints explicitly rather than inventing an arc.
          result.push([point[0] + previousNormal[0] * offsetMm, point[1] + previousNormal[1] * offsetMm]);
          result.push([point[0] + nextNormal[0] * offsetMm, point[1] + nextNormal[1] * offsetMm]);
          return;
        }
        const unitMiter = [miterX / miterLength, miterY / miterLength];
        const denominator = Math.abs(unitMiter[0] * nextNormal[0] + unitMiter[1] * nextNormal[1]);
        const distance = Math.min(Math.abs(offsetMm) * 4, Math.abs(offsetMm) / Math.max(denominator, 1e-6));
        const direction = offsetMm < 0 ? -1 : 1;
        result.push([point[0] + unitMiter[0] * distance * direction, point[1] + unitMiter[1] * distance * direction]);
      });
      return result;
    }

    function appendProjectedContinuousCourse(ctx, course, layer, zMid, yaw, pitch, scale, cx, cy) {
      course.forEach((point, index) => {
        const projected = project(point[0], point[1], physicalLayerZ(heightAt(point[0], point[1]), layer) - zMid, yaw, pitch, scale, cx, cy);
        if (index === 0) ctx.moveTo(projected.x, projected.y);
        else ctx.lineTo(projected.x, projected.y);
      });
    }

    function appendProjectedClippedContinuousCourse(ctx, course, clipBounds, layer, zMid, yaw, pitch, scale, cx, cy) {
      course.slice(1).forEach((end, index) => {
        const segment = clipSegmentToBounds(course[index], end, clipBounds);
        if (!segment) return;
        const projectedStart = project(segment[0][0], segment[0][1], physicalLayerZ(heightAt(segment[0][0], segment[0][1]), layer) - zMid, yaw, pitch, scale, cx, cy);
        const projectedEnd = project(segment[1][0], segment[1][1], physicalLayerZ(heightAt(segment[1][0], segment[1][1]), layer) - zMid, yaw, pitch, scale, cx, cy);
        ctx.moveTo(projectedStart.x, projectedStart.y);
        ctx.lineTo(projectedEnd.x, projectedEnd.y);
      });
    }

    function appendProjectedClosedPore(ctx, pore, layer, zMid, yaw, pitch, scale, cx, cy) {
      pore.forEach((point, index) => {
        const projected = project(point[0], point[1], physicalLayerZ(heightAt(point[0], point[1]), layer) - zMid, yaw, pitch, scale, cx, cy);
        if (index === 0) ctx.moveTo(projected.x, projected.y);
        else ctx.lineTo(projected.x, projected.y);
      });
      ctx.closePath();
    }

    function appendProjectedClippedPore(ctx, pore, clipBounds, layer, zMid, yaw, pitch, scale, cx, cy) {
      pore.forEach((start, index) => {
        const end = pore[(index + 1) % pore.length];
        const segment = clipSegmentToBounds(start, end, clipBounds);
        if (!segment) return;
        const projectedStart = project(segment[0][0], segment[0][1], physicalLayerZ(heightAt(segment[0][0], segment[0][1]), layer) - zMid, yaw, pitch, scale, cx, cy);
        const projectedEnd = project(segment[1][0], segment[1][1], physicalLayerZ(heightAt(segment[1][0], segment[1][1]), layer) - zMid, yaw, pitch, scale, cx, cy);
        ctx.moveTo(projectedStart.x, projectedStart.y);
        ctx.lineTo(projectedEnd.x, projectedEnd.y);
      });
    }

    function updateLatticeLengthSummary() {
      const summary = document.getElementById('latticeLengthSummary');
      if (!payload) {
        summary.textContent = '连续路径总长将在曲面预览更新后显示。';
        return;
      }
      const courses = continuousCoursePreview();
      if (!courses.courses.length) {
        summary.textContent = '当前尺寸与目标边长不能容纳完整的连续路径单元。请减小目标边长或增大工作段。';
      } else {
        const fragmentCount = courses.courses.reduce((count, course) => count + course.fragments.length, 0);
        summary.textContent = `当前平面连续路径：母板相位锚点 (${courses.latticeAnchorMm[0].toFixed(2)}, ${courses.latticeAnchorMm[1].toFixed(2)}) mm；黄色孔洞由该锚点的 300 × 300 mm 母板裁切，并在外矩形轮廓和夹持分界树脂带内侧截断（树脂轮廓宽 ${courses.resinContourWidthMm.toFixed(2)} mm）。${courses.courses.length} 条基础长路径裁为 ${fragmentCount} 条独立制造路径；每个截断首尾均按独立树脂/纤维路径处理。预计纤维总长 ${courses.totalLengthMm.toFixed(2)} mm。`;
      }
    }

    function project(x, y, z, yaw, pitch, scale, cx, cy) {
      const bounds = payload.coordinate_system.xy_bounds_mm;
      const centeredX = x - (bounds[0] + bounds[2]) * 0.5;
      const centeredY = y - (bounds[1] + bounds[3]) * 0.5;
      const displayZ = z * Number(surfaceZScale.value);
      const xr = centeredX * Math.cos(yaw) - centeredY * Math.sin(yaw);
      const yr = centeredX * Math.sin(yaw) + centeredY * Math.cos(yaw);
      // Canvas Y grows downwards.  This conventional pitch rotation keeps a
      // positive physical Z axis visually upwards.
      const yp = yr * Math.cos(pitch) + displayZ * Math.sin(pitch);
      const depth = -yr * Math.sin(pitch) + displayZ * Math.cos(pitch);
      return { x: cx + xr * scale, y: cy - yp * scale, depth };
    }

    function heightAt(x, y) {
      const surface = payload.surface;
      if (!surface.curvature_x_enabled && !surface.curvature_y_enabled) return surface.z_reference_mm;
      const xFactor = surface.curvature_x_enabled
        ? Math.sin((2 * Math.PI * x) / surface.wavelength_x_mm + surface.phase_x_rad)
        : 1;
      const yFactor = surface.curvature_y_enabled
        ? Math.sin((2 * Math.PI * y) / surface.wavelength_y_mm + surface.phase_y_rad)
        : 1;
      return surface.z_reference_mm + surface.amplitude_mm * xFactor * yFactor;
    }

    function physicalPreviewLayer() {
      const stack = payload.solid_stack;
      if (!stack) return { index: 0, alpha: 1, base_z_mm: 0 };
      const index = Number.isInteger(stack.representative_peak_layer_index)
        ? stack.representative_peak_layer_index
        : stack.peak_layer_indices[0];
      return stack.layers[index];
    }

    function physicalLayerZ(targetZ, layer) {
      return layer.base_z_mm + payload.surface.z_reference_mm
        + layer.alpha * (targetZ - payload.surface.z_reference_mm);
    }

    function appendProjectedRing(ctx, ring, layer, zMid, yaw, pitch, scale, cx, cy) {
      if (ring.length < 2) return;
      const first = project(ring[0][0], ring[0][1], physicalLayerZ(heightAt(ring[0][0], ring[0][1]), layer) - zMid, yaw, pitch, scale, cx, cy);
      ctx.moveTo(first.x, first.y);
      ring.slice(1).forEach(([x, y]) => {
        const point = project(x, y, physicalLayerZ(heightAt(x, y), layer) - zMid, yaw, pitch, scale, cx, cy);
        ctx.lineTo(point.x, point.y);
      });
      ctx.closePath();
    }

    function clipToProjection(ctx, projection, layer, zMid, yaw, pitch, scale, cx, cy) {
      ctx.beginPath();
      projection.polygons.forEach((polygon) => {
        appendProjectedRing(ctx, polygon.outer, layer, zMid, yaw, pitch, scale, cx, cy);
        polygon.holes.forEach((ring) => appendProjectedRing(ctx, ring, layer, zMid, yaw, pitch, scale, cx, cy));
      });
      ctx.clip('evenodd');
    }

    function drawProjectionBoundaries(ctx, projection, layer, zMid, yaw, pitch, scale, cx, cy) {
      if (!projection) return;
      ctx.strokeStyle = 'rgba(12, 44, 82, .94)';
      ctx.lineWidth = 1.2;
      projection.polygons.forEach((polygon) => {
        const rings = drag ? [polygon.outer] : [polygon.outer, ...polygon.holes];
        rings.forEach((ring) => {
          ctx.beginPath();
          appendProjectedRing(ctx, ring, layer, zMid, yaw, pitch, scale, cx, cy);
          ctx.stroke();
        });
      });
    }

    function drawInspectionMarker(ctx, layer, zMid, yaw, pitch, scale, cx, cy) {
      const point = payload.inspection_point;
      if (!point) return;
      const projected = project(point.x_mm, point.y_mm, physicalLayerZ(point.height_mm, layer) - zMid, yaw, pitch, scale, cx, cy);
      ctx.beginPath();
      ctx.arc(projected.x, projected.y, 4, 0, 2 * Math.PI);
      ctx.fillStyle = '#d14322';
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = '#7a271a';
      ctx.font = '12px Segoe UI, Microsoft YaHei, sans-serif';
      ctx.fillText(`检验点 (${point.x_mm.toFixed(1)}, ${point.y_mm.toFixed(1)})`, projected.x + 7, projected.y - 7);
    }

    function drawBendingFixtureOverlay(ctx, layer, zMid, yaw, pitch, scale, cx, cy) {
      const fixture = bendingFixturePreview();
      if (!fixture) return;
      const width = positiveNumber('part_width_mm');
      if (width === null) return;
      const drawLine = (xMm, { colour, dash, label }) => {
        ctx.save();
        ctx.beginPath();
        const samples = 80;
        for (let index = 0; index <= samples; index += 1) {
          const yMm = width * index / samples;
          const point = project(
            xMm,
            yMm,
            physicalLayerZ(heightAt(xMm, yMm), layer) - zMid,
            yaw,
            pitch,
            scale,
            cx,
            cy,
          );
          if (index === 0) ctx.moveTo(point.x, point.y);
          else ctx.lineTo(point.x, point.y);
        }
        ctx.strokeStyle = colour;
        ctx.lineWidth = 2.2;
        ctx.setLineDash(dash);
        ctx.stroke();
        const labelPoint = project(
          xMm,
          width,
          physicalLayerZ(heightAt(xMm, width), layer) - zMid,
          yaw,
          pitch,
          scale,
          cx,
          cy,
        );
        ctx.setLineDash([]);
        ctx.fillStyle = colour;
        ctx.font = '600 11px Segoe UI, Microsoft YaHei, sans-serif';
        ctx.fillText(label, labelPoint.x + 5, labelPoint.y - 4);
        ctx.restore();
      };
      drawLine(fixture.leftSupportX, { colour: '#6d28d9', dash: [6, 4], label: '支撑' });
      drawLine(fixture.rightSupportX, { colour: '#6d28d9', dash: [6, 4], label: '支撑' });
      drawLine(fixture.loadX, { colour: '#0369a1', dash: [], label: '跨中加载' });
    }

    function drawSurfaceReferenceFrame(ctx, zMid, yaw, pitch, scale, cx, cy) {
      const bounds = payload.coordinate_system.xy_bounds_mm;
      const baseZ = 0;
      const corners = [
        [bounds[0], bounds[1]], [bounds[2], bounds[1]], [bounds[2], bounds[3]], [bounds[0], bounds[3]],
      ].map(([x, y]) => project(x, y, baseZ - zMid, yaw, pitch, scale, cx, cy));
      ctx.save();
      ctx.fillStyle = 'rgba(216, 230, 239, .48)';
      ctx.strokeStyle = 'rgba(112, 142, 159, .65)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(corners[0].x, corners[0].y);
      corners.slice(1).forEach((point) => ctx.lineTo(point.x, point.y));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      const origin = project(bounds[0], bounds[1], baseZ - zMid, yaw, pitch, scale, cx, cy);
      const axisLength = Math.min(30, Math.max(10, Math.min(bounds[2] - bounds[0], bounds[3] - bounds[1]) * 0.22));
      const axes = [
        { end: project(bounds[0] + axisLength, bounds[1], baseZ - zMid, yaw, pitch, scale, cx, cy), color: '#b91c1c', label: 'X' },
        { end: project(bounds[0], bounds[1] + axisLength, baseZ - zMid, yaw, pitch, scale, cx, cy), color: '#0f766e', label: 'Y' },
        { end: project(bounds[0], bounds[1], baseZ + axisLength - zMid, yaw, pitch, scale, cx, cy), color: '#1d4ed8', label: 'Z' },
      ];
      ctx.setLineDash([]);
      ctx.font = '600 11px Segoe UI, Microsoft YaHei, sans-serif';
      axes.forEach((axis) => {
        ctx.strokeStyle = axis.color;
        ctx.fillStyle = axis.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(origin.x, origin.y);
        ctx.lineTo(axis.end.x, axis.end.y);
        ctx.stroke();
        ctx.fillText(axis.label, axis.end.x + 6, axis.end.y - 4);
      });
      ctx.restore();
    }

    function drawSurfaceGuideMesh(ctx, x, y, z, layer, zMid, yaw, pitch, scale, cx, cy) {
      const rowStride = Math.max(1, Math.floor((z.length - 1) / 8));
      const colStride = Math.max(1, Math.floor((z[0].length - 1) / 8));
      const centerRow = Math.floor((z.length - 1) * 0.5);
      const centerCol = Math.floor((z[0].length - 1) * 0.5);
      const drawCurve = (points, emphasis) => {
        ctx.beginPath();
        points.forEach(([xMm, yMm, zMm], index) => {
          const point = project(xMm, yMm, physicalLayerZ(zMm, layer) - zMid, yaw, pitch, scale, cx, cy);
          if (index === 0) ctx.moveTo(point.x, point.y);
          else ctx.lineTo(point.x, point.y);
        });
        ctx.strokeStyle = emphasis ? 'rgba(27, 73, 105, .75)' : 'rgba(44, 103, 139, .3)';
        ctx.lineWidth = emphasis ? 1.05 : 0.55;
        ctx.stroke();
      };
      ctx.save();
      for (let row = 0; row < z.length; row += rowStride) {
        drawCurve(x[row].map((xMm, col) => [xMm, y[row][col], z[row][col]]), row === centerRow);
      }
      if ((z.length - 1) % rowStride !== 0) drawCurve(x[z.length - 1].map((xMm, col) => [xMm, y[z.length - 1][col], z[z.length - 1][col]]), false);
      for (let col = 0; col < z[0].length; col += colStride) {
        drawCurve(z.map((row, rowIndex) => [x[rowIndex][col], y[rowIndex][col], row[col]]), col === centerCol);
      }
      if ((z[0].length - 1) % colStride !== 0) drawCurve(z.map((row, rowIndex) => [x[rowIndex][z[0].length - 1], y[rowIndex][z[0].length - 1], row[z[0].length - 1]]), false);
      ctx.restore();
    }

    function drawLatticePreview(ctx, layer, zMid, yaw, pitch, scale, cx, cy) {
      const coursePreview = continuousCoursePreview();
      if (!coursePreview.pores.length && !coursePreview.courses.length) return;
      ctx.save();
      // Yellow is the clear-pore skeleton.  It is a geometric reference only,
      // not an added printable path.  Its source is the fixed 300 x 300 mm
      // parent lattice; only its individual line segments are clipped here.
      ctx.beginPath();
      coursePreview.pores.forEach((pore) => appendProjectedClippedPore(ctx, pore, coursePreview.poreClipBounds, layer, zMid, yaw, pitch, scale, cx, cy));
      ctx.strokeStyle = 'rgba(255, 191, 0, .98)';
      ctx.lineWidth = Math.max(1.0, Math.min(2.4, scale * 0.18));
      ctx.lineJoin = 'miter';
      ctx.lineCap = 'butt';
      ctx.stroke();
      // Red is a centreline-only view.  Single-track and double-track bands
      // are explicit properties of each course, never a blanket offset of an
      // old honeycomb skeleton.  The double band uses centres +/-1 mm.
      coursePreview.courses.forEach((course) => {
        ctx.beginPath();
        course.railOffsetsMm.forEach((offsetMm) => {
          course.fragments.forEach((fragment) => appendProjectedContinuousCourse(
            ctx,
            offsetContinuousCourse(fragment, offsetMm),
            layer,
            zMid,
            yaw,
            pitch,
            scale,
            cx,
            cy,
          ));
        });
        ctx.strokeStyle = 'rgba(213, 42, 51, .96)';
        ctx.lineWidth = Math.max(0.9, Math.min(1.8, scale * 0.13));
        ctx.lineJoin = 'miter';
        ctx.miterLimit = 4;
        ctx.lineCap = 'butt';
        ctx.stroke();
      });
      coursePreview.courses.forEach((course) => {
        course.railOffsetsMm.forEach((offsetMm) => {
          course.fragments.forEach((fragment) => {
            const track = offsetContinuousCourse(fragment, offsetMm);
            if (track.length < 2) return;
            [track[0], track.at(-1)].forEach((point, index) => {
            const projected = project(point[0], point[1], physicalLayerZ(heightAt(point[0], point[1]), layer) - zMid, yaw, pitch, scale, cx, cy);
            ctx.beginPath();
            ctx.arc(projected.x, projected.y, 2.7, 0, 2 * Math.PI);
            ctx.fillStyle = index === 0 ? '#16856e' : '#8d1b26';
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 0.7;
            ctx.stroke();
          });
          });
        });
      });
      ctx.restore();
    }

    function renderSolidStack(ctx, width, height) {
      const stack = payload.solid_stack;
      if (!stack) return;
      const layers = stack.layers;
      const xBounds = payload.coordinate_system.xy_bounds_mm;
      const xMin = xBounds[0];
      const xMax = xBounds[2];
      const zValues = [0, ...layers.flatMap((layer) => layer.xz_points.map((point) => point[1]))];
      const zMin = Math.min(...zValues);
      const zMax = Math.max(...zValues);
      const margin = { left: 54, right: 20, top: 28, bottom: 42 };
      const plotWidth = Math.max(1, width - margin.left - margin.right);
      const plotHeight = Math.max(1, height - margin.top - margin.bottom);
      const visualZScale = Number(sectionZScale.value);
      const zMid = (zMin + zMax) * 0.5;
      const displayZMin = zMid + (zMin - zMid) * visualZScale;
      const displayZMax = zMid + (zMax - zMid) * visualZScale;
      const uniformScale = Math.min(
        plotWidth / Math.max(xMax - xMin, 1e-9),
        plotHeight / Math.max(displayZMax - displayZMin, 1e-9),
      );
      const renderedWidth = (xMax - xMin) * uniformScale;
      const renderedHeight = (displayZMax - displayZMin) * uniformScale;
      const offsetX = margin.left + (plotWidth - renderedWidth) * 0.5;
      const offsetY = margin.top + (plotHeight - renderedHeight) * 0.5;
      const mapX = (x) => offsetX + (x - xMin) * uniformScale;
      const mapZ = (z) => offsetY + renderedHeight - (zMid + (z - zMid) * visualZScale - displayZMin) * uniformScale;
      ctx.strokeStyle = '#a9b9ca';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(offsetX, offsetY);
      ctx.lineTo(offsetX, offsetY + renderedHeight);
      ctx.lineTo(offsetX + renderedWidth, offsetY + renderedHeight);
      ctx.stroke();
      ctx.save();
      ctx.strokeStyle = 'rgba(29, 78, 216, .65)';
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(offsetX, mapZ(0));
      ctx.lineTo(offsetX + renderedWidth, mapZ(0));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(29, 78, 216, .82)';
      ctx.font = '600 11px Segoe UI, Microsoft YaHei, sans-serif';
      ctx.fillText('Z=0 基准面', offsetX + 5, mapZ(0) - 5);
      ctx.restore();
      layers.forEach((layer) => {
        ctx.beginPath();
        layer.xz_points.forEach(([x, z], index) => {
          if (index === 0) ctx.moveTo(mapX(x), mapZ(z));
          else ctx.lineTo(mapX(x), mapZ(z));
        });
        ctx.strokeStyle = `hsla(207, 74%, ${35 + layer.alpha * 28}%, ${0.2 + layer.alpha * 0.75})`;
        ctx.lineWidth = layer.index === stack.representative_peak_layer_index ? 2.7 : layer.alpha >= 0.999 ? 2.2 : 1.15;
        ctx.stroke();
        if (payload.inspection_point) {
          const markerZ = layer.base_z_mm + payload.surface.z_reference_mm
            + layer.alpha * (payload.inspection_point.height_mm - payload.surface.z_reference_mm);
          ctx.beginPath();
          ctx.arc(mapX(payload.inspection_point.x_mm), mapZ(markerZ), 2.5, 0, 2 * Math.PI);
          ctx.fillStyle = '#d14322';
          ctx.fill();
        }
      });
    }

    function render() {
      if (!payload) return;
      const rect = canvas.getBoundingClientRect();
      const pixelRatio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * pixelRatio));
      canvas.height = Math.max(1, Math.round(rect.height * pixelRatio));
      const ctx = canvas.getContext('2d');
      ctx.scale(pixelRatio, pixelRatio);
      const width = rect.width;
      const height = rect.height;
      ctx.clearRect(0, 0, width, height);
      if (previewMode.value === 'solid_xz' && payload.solid_stack) {
        renderSolidStack(ctx, width, height);
        return;
      }
      const { x, y, z } = payload.grid;
      const stats = payload.statistics;
      const projection = payload.domain.projection;
      const materialMask = payload.grid.material_mask;
      const { yaw, pitch } = view;
      const layer = physicalPreviewLayer();
      const physicalZMin = physicalLayerZ(stats.z_min_mm, layer);
      const physicalZMax = physicalLayerZ(stats.z_max_mm, layer);
      const zMin = Math.min(0, physicalZMin);
      const zMax = Math.max(0, physicalZMax);
      const span = Math.max(payload.domain.width_mm, payload.domain.height_mm, (zMax - zMin) * Number(surfaceZScale.value), 1);
      const scale = Math.min(width, height) * 0.72 * view.zoom / span;
      const cx = width / 2 + view.panX;
      const cy = height / 2 + 8 + view.panY;
      const zMid = (zMin + zMax) / 2;
      const exactProjectionClip = Boolean(projection && !drag);
      const cells = [];
      for (let row = 0; row < z.length - 1; row += 1) {
        for (let col = 0; col < z[row].length - 1; col += 1) {
          if (!exactProjectionClip && materialMask && !materialMask[row][col]) continue;
          const p = [
            project(x[row][col], y[row][col], physicalLayerZ(z[row][col], layer) - zMid, yaw, pitch, scale, cx, cy),
            project(x[row][col + 1], y[row][col + 1], physicalLayerZ(z[row][col + 1], layer) - zMid, yaw, pitch, scale, cx, cy),
            project(x[row + 1][col + 1], y[row + 1][col + 1], physicalLayerZ(z[row + 1][col + 1], layer) - zMid, yaw, pitch, scale, cx, cy),
            project(x[row + 1][col], y[row + 1][col], physicalLayerZ(z[row + 1][col], layer) - zMid, yaw, pitch, scale, cx, cy),
          ];
          const averageZ = (z[row][col] + z[row][col + 1] + z[row + 1][col + 1] + z[row + 1][col]) / 4;
          const centerX = (x[row][col] + x[row][col + 1] + x[row + 1][col + 1] + x[row + 1][col]) / 4;
          const centerY = (y[row][col] + y[row][col + 1] + y[row + 1][col + 1] + y[row + 1][col]) / 4;
          cells.push({ p, depth: p.reduce((sum, point) => sum + point.depth, 0) / 4, averageZ, centerX, centerY });
        }
      }
      cells.sort((a, b) => a.depth - b.depth);
      drawSurfaceReferenceFrame(ctx, zMid, yaw, pitch, scale, cx, cy);
      if (exactProjectionClip) {
        ctx.save();
        clipToProjection(ctx, projection, layer, zMid, yaw, pitch, scale, cx, cy);
      }
      ctx.save();
      ctx.globalAlpha = 0.72;
      cells.forEach((cell) => {
        const fraction = stats.z_range_mm === 0 ? 0.5 : (cell.averageZ - stats.z_min_mm) / stats.z_range_mm;
        ctx.beginPath();
        ctx.moveTo(cell.p[0].x, cell.p[0].y);
        cell.p.slice(1).forEach((point) => ctx.lineTo(point.x, point.y));
        ctx.closePath();
        ctx.fillStyle = colour(fraction, surfaceLighting(cell.centerX, cell.centerY));
        ctx.fill();
      });
      ctx.restore();
      if (exactProjectionClip) ctx.restore();
      drawProjectionBoundaries(ctx, projection, layer, zMid, yaw, pitch, scale, cx, cy);
      drawSurfaceGuideMesh(ctx, x, y, z, layer, zMid, yaw, pitch, scale, cx, cy);
      drawLatticePreview(ctx, layer, zMid, yaw, pitch, scale, cx, cy);
      drawBendingFixtureOverlay(ctx, layer, zMid, yaw, pitch, scale, cx, cy);
      drawInspectionMarker(ctx, layer, zMid, yaw, pitch, scale, cx, cy);
    }

    function showStats(data) {
      const statistics = data.statistics;
      const point = data.inspection_point;
      const coordinateSystem = data.coordinate_system;
      const values = [
        `Z：${statistics.z_min_mm.toFixed(3)} ～ ${statistics.z_max_mm.toFixed(3)} mm`,
        `起伏：${statistics.z_range_mm.toFixed(3)} mm`,
        `最大坡度：${statistics.max_slope.toFixed(3)}`,
        `坐标：${coordinateSystem.origin_label}；范围：[${coordinateSystem.xy_bounds_mm.join(', ')}] mm`,
        `预览：${data.preview_version}；导出：${data.export_version}；Git：${data.git_revision}`,
      ];
      if (data.surface_parameterization.mode === 'tensile_centered_wave_count') {
        values.splice(3, 0, `拉伸波数：nx=${data.surface_parameterization.wave_count_x.toFixed(2)}；ny=${data.surface_parameterization.wave_count_y.toFixed(2)}`);
      }
      if (point) {
        values.splice(3, 0, `检验点 H：${point.height_mm.toFixed(3)} mm；坡度：${point.slope.toFixed(4)}；平均曲率（有符号）：${point.mean_curvature_per_mm.toFixed(5)} 1/mm`);
      }
      statsEl.replaceChildren(...values.map((value) => {
        const item = document.createElement('span');
        item.className = 'stat';
        item.textContent = value;
        return item;
      }));
    }

    let materialTimer = null;
    let materialRevision = 0;
    let materialBusy = false;
    let materialPending = false;
    function scheduleMaterialEstimate() {
      materialRevision++;
      materialPending = true;
      clearTimeout(materialTimer);
      document.getElementById('materialEstimate').textContent = '参数已更新，正在计算用料…';
      materialTimer = setTimeout(refreshMaterialEstimate, 450);
    }
    function syncMaterialKindButtons() {
      const planar = document.getElementById('materialKindPlanar');
      const conformal = document.getElementById('materialKindConformal');
      const xInput = document.getElementById('curvature_x_enabled');
      const yInput = document.getElementById('curvature_y_enabled');
      const isConformal = Boolean(xInput.checked || yInput.checked);
      planar.classList.toggle('active', !isConformal);
      conformal.classList.toggle('active', isConformal);
    }
    async function refreshMaterialEstimate() {
      if (materialBusy) return;
      materialBusy = true;
      materialPending = false;
      const revision = materialRevision;
      const element = document.getElementById('materialEstimate');
      try {
        const query = conformalParameters();
        const conformal = document.getElementById('materialKindConformal').classList.contains('active');
        if (!conformal) {
          query.set('curvature_x_enabled', 'false');
          query.set('curvature_y_enabled', 'false');
        } else {
          const xChecked = document.getElementById('curvature_x_enabled').checked;
          const yChecked = document.getElementById('curvature_y_enabled').checked;
          query.set('curvature_x_enabled', String(xChecked || !yChecked));
          query.set('curvature_y_enabled', String(yChecked || !xChecked));
        }
        query.set('material_fiber_enabled', String(document.getElementById('material_fiber_enabled').checked));
        const response = await fetch(`/api/material-estimate?${query.toString()}`);
        const result = await response.json();
        if (revision !== materialRevision) return;
        if (!response.ok || !result.ok) throw new Error(result.error || '用料计算失败');
        element.className = 'materialValue';
        element.textContent = `${result.design_label}（路径理论量）：理论树脂 ${(result.R.volume_mm3 / 1000).toFixed(3)} cm³（1.75 mm 丝材 ${(result.R.feed_mm / 1000).toFixed(3)} m）；纤维 ${(result.F.feed_mm / 1000).toFixed(3)} m。树脂 ${result.R.layer_count} 层，纤维 ${result.F.layer_count} 层。`;
        element.title = `参数来源：${result.core_params_source}；校验码：${result.core_params_sha256}`;
      } catch (error) {
        if (revision === materialRevision) {
          element.className = 'materialValue error';
          element.textContent = `用料未更新：${error.message}`;
        }
      } finally {
        materialBusy = false;
        if (materialPending) materialTimer = setTimeout(refreshMaterialEstimate, 450);
      }
    }
    document.getElementById('materialKindPlanar').addEventListener('click', () => {
      if (!document.getElementById('materialKindPlanar').classList.contains('active')) {
        document.getElementById('materialKindPlanar').classList.add('active');
        document.getElementById('materialKindConformal').classList.remove('active');
        document.getElementById('curvature_x_enabled').checked = false;
        document.getElementById('curvature_y_enabled').checked = false;
        saveDesignerState();
        scheduleRefresh();
        scheduleMaterialEstimate();
      }
    });
    document.getElementById('materialKindConformal').addEventListener('click', () => {
      if (!document.getElementById('materialKindConformal').classList.contains('active')) {
        document.getElementById('materialKindConformal').classList.add('active');
        document.getElementById('materialKindPlanar').classList.remove('active');
        document.getElementById('curvature_x_enabled').checked = true;
        document.getElementById('curvature_y_enabled').checked = true;
        saveDesignerState();
        scheduleRefresh();
        scheduleMaterialEstimate();
      }
    });
    ['curvature_x_enabled', 'curvature_y_enabled'].forEach((id) => {
      document.getElementById(id).addEventListener('change', () => {
        const conformal = document.getElementById('curvature_x_enabled').checked || document.getElementById('curvature_y_enabled').checked;
        document.getElementById('materialKindPlanar').classList.toggle('active', !conformal);
        document.getElementById('materialKindConformal').classList.toggle('active', conformal);
      });
    });
    document.getElementById('material_fiber_enabled').addEventListener('change', scheduleMaterialEstimate);
    window.addEventListener('focus', scheduleMaterialEstimate);

    async function refresh() {
      const sequence = ++queued;
      scheduleMaterialEstimate();
      statusEl.className = 'status';
      statusEl.textContent = '正在更新曲面…';
      try {
        const response = await fetch(`/api/surface?${parameters().toString()}`);
        const result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || '无法生成曲面');
        if (sequence !== queued) return;
        payload = result;
        showStats(result);
        updateLatticeLengthSummary();
        render();
        const curvatureLabel = result.surface.curvature_x_enabled && result.surface.curvature_y_enabled
          ? 'XY 双方向'
          : result.surface.curvature_x_enabled
            ? 'X 单方向'
            : result.surface.curvature_y_enabled ? 'Y 单方向' : '';
        statusEl.textContent = curvatureLabel
          ? `已更新：当前预览对应固定矩形外边界的 ${curvatureLabel}曲率承载面。`
          : '已更新：当前预览为平面蜂窝；曲率参数保留但不参与几何。';
      } catch (error) {
        if (sequence !== queued) return;
        statusEl.className = 'status error';
        statusEl.textContent = error.message;
      }
    }

    let timer = null;
    function scheduleRefresh() { clearTimeout(timer); timer = setTimeout(refresh, 120); }
    function invalidateLatticePreview() {
      latticePreviewCache = null;
      continuousCoursePreviewCache = null;
    }
    surfaceIds.forEach((id) => document.getElementById(id).addEventListener('input', () => {
      updateTensileWaveHint();
      saveDesignerState();
      scheduleRefresh();
    }));
    ['part_length_mm', 'part_width_mm', 'part_height_mm', 'surface_start_layer', 'layer_transition'].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      const evt = el.tagName === 'SELECT' ? 'change' : 'input';
      el.addEventListener(evt, () => {
        syncInspectionPointControls();
        updateTensileWaveHint();
        syncTransitionStepInput();
        saveDesignerState();
        invalidateLatticePreview();
        updateConformalDesignSummary();
        updateBendingFixtureSummary();
        scheduleRefresh();
      });
    });
    conformalDesignIds.forEach((id) => document.getElementById(id).addEventListener('input', () => {
      saveDesignerState();
      updateConformalDesignSummary();
    }));
    document.getElementById('align_load_line').addEventListener('change', () => {
      syncLoadLineAlignmentControls();
      saveDesignerState();
      invalidateLatticePreview();
      updateConformalDesignSummary();
      updateLatticeLengthSummary();
      if (payload) render();
    });
    ['honeycomb_align_x', 'honeycomb_align_y'].forEach((id) => document.getElementById(id).addEventListener('change', () => {
      if (document.getElementById(id).checked) document.getElementById('align_load_line').checked = false;
      syncLoadLineAlignmentControls();
      saveDesignerState();
      invalidateLatticePreview();
      updateConformalDesignSummary();
      updateLatticeLengthSummary();
      if (payload) render();
    }));
    document.getElementById('centreHoneycombAlignment').addEventListener('click', () => {
      const length = positiveNumber('part_length_mm');
      const width = positiveNumber('part_width_mm');
      if (length === null || width === null) return;
      document.getElementById('honeycomb_align_x_mm').value = (length / 2).toFixed(3);
      document.getElementById('honeycomb_align_y_mm').value = (width / 2).toFixed(3);
      saveDesignerState();
      invalidateLatticePreview();
      updateLatticeLengthSummary();
      if (payload) render();
    });
    document.getElementById('surface_parameter_mode').addEventListener('change', () => {
      syncSurfaceParameterControls();
      saveDesignerState();
      scheduleRefresh();
    });
    ['curvature_x_enabled', 'curvature_y_enabled'].forEach((id) => document.getElementById(id).addEventListener('change', () => {
      syncSurfaceParameterControls();
      saveDesignerState();
      scheduleRefresh();
    }));
    document.getElementById('transition_step_count').addEventListener('input', () => {
      document.getElementById('transition_step_policy').value = 'manual';
      syncTransitionStepInput();
      saveDesignerState();
      updateConformalDesignSummary();
      scheduleRefresh();
    });
    document.getElementById('restoreAutomaticTransition').addEventListener('click', () => {
      syncTransitionStepInput({ restoreAutomatic: true });
      saveDesignerState();
      updateConformalDesignSummary();
      scheduleRefresh();
    });
    document.getElementById('bending_span_preview_mm').addEventListener('input', () => {
      saveDesignerState();
      updateBendingFixtureSummary();
      if (payload) render();
    });
    document.getElementById('restoreBendingSpanPreview').addEventListener('click', () => {
      const edge = positiveNumber('base_cell_size_mm');
      if (edge === null) return;
      document.getElementById('bending_span_preview_mm').value = 3 * (3 * edge + 4 / Math.sqrt(3));
      saveDesignerState();
      updateBendingFixtureSummary();
      if (payload) render();
    });
    document.getElementById('inspection_enabled').addEventListener('change', () => {
      syncInspectionPointControls();
      saveDesignerState();
      scheduleRefresh();
    });
    document.getElementById('applyTensilePreset').addEventListener('click', () => {
      document.getElementById('surface_parameter_mode').value = 'tensile_centered_wave_count';
      document.getElementById('amplitude_mm').value = 1.5;
      document.getElementById('wave_count_x').value = 2.5;
      document.getElementById('wave_count_y').value = 0.5;
      document.getElementById('inspection_enabled').checked = false;
      document.getElementById('align_load_line').checked = false;
      syncSurfaceParameterControls();
      syncInspectionPointControls();
      syncLoadLineAlignmentControls();
      invalidateLatticePreview();
      saveDesignerState();
      updateConformalDesignSummary();
      scheduleRefresh();
    });
    document.getElementById('continuous_course_phase').addEventListener('change', () => {
      saveDesignerState();
      invalidateLatticePreview();
      updateBendingFixtureSummary();
      updateLatticeLengthSummary();
      if (payload) render();
    });
    function syncDoubleWallOverlapControls() {
      const enabled = Boolean(document.getElementById('double_wall_overlap_enabled')?.checked);
      const autoFit = Boolean(document.getElementById('outer_frame_overlap_auto_fit')?.checked);
      const dwField = document.getElementById('doubleWallOverlapMmField');
      const outField = document.getElementById('outerFrameOverlapMmField');
      const autoField = document.getElementById('outerFrameAutoFitField');
      const outInput = document.getElementById('outer_frame_overlap_mm');
      if (dwField) dwField.hidden = !enabled;
      if (outField) outField.hidden = !enabled;
      if (autoField) autoField.hidden = !enabled;
      if (outInput) outInput.disabled = !enabled || !autoFit;
    }
    ['double_wall_overlap_enabled', 'outer_frame_overlap_auto_fit'].forEach((id) => {
      document.getElementById(id)?.addEventListener('change', () => {
        syncDoubleWallOverlapControls();
        saveDesignerState();
        invalidateLatticePreview();
        updateBendingFixtureSummary();
        updateLatticeLengthSummary();
        if (payload) render();
      });
    });
    ['double_wall_overlap_mm', 'outer_frame_overlap_mm'].forEach((id) => {
      document.getElementById(id)?.addEventListener('input', () => {
        syncDoubleWallOverlapControls();
        saveDesignerState();
        invalidateLatticePreview();
        updateBendingFixtureSummary();
        updateLatticeLengthSummary();
        if (payload) render();
      });
    });
    syncDoubleWallOverlapControls();
    ['wall_width_mm', 'base_cell_size_mm', 'orientation_angle_deg', 'honeycomb_align_x_mm', 'honeycomb_align_y_mm'].forEach((id) => document.getElementById(id).addEventListener('input', () => {
      invalidateLatticePreview();
      updateBendingFixtureSummary();
      updateLatticeLengthSummary();
      if (payload) render();
    }));
    document.getElementById('boundary_mode').addEventListener('change', () => {
      saveDesignerState();
      invalidateLatticePreview();
      updateLatticeLengthSummary();
      if (payload) render();
    });
    previewMode.addEventListener('change', () => {
      saveDesignerState();
      previewTitle.textContent = previewMode.value === 'solid_xz' ? '实体层叠 / XZ 剖面' : 'α=1 完整曲率层（物理 Z）';
      render();
    });
    surfaceZScale.addEventListener('change', () => { saveDesignerState(); render(); });
    sectionZScale.addEventListener('change', () => { saveDesignerState(); render(); });

    function downloadAttachment(url, fileName) {
      // Keep this synchronous with the user's click. Browsers may reject a
      // download started after await fetch() because that user gesture has
      // already expired. The server sets Content-Disposition: attachment.
      const link = document.createElement('a');
      link.href = url;
      link.download = fileName || '';
      link.style.display = 'none';
      document.body.appendChild(link);
      link.click();
      setTimeout(() => link.remove(), 0);
    }

    exportConformalConfigButton.addEventListener('click', () => {
      downloadAttachment(
        `/api/export-conformal-lattice-config?${conformalParameters().toString()}`,
      );
      statusEl.className = 'status';
      statusEl.textContent = '正在下载连续路径设计 JSON…';
    });
    exportPlanarConfigButton.addEventListener('click', () => {
      downloadAttachment(
        `/api/export-planar-lattice-config?${conformalParameters().toString()}`,
      );
      statusEl.className = 'status';
      statusEl.textContent = '正在下载平面蜂窝结构 JSON…';
    });
    document.getElementById('resin_layer_count').addEventListener('input', () => {
      document.getElementById('resin_layer_count').removeAttribute('aria-invalid');
      saveDesignerState();
    });
    exportSolidDoubleSineButton.addEventListener('click', () => {
      const hint = document.getElementById('solidExperimentHint');
      const layerInput = document.getElementById('resin_layer_count');
      const axesActive = document.getElementById('curvature_x_enabled').checked
        && document.getElementById('curvature_y_enabled').checked;
      const layers = Number(layerInput.value);
      layerInput.setAttribute('aria-invalid', String(!Number.isInteger(layers) || layers < 1));
      if (!axesActive || !Number.isInteger(layers) || layers < 1) {
        const errMsg = !axesActive
          ? '实心双正弦实验要求同时启用 X/Y 曲率；请先勾选两个方向。'
          : '树脂总层数必须是大于等于 1 的整数。';
        hint.className = 'designSummary error';
        hint.textContent = errMsg;
        statusEl.className = 'status error';
        statusEl.textContent = errMsg;
        (axesActive ? layerInput : document.getElementById(
          document.getElementById('curvature_x_enabled').checked ? 'curvature_y_enabled' : 'curvature_x_enabled'
        )).focus();
        return;
      }
      hint.className = 'designSummary';
      hint.textContent = '正在下载实心双正弦实验 JSON；导入主界面后，查看最终 Core NPZ 预览验证真实树脂路径与层高。本页预览仅展示曲面/蜂窝参考。';
      downloadAttachment(`/api/export-solid-double-sine-config?${solidDoubleSineParameters().toString()}`);
    });
    canvas.addEventListener('contextmenu', (event) => event.preventDefault());
    canvas.addEventListener('pointerdown', (event) => {
      const mode = event.button === 0 ? 'rotate' : event.button === 1 ? 'pan' : 'zoom';
      drag = { pointerId: event.pointerId, mode, x: event.clientX, y: event.clientY, zoom: view.zoom };
      canvas.setPointerCapture(event.pointerId);
      canvas.classList.add('isDragging');
      event.preventDefault();
    });
    canvas.addEventListener('pointermove', (event) => {
      if (!drag || event.pointerId !== drag.pointerId) return;
      const dx = event.clientX - drag.x;
      const dy = event.clientY - drag.y;
      if (drag.mode === 'rotate') {
        view.yaw += dx * 0.012;
        view.pitch = Math.max(0.08, Math.min(Math.PI / 2 - 0.08, view.pitch - dy * 0.012));
      } else if (drag.mode === 'pan') {
        view.panX += dx;
        view.panY += dy;
      } else {
        view.zoom = Math.max(0.2, Math.min(5, drag.zoom * Math.exp(-dy * 0.012)));
      }
      drag.x = event.clientX;
      drag.y = event.clientY;
      if (drag.mode === 'zoom') drag.zoom = view.zoom;
      render();
    });
    function endDrag(event) {
      if (!drag || event.pointerId !== drag.pointerId) return;
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      drag = null;
      canvas.classList.remove('isDragging');
      render();
    }
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('lostpointercapture', endDrag);
    window.addEventListener('pointerup', endDrag);
    canvas.addEventListener('wheel', (event) => {
      view.zoom = Math.max(0.2, Math.min(5, view.zoom * Math.exp(-event.deltaY * 0.0012)));
      render();
      event.preventDefault();
    }, { passive: false });
    canvas.addEventListener('dblclick', () => {
      Object.assign(view, initialView);
      render();
    });
    document.getElementById('reset').addEventListener('click', () => {
      const defaults = { part_length_mm: 150, part_width_mm: 60, part_height_mm: 7, curvature_x_enabled: true, curvature_y_enabled: true, surface_parameter_mode: 'tensile_centered_wave_count', amplitude_mm: 1.5, wave_count_x: 2.5, wave_count_y: 0.5, wavelength_x_mm: 100, wavelength_y_mm: 66.667, phase_x_pi: 1, phase_y_pi: 1, z_reference_mm: 0, inspection_enabled: false, check_x_mm: 75, check_y_mm: 30, wall_width_mm: 2, base_cell_size_mm: 10, orientation_angle_deg: 0, continuous_course_phase: 'centered', bending_span_preview_mm: 70, double_wall_overlap_enabled: true, double_wall_overlap_mm: 0.20, outer_frame_overlap_mm: 1.00, outer_frame_overlap_auto_fit: true, honeycomb_align_x: false, honeycomb_align_x_mm: 75, honeycomb_align_y: false, honeycomb_align_y_mm: 25, surface_start_layer: 2, transition_step_count: 6, transition_step_policy: 'auto_to_midplane', layer_transition: 'linear', samples_x: 49, samples_y: 49, boundary_mode: 'clip', random_seed: 0, samples: 49, resin_layer_count: 10, surfaceZScale: 5, sectionZScale: 3, previewMode: 'surface' };
      Object.entries(defaults).forEach(([id, value]) => {
        const element = document.getElementById(id);
        if (element.type === 'checkbox') element.checked = value;
        else element.value = value;
      });
      document.getElementById('align_load_line').checked = false;
      syncSurfaceParameterControls();
      syncMaterialKindButtons();
      syncTransitionStepInput({ restoreAutomatic: true });
      syncInspectionPointControls();
      syncLoadLineAlignmentControls();
      syncDoubleWallOverlapControls();
      invalidateLatticePreview();
      saveDesignerState();
      updateConformalDesignSummary();
      updateBendingFixtureSummary();
      refresh();
    });
    window.addEventListener('resize', render);
    async function initialiseDesigner() {
      restoreDesignerState();
      await restorePersistentDesignerState();
      // These legacy controls mutate manufacturing phase/orientation. The
      // current designer exposes bending lines as a visual diagnostic only.
      document.getElementById('align_load_line').checked = false;
      document.getElementById('honeycomb_align_x').checked = false;
      document.getElementById('honeycomb_align_y').checked = false;
      syncSurfaceParameterControls();
      syncMaterialKindButtons();
      syncTransitionStepInput();
      syncInspectionPointControls();
      syncLoadLineAlignmentControls();
      syncDoubleWallOverlapControls();
      updateConformalDesignSummary();
      updateBendingFixtureSummary();
      refresh();
    }
    function installSmartTooltips() {
      const pad = 12;
      const positionBubble = (wrap) => {
        const btn = wrap.querySelector('.helpTip');
        const bubble = wrap.querySelector('.tipBubble');
        if (!btn || !bubble) return;
        bubble.style.position = 'fixed';
        bubble.style.right = 'auto';
        bubble.style.bottom = 'auto';
        const btnRect = btn.getBoundingClientRect();
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const bRect = bubble.getBoundingClientRect();
        const bw = bRect.width || Math.min(350, vw - pad * 2);
        const bh = bRect.height || 220;
        let left = btnRect.right - bw;
        if (left < pad) left = btnRect.left;
        if (left + bw > vw - pad) left = vw - bw - pad;
        left = Math.max(pad, left);
        let top = btnRect.bottom + 8;
        if (top + bh > vh - pad && btnRect.top - bh - 8 >= pad) {
          top = btnRect.top - bh - 8;
        } else if (top + bh > vh - pad) {
          top = Math.max(pad, vh - bh - pad);
        }
        bubble.style.left = `${Math.round(left)}px`;
        bubble.style.top = `${Math.round(top)}px`;
      };
      document.querySelectorAll('.helpTipWrap').forEach((wrap) => {
        wrap.addEventListener('mouseenter', () => positionBubble(wrap));
        wrap.addEventListener('focusin', () => positionBubble(wrap));
      });

      const fieldTip = document.createElement('div');
      fieldTip.id = 'floatingFieldTip';
      fieldTip.className = 'floatingFieldTip';
      document.body.appendChild(fieldTip);
      let activeTarget = null;
      const showFieldTip = (target) => {
        const text = target?.getAttribute('data-tip');
        if (!text) return;
        activeTarget = target;
        fieldTip.textContent = text;
        fieldTip.classList.add('visible');
        const rect = target.getBoundingClientRect();
        const tRect = fieldTip.getBoundingClientRect();
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        let left = rect.left + (rect.width - tRect.width) * 0.5;
        left = Math.max(pad, Math.min(left, vw - tRect.width - pad));
        let top = rect.top - tRect.height - 8;
        if (top < pad) top = rect.bottom + 8;
        if (top + tRect.height > vh - pad) top = Math.max(pad, vh - tRect.height - pad);
        fieldTip.style.left = `${Math.round(left)}px`;
        fieldTip.style.top = `${Math.round(top)}px`;
      };
      const hideFieldTip = () => {
        activeTarget = null;
        fieldTip.classList.remove('visible');
      };
      document.addEventListener('mouseover', (event) => {
        const target = event.target?.closest?.('[data-tip]');
        if (target) showFieldTip(target);
        else if (activeTarget) hideFieldTip();
      });
      document.addEventListener('mouseout', (event) => {
        if (!activeTarget) return;
        const related = event.relatedTarget?.closest?.('[data-tip]');
        if (related !== activeTarget) hideFieldTip();
      });
      document.addEventListener('focusin', (event) => {
        const target = event.target?.closest?.('[data-tip]');
        if (target) showFieldTip(target);
      });
      document.addEventListener('focusout', hideFieldTip);
      window.addEventListener('scroll', hideFieldTip, { passive: true });
    }
    installSmartTooltips();
    initialiseDesigner();
  </script>
</body>
</html>'''
