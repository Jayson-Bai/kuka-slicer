"""Rectangular, fully solid double-sine experiment using the existing Core handoff.

The design JSON supplies only geometry and a physical resin-layer count.  Resin
and fiber height/extrusion are resolved from the active Core process preset.
Neither honeycomb construction nor the PrusaSlicer fill engine participates.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import TYPE_CHECKING, Mapping

import numpy as np

from ..external_npz import ExternalSourceJob, MaterialPaths
from .contracts import _validate_double_sine_source, double_sine_source_sha256
from .path_bridge import _with_kuka_surface_orientation
from .pipeline import _embed_planar_path, _horizontal_one_stroke_zigzag
from .surface_field import height_field_from_spec

if TYPE_CHECKING:
    from external_npz_preprocessor.process_params import ProcessParams


SOLID_EXPERIMENT_FORMAT = "solid_double_sine_spec_v1"
SOLID_EXPERIMENT_MODE = "solid_zigzag_experiment_v1"
BEAD_WIDTH_MM = 2.0
# The two terminal fiber strokes are a sparse preview pass, not a dense solid
# fill: their X-direction hatches keep the 2 mm bead width but the Y pitch is
# doubled to 4 mm. Resin layers keep the dense 2 mm solid spacing.
FIBER_ZIGZAG_Y_SPACING_MM = BEAD_WIDTH_MM * 2.0
PLANAR_LAYER_COUNT = 2
FULL_CURVATURE_LAYER_COUNT = 3
# Linear interpolation of a twice-differentiable height field across a chord
# deviates by no more than max(abs(second directional derivative))*length**2/8.
_MAX_SURFACE_CHORD_ERROR_MM = 0.02
_MAX_XY_SAMPLE_STEP_MM = 1.0
_MAX_SAMPLED_PATH_POINTS = 250_000
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class SolidExperimentSpec:
    source_surface: dict[str, object]
    part: dict[str, object]
    manufacturing: dict[str, object]
    toolpath: dict[str, object]
    resin_layer_count: int

    @property
    def source_provider(self) -> str:
        return "double_sine"

    @property
    def source_sha256(self) -> str:
        return str(self.source_surface["sha256"])


def load_solid_experiment_spec(
    data: bytes | str | Mapping[str, object],
) -> SolidExperimentSpec:
    """Validate the experiment's small JSON declaration, including provenance."""

    if isinstance(data, bytes):
        raw = json.loads(data.decode("utf-8"))
    elif isinstance(data, str):
        raw = json.loads(data)
    else:
        raw = dict(data)
    if not isinstance(raw, dict):
        raise ValueError("solid double-sine experiment spec must be a JSON object")
    if raw.get("format") != SOLID_EXPERIMENT_FORMAT:
        raise ValueError(f"solid experiment format must be {SOLID_EXPERIMENT_FORMAT}")
    if raw.get("units") != "mm":
        raise ValueError("solid experiment units must be mm")

    source = _object(raw, "source_surface")
    if source.get("provider") != "double_sine" or source.get("domain") != "outer_boundary_only":
        raise ValueError("solid experiment source_surface requires a double_sine outer boundary")
    if not isinstance(source.get("source_file"), str) or not source["source_file"].strip():
        raise ValueError("solid experiment source_surface.source_file must be non-empty")
    _validate_double_sine_source(source)
    surface = _object(source, "double_sine")
    if surface.get("curvature_x_enabled") is not True or surface.get("curvature_y_enabled") is not True:
        raise ValueError("solid double-sine experiment requires both X and Y curvature enabled")
    digest = source.get("sha256")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError("source_surface.sha256 must be a lowercase SHA-256 digest")
    if digest != double_sine_source_sha256(source):
        raise ValueError("solid experiment source_surface.sha256 does not match its double-sine parameters")

    part = _object(raw, "part")
    if part.get("boundary") != "rectangle":
        raise ValueError("solid experiment part.boundary must be rectangle")
    length = _positive(part.get("length_mm"), "part.length_mm")
    width = _positive(part.get("width_mm"), "part.width_mm")
    xy_bounds = surface["xy_bounds_mm"]
    assert isinstance(xy_bounds, list)
    if any(
        not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-9)
        for actual, expected in zip(xy_bounds, (0.0, 0.0, length, width))
    ):
        raise ValueError("source_surface.double_sine.xy_bounds_mm must match the rectangular part")

    manufacturing = _object(raw, "manufacturing")
    bead = _positive(manufacturing.get("nominal_bead_width_mm"), "manufacturing.nominal_bead_width_mm")
    if not math.isclose(bead, BEAD_WIDTH_MM, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("solid experiment resin nominal_bead_width_mm must be exactly 2.0")
    toolpath = _object(raw, "toolpath")
    if toolpath.get("mode") != SOLID_EXPERIMENT_MODE:
        raise ValueError(f"solid experiment toolpath.mode must be {SOLID_EXPERIMENT_MODE}")
    count = toolpath.get("resin_layer_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < PLANAR_LAYER_COUNT + FULL_CURVATURE_LAYER_COUNT + 1:
        raise ValueError("toolpath.resin_layer_count must be an integer >= 6")
    return SolidExperimentSpec(
        source_surface=dict(source),
        part={"boundary": "rectangle", "length_mm": length, "width_mm": width},
        manufacturing={"nominal_bead_width_mm": bead},
        toolpath={"mode": SOLID_EXPERIMENT_MODE, "resin_layer_count": count},
        resin_layer_count=count,
    )


def resin_layer_alphas(resin_layer_count: int) -> np.ndarray:
    """Two flat layers, one-way smoothstep, and three final full-curvature layers."""

    if not isinstance(resin_layer_count, int) or isinstance(resin_layer_count, bool) or resin_layer_count < 6:
        raise ValueError("resin_layer_count must be an integer >= 6")
    graded_count = resin_layer_count - PLANAR_LAYER_COUNT - FULL_CURVATURE_LAYER_COUNT
    t = np.arange(1, graded_count + 1, dtype=np.float64) / (graded_count + 1)
    graded = t * t * (3.0 - 2.0 * t)
    return np.concatenate((np.zeros(PLANAR_LAYER_COUNT), graded, np.ones(FULL_CURVATURE_LAYER_COUNT)))


def build_solid_experiment_source_job(
    spec: SolidExperimentSpec, *, core_params: ProcessParams
) -> ExternalSourceJob:
    """Plan resin layers, then F on the last, then one cap resin layer, then F.

    Layer sequence: ``R×N`` (2 flat + G graded + 3 full-curvature) → ``F`` on
    layer N−1 → one extra full-curvature ``R`` on layer N → ``F`` on layer N.
    Each fiber stroke is its own F path, so Core emits one CUT per fiber.
    """

    resin_height = _positive(core_params.resin.layer_height_mm, "core.resin.layer_height_mm")
    fiber_height = _positive(core_params.fiber.layer_height_mm, "core.fiber.layer_height_mm")
    resin_e = _positive(core_params.resin.e_per_mm(), "core.resin.e_per_mm")
    fiber_e = _positive(core_params.fiber.e_per_mm(), "core.fiber.e_per_mm")
    length, width = float(spec.part["length_mm"]), float(spec.part["width_mm"])
    if length <= 2.0 * BEAD_WIDTH_MM or width <= 2.0 * BEAD_WIDTH_MM:
        raise ValueError("solid experiment rectangle is too narrow for a 2 mm perimeter and internal zigzag")

    # The existing project planner, not PrusaSlicer, owns the actual hatch and
    # its on-boundary connectors. Do not rejoin multiple returned paths: each
    # extra F path would cause another independent Core CUT.
    zigzag_xy = _horizontal_one_stroke_zigzag(
        (BEAD_WIDTH_MM, BEAD_WIDTH_MM, length - BEAD_WIDTH_MM, width - BEAD_WIDTH_MM),
        BEAD_WIDTH_MM,
    )
    fiber_zigzag_xy = _horizontal_one_stroke_zigzag(
        (BEAD_WIDTH_MM, BEAD_WIDTH_MM, length - BEAD_WIDTH_MM, width - BEAD_WIDTH_MM),
        BEAD_WIDTH_MM,
        spacing_mm=FIBER_ZIGZAG_Y_SPACING_MM,
    )
    perimeter_xy = np.asarray(
        [(0.0, 0.0), (length, 0.0), (length, width), (0.0, width), (0.0, 0.0)],
        dtype=np.float64,
    )
    surface = height_field_from_spec(spec)
    step = _sampling_step_mm(surface)
    sampled_perimeter = _sample_xy(perimeter_xy, step)
    sampled_zigzag = _sample_xy(zigzag_xy, step)
    sampled_fiber_zigzag = _sample_xy(fiber_zigzag_xy, step)

    alphas = resin_layer_alphas(spec.resin_layer_count)
    offset_min, offset_max = _height_offset_bounds(surface, length, width)
    # The same XY centreline is laid on every layer. Check the *entire*
    # analytical rectangular surface, including extrema missed by hatch lines.
    for index, alpha in enumerate(alphas):
        base_z = (index + 0.5) * resin_height
        if base_z + alpha * offset_min < -1e-9:
            raise ValueError(f"solid experiment layer {index + 1} falls below the print plane")
    for index, increment in enumerate(np.diff(alphas)):
        if resin_height + increment * offset_min <= 1e-9:
            raise ValueError(f"solid experiment resin layers {index + 1} and {index + 2} touch or invert")

    material_paths: list[MaterialPaths] = []
    resin_roles: dict[str, list[str]] = {}
    for index, alpha in enumerate(alphas):
        base_z = (index + 0.5) * resin_height
        outline_xyz, outline_normals = _embed_planar_path(sampled_perimeter, surface, float(alpha), base_z)
        infill_xyz, infill_normals = _embed_planar_path(sampled_zigzag, surface, float(alpha), base_z)
        outline = _with_kuka_surface_orientation(outline_xyz, outline_normals)
        infill = _with_kuka_surface_orientation(infill_xyz, infill_normals)
        if min(float(np.min(outline[:, 2])), float(np.min(infill[:, 2]))) < -1e-9:
            raise ValueError(f"solid experiment layer {index + 1} has a path below the print plane")
        material_paths.append(
            MaterialPaths(index, "R", [outline, infill], [_cumulative_e(outline, resin_e), _cumulative_e(infill, resin_e)])
        )
        resin_roles[str(index)] = ["conformal_outer_boundary", "solid_zigzag_x_one_stroke"]

    # First fiber rides on the last planned resin layer's surface, using a
    # sparser one-stroke zigzag (doubled Y pitch), lifted by the fiber head
    # offset along KUKA world Z (not the surface normal).
    last_alpha = float(alphas[-1])
    last_base_z = (spec.resin_layer_count - 1 + 0.5) * resin_height
    fiber1_xyz, fiber1_normals = _embed_planar_path(
        sampled_fiber_zigzag, surface, last_alpha, last_base_z
    )
    fiber1 = _with_kuka_surface_orientation(fiber1_xyz, fiber1_normals)
    fiber1[:, 2] += fiber_height
    material_paths.append(
        MaterialPaths(spec.resin_layer_count - 1, "F", [fiber1], [_cumulative_e(fiber1, fiber_e)])
    )

    # One extra full-curvature resin layer is stacked normally on top of the
    # printed stack (fiber occupies no layer index), then a second fiber stroke
    # is laid on that new resin surface with the same XY and world-Z lift.
    cover_index = spec.resin_layer_count
    cover_base_z = (cover_index + 0.5) * resin_height
    cover_outline_xyz, cover_outline_normals = _embed_planar_path(
        sampled_perimeter, surface, 1.0, cover_base_z
    )
    cover_infill_xyz, cover_infill_normals = _embed_planar_path(
        sampled_zigzag, surface, 1.0, cover_base_z
    )
    cover_outline = _with_kuka_surface_orientation(cover_outline_xyz, cover_outline_normals)
    cover_infill = _with_kuka_surface_orientation(cover_infill_xyz, cover_infill_normals)
    if min(float(np.min(cover_outline[:, 2])), float(np.min(cover_infill[:, 2]))) < -1e-9:
        raise ValueError(f"solid experiment layer {cover_index + 1} has a path below the print plane")
    material_paths.append(
        MaterialPaths(
            cover_index,
            "R",
            [cover_outline, cover_infill],
            [_cumulative_e(cover_outline, resin_e), _cumulative_e(cover_infill, resin_e)],
        )
    )
    resin_roles[str(cover_index)] = ["conformal_outer_boundary", "solid_zigzag_x_one_stroke"]

    fiber2_xyz, fiber2_normals = _embed_planar_path(
        sampled_fiber_zigzag, surface, 1.0, cover_base_z
    )
    fiber2 = _with_kuka_surface_orientation(fiber2_xyz, fiber2_normals)
    fiber2[:, 2] += fiber_height
    material_paths.append(
        MaterialPaths(cover_index, "F", [fiber2], [_cumulative_e(fiber2, fiber_e)])
    )
    return ExternalSourceJob(
        material_paths=material_paths,
        meta={
            "conformal_lattice_path_bridge": {
                "job_kind": "solid_double_sine",
                "source_surface_sha256": spec.source_sha256,
                "core_handoff": "external_layer_paths_v1 XYZABC; surface-normal orientation",
            },
            "core_processing": {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            },
            "path_roles": {
                "R": resin_roles,
                "F": {
                    str(spec.resin_layer_count - 1): ["solid_zigzag_x_one_stroke"],
                    str(spec.resin_layer_count): ["solid_zigzag_x_one_stroke"],
                },
            },
            "continuous_deposition_roles": {
                "R": ["conformal_outer_boundary", "solid_zigzag_x_one_stroke"],
                "F": ["solid_zigzag_x_one_stroke"],
            },
            "slicing": {"resolved_config": {"line_width": BEAD_WIDTH_MM}},
            "extrusion_compensation": {
                "format": "solid_experiment_arc_length_e_v1",
                "scope": "per-path cumulative E from actual 3-D arc length and active Core E/mm",
                "requires_xy_preservation": False,
            },
        },
    )


def _object(parent: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = parent.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be positive and finite")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be positive and finite") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _sampling_step_mm(surface, /) -> float:
    amplitude = abs(float(surface.amplitude_mm))
    kx = 2.0 * math.pi / float(surface.wavelength_x_mm)
    ky = 2.0 * math.pi / float(surface.wavelength_y_mm)
    curvature_bound = amplitude * (kx + ky) ** 2
    curvature_step = (
        math.sqrt(8.0 * _MAX_SURFACE_CHORD_ERROR_MM / curvature_bound)
        if math.isfinite(curvature_bound) and curvature_bound > 0.0
        else _MAX_XY_SAMPLE_STEP_MM
    )
    step = min(_MAX_XY_SAMPLE_STEP_MM, surface.wavelength_x_mm / 16.0, surface.wavelength_y_mm / 16.0, curvature_step)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("solid experiment wavelengths cannot be sampled safely")
    return step


def _sample_xy(path: np.ndarray, step: float) -> np.ndarray:
    from ..surface_mapper.sampling import _resample_one_path

    distances = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    if len(path) < 2 or not np.isfinite(path).all() or np.any(distances <= 1e-7):
        raise ValueError("solid experiment requires a finite continuous zigzag/perimeter with nonzero segments")
    estimated_points = 1 + sum(math.ceil(float(value) / step) for value in distances)
    if estimated_points > _MAX_SAMPLED_PATH_POINTS:
        raise ValueError("solid experiment path needs too many samples; increase the double-sine wavelength")
    sampled, _ = _resample_one_path(np.asarray(path, dtype=np.float64), None, step)
    return sampled


def _height_offset_bounds(surface, length: float, width: float) -> tuple[float, float]:
    x_min, x_max = _sine_range(0.0, length, surface.wavelength_x_mm, surface.phase_x_rad)
    y_min, y_max = _sine_range(0.0, width, surface.wavelength_y_mm, surface.phase_y_rad)
    products = [x * y for x in (x_min, x_max) for y in (y_min, y_max)]
    deviations = [surface.amplitude_mm * value for value in products]
    return min(deviations), max(deviations)


def _sine_range(lo: float, hi: float, wavelength: float, phase: float) -> tuple[float, float]:
    start = 2.0 * math.pi * lo / wavelength + phase
    end = 2.0 * math.pi * hi / wavelength + phase
    if not math.isfinite(end - start):
        return -1.0, 1.0
    if end - start >= 2.0 * math.pi:
        return -1.0, 1.0
    values = [math.sin(start), math.sin(end)]
    for critical in (math.pi / 2.0, 3.0 * math.pi / 2.0):
        cycle = math.ceil((start - critical) / (2.0 * math.pi))
        if critical + cycle * 2.0 * math.pi <= end:
            values.append(1.0 if critical < math.pi else -1.0)
    return min(values), max(values)


def _cumulative_e(path: np.ndarray, e_per_mm: float) -> np.ndarray:
    distance = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("solid experiment path has non-finite 3-D arc length")
    return np.concatenate(([0.0], np.cumsum(distance * e_per_mm)))
