"""Explicit input contract for the conformal-lattice geometry pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping


CONFORMAL_LATTICE_SPEC_V1 = "conformal_lattice_spec_v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ConformalLatticeSpec:
    """Validated, serialisable input for the independent geometry pipeline.

    ``source_surface.double_sine`` is used only when ``provider`` is
    ``double_sine``.  A ``planar`` source carries only its rectangular XY
    bounds, so portable flat-honeycomb designs do not retain any analytical
    surface parameters.  A ``triangle_mesh`` source is supplied later as an
    STL byte stream or an indexed-NPZ byte stream (``vertices`` and ``faces``);
    its SHA-256 is checked before mesh preparation.
    """

    source_surface: dict[str, object]
    parameterization: dict[str, object]
    lattice: dict[str, object]
    fill_field: dict[str, object]
    orientation_field: dict[str, object]
    layer_embedding: dict[str, object]
    part: dict[str, object]
    manufacturing: dict[str, object]
    quality_limits: dict[str, object]
    random_seed: int
    raw_config: dict[str, object]

    @property
    def source_provider(self) -> str:
        return str(self.source_surface["provider"])

    @property
    def source_sha256(self) -> str:
        return str(self.source_surface["sha256"])

    @property
    def source_file(self) -> str:
        return str(self.source_surface["source_file"])

    def metadata(self) -> dict[str, object]:
        """Return the immutable contract metadata carried into every result."""

        return {
            "format": CONFORMAL_LATTICE_SPEC_V1,
            "random_seed": self.random_seed,
            "source_surface": self.source_surface,
            "parameterization": self.parameterization,
            "lattice": self.lattice,
            "fill_field": self.fill_field,
            "orientation_field": self.orientation_field,
            "layer_embedding": self.layer_embedding,
            "part": self.part,
            "manufacturing": self.manufacturing,
            "quality_limits": self.quality_limits,
        }


def canonical_json_sha256(value: Mapping[str, object]) -> str:
    """Hash a config deterministically without relying on a file name."""

    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generated_surface_source_sha256(source_surface: Mapping[str, object]) -> str:
    """Hash a generated surface declaration without its self-referential digest."""

    value = dict(source_surface)
    value.pop("sha256", None)
    return canonical_json_sha256(value)


def double_sine_source_sha256(source_surface: Mapping[str, object]) -> str:
    """Return the reproducible source hash for a generated double-sine mesh."""

    return generated_surface_source_sha256(source_surface)


def load_conformal_lattice_spec(data: bytes | str | Mapping[str, object]) -> ConformalLatticeSpec:
    """Read and validate a ``conformal_lattice_spec_v1`` JSON document."""

    raw = _decode(data)
    if raw.get("format") != CONFORMAL_LATTICE_SPEC_V1:
        raise ValueError(f"conformal lattice format must be {CONFORMAL_LATTICE_SPEC_V1}")
    if raw.get("units") != "mm":
        raise ValueError("conformal lattice units must be mm")

    source = _object(raw, "source_surface")
    provider = source.get("provider")
    if provider not in ("double_sine", "planar", "triangle_mesh"):
        raise ValueError("source_surface.provider must be double_sine, planar, or triangle_mesh")
    if source.get("domain") != "outer_boundary_only":
        raise ValueError("source_surface.domain must be outer_boundary_only")
    if not isinstance(source.get("source_file"), str) or not source["source_file"].strip():
        raise ValueError("source_surface.source_file must be a non-empty string")
    source_hash = source.get("sha256")
    if not isinstance(source_hash, str) or not _SHA256.fullmatch(source_hash):
        raise ValueError("source_surface.sha256 must be a lowercase SHA-256 hex digest")
    if provider == "double_sine":
        _validate_double_sine_source(source)
    elif provider == "planar":
        _validate_planar_source(source)

    part = _optional_object(raw, "part")
    manufacturing = _optional_object(raw, "manufacturing")
    if part or manufacturing:
        _validate_rectangular_part(part, manufacturing)

    parameterization = _object(raw, "parameterization")
    if parameterization.get("method") != "lscm":
        raise ValueError("parameterization.method must be lscm")
    anchor_strategy = parameterization.get("anchor_strategy")
    if anchor_strategy not in ("farthest_boundary_pair", "user"):
        raise ValueError("parameterization.anchor_strategy must be farthest_boundary_pair or user")
    if parameterization.get("seam_strategy") not in ("none", "user", "auto_cut_graph"):
        raise ValueError("parameterization.seam_strategy must be none, user, or auto_cut_graph")
    if anchor_strategy == "user":
        anchors = parameterization.get("anchors")
        if not isinstance(anchors, list) or len(anchors) != 2 or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in anchors
        ) or anchors[0] == anchors[1]:
            raise ValueError("parameterization.anchors must contain two distinct non-negative vertex indices")

    lattice = _object(raw, "lattice")
    if "print_outer_contour_fiber" in lattice:
        outer_fiber = lattice["print_outer_contour_fiber"]
        if not isinstance(outer_fiber, bool):
            raise ValueError("lattice.print_outer_contour_fiber must be a boolean")
        if outer_fiber:
            raise ValueError("lattice.print_outer_contour_fiber has been removed and is no longer supported")
    if lattice.get("family") != "triangular_dual_hex":
        raise ValueError("lattice.family must be triangular_dual_hex")
    _positive(lattice.get("wall_width_mm"), "lattice.wall_width_mm")
    _positive(lattice.get("base_cell_size_mm"), "lattice.base_cell_size_mm")
    if lattice.get("boundary_mode") not in ("clip", "inset", "boundary_frame"):
        raise ValueError("lattice.boundary_mode must be clip, inset, or boundary_frame")
    _vector(lattice.get("phase_origin"), "lattice.phase_origin", length=2)
    boundary_phase_policy = lattice.get("boundary_phase_policy", "manual")
    if boundary_phase_policy not in ("manual", "auto_avoid_outer_boundary_coincidence"):
        raise ValueError(
            "lattice.boundary_phase_policy must be manual or "
            "auto_avoid_outer_boundary_coincidence"
        )
    _validate_load_line_alignment(lattice.get("load_line_alignment"), part)
    _validate_honeycomb_feature_alignment(lattice.get("honeycomb_feature_alignment"), part)
    course_phase = lattice.get("continuous_course_phase", "centered")
    if course_phase not in ("centered", "bending_zigzag_midline"):
        raise ValueError("lattice.continuous_course_phase must be centered or bending_zigzag_midline")
    if "double_wall_overlap_enabled" in lattice:
        if not isinstance(lattice["double_wall_overlap_enabled"], bool):
            raise ValueError("lattice.double_wall_overlap_enabled must be a boolean")
    if "double_wall_overlap_mm" in lattice:
        overlap_mm = _finite(lattice["double_wall_overlap_mm"], "lattice.double_wall_overlap_mm")
        if overlap_mm < 0.0 or overlap_mm >= 1.5:
            raise ValueError("lattice.double_wall_overlap_mm must be in [0, 1.5)")
    if "outer_frame_overlap_auto_fit" in lattice:
        if not isinstance(lattice["outer_frame_overlap_auto_fit"], bool):
            raise ValueError("lattice.outer_frame_overlap_auto_fit must be a boolean")
    if "outer_frame_overlap_mm" in lattice:
        outer_overlap_mm = _finite(lattice["outer_frame_overlap_mm"], "lattice.outer_frame_overlap_mm")
        if outer_overlap_mm < 0.0 or outer_overlap_mm > 1.8:
            raise ValueError("lattice.outer_frame_overlap_mm must be in [0, 1.8]")
    if "resin_staggered_seam_enabled" in lattice:
        if not isinstance(lattice["resin_staggered_seam_enabled"], bool):
            raise ValueError("lattice.resin_staggered_seam_enabled must be a boolean")
    if "resin_staggered_seam_offset_mm" in lattice:
        seam_offset = _finite(lattice["resin_staggered_seam_offset_mm"], "lattice.resin_staggered_seam_offset_mm")
        if seam_offset < 0.0 or seam_offset > 0.75:
            raise ValueError("lattice.resin_staggered_seam_offset_mm must be in [0, 0.75]")
    if "fiber_corner_smoothing_enabled" in lattice:
        if not isinstance(lattice["fiber_corner_smoothing_enabled"], bool):
            raise ValueError("lattice.fiber_corner_smoothing_enabled must be a boolean")
    if "fiber_corner_outward_offset_mm" in lattice:
        outward_offset = _finite(
            lattice["fiber_corner_outward_offset_mm"], "lattice.fiber_corner_outward_offset_mm"
        )
        if outward_offset < 0.0 or outward_offset > 0.65:
            raise ValueError("lattice.fiber_corner_outward_offset_mm must be in [0, 0.65]")
    if "fiber_corner_horizontal_outward_offset_mm" in lattice:
        h_offset = _finite(
            lattice["fiber_corner_horizontal_outward_offset_mm"],
            "lattice.fiber_corner_horizontal_outward_offset_mm",
        )
        if h_offset < 0.0 or h_offset > 0.65:
            raise ValueError("lattice.fiber_corner_horizontal_outward_offset_mm must be in [0, 0.65]")
    if "fiber_corner_diagonal_outward_offset_mm" in lattice:
        d_offset = _finite(
            lattice["fiber_corner_diagonal_outward_offset_mm"],
            "lattice.fiber_corner_diagonal_outward_offset_mm",
        )
        if d_offset < 0.0 or d_offset > 0.65:
            raise ValueError("lattice.fiber_corner_diagonal_outward_offset_mm must be in [0, 0.65]")
    dep_width_val = 1.5
    if "fiber_deposited_width_mm" in lattice:
        dep_width_val = _finite(lattice["fiber_deposited_width_mm"], "lattice.fiber_deposited_width_mm")
        if dep_width_val <= 0.1 or dep_width_val > 4.0:
            raise ValueError("lattice.fiber_deposited_width_mm must be in (0.1, 4.0]")
    if "fiber_pair_clearance_mm" in lattice:
        pair_clr = _finite(lattice["fiber_pair_clearance_mm"], "lattice.fiber_pair_clearance_mm")
        if pair_clr < 0.0 or pair_clr > 2.0:
            raise ValueError("lattice.fiber_pair_clearance_mm must be in [0, 2.0]")
    if "fiber_filament_diameter_mm" in lattice:
        fib_diam = _finite(lattice["fiber_filament_diameter_mm"], "lattice.fiber_filament_diameter_mm")
        if fib_diam <= 0.05 or fib_diam > 3.0:
            raise ValueError("lattice.fiber_filament_diameter_mm must be in (0.05, 3.0]")
    if "fiber_layer_height_mm" in lattice:
        fib_h = _finite(lattice["fiber_layer_height_mm"], "lattice.fiber_layer_height_mm")
        if fib_h < 0.0 or fib_h > 2.0:
            raise ValueError("lattice.fiber_layer_height_mm must be in [0, 2.0]")
    min_bend_r_val = 1.0
    if "fiber_corner_min_radius_mm" in lattice:
        min_bend_r_val = _finite(lattice["fiber_corner_min_radius_mm"], "lattice.fiber_corner_min_radius_mm")
        if min_bend_r_val <= 0.5 * dep_width_val or min_bend_r_val > 8.0:
            raise ValueError("lattice.fiber_corner_min_radius_mm must be in (0.5 * fiber_deposited_width_mm, 8.0]")
    if "fiber_corner_radius_mm" in lattice:
        corner_radius = _finite(lattice["fiber_corner_radius_mm"], "lattice.fiber_corner_radius_mm")
        smoothing_on = bool(lattice.get("fiber_corner_smoothing_enabled", False))
        if smoothing_on:
            if corner_radius <= 0.0 or corner_radius > 8.0:
                raise ValueError("lattice.fiber_corner_radius_mm must be in (0, 8.0] when smoothing is enabled")
            if corner_radius < min_bend_r_val - 1e-9:
                raise ValueError("lattice.fiber_corner_radius_mm must be >= lattice.fiber_corner_min_radius_mm")
        elif corner_radius < 0.0 or corner_radius > 8.0:
            raise ValueError("lattice.fiber_corner_radius_mm must be in [0, 8.0]")
    if part:
        bead_count = lattice.get("wall_bead_count")
        if not isinstance(bead_count, int) or isinstance(bead_count, bool) or bead_count < 1:
            raise ValueError("rectangular conformal designs require lattice.wall_bead_count >= 1")
        bead_width = float(manufacturing["nominal_bead_width_mm"])
        if not math.isclose(float(lattice["wall_width_mm"]), bead_count * bead_width, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("lattice.wall_width_mm must equal wall_bead_count times manufacturing.nominal_bead_width_mm")

    fill_field = _object(raw, "fill_field")
    orientation_field = _object(raw, "orientation_field")
    layer_embedding = _object(raw, "layer_embedding")
    quality_limits = _object(raw, "quality_limits")
    _validate_fiber_reinforcement(raw.get("fiber_reinforcement"))
    fill_mode = fill_field.get("mode")
    if fill_mode not in ("fixed_cell_size", "weighted_composite", "direct_target_fill_ratio"):
        raise ValueError("fill_field.mode is unsupported")
    if not isinstance(fill_field.get("drivers"), list):
        raise ValueError("fill_field.drivers must be an array")
    if fill_mode == "fixed_cell_size" and fill_field["drivers"]:
        raise ValueError("fixed_cell_size must not declare fill_field.drivers")
    if orientation_field.get("mode") not in ("global_axis", "principal_curvature", "user", "stress", "external"):
        raise ValueError("orientation_field.mode is unsupported")
    _finite(orientation_field.get("angle_deg", 0.0), "orientation_field.angle_deg")
    embedding_mode = layer_embedding.get("mode")
    if embedding_mode not in ("target_surface_normal_stack", "symmetric_shape_morphing", "planar_stack"):
        raise ValueError("layer_embedding.mode is unsupported")
    if embedding_mode == "symmetric_shape_morphing":
        if layer_embedding.get("transition") not in ("linear", "smoothstep"):
            raise ValueError("symmetric_shape_morphing requires transition=linear or smoothstep")
        start_layer = layer_embedding.get("surface_start_layer")
        if not isinstance(start_layer, int) or isinstance(start_layer, bool) or start_layer < 0:
            raise ValueError("symmetric_shape_morphing requires a non-negative integer surface_start_layer")
        transition_policy = layer_embedding.get("transition_step_policy", "auto_to_midplane")
        if transition_policy not in {"auto_to_midplane", "manual"}:
            raise ValueError(
                "symmetric_shape_morphing transition_step_policy must be auto_to_midplane or manual"
            )
        transition_steps = layer_embedding.get("transition_step_count")
        if transition_steps is not None and (
            not isinstance(transition_steps, int)
            or isinstance(transition_steps, bool)
            or transition_steps < 1
        ):
            raise ValueError("symmetric_shape_morphing transition_step_count must be an integer >= 1")
        if transition_policy == "manual" and transition_steps is None:
            raise ValueError("manual transition_step_policy requires transition_step_count")
    if provider == "planar" and embedding_mode != "planar_stack":
        raise ValueError("planar source_surface requires layer_embedding.mode=planar_stack")
    if provider != "planar" and embedding_mode == "planar_stack":
        raise ValueError("layer_embedding.mode=planar_stack requires source_surface.provider=planar")
    if provider == "planar" and part:
        bounds = tuple(float(value) for value in source["xy_bounds_mm"])
        expected_bounds = (0.0, 0.0, float(part["length_mm"]), float(part["width_mm"]))
        if bounds != expected_bounds:
            raise ValueError("planar source_surface.xy_bounds_mm must match the rectangular part")
    seed = raw.get("random_seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("random_seed must be a non-negative integer")

    return ConformalLatticeSpec(
        source_surface=dict(source),
        parameterization=dict(parameterization),
        lattice=dict(lattice),
        fill_field=dict(fill_field),
        orientation_field=dict(orientation_field),
        layer_embedding=dict(layer_embedding),
        part=dict(part),
        manufacturing=dict(manufacturing),
        quality_limits=dict(quality_limits),
        random_seed=seed,
        raw_config=raw,
    )


def _validate_fiber_reinforcement(
    value: object,
) -> None:
    """Validate the reserved layer interfaces for a future fiber planner."""

    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError("fiber_reinforcement must be an object")
    enabled = value.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("fiber_reinforcement.enabled must be a boolean")
    if enabled:
        raise ValueError(
            "fiber_reinforcement.enabled=true belongs to the retired fiber-path planner; "
            "re-export the design JSON before using the new fiber strategy"
        )
    if value.get("mode") != "reserved_future_path_v1":
        raise ValueError("fiber_reinforcement.mode must be reserved_future_path_v1 while path generation is disabled")
    if value.get("path_generation") != "disabled_pending_replacement":
        raise ValueError("fiber_reinforcement.path_generation must be disabled_pending_replacement")
    for name in ("first_after_resin_layer_physical", "last_after_resin_layer_physical"):
        item = value.get(name)
        if not isinstance(item, int) or isinstance(item, bool) or item < 1:
            raise ValueError(f"fiber_reinforcement.{name} must be an integer >= 1")
    if value["last_after_resin_layer_physical"] < value["first_after_resin_layer_physical"]:
        raise ValueError("fiber_reinforcement last layer must not precede its first layer")


def _validate_load_line_alignment(value: object, part: Mapping[str, object]) -> None:
    """Validate the optional, semantic loading-plane phase-alignment request."""

    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError("lattice.load_line_alignment must be an object")
    enabled = value.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("lattice.load_line_alignment.enabled must be a boolean")
    if not enabled:
        return
    if not part:
        raise ValueError("enabled lattice.load_line_alignment requires a rectangular part")
    if value.get("axis") != "x":
        raise ValueError("enabled lattice.load_line_alignment.axis must be x")
    if value.get("position") != "part_length_midplane":
        raise ValueError("enabled lattice.load_line_alignment.position must be part_length_midplane")
    if value.get("feature") != "wall":
        raise ValueError("enabled lattice.load_line_alignment.feature must be wall")


def _validate_honeycomb_feature_alignment(value: object, part: Mapping[str, object]) -> None:
    """Validate optional independent X/Y centre-feature phase controls."""

    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError("lattice.honeycomb_feature_alignment must be an object")
    align_x = value.get("align_x")
    align_y = value.get("align_y")
    if not isinstance(align_x, bool) or not isinstance(align_y, bool):
        raise ValueError("lattice.honeycomb_feature_alignment.align_x and align_y must be booleans")
    if value.get("x_feature") != "y_directed_wall":
        raise ValueError("lattice.honeycomb_feature_alignment.x_feature is unsupported")
    if value.get("y_feature") != "inclined_edge_zigzag_centerline":
        raise ValueError("lattice.honeycomb_feature_alignment.y_feature is unsupported")
    if value.get("scope") != "center_features_only":
        raise ValueError("lattice.honeycomb_feature_alignment.scope is unsupported")
    target_x = _finite(value.get("target_x_mm"), "lattice.honeycomb_feature_alignment.target_x_mm")
    target_y = _finite(value.get("target_y_mm"), "lattice.honeycomb_feature_alignment.target_y_mm")
    if (align_x or align_y) and not part:
        raise ValueError("enabled lattice.honeycomb_feature_alignment requires a rectangular part")
    if part:
        if not 0.0 <= target_x <= float(part["length_mm"]):
            raise ValueError("lattice.honeycomb_feature_alignment.target_x_mm must lie within the part X range")
        if not 0.0 <= target_y <= float(part["width_mm"]):
            raise ValueError("lattice.honeycomb_feature_alignment.target_y_mm must lie within the part Y range")


def _decode(data: bytes | str | Mapping[str, object]) -> dict[str, object]:
    if isinstance(data, bytes):
        value: Any = json.loads(data.decode("utf-8"))
    elif isinstance(data, str):
        value = json.loads(data)
    else:
        value = dict(data)
    if not isinstance(value, dict):
        raise ValueError("conformal lattice spec must be a JSON object")
    return value


def _object(parent: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = parent.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _optional_object(parent: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = parent.get(name)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _finite(value: object, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _vector(value: object, name: str, *, length: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must contain {length} finite numbers")
    return tuple(_finite(item, name) for item in value)


def _validate_double_sine_source(source: Mapping[str, object]) -> None:
    surface = _object(source, "double_sine")
    if surface.get("type", "double_sine_product") != "double_sine_product":
        raise ValueError("source_surface.double_sine.type must be double_sine_product")
    enabled_axes = []
    for axis in ("x", "y"):
        key = f"curvature_{axis}_enabled"
        value = surface.get(key, True)
        if not isinstance(value, bool):
            raise ValueError(f"source_surface.double_sine.{key} must be a boolean")
        enabled_axes.append(value)
    if not any(enabled_axes):
        raise ValueError("double_sine source must enable curvature on at least one axis")
    for key in ("amplitude_mm", "wavelength_x_mm", "wavelength_y_mm", "phase_x_rad", "phase_y_rad", "z_reference_mm"):
        _finite(surface.get(key), f"source_surface.double_sine.{key}")
    _positive(surface.get("wavelength_x_mm"), "source_surface.double_sine.wavelength_x_mm")
    _positive(surface.get("wavelength_y_mm"), "source_surface.double_sine.wavelength_y_mm")
    bounds = _vector(surface.get("xy_bounds_mm"), "source_surface.double_sine.xy_bounds_mm", length=4)
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("source_surface.double_sine.xy_bounds_mm must have positive dimensions")
    samples = surface.get("samples")
    if not isinstance(samples, list) or len(samples) != 2 or any(not isinstance(value, int) or value < 2 for value in samples):
        raise ValueError("source_surface.double_sine.samples must contain two integers >= 2")


def _validate_planar_source(source: Mapping[str, object]) -> None:
    if "double_sine" in source:
        raise ValueError("planar source_surface must not contain double_sine parameters")
    bounds = _vector(source.get("xy_bounds_mm"), "source_surface.xy_bounds_mm", length=4)
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("source_surface.xy_bounds_mm must have positive dimensions")


def _validate_rectangular_part(part: Mapping[str, object], manufacturing: Mapping[str, object]) -> None:
    if part.get("boundary") != "rectangle":
        raise ValueError("part.boundary must be rectangle")
    for key in ("length_mm", "width_mm", "final_height_mm"):
        _positive(part.get(key), f"part.{key}")
    _positive(manufacturing.get("layer_height_mm"), "manufacturing.layer_height_mm")
    bead_width = _positive(manufacturing.get("nominal_bead_width_mm"), "manufacturing.nominal_bead_width_mm")
    if not math.isclose(bead_width, 2.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("manufacturing.nominal_bead_width_mm must be exactly 2.0 for the configured resin nozzle")
    # Only bending specimens are supported; omission remains valid for legacy
    # zero-grip rectangular designs.
    specimen_variant = part.get("specimen_variant")
    if specimen_variant is not None and specimen_variant != "bending":
        raise ValueError("part.specimen_variant only supports bending")
    if "symmetric_grip_end_length_mm" in part:
        raise ValueError("part.symmetric_grip_end_length_mm is not supported (bending specimen only)")
    fixture = part.get("bending_fixture")
    if fixture is not None:
        if not isinstance(fixture, Mapping):
            raise ValueError("part.bending_fixture must be an object")
        span = _positive(fixture.get("span_mm"), "part.bending_fixture.span_mm")
        if span >= float(part["length_mm"]):
            raise ValueError("part.bending_fixture.span_mm must be less than part.length_mm")
        if fixture.get("mode") != "symmetric_three_point_y_lines":
            raise ValueError("part.bending_fixture.mode must be symmetric_three_point_y_lines")
