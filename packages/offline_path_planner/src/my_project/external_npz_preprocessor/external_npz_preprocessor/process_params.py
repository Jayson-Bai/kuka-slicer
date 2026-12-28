"""Material process parameters used to derive extrusion."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from path_processing_core.fiber_corner_extrusion import (
    CornerSpeedSlowdownConfig,
    FiberCornerCompensationConfig,
)


RESIN_FIXED_BEAD_WIDTH_MM = 2.0
RESIN_FILAMENT_DIAMETER_MM = 1.75
RESIN_FILAMENT_LENGTH_PER_MM3 = 1.0 / (
    math.pi * (RESIN_FILAMENT_DIAMETER_MM / 2.0) ** 2
)


@dataclass(frozen=True)
class ResinProcessParams:
    layer_height_mm: float = 0.5
    extrusion_scale: float = 1.0
    feed_mm_s: float = 15.0
    first_layer_feed_mm_s: float = field(default=10.0, kw_only=True)
    temperature_c: float = 240.0
    fan_enabled: bool = True
    prime_length_mm: float = 21.0
    prime_speed_mm_s: float = 12.0
    retract_length_mm: float = 19.0
    retract_speed_mm_s: float = 12.0
    e_per_mm_override: float | None = None
    layer_start_prime_mm: float | None = field(default=None, kw_only=True)
    layer_end_retract_mm: float | None = field(default=None, kw_only=True)
    coast_distance_mm: float = field(default=5.0, kw_only=True)
    layer_last_coast_distance_mm: float = field(default=7.0, kw_only=True)
    # Dedicated water-soluble PVA support overrides (only affect support_pva layers;
    # ordinary resin/PLA layers keep extrusion_scale and feed_mm_s unchanged).
    pva_extrusion_scale: float = field(default=1.08, kw_only=True)
    pva_feed_mm_s: float = field(default=10.0, kw_only=True)
    pva_corner_slowdown_enabled: bool = field(default=True, kw_only=True)
    pva_corner_min_speed_ratio: float = field(default=0.35, kw_only=True)
    # Automatic dense full-layer fiber detection: when a fiber layer densely covers
    # the entire resin footprint, subsequent resin layers directly above it use
    # ``dense_fiber_extrusion_scale`` (default 0.8), while first-layer resin is
    # always preserved at the nominal extrusion scale.
    auto_dense_fiber_extrusion_enabled: bool = field(default=True, kw_only=True)
    dense_fiber_extrusion_scale: float = field(default=0.8, kw_only=True)
    dense_fiber_coverage_threshold: float = field(default=0.75, kw_only=True)
    dense_fiber_bead_width_mm: float = field(default=2.0, kw_only=True)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.coast_distance_mm)) or float(self.coast_distance_mm) < 0.0:
            raise ValueError("resin.coast_distance_mm must be finite and >= 0")
        if not math.isfinite(float(self.layer_last_coast_distance_mm)) or float(self.layer_last_coast_distance_mm) < 0.0:
            raise ValueError("resin.layer_last_coast_distance_mm must be finite and >= 0")
        for name in ("layer_start_prime_mm", "layer_end_retract_mm"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(float(value)) or float(value) < 0.0):
                raise ValueError(f"resin.{name} must be finite and >= 0, or None")
        if not math.isfinite(float(self.pva_extrusion_scale)) or float(self.pva_extrusion_scale) < 0.0:
            raise ValueError("resin.pva_extrusion_scale must be finite and >= 0")
        if not math.isfinite(float(self.pva_feed_mm_s)) or float(self.pva_feed_mm_s) <= 0.0:
            raise ValueError("resin.pva_feed_mm_s must be finite and > 0")
        ratio = float(self.pva_corner_min_speed_ratio)
        if not math.isfinite(ratio) or not (0.1 <= ratio <= 1.0):
            raise ValueError("resin.pva_corner_min_speed_ratio must be finite and in [0.1, 1.0]")
        dense_scale = float(self.dense_fiber_extrusion_scale)
        if not math.isfinite(dense_scale) or dense_scale < 0.0:
            raise ValueError("resin.dense_fiber_extrusion_scale must be finite and >= 0")
        dense_cov = float(self.dense_fiber_coverage_threshold)
        if not math.isfinite(dense_cov) or not (0.0 < dense_cov <= 1.0):
            raise ValueError("resin.dense_fiber_coverage_threshold must be finite and in (0, 1]")
        dense_w = float(self.dense_fiber_bead_width_mm)
        if not math.isfinite(dense_w) or dense_w <= 0.0:
            raise ValueError("resin.dense_fiber_bead_width_mm must be finite and > 0")

    def e_per_mm(self) -> float:
        if self.e_per_mm_override is not None:
            return float(self.e_per_mm_override)
        return (
            RESIN_FIXED_BEAD_WIDTH_MM
            * float(self.layer_height_mm)
            * float(self.extrusion_scale)
            * RESIN_FILAMENT_LENGTH_PER_MM3
        )

    def pva_e_per_mm(self) -> float:
        if self.e_per_mm_override is not None:
            return float(self.e_per_mm_override)
        return (
            RESIN_FIXED_BEAD_WIDTH_MM
            * float(self.layer_height_mm)
            * float(self.pva_extrusion_scale)
            * RESIN_FILAMENT_LENGTH_PER_MM3
        )

    def dense_fiber_e_per_mm(self) -> float:
        if self.e_per_mm_override is not None:
            return float(self.e_per_mm_override)
        return (
            RESIN_FIXED_BEAD_WIDTH_MM
            * float(self.layer_height_mm)
            * float(self.dense_fiber_extrusion_scale)
            * RESIN_FILAMENT_LENGTH_PER_MM3
        )


@dataclass(frozen=True)
class FiberProcessParams:
    layer_height_mm: float = 0.1
    extrusion_scale: float = 1.0
    feed_mm_s: float = 15.0
    first_layer_feed_mm_s: float = field(default=15.0, kw_only=True)
    temperature_c: float = 260.0
    fan_enabled: bool = True
    prime_length_mm: float = 0.0
    prime_speed_mm_s: float = 5.0
    retract_length_mm: float = 0.0
    retract_speed_mm_s: float = 5.0
    start_accel_s: float = 2.0
    corner_outer_arc_compensation_enabled: bool = field(default=False, kw_only=True)
    corner_effective_half_width_mm: float = field(default=0.5, kw_only=True)
    corner_straight_radius_mm: float = field(default=15.0, kw_only=True)
    corner_full_radius_mm: float = field(default=8.0, kw_only=True)
    corner_max_extrusion_scale: float = field(default=1.25, kw_only=True)
    corner_curvature_window_mm: float = field(default=1.5, kw_only=True)
    corner_cap_extrusion_rate: bool = field(default=True, kw_only=True)
    # Dedicated curvature-gated corner deceleration for continuous fiber paths
    # (applies to planar and curved XY/tangent corners independently of outer-arc E).
    corner_slowdown_enabled: bool = field(default=True, kw_only=True)
    corner_min_speed_ratio: float = field(default=0.35, kw_only=True)
    corner_max_tangential_accel_mm_s2: float | None = field(default=None, kw_only=True)
    corner_max_tangential_decel_mm_s2: float | None = field(default=None, kw_only=True)
    corner_max_normal_accel_mm_s2: float | None = field(default=None, kw_only=True)
    corner_max_jerk_mm_s3: float | None = field(default=None, kw_only=True)
    # Optional quarter-arc lead-in before every fiber stroke: offset outward
    # by ``lead_in_distance_mm`` and lift by ``lead_in_distance_mm``, then
    # descend along a tangent quarter-circle arc with zero extrusion at
    # ``lead_in_feed_mm_s``.
    lead_in_enabled: bool = field(default=False, kw_only=True)
    lead_in_distance_mm: float = field(default=3.0, kw_only=True)
    lead_in_feed_mm_s: float = field(default=5.0, kw_only=True)

    def __post_init__(self) -> None:
        self.corner_compensation_config()
        ratio = float(self.corner_min_speed_ratio)
        if not math.isfinite(ratio) or not (0.1 <= ratio <= 1.0):
            raise ValueError("fiber.corner_min_speed_ratio must be finite and in [0.1, 1.0]")
        self.corner_slowdown_config()
        lead_dist = float(self.lead_in_distance_mm)
        if not math.isfinite(lead_dist) or lead_dist < 0.0:
            raise ValueError("fiber.lead_in_distance_mm must be finite and >= 0")
        lead_feed = float(self.lead_in_feed_mm_s)
        if not math.isfinite(lead_feed) or lead_feed <= 0.0:
            raise ValueError("fiber.lead_in_feed_mm_s must be finite and > 0")

    def e_per_mm(self) -> float:
        # Base 1.0 means fiber feed speed equals TCP movement speed.
        return float(self.extrusion_scale)

    def corner_compensation_config(self) -> FiberCornerCompensationConfig:
        return FiberCornerCompensationConfig(
            enabled=bool(self.corner_outer_arc_compensation_enabled),
            effective_half_width_mm=float(self.corner_effective_half_width_mm),
            straight_radius_mm=float(self.corner_straight_radius_mm),
            corner_radius_mm=float(self.corner_full_radius_mm),
            max_extrusion_scale=float(self.corner_max_extrusion_scale),
            window_length_mm=float(self.corner_curvature_window_mm),
            cap_extrusion_rate=bool(self.corner_cap_extrusion_rate),
        )

    def corner_slowdown_config(self) -> CornerSpeedSlowdownConfig:
        return CornerSpeedSlowdownConfig(
            enabled=bool(self.corner_slowdown_enabled),
            min_speed_ratio=float(self.corner_min_speed_ratio),
            max_tangential_accel_mm_s2=self.corner_max_tangential_accel_mm_s2,
            max_tangential_decel_mm_s2=self.corner_max_tangential_decel_mm_s2,
            max_normal_accel_mm_s2=self.corner_max_normal_accel_mm_s2,
            max_jerk_mm_s3=self.corner_max_jerk_mm_s3,
        )


@dataclass(frozen=True)
class CoreExportParams:
    """Machine-side exporter parameters kept outside Prusa geometry settings."""

    # None keeps the existing shared head-calibration JSON as the source.
    fiber_x_print_compensation_mm: float | None = None
    fiber_y_print_compensation_mm: float | None = None
    fiber_z_print_compensation_mm: float | None = None
    resin_z_print_compensation_mm: float | None = None
    enable_extrude_wait: bool = True
    enable_travel_extrude_overlap: bool = True
    initial_tool_id: int = 2
    tool_change_safe_lift_mm: float = 20.0
    cut_lift_mm: float = 20.0
    cut_retract_ratio: float = 0.5
    cut_retract_delay_s: float = 0.5
    cut_travel_delay_s: float = 1.0
    fiber_retract_length_mm: float | None = None
    external_npz_cut_absolute_e: bool = True

    def __post_init__(self) -> None:
        ratio = float(self.cut_retract_ratio)
        if not math.isfinite(ratio) or ratio < 0.0:
            raise ValueError("export.cut_retract_ratio must be finite and >= 0")


@dataclass(frozen=True)
class ProcessParams:
    resin: ResinProcessParams = field(default_factory=ResinProcessParams)
    fiber: FiberProcessParams = field(default_factory=FiberProcessParams)
    travel_feed_mm_s: float = 20.0
    first_layer_travel_feed_mm_s: float = field(default=15.0, kw_only=True)
    default_a: float = 0.0
    default_b: float = 0.0
    default_c: float = 0.0
    start_x_mm: float = 10.0
    start_y_mm: float = 10.0
    primeline_x_mm: float = 0.0
    primeline_y_mm: float = -10.0
    primeline_length_mm: float = 100.0
    prime_settle_s: float = field(default=0.5, kw_only=True)
    dt: float = 0.004
    max_tcp_orientation_speed_deg_s: float = 25.0
    corner_angle_deg: float = 45.0
    corner_retreat_ratio: float = 0.65
    spline_max_error_mm: float = 0.1
    spline_max_angle_deg: float = 45.0
    source_merge_distance_mm: float = 0.04
    corner_retreat_max_mm: float = 0.4
    corner_blend_segments: int = 8
    density: int = 0
    degree: int = 3
    max_fit_points_per_segment: int = 20000
    export: CoreExportParams = field(default_factory=CoreExportParams)
    primeline_enabled: bool = field(default=True, kw_only=True)
    build_plate_x_mm: float = field(default=250.0, kw_only=True)
    build_plate_y_mm: float = field(default=250.0, kw_only=True)
    center_part_on_build_plate: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        first_layer_speeds = {
            "resin.first_layer_feed_mm_s": self.resin.first_layer_feed_mm_s,
            "fiber.first_layer_feed_mm_s": self.fiber.first_layer_feed_mm_s,
            "first_layer_travel_feed_mm_s": self.first_layer_travel_feed_mm_s,
        }
        for name, value in first_layer_speeds.items():
            speed = float(value)
            if not math.isfinite(speed) or speed <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")

        prime_settle_s = float(self.prime_settle_s)
        if not math.isfinite(prime_settle_s) or prime_settle_s < 0.0:
            raise ValueError("prime_settle_s must be >= 0")

        max_orientation_speed = float(self.max_tcp_orientation_speed_deg_s)
        if not math.isfinite(max_orientation_speed) or max_orientation_speed <= 0.0:
            raise ValueError("max_tcp_orientation_speed_deg_s must be finite and > 0")

        for name, value in (
            ("build_plate_x_mm", self.build_plate_x_mm),
            ("build_plate_y_mm", self.build_plate_y_mm),
        ):
            size = float(value)
            if not math.isfinite(size) or size <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")

    @property
    def effective_part_center_xy(self) -> tuple[float, float]:
        if self.center_part_on_build_plate:
            return (float(self.build_plate_x_mm) * 0.5, float(self.build_plate_y_mm) * 0.5)
        return (float(self.start_x_mm), float(self.start_y_mm))

    @property
    def default_abc(self) -> tuple[float, float, float]:
        return (
            float(self.default_a),
            float(self.default_b),
            float(self.default_c),
        )
