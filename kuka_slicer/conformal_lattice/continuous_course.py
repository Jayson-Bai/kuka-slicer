"""Analytic continuous-course planning shared by the designer and Core hand-off.

The yellow honeycomb is a pore reference, not a deposited wall graph.  This
module produces the red X-progressing centre-lines in an oversized, centre
anchored parent lattice, then clips those lines to the actual working region.
It deliberately contains no graph search, nearest-edge snapping, or synthetic
boundary connector.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from .contracts import ConformalLatticeSpec
from .layer_embedding import LayerEmbedding
from .surface_field import has_nonzero_surface_curvature, height_field_from_spec


_TOW_WIDTH_MM = 2.0
DEFAULT_DOUBLE_WALL_OVERLAP_MM = 0.20
DEFAULT_OUTER_FRAME_OVERLAP_MM = 1.00
DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM = 0.40
DEFAULT_FIBER_DEPOSITED_WIDTH_MM = 1.50
DEFAULT_FIBER_PAIR_CLEARANCE_MM = 0.10
DEFAULT_FIBER_CORNER_HORIZONTAL_OUTWARD_OFFSET_MM = 0.10
DEFAULT_FIBER_CORNER_DIAGONAL_OUTWARD_OFFSET_MM = 0.25
DEFAULT_FIBER_CORNER_OUTWARD_OFFSET_MM = DEFAULT_FIBER_CORNER_HORIZONTAL_OUTWARD_OFFSET_MM
DEFAULT_FIBER_CORNER_RADIUS_MM = 3.0
DEFAULT_FIBER_MIN_BENDING_RADIUS_MM = 1.0
_MIN_FIBER_PAIR_CENTER_SPACING_MM = DEFAULT_FIBER_DEPOSITED_WIDTH_MM + DEFAULT_FIBER_PAIR_CLEARANCE_MM
_MAX_FIBER_OUTWARD_OFFSET_MM = 0.65
_MAX_FIBER_DIAGONAL_ROTATION_DEG = 8.0
_FIBER_ARC_MAX_STEP_DEG = 4.0
_FIBER_ARC_MAX_CHORD_MM = 0.35
_FIBER_CORNER_MIN_ANGLE_DEG = 5.0
_PARENT_HALF_SPAN_MM = 150.0
_EPSILON = 1e-8
DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM = 1.5


def subdivide_polyline_xy(points_xy: np.ndarray, max_segment_length_mm: float) -> np.ndarray:
    """Subdivide 2-D polyline segments longer than ``max_segment_length_mm`` while preserving all corners."""

    xy = np.asarray(points_xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
        raise ValueError("subdivide_polyline_xy requires an Nx2 array with at least 2 points")
    limit = float(max_segment_length_mm)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("max_segment_length_mm must be positive and finite")
    chunks: list[np.ndarray] = [xy[:1]]
    for start, end in zip(xy[:-1], xy[1:]):
        length = float(np.linalg.norm(end - start))
        if length <= limit + _EPSILON:
            chunks.append(end[None, :])
            continue
        steps = max(2, int(math.ceil(length / limit)))
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[1:]
        chunks.append(start[None, :] + t[:, None] * (end - start)[None, :])
    return np.vstack(chunks)


def subdivide_polyline_xy_with_segment_scales(
    points_xy: np.ndarray,
    segment_scales: np.ndarray,
    max_segment_length_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide a 2-D polyline while propagating per-segment width scales identically."""

    xy = np.asarray(points_xy, dtype=np.float64)
    scales = np.asarray(segment_scales, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
        raise ValueError("subdivide_polyline_xy_with_segment_scales requires an Nx2 array with at least 2 points")
    if scales.ndim != 1 or len(scales) != len(xy) - 1:
        raise ValueError("segment_scales length must equal number of polyline segments")
    limit = float(max_segment_length_mm)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError("max_segment_length_mm must be positive and finite")
    chunks: list[np.ndarray] = [xy[:1]]
    out_scales: list[float] = []
    for start, end, scale in zip(xy[:-1], xy[1:], scales):
        length = float(np.linalg.norm(end - start))
        if length <= limit + _EPSILON:
            chunks.append(end[None, :])
            out_scales.append(float(scale))
            continue
        steps = max(2, int(math.ceil(length / limit)))
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[1:]
        chunks.append(start[None, :] + t[:, None] * (end - start)[None, :])
        out_scales.extend([float(scale)] * steps)
    return np.vstack(chunks), np.asarray(out_scales, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ContinuousCoursePlan:
    """Immutable planar red-course fragments before any surface embedding.

    ``paths_xy`` deliberately contains printable clipped fragments, not their
    parent courses.  A boundary graze consisting only of a diagonal tip is
    not a channel: a retained fragment must include a finite horizontal
    pore-to-pore support.  Each retained item therefore becomes one
    independent SourceJob path and receives the normal Core travel/cut
    boundary at both ends.
    """

    paths_xy: tuple[np.ndarray, ...]
    course_bounds_mm: tuple[float, float, float, float]
    pore_clip_bounds_mm: tuple[float, float, float, float]
    parent_bounds_mm: tuple[float, float, float, float]
    lattice_anchor_mm: tuple[float, float]
    edge_length_mm: float
    row_pitch_mm: float
    column_pitch_mm: float
    course_pitch_width_mm: float = _TOW_WIDTH_MM
    double_wall_overlap_enabled: bool = False
    double_wall_overlap_mm: float = 0.0
    outer_frame_overlap_auto_fit: bool = False
    outer_frame_overlap_mm: float = 0.0
    actual_outer_frame_overlap_mm: float = 0.0


def resolve_continuous_course_geometry(
    *,
    width_mm: float,
    base_edge_mm: float,
    contour_width_mm: float,
    double_wall_overlap_enabled: bool = False,
    double_wall_overlap_mm: float = DEFAULT_DOUBLE_WALL_OVERLAP_MM,
    outer_frame_overlap_auto_fit: bool = True,
    outer_frame_overlap_mm: float = DEFAULT_OUTER_FRAME_OVERLAP_MM,
    nominal_tow_width_mm: float = _TOW_WIDTH_MM,
) -> tuple[float, float, float, bool, float]:
    """Resolve effective course pitch width and cell edge for overlap strategies.

    When ``double_wall_overlap_enabled`` is False (default), returns the exact
    legacy geometry ``(nominal_tow_width_mm, base_edge_mm, 0.0, False, 0.0)``.
    When enabled, shrinks the geometric centre-to-centre pitch of paired double
    walls by ``double_wall_overlap_mm`` while keeping nominal bead width fixed
    at ``nominal_tow_width_mm``.  If ``outer_frame_overlap_auto_fit`` is also
    enabled (Golden Plan A), analytically adjusts the effective cell edge so
    the nearest integer row count interlocks cleanly with the outer contour by
    ``outer_frame_overlap_mm`` without spawning short boundary fragments.
    """

    if not double_wall_overlap_enabled:
        return nominal_tow_width_mm, float(base_edge_mm), 0.0, False, 0.0

    overlap = float(double_wall_overlap_mm)
    if not math.isfinite(overlap) or overlap < 0.0 or overlap >= nominal_tow_width_mm - 0.5:
        raise ValueError("double_wall_overlap_mm must be finite and within [0, 1.5)")
    course_pitch_width = nominal_tow_width_mm - overlap
    if not outer_frame_overlap_auto_fit:
        return course_pitch_width, float(base_edge_mm), overlap, False, 0.0

    outer_overlap = float(outer_frame_overlap_mm)
    if not math.isfinite(outer_overlap) or outer_overlap < 0.0 or outer_overlap > 1.8:
        raise ValueError("outer_frame_overlap_mm must be finite and within [0, 1.8]")
    y_target = (contour_width_mm * 0.5 + nominal_tow_width_mm * 0.5) - outer_overlap
    if y_target < 0.0 or 2.0 * y_target >= width_mm:
        raise ValueError("outer_frame_overlap_mm is incompatible with part width and wall width")
    est_row_pitch = math.sqrt(3.0) * float(base_edge_mm) + 2.0 * course_pitch_width
    target_span = width_mm - 2.0 * y_target + course_pitch_width
    n_rows = max(1, int(round(target_span / est_row_pitch)))
    while n_rows >= 1:
        target_row_pitch = target_span / n_rows
        candidate_edge = (target_row_pitch - 2.0 * course_pitch_width) / math.sqrt(3.0)
        if candidate_edge > 0.5:
            return course_pitch_width, candidate_edge, overlap, True, outer_overlap
        n_rows -= 1
    raise ValueError("part width is too small to auto-fit whole continuous-course rows with outer frame overlap")


def build_continuous_course_plan(spec: ConformalLatticeSpec) -> ContinuousCoursePlan:
    """Build the same complete-parent, clipped X courses used by the preview.

    A complete horizontal opening supplies two directed rails.  Each rail runs
    on one analytic half-pore support, so every inclined channel has one
    owner.  Clip every parent rail before testing fragment support: an
    opening outside the contour inset can still supply printable boundary
    fragments inside the working region.
    """

    if not spec.part:
        raise ValueError("continuous course planning requires the rectangular part contract")
    length = float(spec.part["length_mm"])
    width = float(spec.part["width_mm"])
    base_edge = float(spec.lattice["base_cell_size_mm"])
    contour_width = float(spec.lattice["wall_width_mm"])
    if base_edge <= 0.0 or contour_width <= 0.0:
        raise ValueError("continuous course planning requires positive cell and contour widths")

    overlap_enabled = bool(spec.lattice.get("double_wall_overlap_enabled", False))
    (
        course_pitch_width,
        edge,
        effective_overlap_mm,
        auto_fit_enabled,
        target_outer_overlap_mm,
    ) = resolve_continuous_course_geometry(
        width_mm=width,
        base_edge_mm=base_edge,
        contour_width_mm=contour_width,
        double_wall_overlap_enabled=overlap_enabled,
        double_wall_overlap_mm=float(spec.lattice.get("double_wall_overlap_mm", DEFAULT_DOUBLE_WALL_OVERLAP_MM)),
        outer_frame_overlap_auto_fit=bool(spec.lattice.get("outer_frame_overlap_auto_fit", True)),
        outer_frame_overlap_mm=float(spec.lattice.get("outer_frame_overlap_mm", DEFAULT_OUTER_FRAME_OVERLAP_MM)),
    )

    bounds = (0.0, 0.0, length, width)
    inset = contour_width * 0.5
    pore_bounds = (bounds[0] + inset, bounds[1] + inset, bounds[2] - inset, bounds[3] - inset)
    if pore_bounds[0] >= pore_bounds[2] or pore_bounds[1] >= pore_bounds[3]:
        raise ValueError("continuous course working region is consumed by contour clearance")

    anchor_x = (bounds[0] + bounds[2]) * 0.5
    anchor_y = (bounds[1] + bounds[3]) * 0.5
    # Explicit opt-in: old JSON files retain their centred phase.  A quarter
    # column shift puts the bending load line through the inclined rail
    # midpoints, not the paired horizontal rails.  Shift the parent before
    # clipping; translating already-clipped fragments would lose edge paths.
    if spec.lattice.get("continuous_course_phase", "centered") == "bending_zigzag_midline":
        anchor_x -= (3.0 * edge + 2.0 * course_pitch_width / math.sqrt(3.0)) / 4.0
    parent_bounds = (
        anchor_x - _PARENT_HALF_SPAN_MM,
        anchor_y - _PARENT_HALF_SPAN_MM,
        anchor_x + _PARENT_HALF_SPAN_MM,
        anchor_y + _PARENT_HALF_SPAN_MM,
    )
    half_height = math.sqrt(3.0) * edge * 0.5
    row_pitch = 2.0 * half_height + 2.0 * course_pitch_width
    side_port_inset_x = course_pitch_width / (2.0 * math.sqrt(3.0))
    diagonal_column_offset = edge * 1.5 + course_pitch_width / math.sqrt(3.0)
    column_pitch = 2.0 * diagonal_column_offset
    row_origin = anchor_y - row_pitch * 0.5
    column_min = math.ceil((parent_bounds[0] - edge - anchor_x) / column_pitch)
    column_max = math.floor((parent_bounds[2] + edge - anchor_x) / column_pitch)
    row_min = math.ceil((parent_bounds[1] - half_height - row_origin) / row_pitch)
    row_max = math.floor((parent_bounds[3] + half_height - row_origin) / row_pitch)

    def half_pore(row: float, side: str) -> np.ndarray:
        centre_y = row_origin + (math.floor(row) * row_pitch + (half_height + course_pitch_width if row % 1 else 0.0))
        vertical = 1.0 if side == "upper" else -1.0
        points: list[tuple[float, float]] = []
        for column in range(column_min - 1, column_max + 2):
            centre_x = anchor_x + column * column_pitch + (diagonal_column_offset if row % 1 else 0.0)
            section = (
                (centre_x - edge - side_port_inset_x, centre_y + vertical * (course_pitch_width * 0.5)),
                (centre_x - edge * 0.5 - side_port_inset_x, centre_y + vertical * (half_height + course_pitch_width * 0.5)),
                (centre_x + edge * 0.5 + side_port_inset_x, centre_y + vertical * (half_height + course_pitch_width * 0.5)),
                (centre_x + edge + side_port_inset_x, centre_y + vertical * (course_pitch_width * 0.5)),
            )
            for point in section:
                if not points or math.dist(points[-1], point) > _EPSILON:
                    points.append(point)
        return _simplify_collinear(np.asarray(points, dtype=np.float64))

    paths: list[np.ndarray] = []
    for lower_row in range(row_min, row_max):
        interleaved_row = lower_row + 0.5
        for side in ("lower", "upper"):
            fragments = _clip_polyline_to_bounds(half_pore(interleaved_row, side), bounds)
            for fragment in fragments:
                simplified = _simplify_collinear(fragment)
                # A rectangle corner can graze just the final diagonal of a
                # parent route.  That sub-millimetre tip is neither a complete
                # horizontal opening nor a usable one-tow channel.  Keep only
                # fragments containing a finite horizontal support, including
                # those supplied by parent openings outside the part.
                if _has_horizontal_channel_support(simplified):
                    paths.append(simplified)
    if not paths:
        raise ValueError("current dimensions cannot contain a printable continuous-course fragment")
    min_outer_clearance = min(
        min(float(np.min(path[:, 1])), width - float(np.max(path[:, 1])))
        for path in paths
    )
    actual_outer_overlap = (contour_width * 0.5 + _TOW_WIDTH_MM * 0.5) - min_outer_clearance
    return ContinuousCoursePlan(
        paths_xy=tuple(paths),
        course_bounds_mm=bounds,
        pore_clip_bounds_mm=pore_bounds,
        parent_bounds_mm=parent_bounds,
        lattice_anchor_mm=(anchor_x, anchor_y),
        edge_length_mm=edge,
        row_pitch_mm=row_pitch,
        column_pitch_mm=column_pitch,
        course_pitch_width_mm=course_pitch_width,
        double_wall_overlap_enabled=overlap_enabled,
        double_wall_overlap_mm=effective_overlap_mm,
        outer_frame_overlap_auto_fit=auto_fit_enabled,
        outer_frame_overlap_mm=target_outer_overlap_mm,
        actual_outer_frame_overlap_mm=actual_outer_overlap,
    )


def embed_continuous_course_plan(
    plan: ContinuousCoursePlan,
    spec: ConformalLatticeSpec,
    layer_embedding: LayerEmbedding,
    *,
    max_segment_length_mm: float | None = DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
) -> tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...]:
    """Map already-final planar courses to every physical layer once.

    Non-planar surfaces subdivide straight planar chords before Z/normal
    evaluation so every course tracks high-frequency surface curvature and
    supports spatially varying local extrusion without altering corners.
    Planar designs keep their exact unsubdivided corner vertices.
    """

    surface = height_field_from_spec(spec)
    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    base_z = np.asarray(layer_embedding.report.get("base_z_by_layer_mm"), dtype=np.float64)
    if alpha.ndim != 1 or alpha.shape != base_z.shape:
        raise ValueError("continuous course embedding is missing layer alpha/base-Z values")
    should_subdivide = (
        has_nonzero_surface_curvature(spec.source_surface)
        and max_segment_length_mm is not None
        and float(max_segment_length_mm) > 0.0
    )
    sampled_paths_xy = tuple(
        subdivide_polyline_xy(xy, float(max_segment_length_mm)) if should_subdivide else np.asarray(xy, dtype=np.float64)
        for xy in plan.paths_xy
    )
    result: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
    for value_alpha, value_base_z in zip(alpha, base_z):
        layer: list[tuple[np.ndarray, np.ndarray]] = []
        for xy in sampled_paths_xy:
            height = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
            dz_dx, dz_dy = surface.gradient(xy[:, 0], xy[:, 1])
            xyz = np.column_stack((xy, value_base_z + value_alpha * (height - surface.z_reference_mm)))
            normals = np.column_stack((-value_alpha * dz_dx, -value_alpha * dz_dy, np.ones(len(xy))))
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            layer.append((xyz, normals))
        result.append(tuple(layer))
    return tuple(result)


def _paired_internal_horizontal_wall_roles(
    plan: ContinuousCoursePlan,
) -> dict[float, str]:
    """Identify paired internal shared horizontal double walls as ``lower`` or ``upper``.

    Unpaired outer horizontal walls adjacent to the rectangular perimeter are
    deliberately excluded so outer-frame interlocking stays invariant.
    """

    y_keys: set[float] = set()
    for path in plan.paths_xy:
        arr = np.asarray(path, dtype=np.float64)
        for start, end in zip(arr[:-1], arr[1:]):
            if abs(float(end[1] - start[1])) <= 1e-5 and abs(float(end[0] - start[0])) > 1e-5:
                y_keys.add(round(float(start[1]), 5))
    ordered_y = sorted(y_keys)
    roles: dict[float, str] = {}
    target_gap = float(plan.course_pitch_width_mm)
    idx = 0
    while idx + 1 < len(ordered_y):
        y_low = ordered_y[idx]
        y_high = ordered_y[idx + 1]
        if abs((y_high - y_low) - target_gap) <= 1e-2:
            roles[y_low] = "lower"
            roles[y_high] = "upper"
            idx += 2
        else:
            idx += 1
    return roles


def build_resin_staggered_course_xy(
    plan: ContinuousCoursePlan,
    *,
    layer_index: int,
    seam_offset_mm: float = DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM,
    nominal_tow_width_mm: float = _TOW_WIDTH_MM,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Build Plan 3B odd-even staggered-seam resin paths and per-segment width scales.

    For every paired internal horizontal double wall:
    - Both centrelines shift together by ``sign * seam_offset_mm / 2`` where
      ``sign = -1`` on even-indexed (odd physical) layers and ``+1`` on
      odd-indexed (even physical) layers.
    - Lower and upper horizontal segments receive complementary width scales
      ``1 ± seam_offset_mm / nominal_tow_width_mm`` (default ``0.80`` / ``1.20``),
      keeping total double-wall width and total resin volume strictly invariant
      while alternating the internal seam position by ``2 * seam_offset_mm``.
    - Inclined walls and unpaired outer horizontal walls remain completely
      unshifted with width scale ``1.0``; corners between shifted horizontal
      walls and inclined walls slide analytically along the original inclined
      wall line so inclined centrelines never deviate.
    """

    offset = float(seam_offset_mm)
    if not math.isfinite(offset) or offset < 0.0 or offset > 0.75:
        raise ValueError("resin_staggered_seam_offset_mm must be finite and within [0, 0.75]")
    if offset <= _EPSILON:
        return tuple(
            (np.asarray(xy, dtype=np.float64).copy(), np.ones(len(xy) - 1, dtype=np.float64))
            for xy in plan.paths_xy
        )

    roles = _paired_internal_horizontal_wall_roles(plan)
    sign = -1.0 if (int(layer_index) % 2 == 0) else 1.0
    dy_shift = sign * (offset * 0.5)
    scale_lower = 1.0 + sign * (offset / float(nominal_tow_width_mm))
    scale_upper = 1.0 - sign * (offset / float(nominal_tow_width_mm))
    min_x, min_y, max_x, max_y = plan.course_bounds_mm

    def _seg_role(start: np.ndarray, end: np.ndarray) -> str:
        if abs(float(end[1] - start[1])) <= 1e-5 and abs(float(end[0] - start[0])) > 1e-5:
            y_key = round(float(start[1]), 5)
            if y_key in roles:
                return roles[y_key]
        return "fixed"

    def _intersect_diag_with_y(p0: np.ndarray, p1: np.ndarray, target_y: float) -> np.ndarray:
        dy = float(p1[1] - p0[1])
        if abs(dy) <= 1e-9:
            return np.asarray([float(p1[0]), target_y], dtype=np.float64)
        t = (target_y - float(p0[1])) / dy
        x_val = float(p0[0]) + t * float(p1[0] - p0[0])
        x_clamped = min(max(x_val, min_x), max_x)
        return np.asarray([x_clamped, target_y], dtype=np.float64)

    result: list[tuple[np.ndarray, np.ndarray]] = []
    for raw_path in plan.paths_xy:
        pts = np.asarray(raw_path, dtype=np.float64)
        n_pts = len(pts)
        seg_roles = [_seg_role(pts[i], pts[i + 1]) for i in range(n_pts - 1)]
        seg_scales = np.asarray(
            [
                scale_lower if r == "lower" else (scale_upper if r == "upper" else 1.0)
                for r in seg_roles
            ],
            dtype=np.float64,
        )
        new_pts = pts.copy()
        for idx in range(n_pts):
            if idx == 0:
                if seg_roles[0] != "fixed":
                    new_pts[0, 1] = min(max(float(pts[0, 1]) + dy_shift, min_y), max_y)
                continue
            if idx == n_pts - 1:
                if seg_roles[-1] != "fixed":
                    new_pts[-1, 1] = min(max(float(pts[-1, 1]) + dy_shift, min_y), max_y)
                continue
            prev_r = seg_roles[idx - 1]
            next_r = seg_roles[idx]
            if prev_r == "fixed" and next_r == "fixed":
                continue
            if prev_r != "fixed" and next_r != "fixed":
                new_pts[idx, 1] = min(max(float(pts[idx, 1]) + dy_shift, min_y), max_y)
                continue
            if prev_r != "fixed" and next_r == "fixed":
                target_y = min(max(float(pts[idx, 1]) + dy_shift, min_y), max_y)
                new_pts[idx] = _intersect_diag_with_y(pts[idx], pts[idx + 1], target_y)
            else:
                target_y = min(max(float(pts[idx, 1]) + dy_shift, min_y), max_y)
                new_pts[idx] = _intersect_diag_with_y(pts[idx - 1], pts[idx], target_y)
        result.append((new_pts, seg_scales))
    return tuple(result)


def embed_resin_staggered_course_plan(
    plan: ContinuousCoursePlan,
    spec: ConformalLatticeSpec,
    layer_embedding: LayerEmbedding,
    *,
    max_segment_length_mm: float | None = DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
) -> tuple[
    tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...],
    tuple[tuple[np.ndarray, ...], ...],
]:
    """Map Plan 3B odd-even staggered-seam resin courses and segment scales to every layer."""

    surface = height_field_from_spec(spec)
    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    base_z = np.asarray(layer_embedding.report.get("base_z_by_layer_mm"), dtype=np.float64)
    if alpha.ndim != 1 or alpha.shape != base_z.shape:
        raise ValueError("staggered resin course embedding is missing layer alpha/base-Z values")
    seam_offset_mm = float(
        spec.lattice.get("resin_staggered_seam_offset_mm", DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM)
    )
    should_subdivide = (
        has_nonzero_surface_curvature(spec.source_surface)
        and max_segment_length_mm is not None
        and float(max_segment_length_mm) > 0.0
    )
    courses_by_layer: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
    scales_by_layer: list[tuple[np.ndarray, ...]] = []
    for layer_idx, (value_alpha, value_base_z) in enumerate(zip(alpha, base_z)):
        layer_items = build_resin_staggered_course_xy(
            plan,
            layer_index=layer_idx,
            seam_offset_mm=seam_offset_mm,
        )
        layer_courses: list[tuple[np.ndarray, np.ndarray]] = []
        layer_scales: list[np.ndarray] = []
        for xy, seg_scales in layer_items:
            if should_subdivide:
                sampled_xy, sampled_scales = subdivide_polyline_xy_with_segment_scales(
                    xy, seg_scales, float(max_segment_length_mm)
                )
            else:
                sampled_xy = np.asarray(xy, dtype=np.float64)
                sampled_scales = np.asarray(seg_scales, dtype=np.float64)
            height = np.asarray(surface.height(sampled_xy[:, 0], sampled_xy[:, 1]), dtype=np.float64)
            dz_dx, dz_dy = surface.gradient(sampled_xy[:, 0], sampled_xy[:, 1])
            xyz = np.column_stack((sampled_xy, value_base_z + value_alpha * (height - surface.z_reference_mm)))
            normals = np.column_stack((-value_alpha * dz_dx, -value_alpha * dz_dy, np.ones(len(sampled_xy))))
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            layer_courses.append((xyz, normals))
            layer_scales.append(sampled_scales)
        courses_by_layer.append(tuple(layer_courses))
        scales_by_layer.append(tuple(layer_scales))
    return tuple(courses_by_layer), tuple(scales_by_layer)


@dataclass(frozen=True, slots=True)
class FiberSmoothedCoursePlan:
    """Planar fiber courses smoothed by outward-biased skeleton + tangent arcs (Plan A v2)."""

    paths_xy: tuple[np.ndarray, ...]
    requested_outward_offset_mm: float
    requested_horizontal_offset_mm: float
    requested_diagonal_offset_mm: float
    effective_horizontal_offset_mm: float
    effective_diagonal_offset_mm: float
    requested_corner_radius_mm: float
    min_bending_radius_mm: float
    fiber_deposited_width_mm: float
    fiber_pair_clearance_mm: float
    min_applied_radius_mm: float
    max_applied_radius_mm: float
    corner_count: int
    min_pair_center_spacing_mm: float
    required_pair_center_spacing_mm: float
    pair_spacing_feasible: bool
    nominal_corner_apex_shift_mm: float
    nominal_inner_void_clearance_mm: float
    fiber_bands_non_overlapping: bool = True
    meets_pair_clearance: bool = True
    meets_min_bending_radius: bool = True
    min_fiber_edge_support_margin_mm: float | None = None
    unsupported_fiber_area_mm2: float = 0.0
    unsupported_fiber_length_mm: float = 0.0
    even_layer_unsupported_area_mm2: float = 0.0
    odd_layer_unsupported_area_mm2: float = 0.0
    support_coverage_ratio: float = 1.0
    fiber_pair_overlap_area_mm2: float = 0.0
    pair_overlap_ratio: float = 0.0
    max_fiber_overlap_width_mm: float = 0.0
    worst_corner_position_xy: tuple[float, float] | None = None
    worst_corner_position_xyz: tuple[float, float, float] | None = None
    min_radius_violations: tuple[dict[str, object], ...] = ()
    constraint_warnings: tuple[str, ...] = ()
    spatial_curvature_diagnostics: dict[str, object] | None = None

    def to_report_dict(self) -> dict[str, object]:
        return {
            "enabled": True,
            "mode": "outward_skeleton_tangent_arc_v2",
            "requested_outward_offset_mm": float(self.requested_outward_offset_mm),
            "requested_horizontal_offset_mm": float(self.requested_horizontal_offset_mm),
            "requested_diagonal_offset_mm": float(self.requested_diagonal_offset_mm),
            "effective_horizontal_offset_mm": float(self.effective_horizontal_offset_mm),
            "effective_diagonal_offset_mm": float(self.effective_diagonal_offset_mm),
            "requested_corner_radius_mm": float(self.requested_corner_radius_mm),
            "min_bending_radius_mm": float(self.min_bending_radius_mm),
            "fiber_deposited_width_mm": float(self.fiber_deposited_width_mm),
            "fiber_pair_clearance_mm": float(self.fiber_pair_clearance_mm),
            "min_applied_radius_mm": float(self.min_applied_radius_mm),
            "max_applied_radius_mm": float(self.max_applied_radius_mm),
            "corner_count": int(self.corner_count),
            "min_pair_center_spacing_mm": float(self.min_pair_center_spacing_mm),
            "required_pair_center_spacing_mm": float(self.required_pair_center_spacing_mm),
            "pair_spacing_feasible": bool(self.pair_spacing_feasible),
            "fiber_bands_non_overlapping": bool(self.fiber_bands_non_overlapping),
            "meets_pair_clearance": bool(self.meets_pair_clearance),
            "meets_min_bending_radius": bool(self.meets_min_bending_radius),
            "nominal_corner_apex_shift_mm": float(self.nominal_corner_apex_shift_mm),
            "nominal_inner_void_clearance_mm": float(self.nominal_inner_void_clearance_mm),
            "min_fiber_edge_support_margin_mm": (
                None
                if self.min_fiber_edge_support_margin_mm is None
                else float(self.min_fiber_edge_support_margin_mm)
            ),
            "unsupported_fiber_area_mm2": float(self.unsupported_fiber_area_mm2),
            "unsupported_fiber_length_mm": float(self.unsupported_fiber_length_mm),
            "even_layer_unsupported_area_mm2": float(self.even_layer_unsupported_area_mm2),
            "odd_layer_unsupported_area_mm2": float(self.odd_layer_unsupported_area_mm2),
            "support_coverage_ratio": float(self.support_coverage_ratio),
            "fiber_pair_overlap_area_mm2": float(self.fiber_pair_overlap_area_mm2),
            "pair_overlap_ratio": float(self.pair_overlap_ratio),
            "max_fiber_overlap_width_mm": float(self.max_fiber_overlap_width_mm),
            "worst_corner_position_xy": (
                list(self.worst_corner_position_xy)
                if self.worst_corner_position_xy is not None
                else None
            ),
            "worst_corner_position_xyz": (
                list(self.worst_corner_position_xyz)
                if self.worst_corner_position_xyz is not None
                else None
            ),
            "min_radius_violation_count": len(self.min_radius_violations),
            "min_radius_violations": [dict(v) for v in self.min_radius_violations],
            "constraint_warnings": list(self.constraint_warnings),
            "spatial_curvature_diagnostics": (
                dict(self.spatial_curvature_diagnostics)
                if self.spatial_curvature_diagnostics is not None
                else None
            ),
        }


def _line_intersection_2d(
    a0: np.ndarray,
    b0: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
) -> np.ndarray | None:
    d0 = b0 - a0
    d1 = b1 - a1
    det = float(d0[0] * d1[1] - d0[1] * d1[0])
    if abs(det) <= 1e-10:
        return None
    diff = a1 - a0
    t = float(diff[0] * d1[1] - diff[1] * d1[0]) / det
    return a0 + t * d0


def _clamp_segment_endpoint_to_bounds(
    inside_anchor: np.ndarray,
    endpoint: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    min_x, min_y, max_x, max_y = bounds
    x, y = float(endpoint[0]), float(endpoint[1])
    if min_x - _EPSILON <= x <= max_x + _EPSILON and min_y - _EPSILON <= y <= max_y + _EPSILON:
        return np.asarray([min(max(x, min_x), max_x), min(max(y, min_y), max_y)], dtype=np.float64)
    clipped = _clip_segment_to_bounds(inside_anchor, endpoint, bounds)
    if clipped is not None:
        return np.asarray(clipped[1], dtype=np.float64)
    return np.asarray([min(max(x, min_x), max_x), min(max(y, min_y), max_y)], dtype=np.float64)


def _dedupe_xy_polyline(points: list[np.ndarray], tol: float = 1e-7) -> np.ndarray:
    out: list[np.ndarray] = []
    for pt in points:
        arr = np.asarray(pt, dtype=np.float64)
        if not out or float(np.linalg.norm(arr - out[-1])) > tol:
            out.append(arr)
    if len(out) < 2 and len(points) >= 2:
        return np.vstack((np.asarray(points[0], dtype=np.float64), np.asarray(points[-1], dtype=np.float64)))
    return np.vstack(out)


def resolve_fiber_corner_smoothing_params(
    spec: ConformalLatticeSpec,
    *,
    fiber_deposited_width_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
) -> dict[str, object]:
    """Single source of truth for resolving separated Plan A v2 fiber smoothing parameters."""

    lat = spec.lattice
    legacy_offset = lat.get("fiber_corner_outward_offset_mm")
    raw_h = lat.get("fiber_corner_horizontal_outward_offset_mm")
    raw_d = lat.get("fiber_corner_diagonal_outward_offset_mm")
    if raw_h is not None:
        h_off = float(raw_h)
    elif legacy_offset is not None:
        h_off = float(legacy_offset)
    else:
        h_off = DEFAULT_FIBER_CORNER_HORIZONTAL_OUTWARD_OFFSET_MM
    if raw_d is not None:
        d_off = float(raw_d)
    elif legacy_offset is not None:
        d_off = float(legacy_offset)
    else:
        d_off = DEFAULT_FIBER_CORNER_DIAGONAL_OUTWARD_OFFSET_MM

    corner_radius_mm = float(lat.get("fiber_corner_radius_mm", DEFAULT_FIBER_CORNER_RADIUS_MM))
    min_radius_mm = float(lat.get("fiber_corner_min_radius_mm", DEFAULT_FIBER_MIN_BENDING_RADIUS_MM))
    dep_w = (
        float(fiber_deposited_width_mm)
        if fiber_deposited_width_mm is not None
        else float(lat.get("fiber_deposited_width_mm", DEFAULT_FIBER_DEPOSITED_WIDTH_MM))
    )
    pair_clr = (
        float(fiber_pair_clearance_mm)
        if fiber_pair_clearance_mm is not None
        else float(lat.get("fiber_pair_clearance_mm", DEFAULT_FIBER_PAIR_CLEARANCE_MM))
    )
    nominal_tow_width = float(spec.manufacturing.get("nominal_bead_width_mm", _TOW_WIDTH_MM))
    stagger_enabled = bool(lat.get("resin_staggered_seam_enabled", False))
    stagger_offset = float(lat.get("resin_staggered_seam_offset_mm", DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM))
    part_size = (
        (float(spec.part["length_mm"]), float(spec.part["width_mm"]))
        if spec.part and "length_mm" in spec.part and "width_mm" in spec.part
        else None
    )
    outer_contour_w = float(spec.manufacturing.get("outer_contour_width_mm", 4.0))
    return {
        "horizontal_outward_offset_mm": h_off,
        "diagonal_outward_offset_mm": d_off,
        "corner_radius_mm": corner_radius_mm,
        "min_bending_radius_mm": min_radius_mm,
        "fiber_deposited_width_mm": dep_w,
        "fiber_pair_clearance_mm": pair_clr,
        "nominal_tow_width_mm": nominal_tow_width,
        "resin_staggered_seam_enabled": stagger_enabled,
        "resin_staggered_seam_offset_mm": stagger_offset,
        "part_size_mm": part_size,
        "outer_contour_width_mm": outer_contour_w,
    }


def _solve_symmetric_corner_cutbacks(
    d_star: np.ndarray,
    d_min: np.ndarray,
    skel_lens: np.ndarray,
    active_corners: np.ndarray,
) -> np.ndarray:
    """Direction-invariant convex QP allocation of tangent arc cutbacks along a skeleton.

    Solves:
        min_d  sum_i (d_i - d_star_i)^2
        s.t.   lb_i <= d_i <= ub_i
               d_k + d_{k+1} <= 0.96 * L_k   for every internal edge k joining two corners

    Uses simultaneous Nesterov-accelerated dual projected gradient ascent so every
    iterate is strictly symmetric under complete polyline reversal (zero direction bias).
    """

    m = len(d_star)
    n_segs = len(skel_lens)
    ub = np.where(active_corners, np.maximum(0.0, d_star), 0.0)
    pair_edge = np.zeros(n_segs, dtype=bool)
    edge_budget = np.zeros(n_segs, dtype=np.float64)

    for k in range(n_segs):
        seg_l = float(skel_lens[k])
        lc = k > 0 and bool(active_corners[k])
        rc = (k + 1) < (m - 1) and bool(active_corners[k + 1])
        if lc and rc:
            pair_edge[k] = True
            edge_budget[k] = 0.96 * seg_l
            ub[k] = min(ub[k], edge_budget[k])
            ub[k + 1] = min(ub[k + 1], edge_budget[k])
        elif lc:
            lead_keep = min(1.0, 0.25 * seg_l)
            b_end = max(0.0, min(0.92 * seg_l, seg_l - lead_keep))
            ub[k] = min(ub[k], b_end)
        elif rc:
            lead_keep = min(1.0, 0.25 * seg_l)
            b_end = max(0.0, min(0.92 * seg_l, seg_l - lead_keep))
            ub[k + 1] = min(ub[k + 1], b_end)

    # Protect minimum bending radius wherever pairwise edge budgets are physically feasible.
    lb = np.where(active_corners, np.minimum(ub, np.maximum(0.0, d_min)), 0.0)
    for k in range(n_segs):
        if pair_edge[k]:
            s_lb = float(lb[k] + lb[k + 1])
            if s_lb > edge_budget[k] + 1e-12 and s_lb > 1e-12:
                # Pairwise edge cannot physically host both minimum radii simultaneously;
                # relax both ends proportionally so the QP remains feasible and symmetric.
                ratio = edge_budget[k] / s_lb
                lb[k] *= ratio
                lb[k + 1] *= ratio

    if not np.any(pair_edge):
        return np.clip(d_star, lb, ub)

    # Dual variables lam[k] >= 0 for each pair edge k (0 on non-pair edges).
    # Primal map: d_i(lam) = clip(d_star_i - lam_{i-1} - lam_i, lb_i, ub_i).
    # Lipschitz constant of dual gradient is <= 4.0, so step = 0.25 guarantees convergence.
    lam = np.zeros(n_segs, dtype=np.float64)
    y_lam = np.zeros(n_segs, dtype=np.float64)
    t_fista = 1.0
    step = 0.25

    def _primal_from_dual(l_vec: np.ndarray) -> np.ndarray:
        adj_sum = np.zeros(m, dtype=np.float64)
        adj_sum[1:] += l_vec
        adj_sum[:-1] += l_vec
        return np.clip(d_star - adj_sum, lb, ub)

    for _ in range(180):
        d_cur = _primal_from_dual(y_lam)
        viol = np.where(pair_edge, d_cur[:-1] + d_cur[1:] - edge_budget, 0.0)
        lam_next = np.where(pair_edge, np.maximum(0.0, y_lam + step * viol), 0.0)
        d_check = _primal_from_dual(lam_next)
        res = np.where(pair_edge, d_check[:-1] + d_check[1:] - edge_budget, 0.0)
        max_viol = float(np.max(np.maximum(0.0, res)))
        comp_slack = float(np.max(np.abs(lam_next * res)))
        if max_viol <= 1e-11 and comp_slack <= 1e-11:
            lam = lam_next
            break
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        beta = (t_fista - 1.0) / t_next
        # Adaptive restart if momentum overshoots.
        if float(np.dot(y_lam - lam_next, lam_next - lam)) > 0.0:
            y_lam = lam_next.copy()
            t_fista = 1.0
        else:
            y_lam = np.where(pair_edge, np.maximum(0.0, lam_next + beta * (lam_next - lam)), 0.0)
            t_fista = t_next
        lam = lam_next

    d_sol = _primal_from_dual(lam)
    # Final symmetric hard feasibility guard against 1e-12 floating-point drift.
    for _ in range(8):
        excess_ratio = np.ones(m, dtype=np.float64)
        any_over = False
        for k in range(n_segs):
            if pair_edge[k]:
                tot = float(d_sol[k] + d_sol[k + 1])
                if tot > edge_budget[k] + 1e-12 and tot > 1e-12:
                    any_over = True
                    f = edge_budget[k] / tot
                    excess_ratio[k] = min(excess_ratio[k], f)
                    excess_ratio[k + 1] = min(excess_ratio[k + 1], f)
        if not any_over:
            break
        d_sol *= excess_ratio
    return np.clip(d_sol, 0.0, ub)


def evaluate_fiber_band_geometry_diagnostics(
    plan: ContinuousCoursePlan,
    fiber_paths_xy: tuple[np.ndarray, ...] | list[np.ndarray],
    *,
    fiber_deposited_width_mm: float = DEFAULT_FIBER_DEPOSITED_WIDTH_MM,
    nominal_tow_width_mm: float = _TOW_WIDTH_MM,
    resin_staggered_seam_enabled: bool = False,
    resin_staggered_seam_offset_mm: float = DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM,
    part_size_mm: tuple[float, float] | None = None,
    outer_contour_width_mm: float = 4.0,
    corner_positions_xy: list[tuple[float, float]] | None = None,
) -> dict[str, object]:
    """Evaluate full 2-D deposited fiber band support coverage and inter-band overlap.

    Models every fiber path as a flat-capped, round-joined ribbon of true width
    ``fiber_deposited_width_mm`` and compares it against the underlying resin support
    union (rounded-nozzle capsules for every infill stroke, optional 3B even/odd
    staggered seams, plus rectangular outer contour ring when ``part_size_mm`` is given).
    """

    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    half_wf = 0.5 * float(fiber_deposited_width_mm)
    valid_paths = [
        np.asarray(p, dtype=np.float64)
        for p in fiber_paths_xy
        if np.asarray(p, dtype=np.float64).ndim == 2 and len(p) >= 2
    ]
    if not valid_paths or half_wf <= 0.0:
        return {
            "min_fiber_edge_support_margin_mm": None,
            "unsupported_fiber_area_mm2": 0.0,
            "unsupported_fiber_length_mm": 0.0,
            "even_layer_unsupported_area_mm2": 0.0,
            "odd_layer_unsupported_area_mm2": 0.0,
            "support_coverage_ratio": 1.0,
            "fiber_pair_overlap_area_mm2": 0.0,
            "pair_overlap_ratio": 0.0,
            "max_fiber_overlap_width_mm": 0.0,
            "worst_corner_position_xy": None,
        }

    # 1. Build full fiber ribbon polygons and compute inter-fiber overlap area & width.
    fiber_lines = [LineString(p[:, :2]) for p in valid_paths]
    fiber_bands = [ln.buffer(half_wf, cap_style=2, join_style=1, quad_segs=8) for ln in fiber_lines]
    sum_band_area = float(sum(b.area for b in fiber_bands))
    fiber_union = unary_union(fiber_bands)
    union_band_area = float(fiber_union.area)
    pair_overlap_area = max(0.0, sum_band_area - union_band_area)
    if pair_overlap_area < 1e-8:
        pair_overlap_area = 0.0
    pair_overlap_ratio = (pair_overlap_area / sum_band_area) if sum_band_area > 1e-9 else 0.0

    max_overlap_width = 0.0
    if pair_overlap_area > 1e-6:
        bboxes = [b.bounds for b in fiber_bands]
        n_b = len(fiber_bands)
        for i in range(n_b):
            bi_minx, bi_miny, bi_maxx, bi_maxy = bboxes[i]
            for j in range(i + 1, n_b):
                bj_minx, bj_miny, bj_maxx, bj_maxy = bboxes[j]
                if bi_maxx < bj_minx or bj_maxx < bi_minx or bi_maxy < bj_miny or bj_maxy < bi_miny:
                    continue
                if not fiber_bands[i].intersects(fiber_bands[j]):
                    continue
                d_center = float(fiber_lines[i].distance(fiber_lines[j]))
                ov_w = max(0.0, float(fiber_deposited_width_mm) - d_center)
                if ov_w > max_overlap_width:
                    max_overlap_width = ov_w

    # 2. Build underlying resin support polygon(s) (even/odd layers for 3B, or base plan).
    frame_geoms: list[object] = []
    if part_size_mm is not None:
        part_l, part_w = float(part_size_mm[0]), float(part_size_mm[1])
        # Actual outer contour centerline runs on the part perimeter [0, L] x [0, W]
        # with bead width nominal_tow_width_mm (extending +/- half_tow across the edge),
        # matching _layered_outer_boundary / conformal_outer_boundary in production.
        half_tow = 0.5 * float(nominal_tow_width_mm)
        if part_l > 0.0 and part_w > 0.0 and half_tow > 0.0:
            frame_geoms.append(
                LineString(
                    [
                        (0.0, 0.0),
                        (part_l, 0.0),
                        (part_l, part_w),
                        (0.0, part_w),
                        (0.0, 0.0),
                    ]
                ).buffer(half_tow, cap_style=2, join_style=2)
            )
        half_c = 0.5 * float(outer_contour_width_mm)
        if part_l > 2.0 * half_c and part_w > 2.0 * half_c and half_c > half_tow + 1e-6:
            frame_geoms.append(
                LineString(
                    [
                        (half_c, half_c),
                        (part_l - half_c, half_c),
                        (part_l - half_c, part_w - half_c),
                        (half_c, part_w - half_c),
                        (half_c, half_c),
                    ]
                ).buffer(half_c, cap_style=2, join_style=2)
            )

    def _resin_union_from_items(items: Sequence[tuple[np.ndarray, np.ndarray]]) -> object:
        geoms = list(frame_geoms)
        for pts_r, scales_r in items:
            arr_r = np.asarray(pts_r, dtype=np.float64)
            n_segs_r = len(arr_r) - 1
            if n_segs_r <= 0:
                continue
            is_closed_r = (
                math.hypot(float(arr_r[0, 0] - arr_r[-1, 0]), float(arr_r[0, 1] - arr_r[-1, 1])) <= 1e-4
            )
            seg_vecs_r = np.diff(arr_r[:, :2], axis=0)
            seg_lens_r = np.linalg.norm(seg_vecs_r, axis=1)
            seg_units_r = np.where(
                seg_lens_r[:, None] > 1e-8,
                seg_vecs_r / np.maximum(seg_lens_r[:, None], 1e-8),
                np.array([1.0, 0.0]),
            )
            for seg_i in range(n_segs_r):
                if float(seg_lens_r[seg_i]) <= 1e-8:
                    continue
                p0, p1 = arr_r[seg_i, :2], arr_r[seg_i + 1, :2]
                half_r = 0.5 * float(nominal_tow_width_mm) * float(scales_r[seg_i])
                # Use flat-capped segment body matching gross resin length convention;
                # only interior non-collinear physical corners receive rounded joint disks.
                geoms.append(
                    LineString([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]).buffer(
                        half_r, cap_style=2, join_style=1, quad_segs=8
                    )
                )
            for v_i in range(len(arr_r)):
                if (v_i == 0 or v_i == len(arr_r) - 1) and not is_closed_r:
                    continue
                prev_s = (v_i - 1) % n_segs_r
                next_s = v_i % n_segs_r
                if float(seg_lens_r[prev_s]) <= 1e-8 or float(seg_lens_r[next_s]) <= 1e-8:
                    continue
                cos_t = float(np.clip(np.dot(seg_units_r[prev_s], seg_units_r[next_s]), -1.0, 1.0))
                if math.acos(cos_t) > 1e-3:
                    half_v = 0.5 * float(nominal_tow_width_mm) * max(float(scales_r[prev_s]), float(scales_r[next_s]))
                    geoms.append(Point(float(arr_r[v_i, 0]), float(arr_r[v_i, 1])).buffer(half_v, quad_segs=8))
        return unary_union(geoms)

    if resin_staggered_seam_enabled:
        even_items = build_resin_staggered_course_xy(
            plan, layer_index=0, seam_offset_mm=float(resin_staggered_seam_offset_mm)
        )
        odd_items = build_resin_staggered_course_xy(
            plan, layer_index=1, seam_offset_mm=float(resin_staggered_seam_offset_mm)
        )
        resin_even = _resin_union_from_items(even_items)
        resin_odd = _resin_union_from_items(odd_items)
    else:
        base_items = [
            (np.asarray(p, dtype=np.float64), np.ones(max(0, len(p) - 1), dtype=np.float64))
            for p in plan.paths_xy
        ]
        resin_even = _resin_union_from_items(base_items)
        resin_odd = resin_even

    def _eval_against_resin(resin_poly: object) -> tuple[float, float, float]:
        diff = fiber_union.difference(resin_poly)
        unsup_area = float(diff.area)
        if unsup_area > 1e-9:
            geoms = [diff] if diff.geom_type == "Polygon" else list(getattr(diff, "geoms", []))
            max_out = 0.0
            for g in geoms:
                ext = getattr(g, "exterior", None)
                if ext is None:
                    continue
                for coord in ext.coords:
                    d_out = float(resin_poly.distance(Point(coord[0], coord[1])))
                    if d_out > max_out:
                        max_out = d_out
            margin = -max_out
        else:
            margin = float(fiber_union.boundary.distance(resin_poly.boundary))
        # Estimate unsupported ribbon arc length by checking dense fiber-edge samples (0.5 mm).
        unsup_len = 0.0
        if unsup_area > 1e-6:
            from shapely import contains_xy

            for p in valid_paths:
                seg_v = np.diff(p[:, :2], axis=0)
                seg_l = np.linalg.norm(seg_v, axis=1)
                for k_s in range(len(seg_l)):
                    sl = float(seg_l[k_s])
                    if sl <= 1e-8:
                        continue
                    n_sub = max(1, int(math.ceil(sl / 0.5)))
                    t_m = (np.arange(n_sub, dtype=np.float64) + 0.5) / n_sub
                    mids = p[k_s, :2][None, :] + t_m[:, None] * seg_v[k_s][None, :]
                    u_v = seg_v[k_s] / sl
                    n_v = np.array([-u_v[1], u_v[0]], dtype=np.float64)
                    left_pts = mids + half_wf * n_v[None, :]
                    right_pts = mids - half_wf * n_v[None, :]
                    ok_l = contains_xy(resin_poly, left_pts[:, 0], left_pts[:, 1])
                    ok_r = contains_xy(resin_poly, right_pts[:, 0], right_pts[:, 1])
                    ok_c = contains_xy(resin_poly, mids[:, 0], mids[:, 1])
                    bad_cnt = int(np.sum(~(ok_l & ok_r & ok_c)))
                    if bad_cnt > 0:
                        unsup_len += sl * (bad_cnt / float(n_sub))
        return unsup_area, margin, unsup_len

    unsup_e, margin_e, len_e = _eval_against_resin(resin_even)
    if resin_staggered_seam_enabled:
        unsup_o, margin_o, len_o = _eval_against_resin(resin_odd)
    else:
        unsup_o, margin_o, len_o = unsup_e, margin_e, len_e

    worst_unsup_area = max(unsup_e, unsup_o)
    worst_margin = min(margin_e, margin_o)
    worst_unsup_len = max(len_e, len_o)
    support_cov_ratio = (
        max(0.0, min(1.0, (union_band_area - worst_unsup_area) / union_band_area))
        if union_band_area > 1e-9
        else 1.0
    )

    worst_corner_xy: tuple[float, float] | None = None
    if corner_positions_xy:
        worst_resin = resin_even if margin_e <= margin_o else resin_odd
        resin_boundary = worst_resin.boundary
        best_score = float("inf")
        for cx, cy in corner_positions_xy:
            pt = Point(cx, cy)
            d_b = float(pt.distance(resin_boundary))
            signed_center_d = d_b if worst_resin.contains(pt) else -d_b
            edge_m = signed_center_d - half_wf
            if edge_m < best_score:
                best_score = edge_m
                worst_corner_xy = (float(cx), float(cy))

    return {
        "min_fiber_edge_support_margin_mm": float(worst_margin),
        "unsupported_fiber_area_mm2": float(worst_unsup_area),
        "unsupported_fiber_length_mm": float(worst_unsup_len),
        "even_layer_unsupported_area_mm2": float(unsup_e),
        "odd_layer_unsupported_area_mm2": float(unsup_o),
        "support_coverage_ratio": float(support_cov_ratio),
        "fiber_pair_overlap_area_mm2": float(pair_overlap_area),
        "pair_overlap_ratio": float(pair_overlap_ratio),
        "max_fiber_overlap_width_mm": float(max_overlap_width),
        "worst_corner_position_xy": worst_corner_xy,
    }


def build_fiber_smoothed_course_plan(
    plan: ContinuousCoursePlan,
    *,
    outward_offset_mm: float | None = None,
    horizontal_outward_offset_mm: float | None = None,
    diagonal_outward_offset_mm: float | None = None,
    corner_radius_mm: float = DEFAULT_FIBER_CORNER_RADIUS_MM,
    min_bending_radius_mm: float = DEFAULT_FIBER_MIN_BENDING_RADIUS_MM,
    fiber_deposited_width_mm: float = DEFAULT_FIBER_DEPOSITED_WIDTH_MM,
    fiber_pair_clearance_mm: float = DEFAULT_FIBER_PAIR_CLEARANCE_MM,
    nominal_tow_width_mm: float = _TOW_WIDTH_MM,
    resin_staggered_seam_enabled: bool = False,
    resin_staggered_seam_offset_mm: float = DEFAULT_RESIN_STAGGERED_SEAM_OFFSET_MM,
    part_size_mm: tuple[float, float] | None = None,
    outer_contour_width_mm: float = 4.0,
    strict_min_radius: bool = False,
    strict_pair_spacing: bool = False,
    compute_band_diagnostics: bool = True,
) -> FiberSmoothedCoursePlan:
    """Build Plan A v2 outward-biased, tangent-arc smoothed 2-D fiber courses.

    Improvements over v1:
    - Decouples horizontal outward offset ``h_h`` (bounded by true deposited fiber
      ribbon width ``W_F`` plus manufacturing clearance ``g_F`` so paired double-wall
      fibers maintain ``d_F >= W_F + g_F``) from diagonal outward offset ``h_d``
      (bounded by single-wall resin support and diagonal tilt limit).
    - Allocates adjacent corner tangent cutbacks via a direction-invariant convex QP
      (exact reversal symmetry, zero traversal-order bias).
    - Enforces a physical minimum bending radius ``R_min > W_F / 2`` and prohibits
      ``corner_radius_mm <= 0`` when smoothing is enabled, reporting exact coordinates
      for any boundary-truncated corner that cannot satisfy ``R_min``.
    - Evaluates full 2-D deposited fiber-band support margin and pair overlap against
      underlying resin (including 3B staggered seams and outer contour).
    """

    req_h = (
        float(horizontal_outward_offset_mm)
        if horizontal_outward_offset_mm is not None
        else (
            float(outward_offset_mm)
            if outward_offset_mm is not None
            else DEFAULT_FIBER_CORNER_HORIZONTAL_OUTWARD_OFFSET_MM
        )
    )
    req_d = (
        float(diagonal_outward_offset_mm)
        if diagonal_outward_offset_mm is not None
        else (
            float(outward_offset_mm)
            if outward_offset_mm is not None
            else DEFAULT_FIBER_CORNER_DIAGONAL_OUTWARD_OFFSET_MM
        )
    )
    req_offset = float(outward_offset_mm) if outward_offset_mm is not None else req_h
    req_radius = float(corner_radius_mm)
    min_bend_r = float(min_bending_radius_mm)
    dep_width = float(fiber_deposited_width_mm)
    pair_clearance = float(fiber_pair_clearance_mm)
    tow_width = float(nominal_tow_width_mm)

    if not math.isfinite(req_h) or req_h < 0.0 or req_h > _MAX_FIBER_OUTWARD_OFFSET_MM + 1e-12:
        raise ValueError(
            f"fiber_corner_horizontal_outward_offset_mm must be finite and within [0, {_MAX_FIBER_OUTWARD_OFFSET_MM}]"
        )
    if not math.isfinite(req_d) or req_d < 0.0 or req_d > _MAX_FIBER_OUTWARD_OFFSET_MM + 1e-12:
        raise ValueError(
            f"fiber_corner_diagonal_outward_offset_mm must be finite and within [0, {_MAX_FIBER_OUTWARD_OFFSET_MM}]"
        )
    if not math.isfinite(dep_width) or dep_width <= 0.0:
        raise ValueError("fiber_deposited_width_mm must be positive and finite")
    if not math.isfinite(pair_clearance) or pair_clearance < 0.0:
        raise ValueError("fiber_pair_clearance_mm must be finite and >= 0")
    if not math.isfinite(min_bend_r) or min_bend_r <= 0.5 * dep_width:
        raise ValueError(
            f"fiber_corner_min_radius_mm ({min_bend_r}) must be finite and strictly greater than half fiber width ({0.5 * dep_width})"
        )
    if not math.isfinite(req_radius) or req_radius <= 0.0 or req_radius > 8.0 + 1e-12:
        raise ValueError("fiber_corner_radius_mm must be finite and within (0, 8.0] when smoothing is enabled")
    if req_radius < min_bend_r - 1e-9:
        raise ValueError(
            f"fiber_corner_radius_mm ({req_radius}) must be >= fiber_corner_min_radius_mm ({min_bend_r})"
        )
    if not math.isfinite(tow_width) or tow_width <= 0.0:
        raise ValueError("nominal_tow_width_mm must be positive and finite")

    constraint_warnings: list[str] = []
    resin_half_w = 0.5 * tow_width
    required_pair_spacing = dep_width + pair_clearance
    pitch_w = float(plan.course_pitch_width_mm)
    pair_spacing_feasible = pitch_w >= dep_width - 1e-9
    if not pair_spacing_feasible:
        msg = (
            f"双壁原始中心距 {pitch_w:.3f} mm 小于实际压扁纤维宽度 {dep_width:.3f} mm，"
            f"无法通过调整外偏量消除双壁纤维带重叠（请减小 double_wall_overlap_mm）"
        )
        constraint_warnings.append(msg)
        if strict_pair_spacing:
            raise ValueError(msg)
    elif pitch_w < required_pair_spacing - 1e-9:
        constraint_warnings.append(
            f"双壁原始中心距 {pitch_w:.3f} mm 小于目标无重叠间距 {required_pair_spacing:.3f} mm"
            f"（W_F={dep_width:.2f} + clearance={pair_clearance:.2f}），水平外偏已自动限幅为 0.000 mm"
        )

    max_pair_h = max(0.0, 0.5 * (pitch_w - required_pair_spacing))
    max_resin_h = max(0.0, min(_MAX_FIBER_OUTWARD_OFFSET_MM, resin_half_w - 0.35))
    h_horiz_eff = min(req_h, max_pair_h, max_resin_h)
    max_diag_rot_h = 0.5 * float(plan.edge_length_mm) * math.tan(math.radians(_MAX_FIBER_DIAGONAL_ROTATION_DEG))
    h_diag_eff = min(req_d, max_resin_h, max_diag_rot_h)

    min_x, min_y, max_x, max_y = plan.course_bounds_mm
    bounds = plan.course_bounds_mm
    paired_roles = _paired_internal_horizontal_wall_roles(plan)
    border_margin_y = 0.35
    min_corner_rad = math.radians(_FIBER_CORNER_MIN_ANGLE_DEG)

    smoothed_paths: list[np.ndarray] = []
    applied_radii: list[float] = []
    apex_shifts: list[float] = []
    corner_positions_xy: list[tuple[float, float]] = []
    min_radius_violations: list[dict[str, object]] = []

    for path_idx, raw_path in enumerate(plan.paths_xy):
        pts = _dedupe_xy_polyline(list(np.asarray(raw_path, dtype=np.float64)), tol=1e-7)
        m = len(pts)
        if m < 3:
            smoothed_paths.append(pts.copy())
            continue

        # 1. Classify corners and outward bisectors on the raw centerline.
        n_segs = m - 1
        seg_vecs = np.diff(pts, axis=0)
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        seg_units = seg_vecs / np.maximum(seg_lens[:, None], 1e-12)
        seg_normals = np.column_stack((-seg_units[:, 1], seg_units[:, 0]))

        raw_b_out: list[np.ndarray | None] = [None] * m
        is_corner = [False] * m
        for i in range(1, m - 1):
            u_prev = seg_units[i - 1]
            u_next = seg_units[i]
            cos_turn = float(np.clip(np.dot(u_prev, u_next), -1.0, 1.0))
            turn_rad = math.acos(cos_turn)
            if turn_rad < min_corner_rad:
                continue
            b_vec = u_prev - u_next
            b_len = float(np.linalg.norm(b_vec))
            if b_len <= 1e-9:
                continue
            raw_b_out[i] = b_vec / b_len
            is_corner[i] = True

        if not any(is_corner):
            smoothed_paths.append(pts.copy())
            continue

        # 2. Build outward-biased supporting lines for each segment (direction-invariant).
        line_a: list[np.ndarray] = []
        line_b: list[np.ndarray] = []
        for k in range(n_segs):
            p0 = pts[k]
            p1 = pts[k + 1]
            n_k = seg_normals[k]
            seg_len = float(seg_lens[k])
            is_horiz = abs(float(seg_units[k, 1])) <= 1e-4

            s0: float | None = None
            s1: float | None = None
            if is_corner[k] and raw_b_out[k] is not None:
                s0 = 1.0 if float(np.dot(n_k, raw_b_out[k])) >= 0.0 else -1.0
            if is_corner[k + 1] and raw_b_out[k + 1] is not None:
                s1 = 1.0 if float(np.dot(n_k, raw_b_out[k + 1])) >= 0.0 else -1.0

            if is_horiz:
                s_h = s0 if s0 is not None else (s1 if s1 is not None else 0.0)
                if s_h == 0.0 or h_horiz_eff <= 1e-9:
                    line_a.append(p0.copy())
                    line_b.append(p1.copy())
                else:
                    shift_vec = s_h * n_k
                    y_key = round(float(p0[1]), 5)
                    seg_h = h_horiz_eff
                    if y_key not in paired_roles:
                        if shift_vec[1] < 0.0:
                            seg_h = min(seg_h, max(0.0, float(p0[1]) - (min_y + border_margin_y)))
                        elif shift_vec[1] > 0.0:
                            seg_h = min(seg_h, max(0.0, (max_y - border_margin_y) - float(p0[1])))
                    line_a.append(p0 + seg_h * shift_vec)
                    line_b.append(p1 + seg_h * shift_vec)
            else:
                if h_diag_eff <= 1e-9 or (s0 is None and s1 is None):
                    line_a.append(p0.copy())
                    line_b.append(p1.copy())
                elif s0 is not None and s1 is not None:
                    scale = min(1.0, seg_len / max(float(plan.edge_length_mm), 1e-6))
                    off = h_diag_eff * scale
                    line_a.append(p0 + (s0 * off) * n_k)
                    line_b.append(p1 + (s1 * off) * n_k)
                elif s0 is not None:
                    scale = min(1.0, seg_len / max(0.5 * float(plan.edge_length_mm), 1e-6))
                    line_a.append(p0 + (s0 * h_diag_eff * scale) * n_k)
                    line_b.append(p1.copy())
                else:
                    assert s1 is not None
                    scale = min(1.0, seg_len / max(0.5 * float(plan.edge_length_mm), 1e-6))
                    line_a.append(p0.copy())
                    line_b.append(p1 + (s1 * h_diag_eff * scale) * n_k)

        # 3. Intersect adjacent supporting lines to form the outward-biased skeleton Q.
        skel = [pts[i].copy() for i in range(m)]
        max_vertex_shift = max(0.25, 2.5 * max(h_horiz_eff, h_diag_eff) + 0.2)
        for i in range(1, m - 1):
            if not is_corner[i]:
                skel[i] = 0.5 * (line_b[i - 1] + line_a[i])
                continue
            inter = _line_intersection_2d(line_a[i - 1], line_b[i - 1], line_a[i], line_b[i])
            if inter is not None and float(np.linalg.norm(inter - pts[i])) <= max_vertex_shift:
                if min_x - _EPSILON <= float(inter[0]) <= max_x + _EPSILON and min_y - _EPSILON <= float(inter[1]) <= max_y + _EPSILON:
                    skel[i] = np.asarray(
                        [min(max(float(inter[0]), min_x), max_x), min(max(float(inter[1]), min_y), max_y)],
                        dtype=np.float64,
                    )
        skel[0] = _clamp_segment_endpoint_to_bounds(skel[1], line_a[0], bounds)
        skel[-1] = _clamp_segment_endpoint_to_bounds(skel[-2], line_b[-1], bounds)

        # Verify no segment reversed relative to the original direction.
        reversed_any = False
        for k in range(n_segs):
            if float(np.dot(skel[k + 1] - skel[k], seg_units[k])) <= 1e-5:
                reversed_any = True
                break
        if reversed_any:
            skel = [pts[i].copy() for i in range(m)]

        # 4. Direction-invariant symmetric QP allocation of tangent cutbacks.
        skel_arr = np.vstack(skel)
        skel_vecs = np.diff(skel_arr, axis=0)
        skel_lens = np.linalg.norm(skel_vecs, axis=1)
        skel_units = skel_vecs / np.maximum(skel_lens[:, None], 1e-12)

        d_star = np.zeros(m, dtype=np.float64)
        d_min_arr = np.zeros(m, dtype=np.float64)
        turn_rads = np.zeros(m, dtype=np.float64)
        active_corners = np.zeros(m, dtype=bool)
        for i in range(1, m - 1):
            if not is_corner[i]:
                continue
            cos_a = float(np.clip(np.dot(skel_units[i - 1], skel_units[i]), -1.0, 1.0))
            alpha = math.acos(cos_a)
            if alpha < min_corner_rad or alpha > math.pi - 1e-4:
                continue
            tan_half = math.tan(0.5 * alpha)
            turn_rads[i] = alpha
            d_star[i] = req_radius * tan_half
            d_min_arr[i] = min_bend_r * tan_half
            active_corners[i] = True

        cutbacks = _solve_symmetric_corner_cutbacks(d_star, d_min_arr, skel_lens, active_corners)

        out_pts: list[np.ndarray] = [skel_arr[0].copy()]
        for i in range(1, m - 1):
            cut = float(cutbacks[i])
            alpha = float(turn_rads[i])
            if not active_corners[i]:
                out_pts.append(skel_arr[i].copy())
                if is_corner[i] and raw_b_out[i] is not None:
                    apex_shifts.append(float(np.dot(skel_arr[i] - pts[i], raw_b_out[i])))
                continue

            if cut <= 1e-6 or alpha < min_corner_rad:
                out_pts.append(skel_arr[i].copy())
                min_radius_violations.append(
                    {
                        "path_index": path_idx,
                        "corner_index": i,
                        "xy_mm": [float(skel_arr[i, 0]), float(skel_arr[i, 1])],
                        "actual_radius_mm": 0.0,
                        "min_required_radius_mm": min_bend_r,
                        "adjacent_edge_lengths_mm": [float(skel_lens[i - 1]), float(skel_lens[i])],
                        "reason": "相邻骨架边过短，无法生成有效相切圆弧",
                    }
                )
                continue

            u_prev = skel_units[i - 1]
            u_next = skel_units[i]
            radius = cut / math.tan(0.5 * alpha)
            t_in = skel_arr[i] - cut * u_prev
            t_out = skel_arr[i] + cut * u_next
            b_in = -u_prev + u_next
            b_in_len = float(np.linalg.norm(b_in))
            if b_in_len <= 1e-9 or radius <= 1e-6:
                out_pts.append(skel_arr[i].copy())
                continue
            b_in_u = b_in / b_in_len
            center = skel_arr[i] + (radius / math.cos(0.5 * alpha)) * b_in_u
            start_ang = math.atan2(float(t_in[1] - center[1]), float(t_in[0] - center[0]))
            end_ang = math.atan2(float(t_out[1] - center[1]), float(t_out[0] - center[0]))
            delta = (end_ang - start_ang + math.pi) % (2.0 * math.pi) - math.pi

            arc_len = abs(delta) * radius
            steps_by_deg = int(math.ceil(math.degrees(abs(delta)) / _FIBER_ARC_MAX_STEP_DEG))
            steps_by_chord = int(math.ceil(arc_len / _FIBER_ARC_MAX_CHORD_MM))
            steps = max(6, steps_by_deg, steps_by_chord)

            for step in range(steps + 1):
                frac = step / steps
                ang = start_ang + delta * frac
                pt = np.asarray(
                    [center[0] + radius * math.cos(ang), center[1] + radius * math.sin(ang)],
                    dtype=np.float64,
                )
                pt[0] = min(max(float(pt[0]), min_x), max_x)
                pt[1] = min(max(float(pt[1]), min_y), max_y)
                out_pts.append(pt)

            applied_radii.append(radius)
            mid_ang = start_ang + 0.5 * delta
            apex_pt = np.asarray(
                [center[0] + radius * math.cos(mid_ang), center[1] + radius * math.sin(mid_ang)],
                dtype=np.float64,
            )
            corner_positions_xy.append((float(apex_pt[0]), float(apex_pt[1])))
            if raw_b_out[i] is not None:
                apex_shifts.append(float(np.dot(apex_pt - pts[i], raw_b_out[i])))
            if radius < min_bend_r - 1e-5:
                min_radius_violations.append(
                    {
                        "path_index": path_idx,
                        "corner_index": i,
                        "xy_mm": [float(apex_pt[0]), float(apex_pt[1])],
                        "actual_radius_mm": float(radius),
                        "min_required_radius_mm": min_bend_r,
                        "adjacent_edge_lengths_mm": [float(skel_lens[i - 1]), float(skel_lens[i])],
                        "reason": (
                            f"受相邻短边({min(float(skel_lens[i - 1]), float(skel_lens[i])):.2f} mm)截断限制，"
                            f"实际半径 {radius:.3f} mm < 最小弯曲半径 {min_bend_r:.2f} mm"
                        ),
                    }
                )

        out_pts.append(skel_arr[-1].copy())
        smoothed_paths.append(_dedupe_xy_polyline(out_pts, tol=1e-7))

    if min_radius_violations:
        v0 = min_radius_violations[0]
        msg = (
            f"检测到 {len(min_radius_violations)} 个拐角小于最小弯曲半径 {min_bend_r:.2f} mm，"
            f"最严重位置 ({v0['xy_mm'][0]:.2f}, {v0['xy_mm'][1]:.2f}) mm "
            f"实际半径 {float(v0['actual_radius_mm']):.3f} mm"
        )
        constraint_warnings.append(msg)
        if strict_min_radius:
            raise ValueError(msg)

    min_r = float(min(applied_radii)) if applied_radii else 0.0
    max_r = float(max(applied_radii)) if applied_radii else 0.0
    nominal_apex_shift = float(np.median(apex_shifts)) if apex_shifts else 0.0
    nominal_inner_clearance = max(0.0, resin_half_w + nominal_apex_shift)
    min_pair_spacing = max(0.0, pitch_w - 2.0 * h_horiz_eff)

    diag: dict[str, object] = {}
    if compute_band_diagnostics:
        diag = evaluate_fiber_band_geometry_diagnostics(
            plan,
            smoothed_paths,
            fiber_deposited_width_mm=dep_width,
            nominal_tow_width_mm=tow_width,
            resin_staggered_seam_enabled=bool(resin_staggered_seam_enabled),
            resin_staggered_seam_offset_mm=float(resin_staggered_seam_offset_mm),
            part_size_mm=part_size_mm,
            outer_contour_width_mm=float(outer_contour_width_mm),
            corner_positions_xy=corner_positions_xy,
        )

    bands_non_overlapping = (
        pair_spacing_feasible
        and min_pair_spacing >= dep_width - 1e-6
        and float(diag.get("fiber_pair_overlap_area_mm2", 0.0)) <= 1e-6
    )
    meets_clearance = (
        min_pair_spacing >= required_pair_spacing - 1e-6
        and bands_non_overlapping
    )
    meets_min_r = len(min_radius_violations) == 0

    return FiberSmoothedCoursePlan(
        paths_xy=tuple(smoothed_paths),
        requested_outward_offset_mm=req_offset,
        requested_horizontal_offset_mm=req_h,
        requested_diagonal_offset_mm=req_d,
        effective_horizontal_offset_mm=h_horiz_eff,
        effective_diagonal_offset_mm=h_diag_eff,
        requested_corner_radius_mm=req_radius,
        min_bending_radius_mm=min_bend_r,
        fiber_deposited_width_mm=dep_width,
        fiber_pair_clearance_mm=pair_clearance,
        min_applied_radius_mm=min_r,
        max_applied_radius_mm=max_r,
        corner_count=len(applied_radii),
        min_pair_center_spacing_mm=min_pair_spacing,
        required_pair_center_spacing_mm=required_pair_spacing,
        pair_spacing_feasible=pair_spacing_feasible,
        nominal_corner_apex_shift_mm=nominal_apex_shift,
        nominal_inner_void_clearance_mm=nominal_inner_clearance,
        fiber_bands_non_overlapping=bands_non_overlapping,
        meets_pair_clearance=meets_clearance,
        meets_min_bending_radius=meets_min_r,
        min_fiber_edge_support_margin_mm=diag.get("min_fiber_edge_support_margin_mm"),  # type: ignore[arg-type]
        unsupported_fiber_area_mm2=float(diag.get("unsupported_fiber_area_mm2", 0.0)),
        unsupported_fiber_length_mm=float(diag.get("unsupported_fiber_length_mm", 0.0)),
        even_layer_unsupported_area_mm2=float(diag.get("even_layer_unsupported_area_mm2", 0.0)),
        odd_layer_unsupported_area_mm2=float(diag.get("odd_layer_unsupported_area_mm2", 0.0)),
        support_coverage_ratio=float(diag.get("support_coverage_ratio", 1.0)),
        fiber_pair_overlap_area_mm2=float(diag.get("fiber_pair_overlap_area_mm2", 0.0)),
        pair_overlap_ratio=float(diag.get("pair_overlap_ratio", 0.0)),
        max_fiber_overlap_width_mm=float(diag.get("max_fiber_overlap_width_mm", 0.0)),
        worst_corner_position_xy=diag.get("worst_corner_position_xy"),  # type: ignore[arg-type]
        min_radius_violations=tuple(min_radius_violations),
        constraint_warnings=tuple(constraint_warnings),
    )


def compute_3d_fiber_curvature_diagnostics(
    embedded_layers: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]],
    *,
    fiber_layer_height_mm: float = 0.0,
    min_xy_radius_mm: float = 0.0,
    min_bending_radius_mm: float = DEFAULT_FIBER_MIN_BENDING_RADIUS_MM,
    window_length_mm: float = 2.0,
) -> dict[str, object]:
    """Compute arc-length-windowed 3-D spatial, geodesic, and normal curvature after normal offset.

    Evaluates the physically deposited fiber centerline ``P_F = P_R + h_F * n`` on every
    embedded layer using a symmetric arc-length chord window (default 2.0 mm) to avoid
    finite-difference noise on discrete polyline vertices, decomposing total spatial
    curvature into tangent-plane geodesic curvature ``kappa_g`` and surface normal
    curvature ``kappa_n`` (``kappa_3D^2 = kappa_g^2 + kappa_n^2``).
    """

    h_f = float(fiber_layer_height_mm)
    half_w = 0.5 * max(0.5, float(window_length_mm))
    max_k3 = 0.0
    max_kg = 0.0
    max_kn = 0.0
    worst_xyz: list[float] | None = None

    for layer in embedded_layers:
        for xyz_raw, norm_raw in layer:
            xyz = np.asarray(xyz_raw, dtype=np.float64)
            norms = np.asarray(norm_raw, dtype=np.float64)
            if xyz.ndim != 2 or len(xyz) < 3:
                continue
            pts = xyz + h_f * norms if abs(h_f) > 1e-12 else xyz
            seg_v = np.diff(pts, axis=0)
            seg_l = np.linalg.norm(seg_v, axis=1)
            keep = seg_l > 1e-9
            if int(np.sum(keep)) < 2:
                continue
            # Rebuild arc-length axis on non-degenerate steps.
            seg_l_k = seg_l[keep]
            seg_u_k = seg_v[keep] / seg_l_k[:, None]
            s_ends = np.cumsum(seg_l_k)
            s_starts = s_ends - seg_l_k
            s_mids = 0.5 * (s_starts + s_ends)
            total_s = float(s_ends[-1])
            if total_s <= 1e-6:
                continue

            # Segment-midpoint normals and coordinates matching non-degenerate segments.
            p_mids = 0.5 * (pts[:-1][keep] + pts[1:][keep])
            n_mids = 0.5 * (norms[:-1][keep] + norms[1:][keep])
            n_norm = np.linalg.norm(n_mids, axis=1, keepdims=True)
            n_mids = np.where(n_norm > 1e-12, n_mids / np.maximum(n_norm, 1e-12), np.array([0.0, 0.0, 1.0]))

            # Look up unit tangents at s - half_w and s + half_w along arc length.
            s_lo = np.maximum(0.0, s_mids - half_w)
            s_hi = np.minimum(total_s, s_mids + half_w)
            span = s_hi - s_lo
            valid_span = span > 0.25
            if not np.any(valid_span):
                continue

            i_lo = np.clip(np.searchsorted(s_ends, s_lo, side="right"), 0, len(seg_u_k) - 1)
            i_hi = np.clip(np.searchsorted(s_ends, s_hi, side="left"), 0, len(seg_u_k) - 1)
            t_lo = seg_u_k[i_lo]
            t_hi = seg_u_k[i_hi]
            dt_vec = t_hi - t_lo
            # Exact turning angle / chord-length spatial curvature:
            # kappa_3D = 2 * arcsin(||t_hi - t_lo|| / 2) / span
            dt_norm = np.linalg.norm(dt_vec, axis=1)
            ang_3d = 2.0 * np.arcsin(np.clip(0.5 * dt_norm, 0.0, 1.0))
            k3_arr = np.where(valid_span, ang_3d / np.where(valid_span, span, 1.0), 0.0)

            dt_n_proj = np.sum(dt_vec * n_mids, axis=1)
            dt_tan = dt_vec - dt_n_proj[:, None] * n_mids
            dt_tan_norm = np.linalg.norm(dt_tan, axis=1)
            # Scale orthogonal components consistently with ang_3d / dt_norm so k3^2 == kg^2 + kn^2.
            angle_scale = np.where(dt_norm > 1e-12, ang_3d / np.where(dt_norm > 1e-12, dt_norm, 1.0), 1.0)
            kn_arr = np.where(valid_span, np.abs(dt_n_proj) * angle_scale / np.where(valid_span, span, 1.0), 0.0)
            kg_arr = np.where(valid_span, dt_tan_norm * angle_scale / np.where(valid_span, span, 1.0), 0.0)

            loc_k3_idx = int(np.argmax(k3_arr))
            loc_k3 = float(k3_arr[loc_k3_idx])
            loc_kg = float(np.max(kg_arr))
            loc_kn = float(np.max(kn_arr))
            if loc_k3 > max_k3:
                max_k3 = loc_k3
                worst_xyz = [
                    float(p_mids[loc_k3_idx, 0]),
                    float(p_mids[loc_k3_idx, 1]),
                    float(p_mids[loc_k3_idx, 2]),
                ]
            if loc_kg > max_kg:
                max_kg = loc_kg
            if loc_kn > max_kn:
                max_kn = loc_kn

    min_spatial_r = (1.0 / max_k3) if max_k3 > 1e-9 else float("inf")
    min_geodesic_r = (1.0 / max_kg) if max_kg > 1e-9 else float("inf")
    return {
        "window_length_mm": float(window_length_mm),
        "fiber_normal_offset_mm": h_f,
        "min_xy_radius_mm": float(min_xy_radius_mm),
        "min_geodesic_radius_mm": None if not math.isfinite(min_geodesic_r) else float(min_geodesic_r),
        "min_spatial_radius_mm": None if not math.isfinite(min_spatial_r) else float(min_spatial_r),
        "max_geodesic_curvature_inv_mm": float(max_kg),
        "max_normal_curvature_inv_mm": float(max_kn),
        "max_spatial_curvature_inv_mm": float(max_k3),
        "spatial_min_radius_satisfied": bool(min_spatial_r >= float(min_bending_radius_mm) - 1e-6),
        "worst_spatial_curvature_xyz": worst_xyz,
    }


def embed_fiber_smoothed_course_plan(
    plan: ContinuousCoursePlan,
    spec: ConformalLatticeSpec,
    layer_embedding: LayerEmbedding,
    *,
    max_segment_length_mm: float | None = DEFAULT_CURVED_SUBDIVISION_MAX_SEGMENT_MM,
    fiber_deposited_width_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
    fiber_layer_height_mm: float = 0.0,
) -> tuple[
    FiberSmoothedCoursePlan,
    tuple[tuple[tuple[np.ndarray, np.ndarray], ...], ...],
]:
    """Build Plan A v2 outward-biased smoothed fiber courses and embed onto every layer."""

    resolved = resolve_fiber_corner_smoothing_params(
        spec,
        fiber_deposited_width_mm=fiber_deposited_width_mm,
        fiber_pair_clearance_mm=fiber_pair_clearance_mm,
    )
    smoothed = build_fiber_smoothed_course_plan(
        plan,
        horizontal_outward_offset_mm=float(resolved["horizontal_outward_offset_mm"]),
        diagonal_outward_offset_mm=float(resolved["diagonal_outward_offset_mm"]),
        corner_radius_mm=float(resolved["corner_radius_mm"]),
        min_bending_radius_mm=float(resolved["min_bending_radius_mm"]),
        fiber_deposited_width_mm=float(resolved["fiber_deposited_width_mm"]),
        fiber_pair_clearance_mm=float(resolved["fiber_pair_clearance_mm"]),
        nominal_tow_width_mm=float(resolved["nominal_tow_width_mm"]),
        resin_staggered_seam_enabled=bool(resolved["resin_staggered_seam_enabled"]),
        resin_staggered_seam_offset_mm=float(resolved["resin_staggered_seam_offset_mm"]),
        part_size_mm=resolved["part_size_mm"],  # type: ignore[arg-type]
        outer_contour_width_mm=float(resolved["outer_contour_width_mm"]),
    )
    surface = height_field_from_spec(spec)
    alpha = np.asarray(layer_embedding.report.get("alpha_by_layer"), dtype=np.float64)
    base_z = np.asarray(layer_embedding.report.get("base_z_by_layer_mm"), dtype=np.float64)
    if alpha.ndim != 1 or alpha.shape != base_z.shape:
        raise ValueError("smoothed fiber course embedding is missing layer alpha/base-Z values")
    should_subdivide = (
        has_nonzero_surface_curvature(spec.source_surface)
        and max_segment_length_mm is not None
        and float(max_segment_length_mm) > 0.0
    )
    sampled_paths_xy = tuple(
        subdivide_polyline_xy(xy, float(max_segment_length_mm)) if should_subdivide else np.asarray(xy, dtype=np.float64)
        for xy in smoothed.paths_xy
    )
    result: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
    for value_alpha, value_base_z in zip(alpha, base_z):
        layer: list[tuple[np.ndarray, np.ndarray]] = []
        for xy in sampled_paths_xy:
            height = np.asarray(surface.height(xy[:, 0], xy[:, 1]), dtype=np.float64)
            dz_dx, dz_dy = surface.gradient(xy[:, 0], xy[:, 1])
            xyz = np.column_stack((xy, value_base_z + value_alpha * (height - surface.z_reference_mm)))
            normals = np.column_stack((-value_alpha * dz_dx, -value_alpha * dz_dy, np.ones(len(xy))))
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            layer.append((xyz, normals))
        result.append(tuple(layer))
    embedded_tuple = tuple(result)
    spatial_diag = compute_3d_fiber_curvature_diagnostics(
        embedded_tuple,
        fiber_layer_height_mm=float(fiber_layer_height_mm),
        min_xy_radius_mm=float(smoothed.min_applied_radius_mm),
        min_bending_radius_mm=float(smoothed.min_bending_radius_mm),
    )
    worst_xyz_out = smoothed.worst_corner_position_xyz
    if smoothed.worst_corner_position_xy is not None and len(alpha) > 0:
        wx, wy = smoothed.worst_corner_position_xy
        top_a = float(alpha[-1])
        top_bz = float(base_z[-1])
        wz = top_bz + top_a * (
            float(np.asarray(surface.height(np.array([wx]), np.array([wy])), dtype=np.float64)[0])
            - surface.z_reference_mm
        )
        worst_xyz_out = (float(wx), float(wy), float(wz))
    warnings_out = list(smoothed.constraint_warnings)
    if not bool(spatial_diag["spatial_min_radius_satisfied"]):
        min_sr = spatial_diag["min_spatial_radius_mm"]
        warnings_out.append(
            f"曲面法向偏置后 3D 空间最小弯曲半径 {min_sr:.3f} mm < 最小允许半径 {smoothed.min_bending_radius_mm:.2f} mm"
        )
    smoothed = FiberSmoothedCoursePlan(
        paths_xy=smoothed.paths_xy,
        requested_outward_offset_mm=smoothed.requested_outward_offset_mm,
        requested_horizontal_offset_mm=smoothed.requested_horizontal_offset_mm,
        requested_diagonal_offset_mm=smoothed.requested_diagonal_offset_mm,
        effective_horizontal_offset_mm=smoothed.effective_horizontal_offset_mm,
        effective_diagonal_offset_mm=smoothed.effective_diagonal_offset_mm,
        requested_corner_radius_mm=smoothed.requested_corner_radius_mm,
        min_bending_radius_mm=smoothed.min_bending_radius_mm,
        fiber_deposited_width_mm=smoothed.fiber_deposited_width_mm,
        fiber_pair_clearance_mm=smoothed.fiber_pair_clearance_mm,
        min_applied_radius_mm=smoothed.min_applied_radius_mm,
        max_applied_radius_mm=smoothed.max_applied_radius_mm,
        corner_count=smoothed.corner_count,
        min_pair_center_spacing_mm=smoothed.min_pair_center_spacing_mm,
        required_pair_center_spacing_mm=smoothed.required_pair_center_spacing_mm,
        pair_spacing_feasible=smoothed.pair_spacing_feasible,
        nominal_corner_apex_shift_mm=smoothed.nominal_corner_apex_shift_mm,
        nominal_inner_void_clearance_mm=smoothed.nominal_inner_void_clearance_mm,
        fiber_bands_non_overlapping=smoothed.fiber_bands_non_overlapping,
        meets_pair_clearance=smoothed.meets_pair_clearance,
        meets_min_bending_radius=(
            bool(smoothed.meets_min_bending_radius)
            and bool(spatial_diag["spatial_min_radius_satisfied"])
        ),
        min_fiber_edge_support_margin_mm=smoothed.min_fiber_edge_support_margin_mm,
        unsupported_fiber_area_mm2=smoothed.unsupported_fiber_area_mm2,
        unsupported_fiber_length_mm=smoothed.unsupported_fiber_length_mm,
        even_layer_unsupported_area_mm2=smoothed.even_layer_unsupported_area_mm2,
        odd_layer_unsupported_area_mm2=smoothed.odd_layer_unsupported_area_mm2,
        support_coverage_ratio=smoothed.support_coverage_ratio,
        fiber_pair_overlap_area_mm2=smoothed.fiber_pair_overlap_area_mm2,
        pair_overlap_ratio=smoothed.pair_overlap_ratio,
        max_fiber_overlap_width_mm=smoothed.max_fiber_overlap_width_mm,
        worst_corner_position_xy=smoothed.worst_corner_position_xy,
        worst_corner_position_xyz=worst_xyz_out,
        min_radius_violations=smoothed.min_radius_violations,
        constraint_warnings=tuple(warnings_out),
        spatial_curvature_diagnostics=spatial_diag,
    )
    return smoothed, embedded_tuple


def _simplify_collinear(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return points
    result = [points[0]]
    for index in range(1, len(points) - 1):
        before, current, after = result[-1], points[index], points[index + 1]
        cross = (current[0] - before[0]) * (after[1] - current[1]) - (current[1] - before[1]) * (after[0] - current[0])
        if abs(cross) > _EPSILON:
            result.append(current)
    result.append(points[-1])
    return np.asarray(result, dtype=np.float64)


def _has_horizontal_channel_support(points: np.ndarray) -> bool:
    """Whether a clipped route still owns a finite horizontal pore channel."""
    if len(points) < 2:
        return False
    deltas = np.diff(points, axis=0)
    return bool(np.any((np.abs(deltas[:, 1]) <= _EPSILON) & (deltas[:, 0] > _EPSILON)))


def _clip_polyline_to_bounds(points: np.ndarray, bounds: tuple[float, float, float, float]) -> list[np.ndarray]:
    fragments: list[list[np.ndarray]] = []
    current: list[np.ndarray] = []
    for start, end in zip(points, points[1:]):
        clipped = _clip_segment_to_bounds(start, end, bounds)
        if clipped is None:
            if current:
                fragments.append(current)
                current = []
            continue
        first, second = clipped
        if not current or np.linalg.norm(current[-1] - first) > _EPSILON:
            if current:
                fragments.append(current)
            current = [first]
        current.append(second)
    if current:
        fragments.append(current)
    return [np.asarray(fragment, dtype=np.float64) for fragment in fragments]


def _clip_segment_to_bounds(start: np.ndarray, end: np.ndarray, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray] | None:
    delta = end - start
    lower, upper = 0.0, 1.0
    for p, q in ((-delta[0], start[0] - bounds[0]), (delta[0], bounds[2] - start[0]), (-delta[1], start[1] - bounds[1]), (delta[1], bounds[3] - start[1])):
        if abs(p) <= _EPSILON:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            lower = max(lower, ratio)
        else:
            upper = min(upper, ratio)
        if lower > upper:
            return None
    return start + lower * delta, start + upper * delta
