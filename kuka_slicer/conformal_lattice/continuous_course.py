"""Analytic continuous-course planning shared by the designer and Core hand-off.

The yellow honeycomb is a pore reference, not a deposited wall graph.  This
module produces the red X-progressing centre-lines in an oversized, centre
anchored parent lattice, then clips those lines to the actual working region.
It deliberately contains no graph search, nearest-edge snapping, or synthetic
boundary connector.
"""

from __future__ import annotations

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
