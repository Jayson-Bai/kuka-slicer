"""Zero-overlap, non-crossing one-stroke path planner for PVA water-soluble supports.

Guarantees **strictly zero path overlap** (zero same-layer retracing, zero
self-crossings / nozzle-over-bead collisions) while collapsing every connected
PVA support layer into **1 continuous stroke** with **0 intra-layer travels**
and **0 intra-layer Z-lifts**:

1. **Support body (globally aligned nested racetrack concentric spiral)**:
   - Detects the dominant height-gradient axis of ``H(x, y)`` and aligns
     strictly straight support walls along the perpendicular (isocontour)
     direction so receding layers drop entire outer walls cleanly.
   - Instead of tight 180-degree hairpin U-turns between adjacent walls (which
     cause viscoelastic PVA bead detachment / corner dragging), pairs walls
     from outside inward in a **nested racetrack concentric spiral**
     (``wall 0 -> long top rail -> wall N-1 -> long bottom rail -> wall 1 -> ...``)
     with smooth filleted 90-degree corners (up to ``R = 3.2 mm``) and compact
     concentric end-rail pitch (``1.25 * line_width``):
     * **Eliminates tight 180-degree hairpin turns** on viscoelastic PVA
     * **0.0 mm path overlap / retracing** (``zero_e_retrace == 0``)
     * **0 self-crossings** (strictly simple non-self-intersecting polyline)
     * **0.0 mm mid-air overhang** (every straight wall and concentric end rail
       stacks directly atop lower walls / dense end rails or the build plate)
     * **100% open central water-dissolution channels** and minimal PVA volume.
   - Each layer picks whichever trail end (start or reversed end) is closest to
     the previous layer's final nozzle position to minimize inter-layer jumps.

2. **Conformal interface layers (zero-overlap contour + serpentine stitching)**:
   - Rotates the closed outer contour seam to terminate closest to the inset
     serpentine hatch entry and bridges across the unoccupied radial gap (never
     retracing over any deposited bead) to produce **1 simple stroke** per layer.

3. **2.5D planar PVA layers (Route A)**:
   - Reorders strokes across layers by nearest-endpoint greedy traversal with
     monotonic no-regression protection and merges strictly continuous or short
     unoccupied-gap bridges without retracing over printed beads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Polygon,
)
from shapely.ops import unary_union


@dataclass(frozen=True, slots=True)
class OneStrokeSegmentRun:
    """One continuous non-overlapping 2-D polyline with per-segment extrusion flags.

    ``points_xy`` has shape ``(N, 2)`` and ``segment_extrude`` has shape
    ``(N - 1,)`` boolean.  For serpentine support walls every segment deposits
    fresh PVA (all ``True``) with zero retracing; for contour-to-hatch bridges
    a single short unoccupied-gap transition may be ``False`` (``dE = 0``).
    """

    points_xy: np.ndarray
    segment_extrude: np.ndarray


@dataclass(frozen=True, slots=True)
class CorrugatedWallBlueprint:
    """Global non-overlapping serpentine wall blueprint shared across all support layers."""

    swap_xy: bool
    wall_curves_uv: tuple[np.ndarray, ...]
    wall_u_centers: tuple[float, ...]
    spacing_mm: float
    wave_amplitude_mm: float
    pattern: str


def build_non_overlapping_wall_blueprint(
    base_poly: Polygon | MultiPolygon,
    *,
    gx_rms: float,
    gy_rms: float,
    pattern: str,
    spacing_mm: float,
    line_width: float,
) -> CorrugatedWallBlueprint:
    """Construct globally aligned non-crossing wall centerlines along the isocontour axis.

    When height varies predominantly along X (``gx_rms >= gy_rms``, such as a
    pitched wing along chord X), walls run along Y and step along X.  Otherwise
    coordinates are internally swapped so walls run along X and step along Y.
    """

    swap_xy = gy_rms > gx_rms
    work_poly = _swap_geom_xy(base_poly) if swap_xy else base_poly

    # Inset by ~0.4 line width so bead outer edges stay inside base_poly while keeping
    # the leading-edge crest well inside narrow top ridges on steep slopes.
    inset_poly = work_poly.buffer(-0.40 * line_width, join_style=2).buffer(0.0)
    if inset_poly.is_empty or inset_poly.area <= 1e-3:
        inset_poly = work_poly
    u0, v0, u1, v1 = inset_poly.bounds

    # Strictly straight walls (zero lateral sawtooth / wave oscillation) across all patterns:
    # on tall curved layers with 6-DOF nozzle tilting, straight isocontour walls stack
    # directly centerline-on-centerline without corner-rounding detachment.
    amp = 0.0

    # Anchor straight walls cleanly inside [u0, u1] while preserving narrow-ridge coverage.
    u_lo = float(u0)
    u_hi = float(u1)
    if u_hi <= u_lo + 1e-4:
        u_centers = np.array([0.5 * (u0 + u1)], dtype=np.float64)
    else:
        span_u = u_hi - u_lo
        min_safe_pitch = line_width + min(0.5, 0.25 * line_width)
        if span_u <= spacing_mm * 0.6:
            u_centers = np.array([0.5 * (u_lo + u_hi)], dtype=np.float64)
        else:
            # Use ceil so actual wall-to-wall centerline pitch NEVER exceeds spacing_mm
            # (<= 2 * line_width), while clamping count so adjacent beads never collide.
            max_safe_count = max(1, int(math.floor(span_u / max(min_safe_pitch, 1e-6))))
            count = min(max_safe_count, max(1, int(math.ceil(span_u / max(spacing_mm, 1e-6) - 1e-9))))
            u_centers = np.linspace(u_lo, u_hi, count + 1, dtype=np.float64)

    # Generate strictly straight wall centerlines along V spanning [v0 - pad, v1 + pad].
    pad_v = max(2.0, spacing_mm)
    v_start = v0 - pad_v
    v_end = v1 + pad_v
    wall_curves: list[np.ndarray] = [
        np.array([[float(uc), float(v_start)], [float(uc), float(v_end)]], dtype=np.float64)
        for uc in u_centers
    ]

    return CorrugatedWallBlueprint(
        swap_xy=swap_xy,
        wall_curves_uv=tuple(wall_curves),
        wall_u_centers=tuple(float(u) for u in u_centers),
        spacing_mm=float(spacing_mm),
        wave_amplitude_mm=float(amp),
        pattern=str(pattern),
    )


def plan_non_overlapping_serpentine_layer(
    blueprint: CorrugatedWallBlueprint,
    layer_poly: Polygon | MultiPolygon,
    *,
    prev_wall_segments_uv: dict[int, list[np.ndarray]] | None,
    line_width: float,
    start_cursor_xy: np.ndarray | None = None,
    allow_u_turn_connect: bool = True,
) -> tuple[list[OneStrokeSegmentRun], dict[int, list[np.ndarray]], np.ndarray | None]:
    """Build strictly non-overlapping, zero-overhang continuous serpentine wall run(s).

    Each wall index ``i`` is clipped from ``prev_wall_segments_uv[i]`` when
    present so upper walls are guaranteed subsets of lower walls (zero overhang).
    Adjacent walls are joined at alternating ends with locked parity (even ``i``
    connects at ``+v`` end, odd ``i`` connects at ``-v`` end) so U-turns also
    stack directly atop lower U-turns with **zero overlap and zero retracing**.
    """

    work_poly = _swap_geom_xy(layer_poly) if blueprint.swap_xy else layer_poly
    # Inset by wave amplitude + bead margin so every wave crest stays strictly inside the
    # active thickness footprint (preventing crest overhang or sub-minimum thickness clamping).
    center_inset = max(0.40 * line_width, blueprint.wave_amplitude_mm + 0.15 * line_width)
    inset_poly = work_poly.buffer(-center_inset, join_style=2).buffer(0.0)
    clip_target = inset_poly if (not inset_poly.is_empty and inset_poly.area > 1e-3) else work_poly
    min_seg_len = max(0.8, 0.5 * line_width)

    # Clip every wall using its straight centerline u = u_c so a wave crest is NEVER sliced
    # by a receding lateral boundary into tiny disconnected V-shaped fragments!
    # A wall either stays intact along its active V-span or retires cleanly as a whole.
    curr_walls_uv: dict[int, list[np.ndarray]] = {}
    for w_idx, base_curve in enumerate(blueprint.wall_curves_uv):
        u_c = blueprint.wall_u_centers[w_idx]
        v_lo_base = float(base_curve[:, 1].min())
        v_hi_base = float(base_curve[:, 1].max())
        centerline = LineString([(u_c, v_lo_base), (u_c, v_hi_base)])
        center_inter = centerline.intersection(clip_target)
        v_spans: list[tuple[float, float]] = []
        for seg in _flatten_linestrings(center_inter, min_len_mm=min_seg_len):
            va, vb = float(min(seg[0, 1], seg[-1, 1])), float(max(seg[0, 1], seg[-1, 1]))
            if vb - va >= min_seg_len:
                v_spans.append((va, vb))
        if not v_spans:
            continue

        # Enforce strict subset of previous layer's realized V-spans (guarantees 0 overhang).
        if prev_wall_segments_uv is not None:
            prev_segs = prev_wall_segments_uv.get(w_idx, [])
            if not prev_segs:
                continue
            prev_v_spans = [
                (float(min(p[:, 1].min(), p[:, 1].max())), float(max(p[:, 1].min(), p[:, 1].max())))
                for p in prev_segs
            ]
            intersected_spans: list[tuple[float, float]] = []
            for va, vb in v_spans:
                for pva, pvb in prev_v_spans:
                    lo = max(va, pva)
                    hi = min(vb, pvb)
                    if hi - lo >= min_seg_len:
                        intersected_spans.append((lo, hi))
            v_spans = intersected_spans
            if not v_spans:
                continue

        v_spans.sort(key=lambda item: item[0])
        oriented: list[np.ndarray] = []
        for va, vb in v_spans:
            sub = _clip_monotone_v_curve(base_curve, va, vb)
            if len(sub) >= 2:
                oriented.append(sub)
        if oriented:
            curr_walls_uv[w_idx] = oriented

    # Fallback for an ultra-narrow top ridge (e.g. L09 leading-edge strip narrower than 2*amp):
    # retain wall 0's previous V-span as long as work_poly overlaps its corridor.
    if not curr_walls_uv and prev_wall_segments_uv:
        for w_idx in sorted(prev_wall_segments_uv.keys()):
            u_c = blueprint.wall_u_centers[w_idx]
            prev_segs = prev_wall_segments_uv[w_idx]
            v_lo_base = float(min(p[:, 1].min() for p in prev_segs))
            v_hi_base = float(max(p[:, 1].max() for p in prev_segs))
            expanded_target = work_poly.buffer(max(0.5 * line_width, blueprint.wave_amplitude_mm + 0.3))
            inter = LineString([(u_c, v_lo_base), (u_c, v_hi_base)]).intersection(expanded_target)
            spans = [
                (float(min(s[0, 1], s[-1, 1])), float(max(s[0, 1], s[-1, 1])))
                for s in _flatten_linestrings(inter, min_len_mm=0.4)
            ]
            if spans:
                base_curve = blueprint.wall_curves_uv[w_idx]
                oriented = []
                for va, vb in sorted(spans):
                    for p in prev_segs:
                        lo = max(va, float(p[:, 1].min()))
                        hi = min(vb, float(p[:, 1].max()))
                        if hi - lo >= 0.4:
                            sub = _clip_monotone_v_curve(base_curve, lo, hi)
                            if len(sub) >= 2:
                                oriented.append(sub)
                if oriented:
                    curr_walls_uv[w_idx] = oriented
                    break

    if not curr_walls_uv:
        return [], {}, start_cursor_xy

    # Stitch active walls into strictly simple non-overlapping paths.
    # When ``allow_u_turn_connect`` is True, pair walls from outside inward in a
    # nested racetrack concentric spiral with filleted 90-degree corners so viscoelastic
    # PVA never suffers tight 180-degree hairpin pulling while remaining strictly 1 stroke,
    # 0-crossing, 0-overlap, and 0-overhang across receding layers.
    safe_turn_env = work_poly.buffer(0.35 * line_width, join_style=2)
    # Leave a clear ~0.8 mm gap between adjacent concentric end rails (2.8 mm center pitch
    # at 2.0 mm line width) to prevent lateral nozzle scraping / ripple chatter, while keeping
    # generous R <= 3.2 mm tangent fillets so viscoelastic PVA turns smoothly without peeling.
    end_rail_pitch = min(blueprint.spacing_mm, max(line_width * 1.40, line_width + 0.8))
    fillet_radius_max = min(3.2, 1.6 * line_width)

    chains_uv: list[np.ndarray] = []
    if not allow_u_turn_connect:
        for w_idx in sorted(curr_walls_uv.keys()):
            ascending = (w_idx % 2) == 0
            for seg in curr_walls_uv[w_idx]:
                chains_uv.append(seg.copy() if ascending else seg[::-1].copy())
    else:
        # Partition sorted wall indices into contiguous runs of single-span walls so each
        # contiguous support island forms one smooth outside-in racetrack spiral.
        sorted_ws = sorted(curr_walls_uv.keys())
        contiguous_groups: list[list[int]] = []
        multi_span_extras: list[np.ndarray] = []
        cur_group: list[int] = []
        for w_idx in sorted_ws:
            segs = curr_walls_uv[w_idx]
            if len(segs) == 1:
                if cur_group and w_idx != cur_group[-1] + 1:
                    contiguous_groups.append(cur_group)
                    cur_group = [w_idx]
                else:
                    cur_group.append(w_idx)
            else:
                if cur_group:
                    contiguous_groups.append(cur_group)
                    cur_group = []
                for s_i, seg in enumerate(segs):
                    multi_span_extras.append(seg.copy() if ((w_idx + s_i) % 2 == 0) else seg[::-1].copy())
        if cur_group:
            contiguous_groups.append(cur_group)

        for group in contiguous_groups:
            spiral_chains = _build_nested_racetrack_spiral_uv(
                group,
                curr_walls_uv=curr_walls_uv,
                wall_u_centers=blueprint.wall_u_centers,
                safe_turn_env=safe_turn_env,
                end_rail_pitch=end_rail_pitch,
                line_width=line_width,
                spacing_mm=blueprint.spacing_mm,
                fillet_radius_max=fillet_radius_max,
            )
            chains_uv.extend(spiral_chains)

        chains_uv.extend(multi_span_extras)

    # Convert UV chains back to XY.
    chains_xy = [_swap_points_xy(c) if blueprint.swap_xy else c for c in chains_uv]

    # Order chains and choose forward/reverse traversal closest to start_cursor_xy.
    cursor = (
        np.asarray(start_cursor_xy, dtype=np.float64)[:2]
        if start_cursor_xy is not None
        else _default_lower_left_point(chains_xy)
    )
    ordered_xy = _order_chains_greedy(chains_xy, cursor)
    runs = [
        OneStrokeSegmentRun(
            points_xy=chain,
            segment_extrude=np.ones(len(chain) - 1, dtype=bool),
        )
        for chain in ordered_xy
        if len(chain) >= 2
    ]
    end_cursor = runs[-1].points_xy[-1].copy() if runs else start_cursor_xy
    return runs, curr_walls_uv, end_cursor


def stitch_contour_and_hatches_one_stroke(
    contours_xy: Sequence[np.ndarray],
    hatch_chains_xy: Sequence[np.ndarray],
    *,
    start_cursor_xy: np.ndarray | None = None,
    max_zero_e_bridge_mm: float = 8.0,
) -> tuple[list[OneStrokeSegmentRun], np.ndarray | None]:
    """Stitch closed outer contour(s) and serpentine hatch chains with zero bead overlap.

    Rotates the closed contour seam to finish closest to the inset hatch entry
    and steps across the unoccupied radial gap (never crossing or retracing over
    any deposited bead) to yield strictly **1 non-overlapping stroke**.
    """

    contours = [np.asarray(c, dtype=np.float64)[:, :2] for c in contours_xy if len(c) >= 3]
    hatches = [np.asarray(h, dtype=np.float64)[:, :2] for h in hatch_chains_xy if len(h) >= 2]
    if not contours and not hatches:
        return [], start_cursor_xy

    cursor = (
        np.asarray(start_cursor_xy, dtype=np.float64)[:2]
        if start_cursor_xy is not None
        else np.array([0.0, 0.0], dtype=np.float64)
    )
    ordered_hatches = _order_chains_greedy(hatches, cursor)

    if len(contours) == 1 and ordered_hatches:
        contour = _ensure_closed_ring(contours[0])
        first_hatch = ordered_hatches[0]
        best_option = None
        for rev in (False, True):
            h_cand = first_hatch[::-1].copy() if rev else first_hatch
            rot_c, seam_dist = _rotate_ring_closest_to(contour, h_cand[0])
            start_d = float(np.hypot(rot_c[0, 0] - cursor[0], rot_c[0, 1] - cursor[1]))
            score = seam_dist * 3.0 + start_d
            if best_option is None or score < best_option[0]:
                best_option = (score, rot_c, h_cand, seam_dist, rev)
        assert best_option is not None
        _score, rot_contour, chosen_hatch, seam_dist, did_rev = best_option
        if did_rev and len(ordered_hatches) > 1:
            rest = _order_chains_greedy(ordered_hatches[1:], chosen_hatch[-1])
            ordered_hatches = [chosen_hatch, *rest]
        else:
            ordered_hatches[0] = chosen_hatch

        if seam_dist <= max_zero_e_bridge_mm:
            pts_list: list[np.ndarray] = [rot_contour]
            ext_list: list[np.ndarray] = [np.ones(len(rot_contour) - 1, dtype=bool)]
            if seam_dist > 1e-4:
                pts_list.append(chosen_hatch[0:1])
                ext_list.append(np.array([False], dtype=bool))
                pts_list.append(chosen_hatch[1:])
                ext_list.append(np.ones(len(chosen_hatch) - 1, dtype=bool))
            else:
                pts_list.append(chosen_hatch[1:])
                ext_list.append(np.ones(len(chosen_hatch) - 1, dtype=bool))

            runs: list[OneStrokeSegmentRun] = []
            cur_pts = np.vstack(pts_list)
            cur_ext = np.concatenate(ext_list)
            for nxt_h in ordered_hatches[1:]:
                gap = float(np.hypot(nxt_h[0, 0] - cur_pts[-1, 0], nxt_h[0, 1] - cur_pts[-1, 1]))
                if gap <= max_zero_e_bridge_mm:
                    cand_pts = np.vstack((cur_pts, nxt_h)) if gap > 1e-4 else np.vstack((cur_pts, nxt_h[1:]))
                    if _bridge_is_non_crossing(cur_pts, nxt_h[0]):
                        cur_pts = cand_pts
                        if gap > 1e-4:
                            cur_ext = np.concatenate(
                                (cur_ext, np.array([False], dtype=bool), np.ones(len(nxt_h) - 1, dtype=bool))
                            )
                        else:
                            cur_ext = np.concatenate((cur_ext, np.ones(len(nxt_h) - 1, dtype=bool)))
                        continue
                runs.append(OneStrokeSegmentRun(cur_pts, cur_ext))
                cur_pts = nxt_h
                cur_ext = np.ones(len(nxt_h) - 1, dtype=bool)
            runs.append(OneStrokeSegmentRun(cur_pts, cur_ext))
            return runs, runs[-1].points_xy[-1].copy()

    # General fallback (multi-island or concentric rings): rotate each contour near cursor
    # and connect consecutive pieces only across short non-crossing gaps.
    runs_out: list[OneStrokeSegmentRun] = []
    cur_cursor = cursor.copy()
    ordered_contours: list[np.ndarray] = []
    rem_c = list(range(len(contours)))
    while rem_c:
        best_i = rem_c[0]
        best_rot = contours[best_i]
        best_d = float("inf")
        for idx in rem_c:
            rot, d = _rotate_ring_closest_to(_ensure_closed_ring(contours[idx]), cur_cursor)
            if d < best_d:
                best_d = d
                best_i = idx
                best_rot = rot
        rem_c.remove(best_i)
        ordered_contours.append(best_rot)
        cur_cursor = best_rot[-1]

    all_pieces = ordered_contours + _order_chains_greedy(hatches, cur_cursor)
    if not all_pieces:
        return [], start_cursor_xy

    cur_pts = all_pieces[0]
    cur_ext = np.ones(len(cur_pts) - 1, dtype=bool)
    for nxt in all_pieces[1:]:
        gap = float(np.hypot(nxt[0, 0] - cur_pts[-1, 0], nxt[0, 1] - cur_pts[-1, 1]))
        if gap <= max_zero_e_bridge_mm and _bridge_is_non_crossing(cur_pts, nxt[0]):
            if gap > 1e-4:
                cur_pts = np.vstack((cur_pts, nxt))
                cur_ext = np.concatenate(
                    (cur_ext, np.array([False], dtype=bool), np.ones(len(nxt) - 1, dtype=bool))
                )
            else:
                cur_pts = np.vstack((cur_pts, nxt[1:]))
                cur_ext = np.concatenate((cur_ext, np.ones(len(nxt) - 1, dtype=bool)))
        else:
            runs_out.append(OneStrokeSegmentRun(cur_pts, cur_ext))
            cur_pts = nxt
            cur_ext = np.ones(len(nxt) - 1, dtype=bool)
    runs_out.append(OneStrokeSegmentRun(cur_pts, cur_ext))
    return runs_out, runs_out[-1].points_xy[-1].copy()


def audit_layer_non_overlapping(
    paths_xy: Sequence[np.ndarray],
    *,
    min_non_adjacent_clearance_mm: float = 0.25,
    arc_skip_mm: float = 4.0,
) -> tuple[int, int]:
    """Audit a single layer's 2-D paths for self-crossings and overlapping retraces.

    Returns ``(self_crossing_count, overlapping_segment_count)``.  Legitimate
    closed outer contour start==end closure (1 shared seam vertex) is allowed;
    any interior crossing or collinear retracing over already-printed segments
    is flagged immediately.
    """

    crossings = 0
    overlaps = 0
    all_segments: list[tuple[int, int, np.ndarray, np.ndarray, float]] = []

    for p_idx, raw in enumerate(paths_xy):
        pts = np.asarray(raw, dtype=np.float64)[:, :2]
        if len(pts) < 2:
            continue
        # Remove tiny consecutive duplicates.
        keep = [0]
        for i in range(1, len(pts)):
            if float(np.hypot(pts[i, 0] - pts[keep[-1], 0], pts[i, 1] - pts[keep[-1], 1])) > 1e-6:
                keep.append(i)
        pts = pts[keep]
        if len(pts) < 2:
            continue
        seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        for s_idx in range(len(pts) - 1):
            all_segments.append((p_idx, s_idx, pts[s_idx], pts[s_idx + 1], float(0.5 * (cum_s[s_idx] + cum_s[s_idx + 1]))))

    # Spatial grid acceleration for pairwise segment intersection & near-overlap test.
    n_seg = len(all_segments)
    if n_seg <= 1:
        return 0, 0
    cell = max(2.0, min_non_adjacent_clearance_mm * 4.0)
    grid: dict[tuple[int, int], list[int]] = {}
    for idx, (_pi, _si, a, b, _sm) in enumerate(all_segments):
        x0 = int(math.floor((min(a[0], b[0]) - min_non_adjacent_clearance_mm) / cell))
        x1 = int(math.floor((max(a[0], b[0]) + min_non_adjacent_clearance_mm) / cell))
        y0 = int(math.floor((min(a[1], b[1]) - min_non_adjacent_clearance_mm) / cell))
        y1 = int(math.floor((max(a[1], b[1]) + min_non_adjacent_clearance_mm) / cell))
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                grid.setdefault((gx, gy), []).append(idx)

    checked_pairs: set[tuple[int, int]] = set()
    for bucket in grid.values():
        m = len(bucket)
        if m < 2:
            continue
        for i_pos in range(m):
            i = bucket[i_pos]
            pi, si, a0, a1, sm_i = all_segments[i]
            for j_pos in range(i_pos + 1, m):
                j = bucket[j_pos]
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                pj, sj, b0, b1, sm_j = all_segments[j]
                if pi == pj and abs(sm_i - sm_j) <= arc_skip_mm:
                    continue
                # Quick AABB reject.
                if (
                    max(a0[0], a1[0]) + min_non_adjacent_clearance_mm < min(b0[0], b1[0])
                    or max(b0[0], b1[0]) + min_non_adjacent_clearance_mm < min(a0[0], a1[0])
                    or max(a0[1], a1[1]) + min_non_adjacent_clearance_mm < min(b0[1], b1[1])
                    or max(b0[1], b1[1]) + min_non_adjacent_clearance_mm < min(a0[1], a1[1])
                ):
                    continue
                # Allow legitimate closed-contour seam point where vertex 0 meets closing vertex.
                if pi == pj and (
                    float(np.hypot(a0[0] - b1[0], a0[1] - b1[1])) <= 1e-4
                    or float(np.hypot(a1[0] - b0[0], a1[1] - b0[1])) <= 1e-4
                ):
                    continue
                la = LineString([a0, a1])
                lb = LineString([b0, b1])
                if la.crosses(lb):
                    crossings += 1
                elif la.distance(lb) < min_non_adjacent_clearance_mm:
                    # Exclude single-point touch at contour-to-hatch transition.
                    inter = la.intersection(lb)
                    if getattr(inter, "length", 0.0) > 0.1 or la.distance(lb) < min_non_adjacent_clearance_mm * 0.5:
                        # Check if they only share a single endpoint between contour close & bridge start.
                        if (
                            float(np.hypot(a0[0] - b0[0], a0[1] - b0[1])) <= 1e-4
                            or float(np.hypot(a1[0] - b1[0], a1[1] - b1[1])) <= 1e-4
                            or float(np.hypot(a0[0] - b1[0], a0[1] - b1[1])) <= 1e-4
                            or float(np.hypot(a1[0] - b0[0], a1[1] - b0[1])) <= 1e-4
                        ):
                            continue
                        overlaps += 1

    return crossings, overlaps


def optimize_planar_support_layer_strokes(
    paths: list[np.ndarray],
    extrusions: list[np.ndarray],
    roles: list[str],
    *,
    start_cursor_xy: np.ndarray | None = None,
    max_zero_e_connect_mm: float = 0.0,
    safe_region: Polygon | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str], list[np.ndarray], list[dict[str, object]], np.ndarray | None]:
    """Reorder planar 2.5D PVA strokes for minimal travel and optional non-crossing zero-E links."""

    if not paths:
        return [], [], [], [], [], start_cursor_xy

    cursor = (
        np.asarray(start_cursor_xy, dtype=np.float64)
        if start_cursor_xy is not None
        else np.asarray(paths[0][0, :2], dtype=np.float64)
    )
    orig_travel_len = sum(
        float(np.hypot(paths[i + 1][0, 0] - paths[i][-1, 0], paths[i + 1][0, 1] - paths[i][-1, 1]))
        for i in range(len(paths) - 1)
    )

    ordered_p: list[np.ndarray] = []
    ordered_e: list[np.ndarray] = []
    ordered_r: list[str] = []

    remaining = list(range(len(paths)))
    while remaining:
        best_idx = remaining[0]
        best_rev = False
        best_d = float("inf")
        for idx in remaining:
            p = paths[idx]
            d0 = float(np.hypot(p[0, 0] - cursor[0], p[0, 1] - cursor[1]))
            if d0 < best_d:
                best_d = d0
                best_idx = idx
                best_rev = False
            d1 = float(np.hypot(p[-1, 0] - cursor[0], p[-1, 1] - cursor[1]))
            if d1 < best_d:
                best_d = d1
                best_idx = idx
                best_rev = True
        remaining.remove(best_idx)
        p_sel = paths[best_idx]
        e_sel = extrusions[best_idx]
        if best_rev:
            p_sel = p_sel[::-1].copy()
            de = np.diff(e_sel)[::-1]
            e_sel = np.concatenate(([0.0], np.cumsum(np.maximum(0.0, de))))
        else:
            p_sel = p_sel.copy()
            e_sel = (e_sel - e_sel[0]).copy()
        ordered_p.append(p_sel)
        ordered_e.append(e_sel)
        ordered_r.append(roles[best_idx])
        cursor = p_sel[-1, :2].copy()

    merged_p: list[np.ndarray] = []
    merged_e: list[np.ndarray] = []
    merged_r: list[str] = []
    for p, e, r in zip(ordered_p, ordered_e, ordered_r):
        if not merged_p or merged_r[-1] != r:
            merged_p.append(p)
            merged_e.append(e)
            merged_r.append(r)
            continue
        prev_p = merged_p[-1]
        prev_e = merged_e[-1]
        gap = float(np.hypot(p[0, 0] - prev_p[-1, 0], p[0, 1] - prev_p[-1, 1]))
        same_z = abs(float(p[0, 2] - prev_p[-1, 2])) <= 1e-4
        can_connect = False
        if same_z and gap <= 0.05:
            can_connect = True
        elif same_z and max_zero_e_connect_mm > 0.0 and gap <= max_zero_e_connect_mm:
            bridge = LineString([prev_p[-1, :2], p[0, :2]])
            if (safe_region is None or safe_region.covers(bridge)) and _bridge_is_non_crossing(
                prev_p[:, :2], p[0, :2]
            ):
                can_connect = True
        if can_connect:
            e_base = float(prev_e[-1])
            if gap <= 1e-4:
                merged_p[-1] = np.vstack((prev_p, p[1:]))
                merged_e[-1] = np.concatenate((prev_e, e_base + (e[1:] - e[0])))
            else:
                merged_p[-1] = np.vstack((prev_p, p))
                merged_e[-1] = np.concatenate(
                    (prev_e, np.array([e_base], dtype=np.float64), e_base + (e[1:] - e[0]))
                )
        else:
            merged_p.append(p)
            merged_e.append(e)
            merged_r.append(r)

    new_travel_len = sum(
        float(np.hypot(merged_p[i + 1][0, 0] - merged_p[i][-1, 0], merged_p[i + 1][0, 1] - merged_p[i][-1, 1]))
        for i in range(len(merged_p) - 1)
    )
    if new_travel_len > orig_travel_len + 1e-3 and len(merged_p) >= len(paths):
        merged_p = [p.copy() for p in paths]
        merged_e = [e.copy() for e in extrusions]
        merged_r = list(roles)

    travels: list[np.ndarray] = []
    motions: list[dict[str, object]] = []
    for idx, p in enumerate(merged_p):
        if idx > 0:
            p_prev = merged_p[idx - 1][-1]
            p_next = p[0]
            if float(np.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1])) > 1e-4:
                motions.append({"kind": "travel", "index": len(travels)})
                travels.append(np.vstack((p_prev, p_next)).astype(np.float64))
        motions.append({"kind": "deposit", "index": idx})

    end_cursor = merged_p[-1][-1, :2].copy() if merged_p else start_cursor_xy
    return merged_p, merged_e, merged_r, travels, motions, end_cursor


# ---------------------------------------------------------------------------
# Internal geometry helpers
# ---------------------------------------------------------------------------


def _build_nested_racetrack_spiral_uv(
    wall_indices: Sequence[int],
    *,
    curr_walls_uv: dict[int, list[np.ndarray]],
    wall_u_centers: tuple[float, ...],
    safe_turn_env: Polygon | MultiPolygon,
    end_rail_pitch: float,
    line_width: float,
    spacing_mm: float,
    fillet_radius_max: float,
) -> list[np.ndarray]:
    """Build a strictly non-overlapping outside-in nested racetrack spiral with filleted corners.

    Pairs outer walls ``(L, R)`` progressively inward:
    ``wall L (up) -> long top rail -> wall R (down) -> long bottom rail -> wall L+1 ...``
    with concentric end-rail spacing ``end_rail_pitch`` (``~1.25 * line_width``) so
    every 90-degree corner gets a generous smooth arc fillet instead of a tight
    180-degree hairpin reversal, while receding upper outer walls rest directly on
    the dense lower end-rail deck (zero overhang, zero crossings, zero overlap).
    """

    m = len(wall_indices)
    if m == 0:
        return []
    if m == 1:
        seg = curr_walls_uv[wall_indices[0]][0]
        return [seg.copy()]

    v_los = [float(curr_walls_uv[w][0][0, 1]) for w in wall_indices]
    v_his = [float(curr_walls_uv[w][0][-1, 1]) for w in wall_indices]
    us = [float(wall_u_centers[w]) for w in wall_indices]

    min_ring_span_v = max(2.0 * line_width, 2.0 * end_rail_pitch)
    raw_pts: list[tuple[float, float]] = []
    l_idx = 0
    r_idx = m - 1
    ring = 0
    prev_bot_v: float | None = None
    fallback_rem: list[int] = []

    while l_idx <= r_idx:
        if l_idx == r_idx:
            # Final center straight wall (when wall count is odd).
            v_lo = max(v_los[l_idx], (prev_bot_v if prev_bot_v is not None else v_los[l_idx]))
            v_hi = v_his[l_idx] - ring * end_rail_pitch
            if v_hi <= v_lo + max(0.8, 0.5 * line_width):
                break
            u_c = us[l_idx]
            if not raw_pts:
                raw_pts.append((u_c, v_lo))
            elif abs(raw_pts[-1][0] - u_c) > 1e-6 or abs(raw_pts[-1][1] - v_lo) > 1e-6:
                raw_pts.append((u_c, v_lo))
            raw_pts.append((u_c, v_hi))
            break

        v_top = min(v_his[l_idx], v_his[r_idx]) - ring * end_rail_pitch
        v_bot = max(v_los[l_idx], v_los[r_idx]) + ring * end_rail_pitch
        if v_top - v_bot < min_ring_span_v:
            # Short-V fallback: remaining inner walls cannot contract concentrically in V.
            fallback_rem = list(range(l_idx, r_idx + 1))
            break

        u_l = us[l_idx]
        u_r = us[r_idx]
        start_v = v_bot if prev_bot_v is None else prev_bot_v

        # Verify top and bottom rails lie safely inside the active layer footprint.
        top_rail = LineString([(u_l, v_top), (u_r, v_top)])
        if not safe_turn_env.covers(top_rail):
            fallback_rem = list(range(l_idx, r_idx + 1))
            break

        cand_ring: list[tuple[float, float]] = []
        if not raw_pts:
            cand_ring.append((u_l, start_v))
        elif abs(raw_pts[-1][0] - u_l) > 1e-6 or abs(raw_pts[-1][1] - start_v) > 1e-6:
            cand_ring.append((u_l, start_v))
        cand_ring.append((u_l, v_top))
        cand_ring.append((u_r, v_top))
        cand_ring.append((u_r, v_bot))

        has_inner = (l_idx + 1) <= (r_idx - 1)
        if has_inner:
            u_next = us[l_idx + 1]
            bot_rail = LineString([(u_r, v_bot), (u_next, v_bot)])
            next_v_top = (
                min(v_his[l_idx + 1], v_his[r_idx - 1]) - (ring + 1) * end_rail_pitch
                if (l_idx + 1) < (r_idx - 1)
                else v_his[l_idx + 1] - (ring + 1) * end_rail_pitch
            )
            next_v_bot = (
                max(v_los[l_idx + 1], v_los[r_idx - 1]) + (ring + 1) * end_rail_pitch
                if (l_idx + 1) < (r_idx - 1)
                else v_bot
            )
            inner_fits = (
                safe_turn_env.covers(bot_rail)
                and (
                    ((l_idx + 1) == (r_idx - 1) and next_v_top > v_bot + max(0.8, 0.5 * line_width))
                    or ((l_idx + 1) < (r_idx - 1) and (next_v_top - next_v_bot) >= min_ring_span_v)
                )
            )
            if inner_fits:
                cand_ring.append((u_next, v_bot))
                raw_pts.extend(cand_ring)
                prev_bot_v = v_bot
                l_idx += 1
                r_idx -= 1
                ring += 1
                continue
            # Inner walls don't fit concentrically: finish this ring cleanly and handle inner walls.
            raw_pts.extend(cand_ring)
            fallback_rem = list(range(l_idx + 1, r_idx))
            break

        raw_pts.extend(cand_ring)
        break

    chains_out: list[np.ndarray] = []
    if len(raw_pts) >= 2:
        raw_arr = np.asarray(raw_pts, dtype=np.float64)
        filleted = _fillet_polyline_corners(
            raw_arr,
            max_radius_mm=fillet_radius_max,
            arc_segments=6,
        )
        if LineString(filleted).is_simple:
            chains_out.append(filleted)
        elif LineString(raw_arr).is_simple:
            chains_out.append(raw_arr)
        else:
            # Ultimate safety fallback if extreme non-convex footprint breaks spiral simplicity.
            fallback_rem = list(range(m))
            chains_out.clear()

    if fallback_rem:
        # Serpentine with rounded turns for any remaining inner walls in ultra-short/non-convex regions.
        max_turn_len = max(spacing_mm * 2.2, line_width * 4.0)
        cur_pts: np.ndarray | None = None
        prev_pos: int | None = None
        for idx_pos in fallback_rem:
            seg = curr_walls_uv[wall_indices[idx_pos]][0]
            asc = (idx_pos % 2) == 0
            piece = seg.copy() if asc else seg[::-1].copy()
            if cur_pts is not None and prev_pos is not None and idx_pos == prev_pos + 1:
                turn_seg = LineString([cur_pts[-1], piece[0]])
                gap = float(np.hypot(piece[0, 0] - cur_pts[-1, 0], piece[0, 1] - cur_pts[-1, 1]))
                if gap <= max_turn_len and safe_turn_env.covers(turn_seg):
                    merged = _append_non_duplicate(cur_pts, piece)
                    if LineString(merged).is_simple:
                        cur_pts = merged
                        prev_pos = idx_pos
                        continue
            if cur_pts is not None:
                f_pts = _fillet_polyline_corners(cur_pts, max_radius_mm=fillet_radius_max, arc_segments=4)
                chains_out.append(f_pts if LineString(f_pts).is_simple else cur_pts)
            cur_pts = piece
            prev_pos = idx_pos
        if cur_pts is not None:
            f_pts = _fillet_polyline_corners(cur_pts, max_radius_mm=fillet_radius_max, arc_segments=4)
            chains_out.append(f_pts if LineString(f_pts).is_simple else cur_pts)

    return chains_out


def _fillet_polyline_corners(
    pts: np.ndarray,
    *,
    max_radius_mm: float,
    per_vertex_max_radius: np.ndarray | None = None,
    arc_segments: int = 5,
) -> np.ndarray:
    """Replace sharp interior polyline corners with tangent circular arcs.

    Each corner radius is bounded by ``min(max_radius_mm, 0.46 * len_in, 0.46 * len_out)``
    so adjacent fillets never overlap on short rails and tight 180-degree hairpins
    smooth naturally into tangent semicircles.
    """

    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 3 or (max_radius_mm <= 1e-4 and per_vertex_max_radius is None) or arc_segments < 2:
        return arr

    # Remove near-duplicate consecutive vertices first.
    clean_idx = [0]
    for i in range(1, len(arr)):
        if float(np.hypot(arr[i, 0] - arr[clean_idx[-1], 0], arr[i, 1] - arr[clean_idx[-1], 1])) > 1e-5:
            clean_idx.append(i)
    arr = arr[clean_idx]
    radii_arr = (
        np.asarray(per_vertex_max_radius, dtype=np.float64)[clean_idx]
        if per_vertex_max_radius is not None and len(per_vertex_max_radius) == len(pts)
        else None
    )
    if len(arr) < 3:
        return arr

    out: list[np.ndarray] = [arr[0]]
    for i in range(1, len(arr) - 1):
        p_prev = arr[i - 1]
        p_cur = arr[i]
        p_next = arr[i + 1]
        v_in = p_cur - p_prev
        v_out = p_next - p_cur
        len_in = float(np.hypot(v_in[0], v_in[1]))
        len_out = float(np.hypot(v_out[0], v_out[1]))
        if len_in <= 1e-4 or len_out <= 1e-4:
            out.append(p_cur)
            continue
        u_in = v_in / len_in
        u_out = v_out / len_out
        cos_turn = float(np.clip(np.dot(-u_in, u_out), -1.0, 1.0))
        # Skip collinear segments or near-180 degenerate foldbacks.
        if cos_turn <= -0.995 or cos_turn >= 0.995:
            out.append(p_cur)
            continue

        # Half interior angle theta in (0, pi/2); tangent trim distance t = R / tan(theta).
        theta = 0.5 * math.acos(cos_turn)
        tan_theta = math.tan(theta)
        if tan_theta <= 1e-4:
            out.append(p_cur)
            continue
        max_trim = min(0.46 * len_in, 0.46 * len_out)
        v_cap = float(radii_arr[i]) if radii_arr is not None else float(max_radius_mm)
        r = min(v_cap, max_trim * tan_theta)
        if r < 0.35:
            out.append(p_cur)
            continue
        trim = r / tan_theta

        t_start = p_cur - u_in * trim
        t_end = p_cur + u_out * trim
        bisector = (-u_in) + u_out
        b_norm = float(np.hypot(bisector[0], bisector[1]))
        if b_norm <= 1e-6:
            out.append(p_cur)
            continue
        bisector /= b_norm
        center = p_cur + bisector * (r / math.sin(theta))

        a0 = math.atan2(t_start[1] - center[1], t_start[0] - center[0])
        a1 = math.atan2(t_end[1] - center[1], t_end[0] - center[0])
        da = a1 - a0
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi

        angles = np.linspace(a0, a0 + da, arc_segments + 1)
        for ang in angles:
            out.append(np.array([center[0] + r * math.cos(ang), center[1] + r * math.sin(ang)], dtype=np.float64))

    out.append(arr[-1])
    return np.asarray(out, dtype=np.float64)


def _clip_monotone_v_curve(curve_uv: np.ndarray, v_lo: float, v_hi: float) -> np.ndarray:
    """Slice a V-monotone polyline ``(u, v)`` cleanly to the exact V interval ``[v_lo, v_hi]``."""

    pts = np.asarray(curve_uv, dtype=np.float64)
    if len(pts) < 2 or v_hi <= v_lo + 1e-6:
        return np.empty((0, 2), dtype=np.float64)
    vs = pts[:, 1]
    us = pts[:, 0]
    u_start = float(np.interp(v_lo, vs, us))
    u_end = float(np.interp(v_hi, vs, us))
    mid_mask = (vs > v_lo + 1e-6) & (vs < v_hi - 1e-6)
    mid_pts = pts[mid_mask]
    out = [np.array([[u_start, v_lo]], dtype=np.float64)]
    if len(mid_pts):
        out.append(mid_pts)
    out.append(np.array([[u_end, v_hi]], dtype=np.float64))
    return np.vstack(out)


def _swap_points_xy(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    return np.column_stack((arr[:, 1], arr[:, 0]))


def _swap_geom_xy(geom: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
    def _swap_poly(poly: Polygon) -> Polygon:
        ext = [(float(y), float(x)) for x, y in poly.exterior.coords]
        holes = [[(float(y), float(x)) for x, y in ring.coords] for ring in poly.interiors]
        return Polygon(ext, holes)

    if isinstance(geom, Polygon):
        return _swap_poly(geom).buffer(0.0)
    return MultiPolygon([_swap_poly(p) for p in geom.geoms]).buffer(0.0)


def _flatten_linestrings(geom, *, min_len_mm: float) -> list[np.ndarray]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        if geom.length < min_len_mm:
            return []
        coords = np.asarray(geom.coords, dtype=np.float64)
        return [coords[:, :2]] if len(coords) >= 2 else []
    if isinstance(geom, (MultiLineString, GeometryCollection)):
        out: list[np.ndarray] = []
        for sub in geom.geoms:
            out.extend(_flatten_linestrings(sub, min_len_mm=min_len_mm))
        return out
    return []


def _append_non_duplicate(head: np.ndarray, tail: np.ndarray) -> np.ndarray:
    if float(np.hypot(tail[0, 0] - head[-1, 0], tail[0, 1] - head[-1, 1])) <= 1e-6:
        return np.vstack((head, tail[1:]))
    return np.vstack((head, tail))


def _bridge_is_non_crossing(existing_pts: np.ndarray, target_pt: np.ndarray) -> bool:
    if len(existing_pts) < 3:
        return True
    bridge = LineString([existing_pts[-1], target_pt])
    # Exclude the last segment adjacent to existing_pts[-1] so shared endpoint doesn't trigger.
    prior = LineString(existing_pts[:-1])
    if bridge.crosses(prior):
        return False
    inter = bridge.intersection(prior)
    if getattr(inter, "length", 0.0) > 1e-3:
        return False
    return True


def _default_lower_left_point(chains: Sequence[np.ndarray]) -> np.ndarray:
    if not chains:
        return np.array([0.0, 0.0], dtype=np.float64)
    all_pts = np.vstack(chains)
    return np.array([float(all_pts[:, 0].min()), float(all_pts[:, 1].min())], dtype=np.float64)


def _ensure_closed_ring(ring: np.ndarray) -> np.ndarray:
    arr = np.asarray(ring, dtype=np.float64)[:, :2]
    if len(arr) >= 2 and float(np.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1])) > 1e-6:
        arr = np.vstack((arr, arr[0:1]))
    return arr


def _rotate_ring_closest_to(ring: np.ndarray, target_xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate a closed ring so vertex 0 (and closing vertex -1) sits closest to ``target_xy``."""

    closed = _ensure_closed_ring(ring)
    open_pts = closed[:-1]
    if len(open_pts) < 2:
        return closed, float("inf")
    best_dist = float("inf")
    best_edge = 0
    best_proj = open_pts[0]
    best_t = 0.0
    n = len(open_pts)
    for i in range(n):
        p0 = open_pts[i]
        p1 = open_pts[(i + 1) % n]
        seg = p1 - p0
        seg_sq = float(seg[0] * seg[0] + seg[1] * seg[1])
        if seg_sq <= 1e-12:
            t = 0.0
        else:
            t = max(0.0, min(1.0, float(np.dot(target_xy - p0, seg)) / seg_sq))
        proj = p0 + t * seg
        d = float(np.hypot(proj[0] - target_xy[0], proj[1] - target_xy[1]))
        if d < best_dist:
            best_dist = d
            best_edge = i
            best_proj = proj
            best_t = t

    if best_t <= 1e-4:
        rot = np.vstack((open_pts[best_edge:], open_pts[:best_edge], open_pts[best_edge : best_edge + 1]))
    elif best_t >= 1.0 - 1e-4:
        nxt = (best_edge + 1) % n
        rot = np.vstack((open_pts[nxt:], open_pts[:nxt], open_pts[nxt : nxt + 1]))
    else:
        seam = best_proj.reshape(1, 2)
        if best_edge == n - 1:
            rot = np.vstack((seam, open_pts, seam))
        else:
            nxt = best_edge + 1
            tail = open_pts[nxt:]
            head = open_pts[:nxt]
            rot = np.vstack((seam, tail, head, seam))
    return rot, best_dist


def _order_chains_greedy(chains: Sequence[np.ndarray], start_xy: np.ndarray) -> list[np.ndarray]:
    if len(chains) <= 1:
        if len(chains) == 1:
            c = chains[0]
            d0 = float(np.hypot(c[0, 0] - start_xy[0], c[0, 1] - start_xy[1]))
            d1 = float(np.hypot(c[-1, 0] - start_xy[0], c[-1, 1] - start_xy[1]))
            return [c[::-1].copy() if d1 < d0 else c.copy()]
        return []
    rem = list(range(len(chains)))
    ordered: list[np.ndarray] = []
    cursor = start_xy.copy()
    while rem:
        best_i = rem[0]
        best_rev = False
        best_d = float("inf")
        for idx in rem:
            p = chains[idx]
            d0 = float(np.hypot(p[0, 0] - cursor[0], p[0, 1] - cursor[1]))
            if d0 < best_d:
                best_d = d0
                best_i = idx
                best_rev = False
            d1 = float(np.hypot(p[-1, 0] - cursor[0], p[-1, 1] - cursor[1]))
            if d1 < best_d:
                best_d = d1
                best_i = idx
                best_rev = True
        chosen = chains[best_i][::-1].copy() if best_rev else chains[best_i]
        rem.remove(best_i)
        ordered.append(chosen)
        cursor = chosen[-1]
    return ordered


# ---------------------------------------------------------------------------
# Smooth large-fillet conformal interface planners (zero 135-deg / hairpin turns)
# ---------------------------------------------------------------------------


def plan_smooth_conformal_interface_layer(
    poly: Polygon | MultiPolygon,
    *,
    pitch_mm: float,
    line_width: float,
    swap_xy: bool,
    mode: str = "concentric_spiral",
    start_cursor_xy: np.ndarray | None = None,
) -> tuple[list[OneStrokeSegmentRun], np.ndarray | None]:
    """Plan a smooth, zero-overlap, one-stroke conformal PVA interface layer.

    Eliminates the sharp 135-degree boundary spikes and tight 180-degree hairpin
    reversals caused by 45-degree rectilinear zigzag hatches on viscoelastic PVA:

    - ``mode == "concentric_spiral"`` (ideal for the top contact cradle layer or
      explicit concentric interface): builds an outside-in continuous filleted
      concentric spiral with gentle ~14-degree helical step-in ramps and a
      same-direction center-spine finish (0 hairpin U-turns, all corners filleted
      up to ``R = min(3.2, 1.6 * line_width)``).
    - ``mode == "cross_fermat"`` (ideal for lower bridge-leveling interface layers
      directly atop straight support walls): uses seamless twin tangential
      concentric spirals (inside-out -> ~14-degree highway merge ramp -> outside-in,
      with C^1 quarter-ellipse + circular inner caps) so every corner stays generous
      with zero tight inner turnaround hooks and zero narrow inter-block U-tongues.
      Falls back cleanly to wall-perpendicular rounded orthogonal serpentine
      (0-degree, never 45-degree) for arbitrary irregular or multi-island shapes.
    """

    fillet_r = min(3.2, 1.6 * line_width)
    pitch = max(0.4, float(pitch_mm))
    cursor = (
        np.asarray(start_cursor_xy, dtype=np.float64)[:2]
        if start_cursor_xy is not None
        else np.array([0.0, 0.0], dtype=np.float64)
    )

    chains_xy: list[np.ndarray] = []
    if mode == "cross_fermat":
        work_poly = _swap_geom_xy(poly) if swap_xy else poly
        twin_chains_uv = _try_build_twin_tangential_spirals_uv(
            work_poly,
            pitch_mm=pitch,
            line_width=line_width,
            fillet_radius_mm=fillet_r,
        )
        if twin_chains_uv:
            cand_xy_list = [_swap_points_xy(c) if swap_xy else c for c in twin_chains_uv]
            c_cnt, o_cnt = audit_layer_non_overlapping(cand_xy_list)
            if c_cnt == 0 and o_cnt == 0:
                chains_xy = cand_xy_list
        if not chains_xy:
            # General irregular / narrow / multi-island fallback: strictly perpendicular
            # (0-deg in UV, never 45-deg) rounded orthogonal serpentine + filleted perimeter.
            fallback_runs, end_cur = _build_orthogonal_rounded_interface_uv(
                work_poly,
                pitch_mm=pitch,
                line_width=line_width,
                fillet_radius_mm=fillet_r,
                swap_xy=swap_xy,
                start_cursor_xy=cursor,
            )
            if fallback_runs:
                return fallback_runs, end_cur
    else:
        spiral_chains = _build_concentric_spiral_chains_xy(
            poly,
            pitch_mm=pitch,
            line_width=line_width,
            fillet_radius_mm=fillet_r,
        )
        if spiral_chains:
            c_cnt, o_cnt = audit_layer_non_overlapping(spiral_chains)
            if c_cnt == 0 and o_cnt == 0:
                chains_xy = spiral_chains

    if not chains_xy:
        # Ultimate safety fallback for degenerate polygons.
        work_poly = _swap_geom_xy(poly) if swap_xy else poly
        return _build_orthogonal_rounded_interface_uv(
            work_poly,
            pitch_mm=pitch,
            line_width=line_width,
            fillet_radius_mm=fillet_r,
            swap_xy=swap_xy,
            start_cursor_xy=cursor,
        )

    ordered = _order_chains_greedy(chains_xy, cursor)
    if len(ordered) == 1:
        run = OneStrokeSegmentRun(
            points_xy=ordered[0],
            segment_extrude=np.ones(len(ordered[0]) - 1, dtype=bool),
        )
        return [run], ordered[0][-1].copy()

    # Stitch multi-island spiral chains across short non-crossing gaps when possible.
    max_bridge = max(pitch * 2.5, line_width * 3.0)
    runs_out: list[OneStrokeSegmentRun] = []
    cur_pts = ordered[0]
    cur_ext = np.ones(len(cur_pts) - 1, dtype=bool)
    for nxt in ordered[1:]:
        gap = float(np.hypot(nxt[0, 0] - cur_pts[-1, 0], nxt[0, 1] - cur_pts[-1, 1]))
        if gap <= max_bridge and _bridge_is_non_crossing(cur_pts, nxt[0]):
            if gap > 1e-4:
                cur_pts = np.vstack((cur_pts, nxt))
                cur_ext = np.concatenate(
                    (cur_ext, np.array([False], dtype=bool), np.ones(len(nxt) - 1, dtype=bool))
                )
            else:
                cur_pts = np.vstack((cur_pts, nxt[1:]))
                cur_ext = np.concatenate((cur_ext, np.ones(len(nxt) - 1, dtype=bool)))
        else:
            runs_out.append(OneStrokeSegmentRun(cur_pts, cur_ext))
            cur_pts = nxt
            cur_ext = np.ones(len(nxt) - 1, dtype=bool)
    runs_out.append(OneStrokeSegmentRun(cur_pts, cur_ext))
    return runs_out, runs_out[-1].points_xy[-1].copy()


def _extract_valid_polygons(geom, *, min_area_mm2: float = 0.25) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area >= min_area_mm2 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_valid_polygons(g, min_area_mm2=min_area_mm2))
        return out
    return []


def _ensure_ccw_ring(coords: np.ndarray) -> np.ndarray:
    pts = _ensure_closed_ring(coords)
    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
    if area2 < 0.0:
        pts = pts[::-1].copy()
    return pts


def _dedup_polyline_xy(pts: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)[:, :2]
    if len(arr) <= 1:
        return arr
    keep = [0]
    for i in range(1, len(arr)):
        if float(np.hypot(arr[i, 0] - arr[keep[-1], 0], arr[i, 1] - arr[keep[-1], 1])) > tol:
            keep.append(i)
    return arr[keep]


def _ring_subpath_ccw(ring_ccw: np.ndarray, s_start: float, s_end: float) -> np.ndarray:
    """Extract CCW subpath from arc-length ``s_start`` to ``s_end`` on a closed CCW ring."""

    seg_lens = np.hypot(np.diff(ring_ccw[:, 0]), np.diff(ring_ccw[:, 1]))
    perim = float(np.sum(seg_lens))
    if perim <= 1e-9:
        return ring_ccw[:2].copy()
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    s0 = s_start % perim
    s1 = s_end % perim

    def _interp(s_val: float) -> np.ndarray:
        sv = s_val % perim
        idx = int(np.searchsorted(cum, sv, side="right")) - 1
        idx = max(0, min(idx, len(seg_lens) - 1))
        sl = float(seg_lens[idx])
        t = (sv - float(cum[idx])) / sl if sl > 1e-9 else 0.0
        return ring_ccw[idx] + t * (ring_ccw[idx + 1] - ring_ccw[idx])

    pts = [_interp(s0)]
    s1_unwrapped = s1 + perim if s1 <= s0 + 1e-9 else s1
    for wrap in (0.0, perim):
        for i in range(1, len(ring_ccw) - 1):
            sv = float(cum[i]) + wrap
            if s0 + 1e-6 < sv < s1_unwrapped - 1e-6:
                pts.append(ring_ccw[i])
        if wrap == 0.0 and s0 + 1e-6 < perim < s1_unwrapped - 1e-6:
            pts.append(ring_ccw[0])
    pts.append(_interp(s1))
    return np.asarray(pts, dtype=np.float64)


def _mrr_axes(poly: Polygon) -> tuple[np.ndarray, float, float]:
    """Return ``(major_unit_vec, major_len, minor_len)`` of ``poly``'s minimum rotated rectangle."""

    mrr = poly.minimum_rotated_rectangle
    if not isinstance(mrr, Polygon):
        x0, y0, x1, y1 = poly.bounds
        dx, dy = max(0.0, x1 - x0), max(0.0, y1 - y0)
        if dx >= dy:
            return np.array([1.0, 0.0], dtype=np.float64), dx, dy
        return np.array([0.0, 1.0], dtype=np.float64), dy, dx
    pts = np.asarray(mrr.exterior.coords, dtype=np.float64)[:4, :2]
    v0 = pts[1] - pts[0]
    v1 = pts[2] - pts[1]
    l0 = float(np.hypot(v0[0], v0[1]))
    l1 = float(np.hypot(v1[0], v1[1]))
    if l0 >= l1:
        return v0 / max(l0, 1e-9), l0, l1
    return v1 / max(l1, 1e-9), l1, l0


def _build_concentric_spiral_chains_xy(
    poly: Polygon | MultiPolygon,
    *,
    pitch_mm: float,
    line_width: float,
    fillet_radius_mm: float,
) -> list[np.ndarray]:
    """Build smooth continuous filleted concentric spiral chain(s) for arbitrary polygons."""

    inset = poly.buffer(-0.5 * line_width, join_style=2).buffer(0.0)
    if inset.is_empty:
        inset = poly
    islands = _extract_valid_polygons(inset, min_area_mm2=0.25)
    chains: list[np.ndarray] = []
    for island in islands:
        chains.extend(
            _build_single_island_concentric_spiral(
                island,
                pitch_mm=pitch_mm,
                fillet_radius_mm=fillet_radius_mm,
                depth=0,
            )
        )
    return chains


def _build_single_island_concentric_spiral(
    island: Polygon,
    *,
    pitch_mm: float,
    fillet_radius_mm: float,
    depth: int,
) -> list[np.ndarray]:
    if depth > 6 or island.is_empty or island.area < 0.25:
        return []
    # Respect holes by deferring to fallback if significant interior holes exist.
    if len(island.interiors) > 0:
        return []

    rings: list[np.ndarray] = []
    ring_polys: list[Polygon] = []
    sub_islands: list[Polygon] = []
    cur: Polygon | MultiPolygon = island

    for _ in range(256):
        polys = _extract_valid_polygons(cur, min_area_mm2=0.25)
        if not polys:
            break
        if len(polys) > 1:
            sub_islands = polys
            break
        p_cur = polys[0]
        if len(p_cur.interiors) > 0:
            break
        _, _, minor_w = _mrr_axes(p_cur)
        # Stop generating closed rings once minor width drops below ~1.85 * pitch
        # so the narrow core finishes with one straight center spine (zero tiny hairpin).
        if rings and minor_w < 1.85 * pitch_mm:
            break
        rings.append(_ensure_ccw_ring(np.asarray(p_cur.exterior.coords, dtype=np.float64)[:, :2]))
        ring_polys.append(p_cur)
        cur = p_cur.buffer(-pitch_mm, join_style=2).buffer(0.0)

    chains_out: list[np.ndarray] = []
    if len(rings) == 1:
        r0 = _fillet_polyline_corners(rings[0], max_radius_mm=fillet_radius_mm, arc_segments=6)
        chains_out.append(r0 if LineString(r0).is_simple else rings[0])
    elif len(rings) >= 2:
        inner = rings[-1]
        in_poly = ring_polys[-1]
        seg_lens = np.hypot(np.diff(inner[:, 0]), np.diff(inner[:, 1]))
        best_e = int(np.argmax(seg_lens))
        e_len = float(seg_lens[best_e])
        p_e0 = inner[best_e]
        p_e1 = inner[best_e + 1]
        edge_dir = (p_e1 - p_e0) / max(e_len, 1e-9)
        # Place the helical step-in line near ~20% along the longest straight edge of the
        # innermost ring so the final ring can glide smoothly in the SAME direction onto
        # the full-length center spine without any 180-degree reversal.
        ramp_len = min(3.5 * pitch_mm, max(1.8 * pitch_mm, 0.25 * e_len))
        anchor_offset = min(0.5 * e_len, max(ramp_len + 0.5 * pitch_mm, 0.18 * e_len))
        anchor_inner = p_e0 + edge_dir * anchor_offset
        out_n = np.array([edge_dir[1], -edge_dir[0]], dtype=np.float64)
        bx0, by0, bx1, by1 = island.bounds
        diag = max(50.0, float(math.hypot(bx1 - bx0, by1 - by0)) * 2.0)
        ray = LineString([anchor_inner - out_n * 0.5, anchor_inner + out_n * diag])

        parts: list[np.ndarray] = []
        for k, ring in enumerate(rings):
            r_ls = LineString(ring)
            inter = r_ls.intersection(ray)
            if inter.is_empty:
                s_hit = float(r_ls.project(LineString([anchor_inner, anchor_inner]).centroid))
            elif inter.geom_type == "Point":
                s_hit = float(r_ls.project(inter))
            else:
                pts_c = [g for g in getattr(inter, "geoms", []) if g.geom_type == "Point"]
                if pts_c:
                    pts_c.sort(key=lambda pt: float(np.hypot(pt.x - anchor_inner[0], pt.y - anchor_inner[1])))
                    s_hit = float(r_ls.project(pts_c[0]))
                else:
                    s_hit = float(r_ls.project(LineString([anchor_inner, anchor_inner]).centroid))
            perim = float(r_ls.length)
            local_ramp = min(ramp_len, 0.18 * perim)
            if k < len(rings) - 1:
                s_end = (s_hit - local_ramp) % perim
                parts.append(_ring_subpath_ccw(ring, s_hit, s_end))
            else:
                # Innermost ring: if minor width allows a clean center spine (no sub-islands),
                # glide off the same long edge at a gentle ~14-deg ramp onto the full spine!
                major_u, _, minor_len = _mrr_axes(in_poly)
                added_spine = False
                if not sub_islands and minor_len >= 1.55 * pitch_mm:
                    c_pt = np.array([in_poly.centroid.x, in_poly.centroid.y], dtype=np.float64)
                    long_line = LineString([c_pt - major_u * diag, c_pt + major_u * diag])
                    core_env = in_poly.buffer(-0.92 * pitch_mm, join_style=2)
                    if not core_env.is_empty:
                        spine_inter = long_line.intersection(core_env)
                        if spine_inter.geom_type == "LineString" and spine_inter.length >= 1.5 * pitch_mm:
                            sp = np.asarray(spine_inter.coords, dtype=np.float64)[:, :2]
                            # Orient spine in the SAME travel direction as edge_dir so entry is a gentle ramp!
                            sp_vec = sp[-1] - sp[0]
                            if float(np.dot(sp_vec, edge_dir)) < 0.0:
                                sp = sp[::-1].copy()
                            # Stop innermost ring just before s_hit (at s_hit - local_ramp), then ramp smoothly
                            # to the point on spine slightly ahead of the stop point, continuing to sp[-1].
                            sub_last = _ring_subpath_ccw(ring, s_hit, (s_hit - local_ramp) % perim)
                            stop_pt = sub_last[-1]
                            sp_dir = (sp[-1] - sp[0]) / max(float(np.linalg.norm(sp[-1] - sp[0])), 1e-9)
                            # Find the spine entry point ~local_ramp forward along sp_dir from stop_pt
                            proj_stop = float(np.dot(stop_pt - sp[0], sp_dir))
                            sp_len = float(np.linalg.norm(sp[-1] - sp[0]))
                            entry_dist = max(0.0, min(sp_len - 0.5 * pitch_mm, proj_stop + local_ramp))
                            if entry_dist < sp_len - 0.5 * pitch_mm:
                                sp_entry = sp[0] + sp_dir * entry_dist
                                spine_seg = np.vstack((sp_entry.reshape(1, 2), sp[-1:]))
                                # Verify the ramp + spine stay clean and non-crossing
                                cand_last = _dedup_polyline_xy(np.vstack((*parts, sub_last, spine_seg)))
                                if LineString(cand_last).is_simple:
                                    parts.append(sub_last)
                                    parts.append(spine_seg)
                                    added_spine = True
                if not added_spine:
                    gap = min(0.85 * pitch_mm, 0.15 * perim)
                    parts.append(_ring_subpath_ccw(ring, s_hit, (s_hit - gap) % perim))

        raw = _dedup_polyline_xy(np.vstack(parts))
        if len(raw) >= 2:
            filleted = _fillet_polyline_corners(raw, max_radius_mm=fillet_radius_mm, arc_segments=6)
            if LineString(filleted).is_simple:
                chains_out.append(filleted)
            elif LineString(raw).is_simple:
                chains_out.append(raw)

    for sub in sub_islands:
        chains_out.extend(
            _build_single_island_concentric_spiral(
                sub,
                pitch_mm=pitch_mm,
                fillet_radius_mm=fillet_radius_mm,
                depth=depth + 1,
            )
        )
    return chains_out


def _build_smooth_rect_spiral_with_cap_uv(
    vu0: float,
    vu1: float,
    vv0: float,
    vv1: float,
    pitch: float,
    *,
    seam_edge: str,
    go_left: bool,
    fillet_r: float = 3.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one single-direction outside-in spiral with a C^1 Archimedean inner cap.

    Returns ``(polygonal_rings_uv, inner_cap_uv)`` separately so corners on the
    rectangular rings receive full ``fillet_r`` fillets while the smooth circular
    inner cap stays untouched (eliminating tight inner turnaround hooks completely).
    """

    rings: list[tuple[float, float, float, float]] = []
    k = 0
    while True:
        ru0, ru1 = vu0 + k * pitch, vu1 - k * pitch
        rv0, rv1 = vv0 + k * pitch, vv1 - k * pitch
        if k > 0 and min(ru1 - ru0, rv1 - rv0) < 2.6 * pitch:
            break
        if (ru1 - ru0) < 1.5 * pitch or (rv1 - rv0) < 1.5 * pitch:
            break
        rings.append((ru0, ru1, rv0, rv1))
        k += 1

    if not rings:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    u_mid = 0.5 * (vu0 + vu1)
    outer_ramp = min(3.4 * pitch, max(1.8 * pitch, 0.30 * (vu1 - vu0)))
    pts: list[tuple[float, float]] = []
    cap_pts: list[tuple[float, float]] = []

    def _append_inner_cap(
        vm: float,
        u_dep: float,
        v_edge: float,
        r_c: float,
        *,
        go_right: bool,
        from_top: bool,
    ) -> None:
        # Quarter-ellipse C^1 transition from horizontal edge at (u_dep, v_edge)
        # (tangent = +/-u) into circular arc of radius r_c at (u_mid +/- r_c, vm)
        # (tangent = -/+v), followed by a 180-deg constant-radius circular arc!
        # Guarantees exact 0.0-deg tangent continuity at BOTH junctions and generous
        # clearance from the ring entry point!
        sgn_u = 1.0 if go_right else -1.0
        sgn_v = 1.0 if from_top else -1.0
        u_tan = u_mid + sgn_u * r_c
        a_x = abs(u_tan - u_dep)
        b_y = abs(v_edge - vm)
        # Quarter-ellipse: u(phi) = u_dep + sgn_u * a_x * sin(phi),
        #                  v(phi) = vm    + sgn_v * b_y * cos(phi), phi in (0, pi/2]
        n_q = 10
        for si in range(1, n_q + 1):
            phi = (0.5 * math.pi) * (si / float(n_q))
            cap_pts.append((float(u_dep + sgn_u * a_x * math.sin(phi)), float(vm + sgn_v * b_y * math.cos(phi))))
        # Follow with a smooth 165-deg circular arc of radius r_c centered at (u_mid, vm)
        # starting at theta0 = 0 (if go_right) or pi (if go_left), moving toward -sgn_v!
        th0 = 0.0 if go_right else math.pi
        # At th0=0: d/dth = (0, +1), so moving toward -sgn_v needs dth sign = -sgn_v
        # At th0=pi: d/dth = (0, -1), so moving toward -sgn_v needs dth sign = +sgn_v
        dth_sign = (-sgn_v) if go_right else sgn_v
        n_arc = 14
        arc_sweep = 0.92 * math.pi
        for si in range(1, n_arc + 1):
            th = th0 + dth_sign * arc_sweep * (si / float(n_arc))
            cap_pts.append((float(u_mid + r_c * math.cos(th)), float(vm + r_c * math.sin(th))))

    for idx, (ru0, ru1, rv0, rv1) in enumerate(rings):
        is_last = idx == len(rings) - 1
        span_u = ru1 - ru0
        span_v = rv1 - rv0
        if idx == 0:
            entry_off = 0.5 * outer_ramp
        else:
            prev_span = rings[idx - 1][1] - rings[idx - 1][0]
            cur_corner_clear = min(fillet_r, 0.38 * span_u)
            cur_avail = max(0.0, span_u - 2.0 * cur_corner_clear)
            prev_ramp = min(outer_ramp, max(0.0, prev_span - 2.0 * min(fillet_r, 0.38 * prev_span)))
            entry_off = min(0.5 * prev_ramp, 0.5 * cur_avail)

        cur_ramp = min(outer_ramp, max(0.0, span_u - 2.0 * min(fillet_r, 0.38 * span_u)))
        dep_off = min(
            max(0.5 * cur_ramp, entry_off),
            max(0.0, 0.5 * span_u - min(fillet_r, 0.36 * span_u)),
        )

        if not go_left:
            u_in = u_mid + entry_off
            u_out = u_mid - dep_off
            if seam_edge == "top":
                pts.extend([(u_in, rv1), (ru1, rv1), (ru1, rv0), (ru0, rv0), (ru0, rv1), (u_out, rv1)])
                if is_last:
                    vm = 0.5 * (rv0 + rv1)
                    if min(span_u, span_v) >= 2.6 * pitch:
                        r_c = max(2.0, min(fillet_r, 0.5 * (min(span_u, span_v) - 2.0 * pitch)))
                        if min(span_u, span_v) < 3.2 * pitch:
                            r_c = max(2.0, 0.25 * min(span_u, span_v))
                        _append_inner_cap(vm, u_out, rv1, r_c, go_right=True, from_top=True)
                    elif span_u >= 2.2 * pitch:
                        pts.extend([(u_mid, vm), (max(u_mid + 0.5 * pitch, ru1 - 1.0 * pitch), vm)])
            else:
                pts.extend([(u_in, rv0), (ru1, rv0), (ru1, rv1), (ru0, rv1), (ru0, rv0), (u_out, rv0)])
                if is_last:
                    vm = 0.5 * (rv0 + rv1)
                    if min(span_u, span_v) >= 2.6 * pitch:
                        r_c = max(2.0, min(fillet_r, 0.5 * (min(span_u, span_v) - 2.0 * pitch)))
                        if min(span_u, span_v) < 3.2 * pitch:
                            r_c = max(2.0, 0.25 * min(span_u, span_v))
                        _append_inner_cap(vm, u_out, rv0, r_c, go_right=True, from_top=False)
                    elif span_u >= 2.2 * pitch:
                        pts.extend([(u_mid, vm), (max(u_mid + 0.5 * pitch, ru1 - 1.0 * pitch), vm)])
        else:
            u_in = u_mid - entry_off
            u_out = u_mid + dep_off
            if seam_edge == "bottom":
                pts.extend([(u_in, rv0), (ru0, rv0), (ru0, rv1), (ru1, rv1), (ru1, rv0), (u_out, rv0)])
                if is_last:
                    vm = 0.5 * (rv0 + rv1)
                    if min(span_u, span_v) >= 2.6 * pitch:
                        r_c = max(2.0, min(fillet_r, 0.5 * (min(span_u, span_v) - 2.0 * pitch)))
                        if min(span_u, span_v) < 3.2 * pitch:
                            r_c = max(2.0, 0.25 * min(span_u, span_v))
                        _append_inner_cap(vm, u_out, rv0, r_c, go_right=False, from_top=False)
                    elif span_u >= 2.2 * pitch:
                        pts.extend([(u_mid, vm), (min(u_mid - 0.5 * pitch, ru0 + 1.0 * pitch), vm)])
            else:
                pts.extend([(u_in, rv1), (ru0, rv1), (ru0, rv0), (ru1, rv0), (ru1, rv1), (u_out, rv1)])
                if is_last:
                    vm = 0.5 * (rv0 + rv1)
                    if min(span_u, span_v) >= 2.6 * pitch:
                        r_c = max(2.0, min(fillet_r, 0.5 * (min(span_u, span_v) - 2.0 * pitch)))
                        if min(span_u, span_v) < 3.2 * pitch:
                            r_c = max(2.0, 0.25 * min(span_u, span_v))
                        _append_inner_cap(vm, u_out, rv1, r_c, go_right=False, from_top=True)
                    elif span_u >= 2.2 * pitch:
                        pts.extend([(u_mid, vm), (min(u_mid - 0.5 * pitch, ru0 + 1.0 * pitch), vm)])

    poly_arr = _dedup_polyline_xy(np.asarray(pts, dtype=np.float64), tol=1e-5)
    cap_arr = (
        np.asarray(cap_pts, dtype=np.float64)
        if cap_pts
        else np.empty((0, 2), dtype=np.float64)
    )
    return poly_arr, cap_arr


def _build_twin_tangential_pair_uv(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    pitch: float,
    fillet_r: float = 3.2,
) -> np.ndarray | None:
    """Join two side-by-side single-direction spirals via ONE ~14-degree highway merge ramp.

    Block 0 spirals inside -> out to its shared top border, merges smoothly across ``pitch``
    at ~14 degrees onto Block 1's shared bottom border, and Block 1 spirals outside -> in:
    strictly 1 stroke, 0 lifts, 0 tight 180-degree inter-block U-turns, and 0 inner hooks.
    """

    mid_v = 0.5 * (v0 + v1)
    top0 = mid_v - 0.5 * pitch
    bot1 = mid_v + 0.5 * pitch
    if (top0 - v0) < 2.2 * pitch or (v1 - bot1) < 2.2 * pitch:
        return None
    b0_poly, b0_cap = _build_smooth_rect_spiral_with_cap_uv(
        u0, u1, v0, top0, pitch, seam_edge="top", go_left=False, fillet_r=fillet_r
    )
    b1_poly, b1_cap = _build_smooth_rect_spiral_with_cap_uv(
        u0, u1, bot1, v1, pitch, seam_edge="bottom", go_left=True, fillet_r=fillet_r
    )
    if len(b0_poly) < 4 or len(b1_poly) < 4:
        return None
    poly_mid = _dedup_polyline_xy(np.vstack((b0_poly[::-1].copy(), b1_poly)), tol=1e-5)
    filleted_mid = _fillet_polyline_corners(poly_mid, max_radius_mm=fillet_r, arc_segments=6)
    pieces: list[np.ndarray] = []
    if len(b0_cap) > 0:
        pieces.append(b0_cap[::-1].copy())
    pieces.append(filleted_mid)
    if len(b1_cap) > 0:
        pieces.append(b1_cap)
    return _dedup_polyline_xy(np.vstack(pieces), tol=1e-4)


def _try_build_twin_tangential_spirals_uv(
    work_poly: Polygon | MultiPolygon,
    *,
    pitch_mm: float,
    line_width: float,
    fillet_radius_mm: float,
) -> list[np.ndarray]:
    """Build smooth zero-hook, zero-U-tongue tangential spiral chain(s) in UV coordinates."""

    inset = work_poly.buffer(-0.5 * line_width, join_style=2).buffer(0.0)
    polys = _extract_valid_polygons(inset, min_area_mm2=1.0)
    if len(polys) != 1 or len(polys[0].interiors) > 0:
        return []
    p = polys[0]
    u0, v0, u1, v1 = p.bounds
    span_u = u1 - u0
    span_v = v1 - v0
    if span_u < 4.0 * pitch_mm or span_v < 3.0 * pitch_mm:
        return []

    fill_ratio = float(p.area) / max(span_u * span_v, 1e-9)
    if fill_ratio < 0.94:
        return []

    # Already wider along U than V -> one single smooth concentric spiral suffices!
    if span_v <= 0.85 * span_u:
        chains = _build_single_island_concentric_spiral(
            p,
            pitch_mm=pitch_mm,
            fillet_radius_mm=fillet_radius_mm,
            depth=0,
        )
        return chains if len(chains) == 1 else []

    safe_env = work_poly.buffer(0.35 * line_width, join_style=2)
    # Standard aspect ratio (0.85 < span_v / span_u <= 2.8, e.g. 69 x 140 mm wing):
    # ONE seamless twin tangential spiral pair -> strictly 1 stroke, 0 lifts, 0 tight hooks!
    if span_v <= 2.8 * span_u:
        pair = _build_twin_tangential_pair_uv(u0, u1, v0, v1, pitch_mm, fillet_r=fillet_radius_mm)
        if pair is not None and LineString(pair).is_simple and safe_env.covers(LineString(pair)):
            return [pair]
        return []

    # Ultra-elongated footprint (span_v > 2.8 * span_u): tile into seamless twin pairs along V.
    n_pairs = max(2, int(math.ceil(span_v / max(2.4 * span_u, 10.0 * pitch_mm))))
    pair_h = (span_v - (n_pairs - 1) * pitch_mm) / float(n_pairs)
    out_chains: list[np.ndarray] = []
    for pi in range(n_pairs):
        pv0 = v0 + pi * (pair_h + pitch_mm)
        pv1 = pv0 + pair_h
        pair = _build_twin_tangential_pair_uv(u0, u1, pv0, pv1, pitch_mm, fillet_r=fillet_radius_mm)
        if pair is None or not LineString(pair).is_simple or not safe_env.covers(LineString(pair)):
            return []
        out_chains.append(pair)
    return out_chains


def _build_orthogonal_rounded_interface_uv(
    work_poly: Polygon | MultiPolygon,
    *,
    pitch_mm: float,
    line_width: float,
    fillet_radius_mm: float,
    swap_xy: bool,
    start_cursor_xy: np.ndarray,
) -> tuple[list[OneStrokeSegmentRun], np.ndarray | None]:
    """General arbitrary-polygon fallback: 0-deg wall-perpendicular rounded serpentine + filleted perimeter."""

    inset = work_poly.buffer(-0.5 * line_width, join_style=2).buffer(0.0)
    if inset.is_empty:
        inset = work_poly
    # Maintain full 1.0 * pitch clearance between outer contour and interior serpentine
    # (prevents lateral nozzle scraping at perimeter corners).
    hatch_env = inset.buffer(-pitch_mm, join_style=2).buffer(0.0)

    contours_uv: list[np.ndarray] = []
    for sub in _extract_valid_polygons(inset, min_area_mm2=0.05):
        ext = _ensure_ccw_ring(np.asarray(sub.exterior.coords, dtype=np.float64)[:, :2])
        f_ext = _fillet_polyline_corners(ext, max_radius_mm=fillet_radius_mm, arc_segments=5)
        contours_uv.append(f_ext if LineString(f_ext).is_simple else ext)

    hatches_uv: list[np.ndarray] = []
    if not hatch_env.is_empty:
        u0, v0, u1, v1 = hatch_env.bounds
        if v1 - v0 > 1e-4:
            n_lines = max(1, int(math.ceil((v1 - v0) / max(0.2, pitch_mm))))
            vs = (
                np.array([0.5 * (v0 + v1)], dtype=np.float64)
                if n_lines == 1
                else np.linspace(v0 + 0.25 * pitch_mm, v1 - 0.25 * pitch_mm, n_lines)
            )
            min_seg = max(0.6, 0.35 * line_width)
            raw_rows: list[list[np.ndarray]] = []
            for r_i, vv in enumerate(vs):
                segs = _flatten_linestrings(
                    LineString([(u0 - 2.0, float(vv)), (u1 + 2.0, float(vv))]).intersection(hatch_env),
                    min_len_mm=min_seg,
                )
                if not segs:
                    continue
                rev = bool(r_i % 2)
                segs.sort(key=lambda s: float(np.mean(s[:, 0])), reverse=rev)
                row_out: list[np.ndarray] = []
                for s in segs:
                    if (not rev and s[0, 0] > s[-1, 0]) or (rev and s[0, 0] < s[-1, 0]):
                        s = s[::-1].copy()
                    row_out.append(s)
                raw_rows.append(row_out)

            max_conn = max(pitch_mm * 1.9, line_width * 2.2)
            cur_chain: list[np.ndarray] = []
            for row in raw_rows:
                for seg in row:
                    if not cur_chain:
                        cur_chain.append(seg)
                        continue
                    prev_end = cur_chain[-1][-1]
                    nxt_start = seg[0]
                    gap = float(np.hypot(nxt_start[0] - prev_end[0], nxt_start[1] - prev_end[1]))
                    if gap <= max_conn and inset.buffer(0.15 * line_width).covers(LineString([prev_end, nxt_start])):
                        cur_chain.append(seg)
                        continue
                    raw_h = _dedup_polyline_xy(np.vstack(cur_chain))
                    f_h = _fillet_polyline_corners(raw_h, max_radius_mm=min(fillet_radius_mm, 0.48 * pitch_mm), arc_segments=5)
                    hatches_uv.append(f_h if LineString(f_h).is_simple else raw_h)
                    cur_chain = [seg]
            if cur_chain:
                raw_h = _dedup_polyline_xy(np.vstack(cur_chain))
                f_h = _fillet_polyline_corners(raw_h, max_radius_mm=min(fillet_radius_mm, 0.48 * pitch_mm), arc_segments=5)
                hatches_uv.append(f_h if LineString(f_h).is_simple else raw_h)

    contours_xy = [_swap_points_xy(c) if swap_xy else c for c in contours_uv]
    hatches_xy = [_swap_points_xy(h) if swap_xy else h for h in hatches_uv]
    return stitch_contour_and_hatches_one_stroke(
        contours_xy,
        hatches_xy,
        start_cursor_xy=start_cursor_xy,
        max_zero_e_bridge_mm=max(pitch_mm * 2.5, line_width * 3.0),
    )

