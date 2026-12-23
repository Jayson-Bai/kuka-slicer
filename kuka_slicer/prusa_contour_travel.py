"""Shared Prusa seam continuity, island/stack ordering, and boundary-safe travel.

PrusaSlicer places per-layer seams relative to its *native* deposited paths and
keeps multi-island traversal in a fixed object order.  Once project post-passes
replace infill (e.g. single-stroke zigzag), merge Brim into one stroke, trim
terminal loops, or drop short infill segments, subsequent layers' original seam
positions can end up on the opposite side of the part—creating long straight
interior or concave-bay crossings that collide with curved surfaces.

This module provides one shared continuity layer for both ``ExternalSourceJob``
(preview / CLI / curved surface mapping) and ``SourceJob`` (planar G-code Core
export):

- Rotates closed and Prusa seam-gap near-closed contour loops to the point
  nearest the active nozzle position while preserving loop winding direction,
  exact arc length, original seam gap length, and local extrusion rate ``dE/dL``.
- Groups concentric perimeters into nested wall stacks (preserving inner/outer
  printing order inside every stack) and orders independent stacks/islands
  greedily from the previous path end.
- Routes any remaining non-local intra-part travel along the shorter safe wall
  centerline arc instead of cutting across deposited interiors or concave bays,
  falling back to ``HoleSafeTravelRouter`` when endpoints do not share a ring.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import importlib
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep

from .external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from .honeycomb_pathing import HoleSafeTravelRouter, solid_geometry_at_z
from .prusa_short_infill import (
    PrusaLayerMotion,
    _default_motions,
    _last_deposit_index,
)
from .stl_io import Mesh


_SETUP_ROLES = frozenset({"brim", "raft", "skirt", "support", "support_interface"})
_SUPPORT_ONLY_ROLES = frozenset({"support", "support_interface"})
_PERIMETER_ROLES = frozenset({"inner_contour", "outer_contour"})
_DEDUP_EPS_MM = 1e-9
_MIN_SEG_MM = 1e-6


@dataclass(frozen=True, slots=True)
class PrusaLayerContinuityReport:
    """Compact audit summary attached to job metadata when paths are adjusted."""

    changed_layers: list[int]
    seam_rotated_layers: list[int]
    seam_rotated_count: int
    reordered_layers: list[int]
    routed_travel_layers: list[int]
    boundary_routed_travel_count: int
    max_interlayer_jump_before_mm: float
    max_interlayer_jump_after_mm: float

    def to_metadata(self) -> dict[str, object]:
        return {
            "changed_layers": list(self.changed_layers),
            "seam_rotated_layers": list(self.seam_rotated_layers),
            "seam_rotated_count": int(self.seam_rotated_count),
            "reordered_layers": list(self.reordered_layers),
            "routed_travel_layers": list(self.routed_travel_layers),
            "boundary_routed_travel_count": int(self.boundary_routed_travel_count),
            "max_interlayer_jump_before_mm": round(float(self.max_interlayer_jump_before_mm), 4),
            "max_interlayer_jump_after_mm": round(float(self.max_interlayer_jump_after_mm), 4),
        }


class _TravelRing:
    """Float64 closed ring helper for exact projection and shortest boundary arc."""

    def __init__(self, coords_xy: np.ndarray, poly_index: int) -> None:
        raw = np.asarray(coords_xy, dtype=np.float64)[:, :2]
        self.poly_index = int(poly_index)
        if len(raw) < 3:
            self.coords = raw
            self.cum = np.zeros(len(raw), dtype=np.float64)
            self.length = 0.0
            self.line = LineString()
            return
        if float(np.hypot(raw[0, 0] - raw[-1, 0], raw[0, 1] - raw[-1, 1])) > 1e-12:
            raw = np.vstack((raw, raw[0:1]))
        keep = [0]
        for idx in range(1, len(raw) - 1):
            if float(np.hypot(raw[idx, 0] - raw[keep[-1], 0], raw[idx, 1] - raw[keep[-1], 1])) > _DEDUP_EPS_MM:
                keep.append(idx)
        keep.append(len(raw) - 1)
        cleaned = raw[keep]
        if len(cleaned) < 4:
            self.coords = cleaned
            self.cum = np.zeros(len(cleaned), dtype=np.float64)
            self.length = 0.0
            self.line = LineString()
            return
        deltas = np.diff(cleaned, axis=0)
        lens = np.hypot(deltas[:, 0], deltas[:, 1])
        self.coords = cleaned
        self.cum = np.concatenate(([0.0], np.cumsum(lens)))
        self.length = float(self.cum[-1])
        self.line = LineString(cleaned) if self.length > _MIN_SEG_MM else LineString()

    def project(self, pt_xy: tuple[float, float]) -> tuple[float, float]:
        if self.length <= _MIN_SEG_MM:
            return 0.0, float("inf")
        p = Point(float(pt_xy[0]), float(pt_xy[1]))
        s_val = float(self.line.project(p)) % self.length
        q = self.line.interpolate(s_val)
        return s_val, math.hypot(float(q.x) - float(pt_xy[0]), float(q.y) - float(pt_xy[1]))

    def point_at(self, s_val: float) -> tuple[float, float]:
        q = self.line.interpolate(float(s_val) % self.length)
        return (float(q.x), float(q.y))

    def shortest_arc(self, s0: float, s1: float, tol: float) -> tuple[list[tuple[float, float]], float]:
        total = self.length
        if total <= _MIN_SEG_MM:
            return [], 0.0
        s0 = float(s0) % total
        s1 = float(s1) % total
        fwd_len = (s1 - s0) % total
        bwd_len = total - fwd_len
        if fwd_len <= bwd_len:
            return self._forward_arc(s0, fwd_len, tol), float(fwd_len)
        rev = self._forward_arc(s1, bwd_len, tol)
        rev.reverse()
        return rev, float(bwd_len)

    def _forward_arc(self, start_s: float, span: float, tol: float) -> list[tuple[float, float]]:
        total = self.length
        eps = max(float(tol), 1e-6)
        p_start = self.point_at(start_s)
        if span <= eps:
            return [p_start]
        end_s = start_s + span
        pts: list[tuple[float, float]] = [p_start]
        v_s = self.cum[1:]
        v_xy = self.coords[1:]
        if end_s > total:
            v_s = np.concatenate((v_s, v_s + total))
            v_xy = np.vstack((v_xy, v_xy))
        mask = (v_s > start_s + eps) & (v_s < end_s - eps)
        for vx, vy in v_xy[mask]:
            fx, fy = float(vx), float(vy)
            if math.hypot(fx - pts[-1][0], fy - pts[-1][1]) > eps:
                pts.append((fx, fy))
        p_end = self.point_at(end_s)
        if math.hypot(p_end[0] - pts[-1][0], p_end[1] - pts[-1][1]) > eps:
            pts.append(p_end)
        return pts


class LayerTravelContext:
    """Per-layer solid geometry, boundary travel rings, and hole-safe router."""

    def __init__(
        self,
        solid,
        *,
        line_width: float,
        tolerance: float,
        perimeter_count: int = 1,
        shortest_safe: bool = False,
    ) -> None:
        self.solid = solid
        self.line_width = max(float(line_width), 1e-3)
        self.tolerance = max(float(tolerance), 1e-6)
        self.perimeter_count = max(0, int(perimeter_count))
        self.shortest_safe = bool(shortest_safe)
        self.polygons = extract_solid_polygons(solid)
        self._prep_solid = (
            prep(solid.buffer(max(self.tolerance * 10.0, 0.05)))
            if solid is not None and not solid.is_empty
            else None
        )
        self._rings: list[_TravelRing] = []
        self._has_holes = False
        half_w = 0.5 * self.line_width
        for p_idx, poly in enumerate(self.polygons):
            if poly.interiors:
                self._has_holes = True
            inset_polys: list[Polygon] = []
            try:
                inset = poly.buffer(-half_w, join_style="mitre", mitre_limit=4.0)
                inset_polys = extract_solid_polygons(inset)
            except Exception:
                inset_polys = []
            if len(inset_polys) == 1 and inset_polys[0].area > 0.1 * poly.area:
                ring_sources = [inset_polys[0].exterior, *inset_polys[0].interiors]
            else:
                ring_sources = [poly.exterior, *poly.interiors]
            for linear_ring in ring_sources:
                ring = _TravelRing(np.asarray(linear_ring.coords, dtype=np.float64), p_idx)
                if ring.length > self.tolerance:
                    self._rings.append(ring)
        self._hole_router: HoleSafeTravelRouter | None = None

    def _get_hole_router(self) -> HoleSafeTravelRouter | None:
        if self.solid is None or self.solid.is_empty:
            return None
        if self._hole_router is None:
            spacing = max(self.line_width * 0.5, self.tolerance * 10.0, 0.25)
            self._hole_router = HoleSafeTravelRouter(self.solid, {}, spacing_mm=spacing)
        return self._hole_router

    def route_xy(
        self,
        start_xy: np.ndarray | tuple[float, float],
        end_xy: np.ndarray | tuple[float, float],
        *,
        prefer_boundary: bool = True,
    ) -> tuple[list[tuple[float, float]], bool]:
        """Return ``(xy_polyline, used_boundary_arc)`` avoiding holes and crossings."""

        start = (float(start_xy[0]), float(start_xy[1]))
        end = (float(end_xy[0]), float(end_xy[1]))
        direct_len = math.hypot(end[0] - start[0], end[1] - start[1])
        if direct_len <= self.tolerance or self.solid is None or self.solid.is_empty:
            return [start, end], False

        direct_line = LineString((start, end))
        hole_router = self._get_hole_router() if self._has_holes else None
        hole_safe = True if hole_router is None else bool(hole_router.allows(direct_line))
        inside_solid = True if self._prep_solid is None else bool(self._prep_solid.covers(direct_line))

        local_tol = max(2.5 * self.line_width, 3.0)
        if direct_len <= local_tol and hole_safe and inside_solid:
            return [start, end], False

        if self.shortest_safe and hole_safe and inside_solid:
            # In minimum-travel mode, any direct chord that stays completely
            # inside the solid and clear of all holes is already the shortest
            # safe travel—never detour along the exterior wall.
            return [start, end], False

        interior_threshold = max(3.0 * self.line_width, 6.0)
        want_boundary = prefer_boundary and (
            not inside_solid
            or not hole_safe
            or ((not self.shortest_safe) and direct_len > interior_threshold)
        )
        boundary_candidate: tuple[list[tuple[float, float]], float] | None = None
        if want_boundary and self._rings:
            ring_margin = max((max(1, self.perimeter_count) + 2.5) * self.line_width, 4.5)
            both_inside = bool(
                self._prep_solid is not None
                and self._prep_solid.covers(Point(start))
                and self._prep_solid.covers(Point(end))
            )
            best_pts: list[tuple[float, float]] | None = None
            best_len = float("inf")
            for ring in self._rings:
                s0, d0 = ring.project(start)
                if d0 > ring_margin:
                    continue
                s1, d1 = ring.project(end)
                if d1 > ring_margin:
                    continue
                arc_pts, arc_len = ring.shortest_arc(s0, s1, self.tolerance)
                if not arc_pts or arc_len <= self.tolerance:
                    continue
                max_ratio = 6.0 if (not inside_solid or not hole_safe) else 4.0
                if arc_len > max_ratio * direct_len:
                    continue
                cand = _dedupe_xy_tuples([start, *arc_pts, end], self.tolerance)
                if len(cand) < 2:
                    continue
                # Verify radial links from endpoints onto the ring stay safe.
                link_a = LineString((start, arc_pts[0])) if math.hypot(arc_pts[0][0] - start[0], arc_pts[0][1] - start[1]) > self.tolerance else None
                link_b = LineString((arc_pts[-1], end)) if math.hypot(end[0] - arc_pts[-1][0], end[1] - arc_pts[-1][1]) > self.tolerance else None
                if hole_router is not None:
                    if link_a is not None and not hole_router.allows(link_a):
                        continue
                    if link_b is not None and not hole_router.allows(link_b):
                        continue
                if both_inside and self._prep_solid is not None:
                    if link_a is not None and not self._prep_solid.covers(link_a):
                        continue
                    if link_b is not None and not self._prep_solid.covers(link_b):
                        continue
                cand_len = _polyline_xy_length(cand)
                # Only treat a boundary arc as an improvement over a safe direct
                # segment when it actually departs from the straight chord.
                if inside_solid and hole_safe and len(cand) <= 2:
                    continue
                if cand_len < best_len:
                    best_len = cand_len
                    best_pts = cand
            if best_pts is not None:
                if not self.shortest_safe:
                    return best_pts, len(best_pts) > 2
                boundary_candidate = (best_pts, best_len)

        alt_candidates: list[tuple[list[tuple[float, float]], float, bool]] = []
        if boundary_candidate is not None:
            alt_candidates.append((boundary_candidate[0], boundary_candidate[1], len(boundary_candidate[0]) > 2))

        if not hole_safe:
            router = self._get_hole_router()
            if router is not None:
                try:
                    routed = router.route(start, end)
                except RuntimeError:
                    routed = None
                if routed is not None and len(routed) >= 2:
                    routed_xy = [(float(p[0]), float(p[1])) for p in routed]
                    if not self.shortest_safe:
                        return routed_xy, False
                    if self._prep_solid is None or inside_solid or self._prep_solid.covers(LineString(routed_xy)):
                        alt_candidates.append((routed_xy, _polyline_xy_length(routed_xy), False))

        # Direct chord exits a concave exterior bay between two points on the
        # same polygon: try routing inside the solid grid.
        if not inside_solid and self._same_polygon_within(start, end, max(self.line_width, 1.0)):
            router = self._get_hole_router()
            if router is not None:
                try:
                    grid_route = router._grid_router().route(start, end)
                except Exception:
                    grid_route = None
                if (
                    grid_route is not None
                    and len(grid_route) >= 2
                    and (self._prep_solid is None or self._prep_solid.covers(LineString(grid_route)))
                ):
                    grid_xy = [(float(p[0]), float(p[1])) for p in grid_route]
                    if not self.shortest_safe:
                        return grid_xy, False
                    alt_candidates.append((grid_xy, _polyline_xy_length(grid_xy), False))

        if alt_candidates:
            best_xy, _, used_b = min(alt_candidates, key=lambda item: item[1])
            return best_xy, used_b

        return [start, end], False

    def _same_polygon_within(
        self, start: tuple[float, float], end: tuple[float, float], margin: float
    ) -> bool:
        pa, pb = Point(start), Point(end)
        for poly in self.polygons:
            if float(poly.distance(pa)) <= margin and float(poly.distance(pb)) <= margin:
                return True
        return False

    def route_points(
        self,
        start_xy: np.ndarray | tuple[float, float],
        end_xy: np.ndarray | tuple[float, float],
        z_value: float,
        reference_point: np.ndarray,
        *,
        prefer_boundary: bool = True,
    ) -> tuple[np.ndarray, bool]:
        xy, used_boundary = self.route_xy(start_xy, end_xy, prefer_boundary=prefer_boundary)
        return _xy_tuples_to_array(xy, z_value, reference_point), used_boundary


def extract_solid_polygons(geometry) -> list[Polygon]:
    """Return non-degenerate 2D polygons from any Shapely geometry."""

    if geometry is None or geometry.is_empty:
        return []
    gtype = geometry.geom_type
    if gtype == "Polygon":
        return [geometry] if float(geometry.area) > 1e-8 else []
    if gtype in ("MultiPolygon", "GeometryCollection"):
        out: list[Polygon] = []
        for item in geometry.geoms:
            out.extend(extract_solid_polygons(item))
        return out
    return []


def slice_layer_solid(
    oriented_mesh: Mesh | None,
    layer_z: float,
    *,
    layer_height: float,
    tolerance: float,
    raft_z_shift: float = 0.0,
    xy_compensation_mm: float = 0.0,
    elephant_foot_mm: float = 0.0,
    is_first_part_layer: bool = False,
):
    """Slice ``oriented_mesh`` at mid-layer Z with fallback to top-of-layer Z."""

    if oriented_mesh is None:
        return None
    tol = max(float(tolerance), 1e-6)
    part_z = float(layer_z) - float(raft_z_shift)
    mid_z = max(part_z - 0.5 * max(float(layer_height), 0.0), tol)
    solid = None
    for query_z in (mid_z, part_z):
        if query_z <= 0.0:
            continue
        try:
            candidate = solid_geometry_at_z(oriented_mesh, query_z, tol)
        except ValueError:
            candidate = None
        if candidate is not None and not candidate.is_empty:
            solid = candidate
            break
    if solid is None or solid.is_empty:
        return None
    delta = float(xy_compensation_mm)
    if is_first_part_layer and elephant_foot_mm > 0.0:
        delta -= float(elephant_foot_mm)
    if abs(delta) > 1e-9:
        try:
            solid = solid.buffer(delta, join_style="mitre")
        except Exception:
            return solid
        if solid is None or solid.is_empty:
            return None
    return solid


def _parse_closed_or_seam_gap_ring(
    points: np.ndarray,
    extrusion: np.ndarray | None,
    *,
    line_width: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, float] | None:
    """Reconstruct a clean closed ring from a closed or seam-gap Prusa loop.

    Returns ``(ring_pts, ring_de_or_none, ring_lens, original_gap)`` where
    ``ring_pts`` has shape ``[M, C]`` (``M >= 3`` unique vertices with implicit
    closing edge ``ring_pts[-1] -> ring_pts[0]``), or ``None`` if the path is
    open or degenerate.
    """

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] < 3:
        return None
    if not np.isfinite(pts[:, :3]).all():
        return None
    ext: np.ndarray | None = None
    if extrusion is not None:
        ext = np.asarray(extrusion, dtype=np.float64)
        if ext.ndim != 1 or ext.shape[0] != pts.shape[0] or not np.isfinite(ext).all():
            return None
        raw_de = np.diff(ext)
        if bool(np.any(raw_de < -1e-6)):
            return None
    else:
        raw_de = None

    raw_deltas = np.diff(pts[:, :2], axis=0)
    raw_lens = np.hypot(raw_deltas[:, 0], raw_deltas[:, 1])
    if raw_de is not None and bool(np.any((raw_lens <= 1e-8) & (raw_de > 1e-12))):
        return None

    # Deduplicate consecutive zero-length XY points without losing profile data.
    keep_pts = [pts[0]]
    seg_de_list: list[float] = []
    seg_len_list: list[float] = []
    for i in range(len(raw_lens)):
        seg_l = float(raw_lens[i])
        de_val = 0.0 if raw_de is None else max(0.0, float(raw_de[i]))
        if seg_l <= _DEDUP_EPS_MM:
            continue
        keep_pts.append(pts[i + 1])
        seg_len_list.append(seg_l)
        seg_de_list.append(de_val)

    if len(keep_pts) < 4:
        return None
    clean_pts = np.asarray(keep_pts, dtype=np.float64)
    seg_lens = np.asarray(seg_len_list, dtype=np.float64)
    seg_de = np.asarray(seg_de_list, dtype=np.float64) if ext is not None else None
    total_len = float(seg_lens.sum())
    if total_len <= max(1e-3, float(tolerance) * 10.0):
        return None

    gap = float(math.hypot(clean_pts[-1, 0] - clean_pts[0, 0], clean_pts[-1, 1] - clean_pts[0, 1]))
    max_seam_gap = max(0.30 * float(line_width), float(tolerance) * 10.0, 1e-4)
    if gap > max_seam_gap or gap > 0.10 * total_len:
        return None

    if gap <= _MIN_SEG_MM:
        ring_pts = clean_pts[:-1]
        if len(ring_pts) < 3:
            return None
        return ring_pts, seg_de, seg_lens, 0.0

    # Near-closed loop with Prusa seam_gap_distance (~15% nozzle diameter).
    last_len = float(seg_lens[-1])
    if last_len <= _MIN_SEG_MM:
        return None
    u_last_x = (clean_pts[-1, 0] - clean_pts[-2, 0]) / last_len
    u_last_y = (clean_pts[-1, 1] - clean_pts[-2, 1]) / last_len
    u_gap_x = (clean_pts[0, 0] - clean_pts[-1, 0]) / gap
    u_gap_y = (clean_pts[0, 1] - clean_pts[-1, 1]) / gap
    dot = u_last_x * u_gap_x + u_last_y * u_gap_y
    if dot <= -0.2:
        return None

    cross = abs(u_last_x * u_gap_y - u_last_y * u_gap_x)
    r_close = 0.0 if seg_de is None else float(seg_de[-1]) / last_len
    if cross <= 1e-3 and dot > 0.0 and len(clean_pts) >= 4:
        # Restore the trimmed tail directly onto the final collinear edge so no
        # artificial seam-cut stub vertex remains at the old seam location.
        ring_pts = clean_pts[:-1]
        new_lens = seg_lens.copy()
        new_lens[-1] = float(math.hypot(ring_pts[0, 0] - ring_pts[-1, 0], ring_pts[0, 1] - ring_pts[-1, 1]))
        new_de = None
        if seg_de is not None:
            new_de = seg_de.copy()
            new_de[-1] = float(seg_de[-1]) + gap * r_close
        return ring_pts, new_de, new_lens, gap

    ring_pts = clean_pts
    new_lens = np.append(seg_lens, gap)
    new_de = None if seg_de is None else np.append(seg_de, gap * r_close)
    return ring_pts, new_de, new_lens, gap


def _nearest_on_ring(
    ring_pts: np.ndarray,
    ring_lens: np.ndarray,
    target_xy: tuple[float, float],
    *,
    line_width: float,
    tolerance: float = 1e-4,
    snap_to_vertex: bool = False,
) -> tuple[bool, int, float, float]:
    """Return ``(split_edge, index, t, distance)`` for nearest point on ring.

    Under minimum-travel planning ``snap_to_vertex`` is False so the loop enters
    at the true geometric projection instead of detouring up to ~1 mm to a
    corner vertex.
    """

    tx, ty = float(target_xy[0]), float(target_xy[1])
    m = int(ring_pts.shape[0])
    v_dists = np.hypot(ring_pts[:, 0] - tx, ring_pts[:, 1] - ty)
    best_v_idx = int(np.argmin(v_dists))
    best_v_dist = float(v_dists[best_v_idx])

    a = ring_pts[:, :2]
    b = np.roll(a, -1, axis=0)
    ab = b - a
    ab2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    ap_x = tx - a[:, 0]
    ap_y = ty - a[:, 1]
    t_arr = np.clip((ap_x * ab[:, 0] + ap_y * ab[:, 1]) / np.maximum(ab2, 1e-18), 0.0, 1.0)
    proj_x = a[:, 0] + t_arr * ab[:, 0]
    proj_y = a[:, 1] + t_arr * ab[:, 1]
    e_dists = np.hypot(proj_x - tx, proj_y - ty)
    best_e_idx = int(np.argmin(e_dists))
    best_e_dist = float(e_dists[best_e_idx])
    best_t = float(t_arr[best_e_idx])

    if snap_to_vertex:
        vertex_snap_gain = min(0.5 * float(line_width), 1.0)
        if best_v_dist <= best_e_dist + vertex_snap_gain:
            return False, best_v_idx, 0.0, best_v_dist
        end_margin = max(0.25 * float(line_width), 0.2)
    else:
        if best_v_dist <= best_e_dist + 1e-9:
            return False, best_v_idx, 0.0, best_v_dist
        end_margin = max(float(tolerance) * 10.0, 0.01)
    edge_len = float(ring_lens[best_e_idx])
    if best_t * edge_len <= end_margin:
        return False, best_e_idx, 0.0, float(v_dists[best_e_idx])
    if (1.0 - best_t) * edge_len <= end_margin:
        nxt = (best_e_idx + 1) % m
        return False, nxt, 0.0, float(v_dists[nxt])
    return True, best_e_idx, best_t, best_e_dist


def _materialize_rotated_ring(
    ring_pts: np.ndarray,
    ring_de: np.ndarray | None,
    orig_gap: float,
    orig_points: np.ndarray,
    orig_extrusion: np.ndarray | None,
    *,
    split_edge: bool,
    idx: int,
    t_val: float,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    m = int(ring_pts.shape[0])
    if not split_edge:
        order = list(range(idx, m)) + list(range(0, idx))
        out_pts = np.vstack((ring_pts[order], ring_pts[idx : idx + 1]))
        out_de = (
            None
            if ring_de is None
            else np.concatenate((ring_de[idx:], ring_de[:idx]))
        )
    else:
        nxt = (idx + 1) % m
        q_row = (1.0 - t_val) * ring_pts[idx] + t_val * ring_pts[nxt]
        order = list(range(nxt, m)) + list(range(0, nxt))
        out_pts = np.vstack((q_row[None, :], ring_pts[order], q_row[None, :]))
        out_de = (
            None
            if ring_de is None
            else np.concatenate(
                (
                    [(1.0 - t_val) * float(ring_de[idx])],
                    ring_de[idx + 1 :],
                    ring_de[:idx],
                    [t_val * float(ring_de[idx])],
                )
            )
        )

    if orig_gap > _MIN_SEG_MM:
        pts_list = [out_pts[i].copy() for i in range(out_pts.shape[0])]
        de_list = None if out_de is None else [float(v) for v in out_de.tolist()]
        remaining = float(orig_gap)
        while remaining > 1e-9 and len(pts_list) >= 2:
            seg_l = math.hypot(
                float(pts_list[-1][0] - pts_list[-2][0]),
                float(pts_list[-1][1] - pts_list[-2][1]),
            )
            if seg_l <= _MIN_SEG_MM:
                if len(pts_list) <= 2:
                    return orig_points, orig_extrusion, False
                pts_list.pop()
                if de_list is not None:
                    de_list.pop()
                continue
            if remaining >= seg_l - 1e-5:
                if len(pts_list) <= 3:
                    return orig_points, orig_extrusion, False
                pts_list.pop()
                if de_list is not None:
                    de_list.pop()
                remaining -= seg_l
            else:
                frac = (seg_l - remaining) / seg_l
                pts_list[-1] = pts_list[-2] + frac * (pts_list[-1] - pts_list[-2])
                if de_list is not None:
                    de_list[-1] = max(0.0, de_list[-1] * frac)
                remaining = 0.0
        out_pts = np.asarray(pts_list, dtype=np.float64)
        out_de = None if de_list is None else np.asarray(de_list, dtype=np.float64)

    if out_pts.shape[0] < 3:
        return orig_points, orig_extrusion, False
    check_lens = np.hypot(np.diff(out_pts[:, 0]), np.diff(out_pts[:, 1]))
    if bool(np.any(check_lens <= _MIN_SEG_MM)):
        return orig_points, orig_extrusion, False
    if out_de is not None:
        if out_de.shape[0] != out_pts.shape[0] - 1 or bool(np.any(out_de < -1e-9)):
            return orig_points, orig_extrusion, False
        out_de = np.maximum(out_de, 0.0)
        start_e = float(orig_extrusion[0]) if orig_extrusion is not None else 0.0
        out_ext = start_e + np.concatenate(([0.0], np.cumsum(out_de)))
    else:
        out_ext = None
    return out_pts, out_ext, True


def _best_between_on_ring(
    ring_pts: np.ndarray,
    ring_lens: np.ndarray,
    prev_xy: tuple[float, float],
    next_xy: tuple[float, float],
    *,
    tolerance: float,
) -> tuple[bool, int, float, float]:
    """Find ``S`` on ring minimizing ``|prev_xy - S| + |S - next_xy|``."""

    ax, ay = float(prev_xy[0]), float(prev_xy[1])
    bx, by = float(next_xy[0]), float(next_xy[1])
    m = int(ring_pts.shape[0])
    a = ring_pts[:, :2]
    b = np.roll(a, -1, axis=0)
    ab = b - a

    # Evaluate true convex minimum on each edge via golden-section search
    # seeded with endpoints, projections of A/B, and chord intersection if any.
    best_e_idx = 0
    best_t = 0.0
    best_cost = float("inf")
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    ab_dx = bx - ax
    ab_dy = by - ay

    for i in range(m):
        p0x, p0y = float(a[i, 0]), float(a[i, 1])
        dx, dy = float(ab[i, 0]), float(ab[i, 1])
        len2 = dx * dx + dy * dy
        if len2 <= 1e-18:
            c = math.hypot(p0x - ax, p0y - ay) + math.hypot(bx - p0x, by - p0y)
            if c < best_cost:
                best_cost = c
                best_e_idx = i
                best_t = 0.0
            continue

        def _f(t: float) -> float:
            qx = p0x + t * dx
            qy = p0y + t * dy
            return math.hypot(qx - ax, qy - ay) + math.hypot(bx - qx, by - qy)

        # Check exact chord-edge intersection first (achieves lower bound |AB|).
        denom = dx * ab_dy - dy * ab_dx
        if abs(denom) > 1e-12:
            rx, ry = ax - p0x, ay - p0y
            t_hit = (rx * ab_dy - ry * ab_dx) / denom
            u_hit = (rx * dy - ry * dx) / denom
            if -1e-9 <= t_hit <= 1.0 + 1e-9 and -1e-9 <= u_hit <= 1.0 + 1e-9:
                t_c = min(1.0, max(0.0, t_hit))
                c = _f(t_c)
                if c < best_cost:
                    best_cost = c
                    best_e_idx = i
                    best_t = t_c
                continue

        # Golden-section search on strictly/weakly convex distance sum.
        lo, hi = 0.0, 1.0
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        f1 = _f(c1)
        f2 = _f(c2)
        for _ in range(18):
            if f1 <= f2:
                hi = c2
                c2 = c1
                f2 = f1
                c1 = hi - phi * (hi - lo)
                f1 = _f(c1)
            else:
                lo = c1
                c1 = c2
                f1 = f2
                c2 = lo + phi * (hi - lo)
                f2 = _f(c2)
        t_cand = 0.5 * (lo + hi)
        c_cand = _f(t_cand)
        for t_end in (0.0, 1.0):
            c_end = _f(t_end)
            if c_end <= c_cand:
                c_cand = c_end
                t_cand = t_end
        if c_cand < best_cost:
            best_cost = c_cand
            best_e_idx = i
            best_t = t_cand

    edge_len = float(ring_lens[best_e_idx])
    end_margin = max(float(tolerance) * 10.0, 0.01)
    if best_t * edge_len <= end_margin:
        p0x, p0y = float(a[best_e_idx, 0]), float(a[best_e_idx, 1])
        c0 = math.hypot(p0x - ax, p0y - ay) + math.hypot(bx - p0x, by - p0y)
        return False, best_e_idx, 0.0, c0
    if (1.0 - best_t) * edge_len <= end_margin:
        nxt = (best_e_idx + 1) % m
        p1x, p1y = float(a[nxt, 0]), float(a[nxt, 1])
        c1 = math.hypot(p1x - ax, p1y - ay) + math.hypot(bx - p1x, by - p1y)
        return False, nxt, 0.0, c1
    return True, best_e_idx, best_t, best_cost


def rotate_contour_loop_near_xy(
    points: np.ndarray,
    extrusion: np.ndarray | None,
    target_xy: tuple[float, float] | np.ndarray,
    *,
    line_width: float,
    tolerance: float,
    snap_to_vertex: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Rotate a closed or seam-gap contour loop to start nearest ``target_xy``.

    Preserves winding direction, total printed arc length, seam gap length,
    and per-segment extrusion rate ``dE/dL``.  Returns ``(points, extrusion,
    False)`` untouched if the path is open, degenerate, or already optimal.
    """

    parsed = _parse_closed_or_seam_gap_ring(
        points, extrusion, line_width=line_width, tolerance=tolerance
    )
    if parsed is None:
        return points, extrusion, False
    ring_pts, ring_de, ring_lens, orig_gap = parsed
    tx, ty = float(target_xy[0]), float(target_xy[1])
    orig_dist = math.hypot(float(points[0, 0]) - tx, float(points[0, 1]) - ty)
    split_edge, idx, t_val, best_dist = _nearest_on_ring(
        ring_pts,
        ring_lens,
        (tx, ty),
        line_width=line_width,
        tolerance=tolerance,
        snap_to_vertex=snap_to_vertex,
    )
    min_gain = max(float(tolerance) * 10.0, 0.01)
    if best_dist >= orig_dist - min_gain:
        return points, extrusion, False
    return _materialize_rotated_ring(
        ring_pts,
        ring_de,
        orig_gap,
        points,
        extrusion,
        split_edge=split_edge,
        idx=idx,
        t_val=t_val,
    )


def rotate_closed_loop_for_between(
    points: np.ndarray,
    extrusion: np.ndarray | None,
    prev_xy: tuple[float, float] | np.ndarray | None,
    next_xy: tuple[float, float] | np.ndarray | None,
    *,
    line_width: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Rotate a closed loop to minimize ``|prev_xy - S| + |S - next_xy|``."""

    if prev_xy is None and next_xy is None:
        return points, extrusion, False
    if prev_xy is None:
        assert next_xy is not None
        return rotate_contour_loop_near_xy(
            points, extrusion, next_xy, line_width=line_width, tolerance=tolerance
        )
    if next_xy is None:
        return rotate_contour_loop_near_xy(
            points, extrusion, prev_xy, line_width=line_width, tolerance=tolerance
        )
    parsed = _parse_closed_or_seam_gap_ring(
        points, extrusion, line_width=line_width, tolerance=tolerance
    )
    if parsed is None:
        return points, extrusion, False
    ring_pts, ring_de, ring_lens, orig_gap = parsed
    ax, ay = float(prev_xy[0]), float(prev_xy[1])
    bx, by = float(next_xy[0]), float(next_xy[1])
    orig_cost = (
        math.hypot(float(points[0, 0]) - ax, float(points[0, 1]) - ay)
        + math.hypot(float(points[-1, 0]) - bx, float(points[-1, 1]) - by)
    )
    split_edge, idx, t_val, best_cost = _best_between_on_ring(
        ring_pts, ring_lens, (ax, ay), (bx, by), tolerance=tolerance
    )
    min_gain = max(float(tolerance) * 10.0, 0.01)
    if best_cost >= orig_cost - min_gain:
        return points, extrusion, False
    return _materialize_rotated_ring(
        ring_pts,
        ring_de,
        orig_gap,
        points,
        extrusion,
        split_edge=split_edge,
        idx=idx,
        t_val=t_val,
    )


def reverse_open_path_with_extrusion(
    points: np.ndarray,
    extrusion: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reverse an open path while preserving cumulative ``E[0]`` and local ``dE/dL``."""

    rev_pts = np.asarray(points, dtype=np.float64)[::-1].copy()
    if extrusion is None:
        return rev_pts, None
    ext = np.asarray(extrusion, dtype=np.float64)
    if ext.ndim != 1 or ext.shape[0] != rev_pts.shape[0]:
        return rev_pts, None
    rev_de = np.maximum(np.diff(ext)[::-1], 0.0)
    rev_ext = float(ext[0]) + np.concatenate(([0.0], np.cumsum(rev_de)))
    return rev_pts, rev_ext


def _loop_nearest_distance(
    points: np.ndarray,
    extrusion: np.ndarray | None,
    target_xy: tuple[float, float],
    *,
    line_width: float,
    tolerance: float,
) -> float | None:
    parsed = _parse_closed_or_seam_gap_ring(
        points, extrusion, line_width=line_width, tolerance=tolerance
    )
    if parsed is None:
        return None
    ring_pts, _, ring_lens, _ = parsed
    _, _, _, dist = _nearest_on_ring(
        ring_pts,
        ring_lens,
        target_xy,
        line_width=line_width,
        tolerance=tolerance,
        snap_to_vertex=False,
    )
    return float(dist)


def _paths_concentric_adjacent(
    path_a: np.ndarray,
    path_b: np.ndarray,
    max_gap: float,
) -> bool:
    xy_a = path_a[:, :2]
    xy_b = path_b[:, :2]
    if (
        float(xy_a[:, 0].max()) + max_gap < float(xy_b[:, 0].min())
        or float(xy_b[:, 0].max()) + max_gap < float(xy_a[:, 0].min())
        or float(xy_a[:, 1].max()) + max_gap < float(xy_b[:, 1].min())
        or float(xy_b[:, 1].max()) + max_gap < float(xy_a[:, 1].min())
    ):
        return False
    return float(LineString(xy_a).distance(LineString(xy_b))) <= max_gap


def _split_perimeter_stacks(
    indices: list[int],
    paths: list[np.ndarray],
    roles: list[str],
    line_width: float,
) -> list[list[int]]:
    """Group a contiguous perimeter run into nested wall stacks.

    Preserves exact intra-stack printing order (both ``inner* -> outer`` and
    first-layer ``outer -> inner*``) while separating independent holes and
    outer boundaries so stacks can be visited in nearest-neighbor order.
    """

    if len(indices) <= 1:
        return [list(indices)] if indices else []
    max_gap = max(2.5 * float(line_width), 4.0)
    stacks: list[list[int]] = []
    cur: list[int] = [indices[0]]
    cur_has_outer = roles[indices[0]] == "outer_contour"
    cur_has_inner = roles[indices[0]] == "inner_contour"
    cur_started_outer = cur_has_outer

    for dep_idx in indices[1:]:
        role = roles[dep_idx]
        is_outer = role == "outer_contour"
        can_join = False
        if is_outer:
            # An outer contour closes an inner* stack; never merge two outers.
            if not cur_has_outer:
                can_join = _paths_concentric_adjacent(paths[cur[-1]], paths[dep_idx], max_gap)
        else:
            # An inner contour continues inner* (before outer) or outer -> inner*.
            if (not cur_has_outer) or cur_started_outer:
                can_join = _paths_concentric_adjacent(paths[cur[-1]], paths[dep_idx], max_gap)
        if can_join:
            cur.append(dep_idx)
            cur_has_outer = cur_has_outer or is_outer
            cur_has_inner = cur_has_inner or (not is_outer)
        else:
            stacks.append(cur)
            cur = [dep_idx]
            cur_has_outer = is_outer
            cur_has_inner = not is_outer
            cur_started_outer = is_outer
    stacks.append(cur)
    return stacks


def assign_paths_to_solid_polygons(
    paths: list[np.ndarray],
    indices: list[int],
    solid_polygons: list[Polygon],
) -> list[tuple[int, list[int]]]:
    """Bucket deposit ``indices`` into their nearest solid polygon.

    Returns ``[(poly_index, [dep_indices...]), ...]`` in order of first
    appearance in ``indices``.
    """

    if not indices or len(solid_polygons) <= 1:
        return [(0, list(indices))] if indices else []
    buckets: dict[int, list[int]] = {}
    order: list[int] = []
    for dep_idx in indices:
        xy = np.asarray(paths[dep_idx], dtype=np.float64)[:, :2]
        mid = xy[len(xy) // 2]
        mp = Point(float(mid[0]), float(mid[1]))
        best_poly = min(
            range(len(solid_polygons)),
            key=lambda j: float(solid_polygons[j].distance(mp)),
        )
        if float(solid_polygons[best_poly].distance(mp)) > 1e-4 and len(xy) >= 2:
            line = LineString(xy)
            best_poly = min(
                range(len(solid_polygons)),
                key=lambda j: float(solid_polygons[j].distance(line)),
            )
        if best_poly not in buckets:
            buckets[best_poly] = []
            order.append(best_poly)
        buckets[best_poly].append(dep_idx)
    return [(poly_idx, buckets[poly_idx]) for poly_idx in order]


def order_islands_nearest(
    island_items: list[tuple[int, list[int]]],
    paths: list[np.ndarray],
    extrusion: list[np.ndarray | None],
    roles: list[str],
    start_xy: tuple[float, float] | None,
    *,
    line_width: float,
    tolerance: float,
    allow_seam_rotate: bool,
    allow_reverse_open: bool = False,
) -> list[tuple[int, list[int]]]:
    """Order multi-island deposit buckets greedily from ``start_xy``."""

    if len(island_items) <= 1:
        return list(island_items)
    remaining = list(island_items)
    ordered: list[tuple[int, list[int]]] = []
    cur_xy = start_xy
    while remaining:
        if cur_xy is None:
            chosen_pos = 0
            predicted_exit = (
                float(paths[remaining[0][1][-1]][-1, 0]),
                float(paths[remaining[0][1][-1]][-1, 1]),
            )
        else:
            def _island_dist_and_exit(item: tuple[int, list[int]]) -> tuple[float, tuple[float, float]]:
                dep_list = item[1]
                best = float("inf")
                best_exit = (
                    float(paths[dep_list[-1]][-1, 0]),
                    float(paths[dep_list[-1]][-1, 1]),
                )
                for dep_idx in dep_list:
                    p = paths[dep_idx]
                    r = roles[dep_idx]
                    e = extrusion[dep_idx] if dep_idx < len(extrusion) else None
                    if allow_seam_rotate and r not in _SETUP_ROLES:
                        parsed = _parse_closed_or_seam_gap_ring(
                            p, e, line_width=line_width, tolerance=tolerance
                        )
                        if parsed is not None:
                            ring_pts, _, ring_lens, _ = parsed
                            sp, ri, tv, ld = _nearest_on_ring(
                                ring_pts,
                                ring_lens,
                                cur_xy,
                                line_width=line_width,
                                tolerance=tolerance,
                                snap_to_vertex=False,
                            )
                            if ld < best:
                                best = ld
                                if not sp:
                                    ex_pt = ring_pts[ri]
                                else:
                                    nxt = (ri + 1) % int(ring_pts.shape[0])
                                    ex_pt = (1.0 - tv) * ring_pts[ri] + tv * ring_pts[nxt]
                                # If the island only contains this loop, exit == rotated seam.
                                if len(dep_list) == 1:
                                    best_exit = (float(ex_pt[0]), float(ex_pt[1]))
                            continue
                    d_fwd = math.hypot(float(p[0, 0]) - cur_xy[0], float(p[0, 1]) - cur_xy[1])
                    if d_fwd < best:
                        best = d_fwd
                        if len(dep_list) == 1:
                            best_exit = (float(p[-1, 0]), float(p[-1, 1]))
                    if allow_reverse_open and r not in _PERIMETER_ROLES and _can_reverse_extrusion(e, len(p)):
                        d_rev = math.hypot(float(p[-1, 0]) - cur_xy[0], float(p[-1, 1]) - cur_xy[1])
                        if d_rev + 1e-6 < best:
                            best = d_rev
                            if len(dep_list) == 1:
                                best_exit = (float(p[0, 0]), float(p[0, 1]))
                return best, best_exit

            scored = [_island_dist_and_exit(item) for item in remaining]
            chosen_pos = min(range(len(remaining)), key=lambda i: scored[i][0])
            predicted_exit = scored[chosen_pos][1]
        chosen = remaining.pop(chosen_pos)
        ordered.append(chosen)
        cur_xy = predicted_exit
    return ordered


def _deposit_execution_order(layer: PrusaLayerMotion) -> tuple[list[int], list[int], dict[tuple[int, int], list[int]], list[int]]:
    """Extract ordered deposit indices and original between-deposit travels."""

    deposit_count = len(layer.paths)
    motions = (
        list(layer.motions)
        if layer.motions
        else _default_motions(deposit_count, len(layer.travel))
    )
    dep_order: list[int] = []
    seen_deps: set[int] = set()
    leading_travels: list[int] = []
    between_travels: dict[tuple[int, int], list[int]] = {}
    pending: list[int] = []
    last_dep: int | None = None
    for motion in motions:
        kind = motion.get("kind")
        index = motion.get("index")
        if not isinstance(index, int):
            continue
        if kind == "travel":
            if 0 <= index < len(layer.travel):
                pending.append(index)
        elif kind == "deposit" and 0 <= index < deposit_count and index not in seen_deps:
            seen_deps.add(index)
            if last_dep is None:
                leading_travels = list(pending)
            elif pending:
                between_travels[(last_dep, index)] = list(pending)
            pending = []
            dep_order.append(index)
            last_dep = index
    trailing_travels = list(pending)
    for idx in range(deposit_count):
        if idx not in seen_deps:
            dep_order.append(idx)
    return dep_order, leading_travels, between_travels, trailing_travels


def _split_setup_and_part_spans(
    dep_order: list[int], roles: list[str]
) -> list[tuple[bool, list[int]]]:
    """Split ``dep_order`` into alternating ``(is_setup, [dep_indices...])`` spans."""

    spans: list[tuple[bool, list[int]]] = []
    for dep_idx in dep_order:
        is_setup = roles[dep_idx] in _SETUP_ROLES
        if spans and spans[-1][0] == is_setup:
            spans[-1][1].append(dep_idx)
        else:
            spans.append((is_setup, [dep_idx]))
    return spans


def _optimize_perimeter_run(
    run_indices: list[int],
    paths: list[np.ndarray],
    extrusions: list[np.ndarray | None],
    roles: list[str],
    start_xy: tuple[float, float] | None,
    *,
    line_width: float,
    tolerance: float,
    allow_seam_rotate: bool,
    next_target_xy: tuple[float, float] | None = None,
) -> tuple[list[int], dict[int, tuple[np.ndarray, np.ndarray | None]], tuple[float, float] | None, int, bool]:
    """Order nested perimeter stacks and rotate seams toward active nozzle."""

    stacks = _split_perimeter_stacks(run_indices, paths, roles, line_width)
    remaining = list(stacks)
    ordered_indices: list[int] = []
    updates: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    cur_xy = start_xy
    rotated_count = 0

    while remaining:
        if cur_xy is None or len(remaining) == 1:
            chosen_pos = 0
        else:
            def _stack_entry_dist(stack: list[int]) -> float:
                first_idx = stack[0]
                p = paths[first_idx]
                e = extrusions[first_idx] if first_idx < len(extrusions) else None
                if allow_seam_rotate:
                    ld = _loop_nearest_distance(
                        p, e, cur_xy, line_width=line_width, tolerance=tolerance
                    )
                    if ld is not None:
                        return ld
                return math.hypot(float(p[0, 0]) - cur_xy[0], float(p[0, 1]) - cur_xy[1])

            chosen_pos = min(range(len(remaining)), key=lambda i: _stack_entry_dist(remaining[i]))
        stack = remaining.pop(chosen_pos)
        is_last_stack = not remaining
        for pos_in_stack, dep_idx in enumerate(stack):
            p = paths[dep_idx]
            e = extrusions[dep_idx] if dep_idx < len(extrusions) else None
            is_last_in_run = is_last_stack and (pos_in_stack == len(stack) - 1)
            if allow_seam_rotate and (cur_xy is not None or (is_last_in_run and next_target_xy is not None)):
                if is_last_in_run and next_target_xy is not None:
                    rp, re_, did_rot = rotate_closed_loop_for_between(
                        p, e, cur_xy, next_target_xy, line_width=line_width, tolerance=tolerance
                    )
                else:
                    assert cur_xy is not None
                    rp, re_, did_rot = rotate_contour_loop_near_xy(
                        p, e, cur_xy, line_width=line_width, tolerance=tolerance
                    )
                if did_rot:
                    updates[dep_idx] = (rp, re_)
                    p = rp
                    rotated_count += 1
            ordered_indices.append(dep_idx)
            cur_xy = (float(p[-1, 0]), float(p[-1, 1]))

    reordered = ordered_indices != run_indices
    return ordered_indices, updates, cur_xy, rotated_count, reordered


def _optimize_infill_run(
    run_indices: list[int],
    paths: list[np.ndarray],
    extrusions: list[np.ndarray | None],
    start_xy: tuple[float, float] | None,
    *,
    line_width: float,
    tolerance: float,
    allow_reverse_and_rotate: bool,
    exit_candidates: Sequence[tuple[float, float]] | None = None,
) -> tuple[list[int], dict[int, tuple[np.ndarray, np.ndarray | None]], tuple[float, float] | None, int, bool]:
    """Optimize ordering and orientation of a contiguous infill run for min travel."""

    if not run_indices:
        return [], {}, start_xy, 0, False

    min_gain = max(float(tolerance) * 10.0, 0.01)

    def _exit_cost(pt_xy: tuple[float, float]) -> float:
        if not exit_candidates:
            return 0.0
        return min(math.hypot(float(cx) - pt_xy[0], float(cy) - pt_xy[1]) for cx, cy in exit_candidates)

    if len(run_indices) == 1:
        dep_idx = run_indices[0]
        p = paths[dep_idx]
        e = extrusions[dep_idx] if dep_idx < len(extrusions) else None
        if allow_reverse_and_rotate and (start_xy is not None or exit_candidates):
            parsed = _parse_closed_or_seam_gap_ring(
                p, e, line_width=line_width, tolerance=tolerance
            )
            if parsed is not None:
                if exit_candidates:
                    best_exit_pt = min(
                        exit_candidates,
                        key=lambda c: (
                            (math.hypot(float(c[0]) - start_xy[0], float(c[1]) - start_xy[1]) if start_xy else 0.0)
                            + (_loop_nearest_distance(p, e, (float(c[0]), float(c[1])), line_width=line_width, tolerance=tolerance) or 0.0)
                        ),
                    )
                    rp, re_, did_rot = rotate_closed_loop_for_between(
                        p, e, start_xy, best_exit_pt, line_width=line_width, tolerance=tolerance
                    )
                else:
                    assert start_xy is not None
                    rp, re_, did_rot = rotate_contour_loop_near_xy(
                        p, e, start_xy, line_width=line_width, tolerance=tolerance
                    )
                if did_rot:
                    return [dep_idx], {dep_idx: (rp, re_)}, (float(rp[-1, 0]), float(rp[-1, 1])), 1, True
                return [dep_idx], {}, (float(p[-1, 0]), float(p[-1, 1])), 0, False
            c_fwd = (
                (math.hypot(float(p[0, 0]) - start_xy[0], float(p[0, 1]) - start_xy[1]) if start_xy is not None else 0.0)
                + _exit_cost((float(p[-1, 0]), float(p[-1, 1])))
            )
            c_rev = (
                (math.hypot(float(p[-1, 0]) - start_xy[0], float(p[-1, 1]) - start_xy[1]) if start_xy is not None else 0.0)
                + _exit_cost((float(p[0, 0]), float(p[0, 1])))
            )
            if c_rev + min_gain < c_fwd and _can_reverse_extrusion(e, len(p)):
                rv_p, rv_e = reverse_open_path_with_extrusion(p, e)
                return [dep_idx], {dep_idx: (rv_p, rv_e)}, (float(rv_p[-1, 0]), float(rv_p[-1, 1])), 0, True
        return [dep_idx], {}, (float(p[-1, 0]), float(p[-1, 1])), 0, False

    # Measure original transition length across the run.
    orig_cost = 0.0
    orig_first = 0.0
    prev_pt = start_xy
    for pos, dep_idx in enumerate(run_indices):
        p = paths[dep_idx]
        if prev_pt is not None:
            d = math.hypot(float(p[0, 0]) - prev_pt[0], float(p[0, 1]) - prev_pt[1])
            orig_cost += d
            if pos == 0:
                orig_first = d
        prev_pt = (float(p[-1, 0]), float(p[-1, 1]))
    if prev_pt is not None:
        orig_cost += _exit_cost(prev_pt)

    all_open_reversible = all(
        _can_reverse_extrusion(
            extrusions[idx] if idx < len(extrusions) else None, len(paths[idx])
        )
        and _parse_closed_or_seam_gap_ring(
            paths[idx],
            extrusions[idx] if idx < len(extrusions) else None,
            line_width=line_width,
            tolerance=tolerance,
        )
        is None
        for idx in run_indices
    )
    can_exact_dp = (
        allow_reverse_and_rotate
        and start_xy is not None
        and 2 <= len(run_indices) <= 10
        and all_open_reversible
    )

    cand_order: list[int] = []
    cand_updates: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    cand_cost = 0.0
    cand_first = 0.0
    rotated_count = 0
    cur_xy = start_xy

    if can_exact_dp and start_xy is not None:
        m = len(run_indices)
        entries = [
            (
                (float(paths[idx][0, 0]), float(paths[idx][0, 1])),
                (float(paths[idx][-1, 0]), float(paths[idx][-1, 1])),
            )
            for idx in run_indices
        ]
        exits = [
            (
                (float(paths[idx][-1, 0]), float(paths[idx][-1, 1])),
                (float(paths[idx][0, 0]), float(paths[idx][0, 1])),
            )
            for idx in run_indices
        ]
        trans = [[[[0.0, 0.0], [0.0, 0.0]] for _ in range(m)] for _ in range(m)]
        for i in range(m):
            for di in (0, 1):
                ex_x, ex_y = exits[i][di]
                for j in range(m):
                    if i == j:
                        continue
                    for dj in (0, 1):
                        en_x, en_y = entries[j][dj]
                        trans[i][j][di][dj] = math.hypot(en_x - ex_x, en_y - ex_y)
        full_mask = (1 << m) - 1
        inf = float("inf")
        dp = [[[inf, inf] for _ in range(m)] for _ in range(1 << m)]
        parent: list[list[list[tuple[int, int] | None]]] = [
            [[None, None] for _ in range(m)] for _ in range(1 << m)
        ]
        for i in range(m):
            for di in (0, 1):
                en_x, en_y = entries[i][di]
                dp[1 << i][i][di] = math.hypot(en_x - start_xy[0], en_y - start_xy[1])
        for mask in range(1, full_mask + 1):
            for i in range(m):
                if not (mask & (1 << i)):
                    continue
                for di in (0, 1):
                    c = dp[mask][i][di]
                    if c == inf:
                        continue
                    rem = full_mask ^ mask
                    bit = rem
                    while bit:
                        lsb = bit & -bit
                        j = lsb.bit_length() - 1
                        bit ^= lsb
                        nxt = mask | lsb
                        for dj in (0, 1):
                            cand = c + trans[i][j][di][dj]
                            if cand + 1e-6 < dp[nxt][j][dj]:
                                dp[nxt][j][dj] = cand
                                parent[nxt][j][dj] = (i, di)
        best_cost = inf
        best_end = (0, 0)
        for i in range(m):
            for di in (0, 1):
                total_c = dp[full_mask][i][di] + _exit_cost(exits[i][di])
                if total_c + 1e-6 < best_cost:
                    best_cost = total_c
                    best_end = (i, di)
        seq: list[tuple[int, bool]] = []
        mask = full_mask
        ci, cd = best_end
        while True:
            seq.append((ci, bool(cd)))
            prev = parent[mask][ci][cd]
            if prev is None:
                break
            mask ^= 1 << ci
            ci, cd = prev
        seq.reverse()
        for local_i, rev in seq:
            dep_idx = run_indices[local_i]
            p = paths[dep_idx]
            e = extrusions[dep_idx] if dep_idx < len(extrusions) else None
            if rev:
                rp, re_ = reverse_open_path_with_extrusion(p, e)
                cand_updates[dep_idx] = (rp, re_)
                p = rp
            assert cur_xy is not None
            step_d = math.hypot(float(p[0, 0]) - cur_xy[0], float(p[0, 1]) - cur_xy[1])
            if not cand_order:
                cand_first = step_d
            cand_cost += step_d
            cand_order.append(dep_idx)
            cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
        if cur_xy is not None:
            cand_cost += _exit_cost(cur_xy)
    else:
        remaining = list(run_indices)
        while remaining:
            if cur_xy is None:
                dep_idx = remaining.pop(0)
                p = paths[dep_idx]
                cand_order.append(dep_idx)
                cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
                continue
            best_pos = 0
            best_mode = "fwd"  # "fwd" | "rev" | "rot"
            best_d = float("inf")
            for pos, dep_idx in enumerate(remaining):
                p = paths[dep_idx]
                e = extrusions[dep_idx] if dep_idx < len(extrusions) else None
                if allow_reverse_and_rotate:
                    ld = _loop_nearest_distance(
                        p, e, cur_xy, line_width=line_width, tolerance=tolerance
                    )
                    if ld is not None:
                        if ld < best_d:
                            best_d = ld
                            best_pos = pos
                            best_mode = "rot"
                        continue
                d_fwd = math.hypot(float(p[0, 0]) - cur_xy[0], float(p[0, 1]) - cur_xy[1])
                if d_fwd < best_d:
                    best_d = d_fwd
                    best_pos = pos
                    best_mode = "fwd"
                if allow_reverse_and_rotate and _can_reverse_extrusion(e, len(p)):
                    d_rev = math.hypot(float(p[-1, 0]) - cur_xy[0], float(p[-1, 1]) - cur_xy[1])
                    if d_rev + 1e-6 < best_d:
                        best_d = d_rev
                        best_pos = pos
                        best_mode = "rev"
            dep_idx = remaining.pop(best_pos)
            p = paths[dep_idx]
            e = extrusions[dep_idx] if dep_idx < len(extrusions) else None
            if best_mode == "rot":
                rp, re_, did_rot = rotate_contour_loop_near_xy(
                    p, e, cur_xy, line_width=line_width, tolerance=tolerance
                )
                if did_rot:
                    cand_updates[dep_idx] = (rp, re_)
                    p = rp
                    rotated_count += 1
            elif best_mode == "rev":
                rp, re_ = reverse_open_path_with_extrusion(p, e)
                cand_updates[dep_idx] = (rp, re_)
                p = rp
            step_d = math.hypot(float(p[0, 0]) - cur_xy[0], float(p[0, 1]) - cur_xy[1])
            if not cand_order:
                cand_first = step_d
            cand_cost += step_d
            cand_order.append(dep_idx)
            cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
        if cur_xy is not None:
            cand_cost += _exit_cost(cur_xy)

        # Bounded 2-opt orientation-aware refinement for larger (>10) open runs.
        if (
            allow_reverse_and_rotate
            and all_open_reversible
            and 10 < len(cand_order) <= 80
            and start_xy is not None
        ):
            def _best_orient(order_list: list[int]) -> tuple[list[bool], float]:
                inf_v = float("inf")
                prev_c = [
                    math.hypot(float(paths[order_list[0]][0, 0]) - start_xy[0], float(paths[order_list[0]][0, 1]) - start_xy[1]),
                    math.hypot(float(paths[order_list[0]][-1, 0]) - start_xy[0], float(paths[order_list[0]][-1, 1]) - start_xy[1]),
                ]
                backs: list[list[int]] = []
                for idx_a, idx_b in zip(order_list, order_list[1:]):
                    pa, pb = paths[idx_a], paths[idx_b]
                    exa = ((float(pa[-1, 0]), float(pa[-1, 1])), (float(pa[0, 0]), float(pa[0, 1])))
                    enb = ((float(pb[0, 0]), float(pb[0, 1])), (float(pb[-1, 0]), float(pb[-1, 1])))
                    cc = [inf_v, inf_v]
                    bb = [0, 0]
                    for db in (0, 1):
                        for da in (0, 1):
                            val = prev_c[da] + math.hypot(enb[db][0] - exa[da][0], enb[db][1] - exa[da][1])
                            if val < cc[db]:
                                cc[db] = val
                                bb[db] = da
                    prev_c = cc
                    backs.append(bb)
                last_p = paths[order_list[-1]]
                end_costs = [
                    prev_c[0] + _exit_cost((float(last_p[-1, 0]), float(last_p[-1, 1]))),
                    prev_c[1] + _exit_cost((float(last_p[0, 0]), float(last_p[0, 1]))),
                ]
                cur_d = 0 if end_costs[0] <= end_costs[1] else 1
                total = end_costs[cur_d]
                dirs = [bool(cur_d)]
                for bb in reversed(backs):
                    cur_d = bb[cur_d]
                    dirs.append(bool(cur_d))
                dirs.reverse()
                return dirs, total

            best_order = list(cand_order)
            best_dirs, best_total = _best_orient(best_order)
            improved = True
            passes = 0
            while improved and passes < 3:
                improved = False
                passes += 1
                n_ord = len(best_order)
                for i in range(n_ord - 1):
                    for j in range(i + 2, n_ord + 1):
                        trial = best_order[:i] + list(reversed(best_order[i:j])) + best_order[j:]
                        t_dirs, t_cost = _best_orient(trial)
                        if t_cost + 1e-4 < best_total:
                            best_order = trial
                            best_dirs = t_dirs
                            best_total = t_cost
                            improved = True
            if best_total + 1e-4 < cand_cost:
                cand_order = best_order
                cand_updates = {}
                cand_cost = best_total
                cur_xy = start_xy
                for pos_i, (dep_idx, rev) in enumerate(zip(cand_order, best_dirs)):
                    p = paths[dep_idx]
                    e = extrusions[dep_idx] if dep_idx < len(extrusions) else None
                    if rev:
                        rp, re_ = reverse_open_path_with_extrusion(p, e)
                        cand_updates[dep_idx] = (rp, re_)
                        p = rp
                    if pos_i == 0:
                        cand_first = math.hypot(float(p[0, 0]) - start_xy[0], float(p[0, 1]) - start_xy[1])
                    cur_xy = (float(p[-1, 0]), float(p[-1, 1]))

    entry_improved = (
        start_xy is not None
        and cand_first + max(float(line_width), 2.0) < orig_first
        and cand_cost <= orig_cost + 1e-6
    )
    if cand_cost + min_gain < orig_cost or entry_improved:
        changed_order = cand_order != run_indices or any(
            not np.array_equal(cand_updates[i][0], paths[i])
            for i in cand_updates
        )
        return cand_order, cand_updates, cur_xy, rotated_count, changed_order

    last_orig = paths[run_indices[-1]]
    return list(run_indices), {}, (float(last_orig[-1, 0]), float(last_orig[-1, 1])), 0, False


def _can_reverse_extrusion(extrusion: np.ndarray | None, n_pts: int) -> bool:
    if extrusion is None:
        return True
    ext = np.asarray(extrusion, dtype=np.float64)
    if ext.ndim != 1 or ext.shape[0] != n_pts or not np.isfinite(ext).all():
        return False
    return bool(np.all(np.diff(ext) >= -1e-6))


def _rebuild_layer_with_order(
    layer: PrusaLayerMotion,
    *,
    new_dep_order: list[int],
    updates: dict[int, tuple[np.ndarray, np.ndarray | None]],
    leading_travels: list[int],
    between_travels: dict[tuple[int, int], list[int]],
    trailing_travels: list[int],
    prev_layer_end_xy: np.ndarray | None,
    prev_layer_end_changed: bool,
    travel_ctx: LayerTravelContext | None,
    line_width: float,
    tolerance: float,
    route_existing_long_travels: bool,
    shortest_safe: bool = False,
) -> tuple[PrusaLayerMotion, bool, int]:
    """Assemble synchronized ``paths/extrusion/roles/travel/motions`` for one layer."""

    endpoint_tol = max(float(tolerance) * 10.0, 1e-4)
    new_paths: list[np.ndarray] = []
    new_extrusions: list[np.ndarray | None] = []
    new_roles: list[str] = []
    for old_idx in new_dep_order:
        if old_idx in updates:
            p, e = updates[old_idx]
            new_paths.append(np.asarray(p, dtype=np.float64))
            new_extrusions.append(None if e is None else np.asarray(e, dtype=np.float64))
        else:
            new_paths.append(np.asarray(layer.paths[old_idx], dtype=np.float64).copy())
            raw_e = layer.extrusion[old_idx] if old_idx < len(layer.extrusion) else None
            new_extrusions.append(None if raw_e is None else np.asarray(raw_e, dtype=np.float64).copy())
        new_roles.append(layer.roles[old_idx])

    new_travel: list[np.ndarray] = []
    new_motions: list[dict[str, object]] = []
    travels_changed = False
    boundary_routed_count = 0
    long_chord_tol = max(3.0 * float(line_width), 6.0)

    def _copy_travels(t_indices: list[int]) -> None:
        for t_idx in t_indices:
            new_motions.append({"kind": "travel", "index": len(new_travel)})
            new_travel.append(np.asarray(layer.travel[t_idx], dtype=np.float64).copy())

    def _emit_routed(start_xy: tuple[float, float], target_pt: np.ndarray) -> None:
        nonlocal travels_changed, boundary_routed_count
        tz = float(target_pt[2])
        if travel_ctx is not None:
            pts, used_boundary = travel_ctx.route_points(
                start_xy, (float(target_pt[0]), float(target_pt[1])), tz, target_pt
            )
            if used_boundary:
                boundary_routed_count += 1
        else:
            pts = _xy_tuples_to_array(
                [start_xy, (float(target_pt[0]), float(target_pt[1]))], tz, target_pt
            )
        new_motions.append({"kind": "travel", "index": len(new_travel)})
        new_travel.append(pts)
        travels_changed = True

    def _existing_travel_length(t_indices: list[int]) -> float:
        total = 0.0
        for t_idx in t_indices:
            arr = np.asarray(layer.travel[t_idx], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 2:
                total += float(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])).sum())
        return total

    def _should_reroute_existing(t_indices: list[int], s_xy: tuple[float, float], e_xy: tuple[float, float]) -> bool:
        if not route_existing_long_travels or travel_ctx is None or not t_indices:
            return False
        direct_len = math.hypot(e_xy[0] - s_xy[0], e_xy[1] - s_xy[1])
        line = LineString((s_xy, e_xy))
        inside_solid = travel_ctx._prep_solid is None or bool(travel_ctx._prep_solid.covers(line))
        hole_safe = True
        if travel_ctx._has_holes:
            hr = travel_ctx._get_hole_router()
            if hr is not None and not hr.allows(line):
                hole_safe = False
        if shortest_safe:
            # Straighten multi-point detours whenever the direct chord is safe,
            # and reroute any existing polyline that leaves the solid or crosses a hole.
            orig_len = _existing_travel_length(t_indices)
            if inside_solid and hole_safe:
                return orig_len > direct_len + max(float(tolerance) * 10.0, 0.05)
            for t_idx in t_indices:
                arr = np.asarray(layer.travel[t_idx], dtype=np.float64)
                if arr.ndim != 2 or arr.shape[0] < 2:
                    continue
                t_line = LineString(arr[:, :2])
                if travel_ctx._prep_solid is not None and not travel_ctx._prep_solid.covers(t_line):
                    return True
                if travel_ctx._has_holes:
                    hr = travel_ctx._get_hole_router()
                    if hr is not None and not hr.allows(t_line):
                        return True
            return orig_len > direct_len + max(float(tolerance) * 10.0, 0.05)
        if len(t_indices) != 1:
            return False
        t_pts = np.asarray(layer.travel[t_indices[0]], dtype=np.float64)
        if t_pts.ndim != 2 or t_pts.shape[0] < 2:
            return False
        if t_pts.shape[0] > 2:
            # Already a multi-point detour (e.g. Prusa avoid_crossing); keep
            # unless endpoints drifted or it dips outside solid / into a hole.
            return False
        if direct_len <= max(2.5 * float(line_width), 3.0):
            return False
        if not inside_solid or not hole_safe:
            return True
        return direct_len > long_chord_tol

    orig_first_old = (
        _deposit_execution_order(layer)[0][0] if layer.paths else None
    )
    for new_pos, old_idx in enumerate(new_dep_order):
        target_pt = new_paths[new_pos][0]
        target_xy = (float(target_pt[0]), float(target_pt[1]))
        if new_pos == 0:
            first_moved = (old_idx != orig_first_old) or (
                old_idx in updates
                and float(np.hypot(*(target_pt[:2] - layer.paths[old_idx][0, :2]))) > endpoint_tol
            )
            if prev_layer_end_xy is None:
                # Layer 0 (or first resin layer): preserve external startup
                # travel untouched unless the very first deposit start moved or
                # shortest_safe can safely straighten an internal detour.
                if leading_travels:
                    lead_start_xy = (
                        float(layer.travel[leading_travels[0]][0, 0]),
                        float(layer.travel[leading_travels[0]][0, 1]),
                    )
                    if first_moved:
                        _emit_routed(lead_start_xy, target_pt)
                    elif shortest_safe and _should_reroute_existing(leading_travels, lead_start_xy, target_xy):
                        cand_xy, used_boundary = travel_ctx.route_xy(lead_start_xy, target_xy)  # type: ignore[union-attr]
                        if _polyline_xy_length(cand_xy) + 1e-4 < _existing_travel_length(leading_travels):
                            new_motions.append({"kind": "travel", "index": len(new_travel)})
                            new_travel.append(_xy_tuples_to_array(cand_xy, float(target_pt[2]), target_pt))
                            travels_changed = True
                            if used_boundary:
                                boundary_routed_count += 1
                        else:
                            _copy_travels(leading_travels)
                    else:
                        _copy_travels(leading_travels)
            else:
                prev_xy = (float(prev_layer_end_xy[0]), float(prev_layer_end_xy[1]))
                gap = math.hypot(target_xy[0] - prev_xy[0], target_xy[1] - prev_xy[1])
                existing_matches = (
                    bool(leading_travels)
                    and not first_moved
                    and not prev_layer_end_changed
                    and math.hypot(
                        float(layer.travel[leading_travels[0]][0, 0]) - prev_xy[0],
                        float(layer.travel[leading_travels[0]][0, 1]) - prev_xy[1],
                    ) <= endpoint_tol
                    and math.hypot(
                        float(layer.travel[leading_travels[-1]][-1, 0]) - target_xy[0],
                        float(layer.travel[leading_travels[-1]][-1, 1]) - target_xy[1],
                    ) <= endpoint_tol
                )
                if gap <= endpoint_tol:
                    if leading_travels:
                        travels_changed = True
                elif existing_matches and not _should_reroute_existing(leading_travels, prev_xy, target_xy):
                    _copy_travels(leading_travels)
                else:
                    if existing_matches and travel_ctx is not None:
                        cand_xy, used_boundary = travel_ctx.route_xy(prev_xy, target_xy)
                        if (
                            (not shortest_safe and len(cand_xy) <= 2)
                            or (
                                shortest_safe
                                and _polyline_xy_length(cand_xy) + 1e-4 >= _existing_travel_length(leading_travels)
                                and (
                                    travel_ctx._prep_solid is None
                                    or all(
                                        travel_ctx._prep_solid.covers(LineString(np.asarray(layer.travel[ti], dtype=np.float64)[:, :2]))
                                        for ti in leading_travels
                                    )
                                )
                            )
                        ):
                            _copy_travels(leading_travels)
                        else:
                            new_motions.append({"kind": "travel", "index": len(new_travel)})
                            new_travel.append(_xy_tuples_to_array(cand_xy, float(target_pt[2]), target_pt))
                            travels_changed = True
                            if used_boundary:
                                boundary_routed_count += 1
                    else:
                        _emit_routed(prev_xy, target_pt)
        else:
            prev_old = new_dep_order[new_pos - 1]
            prev_pt = new_paths[new_pos - 1][-1]
            prev_xy = (float(prev_pt[0]), float(prev_pt[1]))
            gap = math.hypot(target_xy[0] - prev_xy[0], target_xy[1] - prev_xy[1])
            pair_travels = between_travels.get((prev_old, old_idx), [])
            prev_end_moved = prev_old in updates and float(
                np.hypot(*(prev_pt[:2] - layer.paths[prev_old][-1, :2]))
            ) > endpoint_tol
            curr_start_moved = old_idx in updates and float(
                np.hypot(*(target_pt[:2] - layer.paths[old_idx][0, :2]))
            ) > endpoint_tol
            existing_ok = (
                bool(pair_travels)
                and not prev_end_moved
                and not curr_start_moved
                and math.hypot(
                    float(layer.travel[pair_travels[0]][0, 0]) - prev_xy[0],
                    float(layer.travel[pair_travels[0]][0, 1]) - prev_xy[1],
                ) <= endpoint_tol
                and math.hypot(
                    float(layer.travel[pair_travels[-1]][-1, 0]) - target_xy[0],
                    float(layer.travel[pair_travels[-1]][-1, 1]) - target_xy[1],
                ) <= endpoint_tol
            )
            if gap <= endpoint_tol:
                if pair_travels:
                    travels_changed = True
            elif existing_ok and not _should_reroute_existing(pair_travels, prev_xy, target_xy):
                _copy_travels(pair_travels)
            elif existing_ok and travel_ctx is not None:
                cand_xy, used_boundary = travel_ctx.route_xy(prev_xy, target_xy)
                if (
                    (not shortest_safe and len(cand_xy) <= 2)
                    or (
                        shortest_safe
                        and _polyline_xy_length(cand_xy) + 1e-4 >= _existing_travel_length(pair_travels)
                        and (
                            travel_ctx._prep_solid is None
                            or all(
                                travel_ctx._prep_solid.covers(LineString(np.asarray(layer.travel[ti], dtype=np.float64)[:, :2]))
                                for ti in pair_travels
                            )
                        )
                    )
                ):
                    _copy_travels(pair_travels)
                else:
                    new_motions.append({"kind": "travel", "index": len(new_travel)})
                    new_travel.append(_xy_tuples_to_array(cand_xy, float(target_pt[2]), target_pt))
                    travels_changed = True
                    if used_boundary:
                        boundary_routed_count += 1
            elif pair_travels or prev_end_moved or curr_start_moved or (
                new_dep_order[new_pos - 1] + 1 != old_idx
            ):
                _emit_routed(prev_xy, target_pt)
            else:
                # No original travel existed between adjacent untouched paths.
                pass
        new_motions.append({"kind": "deposit", "index": new_pos})

    if trailing_travels:
        last_old = new_dep_order[-1]
        orig_last = _last_deposit_index(
            layer.motions if layer.motions else _default_motions(len(layer.paths), len(layer.travel)),
            len(layer.paths),
        )
        last_moved = (last_old != orig_last) or (
            last_old in updates
            and float(np.hypot(*(new_paths[-1][-1, :2] - layer.paths[last_old][-1, :2]))) > endpoint_tol
        )
        if not last_moved:
            _copy_travels(trailing_travels)
        else:
            travels_changed = True

    order_changed = new_dep_order != list(range(len(layer.paths)))
    if not updates and not order_changed and not travels_changed:
        return layer, False, 0

    return (
        PrusaLayerMotion(
            layer_index=layer.layer_index,
            paths=new_paths,
            extrusion=new_extrusions,
            roles=new_roles,
            travel=new_travel,
            motions=new_motions,
        ),
        True,
        boundary_routed_count,
    )


def reanchor_layer_perimeters(
    layer: PrusaLayerMotion,
    *,
    prev_layer_end_xy: np.ndarray | None,
    solid,
    line_width: float,
    tolerance: float,
    seam_position: str = "nearest",
    perimeter_count: int = 1,
    prev_layer_end_changed: bool = False,
    min_travel: bool = True,
    shortest_safe: bool = False,
) -> tuple[PrusaLayerMotion, bool]:
    """Re-order perimeter stacks and rotate contour seams on one layer.

    When ``min_travel`` is enabled, it acts as the lowest-level routing rule and
    always permits seam rotation regardless of ``seam_position``.
    """

    if not min_travel:
        return layer, False
    deposit_count = len(layer.paths)
    if deposit_count == 0 or len(layer.roles) != deposit_count:
        return layer, False

    allow_seam_rotate = True
    dep_order, leading_t, between_t, trailing_t = _deposit_execution_order(layer)
    solid_polys = extract_solid_polygons(solid)
    spans = _split_setup_and_part_spans(dep_order, layer.roles)

    cur_xy: tuple[float, float] | None = (
        None
        if prev_layer_end_xy is None
        else (float(prev_layer_end_xy[0]), float(prev_layer_end_xy[1]))
    )
    new_dep_order: list[int] = []
    updates: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}

    for span_pos, (is_setup, span_indices) in enumerate(spans):
        if is_setup:
            for setup_pos, dep_idx in enumerate(span_indices):
                p = layer.paths[dep_idx]
                e = layer.extrusion[dep_idx] if dep_idx < len(layer.extrusion) else None
                if allow_seam_rotate and cur_xy is not None:
                    next_pt = None
                    if setup_pos + 1 < len(span_indices):
                        np_arr = layer.paths[span_indices[setup_pos + 1]]
                        next_pt = (float(np_arr[0, 0]), float(np_arr[0, 1]))
                    rp, re_, did_rot = rotate_closed_loop_for_between(
                        p, e, cur_xy, next_pt, line_width=line_width, tolerance=tolerance
                    )
                    if did_rot:
                        updates[dep_idx] = (rp, re_)
                        p = rp
                new_dep_order.append(dep_idx)
                cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
            continue
        islands = assign_paths_to_solid_polygons(layer.paths, span_indices, solid_polys)
        islands = order_islands_nearest(
            islands,
            layer.paths,
            layer.extrusion,
            layer.roles,
            cur_xy,
            line_width=line_width,
            tolerance=tolerance,
            allow_seam_rotate=allow_seam_rotate,
        )
        for isl_pos, (_, island_indices) in enumerate(islands):
            pos = 0
            while pos < len(island_indices):
                dep_idx = island_indices[pos]
                if layer.roles[dep_idx] in _PERIMETER_ROLES:
                    end_pos = pos + 1
                    while end_pos < len(island_indices) and layer.roles[island_indices[end_pos]] in _PERIMETER_ROLES:
                        end_pos += 1
                    run = island_indices[pos:end_pos]
                    next_target_xy: tuple[float, float] | None = None
                    if end_pos < len(island_indices) and layer.roles[island_indices[end_pos]] != "infill":
                        np_arr = layer.paths[island_indices[end_pos]]
                        next_target_xy = (float(np_arr[0, 0]), float(np_arr[0, 1]))
                    ord_run, run_upd, cur_xy, _, _ = _optimize_perimeter_run(
                        run,
                        layer.paths,
                        layer.extrusion,
                        layer.roles,
                        cur_xy,
                        line_width=line_width,
                        tolerance=tolerance,
                        allow_seam_rotate=allow_seam_rotate,
                        next_target_xy=next_target_xy,
                    )
                    new_dep_order.extend(ord_run)
                    updates.update(run_upd)
                    pos = end_pos
                else:
                    new_dep_order.append(dep_idx)
                    p = layer.paths[dep_idx]
                    cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
                    pos += 1

    travel_ctx = (
        LayerTravelContext(
            solid,
            line_width=line_width,
            tolerance=tolerance,
            perimeter_count=perimeter_count,
            shortest_safe=shortest_safe,
        )
        if solid is not None and not solid.is_empty
        else None
    )
    updated, changed, _ = _rebuild_layer_with_order(
        layer,
        new_dep_order=new_dep_order,
        updates=updates,
        leading_travels=leading_t,
        between_travels=between_t,
        trailing_travels=trailing_t,
        prev_layer_end_xy=prev_layer_end_xy,
        prev_layer_end_changed=prev_layer_end_changed,
        travel_ctx=travel_ctx,
        line_width=line_width,
        tolerance=tolerance,
        route_existing_long_travels=False,
        shortest_safe=shortest_safe,
    )
    return updated, changed


def _max_interlayer_jump_mm(layers: list[PrusaLayerMotion]) -> float:
    prev_end: np.ndarray | None = None
    worst = 0.0
    for layer in layers:
        if not layer.paths:
            continue
        dep_order, _, _, _ = _deposit_execution_order(layer)
        if not dep_order:
            continue
        first_xy = np.asarray(layer.paths[dep_order[0]][0, :2], dtype=np.float64)
        if prev_end is not None:
            d = float(math.hypot(first_xy[0] - prev_end[0], first_xy[1] - prev_end[1]))
            if d > worst:
                worst = d
        prev_end = np.asarray(layer.paths[dep_order[-1]][-1, :2], dtype=np.float64)
    return worst


def optimize_prusa_layer_continuity_layers(
    layers: list[PrusaLayerMotion],
    *,
    oriented_mesh: Mesh | None,
    config,
    zigzag_replaced_layers: set[int] | frozenset[int] = frozenset(),
    zigzag_sealed_layers: set[int] | frozenset[int] = frozenset(),
    route_boundary_travels: bool = True,
    initial_start_xy: tuple[float, float] | np.ndarray | None = None,
    after_resin_layer_end_xy: Callable[
        [int, np.ndarray | None, tuple[float, float] | None, Sequence[int]],
        np.ndarray | None,
    ]
    | None = None,
    next_layer_exit_candidates: Callable[
        [int, Sequence[int]],
        Sequence[tuple[float, float]] | None,
    ]
    | None = None,
) -> tuple[list[PrusaLayerMotion], PrusaLayerContinuityReport]:
    """Optimize cross-layer and intra-layer seam/travel continuity for Prusa."""

    if not layers:
        return (
            layers,
            PrusaLayerContinuityReport([], [], 0, [], [], 0, 0.0, 0.0),
        )

    line_width = float(config.line_width)
    tolerance = float(config.tolerance)
    first_lh = float(config.first_layer_height)
    geom = config.prusa_geometry
    min_travel = bool(getattr(geom, "min_travel", True))
    nom_lh = first_lh if geom.match_first_layer_fill else float(config.layer_height)
    perimeter_count = int(config.perimeter_count if config.print_perimeters else 0)
    # Minimum-travel is the lowest-level routing rule: when enabled it always
    # rotates closed loops to the nearest point regardless of seam_position.
    allow_seam_rotate = bool(min_travel)
    endpoint_tol = max(tolerance * 10.0, 1e-4)

    max_before = _max_interlayer_jump_mm(layers)
    if not min_travel:
        return (
            layers,
            PrusaLayerContinuityReport([], [], 0, [], [], 0, max_before, max_before),
        )

    # Identify non-raft part layers so mid-layer Z slicing matches Prusa even with a raft.
    part_layer_pos: dict[int, int] = {}
    has_raft = any("raft" in layer.roles for layer in layers)
    first_part_z: float | None = None
    for layer in layers:
        if not layer.paths:
            continue
        if layer.roles and all(role == "raft" or role in _SUPPORT_ONLY_ROLES for role in layer.roles):
            continue
        part_layer_pos[layer.layer_index] = len(part_layer_pos)
        if first_part_z is None:
            first_part_z = float(layer.paths[0][0, 2])
    raft_z_shift = (
        max(0.0, first_part_z - first_lh)
        if has_raft and first_part_z is not None
        else 0.0
    )
    ordered_part_layers = tuple(sorted(part_layer_pos.keys())) or tuple(
        sorted(layer.layer_index for layer in layers if layer.paths)
    )

    updated_layers: list[PrusaLayerMotion] = []
    changed_layers: list[int] = []
    seam_rotated_layers: list[int] = []
    seam_rotated_total = 0
    reordered_layers: list[int] = []
    routed_travel_layers: list[int] = []
    boundary_routed_total = 0

    prev_layer_end_xy: np.ndarray | None = None
    prev_layer_end_changed = False
    seed_start_xy: tuple[float, float] | None = (
        None
        if initial_start_xy is None
        else (float(initial_start_xy[0]), float(initial_start_xy[1]))
    )

    for layer in layers:
        deposit_count = len(layer.paths)
        if deposit_count == 0 or len(layer.roles) != deposit_count:
            updated_layers.append(layer)
            continue

        dep_order, leading_t, between_t, trailing_t = _deposit_execution_order(layer)
        orig_end_xy = np.asarray(layer.paths[dep_order[-1]][-1, :2], dtype=np.float64)

        part_pos = part_layer_pos.get(layer.layer_index)
        solid = None
        if oriented_mesh is not None and part_pos is not None:
            layer_z = float(layer.paths[dep_order[0]][0, 2])
            lh = first_lh if part_pos == 0 else nom_lh
            solid = slice_layer_solid(
                oriented_mesh,
                layer_z,
                layer_height=lh,
                tolerance=tolerance,
                raft_z_shift=raft_z_shift,
                xy_compensation_mm=float(geom.xy_size_compensation),
                elephant_foot_mm=float(geom.elephant_foot_compensation),
                is_first_part_layer=(part_pos == 0),
            )
        solid_polys = extract_solid_polygons(solid)
        travel_ctx = (
            LayerTravelContext(
                solid,
                line_width=line_width,
                tolerance=tolerance,
                perimeter_count=perimeter_count,
                shortest_safe=min_travel,
            )
            if solid is not None and not solid.is_empty
            else None
        )

        is_zigzag_replaced = layer.layer_index in zigzag_replaced_layers
        is_zigzag_sealed = layer.layer_index in zigzag_sealed_layers
        layer_exit_candidates = (
            next_layer_exit_candidates(layer.layer_index, ordered_part_layers)
            if next_layer_exit_candidates is not None
            else None
        )
        spans = _split_setup_and_part_spans(dep_order, layer.roles)
        cur_xy: tuple[float, float] | None = (
            seed_start_xy
            if prev_layer_end_xy is None
            else (float(prev_layer_end_xy[0]), float(prev_layer_end_xy[1]))
        )
        new_dep_order: list[int] = []
        updates: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        layer_rotated = 0
        layer_reordered = False

        for span_pos, (is_setup, span_indices) in enumerate(spans):
            if is_setup:
                for setup_pos, dep_idx in enumerate(span_indices):
                    p = layer.paths[dep_idx]
                    e = layer.extrusion[dep_idx] if dep_idx < len(layer.extrusion) else None
                    if allow_seam_rotate and cur_xy is not None:
                        next_pt: tuple[float, float] | None = None
                        if setup_pos + 1 < len(span_indices):
                            np_arr = layer.paths[span_indices[setup_pos + 1]]
                            next_pt = (float(np_arr[0, 0]), float(np_arr[0, 1]))
                        elif span_pos + 1 < len(spans) and spans[span_pos + 1][1]:
                            # Peek the nearest entry on the following part span.
                            nxt_span = spans[span_pos + 1][1]
                            best_d = float("inf")
                            for cand_i in nxt_span:
                                cp = layer.paths[cand_i]
                                ce = layer.extrusion[cand_i] if cand_i < len(layer.extrusion) else None
                                ld = _loop_nearest_distance(
                                    cp, ce, cur_xy, line_width=line_width, tolerance=tolerance
                                )
                                if ld is not None and ld < best_d:
                                    best_d = ld
                                    next_pt = (float(cp[0, 0]), float(cp[0, 1]))
                                else:
                                    df = math.hypot(float(cp[0, 0]) - cur_xy[0], float(cp[0, 1]) - cur_xy[1])
                                    if df < best_d:
                                        best_d = df
                                        next_pt = (float(cp[0, 0]), float(cp[0, 1]))
                        rp, re_, did_rot = rotate_closed_loop_for_between(
                            p, e, cur_xy, next_pt, line_width=line_width, tolerance=tolerance
                        )
                        if did_rot:
                            updates[dep_idx] = (rp, re_)
                            p = rp
                            layer_rotated += 1
                    new_dep_order.append(dep_idx)
                    cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
                continue
            islands = assign_paths_to_solid_polygons(layer.paths, span_indices, solid_polys)
            ordered_islands = order_islands_nearest(
                islands,
                layer.paths,
                layer.extrusion,
                layer.roles,
                cur_xy,
                line_width=line_width,
                tolerance=tolerance,
                allow_seam_rotate=allow_seam_rotate,
                allow_reverse_open=(not is_zigzag_sealed),
            )
            if [p_i for p_i, _ in ordered_islands] != [p_i for p_i, _ in islands]:
                layer_reordered = True
            for isl_pos, (_, island_indices) in enumerate(ordered_islands):
                is_last_island = (span_pos == len(spans) - 1) and (isl_pos == len(ordered_islands) - 1)
                pos = 0
                while pos < len(island_indices):
                    role = layer.roles[island_indices[pos]]
                    if role in _PERIMETER_ROLES:
                        end_pos = pos + 1
                        while (
                            end_pos < len(island_indices)
                            and layer.roles[island_indices[end_pos]] in _PERIMETER_ROLES
                        ):
                            end_pos += 1
                        run = island_indices[pos:end_pos]
                        next_target_xy: tuple[float, float] | None = None
                        if end_pos < len(island_indices):
                            nxt_idx = island_indices[end_pos]
                            nxt_p = layer.paths[nxt_idx]
                            nxt_e = layer.extrusion[nxt_idx] if nxt_idx < len(layer.extrusion) else None
                            nxt_role = layer.roles[nxt_idx]
                            if nxt_role == "infill" and is_zigzag_replaced:
                                # Zigzag single-stroke entry is fixed once built;
                                # anchor the perimeter seam strictly between
                                # cur_xy and that real infill start.
                                next_target_xy = (float(nxt_p[0, 0]), float(nxt_p[0, 1]))
                            elif nxt_role == "infill" and cur_xy is not None:
                                # Choose the nearest feasible endpoint of the
                                # next infill stroke as a joint seam target.
                                if end_pos + 1 == len(island_indices) and _can_reverse_extrusion(nxt_e, len(nxt_p)):
                                    d0 = math.hypot(float(nxt_p[0, 0]) - cur_xy[0], float(nxt_p[0, 1]) - cur_xy[1])
                                    d1 = math.hypot(float(nxt_p[-1, 0]) - cur_xy[0], float(nxt_p[-1, 1]) - cur_xy[1])
                                    next_target_xy = (
                                        (float(nxt_p[-1, 0]), float(nxt_p[-1, 1]))
                                        if d1 < d0
                                        else (float(nxt_p[0, 0]), float(nxt_p[0, 1]))
                                    )
                        elif is_last_island and layer_exit_candidates and cur_xy is not None:
                            best_exit = min(
                                layer_exit_candidates,
                                key=lambda c: math.hypot(float(c[0]) - cur_xy[0], float(c[1]) - cur_xy[1]),
                            )
                            next_target_xy = (float(best_exit[0]), float(best_exit[1]))
                        ord_run, run_upd, cur_xy, n_rot, did_reord = _optimize_perimeter_run(
                            run,
                            layer.paths,
                            layer.extrusion,
                            layer.roles,
                            cur_xy,
                            line_width=line_width,
                            tolerance=tolerance,
                            allow_seam_rotate=allow_seam_rotate,
                            next_target_xy=next_target_xy,
                        )
                        new_dep_order.extend(ord_run)
                        updates.update(run_upd)
                        layer_rotated += n_rot
                        layer_reordered = layer_reordered or did_reord
                        pos = end_pos
                    elif role == "infill" and (allow_seam_rotate or min_travel):
                        end_pos = pos + 1
                        while (
                            end_pos < len(island_indices)
                            and layer.roles[island_indices[end_pos]] == "infill"
                        ):
                            end_pos += 1
                        run = island_indices[pos:end_pos]
                        # One-stroke *sealed* zigzag paths place their closing
                        # boundary-seal sweep at the stroke tail; preserve their
                        # direction while allowing island reordering. Non-sealed
                        # zigzag strokes and all ordinary infill can freely flip
                        # or rotate to achieve true minimum travel.
                        run_exit = (
                            layer_exit_candidates
                            if (is_last_island and end_pos == len(island_indices))
                            else None
                        )
                        ord_run, run_upd, cur_xy, n_rot, did_reord = _optimize_infill_run(
                            run,
                            layer.paths,
                            layer.extrusion,
                            cur_xy,
                            line_width=line_width,
                            tolerance=tolerance,
                            allow_reverse_and_rotate=(not is_zigzag_sealed),
                            exit_candidates=run_exit,
                        )
                        new_dep_order.extend(ord_run)
                        updates.update(run_upd)
                        layer_rotated += n_rot
                        layer_reordered = layer_reordered or did_reord
                        pos = end_pos
                    elif min_travel and role not in _SETUP_ROLES:
                        end_pos = pos + 1
                        while (
                            end_pos < len(island_indices)
                            and layer.roles[island_indices[end_pos]] == role
                        ):
                            end_pos += 1
                        run = island_indices[pos:end_pos]
                        run_exit = (
                            layer_exit_candidates
                            if (is_last_island and end_pos == len(island_indices))
                            else None
                        )
                        ord_run, run_upd, cur_xy, n_rot, did_reord = _optimize_infill_run(
                            run,
                            layer.paths,
                            layer.extrusion,
                            cur_xy,
                            line_width=line_width,
                            tolerance=tolerance,
                            allow_reverse_and_rotate=True,
                            exit_candidates=run_exit,
                        )
                        new_dep_order.extend(ord_run)
                        updates.update(run_upd)
                        layer_rotated += n_rot
                        layer_reordered = layer_reordered or did_reord
                        pos = end_pos
                    else:
                        dep_idx = island_indices[pos]
                        new_dep_order.append(dep_idx)
                        p = layer.paths[dep_idx]
                        cur_xy = (float(p[-1, 0]), float(p[-1, 1]))
                        pos += 1

        rebuilt, layer_changed, b_routed = _rebuild_layer_with_order(
            layer,
            new_dep_order=new_dep_order,
            updates=updates,
            leading_travels=leading_t,
            between_travels=between_t,
            trailing_travels=trailing_t,
            prev_layer_end_xy=prev_layer_end_xy,
            prev_layer_end_changed=prev_layer_end_changed,
            travel_ctx=travel_ctx,
            line_width=line_width,
            tolerance=tolerance,
            route_existing_long_travels=route_boundary_travels,
            shortest_safe=min_travel,
        )
        updated_layers.append(rebuilt)
        if layer_changed:
            changed_layers.append(layer.layer_index)
        if layer_rotated > 0:
            seam_rotated_layers.append(layer.layer_index)
            seam_rotated_total += layer_rotated
        if layer_reordered:
            reordered_layers.append(layer.layer_index)
        if b_routed > 0:
            routed_travel_layers.append(layer.layer_index)
            boundary_routed_total += b_routed

        new_end_xy = np.asarray(rebuilt.paths[-1][-1, :2], dtype=np.float64).copy()
        layer_y_vals = [p[:, 1] for p in rebuilt.paths if len(p) > 0]
        layer_y_bounds = (
            (float(min(arr.min() for arr in layer_y_vals)), float(max(arr.max() for arr in layer_y_vals)))
            if layer_y_vals
            else None
        )
        effective_end_xy = new_end_xy
        if after_resin_layer_end_xy is not None:
            hook_end = after_resin_layer_end_xy(
                layer.layer_index,
                new_end_xy,
                layer_y_bounds,
                ordered_part_layers,
            )
            if hook_end is not None:
                effective_end_xy = np.asarray(hook_end, dtype=np.float64).copy()
        prev_layer_end_changed = (
            float(math.hypot(effective_end_xy[0] - orig_end_xy[0], effective_end_xy[1] - orig_end_xy[1]))
            > endpoint_tol
        )
        prev_layer_end_xy = effective_end_xy

    max_after = _max_interlayer_jump_mm(updated_layers)
    report = PrusaLayerContinuityReport(
        changed_layers=changed_layers,
        seam_rotated_layers=seam_rotated_layers,
        seam_rotated_count=seam_rotated_total,
        reordered_layers=reordered_layers,
        routed_travel_layers=routed_travel_layers,
        boundary_routed_travel_count=boundary_routed_total,
        max_interlayer_jump_before_mm=max_before,
        max_interlayer_jump_after_mm=max_after,
    )
    return updated_layers, report


def _zigzag_replaced_layer_set(meta: dict[str, object]) -> set[int]:
    zz_meta = meta.get("prusa_infill_zigzag_one_stroke")
    if isinstance(zz_meta, dict):
        raw = zz_meta.get("changed_layers", [])
        if isinstance(raw, list):
            return {int(idx) for idx in raw if isinstance(idx, int)}
    return set()


def _zigzag_sealed_layer_set(meta: dict[str, object]) -> set[int]:
    """Return layer indices whose one-stroke zigzag actually emitted boundary seal."""

    zz_meta = meta.get("prusa_infill_zigzag_one_stroke")
    if not isinstance(zz_meta, dict):
        return set()
    by_layer = zz_meta.get("by_layer")
    if isinstance(by_layer, dict) and by_layer:
        sealed: set[int] = set()
        for key, item in by_layer.items():
            if not isinstance(item, dict):
                continue
            try:
                seal_len = float(item.get("boundary_seal_length_mm", 0.0) or 0.0)
            except (TypeError, ValueError):
                seal_len = 0.0
            if seal_len > 1e-6:
                try:
                    sealed.add(int(key))
                except (TypeError, ValueError):
                    continue
        return sealed
    # Fallback for synthetic metadata carrying only changed_layers (no by_layer stats).
    return _zigzag_replaced_layer_set(meta)


def optimize_prusa_layer_continuity_external_job(
    job: ExternalSourceJob,
    oriented_mesh: Mesh | None,
    config,
    *,
    route_boundary_travels: bool = True,
    initial_start_xy: tuple[float, float] | np.ndarray | None = None,
    after_resin_layer_end_xy: Callable[
        [int, np.ndarray | None, tuple[float, float] | None, Sequence[int]],
        np.ndarray | None,
    ]
    | None = None,
    next_layer_exit_candidates: Callable[
        [int, Sequence[int]],
        Sequence[tuple[float, float]] | None,
    ]
    | None = None,
) -> ExternalSourceJob:
    """Apply Prusa cross-layer seam & travel continuity to an ``ExternalSourceJob``."""

    roles_root = job.meta.get("path_roles")
    roles_by_layer = roles_root.get("R", {}) if isinstance(roles_root, dict) else {}
    motion_order = job.meta.get("motion_order", {})
    if not isinstance(roles_by_layer, dict) or not isinstance(motion_order, dict):
        return job

    resin_groups = [group for group in job.material_paths if group.material == "R"]
    if not resin_groups:
        return job
    travel_by_layer = {group.layer_index: group for group in job.travel_paths}

    layer_inputs: list[PrusaLayerMotion] = []
    for group in sorted(resin_groups, key=lambda item: item.layer_index):
        key = str(group.layer_index)
        roles = roles_by_layer.get(key, [])
        motions = motion_order.get(key, [])
        t_group = travel_by_layer.get(group.layer_index)
        extrusion_list: list[np.ndarray | None] = (
            list(group.extrusion)
            if group.extrusion is not None
            else [None] * len(group.paths)
        )
        layer_inputs.append(
            PrusaLayerMotion(
                layer_index=group.layer_index,
                paths=list(group.paths),
                extrusion=extrusion_list,
                roles=list(roles) if isinstance(roles, list) else [],
                travel=list(t_group.paths) if t_group is not None else [],
                motions=list(motions) if isinstance(motions, list) else [],
            )
        )

    updated_layers, report = optimize_prusa_layer_continuity_layers(
        layer_inputs,
        oriented_mesh=oriented_mesh,
        config=config,
        zigzag_replaced_layers=_zigzag_replaced_layer_set(job.meta),
        zigzag_sealed_layers=_zigzag_sealed_layer_set(job.meta),
        route_boundary_travels=route_boundary_travels,
        initial_start_xy=initial_start_xy,
        after_resin_layer_end_xy=after_resin_layer_end_xy,
        next_layer_exit_candidates=next_layer_exit_candidates,
    )
    if not report.changed_layers:
        return job

    by_index = {item.layer_index: item for item in updated_layers}
    updated_material_paths: list[MaterialPaths] = []
    for group in job.material_paths:
        if group.material != "R" or group.layer_index not in by_index:
            updated_material_paths.append(group)
            continue
        item = by_index[group.layer_index]
        extrusion = (
            None
            if group.extrusion is None
            else [
                np.asarray(values, dtype=np.float64)
                for values in item.extrusion
                if values is not None
            ]
        )
        updated_material_paths.append(
            MaterialPaths(group.layer_index, "R", item.paths, extrusion)
        )

    updated_travel_paths: list[TravelPaths] = []
    seen_travel_layers: set[int] = set()
    for group in job.travel_paths:
        seen_travel_layers.add(group.layer_index)
        if group.layer_index in by_index:
            travels = by_index[group.layer_index].travel
            if travels:
                updated_travel_paths.append(TravelPaths(group.layer_index, travels))
        else:
            updated_travel_paths.append(group)
    for item in updated_layers:
        if item.layer_index not in seen_travel_layers and item.travel:
            updated_travel_paths.append(TravelPaths(item.layer_index, item.travel))
    updated_travel_paths.sort(key=lambda item: item.layer_index)

    updated_roles_r = dict(roles_by_layer)
    updated_motion_order = dict(motion_order)
    for item in updated_layers:
        key = str(item.layer_index)
        if key in updated_roles_r or item.roles:
            updated_roles_r[key] = list(item.roles)
        if item.motions:
            updated_motion_order[key] = list(item.motions)

    meta = dict(job.meta)
    meta["path_roles"] = {
        **(dict(roles_root) if isinstance(roles_root, dict) else {}),
        "R": updated_roles_r,
    }
    meta["motion_order"] = updated_motion_order
    meta["prusa_layer_continuity"] = report.to_metadata()
    if report.routed_travel_layers:
        meta["prusa_contour_travel_layers"] = list(report.routed_travel_layers)
    return ExternalSourceJob(
        material_paths=updated_material_paths,
        travel_paths=updated_travel_paths,
        meta=meta,
        native_gcode=job.native_gcode,
        native_gcode_translation_mm=job.native_gcode_translation_mm,
    )


def optimize_prusa_layer_continuity_source_job(
    job,
    planning_mesh: Mesh | None,
    config,
    *,
    route_boundary_travels: bool = True,
    initial_start_xy: tuple[float, float] | np.ndarray | None = None,
    after_resin_layer_end_xy: Callable[
        [int, np.ndarray | None, tuple[float, float] | None, Sequence[int]],
        np.ndarray | None,
    ]
    | None = None,
    next_layer_exit_candidates: Callable[
        [int, Sequence[int]],
        Sequence[tuple[float, float]] | None,
    ]
    | None = None,
):
    """Apply Prusa cross-layer seam & travel continuity to a Core ``SourceJob``."""

    roles_root = job.meta.get("path_roles")
    roles_by_layer = roles_root.get("R", {}) if isinstance(roles_root, dict) else {}
    motion_order = job.meta.get("motion_order", {})
    if not isinstance(roles_by_layer, dict) or not isinstance(motion_order, dict):
        return job

    source_npz = importlib.import_module("external_npz_preprocessor.source_npz")
    LayerPaths = source_npz.LayerPaths
    MaterialPath = source_npz.MaterialPath
    SourceJob = source_npz.SourceJob
    TravelPath = source_npz.TravelPath

    fiber_travel_root = job.meta.get("fiber_travel_path_indexes")
    fiber_travel_by_layer = (
        dict(fiber_travel_root) if isinstance(fiber_travel_root, dict) else {}
    )

    layer_inputs: list[PrusaLayerMotion] = []
    for layer in job.layers:
        key = str(layer.index)
        roles = roles_by_layer.get(key, [])
        motions = motion_order.get(key, [])
        fiber_indices = set(
            idx
            for idx in (fiber_travel_by_layer.get(key) or [])
            if isinstance(idx, int)
        )
        resin_travels = [
            np.asarray(path.points, dtype=np.float64)
            for t_idx, path in enumerate(layer.travel_paths)
            if t_idx not in fiber_indices
        ]
        layer_inputs.append(
            PrusaLayerMotion(
                layer_index=layer.index,
                paths=[np.asarray(path.points, dtype=np.float64) for path in layer.resin_paths],
                extrusion=[
                    None if path.extrusion is None else np.asarray(path.extrusion, dtype=np.float64)
                    for path in layer.resin_paths
                ],
                roles=list(roles) if isinstance(roles, list) else [],
                travel=resin_travels,
                motions=list(motions) if isinstance(motions, list) else [],
            )
        )

    updated_layers_motion, report = optimize_prusa_layer_continuity_layers(
        layer_inputs,
        oriented_mesh=planning_mesh,
        config=config,
        zigzag_replaced_layers=_zigzag_replaced_layer_set(job.meta),
        zigzag_sealed_layers=_zigzag_sealed_layer_set(job.meta),
        route_boundary_travels=route_boundary_travels,
        initial_start_xy=initial_start_xy,
        after_resin_layer_end_xy=after_resin_layer_end_xy,
        next_layer_exit_candidates=next_layer_exit_candidates,
    )
    if not report.changed_layers:
        return job

    updated_layers = []
    updated_roles_r = dict(roles_by_layer)
    updated_motion_order = dict(motion_order)
    updated_fiber_travel = dict(fiber_travel_by_layer)

    for orig_layer, updated_item in zip(job.layers, updated_layers_motion):
        key = str(orig_layer.index)
        resin_paths = [
            MaterialPath("R", new_order, points, extrusion)
            for new_order, (points, extrusion) in enumerate(
                zip(updated_item.paths, updated_item.extrusion)
            )
        ]
        travel_paths = [
            TravelPath(new_order, points)
            for new_order, points in enumerate(updated_item.travel)
        ]
        orig_fiber_indices = fiber_travel_by_layer.get(key)
        if isinstance(orig_fiber_indices, list) and orig_fiber_indices:
            new_fiber_indices: list[int] = []
            for old_t_idx in orig_fiber_indices:
                if isinstance(old_t_idx, int) and 0 <= old_t_idx < len(orig_layer.travel_paths):
                    new_t_idx = len(travel_paths)
                    travel_paths.append(
                        TravelPath(
                            new_t_idx,
                            np.asarray(
                                orig_layer.travel_paths[old_t_idx].points, dtype=np.float64
                            ).copy(),
                        )
                    )
                    new_fiber_indices.append(new_t_idx)
            updated_fiber_travel[key] = new_fiber_indices

        updated_layers.append(
            LayerPaths(
                index=orig_layer.index,
                resin_paths=resin_paths,
                fiber_paths=list(orig_layer.fiber_paths),
                travel_paths=travel_paths,
            )
        )
        if key in updated_roles_r or updated_item.roles:
            updated_roles_r[key] = list(updated_item.roles)
        if updated_item.motions:
            updated_motion_order[key] = list(updated_item.motions)

    meta = dict(job.meta)
    meta["path_roles"] = {
        **(dict(roles_root) if isinstance(roles_root, dict) else {}),
        "R": updated_roles_r,
    }
    meta["motion_order"] = updated_motion_order
    if fiber_travel_by_layer:
        meta["fiber_travel_path_indexes"] = updated_fiber_travel
    meta["prusa_layer_continuity"] = report.to_metadata()
    if report.routed_travel_layers:
        meta["prusa_contour_travel_layers"] = list(report.routed_travel_layers)
        meta["travel_source"] = "existing_infill_boundary_connector"
    return SourceJob(meta=meta, layers=updated_layers)


def route_prusa_contour_travels(
    job,
    planning_mesh: Mesh,
    config,
    *,
    initial_start_xy: tuple[float, float] | np.ndarray | None = None,
    after_resin_layer_end_xy: Callable[
        [int, np.ndarray | None, tuple[float, float] | None, Sequence[int]],
        np.ndarray | None,
    ]
    | None = None,
    next_layer_exit_candidates: Callable[
        [int, Sequence[int]],
        Sequence[tuple[float, float]] | None,
    ]
    | None = None,
):
    """Return a SourceJob with nearest-seam continuity and boundary-safe travels."""

    return optimize_prusa_layer_continuity_source_job(
        job,
        planning_mesh,
        config,
        route_boundary_travels=True,
        initial_start_xy=initial_start_xy,
        after_resin_layer_end_xy=after_resin_layer_end_xy,
        next_layer_exit_candidates=next_layer_exit_candidates,
    )


def _dedupe_xy_tuples(
    points: list[tuple[float, float]], tolerance: float
) -> list[tuple[float, float]]:
    if not points:
        return []
    eps = max(float(tolerance), 1e-6)
    out = [points[0]]
    for pt in points[1:]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > eps:
            out.append(pt)
    if len(out) == 1 and len(points) >= 2:
        out.append(points[-1])
    elif len(out) >= 2 and math.hypot(points[-1][0] - out[-1][0], points[-1][1] - out[-1][1]) > 1e-12:
        out[-1] = points[-1]
    return out


def _polyline_xy_length(points: list[tuple[float, float]]) -> float:
    return float(
        sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(points, points[1:])
        )
    )


def _xy_tuples_to_array(
    xy: list[tuple[float, float]],
    z_value: float,
    reference_point: np.ndarray,
) -> np.ndarray:
    ncol = int(reference_point.shape[0])
    if ncol >= 6:
        abc = np.asarray(reference_point[3:6], dtype=np.float64)
        return np.asarray(
            [[px, py, z_value, abc[0], abc[1], abc[2]] for px, py in xy],
            dtype=np.float64,
        )
    return np.asarray([[px, py, z_value] for px, py in xy], dtype=np.float64)
