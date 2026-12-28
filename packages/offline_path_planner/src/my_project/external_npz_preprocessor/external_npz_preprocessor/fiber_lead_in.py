"""Optional quarter-circle lead-in planning for fiber deposition strokes.

After each fiber CUT lift/retract sequence, a short free fiber tail remains
below the nozzle.  Approaching the next fiber start along a tangent
quarter-circle arc from an outward-offset, lifted lead-in point lets that
reserved tail lay smoothly onto the start point instead of piling up.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from path_processing_core.types import GlobalCurveCommand, Position

try:
    from shapely.geometry import LineString, MultiPoint, Point, Polygon
    from shapely.ops import unary_union
    from shapely.prepared import prep

    _HAS_SHAPELY = True
except Exception:  # pragma: no cover - optional fallback when shapely absent
    _HAS_SHAPELY = False


FIBER_LEAD_IN_APPROACH_RAW = "external_npz_fiber_lead_in_approach"
FIBER_LEAD_IN_ARC_RAW = "external_npz_fiber_lead_in_arc"

# Classic cubic Bezier constant for a 90-degree circular arc:
# kappa = 4 * (sqrt(2) - 1) / 3.  Max radial error is ~0.00027 * R (< 1 um at 3 mm).
_QUARTER_ARC_KAPPA = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
_MIN_TANGENT_CHORD_MM = 0.5
_MIN_RAMP_S = 0.08
_MAX_RAMP_S = 2.0
_EXCLUDED_RESIN_ROLES = frozenset({"brim", "support", "support_interface", "raft"})
_OUTER_CONTOUR_ROLES = frozenset({"outer_contour", "conformal_outer_boundary"})
_EPS = 1e-9


@dataclass(frozen=True)
class PartFootprint2D:
    """2D XY solid region used to classify outward lead-in directions."""

    geometry: Any | None = None
    prepared: Any | None = None
    boundary: Any | None = None
    fallback_bounds: tuple[float, float, float, float] | None = None

    @property
    def is_empty(self) -> bool:
        if self.geometry is not None:
            return bool(self.geometry.is_empty)
        return self.fallback_bounds is None

    def contains_xy(self, x: float, y: float) -> bool:
        if self.geometry is not None and self.prepared is not None:
            return bool(self.prepared.contains(Point(float(x), float(y))))
        if self.fallback_bounds is not None:
            min_x, min_y, max_x, max_y = self.fallback_bounds
            return (min_x < x < max_x) and (min_y < y < max_y)
        return False

    def exterior_clearance_xy(self, x: float, y: float) -> float:
        """Signed clearance outside the footprint (>0 outside, <=0 inside/on boundary)."""
        if self.geometry is not None:
            pt = Point(float(x), float(y))
            if self.prepared is not None and self.prepared.contains(pt):
                if self.boundary is not None and not self.boundary.is_empty:
                    return -float(self.boundary.distance(pt))
                return -1e-6
            return float(self.geometry.distance(pt))
        if self.fallback_bounds is not None:
            min_x, min_y, max_x, max_y = self.fallback_bounds
            dx = max(min_x - x, 0.0, x - max_x)
            dy = max(min_y - y, 0.0, y - max_y)
            if dx > 0.0 or dy > 0.0:
                return math.hypot(dx, dy)
            return -min(x - min_x, max_x - x, y - min_y, max_y - y)
        return float("inf")

    def distance_to_boundary_xy(self, x: float, y: float) -> float:
        if self.boundary is not None and not self.boundary.is_empty:
            return float(self.boundary.distance(Point(float(x), float(y))))
        if self.fallback_bounds is not None:
            return abs(self.exterior_clearance_xy(x, y))
        return float("inf")


@dataclass(frozen=True)
class FiberLeadInPlan:
    """Geometry for one fiber stroke's quarter-circle lead-in."""

    start_pose: Position
    control_points: tuple[Position, Position, Position]
    target_pose: Position
    outward_unit_xyz: tuple[float, float, float]
    lift_unit_xyz: tuple[float, float, float]
    distance_mm: float
    used_tangent_direction: bool

    @property
    def arc_length_mm(self) -> float:
        return 0.5 * math.pi * float(self.distance_mm)


def build_part_footprint_from_xy_paths(
    xy_paths: Sequence[np.ndarray],
    roles: Sequence[str | None] | None = None,
    *,
    bead_half_width_mm: float = 1.0,
) -> PartFootprint2D:
    """Build a 2D solid footprint from entity resin paths in print-plane XY."""
    filtered_paths: list[np.ndarray] = []
    outer_ring_paths: list[np.ndarray] = []
    role_list = list(roles) if roles is not None else [None] * len(xy_paths)

    for path, role in zip(xy_paths, role_list):
        if role in _EXCLUDED_RESIN_ROLES:
            continue
        arr = np.asarray(path, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            continue
        xy = arr[:, :2]
        if not np.isfinite(xy).all():
            continue
        filtered_paths.append(xy)
        if role in _OUTER_CONTOUR_ROLES and _is_closed_xy(xy):
            outer_ring_paths.append(xy)

    if not filtered_paths:
        return PartFootprint2D()

    all_xy = np.vstack(filtered_paths)
    bounds = (
        float(np.min(all_xy[:, 0])),
        float(np.min(all_xy[:, 1])),
        float(np.max(all_xy[:, 0])),
        float(np.max(all_xy[:, 1])),
    )
    if not _HAS_SHAPELY:
        return PartFootprint2D(fallback_bounds=bounds)

    geom = None
    if outer_ring_paths:
        geom = _polygons_from_nested_rings(outer_ring_paths)
    if geom is None or geom.is_empty:
        closed_candidates = [xy for xy in filtered_paths if _is_closed_xy(xy)]
        if closed_candidates:
            geom = _polygons_from_nested_rings(closed_candidates)
    if geom is None or geom.is_empty:
        # Fallback for open infill-only / lattice-only layers without closed outer loops.
        lines = [LineString(xy) for xy in filtered_paths if xy.shape[0] >= 2]
        if lines:
            buffered = unary_union(lines).buffer(max(0.25, float(bead_half_width_mm)))
            if not buffered.is_empty:
                geom = buffered
        if (geom is None or geom.is_empty) and all_xy.shape[0] >= 3:
            hull = MultiPoint(all_xy).convex_hull
            if hull.area > 1e-6:
                geom = hull

    if geom is None or geom.is_empty:
        return PartFootprint2D(fallback_bounds=bounds)
    return PartFootprint2D(
        geometry=geom,
        prepared=prep(geom),
        boundary=geom.boundary,
        fallback_bounds=bounds,
    )


def _is_closed_xy(xy: np.ndarray, tol: float = 0.25) -> bool:
    if xy.shape[0] < 4:
        return False
    return float(math.hypot(xy[0, 0] - xy[-1, 0], xy[0, 1] - xy[-1, 1])) <= tol


def _polygons_from_nested_rings(rings: Sequence[np.ndarray]):
    """Reconstruct solid regions with holes using even-odd containment parity."""
    polys: list[Polygon] = []
    for xy in rings:
        try:
            poly = Polygon(xy)
            if not poly.is_valid:
                poly = poly.buffer(0.0)
        except Exception:
            continue
        if poly.is_empty or poly.area <= 1e-6:
            continue
        if poly.geom_type == "Polygon":
            polys.append(poly)
        elif hasattr(poly, "geoms"):
            polys.extend(
                sub for sub in poly.geoms if sub.geom_type == "Polygon" and sub.area > 1e-6
            )
    if not polys:
        return None
    # Sort largest area first so outer shells precede enclosed holes/islands.
    polys.sort(key=lambda item: float(item.area), reverse=True)
    depths: list[int] = []
    for idx, poly in enumerate(polys):
        probe = poly.representative_point()
        depth = 0
        for parent_idx in range(idx):
            if polys[parent_idx].contains(probe):
                depth += 1
        depths.append(depth)
    solids = [poly for poly, depth in zip(polys, depths) if depth % 2 == 0]
    holes = [poly for poly, depth in zip(polys, depths) if depth % 2 == 1]
    if not solids:
        return unary_union(polys)
    result = unary_union(solids)
    if holes:
        result = result.difference(unary_union(holes))
    return result


def _initial_tangent_xy(positions: Sequence[Position]) -> tuple[float, float] | None:
    """Compute a stable unit XY start tangent over the opening fiber chord."""
    if len(positions) < 2:
        return None
    p0 = positions[0]
    accum_dx = 0.0
    accum_dy = 0.0
    accum_len = 0.0
    for nxt in positions[1:]:
        dx = float(nxt.x) - float(p0.x)
        dy = float(nxt.y) - float(p0.y)
        dist = math.hypot(dx, dy)
        if dist <= 1e-7:
            continue
        accum_dx = dx
        accum_dy = dy
        accum_len = dist
        if dist >= _MIN_TANGENT_CHORD_MM:
            break
    if accum_len <= 1e-7:
        return None
    return (accum_dx / accum_len, accum_dy / accum_len)


def _select_outward_direction_xy(
    x0: float,
    y0: float,
    tangent_xy: tuple[float, float],
    distance_mm: float,
    footprint: PartFootprint2D | None,
) -> tuple[tuple[float, float], bool]:
    """Choose the XY outward lead-in unit vector for a fiber start point.

    Strategy (Option A):
    1. Prefer the reverse start tangent ``-t0`` when ``P0 + X * (-t0)`` lies
       outside the part footprint (yields a 0-deg tangent entry from outside).
    2. If ``P0`` is deep inside the part (distance to boundary >= ``X``), no
       offset of length ``X`` can leave the part; fall back to ``-t0`` so the
       elevated quarter-arc still enters smoothly along the fiber direction.
    3. Otherwise (near the boundary, but ``-t0`` points inward), sweep angles
       away from ``-t0`` in small increments to find the smallest deflection
       whose lead-in point lies cleanly outside the part footprint.
    """
    rev_x = -float(tangent_xy[0])
    rev_y = -float(tangent_xy[1])
    if footprint is None or footprint.is_empty:
        return (rev_x, rev_y), True

    qx = x0 + distance_mm * rev_x
    qy = y0 + distance_mm * rev_y
    if not footprint.contains_xy(qx, qy) and footprint.exterior_clearance_xy(qx, qy) >= -1e-6:
        return (rev_x, rev_y), True

    if footprint.contains_xy(x0, y0):
        boundary_dist = footprint.distance_to_boundary_xy(x0, y0)
        if boundary_dist >= distance_mm - 1e-6:
            return (rev_x, rev_y), True

    # Near boundary: search minimal deflection from -t0 so the lead-in point
    # sits outside the part.  Prefer a modest positive exterior clearance so
    # grazing boundary tangents deflect clearly outside rather than riding the edge.
    desired_clearance = min(0.2 * distance_mm, 0.4)
    best_strict: tuple[float, float, float] | None = None  # (angle_deg, -clearance, (ux, uy))

    for deg in range(1, 181):
        rad = math.radians(float(deg))
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        candidates: list[tuple[float, float, float]] = []
        for sign in (1.0, -1.0):
            s = sign * sin_a
            ux = rev_x * cos_a - rev_y * s
            uy = rev_x * s + rev_y * cos_a
            cx = x0 + distance_mm * ux
            cy = y0 + distance_mm * uy
            if footprint.contains_xy(cx, cy):
                continue
            clearance = footprint.exterior_clearance_xy(cx, cy)
            if clearance > 1e-4:
                candidates.append((clearance, ux, uy))
        if not candidates:
            continue
        # At equal deflection angle, pick the side further outside the part.
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_clearance, top_ux, top_uy = candidates[0]
        if best_strict is None:
            best_strict = (top_clearance, top_ux, top_uy)
        if top_clearance >= desired_clearance:
            return (top_ux, top_uy), False

    if best_strict is not None:
        return (best_strict[1], best_strict[2]), False
    return (rev_x, rev_y), True


def _upward_surface_normal_from_kuka_abc(a_deg: float, b_deg: float, c_deg: float) -> np.ndarray:
    """Recover upward workpiece normal from relative KUKA Rz(A)Ry(B)Rx(C)."""
    a = math.radians(float(a_deg))
    b = math.radians(float(b_deg))
    c = math.radians(float(c_deg))
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    normal = np.asarray(
        [
            ca * sb * cc + sa * sc,
            sa * sb * cc - ca * sc,
            cb * cc,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(normal))
    if norm <= _EPS or normal[2] <= 0.15:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    return normal / norm


def _orthonormal_lead_in_frame(
    start_pose: Position,
    outward_xy: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return orthogonal unit vectors ``(u_out, v_lift)`` at ``start_pose``.

    For flat layers, ``u_out = (ux, uy, 0)`` and ``v_lift = (0, 0, 1)``.
    For curved layers with KUKA orientation, lift along the surface normal
    ``n0`` and extend along the tangent plane when it moves uphill or level
    (``u_z >= 0``); if extending tangentially would dip below ``start_pose.z``
    (downhill side), fall back to the world horizontal/vertical frame so the
    entire quarter-arc strictly stays at or above ``start_pose.z``.
    """
    ux, uy = float(outward_xy[0]), float(outward_xy[1])
    world_u = np.asarray([ux, uy, 0.0], dtype=np.float64)
    world_v = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    if (
        abs(float(start_pose.a)) <= 1e-6
        and abs(float(start_pose.b)) <= 1e-6
        and abs(float(start_pose.c)) <= 1e-6
    ):
        return world_u, world_v

    normal = _upward_surface_normal_from_kuka_abc(start_pose.a, start_pose.b, start_pose.c)
    if normal[2] <= 0.25:
        return world_u, world_v
    uz = -(ux * float(normal[0]) + uy * float(normal[1])) / float(normal[2])
    if uz < -1e-6:
        # Downhill outward direction: keep world-horizontal extension so no
        # Bezier control point drops below start_pose.z or the RSI TCP floor.
        return world_u, world_v
    tangent_u = np.asarray([ux, uy, uz], dtype=np.float64)
    norm_u = float(np.linalg.norm(tangent_u))
    if norm_u <= _EPS:
        return world_u, world_v
    return tangent_u / norm_u, normal


def plan_fiber_lead_in(
    source_positions: Sequence[Position],
    *,
    distance_mm: float,
    footprint: PartFootprint2D | None = None,
) -> FiberLeadInPlan | None:
    """Plan a quarter-circle tangent lead-in arriving at ``source_positions[0]``."""
    dist = float(distance_mm)
    if not math.isfinite(dist) or dist <= 1e-6:
        return None
    if len(source_positions) < 2:
        return None
    tangent_xy = _initial_tangent_xy(source_positions)
    if tangent_xy is None:
        return None

    target = source_positions[0]
    outward_xy, used_tangent = _select_outward_direction_xy(
        float(target.x),
        float(target.y),
        tangent_xy,
        dist,
        footprint,
    )
    u_vec, v_vec = _orthonormal_lead_in_frame(target, outward_xy)

    p0 = np.asarray([float(target.x), float(target.y), float(target.z)], dtype=np.float64)
    b0 = p0 + dist * u_vec + dist * v_vec
    b1 = b0 - (_QUARTER_ARC_KAPPA * dist) * v_vec
    b2 = p0 + (_QUARTER_ARC_KAPPA * dist) * u_vec
    b3 = p0

    def _pose(xyz: np.ndarray) -> Position:
        return Position(
            x=float(xyz[0]),
            y=float(xyz[1]),
            z=float(xyz[2]),
            a=float(target.a),
            b=float(target.b),
            c=float(target.c),
        )

    return FiberLeadInPlan(
        start_pose=_pose(b0),
        control_points=(_pose(b1), _pose(b2), _pose(b3)),
        target_pose=_pose(b3),
        outward_unit_xyz=(float(u_vec[0]), float(u_vec[1]), float(u_vec[2])),
        lift_unit_xyz=(float(v_vec[0]), float(v_vec[1]), float(v_vec[2])),
        distance_mm=dist,
        used_tangent_direction=used_tangent,
    )


def build_fiber_lead_in_arc_command(
    plan: FiberLeadInPlan,
    *,
    feed_mm_s: float,
    line: int,
    layer: int,
) -> GlobalCurveCommand:
    """Create the zero-extrusion cubic Bezier quarter-arc travel command."""
    speed = max(float(feed_mm_s), 1e-6)
    adaptive_ramp_s = min(
        _MAX_RAMP_S,
        max(_MIN_RAMP_S, 0.5 * plan.arc_length_mm / speed),
    )
    return GlobalCurveCommand(
        type="TRAVEL",
        cmd="SPLINE",
        start_pos=plan.start_pose,
        control_points=list(plan.control_points),
        e_val=0.0,
        delta_e=0.0,
        feedrate=speed * 60.0,
        line=int(line),
        layer=int(layer),
        subtype="TRAVEL",
        raw=FIBER_LEAD_IN_ARC_RAW,
        time_acc_s=adaptive_ramp_s,
        time_dec_s=adaptive_ramp_s,
        constraints=[],
        original_moves=[],
    )
