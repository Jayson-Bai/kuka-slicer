"""Force ordinary Prusa travels onto the exterior contour.

The implementation reuses the existing boundary-following connector from the
project infill planner and the existing lower-left contour rotation used by
continuous honeycomb.  It does not introduce another routing algorithm.
"""

from __future__ import annotations

import importlib

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from .conformal_lattice.fiber_reinforcement import _corner_start_outer_record
from .slicer import _infill_boundary_ring, _shortest_infill_ring_arc
from .stl_io import Mesh


def route_prusa_contour_travels(job, planning_mesh: Mesh, config):
    """Return a SourceJob whose ordinary travels follow exterior contours.

    The first outer contour is rotated to its lower-left corner.  Later layers
    retain Prusa's nearest-seam ordering, so they continue from that corner.
    """

    source_npz = importlib.import_module("external_npz_preprocessor.source_npz")
    LayerPaths = source_npz.LayerPaths
    MaterialPath = source_npz.MaterialPath
    SourceJob = source_npz.SourceJob
    TravelPath = source_npz.TravelPath
    from .honeycomb_pathing import solid_geometry_at_z

    roles_by_layer = dict(job.meta.get("path_roles", {}).get("R", {}))
    updated_layers = []
    routed_layers: list[int] = []
    seam_layers: list[int] = []
    for layer in job.layers:
        roles = roles_by_layer.get(str(layer.index), [])
        seam_layer, seam_changed = _rotate_first_outer_seam(
            layer,
            roles if isinstance(roles, list) else [],
            MaterialPath,
            LayerPaths,
            TravelPath,
        )
        if seam_changed:
            seam_layers.append(layer.index)
        if not seam_layer.travel_paths or not seam_layer.resin_paths:
            updated_layers.append(seam_layer)
            continue
        z = float(seam_layer.resin_paths[0].points[0, 2])
        try:
            solid = solid_geometry_at_z(planning_mesh, z, float(config.tolerance))
        except ValueError:
            updated_layers.append(seam_layer)
            continue
        boundary = unary_union([
            polygon.exterior
            for polygon in _polygons(solid)
            if not polygon.exterior.is_empty
        ])
        if boundary.is_empty:
            updated_layers.append(seam_layer)
            continue
        rings = [
            _infill_boundary_ring(line)
            for line in _lines(boundary)
            if line.length > float(config.tolerance)
        ]
        replacement = [
            TravelPath(
                path.order,
                _route_travel(path.points, rings, z, float(config.tolerance)),
            )
            for path in seam_layer.travel_paths
        ]
        changed = seam_changed or any(
            not np.array_equal(before.points, after.points)
            for before, after in zip(seam_layer.travel_paths, replacement)
        )
        if not changed:
            updated_layers.append(seam_layer)
            continue
        routed_layers.append(layer.index)
        updated_layers.append(LayerPaths(
            index=layer.index,
            resin_paths=list(seam_layer.resin_paths),
            fiber_paths=list(seam_layer.fiber_paths),
            travel_paths=replacement,
        ))

    if not routed_layers and not seam_layers:
        return job
    meta = dict(job.meta)
    if routed_layers:
        meta["prusa_contour_travel_layers"] = routed_layers
        meta["travel_source"] = "existing_infill_boundary_connector"
    if seam_layers:
        meta["prusa_lower_left_seam_layers"] = seam_layers
    return SourceJob(meta=meta, layers=updated_layers)


def _rotate_first_outer_seam(layer, roles, MaterialPath, LayerPaths, TravelPath):
    """Rotate the first closed outer contour using the honeycomb helper."""

    if layer.index != 0 or not isinstance(roles, list) or "outer_contour" not in roles:
        return layer, False
    path_index = roles.index("outer_contour")
    if path_index >= len(layer.resin_paths):
        return layer, False
    path = layer.resin_paths[path_index]
    points = np.asarray(path.points, dtype=np.float64)
    if points.shape[0] < 4 or points.shape[1] < 6:
        return layer, False
    if not np.allclose(points[0], points[-1], rtol=0.0, atol=1e-5):
        return layer, False
    extrusion = np.asarray(path.extrusion, dtype=np.float64) if path.extrusion is not None else None
    if extrusion is None or len(extrusion) != len(points):
        extrusion = np.linspace(0.0, float(len(points) - 1), len(points))
    rotated, rotated_extrusion, _role = _corner_start_outer_record((points, extrusion, "outer_contour"))
    if np.array_equal(rotated, points):
        return layer, False
    replacement = list(layer.resin_paths)
    replacement[path_index] = MaterialPath(path.material, path.order, rotated, rotated_extrusion)
    travels = []
    for travel in layer.travel_paths:
        travel_points = np.asarray(travel.points, dtype=np.float64).copy()
        if np.allclose(travel_points[0, :3], points[0, :3], atol=1e-5):
            travel_points[0, :3] = rotated[0, :3]
        if np.allclose(travel_points[-1, :3], points[0, :3], atol=1e-5):
            travel_points[-1, :3] = rotated[0, :3]
        travels.append(TravelPath(travel.order, travel_points))
    return LayerPaths(layer.index, replacement, list(layer.fiber_paths), travels), True


def _route_travel(points: np.ndarray, rings, z: float, tolerance: float) -> np.ndarray:
    """Replace one interior crossing with the existing shorter boundary arc."""

    source = np.asarray(points, dtype=np.float64)
    if source.shape[0] < 2:
        return source
    routed = _shortest_infill_ring_arc(rings[0], source[0, :2], source[-1, :2], tolerance) if len(rings) == 1 else None
    if routed is None:
        candidates = []
        for ring in rings:
            if ring.line.distance(LineString([tuple(source[0, :2])])) > tolerance:
                continue
            if ring.line.distance(LineString([tuple(source[-1, :2])])) > tolerance:
                continue
            candidates.append(_shortest_infill_ring_arc(ring, source[0, :2], source[-1, :2], tolerance))
        if not candidates:
            return source
        routed = min(candidates, key=lambda item: float(np.linalg.norm(np.diff(item, axis=0), axis=1).sum()))
    reference = source[0, 3:6] if source.shape[1] >= 6 else np.zeros(3)
    xyz = np.column_stack((np.asarray(routed, dtype=np.float64), np.full(len(routed), z)))
    return np.column_stack((xyz, np.tile(reference, (len(routed), 1))))


def _lines(geometry):
    if geometry.geom_type == "LineString":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for item in geometry.geoms:
            yield from _lines(item)


def _polygons(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for item in geometry.geoms:
            yield from _polygons(item)
