"""Freeform STL bottom height-field extraction, mesh unwarping, and prism extrusion.

This module extends the surface mapper beyond analytical ``DoubleSineSurface``
targets so an arbitrary single-valued freeform STL (e.g. a cambered/pitched
aircraft wing or curved shell) can be:

1. Sampled to extract a smooth, slope-bounded bottom height field ``H(x, y)``
   implementing the same ``height(x, y)`` / ``gradient(x, y)`` protocol as
   ``DoubleSineSurface``.
2. Watertight-subdivided in XY and unwarped via ``z' = z - H(x, y)`` so the
   curved part rests flat on ``Z = 0`` for native PrusaSlicer FFF slicing.
3. Paired with a watertight extruded XY-footprint prism mesh used to slice the
   Stage-0 graded PVA soluble-support base before mapping both stages back into
   the exact 3-D freeform geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union


@dataclass(frozen=True, slots=True)
class MeshHeightFieldSurface:
    """Smooth freeform height field ``H(x, y) >= 0`` extracted from an STL mesh.

    Matches the ``DoubleSineSurface`` evaluation contract so the existing
    surface mapper, KUKA normal orientation solver, and dynamic extrusion
    compensator can operate on arbitrary freeform meshes without special cases.
    """

    x0_mm: float
    y0_mm: float
    step_mm: float
    z_grid: np.ndarray
    dz_dx_grid: np.ndarray
    dz_dy_grid: np.ndarray
    raw_bottom_z_grid: np.ndarray
    footprint_mask: np.ndarray
    z_reference_mm: float = 0.0
    max_height_mm: float = 0.0
    max_slope_deg: float = 0.0
    mean_slope_deg: float = 0.0
    cavity_fraction: float = 0.0
    rms_smoothing_residual_mm: float = 0.0
    max_smoothing_residual_mm: float = 0.0
    smooth_sigma_mm: float = 2.0
    slope_limit_deg: float = 25.0

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.z_grid.shape[0]), int(self.z_grid.shape[1])

    def _bilinear_sample(self, grid: np.ndarray, x_mm, y_mm) -> np.ndarray:
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x_mm, dtype=np.float64),
            np.asarray(y_mm, dtype=np.float64),
        )
        ny, nx = grid.shape
        fx = np.clip((x_arr - self.x0_mm) / self.step_mm, 0.0, max(0.0, nx - 1.0 - 1e-12))
        fy = np.clip((y_arr - self.y0_mm) / self.step_mm, 0.0, max(0.0, ny - 1.0 - 1e-12))
        ix0 = np.floor(fx).astype(np.int64)
        iy0 = np.floor(fy).astype(np.int64)
        ix1 = np.minimum(ix0 + 1, nx - 1)
        iy1 = np.minimum(iy0 + 1, ny - 1)
        tx = fx - ix0
        ty = fy - iy0

        v00 = grid[iy0, ix0]
        v10 = grid[iy0, ix1]
        v01 = grid[iy1, ix0]
        v11 = grid[iy1, ix1]
        return (
            (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10)
            + ty * ((1.0 - tx) * v01 + tx * v11)
        )

    def height(self, x_mm, y_mm) -> np.ndarray:
        """Evaluate the smooth freeform height ``H(x, y)`` in mm."""

        return self._bilinear_sample(self.z_grid, x_mm, y_mm) + float(self.z_reference_mm)

    def gradient(self, x_mm, y_mm) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate continuous ``(dH/dx, dH/dy)`` using bilinearly interpolated slopes."""

        return (
            self._bilinear_sample(self.dz_dx_grid, x_mm, y_mm),
            self._bilinear_sample(self.dz_dy_grid, x_mm, y_mm),
        )

    def to_metadata(self) -> dict[str, object]:
        ny, nx = self.shape
        return {
            "type": "mesh_heightfield_v1",
            "grid_shape": [ny, nx],
            "grid_origin_mm": [float(self.x0_mm), float(self.y0_mm)],
            "grid_step_mm": float(self.step_mm),
            "max_height_mm": round(float(self.max_height_mm), 4),
            "max_slope_deg": round(float(self.max_slope_deg), 3),
            "mean_slope_deg": round(float(self.mean_slope_deg), 3),
            "cavity_fraction": round(float(self.cavity_fraction), 5),
            "rms_smoothing_residual_mm": round(float(self.rms_smoothing_residual_mm), 4),
            "max_smoothing_residual_mm": round(float(self.max_smoothing_residual_mm), 4),
            "smooth_sigma_mm": float(self.smooth_sigma_mm),
            "slope_limit_deg": float(self.slope_limit_deg),
        }


@dataclass(frozen=True, slots=True)
class ExtractedMeshHeightField:
    """Normalized freeform mesh analysis bundle."""

    surface: MeshHeightFieldSurface
    normalized_triangles: np.ndarray
    origin_min_xyz: tuple[float, float, float]
    size_xyz_mm: tuple[float, float, float]
    footprint_polygon: Polygon | MultiPolygon
    max_part_thickness_mm: float
    min_part_thickness_mm: float
    mean_part_thickness_mm: float


def extract_mesh_bottom_heightfield(
    triangles: np.ndarray,
    *,
    grid_step_mm: float = 1.0,
    smooth_sigma_mm: float = 2.0,
    max_slope_deg: float = 25.0,
    margin_mm: float = 4.0,
    max_grid_dim: int = 360,
) -> ExtractedMeshHeightField:
    """Extract a smooth, slope-bounded bottom height field ``H(x, y)`` from a 3-D mesh."""

    raw_tris = np.asarray(triangles, dtype=np.float64)
    if raw_tris.ndim != 3 or raw_tris.shape[1:] != (3, 3) or raw_tris.shape[0] == 0:
        raise ValueError("triangles must be a non-empty (N, 3, 3) array")

    step = float(grid_step_mm)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("grid_step_mm must be finite and > 0")
    sigma = max(0.0, float(smooth_sigma_mm))
    slope_limit = float(max_slope_deg)
    if not math.isfinite(slope_limit) or slope_limit <= 1.0 or slope_limit >= 85.0:
        raise ValueError("max_slope_deg must be between 1 and 85 degrees")
    margin = max(step * 2.0, float(margin_mm))

    flat_verts = raw_tris.reshape(-1, 3)
    origin_min = np.min(flat_verts, axis=0)
    origin_max = np.max(flat_verts, axis=0)
    size_xyz = origin_max - origin_min
    if size_xyz[0] <= 1e-6 or size_xyz[1] <= 1e-6 or size_xyz[2] <= 1e-6:
        raise ValueError("mesh must have positive 3-D bounding dimensions")

    norm_tris = raw_tris - origin_min[None, None, :]

    # Cap grid resolution on very large meshes to keep extraction responsive.
    span_x = float(size_xyz[0]) + 2.0 * margin
    span_y = float(size_xyz[1]) + 2.0 * margin
    max_span = max(span_x, span_y)
    if max_span / step > max_grid_dim:
        step = max_span / float(max_grid_dim)

    x0 = -margin
    y0 = -margin
    nx = int(math.ceil(span_x / step)) + 1
    ny = int(math.ceil(span_y / step)) + 1
    xs = x0 + np.arange(nx, dtype=np.float64) * step
    ys = y0 + np.arange(ny, dtype=np.float64) * step

    z_min = np.full((ny, nx), np.inf, dtype=np.float64)
    z_max = np.full((ny, nx), -np.inf, dtype=np.float64)
    hit_lists: dict[tuple[int, int], list[float]] = {}

    v0 = norm_tris[:, 0, :]
    v1 = norm_tris[:, 1, :]
    v2 = norm_tris[:, 2, :]
    e1x = v1[:, 0] - v0[:, 0]
    e1y = v1[:, 1] - v0[:, 1]
    e2x = v2[:, 0] - v0[:, 0]
    e2y = v2[:, 1] - v0[:, 1]
    det = e1x * e2y - e1y * e2x
    non_vertical = np.abs(det) > 1e-9

    tri_indices = np.flatnonzero(non_vertical)
    if tri_indices.size == 0:
        raise ValueError("mesh has no non-vertical triangles for height-field extraction")

    bary_tol = -1e-7
    for idx in tri_indices.tolist():
        p0 = v0[idx]
        p1 = v1[idx]
        p2 = v2[idx]
        d = float(det[idx])
        tx_min = min(p0[0], p1[0], p2[0])
        tx_max = max(p0[0], p1[0], p2[0])
        ty_min = min(p0[1], p1[1], p2[1])
        ty_max = max(p0[1], p1[1], p2[1])

        ix0 = max(0, int(math.floor((tx_min - x0) / step)))
        ix1 = min(nx - 1, int(math.ceil((tx_max - x0) / step)))
        iy0 = max(0, int(math.floor((ty_min - y0) / step)))
        iy1 = min(ny - 1, int(math.ceil((ty_max - y0) / step)))
        if ix1 < ix0 or iy1 < iy0:
            continue

        gx = xs[ix0 : ix1 + 1][None, :]
        gy = ys[iy0 : iy1 + 1][:, None]
        dx = gx - p0[0]
        dy = gy - p0[1]
        u = (dx * (p2[1] - p0[1]) - dy * (p2[0] - p0[0])) / d
        v = ((p1[0] - p0[0]) * dy - (p1[1] - p0[1]) * dx) / d
        w = 1.0 - u - v
        inside = (u >= bary_tol) & (v >= bary_tol) & (w >= bary_tol)
        if not np.any(inside):
            continue

        local_iy, local_ix = np.nonzero(inside)
        z_hit = (
            w[local_iy, local_ix] * p0[2]
            + u[local_iy, local_ix] * p1[2]
            + v[local_iy, local_ix] * p2[2]
        )
        gy_idx = iy0 + local_iy
        gx_idx = ix0 + local_ix
        for gy_i, gx_i, zv in zip(gy_idx.tolist(), gx_idx.tolist(), z_hit.tolist()):
            if zv < z_min[gy_i, gx_i]:
                z_min[gy_i, gx_i] = zv
            if zv > z_max[gy_i, gx_i]:
                z_max[gy_i, gx_i] = zv
            bucket = hit_lists.get((gy_i, gx_i))
            if bucket is None:
                hit_lists[(gy_i, gx_i)] = [zv]
            else:
                if all(abs(zv - prev) > 0.05 for prev in bucket):
                    bucket.append(zv)

    footprint_mask = np.isfinite(z_min) & np.isfinite(z_max)
    valid_count = int(np.count_nonzero(footprint_mask))
    if valid_count == 0:
        raise ValueError("failed to sample any footprint points from the mesh")

    cavity_cells = sum(1 for hits in hit_lists.values() if len(hits) > 2)
    cavity_fraction = float(cavity_cells) / float(max(1, valid_count))

    thickness = z_max[footprint_mask] - z_min[footprint_mask]
    max_part_thickness = float(np.max(thickness))
    min_part_thickness = float(np.min(thickness))
    mean_part_thickness = float(np.mean(thickness))

    raw_bottom = np.where(footprint_mask, z_min, np.nan)
    raw_min_in_footprint = float(np.nanmin(raw_bottom))
    raw_bottom_rel = raw_bottom - raw_min_in_footprint

    filled = _extrapolate_heightfield(raw_bottom_rel, footprint_mask)
    if sigma > 1e-6:
        smoothed = _gaussian_smooth_2d(filled, sigma_cells=sigma / step)
    else:
        smoothed = filled.copy()

    max_tan = math.tan(math.radians(slope_limit))
    clamped = _clamp_heightfield_gradient(smoothed, step_mm=step, max_tan=max_tan)

    # Anchor the minimum inside the part footprint to 0 mm.
    min_clamped = float(np.min(clamped[footprint_mask]))
    z_grid = np.maximum(0.0, clamped - min_clamped)

    dz_dy, dz_dx = np.gradient(z_grid, step, step)
    grad_mag = np.hypot(dz_dx, dz_dy)
    # C^2 soft-knee slope saturation: exact below 80% of max_tan, smoothly approaching
    # max_tan above so the robot wrist never hits a hard C^0 kink at the tilt ceiling.
    knee_tan = 0.80 * max_tan
    span_tan = max(1e-9, max_tan - knee_tan)
    over = grad_mag > knee_tan
    if np.any(over):
        soft_mag = np.where(over, knee_tan + span_tan * np.tanh((grad_mag - knee_tan) / span_tan), grad_mag)
        scale = np.where(over, soft_mag / np.maximum(grad_mag, 1e-12), 1.0)
        dz_dx = dz_dx * scale
        dz_dy = dz_dy * scale

    footprint_slopes_deg = np.degrees(np.arctan(np.hypot(dz_dx[footprint_mask], dz_dy[footprint_mask])))
    max_slope_actual = float(np.max(footprint_slopes_deg)) if footprint_slopes_deg.size else 0.0
    mean_slope_actual = float(np.mean(footprint_slopes_deg)) if footprint_slopes_deg.size else 0.0

    # Measure residual between smoothed H(x, y) and raw bottom relative height.
    residual = z_grid[footprint_mask] - raw_bottom_rel[footprint_mask]
    # Shift residual by its mean when reporting shape deviation (constant shift only moves datum).
    residual_centered = residual - float(np.mean(residual))
    rms_residual = float(np.sqrt(np.mean(residual_centered ** 2))) if residual_centered.size else 0.0
    max_residual = float(np.max(np.abs(residual_centered))) if residual_centered.size else 0.0
    max_height = float(np.max(z_grid[footprint_mask]))

    footprint_polygon = _extract_footprint_polygon(norm_tris, non_vertical, xs, ys, footprint_mask, step)

    surface = MeshHeightFieldSurface(
        x0_mm=x0,
        y0_mm=y0,
        step_mm=step,
        z_grid=z_grid,
        dz_dx_grid=dz_dx,
        dz_dy_grid=dz_dy,
        raw_bottom_z_grid=raw_bottom_rel,
        footprint_mask=footprint_mask,
        z_reference_mm=0.0,
        max_height_mm=max_height,
        max_slope_deg=max_slope_actual,
        mean_slope_deg=mean_slope_actual,
        cavity_fraction=cavity_fraction,
        rms_smoothing_residual_mm=rms_residual,
        max_smoothing_residual_mm=max_residual,
        smooth_sigma_mm=sigma,
        slope_limit_deg=slope_limit,
    )
    return ExtractedMeshHeightField(
        surface=surface,
        normalized_triangles=norm_tris,
        origin_min_xyz=(float(origin_min[0]), float(origin_min[1]), float(origin_min[2])),
        size_xyz_mm=(float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2])),
        footprint_polygon=footprint_polygon,
        max_part_thickness_mm=max_part_thickness,
        min_part_thickness_mm=min_part_thickness,
        mean_part_thickness_mm=mean_part_thickness,
    )


def subdivide_mesh_xy(
    triangles: np.ndarray,
    *,
    surface: MeshHeightFieldSurface | None = None,
    max_edge_xy_mm: float = 3.5,
    min_edge_xy_mm: float = 1.5,
    chord_tol_mm: float = 0.025,
    max_iterations: int = 8,
) -> np.ndarray:
    """Watertightly subdivide mesh triangles for accurate height-field unwarping.

    When ``surface`` is supplied, edges are split adaptively only where the
    height-field sagitta (evaluated at the midpoint and quarter-points) exceeds
    ``chord_tol_mm`` or where a long edge spans meaningful height variation.
    This keeps flat/ruled directions (such as an extruded wing span) compact
    while refining curved regions tightly.  Shared edges are always split
    synchronously via exact 1->1 / 1->2 / 1->3 / 1->4 conforming splits so
    watertight manifold meshes remain strictly watertight without T-junctions.
    """

    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        return tris.copy()
    threshold = float(max_edge_xy_mm)
    min_edge = max(0.2, float(min_edge_xy_mm))
    sagitta_tol = max(1e-4, float(chord_tol_mm))
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("max_edge_xy_mm must be finite and > 0")

    # Weld identical vertices so shared edges have identical endpoint IDs.
    flat = tris.reshape(-1, 3)
    keys = np.round(flat * 1e5).astype(np.int64)
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    vertices = flat[first_idx].tolist()
    faces = inverse.reshape(-1, 3).tolist()

    thresh_sq = threshold * threshold
    min_edge_sq = min_edge * min_edge
    long_edge_sq = max(thresh_sq, 16.0 * 16.0)

    for _ in range(max_iterations):
        # Collect unique edges for vectorized evaluation when surface is provided.
        unique_edges: list[tuple[int, int]] = []
        seen_edges: set[tuple[int, int]] = set()
        for a, b, c in faces:
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                if key not in seen_edges:
                    seen_edges.add(key)
                    unique_edges.append(key)

        if not unique_edges:
            break

        edge_arr = np.asarray(unique_edges, dtype=np.int64)
        vert_arr_cur = np.asarray(vertices, dtype=np.float64)
        pa = vert_arr_cur[edge_arr[:, 0]]
        pb = vert_arr_cur[edge_arr[:, 1]]
        dx = pb[:, 0] - pa[:, 0]
        dy = pb[:, 1] - pa[:, 1]
        len_sq = dx * dx + dy * dy

        if surface is None:
            split_mask = len_sq > thresh_sq
        else:
            candidate = len_sq > min_edge_sq
            split_mask = np.zeros(len(unique_edges), dtype=bool)
            if np.any(candidate):
                ca = pa[candidate]
                cb = pb[candidate]
                clen_sq = len_sq[candidate]
                ha = surface.height(ca[:, 0], ca[:, 1])
                hb = surface.height(cb[:, 0], cb[:, 1])
                # Check quarter, half, and three-quarter points to catch inflection points.
                err = np.zeros_like(ha)
                for frac in (0.25, 0.5, 0.75):
                    px = ca[:, 0] + frac * (cb[:, 0] - ca[:, 0])
                    py = ca[:, 1] + frac * (cb[:, 1] - ca[:, 1])
                    hp = surface.height(px, py)
                    h_lin = ha + frac * (hb - ha)
                    err = np.maximum(err, np.abs(hp - h_lin))
                need = (err > sagitta_tol) | (
                    (clen_sq > long_edge_sq) & (np.abs(hb - ha) > 0.05)
                )
                split_mask[candidate] = need

        split_indices = np.flatnonzero(split_mask)
        if split_indices.size == 0:
            break

        edge_mid: dict[tuple[int, int], int] = {}
        for idx in split_indices.tolist():
            a, b = unique_edges[idx]
            va = vertices[a]
            vb = vertices[b]
            mid_idx = len(vertices)
            vertices.append([
                0.5 * (va[0] + vb[0]),
                0.5 * (va[1] + vb[1]),
                0.5 * (va[2] + vb[2]),
            ])
            edge_mid[(a, b)] = mid_idx

        new_faces: list[list[int]] = []
        for a, b, c in faces:
            mab = edge_mid.get((a, b) if a < b else (b, a))
            mbc = edge_mid.get((b, c) if b < c else (c, b))
            mca = edge_mid.get((c, a) if c < a else (a, c))
            split_count = int(mab is not None) + int(mbc is not None) + int(mca is not None)
            if split_count == 0:
                new_faces.append([a, b, c])
            elif split_count == 1:
                if mab is not None:
                    new_faces.append([a, mab, c])
                    new_faces.append([mab, b, c])
                elif mbc is not None:
                    new_faces.append([a, b, mbc])
                    new_faces.append([a, mbc, c])
                else:
                    assert mca is not None
                    new_faces.append([a, b, mca])
                    new_faces.append([mca, b, c])
            elif split_count == 2:
                # Rotate vertices so the two split edges meet at vertex p0.
                if mab is not None and mca is not None:
                    p0, p1, p2, m01, m20 = a, b, c, mab, mca
                elif mbc is not None and mab is not None:
                    p0, p1, p2, m01, m20 = b, c, a, mbc, mab
                else:
                    assert mca is not None and mbc is not None
                    p0, p1, p2, m01, m20 = c, a, b, mca, mbc
                new_faces.append([p0, m01, m20])
                # Split quad (m01, p1, p2, m20) along its shorter 3-D diagonal.
                v_m01, v_p1, v_p2, v_m20 = vertices[m01], vertices[p1], vertices[p2], vertices[m20]
                d1 = sum((v_m01[k] - v_p2[k]) ** 2 for k in range(3))
                d2 = sum((v_p1[k] - v_m20[k]) ** 2 for k in range(3))
                if d1 <= d2:
                    new_faces.append([m01, p1, p2])
                    new_faces.append([m01, p2, m20])
                else:
                    new_faces.append([m01, p1, m20])
                    new_faces.append([p1, p2, m20])
            else:
                assert mab is not None and mbc is not None and mca is not None
                new_faces.append([a, mab, mca])
                new_faces.append([mab, b, mbc])
                new_faces.append([mca, mbc, c])
                new_faces.append([mab, mbc, mca])
        faces = new_faces

    vert_arr = np.asarray(vertices, dtype=np.float64)
    face_arr = np.asarray(faces, dtype=np.int64)
    return vert_arr[face_arr]


def unwarp_mesh_by_heightfield(
    normalized_triangles: np.ndarray,
    surface: MeshHeightFieldSurface,
    *,
    max_edge_xy_mm: float = 3.5,
    chord_tol_mm: float = 0.025,
) -> tuple[np.ndarray, float]:
    """Unwarp a freeform mesh to rest flat on ``Z = 0`` via ``z' = z - H(x, y)``.

    Smoothing and slope clamping can create tiny local negative dips (e.g.
    ~0.2-0.3 mm at a blunt wing leading edge) while 95%+ of the bottom surface
    sits flush near ``z' = 0``.  Instead of lifting the entire part upward by
    that outlier dip (which would leave the first planar slice mostly empty),
    we align the bottom surface flush to ``Z = 0`` and gently clamp only
    sub-zero leading/edge outlier vertices to ``0.0``.

    Returns ``(unwarped_triangles, max_clamped_dip_mm)``.
    """

    subdivided = subdivide_mesh_xy(
        normalized_triangles,
        surface=surface,
        max_edge_xy_mm=max_edge_xy_mm,
        chord_tol_mm=chord_tol_mm,
    )
    unwarped = subdivided.copy()
    h_vals = surface.height(unwarped[..., 0], unwarped[..., 1])
    z_unwarped = unwarped[..., 2] - h_vals

    # Estimate the true bottom surface datum (ignoring tiny negative smoothing
    # outliers) so the bulk of the part's bottom surface sits flush on Z = 0.
    min_z = float(np.min(z_unwarped))
    if min_z > 0.0:
        z_unwarped = z_unwarped - min_z
        clamped_dip = 0.0
    else:
        # Check bottom-facing vertices (those below 25% of part thickness).
        z_span = max(1e-6, float(np.max(z_unwarped) - min_z))
        bottom_verts = z_unwarped[z_unwarped <= min_z + 0.15 * z_span]
        # Use a low positive quantile of bottom vertices as the flush datum if > 0.
        datum = float(np.quantile(bottom_verts, 0.25)) if bottom_verts.size else 0.0
        if datum > 0.0:
            z_unwarped = z_unwarped - datum
        clamped_dip = max(0.0, -float(np.min(z_unwarped)))
        z_unwarped = np.maximum(0.0, z_unwarped)

    unwarped[..., 2] = z_unwarped
    return unwarped, float(clamped_dip)


def extrude_footprint_prism_mesh(
    footprint: Polygon | MultiPolygon,
    height_mm: float,
    *,
    z_bottom_mm: float = 0.0,
    xy_expansion_mm: float = 0.0,
) -> np.ndarray:
    """Extrude a 2-D Shapely footprint into a watertight closed triangular prism mesh."""

    h = float(height_mm)
    if not math.isfinite(h) or h <= 1e-6:
        raise ValueError("prism height_mm must be finite and > 0")

    geom = footprint
    if abs(float(xy_expansion_mm)) > 1e-9:
        geom = geom.buffer(float(xy_expansion_mm), join_style=2)
    geom = geom.buffer(0.0)
    if geom.is_empty:
        raise ValueError("footprint geometry is empty after expansion")

    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    polys = [p for p in polys if isinstance(p, Polygon) and p.area > 1e-6]
    if not polys:
        raise ValueError("footprint geometry contains no valid polygons")

    z0 = float(z_bottom_mm)
    z1 = z0 + h
    triangles: list[list[list[float]]] = []

    for poly in polys:
        # Clean collinear/duplicate ring vertices so triangulation and side walls stay manifold.
        cleaned = poly.simplify(0.05, preserve_topology=True)
        if not isinstance(cleaned, Polygon) or cleaned.is_empty:
            cleaned = poly
        # Triangulate the polygon (including interior holes) using Shapely's CDT.
        cdt = constrained_delaunay_triangles(cleaned)
        cap_tris: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
        for tri in cdt.geoms:
            if not isinstance(tri, Polygon) or tri.area <= 1e-9:
                continue
            if not cleaned.contains(tri.representative_point()):
                continue
            coords = list(tri.exterior.coords)[:3]
            if len(coords) != 3:
                continue
            (x0, y0), (x1, y1), (x2, y2) = (
                (float(coords[0][0]), float(coords[0][1])),
                (float(coords[1][0]), float(coords[1][1])),
                (float(coords[2][0]), float(coords[2][1])),
            )
            area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area2) <= 1e-10:
                continue
            if area2 < 0.0:
                (x1, y1), (x2, y2) = (x2, y2), (x1, y1)
            cap_tris.append(((x0, y0), (x1, y1), (x2, y2)))

        for p0, p1, p2 in cap_tris:
            # Top cap (+Z normal, CCW)
            triangles.append([[p0[0], p0[1], z1], [p1[0], p1[1], z1], [p2[0], p2[1], z1]])
            # Bottom cap (-Z normal, CW)
            triangles.append([[p0[0], p0[1], z0], [p2[0], p2[1], z0], [p1[0], p1[1], z0]])

        # Side walls for exterior ring (CCW -> outward normal) and interior holes (CW -> inward hole normal).
        rings: list[tuple[list[tuple[float, float]], bool]] = [
            (_ring_coords(cleaned.exterior), True)
        ]
        for hole in cleaned.interiors:
            rings.append((_ring_coords(hole), False))

        for coords, expect_ccw in rings:
            if len(coords) < 3:
                continue
            signed = _ring_signed_area(coords)
            if (expect_ccw and signed < 0.0) or (not expect_ccw and signed > 0.0):
                coords = list(reversed(coords))
            n = len(coords)
            for idx in range(n):
                a = coords[idx]
                b = coords[(idx + 1) % n]
                if math.hypot(b[0] - a[0], b[1] - a[1]) <= 1e-9:
                    continue
                triangles.append([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1]])
                triangles.append([[a[0], a[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]])

    if not triangles:
        raise ValueError("extruded footprint prism produced zero triangles")
    return np.asarray(triangles, dtype=np.float64)


def _ring_coords(ring) -> list[tuple[float, float]]:
    pts = [(float(x), float(y)) for x, y in list(ring.coords)[:-1]]
    out: list[tuple[float, float]] = []
    for pt in pts:
        if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > 1e-7:
            out.append(pt)
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-7:
        out.pop()
    return out


def _ring_signed_area(coords: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(coords)
    for i in range(n):
        x0, y0 = coords[i]
        x1, y1 = coords[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _extrapolate_heightfield(
    raw_grid: np.ndarray,
    valid_mask: np.ndarray,
    *,
    relax_iterations: int = 20,
) -> np.ndarray:
    """Fill exterior cells smoothly by iterative nearest-neighbor growth + harmonic relaxation."""

    filled = np.where(valid_mask, raw_grid, 0.0).astype(np.float64)
    known = valid_mask.copy()
    ny, nx = filled.shape
    max_grow = ny + nx

    for _ in range(max_grow):
        if np.all(known):
            break
        acc = np.zeros_like(filled)
        cnt = np.zeros_like(filled)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y0 = max(0, -dy)
            src_y1 = ny - max(0, dy)
            src_x0 = max(0, -dx)
            src_x1 = nx - max(0, dx)
            dst_y0 = max(0, dy)
            dst_y1 = ny - max(0, -dy)
            dst_x0 = max(0, dx)
            dst_x1 = nx - max(0, -dx)
            m = known[src_y0:src_y1, src_x0:src_x1]
            acc[dst_y0:dst_y1, dst_x0:dst_x1] += np.where(m, filled[src_y0:src_y1, src_x0:src_x1], 0.0)
            cnt[dst_y0:dst_y1, dst_x0:dst_x1] += m.astype(np.float64)
        newly = (~known) & (cnt > 0.0)
        if not np.any(newly):
            break
        filled[newly] = acc[newly] / cnt[newly]
        known[newly] = True

    if not np.all(known):
        fallback = float(np.nanmean(raw_grid[valid_mask]))
        filled[~known] = fallback

    # Smooth only the extrapolated exterior while holding interior values fixed.
    exterior = ~valid_mask
    if np.any(exterior):
        for _ in range(relax_iterations):
            padded = np.pad(filled, 1, mode="edge")
            avg = 0.25 * (
                padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
            )
            filled[exterior] = avg[exterior]
    return filled


def _gaussian_smooth_2d(grid: np.ndarray, *, sigma_cells: float) -> np.ndarray:
    if sigma_cells <= 1e-6:
        return grid.copy()
    radius = max(1, int(math.ceil(3.0 * sigma_cells)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_cells) ** 2)
    kernel /= float(np.sum(kernel))

    # Separable 1-D convolution along X then Y with edge padding.
    pad_x = np.pad(grid, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros_like(grid, dtype=np.float64)
    for k, weight in enumerate(kernel):
        tmp += float(weight) * pad_x[:, k : k + grid.shape[1]]

    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(grid, dtype=np.float64)
    for k, weight in enumerate(kernel):
        out += float(weight) * pad_y[k : k + grid.shape[0], :]
    return out


def _clamp_heightfield_gradient(
    grid: np.ndarray,
    *,
    step_mm: float,
    max_tan: float,
    max_iterations: int = 50,
) -> np.ndarray:
    """Gently enforce ``|grad H| <= max_tan`` while preserving smooth shape."""

    out = grid.copy()
    max_diff = max_tan * step_mm
    for _ in range(max_iterations):
        changed = False
        # Horizontal edges
        dx = out[:, 1:] - out[:, :-1]
        over_x = np.abs(dx) > max_diff + 1e-9
        if np.any(over_x):
            excess = 0.5 * (np.abs(dx) - max_diff) * np.sign(dx)
            excess = np.where(over_x, excess, 0.0)
            out[:, :-1] += excess
            out[:, 1:] -= excess
            changed = True
        # Vertical edges
        dy = out[1:, :] - out[:-1, :]
        over_y = np.abs(dy) > max_diff + 1e-9
        if np.any(over_y):
            excess = 0.5 * (np.abs(dy) - max_diff) * np.sign(dy)
            excess = np.where(over_y, excess, 0.0)
            out[:-1, :] += excess
            out[1:, :] -= excess
            changed = True
        if not changed:
            break
    return out


def _extract_footprint_polygon(
    norm_tris: np.ndarray,
    non_vertical_mask: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    footprint_mask: np.ndarray,
    step_mm: float,
) -> Polygon | MultiPolygon:
    """Build an accurate 2-D XY projection polygon of the mesh."""

    idx = np.flatnonzero(non_vertical_mask)
    if idx.size <= 6000:
        tri_polys: list[Polygon] = []
        for tri in norm_tris[idx]:
            poly = Polygon([(float(tri[0, 0]), float(tri[0, 1])), (float(tri[1, 0]), float(tri[1, 1])), (float(tri[2, 0]), float(tri[2, 1]))])
            if poly.is_valid and poly.area > 1e-8:
                tri_polys.append(poly)
        if tri_polys:
            merged = unary_union(tri_polys).buffer(0.0)
            if isinstance(merged, (Polygon, MultiPolygon)) and not merged.is_empty:
                return merged

    # Fallback for dense meshes: union of grid cells inside footprint_mask.
    half = 0.5 * step_mm
    iy, ix = np.nonzero(footprint_mask)
    cells = [
        box(float(xs[c]) - half, float(ys[r]) - half, float(xs[c]) + half, float(ys[r]) + half)
        for r, c in zip(iy.tolist(), ix.tolist())
    ]
    merged = unary_union(cells).buffer(0.0).simplify(0.25 * step_mm, preserve_topology=True)
    if not isinstance(merged, (Polygon, MultiPolygon)) or merged.is_empty:
        raise ValueError("could not extract a valid 2-D footprint polygon")
    return merged
