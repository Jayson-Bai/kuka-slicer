"""Automatic full-layer dense-fiber detection for Core resin extrusion scaling.

When a continuous-fiber layer densely covers an entire deposition layer (e.g.,
unidirectional ~1.9-2.0 mm pitch infill with or without external overhang
bubble turnarounds), the resin layer deposited directly above it shares vertical
volume with the flattened fiber sheet and needs a reduced extrusion scale
(default ``0.8``).  First-layer resin, PVA support, conformal honeycomb bridge
jobs, sparse/local fiber reinforcement, and thin single-wall shells are never
affected.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from .process_params import ProcessParams, RESIN_FIXED_BEAD_WIDTH_MM
from .source_npz import LayerPaths, MaterialPath, SourceJob


_MIN_EVAL_AREA_MM2 = 50.0
_MIN_SOLID_CORE_EROSION_MM = 1.5
_MIN_SOLID_CORE_RATIO = 0.25
_MAX_GRID_DIM = 520
_DEFAULT_CELL_MM = 0.4


@dataclass(frozen=True)
class DenseFiberDetectionReport:
    """Per-job diagnostic summary of dense-fiber covered resin layers."""

    enabled: bool
    target_extrusion_scale: float
    coverage_threshold: float
    fiber_bead_width_mm: float
    triggered_resin_layers: tuple[int, ...] = ()
    layer_coverages: dict[int, float] = None  # type: ignore[assignment]
    layer_solid_core_ratios: dict[int, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.layer_coverages is None:
            object.__setattr__(self, "layer_coverages", {})
        if self.layer_solid_core_ratios is None:
            object.__setattr__(self, "layer_solid_core_ratios", {})

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "enabled": bool(self.enabled),
            "target_extrusion_scale": float(self.target_extrusion_scale),
            "coverage_threshold": float(self.coverage_threshold),
            "fiber_bead_width_mm": float(self.fiber_bead_width_mm),
            "triggered_resin_layers": list(self.triggered_resin_layers),
            "layer_coverages": {
                int(k): round(float(v), 4) for k, v in self.layer_coverages.items()
            },
            "layer_solid_core_ratios": {
                int(k): round(float(v), 4)
                for k, v in self.layer_solid_core_ratios.items()
            },
        }


def _soluble_support_layer_set(job: SourceJob) -> set[int]:
    layers: set[int] = set()
    raw_stages = job.meta.get("material_stages")
    if isinstance(raw_stages, list):
        for stage in raw_stages:
            if not isinstance(stage, dict) or stage.get("role") != "support_pva":
                continue
            lrange = stage.get("layer_range")
            if isinstance(lrange, (list, tuple)) and len(lrange) == 2:
                layers.update(range(int(lrange[0]), int(lrange[1]) + 1))
    return layers


def _source_path_role(
    job: SourceJob,
    material: str,
    layer_index: int,
    order: int,
) -> str | None:
    roles_root = job.meta.get("path_roles")
    if not isinstance(roles_root, dict):
        return None
    material_roles = roles_root.get(material)
    if not isinstance(material_roles, dict):
        return None
    layer_roles = material_roles.get(str(layer_index))
    if not isinstance(layer_roles, list) or order < 0 or order >= len(layer_roles):
        return None
    role = layer_roles[order]
    return role if isinstance(role, str) else None


def _resin_part_paths(
    job: SourceJob,
    layer: LayerPaths,
    soluble_support_layers: set[int],
) -> list[MaterialPath]:
    if layer.index in soluble_support_layers:
        return []
    out: list[MaterialPath] = []
    for path in layer.resin_paths:
        role = _source_path_role(job, "R", layer.index, int(path.order))
        if role in ("brim", "support", "support_interface"):
            continue
        if len(path.points) >= 2:
            out.append(path)
    return out


def _resin_bead_width_mm(job: SourceJob) -> float:
    slicing = job.meta.get("slicing")
    if isinstance(slicing, dict):
        for key in ("planning_line_width", "line_width"):
            raw = slicing.get(key)
            try:
                val = float(raw) if raw is not None else 0.0
            except (TypeError, ValueError):
                val = 0.0
            if math.isfinite(val) and 0.5 <= val <= 5.0:
                return val
    return float(RESIN_FIXED_BEAD_WIDTH_MM)


def _disk_offsets(radius_mm: float, cell_mm: float) -> tuple[np.ndarray, np.ndarray]:
    # Each grid cell already represents width ``cell_mm``; stamping offsets up to
    # ``radius_mm`` keeps adjacent 1.9-2.0 mm passes cleanly fused while keeping
    # >= 3.5-4.0 mm sparse passes clearly separated.
    rad_cells = max(1, int(math.ceil(radius_mm / cell_mm)))
    coords = np.arange(-rad_cells, rad_cells + 1, dtype=np.int32)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    dist = np.hypot(gx * cell_mm, gy * cell_mm)
    mask = dist <= (radius_mm + 0.15 * cell_mm)
    return gx[mask], gy[mask]


def _sample_paths_xy(
    paths: Iterable[MaterialPath],
    step_mm: float,
    *,
    clip_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    for path in paths:
        pts = np.asarray(path.points[:, :2], dtype=np.float64)
        if len(pts) < 2:
            continue
        p0 = pts[:-1]
        p1 = pts[1:]
        if clip_bounds is not None:
            xmin, xmax, ymin, ymax = clip_bounds
            seg_min_x = np.minimum(p0[:, 0], p1[:, 0])
            seg_max_x = np.maximum(p0[:, 0], p1[:, 0])
            seg_min_y = np.minimum(p0[:, 1], p1[:, 1])
            seg_max_y = np.maximum(p0[:, 1], p1[:, 1])
            keep = (
                (seg_max_x >= xmin)
                & (seg_min_x <= xmax)
                & (seg_max_y >= ymin)
                & (seg_min_y <= ymax)
            )
            if not np.any(keep):
                continue
            p0 = p0[keep]
            p1 = p1[keep]

        diff = p1 - p0
        seg_len = np.hypot(diff[:, 0], diff[:, 1])
        valid = seg_len > 1e-9
        if not np.any(valid):
            continue
        p0 = p0[valid]
        diff = diff[valid]
        seg_len = seg_len[valid]

        # Vectorized sampling per segment group
        n_steps = np.maximum(1, np.ceil(seg_len / step_mm).astype(np.int32))
        total_pts = int(np.sum(n_steps + 1))
        if total_pts == 0:
            continue
        seg_ids = np.repeat(np.arange(len(seg_len), dtype=np.int32), n_steps + 1)
        # Local index within each segment from 0..n_steps
        ends = np.cumsum(n_steps + 1)
        starts = ends - (n_steps + 1)
        local_idx = np.arange(total_pts, dtype=np.float64) - np.repeat(starts, n_steps + 1)
        t = local_idx / np.repeat(n_steps.astype(np.float64), n_steps + 1)
        xs = p0[seg_ids, 0] + diff[seg_ids, 0] * t
        ys = p0[seg_ids, 1] + diff[seg_ids, 1] * t
        if clip_bounds is not None:
            xmin, xmax, ymin, ymax = clip_bounds
            in_box = (xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)
            xs = xs[in_box]
            ys = ys[in_box]
        if len(xs):
            xs_list.append(xs)
            ys_list.append(ys)

    if not xs_list:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(xs_list), np.concatenate(ys_list)


def _rasterize_paths(
    paths: Iterable[MaterialPath],
    *,
    origin_x: float,
    origin_y: float,
    nx: int,
    ny: int,
    cell_mm: float,
    bead_width_mm: float,
    clip_bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    mask = np.zeros((ny, nx), dtype=bool)
    xs, ys = _sample_paths_xy(paths, step_mm=cell_mm * 0.5, clip_bounds=clip_bounds)
    if len(xs) == 0:
        return mask

    ix = np.floor((xs - origin_x) / cell_mm).astype(np.int32)
    iy = np.floor((ys - origin_y) / cell_mm).astype(np.int32)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = ix[valid]
    iy = iy[valid]
    if len(ix) == 0:
        return mask

    # Deduplicate center pixels before disk dilation for speed.
    center_mask = np.zeros((ny, nx), dtype=bool)
    center_mask[iy, ix] = True
    cy, cx = np.nonzero(center_mask)

    ox, oy = _disk_offsets(0.5 * bead_width_mm, cell_mm)
    for dx, dy in zip(ox.tolist(), oy.tolist()):
        tx = cx + dx
        ty = cy + dy
        ok = (tx >= 0) & (tx < nx) & (ty >= 0) & (ty < ny)
        mask[ty[ok], tx[ok]] = True
    return mask


def _erode_disk(mask: np.ndarray, radius_mm: float, cell_mm: float) -> np.ndarray:
    """Binary morphological erosion with a disk structuring element."""
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    ox, oy = _disk_offsets(radius_mm, cell_mm)
    ny, nx = mask.shape
    pad_x = int(np.max(np.abs(ox)))
    pad_y = int(np.max(np.abs(oy)))
    padded = np.pad(mask, ((pad_y, pad_y), (pad_x, pad_x)), mode="constant", constant_values=False)
    eroded = np.ones((ny, nx), dtype=bool)
    for dx, dy in zip(ox.tolist(), oy.tolist()):
        y0 = pad_y + dy
        x0 = pad_x + dx
        eroded &= padded[y0 : y0 + ny, x0 : x0 + nx]
        if not np.any(eroded):
            return eroded
    return eroded


def evaluate_dense_fiber_coverage(
    resin_paths: list[MaterialPath],
    fiber_paths: list[MaterialPath],
    *,
    resin_bead_width_mm: float,
    fiber_bead_width_mm: float,
) -> tuple[float, float, float]:
    """Return ``(coverage_ratio, solid_core_ratio, overlap_area_mm2)``."""
    if not resin_paths or not fiber_paths:
        return 0.0, 0.0, 0.0

    resin_xy = np.vstack([np.asarray(p.points[:, :2], dtype=np.float64) for p in resin_paths if len(p.points) >= 2])
    if len(resin_xy) < 2:
        return 0.0, 0.0, 0.0

    pad_mm = max(resin_bead_width_mm, fiber_bead_width_mm) * 0.75 + 1.0
    min_x = float(np.min(resin_xy[:, 0])) - pad_mm
    max_x = float(np.max(resin_xy[:, 0])) + pad_mm
    min_y = float(np.min(resin_xy[:, 1])) - pad_mm
    max_y = float(np.max(resin_xy[:, 1])) + pad_mm
    span_x = max(1e-3, max_x - min_x)
    span_y = max(1e-3, max_y - min_y)

    cell_mm = max(_DEFAULT_CELL_MM, max(span_x, span_y) / float(_MAX_GRID_DIM))
    nx = max(1, int(math.ceil(span_x / cell_mm)) + 1)
    ny = max(1, int(math.ceil(span_y / cell_mm)) + 1)
    clip_bounds = (min_x - fiber_bead_width_mm, max_x + fiber_bead_width_mm,
                   min_y - fiber_bead_width_mm, max_y + fiber_bead_width_mm)

    resin_mask = _rasterize_paths(
        resin_paths,
        origin_x=min_x,
        origin_y=min_y,
        nx=nx,
        ny=ny,
        cell_mm=cell_mm,
        bead_width_mm=resin_bead_width_mm,
    )
    resin_pixels = int(np.count_nonzero(resin_mask))
    if resin_pixels == 0:
        return 0.0, 0.0, 0.0

    fiber_mask = _rasterize_paths(
        fiber_paths,
        origin_x=min_x,
        origin_y=min_y,
        nx=nx,
        ny=ny,
        cell_mm=cell_mm,
        bead_width_mm=fiber_bead_width_mm,
        clip_bounds=clip_bounds,
    )
    overlap_mask = resin_mask & fiber_mask
    overlap_pixels = int(np.count_nonzero(overlap_mask))
    coverage = float(overlap_pixels) / float(resin_pixels)
    overlap_area_mm2 = float(overlap_pixels) * (cell_mm * cell_mm)

    if overlap_pixels == 0 or overlap_area_mm2 < _MIN_EVAL_AREA_MM2:
        return coverage, 0.0, overlap_area_mm2

    # Erode by 1.5 mm radius: 2.0 mm single-wall honeycombs, standalone 2 mm
    # tracks, and 4 mm sparse fiber stripes vanish completely (0% solid core),
    # whereas continuous dense infill sheets keep a large solid interior core.
    eroded = _erode_disk(overlap_mask, _MIN_SOLID_CORE_EROSION_MM, cell_mm)
    solid_core_ratio = float(np.count_nonzero(eroded)) / float(overlap_pixels)
    return coverage, solid_core_ratio, overlap_area_mm2


def detect_dense_fiber_covered_resin_layers(
    job: SourceJob,
    params: ProcessParams,
) -> DenseFiberDetectionReport:
    """Detect resin layers sitting directly on top of a full-layer dense fiber sheet."""
    enabled = bool(params.resin.auto_dense_fiber_extrusion_enabled)
    target_scale = float(params.resin.dense_fiber_extrusion_scale)
    threshold = float(params.resin.dense_fiber_coverage_threshold)
    fiber_width = float(params.resin.dense_fiber_bead_width_mm)

    if not enabled:
        return DenseFiberDetectionReport(
            enabled=False,
            target_extrusion_scale=target_scale,
            coverage_threshold=threshold,
            fiber_bead_width_mm=fiber_width,
        )

    # Conformal lattice / solid double-sine bridge jobs already bake per-segment
    # fiber deduction into their authored source E arrays upstream.
    if isinstance(job.meta.get("conformal_lattice_path_bridge"), dict):
        return DenseFiberDetectionReport(
            enabled=True,
            target_extrusion_scale=target_scale,
            coverage_threshold=threshold,
            fiber_bead_width_mm=fiber_width,
        )

    # First resin layer is unconditionally exempt.
    first_resin_layer_index: int | None = None
    for layer in job.layers:
        if layer.resin_paths:
            first_resin_layer_index = layer.index
            break

    if first_resin_layer_index is None:
        return DenseFiberDetectionReport(
            enabled=True,
            target_extrusion_scale=target_scale,
            coverage_threshold=threshold,
            fiber_bead_width_mm=fiber_width,
        )

    soluble_support_layers = _soluble_support_layer_set(job)
    resin_width = _resin_bead_width_mm(job)

    triggered: list[int] = []
    coverages: dict[int, float] = {}
    core_ratios: dict[int, float] = {}

    prev_deposition_layer: LayerPaths | None = None
    for layer in job.layers:
        has_any_deposition = bool(layer.resin_paths or layer.fiber_paths)
        if not has_any_deposition:
            continue

        if (
            layer.index != first_resin_layer_index
            and prev_deposition_layer is not None
            and prev_deposition_layer.fiber_paths
            and layer.resin_paths
        ):
            resin_part_paths = _resin_part_paths(job, layer, soluble_support_layers)
            if resin_part_paths:
                coverage, solid_core_ratio, overlap_area = evaluate_dense_fiber_coverage(
                    resin_part_paths,
                    prev_deposition_layer.fiber_paths,
                    resin_bead_width_mm=resin_width,
                    fiber_bead_width_mm=fiber_width,
                )
                coverages[layer.index] = coverage
                core_ratios[layer.index] = solid_core_ratio
                if (
                    coverage >= threshold
                    and overlap_area >= _MIN_EVAL_AREA_MM2
                    and solid_core_ratio >= _MIN_SOLID_CORE_RATIO
                ):
                    triggered.append(layer.index)

        prev_deposition_layer = layer

    return DenseFiberDetectionReport(
        enabled=True,
        target_extrusion_scale=target_scale,
        coverage_threshold=threshold,
        fiber_bead_width_mm=fiber_width,
        triggered_resin_layers=tuple(triggered),
        layer_coverages=coverages,
        layer_solid_core_ratios=core_ratios,
    )
