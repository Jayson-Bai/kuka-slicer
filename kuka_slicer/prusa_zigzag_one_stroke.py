"""Single-stroke zigzag resin infill with zero-E boundary connectors for Prusa.

This pass is strictly scoped to the Prusa resin pipeline (both planar G-code
``SourceJob`` and external-NPZ / curved-surface ``ExternalSourceJob`` paths).
When enabled (the default), it replaces native Prusa zigzag/rectilinear
``role == "infill"`` strokes on each eligible layer with clean uniform-width
parallel scanlines partitioned into y-monotone pockets (Boustrophedon
decomposition) and joined inside each connected infill region via boundary-
following **zero-extrusion** (``dE = 0``) connector segments.

Why replace instead of only concatenating native strokes:
- PrusaSlicer 2.9.6 hardcodes ``stInternalSolid`` layers (e.g. internal bottom
  and top solid layers) to ``ipEnsuring`` (Arachne variable-width fill), which
  fragments concave transitions into dozens of disconnected bars with tiny
  variable-width hexagonal end-loops.
- Regenerating scanlines directly from each layer's cross-section polygon
  eliminates those fragments while preserving Prusa's native Brim, perimeters,
  fill angle schedule, effective fill width (including ``match_first_layer_fill``),
  and extrusion flow rate (``dE/dL``).

Topological guarantee:
- Each connected infill polygon (including non-convex shapes and polygons with
  internal holes) becomes **exactly 1** continuous deposited path with
  monotonically non-decreasing cumulative ``E`` (matching the downstream
  zero-E connector contract used by ``honeycomb_pathing``).
- Genuinely disconnected infill islands each become 1 continuous stroke, linked
  by ``HoleSafeTravelRouter`` non-depositing travels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import importlib
import math
import re

import numpy as np
from shapely import affinity, clip_by_rect
from shapely.geometry import (
    GeometryCollection,
    LineString,
    LinearRing,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
)
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep

from .external_npz import ExternalSourceJob, MaterialPaths, TravelPaths
from .honeycomb_pathing import HoleSafeTravelRouter, solid_geometry_at_z
from .prusa_contour_travel import (
    LayerTravelContext,
    _PERIMETER_ROLES,
    _SETUP_ROLES,
    _optimize_perimeter_run,
    assign_paths_to_solid_polygons,
    order_islands_nearest,
    reanchor_layer_perimeters,
)
from .prusa_short_infill import (
    PrusaLayerMotion,
    _build_layer_router,
    _default_motions,
    _last_deposit_index,
    _route_xy_points,
)
from .stl_io import Mesh


DEFAULT_PRUSA_INFILL_ZIGZAG_ONE_STROKE = True

ZIGZAG_ONE_STROKE_PATTERNS = frozenset(
    {
        "zigzag_horizontal",
        "zigzag_vertical",
        "zigzag_plus45",
        "zigzag_minus45",
        "zigzag",
        "isotropic",
        "isotropic_from_first",
        "rectilinear",
        "aligned_rectilinear",
        "line",
    }
)

_ISOTROPIC_ANGLES_DEG = (90.0, 45.0, -45.0, 0.0)
_FIXED_ANGLES_DEG = {
    "zigzag_horizontal": 0.0,
    "zigzag_vertical": 90.0,
    "zigzag_plus45": 45.0,
    "zigzag_minus45": -45.0,
    "aligned_rectilinear": 45.0,
}
_DEFAULT_FILAMENT_DIAMETER_MM = 1.75
_DEFAULT_SOLID_SHELL_LAYERS = 3
_DEDUP_EPS_MM = 1e-6
_INSIDE_BUFFER_MM = 1e-4
_INTER_RING_BRIDGE_PENALTY = 1.5
_EXACT_DP_MAX_POCKETS = 8
_BOUNDARY_SEAL_TURNAROUND_SHARE = 0.5
_BOUNDARY_SEAL_STEP_FACTOR = 1.0
_BOUNDARY_SEAL_SMOOTH_SIGMA_FACTOR = 0.45
_BOUNDARY_SEAL_DEADBAND_RATIO = 0.02
_BOUNDARY_SEAL_MIN_VISUAL_RATIO = 0.05
_BOUNDARY_SEAL_VISUAL_GAP_EPS_MM2 = 1e-3
_BOUNDARY_SEAL_MERGE_RATE_TOL_RATIO = 0.04
_BOUNDARY_SEAL_MIN_EDGE_MM = 0.08
_BOUNDARY_SEAL_MAX_CHORD_FACTOR = 10.0
_RESIDUAL_SPUR_MIN_AREA_FACTOR = 0.05
_RESIDUAL_SPUR_MIN_LEN_MM = 0.25
_RESIDUAL_SPUR_MIN_FLOW_RATIO = 0.08
_COLLINEAR_SIN_EPS = 1e-4
_NON_PERIMETER_ROLES = frozenset({"infill", "brim", "raft", "skirt", "support", "wipe", "travel"})
_PIECEWISE_E_PROCESSING_META = {
    "source_e_profile_mode": "piecewise_preserve_v1",
    "zero_e_connector_semantics": "print_context_constant_e",
}
_Z_COMMENT_RE = re.compile(r"^;Z:([+-]?\d+(?:\.\d+)?)\s*$")
_TYPE_COMMENT_RE = re.compile(r"^;TYPE:(.+?)\s*$")
_WIDTH_COMMENT_RE = re.compile(r"^;WIDTH:([+-]?\d+(?:\.\d+)?)\s*$")
_GCODE_X_RE = re.compile(r"(?:^|\s)[Xx]([+-]?\d+(?:\.\d+)?)")
_GCODE_Y_RE = re.compile(r"(?:^|\s)[Yy]([+-]?\d+(?:\.\d+)?)")
_GCODE_E_RE = re.compile(r"(?:^|\s)[Ee]([+-]?\d+(?:\.\d+)?)")


@dataclass(frozen=True, slots=True)
class PrusaZigzagOneStrokeLayerReport:
    """Compact per-layer audit summary."""

    layer_index: int
    before_infill_count: int
    after_infill_count: int
    component_count: int
    pocket_count: int
    zero_e_connector_count: int
    zero_e_connector_length_mm: float
    angle_deg: float
    spacing_mm: float
    fill_width_mm: float
    e_per_mm: float | None
    boundary_seal_length_mm: float = 0.0
    boundary_seal_e: float = 0.0
    residual_spur_count: int = 0

    def to_metadata(self) -> dict[str, object]:
        return {
            "before": int(self.before_infill_count),
            "after": int(self.after_infill_count),
            "components": int(self.component_count),
            "pockets": int(self.pocket_count),
            "zero_e_connectors": int(self.zero_e_connector_count),
            "zero_e_length_mm": round(float(self.zero_e_connector_length_mm), 4),
            "boundary_seal_length_mm": round(float(self.boundary_seal_length_mm), 4),
            "boundary_seal_e": round(float(self.boundary_seal_e), 6),
            "residual_spurs": int(self.residual_spur_count),
            "angle_deg": float(self.angle_deg),
            "spacing_mm": round(float(self.spacing_mm), 6),
            "fill_width_mm": round(float(self.fill_width_mm), 6),
            "e_per_mm": None if self.e_per_mm is None else round(float(self.e_per_mm), 8),
        }


@dataclass(frozen=True, slots=True)
class PrusaZigzagOneStrokeReport:
    """Compact job-level audit record attached to metadata."""

    enabled: bool
    changed_layers: list[int]
    original_infill_count_total: int
    resulting_infill_count_total: int
    zero_e_connector_count_total: int
    zero_e_connector_length_mm_total: float
    by_layer: dict[str, dict[str, object]]
    boundary_seal_length_mm_total: float = 0.0
    boundary_seal_e_total: float = 0.0
    residual_spur_count_total: int = 0

    def to_metadata(self) -> dict[str, object]:
        return {
            "enabled": bool(self.enabled),
            "connector_mode": "boundary_zero_e",
            "boundary_seal_mode": "void_ironing_v1",
            "changed_layers": list(self.changed_layers),
            "original_infill_count_total": int(self.original_infill_count_total),
            "resulting_infill_count_total": int(self.resulting_infill_count_total),
            "zero_e_connector_count_total": int(self.zero_e_connector_count_total),
            "zero_e_connector_length_mm_total": round(
                float(self.zero_e_connector_length_mm_total), 4
            ),
            "boundary_seal_length_mm_total": round(
                float(self.boundary_seal_length_mm_total), 4
            ),
            "boundary_seal_e_total": round(float(self.boundary_seal_e_total), 6),
            "residual_spur_count_total": int(self.residual_spur_count_total),
            "by_layer": dict(self.by_layer),
        }


@dataclass(frozen=True, slots=True)
class _GcodeLayerHints:
    has_solid_infill: bool = False
    has_internal_infill: bool = False
    nominal_width_mm: float | None = None
    ext_perimeter_width_mm: float | None = None
    perimeter_width_mm: float | None = None


@dataclass(frozen=True, slots=True)
class _ScanSegment:
    row: int
    y: float
    x0: float
    x1: float


@dataclass(slots=True)
class _MonotonePocket:
    segments: list[_ScanSegment]
    rate_scale: float = 1.0
    effective_spacing: float = 0.0
    is_solid: bool = False


def is_zigzag_one_stroke_eligible_pattern(pattern: str) -> bool:
    """Return True when ``pattern`` is a parallel-line zigzag/rectilinear pattern."""

    return str(pattern) in ZIGZAG_ONE_STROKE_PATTERNS


def resolve_prusa_layer_angle_deg(pattern: str, part_layer_index: int) -> float:
    """Return the actual deposited scanline angle (degrees) for a part layer."""

    key = str(pattern)
    if key in _FIXED_ANGLES_DEG:
        return float(_FIXED_ANGLES_DEG[key])
    if key in ("isotropic", "isotropic_from_first"):
        return float(_ISOTROPIC_ANGLES_DEG[part_layer_index % len(_ISOTROPIC_ANGLES_DEG)])
    # Prusa default rectilinear/line/zigzag starts at 45 deg and alternates 90 deg.
    return 45.0 if (part_layer_index % 2 == 0) else 135.0


def _prusa_flow_spacing(width_mm: float, layer_height_mm: float) -> float:
    """PrusaSlicer rounded-rectangle flow spacing ``w - h * (1 - pi/4)``."""

    overlap_loss = float(layer_height_mm) * (1.0 - math.pi * 0.25)
    return max(float(width_mm) - overlap_loss, float(width_mm) * 0.25, 1e-3)


def _prusa_default_e_per_mm(width_mm: float, layer_height_mm: float) -> float:
    """Fallback linear E/mm for 1.75 mm filament using Prusa's rounded rectangle."""

    h = float(layer_height_mm)
    w = max(float(width_mm), h)
    area = (w - h) * h + math.pi * (0.5 * h) ** 2
    filament_area = math.pi * (0.5 * _DEFAULT_FILAMENT_DIAMETER_MM) ** 2
    return float(area / filament_area)


def _parse_gcode_layer_hints(
    native_gcode: bytes | str | None,
    z_translation_mm: float = 0.0,
) -> dict[int, _GcodeLayerHints]:
    """Extract per-Z infill/perimeter type and length-weighted width hints from G-code.

    PrusaSlicer emits ``;WIDTH:`` only when the extrusion width changes, so the
    active width is tracked statefully across ``;TYPE:`` and ``;Z:`` boundaries
    and weighted by deposited XY segment length.  This prevents short tapered
    ``ipEnsuring`` end-ramps (e.g. ``1.8073 mm`` next to ``2.0 mm`` scanlines)
    from overriding the nominal fill width.
    """

    if not native_gcode:
        return {}
    text = (
        native_gcode.decode("utf-8", errors="ignore")
        if isinstance(native_gcode, bytes)
        else str(native_gcode)
    )
    solid_flags: dict[int, bool] = defaultdict(bool)
    internal_flags: dict[int, bool] = defaultdict(bool)
    infill_weighted: dict[int, list[tuple[float, float]]] = defaultdict(list)
    ext_weighted: dict[int, list[tuple[float, float]]] = defaultdict(list)
    perim_weighted: dict[int, list[tuple[float, float]]] = defaultdict(list)
    infill_tags: dict[int, list[float]] = defaultdict(list)
    ext_tags: dict[int, list[float]] = defaultdict(list)
    perim_tags: dict[int, list[float]] = defaultdict(list)

    cur_z_key: int | None = None
    cur_role: str = ""
    cur_width: float | None = None
    abs_xyz = True
    abs_e = True
    cur_x = 0.0
    cur_y = 0.0
    cur_e = 0.0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(";"):
            zm = _Z_COMMENT_RE.match(line)
            if zm is not None:
                z_val = float(zm.group(1)) + float(z_translation_mm)
                cur_z_key = int(round(z_val * 1000.0))
                continue
            tm = _TYPE_COMMENT_RE.match(line)
            if tm is not None:
                cur_role = tm.group(1).strip().upper()
                if cur_z_key is not None:
                    if cur_role == "INTERNAL INFILL":
                        internal_flags[cur_z_key] = True
                    elif "INFILL" in cur_role:
                        solid_flags[cur_z_key] = True
                continue
            wm = _WIDTH_COMMENT_RE.match(line)
            if wm is not None:
                w_val = float(wm.group(1))
                if math.isfinite(w_val) and w_val > 0.0:
                    cur_width = w_val
                    if cur_z_key is not None:
                        if cur_role == "EXTERNAL PERIMETER":
                            ext_tags[cur_z_key].append(w_val)
                        elif "PERIMETER" in cur_role:
                            perim_tags[cur_z_key].append(w_val)
                        elif "INFILL" in cur_role:
                            infill_tags[cur_z_key].append(w_val)
            continue

        semi = line.find(";")
        if semi != -1:
            line = line[:semi].strip()
            if not line:
                continue
        head = line.split(None, 1)[0].upper()
        if head == "G90":
            abs_xyz = True
            continue
        if head == "G91":
            abs_xyz = False
            continue
        if head == "M82":
            abs_e = True
            continue
        if head == "M83":
            abs_e = False
            continue
        if head == "G92":
            xm = _GCODE_X_RE.search(line)
            ym = _GCODE_Y_RE.search(line)
            em = _GCODE_E_RE.search(line)
            if xm is not None:
                cur_x = float(xm.group(1))
            if ym is not None:
                cur_y = float(ym.group(1))
            if em is not None:
                cur_e = float(em.group(1))
            continue
        if head not in ("G0", "G1"):
            continue

        prev_x, prev_y, prev_e = cur_x, cur_y, cur_e
        xm = _GCODE_X_RE.search(line)
        ym = _GCODE_Y_RE.search(line)
        em = _GCODE_E_RE.search(line)
        if xm is not None:
            xv = float(xm.group(1))
            cur_x = xv if abs_xyz else (cur_x + xv)
        if ym is not None:
            yv = float(ym.group(1))
            cur_y = yv if abs_xyz else (cur_y + yv)
        if em is not None:
            ev = float(em.group(1))
            cur_e = ev if abs_e else (cur_e + ev)
        if head != "G1" or cur_z_key is None or cur_width is None:
            continue
        de = cur_e - prev_e
        if de <= 1e-12:
            continue
        seg_len = math.hypot(cur_x - prev_x, cur_y - prev_y)
        if seg_len <= 1e-6:
            continue
        if cur_role == "EXTERNAL PERIMETER":
            ext_weighted[cur_z_key].append((cur_width, seg_len))
        elif "PERIMETER" in cur_role:
            perim_weighted[cur_z_key].append((cur_width, seg_len))
        elif "INFILL" in cur_role:
            infill_weighted[cur_z_key].append((cur_width, seg_len))

    def _pick_width(
        weighted: list[tuple[float, float]] | None,
        tags: list[float] | None,
    ) -> float | None:
        if weighted:
            return _weighted_median(weighted)
        if tags:
            ordered = sorted(tags)
            return float(ordered[len(ordered) // 2])
        return None

    result: dict[int, _GcodeLayerHints] = {}
    all_keys = (
        set(solid_flags)
        | set(internal_flags)
        | set(infill_weighted)
        | set(ext_weighted)
        | set(perim_weighted)
        | set(infill_tags)
        | set(ext_tags)
        | set(perim_tags)
    )
    for key in all_keys:
        result[key] = _GcodeLayerHints(
            has_solid_infill=bool(solid_flags.get(key, False)),
            has_internal_infill=bool(internal_flags.get(key, False)),
            nominal_width_mm=_pick_width(infill_weighted.get(key), infill_tags.get(key)),
            ext_perimeter_width_mm=_pick_width(ext_weighted.get(key), ext_tags.get(key)),
            perimeter_width_mm=_pick_width(perim_weighted.get(key), perim_tags.get(key)),
        )
    return result


def _estimate_infill_e_per_mm(
    paths: list[np.ndarray],
    extrusions: list[np.ndarray | None],
    infill_indices: list[int],
    *,
    fill_width_mm: float,
    layer_height_mm: float,
) -> float | None:
    """Return length-weighted median ``dE/dL`` across native infill segments."""

    has_any_profile = any(
        idx < len(extrusions) and extrusions[idx] is not None
        for idx in infill_indices
    )
    if not has_any_profile:
        return None

    long_rates: list[tuple[float, float]] = []
    all_rates: list[tuple[float, float]] = []
    min_long = max(float(fill_width_mm) * 0.5, 0.2)
    for idx in infill_indices:
        if idx >= len(extrusions) or extrusions[idx] is None:
            continue
        pts = np.asarray(paths[idx], dtype=np.float64)
        ext = np.asarray(extrusions[idx], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or ext.shape[0] != pts.shape[0]:
            continue
        seg_lens = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        seg_de = np.diff(ext)
        for length, de in zip(seg_lens.tolist(), seg_de.tolist()):
            if length <= 1e-6 or de <= 0.0:
                continue
            rate = de / length
            if not math.isfinite(rate) or rate <= 0.0:
                continue
            all_rates.append((rate, length))
            if length >= min_long:
                long_rates.append((rate, length))

    samples = long_rates if long_rates else all_rates
    if not samples:
        return _prusa_default_e_per_mm(fill_width_mm, layer_height_mm)
    return _weighted_median(samples)


def _weighted_median(pairs: list[tuple[float, float]]) -> float:
    ordered = sorted(pairs, key=lambda item: item[0])
    total_w = sum(weight for _, weight in ordered)
    if total_w <= 0.0:
        return float(ordered[len(ordered) // 2][0])
    half = 0.5 * total_w
    acc = 0.0
    for value, weight in ordered:
        acc += weight
        if acc >= half:
            return float(value)
    return float(ordered[-1][0])


def _resolve_layer_widths(
    config,
    *,
    is_first_part_layer: bool,
    layer_height_mm: float,
    first_layer_height_mm: float,
    gcode_hint: _GcodeLayerHints | None,
) -> tuple[float, float, float]:
    """Return ``(ext_perimeter_width, inner_perimeter_width, fill_width)``."""

    line_w = float(config.line_width)
    geom = config.prusa_geometry
    # Native bridge keeps Prusa's 200% * first_layer_height first-layer
    # smoothing width when match_first_layer_fill is enabled, and aligns
    # first_layer_extrusion_width with line_width otherwise.  When inspecting
    # G-code with a different emitted width, gcode_hint below still overrides
    # each role to match the actually printed track width.
    if geom.match_first_layer_fill:
        first_default_w = max(2.0 * float(first_layer_height_mm), 1e-3)
    else:
        first_default_w = max(line_w, 1e-3)
    if is_first_part_layer:
        ext_w = float(first_default_w)
        perim_w = float(first_default_w)
        fill_w = float(first_default_w)
    else:
        ext_w = (
            float(geom.external_perimeter_width)
            if geom.external_perimeter_width is not None
            else line_w
        )
        perim_w = (
            float(geom.perimeter_width)
            if geom.perimeter_width is not None
            else line_w
        )
        if geom.match_first_layer_fill:
            fill_w = float(first_default_w)
        elif geom.infill_width is not None:
            fill_w = float(geom.infill_width)
        else:
            fill_w = line_w

    if gcode_hint is not None:
        if (
            gcode_hint.ext_perimeter_width_mm is not None
            and gcode_hint.ext_perimeter_width_mm > 0.0
        ):
            hint_ext = float(gcode_hint.ext_perimeter_width_mm)
            if 0.2 * min(ext_w, line_w) <= hint_ext <= 2.5 * max(ext_w, line_w):
                ext_w = hint_ext
        if (
            gcode_hint.perimeter_width_mm is not None
            and gcode_hint.perimeter_width_mm > 0.0
        ):
            hint_perim = float(gcode_hint.perimeter_width_mm)
            if 0.2 * min(perim_w, line_w) <= hint_perim <= 2.5 * max(perim_w, line_w):
                perim_w = hint_perim
        if (
            gcode_hint.nominal_width_mm is not None
            and gcode_hint.nominal_width_mm > 0.0
        ):
            nominal = float(gcode_hint.nominal_width_mm)
            if 0.2 * min(fill_w, line_w) <= nominal <= 2.5 * max(fill_w, line_w):
                fill_w = nominal
    return ext_w, perim_w, fill_w


def _compute_infill_centerline_inset(
    *,
    perimeter_count: int,
    ext_width_mm: float,
    perim_width_mm: float,
    fill_width_mm: float,
    layer_height_mm: float,
    overlap_percent: float,
) -> float:
    """Compute inward offset from the part boundary to infill centerline endpoints."""

    fill_s = _prusa_flow_spacing(fill_width_mm, layer_height_mm)
    if perimeter_count <= 0:
        return 0.5 * fill_s
    ext_s = _prusa_flow_spacing(ext_width_mm, layer_height_mm)
    perim_s = _prusa_flow_spacing(perim_width_mm, layer_height_mm)
    inner_s = ext_s if perimeter_count == 1 else perim_s
    innermost_center = 0.5 * ext_width_mm + max(0, perimeter_count - 1) * perim_s
    ov_frac = max(0.0, min(0.99, float(overlap_percent) * 0.01))
    overlap_mm = min(ov_frac * inner_s, 0.5 * inner_s + 0.45 * fill_s)
    inset = innermost_center + 0.5 * inner_s + 0.5 * fill_s - overlap_mm
    return max(inset, innermost_center + 0.05)


def _extract_polygons(geometry) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    gtype = geometry.geom_type
    if gtype == "Polygon":
        return [geometry] if geometry.area > 1e-8 else []
    if gtype in ("MultiPolygon", "GeometryCollection"):
        out: list[Polygon] = []
        for item in geometry.geoms:
            out.extend(_extract_polygons(item))
        return out
    return []


def _extract_horizontal_segments(geometry, *, row: int, y: float, min_len: float) -> list[_ScanSegment]:
    if geometry is None or geometry.is_empty:
        return []
    gtype = geometry.geom_type
    raw_lines: list[LineString] = []
    if gtype == "LineString":
        raw_lines.append(geometry)
    elif gtype in ("MultiLineString", "GeometryCollection"):
        for item in geometry.geoms:
            if item.geom_type == "LineString":
                raw_lines.append(item)
    segments: list[_ScanSegment] = []
    for line in raw_lines:
        coords = line.coords
        if len(coords) < 2:
            continue
        x0 = float(coords[0][0])
        x1 = float(coords[-1][0])
        if x1 < x0:
            x0, x1 = x1, x0
        if x1 - x0 >= min_len:
            segments.append(_ScanSegment(row=row, y=float(y), x0=x0, x1=x1))
    segments.sort(key=lambda seg: (seg.x0, seg.x1))
    # Merge virtually touching collinear fragments.
    merged: list[_ScanSegment] = []
    for seg in segments:
        if merged and seg.x0 <= merged[-1].x1 + 1e-5:
            prev = merged[-1]
            merged[-1] = _ScanSegment(row=row, y=prev.y, x0=prev.x0, x1=max(prev.x1, seg.x1))
        else:
            merged.append(seg)
    return merged


def _scanline_y_levels(min_y: float, max_y: float, spacing: float) -> list[float]:
    span = float(max_y - min_y)
    if span <= 1e-6:
        return []
    if span < spacing:
        return [0.5 * (min_y + max_y)]
    count = int(math.floor(span / spacing)) + 1
    remainder = span - (count - 1) * spacing
    if remainder < 1e-4 and count >= 2:
        # Keep the first and last scanlines slightly inside tangent extrema.
        margin = min(0.05 * spacing, 0.02, 0.25 * span)
        step = (span - 2.0 * margin) / (count - 1)
        return [min_y + margin + i * step for i in range(count)]
    offset = 0.5 * remainder
    return [min_y + offset + i * spacing for i in range(count)]


def _segments_vertically_connected(
    prev_seg: _ScanSegment,
    curr_seg: _ScanSegment,
    prepared_poly,
    spacing: float,
) -> bool:
    """Return True when adjacent-row scanline segments lie in one monotone band."""

    ov_left = max(prev_seg.x0, curr_seg.x0)
    ov_right = min(prev_seg.x1, curr_seg.x1)
    if ov_right >= ov_left - 1e-6:
        xm = 0.5 * (ov_left + ov_right)
        ym = 0.5 * (prev_seg.y + curr_seg.y)
        if prepared_poly.covers(Point(xm, ym)):
            # Verify the vertical tie doesn't jump across a thin internal hole.
            if prepared_poly.covers(LineString(((xm, prev_seg.y), (xm, curr_seg.y)))):
                return True
        # Sample two additional interior points in case a tiny hole touches xm.
        if ov_right - ov_left > 1e-3:
            for frac in (0.25, 0.75):
                xs = ov_left + frac * (ov_right - ov_left)
                if prepared_poly.covers(LineString(((xs, prev_seg.y), (xs, curr_seg.y)))):
                    return True
        return False

    # Strongly slanted strips may shift slightly horizontally between rows
    # without overlapping in X; allow a bounded diagonal tie fully inside poly.
    gap = ov_left - ov_right
    if gap > 2.5 * spacing:
        return False
    p_a = (prev_seg.x1, prev_seg.y) if prev_seg.x1 < curr_seg.x0 else (prev_seg.x0, prev_seg.y)
    p_b = (curr_seg.x0, curr_seg.y) if prev_seg.x1 < curr_seg.x0 else (curr_seg.x1, curr_seg.y)
    return bool(prepared_poly.covers(LineString((p_a, p_b))))


def _solid_scanline_y_levels(
    min_y: float, max_y: float, spacing: float
) -> tuple[list[float], float]:
    """Distribute solid-infill scanlines edge-to-edge across ``[min_y, max_y]``.

    Using ``floor(span / spacing)`` or ``round(span / spacing)`` can leave open
    air gaps beside side perimeters or stretch ``effective_spacing`` wider than
    ``spacing`` (and even wider than ``line_width`` on narrow bars such as
    ``span = 1.45 * spacing``).  Choosing ``ceil(span / spacing - 1e-3)``
    intervals guarantees ``effective_spacing <= spacing`` everywhere (with
    proportional ``e_per_mm`` scaling in the caller) so interior scanlines
    never separate while maintaining constant volumetric density.
    """

    span = float(max_y - min_y)
    if span <= 1e-6:
        return [], float(spacing)
    if span < 0.5 * spacing:
        return [0.5 * (min_y + max_y)], float(spacing)
    intervals = max(1, int(math.ceil(span / spacing - 1e-3)))
    count = intervals + 1
    margin = min(0.01 * spacing, 0.005, 0.1 * span)
    step = (span - 2.0 * margin) / intervals
    effective_spacing = span / intervals
    return [min_y + margin + i * step for i in range(count)], float(effective_spacing)


def _decompose_monotone_pockets(
    rot_poly: Polygon,
    spacing: float,
    *,
    min_seg_len: float,
    fit_to_bounds: bool = False,
) -> list[_MonotonePocket]:
    """Slice ``rot_poly`` horizontally and decompose into y-monotone pockets."""

    min_x, min_y, max_x, max_y = rot_poly.bounds
    rate_scale = 1.0
    if fit_to_bounds:
        y_levels, effective_spacing = _solid_scanline_y_levels(min_y, max_y, spacing)
        if spacing > 0.0:
            rate_scale = max(0.5, min(1.5, effective_spacing / float(spacing)))
        effective_step = effective_spacing
    else:
        y_levels = _scanline_y_levels(min_y, max_y, spacing)
        effective_step = float(spacing)
    if not y_levels:
        return []

    pad_x = max(1.0, effective_step)
    expanded = rot_poly.buffer(_INSIDE_BUFFER_MM)
    prepared_expanded = prep(expanded)

    finished: list[_MonotonePocket] = []
    active: list[_MonotonePocket] = []
    prev_row_idx: int | None = None

    for row_idx, y in enumerate(y_levels):
        inter = rot_poly.intersection(LineString(((min_x - pad_x, y), (max_x + pad_x, y))))
        curr_segs = _extract_horizontal_segments(inter, row=row_idx, y=y, min_len=min_seg_len)
        if not curr_segs:
            finished.extend(active)
            active = []
            prev_row_idx = None
            continue
        if not active or prev_row_idx is None or row_idx != prev_row_idx + 1:
            finished.extend(active)
            active = [
                _MonotonePocket(
                    [seg],
                    rate_scale=rate_scale,
                    effective_spacing=effective_step,
                    is_solid=bool(fit_to_bounds),
                )
                for seg in curr_segs
            ]
            prev_row_idx = row_idx
            continue

        prev_to_curr: list[list[int]] = [[] for _ in active]
        curr_to_prev: list[list[int]] = [[] for _ in curr_segs]
        for p_idx, pocket in enumerate(active):
            prev_seg = pocket.segments[-1]
            for c_idx, curr_seg in enumerate(curr_segs):
                if _segments_vertically_connected(prev_seg, curr_seg, prepared_expanded, effective_step):
                    prev_to_curr[p_idx].append(c_idx)
                    curr_to_prev[c_idx].append(p_idx)

        next_active: list[_MonotonePocket | None] = [None] * len(curr_segs)
        consumed_prev: set[int] = set()
        for p_idx, children in enumerate(prev_to_curr):
            if len(children) == 1:
                c_idx = children[0]
                if len(curr_to_prev[c_idx]) == 1:
                    active[p_idx].segments.append(curr_segs[c_idx])
                    next_active[c_idx] = active[p_idx]
                    consumed_prev.add(p_idx)

        for p_idx, pocket in enumerate(active):
            if p_idx not in consumed_prev:
                finished.append(pocket)

        active = [
            item
            if item is not None
            else _MonotonePocket(
                [curr_segs[c_idx]],
                rate_scale=rate_scale,
                effective_spacing=effective_step,
                is_solid=bool(fit_to_bounds),
            )
            for c_idx, item in enumerate(next_active)
        ]
        prev_row_idx = row_idx

    finished.extend(active)
    return finished


class _ClosedRingHelper:
    """Fast shortest-arc lookup on a single closed 2D LinearRing."""

    def __init__(self, ring: LinearRing) -> None:
        raw = np.asarray(ring.coords, dtype=np.float64)[:, :2]
        if len(raw) < 2:
            self.coords = raw
            self.cum = np.zeros(len(raw), dtype=np.float64)
            self.length = 0.0
            self.line = LineString(raw) if len(raw) >= 2 else LineString()
            return
        if np.linalg.norm(raw[0] - raw[-1]) > 1e-12:
            raw = np.vstack((raw, raw[0:1]))
        # Remove consecutive duplicate vertices.
        keep = [0]
        for i in range(1, len(raw) - 1):
            if float(np.linalg.norm(raw[i] - raw[keep[-1]])) > 1e-9:
                keep.append(i)
        keep.append(len(raw) - 1)
        coords = raw[keep]
        if len(coords) >= 3 and float(np.linalg.norm(coords[-1] - coords[-2])) <= 1e-9:
            coords = np.vstack((coords[:-2], coords[0:1]))
        self.coords = coords
        seg_lens = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        self.cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        self.length = float(self.cum[-1])
        self.line = LineString(coords)

    def project(self, pt: tuple[float, float]) -> tuple[float, float]:
        """Return ``(arc_s, distance_to_ring)``."""

        if self.length <= 0.0:
            return 0.0, float("inf")
        p = Point(pt)
        return float(self.line.project(p)) % self.length, float(self.line.distance(p))

    def point_at(self, s: float) -> tuple[float, float]:
        if self.length <= 0.0:
            return (float(self.coords[0, 0]), float(self.coords[0, 1]))
        s_mod = float(s) % self.length
        p = self.line.interpolate(s_mod)
        return (float(p.x), float(p.y))

    def shortest_arc(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
        *,
        s0: float | None = None,
        s1: float | None = None,
    ) -> tuple[list[tuple[float, float]], float]:
        """Return ``(polyline, arc_length)`` along the shorter ring arc."""

        if self.length <= 1e-9:
            return [start_pt, end_pt], math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
        a = self.project(start_pt)[0] if s0 is None else (float(s0) % self.length)
        b = self.project(end_pt)[0] if s1 is None else (float(s1) % self.length)
        fwd = (b - a) % self.length
        bwd = (a - b) % self.length
        if fwd <= bwd:
            pts = self._forward_vertices(a, b)
            arc_len = fwd
        else:
            pts = list(reversed(self._forward_vertices(b, a)))
            arc_len = bwd
        out = [start_pt]
        for q in pts:
            if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > _DEDUP_EPS_MM:
                out.append(q)
        if math.hypot(end_pt[0] - out[-1][0], end_pt[1] - out[-1][1]) > _DEDUP_EPS_MM:
            out.append(end_pt)
        return out, float(arc_len)

    def _forward_vertices(self, a: float, b: float) -> list[tuple[float, float]]:
        """Return interior ring vertices strictly between ``a`` and ``b`` going forward."""

        eps = 1e-7
        n_unique = len(self.coords) - 1
        if n_unique <= 0:
            return []
        cum = self.cum
        coords = self.coords
        pts: list[tuple[float, float]] = []
        if abs(b - a) <= eps:
            return pts
        if a < b:
            i_start = int(np.searchsorted(cum[:n_unique], a + eps, side="left"))
            i_end = int(np.searchsorted(cum[:n_unique], b - eps, side="right"))
            for idx in range(i_start, i_end):
                pts.append((float(coords[idx, 0]), float(coords[idx, 1])))
        else:
            i_start = int(np.searchsorted(cum[:n_unique], a + eps, side="left"))
            for idx in range(i_start, n_unique):
                pts.append((float(coords[idx, 0]), float(coords[idx, 1])))
            i_end = int(np.searchsorted(cum[:n_unique], b - eps, side="right"))
            for idx in range(0, i_end):
                pts.append((float(coords[idx, 0]), float(coords[idx, 1])))
        return pts


class _BoundaryConnectorRouter:
    """Shortest boundary-following connector router inside one connected Polygon.

    - For simply connected polygons (0 holes), uses exact O(V) CW/CCW arc
      selection on the exterior ring (never enters the printed interior).
    - For polygons with internal holes, builds a sparse graph of all boundary
      rings plus visibility-verified shortest inter-ring bridges (penalized so
      routes stay on boundaries whenever possible), with ``HoleSafeTravelRouter``
      as a final fallback so connectivity is always guaranteed.
    """

    def __init__(
        self,
        poly: Polygon,
        endpoints: list[tuple[float, float]],
        *,
        spacing_mm: float,
    ) -> None:
        self._poly = poly
        self._expanded = poly.buffer(_INSIDE_BUFFER_MM)
        self._prep_expanded = prep(self._expanded)
        self._spacing = float(spacing_mm)
        self._rings = [_ClosedRingHelper(poly.exterior)]
        for hole in poly.interiors:
            helper = _ClosedRingHelper(hole)
            if helper.length > 1e-6:
                self._rings.append(helper)

        self._endpoint_proj: dict[tuple[float, float], tuple[int, float]] = {}
        for pt in endpoints:
            self._endpoint_proj[pt] = self._locate(pt)

        self._cache: dict[
            tuple[tuple[float, float], tuple[float, float]],
            tuple[list[tuple[float, float]], float],
        ] = {}
        self._adj: list[list[tuple[int, float]]] | None = None
        self._node_coords: list[tuple[float, float]] = []
        self._pt_to_node: dict[tuple[float, float], int] = {}
        self._fallback_router: HoleSafeTravelRouter | None = None

        if len(self._rings) > 1:
            self._build_multi_ring_graph(endpoints)

    def locate_with_distance(self, pt: tuple[float, float]) -> tuple[int, float, float]:
        best_ring = 0
        best_s = 0.0
        best_dist = float("inf")
        for r_idx, ring in enumerate(self._rings):
            s_val, dist = ring.project(pt)
            if dist < best_dist:
                best_dist = dist
                best_ring = r_idx
                best_s = s_val
        return best_ring, best_s, best_dist

    def _locate(self, pt: tuple[float, float]) -> tuple[int, float]:
        best_ring, best_s, _ = self.locate_with_distance(pt)
        return best_ring, best_s

    def lead_distance(
        self,
        anchor_pt: tuple[float, float],
        end_pt: tuple[float, float],
        anchor_loc: tuple[int, float, float] | None = None,
    ) -> float:
        """Return true safe entry travel distance from ``anchor_pt`` to ``end_pt``.

        Never inflates safe interior chords with boundary-arc heuristics so
        minimum-travel planning always chooses the genuinely nearest entry.
        """

        direct_d = math.hypot(end_pt[0] - anchor_pt[0], end_pt[1] - anchor_pt[1])
        if direct_d <= _DEDUP_EPS_MM:
            return 0.0
        if self._prep_expanded.covers(LineString((anchor_pt, end_pt))):
            return float(direct_d)

        r_anc, s_anc, d_anc = (
            anchor_loc if anchor_loc is not None else self.locate_with_distance(anchor_pt)
        )
        # If anchor_pt sits slightly outside infill_domain (typical for the
        # outer/inner contour), test whether the chord from its projection onto
        # the infill ring to end_pt stays completely inside the infill polygon.
        if d_anc <= max(6.0 * self._spacing, 8.0):
            q_anc = self._rings[r_anc].point_at(s_anc)
            if self._prep_expanded.covers(LineString((q_anc, end_pt))):
                return float(direct_d)

        r_ep, s_ep = self._endpoint_proj.get(end_pt) or self._locate(end_pt)
        ring = self._rings[r_anc]
        if r_ep == r_anc and ring.length > 1e-9:
            fwd = (s_ep - s_anc) % ring.length
            arc = min(fwd, ring.length - fwd)
            return float(d_anc + arc)
        q_anc = self._rings[r_anc].point_at(s_anc)
        return float(d_anc + self.route(q_anc, end_pt)[1])

    def _build_multi_ring_graph(self, endpoints: list[tuple[float, float]]) -> None:
        ring_stations: list[list[tuple[float, tuple[float, float], bool]]] = [
            [] for _ in self._rings
        ]
        # Include all original ring vertices for exact contour adherence.
        for r_idx, ring in enumerate(self._rings):
            n_unique = len(ring.coords) - 1
            for v_idx in range(n_unique):
                ring_stations[r_idx].append(
                    (
                        float(ring.cum[v_idx]),
                        (float(ring.coords[v_idx, 0]), float(ring.coords[v_idx, 1])),
                        False,
                    )
                )
        # Insert all pocket endpoints.
        for pt in endpoints:
            r_idx, s_val = self._endpoint_proj[pt]
            ring_stations[r_idx].append((s_val, pt, True))

        # Collect visibility-verified inter-ring bridges.
        bridge_pairs: list[tuple[int, float, tuple[float, float], int, float, tuple[float, float]]] = []
        n_rings = len(self._rings)
        for i in range(n_rings):
            for j in range(i + 1, n_rings):
                pa, pb = nearest_points(self._rings[i].line, self._rings[j].line)
                ta = (float(pa.x), float(pa.y))
                tb = (float(pb.x), float(pb.y))
                if self._prep_expanded.covers(LineString((ta, tb))):
                    sa, _ = self._rings[i].project(ta)
                    sb, _ = self._rings[j].project(tb)
                    bridge_pairs.append((i, sa, ta, j, sb, tb))
                    ring_stations[i].append((sa, ta, False))
                    ring_stations[j].append((sb, tb, False))

        # Also add horizontal scanline-level bridges touching endpoints on holes
        # so jumping from a hole pocket to an opposite boundary stays local.
        by_y: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
        for pt in endpoints:
            r_idx, _ = self._endpoint_proj[pt]
            by_y[int(round(pt[1] * 1000.0))].append((pt[0], pt[1], r_idx))
        for row_pts in by_y.values():
            if len(row_pts) < 2:
                continue
            row_pts.sort(key=lambda item: item[0])
            for a_item, b_item in zip(row_pts, row_pts[1:]):
                if a_item[2] == b_item[2]:
                    continue
                ta = (a_item[0], a_item[1])
                tb = (b_item[0], b_item[1])
                if self._prep_expanded.covers(LineString((ta, tb))):
                    sa = self._endpoint_proj[ta][1]
                    sb = self._endpoint_proj[tb][1]
                    bridge_pairs.append((a_item[2], sa, ta, b_item[2], sb, tb))

        node_coords: list[tuple[float, float]] = []
        adj: list[list[tuple[int, float]]] = []
        pt_to_node: dict[tuple[float, float], int] = {}
        station_lookup: dict[tuple[int, int], int] = {}

        def add_node(coord: tuple[float, float]) -> int:
            nid = len(node_coords)
            node_coords.append(coord)
            adj.append([])
            return nid

        for r_idx, ring in enumerate(self._rings):
            stations = sorted(ring_stations[r_idx], key=lambda item: item[0])
            ring_nodes: list[tuple[float, int]] = []
            for s_val, coord, is_endpoint in stations:
                if ring_nodes and abs(s_val - ring_nodes[-1][0]) <= 1e-7:
                    nid = ring_nodes[-1][1]
                    if is_endpoint:
                        pt_to_node[coord] = nid
                    continue
                nid = add_node(coord)
                ring_nodes.append((s_val, nid))
                if is_endpoint:
                    pt_to_node[coord] = nid
                station_lookup[(r_idx, int(round(s_val * 1e6)))] = nid
            m = len(ring_nodes)
            if m >= 2:
                for k in range(m):
                    s_a, u = ring_nodes[k]
                    s_b, v = ring_nodes[(k + 1) % m]
                    w = (s_b - s_a) % ring.length
                    if w <= 0.0:
                        w = math.hypot(
                            node_coords[v][0] - node_coords[u][0],
                            node_coords[v][1] - node_coords[u][1],
                        )
                    adj[u].append((v, w))
                    adj[v].append((u, w))

        def nearest_ring_node(r_idx: int, s_val: float, coord: tuple[float, float]) -> int:
            if coord in pt_to_node:
                return pt_to_node[coord]
            key = (r_idx, int(round(s_val * 1e6)))
            if key in station_lookup:
                return station_lookup[key]
            nid = add_node(coord)
            return nid

        for ri, sa, ta, rj, sb, tb in bridge_pairs:
            u = nearest_ring_node(ri, sa, ta)
            v = nearest_ring_node(rj, sb, tb)
            if u == v:
                continue
            dist = math.hypot(tb[0] - ta[0], tb[1] - ta[1]) * _INTER_RING_BRIDGE_PENALTY
            adj[u].append((v, dist))
            adj[v].append((u, dist))

        self._node_coords = node_coords
        self._adj = adj
        self._pt_to_node = pt_to_node

    def route(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
    ) -> tuple[list[tuple[float, float]], float]:
        """Return ``(polyline, cost)`` staying inside the connected polygon."""

        if math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]) <= _DEDUP_EPS_MM:
            return [start_pt], 0.0
        key = (start_pt, end_pt)
        cached = self._cache.get(key)
        if cached is not None:
            return list(cached[0]), cached[1]

        if len(self._rings) == 1:
            r0, s0 = self._endpoint_proj.get(start_pt) or self._locate(start_pt)
            r1, s1 = self._endpoint_proj.get(end_pt) or self._locate(end_pt)
            ring = self._rings[0]
            interior_tol = max(0.05 * self._spacing, 1e-2)
            d0 = float(ring.line.distance(Point(start_pt)))
            d1 = float(ring.line.distance(Point(end_pt)))
            if (d0 > interior_tol or d1 > interior_tol) and self._prep_expanded.covers(
                LineString((start_pt, end_pt))
            ):
                pts = [start_pt, end_pt]
                cost = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
            else:
                pts, cost = ring.shortest_arc(start_pt, end_pt, s0=s0, s1=s1)
                if (d0 > interior_tol or d1 > interior_tol) and not self._prep_expanded.covers(
                    LineString(pts)
                ):
                    p0_proj = ring.point_at(s0)
                    p1_proj = ring.point_at(s1)
                    if (
                        self._prep_expanded.covers(LineString((start_pt, p0_proj)))
                        and self._prep_expanded.covers(LineString((p1_proj, end_pt)))
                    ):
                        arc_mid, arc_len = ring.shortest_arc(p0_proj, p1_proj, s0=s0, s1=s1)
                        pts = [start_pt, *arc_mid, end_pt]
                        cost = (
                            math.hypot(p0_proj[0] - start_pt[0], p0_proj[1] - start_pt[1])
                            + arc_len
                            + math.hypot(end_pt[0] - p1_proj[0], end_pt[1] - p1_proj[1])
                        )
                    else:
                        pts, cost = self._route_fallback_grid(start_pt, end_pt)
            self._cache[key] = (pts, cost)
            self._cache[(end_pt, start_pt)] = (list(reversed(pts)), cost)
            return list(pts), cost

        pts, cost = self._route_multi_ring(start_pt, end_pt)
        self._cache[key] = (pts, cost)
        self._cache[(end_pt, start_pt)] = (list(reversed(pts)), cost)
        return list(pts), cost

    def distance(self, start_pt: tuple[float, float], end_pt: tuple[float, float]) -> float:
        if math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]) <= _DEDUP_EPS_MM:
            return 0.0
        if len(self._rings) == 1:
            ring = self._rings[0]
            if ring.length <= 1e-9:
                return math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
            _, s0 = self._endpoint_proj.get(start_pt) or self._locate(start_pt)
            _, s1 = self._endpoint_proj.get(end_pt) or self._locate(end_pt)
            fwd = (s1 - s0) % ring.length
            return float(min(fwd, ring.length - fwd))
        return self.route(start_pt, end_pt)[1]

    def _route_multi_ring(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
    ) -> tuple[list[tuple[float, float]], float]:
        assert self._adj is not None
        u = self._pt_to_node.get(start_pt)
        v = self._pt_to_node.get(end_pt)
        if u is not None and v is not None:
            dist_map: dict[int, float] = {u: 0.0}
            parent: dict[int, int] = {}
            heap: list[tuple[float, int]] = [(0.0, u)]
            while heap:
                cur_d, node = heapq.heappop(heap)
                if node == v:
                    chain: list[int] = [v]
                    while chain[-1] != u:
                        chain.append(parent[chain[-1]])
                    chain.reverse()
                    pts = [start_pt]
                    for nid in chain:
                        q = self._node_coords[nid]
                        if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > _DEDUP_EPS_MM:
                            pts.append(q)
                    if math.hypot(end_pt[0] - pts[-1][0], end_pt[1] - pts[-1][1]) > _DEDUP_EPS_MM:
                        pts.append(end_pt)
                    return pts, float(cur_d)
                if cur_d > dist_map.get(node, float("inf")):
                    continue
                for nxt, w in self._adj[node]:
                    nd = cur_d + w
                    if nd < dist_map.get(nxt, float("inf")):
                        dist_map[nxt] = nd
                        parent[nxt] = node
                        heapq.heappush(heap, (nd, nxt))

        return self._route_fallback_grid(start_pt, end_pt)

    def _route_fallback_grid(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
    ) -> tuple[list[tuple[float, float]], float]:
        # Final fallback via HoleSafeTravelRouter on the polygon interior grid.
        if self._fallback_router is None:
            grid_step = max(self._spacing * 0.5, 0.25)
            self._fallback_router = HoleSafeTravelRouter(
                self._poly, {}, spacing_mm=grid_step
            )
        fallback = self._fallback_router.route(start_pt, end_pt)
        if fallback is None or len(fallback) < 2:
            fallback = [start_pt, end_pt]
        length = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(fallback, fallback[1:])
        )
        return fallback, float(length * _INTER_RING_BRIDGE_PENALTY)

    def intra_pocket_step(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
        *,
        hug_boundary: bool = False,
    ) -> tuple[list[tuple[float, float]], tuple[int, float, float] | None]:
        """Connect consecutive rows of the same pocket along the boundary when appropriate.

        Returns ``(polyline, ring_arc_info)`` where ``ring_arc_info`` is
        ``(ring_idx, s0, s1)`` when the returned polyline follows a single
        boundary ring arc, or ``None`` for an interior chord / multi-ring route.
        """

        direct = LineString((start_pt, end_pt))
        direct_len = float(direct.length)
        if direct_len <= _DEDUP_EPS_MM:
            return [end_pt], None
        r0, s0 = self._locate(start_pt)
        r1, s1 = self._locate(end_pt)
        if hug_boundary and r0 == r1:
            ring = self._rings[r0]
            ring_tol = max(0.05 * self._spacing, 0.02)
            d0 = float(ring.line.distance(Point(start_pt)))
            d1 = float(ring.line.distance(Point(end_pt)))
            if d0 <= ring_tol and d1 <= ring_tol:
                arc_pts, arc_len = ring.shortest_arc(start_pt, end_pt, s0=s0, s1=s1)
                direct_inside = bool(self._prep_expanded.covers(direct))
                max_arc = max(4.0 * direct_len, 6.0 * self._spacing)
                if arc_len <= max_arc and (not direct_inside or arc_len <= 0.45 * ring.length):
                    return arc_pts, (r0, s0, s1)
        if self._prep_expanded.covers(direct):
            return [start_pt, end_pt], None
        # Direct chord leaves the polygon (concave edge); follow the boundary arc
        # if both endpoints sit on the same ring and the arc is local.
        if r0 == r1:
            arc_pts, arc_len = self._rings[r0].shortest_arc(start_pt, end_pt, s0=s0, s1=s1)
            if arc_len <= max(4.0 * direct_len, 6.0 * self._spacing):
                return arc_pts, (r0, s0, s1)
        pts, _ = self.route(start_pt, end_pt)
        return pts, None


class _TiledVoidTracker:
    """Exact 2-D Shapely void area tracker accelerated by a sparse tile grid."""

    def __init__(self, geometry, *, tile_size_mm: float) -> None:
        self._tile = max(float(tile_size_mm), 1.0)
        self._tiles: dict[tuple[int, int], object] = {}
        if geometry is None or geometry.is_empty:
            return
        for poly in _extract_polygons(geometry):
            minx, miny, maxx, maxy = poly.bounds
            ix0 = int(math.floor(minx / self._tile))
            ix1 = int(math.floor(maxx / self._tile))
            iy0 = int(math.floor(miny / self._tile))
            iy1 = int(math.floor(maxy / self._tile))
            if ix0 == ix1 and iy0 == iy1:
                self._add_tile_geom((ix0, iy0), poly)
                continue
            for ix in range(ix0, ix1 + 1):
                rx0 = ix * self._tile
                rx1 = rx0 + self._tile
                for iy in range(iy0, iy1 + 1):
                    ry0 = iy * self._tile
                    ry1 = ry0 + self._tile
                    clipped = clip_by_rect(poly, rx0, ry0, rx1, ry1)
                    if clipped is not None and not clipped.is_empty and clipped.area > 1e-10:
                        self._add_tile_geom((ix, iy), clipped)

    def _add_tile_geom(self, key: tuple[int, int], geom) -> None:
        existing = self._tiles.get(key)
        self._tiles[key] = geom if existing is None else unary_union((existing, geom))

    def claim_area(self, footprint, *, consume: bool = True) -> float:
        if not self._tiles or footprint is None or footprint.is_empty:
            return 0.0
        minx, miny, maxx, maxy = footprint.bounds
        ix0 = int(math.floor(minx / self._tile))
        ix1 = int(math.floor(maxx / self._tile))
        iy0 = int(math.floor(miny / self._tile))
        iy1 = int(math.floor(maxy / self._tile))
        claimed = 0.0
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                key = (ix, iy)
                tile_geom = self._tiles.get(key)
                if tile_geom is None:
                    continue
                inter = tile_geom.intersection(footprint)
                area = float(inter.area)
                if area <= 1e-10:
                    continue
                claimed += area
                if consume:
                    updated = tile_geom.difference(footprint)
                    if updated is None or updated.is_empty or updated.area <= 1e-10:
                        del self._tiles[key]
                    else:
                        self._tiles[key] = updated
        return claimed


def _waterfill_rates(
    lens: list[float],
    weights: list[float],
    total_e: float,
    max_rate: float,
) -> list[float]:
    """Scale non-negative weights to hit ``total_e`` while keeping ``rate <= max_rate``."""

    n = len(lens)
    if n == 0 or total_e <= 0.0 or max_rate <= 0.0:
        return [0.0] * n
    capacity = sum(length * max_rate for length in lens)
    target = min(float(total_e), capacity)
    if target >= capacity - 1e-12:
        return [float(max_rate)] * n

    out = [max(0.0, float(w)) for w in weights]
    if sum(l * w for l, w in zip(lens, out)) <= 1e-15:
        out = [1.0] * n
    fixed = [False] * n
    rem_e = target
    for _ in range(n + 1):
        free_e = sum(lens[i] * out[i] for i in range(n) if not fixed[i])
        if free_e <= 1e-15:
            free_len = sum(lens[i] for i in range(n) if not fixed[i])
            if free_len > 1e-15 and rem_e > 1e-12:
                fill_r = min(max_rate, rem_e / free_len)
                for i in range(n):
                    if not fixed[i]:
                        out[i] = fill_r
            break
        scale = rem_e / free_e
        newly_fixed = False
        for i in range(n):
            if fixed[i]:
                continue
            cand = out[i] * scale
            if cand >= max_rate - 1e-12:
                out[i] = float(max_rate)
                fixed[i] = True
                rem_e = max(0.0, rem_e - lens[i] * max_rate)
                newly_fixed = True
        if not newly_fixed:
            for i in range(n):
                if not fixed[i]:
                    out[i] = min(float(max_rate), max(0.0, out[i] * scale))
            break
    return out


def _smooth_ring_rates(
    lens: np.ndarray,
    raw_rates: np.ndarray,
    *,
    sigma_mm: float,
    max_rate: float,
) -> np.ndarray:
    """Smooth contiguous positive flow runs along a closed ring conserving total E."""

    m = len(lens)
    if m == 0 or max_rate <= 0.0:
        return np.zeros(m, dtype=np.float64)
    active = raw_rates > 0.0
    if not np.any(active):
        return np.zeros(m, dtype=np.float64)

    sigma = max(float(sigma_mm), 1e-3)
    cutoff = 3.0 * sigma
    out = np.zeros(m, dtype=np.float64)

    if bool(np.all(active)):
        run_len = float(np.sum(lens))
        mids = np.cumsum(lens) - 0.5 * lens
        smoothed: list[float] = []
        for i in range(m):
            ds = np.abs(mids - mids[i])
            ds = np.minimum(ds, run_len - ds)
            mask = ds <= cutoff
            w = np.exp(-0.5 * (ds[mask] / sigma) ** 2) * lens[mask]
            den = float(np.sum(w))
            smoothed.append(float(np.sum(w * raw_rates[mask]) / den) if den > 0.0 else float(raw_rates[i]))
        total_e = float(np.sum(lens * raw_rates))
        filled = _waterfill_rates(lens.tolist(), smoothed, total_e, max_rate)
        return np.asarray(filled, dtype=np.float64)

    # Rotate indexing so index 0 follows a zero bin, ensuring wrapped runs stay contiguous.
    first_zero = int(np.flatnonzero(~active)[0])
    order = [(first_zero + offset) % m for offset in range(m)]
    pos = 0
    while pos < m:
        if not active[order[pos]]:
            pos += 1
            continue
        end = pos
        while end < m and active[order[end]]:
            end += 1
        idxs = order[pos:end]
        sub_l = lens[idxs]
        sub_r = raw_rates[idxs]
        total_e = float(np.sum(sub_l * sub_r))
        if len(idxs) == 1:
            out[idxs[0]] = min(float(max_rate), float(sub_r[0]))
        else:
            mids = np.cumsum(sub_l) - 0.5 * sub_l
            smoothed = []
            for i in range(len(idxs)):
                ds = np.abs(mids - mids[i])
                mask = ds <= cutoff
                w = np.exp(-0.5 * (ds[mask] / sigma) ** 2) * sub_l[mask]
                den = float(np.sum(w))
                smoothed.append(float(np.sum(w * sub_r[mask]) / den) if den > 0.0 else float(sub_r[i]))
            filled = _waterfill_rates(sub_l.tolist(), smoothed, total_e, max_rate)
            for idx, val in zip(idxs, filled):
                out[idx] = val
        pos = end
    return out


def _collapse_micro_steps(
    start_pt: tuple[float, float],
    steps: list[tuple[tuple[float, float], float]],
    *,
    min_step_mm: float,
) -> list[tuple[tuple[float, float], float]]:
    """Drop tiny intermediate boundary steps (< min_step_mm) without contaminating zero-E runs."""

    if len(steps) < 2 or min_step_mm <= _DEDUP_EPS_MM:
        return steps
    out: list[tuple[tuple[float, float], float]] = []
    pending_e = 0.0
    n = len(steps)
    for idx, (pt, raw_de) in enumerate(steps):
        de = float(raw_de)
        prev_pt = start_pt if not out else out[-1][0]
        is_last = idx == n - 1
        d = math.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1])
        if not is_last and d < min_step_mm:
            if de == 0.0:
                continue
            if out and out[-1][1] > 0.0:
                out[-1] = (out[-1][0], out[-1][1] + de)
                continue
            if float(steps[idx + 1][1]) > 0.0:
                pending_e += de
                continue
            # Keep an isolated positive micro-step sandwiched between zero-E runs
            # so a long zero-E wall never turns into a spurious depositing segment.
            if d > _DEDUP_EPS_MM:
                out.append((pt, pending_e + de))
                pending_e = 0.0
                continue
            pending_e += de
            continue
        if is_last and d < min_step_mm and out:
            prev_de = out[-1][1]
            total_add = pending_e + de
            if total_add == 0.0 or prev_de > 0.0 or d <= _DEDUP_EPS_MM:
                out[-1] = (pt, prev_de + total_add)
                pending_e = 0.0
                continue
        out.append((pt, pending_e + de))
        pending_e = 0.0
    if pending_e > 0.0 and out:
        last_pt, last_de = out[-1]
        out[-1] = (last_pt, last_de + pending_e)
    return out


def _merge_collinear_steps(
    start_pt: tuple[float, float],
    steps: list[tuple[tuple[float, float], float]],
    *,
    rate_tol: float = 0.0,
) -> list[tuple[tuple[float, float], float]]:
    """Collapse consecutive collinear segments with matching E-rate without altering corners."""

    if len(steps) < 2:
        return steps
    merged: list[tuple[tuple[float, float], float]] = []
    for pt, de in steps:
        prev_pt = start_pt if not merged else merged[-1][0]
        seg_len = math.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1])
        if seg_len <= _DEDUP_EPS_MM:
            if de > 0.0 and merged:
                last_pt, last_de = merged[-1]
                merged[-1] = (last_pt, last_de + de)
            continue
        if merged:
            prev_de = merged[-1][1]
            both_zero = (de == 0.0) and (prev_de == 0.0)
            both_pos = (de > 0.0) and (prev_de > 0.0) and (rate_tol > 0.0)
            if both_zero or both_pos:
                p0 = start_pt if len(merged) == 1 else merged[-2][0]
                p1 = merged[-1][0]
                v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
                v2x, v2y = pt[0] - p1[0], pt[1] - p1[1]
                l1 = math.hypot(v1x, v1y)
                l2 = seg_len
                if l1 > _DEDUP_EPS_MM and l2 > _DEDUP_EPS_MM:
                    dot = v1x * v2x + v1y * v2y
                    cross = abs(v1x * v2y - v1y * v2x)
                    if dot > 0.0 and cross <= _COLLINEAR_SIN_EPS * l1 * l2:
                        if both_zero or abs((prev_de / l1) - (de / l2)) <= rate_tol:
                            merged[-1] = (pt, prev_de + de)
                            continue
        merged.append((pt, de))
    return merged


@dataclass(slots=True)
class _ResidualSpur:
    """Short out-and-back spur reaching an acute-corner or narrow-neck residual void."""

    s: float
    attach_pt: tuple[float, float]
    tip_pt: tuple[float, float]
    e_amount: float
    visited: bool = False


class _BoundarySealRing:
    """Subdivided boundary ring holding exact per-bin ironing/seal extrusion budget."""

    def __init__(self, ring: LinearRing, *, max_step_mm: float) -> None:
        base = _ClosedRingHelper(ring)
        step_lim = max(float(max_step_mm), 0.25)
        raw_pts: list[tuple[float, float]] = []
        if len(base.coords) >= 2:
            # Collapse sub-80-micron buffer micro-chords that destabilize downstream
            # uniform-knot B-spline fitting while preserving ring geometry tightly.
            raw_pts.append((float(base.coords[0, 0]), float(base.coords[0, 1])))
            for i in range(1, len(base.coords) - 1):
                px, py = float(base.coords[i, 0]), float(base.coords[i, 1])
                if math.hypot(px - raw_pts[-1][0], py - raw_pts[-1][1]) >= _BOUNDARY_SEAL_MIN_EDGE_MM:
                    raw_pts.append((px, py))
            while (
                len(raw_pts) >= 4
                and math.hypot(raw_pts[-1][0] - raw_pts[0][0], raw_pts[-1][1] - raw_pts[0][1])
                < _BOUNDARY_SEAL_MIN_EDGE_MM
            ):
                raw_pts.pop()
            if len(raw_pts) >= 3:
                raw_pts.append(raw_pts[0])
            else:
                raw_pts = [(float(c[0]), float(c[1])) for c in base.coords]
        sub_pts: list[tuple[float, float]] = []
        if len(raw_pts) >= 2:
            sub_pts.append(raw_pts[0])
            for i in range(len(raw_pts) - 1):
                x0, y0 = raw_pts[i]
                x1, y1 = raw_pts[i + 1]
                d = math.hypot(x1 - x0, y1 - y0)
                if d <= _DEDUP_EPS_MM:
                    continue
                if d > step_lim:
                    n = int(math.ceil(d / step_lim))
                    for k in range(1, n):
                        t = k / n
                        sub_pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                sub_pts.append((x1, y1))
        if len(sub_pts) >= 2:
            coords = np.asarray(sub_pts, dtype=np.float64)
            coords[-1] = coords[0]
            self.coords = coords
            self.lens = np.linalg.norm(np.diff(coords, axis=0), axis=1)
            self.cum = np.concatenate(([0.0], np.cumsum(self.lens)))
            self.length = float(self.cum[-1])
            self.m = int(len(self.lens))
            self.line = LineString(coords)
        else:
            self.coords = np.zeros((0, 2), dtype=np.float64)
            self.lens = np.zeros(0, dtype=np.float64)
            self.cum = np.zeros(1, dtype=np.float64)
            self.length = 0.0
            self.m = 0
            self.line = LineString()
        self.target_e = np.zeros(self.m, dtype=np.float64)
        self.remaining_e = np.zeros(self.m, dtype=np.float64)
        self.spurs: list[_ResidualSpur] = []

    def project(self, pt: tuple[float, float]) -> tuple[float, float]:
        if self.length <= 0.0:
            return 0.0, float("inf")
        p = Point(pt)
        return float(self.line.project(p)) % self.length, float(self.line.distance(p))

    def point_at(self, s: float) -> tuple[float, float]:
        if self.m == 0:
            return (0.0, 0.0)
        p = self.line.interpolate(float(s) % self.length)
        return (float(p.x), float(p.y))

    def has_pending(self) -> bool:
        if self.m > 0 and bool(np.any(self.remaining_e > 1e-9)):
            return True
        return any(not spur.visited for spur in self.spurs)

    def nearest_active_entry(self, pt: tuple[float, float]) -> tuple[tuple[float, float], float] | None:
        best_pt: tuple[float, float] | None = None
        best_s = 0.0
        best_d2 = float("inf")
        px, py = pt
        for k in range(self.m):
            if self.remaining_e[k] <= 1e-9:
                continue
            for idx, s_val in ((k, float(self.cum[k])), (k + 1, float(self.cum[k + 1]) % self.length)):
                qx, qy = float(self.coords[idx, 0]), float(self.coords[idx, 1])
                d2 = (qx - px) ** 2 + (qy - py) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_pt = (qx, qy)
                    best_s = s_val
        for spur in self.spurs:
            if spur.visited:
                continue
            qx, qy = spur.attach_pt
            d2 = (qx - px) ** 2 + (qy - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_pt = (qx, qy)
                best_s = spur.s
        if best_pt is None:
            return None
        return best_pt, best_s

    def _bin_fwd(self, s: float) -> int:
        s_mod = float(s) % self.length
        k = int(np.searchsorted(self.cum, s_mod, side="right")) - 1
        return max(0, min(self.m - 1, k))

    def _bin_bwd(self, s: float) -> tuple[int, float]:
        cur = float(s) % self.length
        if cur <= 1e-12:
            cur = self.length
        k = int(np.searchsorted(self.cum, cur, side="left")) - 1
        return max(0, min(self.m - 1, k)), cur

    def consume_arc(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
        *,
        s0: float,
        s1: float,
        share: float,
    ) -> list[tuple[tuple[float, float], float]]:
        """Traverse the shorter ring arc, spending ``share`` of each bin's target E."""

        if self.m == 0 or self.length <= 1e-9:
            return [(end_pt, 0.0)]
        ring_len = self.length
        a = float(s0) % ring_len
        b = float(s1) % ring_len
        fwd = (b - a) % ring_len
        bwd = (a - b) % ring_len
        go_fwd = fwd <= bwd
        rem = fwd if go_fwd else bwd
        if rem <= _DEDUP_EPS_MM:
            if math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]) > _DEDUP_EPS_MM:
                return [(end_pt, 0.0)]
            return []

        steps: list[tuple[tuple[float, float], float]] = []
        cur_s = a
        for _ in range(self.m + 4):
            if rem <= 1e-9:
                break
            if go_fwd:
                k = self._bin_fwd(cur_s)
                bin_end = float(self.cum[k + 1])
                avail = bin_end - cur_s
                if avail <= 1e-12:
                    cur_s = bin_end % ring_len
                    continue
                step = min(rem, avail)
                is_last = (rem - step) <= 1e-9
                nxt_s = (cur_s + step) % ring_len
                nxt_pt = end_pt if is_last else (float(self.coords[k + 1, 0]), float(self.coords[k + 1, 1]))
            else:
                k, cur_b = self._bin_bwd(cur_s)
                bin_start = float(self.cum[k])
                avail = cur_b - bin_start
                if avail <= 1e-12:
                    cur_s = bin_start
                    continue
                step = min(rem, avail)
                is_last = (rem - step) <= 1e-9
                nxt_s = bin_start if not is_last else (cur_b - step) % ring_len
                nxt_pt = end_pt if is_last else (float(self.coords[k, 0]), float(self.coords[k, 1]))

            bin_len = float(self.lens[k])
            frac = min(1.0, step / bin_len) if bin_len > 0.0 else 0.0
            avail_e = float(self.remaining_e[k])
            take = min(avail_e, float(share) * float(self.target_e[k]) * frac)
            if take <= 1e-12:
                take = 0.0
            new_rem = max(0.0, avail_e - take)
            self.remaining_e[k] = 0.0 if new_rem <= 1e-12 else new_rem
            steps.append((nxt_pt, take))
            cur_s = nxt_s
            rem -= step
        rate_tol = (
            float(np.max(self.target_e / np.maximum(self.lens, 1e-9)))
            * _BOUNDARY_SEAL_MERGE_RATE_TOL_RATIO
            if self.m > 0
            else 0.0
        )
        compact = _collapse_micro_steps(start_pt, steps, min_step_mm=_BOUNDARY_SEAL_MIN_EDGE_MM)
        return _merge_collinear_steps(start_pt, compact, rate_tol=rate_tol)

    def emit_minimal_sweep(
        self,
        start_pt: tuple[float, float],
        s_start: float,
        *,
        omit_final_spur_return: bool = False,
        end_anchor_candidates: Sequence[tuple[float, float]] | None = None,
    ) -> tuple[list[tuple[tuple[float, float], float]], float, float, int]:
        """Sweep CW or CCW from ``s_start`` covering all remaining voids/spurs cleanly."""

        if self.m == 0 or self.length <= 1e-9 or not self.has_pending():
            return [], 0.0, 0.0, 0
        ring_len = self.length
        s0 = float(s_start) % ring_len

        # Compute split of the start bin if s0 lies strictly inside it.
        k_split: int | None = None
        k0 = self._bin_fwd(s0)
        lo0 = float(self.cum[k0])
        hi0 = float(self.cum[k0 + 1])
        if (s0 - lo0) > 1e-6 and (hi0 - s0) > 1e-6:
            k_split = k0

        active_intervals: list[tuple[float, float]] = []
        for k in range(self.m):
            if self.remaining_e[k] <= 1e-9:
                continue
            lo = float(self.cum[k])
            hi = float(self.cum[k + 1])
            if k == k_split:
                active_intervals.append((lo, s0))
                active_intervals.append((s0, hi))
            else:
                active_intervals.append((lo, hi))

        pending_spurs = [sp for sp in self.spurs if not sp.visited]
        dist_fwd = 0.0
        dist_bwd = 0.0
        for lo, hi in active_intervals:
            df = (hi - s0) % ring_len
            if df <= 1e-9:
                df = ring_len
            db = (s0 - lo) % ring_len
            if db <= 1e-9:
                db = ring_len
            if df > dist_fwd:
                dist_fwd = df
            if db > dist_bwd:
                dist_bwd = db
        for sp in pending_spurs:
            df = (sp.s - s0) % ring_len
            db = (s0 - sp.s) % ring_len
            if df > dist_fwd:
                dist_fwd = df
            if db > dist_bwd:
                dist_bwd = db

        if end_anchor_candidates:
            def _end_dist(pt_xy: tuple[float, float]) -> float:
                return min(
                    math.hypot(float(cx) - pt_xy[0], float(cy) - pt_xy[1])
                    for cx, cy in end_anchor_candidates
                )
            end_fwd_pt = self.point_at((s0 + dist_fwd) % ring_len)
            end_bwd_pt = self.point_at((s0 - dist_bwd) % ring_len)
            go_fwd = (dist_fwd + _end_dist(end_fwd_pt)) <= (dist_bwd + _end_dist(end_bwd_pt))
        else:
            go_fwd = dist_fwd <= dist_bwd
        total_span = dist_fwd if go_fwd else dist_bwd
        raw_steps: list[tuple[tuple[float, float], float]] = []
        seal_pos_len = 0.0
        seal_e = 0.0
        spurs_emitted = 0
        split_first_half_done = False

        def spur_offset(sp: _ResidualSpur) -> float:
            return ((sp.s - s0) % ring_len) if go_fwd else ((s0 - sp.s) % ring_len)

        def emit_spurs_at(off: float, *, at_sweep_end: bool) -> None:
            nonlocal seal_pos_len, seal_e, spurs_emitted
            due = [sp for sp in self.spurs if not sp.visited and abs(spur_offset(sp) - off) <= 1e-6]
            for idx_sp, sp in enumerate(due):
                sp.visited = True
                spurs_emitted += 1
                raw_steps.append((sp.attach_pt, 0.0))
                spur_len = math.hypot(
                    sp.tip_pt[0] - sp.attach_pt[0],
                    sp.tip_pt[1] - sp.attach_pt[1],
                )
                raw_steps.append((sp.tip_pt, float(sp.e_amount)))
                if sp.e_amount > 0.0:
                    seal_pos_len += spur_len
                    seal_e += float(sp.e_amount)
                is_very_last = at_sweep_end and (idx_sp == len(due) - 1) and not self.has_pending()
                if not (omit_final_spur_return and is_very_last):
                    raw_steps.append((sp.attach_pt, 0.0))

        emit_spurs_at(0.0, at_sweep_end=(total_span <= 1e-9))

        cur_s = s0
        walked = 0.0
        rem = total_span
        for _ in range(self.m + len(pending_spurs) + 8):
            if rem <= 1e-9:
                break
            if go_fwd:
                k = self._bin_fwd(cur_s)
                bin_end = float(self.cum[k + 1])
                avail = bin_end - cur_s
                if avail <= 1e-12:
                    cur_s = bin_end % ring_len
                    continue
                step = min(rem, avail)
                # Stop early at any unvisited spur strictly inside this sub-step.
                hit_spur = False
                for sp in self.spurs:
                    if sp.visited:
                        continue
                    sp_off = spur_offset(sp)
                    delta = sp_off - walked
                    if 1e-6 < delta < step - 1e-6:
                        step = delta
                        hit_spur = True
                is_bin_boundary = (abs(step - avail) <= 1e-9) and not hit_spur
                nxt_s = (cur_s + step) % ring_len
                nxt_pt = (
                    (float(self.coords[k + 1, 0]), float(self.coords[k + 1, 1]))
                    if is_bin_boundary
                    else self.point_at(nxt_s)
                )
            else:
                k, cur_b = self._bin_bwd(cur_s)
                bin_start = float(self.cum[k])
                avail = cur_b - bin_start
                if avail <= 1e-12:
                    cur_s = bin_start
                    continue
                step = min(rem, avail)
                hit_spur = False
                for sp in self.spurs:
                    if sp.visited:
                        continue
                    sp_off = spur_offset(sp)
                    delta = sp_off - walked
                    if 1e-6 < delta < step - 1e-6:
                        step = delta
                        hit_spur = True
                is_bin_boundary = (abs(step - avail) <= 1e-9) and not hit_spur
                nxt_s = bin_start if is_bin_boundary else (cur_b - step) % ring_len
                nxt_pt = (
                    (float(self.coords[k, 0]), float(self.coords[k, 1]))
                    if is_bin_boundary
                    else self.point_at(nxt_s)
                )

            avail_e = float(self.remaining_e[k])
            is_final_step = (rem - step) <= 1e-9
            if avail_e <= 1e-12:
                take = 0.0
            elif k == k_split and not split_first_half_done and not is_final_step:
                bin_len = float(self.lens[k])
                take = avail_e * min(1.0, step / bin_len) if bin_len > 0.0 else avail_e
                if is_bin_boundary:
                    split_first_half_done = True
            elif hit_spur or (not is_final_step and (avail - step > 1e-6)):
                take = avail_e * min(1.0, step / max(avail, 1e-12))
            else:
                take = avail_e
            if take <= 1e-12:
                take = 0.0
            new_rem = max(0.0, avail_e - take)
            self.remaining_e[k] = 0.0 if new_rem <= 1e-12 else new_rem
            raw_steps.append((nxt_pt, take))
            if take > 0.0:
                seal_pos_len += step
                seal_e += take
            cur_s = nxt_s
            walked += step
            rem -= step
            emit_spurs_at(walked, at_sweep_end=(rem <= 1e-9))

        # Every active bin and spur fell within total_span; flush any residual
        # floating-point dust so this ring is never swept more than once.
        leftover_e = float(np.sum(self.remaining_e))
        if leftover_e > 0.0:
            self.remaining_e[:] = 0.0
            if leftover_e > 1e-12:
                for rev_idx in range(len(raw_steps) - 1, -1, -1):
                    r_pt, r_de = raw_steps[rev_idx]
                    if r_de > 0.0:
                        raw_steps[rev_idx] = (r_pt, r_de + leftover_e)
                        seal_e += leftover_e
                        break
        for sp in self.spurs:
            sp.visited = True

        rate_tol = (
            float(np.max(self.target_e / np.maximum(self.lens, 1e-9)))
            * _BOUNDARY_SEAL_MERGE_RATE_TOL_RATIO
            if self.m > 0
            else 0.0
        )
        compact = _collapse_micro_steps(start_pt, raw_steps, min_step_mm=_BOUNDARY_SEAL_MIN_EDGE_MM)
        merged = _merge_collinear_steps(start_pt, compact, rate_tol=rate_tol)
        return merged, float(seal_pos_len), float(seal_e), int(spurs_emitted)


class _BoundarySealPlan:
    """Exact void-area-conserving ironing seal budget across one polygon's rings."""

    def __init__(
        self,
        rot_poly: Polygon,
        pockets: list[_MonotonePocket],
        *,
        fill_width_mm: float,
        solid_spacing_mm: float,
        e_per_mm: float | None,
        rot_solid_mask,
        rot_perim_vol_cov,
        rot_perim_vis_cov,
        rot_safe_zone,
    ) -> None:
        self.fill_width_mm = float(fill_width_mm)
        self.half_w = 0.5 * self.fill_width_mm
        self.e_is_none = e_per_mm is None
        max_rate = 1.0 if e_per_mm is None else float(e_per_mm)
        area_to_e = max_rate / max(float(solid_spacing_mm), 1e-6)
        self.max_rate = max_rate
        self.area_to_e = area_to_e

        max_step = max(_BOUNDARY_SEAL_STEP_FACTOR * self.fill_width_mm, 0.5)
        self.rings: list[_BoundarySealRing] = [_BoundarySealRing(rot_poly.exterior, max_step_mm=max_step)]
        for hole in rot_poly.interiors:
            helper = _BoundarySealRing(hole, max_step_mm=max_step)
            if helper.length > 1e-6:
                self.rings.append(helper)

        # Build exact volume-conserving (flat-cap s_eff/2) and visual (round-cap w/2)
        # scanline coverage unions across all deposited scanline segments.
        scan_vol_bufs = []
        scan_vis_bufs = []
        for pocket in pockets:
            eff_s = (
                float(pocket.effective_spacing)
                if pocket.effective_spacing > 0.0
                else float(solid_spacing_mm) * float(pocket.rate_scale)
            )
            half_s = 0.5 * max(eff_s, 1e-4)
            for seg in pocket.segments:
                ls = LineString(((seg.x0, seg.y), (seg.x1, seg.y)))
                if ls.length <= _DEDUP_EPS_MM:
                    continue
                scan_vol_bufs.append(ls.buffer(half_s, cap_style="flat"))
                scan_vis_bufs.append(ls.buffer(self.half_w, cap_style="round", quad_segs=8))

        base_vol_items = list(scan_vol_bufs)
        if rot_perim_vol_cov is not None and not rot_perim_vol_cov.is_empty:
            base_vol_items.append(rot_perim_vol_cov)
        base_vol = unary_union(base_vol_items) if base_vol_items else Polygon()

        base_vis_items = list(scan_vis_bufs)
        if rot_perim_vis_cov is not None and not rot_perim_vis_cov.is_empty:
            base_vis_items.append(rot_perim_vis_cov)
        base_vis = unary_union(base_vis_items) if base_vis_items else Polygon()

        target_solid = rot_solid_mask if rot_solid_mask is not None else rot_poly.buffer(self.half_w)
        ring_band = unary_union(
            [r.line.buffer(self.half_w + 0.05, quad_segs=8) for r in self.rings if r.length > 1e-6]
        )
        rem_vol = target_solid.difference(base_vol)
        rem_vis = target_solid.difference(base_vis)
        tile_size = max(6.0 * self.fill_width_mm, 8.0)
        vol_tracker = _TiledVoidTracker(rem_vol.intersection(ring_band), tile_size_mm=tile_size)
        vis_tracker = _TiledVoidTracker(rem_vis.intersection(ring_band), tile_size_mm=tile_size)

        active_ring_vis: list[object] = []
        sigma = _BOUNDARY_SEAL_SMOOTH_SIGMA_FACTOR * self.fill_width_mm
        for seal_ring in self.rings:
            m = seal_ring.m
            if m == 0 or seal_ring.length <= 1e-9:
                continue
            coords = seal_ring.coords
            lens = seal_ring.lens
            da = np.zeros(m, dtype=np.float64)
            # Pass 1: flat-capped bin rectangles (order-independent interior volume).
            for k in range(m):
                fp_flat = LineString((tuple(coords[k]), tuple(coords[k + 1]))).buffer(
                    self.half_w, cap_style="flat"
                )
                da[k] += vol_tracker.claim_area(fp_flat, consume=True)
            # Pass 2: symmetric vertex disks capturing convex corner/arc wedges.
            for k in range(m):
                disk = Point(float(coords[k, 0]), float(coords[k, 1])).buffer(self.half_w, quad_segs=8)
                dv = vol_tracker.claim_area(disk, consume=True)
                if dv > 0.0:
                    da[(k - 1) % m] += 0.5 * dv
                    da[k] += 0.5 * dv

            raw_rates = np.where(lens > 1e-9, (da * area_to_e) / lens, 0.0)
            deadband = _BOUNDARY_SEAL_DEADBAND_RATIO * max_rate
            min_vis_rate = _BOUNDARY_SEAL_MIN_VISUAL_RATIO * max_rate
            for k in range(m):
                if raw_rates[k] < deadband:
                    fp_round = LineString((tuple(coords[k]), tuple(coords[k + 1]))).buffer(
                        self.half_w, cap_style="round", quad_segs=8
                    )
                    if vis_tracker.claim_area(fp_round, consume=False) > _BOUNDARY_SEAL_VISUAL_GAP_EPS_MM2:
                        raw_rates[k] = max(float(raw_rates[k]), min_vis_rate)
                    else:
                        raw_rates[k] = 0.0

            smoothed = _smooth_ring_rates(lens, raw_rates, sigma_mm=sigma, max_rate=max_rate)
            seal_ring.target_e = smoothed * lens
            seal_ring.remaining_e = seal_ring.target_e.copy()
            for k in range(m):
                if seal_ring.target_e[k] > 1e-9:
                    active_ring_vis.append(
                        LineString((tuple(coords[k]), tuple(coords[k + 1]))).buffer(
                            self.half_w, cap_style="round", quad_segs=8
                        )
                    )

        # Residual acute-corner / narrow-neck spurs strictly inside rot_safe_zone.
        if rot_safe_zone is not None and not rot_safe_zone.is_empty:
            self._attach_residual_spurs(
                rot_poly=rot_poly,
                target_solid=target_solid,
                base_vis=base_vis,
                active_ring_vis=active_ring_vis,
                rem_vol=rem_vol,
                ring_band=ring_band,
                rot_safe_zone=rot_safe_zone,
                tile_size=tile_size,
            )

    def _attach_residual_spurs(
        self,
        *,
        rot_poly: Polygon,
        target_solid,
        base_vis,
        active_ring_vis: list[object],
        rem_vol,
        ring_band,
        rot_safe_zone,
        tile_size: float,
    ) -> None:
        all_vis = unary_union([base_vis, *active_ring_vis]) if active_ring_vis else base_vis
        residual = target_solid.difference(all_vis).intersection(rot_safe_zone)
        min_area = max(_RESIDUAL_SPUR_MIN_AREA_FACTOR * (self.fill_width_mm ** 2), 0.12)
        if residual is None or residual.is_empty or residual.area < min_area:
            return
        max_attach_dist = max(1.5 * self.fill_width_mm, 3.0)
        safe_prep = prep(rot_safe_zone.buffer(_INSIDE_BUFFER_MM))
        outer_rem = rem_vol.difference(ring_band)
        spur_vol_tracker = _TiledVoidTracker(outer_rem, tile_size_mm=tile_size)

        candidates = sorted(
            (g for g in _extract_polygons(residual) if g.area >= min_area),
            key=lambda g: float(g.area),
            reverse=True,
        )
        for gap_poly in candidates:
            if float(gap_poly.distance(rot_poly)) > max_attach_dist:
                continue
            best_r = -1
            best_attach: tuple[float, float] | None = None
            best_s = 0.0
            best_dist = float("inf")
            for r_idx, seal_ring in enumerate(self.rings):
                if seal_ring.length <= 1e-6:
                    continue
                pa, _ = nearest_points(seal_ring.line, gap_poly)
                d = float(pa.distance(gap_poly))
                if d < best_dist:
                    best_dist = d
                    best_r = r_idx
                    best_attach = (float(pa.x), float(pa.y))
                    best_s = float(seal_ring.line.project(pa)) % seal_ring.length
            if best_r < 0 or best_attach is None or best_dist > max_attach_dist:
                continue

            rep = gap_poly.representative_point()
            rx, ry = float(rep.x), float(rep.y)
            tip_candidates: list[tuple[float, float]] = [(rx, ry)]
            for vx, vy in np.asarray(gap_poly.exterior.coords, dtype=np.float64)[:-1, :2]:
                # Pull 5% toward interior representative point so tip lies strictly inside safe_zone.
                tip_candidates.append((float(vx + 0.05 * (rx - vx)), float(vy + 0.05 * (ry - vy))))

            best_tip: tuple[float, float] | None = None
            best_len = 0.0
            for cand in tip_candidates:
                seg_len = math.hypot(cand[0] - best_attach[0], cand[1] - best_attach[1])
                if seg_len < _RESIDUAL_SPUR_MIN_LEN_MM or seg_len <= best_len:
                    continue
                if safe_prep.covers(LineString((best_attach, cand))):
                    best_tip = cand
                    best_len = seg_len
            if best_tip is None:
                continue

            fp = LineString((best_attach, best_tip)).buffer(self.half_w, cap_style="round")
            da = spur_vol_tracker.claim_area(fp, consume=True)
            e_amt = min(
                best_len * self.max_rate,
                max(da * self.area_to_e, _RESIDUAL_SPUR_MIN_FLOW_RATIO * best_len * self.max_rate),
            )
            self.rings[best_r].spurs.append(
                _ResidualSpur(
                    s=best_s,
                    attach_pt=best_attach,
                    tip_pt=best_tip,
                    e_amount=float(e_amt),
                )
            )

    def has_pending(self) -> bool:
        return any(ring.has_pending() for ring in self.rings)

    def pending_ring_indices(self) -> list[int]:
        return [idx for idx, ring in enumerate(self.rings) if ring.has_pending()]

    def locate_ring(self, pt: tuple[float, float]) -> tuple[int, float, float]:
        best_r = 0
        best_s = 0.0
        best_d = float("inf")
        for r_idx, ring in enumerate(self.rings):
            s_val, d = ring.project(pt)
            if d < best_d:
                best_d = d
                best_r = r_idx
                best_s = s_val
        return best_r, best_s, best_d


def _pocket_variant_endpoints(
    pocket: _MonotonePocket,
    variant: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``(start_xy, end_xy)`` for one of the 4 sweep variants.

    - ``variant & 1 == 0``: start on left endpoint of first visited row.
    - ``variant & 1 == 1``: start on right endpoint of first visited row.
    - ``variant & 2 == 0``: sweep bottom-to-top (ascending ``y``).
    - ``variant & 2 == 2``: sweep top-to-bottom (descending ``y``).
    """

    segs = pocket.segments
    reverse_rows = bool(variant & 2)
    start_right = bool(variant & 1)
    first = segs[-1] if reverse_rows else segs[0]
    last = segs[0] if reverse_rows else segs[-1]
    start_xy = (first.x1 if start_right else first.x0, first.y)
    # After traversing k rows, alternating left/right:
    # row 0 starts at start_right, ends at not start_right.
    # row m ends at (not start_right) if m is even else start_right.
    last_is_even = ((len(segs) - 1) % 2) == 0
    end_right = (not start_right) if last_is_even else start_right
    end_xy = (last.x1 if end_right else last.x0, last.y)
    return start_xy, end_xy


def _materialize_pocket_variant(
    pocket: _MonotonePocket,
    variant: int,
    router: _BoundaryConnectorRouter,
    *,
    pocket_rate: float = 0.0,
    seal_plan: _BoundarySealPlan | None = None,
) -> tuple[tuple[float, float] | None, list[tuple[tuple[float, float], float]]]:
    """Expand one monotone pocket into ``(start_pt, [(next_pt, delta_e), ...])``."""

    reverse_rows = bool(variant & 2)
    start_right = bool(variant & 1)
    ordered = list(reversed(pocket.segments)) if reverse_rows else pocket.segments
    start_pt: tuple[float, float] | None = None
    last_pt: tuple[float, float] | None = None
    steps: list[tuple[tuple[float, float], float]] = []
    go_left = start_right
    hug = seal_plan is not None
    for seg in ordered:
        p0 = (seg.x1, seg.y) if go_left else (seg.x0, seg.y)
        p1 = (seg.x0, seg.y) if go_left else (seg.x1, seg.y)
        if start_pt is None:
            start_pt = p0
            last_pt = p0
        else:
            assert last_pt is not None
            step_pts, arc_info = router.intra_pocket_step(last_pt, p0, hug_boundary=hug)
            if seal_plan is not None and arc_info is not None:
                ring_idx, _, _ = arc_info
                seal_ring = seal_plan.rings[ring_idx]
                s0_ring, _ = seal_ring.project(last_pt)
                s1_ring, _ = seal_ring.project(p0)
                arc_steps = seal_ring.consume_arc(
                    last_pt,
                    p0,
                    s0=s0_ring,
                    s1=s1_ring,
                    share=_BOUNDARY_SEAL_TURNAROUND_SHARE,
                )
                for q, de in arc_steps:
                    if math.hypot(q[0] - last_pt[0], q[1] - last_pt[1]) > _DEDUP_EPS_MM:
                        steps.append((q, 0.0 if seal_plan.e_is_none else float(de)))
                        last_pt = q
                    elif de > 0.0 and not seal_plan.e_is_none and steps:
                        prev_q, prev_de = steps[-1]
                        steps[-1] = (prev_q, prev_de + float(de))
                tail_d = math.hypot(p0[0] - last_pt[0], p0[1] - last_pt[1])
                if tail_d > _DEDUP_EPS_MM:
                    steps.append((p0, 0.0))
                    last_pt = p0
            else:
                for q in step_pts:
                    seg_d = math.hypot(q[0] - last_pt[0], q[1] - last_pt[1])
                    if seg_d > _DEDUP_EPS_MM:
                        steps.append((q, seg_d * float(pocket_rate)))
                        last_pt = q
        assert last_pt is not None
        scan_d = math.hypot(p1[0] - last_pt[0], p1[1] - last_pt[1])
        if scan_d > _DEDUP_EPS_MM:
            steps.append((p1, scan_d * float(pocket_rate)))
            last_pt = p1
        go_left = not go_left
    return start_pt, steps


def _optimize_pocket_sequence(
    pockets: list[_MonotonePocket],
    router: _BoundaryConnectorRouter,
    anchor_start_xy: tuple[float, float] | None,
    *,
    exit_candidates: Sequence[tuple[float, float]] | None = None,
    exit_cost_fn=None,
    forced_start: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Return ``[(pocket_idx, variant), ...]`` minimizing total travel + connectors."""

    n = len(pockets)
    if n == 0:
        return []

    ends = [
        [_pocket_variant_endpoints(pocket, v) for v in range(4)]
        for pocket in pockets
    ]

    anchor_loc = (
        router.locate_with_distance(anchor_start_xy)
        if anchor_start_xy is not None
        else None
    )

    def lead_cost(p_idx: int, v: int) -> float:
        if forced_start is not None and (p_idx, v) != forced_start:
            return float("inf")
        if anchor_start_xy is None:
            return 0.0
        return router.lead_distance(anchor_start_xy, ends[p_idx][v][0], anchor_loc)

    def exit_cost(p_idx: int, v: int) -> float:
        ex = ends[p_idx][v][1]
        if exit_cost_fn is not None:
            return float(exit_cost_fn(ex))
        if not exit_candidates:
            return 0.0
        return min(
            math.hypot(float(cx) - ex[0], float(cy) - ex[1])
            for cx, cy in exit_candidates
        )

    if n == 1:
        best_v = min(range(4), key=lambda v: lead_cost(0, v) + exit_cost(0, v))
        best_tot = lead_cost(0, best_v) + exit_cost(0, best_v)
        # Break near-ties (< 1.0 mm) in favor of the closer entry point so
        # we never jump across the entire part to shave fractions of a mm.
        tied = [
            v for v in range(4)
            if (lead_cost(0, v) + exit_cost(0, v)) <= best_tot + 1.0
        ]
        best_v = min(tied, key=lambda v: (lead_cost(0, v), lead_cost(0, v) + exit_cost(0, v)))
        return [(0, best_v)]

    if n <= _EXACT_DP_MAX_POCKETS:
        # Precompute transition cost matrix: trans[i][vi][j][vj].
        trans = [
            [
                [
                    [
                        0.0
                        if i == j
                        else router.distance(ends[i][vi][1], ends[j][vj][0])
                        for vj in range(4)
                    ]
                    for j in range(n)
                ]
                for vi in range(4)
            ]
            for i in range(n)
        ]
        full_mask = (1 << n) - 1
        inf = float("inf")
        dp: list[dict[tuple[int, int], float]] = [{} for _ in range(1 << n)]
        parent: list[dict[tuple[int, int], tuple[int, int] | None]] = [
            {} for _ in range(1 << n)
        ]
        for i in range(n):
            mask = 1 << i
            for v in range(4):
                lc = lead_cost(i, v)
                if lc == inf:
                    continue
                dp[mask][(i, v)] = lc
                parent[mask][(i, v)] = None
        for mask in range(1, full_mask):
            cur_states = dp[mask]
            if not cur_states:
                continue
            for j in range(n):
                if mask & (1 << j):
                    continue
                nmask = mask | (1 << j)
                nxt_states = dp[nmask]
                nxt_parent = parent[nmask]
                for (i, vi), cost_i in cur_states.items():
                    row_cost = trans[i][vi][j]
                    for vj in range(4):
                        cand = cost_i + row_cost[vj]
                        key = (j, vj)
                        if cand < nxt_states.get(key, inf):
                            nxt_states[key] = cand
                            nxt_parent[key] = (i, vi)
        best_state = min(
            dp[full_mask],
            key=lambda state: dp[full_mask][state] + exit_cost(state[0], state[1]),
        )
        seq: list[tuple[int, int]] = []
        mask = full_mask
        state: tuple[int, int] | None = best_state
        while state is not None:
            seq.append(state)
            prev_state = parent[mask][state]
            mask ^= 1 << state[0]
            state = prev_state
        seq.reverse()
        return seq

    # Heuristic for larger pocket counts: multi-start nearest neighbor + exact
    # per-order orientation DP + bounded 2-opt segment reversals.
    def best_variants_for_order(order: list[int]) -> tuple[list[int], float]:
        prev_cost = [lead_cost(order[0], v) for v in range(4)]
        back: list[list[int]] = []
        for pos in range(1, len(order)):
            pi = order[pos - 1]
            pj = order[pos]
            cur_cost = [float("inf")] * 4
            cur_back = [0] * 4
            for vj in range(4):
                start_j = ends[pj][vj][0]
                for vi in range(4):
                    c = prev_cost[vi] + router.distance(ends[pi][vi][1], start_j)
                    if c < cur_cost[vj]:
                        cur_cost[vj] = c
                        cur_back[vj] = vi
            prev_cost = cur_cost
            back.append(cur_back)
        last_v = min(range(4), key=lambda v: prev_cost[v] + exit_cost(order[-1], v))
        total = prev_cost[last_v] + exit_cost(order[-1], last_v)
        chosen = [last_v]
        for cur_back in reversed(back):
            chosen.append(cur_back[chosen[-1]])
        chosen.reverse()
        return chosen, total

    if forced_start is not None:
        start_candidates = [forced_start[0]]
    else:
        start_candidates = list(range(min(n, 8)))
        if anchor_start_xy is not None:
            by_lead = sorted(range(n), key=lambda i: min(lead_cost(i, v) for v in range(4)))
            merged_starts: list[int] = []
            for idx in (*by_lead[:4], *start_candidates):
                if idx not in merged_starts:
                    merged_starts.append(idx)
                if len(merged_starts) >= 8:
                    break
            start_candidates = merged_starts

    best_order: list[int] = (
        [forced_start[0]] + [i for i in range(n) if i != forced_start[0]]
        if forced_start is not None
        else list(range(n))
    )
    best_vars, best_cost = best_variants_for_order(best_order)
    for start_i in start_candidates:
        remaining = set(range(n))
        remaining.remove(start_i)
        order = [start_i]
        cur_v = (
            forced_start[1]
            if forced_start is not None and start_i == forced_start[0]
            else min(range(4), key=lambda v: lead_cost(start_i, v))
        )
        cur_end = ends[start_i][cur_v][1]
        while remaining:
            nxt_i = -1
            nxt_v = 0
            nxt_d = float("inf")
            for cand_i in remaining:
                for cand_v in range(4):
                    d = router.distance(cur_end, ends[cand_i][cand_v][0])
                    if d < nxt_d:
                        nxt_d = d
                        nxt_i = cand_i
                        nxt_v = cand_v
            remaining.remove(nxt_i)
            order.append(nxt_i)
            cur_end = ends[nxt_i][nxt_v][1]
        variants, cost = best_variants_for_order(order)
        if cost < best_cost:
            best_order, best_vars, best_cost = order, variants, cost

    # 2-opt refinement (bounded iterations to keep large layers fast).
    if n <= 48:
        improved = True
        passes = 0
        start_i_lo = 1 if forced_start is not None else 0
        while improved and passes < 4:
            improved = False
            passes += 1
            for i in range(start_i_lo, n - 1):
                for j in range(i + 2, n + 1):
                    cand_order = best_order[:i] + list(reversed(best_order[i:j])) + best_order[j:]
                    cand_vars, cand_cost = best_variants_for_order(cand_order)
                    if cand_cost + 1e-6 < best_cost:
                        best_order, best_vars, best_cost = cand_order, cand_vars, cand_cost
                        improved = True

    return list(zip(best_order, best_vars))


def _deduplicate_xy_with_e(
    points_xy: list[tuple[float, float]],
    extrusion: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Drop zero-length consecutive points while keeping cumulative E valid.

    Never leaves a zero-length segment with ``delta_e > 0``, satisfying
    ``extrusion_compensator``'s strict segment invariance contract.
    """

    if len(points_xy) <= 1:
        return np.asarray(points_xy, dtype=np.float64), np.asarray(extrusion, dtype=np.float64)
    out_pts: list[tuple[float, float]] = [points_xy[0]]
    out_e: list[float] = [float(extrusion[0])]
    pending_e = 0.0
    for pt, e_val in zip(points_xy[1:], extrusion[1:]):
        de = max(0.0, float(e_val) - (out_e[-1] + pending_e))
        dist = math.hypot(pt[0] - out_pts[-1][0], pt[1] - out_pts[-1][1])
        if dist <= _DEDUP_EPS_MM:
            pending_e += de
            continue
        out_pts.append(pt)
        out_e.append(out_e[-1] + pending_e + de)
        pending_e = 0.0
    if pending_e > 0.0 and len(out_e) >= 2:
        out_e[-1] += pending_e
    return np.asarray(out_pts, dtype=np.float64), np.asarray(out_e, dtype=np.float64)


def _subdivide_long_chords_with_e(
    xy: np.ndarray,
    extrusion: np.ndarray,
    *,
    max_chord_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Insert evenly spaced collinear points on segments longer than ``max_chord_mm``."""

    if xy.shape[0] < 2 or max_chord_mm <= 0.0:
        return xy, extrusion
    deltas = np.diff(xy, axis=0)
    lens = np.hypot(deltas[:, 0], deltas[:, 1])
    if not bool(np.any(lens > max_chord_mm)):
        return xy, extrusion
    out_xy: list[tuple[float, float]] = [(float(xy[0, 0]), float(xy[0, 1]))]
    out_e: list[float] = [float(extrusion[0])]
    for i in range(len(lens)):
        x0, y0 = float(xy[i, 0]), float(xy[i, 1])
        x1, y1 = float(xy[i + 1, 0]), float(xy[i + 1, 1])
        e0, e1 = float(extrusion[i]), float(extrusion[i + 1])
        seg_len = float(lens[i])
        if seg_len > max_chord_mm:
            n_sub = int(math.ceil(seg_len / max_chord_mm))
            for step_i in range(1, n_sub):
                t = step_i / n_sub
                out_xy.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                out_e.append(e0 + t * (e1 - e0))
        out_xy.append((x1, y1))
        out_e.append(e1)
    return np.asarray(out_xy, dtype=np.float64), np.asarray(out_e, dtype=np.float64)


def build_polygon_one_stroke_zigzag(
    polygon: Polygon,
    *,
    angle_deg: float,
    spacing_mm: float,
    e_per_mm: float | None,
    start_e: float = 0.0,
    tolerance_mm: float = 5e-4,
    anchor_start_xy: tuple[float, float] | None = None,
    anchor_end_candidates: Sequence[tuple[float, float]] | None = None,
    exit_wipe_mm: float = 0.0,
    exit_y_bounds: tuple[float, float] | None = None,
    min_travel: bool = True,
    sub_regions: list[tuple[Polygon, float] | tuple[Polygon, float, bool]] | None = None,
    fit_solid_spacing: bool = False,
    fill_width_mm: float | None = None,
    seal_boundary: bool = False,
    solid_mask=None,
    perimeter_vol_coverage=None,
    perimeter_vis_coverage=None,
    safe_zone=None,
    seal_stats: dict[str, float | int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int, int, float] | None:
    """Build ONE continuous zigzag polyline with zero-E boundary connectors.

    Parameters
    ----------
    polygon:
        A single connected infill centerline ``Polygon`` (may be concave and
        may contain internal holes).
    angle_deg:
        Deposited scanline direction in degrees.
    spacing_mm:
        Nominal scanline spacing in mm (used when ``sub_regions`` is None).
    e_per_mm:
        Extrusion increment per mm of *deposited* scanline / intra-pocket step.
        Inter-pocket boundary connectors receive ``dE = 0``.  Pass ``None`` to
        omit the E profile.
    start_e:
        Initial cumulative ``E`` value at the first vertex.
    anchor_start_xy:
        Optional XY point (e.g. previous perimeter endpoint) used as a soft
        preference for selecting the entry corner.
    sub_regions:
        Optional list of ``(sub_polygon, sub_spacing_mm)`` partitioning
        ``polygon`` (used on stepped layers with mixed solid and sparse infill).
    fill_width_mm:
        Nominal deposited bead width in mm used for void-area calculation when
        ``seal_boundary=True`` (defaults to ``spacing_mm``).
    seal_boundary:
        When True (used on solid layers), turnarounds hug ``polygon``'s boundary
        rings at partial void-compensated flow (50%) and a single continuous
        ironing-style boundary sweep seals all remaining boundary cusps, oblique
        slivers, corners, hole borders, and acute-tip residual voids using exact
        local unmet volume conservation (zero continuous over-extrusion).
    solid_mask:
        Optional full layer cross-section polygon in the unrotated XY frame.
    perimeter_vol_coverage:
        Optional volume-conserving (``s/2``) union of non-infill part paths.
    perimeter_vis_coverage:
        Optional nozzle-footprint (``w/2``) union of non-infill part paths.
    safe_zone:
        Optional safe interior envelope for residual acute-tip / thin-neck spurs.
    seal_stats:
        Optional output dictionary populated with ``boundary_seal_length_mm``,
        ``boundary_seal_e``, and ``residual_spur_count``.

    Returns ``(xy_points, cumulative_e_or_none, pocket_count, connector_count,
    zero_e_length_mm)`` or ``None`` if no scanlines intersect ``polygon``.
    """

    if polygon.is_empty or polygon.area <= 1e-8 or spacing_mm <= 0.0:
        return None
    centroid = polygon.centroid
    origin = (float(centroid.x), float(centroid.y))
    rot_poly = affinity.rotate(polygon, -float(angle_deg), origin=origin)
    min_seg_len = max(min(0.05, 0.05 * float(spacing_mm)), float(tolerance_mm) * 2.0, 1e-4)

    pockets: list[_MonotonePocket] = []
    if sub_regions:
        for item in sub_regions:
            if len(item) == 3:
                sub_poly, sub_spacing, sub_fit = item
            else:
                sub_poly, sub_spacing = item
                sub_fit = False
            if sub_poly.is_empty or sub_poly.area <= 1e-8 or sub_spacing <= 0.0:
                continue
            rot_sub = affinity.rotate(sub_poly, -float(angle_deg), origin=origin)
            sub_min = max(min(0.05, 0.05 * float(sub_spacing)), float(tolerance_mm) * 2.0, 1e-4)
            for piece in _extract_polygons(rot_sub):
                pockets.extend(
                    _decompose_monotone_pockets(
                        piece,
                        float(sub_spacing),
                        min_seg_len=sub_min,
                        fit_to_bounds=bool(sub_fit),
                    )
                )
    else:
        pockets = _decompose_monotone_pockets(
            rot_poly,
            float(spacing_mm),
            min_seg_len=min_seg_len,
            fit_to_bounds=bool(fit_solid_spacing),
        )

    if not pockets:
        return None

    unique_endpoints: list[tuple[float, float]] = []
    seen_ep: set[tuple[float, float]] = set()
    for pocket in pockets:
        for seg in (pocket.segments[0], pocket.segments[-1]):
            for ep in ((seg.x0, seg.y), (seg.x1, seg.y)):
                if ep not in seen_ep:
                    seen_ep.add(ep)
                    unique_endpoints.append(ep)

    router = _BoundaryConnectorRouter(
        rot_poly,
        unique_endpoints,
        spacing_mm=float(spacing_mm),
    )

    rot_solid = None
    rot_p_vol = None
    rot_p_vis = None
    rot_safe = None
    eff_fill_w = float(fill_width_mm) if fill_width_mm is not None and fill_width_mm > 0.0 else float(spacing_mm)
    use_seal = bool(seal_boundary and not sub_regions)
    if use_seal:
        rot_solid = (
            affinity.rotate(solid_mask, -float(angle_deg), origin=origin)
            if solid_mask is not None and not solid_mask.is_empty
            else None
        )
        rot_p_vol = (
            affinity.rotate(perimeter_vol_coverage, -float(angle_deg), origin=origin)
            if perimeter_vol_coverage is not None and not perimeter_vol_coverage.is_empty
            else None
        )
        rot_p_vis = (
            affinity.rotate(perimeter_vis_coverage, -float(angle_deg), origin=origin)
            if perimeter_vis_coverage is not None and not perimeter_vis_coverage.is_empty
            else None
        )
        rot_safe = (
            affinity.rotate(safe_zone, -float(angle_deg), origin=origin)
            if safe_zone is not None and not safe_zone.is_empty
            else None
        )

    rot_anchor: tuple[float, float] | None = None
    if anchor_start_xy is not None:
        ra = affinity.rotate(Point(anchor_start_xy), -float(angle_deg), origin=origin)
        rot_anchor = (float(ra.x), float(ra.y))

    rot_end_candidates: list[tuple[float, float]] | None = None
    if anchor_end_candidates:
        rot_end_candidates = []
        for cand_xy in anchor_end_candidates:
            rc = affinity.rotate(Point((float(cand_xy[0]), float(cand_xy[1]))), -float(angle_deg), origin=origin)
            rot_end_candidates.append((float(rc.x), float(rc.y)))

    def _entry_dist(pt_xy: tuple[float, float]) -> float:
        if rot_anchor is None:
            return 0.0
        return math.hypot(pt_xy[0] - rot_anchor[0], pt_xy[1] - rot_anchor[1])

    def _exit_dist(pt_xy: tuple[float, float]) -> float:
        if not anchor_end_candidates:
            return 0.0
        if exit_wipe_mm > 0.0 and exit_y_bounds is not None:
            # Map back to part XY frame so Y-wipe direction matches Core converter.
            rad_b = math.radians(float(angle_deg))
            cos_b = math.cos(rad_b)
            sin_b = math.sin(rad_b)
            dx_b = pt_xy[0] - origin[0]
            dy_b = pt_xy[1] - origin[1]
            wx = origin[0] + dx_b * cos_b - dy_b * sin_b
            wy = origin[1] + dx_b * sin_b + dy_b * cos_b
            low_y, high_y = float(exit_y_bounds[0]), float(exit_y_bounds[1])
            direction = -1.0 if abs(wy - low_y) < abs(high_y - wy) else 1.0
            wy_after = wy + direction * float(exit_wipe_mm)
            return min(
                math.hypot(float(cx) - wx, float(cy) - wy_after)
                for cx, cy in anchor_end_candidates
            )
        assert rot_end_candidates is not None
        return min(math.hypot(cx - pt_xy[0], cy - pt_xy[1]) for cx, cy in rot_end_candidates)

    def _collect_endpoints(cand_pockets: list[_MonotonePocket]) -> list[tuple[float, float]]:
        eps: list[tuple[float, float]] = []
        seen: set[tuple[float, float]] = set()
        for pocket in cand_pockets:
            for seg in (pocket.segments[0], pocket.segments[-1]):
                for ep in ((seg.x0, seg.y), (seg.x1, seg.y)):
                    if ep not in seen:
                        seen.add(ep)
                        eps.append(ep)
        return eps

    def _materialize_candidate(
        cand_pockets: list[_MonotonePocket],
        cand_router: _BoundaryConnectorRouter,
        *,
        forced_start: tuple[int, int] | None = None,
    ) -> tuple[
        list[tuple[float, float]],
        list[float],
        int,
        int,
        float,
        float,
        float,
        int,
        float,
        float,
    ] | None:
        cand_seal: _BoundarySealPlan | None = None
        if use_seal:
            cand_seal = _BoundarySealPlan(
                rot_poly,
                cand_pockets,
                fill_width_mm=eff_fill_w,
                solid_spacing_mm=float(spacing_mm),
                e_per_mm=e_per_mm,
                rot_solid_mask=rot_solid,
                rot_perim_vol_cov=rot_p_vol,
                rot_perim_vis_cov=rot_p_vis,
                rot_safe_zone=rot_safe,
            )

        sequence = _optimize_pocket_sequence(
            cand_pockets,
            cand_router,
            rot_anchor,
            exit_candidates=rot_end_candidates,
            exit_cost_fn=(_exit_dist if anchor_end_candidates else None),
            forced_start=forced_start,
        )

        c_xy: list[tuple[float, float]] = []
        c_e: list[float] = []
        cur_e = float(start_e)
        rate = 0.0 if e_per_mm is None else float(e_per_mm)
        conn_cnt = 0
        ze_len = 0.0
        b_seal_len = 0.0
        b_seal_e = 0.0
        r_spurs = 0
        ring_tol = max(0.05 * float(spacing_mm), 0.02)

        def append_connector(target_pt: tuple[float, float]) -> None:
            nonlocal conn_cnt, ze_len, b_seal_len, b_seal_e, cur_e
            start_pt = c_xy[-1]
            gap_dist = math.hypot(target_pt[0] - start_pt[0], target_pt[1] - start_pt[1])
            if gap_dist <= _DEDUP_EPS_MM:
                return
            conn_pts, _ = cand_router.route(start_pt, target_pt)
            # On solid boundary-seal layers, consume pending seal budget directly
            # along any single-ring boundary connector so splitting a diagonal
            # pocket never retraces the same boundary edge twice.
            if cand_seal is not None and len(conn_pts) >= 2:
                r0, s0, d0 = cand_seal.locate_ring(start_pt)
                r1, s1, d1 = cand_seal.locate_ring(target_pt)
                if r0 == r1 and d0 <= ring_tol and d1 <= ring_tol:
                    seal_ring = cand_seal.rings[r0]
                    if seal_ring.has_pending() and all(
                        float(seal_ring.line.distance(Point(q))) <= max(ring_tol * 2.0, 0.05)
                        for q in conn_pts
                    ):
                        arc_steps = seal_ring.consume_arc(
                            start_pt,
                            target_pt,
                            s0=s0,
                            s1=s1,
                            share=1.0,
                        )
                        in_zero_run = False
                        for q, de in arc_steps:
                            seg_d = math.hypot(q[0] - c_xy[-1][0], q[1] - c_xy[-1][1])
                            eff_de = 0.0 if cand_seal.e_is_none else max(0.0, float(de))
                            if seg_d <= _DEDUP_EPS_MM:
                                if eff_de > 0.0 and len(c_e) >= 2:
                                    cur_e += eff_de
                                    c_e[-1] = cur_e
                                continue
                            if not cand_seal.e_is_none:
                                if eff_de <= 0.0:
                                    if not in_zero_run:
                                        conn_cnt += 1
                                        in_zero_run = True
                                    ze_len += seg_d
                                else:
                                    in_zero_run = False
                                    b_seal_len += seg_d
                                    b_seal_e += eff_de
                            else:
                                b_seal_len += seg_d
                            cur_e += eff_de
                            c_xy.append(q)
                            c_e.append(cur_e)
                        tail_d = math.hypot(target_pt[0] - c_xy[-1][0], target_pt[1] - c_xy[-1][1])
                        if tail_d > _DEDUP_EPS_MM:
                            c_xy.append(target_pt)
                            c_e.append(cur_e)
                            ze_len += tail_d
                            conn_cnt += 1
                        return
            if cand_seal is not None and len(conn_pts) >= 2:
                raw_conn = [(q, 0.0) for q in conn_pts[1:]]
                raw_conn.append((target_pt, 0.0))
                compact_conn = _collapse_micro_steps(
                    start_pt, raw_conn, min_step_mm=_BOUNDARY_SEAL_MIN_EDGE_MM
                )
                conn_pts = [q for q, _ in compact_conn]
            conn_len = 0.0
            for q in conn_pts:
                seg_d = math.hypot(q[0] - c_xy[-1][0], q[1] - c_xy[-1][1])
                if seg_d > _DEDUP_EPS_MM:
                    c_xy.append(q)
                    c_e.append(cur_e)
                    conn_len += seg_d
            tail_d = math.hypot(target_pt[0] - c_xy[-1][0], target_pt[1] - c_xy[-1][1])
            if tail_d > _DEDUP_EPS_MM:
                c_xy.append(target_pt)
                c_e.append(cur_e)
                conn_len += tail_d
            if conn_len > _DEDUP_EPS_MM:
                conn_cnt += 1
                ze_len += conn_len

        for p_idx, variant in sequence:
            pocket_rate = rate * float(cand_pockets[p_idx].rate_scale)
            p_start, pocket_steps = _materialize_pocket_variant(
                cand_pockets[p_idx],
                variant,
                cand_router,
                pocket_rate=pocket_rate,
                seal_plan=cand_seal,
            )
            if p_start is None or not pocket_steps:
                continue
            if not c_xy:
                c_xy.append(p_start)
                c_e.append(cur_e)
            else:
                append_connector(p_start)

            for q, de in pocket_steps:
                seg_d = math.hypot(q[0] - c_xy[-1][0], q[1] - c_xy[-1][1])
                if seg_d <= _DEDUP_EPS_MM:
                    if de > 0.0 and len(c_e) >= 2:
                        cur_e += float(de)
                        c_e[-1] = cur_e
                    continue
                cur_e += max(0.0, float(de))
                c_xy.append(q)
                c_e.append(cur_e)

        # Closing ironing-style boundary seal pass across all rings with remaining void.
        if cand_seal is not None and c_xy and cand_seal.has_pending():
            swept_rings: set[int] = set()
            while True:
                pending = [idx for idx in cand_seal.pending_ring_indices() if idx not in swept_rings]
                if not pending:
                    break
                cur_pt = c_xy[-1]
                cur_r, cur_s, cur_d = cand_seal.locate_ring(cur_pt)
                if cur_r in pending and cur_d <= ring_tol:
                    chosen_r = cur_r
                    entry_s = cur_s
                else:
                    best_r = pending[0]
                    best_entry: tuple[float, float] = cur_pt
                    best_s = 0.0
                    best_cost = float("inf")
                    for r_idx in pending:
                        entry = cand_seal.rings[r_idx].nearest_active_entry(cur_pt)
                        if entry is None:
                            continue
                        e_pt, e_s = entry
                        cost = cand_router.distance(cur_pt, e_pt)
                        if cost < best_cost:
                            best_cost = cost
                            best_r = r_idx
                            best_entry = e_pt
                            best_s = e_s
                    append_connector(best_entry)
                    chosen_r = best_r
                    entry_s = best_s

                swept_rings.add(chosen_r)
                is_last_ring = len(pending) == 1
                sweep_steps, pos_len, pos_e, n_spurs = cand_seal.rings[chosen_r].emit_minimal_sweep(
                    c_xy[-1],
                    entry_s,
                    omit_final_spur_return=is_last_ring,
                    end_anchor_candidates=(rot_end_candidates if is_last_ring else None),
                )
                b_seal_len += pos_len
                if not cand_seal.e_is_none:
                    b_seal_e += pos_e
                r_spurs += n_spurs

                in_zero_run = False
                for q, de in sweep_steps:
                    seg_d = math.hypot(q[0] - c_xy[-1][0], q[1] - c_xy[-1][1])
                    eff_de = 0.0 if cand_seal.e_is_none else max(0.0, float(de))
                    if seg_d <= _DEDUP_EPS_MM:
                        if eff_de > 0.0 and len(c_e) >= 2:
                            cur_e += eff_de
                            c_e[-1] = cur_e
                        continue
                    if not cand_seal.e_is_none:
                        if eff_de <= 0.0:
                            if not in_zero_run:
                                conn_cnt += 1
                                in_zero_run = True
                            ze_len += seg_d
                        else:
                            in_zero_run = False
                    cur_e += eff_de
                    c_xy.append(q)
                    c_e.append(cur_e)

        if len(c_xy) < 2:
            return None
        entry_len = _entry_dist(c_xy[0])
        exit_len = _exit_dist(c_xy[-1])
        return (
            c_xy,
            c_e,
            len(cand_pockets),
            conn_cnt,
            float(ze_len),
            float(b_seal_len),
            float(b_seal_e),
            int(r_spurs),
            float(entry_len),
            float(exit_len),
        )

    best_res = _materialize_candidate(pockets, router)
    if best_res is None:
        return None

    # Minimum-travel interior-row entry splitting: diagonal infill angles (e.g.
    # ±45° on a rectangle) place pocket extreme rows at only two opposite
    # corners, forcing 70–140 mm detours when the preceding perimeter finishes at
    # one of the other corners. Evaluate splitting the nearest pocket at the
    # scanline row closest to rot_anchor and accept only when total measured
    # travel strictly improves without redundant boundary retracing.
    if min_travel and rot_anchor is not None:
        extreme_min = min(
            _entry_dist(_pocket_variant_endpoints(pocket, v)[0])
            for pocket in pockets
            for v in range(4)
        )
        best_row_dist = extreme_min
        best_row_hit: tuple[int, int, bool] | None = None
        for p_idx, pocket in enumerate(pockets):
            segs = pocket.segments
            if len(segs) < 3:
                continue
            for k in range(1, len(segs) - 1):
                seg = segs[k]
                d_left = _entry_dist((seg.x0, seg.y))
                if d_left < best_row_dist:
                    best_row_dist = d_left
                    best_row_hit = (p_idx, k, False)
                d_right = _entry_dist((seg.x1, seg.y))
                if d_right < best_row_dist:
                    best_row_dist = d_right
                    best_row_hit = (p_idx, k, True)

        split_gain_thresh = max(2.0 * float(spacing_mm), 3.0)
        if best_row_hit is not None and best_row_dist + split_gain_thresh < extreme_min:
            tp_idx, tk, t_right = best_row_hit
            target_pocket = pockets[tp_idx]
            segs = target_pocket.segments
            # Two complementary splits that both start at row tk on side t_right:
            #   (a) [0..tk-1] and [tk..M-1] starting at upper[0] (row tk)
            #   (b) [0..tk] and [tk+1..M-1] starting at lower[-1] (row tk)
            split_specs = [
                (
                    _MonotonePocket(segs[:tk], target_pocket.rate_scale, target_pocket.effective_spacing, target_pocket.is_solid),
                    _MonotonePocket(segs[tk:], target_pocket.rate_scale, target_pocket.effective_spacing, target_pocket.is_solid),
                    1,
                    1 if t_right else 0,
                ),
                (
                    _MonotonePocket(segs[: tk + 1], target_pocket.rate_scale, target_pocket.effective_spacing, target_pocket.is_solid),
                    _MonotonePocket(segs[tk + 1 :], target_pocket.rate_scale, target_pocket.effective_spacing, target_pocket.is_solid),
                    0,
                    3 if t_right else 2,
                ),
            ]
            base_score = best_res[4] + best_res[8] + best_res[9]  # zero_e + entry + exit
            base_total_extra = base_score + best_res[5]  # + boundary_seal_len
            base_zero_e = best_res[4]
            best_score = base_score
            best_extra = base_total_extra

            for part_a, part_b, forced_local, forced_var in split_specs:
                if not part_a.segments or not part_b.segments:
                    continue
                cand_pockets = (
                    pockets[:tp_idx]
                    + [part_a, part_b]
                    + pockets[tp_idx + 1 :]
                )
                forced_idx = tp_idx + forced_local
                if len(router._rings) > 1:
                    cand_router = _BoundaryConnectorRouter(
                        rot_poly,
                        _collect_endpoints(cand_pockets),
                        spacing_mm=float(spacing_mm),
                    )
                else:
                    cand_router = router
                cand_res = _materialize_candidate(
                    cand_pockets,
                    cand_router,
                    forced_start=(forced_idx, forced_var),
                )
                if cand_res is None:
                    continue
                cand_score = cand_res[4] + cand_res[8] + cand_res[9]
                cand_extra = cand_score + cand_res[5]
                if use_seal:
                    if (
                        cand_score + 1.0 < best_score
                        and cand_extra <= base_total_extra + 1.0
                        and cand_res[4] <= base_zero_e + max(float(spacing_mm), 2.0)
                    ):
                        best_res = cand_res
                        best_score = cand_score
                        best_extra = cand_extra
                else:
                    if cand_score + 1.0 < best_score:
                        best_res = cand_res
                        best_score = cand_score
                        best_extra = cand_extra

    (
        combined_xy,
        combined_e,
        out_pocket_count,
        connector_count,
        zero_e_length,
        boundary_seal_len,
        boundary_seal_e,
        residual_spurs,
        _,
        _,
    ) = best_res

    if len(combined_xy) < 2:
        return None

    xy_rot, e_arr = _deduplicate_xy_with_e(combined_xy, combined_e)
    if xy_rot.shape[0] < 2:
        return None

    # Balance long scanline chord lengths against dense boundary-seal segments
    # so downstream Core uniform-knot centripetal B-spline fitting never sees
    # empty knot spans and stays in true PRINT_FIT mode without overshooting.
    if use_seal:
        max_chord = max(_BOUNDARY_SEAL_MAX_CHORD_FACTOR * eff_fill_w, 10.0)
        xy_rot, e_arr = _subdivide_long_chords_with_e(xy_rot, e_arr, max_chord_mm=max_chord)

    if seal_stats is not None:
        seal_stats["boundary_seal_length_mm"] = float(boundary_seal_len)
        seal_stats["boundary_seal_e"] = float(boundary_seal_e)
        seal_stats["residual_spur_count"] = int(residual_spurs)

    # Rotate coordinates back into the part XY frame.
    rad = math.radians(float(angle_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    dx = xy_rot[:, 0] - origin[0]
    dy = xy_rot[:, 1] - origin[1]
    xy_out = np.column_stack(
        (origin[0] + dx * cos_a - dy * sin_a, origin[1] + dx * sin_a + dy * cos_a)
    )
    return (
        xy_out,
        None if e_per_mm is None else e_arr,
        out_pocket_count,
        connector_count,
        float(zero_e_length),
    )


def _collect_perimeter_coverage(
    layer: PrusaLayerMotion,
    *,
    ext_width_mm: float,
    perim_width_mm: float,
    layer_height_mm: float,
) -> tuple[object | None, object | None]:
    """Return ``(volume_s_half_union, visual_w_half_union)`` for layer perimeters."""

    ext_w = max(float(ext_width_mm), 1e-3)
    perim_w = max(float(perim_width_mm), 1e-3)
    ext_s = _prusa_flow_spacing(ext_w, layer_height_mm)
    perim_s = _prusa_flow_spacing(perim_w, layer_height_mm)
    ref_perim_rate = _prusa_default_e_per_mm(perim_w, layer_height_mm)

    vol_bufs = []
    vis_bufs = []
    for idx, (raw_pts, role) in enumerate(zip(layer.paths, layer.roles)):
        role_key = str(role).strip().lower()
        if role_key in _NON_PERIMETER_ROLES:
            continue
        pts = np.asarray(raw_pts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            continue
        ls = LineString(pts[:, :2])
        length = float(ls.length)
        if length <= _DEDUP_EPS_MM:
            continue
        if role_key in ("outer_contour", "external_perimeter"):
            s_role, w_role = ext_s, ext_w
        elif role_key == "gap_fill" and idx < len(layer.extrusion) and layer.extrusion[idx] is not None:
            ext = np.asarray(layer.extrusion[idx], dtype=np.float64)
            de_tot = float(ext[-1] - ext[0]) if len(ext) >= 2 else 0.0
            if de_tot > 0.0 and ref_perim_rate > 0.0:
                scale = max(0.1, min(1.5, (de_tot / length) / ref_perim_rate))
                s_role = perim_s * scale
                w_role = max(s_role + float(layer_height_mm) * (1.0 - math.pi * 0.25), s_role)
            else:
                s_role, w_role = perim_s, perim_w
        else:
            s_role, w_role = perim_s, perim_w
        vol_bufs.append(ls.buffer(0.5 * s_role, cap_style="round", join_style="round", quad_segs=8))
        vis_bufs.append(ls.buffer(0.5 * w_role, cap_style="round", join_style="round", quad_segs=8))

    if not vol_bufs:
        return None, None
    return unary_union(vol_bufs), unary_union(vis_bufs)


def _compute_residual_spur_safe_zone(
    solid,
    *,
    perimeter_count: int,
    ext_width_mm: float,
    perim_width_mm: float,
    fill_width_mm: float,
    layer_height_mm: float,
):
    """Interior boundary past which residual gap-fill spurs must never cross."""

    if perimeter_count <= 0:
        inset = max(0.25 * float(fill_width_mm), 0.05)
    else:
        perim_s = _prusa_flow_spacing(perim_width_mm, layer_height_mm)
        innermost_center = 0.5 * float(ext_width_mm) + max(0, int(perimeter_count) - 1) * perim_s
        inset = innermost_center + 0.05
    zone = solid.buffer(-inset, join_style="mitre", mitre_limit=10.0)
    return None if zone is None or zone.is_empty else zone


def _can_enable_piecewise_e_preserve(layers: list[PrusaLayerMotion]) -> bool:
    """Return True when every resin path satisfies Core's piecewise_preserve_v1 contract."""

    has_any_path = False
    for layer in layers:
        if len(layer.extrusion) != len(layer.paths):
            return False
        for raw_pts, raw_ext in zip(layer.paths, layer.extrusion):
            has_any_path = True
            if raw_ext is None:
                return False
            pts = np.asarray(raw_pts, dtype=np.float64)
            ext = np.asarray(raw_ext, dtype=np.float64)
            if pts.ndim != 2 or ext.ndim != 1 or pts.shape[0] != ext.shape[0]:
                return False
            if not np.isfinite(ext).all() or not np.isfinite(pts[:, : min(3, pts.shape[1])]).all():
                return False
            if ext.shape[0] >= 2:
                de = np.diff(ext)
                if bool(np.any(de < -1e-6)):
                    return False
                cols = min(3, pts.shape[1])
                ds = np.linalg.norm(np.diff(pts[:, :cols], axis=0), axis=1)
                if bool(np.any((ds <= 1e-8) & (de > 1e-12))):
                    return False
    return has_any_path


def _xy_to_layer_points(
    xy: np.ndarray,
    z_value: float,
    reference_point: np.ndarray,
) -> np.ndarray:
    z_col = np.full((xy.shape[0], 1), float(z_value), dtype=np.float64)
    ncol = int(reference_point.shape[0])
    if ncol >= 6:
        abc = np.asarray(reference_point[3:6], dtype=np.float64)
        return np.hstack((xy, z_col, np.tile(abc, (xy.shape[0], 1))))
    return np.hstack((xy, z_col))


def _slice_solid_for_layer(
    oriented_mesh: Mesh,
    part_z: float,
    layer_height_mm: float,
    tolerance_mm: float,
    *,
    xy_compensation_mm: float,
    elephant_foot_mm: float,
    is_first_part_layer: bool,
):
    """Slice ``oriented_mesh`` at Prusa's mid-layer Z (fallback to top Z)."""

    mid_z = max(float(part_z) - 0.5 * float(layer_height_mm), float(tolerance_mm))
    solid = None
    for query_z in (mid_z, float(part_z)):
        try:
            candidate = solid_geometry_at_z(oriented_mesh, query_z, float(tolerance_mm))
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
        solid = solid.buffer(delta, join_style="mitre")
        if solid.is_empty:
            return None
    return solid


def _replace_layer_infill_motions(
    layer: PrusaLayerMotion,
    *,
    infill_indices: list[int],
    replacement_paths: list[np.ndarray],
    replacement_extrusion: list[np.ndarray | None],
    oriented_mesh: Mesh | None,
    line_width: float,
    tolerance: float,
    prev_layer_end_xy: np.ndarray | None,
    prev_layer_end_changed: bool,
    solid=None,
    perimeter_count: int = 1,
    orig_layer_end_xy: np.ndarray | None = None,
    shortest_safe: bool = False,
) -> tuple[PrusaLayerMotion, np.ndarray | None, bool]:
    """Splice replaced infill strokes into a layer and rebuild affected travels."""

    deposit_count = len(layer.paths)
    infill_set = set(infill_indices)
    first_infill_old = infill_indices[0]
    motions = (
        list(layer.motions)
        if layer.motions
        else _default_motions(deposit_count, len(layer.travel))
    )
    orig_last_deposit = _last_deposit_index(motions, deposit_count)

    new_paths: list[np.ndarray] = []
    new_extrusion: list[np.ndarray | None] = []
    new_roles: list[str] = []
    old_to_new: dict[int, int] = {}
    replacement_new_indices: list[int] = []

    for old_index in range(deposit_count):
        if old_index in infill_set:
            if old_index == first_infill_old:
                for rep_p, rep_e in zip(replacement_paths, replacement_extrusion):
                    replacement_new_indices.append(len(new_paths))
                    new_paths.append(np.asarray(rep_p, dtype=np.float64))
                    new_extrusion.append(
                        None if rep_e is None else np.asarray(rep_e, dtype=np.float64)
                    )
                    new_roles.append("infill")
            continue
        old_to_new[old_index] = len(new_paths)
        new_paths.append(np.asarray(layer.paths[old_index], dtype=np.float64).copy())
        ext = layer.extrusion[old_index] if old_index < len(layer.extrusion) else None
        new_extrusion.append(None if ext is None else np.asarray(ext, dtype=np.float64).copy())
        new_roles.append(layer.roles[old_index])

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
    router_initialized = False
    router: HoleSafeTravelRouter | None = None

    def get_router(z_value: float) -> HoleSafeTravelRouter | None:
        nonlocal router_initialized, router
        if not router_initialized:
            router = _build_layer_router(oriented_mesh, z_value, line_width, tolerance)
            router_initialized = True
        return router

    new_travel: list[np.ndarray] = []
    new_motions: list[dict[str, object]] = []

    seen_any_deposit = False
    seen_emitted_deposit = False
    had_leading_travel = False
    emitted_replacement = False
    last_emitted_point: np.ndarray | None = None
    last_was_changed = False
    pending_travels: list[int] = []

    def append_existing_travels(indices: list[int]) -> None:
        for t_idx in indices:
            new_idx = len(new_travel)
            new_travel.append(np.asarray(layer.travel[t_idx], dtype=np.float64).copy())
            new_motions.append({"kind": "travel", "index": new_idx})

    def append_routed_travel(start_xy: np.ndarray, target_pt: np.ndarray) -> None:
        tz = float(target_pt[2])
        if travel_ctx is not None:
            routed, _ = travel_ctx.route_points(start_xy, target_pt[:2], tz, target_pt)
        else:
            routed = _route_xy_points(start_xy, target_pt[:2], tz, target_pt, get_router(tz))
        new_idx = len(new_travel)
        new_travel.append(routed)
        new_motions.append({"kind": "travel", "index": new_idx})

    endpoint_tol = max(float(tolerance), 1e-6)

    def emit_deposit(new_dep_idx: int, *, target_changed: bool) -> None:
        nonlocal seen_emitted_deposit, last_emitted_point, last_was_changed, pending_travels
        target_pt = new_paths[new_dep_idx][0]
        if not seen_emitted_deposit:
            need_rebuild = target_changed or prev_layer_end_changed or last_was_changed
            if not need_rebuild:
                if (
                    prev_layer_end_xy is not None
                    and not pending_travels
                    and float(np.linalg.norm(target_pt[:2] - prev_layer_end_xy)) > endpoint_tol
                ):
                    append_routed_travel(prev_layer_end_xy, target_pt)
                else:
                    append_existing_travels(pending_travels)
            elif prev_layer_end_xy is not None:
                if float(np.linalg.norm(target_pt[:2] - prev_layer_end_xy)) > endpoint_tol:
                    append_routed_travel(prev_layer_end_xy, target_pt)
            elif had_leading_travel and pending_travels:
                lead_start = np.asarray(layer.travel[pending_travels[0]][0, :2], dtype=np.float64)
                append_routed_travel(lead_start, target_pt)
        else:
            assert last_emitted_point is not None
            if not target_changed and not last_was_changed:
                append_existing_travels(pending_travels)
            else:
                if float(np.linalg.norm(target_pt[:2] - last_emitted_point[:2])) > endpoint_tol:
                    append_routed_travel(last_emitted_point[:2], target_pt)
        new_motions.append({"kind": "deposit", "index": new_dep_idx})
        seen_emitted_deposit = True
        last_emitted_point = new_paths[new_dep_idx][-1]
        last_was_changed = target_changed
        pending_travels = []

    for motion in motions:
        kind = motion.get("kind")
        index = motion.get("index")
        if not isinstance(index, int):
            continue
        if kind == "travel":
            if 0 <= index < len(layer.travel):
                if not seen_any_deposit:
                    had_leading_travel = True
                pending_travels.append(index)
            continue
        if kind != "deposit" or not (0 <= index < deposit_count):
            continue

        seen_any_deposit = True
        if index in infill_set:
            if not emitted_replacement:
                emitted_replacement = True
                for rep_new_idx in replacement_new_indices:
                    emit_deposit(rep_new_idx, target_changed=True)
            else:
                # Subsequent original infill strokes were merged into the
                # replacement block; discard intermediate travels.
                pending_travels = []
                last_was_changed = True
            continue

        emit_deposit(old_to_new[index], target_changed=False)

    if not last_was_changed and pending_travels:
        append_existing_travels(pending_travels)

    next_end_xy: np.ndarray | None = None
    next_end_changed = False
    if last_emitted_point is not None:
        next_end_xy = np.asarray(last_emitted_point[:2], dtype=np.float64).copy()
        ref_orig_end = orig_layer_end_xy
        if ref_orig_end is None and orig_last_deposit is not None:
            ref_orig_end = np.asarray(layer.paths[orig_last_deposit][-1, :2], dtype=np.float64)
        if ref_orig_end is not None:
            next_end_changed = float(np.linalg.norm(next_end_xy - ref_orig_end)) > endpoint_tol

    updated = PrusaLayerMotion(
        layer_index=layer.layer_index,
        paths=new_paths,
        extrusion=new_extrusion,
        roles=new_roles,
        travel=new_travel,
        motions=new_motions,
    )
    return updated, next_end_xy, next_end_changed


def _rebuild_leading_travel_only(
    layer: PrusaLayerMotion,
    *,
    oriented_mesh: Mesh | None,
    line_width: float,
    tolerance: float,
    prev_layer_end_xy: np.ndarray,
    solid=None,
    perimeter_count: int = 1,
    shortest_safe: bool = False,
) -> PrusaLayerMotion:
    """Update only the layer's leading cross-layer travel when previous end moved."""

    deposit_count = len(layer.paths)
    motions = (
        list(layer.motions)
        if layer.motions
        else _default_motions(deposit_count, len(layer.travel))
    )
    first_dep: int | None = None
    leading_travels: list[int] = []
    for motion in motions:
        kind = motion.get("kind")
        index = motion.get("index")
        if not isinstance(index, int):
            continue
        if kind == "travel":
            if 0 <= index < len(layer.travel):
                leading_travels.append(index)
        elif kind == "deposit" and 0 <= index < deposit_count:
            first_dep = index
            break
    if first_dep is None or not leading_travels:
        return layer

    target_pt = np.asarray(layer.paths[first_dep][0], dtype=np.float64)
    tz = float(target_pt[2])
    if solid is not None and not solid.is_empty:
        travel_ctx = LayerTravelContext(
            solid,
            line_width=line_width,
            tolerance=tolerance,
            perimeter_count=perimeter_count,
            shortest_safe=shortest_safe,
        )
        rebuilt, _ = travel_ctx.route_points(prev_layer_end_xy, target_pt[:2], tz, target_pt)
    else:
        router = _build_layer_router(oriented_mesh, tz, line_width, tolerance)
        rebuilt = _route_xy_points(prev_layer_end_xy, target_pt[:2], tz, target_pt, router)

    leading_set = set(leading_travels)
    new_travel: list[np.ndarray] = [rebuilt]
    old_t_to_new: dict[int, int] = {}
    for old_t_idx, t_pts in enumerate(layer.travel):
        if old_t_idx in leading_set:
            continue
        old_t_to_new[old_t_idx] = len(new_travel)
        new_travel.append(np.asarray(t_pts, dtype=np.float64).copy())

    new_motions: list[dict[str, object]] = []
    inserted = False
    for motion in motions:
        kind = motion.get("kind")
        index = motion.get("index")
        if kind == "travel" and isinstance(index, int) and index in leading_set:
            if not inserted:
                new_motions.append({"kind": "travel", "index": 0})
                inserted = True
            continue
        if kind == "travel" and isinstance(index, int) and index in old_t_to_new:
            new_motions.append({"kind": "travel", "index": old_t_to_new[index]})
            continue
        new_motions.append(dict(motion))

    return PrusaLayerMotion(
        layer_index=layer.layer_index,
        paths=[np.asarray(p, dtype=np.float64).copy() for p in layer.paths],
        extrusion=[
            None if e is None else np.asarray(e, dtype=np.float64).copy()
            for e in layer.extrusion
        ],
        roles=list(layer.roles),
        travel=new_travel,
        motions=new_motions,
    )


def apply_prusa_infill_zigzag_one_stroke_layers(
    layers: list[PrusaLayerMotion],
    *,
    oriented_mesh: Mesh | None,
    config,
    native_gcode: bytes | str | None = None,
    gcode_z_translation_mm: float = 0.0,
    initial_start_xy: tuple[float, float] | np.ndarray | None = None,
    after_resin_layer_end_xy=None,
    next_layer_exit_candidates=None,
) -> tuple[list[PrusaLayerMotion], PrusaZigzagOneStrokeReport]:
    """Replace eligible Prusa zigzag/rectilinear infill layers with one-stroke zigzag."""

    enabled = bool(getattr(config.prusa_geometry, "infill_zigzag_one_stroke", False))
    if (
        not enabled
        or oriented_mesh is None
        or not layers
        or config.honeycomb_pathing.enabled
        or float(config.infill_density) <= 0.0
        or not is_zigzag_one_stroke_eligible_pattern(config.infill_pattern)
    ):
        return (
            layers,
            PrusaZigzagOneStrokeReport(
                enabled=enabled,
                changed_layers=[],
                original_infill_count_total=0,
                resulting_infill_count_total=0,
                zero_e_connector_count_total=0,
                zero_e_connector_length_mm_total=0.0,
                by_layer={},
            ),
        )

    tol = float(config.tolerance)
    first_lh = float(config.first_layer_height)
    nom_lh = first_lh if config.prusa_geometry.match_first_layer_fill else float(config.layer_height)
    perimeter_count = int(config.perimeter_count if config.print_perimeters else 0)
    overlap_pct = float(config.contour_infill_overlap)
    density_pct = float(config.infill_density)
    gcode_hints = _parse_gcode_layer_hints(native_gcode, gcode_z_translation_mm)

    # Identify non-raft part layers so angle schedules and shell counts match Prusa.
    part_layer_positions: dict[int, int] = {}
    raft_z_shift = 0.0
    first_part_z: float | None = None
    has_raft = any("raft" in layer.roles for layer in layers)
    for layer in layers:
        if not layer.paths:
            continue
        is_raft_only = all(role in ("raft", "support", "support_interface") for role in layer.roles)
        if is_raft_only:
            continue
        part_pos = len(part_layer_positions)
        part_layer_positions[layer.layer_index] = part_pos
        if first_part_z is None:
            first_part_z = float(layer.paths[0][0, 2])
    if has_raft and first_part_z is not None:
        raft_z_shift = max(0.0, first_part_z - first_lh)
    total_part_layers = len(part_layer_positions)
    ordered_part_layers = tuple(sorted(part_layer_positions.keys())) or tuple(
        sorted(layer.layer_index for layer in layers if layer.paths)
    )
    min_travel = bool(getattr(config.prusa_geometry, "min_travel", True))

    # Pre-slice solid polygons for part layers (also lets mixed solid/sparse
    # layers detect stepped top/bottom shells cleanly).
    solids_by_part_pos: dict[int, object] = {}
    for layer in layers:
        part_pos = part_layer_positions.get(layer.layer_index)
        if part_pos is None or not layer.paths:
            continue
        layer_z = float(layer.paths[0][0, 2])
        part_z = layer_z - raft_z_shift
        lh = first_lh if part_pos == 0 else nom_lh
        solid = _slice_solid_for_layer(
            oriented_mesh,
            part_z,
            lh,
            tol,
            xy_compensation_mm=float(config.prusa_geometry.xy_size_compensation),
            elephant_foot_mm=float(config.prusa_geometry.elephant_foot_compensation),
            is_first_part_layer=(part_pos == 0),
        )
        if solid is not None and not solid.is_empty:
            solids_by_part_pos[part_pos] = solid

    updated_layers: list[PrusaLayerMotion] = []
    changed_layers: list[int] = []
    by_layer: dict[str, dict[str, object]] = {}
    orig_total = 0
    new_total = 0
    conn_total = 0
    conn_len_total = 0.0
    seal_len_total = 0.0
    seal_e_total = 0.0
    spur_total = 0

    prev_layer_end_xy: np.ndarray | None = None
    prev_layer_end_changed = False
    seed_start_xy: np.ndarray | None = (
        None
        if initial_start_xy is None
        else np.asarray([float(initial_start_xy[0]), float(initial_start_xy[1])], dtype=np.float64)
    )

    for raw_layer in layers:
        raw_deposit_count = len(raw_layer.paths)
        if raw_deposit_count == 0 or len(raw_layer.roles) != raw_deposit_count:
            updated_layers.append(raw_layer)
            continue

        raw_motions = (
            raw_layer.motions
            if raw_layer.motions
            else _default_motions(raw_deposit_count, len(raw_layer.travel))
        )
        raw_last_dep = _last_deposit_index(raw_motions, raw_deposit_count)
        orig_layer_end_xy = (
            np.asarray(raw_layer.paths[raw_last_dep][-1, :2], dtype=np.float64).copy()
            if raw_last_dep is not None
            else None
        )

        part_pos = part_layer_positions.get(raw_layer.layer_index)
        solid = solids_by_part_pos.get(part_pos) if part_pos is not None else None
        seam_position = str(getattr(config.prusa_geometry, "seam_position", "nearest"))
        endpoint_tol = max(tol, 1e-6)

        def _effective_after_layer_end(
            layer_idx: int,
            resin_end: np.ndarray | None,
            layer_paths: list[np.ndarray],
        ) -> np.ndarray | None:
            if (
                not min_travel
                or after_resin_layer_end_xy is None
                or resin_end is None
            ):
                return resin_end
            y_vals = [p[:, 1] for p in layer_paths if len(p) > 0]
            y_bounds = (
                (float(min(arr.min() for arr in y_vals)), float(max(arr.max() for arr in y_vals)))
                if y_vals
                else None
            )
            hook_end = after_resin_layer_end_xy(
                layer_idx,
                resin_end,
                y_bounds,
                ordered_part_layers,
            )
            if hook_end is None:
                return resin_end
            return np.asarray(hook_end, dtype=np.float64).copy()

        def _finalize_unchanged_layer(candidate_layer: PrusaLayerMotion) -> None:
            nonlocal prev_layer_end_xy, prev_layer_end_changed
            updated_layers.append(candidate_layer)
            dep_cnt = len(candidate_layer.paths)
            last_dep = _last_deposit_index(
                candidate_layer.motions
                if candidate_layer.motions
                else _default_motions(dep_cnt, len(candidate_layer.travel)),
                dep_cnt,
            )
            if last_dep is not None:
                cur_end = np.asarray(candidate_layer.paths[last_dep][-1, :2], dtype=np.float64).copy()
                cur_end = _effective_after_layer_end(
                    candidate_layer.layer_index,
                    cur_end,
                    candidate_layer.paths,
                )
                prev_layer_end_changed = (
                    orig_layer_end_xy is not None
                    and cur_end is not None
                    and float(np.linalg.norm(cur_end - orig_layer_end_xy)) > endpoint_tol
                )
                prev_layer_end_xy = cur_end
            else:
                prev_layer_end_changed = False

        # Re-anchor perimeter seams & stacks to the actual previous-layer end
        # (or Layer 0 startup anchor) BEFORE computing infill so one-stroke
        # zigzag starts next to the live seam rather than Prusa's stale seam.
        anchor_for_reanchor = prev_layer_end_xy if prev_layer_end_xy is not None else seed_start_xy
        layer_exit_candidates = (
            next_layer_exit_candidates(raw_layer.layer_index, ordered_part_layers)
            if (min_travel and next_layer_exit_candidates is not None)
            else None
        )
        layer, _ = reanchor_layer_perimeters(
            raw_layer,
            prev_layer_end_xy=(prev_layer_end_xy if prev_layer_end_xy is not None else seed_start_xy),
            solid=solid,
            line_width=float(config.line_width),
            tolerance=tol,
            seam_position=seam_position,
            perimeter_count=perimeter_count,
            prev_layer_end_changed=prev_layer_end_changed,
            min_travel=min_travel,
            shortest_safe=min_travel,
        )
        deposit_count = len(layer.paths)
        infill_indices = [idx for idx, role in enumerate(layer.roles) if role == "infill"]
        if not infill_indices or part_pos is None or solid is None:
            kept = (
                _rebuild_leading_travel_only(
                    layer,
                    oriented_mesh=oriented_mesh,
                    line_width=float(config.line_width),
                    tolerance=tol,
                    prev_layer_end_xy=prev_layer_end_xy,
                    solid=solid,
                    perimeter_count=perimeter_count,
                    shortest_safe=min_travel,
                )
                if prev_layer_end_changed and prev_layer_end_xy is not None and layer is raw_layer
                else layer
            )
            _finalize_unchanged_layer(kept)
            continue

        ref_point = np.asarray(layer.paths[infill_indices[0]][0], dtype=np.float64)
        layer_z = float(ref_point[2])
        is_first_part = part_pos == 0
        lh = first_lh if is_first_part else nom_lh
        z_key = int(round(layer_z * 1000.0))
        hint = gcode_hints.get(z_key)

        ext_w, perim_w, fill_w = _resolve_layer_widths(
            config,
            is_first_part_layer=is_first_part,
            layer_height_mm=lh,
            first_layer_height_mm=first_lh,
            gcode_hint=hint,
        )
        solid_spacing = _prusa_flow_spacing(fill_w, lh)
        sparse_spacing = (
            solid_spacing
            if density_pct >= 99.99
            else solid_spacing / max(density_pct * 0.01, 1e-3)
        )
        inset = _compute_infill_centerline_inset(
            perimeter_count=perimeter_count,
            ext_width_mm=ext_w,
            perim_width_mm=perim_w,
            fill_width_mm=fill_w,
            layer_height_mm=lh,
            overlap_percent=overlap_pct,
        )
        infill_domain = solid.buffer(-inset, join_style="mitre")
        components = _extract_polygons(infill_domain)
        if not components:
            # Tiny/thin cross-section where inset collapsed: keep native infill safely.
            kept = (
                _rebuild_leading_travel_only(
                    layer,
                    oriented_mesh=oriented_mesh,
                    line_width=float(config.line_width),
                    tolerance=tol,
                    prev_layer_end_xy=prev_layer_end_xy,
                    solid=solid,
                    perimeter_count=perimeter_count,
                    shortest_safe=min_travel,
                )
                if prev_layer_end_changed and prev_layer_end_xy is not None and layer is raw_layer
                else layer
            )
            _finalize_unchanged_layer(kept)
            continue

        # Determine whether this layer is solid, sparse, or mixed solid+sparse.
        is_full_solid = density_pct >= 99.99
        solid_shell_mask = None
        if not is_full_solid:
            if hint is not None and hint.has_solid_infill and not hint.has_internal_infill:
                is_full_solid = True
            elif hint is not None and hint.has_internal_infill and not hint.has_solid_infill:
                is_full_solid = False
            elif (
                part_pos < _DEFAULT_SOLID_SHELL_LAYERS
                or part_pos >= max(0, total_part_layers - _DEFAULT_SOLID_SHELL_LAYERS)
            ):
                is_full_solid = True
            elif hint is not None and hint.has_solid_infill and hint.has_internal_infill:
                # Mixed stepped layer: compute exact bottom/top 3-layer shell areas.
                below = [solids_by_part_pos.get(part_pos - d) for d in range(1, _DEFAULT_SOLID_SHELL_LAYERS + 1)]
                above = [solids_by_part_pos.get(part_pos + d) for d in range(1, _DEFAULT_SOLID_SHELL_LAYERS + 1)]
                core = solid
                for neighbor in (*below, *above):
                    if neighbor is None:
                        core = Polygon()
                        break
                    core = core.intersection(neighbor)
                solid_shell_mask = infill_domain.difference(core)
                if solid_shell_mask.is_empty:
                    solid_shell_mask = None

        layer_spacing = solid_spacing if is_full_solid else sparse_spacing
        angle_deg = resolve_prusa_layer_angle_deg(config.infill_pattern, part_pos)
        e_per_mm = _estimate_infill_e_per_mm(
            layer.paths,
            layer.extrusion,
            infill_indices,
            fill_width_mm=fill_w,
            layer_height_mm=lh,
        )

        first_infill_old = infill_indices[0]
        first_ext = layer.extrusion[first_infill_old] if first_infill_old < len(layer.extrusion) else None
        running_e = float(first_ext[0]) if first_ext is not None and len(first_ext) > 0 else 0.0

        layer_pockets = 0
        layer_conns = 0
        layer_zero_e_len = 0.0
        layer_seal_len = 0.0
        layer_seal_e = 0.0
        layer_spurs = 0

        perim_vol_cov = None
        perim_vis_cov = None
        spur_safe_zone = None
        if is_full_solid or solid_shell_mask is not None:
            perim_vol_cov, perim_vis_cov = _collect_perimeter_coverage(
                layer,
                ext_width_mm=ext_w,
                perim_width_mm=perim_w,
                layer_height_mm=lh,
            )
            spur_safe_zone = _compute_residual_spur_safe_zone(
                solid,
                perimeter_count=perimeter_count,
                ext_width_mm=ext_w,
                perim_width_mm=perim_w,
                fill_width_mm=fill_w,
                layer_height_mm=lh,
            )
        running_vol_cov = perim_vol_cov
        running_vis_cov = perim_vis_cov
        ordered_comps: list[Polygon] = []
        last_sub_regions = None

        def _build_single_component(
            comp: Polygon,
            comp_anchor_xy: tuple[float, float] | None,
            sibling_comps: list[Polygon],
            *,
            comp_end_candidates: Sequence[tuple[float, float]] | None = None,
            comp_exit_y_bounds: tuple[float, float] | None = None,
        ) -> tuple[np.ndarray, np.ndarray | None, tuple[float, float]] | None:
            nonlocal running_e, layer_pockets, layer_conns, layer_zero_e_len
            nonlocal layer_seal_len, layer_seal_e, layer_spurs
            nonlocal running_vol_cov, running_vis_cov, last_sub_regions

            sub_regions: list[tuple[Polygon, float] | tuple[Polygon, float, bool]] | None = None
            comp_is_solid = bool(is_full_solid)
            if solid_shell_mask is not None:
                solid_part = comp.intersection(solid_shell_mask)
                sparse_part = comp.difference(solid_shell_mask)
                solid_pieces = _extract_polygons(solid_part)
                sparse_pieces = _extract_polygons(sparse_part)
                if solid_pieces and not sparse_pieces:
                    comp_is_solid = True
                elif solid_pieces and sparse_pieces:
                    subs: list[tuple[Polygon, float] | tuple[Polygon, float, bool]] = []
                    for sp in solid_pieces:
                        subs.append((sp, solid_spacing, True))
                    for sp in sparse_pieces:
                        subs.append((sp, sparse_spacing, False))
                    sub_regions = subs
            last_sub_regions = sub_regions

            comp_spacing = solid_spacing if comp_is_solid else layer_spacing
            seal_stats: dict[str, float | int] = {}
            built = build_polygon_one_stroke_zigzag(
                comp,
                angle_deg=angle_deg,
                spacing_mm=comp_spacing,
                e_per_mm=e_per_mm,
                start_e=running_e,
                tolerance_mm=tol,
                anchor_start_xy=comp_anchor_xy,
                anchor_end_candidates=comp_end_candidates,
                exit_wipe_mm=(5.0 if comp_end_candidates else 0.0),
                exit_y_bounds=comp_exit_y_bounds,
                min_travel=min_travel,
                sub_regions=sub_regions,
                fit_solid_spacing=bool(comp_is_solid and sub_regions is None),
                fill_width_mm=fill_w,
                seal_boundary=bool(comp_is_solid and sub_regions is None),
                solid_mask=solid if (comp_is_solid and sub_regions is None) else None,
                perimeter_vol_coverage=running_vol_cov if (comp_is_solid and sub_regions is None) else None,
                perimeter_vis_coverage=running_vis_cov if (comp_is_solid and sub_regions is None) else None,
                safe_zone=spur_safe_zone if (comp_is_solid and sub_regions is None) else None,
                seal_stats=seal_stats if (comp_is_solid and sub_regions is None) else None,
            )
            if built is None:
                return None
            xy_pts, e_arr, n_pockets, n_conns, z_len = built
            if e_arr is not None and len(e_arr) > 0:
                running_e = float(e_arr[-1])
            next_anchor = (float(xy_pts[-1, 0]), float(xy_pts[-1, 1]))
            layer_pockets += n_pockets
            layer_conns += n_conns
            layer_zero_e_len += z_len
            layer_seal_len += float(seal_stats.get("boundary_seal_length_mm", 0.0))
            layer_seal_e += float(seal_stats.get("boundary_seal_e", 0.0))
            layer_spurs += int(seal_stats.get("residual_spur_count", 0))
            if comp_is_solid and sub_regions is None and len(sibling_comps) > 1:
                if any(
                    other is not comp and float(comp.distance(other)) <= 2.5 * fill_w
                    for other in sibling_comps
                ):
                    comp_fp = comp.buffer(0.5 * fill_w)
                    running_vol_cov = comp_fp if running_vol_cov is None else unary_union((running_vol_cov, comp_fp))
                    running_vis_cov = comp_fp if running_vis_cov is None else unary_union((running_vis_cov, comp_fp))
            ordered_comps.append(comp)
            return _xy_to_layer_points(xy_pts, layer_z, ref_point), e_arr, next_anchor

        solid_polys = _extract_polygons(solid)
        setup_prefix_end = 0
        while setup_prefix_end < deposit_count and layer.roles[setup_prefix_end] in _SETUP_ROLES:
            setup_prefix_end += 1
        has_mid_setup = any(
            layer.roles[i] in _SETUP_ROLES for i in range(setup_prefix_end, deposit_count)
        )

        raw_y_vals = [p[:, 1] for p in layer.paths if len(p) > 0]
        layer_exit_y_bounds = (
            (float(min(arr.min() for arr in raw_y_vals)), float(max(arr.max() for arr in raw_y_vals)))
            if raw_y_vals
            else None
        )
        # Multi-island layers: keep each island's perimeters paired with its
        # own replacement infill and chain islands greedily from prev_layer_end_xy
        # so consecutive layers never jump back across empty gaps.
        handled_multi_island = False
        rep_count = 0
        if len(solid_polys) > 1 and not has_mid_setup:
            part_indices = list(range(setup_prefix_end, deposit_count))
            island_buckets = assign_paths_to_solid_polygons(
                layer.paths, part_indices, solid_polys
            )
            if len(island_buckets) > 1:
                handled_multi_island = True
                comps_by_poly: dict[int, list[Polygon]] = defaultdict(list)
                for comp in components:
                    rp = comp.representative_point()
                    owner = next(
                        (j for j, sp in enumerate(solid_polys) if sp.covers(rp)),
                        min(range(len(solid_polys)), key=lambda j: float(solid_polys[j].distance(comp))),
                    )
                    comps_by_poly[owner].append(comp)

                allow_seam_rotate = min_travel
                island_start_xy: tuple[float, float] | None = (
                    (float(layer.paths[setup_prefix_end - 1][-1, 0]), float(layer.paths[setup_prefix_end - 1][-1, 1]))
                    if setup_prefix_end > 0
                    else (
                        (float(anchor_for_reanchor[0]), float(anchor_for_reanchor[1]))
                        if anchor_for_reanchor is not None
                        else None
                    )
                )
                ordered_islands = (
                    order_islands_nearest(
                        island_buckets,
                        layer.paths,
                        layer.extrusion,
                        layer.roles,
                        island_start_xy,
                        line_width=float(config.line_width),
                        tolerance=tol,
                        allow_seam_rotate=allow_seam_rotate,
                    )
                    if min_travel
                    else list(island_buckets)
                )
                mi_paths: list[np.ndarray] = []
                mi_ext: list[np.ndarray | None] = []
                mi_roles: list[str] = []
                for idx in range(setup_prefix_end):
                    mi_paths.append(np.asarray(layer.paths[idx], dtype=np.float64).copy())
                    ex = layer.extrusion[idx] if idx < len(layer.extrusion) else None
                    mi_ext.append(None if ex is None else np.asarray(ex, dtype=np.float64).copy())
                    mi_roles.append(layer.roles[idx])

                cur_xy = island_start_xy
                for isl_pos, (poly_idx, isl_indices) in enumerate(ordered_islands):
                    is_last_island_here = (isl_pos == len(ordered_islands) - 1) and not comps_by_poly
                    isl_comps = list(comps_by_poly.pop(poly_idx, []))
                    isl_infill_set = {i for i in isl_indices if layer.roles[i] == "infill"}
                    infill_inserted = False
                    pos = 0
                    while pos < len(isl_indices):
                        dep_idx = isl_indices[pos]
                        role = layer.roles[dep_idx]
                        if role in _PERIMETER_ROLES:
                            end_pos = pos + 1
                            while end_pos < len(isl_indices) and layer.roles[isl_indices[end_pos]] in _PERIMETER_ROLES:
                                end_pos += 1
                            ord_run, run_upd, cur_xy, _, _ = _optimize_perimeter_run(
                                isl_indices[pos:end_pos],
                                layer.paths,
                                layer.extrusion,
                                layer.roles,
                                cur_xy,
                                line_width=float(config.line_width),
                                tolerance=tol,
                                allow_seam_rotate=allow_seam_rotate,
                            )
                            for r_idx in ord_run:
                                if r_idx in run_upd:
                                    rp_arr, re_arr = run_upd[r_idx]
                                    mi_paths.append(rp_arr)
                                    mi_ext.append(re_arr)
                                else:
                                    mi_paths.append(np.asarray(layer.paths[r_idx], dtype=np.float64).copy())
                                    ex = layer.extrusion[r_idx] if r_idx < len(layer.extrusion) else None
                                    mi_ext.append(None if ex is None else np.asarray(ex, dtype=np.float64).copy())
                                mi_roles.append(layer.roles[r_idx])
                            pos = end_pos
                        elif dep_idx in isl_infill_set:
                            if not infill_inserted:
                                infill_inserted = True
                                built_here: list[tuple[np.ndarray, np.ndarray | None]] = []
                                rem = list(isl_comps)
                                while rem:
                                    if cur_xy is None:
                                        ci = 0
                                    else:
                                        ap = Point(cur_xy)
                                        ci = min(range(len(rem)), key=lambda k: float(rem[k].distance(ap)))
                                    comp = rem.pop(ci)
                                    res = _build_single_component(
                                        comp,
                                        cur_xy,
                                        components,
                                        comp_end_candidates=(
                                            layer_exit_candidates
                                            if (is_last_island_here and not rem)
                                            else None
                                        ),
                                        comp_exit_y_bounds=layer_exit_y_bounds,
                                    )
                                    if res is not None:
                                        pts_out, ext_out, cur_xy = res
                                        built_here.append((pts_out, ext_out))
                                if built_here:
                                    for pts_out, ext_out in built_here:
                                        mi_paths.append(pts_out)
                                        mi_ext.append(ext_out)
                                        mi_roles.append("infill")
                                        rep_count += 1
                                else:
                                    # Keep this island's native infill if scanlines missed it.
                                    for orig_inf in isl_indices:
                                        if orig_inf in isl_infill_set:
                                            mi_paths.append(np.asarray(layer.paths[orig_inf], dtype=np.float64).copy())
                                            ex = layer.extrusion[orig_inf] if orig_inf < len(layer.extrusion) else None
                                            mi_ext.append(None if ex is None else np.asarray(ex, dtype=np.float64).copy())
                                            mi_roles.append("infill")
                                            cur_xy = (float(mi_paths[-1][-1, 0]), float(mi_paths[-1][-1, 1]))
                            pos += 1
                        else:
                            mi_paths.append(np.asarray(layer.paths[dep_idx], dtype=np.float64).copy())
                            ex = layer.extrusion[dep_idx] if dep_idx < len(layer.extrusion) else None
                            mi_ext.append(None if ex is None else np.asarray(ex, dtype=np.float64).copy())
                            mi_roles.append(role)
                            cur_xy = (float(mi_paths[-1][-1, 0]), float(mi_paths[-1][-1, 1]))
                            pos += 1

                    # Any infill component mapped to an island without native infill slot.
                    if isl_comps and not infill_inserted:
                        rem = list(isl_comps)
                        while rem:
                            ci = (
                                0
                                if cur_xy is None
                                else min(range(len(rem)), key=lambda k: float(rem[k].distance(Point(cur_xy))))
                            )
                            res = _build_single_component(rem.pop(ci), cur_xy, components)
                            if res is not None:
                                pts_out, ext_out, cur_xy = res
                                mi_paths.append(pts_out)
                                mi_ext.append(ext_out)
                                mi_roles.append("infill")
                                rep_count += 1

                # Leftover components whose solid polygon had no native deposits.
                leftover_comps = [c for lst in comps_by_poly.values() for c in lst]
                while leftover_comps:
                    ci = (
                        0
                        if cur_xy is None
                        else min(range(len(leftover_comps)), key=lambda k: float(leftover_comps[k].distance(Point(cur_xy))))
                    )
                    res = _build_single_component(leftover_comps.pop(ci), cur_xy, components)
                    if res is not None:
                        pts_out, ext_out, cur_xy = res
                        mi_paths.append(pts_out)
                        mi_ext.append(ext_out)
                        mi_roles.append("infill")
                        rep_count += 1

                if rep_count == 0:
                    _finalize_unchanged_layer(layer)
                    continue

                travel_ctx = LayerTravelContext(
                    solid,
                    line_width=float(config.line_width),
                    tolerance=tol,
                    perimeter_count=perimeter_count,
                    shortest_safe=min_travel,
                )
                mi_travel: list[np.ndarray] = []
                mi_motions: list[dict[str, object]] = []
                orig_lead: list[np.ndarray] = []
                for m in (layer.motions if layer.motions else _default_motions(deposit_count, len(layer.travel))):
                    if m.get("kind") == "travel" and isinstance(m.get("index"), int) and 0 <= m["index"] < len(layer.travel):
                        orig_lead.append(np.asarray(layer.travel[m["index"]], dtype=np.float64))
                    elif m.get("kind") == "deposit":
                        break
                for new_i, p_arr in enumerate(mi_paths):
                    t_pt = p_arr[0]
                    if new_i == 0:
                        if prev_layer_end_xy is not None:
                            if float(np.linalg.norm(t_pt[:2] - prev_layer_end_xy)) > endpoint_tol:
                                r_pts, _ = travel_ctx.route_points(prev_layer_end_xy, t_pt[:2], float(t_pt[2]), t_pt)
                                mi_motions.append({"kind": "travel", "index": len(mi_travel)})
                                mi_travel.append(r_pts)
                        elif orig_lead:
                            if float(np.linalg.norm(t_pt[:2] - orig_lead[-1][-1, :2])) <= endpoint_tol:
                                for lt in orig_lead:
                                    mi_motions.append({"kind": "travel", "index": len(mi_travel)})
                                    mi_travel.append(lt.copy())
                            else:
                                r_pts, _ = travel_ctx.route_points(orig_lead[0][0, :2], t_pt[:2], float(t_pt[2]), t_pt)
                                mi_motions.append({"kind": "travel", "index": len(mi_travel)})
                                mi_travel.append(r_pts)
                    else:
                        prev_pt = mi_paths[new_i - 1][-1]
                        if float(np.linalg.norm(t_pt[:2] - prev_pt[:2])) > endpoint_tol:
                            r_pts, _ = travel_ctx.route_points(prev_pt[:2], t_pt[:2], float(t_pt[2]), t_pt)
                            mi_motions.append({"kind": "travel", "index": len(mi_travel)})
                            mi_travel.append(r_pts)
                    mi_motions.append({"kind": "deposit", "index": new_i})

                updated_layer = PrusaLayerMotion(
                    layer_index=layer.layer_index,
                    paths=mi_paths,
                    extrusion=mi_ext,
                    roles=mi_roles,
                    travel=mi_travel,
                    motions=mi_motions,
                )
                rep_count = sum(1 for r in mi_roles if r == "infill")
                next_end_xy = np.asarray(mi_paths[-1][-1, :2], dtype=np.float64).copy()
                next_end_changed = (
                    orig_layer_end_xy is not None
                    and float(np.linalg.norm(next_end_xy - orig_layer_end_xy)) > endpoint_tol
                )

        if not handled_multi_island:
            # Find the deposit immediately preceding the first infill stroke so
            # the entry corner lies close to the newly rotated perimeter seam.
            anchor_xy: tuple[float, float] | None = None
            motions = (
                layer.motions
                if layer.motions
                else _default_motions(deposit_count, len(layer.travel))
            )
            prev_dep_idx: int | None = None
            for m in motions:
                if m.get("kind") == "deposit" and isinstance(m.get("index"), int):
                    idx = m["index"]
                    if idx == first_infill_old:
                        break
                    if 0 <= idx < deposit_count:
                        prev_dep_idx = idx
            # On an unanchored first layer (no prior layer, no setup Brim/Raft,
            # no startup nozzle anchor) whose only predecessor is a rotatable
            # perimeter, do not let Prusa's arbitrary native seam pin the infill
            # entry corner when a downstream fiber target exists.
            prev_is_free_perimeter = (
                anchor_for_reanchor is None
                and setup_prefix_end == 0
                and layer_exit_candidates is not None
                and prev_dep_idx is not None
                and all(
                    layer.roles[m["index"]] in _PERIMETER_ROLES
                    for m in motions
                    if m.get("kind") == "deposit"
                    and isinstance(m.get("index"), int)
                    and 0 <= m["index"] < deposit_count
                    and m["index"] != first_infill_old
                    and m["index"] < first_infill_old
                )
            )
            if prev_is_free_perimeter:
                anchor_xy = None
            elif prev_dep_idx is not None:
                p_end = layer.paths[prev_dep_idx][-1]
                anchor_xy = (float(p_end[0]), float(p_end[1]))
            elif anchor_for_reanchor is not None:
                anchor_xy = (float(anchor_for_reanchor[0]), float(anchor_for_reanchor[1]))

            # Greedily select each disconnected infill component from the actual
            # exit endpoint of the previously built stroke (not its centroid).
            rep_paths: list[np.ndarray] = []
            rep_extrusions: list[np.ndarray | None] = []
            remaining_comps = list(components)
            comp_anchor = anchor_xy
            while remaining_comps:
                if comp_anchor is None:
                    chosen_idx = 0
                else:
                    ap = Point(comp_anchor)
                    chosen_idx = min(
                        range(len(remaining_comps)),
                        key=lambda idx: float(remaining_comps[idx].distance(ap)),
                    )
                comp = remaining_comps.pop(chosen_idx)
                res = _build_single_component(
                    comp,
                    comp_anchor,
                    components,
                    comp_end_candidates=(layer_exit_candidates if not remaining_comps else None),
                    comp_exit_y_bounds=layer_exit_y_bounds,
                )
                if res is None:
                    continue
                pts_out, ext_out, comp_anchor = res
                rep_paths.append(pts_out)
                rep_extrusions.append(ext_out)

            if not rep_paths:
                # Never erase native infill silently if scanlines missed every island.
                kept = (
                    _rebuild_leading_travel_only(
                        layer,
                        oriented_mesh=oriented_mesh,
                        line_width=float(config.line_width),
                        tolerance=tol,
                        prev_layer_end_xy=prev_layer_end_xy,
                        solid=solid,
                        perimeter_count=perimeter_count,
                        shortest_safe=min_travel,
                    )
                    if prev_layer_end_changed and prev_layer_end_xy is not None and layer is raw_layer
                    else layer
                )
                _finalize_unchanged_layer(kept)
                continue

            rep_count = len(rep_paths)
            updated_layer, next_end_xy, next_end_changed = _replace_layer_infill_motions(
                layer,
                infill_indices=infill_indices,
                replacement_paths=rep_paths,
                replacement_extrusion=rep_extrusions,
                oriented_mesh=oriented_mesh,
                line_width=float(config.line_width),
                tolerance=tol,
                prev_layer_end_xy=prev_layer_end_xy,
                prev_layer_end_changed=prev_layer_end_changed,
                solid=solid,
                perimeter_count=perimeter_count,
                orig_layer_end_xy=orig_layer_end_xy,
                shortest_safe=min_travel,
            )

        updated_layers.append(updated_layer)
        effective_next_end = _effective_after_layer_end(
            updated_layer.layer_index,
            next_end_xy,
            updated_layer.paths,
        )
        if effective_next_end is not None and next_end_xy is not None:
            if float(np.linalg.norm(effective_next_end - next_end_xy)) > endpoint_tol:
                next_end_changed = True
        prev_layer_end_xy = effective_next_end
        prev_layer_end_changed = next_end_changed

        changed_layers.append(layer.layer_index)
        orig_total += len(infill_indices)
        new_total += rep_count
        conn_total += layer_conns
        conn_len_total += layer_zero_e_len
        seal_len_total += layer_seal_len
        seal_e_total += layer_seal_e
        spur_total += layer_spurs
        reported_spacing = float(layer_spacing)
        reported_e_per_mm = e_per_mm
        reported_fill_width = float(fill_w)
        if is_full_solid and last_sub_regions is None and len(ordered_comps) == 1:
            comp_only = ordered_comps[0]
            c_pt = comp_only.centroid
            rot_bounds = affinity.rotate(
                comp_only, -float(angle_deg), origin=(float(c_pt.x), float(c_pt.y))
            ).bounds
            _, eff_sp = _solid_scanline_y_levels(rot_bounds[1], rot_bounds[3], layer_spacing)
            reported_spacing = float(eff_sp)
            if layer_spacing > 0.0:
                sp_ratio = max(0.5, min(1.5, reported_spacing / float(layer_spacing)))
                if e_per_mm is not None:
                    reported_e_per_mm = float(e_per_mm) * sp_ratio
                reported_fill_width = float(reported_spacing + lh * (1.0 - math.pi * 0.25))

        by_layer[str(layer.layer_index)] = PrusaZigzagOneStrokeLayerReport(
            layer_index=layer.layer_index,
            before_infill_count=len(infill_indices),
            after_infill_count=rep_count,
            component_count=len(ordered_comps),
            pocket_count=layer_pockets,
            zero_e_connector_count=layer_conns,
            zero_e_connector_length_mm=layer_zero_e_len,
            angle_deg=angle_deg,
            spacing_mm=reported_spacing,
            fill_width_mm=reported_fill_width,
            e_per_mm=reported_e_per_mm,
            boundary_seal_length_mm=layer_seal_len,
            boundary_seal_e=layer_seal_e,
            residual_spur_count=layer_spurs,
        ).to_metadata()

    report = PrusaZigzagOneStrokeReport(
        enabled=True,
        changed_layers=changed_layers,
        original_infill_count_total=orig_total,
        resulting_infill_count_total=new_total,
        zero_e_connector_count_total=conn_total,
        zero_e_connector_length_mm_total=conn_len_total,
        by_layer=by_layer,
        boundary_seal_length_mm_total=seal_len_total,
        boundary_seal_e_total=seal_e_total,
        residual_spur_count_total=spur_total,
    )
    return updated_layers, report


def apply_prusa_infill_zigzag_one_stroke_external_job(
    job: ExternalSourceJob,
    oriented_mesh: Mesh | None,
    config,
    *,
    initial_start_xy=None,
    after_resin_layer_end_xy=None,
    next_layer_exit_candidates=None,
) -> ExternalSourceJob:
    """Apply Prusa one-stroke zigzag infill to an ``ExternalSourceJob``."""

    roles_root = job.meta.get("path_roles")
    roles_by_layer = roles_root.get("R", {}) if isinstance(roles_root, dict) else {}
    motion_order = job.meta.get("motion_order", {})
    if not isinstance(roles_by_layer, dict) or not isinstance(motion_order, dict):
        return job

    travel_by_layer = {group.layer_index: group for group in job.travel_paths}
    resin_groups = [group for group in job.material_paths if group.material == "R"]
    if not resin_groups:
        return job

    layer_inputs: list[PrusaLayerMotion] = []
    for group in sorted(resin_groups, key=lambda item: item.layer_index):
        layer_key = str(group.layer_index)
        roles = roles_by_layer.get(layer_key, [])
        motions = motion_order.get(layer_key, [])
        travel_group = travel_by_layer.get(group.layer_index)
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
                travel=list(travel_group.paths) if travel_group is not None else [],
                motions=list(motions) if isinstance(motions, list) else [],
            )
        )

    z_trans = (
        float(job.native_gcode_translation_mm[2])
        if job.native_gcode_translation_mm is not None and len(job.native_gcode_translation_mm) >= 3
        else 0.0
    )
    updated_layers, report = apply_prusa_infill_zigzag_one_stroke_layers(
        layer_inputs,
        oriented_mesh=oriented_mesh,
        config=config,
        native_gcode=job.native_gcode,
        gcode_z_translation_mm=z_trans,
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
    meta["prusa_infill_zigzag_one_stroke"] = report.to_metadata()
    if "core_processing" not in meta and _can_enable_piecewise_e_preserve(updated_layers):
        meta["core_processing"] = dict(_PIECEWISE_E_PROCESSING_META)
    return ExternalSourceJob(
        material_paths=updated_material_paths,
        travel_paths=updated_travel_paths,
        meta=meta,
        native_gcode=job.native_gcode,
        native_gcode_translation_mm=job.native_gcode_translation_mm,
    )


def apply_prusa_infill_zigzag_one_stroke_source_job(
    job,
    planning_mesh: Mesh | None,
    config,
    *,
    native_gcode: bytes | str | None = None,
    gcode_z_translation_mm: float = 0.0,
    initial_start_xy=None,
    after_resin_layer_end_xy=None,
    next_layer_exit_candidates=None,
):
    """Apply Prusa one-stroke zigzag infill to an ``external_npz_preprocessor.SourceJob``."""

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
        layer_inputs.append(
            PrusaLayerMotion(
                layer_index=layer.index,
                paths=[np.asarray(path.points, dtype=np.float64) for path in layer.resin_paths],
                extrusion=[
                    None if path.extrusion is None else np.asarray(path.extrusion, dtype=np.float64)
                    for path in layer.resin_paths
                ],
                roles=list(roles) if isinstance(roles, list) else [],
                travel=[np.asarray(path.points, dtype=np.float64) for path in layer.travel_paths],
                motions=list(motions) if isinstance(motions, list) else [],
            )
        )

    updated_layers_motion, report = apply_prusa_infill_zigzag_one_stroke_layers(
        layer_inputs,
        oriented_mesh=planning_mesh,
        config=config,
        native_gcode=native_gcode,
        gcode_z_translation_mm=gcode_z_translation_mm,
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
    meta["prusa_infill_zigzag_one_stroke"] = report.to_metadata()
    if "core_processing" not in meta and _can_enable_piecewise_e_preserve(updated_layers_motion):
        meta["core_processing"] = dict(_PIECEWISE_E_PROCESSING_META)
    return SourceJob(meta=meta, layers=updated_layers)
