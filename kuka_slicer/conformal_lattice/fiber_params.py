"""Single source of truth for conformal continuous-fiber process parameters.

Resolves deposited ribbon width, raw prepreg filament diameter, normal lift
height, and inter-ribbon pair clearance with an explicit, auditable precedence:

    explicit override > runtime request params > design spec.lattice
    > core_params.fiber (only when explicitly defined) > conformal defaults.

Every preview, material estimate, geometry smoothing planner, dynamic resin
extrusion solver, and Core source preparation entry point shares this resolver
so design-level overrides are never silently shadowed by fallback defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

DEFAULT_CONFORMAL_FIBER_DEPOSITED_WIDTH_MM = 1.5
DEFAULT_CONFORMAL_FIBER_FILAMENT_DIAMETER_MM = 0.6
DEFAULT_CONFORMAL_FIBER_LAYER_HEIGHT_MM = 0.1
DEFAULT_CONFORMAL_FIBER_PAIR_CLEARANCE_MM = 0.1


def _extract_runtime_float(
    runtime_params: Mapping[str, object] | None,
    key: str,
) -> float | None:
    if not isinstance(runtime_params, Mapping) or key not in runtime_params:
        return None
    raw = runtime_params.get(key)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if not raw:
            return None
        raw = raw[0]
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        raw = stripped
    val = float(raw)  # type: ignore[arg-type]
    if not math.isfinite(val):
        raise ValueError(f"{key} must be a finite number")
    return val


def _extract_mapping_float(mapping: Mapping[str, object] | None, key: str) -> float | None:
    if not isinstance(mapping, Mapping) or key not in mapping:
        return None
    raw = mapping.get(key)
    if raw is None:
        return None
    val = float(raw)  # type: ignore[arg-type]
    if not math.isfinite(val):
        raise ValueError(f"lattice.{key} must be a finite number")
    return val


def _extract_attr_float(obj: object | None, attr: str) -> float | None:
    if obj is None or not hasattr(obj, attr):
        return None
    raw = getattr(obj, attr)
    if raw is None:
        return None
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"core.fiber.{attr} must be a finite number")
    return val


@dataclass(frozen=True, slots=True)
class ResolvedConformalFiberParams:
    """Authoritative conformal fiber process parameters and provenance sources."""

    fiber_deposited_width_mm: float
    fiber_filament_diameter_mm: float
    fiber_layer_height_mm: float
    fiber_pair_clearance_mm: float
    sources: Mapping[str, str]

    def to_report_dict(self) -> dict[str, object]:
        return {
            "fiber_deposited_width_mm": float(self.fiber_deposited_width_mm),
            "fiber_filament_diameter_mm": float(self.fiber_filament_diameter_mm),
            "fiber_layer_height_mm": float(self.fiber_layer_height_mm),
            "fiber_pair_clearance_mm": float(self.fiber_pair_clearance_mm),
            "sources": dict(self.sources),
        }


def resolve_conformal_fiber_process_params(
    spec: object | None = None,
    *,
    core_params: object | None = None,
    runtime_params: Mapping[str, object] | None = None,
    fiber_deposited_width_mm: float | None = None,
    fiber_filament_diameter_mm: float | None = None,
    fiber_layer_height_mm: float | None = None,
    fiber_pair_clearance_mm: float | None = None,
) -> ResolvedConformalFiberParams:
    """Resolve conformal fiber width, diameter, lift height, and pair clearance."""

    lattice: Mapping[str, object] | None = None
    if spec is not None:
        raw_lat = getattr(spec, "lattice", None)
        if isinstance(raw_lat, Mapping):
            lattice = raw_lat
        elif isinstance(spec, Mapping) and isinstance(spec.get("lattice"), Mapping):
            lattice = spec.get("lattice")  # type: ignore[assignment]

    core_fiber = getattr(core_params, "fiber", None) if core_params is not None else None

    def _pick(
        explicit_val: float | None,
        runtime_keys: tuple[str, ...],
        spec_keys: tuple[str, ...],
        core_attrs: tuple[str, ...],
        default_val: float,
    ) -> tuple[float, str]:
        if explicit_val is not None:
            val = float(explicit_val)
            if not math.isfinite(val):
                raise ValueError("explicit fiber process parameter must be finite")
            return val, "runtime_override"
        for rk in runtime_keys:
            rv = _extract_runtime_float(runtime_params, rk)
            if rv is not None:
                return rv, "runtime_override"
        for sk in spec_keys:
            sv = _extract_mapping_float(lattice, sk)
            if sv is not None:
                return sv, "design_spec"
        for ca in core_attrs:
            cv = _extract_attr_float(core_fiber, ca)
            if cv is not None:
                return cv, "core_params"
        return float(default_val), "conformal_default"

    width_val, width_src = _pick(
        fiber_deposited_width_mm,
        ("conformal_fiber_line_width_mm",),
        ("fiber_deposited_width_mm",),
        ("line_width_mm", "deposited_width_mm"),
        DEFAULT_CONFORMAL_FIBER_DEPOSITED_WIDTH_MM,
    )
    diam_val, diam_src = _pick(
        fiber_filament_diameter_mm,
        ("conformal_fiber_filament_diameter_mm",),
        ("fiber_filament_diameter_mm",),
        ("filament_diameter_mm",),
        DEFAULT_CONFORMAL_FIBER_FILAMENT_DIAMETER_MM,
    )
    height_val, height_src = _pick(
        fiber_layer_height_mm,
        ("conformal_fiber_layer_height_mm",),
        ("fiber_layer_height_mm",),
        ("layer_height_mm",),
        DEFAULT_CONFORMAL_FIBER_LAYER_HEIGHT_MM,
    )
    clearance_val, clearance_src = _pick(
        fiber_pair_clearance_mm,
        ("conformal_fiber_pair_clearance_mm",),
        ("fiber_pair_clearance_mm",),
        ("pair_clearance_mm",),
        DEFAULT_CONFORMAL_FIBER_PAIR_CLEARANCE_MM,
    )

    if width_val <= 0.0:
        raise ValueError("fiber_deposited_width_mm must be positive and finite")
    if diam_val <= 0.0:
        raise ValueError("fiber_filament_diameter_mm must be positive and finite")
    if height_val < 0.0:
        raise ValueError("fiber_layer_height_mm must be finite and >= 0")
    if clearance_val < 0.0:
        raise ValueError("fiber_pair_clearance_mm must be finite and >= 0")

    return ResolvedConformalFiberParams(
        fiber_deposited_width_mm=width_val,
        fiber_filament_diameter_mm=diam_val,
        fiber_layer_height_mm=height_val,
        fiber_pair_clearance_mm=clearance_val,
        sources={
            "fiber_deposited_width_mm": width_src,
            "fiber_filament_diameter_mm": diam_src,
            "fiber_layer_height_mm": height_src,
            "fiber_pair_clearance_mm": clearance_src,
        },
    )
