"""Logical-layer curvature progression owned by the surface mapper."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_PROGRESSION_MODES = (
    "symmetric_flat_curved_flat",
    "flat_to_curved",
    "staged_soluble_base_conformal",
)


@dataclass(frozen=True, slots=True)
class LayerProgression:
    """Layer curvature completion ratio ``alpha(logical_layer)`` in ``[0, 1]``.

    Three modes are supported:
    - ``symmetric_flat_curved_flat`` (default): flat → smoothstep to central
      peak layer(s) → mirrored smoothstep back to flat top.
    - ``flat_to_curved`` (Experiment-1 one-way strategy): ``flat_layers`` flat
      base layers → one-way cubic smoothstep → ``full_curvature_layers`` final
      full-curvature layers ending at ``alpha = 1.0`` on the top layer.
    - ``staged_soluble_base_conformal`` (Route B curved PVA base + conformal part):
      Stage 0 (``surface_start_layer .. support_layer_end``) transitions linearly
      from ``flat_layers`` flat build-plate layers (``alpha = 0``) to
      ``full_curvature_layers`` conformal support-interface layers (``alpha = 1.0``);
      Stage 1 (``support_layer_end + 1 .. final_logical_layer``) remains at
      constant ``alpha = 1.0`` so every part layer prints at uniform conformal
      thickness directly on top of the smooth curved PVA support cradle.
    """

    surface_start_layer: int
    final_logical_layer: int
    mode: str = "symmetric_flat_curved_flat"
    flat_layers: int = 2
    full_curvature_layers: int = 3
    support_layer_end: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_PROGRESSION_MODES:
            raise ValueError(
                f"progression mode must be one of {SUPPORTED_PROGRESSION_MODES}; got {self.mode!r}"
            )
        if self.surface_start_layer < 0 or self.final_logical_layer < 0:
            raise ValueError("logical layer indices must be non-negative")
        if self.mode == "symmetric_flat_curved_flat":
            if self.surface_start_layer > self.final_logical_layer // 2:
                raise ValueError(
                    "surface_start_layer must leave a symmetric curved region around the middle layer"
                )
        elif self.mode == "staged_soluble_base_conformal":
            if self.surface_start_layer > self.final_logical_layer:
                raise ValueError("surface_start_layer cannot exceed final_logical_layer")
            if self.flat_layers < 0 or self.full_curvature_layers < 1:
                raise ValueError("flat_layers must be >= 0 and full_curvature_layers must be >= 1")
            if self.support_layer_end is not None:
                if (
                    self.support_layer_end < self.surface_start_layer
                    or self.support_layer_end > self.final_logical_layer
                ):
                    raise ValueError(
                        "support_layer_end must lie within [surface_start_layer, final_logical_layer]"
                    )
        else:
            if self.surface_start_layer > self.final_logical_layer:
                raise ValueError("surface_start_layer cannot exceed final_logical_layer")
            if self.flat_layers < 0 or self.full_curvature_layers < 1:
                raise ValueError("flat_layers must be >= 0 and full_curvature_layers must be >= 1")

    @property
    def surface_return_layer(self) -> int:
        """Last layer of the curved region."""

        if self.mode in ("flat_to_curved", "staged_soluble_base_conformal"):
            return self.final_logical_layer
        return self.final_logical_layer - self.surface_start_layer

    @property
    def peak_layers(self) -> tuple[int, ...]:
        """Layers that reach complete target curvature (alpha == 1.0)."""

        first = self.surface_start_layer
        last = self.surface_return_layer
        count = last - first + 1
        if self.mode == "staged_soluble_base_conformal":
            stage0_end = (
                self.support_layer_end if self.support_layer_end is not None else last
            )
            stage0_peak_start = max(first, stage0_end - self.full_curvature_layers + 1)
            return tuple(range(stage0_peak_start, last + 1))
        if self.mode == "flat_to_curved":
            peak_start = max(first, last - self.full_curvature_layers + 1)
            return tuple(range(peak_start, last + 1))
        if count <= 2:
            return tuple(range(first, last + 1))
        midpoint = (first + last) / 2.0
        if count % 2:
            return (int(midpoint),)
        return (int(midpoint - 0.5), int(midpoint + 0.5))

    def alpha(self, logical_layer: int) -> float:
        """Return a smooth completion ratio without reading path Z."""

        first = self.surface_start_layer
        last = self.surface_return_layer
        if logical_layer < first or logical_layer > last:
            return 0.0
        if self.mode == "staged_soluble_base_conformal":
            stage0_end = (
                self.support_layer_end if self.support_layer_end is not None else last
            )
            if logical_layer > stage0_end:
                return 1.0
            stage0_count = stage0_end - first + 1
            offset = logical_layer - first
            if stage0_count <= self.full_curvature_layers:
                return 1.0
            effective_flat = min(
                self.flat_layers, max(0, stage0_count - self.full_curvature_layers)
            )
            if offset < effective_flat:
                return 0.0
            peak_start_offset = stage0_count - self.full_curvature_layers
            if offset >= peak_start_offset:
                return 1.0
            # Linear ramp inside Stage 0 gives minimal constant per-layer
            # thickness increase delta_alpha = 1 / (graded_count + 1), avoiding
            # the 1.5x mid-ramp peak of a cubic smoothstep.
            graded_count = peak_start_offset - effective_flat
            return float(offset - effective_flat + 1) / float(graded_count + 1)
        active_count = last - first + 1
        if self.mode == "flat_to_curved":
            offset = logical_layer - first
            if active_count <= self.full_curvature_layers:
                return 1.0
            effective_flat = min(self.flat_layers, max(0, active_count - self.full_curvature_layers))
            if offset < effective_flat:
                return 0.0
            peak_start_offset = active_count - self.full_curvature_layers
            if offset >= peak_start_offset:
                return 1.0
            graded_count = peak_start_offset - effective_flat
            raw = (offset - effective_flat + 1) / (graded_count + 1)
            return raw * raw * (3.0 - 2.0 * raw)
        if active_count <= 2:
            return 1.0
        distance_from_edge = min(logical_layer - first, last - logical_layer)
        half_transition_steps = (active_count - 1) // 2
        raw = distance_from_edge / half_transition_steps
        return raw * raw * (3.0 - 2.0 * raw)
