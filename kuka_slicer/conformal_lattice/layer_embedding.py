"""Layer embedding for conformal lattice geometry without path generation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from .lattice_generator import ConformalLatticeGeometry
from .mesh_domain import SurfaceMeshDomain
from .orientation_field import OrientationField


LayerEmbeddingMode = Literal["target_surface_normal_stack", "symmetric_shape_morphing", "planar_stack"]
LayerTransitionMode = Literal["linear", "smoothstep"]


@dataclass(frozen=True, slots=True)
class LayerEmbedding:
    """Shared-topology node positions for a structural layer stack."""

    mode: LayerEmbeddingMode
    node_positions_xyz: np.ndarray
    layer_offsets_mm: np.ndarray
    lattice_edges: np.ndarray
    source_triangle_id_per_node: np.ndarray
    barycentric_weights_per_node: np.ndarray
    report: dict[str, object]

    def preview_payload(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "node_positions_xyz": self.node_positions_xyz.tolist(),
            "lattice_edges": self.lattice_edges.tolist(),
            "layer_offsets_mm": self.layer_offsets_mm.tolist(),
            "report": self.report,
        }


def embed_lattice_layers(
    domain: SurfaceMeshDomain,
    orientation: OrientationField,
    geometry: ConformalLatticeGeometry,
    *,
    mode: LayerEmbeddingMode = "target_surface_normal_stack",
    layer_offsets_mm: np.ndarray | tuple[float, ...] | None = None,
    symmetric_layer_count: int | None = None,
    surface_start_layer: int = 0,
    transition_step_count: int | None = None,
    transition: LayerTransitionMode = "smoothstep",
    flat_reference_nodes_xyz: np.ndarray | None = None,
    base_z_by_layer_mm: np.ndarray | tuple[float, ...] | None = None,
    symmetric_progress_z_mm: np.ndarray | tuple[float, ...] | None = None,
) -> LayerEmbedding:
    """Embed one lattice topology into normal-stack, morphology, or planar layers.

    Normal-stack layers are the research mode: every layer shares node/edge
    identities and offsets the target surface along interpolated vertex normals.
    The symmetric mode intentionally labels itself as a morphology transition;
    it does not claim each intermediate layer is conformal.
    """

    _validate_inputs(domain, orientation, geometry, mode)
    normals = _node_normals(domain, orientation, geometry)
    if mode == "target_surface_normal_stack":
        offsets = _offsets(layer_offsets_mm)
        positions = geometry.lattice_nodes_xyz[None, :, :] + offsets[:, None, None] * normals[None, :, :]
        report = {
            "mode": mode,
            "strict_conformal_claim": "target surface only; normal offsets require separate offset-surface self-intersection validation",
            "topology_shared_across_layers": True,
            "node_count_per_layer": int(len(geometry.lattice_nodes_xyz)),
            "normal_offset_range_mm": {"min": float(np.min(offsets)), "max": float(np.max(offsets))},
        }
    elif mode == "symmetric_shape_morphing":
        if symmetric_layer_count is None:
            raise ValueError("symmetric_shape_morphing requires symmetric_layer_count")
        if flat_reference_nodes_xyz is None:
            raise ValueError("symmetric_shape_morphing requires an explicit flat_reference_nodes_xyz array")
        flat = np.asarray(flat_reference_nodes_xyz, dtype=np.float64)
        if flat.shape != geometry.lattice_nodes_xyz.shape or not np.all(np.isfinite(flat)):
            raise ValueError("flat_reference_nodes_xyz must be finite and match lattice nodes")
        _validate_transition(transition)
        alphas = (
            _symmetric_alphas(
                symmetric_layer_count,
                surface_start_layer=surface_start_layer,
                transition_step_count=transition_step_count,
                transition=transition,
            )
            if symmetric_progress_z_mm is None
            else _symmetric_alphas_at_physical_z(
                symmetric_layer_count,
                surface_start_layer=surface_start_layer,
                transition_step_count=transition_step_count,
                positions_mm=symmetric_progress_z_mm,
                transition=transition,
            )
        )
        positions = flat[None, :, :] + alphas[:, None, None] * (geometry.lattice_nodes_xyz[None, :, :] - flat[None, :, :])
        base_z = _base_z_by_layer(base_z_by_layer_mm, symmetric_layer_count)
        positions[:, :, 2] += base_z[:, None]
        offsets = alphas
        final_layer = symmetric_layer_count - 1
        return_layer = final_layer - surface_start_layer
        maximum_steps = _maximum_symmetric_transition_steps(
            symmetric_layer_count, surface_start_layer=surface_start_layer
        )
        max_delta_alpha = float(np.max(np.abs(np.diff(alphas)))) if len(alphas) > 1 else 0.0
        report = {
            "mode": mode,
            "transition": transition,
            "strict_conformal_claim": "not_claimed_for_intermediate_layers; this is a legacy-compatible morphology transition",
            "topology_shared_across_layers": True,
            "node_count_per_layer": int(len(geometry.lattice_nodes_xyz)),
            "surface_start_layer": surface_start_layer,
            "surface_return_layer": return_layer,
            "transition_step_count": maximum_steps if transition_step_count is None else transition_step_count,
            "maximum_transition_step_count": maximum_steps,
            "max_delta_alpha": max_delta_alpha,
            "peak_layer_indices": np.flatnonzero(np.isclose(alphas, 1.0)).tolist(),
            "alpha_range": {"min": float(np.min(alphas)), "max": float(np.max(alphas))},
            "alpha_by_layer": alphas.tolist(),
            "base_z_by_layer_mm": base_z.tolist(),
            "surface_progress_basis": "physical_stack_z_mm" if symmetric_progress_z_mm is not None else "resin_layer_index",
        }
    elif mode == "planar_stack":
        offsets = _offsets(layer_offsets_mm)
        positions = geometry.lattice_nodes_xyz[None, :, :] + offsets[:, None, None] * normals[None, :, :]
        report = {
            "mode": mode,
            "strict_conformal_claim": "not_applicable; all layers are parallel to the print plane",
            "topology_shared_across_layers": True,
            "node_count_per_layer": int(len(geometry.lattice_nodes_xyz)),
            "alpha_by_layer": np.zeros(len(offsets), dtype=np.float64).tolist(),
            "base_z_by_layer_mm": offsets.tolist(),
            "fiber_interface_policy": "all_resin_interfaces_except_top_cap",
        }
    else:
        raise ValueError("unsupported layer embedding mode")
    return LayerEmbedding(
        mode=mode,
        node_positions_xyz=_readonly(positions),
        layer_offsets_mm=_readonly(offsets),
        lattice_edges=geometry.lattice_edges,
        source_triangle_id_per_node=geometry.source_triangle_id_per_node,
        barycentric_weights_per_node=geometry.barycentric_weights_per_node,
        report=report,
    )


def _validate_inputs(
    domain: SurfaceMeshDomain,
    orientation: OrientationField,
    geometry: ConformalLatticeGeometry,
    mode: str,
) -> None:
    if mode not in ("target_surface_normal_stack", "symmetric_shape_morphing", "planar_stack"):
        raise ValueError("unsupported layer embedding mode")
    if orientation.vertex_normals_xyz.shape != domain.vertices.shape:
        raise ValueError("orientation must belong to the supplied domain")
    if len(geometry.source_triangle_id_per_node) != len(geometry.lattice_nodes_xyz):
        raise ValueError("geometry node provenance is malformed")


def _node_normals(domain: SurfaceMeshDomain, orientation: OrientationField, geometry: ConformalLatticeGeometry) -> np.ndarray:
    normals = np.empty_like(geometry.lattice_nodes_xyz, dtype=np.float64)
    for index, (face_id, barycentric) in enumerate(zip(geometry.source_triangle_id_per_node, geometry.barycentric_weights_per_node)):
        normal = barycentric @ orientation.vertex_normals_xyz[domain.faces[face_id]]
        length = float(np.linalg.norm(normal))
        if length <= 1e-12:
            raise ValueError("lattice node has an undefined interpolated normal")
        normals[index] = normal / length
    return normals


def _offsets(values: np.ndarray | tuple[float, ...] | None) -> np.ndarray:
    offsets = np.asarray((0.0,) if values is None else values, dtype=np.float64)
    if offsets.ndim != 1 or not len(offsets) or not np.all(np.isfinite(offsets)):
        raise ValueError("layer_offsets_mm must be a non-empty finite one-dimensional array")
    if len(np.unique(offsets)) != len(offsets):
        raise ValueError("layer_offsets_mm must not contain duplicate layers")
    return offsets


def _base_z_by_layer(values: np.ndarray | tuple[float, ...] | None, layer_count: int) -> np.ndarray:
    if values is None:
        return np.zeros(layer_count, dtype=np.float64)
    base_z = np.asarray(values, dtype=np.float64)
    if base_z.shape != (layer_count,) or not np.all(np.isfinite(base_z)):
        raise ValueError("base_z_by_layer_mm must contain one finite Z value for every symmetric layer")
    if np.any(np.diff(base_z) <= 0.0):
        raise ValueError("base_z_by_layer_mm must be strictly increasing")
    return base_z


def _maximum_symmetric_transition_steps(layer_count: int, *, surface_start_layer: int) -> int:
    if not isinstance(layer_count, int) or isinstance(layer_count, bool) or layer_count < 1:
        raise ValueError("symmetric_layer_count must be an integer >= 1")
    if not isinstance(surface_start_layer, int) or isinstance(surface_start_layer, bool) or surface_start_layer < 0:
        raise ValueError("surface_start_layer must be a non-negative integer")
    active_count = layer_count - 2 * surface_start_layer
    maximum_steps = (active_count - 1) // 2
    if maximum_steps < 1:
        if active_count in {1, 2}:
            return 0
        raise ValueError("surface_start_layer must leave at least one symmetric transition step")
    return maximum_steps


def _resolved_transition_steps(
    layer_count: int, *, surface_start_layer: int, transition_step_count: int | None
) -> tuple[int, int]:
    maximum_steps = _maximum_symmetric_transition_steps(
        layer_count, surface_start_layer=surface_start_layer
    )
    if transition_step_count is None:
        return maximum_steps, maximum_steps
    if (
        not isinstance(transition_step_count, int)
        or isinstance(transition_step_count, bool)
        or transition_step_count < 1
    ):
        raise ValueError("transition_step_count must be an integer >= 1")
    if transition_step_count > maximum_steps:
        raise ValueError(
            f"transition_step_count must not exceed {maximum_steps} for the final physical layer stack"
        )
    return transition_step_count, maximum_steps


def _validate_transition(transition: str) -> LayerTransitionMode:
    if transition not in ("linear", "smoothstep"):
        raise ValueError("symmetric_shape_morphing transition must be linear or smoothstep")
    return transition  # type: ignore[return-value]


def _apply_transition_curve(raw: np.ndarray, transition: LayerTransitionMode) -> np.ndarray:
    validated = _validate_transition(transition)
    if validated == "linear":
        return np.asarray(raw, dtype=np.float64)
    return raw * raw * (3.0 - 2.0 * raw)


def _symmetric_alphas(
    layer_count: int,
    *,
    surface_start_layer: int = 0,
    transition_step_count: int | None = None,
    transition: LayerTransitionMode = "smoothstep",
) -> np.ndarray:
    """Return symmetric layer progression alphas for linear or smoothstep ramps.

    The independent conformal package deliberately does not take a runtime
    dependency on ``surface_mapper``.  The accompanying regression tests compare
    this implementation against ``LayerProgression`` for odd/even stacks. The
    historical one/two-layer active-region exception remains available only
    for automatic legacy schedules; an explicit transition still needs at
    least one layer interval.
    """

    validated_transition = _validate_transition(transition)
    transition_steps, _maximum_steps = _resolved_transition_steps(
        layer_count,
        surface_start_layer=surface_start_layer,
        transition_step_count=transition_step_count,
    )
    final_layer = layer_count - 1
    return_layer = final_layer - surface_start_layer
    alphas = np.zeros(layer_count, dtype=np.float64)
    if transition_steps == 0:
        alphas[surface_start_layer : return_layer + 1] = 1.0
        return alphas
    indices = np.arange(surface_start_layer, return_layer + 1, dtype=np.float64)
    edge_distance = np.minimum(indices - surface_start_layer, return_layer - indices)
    raw = np.clip(edge_distance / transition_steps, 0.0, 1.0)
    alphas[surface_start_layer : return_layer + 1] = _apply_transition_curve(raw, validated_transition)
    return alphas


def _symmetric_alphas_at_physical_z(
    layer_count: int,
    *,
    surface_start_layer: int,
    transition_step_count: int | None,
    positions_mm: np.ndarray | tuple[float, ...],
    transition: LayerTransitionMode = "smoothstep",
) -> np.ndarray:
    """Map the symmetric morph onto actual resin-centre Z positions.

    Fiber interfaces occupy real height between resin layers.  This helper
    keeps the authored flat caps and peak-layer topology, while evaluating the
    linear or smoothstep ramps against those physical positions rather than
    treating every resin index as equally spaced.
    """

    validated_transition = _validate_transition(transition)
    positions = _base_z_by_layer(positions_mm, layer_count)
    # Retain the existing validation and the exact start/return semantics.
    transition_steps, _maximum_steps = _resolved_transition_steps(
        layer_count,
        surface_start_layer=surface_start_layer,
        transition_step_count=transition_step_count,
    )
    if transition_steps == 0:
        return _symmetric_alphas(
            layer_count,
            surface_start_layer=surface_start_layer,
            transition=validated_transition,
        )
    ordinal = _symmetric_alphas(
        layer_count,
        surface_start_layer=surface_start_layer,
        transition_step_count=transition_steps,
        transition=validated_transition,
    )
    active = np.flatnonzero(np.isclose(ordinal, 1.0) | (ordinal > 0.0))
    if active.size == 0:
        return ordinal
    start, end = int(active[0]), int(active[-1])
    # The ordinal schedule includes zero-alpha transition endpoints. Recover
    # them directly from the configured symmetric range instead.
    final_layer = layer_count - 1
    start = surface_start_layer
    end = final_layer - surface_start_layer
    left_peak = start + transition_steps
    right_peak = end - transition_steps
    alphas = np.zeros(layer_count, dtype=np.float64)

    left_span = positions[left_peak] - positions[start]
    right_span = positions[end] - positions[right_peak]
    if left_span <= 0.0 or right_span <= 0.0:
        raise ValueError("physical symmetric progression requires increasing peak distances")
    left_t = np.clip((positions[start : left_peak + 1] - positions[start]) / left_span, 0.0, 1.0)
    right_t = np.clip((positions[end] - positions[right_peak : end + 1]) / right_span, 0.0, 1.0)
    alphas[start : left_peak + 1] = _apply_transition_curve(left_t, validated_transition)
    alphas[right_peak : end + 1] = _apply_transition_curve(right_t, validated_transition)
    alphas[left_peak : right_peak + 1] = 1.0
    return alphas


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value)
    result.setflags(write=False)
    return result
