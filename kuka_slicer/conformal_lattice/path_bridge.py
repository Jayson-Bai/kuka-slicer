"""Stable conformal-edge bridge and macro-partition planner for External NPZ.

The geometry graph remains the authority: every structural edge receives one
deposition traversal per physical 2 mm bead lane. A minimum non-repeating
trail cover and zero-E graph connectors compact that graph before it is handed
to the existing Core XYZABC pipeline.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
from pathlib import Path
from typing import Literal, Mapping

import numpy as np

from ..external_npz import ExternalSourceJob, MaterialPaths, TravelPaths, write_external_source_npz
from .contracts import canonical_json_sha256
from .layer_embedding import LayerEmbedding
from .lattice_generator import ConformalLatticeGeometry
from ..honeycomb_pathing.planner import _Edge, _minimum_trail_cover


_EDGE_ID_BITS = 32
_EDGE_ID_COMPONENT_MAX = (1 << _EDGE_ID_BITS) - 1

# An ExternalSourceJob stores a route as points, so the Core adapter normally
# expands it to one MoveCommand per point pair.  These roles additionally say
# that the *route*, rather than each pair of adjacent points, is the authored
# deposition stroke.  The declaration is part of the source-job contract and
# must survive the Core hand-off; it prevents harmless arc/chord sampling
# points from becoming stop/start boundaries.
_CONTINUOUS_DEPOSITION_ROLES_BY_MATERIAL = {
    "R": (
        "brim",
        "conformal_outer_boundary",
        "conformal_continuous_course_fragment",
    ),
    "F": ("conformal_continuous_course_fragment",),
}

# The role travels with each non-honeycomb path so the Core hand-off remains
# auditable after perimeter, separator and grip-fill paths are merged.
AuxiliaryLayerPath = tuple[str, np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True)
class ExtrusionVolumeModel:
    """Explicit conversion from 3-D deposited length to cumulative E.

    ``bead_cross_section_area_mm2`` defines the intended deposited volume per
    millimetre of centreline.  ``e_volume_per_unit_mm3`` defines the machine's
    E unit; it is deliberately required rather than inferred from a global
    printer profile or a flat XY reference path.
    """

    bead_cross_section_area_mm2: float
    e_volume_per_unit_mm3: float
    preview_line_width_mm: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("bead_cross_section_area_mm2", self.bead_cross_section_area_mm2),
            ("e_volume_per_unit_mm3", self.e_volume_per_unit_mm3),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if self.preview_line_width_mm is not None and (
            not np.isfinite(self.preview_line_width_mm) or self.preview_line_width_mm <= 0.0
        ):
            raise ValueError("preview_line_width_mm must be positive and finite when supplied")

    def metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            "format": "conformal_edge_volume_e_v1",
            "bead_cross_section_area_mm2": float(self.bead_cross_section_area_mm2),
            "e_volume_per_unit_mm3": float(self.e_volume_per_unit_mm3),
            "formula": "delta_E = 3d_edge_length_mm * bead_cross_section_area_mm2 / e_volume_per_unit_mm3",
            "uses_actual_3d_length": True,
            "requires_xy_preservation": False,
        }
        if self.preview_line_width_mm is not None:
            metadata["preview_line_width_mm"] = float(self.preview_line_width_mm)
        return metadata


@dataclass(frozen=True, slots=True)
class ConformalLatticePathGraph:
    """Stable IDs and per-layer geometry before trail/partition planning."""

    node_ids: np.ndarray
    edge_ids: np.ndarray
    edge_node_ids: np.ndarray
    edge_parent_id: np.ndarray
    edge_segment_id: np.ndarray
    edge_source_triangle_id: np.ndarray
    layer_node_positions_xyz: np.ndarray
    edge_length_mm: np.ndarray
    deposited_volume_mm3: np.ndarray
    cumulative_extrusion_e: np.ndarray
    node_normals_xyz: np.ndarray
    wall_bead_count: int
    nominal_bead_width_mm: float
    report: dict[str, object]
    metadata: dict[str, object]
    # Optional closed, co-shaped part boundary for the rectangular UI flow.
    outer_boundary_paths_xyz: np.ndarray | None = None
    layer_tool_normals_xyz: np.ndarray | None = None
    outer_boundary_tool_normals_xyz: np.ndarray | None = None
    auxiliary_deposition_paths_by_layer: tuple[tuple[AuxiliaryLayerPath, ...], ...] = ()

    def to_external_source_job(self, *, material: Literal["R", "F"] = "R") -> ExternalSourceJob:
        """Plan graph edges into non-repeating macro partitions for Core."""

        if material not in ("R", "F"):
            raise ValueError("material must be R or F")
        material_paths: list[MaterialPaths] = []
        travel_paths: list[TravelPaths] = []
        edge_ids_by_layer: dict[str, list[int]] = {}
        planning_reports: list[dict[str, object]] = []
        extrusion_config = self.metadata["config"]["extrusion"]
        # Topology is invariant under layer embedding.  Plan the exact
        # non-repeating trail cover once, then only render that node sequence
        # at each physical layer instead of re-running graph search per layer.
        topology = _plan_macro_partition_topology(
            self.edge_node_ids,
            self.layer_node_positions_xyz[0],
        )
        for layer_index, positions in enumerate(self.layer_node_positions_xyz):
            tool_normals = self._tool_normals_for_layer(layer_index)
            paths, extrusion, travels, planning_report = _render_layer_macro_partitions(
                topology,
                positions,
                self.node_normals_xyz,
                tool_normals,
                bead_count=self.wall_bead_count,
                bead_width_mm=self.nominal_bead_width_mm,
                bead_area_mm2=float(extrusion_config["bead_cross_section_area_mm2"]),
                e_volume_per_unit_mm3=float(extrusion_config["e_volume_per_unit_mm3"]),
            )
            outer_boundary = None if self.outer_boundary_paths_xyz is None else self.outer_boundary_paths_xyz[layer_index]
            if outer_boundary is not None:
                boundary_normals = self._outer_boundary_tool_normals_for_layer(layer_index)
                boundary_points = _with_kuka_surface_orientation(outer_boundary, boundary_normals)
                paths.insert(0, boundary_points)
                extrusion.insert(
                    0,
                    _profile_for_deposition_segments(
                        outer_boundary,
                        [True] * (len(paths[0]) - 1),
                        bead_area_mm2=float(extrusion_config["bead_cross_section_area_mm2"]),
                        e_volume_per_unit_mm3=float(extrusion_config["e_volume_per_unit_mm3"]),
                    ),
                )
                planning_report = {
                    **planning_report,
                    "outer_boundary_path_count": 1,
                    "outer_boundary": "closed conformal rectangular part boundary, deposited before honeycomb macro partitions",
                }
            else:
                planning_report = {**planning_report, "outer_boundary_path_count": 0}
            auxiliary = self._auxiliary_paths_for_layer(layer_index)
            if auxiliary:
                auxiliary_paths: list[np.ndarray] = []
                auxiliary_profiles: list[np.ndarray] = []
                auxiliary_roles: list[str] = []
                for role, points_xyz, normals_xyz in auxiliary:
                    auxiliary_paths.append(_with_kuka_surface_orientation(points_xyz, normals_xyz))
                    auxiliary_profiles.append(
                        _profile_for_deposition_segments(
                            points_xyz,
                            [True] * (len(points_xyz) - 1),
                            bead_area_mm2=float(extrusion_config["bead_cross_section_area_mm2"]),
                            e_volume_per_unit_mm3=float(extrusion_config["e_volume_per_unit_mm3"]),
                        )
                    )
                    auxiliary_roles.append(role)
                insertion = 1 if outer_boundary is not None else 0
                paths[insertion:insertion] = auxiliary_paths
                extrusion[insertion:insertion] = auxiliary_profiles
                planning_report = {
                    **planning_report,
                    "auxiliary_deposition_path_count": len(auxiliary),
                    "auxiliary_deposition_roles": auxiliary_roles,
                }
            material_paths.append(MaterialPaths(layer_index, material, paths, extrusion))
            travel_paths.append(TravelPaths(layer_index, travels))
            edge_ids_by_layer[str(layer_index)] = [int(value) for value in self.edge_ids]
            planning_reports.append(planning_report)

        bridge_meta = {
            **self.metadata,
            "material": material,
            "path_order": "deterministic non-repeating trail cover with shortest existing-edge zero-E connectors",
            "edge_ids_by_layer": edge_ids_by_layer,
            "trail_partition_status": "planned_from_conformal_structural_graph",
            "trail_partition": planning_reports[0] if planning_reports else {},
            "wall_bead_lanes": self.wall_bead_count,
            "nominal_bead_width_mm": self.nominal_bead_width_mm,
            "core_handoff": (
                "external_layer_paths_v1 XYZABC; tool orientation follows the "
                "interpolated surface normal using the calibrated legacy KUKA convention"
            ),
        }
        job_metadata: dict[str, object] = {
            "conformal_lattice_path_bridge": bridge_meta,
            "core_processing": {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            },
            "path_roles": {
                material: {
                    str(layer): self._roles_for_layer(layer, len(material_paths[layer].paths))
                    for layer in range(len(self.layer_node_positions_xyz))
                }
            },
            "extrusion_compensation": {
                "format": "conformal_edge_volume_e_v1",
                "scope": "per-edge cumulative E from actual 3-D arc length and explicit bead volume",
                "requires_xy_preservation": False,
                "replaces_legacy_arc_length_ratio": True,
            },
        }
        extrusion = self.metadata.get("config", {}).get("extrusion") if isinstance(self.metadata.get("config"), Mapping) else None
        preview_line_width = extrusion.get("preview_line_width_mm") if isinstance(extrusion, Mapping) else None
        if isinstance(preview_line_width, (int, float)) and not isinstance(preview_line_width, bool):
            job_metadata["slicing"] = {"resolved_config": {"line_width": float(preview_line_width)}}
        return ExternalSourceJob(
            material_paths=material_paths,
            travel_paths=travel_paths,
            meta=job_metadata,
        )

    def to_external_base_source_job(self, *, material: Literal["R", "F"] = "R") -> ExternalSourceJob:
        """Render only non-honeycomb material that survives course replacement.

        The continuous-course workflow never consumes the structural macro
        partitions or their zero-E connectors: it retains the perimeter,
        separators and grip fills, then appends its own analytic courses.
        Avoiding that throw-away graph planning is intentionally a preparation
        optimisation only; the resulting retained paths use the exact same
        orientation and cumulative-E renderer as ``to_external_source_job``.
        """

        if material not in ("R", "F"):
            raise ValueError("material must be R or F")
        extrusion_config = self.metadata["config"]["extrusion"]
        bead_area = float(extrusion_config["bead_cross_section_area_mm2"])
        e_volume = float(extrusion_config["e_volume_per_unit_mm3"])
        material_paths: list[MaterialPaths] = []
        roles_by_layer: dict[str, list[str]] = {}
        for layer_index in range(len(self.layer_node_positions_xyz)):
            paths: list[np.ndarray] = []
            profiles: list[np.ndarray] = []
            roles: list[str] = []
            outer_boundary = None if self.outer_boundary_paths_xyz is None else self.outer_boundary_paths_xyz[layer_index]
            if outer_boundary is not None:
                paths.append(_with_kuka_surface_orientation(outer_boundary, self._outer_boundary_tool_normals_for_layer(layer_index)))
                profiles.append(_profile_for_deposition_segments(
                    outer_boundary,
                    [True] * (len(outer_boundary) - 1),
                    bead_area_mm2=bead_area,
                    e_volume_per_unit_mm3=e_volume,
                ))
                roles.append("conformal_outer_boundary")
            for role, points_xyz, normals_xyz in self._auxiliary_paths_for_layer(layer_index):
                paths.append(_with_kuka_surface_orientation(points_xyz, normals_xyz))
                profiles.append(_profile_for_deposition_segments(
                    points_xyz,
                    [True] * (len(points_xyz) - 1),
                    bead_area_mm2=bead_area,
                    e_volume_per_unit_mm3=e_volume,
                ))
                roles.append(role)
            material_paths.append(MaterialPaths(layer_index, material, paths, profiles))
            roles_by_layer[str(layer_index)] = roles
        bridge_meta = {
            **self.metadata,
            "material": material,
            "path_order": "perimeter and auxiliary deposition before continuous-course replacement",
            "trail_partition_status": "skipped_for_continuous_course_network_v1",
            "core_handoff": (
                "external_layer_paths_v1 XYZABC; tool orientation follows the "
                "interpolated surface normal using the calibrated legacy KUKA convention"
            ),
        }
        job_metadata: dict[str, object] = {
            "conformal_lattice_path_bridge": bridge_meta,
            "core_processing": {
                "source_e_profile_mode": "piecewise_preserve_v1",
                "zero_e_connector_semantics": "print_context_constant_e",
            },
            "path_roles": {material: roles_by_layer},
            # Roles remain an auditable operation classification.  The Core
            # boundary itself is now the MaterialPath identity, so every
            # authored source path stays one stroke even when it contains many
            # sampled chord points.
            "continuous_deposition_roles": {
                key: list(value)
                for key, value in _CONTINUOUS_DEPOSITION_ROLES_BY_MATERIAL.items()
            },
            "extrusion_compensation": {
                "format": "conformal_edge_volume_e_v1",
                "scope": "per-path cumulative E from actual 3-D arc length and explicit bead volume",
                "requires_xy_preservation": False,
                "replaces_legacy_arc_length_ratio": True,
            },
        }
        preview_line_width = extrusion_config.get("preview_line_width_mm")
        if isinstance(preview_line_width, (int, float)) and not isinstance(preview_line_width, bool):
            job_metadata["slicing"] = {"resolved_config": {"line_width": float(preview_line_width)}}
        return ExternalSourceJob(material_paths=material_paths, travel_paths=[], meta=job_metadata)

    def _tool_normals_for_layer(self, layer_index: int) -> np.ndarray:
        if self.layer_tool_normals_xyz is None:
            return self.node_normals_xyz
        return self.layer_tool_normals_xyz[layer_index]

    def _outer_boundary_tool_normals_for_layer(self, layer_index: int) -> np.ndarray:
        if self.outer_boundary_paths_xyz is None or self.outer_boundary_tool_normals_xyz is None:
            raise ValueError("outer boundary paths require matching per-layer tool normals")
        return self.outer_boundary_tool_normals_xyz[layer_index]

    def _auxiliary_paths_for_layer(self, layer_index: int) -> tuple[AuxiliaryLayerPath, ...]:
        if not self.auxiliary_deposition_paths_by_layer:
            return ()
        return self.auxiliary_deposition_paths_by_layer[layer_index]

    def _roles_for_layer(self, layer_index: int, expected_count: int) -> list[str]:
        roles = (["conformal_outer_boundary"] if self.outer_boundary_paths_xyz is not None else [])
        roles.extend(role for role, _points, _normals in self._auxiliary_paths_for_layer(layer_index))
        roles.extend(["conformal_honeycomb_macro_partition"] * (expected_count - len(roles)))
        if len(roles) != expected_count:
            raise ValueError("auxiliary deposition paths exceed the rendered layer path count")
        return roles


def build_conformal_lattice_path_graph(
    geometry: ConformalLatticeGeometry,
    extrusion: ExtrusionVolumeModel,
    *,
    layer_embedding: LayerEmbedding | None = None,
    node_normals_xyz: np.ndarray | None = None,
    wall_bead_count: int = 1,
    nominal_bead_width_mm: float = 2.0,
    config_metadata: Mapping[str, object] | None = None,
    outer_boundary_paths_xyz: np.ndarray | None = None,
    layer_tool_normals_xyz: np.ndarray | None = None,
    outer_boundary_tool_normals_xyz: np.ndarray | None = None,
    auxiliary_deposition_paths_by_layer: tuple[tuple[AuxiliaryLayerPath, ...], ...] | None = None,
) -> ConformalLatticePathGraph:
    """Turn verified structural edges into a deterministic, un-routed graph.

    The geometry's parent/segment IDs are encoded into 64-bit edge IDs.  This
    makes an edge's identity independent of the in-memory row ordering while
    keeping the source edge provenance recoverable without a side lookup.
    """

    _validate_geometry(geometry)
    source_surface_sha256, solver_seed = _required_geometry_provenance(geometry)
    positions, embedding_mode = _layer_positions(geometry, layer_embedding)
    outer_boundary = _outer_boundary_paths(outer_boundary_paths_xyz, layer_count=len(positions))
    normals = _node_normals_for_paths(geometry, node_normals_xyz)
    layer_tool_normals = _layer_tool_normals(layer_tool_normals_xyz, normals, layer_count=len(positions))
    outer_boundary_tool_normals = _outer_boundary_tool_normals(
        outer_boundary_tool_normals_xyz,
        outer_boundary,
        layer_count=len(positions),
    )
    auxiliary_paths = _auxiliary_deposition_paths(
        auxiliary_deposition_paths_by_layer,
        layer_count=len(positions),
    )
    if not isinstance(wall_bead_count, int) or isinstance(wall_bead_count, bool) or wall_bead_count < 1:
        raise ValueError("wall_bead_count must be a positive integer")
    if not np.isfinite(nominal_bead_width_mm) or nominal_bead_width_mm <= 0.0:
        raise ValueError("nominal_bead_width_mm must be positive and finite")
    edge_ids, edge_nodes, parent_ids, segment_ids, source_faces = _stable_edges(geometry)
    starts = positions[:, edge_nodes[:, 0], :]
    ends = positions[:, edge_nodes[:, 1], :]
    lengths = np.linalg.norm(ends - starts, axis=2)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 1e-12):
        raise ValueError("validated structural edges must have finite non-zero 3-D length in every output layer")
    volume = lengths * float(extrusion.bead_cross_section_area_mm2)
    cumulative_e = np.stack(
        (np.zeros_like(volume), volume / float(extrusion.e_volume_per_unit_mm3)),
        axis=2,
    )
    layer_embedding_schedule: dict[str, object] | None = None
    if layer_embedding is not None:
        alpha_vals = layer_embedding.report.get("alpha_by_layer")
        base_z_vals = layer_embedding.report.get("base_z_by_layer_mm")
        if isinstance(alpha_vals, list) and isinstance(base_z_vals, list):
            layer_embedding_schedule = {
                "mode": layer_embedding.mode,
                "transition": layer_embedding.report.get("transition"),
                "alpha_by_layer": list(alpha_vals),
                "base_z_by_layer_mm": list(base_z_vals),
            }
    config = {
        "layer_embedding_mode": embedding_mode,
        "layer_embedding_schedule": layer_embedding_schedule,
        "extrusion": extrusion.metadata(),
        "additional": dict(config_metadata or {}),
    }
    metadata = {
        "format": "conformal_lattice_path_graph_v1",
        "source_surface_sha256": source_surface_sha256,
        "geometry_format": geometry.metadata.get("format"),
        "geometry_config_sha256": geometry.metadata.get("config_sha256"),
        "random_seed": solver_seed,
        "solver_seed": solver_seed,
        "config": config,
        "config_sha256": canonical_json_sha256(config),
        "quality": {
            "zero_length_edge_count": 0,
            "minimum_edge_length_mm": float(np.min(lengths)),
            "maximum_edge_length_mm": float(np.max(lengths)),
            "all_structural_edges_are_two_points": True,
            "edge_identity_unique": True,
        },
    }
    report = {
        "layer_count": int(len(positions)),
        "node_count": int(len(geometry.lattice_nodes_xyz)),
        "edge_count_per_layer": int(len(edge_ids)),
        "total_deposited_volume_mm3": float(np.sum(volume)),
        "trail_partition_status": "planned_when_adapted_to_external_source_job",
        "legacy_surface_mapper_used": False,
        "legacy_honeycomb_pathing_used": False,
    }
    return ConformalLatticePathGraph(
        node_ids=_readonly(np.arange(len(geometry.lattice_nodes_xyz), dtype=np.int64)),
        edge_ids=_readonly(edge_ids),
        edge_node_ids=_readonly(edge_nodes),
        edge_parent_id=_readonly(parent_ids),
        edge_segment_id=_readonly(segment_ids),
        edge_source_triangle_id=_readonly(source_faces),
        layer_node_positions_xyz=_readonly(positions),
        edge_length_mm=_readonly(lengths),
        deposited_volume_mm3=_readonly(volume),
        cumulative_extrusion_e=_readonly(cumulative_e),
        node_normals_xyz=_readonly(normals),
        wall_bead_count=wall_bead_count,
        nominal_bead_width_mm=float(nominal_bead_width_mm),
        report=report,
        metadata=metadata,
        outer_boundary_paths_xyz=outer_boundary,
        layer_tool_normals_xyz=layer_tool_normals,
        outer_boundary_tool_normals_xyz=outer_boundary_tool_normals,
        auxiliary_deposition_paths_by_layer=auxiliary_paths,
    )


def build_analytic_base_path_graph(
    extrusion: ExtrusionVolumeModel,
    *,
    layer_embedding: LayerEmbedding,
    source_surface_sha256: str,
    solver_seed: int,
    wall_bead_count: int = 1,
    nominal_bead_width_mm: float = 2.0,
    config_metadata: Mapping[str, object] | None = None,
    outer_boundary_paths_xyz: np.ndarray | None = None,
    outer_boundary_tool_normals_xyz: np.ndarray | None = None,
) -> ConformalLatticePathGraph:
    """Lightweight analytic path graph for production continuous-course exports.

    Builds the exact same perimeter geometry, surface normals, layer schedule,
    and provenance metadata consumed by ``to_external_base_source_job`` without
    solving legacy structural LSCM / RoSy-6 / phase / hex-mesh stages that are
    immediately discarded by continuous-course replacement.
    """
    layer_count = int(len(layer_embedding.node_positions_xyz))
    if layer_count < 1:
        raise ValueError("analytic base path graph requires at least one layer")
    if not isinstance(wall_bead_count, int) or isinstance(wall_bead_count, bool) or wall_bead_count < 1:
        raise ValueError("wall_bead_count must be a positive integer")
    if not np.isfinite(nominal_bead_width_mm) or nominal_bead_width_mm <= 0.0:
        raise ValueError("nominal_bead_width_mm must be positive and finite")
    outer_boundary = _outer_boundary_paths(outer_boundary_paths_xyz, layer_count=layer_count)
    outer_boundary_tool_normals = _outer_boundary_tool_normals(
        outer_boundary_tool_normals_xyz,
        outer_boundary,
        layer_count=layer_count,
    )
    layer_embedding_schedule: dict[str, object] | None = None
    alpha_vals = layer_embedding.report.get("alpha_by_layer")
    base_z_vals = layer_embedding.report.get("base_z_by_layer_mm")
    if isinstance(alpha_vals, list) and isinstance(base_z_vals, list):
        layer_embedding_schedule = {
            "mode": layer_embedding.mode,
            "transition": layer_embedding.report.get("transition"),
            "alpha_by_layer": list(alpha_vals),
            "base_z_by_layer_mm": list(base_z_vals),
        }
    config = {
        "layer_embedding_mode": layer_embedding.mode,
        "layer_embedding_schedule": layer_embedding_schedule,
        "extrusion": extrusion.metadata(),
        "additional": dict(config_metadata or {}),
    }
    metadata = {
        "format": "conformal_lattice_path_graph_v1",
        "source_surface_sha256": str(source_surface_sha256),
        "geometry_format": "analytic_continuous_course_v1",
        "geometry_config_sha256": canonical_json_sha256(config),
        "random_seed": int(solver_seed),
        "solver_seed": int(solver_seed),
        "config": config,
        "config_sha256": canonical_json_sha256(config),
        "quality": {
            "zero_length_edge_count": 0,
            "all_structural_edges_are_two_points": True,
            "edge_identity_unique": True,
        },
    }
    report = {
        "layer_count": layer_count,
        "node_count": 0,
        "edge_count_per_layer": 0,
        "total_deposited_volume_mm3": 0.0,
        "trail_partition_status": "skipped_for_continuous_course_network_v1",
        "legacy_surface_mapper_used": False,
        "legacy_honeycomb_pathing_used": False,
    }
    empty_i64 = _readonly(np.empty(0, dtype=np.int64))
    empty_f64_2d = _readonly(np.empty((layer_count, 0), dtype=np.float64))
    return ConformalLatticePathGraph(
        node_ids=empty_i64,
        edge_ids=_readonly(np.empty(0, dtype=np.uint64)),
        edge_node_ids=_readonly(np.empty((0, 2), dtype=np.int64)),
        edge_parent_id=empty_i64,
        edge_segment_id=empty_i64,
        edge_source_triangle_id=empty_i64,
        layer_node_positions_xyz=_readonly(np.empty((layer_count, 0, 3), dtype=np.float64)),
        edge_length_mm=empty_f64_2d,
        deposited_volume_mm3=empty_f64_2d,
        cumulative_extrusion_e=_readonly(np.empty((layer_count, 0, 2), dtype=np.float64)),
        node_normals_xyz=_readonly(np.empty((0, 3), dtype=np.float64)),
        wall_bead_count=wall_bead_count,
        nominal_bead_width_mm=float(nominal_bead_width_mm),
        report=report,
        metadata=metadata,
        outer_boundary_paths_xyz=outer_boundary,
        layer_tool_normals_xyz=None,
        outer_boundary_tool_normals_xyz=outer_boundary_tool_normals,
        auxiliary_deposition_paths_by_layer=None,
    )


def write_conformal_lattice_external_npz(
    graph: ConformalLatticePathGraph,
    output_path: str | Path,
    *,
    material: Literal["R", "F"] = "R",
) -> Path:
    """Write an ``external_layer_paths_v1`` source NPZ from a path graph."""

    destination = Path(output_path)
    job = graph.to_external_source_job(material=material)
    write_external_source_npz(job, destination)
    return destination


def _validate_geometry(geometry: ConformalLatticeGeometry) -> None:
    edge_count = len(geometry.lattice_edges)
    if edge_count == 0:
        raise ValueError("path bridge requires at least one validated structural edge")
    if geometry.lattice_edges.shape != (edge_count, 2):
        raise ValueError("lattice_edges must have shape (edge_count, 2)")
    for name, values in (
        ("lattice_edge_parent_id", geometry.lattice_edge_parent_id),
        ("lattice_edge_segment_id", geometry.lattice_edge_segment_id),
        ("lattice_edge_source_triangle_id", geometry.lattice_edge_source_triangle_id),
    ):
        if np.asarray(values).shape != (edge_count,):
            raise ValueError(f"{name} must contain one value per lattice edge")
    if not np.all((geometry.lattice_edges >= 0) & (geometry.lattice_edges < len(geometry.lattice_nodes_xyz))):
        raise ValueError("lattice edge nodes are outside the lattice node table")


def _required_geometry_provenance(geometry: ConformalLatticeGeometry) -> tuple[str, int]:
    source_surface_sha256 = geometry.metadata.get("source_surface_sha256")
    solver_seed = geometry.metadata.get("random_seed")
    if not isinstance(source_surface_sha256, str) or len(source_surface_sha256) != 64:
        raise ValueError("path bridge requires the geometry source_surface_sha256 provenance")
    if not isinstance(solver_seed, int) or isinstance(solver_seed, bool) or solver_seed < 0:
        raise ValueError("path bridge requires the geometry non-negative random_seed provenance")
    return source_surface_sha256, solver_seed


def _layer_positions(
    geometry: ConformalLatticeGeometry,
    layer_embedding: LayerEmbedding | None,
) -> tuple[np.ndarray, str]:
    if layer_embedding is None:
        return np.asarray(geometry.lattice_nodes_xyz, dtype=np.float64)[None, :, :], "surface_geometry_only"
    positions = np.asarray(layer_embedding.node_positions_xyz, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[1:] != geometry.lattice_nodes_xyz.shape or not np.all(np.isfinite(positions)):
        raise ValueError("layer embedding positions must be finite and match geometry lattice nodes")
    if not np.array_equal(layer_embedding.lattice_edges, geometry.lattice_edges):
        raise ValueError("layer embedding must preserve the exact validated lattice edge topology")
    return positions, layer_embedding.mode


def _outer_boundary_paths(value: np.ndarray | None, *, layer_count: int) -> np.ndarray | None:
    if value is None:
        return None
    paths = np.asarray(value, dtype=np.float64)
    if paths.ndim != 3 or paths.shape[0] != layer_count or paths.shape[1] < 4 or paths.shape[2] != 3:
        raise ValueError("outer_boundary_paths_xyz must contain one closed XYZ path with at least three sides per layer")
    if not np.all(np.isfinite(paths)):
        raise ValueError("outer_boundary_paths_xyz must be finite")
    if not np.allclose(paths[:, 0], paths[:, -1], rtol=0.0, atol=1e-9):
        raise ValueError("each outer_boundary_paths_xyz path must be closed")
    return _readonly(np.array(paths, copy=True))


def _layer_tool_normals(value: np.ndarray | None, fallback: np.ndarray, *, layer_count: int) -> np.ndarray:
    normals = np.broadcast_to(fallback[None, :, :], (layer_count, *fallback.shape)) if value is None else np.asarray(value, dtype=np.float64)
    if normals.shape != (layer_count, *fallback.shape) or not np.all(np.isfinite(normals)):
        raise ValueError("layer_tool_normals_xyz must match every layer and lattice node")
    lengths = np.linalg.norm(normals, axis=2)
    if np.any(lengths <= 1e-12):
        raise ValueError("layer_tool_normals_xyz contains a zero-length normal")
    return _readonly(normals / lengths[:, :, None])


def _outer_boundary_tool_normals(
    value: np.ndarray | None,
    paths: np.ndarray | None,
    *,
    layer_count: int,
) -> np.ndarray | None:
    if paths is None:
        if value is not None:
            raise ValueError("outer_boundary_tool_normals_xyz requires outer_boundary_paths_xyz")
        return None
    if value is None:
        raise ValueError("outer_boundary_paths_xyz requires outer_boundary_tool_normals_xyz")
    normals = np.asarray(value, dtype=np.float64)
    if normals.shape != paths.shape or normals.shape[0] != layer_count or not np.all(np.isfinite(normals)):
        raise ValueError("outer_boundary_tool_normals_xyz must match outer_boundary_paths_xyz")
    lengths = np.linalg.norm(normals, axis=2)
    if np.any(lengths <= 1e-12):
        raise ValueError("outer_boundary_tool_normals_xyz contains a zero-length normal")
    return _readonly(normals / lengths[:, :, None])


def _auxiliary_deposition_paths(
    value: tuple[tuple[AuxiliaryLayerPath, ...], ...] | None,
    *,
    layer_count: int,
) -> tuple[tuple[AuxiliaryLayerPath, ...], ...]:
    """Validate path additions that use the same conformal XYZABC/E bridge."""

    if value is None:
        return ()
    if len(value) != layer_count:
        raise ValueError("auxiliary_deposition_paths_by_layer must contain one group per layer")
    result: list[tuple[AuxiliaryLayerPath, ...]] = []
    for paths in value:
        validated: list[AuxiliaryLayerPath] = []
        for role, points, normals in paths:
            if not isinstance(role, str) or not role.startswith("conformal_"):
                raise ValueError("auxiliary deposition path role must be a conformal_* string")
            xyz = np.asarray(points, dtype=np.float64)
            normal = np.asarray(normals, dtype=np.float64)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.all(np.isfinite(xyz)):
                raise ValueError("auxiliary deposition path must be a finite Nx3 array with at least two points")
            if normal.shape != xyz.shape or not np.all(np.isfinite(normal)):
                raise ValueError("auxiliary deposition path normals must match the XYZ points")
            normal_length = np.linalg.norm(normal, axis=1)
            if np.any(normal_length <= 1e-12):
                raise ValueError("auxiliary deposition path normals must be non-zero")
            if np.any(np.linalg.norm(np.diff(xyz, axis=0), axis=1) <= 1e-12):
                raise ValueError("auxiliary deposition path cannot contain zero-length segments")
            validated.append((role, _readonly(np.array(xyz, copy=True)), _readonly(normal / normal_length[:, None])))
        result.append(tuple(validated))
    return tuple(result)


def _node_normals_for_paths(
    geometry: ConformalLatticeGeometry,
    supplied: np.ndarray | None,
) -> np.ndarray:
    """Use explicit surface normals for lateral multi-bead lane offsets."""

    if supplied is None:
        # Geometry-only callers retain a deterministic, horizontal fallback.
        normals = np.zeros_like(geometry.lattice_nodes_xyz, dtype=np.float64)
        normals[:, 2] = 1.0
    else:
        normals = np.asarray(supplied, dtype=np.float64)
    if normals.shape != geometry.lattice_nodes_xyz.shape or not np.all(np.isfinite(normals)):
        raise ValueError("node_normals_xyz must be finite and match lattice node positions")
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("node_normals_xyz contains a zero-length normal")
    return normals / lengths[:, None]


def _stable_edges(
    geometry: ConformalLatticeGeometry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    parent = np.asarray(geometry.lattice_edge_parent_id, dtype=np.int64)
    segment = np.asarray(geometry.lattice_edge_segment_id, dtype=np.int64)
    if np.any(parent < 0) or np.any(parent > _EDGE_ID_COMPONENT_MAX) or np.any(segment < 0) or np.any(segment > _EDGE_ID_COMPONENT_MAX):
        raise ValueError("edge parent and segment IDs must fit the stable 32-bit ID components")
    edge_ids = (parent << _EDGE_ID_BITS) | segment
    if len(np.unique(edge_ids)) != len(edge_ids):
        raise ValueError("geometry contains duplicate parent/segment stable edge IDs")
    raw_nodes = np.asarray(geometry.lattice_edges, dtype=np.int64)
    nodes = np.sort(raw_nodes, axis=1)
    faces = np.asarray(geometry.lattice_edge_source_triangle_id, dtype=np.int64)
    order = np.argsort(edge_ids, kind="stable")
    return edge_ids[order], nodes[order], parent[order], segment[order], faces[order]


@dataclass(frozen=True, slots=True)
class _MacroPartitionTopology:
    macro_node_paths: tuple[tuple[tuple[int, ...], tuple[bool, ...]], ...]
    travel_node_paths: tuple[tuple[int, ...], ...]
    minimum_trail_count: int
    structural_edge_count: int


def _plan_macro_partition_topology(
    edge_nodes: np.ndarray,
    reference_positions: np.ndarray,
) -> _MacroPartitionTopology:
    """Plan a layer-invariant exact edge-once cover on stable node IDs."""

    graph_edges = [
        _Edge((float(first), 0.0), (float(second), 0.0), float(np.linalg.norm(reference_positions[first] - reference_positions[second])))
        for first, second in np.asarray(edge_nodes, dtype=np.int64)
    ]
    trails = [
        [int(round(node[0])) for node in trail]
        for trail in _minimum_trail_cover(graph_edges)
    ]
    adjacency = _node_adjacency(edge_nodes, reference_positions)
    components = _trails_by_graph_component(trails, adjacency)
    macro_node_paths: list[tuple[list[int], list[bool]]] = []
    travel_node_paths: list[list[int]] = []
    previous_end: int | None = None
    for component in components:
        node_path, deposited = _join_component_trails(component, adjacency, reference_positions)
        if previous_end is not None:
            # Separate components have no structural-edge route.  Preserve the
            # old macro-partition meaning with an explicit zero-E T motion.
            travel_node_paths.append([previous_end, node_path[0]])
        macro_node_paths.append((node_path, deposited))
        previous_end = node_path[-1]

    return _MacroPartitionTopology(
        macro_node_paths=tuple((tuple(nodes), tuple(deposited)) for nodes, deposited in macro_node_paths),
        travel_node_paths=tuple(tuple(nodes) for nodes in travel_node_paths),
        minimum_trail_count=len(trails),
        structural_edge_count=len(edge_nodes),
    )


def _render_layer_macro_partitions(
    topology: _MacroPartitionTopology,
    positions: np.ndarray,
    normals: np.ndarray,
    tool_normals: np.ndarray,
    *,
    bead_count: int,
    bead_width_mm: float,
    bead_area_mm2: float,
    e_volume_per_unit_mm3: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, object]]:
    """Render the already planned structural node paths at one layer."""

    paths: list[np.ndarray] = []
    profiles: list[np.ndarray] = []
    lane_offsets = [
        (lane - (bead_count - 1) / 2.0) * bead_width_mm
        for lane in range(bead_count)
    ]
    for nodes, deposited in topology.macro_node_paths:
        for offset in lane_offsets:
            lane_points = _offset_lane_points(list(nodes), positions, normals, offset)
            paths.append(_with_kuka_surface_orientation(lane_points, tool_normals[np.asarray(nodes, dtype=np.int64)]))
            profiles.append(
                _profile_for_deposition_segments(
                    lane_points,
                    deposited,
                    bead_area_mm2=bead_area_mm2,
                    e_volume_per_unit_mm3=e_volume_per_unit_mm3,
                )
            )
    travels = [
        _with_kuka_surface_orientation(
            positions[np.asarray(nodes, dtype=np.int64)],
            tool_normals[np.asarray(nodes, dtype=np.int64)],
        )
        for nodes in topology.travel_node_paths
    ]
    return paths, profiles, travels, {
        "strategy": "minimum_non_repeating_trail_cover_with_existing_edge_zero_e_connectors",
        "structural_edge_count": int(topology.structural_edge_count),
        "minimum_non_repeating_trail_count": int(topology.minimum_trail_count),
        "macro_partition_count": int(len(topology.macro_node_paths)),
        "intra_partition_zero_e_connector_count": int(max(0, topology.minimum_trail_count - len(topology.macro_node_paths))),
        "inter_partition_travel_count": int(len(topology.travel_node_paths)),
        "wall_bead_count": int(bead_count),
        "bead_lane_offsets_mm": lane_offsets,
        "structural_edge_deposition": "each edge is deposited once per 2 mm bead lane; graph-route connector segments keep E unchanged",
    }


def _node_adjacency(edge_nodes: np.ndarray, positions: np.ndarray) -> dict[int, list[tuple[int, float]]]:
    adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for first, second in np.asarray(edge_nodes, dtype=np.int64):
        length = float(np.linalg.norm(positions[first] - positions[second]))
        adjacency[int(first)].append((int(second), length))
        adjacency[int(second)].append((int(first), length))
    for entries in adjacency.values():
        entries.sort(key=lambda item: item[0])
    return adjacency


def _trails_by_graph_component(
    trails: list[list[int]], adjacency: dict[int, list[tuple[int, float]]]
) -> list[list[list[int]]]:
    component_for_node: dict[int, int] = {}
    component_id = 0
    for start in sorted(adjacency):
        if start in component_for_node:
            continue
        component_for_node[start] = component_id
        pending = [start]
        while pending:
            node = pending.pop()
            for other, _length in adjacency[node]:
                if other not in component_for_node:
                    component_for_node[other] = component_id
                    pending.append(other)
        component_id += 1
    grouped: dict[int, list[list[int]]] = {}
    for trail in trails:
        component = component_for_node.get(trail[0])
        if component is None or any(component_for_node.get(node) != component for node in trail):
            raise ValueError("trail contains a node outside the structural graph component")
        grouped.setdefault(component, []).append(trail)
    return [grouped[index] for index in sorted(grouped)]


def _join_component_trails(
    trails: list[list[int]],
    adjacency: dict[int, list[tuple[int, float]]],
    reference_positions: np.ndarray,
) -> tuple[list[int], list[bool]]:
    """Join the exact cover with one shortest structural connector per trail."""

    remaining = [list(trail) for trail in trails]
    current = min(remaining, key=lambda trail: (min(trail[0], trail[-1]), tuple(trail)))
    if current[-1] < current[0]:
        current.reverse()
    remaining.remove(current)
    nodes = list(current)
    deposited = [True] * (len(current) - 1)
    while remaining:
        choices: list[tuple[float, tuple[int, ...], int, list[int]]] = []
        for index, trail in enumerate(remaining):
            for oriented in (trail, list(reversed(trail))):
                distance = float(np.linalg.norm(reference_positions[nodes[-1]] - reference_positions[oriented[0]]))
                choices.append((distance, tuple(oriented), index, oriented))
        if not choices:
            raise ValueError("connected conformal lattice trails have no existing-edge connector")
        _distance, _tie, index, trail = min(choices, key=lambda item: item[:2])
        connector = _shortest_node_route(nodes[-1], trail[0], adjacency)
        if connector is None:
            raise ValueError("connected conformal lattice trails have no existing-edge connector")
        nodes.extend(connector[1:])
        deposited.extend([False] * (len(connector) - 1))
        nodes.extend(trail[1:])
        deposited.extend([True] * (len(trail) - 1))
        remaining.pop(index)
    return nodes, deposited


def _shortest_node_route(
    source: int, target: int, adjacency: dict[int, list[tuple[int, float]]]
) -> list[int] | None:
    queue: list[tuple[float, int]] = [(0.0, source)]
    distances = {source: 0.0}
    previous: dict[int, int] = {}
    while queue:
        cost, node = heapq.heappop(queue)
        if cost > distances[node] + 1e-12:
            continue
        if node == target:
            route = [node]
            while route[-1] != source:
                route.append(previous[route[-1]])
            return list(reversed(route))
        for other, length in adjacency.get(node, []):
            proposal = cost + length
            if proposal + 1e-12 < distances.get(other, float("inf")):
                distances[other] = proposal
                previous[other] = node
                heapq.heappush(queue, (proposal, other))
    return None


def _node_route_length(route: list[int], adjacency: dict[int, list[tuple[int, float]]]) -> float:
    lengths = {(node, other): length for node, entries in adjacency.items() for other, length in entries}
    return sum(lengths[(first, second)] for first, second in zip(route, route[1:]))


def _offset_lane_points(nodes: list[int], positions: np.ndarray, normals: np.ndarray, offset_mm: float) -> np.ndarray:
    raw = positions[np.asarray(nodes, dtype=np.int64)]
    if abs(offset_mm) <= 1e-12:
        return raw.copy()
    result = np.empty_like(raw)
    for index, (node, point) in enumerate(zip(nodes, raw)):
        before = raw[max(0, index - 1)]
        after = raw[min(len(raw) - 1, index + 1)]
        tangent = after - before
        tangent_length = float(np.linalg.norm(tangent))
        lateral = np.cross(normals[node], tangent / tangent_length) if tangent_length > 1e-12 else np.zeros(3)
        lateral_length = float(np.linalg.norm(lateral))
        result[index] = point if lateral_length <= 1e-12 else point + offset_mm * lateral / lateral_length
    return result


def _profile_for_deposition_segments(
    points: np.ndarray,
    deposited: list[bool],
    *,
    bead_area_mm2: float,
    e_volume_per_unit_mm3: float,
) -> np.ndarray:
    if len(deposited) != len(points) - 1:
        raise ValueError("deposition flags must align with planned macro path segments")
    lengths = np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1)
    increments = np.where(np.asarray(deposited, dtype=bool), lengths * bead_area_mm2 / e_volume_per_unit_mm3, 0.0)
    return np.concatenate(([0.0], np.cumsum(increments)))


def _with_kuka_surface_orientation(points_xyz: np.ndarray, upward_normals_xyz: np.ndarray) -> np.ndarray:
    """Attach the legacy-calibrated KUKA ABC pose to each XYZ path point."""

    points = np.asarray(points_xyz, dtype=np.float64)
    normals = np.asarray(upward_normals_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape:
        raise ValueError("surface orientation requires matching Nx3 points and normals")
    # Reuse the established mapper convention rather than introducing a second
    # interpretation of the robot's calibrated flat pose.
    from ..surface_mapper.orientation import kuka_abc_for_surface

    safe_normals = np.array(normals, copy=True)
    safe_normals[safe_normals[:, 2] < 0.0] *= -1.0
    if np.any(np.abs(safe_normals[:, 2]) <= 1e-9):
        raise ValueError("surface normal is too close to horizontal for the KUKA height-field ABC convention")
    dz_dx = -safe_normals[:, 0] / safe_normals[:, 2]
    dz_dy = -safe_normals[:, 1] / safe_normals[:, 2]
    a, b, c = kuka_abc_for_surface(dz_dx, dz_dy)
    return np.column_stack((points, a, b, c))


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value)
    result.setflags(write=False)
    return result
