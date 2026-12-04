from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from external_npz_preprocessor.converter import source_job_to_parsed_commands
from external_npz_preprocessor.process_params import ProcessParams
from external_npz_preprocessor.source_npz import LayerPaths, MaterialPath, SourceJob
from path_processing_core.npz_exporter import export_npz
from path_processing_core.parallel_npz_exporter import (
    _WORKER_NUMERIC_THREAD_ENVS,
    _request_full_execution_speed,
    _single_thread_worker_numeric_environment,
    export_npz_parallel_by_layer,
    shutdown_parallel_worker_pool,
)


def test_worker_execution_speed_request_is_a_noop_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(os, "name", "posix")

    assert _request_full_execution_speed() is False


def test_parallel_worker_numeric_environment_is_scoped(monkeypatch) -> None:
    for index, name in enumerate(_WORKER_NUMERIC_THREAD_ENVS):
        monkeypatch.setenv(name, str(index + 2))

    with _single_thread_worker_numeric_environment():
        assert {name: os.environ[name] for name in _WORKER_NUMERIC_THREAD_ENVS} == {
            name: "1" for name in _WORKER_NUMERIC_THREAD_ENVS
        }

    assert {name: os.environ[name] for name in _WORKER_NUMERIC_THREAD_ENVS} == {
        name: str(index + 2) for index, name in enumerate(_WORKER_NUMERIC_THREAD_ENVS)
    }


def _path(material: str, order: int, x: float, z: float) -> MaterialPath:
    return MaterialPath(
        material,
        order,
        np.asarray(
            [
                [x, 0.0, z, 0.0, 2.0, 0.0],
                [x + 1.0, 0.5, z + 0.1, 0.0, 2.5, 0.0],
                [x + 2.0, 0.0, z + 0.2, 0.0, 3.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )


def test_layer_parallel_export_is_byte_identical_to_serial_export(tmp_path: Path) -> None:
    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(index=0, resin_paths=[_path("R", 0, 0.0, 0.2)]),
            LayerPaths(
                index=1,
                resin_paths=[_path("R", 0, 3.0, 0.4)],
                fiber_paths=[_path("F", 0, 6.0, 0.5)],
            ),
            LayerPaths(
                index=2,
                resin_paths=[_path("R", 0, 9.0, 0.6)],
                fiber_paths=[_path("F", 0, 12.0, 0.7)],
            ),
        ],
    )
    params = ProcessParams(primeline_enabled=False)
    commands = source_job_to_parsed_commands(job, params)
    serial = tmp_path / "serial.npz"
    parallel = tmp_path / "parallel.npz"
    progress: list[float] = []
    kwargs = {
        "dt": 0.05,
        "chunk_size": 1_000_000,
        "default_feed_mm_s": params.travel_feed_mm_s,
        "density": 0,
        "enable_extrude_wait": True,
        "external_npz_cut_absolute_e": True,
        "cut_lift_mm": 1.0,
        "cut_travel_delay_s": 1.0,
    }

    export_npz(commands, str(serial), **kwargs)
    try:
        export_npz_parallel_by_layer(
            commands,
            str(parallel),
            max_workers=2,
            progress_callback=progress.append,
            reuse_workers=True,
            **kwargs,
        )
    finally:
        shutdown_parallel_worker_pool()

    assert progress[0] == 0.0
    assert serial.read_bytes() == parallel.read_bytes()
    assert serial.with_suffix(".offset.json").read_bytes() == parallel.with_suffix(
        ".offset.json"
    ).read_bytes()
    assert serial.with_suffix(".timing.json").read_bytes() == parallel.with_suffix(
        ".timing.json"
    ).read_bytes()


def test_persistent_worker_pool_reuses_larger_warmed_pool(monkeypatch) -> None:
    import path_processing_core.parallel_npz_exporter as pmod

    shutdown_parallel_worker_pool()
    created: list[int] = []

    class _DummyPool:
        def __init__(self, *, max_workers: int, **_kwargs) -> None:
            self.max_workers = max_workers
            self.shutdown_called = False
            created.append(max_workers)

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self.shutdown_called = True

    monkeypatch.setattr(pmod, "ProcessPoolExecutor", _DummyPool)
    try:
        pool3, created3 = pmod._persistent_worker_pool(3)
        pool2, created2 = pmod._persistent_worker_pool(2)
        assert created3 is True
        assert created2 is False
        assert pool2 is pool3
        assert created == [3]

        pool5, created5 = pmod._persistent_worker_pool(5)
        assert created5 is True
        assert pool5 is not pool3
        assert pool3.shutdown_called is True
        assert created == [3, 5]
    finally:
        shutdown_parallel_worker_pool()


def test_layer_parallel_export_with_coasting_and_fiber_cut_matches_serial_v3(
    tmp_path: Path,
) -> None:
    import json
    from path_processing_core.parallel_npz_exporter import (
        _boundary_context,
        _command_layers,
    )

    fiber_zigzag = MaterialPath(
        "F",
        0,
        np.asarray(
            [
                [0.0 + i * 2.0, 1.0 if i % 2 else 0.0, 0.5, 0.0, 0.0, 0.0]
                for i in range(12)
            ],
            dtype=np.float64,
        ),
    )
    resin_long = lambda z: MaterialPath(
        "R",
        0,
        np.asarray(
            [
                [0.0, 0.0, z, 0.0, 0.0, 0.0],
                [5.0, 0.0, z, 0.0, 0.0, 0.0],
                [10.0, 0.0, z, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    job = SourceJob(
        meta={},
        layers=[
            LayerPaths(index=0, resin_paths=[resin_long(0.2)], fiber_paths=[fiber_zigzag]),
            LayerPaths(index=1, resin_paths=[resin_long(0.5)], fiber_paths=[fiber_zigzag]),
            LayerPaths(index=2, resin_paths=[resin_long(0.8)]),
        ],
    )
    params = ProcessParams(primeline_enabled=False)
    commands = source_job_to_parsed_commands(job, params)

    # Confirm the boundary context of layer 0 anchors at the single final
    # FIBER_PRINT move before CUT rather than replaying the entire fiber zigzag.
    from path_processing_core.types import MoveCommand

    chunks = _command_layers(commands)
    assert len(chunks) == 3
    layer0_commands = chunks[0][3]
    layer0_fiber_moves = sum(
        1
        for cmd in layer0_commands
        if isinstance(cmd, MoveCommand) and cmd.subtype == "FIBER_PRINT"
    )
    assert layer0_fiber_moves == 11
    anchor, suffix = _boundary_context(layer0_commands)
    suffix_fiber_moves = sum(
        1
        for cmd in suffix
        if isinstance(cmd, MoveCommand) and cmd.subtype == "FIBER_PRINT"
    )
    assert suffix_fiber_moves == 1
    assert anchor > 0

    serial = tmp_path / "serial_coast.npz"
    parallel = tmp_path / "parallel_coast.npz"
    kwargs = {
        "dt": 0.02,
        "chunk_size": 1_000_000,
        "default_feed_mm_s": params.travel_feed_mm_s,
        "density": 0,
        "enable_extrude_wait": True,
        "external_npz_cut_absolute_e": True,
        "cut_lift_mm": 1.0,
        "cut_travel_delay_s": 0.5,
        "resin_coast_distance_mm": 1.2,
        "resin_layer_last_coast_distance_mm": 0.0,
    }

    export_npz(commands, str(serial), **kwargs)
    try:
        export_npz_parallel_by_layer(
            commands,
            str(parallel),
            max_workers=2,
            reuse_workers=False,
            **kwargs,
        )
    finally:
        shutdown_parallel_worker_pool()

    assert serial.read_bytes() == parallel.read_bytes()
    assert serial.with_suffix(".offset.json").read_bytes() == parallel.with_suffix(
        ".offset.json"
    ).read_bytes()
    assert serial.with_suffix(".timing.json").read_bytes() == parallel.with_suffix(
        ".timing.json"
    ).read_bytes()
    timing = json.loads(parallel.with_suffix(".timing.json").read_text(encoding="utf-8"))
    assert timing["version"] == 3
    assert timing["event_counts"]["cut"] >= 2
    assert timing["trajectory_time_breakdown_s"]["print"] > 0.0
    assert timing["trajectory_time_breakdown_s"]["cut"] > 0.0
