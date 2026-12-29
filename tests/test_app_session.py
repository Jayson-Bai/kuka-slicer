from __future__ import annotations

from pathlib import Path

import pytest

from kuka_slicer import app_session
from kuka_slicer.ui_server import _index_html


class _Process:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = False
        self.waited = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_app_session_stops_server_when_browser_window_exits(monkeypatch, tmp_path: Path) -> None:
    server = _Process()
    browser = _Process()
    profile = tmp_path / "isolated-browser-profile"
    profile.mkdir()
    monkeypatch.setattr(app_session.subprocess, "Popen", lambda *args, **kwargs: server)
    monkeypatch.setattr(app_session, "_wait_for_port", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_session, "_launch_browser_app", lambda *args, **kwargs: (browser, profile))

    assert app_session.run_app_session("surface-preview") == 0

    assert browser.waited
    assert server.terminated
    assert not profile.exists()


def test_app_session_rejects_unknown_tool() -> None:
    with pytest.raises(ValueError, match="unsupported local tool"):
        app_session.run_app_session("unknown")


def test_app_session_uses_a_fresh_port_for_each_server(monkeypatch, tmp_path: Path) -> None:
    server = _Process()
    browser = _Process()
    profile = tmp_path / "isolated-browser-profile"
    profile.mkdir()
    launched = []

    def fake_popen(command, **kwargs):
        launched.append(command)
        return server

    monkeypatch.setattr(app_session.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(app_session, "_find_available_port", lambda: 43210)
    monkeypatch.setattr(app_session, "_wait_for_port", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_session, "_launch_browser_app", lambda *args, **kwargs: (browser, profile))

    assert app_session.run_app_session("ui") == 0

    assert "43210" in launched[0]


def test_server_process_requests_windows_job_breakaway(monkeypatch) -> None:
    server = _Process()
    calls: list[dict[str, object]] = []

    def fake_popen(_command, **kwargs):
        calls.append(kwargs)
        return server

    monkeypatch.setattr(app_session.sys, "platform", "win32")
    monkeypatch.setattr(
        app_session.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000, raising=False
    )
    monkeypatch.setattr(app_session.subprocess, "Popen", fake_popen)

    assert app_session._launch_server_process(["python", "-m", "kuka_slicer"]) is server
    assert calls == [{"creationflags": 0x01000000, "cwd": app_session._PROJECT_ROOT}]


def test_server_process_uses_cim_when_job_rejects_breakaway(monkeypatch) -> None:
    server = _Process()
    calls: list[dict[str, object]] = []

    def fake_popen(_command, **kwargs):
        calls.append(kwargs)
        error = OSError("breakaway denied")
        error.winerror = 5
        raise error

    monkeypatch.setattr(app_session.sys, "platform", "win32")
    monkeypatch.setattr(
        app_session.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000, raising=False
    )
    monkeypatch.setattr(app_session.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        app_session,
        "_launch_server_process_via_cim",
        lambda _command: server,
    )

    assert app_session._launch_server_process(["python", "-m", "kuka_slicer"]) is server
    assert calls == [{"creationflags": 0x01000000, "cwd": app_session._PROJECT_ROOT}]


def test_server_process_uses_cim_when_breakaway_child_remains_in_job(monkeypatch) -> None:
    server = _Process()
    detached = _Process()
    monkeypatch.setattr(app_session.sys, "platform", "win32")
    monkeypatch.setattr(
        app_session.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000, raising=False
    )
    monkeypatch.setattr(app_session.subprocess, "Popen", lambda *_args, **_kwargs: server)
    monkeypatch.setattr(app_session, "_windows_process_is_in_job", lambda _pid: True)
    monkeypatch.setattr(app_session, "_launch_server_process_via_cim", lambda _command: detached)

    assert app_session._launch_server_process(["python", "-m", "kuka_slicer"]) is detached
    assert server.terminated


def test_direct_server_command_bypasses_windows_venv_launcher(monkeypatch, tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    launcher = venv / "Scripts" / "pythonw.exe"
    base = tmp_path / "base" / "pythonw.exe"
    site_packages = venv / "Lib" / "site-packages"
    monkeypatch.setattr(app_session.sys, "platform", "win32")
    monkeypatch.setattr(app_session.sys, "executable", str(launcher))
    monkeypatch.setattr(app_session.sys, "_base_executable", str(base), raising=False)
    monkeypatch.setattr(app_session.sys, "prefix", str(venv))
    monkeypatch.setattr(app_session.sys, "path", [str(site_packages), str(tmp_path / "other")])

    command = app_session._direct_server_command(
        [str(launcher), "-m", "kuka_slicer", "ui", "--port", "1234"]
    )

    assert command[:2] == [str(base.resolve()), "-c"]
    assert repr(str(site_packages)) in command[2]
    assert command[3:] == ["ui", "--port", "1234"]


def test_app_session_prefers_google_chrome_over_edge(monkeypatch, tmp_path: Path) -> None:
    chrome = tmp_path / "Google" / "Chrome" / "Application" / "chrome.exe"
    edge = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    chrome.parent.mkdir(parents=True)
    edge.parent.mkdir(parents=True)
    chrome.touch()
    edge.touch()
    monkeypatch.delenv("KUKA_SLICER_BROWSER", raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.setattr(app_session.sys, "platform", "win32")

    assert app_session._find_browser() == chrome


def test_main_ui_exposes_surface_tool_launchers() -> None:
    html = _index_html()

    assert 'id="surfacePreviewButton"' in html
    assert 'id="surfaceMapperButton"' not in html
    assert "surfaceToolButtons['surface-preview'].addEventListener" in html
    assert "surfaceToolButtons['surface-map'].addEventListener" not in html
    assert "/launch-tool?tool=" in html


@pytest.mark.skipif(app_session.sys.platform != "win32", reason="Windows process tree cleanup test")
def test_stop_process_terminates_child_worker_tree_on_windows() -> None:
    import ctypes
    import subprocess
    import sys

    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                "print(child.pid, flush=True); "
                "time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    child_pid = 0
    try:
        assert parent.stdout is not None
        line = parent.stdout.readline().strip()
        child_pid = int(line)
        assert child_pid > 0

        app_session._stop_process(parent)
        assert parent.poll() is not None

        # Verify the spawned child process also exited cleanly (no orphan).
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        SYNCHRONIZE = 0x00100000
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, child_pid)
        if handle:
            try:
                wait_rc = int(kernel32.WaitForSingleObject(handle, 5000))
                assert wait_rc == 0  # WAIT_OBJECT_0
            finally:
                kernel32.CloseHandle(handle)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child_pid > 0:
            subprocess.run(
                ["taskkill", "/PID", str(child_pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def test_cim_launch_uses_create_no_window_and_hidden_startup_info(monkeypatch) -> None:
    import base64
    import types

    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["kwargs"] = dict(kwargs)
        return types.SimpleNamespace(stdout="4321\n", stderr="", returncode=0)

    class _FakeDetached:
        def __init__(self, pid: int, command: list[str]) -> None:
            self.pid = pid
            self.command = command

    monkeypatch.setattr(app_session.sys, "platform", "win32")
    monkeypatch.setattr(app_session.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(app_session.subprocess, "run", fake_run)
    monkeypatch.setattr(app_session, "_WindowsDetachedProcess", _FakeDetached)

    detached = app_session._launch_server_process_via_cim(["pythonw.exe", "-m", "kuka_slicer", "ui"])
    assert detached.pid == 4321
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["creationflags"] == 0x08000000
    assert kwargs["errors"] == "replace"
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    enc_idx = cmd.index("-EncodedCommand") + 1
    decoded_script = base64.b64decode(cmd[enc_idx]).decode("utf-16-le")
    assert "$ProgressPreference='SilentlyContinue'" in decoded_script
    assert "Win32_ProcessStartup" in decoded_script
    assert "ShowWindow=[uint16]0" in decoded_script


def test_importing_conformal_and_ui_modules_spawns_no_subprocess() -> None:
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "events = []\n"
        "def _hook(ev, args):\n"
        "    if ev.startswith('subprocess.') or ev in ('os.system', 'os.spawn', 'os.startfile'):\n"
        "        events.append((ev, args))\n"
        "sys.addaudithook(_hook)\n"
        "import kuka_slicer\n"
        "import kuka_slicer.conformal_lattice.dynamic_extrusion\n"
        "assert 'kuka_slicer.surface_preview.server' not in sys.modules\n"
        "import kuka_slicer.surface_preview.server\n"
        "import kuka_slicer.ui_server\n"
        "assert not events, f'unexpected subprocess events: {events}'\n"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=app_session._PROJECT_ROOT,
        capture_output=True,
        text=True,
        creationflags=creationflags,
        timeout=30.0,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
