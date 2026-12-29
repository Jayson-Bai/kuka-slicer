"""Launch one local KUKA web tool for the lifetime of its browser window."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Protocol


_TOOLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "ui": ("ui", ("--output-dir", "outputs")),
    "surface-preview": ("surface-preview", ()),
    "surface-map": ("surface-map", ()),
}
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BREAKAWAY_FALLBACK_WINERRORS = {5, 87}
_REAL_POPEN = subprocess.Popen


class _ManagedProcess(Protocol):
    pid: int
    returncode: int | None

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...


class _WindowsDetachedProcess:
    """Small Popen-compatible handle for a process created by Win32 CIM."""

    _SYNCHRONIZE = 0x00100000
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _WAIT_OBJECT_0 = 0
    _WAIT_TIMEOUT = 258
    _INFINITE = 0xFFFFFFFF
    _STILL_ACTIVE = 259

    def __init__(self, pid: int, command: list[str]):
        import ctypes
        from ctypes import wintypes

        self.pid = int(pid)
        self.args = list(command)
        self.returncode: int | None = None
        self._ctypes = ctypes
        self._wintypes = wintypes
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._kernel32.WaitForSingleObject.restype = wintypes.DWORD
        self._kernel32.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        self._kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self._kernel32.TerminateProcess.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL
        access = (
            self._SYNCHRONIZE
            | self._PROCESS_TERMINATE
            | self._PROCESS_QUERY_LIMITED_INFORMATION
        )
        self._handle = self._kernel32.OpenProcess(access, False, self.pid)
        if not self._handle:
            raise OSError(
                ctypes.get_last_error(),
                f"cannot open detached server process {self.pid}",
            )

    def _read_returncode(self) -> int | None:
        code = self._wintypes.DWORD()
        if not self._kernel32.GetExitCodeProcess(self._handle, self._ctypes.byref(code)):
            raise OSError(self._ctypes.get_last_error(), "GetExitCodeProcess failed")
        if int(code.value) == self._STILL_ACTIVE:
            return None
        self.returncode = int(code.value)
        return self.returncode

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        result = int(self._kernel32.WaitForSingleObject(self._handle, 0))
        if result == self._WAIT_TIMEOUT:
            return None
        if result != self._WAIT_OBJECT_0:
            raise OSError(self._ctypes.get_last_error(), "WaitForSingleObject failed")
        return self._read_returncode()

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        milliseconds = (
            self._INFINITE
            if timeout is None
            else max(0, min(self._INFINITE - 1, int(float(timeout) * 1000)))
        )
        result = int(self._kernel32.WaitForSingleObject(self._handle, milliseconds))
        if result == self._WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(self.args, timeout)
        if result != self._WAIT_OBJECT_0:
            raise OSError(self._ctypes.get_last_error(), "WaitForSingleObject failed")
        return int(self._read_returncode() or 0)

    def terminate(self) -> None:
        if self.poll() is None and not self._kernel32.TerminateProcess(self._handle, 1):
            raise OSError(self._ctypes.get_last_error(), "TerminateProcess failed")

    def kill(self) -> None:
        self.terminate()

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._kernel32.CloseHandle(handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def spawn_app_session(tool: str) -> subprocess.Popen[bytes]:
    """Start a detached browser-bound session for one supported local tool."""

    if tool not in _TOOLS:
        raise ValueError(f"unsupported local tool: {tool}")
    return subprocess.Popen(
        [sys.executable, "-m", "kuka_slicer.app_session", tool],
        cwd=_PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def run_app_session(tool: str) -> int:
    """Run the server only while its dedicated browser app window is open."""

    command, extra_args = _tool_spec(tool)
    port = _find_available_port()
    server = _launch_server_process(
        [sys.executable, "-m", "kuka_slicer", command, "--host", "127.0.0.1", "--port", str(port), *extra_args]
    )
    profile_dir: Path | None = None
    try:
        _wait_for_port(port, server)
        browser, profile_dir = _launch_browser_app(f"http://127.0.0.1:{port}", tool)
        browser.wait()
        return 0
    finally:
        _stop_process(server)
        if profile_dir is not None:
            shutil.rmtree(profile_dir, ignore_errors=True)


def _launch_server_process(command: list[str]) -> _ManagedProcess:
    """Start the compute server outside a restrictive launcher Job when possible.

    Windows may attach a GUI-launched ``pythonw`` process tree to a Job Object
    with a CPU-rate cap.  The browser-bound supervisor remains in that Job,
    while the explicitly managed server breaks away so the project's own CPU
    and memory limits remain authoritative.  Locked-down Jobs reject the
    breakaway flag; Win32 CIM then creates the server through the WMI service,
    outside the launcher's Job, instead of silently retaining its CPU cap.
    """

    command = _direct_server_command(command)
    kwargs = {"cwd": _PROJECT_ROOT}
    breakaway_flag = (
        getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
        if sys.platform == "win32"
        else 0
    )
    if breakaway_flag:
        try:
            process = subprocess.Popen(
                command,
                creationflags=breakaway_flag,
                **kwargs,
            )
            in_job = _windows_process_is_in_job(getattr(process, "pid", None))
            if in_job is not True:
                return process
            _stop_process(process)
            return _launch_server_process_via_cim(command)
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _BREAKAWAY_FALLBACK_WINERRORS:
                raise
            return _launch_server_process_via_cim(command)
    return subprocess.Popen(command, **kwargs)


def _direct_server_command(command: list[str]) -> list[str]:
    """Avoid the Windows venv launcher reattaching the real server to a Job.

    A Windows virtual-environment ``pythonw.exe`` is a launcher process.  It
    can successfully break away while the base interpreter it subsequently
    starts is placed back in the desktop launcher's Job.  Run that base
    interpreter directly, while explicitly restoring the venv-only import
    paths, so the PID verified and managed below is the actual UI server.
    """

    if sys.platform != "win32" or len(command) < 3:
        return command
    try:
        launcher = Path(sys.executable).resolve()
        requested = Path(command[0]).resolve()
        base = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    except OSError:
        return command
    if requested != launcher or base == launcher or command[1:3] != ["-m", "kuka_slicer"]:
        return command

    venv_root = Path(sys.prefix).resolve()
    venv_paths: list[str] = []
    for entry in sys.path:
        if not entry:
            continue
        try:
            Path(entry).resolve().relative_to(venv_root)
        except ValueError:
            continue
        venv_paths.append(entry)
    bootstrap = (
        "import runpy,sys;"
        f"sys.path[:0]={venv_paths!r};"
        "sys.argv=['kuka_slicer',*sys.argv[1:]];"
        "runpy.run_module('kuka_slicer',run_name='__main__')"
    )
    return [str(base), "-c", bootstrap, *command[3:]]


def _windows_process_is_in_job(pid: int | None) -> bool | None:
    """Return a verified Job membership state for one Windows process."""

    if sys.platform != "win32" or pid is None:
        return None
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.IsProcessInJob.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    ]
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        result = wintypes.BOOL()
        if not kernel32.IsProcessInJob(handle, None, ctypes.byref(result)):
            return None
        return bool(result.value)
    finally:
        kernel32.CloseHandle(handle)


def _launch_server_process_via_cim(command: list[str]) -> _WindowsDetachedProcess:
    """Create the compute server outside the caller's Windows Job Object."""

    import base64
    import json

    command_line = subprocess.list2cmdline(command)
    encoded_command = base64.b64encode(command_line.encode("utf-16-le")).decode("ascii")
    encoded_cwd = base64.b64encode(str(_PROJECT_ROOT).encode("utf-16-le")).decode("ascii")
    script = (
        "$ErrorActionPreference='Stop';"
        "$ProgressPreference='SilentlyContinue';"
        f"$cmd=[Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded_command}'));"
        f"$cwd=[Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded_cwd}'));"
        "$si=New-CimInstance -ClassName Win32_ProcessStartup -Namespace root/cimv2 -Property @{ShowWindow=[uint16]0} -ClientOnly;"
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{CommandLine=$cmd;CurrentDirectory=$cwd;ProcessStartupInformation=$si};"
        "if($r.ReturnValue -ne 0){throw ('Win32_Process.Create failed: '+$r.ReturnValue)};"
        "$r.ProcessId"
    )
    encoded_script = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-EncodedCommand",
            encoded_script,
        ],
        cwd=_PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
        creationflags=creationflags,
        timeout=20.0,
    )
    output_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    try:
        pid = int(output_lines[-1])
    except (IndexError, ValueError) as exc:
        detail = json.dumps(
            {"stdout": completed.stdout, "stderr": completed.stderr},
            ensure_ascii=False,
        )
        raise RuntimeError(f"CIM did not return a server process id: {detail}") from exc
    return _WindowsDetachedProcess(pid, command)


def _tool_spec(tool: str) -> tuple[str, tuple[str, ...]]:
    try:
        return _TOOLS[tool]
    except KeyError as exc:
        raise ValueError(f"unsupported local tool: {tool}") from exc


def _find_available_port() -> int:
    """Allocate a fresh loopback port for one browser-bound local session."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_port(port: int, server: _ManagedProcess, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"local server exited with code {server.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"local server did not start on port {port}")


def _launch_browser_app(url: str, tool: str) -> tuple[subprocess.Popen[bytes], Path]:
    browser_path = _find_browser()
    profile_dir = Path(tempfile.mkdtemp(prefix=f"kuka-slicer-{tool}-"))
    try:
        browser_args = [
            f"--app={url}",
            "--no-first-run",
            "--no-default-browser-check",
            # A browser-bound session must terminate when its app window is
            # closed. Otherwise Chrome can keep the temporary profile alive
            # in the background and retain its local slicer port indefinitely.
            "--disable-background-mode",
            f"--user-data-dir={profile_dir}",
        ]
        browser = subprocess.Popen(
            [str(browser_path), *browser_args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        shutil.rmtree(profile_dir, ignore_errors=True)
        raise
    return browser, profile_dir


def _find_browser() -> Path:
    configured = os.environ.get("KUKA_SLICER_BROWSER")
    candidates = [Path(configured)] if configured else []
    candidates.extend(
        Path(root) / relative
        for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"))
        if root
        for relative in (
            Path("Google/Chrome/Application/chrome.exe"),
            Path("Microsoft/Edge/Application/msedge.exe"),
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("未找到 Microsoft Edge 或 Google Chrome，无法创建受控界面窗口")


def _terminate_windows_process_tree(pid: int) -> bool:
    """Terminate a Windows server and its descendant Core worker processes."""

    if sys.platform != "win32" or pid <= 0:
        return False
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def _stop_process(process: _ManagedProcess) -> None:
    if process.poll() is not None:
        return
    if (
        sys.platform == "win32"
        and isinstance(process, (_REAL_POPEN, _WindowsDetachedProcess))
        and getattr(process, "pid", None)
    ):
        if _terminate_windows_process_tree(int(process.pid)):
            try:
                process.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                pass
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m kuka_slicer.app_session <ui|surface-preview|surface-map>")
    raise SystemExit(run_app_session(sys.argv[1]))
