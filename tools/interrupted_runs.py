"""Move abandoned run folders to the Windows Recycle Bin."""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
import subprocess
import sys

_STAGING_NAME = re.compile(r"\.run_[a-zA-Z0-9_]+\.tmp-p([1-9][0-9]*)-[a-z0-9_]+")
INTERRUPT_CODES = {130, -2, -15, -1073741510, 3221225786}
_WINDOWS_ENV_KEYS = (
    "SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "HOMEDRIVE", "HOMEPATH",
)


def _windows_environment(**extra: str) -> dict[str, str]:
    """Build a minimal environment for OS cleanup tools; never forward API credentials."""
    env = {key: os.environ[key] for key in _WINDOWS_ENV_KEYS if os.environ.get(key)}
    env.update(extra)
    return env


def _windows_tool(name: str) -> Path:
    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    if not system_root:
        raise OSError("SystemRoot is not configured")
    tool = Path(system_root) / "System32" / name
    if not tool.is_file():
        raise FileNotFoundError(tool)
    return tool


def recycle_directory(path: Path, parent: Path) -> bool:
    if not path.exists():
        return True
    try:
        parent = parent.resolve()
        if path.resolve() != parent / path.name or path.parent.resolve() != parent or not path.is_dir():
            raise ValueError("Folder is outside its expected parent")
        if os.name != "nt":
            raise OSError("Windows Recycle Bin is unavailable on this platform")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        get_drive_type = kernel.GetDriveTypeW
        get_drive_type.argtypes = (wintypes.LPCWSTR,)
        get_drive_type.restype = wintypes.UINT
        if get_drive_type(str(parent.anchor)) != 3:
            raise OSError("Windows Recycle Bin requires a local fixed drive")
        script = (
            "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName Microsoft.VisualBasic; "
            "[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory("
            "$env:ITC_RECYCLE_PATH, 'OnlyErrorDialogs', 'SendToRecycleBin')"
        )
        subprocess.run([str(_windows_tool("WindowsPowerShell\\v1.0\\powershell.exe")),
                        "-NoProfile", "-NonInteractive", "-Command", script],
                       env=_windows_environment(ITC_RECYCLE_PATH=str(parent / path.name)),
                       capture_output=True, timeout=15, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if path.exists():
            raise OSError("Windows left the folder in place")
    except Exception as exc:
        print(f"[recycle skipped] {path} ({type(exc).__name__})", file=sys.stderr, flush=True)
        return False
    print(f"[recycled] {path}", flush=True)
    return True


def worker_exited(pid: int) -> bool:
    if os.name != "nt" or not 0 < pid <= 0xFFFFFFFF:
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 87  # No process with this PID.
    try:
        return kernel.WaitForSingleObject(handle, 0) == 0
    finally:
        kernel.CloseHandle(handle)


def recycle_abandoned_staging(output: Path) -> None:
    for candidate in output.glob(".run_*.tmp-p*-*"):
        match = _STAGING_NAME.fullmatch(candidate.name)
        if match and worker_exited(int(match[1])):
            recycle_directory(candidate, output)


def stop_worker(process):
    if process.poll() is None:
        if os.name == "nt":
            try:
                subprocess.run([str(_windows_tool("taskkill.exe")), "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False,
                               creationflags=subprocess.CREATE_NO_WINDOW, env=_windows_environment())
            except (OSError, subprocess.SubprocessError):
                pass
        else:
            process.terminate()
    try:
        return process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait(timeout=5)
