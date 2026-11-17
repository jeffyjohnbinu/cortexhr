"""Start the whole CortexHR service in ONE container: the mock HR service the chatbot calls (inside, 127.0.0.1 only) and the public API.

    python serve.py            API on 0.0.0.0:$PORT (default 8000), mock HR on 127.0.0.1:$MOCK_HR_PORT (default 9000)

- The mock HR service is never exposed: it listens on the loopback address only; the API reaches it through CORTEXHR_MOCK_URL, which this script sets.
- One worker on purpose: the chatbot keeps each conversation's memory inside the process.
- If either process stops, this script stops the other and exits with a non-zero code, so the hosting platform restarts the container.
- CORTEXHR_REQUIRE_KEY=1 (set in the Dockerfile) makes the script refuse to start without CORTEXHR_API_KEY, so a deployment can never run open by accident.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_JOB = None


def wait_for(url: str, seconds: float, proc: subprocess.Popen) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    return False


# Windows: each child gets its own process group, so CTRL_BREAK_EVENT (the only graceful stop signal Windows has) can be sent to one child at a time.
# uvicorn handles SIGBREAK on Windows exactly as it handles SIGTERM on Linux. Elsewhere there is nothing to add.
_CHILD_FLAGS = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}


def ask_to_stop(p: subprocess.Popen) -> None:
    """Ask one child to shut down gracefully: SIGTERM on Linux/macOS, CTRL_BREAK_EVENT on Windows (where Popen.terminate() would be a hard kill)."""
    if p.poll() is not None:
        return
    if os.name == "nt":
        try:
            p.send_signal(signal.CTRL_BREAK_EVENT)
            return
        except (OSError, ValueError):
            pass                                                         # could not signal it: fall back to the hard stop below
    p.terminate()


def tie_children_to_this_process() -> bool:
    """Windows only. Process.terminate() on Windows is TerminateProcess: a hard kill that runs no signal handler, so stop() below never runs and
    the two uvicorn children keep their ports open. Put this process in a Job Object that kills every process in it when the last handle to the job
    closes (which Windows does when this process dies, however it dies). The children inherit the job. Returns True when the job was set up."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                      "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class BASIC_LIMITS(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED_LIMITS(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMITS), ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    global _JOB
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype, k32.CreateJobObjectW.argtypes = wintypes.HANDLE, [wintypes.LPVOID, wintypes.LPCWSTR]
    k32.SetInformationJobObject.restype, k32.SetInformationJobObject.argtypes = wintypes.BOOL, [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    k32.AssignProcessToJobObject.restype, k32.AssignProcessToJobObject.argtypes = wintypes.BOOL, [wintypes.HANDLE, wintypes.HANDLE]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return False
    info = EXTENDED_LIMITS()
    info.BasicLimitInformation.LimitFlags = 0x2000                       # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))   # 9 = JobObjectExtendedLimitInformation
    ok = ok and k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
    if not ok:
        k32.CloseHandle(job)
        return False
    _JOB = job                                                           # keep the handle open for the life of this process
    return True


def main() -> int:
    if os.environ.get("CORTEXHR_REQUIRE_KEY") == "1" and not os.environ.get("CORTEXHR_API_KEY"):
        print("CORTEXHR_API_KEY is not set. Set it as a secret on the host (not in the repository); refusing to start an open service.", file=sys.stderr)
        return 2
    if os.name == "nt" and not tie_children_to_this_process():
        print("warning: could not create a Windows job object; if this process is killed the child servers may keep running", file=sys.stderr)
    port, mock_port, host = os.environ.get("PORT", "8000"), os.environ.get("MOCK_HR_PORT", "9000"), os.environ.get("HOST", "0.0.0.0")
    mock_url = f"http://127.0.0.1:{mock_port}"
    mock = subprocess.Popen([sys.executable, "-m", "uvicorn", "--app-dir", str(ROOT / "05_Starter" / "mock_services"), "mock_server:app",
                             "--host", "127.0.0.1", "--port", mock_port, "--log-level", "warning"], **_CHILD_FLAGS)
    if not wait_for(mock_url + "/api/v1/holidays", 30, mock):
        print("mock HR service did not start", file=sys.stderr)
        ask_to_stop(mock)
        try:
            mock.wait(timeout=10)
        except subprocess.TimeoutExpired:
            mock.kill()
        return 3
    env = {**os.environ, "CORTEXHR_MOCK_URL": mock_url}
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.app.main:app", "--host", host, "--port", port, "--workers", "1", "--no-access-log"], cwd=ROOT, env=env, **_CHILD_FLAGS)
    procs = [mock, api]

    asked: set[int] = set()

    def stop(*_):
        for p in procs:
            if p.pid not in asked:                                       # one request per child: a second CTRL_BREAK/SIGTERM during shutdown is noise
                asked.add(p.pid)
                ask_to_stop(p)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGBREAK"):                                      # Windows: the graceful stop (CTRL_BREAK_EVENT); Popen.terminate() there cannot be caught
        signal.signal(signal.SIGBREAK, stop)
    while all(p.poll() is None for p in procs):
        time.sleep(0.5)
    stop()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    return api.returncode if api.returncode not in (None, 0) else (mock.returncode or 0)


if __name__ == "__main__":
    sys.exit(main())
