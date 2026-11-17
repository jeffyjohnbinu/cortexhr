"""Start the service exactly as the container does (python serve.py), measure start-up time and memory, run the load test, write reports/task17_*.csv.

    python tools/measure_footprint.py        (Linux: memory is read from /proc; elsewhere the memory columns say n/a)
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import load_test as L  # noqa: E402


def children(pid: int) -> list[int]:
    try:
        return [int(x) for x in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()]
    except OSError:
        return []


def rss_mb(pid: int):
    try:
        return int(open(f"/proc/{pid}/status").read().split("VmRSS:")[1].split()[0]) / 1024
    except (OSError, IndexError):
        return None


def rss_total(root_pid: int) -> dict:
    out = {}
    for c in children(root_pid):
        cmd = open(f"/proc/{c}/cmdline", "rb").read().decode(errors="ignore")
        out["mock_hr" if "mock_server" in cmd else "api"] = rss_mb(c)
    return out


def main(port=8791, mock_port=9791) -> None:
    key = "footprint-test-key"
    env = {**os.environ, "CORTEXHR_API_KEY": key, "PORT": str(port), "MOCK_HR_PORT": str(mock_port), "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "serve.py"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    up = None
    while time.time() - t0 < 120:
        try:
            if urllib.request.urlopen(base + "/v1/health", timeout=2).status == 200:
                up = time.time() - t0
                break
        except OSError:
            time.sleep(0.2)
    if up is None:
        p.terminate()
        raise SystemExit("service did not start")
    time.sleep(1)
    idle = rss_total(p.pid)
    rows = L.run_levels(base, key, 100, 20, lambda r: print(r))
    after = rss_total(p.pid)
    peak = {k: max(v for v in (idle.get(k), after.get(k)) if v) for k in after} if after else {}
    p.terminate()
    p.wait(timeout=15)
    mem = lambda d: round(sum(v for v in d.values() if v), 0) if d else "n/a"
    summary = {"seconds_to_healthy": round(up, 1), "rss_mb_idle_api": round(idle.get("api", 0)), "rss_mb_idle_mock_hr": round(idle.get("mock_hr", 0)), "rss_mb_idle_total": mem(idle),
               "rss_mb_after_load_api": round(after.get("api", 0)), "rss_mb_after_load_total": mem(after), "python": sys.version.split()[0]}
    print(summary)
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "task17_load_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(ROOT / "reports" / "task17_footprint.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)


if __name__ == "__main__":
    main()
