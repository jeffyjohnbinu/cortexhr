"""Load test for a running CortexHR service. Standard library only.

    python tools/load_test.py --url http://127.0.0.1:8000 --key $CORTEXHR_API_KEY --clients 100
Runs the same request mix at 1, 10, 50 and --clients concurrent callers (each caller sends --per-client requests, one connection per request), then a "heavy"
round (every caller at once sends a 100-resume ranking or a 200-row payroll batch). Prints one line per round and writes a CSV if --out is given.
Do not point it at a free-tier host you do not own.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import smoke_test as S  # noqa: E402  (the same sample resumes)


IDS = ['EMP-0487', 'EMP-0453', 'EMP-0375', 'EMP-0574', 'EMP-0148', 'EMP-0396', 'EMP-0637', 'EMP-0015', 'EMP-0517', 'EMP-0707', 'EMP-0484', 'EMP-0652']   # employees of the 30 Sep 2026 scoring cohort


def _req(base, key, method, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json", **({"X-API-Key": key} if key else {})}
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers=h, method=method), timeout=timeout) as r:
            r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception:
        code = 0                                  # refused, reset or timed out
    return code, (time.perf_counter() - t) * 1000


def mix(base, key):
    pay = {"band_mid_2026": 500000, "market_index": 0.4676, "prior_experience_years": 3.5, "job_level": 2}
    row = {"employee_id": "EMP-0001", "month": "2026-08-01", "monthly_fixed_gross": 60000, "payable_days": 22, "gross_pay": 60000, "total_deductions": 70000, "net_pay": -10000}
    resumes = {"job_id": "J04", "resumes": [{"resume_id": "A", "resume_text": S.RESUME_A}, {"resume_id": "B", "resume_text": S.RESUME_B}], "top_k": 2}
    calls = [(20, "GET", "/v1/forecast?metric=headcount_end&department_id=ALL", None), (20, "GET", f"/v1/attrition/risk/{random.choice(IDS)}", None),
             (15, "POST", "/v1/pay/recommend", pay), (15, "POST", "/v1/chat", {"message": "how many casual leaves do I get in a year", "session_id": f"lt-{random.random()}"}),
             (10, "POST", "/v1/chat", {"message": "what is my leave balance", "session_id": f"lt-{random.random()}", "employee_id": "EMP-0188"}),
             (10, "POST", "/v1/anomaly/payroll", row), (10, "POST", "/v1/resumes/rank", resumes)]
    w, m, p, b = random.choices(calls, weights=[c[0] for c in calls])[0]
    return _req(base, key, m, p, b)


def heavy(base, key, i):
    if i % 2:
        rows = [{"resume_id": f"R{n}", "resume_text": S.RESUME_A if n % 2 else S.RESUME_B} for n in range(100)]
        return _req(base, key, "POST", "/v1/resumes/rank", {"job_id": "J04", "resumes": rows, "top_k": 10})
    rows = [{"employee_id": f"EMP-{n:04d}", "month": "2026-08-01", "monthly_fixed_gross": 60000, "payable_days": 22, "gross_pay": 60000, "total_deductions": 12000 + n, "net_pay": 48000 - n,
             "payroll_item_id": f"LT-{i}-{n}"} for n in range(1, 201)]
    return _req(base, key, "POST", "/v1/anomaly/payroll/batch", {"rows": rows})


def round_(base, key, clients, per_client, fn):
    lat, codes, lock = [], [], threading.Lock()

    def worker(i):
        for _ in range(per_client):
            code, ms = fn(i)
            with lock:
                lat.append(ms), codes.append(code)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(clients)]
    t0 = time.perf_counter()
    [t.start() for t in ths]
    [t.join() for t in ths]
    wall = time.perf_counter() - t0
    lat.sort()
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
    return {"concurrent_callers": clients, "requests": len(lat), "errors": sum(c != 200 for c in codes), "failed_codes": sorted({c for c in codes if c != 200}), "seconds": round(wall, 2),
            "requests_per_second": round(len(lat) / wall, 1), "p50_ms": round(q(.50)), "p95_ms": round(q(.95)), "p99_ms": round(q(.99)), "max_ms": round(lat[-1]), "mean_ms": round(statistics.fmean(lat))}


def run_levels(base, key, top=100, per_client=20, on_round=None):
    out = []
    for c in sorted({1, 10, 50, top}):
        r = {"scenario": "mixed (7 endpoints)", **round_(base, key, c, per_client, lambda i: mix(base, key))}
        out.append(r)
        on_round and on_round(r)
    r = {"scenario": "heavy (100-resume ranking / 200-row payroll batch)", **round_(base, key, top, 1, lambda i: heavy(base, key, i))}
    out.append(r)
    on_round and on_round(r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default=None)
    ap.add_argument("--clients", type=int, default=100)
    ap.add_argument("--per-client", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = run_levels(a.url.rstrip("/"), a.key, a.clients, a.per_client, lambda r: print(r))
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
