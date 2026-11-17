"""Runs the six curl commands against a RUNNING service and writes docs/task8_curl_examples.md with the real responses.

    uvicorn api.app.main:app --port 8000        (in one terminal, from the project folder)
    python api/examples/make_curl_report.py     (in another)
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = '-H "Content-Type: application/json"'
URL = "http://localhost:8000"
CMDS = [
    ("1. Health: is the service up and which models are loaded", f"curl -s {URL}/v1/health"),
    ("2. Attendance month with no day at work (flagged)", f"curl -s -X POST {URL}/v1/anomaly/attendance {H} -d @api/examples/attendance_flagged.json"),
    ("3. Payslip where deductions are more than pay (flagged, with money at risk)", f"curl -s -X POST {URL}/v1/anomaly/payroll {H} -d @api/examples/payroll_negative_net.json"),
    ("4. A clean payslip (not flagged)", f"curl -s -X POST {URL}/v1/anomaly/payroll {H} -d @api/examples/payroll_clean.json"),
    ("5. Bad input: 422 naming each problem, no salary echoed back", f'curl -s -w "\\nHTTP status: %{{http_code}}\\n" -X POST {URL}/v1/anomaly/payroll {H} -d @api/examples/payroll_bad_input.json'),
    ("6. Batch of 5 payslips (a duplicate pair, zero pay, overtime over the cap, one clean): ranked, flagged rows only",
     f"curl -s -X POST {URL}/v1/anomaly/payroll/batch {H} -d @api/examples/payroll_batch.json"),
]
md = ["# Task 8: curl commands and real responses\n",
      "Service started from the project folder with `uvicorn api.app.main:app --port 8000`. Every response below was produced by that running "
      "service (not by the test client). `result_id` of a single-row call and `scored_at` change on every call; everything else is the same each time.\n"]
for title, cmd in CMDS:
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    body, status = (out.rsplit("\nHTTP status:", 1) if "HTTP status" in out else (out, None))
    if not body.strip():
        sys.exit(f"no response for: {cmd}. Is the service running?")
    try:
        body = json.dumps(json.loads(body), indent=2)
    except ValueError:
        pass
    md += [f"## {title}\n", f"```\n{cmd}\n```\n", f"```json\n{body}\n```\n"] + ([f"HTTP status: {status.strip()}\n"] if status else [])
(ROOT / "docs" / "task8_curl_examples.md").write_text("\n".join(md), encoding="utf-8")
print("written docs/task8_curl_examples.md")
