"""Calls a RUNNING service and writes docs/task9_conversations.md: three example conversations plus an endpoint check.

    uvicorn api.app.main:app --port 8000      (one terminal, from the project folder)
    python api/examples/make_chat_report.py   (another terminal)
Each message is a separate request: Task 9 has no memory between turns (that is Task 10).
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "http://localhost:8000"


def call(method, path, body=None):
    req = urllib.request.Request(URL + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except OSError:
        sys.exit("The service is not running on localhost:8000")


CONVERSATIONS = [
    ("1. A normal FAQ question (and a general one)", ["hello", "how many casual leaves are allowed", "what is the leave policy"]),
    ("2. A messy message: filler words and a typo, then a question the bot cannot answer yet", ["quick question: how long is the notice peirod urgently", "show my leave balance"]),
    ("3. Uncertain and unsupported messages: the bot declines, refuses or says it is not sure", ["asdkjh qwerty zxcv", "what is the salary of my colleague Priya", "who won the cricket match yesterday", "hi", "when do we get paid"]),
]
md = ["# Task 9: three example conversations (real responses from the running service)\n",
      "Every reply below was produced by `POST /v1/chat` on a running `uvicorn` service, not by the test client. "
      "`confidence` is the classifier's probability for its best intent; below the threshold the reply is the polite fallback. "
      "Each message is a separate request (no memory between turns until Task 10). The last two messages of conversation 3 are misses shown on purpose: a bare 'hi' and a real HR question ('when do we get paid') are not recognised, so the bot declines instead of guessing.\n"]
rows = []
for title, msgs in CONVERSATIONS:
    md.append(f"## {title}\n")
    for m in msgs:
        status, j = call("POST", "/v1/chat", {"message": m, "session_id": "demo-1", "user_role": "EMPLOYEE"})
        rows.append((m, status, j))
        md.append(f"**User:** {m}\n\n**Bot:** {j['reply']}\n\n`intent={j['intent']}  confidence={j['confidence']}  source={j['source']}  fallback={j['fallback']}  HTTP {status}`\n")

md.append("## Endpoint check (same running service)\n")
checks = []
s, j = call("GET", "/v1/health"); checks.append(("GET /v1/health", s, f"models: {j.get('models')}"))
body = json.loads((ROOT / "api/examples/payroll_negative_net.json").read_text())
s, j = call("POST", "/v1/anomaly/payroll", body); checks.append(("POST /v1/anomaly/payroll (Task 8)", s, f"flagged={j.get('flagged')} reason_code={j.get('reason_code')} money_at_risk={j.get('money_at_risk')}"))
body = json.loads((ROOT / "api/examples/attendance_flagged.json").read_text())
s, j = call("POST", "/v1/anomaly/attendance", body); checks.append(("POST /v1/anomaly/attendance (Task 8)", s, f"flagged={j.get('flagged')} reason_code={j.get('reason_code')}"))
s, j = call("POST", "/v1/anomaly/payroll/batch", json.loads((ROOT / "api/examples/payroll_batch.json").read_text())); checks.append(("POST /v1/anomaly/payroll/batch (Task 8)", s, f"received={j.get('rows_received')} flagged={j.get('rows_flagged')}"))
s, j = call("POST", "/v1/chat", {"message": "   ", "session_id": "demo-1"}); checks.append(("POST /v1/chat blank message", s, f"detail={j.get('detail')}"))
s, j = call("POST", "/v1/chat", {"message": "hi", "session_id": "demo-1", "user_role": "BOSS"}); checks.append(("POST /v1/chat unknown role", s, f"detail={j.get('detail')}"))
s, j = call("POST", "/v1/chat", {"message": "x" * 501, "session_id": "demo-1"}); checks.append(("POST /v1/chat 501 characters", s, f"detail={j.get('detail')}"))
md.append("| Call | HTTP status | Result |\n|---|---|---|")
md += [f"| `{a}` | {b} | {c} |" for a, b, c in checks]
(ROOT / "docs" / "task9_conversations.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("written docs/task9_conversations.md")
for a, b, c in checks:
    print(f"{b}  {a}  {c}")
for m, st, j in rows:
    print(f"{st} {m!r:62} -> {j['intent']:20} {j['confidence']:.2f} {j['source']:11} fallback={j['fallback']}")
