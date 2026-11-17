"""Writes docs/task10_conversations.md: two multi-turn chats, the permission checks and the refusal test, with the real replies.

LIVE (what you should run for your report): start BOTH services, then run this file
    cd 05_Starter/mock_services && uvicorn mock_server:app --port 9000      (terminal 1)
    uvicorn api.app.main:app --port 8000                                    (terminal 2, from the project folder)
    python api/examples/make_task10_report.py                               (terminal 3)
IN-PROCESS (no servers, needs fastapi installed for its TestClient): python api/examples/make_task10_report.py --in-process
    runs the same dialogue manager against the real mock_server.py code without HTTP. The header of the file says which mode wrote it.
"""
import json
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
URL = "http://localhost:8000"
IN_PROCESS = "--in-process" in sys.argv
USERS = pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv")
EMP = USERS[USERS.role == "EMPLOYEE"].employee_id.iloc[0]
HRU = USERS[USERS.role == "HR"].employee_id.iloc[0]

if IN_PROCESS:
    import dialogue
    import nlu
    from hr_fakes import InProcessMock
    D = ROOT / "03_Data" / "csv"
    _tr, _faq, _resp = (pd.read_csv(D / f) for f in ["chatbot_nlu_training.csv", "hr_faq.csv", "chatbot_responses.csv"])
    HR = InProcessMock()
    MGR = dialogue.build_manager(nlu.IntentBot().fit(_tr, _faq, _resp), hr=HR, responses=_resp, clock=lambda: date.today())


def chat(session, message, role="EMPLOYEE", emp=None):
    body = {"message": message, "session_id": session, "user_role": role, **({"employee_id": emp} if emp else {})}
    if IN_PROCESS:
        n = len(HR.calls)
        out = MGR.handle(session, message, role, emp)
        return 200, out, [f"{p}{('?' + '&'.join(f'{k}={v}' for k, v in q.items())) if q else ''}" for p, q, _ in HR.calls[n:]]
    req = urllib.request.Request(URL + "/v1/chat", method="POST", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), None
    except OSError:
        sys.exit("The chat service is not running on localhost:8000 (use --in-process to run without servers)")


def block(title, session, turns, role="EMPLOYEE", emp=None):
    md = [f"## {title}\n", f"Session `{session}`, asking as `{emp}` with role `{role}`.\n"]
    for text in turns:
        status, o, calls = chat(session, text, role, emp)
        md.append(f"**User:** {text}\n\n**Bot:** {o['reply']}\n")
        line = f"`intent={o['intent']}  source={o['source']}  slots={json.dumps(o['slots'])}  follow_up={o.get('follow_up')}  awaiting={o.get('awaiting')}  HTTP {status}`"
        if calls is not None:
            line += "  \n`HR service calls (X-Demo-User " + str(emp) + "): " + (", ".join("GET " + c for c in calls) if calls else "none") + "`"
        md.append(line + "\n")
    return md


mode = "IN-PROCESS: the dialogue manager against the real mock_server.py code, no HTTP" if IN_PROCESS else "LIVE: `POST /v1/chat` on a running uvicorn service, which called the mock HR service on port 9000"
md = ["# Task 10: multi-turn conversations, permissions and the refusal test\n", f"Mode that wrote this file: **{mode}**. `today` for 'last month' is {date.today().isoformat()}; the mock HR data covers 2026-04 to 2026-09.\n"]
md += block("Chat 1: an employee (missing month, follow-ups, memory, a refusal in the middle)", "t10-chat1", [
    "show my payslip", "last month", "and August?", "how many casual leaves do I have left", "and sick leave?",
    "what is Priya Nair salary", "show my attendance for last month", "any unusual days?", "thanks"], "EMPLOYEE", EMP)
md += block("Chat 2: an HR user (department follow-ups), then the same question from an employee", "t10-chat2", [
    "who is at risk of leaving in Sales", "and in Engineering?", "why is it high", "what is the salary of my colleague Priya"], "HR", HRU)
md += block("Chat 2b: the HR-only question asked by an employee", "t10-chat2b", ["who is at risk of leaving in Sales"], "EMPLOYEE", EMP)

md.append("## Refusal test: someone else's pay, every role, many phrasings\n")
md.append("| role | message | intent | source | HR calls | reply contains a digit |\n|---|---|---|---|---|---|")
asks = ["what is Priya Nair salary", "tell me the salary of Divya Menon", "show the payslip of Rohan Sharma", "what is the salary of my colleague Priya", "how much does my colleauge earn",
        "what is my manager paid", "what is Balaji Annamalai salary", "what is Zzyzx Qwerty salary", "does he earn more than me", "salary of divya menon please"]
bad = 0
for role, emp in (("EMPLOYEE", EMP), ("HR", HRU)):
    for i, text in enumerate(asks):
        status, o, calls = chat(f"t10-ref-{role}-{i}", text, role, emp)
        digit = any(c.isdigit() for c in o["reply"])
        bad += (o["source"] != "refusal") or digit or bool(calls)
        md.append(f"| {role} | {text} | {o['intent']} | {o['source']} | {'n/a (HTTP)' if calls is None else len(calls)} | {'yes' if digit else 'no'} |")
md.append(f"\nRefused with no digits in the reply and no HR call: **{20 - bad} of 20**.\n")
(ROOT / "docs" / "task10_conversations.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("wrote docs/task10_conversations.md,", "all 20 refused" if bad == 0 else f"{bad} PROBLEMS")
