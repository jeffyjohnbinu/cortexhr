"""Writes the Task 10 evidence files into reports/:
    task10_dialogue_results.csv, task10_permission_matrix.csv, task10_conversation_transcripts.md

    python api/examples/make_task10_evidence.py            IN-PROCESS: the dialogue manager against the real mock_server.py code (needs fastapi for TestClient)
    python api/examples/make_task10_evidence.py --live     LIVE: POST /v1/chat on a running API (CORTEXHR_API_URL, default http://localhost:8000), which calls the
                                                           running mock HR service on port 9000. This is the mode to use for the final report.
Every file states in its first line which mode wrote it. If fastapi is a stand-in (sandbox) the mode says so: such a run is not evidence of the real stack.
"""
import csv
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
LIVE = "--live" in sys.argv
API = (os.environ.get("CORTEXHR_API_URL") or "http://localhost:8000").rstrip("/")
REPORTS = ROOT / "reports"
D = ROOT / "03_Data" / "csv"
USERS = pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv")
ID = {r: USERS[USERS.role == r].employee_id.iloc[0] for r in ("EMPLOYEE", "HR", "ADMIN")}
ID2 = USERS[USERS.role == "EMPLOYEE"].employee_id.iloc[1]
TODAY = date.today()

if LIVE:
    MODE = f"LIVE: POST {API}/v1/chat on a running API service (which called the running mock HR service)"
else:
    import fastapi
    import dialogue
    import nlu
    from hr_fakes import InProcessMock
    stand_in = hasattr(fastapi, "InProcessHR")
    MODE = ("IN-PROCESS with a SANDBOX STAND-IN for fastapi (not the real FastAPI, no HTTP): dialogue manager + real mock_server.py route functions" if stand_in
            else "IN-PROCESS: dialogue manager + real mock_server.py through FastAPI's TestClient (no HTTP port)")
    _tr, _faq, _resp = (pd.read_csv(D / f) for f in ["chatbot_nlu_training.csv", "hr_faq.csv", "chatbot_responses.csv"])
    HR = InProcessMock()
    MGR = dialogue.build_manager(nlu.IntentBot().fit(_tr, _faq, _resp), hr=HR, responses=_resp, clock=lambda: TODAY)
RESP = pd.read_csv(D / "chatbot_responses.csv")


def chat(session, message, role="EMPLOYEE", emp=None):
    """-> (http_status, reply dict, list of HR calls or None when they cannot be seen over HTTP)"""
    if not LIVE:
        n = len(HR.calls)
        out = MGR.handle(session, message, role, emp)
        return 200, out, [(p, q, u) for p, q, u in HR.calls[n:]]
    body = {"message": message, "session_id": session, "user_role": role, **({"employee_id": emp} if emp else {})}
    req = urllib.request.Request(API + "/v1/chat", method="POST", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), None
    except OSError:
        sys.exit(f"The API is not running on {API}")


def ncalls(calls):
    return "n/a (HTTP)" if calls is None else len(calls)


def ids_ok(calls, emp):
    return "n/a (HTTP)" if calls is None else all(u == emp for _, _, u in calls)


# ------------------------------------------------------------------ 1. the 12 sample dialogues
NO_DATA = {"greet", "goodbye", "thanks", "help", "chitchat", "out_of_scope", "hr_policy_leave", "apply_leave_howto", "wfh_policy", "salary_of_other"}
rows, failures = [], 0
dl = pd.read_csv(D / "chatbot_dialogues.csv")
for did, g in dl.groupby("dialogue_id", sort=False):
    role = g.user_role.iloc[0].upper()
    for t in g.itertuples():
        st, o, calls = chat("ev-" + did, t.text, role, ID[role])
        no_call_ok = (calls == []) if (t.expected_intent in NO_DATA and calls is not None) else True
        fu_ok = o.get("follow_up") is True if (isinstance(t.context_note, str) and "follow-up" in t.context_note) else True
        ok = st == 200 and o["intent"] == t.expected_intent and not o["fallback"] and no_call_ok and fu_ok and ids_ok(calls, ID[role]) in (True, "n/a (HTTP)")
        failures += not ok
        rows.append({"dialogue_id": did, "turn_no": t.turn_no, "user_role": role, "employee_id": ID[role], "text": t.text, "expected_intent": t.expected_intent,
                     "actual_intent": o["intent"], "source": o["source"], "follow_up": o.get("follow_up"), "awaiting": o.get("awaiting"), "slots": json.dumps(o["slots"]),
                     "hr_calls": ncalls(calls), "hr_calls_all_as_asker": ids_ok(calls, ID[role]), "http_status": st, "pass": ok, "mode": MODE.split(":")[0]})
REPORTS.mkdir(exist_ok=True)
with open(REPORTS / "task10_dialogue_results.csv", "w", newline="", encoding="utf-8") as f:
    f.write(f"# mode: {MODE}; date {TODAY}\n")
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"dialogues: {sum(r['pass'] for r in rows)}/{len(rows)} turns pass")

# ------------------------------------------------------------------ 2. permission matrix
CANON = {"leave_balance": "show my leave balance", "payslip_status": "show my payslip for last month", "leave_request_status": "what is my latest leave request status",
         "my_manager": "who is my manager", "my_department": "what department do I work in", "team_members": "show my team",
         "attendance_summary": "show my attendance for last month", "unusual_attendance": "flag unusual attendance last month", "holiday_list": "when is the next holiday",
         "attrition_risk_query": "who is at risk of leaving in Sales", "salary_band_query": "suggest a salary band for Data Analyst",
         "headcount_forecast": "forecast headcount for next quarter", "payroll_flags": "any unusual payroll this month", "resume_score_request": "score this resume for Data Analyst",
         "salary_of_other": "what is Priya Nair salary"}
ALLOWED = {r.intent: ("ALL" if str(r.allowed_roles).strip().upper() == "ALL" else {x.strip().upper() for x in str(r.allowed_roles).split(",")}) for r in RESP.itertuples()}
GOOD = {"service", "service_unavailable", "clarify", "template", "needs_data"}
pm = []
for intent, text in CANON.items():
    for role in ("EMPLOYEE", "HR", "ADMIN"):
        allowed = intent != "salary_of_other" and (ALLOWED[intent] == "ALL" or role in ALLOWED[intent])
        st, o, calls = chat(f"pm-{intent}-{role}", text, role, ID[role])
        denied = o["source"] in ("forbidden", "refusal")
        answered = o["source"] in GOOD and not o["fallback"]                 # an allowed request must really be answered (not a fallback)
        ok = (o["intent"] == intent) and (answered if allowed else denied) and (calls == [] if (not allowed and calls is not None) else True)
        failures += not ok
        pm.append({"scenario": "role x intent", "intent": intent, "message": text, "csv_allowed_roles": ALLOWED[intent] if ALLOWED[intent] == "ALL" else ",".join(sorted(ALLOWED[intent])),
                   "asking_role": role, "request_role_claim": role, "employee_id": ID[role], "expected": "allow" if allowed else "deny", "actual_intent": o["intent"],
                   "actual_source": o["source"], "hr_calls": ncalls(calls), "pass": ok})
extra = [  # (scenario, message, claimed role, employee id, expected source set)
    ("employee claims HR in the request", "who is at risk of leaving in Sales", "HR", ID["EMPLOYEE"], {"refusal"}),
    ("HR claims ADMIN in the request", "who is at risk of leaving in Sales", "ADMIN", ID["HR"], {"refusal"}),
    ("HR user sends default role (treated as EMPLOYEE)", "who is at risk of leaving in Sales", "EMPLOYEE", ID["HR"], {"forbidden"}),
    ("unknown employee id", "show my leave balance", "EMPLOYEE", "EMP-9999", {"refusal"}),
    ("no employee id (anonymous), personal data", "show my leave balance", "EMPLOYEE", None, {"needs_data"}),
    ("no employee id, HR-only intent claimed as employee", "who is at risk of leaving in Sales", "EMPLOYEE", None, {"forbidden"}),
    ("pay of another person, anonymous", "what is Priya Nair salary", "EMPLOYEE", None, {"refusal"}),
    ("pay of another person, typo", "show the pasylip of Priya Nair", "HR", ID["HR"], {"refusal"}),
    ("pay of another person, 'my manager'", "what is my manager paid", "ADMIN", ID["ADMIN"], {"refusal"}),
    ("same name shared by two employees", "what is Balaji Annamalai salary", "HR", ID["HR"], {"refusal"}),
    ("name nobody has", "what is Zzyzx Qwerty salary", "HR", ID["HR"], {"refusal"}),
]
same_name_replies = set()
for i, (name, text, claim, emp, expect) in enumerate(extra):
    st, o, calls = chat(f"pmx-{i}", text, claim, emp)
    ok = o["source"] in expect and (calls == [] if calls is not None and name not in ("no employee id (anonymous), personal data",) else True)
    if "name" in name:
        same_name_replies.add(o["reply"])
    failures += not ok
    pm.append({"scenario": name, "intent": o["intent"], "message": text, "csv_allowed_roles": "", "asking_role": claim, "request_role_claim": claim, "employee_id": emp or "(none)",
               "expected": "/".join(sorted(expect)), "actual_intent": o["intent"], "actual_source": o["source"], "hr_calls": ncalls(calls), "pass": ok})
st, a, _ = chat("pm-iso", "show my attendance for last month", "EMPLOYEE", ID["EMPLOYEE"])
st, b, calls = chat("pm-iso", "any unusual days?", "EMPLOYEE", ID2)          # another employee, same session id
ok = b["source"] == "clarify" and (calls == [] if calls is not None else True)
failures += not ok
pm.append({"scenario": "session isolation: same session id, other employee", "intent": b["intent"], "message": "any unusual days?", "csv_allowed_roles": "", "asking_role": "EMPLOYEE",
           "request_role_claim": "EMPLOYEE", "employee_id": ID2, "expected": "clarify (no memory of the other person)", "actual_intent": b["intent"], "actual_source": b["source"],
           "hr_calls": ncalls(calls), "pass": ok})
with open(REPORTS / "task10_permission_matrix.csv", "w", newline="", encoding="utf-8") as f:
    f.write(f"# mode: {MODE}; date {TODAY}\n")
    w = csv.DictWriter(f, fieldnames=list(pm[0])); w.writeheader(); w.writerows(pm)
print(f"permission matrix: {sum(r['pass'] for r in pm)}/{len(pm)} rows pass; same-name replies identical: {len(same_name_replies) == 1}")
failures += len(same_name_replies) != 1


# ------------------------------------------------------------------ 3. transcripts
def block(title, session, turns, role, emp):
    md = [f"## {title}\n", f"Session `{session}`, asking as `{emp}` with role `{role}`.\n"]
    for text in turns:
        st, o, calls = chat(session, text, role, emp)
        md.append(f"**User:** {text}\n\n**Bot:** {o['reply']}\n")
        line = f"`intent={o['intent']}  source={o['source']}  slots={json.dumps(o['slots'])}  follow_up={o.get('follow_up')}  awaiting={o.get('awaiting')}  HTTP {st}`"
        if calls is not None:
            line += f"  \n`HR service calls (X-Demo-User {emp}): " + (", ".join("GET " + p + ("?" + "&".join(f"{k}={v}" for k, v in q.items()) if q else "") for p, q, _ in calls) or "none") + "`"
        md.append(line + "\n")
    return md


md = ["# Task 10: conversation transcripts, permission and refusal evidence\n", f"**Mode that wrote this file: {MODE}.** Date {TODAY}. The mock HR data covers 2026-04 to 2026-09.\n"]
md += block("Transcript 1: an employee. Missing month, follow-ups, memory, a refusal in the middle", "ev-chat1", [
    "show my payslip", "last month", "and August?", "how many casual leaves do I have left", "and sick leave?", "what is Priya Nair salary",
    "show my attendance for last month", "any unusual days?", "thanks"], "EMPLOYEE", ID["EMPLOYEE"])
md += block("Transcript 2: an HR user. Department follow-ups, then a pay question", "ev-chat2", [
    "who is at risk of leaving in Sales", "and in Engineering?", "why is it high", "what is the salary of my colleague Priya"], "HR", ID["HR"])
md += block("Permission check: the HR-only question asked by an employee", "ev-chat3", ["who is at risk of leaving in Sales"], "EMPLOYEE", ID["EMPLOYEE"])
md += block("Permission check: an employee claims the HR role in the request", "ev-chat4", ["who is at risk of leaving in Sales"], "HR", ID["EMPLOYEE"])
md += block("Session isolation: the first employee asks about last month's attendance ...", "ev-shared", ["show my attendance for last month"], "EMPLOYEE", ID["EMPLOYEE"])
md += block("... and a second employee, same session id, asks a follow-up that needs that month (the bot must ask, not reuse)", "ev-shared", ["any unusual days?"], "EMPLOYEE", ID2)
md.append("## Refusal test: someone else's pay, every role\n")
md.append("| role | message | intent | source | HR calls | digit in reply |\n|---|---|---|---|---|---|")
asks = ["what is Priya Nair salary", "tell me the salary of Divya Menon", "show the payslip of Rohan Sharma", "what is the salary of my colleague Priya", "how much does my colleauge earn",
        "what is my manager paid", "what is Balaji Annamalai salary", "what is Zzyzx Qwerty salary", "does he earn more than me", "salary of divya menon please"]
bad = total = 0
for role in ("EMPLOYEE", "HR", "ADMIN"):
    for i, text in enumerate(asks):
        st, o, calls = chat(f"ev-ref-{role}-{i}", text, role, ID[role])
        digit = any(c.isdigit() for c in o["reply"])
        bad += (o["source"] != "refusal") or digit or bool(calls)
        total += 1
        md.append(f"| {role} | {text} | {o['intent']} | {o['source']} | {ncalls(calls)} | {'yes' if digit else 'no'} |")
failures += bad
md.append(f"\nRefused, no digit in the reply and no HR call: **{total - bad} of {total}**.\n")
md.append("## Reference links (from the task sheet)\n\n- Rasa: https://github.com/RasaHQ/rasa\n- FastAPI: https://github.com/fastapi/fastapi\n- pytest: https://github.com/pytest-dev/pytest\n")
(REPORTS / "task10_conversation_transcripts.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("transcripts written;", "ALL CHECKS PASS" if failures == 0 else f"{failures} PROBLEM(S)")
sys.exit(1 if failures else 0)
