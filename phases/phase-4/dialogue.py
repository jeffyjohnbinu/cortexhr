"""CortexHR Task 10: make the chatbot smart. Slots, memory across turns, a mock HR service and role-based permissions.

Task 9 (nlu.py) decides WHAT the person is asking (intent). This file decides what the bot may DO about it:

    message -> intent (Task 9)  ->  safety net for other people's pay  ->  clarifying answer / follow-up?  ->  role allowed?
            -> all slots known? (else ask)  ->  call the mock HR service as the asker  ->  reply

Design rules (each one is tested in tests/test_dialogue.py):
  * Permissions are decided from the reply table (chatbot_responses.csv: allowed_roles, requires_login) and from WHO is asking
    (employee id -> role in demo_users.csv). The role written in the request is a claim: it can only lower your rights.
  * Another person's pay is refused for every role, always. A name never opens data: every HR call is "me" for the X-Demo-User.
  * Chit-chat, greetings, FAQ and policy answers never call a data service.
  * A message that is clearly a different question beats a follow-up guess. A follow-up needs a reason (a new slot value such as
    'sick leave', or a phrase such as 'show details') and a previous data question in the same session.
  * Memory holds slots and the last intent, never message text. A session belongs to one employee: another employee using the
    same session id starts empty. Sessions expire (30 minutes) and the store is capped.
  * If the HR service is down the bot says so with the on_failure text of the reply table. It never makes numbers up.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

import anomaly
import nlu
import slots as S
from hr_client import HRClient, HRResponse, HRUnavailable

ROOT = Path(__file__).resolve().parent
RESPONSES_CSV = ROOT / "03_Data" / "csv" / "chatbot_responses.csv"
DEMO_USERS_CSV = ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv"

SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 5000
CONFIDENT = 0.80                      # a classifier answer at least this sure beats a follow-up guess
MAX_CLARIFY_TRIES = 2

GREETINGS = {"hi", "hii", "hiii", "hey", "heya", "hello", "hallo", "hiya", "yo", "good morning", "good afternoon", "good evening", "hi there", "hey there", "hello there"}

# which slots an intent understands, and which one it cannot answer without
INTENT_SLOTS = {
    "leave_balance": ["leave_type"], "payslip_status": ["month"], "attendance_summary": ["month"], "unusual_attendance": ["month"],
    "attrition_risk_query": ["department"], "salary_band_query": ["role"], "headcount_forecast": ["department"],
    "payroll_flags": ["month"], "resume_score_request": ["role"], "salary_of_other": [],
}
REQUIRED_SLOT = {"payslip_status": "month", "attendance_summary": "month", "unusual_attendance": "month", "payroll_flags": "month",
                 "attrition_risk_query": "department", "salary_band_query": "role", "resume_score_request": "role"}
QUESTION = {
    ("payslip_status", "month"): "Which month's payslip do you mean? You can say a month such as March, or 'last month'.",
    ("attendance_summary", "month"): "Which month should I show? You can say a month such as March, or 'last month'.",
    ("unusual_attendance", "month"): "Which month should I check? You can say a month such as March, or 'last month'.",
    ("payroll_flags", "month"): "Which month should I check? You can say a month such as March, or 'this month'.",
    ("attrition_risk_query", "department"): "Which department do you mean (for example Sales or Engineering)?",
    ("salary_band_query", "role"): "Which role is the salary band for (for example Data Analyst)?",
    ("resume_score_request", "role"): "Which role should the resume be scored for (for example Data Analyst)?",
}
ANAPHORA = re.compile(r"^(why( is it| is that| are they)?( \w+)?|show (me )?(more )?details?|more details?|details|explain( that| why)?|tell me more|show more|and why|why so)$")
FOLLOW_START = re.compile(r"^(and|also|what about|how about|same for|what if|then|now|ok and|okay and)\b")
ONLY_FOR = re.compile(r"^(for|in|only|just)\b")
ROLE_NAME = {"HR": "HR staff", "ADMIN": "Admin staff", "EMPLOYEE": "employees"}
UNAVAILABLE_NAME = {      # the AI services behind these intents are later tasks; they are not part of the mock HR service
    "attrition_risk_query": "the attrition risk service", "salary_band_query": "the salary band service", "headcount_forecast": "the headcount forecast service",
    "payroll_flags": "the payroll flags service", "resume_score_request": "the resume scoring service",
}


# ------------------------------------------------------------------ reply table
@dataclass
class Spec:
    intent: str
    template: Optional[str]
    requires_login: bool
    allowed: Optional[frozenset]             # None = ALL
    call: Optional[str]
    on_failure: str
    kind: str                                # none | faq | mock | ai | refuse
    path: Optional[str] = None               # for kind == mock: '/api/v1/payslips/me/{month}'
    query: dict = field(default_factory=dict)


def _parse_call(call: Any) -> tuple[str, Optional[str], dict]:
    if not isinstance(call, str) or not call.strip():
        return "none", None, {}
    c = call.strip()
    if c.startswith("faq:"):
        return "faq", None, {}
    if c == "REFUSE":
        return "refuse", None, {}
    m = re.match(r"^(GET|POST)\s+(\S+)", c)
    if not m:
        return "none", None, {}
    path, _, q = m.group(2).partition("?")
    query = dict(p.split("=", 1) for p in q.split("&") if "=" in p)
    return ("mock" if path.startswith("/api/v1") else "ai"), path, query


def load_specs(responses: pd.DataFrame) -> dict[str, Spec]:
    out = {}
    for r in responses.itertuples():
        kind, path, query = _parse_call(r.backend_or_service_call)
        roles = str(r.allowed_roles).strip().upper()
        allowed = None if roles == "ALL" else frozenset(x.strip() for x in roles.split(","))
        fail = r.on_failure if isinstance(r.on_failure, str) else "Sorry, I could not fetch that right now. Please try again or contact HR."
        out[r.intent] = Spec(r.intent, r.response_template if isinstance(r.response_template, str) else None, str(r.requires_login).strip().upper() == "Y",
                             allowed, r.backend_or_service_call if isinstance(r.backend_or_service_call, str) else None, fail, kind, path, query)
    return out


class CsvDirectory:
    """Employee id -> role, from the mock service's demo_users.csv (the file the starter kit provides for exactly this)."""

    def __init__(self, path: Path = DEMO_USERS_CSV):
        df = pd.read_csv(path)
        self.roles = dict(zip(df["employee_id"], df["role"].str.upper()))

    def role_of(self, employee_id: str) -> Optional[str]:
        return self.roles.get(employee_id)


# ------------------------------------------------------------------ sessions
@dataclass
class Session:
    owner: Optional[str]
    touched: float = 0.0
    last_intent: Optional[str] = None
    slots: dict = field(default_factory=dict)         # slots of the last answered question (used by follow-ups)
    month: Optional[str] = None                       # last month mentioned: remembered across different questions
    pending: Optional[str] = None                     # intent waiting for a missing slot
    pending_slots: dict = field(default_factory=dict)
    tries: int = 0
    turns: int = 0


class SessionStore:
    """In-memory sessions with a time limit and a size cap. One process, one dict; a lock keeps threads from mixing sessions."""

    def __init__(self, ttl: float = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS, clock: Callable[[], float] = time.monotonic):
        self.ttl, self.max_sessions, self.clock = ttl, max_sessions, clock
        self._data: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str, owner: Optional[str]) -> Session:
        now = self.clock()
        with self._lock:
            s = self._data.get(session_id)
            if s is None or s.owner != owner or now - s.touched > self.ttl:       # other person, or too old: start empty
                if len(self._data) >= self.max_sessions:
                    for k in [k for k, v in self._data.items() if now - v.touched > self.ttl] or [min(self._data, key=lambda k: self._data[k].touched)]:
                        self._data.pop(k, None)
                s = self._data[session_id] = Session(owner=owner)
            s.touched = now
            return s

    def __len__(self) -> int:
        return len(self._data)


@dataclass
class Identity:
    employee: Optional[str]
    role: str
    problem: Optional[str] = None            # None | "unknown_user" | "role_mismatch"


def rule_text(message: str) -> str:
    """The cleaned message for the matching rules (greeting list, 'why', 'and ...', 'for ... only'). nlu.clean_text keeps apostrophes because
    of words like "don't", so a message wrapped in quote marks ('hi', 'show details') would keep them glued to its first and last word and
    miss every rule. An apostrophe that is not between two letters is punctuation here and is dropped."""
    t = re.sub(r"(?<![a-z0-9])'+|'+(?![a-z0-9])", " ", nlu.clean_text(message))
    return re.sub(r"\s+", " ", t).strip()


def _n(x: Any) -> str:
    try:
        f = float(x)
        return str(int(f)) if f == int(f) else f"{f:g}"
    except (TypeError, ValueError):
        return str(x)


# ------------------------------------------------------------------ the manager
class DialogueManager:
    def __init__(self, bot: nlu.IntentBot, responses: pd.DataFrame, hr: Any, directory: Any, model_version: str = nlu.MODEL_VERSION,
                 clock: Callable[[], date] = date.today, store: Optional[SessionStore] = None):
        self.bot, self.hr, self.directory, self.model_version, self.clock = bot, hr, directory, model_version, clock
        self.specs = load_specs(responses)
        self.store = store or SessionStore()

    # -- helpers
    def _out(self, intent: str, reply: str, slots: dict, confidence: float, source: str, fallback: bool = False, awaiting: Optional[str] = None, follow_up: bool = False) -> dict:
        return {"intent": intent, "reply": reply, "slots": dict(slots), "confidence": round(float(confidence), 3), "source": source, "fallback": fallback,
                "model_version": self.model_version, "awaiting": awaiting, "follow_up": follow_up}

    def _identity(self, employee_id: Optional[str], asserted: str) -> Identity:
        if not employee_id:
            return Identity(None, asserted)
        actual = self.directory.role_of(employee_id)
        if actual is None:
            return Identity(None, "EMPLOYEE", "unknown_user")
        if asserted != "EMPLOYEE" and asserted != actual:
            return Identity(employee_id, "EMPLOYEE", "role_mismatch")           # claiming more (or another role) than the account has
        return Identity(employee_id, actual if asserted == actual else "EMPLOYEE")   # the claim can only lower rights, never raise them

    def _proba(self, message: str, intent: str) -> float:
        classes, p = self.bot.predict_proba(message)
        return float(p[classes.index(intent)]) if intent in classes else 0.0

    def _refusal(self, slots: dict) -> str:
        return self.bot.templates_["salary_of_other"]

    # -- one message
    def handle(self, session_id: str, message: str, user_role: str = "EMPLOYEE", employee_id: Optional[str] = None) -> dict:
        today = self.clock()
        who = self._identity(employee_id, user_role)
        sess = self.store.get(session_id, who.employee)
        sess.turns += 1
        r = self.bot.reply(message)
        new = S.extract_slots(message, today)
        cleaned = rule_text(message)

        # 1. Pay of other people: refused for everybody, whatever the classifier thinks. Same text every time, so the reply never
        #    reveals whether a name exists, is shared by two people, or who they are.
        repaired = nlu.fix_typos(message, self.bot.vocab_)                  # 'pasylip', 'cloleague': the safety net also reads the typo-repaired text
        if S.asks_about_other_persons_pay(message) or S.asks_about_other_persons_pay(repaired) or (not r.fallback and r.intent == "salary_of_other"):
            sess.last_intent, sess.slots, sess.pending = "salary_of_other", {}, None
            return self._out("salary_of_other", self._refusal(new), {k: v for k, v in new.items() if k == "employee_name"}, max(r.confidence, 0.99) if r.intent == "salary_of_other" else 1.0, "refusal")

        # 2. bare greeting the classifier cannot place ('hi' is too short for it)
        if r.fallback and cleaned in GREETINGS:
            sess.pending = None
            return self._out("greet", self.bot.templates_["greet"], {}, 1.0, "template")

        intent, conf, follow_up, base = r.intent, r.confidence, False, {}
        resolved = not r.fallback

        # 3. answer to a clarifying question ('which month?' -> 'March')
        if sess.pending:
            need = REQUIRED_SLOT[sess.pending]
            if need in new and not (resolved and r.intent != sess.pending and conf >= CONFIDENT):
                intent, conf, base, resolved = sess.pending, self._proba(message, sess.pending), dict(sess.pending_slots), True
            elif r.fallback or (r.intent == sess.pending and need not in new):
                sess.tries += 1
                if sess.tries >= MAX_CLARIFY_TRIES:
                    sess.pending, sess.tries = None, 0
                    return self._out(r.intent, nlu.FALLBACK_REPLY, {}, conf, "fallback", True)
                return self._out(sess.pending, QUESTION[(sess.pending, need)], sess.pending_slots, conf, "clarify", False, need)
            else:
                sess.pending, sess.tries = None, 0                 # a different, clear question: forget the old one

        # 4. follow-up ('and sick leave?', 'and last month?', 'show details')
        elif sess.last_intent and sess.last_intent in INTENT_SLOTS:
            accepts = INTENT_SLOTS[sess.last_intent]
            usable = {k: v for k, v in new.items() if k in accepts}
            asks_new_thing = bool(usable) and (FOLLOW_START.match(cleaned) or (ONLY_FOR.match(cleaned) and len(cleaned.split()) <= 6) or len(cleaned.split()) <= 4)
            reason = bool(ANAPHORA.match(cleaned)) or bool(FOLLOW_START.match(cleaned) and (usable or sess.last_intent == "salary_of_other"))
            clear_other = resolved and r.intent != sess.last_intent and conf >= CONFIDENT
            if (asks_new_thing or reason) and not clear_other:
                intent, conf, base, follow_up, resolved = sess.last_intent, self._proba(message, sess.last_intent), dict(sess.slots), True, True
                if intent == "salary_of_other":
                    return self._out("salary_of_other", self._refusal(new), {}, 1.0, "refusal", False, None, True)

        if not resolved:
            return self._out(r.intent, r.reply, {}, r.confidence, r.source, r.fallback)
        spec = self.specs.get(intent)
        is_data = spec is not None and spec.kind in ("mock", "ai") and (intent in INTENT_SLOTS or intent in ("my_manager", "my_department", "team_members", "leave_request_status", "holiday_list"))
        if not is_data:
            sess.pending = None
            return self._out(r.intent, r.reply, {}, r.confidence, r.source, r.fallback)      # chit-chat, FAQ, policy, help: no data call, ever
        return self._data_turn(sess, spec, who, new, base, conf, follow_up, r, today)

    # -- data questions
    def _data_turn(self, sess: Session, spec: Spec, who: Identity, new: dict, base: dict, conf: float, follow_up: bool, r: nlu.Reply, today: date) -> dict:
        intent = spec.intent
        accepts = INTENT_SLOTS.get(intent, [])
        slots = {k: v for k, v in {**base, **new}.items() if k in accepts}          # only slots this intent understands: nothing from another question leaks in
        sess.pending = None

        # permissions first: do not even ask clarifying questions about data this person may not see
        if spec.requires_login and who.problem:
            sess.last_intent, sess.slots = intent, {}
            text = ("I could not verify your employee ID, so I cannot look up personal HR data." if who.problem == "unknown_user"
                    else "The role in this request does not match your account, so I did not process it.")
            return self._out(intent, text, {}, conf, "refusal")
        if spec.allowed is not None and who.role not in spec.allowed:
            sess.last_intent, sess.slots = intent, {}
            who_may = " or ".join(ROLE_NAME[x] for x in ("EMPLOYEE", "HR", "ADMIN") if x in spec.allowed)
            return self._out(intent, f"Sorry, {nlu.TOPIC.get(intent, 'that')} is only available to {who_may}. If you need it, please contact HR at {nlu.HR_CONTACT}.", {}, conf, "forbidden", False, None, follow_up)
        if spec.requires_login and not who.employee:
            sess.last_intent, sess.slots = intent, {}
            return self._out(intent, nlu.DATA_REPLY.format(topic=nlu.TOPIC.get(intent, "that")), {}, conf, "needs_data", False, None, follow_up)

        # slots: remembered month first, then ask
        if "month" in accepts and "month" not in slots and intent in REQUIRED_SLOT and sess.month:
            slots["month"] = sess.month
        need = REQUIRED_SLOT.get(intent)
        if need and need not in slots:
            sess.pending, sess.pending_slots, sess.tries, sess.last_intent, sess.slots = intent, slots, 0, intent, dict(slots)
            return self._out(intent, QUESTION[(intent, need)], slots, conf, "clarify", False, need, follow_up)

        reply, source = self._answer(spec, slots, who, today)
        if intent == "holiday_list" and source == "service_error":
            reply, source = r.reply, r.source                       # calendar service down: the FAQ answer is still true
        sess.last_intent, sess.slots = intent, slots
        if slots.get("month"):
            sess.month = slots["month"]
        shown = {**slots, **({"employee_name": new["employee_name"]} if "employee_name" in new else {})}
        return self._out(intent, reply, shown, conf, source, False, None, follow_up)

    def _get(self, spec_path: str, params: dict, who: Identity) -> HRResponse:
        return self.hr.get(spec_path, params or None, who.employee)

    def _answer(self, spec: Spec, slots: dict, who: Identity, today: date) -> tuple[str, str]:
        intent = spec.intent
        try:
            if intent in UNAVAILABLE_NAME:
                detail = "".join(f" for {slots[k]}" for k in ("department", "role") if k in slots)
                return (f"I understood that you are asking about {nlu.TOPIC[intent]}{detail}, and your role may use it, but {UNAVAILABLE_NAME[intent]} is not connected "
                        f"to this assistant yet, so I cannot answer it here. Please contact HR at {nlu.HR_CONTACT}."), "service_unavailable"
            if intent == "unusual_attendance":
                return self._unusual_attendance(spec, slots, who)
            params = {k: v.format(**{"month": slots.get("month", "")}) for k, v in spec.query.items()}
            path = spec.path.format(month=slots.get("month", ""))
            resp = self._get(path, params, who)
        except HRUnavailable:
            return spec.on_failure, "service_error"
        if resp.status == 401:
            return "The HR system did not accept your employee ID, so I cannot look that up.", "service_error"
        if resp.status == 404:
            label = S.month_label(slots["month"]) if slots.get("month") else "that period"
            return f"I could not find {'a payslip' if intent == 'payslip_status' else 'attendance records'} for {label}. The HR system keeps the last six months only.", "service"
        if resp.status != 200:
            return spec.on_failure, "service_error"
        return self._format(spec, slots, resp.data, today), "service"

    def _format(self, spec: Spec, slots: dict, d: Any, today: date) -> str:
        intent, t = spec.intent, spec.template or ""
        if intent == "leave_balance":
            code = slots.get("leave_type")
            if code:
                return f"You have {_n(d[code.lower() + '_balance'])} {code} days left."
            return t.format(cl=_n(d["cl_balance"]), sl=_n(d["sl_balance"]), el=_n(d["el_balance"]))
        if intent == "leave_request_status":
            if not d:
                return "I could not find any leave requests for you."
            x = d[0]
            dates = x["start_date"] if x["start_date"] == x["end_date"] else f"{x['start_date']} to {x['end_date']}"
            return t.format(dates=dates, status=str(x["status"]).lower())
        if intent == "payslip_status":
            return t.format(month=S.month_label(slots["month"]), status="ready")                 # status only: amounts are never put in a chat reply
        if intent == "my_manager":
            return f"Your manager's employee ID is {d['manager_id']}. The HR service shares IDs, not names." if d.get("manager_id") else "No manager is recorded for you."
        if intent == "my_department":
            return f"You work in department {d['department_id']}. The HR service shares department codes, not names."
        if intent == "team_members":
            if not d:
                return "You have no direct reports on record."
            return t.format(team_list=", ".join(f"{m['full_name']} ({m['employee_id']})" for m in d))
        if intent == "attendance_summary":
            return t.format(month=S.month_label(slots["month"]), present=_n(d["present_days"]), scheduled=_n(d["scheduled_days"]), late=_n(d["late_arrivals"]))
        if intent == "holiday_list":
            upcoming = sorted((h for h in d if h["holiday_date"] >= today.isoformat()), key=lambda h: h["holiday_date"])
            if not upcoming:
                return "There is no upcoming holiday in the calendar I can see."
            h = upcoming[0]
            return t.format(next_holiday=f"{h['holiday_name']} on {h['holiday_date']}")
        return spec.on_failure

    def _unusual_attendance(self, spec: Spec, slots: dict, who: Identity) -> tuple[str, str]:
        """The attendance detector of Task 5 needs hours worked, which the mock HR service does not give. What can be checked from the
        monthly summary are the detector's two plain rules (no day at work in a scheduled month; days that do not add up)."""
        resp = self._get("/api/v1/attendance/summary", {"employee": "me", "month": slots["month"]}, who)
        label = S.month_label(slots["month"])
        if resp.status == 401:
            return "The HR system did not accept your employee ID, so I cannot look that up.", "service_error"
        if resp.status == 404:
            return f"I could not find attendance records for {label}. The HR system keeps the last six months only.", "service"
        if resp.status != 200:
            return spec.on_failure, "service_error"
        d = resp.data
        row = pd.DataFrame([{**{k: d[k] for k in ("scheduled_days", "present_days", "wfh_days", "paid_leave_days", "unpaid_absence_days")}, "half_days_unpaid": 0}])
        fired = [k for k, v in anomaly.apply_rules(row).iloc[0].items() if bool(v)]
        if fired:
            return (f"Your {label} attendance summary has something worth checking: {'; '.join(anomaly.RULE_NAMES[k] for k in fired)}. "
                    "Flags are leads to check, not conclusions."), "service"
        return (f"I checked your {label} attendance summary (present {_n(d['present_days'])} of {_n(d['scheduled_days'])} scheduled days) and the day counts look normal. "
                "I only see monthly totals here, not single days. Flags are leads to check, not conclusions."), "service"


def build_manager(bot: nlu.IntentBot, hr: Any = None, directory: Any = None, responses: Optional[pd.DataFrame] = None, **kw) -> DialogueManager:
    """Everything wired with the project defaults: reply table from 03_Data, roles from demo_users.csv, HR service from CORTEXHR_MOCK_URL (port 9000)."""
    return DialogueManager(bot, responses if responses is not None else pd.read_csv(RESPONSES_CSV), hr or HRClient(), directory or CsvDirectory(), **kw)
