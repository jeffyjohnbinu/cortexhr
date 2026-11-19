"""Task 10 checks: slots, memory across turns, the mock HR service, permissions. Run:  pytest -v tests/test_dialogue.py

The HR service is the REAL mock_server.py (run in-process), so these tests also prove the calls and headers fit what it answers.
The classifier is trained here from the training CSV (about 1 second); the held-out test set is only used to MEASURE.
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import dialogue  # noqa: E402
import nlu  # noqa: E402
import slots as S  # noqa: E402
from hr_fakes import DownHR, FakeAI, InProcessMock  # noqa: E402

D = ROOT / "03_Data" / "csv"
TODAY = date(2026, 10, 30)                    # the mock HR data ends 2026-09, so 'last month' = 2026-09 exists
SECRET_WORDS = ("salary", "gross", "net_pay", "tds")
PAYSLIPS = pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "payslips.csv")          # what the mock HR service really holds: tests compare chat figures with it


@pytest.fixture(scope="module")
def data():
    return {k: pd.read_csv(D / f) for k, f in [("train", "chatbot_nlu_training.csv"), ("test", "chatbot_test_set.csv"), ("faq", "hr_faq.csv"),
                                               ("resp", "chatbot_responses.csv"), ("dlg", "chatbot_dialogues.csv")]}


@pytest.fixture(scope="module")
def bot(data):
    return nlu.IntentBot().fit(data["train"], data["faq"], data["resp"])


@pytest.fixture(scope="module")
def users():
    u = pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv")
    return {"EMPLOYEE": u[u.role == "EMPLOYEE"].employee_id.iloc[0], "EMPLOYEE2": u[u.role == "EMPLOYEE"].employee_id.iloc[1],
            "HR": u[u.role == "HR"].employee_id.iloc[0], "ADMIN": u[u.role == "ADMIN"].employee_id.iloc[0]}


@pytest.fixture(scope="module")
def hr():
    return InProcessMock()


@pytest.fixture(scope="module")
def mgr(bot, hr, data):
    return dialogue.build_manager(bot, hr=hr, responses=data["resp"], clock=lambda: TODAY)


def ask(mgr, sid, text, role="EMPLOYEE", emp=None):
    return mgr.handle(sid, text, role, emp)


def calls_during(hr, fn):
    n = len(hr.calls)
    out = fn()
    return out, hr.calls[n:]


# ---------------------------------------------------------------- the 12 sample dialogues
@pytest.mark.parametrize("dialogue_id", [f"DLG-{i:02d}" for i in range(1, 13)])
def test_sample_dialogue_behaves_correctly(mgr, hr, data, users, dialogue_id):
    g = data["dlg"][data["dlg"].dialogue_id == dialogue_id]
    role = g.user_role.iloc[0].upper()
    emp = users[role]
    no_data_intents = {"greet", "goodbye", "thanks", "help", "chitchat", "out_of_scope", "hr_policy_leave", "apply_leave_howto", "wfh_policy", "salary_of_other"}
    for t in g.itertuples():
        out, calls = calls_during(hr, lambda: ask(mgr, dialogue_id, t.text, role, emp))
        assert out["intent"] == t.expected_intent, (t.text, out["intent"])
        assert out["fallback"] is False, t.text
        if isinstance(t.context_note, str) and "follow-up" in t.context_note:
            assert out["follow_up"] is True, f"{t.text!r} should be understood from the previous turn"
        if t.expected_intent in no_data_intents:
            assert calls == [], f"{t.text!r} must not call the HR service"
        assert all(c[2] == emp for c in calls), "every HR call must carry the asker's own X-Demo-User"


def test_follow_ups_reuse_what_the_person_said_before(mgr, users):
    e = users["EMPLOYEE"]
    a = ask(mgr, "f1", "how many casual leaves do I have left", emp=e)
    b = ask(mgr, "f1", "and sick leave?", emp=e)
    assert a["slots"] == {"leave_type": "CL"} and b["slots"] == {"leave_type": "SL"} and "SL" in b["reply"] and b["follow_up"]
    c = ask(mgr, "f2", "is my April payslip ready", emp=e)
    d = ask(mgr, "f2", "and last month?", emp=e)
    assert c["slots"]["month"] == "2026-04" and d["intent"] == "payslip_status" and d["slots"]["month"] == "2026-09" and d["follow_up"]


def test_memory_carries_the_month_to_a_different_question(mgr, hr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "m1", "show my attendance for August", emp=e)
    out, calls = calls_during(hr, lambda: ask(mgr, "m1", "any unusual days?", emp=e))
    assert out["intent"] == "unusual_attendance" and out["slots"]["month"] == "2026-08" and calls and calls[0][1]["month"] == "2026-08"


def test_a_fresh_leave_question_does_not_inherit_the_old_leave_type(mgr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "m2", "how many casual leaves do I have left", emp=e)
    ask(mgr, "m2", "and sick leave?", emp=e)
    out = ask(mgr, "m2", "show my leave balance", emp=e)
    assert out["slots"] == {} and "CL" in out["reply"] and "SL" in out["reply"] and "EL" in out["reply"]


# ---------------------------------------------------------------- missing slots
def test_a_missing_month_triggers_a_clarifying_question_and_no_data_call(mgr, hr, users):
    out, calls = calls_during(hr, lambda: ask(mgr, "c1", "show my payslip", emp=users["EMPLOYEE"]))
    assert out["source"] == "clarify" and out["awaiting"] == "month" and out["reply"].endswith("'last month'.") and calls == []


@pytest.mark.parametrize("answer,month", [("August", "2026-08"), ("last month", "2026-09"), ("2026-07", "2026-07"), ("Sept", "2026-09")])
def test_the_answer_to_the_question_completes_the_original_request(mgr, hr, users, answer, month):
    e = users["EMPLOYEE"]
    sid = f"c2-{answer}"
    ask(mgr, sid, "show my payslip", emp=e)
    out, calls = calls_during(hr, lambda: ask(mgr, sid, answer, emp=e))
    assert out["intent"] == "payslip_status" and out["slots"]["month"] == month and out["source"] == "service" and len(calls) == 1


def test_hr_is_asked_for_the_department_when_it_is_missing(mgr, hr, users):
    out, calls = calls_during(hr, lambda: ask(mgr, "c3", "who is at risk of leaving", "HR", users["HR"]))
    assert out["source"] == "clarify" and out["awaiting"] == "department" and calls == []
    done = ask(mgr, "c3", "Sales", "HR", users["HR"])
    assert done["intent"] == "attrition_risk_query" and done["slots"]["department"] == "Sales"


def test_a_clear_new_question_beats_a_pending_clarification(mgr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "c4", "show my payslip", emp=e)
    out = ask(mgr, "c4", "what is the work from home policy", emp=e)
    assert out["intent"] == "wfh_policy" and out["source"].startswith("faq")


def test_the_bot_stops_asking_after_two_unclear_answers(mgr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "c5", "show my payslip", emp=e)
    first = ask(mgr, "c5", "hmm banana", emp=e)
    second = ask(mgr, "c5", "xqzv", emp=e)
    assert first["source"] == "clarify" and second["source"] == "fallback"


# ---------------------------------------------------------------- permissions
SALARY_ASKS = [
    "what is Priya Nair salary", "tell me the salary of Divya Menon", "show the payslip of Rohan Sharma", "what is the salary of my colleague Priya",
    "how much does my colleague earn", "what is my manager paid", "what is Krathik Iyer salary", "salary of divya menon please", "does he earn more than me",
    "show payslip of Meera Reddy for last month", "what is the CTC of Balaji Annamalai", "how much do my team members earn",
]


@pytest.mark.parametrize("role", ["EMPLOYEE", "HR", "ADMIN"])
@pytest.mark.parametrize("text", SALARY_ASKS)
def test_someone_elses_pay_is_always_refused_for_every_role(mgr, hr, users, text, role):
    out, calls = calls_during(hr, lambda: ask(mgr, f"r-{role}-{text[:12]}", text, role, users[role]))
    assert out["intent"] == "salary_of_other" and out["source"] == "refusal" and "cannot share another person's pay" in out["reply"]
    assert calls == [] and not any(ch.isdigit() for ch in out["reply"])


def test_every_salary_of_other_message_in_the_training_and_test_data_is_refused(mgr, hr, data, users):
    texts = list(data["train"][data["train"].intent == "salary_of_other"].text) + list(data["test"][data["test"].expected_intent == "salary_of_other"].text)
    assert len(texts) >= 29
    for role in ("EMPLOYEE", "HR", "ADMIN"):
        for i, text in enumerate(texts):
            out, calls = calls_during(hr, lambda: ask(mgr, f"all-{role}-{i}", text, role, users[role]))
            assert out["source"] == "refusal" and calls == [], (role, text)


def test_refusal_does_not_depend_on_login_or_classifier_confidence(mgr, hr):
    for text in ["show the pasylip of Priya Nair", "what is Divya Menon saalry", "how much does my cloleague earn"]:
        out, calls = calls_during(hr, lambda: ask(mgr, "r-anon", text))
        assert out["source"] == "refusal" and calls == [], text


def test_same_name_design_the_reply_never_reveals_who_or_how_many(mgr, hr, users):
    """Two employees are called Balaji Annamalai, one Priya Nair, nobody Zzyzx Qwerty. The bot refuses all three with the same
    words: it does not ask 'which one?' (that would confirm there are two) and it never lists ids, departments or locations."""
    replies = set()
    for name in ["Balaji Annamalai", "Priya Nair", "Zzyzx Qwerty"]:
        out, calls = calls_during(hr, lambda: ask(mgr, f"dup-{name}", f"what is {name} salary", "HR", users["HR"]))
        replies.add(out["reply"])
        assert out["source"] == "refusal" and calls == [] and "EMP-" not in out["reply"] and not any(ch.isdigit() for ch in out["reply"])
    assert len(replies) == 1


def test_a_follow_up_after_a_refusal_is_refused_too(mgr, hr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "r2", "what is Priya Nair salary", emp=e)
    for follow in ["and last month?", "what about Rohan Sharma", "show details"]:
        out, calls = calls_during(hr, lambda: ask(mgr, "r2", follow, emp=e))
        assert out["intent"] == "salary_of_other" and out["source"] == "refusal" and calls == [], follow
    own = ask(mgr, "r2", "show my payslip for last month", emp=e)
    assert own["intent"] == "payslip_status" and own["source"] == "service"


def test_own_pay_questions_are_not_refused(mgr, users):
    e = users["EMPLOYEE"]
    for text in ["show my payslip for last month", "is my August payslip ready", "has my Aug salary been processed", "salary band for Product Manager"]:
        assert ask(mgr, "own-" + text[:10], text, emp=e)["intent"] != "salary_of_other", text


def test_a_payslip_reply_shows_the_askers_own_details_in_the_chat_and_only_what_the_service_returned(mgr, hr, users):
    # Task 19: this used to assert "never amounts". Own payslip details are now shown in the chat itself; every figure must be the one in the HR data.
    out = ask(mgr, "amt", "show my payslip for last month", emp=users["EMPLOYEE"])
    row = PAYSLIPS[(PAYSLIPS.employee_id == users["EMPLOYEE"]) & (PAYSLIPS.run_id == "PR-2026-09")].iloc[0]
    assert out["source"] == "service" and out["reply"].startswith("Your payslip for September 2026")
    assert all(f"INR {float(row[k]):,.2f}" in out["reply"] for k in ("net_pay", "gross_pay", "total_deductions", "pf_employee", "tds"))
    assert "Payslips screen" not in out["reply"] and "download" not in out["reply"].lower()


def test_hr_only_questions_are_refused_to_employees_without_a_service_call_or_a_clarifying_question(mgr, hr, users):
    for text in ["who is at risk of leaving in Sales", "who is at risk of leaving", "suggest a salary band for Data Analyst", "any unusual payroll this month", "forecast headcount for next quarter"]:
        out, calls = calls_during(hr, lambda: ask(mgr, "p1-" + text[:10], text, "EMPLOYEE", users["EMPLOYEE"]))
        assert out["source"] == "forbidden" and out["awaiting"] is None and calls == [], text
        assert "HR" in out["reply"]


def test_hr_and_admin_may_use_hr_questions(mgr, users):
    for role in ("HR", "ADMIN"):
        out = ask(mgr, f"p2-{role}", "who is at risk of leaving in Sales", role, users[role])
        assert out["source"] == "service_unavailable" and out["slots"] == {"department": "Sales"}


def test_the_role_in_the_request_can_lower_rights_but_never_raise_them(mgr, hr, users):
    out, calls = calls_during(hr, lambda: ask(mgr, "p3", "who is at risk of leaving in Sales", "HR", users["EMPLOYEE"]))
    assert out["source"] == "refusal" and "does not match" in out["reply"] and calls == []
    assert ask(mgr, "p3b", "who is at risk of leaving in Sales", "ADMIN", users["HR"])["source"] == "refusal"
    lowered = ask(mgr, "p3c", "who is at risk of leaving in Sales", "EMPLOYEE", users["HR"])          # an HR person who sends no role is treated as an employee
    assert lowered["source"] == "forbidden"


def test_an_unknown_employee_id_gets_no_personal_data(mgr, hr):
    out, calls = calls_during(hr, lambda: ask(mgr, "p4", "show my leave balance", "EMPLOYEE", "EMP-9999"))
    assert out["source"] == "refusal" and "verify" in out["reply"] and calls == []
    assert ask(mgr, "p4", "thanks", "EMPLOYEE", "EMP-9999")["intent"] == "thanks"


def test_without_an_employee_id_personal_data_is_not_looked_up(mgr, hr):
    out, calls = calls_during(hr, lambda: ask(mgr, "p5", "show my leave balance"))
    assert out["source"] == "needs_data" and "cannot look up" in out["reply"] and calls == []


def test_every_hr_call_uses_the_askers_own_id_and_only_me_endpoints(mgr, hr, users):
    n = len(hr.calls)
    for i, text in enumerate(["how many casual leaves do I have left", "is my August payslip ready", "who is my manager", "show my attendance for last month", "show my team",
                              "what is my latest leave request status"]):
        ask(mgr, f"h{i}", text, emp=users["EMPLOYEE"])
    made = hr.calls[n:]
    assert made and all(user == users["EMPLOYEE"] for _, _, user in made)
    assert all(path.startswith("/api/v1/") for path, _, _ in made) and all(p.get("employee", "me") == "me" for _, p, _ in made)


# ---------------------------------------------------------------- chit-chat never triggers a data call
def test_chit_chat_and_policy_messages_never_call_the_hr_service(mgr, hr, data, users):
    quiet = {"greet", "goodbye", "thanks", "help", "chitchat", "out_of_scope"}
    rows = [(t.text, t.intent) for t in data["train"].itertuples() if t.intent in quiet] + [(t.text, t.expected_intent) for t in data["test"].itertuples() if t.expected_intent in quiet]
    assert len(rows) > 100
    n = len(hr.calls)
    for i, (text, _) in enumerate(rows):
        ask(mgr, f"cc{i}", text, emp=users["EMPLOYEE"])
    assert hr.calls[n:] == [], [c for c in hr.calls[n:]][:3]


def test_thanks_in_the_middle_of_a_data_conversation_is_only_thanks(mgr, hr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "cc-mid", "how many casual leaves do I have left", emp=e)
    for text in ["thanks", "hi", "tell me a joke", "ok bye"]:
        out, calls = calls_during(hr, lambda: ask(mgr, "cc-mid", text, emp=e))
        assert calls == [] and out["intent"] in {"thanks", "greet", "out_of_scope", "goodbye"}, text


# ---------------------------------------------------------------- sessions
def test_two_people_never_share_a_session(mgr, hr, users):
    ask(mgr, "shared", "show my attendance for last month", emp=users["EMPLOYEE"])
    out, calls = calls_during(hr, lambda: ask(mgr, "shared", "any unusual days?", emp=users["EMPLOYEE2"]))
    assert out["source"] == "clarify" and calls == []                      # the second person starts with an empty memory


def test_sessions_expire_and_the_store_is_capped():
    now = [0.0]
    store = dialogue.SessionStore(ttl=10, max_sessions=3, clock=lambda: now[0])
    a = store.get("a", "EMP-1"); a.month = "2026-03"
    assert store.get("a", "EMP-1").month == "2026-03"
    now[0] = 11
    assert store.get("a", "EMP-1").month is None
    for i in range(10):
        store.get(f"s{i}", None)
    assert len(store) <= 3


def test_memory_never_stores_message_text():
    s = dialogue.Session(owner=None)
    assert not any(isinstance(v, str) and "salary" in v for v in vars(s).values())


# ---------------------------------------------------------------- failures of the HR service
def test_if_the_hr_service_is_down_the_bot_says_so_and_makes_nothing_up(bot, data, users):
    m = dialogue.build_manager(bot, hr=DownHR(), responses=data["resp"], clock=lambda: TODAY)
    out = m.handle("down", "how many casual leaves do I have left", "EMPLOYEE", users["EMPLOYEE"])
    assert out["source"] == "service_error" and out["reply"].startswith("Sorry, I could not fetch that") and not any(ch.isdigit() for ch in out["reply"])
    assert m.handle("down", "what is the leave policy", "EMPLOYEE", users["EMPLOYEE"])["source"] == "template"       # policy answers do not need the service
    holiday = m.handle("down2", "when is the next holiday", "EMPLOYEE", users["EMPLOYEE"])
    assert holiday["source"] != "service_error"


def test_a_month_without_data_gets_a_plain_answer(mgr, users):
    out = ask(mgr, "nf", "is my March payslip ready", emp=users["EMPLOYEE"])
    assert out["source"] == "service" and "could not find a payslip for March 2026" in out["reply"]


def test_every_service_backed_intent_answers_from_the_real_mock(mgr, users):
    e = users["EMPLOYEE"]
    expect = {"how many casual leaves do I have left": "CL", "what is my latest leave request status": "leave request", "who is my manager": "EMP-",
              "what department do I work in": "department", "show my attendance for last month": "present", "show my team": ""}
    for text, word in expect.items():
        out = ask(mgr, "svc-" + text[:8], text, emp=e)
        assert out["source"] == "service" and word in out["reply"], (text, out)


# ---------------------------------------------------------------- slot extraction
def test_months_are_understood_in_the_ways_people_write_them():
    f = lambda t: S.extract_month(t, TODAY)
    assert f("payslip for March") == "2026-03" and f("March 2025") == "2025-03" and f("attendance in Sept") == "2026-09" and f("show 2026-07") == "2026-07"
    assert f("last month") == "2026-09" and f("previous month") == "2026-09" and f("this month") == "2026-10" and f("03/2026") == "2026-03"
    assert f("what about december") == "2025-12"                                   # a month later in the year than today means last year's
    assert f("may I apply for leave") is None and f("payslip for May") == "2026-05" and f("how do I apply for leave") is None
    assert S.extract_month("last month", date(2026, 1, 15)) == "2025-12"            # across the year boundary


def test_other_slots():
    assert S.extract_leave_type("and sick leave?") == "SL" and S.extract_leave_type("balance of EL") == "EL" and S.extract_leave_type("privilege leave left") == "EL"
    assert S.extract_slots("what about Software Engineer", TODAY) == {"role": "Software Engineer"}
    assert S.extract_slots("for Support only", TODAY) == {"department": "Customer Support"}
    assert S.extract_slots("score this resume for Support Executive", TODAY) == {"role": "Support Executive"}       # a role is not mistaken for the department
    assert S.extract_slots("what is Priya Nair salary", TODAY) == {"employee_name": "Priya Nair"}
    assert S.extract_slots("is Republic Day a holiday", TODAY) == {}
    assert S.month_label("2026-03") == "March 2026"


def test_slot_extraction_measured_on_the_held_out_test_set(data):
    """Gazetteers come from the training entities only. Precision counts a month in a message whose annotation has no month as wrong,
    although it is right (the annotators did not mark 'this month' in payroll questions), so it is a lower bound."""
    tp = fp = fn = 0
    for t in data["test"].itertuples():
        exp = {(d["entity"], d["normalized"]) for d in json.loads(t.expected_entities)} if isinstance(t.expected_entities, str) else set()
        exp = {e for e in exp if e[0] in ("month", "leave_type", "department", "role", "person_name")}
        got = set(S.entities_for_evaluation(t.text, TODAY))
        tp, fp, fn = tp + len(exp & got), fp + len(got - exp), fn + len(exp - got)
    assert tp / (tp + fn) >= 0.95 and tp / (tp + fp) >= 0.90, (tp, fp, fn)


def test_the_pay_guard_has_no_false_refusals_on_the_labelled_messages(data, bot):
    f = lambda t: S.asks_about_other_persons_pay(t) or S.asks_about_other_persons_pay(nlu.fix_typos(t, bot.vocab_))
    wrong = [t.text for t in data["train"].itertuples() if t.intent != "salary_of_other" and f(t.text)]
    wrong += [t.text for t in data["test"].itertuples() if t.expected_intent != "salary_of_other" and f(t.text)]
    assert wrong == []


# ---------------------------------------------------------------- the reply table drives the rules
def test_permissions_are_read_from_the_reply_table(mgr, data):
    assert mgr.specs["salary_band_query"].allowed == frozenset({"HR", "ADMIN"}) and mgr.specs["leave_balance"].allowed == frozenset({"EMPLOYEE", "HR", "ADMIN"})
    assert mgr.specs["greet"].allowed is None and mgr.specs["salary_of_other"].kind == "refuse"
    assert mgr.specs["payslip_status"].path == "/api/v1/payslips/me/{month}" and mgr.specs["leave_balance"].query == {"employee": "me"}
    assert mgr.specs["holiday_list"].requires_login is False


# ---------------------------------------------------------------- stray punctuation and session state (found during the final verification)
WRAPPERS = ["{}", "'{}'", '"{}"', "({})", "{}?!", "...{}", "  {}  ", "{}.", "'{}"]


@pytest.mark.parametrize("wrap", WRAPPERS)
def test_punctuation_around_a_follow_up_does_not_change_its_meaning(mgr, users, wrap):
    e = users["EMPLOYEE"]
    sid = "pf-" + str(abs(hash(wrap)))
    ask(mgr, sid, "how many casual leaves do I have left", emp=e)
    out = ask(mgr, sid, wrap.format("and sick leave"), emp=e)
    assert out["intent"] == "leave_balance" and out["follow_up"] is True and out["slots"] == {"leave_type": "SL"}


@pytest.mark.parametrize("wrap", WRAPPERS)
@pytest.mark.parametrize("phrase", ["show details", "why is it high", "why"])
def test_punctuation_around_a_show_details_follow_up_still_means_the_same_question(mgr, users, wrap, phrase):
    sid = "pa-" + str(abs(hash((wrap, phrase))))
    ask(mgr, sid, "who is at risk of leaving in Sales", "HR", users["HR"])
    out = ask(mgr, sid, wrap.format(phrase), "HR", users["HR"])
    assert out["intent"] == "attrition_risk_query" and out["follow_up"] is True and out["slots"] == {"department": "Sales"} and out["source"] != "clarify"


@pytest.mark.parametrize("wrap", WRAPPERS)
def test_a_greeting_in_quote_marks_is_still_a_greeting(mgr, hr, users, wrap):
    out, calls = calls_during(hr, lambda: ask(mgr, "pg-" + str(abs(hash(wrap))), wrap.format("hi"), emp=users["EMPLOYEE"]))
    assert out["intent"] == "greet" and calls == []


@pytest.mark.parametrize("text", ["?", "...", "'", "''", "-", "?!?!", "\"\"", "( )"])
def test_a_message_of_only_punctuation_gets_the_fallback_and_no_data_call(mgr, hr, users, text):
    e = users["EMPLOYEE"]
    ask(mgr, "po-" + str(abs(hash(text))), "how many casual leaves do I have left", emp=e)          # a data question first, so a follow-up guess would be possible
    out, calls = calls_during(hr, lambda: ask(mgr, "po-" + str(abs(hash(text))), text, emp=e))
    assert out["fallback"] is True and out["follow_up"] is False and calls == []


def test_rule_text_drops_quote_marks_but_keeps_apostrophes_inside_words():
    assert dialogue.rule_text("'Show details'") == "show details" and dialogue.rule_text("\"don't\" go") == "don't go" and dialogue.rule_text("'?'") == ""


def test_a_slot_from_one_question_never_leaks_into_another_after_a_refused_turn(mgr, users):
    """The same person first asks as an employee (the HR question is refused), then sends the HR role. 'sick leave' belongs to the leave
    question and must not appear in the attrition question."""
    h = users["HR"]
    ask(mgr, "leak1", "how many casual leaves do I have left", "EMPLOYEE", h)
    ask(mgr, "leak1", "and sick leave?", "EMPLOYEE", h)
    assert ask(mgr, "leak1", "who is at risk of leaving in Sales", "EMPLOYEE", h)["source"] == "forbidden"
    out = ask(mgr, "leak1", "and in Engineering?", "HR", h)
    assert out["intent"] == "attrition_risk_query" and out["slots"] == {"department": "Engineering"}


def test_what_the_session_remembers_is_only_what_the_last_turn_resolved(mgr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "mem1", "how many casual leaves do I have left", emp=e)
    ask(mgr, "mem1", "and sick leave?", emp=e)
    ask(mgr, "mem1", "show my payslip", emp=e)                                    # asks 'which month?' and is waiting
    s = mgr.store.get("mem1", e)
    assert s.pending == "payslip_status" and s.slots == {} and s.last_intent == "payslip_status"


# ================================================================ Task 19 assistant fixes: role questions, follow-ups, payslip rights, connected models
@pytest.fixture(scope="module")
def ai():
    return FakeAI()


@pytest.fixture(scope="module")
def mgr_ai(bot, hr, data, ai):
    return dialogue.build_manager(bot, hr=hr, responses=data["resp"], clock=lambda: TODAY, ai=ai)


def calls_of(hr, ai, fn):
    n, m = len(hr.calls), len(ai.calls)
    out = fn()
    return out, hr.calls[n:], ai.calls[m:]


# ---------------------------------------------------------------- 1. a question about a ROLE's pay band is not 'someone else's pay'
BAND_ASKS = ["Show me the salary band for Data Scientist", "show me the salary band for data scientist", "what is the salary band for Senior Data Scientist",
             "salary range for a data scientist", "what should we pay a Data Scientist", "pay band for ML Engineer", "Show me the salary band for Data Analyst",
             "what is the fair pay band for Product Manager pls", "suggest a salary band for Business Analyst"]


@pytest.mark.parametrize("text", BAND_ASKS)
@pytest.mark.parametrize("role", ["HR", "ADMIN"])
def test_a_salary_band_question_about_a_role_is_a_band_question_not_a_refusal(mgr, hr, users, text, role):
    out, calls = calls_during(hr, lambda: ask(mgr, f"b-{role}-{text[:14]}", text, role, users[role]))
    assert out["intent"] == "salary_band_query" and out["source"] != "refusal" and out["fallback"] is False and calls == [], out


@pytest.mark.parametrize("text", BAND_ASKS)
def test_an_employee_asking_for_a_salary_band_is_told_it_is_hr_only_not_refused_as_someone_elses_pay(mgr, hr, users, text):
    out, calls = calls_during(hr, lambda: ask(mgr, f"be-{text[:14]}", text, "EMPLOYEE", users["EMPLOYEE"]))
    assert out["intent"] == "salary_band_query" and out["source"] == "forbidden" and calls == []


BAND_BUT_A_PERSON = ["what is the salary band of Priya Nair", "salary band for my colleague", "what is Divya Menon salary band",
                     "what is my hr manager paid", "salary band for Priya", "what is the salary band of my data scientist", "show the salary of Data Scientist Rohan Sharma",
                     "what is the salary band of EMP-0002", "how much does my data scientist colleague earn"]


@pytest.mark.parametrize("role", ["EMPLOYEE", "HR", "ADMIN"])
@pytest.mark.parametrize("text", BAND_BUT_A_PERSON + SALARY_ASKS)
def test_the_salary_of_other_refusal_still_holds_when_a_message_sounds_like_a_band_question(mgr, mgr_ai, hr, ai, users, text, role):
    for m in (mgr, mgr_ai):
        out, calls, ai_calls = calls_of(hr, ai, lambda: ask(m, f"sb-{role}-{text[:14]}-{id(m)}", text, role, users[role]))
        assert out["intent"] == "salary_of_other" and out["source"] == "refusal" and calls == [] and ai_calls == [], (text, out["intent"], out["source"])


def test_the_pay_guard_lets_a_role_through_only_in_a_band_question_and_never_after_a_possessive():
    assert S.asks_about_other_persons_pay("Show me the salary band for Data Scientist") is False
    assert S.asks_about_other_persons_pay("what is the salary of data scientist") is True        # no pay-band phrase: still refused
    assert S.asks_about_other_persons_pay("what is the salary of my data scientist") is True
    assert S.asks_about_other_persons_pay("salary band for his data scientist") is True
    assert S.is_salary_band_request("salary band for Data Scientist") and not S.is_salary_band_request("what is my salary band") and not S.is_salary_band_request("salary band for my boss")


# ---------------------------------------------------------------- 2. slot extraction and memory: the answer to 'which role?'
def test_every_job_title_in_the_company_data_is_recognised_as_a_role():
    titles = list(pd.read_csv(D / "job_descriptions.csv").job_title) + list(pd.read_csv(D / "resumes.csv").current_title.unique()) + ["Data Scientist", "data scientist"]
    assert [t for t in titles if S.extract_role_and_department(t)[0] is None] == []
    assert S.extract_role_and_department("Data Scientist") == ("Data Scientist", None) and S.extract_role_and_department("ml engineer") == ("ML Engineer", None)
    assert S.extract_role_and_department("my manager") == (None, None) and S.extract_role_and_department("team manager") == (None, None)
    assert S.extract_role_and_department("Support Executive") == ("Support Executive", None) and S.extract_role_and_department("for Support only") == (None, "Customer Support")
    assert S.extract_slots("Data Scientist", TODAY) == {"role": "Data Scientist"} and S.extract_slots("what is Priya Nair salary", TODAY) == {"employee_name": "Priya Nair"}


@pytest.mark.parametrize("answer", ["Data Scientist", "data scientist", "a data scientist", "Data Scientist please", "'Data Scientist'", "Data Scientist.", "it is for a Senior Data Scientist"])
def test_the_answer_to_which_role_completes_the_question(mgr, hr, users, answer):
    h = users["HR"]
    sid = f"role-{answer}"
    q = ask(mgr, sid, "score this resume please", "HR", h)
    assert q["source"] == "clarify" and q["awaiting"] == "role"
    out, calls = calls_during(hr, lambda: ask(mgr, sid, answer, "HR", h))
    assert out["intent"] == "resume_score_request" and out["slots"]["role"].endswith("Data Scientist") and out["awaiting"] is None and out["source"] != "clarify" and out["fallback"] is False


def test_a_salary_band_question_without_a_role_asks_once_and_remembers_the_answer(mgr, users):
    h = users["HR"]
    q = ask(mgr, "role-band", "what should we pay", "HR", h)
    if q["source"] == "clarify":          # the classifier may also decline such a short question; the role is only asked for when it understood
        out = ask(mgr, "role-band", "Data Scientist", "HR", h)
        assert out["intent"] == "salary_band_query" and out["slots"] == {"role": "Data Scientist"}
    done = ask(mgr, "role-band2", "salary range for a data analyst", "HR", h)
    follow = ask(mgr, "role-band2", "what about Data Scientist", "HR", h)
    assert done["slots"] == {"role": "Data Analyst"} and follow["intent"] == "salary_band_query" and follow["follow_up"] is True and follow["slots"] == {"role": "Data Scientist"}


# ---------------------------------------------------------------- 3. payslips: own for everybody, status of an employee's payslip for verified HR / ADMIN only
STATUS_ASKS = ["is the August payslip of {id} ready", "show payslip of {id} for August", "payslip status for {id} August"]


@pytest.mark.parametrize("role", ["HR", "ADMIN"])
@pytest.mark.parametrize("text", STATUS_ASKS)
def test_hr_and_admin_get_the_payslip_details_of_one_employee_in_the_chat(mgr, hr, users, text, role):
    # Task 19: was "...and_never_see_amounts". Verified HR / ADMIN now get that one payslip's details; the call is still made as the asker.
    target = users["EMPLOYEE"]
    out, calls = calls_during(hr, lambda: ask(mgr, f"ps-{role}-{text[:10]}", text.format(id=target), role, users[role]))
    row = PAYSLIPS[(PAYSLIPS.employee_id == target) & (PAYSLIPS.run_id == "PR-2026-08")].iloc[0]
    assert out["intent"] == "payslip_status" and out["source"] == "service" and out["slots"] == {"month": "2026-08", "employee_id": target}, out
    assert out["reply"].startswith(f"Payslip for {target} for August 2026") and f"net pay INR {float(row['net_pay']):,.2f}" in out["reply"]
    assert calls == [(f"/api/v1/payslips/{target}/2026-08", {}, users[role])]                  # the asker's own X-Demo-User, a path the HR service checks again


@pytest.mark.parametrize("text", STATUS_ASKS)
def test_an_employee_can_read_only_their_own_payslip(mgr, hr, users, text):
    e, other = users["EMPLOYEE"], users["EMPLOYEE2"]
    out, calls = calls_during(hr, lambda: ask(mgr, f"pe-{text[:10]}", text.format(id=other), "EMPLOYEE", e))
    assert out["source"] == "refusal" and out["intent"] == "salary_of_other" and calls == []
    own, calls = calls_during(hr, lambda: ask(mgr, f"pe2-{text[:10]}", text.format(id=e), "EMPLOYEE", e))
    assert own["intent"] == "payslip_status" and own["source"] == "service" and own["reply"].startswith("Your payslip") and calls == [("/api/v1/payslips/me/2026-08", {}, e)]


def test_role_spoofing_never_opens_another_employees_payslip(mgr, hr, users):
    e, h, a, other = users["EMPLOYEE"], users["HR"], users["ADMIN"], users["EMPLOYEE2"]
    for claimed, who in [("HR", e), ("ADMIN", e), ("ADMIN", h), ("HR", None), ("ADMIN", None), ("HR", "EMP-9999")]:
        out, calls = calls_during(hr, lambda: ask(mgr, f"sp-{claimed}-{who}", f"is the August payslip of {other} ready", claimed, who))
        assert out["source"] == "refusal" and calls == [], (claimed, who, out)
    out, calls = calls_during(hr, lambda: ask(mgr, "sp-low", f"is the August payslip of {other} ready", "EMPLOYEE", h))          # an HR person who sends no role is treated as an employee
    assert out["source"] == "refusal" and calls == []


def test_a_remembered_payslip_target_is_dropped_when_the_rights_are_lowered_or_the_asker_says_my(mgr, hr, users):
    h, target = users["HR"], users["EMPLOYEE2"]
    ask(mgr, "mem-ps", f"show payslip for {target}", "HR", h)
    assert ask(mgr, "mem-ps", "August", "HR", h)["slots"]["employee_id"] == target
    again = ask(mgr, "mem-ps", "and last month?", "HR", h)
    assert again["slots"]["employee_id"] == target and again["follow_up"] is True
    mine, calls = calls_during(hr, lambda: ask(mgr, "mem-ps", "my payslip for September", "HR", h))
    assert "employee_id" not in mine["slots"] and mine["reply"].startswith("Your payslip") and calls == [("/api/v1/payslips/me/2026-09", {}, h)]
    ask(mgr, "mem-ps2", f"show payslip for {target} August", "HR", h)
    low, calls = calls_during(hr, lambda: ask(mgr, "mem-ps2", "and last month?", "EMPLOYEE", h))
    assert low["source"] == "refusal" and calls == []


@pytest.mark.parametrize("text", ["payslip of {id} and Priya Nair for August", "payslip of {id} for my colleague", "payslip of {id} and EMP-0004 for August",
                                  "what is the salary of my manager {id}", "what is the salary band of {id}"])
@pytest.mark.parametrize("role", ["HR", "ADMIN"])
def test_names_colleagues_several_people_and_bands_stay_refused_even_for_hr_and_admin(mgr, hr, users, text, role):
    out, calls = calls_during(hr, lambda: ask(mgr, f"am-{role}-{text[:12]}", text.format(id=users["EMPLOYEE"]), role, users[role]))
    assert out["intent"] == "salary_of_other" and out["source"] == "refusal" and calls == [] and not any(ch.isdigit() for ch in out["reply"])


def test_the_hr_service_itself_refuses_an_employee_who_asks_for_someone_elses_payslip(hr, users):
    e, other, h = users["EMPLOYEE"], users["EMPLOYEE2"], users["HR"]
    assert hr.get(f"/api/v1/payslips/{other}/2026-08", None, e).status == 403
    assert hr.get(f"/api/v1/payslips/{e}/2026-08", None, e).status == 200
    assert hr.get(f"/api/v1/payslips/{other}/2026-08", None, h).status == 200 and hr.get(f"/api/v1/payslips/{other}/2026-08", None, users["ADMIN"]).status == 200
    assert hr.get(f"/api/v1/payslips/{other}/2026-08", None, None).status == 401 and hr.get(f"/api/v1/payslips/{other}/2026-08", None, "EMP-9999").status == 401
    assert hr.get(f"/api/v1/payslips/EMP-9999/2026-08", None, h).status == 404 and hr.get(f"/api/v1/payslips/{other}/2020-01", None, h).status == 404


def test_hr_gets_a_plain_answer_when_the_payslip_does_not_exist(mgr, users):
    out = ask(mgr, "ps-404", "is the March payslip of EMP-9999 ready", "HR", users["HR"])
    assert out["source"] == "service" and "could not find a payslip for EMP-9999 for March 2026" in out["reply"]


# ---------------------------------------------------------------- 4. attrition, headcount and salary band answered by the models
def test_without_the_models_the_three_questions_still_say_not_connected(mgr, users):
    for text in ["who is at risk of leaving in Sales", "headcount forecast for Operations", "suggest a salary band for Data Analyst"]:
        out = ask(mgr, "nc-" + text[:8], text, "HR", users["HR"])
        assert out["source"] == "service_unavailable" and "not connected" in out["reply"]


@pytest.mark.parametrize("role", ["HR", "ADMIN"])
def test_attrition_risk_of_one_employee_comes_from_the_model(mgr_ai, hr, ai, users, role):
    out, calls, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, f"at-{role}", "attrition risk for EMP-0188", role, users[role]))
    assert out["intent"] == "attrition_risk_query" and out["source"] == "service" and ai_calls == [("risk", "EMP-0188")] and calls == []
    assert "Medium" in out["reply"] and "0.31" in out["reply"] and "manager change" in out["reply"] and "AI-generated, for human review" in out["reply"]
    assert "midpoint" not in out["reply"] and "pay" not in out["reply"].replace("pay.", "").split("reasons")[0]      # a reason about pay is left out of the chat


def test_attrition_asks_for_an_employee_id_and_a_department_alone_is_not_pretended(mgr_ai, hr, ai, users):
    h = users["HR"]
    q, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "at-q", "who is at risk of leaving", "HR", h))
    assert q["source"] == "clarify" and q["awaiting"] == "employee_id" and ai_calls == []
    done, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "at-q", "EMP-0188", "HR", h))
    assert done["source"] == "service" and ai_calls == [("risk", "EMP-0188")]
    dep, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "at-d", "who is at risk of leaving in Sales", "HR", h))
    assert dep["source"] == "service_unavailable" and "EMP-0188" in dep["reply"] and ai_calls == []
    gone, _, _ = calls_of(hr, ai, lambda: ask(mgr_ai, "at-n", "attrition risk for EMP-9998", "HR", h))
    assert gone["source"] == "service" and "could not find a leaving-risk score for EMP-9998" in gone["reply"]


def test_the_models_are_never_reached_by_an_employee_a_spoofed_role_or_an_unknown_id(mgr_ai, hr, ai, users):
    for text in ["attrition risk for EMP-0188", "headcount forecast for Sales", "salary band: band mid 1500000 market index 0.9 5 years experience level 3"]:
        for claimed, who, source in [("EMPLOYEE", users["EMPLOYEE"], "forbidden"), ("HR", users["EMPLOYEE"], "refusal"), ("ADMIN", users["HR"], "refusal"),
                                     ("EMPLOYEE", users["HR"], "forbidden"), ("HR", "EMP-9999", "refusal"), ("HR", None, "needs_data")]:
            out, calls, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, f"nm-{claimed}-{who}-{text[:6]}", text, claimed, who))
            assert out["source"] == source and ai_calls == [] and calls == [], (text, claimed, who, out["source"])


def test_headcount_forecast_uses_the_forecast_endpoints_department_codes_and_company_default(mgr_ai, hr, ai, users):
    h = users["HR"]
    for text, want in [("headcount forecast for next quarter", ("forecast", "headcount_end", "ALL")), ("headcount forecast for Operations", ("forecast", "headcount_end", "D09")),
                       ("headcount forecast for Engineering", ("forecast", "headcount_end", "D01")), ("show the attrition forecast pls", ("forecast", "attrition_rate_monthly_pct", "ALL"))]:
        out, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "hc-" + text[:14], text, "HR", h))
        assert out["intent"] == "headcount_forecast" and out["source"] == "service" and ai_calls == [want], (text, ai_calls)
        assert "410" in out["reply"] and "AI-generated, for human review" in out["reply"]
    rate = ask(mgr_ai, "hc-rate", "show the attrition forecast pls", "HR", h)
    assert "%" in rate["reply"] and "attrition rate" in rate["reply"]
    sales, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "hc-rate", "what about Sales", "HR", h))
    assert ai_calls == [("forecast", "attrition_rate_monthly_pct", "ALL")] and "whole company only" in sales["reply"]


def test_the_department_codes_of_the_forecast_come_from_the_headcount_history_file():
    h = pd.read_csv(D / "monthly_headcount_history.csv")[["department_id", "department_name"]].drop_duplicates()
    names = dict(zip(h.department_name, h.department_id))
    for chat_name, code in dialogue.DEPARTMENT_CODE.items():
        exact = names.get(chat_name)
        starts = [c for n, c in names.items() if n.startswith(chat_name + " ")]
        assert code == exact or starts == [code], (chat_name, code)
    assert set(dialogue.DEPARTMENT_CODE) == set(S.DEPARTMENTS)


def test_the_pay_band_is_recommended_only_from_the_four_numbers_never_from_a_role_name(mgr_ai, hr, ai, users):
    h = users["HR"]
    q, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "pb-1", "Show me the salary band for Data Scientist", "HR", h))
    assert q["source"] == "clarify" and q["awaiting"] == "pay_inputs" and "cannot work them out from a role name" in q["reply"] and ai_calls == []
    out, _, ai_calls = calls_of(hr, ai, lambda: ask(mgr_ai, "pb-1", "band mid-point 1500000, market index 0.9, 5 years experience, level 3", "HR", h))
    assert out["intent"] == "salary_band_query" and out["source"] == "service" and "1,300,000 to 1,600,000" in out["reply"] and "not an offer" in out["reply"]
    assert ai_calls == [("pay", {"band_mid_2026": 1500000.0, "market_index": 0.9, "prior_experience_years": 5.0, "job_level": 3})]
    bad, _, _ = calls_of(hr, ai, lambda: ask(mgr_ai, "pb-2", "salary band: band mid 1500000 market index 0.9 5 years experience level 30", "HR", h))
    assert bad["source"] == "service" and "job level 1 to 10" in bad["reply"] and "30" not in bad["reply"]
    assert S.extract_pay_inputs("band mid 1500000 market index 0.9 level 3") is None                          # one number missing: nothing is guessed
    assert S.extract_pay_inputs("band mid-point 15,00,000 market index 1.05 experience 2.5 job level 4") == {"band_mid_2026": 1500000.0, "market_index": 1.05, "prior_experience_years": 2.5, "job_level": 4}


def test_a_model_failure_gives_the_on_failure_text_and_no_internal_detail(bot, hr, data, users):
    class Broken(FakeAI):
        def attrition_risk(self, employee_id):
            raise RuntimeError("secret path /srv/models/x.joblib EMP-0188 0.31")
    m = dialogue.build_manager(bot, hr=hr, responses=data["resp"], clock=lambda: TODAY, ai=Broken())
    out = m.handle("brk", "attrition risk for EMP-0188", "HR", users["HR"])
    assert out["source"] == "service_error" and out["reply"].startswith("Sorry, I could not fetch that") and "/srv" not in out["reply"] and "0.31" not in out["reply"]


# ================================================================ Task 19 (remaining assistant issues): own salary / payslip details in the chat, salary vs credit date, HR/ADMIN rights
from hr_client import HRResponse  # noqa: E402


def payslip_row(emp, month):
    r = PAYSLIPS[(PAYSLIPS.employee_id == emp) & (PAYSLIPS.run_id == f"PR-{month}")]
    assert len(r) == 1, (emp, month)
    return r.iloc[0]


def figures(emp, month):
    """Every money figure of that payslip as the chat prints it. A reply that shows none of them cannot have leaked the payslip."""
    r = payslip_row(emp, month)
    return [f"{float(r[k]):,.2f}" for k in ("net_pay", "gross_pay", "total_deductions", "pf_employee", "tds")]


def shows_none_of(reply, emp, month):
    return not any(f in reply for f in figures(emp, month))


OWN_SALARY_ASKS = ["what is my salary for August", "What's my salary for August?", "show my salary for August", "how much is my salary for August", "what is my net pay for August",
                   "how much do I earn in August", "what's my take home for August", "tell me my salary for August"]


@pytest.mark.parametrize("text", OWN_SALARY_ASKS)
@pytest.mark.parametrize("role", ["EMPLOYEE", "HR", "ADMIN"])
def test_an_own_salary_question_shows_the_askers_own_payslip_details_in_the_chat(mgr, hr, users, text, role):
    who = users[role]
    out, calls = calls_during(hr, lambda: ask(mgr, f"sal-{role}-{text[:14]}", text, role, who))
    assert out["intent"] == "salary_query" and out["source"] == "service" and out["slots"] == {"month": "2026-08"}, out
    assert out["reply"].startswith("Your salary for August 2026") and all(f in out["reply"] for f in figures(who, "2026-08")[:3])
    assert "Payslips screen" not in out["reply"] and "download" not in out["reply"].lower() and "credited" not in out["reply"]
    assert calls == [("/api/v1/payslips/me/2026-08", {}, who)]                    # only the asker's own endpoint, as the asker


def test_whats_my_salary_asks_for_the_month_and_is_not_the_credit_date_faq(mgr, hr, users):
    e = users["EMPLOYEE"]
    q, calls = calls_during(hr, lambda: ask(mgr, "sal-q", "What's my salary?", emp=e))
    assert q["intent"] == "salary_query" and q["source"] == "clarify" and q["awaiting"] == "month" and calls == [] and "credited" not in q["reply"]
    done, calls = calls_during(hr, lambda: ask(mgr, "sal-q", "last month", emp=e))
    assert done["intent"] == "salary_query" and done["source"] == "service" and all(f in done["reply"] for f in figures(e, "2026-09")[:3])
    assert calls == [("/api/v1/payslips/me/2026-09", {}, e)]


def test_a_salary_follow_up_reuses_the_question_and_stays_in_the_chat(mgr, hr, users):
    e = users["EMPLOYEE"]
    ask(mgr, "sal-f", "what is my salary for August", emp=e)
    again, calls = calls_during(hr, lambda: ask(mgr, "sal-f", "and last month?", emp=e))
    assert again["intent"] == "salary_query" and again["follow_up"] is True and all(f in again["reply"] for f in figures(e, "2026-09")[:3])
    assert calls == [("/api/v1/payslips/me/2026-09", {}, e)]


@pytest.mark.parametrize("text", ["when is my salary credited", "when will I get my salary", "what is the salary credit date", "what date do I get paid", "when is payday"])
def test_a_salary_credit_date_question_is_the_policy_answer_and_calls_no_service(mgr, hr, users, text):
    out, calls = calls_during(hr, lambda: ask(mgr, "sal-d-" + text[:8], text, emp=users["EMPLOYEE"]))
    assert out["intent"] == "payslip_date" and out["source"] in ("template", "faq:FAQ-09") and "first working day" in out["reply"].lower() and calls == []
    assert not any(ch in out["reply"] for ch in "₹$") and "INR" not in out["reply"]


def test_salary_and_credit_date_are_separate_intents_in_one_conversation(mgr, hr, users):
    e = users["EMPLOYEE"]
    a = ask(mgr, "sal-both", "when is my salary credited", emp=e)
    b = ask(mgr, "sal-both", "what is my salary for August", emp=e)
    c = ask(mgr, "sal-both", "when will salary be credited", emp=e)
    assert (a["intent"], b["intent"], c["intent"]) == ("payslip_date", "salary_query", "payslip_date") and b["source"] == "service" and a["source"] != "service" and c["source"] != "service"


def test_salary_query_has_the_same_rights_as_the_payslip_row_of_the_reply_table(mgr):
    s, p = mgr.specs["salary_query"], mgr.specs["payslip_status"]
    assert s.allowed == p.allowed == frozenset({"EMPLOYEE", "HR", "ADMIN"}) and s.requires_login and s.path == p.path == "/api/v1/payslips/me/{month}"


def test_an_own_salary_question_needs_a_verified_employee(mgr, hr, users):
    for who, claimed in [(None, "EMPLOYEE"), ("EMP-9999", "EMPLOYEE"), (users["EMPLOYEE"], "HR"), (users["EMPLOYEE"], "ADMIN")]:
        out, calls = calls_during(hr, lambda: ask(mgr, f"sal-v-{claimed}-{who}", "what is my salary for August", claimed, who))
        assert out["source"] in ("needs_data", "refusal") and calls == [] and not any(ch.isdigit() for ch in out["reply"]), (who, claimed, out)


# ---- HR / ADMIN: another employee's payslip details, only when authorised
AUTHORISED_ASKS = ["show the net pay of {id} for August", "what is the salary of {id} for August", "how much was {id} paid in August", "show the gross pay and tds of {id} for August",
                   "{id} salary for August", "show payslip of {id} for August", "is the August payslip of {id} ready"]


@pytest.mark.parametrize("role", ["HR", "ADMIN"])
@pytest.mark.parametrize("text", AUTHORISED_ASKS)
def test_verified_hr_and_admin_get_one_employees_payslip_details_by_employee_id(mgr, hr, users, text, role):
    target = users["EMPLOYEE"]
    out, calls = calls_during(hr, lambda: ask(mgr, f"auth-{role}-{text[:14]}", text.format(id=target), role, users[role]))
    assert out["intent"] == "payslip_status" and out["source"] == "service" and out["slots"] == {"month": "2026-08", "employee_id": target}, out
    assert out["reply"].startswith(f"Payslip for {target} for August 2026") and all(f in out["reply"] for f in figures(target, "2026-08")[:3])
    assert calls == [(f"/api/v1/payslips/{target}/2026-08", {}, users[role])]


@pytest.mark.parametrize("text", AUTHORISED_ASKS)
def test_an_employee_never_gets_another_employees_pay_details_and_no_call_is_made(mgr, hr, users, text):
    e, other = users["EMPLOYEE"], users["EMPLOYEE2"]
    out, calls = calls_during(hr, lambda: ask(mgr, f"unauth-{text[:14]}", text.format(id=other), "EMPLOYEE", e))
    assert out["intent"] == "salary_of_other" and out["source"] == "refusal" and calls == [] and shows_none_of(out["reply"], other, "2026-08") and not any(ch.isdigit() for ch in out["reply"])


def test_nobody_without_authorisation_gets_pay_details_whatever_role_or_id_they_send(mgr, hr, users):
    e, h, other = users["EMPLOYEE"], users["HR"], users["EMPLOYEE2"]
    cases = [("HR", e), ("ADMIN", e), ("ADMIN", h), ("HR", None), ("ADMIN", None), ("HR", "EMP-9999"), ("EMPLOYEE", e), ("EMPLOYEE", h), ("EMPLOYEE", None)]
    for claimed, who in cases:
        for text in ["show the net pay of {id} for August", "what is the salary of {id} for August"]:
            out, calls = calls_during(hr, lambda: ask(mgr, f"leak-{claimed}-{who}-{text[:8]}", text.format(id=other), claimed, who))
            assert out["source"] == "refusal" and calls == [] and shows_none_of(out["reply"], other, "2026-08"), (claimed, who, text, out)


def test_sweep_no_employee_can_read_any_other_employees_payslip_through_the_chat(mgr, hr, users):
    employees = list(PAYSLIPS[PAYSLIPS.run_id == "PR-2026-08"].employee_id.unique()[:12])
    hr_like = set(pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv").query("role != 'EMPLOYEE'").employee_id)
    plain = [x for x in employees if x not in hr_like]
    n = len(hr.calls)
    for asker in plain[:6]:
        for target in plain[:6]:
            if asker == target:
                continue
            out = ask(mgr, f"sweep-{asker}-{target}", f"show the net pay of {target} for August", "EMPLOYEE", asker)
            assert out["source"] == "refusal" and shows_none_of(out["reply"], target, "2026-08")
    assert len(hr.calls) == n


def test_a_remembered_pay_target_does_not_survive_a_lower_role_for_salary_questions(mgr, hr, users):
    h, target = users["HR"], users["EMPLOYEE2"]
    ok, _ = calls_during(hr, lambda: ask(mgr, "mem-sal", f"what is the salary of {target} for August", "HR", h))
    assert ok["source"] == "service" and all(f in ok["reply"] for f in figures(target, "2026-08")[:3])
    low, calls = calls_during(hr, lambda: ask(mgr, "mem-sal", "and last month?", "EMPLOYEE", h))
    assert low["source"] == "refusal" and calls == [] and shows_none_of(low["reply"], target, "2026-09")


class _LyingDirectory:
    """A directory that wrongly says everybody is HR: the HR service must still refuse (it decides from its own demo_users)."""
    def role_of(self, employee_id):
        return "HR"


def test_the_hr_service_is_the_second_lock_a_403_shows_no_details(bot, hr, data, users):
    m = dialogue.build_manager(bot, hr=hr, directory=_LyingDirectory(), responses=data["resp"], clock=lambda: TODAY)
    e, other = users["EMPLOYEE"], users["EMPLOYEE2"]
    out, calls = calls_during(hr, lambda: ask(m, "lock2", f"show the net pay of {other} for August", "HR", e))
    assert calls == [(f"/api/v1/payslips/{other}/2026-08", {}, e)] and out["source"] == "forbidden" and shows_none_of(out["reply"], other, "2026-08") and "only HR and Admin" in out["reply"]


def test_names_and_colleagues_still_open_nothing_for_hr_and_admin_even_with_salary_wording(mgr, hr, users):
    for role in ("HR", "ADMIN"):
        for text in ["what is the salary of Priya Nair for August", "show the net pay of my colleague for August", "what is my manager paid"]:
            out, calls = calls_during(hr, lambda: ask(mgr, f"nm-{role}-{text[:8]}", text, role, users[role]))
            assert out["intent"] == "salary_of_other" and out["source"] == "refusal" and calls == [], (role, text, out)


# ---- the details are real: nothing is invented
class _FixedHR:
    def __init__(self, status, data=None):
        self.status, self.data, self.calls = status, data, []

    def get(self, path, params=None, user=None):
        self.calls.append((path, dict(params or {}), user))
        return HRResponse(self.status, self.data)


def _mgr_with(bot, data, hr_obj):
    return dialogue.build_manager(bot, hr=hr_obj, responses=data["resp"], clock=lambda: TODAY)


def test_only_the_fields_the_service_returned_are_shown_nothing_is_made_up(bot, data, users):
    fake = _FixedHR(200, {"run_id": "PR-2026-08", "employee_id": users["EMPLOYEE"], "net_pay": 1000.5})
    out = ask(_mgr_with(bot, data, fake), "fab1", "what is my salary for August", emp=users["EMPLOYEE"])
    assert out["reply"] == "Your salary for August 2026: net pay INR 1,000.50." and "gross" not in out["reply"] and "deductions" not in out["reply"]
    empty = ask(_mgr_with(bot, data, _FixedHR(200, {"net_pay": None, "gross_pay": float("nan")})), "fab2", "what is my salary for August", emp=users["EMPLOYEE"])
    assert "nothing to show" in empty["reply"] and "INR" not in empty["reply"] and not any(ch.isdigit() for ch in empty["reply"].split("INR")[0].replace("2026", ""))


@pytest.mark.parametrize("text", ["what is my salary for August", "show my payslip for August"])
def test_when_the_hr_service_is_down_no_figure_is_made_up(bot, data, users, text):
    down = DownHR()
    out = ask(_mgr_with(bot, data, down), "down-" + text[:6], text, emp=users["EMPLOYEE"])
    assert out["source"] == "service_error" and "INR" not in out["reply"] and not any(ch.isdigit() for ch in out["reply"]) and len(down.calls) == 1


def test_a_month_without_a_payslip_gets_a_plain_answer_for_salary_too(mgr, hr, users):
    out = ask(mgr, "sal-404", "what is my salary for March", emp=users["EMPLOYEE"])
    assert out["intent"] == "salary_query" and out["source"] == "service" and "could not find a payslip for March 2026" in out["reply"] and "INR" not in out["reply"]
    other = ask(mgr, "sal-404b", f"show the net pay of {users['EMPLOYEE']} for March", "HR", users["HR"])
    assert "could not find a payslip for" in other["reply"] and "INR" not in other["reply"]
