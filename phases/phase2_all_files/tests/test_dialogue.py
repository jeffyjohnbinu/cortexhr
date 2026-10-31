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
from hr_fakes import DownHR, InProcessMock  # noqa: E402

D = ROOT / "03_Data" / "csv"
TODAY = date(2026, 10, 30)                    # the mock HR data ends 2026-09, so 'last month' = 2026-09 exists
SECRET_WORDS = ("salary", "gross", "net_pay", "tds")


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


def test_a_payslip_reply_never_contains_amounts(mgr, hr, users):
    out = ask(mgr, "amt", "show my payslip for last month", emp=users["EMPLOYEE"])
    assert out["source"] == "service" and not any(w in out["reply"].lower() for w in ("net", "gross", "tds", "rs.")) and "₹" not in out["reply"]
    assert all(ch not in out["reply"] for ch in "₹$") and "2026" in out["reply"]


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
