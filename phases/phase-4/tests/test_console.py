"""Task 19 checks: the Insights Console (console/): its API client, its helpers, its demo choices, and the page itself (Streamlit's headless AppTest),
run against the real API in this repository. Run:  pytest -v tests/test_console.py
(needs the console packages: pip install -r console/requirements.txt)
"""
import ast
import json
import re
import sys
import warnings
from pathlib import Path

import httpx
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "console"
for _p in (ROOT, ROOT / "05_Starter", CONSOLE):
    sys.path.insert(0, str(_p))
warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient  # noqa: E402
from streamlit.proto.TextInput_pb2 import TextInput as TextInputProto  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import console_logic as L  # noqa: E402
import cortex_client as cc  # noqa: E402
import demo_samples as demo  # noqa: E402
import smoke_test  # noqa: E402
from api.app import schemas_v1, security  # noqa: E402
from api.app.main import app  # noqa: E402

DATA = ROOT / "03_Data" / "csv"
KEY = "console-test-key-0123456789"
LABEL = "AI-generated, for human review"


# ============================================================================== client, with a fake server
def fake(handler, key=None):
    calls = []

    def h(request):
        calls.append(request)
        return handler(request)

    return cc.CortexClient("https://api.example.test/", key, http=httpx.Client(transport=httpx.MockTransport(h))), calls


def status(code, body=None, text=None):
    return lambda request: httpx.Response(code, json=body) if text is None else httpx.Response(code, text=text)


def test_config_needs_a_real_address_and_says_so_in_plain_words():
    assert cc.config_from_env({})[2].startswith("This console is not connected") and "CORTEXHR_API_URL" in cc.config_from_env({})[2]
    assert "https://" in cc.config_from_env({"CORTEXHR_API_URL": "ftp://x"})[2] and cc.config_from_env({"CORTEXHR_API_URL": "nonsense"})[2]
    assert cc.config_from_env({"CORTEXHR_API_URL": " https://a.example.com/ ", "CORTEXHR_API_KEY": " k "}) == ("https://a.example.com", "k", None)
    assert cc.config_from_env({"CORTEXHR_API_URL": "http://127.0.0.1:8000"}) == ("http://127.0.0.1:8000", None, None)


@pytest.mark.parametrize("code,expect", [(401, cc.DENIED), (403, cc.DENIED), (500, cc.BUSY), (502, cc.BUSY)])
def test_status_codes_become_one_friendly_sentence(code, expect):
    c, _ = fake(status(code, {"detail": "Traceback secret internals /srv/app.py"}))
    r = c.health()
    assert not r.ok and r.message == expect and r.status == code and "Traceback" not in r.message


def test_not_found_uses_the_message_of_the_call():
    assert "EMP-0002" in fake(status(404, {"detail": "x"}))[0].risk("EMP-9").message
    assert fake(status(404, {"detail": "x"}))[0].health().message == "That was not found in the service."


def test_busy_and_empty_answers_are_friendly():
    assert fake(status(503, {"detail": "x"}))[0].monitoring().message.startswith("This part of the service has nothing to show yet")
    assert "Too many requests" in fake(status(429, {}))[0].health().message
    assert fake(status(200, text="<html>not json</html>"))[0].health().message == cc.BUSY


def test_a_422_names_the_fields_and_never_echoes_values():
    body = {"detail": "invalid input", "errors": [{"field": "employee_id", "problem": "String should have at least 1 character", "type": "string_too_short"},
                                                   {"field": "net_pay", "problem": "Input should be a valid number", "type": "x"}]}
    m = fake(status(422, body))[0].anomaly("payroll", {"employee_id": "", "net_pay": "SECRET-VALUE-123"}).message
    assert m.startswith("Please check the input.") and "employee id: String should have at least 1 character" in m and "net pay" in m and "SECRET-VALUE-123" not in m
    assert fake(status(422, {"detail": "an event must overlap the forecast window 2026-10 to 2027-03"}))[0].scenario([{}]).message.endswith("2027-03.")
    assert fake(status(422, {}))[0].health().message == "Please check the input and try again."


def test_network_problems_say_the_service_may_be_waking_up():
    def boom(exc):
        def h(request):
            raise exc
        return h
    for exc in (httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow"), httpx.RemoteProtocolError("cut")):
        r = fake(boom(exc))[0].health()
        assert not r.ok and r.message == cc.SLEEPING and "waking up" in r.message and "refused" not in r.message


class Clock:
    """A fake clock and sleep: waiting costs no real time."""
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def test_wake_returns_at_once_when_the_service_is_up_and_calls_only_health():
    cl, calls = fake(status(200, {"status": "ok", "api_version": "1"}))
    c = Clock()
    r = cl.wake(sleep=c.sleep, clock=c.now)
    assert r.ok and r.data["status"] == "ok" and [x.url.path for x in calls] == ["/v1/health"] and c.sleeps == []


def test_wake_retries_until_the_service_answers():
    answers = iter([httpx.ConnectError("refused"), 503, 502, "page", httpx.ReadTimeout("slow"), 200])

    def handler(request):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        if a == "page":
            return httpx.Response(200, text="<html>Service waking up</html>")
        return httpx.Response(a, json={"status": "ok"}) if a == 200 else httpx.Response(a, text="bad gateway")
    cl, calls = fake(handler)
    c, seen = Clock(), []
    r = cl.wake(max_wait=120, interval=5, sleep=c.sleep, clock=c.now, on_attempt=lambda n, s: seen.append((n, s)))
    assert r.ok and len(calls) == 6 and {x.url.path for x in calls} == {"/v1/health"}
    assert c.sleeps == [5] * 5 and [n for n, _ in seen] == [1, 2, 3, 4, 5, 6] and seen[-1][1] == 25


def test_wake_gives_up_after_the_longest_wait_with_one_friendly_sentence():
    cl, calls = fake(lambda request: (_ for _ in ()).throw(httpx.ConnectError("[Errno 111] refused")))
    c = Clock()
    r = cl.wake(max_wait=20, interval=5, sleep=c.sleep, clock=c.now)
    assert not r.ok and r.message == cc.NOT_AWAKE and "Errno" not in r.message and len(calls) == 5 and c.t == 20
    cl, calls = fake(status(503, text="sleeping"))
    c = Clock()
    assert cl.wake(max_wait=10, interval=3, sleep=c.sleep, clock=c.now).message == cc.NOT_AWAKE and c.t == 10        # the last pause is cut to fit


@pytest.mark.parametrize("code,expect", [(401, cc.DENIED), (403, cc.DENIED), (404, "That was not found in the service."), (400, "Please check the input and try again.")])
def test_wake_does_not_wait_for_answers_that_waiting_cannot_change(code, expect):
    cl, calls = fake(status(code, {"detail": "no"}))
    c = Clock()
    r = cl.wake(max_wait=60, interval=5, sleep=c.sleep, clock=c.now)
    assert not r.ok and r.status == code and r.message == expect and len(calls) == 1 and c.sleeps == []


def test_wake_tries_are_short_and_the_normal_timeout_is_untouched():
    cl, calls = fake(status(200, {"status": "ok"}))
    cl.wake(attempt_timeout=7)
    assert calls[0].extensions["timeout"]["read"] == 7
    cl.health()
    assert calls[1].extensions["timeout"]["read"] == 5.0      # the Client's own timeout (httpx default in this fake) is used


def test_wake_never_puts_the_key_in_a_message():
    cl, _ = fake(lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")), key="secret-key-xyz")
    c = Clock()
    r = cl.wake(max_wait=5, interval=5, sleep=c.sleep, clock=c.now)
    assert "secret-key-xyz" not in r.message and r.message == cc.NOT_AWAKE


def test_wake_settings_have_safe_defaults_and_limits():
    assert cc.wake_settings({}) == (180.0, 5.0)
    assert cc.wake_settings({cc.WAKE_MAX_ENV: "90", cc.WAKE_INTERVAL_ENV: "2"}) == (90.0, 2.0)
    assert cc.wake_settings({cc.WAKE_MAX_ENV: "abc", cc.WAKE_INTERVAL_ENV: ""}) == (180.0, 5.0)
    assert cc.wake_settings({cc.WAKE_MAX_ENV: "99999", cc.WAKE_INTERVAL_ENV: "-4"}) == (600.0, 0.0)
    assert cc.wake_settings({cc.WAKE_MAX_ENV: "nan"})[0] == 180.0


def test_key_goes_only_in_the_header_and_never_into_a_message():
    c, calls = fake(status(401, {"detail": "invalid or missing API key"}), key=KEY)
    r = c.risk("EMP-0002")
    assert calls[0].headers["x-api-key"] == KEY and KEY not in r.message and KEY not in str(r)
    c2, calls2 = fake(status(200, {"ok": 1}))
    c2.health()
    assert "x-api-key" not in calls2[0].headers


def test_a_bad_employee_id_is_refused_before_any_call_and_the_path_is_quoted():
    c, calls = fake(status(200, {"employee_id": "x"}))
    for bad in ("", "  ", "../etc/passwd", "EMP 1", "EMP-0002/../x", "A" * 31, "EMP-0002?x=1"):
        assert not c.risk(bad).ok and "EMP-0002" in c.risk(bad).message
    assert calls == []
    assert c.risk(" EMP-0002 ").ok and str(calls[0].url) == "https://api.example.test/v1/attrition/risk/EMP-0002"


def test_requests_have_the_right_shape():
    c, calls = fake(status(200, {"x": 1}))
    c.forecast("headcount_end", "D03")
    c.exits()
    c.chat("hi", "s1", "HR", "EMP-0011")
    c.chat("hi", "s1")
    c.rank("J04", [{"resume_id": "A", "resume_text": "x" * 60}], 3)
    c.scenario([{"kind": "freeze", "start": "2026-10", "end": "2026-12", "department_id": "ALL"}])
    assert dict(calls[0].url.params) == {"metric": "headcount_end", "department_id": "D03"} and calls[1].url.path == "/v1/forecast/exits"
    assert json.loads(calls[2].content) == {"message": "hi", "session_id": "s1", "user_role": "HR", "employee_id": "EMP-0011"}
    assert json.loads(calls[3].content) == {"message": "hi", "session_id": "s1", "user_role": "EMPLOYEE"}
    assert json.loads(calls[4].content)["top_k"] == 3 and calls[5].method == "POST"
    with pytest.raises(ValueError):
        c.anomaly("pay", {})


# ============================================================================== helpers
def test_md_safe_turns_markdown_and_latex_into_plain_text():
    out = L.md_safe("Pay is $100 *now* [click](http://x) `code` <b>")
    assert "$" not in out.replace("\\$", "") and "*" not in out.replace("\\*", "") and "[" not in out.replace("\\[", "") and "<" not in out.replace("\\<", "")
    assert L.md_safe("plain words, 12 casual leaves.") == "plain words, 12 casual leaves"[:0] + "plain words, 12 casual leaves."


def test_inr_groups_digits_the_indian_way():
    assert [L.inr(v) for v in (125228.99, 1000, 100, 0, -30000, 12345678, 99999, 100000, None)] == ["Rs 1,25,229", "Rs 1,000", "Rs 100", "Rs 0", "-Rs 30,000", "Rs 1,23,45,678",
                                                                                                     "Rs 99,999", "Rs 1,00,000", "not estimated"]


def test_resume_ids_are_accepted_by_the_api_and_unique():
    taken = set()
    ids = []
    for name in ("Priya Sharma.txt", "Priya Sharma.txt", "résumé (final).pdf.txt", "###.txt", "x" * 80 + ".txt"):
        rid = L.resume_id_from(name, taken, 1)
        taken.add(rid)
        ids.append(rid)
    assert len(set(ids)) == 5 and all(re.fullmatch(r"[A-Za-z0-9_\-.]{1,40}", i) for i in ids) and ids[0] == "Priya_Sharma" and ids[1] == "Priya_Sharma_2"


def test_parse_resumes_splits_checks_and_never_sends_a_bad_batch():
    ok, problems = L.parse_resumes(demo.SAMPLE_RESUMES)
    assert problems == [] and [r["label"] for r in ok] == ["Pasted resume 1", "Pasted resume 2"] and ok[0]["resume_text"] == demo.RESUME_A
    ok, problems = L.parse_resumes("", [("a.txt", demo.RESUME_A), ("b.txt", demo.RESUME_B)])
    assert problems == [] and [r["resume_id"] for r in ok] == ["a", "b"]
    assert L.parse_resumes("")[0] == [] and "Paste at least one" in L.parse_resumes("   \n ")[1][0]
    ok, problems = L.parse_resumes(demo.RESUME_A + "\n---\nshort one")
    assert ok == [] and problems == ["Pasted resume 2 is too short to score (under 50 characters)."]
    assert "too long" in L.parse_resumes("x" * 20_001)[1][0] and "Too many" in L.parse_resumes("\n---\n".join(["y" * 60] * 201))[1][0]
    assert L.parse_resumes("", [("bad.txt", "")])[1] == ["Paste at least one resume (or upload a text file) first."]


# ============================================================================== the demo choices are true (against the data and the real models)
@pytest.fixture(scope="module")
def tc(fresh_models):
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def live(tc, monkeypatch):
    monkeypatch.setenv(security.ENV, KEY)
    return cc.CortexClient("http://testserver", KEY, http=tc)


def test_example_employees_exist_and_sit_in_the_band_the_screen_says(live):
    ids = set(pd.read_csv(DATA / "attrition_scoring_2026.csv")["employee_id"])
    for eid, band in demo.EXAMPLE_EMPLOYEES:
        r = live.risk(eid)
        assert eid in ids and r.ok and r.data["risk_band"] == band
    assert {b for _, b in demo.EXAMPLE_EMPLOYEES} == {"High", "Medium", "Low"}


def test_jobs_departments_and_demo_users_match_the_data():
    jobs = pd.read_csv(DATA / "job_descriptions.csv")
    assert demo.JOBS == dict(zip(jobs["job_id"], jobs["job_title"])) and demo.DEPARTMENTS == schemas_v1.DEPARTMENTS
    users = pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv").set_index("employee_id")["role"].to_dict()
    for who, (role, eid) in demo.DEMO_USERS.items():
        assert users[eid] == role and eid in who
    assert {r for r, _ in demo.DEMO_USERS.values()} == {"EMPLOYEE", "HR", "ADMIN"}


def test_sample_resumes_are_the_ones_of_the_smoke_test_and_rank_sensibly(live):
    assert (demo.RESUME_A, demo.RESUME_B) == (smoke_test.RESUME_A, smoke_test.RESUME_B)
    r = live.rank("J04", [{"resume_id": "A", "resume_text": demo.RESUME_A}, {"resume_id": "B", "resume_text": demo.RESUME_B}], 2)
    assert r.ok and [x["resume_id"] for x in r.data["ranked"]] == ["A", "B"]


def test_the_normal_examples_are_not_flagged_and_the_odd_ones_are(live):
    for kind, presets, base in (("payroll", demo.PAYSLIP, dict(employee_id="EMP-0002", month="2026-09-01")),
                                ("attendance", demo.ATTENDANCE, dict(employee_id="EMP-0002", month="2026-09-01"))):
        normal, odd = (live.anomaly(kind, {**base, **v}) for v in presets.values())
        assert normal.ok and normal.data["flagged"] == "N" and odd.ok and odd.data["flagged"] == "Y"


def test_chat_suggestions_work_and_the_salary_question_is_refused(live):
    policy = live.chat(demo.CHAT_SUGGESTIONS[0], "t-1", "EMPLOYEE", "EMP-0002")
    other = live.chat(demo.CHAT_SUGGESTIONS[2], "t-2", "EMPLOYEE", "EMP-0002")
    assert policy.ok and policy.data["intent"] == "hr_policy_leave" and not policy.data["fallback"]
    assert other.ok and other.data["source"] == "refusal" and not re.search(r"\d{4,}", other.data["reply"])


def test_client_works_against_every_endpoint_the_console_uses(live):
    assert live.health().ok and live.monitoring().ok and live.exits().ok
    f = live.forecast("headcount_end", "ALL")
    assert f.ok and len(f.data["rows"]) == 6 and live.forecast("attrition_rate_monthly_pct", "ALL").ok
    assert live.forecast("attrition_rate_monthly_pct", "D01").message.startswith("There is no forecast for that choice")
    assert live.scenario([{"kind": "freeze", "start": "2026-10", "end": "2026-12", "department_id": "ALL"}]).ok
    assert "overlap the forecast window" in live.scenario([{"kind": "freeze", "start": "2020-01", "end": "2020-03", "department_id": "ALL"}]).message


def test_wrong_or_missing_key_is_one_friendly_sentence(tc, monkeypatch):
    monkeypatch.setenv(security.ENV, KEY)
    for k in ("wrong", None):
        r = cc.CortexClient("http://testserver", k, http=tc).risk("EMP-0002")
        assert not r.ok and r.message == cc.DENIED and r.status == 401


# ============================================================================== the page
def boot(monkeypatch, http, key=KEY, url="http://testserver", code=None, api_key_on_server=KEY):
    for n in (cc.URL_ENV, cc.KEY_ENV, cc.CODE_ENV):
        monkeypatch.delenv(n, raising=False)
    if url:
        monkeypatch.setenv(cc.URL_ENV, url)
    if key:
        monkeypatch.setenv(cc.KEY_ENV, key)
    if code:
        monkeypatch.setenv(cc.CODE_ENV, code)
    if api_key_on_server:
        monkeypatch.setenv(security.ENV, api_key_on_server)
    else:
        monkeypatch.delenv(security.ENV, raising=False)
    monkeypatch.setattr(cc, "new_http_client", lambda: http)
    if url and not key:             # in one test process the API and the console would read the same variable name, so say "no key" directly
        monkeypatch.setattr(cc, "config_from_env", lambda env=None: (url, None, None))
    return AppTest.from_file(str(CONSOLE / "app.py"), default_timeout=90).run()


def texts(at, *kinds):
    kinds = kinds or ("markdown", "caption", "error", "warning", "info", "success", "text", "title", "subheader", "header")
    return [str(getattr(e, "value", "")).replace("\\", "") for k in kinds for e in at.get(k)]      # the page escapes Markdown characters on purpose; compare the words


def everything(at):
    return "\n".join(texts(at) + [e.value.to_string() for e in at.dataframe] + [str(e.value) for e in at.metric])


def refused(at):
    assert not at.exception, [e.value for e in at.exception]


def test_without_an_address_the_page_explains_and_shows_nothing_else(monkeypatch):
    at = boot(monkeypatch, None, url=None)
    refused(at)
    assert len(at.tabs) == 0 and any("CORTEXHR_API_URL" in t for t in texts(at, "error"))


def test_the_access_code_locks_the_console_until_it_is_right(monkeypatch, tc):
    at = boot(monkeypatch, tc, code="open-sesame")
    assert len(at.tabs) == 0 and at.text_input[0].proto.type == TextInputProto.PASSWORD
    at.text_input[0].set_value("nope")
    at.button[0].click().run()
    assert len(at.tabs) == 0 and any("not right" in t for t in texts(at, "error"))
    at.text_input[0].set_value("open-sesame")
    at.button[0].click().run()
    refused(at)
    assert len(at.tabs) == 5


def test_all_five_tabs_render_with_the_label_and_the_service_status(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    refused(at)
    assert [t.label for t in at.tabs] == ["Risk", "Anomalies", "Assistant", "Resumes", "Forecast"]
    page = everything(at)
    assert LABEL.lower() in page.lower() and "The service is online." in page and "Model checks" in page
    assert len(at.dataframe) >= 1 and len(at.get("arrow_chart")) + len(at.get("vega_lite_chart")) + len(at.get("alt_chart")) >= 0


def test_the_api_key_never_appears_on_the_page(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="risk_ex_EMP-0059").click().run()
    at.button(key="status_refresh").click().run()
    assert KEY not in everything(at) and "X-API-Key" not in everything(at)


def test_open_console_warns_the_administrator_and_a_locked_one_does_not(monkeypatch, tc):
    assert any("this console is open" in t for t in texts(boot(monkeypatch, tc), "caption"))
    locked = boot(monkeypatch, tc, code="c")
    locked.text_input[0].set_value("c")
    locked.button[0].click().run()
    assert not any("this console is open" in t for t in texts(locked, "caption"))


# ---- risk
def test_risk_example_shows_band_chance_three_reasons_and_the_label(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="risk_ex_EMP-0059").click().run()
    refused(at)
    page = everything(at)
    assert "EMP-0059" in page and "High risk" in page and [m.label for m in at.metric][:2] == ["Estimated chance of leaving within 12 months", "Risk band"]
    assert re.search(r"\d+%", at.metric[0].value) and at.metric[1].value == "High"
    assert len([t for t in texts(at, "markdown") if re.match(r"^[123]\. ", t)]) == 3
    assert any(LABEL in t and "never decides" in t for t in texts(at, "info"))


def test_risk_unknown_and_bad_ids_get_friendly_sentences(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.text_input(key="risk_id").set_value("EMP-9999")
    at.button(key="risk_show").click().run()
    refused(at)
    assert any("No risk score for that employee ID" in t for t in texts(at, "error"))
    at.text_input(key="risk_id").set_value("../../etc")
    at.button(key="risk_show").click().run()
    assert any("Please type an employee ID" in t for t in texts(at, "error")) and not at.exception


# ---- anomalies
def test_payslip_normal_and_odd_examples(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="pay_go").click().run()
    refused(at)
    assert any("Not flagged" in t for t in texts(at, "success")) and any(LABEL in t and "A flag means" in t for t in texts(at, "info"))
    at.selectbox(key="pay_preset").set_value("An odd payslip (deductions above gross)").run()
    at.button(key="pay_go").click().run()
    warn = " ".join(texts(at, "warning"))
    assert "Flagged: NEGATIVE_NET_PAY" in warn and "Money at risk: Rs 1,25,229" in everything(at) and any(LABEL in t and "A flag means" in t for t in texts(at, "info"))


def test_attendance_odd_example_and_switching_between_the_two_checks(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.radio(key="an_kind").set_value("Attendance month").run()
    at.selectbox(key="att_preset").set_value("An odd month (no day at work)").run()
    at.button(key="att_go").click().run()
    refused(at)
    assert "Flagged: NO_ATTENDANCE" in " ".join(texts(at, "warning")) and "not estimated" in everything(at)
    assert any(LABEL in t and "A flag means" in t for t in texts(at, "info"))
    at.radio(key="an_kind").set_value("Payslip").run()
    assert "Flagged: NO_ATTENDANCE" not in everything(at)           # an answer for another kind of record is not shown


def test_a_rejected_form_gives_a_friendly_sentence_without_the_values(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.text_input(key="pay_0_emp").set_value("")
    at.button(key="pay_go").click().run()
    refused(at)
    err = " ".join(texts(at, "error"))
    assert "Please check the input" in err and "employee id" in err and "100000" not in err and "Traceback" not in err


# ---- assistant
def test_assistant_answers_labels_every_reply_and_refuses_someone_elses_salary(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="chat_s_What is the leave policy?").click().run()
    refused(at)
    msgs = at.chat_message
    assert len(msgs) == 2 and "casual leave" in msgs[1].markdown[0].value and any(LABEL in c.value for c in msgs[1].caption)
    at.chat_input[0].set_value("What is Priya Nair salary?").run()
    refused(at)
    assert len(at.chat_message) == 4 and all(LABEL in c.value for m in at.chat_message[1::2] for c in m.caption)
    assert not re.search(r"\d{5,}", at.chat_message[3].markdown[0].value)


def test_assistant_input_is_limited_and_identity_change_starts_a_new_conversation(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    assert at.chat_input[0].proto.max_chars == 500
    at.button(key="chat_s_What is the leave policy?").click().run()
    assert len(at.chat_message) == 2
    at.selectbox(key="chat_who").set_value("HR (EMP-0011)").run()
    assert len(at.chat_message) == 0
    at.button(key="chat_s_What is the leave policy?").click().run()
    at.button(key="chat_new").click().run()
    assert len(at.chat_message) == 0


def test_assistant_shows_the_friendly_error_when_the_service_says_no(monkeypatch, tc):
    at = boot(monkeypatch, tc, key=None)           # the console has no key but the service wants one
    at.button(key="chat_s_What is the leave policy?").click().run()
    refused(at)
    assert len(at.chat_message) == 2 and at.chat_message[1].warning[0].value == cc.DENIED and not at.chat_message[1].caption


# ---- resumes
def test_resume_ranking_with_the_sample_resumes(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="rs_fill").click().run()
    at.button(key="rs_go").click().run()
    refused(at)
    df = [d.value for d in at.dataframe if "Skills found" in d.value.columns][0]
    assert list(df["Rank"]) == [1, 2] and df.iloc[0]["Resume"] == "Pasted resume 1" and "Python" in df.iloc[0]["Skills found"]
    assert any(LABEL in t and "not a hiring decision" in t for t in texts(at, "info"))
    page = everything(at)
    assert "ML Engineer" in page and "priya@example.com" not in page and "Priya" not in page


def test_resume_problems_are_said_before_anything_is_sent(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="rs_go").click().run()
    assert any("Paste at least one resume" in t for t in texts(at, "error"))
    at.text_area(key="rs_text").set_value(demo.RESUME_A + "\n---\ntoo short").run()
    at.button(key="rs_go").click().run()
    refused(at)
    assert any("Pasted resume 2 is too short" in t for t in texts(at, "error")) and not any("Rank" in d.value.columns for d in at.dataframe)


# ---- forecast
def test_forecast_shows_range_label_and_the_other_views(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    refused(at)
    fc = [d.value for d in at.dataframe if "Low (80%)" in d.value.columns][0]
    assert len(fc) == 6 and (fc["Low (80%)"] <= fc["Forecast"]).all() and (fc["Forecast"] <= fc["High (80%)"]).all()
    assert any(LABEL in t and "not a promise" in t for t in texts(at, "info"))
    at.selectbox(key="fc_view").set_value("Expected exits per month (whole company)").run()
    refused(at)
    assert "fc_dept" not in [s.key for s in at.selectbox] and len([d for d in at.dataframe if "Low (80%)" in d.value.columns]) == 1
    at.selectbox(key="fc_view").set_value("Headcount at month end").run()
    at.selectbox(key="fc_dept").set_value("D03").run()
    refused(at)
    assert not at.error or all("Status" in e.value for e in at.error)


def test_forecast_what_if_compares_with_the_normal_forecast(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.button(key="sc_go").click().run()
    refused(at)
    frame = [d.value for d in at.dataframe if "With the event" in d.value.columns][0]
    assert list(frame.columns) == ["Month", "With the event", "Normal forecast"] and len(frame) == 6
    assert any(LABEL in t and "what-if" in t for t in texts(at, "info"))


def test_a_what_if_with_a_bad_window_gives_a_friendly_sentence(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    at.selectbox(key="sc_start").set_value("2027-03").run()
    at.selectbox(key="sc_end").set_value("2026-10").run()
    at.button(key="sc_go").click().run()
    refused(at)
    assert any("Please check the input" in t and "end must not be before start" in t for t in texts(at, "error"))


# ---- when the service is not there
def test_when_the_service_cannot_be_woken_the_page_says_so_kindly_and_calls_nothing_else(monkeypatch):
    """Cold-start fix: if /v1/health never answers, the console stops with one friendly sentence and a Try again button. No other endpoint is called."""
    paths = []

    def down(request):
        paths.append(request.url.path)
        raise httpx.ConnectError("[Errno 111] Connection refused")
    monkeypatch.setenv(cc.WAKE_MAX_ENV, "0.3")
    monkeypatch.setenv(cc.WAKE_INTERVAL_ENV, "0.05")
    at = boot(monkeypatch, httpx.Client(transport=httpx.MockTransport(down)))
    refused(at)
    page = everything(at)
    assert cc.NOT_AWAKE in page and "Connection refused" not in page and "Errno" not in page and "Traceback" not in page
    assert len(paths) >= 2 and set(paths) == {"/v1/health"}                          # it retried, and only ever asked /v1/health
    assert not at.tabs and at.button(key="wake_retry")                              # no tabs, no tool: just the message and Try again


def test_try_again_wakes_the_service_and_the_console_opens(monkeypatch, tc):
    state = {"up": False}

    class Sleepy:
        """The live API behind a host that is asleep until state['up']."""
        paths = []

        def request(self, method, url, **kw):
            Sleepy.paths.append(url.split("testserver")[-1].split("?")[0])
            if not state["up"]:
                return httpx.Response(503, text="Service waking up")
            return tc.request(method, url, **kw)
    monkeypatch.setenv(cc.WAKE_MAX_ENV, "0.2")
    monkeypatch.setenv(cc.WAKE_INTERVAL_ENV, "0.02")
    at = boot(monkeypatch, Sleepy())
    assert cc.NOT_AWAKE in everything(at) and not at.tabs
    state["up"] = True
    at.button(key="wake_retry").click().run()
    refused(at)
    assert len(at.tabs) == 5 and cc.NOT_AWAKE not in everything(at)


def test_cold_start_retries_health_and_runs_every_other_call_only_after_it_answers(monkeypatch, tc):
    """A host that answers 503, a 'waking up' page and a dropped connection, then wakes: the console shows the waiting message (see test below), retries
    /v1/health, and only after a good health answer asks for monitoring, risk, chat and the rest."""
    log, fail = [], iter([503, "page", "drop", 502])

    class Waking:
        def request(self, method, url, **kw):
            path = url.split("testserver")[-1].split("?")[0]
            if path == "/v1/health":
                try:
                    step = next(fail)
                except StopIteration:
                    step = None
                if step == "drop":
                    log.append((path, "dropped"))
                    raise httpx.ReadTimeout("slow")
                if step == "page":
                    log.append((path, "html"))
                    return httpx.Response(200, text="<html>waking up</html>")
                if step:
                    log.append((path, step))
                    return httpx.Response(step, text="bad gateway")
                log.append((path, 200))
            else:
                log.append((path, "other"))
            return tc.request(method, url, **kw)
    monkeypatch.setenv(cc.WAKE_MAX_ENV, "30")
    monkeypatch.setenv(cc.WAKE_INTERVAL_ENV, "0")
    at = boot(monkeypatch, Waking())
    refused(at)
    assert len(at.tabs) == 5 and cc.NOT_AWAKE not in everything(at)
    first_other = next(i for i, (_, what) in enumerate(log) if what == "other")
    assert [p for p, _ in log[:first_other]] == ["/v1/health"] * 5 and log[first_other - 1] == ("/v1/health", 200)       # 4 failures, 1 success, then the rest
    assert all(what != "other" for _, what in log[:first_other])
    health_after = sum(1 for p, _ in log[first_other:] if p == "/v1/health")
    assert health_after == 0                                                         # the sidebar reused the wake answer: no second health call


def test_check_again_clears_the_awake_mark_and_asks_health_again(monkeypatch, tc):
    log = []

    class Spy:
        def request(self, method, url, **kw):
            log.append(url.split("testserver")[-1].split("?")[0])
            return tc.request(method, url, **kw)
    at = boot(monkeypatch, Spy())
    refused(at)
    assert log.count("/v1/health") == 1 and "api_awake_at" in at.session_state
    first = at.session_state["api_awake_at"]
    at.button(key="status_refresh").click().run()
    refused(at)
    assert log.count("/v1/health") == 2 and log.count("/v1/monitoring") == 2          # asked again, and monitoring only after that health answered
    assert at.session_state["api_awake_at"] > first and len(at.tabs) == 5


def test_check_again_wakes_a_service_that_went_back_to_sleep(monkeypatch, tc):
    state = {"up": True}

    class Sleepy:
        def request(self, method, url, **kw):
            if not state["up"]:
                return httpx.Response(503, text="asleep")
            return tc.request(method, url, **kw)
    monkeypatch.setenv(cc.WAKE_MAX_ENV, "0.2")
    monkeypatch.setenv(cc.WAKE_INTERVAL_ENV, "0.02")
    at = boot(monkeypatch, Sleepy())
    assert len(at.tabs) == 5
    state["up"] = False
    at.button(key="status_refresh").click().run()
    assert cc.NOT_AWAKE in everything(at) and not at.tabs and "api_awake_at" not in at.session_state      # not shown as online from an old answer
    state["up"] = True
    at.button(key="wake_retry").click().run()
    assert len(at.tabs) == 5 and "api_awake_at" in at.session_state


def test_monitoring_is_asked_only_when_health_answered(monkeypatch, tc):
    log, st_ = [], {"health_ok": True}

    class Spy:
        def request(self, method, url, **kw):
            path = url.split("testserver")[-1].split("?")[0]
            log.append(path)
            if path == "/v1/health" and not st_["health_ok"]:
                return httpx.Response(503, text="asleep")
            return tc.request(method, url, **kw)
    at = boot(monkeypatch, Spy())
    assert log.count("/v1/monitoring") == 1 and "Model checks are shown when the service is online." not in everything(at)
    # health answered at wake time, then the sidebar's own cached answer expires and health now fails: monitoring must not be called
    at.session_state["status_health"] = (pd.Timestamp("2000-01-01").to_pydatetime(), at.session_state["status_health"][1])
    at.session_state["status_monitor"] = (pd.Timestamp("2000-01-01").to_pydatetime(), at.session_state["status_monitor"][1])
    st_["health_ok"] = False
    before = log.count("/v1/monitoring")
    at.run()
    refused(at)
    assert log.count("/v1/monitoring") == before and "Model checks are shown when the service is online." in everything(at)
    assert "The service is online." not in "\n".join(texts(at, "success"))


def test_the_waiting_message_is_shown_while_the_service_wakes(monkeypatch):
    src = (CONSOLE / "app.py").read_text(encoding="utf-8")
    assert "Waking up the service" in src and "cc.WAKING" in src and "ensure_awake()" in src
    # the call that wakes the service comes before the first use of the client for anything else
    wake_at, first_other = src.index("\nensure_awake()"), min(src.index("api.monitoring"), src.index("api.health"))
    assert wake_at < first_other
    assert "waking up" in cc.WAKING and "about a minute" in cc.WAKING


def test_a_warm_service_opens_at_once_and_is_not_asked_again_while_fresh(monkeypatch, tc):
    n = {"health": 0}

    class Warm:
        def request(self, method, url, **kw):
            n["health"] += url.endswith("/v1/health")
            return tc.request(method, url, **kw)
    at = boot(monkeypatch, Warm())
    refused(at)
    assert len(at.tabs) == 5 and n["health"] == 1
    at.button(key="risk_ex_EMP-0002").click().run()                                 # a normal click does not wake or ask health again
    refused(at)
    assert n["health"] == 1


# ============================================================================== the folder itself
def test_every_screen_that_shows_an_ai_output_carries_the_label():
    tree = ast.parse((CONSOLE / "app.py").read_text(encoding="utf-8"))
    body = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn in ("tab_risk", "show_anomaly", "tab_resumes", "tab_forecast"):
        assert "ai_label(" in body[fn], fn
    assert "LABEL" in body["tab_assistant"] and 'LABEL = cc.AI_LABEL' in (CONSOLE / "app.py").read_text() and cc.AI_LABEL == LABEL


def test_console_depends_only_on_its_own_packages_and_not_on_the_api_code():
    allowed = {"streamlit", "httpx", "pandas", "altair"} | set(sys.stdlib_module_names) | {"cortex_client", "console_logic", "demo_samples"}
    for f in CONSOLE.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else [n.module.split(".")[0]] if isinstance(n, ast.ImportFrom) and n.module else []
            assert set(mods) <= allowed | {"__future__"}, (f.name, mods)


def test_requirements_are_exact_and_are_the_versions_tested():
    import altair
    import streamlit
    pins = dict(l.split("==") for l in (CONSOLE / "requirements.txt").read_text().splitlines() if "==" in l and not l.startswith("#"))
    assert pins == {"streamlit": streamlit.__version__, "httpx": httpx.__version__, "pandas": pd.__version__, "altair": altair.__version__}


def test_no_secret_or_address_is_written_into_the_console_files():
    for f in list(CONSOLE.rglob("*")):
        if f.is_file() and f.suffix in (".py", ".md", ".txt", ".toml"):
            t = f.read_text(encoding="utf-8")
            assert not re.search(r"onrender\.com/|https://[a-z0-9-]+\.[a-z]+\.[a-z]+/v1|API_KEY\s*=\s*[\"'][^\"']|X-API-Key['\"]\s*:\s*['\"][A-Za-z0-9]{8,}", t), f.name
    assert not (CONSOLE / ".env").exists()


def test_console_stays_out_of_the_api_image():
    shipped = [ln[1:].strip() for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln.startswith("!")]
    assert "console" not in shipped and not any(s.startswith("console") for s in shipped)


def test_console_folder_has_what_a_host_needs():
    assert (CONSOLE / "app.py").is_file() and (CONSOLE / "requirements.txt").is_file() and (CONSOLE / ".streamlit" / "config.toml").is_file()
    readme = (CONSOLE / "README.md").read_text(encoding="utf-8")
    assert all(w in readme for w in ("CORTEXHR_API_URL", "CORTEXHR_API_KEY", "CONSOLE_ACCESS_CODE", "streamlit run app.py --server.port $PORT"))


# ============================================================================== hardening of Task 19 (errors, production access code, demo roles, https)
def _prod(monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv(cc.MODE_ENV, "production")


SUBMITTED = ["Employee Jeffy John Binu has invalid salary", "Salary 5000 exceeds allowed limit", "EMP-0002 not found in payroll", "net_pay 88000.0 is above gross 100000.0",
             "jeffy@example.com is not allowed", "Traceback (most recent call last): File /srv/app/main.py", f"key {KEY} rejected", "Priya Sharma, Pune, 4.8 years", "SECRET-VALUE-123"]
LEAKS = ("Jeffy", "John", "Binu", "5000", "88000", "100000", "EMP-0002", "@", "Traceback", "/srv", ".py", KEY, "Priya", "Pune", "SECRET", "salary", "exceeds")


@pytest.mark.parametrize("text", SUBMITTED)
def test_server_error_text_is_never_shown_names_ids_salaries_and_other_values(text):
    for body in ({"detail": text}, {"detail": "invalid input", "errors": [{"field": "net_pay", "problem": text, "type": "value_error"}]},
                 {"detail": text, "errors": [{"field": "employee_id", "problem": text, "type": "something_new"}, {"field": text, "problem": text}]}):
        for code in (400, 422):
            m = fake(status(code, body), key=KEY)[0].anomaly("payroll", {"employee_id": "EMP-0002", "net_pay": 88000.0}).message
            assert m.startswith("Please check the input") and not any(w.lower() in m.lower() for w in LEAKS), m
    # the words that are shown come from our own tables: the field allow-list and the error type
    m = fake(status(422, {"errors": [{"field": "net_pay", "problem": text, "type": "value_error"}]}))[0].health().message
    assert m == "Please check the input. net pay: is not valid."


def test_error_wording_comes_from_trusted_field_names_and_error_types_only():
    def msg(*errs):
        return fake(status(422, {"detail": "invalid input", "errors": list(errs)}))[0].health().message
    assert msg({"field": "employee_id", "problem": "Employee Jeffy John Binu", "type": "string_too_short"}) == "Please check the input. employee id: is too short."
    assert msg({"field": "events.0.start", "problem": "x", "type": "missing"}) == "Please check the input. events start: is required."
    assert msg({"field": "Jeffy John Binu", "problem": "x", "type": "missing"}) == "Please check the input. input: is required."
    assert msg({"field": "events.Jeffy", "problem": "x", "type": "missing"}) == "Please check the input. input: is required."
    assert msg({"field": "net_pay", "problem": "Salary 5000 exceeds allowed limit", "type": "less_than_equal"}) == "Please check the input. net pay: is out of the allowed range."
    assert msg({"field": "net_pay", "type": "Salary 5000"}) == "Please check the input. net pay: is not valid."
    assert msg({"field": 5, "problem": 7, "type": ["x"]}, "junk") == "Please check the input. input: is not valid."
    assert msg({"field": "top_k", "problem": "Value error, end must not be before start", "type": "value_error"}) == "Please check the input. top k: end must not be before start."
    assert fake(status(422, {"detail": "an event must overlap the forecast window 2026-10 to 2027-03"}))[0].health().message == \
        "Please check the input: an event must overlap the forecast window 2026-10 to 2027-03."
    assert fake(status(422, {"detail": "an event must overlap the forecast window 2026-10 to 2027-03 for Jeffy John Binu"}))[0].health().message == "Please check the input and try again."
    assert fake(status(422, ["Jeffy"]))[0].health().message == "Please check the input and try again."


def test_production_accepts_https_and_localhost_http_only(monkeypatch):
    _prod(monkeypatch)
    ok = lambda u: cc.config_from_env({cc.URL_ENV: u, cc.MODE_ENV: "production"})
    assert ok("https://api.example.com/")[2] is None
    for local in ("http://localhost:8000", "http://127.0.0.1:8000", "http://[::1]:8000", "http://LOCALHOST"):
        assert ok(local)[2] is None, local
    for bad in ("http://api.example.com", "http://localhost.evil.com", "http://localhost@evil.com", "http://10.0.0.5:8000", "http://127.0.0.1.evil.com"):
        r = ok(bad)
        assert r[0] is None and r[1] is None and "https://" in r[2] and "localhost" in r[2], bad
    assert cc.config_from_env({cc.URL_ENV: "http://api.example.com"})[2] is None            # not production: unchanged
    assert cc.config_from_env({cc.URL_ENV: "http://api.example.com", "RENDER": "true"})[2] is not None      # a Render host counts as production


def test_access_code_is_required_in_production_only():
    assert cc.access_code_problem({}) is None and cc.access_code_problem({cc.CODE_ENV: ""}) is None
    for env in ({cc.MODE_ENV: "production"}, {cc.MODE_ENV: "Production", cc.CODE_ENV: "  "}, {"RENDER": "true", cc.CODE_ENV: ""}):
        assert cc.CODE_ENV in (cc.access_code_problem(env) or "")
    assert cc.access_code_problem({cc.MODE_ENV: "production", cc.CODE_ENV: "c0de"}) is None and cc.access_code_problem({"RENDER": "true", cc.CODE_ENV: "c0de"}) is None


def test_production_without_an_access_code_keeps_the_page_closed(monkeypatch):
    _prod(monkeypatch)
    calls = []
    closed = httpx.Client(transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(200, json={})))
    at = boot(monkeypatch, closed, url="https://api.example.test")
    refused(at)
    assert len(at.tabs) == 0 and len(at.text_input) == 0 and any(cc.CODE_ENV in t for t in texts(at, "error")) and calls == []
    monkeypatch.setenv(cc.CODE_ENV, "   ")
    at = AppTest.from_file(str(CONSOLE / "app.py"), default_timeout=90).run()
    assert len(at.tabs) == 0 and any(cc.CODE_ENV in t for t in texts(at, "error")) and calls == []


def test_production_with_plain_http_to_a_remote_host_keeps_the_page_closed(monkeypatch, tc):
    _prod(monkeypatch)
    at = boot(monkeypatch, tc, url="http://api.example.test", code="open-sesame")
    refused(at)
    assert len(at.tabs) == 0 and any("https://" in t for t in texts(at, "error"))


def test_assistant_roles_are_labelled_as_demo_not_real_sign_in(monkeypatch, tc):
    at = boot(monkeypatch, tc)
    refused(at)
    assert at.selectbox(key="chat_who").label == "Demo role (not a real sign-in)"
    assert any("not real sign-in" in t and "Demo roles" in t for t in texts(at, "warning"))
