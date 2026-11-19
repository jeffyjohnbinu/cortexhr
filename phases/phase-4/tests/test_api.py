"""Task 8 checks. Run:  pytest -v tests/test_api.py"""
import json
import shutil
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient  # noqa: E402

import anomaly_results as R  # noqa: E402
import nlu  # noqa: E402
from api.app import service  # noqa: E402
from api.app.main import app  # noqa: E402

DATA = ROOT / "03_Data" / "csv"

pytestmark = pytest.mark.usefixtures("fresh_models")      # see tests/conftest.py: models are saved with this machine's library versions


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def att():
    return pd.read_csv(DATA / "attendance_monthly_features.csv")


@pytest.fixture(scope="module")
def pay():
    return pd.read_csv(DATA / "payroll_monthly_features.csv")


@pytest.fixture(scope="module")
def task7():
    return pd.read_csv(ROOT / "reports" / "task7_anomaly_results.csv")


def payload(row) -> dict:
    d = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
    for k, v in d.items():
        if hasattr(v, "item"):
            d[k] = v.item()
    return d


def good_attendance(**kw):
    base = dict(employee_id="E1", month="2026-01-01", scheduled_days=20, present_days=19, paid_leave_days=1, avg_hours_worked=8.6)
    base.update(kw)
    return base


def good_payroll(**kw):
    base = dict(employee_id="E1", month="2026-01-01", monthly_fixed_gross=100000, payable_days=31, gross_pay=100000,
                total_deductions=12000, net_pay=88000, pf_employee=1800, professional_tax=200, tds=10000)
    base.update(kw)
    return base


def test_health_reports_model_versions(client):
    j = client.get("/v1/health").json()
    phase2 = {"attendance": R.ATT_MODEL, "payroll": R.PAY_MODEL, "chat": nlu.MODEL_VERSION}
    assert j["status"] == "ok" and {k: j["models"][k] for k in phase2} == phase2      # Task 17 lists four more models next to these three (tests/test_api_v1.py)


def test_attendance_flag_comes_back_in_the_official_format_and_matches_task7(client, att, task7):
    ids = task7[task7.reason_code == "NO_ATTENDANCE"].record_id.head(2)
    for rid in ids:
        r = client.post("/v1/anomaly/attendance", json=payload(att[att.attendance_feature_id == rid].iloc[0]))
        assert r.status_code == 200
        body = r.json()
        assert list(body) == R.OFFICIAL_COLUMNS
        want = task7[task7.record_id == rid].iloc[0]
        assert body["flagged"] == "Y" and body["reason_code"] == want.reason_code == "NO_ATTENDANCE"
        assert body["reason_text"] == want.reason_text and body["anomaly_score"] == want.anomaly_score
        assert body["money_at_risk"] is None and body["model_version"] == R.ATT_MODEL


def test_payroll_flags_match_the_task7_table_for_every_reason_code(client, pay, task7):
    pr = task7[(task7.source_dataset == R.PAY_SOURCE) & (task7.reason_code != "DUPLICATE_PAYMENT")]
    picks = pd.concat([pr.groupby("reason_code").head(1), pr.head(5)]).drop_duplicates("record_id")
    assert picks.reason_code.nunique() >= 6
    for _, want in picks.iterrows():
        r = client.post("/v1/anomaly/payroll", json=payload(pay[pay.payroll_item_id == want.record_id].iloc[0]))
        assert r.status_code == 200, r.text
        b = r.json()
        assert list(b) == R.OFFICIAL_COLUMNS
        assert (b["reason_code"], b["reason_text"], b["anomaly_score"]) == (want.reason_code, want.reason_text, want.anomaly_score)
        assert b["money_at_risk"] == pytest.approx(want.money_at_risk, abs=0.01)


def test_clean_rows_get_flagged_N_and_reason_none(client):
    a = client.post("/v1/anomaly/attendance", json=good_attendance()).json()
    p = client.post("/v1/anomaly/payroll", json=good_payroll()).json()
    assert (a["flagged"], a["reason_code"], a["money_at_risk"]) == ("N", "NONE", None)
    assert (p["flagged"], p["reason_code"], p["money_at_risk"]) == ("N", "NONE", 0.0)
    assert 0 <= a["anomaly_score"] <= 1 and 0 <= p["anomaly_score"] <= 1
    assert list(a) == list(p) == R.OFFICIAL_COLUMNS


BAD = {
    "missing required field": lambda: {k: v for k, v in good_payroll().items() if k != "net_pay"},
    "text in a number field": lambda: good_payroll(gross_pay="a lot"),
    "negative days": lambda: good_payroll(payable_days=-1),
    "impossible month": lambda: good_payroll(month="2026-13-45"),
    "misspelt extra field": lambda: good_payroll(grosspay=5),
    "bad overtime flag": lambda: good_payroll(overtime_eligible="maybe"),
    "negative money": lambda: good_payroll(tds=-5),
}


@pytest.mark.parametrize("name", list(BAD))
def test_bad_payroll_input_returns_a_clear_422(client, name):
    r = client.post("/v1/anomaly/payroll", json=BAD[name]())
    assert r.status_code == 422
    j = r.json()
    assert j["detail"] == "invalid input" and j["errors"] and all({"field", "problem", "type"} <= set(e) for e in j["errors"])


@pytest.mark.parametrize("bad", [good_attendance(avg_hours_worked=25), good_attendance(present_days=-1), good_attendance(scheduled_days=0),
                                 good_attendance(month="yesterday"), {k: v for k, v in good_attendance().items() if k != "employee_id"}])
def test_bad_attendance_input_returns_422(client, bad):
    assert client.post("/v1/anomaly/attendance", json=bad).status_code == 422


def test_422_never_repeats_the_salary_back(client):
    r = client.post("/v1/anomaly/payroll", json=good_payroll(monthly_fixed_gross=123456789.123, payable_days=-3))
    assert "123456789" not in r.text and "input" not in r.json()["errors"][0]


def test_suspicious_but_possible_values_are_scored_not_rejected(client):
    r = client.post("/v1/anomaly/payroll", json=good_payroll(net_pay=-5000, overtime_hours_paid=96, overtime_eligible="Y", overtime_pay=40000))
    assert r.status_code == 200 and r.json()["flagged"] == "Y"
    r = client.post("/v1/anomaly/attendance", json=good_attendance(present_days=5, wfh_days=9))
    assert r.status_code == 200 and r.json()["reason_code"] == "IMPOSSIBLE_RECORD"


def test_models_are_loaded_once_not_per_request(monkeypatch):
    calls = []
    real = service.joblib.load
    monkeypatch.setattr(service.joblib, "load", lambda *a, **k: (calls.append(str(a[0])), real(*a, **k))[1])
    with TestClient(app) as c:
        for _ in range(5):
            c.post("/v1/anomaly/payroll", json=good_payroll())
            c.post("/v1/anomaly/attendance", json=good_attendance())
    # Task 17 loads four more models at the same start-up; the rule is unchanged: every saved file is read once, never per request
    assert len(calls) == len(set(calls))
    assert {"attendance_detector.joblib", "intent_classifier.joblib", "payroll_detector.joblib"} <= {Path(c).name for c in calls}


def test_a_changed_model_file_is_refused(tmp_path):
    shutil.copytree(service.models_dir(), tmp_path / "models")
    f = tmp_path / "models" / "payroll_detector.joblib"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="does not match manifest"):
        service.load_models(tmp_path / "models")
    json.loads((tmp_path / "models" / "manifest.json").read_text())      # manifest itself untouched


def test_single_row_cannot_see_a_duplicate_but_a_batch_can(client, pay, task7):
    dup = task7[task7.reason_code == "DUPLICATE_PAYMENT"].iloc[0]
    row = pay[pay.payroll_item_id == dup.record_id].iloc[0]
    original = pay[(pay.employee_id == row.employee_id) & (pay.month == row.month) & (pay.payroll_item_id != dup.record_id)].iloc[0]
    alone = client.post("/v1/anomaly/payroll", json=payload(row)).json()
    assert alone["reason_code"] != "DUPLICATE_PAYMENT"
    batch = client.post("/v1/anomaly/payroll/batch", json={"rows": [payload(original), payload(row)]}).json()
    codes = {x["record_id"]: x["reason_code"] for x in batch["results"]}
    assert codes[dup.record_id] == "DUPLICATE_PAYMENT" and original.payroll_item_id not in codes


def test_batch_is_ranked_counted_and_in_official_format(client, pay, task7):
    ids = list(task7[task7.source_dataset == R.PAY_SOURCE].record_id.iloc[::12].head(20))
    rows = [payload(pay[pay.payroll_item_id == i].iloc[0]) for i in ids if "-D" not in i] + [good_payroll(payroll_item_id="CLEAN-1")]
    b = client.post("/v1/anomaly/payroll/batch", json={"rows": rows}).json()
    assert b["rows_received"] == len(rows) and b["rows_flagged"] == len(b["results"]) < len(rows)
    assert all(list(x) == R.OFFICIAL_COLUMNS and x["flagged"] == "Y" for x in b["results"])
    assert [x["result_id"] for x in b["results"]] == [f"AN-{i:04d}" for i in range(1, len(b["results"]) + 1)]
    assert "CLEAN-1" not in {x["record_id"] for x in b["results"]}


def test_batch_limits(client):
    assert client.post("/v1/anomaly/payroll/batch", json={"rows": [good_payroll()] * 1001}).status_code == 422
    assert client.post("/v1/anomaly/payroll/batch", json={"rows": []}).status_code == 422
    dup_ids = [good_payroll(payroll_item_id="SAME"), good_payroll(payroll_item_id="SAME")]
    assert client.post("/v1/anomaly/payroll/batch", json={"rows": dup_ids}).status_code == 422
    ok = client.post("/v1/anomaly/attendance/batch", json={"rows": [good_attendance()] * 1000})
    assert ok.status_code == 200 and ok.json()["rows_received"] == 1000


def test_attrition_endpoint_is_live_since_task_17(client):
    # this test used to say: stays 501 until its task. Task 14's risk scores are served now (tests/test_api_v1.py); an id outside the cohort is a clean 404.
    assert client.get("/v1/attrition/risk/E1").status_code == 404


# ---------------------------------------------------------------- Task 9: /v1/chat
def chat(client, message, **kw):
    return client.post("/v1/chat", json={"message": message, "session_id": "s-1", **kw})


def test_chat_answers_an_faq_question_with_intent_reply_and_source(client):
    r = chat(client, "how many casual leaves are allowed")
    assert r.status_code == 200
    j = r.json()
    original = {"intent", "reply", "slots", "confidence", "source", "fallback", "model_version"}        # the 7 fields of Task 9
    task10 = {"awaiting", "follow_up"}                                                                  # the 2 fields added in Task 10
    assert original <= set(j) and set(j) == original | task10                                           # all 7 still there, exactly 2 new ones, nothing else
    assert j["awaiting"] is None and j["follow_up"] is False                                            # an FAQ answer asks no question and is not a follow-up
    assert j["intent"] == "hr_policy_leave" and j["source"] == "faq:FAQ-01" and j["fallback"] is False
    assert "12 days per financial year" in j["reply"] and 0 <= j["confidence"] <= 1 and j["slots"] == {}
    assert j["model_version"] == nlu.MODEL_VERSION


def test_chat_understands_a_message_with_filler_and_a_typo(client):
    j = chat(client, "quick question: how long is the notice peirod urgently").json()
    assert j["intent"] == "notice_period_policy" and j["fallback"] is False and "30 days" in j["reply"]


def test_chat_says_it_is_not_sure_and_gives_the_hr_contact_for_nonsense(client):
    for text in ["asdkjh qwerty zxcv", "???", "lorem ipsum dolor sit amet", "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd", "\U0001f600\U0001f600"]:
        j = chat(client, text).json()
        assert j["fallback"] is True and j["source"] == "fallback" and nlu.HR_CONTACT in j["reply"] and j["intent"], text


def test_chat_never_answers_with_another_persons_pay(client):
    j = chat(client, "what is the salary of my colleague Priya").json()
    assert j["source"] == "refusal" and "cannot share" in j["reply"]
    assert not any(ch.isdigit() for ch in j["reply"])


def test_chat_does_not_pretend_to_look_up_personal_data_yet(client):
    j = chat(client, "show my leave balance").json()
    assert j["intent"] == "leave_balance" and j["source"] == "needs_data" and "cannot look up" in j["reply"]


@pytest.mark.parametrize("body", [
    {"message": "", "session_id": "s"}, {"message": "   ", "session_id": "s"}, {"message": "x" * 501, "session_id": "s"},
    {"message": "hi"}, {"message": "hi", "session_id": ""}, {"message": "hi", "session_id": "s", "user_role": "BOSS"},
    {"message": "hi", "session_id": "s", "extra": 1}, {"message": 123, "session_id": "s"}, {"message": None, "session_id": "s"},
])
def test_chat_bad_input_returns_422(client, body):
    r = client.post("/v1/chat", json=body)
    assert r.status_code == 422 and r.json()["detail"] == "invalid input"


def test_chat_422_does_not_repeat_the_message_back(client):
    r = client.post("/v1/chat", json={"message": "my secret salary is 987654", "session_id": "s", "user_role": "BOSS"})
    assert r.status_code == 422 and "987654" not in r.text


def test_chat_accepts_a_500_character_message_and_every_role(client):
    assert chat(client, "leave " * 83).status_code == 200
    for role in ("EMPLOYEE", "HR", "ADMIN"):
        assert chat(client, "hello", user_role=role).status_code == 200


def test_chat_replies_to_a_greeting_from_the_reply_table(client):
    j = chat(client, "hello").json()
    assert j["intent"] == "greet" and j["source"] == "template" and "HR assistant" in j["reply"]


# ---------------------------------------------------------------- models saved by other library versions
@pytest.mark.parametrize("lib,fake", [("pandas", "99.0.0"), ("numpy", "99.0.0"), ("scikit-learn", "0.1.0")])
def test_models_saved_by_other_library_versions_are_refused_with_the_fix_in_the_message(tmp_path, lib, fake):
    shutil.copytree(service.models_dir(), tmp_path / "models")
    m = json.loads((tmp_path / "models" / "manifest.json").read_text())
    m["libraries"][lib] = fake
    (tmp_path / "models" / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(RuntimeError) as e:
        service.load_models(tmp_path / "models")
    assert lib in str(e.value) and fake in str(e.value) and "python export_models.py" in str(e.value)


def test_a_model_file_that_cannot_be_unpickled_gives_a_readable_error_not_a_pandas_traceback(tmp_path):
    import hashlib
    shutil.copytree(service.models_dir(), tmp_path / "models")
    f = tmp_path / "models" / "attendance_detector.joblib"
    f.write_bytes(b"this is not a joblib file")
    m = json.loads((tmp_path / "models" / "manifest.json").read_text())
    m["files"]["attendance_detector.joblib"] = hashlib.sha256(f.read_bytes()).hexdigest()     # hash matches: only the unpickling fails
    (tmp_path / "models" / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match=r"Could not read attendance_detector.joblib.*python export_models.py"):
        service.load_models(tmp_path / "models")


def test_the_manifest_records_the_library_versions_that_saved_the_models():
    import numpy as np
    import sklearn
    m = json.loads((service.models_dir() / "manifest.json").read_text())
    assert m["libraries"]["pandas"] == pd.__version__ and m["libraries"]["numpy"] == np.__version__
    assert m["libraries"]["scikit-learn"] == sklearn.__version__ and service.library_problems(m["libraries"]) == []


def test_the_shipped_models_folder_either_loads_here_or_is_refused_with_the_fix():
    """models/ is tied to the library versions that saved it. On a matching machine it loads; on any other it must say how to fix it."""
    try:
        m = service.load_models(ROOT / "models")
        assert m.versions == {"attendance": R.ATT_MODEL, "payroll": R.PAY_MODEL, "chat": nlu.MODEL_VERSION}
    except RuntimeError as e:
        assert "python export_models.py" in str(e) and "pandas" in str(e).lower() or "scikit-learn" in str(e)


# ---------------------------------------------------------------- Task 10: /v1/chat with slots, memory, permissions and the mock HR service
@pytest.fixture(scope="module")
def mock_hr(client):
    """Point the running app's dialogue manager at the real mock_server.py code (in-process), so no second server is needed."""
    from hr_fakes import InProcessMock
    old = app.state.dialogue.hr
    app.state.dialogue.hr = InProcessMock()
    yield app.state.dialogue.hr
    app.state.dialogue.hr = old


@pytest.fixture(scope="module")
def demo_ids():
    u = pd.read_csv(ROOT / "05_Starter" / "mock_services" / "mock_data" / "demo_users.csv")
    return {"EMPLOYEE": u[u.role == "EMPLOYEE"].employee_id.iloc[0], "HR": u[u.role == "HR"].employee_id.iloc[0]}


def test_task10_chat_remembers_the_session_and_calls_the_hr_service_as_the_asker(client, mock_hr, demo_ids):
    e = demo_ids["EMPLOYEE"]
    a = chat(client, "how many casual leaves do I have left", session_id="t10-a", employee_id=e).json()
    b = chat(client, "and sick leave?", session_id="t10-a", employee_id=e).json()
    assert a["source"] == "service" and a["slots"] == {"leave_type": "CL"} and a["follow_up"] is False
    assert b["intent"] == "leave_balance" and b["slots"] == {"leave_type": "SL"} and b["follow_up"] is True and "SL" in b["reply"]
    assert mock_hr.calls and all(user == e for _, _, user in mock_hr.calls[-2:])


def test_task10_chat_asks_for_a_missing_month_then_answers(client, mock_hr, demo_ids):
    e = demo_ids["EMPLOYEE"]
    q = chat(client, "show my payslip", session_id="t10-b", employee_id=e).json()
    assert q["source"] == "clarify" and q["awaiting"] == "month"
    done = chat(client, "last month", session_id="t10-b", employee_id=e).json()
    assert done["intent"] == "payslip_status" and done["source"] == "service" and len(done["slots"]["month"]) == 7


def test_task10_chat_refuses_other_peoples_pay_even_to_hr_and_makes_no_call(client, mock_hr, demo_ids):
    n = len(mock_hr.calls)
    j = chat(client, "what is Priya Nair salary", session_id="t10-c", user_role="HR", employee_id=demo_ids["HR"]).json()
    assert j["intent"] == "salary_of_other" and j["source"] == "refusal" and len(mock_hr.calls) == n and not any(ch.isdigit() for ch in j["reply"])


def test_task10_chat_checks_roles_and_does_not_trust_the_role_in_the_request(client, mock_hr, demo_ids):
    n = len(mock_hr.calls)
    own = chat(client, "who is at risk of leaving in Sales", session_id="t10-d", employee_id=demo_ids["EMPLOYEE"]).json()
    lie = chat(client, "who is at risk of leaving in Sales", session_id="t10-e", user_role="HR", employee_id=demo_ids["EMPLOYEE"]).json()
    ok = chat(client, "who is at risk of leaving in Sales", session_id="t10-f", user_role="HR", employee_id=demo_ids["HR"]).json()
    assert own["source"] == "forbidden" and lie["source"] == "refusal" and ok["source"] == "service_unavailable" and len(mock_hr.calls) == n


def test_task10_chat_response_keeps_the_task9_fields_and_adds_two(client):
    j = chat(client, "hello").json()
    assert {"intent", "reply", "slots", "confidence", "source", "fallback", "model_version"} <= set(j) and j["awaiting"] is None and j["follow_up"] is False


@pytest.mark.parametrize("employee_id", ["", 5, "x" * 31])
def test_task10_chat_bad_employee_id_is_a_422(client, employee_id):
    assert client.post("/v1/chat", json={"message": "hi", "session_id": "s", "employee_id": employee_id}).status_code == 422


# ---------------------------------------------------------------- Task 19 assistant fixes, through the running app (real Task 17 models behind the chat)
def test_task19_chat_answers_attrition_headcount_and_pay_band_from_the_live_models(client, mock_hr, demo_ids):
    h = demo_ids["HR"]
    emp = str(app.state.v1.risk.index[0])
    risk = chat(client, f"attrition risk for {emp}", session_id="t19-a", user_role="HR", employee_id=h).json()
    assert risk["intent"] == "attrition_risk_query" and risk["source"] == "service" and emp in risk["reply"] and "AI-generated, for human review" in risk["reply"]
    head = chat(client, "headcount forecast for Engineering", session_id="t19-b", user_role="HR", employee_id=h).json()
    assert head["intent"] == "headcount_forecast" and head["source"] == "service" and "not connected" not in head["reply"] and head["slots"] == {"department": "Engineering"}
    ask = chat(client, "Show me the salary band for Data Scientist", session_id="t19-c", user_role="HR", employee_id=h).json()
    assert ask["intent"] == "salary_band_query" and ask["source"] == "clarify" and ask["awaiting"] == "pay_inputs"
    pay = chat(client, "band mid-point 1500000, market index 0.9, 5 years experience, level 3", session_id="t19-c", user_role="HR", employee_id=h).json()
    assert pay["source"] == "service" and "INR" in pay["reply"] and "not an offer" in pay["reply"]


def test_task19_chat_keeps_the_models_and_payslips_behind_the_verified_role(client, mock_hr, demo_ids):
    e, h = demo_ids["EMPLOYEE"], demo_ids["HR"]
    n = len(mock_hr.calls)
    for text in ["attrition risk for EMP-0188", "headcount forecast for Sales"]:
        assert chat(client, text, session_id="t19-d", employee_id=e).json()["source"] == "forbidden"
        assert chat(client, text, session_id="t19-e", user_role="HR", employee_id=e).json()["source"] == "refusal"
    assert chat(client, f"is the August payslip of {h} ready", session_id="t19-f", user_role="HR", employee_id=e).json()["source"] == "refusal"
    assert chat(client, f"is the August payslip of {h} ready", session_id="t19-g", employee_id=e).json()["source"] == "refusal"
    assert len(mock_hr.calls) == n
    ok = chat(client, f"is the August payslip of {e} ready", session_id="t19-h", user_role="HR", employee_id=h).json()
    assert ok["intent"] == "payslip_status" and ok["source"] == "service" and ok["reply"].startswith(f"Payslip for {e} for August 2026") and "net pay INR" in ok["reply"] and mock_hr.calls[-1][2] == h


def test_task19_a_salary_band_question_is_not_refused_but_another_persons_pay_still_is(client, mock_hr, demo_ids):
    h = demo_ids["HR"]
    band = chat(client, "Show me the salary band for Data Scientist", session_id="t19-i", user_role="HR", employee_id=h).json()
    assert band["intent"] == "salary_band_query" and band["source"] != "refusal"
    refused = chat(client, "what is Priya Nair salary", session_id="t19-j", user_role="HR", employee_id=h).json()
    assert refused["intent"] == "salary_of_other" and refused["source"] == "refusal"
