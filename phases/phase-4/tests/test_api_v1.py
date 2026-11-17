"""Task 17 checks: one live API for all six models. In-process tests of every endpoint (answers equal what the Task 11 to 16 code gives, bad input is a clean 422,
the API key is enforced, nothing personal is echoed), start-up safety (hash and library checks, every model read once), the container files, and a real
two-process service (API + mock HR service) started from the exact file set the Docker image contains, then checked with smoke_test.py.
Run:  pytest -v tests/test_api_v1.py
"""
import ast
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "05_Starter"):
    sys.path.insert(0, str(_p))
warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient  # noqa: E402

import attrition_model as A  # noqa: E402
import attrition_risk as RISK  # noqa: E402
import forecast as FC  # noqa: E402
import pay_model as PM  # noqa: E402
import resume_rank as RR  # noqa: E402
import smoke_test as SMOKE  # noqa: E402
from api.app import live, security  # noqa: E402
from api.app.main import app  # noqa: E402

DATA = ROOT / "03_Data" / "csv"
KEY = "unit-test-key-0123456789"
pytestmark = pytest.mark.usefixtures("fresh_models")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def keyed(monkeypatch):
    monkeypatch.setenv(security.ENV, KEY)
    return {"X-API-Key": KEY}


PAYROLL = dict(employee_id="E1", month="2026-01-01", monthly_fixed_gross=100000, payable_days=31, gross_pay=100000, total_deductions=12000, net_pay=88000, pf_employee=1800, professional_tax=200, tds=10000)
ATTENDANCE = dict(employee_id="E1", month="2026-01-01", scheduled_days=20, present_days=19, paid_leave_days=1, avg_hours_worked=8.6)
PAY = dict(band_mid_2026=500000, market_index=0.4676, prior_experience_years=0.0, job_level=1)
RESUME_BODY = {"job_id": "J04", "resumes": [{"resume_id": "A", "resume_text": SMOKE.RESUME_A}, {"resume_id": "B", "resume_text": SMOKE.RESUME_B}], "top_k": 2}
PROTECTED = [("GET", "/v1/attrition/risk/EMP-0002", None), ("POST", "/v1/anomaly/payroll", PAYROLL), ("POST", "/v1/anomaly/attendance", ATTENDANCE),
             ("POST", "/v1/anomaly/payroll/batch", {"rows": [PAYROLL]}), ("POST", "/v1/chat", {"message": "hello", "session_id": "t-1"}),
             ("POST", "/v1/resumes/rank", RESUME_BODY), ("POST", "/v1/pay/recommend", PAY), ("POST", "/v1/pay/recommend/batch", {"rows": [PAY]})]
OPEN = [("GET", "/v1/health", None), ("GET", "/v1/forecast", None), ("GET", "/v1/forecast/exits", None), ("GET", "/", None),
        ("POST", "/v1/forecast/scenario", {"events": [{"kind": "freeze", "start": "2026-10", "end": "2026-12"}]})]


def send(c, method, path, body=None, headers=None):
    return c.request(method, path, json=body, headers=headers or {})


# ---------------------------------------------------------------- health and the demo page
def test_health_lists_all_seven_models_and_says_what_is_open(client):
    j = client.get("/v1/health").json()
    man = json.loads((ROOT / "models" / "release_manifest.json").read_text())
    assert j["status"] == "ok" and j["api_version"] == "1.0.0" and j["auth"] == "disabled" and j["mock_hr"] == "not_configured"
    assert set(j["models"]) == {"attendance", "payroll", "chat", "attrition", "pay_band", "resume_ranker", "forecast"}
    assert {k: j["models"][k] for k in man["model_versions"]} == man["model_versions"]


def test_health_turns_degraded_when_the_mock_hr_service_is_down(client, monkeypatch):
    monkeypatch.setenv("CORTEXHR_MOCK_URL", "http://127.0.0.1:9")            # nothing listens on port 9
    j = client.get("/v1/health").json()
    assert j["status"] == "degraded" and j["mock_hr"] == "down"
    assert client.get("/v1/health").status_code == 200                        # still 200: the platform must not kill the API because the HR service is down


def test_demo_page_is_served_and_labelled(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "AI-generated, for human review" in r.text and "/v1/forecast" in r.text
    assert "X-API-Key" not in r.text and "CORTEXHR_API_KEY" not in r.text and not re.search(r"(?i)password|secret", r.text)   # a public page never carries or sends a key
    assert not re.search(r"[A-Za-z0-9_\-]{32,}", re.sub(r"https?://\S+", "", r.text))                                    # and no long token-like string


# ---------------------------------------------------------------- the API key
@pytest.mark.parametrize("method,path,body", PROTECTED)
def test_protected_endpoints_need_the_key_when_one_is_set(client, keyed, method, path, body):
    assert send(client, method, path, body).status_code == 401
    r = send(client, method, path, body, {"X-API-Key": "wrong"})
    assert r.status_code == 401 and "wrong" not in r.text and KEY not in r.text
    assert send(client, method, path, body, keyed).status_code == 200


@pytest.mark.parametrize("method,path,body", OPEN)
def test_open_endpoints_need_no_key(client, keyed, method, path, body):
    assert send(client, method, path, body).status_code == 200


def test_health_reports_whether_auth_is_on(client, keyed):
    assert client.get("/v1/health").json()["auth"] == "enabled"


@pytest.mark.parametrize("method,path,body", PROTECTED)
def test_without_a_key_set_the_service_is_open_for_development(client, method, path, body):
    assert send(client, method, path, body).status_code == 200


# ---------------------------------------------------------------- attrition (Task 14)
@pytest.fixture(scope="module")
def task14():
    bundle = A.load_bundle(ROOT / "models" / "attrition-v2" / "model.joblib")
    rows = pd.read_csv(DATA / "attrition_scoring_2026.csv")
    report, _, _ = RISK.build_risk_report(bundle, rows)
    return report.set_index("employee_id", drop=False)


def test_attrition_answer_equals_the_task_14_report(client, task14):
    for emp in task14.index[::37]:
        j = client.get(f"/v1/attrition/risk/{emp}").json()
        want = task14.loc[emp]
        assert j["risk_band"] == want.risk_band and j["risk_score_12m"] == pytest.approx(float(want.risk_score_12m))
        assert [j["top_reason_1"], j["top_reason_2"], j["top_reason_3"]] == [want.top_reason_1, want.top_reason_2, want.top_reason_3]
        assert j["model_version"] == "attrition-v2" and j["employee_id"] == emp and j["model_note"] == want.model_note


def test_attrition_covers_the_whole_cohort_with_the_company_band_rule(client, task14):
    bands = pd.Series([client.get(f"/v1/attrition/risk/{e}").json()["risk_band"] for e in task14.index]).value_counts().to_dict()
    assert len(task14) == 430 and bands == {"High": 43, "Medium": 86, "Low": 301}      # top 10%, next 20%, the rest


def test_attrition_output_has_the_official_columns_and_a_human_review_note(client, task14):
    j = client.get("/v1/attrition/risk/EMP-0002").json()
    sample = pd.read_csv(DATA / "sample_attrition_risk.csv")
    assert list(j) == list(sample.columns)
    assert "human" in j["model_note"].lower()


def test_attrition_unknown_and_malformed_ids(client):
    assert client.get("/v1/attrition/risk/EMP-9999").status_code == 404
    for bad in ("a b", "EMP;DROP", "x" * 31, "%3Cscript%3E"):
        assert client.get(f"/v1/attrition/risk/{bad}").status_code in (404, 422)
    r = client.get("/v1/attrition/risk/EMP-9999")
    assert "EMP-9999" not in r.text                                              # the id is not echoed back


# ---------------------------------------------------------------- resume ranking (Task 11)
def test_resume_ranking_equals_the_task_11_ranker_on_real_resumes(client):
    jobs = pd.read_csv(DATA / "job_descriptions.csv")
    res = pd.read_csv(DATA / "resumes.csv")
    sub = res.head(12)
    job = "J04"
    ranker = RR.ResumeRanker().fit(jobs, res)
    want = ranker.rank_job(job, sub[["resume_id", "resume_text"]], ranker.prepare(sub[["resume_id", "resume_text"]]))
    body = {"job_id": job, "resumes": [{"resume_id": r.resume_id, "resume_text": r.resume_text} for r in sub.itertuples()], "top_k": 12}
    got = client.post("/v1/resumes/rank", json=body).json()
    assert [r["resume_id"] for r in got["ranked"]] == list(want.resume_id)
    assert [r["score"] for r in got["ranked"]] == pytest.approx(list(want.score))
    assert got["candidates_scored"] == 12 and got["model_version"] == "resume-rank-v1"


def test_resume_ranking_never_echoes_a_name_or_an_email(client):
    res = pd.read_csv(DATA / "resumes.csv").head(5)
    body = {"job_id": "J04", "resumes": [{"resume_id": r.resume_id, "resume_text": r.resume_text} for r in res.itertuples()]}
    text = client.post("/v1/resumes/rank", json=body).text
    for r in res.itertuples():
        assert str(r.candidate_name) not in text and str(r.email) not in text


def test_resume_ranking_is_sorted_explained_and_deterministic(client):
    a = client.post("/v1/resumes/rank", json=RESUME_BODY).json()
    b = client.post("/v1/resumes/rank", json=RESUME_BODY).json()
    assert a == b
    assert [r["rank"] for r in a["ranked"]] == [1, 2] and a["ranked"][0]["score"] >= a["ranked"][1]["score"]
    assert a["ranked"][0]["resume_id"] == "A" and a["ranked"][0]["explanation"] and a["ranked"][0]["skills_found"]
    assert set(a["ranked"][0]["parts"]) == {"required_coverage", "nice_coverage", "text_similarity", "experience_fit"}
    assert "human" in a["notice"].lower()


def test_resume_top_k_limits_the_list_but_not_the_scoring(client):
    one = client.post("/v1/resumes/rank", json={**RESUME_BODY, "top_k": 1}).json()
    assert len(one["ranked"]) == 1 and one["candidates_scored"] == 2


@pytest.mark.parametrize("extra", ["gender", "age", "candidate_name", "college_tier", "email"])
def test_resume_input_with_a_protected_or_unknown_field_is_a_422(client, extra):
    row = {"resume_id": "A", "resume_text": SMOKE.RESUME_A, extra: "x"}
    r = client.post("/v1/resumes/rank", json={"job_id": "J04", "resumes": [row]})
    assert r.status_code == 422
    r2 = client.post("/v1/resumes/rank", json={**RESUME_BODY, extra: "x"})
    assert r2.status_code == 422


def test_resume_input_rules(client):
    ok = RESUME_BODY["resumes"]
    assert client.post("/v1/resumes/rank", json={"job_id": "J99", "resumes": ok}).status_code == 404
    assert client.post("/v1/resumes/rank", json={"job_id": "nope", "resumes": ok}).status_code == 422
    assert client.post("/v1/resumes/rank", json={"job_id": "J04", "resumes": []}).status_code == 422
    assert client.post("/v1/resumes/rank", json={"job_id": "J04", "resumes": [ok[0], ok[0]]}).status_code == 422               # duplicate id
    assert client.post("/v1/resumes/rank", json={"job_id": "J04", "resumes": [{"resume_id": "A", "resume_text": "too short"}]}).status_code == 422
    big = [{"resume_id": f"R{i}", "resume_text": SMOKE.RESUME_A} for i in range(201)]
    assert client.post("/v1/resumes/rank", json={"job_id": "J04", "resumes": big}).status_code == 422
    assert client.post("/v1/resumes/rank", json={**RESUME_BODY, "top_k": 0}).status_code == 422
    assert client.post("/v1/resumes/rank", json={**RESUME_BODY, "top_k": 51}).status_code == 422
    assert client.post("/v1/resumes/rank", json={"job_id": "J04", "resumes": [{"resume_id": "A b", "resume_text": SMOKE.RESUME_A}]}).status_code == 422


def test_the_saved_ranker_holds_no_resume_text():
    blob = (ROOT / "models" / "resume-rank-v1" / "ranker.joblib").read_bytes()
    res = pd.read_csv(DATA / "resumes.csv")
    assert not any(str(n).encode() in blob for n in res.candidate_name) and not any(str(e).encode() in blob for e in res.email)
    assert not any(t[:60].encode() in blob for t in res.resume_text)


# ---------------------------------------------------------------- pay bands (Task 15)
def test_pay_answer_equals_the_task_15_model(client):
    sal = pd.read_csv(DATA / "salary_training.csv").sample(25, random_state=3)
    bundle = PM.load_bundle(ROOT / "models" / "payband-v1" / "model.joblib")
    want = bundle["model"].recommend(sal[["band_mid_2026", "market_index", "prior_experience_years", "job_level"]].reset_index(drop=True))
    for i, r in enumerate(sal.itertuples()):
        j = client.post("/v1/pay/recommend", json={"band_mid_2026": r.band_mid_2026, "market_index": r.market_index, "prior_experience_years": r.prior_experience_years, "job_level": r.job_level}).json()
        assert (j["recommended_low"], j["recommended_mid"], j["recommended_high"]) == (int(want.recommended_low[i]), int(want.recommended_mid[i]), int(want.recommended_high[i]))
        assert j["recommended_low"] <= j["recommended_mid"] <= j["recommended_high"] and j["model_version"] == "payband-v1" and j["currency"] == "INR"


def test_pay_batch_matches_single_calls_and_keeps_the_callers_reference(client):
    rows = [{**PAY, "job_level": lv, "reference": f"ROW-{lv}"} for lv in (1, 3, 5)]
    b = client.post("/v1/pay/recommend/batch", json={"rows": rows}).json()
    assert b["rows_received"] == 3 and [r["reference"] for r in b["results"]] == ["ROW-1", "ROW-3", "ROW-5"]
    for row, got in zip(rows, b["results"]):
        one = client.post("/v1/pay/recommend", json=row).json()
        assert got == one


@pytest.mark.parametrize("extra", ["gender", "age", "career_gap_months", "work_location", "highest_education", "name"])
def test_pay_input_cannot_carry_anything_about_the_person(client, extra):
    r = client.post("/v1/pay/recommend", json={**PAY, extra: "x"})
    assert r.status_code == 422 and "recommended_mid" not in r.text


@pytest.mark.parametrize("bad", [{"band_mid_2026": 0}, {"band_mid_2026": -5}, {"band_mid_2026": "nan"}, {"market_index": 0}, {"market_index": 11}, {"prior_experience_years": -1},
                                 {"prior_experience_years": 61}, {"job_level": 0}, {"job_level": 11}, {"job_level": 1.5}, {"job_level": "x"}, {"band_mid_2026": None}])
def test_pay_input_that_cannot_be_real_is_a_422(client, bad):
    assert client.post("/v1/pay/recommend", json={**PAY, **bad}).status_code == 422


def test_pay_batch_limits(client):
    assert client.post("/v1/pay/recommend/batch", json={"rows": []}).status_code == 422
    assert client.post("/v1/pay/recommend/batch", json={"rows": [PAY] * 201}).status_code == 422
    assert client.post("/v1/pay/recommend/batch", json={"rows": [PAY] * 200}).status_code == 200


def test_pay_inputs_cover_the_training_range():
    sal = pd.read_csv(DATA / "salary_training.csv")
    assert sal.band_mid_2026.between(1, 1e8).all() and sal.market_index.between(0.0001, 10).all() and sal.prior_experience_years.between(0, 60).all() and sal.job_level.between(1, 10).all()


# ---------------------------------------------------------------- forecast (Task 16)
def test_forecast_equals_the_task_16_output_file(client):
    j = client.get("/v1/forecast").json()
    want = pd.read_csv(ROOT / "reports" / "task16_forecast.csv")
    assert len(j["rows"]) == 72 and j["model_version"] == "headcount-flow-v1" and j["trained_through"] == "2026-09"
    got = pd.DataFrame(j["rows"])
    assert list(got.forecast_id) == list(want.forecast_id) and list(got.metric) == list(want.metric)
    for c in ("forecast_value", "lower_80", "upper_80"):
        assert got[c].tolist() == pytest.approx(want[c].tolist())
    assert "human review" in j["notice"]


def test_forecast_filters_and_errors(client):
    j = client.get("/v1/forecast", params={"metric": "headcount_end", "department_id": "D03"}).json()
    assert len(j["rows"]) == 6 and {r["department_id"] for r in j["rows"]} == {"D03"} and all(r["lower_80"] <= r["forecast_value"] <= r["upper_80"] for r in j["rows"])
    assert len(client.get("/v1/forecast", params={"metric": "attrition_rate_monthly_pct"}).json()["rows"]) == 6
    assert client.get("/v1/forecast", params={"metric": "attrition_rate_monthly_pct", "department_id": "D01"}).status_code == 404
    assert client.get("/v1/forecast", params={"department_id": "D99"}).status_code == 422
    assert client.get("/v1/forecast", params={"metric": "salary"}).status_code == 422


def test_forecast_exits_equals_the_task_16_file(client):
    j = client.get("/v1/forecast/exits").json()
    want = pd.read_csv(ROOT / "reports" / "task16_forecast_exits.csv")
    assert [r["forecast_value"] for r in j["rows"]] == pytest.approx(want.forecast_value.tolist()) and j["metric"] == "exits"


def test_scenarios_move_the_forecast_and_reject_nonsense(client):
    base = {r["forecast_month"]: r["headcount_end"] for r in client.post("/v1/forecast/scenario", json={"events": [{"kind": "drive", "start": "2026-10", "end": "2026-10", "department_id": "D05"}]}).json()["rows"]}
    freeze = client.post("/v1/forecast/scenario", json={"events": [{"kind": "freeze", "start": "2026-10", "end": "2026-12"}]}).json()
    official = client.get("/v1/forecast", params={"metric": "headcount_end", "department_id": "ALL"}).json()["rows"]
    assert all(f["headcount_end"] < o["forecast_value"] for f, o in zip(freeze["rows"][2:], official[2:]))
    assert freeze["scenario"][0]["kind"] == "freeze" and "rough" in freeze["notice"]
    assert base
    ok = {"kind": "freeze", "start": "2026-10", "end": "2026-12"}
    assert client.post("/v1/forecast/scenario", json={"events": [{**ok, "start": "2026-12", "end": "2026-10"}]}).status_code == 422
    assert client.post("/v1/forecast/scenario", json={"events": [{**ok, "start": "2024-01", "end": "2024-03"}]}).status_code == 422       # outside the forecast window
    assert client.post("/v1/forecast/scenario", json={"events": [{**ok, "kind": "layoff"}]}).status_code == 422
    assert client.post("/v1/forecast/scenario", json={"events": [{**ok, "department_id": "D77"}]}).status_code == 422
    assert client.post("/v1/forecast/scenario", json={"events": [{**ok, "extra": 1}]}).status_code == 422
    assert client.post("/v1/forecast/scenario", json={"events": []}).status_code == 422
    assert client.post("/v1/forecast/scenario", json={"events": [ok] * 6}).status_code == 422
    assert client.post("/v1/forecast/scenario", json={"events": [{**ok, "start": "2026-1"}]}).status_code == 422


# ---------------------------------------------------------------- the old Phase 2 endpoints still work through the one service
def test_phase_2_endpoints_are_unchanged_in_the_merged_service(client):
    assert client.post("/v1/anomaly/payroll", json=PAYROLL).json()["flagged"] == "N"
    bad = client.post("/v1/anomaly/payroll", json={**PAYROLL, "net_pay": -1, "gross_pay": 100000, "total_deductions": 100001}).json()
    assert bad["flagged"] == "Y" and bad["reason_code"] == "NEGATIVE_NET_PAY"
    assert client.post("/v1/anomaly/attendance", json={**ATTENDANCE, "present_days": 0}).json()["flagged"] == "Y"
    assert client.post("/v1/chat", json={"message": "how many casual leaves do I get in a year", "session_id": "m-1"}).json()["intent"].startswith("hr_policy")


# ---------------------------------------------------------------- start-up safety
def test_every_model_file_is_read_once_at_start_up_and_never_per_request(monkeypatch):
    calls = []
    real = live.joblib.load
    monkeypatch.setattr(live.joblib, "load", lambda *a, **k: (calls.append(str(a[0])), real(*a, **k))[1])
    with TestClient(app) as c:
        for _ in range(4):
            c.get("/v1/attrition/risk/EMP-0002")
            c.post("/v1/pay/recommend", json=PAY)
            c.post("/v1/resumes/rank", json=RESUME_BODY)
            c.get("/v1/forecast")
        n = len(calls)
        c.get("/v1/attrition/risk/EMP-0002")
    assert n == len(calls) and len(calls) == len(set(calls))
    assert {Path(x).name for x in calls} >= {"ranker.joblib", "model.joblib"}


@pytest.fixture()
def copy_of_release(tmp_path):
    shutil.copytree(ROOT / "models", tmp_path / "models")
    (tmp_path / "data").mkdir()
    shutil.copy(DATA / "attrition_scoring_2026.csv", tmp_path / "data" / "attrition_scoring_2026.csv")
    return tmp_path


def test_a_changed_model_file_is_refused(copy_of_release):
    live.load_v1(copy_of_release, copy_of_release / "data")                                   # the untouched copy loads
    f = copy_of_release / "models" / "payband-v1" / "model.joblib"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="does not match models/release_manifest.json"):
        live.load_v1(copy_of_release, copy_of_release / "data")


def test_a_changed_data_file_is_refused(copy_of_release):
    f = copy_of_release / "data" / "attrition_scoring_2026.csv"
    f.write_text(f.read_text() + "\n")
    with pytest.raises(RuntimeError, match="does not match"):
        live.load_v1(copy_of_release, copy_of_release / "data")


def test_other_library_versions_are_refused_with_a_way_out(copy_of_release):
    mp = copy_of_release / "models" / "release_manifest.json"
    man = json.loads(mp.read_text())
    man["libraries"]["lightgbm"] = "3.0.0"
    mp.write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match="library versions differ") as e:
        live.load_v1(copy_of_release, copy_of_release / "data")
    assert "export_v1_models.py" in str(e.value)


def test_the_release_manifest_matches_the_files_in_the_repository():
    import hashlib
    man = json.loads((ROOT / "models" / "release_manifest.json").read_text())
    for name, want in man["files"].items():
        b = (ROOT / name).read_bytes()
        b = b.replace(b"\r\n", b"\n") if name.endswith((".csv", ".json")) else b
        assert hashlib.sha256(b).hexdigest() == want, name


# ---------------------------------------------------------------- repository and container files
def shipped_files() -> list[str]:
    return [ln[1:].strip() for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln.startswith("!")]


def test_every_allow_listed_file_exists_and_nothing_private_is_in_the_image():
    for f in shipped_files():
        assert (ROOT / f).exists(), f
    text = (ROOT / ".dockerignore").read_text()
    assert [ln for ln in text.splitlines() if ln and not ln.startswith("#")][0] == "*"        # allow-list: everything is excluded first
    for banned in ("04_Validation_Vault", "resumes", "salary_training", "attrition_dataset", "tests", "notebooks", "reports", "docs", ".env"):
        assert not any(banned in f for f in shipped_files()), banned


def test_no_secret_is_in_the_repository_files():
    scan = ["Dockerfile", "serve.py", "smoke_test.py", "README.md", ".dockerignore", "tools/load_test.py", "tools/measure_footprint.py"] + [str(p.relative_to(ROOT)) for p in (ROOT / "api").rglob("*") if p.is_file() and p.suffix in (".py", ".html")]
    for f in scan:
        t = (ROOT / f).read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"CORTEXHR_API_KEY\s*[=:]\s*[\"'][^\"']{6,}[\"']", t), f           # no literal key assigned
        assert not re.search(r"(?i)(ENV|ARG)\s+CORTEXHR_API_KEY", t), f                           # not baked into the image
        assert not re.search(r"AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}", t), f
    assert ".env" in (ROOT / ".gitignore").read_text().split()


def test_dockerfile_is_complete():
    d = (ROOT / "Dockerfile").read_text()
    assert "FROM python:3.12" in d and "libgomp1" in d and "requirements-api.txt" in d and "HEALTHCHECK" in d and "/v1/health" in d
    assert 'CMD ["python", "serve.py"]' in d and "CORTEXHR_REQUIRE_KEY=1" in d and "USER app" in d and "EXPOSE" in d


def test_runtime_requirements_are_exactly_pinned_and_cover_every_import():
    req = {ln.split("==")[0].lower(): ln.split("==")[1] for ln in (ROOT / "requirements-api.txt").read_text().splitlines() if ln and not ln.startswith("#")}
    assert all("==" in ln for ln in (ROOT / "requirements-api.txt").read_text().splitlines() if ln and not ln.startswith("#"))
    dist = {"sklearn": "scikit-learn"}
    local = {p.stem for f in shipped_files() for p in [ROOT / f] if p.suffix == ".py"} | {"api", "mock_server", "cortexhr_helpers", "hr_client"}
    need = set()
    for f in shipped_files():
        paths = [ROOT / f] if f.endswith(".py") else ([p for p in (ROOT / f).rglob("*.py")] if (ROOT / f).is_dir() else [])
        for p in paths:
            for node in ast.parse(p.read_text(encoding="utf-8", errors="ignore")).body:               # module-level imports only: lazy ones are not needed to serve
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
                for n in names:
                    top = n.split(".")[0]
                    if top not in sys.stdlib_module_names and top not in local and top != "__future__":
                        need.add(dist.get(top, top).lower())
    assert need <= set(req) | {"starlette"}, need - set(req)                                            # starlette comes with fastapi
    assert "statsmodels" not in need and "matplotlib" not in need and "shap" not in need           # the service does not load the training stack


def test_forecast_module_does_not_import_statsmodels_just_to_serve():
    code = "import sys; sys.path.insert(0, %r); import forecast; print('statsmodels' in sys.modules)" % str(ROOT)
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


def test_load_test_and_smoke_tools_fail_loudly():
    out = SMOKE.run("http://127.0.0.1:1", None, wait=1)
    assert len(out) == 1 and out[0][1] is False
    sys.path.insert(0, str(ROOT / "tools"))
    import load_test as L
    r = L.round_("http://x", None, 4, 3, lambda i: (200 if i else 500, 10.0 + i))
    assert r["requests"] == 12 and r["errors"] == 3 and r["failed_codes"] == [500]


# ---------------------------------------------------------------- a real service: API + mock HR service, from the Docker file set
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stage_image_tree(dest: Path) -> Path:
    for f in shipped_files():
        src, dst = ROOT / f, dest / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
        else:
            shutil.copy(src, dst)
    return dest


def start_service(tree: Path, key: str | None, api_port: int, mock_port: int, require_key: bool = False) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CORTEXHR_")}
    env.update(PORT=str(api_port), MOCK_HR_PORT=str(mock_port), PYTHONDONTWRITEBYTECODE="1")
    if key:
        env["CORTEXHR_API_KEY"] = key
    if require_key:
        env["CORTEXHR_REQUIRE_KEY"] = "1"
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}      # Windows: lets us send it CTRL_BREAK_EVENT
    return subprocess.Popen([sys.executable, "serve.py"], cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **flags)


def ask_service_to_stop(p: subprocess.Popen) -> None:
    """The polite stop. Linux/macOS: SIGTERM. Windows: Popen.terminate() is TerminateProcess, a hard kill that no program can handle (and that leaves the
    child servers' ports to be released later), so the equivalent of SIGTERM there is CTRL_BREAK_EVENT, which serve.py handles as SIGBREAK."""
    if os.name == "nt":
        p.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        p.terminate()


def wait_up(port: int, proc: subprocess.Popen, seconds: float = 90) -> bool:
    end = time.time() + seconds
    while time.time() < end and proc.poll() is None:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=2).status == 200:
                return True
        except OSError:
            time.sleep(0.3)
    return False


@pytest.fixture(scope="module")
def live_service(tmp_path_factory):
    tree = stage_image_tree(tmp_path_factory.mktemp("image_tree"))
    api, mock = free_port(), free_port()
    proc = start_service(tree, KEY, api, mock, require_key=True)
    try:
        assert wait_up(api, proc), "service did not start"
        yield {"base": f"http://127.0.0.1:{api}", "api": api, "mock": mock, "proc": proc, "tree": tree}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_live_service_passes_the_smoke_test(live_service):
    results = SMOKE.run(live_service["base"], KEY, wait=30)
    assert len(results) == 11
    assert all(ok for _, ok, _ in results), [r for r in results if not r[1]]


def test_live_chat_gets_real_answers_from_the_mock_hr_service(live_service):
    call = lambda body: SMOKE.call(live_service["base"], "POST", "/v1/chat", body, KEY)[1]
    a = call({"message": "what is my leave balance", "session_id": "live-1", "employee_id": "EMP-0188", "user_role": "EMPLOYEE"})
    assert a["source"] == "service" and a["intent"] == "leave_balance"
    refused = call({"message": "what is the salary of EMP-0050", "session_id": "live-2", "employee_id": "EMP-0188", "user_role": "EMPLOYEE"})
    assert refused["source"] != "service"                                                          # someone else's salary is refused, as in Task 10


def test_live_health_says_the_hr_service_is_up_and_auth_is_on(live_service):
    j = SMOKE.call(live_service["base"], "GET", "/v1/health")[1]
    assert j["mock_hr"] == "up" and j["auth"] == "enabled" and j["status"] == "ok"


def test_live_mock_hr_service_is_not_reachable_from_outside_the_machine(live_service):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
    except OSError:
        pytest.skip("no network interface")
    if ip.startswith("127."):
        pytest.skip("no non-loopback address")
    with socket.socket() as s:
        s.settimeout(2)
        assert s.connect_ex((ip, live_service["api"])) == 0                                         # the API listens on every address
    with socket.socket() as s:
        s.settimeout(2)
        assert s.connect_ex((ip, live_service["mock"])) != 0                                        # the mock HR service only on 127.0.0.1
    with socket.socket() as s:
        s.settimeout(2)
        assert s.connect_ex(("127.0.0.1", live_service["mock"])) == 0


def test_live_service_handles_parallel_callers(live_service):
    codes, lock = [], threading.Lock()

    def worker(i):
        paths = [("GET", "/v1/forecast?metric=headcount_end&department_id=ALL", None), ("POST", "/v1/pay/recommend", PAY), ("GET", "/v1/attrition/risk/EMP-0002", None)]
        m, p, b = paths[i % 3]
        s, _ = SMOKE.call(live_service["base"], m, p, b, KEY, timeout=60)
        with lock:
            codes.append(s)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(30)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert codes == [200] * 30


def test_the_service_refuses_to_start_without_a_key_when_the_key_is_required(live_service):
    p = start_service(live_service["tree"], None, free_port(), free_port(), require_key=True)
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 2 and "CORTEXHR_API_KEY" in out


@pytest.mark.skipif(shutil.which("pgrep") is None, reason="needs pgrep")
def test_if_the_mock_hr_service_dies_the_whole_service_stops_so_the_host_restarts_it(live_service):
    api, mock = free_port(), free_port()
    p = start_service(live_service["tree"], KEY, api, mock)
    try:
        assert wait_up(api, p)
        kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
        victim = next(k for k in kids if "mock_server" in Path(f"/proc/{k}/cmdline").read_bytes().decode(errors="ignore"))
        os.kill(int(victim), 9)
        p.wait(timeout=20)
        assert p.returncode not in (0, None)
    finally:
        if p.poll() is None:
            p.kill()


def test_the_service_stops_cleanly_on_sigterm(live_service):
    api, mock = free_port(), free_port()
    p = start_service(live_service["tree"], KEY, api, mock)
    try:
        assert wait_up(api, p)
        ask_service_to_stop(p)
        p.wait(timeout=20)
        assert p.poll() is not None
        with socket.socket() as s:
            s.settimeout(1)
            assert s.connect_ex(("127.0.0.1", api)) != 0 and s.connect_ex(("127.0.0.1", mock)) != 0
    finally:
        if p.poll() is None:
            p.kill()


# ---------------------------------------------------------------- the report says what the measurements say
def test_report_numbers_are_the_measured_numbers():
    rep = (ROOT / "docs" / "task17_api_report.md").read_text(encoding="utf-8")
    fp = pd.read_csv(ROOT / "reports" / "task17_footprint.csv").iloc[0]
    load = pd.read_csv(ROOT / "reports" / "task17_load_test.csv")
    assert f"{int(fp.rss_mb_idle_total)} MB idle" in rep and f"{int(fp.rss_mb_after_load_total)} MB after" in rep
    assert f"API {int(fp.rss_mb_idle_api)} MB + mock HR service {int(fp.rss_mb_idle_mock_hr)} MB" in rep
    assert (load.errors == 0).all()                                                           # the report says nothing failed
    for r in load.itertuples():
        row = f"| {r.requests:,} | {r.errors} | {r.requests_per_second} | {r.p50_ms:,} | {r.p95_ms:,} |"
        assert row in rep, row
    smoke = (ROOT / "reports" / "task17_smoke_test_local.txt").read_text(encoding="utf-8")
    assert "11 of 11 checks passed" in smoke and "exit code: 0" in smoke and "FAIL" not in smoke
