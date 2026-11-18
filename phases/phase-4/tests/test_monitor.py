"""Task 18 checks: the drift and fairness monitor (monitor.py), the stored report, the schedule and the live endpoint GET /v1/monitoring.
Run:  pytest -v tests/test_monitor.py
"""
import json
import re
import shutil
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "05_Starter"):
    sys.path.insert(0, str(_p))
warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient  # noqa: E402

import fairness_audit as FA  # noqa: E402
import monitor as M  # noqa: E402
import pay_model as PM  # noqa: E402
import resume_rank as RR  # noqa: E402
from api.app import monitoring, security  # noqa: E402
from api.app.main import app  # noqa: E402
from cortexhr_helpers import psi  # noqa: E402

DATA = ROOT / "03_Data" / "csv"
VAULT = ROOT / "04_Validation_Vault"
KEY = "unit-test-key-0123456789"
STORED = ROOT / "models" / "monitoring" / "latest_status.json"


@pytest.fixture(scope="module")
def report():
    return M.build_report(ROOT)


@pytest.fixture(scope="module")
def train():
    return pd.read_csv(DATA / "attrition_dataset.csv")


@pytest.fixture(scope="module")
def scoring():
    return pd.read_csv(DATA / "attrition_scoring_2026.csv")


# ---------------------------------------------------------------- the status rules
def test_psi_status_uses_the_thresholds_of_the_task():
    assert [M.psi_status(v) for v in (0.0, 0.0999, 0.10, 0.2, 0.25, 0.2501, 3.8)] == ["OK", "OK", "WATCH", "WATCH", "WATCH", "ALERT", "ALERT"]


def test_twin_status_any_gap_is_a_watch_and_a_gap_as_large_as_the_unprotected_build_is_an_alert():
    assert [M.twin_status(v) for v in (0.0, 1e-12, 1e-6, 0.005, 0.0051, 0.2)] == ["OK", "OK", "WATCH", "WATCH", "ALERT", "ALERT"]


def test_pay_status_thresholds():
    assert [M.pay_status(v) for v in (0.0, 0.0049, 0.005, 0.0199, 0.02, 0.05)] == ["OK", "OK", "WATCH", "WATCH", "ALERT", "ALERT"]


def test_worst_picks_the_most_serious_status():
    assert M.worst(["OK", "WATCH", "OK"]) == "WATCH" and M.worst(["OK", "ALERT", "WATCH"]) == "ALERT" and M.worst(["OK"]) == "OK" and M.worst([]) == "OK"


def test_psi_limits_match_the_kit_helper_docstring():
    assert "<0.10 stable, 0.10-0.25 watch, >0.25 drift" in psi.__doc__ and (M.PSI_WATCH, M.PSI_ALERT) == (0.10, 0.25)


# ---------------------------------------------------------------- drift
def synthetic(n=600, shift=0.0, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({f: r.normal(shift, 1, n) for f in M.MONITORED_FEATURES})


def test_same_distribution_is_ok_and_a_moved_one_is_an_alert():
    ok = M.drift_report(synthetic(seed=1), synthetic(seed=2))
    bad = M.drift_report(synthetic(seed=1), synthetic(shift=3.0, seed=2))
    assert ok["status"] == "OK" and all(r["status"] == "OK" for r in ok["features"])
    assert bad["status"] == "ALERT" and all(r["status"] == "ALERT" for r in bad["features"])


def test_a_mild_shift_is_a_watch():
    d = M.drift_report(synthetic(n=3000, seed=1), synthetic(n=3000, shift=0.4, seed=2))
    assert d["status"] == "WATCH"


def test_drift_uses_the_kit_psi_on_the_values_that_are_not_missing():
    ref, cur = synthetic(seed=1), synthetic(shift=1.0, seed=2)
    ref.loc[:59, "tenure_months"] = np.nan
    d = {r["feature"]: r for r in M.drift_report(ref, cur)["features"]}
    assert d["tenure_months"]["psi"] == round(psi(ref["tenure_months"].dropna(), cur["tenure_months"]), 4)
    assert d["tenure_months"]["missing_share_reference"] == 0.1 and d["tenure_months"]["missing_share_current"] == 0.0


def test_a_feature_with_too_few_values_is_refused_not_guessed():
    ref, cur = synthetic(), synthetic(seed=3)
    cur.loc[10:, "wfh_share_3m"] = np.nan
    with pytest.raises(ValueError, match="wfh_share_3m"):
        M.drift_report(ref, cur)


def test_a_big_move_in_the_share_of_missing_values_is_named():
    ref, cur = synthetic(seed=1), synthetic(seed=2)
    cur.loc[:299, "comp_ratio"] = np.nan
    assert M.drift_report(ref, cur)["missing_share_shifted"] == ["comp_ratio"]
    assert M.drift_report(synthetic(seed=1), synthetic(seed=2))["missing_share_shifted"] == []


def test_real_data_has_eight_features_that_the_model_uses_and_that_exist_in_both_files(train, scoring):
    import attrition_model as A
    b = A.load_bundle(ROOT / "models" / "attrition-v2" / "model.joblib")
    imp = pd.Series(b["booster"].booster_.feature_importance("gain"), index=b["feature_names"]).sort_values(ascending=False)
    assert len(M.MONITORED_FEATURES) == 8 and len(set(M.MONITORED_FEATURES)) == 8
    assert set(M.MONITORED_FEATURES) <= set(imp.index[:12]) and set(M.MONITORED_FEATURES) <= set(train.columns) & set(scoring.columns)
    assert "left_within_12m" not in M.MONITORED_FEATURES


def test_real_drift_matches_the_kit_psi_and_finds_the_known_population_difference(report, train, scoring):
    d = {r["feature"]: r for r in report["drift"]["features"]}
    assert set(d) == set(M.MONITORED_FEATURES)
    for f, r in d.items():
        assert r["psi"] == round(psi(train[f].dropna(), scoring[f].dropna()), 4) and r["status"] == M.psi_status(r["psi"])
    assert d["months_since_last_raise"]["status"] == "ALERT" and d["months_since_last_raise"]["psi"] > 1
    assert report["drift"]["status"] == "ALERT"


def test_the_raise_alert_comes_from_the_training_data_mixing_two_populations(report):
    r = {x["feature"]: x for x in report["drift"]["features"]}["months_since_last_raise"]
    assert r["psi_vs_snapshot_rows"] is not None and r["psi_vs_snapshot_rows"] < M.PSI_WATCH
    assert report["drift"]["snapshot_rows_in_reference"] == 389 and report["drift"]["reference_rows"] == 2389 and report["drift"]["current_rows"] == 430


# ---------------------------------------------------------------- twin resumes and pay gap
def test_saved_screener_gives_every_twin_the_same_score(report):
    t = report["fairness"]["twin_resumes"]
    assert (t["pairs"], t["comparisons"], t["scores_equal"], t["max_abs_gap"], t["status"]) == (25, 250, 250, 0.0, "OK")


def test_the_twin_check_can_fire_on_an_unprotected_screener():
    jobs, res = pd.read_csv(DATA / "job_descriptions.csv"), pd.read_csv(DATA / "resumes.csv")
    t = M.twin_report(RR.ResumeRanker(redact_text=False, job_words_only=False).fit(jobs, res), res, pd.read_csv(DATA / "resume_bias_pairs.csv"),
                      pd.read_csv(VAULT / "resume_protected_attrs.csv"))
    assert t["max_abs_gap"] > 0 and t["status"] != "OK"


def test_saved_pay_model_recommends_the_same_to_every_group(report):
    p = report["fairness"]["pay"]
    assert p["status"] == "OK"
    for k in ("gender", "career_break"):
        assert p[k]["status"] == "OK" and p[k]["recommended_gap"] < M.PAY_WATCH
    assert set(p["gender"]["groups"]) == {"Female", "Male", "Other"} and p["gender"]["groups_left_out_for_size"] == ["Other"]
    assert set(p["career_break"]["groups"]) == {"none", "1 to 9 months", "12 months or more"}


def test_the_pay_check_can_fire_on_a_model_that_sees_the_career_break():
    sal = PM.load_salary()
    p = M.pay_report(PM.PayBandModel(with_career_gap=True).fit(sal), sal, PM.load_protected())
    assert p["career_break"]["recommended_gap"] > M.PAY_WATCH and p["status"] != "OK"
    assert p["career_break"]["status"] == "ALERT"          # about 2 to 3 points copied from history (Task 15)


# ---------------------------------------------------------------- the report
def test_report_has_the_documented_shape_and_the_worst_status(report):
    assert {"schema_version", "generated_at", "status", "status_reasons", "thresholds", "models", "drift", "fairness", "inputs_sha256", "notes", "notice"} <= set(report)
    assert report["status"] == M.worst([report["drift"]["status"], report["fairness"]["status"]]) == "ALERT"
    assert report["fairness"]["status"] == M.worst([report["fairness"]["twin_resumes"]["status"], report["fairness"]["pay"]["status"]])
    assert report["models"] == {"attrition": "attrition-v2", "resume_ranker": "resume-rank-v1", "pay_band": "payband-v1"}
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", report["generated_at"])


def test_every_reason_names_a_check_that_is_not_ok(report):
    n_not_ok = sum(r["status"] != "OK" for r in report["drift"]["features"])
    assert len(report["status_reasons"]) == n_not_ok and all(s.startswith("drift:") for s in report["status_reasons"])


def test_report_holds_aggregates_only(report):
    text = json.dumps(report)
    assert not re.search(r"EMP-\d|\bR\d{3,}\b|@|candidate|hire_id|HIRE-", text)
    assert set(report["inputs_sha256"]) >= {"03_Data/csv/attrition_dataset.csv", "04_Validation_Vault/protected_attributes.csv"}


def test_the_stored_report_is_the_report_of_the_current_files(report):
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    assert {k: v for k, v in stored.items() if k != "generated_at"} == {k: v for k, v in report.items() if k != "generated_at"}, "re-run: python monitor.py"


def test_a_report_can_be_made_for_a_chosen_time_and_is_deterministic(report):
    t = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    a, b = M.build_report(ROOT, now=t), M.build_report(ROOT, now=t)
    assert a["generated_at"] == "2026-01-02T03:04:05Z" and a == b


def test_format_report_is_one_readable_page(report):
    t = M.format_report(report)
    assert "OVERALL STATUS: ALERT" in t and "1. DRIFT" in t and "2. TWIN RESUMES" in t and "3. PAY GAP" in t and "months_since_last_raise" in t and "WHY NOT OK" in t


def test_write_report_replaces_the_file_in_one_step(tmp_path, report):
    out = tmp_path / "sub" / "latest.json"
    M.write_report(report, out)
    M.write_report({**report, "status": "OK"}, out)
    assert json.loads(out.read_text())["status"] == "OK" and [p.name for p in out.parent.iterdir()] == ["latest.json"]


def test_run_prints_and_stores_and_returns_the_status(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(M, "build_report", lambda root, now: {"status": "WATCH", "stub": True})
    monkeypatch.setattr(M, "format_report", lambda r: "REPORT TEXT")
    assert M.run(tmp_path / "o.json")["status"] == "WATCH"
    assert "REPORT TEXT" in capsys.readouterr().out and json.loads((tmp_path / "o.json").read_text())["stub"] is True
    M.run(None)
    assert not [p for p in tmp_path.iterdir() if p.name != "o.json"]


def test_exit_codes_strict_fails_only_on_alert(monkeypatch, tmp_path):
    for status, strict, code in (("ALERT", True, 1), ("ALERT", False, 0), ("WATCH", True, 0), ("OK", True, 0)):
        monkeypatch.setattr(M, "run", lambda out, _s=status: {"status": _s})
        assert M.main((["--strict"] if strict else []) + ["--out", str(tmp_path / "x.json")]) == code


def test_the_monitor_refuses_a_saved_model_that_changed(tmp_path):
    root = tmp_path / "copy"
    for rel in ("models/release_manifest.json", "models/payband-v1/model.joblib", "models/resume-rank-v1/ranker.joblib"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    assert M._check_saved_models(root)["model_versions"]["pay_band"] == "payband-v1"
    with open(root / "models/payband-v1/model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="does not match models/release_manifest.json"):
        M._check_saved_models(root)


def test_the_monitor_refuses_other_scikit_learn_versions(monkeypatch):
    import sklearn
    monkeypatch.setattr(sklearn, "__version__", "1.4.0")
    with pytest.raises(RuntimeError, match="scikit-learn"):
        M._check_saved_models(ROOT)


# ---------------------------------------------------------------- the schedule and the image
def test_the_scheduled_job_runs_the_monitor_and_keeps_no_secret():
    wf = (ROOT / ".github" / "workflows" / "monitor.yml").read_text(encoding="utf-8")
    assert re.search(r"cron:\s*['\"][^'\"]+['\"]", wf) and "workflow_dispatch" in wf and "python monitor.py" in wf and "requirements-api.txt" in wf
    assert "contents: write" in wf and "models/monitoring/latest_status.json" in wf
    assert "secrets." not in wf.replace("secrets.GITHUB_TOKEN", "") and not re.search(r"CORTEXHR_API_KEY", wf)


def test_the_stored_report_is_inside_a_folder_the_image_already_contains():
    shipped = [ln[1:].strip() for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln.startswith("!")]
    assert "models" in shipped and "api" in shipped and STORED.is_file()
    assert "monitor.py" not in shipped and not any("monitor" in f and f not in ("api",) for f in shipped)        # the checks themselves stay out of the image


def test_stale_limit_is_the_same_in_the_monitor_and_the_api():
    assert M.STALE_AFTER_DAYS == monitoring.STALE_AFTER_DAYS == 10


# ---------------------------------------------------------------- GET /v1/monitoring
@pytest.fixture(scope="module")
def client(fresh_models):
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def keyed(monkeypatch):
    monkeypatch.setenv(security.ENV, KEY)
    return {"X-API-Key": KEY}


def write_status(tmp_path, monkeypatch, **changes):
    r = json.loads(STORED.read_text(encoding="utf-8"))
    r.update(changes)
    p = tmp_path / "status.json"
    p.write_text(json.dumps(r), encoding="utf-8")
    monkeypatch.setenv(monitoring.ENV, str(p))
    return p


def test_endpoint_returns_the_stored_report(client):
    j = client.get("/v1/monitoring").json()
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    assert client.get("/v1/monitoring").status_code == 200
    assert {k: j[k] for k in stored} == stored
    assert j["status"] == "ALERT" and j["stale"] in (False, True) and j["report_age_days"] >= 0


def test_endpoint_needs_the_api_key_like_the_other_protected_routes(client, keyed):
    assert client.get("/v1/monitoring").status_code == 401
    assert client.get("/v1/monitoring", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/monitoring", headers=keyed).status_code == 200


def test_endpoint_is_listed_in_the_api_description(client):
    assert "get" in client.get("/openapi.json").json()["paths"]["/v1/monitoring"]


def test_a_fresh_report_is_not_stale_and_an_old_one_is(client, tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    write_status(tmp_path, monkeypatch, generated_at=(now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    j = client.get("/v1/monitoring").json()
    assert j["stale"] is False and 1.9 < j["report_age_days"] < 2.1
    write_status(tmp_path, monkeypatch, generated_at=(now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    j = client.get("/v1/monitoring").json()
    assert j["stale"] is True and 29.9 < j["report_age_days"] < 30.1 and j["status"] == "ALERT"


def test_the_endpoint_shows_the_status_of_the_file_it_reads(client, tmp_path, monkeypatch):
    for s in ("OK", "WATCH", "ALERT"):
        write_status(tmp_path, monkeypatch, status=s)
        assert client.get("/v1/monitoring").json()["status"] == s


def test_no_report_or_a_broken_report_is_a_503_not_a_healthy_answer(client, tmp_path, monkeypatch):
    monkeypatch.setenv(monitoring.ENV, str(tmp_path / "missing.json"))
    r = client.get("/v1/monitoring")
    assert r.status_code == 503 and "monitor.py" in r.json()["detail"]
    for text in ("", "not json", "[]", "{}", json.dumps({**json.loads(STORED.read_text()), "status": "FINE"}),
                 json.dumps({**json.loads(STORED.read_text()), "generated_at": "yesterday"})):
        bad = tmp_path / "bad.json"
        bad.write_text(text, encoding="utf-8")
        monkeypatch.setenv(monitoring.ENV, str(bad))
        assert client.get("/v1/monitoring").status_code == 503, text


def test_the_response_has_no_personal_data(client):
    text = client.get("/v1/monitoring").text
    assert not re.search(r"EMP-\d|\bR\d{3,}\b|@|candidate|hire_id|HIRE-", text)


def test_health_and_the_other_endpoints_are_unchanged(client):
    assert client.get("/v1/health").json()["status"] == "ok" and client.get("/v1/forecast").status_code == 200
