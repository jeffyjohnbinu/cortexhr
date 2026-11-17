"""Smoke test for a running CortexHR service: /v1/health and one real prediction for every model. Standard library only.

    python smoke_test.py https://your-service.example.com            (the live address)
    python smoke_test.py http://127.0.0.1:8000                        (local)
Environment:  CORTEXHR_API_KEY  the API key (needed for the employee-level endpoints when the server has one);  BASE_URL  used when no address is given;
              SMOKE_WAIT_SECONDS  how long to wait for a sleeping free-tier host to wake up (default 90).
Exit code 0 = every check passed. The same checks run in tests/test_api_v1.py against a locally started service.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

EXPECTED_MODELS = {"attendance", "payroll", "chat", "attrition", "pay_band", "resume_ranker", "forecast"}
RESUME_A = ("Priya Sharma priya@example.com Pune. Summary: Data scientist with 4.8 years of experience. Skills: Python, SQL, Machine Learning, scikit-learn, Model Deployment. "
            "Experience: ML Engineer at Acme (2.2 yrs) built churn models and deployed them with FastAPI. Education: B.E. Computer Science.")
RESUME_B = ("Rahul Verma rahul@example.com Delhi. Summary: Accounts executive with 6 years of experience. Skills: Tally, MS Excel, GST filing, Accounts Payable. "
            "Experience: Senior Executive at Beta Traders (3 yrs) handled vendor payments. Education: B.Com.")


def call(base: str, method: str, path: str, body=None, key: str | None = None, timeout: float = 20):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Accept": "application/json", **({"Content-Type": "application/json"} if body is not None else {}), **({"X-API-Key": key} if key else {})}
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "null")
        except ValueError:
            return e.code, None


def wait_until_up(base: str, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            if call(base, "GET", "/v1/health", timeout=10)[0] == 200:
                return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(3)
    return False


def run(base: str, key: str | None = None, wait: float = 90) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def check(name, fn):
        t = time.time()
        try:
            ok, detail = fn()
        except Exception as e:                       # a failing check must not stop the others
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append((name, bool(ok), f"{detail} ({time.time() - t:.2f}s)"))

    if not wait_until_up(base, wait):
        return [("service answers /v1/health", False, f"no answer from {base} within {wait:.0f}s")]

    def health():
        s, j = call(base, "GET", "/v1/health")
        return s == 200 and j["status"] == "ok" and EXPECTED_MODELS <= set(j["models"]) and j["mock_hr"] in ("up", "not_configured"), \
            f"status={j['status']} api={j['api_version']} auth={j['auth']} mock_hr={j['mock_hr']} models={len(j['models'])}"

    def forecast():
        s, j = call(base, "GET", "/v1/forecast?metric=headcount_end&department_id=ALL")
        r = j["rows"]
        return s == 200 and len(r) == 6 and all(x["lower_80"] <= x["forecast_value"] <= x["upper_80"] for x in r), f"6 months, {r[0]['forecast_month']} = {r[0]['forecast_value']}, {j['model_version']}"

    def attrition():
        s, j = call(base, "GET", "/v1/attrition/risk/EMP-0002", key=key)
        return s == 200 and 0 <= j["risk_score_12m"] <= 1 and j["risk_band"] in ("High", "Medium", "Low") and j["top_reason_3"], f"score={j['risk_score_12m']} band={j['risk_band']} {j['model_version']}"

    def payroll():
        row = {"employee_id": "EMP-0001", "month": "2026-08-01", "monthly_fixed_gross": 60000, "payable_days": 22, "gross_pay": 60000, "total_deductions": 70000, "net_pay": -10000}
        s, j = call(base, "POST", "/v1/anomaly/payroll", row, key)
        return s == 200 and j["flagged"] == "Y" and j["money_at_risk"] is not None, f"flagged={j['flagged']} code={j['reason_code']} at_risk={j['money_at_risk']}"

    def attendance():
        row = {"employee_id": "EMP-0001", "month": "2026-08-01", "scheduled_days": 22, "present_days": 0, "avg_hours_worked": 0}
        s, j = call(base, "POST", "/v1/anomaly/attendance", row, key)
        return s == 200 and j["flagged"] == "Y", f"flagged={j['flagged']} code={j['reason_code']}"

    def chat_faq():
        s, j = call(base, "POST", "/v1/chat", {"message": "how many casual leaves do I get in a year", "session_id": "smoke-1"}, key)
        return s == 200 and j["reply"] and j["intent"], f"intent={j['intent']} source={j['source']} confidence={j['confidence']}"

    def chat_hr_service():
        s, j = call(base, "POST", "/v1/chat", {"message": "what is my leave balance", "session_id": "smoke-2", "employee_id": "EMP-0188", "user_role": "EMPLOYEE"}, key)
        return s == 200 and j["source"] == "service", f"intent={j['intent']} source={j['source']} (the mock HR service answered)"

    def resumes():
        body = {"job_id": "J04", "resumes": [{"resume_id": "A", "resume_text": RESUME_A}, {"resume_id": "B", "resume_text": RESUME_B}], "top_k": 2}
        s, j = call(base, "POST", "/v1/resumes/rank", body, key)
        r = j["ranked"]
        return s == 200 and [x["rank"] for x in r] == [1, 2] and r[0]["score"] >= r[1]["score"] and r[0]["resume_id"] == "A", f"top={r[0]['resume_id']} score={r[0]['score']} then {r[1]['score']}"

    def pay():
        s, j = call(base, "POST", "/v1/pay/recommend", {"band_mid_2026": 500000, "market_index": 0.4676, "prior_experience_years": 0.0, "job_level": 1}, key)
        return s == 200 and (j["recommended_low"], j["recommended_mid"], j["recommended_high"]) == (207000, 230000, 255000), f"{j['recommended_low']} / {j['recommended_mid']} / {j['recommended_high']} {j['currency']}"

    def auth():
        s, h = call(base, "GET", "/v1/health")
        if h["auth"] != "enabled":
            return True, "server is running without an API key (development)"
        s1, _ = call(base, "GET", "/v1/attrition/risk/EMP-0002")
        s2, _ = call(base, "GET", "/v1/attrition/risk/EMP-0002", key="wrong-key")
        return (s1, s2) == (401, 401), f"no key -> {s1}, wrong key -> {s2}"

    def bad_input():
        s, j = call(base, "POST", "/v1/pay/recommend", {"band_mid_2026": 500000, "market_index": 0.4676, "prior_experience_years": 0, "job_level": 1, "gender": "F"}, key)
        return s == 422 and "F" not in json.dumps(j), f"extra field gender -> {s}"

    for name, fn in (("GET /v1/health: all 7 models listed", health), ("GET /v1/forecast (open)", forecast), ("GET /v1/attrition/risk/{id}", attrition), ("POST /v1/anomaly/payroll", payroll),
                     ("POST /v1/anomaly/attendance", attendance), ("POST /v1/chat (FAQ)", chat_faq), ("POST /v1/chat (HR service)", chat_hr_service), ("POST /v1/resumes/rank", resumes),
                     ("POST /v1/pay/recommend", pay), ("API key is required", auth), ("bad input is a 422", bad_input)):
        check(name, fn)
    return out


def main(argv: list[str]) -> int:
    base = argv[1] if len(argv) > 1 else os.environ.get("BASE_URL", "http://127.0.0.1:8000")
    results = run(base, os.environ.get("CORTEXHR_API_KEY"), float(os.environ.get("SMOKE_WAIT_SECONDS", "90")))
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:40s} {detail}")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed against {base}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
