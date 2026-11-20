"""Thin client for the live CortexHR API, used by the Insights Console (Task 19). No Streamlit in here, so it can be tested alone.

Rules it keeps:
- the API address and key come from environment variables (CORTEXHR_API_URL, CORTEXHR_API_KEY), never from the code or the screen;
- every call returns a `Result`: either the data, or ONE friendly sentence a non-technical person understands. No traceback, no raw server text, no key,
  and none of the submitted values (payslips and resumes are personal data) ever reaches a message;
- the console only sends and shows; it stores nothing.
"""
from __future__ import annotations

import ipaddress
import os
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlparse

import httpx

AI_LABEL = "AI-generated, for human review"
URL_ENV, KEY_ENV, CODE_ENV = "CORTEXHR_API_URL", "CORTEXHR_API_KEY", "CONSOLE_ACCESS_CODE"
MODE_ENV = "CONSOLE_ENV"      # set to "production" on a real deployment (a host that sets RENDER, like Render, counts as production without it)
EMPLOYEE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,30}$")        # the same rule as the API (EMPLOYEE_ID in schemas_v1)
TIMEOUT = httpx.Timeout(connect=15.0, read=75.0, write=15.0, pool=15.0)      # a sleeping free host needs up to a minute to wake up

WAKE_MAX_ENV, WAKE_INTERVAL_ENV = "CONSOLE_WAKE_MAX_SECONDS", "CONSOLE_WAKE_INTERVAL"
WAKE_MAX_SECONDS, WAKE_INTERVAL, WAKE_ATTEMPT_TIMEOUT = 180.0, 5.0, 10.0      # a cold free host needs about a minute; each try is short so the page can say it is still waiting
WAKING = "The service is waking up (free hosting sleeps when unused). This can take about a minute. Please wait: the console opens by itself."
NOT_AWAKE = "The service did not wake up in time. Press Try again in a moment; if it keeps happening, tell the administrator."

SLEEPING = "The service did not answer. It may be waking up (free hosting sleeps when unused) or be down. Wait a minute and try again."
DENIED = "The console is not allowed to use the service (its access key is missing or wrong). Please tell the administrator."
BUSY = "The service had a problem with this request. Please try again in a moment; if it keeps happening, tell the administrator."


@dataclass
class Result:
    ok: bool
    data: Any = None
    message: str = ""
    status: int | None = None


def is_production(env=None) -> bool:
    """True on a real deployment: CONSOLE_ENV=production (or prod), or a host that sets RENDER."""
    env = os.environ if env is None else env
    return (env.get(MODE_ENV) or "").strip().lower() in ("production", "prod") or bool((env.get("RENDER") or "").strip())


def _is_local_host(host: str | None) -> bool:
    """Exactly localhost or a loopback address (127.x, ::1). Never a name that merely starts with 'localhost'."""
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def access_code_problem(env=None) -> str | None:
    """A friendly sentence when this is production and CONSOLE_ACCESS_CODE is missing or empty (the console must then stay closed), else None."""
    env = os.environ if env is None else env
    if is_production(env) and not (env.get(CODE_ENV) or "").strip():
        return f"This console is closed: in production it needs an access code. The administrator must set the environment variable {CODE_ENV}."
    return None


def config_from_env(env=None) -> tuple[str | None, str | None, str | None]:
    """(base_url, api_key, problem). `problem` is a friendly sentence when the console is not set up, else None."""
    env = os.environ if env is None else env
    raw = (env.get(URL_ENV) or "").strip()
    if not raw:
        return None, None, f"This console is not connected to the service yet: the administrator must set the environment variable {URL_ENV} to the address of the CortexHR API."
    p = urlparse(raw)
    if p.scheme not in ("http", "https") or not p.netloc:
        return None, None, f"The address in {URL_ENV} must start with https:// (for example https://your-service.onrender.com). Please tell the administrator."
    if p.scheme == "http" and is_production(env) and not _is_local_host(p.hostname):
        return None, None, f"In production the address in {URL_ENV} must start with https:// (plain http is only allowed for localhost). Please tell the administrator."
    return raw.rstrip("/"), (env.get(KEY_ENV) or "").strip() or None, None


def wake_settings(env=None) -> tuple[float, float]:
    """(longest wait, pause between tries) in seconds from CONSOLE_WAKE_MAX_SECONDS / CONSOLE_WAKE_INTERVAL; a missing or bad value gives the default."""
    env = os.environ if env is None else env

    def num(name: str, default: float, low: float, high: float) -> float:
        try:
            v = float(env.get(name))
        except (TypeError, ValueError):
            return default
        return min(max(v, low), high) if v == v else default

    return num(WAKE_MAX_ENV, WAKE_MAX_SECONDS, 0.0, 600.0), num(WAKE_INTERVAL_ENV, WAKE_INTERVAL, 0.0, 60.0)


def new_http_client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False)


# Server error text is NEVER shown. A 422 is turned into our own sentences from three trusted lookups only: a field-name allow-list,
# the server's error `type` (a dictionary key, never displayed) and a few exact server sentences we recognise. Anything else becomes a generic phrase.
FIELDS = frozenset("""employee_id month monthly_fixed_gross payable_days gross_pay total_deductions net_pay pf_employee esi_employee professional_tax tds other_deductions
lop_days overtime_eligible overtime_hours_paid overtime_pay variable_pay scheduled_days present_days avg_hours_worked wfh_days half_days_unpaid paid_leave_days
unpaid_absence_days longest_unpaid_streak_days late_arrivals overtime_hours message session_id user_role job_id resumes resume_id resume_text top_k metric
department_id events kind start end""".split())
BY_TYPE = {"missing": "is required", "string_too_short": "is too short", "string_too_long": "is too long", "string_pattern_mismatch": "has the wrong format",
           "too_short": "has too few items", "too_long": "has too many items", "greater_than": "is out of the allowed range", "greater_than_equal": "is out of the allowed range",
           "less_than": "is out of the allowed range", "less_than_equal": "is out of the allowed range", "literal_error": "is not one of the allowed choices",
           "enum": "is not one of the allowed choices", "float_parsing": "must be a number", "float_type": "must be a number", "int_parsing": "must be a whole number",
           "int_type": "must be a whole number", "date_from_datetime_parsing": "is not a valid date", "date_parsing": "is not a valid date", "date_type": "is not a valid date",
           "value_error": "is not valid"}
KNOWN = {"String should have at least 1 character": "String should have at least 1 character", "Input should be a valid number": "Input should be a valid number",
         "Field required": "Field required", "Value error, end must not be before start": "end must not be before start",
         "Value error, resume_id must be unique inside one request": "each resume id must be unique inside one request"}
WINDOW = re.compile(r"an event must overlap the forecast window (\d{4}-\d{2}) to (\d{4}-\d{2})")      # two dates of the forecast window: no submitted value can match


def _field(loc: Any) -> str:
    """A field path ('events.0.start') as words, only when every name is on the allow-list; else 'input'."""
    parts = [x for x in str(loc).split(".") if not x.isdigit()] if isinstance(loc, str) else []
    return " ".join(parts).replace("_", " ") if parts and all(x in FIELDS for x in parts) else "input"


def _problems(body: Any) -> str:
    """Turn the API's 422 body ({"detail": ..., "errors": [{"field", "problem", "type"}]}) into a short sentence of OUR words. Server text is never echoed,
    so no name, id, amount or other submitted value can reach the screen."""
    errs = body.get("errors") if isinstance(body, dict) else None
    if isinstance(errs, list) and errs:
        parts = []
        for e in errs[:4]:
            if isinstance(e, dict):
                problem, kind = e.get("problem"), e.get("type")
                said = KNOWN.get(problem) if isinstance(problem, str) else None
                said = said or (BY_TYPE.get(kind) if isinstance(kind, str) else None) or "is not valid"
                parts.append(f"{_field(e.get('field'))}: {said.rstrip('.')}")
        if parts:
            return "Please check the input. " + "; ".join(parts) + "."
    detail = body.get("detail") if isinstance(body, dict) else None
    m = WINDOW.fullmatch(detail.strip()) if isinstance(detail, str) else None
    if m:
        return f"Please check the input: an event must overlap the forecast window {m[1]} to {m[2]}."
    return "Please check the input and try again."


class CortexClient:
    def __init__(self, base_url: str, api_key: str | None = None, http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._key = api_key
        self._http = http or new_http_client()

    # ------------------------------------------------------------------ one place that talks to the network
    def _call(self, method: str, path: str, *, params=None, json=None, not_found: str | None = None, timeout: float | None = None) -> Result:
        headers = {"X-API-Key": self._key} if self._key else {}
        extra = {} if timeout is None else {"timeout": timeout}
        try:
            r = self._http.request(method, self.base_url + path, params=params, json=json, headers=headers, **extra)
        except httpx.TimeoutException:
            return Result(False, message=SLEEPING)
        except (httpx.TransportError, httpx.InvalidURL):
            return Result(False, message=SLEEPING)
        try:
            body = r.json()
        except ValueError:
            body = None
        s = r.status_code
        if 200 <= s < 300:
            return Result(True, data=body, status=s) if body is not None else Result(False, message=BUSY, status=s)
        if s in (401, 403):
            return Result(False, message=DENIED, status=s)
        if s == 404:
            return Result(False, message=not_found or "That was not found in the service.", status=s)
        if s in (400, 422):
            return Result(False, message=_problems(body), status=s)
        if s == 503:
            return Result(False, message="This part of the service has nothing to show yet. Please try again later.", status=s)
        if s == 429:
            return Result(False, message="Too many requests in a short time. Please wait a moment and try again.", status=s)
        return Result(False, message=BUSY, status=s)

    # ------------------------------------------------------------------ the endpoints the console uses
    def health(self) -> Result:
        return self._call("GET", "/v1/health")

    def wake(self, max_wait: float = WAKE_MAX_SECONDS, interval: float = WAKE_INTERVAL, attempt_timeout: float = WAKE_ATTEMPT_TIMEOUT,
             on_attempt=None, sleep=time.sleep, clock=time.monotonic) -> Result:
        """Wake a sleeping host: call /v1/health until it answers, for at most `max_wait` seconds. Only /v1/health is called here.
        No answer, a 5xx, 408, 429 or a page that is not the API's JSON (a host's 'waking up' page) means 'not yet': wait and try again.
        Any other answer (a 401, 403, 404 ...) will not change by waiting, so it is returned at once. `on_attempt(n, seconds_waited)` lets the page show progress."""
        start, n = clock(), 0
        while True:
            n += 1
            if on_attempt:
                on_attempt(n, clock() - start)
            res = self._call("GET", "/v1/health", timeout=attempt_timeout)
            if res.ok:
                return res
            if res.status is not None and 400 <= res.status < 500 and res.status not in (408, 429):
                return res
            left = max_wait - (clock() - start)
            if left <= 0:
                return Result(False, message=NOT_AWAKE, status=res.status)
            sleep(min(interval, left))

    def monitoring(self) -> Result:
        return self._call("GET", "/v1/monitoring", not_found="No monitoring report is published yet.")

    def risk(self, employee_id: str) -> Result:
        eid = (employee_id or "").strip()
        if not EMPLOYEE_ID.fullmatch(eid):
            return Result(False, message="Please type an employee ID such as EMP-0002 (letters, digits and dashes only).")
        return self._call("GET", f"/v1/attrition/risk/{quote(eid, safe='')}",
                          not_found="No risk score for that employee ID. The scores cover the 430 employees active on 30 Sep 2026; IDs look like EMP-0002.")

    def anomaly(self, kind: str, row: dict) -> Result:
        if kind not in ("attendance", "payroll"):
            raise ValueError("kind must be 'attendance' or 'payroll'")
        return self._call("POST", f"/v1/anomaly/{kind}", json=row)

    def chat(self, message: str, session_id: str, user_role: str = "EMPLOYEE", employee_id: str | None = None) -> Result:
        body = {"message": message, "session_id": session_id, "user_role": user_role}
        if employee_id:
            body["employee_id"] = employee_id
        return self._call("POST", "/v1/chat", json=body)

    def rank(self, job_id: str, resumes: list[dict], top_k: int = 5) -> Result:
        return self._call("POST", "/v1/resumes/rank", json={"job_id": job_id, "resumes": resumes, "top_k": top_k},
                          not_found="That job is not known to the service.")

    def forecast(self, metric: str = "headcount_end", department_id: str = "ALL") -> Result:
        return self._call("GET", "/v1/forecast", params={"metric": metric, "department_id": department_id},
                          not_found="There is no forecast for that choice (the attrition rate is for the whole company only).")

    def exits(self) -> Result:
        return self._call("GET", "/v1/forecast/exits")

    def scenario(self, events: list[dict]) -> Result:
        return self._call("POST", "/v1/forecast/scenario", json={"events": events})
