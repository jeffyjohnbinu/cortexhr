"""CortexHR API. Run from the project folder:   uvicorn api.app.main:app --port 8000     then open /docs

Task 8: the anomaly endpoints (single row and batch). Task 9: /v1/chat (intent + reply). Task 10: the same endpoint with slots, memory, permissions and the mock HR service. Detectors are loaded once, at start-up, after their
sha256 is checked against models/manifest.json.
Task 17: one live service. Adds attrition risk (Task 14), resume ranking (Task 11), pay bands (Task 15) and the headcount forecast (Task 16), loaded once at start-up after their
sha256 is checked against models/release_manifest.json; a shared API key (security.py) for everything that handles employee-level data; a demo page at /.
Task 18: GET /v1/monitoring returns the latest stored drift and fairness report of monitor.py (read only; key needed).
Start the whole thing (this API and the mock HR service the chatbot calls) with:  python serve.py
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as Path_
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from . import live, monitoring, service
from .security import auth_enabled, require_key
from . import schemas_v1 as V
from .schemas import (MAX_BATCH_ROWS, AnomalyResult, AttendanceBatchIn, AttendanceIn, BatchOut, ChatIn, ChatOut,
                      PayrollBatchIn, PayrollIn, RiskOut)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = service.load_models()          # once, not on every request
    app.state.v1 = live.load_v1()                     # Task 17: the other four models, same rule
    app.state.dialogue = service.make_dialogue(app.state.models, app.state.v1)      # Task 10: session memory lives here, one per process
    yield


API_VERSION = "1.0.0"
STATIC = Path(__file__).resolve().parent / "static"
PROTECTED = [Depends(require_key)]       # employee-level data: needs the API key when CORTEXHR_API_KEY is set
app = FastAPI(title="CortexHR API", version=API_VERSION, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_input(request: Request, exc: RequestValidationError):
    """A clear 422 that names the field and the problem, and never echoes the submitted values back
    (payslips are salary data; the default handler would repeat them in the response and the logs)."""
    problems = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "problem": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": problems})


def _mock_hr_state() -> str:
    """The chatbot's HR service: 'up', 'down' or 'not_configured' (a quick check, half a second at most)."""
    import os
    import hr_client
    if not os.environ.get("CORTEXHR_MOCK_URL"):
        return "not_configured"
    try:
        return "up" if hr_client.HRClient(timeout=0.5).get("/api/v1/holidays").status == 200 else "down"
    except hr_client.HRUnavailable:
        return "down"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/v1/health")
def health():
    m, v = app.state.models, app.state.v1
    mock = _mock_hr_state()
    return {"status": "ok" if mock != "down" else "degraded", "service": "cortexhr", "api_version": API_VERSION, "models": {**m.versions, **v.versions},
            "max_batch_rows": MAX_BATCH_ROWS, "auth": "enabled" if auth_enabled() else "disabled", "mock_hr": mock}


@app.post("/v1/anomaly/attendance", response_model=AnomalyResult, dependencies=PROTECTED)
def anomaly_attendance(row: AttendanceIn):
    return service.score_attendance_one(app.state.models, row)


@app.post("/v1/anomaly/payroll", response_model=AnomalyResult, dependencies=PROTECTED)
def anomaly_payroll(row: PayrollIn):
    return service.score_payroll_one(app.state.models, row)


@app.post("/v1/anomaly/attendance/batch", response_model=BatchOut, dependencies=PROTECTED)
def anomaly_attendance_batch(batch: AttendanceBatchIn):
    return service.score_attendance_batch(app.state.models, batch.rows)


@app.post("/v1/anomaly/payroll/batch", response_model=BatchOut, dependencies=PROTECTED)
def anomaly_payroll_batch(batch: PayrollBatchIn):
    return service.score_payroll_batch(app.state.models, batch.rows)


@app.get("/v1/attrition/risk/{employee_id}", response_model=V.RiskFullOut, dependencies=PROTECTED)
def attrition(employee_id: str = Path_(pattern=V.EMPLOYEE_ID)):
    """Task 14: the 12-month leaving risk of one employee of the 30 Sep 2026 scoring cohort: score, band and the three plain-English reasons.
    The band is relative to that cohort (High = top 10%, Medium = next 20%). A support signal for HR, never a decision (see model_note)."""
    r = live.risk_for(app.state.v1, employee_id)
    if r is None:
        raise HTTPException(404, "no risk score for that employee_id")
    return r


@app.post("/v1/resumes/rank", response_model=V.ResumeRankOut, dependencies=PROTECTED)
def resumes_rank(body: V.ResumeRankIn):
    """Task 11: rank the submitted resumes against one job. Name, e-mail, city, gender, age and college words are removed before scoring; nothing is stored or logged."""
    out = live.rank_resumes(app.state.v1, body.job_id, [(r.resume_id, r.resume_text) for r in body.resumes], body.top_k)
    if out is None:
        raise HTTPException(404, "unknown job_id")
    return out


@app.post("/v1/pay/recommend", response_model=V.PayOut, dependencies=PROTECTED)
def pay_recommend(row: V.PayIn):
    """Task 15: a low / mid / high pay range for a role from four job-related inputs. Advice for a human, never an offer."""
    return live.recommend_pay(app.state.v1, [row])[0]


@app.post("/v1/pay/recommend/batch", response_model=V.PayBatchOut, dependencies=PROTECTED)
def pay_recommend_batch(batch: V.PayBatchIn):
    return {"model_version": app.state.v1.versions["pay_band"], "rows_received": len(batch.rows), "results": live.recommend_pay(app.state.v1, batch.rows)}


@app.get("/v1/forecast", response_model=V.ForecastOut)
def forecast(metric: str | None = Query(default=None, pattern="^(" + "|".join(V.METRICS) + ")$"),
             department_id: str | None = Query(default=None, pattern="^(" + "|".join(V.DEPARTMENTS) + ")$")):
    """Task 16: headcount (ALL and D01..D10) and the company attrition rate for the next 6 months, with 80% ranges. Company-level, no personal data: open."""
    rows = live.forecast_rows(app.state.v1, metric, department_id)
    if not rows:
        raise HTTPException(404, "no forecast for that metric and department_id (the attrition rate is company-level: department_id ALL)")
    f = app.state.v1.forecast
    return {"model_version": f["model_version"], "trained_through": f["as_of"], "rows": rows, "notice": live.FORECAST_NOTICE}


@app.get("/v1/forecast/exits", response_model=V.ExitsOut)
def forecast_exits():
    f = app.state.v1.forecast
    return {"model_version": f["model_version"], "trained_through": f["as_of"], "rows": live.exits_rows(app.state.v1), "notice": live.FORECAST_NOTICE}


@app.post("/v1/forecast/scenario", response_model=V.ScenarioOut)
def forecast_scenario(body: V.ScenarioIn):
    """What if a hiring freeze or a hiring drive happened inside the forecast window? Company headcount and exits only; a rough what-if, not the official forecast."""
    try:
        rows = live.scenario_rows(app.state.v1, [e.model_dump() for e in body.events])
    except ValueError as e:
        raise HTTPException(422, str(e))
    f = app.state.v1.forecast
    return {"model_version": f["model_version"], "trained_through": f["as_of"], "scenario": [e.model_dump() for e in body.events], "rows": rows,
            "notice": live.FORECAST_NOTICE + " Event sizes come from only a few past events and are rough."}


@app.get("/v1/monitoring", response_model=V.MonitoringOut, dependencies=PROTECTED)
def monitoring_status():
    """Task 18: the latest stored drift (PSI) and fairness report, with its overall status OK / WATCH / ALERT and how old it is. It is written by monitor.py on a schedule
    and only read here. 503 when there is no valid report (a monitor that says nothing must not look healthy). Aggregates only: no person, no resume text."""
    r = monitoring.load_report()
    if r is None:
        raise HTTPException(503, "no valid monitoring report is available (run: python monitor.py)")
    return r


@app.post("/v1/chat", response_model=ChatOut, dependencies=PROTECTED)
def chat(msg: ChatIn):
    """Task 9: intent + reply. Below the confidence threshold the reply is a polite 'I am not sure' with the HR contact.
    Task 10: with employee_id the bot remembers the session (slots, follow-ups), checks the role and calls the mock HR service as that employee.
    Without employee_id it behaves as in Task 9 for personal data (it says it cannot look it up)."""
    return service.chat_reply(app.state.models, msg.message, msg.session_id, msg.user_role, msg.employee_id, app.state.dialogue)
