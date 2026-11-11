"""CortexHR API. Run from the project folder:   uvicorn api.app.main:app --port 8000     then open /docs

Task 8: the anomaly endpoints (single row and batch). Task 9: /v1/chat (intent + reply). Task 10: the same endpoint with slots, memory, permissions and the mock HR service. Detectors are loaded once, at start-up, after their
sha256 is checked against models/manifest.json. The attrition endpoint stays as in the starter skeleton
(501) until its task.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import service
from .schemas import (MAX_BATCH_ROWS, AnomalyResult, AttendanceBatchIn, AttendanceIn, BatchOut, ChatIn, ChatOut,
                      PayrollBatchIn, PayrollIn, RiskOut)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = service.load_models()          # once, not on every request
    app.state.dialogue = service.make_dialogue(app.state.models)      # Task 10: session memory lives here, one per process
    yield


app = FastAPI(title="CortexHR API", version="0.2.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_input(request: Request, exc: RequestValidationError):
    """A clear 422 that names the field and the problem, and never echoes the submitted values back
    (payslips are salary data; the default handler would repeat them in the response and the logs)."""
    problems = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "problem": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": problems})


@app.get("/v1/health")
def health():
    m = app.state.models
    return {"status": "ok", "service": "cortexhr", "models": m.versions, "max_batch_rows": MAX_BATCH_ROWS}


@app.post("/v1/anomaly/attendance", response_model=AnomalyResult)
def anomaly_attendance(row: AttendanceIn):
    return service.score_attendance_one(app.state.models, row)


@app.post("/v1/anomaly/payroll", response_model=AnomalyResult)
def anomaly_payroll(row: PayrollIn):
    return service.score_payroll_one(app.state.models, row)


@app.post("/v1/anomaly/attendance/batch", response_model=BatchOut)
def anomaly_attendance_batch(batch: AttendanceBatchIn):
    return service.score_attendance_batch(app.state.models, batch.rows)


@app.post("/v1/anomaly/payroll/batch", response_model=BatchOut)
def anomaly_payroll_batch(batch: PayrollBatchIn):
    return service.score_payroll_batch(app.state.models, batch.rows)


@app.get("/v1/attrition/risk/{employee_id}", response_model=RiskOut)
def attrition(employee_id: str):
    raise HTTPException(501, "CX-14: load your saved model and explain the score")


@app.post("/v1/chat", response_model=ChatOut)
def chat(msg: ChatIn):
    """Task 9: intent + reply. Below the confidence threshold the reply is a polite 'I am not sure' with the HR contact.
    Task 10: with employee_id the bot remembers the session (slots, follow-ups), checks the role and calls the mock HR service as that employee.
    Without employee_id it behaves as in Task 9 for personal data (it says it cannot look it up)."""
    return service.chat_reply(app.state.models, msg.message, msg.session_id, msg.user_role, msg.employee_id, app.state.dialogue)
