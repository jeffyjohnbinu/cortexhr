"""Request and response shapes for the Task 17 endpoints (attrition, resume ranking, pay bands, forecast).

Same rule as the Phase 2 schemas: reject input that cannot be real, forbid extra fields (so a misspelt field, or a gender / age / college_tier field, is a 422),
never echo submitted values back.
"""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EMPLOYEE_ID = r"^[A-Za-z0-9_\-]{1,30}$"
MAX_RESUMES, MAX_RESUME_CHARS, MIN_RESUME_CHARS, MAX_TOP_K = 200, 20_000, 50, 50
MAX_PAY_ROWS = 200
DEPARTMENTS = ["ALL"] + [f"D{i:02d}" for i in range(1, 11)]
METRICS = ["headcount_end", "attrition_rate_monthly_pct"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ------------------------------------------------------------------ attrition (Task 14): the 11 columns of the official sample_attrition_risk sheet
class RiskFullOut(BaseModel):
    prediction_id: str
    employee_id: str
    department_id: str
    as_of_date: str
    risk_score_12m: float = Field(ge=0, le=1)
    risk_band: Literal["High", "Medium", "Low"]
    top_reason_1: str
    top_reason_2: str
    top_reason_3: str
    model_version: str
    model_note: str


# ------------------------------------------------------------------ resume ranking (Task 11, as written in docs/task11_ranking_api_notes)
class ResumeIn(_Strict):
    resume_id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_\-.]+$")
    resume_text: str = Field(min_length=MIN_RESUME_CHARS, max_length=MAX_RESUME_CHARS)


class ResumeRankIn(_Strict):
    job_id: str = Field(pattern=r"^J\d{2}$")
    resumes: list[ResumeIn] = Field(min_length=1, max_length=MAX_RESUMES)
    top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = 10

    @field_validator("resumes")
    @classmethod
    def _unique(cls, rows):
        ids = [r.resume_id for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("resume_id must be unique inside one request")
        return rows


class RankedResume(BaseModel):
    rank: int
    resume_id: str
    score: float
    parts: dict
    skills_found: list[str]
    years_found: Optional[float] = None
    explanation: str


class ResumeRankOut(BaseModel):
    model_version: str
    job_id: str
    candidates_scored: int
    ranked: list[RankedResume]
    notice: str


# ------------------------------------------------------------------ pay bands (Task 15): four job-related inputs, nothing about the person
class PayIn(_Strict):
    band_mid_2026: Annotated[float, Field(gt=0, le=1e8, allow_inf_nan=False)]
    market_index: Annotated[float, Field(gt=0, le=10, allow_inf_nan=False)]
    prior_experience_years: Annotated[float, Field(ge=0, le=60, allow_inf_nan=False)]
    job_level: Annotated[int, Field(ge=1, le=10)]
    reference: Optional[str] = Field(default=None, max_length=40, pattern=r"^[A-Za-z0-9_\-.]+$")      # your own id, returned as sent (for matching rows in a batch)


class PayBatchIn(_Strict):
    rows: list[PayIn] = Field(min_length=1, max_length=MAX_PAY_ROWS)


class PayOut(BaseModel):
    reference: Optional[str] = None
    recommended_low: int
    recommended_mid: int
    recommended_high: int
    currency: str = "INR"
    model_version: str
    note: str


class PayBatchOut(BaseModel):
    model_version: str
    rows_received: int
    results: list[PayOut]


# ------------------------------------------------------------------ forecast (Task 16)
class ForecastRow(BaseModel):
    forecast_id: str
    metric: str
    department_id: str
    forecast_month: str
    forecast_value: float
    lower_80: float
    upper_80: float
    method: str


class ForecastOut(BaseModel):
    model_version: str
    trained_through: str
    rows: list[ForecastRow]
    notice: str


class ExitsRow(BaseModel):
    forecast_month: str
    forecast_value: float
    lower_80: float
    upper_80: float


class ExitsOut(BaseModel):
    model_version: str
    trained_through: str
    metric: str = "exits"
    department_id: str = "ALL"
    rows: list[ExitsRow]
    notice: str


class ScenarioEvent(_Strict):
    kind: Literal["freeze", "drive"]
    start: str = Field(pattern=r"^\d{4}-\d{2}$")
    end: str = Field(pattern=r"^\d{4}-\d{2}$")
    department_id: Literal["ALL", "D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"] = "ALL"

    @model_validator(mode="after")
    def _order(self):
        if self.end < self.start:
            raise ValueError("end must not be before start")
        return self


class ScenarioIn(_Strict):
    events: list[ScenarioEvent] = Field(min_length=1, max_length=5)


class ScenarioRow(BaseModel):
    forecast_month: str
    headcount_end: float
    lower_80: float
    upper_80: float
    exits: float


class ScenarioOut(BaseModel):
    model_version: str
    trained_through: str
    scenario: list[dict]
    rows: list[ScenarioRow]
    notice: str


# ------------------------------------------------------------------ monitoring (Task 18): the stored report of monitor.py, aggregates only
class MonitoringOut(BaseModel):
    schema_version: int
    generated_at: str
    report_age_days: float
    stale: bool                       # True when the last report is older than monitoring.STALE_AFTER_DAYS: the scheduled job may have stopped
    status: Literal["OK", "WATCH", "ALERT"]
    status_reasons: list[str]
    thresholds: dict
    models: dict
    drift: dict
    fairness: dict
    inputs_sha256: dict
    notes: list[str]
    notice: str
