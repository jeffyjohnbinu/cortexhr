"""Request and response shapes for the CortexHR anomaly API.

Validation rule: reject input that cannot be real (text in a number field, negative days, more than 24 hours in a
day, a missing field). Never reject a value that is merely suspicious (60 overtime hours, net pay below zero, days
that do not add up): finding those is the whole job of the detectors.
"""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_BATCH_ROWS = 1000

Days = Annotated[int, Field(ge=0, le=31)]
Count = Annotated[int, Field(ge=0, le=62)]
Money = Annotated[float, Field(ge=0, le=1e9, allow_inf_nan=False)]
Hours = Annotated[float, Field(ge=0, le=744, allow_inf_nan=False)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)   # a misspelt field is an error, not silently ignored


class AttendanceIn(_Strict):
    """One employee-month of attendance. Only five fields are required; the rest default to 0."""
    employee_id: str = Field(min_length=1, max_length=30)
    month: date
    scheduled_days: Annotated[int, Field(ge=1, le=31)]
    present_days: Days
    avg_hours_worked: Annotated[float, Field(ge=0, le=24, allow_inf_nan=False)]
    wfh_days: Days = 0
    half_days_unpaid: Count = 0
    paid_leave_days: Days = 0
    unpaid_absence_days: Days = 0
    longest_unpaid_streak_days: Days = 0
    late_arrivals: Count = 0
    overtime_hours: Hours = 0
    attendance_rate: Optional[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]] = None   # default: present / scheduled
    attendance_feature_id: Optional[str] = Field(default=None, max_length=40)
    department_id: Optional[str] = Field(default=None, max_length=20)
    job_level: Optional[Annotated[int, Field(ge=1, le=10)]] = None


class PayrollIn(_Strict):
    """One payslip. Required: who, which month, fixed gross, payable days, gross, total deductions, net."""
    employee_id: str = Field(min_length=1, max_length=30)
    month: date
    monthly_fixed_gross: Money
    payable_days: Annotated[float, Field(ge=0, le=31, allow_inf_nan=False)]
    gross_pay: Money
    total_deductions: Money
    net_pay: Annotated[float, Field(ge=-1e9, le=1e9, allow_inf_nan=False)]       # below zero is allowed: that is a finding
    overtime_eligible: Literal["Y", "N"] = "N"
    overtime_hours_paid: Hours = 0
    overtime_pay: Money = 0
    variable_pay: Money = 0
    pf_employee: Money = 0
    esi_employee: Money = 0
    professional_tax: Money = 0
    tds: Money = 0
    other_deductions: Money = 0
    lop_days: Annotated[float, Field(ge=0, le=31, allow_inf_nan=False)] = 0
    payroll_item_id: Optional[str] = Field(default=None, max_length=40)
    run_id: Optional[str] = Field(default=None, max_length=30)
    department_id: Optional[str] = Field(default=None, max_length=20)
    role_id: Optional[str] = Field(default=None, max_length=20)
    job_level: Optional[Annotated[int, Field(ge=1, le=10)]] = None
    variable_pay_type: Optional[str] = Field(default=None, max_length=40)


def _unique_ids(rows, field: str):
    ids = [getattr(r, field) for r in rows if getattr(r, field)]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{field} must be unique inside one batch")
    return rows


class AttendanceBatchIn(_Strict):
    rows: list[AttendanceIn] = Field(min_length=1, max_length=MAX_BATCH_ROWS)
    _check = field_validator("rows")(lambda rows: _unique_ids(rows, "attendance_feature_id"))


class PayrollBatchIn(_Strict):
    rows: list[PayrollIn] = Field(min_length=1, max_length=MAX_BATCH_ROWS)
    _check = field_validator("rows")(lambda rows: _unique_ids(rows, "payroll_item_id"))


class AnomalyResult(BaseModel):
    """Exactly the 12 columns of the official sample_anomaly_results sheet, in the same order.
    flagged is "Y" or "N"; an unflagged row has reason_code NONE."""
    result_id: str
    source_dataset: str
    record_id: str
    employee_id: str
    period: str
    anomaly_score: float = Field(ge=0, le=1)
    flagged: Literal["Y", "N"]
    reason_code: str
    reason_text: str
    money_at_risk: Optional[float] = None
    model_version: str
    scored_at: str


class BatchOut(BaseModel):
    model_version: str
    rows_received: int
    rows_flagged: int
    results: list[AnomalyResult]          # flagged rows only, ranked like reports/task7_anomaly_results.csv


# kept from the starter skeleton (Tasks 9, 10 and the attrition track fill these in later)
class RiskOut(BaseModel):
    employee_id: str; risk_score_12m: float = Field(ge=0, le=1); risk_band: str; top_reason_1: str; top_reason_2: str; top_reason_3: str; model_version: str


MAX_MESSAGE_CHARS = 500


class ChatIn(_Strict):
    """One chat message. A blank message, a message over 500 characters, a missing session id or an unknown role is a 422."""
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: str = Field(min_length=1, max_length=64)
    user_role: Literal["EMPLOYEE", "HR", "ADMIN"] = "EMPLOYEE"
    employee_id: Optional[str] = Field(default=None, min_length=1, max_length=30)    # Task 10: who is asking (X-Demo-User for the HR service). Without it the bot cannot look up personal data


class ChatOut(BaseModel):
    intent: str                     # the best guess, also when the bot declines to answer
    reply: str
    slots: dict = {}                # Task 10: what the bot understood: month (YYYY-MM), leave_type, department, role, employee_name
    confidence: float = Field(ge=0, le=1)
    source: str                     # fallback | template | faq:FAQ-xx | refusal | needs_data | clarify | forbidden | service | service_error | service_unavailable
    fallback: bool                  # True = "I am not sure": the reply is the polite fallback with the HR contact
    model_version: str
    awaiting: Optional[str] = None  # Task 10: the slot the bot is asking for ('month' ...) when source == "clarify"
    follow_up: bool = False         # Task 10: True when the bot used the previous question to understand this one

