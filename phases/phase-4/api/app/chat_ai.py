"""Connects the HR assistant (dialogue.py) to the live models of Task 17, in-process: the same functions the endpoints call, with the same input checks.

    attrition_risk  <- GET  /v1/attrition/risk/{employee_id}   (live.risk_for; one employee of the scoring cohort, same id pattern as the endpoint)
    forecast        <- GET  /v1/forecast                        (live.forecast_rows; metric and department_id as the endpoint accepts them)
    pay_recommend   <- POST /v1/pay/recommend                   (schemas_v1.PayIn checks the four inputs, then live.recommend_pay)

Who may ask is decided in dialogue.py from the reply table (HR and ADMIN only) and the verified employee id, before any call reaches this file.
Nothing here stores or logs a question.
"""
from __future__ import annotations

import re

from pydantic import ValidationError

from . import live
from . import schemas_v1 as V


class LiveAI:
    def __init__(self, v1: live.V1):
        self.v1 = v1

    def attrition_risk(self, employee_id: str) -> dict | None:
        if not re.fullmatch(V.EMPLOYEE_ID, employee_id or ""):
            raise ValueError("employee id not valid")
        return live.risk_for(self.v1, employee_id)

    def forecast(self, metric: str, department_id: str) -> dict | None:
        if metric not in V.METRICS or department_id not in V.DEPARTMENTS:
            raise ValueError("metric or department not valid")
        rows = live.forecast_rows(self.v1, metric, department_id)
        return {"rows": rows, "model_version": self.v1.forecast["model_version"], "notice": live.FORECAST_NOTICE} if rows else None

    def pay_recommend(self, inputs: dict) -> dict:
        try:
            row = V.PayIn(**inputs)
        except ValidationError as e:
            raise ValueError("pay inputs outside the allowed ranges") from e
        return live.recommend_pay(self.v1, [row])[0]
