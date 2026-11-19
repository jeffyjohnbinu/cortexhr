"""Test helpers for Task 10: the REAL mock HR service (05_Starter/mock_services/mock_server.py) run in-process, plus a spy that records every call."""
import importlib.util
from pathlib import Path

from hr_client import HRResponse

ROOT = Path(__file__).resolve().parents[1]
MOCK_SERVER = ROOT / "05_Starter" / "mock_services" / "mock_server.py"


class InProcessMock:
    """Calls the real mock_server.py app through FastAPI's TestClient (no port needed). Same `get(path, params, user)` as hr_client.HRClient,
    so the bot cannot tell the difference. Records every call so tests can check what was asked, and as whom."""

    def __init__(self):
        from fastapi.testclient import TestClient
        spec = importlib.util.spec_from_file_location("mock_server_under_test", MOCK_SERVER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.client = TestClient(module.app)
        self.calls: list[tuple] = []

    def get(self, path, params=None, user=None):
        self.calls.append((path, dict(params or {}), user))
        r = self.client.get(path, params=params or None, headers={"X-Demo-User": user} if user else {})
        return HRResponse(r.status_code, r.json() if r.status_code == 200 else None)


class DownHR:
    """An HR service that is not running."""

    def __init__(self):
        self.calls = []

    def get(self, path, params=None, user=None):
        from hr_client import HRUnavailable
        self.calls.append((path, params, user))
        raise HRUnavailable("not running")


class FakeAI:
    """Stands in for api/app/chat_ai.LiveAI (the Task 17 models) so dialogue tests need no model files. Records every call. Same three methods and shapes."""

    def __init__(self):
        self.calls: list[tuple] = []

    def attrition_risk(self, employee_id):
        self.calls.append(("risk", employee_id))
        if employee_id == "EMP-9998":
            return None
        return {"risk_band": "Medium", "risk_score_12m": 0.31, "top_reason_1": "2 manager change(s) in 12 months",
                "top_reason_2": "pay is 12% below the role midpoint (0.88x)", "top_reason_3": "Low engagement score (2.8/5)"}

    def forecast(self, metric, department_id):
        self.calls.append(("forecast", metric, department_id))
        return {"rows": [{"forecast_month": "2026-10-01", "forecast_value": 410.4, "lower_80": 405.0, "upper_80": 416.0},
                         {"forecast_month": "2027-03-01", "forecast_value": 431.2, "lower_80": 410.0, "upper_80": 452.0}]}

    def pay_recommend(self, inputs):
        self.calls.append(("pay", dict(inputs)))
        if inputs["job_level"] > 10:
            raise ValueError("outside the allowed ranges")
        return {"recommended_low": 1300000, "recommended_mid": 1450000, "recommended_high": 1600000, "note": "A recommended range for a human to decide on; it is advice, not an offer."}
