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
