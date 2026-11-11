"""CortexHR Task 10: the only place that talks to the mock HR service (05_Starter/mock_services/mock_server.py).

Every call carries the header  X-Demo-User: <employee id of the person asking>. The mock service answers "me" calls for
THAT user only, so even a bug in the chatbot cannot read another employee's record through it. Standard library only
(urllib), so there is no extra dependency, and tests can pass any object with the same `get` method.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_URL = "http://localhost:9000"
TIMEOUT_SECONDS = 3.0


class HRUnavailable(Exception):
    """The HR service did not answer (not running, timeout, or a 5xx). The bot replies with the on_failure text."""


@dataclass
class HRResponse:
    status: int
    data: Any = None


class HRClient:
    def __init__(self, base_url: Optional[str] = None, timeout: float = TIMEOUT_SECONDS):
        self.base_url = (base_url or os.environ.get("CORTEXHR_MOCK_URL") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    def get(self, path: str, params: Optional[dict] = None, user: Optional[str] = None) -> HRResponse:
        url = self.base_url + path + ("?" + urllib.parse.urlencode(params) if params else "")
        req = urllib.request.Request(url, headers={"Accept": "application/json", **({"X-Demo-User": user} if user else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return HRResponse(r.status, json.loads(r.read().decode("utf-8")))
        except urllib.error.HTTPError as e:            # 4xx are answers (401 unknown user, 404 nothing for that month); 5xx are failures
            if e.code >= 500:
                raise HRUnavailable(f"HR service returned {e.code}") from e
            return HRResponse(e.code, None)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as e:
            raise HRUnavailable(f"HR service not reachable: {type(e).__name__}") from e
