"""One shared API key for the endpoints that return or accept employee-level data.

Set the environment variable CORTEXHR_API_KEY on the server (never in the repository). Callers send it in the header  X-API-Key.
With the variable unset the service runs open (development and tests) and /v1/health says so ("auth": "disabled").
Open on purpose: /v1/health, the company-level forecast (/v1/forecast*, no personal data) and the demo page.
The key is compared in constant time and is never written to a log or echoed back.
"""
from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException

ENV = "CORTEXHR_API_KEY"


def auth_enabled() -> bool:
    return bool(os.environ.get(ENV))


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    key = os.environ.get(ENV)
    if not key:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.encode("utf-8"), key.encode("utf-8")):
        raise HTTPException(status_code=401, detail="invalid or missing API key (send header X-API-Key)")
