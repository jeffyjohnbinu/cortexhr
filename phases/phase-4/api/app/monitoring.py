"""Task 18: reads the stored monitoring report (written by monitor.py) for GET /v1/monitoring.

It never re-runs the checks: they need the training data and the validation vault, which are not in the Docker image. It only reads and checks one JSON file
(models/monitoring/latest_status.json, which the image already contains because it contains models/), and adds how old it is.
Set CORTEXHR_MONITORING_FILE to read another file (tests).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from . import schemas_v1 as V

ROOT = Path(__file__).resolve().parents[2]
ENV = "CORTEXHR_MONITORING_FILE"
STALE_AFTER_DAYS = 10          # keep equal to monitor.STALE_AFTER_DAYS (a test checks); monitor.py is not in the image, so the value is repeated here


def status_file() -> Path:
    return Path(os.environ.get(ENV) or ROOT / "models" / "monitoring" / "latest_status.json")


def load_report(now: datetime | None = None) -> dict | None:
    """The stored report with `report_age_days` and `stale` added, or None when the file is missing, unreadable or not a valid report
    (the caller answers 503: a monitor that cannot say anything must not look healthy)."""
    try:
        raw = json.loads(status_file().read_text(encoding="utf-8"))
        made = datetime.strptime(raw["generated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        age = max(0.0, ((now or datetime.now(timezone.utc)) - made).total_seconds() / 86400)
        return V.MonitoringOut(**raw, report_age_days=round(age, 2), stale=age > STALE_AFTER_DAYS).model_dump()
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return None
