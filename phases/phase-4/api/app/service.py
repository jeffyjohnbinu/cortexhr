"""Loads the saved detectors once, checks them against the manifest, and turns API rows into official results."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import anomaly as A  # noqa: E402
import anomaly_results as R  # noqa: E402
import payroll_anomaly as P  # noqa: E402

MODEL_FILES = ["attendance_detector.joblib", "payroll_detector.joblib", "intent_classifier.joblib", "reason_catalogue.json"]
NONE_CODE = "NONE"


def models_dir() -> Path:
    return Path(os.environ.get("CORTEXHR_MODELS_DIR", ROOT / "models"))


@dataclass
class Models:
    attendance: dict
    payroll: dict
    chat: dict
    manifest: dict

    @property
    def versions(self) -> dict:
        return {"attendance": self.attendance["model_version"], "payroll": self.payroll["model_version"], "chat": self.chat["model_version"]}


REFIT_HINT = "Re-create them on this machine with:  python export_models.py   (then start the service again)"


def _major(v: str) -> str:
    return v.split(".")[0]


def _major_minor(v: str) -> str:
    return ".".join(v.split(".")[:2])


def library_problems(built_with: dict) -> list[str]:
    """Pickles are only safe to read with the library versions that wrote them. pandas and numpy: same major version;
    scikit-learn: same major.minor. Returns one plain sentence per mismatch (empty list = fine)."""
    now = {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__}
    same = {"pandas": _major, "numpy": _major, "scikit-learn": _major_minor}
    return [f"{lib}: saved with {built_with[lib]}, this machine has {now[lib]}" for lib in now
            if lib in built_with and same[lib](built_with[lib]) != same[lib](now[lib])]


def load_models(directory: Path | None = None) -> Models:
    """Read the manifest, refuse any file whose sha256 differs, then load. Called once at start-up."""
    d = Path(directory or models_dir())
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for name in MODEL_FILES:
        want = manifest["files"][name]
        got = hashlib.sha256((d / name).read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"model file {name} does not match manifest.json (changed or corrupted); refusing to load it")
    libs = manifest["libraries"]
    problems = library_problems(libs)
    if problems:
        raise RuntimeError("The saved models cannot be read safely here because the library versions differ (" + "; ".join(problems) + "). " + REFIT_HINT)
    if libs.get("scikit-learn") != sklearn.__version__:
        warnings.warn(f"models were saved with scikit-learn {libs.get('scikit-learn')}, this is {sklearn.__version__}: if anything looks wrong, re-run export_models.py")
    loaded = {}
    for name in ("attendance_detector.joblib", "payroll_detector.joblib", "intent_classifier.joblib"):
        try:
            loaded[name] = joblib.load(d / name)
        except Exception as e:                                   # a pickle written by other library versions fails in many different ways
            raise RuntimeError(f"Could not read {name} ({type(e).__name__}). The file was saved with {libs}. " + REFIT_HINT) from e
    return Models(attendance=loaded["attendance_detector.joblib"], payroll=loaded["payroll_detector.joblib"],
                  chat=loaded["intent_classifier.joblib"], manifest=manifest)


# ---------------------------------------------------------------- rows -> frames
def _now() -> str:
    return pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")


def attendance_frame(rows) -> pd.DataFrame:
    recs = []
    for i, r in enumerate(rows):
        d = r.model_dump()
        d["month"] = d["month"].strftime("%Y-%m-%d")
        if d["attendance_rate"] is None:
            d["attendance_rate"] = min(1.0, d["present_days"] / d["scheduled_days"])
        d["attendance_feature_id"] = d["attendance_feature_id"] or f"ADHOC-A{i + 1:04d}"
        recs.append(d)
    return pd.DataFrame(recs)


def payroll_frame(rows) -> pd.DataFrame:
    recs = []
    for i, r in enumerate(rows):
        d = r.model_dump()
        d["month"] = d["month"].strftime("%Y-%m-%d")
        d["payroll_item_id"] = d["payroll_item_id"] or f"ADHOC-P{i + 1:04d}"
        recs.append(d)
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- scoring
def _records(df: pd.DataFrame) -> list[dict]:
    out = df.astype(object).where(pd.notna(df), None)
    return out.to_dict("records")


def _unflagged(df, det, ref, source, key, model_version, money_zero, scored_at) -> pd.DataFrame:
    """A row nothing flagged still gets an answer: score, flagged N, reason code NONE."""
    sc = det.score(df)
    score = R.scale_scores(sc["model_score"], *ref)
    text = ("No anomaly found: nothing in this payslip breaks a rule or looks unusual" if source == R.PAY_SOURCE
            else "No anomaly found: nothing in this attendance month breaks a rule or looks unusual")
    return pd.DataFrame({
        "result_id": [f"AN-{uuid.uuid4().hex[:8].upper()}" for _ in range(len(df))], "source_dataset": source,
        "record_id": df[key].values, "employee_id": df["employee_id"].values, "period": [R._period(m) for m in df["month"]],
        "anomaly_score": score.round(3).values, "flagged": "N", "reason_code": NONE_CODE, "reason_text": text,
        "money_at_risk": 0.0 if money_zero else np.nan, "model_version": model_version, "scored_at": scored_at})[R.OFFICIAL_COLUMNS]


def _single(flagged: pd.DataFrame, none_row: pd.DataFrame, scored_at: str) -> dict:
    if len(flagged):
        row = R.rank_and_format([flagged], scored_at).iloc[:1].copy()
        row["result_id"] = f"AN-{uuid.uuid4().hex[:8].upper()}"
    else:
        row = none_row
    return _records(row)[0]


def score_attendance_one(models: Models, row) -> dict:
    m, scored_at, df = models.attendance, _now(), attendance_frame([row])
    flagged = R.explain_attendance(df, m["detector"], ref=m["ref"])
    none = _unflagged(df, m["detector"], m["ref"], R.ATT_SOURCE, A.KEY, m["model_version"], False, scored_at)
    return _single(flagged, none, scored_at)


def score_payroll_one(models: Models, row) -> dict:
    m, scored_at, df = models.payroll, _now(), payroll_frame([row])
    flagged = R.explain_payroll(df, m["detector"], ref=m["ref"])
    none = _unflagged(df, m["detector"], m["ref"], R.PAY_SOURCE, P.KEY, m["model_version"], True, scored_at)
    return _single(flagged, none, scored_at)


def score_attendance_batch(models: Models, rows) -> dict:
    m, df = models.attendance, attendance_frame(rows)
    flagged = R.explain_attendance(df, m["detector"], ref=m["ref"])
    res = R.rank_and_format([flagged], _now()) if len(flagged) else pd.DataFrame(columns=R.OFFICIAL_COLUMNS)
    return {"model_version": m["model_version"], "rows_received": len(df), "rows_flagged": len(res), "results": _records(res)}


def score_payroll_batch(models: Models, rows) -> dict:
    m, df = models.payroll, payroll_frame(rows)
    flagged = R.explain_payroll(df, m["detector"], ref=m["ref"])
    res = R.rank_and_format([flagged], _now()) if len(flagged) else pd.DataFrame(columns=R.OFFICIAL_COLUMNS)
    return {"model_version": m["model_version"], "rows_received": len(df), "rows_flagged": len(res), "results": _records(res)}


def make_dialogue(models: Models, v1=None):
    """Task 10: the dialogue manager (slots, session memory, permissions, mock HR service) around the Task 9 classifier. Built once at start-up.
    The HR service address comes from CORTEXHR_MOCK_URL (default http://localhost:9000). With the Task 17 models (v1) the attrition, headcount and
    pay-band questions are answered by those models (chat_ai.py); without them the assistant says those services are not connected."""
    import dialogue
    from . import chat_ai
    return dialogue.build_manager(models.chat["bot"], model_version=models.chat["model_version"], ai=chat_ai.LiveAI(v1) if v1 is not None else None)


def chat_reply(models: Models, message: str, session_id: str | None = None, user_role: str = "EMPLOYEE", employee_id: str | None = None, manager=None) -> dict:
    """Reply for one message. With a dialogue manager (the API always passes one) the bot remembers the session, fills slots, checks the
    role and calls the HR service. Without one it is the Task 9 single-message bot. The message text is never logged or stored here."""
    if manager is not None:
        return manager.handle(session_id or "anonymous", message, user_role, employee_id)
    r = models.chat["bot"].reply(message)
    return {"intent": r.intent, "reply": r.reply, "slots": {}, "confidence": r.confidence, "source": r.source,
            "fallback": r.fallback, "model_version": models.chat["model_version"], "awaiting": None, "follow_up": False}
