"""Loads the Task 11 to 16 models for the live API, once at start-up, after checking every file against models/release_manifest.json,
and turns API requests into answers. The Phase 2 models (anomaly detectors, chatbot) are loaded by service.py as before."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "05_Starter"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import attrition_model as A  # noqa: E402
import attrition_risk as RISK  # noqa: E402
import forecast as FC  # noqa: E402
import pay_model as PM  # noqa: E402
import resume_rank as RR  # noqa: E402

from . import service  # noqa: E402

REFIT_HINT = "Re-create them on this machine with:  python tools/export_v1_models.py   (after the Task 13, 15 and 16 model files are in place)"
TEXT_SUFFIXES = {".csv", ".json"}
RANK_NOTICE = ("Ranking supports a human reading the resumes. It is not a hiring decision. Resumes with a missing skills section may be under-scored: read them.")
PAY_NOTE = "A recommended range for a human (manager and HR) to decide on; it is advice, not an offer. It uses only job-related inputs (band, market index, experience, level)."
FORECAST_NOTICE = ("AI-generated forecast for human review. Assumes no new hiring freeze or hiring drive; the 80% range comes from the errors this method made in the past "
                   "and is not a promise.")


def data_dir() -> Path:
    return Path(os.environ.get("CORTEXHR_DATA_DIR", ROOT / "03_Data" / "csv"))


def _sha(path: Path) -> str:
    b = path.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if path.suffix in TEXT_SUFFIXES else b).hexdigest()


def _major_minor(v: str) -> str:
    return ".".join(v.split(".")[:2])


def library_problems(built_with: dict) -> list[str]:
    """Same rule as Phase 2 (pandas, numpy: same major; scikit-learn: same major.minor) plus lightgbm (same major.minor)."""
    import lightgbm
    problems = service.library_problems({k: v for k, v in built_with.items() if k in ("pandas", "numpy", "scikit-learn")})
    if "lightgbm" in built_with and _major_minor(built_with["lightgbm"]) != _major_minor(lightgbm.__version__):
        problems.append(f"lightgbm: saved with {built_with['lightgbm']}, this machine has {lightgbm.__version__}")
    return problems


@dataclass
class V1:
    attrition: dict
    risk: pd.DataFrame            # the 430-person report of Task 14, indexed by employee_id
    pay: dict
    ranker: object
    forecast: dict
    manifest: dict

    @property
    def versions(self) -> dict:
        return {"attrition": self.attrition["version"], "pay_band": self.pay["version"], "resume_ranker": self.manifest["model_versions"]["resume_ranker"],
                "forecast": self.forecast["model_version"]}


def load_v1(root: Path | None = None, data: Path | None = None) -> V1:
    """Refuse any file whose sha256 differs from the manifest, refuse other library versions, then load. Called once at start-up."""
    root = Path(root or ROOT)
    man = json.loads((root / "models" / "release_manifest.json").read_text(encoding="utf-8"))
    data = Path(data or data_dir())
    paths = {name: (data / Path(name).name if name.startswith("03_Data/") else root / name) for name in man["files"]}
    for name, want in man["files"].items():
        if _sha(paths[name]) != want:
            raise RuntimeError(f"{name} does not match models/release_manifest.json (changed or corrupted); refusing to load it")
    problems = library_problems(man["libraries"])
    if problems:
        raise RuntimeError("The saved models cannot be read safely here because the library versions differ (" + "; ".join(problems) + "). " + REFIT_HINT)
    try:
        attrition = A.load_bundle(paths["models/attrition-v2/model.joblib"])
        pay = PM.load_bundle(paths["models/payband-v1/model.joblib"])
        ranker = joblib.load(paths["models/resume-rank-v1/ranker.joblib"])["ranker"]
    except Exception as e:
        raise RuntimeError(f"Could not read a saved model ({type(e).__name__}). It was saved with {man['libraries']}. " + REFIT_HINT) from e
    rows = pd.read_csv(paths["03_Data/csv/attrition_scoring_2026.csv"])
    report, _, _ = RISK.build_risk_report(attrition, rows)          # exactly the Task 14 report: the 430 people are their own reference, bands are cohort-relative
    return V1(attrition=attrition, risk=report.set_index("employee_id", drop=False), pay=pay, ranker=ranker,
              forecast=FC.load_artifact(paths["models/headcount-flow-v1/model.json"]), manifest=man)


# ------------------------------------------------------------------ attrition
def risk_for(v1: V1, employee_id: str) -> dict | None:
    if employee_id not in v1.risk.index:
        return None
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in v1.risk.loc[employee_id].to_dict().items()}


# ------------------------------------------------------------------ resumes
def rank_resumes(v1: V1, job_id: str, resumes: list[tuple[str, str]], top_k: int) -> dict | None:
    """Redact, score and rank. Returns None for an unknown job id. Resume text is used in memory only: it is not stored and not logged."""
    ranker = v1.ranker
    if job_id not in ranker.jobs_:
        return None
    df = pd.DataFrame({"resume_id": [r[0] for r in resumes], "resume_text": [r[1] for r in resumes]})
    prep = ranker.prepare(df)
    table = ranker.rank_job(job_id, df, prep)
    skills = prep.set_index("resume_id")["skills"]
    out = []
    for row in table.head(top_k).to_dict("records"):
        s = skills[row["resume_id"]]
        s = [x for x in (s.split(";") if isinstance(s, str) else list(s)) if str(x).strip()]
        years = row["years_found"]
        out.append({"rank": int(row["rank"]), "resume_id": row["resume_id"], "score": float(row["score"]),
                    "parts": {k: round(float(row[k]), 3) for k in ("required_coverage", "nice_coverage", "text_similarity", "experience_fit")},
                    "skills_found": [x.strip() for x in s], "years_found": None if pd.isna(years) else float(years), "explanation": RR.explain(row)})
    return {"model_version": v1.versions["resume_ranker"], "job_id": job_id, "candidates_scored": int(len(table)), "ranked": out, "notice": RANK_NOTICE}


# ------------------------------------------------------------------ pay bands
def recommend_pay(v1: V1, rows) -> list[dict]:
    df = pd.DataFrame([{"band_mid_2026": r.band_mid_2026, "market_index": r.market_index, "prior_experience_years": r.prior_experience_years, "job_level": r.job_level} for r in rows])
    rec = v1.pay["model"].recommend(df)
    return [{"reference": r.reference, "recommended_low": int(a), "recommended_mid": int(b), "recommended_high": int(c), "currency": "INR",
             "model_version": v1.versions["pay_band"], "note": PAY_NOTE}
            for r, a, b, c in zip(rows, rec.recommended_low, rec.recommended_mid, rec.recommended_high)]


# ------------------------------------------------------------------ forecast
def _month_str(v) -> str:
    return pd.Timestamp(v).strftime("%Y-%m-%d")


def forecast_rows(v1: V1, metric: str | None, department_id: str | None) -> list[dict]:
    t = FC.forecast_from_artifact(v1.forecast)
    if metric:
        t = t[t.metric == metric]
    if department_id:
        t = t[t.department_id == department_id]
    t = t.assign(forecast_month=t.forecast_month.map(_month_str))
    return t[["forecast_id", "metric", "department_id", "forecast_month", "forecast_value", "lower_80", "upper_80", "method"]].to_dict("records")


def exits_rows(v1: V1) -> list[dict]:
    t = FC.exits_table(v1.forecast["state"], v1.forecast["ranges"])
    return [{"forecast_month": _month_str(r.forecast_month), "forecast_value": float(r.forecast_value), "lower_80": float(r.lower_80), "upper_80": float(r.upper_80)} for r in t.itertuples()]


def scenario_rows(v1: V1, events: list[dict]) -> list[dict]:
    window = FC.future_months(v1.forecast["as_of"])
    lo, hi = window[0].strftime("%Y-%m"), window[-1].strftime("%Y-%m")
    for e in events:
        if e["end"] < lo or e["start"] > hi:
            raise ValueError(f"an event must overlap the forecast window {lo} to {hi}")
    t = FC.scenario_from_artifact(v1.forecast, events)
    return [{"forecast_month": _month_str(r.forecast_month), "headcount_end": float(r.headcount_end), "lower_80": float(r.lower_80), "upper_80": float(r.upper_80), "exits": float(r.exits)}
            for r in t.itertuples()]
