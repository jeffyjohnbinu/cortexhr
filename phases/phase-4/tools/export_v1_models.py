"""Task 17: save what the live API needs beyond the Phase 2 models, and write the hash manifest the API checks at start-up.

  python tools/export_v1_models.py

1. Fits the Task 11 resume ranker on job_descriptions + resumes (exactly as the Task 11 notebook did: ResumeRanker().fit(jobs, resumes)) and saves it to
   models/resume-rank-v1/ranker.joblib. The saved object holds the skill dictionary, the job texts, the word weights (idf) and one normaliser. It holds NO resume text:
   tests/test_api_v1.py checks that. This way the deployed service does not need resumes.csv.
2. Writes models/release_manifest.json: sha256 of every model file the API loads, of the attrition scoring file it reads, and the library versions the models were
   saved with. The API refuses to start if a hash or a library version does not match (a pickle must only be read by the versions that wrote it).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "05_Starter"):
    sys.path.insert(0, str(p))
import resume_rank as RR  # noqa: E402

MODELS = ROOT / "models"
RANK_DIR = MODELS / "resume-rank-v1"
RANK_VERSION = "resume-rank-v1"
# (path relative to the project, is it text?) text files are hashed with line endings normalised so a Windows checkout gives the same hash
FILES = {"models/attrition-v2/model.joblib": False, "models/payband-v1/model.joblib": False, "models/resume-rank-v1/ranker.joblib": False,
         "models/headcount-flow-v1/model.json": True, "03_Data/csv/attrition_scoring_2026.csv": True}


def sha256(path: Path, text: bool) -> str:
    b = path.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if text else b).hexdigest()


def export_ranker() -> dict:
    jobs = pd.read_csv(ROOT / "03_Data" / "csv" / "job_descriptions.csv")
    resumes = pd.read_csv(ROOT / "03_Data" / "csv" / "resumes.csv")
    ranker = RR.ResumeRanker().fit(jobs, resumes)
    RANK_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": RANK_VERSION, "ranker": ranker}, RANK_DIR / "ranker.joblib")
    meta = {"model_version": RANK_VERSION, "what": "Task 11 resume ranker: skills and years found in redacted text, similarity over job words only (no label read, no name/gender/age/college tier)",
            "weights": ranker.weights, "similarity_full": ranker.similarity_full_, "skill_dictionary_size": len(ranker.extractor_.skills), "jobs": sorted(ranker.jobs_),
            "fitted_on": {"job_descriptions_rows": len(jobs), "resumes_rows": len(resumes), "note": "resume text is NOT stored in the saved file"},
            "libraries": {"pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__}, "owner": "(project owner to fill in)"}
    (RANK_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_manifest() -> dict:
    man = {"files": {f: sha256(ROOT / f, text) for f, text in FILES.items()},
           "libraries": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__},
           "model_versions": {"attrition": "attrition-v2", "pay_band": "payband-v1", "resume_ranker": RANK_VERSION, "forecast": "headcount-flow-v1"}}
    (MODELS / "release_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


if __name__ == "__main__":
    print(json.dumps(export_ranker(), indent=1)[:600])
    print(json.dumps(write_manifest(), indent=1))
