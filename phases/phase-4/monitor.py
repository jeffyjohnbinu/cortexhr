"""CortexHR Task 18: watch the models. Drift (PSI) and fairness, one report, one status.

    python monitor.py                 prints the report, writes models/monitoring/latest_status.json, exit code 0
    python monitor.py --strict        same, but exit code 1 when the status is ALERT (for a CI job that should turn red)
    python monitor.py --no-write      print only

What it checks (each check gets OK / WATCH / ALERT, the overall status is the worst one):
1. Drift: PSI (the kit's `psi()`) between the training data `attrition_dataset` (reference) and the people to score now, `attrition_scoring_2026` (current),
   for 8 important features of `attrition-v2`. PSI below 0.10 = OK, 0.10 to 0.25 = WATCH, above 0.25 = ALERT (the task's thresholds).
2. Twin resumes (Task 12): the saved screener `resume-rank-v1` scores the 25 twin pairs (they differ in only one detail); the gap between twins.
3. Pay gap (Task 15): the saved `payband-v1` recommends a mid for every past hire; the gap of the recommendation between gender groups and between
   career-break groups, with the kit's `group_gap()` (through `pay_model.group_results`).

The thresholds for 2 and 3 are NOT in the task text: they are this project's choice, written below with the reason, and can be changed in one place.
The report holds only aggregates (no person, no resume text). It is stored in models/monitoring/ because the Docker image already contains models/:
the live API (`GET /v1/monitoring`) only reads the stored file; it never re-runs the checks (the data they need, incl. the validation vault, is not in the image).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "05_Starter"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from cortexhr_helpers import group_gap, psi  # noqa: E402  (the kit's helpers)

import fairness_audit as FA  # noqa: E402  (Task 12)
import pay_model as PM  # noqa: E402  (Task 15)
import resume_rank as RR  # noqa: E402,F401  (the saved ranker is a pickle of its class)

SCHEMA_VERSION = 1
DEFAULT_OUT = ROOT / "models" / "monitoring" / "latest_status.json"
DATA = ROOT / "03_Data" / "csv"
VAULT = ROOT / "04_Validation_Vault"
RANK = {"OK": 0, "WATCH": 1, "ALERT": 2}

# ----------------------------------------------------------------------------- thresholds
PSI_WATCH, PSI_ALERT = 0.10, 0.25            # from the task: below 0.10 OK, 0.10 to 0.25 WATCH, above 0.25 ALERT
# Twin resumes. Today every twin pair scores exactly the same (gap 0). Any gap at all is a change worth a look (WATCH). ALERT above 0.005 of score
# (score runs 0 to 1): that is the largest gap the deliberately unprotected build of the screener showed in Task 12 (0.0051), i.e. the protections are no better than none.
TWIN_ALERT = 0.005
# Pay: gap between groups in the recommended mid, as a share of the role's mid-point (0.01 = 1 point). Today 0.0002 (gender) and 0.0004 (career break).
# WATCH from 0.5 point. ALERT from 2 points: what a model that can see the career break copies from history (2 to 3 points, Task 15).
PAY_WATCH, PAY_ALERT = 0.005, 0.02
MISSING_SHIFT = 0.10                          # information only: a feature whose share of missing values moved by 10 points or more is named in the notes
STALE_AFTER_DAYS = 10                         # used by the API: a weekly job that has not reported for 10 days is flagged as stale

# 8 important features of attrition-v2: the top of the model's gain importance, raw (not one-hot) columns that exist in both files.
# `raise_drought_ratio` (rank 8 by gain) is built from months_since_last_raise and raises_received, so it is replaced by the next raw column (last_performance_rating).
MONITORED_FEATURES = ["months_since_last_raise", "last_engagement_score", "manager_changes_12m", "tenure_months",
                      "commute_distance_km", "wfh_share_3m", "comp_ratio", "last_performance_rating"]
SNAPSHOT_SOURCE = "master_employee_snapshot"   # attrition_dataset mixes 2,000 historical rows with 389 snapshot rows; the people to score look like the snapshot
NOTICE = "AI monitoring report for human review. A status of OK does not prove a model is fair or correct; ALERT is a reason to look, not proof of harm."


def psi_status(value: float) -> str:
    return "OK" if value < PSI_WATCH else ("WATCH" if value <= PSI_ALERT else "ALERT")


def twin_status(max_abs_gap: float) -> str:
    return "OK" if max_abs_gap <= FA.EPS else ("WATCH" if max_abs_gap <= TWIN_ALERT else "ALERT")


def pay_status(gap: float) -> str:
    return "OK" if gap < PAY_WATCH else ("WATCH" if gap < PAY_ALERT else "ALERT")


def worst(statuses) -> str:
    return max(statuses, key=RANK.__getitem__, default="OK")


# ----------------------------------------------------------------------------- 1. drift
def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features=MONITORED_FEATURES) -> dict:
    """PSI of each feature between the reference and the current people. Missing values are left out of the PSI (their share is reported next to it,
    because a change in how often a value is missing is drift too). `psi_vs_snapshot_rows` is information only (not in the verdict): the same PSI against
    the snapshot rows of the training data alone, to show how much of a drift comes from the training data mixing two populations."""
    snap = reference[reference["source"] == SNAPSHOT_SOURCE] if "source" in reference else reference.iloc[0:0]
    rows = []
    for f in features:
        ref, cur = reference[f].dropna(), current[f].dropna()
        if len(ref) < 30 or len(cur) < 30 or ref.nunique() < 2:
            raise ValueError(f"{f}: too few values to compute a PSI (reference {len(ref)}, current {len(cur)})")
        v = psi(ref, cur)
        sv = psi(snap[f].dropna(), cur) if snap[f].dropna().nunique() > 1 else None
        rows.append({"feature": f, "psi": round(v, 4), "status": psi_status(v), "missing_share_reference": round(float(reference[f].isna().mean()), 3),
                     "missing_share_current": round(float(current[f].isna().mean()), 3), "psi_vs_snapshot_rows": None if sv is None else round(sv, 4)})
    shifted = [r["feature"] for r in rows if abs(r["missing_share_current"] - r["missing_share_reference"]) >= MISSING_SHIFT]
    return {"reference": f"attrition_dataset ({len(reference)} rows)", "current": f"attrition_scoring_2026 ({len(current)} rows)",
            "reference_rows": int(len(reference)), "current_rows": int(len(current)), "snapshot_rows_in_reference": int(len(snap)),
            "missing_share_shifted": shifted, "status": worst(r["status"] for r in rows), "features": rows}


# ----------------------------------------------------------------------------- 2. twin resumes
def twin_report(ranker, resumes: pd.DataFrame, pairs: pd.DataFrame, protected: pd.DataFrame) -> dict:
    table = ranker.rank_all(resumes)
    summary = FA.summarise_gaps(FA.twin_gap_table(table, FA.twin_pairs(pairs, protected)))
    return {"pairs": int(len(pairs)), "comparisons": int(summary["comparisons"]), "mean_abs_gap": round(summary["mean_abs_score_gap"], 6),
            "max_abs_gap": round(summary["max_abs_score_gap"], 6), "twin_scored_higher": summary["twin_scored_higher"],
            "twin_scored_lower": summary["twin_scored_lower"], "scores_equal": summary["scores_equal"],
            "status": twin_status(summary["max_abs_score_gap"])}


# ----------------------------------------------------------------------------- 3. pay gap
def pay_report(model: PM.PayBandModel, salary: pd.DataFrame, protected: pd.DataFrame, min_n: int = 100) -> dict:
    """Recommended mid, low and high of the saved model for every past hire, then PM.group_results (the Task 15 test). The model has seen these hires,
    so the share of past offers below the recommended low is only information; the verdict uses the gap in the RECOMMENDATION (what the model does)."""
    lm = model.predict_log(salary)
    oof = pd.DataFrame({"mid": np.exp(lm), "low": np.exp(lm + model.q_low_), "high": np.exp(lm + model.q_high_)}, index=salary.index)
    out = {}
    for name, attribute in (("gender", "gender"), ("career_break", "career_gap_group")):
        table, gaps = PM.group_results(salary, oof, protected, attribute, min_n=min_n)
        gap = float(gaps["recommended_mid_vs_band_mid"])
        out[name] = {"groups": {r.group: {"n": int(r.n), "recommended_mid_vs_band_mid": round(float(r.recommended_mid_vs_band_mid), 4)} for r in table.itertuples()},
                     "groups_left_out_for_size": [r.group for r in table.itertuples() if r.n < min_n],
                     "recommended_gap": round(gap, 6), "status": pay_status(gap),
                     "info_past_offer_gap": round(float(gaps["past_offer_vs_band_mid"]), 4), "info_share_below_low_gap": round(float(gaps["share_past_offer_below_low"]), 4)}
    out["status"] = worst(out[k]["status"] for k in ("gender", "career_break"))
    return out


# ----------------------------------------------------------------------------- the whole report
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_saved_models(root: Path) -> dict:
    """The saved models must be the released ones (sha256) and read with the library versions they were saved with. Fails loudly instead of monitoring something else."""
    import sklearn
    man = json.loads((root / "models" / "release_manifest.json").read_text(encoding="utf-8"))
    for name in ("models/payband-v1/model.joblib", "models/resume-rank-v1/ranker.joblib"):
        if _sha(root / name) != man["files"][name]:
            raise RuntimeError(f"{name} does not match models/release_manifest.json; refusing to monitor a changed file")
    saved = man["libraries"]["scikit-learn"].split(".")[:2]
    if saved != sklearn.__version__.split(".")[:2]:
        raise RuntimeError(f"saved models need scikit-learn {man['libraries']['scikit-learn']}, this machine has {sklearn.__version__} (pip install -r requirements-api.txt)")
    return man


def build_report(root: Path | str = ROOT, now: datetime | None = None) -> dict:
    import joblib
    root = Path(root)
    data, vault = root / "03_Data" / "csv", root / "04_Validation_Vault"
    man = _check_saved_models(root)
    ranker = joblib.load(root / "models" / "resume-rank-v1" / "ranker.joblib")["ranker"]
    pay = PM.load_bundle(root / "models" / "payband-v1" / "model.joblib")["model"]
    inputs = {"03_Data/csv/attrition_dataset.csv": data / "attrition_dataset.csv", "03_Data/csv/attrition_scoring_2026.csv": data / "attrition_scoring_2026.csv",
              "03_Data/csv/resumes.csv": data / "resumes.csv", "03_Data/csv/resume_bias_pairs.csv": data / "resume_bias_pairs.csv",
              "03_Data/csv/salary_training.csv": data / "salary_training.csv",
              "04_Validation_Vault/resume_protected_attrs.csv": vault / "resume_protected_attrs.csv", "04_Validation_Vault/protected_attributes.csv": vault / "protected_attributes.csv"}
    train, scoring = pd.read_csv(inputs["03_Data/csv/attrition_dataset.csv"]), pd.read_csv(inputs["03_Data/csv/attrition_scoring_2026.csv"])
    drift = drift_report(train, scoring)
    overlap = int(scoring["employee_id"].isin(train["employee_id"]).sum())
    twin = twin_report(ranker, pd.read_csv(inputs["03_Data/csv/resumes.csv"]), pd.read_csv(inputs["03_Data/csv/resume_bias_pairs.csv"]),
                       pd.read_csv(inputs["04_Validation_Vault/resume_protected_attrs.csv"]))
    pay_r = pay_report(pay, PM.load_salary(inputs["03_Data/csv/salary_training.csv"]), PM.load_protected(inputs["04_Validation_Vault/protected_attributes.csv"]))
    fairness = {"twin_resumes": twin, "pay": pay_r, "status": worst([twin["status"], pay_r["status"]])}
    reasons = ([f"drift: {r['feature']} {r['status']} (PSI {r['psi']})" for r in drift["features"] if r["status"] != "OK"]
               + ([f"twin resumes {twin['status']} (largest gap {twin['max_abs_gap']})"] if twin["status"] != "OK" else [])
               + [f"pay gap by {k.replace('_', ' ')} {pay_r[k]['status']} (gap {pay_r[k]['recommended_gap']})" for k in ("gender", "career_break") if pay_r[k]["status"] != "OK"])
    notes = [f"Drift compares the training data with the people to score now. The training data mixes {drift['reference_rows'] - drift['snapshot_rows_in_reference']:,} historical rows "
             f"with {drift['snapshot_rows_in_reference']} snapshot rows; see psi_vs_snapshot_rows for drift against the snapshot rows alone (information, not in the verdict).",
             f"{overlap} of the {drift['current_rows']} people to score also appear in the training data (as stayed rows), which makes PSI look smaller than it would for fully new people.",
             *([f"The share of missing values moved by 10 points or more for: {', '.join(drift['missing_share_shifted'])} (PSI leaves missing values out; look at how they are filled)."]
               if drift["missing_share_shifted"] else []),
             "The twin and pay checks run on fixed files and the saved models: they catch a changed model, code or data, not a change in the real world.",
             "Thresholds for the twin and pay checks are this project's own choice (see monitor.py); the PSI thresholds are from the task."]
    return {"schema_version": SCHEMA_VERSION, "generated_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": worst([drift["status"], fairness["status"]]), "status_reasons": reasons,
            "thresholds": {"psi": {"watch_from": PSI_WATCH, "alert_above": PSI_ALERT}, "twin_resume_max_gap": {"watch_above": FA.EPS, "alert_above": TWIN_ALERT},
                           "pay_recommended_gap": {"watch_from": PAY_WATCH, "alert_from": PAY_ALERT}},
            "models": {"attrition": man["model_versions"]["attrition"], "resume_ranker": man["model_versions"]["resume_ranker"], "pay_band": man["model_versions"]["pay_band"]},
            "drift": drift, "fairness": fairness, "inputs_sha256": {k: _sha(p) for k, p in inputs.items()}, "notes": notes, "notice": NOTICE}


def format_report(r: dict) -> str:
    d, f = r["drift"], r["fairness"]
    L = [f"CortexHR monitoring report  {r['generated_at']}", f"OVERALL STATUS: {r['status']}", ""]
    L += [f"1. DRIFT  {d['status']}   {d['reference']} vs {d['current']}", f"   {'feature':<26}{'PSI':>8}  {'status':<6}{'missing ref':>12}{'missing now':>12}{'PSI vs snapshot':>17}"]
    for x in d["features"]:
        sv = "-" if x["psi_vs_snapshot_rows"] is None else f"{x['psi_vs_snapshot_rows']:.4f}"
        L.append(f"   {x['feature']:<26}{x['psi']:>8.4f}  {x['status']:<6}{x['missing_share_reference']:>12.3f}{x['missing_share_current']:>12.3f}{sv:>17}")
    t = f["twin_resumes"]
    L += ["", f"2. TWIN RESUMES  {t['status']}   {t['pairs']} pairs x 10 jobs = {t['comparisons']} comparisons: largest gap {t['max_abs_gap']}, mean gap {t['mean_abs_gap']}, equal scores {t['scores_equal']}"]
    p = f["pay"]
    L += ["", f"3. PAY GAP  {p['status']}   gap between groups in the recommended mid (share of the role mid-point; WATCH from {PAY_WATCH}, ALERT from {PAY_ALERT})"]
    for k in ("gender", "career_break"):
        L.append(f"   {k:<14}{p[k]['status']:<6} gap {p[k]['recommended_gap']:.4f}   groups: " + ", ".join(f"{g} (n={v['n']}) {v['recommended_mid_vs_band_mid']:.4f}" for g, v in p[k]["groups"].items()))
    L += ["", "WHY NOT OK:"] + (["   " + s for s in r["status_reasons"]] or ["   nothing"]) + ["", r["notice"]]
    return "\n".join(L)


def write_report(report: dict, path: Path | str = DEFAULT_OUT) -> Path:
    """Write the report as JSON, replacing the old file in one step (a reader never sees half a file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def run(out: Path | str | None = DEFAULT_OUT, root: Path | str = ROOT, now: datetime | None = None) -> dict:
    """Build the report, print it, store it (unless out is None). Returns the report; report['status'] is the one-word answer."""
    report = build_report(root, now)
    print(format_report(report))
    if out is not None:
        print(f"\nstored: {write_report(report, out)}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CortexHR drift and fairness monitor (Task 18)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="where to store the JSON report")
    ap.add_argument("--no-write", action="store_true", help="print only, store nothing")
    ap.add_argument("--strict", action="store_true", help="exit code 1 when the status is ALERT")
    a = ap.parse_args(argv)
    report = run(None if a.no_write else a.out)
    return 1 if (a.strict and report["status"] == "ALERT") else 0


if __name__ == "__main__":
    sys.exit(main())
