"""Task 8: save the fitted detectors and the reason-code logic into models/.

    python export_models.py              (writes into models/)
    python export_models.py --out DIR    (writes into another folder)

Writes
  models/attendance_detector.joblib   fitted AttendanceDetector + score range + version
  models/payroll_detector.joblib      fitted PayrollDetector + score range + version
  models/intent_classifier.joblib     fitted IntentBot (TF-IDF + logistic regression, FAQ answers, reply templates, threshold)
  models/reason_catalogue.json        every reason code, its meaning, how money is worked out, thresholds
  models/manifest.json                sha256 of each file, library versions, rows used. The API checks it at start-up.
  models/MODEL_CARD.md                one-page model card (template: 05_Starter/MODEL_CARD_TEMPLATE.md)

Training is label-free: the detectors are fitted on the unlabeled attendance and payroll tables only.
The files are tied to the pandas / numpy / scikit-learn versions that saved them (recorded in manifest.json): on a machine with
different versions, run this script again there. Only load joblib files you made yourself: joblib is pickle underneath and can run code.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import anomaly as A  # noqa: E402
import anomaly_results as R  # noqa: E402
import nlu  # noqa: E402
import payroll_anomaly as P  # noqa: E402

MODELS = ROOT / "models"
DATA = ROOT / "03_Data" / "csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flag_rate_by_group(df: pd.DataFrame, flagged_ids: set, key: str, group: str) -> dict:
    g = df.assign(f=df[key].isin(flagged_ids)).groupby(group)["f"].agg(["mean", "size"])
    g = g[g["size"] >= 30]                                      # tiny groups say nothing
    return {str(k): round(float(v), 3) for k, v in g["mean"].items()}


def chatbot_card_section() -> str:
    path = ROOT / "reports" / "task9_test_metrics.csv"
    if not path.exists():
        return ""
    m = pd.read_csv(path, index_col=0).iloc[:, 0]
    return f"""**Chatbot intent classifier (`{nlu.MODEL_VERSION}`, Task 9).** Understands 33 HR intents from a message: cleaning and one-edit typo repair, word and character TF-IDF, logistic regression. Below a confidence of {nlu.CONFIDENCE_THRESHOLD:.2f} it does not guess: it says it is not sure and gives the HR contact. Measured on the 132-message test set (never used for choices): accuracy of the best guess {m['accuracy_best_guess']:.1%}; with the fallback it answers {int(m['answered'])} of {int(m['messages'])} and {m['accuracy_when_answered']:.1%} of those answers are right ({int(m['wrong_but_answered'])} confident wrong answers, {int(m['right_but_declined'])} right answers declined). Cross-validation on the training messages looks far better (about 99%) only because they are near-copies of each other. Limits: trained on 858 templated English messages; unseen phrasings are often missed; it answers only HR policy questions and never looks up a person's own data (Task 10).

"""


def model_card(att, pay, att_flags, pay_flags, att_ref, pay_ref) -> str:
    m5 = pd.read_csv(ROOT / "reports" / "task5_metrics.csv", index_col=0)
    m6 = pd.read_csv(ROOT / "reports" / "task6_overall.csv", index_col=0)
    c5, c6 = m5.loc["Combined (model OR rules)"], m6.loc["Combined (model OR rules): reported"]
    r6 = m6.loc["Rules only (R1-R6)"]
    att_job = flag_rate_by_group(att, att_flags, A.KEY, "job_level")
    pay_job = flag_rate_by_group(pay, pay_flags, P.KEY, "job_level")
    att_dep = flag_rate_by_group(att, att_flags, A.KEY, "department_id")
    pay_dep = flag_rate_by_group(pay, pay_flags, P.KEY, "department_id")
    r5 = m5.loc["Rules only (R1 + R2)"]
    only6, real6 = int(c6.flagged - r6.flagged), int(c6.caught - r6.caught)       # payroll flags found by the model only, and how many were real
    only5, real5 = int(c5.flagged - r5.flagged), int(c5.caught - r5.caught)
    ex = pd.read_csv(ROOT / "reports" / "task7_anomaly_results.csv")
    example = ex[ex.reason_code == "NEGATIVE_NET_PAY"].iloc[0].reason_text           # a real sentence from the Task 7 table
    gap = lambda d: f"{min(d.values()):.1%} to {max(d.values()):.1%}"          # noqa: E731
    chat_section = chatbot_card_section()
    return f"""# Model Card: CortexHR anomaly detectors, attendance and payroll   (CX-20)

**Purpose** Flag attendance months and payslips that a person should check, with a reason code, a plain sentence and (payroll) the money at risk. **Not for** deciding anything about a person on its own (pay, discipline, hiring): a flag only asks a human to look. Not for any other country, pay system or payroll rules than the ones in this data.

**Data** `attendance_monthly_features` ({len(att):,} employee-months) and `payroll_monthly_features` ({len(pay):,} payslips), months {pd.to_datetime(pay.month).min():%Y-%m} to {pd.to_datetime(pay.month).max():%Y-%m}. Fitted with no labels. No names, gender, age, religion or other protected columns are used. Payroll uses pay amounts, days and overtime; attendance uses day counts and hours.

**Method** Attendance: 11 ratio features, IsolationForest (300 trees, 3% flagged) plus 2 rules (R1 zero attendance month, R2 days do not add up). Payroll: 12 ratio features, IsolationForest (300 trees, 2.5% flagged) plus 6 rules (duplicate payment, net not above zero, gross / deductions / net do not add up, overtime policy). A row is flagged if the model or any rule fires. Validation: measured against hidden injected-error labels after the flags were frozen; labels never used for fitting.

**Metrics** (hidden labels, `04_Validation_Vault`)

| Detector | Flagged | Precision | Recall |
|---|---|---|---|
| Attendance, model OR rules | {int(c5.flagged)} | {c5.precision:.3f} | {c5.recall:.3f} |
| Payroll, model OR rules | {int(c6.flagged)} | {c6.precision:.3f} | {c6.recall:.3f} |
| Payroll, rules only | {int(r6.flagged)} | {r6.precision:.3f} | {r6.recall:.3f} |

Payroll rules alone are always right but find 78% of the injected errors; the model adds a few more at the price of many false alarms. Weak spots: missed PF deduction (1 of 15 found) and moderate overtime spikes (10 of 15). This is a synthetic dataset with injected errors; real payroll will behave differently.

**Explanations** Every flag carries a reason code and a sentence with that row's own numbers. Example, `NEGATIVE_NET_PAY`: "{example}". Codes and the way money is worked out: `models/reason_catalogue.json`.

**Fairness** No protected attributes are used, but flag rates were checked by group (share of rows flagged): attendance by job level {gap(att_job)}, by department {gap(att_dep)}; payroll by job level {gap(pay_job)}, by department {gap(pay_dep)}. Differences are expected in part (more pay components at senior levels). They are a warning to look at, not proof of bias, and no correction was made.

**Limits & risks** A single payslip sent alone cannot be found to be a duplicate (that needs the other payslip; use the batch endpoint). Flags found only by the model are right far less often (payroll {real6} of {only6}, attendance {real5} of {only5} in the measurement); treat them as a second pass after the rule-proven flags. Drift signs to watch: share of rows flagged moving far from 2.5 to 3%, many new pay components, a change in the working-day calendar. Refit with `python export_models.py` after such a change.

{chat_section}**Version & owner** attendance `{R.ATT_MODEL}`, payroll `{R.PAY_MODEL}`. Exported {date.today():%Y-%m-%d}. Owner: <your name>
"""


def main(out: Path | str | None = None) -> None:
    """Fit and save everything. out = folder to write into (default: models/, next to this file)."""
    models_dir = Path(out) if out else MODELS
    models_dir.mkdir(parents=True, exist_ok=True)
    att = pd.read_csv(DATA / "attendance_monthly_features.csv")
    pay = pd.read_csv(DATA / "payroll_monthly_features.csv")
    att_det = A.AttendanceDetector().fit(att)
    pay_det = P.PayrollDetector().fit(pay)
    att_sc, pay_sc = att_det.score(att), pay_det.score(pay)
    att_ref, pay_ref = R.reference_range(att_sc), R.reference_range(pay_sc)

    joblib.dump({"detector": att_det, "ref": att_ref, "model_version": R.ATT_MODEL, "source_dataset": R.ATT_SOURCE,
                 "trained_rows": len(att)}, models_dir / "attendance_detector.joblib", compress=3)
    joblib.dump({"detector": pay_det, "ref": pay_ref, "model_version": R.PAY_MODEL, "source_dataset": R.PAY_SOURCE,
                 "trained_rows": len(pay)}, models_dir / "payroll_detector.joblib", compress=3)

    train = pd.read_csv(DATA / "chatbot_nlu_training.csv")
    bot = nlu.IntentBot().fit(train, pd.read_csv(DATA / "hr_faq.csv"), pd.read_csv(DATA / "chatbot_responses.csv"))
    joblib.dump({"bot": bot, "model_version": nlu.MODEL_VERSION, "trained_rows": len(train)}, models_dir / "intent_classifier.joblib", compress=3)

    catalogue = {
        "reason_codes": {k: {"dataset": v[0], "meaning": v[1], "comes_from": v[2], "money_at_risk_is": v[3]} for k, v in R.REASONS.items()},
        "thresholds": {"rule_certain_score": R.RULE_CERTAIN_SCORE, "long_unpaid_streak_days": R.LONG_STREAK_DAYS, "many_late_arrivals": R.MANY_LATE,
                       "overtime_cap_hours": 50, "overtime_rate_multiple": 2, "hourly_rate_basis": "monthly fixed gross / (26 days x 8 hours)"},
        "score_scaling": {"attendance": {"low": att_ref[0], "high": att_ref[1]}, "payroll": {"low": pay_ref[0], "high": pay_ref[1]}},
        "model_versions": {"attendance": R.ATT_MODEL, "payroll": R.PAY_MODEL},
    }
    (models_dir / "reason_catalogue.json").write_text(json.dumps(catalogue, indent=2), encoding="utf-8")

    (models_dir / "MODEL_CARD.md").write_text(
        model_card(att, pay, set(att_sc[att_sc.flagged][A.KEY]), set(pay_sc[pay_sc.flagged][P.KEY]), att_ref, pay_ref), encoding="utf-8")

    files = ["attendance_detector.joblib", "payroll_detector.joblib", "intent_classifier.joblib", "reason_catalogue.json", "MODEL_CARD.md"]
    manifest = {"files": {f: sha256(models_dir / f) for f in files},
                "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
                "trained_rows": {"attendance": len(att), "payroll": len(pay), "intent": len(train)},
                "model_versions": {**catalogue["model_versions"], "chat": nlu.MODEL_VERSION}, "exported": date.today().isoformat()}
    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for f in files + ["manifest.json"]:
        print(f"{f:32s} {(models_dir / f).stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--out" else None)
