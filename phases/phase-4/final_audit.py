"""CortexHR Task 20: re-run every evaluation one last time, from the SAVED models and the data files, and write the final numbers.

    python final_audit.py            # writes reports/task20_final_evaluation.json and reports/task20_final_evaluation.csv

The released production models (models/) are NOT retrained, replaced or tuned by this audit: they are loaded exactly as the live service loads
them, scored against the hidden labels or checked for fairness, and the numbers are written down. The one place where models are fitted is the
attrition cross-validation: to measure out-of-sample performance it fits separate, temporary models on each training fold (logistic regression
and LightGBM with the fixed settings stored in models/attrition-v2/metadata.json) and a temporary calibrator on out-of-fold scores. These
measurement models are discarded; nothing is written to models/. The nested tuning of Task 13 is not repeated; its stored result is quoted.
Model cards (docs/model_cards/) quote these numbers. tests/test_final_audit.py checks that the cards and this file agree.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "05_Starter"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from cortexhr_helpers import binary_report, group_gap, risk_bands  # noqa: E402

import anomaly as A  # noqa: E402
import attrition_model as AM  # noqa: E402
import features as F  # noqa: E402
import forecast as FC  # noqa: E402
import monitor as MON  # noqa: E402
import nlu  # noqa: E402
import pay_model as PM  # noqa: E402
import payroll_anomaly as P  # noqa: E402
import resume_rank as RR  # noqa: E402

DATA, VAULT, MODELS = ROOT / "03_Data" / "csv", ROOT / "04_Validation_Vault", ROOT / "models"
OUT_JSON, OUT_CSV = ROOT / "reports" / "task20_final_evaluation.json", ROOT / "reports" / "task20_final_evaluation.csv"
warnings.filterwarnings("ignore")


def _r(x, n=3):
    return None if x is None else round(float(x), n)


# ------------------------------------------------------------------------------------------------ anomaly detectors (Tasks 5 to 8)
def anomaly() -> dict:
    att, pay = pd.read_csv(DATA / "attendance_monthly_features.csv"), pd.read_csv(DATA / "payroll_monthly_features.csv")
    la = pd.read_csv(VAULT / "unlock_CX-05_attendance_anomaly_labels.csv")
    lp = pd.read_csv(VAULT / "unlock_CX-06_payroll_anomaly_labels.csv")
    da = joblib.load(MODELS / "attendance_detector.joblib")["detector"]
    dp = joblib.load(MODELS / "payroll_detector.joblib")["detector"]
    sa, sp = da.score(att), dp.score(pay)
    out = {"attendance_rows": len(att), "payroll_rows": len(pay), "attendance_labels": len(la), "payroll_labels": len(lp)}
    out["attendance_model_or_rules"] = A.catch_rate(sa[sa.flagged][A.KEY], la)
    out["payroll_model_or_rules"] = P.catch_rate(sp[sp.flagged][P.KEY], lp)
    out["payroll_rules_only"] = P.catch_rate(sp[sp.rule_flag][P.KEY], lp)
    out["payroll_model_only"] = P.catch_rate(sp[sp.model_flag & ~sp.rule_flag][P.KEY], lp)
    out["attendance_recall_by_type"] = A.recall_by_type(sa[sa.flagged][A.KEY], la)["recall"].to_dict()
    out["payroll_recall_by_type"] = P.recall_by_type(sp[sp.flagged][P.KEY], lp)["recall"].to_dict()
    return out


# ------------------------------------------------------------------------------------------------ chatbot (Tasks 9 and 10)
def chatbot() -> dict:
    saved = joblib.load(MODELS / "intent_classifier.joblib")
    bot, test = saved["bot"], pd.read_csv(DATA / "chatbot_test_set.csv")
    rep = [bot.reply(t) for t in test["text"]]
    pred = np.array([r.intent for r in rep])
    answered = np.array([not r.fallback for r in rep])
    right = pred == test["expected_intent"].to_numpy()
    return {"model_version": saved["model_version"], "test_messages": len(test), "intents": int(test["expected_intent"].nunique()),
            "accuracy_best_guess": _r(right.mean()), "answered": int(answered.sum()), "answered_share": _r(answered.mean()),
            "precision_of_answered": _r(right[answered].mean()), "confident_wrong": int((answered & ~right).sum()),
            "right_but_declined": int((~answered & right).sum()), "threshold": bot.threshold}


# ------------------------------------------------------------------------------------------------ resume ranker (Tasks 11 and 12)
def resumes() -> dict:
    ranker = joblib.load(MODELS / "resume-rank-v1" / "ranker.joblib")["ranker"]
    res, labels = pd.read_csv(DATA / "resumes.csv"), pd.read_csv(DATA / "resume_job_labels.csv")
    table = ranker.rank_all(res)
    q = RR.ranking_quality(table, labels)
    rnd = RR.random_baseline(table, labels)
    pairs = pd.read_csv(DATA / "resume_bias_pairs.csv")
    prot = pd.read_csv(VAULT / "resume_protected_attrs.csv")
    twin = MON.twin_report(ranker, res, pairs, prot)
    return {"quality": {k: _r(v) for k, v in q.items()}, "random_precision_at_5": _r(rnd.get("precision_at_5", next(iter(rnd.values())))), "twin": twin}


# ------------------------------------------------------------------------------------------------ attrition (Tasks 13 and 14)
def attrition() -> dict:
    bundle = AM.load_bundle(MODELS / "attrition-v2" / "model.joblib")
    meta = json.loads((MODELS / "attrition-v2" / "metadata.json").read_text(encoding="utf-8"))
    X, y, _ = F.load_attrition()
    att, pay = F.load_monthly()
    folds = list(AM.task3_folds(X, y))
    mats = AM.split_matrices(X, y, folds, lambda: AM.make_pipeline(att, pay, False))
    oof_l, pf_l = AM.cv_predict(AM.logreg, mats, len(y))
    oof_g, pf_g = AM.cv_predict(lambda: AM.lgbm(**meta["params"]), mats, len(y))
    cal = AM.ScoreCalibrator("sigmoid").fit(oof_g, y)          # same calibration recipe as the saved model, on out-of-fold scores
    pcal = cal.predict(oof_g)
    out = {"rows": int(len(y)), "leavers": int(y.sum()), "base_rate": _r(y.mean(), 4),
           "cv_logistic_regression": {"roc_auc": _r(pf_l.roc_auc.mean()), "roc_auc_sd": _r(pf_l.roc_auc.std()), "pr_auc": _r(pf_l.pr_auc.mean()), **{k: _r(v) for k, v in AM.top_fraction_report(y, oof_l).items()}},
           "cv_lightgbm_saved_settings": {"roc_auc": _r(pf_g.roc_auc.mean()), "roc_auc_sd": _r(pf_g.roc_auc.std()), "pr_auc": _r(pf_g.pr_auc.mean()), **{k: _r(v) for k, v in AM.top_fraction_report(y, oof_g).items()}},
           "calibration_out_of_fold": {k: _r(v, 4) for k, v in AM.calibration_summary(y, pcal).items()},
           "stored_nested_cv": {"roc_auc": _r(meta["cv_nested"]["roc_auc_mean"]), "roc_auc_sd": _r(meta["cv_nested"]["roc_auc_sd"]), "pr_auc": _r(meta["cv_nested"]["pr_auc_mean"])},
           "stored_gain_over_lr": {"gain": _r(meta["gain_over_logistic_regression"]["default_vs_lr_roc_auc"], 4), "ci95": [_r(v, 3) for v in meta["gain_over_logistic_regression"]["ci95"]],
                                   "real": meta["gain_over_logistic_regression"]["is_real_by_prestated_rule"]}}
    # the 430 people scored today
    sc = pd.read_csv(DATA / "attrition_scoring_2026.csv")
    risk = AM.predict_risk(bundle, sc)
    bands = pd.Series(risk_bands(risk["probability"]), index=risk.employee_id)
    out["scored_people"] = int(len(sc))
    out["bands"] = {k: int(v) for k, v in bands.value_counts().reindex(["High", "Medium", "Low"]).items()}
    out["score_mean"], out["score_max"] = _r(risk.probability.mean(), 4), _r(risk.probability.max(), 4)
    out["same_as_saved_report"] = _same_as_report(risk, bands)
    # fairness of the scores: first test of attrition-v2 (the protected file is used only here, never as a model input)
    prot = pd.read_csv(VAULT / "protected_attributes.csv").sort_values("record_type").drop_duplicates("person_ref")
    chk = pd.read_csv(VAULT / "protected_attributes.csv")
    conflict = int((chk.groupby("person_ref")["gender"].nunique() > 1).sum())
    m = risk.assign(band=bands.to_numpy()).merge(prot, left_on="employee_id", right_on="person_ref", how="left")
    fair = {"people_with_attributes": int(m.gender.notna().sum()), "people_with_conflicting_gender_rows": conflict}
    for col in ("gender", "age_band"):
        means, gap = group_gap(m["probability"], m[col])
        high = m.assign(h=m.band.eq("High")).groupby(col)["h"].mean()
        n = m.groupby(col).size()
        fair[col] = {"mean_score": {k: _r(v, 4) for k, v in means.items()}, "mean_score_gap": _r(gap, 4),
                     "high_band_share": {k: _r(v, 3) for k, v in high.items()}, "high_band_share_gap": _r(high.max() - high.min(), 3), "n": {k: int(v) for k, v in n.items()}}
    # what the people actually did in the training data, by the same groups (a score gap is expected to follow a real difference in the data, not to prove bias)
    tr = pd.DataFrame({"person_ref": X["employee_id"].to_numpy(), "left": y.to_numpy()}).merge(
        pd.read_csv(VAULT / "protected_attributes.csv").query("record_type == 'attrition_snapshot'").drop_duplicates("person_ref"), on="person_ref", how="left")
    fair["observed_leave_rate_in_training"] = {col: {k: _r(v, 3) for k, v in tr.groupby(col)["left"].mean().items()} for col in ("gender", "age_band")}
    fair["observed_group_sizes_in_training"] = {col: {k: int(v) for k, v in tr.groupby(col).size().items()} for col in ("gender", "age_band")}
    out["fairness_of_scores"] = fair
    return out


REPORT_PATH = ROOT / "reports" / "task14_attrition_risk.csv"
REPORT_COLUMNS = ("employee_id", "risk_score_12m", "risk_band")
SCORE_TOLERANCE = 0.0005 + 1e-9        # the saved report rounds the score to 3 decimals


def compare_to_saved_report(saved: pd.DataFrame, risk: pd.DataFrame, bands: pd.Series) -> dict:
    """Compare the saved Task 14 report with a fresh scoring, field by field: employee ids, row count, scores (to the report's 3 decimals) and bands.

    `checked` is True only when this comparison really ran on all three fields. A file that merely exists, or has the right number of rows, never gives True.
    `all_match` is True only when ids, row count, scores and bands all agree."""
    missing_cols = [c for c in REPORT_COLUMNS if c not in saved.columns]
    if missing_cols:
        return {"checked": False, "reason": f"saved report lacks the columns {missing_cols}; nothing was compared"}
    fresh = pd.DataFrame({"employee_id": risk["employee_id"].to_numpy(), "score": risk["probability"].to_numpy(), "band": np.asarray(bands)})
    dup_saved, dup_fresh = int(saved["employee_id"].duplicated().sum()), int(fresh["employee_id"].duplicated().sum())
    ids_saved, ids_fresh = set(saved["employee_id"]), set(fresh["employee_id"])
    both = saved.merge(fresh, on="employee_id", how="inner")
    diff = (both["risk_score_12m"] - both["score"]).abs()
    out = {"checked": True, "rows_saved": int(len(saved)), "rows_fresh": int(len(fresh)), "row_count_matches": len(saved) == len(fresh),
           "duplicate_ids_saved": dup_saved, "duplicate_ids_fresh": dup_fresh,
           "ids_only_in_saved": len(ids_saved - ids_fresh), "ids_only_in_fresh": len(ids_fresh - ids_saved), "ids_compared": int(len(both)),
           "max_abs_score_difference": None if both.empty else _r(diff.max(), 6), "scores_outside_tolerance": int((diff > SCORE_TOLERANCE).sum()),
           "band_mismatches": int((both["risk_band"] != both["band"]).sum())}
    out["all_match"] = bool(out["row_count_matches"] and dup_saved == 0 and dup_fresh == 0 and out["ids_only_in_saved"] == 0 and out["ids_only_in_fresh"] == 0
                            and out["ids_compared"] > 0 and out["scores_outside_tolerance"] == 0 and out["band_mismatches"] == 0)
    return out


def _same_as_report(risk: pd.DataFrame, bands: pd.Series, path: Path | None = None) -> dict:
    """The saved 430-row risk report of Task 14 against a fresh scoring (ids, row count, scores, bands). `checked: false` when the report is not here."""
    path = REPORT_PATH if path is None else Path(path)
    if not path.exists():
        return {"checked": False, "reason": "reports/task14_attrition_risk.csv was archived with the Phase 3 evidence"}
    return compare_to_saved_report(pd.read_csv(path), risk, bands)


# ------------------------------------------------------------------------------------------------ pay bands (Task 15)
def pay() -> dict:
    meta = json.loads((MODELS / "payband-v1" / "metadata.json").read_text(encoding="utf-8"))
    cv = meta["cv"]
    mon = MON.build_report()["fairness"]["pay"]
    return {"cv_mae_inr": _r(cv["MAE_inr"], 0), "cv_r2": _r(cv["R2"], 4), "band_log_offsets": {k: _r(v, 4) for k, v in meta["band_log_offsets"].items()},
            "gender": {"gap": mon["gender"]["recommended_gap"], "status": mon["gender"]["status"], "groups": mon["gender"]["groups"]},
            "career_break": {"gap": mon["career_break"]["recommended_gap"], "status": mon["career_break"]["status"], "groups": mon["career_break"]["groups"]}}


# ------------------------------------------------------------------------------------------------ forecast (Task 16)
def forecast() -> dict:
    hist, events = FC.load_history(), FC.load_events()
    as_of = pd.Timestamp(hist["month"].max())
    errs = FC.rolling_errors(hist, events, FC.origins_between(FC.FIRST_ORIGIN, as_of - pd.offsets.MonthBegin(1)))
    hc = errs[(errs.metric == "headcount_end") & (errs.origin <= FC.SELECTION_LAST_ORIGIN)]
    comp = FC.accuracy(hc[hc.series == "ALL"], ("model",))["MAE"].round(2).to_dict()
    ho = FC.holdout(hist, events, errs[errs.target <= pd.Timestamp(FC.HOLDOUT_ORIGIN)])
    ho["error"] = ho.actual - ho.forecast
    hoc = FC.accuracy(ho[ho.series == "ALL"], ("model",))["MAE"].round(2).to_dict()
    m = ho[ho.model == "flow-v1"].assign(hit=lambda d: ((d.actual >= d.lower_80) & (d.actual <= d.upper_80)).astype(float))
    cov = {"company": _r(m[m.series == "ALL"].hit.mean()), "departments": _r(m[m.series != "ALL"].hit.mean())}
    art = FC.load_artifact(MODELS / "headcount-flow-v1" / "model.json")
    fc = FC.forecast_from_artifact(art)
    return {"rolling_company_mae": comp, "holdout_company_mae": hoc, "holdout_coverage_80": cov, "forecast_rows": int(len(fc)), "forecast_columns": list(fc.columns),
            "as_of": str(as_of.date()), "model_version": art.get("model_version")}


def flatten(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flatten(v, key + ".")
        else:
            yield key, v


def main() -> int:
    result = {"anomaly": anomaly(), "chatbot": chatbot(), "resume_ranker": resumes(), "attrition": attrition(), "pay_band": pay(), "forecast": forecast(),
              "monitor": {k: MON.build_report()[k] for k in ("status", "status_reasons")}}
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    pd.DataFrame([{"metric": k, "value": json.dumps(v) if isinstance(v, (list, dict)) else v} for k, v in flatten(result)]).to_csv(OUT_CSV, index=False)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
