"""Task 20: the model cards and the release notes must say what the final evaluation file says, and every model needs a card."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "model_cards"
EVAL = json.loads((ROOT / "reports" / "task20_final_evaluation.json").read_text(encoding="utf-8"))
SECTIONS = ["Purpose", "Not for", "Data", "Method", "Metrics", "Explanations", "Fairness", "Limits", "Version & owner"]
MODELS = {"attendance-anomaly.md": "iforest-rules-attendance-1.0", "payroll-anomaly.md": "iforest-rules-payroll-1.0", "chatbot-intent.md": "tfidf-lr-intent-1.0",
          "resume-rank-v1.md": "resume-rank-v1", "attrition-v2.md": "attrition-v2", "payband-v1.md": "payband-v1", "headcount-flow-v1.md": "headcount-flow-v1"}


def card(name):
    return (CARDS / name).read_text(encoding="utf-8")


def test_every_released_model_has_a_card_with_every_template_section():
    released = json.loads((ROOT / "models" / "release_manifest.json").read_text(encoding="utf-8"))["model_versions"].values()
    phase2 = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))["model_versions"].values()
    assert set(MODELS.values()) == set(released) | set(phase2)
    for name, version in MODELS.items():
        text = card(name)
        assert f"`{version}`" in text or version in text.splitlines()[0]
        for s in SECTIONS:
            assert f"**{s}" in text, f"{name} lacks {s}"


def test_card_numbers_equal_the_final_evaluation():
    a, c, r, t = EVAL["anomaly"], EVAL["chatbot"], EVAL["resume_ranker"], EVAL["attrition"]
    for key, name in (("attendance_model_or_rules", "attendance-anomaly.md"), ("payroll_model_or_rules", "payroll-anomaly.md")):
        text = card(name)
        for v in (a[key]["precision"], a[key]["recall"]):
            assert f"{v:.3f}" in text
        assert f"{a[key]['caught']} of {a[key]['injected']}" in text
    p = a["payroll_rules_only"]
    assert f"{p['flagged']} | {p['caught']} of {p['injected']} | {p['precision']:.3f} | {p['recall']:.3f}" in card("payroll-anomaly.md")
    text = card("chatbot-intent.md")
    assert f"{c['accuracy_best_guess'] * 100:.1f}%" in text and f"{c['precision_of_answered'] * 100:.1f}%" in text
    assert f"| {c['answered']} (" in text and f"| {c['confident_wrong']} | {c['right_but_declined']} |" in text
    text = card("resume-rank-v1.md")
    q = r["quality"]
    assert f"| {q['precision_at_5']:.2f} |" in text and f"{q['ndcg_at_5']:.3f}" in text and r["twin"]["comparisons"] == 250 and r["twin"]["max_abs_gap"] == 0
    text = card("attrition-v2.md")
    assert f"{t['stored_nested_cv']['roc_auc']:.3f}" in text and f"{t['cv_logistic_regression']['roc_auc']:.3f}" in text
    assert f"{t['bands']['High']} High, {t['bands']['Medium']} Medium, {t['bands']['Low']} Low" in text
    g = t["fairness_of_scores"]["gender"]["mean_score"]
    for k in ("Female", "Male"):
        assert f"{k} {g[k]:.3f}" in text


def test_forecast_and_pay_cards_match():
    f, p = EVAL["forecast"], EVAL["pay_band"]
    text = card("headcount-flow-v1.md")
    for model in ("flow-v1", "ets_damped", "drift12", "seasonal_naive_drift", "sample_baseline"):
        assert f"{f['rolling_company_mae'][model]:.2f}" in text and f"{f['holdout_company_mae'][model]:.2f}" in text
    assert f["forecast_rows"] == 72
    text = card("payband-v1.md")
    assert f"{p['cv_mae_inr']:,.0f}" in text and f"{p['cv_r2']:.4f}" in text
    assert p["gender"]["gap"] < 0.005 and p["career_break"]["gap"] < 0.005 and "0.0002" in text and "0.0004" in text
    assert p["gender"]["status"] == "OK" and p["career_break"]["status"] == "OK"


def test_cards_do_not_overclaim():
    text = card("attrition-v2.md")
    assert "not demonstrated" in text and "Remaining" in text and "ALERT" in text
    for name in MODELS:
        t = card(name)
        assert "Not for" in t and "Owner:" in t
        assert not re.search(r"\b(fair|unbiased|bias[- ]free)\b[^.]*\bguarantee", t, re.I)


def test_release_notes_and_architecture_exist_and_name_the_limits():
    notes = (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    for needle in ("v1.0.0", "Included", "Not included", "Known limits", "ALERT", "not shown to beat", "Gender score gap"):
        assert needle in notes
    assert (ROOT / "docs" / "architecture.png").stat().st_size > 20_000
    assert "flowchart" in (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")


def test_monitor_status_in_evaluation_matches_the_stored_report():
    stored = json.loads((ROOT / "models" / "monitoring" / "latest_status.json").read_text(encoding="utf-8"))
    assert EVAL["monitor"]["status"] == stored["status"]


# ---------------------------------------------------------------------------------------------- Task 20 final corrections
def test_no_owner_placeholder_in_any_of_the_seven_cards():
    for name in MODELS:
        t = card(name)
        assert "<your name>" not in t, f"{name} still has the owner placeholder"
        assert "Owner: Jeffy John Binu" in t, f"{name} lacks the owner"


def test_no_corrupted_characters_in_release_documents():
    broken = ("┬", "▒", "Â±", "Ã", "\ufffd")
    paths = [ROOT / "RELEASE_NOTES.md", ROOT / "docs" / "task20_handover.md", ROOT / "docs" / "ARCHITECTURE.md"] + [CARDS / n for n in MODELS]
    for p in paths:
        t = p.read_text(encoding="utf-8")
        assert not any(b in t for b in broken), f"corrupted characters in {p.name}"
    assert "±" in card("attrition-v2.md") and "±" in (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")


def test_attrition_gender_gap_is_labelled_correctly():
    g = EVAL["attrition"]["fairness_of_scores"]["gender"]["mean_score"]
    fm, mx = (g["Male"] - g["Female"]) * 100, (max(g.values()) - min(g.values())) * 100
    assert abs(fm - 1.31) < 0.01 and abs(mx - 2.25) < 0.01
    assert max(g, key=g.get) == "Male" and min(g, key=g.get) == "Other"
    text = card("attrition-v2.md")
    for needle in ("Female 0.0991", "Male 0.1122", "Other 0.0897", "1.31 percentage points", "2.25 percentage points", "Male–Other", "unexplained and unresolved",
                   "must not use the score to treat groups differently", "Fairness has not been achieved"):
        assert needle in text, needle
    assert "gap 2.3 points" not in text
    notes = (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert "1.31 percentage points" in notes and "2.25 percentage points" in notes and "added in Task 20" in notes


def test_payband_gap_units_are_stated():
    p = EVAL["pay_band"]
    assert abs(p["gender"]["gap"] * 100 - 0.024) < 0.001 and abs(p["career_break"]["gap"] * 100 - 0.044) < 0.001
    text = card("payband-v1.md")
    for needle in ("0.000242", "0.024 percentage points", "0.000441", "0.044 percentage points", "History is not repaired", "Age band gap"):
        assert needle in text, needle
    assert "does not fix it either" in text
    notes = (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert "0.000242" in notes and "0.000441" in notes


def test_forecast_limit_is_stated_in_the_release_notes():
    notes = (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert f"{EVAL['forecast']['holdout_company_mae']['flow-v1']:.2f}" in notes and f"{EVAL['forecast']['holdout_company_mae']['seasonal_naive_drift']:.2f}" in notes
    assert "does **not** beat" in notes and "ALERT" in notes


def test_live_links_are_in_the_three_documents_and_no_secret_is_added():
    links = ("https://github.com/jeffyjohnbinu/cortexhr", "https://cortexhr.onrender.com", "https://cortexhr-console-u3i7.onrender.com")
    for p in (ROOT / "README.md", ROOT / "RELEASE_NOTES.md", ROOT / "docs" / "task20_handover.md"):
        t = p.read_text(encoding="utf-8")
        for link in links:
            assert link in t, f"{link} missing in {p.name}"
    for p in (ROOT / "RELEASE_NOTES.md", ROOT / "docs" / "task20_handover.md"):
        t = p.read_text(encoding="utf-8").lower()
        assert "api_key=" not in t and "password:" not in t and "access code:" not in t


def test_architecture_says_six_categories_seven_versions():
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "6 model categories" in text and "seven released model versions" in text
    assert len(MODELS) == 7 and "6 model families" not in text
    assert "6 MODEL CATEGORIES, 7 VERSIONS" in (ROOT / "tools" / "make_architecture.py").read_text(encoding="utf-8")


# historical report comparison: success may only be claimed after ids, rows, scores and bands were really compared
def _fresh():
    import numpy as np
    import pandas as pd
    risk = pd.DataFrame({"employee_id": ["E1", "E2", "E3"], "probability": [0.1204, 0.2500, 0.0501]})
    return risk, pd.Series(["Medium", "High", "Low"])


def _saved(risk, bands):
    import pandas as pd
    return pd.DataFrame({"employee_id": risk.employee_id, "risk_score_12m": risk.probability.round(3), "risk_band": list(bands)})


def test_report_comparison_true_only_when_everything_matches():
    import final_audit as FA
    risk, bands = _fresh()
    out = FA.compare_to_saved_report(_saved(risk, bands), risk, bands)
    assert out["checked"] is True and out["all_match"] is True and out["ids_compared"] == 3 and out["band_mismatches"] == 0 and out["scores_outside_tolerance"] == 0


def test_report_comparison_catches_a_same_size_report_with_other_data():
    import final_audit as FA
    risk, bands = _fresh()
    other_ids = _saved(risk, bands).assign(employee_id=["E1", "E2", "E9"])
    changed_score = _saved(risk, bands).assign(risk_score_12m=[0.120, 0.300, 0.050])
    changed_band = _saved(risk, bands).assign(risk_band=["Low", "High", "Low"])
    for bad in (other_ids, changed_score, changed_band):
        assert len(bad) == len(risk)                       # same row count: must still not pass
        out = FA.compare_to_saved_report(bad, risk, bands)
        assert out["all_match"] is False
    assert FA.compare_to_saved_report(other_ids, risk, bands)["ids_only_in_saved"] == 1
    assert FA.compare_to_saved_report(changed_score, risk, bands)["scores_outside_tolerance"] == 1
    assert FA.compare_to_saved_report(changed_band, risk, bands)["band_mismatches"] == 1
    assert FA.compare_to_saved_report(_saved(risk, bands).iloc[:2], risk, bands)["all_match"] is False


def test_report_comparison_is_not_checked_without_the_needed_columns_or_file(tmp_path):
    import final_audit as FA
    import pandas as pd
    risk, bands = _fresh()
    out = FA.compare_to_saved_report(pd.DataFrame({"employee_id": risk.employee_id}), risk, bands)
    assert out["checked"] is False and "all_match" not in out
    path = tmp_path / "missing.csv"
    out = FA._same_as_report(risk, bands, path)
    assert out["checked"] is False and "reason" in out
    only_exists = tmp_path / "exists.csv"
    pd.DataFrame({"employee_id": ["E1", "E2", "E3"], "x": [1, 2, 3]}).to_csv(only_exists, index=False)      # exists and has 3 rows, nothing comparable
    assert FA._same_as_report(risk, bands, only_exists)["checked"] is False
    good = tmp_path / "good.csv"
    _saved(risk, bands).to_csv(good, index=False)
    assert FA._same_as_report(risk, bands, good)["all_match"] is True


def test_stored_evaluation_never_claims_a_check_that_did_not_happen():
    s = EVAL["attrition"]["same_as_saved_report"]
    if s["checked"]:
        assert s["all_match"] is True or s["all_match"] is False
        for k in ("ids_compared", "band_mismatches", "scores_outside_tolerance", "max_abs_score_difference"):
            assert k in s
    else:
        assert "reason" in s and "rows" not in s
