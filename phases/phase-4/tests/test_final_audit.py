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
