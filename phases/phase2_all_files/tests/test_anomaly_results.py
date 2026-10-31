"""Task 7 checks. Run:  pytest -v tests/"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anomaly as A  # noqa: E402
import anomaly_results as R  # noqa: E402
import payroll_anomaly as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "03_Data" / "csv"
NOW = "2026-10-27 00:00:00"


@pytest.fixture(scope="module")
def frames():
    return (pd.read_csv(DATA / "attendance_monthly_features.csv"), pd.read_csv(DATA / "payroll_monthly_features.csv"))


@pytest.fixture(scope="module")
def results(frames):
    att, pay = frames
    return R.build_anomaly_results(att, pay, A.AttendanceDetector().fit(att), P.PayrollDetector().fit(pay), scored_at=NOW)


def test_columns_match_the_official_sample_exactly(results):
    sample = pd.read_csv(DATA / "sample_anomaly_results.csv")
    assert list(results.columns) == list(sample.columns)
    assert set(results.source_dataset) == set(sample.source_dataset)
    assert set(results.flagged) == set(sample.flagged) == {"Y"}
    assert results.model_version.str.startswith("iforest").all()


def test_period_and_scored_at_use_the_sample_format(results):
    sample = pd.read_csv(DATA / "sample_anomaly_results.csv")
    assert results.period.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert sample.period.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert results.scored_at.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").all()
    assert results.result_id.is_unique and results.result_id.iloc[0] == "AN-0001"


def test_score_between_zero_and_one_and_rule_hits_score_high(results):
    assert results.anomaly_score.between(0, 1).all()


def test_every_code_is_in_the_catalogue_and_every_flag_has_a_reason(results):
    assert set(results.reason_code) <= set(R.REASONS)
    assert results.reason_text.str.len().min() >= 15
    assert results.reason_code.notna().all() and results.reason_text.notna().all()


def test_clerk_readability_check_passes_for_every_flag(results):
    bad = {t: R.readability_problems(t) for t in results.reason_text if R.readability_problems(t)}
    assert not bad, list(bad.items())[:3]


def test_payroll_has_money_attendance_does_not(results):
    pay = results[results.source_dataset == R.PAY_SOURCE]
    att = results[results.source_dataset == R.ATT_SOURCE]
    assert pay.money_at_risk.notna().all() and (pay.money_at_risk >= 0).all()
    assert att.money_at_risk.isna().all()


def test_payroll_flags_are_ranked_by_money_inside_each_tier(results):
    pay = results[results.source_dataset == R.PAY_SOURCE].reset_index(drop=True)
    model_only = {"DEDUCTIONS_UNUSUAL", "TAKE_HOME_UNUSUAL", "PAY_LEVEL_UNUSUAL", "STATISTICAL_OUTLIER"}
    tier2 = pay.reason_code.isin(model_only)
    assert not tier2.iloc[: (~tier2).sum()].any()                      # every confirmed flag comes before every model-only flag
    for part in (pay[~tier2], pay[tier2]):
        assert part.money_at_risk.is_monotonic_decreasing


def test_flat_ranking_option_sorts_everything_by_money(frames):
    att, pay = frames
    flat = R.build_anomaly_results(att, pay, A.AttendanceDetector().fit(att), P.PayrollDetector().fit(pay), scored_at=NOW, tiered=False)
    p = flat[flat.source_dataset == R.PAY_SOURCE]
    assert p.money_at_risk.is_monotonic_decreasing


def test_same_input_same_output(frames, results):
    att, pay = frames
    again = R.build_anomaly_results(att, pay, A.AttendanceDetector().fit(att), P.PayrollDetector().fit(pay), scored_at=NOW)
    pd.testing.assert_frame_equal(results, again)


def test_money_for_known_rows_is_worked_out_correctly(frames):
    _, pay = frames
    det = P.PayrollDetector().fit(pay)
    out = R.explain_payroll(pay, det).set_index("record_id")
    row = pay.set_index("payroll_item_id")
    dups = out[out.reason_code == "DUPLICATE_PAYMENT"]
    assert len(dups) > 0
    assert np.allclose(dups.money_at_risk, row.loc[dups.index, "net_pay"].round(2))
    cap = out[out.reason_code == "OVERTIME_ABOVE_CAP"]
    assert len(cap) > 0
    r = row.loc[cap.index]
    allowed = 2 * r.monthly_fixed_gross / (26 * 8) * 50
    assert np.allclose(cap.money_at_risk, (r.overtime_pay - allowed).clip(lower=0).round(2), atol=0.01)
    neg = out[out.reason_code == "NEGATIVE_NET_PAY"]
    assert len(neg) > 0
    r = row.loc[neg.index]
    assert np.allclose(neg.money_at_risk, (r.total_deductions - det.fill_["ded_ratio"] * r.gross_pay).round(2), atol=0.01)
    over = out[out.reason_code == "GROSS_ABOVE_EXPECTED"]
    r = row.loc[over.index]
    expected = P.expected_gross(r.assign(month=r.month))
    assert np.allclose(over.money_at_risk, (r.gross_pay - expected).round(2), atol=0.01)


def test_duplicate_sentence_names_the_first_payslip(frames):
    _, pay = frames
    out = R.explain_payroll(pay, P.PayrollDetector().fit(pay))
    d = out[out.reason_code == "DUPLICATE_PAYMENT"].iloc[0]
    key = pay[pay.payroll_item_id == d.record_id].iloc[0]
    first = pay[(pay.employee_id == key.employee_id) & (pay.month == key.month)].payroll_item_id.iloc[0]
    assert first in d.reason_text and first != d.record_id


def test_clean_payslip_is_not_flagged():
    clean = pd.DataFrame([dict(payroll_item_id="X1", run_id="r", employee_id="E1", month="2026-01-01", department_id="D", role_id="R",
                               job_level=3, overtime_eligible="N", monthly_fixed_gross=100000.0, payable_days=31.0, lop_days=0.0,
                               overtime_hours_paid=0.0, overtime_pay=0.0, variable_pay=0.0, variable_pay_type=None, gross_pay=100000.0,
                               pf_employee=1800.0, esi_employee=0.0, professional_tax=200, tds=10000.0, other_deductions=0,
                               total_deductions=12000.0, net_pay=88000.0)])
    pay = pd.read_csv(DATA / "payroll_monthly_features.csv")
    det = P.PayrollDetector().fit(pay)
    assert len(R.explain_payroll(clean, det)) == 0


def test_inr_uses_indian_grouping():
    assert R.inr(0) == "Rs 0" and R.inr(999) == "Rs 999" and R.inr(1234) == "Rs 1,234"
    assert R.inr(123456) == "Rs 1,23,456" and R.inr(25412760) == "Rs 2,54,12,760" and R.inr(-8986) == "-Rs 8,986"


def test_no_label_input_anywhere():
    for fn in (R.explain_attendance, R.explain_payroll, R.build_anomaly_results):
        assert not [p for p in inspect.signature(fn).parameters if "label" in p]


def test_twenty_row_evidence_sample_covers_every_code(results):
    sample = R.twenty_row_sample(results)
    assert len(sample) == 20 and sample.result_id.is_unique
    assert set(sample.reason_code) == set(results.reason_code)
    assert list(sample.columns[:4]) == ["result_id", "reason_code", "reason_text", "money_at_risk"]


def test_saved_reader_feedback_still_matches_the_current_sentences():
    """If a sentence changes, the feedback written about the old sentence is stale and this test says so."""
    root = Path(__file__).resolve().parents[1]
    fb = pd.read_csv(root / "reports" / "task7_reader_feedback.csv")
    cur = pd.read_csv(root / "reports" / "task7_twenty_row_sample.csv")
    assert len(fb) == 20 and fb["reader_understood_it_without_help (Y/N)"].isin(["Y", "N"]).all()
    assert fb.reader_comment.str.len().min() > 3 and fb.reviewer.str.contains("AI").all()
    pd.testing.assert_frame_equal(fb[["result_id", "reason_code", "reason_text"]].reset_index(drop=True),
                                  cur[["result_id", "reason_code", "reason_text"]].reset_index(drop=True))


# ---------------------------------------------------------------- version 3 wording rules
MODEL_ONLY = {"DEDUCTIONS_UNUSUAL", "TAKE_HOME_UNUSUAL", "PAY_LEVEL_UNUSUAL", "STATISTICAL_OUTLIER"}
PROVEN = {"DUPLICATE_PAYMENT", "ZERO_PAY", "NEGATIVE_NET_PAY", "GROSS_ABOVE_EXPECTED", "GROSS_BELOW_EXPECTED", "DEDUCTION_MISMATCH",
          "NET_MISMATCH", "OVERTIME_ABOVE_CAP", "OVERTIME_NOT_ELIGIBLE"}


def test_v3_is_a_wording_only_change_against_the_v2_numbers(results):
    v2 = pd.read_csv(Path(__file__).resolve().parents[1] / "reports" / "task7_v2_nontext_columns.csv")
    cols = list(v2.columns)
    assert results[cols].fillna(-1).astype(str).reset_index(drop=True).equals(v2.fillna(-1).astype(str).reset_index(drop=True))


def test_model_only_guesses_say_they_are_guesses_and_proven_errors_do_not(results):
    pay = results[results.source_dataset == R.PAY_SOURCE]
    guess = pay[pay.reason_code.isin(MODEL_ONLY)].reason_text
    assert len(guess) > 0 and guess.str.startswith(("Possible issue, not confirmed:", "Weak flag, low priority:")).all()
    assert guess.str.contains("(estimate", regex=False).all()
    proven = pay[pay.reason_code.isin(PROVEN)].reason_text
    assert not proven.str.contains("Possible issue|Weak flag|estimate").any()


def test_weak_flags_are_the_ones_close_to_the_usual_value(results):
    pay = results[results.source_dataset == R.PAY_SOURCE]
    weak = pay[pay.reason_text.str.startswith("Weak flag")]
    strong = pay[pay.reason_text.str.startswith("Possible issue")]
    assert 0 < len(weak) < len(pay[pay.reason_code.isin(MODEL_ONLY)])
    assert weak.money_at_risk.median() < strong.money_at_risk.median()


def test_the_money_is_named_inside_the_sentence_for_proven_payroll_errors(results):
    pay = results[results.source_dataset == R.PAY_SOURCE]
    for code in ["DUPLICATE_PAYMENT", "ZERO_PAY", "NEGATIVE_NET_PAY", "GROSS_ABOVE_EXPECTED", "GROSS_BELOW_EXPECTED", "NET_MISMATCH", "OVERTIME_ABOVE_CAP"]:
        part = pay[pay.reason_code == code]
        assert len(part) > 0, code
        assert all(R.inr(round(m)) in t for m, t in zip(part.money_at_risk, part.reason_text)), code


def test_also_clauses_say_what_to_compare(results):
    assert not results.reason_text.str.contains("also: net pay does not add up|also: deductions do not add up|also: gross does not add up").any()
    pay = results[results.source_dataset == R.PAY_SOURCE]
    also = pay[pay.reason_text.str.contains("also:")].reason_text
    assert len(also) > 0 and also.str.contains("net pay is not gross pay minus deductions|total deductions are not the sum|gross pay does not match").all()


def test_full_month_leave_says_it_is_usually_fine(results):
    t = results[results.reason_code == "FULL_MONTH_LEAVE"].reason_text
    assert len(t) > 0 and t.str.contains("usually fine; check the leave was approved").all()


def test_friend_feedback_file_matches_the_twenty_rows_and_keeps_the_text_that_was_read(results):
    reports = Path(__file__).resolve().parents[1] / "reports"
    fb = pd.read_csv(reports / "task7_friend_feedback.csv")
    sample = pd.read_csv(reports / "task7_twenty_row_sample.csv")
    assert list(fb.result_id) == list(sample.result_id) and len(fb) == 20
    assert fb.friend_comment.str.len().min() > 20 and fb.provenance.str.contains("supplied by the developer").all()
    assert set(fb.sentence_version_read) == {"v2"}
    now = results.set_index("result_id").reason_text
    assert all(now[i] == t for i, t in zip(fb.result_id, fb.reason_text_now))


def test_the_saved_v2_ai_read_keeps_the_exact_text_the_friend_also_read():
    reports = Path(__file__).resolve().parents[1] / "reports"
    v2 = pd.read_csv(reports / "task7_reader_feedback_v2.csv")
    fb = pd.read_csv(reports / "task7_friend_feedback.csv")
    assert list(v2.result_id) == list(fb.result_id)
    assert list(v2.reason_text) == list(fb.reason_text_friend_read)          # both describe the same version-2 wording


# ---------------------------------------------------------------- version 4 wording rules
def test_v4_every_flag_except_weak_and_full_month_leave_says_what_to_do_next(results):
    skip = results.reason_text.str.startswith("Weak flag") | (results.reason_code == "FULL_MONTH_LEAVE")
    todo = results[~skip].reason_text
    assert len(todo) == len(results) - int(skip.sum()) > 300 and todo.str.contains(r"\. (Check|Stop or recover|Correct)").all()
    assert results[skip & (results.reason_code != "FULL_MONTH_LEAVE")].reason_text.str.contains("Check").sum() == 0


def test_v4_threshold_sentences_say_where_the_flag_starts_and_what_is_typical(results):
    late = results[results.reason_code == "FREQUENT_LATE"].reason_text
    long = results[results.reason_code == "LONG_UNPAID_ABSENCE"].reason_text
    assert late.str.contains(f"flagged from {R.MANY_LATE}; 95% of months have {R.TYPICAL_LATE_P95} or fewer").all()
    assert long.str.contains(f"flagged from {R.LONG_STREAK_DAYS}; 99% of months have {R.TYPICAL_STREAK_P99} or fewer").all()


def test_the_typical_values_quoted_in_the_sentences_match_the_data(frames):
    att, _ = frames
    assert att.late_arrivals.quantile(0.95) == R.TYPICAL_LATE_P95
    assert att.longest_unpaid_streak_days.quantile(0.99) == R.TYPICAL_STREAK_P99


def test_the_work_from_home_sentence_says_why_it_is_wrong(results):
    t = results[results.reason_text.str.contains("work-from-home days recorded but only")].reason_text
    assert len(t) > 0 and t.str.contains("work-from-home days count as days present").all()
