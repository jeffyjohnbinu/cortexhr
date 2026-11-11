"""Task 5 checks. Run:  pytest -v tests/"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anomaly as A  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "03_Data" / "csv"


@pytest.fixture(scope="module")
def att():
    return pd.read_csv(DATA / "attendance_monthly_features.csv", parse_dates=["month"])


def row(**kw):
    base = dict(attendance_feature_id="X1", employee_id="E1", month=pd.Timestamp("2026-01-01"), scheduled_days=21,
                present_days=20, wfh_days=5, half_days_unpaid=0, paid_leave_days=1, unpaid_absence_days=0,
                longest_unpaid_streak_days=0, late_arrivals=1, avg_hours_worked=8.5, overtime_hours=0,
                attendance_rate=0.95)
    base.update(kw)
    return pd.DataFrame([base])


def test_fit_has_no_label_argument():
    assert list(inspect.signature(A.AttendanceDetector.fit).parameters) == ["self", "df"]


def test_label_columns_are_refused(att):
    with pytest.raises(ValueError):
        A.build_features(att.head(5).assign(anomaly_type="X"))
    with pytest.raises(ValueError):
        A.AttendanceDetector().fit(att.head(50).assign(is_anomaly=1))


def test_zero_attendance_month_fires_rule_one():
    r = A.apply_rules(row(present_days=0, wfh_days=0, paid_leave_days=0, unpaid_absence_days=21, attendance_rate=0.0))
    assert bool(r.R1_zero_attendance_month.iloc[0])


def test_paid_leave_month_does_not_fire_rule_one():
    r = A.apply_rules(row(present_days=0, wfh_days=0, paid_leave_days=21, attendance_rate=0.0))
    assert not bool(r.R1_zero_attendance_month.iloc[0])


def test_wfh_above_present_fires_rule_two():
    r = A.apply_rules(row(present_days=10, wfh_days=14, paid_leave_days=11))
    assert bool(r.R2_impossible_record.iloc[0])


def test_normal_row_fires_no_rule():
    assert not A.apply_rules(row()).any(axis=None)


def test_flags_are_ranked_and_deterministic(att):
    f1 = A.AttendanceDetector().fit(att).flag(att)
    f2 = A.AttendanceDetector().fit(att).flag(att)
    assert f1[A.KEY].tolist() == f2[A.KEY].tolist()
    assert f1["priority"].tolist() == list(range(1, len(f1) + 1))
    assert f1["rule_flag"].iloc[:5].all()                      # rule hits come first
    assert abs(f1["model_flag"].sum() - 0.03 * len(att)) < 5   # contamination 3%


def test_catch_rate_arithmetic():
    labels = pd.DataFrame({A.KEY: ["a", "b", "c", "d"], "anomaly_type": ["T"] * 4})
    r = A.catch_rate(["a", "b", "z"], labels)
    assert r == {"flagged": 3, "injected": 4, "caught": 2, "precision": 0.667, "recall": 0.5}
