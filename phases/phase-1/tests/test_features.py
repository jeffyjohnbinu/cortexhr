"""Task 2 checks. Run:  pytest -v tests/"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features as F  # noqa: E402


@pytest.fixture(scope="module")
def data():
    X, y, groups = F.load_attrition()
    att, pay = F.load_monthly()
    return X, y, groups, att, pay


def three_rows(X):
    """A real never-promoted employee, a real promoted employee, one historical row without monthly data."""
    real = X[X["employee_id"].str.startswith("EMP")]
    a = real[real["promotions_received"] == 0].iloc[[0]]
    b = real[real["promotions_received"] > 0].iloc[[0]]
    c = X[X["employee_id"].str.startswith("HIST")].iloc[[0]]
    return pd.concat([a, b, c])


def test_three_raw_rows_become_model_ready_numbers(data):
    X, y, groups, att, pay = data
    pipe = F.build_pipeline(att, pay).fit(X)
    raw = three_rows(X)
    Z = pipe.transform(raw)
    assert Z.shape == (3, len(F.feature_names(pipe)))
    assert np.isfinite(Z).all(), "NaN or inf reached the model"


def test_target_is_never_an_input_or_an_output(data):
    X, y, groups, att, pay = data
    assert F.TARGET not in X.columns
    pipe = F.build_pipeline(att, pay).fit(X)
    names = F.feature_names(pipe)
    assert not any(F.TARGET in n for n in names)
    # handing the target in by mistake must change nothing
    raw = three_rows(X)
    with_target = raw.assign(**{F.TARGET: 1})
    assert np.allclose(pipe.transform(raw), pipe.transform(with_target))


def test_no_leakage_column_reaches_the_model(data):
    X, y, groups, att, pay = data
    pipe = F.build_pipeline(att, pay).fit(X)
    names = F.feature_names(pipe)
    for leak in F.LEAKAGE_COLUMNS:
        assert not any(n.startswith(leak) for n in names), leak
    # and the raw table really did contain them, so the drop is doing real work
    assert all(c in X.columns for c in F.LEAKAGE_COLUMNS)
    # leak columns changed -> output unchanged
    raw = three_rows(X)
    scrambled = raw.copy()
    scrambled["exit_reason"] = "Better Opportunity"
    scrambled["fnf_settlement_amount"] = 123456.0
    scrambled["voluntary_left_within_12m"] = 1
    assert np.allclose(pipe.transform(raw), pipe.transform(scrambled))


def test_monthly_window_never_reads_the_future(data):
    X, y, groups, att, pay = data
    raw = three_rows(X).iloc[[0]]                      # observation 2025-09-30
    pipe = F.build_pipeline(att, pay).fit(X)
    base = pipe.transform(raw)
    # destroy every month AFTER the observation month: output must not move
    att2, pay2 = att.copy(), pay.copy()
    late_a, late_p = att2["month"] > "2025-09-30", pay2["month"] > "2025-09-30"
    att2.loc[late_a, ["attendance_rate", "late_arrivals", "unpaid_absence_days"]] = [0.0, 99, 99]
    pay2.loc[late_p, ["gross_pay", "net_pay", "variable_pay", "lop_days"]] = 1.0
    pipe2 = F.build_pipeline(att2, pay2)
    pipe2.named_steps["features"].fit(X)
    fb, fb2 = pipe.named_steps["features"], pipe2.named_steps["features"]
    cols = F.MONTHLY_COLUMNS
    assert np.allclose(fb.transform(raw)[cols].astype(float), fb2.transform(raw)[cols].astype(float), equal_nan=True)
    # the window really is Jul, Aug, Sep 2025: compare with a hand computation
    emp = raw["employee_id"].iloc[0]
    hand = att[(att.employee_id == emp) & (att.month.between("2025-07-01", "2025-09-01"))]["attendance_rate"].clip(0, 1).mean()
    assert fb.transform(raw)["m_attendance_rate_mean"].iloc[0] == pytest.approx(hand)


def test_fit_on_training_rows_only(data):
    X, y, groups, att, pay = data
    train, test = X.iloc[:1500], X.iloc[1500:]
    pipe = F.build_pipeline(att, pay).fit(train)
    scaler = pipe.named_steps["encode"].named_transformers_["num"].named_steps["scale"]
    feats_train = pipe.named_steps["features"].transform(train)[F.NUMERIC_COLUMNS]
    feats_all = pipe.named_steps["features"].transform(X)[F.NUMERIC_COLUMNS]
    i = F.NUMERIC_COLUMNS.index("tenure_months")
    # the scaler sees the column AFTER the median imputer filled blanks, with the TRAINING median
    t = feats_train["tenure_months"]
    assert scaler.mean_[i] == pytest.approx(t.fillna(t.median()).mean())
    a = feats_all["tenure_months"]
    assert scaler.mean_[i] != pytest.approx(a.fillna(a.median()).mean())
    before = scaler.mean_.copy()
    pipe.transform(test)                                 # scoring new rows must not change what was learned
    assert np.array_equal(before, scaler.mean_)


def test_duplicates_and_pay_typos_are_handled(data):
    X, y, groups, att, pay = data
    assert len(X) == 2383 and not X.drop(columns="row_id").duplicated().any()
    assert X["annual_fixed_pay"].isna().sum() == 3        # the three 10x pay typos became blanks


def test_unfitted_pipeline_refuses_to_transform(data):
    X, y, groups, att, pay = data
    with pytest.raises(Exception):
        F.build_pipeline(att, pay).transform(three_rows(X))
