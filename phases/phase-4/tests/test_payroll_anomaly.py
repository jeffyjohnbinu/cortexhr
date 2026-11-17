"""Task 6 checks. Run:  pytest -v tests/"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import payroll_anomaly as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "03_Data" / "csv"


@pytest.fixture(scope="module")
def pay():
    return pd.read_csv(DATA / "payroll_monthly_features.csv")


def slip(**kw):
    base = dict(payroll_item_id="X1", run_id="PR-2026-01", employee_id="E1", month="2026-01-01", department_id="D01",
                role_id="R001", job_level=3, overtime_eligible="N", monthly_fixed_gross=100000.0, payable_days=31.0,
                lop_days=0.0, overtime_hours_paid=0.0, overtime_pay=0.0, variable_pay=0.0, variable_pay_type=None,
                gross_pay=100000.0, pf_employee=1800.0, esi_employee=0.0, professional_tax=200, tds=10000.0,
                other_deductions=0, total_deductions=12000.0, net_pay=88000.0)
    base.update(kw)
    return pd.DataFrame([base])


def test_fit_has_no_label_argument():
    assert list(inspect.signature(P.PayrollDetector.fit).parameters) == ["self", "df"]


def test_label_columns_refused(pay):
    with pytest.raises(ValueError):
        P.build_features(pay.assign(anomaly_type="X"))


def test_clean_slip_fires_no_rule():
    assert not P.apply_rules(slip()).any().any()


def test_negative_and_zero_net_pay_fire_r2():
    assert P.apply_rules(slip(net_pay=-5.0, total_deductions=100005.0)).loc[0, "R2_net_pay_not_positive"]
    assert P.apply_rules(slip(gross_pay=0.0, total_deductions=0.0, net_pay=0.0, pf_employee=0.0, professional_tax=0, tds=0.0)).loc[0, "R2_net_pay_not_positive"]


def test_duplicate_payment_fires_r1_on_second_copy_only():
    two = pd.concat([slip(), slip(payroll_item_id="X2")], ignore_index=True)
    assert P.apply_rules(two)["R1_duplicate_payment"].tolist() == [False, True]


def test_gross_that_is_10x_fires_r3():
    assert P.apply_rules(slip(gross_pay=1000000.0, net_pay=988000.0)).loc[0, "R3_gross_does_not_add_up"]


def test_overtime_cap_and_eligibility_fire_r6():
    assert P.apply_rules(slip(overtime_eligible="Y", overtime_hours_paid=60.0, overtime_pay=1.0, gross_pay=100001.0, net_pay=88001.0)).loc[0, "R6_overtime_breaks_policy"]
    assert P.apply_rules(slip(overtime_hours_paid=5.0, overtime_pay=1.0, gross_pay=100001.0, net_pay=88001.0)).loc[0, "R6_overtime_breaks_policy"]


def test_ratio_features_for_a_clean_slip():
    f = P.build_features(slip()).iloc[0]
    assert f["gross_vs_fixed"] == pytest.approx(1.0)
    assert f["ded_ratio"] == pytest.approx(0.12)
    assert f["net_ratio"] == pytest.approx(0.88)
    assert f["gross_gap"] == pytest.approx(0.0) and f["ded_gap"] == pytest.approx(0.0) and f["net_gap"] == pytest.approx(0.0)


def test_zero_gross_gives_nan_not_crash():
    f = P.build_features(slip(gross_pay=0.0, total_deductions=0.0, net_pay=0.0))
    assert np.isinf(f.to_numpy(dtype=float)).sum() == 0


def test_detector_flags_known_bad_rows_and_ranks_rules_first(pay):
    det = P.PayrollDetector().fit(pay)
    flags = det.flag(pay)
    assert flags["priority"].tolist() == list(range(1, len(flags) + 1))
    n_rule = int(flags["rule_flag"].sum())
    assert flags["rule_flag"].iloc[:n_rule].all()
    assert len(flags) < 0.05 * len(pay)


def test_catch_rate_and_recall_by_type_on_toy_data():
    lab = pd.DataFrame({"payroll_item_id": ["a", "b", "c", "d"], "anomaly_type": ["T1", "T1", "T2", "T2"]})
    assert P.catch_rate(["a", "c", "z"], lab) == {"flagged": 3, "injected": 4, "caught": 2, "precision": 0.667, "recall": 0.5}
    assert P.recall_by_type(["a", "c"], lab)["recall"].to_dict() == {"T1": 0.5, "T2": 0.5}
