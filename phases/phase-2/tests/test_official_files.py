"""Checks against the official starter kit: our catch_rate must equal the kit's, and the official label files must be in place."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import anomaly as A  # noqa: E402
import payroll_anomaly as P  # noqa: E402

VAULT = ROOT / "04_Validation_Vault"


def kit_helpers():
    spec = importlib.util.spec_from_file_location("cortexhr_helpers", ROOT / "05_Starter" / "cortexhr_helpers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_official_label_files_exist_with_expected_shape():
    a = pd.read_csv(VAULT / "unlock_CX-05_attendance_anomaly_labels.csv")
    p = pd.read_csv(VAULT / "unlock_CX-06_payroll_anomaly_labels.csv")
    assert a.shape == (150, 5) and a.anomaly_type.nunique() == 5
    assert p.shape == (100, 5) and p.anomaly_type.nunique() == 8


@pytest.mark.parametrize("module,key,file", [(P, "payroll_item_id", "unlock_CX-06_payroll_anomaly_labels.csv"),
                                             (A, "attendance_feature_id", "unlock_CX-05_attendance_anomaly_labels.csv")])
def test_our_catch_rate_equals_the_kit_catch_rate(module, key, file):
    labels = pd.read_csv(VAULT / file)
    ids = list(labels[key])
    flagged = ids[: len(ids) // 2] + ["NOT-A-REAL-ID-1", "NOT-A-REAL-ID-2", "NOT-A-REAL-ID-3"]
    kit = kit_helpers().catch_rate(flagged, ids)
    ours = module.catch_rate(flagged, labels, key=key)
    assert ours["flagged"] == kit["flagged"] and ours["caught"] == kit["caught"]
    assert ours["injected"] == kit["real"]
    assert ours["precision"] == pytest.approx(kit["precision"], abs=0.001)
    assert ours["recall"] == pytest.approx(kit["recall"], abs=0.001)
