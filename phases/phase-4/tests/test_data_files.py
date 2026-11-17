"""Checks that the data this project needs is present, complete and still equal to the workbook it was exported from,
and that protected attributes stay out of the main data folder. Run:  pytest -v tests/test_data_files.py"""
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CSV, VAULT = ROOT / "03_Data" / "csv", ROOT / "04_Validation_Vault"
WORKBOOK = ROOT / "03_Data" / "02_CortexHR_AI_ML_Dataset.xlsx"

# rows as stated by the workbook (README sheet and the task text): resume + attrition sets and the others as counted in the workbook
ROWS = {"job_descriptions": 10, "resumes": 185, "resume_job_labels": 555, "resume_bias_pairs": 25, "attrition_dataset": 2389,
        "attrition_scoring_2026": 430, "baseline_benchmarks": 5, "sample_attrition_risk": 430, "attendance_monthly_features": 7339,
        "payroll_monthly_features": 7355, "salary_training": 2934, "data_dictionary": 315,
        "monthly_headcount_history": 972, "workforce_events": 9, "sample_forecast": 72}
VAULT_ROWS = {"protected_attributes": 5317, "resume_protected_attrs": 185}
PROTECTED_WORDS = ("gender", "age_years", "age_band")


def _csv(name, folder=CSV):
    return pd.read_csv(folder / f"{name}.csv")


@pytest.mark.parametrize("name,rows", sorted(ROWS.items()))
def test_every_required_dataset_is_present_with_its_row_count(name, rows):
    assert len(_csv(name)) == rows


@pytest.mark.parametrize("name,rows", sorted(VAULT_ROWS.items()))
def test_test_only_datasets_are_in_the_vault_with_their_row_count(name, rows):
    assert len(_csv(name, VAULT)) == rows and not (CSV / f"{name}.csv").exists()


def test_main_data_folder_holds_no_gender_or_age_column():
    for f in CSV.glob("*.csv"):
        if f.stem == "data_dictionary":
            continue
        cols = [c.lower() for c in pd.read_csv(f, nrows=1).columns]
        assert not [c for c in cols if any(w in c for w in PROTECTED_WORDS)], f.name


def test_csv_files_still_equal_the_workbook_headers_and_row_counts():
    wb = openpyxl.load_workbook(WORKBOOK, read_only=True)
    for folder, names in ((CSV, ROWS), (VAULT, VAULT_ROWS)):
        for name in names:
            ws = wb[name]
            header = [c for c in next(ws.iter_rows(min_row=1, max_row=1, values_only=True))]
            assert list(_csv(name, folder).columns) == header, name
            assert ws.max_row - 1 == len(_csv(name, folder)), name


def test_attrition_target_is_in_training_data_and_not_in_the_scoring_file():
    assert "left_within_12m" in _csv("attrition_dataset").columns
    assert not [c for c in _csv("attrition_scoring_2026").columns if c in ("left_within_12m", "voluntary_left_within_12m", "exit_date", "exit_reason")]


def test_protected_attributes_join_to_the_data_they_are_meant_to_test():
    p = _csv("protected_attributes", VAULT)
    assert _csv("salary_training").hire_id.isin(p.person_ref).all()
    assert _csv("attrition_dataset").employee_id.isin(p[p.record_type == "attrition_snapshot"].person_ref).all()
    assert set(_csv("resumes").resume_id) == set(_csv("resume_protected_attrs", VAULT).resume_id)


def test_manifest_matches_the_files():
    m = pd.read_csv(ROOT / "03_Data" / "DATA_MANIFEST.csv")
    assert len(m) == len(ROWS) + len(VAULT_ROWS)
    for r in m.itertuples():
        assert len(pd.read_csv(ROOT / r.file)) == r.rows, r.file
