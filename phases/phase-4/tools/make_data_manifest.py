"""Writes 03_Data/DATA_MANIFEST.csv: every data file, its size, where it came from and which task needs it.
Rows and columns are counted from the files themselves. Run:  python tools/make_data_manifest.py
The 'needed_by' column is taken from the 'Before you start' lines of the task text (Phase 3 and Task 16)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = "03_Data/02_CortexHR_AI_ML_Dataset.xlsx"
NEEDED = {
    "job_descriptions": "Task 11", "resumes": "Tasks 11, 12", "resume_job_labels": "Task 11 (measuring only)", "resume_bias_pairs": "Task 12",
    "attrition_dataset": "Tasks 13, 14 (and the Task 2 pipeline)", "attrition_scoring_2026": "Task 14", "baseline_benchmarks": "Task 13",
    "sample_attrition_risk": "Task 14 (output format)", "attendance_monthly_features": "Task 2 pipeline (attrition features)",
    "payroll_monthly_features": "Task 2 pipeline (attrition features)", "salary_training": "Task 15",
    "monthly_headcount_history": "Task 16 (headcount and exits history)", "workforce_events": "Task 16 (hiring freezes and drives)", "sample_forecast": "Task 16 (output format and baseline to beat)", "data_dictionary": "reference for all tasks",
    "protected_attributes": "Tasks 12, 15 (TEST ONLY, never a model input)", "resume_protected_attrs": "Task 12 (TEST ONLY, never a model input)",
}


def main():
    rows = []
    for folder in ("03_Data/csv", "04_Validation_Vault"):
        for f in sorted((ROOT / folder).glob("*.csv")):
            df = pd.read_csv(f)
            rows.append({"file": f"{folder}/{f.name}", "rows": len(df), "columns": df.shape[1], "kb": round(f.stat().st_size / 1024, 1),
                         "source_sheet": f.stem, "source_file": WORKBOOK, "needed_by": NEEDED.get(f.stem, "")})
    pd.DataFrame(rows).to_csv(ROOT / "03_Data" / "DATA_MANIFEST.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
