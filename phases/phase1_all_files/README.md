# cortexhr: Phase 1 (Tasks 1 to 5, review and report)

Contents
- `run_all.py` runs the tests and every notebook from scratch and writes `reports/phase1_checks.txt`; `notebooks/05_mini_challenge_baseline.ipynb` the timed mini challenge; `docs/self_check.md`; `report/AIML_YourName_Phase1_Report.docx` the Phase 1 report to fill in
- `anomaly.py` Task 5 detector, `notebooks/04_attendance_anomaly.ipynb`, `docs/task5_summary.md`, `reports/task5_*`, `tests/test_anomaly.py`
- `evaluation.py` Task 4 helpers, `notebooks/03_metrics_and_risk_bands.ipynb`, `docs/task4_summary.md`, `docs/manager_note.md` (the one-page note), `reports/task4_*`
- `notebooks/02_baselines.ipynb` Task 3 baselines, `docs/task3_summary.md` Task 3 answers, `reports/task3_*` scores and out-of-fold probabilities
- `features.py` Task 2: `build_pipeline()`; `tests/test_features.py` checks (`pytest -v tests/`, 20 in total)
- `notebooks/02_feature_pipeline.ipynb` Task 2 walkthrough, `docs/task2_summary.md` Task 2 answers
- `03_Data/csv/` also holds the monthly attendance and payroll tables
- `notebooks/01_data_audit.ipynb` runs top to bottom, every number in the audit is computed there
- `reports/audit_table.md` and `.csv` the audit table (problem, where, rows, what I will do)
- `reports/figures/` class balance chart, leakage proof chart
- `docs/task1_summary.md` plain-words answers and honest comparison with the answer key
- `03_Data/csv/attrition_dataset.csv` the sheet `attrition_dataset` exported from the workbook

Run it
```
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/01_data_audit.ipynb
```
